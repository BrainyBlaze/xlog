//! Tree rewriting and incremental delta recomputation.

use std::collections::{HashMap, HashSet};

use xlog_core::{RelId, Result, ScalarType, XlogError};
use xlog_cuda::{CudaBuffer, DeviceSlice};
use xlog_ir::rir::{LookupPerm, ProjectExpr, VariableOrder};
#[cfg(test)]
use xlog_ir::JoinType;
use xlog_ir::{ExecutionPlan, RirNode};

use crate::RelationStore;

use super::dred::{classify_affected_sccs, dred_ivm_enabled, is_pure_changed_edb_carry_scc};
use super::{DeltaRecomputeStats, Executor, RelationDelta, RelationDeltaInput};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SetRelation {
    Identical,
    Disjoint,
    Overlapping,
}

struct AppliedRelationDelta {
    old: CudaBuffer,
    updated: CudaBuffer,
    empty_before_insert: bool,
}

impl AppliedRelationDelta {
    fn is_disjoint_replacement(&self, updates: RelationDeltaInput<'_>) -> bool {
        // If A ∖ D is empty, A is contained in D. Ordered cancellation proves
        // I and D are disjoint, so the resulting I has no tuple in common with A.
        matches!(updates, RelationDeltaInput::Coalesced(_))
            && self.empty_before_insert
            && self.old.schema() == self.updated.schema()
            && self.old.canonical_full_row_set_certified()
            && self.updated.canonical_full_row_set_certified()
    }
}

fn triangle_delta_var_order(leader_idx: u8) -> VariableOrder {
    let lookup_perms = match leader_idx {
        0 => vec![
            LookupPerm {
                input_idx: 1,
                swap_cols: false,
            },
            LookupPerm {
                input_idx: 2,
                swap_cols: false,
            },
        ],
        1 => vec![
            LookupPerm {
                input_idx: 2,
                swap_cols: true,
            },
            LookupPerm {
                input_idx: 0,
                swap_cols: true,
            },
        ],
        2 => vec![
            LookupPerm {
                input_idx: 1,
                swap_cols: true,
            },
            LookupPerm {
                input_idx: 0,
                swap_cols: false,
            },
        ],
        _ => unreachable!("triangle leader_idx out of range"),
    };
    let kernel_output_cols = match leader_idx {
        0 => vec![
            ProjectExpr::Column(0),
            ProjectExpr::Column(1),
            ProjectExpr::Column(2),
        ],
        1 => vec![
            ProjectExpr::Column(2),
            ProjectExpr::Column(0),
            ProjectExpr::Column(1),
        ],
        2 => vec![
            ProjectExpr::Column(0),
            ProjectExpr::Column(2),
            ProjectExpr::Column(1),
        ],
        _ => unreachable!("triangle leader_idx out of range"),
    };
    VariableOrder::legacy(leader_idx, lookup_perms, kernel_output_cols)
}

fn cycle4_delta_var_order(leader_idx: u8) -> VariableOrder {
    let lookup_perms = (1..4)
        .map(|offset| LookupPerm {
            input_idx: ((leader_idx as usize + offset) % 4) as u8,
            swap_cols: false,
        })
        .collect();
    let kernel_output_cols = match leader_idx {
        0 => vec![
            ProjectExpr::Column(0),
            ProjectExpr::Column(1),
            ProjectExpr::Column(2),
            ProjectExpr::Column(3),
        ],
        1 => vec![
            ProjectExpr::Column(3),
            ProjectExpr::Column(0),
            ProjectExpr::Column(1),
            ProjectExpr::Column(2),
        ],
        2 => vec![
            ProjectExpr::Column(2),
            ProjectExpr::Column(3),
            ProjectExpr::Column(0),
            ProjectExpr::Column(1),
        ],
        3 => vec![
            ProjectExpr::Column(1),
            ProjectExpr::Column(2),
            ProjectExpr::Column(3),
            ProjectExpr::Column(0),
        ],
        _ => unreachable!("4-cycle leader_idx out of range"),
    };
    VariableOrder::legacy(leader_idx, lookup_perms, kernel_output_cols)
}

fn delta_outermost_var_order(
    input_count: usize,
    replaced_input_idx: Option<usize>,
    current: Option<&VariableOrder>,
) -> Option<VariableOrder> {
    let Some(idx) = replaced_input_idx else {
        return current.cloned();
    };
    if current.and_then(|order| order.kclique.as_ref()).is_some() {
        return current.cloned();
    }
    if idx == 0 {
        return None;
    }
    match input_count {
        3 if idx < 3 => Some(triangle_delta_var_order(idx as u8)),
        4 if idx < 4 => Some(cycle4_delta_var_order(idx as u8)),
        _ => current.cloned(),
    }
}

impl Executor {
    /// Returns `true` when two buffers have identical arity, identical known
    /// logical row counts, and share the exact same device storage pointers for
    /// every column (e.g., deleting a cached singleton buffer from itself).
    pub(super) fn buffers_share_identical_storage(a: &CudaBuffer, b: &CudaBuffer) -> bool {
        if a.arity() != b.arity() || a.num_rows() != b.num_rows() {
            return false;
        }
        match (a.cached_row_count(), b.cached_row_count()) {
            (Some(ra), Some(rb)) if ra == rb => {}
            _ => return false,
        }
        (0..a.arity()).all(|col_idx| {
            a.column(col_idx)
                .zip(b.column(col_idx))
                .is_some_and(|(ca, cb)| {
                    *ca.device_ptr() == *cb.device_ptr() && ca.num_bytes() == cb.num_bytes()
                })
        })
    }

    /// Read host values for a tiny (`<= 64`-row) single-column `u64` buffer when
    /// strict deterministic D2H mode is disabled, reusing `small_u64_set_cache`
    /// when `cached_name` matches the current store version.
    fn try_read_small_u64_set(
        &self,
        cached_name: Option<&str>,
        buf: &CudaBuffer,
    ) -> Result<Option<Vec<u64>>> {
        const SMALL_U64_DELTA_MAX_ROWS: u32 = 64;
        if self.provider.strict_deterministic_d2h_enabled()
            || buf.arity() != 1
            || buf.schema().column_type(0) != Some(ScalarType::U64)
        {
            return Ok(None);
        }
        let rows = self.buffer_row_count(buf)?;
        if rows == 0 {
            return Ok(Some(Vec::new()));
        }
        if rows > SMALL_U64_DELTA_MAX_ROWS {
            return Ok(None);
        }
        if let Some(name) = cached_name {
            if let (Some(version), Some((cached_ver, vals))) =
                (self.store.version(name), self.small_u64_set_cache.get(name))
            {
                if *cached_ver == version {
                    return Ok(Some(vals.clone()));
                }
            }
        }
        Ok(Some(self.provider.download_column::<u64>(buf, 0)?))
    }

    /// Pure-CPU helper classifying two small `u64` sets into identical,
    /// strictly disjoint, or overlapping so disjoint singleton swaps avoid
    /// GPU `diff_gpu` pipelines.
    pub(crate) fn classify_small_u64_set_change(old_vals: &[u64], new_vals: &[u64]) -> SetRelation {
        let any_shared = old_vals.iter().any(|v| new_vals.contains(v));
        if !any_shared {
            return SetRelation::Disjoint;
        }
        let all_old_in_new = old_vals.iter().all(|v| new_vals.contains(v));
        let all_new_in_old = new_vals.iter().all(|v| old_vals.contains(v));
        if all_old_in_new && all_new_in_old {
            SetRelation::Identical
        } else {
            SetRelation::Overlapping
        }
    }

    /// Check whether a non-monotone recompute SCC has any dependency (or
    /// directly updated base head) present in `actually_changed_preds`.
    pub(crate) fn recompute_scc_has_changed_dependency(
        &self,
        scc_preds: &[String],
        rules: &[xlog_ir::CompiledRule],
        changed_preds: &HashSet<&str>,
        actually_changed_preds: &HashSet<String>,
    ) -> bool {
        if scc_preds.iter().any(|p| {
            changed_preds.contains(p.as_str()) && actually_changed_preds.contains(p.as_str())
        }) {
            return true;
        }
        let scc_pred_set: HashSet<&str> = scc_preds.iter().map(String::as_str).collect();
        for rule in rules {
            let mut rels = Vec::new();
            Self::collect_scan_rels(&rule.body, &mut rels);
            for rel in rels {
                if let Some(name) = self.get_rel_name(rel) {
                    if !scc_pred_set.contains(name) && actually_changed_preds.contains(name) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Apply base-relation deltas and recompute affected SCCs (no recompilation).
    ///
    /// This provides correctness for both insertions and deletions by recomputing any SCCs that
    /// depend (directly or transitively) on the changed relations.
    pub fn apply_deltas_and_recompute(
        &mut self,
        plan: &ExecutionPlan,
        deltas: &HashMap<String, RelationDelta>,
    ) -> Result<DeltaRecomputeStats> {
        let (stats, _) = self.apply_deltas_and_recompute_with_base_facts(plan, deltas, None)?;
        Ok(stats)
    }

    /// Apply base-relation deltas and recompute affected SCCs while preserving
    /// extensional base facts from `base_facts` for hybrid EDB+IDB predicates.
    ///
    /// Returns the recompute telemetry along with the updated extensional base
    /// buffers for any directly-mutated hybrid EDB+IDB predicates so callers
    /// can stage or retain authoritative base storage without duplicating
    /// delta application.
    pub fn apply_deltas_and_recompute_with_base_facts(
        &mut self,
        plan: &ExecutionPlan,
        deltas: &HashMap<String, RelationDelta>,
        base_facts: Option<&RelationStore>,
    ) -> Result<(DeltaRecomputeStats, HashMap<String, CudaBuffer>)> {
        self.apply_relation_updates_with_base_facts(
            plan,
            RelationDeltaInput::Raw(deltas),
            base_facts,
        )
    }

    /// Apply either raw updates or ordered cancellations, retaining hybrid
    /// base facts under the same quotas and recomputation rules.
    pub fn apply_relation_updates_with_base_facts(
        &mut self,
        plan: &ExecutionPlan,
        updates: RelationDeltaInput<'_>,
        base_facts: Option<&RelationStore>,
    ) -> Result<(DeltaRecomputeStats, HashMap<String, CudaBuffer>)> {
        self.config.validate_execution_quotas()?;
        let owns_timer = self.eval_started_at.is_none();
        if owns_timer {
            self.eval_started_at = Some(std::time::Instant::now());
        }
        let result = self.apply_deltas_and_recompute_body(plan, updates, base_facts);
        if owns_timer {
            self.eval_started_at = None;
        }
        result
    }

    fn non_identity_idb_heads<'a>(&self, plan: &'a ExecutionPlan) -> HashSet<&'a str> {
        plan.rules_by_scc
            .iter()
            .flat_map(|rules| rules.iter())
            .filter(|rule| {
                !matches!(
                    &rule.body,
                    RirNode::Scan { rel }
                        if self
                            .rel_names
                            .get(rel)
                            .is_some_and(|name| name == rule.head.as_str())
                )
            })
            .map(|rule| rule.head.as_str())
            .collect()
    }

    fn record_hybrid_base_update(
        &self,
        name: &str,
        old_buf: &CudaBuffer,
        updated: CudaBuffer,
        use_dred: bool,
        actually_changed_preds: &mut HashSet<String>,
        updated_hybrid_bases: &mut HashMap<String, CudaBuffer>,
    ) -> Result<()> {
        let base_changed = if !use_dred {
            true
        } else {
            let old_rows = self.buffer_row_count(old_buf)?;
            let new_rows = self.buffer_row_count(&updated)?;
            if old_rows != new_rows {
                true
            } else if old_rows == 0 {
                false
            } else {
                let removed = self.provider.diff_gpu(old_buf, &updated)?;
                self.buffer_row_count(&removed)? > 0
            }
        };
        if base_changed {
            actually_changed_preds.insert(name.to_string());
        }
        updated_hybrid_bases.insert(name.to_string(), updated);
        Ok(())
    }

    fn seed_recompute_head_buffer(
        &self,
        pred: &str,
        schema: xlog_core::Schema,
        updated_hybrid_bases: &HashMap<String, CudaBuffer>,
        base_facts: Option<&RelationStore>,
    ) -> Result<CudaBuffer> {
        let base_buf = updated_hybrid_bases
            .get(pred)
            .or_else(|| base_facts.and_then(|store| store.get(pred)));
        match base_buf {
            Some(buf) if self.buffer_row_count(buf)? > 0 => {
                self.provider.retain_buffer_shallow(buf)
            }
            _ => self.create_empty_buffer(schema),
        }
    }

    fn apply_delta_to_relation_buffer(
        &self,
        existing: Option<&CudaBuffer>,
        delta: &RelationDelta,
        name: &str,
    ) -> Result<AppliedRelationDelta> {
        let base_schema = existing
            .map(|b| b.schema().clone())
            .or_else(|| delta.insert.as_ref().map(|b| b.schema().clone()))
            .or_else(|| delta.delete.as_ref().map(|b| b.schema().clone()))
            .ok_or_else(|| {
                XlogError::Execution(format!(
                    "Delta update for {} has no existing relation and no schema",
                    name
                ))
            })?;

        let old_buf = if let Some(buf) = existing {
            self.provider.retain_buffer_shallow(buf)?
        } else {
            self.create_empty_buffer(base_schema.clone())?
        };
        let mut updated = self.provider.retain_buffer_shallow(&old_buf)?;
        if let Some(delete_buf) = &delta.delete {
            if self.buffer_row_count(&updated)? > 0 && self.buffer_row_count(delete_buf)? > 0 {
                if Self::buffers_share_identical_storage(&updated, delete_buf) {
                    updated = self.create_empty_buffer(base_schema.clone())?;
                } else {
                    updated = self.provider.diff_gpu(&updated, delete_buf)?;
                }
            }
        }
        let mut empty_before_insert = false;
        if let Some(insert_buf) = &delta.insert {
            if self.buffer_row_count(insert_buf)? > 0 {
                if self.buffer_row_count(&updated)? == 0 {
                    empty_before_insert = true;
                    updated = if insert_buf.canonical_full_row_set_certified() {
                        self.provider.retain_buffer_shallow(insert_buf)?
                    } else {
                        self.provider.dedup_full_row(insert_buf)?
                    };
                } else {
                    updated = self.provider.union_gpu(&updated, insert_buf)?;
                }
            }
        }
        Ok(AppliedRelationDelta {
            old: old_buf,
            updated,
            empty_before_insert,
        })
    }

    fn net_base_changes(
        &self,
        name: &str,
        applied: &AppliedRelationDelta,
        updates: RelationDeltaInput<'_>,
    ) -> Result<(RelationDelta, Option<Vec<u64>>)> {
        let (relation, new_values) = if applied.is_disjoint_replacement(updates) {
            (Some(SetRelation::Disjoint), None)
        } else if let Some(old) = self.try_read_small_u64_set(Some(name), &applied.old)? {
            let new = self.try_read_small_u64_set(None, &applied.updated)?;
            let relation = new
                .as_deref()
                .map(|values| Self::classify_small_u64_set_change(&old, values));
            (relation, new)
        } else {
            (None, None)
        };
        let net = self.net_relation_delta(&applied.old, &applied.updated, relation)?;
        Ok((net, new_values))
    }

    /// Compute the exact deletions and insertions for a base or derived relation.
    pub(super) fn net_relation_delta(
        &self,
        old: &CudaBuffer,
        new: &CudaBuffer,
        relation: Option<SetRelation>,
    ) -> Result<RelationDelta> {
        let old_rows = self.buffer_row_count(old)?;
        let new_rows = self.buffer_row_count(new)?;
        if relation == Some(SetRelation::Identical)
            || (Self::buffers_share_identical_storage(old, new) && old.schema() == new.schema())
        {
            return Ok(RelationDelta::new(None, None));
        }
        if old_rows == 0 || new_rows == 0 || relation == Some(SetRelation::Disjoint) {
            let retain = |rows: u32, buffer: &CudaBuffer| {
                (rows != 0)
                    .then(|| self.provider.retain_buffer_shallow(buffer))
                    .transpose()
            };
            return Ok(RelationDelta {
                insert: retain(new_rows, new)?,
                delete: retain(old_rows, old)?,
            });
        }

        let removed = self.provider.diff_gpu(old, new)?;
        let removed_rows = self.buffer_row_count(&removed)?;
        // For sets, |old ∩ new| = |old| - |old ∖ new|. Raw row counts
        // can include duplicates and cannot establish either shortcut.
        let overlap =
            if old.canonical_full_row_set_certified() && new.canonical_full_row_set_certified() {
                old_rows.checked_sub(removed_rows)
            } else {
                None
            };
        let insert = match overlap {
            Some(0) => Some(self.provider.retain_buffer_shallow(new)?),
            Some(rows) if rows == new_rows => None,
            _ => {
                let added = self.provider.diff_gpu(new, old)?;
                (self.buffer_row_count(&added)? != 0).then_some(added)
            }
        };
        Ok(RelationDelta {
            insert,
            delete: (removed_rows != 0).then_some(removed),
        })
    }

    fn has_delete_rows(&self, deltas: &HashMap<String, RelationDelta>) -> Result<bool> {
        for delete in deltas.values().filter_map(|delta| delta.delete.as_ref()) {
            if self.buffer_row_count(delete)? > 0 {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn apply_deltas_and_recompute_body(
        &mut self,
        plan: &ExecutionPlan,
        updates: RelationDeltaInput<'_>,
        base_facts: Option<&RelationStore>,
    ) -> Result<(DeltaRecomputeStats, HashMap<String, CudaBuffer>)> {
        let deltas = updates.deltas();
        if deltas.is_empty() {
            return Ok((DeltaRecomputeStats::default(), HashMap::new()));
        }
        self.check_eval_timeout("delta recompute")?;

        let has_deletes = self.has_delete_rows(deltas)?;
        let use_dred = dred_ivm_enabled()?;
        let non_identity_idb_heads = self.non_identity_idb_heads(plan);

        // 1) Apply EDB updates and retain exact net deletion/insertion deltas
        //    plus pre-update snapshots for DRed over-deletion.
        let mut del_deltas: HashMap<String, CudaBuffer> = HashMap::new();
        let mut ins_deltas: HashMap<String, CudaBuffer> = HashMap::new();
        let mut old_snapshots: HashMap<String, CudaBuffer> = HashMap::new();
        let mut updated_hybrid_bases: HashMap<String, CudaBuffer> = HashMap::new();
        let mut actually_changed_preds: HashSet<String> = HashSet::new();

        for (name, delta) in deltas {
            let is_hybrid_idb_with_base =
                base_facts.is_some() && non_identity_idb_heads.contains(name.as_str());
            let existing = if is_hybrid_idb_with_base {
                base_facts.and_then(|store| store.get(name))
            } else {
                self.store.get(name)
            };
            let applied = self.apply_delta_to_relation_buffer(existing, delta, name)?;
            if is_hybrid_idb_with_base {
                self.record_hybrid_base_update(
                    name,
                    &applied.old,
                    applied.updated,
                    use_dred,
                    &mut actually_changed_preds,
                    &mut updated_hybrid_bases,
                )?;
                continue;
            }
            let new_small_vals = if use_dred {
                let (net, new_values) = self.net_base_changes(name, &applied, updates)?;
                if net.delete.is_some() || net.insert.is_some() {
                    actually_changed_preds.insert(name.clone());
                }
                if let Some(removed) = net.delete {
                    del_deltas.insert(name.clone(), removed);
                    old_snapshots.insert(name.clone(), applied.old);
                }
                if let Some(added) = net.insert {
                    ins_deltas.insert(name.clone(), added);
                }
                new_values
            } else {
                actually_changed_preds.insert(name.clone());
                None
            };

            self.store_put_checked(name, applied.updated)?;
            if let Some(vals) = new_small_vals {
                if let Some(version) = self.store.version(name) {
                    self.small_u64_set_cache
                        .insert(name.clone(), (version, vals));
                }
            }
        }

        // 2) Compute affected SCC closure and classify monotone DRed vs full-recompute SCCs.
        let changed_preds: HashSet<&str> = deltas.keys().map(|s| s.as_str()).collect();
        let classification =
            classify_affected_sccs(plan, &changed_preds, &self.rel_names, has_deletes, use_dred);
        let affected = classification.affected;
        let recompute_sccs = classification.recompute;

        if affected.is_empty() {
            return Ok((
                DeltaRecomputeStats {
                    changed_relations: deltas.len(),
                    has_deletes,
                    affected_sccs: 0,
                    recomputed_sccs: 0,
                    incremental_sccs: 0,
                },
                updated_hybrid_bases,
            ));
        }

        // 3) Execute affected SCCs in topological stratum order:
        //    - lazily skip non-monotone recompute SCCs whose upstream dependencies
        //      produced zero actual changes in earlier strata,
        //    - no-op for pure EDB carry rules already updated in step 1,
        //    - GPU-native 3-phase DRed / insert-delta maintenance for monotone SCCs.
        let mut executed_recompute_sccs = 0usize;
        for stratum in &plan.strata {
            for &scc_id in &stratum.sccs {
                if !affected.contains(&scc_id) {
                    continue;
                }
                self.check_eval_timeout(&format!("delta recompute scc {scc_id}"))?;
                let rules = plan.rules_by_scc.get(scc_id as usize).ok_or_else(|| {
                    XlogError::Execution(format!("Missing rules for SCC {}", scc_id))
                })?;
                let scc = plan.sccs.iter().find(|s| s.id == scc_id);
                let is_recursive = scc.map(|s| s.is_recursive).unwrap_or(false);

                if recompute_sccs.contains(&scc_id) {
                    let scc_preds: &[String] = scc.map(|s| s.predicates.as_slice()).unwrap_or(&[]);
                    if !self.recompute_scc_has_changed_dependency(
                        scc_preds,
                        rules,
                        &changed_preds,
                        &actually_changed_preds,
                    ) {
                        continue;
                    }

                    // Snapshot prior head row counts and reset heads to their surviving
                    // extensional base facts (or empty for pure IDB predicates) before recompute.
                    let mut prior_rows: HashMap<&str, u32> =
                        HashMap::with_capacity(scc_preds.len());
                    for pred in scc_preds {
                        let is_hybrid_changed = changed_preds.contains(pred.as_str())
                            && updated_hybrid_bases.contains_key(pred);
                        if changed_preds.contains(pred.as_str()) && !is_hybrid_changed {
                            continue;
                        }
                        let existing_rows = match self.store.get(pred) {
                            Some(buf) => self.buffer_row_count(buf)?,
                            None => 0,
                        };
                        prior_rows.insert(pred.as_str(), existing_rows);

                        let schema = self
                            .store
                            .get(pred)
                            .map(|b| b.schema().clone())
                            .or_else(|| {
                                rules
                                    .iter()
                                    .find(|r| r.head == pred.as_str())
                                    .and_then(|r| {
                                        let schema = r.meta.schema.clone();
                                        if schema.arity() > 0 {
                                            Some(schema)
                                        } else {
                                            None
                                        }
                                    })
                            })
                            .ok_or_else(|| {
                                XlogError::Execution(format!(
                                    "Missing schema for predicate {} during recompute",
                                    pred
                                ))
                            })?;

                        let seed = self.seed_recompute_head_buffer(
                            pred,
                            schema,
                            &updated_hybrid_bases,
                            base_facts,
                        )?;
                        self.store_put(pred, seed);
                    }

                    if is_recursive {
                        self.execute_recursive_scc(rules)?;
                    } else {
                        self.execute_non_recursive_scc(rules)?;
                    }
                    executed_recompute_sccs += 1;

                    for pred in scc_preds {
                        if !use_dred {
                            actually_changed_preds.insert(pred.clone());
                            continue;
                        }
                        let old_rows = prior_rows.get(pred.as_str()).copied().unwrap_or(1);
                        let new_rows = match self.store.get(pred) {
                            Some(buf) => self.buffer_row_count(buf)?,
                            None => 0,
                        };
                        if old_rows > 0 || new_rows > 0 {
                            actually_changed_preds.insert(pred.clone());
                        }
                    }
                } else if is_pure_changed_edb_carry_scc(rules, &changed_preds, &self.rel_names) {
                    // Base relation already updated in step 1 with exact net deltas recorded.
                } else if use_dred {
                    let changed_heads = self.execute_dred_monotone_scc(
                        rules,
                        is_recursive,
                        &mut del_deltas,
                        &mut ins_deltas,
                        &mut old_snapshots,
                        base_facts,
                    )?;
                    actually_changed_preds.extend(changed_heads);
                } else {
                    if is_recursive {
                        self.execute_recursive_scc(rules)?;
                    } else {
                        self.execute_non_recursive_scc(rules)?;
                    }
                    if let Some(scc) = scc {
                        actually_changed_preds.extend(scc.predicates.iter().cloned());
                    }
                }
            }
        }

        Ok((
            DeltaRecomputeStats {
                changed_relations: deltas.len(),
                has_deletes,
                affected_sccs: affected.len(),
                recomputed_sccs: executed_recompute_sccs,
                incremental_sccs: affected.len().saturating_sub(executed_recompute_sccs),
            },
            updated_hybrid_bases,
        ))
    }

    pub(crate) fn collect_scan_rels(node: &RirNode, out: &mut Vec<RelId>) {
        match node {
            RirNode::Unit => {}
            RirNode::Scan { rel } => out.push(*rel),
            RirNode::Filter { input, .. } | RirNode::Project { input, .. } => {
                Self::collect_scan_rels(input, out);
            }
            RirNode::Join { left, right, .. }
            | RirNode::ChainJoin { left, right, .. }
            | RirNode::Diff { left, right } => {
                Self::collect_scan_rels(left, out);
                Self::collect_scan_rels(right, out);
            }
            RirNode::GroupBy { input, .. } | RirNode::Distinct { input, .. } => {
                Self::collect_scan_rels(input, out);
            }
            RirNode::Union { inputs } => {
                for input in inputs {
                    Self::collect_scan_rels(input, out);
                }
            }
            RirNode::Fixpoint {
                base, recursive, ..
            } => {
                Self::collect_scan_rels(base, out);
                Self::collect_scan_rels(recursive, out);
            }
            RirNode::TensorMaskedJoin { rel_index, .. } => {
                for (rel_id, _) in rel_index {
                    out.push(*rel_id);
                }
            }
            // Collect from `inputs` only; the fallback subtree references the
            // same set by promoter invariant.
            RirNode::MultiWayJoin { inputs, .. } => {
                for input in inputs {
                    Self::collect_scan_rels(input, out);
                }
            }
        }
    }

    pub(crate) fn rewrite_scan_nth(
        node: &RirNode,
        target: RelId,
        nth: usize,
        replacement: RelId,
    ) -> Option<RirNode> {
        let mut remaining = nth;
        let (rewritten, replaced) =
            Self::rewrite_scan_nth_impl(node, target, &mut remaining, replacement);
        replaced.then_some(rewritten)
    }

    fn rewrite_scan_nth_impl(
        node: &RirNode,
        target: RelId,
        remaining: &mut usize,
        replacement: RelId,
    ) -> (RirNode, bool) {
        match node {
            RirNode::Unit => (RirNode::Unit, false),
            RirNode::Scan { rel } => {
                if *rel == target {
                    if *remaining == 0 {
                        // Replace exactly one occurrence per `rewrite_scan_nth`
                        // call, then mark this walk "done" via the
                        // `usize::MAX` sentinel so subsequent matches in the
                        // same walk do NOT replace again. Without this, a body
                        // with 2+ same-predicate recursive Scans would have
                        // ALL occurrences after `nth` overwritten when the
                        // caller intended only the `nth`-th to be substituted.
                        *remaining = usize::MAX;
                        return (RirNode::Scan { rel: replacement }, true);
                    }
                    if *remaining != usize::MAX {
                        *remaining -= 1;
                    }
                }
                (node.clone(), false)
            }

            RirNode::Filter { input, predicate } => {
                let (new_input, replaced) =
                    Self::rewrite_scan_nth_impl(input, target, remaining, replacement);
                (
                    RirNode::Filter {
                        input: Box::new(new_input),
                        predicate: predicate.clone(),
                    },
                    replaced,
                )
            }

            RirNode::Project { input, columns } => {
                let (new_input, replaced) =
                    Self::rewrite_scan_nth_impl(input, target, remaining, replacement);
                (
                    RirNode::Project {
                        input: Box::new(new_input),
                        columns: columns.clone(),
                    },
                    replaced,
                )
            }

            RirNode::Join {
                left,
                right,
                left_keys,
                right_keys,
                join_type,
            } => {
                let (new_left, replaced_left) =
                    Self::rewrite_scan_nth_impl(left, target, remaining, replacement);
                if replaced_left {
                    return (
                        RirNode::Join {
                            left: Box::new(new_left),
                            right: right.clone(),
                            left_keys: left_keys.clone(),
                            right_keys: right_keys.clone(),
                            join_type: *join_type,
                        },
                        true,
                    );
                }
                let (new_right, replaced_right) =
                    Self::rewrite_scan_nth_impl(right, target, remaining, replacement);
                (
                    RirNode::Join {
                        left: Box::new(new_left),
                        right: Box::new(new_right),
                        left_keys: left_keys.clone(),
                        right_keys: right_keys.clone(),
                        join_type: *join_type,
                    },
                    replaced_right,
                )
            }

            RirNode::GroupBy {
                input,
                key_cols,
                aggs,
            } => {
                let (new_input, replaced) =
                    Self::rewrite_scan_nth_impl(input, target, remaining, replacement);
                (
                    RirNode::GroupBy {
                        input: Box::new(new_input),
                        key_cols: key_cols.clone(),
                        aggs: aggs.clone(),
                    },
                    replaced,
                )
            }

            RirNode::Union { inputs } => {
                let mut replaced_any = false;
                let mut new_inputs = Vec::with_capacity(inputs.len());
                for input in inputs {
                    let (new_input, replaced) =
                        Self::rewrite_scan_nth_impl(input, target, remaining, replacement);
                    replaced_any |= replaced;
                    new_inputs.push(new_input);
                }
                (RirNode::Union { inputs: new_inputs }, replaced_any)
            }

            RirNode::Distinct { input, key_cols } => {
                let (new_input, replaced) =
                    Self::rewrite_scan_nth_impl(input, target, remaining, replacement);
                (
                    RirNode::Distinct {
                        input: Box::new(new_input),
                        key_cols: key_cols.clone(),
                    },
                    replaced,
                )
            }

            RirNode::Diff { left, right } => {
                let (new_left, replaced_left) =
                    Self::rewrite_scan_nth_impl(left, target, remaining, replacement);
                if replaced_left {
                    return (
                        RirNode::Diff {
                            left: Box::new(new_left),
                            right: right.clone(),
                        },
                        true,
                    );
                }
                let (new_right, replaced_right) =
                    Self::rewrite_scan_nth_impl(right, target, remaining, replacement);
                (
                    RirNode::Diff {
                        left: Box::new(new_left),
                        right: Box::new(new_right),
                    },
                    replaced_right,
                )
            }

            RirNode::Fixpoint {
                scc_id,
                base,
                recursive,
                delta_rel,
                full_rel,
            } => {
                let (new_base, replaced_base) =
                    Self::rewrite_scan_nth_impl(base, target, remaining, replacement);
                if replaced_base {
                    return (
                        RirNode::Fixpoint {
                            scc_id: *scc_id,
                            base: Box::new(new_base),
                            recursive: recursive.clone(),
                            delta_rel: *delta_rel,
                            full_rel: *full_rel,
                        },
                        true,
                    );
                }
                let (new_recursive, replaced_recursive) =
                    Self::rewrite_scan_nth_impl(recursive, target, remaining, replacement);
                (
                    RirNode::Fixpoint {
                        scc_id: *scc_id,
                        base: Box::new(new_base),
                        recursive: Box::new(new_recursive),
                        delta_rel: *delta_rel,
                        full_rel: *full_rel,
                    },
                    replaced_recursive,
                )
            }
            RirNode::TensorMaskedJoin { .. } => {
                // TensorMaskedJoin is a leaf node — no child scans to rewrite.
                (node.clone(), false)
            }
            RirNode::ChainJoin {
                left,
                right,
                left_key,
                right_key,
                output_columns,
                fallback,
            } => {
                let starting_remaining = *remaining;
                let mut inputs_remaining = starting_remaining;
                let (new_left, replaced_left) =
                    Self::rewrite_scan_nth_impl(left, target, &mut inputs_remaining, replacement);
                let (new_right, replaced_right) =
                    Self::rewrite_scan_nth_impl(right, target, &mut inputs_remaining, replacement);
                let mut fallback_remaining = starting_remaining;
                let (new_fallback, fallback_replaced) = Self::rewrite_scan_nth_impl(
                    fallback,
                    target,
                    &mut fallback_remaining,
                    replacement,
                );
                *remaining = inputs_remaining;
                (
                    RirNode::ChainJoin {
                        left: Box::new(new_left),
                        right: Box::new(new_right),
                        left_key: *left_key,
                        right_key: *right_key,
                        output_columns: output_columns.clone(),
                        fallback: Box::new(new_fallback),
                    },
                    replaced_left || replaced_right || fallback_replaced,
                )
            }
            // Rewrite `inputs` and `fallback` with SEPARATE `remaining`
            // counter copies. Both views are the same logical body, so each
            // must independently target the N-th occurrence. Sharing one
            // counter across the two walks contaminated the fallback's count
            // by the inputs' consumed matches, which produced
            // wrong-occurrence substitutions on self-recursive bodies. The
            // outer caller's `remaining` is updated to whatever the inputs
            // walk consumed, so siblings of this MultiWayJoin (rare; typically
            // wrapped in Project) see consistent counting.
            RirNode::MultiWayJoin {
                inputs,
                slot_vars,
                output_columns,
                fallback,
                plan,
                var_order,
            } => {
                let starting_remaining = *remaining;
                let mut inputs_remaining = starting_remaining;
                let mut new_inputs = Vec::with_capacity(inputs.len());
                let mut any_replaced = false;
                let mut replaced_input_idx = None;
                for (idx, inp) in inputs.iter().enumerate() {
                    let (new_inp, replaced) = Self::rewrite_scan_nth_impl(
                        inp,
                        target,
                        &mut inputs_remaining,
                        replacement,
                    );
                    any_replaced |= replaced;
                    if replaced {
                        replaced_input_idx = Some(idx);
                    }
                    new_inputs.push(new_inp);
                }
                let mut fallback_remaining = starting_remaining;
                let (new_fallback, fallback_replaced) = Self::rewrite_scan_nth_impl(
                    fallback,
                    target,
                    &mut fallback_remaining,
                    replacement,
                );
                *remaining = inputs_remaining;
                let input_count = new_inputs.len();
                (
                    RirNode::MultiWayJoin {
                        inputs: new_inputs,
                        slot_vars: slot_vars.clone(),
                        output_columns: output_columns.clone(),
                        fallback: Box::new(new_fallback),
                        plan: plan.clone(),
                        var_order: delta_outermost_var_order(
                            input_count,
                            replaced_input_idx,
                            var_order.as_ref(),
                        ),
                    },
                    any_replaced || fallback_replaced,
                )
            }
        }
    }
}

#[cfg(test)]
fn delta_test_provider() -> Result<Option<std::sync::Arc<xlog_cuda::CudaKernelProvider>>> {
    use xlog_core::MemoryBudget;
    use xlog_cuda::CudaProviderBuilder;

    match CudaProviderBuilder::new(0, MemoryBudget::with_limit(1 << 30)).build() {
        Ok(provider) => Ok(Some(std::sync::Arc::new(provider))),
        Err(error) if std::env::var("XLOG_REQUIRE_CUDA").as_deref() != Ok("1") => {
            eprintln!("Skipping delta test because CUDA is unavailable ({error})");
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

#[test]
fn net_changes_raw_reinsertion_produces_no_changes() -> Result<()> {
    let Some(provider) = delta_test_provider()? else {
        return Ok(());
    };
    let executor = Executor::new(provider.clone());
    let schema = xlog_core::Schema::new(vec![("value".to_owned(), ScalarType::U32)]);
    let row =
        || provider.dedup_full_row(&provider.create_buffer_from_slice(&[1u32], schema.clone())?);
    let old = row()?;
    // Separate allocations force the ordinary delete-then-insert path.
    let deltas = HashMap::from([(
        "fact".to_owned(),
        RelationDelta::new(Some(row()?), Some(row()?)),
    )]);
    let input = RelationDeltaInput::Raw(&deltas);
    let applied = executor.apply_delta_to_relation_buffer(Some(&old), &deltas["fact"], "fact")?;
    assert!(applied.empty_before_insert);
    assert!(!applied.is_disjoint_replacement(input));
    let (net, _) = executor.net_base_changes("fact", &applied, input)?;
    assert!(net.insert.is_none() && net.delete.is_none());
    assert_eq!(
        provider.download_column::<u32>(&applied.updated, 0)?,
        vec![1]
    );
    Ok(())
}

#[test]
fn net_changes_coalesced_replacements_require_empty_survivors() -> Result<()> {
    let Some(provider) = delta_test_provider()? else {
        return Ok(());
    };
    let executor = Executor::new(provider.clone());
    let schema = xlog_core::Schema::new(vec![("value".to_owned(), ScalarType::U32)]);
    let raw = |values: &[u32]| provider.create_buffer_from_slice(values, schema.clone());
    let old = provider.dedup_full_row(&raw(&[1, 2])?)?;
    let check = |insert: &[u32],
                 delete: &[u32],
                 removed: &[u32],
                 added: &[u32],
                 reads|
     -> Result<()> {
        let delta = RelationDelta::new(Some(raw(insert)?), Some(raw(delete)?));
        let (batch, _) = super::CoalescedRelationDeltas::from_ordered(
            &provider,
            vec![("fact".to_owned(), delta)],
            &Default::default(),
        )?;
        assert_eq!(batch.canceled_rows(), 1);
        let input = RelationDeltaInput::Coalesced(&batch);
        let applied =
            executor.apply_delta_to_relation_buffer(Some(&old), &input.deltas()["fact"], "fact")?;
        provider.reset_untracked_metadata_dtoh_count();
        provider.enable_strict_deterministic_d2h();
        let (net, _) = executor.net_base_changes("fact", &applied, input)?;
        provider.disable_strict_deterministic_d2h();
        assert_eq!(provider.deterministic_d2h_violation_count(), 0);
        assert_eq!(provider.untracked_metadata_dtoh_count(), reads);
        let read = |rows: Option<CudaBuffer>| provider.download_column::<u32>(&rows.unwrap(), 0);
        assert_eq!(read(net.delete)?, removed);
        assert_eq!(read(net.insert)?, added);
        Ok(())
    };
    // Cancel 9, ignore the absent 7 and deduplicate 3. No old rows survive.
    check(&[4, 3, 9, 3], &[2, 1, 7, 9], &[1, 2], &[3, 4], 0)?;
    // The surviving 1 is also inserted. Neither side of the change contains it.
    check(&[1, 3, 9, 3], &[2, 7, 9], &[2], &[3], 2)?;
    Ok(())
}

#[test]
fn net_changes_use_logical_set_counts_before_reading_a_reverse_difference() -> Result<()> {
    let Some(provider) = delta_test_provider()? else {
        return Ok(());
    };
    let executor = Executor::new(provider.clone());
    let schema = xlog_core::Schema::new(vec![("value".to_owned(), ScalarType::U32)]);
    let raw = |values: &[u32]| provider.create_buffer_from_slice(values, schema.clone());
    let set = |values: &[u32]| provider.dedup_full_row(&raw(values)?);
    let read = |rows: &Option<CudaBuffer>| {
        rows.as_ref()
            .map(|b| provider.download_column::<u32>(b, 0))
            .transpose()
    };
    let check =
        |old: &CudaBuffer, new: &CudaBuffer, removed: &[u32], added: &[u32], reads| -> Result<()> {
            provider.reset_untracked_metadata_dtoh_count();
            provider.enable_strict_deterministic_d2h();
            let delta = executor.net_relation_delta(old, new, None)?;
            provider.disable_strict_deterministic_d2h();
            assert_eq!(provider.deterministic_d2h_violation_count(), 0);
            assert_eq!(provider.untracked_metadata_dtoh_count(), reads);
            assert_eq!(
                read(&delta.delete)?.as_deref(),
                (!removed.is_empty()).then_some(removed)
            );
            assert_eq!(
                read(&delta.insert)?.as_deref(),
                (!added.is_empty()).then_some(added)
            );
            Ok(())
        };
    let old = set(&[1, 2, 3])?;
    check(&old, &provider.retain_buffer_shallow(&old)?, &[], &[], 0)?;
    check(&old, &set(&[3, 1, 2])?, &[], &[], 1)?;
    check(&old, &set(&[5, 4])?, &[1, 2, 3], &[4, 5], 1)?;
    check(&old, &set(&[3, 4])?, &[1, 2], &[4], 2)?;
    check(&old, &set(&[1, 2, 3, 4])?, &[], &[4], 2)?;
    let subset = provider.diff_gpu(&old, &set(&[1])?)?;
    assert_eq!(subset.num_rows(), 3);
    assert_eq!(subset.cached_row_count(), None);
    // One read for the cold padded input, one for the forward difference.
    check(&old, &subset, &[1], &[], 2)?;
    check(&old, &subset, &[1], &[], 1)?;
    Ok(())
}

#[test]
fn net_changes_require_unique_inputs_for_cardinality_inference() -> Result<()> {
    let Some(provider) = delta_test_provider()? else {
        return Ok(());
    };
    let executor = Executor::new(provider.clone());
    let schema = xlog_core::Schema::new(vec![("value".to_owned(), ScalarType::U32)]);
    let repeated = provider.create_buffer_from_slice(&[1_u32, 1], schema.clone())?;
    let singleton = provider.create_buffer_from_slice(&[2_u32], schema)?;
    assert!(!repeated.canonical_full_row_set_certified());
    assert!(singleton.canonical_full_row_set_certified());
    // Using the raw length of [1, 1] would lose the insertion of 2.
    // Reversing the inputs would incorrectly insert two copies of 1.
    for (old, new, removed, added) in [(&repeated, &singleton, 1, 2), (&singleton, &repeated, 2, 1)]
    {
        let delta = executor.net_relation_delta(old, new, None)?;
        assert_eq!(
            provider.download_column::<u32>(&delta.delete.unwrap(), 0)?,
            [removed]
        );
        assert_eq!(
            provider.download_column::<u32>(&delta.insert.unwrap(), 0)?,
            [added]
        );
    }
    let mut different_type = provider.retain_buffer_shallow(&singleton)?;
    different_type.set_schema(xlog_core::Schema::new(vec![(
        "value".to_owned(),
        ScalarType::F32,
    )]));
    assert!(executor
        .net_relation_delta(&singleton, &different_type, None)
        .is_err());
    Ok(())
}

#[test]
fn net_changes_for_nullary_relations_preserve_truth() -> Result<()> {
    let Some(provider) = delta_test_provider()? else {
        return Ok(());
    };
    let executor = Executor::new(provider.clone());
    let truth = |rows| provider.create_zero_arity_buffer(xlog_core::Schema::new(Vec::new()), rows);
    for a in 0..=1 {
        for b in 0..=1 {
            let net = executor.net_relation_delta(&truth(a)?, &truth(b)?, None)?;
            for (rows, present) in [(net.insert, b > a), (net.delete, a > b)] {
                assert_eq!(rows.is_some(), present);
                if let Some(rows) = rows {
                    assert_eq!(rows.arity(), 0);
                    assert_eq!(provider.validated_logical_row_count(&rows)?, 1);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn padded_delete_triggers_deletion_planning_only_for_live_rows() -> Result<()> {
    let Some(provider) = delta_test_provider()? else {
        return Ok(());
    };
    let mut compiler = xlog_logic::Compiler::new();
    let plan = compiler.compile("pred fact(u32). pred visible(u32). visible(X) :- fact(X).")?;
    let mut executor = Executor::new(provider.clone());
    for (name, id) in compiler.rel_ids() {
        executor.register_relation(*id, name);
    }
    let facts = |values: &[u32]| {
        provider.create_buffer_from_u32_columns(&[values], compiler.schemas()["fact"].clone())
    };
    executor.put_relation("fact", facts(&[1, 2])?);
    executor.execute_plan(&plan)?;

    let all = facts(&[1, 2])?;
    for (keep, expected_delete) in [(&[1, 2][..], false), (&[2][..], true)] {
        let delete = provider.diff_gpu(&all, &facts(keep)?)?;
        assert_eq!(delete.num_rows(), 2);
        assert!(delete.cached_row_count().is_none());
        let delta = RelationDelta::new(None, Some(delete));
        let updates = HashMap::from([("fact".to_string(), delta)]);
        let stats = executor.apply_deltas_and_recompute(&plan, &updates)?;
        assert_eq!(stats.has_deletes, expected_delete);
        let visible = executor.store().get("visible").expect("derived rows");
        assert_eq!(provider.download_column::<u32>(visible, 0)?, keep);
    }
    Ok(())
}

#[cfg(test)]
mod multiway_walker_tests {
    //! Walker arm coverage for `MultiWayJoin` in the rewrite module.
    //! `contains_non_monotonic_ops` is a nested `fn` inside an `Executor`
    //! method and is not directly callable; its arm is exercised through
    //! integration tests. The two `pub(crate)` walkers below are testable in
    //! isolation.

    use super::*;
    use xlog_ir::rir::ProjectExpr;

    fn triangle_multiway(a: RelId, b: RelId, c: RelId) -> RirNode {
        let scan_a = RirNode::Scan { rel: a };
        let scan_b = RirNode::Scan { rel: b };
        let scan_c = RirNode::Scan { rel: c };
        let inner = RirNode::Join {
            left: Box::new(scan_a.clone()),
            right: Box::new(scan_b.clone()),
            left_keys: vec![1],
            right_keys: vec![0],
            join_type: JoinType::Inner,
        };
        let outer = RirNode::Join {
            left: Box::new(inner),
            right: Box::new(scan_c.clone()),
            left_keys: vec![0, 3],
            right_keys: vec![0, 1],
            join_type: JoinType::Inner,
        };
        let fallback = RirNode::Project {
            input: Box::new(outer),
            columns: vec![
                ProjectExpr::Column(0),
                ProjectExpr::Column(1),
                ProjectExpr::Column(3),
            ],
        };
        RirNode::MultiWayJoin {
            inputs: vec![scan_a, scan_b, scan_c],
            slot_vars: vec![
                vec![Some(0), Some(1)],
                vec![Some(1), Some(2)],
                vec![Some(0), Some(2)],
            ],
            output_columns: vec![
                ProjectExpr::Column(0),
                ProjectExpr::Column(1),
                ProjectExpr::Column(3),
            ],
            fallback: Box::new(fallback),
            plan: None,
            var_order: None,
        }
    }

    #[test]
    fn collect_scan_rels_walks_multiway_inputs_only() {
        let node = triangle_multiway(RelId(10), RelId(20), RelId(30));
        let mut out = Vec::new();
        Executor::collect_scan_rels(&node, &mut out);
        // One entry per input slot; fallback is NOT walked (would
        // double-count to 6 entries if it were).
        assert_eq!(out.len(), 3, "expected 3 scan rels, got: {:?}", out);
        assert!(out.contains(&RelId(10)));
        assert!(out.contains(&RelId(20)));
        assert!(out.contains(&RelId(30)));
    }

    /// Input/fallback symmetric rewrite semantic: `RelId(10)` appears once in
    /// `inputs[0]` AND once inside `fallback` (the outer join's leftmost leaf).
    /// Both copies are the 0-th occurrence in their respective walks. Because
    /// inputs and fallback are two views of the same logical body, `occ=0`
    /// substitutes BOTH copies.
    ///
    /// `occ=1` returns `None` because `RelId(10)` has only ONE
    /// occurrence per view; there is no 2nd occurrence to substitute.
    #[test]
    fn rewrite_scan_nth_rewrites_inputs_and_fallback() {
        let node = triangle_multiway(RelId(10), RelId(20), RelId(30));

        // occ=0 substitutes input[0] AND fallback's leftmost leaf.
        let rewritten =
            Executor::rewrite_scan_nth(&node, RelId(10), 0, RelId(99)).expect("occ=0 must succeed");
        match rewritten {
            RirNode::MultiWayJoin {
                inputs, fallback, ..
            } => {
                // Input[0] is the replacement.
                assert!(matches!(inputs[0], RirNode::Scan { rel: RelId(99) }));
                // Inputs[1] and [2] are unchanged.
                assert!(matches!(inputs[1], RirNode::Scan { rel: RelId(20) }));
                assert!(matches!(inputs[2], RirNode::Scan { rel: RelId(30) }));
                // Fallback's RelId(10) leaf is now RelId(99); no
                // RelId(10) remains in the fallback.
                fn find_rel(n: &RirNode, target: RelId) -> bool {
                    match n {
                        RirNode::Scan { rel } => *rel == target,
                        RirNode::Project { input, .. } => find_rel(input, target),
                        RirNode::Join { left, right, .. } => {
                            find_rel(left, target) || find_rel(right, target)
                        }
                        _ => false,
                    }
                }
                assert!(
                    find_rel(&fallback, RelId(99)),
                    "fallback must contain RelId(99) at the 0-th occurrence position"
                );
                assert!(
                    !find_rel(&fallback, RelId(10)),
                    "fallback must NOT contain RelId(10) — the only occurrence was substituted"
                );
            }
            _ => panic!("expected MultiWayJoin after rewrite"),
        }

        // occ=1 returns None: RelId(10) appears only once per view.
        assert!(
            Executor::rewrite_scan_nth(&node, RelId(10), 1, RelId(99)).is_none(),
            "occ=1 must return None — RelId(10) has only 1 occurrence per view"
        );
    }

    /// MultiWayJoin shape-agnosticism guard.
    ///
    /// The earliest promoter path was triangle-only; later paths add 4-input
    /// shapes. The walker arms in `collect_scan_rels` and
    /// `rewrite_scan_nth_impl` must NOT hard-code `inputs.len() == 3`.
    /// Synthesize a 4-input `MultiWayJoin` directly and exercise the walker.
    /// This test does NOT execute the IR through the runtime; it only pins the
    /// walker's contract.
    fn fourway_multiway(a: RelId, b: RelId, c: RelId, d: RelId) -> RirNode {
        // Synthetic 4-cycle slot_vars [[A,B],[B,C],[C,D],[A,D]] with
        // a stub fallback whose Scan leaves repeat each rel once.
        let inner1 = RirNode::Join {
            left: Box::new(RirNode::Scan { rel: a }),
            right: Box::new(RirNode::Scan { rel: b }),
            left_keys: vec![1],
            right_keys: vec![0],
            join_type: JoinType::Inner,
        };
        let inner2 = RirNode::Join {
            left: Box::new(inner1),
            right: Box::new(RirNode::Scan { rel: c }),
            left_keys: vec![3],
            right_keys: vec![0],
            join_type: JoinType::Inner,
        };
        let outer = RirNode::Join {
            left: Box::new(inner2),
            right: Box::new(RirNode::Scan { rel: d }),
            left_keys: vec![0, 5],
            right_keys: vec![0, 1],
            join_type: JoinType::Inner,
        };
        let fallback = RirNode::Project {
            input: Box::new(outer),
            columns: vec![
                xlog_ir::rir::ProjectExpr::Column(0),
                xlog_ir::rir::ProjectExpr::Column(1),
                xlog_ir::rir::ProjectExpr::Column(3),
                xlog_ir::rir::ProjectExpr::Column(5),
            ],
        };
        RirNode::MultiWayJoin {
            inputs: vec![
                RirNode::Scan { rel: a },
                RirNode::Scan { rel: b },
                RirNode::Scan { rel: c },
                RirNode::Scan { rel: d },
            ],
            slot_vars: vec![
                vec![Some(0), Some(1)],
                vec![Some(1), Some(2)],
                vec![Some(2), Some(3)],
                vec![Some(0), Some(3)],
            ],
            output_columns: vec![
                xlog_ir::rir::ProjectExpr::Column(0),
                xlog_ir::rir::ProjectExpr::Column(1),
                xlog_ir::rir::ProjectExpr::Column(2),
                xlog_ir::rir::ProjectExpr::Column(3),
            ],
            fallback: Box::new(fallback),
            plan: None,
            var_order: None,
        }
    }

    #[test]
    fn collect_scan_rels_handles_4_inputs() {
        let node = fourway_multiway(RelId(10), RelId(20), RelId(30), RelId(40));
        let mut out = Vec::new();
        Executor::collect_scan_rels(&node, &mut out);
        assert_eq!(
            out.len(),
            4,
            "expected 4 scan rels, got {} entries: {:?}",
            out.len(),
            out
        );
        for id in [10, 20, 30, 40] {
            assert!(out.contains(&RelId(id)), "RelId({}) missing", id);
        }
    }

    /// Input/fallback symmetric rewrite semantic for the 4-input shape:
    /// `RelId(40)` appears once in `inputs[3]` AND once inside `fallback` (the
    /// outer join's right scan). Both copies are the 0-th occurrence in their
    /// respective walks; the input/fallback symmetry contract makes `occ=0`
    /// substitute BOTH copies.
    ///
    /// `occ=1` returns `None` because `RelId(40)` has only ONE
    /// occurrence per view.
    #[test]
    fn rewrite_scan_nth_handles_4_inputs_and_fallback() {
        let node = fourway_multiway(RelId(10), RelId(20), RelId(30), RelId(40));

        // occ=0 substitutes input[3] AND fallback's RelId(40) leaf.
        let rewritten =
            Executor::rewrite_scan_nth(&node, RelId(40), 0, RelId(99)).expect("occ=0 must succeed");
        let RirNode::MultiWayJoin {
            inputs, fallback, ..
        } = rewritten
        else {
            panic!("expected MultiWayJoin");
        };
        // Input[3] is the replacement; inputs [0..2] unchanged.
        assert!(matches!(inputs[0], RirNode::Scan { rel: RelId(10) }));
        assert!(matches!(inputs[1], RirNode::Scan { rel: RelId(20) }));
        assert!(matches!(inputs[2], RirNode::Scan { rel: RelId(30) }));
        assert!(matches!(inputs[3], RirNode::Scan { rel: RelId(99) }));
        // Fallback's RelId(40) leaf is now RelId(99); no RelId(40)
        // remains in the fallback.
        fn find_rel(n: &RirNode, target: RelId) -> bool {
            match n {
                RirNode::Scan { rel } => *rel == target,
                RirNode::Project { input, .. } => find_rel(input, target),
                RirNode::Join { left, right, .. } => {
                    find_rel(left, target) || find_rel(right, target)
                }
                _ => false,
            }
        }
        assert!(
            find_rel(&fallback, RelId(99)),
            "fallback must contain RelId(99) at the 0-th occurrence position"
        );
        assert!(
            !find_rel(&fallback, RelId(40)),
            "fallback must NOT contain RelId(40) — the only occurrence was substituted"
        );

        // occ=1 returns None: RelId(40) appears only once per view.
        assert!(
            Executor::rewrite_scan_nth(&node, RelId(40), 1, RelId(99)).is_none(),
            "occ=1 must return None — RelId(40) has only 1 occurrence per view"
        );
    }

    #[test]
    fn delta_outermost_leader_selection_rebinds_triangle_variant() {
        let node = triangle_multiway(RelId(10), RelId(20), RelId(30));
        let rewritten =
            Executor::rewrite_scan_nth(&node, RelId(20), 0, RelId(99)).expect("rewrite must hit");
        let RirNode::MultiWayJoin { var_order, .. } = rewritten else {
            panic!("expected MultiWayJoin");
        };
        let var_order = var_order.expect("rewritten input 1 must become leader");
        assert_eq!(var_order.leader_idx, 1);
        assert_eq!(var_order.lookup_perms.len(), 2);
        assert_eq!(var_order.lookup_perms[0].input_idx, 2);
        assert_eq!(var_order.lookup_perms[1].input_idx, 0);
    }

    #[test]
    fn delta_outermost_leader_selection_rebinds_4cycle_variant() {
        let node = fourway_multiway(RelId(10), RelId(20), RelId(30), RelId(40));
        let rewritten =
            Executor::rewrite_scan_nth(&node, RelId(40), 0, RelId(99)).expect("rewrite must hit");
        let RirNode::MultiWayJoin { var_order, .. } = rewritten else {
            panic!("expected MultiWayJoin");
        };
        let var_order = var_order.expect("rewritten input 3 must become leader");
        assert_eq!(var_order.leader_idx, 3);
        assert_eq!(var_order.lookup_perms.len(), 3);
        assert_eq!(var_order.lookup_perms[0].input_idx, 0);
        assert_eq!(var_order.lookup_perms[1].input_idx, 1);
        assert_eq!(var_order.lookup_perms[2].input_idx, 2);
    }
}

#[cfg(test)]
mod rewrite_scan_nth_occurrence_identity_tests {
    //! `rewrite_scan_nth` occurrence-identity preservation. The scan-case
    //! sentinel after replacement and the `MultiWayJoin` arm's separate
    //! `remaining` counters for inputs vs fallback ensure:
    //!
    //! 1. For a body with N same-predicate occurrences, calling
    //!    `rewrite_scan_nth(body, target, occ=k, replacement)` substitutes
    //!    EXACTLY ONE occurrence (the k-th) — not 0, not >1.
    //!
    //! 2. For a `MultiWayJoin` whose `inputs` and `fallback` both contain
    //!    the target, occ=k substitutes the k-th occurrence INDEPENDENTLY
    //!    in inputs AND in fallback (both views share the same logical
    //!    body; both must reflect the same logical rewrite).
    //!
    //! Fixed behavior bugs:
    //! - Scan case early-returned on match without decrementing
    //!   `remaining`, so subsequent matches in the same walk would also
    //!   replace at remaining==0.
    //! - MultiWayJoin arm shared `&mut remaining` across the inputs walk
    //!   and the subsequent fallback walk; the fallback walk's counter
    //!   was contaminated by inputs' consumption.
    //!
    //! Both bugs were latent on distinct-recursive-predicate fixtures and
    //! manifest on same-predicate self-recursive bodies with multiple target
    //! occurrences.

    use super::*;
    use xlog_ir::rir::ProjectExpr;
    use xlog_ir::JoinType;

    fn chain_join(left_rel: RelId, right_rel: RelId) -> RirNode {
        let left = RirNode::Scan { rel: left_rel };
        let right = RirNode::Scan { rel: right_rel };
        let fallback = RirNode::Project {
            input: Box::new(RirNode::Join {
                left: Box::new(left.clone()),
                right: Box::new(right.clone()),
                left_keys: vec![1],
                right_keys: vec![0],
                join_type: JoinType::Inner,
            }),
            columns: vec![ProjectExpr::Column(0), ProjectExpr::Column(3)],
        };
        RirNode::ChainJoin {
            left: Box::new(left),
            right: Box::new(right),
            left_key: 1,
            right_key: 0,
            output_columns: vec![ProjectExpr::Column(0), ProjectExpr::Column(3)],
            fallback: Box::new(fallback),
        }
    }

    /// Build a synthetic `MultiWayJoin` whose `inputs` are 3 same-
    /// predicate Scans (`Scan { rel: target_rel }` × 3) plus a fallback
    /// that mirrors the same 3 Scans inside a left-deep Join chain.
    /// This is the structural shape of a self-recursive triangle body
    /// like `tri(X,Y,Z) :- p(X,Y), p(Y,Z), p(X,Z)` after promotion: 3
    /// inputs slots all targeting `p`, fallback containing 3 `p` Scans
    /// in the binary-join expansion. The fallback's left-deep Join
    /// produces canonical depth-first walk order
    /// `[innermost-left, inner-right, outer-right]` — matching the
    /// inputs' left-to-right order, so the k-th input occurrence and
    /// the k-th fallback occurrence correspond to the same logical
    /// body slot.
    fn three_same_predicate_multiway(target_rel: RelId) -> RirNode {
        let inputs = vec![
            RirNode::Scan { rel: target_rel },
            RirNode::Scan { rel: target_rel },
            RirNode::Scan { rel: target_rel },
        ];
        let inner = RirNode::Join {
            left: Box::new(RirNode::Scan { rel: target_rel }),
            right: Box::new(RirNode::Scan { rel: target_rel }),
            left_keys: vec![1],
            right_keys: vec![0],
            join_type: JoinType::Inner,
        };
        let outer = RirNode::Join {
            left: Box::new(inner),
            right: Box::new(RirNode::Scan { rel: target_rel }),
            left_keys: vec![0, 3],
            right_keys: vec![0, 1],
            join_type: JoinType::Inner,
        };
        let fallback = RirNode::Project {
            input: Box::new(outer),
            columns: vec![
                ProjectExpr::Column(0),
                ProjectExpr::Column(1),
                ProjectExpr::Column(3),
            ],
        };
        RirNode::MultiWayJoin {
            inputs,
            slot_vars: vec![
                vec![Some(0), Some(1)],
                vec![Some(1), Some(2)],
                vec![Some(0), Some(2)],
            ],
            output_columns: vec![
                ProjectExpr::Column(0),
                ProjectExpr::Column(1),
                ProjectExpr::Column(2),
            ],
            fallback: Box::new(fallback),
            plan: None,
            var_order: None,
        }
    }

    /// Walk a body depth-first / left-first and collect every Scan
    /// RelId in encounter order. For a `MultiWayJoin`, walks `inputs`
    /// in order then `fallback`. Used by the regression tests to
    /// assert EXACT post-rewrite positional identity.
    fn collect_scans_in_order(node: &RirNode, out: &mut Vec<RelId>) {
        match node {
            RirNode::Unit => {}
            RirNode::Scan { rel } => out.push(*rel),
            RirNode::Filter { input, .. }
            | RirNode::Project { input, .. }
            | RirNode::GroupBy { input, .. }
            | RirNode::Distinct { input, .. } => collect_scans_in_order(input, out),
            RirNode::Join { left, right, .. } | RirNode::Diff { left, right } => {
                collect_scans_in_order(left, out);
                collect_scans_in_order(right, out);
            }
            RirNode::ChainJoin {
                left,
                right,
                fallback,
                ..
            } => {
                collect_scans_in_order(left, out);
                collect_scans_in_order(right, out);
                collect_scans_in_order(fallback, out);
            }
            RirNode::Union { inputs } => {
                for n in inputs {
                    collect_scans_in_order(n, out);
                }
            }
            RirNode::Fixpoint {
                base, recursive, ..
            } => {
                collect_scans_in_order(base, out);
                collect_scans_in_order(recursive, out);
            }
            RirNode::TensorMaskedJoin { rel_index, .. } => {
                for (rid, _) in rel_index {
                    out.push(*rid);
                }
            }
            RirNode::MultiWayJoin {
                inputs, fallback, ..
            } => {
                for inp in inputs {
                    collect_scans_in_order(inp, out);
                }
                collect_scans_in_order(fallback, out);
            }
        }
    }

    #[test]
    fn chain_join_rewrite_scan_nth_updates_dispatch_shape_and_fallback() {
        let target = RelId(7);
        let delta = RelId(700);
        let body = chain_join(target, RelId(8));
        let rewritten =
            Executor::rewrite_scan_nth(&body, target, 0, delta).expect("target scan must rewrite");

        let mut scans = Vec::new();
        collect_scans_in_order(&rewritten, &mut scans);
        assert_eq!(
            scans,
            vec![delta, RelId(8), delta, RelId(8)],
            "ChainJoin dispatch inputs and fallback must target the same occurrence"
        );

        let RirNode::ChainJoin { left, fallback, .. } = rewritten else {
            panic!("expected rewritten ChainJoin");
        };
        assert!(matches!(left.as_ref(), RirNode::Scan { rel } if *rel == delta));
        let RirNode::Project { input, .. } = fallback.as_ref() else {
            panic!("expected ChainJoin fallback Project");
        };
        let RirNode::Join { left, .. } = input.as_ref() else {
            panic!("expected ChainJoin fallback Join");
        };
        assert!(matches!(left.as_ref(), RirNode::Scan { rel } if *rel == delta));
    }

    /// Regression pin: with 3 occurrences of `target` in `inputs`
    /// and 3 in `fallback`, the sentinel/separate-counter fix BOTH
    /// applied makes occ=k substitute the k-th occurrence in
    /// **inputs walk order** AND the k-th occurrence in **fallback
    /// walk order** — and ONLY those two positions; all other
    /// occurrences remain unchanged.
    ///
    /// This test asserts EXACT positional identity (not just total
    /// replacement count). A broken implementation that always
    /// rewrites occurrence 0 for every occ would pass a count-only
    /// check but fails this positional assertion.
    #[test]
    fn rewrite_scan_nth_replaces_exact_kth_occurrence_in_inputs_and_fallback() {
        let target = RelId(7);
        let body = three_same_predicate_multiway(target);

        // Pre-rewrite: 6 Scans of target in canonical walk order.
        // [input[0], input[1], input[2], fallback's innermost-left,
        //  fallback's inner-right, fallback's outer-right].
        let mut pre = Vec::new();
        collect_scans_in_order(&body, &mut pre);
        assert_eq!(
            pre,
            vec![target, target, target, target, target, target],
            "pre-rewrite: 6 target Scans in canonical walk order"
        );

        // For each occ in {0, 1, 2}, the k-th occurrence in the
        // INPUTS walk AND the k-th occurrence in the FALLBACK walk
        // are replaced — and nothing else.
        for occ in 0..3 {
            // Use a distinct RelId per occ so a buggy implementation
            // that always rewrites occurrence 0 for every occ would
            // produce a different post-rewrite Scan order than
            // expected.
            let replacement = RelId(100 + occ as u32);
            let rewritten = Executor::rewrite_scan_nth(&body, target, occ, replacement)
                .unwrap_or_else(|| panic!("occ={} must succeed", occ));

            let mut post = Vec::new();
            collect_scans_in_order(&rewritten, &mut post);

            // Build expected sequence: positions 0..3 = inputs walk,
            // positions 3..6 = fallback walk. Position `occ` in each
            // half becomes `replacement`; all others remain `target`.
            let mut expected = vec![target; 6];
            expected[occ] = replacement; // k-th input occurrence
            expected[3 + occ] = replacement; // k-th fallback occurrence

            assert_eq!(
                post, expected,
                "occ={}: post-rewrite Scan order must replace EXACTLY the k-th occurrence in inputs AND fallback; got {:?}, expected {:?}",
                occ, post, expected
            );
        }
    }

    /// Regression pin: occ=0 of a target appearing in input[0] AND
    /// in fallback's leftmost leaf substitutes BOTH copies (input/
    /// fallback symmetry). Locks the "logical body shared between inputs and
    /// fallback" semantic.
    ///
    /// This test asserts the EXACT post-rewrite shape (input[0]
    /// becomes replacement; the rest of the inputs+fallback structure
    /// is identical to pre-rewrite except fallback's leftmost-Scan
    /// becomes replacement). Complementary to
    /// `rewrite_scan_nth_replaces_exact_kth_occurrence_in_inputs_and_fallback`
    /// above which exercises occ ∈ {0, 1, 2}; this test is the
    /// focused occ=0 cert.
    #[test]
    fn rewrite_scan_nth_input_fallback_symmetry_at_occ_0() {
        let target = RelId(7);
        let replacement = RelId(99);
        let body = three_same_predicate_multiway(target);

        let rewritten =
            Executor::rewrite_scan_nth(&body, target, 0, replacement).expect("occ=0 must succeed");

        match rewritten {
            RirNode::MultiWayJoin {
                inputs, fallback, ..
            } => {
                // input[0] must be the replacement (the 0th occurrence
                // in inputs).
                assert!(
                    matches!(inputs[0], RirNode::Scan { rel } if rel == replacement),
                    "input[0] must be replacement; got {:?}",
                    inputs[0]
                );
                // input[1] and input[2] must remain the original target.
                assert!(matches!(inputs[1], RirNode::Scan { rel } if rel == target));
                assert!(matches!(inputs[2], RirNode::Scan { rel } if rel == target));
                // Fallback walk order: [innermost-left, inner-right,
                // outer-right]. occ=0 must replace the innermost-left
                // (position 0 in fallback walk) ONLY.
                let mut fallback_scans = Vec::new();
                collect_scans_in_order(&fallback, &mut fallback_scans);
                assert_eq!(
                    fallback_scans,
                    vec![replacement, target, target],
                    "fallback walk order: occ=0 must replace position 0 only"
                );
            }
            _ => panic!("expected MultiWayJoin after rewrite"),
        }
    }
}
