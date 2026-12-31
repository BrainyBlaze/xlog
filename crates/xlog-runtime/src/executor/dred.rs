//! GPU-native Delete-and-Rederive (DRed) incremental view maintenance.
//!
//! Replaces full-SCC recomputation on deletions for positive monotone SCCs
//! (both non-recursive and recursive) using three phases:
//! 1. **Over-delete**: propagate base deletion deltas through rule bodies against
//!    the pre-update relation state (`R_old`) to a fixpoint to bound every
//!    derived tuple whose derivation tree was broken.
//! 2. **Subtract**: compute surviving extensions `R_surviving = R_old \ O`.
//! 3. **Rederive + Insert**: rederive over-deleted tuples that retain alternative
//!    proofs from `(R_new, R_surviving)` and propagate new insertions to fixpoint.
//!
//! Non-monotone SCCs (anti-join, left-outer join, diff, group-by) and their
//! dependents continue to use full SCC recomputation for exactness.

use std::collections::{BTreeSet, HashMap, HashSet};

use xlog_core::{resolve_bool, RelId, Result, Schema, XlogError};
use xlog_cuda::CudaBuffer;
use xlog_ir::{CompiledRule, ExecutionPlan, JoinType, RirNode};

use crate::RelationStore;

use super::Executor;

/// Kill switch disabling DRed incremental deletion maintenance and forcing full
/// recomputation of affected SCCs whenever any base relation deletes rows.
pub const ENV_DISABLE_DRED_IVM: &str = "XLOG_DISABLE_DRED_IVM";

pub(crate) fn dred_ivm_enabled() -> Result<bool> {
    Ok(!resolve_bool(None, ENV_DISABLE_DRED_IVM, false)?)
}

/// Returns `true` when `node` contains a non-monotonic relational operator that
/// disqualifies the enclosing SCC from monotone DRed incremental maintenance.
pub(crate) fn contains_non_monotonic_ops(node: &RirNode) -> bool {
    match node {
        RirNode::Unit | RirNode::Scan { .. } => false,
        RirNode::Filter { input, .. }
        | RirNode::Project { input, .. }
        | RirNode::Distinct { input, .. } => contains_non_monotonic_ops(input),
        RirNode::Union { inputs } => inputs.iter().any(contains_non_monotonic_ops),
        RirNode::GroupBy { .. } | RirNode::Diff { .. } => true,
        RirNode::Join {
            left,
            right,
            join_type,
            ..
        } => {
            matches!(join_type, JoinType::Anti | JoinType::LeftOuter)
                || contains_non_monotonic_ops(left)
                || contains_non_monotonic_ops(right)
        }
        RirNode::Fixpoint {
            base, recursive, ..
        } => contains_non_monotonic_ops(base) || contains_non_monotonic_ops(recursive),
        RirNode::TensorMaskedJoin { .. } => false,
        RirNode::MultiWayJoin { fallback, .. } | RirNode::ChainJoin { fallback, .. } => {
            contains_non_monotonic_ops(fallback)
        }
    }
}

/// Returns `true` when every derivation produced by positive monotone `node`
/// strictly requires at least one tuple from `fully_deleted`, meaning that if
/// every predicate in `fully_deleted` lost 100% of its pre-update extension,
/// Phase 1 of DRed is guaranteed to over-delete 100% of `node`'s outputs.
pub(crate) fn body_strictly_requires_any_rel(
    node: &RirNode,
    fully_deleted: &HashSet<&str>,
    rel_names: &HashMap<RelId, String>,
) -> bool {
    if fully_deleted.is_empty() {
        return false;
    }
    match node {
        RirNode::Scan { rel } => rel_names
            .get(rel)
            .is_some_and(|name| fully_deleted.contains(name.as_str())),
        RirNode::Unit => false,
        RirNode::Filter { input, .. }
        | RirNode::Project { input, .. }
        | RirNode::Distinct { input, .. } => {
            body_strictly_requires_any_rel(input, fully_deleted, rel_names)
        }
        RirNode::Join {
            left,
            right,
            join_type,
            ..
        } => match join_type {
            JoinType::Inner | JoinType::Semi => {
                body_strictly_requires_any_rel(left, fully_deleted, rel_names)
                    || body_strictly_requires_any_rel(right, fully_deleted, rel_names)
            }
            JoinType::Anti | JoinType::LeftOuter => false,
        },
        RirNode::Union { inputs } => {
            !inputs.is_empty()
                && inputs
                    .iter()
                    .all(|input| body_strictly_requires_any_rel(input, fully_deleted, rel_names))
        }
        RirNode::MultiWayJoin { fallback, .. } | RirNode::ChainJoin { fallback, .. } => {
            body_strictly_requires_any_rel(fallback, fully_deleted, rel_names)
        }
        RirNode::GroupBy { .. }
        | RirNode::Diff { .. }
        | RirNode::Fixpoint { .. }
        | RirNode::TensorMaskedJoin { .. } => false,
    }
}

/// Returns `true` when a non-recursive positive monotone SCC can bypass DRed
/// Phase 1 (over-deletion) and Phase 2 (subtraction) and re-evaluate its rules
/// once from empty heads because every rule strictly depends on a lower-stratum
/// relation whose entire pre-update extension was deleted.
///
/// Rejects any SCC whose rules scan one of its own head predicates (e.g., EDB
/// carry rules `h :- h`), preserving base facts unconditionally.
pub(crate) fn can_bypass_non_recursive_dred_phases(
    rules: &[CompiledRule],
    is_recursive: bool,
    pred_set: &BTreeSet<String>,
    scanned_names: &BTreeSet<String>,
    fully_deleted_deps: &HashSet<&str>,
    rel_names: &HashMap<RelId, String>,
) -> bool {
    !is_recursive
        && !rules.is_empty()
        && !fully_deleted_deps.is_empty()
        && scanned_names.is_disjoint(pred_set)
        && rules
            .iter()
            .all(|rule| body_strictly_requires_any_rel(&rule.body, fully_deleted_deps, rel_names))
}

/// Returns `true` when every rule in `rules` is a bare identity carry rule
/// (`head :- Scan(head)`) whose head belongs to `changed_preds`.
pub(crate) fn is_pure_changed_edb_carry_scc(
    rules: &[CompiledRule],
    changed_preds: &HashSet<&str>,
    rel_names: &HashMap<RelId, String>,
) -> bool {
    !rules.is_empty()
        && rules.iter().all(|rule| {
            changed_preds.contains(rule.head.as_str())
                && matches!(
                    &rule.body,
                    RirNode::Scan { rel }
                        if rel_names
                            .get(rel)
                            .is_some_and(|name| name == rule.head.as_str())
                )
        })
}

/// Returns `true` when `rules` mixes a directly-updated base predicate with
/// non-identity defining rules, requiring conservative full recomputation.
pub(crate) fn mixes_changed_base_with_idb_rules(
    rules: &[CompiledRule],
    changed_preds: &HashSet<&str>,
    rel_names: &HashMap<RelId, String>,
) -> bool {
    rules.iter().any(|rule| {
        changed_preds.contains(rule.head.as_str())
            && !matches!(
                &rule.body,
                RirNode::Scan { rel }
                    if rel_names
                        .get(rel)
                        .is_some_and(|name| name == rule.head.as_str())
            )
    })
}

/// Classification of affected SCCs for an incremental delta update pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AffectedSccClassification {
    /// All SCCs reachable from `changed_preds`.
    pub affected: HashSet<u32>,
    /// Subset of `affected` that must be cleared and recomputed from scratch.
    pub recompute: HashSet<u32>,
}

/// Classify affected SCCs into incremental (insert-only or DRed) vs full recompute.
pub(crate) fn classify_affected_sccs(
    plan: &ExecutionPlan,
    changed_preds: &HashSet<&str>,
    rel_names: &HashMap<RelId, String>,
    has_deletes: bool,
    use_dred: bool,
) -> AffectedSccClassification {
    let mut pred_to_scc: HashMap<&str, u32> = HashMap::new();
    for scc in &plan.sccs {
        for pred in &scc.predicates {
            pred_to_scc.insert(pred.as_str(), scc.id);
        }
    }

    let mut dependents: HashMap<u32, Vec<u32>> = HashMap::new();
    for (scc_id, rules) in plan.rules_by_scc.iter().enumerate() {
        let scc_id = scc_id as u32;
        for rule in rules {
            let mut rels = Vec::new();
            Executor::collect_scan_rels(&rule.body, &mut rels);
            for rel in rels {
                let Some(name) = rel_names.get(&rel) else {
                    continue;
                };
                let Some(&dep_scc) = pred_to_scc.get(name.as_str()) else {
                    continue;
                };
                if dep_scc == scc_id {
                    continue;
                }
                dependents.entry(dep_scc).or_default().push(scc_id);
            }
        }
    }

    let mut affected: HashSet<u32> = HashSet::new();
    let mut queue: Vec<u32> = Vec::new();
    for pred in changed_preds {
        if let Some(&scc) = pred_to_scc.get(*pred) {
            if affected.insert(scc) {
                queue.push(scc);
            }
        }
    }

    while let Some(scc) = queue.pop() {
        if let Some(deps) = dependents.get(&scc) {
            for &next in deps {
                if affected.insert(next) {
                    queue.push(next);
                }
            }
        }
    }

    let mut recompute: HashSet<u32> = HashSet::new();
    if has_deletes && !use_dred {
        recompute = affected.clone();
    } else {
        for &scc_id in &affected {
            if let Some(rules) = plan.rules_by_scc.get(scc_id as usize) {
                if rules.iter().any(|r| contains_non_monotonic_ops(&r.body))
                    || mixes_changed_base_with_idb_rules(rules, changed_preds, rel_names)
                {
                    recompute.insert(scc_id);
                }
            }
        }

        // Any SCC downstream of a full-recompute SCC also recomputes so non-monotone
        // transitions never leak stale tuples into downstream monotone strata.
        let mut prop_queue: Vec<u32> = recompute.iter().copied().collect();
        while let Some(scc) = prop_queue.pop() {
            if let Some(deps) = dependents.get(&scc) {
                for &next in deps {
                    if !affected.contains(&next) {
                        continue;
                    }
                    if recompute.insert(next) {
                        prop_queue.push(next);
                    }
                }
            }
        }
    }

    AffectedSccClassification {
        affected,
        recompute,
    }
}

/// Tracks temporary `__dred_*` relations registered during one SCC pass and
/// removes them cleanly once the SCC finishes.
struct DredScratchRegistry {
    next_rel_id: u32,
    entries: Vec<(RelId, String)>,
}

impl DredScratchRegistry {
    fn new(executor: &Executor) -> Self {
        let next_rel_id = executor
            .rel_names
            .keys()
            .map(|r| r.0)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        Self {
            next_rel_id,
            entries: Vec::new(),
        }
    }

    fn allocate(&mut self, executor: &mut Executor, tag: &str, pred: &str) -> (RelId, String) {
        let rel_id = RelId(self.next_rel_id);
        self.next_rel_id = self.next_rel_id.saturating_add(1);
        let name = format!("__dred_{tag}_{pred}_{}", rel_id.0);
        executor.register_relation(rel_id, &name);
        self.entries.push((rel_id, name.clone()));
        (rel_id, name)
    }

    fn cleanup(self, executor: &mut Executor) {
        for (rel_id, name) in self.entries {
            executor.store_remove(&name);
            executor.rel_names.remove(&rel_id);
            executor.name_to_rel.remove(&name);
            executor.join_index_cache.invalidate_rel(rel_id);
        }
    }
}

impl Executor {
    /// Compute exact set intersection `A ∩ B = A \ (A \ B)` on GPU.
    fn intersect_gpu_buffers(&mut self, a: &CudaBuffer, b: &CudaBuffer) -> Result<CudaBuffer> {
        if self.buffer_row_count(a)? == 0 || self.buffer_row_count(b)? == 0 {
            return self.create_empty_buffer(a.schema().clone());
        }
        let only_in_a = self.provider.diff_gpu(a, b)?;
        if self.buffer_row_count(&only_in_a)? == 0 {
            return self.provider.retain_buffer_shallow(a);
        }
        self.provider.diff_gpu(a, &only_in_a)
    }

    /// Evaluate every rule in `rules` by substituting each individual scan occurrence
    /// of predicates present in `delta_map` with its delta relation, returning
    /// per-head candidate derivations (deduplicated per head).
    fn eval_rules_with_single_delta_substitutions(
        &mut self,
        rules: &[CompiledRule],
        delta_map: &HashMap<String, RelId>,
        schema_by_pred: &HashMap<String, Schema>,
    ) -> Result<HashMap<String, CudaBuffer>> {
        let mut derived_by_head: HashMap<String, Vec<CudaBuffer>> = HashMap::new();

        for rule in rules {
            let mut scanned_rels = Vec::new();
            Self::collect_scan_rels(&rule.body, &mut scanned_rels);
            let mut counts: HashMap<RelId, usize> = HashMap::new();
            for rel in scanned_rels {
                *counts.entry(rel).or_insert(0) += 1;
            }

            let mut targets: Vec<(RelId, usize, RelId)> = Vec::new();
            for (rel_id, count) in counts {
                let Some(pred_name) = self.get_rel_name(rel_id) else {
                    continue;
                };
                if let Some(&delta_rel_id) = delta_map.get(pred_name) {
                    targets.push((rel_id, count, delta_rel_id));
                }
            }
            targets.sort_by_key(|(rel_id, _, _)| rel_id.0);

            for (orig_rel, count, delta_rel) in targets {
                for nth in 0..count {
                    if let Some(rewritten) =
                        Self::rewrite_scan_nth(&rule.body, orig_rel, nth, delta_rel)
                    {
                        let out = self.execute_wcoj_or_fallback_node(&rewritten)?;
                        if self.buffer_row_count(&out)? > 0 {
                            derived_by_head
                                .entry(rule.head.clone())
                                .or_default()
                                .push(out);
                        }
                    }
                }
            }
        }

        let mut merged: HashMap<String, CudaBuffer> = HashMap::new();
        for (head, schema) in schema_by_pred {
            if let Some(parts) = derived_by_head.remove(head) {
                let refs: Vec<&CudaBuffer> = parts.iter().collect();
                let combined =
                    Self::union_batch_profiled(&self.provider, &mut self.profiler, &refs)?;
                merged.insert(head.clone(), combined);
            } else {
                merged.insert(head.clone(), self.create_empty_buffer(schema.clone())?);
            }
        }
        Ok(merged)
    }

    /// Execute GPU-native Delete-and-Rederive (DRed) for one positive monotone SCC.
    ///
    /// - `del_deltas` / `ins_deltas`: net deletion/insertion deltas from strictly lower strata.
    /// - `old_snapshots`: pre-update relation states `R_old[q]` for every lower-stratum
    ///   predicate `q` that has a non-empty entry in `del_deltas`.
    ///
    /// On return, `self.store` holds exact `R_new[p]` for every `p` in this SCC, and
    /// `del_deltas`, `ins_deltas`, and `old_snapshots` are updated with this SCC's
    /// exact net changes for downstream strata.
    /// Execute DRed on a monotone SCC.
    fn seed_buffer_from_base_facts(
        &self,
        base_facts: Option<&RelationStore>,
        pred: &str,
        schema: Schema,
    ) -> Result<CudaBuffer> {
        match base_facts.and_then(|store| store.get(pred)) {
            Some(base_buf) if self.buffer_row_count(base_buf)? > 0 => {
                self.provider.retain_buffer_shallow(base_buf)
            }
            _ => self.create_empty_buffer(schema),
        }
    }

    fn restore_base_facts_into_surviving(
        &self,
        surviving: CudaBuffer,
        base_facts: Option<&RelationStore>,
        pred: &str,
    ) -> Result<CudaBuffer> {
        let Some(base_buf) = base_facts.and_then(|store| store.get(pred)) else {
            return Ok(surviving);
        };
        if self.buffer_row_count(base_buf)? == 0 {
            return Ok(surviving);
        }
        if self.buffer_row_count(&surviving)? == 0 {
            self.provider.retain_buffer_shallow(base_buf)
        } else {
            self.provider.union_gpu(&surviving, base_buf)
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "DRed SCC execution threads the SCC rules, recursion flag, cross-stratum delta/snapshot maps, and optional base facts explicitly"
    )]
    pub(crate) fn execute_dred_monotone_scc(
        &mut self,
        rules: &[CompiledRule],
        is_recursive: bool,
        del_deltas: &mut HashMap<String, CudaBuffer>,
        ins_deltas: &mut HashMap<String, CudaBuffer>,
        old_snapshots: &mut HashMap<String, CudaBuffer>,
        base_facts: Option<&RelationStore>,
    ) -> Result<Vec<String>> {
        if rules.is_empty() {
            return Ok(Vec::new());
        }

        let mut pred_set: BTreeSet<String> = BTreeSet::new();
        let mut schema_by_pred: HashMap<String, Schema> = HashMap::new();
        let mut scanned_names: BTreeSet<String> = BTreeSet::new();
        for rule in rules {
            pred_set.insert(rule.head.clone());
            let schema = self
                .store
                .get(&rule.head)
                .map(|b| b.schema().clone())
                .unwrap_or_else(|| rule.meta.schema.clone());
            schema_by_pred.entry(rule.head.clone()).or_insert(schema);
            let mut rels = Vec::new();
            Self::collect_scan_rels(&rule.body, &mut rels);
            for rel in rels {
                if let Some(name) = self.get_rel_name(rel) {
                    scanned_names.insert(name.to_string());
                }
            }
        }
        let scc_preds: Vec<String> = pred_set.iter().cloned().collect();

        // Ensure every SCC predicate exists in the store before reading `R_old`.
        for pred in &scc_preds {
            if !self.store.contains(pred) {
                let schema = schema_by_pred
                    .get(pred)
                    .cloned()
                    .ok_or_else(|| XlogError::Execution(format!("Missing schema for {pred}")))?;
                let empty = self.create_empty_buffer(schema)?;
                self.store_put(pred, empty);
            }
        }

        // Identify strictly lower-stratum dependencies that actually carry deletions or insertions.
        let active_lower_dels: Vec<String> = scanned_names
            .iter()
            .filter(|name| !pred_set.contains(*name) && del_deltas.contains_key(*name))
            .cloned()
            .collect();
        let active_lower_ins: Vec<String> = scanned_names
            .iter()
            .filter(|name| !pred_set.contains(*name) && ins_deltas.contains_key(*name))
            .cloned()
            .collect();

        if active_lower_dels.is_empty() && active_lower_ins.is_empty() {
            return Ok(Vec::new());
        }

        // Snapshot `R_old[p]` for every SCC head before modifying the store.
        let mut r_old: HashMap<String, CudaBuffer> = HashMap::with_capacity(scc_preds.len());
        let mut all_r_old_empty = true;
        for pred in &scc_preds {
            let cur = self
                .store
                .get(pred)
                .ok_or_else(|| XlogError::Execution(format!("Missing relation {pred}")))?;
            if self.buffer_row_count(cur)? > 0 {
                all_r_old_empty = false;
            }
            r_old.insert(pred.clone(), self.provider.retain_buffer_shallow(cur)?);
        }

        let mut scratch = DredScratchRegistry::new(self);

        let body_result: Result<bool> = (|| {
            // Fast path 1: when every SCC head was already empty before this
            // update (`R_old == ∅`), Phase 1 over-deletion (`O ⊆ R_old = ∅`)
            // and Phase 2 subtraction are strictly no-ops; only insertions can
            // derive new tuples.
            if active_lower_dels.is_empty() || all_r_old_empty {
                if active_lower_ins.is_empty() {
                    return Ok(false);
                }
                if !is_recursive {
                    let all_ins_cover_full_store = all_r_old_empty
                        && scanned_names.is_disjoint(&pred_set)
                        && active_lower_ins.iter().all(|dep| {
                            let (Some(ins_buf), Some(cur_buf)) =
                                (ins_deltas.get(dep), self.store.get(dep))
                            else {
                                return false;
                            };
                            matches!(
                                (self.buffer_row_count(ins_buf), self.buffer_row_count(cur_buf)),
                                (Ok(ir), Ok(cr)) if ir == cr
                            )
                        });
                    if all_ins_cover_full_store {
                        // Every head started empty (`R_old == ∅`) and every inserted
                        // dependency equals its full current relation in `self.store`:
                        // evaluate directly against `self.store` to avoid scratch RIR
                        // rewrites and preserve `small_u64_set_cache`, CSE, and join indexes.
                        self.execute_non_recursive_scc(rules)?;
                    } else {
                        let mut ins_rel_map: HashMap<String, RelId> = HashMap::new();
                        for dep in &active_lower_ins {
                            let ins_buf =
                                ins_deltas.get(dep).expect("active_lower_ins checked above");
                            let buf = self.provider.retain_buffer_shallow(ins_buf)?;
                            let cached_vals = self
                                .store
                                .get(dep)
                                .filter(|cur| Self::buffers_share_identical_storage(cur, ins_buf))
                                .and_then(|_| self.store.version(dep))
                                .and_then(|ver| {
                                    self.small_u64_set_cache
                                        .get(dep)
                                        .filter(|(cv, _)| *cv == ver)
                                        .map(|(_, vals)| vals.clone())
                                });
                            let (rel_id, tmp_name) = scratch.allocate(self, "ins", dep);
                            self.store_put(&tmp_name, buf);
                            if let Some(vals) = cached_vals {
                                if let Some(tmp_ver) = self.store.version(&tmp_name) {
                                    self.small_u64_set_cache
                                        .insert(tmp_name.clone(), (tmp_ver, vals));
                                }
                            }
                            ins_rel_map.insert(dep.clone(), rel_id);
                        }
                        let mut new_derived = self.eval_rules_with_single_delta_substitutions(
                            rules,
                            &ins_rel_map,
                            &schema_by_pred,
                        )?;
                        for pred in &scc_preds {
                            let old_buf = r_old.get(pred).expect("r_old populated");
                            let added = new_derived.remove(pred).expect("new_derived populated");
                            if self.buffer_row_count(&added)? > 0 {
                                let merged = if self.buffer_row_count(old_buf)? == 0 {
                                    added
                                } else {
                                    self.provider.union_gpu(old_buf, &added)?
                                };
                                self.store_put_checked(pred, merged)?;
                            }
                        }
                    }
                } else {
                    // `execute_recursive_scc` seeds delta strictly from `T(R_old) \ R_old`
                    // and iterates semi-naive only over newly derived tuples.
                    self.execute_recursive_scc(rules)?;
                }
                return Ok(false);
            }

            // Fast path 2: for a non-recursive pure-IDB SCC where every rule
            // strictly requires a lower-stratum relation whose entire pre-update
            // extension was deleted (e.g., a switched singleton action or a
            // fully cleared upstream relation), Phase 1+2 are guaranteed to clear
            // every head to empty; clear heads and evaluate rules once against `R_new`.
            if !is_recursive {
                let mut fully_deleted_deps: HashSet<&str> = HashSet::new();
                for dep in &active_lower_dels {
                    if let (Some(del_buf), Some(old_snap)) =
                        (del_deltas.get(dep), old_snapshots.get(dep))
                    {
                        let old_rows = self.buffer_row_count(old_snap)?;
                        if old_rows > 0 && self.buffer_row_count(del_buf)? == old_rows {
                            fully_deleted_deps.insert(dep.as_str());
                        }
                    }
                }
                if can_bypass_non_recursive_dred_phases(
                    rules,
                    is_recursive,
                    &pred_set,
                    &scanned_names,
                    &fully_deleted_deps,
                    &self.rel_names,
                ) {
                    for pred in &scc_preds {
                        let schema = schema_by_pred.get(pred).cloned().ok_or_else(|| {
                            XlogError::Execution(format!("Missing schema for {pred}"))
                        })?;
                        let seed = self.seed_buffer_from_base_facts(base_facts, pred, schema)?;
                        self.store_put(pred, seed);
                    }
                    self.execute_non_recursive_scc(rules)?;
                    return Ok(true);
                }
            }

            // -----------------------------------------------------------------
            // DRed Phase 1: Over-Deletion against pre-update lower state `R_old`
            // -----------------------------------------------------------------
            // Swap lower-stratum relations that lost tuples back to `R_old` while
            // over-deleting so multi-relation simultaneous deletes never miss a join.
            let mut saved_r_new: Vec<(String, CudaBuffer)> =
                Vec::with_capacity(active_lower_dels.len());
            for dep in &active_lower_dels {
                if let Some(old_snap) = old_snapshots.get(dep) {
                    let old_clone = self.provider.retain_buffer_shallow(old_snap)?;
                    let prev_new = self.store_remove(dep);
                    self.store_put(dep, old_clone);
                    if let Some(prev_new) = prev_new {
                        saved_r_new.push((dep.clone(), prev_new));
                    }
                }
            }

            let phase1_result: Result<HashMap<String, CudaBuffer>> = (|| {
                // Seed over-deletions from lower-stratum `del_deltas`.
                let mut lower_del_rels: HashMap<String, RelId> = HashMap::new();
                for dep in &active_lower_dels {
                    let buf = self.provider.retain_buffer_shallow(
                        del_deltas
                            .get(dep)
                            .expect("active_lower_dels checked above"),
                    )?;
                    let (rel_id, tmp_name) = scratch.allocate(self, "ldel", dep);
                    self.store_put(&tmp_name, buf);
                    lower_del_rels.insert(dep.clone(), rel_id);
                }

                let seed_cand = self.eval_rules_with_single_delta_substitutions(
                    rules,
                    &lower_del_rels,
                    &schema_by_pred,
                )?;

                let mut over_deleted: HashMap<String, CudaBuffer> =
                    HashMap::with_capacity(scc_preds.len());
                let mut frontier: HashMap<String, CudaBuffer> =
                    HashMap::with_capacity(scc_preds.len());
                for pred in &scc_preds {
                    let cand = seed_cand.get(pred).expect("seed_cand populated");
                    let old_buf = r_old.get(pred).expect("r_old populated");
                    let clipped = self.intersect_gpu_buffers(cand, old_buf)?;
                    let cloned = self.provider.retain_buffer_shallow(&clipped)?;
                    over_deleted.insert(pred.clone(), clipped);
                    frontier.insert(pred.clone(), cloned);
                }

                // Propagate over-deletions through recursive rules until fixpoint.
                if is_recursive {
                    let mut scc_del_rels: HashMap<String, (RelId, String)> = HashMap::new();
                    for pred in &scc_preds {
                        let (rel_id, tmp_name) = scratch.allocate(self, "rdel", pred);
                        scc_del_rels.insert(pred.clone(), (rel_id, tmp_name));
                    }

                    let max_iterations = self.config.max_iterations as usize;
                    let mut iter_count = 0usize;
                    loop {
                        self.check_eval_timeout("DRed over-deletion")?;
                        let mut active_map: HashMap<String, RelId> = HashMap::new();
                        for pred in &scc_preds {
                            let f_buf = frontier.get(pred).expect("frontier populated");
                            if self.buffer_row_count(f_buf)? > 0 {
                                let (rel_id, tmp_name) =
                                    scc_del_rels.get(pred).expect("scc_del_rels populated");
                                let cloned = self.provider.retain_buffer_shallow(f_buf)?;
                                self.store_put(tmp_name, cloned);
                                active_map.insert(pred.clone(), *rel_id);
                            }
                        }
                        if active_map.is_empty() {
                            break;
                        }
                        iter_count += 1;
                        if iter_count > max_iterations {
                            return Err(XlogError::Execution(format!(
                                "DRed over-deletion exceeded max_iterations ({max_iterations})"
                            )));
                        }

                        let next_cand = self.eval_rules_with_single_delta_substitutions(
                            rules,
                            &active_map,
                            &schema_by_pred,
                        )?;

                        let mut any_new = false;
                        for pred in &scc_preds {
                            let cand = next_cand.get(pred).expect("next_cand populated");
                            let old_buf = r_old.get(pred).expect("r_old populated");
                            let clipped = self.intersect_gpu_buffers(cand, old_buf)?;
                            let prev_over = over_deleted.get(pred).expect("over_deleted populated");
                            let truly_new = if self.buffer_row_count(&clipped)? == 0 {
                                self.create_empty_buffer(clipped.schema().clone())?
                            } else if self.buffer_row_count(prev_over)? == 0 {
                                clipped
                            } else {
                                self.provider.diff_gpu(&clipped, prev_over)?
                            };
                            if self.buffer_row_count(&truly_new)? > 0 {
                                any_new = true;
                                let updated_over =
                                    self.provider.union_gpu(prev_over, &truly_new)?;
                                over_deleted.insert(pred.clone(), updated_over);
                            }
                            frontier.insert(pred.clone(), truly_new);
                        }
                        if !any_new {
                            break;
                        }
                    }
                }

                Ok(over_deleted)
            })();

            // Always restore lower-stratum `R_new` before propagating any error.
            for (dep, r_new_buf) in saved_r_new {
                self.store_put(&dep, r_new_buf);
            }
            let over_deleted = phase1_result?;

            let mut any_over_deleted = false;
            for pred in &scc_preds {
                let od = over_deleted.get(pred).expect("over_deleted populated");
                if self.buffer_row_count(od)? > 0 {
                    any_over_deleted = true;
                    break;
                }
            }

            // -----------------------------------------------------------------
            // DRed Phase 2: Subtract Over-Deleted Tuples -> `R_surviving`
            // -----------------------------------------------------------------
            if any_over_deleted {
                for pred in &scc_preds {
                    let old_buf = r_old.get(pred).expect("r_old populated");
                    let od = over_deleted.get(pred).expect("over_deleted populated");
                    let surviving = if self.buffer_row_count(od)? == 0 {
                        self.provider.retain_buffer_shallow(old_buf)?
                    } else {
                        let diff = self.provider.diff_gpu(old_buf, od)?;
                        self.restore_base_facts_into_surviving(diff, base_facts, pred)?
                    };
                    self.store_put(pred, surviving);
                }
            }

            // -----------------------------------------------------------------
            // DRed Phase 3: Rederive from `(R_new, R_surviving)` + Insert Delta
            // -----------------------------------------------------------------
            if !any_over_deleted && active_lower_ins.is_empty() {
                // Over-deletion proved zero tuples in this SCC were affected.
                return Ok(true);
            }

            if !any_over_deleted && !is_recursive {
                // Zero deletions reached any head tuple, only insertions remain:
                // run delta-only evaluation for `active_lower_ins`.
                let mut ins_rel_map: HashMap<String, RelId> = HashMap::new();
                for dep in &active_lower_ins {
                    let buf = self.provider.retain_buffer_shallow(
                        ins_deltas.get(dep).expect("active_lower_ins checked above"),
                    )?;
                    let (rel_id, tmp_name) = scratch.allocate(self, "ins2", dep);
                    self.store_put(&tmp_name, buf);
                    ins_rel_map.insert(dep.clone(), rel_id);
                }
                let new_derived = self.eval_rules_with_single_delta_substitutions(
                    rules,
                    &ins_rel_map,
                    &schema_by_pred,
                )?;
                for pred in &scc_preds {
                    let cur = r_old.get(pred).expect("r_old populated");
                    let added = new_derived.get(pred).expect("new_derived populated");
                    if self.buffer_row_count(added)? > 0 {
                        let merged = self.provider.union_gpu(cur, added)?;
                        self.store_put_checked(pred, merged)?;
                    }
                }
            } else if is_recursive {
                // `self.store` holds `R_new` on lower strata and `R_surviving` on `scc_preds`.
                // `execute_recursive_scc` computes one rederivation/seed pass against
                // `R_surviving`, sets `delta = T(R_surviving) \ R_surviving`, and runs
                // semi-naive fixpoint strictly on those rederived/inserted tuples.
                self.execute_recursive_scc(rules)?;
            } else {
                // Non-recursive SCC with non-empty over-deletions: re-evaluate rules once
                // against `R_new` (merges rederived + inserted tuples into `R_surviving`).
                self.execute_non_recursive_scc(rules)?;
            }

            Ok(true)
        })();

        scratch.cleanup(self);
        body_result?;

        // -----------------------------------------------------------------
        // Step 4: Emit exact net `del_deltas` / `ins_deltas` for downstream strata
        // -----------------------------------------------------------------
        let mut changed_heads = Vec::new();
        for pred in &scc_preds {
            let old_buf = r_old.remove(pred).expect("r_old populated");
            let new_buf = self.store.get(pred).ok_or_else(|| {
                XlogError::Execution(format!("Missing relation {pred} after DRed"))
            })?;
            let old_rows = self.buffer_row_count(&old_buf)?;
            let new_rows = self.buffer_row_count(new_buf)?;

            let out_del = if old_rows == 0 {
                None
            } else if new_rows == 0 {
                Some(self.provider.retain_buffer_shallow(&old_buf)?)
            } else {
                let d = self.provider.diff_gpu(&old_buf, new_buf)?;
                if self.buffer_row_count(&d)? > 0 {
                    Some(d)
                } else {
                    None
                }
            };

            let out_ins = if new_rows == 0 {
                None
            } else if old_rows == 0 {
                Some(self.provider.retain_buffer_shallow(new_buf)?)
            } else {
                let i = self.provider.diff_gpu(new_buf, &old_buf)?;
                if self.buffer_row_count(&i)? > 0 {
                    Some(i)
                } else {
                    None
                }
            };

            let mut pred_changed = false;
            if let Some(d) = out_del {
                del_deltas.insert(pred.clone(), d);
                old_snapshots.insert(pred.clone(), old_buf);
                pred_changed = true;
            }
            if let Some(i) = out_ins {
                ins_deltas.insert(pred.clone(), i);
                pred_changed = true;
            }
            if pred_changed {
                changed_heads.push(pred.clone());
            }
        }

        Ok(changed_heads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use xlog_ir::{CompareOp, ConstValue, Expr, RirMeta, Scc, Stratum};

    #[derive(Clone, Debug)]
    enum RefAtom {
        Pred(String, Vec<usize>),
    }

    #[derive(Clone, Debug)]
    struct RefRule {
        head: String,
        head_vars: Vec<usize>,
        body: Vec<RefAtom>,
    }

    /// Pure-CPU set-relational reference implementation of the exact 3-phase DRed
    /// algorithm (Over-delete against `R_old`, Subtract, Rederive + Semi-naive Insert)
    /// used to verify mathematical soundness against from-scratch fixpoint evaluation
    /// on CPU-only test runners.
    struct RefDredProgram {
        rules: Vec<RefRule>,
        idb_preds: BTreeSet<String>,
    }

    impl RefDredProgram {
        fn eval_rule(
            rule: &RefRule,
            state: &BTreeMap<String, BTreeSet<Vec<u32>>>,
            override_pos: Option<(usize, &BTreeSet<Vec<u32>>)>,
        ) -> BTreeSet<Vec<u32>> {
            let mut bindings: Vec<BTreeMap<usize, u32>> = vec![BTreeMap::new()];
            for (pos, RefAtom::Pred(pred, vars)) in rule.body.iter().enumerate() {
                let rel = match override_pos {
                    Some((idx, ov)) if idx == pos => ov,
                    _ => match state.get(pred) {
                        Some(r) => r,
                        None => return BTreeSet::new(),
                    },
                };
                let mut next = Vec::new();
                for env in &bindings {
                    'tuple: for tuple in rel {
                        if tuple.len() != vars.len() {
                            continue;
                        }
                        let mut merged = env.clone();
                        for (&var, &val) in vars.iter().zip(tuple.iter()) {
                            if let Some(&existing) = merged.get(&var) {
                                if existing != val {
                                    continue 'tuple;
                                }
                            } else {
                                merged.insert(var, val);
                            }
                        }
                        next.push(merged);
                    }
                }
                bindings = next;
                if bindings.is_empty() {
                    break;
                }
            }
            let mut out = BTreeSet::new();
            for env in bindings {
                out.insert(rule.head_vars.iter().map(|v| env[v]).collect());
            }
            out
        }

        fn eval_from_scratch(
            &self,
            edb: &BTreeMap<String, BTreeSet<Vec<u32>>>,
        ) -> BTreeMap<String, BTreeSet<Vec<u32>>> {
            let mut state = edb.clone();
            for pred in &self.idb_preds {
                state.entry(pred.clone()).or_default();
            }
            loop {
                let mut changed = false;
                for rule in &self.rules {
                    let derived = Self::eval_rule(rule, &state, None);
                    let target = state.entry(rule.head.clone()).or_default();
                    for t in derived {
                        if target.insert(t) {
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            state
        }

        fn apply_dred(
            &self,
            r_old: &BTreeMap<String, BTreeSet<Vec<u32>>>,
            edb_del: &BTreeMap<String, BTreeSet<Vec<u32>>>,
            edb_ins: &BTreeMap<String, BTreeSet<Vec<u32>>>,
        ) -> BTreeMap<String, BTreeSet<Vec<u32>>> {
            self.apply_dred_with_base_facts(r_old, edb_del, edb_ins, &BTreeMap::new())
        }

        fn apply_dred_with_base_facts(
            &self,
            r_old: &BTreeMap<String, BTreeSet<Vec<u32>>>,
            edb_del: &BTreeMap<String, BTreeSet<Vec<u32>>>,
            edb_ins: &BTreeMap<String, BTreeSet<Vec<u32>>>,
            idb_base_facts: &BTreeMap<String, BTreeSet<Vec<u32>>>,
        ) -> BTreeMap<String, BTreeSet<Vec<u32>>> {
            // Compute exact `R_new` on EDB and exact net `del_deltas`.
            let mut r_new_edb = r_old.clone();
            let mut net_del: BTreeMap<String, BTreeSet<Vec<u32>>> = BTreeMap::new();
            let all_edb: BTreeSet<String> = edb_del.keys().chain(edb_ins.keys()).cloned().collect();
            for pred in all_edb {
                let old_rel = r_old.get(&pred).cloned().unwrap_or_default();
                let mut cur = old_rel.clone();
                if let Some(d) = edb_del.get(&pred) {
                    for t in d {
                        cur.remove(t);
                    }
                }
                if let Some(i) = edb_ins.get(&pred) {
                    for t in i {
                        cur.insert(t.clone());
                    }
                }
                let deleted: BTreeSet<Vec<u32>> = old_rel.difference(&cur).cloned().collect();
                if !deleted.is_empty() {
                    net_del.insert(pred.clone(), deleted);
                }
                r_new_edb.insert(pred, cur);
            }

            // Phase 1: Over-delete against `r_old`.
            let mut over_deleted: BTreeMap<String, BTreeSet<Vec<u32>>> = BTreeMap::new();
            let mut frontier: BTreeMap<String, BTreeSet<Vec<u32>>> = BTreeMap::new();
            for pred in &self.idb_preds {
                over_deleted.insert(pred.clone(), BTreeSet::new());
                frontier.insert(pred.clone(), BTreeSet::new());
            }

            for rule in &self.rules {
                for (pos, RefAtom::Pred(pred, _)) in rule.body.iter().enumerate() {
                    if let Some(d) = net_del.get(pred) {
                        let cand = Self::eval_rule(rule, r_old, Some((pos, d)));
                        let old_head = r_old.get(&rule.head).cloned().unwrap_or_default();
                        for t in cand.intersection(&old_head) {
                            if over_deleted.get_mut(&rule.head).unwrap().insert(t.clone()) {
                                frontier.get_mut(&rule.head).unwrap().insert(t.clone());
                            }
                        }
                    }
                }
            }

            loop {
                let mut next_frontier: BTreeMap<String, BTreeSet<Vec<u32>>> = BTreeMap::new();
                for pred in &self.idb_preds {
                    next_frontier.insert(pred.clone(), BTreeSet::new());
                }
                let mut any_new = false;
                for rule in &self.rules {
                    for (pos, RefAtom::Pred(pred, _)) in rule.body.iter().enumerate() {
                        if let Some(f) = frontier.get(pred) {
                            if f.is_empty() {
                                continue;
                            }
                            let cand = Self::eval_rule(rule, r_old, Some((pos, f)));
                            let old_head = r_old.get(&rule.head).cloned().unwrap_or_default();
                            let od = over_deleted.get_mut(&rule.head).unwrap();
                            for t in cand.intersection(&old_head) {
                                if od.insert(t.clone()) {
                                    next_frontier.get_mut(&rule.head).unwrap().insert(t.clone());
                                    any_new = true;
                                }
                            }
                        }
                    }
                }
                frontier = next_frontier;
                if !any_new {
                    break;
                }
            }

            // Phase 2: Subtract over-deleted tuples from `R_old` on IDB relations,
            // restoring any surviving extensional base facts on hybrid EDB+IDB heads.
            let mut state = r_new_edb;
            for pred in &self.idb_preds {
                let old_rel = r_old.get(pred).cloned().unwrap_or_default();
                let od = &over_deleted[pred];
                let mut surviving: BTreeSet<Vec<u32>> = old_rel.difference(od).cloned().collect();
                if let Some(base) = idb_base_facts.get(pred) {
                    surviving.extend(base.iter().cloned());
                }
                state.insert(pred.clone(), surviving);
            }

            // Phase 3: Rederive + Semi-naive insert fixpoint from `R_surviving`.
            loop {
                let mut changed = false;
                for rule in &self.rules {
                    let derived = Self::eval_rule(rule, &state, None);
                    let target = state.entry(rule.head.clone()).or_default();
                    for t in derived {
                        if target.insert(t) {
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            state
        }
    }

    #[test]
    fn dred_handles_diamonds_cycles_nonlinear_recursion_and_simultaneous_deletes() {
        // 1. Transitive closure with diamond alternative paths + unfounded cycle collapse.
        let tc = RefDredProgram {
            rules: vec![
                RefRule {
                    head: "reach".into(),
                    head_vars: vec![0, 1],
                    body: vec![RefAtom::Pred("edge".into(), vec![0, 1])],
                },
                RefRule {
                    head: "reach".into(),
                    head_vars: vec![0, 2],
                    body: vec![
                        RefAtom::Pred("reach".into(), vec![0, 1]),
                        RefAtom::Pred("edge".into(), vec![1, 2]),
                    ],
                },
                // Non-linear self-join rule to verify multi-occurrence rewriting.
                RefRule {
                    head: "reach".into(),
                    head_vars: vec![0, 2],
                    body: vec![
                        RefAtom::Pred("reach".into(), vec![0, 1]),
                        RefAtom::Pred("reach".into(), vec![1, 2]),
                    ],
                },
            ],
            idb_preds: BTreeSet::from(["reach".to_string()]),
        };

        // Initial graph: diamond (1->2->4, 1->3->4) + cycle (4->5->6->4) + bridge (6->7)
        let mut edb = BTreeMap::new();
        edb.insert(
            "edge".to_string(),
            BTreeSet::from([
                vec![1, 2],
                vec![2, 4],
                vec![1, 3],
                vec![3, 4],
                vec![4, 5],
                vec![5, 6],
                vec![6, 4],
                vec![6, 7],
            ]),
        );
        let state0 = tc.eval_from_scratch(&edb);

        // Case A: delete one diamond branch (1->2) -> (1,4) must survive via 1->3->4!
        let del_a = BTreeMap::from([("edge".to_string(), BTreeSet::from([vec![1, 2]]))]);
        let ins_a = BTreeMap::new();
        let dred_a = tc.apply_dred(&state0, &del_a, &ins_a);
        let mut edb_a = edb.clone();
        edb_a.get_mut("edge").unwrap().remove(&vec![1, 2]);
        let scratch_a = tc.eval_from_scratch(&edb_a);
        assert_eq!(dred_a, scratch_a);
        assert!(dred_a["reach"].contains(&vec![1, 4]));
        assert!(!dred_a["reach"].contains(&vec![1, 2]));

        // Case B: break cycle 4->5->6->4 by deleting (6->4) AND insert (2->7) simultaneously.
        // Self-loops (4,4),(5,5),(6,6) MUST vanish completely (no unfounded cycle support!).
        let del_b = BTreeMap::from([("edge".to_string(), BTreeSet::from([vec![6, 4]]))]);
        let ins_b = BTreeMap::from([("edge".to_string(), BTreeSet::from([vec![2, 7]]))]);
        let dred_b = tc.apply_dred(&dred_a, &del_b, &ins_b);
        let mut edb_b = edb_a.clone();
        edb_b.get_mut("edge").unwrap().remove(&vec![6, 4]);
        edb_b.get_mut("edge").unwrap().insert(vec![2, 7]);
        let scratch_b = tc.eval_from_scratch(&edb_b);
        assert_eq!(dred_b, scratch_b);
        assert!(!dred_b["reach"].contains(&vec![4, 4]));
        assert!(!dred_b["reach"].contains(&vec![5, 5]));
        assert!(!dred_b["reach"].contains(&vec![6, 6]));

        // 2. Simultaneous multi-relation delete: T(x,z) :- R(x,y), S(y,z).
        // Deleting (1,2) from R AND (2,3) from S simultaneously MUST still delete (1,3) from T!
        let join_prog = RefDredProgram {
            rules: vec![RefRule {
                head: "t".into(),
                head_vars: vec![0, 2],
                body: vec![
                    RefAtom::Pred("r".into(), vec![0, 1]),
                    RefAtom::Pred("s".into(), vec![1, 2]),
                ],
            }],
            idb_preds: BTreeSet::from(["t".to_string()]),
        };
        let edb_j = BTreeMap::from([
            ("r".to_string(), BTreeSet::from([vec![1, 2], vec![10, 20]])),
            ("s".to_string(), BTreeSet::from([vec![2, 3], vec![20, 30]])),
        ]);
        let state_j0 = join_prog.eval_from_scratch(&edb_j);
        let del_j = BTreeMap::from([
            ("r".to_string(), BTreeSet::from([vec![1, 2]])),
            ("s".to_string(), BTreeSet::from([vec![2, 3]])),
        ]);
        let dred_j1 = join_prog.apply_dred(&state_j0, &del_j, &BTreeMap::new());
        let edb_j1 = BTreeMap::from([
            ("r".to_string(), BTreeSet::from([vec![10, 20]])),
            ("s".to_string(), BTreeSet::from([vec![20, 30]])),
        ]);
        assert_eq!(dred_j1, join_prog.eval_from_scratch(&edb_j1));
        assert!(!dred_j1["t"].contains(&vec![1, 3]));
        assert!(dred_j1["t"].contains(&vec![10, 30]));
    }

    #[test]
    fn classify_affected_sccs_routes_monotone_deletes_to_dred_and_antijoin_to_recompute() {
        let mut rel_names = HashMap::new();
        rel_names.insert(RelId(1), "edge".to_string());
        rel_names.insert(RelId(2), "reach".to_string());
        rel_names.insert(RelId(3), "blocked".to_string());
        rel_names.insert(RelId(4), "allowed".to_string());

        let plan = ExecutionPlan {
            sccs: vec![
                Scc {
                    id: 0,
                    predicates: vec!["edge".into()],
                    is_recursive: false,
                },
                Scc {
                    id: 1,
                    predicates: vec!["reach".into()],
                    is_recursive: true,
                },
                Scc {
                    id: 2,
                    predicates: vec!["allowed".into()],
                    is_recursive: false,
                },
            ],
            strata: vec![Stratum {
                id: 0,
                sccs: vec![0, 1, 2],
            }],
            rules_by_scc: vec![
                vec![CompiledRule {
                    head: "edge".into(),
                    body: RirNode::Scan { rel: RelId(1) },
                    meta: RirMeta::default(),
                }],
                vec![
                    CompiledRule {
                        head: "reach".into(),
                        body: RirNode::Scan { rel: RelId(1) },
                        meta: RirMeta::default(),
                    },
                    CompiledRule {
                        head: "reach".into(),
                        body: RirNode::Filter {
                            input: Box::new(RirNode::Scan { rel: RelId(2) }),
                            predicate: Expr::Compare {
                                left: Box::new(Expr::Column(0)),
                                op: CompareOp::Gt,
                                right: Box::new(Expr::Const(ConstValue::U32(0))),
                            },
                        },
                        meta: RirMeta::default(),
                    },
                ],
                vec![CompiledRule {
                    head: "allowed".into(),
                    body: RirNode::Join {
                        left: Box::new(RirNode::Scan { rel: RelId(2) }),
                        right: Box::new(RirNode::Scan { rel: RelId(3) }),
                        left_keys: vec![0],
                        right_keys: vec![0],
                        join_type: JoinType::Anti,
                    },
                    meta: RirMeta::default(),
                }],
            ],
            generated_query_rules: vec![],
            est_memory_peak: 0,
            rel_arities: HashMap::new(),
        };

        let changed = HashSet::from(["edge"]);

        // With DRed enabled: SCC 0 (carry) and SCC 1 (monotone recursive) stay incremental;
        // ONLY SCC 2 (anti-join) falls back to full recompute!
        let with_dred = classify_affected_sccs(&plan, &changed, &rel_names, true, true);
        assert_eq!(with_dred.affected, HashSet::from([0, 1, 2]));
        assert_eq!(with_dred.recompute, HashSet::from([2]));

        // With DRed disabled (kill switch): all affected SCCs fall back to recompute.
        let without_dred = classify_affected_sccs(&plan, &changed, &rel_names, true, false);
        assert_eq!(without_dred.affected, HashSet::from([0, 1, 2]));
        assert_eq!(without_dred.recompute, HashSet::from([0, 1, 2]));
    }

    #[test]
    fn non_recursive_full_invalidation_classification_and_equivalence() {
        let mut rel_names = HashMap::new();
        rel_names.insert(RelId(1), "cell".to_string());
        rel_names.insert(RelId(2), "selected_action".to_string());
        rel_names.insert(RelId(3), "aux".to_string());
        rel_names.insert(RelId(4), "other".to_string());

        let join_rule = CompiledRule {
            head: "aux".into(),
            body: RirNode::Join {
                left: Box::new(RirNode::Scan { rel: RelId(2) }),
                right: Box::new(RirNode::Scan { rel: RelId(1) }),
                left_keys: vec![],
                right_keys: vec![],
                join_type: JoinType::Inner,
            },
            meta: RirMeta::default(),
        };
        let pred_set = BTreeSet::from(["aux".to_string()]);
        let scanned_names = BTreeSet::from(["cell".to_string(), "selected_action".to_string()]);
        let fully_del_action = HashSet::from(["selected_action"]);

        // Pure IDB non-recursive join requiring a fully-deleted relation bypasses Phase 1+2.
        assert!(can_bypass_non_recursive_dred_phases(
            std::slice::from_ref(&join_rule),
            false,
            &pred_set,
            &scanned_names,
            &fully_del_action,
            &rel_names,
        ));
        // Recursive SCC must never bypass.
        assert!(!can_bypass_non_recursive_dred_phases(
            std::slice::from_ref(&join_rule),
            true,
            &pred_set,
            &scanned_names,
            &fully_del_action,
            &rel_names,
        ));
        // Partial delete (no fully-deleted dependency) preserves incremental DRed.
        assert!(!can_bypass_non_recursive_dred_phases(
            std::slice::from_ref(&join_rule),
            false,
            &pred_set,
            &scanned_names,
            &HashSet::new(),
            &rel_names,
        ));
        // Self-carry rule scanning own head rejects bypass to preserve base EDB facts.
        let scanned_with_self = BTreeSet::from([
            "aux".to_string(),
            "cell".to_string(),
            "selected_action".to_string(),
        ]);
        assert!(!can_bypass_non_recursive_dred_phases(
            std::slice::from_ref(&join_rule),
            false,
            &pred_set,
            &scanned_with_self,
            &fully_del_action,
            &rel_names,
        ));
        // Multi-rule SCC where one rule does NOT require a fully-deleted relation rejects bypass.
        let independent_rule = CompiledRule {
            head: "aux".into(),
            body: RirNode::Scan { rel: RelId(4) },
            meta: RirMeta::default(),
        };
        assert!(!can_bypass_non_recursive_dred_phases(
            &[join_rule.clone(), independent_rule],
            false,
            &pred_set,
            &BTreeSet::from([
                "cell".to_string(),
                "selected_action".to_string(),
                "other".to_string(),
            ]),
            &fully_del_action,
            &rel_names,
        ));
        // Union requires ALL branches to depend on a fully-deleted relation.
        let partial_union = RirNode::Union {
            inputs: vec![
                RirNode::Scan { rel: RelId(2) },
                RirNode::Scan { rel: RelId(4) },
            ],
        };
        assert!(!body_strictly_requires_any_rel(
            &partial_union,
            &fully_del_action,
            &rel_names
        ));
        let full_union = RirNode::Union {
            inputs: vec![
                RirNode::Scan { rel: RelId(2) },
                RirNode::Filter {
                    input: Box::new(RirNode::Scan { rel: RelId(2) }),
                    predicate: Expr::Compare {
                        left: Box::new(Expr::Column(0)),
                        op: CompareOp::Eq,
                        right: Box::new(Expr::Const(ConstValue::U32(2))),
                    },
                },
            ],
        };
        assert!(body_strictly_requires_any_rel(
            &full_union,
            &fully_del_action,
            &rel_names
        ));
        // Anti-join and LeftOuter reject bypass.
        let anti = RirNode::Join {
            left: Box::new(RirNode::Scan { rel: RelId(1) }),
            right: Box::new(RirNode::Scan { rel: RelId(2) }),
            left_keys: vec![0],
            right_keys: vec![0],
            join_type: JoinType::Anti,
        };
        assert!(!body_strictly_requires_any_rel(
            &anti,
            &fully_del_action,
            &rel_names
        ));

        // Verify exact equivalence of switched singleton action & ablation updates on RefDredProgram.
        let menu_prog = RefDredProgram {
            rules: vec![
                RefRule {
                    head: "aux".into(),
                    head_vars: vec![0, 1],
                    body: vec![
                        RefAtom::Pred("gate".into(), vec![1]),
                        RefAtom::Pred("act".into(), vec![2]),
                        RefAtom::Pred("cell".into(), vec![0, 2]),
                    ],
                },
                RefRule {
                    head: "out".into(),
                    head_vars: vec![0],
                    body: vec![RefAtom::Pred("aux".into(), vec![0, 1])],
                },
            ],
            idb_preds: BTreeSet::from(["aux".to_string(), "out".to_string()]),
        };
        let edb0 = BTreeMap::from([
            ("gate".to_string(), BTreeSet::from([vec![0], vec![1]])),
            ("act".to_string(), BTreeSet::from([vec![2]])),
            (
                "cell".to_string(),
                BTreeSet::from([vec![10, 2], vec![20, 2], vec![30, 3]]),
            ),
        ]);
        let s0 = menu_prog.eval_from_scratch(&edb0);
        // Switch action {2} -> {3} (full delete of act).
        let s1 = menu_prog.apply_dred(
            &s0,
            &BTreeMap::from([("act".to_string(), BTreeSet::from([vec![2]]))]),
            &BTreeMap::from([("act".to_string(), BTreeSet::from([vec![3]]))]),
        );
        let mut edb1 = edb0.clone();
        edb1.insert("act".to_string(), BTreeSet::from([vec![3]]));
        assert_eq!(s1, menu_prog.eval_from_scratch(&edb1));
        assert_eq!(s1["out"], BTreeSet::from([vec![30]]));

        // Partial gate ablation {0, 1} -> {1}, followed by full ablation {1} -> {}.
        let s2 = menu_prog.apply_dred(
            &s1,
            &BTreeMap::from([("gate".to_string(), BTreeSet::from([vec![0]]))]),
            &BTreeMap::new(),
        );
        let mut edb2 = edb1.clone();
        edb2.insert("gate".to_string(), BTreeSet::from([vec![1]]));
        assert_eq!(s2, menu_prog.eval_from_scratch(&edb2));
        assert_eq!(s2["out"], BTreeSet::from([vec![30]]));

        let s3 = menu_prog.apply_dred(
            &s2,
            &BTreeMap::from([("gate".to_string(), BTreeSet::from([vec![1]]))]),
            &BTreeMap::new(),
        );
        let mut edb3 = edb2;
        edb3.insert("gate".to_string(), BTreeSet::new());
        assert_eq!(s3, menu_prog.eval_from_scratch(&edb3));
        assert!(s3["aux"].is_empty() && s3["out"].is_empty());
    }

    #[test]
    fn dred_preserves_hybrid_edb_idb_base_facts_and_rederives_surviving_branches() {
        // Hybrid recursive predicate `cyc`: has extensional base fact `cyc(1)`
        // plus recursive rule `cyc(X) :- edge(X, Y), cyc(Y)`.
        let cyc_prog = RefDredProgram {
            rules: vec![RefRule {
                head: "cyc".into(),
                head_vars: vec![0],
                body: vec![
                    RefAtom::Pred("edge".into(), vec![0, 1]),
                    RefAtom::Pred("cyc".into(), vec![1]),
                ],
            }],
            idb_preds: BTreeSet::from(["cyc".to_string()]),
        };
        let edb0 = BTreeMap::from([
            (
                "edge".to_string(),
                BTreeSet::from([vec![1, 2], vec![2, 1], vec![3, 1], vec![4, 3]]),
            ),
            ("cyc".to_string(), BTreeSet::from([vec![1]])),
        ]);
        let s0 = cyc_prog.eval_from_scratch(&edb0);
        assert_eq!(
            s0["cyc"],
            BTreeSet::from([vec![1], vec![2], vec![3], vec![4]])
        );

        let idb_base = BTreeMap::from([("cyc".to_string(), BTreeSet::from([vec![1]]))]);
        let del = BTreeMap::from([("edge".to_string(), BTreeSet::from([vec![2, 1]]))]);
        let s1 = cyc_prog.apply_dred_with_base_facts(&s0, &del, &BTreeMap::new(), &idb_base);

        let mut edb1 = edb0.clone();
        edb1.get_mut("edge").unwrap().remove(&vec![2, 1]);
        let scratch1 = cyc_prog.eval_from_scratch(&edb1);
        assert_eq!(s1, scratch1);
        assert_eq!(s1["cyc"], BTreeSet::from([vec![1], vec![3], vec![4]]));

        // Restoring `edge(2, 1)` must recover `cyc(2)`.
        let s2 = cyc_prog.apply_dred_with_base_facts(&s1, &BTreeMap::new(), &del, &idb_base);
        assert_eq!(s2, s0);
    }

    #[test]
    fn classify_affected_sccs_routes_hybrid_base_insert_and_delete_to_recompute() {
        let rel_names = HashMap::from([
            (RelId(1), "edge".to_string()),
            (RelId(2), "cyc".to_string()),
        ]);
        let plan = ExecutionPlan {
            sccs: vec![Scc {
                id: 0,
                predicates: vec!["cyc".into()],
                is_recursive: true,
            }],
            strata: vec![Stratum {
                id: 0,
                sccs: vec![0],
            }],
            rules_by_scc: vec![vec![CompiledRule {
                head: "cyc".into(),
                body: RirNode::Join {
                    left: Box::new(RirNode::Scan { rel: RelId(1) }),
                    right: Box::new(RirNode::Scan { rel: RelId(2) }),
                    join_type: JoinType::Inner,
                    left_keys: vec![1],
                    right_keys: vec![0],
                },
                meta: RirMeta::default(),
            }]],
            generated_query_rules: Vec::new(),
            est_memory_peak: 0,
            rel_arities: HashMap::new(),
        };
        let changed = HashSet::from(["cyc"]);
        let on_insert = classify_affected_sccs(&plan, &changed, &rel_names, false, true);
        assert_eq!(on_insert.recompute, HashSet::from([0]));
        let on_delete = classify_affected_sccs(&plan, &changed, &rel_names, true, true);
        assert_eq!(on_delete.recompute, HashSet::from([0]));
    }
}
