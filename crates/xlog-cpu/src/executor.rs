//! Indexed pure-CPU RIR evaluator, 3-phase DRed IVM, Van Gelder WFS alternating
//! fixpoint, and transactional [`CpuSession`].

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use serde::Serialize;
use xlog_core::{RelId, Result, ScalarType, Schema, XlogError};
use xlog_ir::{CompiledRule, JoinType, ProjectExpr, RirNode};

use crate::compiler::{
    lower_rel_name, upper_rel_name, CompiledOrdinaryPass, CompiledStratum, CompiledStratumKind,
    CompiledWfsPass, CpuProgram,
};
use crate::config::{CpuConfig, QuotaTracker};
use crate::expr::{eval_aggregate, eval_predicate, eval_project};
use crate::value::{extract_join_key, CpuRelation, JoinKey, ScalarValue, Tuple};

/// Three-valued truth status of a ground atom under Well-Founded / Founded FAEEL semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum TruthValue {
    /// Definitely true (present in the lower / founded extension `L`).
    True,
    /// Undefined / contested (absent from `L`, present in the upper / possible extension `U`).
    Undefined,
    /// Definitely false / unfounded (absent from `U`).
    False,
}

/// Typed EDB delta submitted to [`CpuSession::apply_delta`].
///
/// Facts are supplied structurally as typed [`Tuple`]s (no source-string
/// interpolation and no re-parsing).
#[derive(Debug, Clone, Default)]
pub struct EdbDelta {
    /// Tuples to insert per predicate name.
    pub inserts: HashMap<String, Vec<Tuple>>,
    /// Tuples to delete per predicate name.
    pub deletes: HashMap<String, Vec<Tuple>>,
}

impl EdbDelta {
    /// Create an empty EDB delta.
    pub fn new() -> Self {
        Self::default()
    }

    /// Stage insertion of one typed tuple into `predicate`.
    pub fn insert(mut self, predicate: impl Into<String>, tuple: impl Into<Tuple>) -> Self {
        self.inserts
            .entry(predicate.into())
            .or_default()
            .push(tuple.into());
        self
    }

    /// Stage deletion of one typed tuple from `predicate`.
    pub fn delete(mut self, predicate: impl Into<String>, tuple: impl Into<Tuple>) -> Self {
        self.deletes
            .entry(predicate.into())
            .or_default()
            .push(tuple.into());
        self
    }

    /// Push an insertion in place.
    pub fn push_insert(&mut self, predicate: impl Into<String>, tuple: impl Into<Tuple>) {
        self.inserts
            .entry(predicate.into())
            .or_default()
            .push(tuple.into());
    }

    /// Push a deletion in place.
    pub fn push_delete(&mut self, predicate: impl Into<String>, tuple: impl Into<Tuple>) {
        self.deletes
            .entry(predicate.into())
            .or_default()
            .push(tuple.into());
    }

    /// Return `true` if no inserts or deletes are staged.
    pub fn is_empty(&self) -> bool {
        self.inserts.values().all(Vec::is_empty) && self.deletes.values().all(Vec::is_empty)
    }
}

/// Net tuple delta observed on one relation during [`CpuSession::apply_delta`].
#[derive(Debug, Clone, Default)]
pub struct RelationDelta {
    /// Tuples newly added to the relation.
    pub added: Vec<Tuple>,
    /// Tuples removed from the relation.
    pub removed: Vec<Tuple>,
}

impl RelationDelta {
    /// Return `true` when neither additions nor removals occurred.
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty()
    }
}

/// Summary statistics returned by [`CpuSession::evaluate`] and [`CpuSession::apply_delta`].
#[derive(Debug, Clone, Default, Serialize)]
pub struct EvalStats {
    /// Wall-clock time of the evaluation or delta update in microseconds.
    pub elapsed_us: u64,
    /// Number of strata evaluated (non-skipped).
    pub strata_evaluated: usize,
    /// Number of strata skipped because none of their dependencies changed.
    pub strata_skipped: usize,
    /// Number of monotone strata updated incrementally via DRed / insert-delta.
    pub dred_strata: usize,
    /// Number of WFS/FAEEL alternating-fixpoint iterations executed.
    pub wfs_iterations: usize,
    /// Total live tuples across user relations after completion.
    pub total_live_tuples: usize,
    /// Estimated host memory footprint across live relations in bytes.
    pub estimated_memory_bytes: u64,
}

/// Map of relation names to copy-on-write shared [`CpuRelation`] handles.
type RelationStore = HashMap<String, Arc<CpuRelation>>;

/// Obtain unique mutable access to a relation in `store`, copying only its rows
/// (not cached join indexes) when shared with a CoW fork or rollback snapshot.
fn relation_mut<'a>(store: &'a mut RelationStore, name: &str) -> &'a mut CpuRelation {
    try_relation_mut(store, name).expect("relation exists in CPU store")
}

fn try_relation_mut<'a>(store: &'a mut RelationStore, name: &str) -> Option<&'a mut CpuRelation> {
    let arc = store.get_mut(name)?;
    if Arc::strong_count(arc) > 1 {
        *arc = Arc::new(arc.clone_rows_only());
    }
    Arc::get_mut(arc)
}

/// One violated integrity constraint (`:- body.`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ConstraintViolation {
    /// Zero-based authored constraint index.
    pub index: usize,
    /// Human-readable constraint text.
    pub description: String,
    /// Ordered distinct variable names projected into each witness tuple.
    pub witness_columns: Vec<String>,
    /// Deterministic sorted witness tuples violating this constraint.
    ///
    /// For ground or wildcard-only constraints (`:- p(a).` or `:- p(_).`),
    /// contains a single empty tuple `[Tuple::empty()]`.
    pub witnesses: Vec<Tuple>,
}

/// Stateful pure-CPU execution session over a compiled [`CpuProgram`].
///
/// Holds typed EDB facts, materialized derived relations (including `(L, U)`
/// extensions for 3-valued WFS/FAEEL predicates), and cached per-key join indexes.
/// Mutations via [`CpuSession::apply_delta`] execute incrementally via 3-phase DRed
/// IVM (with exact WFS updates on affected non-monotone SCCs) and roll back
/// atomically if any configured quota fails.
///
/// Cloning or calling [`CpuSession::fork_cow`] performs an inexpensive copy-on-write
/// fork sharing the compiled [`CpuProgram`] and all materialized [`CpuRelation`]s
/// (including cached join indexes) via `Arc`.
#[derive(Debug, Clone)]
pub struct CpuSession {
    program: Arc<CpuProgram>,
    config: CpuConfig,
    /// Base extensional facts (static facts from source + dynamic typed EDB inserts/deletes).
    edb_store: RelationStore,
    /// Materialized relation store (user predicates + `__xlog_cpu_lower_*` / `__xlog_cpu_upper_*`
    /// + constraint/query relations).
    store: RelationStore,
    /// Whether an initial full materialization has been completed.
    materialized: bool,
}

impl CpuSession {
    /// Create a new pure-CPU session initialized with any static facts authored
    /// inside `program`, using [`CpuConfig::default`].
    pub fn new(program: CpuProgram) -> Result<Self> {
        Self::with_config(program, CpuConfig::default())
    }

    /// Create a new pure-CPU session with explicit fail-closed resource quotas.
    pub fn with_config(program: CpuProgram, config: CpuConfig) -> Result<Self> {
        Self::from_shared(Arc::new(program), config)
    }

    /// Create a new pure-CPU session sharing an already-compiled [`Arc<CpuProgram>`].
    pub fn from_shared(program: Arc<CpuProgram>, config: CpuConfig) -> Result<Self> {
        config.validate()?;
        let mut edb_store: RelationStore = HashMap::new();
        let mut store: RelationStore = HashMap::new();
        for (name, schema) in &program.schemas {
            let empty = Arc::new(CpuRelation::new(schema.clone()));
            edb_store.insert(name.clone(), Arc::clone(&empty));
            store.insert(name.clone(), empty);
        }
        for (pred, tuples) in &program.static_facts {
            let rel = try_relation_mut(&mut edb_store, pred).ok_or_else(|| {
                XlogError::Compilation(format!("Missing EDB schema for static fact '{pred}'"))
            })?;
            for t in tuples {
                rel.insert_checked(t.clone())?;
            }
        }
        Ok(Self {
            program,
            config,
            edb_store,
            store,
            materialized: false,
        })
    }

    /// Create an inexpensive copy-on-write fork of this session.
    ///
    /// Shares the compiled [`CpuProgram`] and all materialized [`CpuRelation`]s
    /// (including cached join indexes) via `Arc`. Subsequent mutations via
    /// [`Self::apply_delta`], [`Self::insert_edb`], or [`Self::delete_edb`] copy
    /// only the specific relations modified by the fork, leaving the parent session
    /// untouched (ideal for speculative what-if simulations).
    pub fn fork_cow(&self) -> Self {
        self.clone()
    }

    /// Return the compiled [`CpuProgram`] backing this session.
    pub fn program(&self) -> &CpuProgram {
        &self.program
    }

    /// Return a shared [`Arc`] handle to the compiled [`CpuProgram`] backing this session.
    pub fn shared_program(&self) -> Arc<CpuProgram> {
        Arc::clone(&self.program)
    }

    /// Return the active [`CpuConfig`].
    pub fn config(&self) -> &CpuConfig {
        &self.config
    }

    /// Update the session's [`CpuConfig`] after validating quotas fail-closed.
    pub fn set_config(&mut self, config: CpuConfig) -> Result<()> {
        config.validate()?;
        self.config = config;
        Ok(())
    }

    /// Bulk-load a typed EDB tuple before calling [`Self::evaluate`].
    ///
    /// Prefer [`Self::apply_delta`] once the session has been materialized so
    /// updates run incrementally through 3-phase DRed IVM.
    pub fn insert_edb(&mut self, predicate: &str, tuple: impl Into<Tuple>) -> Result<bool> {
        let rel = try_relation_mut(&mut self.edb_store, predicate).ok_or_else(|| {
            XlogError::Compilation(format!("Unknown EDB predicate '{predicate}'"))
        })?;
        let inserted = rel.insert_checked(tuple.into())?;
        if inserted {
            self.materialized = false;
        }
        Ok(inserted)
    }

    /// Remove a typed EDB tuple before calling [`Self::evaluate`].
    pub fn delete_edb(&mut self, predicate: &str, tuple: impl Into<Tuple>) -> Result<bool> {
        let rel = try_relation_mut(&mut self.edb_store, predicate).ok_or_else(|| {
            XlogError::Compilation(format!("Unknown EDB predicate '{predicate}'"))
        })?;
        let tuple = tuple.into();
        rel.validate_tuple(&tuple)?;
        let removed = rel.remove_tuple(&tuple);
        if removed {
            self.materialized = false;
        }
        Ok(removed)
    }

    /// Run a full from-scratch evaluation of all strata (monotone, stratified,
    /// 3-valued WFS, single-agent founded FAEEL, constraints, and queries).
    pub fn evaluate(&mut self) -> Result<EvalStats> {
        let started = Instant::now();
        let quota = QuotaTracker::start(&self.config)?;

        let mut next_store: RelationStore = HashMap::with_capacity(self.program.schemas.len());
        for (name, schema) in &self.program.schemas {
            let rel = self
                .edb_store
                .get(name)
                .map(Arc::clone)
                .unwrap_or_else(|| Arc::new(CpuRelation::new(schema.clone())));
            quota.check_relation_tuples(rel.len(), name)?;
            next_store.insert(name.clone(), rel);
        }
        check_store_global_quotas(&next_store, &self.program, &quota, "initial EDB load")?;

        let mut stats = EvalStats::default();
        for stratum in &self.program.strata {
            quota.check_timeout("stratum evaluation")?;
            stats.strata_evaluated += 1;
            match &stratum.kind {
                CompiledStratumKind::Ordinary(pass) => {
                    evaluate_ordinary_pass_full(pass, &self.edb_store, &mut next_store, &quota)?;
                }
                CompiledStratumKind::Wfs(wfs) => {
                    let iters =
                        evaluate_wfs_pass_full(wfs, &self.edb_store, &mut next_store, &quota)?;
                    stats.wfs_iterations += iters;
                }
            }
            check_store_global_quotas(&next_store, &self.program, &quota, "after stratum")?;
        }

        if self.config.enforce_constraints {
            check_constraints_in_store(&self.program, &next_store)?;
        }

        // Commit atomically only after full evaluation and constraint checks pass.
        self.store = next_store;
        self.materialized = true;
        finalize_stats(&mut stats, &self.program, &self.store, started);
        Ok(stats)
    }

    /// Incrementally apply a typed [`EdbDelta`] using 3-phase DRed IVM for
    /// positive monotone strata and exact alternating-fixpoint recomputation on
    /// affected WFS/non-monotone strata.
    ///
    /// Transactional guarantee: if any quota (`max_iterations`, `max_tuples_per_relation`,
    /// `max_total_tuples`, `max_memory_bytes`, `max_eval_ms`) or integrity constraint
    /// fails, the session rolls back atomically to its exact pre-delta state.
    pub fn apply_delta(&mut self, delta: &EdbDelta) -> Result<EvalStats> {
        self.apply_delta_inner(delta, false).map(|(stats, _)| stats)
    }

    /// Incrementally apply a typed [`EdbDelta`], returning both execution statistics
    /// and the exact net [`RelationDelta`] (added/removed tuples) for every changed
    /// user predicate (both EDB and derived IDB).
    ///
    /// When called before the first full evaluation (`!materialized`), every live
    /// user tuple produced by the initial materialization is reported under `added`.
    /// Preserves the exact transactional rollback guarantee of [`Self::apply_delta`].
    pub fn apply_delta_with_changes(
        &mut self,
        delta: &EdbDelta,
    ) -> Result<(EvalStats, HashMap<String, RelationDelta>)> {
        self.apply_delta_inner(delta, true)
    }

    fn apply_delta_inner(
        &mut self,
        delta: &EdbDelta,
        return_changes: bool,
    ) -> Result<(EvalStats, HashMap<String, RelationDelta>)> {
        let started = Instant::now();
        let quota = QuotaTracker::start(&self.config)?;

        if !self.materialized {
            // Apply staged EDB updates and run initial materialization atomically.
            let prev_edb = self.edb_store.clone();
            let apply_res = (|| -> Result<(EvalStats, HashMap<String, RelationDelta>)> {
                validate_and_apply_edb_delta(&mut self.edb_store, delta)?;
                let stats = self.evaluate()?;
                let mut changes = HashMap::new();
                if return_changes {
                    for (name, rel) in &self.store {
                        if !is_internal_bookkeeping_rel(name)
                            && self.program.schemas.contains_key(name)
                            && !rel.is_empty()
                        {
                            changes.insert(
                                name.clone(),
                                RelationDelta {
                                    added: rel.iter().cloned().collect(),
                                    removed: Vec::new(),
                                },
                            );
                        }
                    }
                }
                Ok((stats, changes))
            })();
            if apply_res.is_err() {
                self.edb_store = prev_edb;
                self.materialized = false;
            }
            return apply_res;
        }

        if delta.is_empty() {
            let mut stats = EvalStats {
                strata_skipped: self.program.strata.len(),
                ..EvalStats::default()
            };
            finalize_stats(&mut stats, &self.program, &self.store, started);
            return Ok((stats, HashMap::new()));
        }

        // Validate all predicates and tuple types BEFORE touching any state.
        validate_edb_delta(&self.edb_store, delta)?;

        // Track O(1) Arc rollback snapshots ONLY for relations actually mutated during this delta.
        let mut edb_backup: RelationStore = HashMap::new();
        let mut store_backup: RelationStore = HashMap::new();

        let res = (|| -> Result<(EvalStats, HashMap<String, RelationDelta>)> {
            let mut changed_deltas: HashMap<String, RelationDelta> = HashMap::new();
            // O(1) Arc pre-update views for predicates that suffered deletions or edits (DRed Phase 1).
            let mut pre_update_rels: RelationStore = HashMap::new();

            // Step 1: Apply EDB deletes & inserts and record exact net EDB deltas.
            let mut touched_edb: HashSet<&str> = HashSet::new();
            for p in delta.deletes.keys() {
                touched_edb.insert(p.as_str());
            }
            for p in delta.inserts.keys() {
                touched_edb.insert(p.as_str());
            }

            for pred in touched_edb {
                let edb_arc = Arc::clone(self.edb_store.get(pred).expect("validated above"));
                edb_backup.entry(pred.to_string()).or_insert(edb_arc);
                let cur_store_arc = Arc::clone(self.store.get(pred).expect("schema initialized"));
                store_backup
                    .entry(pred.to_string())
                    .or_insert_with(|| Arc::clone(&cur_store_arc));

                let mut net = RelationDelta::default();
                let mut had_delete = false;
                let mut had_insert = false;

                if let Some(dels) = delta.deletes.get(pred) {
                    let has_any = dels.iter().any(|t| self.edb_store[pred].contains_tuple(t));
                    if has_any {
                        let edb_mut = relation_mut(&mut self.edb_store, pred);
                        for t in dels {
                            if edb_mut.remove_tuple(t) {
                                net.removed.push(t.clone());
                                had_delete = true;
                            }
                        }
                    }
                }
                if let Some(ins) = delta.inserts.get(pred) {
                    let has_any = ins.iter().any(|t| !self.edb_store[pred].contains_tuple(t));
                    if has_any {
                        let edb_mut = relation_mut(&mut self.edb_store, pred);
                        for t in ins {
                            if edb_mut.insert_unchecked(t.clone()) {
                                // If a tuple was both deleted and re-inserted in the same delta, cancel it out.
                                if let Some(pos) = net.removed.iter().position(|r| r == t) {
                                    net.removed.swap_remove(pos);
                                } else {
                                    net.added.push(t.clone());
                                    had_insert = true;
                                }
                            }
                        }
                    }
                }

                if !net.is_empty() {
                    quota.check_relation_tuples(
                        self.edb_store[pred].len(),
                        &format!("EDB '{pred}'"),
                    )?;
                    // Capture O(1) Arc pre-update store relation (with cached indexes intact) for Phase 1 DRed.
                    pre_update_rels.insert(pred.to_string(), cur_store_arc);
                    // For pure-EDB predicates (not head of any rule), update `self.store` immediately.
                    // For hybrid EDB+IDB predicates, the stratum owning `pred` updates `self.store[pred]`.
                    let is_idb_head = self.program.rules_by_head.contains_key(pred);
                    if !is_idb_head {
                        let st = relation_mut(&mut self.store, pred);
                        if had_delete {
                            for t in &net.removed {
                                st.remove_tuple(t);
                            }
                        }
                        if had_insert {
                            for t in &net.added {
                                st.insert_unchecked(t.clone());
                            }
                        }
                    }
                    changed_deltas.insert(pred.to_string(), net);
                }
            }

            if changed_deltas.is_empty() {
                let mut stats = EvalStats {
                    strata_skipped: self.program.strata.len(),
                    ..EvalStats::default()
                };
                finalize_stats(&mut stats, &self.program, &self.store, started);
                return Ok((stats, HashMap::new()));
            }

            let mut stats = EvalStats::default();

            // Step 2: Propagate deltas through topological strata.
            for stratum in &self.program.strata {
                quota.check_timeout("DRed stratum step")?;

                let dep_changed = stratum
                    .dependencies
                    .iter()
                    .any(|dep| changed_deltas.get(dep).is_some_and(|d| !d.is_empty()));
                let head_edb_changed = stratum
                    .head_predicates
                    .iter()
                    .any(|h| changed_deltas.get(h).is_some_and(|d| !d.is_empty()));

                if !dep_changed && !head_edb_changed {
                    stats.strata_skipped += 1;
                    continue;
                }

                stats.strata_evaluated += 1;

                // O(1) Arc backup of heads (and WFS L/U companions) before mutating this stratum.
                for h in &stratum.head_predicates {
                    if let Some(rel) = self.store.get(h) {
                        store_backup
                            .entry(h.clone())
                            .or_insert_with(|| Arc::clone(rel));
                    }
                    if self.program.wfs_predicates.contains(h) {
                        let ln = lower_rel_name(h);
                        let un = upper_rel_name(h);
                        if let Some(rel) = self.store.get(&ln) {
                            store_backup.entry(ln).or_insert_with(|| Arc::clone(rel));
                        }
                        if let Some(rel) = self.store.get(&un) {
                            store_backup.entry(un).or_insert_with(|| Arc::clone(rel));
                        }
                    }
                }

                match &stratum.kind {
                    CompiledStratumKind::Ordinary(pass) if pass.is_positive_monotone => {
                        stats.dred_strata += 1;
                        update_monotone_stratum_dred(
                            stratum,
                            pass,
                            &self.edb_store,
                            &mut self.store,
                            &mut pre_update_rels,
                            &mut changed_deltas,
                            &quota,
                        )?;
                    }
                    CompiledStratumKind::Ordinary(pass) => {
                        update_non_monotone_ordinary_stratum(
                            stratum,
                            pass,
                            &self.edb_store,
                            &mut self.store,
                            &mut pre_update_rels,
                            &mut changed_deltas,
                            &quota,
                        )?;
                    }
                    CompiledStratumKind::Wfs(wfs) => {
                        let iters = update_wfs_stratum(
                            wfs,
                            &self.edb_store,
                            &mut self.store,
                            &mut pre_update_rels,
                            &mut changed_deltas,
                            &quota,
                        )?;
                        stats.wfs_iterations += iters;
                    }
                }

                check_store_global_quotas(&self.store, &self.program, &quota, "DRed delta step")?;
            }

            if self.config.enforce_constraints {
                check_constraints_in_store(&self.program, &self.store)?;
            }

            finalize_stats(&mut stats, &self.program, &self.store, started);
            let user_changes = if return_changes {
                changed_deltas
                    .into_iter()
                    .filter(|(name, d)| {
                        !is_internal_bookkeeping_rel(name)
                            && self.program.schemas.contains_key(name)
                            && !d.is_empty()
                    })
                    .collect()
            } else {
                HashMap::new()
            };
            Ok((stats, user_changes))
        })();

        if res.is_err() {
            // Atomic O(1) rollback of all touched EDB and derived relations.
            for (k, v) in edb_backup {
                self.edb_store.insert(k, v);
            }
            for (k, v) in store_backup {
                self.store.insert(k, v);
            }
        }

        res
    }

    /// Return the materialized definitely-true (`L`) relation for `predicate`.
    pub fn relation(&self, predicate: &str) -> Option<&CpuRelation> {
        self.store.get(predicate).map(Arc::as_ref)
    }

    /// Return the materialized upper/possible (`U`) relation for `predicate`.
    ///
    /// For stratified predicates (`L == U`), this returns the same relation as [`Self::relation`].
    /// For 3-valued WFS/FAEEL predicates, this returns the upper bound `U` (`possible`).
    pub fn possible_relation(&self, predicate: &str) -> Option<&CpuRelation> {
        if self.program.wfs_predicates.contains(predicate) {
            self.store.get(&upper_rel_name(predicate)).map(Arc::as_ref)
        } else {
            self.store.get(predicate).map(Arc::as_ref)
        }
    }

    /// Return the materialized base EDB relation for `predicate`.
    pub fn edb_relation(&self, predicate: &str) -> Option<&CpuRelation> {
        self.edb_store.get(predicate).map(Arc::as_ref)
    }

    /// Query the 3-valued truth status (`True`, `Undefined`, `False`) of a ground atom.
    pub fn truth_value(&self, predicate: &str, tuple: &[ScalarValue]) -> TruthValue {
        if self
            .store
            .get(predicate)
            .is_some_and(|rel| rel.contains(tuple))
        {
            return TruthValue::True;
        }
        if self.program.wfs_predicates.contains(predicate)
            && self
                .store
                .get(&upper_rel_name(predicate))
                .is_some_and(|rel| rel.contains(tuple))
        {
            return TruthValue::Undefined;
        }
        TruthValue::False
    }

    /// Return all undefined (`U \ L`, contested/cyclic) tuples for `predicate` in sorted order.
    pub fn undefined_tuples(&self, predicate: &str) -> Vec<Tuple> {
        if !self.program.wfs_predicates.contains(predicate) {
            return Vec::new();
        }
        let Some(upper) = self.store.get(&upper_rel_name(predicate)) else {
            return Vec::new();
        };
        let lower = self.store.get(predicate);
        let mut out: Vec<Tuple> = upper
            .iter()
            .filter(|t| !lower.is_some_and(|l| l.contains_tuple(t)))
            .cloned()
            .collect();
        out.sort();
        out
    }

    /// Return materialized results for authored `query(...)` statement `query_index`.
    pub fn query_results(&self, query_index: usize) -> Option<&CpuRelation> {
        let q = self.program.queries.get(query_index)?;
        self.store.get(&q.relation_name).map(Arc::as_ref)
    }

    /// Return the materialized witness relation for authored integrity constraint
    /// `constraint_index` (empty when the constraint is satisfied).
    pub fn constraint_witnesses(&self, constraint_index: usize) -> Option<&CpuRelation> {
        let c = self
            .program
            .constraints
            .iter()
            .find(|c| c.index == constraint_index)?;
        self.store.get(&c.relation_name).map(Arc::as_ref)
    }

    /// Return any violated authored integrity constraints in the current materialized state,
    /// including concrete witness column names and sorted witness tuples.
    pub fn constraint_violations(&self) -> Vec<ConstraintViolation> {
        self.program
            .constraints
            .iter()
            .filter_map(|c| {
                let rel = self.store.get(&c.relation_name)?;
                if rel.is_empty() {
                    return None;
                }
                Some(ConstraintViolation {
                    index: c.index,
                    description: c.description.clone(),
                    witness_columns: c.witness_columns.clone(),
                    witnesses: rel.sorted_tuples(),
                })
            })
            .collect()
    }
}

fn validate_edb_delta(edb_store: &RelationStore, delta: &EdbDelta) -> Result<()> {
    for (pred, tuples) in &delta.deletes {
        let rel = edb_store
            .get(pred)
            .ok_or_else(|| XlogError::Compilation(format!("Unknown EDB predicate '{pred}'")))?;
        for t in tuples {
            rel.validate_tuple(t)?;
        }
    }
    for (pred, tuples) in &delta.inserts {
        let rel = edb_store
            .get(pred)
            .ok_or_else(|| XlogError::Compilation(format!("Unknown EDB predicate '{pred}'")))?;
        for t in tuples {
            rel.validate_tuple(t)?;
        }
    }
    Ok(())
}

fn validate_and_apply_edb_delta(edb_store: &mut RelationStore, delta: &EdbDelta) -> Result<()> {
    validate_edb_delta(edb_store, delta)?;
    for (pred, tuples) in &delta.deletes {
        if tuples.iter().any(|t| edb_store[pred].contains_tuple(t)) {
            let rel = relation_mut(edb_store, pred);
            for t in tuples {
                rel.remove_tuple(t);
            }
        }
    }
    for (pred, tuples) in &delta.inserts {
        if tuples.iter().any(|t| !edb_store[pred].contains_tuple(t)) {
            let rel = relation_mut(edb_store, pred);
            for t in tuples {
                rel.insert_unchecked(t.clone());
            }
        }
    }
    Ok(())
}

const CPU_CONSTRAINT_WITNESS_SAMPLE_LIMIT: usize = 256;

fn scalar_value_to_constraint_witness(value: ScalarValue) -> xlog_core::ConstraintWitnessValue {
    match value {
        ScalarValue::Bool(v) => xlog_core::ConstraintWitnessValue::Bool(v),
        ScalarValue::U32(v) => xlog_core::ConstraintWitnessValue::U32(v),
        ScalarValue::I32(v) => xlog_core::ConstraintWitnessValue::I32(v),
        ScalarValue::U64(v) => xlog_core::ConstraintWitnessValue::U64(v),
        ScalarValue::I64(v) => xlog_core::ConstraintWitnessValue::I64(v),
        ScalarValue::F32(v) => xlog_core::ConstraintWitnessValue::F32(v),
        ScalarValue::F64(v) => xlog_core::ConstraintWitnessValue::F64(v),
        ScalarValue::Symbol(id) => xlog_core::ConstraintWitnessValue::Symbol(
            xlog_core::symbol::resolve_checked(id).unwrap_or_else(|| format!("<sym:{id}>")),
        ),
    }
}

fn check_constraints_in_store(program: &CpuProgram, store: &RelationStore) -> Result<()> {
    for c in &program.constraints {
        if let Some(rel) = store.get(&c.relation_name) {
            if !rel.is_empty() {
                let mut rows: Vec<&Tuple> = rel.iter().collect();
                rows.sort();
                let truncated = rows.len() > CPU_CONSTRAINT_WITNESS_SAMPLE_LIMIT;
                let sample_rows = rows
                    .into_iter()
                    .take(CPU_CONSTRAINT_WITNESS_SAMPLE_LIMIT)
                    .map(|tuple| {
                        tuple
                            .as_slice()
                            .iter()
                            .copied()
                            .map(scalar_value_to_constraint_witness)
                            .collect()
                    })
                    .collect();
                return Err(XlogError::ConstraintViolation {
                    constraint_index: c.index,
                    relation_name: c.relation_name.clone(),
                    witness_rows: rel.len(),
                    details: Some(Box::new(xlog_core::ConstraintViolationDetails {
                        body: None,
                        witness_columns: c.witness_columns.clone(),
                        sample_rows,
                        truncated,
                    })),
                });
            }
        }
    }
    Ok(())
}

fn check_store_global_quotas(
    store: &RelationStore,
    program: &CpuProgram,
    quota: &QuotaTracker<'_>,
    context: &str,
) -> Result<()> {
    let mut total_tuples = 0usize;
    let mut total_bytes = 0u64;
    for (name, rel) in store {
        if is_internal_bookkeeping_rel(name) {
            continue;
        }
        if program.schemas.contains_key(name) {
            total_tuples = total_tuples.saturating_add(rel.len());
            total_bytes = total_bytes.saturating_add(rel.estimated_bytes());
        }
    }
    quota.check_total_tuples(total_tuples, context)?;
    quota.check_memory_bytes(total_bytes, context)?;
    Ok(())
}

fn is_internal_bookkeeping_rel(name: &str) -> bool {
    name.starts_with("__xlog_cpu_")
}

fn finalize_stats(
    stats: &mut EvalStats,
    program: &CpuProgram,
    store: &RelationStore,
    started: Instant,
) {
    let mut total_tuples = 0usize;
    let mut total_bytes = 0u64;
    for (name, rel) in store {
        if !is_internal_bookkeeping_rel(name) && program.schemas.contains_key(name) {
            total_tuples = total_tuples.saturating_add(rel.len());
            total_bytes = total_bytes.saturating_add(rel.estimated_bytes());
        }
    }
    stats.elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    stats.total_live_tuples = total_tuples;
    stats.estimated_memory_bytes = total_bytes;
}

// =============================================================================
// Full Stratum Evaluation (Ordinary & Van Gelder WFS Alternating Fixpoint)
// =============================================================================

fn evaluate_ordinary_pass_full(
    pass: &CompiledOrdinaryPass,
    edb_store: &RelationStore,
    store: &mut RelationStore,
    quota: &QuotaTracker<'_>,
) -> Result<()> {
    for stratum in &pass.plan.strata {
        for &scc_id in &stratum.sccs {
            let scc = &pass.plan.sccs[scc_id as usize];
            let rules = &pass.plan.rules_by_scc[scc_id as usize];
            if rules.is_empty() {
                continue;
            }
            if !scc.is_recursive {
                evaluate_non_recursive_rules(rules, pass, edb_store, store, quota)?;
            } else {
                evaluate_recursive_scc_seminaive(
                    &scc.predicates,
                    rules,
                    pass,
                    edb_store,
                    store,
                    quota,
                )?;
            }
        }
    }
    Ok(())
}

fn evaluate_non_recursive_rules(
    rules: &[CompiledRule],
    pass: &CompiledOrdinaryPass,
    edb_store: &RelationStore,
    store: &mut RelationStore,
    quota: &QuotaTracker<'_>,
) -> Result<()> {
    let mut head_outputs: HashMap<String, CpuRelation> = HashMap::new();
    for rule in rules {
        quota.check_timeout(&format!("rule '{}'", rule.head))?;
        let produced = eval_rir(&rule.body, store, &pass.id_to_name, None, quota)?;
        let target_schema = pass
            .schemas
            .get(&rule.head)
            .cloned()
            .unwrap_or_else(|| produced.schema().clone());
        let entry = head_outputs.entry(rule.head.clone()).or_insert_with(|| {
            edb_store
                .get(&rule.head)
                .map(|r| r.clone_rows_only())
                .unwrap_or_else(|| CpuRelation::new(target_schema.clone()))
        });
        for t in produced.iter() {
            entry.insert_unchecked(coerce_tuple_to_schema(t, entry.schema())?);
            quota.check_relation_tuples(entry.len(), &rule.head)?;
        }
        quota.check_memory_bytes(entry.estimated_bytes(), &rule.head)?;
    }
    for (head, rel) in head_outputs {
        store.insert(head, Arc::new(rel));
    }
    Ok(())
}

fn evaluate_recursive_scc_seminaive(
    scc_preds: &[String],
    rules: &[CompiledRule],
    pass: &CompiledOrdinaryPass,
    edb_store: &RelationStore,
    store: &mut RelationStore,
    quota: &QuotaTracker<'_>,
) -> Result<()> {
    let scc_set: HashSet<&str> = scc_preds.iter().map(String::as_str).collect();
    let max_iters = quota.max_iterations();

    // Seed each SCC head with its base EDB facts (if any).
    for pred in scc_preds {
        let schema = pass
            .schemas
            .get(pred)
            .cloned()
            .or_else(|| store.get(pred).map(|r| r.schema().clone()))
            .unwrap_or_else(|| Schema::new(Vec::new()));
        let base = edb_store
            .get(pred)
            .map(Arc::clone)
            .unwrap_or_else(|| Arc::new(CpuRelation::new(schema)));
        store.insert(pred.clone(), base);
    }

    // Iteration 0: evaluate all rules once against base/EDB state to seed initial deltas.
    let mut deltas: HashMap<String, CpuRelation> = HashMap::new();
    for pred in scc_preds {
        let schema = store[pred].schema().clone();
        let mut d = CpuRelation::new(schema);
        for t in store[pred].iter() {
            d.insert_unchecked(t.clone());
        }
        deltas.insert(pred.clone(), d);
    }

    let mut initial_additions: HashMap<String, Vec<Tuple>> = HashMap::new();
    for rule in rules {
        quota.check_timeout(&format!("recursive init '{}'", rule.head))?;
        let produced = eval_rir(&rule.body, store, &pass.id_to_name, None, quota)?;
        let target_schema = store[&rule.head].schema().clone();
        let out = initial_additions.entry(rule.head.clone()).or_default();
        for t in produced.iter() {
            let coerced = coerce_tuple_to_schema(t, &target_schema)?;
            if !store[&rule.head].contains_tuple(&coerced) {
                out.push(coerced);
            }
        }
    }
    for (head, rows) in initial_additions {
        if rows.is_empty() {
            continue;
        }
        let st = relation_mut(store, &head);
        let dt = deltas.get_mut(&head).expect("delta seeded");
        for t in rows {
            if st.insert_unchecked(t.clone()) {
                dt.insert_unchecked(t);
            }
        }
        quota.check_relation_tuples(st.len(), &head)?;
        quota.check_memory_bytes(st.estimated_bytes(), &head)?;
    }

    // Semi-naive fixpoint loop.
    for iter in 0..max_iters {
        if deltas.values().all(CpuRelation::is_empty) {
            return Ok(());
        }
        quota.check_timeout(&format!("semi-naive iteration {}", iter + 1))?;

        let mut next_additions: HashMap<String, Vec<Tuple>> = HashMap::new();
        for rule in rules {
            let scan_targets = collect_scan_positions(&rule.body, &pass.id_to_name);
            for (ordinal, rel_name) in scan_targets {
                if !scc_set.contains(rel_name.as_str()) {
                    continue;
                }
                let Some(delta_rel) = deltas.get(&rel_name) else {
                    continue;
                };
                if delta_rel.is_empty() {
                    continue;
                }
                let produced = eval_rir(
                    &rule.body,
                    store,
                    &pass.id_to_name,
                    Some(ScanOverride {
                        target_ordinal: ordinal,
                        replacement: delta_rel,
                    }),
                    quota,
                )?;
                let target_schema = store[&rule.head].schema().clone();
                let out = next_additions.entry(rule.head.clone()).or_default();
                for t in produced.iter() {
                    let coerced = coerce_tuple_to_schema(t, &target_schema)?;
                    if !store[&rule.head].contains_tuple(&coerced) {
                        out.push(coerced);
                    }
                }
            }
        }

        let mut next_deltas: HashMap<String, CpuRelation> = HashMap::new();
        for pred in scc_preds {
            next_deltas.insert(pred.clone(), CpuRelation::new(store[pred].schema().clone()));
        }
        for (head, rows) in next_additions {
            if rows.is_empty() {
                continue;
            }
            let st = relation_mut(store, &head);
            let dt = next_deltas.get_mut(&head).expect("delta exists");
            for t in rows {
                if st.insert_unchecked(t.clone()) {
                    dt.insert_unchecked(t);
                }
            }
            quota.check_relation_tuples(st.len(), &head)?;
            quota.check_memory_bytes(st.estimated_bytes(), &head)?;
        }
        deltas = next_deltas;
    }

    if deltas.values().all(CpuRelation::is_empty) {
        Ok(())
    } else {
        Err(XlogError::Execution(format!(
            "CPU recursive SCC {:?} exceeded iteration limit ({})",
            scc_preds, max_iters
        )))
    }
}

fn evaluate_wfs_pass_full(
    wfs: &CompiledWfsPass,
    edb_store: &RelationStore,
    store: &mut RelationStore,
    quota: &QuotaTracker<'_>,
) -> Result<usize> {
    if !wfs.is_cyclic_negation {
        // Stratified 3-valued propagation: `L` and `U` depend only on lower strata
        // (and positive recursion within this SCC), so one lower pass and one upper pass
        // compute exact `(L, U)` with zero snapshot overhead and zero full-store cloning.
        evaluate_ordinary_pass_full(&wfs.lower, edb_store, store, quota)?;
        let lower_rels: RelationStore = wfs
            .head_predicates
            .iter()
            .map(|p| (p.clone(), Arc::clone(&store[p])))
            .collect();

        evaluate_ordinary_pass_full(&wfs.upper, edb_store, store, quota)?;
        let upper_rels: RelationStore = wfs
            .head_predicates
            .iter()
            .map(|p| (p.clone(), Arc::clone(&store[p])))
            .collect();

        for p in &wfs.head_predicates {
            let l = Arc::clone(&lower_rels[p]);
            let u = Arc::clone(&upper_rels[p]);
            store.insert(p.clone(), Arc::clone(&l));
            store.insert(lower_rel_name(p), l);
            store.insert(upper_rel_name(p), u);
        }
        return Ok(1);
    }

    let max_iters = wfs
        .directive_max_iterations
        .min(quota.max_iterations())
        .max(1);

    // 1. Initial over-approximation U_0 (internal negations dropped).
    evaluate_ordinary_pass_full(&wfs.overapprox, edb_store, store, quota)?;
    let mut upper_rels: RelationStore = wfs
        .head_predicates
        .iter()
        .map(|p| (p.clone(), Arc::clone(&store[p])))
        .collect();

    // 2. Initial lower bound L_0 (base EDB facts only).
    let mut lower_rels: RelationStore = wfs
        .head_predicates
        .iter()
        .map(|p| {
            let rel = edb_store
                .get(p)
                .map(Arc::clone)
                .unwrap_or_else(|| Arc::new(CpuRelation::new(store[p].schema().clone())));
            (p.clone(), rel)
        })
        .collect();

    // 3. Van Gelder alternating fixpoint until (L, U) converges.
    let mut iterations_done = 0usize;
    let loop_res = (|| -> Result<usize> {
        for iter in 0..max_iters {
            iterations_done = iter + 1;
            quota.check_timeout(&format!("WFS iteration {}", iter + 1))?;

            // Compute L_{k+1} using frozen U_k and L_k (O(1) Arc snapshot installs).
            for (src, snap) in &wfs.upper_snapshots {
                store.insert(snap.clone(), Arc::clone(&upper_rels[src]));
            }
            for (src, snap) in &wfs.lower_snapshots {
                store.insert(snap.clone(), Arc::clone(&lower_rels[src]));
            }
            evaluate_ordinary_pass_full(&wfs.lower, edb_store, store, quota)?;
            let next_lower: RelationStore = wfs
                .head_predicates
                .iter()
                .map(|p| (p.clone(), Arc::clone(&store[p])))
                .collect();

            // Compute U_{k+1} using frozen L_{k+1} and U_k.
            for (src, snap) in &wfs.lower_snapshots {
                store.insert(snap.clone(), Arc::clone(&next_lower[src]));
            }
            for (src, snap) in &wfs.upper_snapshots {
                store.insert(snap.clone(), Arc::clone(&upper_rels[src]));
            }
            evaluate_ordinary_pass_full(&wfs.upper, edb_store, store, quota)?;
            let next_upper: RelationStore = wfs
                .head_predicates
                .iter()
                .map(|p| (p.clone(), Arc::clone(&store[p])))
                .collect();

            let converged = wfs.head_predicates.iter().all(|p| {
                lower_rels[p].set_eq(&next_lower[p]) && upper_rels[p].set_eq(&next_upper[p])
            });
            lower_rels = next_lower;
            upper_rels = next_upper;
            if converged {
                return Ok(iterations_done);
            }
        }

        Err(XlogError::Execution(format!(
            "CPU WFS SCC {:?} did not converge within {} alternating-fixpoint iterations",
            wfs.head_predicates, max_iters
        )))
    })();

    // Clean up temporary snapshot entries from `store`.
    for (_, snap) in &wfs.upper_snapshots {
        store.remove(snap);
    }
    for (_, snap) in &wfs.lower_snapshots {
        store.remove(snap);
    }

    let iters = loop_res?;
    for p in &wfs.head_predicates {
        let l = lower_rels.remove(p).expect("present");
        let u = upper_rels.remove(p).expect("present");
        store.insert(p.clone(), Arc::clone(&l));
        store.insert(lower_rel_name(p), l);
        store.insert(upper_rel_name(p), u);
    }
    Ok(iters)
}

// =============================================================================
// Incremental 3-Phase DRed IVM & Stratum Delta Propagation
// =============================================================================

fn evaluate_lower_insert_deltas(
    rules: &[&CompiledRule],
    head_set: &HashSet<&str>,
    pass: &CompiledOrdinaryPass,
    store: &mut RelationStore,
    changed_deltas: &HashMap<String, RelationDelta>,
    out_deltas: &mut HashMap<String, CpuRelation>,
    quota: &QuotaTracker<'_>,
) -> Result<()> {
    let mut ins_additions: HashMap<String, Vec<Tuple>> = HashMap::new();
    for rule in rules {
        let scans = collect_scan_positions(&rule.body, &pass.id_to_name);
        for (ordinal, rel_name) in scans {
            if head_set.contains(rel_name.as_str()) {
                continue;
            }
            let Some(dep_delta) = changed_deltas.get(&rel_name) else {
                continue;
            };
            if dep_delta.added.is_empty() {
                continue;
            }
            let mut delta_rel = CpuRelation::new(store[&rel_name].schema().clone());
            for t in &dep_delta.added {
                delta_rel.insert_unchecked(t.clone());
            }
            let produced = eval_rir(
                &rule.body,
                store,
                &pass.id_to_name,
                Some(ScanOverride {
                    target_ordinal: ordinal,
                    replacement: &delta_rel,
                }),
                quota,
            )?;
            let target_schema = store[&rule.head].schema().clone();
            let out = ins_additions.entry(rule.head.clone()).or_default();
            for t in produced.iter() {
                let coerced = coerce_tuple_to_schema(t, &target_schema)?;
                if !store[&rule.head].contains_tuple(&coerced) {
                    out.push(coerced);
                }
            }
        }
    }
    for (head, rows) in ins_additions {
        if rows.is_empty() {
            continue;
        }
        let st = relation_mut(store, &head);
        let dt = out_deltas.get_mut(&head).expect("delta exists");
        for t in rows {
            if st.insert_unchecked(t.clone()) {
                dt.insert_unchecked(t);
            }
        }
        quota.check_relation_tuples(st.len(), &head)?;
    }
    Ok(())
}

struct ScanInfo {
    ordinal: usize,
    rel_name: String,
}

fn trace_output_column_origins(
    node: &RirNode,
    id_to_name: &HashMap<RelId, String>,
    store: &RelationStore,
    ordinal: &mut usize,
    scans: &mut Vec<ScanInfo>,
) -> Option<Vec<Option<(usize, usize)>>> {
    match node {
        RirNode::Unit => Some(Vec::new()),
        RirNode::Scan { rel } => {
            let cur_ord = *ordinal;
            *ordinal += 1;
            let name = id_to_name.get(rel)?;
            let arity = store.get(name)?.schema().arity();
            scans.push(ScanInfo {
                ordinal: cur_ord,
                rel_name: name.clone(),
            });
            Some((0..arity).map(|c| Some((cur_ord, c))).collect())
        }
        RirNode::Filter { input, .. } | RirNode::Distinct { input, .. } => {
            trace_output_column_origins(input, id_to_name, store, ordinal, scans)
        }
        RirNode::Project { input, columns } => {
            let child = trace_output_column_origins(input, id_to_name, store, ordinal, scans)?;
            let mut out = Vec::with_capacity(columns.len());
            for col in columns {
                match col {
                    ProjectExpr::Column(idx) => {
                        out.push(child.get(*idx).copied().flatten());
                    }
                    ProjectExpr::Computed(_, _) => out.push(None),
                }
            }
            Some(out)
        }
        RirNode::Join {
            left,
            right,
            join_type,
            ..
        } => match join_type {
            JoinType::Inner => {
                let mut l = trace_output_column_origins(left, id_to_name, store, ordinal, scans)?;
                let r = trace_output_column_origins(right, id_to_name, store, ordinal, scans)?;
                l.extend(r);
                Some(l)
            }
            JoinType::Semi => {
                let l = trace_output_column_origins(left, id_to_name, store, ordinal, scans)?;
                let mut skipped = Vec::new();
                collect_scan_positions_inner(right, id_to_name, ordinal, &mut skipped);
                Some(l)
            }
            JoinType::Anti | JoinType::LeftOuter => None,
        },
        RirNode::ChainJoin { fallback, .. } | RirNode::MultiWayJoin { fallback, .. } => {
            trace_output_column_origins(fallback, id_to_name, store, ordinal, scans)
        }
        RirNode::Union { .. }
        | RirNode::GroupBy { .. }
        | RirNode::Diff { .. }
        | RirNode::Fixpoint { .. }
        | RirNode::TensorMaskedJoin { .. } => None,
    }
}

enum Phase3Restriction {
    Empty,
    Restricted {
        target_ordinal: usize,
        replacement: CpuRelation,
    },
    Full,
}

fn build_phase3_key_restriction(
    rule: &CompiledRule,
    over_deleted_head: &CpuRelation,
    id_to_name: &HashMap<RelId, String>,
    store: &RelationStore,
) -> Phase3Restriction {
    if over_deleted_head.is_empty() {
        return Phase3Restriction::Empty;
    }
    let mut ordinal = 0usize;
    let mut scans = Vec::new();
    let Some(origins) =
        trace_output_column_origins(&rule.body, id_to_name, store, &mut ordinal, &mut scans)
    else {
        return Phase3Restriction::Full;
    };
    if origins.len() != over_deleted_head.schema().arity() {
        return Phase3Restriction::Full;
    }

    let mut by_scan: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (head_col, origin) in origins.iter().enumerate() {
        if let Some((scan_ord, scan_col)) = *origin {
            by_scan
                .entry(scan_ord)
                .or_default()
                .push((head_col, scan_col));
        }
    }

    let scan_names: HashMap<usize, &str> = scans
        .iter()
        .map(|s| (s.ordinal, s.rel_name.as_str()))
        .collect();

    let mut best: Option<(usize, CpuRelation)> = None;
    for (scan_ord, col_pairs) in by_scan {
        let Some(&rel_name) = scan_names.get(&scan_ord) else {
            continue;
        };
        let Some(scan_rel) = store.get(rel_name) else {
            continue;
        };
        if scan_rel.is_empty() {
            return Phase3Restriction::Empty;
        }

        let scan_cols: Vec<usize> = col_pairs.iter().map(|&(_, sc)| sc).collect();
        let scan_schema = scan_rel.schema();
        let head_schema = over_deleted_head.schema();
        // If head->scan coercion would narrow a float column back into an integer
        // column (potentially lossy for large integers), skip restriction on this scan.
        let has_lossy_narrowing = col_pairs.iter().any(|&(hc, sc)| {
            matches!(
                head_schema.column_type(hc),
                Some(ScalarType::F32 | ScalarType::F64)
            ) && !matches!(
                scan_schema.column_type(sc),
                Some(ScalarType::F32 | ScalarType::F64)
            )
        });
        if has_lossy_narrowing {
            continue;
        }
        let full_row_identity = scan_cols.len() == scan_schema.arity()
            && scan_cols.iter().enumerate().all(|(i, &c)| i == c);

        let mut restricted = CpuRelation::new(scan_schema.clone());
        if full_row_identity {
            for o_row in over_deleted_head.iter() {
                let mut key_vals = Vec::with_capacity(col_pairs.len());
                let mut ok = true;
                for &(hc, sc) in &col_pairs {
                    let expected_ty = scan_schema
                        .column_type(sc)
                        .unwrap_or(o_row[hc].scalar_type());
                    match o_row[hc].coerce_to(expected_ty) {
                        Ok(v) => key_vals.push(v),
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    let candidate = Tuple::new(key_vals);
                    if scan_rel.contains_tuple(&candidate) {
                        restricted.insert_unchecked(candidate);
                    }
                }
            }
        } else {
            let index = scan_rel.get_or_build_index(&scan_cols);
            let mut seen_keys: HashSet<JoinKey> = HashSet::new();
            for o_row in over_deleted_head.iter() {
                let mut key_vals = Vec::with_capacity(col_pairs.len());
                let mut ok = true;
                for &(hc, sc) in &col_pairs {
                    let expected_ty = scan_schema
                        .column_type(sc)
                        .unwrap_or(o_row[hc].scalar_type());
                    match o_row[hc].coerce_to(expected_ty) {
                        Ok(v) => key_vals.push(v),
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                let key: JoinKey = key_vals.into_boxed_slice();
                if seen_keys.insert(key.clone()) {
                    if let Some(matches) = index.get(&key) {
                        for m in matches {
                            restricted.insert_unchecked(m.clone());
                        }
                    }
                }
            }
        }

        if restricted.is_empty() {
            return Phase3Restriction::Empty;
        }
        if restricted.len() < scan_rel.len() {
            let is_better = best
                .as_ref()
                .is_none_or(|(_, cur)| restricted.len() < cur.len());
            if is_better {
                best = Some((scan_ord, restricted));
            }
        }
    }

    match best {
        Some((target_ordinal, replacement)) => Phase3Restriction::Restricted {
            target_ordinal,
            replacement,
        },
        None => Phase3Restriction::Full,
    }
}

fn update_monotone_stratum_dred(
    stratum: &CompiledStratum,
    pass: &CompiledOrdinaryPass,
    edb_store: &RelationStore,
    store: &mut RelationStore,
    pre_update_rels: &mut RelationStore,
    changed_deltas: &mut HashMap<String, RelationDelta>,
    quota: &QuotaTracker<'_>,
) -> Result<()> {
    let rules: Vec<&CompiledRule> = pass.plan.rules_by_scc.iter().flatten().collect();
    if rules.is_empty() {
        return Ok(());
    }

    let head_set: HashSet<&str> = stratum.head_predicates.iter().map(String::as_str).collect();
    let has_deletes = stratum
        .dependencies
        .iter()
        .chain(stratum.head_predicates.iter())
        .any(|p| changed_deltas.get(p).is_some_and(|d| !d.removed.is_empty()));
    let has_lower_inserts = stratum
        .dependencies
        .iter()
        .any(|p| changed_deltas.get(p).is_some_and(|d| !d.added.is_empty()));

    // O(1) Arc snapshot of pre-update head relations so downstream strata can read R_old.
    let mut r_old_heads: RelationStore = HashMap::new();
    for h in &stratum.head_predicates {
        r_old_heads.insert(h.clone(), Arc::clone(&store[h]));
    }

    if !has_deletes {
        // Fast insert-only path: propagate only newly added tuples with zero over-deletion!
        let mut cur_deltas: HashMap<String, CpuRelation> = HashMap::new();
        for h in &stratum.head_predicates {
            let mut d = CpuRelation::new(store[h].schema().clone());
            // Apply any direct EDB insertions on a hybrid head predicate.
            if let Some(edb_delta) = changed_deltas.get(h) {
                if !edb_delta.added.is_empty() {
                    let st = relation_mut(store, h);
                    for t in &edb_delta.added {
                        if st.insert_unchecked(t.clone()) {
                            d.insert_unchecked(t.clone());
                        }
                    }
                }
            }
            cur_deltas.insert(h.clone(), d);
        }

        // Step 1: 1-step delta evaluation from changed lower-stratum dependencies.
        evaluate_lower_insert_deltas(
            &rules,
            &head_set,
            pass,
            store,
            changed_deltas,
            &mut cur_deltas,
            quota,
        )?;

        // Step 2: If recursive, run semi-naive fixpoint from `cur_deltas`.
        if pass.is_recursive {
            propagate_seminaive_deltas(&rules, &head_set, pass, store, cur_deltas, quota)?;
        }

        record_net_deltas(
            &stratum.head_predicates,
            &r_old_heads,
            store,
            pre_update_rels,
            changed_deltas,
        );
        return Ok(());
    }

    // -------------------------------------------------------------------------
    // Full 3-Phase DRed (Deletions present on at least one dependency or head EDB)
    // -------------------------------------------------------------------------

    // Temporarily swap changed dependency relations in `store` with O(1) Arc pre-update views.
    let mut swapped_deps: Vec<(String, Arc<CpuRelation>)> = Vec::new();
    for dep in &stratum.dependencies {
        if let Some(old_rel) = pre_update_rels.remove(dep) {
            let new_rel = store.insert(dep.clone(), old_rel).expect("dep in store");
            swapped_deps.push((dep.clone(), new_rel));
        }
    }

    let phase1_result = (|| -> Result<HashMap<String, CpuRelation>> {
        let mut over_deleted: HashMap<String, CpuRelation> = stratum
            .head_predicates
            .iter()
            .map(|h| (h.clone(), CpuRelation::new(store[h].schema().clone())))
            .collect();
        let mut o_delta: HashMap<String, CpuRelation> = stratum
            .head_predicates
            .iter()
            .map(|h| (h.clone(), CpuRelation::new(store[h].schema().clone())))
            .collect();

        // Seed O_delta with direct EDB deletions on hybrid head predicates.
        for h in &stratum.head_predicates {
            if let Some(edb_d) = changed_deltas.get(h) {
                for t in &edb_d.removed {
                    if r_old_heads[h].contains_tuple(t)
                        && over_deleted
                            .get_mut(h)
                            .expect("h")
                            .insert_unchecked(t.clone())
                    {
                        o_delta.get_mut(h).expect("h").insert_unchecked(t.clone());
                    }
                }
            }
        }

        // Phase 1a: propagate deleted tuples from lower-stratum dependencies against R_old.
        for rule in &rules {
            let scans = collect_scan_positions(&rule.body, &pass.id_to_name);
            for (ordinal, rel_name) in scans {
                if head_set.contains(rel_name.as_str()) {
                    continue;
                }
                let Some(dep_delta) = changed_deltas.get(&rel_name) else {
                    continue;
                };
                if dep_delta.removed.is_empty() {
                    continue;
                }
                let mut del_rel = CpuRelation::new(store[&rel_name].schema().clone());
                for t in &dep_delta.removed {
                    del_rel.insert_unchecked(t.clone());
                }
                let produced = eval_rir(
                    &rule.body,
                    store,
                    &pass.id_to_name,
                    Some(ScanOverride {
                        target_ordinal: ordinal,
                        replacement: &del_rel,
                    }),
                    quota,
                )?;
                let target_schema = r_old_heads[&rule.head].schema().clone();
                let o_all = over_deleted.get_mut(&rule.head).expect("head");
                let o_cur = o_delta.get_mut(&rule.head).expect("head");
                for t in produced.iter() {
                    let coerced = coerce_tuple_to_schema(t, &target_schema)?;
                    if r_old_heads[&rule.head].contains_tuple(&coerced)
                        && o_all.insert_unchecked(coerced.clone())
                    {
                        o_cur.insert_unchecked(coerced);
                    }
                }
            }
        }

        // Phase 1b: if recursive, propagate O_delta through recursive rules against R_old to fixpoint.
        if pass.is_recursive {
            let max_iters = quota.max_iterations();
            for iter in 0..max_iters {
                if o_delta.values().all(CpuRelation::is_empty) {
                    break;
                }
                quota.check_timeout(&format!("DRed over-delete iteration {}", iter + 1))?;
                let mut next_o: HashMap<String, CpuRelation> = stratum
                    .head_predicates
                    .iter()
                    .map(|h| (h.clone(), CpuRelation::new(r_old_heads[h].schema().clone())))
                    .collect();

                for rule in &rules {
                    let scans = collect_scan_positions(&rule.body, &pass.id_to_name);
                    for (ordinal, rel_name) in scans {
                        if !head_set.contains(rel_name.as_str()) {
                            continue;
                        }
                        let Some(cur_od) = o_delta.get(&rel_name) else {
                            continue;
                        };
                        if cur_od.is_empty() {
                            continue;
                        }
                        let produced = eval_rir(
                            &rule.body,
                            store,
                            &pass.id_to_name,
                            Some(ScanOverride {
                                target_ordinal: ordinal,
                                replacement: cur_od,
                            }),
                            quota,
                        )?;
                        let target_schema = r_old_heads[&rule.head].schema().clone();
                        let o_all = over_deleted.get_mut(&rule.head).expect("head");
                        let o_nxt = next_o.get_mut(&rule.head).expect("head");
                        for t in produced.iter() {
                            let coerced = coerce_tuple_to_schema(t, &target_schema)?;
                            if r_old_heads[&rule.head].contains_tuple(&coerced)
                                && o_all.insert_unchecked(coerced.clone())
                            {
                                o_nxt.insert_unchecked(coerced);
                            }
                        }
                    }
                }
                o_delta = next_o;
            }
        }

        Ok(over_deleted)
    })();

    // Always restore post-update dependency relations into `store` and put old views back!
    for (dep, new_rel) in swapped_deps {
        let old_rel = store.insert(dep.clone(), new_rel).expect("dep in store");
        pre_update_rels.insert(dep, old_rel);
    }

    let over_deleted = phase1_result?;

    // Phase 2: Subtract O from R_old -> R_surviving in `store`, retaining live EDB facts.
    let mut rederive_deltas: HashMap<String, CpuRelation> = stratum
        .head_predicates
        .iter()
        .map(|h| (h.clone(), CpuRelation::new(store[h].schema().clone())))
        .collect();

    let mut any_over_deleted = false;
    for h in &stratum.head_predicates {
        let o_rel = &over_deleted[h];
        if !o_rel.is_empty() {
            any_over_deleted = true;
            let st = relation_mut(store, h);
            for t in o_rel.iter() {
                st.remove_tuple(t);
            }
        }
        // Re-assert surviving base EDB facts for hybrid predicates.
        if let Some(edb_rel) = edb_store.get(h) {
            if edb_rel.iter().any(|t| !store[h].contains_tuple(t)) {
                let st = relation_mut(store, h);
                let rd = rederive_deltas.get_mut(h).expect("delta");
                for t in edb_rel.iter() {
                    if st.insert_unchecked(t.clone()) {
                        rd.insert_unchecked(t.clone());
                    }
                }
            }
        }
    }

    // Phase 3: Key-restricted alternative-proof rederivation for over-deleted tuples
    // + 1-step propagation for any newly inserted dependency tuples.
    if any_over_deleted {
        let mut step1_additions: HashMap<String, Vec<Tuple>> = HashMap::new();
        for rule in &rules {
            quota.check_timeout(&format!("DRed rederive '{}'", rule.head))?;
            let o_head = &over_deleted[&rule.head];
            let produced = match build_phase3_key_restriction(rule, o_head, &pass.id_to_name, store)
            {
                Phase3Restriction::Empty => continue,
                Phase3Restriction::Restricted {
                    target_ordinal,
                    replacement,
                } => eval_rir(
                    &rule.body,
                    store,
                    &pass.id_to_name,
                    Some(ScanOverride {
                        target_ordinal,
                        replacement: &replacement,
                    }),
                    quota,
                )?,
                Phase3Restriction::Full => {
                    eval_rir(&rule.body, store, &pass.id_to_name, None, quota)?
                }
            };
            let target_schema = store[&rule.head].schema().clone();
            let out = step1_additions.entry(rule.head.clone()).or_default();
            for t in produced.iter() {
                let coerced = coerce_tuple_to_schema(t, &target_schema)?;
                if !store[&rule.head].contains_tuple(&coerced) {
                    out.push(coerced);
                }
            }
        }
        for (head, rows) in step1_additions {
            if rows.is_empty() {
                continue;
            }
            let st = relation_mut(store, &head);
            let rd = rederive_deltas.get_mut(&head).expect("delta");
            for t in rows {
                if st.insert_unchecked(t.clone()) {
                    rd.insert_unchecked(t);
                }
            }
            quota.check_relation_tuples(st.len(), &head)?;
        }
    }

    // Propagate any newly inserted lower-stratum dependency tuples (needed both when
    // `!any_over_deleted` and on mixed delete+insert deltas under key-restricted Phase 3).
    if has_lower_inserts {
        evaluate_lower_insert_deltas(
            &rules,
            &head_set,
            pass,
            store,
            changed_deltas,
            &mut rederive_deltas,
            quota,
        )?;
    }

    // Propagate rederived + newly inserted tuples to fixpoint if recursive.
    if pass.is_recursive {
        propagate_seminaive_deltas(&rules, &head_set, pass, store, rederive_deltas, quota)?;
    }

    record_net_deltas(
        &stratum.head_predicates,
        &r_old_heads,
        store,
        pre_update_rels,
        changed_deltas,
    );
    Ok(())
}

fn propagate_seminaive_deltas(
    rules: &[&CompiledRule],
    head_set: &HashSet<&str>,
    pass: &CompiledOrdinaryPass,
    store: &mut RelationStore,
    mut deltas: HashMap<String, CpuRelation>,
    quota: &QuotaTracker<'_>,
) -> Result<()> {
    let max_iters = quota.max_iterations();
    for iter in 0..max_iters {
        if deltas.values().all(CpuRelation::is_empty) {
            return Ok(());
        }
        quota.check_timeout(&format!("DRed semi-naive iteration {}", iter + 1))?;
        let mut next_additions: HashMap<String, Vec<Tuple>> = HashMap::new();
        for rule in rules {
            let scans = collect_scan_positions(&rule.body, &pass.id_to_name);
            for (ordinal, rel_name) in scans {
                if !head_set.contains(rel_name.as_str()) {
                    continue;
                }
                let Some(d_rel) = deltas.get(&rel_name) else {
                    continue;
                };
                if d_rel.is_empty() {
                    continue;
                }
                let produced = eval_rir(
                    &rule.body,
                    store,
                    &pass.id_to_name,
                    Some(ScanOverride {
                        target_ordinal: ordinal,
                        replacement: d_rel,
                    }),
                    quota,
                )?;
                let target_schema = store[&rule.head].schema().clone();
                let out = next_additions.entry(rule.head.clone()).or_default();
                for t in produced.iter() {
                    let coerced = coerce_tuple_to_schema(t, &target_schema)?;
                    if !store[&rule.head].contains_tuple(&coerced) {
                        out.push(coerced);
                    }
                }
            }
        }
        let mut next_deltas: HashMap<String, CpuRelation> = head_set
            .iter()
            .map(|&h| (h.to_string(), CpuRelation::new(store[h].schema().clone())))
            .collect();
        for (head, rows) in next_additions {
            if rows.is_empty() {
                continue;
            }
            let st = relation_mut(store, &head);
            let dt = next_deltas.get_mut(&head).expect("delta");
            for t in rows {
                if st.insert_unchecked(t.clone()) {
                    dt.insert_unchecked(t);
                }
            }
            quota.check_relation_tuples(st.len(), &head)?;
            quota.check_memory_bytes(st.estimated_bytes(), &head)?;
        }
        deltas = next_deltas;
    }
    if deltas.values().all(CpuRelation::is_empty) {
        Ok(())
    } else {
        Err(XlogError::Execution(format!(
            "CPU DRed semi-naive fixpoint exceeded iteration limit ({max_iters})"
        )))
    }
}

fn update_non_monotone_ordinary_stratum(
    stratum: &CompiledStratum,
    pass: &CompiledOrdinaryPass,
    edb_store: &RelationStore,
    store: &mut RelationStore,
    pre_update_rels: &mut RelationStore,
    changed_deltas: &mut HashMap<String, RelationDelta>,
    quota: &QuotaTracker<'_>,
) -> Result<()> {
    let r_old_heads: RelationStore = stratum
        .head_predicates
        .iter()
        .map(|h| (h.clone(), Arc::clone(&store[h])))
        .collect();
    evaluate_ordinary_pass_full(pass, edb_store, store, quota)?;
    record_net_deltas(
        &stratum.head_predicates,
        &r_old_heads,
        store,
        pre_update_rels,
        changed_deltas,
    );
    Ok(())
}

fn update_wfs_stratum(
    wfs: &CompiledWfsPass,
    edb_store: &RelationStore,
    store: &mut RelationStore,
    pre_update_rels: &mut RelationStore,
    changed_deltas: &mut HashMap<String, RelationDelta>,
    quota: &QuotaTracker<'_>,
) -> Result<usize> {
    let mut old_rels: RelationStore = HashMap::new();
    let mut tracked_names: Vec<String> = Vec::with_capacity(wfs.head_predicates.len() * 3);
    for p in &wfs.head_predicates {
        let ln = lower_rel_name(p);
        let un = upper_rel_name(p);
        old_rels.insert(p.clone(), Arc::clone(&store[p]));
        old_rels.insert(ln.clone(), Arc::clone(&store[&ln]));
        old_rels.insert(un.clone(), Arc::clone(&store[&un]));
        tracked_names.push(p.clone());
        tracked_names.push(ln);
        tracked_names.push(un);
    }

    let iters = evaluate_wfs_pass_full(wfs, edb_store, store, quota)?;

    record_net_deltas(
        &tracked_names,
        &old_rels,
        store,
        pre_update_rels,
        changed_deltas,
    );
    Ok(iters)
}

fn record_net_deltas(
    predicates: &[String],
    r_old: &RelationStore,
    store: &RelationStore,
    pre_update_rels: &mut RelationStore,
    changed_deltas: &mut HashMap<String, RelationDelta>,
) {
    for pred in predicates {
        let old = &r_old[pred];
        let new = &store[pred];
        let mut net = RelationDelta::default();
        for t in new.iter() {
            if !old.contains_tuple(t) {
                net.added.push(t.clone());
            }
        }
        for t in old.iter() {
            if !new.contains_tuple(t) {
                net.removed.push(t.clone());
            }
        }
        if !net.is_empty() {
            pre_update_rels.insert(pred.clone(), Arc::clone(old));
            changed_deltas.insert(pred.clone(), net);
        } else {
            changed_deltas.remove(pred);
        }
    }
}

// =============================================================================
// Indexed RIR Evaluator
// =============================================================================

#[derive(Clone, Copy)]
struct ScanOverride<'a> {
    target_ordinal: usize,
    replacement: &'a CpuRelation,
}

fn collect_scan_positions(
    node: &RirNode,
    id_to_name: &HashMap<RelId, String>,
) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut ordinal = 0usize;
    collect_scan_positions_inner(node, id_to_name, &mut ordinal, &mut out);
    out
}

fn collect_scan_positions_inner(
    node: &RirNode,
    id_to_name: &HashMap<RelId, String>,
    ordinal: &mut usize,
    out: &mut Vec<(usize, String)>,
) {
    match node {
        RirNode::Scan { rel } => {
            if let Some(name) = id_to_name.get(rel) {
                out.push((*ordinal, name.clone()));
            }
            *ordinal += 1;
        }
        RirNode::Unit => {}
        RirNode::Filter { input, .. }
        | RirNode::Project { input, .. }
        | RirNode::GroupBy { input, .. }
        | RirNode::Distinct { input, .. } => {
            collect_scan_positions_inner(input, id_to_name, ordinal, out);
        }
        RirNode::Join { left, right, .. } | RirNode::Diff { left, right } => {
            collect_scan_positions_inner(left, id_to_name, ordinal, out);
            collect_scan_positions_inner(right, id_to_name, ordinal, out);
        }
        RirNode::Union { inputs } => {
            for input in inputs {
                collect_scan_positions_inner(input, id_to_name, ordinal, out);
            }
        }
        RirNode::Fixpoint {
            base, recursive, ..
        } => {
            collect_scan_positions_inner(base, id_to_name, ordinal, out);
            collect_scan_positions_inner(recursive, id_to_name, ordinal, out);
        }
        RirNode::ChainJoin { fallback, .. } | RirNode::MultiWayJoin { fallback, .. } => {
            collect_scan_positions_inner(fallback, id_to_name, ordinal, out);
        }
        RirNode::TensorMaskedJoin { .. } => {}
    }
}

fn eval_rir(
    node: &RirNode,
    store: &mut RelationStore,
    id_to_name: &HashMap<RelId, String>,
    scan_override: Option<ScanOverride<'_>>,
    quota: &QuotaTracker<'_>,
) -> Result<CpuRelation> {
    let mut ordinal = 0usize;
    eval_rir_inner(node, store, id_to_name, scan_override, &mut ordinal, quota)
}

fn eval_rir_inner(
    node: &RirNode,
    store: &mut RelationStore,
    id_to_name: &HashMap<RelId, String>,
    scan_override: Option<ScanOverride<'_>>,
    ordinal: &mut usize,
    quota: &QuotaTracker<'_>,
) -> Result<CpuRelation> {
    quota.check_timeout("RIR operator evaluation")?;
    match node {
        RirNode::Unit => Ok(CpuRelation::unit()),
        RirNode::Scan { rel } => {
            let cur_ord = *ordinal;
            *ordinal += 1;
            if let Some(ov) = scan_override {
                if ov.target_ordinal == cur_ord {
                    return Ok(ov.replacement.clone());
                }
            }
            let name = id_to_name.get(rel).ok_or_else(|| {
                XlogError::Execution(format!("RirNode::Scan references unregistered {rel:?}"))
            })?;
            store.get(name).map(|r| (**r).clone()).ok_or_else(|| {
                XlogError::Execution(format!("Relation '{name}' missing from CPU store"))
            })
        }
        RirNode::Filter { input, predicate } => {
            let src = eval_rir_inner(input, store, id_to_name, scan_override, ordinal, quota)?;
            let mut out = CpuRelation::new(src.schema().clone());
            for row in src.iter() {
                if eval_predicate(predicate, row)? {
                    out.insert_unchecked(row.clone());
                }
            }
            Ok(out)
        }
        RirNode::Project { input, columns } => {
            let src = eval_rir_inner(input, store, id_to_name, scan_override, ordinal, quota)?;
            let out_cols = columns
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let ty = match p {
                        ProjectExpr::Column(c) => src
                            .schema()
                            .column_type(*c)
                            .unwrap_or(ScalarType::Symbol),
                        ProjectExpr::Computed(_, ty) => *ty,
                    };
                    (format!("col_{i}"), ty)
                })
                .collect();
            let mut out = CpuRelation::new(Schema::new(out_cols));
            for row in src.iter() {
                let mut proj_row = Vec::with_capacity(columns.len());
                for col in columns {
                    proj_row.push(eval_project(col, row)?);
                }
                out.insert_unchecked(Tuple::new(proj_row));
                quota.check_relation_tuples(out.len(), "Project")?;
            }
            Ok(out)
        }
        RirNode::Join {
            left,
            right,
            left_keys,
            right_keys,
            join_type,
        } => eval_join(
            left,
            right,
            left_keys,
            right_keys,
            *join_type,
            store,
            id_to_name,
            scan_override,
            ordinal,
            quota,
        ),
        RirNode::ChainJoin { fallback, .. } | RirNode::MultiWayJoin { fallback, .. } => {
            eval_rir_inner(fallback, store, id_to_name, scan_override, ordinal, quota)
        }
        RirNode::GroupBy {
            input,
            key_cols,
            aggs,
        } => {
            let src = eval_rir_inner(input, store, id_to_name, scan_override, ordinal, quota)?;
            let mut groups: HashMap<JoinKey, Vec<Tuple>> = HashMap::new();
            for row in src.iter() {
                let key = extract_join_key(row, key_cols);
                groups.entry(key).or_default().push(row.clone());
            }
            let mut out_cols = Vec::with_capacity(key_cols.len() + aggs.len());
            for (i, &kc) in key_cols.iter().enumerate() {
                let ty = src.schema().column_type(kc).unwrap_or(ScalarType::Symbol);
                out_cols.push((format!("key_{i}"), ty));
            }
            for (i, &(vc, op)) in aggs.iter().enumerate() {
                let ty = match op {
                    xlog_core::AggOp::Count => ScalarType::U64,
                    xlog_core::AggOp::LogSumExp => ScalarType::F64,
                    _ => src.schema().column_type(vc).unwrap_or(ScalarType::I64),
                };
                out_cols.push((format!("agg_{i}"), ty));
            }
            let mut out = CpuRelation::new(Schema::new(out_cols));
            for (key, rows) in groups {
                let mut tuple = Vec::with_capacity(key.len() + aggs.len());
                tuple.extend_from_slice(&key);
                for &(vc, op) in aggs {
                    let vals: Vec<ScalarValue> = rows.iter().map(|r| r[vc]).collect();
                    tuple.push(eval_aggregate(op, &vals, None)?);
                }
                out.insert_unchecked(Tuple::new(tuple));
                quota.check_relation_tuples(out.len(), "GroupBy")?;
            }
            Ok(out)
        }
        RirNode::Union { inputs } => {
            if inputs.is_empty() {
                return Ok(CpuRelation::empty_unit());
            }
            let mut acc =
                eval_rir_inner(&inputs[0], store, id_to_name, scan_override, ordinal, quota)?;
            for inp in &inputs[1..] {
                let part = eval_rir_inner(inp, store, id_to_name, scan_override, ordinal, quota)?;
                for row in part.iter() {
                    acc.insert_unchecked(coerce_tuple_to_schema(row, acc.schema())?);
                    quota.check_relation_tuples(acc.len(), "Union")?;
                }
            }
            Ok(acc)
        }
        RirNode::Distinct { input, key_cols } => {
            let src = eval_rir_inner(input, store, id_to_name, scan_override, ordinal, quota)?;
            if key_cols.is_empty() || key_cols.len() == src.schema().arity() {
                return Ok(src);
            }
            let mut seen: HashSet<JoinKey> = HashSet::with_capacity(src.len());
            let mut out = CpuRelation::new(src.schema().clone());
            for row in src.iter() {
                if seen.insert(extract_join_key(row, key_cols)) {
                    out.insert_unchecked(row.clone());
                }
            }
            Ok(out)
        }
        RirNode::Diff { left, right } => {
            let l = eval_rir_inner(left, store, id_to_name, scan_override, ordinal, quota)?;
            let r = eval_rir_inner(right, store, id_to_name, scan_override, ordinal, quota)?;
            let mut out = CpuRelation::new(l.schema().clone());
            for row in l.iter() {
                if !r.contains_tuple(row) {
                    out.insert_unchecked(row.clone());
                }
            }
            Ok(out)
        }
        RirNode::Fixpoint {
            base,
            recursive,
            delta_rel,
            full_rel,
            ..
        } => {
            let mut full = eval_rir_inner(base, store, id_to_name, scan_override, ordinal, quota)?;
            let mut delta = full.clone();
            let delta_name = id_to_name
                .get(delta_rel)
                .cloned()
                .unwrap_or_else(|| format!("__fixpoint_delta_{}", delta_rel.0));
            let full_name = id_to_name
                .get(full_rel)
                .cloned()
                .unwrap_or_else(|| format!("__fixpoint_full_{}", full_rel.0));
            let max_iters = quota.max_iterations();
            for iter in 0..max_iters {
                if delta.is_empty() {
                    return Ok(full);
                }
                quota.check_timeout(&format!("RIR Fixpoint iteration {}", iter + 1))?;
                store.insert(delta_name.clone(), Arc::new(delta.clone()));
                store.insert(full_name.clone(), Arc::new(full.clone()));
                let mut rec_ord = 0usize;
                let step =
                    eval_rir_inner(recursive, store, id_to_name, None, &mut rec_ord, quota)?;
                let mut next_delta = CpuRelation::new(full.schema().clone());
                for row in step.iter() {
                    let coerced = coerce_tuple_to_schema(row, full.schema())?;
                    if full.insert_unchecked(coerced.clone()) {
                        next_delta.insert_unchecked(coerced);
                    }
                }
                quota.check_relation_tuples(full.len(), "Fixpoint")?;
                delta = next_delta;
            }
            if delta.is_empty() {
                Ok(full)
            } else {
                Err(XlogError::Execution(format!(
                    "CPU RIR Fixpoint exceeded iteration limit ({max_iters})"
                )))
            }
        }
        RirNode::TensorMaskedJoin { .. } => Err(XlogError::Execution(
            "RirNode::TensorMaskedJoin requires GPU tensor execution and is not supported in xlog-cpu"
                .to_string(),
        )),
    }
}

/// Evaluate a relational join, exploiting cached per-key hash indexes on direct
/// `Scan` inputs (on BOTH left and right sides) so DRed delta probes (`|delta| << |base|`)
/// execute in `O(|delta|)` with zero cloning of base relations even across `fork_cow` handles.
#[expect(
    clippy::too_many_arguments,
    reason = "join dispatch threads left/right RIR trees, join keys, store, scan override, ordinal cursor, and quota tracker"
)]
fn eval_join(
    left: &RirNode,
    right: &RirNode,
    left_keys: &[usize],
    right_keys: &[usize],
    join_type: JoinType,
    store: &mut RelationStore,
    id_to_name: &HashMap<RelId, String>,
    scan_override: Option<ScanOverride<'_>>,
    ordinal: &mut usize,
    quota: &QuotaTracker<'_>,
) -> Result<CpuRelation> {
    let left_direct_name = match left {
        RirNode::Scan { rel } => {
            let left_ord = *ordinal;
            let overridden = scan_override.is_some_and(|ov| ov.target_ordinal == left_ord);
            if !overridden {
                id_to_name.get(rel).cloned()
            } else {
                None
            }
        }
        _ => None,
    };

    // Zero-clone fast path when `left` is a direct un-overridden `Scan`!
    if let Some(left_name) = left_direct_name {
        *ordinal += 1;

        let right_direct_name = match right {
            RirNode::Scan { rel } => {
                let right_ord = *ordinal;
                let overridden = scan_override.is_some_and(|ov| ov.target_ordinal == right_ord);
                if !overridden {
                    id_to_name.get(rel).cloned()
                } else {
                    None
                }
            }
            _ => None,
        };

        // Case 1: BOTH `left` and `right` are direct un-overridden `Scan`s -> ZERO clones!
        if let Some(right_name) = right_direct_name {
            *ordinal += 1;
            let l_ref = store.get(&left_name).ok_or_else(|| {
                XlogError::Execution(format!("Relation '{left_name}' missing from CPU store"))
            })?;
            let r_ref = store.get(&right_name).ok_or_else(|| {
                XlogError::Execution(format!("Relation '{right_name}' missing from CPU store"))
            })?;
            if l_ref.is_empty() {
                return Ok(CpuRelation::new(join_output_schema(
                    l_ref.schema(),
                    r_ref.schema(),
                    join_type,
                )));
            }
            if join_type == JoinType::Inner && r_ref.len() < l_ref.len() && !left_keys.is_empty() {
                return execute_inner_join_indexed_left(l_ref, r_ref, left_keys, right_keys, quota);
            }
            return execute_join_indexed_right(
                l_ref, r_ref, left_keys, right_keys, join_type, quota,
            );
        }

        // Case 2: `left` is a direct un-overridden `Scan` and `right` is a computed/overridden
        // sub-tree (e.g., DRed delta on the right side!). Evaluate `right` first without cloning `left`!
        let r = eval_rir_inner(right, store, id_to_name, scan_override, ordinal, quota)?;
        let l_ref = store.get(&left_name).ok_or_else(|| {
            XlogError::Execution(format!("Relation '{left_name}' missing from CPU store"))
        })?;
        if l_ref.is_empty() || (join_type == JoinType::Inner && r.is_empty()) {
            return Ok(CpuRelation::new(join_output_schema(
                l_ref.schema(),
                r.schema(),
                join_type,
            )));
        }
        if join_type == JoinType::Inner && !left_keys.is_empty() {
            return execute_inner_join_indexed_left(l_ref, &r, left_keys, right_keys, quota);
        }
        return execute_join_indexed_right(l_ref, &r, left_keys, right_keys, join_type, quota);
    }

    // Standard path: `left` is computed or overridden (e.g., DRed delta on left side).
    let l = eval_rir_inner(left, store, id_to_name, scan_override, ordinal, quota)?;

    let right_is_direct_unoverridden_scan = match right {
        RirNode::Scan { rel } => {
            let right_ord = *ordinal;
            let overridden = scan_override.is_some_and(|ov| ov.target_ordinal == right_ord);
            if !overridden {
                id_to_name.get(rel).cloned()
            } else {
                None
            }
        }
        _ => None,
    };

    if let Some(right_name) = right_is_direct_unoverridden_scan {
        *ordinal += 1;
        let r_ref = store.get(&right_name).ok_or_else(|| {
            XlogError::Execution(format!("Relation '{right_name}' missing from CPU store"))
        })?;
        if l.is_empty() {
            return Ok(CpuRelation::new(join_output_schema(
                l.schema(),
                r_ref.schema(),
                join_type,
            )));
        }
        return execute_join_indexed_right(&l, r_ref, left_keys, right_keys, join_type, quota);
    }

    let r = eval_rir_inner(right, store, id_to_name, scan_override, ordinal, quota)?;
    if l.is_empty() {
        return Ok(CpuRelation::new(join_output_schema(
            l.schema(),
            r.schema(),
            join_type,
        )));
    }
    if join_type == JoinType::Inner && r.len() < l.len() && !left_keys.is_empty() {
        return execute_inner_join_indexed_left(&l, &r, left_keys, right_keys, quota);
    }
    execute_join_indexed_right(&l, &r, left_keys, right_keys, join_type, quota)
}

fn join_output_schema(left: &Schema, right: &Schema, join_type: JoinType) -> Schema {
    match join_type {
        JoinType::Semi | JoinType::Anti => left.clone(),
        JoinType::Inner | JoinType::LeftOuter => {
            let mut cols = Vec::with_capacity(left.arity() + right.arity());
            for i in 0..left.arity() {
                cols.push((
                    format!("l_{i}"),
                    left.column_type(i).unwrap_or(ScalarType::Symbol),
                ));
            }
            for i in 0..right.arity() {
                cols.push((
                    format!("r_{i}"),
                    right.column_type(i).unwrap_or(ScalarType::Symbol),
                ));
            }
            Schema::new(cols)
        }
    }
}

fn execute_join_indexed_right(
    left: &CpuRelation,
    right: &CpuRelation,
    left_keys: &[usize],
    right_keys: &[usize],
    join_type: JoinType,
    quota: &QuotaTracker<'_>,
) -> Result<CpuRelation> {
    let right_schema = right.schema().clone();
    let out_schema = join_output_schema(left.schema(), &right_schema, join_type);
    let mut out = CpuRelation::new(out_schema);

    // 0-key join (cross product / existential guard / negation guard).
    if left_keys.is_empty() && right_keys.is_empty() {
        match join_type {
            JoinType::Semi => {
                if !right.is_empty() {
                    for l_row in left.iter() {
                        out.insert_unchecked(l_row.clone());
                    }
                }
            }
            JoinType::Anti => {
                if right.is_empty() {
                    for l_row in left.iter() {
                        out.insert_unchecked(l_row.clone());
                    }
                }
            }
            JoinType::Inner => {
                for l_row in left.iter() {
                    for r_row in right.iter() {
                        let mut combined = Vec::with_capacity(l_row.len() + r_row.len());
                        combined.extend_from_slice(l_row);
                        combined.extend_from_slice(r_row);
                        out.insert_unchecked(Tuple::new(combined));
                        quota.check_relation_tuples(out.len(), "InnerJoin")?;
                    }
                }
            }
            JoinType::LeftOuter => {
                if right.is_empty() {
                    let zeros: Vec<ScalarValue> = (0..right_schema.arity())
                        .map(|i| {
                            ScalarValue::zero_for_type(
                                right_schema.column_type(i).unwrap_or(ScalarType::Symbol),
                            )
                        })
                        .collect();
                    for l_row in left.iter() {
                        let mut combined = Vec::with_capacity(l_row.len() + zeros.len());
                        combined.extend_from_slice(l_row);
                        combined.extend_from_slice(&zeros);
                        out.insert_unchecked(Tuple::new(combined));
                        quota.check_relation_tuples(out.len(), "LeftOuterJoin")?;
                    }
                } else {
                    for l_row in left.iter() {
                        for r_row in right.iter() {
                            let mut combined = Vec::with_capacity(l_row.len() + r_row.len());
                            combined.extend_from_slice(l_row);
                            combined.extend_from_slice(r_row);
                            out.insert_unchecked(Tuple::new(combined));
                            quota.check_relation_tuples(out.len(), "LeftOuterJoin")?;
                        }
                    }
                }
            }
        }
        return Ok(out);
    }

    // Fast path for full-row Semi/Anti join directly against `right.rows_set()` (no index needed!).
    let right_full_row_keys = right_keys.len() == right_schema.arity()
        && right_keys.iter().enumerate().all(|(i, &k)| i == k);
    if right_full_row_keys && matches!(join_type, JoinType::Semi | JoinType::Anti) {
        let right_set = right.rows_set();
        for l_row in left.iter() {
            let key = Tuple::new(left_keys.iter().map(|&k| l_row[k]).collect());
            let found = right_set.contains(&key);
            if (join_type == JoinType::Semi && found) || (join_type == JoinType::Anti && !found) {
                out.insert_unchecked(l_row.clone());
            }
        }
        return Ok(out);
    }

    let r_index = right.get_or_build_index(right_keys);

    match join_type {
        JoinType::Semi => {
            for l_row in left.iter() {
                let key = extract_join_key(l_row, left_keys);
                if r_index.contains_key(&key) {
                    out.insert_unchecked(l_row.clone());
                }
            }
        }
        JoinType::Anti => {
            for l_row in left.iter() {
                let key = extract_join_key(l_row, left_keys);
                if !r_index.contains_key(&key) {
                    out.insert_unchecked(l_row.clone());
                }
            }
        }
        JoinType::Inner => {
            for l_row in left.iter() {
                let key = extract_join_key(l_row, left_keys);
                if let Some(matches) = r_index.get(&key) {
                    for r_row in matches {
                        let mut combined = Vec::with_capacity(l_row.len() + r_row.len());
                        combined.extend_from_slice(l_row);
                        combined.extend_from_slice(r_row);
                        out.insert_unchecked(Tuple::new(combined));
                        quota.check_relation_tuples(out.len(), "InnerJoin")?;
                    }
                }
            }
        }
        JoinType::LeftOuter => {
            let zeros: Vec<ScalarValue> = (0..right_schema.arity())
                .map(|i| {
                    ScalarValue::zero_for_type(
                        right_schema.column_type(i).unwrap_or(ScalarType::Symbol),
                    )
                })
                .collect();
            for l_row in left.iter() {
                let key = extract_join_key(l_row, left_keys);
                if let Some(matches) = r_index.get(&key) {
                    for r_row in matches {
                        let mut combined = Vec::with_capacity(l_row.len() + r_row.len());
                        combined.extend_from_slice(l_row);
                        combined.extend_from_slice(r_row);
                        out.insert_unchecked(Tuple::new(combined));
                        quota.check_relation_tuples(out.len(), "LeftOuterJoin")?;
                    }
                } else {
                    let mut combined = Vec::with_capacity(l_row.len() + zeros.len());
                    combined.extend_from_slice(l_row);
                    combined.extend_from_slice(&zeros);
                    out.insert_unchecked(Tuple::new(combined));
                    quota.check_relation_tuples(out.len(), "LeftOuterJoin")?;
                }
            }
        }
    }

    Ok(out)
}

fn execute_inner_join_indexed_left(
    left: &CpuRelation,
    right: &CpuRelation,
    left_keys: &[usize],
    right_keys: &[usize],
    quota: &QuotaTracker<'_>,
) -> Result<CpuRelation> {
    let out_schema = join_output_schema(left.schema(), right.schema(), JoinType::Inner);
    let mut out = CpuRelation::new(out_schema);
    if left_keys.is_empty() && right_keys.is_empty() {
        for l_row in left.iter() {
            for r_row in right.iter() {
                let mut combined = Vec::with_capacity(l_row.len() + r_row.len());
                combined.extend_from_slice(l_row);
                combined.extend_from_slice(r_row);
                out.insert_unchecked(Tuple::new(combined));
                quota.check_relation_tuples(out.len(), "InnerJoin")?;
            }
        }
        return Ok(out);
    }
    let l_index = left.get_or_build_index(left_keys);
    for r_row in right.iter() {
        let key = extract_join_key(r_row, right_keys);
        if let Some(matches) = l_index.get(&key) {
            for l_row in matches {
                let mut combined = Vec::with_capacity(l_row.len() + r_row.len());
                combined.extend_from_slice(l_row);
                combined.extend_from_slice(r_row);
                out.insert_unchecked(Tuple::new(combined));
                quota.check_relation_tuples(out.len(), "InnerJoin")?;
            }
        }
    }
    Ok(out)
}

fn coerce_tuple_to_schema(tuple: &Tuple, schema: &Schema) -> Result<Tuple> {
    if tuple.len() != schema.arity() {
        return Err(XlogError::Type(format!(
            "Derived tuple arity mismatch: expected {}, got {}",
            schema.arity(),
            tuple.len()
        )));
    }
    let mut needs_coerce = false;
    for (i, val) in tuple.iter().enumerate() {
        if let Some(expected) = schema.column_type(i) {
            if val.scalar_type() != expected {
                needs_coerce = true;
                break;
            }
        }
    }
    if !needs_coerce {
        return Ok(tuple.clone());
    }
    let mut out = Vec::with_capacity(tuple.len());
    for (i, val) in tuple.iter().enumerate() {
        let expected = schema.column_type(i).unwrap_or(val.scalar_type());
        out.push(val.coerce_to(expected)?);
    }
    Ok(Tuple::new(out))
}

#[cfg(test)]
mod constraint_witness_error_tests {
    use super::*;
    use xlog_core::ConstraintWitnessValue;

    #[test]
    fn delta_rollback_preserves_structured_witness_sample_in_error() {
        let src = r#"
            pred prop_a(u32, u32, u32).
            :- prop_a(S, X, 1), prop_a(S, X, 2).
        "#;
        let program = CpuProgram::compile(src).expect("compile");
        let mut session = CpuSession::new(program).expect("session");
        session.evaluate().expect("initial eval");

        let ok_delta = EdbDelta::new().insert(
            "prop_a",
            Tuple::new(vec![
                ScalarValue::U32(3),
                ScalarValue::U32(42),
                ScalarValue::U32(1),
            ]),
        );
        session.apply_delta(&ok_delta).expect("valid delta");

        let bad_delta = EdbDelta::new().insert(
            "prop_a",
            Tuple::new(vec![
                ScalarValue::U32(3),
                ScalarValue::U32(42),
                ScalarValue::U32(2),
            ]),
        );
        let err = session
            .apply_delta(&bad_delta)
            .expect_err("conflicting slot must roll back");
        let details = err
            .constraint_violation_details()
            .expect("constraint violation must carry structured witness details");
        assert_eq!(details.witness_columns, vec!["S", "X"]);
        assert_eq!(
            details.sample_rows,
            vec![vec![
                ConstraintWitnessValue::U32(3),
                ConstraintWitnessValue::U32(42),
            ]]
        );
        assert!(!details.truncated);
        assert_eq!(session.edb_relation("prop_a").unwrap().len(), 1);
    }
}
