//! On-demand targeted Why-Provenance DAG construction with zero hot-path overhead.
//!
//! Neither [`CpuSession::evaluate`] nor [`CpuSession::apply_delta`] records proof
//! trees during evaluation. When a caller invokes [`CpuSession::explain`], this
//! module back-chains on demand over the compiled derivation rules against the
//! current materialized `(L, U)` relations, returning a cycle-safe, depth-bounded
//! [`WhyProvenanceDag`].

use std::collections::{HashMap, HashSet};

use serde::Serialize;
use xlog_core::{Result, ScalarType, Schema, XlogError};
use xlog_ir::{CompareOp, ConstValue, Expr};
use xlog_logic::ast::{
    ArithExpr, Atom, BodyLiteral, CompOp, EpistemicLiteral, EpistemicOp, Program, Term,
};
use xlog_logic::lower::comparison_constant_value;
use xlog_logic::stratify::{build_dependency_graph, find_sccs_for_lowering};

use crate::compiler::{index_provenance_rules, CpuProgram, ProvenanceHead, ProvenanceRule};
use crate::executor::{CpuSession, TruthValue};
use crate::expr::{compare_values, eval_expr};
use crate::value::{extract_join_key, CpuRelation, JoinKey, ScalarValue, Tuple};

/// Default cap on distinct derivation instantiations expanded per atom in [`CpuSession::explain`].
pub const DEFAULT_MAX_DERIVATIONS_PER_ATOM: usize = 16;

/// Ground atom paired with its 3-valued truth status under WFS/FAEEL.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct ProvenanceAtom {
    /// Predicate name.
    pub predicate: String,
    /// Concrete typed tuple arguments.
    pub tuple: Tuple,
    /// Truth status (`True`, `Undefined`, or `False`) in the current materialized state.
    pub truth: TruthValue,
}

impl ProvenanceAtom {
    /// Render this ground atom in readable Datalog syntax (e.g. `blocks(a, b)`).
    pub fn format_atom(&self) -> String {
        if self.tuple.is_empty() {
            format!("{}()", self.predicate)
        } else {
            let args: Vec<String> = self.tuple.iter().map(ToString::to_string).collect();
            format!("{}({})", self.predicate, args.join(", "))
        }
    }
}

/// Kind of body premise supporting one derivation step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum PremiseKind {
    /// Positive atom `p(...)`.
    Positive,
    /// Negated atom `not p(...)`.
    Negated,
    /// Positive epistemic certainty `know p(...)`.
    Know,
    /// Negated epistemic certainty `not know p(...)`.
    NotKnow,
    /// Positive epistemic possibility `possible p(...)`.
    Possible,
    /// Negated epistemic possibility `not possible p(...)`.
    NotPossible,
    /// Satisfied scalar comparison (`X < Y`, `X != Y`, etc.).
    Comparison,
    /// Satisfied arithmetic assignment (`Z is expr`).
    Assignment,
}

/// One grounded body premise inside a [`DerivationStep`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PremiseRef {
    /// Premise polarity / modality kind.
    pub kind: PremiseKind,
    /// Human-readable grounded literal text.
    pub text: String,
    /// Ground atom referenced by this premise (`None` for comparisons / assignments).
    pub atom: Option<ProvenanceAtom>,
    /// Target [`ProvenanceNode::id`] in [`WhyProvenanceDag::nodes`] when this premise
    /// expands recursively as a supporting node (`Positive`, `Know`, `Possible`).
    pub node_id: Option<usize>,
}

/// One concrete rule instantiation justifying a [`ProvenanceNode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DerivationStep {
    /// Zero-based rule index in the normalized program.
    pub rule_index: usize,
    /// Source rule text.
    pub rule_text: String,
    /// Grounded body premises that fired this rule.
    pub premises: Vec<PremiseRef>,
}

/// One node in a [`WhyProvenanceDag`], corresponding to a unique ground atom.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProvenanceNode {
    /// Dense node identifier (`0..nodes.len()`).
    pub id: usize,
    /// Ground atom represented by this node.
    pub atom: ProvenanceAtom,
    /// `true` if the atom is directly present as an extensional (EDB) fact.
    pub is_edb: bool,
    /// `true` if further recursive expansion was stopped at `max_depth`.
    pub truncated_by_depth: bool,
    /// `true` if at least one derivation referenced an ancestor currently on the active stack.
    pub truncated_by_cycle: bool,
    /// `true` if additional rule derivations existed beyond `max_derivations_per_atom`.
    pub truncated_by_derivations: bool,
    /// `true` if at least one child premise could not be expanded due to `max_nodes`.
    pub truncated_by_node_limit: bool,
    /// Concrete rule derivations supporting this atom.
    pub derivations: Vec<DerivationStep>,
}

/// Targeted on-demand Why-Provenance DAG explaining one ground atom.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WhyProvenanceDag {
    /// Queried target ground atom and its truth value.
    pub target: ProvenanceAtom,
    /// Index of the target node inside `nodes`.
    pub root_id: usize,
    /// Deduplicated provenance nodes in deterministic discovery order.
    pub nodes: Vec<ProvenanceNode>,
    /// `true` if expansion stopped creating new nodes upon reaching `max_nodes`.
    pub truncated_by_node_limit: bool,
}

impl WhyProvenanceDag {
    /// Return the root [`ProvenanceNode`] corresponding to `target`.
    pub fn root(&self) -> &ProvenanceNode {
        &self.nodes[self.root_id]
    }

    /// Look up a node by its [`ProvenanceNode::id`].
    pub fn node(&self, id: usize) -> Option<&ProvenanceNode> {
        self.nodes.get(id)
    }

    /// Return `true` when the target atom holds (`True` or `Undefined`) and has at
    /// least one EDB support or rule derivation.
    pub fn is_explained(&self) -> bool {
        let root = self.root();
        root.atom.truth != TruthValue::False && (root.is_edb || !root.derivations.is_empty())
    }

    /// Return `true` if any node in the DAG was truncated by depth, derivation cap,
    /// cycle guard, or global node limit.
    pub fn is_truncated(&self) -> bool {
        self.truncated_by_node_limit
            || self.nodes.iter().any(|n| {
                n.truncated_by_depth
                    || n.truncated_by_cycle
                    || n.truncated_by_derivations
                    || n.truncated_by_node_limit
            })
    }
}

/// Compiled rule and schema index for backend-agnostic demand-driven Why-Provenance.
///
/// Built from a normalized [`Program`] plus its inferred schemas and 3-valued WFS
/// predicate set so any execution backend (CPU or GPU) can build [`WhyProvenanceDag`]
/// explanations over materialized `(L, U)` relations without duplicating the
/// backward-chaining engine.
#[derive(Debug, Clone)]
pub struct ProvenanceProgram {
    schemas: HashMap<String, Schema>,
    wfs_predicates: HashSet<String>,
    rules_by_head: HashMap<String, ProvenanceHead>,
}

impl ProvenanceProgram {
    /// Build a reusable provenance index from an already-normalized [`Program`],
    /// its canonical predicate schemas, and the set of 3-valued WFS predicates.
    pub fn from_normalized_program(
        program: &Program,
        schemas: HashMap<String, Schema>,
        wfs_predicates: HashSet<String>,
    ) -> Self {
        let components = if wfs_predicates.is_empty() {
            Vec::new()
        } else {
            find_sccs_for_lowering(&build_dependency_graph(program))
        };
        let rules = program
            .rules
            .iter()
            .filter(|rule| !rule.body.is_empty() && schemas.contains_key(&rule.head.predicate));
        let rules_by_head = index_provenance_rules(rules, &components);
        Self {
            schemas,
            wfs_predicates,
            rules_by_head,
        }
    }

    /// Look up the [`Schema`] of a predicate by name.
    pub fn schema(&self, predicate: &str) -> Option<&Schema> {
        self.schemas.get(predicate)
    }

    /// Return `true` if `predicate` has distinct lower (`L`) and upper (`U`) extensions.
    pub fn is_three_valued(&self, predicate: &str) -> bool {
        self.wfs_predicates.contains(predicate)
    }

    /// Return `true` if `predicate` has at least one derivation rule in this index.
    pub fn has_rules(&self, predicate: &str) -> bool {
        self.rules_by_head.contains_key(predicate)
    }

    fn as_index_ref(&self) -> ProvenanceIndexRef<'_> {
        ProvenanceIndexRef {
            schemas: &self.schemas,
            wfs_predicates: &self.wfs_predicates,
            rules_by_head: &self.rules_by_head,
        }
    }
}

/// Demand-driven read-only view over materialized relations for [`explain_with_source`].
///
/// Implementations may materialize or download relations lazily on first access so
/// predicates outside the queried target atom's backward-chaining cone are never touched.
pub trait ProvenanceRelationSource {
    /// Return `true` if `tuple` is directly present as an extensional (EDB) fact of `predicate`.
    fn edb_contains(&mut self, predicate: &str, tuple: &Tuple) -> Result<bool>;

    /// Return the materialized lower-bound (`True` / `know`) extension of `predicate`, if any.
    fn lower_relation(&mut self, predicate: &str) -> Result<Option<&CpuRelation>>;

    /// Return the materialized upper-bound (`Possible` / `U`) extension of `predicate`, if any.
    ///
    /// For 2-valued (non-WFS) predicates this defaults to [`Self::lower_relation`].
    fn upper_relation(&mut self, predicate: &str) -> Result<Option<&CpuRelation>> {
        self.lower_relation(predicate)
    }
}

/// Resource bounds controlling on-demand [`WhyProvenanceDag`] expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExplainLimits {
    /// Maximum recursive backward-chaining depth from the queried root atom.
    pub max_depth: usize,
    /// Maximum distinct rule derivations expanded per atom.
    pub max_derivations_per_atom: usize,
    /// Maximum total unique nodes materialized in the returned DAG.
    pub max_nodes: usize,
}

impl ExplainLimits {
    /// Construct limits with an explicit `max_depth`, [`DEFAULT_MAX_DERIVATIONS_PER_ATOM`],
    /// and unbounded total node count.
    pub const fn with_max_depth(max_depth: usize) -> Self {
        Self {
            max_depth,
            max_derivations_per_atom: DEFAULT_MAX_DERIVATIONS_PER_ATOM,
            max_nodes: usize::MAX,
        }
    }
}

/// Compute an on-demand targeted Why-Provenance DAG against any
/// [`ProvenanceRelationSource`] using [`DEFAULT_MAX_DERIVATIONS_PER_ATOM`] and
/// unbounded node count.
pub fn explain_with_source<S: ProvenanceRelationSource + ?Sized>(
    program: &ProvenanceProgram,
    source: &mut S,
    predicate: &str,
    tuple: &[ScalarValue],
    max_depth: usize,
) -> Result<WhyProvenanceDag> {
    explain_with_source_and_limits(
        program,
        source,
        predicate,
        tuple,
        ExplainLimits::with_max_depth(max_depth),
    )
}

/// Compute an on-demand targeted Why-Provenance DAG against any
/// [`ProvenanceRelationSource`] with explicit [`ExplainLimits`].
pub fn explain_with_source_and_limits<S: ProvenanceRelationSource + ?Sized>(
    program: &ProvenanceProgram,
    source: &mut S,
    predicate: &str,
    tuple: &[ScalarValue],
    limits: ExplainLimits,
) -> Result<WhyProvenanceDag> {
    explain_with_index_ref(program.as_index_ref(), source, predicate, tuple, limits)
}

#[derive(Clone, Copy)]
struct ProvenanceIndexRef<'a> {
    schemas: &'a HashMap<String, Schema>,
    wfs_predicates: &'a HashSet<String>,
    rules_by_head: &'a HashMap<String, ProvenanceHead>,
}

impl<'a> ProvenanceIndexRef<'a> {
    fn from_cpu_program(program: &'a CpuProgram) -> Self {
        Self {
            schemas: &program.schemas,
            wfs_predicates: &program.wfs_predicates,
            rules_by_head: &program.rules_by_head,
        }
    }

    fn schema(&self, predicate: &str) -> Option<&'a Schema> {
        self.schemas.get(predicate)
    }

    fn is_three_valued(&self, predicate: &str) -> bool {
        self.wfs_predicates.contains(predicate)
    }

    fn rules(&self, predicate: &str) -> Option<&'a [ProvenanceRule]> {
        self.rules_by_head
            .get(predicate)
            .map(|head| head.rules.as_slice())
    }

    fn same_component(&self, head: &str, body: &str) -> bool {
        let component = |name| self.rules_by_head.get(name).and_then(|h| h.component);
        component(head).is_some_and(|id| component(body) == Some(id))
    }
}

struct CpuSessionSource<'a>(&'a CpuSession);

impl ProvenanceRelationSource for CpuSessionSource<'_> {
    fn edb_contains(&mut self, predicate: &str, tuple: &Tuple) -> Result<bool> {
        Ok(self
            .0
            .edb_relation(predicate)
            .is_some_and(|rel| rel.contains_tuple(tuple)))
    }

    fn lower_relation(&mut self, predicate: &str) -> Result<Option<&CpuRelation>> {
        Ok(self.0.relation(predicate))
    }

    fn upper_relation(&mut self, predicate: &str) -> Result<Option<&CpuRelation>> {
        Ok(self.0.possible_relation(predicate))
    }
}

impl CpuSession {
    /// Compute an on-demand targeted Why-Provenance DAG explaining why
    /// `predicate(tuple)` holds in the current materialized state.
    ///
    /// Executes strictly on demand with zero overhead during [`Self::evaluate`] or
    /// [`Self::apply_delta`]. Uses [`DEFAULT_MAX_DERIVATIONS_PER_ATOM`] as the
    /// per-atom derivation fan-out cap.
    pub fn explain(
        &self,
        predicate: &str,
        tuple: &[ScalarValue],
        max_depth: usize,
    ) -> Result<WhyProvenanceDag> {
        self.explain_with_limits(
            predicate,
            tuple,
            max_depth,
            DEFAULT_MAX_DERIVATIONS_PER_ATOM,
        )
    }

    /// Compute an on-demand targeted Why-Provenance DAG with explicit depth and
    /// per-atom derivation caps (unbounded node count).
    pub fn explain_with_limits(
        &self,
        predicate: &str,
        tuple: &[ScalarValue],
        max_depth: usize,
        max_derivations_per_atom: usize,
    ) -> Result<WhyProvenanceDag> {
        self.explain_with_node_limit(
            predicate,
            tuple,
            max_depth,
            max_derivations_per_atom,
            usize::MAX,
        )
    }

    /// Compute an on-demand targeted Why-Provenance DAG with explicit depth,
    /// per-atom derivation fan-out, and total node budget caps.
    ///
    /// When `max_nodes` is reached, existing nodes are still reused by ID, while
    /// unexpanded child atoms receive `node_id = None` and both the parent node's
    /// and DAG's `truncated_by_node_limit` flags are set to `true`.
    pub fn explain_with_node_limit(
        &self,
        predicate: &str,
        tuple: &[ScalarValue],
        max_depth: usize,
        max_derivations_per_atom: usize,
        max_nodes: usize,
    ) -> Result<WhyProvenanceDag> {
        let mut source = CpuSessionSource(self);
        explain_with_index_ref(
            ProvenanceIndexRef::from_cpu_program(self.program()),
            &mut source,
            predicate,
            tuple,
            ExplainLimits {
                max_depth,
                max_derivations_per_atom,
                max_nodes,
            },
        )
    }
}

fn explain_with_index_ref<S: ProvenanceRelationSource + ?Sized>(
    index: ProvenanceIndexRef<'_>,
    source: &mut S,
    predicate: &str,
    tuple: &[ScalarValue],
    limits: ExplainLimits,
) -> Result<WhyProvenanceDag> {
    let schema = index.schema(predicate).ok_or_else(|| {
        XlogError::Compilation(format!("Cannot explain unknown predicate '{predicate}'"))
    })?;
    validate_slice_against_schema(tuple, schema)?;

    let mut builder = DagBuilder {
        index,
        source,
        max_depth: limits.max_depth,
        max_derivations_per_atom: limits.max_derivations_per_atom.max(1),
        max_nodes: limits.max_nodes.max(1),
        nodes: Vec::new(),
        atom_to_id: HashMap::new(),
        active_stack: HashSet::new(),
        truncated_by_node_limit: false,
        index_cache: HashMap::new(),
        sorted_cache: HashMap::new(),
    };

    let owned_tuple = Tuple::from(tuple);
    let truth = builder.truth_value(predicate, tuple)?;
    let target = ProvenanceAtom {
        predicate: predicate.to_string(),
        tuple: owned_tuple,
        truth,
    };

    let root_id = builder
        .expand_atom(target.clone(), 0)?
        .expect("max_nodes >= 1 always admits the root provenance node");
    Ok(WhyProvenanceDag {
        target,
        root_id,
        nodes: builder.nodes,
        truncated_by_node_limit: builder.truncated_by_node_limit,
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct AtomKey {
    predicate: String,
    tuple: Tuple,
    truth: TruthValue,
}

impl AtomKey {
    fn from_atom(atom: &ProvenanceAtom) -> Self {
        Self {
            predicate: atom.predicate.clone(),
            tuple: atom.tuple.clone(),
            truth: atom.truth,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum RelationBound {
    Lower,
    Upper,
}

type ProvenanceIndexKey = (String, RelationBound, Box<[usize]>);
type ProvenanceIndexTable = HashMap<JoinKey, Vec<Tuple>>;

struct DagBuilder<'a, 's, S: ProvenanceRelationSource + ?Sized> {
    index: ProvenanceIndexRef<'a>,
    source: &'s mut S,
    max_depth: usize,
    max_derivations_per_atom: usize,
    max_nodes: usize,
    nodes: Vec<ProvenanceNode>,
    atom_to_id: HashMap<AtomKey, usize>,
    active_stack: HashSet<AtomKey>,
    truncated_by_node_limit: bool,
    /// Per-call hash indexes keyed by `(predicate, bound, bound_column_indices)`
    /// with canonically sorted buckets for O(1) deterministic body lookups.
    index_cache: HashMap<ProvenanceIndexKey, ProvenanceIndexTable>,
    /// Per-call sorted tuple caches for unbound full-relation scans.
    sorted_cache: HashMap<(String, RelationBound), Vec<Tuple>>,
}

impl<'a, S: ProvenanceRelationSource + ?Sized> DagBuilder<'a, '_, S> {
    fn fetch_relation(
        &mut self,
        predicate: &str,
        bound: RelationBound,
    ) -> Result<Option<&CpuRelation>> {
        match bound {
            RelationBound::Lower => self.source.lower_relation(predicate),
            RelationBound::Upper => self.source.upper_relation(predicate),
        }
    }

    fn truth_value(&mut self, predicate: &str, tuple: &[ScalarValue]) -> Result<TruthValue> {
        if self
            .source
            .lower_relation(predicate)?
            .is_some_and(|rel| rel.contains(tuple))
        {
            return Ok(TruthValue::True);
        }
        if self.index.is_three_valued(predicate)
            && self
                .source
                .upper_relation(predicate)?
                .is_some_and(|rel| rel.contains(tuple))
        {
            return Ok(TruthValue::Undefined);
        }
        Ok(TruthValue::False)
    }

    fn expand_atom(&mut self, atom: ProvenanceAtom, depth: usize) -> Result<Option<usize>> {
        let key = AtomKey::from_atom(&atom);
        if let Some(&existing_id) = self.atom_to_id.get(&key) {
            if self.active_stack.contains(&key) {
                self.nodes[existing_id].truncated_by_cycle = true;
            }
            return Ok(Some(existing_id));
        }

        if self.nodes.len() >= self.max_nodes {
            self.truncated_by_node_limit = true;
            return Ok(None);
        }

        let is_edb = self.source.edb_contains(&atom.predicate, &atom.tuple)?;

        let node_id = self.nodes.len();
        self.nodes.push(ProvenanceNode {
            id: node_id,
            atom: atom.clone(),
            is_edb,
            truncated_by_depth: false,
            truncated_by_cycle: false,
            truncated_by_derivations: false,
            truncated_by_node_limit: false,
            derivations: Vec::new(),
        });
        self.atom_to_id.insert(key.clone(), node_id);

        if atom.truth == TruthValue::False {
            return Ok(Some(node_id));
        }
        if depth >= self.max_depth {
            if self.index.rules(&atom.predicate).is_some() {
                self.nodes[node_id].truncated_by_depth = true;
            }
            return Ok(Some(node_id));
        }

        let Some(rules) = self.index.rules(&atom.predicate) else {
            return Ok(Some(node_id));
        };

        self.active_stack.insert(key.clone());

        let mut derivations: Vec<DerivationStep> = Vec::new();
        for prov_rule in rules {
            if derivations.len() >= self.max_derivations_per_atom {
                if !self.match_rule_for_head(prov_rule, &atom, 1)?.is_empty() {
                    self.nodes[node_id].truncated_by_derivations = true;
                    break;
                }
                continue;
            }
            let remaining = self.max_derivations_per_atom - derivations.len();
            let has_aggregate_head = prov_rule
                .rule
                .head
                .terms
                .iter()
                .any(|t| matches!(t, Term::Aggregate(_)));
            let probe_limit = if has_aggregate_head {
                1
            } else {
                remaining.saturating_add(1)
            };
            let mut raw_steps = self.match_rule_for_head(prov_rule, &atom, probe_limit)?;
            if !has_aggregate_head && raw_steps.len() > remaining {
                raw_steps.truncate(remaining);
                self.nodes[node_id].truncated_by_derivations = true;
            }
            for raw in raw_steps {
                let mut premises = Vec::with_capacity(raw.premises.len());
                for p in raw.premises {
                    let child_id = if let Some(ref child_atom) = p.atom {
                        if matches!(
                            p.kind,
                            PremiseKind::Positive | PremiseKind::Know | PremiseKind::Possible
                        ) {
                            let child_key = AtomKey::from_atom(child_atom);
                            if self.active_stack.contains(&child_key) {
                                self.nodes[node_id].truncated_by_cycle = true;
                            }
                            match self.expand_atom(child_atom.clone(), depth + 1)? {
                                Some(id) => Some(id),
                                None => {
                                    self.nodes[node_id].truncated_by_node_limit = true;
                                    None
                                }
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    premises.push(PremiseRef {
                        kind: p.kind,
                        text: p.text,
                        atom: p.atom,
                        node_id: child_id,
                    });
                }
                derivations.push(DerivationStep {
                    rule_index: prov_rule.index,
                    rule_text: prov_rule.rule_text.clone(),
                    premises,
                });
            }
        }

        self.active_stack.remove(&key);
        self.nodes[node_id].derivations = derivations;
        Ok(Some(node_id))
    }

    fn match_rule_for_head(
        &mut self,
        prov_rule: &ProvenanceRule,
        target: &ProvenanceAtom,
        limit: usize,
    ) -> Result<Vec<RawDerivation>> {
        let rule = &prov_rule.rule;
        let head_schema = self.index.schema(&rule.head.predicate).ok_or_else(|| {
            XlogError::Compilation(format!("Missing schema for '{}'", rule.head.predicate))
        })?;
        if rule.head.terms.len() != target.tuple.len() {
            return Ok(Vec::new());
        }

        let has_aggregate_head = rule
            .head
            .terms
            .iter()
            .any(|t| matches!(t, Term::Aggregate(_)));

        let mut init_env: HashMap<String, ScalarValue> = HashMap::new();
        for (idx, term) in rule.head.terms.iter().enumerate() {
            let expected_val = target.tuple[idx];
            match term {
                Term::Variable(var) => {
                    if let Some(&prev) = init_env.get(var) {
                        if prev != expected_val {
                            return Ok(Vec::new());
                        }
                    } else {
                        init_env.insert(var.clone(), expected_val);
                    }
                }
                Term::Anonymous | Term::Aggregate(_) => {}
                other => {
                    let ty = head_schema.column_type(idx).unwrap_or(ScalarType::Symbol);
                    let const_val = ScalarValue::from_ground_term(other, ty)?;
                    if const_val != expected_val {
                        return Ok(Vec::new());
                    }
                }
            }
        }

        // Order body literals so bound positive/modal atoms run first (enabling O(1)
        // hash-indexed lookups), then `is` assignments, then comparisons and negative guards.
        let ordered_body = order_body_literals(&rule.body, &init_env);
        let mut results: Vec<RawDerivation> = Vec::new();
        let mut current_premises: Vec<RawPremise> = Vec::new();

        self.search_body(
            &ordered_body,
            0,
            target,
            &init_env,
            &mut current_premises,
            &mut results,
            if has_aggregate_head { 1 } else { limit },
        )?;

        Ok(results)
    }

    fn candidate_rows_for_atom(
        &mut self,
        predicate: &str,
        bound: RelationBound,
        atom: &Atom,
        schema: &Schema,
        env: &HashMap<String, ScalarValue>,
    ) -> Result<Vec<Tuple>> {
        let arity = schema.arity();
        if atom.terms.len() != arity {
            return Ok(Vec::new());
        }

        let mut bound_cols = Vec::new();
        let mut probe_vals = Vec::new();
        for (idx, term) in atom.terms.iter().enumerate() {
            let col_ty = schema.column_type(idx).unwrap_or(ScalarType::Symbol);
            match term {
                Term::Variable(var) => {
                    if let Some(&val) = env.get(var) {
                        if val.scalar_type() != col_ty {
                            return Ok(Vec::new());
                        }
                        bound_cols.push(idx);
                        probe_vals.push(val);
                    }
                }
                Term::Anonymous => {}
                other => {
                    let const_val = ScalarValue::from_ground_term(other, col_ty)?;
                    bound_cols.push(idx);
                    probe_vals.push(const_val);
                }
            }
        }

        if bound_cols.len() == arity {
            let probe = Tuple::new(probe_vals);
            let present = self
                .fetch_relation(predicate, bound)?
                .is_some_and(|rel| rel.contains_tuple(&probe));
            return Ok(if present { vec![probe] } else { Vec::new() });
        }

        if bound_cols.is_empty() {
            let sort_key = (predicate.to_string(), bound);
            if !self.sorted_cache.contains_key(&sort_key) {
                let tuples = match self.fetch_relation(predicate, bound)? {
                    Some(rel) => rel.sorted_tuples(),
                    None => Vec::new(),
                };
                self.sorted_cache.insert(sort_key.clone(), tuples);
            }
            return Ok(self.sorted_cache[&sort_key].clone());
        }

        let cache_key = (predicate.to_string(), bound, bound_cols.into_boxed_slice());
        if !self.index_cache.contains_key(&cache_key) {
            let map = match self.fetch_relation(predicate, bound)? {
                Some(rel) => build_provenance_index(rel, &cache_key.2),
                None => HashMap::new(),
            };
            self.index_cache.insert(cache_key.clone(), map);
        }

        Ok(self.index_cache[&cache_key]
            .get(probe_vals.as_slice())
            .cloned()
            .unwrap_or_default())
    }

    fn relation_has_matching_row(
        &mut self,
        predicate: &str,
        bound: RelationBound,
        atom: &Atom,
        schema: &Schema,
        env: &HashMap<String, ScalarValue>,
    ) -> Result<bool> {
        if atom.terms.len() != schema.arity() {
            return Ok(false);
        }
        let probe = extract_pattern_probe(atom, schema, env)?;
        if probe.bound_cols.len() == schema.arity() {
            let tuple = Tuple::new(probe.probe_vals);
            return Ok(self
                .fetch_relation(predicate, bound)?
                .is_some_and(|rel| rel.contains_tuple(&tuple)));
        }
        if probe.bound_cols.is_empty() {
            return self.unbound_relation_has_match(
                predicate,
                bound,
                atom,
                env,
                probe.has_repeated_unbound_var,
            );
        }

        let cache_key = (
            predicate.to_string(),
            bound,
            probe.bound_cols.into_boxed_slice(),
        );
        if !self.index_cache.contains_key(&cache_key) {
            let map = match self.fetch_relation(predicate, bound)? {
                Some(rel) => build_provenance_index(rel, &cache_key.2),
                None => HashMap::new(),
            };
            self.index_cache.insert(cache_key.clone(), map);
        }

        let Some(bucket) = self.index_cache[&cache_key].get(probe.probe_vals.as_slice()) else {
            return Ok(false);
        };
        if bucket.is_empty() || !probe.has_repeated_unbound_var {
            return Ok(!bucket.is_empty());
        }
        any_row_unifies(atom, bucket, schema, env)
    }

    fn unbound_relation_has_match(
        &mut self,
        predicate: &str,
        bound: RelationBound,
        atom: &Atom,
        env: &HashMap<String, ScalarValue>,
        has_repeated_unbound_var: bool,
    ) -> Result<bool> {
        let Some(rel) = self.fetch_relation(predicate, bound)? else {
            return Ok(false);
        };
        if rel.is_empty() || !has_repeated_unbound_var {
            return Ok(!rel.is_empty());
        }
        let rel_schema = rel.schema().clone();
        for row in rel.iter() {
            if unify_atom_with_row_coerced(atom, row, &rel_schema, env)?.is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn evaluate_negated_premise(
        &mut self,
        atom: &Atom,
        bound: RelationBound,
        kind: PremiseKind,
        prefix: &str,
        env: &HashMap<String, ScalarValue>,
    ) -> Result<Option<RawPremise>> {
        let Some(schema) = self.index.schema(&atom.predicate) else {
            return Ok(None);
        };
        if atom.terms.len() != schema.arity() {
            return Ok(None);
        }

        if let Some(ground_tuple) = ground_atom_tuple(atom, schema, env)? {
            let is_forbidden = self
                .fetch_relation(&atom.predicate, bound)?
                .is_some_and(|rel| rel.contains_tuple(&ground_tuple));
            if is_forbidden {
                return Ok(None);
            }
            let child_truth = self.truth_value(&atom.predicate, &ground_tuple)?;
            let p_atom = ProvenanceAtom {
                predicate: atom.predicate.clone(),
                tuple: ground_tuple,
                truth: child_truth,
            };
            let text = format!("{prefix} {}", p_atom.format_atom());
            return Ok(Some(RawPremise {
                kind,
                text,
                atom: Some(p_atom),
            }));
        }

        if self.relation_has_matching_row(&atom.predicate, bound, atom, schema, env)? {
            return Ok(None);
        }

        let pattern_text = format_pattern_atom(atom, schema, env)?;
        Ok(Some(RawPremise {
            kind,
            text: format!("{prefix} {pattern_text}"),
            atom: None,
        }))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "backtracking body search threads literal slice, cursor, target truth, bindings, accumulator, and limit"
    )]
    fn search_body(
        &mut self,
        body: &[&BodyLiteral],
        idx: usize,
        target: &ProvenanceAtom,
        env: &HashMap<String, ScalarValue>,
        premises: &mut Vec<RawPremise>,
        out: &mut Vec<RawDerivation>,
        limit: usize,
    ) -> Result<()> {
        if out.len() >= limit {
            return Ok(());
        }
        if idx == body.len() {
            out.push(RawDerivation {
                premises: premises.clone(),
            });
            return Ok(());
        }

        let lit = body[idx];
        match lit {
            BodyLiteral::Positive(atom) => {
                let Some(schema) = self.index.schema(&atom.predicate) else {
                    return Ok(());
                };
                let bound = self.bound_for_positive(&atom.predicate, target.truth);
                let candidates =
                    self.candidate_rows_for_atom(&atom.predicate, bound, atom, schema, env)?;
                for row in candidates {
                    if out.len() >= limit {
                        break;
                    }
                    if let Some(next_env) = unify_atom_with_row(atom, &row, schema, env)? {
                        let child_truth = self.truth_value(&atom.predicate, &row)?;
                        let p_atom = ProvenanceAtom {
                            predicate: atom.predicate.clone(),
                            tuple: row,
                            truth: child_truth,
                        };
                        let text = p_atom.format_atom();
                        premises.push(RawPremise {
                            kind: PremiseKind::Positive,
                            text,
                            atom: Some(p_atom),
                        });
                        self.search_body(body, idx + 1, target, &next_env, premises, out, limit)?;
                        premises.pop();
                    }
                }
            }
            BodyLiteral::Epistemic(epi) if !epi.negated => {
                let Some(schema) = self.index.schema(&epi.atom.predicate) else {
                    return Ok(());
                };
                let bound = self.bound_for_modal(epi, target);
                let (kind, prefix) = match epi.op {
                    EpistemicOp::Know => (PremiseKind::Know, "know"),
                    EpistemicOp::Possible => (PremiseKind::Possible, "possible"),
                };
                let candidates = self.candidate_rows_for_atom(
                    &epi.atom.predicate,
                    bound,
                    &epi.atom,
                    schema,
                    env,
                )?;
                for row in candidates {
                    if out.len() >= limit {
                        break;
                    }
                    if let Some(next_env) = unify_atom_with_row(&epi.atom, &row, schema, env)? {
                        let child_truth = self.truth_value(&epi.atom.predicate, &row)?;
                        let p_atom = ProvenanceAtom {
                            predicate: epi.atom.predicate.clone(),
                            tuple: row,
                            truth: child_truth,
                        };
                        let text = format!("{prefix} {}", p_atom.format_atom());
                        premises.push(RawPremise {
                            kind,
                            text,
                            atom: Some(p_atom),
                        });
                        self.search_body(body, idx + 1, target, &next_env, premises, out, limit)?;
                        premises.pop();
                    }
                }
            }
            BodyLiteral::IsExpr(is_expr) => {
                let val = eval_ast_arith(&is_expr.expr, env)?;
                let mut next_env = env.clone();
                if let Some(&existing) = next_env.get(&is_expr.target) {
                    if !compare_values(existing, val, CompareOp::Eq)? {
                        return Ok(());
                    }
                } else {
                    next_env.insert(is_expr.target.clone(), val);
                }
                premises.push(RawPremise {
                    kind: PremiseKind::Assignment,
                    text: format!("{} is {val}", is_expr.target),
                    atom: None,
                });
                self.search_body(body, idx + 1, target, &next_env, premises, out, limit)?;
                premises.pop();
            }
            BodyLiteral::Comparison(comp) => {
                let lv = comparison_operand(&comp.left, &comp.right, env)?;
                let rv = comparison_operand(&comp.right, &comp.left, env)?;
                let ir_op = map_comp_op(comp.op);
                if compare_values(lv, rv, ir_op)? {
                    premises.push(RawPremise {
                        kind: PremiseKind::Comparison,
                        text: format!("{lv} {} {rv}", comp_op_str(comp.op)),
                        atom: None,
                    });
                    self.search_body(body, idx + 1, target, env, premises, out, limit)?;
                    premises.pop();
                }
            }
            BodyLiteral::Negated(atom) => {
                // Under 3-valued WFS:
                // - For a `True` head, `not q(...)` requires no matching row in `U_q` (definitely false).
                // - For an `Undefined` head, `not q(...)` requires no matching row in `L_q` (not definitely true).
                let bound = self.bound_for_negated(&atom.predicate, target.truth);
                if let Some(premise) =
                    self.evaluate_negated_premise(atom, bound, PremiseKind::Negated, "not", env)?
                {
                    premises.push(premise);
                    self.search_body(body, idx + 1, target, env, premises, out, limit)?;
                    premises.pop();
                }
            }
            BodyLiteral::Epistemic(epi) if epi.negated => {
                let bound = self.bound_for_modal(epi, target);
                let (kind, prefix) = match epi.op {
                    EpistemicOp::Know => (PremiseKind::NotKnow, "not know"),
                    EpistemicOp::Possible => (PremiseKind::NotPossible, "not possible"),
                };
                if let Some(premise) =
                    self.evaluate_negated_premise(&epi.atom, bound, kind, prefix, env)?
                {
                    premises.push(premise);
                    self.search_body(body, idx + 1, target, env, premises, out, limit)?;
                    premises.pop();
                }
            }
            BodyLiteral::Epistemic(_) | BodyLiteral::Univ(_) => {
                // Skip non-relational univ clauses after checking reachability.
                self.search_body(body, idx + 1, target, env, premises, out, limit)?;
            }
        }
        Ok(())
    }

    fn bound_for_positive(&self, predicate: &str, target_truth: TruthValue) -> RelationBound {
        if self.index.is_three_valued(predicate) {
            match target_truth {
                TruthValue::True => RelationBound::Lower,
                TruthValue::Undefined | TruthValue::False => RelationBound::Upper,
            }
        } else {
            RelationBound::Lower
        }
    }

    fn bound_for_modal(&self, epi: &EpistemicLiteral, target: &ProvenanceAtom) -> RelationBound {
        let predicate = &epi.atom.predicate;
        // A recursive modal follows the active WFS pass. Negation reads the
        // opposite frozen bound. Completed components keep exact modal semantics.
        if self.index.same_component(&target.predicate, predicate) {
            return if epi.negated {
                self.bound_for_negated(predicate, target.truth)
            } else {
                self.bound_for_positive(predicate, target.truth)
            };
        }
        match epi.op {
            EpistemicOp::Possible if self.index.is_three_valued(predicate) => RelationBound::Upper,
            _ => RelationBound::Lower,
        }
    }

    fn bound_for_negated(&self, predicate: &str, target_truth: TruthValue) -> RelationBound {
        if self.index.is_three_valued(predicate) {
            match target_truth {
                TruthValue::True => RelationBound::Upper,
                TruthValue::Undefined | TruthValue::False => RelationBound::Lower,
            }
        } else {
            RelationBound::Lower
        }
    }
}

struct PatternProbe {
    bound_cols: Vec<usize>,
    probe_vals: Vec<ScalarValue>,
    has_repeated_unbound_var: bool,
}

fn extract_pattern_probe(
    atom: &Atom,
    schema: &Schema,
    env: &HashMap<String, ScalarValue>,
) -> Result<PatternProbe> {
    let mut bound_cols = Vec::new();
    let mut probe_vals = Vec::new();
    let mut seen_unbound: HashSet<&str> = HashSet::new();
    let mut has_repeated_unbound_var = false;
    for (idx, term) in atom.terms.iter().enumerate() {
        let col_ty = schema.column_type(idx).unwrap_or(ScalarType::Symbol);
        match term {
            Term::Variable(var) => {
                if let Some(&val) = env.get(var) {
                    bound_cols.push(idx);
                    probe_vals.push(val.coerce_to(col_ty)?);
                } else if !seen_unbound.insert(var.as_str()) {
                    has_repeated_unbound_var = true;
                }
            }
            Term::Anonymous => {}
            other => {
                let const_val = ScalarValue::from_ground_term(other, col_ty)?;
                bound_cols.push(idx);
                probe_vals.push(const_val);
            }
        }
    }
    Ok(PatternProbe {
        bound_cols,
        probe_vals,
        has_repeated_unbound_var,
    })
}

fn any_row_unifies(
    atom: &Atom,
    rows: &[Tuple],
    schema: &Schema,
    env: &HashMap<String, ScalarValue>,
) -> Result<bool> {
    for row in rows {
        if unify_atom_with_row_coerced(atom, row, schema, env)?.is_some() {
            return Ok(true);
        }
    }
    Ok(false)
}

fn build_provenance_index(rel: &CpuRelation, bound_cols: &[usize]) -> ProvenanceIndexTable {
    let mut map: ProvenanceIndexTable = HashMap::with_capacity(rel.len());
    for row in rel.iter() {
        let key = extract_join_key(row, bound_cols);
        map.entry(key).or_default().push(row.clone());
    }
    for bucket in map.values_mut() {
        bucket.sort();
    }
    map
}

#[derive(Clone)]
struct RawPremise {
    kind: PremiseKind,
    text: String,
    atom: Option<ProvenanceAtom>,
}

struct RawDerivation {
    premises: Vec<RawPremise>,
}

fn validate_slice_against_schema(tuple: &[ScalarValue], schema: &Schema) -> Result<()> {
    if tuple.len() != schema.arity() {
        return Err(XlogError::Type(format!(
            "Explain tuple arity mismatch: expected {}, got {}",
            schema.arity(),
            tuple.len()
        )));
    }
    for (idx, val) in tuple.iter().enumerate() {
        let expected = schema
            .column_type(idx)
            .ok_or_else(|| XlogError::Type(format!("Schema missing column {idx}")))?;
        if val.scalar_type() != expected {
            return Err(XlogError::Type(format!(
                "Explain tuple column {idx} type mismatch: expected {expected:?}, got {:?}",
                val.scalar_type()
            )));
        }
    }
    Ok(())
}

fn order_body_literals<'a>(
    body: &'a [BodyLiteral],
    init_env: &HashMap<String, ScalarValue>,
) -> Vec<&'a BodyLiteral> {
    let mut positive: Vec<&'a BodyLiteral> = Vec::new();
    let mut assignments: Vec<&'a BodyLiteral> = Vec::new();
    let mut guards: Vec<&'a BodyLiteral> = Vec::new();
    for lit in body {
        match lit {
            BodyLiteral::Positive(_) => positive.push(lit),
            BodyLiteral::Epistemic(e) if !e.negated => positive.push(lit),
            BodyLiteral::IsExpr(_) => assignments.push(lit),
            BodyLiteral::Comparison(_)
            | BodyLiteral::Negated(_)
            | BodyLiteral::Epistemic(_)
            | BodyLiteral::Univ(_) => guards.push(lit),
        }
    }

    // Greedily pick positive/modal literals that already have bound arguments
    // (preserving authored order on ties) so `candidate_rows_for_atom` uses O(1)
    // hash probes rather than full-table scans on reversed rule bodies.
    let mut bound_vars: HashSet<&str> = init_env.keys().map(String::as_str).collect();
    let mut ordered: Vec<&'a BodyLiteral> = Vec::with_capacity(body.len());
    let mut remaining = positive;
    while !remaining.is_empty() {
        let best_idx = remaining
            .iter()
            .enumerate()
            .max_by_key(|(pos, lit)| {
                let Some(atom) = lit.atom() else {
                    return (0usize, 0usize, usize::MAX - *pos);
                };
                let mut bound_terms = 0usize;
                for term in &atom.terms {
                    match term {
                        Term::Variable(v) if bound_vars.contains(v.as_str()) => bound_terms += 1,
                        Term::Variable(_) | Term::Anonymous => {}
                        _ => bound_terms += 1,
                    }
                }
                let fully_bound =
                    usize::from(bound_terms == atom.terms.len() && !atom.terms.is_empty());
                (fully_bound, bound_terms, usize::MAX - *pos)
            })
            .map(|(i, _)| i)
            .unwrap_or(0);
        let chosen = remaining.remove(best_idx);
        if let Some(atom) = chosen.atom() {
            for term in &atom.terms {
                if let Term::Variable(v) = term {
                    bound_vars.insert(v.as_str());
                }
            }
        }
        ordered.push(chosen);
    }

    ordered.extend(assignments);
    ordered.extend(guards);
    ordered
}

fn unify_atom_with_row(
    atom: &Atom,
    row: &Tuple,
    schema: &Schema,
    env: &HashMap<String, ScalarValue>,
) -> Result<Option<HashMap<String, ScalarValue>>> {
    if atom.terms.len() != row.len() {
        return Ok(None);
    }
    let mut next_env = env.clone();
    for (idx, term) in atom.terms.iter().enumerate() {
        let cell = row[idx];
        match term {
            Term::Variable(var) => {
                if let Some(&bound) = next_env.get(var) {
                    if bound != cell {
                        return Ok(None);
                    }
                } else {
                    next_env.insert(var.clone(), cell);
                }
            }
            Term::Anonymous => {}
            other => {
                let ty = schema.column_type(idx).unwrap_or(cell.scalar_type());
                let const_val = ScalarValue::from_ground_term(other, ty)?;
                if const_val != cell {
                    return Ok(None);
                }
            }
        }
    }
    Ok(Some(next_env))
}

fn unify_atom_with_row_coerced(
    atom: &Atom,
    row: &Tuple,
    schema: &Schema,
    env: &HashMap<String, ScalarValue>,
) -> Result<Option<HashMap<String, ScalarValue>>> {
    if atom.terms.len() != row.len() {
        return Ok(None);
    }
    let mut next_env = env.clone();
    for (idx, term) in atom.terms.iter().enumerate() {
        let cell = row[idx];
        let ty = schema.column_type(idx).unwrap_or(cell.scalar_type());
        match term {
            Term::Variable(var) => {
                if let Some(&bound) = next_env.get(var) {
                    if bound.coerce_to(ty)? != cell {
                        return Ok(None);
                    }
                } else {
                    next_env.insert(var.clone(), cell);
                }
            }
            Term::Anonymous => {}
            other => {
                let const_val = ScalarValue::from_ground_term(other, ty)?;
                if const_val != cell {
                    return Ok(None);
                }
            }
        }
    }
    Ok(Some(next_env))
}

fn format_pattern_atom(
    atom: &Atom,
    schema: &Schema,
    env: &HashMap<String, ScalarValue>,
) -> Result<String> {
    if atom.terms.is_empty() {
        return Ok(format!("{}()", atom.predicate));
    }
    let mut args = Vec::with_capacity(atom.terms.len());
    for (idx, term) in atom.terms.iter().enumerate() {
        let ty = schema.column_type(idx).unwrap_or(ScalarType::Symbol);
        match term {
            Term::Variable(var) => {
                if let Some(&val) = env.get(var) {
                    args.push(val.coerce_to(ty)?.to_string());
                } else {
                    args.push(var.clone());
                }
            }
            Term::Anonymous => args.push("_".to_string()),
            other => args.push(ScalarValue::from_ground_term(other, ty)?.to_string()),
        }
    }
    Ok(format!("{}({})", atom.predicate, args.join(", ")))
}

fn ground_atom_tuple(
    atom: &Atom,
    schema: &Schema,
    env: &HashMap<String, ScalarValue>,
) -> Result<Option<Tuple>> {
    if atom.terms.len() != schema.arity() {
        return Ok(None);
    }
    let mut values = Vec::with_capacity(atom.terms.len());
    for (idx, term) in atom.terms.iter().enumerate() {
        let ty = schema.column_type(idx).unwrap_or(ScalarType::Symbol);
        match term {
            Term::Variable(var) => {
                let Some(&val) = env.get(var) else {
                    return Ok(None);
                };
                values.push(val.coerce_to(ty)?);
            }
            Term::Anonymous => return Ok(None),
            other => {
                values.push(ScalarValue::from_ground_term(other, ty)?);
            }
        }
    }
    Ok(Some(Tuple::new(values)))
}

fn comparison_operand(
    term: &Term,
    peer: &Term,
    env: &HashMap<String, ScalarValue>,
) -> Result<ScalarValue> {
    match term {
        Term::Variable(var) => env.get(var).copied().ok_or_else(|| {
            XlogError::Execution(format!(
                "Unbound variable '{var}' during provenance explain"
            ))
        }),
        other => {
            let peer_type = peer
                .variable_name()
                .and_then(|name| env.get(name))
                .copied()
                .map(ScalarValue::scalar_type);
            let value = comparison_constant_value(other, peer_type)?
                .ok_or_else(|| XlogError::Type(format!("Invalid comparison operand {other:?}")))?;
            Ok(ScalarValue::from_const(&value))
        }
    }
}

fn eval_ast_arith(expr: &ArithExpr, env: &HashMap<String, ScalarValue>) -> Result<ScalarValue> {
    let mut col_map: HashMap<String, usize> = HashMap::new();
    let mut row: Vec<ScalarValue> = Vec::new();
    let ir_expr = arith_to_ir_expr(expr, env, &mut col_map, &mut row)?;
    eval_expr(&ir_expr, &row)
}

fn arith_to_ir_expr(
    expr: &ArithExpr,
    env: &HashMap<String, ScalarValue>,
    col_map: &mut HashMap<String, usize>,
    row: &mut Vec<ScalarValue>,
) -> Result<Expr> {
    match expr {
        ArithExpr::Variable(var) => {
            let col = if let Some(&idx) = col_map.get(var) {
                idx
            } else {
                let val = env.get(var).copied().ok_or_else(|| {
                    XlogError::Execution(format!(
                        "Unbound variable '{var}' in arithmetic expression"
                    ))
                })?;
                let idx = row.len();
                row.push(val);
                col_map.insert(var.clone(), idx);
                idx
            };
            Ok(Expr::Column(col))
        }
        ArithExpr::Integer(v) => {
            if let Ok(n) = i64::try_from(*v) {
                Ok(Expr::Const(ConstValue::I64(n)))
            } else if let Ok(u) = u64::try_from(*v) {
                Ok(Expr::Const(ConstValue::U64(u)))
            } else {
                Err(XlogError::Type(format!(
                    "Integer literal out of range: {v}"
                )))
            }
        }
        ArithExpr::Float(v) => Ok(Expr::Const(ConstValue::F64(*v))),
        ArithExpr::Add(l, r) => Ok(Expr::Add(
            Box::new(arith_to_ir_expr(l, env, col_map, row)?),
            Box::new(arith_to_ir_expr(r, env, col_map, row)?),
        )),
        ArithExpr::Sub(l, r) => Ok(Expr::Sub(
            Box::new(arith_to_ir_expr(l, env, col_map, row)?),
            Box::new(arith_to_ir_expr(r, env, col_map, row)?),
        )),
        ArithExpr::Mul(l, r) => Ok(Expr::Mul(
            Box::new(arith_to_ir_expr(l, env, col_map, row)?),
            Box::new(arith_to_ir_expr(r, env, col_map, row)?),
        )),
        ArithExpr::Div(l, r) => Ok(Expr::Div(
            Box::new(arith_to_ir_expr(l, env, col_map, row)?),
            Box::new(arith_to_ir_expr(r, env, col_map, row)?),
        )),
        ArithExpr::Mod(l, r) => Ok(Expr::Mod(
            Box::new(arith_to_ir_expr(l, env, col_map, row)?),
            Box::new(arith_to_ir_expr(r, env, col_map, row)?),
        )),
        ArithExpr::Abs(inner) => Ok(Expr::Abs(Box::new(arith_to_ir_expr(
            inner, env, col_map, row,
        )?))),
        ArithExpr::Min(l, r) => Ok(Expr::Min(
            Box::new(arith_to_ir_expr(l, env, col_map, row)?),
            Box::new(arith_to_ir_expr(r, env, col_map, row)?),
        )),
        ArithExpr::Max(l, r) => Ok(Expr::Max(
            Box::new(arith_to_ir_expr(l, env, col_map, row)?),
            Box::new(arith_to_ir_expr(r, env, col_map, row)?),
        )),
        ArithExpr::Pow(l, r) => Ok(Expr::Pow(
            Box::new(arith_to_ir_expr(l, env, col_map, row)?),
            Box::new(arith_to_ir_expr(r, env, col_map, row)?),
        )),
        ArithExpr::Cast(inner, ty) => Ok(Expr::Cast(
            Box::new(arith_to_ir_expr(inner, env, col_map, row)?),
            *ty,
        )),
        ArithExpr::Conditional {
            cond_left,
            cond_op,
            cond_right,
            then_expr,
            else_expr,
        } => Ok(Expr::Conditional {
            condition: Box::new(Expr::Compare {
                left: Box::new(arith_to_ir_expr(cond_left, env, col_map, row)?),
                op: map_comp_op(*cond_op),
                right: Box::new(arith_to_ir_expr(cond_right, env, col_map, row)?),
            }),
            then_expr: Box::new(arith_to_ir_expr(then_expr, env, col_map, row)?),
            else_expr: Box::new(arith_to_ir_expr(else_expr, env, col_map, row)?),
        }),
        ArithExpr::FuncCall { name, .. } => Err(XlogError::Execution(format!(
            "Unexpanded user function '{name}' encountered during provenance explain"
        ))),
    }
}

const fn map_comp_op(op: CompOp) -> CompareOp {
    match op {
        CompOp::Eq => CompareOp::Eq,
        CompOp::Ne => CompareOp::Ne,
        CompOp::Lt => CompareOp::Lt,
        CompOp::Le => CompareOp::Le,
        CompOp::Gt => CompareOp::Gt,
        CompOp::Ge => CompareOp::Ge,
    }
}

const fn comp_op_str(op: CompOp) -> &'static str {
    match op {
        CompOp::Eq => "=",
        CompOp::Ne => "!=",
        CompOp::Lt => "<",
        CompOp::Le => "<=",
        CompOp::Gt => ">",
        CompOp::Ge => ">=",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recursive_modal_proofs_match_between_session_and_external_source() -> Result<()> {
        let parsed = xlog_logic::parse_program(
            r#"
            #pragma epistemic_mode = faeel
            pred seed(u32).
            pred p(u32).
            pred q(u32).
            seed(1).
            p(X) :- seed(X), not possible q(X).
            q(X) :- seed(X), know p(X).
        "#,
        )?;
        let program = CpuProgram::from_program(parsed.clone())?;
        let index = ProvenanceProgram::from_normalized_program(
            &xlog_logic::normalize_program_for_execution(parsed)?,
            program.schemas().clone(),
            program.wfs_predicates.clone(),
        );
        let mut session = CpuSession::new(program)?;
        session.evaluate()?;
        let tuple = [ScalarValue::U32(1)];
        for (predicate, kind) in [("q", PremiseKind::Know), ("p", PremiseKind::NotPossible)] {
            let dag = session.explain(predicate, &tuple, 4)?;
            assert_eq!(dag.target.truth, TruthValue::Undefined);
            assert!(dag.is_explained(), "missing proof for {predicate}");
            assert!(dag.root().derivations[0]
                .premises
                .iter()
                .any(|p| p.kind == kind));
            let external = explain_with_source(
                &index,
                &mut CpuSessionSource(&session),
                predicate,
                &tuple,
                4,
            )?;
            assert_eq!(external, dag);
        }
        Ok(())
    }
}
