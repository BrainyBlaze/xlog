//! Executable meta-Datalog language constraints (T3) and versioned Datalog
//! acquisition rules (T4, `A0 -> A' -> A''`) owned by `NativeGridWorldModel`.
//!
//! - **T3 (`LanguageConstraint::DatalogConstraint`)**: compiles stratified Datalog
//!   meta-rules over canonical candidate AST EDB facts (`edit_id`, `edit_kind`,
//!   `body_atom_count`, `rule_count`, `role_slot`, `parent_count`, `uses_pred_hash`,
//!   `uses_join_var`, `uses_negation`), executes them on GPU via `LogicProgram`,
//!   and rejects any edit for which `reject_edit(1)` is derived.
//! - **T4 (`RelationalAcquisitionRule`)**: persists immutable versioned Datalog
//!   acquisition rules (`A0 -> A' -> A''`) inside `Configuration` / SafeTensors
//!   snapshots, evaluates them on GPU over `candidate_facts` + `history_facts`,
//!   applies additive scoring `score(e) = editor_score(e) + A(h, P, e)` via
//!   `rule_bonus_bp` / `rule_penalty_bp` plus explicit `accept_cand` / `reject_cand`
//!   / `abstain` and `abstain_margin`, and supports unified `disabled_definition`
//!   ablation matching built-in zero rule `"A0"`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use xlog_core::{MemoryBudget, Result, ScalarType};
use xlog_cuda::{CudaBuffer, CudaKernelProvider, CudaProviderBuilder};
use xlog_gpu::logic::LogicProgram;
use xlog_logic::ast::{Atom, BodyLiteral, Program, Query, Term, TypeRef};
use xlog_runtime::RelationStore;

use super::edits::{
    spatial_digest, LanguageConstraint, SpatialEdit, SpatialEditOperand, SpatialEditOperation,
};
use super::invalid;
use super::relational::{
    def_schema_pred, download_relation_rows, extract_rule_proof_traces, pack_rows_for_schema,
    CompiledTargetClause, CompiledTraceAtom, RelationalDefinitionKind, RelationalRuleProvenance,
    SceneFacts, SceneRelationData, DEFAULT_CONFIDENCE_BP,
};

/// Built-in zero-delta relational acquisition rule (`A0`: `delta = 0.0`).
pub const BUILTIN_INITIAL_ACQUISITION_RULE: &str = "A0";

/// Edit kind codes encoded in canonical AST EDB fact `edit_kind(1, Code)`.
pub const EDIT_KIND_SPATIAL_FEATURE: u64 = 0;
pub const EDIT_KIND_SPATIAL_RULE: u64 = 1;
pub const EDIT_KIND_RELATIONAL_DEFINITION: u64 = 2;
pub const EDIT_KIND_RELATIONAL_ACQUISITION_RULE: u64 = 3;

const RESERVED_PREFIX: &str = "__xlog_";
const REJECT_EDIT_PRED: &str = "reject_edit";
const ACCEPT_CAND_PRED: &str = "accept_cand";
const REJECT_CAND_PRED: &str = "reject_cand";
const ABSTAIN_PRED: &str = "abstain";
const RULE_BONUS_BP_PRED: &str = "rule_bonus_bp";
const RULE_PENALTY_BP_PRED: &str = "rule_penalty_bp";
const CAND_PRIORITY_PRED: &str = "cand_priority";
const CAND_PRED: &str = "cand";
const CAND_GAIN_BP_PRED: &str = "cand_gain_bp";
const CAND_COST_BP_PRED: &str = "cand_cost_bp";

const BP_SCALE: f64 = 10_000.0;

fn default_true() -> bool {
    true
}

/// Deterministic 64-bit hash of a predicate name, compatible with `uses_pred_hash(EditId, Hash)`.
pub fn ast_predicate_hash(name: &str) -> u64 {
    let digest = Sha256::digest(name.as_bytes());
    u64::from_le_bytes(
        digest[..8]
            .try_into()
            .expect("SHA-256 always produces 32 bytes"),
    )
}

/// Deterministic SHA-256 digest of the built-in zero-delta acquisition rule `"A0"`.
pub fn builtin_a0_digest() -> Result<String> {
    spatial_digest(&(
        BUILTIN_INITIAL_ACQUISITION_RULE,
        "builtin_zero_delta_v1",
        0u64,
    ))
}

/// Canonical AST EDB fact table extracted for a single candidate edit (`edit_id = 1`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct CandidateAstFacts {
    pub edit_kind: u64,
    pub def_kind: Option<u64>,
    pub head_arity: Option<u64>,
    pub body_atom_count: u64,
    pub rule_count: u64,
    pub role_slot: Option<u64>,
    pub parent_count: u64,
    pub uses_pred_hashes: Vec<u64>,
    pub derives_pred_hashes: Vec<u64>,
    pub uses_join_var: bool,
    pub uses_negation: bool,
}

impl CandidateAstFacts {
    /// Convert into EDB relation row vectors keyed by canonical AST predicate name.
    pub(super) fn to_relation_rows(&self) -> BTreeMap<String, Vec<Vec<i128>>> {
        let mut map = BTreeMap::new();
        map.insert("edit_id".to_string(), vec![vec![1]]);
        map.insert(
            "edit_kind".to_string(),
            vec![vec![1, i128::from(self.edit_kind)]],
        );
        map.insert(
            "def_kind".to_string(),
            match self.def_kind {
                Some(kind) => vec![vec![1, i128::from(kind)]],
                None => Vec::new(),
            },
        );
        map.insert(
            "head_arity".to_string(),
            match self.head_arity {
                Some(arity) => vec![vec![1, i128::from(arity)]],
                None => Vec::new(),
            },
        );
        map.insert(
            "body_atom_count".to_string(),
            vec![vec![1, i128::from(self.body_atom_count)]],
        );
        map.insert(
            "rule_count".to_string(),
            vec![vec![1, i128::from(self.rule_count)]],
        );
        map.insert(
            "role_slot".to_string(),
            match self.role_slot {
                Some(slot) => vec![vec![1, i128::from(slot)]],
                None => Vec::new(),
            },
        );
        map.insert(
            "parent_count".to_string(),
            vec![vec![1, i128::from(self.parent_count)]],
        );
        map.insert(
            "uses_pred_hash".to_string(),
            self.uses_pred_hashes
                .iter()
                .map(|&h| vec![1, i128::from(h)])
                .collect(),
        );
        map.insert(
            "derives_pred_hash".to_string(),
            self.derives_pred_hashes
                .iter()
                .map(|&h| vec![1, i128::from(h)])
                .collect(),
        );
        map.insert(
            "uses_join_var".to_string(),
            if self.uses_join_var {
                vec![vec![1]]
            } else {
                Vec::new()
            },
        );
        map.insert(
            "uses_negation".to_string(),
            if self.uses_negation {
                vec![vec![1]]
            } else {
                Vec::new()
            },
        );
        map
    }
}

fn collect_term_vars(term: &Term, out: &mut BTreeSet<String>) {
    match term {
        Term::Variable(v) => {
            out.insert(v.clone());
        }
        Term::List(items) => {
            for item in items {
                collect_term_vars(item, out);
            }
        }
        Term::Cons { head, tail } => {
            collect_term_vars(head, out);
            collect_term_vars(tail, out);
        }
        Term::Compound { args, .. } => {
            for arg in args {
                collect_term_vars(arg, out);
            }
        }
        _ => {}
    }
}

/// Extract canonical AST EDB facts from a stratified Datalog candidate (`edit_kind = 2` or `3`).
pub(super) fn extract_datalog_edit_ast_facts(
    source: &str,
    edit_kind: u64,
    def_kind: Option<u64>,
    role_slot: Option<usize>,
    parent_rule_ids: &[String],
) -> Result<CandidateAstFacts> {
    let parsed = xlog_logic::parse_program(source)
        .map_err(|e| invalid(format!("candidate Datalog parse error: {e}")))?;
    let mut body_atom_count = 0u64;
    let mut pred_hashes = BTreeSet::new();
    let mut derives_pred_hashes = BTreeSet::new();
    let mut max_head_arity: Option<u64> = None;
    let mut uses_join_var = false;
    let mut uses_negation = false;

    for parent in parent_rule_ids {
        pred_hashes.insert(ast_predicate_hash(parent));
    }

    for rule in &parsed.rules {
        derives_pred_hashes.insert(ast_predicate_hash(&rule.head.predicate));
        let arity = rule.head.arity() as u64;
        max_head_arity = Some(max_head_arity.map_or(arity, |prev| prev.max(arity)));
        let mut head_vars = BTreeSet::new();
        for term in &rule.head.terms {
            collect_term_vars(term, &mut head_vars);
        }
        let mut var_atom_counts: BTreeMap<String, usize> = BTreeMap::new();

        for lit in &rule.body {
            body_atom_count += 1;
            let mut lit_vars = BTreeSet::new();
            match lit {
                BodyLiteral::Positive(atom) => {
                    pred_hashes.insert(ast_predicate_hash(&atom.predicate));
                    for t in &atom.terms {
                        collect_term_vars(t, &mut lit_vars);
                    }
                }
                BodyLiteral::Negated(atom) => {
                    uses_negation = true;
                    pred_hashes.insert(ast_predicate_hash(&atom.predicate));
                    for t in &atom.terms {
                        collect_term_vars(t, &mut lit_vars);
                    }
                }
                _ => {}
            }
            for v in lit_vars {
                *var_atom_counts.entry(v).or_insert(0) += 1;
            }
        }

        // A join variable appears in >= 2 body literals or is an existential non-head variable.
        if var_atom_counts
            .iter()
            .any(|(var, &count)| count >= 2 || !head_vars.contains(var))
        {
            uses_join_var = true;
        }
    }

    Ok(CandidateAstFacts {
        edit_kind,
        def_kind,
        head_arity: max_head_arity,
        body_atom_count,
        rule_count: parsed.rules.len() as u64,
        role_slot: role_slot.map(|s| s as u64),
        parent_count: parent_rule_ids.len() as u64,
        uses_pred_hashes: pred_hashes.into_iter().collect(),
        derives_pred_hashes: derives_pred_hashes.into_iter().collect(),
        uses_join_var,
        uses_negation,
    })
}

/// Extract canonical AST EDB facts from a typed [`SpatialEdit`] (`edit_kind = 0` or `1`).
pub(super) fn extract_spatial_edit_ast_facts(
    edit: &SpatialEdit,
    is_rule: bool,
) -> CandidateAstFacts {
    let mut pred_hashes = BTreeSet::new();
    let mut parent_count = 0u64;
    for arg in &edit.arguments {
        match arg {
            SpatialEditOperand::State { .. } => {
                pred_hashes.insert(ast_predicate_hash("state"));
            }
            SpatialEditOperand::Context { .. } => {
                pred_hashes.insert(ast_predicate_hash("context"));
            }
            SpatialEditOperand::Descriptor { .. } => {
                pred_hashes.insert(ast_predicate_hash("descriptor"));
            }
            SpatialEditOperand::Definition { name } => {
                parent_count += 1;
                pred_hashes.insert(ast_predicate_hash(name));
            }
        }
    }
    let uses_join_var = matches!(edit.operation, SpatialEditOperation::Multiply);
    CandidateAstFacts {
        edit_kind: if is_rule {
            EDIT_KIND_SPATIAL_RULE
        } else {
            EDIT_KIND_SPATIAL_FEATURE
        },
        def_kind: None,
        head_arity: None,
        body_atom_count: edit.arguments.len() as u64,
        rule_count: 1,
        role_slot: None,
        parent_count,
        uses_pred_hashes: pred_hashes.into_iter().collect(),
        derives_pred_hashes: Vec::new(),
        uses_join_var,
        uses_negation: false,
    }
}

const CANONICAL_AST_PREDS: &[(&str, &[ScalarType])] = &[
    ("edit_id", &[ScalarType::U64]),
    ("edit_kind", &[ScalarType::U64, ScalarType::U64]),
    ("def_kind", &[ScalarType::U64, ScalarType::U64]),
    ("head_arity", &[ScalarType::U64, ScalarType::U64]),
    ("body_atom_count", &[ScalarType::U64, ScalarType::U64]),
    ("rule_count", &[ScalarType::U64, ScalarType::U64]),
    ("role_slot", &[ScalarType::U64, ScalarType::U64]),
    ("parent_count", &[ScalarType::U64, ScalarType::U64]),
    ("uses_pred_hash", &[ScalarType::U64, ScalarType::U64]),
    ("derives_pred_hash", &[ScalarType::U64, ScalarType::U64]),
    ("uses_join_var", &[ScalarType::U64]),
    ("uses_negation", &[ScalarType::U64]),
];

fn reject_non_stratified_constructs(label: &str, parsed: &Program) -> Result<()> {
    if !parsed.imports.is_empty()
        || !parsed.prob_facts.is_empty()
        || !parsed.annotated_disjunctions.is_empty()
        || !parsed.evidence.is_empty()
        || !parsed.constraints.is_empty()
        || !parsed.queries.is_empty()
        || !parsed.prob_queries.is_empty()
        || !parsed.neural_predicates.is_empty()
        || !parsed.learnable_rules.is_empty()
    {
        return Err(invalid(format!(
            "{label} must contain only stratified Datalog declarations and rules"
        )));
    }
    if parsed.rules.is_empty() {
        return Err(invalid(format!(
            "{label} must define at least one Datalog rule"
        )));
    }
    for rule in &parsed.rules {
        if rule.head.predicate.starts_with(RESERVED_PREFIX) {
            return Err(invalid(format!(
                "{label} uses reserved predicate prefix {RESERVED_PREFIX:?}"
            )));
        }
        for lit in &rule.body {
            if matches!(lit, BodyLiteral::Epistemic(_)) {
                return Err(invalid(format!(
                    "{label} cannot contain epistemic modal literals"
                )));
            }
            if let Some(atom) = lit.atom() {
                if atom.predicate.starts_with(RESERVED_PREFIX) {
                    return Err(invalid(format!(
                        "{label} cannot reference reserved predicate {:?}",
                        atom.predicate
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Validate and compile a T3 [`LanguageConstraint::DatalogConstraint`] into a [`LogicProgram`].
pub(super) fn compile_datalog_constraint(
    constraint_id: &str,
    source: &str,
) -> Result<LogicProgram> {
    if constraint_id.trim().is_empty() || constraint_id.starts_with(RESERVED_PREFIX) {
        return Err(invalid(format!(
            "invalid datalog language constraint_id {constraint_id:?}"
        )));
    }
    if source.trim().is_empty() {
        return Err(invalid(format!(
            "datalog language constraint {constraint_id:?} source must not be empty"
        )));
    }
    let mut parsed = xlog_logic::parse_program(source).map_err(|e| {
        invalid(format!(
            "datalog language constraint {constraint_id:?} parse error: {e}"
        ))
    })?;
    reject_non_stratified_constructs(
        &format!("datalog language constraint {constraint_id:?}"),
        &parsed,
    )?;

    let mut has_reject_head = false;
    for rule in &parsed.rules {
        if rule.head.predicate == REJECT_EDIT_PRED {
            if rule.head.arity() != 1 {
                return Err(invalid(format!(
                    "datalog language constraint {constraint_id:?} predicate {REJECT_EDIT_PRED:?} must have arity 1"
                )));
            }
            has_reject_head = true;
        }
    }
    if !has_reject_head {
        return Err(invalid(format!(
            "datalog language constraint {constraint_id:?} must derive unary predicate '{REJECT_EDIT_PRED}(E)'"
        )));
    }

    let declared: BTreeSet<String> = parsed.predicates.iter().map(|p| p.name.clone()).collect();
    for &(name, types) in CANONICAL_AST_PREDS {
        if !declared.contains(name) {
            parsed
                .predicates
                .push(def_schema_pred(name, types.to_vec()));
        }
    }
    if !declared.contains(REJECT_EDIT_PRED) {
        parsed
            .predicates
            .push(def_schema_pred(REJECT_EDIT_PRED, vec![ScalarType::U64]));
    }
    // Validate declared reject_edit arity == 1.
    for pred in &parsed.predicates {
        if pred.name == REJECT_EDIT_PRED {
            let cols = pred.schema_columns();
            if cols.len() != 1
                || !matches!(
                    cols[0].typ,
                    TypeRef::Scalar(
                        ScalarType::U64 | ScalarType::I64 | ScalarType::U32 | ScalarType::I32
                    )
                )
            {
                return Err(invalid(format!(
                    "datalog language constraint {constraint_id:?} predicate {REJECT_EDIT_PRED:?} must have integer unary schema"
                )));
            }
        }
    }

    parsed.queries.push(Query {
        atom: Atom {
            predicate: REJECT_EDIT_PRED.to_string(),
            terms: vec![Term::Variable("E".to_string())],
        },
    });
    LogicProgram::compile_program(parsed)
}

/// Evaluate all active [`LanguageConstraint::DatalogConstraint`] entries on GPU against `ast_facts`.
pub(super) fn evaluate_datalog_constraints_on_gpu(
    device: usize,
    memory_budget_bytes: u64,
    constraints: &[LanguageConstraint],
    ast_facts: &CandidateAstFacts,
) -> Result<()> {
    let datalog_constraints: Vec<(&str, &str)> = constraints
        .iter()
        .filter_map(|c| match c {
            LanguageConstraint::DatalogConstraint {
                constraint_id,
                source,
            } => Some((constraint_id.as_str(), source.as_str())),
            _ => None,
        })
        .collect();
    if datalog_constraints.is_empty() {
        return Ok(());
    }

    let provider = Arc::new(
        CudaProviderBuilder::new(device, MemoryBudget::with_limit(memory_budget_bytes)).build()?,
    );
    let fact_rows = ast_facts.to_relation_rows();

    for (constraint_id, source) in datalog_constraints {
        let program = compile_datalog_constraint(constraint_id, source)?;
        let mut store = RelationStore::new(Arc::clone(&provider));
        for (rel_name, schema) in program.schemas() {
            if let Some(rows) = fact_rows.get(rel_name) {
                let buf = pack_rows_for_schema(&provider, rel_name, rows, schema)?;
                store.put(rel_name, buf);
            }
        }
        let (_, mat_store) =
            program.evaluate_with_relation_store_and_cache(Arc::clone(&provider), &store, false)?;
        let out_store = mat_store.as_relation_store();
        if let Some(buf) = out_store.get(REJECT_EDIT_PRED) {
            if let Some(rows) = download_relation_rows(&provider, buf)? {
                if rows.iter().any(|r| r.first().copied() == Some(1)) {
                    return Err(invalid(format!(
                        "edit rejected by language constraint {constraint_id:?}"
                    )));
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// T4: Executable versioned RelationalAcquisitionRule (A0 -> A' -> A'')
// ---------------------------------------------------------------------------

/// One versioned Datalog acquisition rule persisted inside `NativeGridWorldModel` snapshots.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationalAcquisitionRule {
    /// Unique stable identifier of this acquisition rule version.
    pub rule_id: String,
    /// Stratified Datalog source over candidate/history EDB relations.
    pub source: String,
    /// Ordered predecessor acquisition rule IDs (`"A0"` or earlier rules) forming a DAG.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parent_rule_ids: Vec<String>,
    /// Minimum score threshold required to select a candidate instead of abstaining (`>= 0.0`).
    #[serde(default)]
    pub abstain_margin: f64,
    /// Whether this acquisition rule is active.
    #[serde(default = "default_true")]
    pub active: bool,
    /// Deterministic SHA-256 hex digest of `(rule_id, source, parent_rule_ids, abstain_margin.to_bits())`.
    pub digest: String,
}

impl Eq for RelationalAcquisitionRule {}

impl RelationalAcquisitionRule {
    /// Compute the deterministic SHA-256 digest for one acquisition rule version.
    pub fn compute_digest(
        rule_id: &str,
        source: &str,
        parent_rule_ids: &[String],
        abstain_margin: f64,
    ) -> Result<String> {
        if !abstain_margin.is_finite() || abstain_margin < 0.0 {
            return Err(invalid(format!(
                "abstain_margin must be finite and >= 0.0, got {abstain_margin}"
            )));
        }
        spatial_digest(&(rule_id, source, parent_rule_ids, abstain_margin.to_bits()))
    }
}

/// Structured output returned by [`NativeGridWorldModel::evaluate_relational_acquisition_rule`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RelationalAcquisitionEvaluation {
    /// Rule identifier invoked (`rule_id`).
    pub rule_invoked: String,
    /// Explicit invoked acquisition rule identity (always equals `rule_invoked`).
    pub invoked_acquisition_rule_id: String,
    /// Deterministic SHA-256 version digest of the invoked acquisition rule.
    pub digest: String,
    /// Winning candidate ID, or `None` when abstaining.
    pub selected_candidate_id: Option<u64>,
    /// True iff no candidate was selected (explicit `abstain(1)`, empty acceptance, or margin).
    pub abstained: bool,
    /// Sorted accepted candidate IDs.
    pub accepted_ids: Vec<u64>,
    /// Sorted rejected candidate IDs.
    pub rejected_ids: Vec<u64>,
    /// Per-candidate final additive scores `editor_score(e) + A(h, P, e)`.
    pub candidate_scores: BTreeMap<u64, f64>,
    /// Number of suppressed rule derivations/shifts under `disabled_definition` (`0` if enabled).
    pub disabled_calls: usize,
    /// Grounded GPU Datalog proof traces explaining the rule's decision.
    pub provenance: Vec<RelationalRuleProvenance>,
}

pub(super) struct CompiledAcquisitionRule {
    pub program: LogicProgram,
    pub defines_accept: bool,
    pub defines_reject: bool,
    pub defines_abstain: bool,
    pub defines_bonus: bool,
    pub defines_penalty: bool,
    pub defines_priority: bool,
    pub edb_relations: BTreeSet<String>,
    pub output_clauses: BTreeMap<String, Vec<CompiledTargetClause>>,
}

/// Validate and compile a single [`RelationalAcquisitionRule`]'s Datalog source.
pub(super) fn compile_acquisition_rule_source(
    rule_id: &str,
    source: &str,
) -> Result<CompiledAcquisitionRule> {
    if source.trim().is_empty() {
        return Err(invalid(format!(
            "relational acquisition rule {rule_id:?} source must not be empty"
        )));
    }
    let mut parsed = xlog_logic::parse_program(source).map_err(|e| {
        invalid(format!(
            "relational acquisition rule {rule_id:?} parse error: {e}"
        ))
    })?;
    reject_non_stratified_constructs(&format!("relational acquisition rule {rule_id:?}"), &parsed)?;

    let mut defines_accept = false;
    let mut defines_reject = false;
    let mut defines_abstain = false;
    let mut defines_bonus = false;
    let mut defines_penalty = false;
    let mut defines_priority = false;
    let mut derived_preds = BTreeSet::new();
    let mut output_clauses: BTreeMap<String, Vec<CompiledTargetClause>> = BTreeMap::new();

    for rule in &parsed.rules {
        let head = &rule.head.predicate;
        derived_preds.insert(head.clone());
        let expected_arity = match head.as_str() {
            ACCEPT_CAND_PRED => {
                defines_accept = true;
                Some(1)
            }
            REJECT_CAND_PRED => {
                defines_reject = true;
                Some(1)
            }
            ABSTAIN_PRED => {
                defines_abstain = true;
                Some(1)
            }
            RULE_BONUS_BP_PRED => {
                defines_bonus = true;
                Some(2)
            }
            RULE_PENALTY_BP_PRED => {
                defines_penalty = true;
                Some(2)
            }
            CAND_PRIORITY_PRED => {
                defines_priority = true;
                Some(2)
            }
            _ => None,
        };
        if let Some(arity) = expected_arity {
            if rule.head.arity() != arity {
                return Err(invalid(format!(
                    "relational acquisition rule {rule_id:?} predicate {head:?} must have arity {arity}"
                )));
            }
            let mut positive_atoms = Vec::new();
            let mut negative_atoms = Vec::new();
            for lit in &rule.body {
                match lit {
                    BodyLiteral::Positive(a) => positive_atoms.push(CompiledTraceAtom {
                        display_predicate: a.predicate.clone(),
                        runtime_predicate: a.predicate.clone(),
                        terms: a.terms.clone(),
                    }),
                    BodyLiteral::Negated(a) => negative_atoms.push(CompiledTraceAtom {
                        display_predicate: a.predicate.clone(),
                        runtime_predicate: a.predicate.clone(),
                        terms: a.terms.clone(),
                    }),
                    _ => {}
                }
            }
            output_clauses
                .entry(head.clone())
                .or_default()
                .push(CompiledTargetClause {
                    head_term: rule.head.terms[0].clone(),
                    positive_atoms,
                    negative_atoms,
                });
        }
    }

    if !defines_accept
        && !defines_reject
        && !defines_abstain
        && !defines_bonus
        && !defines_penalty
        && !defines_priority
    {
        return Err(invalid(format!(
            "relational acquisition rule {rule_id:?} must derive at least one of accept_cand/1, reject_cand/1, abstain/1, rule_bonus_bp/2, rule_penalty_bp/2, or cand_priority/2"
        )));
    }

    // Add queries for every defined output predicate so the compiler preserves them.
    if defines_accept {
        parsed.queries.push(Query {
            atom: Atom {
                predicate: ACCEPT_CAND_PRED.to_string(),
                terms: vec![Term::Variable("C".to_string())],
            },
        });
    }
    if defines_reject {
        parsed.queries.push(Query {
            atom: Atom {
                predicate: REJECT_CAND_PRED.to_string(),
                terms: vec![Term::Variable("C".to_string())],
            },
        });
    }
    if defines_abstain {
        parsed.queries.push(Query {
            atom: Atom {
                predicate: ABSTAIN_PRED.to_string(),
                terms: vec![Term::Variable("A".to_string())],
            },
        });
    }
    if defines_bonus {
        parsed.queries.push(Query {
            atom: Atom {
                predicate: RULE_BONUS_BP_PRED.to_string(),
                terms: vec![
                    Term::Variable("C".to_string()),
                    Term::Variable("B".to_string()),
                ],
            },
        });
    }
    if defines_penalty {
        parsed.queries.push(Query {
            atom: Atom {
                predicate: RULE_PENALTY_BP_PRED.to_string(),
                terms: vec![
                    Term::Variable("C".to_string()),
                    Term::Variable("P".to_string()),
                ],
            },
        });
    }
    if defines_priority {
        parsed.queries.push(Query {
            atom: Atom {
                predicate: CAND_PRIORITY_PRED.to_string(),
                terms: vec![
                    Term::Variable("C".to_string()),
                    Term::Variable("S".to_string()),
                ],
            },
        });
    }

    let program = LogicProgram::compile_program(parsed)?;
    let edb_relations: BTreeSet<String> = program
        .schemas()
        .keys()
        .filter(|name| !derived_preds.contains(name.as_str()) && !name.starts_with("__xlog_query_"))
        .cloned()
        .collect();

    Ok(CompiledAcquisitionRule {
        program,
        defines_accept,
        defines_reject,
        defines_abstain,
        defines_bonus,
        defines_penalty,
        defines_priority,
        edb_relations,
        output_clauses,
    })
}

/// Validate a new acquisition rule against existing rules (uniqueness, DAG parents, Datalog compile).
pub(super) fn validate_new_acquisition_rule(
    existing: &[RelationalAcquisitionRule],
    rule_id: &str,
    source: &str,
    parent_rule_ids: Vec<String>,
    abstain_margin: f64,
) -> Result<RelationalAcquisitionRule> {
    if rule_id.trim().is_empty()
        || rule_id.starts_with(RESERVED_PREFIX)
        || rule_id == BUILTIN_INITIAL_ACQUISITION_RULE
    {
        return Err(invalid(format!(
            "invalid relational acquisition rule_id {rule_id:?}"
        )));
    }
    if existing.iter().any(|r| r.rule_id == rule_id) {
        return Err(invalid(format!(
            "relational acquisition rule {rule_id:?} is already registered"
        )));
    }
    let mut seen_parents = BTreeSet::new();
    for parent in &parent_rule_ids {
        if parent == rule_id {
            return Err(invalid(format!(
                "relational acquisition rule {rule_id:?} cannot list itself as a parent"
            )));
        }
        if !seen_parents.insert(parent.as_str()) {
            return Err(invalid(format!(
                "relational acquisition rule {rule_id:?} lists duplicate parent {parent:?}"
            )));
        }
        if parent != BUILTIN_INITIAL_ACQUISITION_RULE
            && !existing.iter().any(|r| r.rule_id == *parent)
        {
            return Err(invalid(format!(
                "relational acquisition rule {rule_id:?} references unknown parent {parent:?}"
            )));
        }
    }
    let _ = compile_acquisition_rule_source(rule_id, source)?;
    let digest = RelationalAcquisitionRule::compute_digest(
        rule_id,
        source,
        &parent_rule_ids,
        abstain_margin,
    )?;
    let candidate = RelationalAcquisitionRule {
        rule_id: rule_id.to_owned(),
        source: source.to_owned(),
        parent_rule_ids,
        abstain_margin,
        active: true,
        digest,
    };
    let mut trial = existing.to_vec();
    trial.push(candidate.clone());
    validate_acquisition_rule_registry(&trial)?;
    Ok(candidate)
}

/// Validate an entire acquisition rule registry on restore (digests, acyclic parent DAG, Datalog).
pub(super) fn validate_acquisition_rule_registry(
    rules: &[RelationalAcquisitionRule],
) -> Result<()> {
    let mut id_to_idx = HashMap::with_capacity(rules.len());
    for (idx, rule) in rules.iter().enumerate() {
        if id_to_idx.insert(rule.rule_id.as_str(), idx).is_some() {
            return Err(invalid(format!(
                "duplicate relational acquisition rule {:?}",
                rule.rule_id
            )));
        }
        let expected = RelationalAcquisitionRule::compute_digest(
            &rule.rule_id,
            &rule.source,
            &rule.parent_rule_ids,
            rule.abstain_margin,
        )?;
        if rule.digest != expected {
            return Err(invalid(format!(
                "relational acquisition rule {:?} digest mismatch",
                rule.rule_id
            )));
        }
        let _ = compile_acquisition_rule_source(&rule.rule_id, &rule.source)?;
    }

    // DFS cycle check across parent_rule_ids (ignoring built-in root "A0").
    let mut direct_parents: Vec<Vec<usize>> = Vec::with_capacity(rules.len());
    for rule in rules {
        let mut parents = Vec::new();
        for p in &rule.parent_rule_ids {
            if p == BUILTIN_INITIAL_ACQUISITION_RULE {
                continue;
            }
            let &p_idx = id_to_idx.get(p.as_str()).ok_or_else(|| {
                invalid(format!(
                    "relational acquisition rule {:?} references unknown parent {:?}",
                    rule.rule_id, p
                ))
            })?;
            parents.push(p_idx);
        }
        direct_parents.push(parents);
    }
    let mut state = vec![0u8; rules.len()];
    fn dfs(
        u: usize,
        direct_parents: &[Vec<usize>],
        state: &mut [u8],
        rules: &[RelationalAcquisitionRule],
    ) -> Result<()> {
        state[u] = 1;
        for &p in &direct_parents[u] {
            if state[p] == 1 {
                return Err(invalid(format!(
                    "cyclic parent_rule_ids in relational acquisition rule {:?}",
                    rules[u].rule_id
                )));
            }
            if state[p] == 0 {
                dfs(p, direct_parents, state, rules)?;
            }
        }
        state[u] = 2;
        Ok(())
    }
    for i in 0..rules.len() {
        if state[i] == 0 {
            dfs(i, &direct_parents, &mut state, rules)?;
        }
    }
    Ok(())
}

/// True iff `disabled_id` equals `target_rule_id` or lies in its transitive `parent_rule_ids`.
pub(super) fn acquisition_rule_affected_by_disable(
    rules: &[RelationalAcquisitionRule],
    target_rule_id: &str,
    disabled_id: &str,
) -> bool {
    if target_rule_id == disabled_id {
        return true;
    }
    let by_id: HashMap<&str, &RelationalAcquisitionRule> =
        rules.iter().map(|r| (r.rule_id.as_str(), r)).collect();
    let mut stack = vec![target_rule_id];
    let mut visited = BTreeSet::new();
    while let Some(curr) = stack.pop() {
        if !visited.insert(curr) {
            continue;
        }
        if let Some(rule) = by_id.get(curr) {
            for parent in &rule.parent_rule_ids {
                if parent == disabled_id {
                    return true;
                }
                stack.push(parent.as_str());
            }
        }
    }
    false
}

/// Pure-CPU selection & additive-ranking reducer shared by `"A0"`, enabled rules, and disabled ablation.
#[derive(Clone, Debug, Default)]
pub(super) struct DerivedAcquisitionOutputs {
    pub defines_accept: bool,
    pub accept_ids: BTreeSet<u64>,
    pub reject_ids: BTreeSet<u64>,
    pub explicit_abstain: bool,
    pub bonus_bp: Vec<(u64, i128)>,
    pub penalty_bp: Vec<(u64, i128)>,
    pub priority: BTreeMap<u64, i128>,
    pub gain_bp: BTreeMap<u64, i128>,
    pub cost_bp: BTreeMap<u64, i128>,
}

impl DerivedAcquisitionOutputs {
    pub(super) fn suppressed_call_count(&self) -> usize {
        let count = self.accept_ids.len()
            + self.reject_ids.len()
            + usize::from(self.explicit_abstain)
            + self.bonus_bp.len()
            + self.penalty_bp.len()
            + self.priority.len();
        count.max(1)
    }
}

pub(super) fn reduce_acquisition_decision(
    rule_id: &str,
    digest: String,
    abstain_margin: f64,
    all_candidates: &BTreeSet<u64>,
    editor_scores: Option<&BTreeMap<u64, f64>>,
    derived: &DerivedAcquisitionOutputs,
    apply_rule_effects: bool,
    disabled_calls: usize,
    provenance: Vec<RelationalRuleProvenance>,
) -> Result<RelationalAcquisitionEvaluation> {
    if let Some(scores) = editor_scores {
        for (&cid, &score) in scores {
            if !score.is_finite() {
                return Err(invalid(format!(
                    "editor_scores[{cid}] must be finite, got {score}"
                )));
            }
        }
    }

    let accepted_set: BTreeSet<u64> = if !apply_rule_effects {
        all_candidates.clone()
    } else if derived.defines_accept {
        derived
            .accept_ids
            .difference(&derived.reject_ids)
            .copied()
            .collect()
    } else {
        all_candidates
            .difference(&derived.reject_ids)
            .copied()
            .collect()
    };

    let mut rejected_set: BTreeSet<u64> =
        all_candidates.difference(&accepted_set).copied().collect();
    if apply_rule_effects {
        rejected_set.extend(derived.reject_ids.iter().copied());
    }

    let mut bonus_by_cand: BTreeMap<u64, i128> = BTreeMap::new();
    let mut penalty_by_cand: BTreeMap<u64, i128> = BTreeMap::new();
    if apply_rule_effects {
        for &(cid, bp) in &derived.bonus_bp {
            *bonus_by_cand.entry(cid).or_insert(0) += bp;
        }
        for &(cid, bp) in &derived.penalty_bp {
            *penalty_by_cand.entry(cid).or_insert(0) += bp;
        }
    }

    let has_additive_signal = editor_scores.is_some()
        || (apply_rule_effects && (!bonus_by_cand.is_empty() || !penalty_by_cand.is_empty()));

    let mut candidate_scores = BTreeMap::new();
    for &cid in all_candidates {
        let score = if has_additive_signal {
            let base = editor_scores
                .and_then(|m| m.get(&cid).copied())
                .unwrap_or(0.0);
            let bonus = bonus_by_cand.get(&cid).copied().unwrap_or(0) as f64 / BP_SCALE;
            let penalty = penalty_by_cand.get(&cid).copied().unwrap_or(0) as f64 / BP_SCALE;
            base + bonus - penalty
        } else if apply_rule_effects && derived.priority.contains_key(&cid) {
            derived.priority[&cid] as f64
        } else if derived.gain_bp.contains_key(&cid) || derived.cost_bp.contains_key(&cid) {
            let g = derived.gain_bp.get(&cid).copied().unwrap_or(0);
            let c = derived.cost_bp.get(&cid).copied().unwrap_or(0);
            (g - c) as f64 / BP_SCALE
        } else {
            0.0
        };
        candidate_scores.insert(cid, score);
    }

    let explicit_abstain = apply_rule_effects && derived.explicit_abstain;
    let effective_margin = if apply_rule_effects {
        abstain_margin
    } else {
        0.0
    };

    let best = accepted_set.iter().copied().max_by(|&a, &b| {
        let sa = candidate_scores.get(&a).copied().unwrap_or(0.0);
        let sb = candidate_scores.get(&b).copied().unwrap_or(0.0);
        sa.total_cmp(&sb).then_with(|| b.cmp(&a))
    });

    let (selected_candidate_id, abstained) = match best {
        None => (None, true),
        Some(_) if explicit_abstain => (None, true),
        Some(best_id) => {
            let best_score = candidate_scores.get(&best_id).copied().unwrap_or(0.0);
            if effective_margin > 0.0 && best_score <= effective_margin {
                (None, true)
            } else {
                (Some(best_id), false)
            }
        }
    };

    Ok(RelationalAcquisitionEvaluation {
        rule_invoked: rule_id.to_owned(),
        invoked_acquisition_rule_id: rule_id.to_owned(),
        digest,
        selected_candidate_id,
        abstained,
        accepted_ids: accepted_set.into_iter().collect(),
        rejected_ids: rejected_set.into_iter().collect(),
        candidate_scores,
        disabled_calls,
        provenance,
    })
}

fn upload_scene_relation_data(
    provider: &CudaKernelProvider,
    rel_name: &str,
    data: &SceneRelationData,
    schema: &xlog_core::Schema,
) -> Result<CudaBuffer> {
    match data {
        SceneRelationData::Rows(rows) => pack_rows_for_schema(provider, rel_name, rows, schema),
        SceneRelationData::Dlpack(cell) => {
            let tensors = cell
                .lock()
                .map_err(|_| invalid("acquisition facts DLPack lock poisoned"))?
                .take()
                .ok_or_else(|| {
                    invalid(format!(
                        "acquisition facts DLPack relation {rel_name:?} was already consumed"
                    ))
                })?;
            if tensors.len() != schema.arity() {
                return Err(invalid(format!(
                    "acquisition facts DLPack relation {rel_name:?} has {} columns, expected {}",
                    tensors.len(),
                    schema.arity()
                )));
            }
            provider.from_dlpack_tensors_with_schema(schema.clone(), tensors)
        }
    }
}

fn extract_host_candidates_and_bp(
    candidate_facts: &SceneFacts,
    editor_scores: Option<&BTreeMap<u64, f64>>,
    all_candidates: &mut BTreeSet<u64>,
    gain_bp: &mut BTreeMap<u64, i128>,
    cost_bp: &mut BTreeMap<u64, i128>,
) {
    if let Some(scores) = editor_scores {
        all_candidates.extend(scores.keys().copied());
    }
    if let Some(SceneRelationData::Rows(rows)) = candidate_facts.relations.get(CAND_PRED) {
        for r in rows {
            if let Some(&v) = r.first() {
                if let Ok(id) = u64::try_from(v) {
                    all_candidates.insert(id);
                }
            }
        }
    }
    if let Some(SceneRelationData::Rows(rows)) = candidate_facts.relations.get(CAND_GAIN_BP_PRED) {
        for r in rows {
            if r.len() >= 2 {
                if let Ok(id) = u64::try_from(r[0]) {
                    all_candidates.insert(id);
                    gain_bp.insert(id, r[1]);
                }
            }
        }
    }
    if let Some(SceneRelationData::Rows(rows)) = candidate_facts.relations.get(CAND_COST_BP_PRED) {
        for r in rows {
            if r.len() >= 2 {
                if let Ok(id) = u64::try_from(r[0]) {
                    all_candidates.insert(id);
                    cost_bp.insert(id, r[1]);
                }
            }
        }
    }
}

/// Evaluate an immutable acquisition rule (`"A0"` or registered [`RelationalAcquisitionRule`])
/// on GPU against `candidate_facts`, optional `history_facts`, optional `editor_scores`, and
/// optional `disabled_definition`.
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_acquisition_rule_on_gpu(
    device: usize,
    memory_budget_bytes: u64,
    rules: &[RelationalAcquisitionRule],
    rule_id: &str,
    candidate_facts: &SceneFacts,
    history_facts: Option<&SceneFacts>,
    editor_scores: Option<&BTreeMap<u64, f64>>,
    disabled_definition: Option<&str>,
) -> Result<RelationalAcquisitionEvaluation> {
    let mut all_candidates = BTreeSet::new();
    let mut derived = DerivedAcquisitionOutputs::default();
    extract_host_candidates_and_bp(
        candidate_facts,
        editor_scores,
        &mut all_candidates,
        &mut derived.gain_bp,
        &mut derived.cost_bp,
    );

    let registered = rules.iter().find(|r| r.rule_id == rule_id);
    if registered.is_none() {
        if rule_id == BUILTIN_INITIAL_ACQUISITION_RULE {
            let disabled_calls =
                usize::from(disabled_definition == Some(BUILTIN_INITIAL_ACQUISITION_RULE));
            return reduce_acquisition_decision(
                BUILTIN_INITIAL_ACQUISITION_RULE,
                builtin_a0_digest()?,
                0.0,
                &all_candidates,
                editor_scores,
                &derived,
                false,
                disabled_calls,
                Vec::new(),
            );
        }
        return Err(invalid(format!(
            "unknown relational acquisition rule {rule_id:?}"
        )));
    }
    let rule = registered.expect("checked is_some");

    let compiled = compile_acquisition_rule_source(&rule.rule_id, &rule.source)?;
    derived.defines_accept = compiled.defines_accept;

    let provider = Arc::new(
        CudaProviderBuilder::new(device, MemoryBudget::with_limit(memory_budget_bytes)).build()?,
    );
    let mut store = RelationStore::new(Arc::clone(&provider));
    for edb_name in &compiled.edb_relations {
        let schema = compiled
            .program
            .schemas()
            .get(edb_name)
            .ok_or_else(|| invalid(format!("missing schema for relation {edb_name:?}")))?;
        let data = candidate_facts
            .relations
            .get(edb_name)
            .or_else(|| history_facts.and_then(|h| h.relations.get(edb_name)));
        let buf = match data {
            Some(d) => upload_scene_relation_data(&provider, edb_name, d, schema)?,
            None => provider.create_empty_buffer(schema.clone())?,
        };
        store.put(edb_name, buf);
    }

    let (_, mat_store) = compiled.program.evaluate_with_relation_store_and_cache(
        Arc::clone(&provider),
        &store,
        false,
    )?;
    let out_store = mat_store.as_relation_store();

    // Also pull GPU-resident cand / cand_gain_bp / cand_cost_bp if they came in via DLPack.
    if let Some(buf) = out_store.get(CAND_PRED) {
        if let Some(rows) = download_relation_rows(&provider, buf)? {
            for r in rows {
                if let Some(&v) = r.first() {
                    if let Ok(id) = u64::try_from(v) {
                        all_candidates.insert(id);
                    }
                }
            }
        }
    }
    if let Some(buf) = out_store.get(CAND_GAIN_BP_PRED) {
        if let Some(rows) = download_relation_rows(&provider, buf)? {
            for r in rows {
                if r.len() >= 2 {
                    if let Ok(id) = u64::try_from(r[0]) {
                        all_candidates.insert(id);
                        derived.gain_bp.insert(id, r[1]);
                    }
                }
            }
        }
    }
    if let Some(buf) = out_store.get(CAND_COST_BP_PRED) {
        if let Some(rows) = download_relation_rows(&provider, buf)? {
            for r in rows {
                if r.len() >= 2 {
                    if let Ok(id) = u64::try_from(r[0]) {
                        all_candidates.insert(id);
                        derived.cost_bp.insert(id, r[1]);
                    }
                }
            }
        }
    }

    if compiled.defines_accept {
        if let Some(buf) = out_store.get(ACCEPT_CAND_PRED) {
            if let Some(rows) = download_relation_rows(&provider, buf)? {
                for r in rows {
                    if let Some(&v) = r.first() {
                        if let Ok(id) = u64::try_from(v) {
                            all_candidates.insert(id);
                            derived.accept_ids.insert(id);
                        }
                    }
                }
            }
        }
    }
    if compiled.defines_reject {
        if let Some(buf) = out_store.get(REJECT_CAND_PRED) {
            if let Some(rows) = download_relation_rows(&provider, buf)? {
                for r in rows {
                    if let Some(&v) = r.first() {
                        if let Ok(id) = u64::try_from(v) {
                            all_candidates.insert(id);
                            derived.reject_ids.insert(id);
                        }
                    }
                }
            }
        }
    }
    if compiled.defines_abstain {
        if let Some(buf) = out_store.get(ABSTAIN_PRED) {
            if let Some(rows) = download_relation_rows(&provider, buf)? {
                derived.explicit_abstain = !rows.is_empty();
            }
        }
    }
    if compiled.defines_bonus {
        if let Some(buf) = out_store.get(RULE_BONUS_BP_PRED) {
            if let Some(rows) = download_relation_rows(&provider, buf)? {
                for r in rows {
                    if r.len() >= 2 {
                        if let Ok(id) = u64::try_from(r[0]) {
                            all_candidates.insert(id);
                            derived.bonus_bp.push((id, r[1]));
                        }
                    }
                }
            }
        }
    }
    if compiled.defines_penalty {
        if let Some(buf) = out_store.get(RULE_PENALTY_BP_PRED) {
            if let Some(rows) = download_relation_rows(&provider, buf)? {
                for r in rows {
                    if r.len() >= 2 {
                        if let Ok(id) = u64::try_from(r[0]) {
                            all_candidates.insert(id);
                            derived.penalty_bp.push((id, r[1]));
                        }
                    }
                }
            }
        }
    }
    if compiled.defines_priority {
        if let Some(buf) = out_store.get(CAND_PRIORITY_PRED) {
            if let Some(rows) = download_relation_rows(&provider, buf)? {
                for r in rows {
                    if r.len() >= 2 {
                        if let Ok(id) = u64::try_from(r[0]) {
                            all_candidates.insert(id);
                            derived.priority.insert(id, r[1]);
                        }
                    }
                }
            }
        }
    }

    let is_disabled = !rule.active
        || disabled_definition
            .is_some_and(|d| acquisition_rule_affected_by_disable(rules, &rule.rule_id, d));

    if is_disabled {
        let disabled_calls = derived.suppressed_call_count();
        return reduce_acquisition_decision(
            &rule.rule_id,
            rule.digest.clone(),
            rule.abstain_margin,
            &all_candidates,
            editor_scores,
            &derived,
            false,
            disabled_calls,
            Vec::new(),
        );
    }

    // Build grounded proof traces from the materialized GPU Datalog store.
    let mut downloaded_rows: BTreeMap<String, Vec<Vec<i128>>> = BTreeMap::new();
    for clauses in compiled.output_clauses.values() {
        for clause in clauses {
            for atom in clause
                .positive_atoms
                .iter()
                .chain(clause.negative_atoms.iter())
            {
                let rel = &atom.runtime_predicate;
                if downloaded_rows.contains_key(rel) {
                    continue;
                }
                if let Some(buf) = out_store.get(rel) {
                    if let Some(rows) = download_relation_rows(&provider, buf)? {
                        downloaded_rows.insert(rel.clone(), rows);
                    }
                } else {
                    downloaded_rows.insert(rel.clone(), Vec::new());
                }
            }
        }
    }

    let mut provenance = Vec::new();
    let mut trace_outputs: Vec<(&str, Vec<u64>)> = Vec::new();
    if !derived.accept_ids.is_empty() {
        trace_outputs.push((
            ACCEPT_CAND_PRED,
            derived.accept_ids.iter().copied().collect(),
        ));
    }
    if !derived.reject_ids.is_empty() {
        trace_outputs.push((
            REJECT_CAND_PRED,
            derived.reject_ids.iter().copied().collect(),
        ));
    }
    if derived.explicit_abstain {
        trace_outputs.push((ABSTAIN_PRED, vec![1]));
    }
    if !derived.bonus_bp.is_empty() {
        let ids: Vec<u64> = derived
            .bonus_bp
            .iter()
            .map(|&(id, _)| id)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        trace_outputs.push((RULE_BONUS_BP_PRED, ids));
    }
    if !derived.penalty_bp.is_empty() {
        let ids: Vec<u64> = derived
            .penalty_bp
            .iter()
            .map(|&(id, _)| id)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        trace_outputs.push((RULE_PENALTY_BP_PRED, ids));
    }
    for (pred_name, obj_ids) in trace_outputs {
        let clauses = compiled
            .output_clauses
            .get(pred_name)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let traces = extract_rule_proof_traces(clauses, &obj_ids, &[], &downloaded_rows);
        provenance.push(RelationalRuleProvenance {
            rule_id: format!("{}::{pred_name}", rule.rule_id),
            digest: rule.digest.clone(),
            role_slot: 0,
            kind: RelationalDefinitionKind::Role,
            confidence_bp: DEFAULT_CONFIDENCE_BP,
            proof_count: obj_ids.len(),
            object_ids: obj_ids,
            proof_traces: traces,
        });
    }

    reduce_acquisition_decision(
        &rule.rule_id,
        rule.digest.clone(),
        rule.abstain_margin,
        &all_candidates,
        editor_scores,
        &derived,
        true,
        0,
        provenance,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ast_predicate_hash_is_deterministic_and_extracts_datalog_ast_facts() {
        let h1 = ast_predicate_hash("obj_color");
        let h2 = ast_predicate_hash("obj_color");
        let h3 = ast_predicate_hash("adjacent");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);

        let src = concat!(
            "pred obj_color(u64, u64).\n",
            "pred adjacent(u64, u64).\n",
            "pred blocked(u64).\n",
            "pred fires(u64).\n",
            "fires(B) :- obj_color(A, 2), adjacent(A, B), not blocked(B).\n",
        );
        let facts = extract_datalog_edit_ast_facts(
            src,
            EDIT_KIND_RELATIONAL_DEFINITION,
            Some(RelationalDefinitionKind::Role.code()),
            Some(3),
            &["parent_r0".to_string()],
        )
        .unwrap();
        assert_eq!(facts.edit_kind, EDIT_KIND_RELATIONAL_DEFINITION);
        assert_eq!(facts.def_kind, Some(0));
        assert_eq!(facts.head_arity, Some(1));
        assert_eq!(facts.rule_count, 1);
        assert_eq!(facts.body_atom_count, 3);
        assert_eq!(facts.role_slot, Some(3));
        assert_eq!(facts.parent_count, 1);
        assert!(facts.uses_join_var);
        assert!(facts.uses_negation);
        assert!(facts
            .uses_pred_hashes
            .contains(&ast_predicate_hash("obj_color")));
        assert!(facts
            .uses_pred_hashes
            .contains(&ast_predicate_hash("adjacent")));
        assert!(facts
            .uses_pred_hashes
            .contains(&ast_predicate_hash("blocked")));
        assert!(facts
            .uses_pred_hashes
            .contains(&ast_predicate_hash("parent_r0")));
        assert!(facts
            .derives_pred_hashes
            .contains(&ast_predicate_hash("fires")));

        // Unary single-atom rule without join variable or negation.
        let simple = extract_datalog_edit_ast_facts(
            "pred tag(u64).\nfires(X) :- tag(X).",
            EDIT_KIND_RELATIONAL_DEFINITION,
            Some(RelationalDefinitionKind::Role.code()),
            Some(0),
            &[],
        )
        .unwrap();
        assert!(!simple.uses_join_var);
        assert!(!simple.uses_negation);
        assert_eq!(simple.body_atom_count, 1);

        // Effect definition exposes def_kind=2, head_arity=3, and derives_pred_hash.
        let effect_facts = extract_datalog_edit_ast_facts(
            concat!(
                "pred cell_tag(u64, u64).\n",
                "pred relational_route(u64, u64, u64).\n",
                "pred relational_value(u64, u64, u64).\n",
                "relational_route(Dst, Src, 8000) :- cell_tag(Src, 1), Dst is Src + 1.\n",
                "relational_value(Src, 3, 7000) :- cell_tag(Src, 1).\n",
            ),
            EDIT_KIND_RELATIONAL_DEFINITION,
            Some(RelationalDefinitionKind::Effect.code()),
            None,
            &[],
        )
        .unwrap();
        assert_eq!(effect_facts.def_kind, Some(2));
        assert_eq!(effect_facts.head_arity, Some(3));
        assert!(effect_facts
            .derives_pred_hashes
            .contains(&ast_predicate_hash("relational_route")));
        assert!(effect_facts
            .derives_pred_hashes
            .contains(&ast_predicate_hash("relational_value")));
        let rows = effect_facts.to_relation_rows();
        assert_eq!(rows["def_kind"], vec![vec![1, 2]]);
        assert_eq!(rows["head_arity"], vec![vec![1, 3]]);
    }

    #[test]
    fn compiles_datalog_language_constraint_and_rejects_malformed() {
        let ok = compile_datalog_constraint(
            "require_join",
            "reject_edit(E) :- edit_id(E), edit_kind(E, 2), not uses_join_var(E).",
        );
        assert!(ok.is_ok());

        let pred_hash = ast_predicate_hash("forbidden_pred");
        let ok_hash = compile_datalog_constraint(
            "forbid_pred",
            &format!("reject_edit(E) :- uses_pred_hash(E, {pred_hash})."),
        );
        assert!(ok_hash.is_ok());

        let value_hash = ast_predicate_hash("relational_value");
        let ok_effect_guard = compile_datalog_constraint(
            "forbid_raw_relational_value",
            &format!(
                "reject_edit(E) :- edit_kind(E, 2), def_kind(E, 2), derives_pred_hash(E, {value_hash})."
            ),
        );
        assert!(ok_effect_guard.is_ok());

        // Missing reject_edit/1 fails closed.
        assert!(compile_datalog_constraint("bad1", "other(E) :- edit_id(E).").is_err());
        // Empty constraint_id fails closed.
        assert!(compile_datalog_constraint("", "reject_edit(E) :- edit_id(E).").is_err());
        // Syntax error fails closed.
        assert!(compile_datalog_constraint("bad2", "reject_edit(E) :::").is_err());
    }

    #[test]
    fn acquisition_rule_dag_validates_a0_chain_and_cascades_disable() {
        let a1 = validate_new_acquisition_rule(
            &[],
            "A1",
            "pred cand(u64).\npred cand_gain_bp(u64, u64).\nrule_bonus_bp(C, 500) :- cand(C), cand_gain_bp(C, G), G >= 100.\naccept_cand(C) :- cand(C), cand_gain_bp(C, G), G >= 100.",
            vec!["A0".to_string()],
            0.02,
        )
        .unwrap();
        let a2 = validate_new_acquisition_rule(
            &[a1.clone()],
            "A2",
            "pred cand(u64).\npred cand_kind(u64, u64).\naccept_cand(C) :- cand(C), cand_kind(C, 3).\nabstain(1) :- not accept_cand(1), not accept_cand(2).",
            vec!["A1".to_string()],
            0.0,
        )
        .unwrap();
        let rules = vec![a1.clone(), a2.clone()];
        validate_acquisition_rule_registry(&rules).unwrap();

        assert!(acquisition_rule_affected_by_disable(&rules, "A2", "A2"));
        assert!(acquisition_rule_affected_by_disable(&rules, "A2", "A1"));
        assert!(acquisition_rule_affected_by_disable(&rules, "A2", "A0"));
        assert!(!acquisition_rule_affected_by_disable(&rules, "A1", "A2"));

        // Tampered digest fails closed.
        let mut tampered = a1.clone();
        tampered.digest = "0".repeat(64);
        assert!(validate_acquisition_rule_registry(&[tampered]).is_err());

        // Cycle fails closed.
        let mut cyc1 = a1.clone();
        let mut cyc2 = a2.clone();
        cyc1.parent_rule_ids = vec!["A2".to_string()];
        cyc1.digest = RelationalAcquisitionRule::compute_digest(
            &cyc1.rule_id,
            &cyc1.source,
            &cyc1.parent_rule_ids,
            cyc1.abstain_margin,
        )
        .unwrap();
        cyc2.parent_rule_ids = vec!["A1".to_string()];
        cyc2.digest = RelationalAcquisitionRule::compute_digest(
            &cyc2.rule_id,
            &cyc2.source,
            &cyc2.parent_rule_ids,
            cyc2.abstain_margin,
        )
        .unwrap();
        assert!(validate_acquisition_rule_registry(&[cyc1, cyc2]).is_err());
    }

    #[test]
    fn additive_scoring_abstain_margin_and_disabled_parity_with_a0() {
        let cands = BTreeSet::from([1u64, 2u64]);
        let editor_scores = BTreeMap::from([(1u64, 0.10f64), (2u64, 0.25f64)]);

        // A0 baseline picks cand 2 (0.25 > 0.10).
        let a0 = reduce_acquisition_decision(
            BUILTIN_INITIAL_ACQUISITION_RULE,
            builtin_a0_digest().unwrap(),
            0.0,
            &cands,
            Some(&editor_scores),
            &DerivedAcquisitionOutputs::default(),
            false,
            0,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(a0.selected_candidate_id, Some(2));
        assert!(!a0.abstained);
        assert_eq!(a0.candidate_scores[&1], 0.10);
        assert_eq!(a0.candidate_scores[&2], 0.25);

        // A1 adds +3000 bp (+0.30) to cand 1 -> 0.40 > 0.25, flipping winner to cand 1.
        let derived = DerivedAcquisitionOutputs {
            defines_accept: true,
            accept_ids: BTreeSet::from([1, 2]),
            bonus_bp: vec![(1, 3000)],
            ..Default::default()
        };
        let a1_on = reduce_acquisition_decision(
            "A1",
            "d1".to_string(),
            0.05,
            &cands,
            Some(&editor_scores),
            &derived,
            true,
            0,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(a1_on.selected_candidate_id, Some(1));
        assert!(!a1_on.abstained);
        assert!((a1_on.candidate_scores[&1] - 0.40).abs() < 1e-12);
        assert_eq!(a1_on.invoked_acquisition_rule_id, "A1");

        // Disabling A1 restores exact parity with A0 (cand 2 wins with 0.25, disabled_calls > 0).
        let a1_off = reduce_acquisition_decision(
            "A1",
            "d1".to_string(),
            0.05,
            &cands,
            Some(&editor_scores),
            &derived,
            false,
            derived.suppressed_call_count(),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(a1_off.selected_candidate_id, a0.selected_candidate_id);
        assert_eq!(a1_off.candidate_scores, a0.candidate_scores);
        assert_eq!(a1_off.abstained, a0.abstained);
        assert!(a1_off.disabled_calls > 0);
        assert_eq!(a1_off.invoked_acquisition_rule_id, "A1");

        // High abstain_margin > best_score (0.50 > 0.40) triggers symmetric ABSTAIN.
        let a1_abstain = reduce_acquisition_decision(
            "A1",
            "d1".to_string(),
            0.50,
            &cands,
            Some(&editor_scores),
            &derived,
            true,
            0,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(a1_abstain.selected_candidate_id, None);
        assert!(a1_abstain.abstained);
    }
}
