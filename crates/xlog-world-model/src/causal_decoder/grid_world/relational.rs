//! Native GPU Datalog/DRed relational definitions owned by `NativeGridWorldModel`.
//!
//! Compiles versioned [`RelationalDefinition`] entries into one stratified XLOG
//! [`LogicProgram`], executes them on GPU via [`LogicSessionRuntime`] and
//! GPU-native Delete-and-Rederive (DRed), projects derived `(Obj, Patch)` tuples
//! strictly locally into `[1024, action_role_width]` (CLS token row 0 stays zero),
//! and exposes structured [`RelationalRuleProvenance`] plus unified
//! `disabled_definition` / [`DisabledScope`] ablation.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use xlog_core::{MemoryBudget, Result, ScalarType, Schema};
use xlog_cuda::tensor::{GRID_CELLS, GRID_COLORS, GRID_SIDE, GRID_TOKENS};
use xlog_cuda::{CudaBuffer, CudaKernelProvider, CudaProviderBuilder, DlpackManagedTensor};
use xlog_gpu::logic::{LogicDeltaReport, LogicProgram, LogicSessionRuntime};
use xlog_logic::ast::{Atom, BodyLiteral, PredColumn, PredDecl, Program, Rule, Term, TypeRef};
use xlog_runtime::RelationDelta;

use super::super::grid::GridAction;
use super::edits::spatial_digest;
use super::{encoding, invalid, GridWorldFrame};

/// Number of spatial 2-by-2 patches on the 64-by-64 grid (tokens `1..=1024`).
pub const GRID_PATCHES: usize = GRID_TOKENS - 1;

/// Default Bayesian reliability weight in basis points (`0.80`).
pub const DEFAULT_CONFIDENCE_BP: u32 = 8_000;
/// Maximum Bayesian reliability weight in basis points (`1.00`).
pub const MAX_CONFIDENCE_BP: u32 = 10_000;

const RULE_ENABLED_PRED: &str = "__xlog_rule_enabled";
const OBJ_PATCH_PRED: &str = "obj_patch";
pub(super) const SELECTED_ACTION_PRED: &str = "selected_action";
pub(super) const SELECTED_CLICK_PRED: &str = "selected_click";
pub(super) const CELL_PRED: &str = "cell";
const RESERVED_PREFIX: &str = "__xlog_";

pub(super) const RELATIONAL_ROUTE_PRED: &str = "relational_route";
pub(super) const RELATIONAL_VALUE_PRED: &str = "relational_value";
pub(super) const HAZARD_FLAG_PRED: &str = "hazard_flag";
pub(super) const SUBGOAL_SATISFIED_PRED: &str = "subgoal_satisfied";

/// Project a grid cell index `cell` (`0..4096`) directly into its 2-by-2 patch index (`0..1024`).
pub(super) fn cell_to_patch(cell: u64) -> Result<u64> {
    if cell >= GRID_CELLS as u64 {
        return Err(invalid(format!(
            "direct role cell index {cell} out of range 0..{GRID_CELLS} (supply obj_patch for non-cell object IDs)"
        )));
    }
    let y = cell / (GRID_SIDE as u64);
    let x = cell % (GRID_SIDE as u64);
    Ok((y / 2) * ((GRID_SIDE / 2) as u64) + (x / 2))
}

/// Resolve `(entity, patch)` pairs for a `Role` definition: use `obj_patch` tuples when the caller
/// supplied `obj_patch` in `scene_facts`, or project derived cell indices `0..4096` directly.
pub(super) fn resolve_role_patch_pairs(
    obj_ids: &[u64],
    obj_patch_pairs: Vec<(u64, u64)>,
    caller_supplied_obj_patch: bool,
) -> Result<Vec<(u64, u64)>> {
    if caller_supplied_obj_patch {
        return Ok(obj_patch_pairs);
    }
    let mut direct = Vec::with_capacity(obj_ids.len());
    for &cell in obj_ids {
        direct.push((cell, cell_to_patch(cell)?));
    }
    Ok(direct)
}

fn default_true() -> bool {
    true
}

fn default_confidence_bp() -> u32 {
    DEFAULT_CONFIDENCE_BP
}

fn is_default_confidence_bp(value: &u32) -> bool {
    *value == DEFAULT_CONFIDENCE_BP
}

pub(super) fn validate_confidence_bp(confidence_bp: u32) -> Result<()> {
    if confidence_bp > MAX_CONFIDENCE_BP {
        return Err(invalid(format!(
            "confidence_bp {confidence_bp} out of range 0..={MAX_CONFIDENCE_BP}"
        )));
    }
    Ok(())
}

/// Semantic category of a versioned [`RelationalDefinition`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationalDefinitionKind {
    /// Unary object-role rule projected into `action_role_features` via `obj_patch`.
    #[default]
    Role,
    /// Multi-arity (`1..=4`) derived predicate exported as `rule_id(...)` for composition.
    Predicate,
    /// Universal transition rule deriving `relational_route(Dst, Src, WeightBp)` and/or
    /// `relational_value(Dst, Val, WeightBp)` sparse COO predicates.
    Effect,
    /// Action-hazard rule deriving `hazard_flag(Act, RiskBp)`.
    Hazard,
    /// Subgoal-satisfaction rule deriving `subgoal_satisfied(GoalId, ScoreBp)`.
    Subgoal,
}

impl RelationalDefinitionKind {
    /// Parse a user-supplied definition kind string.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim() {
            "role" => Ok(Self::Role),
            "predicate" => Ok(Self::Predicate),
            "effect" => Ok(Self::Effect),
            "hazard" => Ok(Self::Hazard),
            "subgoal" => Ok(Self::Subgoal),
            other => Err(invalid(format!(
                "relational definition kind must be 'role', 'predicate', 'effect', 'hazard', or 'subgoal', got {other:?}"
            ))),
        }
    }

    /// Canonical lowercase string name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Role => "role",
            Self::Predicate => "predicate",
            Self::Effect => "effect",
            Self::Hazard => "hazard",
            Self::Subgoal => "subgoal",
        }
    }

    /// Canonical integer code for meta-Datalog AST fact `def_kind(EditId, Code)`.
    pub const fn code(self) -> u64 {
        match self {
            Self::Role => 0,
            Self::Predicate => 1,
            Self::Effect => 2,
            Self::Hazard => 3,
            Self::Subgoal => 4,
        }
    }

    /// True when this definition is the default `Role` kind.
    pub fn is_role(&self) -> bool {
        *self == Self::Role
    }
}

/// One versioned Datalog definition persisted inside `NativeGridWorldModel` snapshots.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationalDefinition {
    /// Unique stable identifier of this relational definition.
    pub rule_id: String,
    /// Stratified Datalog source fragment validated by `xlog-logic`.
    pub source: String,
    /// Target channel inside `0..action_role_width` for `Role` definitions (`0` for non-`Role`).
    #[serde(default)]
    pub role_slot: usize,
    /// Ordered predecessor rule IDs whose retraction cascades to this definition.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parent_rule_ids: Vec<String>,
    /// Whether this definition is currently active in the live GPU DRed session.
    #[serde(default = "default_true")]
    pub active: bool,
    /// Semantic kind of this definition (defaults to `Role` for legacy snapshot compatibility).
    #[serde(default, skip_serializing_if = "RelationalDefinitionKind::is_role")]
    pub kind: RelationalDefinitionKind,
    /// Mutable Bayesian reliability weight in `0..=10000` (persisted outside immutable `digest`).
    #[serde(
        default = "default_confidence_bp",
        skip_serializing_if = "is_default_confidence_bp"
    )]
    pub confidence_bp: u32,
    /// Deterministic SHA-256 hex digest of the structural definition payload.
    pub digest: String,
}

impl RelationalDefinition {
    /// Compute the deterministic SHA-256 digest for a `Role` relational definition payload.
    pub fn compute_digest(
        rule_id: &str,
        source: &str,
        role_slot: usize,
        parent_rule_ids: &[String],
    ) -> Result<String> {
        Self::compute_digest_with_kind(
            rule_id,
            source,
            role_slot,
            parent_rule_ids,
            RelationalDefinitionKind::Role,
        )
    }

    /// Compute the deterministic SHA-256 digest for a typed relational definition payload.
    ///
    /// For `RelationalDefinitionKind::Role`, this produces the exact legacy digest over
    /// `(rule_id, source, role_slot, parent_rule_ids)` for snapshot backward compatibility.
    pub fn compute_digest_with_kind(
        rule_id: &str,
        source: &str,
        role_slot: usize,
        parent_rule_ids: &[String],
        kind: RelationalDefinitionKind,
    ) -> Result<String> {
        if kind == RelationalDefinitionKind::Role {
            spatial_digest(&(rule_id, source, role_slot, parent_rule_ids))
        } else {
            spatial_digest(&(rule_id, source, role_slot, parent_rule_ids, kind.as_str()))
        }
    }
}

/// One derived sparse COO relational effect produced by an active `Effect` definition.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "effect_type", rename_all = "snake_case")]
pub enum DerivedRelationalEffect {
    /// Sparse state-routing edge `dst_cell <- src_cell` (`0..4096`) with edge weight in `0..=10000`.
    RelationalRoute {
        rule_id: String,
        dst_cell: u64,
        src_cell: u64,
        weight_bp: u64,
        confidence_bp: u32,
    },
    /// Sparse discrete state assignment `dst_cell -> value` (`0..16`) with weight in `0..=10000`.
    RelationalValue {
        rule_id: String,
        dst_cell: u64,
        value: u64,
        weight_bp: u64,
        confidence_bp: u32,
    },
}

/// One derived action hazard signal produced by an active `Hazard` definition.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DerivedRelationalHazard {
    pub rule_id: String,
    pub action_id: u64,
    pub risk_bp: u64,
    pub confidence_bp: u32,
}

/// One derived subgoal satisfaction signal produced by an active `Subgoal` definition.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DerivedRelationalSubgoal {
    pub rule_id: String,
    pub goal_id: u64,
    pub score_bp: u64,
    pub confidence_bp: u32,
}

/// Telemetry returned by [`NativeGridWorldModel::set_relational_definition_weight`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RelationalWeightReport {
    /// Target rule identifier whose weight was updated.
    pub rule_id: String,
    /// Updated reliability weight in basis points (`0..=10000`).
    pub confidence_bp: u32,
    /// Effective clamped symbolic mixture weight `clamp(confidence_bp / 10000, 0.0, 0.98)`.
    pub effective_probability: f32,
}

/// Scope of `disabled_definition` causal ablation during prediction and attention KL.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisabledScope {
    /// Disable the definition in both episode-memory (`h_ep`) update and readout.
    #[default]
    All,
    /// Disable only in the episode-memory (`h_ep`) update path (`episode_state_slots > 0`).
    Memory,
    /// Disable only in the current-step readout path, keeping unablated `h_ep`.
    Readout,
}

impl DisabledScope {
    /// Parse a user-supplied scope string (`"all"`, `"memory"`, `"readout"`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim() {
            "all" => Ok(Self::All),
            "memory" => Ok(Self::Memory),
            "readout" => Ok(Self::Readout),
            other => Err(invalid(format!(
                "disabled_scope must be 'all', 'memory', or 'readout', got {other:?}"
            ))),
        }
    }

    /// Canonical lowercase string name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Memory => "memory",
            Self::Readout => "readout",
        }
    }
}

/// Caller-supplied EDB data for one scene relation.
pub enum SceneRelationData {
    /// Row-major integer tuples converted according to the relation's compiled `Schema`.
    Rows(Vec<Vec<i128>>),
    /// Column-major zero-copy CUDA DLPack tensors (consumed once on upload).
    Dlpack(Mutex<Option<Vec<DlpackManagedTensor>>>),
}

impl SceneRelationData {
    /// Wrap column-major CUDA DLPack tensors for zero-copy upload.
    pub fn from_dlpack(tensors: Vec<DlpackManagedTensor>) -> Self {
        Self::Dlpack(Mutex::new(Some(tensors)))
    }
}

/// EDB facts for one scene/action decision boundary (e.g. `obj_patch(Obj, Patch)`, `adjacent(A, B)`).
#[derive(Default)]
pub struct SceneFacts {
    /// Map from EDB predicate name to relation rows or DLPack columns.
    pub relations: BTreeMap<String, SceneRelationData>,
}

impl SceneFacts {
    /// Construct from a map of named relations.
    pub fn new(relations: BTreeMap<String, SceneRelationData>) -> Self {
        Self { relations }
    }

    /// True when no relation entries were supplied.
    pub fn is_empty(&self) -> bool {
        self.relations.is_empty()
    }
}

/// One compact grounded derivation trace for a derived object in a fired relational rule.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct RelationalProofTrace {
    /// Derived object identifier.
    pub object_id: u64,
    /// Sorted localized grid patches (`0..1024`) activated for this object.
    pub patches: Vec<u64>,
    /// Grounded supporting facts witnessing the derivation (body atoms and `obj_patch` facts).
    pub supporting_facts: Vec<String>,
}

/// Provenance summary for one fired relational definition on a single scene/action evaluation.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct RelationalRuleProvenance {
    /// Rule identifier from [`RelationalDefinition::rule_id`].
    pub rule_id: String,
    /// Deterministic SHA-256 version digest from [`RelationalDefinition::digest`].
    pub digest: String,
    /// Target channel in `0..action_role_width` (`0` for non-`Role` definitions).
    pub role_slot: usize,
    /// Semantic kind of this definition.
    #[serde(default)]
    pub kind: RelationalDefinitionKind,
    /// Reliability weight in basis points active when this rule fired.
    #[serde(default = "default_confidence_bp")]
    pub confidence_bp: u32,
    /// Sorted unique object IDs derived by this rule on the current scene.
    pub object_ids: Vec<u64>,
    /// Number of derived object/patch/effect/hazard/subgoal tuples produced by this rule.
    pub proof_count: usize,
    /// Compact grounded supporting-fact derivation traces per derived object.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub proof_traces: Vec<RelationalProofTrace>,
}

/// Telemetry returned by [`NativeGridWorldModel::set_relational_definition_active`].
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct RelationalActivationReport {
    /// Target rule identifier whose flag was updated.
    pub rule_id: String,
    /// New requested active flag on `rule_id`.
    pub active: bool,
    /// Effective active rule IDs after cascading inactive `parent_rule_ids`.
    pub effective_active_rules: Vec<String>,
    /// True when a live GPU DRed delta pass executed immediately.
    pub dred_applied: bool,
    /// Number of affected SCCs reported by DRed (`0` if session was not yet materialized).
    pub affected_sccs: usize,
    /// Number of SCCs maintained incrementally by DRed without full recomputation.
    pub incremental_sccs: usize,
    /// Number of affected SCCs that required full recomputation.
    pub recomputed_sccs: usize,
}

/// Output of evaluating the compiled relational program on one scene under a chosen enabled set.
#[derive(Clone, Debug)]
pub(super) struct RelationalSceneOutput {
    /// `[1024, action_role_width]` little-endian FP32 patch role bytes (empty when width == 0).
    pub role_bytes: Vec<u8>,
    /// Ordered rule IDs that derived at least one tuple.
    pub fired_rule_ids: Vec<String>,
    /// Length-1024 patch mask (`true` iff at least one active `Role` rule wrote to that patch).
    pub fired_patch_mask: Vec<bool>,
    /// Per-fired-rule provenance records.
    pub rule_provenance: Vec<RelationalRuleProvenance>,
    /// Derived symbolic transition effects tagged with originating definition index.
    pub derived_effects: Vec<(usize, DerivedRelationalEffect)>,
    /// Derived action hazard flags.
    pub derived_hazards: Vec<DerivedRelationalHazard>,
    /// Derived subgoal satisfaction signals.
    pub derived_subgoals: Vec<DerivedRelationalSubgoal>,
    /// Unique `(rule_idx, output_tag, tuple)` derived across all kinds for exact `disabled_calls`.
    pub derived_tuples: BTreeSet<(usize, String, Vec<i128>)>,
}

/// Combined normal + optional ablated outputs for one scene evaluation.
#[derive(Clone, Debug)]
pub(super) struct RelationalEvaluationPair {
    pub enabled: RelationalSceneOutput,
    pub ablated: Option<RelationalSceneOutput>,
    pub disabled_calls: usize,
    /// Patches whose localized role vector changed when `disabled_definition` was ablated.
    pub ablated_patch_mask: Vec<bool>,
}

/// Standard universal `Effect` output predicate category.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(super) enum EffectPredicateKind {
    RelationalRoute,
    RelationalValue,
}

impl EffectPredicateKind {
    pub(super) fn from_predicate_name(name: &str) -> Option<Self> {
        match name {
            RELATIONAL_ROUTE_PRED => Some(Self::RelationalRoute),
            RELATIONAL_VALUE_PRED => Some(Self::RelationalValue),
            _ => None,
        }
    }

    pub(super) const fn predicate_name(self) -> &'static str {
        match self {
            Self::RelationalRoute => RELATIONAL_ROUTE_PRED,
            Self::RelationalValue => RELATIONAL_VALUE_PRED,
        }
    }

    pub(super) const fn suffix(self) -> &'static str {
        match self {
            Self::RelationalRoute => "route",
            Self::RelationalValue => "value",
        }
    }

    pub(super) const fn schema_types(self) -> &'static [ScalarType] {
        match self {
            Self::RelationalRoute | Self::RelationalValue => {
                &[ScalarType::U64, ScalarType::U64, ScalarType::U64]
            }
        }
    }
}

/// Compiled output binding for one registered definition.
#[derive(Clone, Debug)]
pub(super) enum CompiledDefinitionOutput {
    Role {
        def_pred: String,
        patch_pred: String,
    },
    Predicate {
        def_pred: String,
    },
    Effect {
        effect_preds: Vec<(EffectPredicateKind, String)>,
    },
    Hazard {
        pred: String,
    },
    Subgoal {
        pred: String,
    },
}

/// Compiled body atom metadata retained for grounded runtime proof-trace extraction.
#[derive(Clone, Debug)]
pub(super) struct CompiledTraceAtom {
    pub display_predicate: String,
    pub runtime_predicate: String,
    pub terms: Vec<Term>,
}

/// Compiled target-head clause retained for grounded runtime proof-trace extraction.
#[derive(Clone, Debug)]
pub(super) struct CompiledTargetClause {
    pub head_term: Term,
    pub positive_atoms: Vec<CompiledTraceAtom>,
    pub negative_atoms: Vec<CompiledTraceAtom>,
}

/// Static action-partitioning classification for one compiled relational definition,
/// used to decide whether a multi-action menu can evaluate in a single GPU pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DefinitionMenuActionScope {
    /// Neither this definition nor any transitive predicate dependency references
    /// `selected_action` or `selected_click`.
    ActionIndependent,
    /// Every derivation of this definition's outputs requires `selected_action(action_id)`
    /// (never negated, never variable, no other action constant, no `selected_click`,
    /// no aggregation, and every output predicate is empty whenever `action_id` is absent).
    SingleActionConstant(u64),
    /// General action/click dependence that requires per-action GPU DRed evaluation.
    General,
}

/// Downloaded GPU output rows for one compiled definition before action-scoped assembly.
#[derive(Clone, Debug, Default)]
pub(super) struct PerDefinitionSceneOutput {
    pub fired: bool,
    pub role_patches: Vec<(u64, u64)>,
    pub provenance: Option<RelationalRuleProvenance>,
    pub effects: Vec<DerivedRelationalEffect>,
    pub hazards: Vec<DerivedRelationalHazard>,
    pub subgoals: Vec<DerivedRelationalSubgoal>,
    pub derived_tuples: Vec<(String, Vec<i128>)>,
}

/// Validated, compiled multi-definition Datalog program (pure CPU compilation).
pub(super) struct CompiledRelationalProgram {
    pub program: LogicProgram,
    pub definitions: Vec<RelationalDefinition>,
    /// Per-definition compiled output bindings.
    pub outputs: Vec<CompiledDefinitionOutput>,
    /// Transitive ancestors in `0..definitions.len()` for each definition.
    #[cfg_attr(not(test), allow(dead_code))]
    pub transitive_ancestors: Vec<BTreeSet<usize>>,
    /// Transitive descendants in `0..definitions.len()` for each definition.
    pub transitive_descendants: Vec<BTreeSet<usize>>,
    /// EDB relation names exposed by `program.schemas()` (excluding internal derived preds).
    pub edb_relations: BTreeSet<String>,
    /// True when any compiled definition references built-in `selected_action(u64)`.
    pub uses_selected_action: bool,
    /// True when any compiled definition references built-in `selected_click(u64, u64)`.
    pub uses_selected_click: bool,
    /// Per-definition action-partitioning classification for single-pass menu evaluation.
    pub definition_action_scopes: Vec<DefinitionMenuActionScope>,
    /// True when multi-action menus can safely evaluate all action-partitioned definitions
    /// in one GPU pass by supplying the full menu action set to `selected_action(u64)`.
    pub menu_batch_eligible: bool,
    /// True when `cell` is an EDB relation with 4-column `(u64|i64)^4` grid-cell schema
    /// `(Id, X, Y, Color)` that can be synthesized directly from `frames[2]` when omitted
    /// from `scene_facts`.
    pub uses_builtin_cell: bool,
    /// Per-definition target-head clauses for grounded runtime proof-trace extraction.
    pub target_clauses: Vec<Vec<CompiledTargetClause>>,
}

/// Live GPU Datalog/DRed session lazily attached to `NativeGridWorldModel`.
pub(super) struct RelationalRuntime {
    pub compiled: CompiledRelationalProgram,
    provider: Arc<CudaKernelProvider>,
    session_runtime: Option<LogicSessionRuntime>,
    /// Exact host-side row cache for static `SceneRelationData::Rows` EDB relations
    /// currently resident in `session_runtime`. DLPack inputs are excluded so they always refresh.
    cached_static_edb_rows: BTreeMap<String, Vec<Vec<i128>>>,
    /// Cached immutable certified sorted `u64` GPU buffers (for `selected_action` singletons,
    /// batched action menus, and DRed deltas) to avoid repeated H2D uploads and share storage
    /// pointers for fast DRed deletion.
    cached_action_set_buffers: BTreeMap<Vec<u64>, CudaBuffer>,
    /// Cached GPU template for built-in `cell(Id, X, Y, Color)` holding static coordinate
    /// columns `Id (0..4096)`, `X (id % 64)`, `Y (id / 64)` so board updates upload only the
    /// 32 KiB `Color` column.
    cached_cell_template: Option<CudaBuffer>,
    /// Last board frame materialized into built-in `cell` on GPU.
    last_frame_cell: Option<GridWorldFrame>,
    last_caller_owned_cell: bool,
    enabled_ids: BTreeSet<u64>,
    last_selected_actions: BTreeSet<u64>,
    last_selected_click: Option<(u64, u64)>,
    last_caller_owned_action: bool,
    last_caller_owned_click: bool,
}

pub(super) fn schema_matches_builtin_cell(schema: &Schema) -> bool {
    schema.arity() == 4
        && (0..4).all(|idx| {
            matches!(
                schema.column_type(idx),
                Some(ScalarType::U64 | ScalarType::I64)
            )
        })
}

fn def_pred_name(idx: usize) -> String {
    format!("__xlog_rel_def_{idx}")
}

fn patch_pred_name(idx: usize) -> String {
    format!("__xlog_rel_patch_{idx}")
}

fn eff_pred_name(idx: usize, kind: EffectPredicateKind) -> String {
    format!("__xlog_rel_eff_{idx}_{}", kind.suffix())
}

fn haz_pred_name(idx: usize) -> String {
    format!("__xlog_rel_haz_{idx}")
}

fn sub_pred_name(idx: usize) -> String {
    format!("__xlog_rel_sub_{idx}")
}

fn aux_pred_name(idx: usize, local: &str) -> String {
    format!("__xlog_rel_aux_{idx}_{local}")
}

fn is_builtin_output_pred(name: &str) -> bool {
    EffectPredicateKind::from_predicate_name(name).is_some()
        || name == HAZARD_FLAG_PRED
        || name == SUBGOAL_SATISFIED_PRED
}

fn is_reserved_edb_pred(name: &str) -> bool {
    name == OBJ_PATCH_PRED || name == SELECTED_ACTION_PRED || name == SELECTED_CLICK_PRED
}

fn is_valid_xlog_ident(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_lowercase() {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub(super) fn def_schema_pred(name: impl Into<String>, types: Vec<ScalarType>) -> PredDecl {
    let type_refs: Vec<TypeRef> = types.into_iter().map(TypeRef::Scalar).collect();
    let columns = type_refs
        .iter()
        .cloned()
        .map(|typ| PredColumn { name: None, typ })
        .collect();
    PredDecl {
        name: name.into(),
        types: type_refs,
        columns,
        is_private: false,
    }
}

enum ValidatedTarget {
    Role {
        head: String,
    },
    Predicate {
        head: String,
        types: Vec<ScalarType>,
    },
    Effect {
        effects: BTreeSet<EffectPredicateKind>,
    },
    Hazard,
    Subgoal,
}

fn is_supported_relational_scalar(ty: &TypeRef) -> Option<ScalarType> {
    match ty {
        TypeRef::Scalar(
            s @ (ScalarType::U64
            | ScalarType::I64
            | ScalarType::U32
            | ScalarType::I32
            | ScalarType::Bool),
        ) => Some(*s),
        _ => None,
    }
}

fn validate_declared_schema(
    rule_id: &str,
    pred_name: &str,
    parsed: &Program,
    expected: &[ScalarType],
) -> Result<()> {
    for pred in &parsed.predicates {
        if pred.name == pred_name {
            let cols = pred.schema_columns();
            let matches = cols.len() == expected.len()
                && cols
                    .iter()
                    .zip(expected)
                    .all(|(col, ty)| col.typ == TypeRef::Scalar(*ty));
            if !matches {
                return Err(invalid(format!(
                    "relational definition {rule_id:?} predicate {pred_name:?} must have schema {expected:?}"
                )));
            }
        }
    }
    Ok(())
}

fn validate_single_parsed_source(
    rule_id: &str,
    source: &str,
    kind: RelationalDefinitionKind,
) -> Result<(Program, ValidatedTarget)> {
    if source.trim().is_empty() {
        return Err(invalid(format!(
            "relational definition {rule_id:?} source must not be empty"
        )));
    }
    let parsed = xlog_logic::parse_program(source).map_err(|e| {
        invalid(format!(
            "relational definition {rule_id:?} parse error: {e}"
        ))
    })?;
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
            "relational definition {rule_id:?} must contain only stratified Datalog declarations and rules"
        )));
    }
    if parsed.rules.is_empty() {
        return Err(invalid(format!(
            "relational definition {rule_id:?} must define at least one Datalog rule"
        )));
    }
    for rule in &parsed.rules {
        if rule.head.predicate.starts_with(RESERVED_PREFIX) {
            return Err(invalid(format!(
                "relational definition {rule_id:?} uses reserved predicate prefix {RESERVED_PREFIX:?}"
            )));
        }
        if is_reserved_edb_pred(&rule.head.predicate) {
            return Err(invalid(format!(
                "relational definition {rule_id:?} cannot redefine input relation {:?}",
                rule.head.predicate
            )));
        }
        for lit in &rule.body {
            if matches!(lit, BodyLiteral::Epistemic(_)) {
                return Err(invalid(format!(
                    "relational definition {rule_id:?} cannot contain epistemic modal literals"
                )));
            }
            if let Some(atom) = lit.atom() {
                if atom.predicate.starts_with(RESERVED_PREFIX) {
                    return Err(invalid(format!(
                        "relational definition {rule_id:?} cannot reference reserved predicate {:?}",
                        atom.predicate
                    )));
                }
            }
        }
    }

    match kind {
        RelationalDefinitionKind::Role => {
            let mut unary_heads = BTreeSet::new();
            for rule in &parsed.rules {
                if is_builtin_output_pred(&rule.head.predicate) {
                    return Err(invalid(format!(
                        "role relational definition {rule_id:?} cannot derive typed output predicate {:?}",
                        rule.head.predicate
                    )));
                }
                if rule.head.arity() == 1 {
                    unary_heads.insert(rule.head.predicate.clone());
                }
            }
            let target_head = if unary_heads.contains("fires") {
                "fires".to_string()
            } else if is_valid_xlog_ident(rule_id) && unary_heads.contains(rule_id) {
                rule_id.to_string()
            } else if unary_heads.len() == 1 {
                unary_heads.into_iter().next().expect("checked len == 1")
            } else {
                return Err(invalid(format!(
                    "relational definition {rule_id:?} must derive a unary output predicate named 'fires(Obj)' or '{rule_id}(Obj)'"
                )));
            };
            for rule in &parsed.rules {
                if rule.head.predicate == target_head && rule.head.arity() != 1 {
                    return Err(invalid(format!(
                        "relational definition {rule_id:?} target predicate {target_head:?} must have arity 1"
                    )));
                }
            }
            validate_declared_schema(rule_id, &target_head, &parsed, &[ScalarType::U64])?;
            Ok((parsed, ValidatedTarget::Role { head: target_head }))
        }
        RelationalDefinitionKind::Predicate => {
            let mut heads: BTreeMap<String, usize> = BTreeMap::new();
            for rule in &parsed.rules {
                if is_builtin_output_pred(&rule.head.predicate) {
                    return Err(invalid(format!(
                        "predicate relational definition {rule_id:?} cannot derive typed output predicate {:?}",
                        rule.head.predicate
                    )));
                }
                let arity = rule.head.arity();
                if let Some(&prev) = heads.get(&rule.head.predicate) {
                    if prev != arity {
                        return Err(invalid(format!(
                            "predicate relational definition {rule_id:?} has inconsistent arity for {:?}",
                            rule.head.predicate
                        )));
                    }
                } else {
                    heads.insert(rule.head.predicate.clone(), arity);
                }
            }
            let target_head = if is_valid_xlog_ident(rule_id) && heads.contains_key(rule_id) {
                rule_id.to_string()
            } else if heads.contains_key("fires") {
                "fires".to_string()
            } else if heads.len() == 1 {
                heads.keys().next().expect("checked len == 1").clone()
            } else {
                return Err(invalid(format!(
                    "predicate relational definition {rule_id:?} must derive a target predicate named '{rule_id}(...)' or 'fires(...)'"
                )));
            };
            let arity = heads[&target_head];
            if !(1..=4).contains(&arity) {
                return Err(invalid(format!(
                    "predicate relational definition {rule_id:?} target predicate {target_head:?} must have arity 1..=4, got {arity}"
                )));
            }
            let types = if let Some(decl) = parsed.predicates.iter().find(|p| p.name == target_head)
            {
                let cols = decl.schema_columns();
                if cols.len() != arity {
                    return Err(invalid(format!(
                        "predicate relational definition {rule_id:?} declaration for {target_head:?} has arity {}, expected {arity}",
                        cols.len()
                    )));
                }
                cols.iter()
                    .map(|c| {
                        is_supported_relational_scalar(&c.typ).ok_or_else(|| {
                            invalid(format!(
                                "predicate relational definition {rule_id:?} column type {:?} is unsupported",
                                c.typ
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                vec![ScalarType::U64; arity]
            };
            Ok((
                parsed,
                ValidatedTarget::Predicate {
                    head: target_head,
                    types,
                },
            ))
        }
        RelationalDefinitionKind::Effect => {
            let mut effects = BTreeSet::new();
            for rule in &parsed.rules {
                let pred = rule.head.predicate.as_str();
                if pred == HAZARD_FLAG_PRED || pred == SUBGOAL_SATISFIED_PRED {
                    return Err(invalid(format!(
                        "effect relational definition {rule_id:?} cannot derive {pred:?}"
                    )));
                }
                if let Some(eff_kind) = EffectPredicateKind::from_predicate_name(pred) {
                    let expected = eff_kind.schema_types();
                    if rule.head.arity() != expected.len() {
                        return Err(invalid(format!(
                            "effect relational definition {rule_id:?} predicate {pred:?} must have arity {}, got {}",
                            expected.len(),
                            rule.head.arity()
                        )));
                    }
                    effects.insert(eff_kind);
                }
            }
            if effects.is_empty() {
                return Err(invalid(format!(
                    "effect relational definition {rule_id:?} must derive {RELATIONAL_ROUTE_PRED}(Dst, Src, WeightBp) or {RELATIONAL_VALUE_PRED}(Dst, Val, WeightBp)"
                )));
            }
            for &eff_kind in &effects {
                validate_declared_schema(
                    rule_id,
                    eff_kind.predicate_name(),
                    &parsed,
                    eff_kind.schema_types(),
                )?;
            }
            Ok((parsed, ValidatedTarget::Effect { effects }))
        }
        RelationalDefinitionKind::Hazard => {
            let mut has_hazard = false;
            for rule in &parsed.rules {
                let pred = rule.head.predicate.as_str();
                if EffectPredicateKind::from_predicate_name(pred).is_some()
                    || pred == SUBGOAL_SATISFIED_PRED
                {
                    return Err(invalid(format!(
                        "hazard relational definition {rule_id:?} cannot derive {pred:?}"
                    )));
                }
                if pred == HAZARD_FLAG_PRED {
                    if rule.head.arity() != 2 {
                        return Err(invalid(format!(
                            "hazard relational definition {rule_id:?} predicate {HAZARD_FLAG_PRED:?} must have arity 2, got {}",
                            rule.head.arity()
                        )));
                    }
                    has_hazard = true;
                }
            }
            if !has_hazard {
                return Err(invalid(format!(
                    "hazard relational definition {rule_id:?} must derive {HAZARD_FLAG_PRED}(Act, RiskBp)"
                )));
            }
            validate_declared_schema(
                rule_id,
                HAZARD_FLAG_PRED,
                &parsed,
                &[ScalarType::U64, ScalarType::U64],
            )?;
            Ok((parsed, ValidatedTarget::Hazard))
        }
        RelationalDefinitionKind::Subgoal => {
            let mut has_subgoal = false;
            for rule in &parsed.rules {
                let pred = rule.head.predicate.as_str();
                if EffectPredicateKind::from_predicate_name(pred).is_some()
                    || pred == HAZARD_FLAG_PRED
                {
                    return Err(invalid(format!(
                        "subgoal relational definition {rule_id:?} cannot derive {pred:?}"
                    )));
                }
                if pred == SUBGOAL_SATISFIED_PRED {
                    if rule.head.arity() != 2 {
                        return Err(invalid(format!(
                            "subgoal relational definition {rule_id:?} predicate {SUBGOAL_SATISFIED_PRED:?} must have arity 2, got {}",
                            rule.head.arity()
                        )));
                    }
                    has_subgoal = true;
                }
            }
            if !has_subgoal {
                return Err(invalid(format!(
                    "subgoal relational definition {rule_id:?} must derive {SUBGOAL_SATISFIED_PRED}(GoalId, ScoreBp)"
                )));
            }
            validate_declared_schema(
                rule_id,
                SUBGOAL_SATISFIED_PRED,
                &parsed,
                &[ScalarType::U64, ScalarType::U64],
            )?;
            Ok((parsed, ValidatedTarget::Subgoal))
        }
    }
}

fn program_references_pred(parsed: &Program, pred_name: &str) -> bool {
    parsed.predicates.iter().any(|p| p.name == pred_name)
        || parsed.rules.iter().any(|rule| {
            rule.body
                .iter()
                .any(|lit| lit.atom().is_some_and(|a| a.predicate == pred_name))
        })
}

fn rewrite_atom(atom: &Atom, rename: &dyn Fn(&str) -> String) -> Atom {
    Atom {
        predicate: rename(&atom.predicate),
        terms: atom.terms.clone(),
    }
}

fn rewrite_body_literal(lit: &BodyLiteral, rename: &dyn Fn(&str) -> String) -> BodyLiteral {
    match lit {
        BodyLiteral::Positive(a) => BodyLiteral::Positive(rewrite_atom(a, rename)),
        BodyLiteral::Negated(a) => BodyLiteral::Negated(rewrite_atom(a, rename)),
        other => other.clone(),
    }
}

/// Validate a candidate relational definition against the existing registry and model width.
#[allow(clippy::too_many_arguments)]
pub(super) fn validate_new_definition(
    existing: &[RelationalDefinition],
    rule_id: &str,
    source: &str,
    role_slot: Option<usize>,
    parent_rule_ids: Vec<String>,
    kind: RelationalDefinitionKind,
    confidence_bp: u32,
    action_role_width: Option<usize>,
) -> Result<RelationalDefinition> {
    validate_confidence_bp(confidence_bp)?;
    let resolved_role_slot = if kind == RelationalDefinitionKind::Role {
        let width = action_role_width.ok_or_else(|| {
            invalid(
                "role relational definitions require a model created with action_role_width > 0",
            )
        })?;
        let slot = role_slot.ok_or_else(|| {
            invalid(format!(
                "role relational definition {rule_id:?} requires an explicit role_slot in 0..{width}"
            ))
        })?;
        if slot >= width {
            return Err(invalid(format!(
                "relational definition {rule_id:?} role_slot {slot} out of bounds for action_role_width {width}"
            )));
        }
        slot
    } else {
        if let Some(slot) = role_slot {
            if let Some(width) = action_role_width {
                if slot >= width {
                    return Err(invalid(format!(
                        "relational definition {rule_id:?} role_slot {slot} out of bounds for action_role_width {width}"
                    )));
                }
            }
        }
        role_slot.unwrap_or(0)
    };
    if rule_id.is_empty()
        || rule_id.starts_with(RESERVED_PREFIX)
        || is_reserved_edb_pred(rule_id)
        || is_builtin_output_pred(rule_id)
        || rule_id == "fires"
    {
        return Err(invalid(format!(
            "invalid relational definition rule_id {rule_id:?}"
        )));
    }
    if existing.iter().any(|d| d.rule_id == rule_id) {
        return Err(invalid(format!(
            "relational definition {rule_id:?} is already registered"
        )));
    }
    let mut seen_parents = BTreeSet::new();
    for parent in &parent_rule_ids {
        if parent == rule_id {
            return Err(invalid(format!(
                "relational definition {rule_id:?} cannot list itself as a parent"
            )));
        }
        if !seen_parents.insert(parent.as_str()) {
            return Err(invalid(format!(
                "relational definition {rule_id:?} lists duplicate parent {parent:?}"
            )));
        }
        if !existing.iter().any(|d| d.rule_id == *parent) {
            return Err(invalid(format!(
                "relational definition {rule_id:?} references unknown parent {parent:?}"
            )));
        }
    }
    let _ = validate_single_parsed_source(rule_id, source, kind)?;
    let digest = RelationalDefinition::compute_digest_with_kind(
        rule_id,
        source,
        resolved_role_slot,
        &parent_rule_ids,
        kind,
    )?;
    let candidate = RelationalDefinition {
        rule_id: rule_id.to_owned(),
        source: source.to_owned(),
        role_slot: resolved_role_slot,
        parent_rule_ids,
        active: true,
        kind,
        confidence_bp,
        digest,
    };
    let mut trial = existing.to_vec();
    trial.push(candidate.clone());
    let _ = compile_relational_program(&trial, action_role_width)?;
    Ok(candidate)
}

/// Compute transitive ancestors and descendants, rejecting missing parents and dependency cycles.
pub(super) fn compute_dependency_closures(
    defs: &[RelationalDefinition],
) -> Result<(Vec<BTreeSet<usize>>, Vec<BTreeSet<usize>>)> {
    let mut id_to_idx = HashMap::with_capacity(defs.len());
    for (idx, def) in defs.iter().enumerate() {
        if id_to_idx.insert(def.rule_id.as_str(), idx).is_some() {
            return Err(invalid(format!(
                "duplicate relational definition {:?}",
                def.rule_id
            )));
        }
    }
    let mut direct_parents: Vec<Vec<usize>> = Vec::with_capacity(defs.len());
    for def in defs {
        let mut parents = Vec::with_capacity(def.parent_rule_ids.len());
        for p in &def.parent_rule_ids {
            let &p_idx = id_to_idx.get(p.as_str()).ok_or_else(|| {
                invalid(format!(
                    "relational definition {:?} references unknown parent {:?}",
                    def.rule_id, p
                ))
            })?;
            parents.push(p_idx);
        }
        direct_parents.push(parents);
    }

    // DFS cycle check + transitive ancestor closure.
    let mut state = vec![0u8; defs.len()]; // 0=unvisited, 1=visiting, 2=done
    let mut ancestors: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); defs.len()];
    fn dfs(
        u: usize,
        direct_parents: &[Vec<usize>],
        state: &mut [u8],
        ancestors: &mut [BTreeSet<usize>],
        defs: &[RelationalDefinition],
    ) -> Result<()> {
        state[u] = 1;
        let mut acc = BTreeSet::new();
        for &p in &direct_parents[u] {
            if state[p] == 1 {
                return Err(invalid(format!(
                    "cyclic parent_rule_ids dependency involving {:?}",
                    defs[u].rule_id
                )));
            }
            if state[p] == 0 {
                dfs(p, direct_parents, state, ancestors, defs)?;
            }
            acc.insert(p);
            acc.extend(ancestors[p].iter().copied());
        }
        ancestors[u] = acc;
        state[u] = 2;
        Ok(())
    }
    for i in 0..defs.len() {
        if state[i] == 0 {
            dfs(i, &direct_parents, &mut state, &mut ancestors, defs)?;
        }
    }
    let mut descendants: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); defs.len()];
    for (child, ancs) in ancestors.iter().enumerate() {
        for &anc in ancs {
            descendants[anc].insert(child);
        }
    }
    Ok((ancestors, descendants))
}

/// Compile a nonempty registry of relational definitions into one stratified XLOG [`LogicProgram`].
pub(super) fn compile_relational_program(
    defs: &[RelationalDefinition],
    action_role_width: Option<usize>,
) -> Result<CompiledRelationalProgram> {
    let BuiltRelationalProgramAst {
        merged,
        outputs,
        transitive_ancestors,
        transitive_descendants,
        derived_preds,
        uses_selected_action,
        uses_selected_click,
        definition_action_scopes,
        menu_batch_eligible,
        target_clauses,
    } = build_merged_relational_ast(defs, action_role_width)?;

    let program = LogicProgram::compile_program(merged)?;
    let edb_relations: BTreeSet<String> = program
        .schemas()
        .keys()
        .filter(|name| {
            !derived_preds.contains(name.as_str())
                && !name.starts_with("__xlog_query_")
                && name.as_str() != RULE_ENABLED_PRED
        })
        .cloned()
        .collect();

    let uses_builtin_cell = edb_relations.contains(CELL_PRED)
        && program
            .schemas()
            .get(CELL_PRED)
            .is_some_and(schema_matches_builtin_cell);

    Ok(CompiledRelationalProgram {
        program,
        definitions: defs.to_vec(),
        outputs,
        transitive_ancestors,
        transitive_descendants,
        edb_relations,
        uses_selected_action,
        uses_selected_click,
        definition_action_scopes,
        menu_batch_eligible,
        uses_builtin_cell,
        target_clauses,
    })
}

struct BuiltRelationalProgramAst {
    merged: Program,
    outputs: Vec<CompiledDefinitionOutput>,
    transitive_ancestors: Vec<BTreeSet<usize>>,
    transitive_descendants: Vec<BTreeSet<usize>>,
    derived_preds: BTreeSet<String>,
    uses_selected_action: bool,
    uses_selected_click: bool,
    definition_action_scopes: Vec<DefinitionMenuActionScope>,
    menu_batch_eligible: bool,
    target_clauses: Vec<Vec<CompiledTargetClause>>,
}

fn classify_definition_menu_action_scopes(
    defs: &[RelationalDefinition],
    transitive_ancestors: &[BTreeSet<usize>],
    exported_alias_owners: &HashMap<String, usize>,
    def_rules: &[Vec<Rule>],
    def_output_preds: &[Vec<String>],
    def_local_heads: &[BTreeSet<String>],
    head_writers: &HashMap<String, BTreeSet<usize>>,
) -> Vec<DefinitionMenuActionScope> {
    let n = defs.len();
    let mut scopes = vec![DefinitionMenuActionScope::General; n];
    let mut has_shared_head_collision = vec![false; n];
    for writers in head_writers.values() {
        if writers.len() > 1 {
            for &idx in writers {
                has_shared_head_collision[idx] = true;
            }
        }
    }

    // Build full inter-definition dependency graph combining explicit parents and
    // cross-definition references to exported Role/Predicate aliases.
    let mut deps: Vec<BTreeSet<usize>> = transitive_ancestors.to_vec();
    for (idx, rules) in def_rules.iter().enumerate() {
        for rule in rules {
            for lit in &rule.body {
                if let Some(atom) = lit.atom() {
                    if let Some(&owner_idx) = exported_alias_owners.get(&atom.predicate) {
                        if owner_idx != idx {
                            deps[idx].insert(owner_idx);
                        }
                    }
                }
            }
        }
    }

    // Kahn's topological sort over inter-definition dependencies; nodes in or downstream
    // of a cross-definition exported-alias cycle stay conservatively classified as General.
    let mut in_degree: Vec<usize> = deps.iter().map(BTreeSet::len).collect();
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, dep_set) in deps.iter().enumerate() {
        for &dep in dep_set {
            dependents[dep].push(idx);
        }
    }
    let mut ready: BTreeSet<usize> = (0..n).filter(|&i| in_degree[i] == 0).collect();
    let mut topo_order = Vec::with_capacity(n);
    while let Some(idx) = ready.pop_first() {
        topo_order.push(idx);
        for &child in &dependents[idx] {
            in_degree[child] -= 1;
            if in_degree[child] == 0 {
                ready.insert(child);
            }
        }
    }

    for idx in topo_order {
        if has_shared_head_collision[idx] {
            continue;
        }
        let mut action_consts: BTreeSet<u64> = BTreeSet::new();
        let mut is_general = false;

        for &dep in &deps[idx] {
            match scopes[dep] {
                DefinitionMenuActionScope::ActionIndependent => {}
                DefinitionMenuActionScope::SingleActionConstant(k) => {
                    action_consts.insert(k);
                }
                DefinitionMenuActionScope::General => {
                    is_general = true;
                }
            }
        }

        for rule in &def_rules[idx] {
            if rule.has_aggregation() {
                is_general = true;
                break;
            }
            for lit in &rule.body {
                if matches!(lit, BodyLiteral::Epistemic(_)) {
                    is_general = true;
                    break;
                }
                if let Some(atom) = lit.atom() {
                    if atom.predicate == SELECTED_CLICK_PRED {
                        is_general = true;
                        break;
                    }
                    if atom.predicate == SELECTED_ACTION_PRED {
                        match (lit, atom.terms.as_slice()) {
                            (BodyLiteral::Positive(_), [Term::Integer(val)]) => {
                                if let Ok(act_id) = u64::try_from(*val) {
                                    action_consts.insert(act_id);
                                } else {
                                    is_general = true;
                                    break;
                                }
                            }
                            _ => {
                                is_general = true;
                                break;
                            }
                        }
                    }
                }
            }
            if is_general {
                break;
            }
        }

        if is_general || action_consts.len() > 1 {
            continue;
        }
        if action_consts.is_empty() {
            scopes[idx] = DefinitionMenuActionScope::ActionIndependent;
            continue;
        }

        let action_id = *action_consts
            .iter()
            .next()
            .expect("action_consts.len() == 1");

        // Condition B (greatest fixpoint): verify every output predicate of `idx` is
        // guaranteed empty whenever `selected_action(action_id)` is absent, including
        // under stratified negation and recursion.
        let mut guarded_external: BTreeSet<String> = BTreeSet::new();
        for &dep in &deps[idx] {
            if scopes[dep] == DefinitionMenuActionScope::SingleActionConstant(action_id)
                && exported_alias_owners.get(&defs[dep].rule_id) == Some(&dep)
            {
                guarded_external.insert(defs[dep].rule_id.clone());
            }
        }
        let mut guarded_local: BTreeSet<String> = def_local_heads[idx].clone();
        loop {
            let mut changed = false;
            for rule in &def_rules[idx] {
                if !guarded_local.contains(&rule.head.predicate) {
                    continue;
                }
                let rule_guarded = rule.body.iter().any(|lit| match lit {
                    BodyLiteral::Positive(atom) => {
                        (atom.predicate == SELECTED_ACTION_PRED
                            && matches!(
                                atom.terms.as_slice(),
                                [Term::Integer(val)] if u64::try_from(*val).ok() == Some(action_id)
                            ))
                            || guarded_local.contains(&atom.predicate)
                            || guarded_external.contains(&atom.predicate)
                    }
                    _ => false,
                });
                if !rule_guarded {
                    guarded_local.remove(&rule.head.predicate);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        if !def_output_preds[idx].is_empty()
            && def_output_preds[idx]
                .iter()
                .all(|pred| guarded_local.contains(pred))
        {
            scopes[idx] = DefinitionMenuActionScope::SingleActionConstant(action_id);
        }
    }

    scopes
}

fn build_merged_relational_ast(
    defs: &[RelationalDefinition],
    action_role_width: Option<usize>,
) -> Result<BuiltRelationalProgramAst> {
    if defs.is_empty() {
        return Err(invalid(
            "cannot compile empty relational definition registry",
        ));
    }
    for def in defs {
        validate_confidence_bp(def.confidence_bp)?;
        if def.kind == RelationalDefinitionKind::Role {
            let width = action_role_width.ok_or_else(|| {
                invalid(
                    "role relational definitions require a model created with action_role_width > 0",
                )
            })?;
            if def.role_slot >= width {
                return Err(invalid(format!(
                    "relational definition {:?} role_slot {} out of bounds for action_role_width {width}",
                    def.rule_id, def.role_slot
                )));
            }
        }
        let expected_digest = RelationalDefinition::compute_digest_with_kind(
            &def.rule_id,
            &def.source,
            def.role_slot,
            &def.parent_rule_ids,
            def.kind,
        )?;
        if def.digest != expected_digest {
            return Err(invalid(format!(
                "relational definition {:?} digest mismatch",
                def.rule_id
            )));
        }
    }

    let (transitive_ancestors, transitive_descendants) = compute_dependency_closures(defs)?;

    let mut parsed_defs: Vec<(Program, ValidatedTarget)> = Vec::with_capacity(defs.len());
    for def in defs {
        parsed_defs.push(validate_single_parsed_source(
            &def.rule_id,
            &def.source,
            def.kind,
        )?);
    }

    let uses_obj_patch = defs
        .iter()
        .any(|d| d.kind == RelationalDefinitionKind::Role)
        || parsed_defs
            .iter()
            .any(|(p, _)| program_references_pred(p, OBJ_PATCH_PRED));
    let uses_selected_action = parsed_defs
        .iter()
        .any(|(p, _)| program_references_pred(p, SELECTED_ACTION_PRED));
    let uses_selected_click = parsed_defs
        .iter()
        .any(|(p, _)| program_references_pred(p, SELECTED_CLICK_PRED));

    let mut exported_aliases: BTreeSet<String> = BTreeSet::new();
    let mut exported_alias_owners: HashMap<String, usize> = HashMap::new();
    for (idx, def) in defs.iter().enumerate() {
        if matches!(
            def.kind,
            RelationalDefinitionKind::Role | RelationalDefinitionKind::Predicate
        ) && is_valid_xlog_ident(&def.rule_id)
        {
            exported_aliases.insert(def.rule_id.clone());
            exported_alias_owners.insert(def.rule_id.clone(), idx);
        }
    }

    let mut merged = Program::default();
    let mut declared_preds: BTreeMap<String, Vec<TypeRef>> = BTreeMap::new();
    let mut derived_preds: BTreeSet<String> = BTreeSet::new();
    let mut target_clauses: Vec<Vec<CompiledTargetClause>> = Vec::with_capacity(defs.len());
    let mut outputs: Vec<CompiledDefinitionOutput> = Vec::with_capacity(defs.len());
    let mut def_rules: Vec<Vec<Rule>> = Vec::with_capacity(defs.len());
    let mut def_output_preds: Vec<Vec<String>> = Vec::with_capacity(defs.len());
    let mut def_local_heads: Vec<BTreeSet<String>> = Vec::with_capacity(defs.len());
    let mut head_writers: HashMap<String, BTreeSet<usize>> = HashMap::new();

    let register_pred = |merged: &mut Program,
                         declared: &mut BTreeMap<String, Vec<TypeRef>>,
                         decl: PredDecl|
     -> Result<()> {
        let cols: Vec<TypeRef> = decl.schema_columns().into_iter().map(|c| c.typ).collect();
        if let Some(prev) = declared.get(&decl.name) {
            if prev != &cols {
                return Err(invalid(format!(
                    "conflicting predicate declaration for {:?}",
                    decl.name
                )));
            }
            return Ok(());
        }
        declared.insert(decl.name.clone(), cols);
        merged.predicates.push(decl);
        Ok(())
    };

    register_pred(
        &mut merged,
        &mut declared_preds,
        def_schema_pred(RULE_ENABLED_PRED, vec![ScalarType::U64]),
    )?;
    if uses_obj_patch {
        register_pred(
            &mut merged,
            &mut declared_preds,
            def_schema_pred(OBJ_PATCH_PRED, vec![ScalarType::U64, ScalarType::U64]),
        )?;
    }
    if uses_selected_action {
        register_pred(
            &mut merged,
            &mut declared_preds,
            def_schema_pred(SELECTED_ACTION_PRED, vec![ScalarType::U64]),
        )?;
    }
    if uses_selected_click {
        register_pred(
            &mut merged,
            &mut declared_preds,
            def_schema_pred(SELECTED_CLICK_PRED, vec![ScalarType::U64, ScalarType::U64]),
        )?;
    }

    for (idx, (def, (parsed, target))) in defs.iter().zip(parsed_defs).enumerate() {
        let local_heads: BTreeSet<String> = parsed
            .rules
            .iter()
            .map(|r| r.head.predicate.clone())
            .collect();

        // Build per-definition renaming map from source predicates to internal names.
        let mut special_renames: HashMap<String, String> = HashMap::new();
        match &target {
            ValidatedTarget::Role { head } | ValidatedTarget::Predicate { head, .. } => {
                special_renames.insert(head.clone(), def_pred_name(idx));
            }
            ValidatedTarget::Effect { effects } => {
                for &eff_kind in effects {
                    special_renames.insert(
                        eff_kind.predicate_name().to_string(),
                        eff_pred_name(idx, eff_kind),
                    );
                }
            }
            ValidatedTarget::Hazard => {
                special_renames.insert(HAZARD_FLAG_PRED.to_string(), haz_pred_name(idx));
            }
            ValidatedTarget::Subgoal => {
                special_renames.insert(SUBGOAL_SATISFIED_PRED.to_string(), sub_pred_name(idx));
            }
        }

        let rename = |pred: &str| -> String {
            if let Some(mapped) = special_renames.get(pred) {
                mapped.clone()
            } else if local_heads.contains(pred) && !exported_aliases.contains(pred) {
                aux_pred_name(idx, pred)
            } else {
                pred.to_owned()
            }
        };

        // Preserve user-defined helper functions and domains if declared in source.
        for func in parsed.functions {
            if !merged.functions.iter().any(|f| f.name == func.name) {
                merged.functions.push(func);
            }
        }
        for dom in parsed.domains {
            if !merged.domains.iter().any(|d| d.name == dom.name) {
                merged.domains.push(dom);
            }
        }

        // Register renamed non-special predicate declarations.
        for pred in parsed.predicates {
            if special_renames.contains_key(&pred.name) {
                continue;
            }
            let new_name = rename(&pred.name);
            if local_heads.contains(&pred.name) && !exported_aliases.contains(&pred.name) {
                derived_preds.insert(new_name.clone());
            }
            let renamed = PredDecl {
                name: new_name,
                types: pred.types,
                columns: pred.columns,
                is_private: false,
            };
            register_pred(&mut merged, &mut declared_preds, renamed)?;
        }

        // Register internal output predicates, exports, and queries per kind.
        let role_target_head = match &target {
            ValidatedTarget::Role { head } => Some(head.clone()),
            _ => None,
        };
        let mut this_output_preds: Vec<String> = Vec::new();
        match target {
            ValidatedTarget::Role { .. } => {
                let def_pred = def_pred_name(idx);
                let patch_pred = patch_pred_name(idx);
                this_output_preds.push(def_pred.clone());
                derived_preds.insert(def_pred.clone());
                derived_preds.insert(patch_pred.clone());
                register_pred(
                    &mut merged,
                    &mut declared_preds,
                    def_schema_pred(&def_pred, vec![ScalarType::U64]),
                )?;
                register_pred(
                    &mut merged,
                    &mut declared_preds,
                    def_schema_pred(&patch_pred, vec![ScalarType::U64, ScalarType::U64]),
                )?;
                if is_valid_xlog_ident(&def.rule_id) {
                    derived_preds.insert(def.rule_id.clone());
                    register_pred(
                        &mut merged,
                        &mut declared_preds,
                        def_schema_pred(&def.rule_id, vec![ScalarType::U64]),
                    )?;
                    let obj_var = Term::Variable("__xlog_obj".to_string());
                    head_writers
                        .entry(def.rule_id.clone())
                        .or_default()
                        .insert(idx);
                    merged.rules.push(Rule {
                        head: Atom {
                            predicate: def.rule_id.clone(),
                            terms: vec![obj_var.clone()],
                        },
                        body: vec![BodyLiteral::Positive(Atom {
                            predicate: def_pred.clone(),
                            terms: vec![obj_var],
                        })],
                    });
                }
                let obj_var = Term::Variable("__xlog_obj".to_string());
                let patch_var = Term::Variable("__xlog_patch".to_string());
                head_writers
                    .entry(patch_pred.clone())
                    .or_default()
                    .insert(idx);
                merged.rules.push(Rule {
                    head: Atom {
                        predicate: patch_pred.clone(),
                        terms: vec![obj_var.clone(), patch_var.clone()],
                    },
                    body: vec![
                        BodyLiteral::Positive(Atom {
                            predicate: def_pred.clone(),
                            terms: vec![obj_var.clone()],
                        }),
                        BodyLiteral::Positive(Atom {
                            predicate: OBJ_PATCH_PRED.to_string(),
                            terms: vec![obj_var.clone(), patch_var.clone()],
                        }),
                    ],
                });
                outputs.push(CompiledDefinitionOutput::Role {
                    def_pred,
                    patch_pred,
                });
            }
            ValidatedTarget::Predicate { types, .. } => {
                let arity = types.len();
                let def_pred = def_pred_name(idx);
                this_output_preds.push(def_pred.clone());
                derived_preds.insert(def_pred.clone());
                register_pred(
                    &mut merged,
                    &mut declared_preds,
                    def_schema_pred(&def_pred, types.clone()),
                )?;
                let vars: Vec<Term> = (0..arity)
                    .map(|c| Term::Variable(format!("__xlog_v{c}")))
                    .collect();
                if is_valid_xlog_ident(&def.rule_id) {
                    derived_preds.insert(def.rule_id.clone());
                    register_pred(
                        &mut merged,
                        &mut declared_preds,
                        def_schema_pred(&def.rule_id, types),
                    )?;
                    head_writers
                        .entry(def.rule_id.clone())
                        .or_default()
                        .insert(idx);
                    merged.rules.push(Rule {
                        head: Atom {
                            predicate: def.rule_id.clone(),
                            terms: vars.clone(),
                        },
                        body: vec![BodyLiteral::Positive(Atom {
                            predicate: def_pred.clone(),
                            terms: vars,
                        })],
                    });
                }
                outputs.push(CompiledDefinitionOutput::Predicate { def_pred });
            }
            ValidatedTarget::Effect { effects } => {
                let mut effect_preds = Vec::with_capacity(effects.len());
                for eff_kind in effects {
                    let pred_name = eff_pred_name(idx, eff_kind);
                    this_output_preds.push(pred_name.clone());
                    let types = eff_kind.schema_types().to_vec();
                    derived_preds.insert(pred_name.clone());
                    register_pred(
                        &mut merged,
                        &mut declared_preds,
                        def_schema_pred(&pred_name, types),
                    )?;
                    effect_preds.push((eff_kind, pred_name));
                }
                outputs.push(CompiledDefinitionOutput::Effect { effect_preds });
            }
            ValidatedTarget::Hazard => {
                let pred = haz_pred_name(idx);
                this_output_preds.push(pred.clone());
                derived_preds.insert(pred.clone());
                register_pred(
                    &mut merged,
                    &mut declared_preds,
                    def_schema_pred(&pred, vec![ScalarType::U64, ScalarType::U64]),
                )?;
                outputs.push(CompiledDefinitionOutput::Hazard { pred });
            }
            ValidatedTarget::Subgoal => {
                let pred = sub_pred_name(idx);
                this_output_preds.push(pred.clone());
                derived_preds.insert(pred.clone());
                register_pred(
                    &mut merged,
                    &mut declared_preds,
                    def_schema_pred(&pred, vec![ScalarType::U64, ScalarType::U64]),
                )?;
                outputs.push(CompiledDefinitionOutput::Subgoal { pred });
            }
        }

        // Build activity gates for this rule and every transitive parent.
        let mut gate_literals = Vec::with_capacity(1 + transitive_ancestors[idx].len());
        gate_literals.push(BodyLiteral::Positive(Atom {
            predicate: RULE_ENABLED_PRED.to_string(),
            terms: vec![Term::Integer(idx as i128)],
        }));
        for &anc in &transitive_ancestors[idx] {
            gate_literals.push(BodyLiteral::Positive(Atom {
                predicate: RULE_ENABLED_PRED.to_string(),
                terms: vec![Term::Integer(anc as i128)],
            }));
        }

        // Internal runtime predicate names owned exclusively by definition `idx`
        // (never exported as cross-definition aliases and never supplied as EDB).
        // Any rule containing a positive atom of one of these predicates already
        // inherits definition `idx`'s activity gate inductively from its base
        // entry rules (every rule without a positive local-private atom keeps the
        // explicit gate, including rules with negated local-private atoms and
        // rules referencing exported parent aliases).
        let mut local_private_runtime_preds: BTreeSet<String> =
            special_renames.values().cloned().collect();
        for head in &local_heads {
            if !special_renames.contains_key(head) && !exported_aliases.contains(head) {
                local_private_runtime_preds.insert(aux_pred_name(idx, head));
            }
        }

        let mut def_target_clauses = Vec::new();
        let mut this_rules: Vec<Rule> = Vec::with_capacity(parsed.rules.len());
        let mut this_local_heads: BTreeSet<String> = BTreeSet::new();
        for rule in parsed.rules {
            if let Some(target_head) = role_target_head.as_deref() {
                if rule.head.predicate == target_head {
                    let mut positive_atoms = Vec::new();
                    let mut negative_atoms = Vec::new();
                    for lit in &rule.body {
                        match lit {
                            BodyLiteral::Positive(a) => {
                                let display_predicate = if a.predicate == target_head {
                                    def.rule_id.clone()
                                } else {
                                    a.predicate.clone()
                                };
                                positive_atoms.push(CompiledTraceAtom {
                                    display_predicate,
                                    runtime_predicate: rename(&a.predicate),
                                    terms: a.terms.clone(),
                                });
                            }
                            BodyLiteral::Negated(a) => {
                                let display_predicate = if a.predicate == target_head {
                                    def.rule_id.clone()
                                } else {
                                    a.predicate.clone()
                                };
                                negative_atoms.push(CompiledTraceAtom {
                                    display_predicate,
                                    runtime_predicate: rename(&a.predicate),
                                    terms: a.terms.clone(),
                                });
                            }
                            _ => {}
                        }
                    }
                    def_target_clauses.push(CompiledTargetClause {
                        head_term: rule.head.terms[0].clone(),
                        positive_atoms,
                        negative_atoms,
                    });
                }
            }
            let head = rewrite_atom(&rule.head, &rename);
            let inherits_gate_from_local_private = rule.body.iter().any(|lit| {
                matches!(
                    lit,
                    BodyLiteral::Positive(a)
                        if local_private_runtime_preds.contains(rename(&a.predicate).as_str())
                )
            });
            let mut body = if inherits_gate_from_local_private {
                Vec::with_capacity(rule.body.len())
            } else {
                gate_literals.clone()
            };
            body.extend(
                rule.body
                    .iter()
                    .map(|lit| rewrite_body_literal(lit, &rename)),
            );
            head_writers
                .entry(head.predicate.clone())
                .or_default()
                .insert(idx);
            this_local_heads.insert(head.predicate.clone());
            let rewritten_rule = Rule { head, body };
            this_rules.push(rewritten_rule.clone());
            merged.rules.push(rewritten_rule);
        }
        target_clauses.push(def_target_clauses);
        def_rules.push(this_rules);
        def_output_preds.push(this_output_preds);
        def_local_heads.push(this_local_heads);
    }

    let definition_action_scopes = classify_definition_menu_action_scopes(
        defs,
        &transitive_ancestors,
        &exported_alias_owners,
        &def_rules,
        &def_output_preds,
        &def_local_heads,
        &head_writers,
    );
    let menu_batch_eligible = uses_selected_action
        && !uses_selected_click
        && definition_action_scopes
            .iter()
            .all(|scope| !matches!(scope, DefinitionMenuActionScope::General));

    Ok(BuiltRelationalProgramAst {
        merged,
        outputs,
        transitive_ancestors,
        transitive_descendants,
        derived_preds,
        uses_selected_action,
        uses_selected_click,
        definition_action_scopes,
        menu_batch_eligible,
        target_clauses,
    })
}

impl CompiledRelationalProgram {
    pub(super) fn has_role_outputs(&self) -> bool {
        self.outputs
            .iter()
            .any(|o| matches!(o, CompiledDefinitionOutput::Role { .. }))
    }

    /// Compute the effective set of active rule indices (`0..definitions.len()`) taking
    /// both each rule's `active` flag and transitive `parent_rule_ids` into account.
    pub(super) fn effective_enabled_indices(
        &self,
        extra_disabled: Option<&str>,
    ) -> Result<BTreeSet<u64>> {
        let mut blocked = BTreeSet::new();
        for (idx, def) in self.definitions.iter().enumerate() {
            if !def.active {
                blocked.insert(idx);
                blocked.extend(self.transitive_descendants[idx].iter().copied());
            }
        }
        if let Some(target) = extra_disabled {
            let target_idx = self
                .definitions
                .iter()
                .position(|d| d.rule_id == target)
                .ok_or_else(|| invalid(format!("unknown relational definition {target:?}")))?;
            blocked.insert(target_idx);
            blocked.extend(self.transitive_descendants[target_idx].iter().copied());
        }
        Ok((0..self.definitions.len())
            .filter(|idx| !blocked.contains(idx))
            .map(|idx| idx as u64)
            .collect())
    }

    /// Return rule IDs corresponding to `effective_enabled_indices(None)`.
    pub(super) fn effective_active_rule_ids(&self) -> Vec<String> {
        let enabled = self
            .effective_enabled_indices(None)
            .expect("None extra_disabled never fails");
        enabled
            .into_iter()
            .map(|idx| self.definitions[idx as usize].rule_id.clone())
            .collect()
    }
}

/// Build `[1024, action_role_width]` little-endian FP32 patch role bytes strictly localized
/// to derived `(Obj, Patch)` tuples of effectively active definitions (no global row/col/board
/// broadcast; CLS row 0 is added as zeros by [`encoding::upload_action_roles`]).
///
/// Only slots owned by definitions present in `active_indices` are cleared and written so
/// disabling a definition (`disabled_definition=rule_id`, `disabled_scope="all"`) yields
/// bit-identical role tensors to the parent model without `rule_id`.
pub(super) fn build_localized_role_bytes(
    action_role_width: usize,
    definitions: &[RelationalDefinition],
    active_indices: &BTreeSet<u64>,
    base_action_role_features: Option<&[u8]>,
    derived_patches_by_def: &[Vec<(u64, u64)>],
) -> Result<(Vec<u8>, Vec<bool>)> {
    let expected_floats = GRID_PATCHES * action_role_width;
    let expected_bytes = expected_floats * size_of::<f32>();
    let mut values = if let Some(base) = base_action_role_features {
        if base.len() != expected_bytes {
            return Err(invalid(format!(
                "action_role_features require {GRID_PATCHES} rows of {action_role_width} finite float32 values"
            )));
        }
        let mut out = Vec::with_capacity(expected_floats);
        for word in base.chunks_exact(4) {
            let v = encoding::read_f32(word);
            if !v.is_finite() {
                return Err(invalid(format!(
                    "action_role_features require {GRID_PATCHES} rows of {action_role_width} finite float32 values"
                )));
            }
            out.push(v);
        }
        out
    } else {
        vec![0.0f32; expected_floats]
    };

    // Clear all channels owned by effectively active `Role` definitions so unfired active
    // definitions cannot inherit stale external signal, while non-`Role` definitions never touch
    // action role channels and disabled definitions preserve exact parent bytes.
    let mut owned_slots = BTreeSet::new();
    for (idx, def) in definitions.iter().enumerate() {
        if def.kind != RelationalDefinitionKind::Role {
            continue;
        }
        if def.role_slot >= action_role_width {
            return Err(invalid(format!(
                "relational definition {:?} role_slot {} out of bounds for action_role_width {action_role_width}",
                def.rule_id, def.role_slot
            )));
        }
        if active_indices.contains(&(idx as u64)) {
            owned_slots.insert(def.role_slot);
        }
    }
    for patch in 0..GRID_PATCHES {
        let row_start = patch * action_role_width;
        for &slot in &owned_slots {
            values[row_start + slot] = 0.0;
        }
    }

    let mut fired_patch_mask = vec![false; GRID_PATCHES];
    for (idx, (def, pairs)) in definitions.iter().zip(derived_patches_by_def).enumerate() {
        if def.kind != RelationalDefinitionKind::Role || !active_indices.contains(&(idx as u64)) {
            continue;
        }
        for &(_obj, patch) in pairs {
            let patch_idx = usize::try_from(patch).map_err(|_| {
                invalid(format!(
                    "obj_patch patch index {patch} out of range 0..{GRID_PATCHES}"
                ))
            })?;
            if patch_idx >= GRID_PATCHES {
                return Err(invalid(format!(
                    "obj_patch patch index {patch_idx} out of range 0..{GRID_PATCHES}"
                )));
            }
            values[patch_idx * action_role_width + def.role_slot] = 1.0;
            fired_patch_mask[patch_idx] = true;
        }
    }

    let mut bytes = Vec::with_capacity(expected_bytes);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok((bytes, fired_patch_mask))
}

const MAX_TRACE_RELATION_ROWS: usize = 16_384;
const MAX_TRACE_BACKTRACK_STEPS: usize = 2_048;

fn format_ground_atom(pred: &str, values: &[i128]) -> String {
    let args = values
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    format!("{pred}({args})")
}

fn eval_ground_terms(terms: &[Term], env: &BTreeMap<String, i128>) -> Option<Vec<i128>> {
    let mut out = Vec::with_capacity(terms.len());
    for term in terms {
        match term {
            Term::Variable(v) => out.push(*env.get(v)?),
            Term::Integer(n) => out.push(*n),
            Term::Symbol(s) => out.push(i128::from(*s)),
            _ => return None,
        }
    }
    Some(out)
}

fn match_clause_witness(
    clause: &CompiledTargetClause,
    obj_id: u64,
    relation_rows: &BTreeMap<String, Vec<Vec<i128>>>,
) -> Option<Vec<String>> {
    let mut env = BTreeMap::new();
    match &clause.head_term {
        Term::Variable(v) => {
            env.insert(v.clone(), i128::from(obj_id));
        }
        Term::Integer(n) => {
            if *n != i128::from(obj_id) {
                return None;
            }
        }
        Term::Anonymous => {}
        _ => return None,
    }

    fn backtrack(
        clause: &CompiledTargetClause,
        atom_idx: usize,
        env: &mut BTreeMap<String, i128>,
        matched: &mut Vec<String>,
        relation_rows: &BTreeMap<String, Vec<Vec<i128>>>,
        steps_left: &mut usize,
    ) -> bool {
        if *steps_left == 0 {
            return false;
        }
        if atom_idx == clause.positive_atoms.len() {
            // Verify every negated body atom with ground bindings is absent from the store.
            let mut neg_facts = Vec::new();
            for neg in &clause.negative_atoms {
                if let Some(vals) = eval_ground_terms(&neg.terms, env) {
                    if let Some(rows) = relation_rows.get(&neg.runtime_predicate) {
                        if rows.binary_search(&vals).is_ok() {
                            return false;
                        }
                    }
                    neg_facts.push(format!(
                        "not {}",
                        format_ground_atom(&neg.display_predicate, &vals)
                    ));
                }
            }
            matched.extend(neg_facts);
            return true;
        }
        let atom = &clause.positive_atoms[atom_idx];
        let Some(rows) = relation_rows.get(&atom.runtime_predicate) else {
            return false;
        };
        for row in rows {
            if *steps_left == 0 {
                return false;
            }
            *steps_left -= 1;
            if row.len() != atom.terms.len() {
                continue;
            }
            let mut newly_bound: Vec<String> = Vec::new();
            let mut ok = true;
            for (term, &val) in atom.terms.iter().zip(row.iter()) {
                match term {
                    Term::Variable(v) => {
                        if let Some(&prev) = env.get(v) {
                            if prev != val {
                                ok = false;
                                break;
                            }
                        } else {
                            env.insert(v.clone(), val);
                            newly_bound.push(v.clone());
                        }
                    }
                    Term::Anonymous => {}
                    Term::Integer(c) => {
                        if *c != val {
                            ok = false;
                            break;
                        }
                    }
                    Term::Symbol(s) => {
                        if i128::from(*s) != val {
                            ok = false;
                            break;
                        }
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                matched.push(format_ground_atom(&atom.display_predicate, row));
                if backtrack(
                    clause,
                    atom_idx + 1,
                    env,
                    matched,
                    relation_rows,
                    steps_left,
                ) {
                    return true;
                }
                matched.pop();
            }
            for v in newly_bound {
                env.remove(&v);
            }
        }
        false
    }

    let mut matched = Vec::with_capacity(clause.positive_atoms.len() + clause.negative_atoms.len());
    let mut steps_left = MAX_TRACE_BACKTRACK_STEPS;
    if backtrack(
        clause,
        0,
        &mut env,
        &mut matched,
        relation_rows,
        &mut steps_left,
    ) {
        Some(matched)
    } else {
        None
    }
}

/// Extract deterministic, compact grounded proof traces for each derived object of one rule.
pub(super) fn extract_rule_proof_traces(
    clauses: &[CompiledTargetClause],
    obj_ids: &[u64],
    patch_pairs: &[(u64, u64)],
    relation_rows: &BTreeMap<String, Vec<Vec<i128>>>,
) -> Vec<RelationalProofTrace> {
    let mut patches_by_obj: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for &(obj, patch) in patch_pairs {
        patches_by_obj.entry(obj).or_default().push(patch);
    }
    for patches in patches_by_obj.values_mut() {
        patches.sort_unstable();
        patches.dedup();
    }

    let mut traces = Vec::with_capacity(obj_ids.len());
    for &obj_id in obj_ids {
        let patches = patches_by_obj.remove(&obj_id).unwrap_or_default();
        let mut supporting_facts = Vec::new();
        for clause in clauses {
            if let Some(witness) = match_clause_witness(clause, obj_id, relation_rows) {
                for fact in witness {
                    if !supporting_facts.contains(&fact) {
                        supporting_facts.push(fact);
                    }
                }
                break;
            }
        }
        for &patch in &patches {
            let patch_fact = format!("{OBJ_PATCH_PRED}({obj_id}, {patch})");
            if !supporting_facts.contains(&patch_fact) {
                supporting_facts.push(patch_fact);
            }
        }
        traces.push(RelationalProofTrace {
            object_id: obj_id,
            patches,
            supporting_facts,
        });
    }
    traces
}

pub(super) fn download_relation_rows(
    provider: &CudaKernelProvider,
    buf: &CudaBuffer,
) -> Result<Option<Vec<Vec<i128>>>> {
    let row_count = provider.device_row_count(buf)?;
    if row_count > MAX_TRACE_RELATION_ROWS {
        return Ok(None);
    }
    if row_count == 0 {
        return Ok(Some(Vec::new()));
    }
    let schema = buf.schema();
    let arity = schema.arity();
    let mut cols: Vec<Vec<i128>> = Vec::with_capacity(arity);
    for col_idx in 0..arity {
        let Some(ty) = schema.column_type(col_idx) else {
            return Ok(None);
        };
        let col_vals: Vec<i128> = match ty {
            ScalarType::U64 => provider
                .download_column::<u64>(buf, col_idx)?
                .into_iter()
                .map(i128::from)
                .collect(),
            ScalarType::U32 | ScalarType::Symbol => provider
                .download_column::<u32>(buf, col_idx)?
                .into_iter()
                .map(i128::from)
                .collect(),
            ScalarType::I64 => provider
                .download_column::<i64>(buf, col_idx)?
                .into_iter()
                .map(i128::from)
                .collect(),
            ScalarType::I32 => provider
                .download_column::<i32>(buf, col_idx)?
                .into_iter()
                .map(i128::from)
                .collect(),
            ScalarType::Bool => provider
                .download_column::<u8>(buf, col_idx)?
                .into_iter()
                .map(|b| i128::from(u8::from(b != 0)))
                .collect(),
            _ => return Ok(None),
        };
        cols.push(col_vals);
    }
    let mut rows = Vec::with_capacity(row_count);
    for r in 0..row_count {
        let mut row = Vec::with_capacity(arity);
        for col in &cols {
            row.push(col[r]);
        }
        rows.push(row);
    }
    rows.sort_unstable();
    rows.dedup();
    Ok(Some(rows))
}

/// Compute per-patch diff mask between two `[1024, action_role_width]` FP32 role buffers.
pub(super) fn role_patch_diff_mask(action_role_width: usize, lhs: &[u8], rhs: &[u8]) -> Vec<bool> {
    let row_bytes = action_role_width * size_of::<f32>();
    if row_bytes == 0 || lhs.len() != GRID_PATCHES * row_bytes || rhs.len() != lhs.len() {
        return vec![false; GRID_PATCHES];
    }
    (0..GRID_PATCHES)
        .map(|p| {
            let start = p * row_bytes;
            lhs[start..start + row_bytes] != rhs[start..start + row_bytes]
        })
        .collect()
}

pub(super) fn pack_rows_for_schema(
    provider: &CudaKernelProvider,
    relation_name: &str,
    rows: &[Vec<i128>],
    schema: &Schema,
) -> Result<CudaBuffer> {
    let arity = schema.arity();
    if rows.is_empty() {
        return provider.create_empty_buffer(schema.clone());
    }
    let mut col_bytes: Vec<Vec<u8>> = (0..arity)
        .map(|c| {
            let width = schema.column_type(c).map(|t| t.size_bytes()).unwrap_or(8);
            Vec::with_capacity(rows.len() * width)
        })
        .collect();

    for (row_idx, row) in rows.iter().enumerate() {
        if row.len() != arity {
            return Err(invalid(format!(
                "scene_facts relation {relation_name:?} row {row_idx} has arity {}, expected {arity}",
                row.len()
            )));
        }
        if relation_name == OBJ_PATCH_PRED {
            let patch = row[1];
            if patch < 0 || patch >= GRID_PATCHES as i128 {
                return Err(invalid(format!(
                    "scene_facts obj_patch row {row_idx} patch {patch} out of range 0..{GRID_PATCHES}"
                )));
            }
        }
        for (col_idx, &val) in row.iter().enumerate() {
            let ty = schema.column_type(col_idx).ok_or_else(|| {
                invalid(format!(
                    "missing column {col_idx} type for relation {relation_name:?}"
                ))
            })?;
            match ty {
                ScalarType::U64 => {
                    let v = u64::try_from(val).map_err(|_| {
                        invalid(format!(
                            "scene_facts {relation_name:?} col {col_idx} value {val} out of u64 range"
                        ))
                    })?;
                    col_bytes[col_idx].extend_from_slice(&v.to_le_bytes());
                }
                ScalarType::U32 | ScalarType::Symbol => {
                    let v = u32::try_from(val).map_err(|_| {
                        invalid(format!(
                            "scene_facts {relation_name:?} col {col_idx} value {val} out of u32 range"
                        ))
                    })?;
                    col_bytes[col_idx].extend_from_slice(&v.to_le_bytes());
                }
                ScalarType::I64 => {
                    let v = i64::try_from(val).map_err(|_| {
                        invalid(format!(
                            "scene_facts {relation_name:?} col {col_idx} value {val} out of i64 range"
                        ))
                    })?;
                    col_bytes[col_idx].extend_from_slice(&v.to_le_bytes());
                }
                ScalarType::I32 => {
                    let v = i32::try_from(val).map_err(|_| {
                        invalid(format!(
                            "scene_facts {relation_name:?} col {col_idx} value {val} out of i32 range"
                        ))
                    })?;
                    col_bytes[col_idx].extend_from_slice(&v.to_le_bytes());
                }
                ScalarType::Bool => {
                    let v = match val {
                        0 => 0u8,
                        1 => 1u8,
                        other => {
                            return Err(invalid(format!(
                                "scene_facts {relation_name:?} col {col_idx} bool value {other} must be 0 or 1"
                            )));
                        }
                    };
                    col_bytes[col_idx].push(v);
                }
                other => {
                    return Err(invalid(format!(
                        "scene_facts {relation_name:?} col {col_idx} unsupported scalar type {other:?}"
                    )));
                }
            }
        }
    }
    let mut bufs =
        provider.create_buffers_from_host_columns(&[(schema.clone(), col_bytes, rows.len())])?;
    bufs.pop().ok_or_else(|| {
        invalid(format!(
            "missing uploaded buffer for relation {relation_name:?}"
        ))
    })
}

fn upload_u64_set(provider: &CudaKernelProvider, values: &BTreeSet<u64>) -> Result<CudaBuffer> {
    let schema = Schema::new(vec![("col0".to_string(), ScalarType::U64)]);
    if values.is_empty() {
        return provider.create_empty_buffer(schema);
    }
    let slice: Vec<u64> = values.iter().copied().collect();
    let mut buf = provider.create_buffer_from_slice::<u64>(&slice, schema)?;
    // `BTreeSet<u64>` yields strictly ascending unique values, matching canonical u64 order.
    buf.certify_canonical_full_row_set();
    Ok(buf)
}

fn upload_u64_pair_single(
    provider: &CudaKernelProvider,
    schema: &Schema,
    pair: Option<(u64, u64)>,
) -> Result<CudaBuffer> {
    let Some((a, b)) = pair else {
        return provider.create_empty_buffer(schema.clone());
    };
    let c0 = a.to_le_bytes().to_vec();
    let c1 = b.to_le_bytes().to_vec();
    let mut bufs =
        provider.create_buffers_from_host_columns(&[(schema.clone(), vec![c0, c1], 1)])?;
    let mut buf = bufs
        .pop()
        .ok_or_else(|| invalid("missing uploaded pair buffer"))?;
    buf.certify_canonical_full_row_set();
    Ok(buf)
}

fn download_u64_pair(provider: &CudaKernelProvider, buf: &CudaBuffer) -> Result<Vec<(u64, u64)>> {
    if provider.device_row_count(buf)? == 0 {
        return Ok(Vec::new());
    }
    let cols = provider.download_columns::<u64>(buf, &[0, 1])?;
    let mut iter = cols.into_iter();
    let c0 = iter.next().unwrap_or_default();
    let c1 = iter.next().unwrap_or_default();
    let mut rows: Vec<(u64, u64)> = c0.into_iter().zip(c1).collect();
    if !buf.canonical_full_row_set_certified() {
        rows.sort_unstable();
        rows.dedup();
    }
    Ok(rows)
}

fn download_u64_triple(
    provider: &CudaKernelProvider,
    buf: &CudaBuffer,
) -> Result<Vec<(u64, u64, u64)>> {
    if provider.device_row_count(buf)? == 0 {
        return Ok(Vec::new());
    }
    let cols = provider.download_columns::<u64>(buf, &[0, 1, 2])?;
    let mut iter = cols.into_iter();
    let c0 = iter.next().unwrap_or_default();
    let c1 = iter.next().unwrap_or_default();
    let c2 = iter.next().unwrap_or_default();
    let mut rows: Vec<(u64, u64, u64)> = c0
        .into_iter()
        .zip(c1)
        .zip(c2)
        .map(|((a, b), c)| (a, b, c))
        .collect();
    if !buf.canonical_full_row_set_certified() {
        rows.sort_unstable();
        rows.dedup();
    }
    Ok(rows)
}

fn download_first_column_u64(
    provider: &CudaKernelProvider,
    buf: &CudaBuffer,
    row_count: usize,
) -> Result<Vec<u64>> {
    if row_count == 0 {
        return Ok(Vec::new());
    }
    let Some(ty) = buf.schema().column_type(0) else {
        return Ok(Vec::new());
    };
    let mut vals: Vec<u64> = match ty {
        ScalarType::U64 => provider.download_column::<u64>(buf, 0)?,
        ScalarType::U32 | ScalarType::Symbol => provider
            .download_column::<u32>(buf, 0)?
            .into_iter()
            .map(u64::from)
            .collect(),
        ScalarType::I64 => provider
            .download_column::<i64>(buf, 0)?
            .into_iter()
            .filter_map(|v| u64::try_from(v).ok())
            .collect(),
        ScalarType::I32 => provider
            .download_column::<i32>(buf, 0)?
            .into_iter()
            .filter_map(|v| u64::try_from(v).ok())
            .collect(),
        ScalarType::Bool => provider
            .download_column::<u8>(buf, 0)?
            .into_iter()
            .map(|b| u64::from(b != 0))
            .collect(),
        _ => Vec::new(),
    };
    vals.sort_unstable();
    vals.dedup();
    Ok(vals)
}

/// Build the `[1024]` patch firing mask directly from active `Role` `(Obj, Patch)` tuples
/// without allocating or serializing `[1024, action_role_width]` FP32 role bytes.
pub(super) fn build_fired_patch_mask_only(
    definitions: &[RelationalDefinition],
    active_indices: &BTreeSet<u64>,
    derived_patches_by_def: &[Vec<(u64, u64)>],
) -> Result<Vec<bool>> {
    let mut fired_patch_mask = vec![false; GRID_PATCHES];
    for (idx, (def, pairs)) in definitions.iter().zip(derived_patches_by_def).enumerate() {
        if def.kind != RelationalDefinitionKind::Role || !active_indices.contains(&(idx as u64)) {
            continue;
        }
        for &(_obj, patch) in pairs {
            let patch_idx = usize::try_from(patch).map_err(|_| {
                invalid(format!(
                    "obj_patch patch index {patch} out of range 0..{GRID_PATCHES}"
                ))
            })?;
            if patch_idx >= GRID_PATCHES {
                return Err(invalid(format!(
                    "obj_patch patch index {patch_idx} out of range 0..{GRID_PATCHES}"
                )));
            }
            fired_patch_mask[patch_idx] = true;
        }
    }
    Ok(fired_patch_mask)
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct StaticEdbCachePlan {
    /// True when every non-action-managed EDB relation matches the resident GPU cache and
    /// caller ownership of `selected_action` / `selected_click` did not flip.
    pub all_static_matched: bool,
    /// Non-action-managed EDB relations whose resident GPU buffers can be preserved as-is.
    pub preserved_static: Vec<String>,
    /// Non-action-managed EDB relations that must be uploaded before forward evaluation.
    pub changed_static: Vec<String>,
}

/// Classify which static EDB relations match the exact host-side cache of currently loaded
/// `SceneRelationData::Rows` tables.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_static_edb_cache(
    edb_relations: &BTreeSet<String>,
    scene_facts: &SceneFacts,
    cached_static_edb_rows: &BTreeMap<String, Vec<Vec<i128>>>,
    has_session: bool,
    uses_selected_action: bool,
    uses_selected_click: bool,
    caller_owns_action: bool,
    caller_owns_click: bool,
    last_caller_owned_action: bool,
    last_caller_owned_click: bool,
) -> StaticEdbCachePlan {
    let action_ownership_flipped =
        uses_selected_action && (last_caller_owned_action != caller_owns_action);
    let click_ownership_flipped =
        uses_selected_click && (last_caller_owned_click != caller_owns_click);

    let mut preserved_static = Vec::new();
    let mut changed_static = Vec::new();

    for edb_name in edb_relations {
        let is_managed_action = edb_name == SELECTED_ACTION_PRED && !caller_owns_action;
        let is_managed_click = edb_name == SELECTED_CLICK_PRED && !caller_owns_click;
        if is_managed_action || is_managed_click {
            continue;
        }
        let ownership_stable = (edb_name != SELECTED_ACTION_PRED || !action_ownership_flipped)
            && (edb_name != SELECTED_CLICK_PRED || !click_ownership_flipped);
        let matched = if has_session && ownership_stable {
            match scene_facts.relations.get(edb_name) {
                Some(SceneRelationData::Rows(rows)) => cached_static_edb_rows
                    .get(edb_name)
                    .is_some_and(|prev| prev == rows),
                None => cached_static_edb_rows
                    .get(edb_name)
                    .is_some_and(Vec::is_empty),
                Some(SceneRelationData::Dlpack(_)) => false,
            }
        } else {
            false
        };
        if matched {
            preserved_static.push(edb_name.clone());
        } else {
            changed_static.push(edb_name.clone());
        }
    }

    let all_static_matched = has_session
        && !action_ownership_flipped
        && !click_ownership_flipped
        && changed_static.is_empty();

    StaticEdbCachePlan {
        all_static_matched,
        preserved_static,
        changed_static,
    }
}

fn scope_matches_action(scope: DefinitionMenuActionScope, action_filter: Option<u64>) -> bool {
    match (action_filter, scope) {
        (None, _) => true,
        (Some(_), DefinitionMenuActionScope::ActionIndependent) => true,
        (Some(act), DefinitionMenuActionScope::SingleActionConstant(k)) => act == k,
        (Some(_), DefinitionMenuActionScope::General) => true,
    }
}

/// Assemble a [`RelationalSceneOutput`] from downloaded per-definition outputs, optionally
/// selecting only definitions compatible with `action_filter` for single-pass menu batching.
#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_scene_output_from_defs(
    definitions: &[RelationalDefinition],
    scopes: &[DefinitionMenuActionScope],
    active_indices: &BTreeSet<u64>,
    per_def: &[PerDefinitionSceneOutput],
    action_filter: Option<u64>,
    action_role_width: Option<usize>,
    base_action_role_features: Option<&[u8]>,
    need_role_bytes: bool,
) -> Result<RelationalSceneOutput> {
    let mut derived_patches_by_def: Vec<Vec<(u64, u64)>> = vec![Vec::new(); definitions.len()];
    let mut fired_rule_ids = Vec::new();
    let mut rule_provenance = Vec::new();
    let mut derived_effects = Vec::new();
    let mut derived_hazards = Vec::new();
    let mut derived_subgoals = Vec::new();
    let mut derived_tuples = BTreeSet::new();

    for (idx, ((def, &scope), out)) in definitions.iter().zip(scopes).zip(per_def).enumerate() {
        if !scope_matches_action(scope, action_filter) {
            continue;
        }
        derived_patches_by_def[idx] = out.role_patches.clone();
        if out.fired {
            fired_rule_ids.push(def.rule_id.clone());
        }
        if let Some(prov) = &out.provenance {
            rule_provenance.push(prov.clone());
        }
        for eff in &out.effects {
            derived_effects.push((idx, eff.clone()));
        }
        derived_hazards.extend(out.hazards.iter().cloned());
        derived_subgoals.extend(out.subgoals.iter().cloned());
        for (tag, tuple) in &out.derived_tuples {
            derived_tuples.insert((idx, tag.clone(), tuple.clone()));
        }
    }

    let (role_bytes, fired_patch_mask) = match (need_role_bytes, action_role_width) {
        (true, Some(width)) if width > 0 => build_localized_role_bytes(
            width,
            definitions,
            active_indices,
            base_action_role_features,
            &derived_patches_by_def,
        )?,
        _ => (
            Vec::new(),
            build_fired_patch_mask_only(definitions, active_indices, &derived_patches_by_def)?,
        ),
    };

    Ok(RelationalSceneOutput {
        role_bytes,
        fired_rule_ids,
        fired_patch_mask,
        rule_provenance,
        derived_effects,
        derived_hazards,
        derived_subgoals,
        derived_tuples,
    })
}

impl RelationalRuntime {
    /// Lazily construct the GPU Datalog/DRed runtime on the canonical CUDA device.
    pub(super) fn new(
        device: usize,
        memory_budget_bytes: u64,
        compiled: CompiledRelationalProgram,
    ) -> Result<Self> {
        let provider = Arc::new(
            CudaProviderBuilder::new(device, MemoryBudget::with_limit(memory_budget_bytes))
                .build()?,
        );
        Ok(Self {
            compiled,
            provider,
            session_runtime: None,
            cached_static_edb_rows: BTreeMap::new(),
            cached_action_set_buffers: BTreeMap::new(),
            cached_cell_template: None,
            last_frame_cell: None,
            last_caller_owned_cell: false,
            enabled_ids: BTreeSet::new(),
            last_selected_actions: BTreeSet::new(),
            last_selected_click: None,
            last_caller_owned_action: false,
            last_caller_owned_click: false,
        })
    }

    fn reset_session_state(&mut self) {
        self.session_runtime = None;
        self.cached_static_edb_rows.clear();
        self.last_frame_cell = None;
        self.last_caller_owned_cell = false;
        self.enabled_ids.clear();
        self.last_selected_actions.clear();
        self.last_selected_click = None;
        self.last_caller_owned_action = false;
        self.last_caller_owned_click = false;
    }

    fn cached_u64_set_buffer(&mut self, values: &BTreeSet<u64>) -> Result<CudaBuffer> {
        if values.is_empty() {
            let schema = Schema::new(vec![("col0".to_string(), ScalarType::U64)]);
            return self.provider.create_empty_buffer(schema);
        }
        let key: Vec<u64> = values.iter().copied().collect();
        if let Some(cached) = self.cached_action_set_buffers.get(&key) {
            return self.provider.retain_buffer_shallow(cached);
        }
        let buf = upload_u64_set(&self.provider, values)?;
        let retained = self.provider.retain_buffer_shallow(&buf)?;
        if self.cached_action_set_buffers.len() >= 64 {
            self.cached_action_set_buffers.clear();
        }
        self.cached_action_set_buffers.insert(key, buf);
        Ok(retained)
    }

    fn build_builtin_cell_buffer(&mut self, frame: &GridWorldFrame) -> Result<CudaBuffer> {
        let schema = self
            .compiled
            .program
            .schemas()
            .get(CELL_PRED)
            .cloned()
            .ok_or_else(|| invalid("missing schema for built-in cell relation"))?;
        if self.cached_cell_template.is_none() {
            let mut id_bytes = Vec::with_capacity(GRID_CELLS * 8);
            let mut x_bytes = Vec::with_capacity(GRID_CELLS * 8);
            let mut y_bytes = Vec::with_capacity(GRID_CELLS * 8);
            let zero_colors = vec![0u8; GRID_CELLS * 8];
            for idx in 0..GRID_CELLS {
                let id = idx as u64;
                let x = (idx % GRID_SIDE) as u64;
                let y = (idx / GRID_SIDE) as u64;
                id_bytes.extend_from_slice(&id.to_le_bytes());
                x_bytes.extend_from_slice(&x.to_le_bytes());
                y_bytes.extend_from_slice(&y.to_le_bytes());
            }
            let mut bufs = self.provider.create_buffers_from_host_columns(&[(
                schema,
                vec![id_bytes, x_bytes, y_bytes, zero_colors],
                GRID_CELLS,
            )])?;
            let template = bufs
                .pop()
                .ok_or_else(|| invalid("missing built-in cell template buffer"))?;
            self.cached_cell_template = Some(template);
        }
        let template = self
            .cached_cell_template
            .as_ref()
            .expect("cached_cell_template initialized above");
        let mut color_bytes = Vec::with_capacity(GRID_CELLS * 8);
        for &c in frame.iter() {
            color_bytes.extend_from_slice(&u64::from(c).to_le_bytes());
        }
        let mut buf = self
            .provider
            .replace_column_from_bytes(template, 3, &color_bytes)?;
        // Column 0 (`Id`) is strictly ascending `0..4096` with no duplicates,
        // proving both canonical full-row uniqueness and col-0 strict ordering.
        buf.certify_canonical_col0_strictly_ascending();
        Ok(buf)
    }

    fn upload_edb_relation(
        &self,
        edb_name: &str,
        scene_facts: &SceneFacts,
        desired_click: Option<(u64, u64)>,
    ) -> Result<(CudaBuffer, Option<Vec<Vec<i128>>>)> {
        let schema = self
            .compiled
            .program
            .schemas()
            .get(edb_name)
            .ok_or_else(|| invalid(format!("missing schema for EDB relation {edb_name:?}")))?;
        match scene_facts.relations.get(edb_name) {
            Some(SceneRelationData::Rows(rows)) => {
                let buf = pack_rows_for_schema(&self.provider, edb_name, rows, schema)?;
                Ok((buf, Some(rows.clone())))
            }
            Some(SceneRelationData::Dlpack(cell)) => {
                let tensors = cell
                    .lock()
                    .map_err(|_| invalid("scene_facts DLPack lock poisoned"))?
                    .take()
                    .ok_or_else(|| {
                        invalid(format!(
                            "scene_facts DLPack relation {edb_name:?} was already consumed"
                        ))
                    })?;
                if tensors.len() != schema.arity() {
                    return Err(invalid(format!(
                        "scene_facts DLPack relation {edb_name:?} has {} columns, expected {}",
                        tensors.len(),
                        schema.arity()
                    )));
                }
                let buf = self
                    .provider
                    .from_dlpack_tensors_with_schema(schema.clone(), tensors)?;
                Ok((buf, None))
            }
            None if edb_name == SELECTED_ACTION_PRED => {
                Ok((self.provider.create_empty_buffer(schema.clone())?, None))
            }
            None if edb_name == SELECTED_CLICK_PRED => {
                let buf = upload_u64_pair_single(&self.provider, schema, desired_click)?;
                Ok((buf, None))
            }
            None => Ok((
                self.provider.create_empty_buffer(schema.clone())?,
                Some(Vec::new()),
            )),
        }
    }

    /// Apply a live GPU DRed delta on `__xlog_rule_enabled` when activity flags change.
    pub(super) fn set_enabled_ids(
        &mut self,
        next_enabled: BTreeSet<u64>,
    ) -> Result<Option<LogicDeltaReport>> {
        if self.session_runtime.is_none() {
            self.enabled_ids = next_enabled;
            return Ok(None);
        }
        let to_insert: BTreeSet<u64> = next_enabled
            .difference(&self.enabled_ids)
            .copied()
            .collect();
        let to_delete: BTreeSet<u64> = self
            .enabled_ids
            .difference(&next_enabled)
            .copied()
            .collect();
        if to_insert.is_empty() && to_delete.is_empty() {
            return Ok(None);
        }
        let insert_buf = (!to_insert.is_empty())
            .then(|| self.cached_u64_set_buffer(&to_insert))
            .transpose()?;
        let delete_buf = (!to_delete.is_empty())
            .then(|| self.cached_u64_set_buffer(&to_delete))
            .transpose()?;
        let mut deltas = HashMap::new();
        deltas.insert(
            RULE_ENABLED_PRED.to_string(),
            RelationDelta::new(insert_buf, delete_buf),
        );
        let res = {
            let runtime = self
                .session_runtime
                .as_mut()
                .expect("checked session_runtime.is_some()");
            self.compiled
                .program
                .apply_relation_deltas_in_place_session_runtime(&self.provider, runtime, deltas)
        };
        match res {
            Ok(report) => {
                self.enabled_ids = next_enabled;
                Ok(Some(report))
            }
            Err(err) => {
                self.reset_session_state();
                Err(err)
            }
        }
    }

    fn sync_scene_edb(
        &mut self,
        scene_facts: &SceneFacts,
        desired_actions: &BTreeSet<u64>,
        desired_click: Option<(u64, u64)>,
        current_frame: Option<&GridWorldFrame>,
        enabled_target: &BTreeSet<u64>,
        allow_resident_action_superset: bool,
    ) -> Result<(bool, bool, bool)> {
        // Reject caller attempts to inject internal reserved predicates.
        for name in scene_facts.relations.keys() {
            if name.starts_with(RESERVED_PREFIX) {
                return Err(invalid(format!(
                    "scene_facts cannot supply reserved predicate {name:?}"
                )));
            }
        }

        let caller_owns_action = scene_facts.relations.contains_key(SELECTED_ACTION_PRED);
        let caller_owns_click = scene_facts.relations.contains_key(SELECTED_CLICK_PRED);
        let caller_owns_cell = scene_facts.relations.contains_key(CELL_PRED);
        let builtin_cell_active =
            self.compiled.uses_builtin_cell && !caller_owns_cell && current_frame.is_some();
        let cell_ownership_flipped =
            self.compiled.uses_builtin_cell && (self.last_caller_owned_cell != caller_owns_cell);
        let builtin_cell_matched = builtin_cell_active
            && self.session_runtime.is_some()
            && !cell_ownership_flipped
            && self
                .last_frame_cell
                .as_ref()
                .zip(current_frame)
                .is_some_and(|(prev, cur)| prev == cur);
        let effective_desired_actions: BTreeSet<u64> =
            if !caller_owns_action && self.compiled.uses_selected_action {
                desired_actions.clone()
            } else {
                BTreeSet::new()
            };
        let effective_desired_click = if !caller_owns_click && self.compiled.uses_selected_click {
            desired_click
        } else {
            None
        };

        let mut cache_plan = plan_static_edb_cache(
            &self.compiled.edb_relations,
            scene_facts,
            &self.cached_static_edb_rows,
            self.session_runtime.is_some(),
            self.compiled.uses_selected_action,
            self.compiled.uses_selected_click,
            caller_owns_action,
            caller_owns_click,
            self.last_caller_owned_action,
            self.last_caller_owned_click,
        );
        if builtin_cell_active {
            cache_plan.preserved_static.retain(|name| name != CELL_PRED);
            cache_plan.changed_static.retain(|name| name != CELL_PRED);
            if builtin_cell_matched {
                cache_plan.preserved_static.push(CELL_PRED.to_string());
            } else {
                cache_plan.changed_static.push(CELL_PRED.to_string());
            }
            cache_plan.all_static_matched = self.session_runtime.is_some()
                && !cell_ownership_flipped
                && !(self.compiled.uses_selected_action
                    && self.last_caller_owned_action != caller_owns_action)
                && !(self.compiled.uses_selected_click
                    && self.last_caller_owned_click != caller_owns_click)
                && cache_plan.changed_static.is_empty();
        } else if cell_ownership_flipped {
            cache_plan.preserved_static.retain(|name| name != CELL_PRED);
            if !cache_plan
                .changed_static
                .iter()
                .any(|name| name == CELL_PRED)
            {
                cache_plan.changed_static.push(CELL_PRED.to_string());
            }
            cache_plan.all_static_matched = false;
        }

        // Fast path 1: identical static scene already resident on GPU — skip all static uploads
        // and apply minimal in-place DRed deltas on rule-enable / selected_action / click.
        if cache_plan.all_static_matched {
            let mut deltas = HashMap::new();
            if self.enabled_ids != *enabled_target {
                let to_ins: BTreeSet<u64> = enabled_target
                    .difference(&self.enabled_ids)
                    .copied()
                    .collect();
                let to_del: BTreeSet<u64> = self
                    .enabled_ids
                    .difference(enabled_target)
                    .copied()
                    .collect();
                let ins_buf = (!to_ins.is_empty())
                    .then(|| self.cached_u64_set_buffer(&to_ins))
                    .transpose()?;
                let del_buf = (!to_del.is_empty())
                    .then(|| self.cached_u64_set_buffer(&to_del))
                    .transpose()?;
                deltas.insert(
                    RULE_ENABLED_PRED.to_string(),
                    RelationDelta::new(ins_buf, del_buf),
                );
            }
            let mut kept_action_superset = false;
            let mut next_selected_actions = self.last_selected_actions.clone();
            if self.compiled.uses_selected_action && !caller_owns_action {
                if self.last_selected_actions == effective_desired_actions {
                    // Exact action set already resident on GPU.
                } else if allow_resident_action_superset
                    && !effective_desired_actions.is_empty()
                    && effective_desired_actions.is_subset(&self.last_selected_actions)
                {
                    kept_action_superset = true;
                } else {
                    let to_ins: BTreeSet<u64> = effective_desired_actions
                        .difference(&self.last_selected_actions)
                        .copied()
                        .collect();
                    let to_del: BTreeSet<u64> = self
                        .last_selected_actions
                        .difference(&effective_desired_actions)
                        .copied()
                        .collect();
                    let ins = (!to_ins.is_empty())
                        .then(|| self.cached_u64_set_buffer(&to_ins))
                        .transpose()?;
                    let del = (!to_del.is_empty())
                        .then(|| self.cached_u64_set_buffer(&to_del))
                        .transpose()?;
                    deltas.insert(
                        SELECTED_ACTION_PRED.to_string(),
                        RelationDelta::new(ins, del),
                    );
                    next_selected_actions = effective_desired_actions;
                }
            }
            if self.compiled.uses_selected_click
                && !caller_owns_click
                && self.last_selected_click != effective_desired_click
            {
                let schema = self
                    .compiled
                    .program
                    .schemas()
                    .get(SELECTED_CLICK_PRED)
                    .ok_or_else(|| invalid("missing schema for selected_click"))?;
                let ins = effective_desired_click
                    .map(|pair| upload_u64_pair_single(&self.provider, schema, Some(pair)))
                    .transpose()?;
                let del = self
                    .last_selected_click
                    .map(|pair| upload_u64_pair_single(&self.provider, schema, Some(pair)))
                    .transpose()?;
                deltas.insert(
                    SELECTED_CLICK_PRED.to_string(),
                    RelationDelta::new(ins, del),
                );
            }
            if !deltas.is_empty() {
                let res = {
                    let runtime = self
                        .session_runtime
                        .as_mut()
                        .expect("all_static_matched implies session_runtime.is_some()");
                    self.compiled
                        .program
                        .apply_relation_deltas_in_place_session_runtime(
                            &self.provider,
                            runtime,
                            deltas,
                        )
                };
                if let Err(err) = res {
                    self.reset_session_state();
                    return Err(err);
                }
                self.enabled_ids = enabled_target.clone();
                self.last_selected_actions = next_selected_actions;
                self.last_selected_click = effective_desired_click;
            }
            return Ok((caller_owns_action, caller_owns_click, kept_action_superset));
        }

        // Fast path 2: existing session with changed static scene EDBs — upload only changed
        // relations, preserve unchanged GPU EDBs, and run one forward pass instead of full-table
        // delete+insert DRed over every EDB relation.
        if self.session_runtime.is_some() {
            let mut updated_edb: HashMap<String, CudaBuffer> = HashMap::new();
            let mut preserve_names: Vec<String> = cache_plan.preserved_static;
            let mut next_cache_updates: Vec<(String, Option<Vec<Vec<i128>>>)> =
                Vec::with_capacity(cache_plan.changed_static.len());

            for edb_name in &cache_plan.changed_static {
                if edb_name == CELL_PRED && builtin_cell_active {
                    let buf = self.build_builtin_cell_buffer(
                        current_frame.expect("builtin_cell_active implies current_frame.is_some()"),
                    )?;
                    updated_edb.insert(edb_name.clone(), buf);
                    next_cache_updates.push((edb_name.clone(), None));
                } else {
                    let (buf, maybe_rows) =
                        self.upload_edb_relation(edb_name, scene_facts, effective_desired_click)?;
                    updated_edb.insert(edb_name.clone(), buf);
                    next_cache_updates.push((edb_name.clone(), maybe_rows));
                }
            }
            if self.enabled_ids == *enabled_target {
                preserve_names.push(RULE_ENABLED_PRED.to_string());
            } else {
                updated_edb.insert(
                    RULE_ENABLED_PRED.to_string(),
                    self.cached_u64_set_buffer(enabled_target)?,
                );
            }
            if self.compiled.uses_selected_action && !caller_owns_action {
                let can_preserve = !self.last_caller_owned_action
                    && self.last_selected_actions == effective_desired_actions;
                if can_preserve {
                    preserve_names.push(SELECTED_ACTION_PRED.to_string());
                } else {
                    let buf = self.cached_u64_set_buffer(&effective_desired_actions)?;
                    updated_edb.insert(SELECTED_ACTION_PRED.to_string(), buf);
                }
            }
            if self.compiled.uses_selected_click && !caller_owns_click {
                let can_preserve = !self.last_caller_owned_click
                    && self.last_selected_click == effective_desired_click;
                if can_preserve {
                    preserve_names.push(SELECTED_CLICK_PRED.to_string());
                } else {
                    let (buf, _) = self.upload_edb_relation(
                        SELECTED_CLICK_PRED,
                        scene_facts,
                        effective_desired_click,
                    )?;
                    updated_edb.insert(SELECTED_CLICK_PRED.to_string(), buf);
                }
            }

            let preserve_refs: Vec<&str> = preserve_names.iter().map(String::as_str).collect();
            let res = {
                let runtime = self
                    .session_runtime
                    .as_mut()
                    .expect("checked session_runtime.is_some()");
                self.compiled
                    .program
                    .reload_edb_and_evaluate_session_runtime(
                        &self.provider,
                        runtime,
                        updated_edb,
                        &preserve_refs,
                    )
            };
            if let Err(err) = res {
                self.reset_session_state();
                return Err(err);
            }
            if !caller_owns_action {
                self.cached_static_edb_rows.remove(SELECTED_ACTION_PRED);
            }
            if !caller_owns_click {
                self.cached_static_edb_rows.remove(SELECTED_CLICK_PRED);
            }
            for (name, maybe_rows) in next_cache_updates {
                if let Some(rows) = maybe_rows {
                    self.cached_static_edb_rows.insert(name, rows);
                } else {
                    self.cached_static_edb_rows.remove(&name);
                }
            }
            self.enabled_ids = enabled_target.clone();
            self.last_selected_actions = effective_desired_actions;
            self.last_selected_click = effective_desired_click;
            self.last_caller_owned_action = caller_owns_action;
            self.last_caller_owned_click = caller_owns_click;
            self.last_caller_owned_cell = caller_owns_cell;
            self.last_frame_cell = if builtin_cell_active {
                current_frame.copied()
            } else {
                None
            };
            return Ok((caller_owns_action, caller_owns_click, false));
        }

        // Initial evaluation: upload EDBs once, move directly into executor without clones,
        // and evaluate in place.
        let mut initial_edb: HashMap<String, CudaBuffer> =
            HashMap::with_capacity(self.compiled.edb_relations.len() + 1);
        let mut next_cached_rows: BTreeMap<String, Vec<Vec<i128>>> = BTreeMap::new();
        initial_edb.insert(
            RULE_ENABLED_PRED.to_string(),
            self.cached_u64_set_buffer(enabled_target)?,
        );
        let edb_names: Vec<String> = self.compiled.edb_relations.iter().cloned().collect();
        for edb_name in &edb_names {
            if edb_name == CELL_PRED && builtin_cell_active {
                let buf = self.build_builtin_cell_buffer(
                    current_frame.expect("builtin_cell_active implies current_frame.is_some()"),
                )?;
                initial_edb.insert(edb_name.clone(), buf);
            } else if edb_name == SELECTED_ACTION_PRED && !caller_owns_action {
                let buf = self.cached_u64_set_buffer(&effective_desired_actions)?;
                initial_edb.insert(edb_name.clone(), buf);
            } else {
                let (buf, maybe_rows) =
                    self.upload_edb_relation(edb_name, scene_facts, effective_desired_click)?;
                initial_edb.insert(edb_name.clone(), buf);
                let is_managed_action = edb_name == SELECTED_ACTION_PRED && !caller_owns_action;
                let is_managed_click = edb_name == SELECTED_CLICK_PRED && !caller_owns_click;
                if !is_managed_action && !is_managed_click {
                    if let Some(rows) = maybe_rows {
                        next_cached_rows.insert(edb_name.clone(), rows);
                    }
                }
            }
        }
        let mut runtime = self.compiled.program.create_session_runtime_from_edb(
            Arc::clone(&self.provider),
            initial_edb,
            false,
        )?;
        runtime.set_common_subexpression_elimination(true);
        runtime.set_persistent_hash_indexes(true);
        self.compiled
            .program
            .evaluate_in_place_session_runtime(&self.provider, &mut runtime)?;
        self.session_runtime = Some(runtime);
        self.cached_static_edb_rows = next_cached_rows;
        self.enabled_ids = enabled_target.clone();
        self.last_selected_actions = effective_desired_actions;
        self.last_selected_click = effective_desired_click;
        self.last_caller_owned_action = caller_owns_action;
        self.last_caller_owned_click = caller_owns_click;
        self.last_caller_owned_cell = caller_owns_cell;
        self.last_frame_cell = if builtin_cell_active {
            current_frame.copied()
        } else {
            None
        };
        Ok((caller_owns_action, caller_owns_click, false))
    }

    fn update_selected_action_delta(
        &mut self,
        action: GridAction,
        caller_owns_action: bool,
        caller_owns_click: bool,
    ) -> Result<()> {
        let mut deltas = HashMap::new();
        let next_actions = BTreeSet::from([action.id as u64]);
        let mut next_selected_actions = self.last_selected_actions.clone();
        if self.compiled.uses_selected_action
            && !caller_owns_action
            && self.last_selected_actions != next_actions
        {
            let to_ins: BTreeSet<u64> = next_actions
                .difference(&self.last_selected_actions)
                .copied()
                .collect();
            let to_del: BTreeSet<u64> = self
                .last_selected_actions
                .difference(&next_actions)
                .copied()
                .collect();
            let ins = (!to_ins.is_empty())
                .then(|| self.cached_u64_set_buffer(&to_ins))
                .transpose()?;
            let del = (!to_del.is_empty())
                .then(|| self.cached_u64_set_buffer(&to_del))
                .transpose()?;
            deltas.insert(
                SELECTED_ACTION_PRED.to_string(),
                RelationDelta::new(ins, del),
            );
            next_selected_actions = next_actions;
        }
        let next_click = action.click.map(|(x, y)| (x as u64, y as u64));
        let mut next_selected_click = self.last_selected_click;
        if self.compiled.uses_selected_click
            && !caller_owns_click
            && self.last_selected_click != next_click
        {
            let schema = self
                .compiled
                .program
                .schemas()
                .get(SELECTED_CLICK_PRED)
                .ok_or_else(|| invalid("missing schema for selected_click"))?;
            let ins = next_click
                .map(|pair| upload_u64_pair_single(&self.provider, schema, Some(pair)))
                .transpose()?;
            let del = self
                .last_selected_click
                .map(|pair| upload_u64_pair_single(&self.provider, schema, Some(pair)))
                .transpose()?;
            deltas.insert(
                SELECTED_CLICK_PRED.to_string(),
                RelationDelta::new(ins, del),
            );
            next_selected_click = next_click;
        }
        if !deltas.is_empty() {
            let res = {
                let runtime = self
                    .session_runtime
                    .as_mut()
                    .ok_or_else(|| invalid("relational runtime has no active session"))?;
                self.compiled
                    .program
                    .apply_relation_deltas_in_place_session_runtime(&self.provider, runtime, deltas)
            };
            if let Err(err) = res {
                self.reset_session_state();
                return Err(err);
            }
            self.last_selected_actions = next_selected_actions;
            self.last_selected_click = next_selected_click;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn read_enabled_and_ablated(
        &mut self,
        action_role_width: Option<usize>,
        base_action_role_features: Option<&[u8]>,
        enabled_target: &BTreeSet<u64>,
        disabled_rule_id: Option<&str>,
        collect_provenance: bool,
        need_role_bytes: bool,
        caller_supplied_obj_patch: bool,
        action_filter: Option<u64>,
    ) -> Result<RelationalEvaluationPair> {
        let need_derived_tuples = disabled_rule_id.is_some();
        let included_actions = action_filter.map(|a| BTreeSet::from([a]));
        let enabled_defs = self.read_per_definition_outputs(
            collect_provenance,
            need_derived_tuples,
            caller_supplied_obj_patch,
            included_actions.as_ref(),
        )?;
        let enabled = assemble_scene_output_from_defs(
            &self.compiled.definitions,
            &self.compiled.definition_action_scopes,
            enabled_target,
            &enabled_defs,
            action_filter,
            action_role_width,
            base_action_role_features,
            need_role_bytes,
        )?;

        let Some(disabled_id) = disabled_rule_id else {
            return Ok(RelationalEvaluationPair {
                enabled,
                ablated: None,
                disabled_calls: 0,
                ablated_patch_mask: vec![false; GRID_PATCHES],
            });
        };

        // Run causal ablation via live GPU DRed retraction, then restore enabled_ids.
        let ablated_target = self.compiled.effective_enabled_indices(Some(disabled_id))?;
        let _ = self.set_enabled_ids(ablated_target.clone())?;
        let ablated_res = self.read_per_definition_outputs(
            collect_provenance,
            true,
            caller_supplied_obj_patch,
            included_actions.as_ref(),
        );
        // Always restore the session's active rule set before returning, even on read error.
        let restore_res = self.set_enabled_ids(enabled_target.clone());
        let ablated_defs = ablated_res?;
        restore_res?;

        let ablated = assemble_scene_output_from_defs(
            &self.compiled.definitions,
            &self.compiled.definition_action_scopes,
            &ablated_target,
            &ablated_defs,
            action_filter,
            action_role_width,
            base_action_role_features,
            need_role_bytes,
        )?;

        let disabled_calls = enabled
            .derived_tuples
            .difference(&ablated.derived_tuples)
            .count();
        let ablated_patch_mask = match (need_role_bytes, action_role_width) {
            (true, Some(width)) if width > 0 => {
                role_patch_diff_mask(width, &enabled.role_bytes, &ablated.role_bytes)
            }
            _ => vec![false; GRID_PATCHES],
        };
        Ok(RelationalEvaluationPair {
            enabled,
            ablated: Some(ablated),
            disabled_calls,
            ablated_patch_mask,
        })
    }

    /// Synchronize scene EDB facts + active rule set into the GPU DRed session, read the
    /// derived outputs, and optionally run a DRed-ablated pass for `disabled_rule_id`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_scene(
        &mut self,
        scene_facts: &SceneFacts,
        action: Option<GridAction>,
        current_frame: Option<&GridWorldFrame>,
        action_role_width: Option<usize>,
        base_action_role_features: Option<&[u8]>,
        disabled_rule_id: Option<&str>,
        collect_provenance: bool,
        need_role_bytes: bool,
    ) -> Result<RelationalEvaluationPair> {
        let enabled_target = self.compiled.effective_enabled_indices(None)?;
        let caller_supplied_obj_patch = scene_facts.relations.contains_key(OBJ_PATCH_PRED);
        let desired_actions: BTreeSet<u64> = action
            .map(|a| BTreeSet::from([a.id as u64]))
            .unwrap_or_default();
        let desired_click = action.and_then(|a| a.click.map(|(x, y)| (x as u64, y as u64)));
        let allow_superset = self.compiled.menu_batch_eligible
            && !desired_actions.is_empty()
            && !(collect_provenance && self.compiled.has_role_outputs());
        let (_, _, kept_superset) = self.sync_scene_edb(
            scene_facts,
            &desired_actions,
            desired_click,
            current_frame,
            &enabled_target,
            allow_superset,
        )?;
        let action_filter = if kept_superset {
            action.map(|a| a.id as u64)
        } else {
            None
        };
        self.read_enabled_and_ablated(
            action_role_width,
            base_action_role_features,
            &enabled_target,
            disabled_rule_id,
            collect_provenance,
            need_role_bytes,
            caller_supplied_obj_patch,
            action_filter,
        )
    }

    /// Evaluate a menu of actions sharing one static `scene_facts`: uses single-pass batched
    /// GPU evaluation when every definition is statically proven action-partitioned, or uploads
    /// static board EDB once and updates `selected_action` / `selected_click` via GPU DRed deltas.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_menu_shared_scene(
        &mut self,
        scene_facts: &SceneFacts,
        actions: &[GridAction],
        current_frame: Option<&GridWorldFrame>,
        action_role_width: Option<usize>,
        base_action_role_features: Option<&[u8]>,
        disabled_rule_id: Option<&str>,
        collect_provenance: bool,
        need_role_bytes: bool,
    ) -> Result<Vec<RelationalEvaluationPair>> {
        if actions.is_empty() {
            return Ok(Vec::new());
        }
        let enabled_target = self.compiled.effective_enabled_indices(None)?;
        let caller_supplied_obj_patch = scene_facts.relations.contains_key(OBJ_PATCH_PRED);
        let caller_owns_action = scene_facts.relations.contains_key(SELECTED_ACTION_PRED);
        let caller_owns_click = scene_facts.relations.contains_key(SELECTED_CLICK_PRED);
        let can_batch_menu = self.compiled.menu_batch_eligible
            && !caller_owns_action
            && !caller_owns_click
            && !(collect_provenance && self.compiled.has_role_outputs());

        if can_batch_menu {
            let menu_actions: BTreeSet<u64> = actions.iter().map(|a| a.id as u64).collect();
            let _ = self.sync_scene_edb(
                scene_facts,
                &menu_actions,
                None,
                current_frame,
                &enabled_target,
                true,
            )?;
            let need_derived_tuples = disabled_rule_id.is_some();
            let enabled_defs = self.read_per_definition_outputs(
                collect_provenance,
                need_derived_tuples,
                caller_supplied_obj_patch,
                Some(&menu_actions),
            )?;

            let ablated_bundle = if let Some(disabled_id) = disabled_rule_id {
                let ablated_target = self.compiled.effective_enabled_indices(Some(disabled_id))?;
                let _ = self.set_enabled_ids(ablated_target.clone())?;
                let ablated_res = self.read_per_definition_outputs(
                    collect_provenance,
                    true,
                    caller_supplied_obj_patch,
                    Some(&menu_actions),
                );
                // Always restore the session's active rule set before returning, even on read error.
                let restore_res = self.set_enabled_ids(enabled_target.clone());
                let ablated_defs = ablated_res?;
                restore_res?;
                Some((ablated_target, ablated_defs))
            } else {
                None
            };

            let mut results = Vec::with_capacity(actions.len());
            for &action in actions {
                let act_id = action.id as u64;
                let enabled = assemble_scene_output_from_defs(
                    &self.compiled.definitions,
                    &self.compiled.definition_action_scopes,
                    &enabled_target,
                    &enabled_defs,
                    Some(act_id),
                    action_role_width,
                    base_action_role_features,
                    need_role_bytes,
                )?;
                if let Some((ref ablated_target, ref ablated_defs)) = ablated_bundle {
                    let ablated = assemble_scene_output_from_defs(
                        &self.compiled.definitions,
                        &self.compiled.definition_action_scopes,
                        ablated_target,
                        ablated_defs,
                        Some(act_id),
                        action_role_width,
                        base_action_role_features,
                        need_role_bytes,
                    )?;
                    let disabled_calls = enabled
                        .derived_tuples
                        .difference(&ablated.derived_tuples)
                        .count();
                    let ablated_patch_mask = match (need_role_bytes, action_role_width) {
                        (true, Some(width)) if width > 0 => {
                            role_patch_diff_mask(width, &enabled.role_bytes, &ablated.role_bytes)
                        }
                        _ => vec![false; GRID_PATCHES],
                    };
                    results.push(RelationalEvaluationPair {
                        enabled,
                        ablated: Some(ablated),
                        disabled_calls,
                        ablated_patch_mask,
                    });
                } else {
                    results.push(RelationalEvaluationPair {
                        enabled,
                        ablated: None,
                        disabled_calls: 0,
                        ablated_patch_mask: vec![false; GRID_PATCHES],
                    });
                }
            }
            return Ok(results);
        }

        let first_actions = BTreeSet::from([actions[0].id as u64]);
        let first_click = actions[0].click.map(|(x, y)| (x as u64, y as u64));
        let (caller_owns_action, caller_owns_click, _) = self.sync_scene_edb(
            scene_facts,
            &first_actions,
            first_click,
            current_frame,
            &enabled_target,
            false,
        )?;
        let action_dependent = (self.compiled.uses_selected_action && !caller_owns_action)
            || (self.compiled.uses_selected_click && !caller_owns_click);

        let first = self.read_enabled_and_ablated(
            action_role_width,
            base_action_role_features,
            &enabled_target,
            disabled_rule_id,
            collect_provenance,
            need_role_bytes,
            caller_supplied_obj_patch,
            None,
        )?;
        if !action_dependent {
            return Ok(vec![first; actions.len()]);
        }

        let mut results = Vec::with_capacity(actions.len());
        results.push(first);
        for &action in &actions[1..] {
            self.update_selected_action_delta(action, caller_owns_action, caller_owns_click)?;
            results.push(self.read_enabled_and_ablated(
                action_role_width,
                base_action_role_features,
                &enabled_target,
                disabled_rule_id,
                collect_provenance,
                need_role_bytes,
                caller_supplied_obj_patch,
                None,
            )?);
        }
        Ok(results)
    }

    fn read_per_definition_outputs(
        &self,
        collect_provenance: bool,
        need_derived_tuples: bool,
        caller_supplied_obj_patch: bool,
        included_actions: Option<&BTreeSet<u64>>,
    ) -> Result<Vec<PerDefinitionSceneOutput>> {
        let store = self
            .session_runtime
            .as_ref()
            .ok_or_else(|| invalid("relational runtime has no materialized store"))?
            .materialized_store();

        let num_defs = self.compiled.definitions.len();
        let mut per_def: Vec<PerDefinitionSceneOutput> =
            vec![PerDefinitionSceneOutput::default(); num_defs];
        let mut downloaded_trace_rows: BTreeMap<String, Vec<Vec<i128>>> = BTreeMap::new();
        let mut skipped_trace_rels: BTreeSet<String> = BTreeSet::new();

        for (idx, (def, output)) in self
            .compiled
            .definitions
            .iter()
            .zip(&self.compiled.outputs)
            .enumerate()
        {
            if let Some(actions) = included_actions {
                if let DefinitionMenuActionScope::SingleActionConstant(k) =
                    self.compiled.definition_action_scopes[idx]
                {
                    if !actions.contains(&k) {
                        continue;
                    }
                }
            }
            let out = &mut per_def[idx];
            match output {
                CompiledDefinitionOutput::Role {
                    def_pred,
                    patch_pred,
                } => {
                    let mut obj_ids: Vec<u64> = if let Some(buf) = store.get(def_pred) {
                        self.provider.download_column::<u64>(buf, 0)?
                    } else {
                        Vec::new()
                    };
                    obj_ids.sort_unstable();
                    obj_ids.dedup();

                    let raw_patch_pairs: Vec<(u64, u64)> = if let Some(buf) = store.get(patch_pred)
                    {
                        download_u64_pair(&self.provider, buf)?
                    } else {
                        Vec::new()
                    };
                    let patch_pairs = resolve_role_patch_pairs(
                        &obj_ids,
                        raw_patch_pairs,
                        caller_supplied_obj_patch,
                    )?;

                    if need_derived_tuples {
                        for &o in &obj_ids {
                            out.derived_tuples
                                .push(("role".to_string(), vec![i128::from(o)]));
                        }
                    }
                    if !obj_ids.is_empty() || !patch_pairs.is_empty() {
                        out.fired = true;
                        let proof_count = patch_pairs.len().max(obj_ids.len());
                        let proof_traces = if collect_provenance {
                            let clauses = &self.compiled.target_clauses[idx];
                            for clause in clauses {
                                for atom in clause
                                    .positive_atoms
                                    .iter()
                                    .chain(clause.negative_atoms.iter())
                                {
                                    let rel = &atom.runtime_predicate;
                                    if downloaded_trace_rows.contains_key(rel)
                                        || skipped_trace_rels.contains(rel)
                                    {
                                        continue;
                                    }
                                    if let Some(buf) = store.get(rel) {
                                        match download_relation_rows(&self.provider, buf)? {
                                            Some(rows) => {
                                                downloaded_trace_rows.insert(rel.clone(), rows);
                                            }
                                            None => {
                                                skipped_trace_rels.insert(rel.clone());
                                            }
                                        }
                                    } else {
                                        downloaded_trace_rows.insert(rel.clone(), Vec::new());
                                    }
                                }
                            }
                            extract_rule_proof_traces(
                                clauses,
                                &obj_ids,
                                &patch_pairs,
                                &downloaded_trace_rows,
                            )
                        } else {
                            Vec::new()
                        };
                        out.provenance = Some(RelationalRuleProvenance {
                            rule_id: def.rule_id.clone(),
                            digest: def.digest.clone(),
                            role_slot: def.role_slot,
                            kind: def.kind,
                            confidence_bp: def.confidence_bp,
                            object_ids: obj_ids,
                            proof_count,
                            proof_traces,
                        });
                    }
                    out.role_patches = patch_pairs;
                }
                CompiledDefinitionOutput::Predicate { def_pred } => {
                    if let Some(buf) = store.get(def_pred) {
                        if need_derived_tuples {
                            let rows =
                                download_relation_rows(&self.provider, buf)?.unwrap_or_default();
                            if !rows.is_empty() {
                                out.fired = true;
                                let mut obj_ids: Vec<u64> = rows
                                    .iter()
                                    .filter_map(|row| {
                                        row.first().and_then(|&v| u64::try_from(v).ok())
                                    })
                                    .collect();
                                obj_ids.sort_unstable();
                                obj_ids.dedup();
                                let proof_count = rows.len();
                                for row in rows {
                                    out.derived_tuples.push(("predicate".to_string(), row));
                                }
                                out.provenance = Some(RelationalRuleProvenance {
                                    rule_id: def.rule_id.clone(),
                                    digest: def.digest.clone(),
                                    role_slot: def.role_slot,
                                    kind: def.kind,
                                    confidence_bp: def.confidence_bp,
                                    object_ids: obj_ids,
                                    proof_count,
                                    proof_traces: Vec::new(),
                                });
                            }
                        } else {
                            let row_count = self.provider.device_row_count(buf)?;
                            if row_count > 0 {
                                out.fired = true;
                                let obj_ids =
                                    download_first_column_u64(&self.provider, buf, row_count)?;
                                out.provenance = Some(RelationalRuleProvenance {
                                    rule_id: def.rule_id.clone(),
                                    digest: def.digest.clone(),
                                    role_slot: def.role_slot,
                                    kind: def.kind,
                                    confidence_bp: def.confidence_bp,
                                    object_ids: obj_ids,
                                    proof_count: row_count,
                                    proof_traces: Vec::new(),
                                });
                            }
                        }
                    }
                }
                CompiledDefinitionOutput::Effect { effect_preds } => {
                    let mut proof_count = 0usize;
                    let mut obj_ids = Vec::new();
                    for &(eff_kind, ref pred_name) in effect_preds {
                        let Some(buf) = store.get(pred_name) else {
                            continue;
                        };
                        match eff_kind {
                            EffectPredicateKind::RelationalRoute => {
                                for (dst_cell, src_cell, weight_bp) in
                                    download_u64_triple(&self.provider, buf)?
                                {
                                    if dst_cell >= GRID_CELLS as u64
                                        || src_cell >= GRID_CELLS as u64
                                    {
                                        return Err(invalid(format!(
                                            "relational_route ({dst_cell}, {src_cell}) out of range 0..{GRID_CELLS}"
                                        )));
                                    }
                                    if weight_bp > u64::from(MAX_CONFIDENCE_BP) {
                                        return Err(invalid(format!(
                                            "relational_route weight_bp {weight_bp} exceeds {MAX_CONFIDENCE_BP}"
                                        )));
                                    }
                                    proof_count += 1;
                                    obj_ids.push(dst_cell);
                                    if need_derived_tuples {
                                        out.derived_tuples.push((
                                            eff_kind.predicate_name().to_string(),
                                            vec![
                                                i128::from(dst_cell),
                                                i128::from(src_cell),
                                                i128::from(weight_bp),
                                            ],
                                        ));
                                    }
                                    out.effects.push(DerivedRelationalEffect::RelationalRoute {
                                        rule_id: def.rule_id.clone(),
                                        dst_cell,
                                        src_cell,
                                        weight_bp,
                                        confidence_bp: def.confidence_bp,
                                    });
                                }
                            }
                            EffectPredicateKind::RelationalValue => {
                                for (dst_cell, value, weight_bp) in
                                    download_u64_triple(&self.provider, buf)?
                                {
                                    if dst_cell >= GRID_CELLS as u64 {
                                        return Err(invalid(format!(
                                            "relational_value dst_cell {dst_cell} out of range 0..{GRID_CELLS}"
                                        )));
                                    }
                                    if value >= GRID_COLORS as u64 {
                                        return Err(invalid(format!(
                                            "relational_value value {value} out of range 0..{GRID_COLORS}"
                                        )));
                                    }
                                    if weight_bp > u64::from(MAX_CONFIDENCE_BP) {
                                        return Err(invalid(format!(
                                            "relational_value weight_bp {weight_bp} exceeds {MAX_CONFIDENCE_BP}"
                                        )));
                                    }
                                    proof_count += 1;
                                    obj_ids.push(dst_cell);
                                    if need_derived_tuples {
                                        out.derived_tuples.push((
                                            eff_kind.predicate_name().to_string(),
                                            vec![
                                                i128::from(dst_cell),
                                                i128::from(value),
                                                i128::from(weight_bp),
                                            ],
                                        ));
                                    }
                                    out.effects.push(DerivedRelationalEffect::RelationalValue {
                                        rule_id: def.rule_id.clone(),
                                        dst_cell,
                                        value,
                                        weight_bp,
                                        confidence_bp: def.confidence_bp,
                                    });
                                }
                            }
                        }
                    }
                    if proof_count > 0 {
                        out.fired = true;
                        obj_ids.sort_unstable();
                        obj_ids.dedup();
                        out.provenance = Some(RelationalRuleProvenance {
                            rule_id: def.rule_id.clone(),
                            digest: def.digest.clone(),
                            role_slot: def.role_slot,
                            kind: def.kind,
                            confidence_bp: def.confidence_bp,
                            object_ids: obj_ids,
                            proof_count,
                            proof_traces: Vec::new(),
                        });
                    }
                }
                CompiledDefinitionOutput::Hazard { pred } => {
                    let rows = if let Some(buf) = store.get(pred) {
                        download_u64_pair(&self.provider, buf)?
                    } else {
                        Vec::new()
                    };
                    if !rows.is_empty() {
                        out.fired = true;
                        let proof_count = rows.len();
                        for (action_id, risk_bp) in rows {
                            if need_derived_tuples {
                                out.derived_tuples.push((
                                    HAZARD_FLAG_PRED.to_string(),
                                    vec![i128::from(action_id), i128::from(risk_bp)],
                                ));
                            }
                            out.hazards.push(DerivedRelationalHazard {
                                rule_id: def.rule_id.clone(),
                                action_id,
                                risk_bp,
                                confidence_bp: def.confidence_bp,
                            });
                        }
                        out.provenance = Some(RelationalRuleProvenance {
                            rule_id: def.rule_id.clone(),
                            digest: def.digest.clone(),
                            role_slot: def.role_slot,
                            kind: def.kind,
                            confidence_bp: def.confidence_bp,
                            object_ids: Vec::new(),
                            proof_count,
                            proof_traces: Vec::new(),
                        });
                    }
                }
                CompiledDefinitionOutput::Subgoal { pred } => {
                    let rows = if let Some(buf) = store.get(pred) {
                        download_u64_pair(&self.provider, buf)?
                    } else {
                        Vec::new()
                    };
                    if !rows.is_empty() {
                        out.fired = true;
                        let proof_count = rows.len();
                        for (goal_id, score_bp) in rows {
                            if need_derived_tuples {
                                out.derived_tuples.push((
                                    SUBGOAL_SATISFIED_PRED.to_string(),
                                    vec![i128::from(goal_id), i128::from(score_bp)],
                                ));
                            }
                            out.subgoals.push(DerivedRelationalSubgoal {
                                rule_id: def.rule_id.clone(),
                                goal_id,
                                score_bp,
                                confidence_bp: def.confidence_bp,
                            });
                        }
                        out.provenance = Some(RelationalRuleProvenance {
                            rule_id: def.rule_id.clone(),
                            digest: def.digest.clone(),
                            role_slot: def.role_slot,
                            kind: def.kind,
                            confidence_bp: def.confidence_bp,
                            object_ids: Vec::new(),
                            proof_count,
                            proof_traces: Vec::new(),
                        });
                    }
                }
            }
        }

        Ok(per_def)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_def(
        rule_id: &str,
        source: &str,
        role_slot: usize,
        parents: &[&str],
    ) -> RelationalDefinition {
        let parent_rule_ids: Vec<String> = parents.iter().map(|s| (*s).to_string()).collect();
        let digest =
            RelationalDefinition::compute_digest(rule_id, source, role_slot, &parent_rule_ids)
                .unwrap();
        RelationalDefinition {
            rule_id: rule_id.to_string(),
            source: source.to_string(),
            role_slot,
            parent_rule_ids,
            active: true,
            kind: RelationalDefinitionKind::Role,
            confidence_bp: DEFAULT_CONFIDENCE_BP,
            digest,
        }
    }

    fn sample_typed_def(
        rule_id: &str,
        source: &str,
        kind: RelationalDefinitionKind,
        parents: &[&str],
        confidence_bp: u32,
    ) -> RelationalDefinition {
        let parent_rule_ids: Vec<String> = parents.iter().map(|s| (*s).to_string()).collect();
        let digest = RelationalDefinition::compute_digest_with_kind(
            rule_id,
            source,
            0,
            &parent_rule_ids,
            kind,
        )
        .unwrap();
        RelationalDefinition {
            rule_id: rule_id.to_string(),
            source: source.to_string(),
            role_slot: 0,
            parent_rule_ids,
            active: true,
            kind,
            confidence_bp,
            digest,
        }
    }

    #[test]
    fn compiles_multiple_fires_definitions_and_parent_composition() {
        let r0 = sample_def(
            "moving_block",
            "pred obj_color(u64, u64).\npred fires(u64).\nfires(O) :- obj_color(O, 2).",
            0,
            &[],
        );
        let r1 = sample_def(
            "pushed_neighbor",
            "pred adjacent(u64, u64).\npred fires(u64).\nfires(B) :- moving_block(A), adjacent(A, B).",
            1,
            &["moving_block"],
        );
        let compiled = compile_relational_program(&[r0, r1], Some(4)).unwrap();
        assert!(compiled.edb_relations.contains("obj_patch"));
        assert!(compiled.edb_relations.contains("obj_color"));
        assert!(compiled.edb_relations.contains("adjacent"));
        assert!(!compiled.edb_relations.contains("moving_block"));
        assert!(!compiled.edb_relations.contains(RULE_ENABLED_PRED));
        assert_eq!(compiled.transitive_ancestors[1], BTreeSet::from([0]));
        assert_eq!(compiled.transitive_descendants[0], BTreeSet::from([1]));
    }

    #[test]
    fn disabling_parent_cascades_to_transitive_descendants() {
        let mut defs = vec![
            sample_def("r_base", "pred tag(u64).\nfires(X) :- tag(X).", 0, &[]),
            sample_def(
                "r_mid",
                "pred link(u64, u64).\nfires(Y) :- r_base(X), link(X, Y).",
                1,
                &["r_base"],
            ),
            sample_def(
                "r_top",
                "pred link(u64, u64).\nfires(Z) :- r_mid(Y), link(Y, Z).",
                2,
                &["r_mid"],
            ),
        ];
        let compiled = compile_relational_program(&defs, Some(4)).unwrap();
        assert_eq!(
            compiled.effective_enabled_indices(None).unwrap(),
            BTreeSet::from([0, 1, 2])
        );
        assert_eq!(
            compiled.effective_enabled_indices(Some("r_base")).unwrap(),
            BTreeSet::new()
        );
        assert_eq!(
            compiled.effective_enabled_indices(Some("r_mid")).unwrap(),
            BTreeSet::from([0])
        );
        assert_eq!(
            compiled.effective_enabled_indices(Some("r_top")).unwrap(),
            BTreeSet::from([0, 1])
        );

        defs[1].active = false;
        let compiled_inactive = compile_relational_program(&defs, Some(4)).unwrap();
        assert_eq!(
            compiled_inactive.effective_active_rule_ids(),
            vec!["r_base"]
        );
    }

    #[test]
    fn rejects_invalid_definitions_cycles_and_out_of_bounds_slots() {
        let r0 = sample_def("r0", "pred a(u64).\nfires(X) :- a(X).", 0, &[]);
        let role = RelationalDefinitionKind::Role;
        let bp = DEFAULT_CONFIDENCE_BP;
        // Role slot out of bounds.
        assert!(validate_new_definition(
            &[],
            "r0",
            "pred a(u64).\nfires(X) :- a(X).",
            Some(4),
            vec![],
            role,
            bp,
            Some(4)
        )
        .is_err());
        // Missing action_role_width for Role.
        assert!(validate_new_definition(
            &[],
            "r0",
            "pred a(u64).\nfires(X) :- a(X).",
            Some(0),
            vec![],
            role,
            bp,
            None
        )
        .is_err());
        // Missing role_slot for Role.
        assert!(validate_new_definition(
            &[],
            "r0",
            "pred a(u64).\nfires(X) :- a(X).",
            None,
            vec![],
            role,
            bp,
            Some(4)
        )
        .is_err());
        // Out-of-range confidence_bp.
        assert!(validate_new_definition(
            &[],
            "r0",
            "pred a(u64).\nfires(X) :- a(X).",
            Some(0),
            vec![],
            role,
            10_001,
            Some(4)
        )
        .is_err());
        // Duplicate rule_id.
        assert!(validate_new_definition(
            &[r0.clone()],
            "r0",
            "pred a(u64).\nfires(X) :- a(X).",
            Some(1),
            vec![],
            role,
            bp,
            Some(4)
        )
        .is_err());
        // Unknown parent.
        assert!(validate_new_definition(
            &[r0.clone()],
            "r1",
            "pred a(u64).\nfires(X) :- a(X).",
            Some(1),
            vec!["missing".into()],
            role,
            bp,
            Some(4)
        )
        .is_err());
        // Cyclic parent_rule_ids on snapshot restore.
        let c0 = sample_def("c0", "pred a(u64).\nfires(X) :- a(X).", 0, &["c1"]);
        let c1 = sample_def("c1", "pred a(u64).\nfires(X) :- a(X).", 1, &["c0"]);
        assert!(compile_relational_program(&[c0, c1], Some(4)).is_err());
        // Tampered digest.
        let mut tampered = r0.clone();
        tampered.digest = "0".repeat(64);
        assert!(compile_relational_program(&[tampered], Some(4)).is_err());
        // Invalid syntax fails closed.
        assert!(validate_new_definition(
            &[],
            "bad",
            "not valid datalog :::",
            Some(0),
            vec![],
            role,
            bp,
            Some(4)
        )
        .is_err());
        // Non-unary output fails closed for Role.
        assert!(validate_new_definition(
            &[],
            "bad2",
            "pred a(u64, u64).\npair(X, Y) :- a(X, Y).",
            Some(0),
            vec![],
            role,
            bp,
            Some(4)
        )
        .is_err());
        // Reserved rule_id names and reserved predicate prefixes fail closed.
        for reserved in [
            "fires",
            "obj_patch",
            "selected_action",
            "selected_click",
            "relational_route",
            "relational_value",
            "hazard_flag",
            "subgoal_satisfied",
            "__xlog_bad",
        ] {
            assert!(validate_new_definition(
                &[],
                reserved,
                "pred a(u64).\nfires(X) :- a(X).",
                Some(0),
                vec![],
                role,
                bp,
                Some(4)
            )
            .is_err());
        }
        assert!(validate_new_definition(
            &[],
            "bad_ref",
            "pred __xlog_rule_enabled(u64).\nfires(X) :- __xlog_rule_enabled(X).",
            Some(0),
            vec![],
            role,
            bp,
            Some(4)
        )
        .is_err());
        assert!(validate_new_definition(
            &[],
            "redef_patch",
            "pred a(u64).\nobj_patch(X, 0) :- a(X).\nfires(X) :- a(X).",
            Some(0),
            vec![],
            role,
            bp,
            Some(4)
        )
        .is_err());
    }

    #[test]
    fn compiles_recursive_stratified_definition_with_local_auxiliary_head() {
        let rec = sample_def(
            "rel_reach_source",
            concat!(
                "pred seed(u64).\n",
                "pred link(u64, u64).\n",
                "pred reach(u64).\n",
                "reach(X) :- seed(X).\n",
                "reach(Y) :- reach(X), link(X, Y).\n",
                "fires(X) :- reach(X).\n",
            ),
            2,
            &[],
        );
        let compiled = compile_relational_program(&[rec], Some(4)).unwrap();
        assert!(compiled.edb_relations.contains("seed"));
        assert!(compiled.edb_relations.contains("link"));
        assert!(compiled.edb_relations.contains("obj_patch"));
        assert!(!compiled.edb_relations.contains("reach"));
        assert_eq!(compiled.target_clauses[0].len(), 1);
    }

    #[test]
    fn localized_role_projection_writes_strictly_to_object_patches() {
        let defs = vec![
            sample_def("r0", "pred a(u64).\nfires(X) :- a(X).", 1, &[]),
            sample_def("r1", "pred a(u64).\nfires(X) :- a(X).", 3, &[]),
        ];
        // Pre-populate channel 0 (unowned) with 0.25 and channel 1 (owned) with stale 9.0.
        let mut base = vec![0.0f32; GRID_PATCHES * 4];
        for p in 0..GRID_PATCHES {
            base[p * 4] = 0.25;
            base[p * 4 + 1] = 9.0;
        }
        let base_bytes: Vec<u8> = base.iter().flat_map(|v| v.to_le_bytes()).collect();

        let all_active = BTreeSet::from([0u64, 1u64]);
        let (bytes, mask) = build_localized_role_bytes(
            4,
            &defs,
            &all_active,
            Some(&base_bytes),
            &[vec![(7, 10), (7, 42)], vec![(9, 1023)]],
        )
        .unwrap();

        let vals: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        for p in 0..GRID_PATCHES {
            assert_eq!(vals[p * 4], 0.25, "unowned channel 0 must be preserved");
            assert_eq!(vals[p * 4 + 2], 0.0, "unused channel 2 stays zero");
            let expected_r0 = if p == 10 || p == 42 { 1.0 } else { 0.0 };
            let expected_r1 = if p == 1023 { 1.0 } else { 0.0 };
            assert_eq!(
                vals[p * 4 + 1],
                expected_r0,
                "strict locality on slot 1 at patch {p}"
            );
            assert_eq!(
                vals[p * 4 + 3],
                expected_r1,
                "strict locality on slot 3 at patch {p}"
            );
            assert_eq!(mask[p], p == 10 || p == 42 || p == 1023);
        }

        // Out-of-bounds patch >= 1024 fails closed.
        assert!(build_localized_role_bytes(
            4,
            &defs,
            &all_active,
            None,
            &[vec![(1, 1024)], vec![]]
        )
        .is_err());
    }

    #[test]
    fn disabling_rule_matches_parent_model_bit_for_bit() {
        let r0 = sample_def("r0", "pred a(u64).\nfires(X) :- a(X).", 0, &[]);
        let r1 = sample_def("r1", "pred b(u64).\nfires(X) :- b(X).", 1, &[]);
        let mut base = vec![0.0f32; GRID_PATCHES * 4];
        for p in 0..GRID_PATCHES {
            base[p * 4 + 1] = 0.5;
            base[p * 4 + 2] = 0.75;
        }
        let base_bytes: Vec<u8> = base.iter().flat_map(|v| v.to_le_bytes()).collect();

        // Parent with only [r0] active vs child with [r0, r1] when r1 is disabled.
        let (parent_none, parent_mask_none) = build_localized_role_bytes(
            4,
            &[r0.clone()],
            &BTreeSet::from([0u64]),
            None,
            &[vec![(3, 17)]],
        )
        .unwrap();
        let (child_disabled_none, child_mask_none) = build_localized_role_bytes(
            4,
            &[r0.clone(), r1.clone()],
            &BTreeSet::from([0u64]),
            None,
            &[vec![(3, 17)], vec![]],
        )
        .unwrap();
        assert_eq!(parent_none, child_disabled_none);
        assert_eq!(parent_mask_none, child_mask_none);

        // Even with external baseline features on r1's slot, disabling r1 preserves parent bytes.
        let (parent_base, parent_mask_base) = build_localized_role_bytes(
            4,
            &[r0.clone()],
            &BTreeSet::from([0u64]),
            Some(&base_bytes),
            &[vec![(3, 17)]],
        )
        .unwrap();
        let (child_disabled_base, child_mask_base) = build_localized_role_bytes(
            4,
            &[r0, r1],
            &BTreeSet::from([0u64]),
            Some(&base_bytes),
            &[vec![(3, 17)], vec![]],
        )
        .unwrap();
        assert_eq!(parent_base, child_disabled_base);
        assert_eq!(parent_mask_base, child_mask_base);
    }

    #[test]
    fn extracts_grounded_proof_traces_with_parent_and_negation() {
        let r0 = sample_def(
            "moving_block",
            "pred obj_color(u64, u64).\npred fires(u64).\nfires(O) :- obj_color(O, 2).",
            0,
            &[],
        );
        let r1 = sample_def(
            "pushed_neighbor",
            "pred adjacent(u64, u64).\npred blocked(u64).\npred fires(u64).\nfires(B) :- moving_block(A), adjacent(A, B), not blocked(B).",
            1,
            &["moving_block"],
        );
        let compiled = compile_relational_program(&[r0, r1], Some(4)).unwrap();
        let mut rel_rows = BTreeMap::new();
        rel_rows.insert("moving_block".to_string(), vec![vec![3]]);
        rel_rows.insert("adjacent".to_string(), vec![vec![3, 7], vec![3, 9]]);
        rel_rows.insert("blocked".to_string(), vec![vec![9]]);

        let traces = extract_rule_proof_traces(
            &compiled.target_clauses[1],
            &[7],
            &[(7, 42), (7, 43)],
            &rel_rows,
        );
        assert_eq!(traces.len(), 1);
        assert_eq!(traces[0].object_id, 7);
        assert_eq!(traces[0].patches, vec![42, 43]);
        assert_eq!(
            traces[0].supporting_facts,
            vec![
                "moving_block(3)",
                "adjacent(3, 7)",
                "not blocked(7)",
                "obj_patch(7, 42)",
                "obj_patch(7, 43)",
            ]
        );
    }

    #[test]
    fn disabled_scope_parsing_and_role_diff_mask() {
        assert_eq!(DisabledScope::parse("all").unwrap(), DisabledScope::All);
        assert_eq!(
            DisabledScope::parse("memory").unwrap(),
            DisabledScope::Memory
        );
        assert_eq!(
            DisabledScope::parse("readout").unwrap(),
            DisabledScope::Readout
        );
        assert!(DisabledScope::parse("invalid").is_err());

        let defs = vec![sample_def("r0", "pred a(u64).\nfires(X) :- a(X).", 0, &[])];
        let (on_bytes, _) = build_localized_role_bytes(
            2,
            &defs,
            &BTreeSet::from([0u64]),
            None,
            &[vec![(1, 5), (2, 99)]],
        )
        .unwrap();
        let (off_bytes, _) =
            build_localized_role_bytes(2, &defs, &BTreeSet::new(), None, &[vec![]]).unwrap();
        let diff = role_patch_diff_mask(2, &on_bytes, &off_bytes);
        assert_eq!(diff.len(), GRID_PATCHES);
        assert_eq!(diff.iter().filter(|&&b| b).count(), 2);
        assert!(diff[5] && diff[99]);
    }

    #[test]
    fn legacy_relational_definition_json_deserializes_with_defaults_and_matching_digest() {
        let rule_id = "legacy_role";
        let source = "pred a(u64).\nfires(X) :- a(X).";
        let role_slot = 2usize;
        let parents: Vec<String> = Vec::new();
        let legacy_digest =
            spatial_digest(&(rule_id, source, role_slot, &parents)).expect("legacy digest");
        let legacy_json = serde_json::json!({
            "rule_id": rule_id,
            "source": source,
            "role_slot": role_slot,
            "active": true,
            "digest": legacy_digest,
        });
        let restored: RelationalDefinition =
            serde_json::from_value(legacy_json).expect("legacy JSON must deserialize cleanly");
        assert_eq!(restored.kind, RelationalDefinitionKind::Role);
        assert_eq!(restored.confidence_bp, DEFAULT_CONFIDENCE_BP);
        let compiled = compile_relational_program(&[restored], Some(4)).unwrap();
        assert_eq!(compiled.definitions[0].kind, RelationalDefinitionKind::Role);
    }

    #[test]
    fn compiles_typed_predicate_effect_hazard_subgoal_chain_without_action_role_width() {
        let p_actor = sample_typed_def(
            "active_pair",
            concat!(
                "pred cell_tag(u64, u64).\n",
                "pred selected_action(u64).\n",
                "pred active_pair(u64, u64).\n",
                "active_pair(Dst, Src) :- cell_tag(Src, 1), selected_action(4), Dst is Src + cast(1, u64).\n",
            ),
            RelationalDefinitionKind::Predicate,
            &[],
            9000,
        );
        let p_eff = sample_typed_def(
            "route_and_set",
            concat!(
                "pred relational_route(u64, u64, u64).\n",
                "pred relational_value(u64, u64, u64).\n",
                "relational_route(Dst, Src, 9000) :- active_pair(Dst, Src).\n",
                "relational_value(Src, 0, 8000) :- active_pair(_, Src).\n",
            ),
            RelationalDefinitionKind::Effect,
            &["active_pair"],
            9500,
        );
        let p_haz = sample_typed_def(
            "boundary_hazard",
            concat!(
                "pred danger(u64).\n",
                "pred selected_action(u64).\n",
                "pred hazard_flag(u64, u64).\n",
                "hazard_flag(A, 9000) :- selected_action(A), danger(A).\n",
            ),
            RelationalDefinitionKind::Hazard,
            &[],
            8500,
        );
        let p_sub = sample_typed_def(
            "reach_goal",
            concat!(
                "pred on_goal(u64).\n",
                "pred subgoal_satisfied(u64, u64).\n",
                "subgoal_satisfied(1, 10000) :- active_pair(Dst, _), on_goal(Dst).\n",
            ),
            RelationalDefinitionKind::Subgoal,
            &["active_pair"],
            8000,
        );

        // Compiles cleanly even with action_role_width = None (no Role definitions present).
        let compiled = compile_relational_program(&[p_actor, p_eff, p_haz, p_sub], None).unwrap();
        assert!(compiled.uses_selected_action);
        assert!(!compiled.uses_selected_click);
        assert!(compiled.edb_relations.contains("selected_action"));
        assert!(compiled.edb_relations.contains("cell_tag"));
        assert!(!compiled.edb_relations.contains("active_pair"));
        assert!(!compiled.edb_relations.contains("obj_patch"));
        // Retracting parent Predicate cascades to both Effect and Subgoal descendants.
        assert_eq!(
            compiled
                .effective_enabled_indices(Some("active_pair"))
                .unwrap(),
            BTreeSet::from([2])
        );
    }

    #[test]
    fn non_role_definitions_never_clear_action_role_channels() {
        let eff = sample_typed_def(
            "eff_route",
            "pred cell_tag(u64, u64).\npred relational_route(u64, u64, u64).\nrelational_route(U, U, 5000) :- cell_tag(U, 1).",
            RelationalDefinitionKind::Effect,
            &[],
            9000,
        );
        let mut base = vec![0.0f32; GRID_PATCHES * 3];
        for p in 0..GRID_PATCHES {
            base[p * 3] = 0.75;
        }
        let base_bytes: Vec<u8> = base.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (out_bytes, mask) = build_localized_role_bytes(
            3,
            &[eff],
            &BTreeSet::from([0u64]),
            Some(&base_bytes),
            &[vec![]],
        )
        .unwrap();
        assert_eq!(
            out_bytes, base_bytes,
            "Effect rule must not overwrite role_slot 0"
        );
        assert!(mask.iter().all(|&b| !b));
    }

    #[test]
    fn typed_definition_validation_rejects_mismatched_kinds_and_arities() {
        // Predicate arity > 4 fails closed.
        assert!(validate_new_definition(
            &[],
            "wide_pred",
            "pred a(u64).\nwide_pred(X, X, X, X, X) :- a(X).",
            None,
            vec![],
            RelationalDefinitionKind::Predicate,
            8000,
            None,
        )
        .is_err());
        // Effect deriving hazard_flag fails closed.
        assert!(validate_new_definition(
            &[],
            "wrong_eff",
            "pred a(u64).\nhazard_flag(X, 5000) :- a(X).",
            None,
            vec![],
            RelationalDefinitionKind::Effect,
            8000,
            None,
        )
        .is_err());
        // Effect with wrong relational_route schema (i64 instead of u64) fails closed.
        assert!(validate_new_definition(
            &[],
            "bad_eff_schema",
            "pred a(u64).\npred relational_route(u64, i64, u64).\nrelational_route(X, 1, 5000) :- a(X).",
            None,
            vec![],
            RelationalDefinitionKind::Effect,
            8000,
            None,
        )
        .is_err());
        // Hazard missing hazard_flag fails closed.
        assert!(validate_new_definition(
            &[],
            "bad_haz",
            "pred a(u64).\nfires(X) :- a(X).",
            None,
            vec![],
            RelationalDefinitionKind::Hazard,
            8000,
            None,
        )
        .is_err());
        // Subgoal deriving effect fails closed.
        assert!(validate_new_definition(
            &[],
            "bad_sub",
            "pred a(u64).\nrelational_value(X, 0, 5000) :- a(X).",
            None,
            vec![],
            RelationalDefinitionKind::Subgoal,
            8000,
            None,
        )
        .is_err());
    }

    #[test]
    fn compiles_signed_arithmetic_rotation_and_aggregate_cellular_automaton_effects() {
        let rotate_def = validate_new_definition(
            &[],
            "rotate_90_cw",
            concat!(
                "pred cell(u64, i64, i64, u64).\n",
                "pred pivot(i64, i64).\n",
                "pred rot_coord(u64, i64, i64).\n",
                "pred relational_route(u64, u64, u64).\n",
                "rot_coord(Src, DstX, DstY) :-\n",
                "    cell(Src, X, Y, Val), Val != 0,\n",
                "    pivot(Cx, Cy),\n",
                "    DstX is Cx - (Y - Cy),\n",
                "    DstY is Cy + (X - Cx).\n",
                "relational_route(Dst, Src, 10000) :-\n",
                "    rot_coord(Src, DstX, DstY),\n",
                "    cell(Dst, DstX, DstY, _).\n",
            ),
            None,
            vec![],
            RelationalDefinitionKind::Effect,
            9000,
            None,
        )
        .unwrap();
        let life_def = validate_new_definition(
            std::slice::from_ref(&rotate_def),
            "neighbor_count_birth",
            concat!(
                "pred cell(u64, i64, i64, u64).\n",
                "pred neighbor(u64, u64).\n",
                "pred live_neighbors(u64, u64).\n",
                "pred relational_value(u64, u64, u64).\n",
                "live_neighbors(Dst, count(Src)) :- neighbor(Dst, Src), cell(Src, _, _, 1).\n",
                "relational_value(Dst, 1, 10000) :- cell(Dst, _, _, 0), live_neighbors(Dst, 3).\n",
            ),
            None,
            vec![],
            RelationalDefinitionKind::Effect,
            9500,
            None,
        )
        .unwrap();

        let compiled = compile_relational_program(&[rotate_def, life_def], None).unwrap();
        assert!(compiled.edb_relations.contains("cell"));
        assert!(compiled.edb_relations.contains("pivot"));
        assert!(compiled.edb_relations.contains("neighbor"));
    }

    #[test]
    fn direct_role_cell_to_patch_projection_without_obj_patch_and_legacy_override() {
        // Without obj_patch in scene_facts, Role(U) projects cell U in 0..4096 directly.
        let cell_a = 2 * (GRID_SIDE as u64) + 4; // (4, 2) -> patch (2, 1) = 34
        let cell_b = 63 * (GRID_SIDE as u64) + 63; // (63, 63) -> patch (31, 31) = 1023
        let direct = resolve_role_patch_pairs(&[cell_a, cell_b], vec![], false).unwrap();
        assert_eq!(direct, vec![(cell_a, 34), (cell_b, 1023)]);

        // Out-of-range cell ID without obj_patch fails closed.
        assert!(resolve_role_patch_pairs(&[GRID_CELLS as u64], vec![], false).is_err());

        // When caller supplies obj_patch, obj_patch pairs take precedence (even for IDs >= 4096).
        let legacy = resolve_role_patch_pairs(&[99_999], vec![(99_999, 17)], true).unwrap();
        assert_eq!(legacy, vec![(99_999, 17)]);
    }

    #[test]
    fn compiled_relational_program_emits_no_redundant_query_rules() {
        let p_def = validate_new_definition(
            &[],
            "active_cell",
            "pred cell_color(u64, u64).\npred masked(u64).\nactive_cell(X) :- cell_color(X, 2), not masked(X).",
            None,
            vec![],
            RelationalDefinitionKind::Predicate,
            9000,
            Some(2),
        )
        .unwrap();
        let e_def = validate_new_definition(
            std::slice::from_ref(&p_def),
            "active_eff",
            "pred active_cell(u64).\nrelational_route(X, X, 9000) :- active_cell(X), selected_action(1).",
            None,
            vec!["active_cell".to_string()],
            RelationalDefinitionKind::Effect,
            9000,
            Some(2),
        )
        .unwrap();
        let r_def = validate_new_definition(
            &[p_def.clone(), e_def.clone()],
            "active_role",
            "pred active_cell(u64).\nfires(X) :- active_cell(X).",
            Some(0),
            vec!["active_cell".to_string()],
            RelationalDefinitionKind::Role,
            8000,
            Some(2),
        )
        .unwrap();
        let h_def = validate_new_definition(
            &[p_def.clone(), e_def.clone(), r_def.clone()],
            "border_haz",
            "pred at_border(u64).\nhazard_flag(A, 9500) :- at_border(_), selected_action(A).",
            None,
            vec![],
            RelationalDefinitionKind::Hazard,
            8000,
            Some(2),
        )
        .unwrap();
        let s_def = validate_new_definition(
            &[p_def.clone(), e_def.clone(), r_def.clone(), h_def.clone()],
            "goal_sub",
            "pred active_cell(u64).\nsubgoal_satisfied(1, 10000) :- active_cell(_).",
            None,
            vec!["active_cell".to_string()],
            RelationalDefinitionKind::Subgoal,
            8000,
            Some(2),
        )
        .unwrap();

        let defs = vec![p_def, e_def, r_def, h_def, s_def];
        let compiled = compile_relational_program(&defs, Some(2)).unwrap();
        assert!(
            !compiled
                .program
                .schemas()
                .keys()
                .any(|name| name.starts_with("__xlog_query_")),
            "relational runtime reads derived predicates directly and must not emit __xlog_query_* SCCs"
        );
        for output in &compiled.outputs {
            match output {
                CompiledDefinitionOutput::Role {
                    def_pred,
                    patch_pred,
                } => {
                    assert!(compiled.program.schemas().contains_key(def_pred));
                    assert!(compiled.program.schemas().contains_key(patch_pred));
                }
                CompiledDefinitionOutput::Predicate { def_pred } => {
                    assert!(compiled.program.schemas().contains_key(def_pred));
                }
                CompiledDefinitionOutput::Effect { effect_preds } => {
                    for (_, pred) in effect_preds {
                        assert!(compiled.program.schemas().contains_key(pred));
                    }
                }
                CompiledDefinitionOutput::Hazard { pred }
                | CompiledDefinitionOutput::Subgoal { pred } => {
                    assert!(compiled.program.schemas().contains_key(pred));
                }
            }
        }
    }

    #[test]
    fn plan_static_edb_cache_handles_hits_partial_updates_dlpack_and_action_ownership_flips() {
        let edb_relations: BTreeSet<String> = [
            "obj_color".to_string(),
            "obj_patch".to_string(),
            "co_moved".to_string(),
            SELECTED_ACTION_PRED.to_string(),
        ]
        .into_iter()
        .collect();

        let mut cached: BTreeMap<String, Vec<Vec<i128>>> = BTreeMap::new();
        cached.insert("obj_color".to_string(), vec![vec![1, 2]]);
        cached.insert("obj_patch".to_string(), vec![vec![1, 10]]);
        cached.insert("co_moved".to_string(), Vec::new());

        let mut same_scene = SceneFacts::default();
        same_scene.relations.insert(
            "obj_color".to_string(),
            SceneRelationData::Rows(vec![vec![1, 2]]),
        );
        same_scene.relations.insert(
            "obj_patch".to_string(),
            SceneRelationData::Rows(vec![vec![1, 10]]),
        );

        // Cold session always forces upload of all non-action-managed EDBs.
        let cold = plan_static_edb_cache(
            &edb_relations,
            &same_scene,
            &cached,
            false,
            true,
            false,
            false,
            false,
            false,
            false,
        );
        assert!(!cold.all_static_matched);
        assert!(cold.preserved_static.is_empty());
        assert_eq!(
            cold.changed_static,
            vec!["co_moved", "obj_color", "obj_patch"]
        );

        // Warm session with exact match (including omitted empty co_moved) hits cache cleanly.
        let hit = plan_static_edb_cache(
            &edb_relations,
            &same_scene,
            &cached,
            true,
            true,
            false,
            false,
            false,
            false,
            false,
        );
        assert!(hit.all_static_matched);
        assert!(hit.changed_static.is_empty());
        assert_eq!(
            hit.preserved_static,
            vec!["co_moved", "obj_color", "obj_patch"]
        );

        // Partial change preserves unchanged relations and flags only mutated ones.
        let mut partial_scene = SceneFacts::default();
        partial_scene.relations.insert(
            "obj_color".to_string(),
            SceneRelationData::Rows(vec![vec![1, 2]]),
        );
        partial_scene.relations.insert(
            "obj_patch".to_string(),
            SceneRelationData::Rows(vec![vec![1, 11]]),
        );
        let partial = plan_static_edb_cache(
            &edb_relations,
            &partial_scene,
            &cached,
            true,
            true,
            false,
            false,
            false,
            false,
            false,
        );
        assert!(!partial.all_static_matched);
        assert_eq!(partial.preserved_static, vec!["co_moved", "obj_color"]);
        assert_eq!(partial.changed_static, vec!["obj_patch"]);

        // DLPack input always bypasses the host cache even when a previous Rows cache exists.
        let mut dlpack_scene = SceneFacts::default();
        dlpack_scene.relations.insert(
            "obj_color".to_string(),
            SceneRelationData::Dlpack(Mutex::new(Some(Vec::new()))),
        );
        dlpack_scene.relations.insert(
            "obj_patch".to_string(),
            SceneRelationData::Rows(vec![vec![1, 10]]),
        );
        let dlpack_plan = plan_static_edb_cache(
            &edb_relations,
            &dlpack_scene,
            &cached,
            true,
            true,
            false,
            false,
            false,
            false,
            false,
        );
        assert!(!dlpack_plan.all_static_matched);
        assert_eq!(dlpack_plan.preserved_static, vec!["co_moved", "obj_patch"]);
        assert_eq!(dlpack_plan.changed_static, vec!["obj_color"]);

        // Caller taking ownership of selected_action invalidates cache match for selected_action
        // while preserving unchanged static relations.
        let mut caller_act_scene = SceneFacts::default();
        caller_act_scene.relations.insert(
            "obj_color".to_string(),
            SceneRelationData::Rows(vec![vec![1, 2]]),
        );
        caller_act_scene.relations.insert(
            "obj_patch".to_string(),
            SceneRelationData::Rows(vec![vec![1, 10]]),
        );
        caller_act_scene.relations.insert(
            SELECTED_ACTION_PRED.to_string(),
            SceneRelationData::Rows(vec![vec![3]]),
        );
        let flip_to_caller = plan_static_edb_cache(
            &edb_relations,
            &caller_act_scene,
            &cached,
            true,
            true,
            false,
            true,
            false,
            false,
            false,
        );
        assert!(!flip_to_caller.all_static_matched);
        assert_eq!(
            flip_to_caller.preserved_static,
            vec!["co_moved", "obj_color", "obj_patch"]
        );
        assert_eq!(flip_to_caller.changed_static, vec![SELECTED_ACTION_PRED]);

        // Flipping ownership back from caller to GridAction also forces reload (not a false hit).
        let flip_to_managed = plan_static_edb_cache(
            &edb_relations,
            &same_scene,
            &cached,
            true,
            true,
            false,
            false,
            false,
            true,
            false,
        );
        assert!(!flip_to_managed.all_static_matched);
        assert_eq!(
            flip_to_managed.preserved_static,
            vec!["co_moved", "obj_color", "obj_patch"]
        );
        assert!(flip_to_managed.changed_static.is_empty());
    }

    #[test]
    fn build_fired_patch_mask_only_matches_localized_role_bytes_mask() {
        let defs = vec![
            sample_def("r_active", "pred a(u64).\nfires(X) :- a(X).", 0, &[]),
            sample_def("r_inactive", "pred a(u64).\nfires(X) :- a(X).", 1, &[]),
            validate_new_definition(
                &[],
                "eff_only",
                "pred a(u64).\nrelational_value(X, 0, 5000) :- a(X).",
                None,
                vec![],
                RelationalDefinitionKind::Effect,
                8000,
                Some(2),
            )
            .unwrap(),
        ];
        let active: BTreeSet<u64> = [0, 2].into_iter().collect();
        let patches = vec![vec![(1, 7), (2, 1023)], vec![(3, 55)], vec![(4, 99)]];
        let (_bytes, full_mask) =
            build_localized_role_bytes(2, &defs, &active, None, &patches).unwrap();
        let mask_only = build_fired_patch_mask_only(&defs, &active, &patches).unwrap();
        assert_eq!(mask_only, full_mask);
        assert!(mask_only[7]);
        assert!(mask_only[1023]);
        assert!(!mask_only[55]);
        assert!(!mask_only[99]);

        // Out-of-range patch index fails closed identically.
        let oob = vec![vec![(1, GRID_PATCHES as u64)], Vec::new(), Vec::new()];
        assert!(build_fired_patch_mask_only(&defs, &active, &oob).is_err());
    }

    #[test]
    fn compile_relational_program_omits_redundant_gates_on_internal_positive_stages_only() {
        let has_rule_enabled_gate = |rule: &Rule| -> bool {
            rule.body.iter().any(
                |lit| matches!(lit, BodyLiteral::Positive(a) if a.predicate == RULE_ENABLED_PRED),
            )
        };

        // 1. Multi-stage Effect chain: only entry rule `aux` needs `__xlog_rule_enabled(0)`.
        let eff_def = validate_new_definition(
            &[],
            "eff_chain",
            "pred cell(u64, u64, u64).\n\
             pred selected_action(u64).\n\
             pred aux(u64, u64, u64).\n\
             pred moved(u64, u64, u64).\n\
             aux(X, Y, C) :- cell(X, Y, C), selected_action(2).\n\
             moved(X, Y, C) :- aux(X, Y, C).\n\
             relational_route(X, Y, 9000) :- moved(X, Y, _).\n\
             relational_value(X, C, 9000) :- moved(X, _, C).",
            None,
            vec![],
            RelationalDefinitionKind::Effect,
            8000,
            Some(2),
        )
        .unwrap();
        let built_eff =
            build_merged_relational_ast(std::slice::from_ref(&eff_def), Some(2)).unwrap();
        let gated_heads: Vec<&str> = built_eff
            .merged
            .rules
            .iter()
            .filter(|r| has_rule_enabled_gate(r))
            .map(|r| r.head.predicate.as_str())
            .collect();
        let aux_name = aux_pred_name(0, "aux");
        let moved_name = aux_pred_name(0, "moved");
        let route_name = eff_pred_name(0, EffectPredicateKind::RelationalRoute);
        let value_name = eff_pred_name(0, EffectPredicateKind::RelationalValue);
        assert_eq!(gated_heads, vec![aux_name.as_str()]);
        // Downstream internal stages exist and carry zero `__xlog_rule_enabled` joins.
        for head in [
            moved_name.as_str(),
            route_name.as_str(),
            value_name.as_str(),
        ] {
            let matching: Vec<&Rule> = built_eff
                .merged
                .rules
                .iter()
                .filter(|r| r.head.predicate == head)
                .collect();
            assert_eq!(matching.len(), 1, "expected 1 rule for {head}");
            assert!(
                !has_rule_enabled_gate(matching[0]),
                "unexpected gate on {head}"
            );
        }
        assert!(compile_relational_program(std::slice::from_ref(&eff_def), Some(2)).is_ok());

        // 2. Negated local-private predicate MUST retain the explicit gate so
        //    ablation clears the head instead of making `!aux(X)` vacuously true.
        let neg_def = validate_new_definition(
            &[],
            "neg_local",
            "pred a(u64).\n\
             pred b(u64).\n\
             pred aux(u64).\n\
             aux(X) :- b(X).\n\
             fires(X) :- a(X), not aux(X).",
            Some(0),
            vec![],
            RelationalDefinitionKind::Role,
            8000,
            Some(2),
        )
        .unwrap();
        let built_neg =
            build_merged_relational_ast(std::slice::from_ref(&neg_def), Some(2)).unwrap();
        let def0_name = def_pred_name(0);
        let def_rule = built_neg
            .merged
            .rules
            .iter()
            .find(|r| r.head.predicate == def0_name)
            .expect("def rule");
        assert!(
            has_rule_enabled_gate(def_rule),
            "rule with only negated local-private atom must retain __xlog_rule_enabled gate"
        );
        assert!(compile_relational_program(std::slice::from_ref(&neg_def), Some(2)).is_ok());

        // 3. Recursive Role definition gates base clause and omits gate on recursive
        //    clause, while a child definition referencing the parent's exported alias
        //    still carries both parent and child gates.
        let parent_rec = validate_new_definition(
            &[],
            "parent_rec",
            "pred seed(u64).\n\
             pred edge(u64, u64).\n\
             fires(X) :- seed(X).\n\
             fires(Y) :- fires(X), edge(X, Y).",
            Some(0),
            vec![],
            RelationalDefinitionKind::Role,
            8000,
            Some(2),
        )
        .unwrap();
        let child_def = validate_new_definition(
            std::slice::from_ref(&parent_rec),
            "child_dep",
            "pred parent_rec(u64).\n\
             fires(X) :- parent_rec(X).",
            Some(1),
            vec!["parent_rec".to_string()],
            RelationalDefinitionKind::Role,
            8000,
            Some(2),
        )
        .unwrap();
        let defs = vec![parent_rec, child_def];
        let built_hier = build_merged_relational_ast(&defs, Some(2)).unwrap();
        let parent_rules: Vec<&Rule> = built_hier
            .merged
            .rules
            .iter()
            .filter(|r| r.head.predicate == def0_name)
            .collect();
        assert_eq!(parent_rules.len(), 2);
        assert_eq!(
            parent_rules
                .iter()
                .filter(|r| has_rule_enabled_gate(r))
                .count(),
            1,
            "only base clause of recursive definition should carry __xlog_rule_enabled gate"
        );
        let def1_name = def_pred_name(1);
        let child_rule = built_hier
            .merged
            .rules
            .iter()
            .find(|r| r.head.predicate == def1_name)
            .expect("child rule");
        let child_gate_ids: BTreeSet<i128> = child_rule
            .body
            .iter()
            .filter_map(|lit| match lit {
                BodyLiteral::Positive(a) if a.predicate == RULE_ENABLED_PRED => {
                    match a.terms.first() {
                        Some(Term::Integer(id)) => Some(*id),
                        _ => None,
                    }
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            child_gate_ids,
            BTreeSet::from([0, 1]),
            "child definition referencing exported parent alias must keep parent + child gates"
        );
        assert!(compile_relational_program(&defs, Some(2)).is_ok());
    }

    #[test]
    fn builtin_cell_schema_detection_and_eligibility() {
        let u64_i64_schema = Schema::new(vec![
            ("c0".to_string(), ScalarType::U64),
            ("c1".to_string(), ScalarType::I64),
            ("c2".to_string(), ScalarType::I64),
            ("c3".to_string(), ScalarType::U64),
        ]);
        let all_u64_schema = Schema::new(vec![
            ("c0".to_string(), ScalarType::U64),
            ("c1".to_string(), ScalarType::U64),
            ("c2".to_string(), ScalarType::U64),
            ("c3".to_string(), ScalarType::U64),
        ]);
        let u32_schema = Schema::new(vec![
            ("c0".to_string(), ScalarType::U32),
            ("c1".to_string(), ScalarType::U32),
            ("c2".to_string(), ScalarType::U32),
            ("c3".to_string(), ScalarType::U32),
        ]);
        let three_col_schema = Schema::new(vec![
            ("c0".to_string(), ScalarType::U64),
            ("c1".to_string(), ScalarType::U64),
            ("c2".to_string(), ScalarType::U64),
        ]);
        assert!(schema_matches_builtin_cell(&u64_i64_schema));
        assert!(schema_matches_builtin_cell(&all_u64_schema));
        assert!(!schema_matches_builtin_cell(&u32_schema));
        assert!(!schema_matches_builtin_cell(&three_col_schema));

        // 4-column (u64, i64, i64, u64) cell EDB enables built-in frame synthesis.
        let def_builtin = validate_new_definition(
            &[],
            "builtin_cell_effect",
            "pred cell(u64, i64, i64, u64).\n\
             pred selected_action(u64).\n\
             relational_value(Src, 5, 10000) :- selected_action(1), cell(Src, X, Y, 10), X >= 0, Y >= 0.",
            None,
            vec![],
            RelationalDefinitionKind::Effect,
            8000,
            None,
        )
        .unwrap();
        let compiled_builtin =
            compile_relational_program(std::slice::from_ref(&def_builtin), None).unwrap();
        assert!(compiled_builtin.uses_builtin_cell);
        assert!(compiled_builtin.uses_selected_action);

        // 3-column cell EDB must NOT claim built-in 4-column synthesis.
        let def_three_col = validate_new_definition(
            &[],
            "three_col_cell_effect",
            "pred cell(u64, u64, u64).\n\
             relational_value(Src, 5, 10000) :- cell(Src, _, 10).",
            None,
            vec![],
            RelationalDefinitionKind::Effect,
            8000,
            None,
        )
        .unwrap();
        let compiled_three_col =
            compile_relational_program(std::slice::from_ref(&def_three_col), None).unwrap();
        assert!(!compiled_three_col.uses_builtin_cell);

        // Non-EDB (derived) cell predicate must NOT claim built-in synthesis.
        let def_derived_cell = validate_new_definition(
            &[],
            "derived_cell_effect",
            "pred raw(u64, i64, i64, u64).\n\
             cell(Src, X, Y, C) :- raw(Src, X, Y, C).\n\
             relational_value(Src, 5, 10000) :- cell(Src, _, _, 10).",
            None,
            vec![],
            RelationalDefinitionKind::Effect,
            8000,
            None,
        )
        .unwrap();
        let compiled_derived =
            compile_relational_program(std::slice::from_ref(&def_derived_cell), None).unwrap();
        assert!(!compiled_derived.uses_builtin_cell);
    }

    #[test]
    fn menu_action_scope_classification_accepts_action_partitioned_negation_and_rejects_unguarded_or_click(
    ) {
        // 1. Action-independent shared helper + 4 action-partitioned effect rules using
        // stratified negation guarded by positive action-scoped predecessors.
        let shared_walkable = sample_typed_def(
            "walkable",
            "pred cell(u64, u64, u64, u64).\n\
             pred walkable(u64).\n\
             walkable(C) :- cell(C, _, _, 0).",
            RelationalDefinitionKind::Predicate,
            &[],
            DEFAULT_CONFIDENCE_BP,
        );
        let mut defs = vec![shared_walkable];
        for act in 1u64..=4 {
            let src = format!(
                "pred cell(u64, u64, u64, u64).\n\
                 pred edge_dir(u64, u64, u64).\n\
                 pred selected_action(u64).\n\
                 pred walkable(u64).\n\
                 pred cand(u64, u64).\n\
                 pred blocked(u64).\n\
                 pred moved(u64, u64).\n\
                 pred arrived(u64).\n\
                 pred relational_route(u64, u64, u64).\n\
                 pred relational_value(u64, u64, u64).\n\
                 cand(Src, Dst) :- selected_action({act}), cell(Src, _, _, 5), edge_dir(Src, Dst, {act}).\n\
                 blocked(Src) :- cand(Src, Dst), not walkable(Dst).\n\
                 moved(Src, Dst) :- cand(Src, Dst), not blocked(Src).\n\
                 arrived(Dst) :- moved(_, Dst).\n\
                 relational_route(Dst, Src, 10000) :- moved(Src, Dst).\n\
                 relational_value(Src, 0, 10000) :- moved(Src, _), not arrived(Src)."
            );
            defs.push(sample_typed_def(
                &format!("move_dir_{act}"),
                &src,
                RelationalDefinitionKind::Effect,
                &["walkable"],
                DEFAULT_CONFIDENCE_BP,
            ));
        }
        let compiled = compile_relational_program(&defs, None).unwrap();
        assert!(compiled.menu_batch_eligible);
        assert_eq!(
            compiled.definition_action_scopes,
            vec![
                DefinitionMenuActionScope::ActionIndependent,
                DefinitionMenuActionScope::SingleActionConstant(1),
                DefinitionMenuActionScope::SingleActionConstant(2),
                DefinitionMenuActionScope::SingleActionConstant(3),
                DefinitionMenuActionScope::SingleActionConstant(4),
            ]
        );

        // 2. Child inheriting SingleActionConstant(2) via exported parent alias.
        let parent_a2 = sample_typed_def(
            "act2_seed",
            "pred cell(u64, u64, u64, u64).\n\
             pred selected_action(u64).\n\
             pred act2_seed(u64).\n\
             act2_seed(Src) :- selected_action(2), cell(Src, _, _, 5).",
            RelationalDefinitionKind::Predicate,
            &[],
            DEFAULT_CONFIDENCE_BP,
        );
        let child_inherit = sample_typed_def(
            "act2_effect",
            "pred act2_seed(u64).\n\
             pred relational_value(u64, u64, u64).\n\
             relational_value(Src, 0, 10000) :- act2_seed(Src).",
            RelationalDefinitionKind::Effect,
            &["act2_seed"],
            DEFAULT_CONFIDENCE_BP,
        );
        let compiled_inherit =
            compile_relational_program(&[parent_a2.clone(), child_inherit], None).unwrap();
        assert!(compiled_inherit.menu_batch_eligible);
        assert_eq!(
            compiled_inherit.definition_action_scopes,
            vec![
                DefinitionMenuActionScope::SingleActionConstant(2),
                DefinitionMenuActionScope::SingleActionConstant(2),
            ]
        );

        // 3. Conflicting parent (action 2) vs child (action 3) must classify as General.
        let child_conflict = sample_typed_def(
            "act3_conflict",
            "pred act2_seed(u64).\n\
             pred selected_action(u64).\n\
             pred relational_value(u64, u64, u64).\n\
             relational_value(Src, 0, 10000) :- selected_action(3), act2_seed(Src).",
            RelationalDefinitionKind::Effect,
            &["act2_seed"],
            DEFAULT_CONFIDENCE_BP,
        );
        let compiled_conflict =
            compile_relational_program(&[parent_a2, child_conflict], None).unwrap();
        assert!(!compiled_conflict.menu_batch_eligible);
        assert_eq!(
            compiled_conflict.definition_action_scopes,
            vec![
                DefinitionMenuActionScope::SingleActionConstant(2),
                DefinitionMenuActionScope::General,
            ]
        );

        // 4. Unguarded negation over action-scoped predicate fires when action 1 is absent,
        // so it must be rejected as General.
        let unguarded_neg = sample_typed_def(
            "unguarded_neg",
            "pred cell(u64, u64, u64, u64).\n\
             pred edge(u64, u64).\n\
             pred selected_action(u64).\n\
             pred moved(u64, u64).\n\
             pred relational_value(u64, u64, u64).\n\
             moved(Src, Dst) :- selected_action(1), cell(Src, _, _, 5), edge(Src, Dst).\n\
             relational_value(Src, 0, 10000) :- cell(Src, _, _, 5), not moved(Src, _).",
            RelationalDefinitionKind::Effect,
            &[],
            DEFAULT_CONFIDENCE_BP,
        );
        let compiled_unguarded =
            compile_relational_program(std::slice::from_ref(&unguarded_neg), None).unwrap();
        assert!(!compiled_unguarded.menu_batch_eligible);
        assert_eq!(
            compiled_unguarded.definition_action_scopes,
            vec![DefinitionMenuActionScope::General]
        );

        // 5. Negated selected_action, variable selected_action, selected_click,
        // multi-action single definition, and aggregation all reject batching.
        let rejected_sources = [
            (
                "negated_action",
                "pred cell(u64, u64, u64, u64).\n\
                 pred selected_action(u64).\n\
                 pred relational_value(u64, u64, u64).\n\
                 relational_value(Src, 1, 10000) :- cell(Src, _, _, 5), not selected_action(1).",
                RelationalDefinitionKind::Effect,
            ),
            (
                "var_action",
                "pred cell(u64, u64, u64, u64).\n\
                 pred selected_action(u64).\n\
                 pred relational_value(u64, u64, u64).\n\
                 relational_value(Src, A, 10000) :- selected_action(A), cell(Src, _, _, 5).",
                RelationalDefinitionKind::Effect,
            ),
            (
                "uses_click",
                "pred cell(u64, u64, u64, u64).\n\
                 pred selected_action(u64).\n\
                 pred selected_click(u64, u64).\n\
                 pred relational_value(u64, u64, u64).\n\
                 relational_value(Src, 1, 10000) :- selected_action(6), selected_click(X, Y), cell(Src, X, Y, _).",
                RelationalDefinitionKind::Effect,
            ),
            (
                "two_actions_one_def",
                "pred cell(u64, u64, u64, u64).\n\
                 pred selected_action(u64).\n\
                 pred relational_value(u64, u64, u64).\n\
                 relational_value(Src, 1, 10000) :- selected_action(1), cell(Src, _, _, 5).\n\
                 relational_value(Src, 2, 10000) :- selected_action(2), cell(Src, _, _, 5).",
                RelationalDefinitionKind::Effect,
            ),
            (
                "agg_action",
                "pred cell(u64, u64, u64, u64).\n\
                 pred selected_action(u64).\n\
                 pred agg_action(u64).\n\
                 agg_action(count(Src)) :- selected_action(1), cell(Src, _, _, 5).",
                RelationalDefinitionKind::Predicate,
            ),
        ];
        for (rule_id, src, kind) in rejected_sources {
            let def = sample_typed_def(rule_id, src, kind, &[], DEFAULT_CONFIDENCE_BP);
            let compiled_case =
                compile_relational_program(std::slice::from_ref(&def), None).unwrap();
            assert!(
                !compiled_case.menu_batch_eligible,
                "{rule_id} must not be menu_batch_eligible"
            );
            assert_eq!(
                compiled_case.definition_action_scopes,
                vec![DefinitionMenuActionScope::General],
                "{rule_id} must classify as General"
            );
        }
    }

    #[test]
    fn assemble_scene_output_from_defs_partitions_effects_and_ablation_by_action() {
        let def0 = sample_def(
            "role_act1",
            "pred cell(u64, u64, u64, u64).\n\
             pred selected_action(u64).\n\
             pred fires(u64).\n\
             fires(C) :- selected_action(1), cell(C, _, _, 5).",
            0,
            &[],
        );
        let def1 = sample_typed_def(
            "eff_shared",
            "pred cell(u64, u64, u64, u64).\n\
             pred relational_value(u64, u64, u64).\n\
             relational_value(C, 3, 10000) :- cell(C, _, _, 2).",
            RelationalDefinitionKind::Effect,
            &[],
            DEFAULT_CONFIDENCE_BP,
        );
        let def2 = sample_typed_def(
            "eff_act2",
            "pred cell(u64, u64, u64, u64).\n\
             pred selected_action(u64).\n\
             pred relational_route(u64, u64, u64).\n\
             relational_route(C, C, 10000) :- selected_action(2), cell(C, _, _, 5).",
            RelationalDefinitionKind::Effect,
            &[],
            DEFAULT_CONFIDENCE_BP,
        );
        let defs = vec![def0.clone(), def1.clone(), def2.clone()];
        let scopes = vec![
            DefinitionMenuActionScope::SingleActionConstant(1),
            DefinitionMenuActionScope::ActionIndependent,
            DefinitionMenuActionScope::SingleActionConstant(2),
        ];
        let active_all = BTreeSet::from([0u64, 1, 2]);
        let active_ablated = BTreeSet::from([0u64, 1]);

        let enabled_per_def = vec![
            PerDefinitionSceneOutput {
                fired: true,
                role_patches: vec![(10, 4)],
                provenance: Some(RelationalRuleProvenance {
                    rule_id: def0.rule_id.clone(),
                    digest: def0.digest.clone(),
                    role_slot: 0,
                    kind: def0.kind,
                    confidence_bp: def0.confidence_bp,
                    object_ids: vec![10],
                    proof_count: 1,
                    proof_traces: Vec::new(),
                }),
                derived_tuples: vec![("role".to_string(), vec![10])],
                ..Default::default()
            },
            PerDefinitionSceneOutput {
                fired: true,
                provenance: Some(RelationalRuleProvenance {
                    rule_id: def1.rule_id.clone(),
                    digest: def1.digest.clone(),
                    role_slot: 0,
                    kind: def1.kind,
                    confidence_bp: def1.confidence_bp,
                    object_ids: vec![20],
                    proof_count: 1,
                    proof_traces: Vec::new(),
                }),
                effects: vec![DerivedRelationalEffect::RelationalValue {
                    rule_id: def1.rule_id.clone(),
                    dst_cell: 20,
                    value: 3,
                    weight_bp: 10000,
                    confidence_bp: def1.confidence_bp,
                }],
                derived_tuples: vec![("relational_value".to_string(), vec![20, 3, 10000])],
                ..Default::default()
            },
            PerDefinitionSceneOutput {
                fired: true,
                provenance: Some(RelationalRuleProvenance {
                    rule_id: def2.rule_id.clone(),
                    digest: def2.digest.clone(),
                    role_slot: 0,
                    kind: def2.kind,
                    confidence_bp: def2.confidence_bp,
                    object_ids: vec![30, 31],
                    proof_count: 2,
                    proof_traces: Vec::new(),
                }),
                effects: vec![
                    DerivedRelationalEffect::RelationalRoute {
                        rule_id: def2.rule_id.clone(),
                        dst_cell: 30,
                        src_cell: 10,
                        weight_bp: 10000,
                        confidence_bp: def2.confidence_bp,
                    },
                    DerivedRelationalEffect::RelationalRoute {
                        rule_id: def2.rule_id.clone(),
                        dst_cell: 31,
                        src_cell: 11,
                        weight_bp: 10000,
                        confidence_bp: def2.confidence_bp,
                    },
                ],
                derived_tuples: vec![
                    ("relational_route".to_string(), vec![30, 10, 10000]),
                    ("relational_route".to_string(), vec![31, 11, 10000]),
                ],
                ..Default::default()
            },
        ];
        // Ablating `eff_act2` clears definition 2's derived outputs.
        let mut ablated_per_def = enabled_per_def.clone();
        ablated_per_def[2] = PerDefinitionSceneOutput::default();

        // Non-zero base role features across 2 channels: channel 0 owned by active `role_act1`
        // must be cleared for both actions; channel 1 unowned must be preserved untouched.
        let mut base_role = Vec::with_capacity(GRID_PATCHES * 2 * size_of::<f32>());
        for _ in 0..GRID_PATCHES {
            base_role.extend_from_slice(&0.5f32.to_le_bytes());
            base_role.extend_from_slice(&0.25f32.to_le_bytes());
        }

        // Action 1: sees `role_act1` + `eff_shared`, zero impact from ablating `eff_act2`.
        let act1_en = assemble_scene_output_from_defs(
            &defs,
            &scopes,
            &active_all,
            &enabled_per_def,
            Some(1),
            Some(2),
            Some(&base_role),
            true,
        )
        .unwrap();
        let act1_ab = assemble_scene_output_from_defs(
            &defs,
            &scopes,
            &active_ablated,
            &ablated_per_def,
            Some(1),
            Some(2),
            Some(&base_role),
            true,
        )
        .unwrap();
        assert_eq!(act1_en.fired_rule_ids, vec!["role_act1", "eff_shared"]);
        assert_eq!(act1_en.derived_effects.len(), 1);
        assert!(act1_en.fired_patch_mask[4]);
        assert!(!act1_en.fired_patch_mask[5]);
        assert_eq!(
            encoding::read_f32(&act1_en.role_bytes[(4 * 2) * 4..(4 * 2 + 1) * 4]),
            1.0
        );
        assert_eq!(
            encoding::read_f32(&act1_en.role_bytes[(5 * 2) * 4..(5 * 2 + 1) * 4]),
            0.0
        );
        assert_eq!(
            encoding::read_f32(&act1_en.role_bytes[(5 * 2 + 1) * 4..(5 * 2 + 2) * 4]),
            0.25
        );
        assert_eq!(
            act1_en
                .derived_tuples
                .difference(&act1_ab.derived_tuples)
                .count(),
            0
        );

        // Action 2: sees `eff_shared` + `eff_act2`, clears active slot 0 to 0.0, and observes
        // exact 2 disabled calls when `eff_act2` is ablated.
        let act2_en = assemble_scene_output_from_defs(
            &defs,
            &scopes,
            &active_all,
            &enabled_per_def,
            Some(2),
            Some(2),
            Some(&base_role),
            true,
        )
        .unwrap();
        let act2_ab = assemble_scene_output_from_defs(
            &defs,
            &scopes,
            &active_ablated,
            &ablated_per_def,
            Some(2),
            Some(2),
            Some(&base_role),
            true,
        )
        .unwrap();
        assert_eq!(act2_en.fired_rule_ids, vec!["eff_shared", "eff_act2"]);
        assert_eq!(act2_en.derived_effects.len(), 3);
        assert!(!act2_en.fired_patch_mask[4]);
        assert_eq!(
            encoding::read_f32(&act2_en.role_bytes[(4 * 2) * 4..(4 * 2 + 1) * 4]),
            0.0
        );
        assert_eq!(
            encoding::read_f32(&act2_en.role_bytes[(4 * 2 + 1) * 4..(4 * 2 + 2) * 4]),
            0.25
        );
        assert_eq!(
            act2_en
                .derived_tuples
                .difference(&act2_ab.derived_tuples)
                .count(),
            2
        );
        assert_eq!(act2_ab.fired_rule_ids, vec!["eff_shared"]);

        // Unfiltered assembly (`action_filter = None`) includes all three definitions in order.
        let unfiltered = assemble_scene_output_from_defs(
            &defs,
            &scopes,
            &active_all,
            &enabled_per_def,
            None,
            Some(2),
            Some(&base_role),
            true,
        )
        .unwrap();
        assert_eq!(
            unfiltered.fired_rule_ids,
            vec!["role_act1", "eff_shared", "eff_act2"]
        );
        assert_eq!(unfiltered.derived_tuples.len(), 4);
    }
}
