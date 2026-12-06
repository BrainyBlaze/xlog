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
use xlog_cuda::tensor::GRID_TOKENS;
use xlog_cuda::{CudaBuffer, CudaKernelProvider, CudaProviderBuilder, DlpackManagedTensor};
use xlog_gpu::logic::{
    LogicDeltaReport, LogicMaterializedStore, LogicProgram, LogicSessionRuntime,
};
use xlog_logic::ast::{
    Atom, BodyLiteral, PredColumn, PredDecl, Program, Query, Rule, Term, TypeRef,
};
use xlog_runtime::{RelationDelta, RelationStore};

use super::super::grid::GridAction;
use super::edits::spatial_digest;
use super::{encoding, invalid};

/// Number of spatial 2-by-2 patches on the 64-by-64 grid (tokens `1..=1024`).
pub const GRID_PATCHES: usize = GRID_TOKENS - 1;

/// Bias added to signed `(dx, dy)` grid offsets when encoded as `u64` (`0..=128`, `64` = `0`).
pub const OFFSET_ENCODING_BIAS: i64 = 64;
/// Maximum valid bias-encoded `u64` grid offset (`128` = `+64`).
pub const MAX_ENCODED_OFFSET: u64 = 128;

/// Decode a bias-64 `u64` offset (`0..=128`) into a signed grid delta (`-64..=64`), failing closed
/// on any out-of-range value `> 128`.
pub fn decode_encoded_offset(encoded: u64) -> Result<i64> {
    if encoded > MAX_ENCODED_OFFSET {
        return Err(invalid(format!(
            "encoded symbolic grid offset {encoded} exceeds maximum {MAX_ENCODED_OFFSET} (bias +{OFFSET_ENCODING_BIAS})"
        )));
    }
    Ok(encoded as i64 - OFFSET_ENCODING_BIAS)
}

/// Encode a signed grid delta (`-64..=64`) into bias-64 `u64` (`0..=128`).
pub fn encode_signed_offset(delta: i64) -> Result<u64> {
    let shifted = delta
        .checked_add(OFFSET_ENCODING_BIAS)
        .ok_or_else(|| invalid(format!("signed grid offset {delta} overflow")))?;
    if !(0..=MAX_ENCODED_OFFSET as i64).contains(&shifted) {
        return Err(invalid(format!(
            "signed grid offset {delta} out of range -64..=64"
        )));
    }
    Ok(shifted as u64)
}
/// Default Bayesian reliability weight in basis points (`0.80`).
pub const DEFAULT_CONFIDENCE_BP: u32 = 8_000;
/// Maximum Bayesian reliability weight in basis points (`1.00`).
pub const MAX_CONFIDENCE_BP: u32 = 10_000;

const RULE_ENABLED_PRED: &str = "__xlog_rule_enabled";
const OBJ_PATCH_PRED: &str = "obj_patch";
pub(super) const SELECTED_ACTION_PRED: &str = "selected_action";
pub(super) const SELECTED_CLICK_PRED: &str = "selected_click";
const RESERVED_PREFIX: &str = "__xlog_";

pub(super) const EFFECT_TRANSLATE_PRED: &str = "effect_translate";
pub(super) const EFFECT_RECOLOR_FROM_PRED: &str = "effect_recolor_from";
pub(super) const EFFECT_RECOLOR_COLOR_PRED: &str = "effect_recolor_color";
pub(super) const EFFECT_DESPAWN_PRED: &str = "effect_despawn";
pub(super) const EFFECT_SPAWN_COPY_PRED: &str = "effect_spawn_copy";
pub(super) const HAZARD_FLAG_PRED: &str = "hazard_flag";
pub(super) const SUBGOAL_SATISFIED_PRED: &str = "subgoal_satisfied";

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
    /// Executable object-transition rule deriving typed `effect_*` predicates.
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

/// One derived symbolic object-transition effect produced by an active `Effect` definition.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "effect_type", rename_all = "snake_case")]
pub enum DerivedRelationalEffect {
    /// Translate all cells of `object_id` by bias-64 encoded `(dx_enc, dy_enc)` (`0..=128`, `64` = `0`).
    Translate {
        rule_id: String,
        object_id: u64,
        dx_enc: u64,
        dy_enc: u64,
        priority_bp: u64,
        confidence_bp: u32,
    },
    /// Recolor all cells of `object_id` to the mode visible color of `source_object_id`.
    RecolorFrom {
        rule_id: String,
        object_id: u64,
        source_object_id: u64,
        priority_bp: u64,
        confidence_bp: u32,
    },
    /// Recolor all cells of `object_id` to explicit palette index `target_color` (`0..16`).
    RecolorColor {
        rule_id: String,
        object_id: u64,
        target_color: u64,
        priority_bp: u64,
        confidence_bp: u32,
    },
    /// Vacate all cells of `object_id` using `bg_color` (or resolved board background if `>= 16`).
    Despawn {
        rule_id: String,
        object_id: u64,
        bg_color: u64,
        priority_bp: u64,
        confidence_bp: u32,
    },
    /// Copy all visible cells of `source_object_id` by bias-64 `(dx_enc, dy_enc)` without vacating source.
    SpawnCopy {
        rule_id: String,
        source_object_id: u64,
        dx_enc: u64,
        dy_enc: u64,
        priority_bp: u64,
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

/// Standard typed `Effect` output predicate category.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(super) enum EffectPredicateKind {
    Translate,
    RecolorFrom,
    RecolorColor,
    Despawn,
    SpawnCopy,
}

impl EffectPredicateKind {
    pub(super) fn from_predicate_name(name: &str) -> Option<Self> {
        match name {
            EFFECT_TRANSLATE_PRED => Some(Self::Translate),
            EFFECT_RECOLOR_FROM_PRED => Some(Self::RecolorFrom),
            EFFECT_RECOLOR_COLOR_PRED => Some(Self::RecolorColor),
            EFFECT_DESPAWN_PRED => Some(Self::Despawn),
            EFFECT_SPAWN_COPY_PRED => Some(Self::SpawnCopy),
            _ => None,
        }
    }

    pub(super) const fn predicate_name(self) -> &'static str {
        match self {
            Self::Translate => EFFECT_TRANSLATE_PRED,
            Self::RecolorFrom => EFFECT_RECOLOR_FROM_PRED,
            Self::RecolorColor => EFFECT_RECOLOR_COLOR_PRED,
            Self::Despawn => EFFECT_DESPAWN_PRED,
            Self::SpawnCopy => EFFECT_SPAWN_COPY_PRED,
        }
    }

    pub(super) const fn suffix(self) -> &'static str {
        match self {
            Self::Translate => "translate",
            Self::RecolorFrom => "recolor_from",
            Self::RecolorColor => "recolor_color",
            Self::Despawn => "despawn",
            Self::SpawnCopy => "spawn_copy",
        }
    }

    pub(super) const fn schema_types(self) -> &'static [ScalarType] {
        match self {
            Self::Translate | Self::SpawnCopy => &[
                ScalarType::U64,
                ScalarType::U64,
                ScalarType::U64,
                ScalarType::U64,
            ],
            Self::RecolorFrom | Self::RecolorColor | Self::Despawn => {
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
    /// Per-definition target-head clauses for grounded runtime proof-trace extraction.
    pub target_clauses: Vec<Vec<CompiledTargetClause>>,
}

/// Live GPU Datalog/DRed session lazily attached to `NativeGridWorldModel`.
pub(super) struct RelationalRuntime {
    pub compiled: CompiledRelationalProgram,
    provider: Arc<CudaKernelProvider>,
    store: RelationStore,
    cached_store: Option<LogicMaterializedStore>,
    session_runtime: Option<LogicSessionRuntime>,
    enabled_ids: BTreeSet<u64>,
    last_selected_action: Option<u64>,
    last_selected_click: Option<(u64, u64)>,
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
                    "effect relational definition {rule_id:?} must derive at least one typed effect_* predicate"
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
    for def in defs {
        if matches!(
            def.kind,
            RelationalDefinitionKind::Role | RelationalDefinitionKind::Predicate
        ) && is_valid_xlog_ident(&def.rule_id)
        {
            exported_aliases.insert(def.rule_id.clone());
        }
    }

    let mut merged = Program::default();
    let mut declared_preds: BTreeMap<String, Vec<TypeRef>> = BTreeMap::new();
    let mut derived_preds: BTreeSet<String> = BTreeSet::new();
    let mut target_clauses: Vec<Vec<CompiledTargetClause>> = Vec::with_capacity(defs.len());
    let mut outputs: Vec<CompiledDefinitionOutput> = Vec::with_capacity(defs.len());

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
        match target {
            ValidatedTarget::Role { .. } => {
                let def_pred = def_pred_name(idx);
                let patch_pred = patch_pred_name(idx);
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
                merged.queries.push(Query {
                    atom: Atom {
                        predicate: def_pred.clone(),
                        terms: vec![Term::Variable("Obj".to_string())],
                    },
                });
                merged.queries.push(Query {
                    atom: Atom {
                        predicate: patch_pred.clone(),
                        terms: vec![
                            Term::Variable("Obj".to_string()),
                            Term::Variable("Patch".to_string()),
                        ],
                    },
                });
                outputs.push(CompiledDefinitionOutput::Role {
                    def_pred,
                    patch_pred,
                });
            }
            ValidatedTarget::Predicate { types, .. } => {
                let arity = types.len();
                let def_pred = def_pred_name(idx);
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
                    merged.rules.push(Rule {
                        head: Atom {
                            predicate: def.rule_id.clone(),
                            terms: vars.clone(),
                        },
                        body: vec![BodyLiteral::Positive(Atom {
                            predicate: def_pred.clone(),
                            terms: vars.clone(),
                        })],
                    });
                }
                merged.queries.push(Query {
                    atom: Atom {
                        predicate: def_pred.clone(),
                        terms: vars,
                    },
                });
                outputs.push(CompiledDefinitionOutput::Predicate { def_pred });
            }
            ValidatedTarget::Effect { effects } => {
                let mut effect_preds = Vec::with_capacity(effects.len());
                for eff_kind in effects {
                    let pred_name = eff_pred_name(idx, eff_kind);
                    let types = eff_kind.schema_types().to_vec();
                    let vars: Vec<Term> = (0..types.len())
                        .map(|c| Term::Variable(format!("__xlog_e{c}")))
                        .collect();
                    derived_preds.insert(pred_name.clone());
                    register_pred(
                        &mut merged,
                        &mut declared_preds,
                        def_schema_pred(&pred_name, types),
                    )?;
                    merged.queries.push(Query {
                        atom: Atom {
                            predicate: pred_name.clone(),
                            terms: vars,
                        },
                    });
                    effect_preds.push((eff_kind, pred_name));
                }
                outputs.push(CompiledDefinitionOutput::Effect { effect_preds });
            }
            ValidatedTarget::Hazard => {
                let pred = haz_pred_name(idx);
                derived_preds.insert(pred.clone());
                register_pred(
                    &mut merged,
                    &mut declared_preds,
                    def_schema_pred(&pred, vec![ScalarType::U64, ScalarType::U64]),
                )?;
                merged.queries.push(Query {
                    atom: Atom {
                        predicate: pred.clone(),
                        terms: vec![
                            Term::Variable("Act".to_string()),
                            Term::Variable("RiskBp".to_string()),
                        ],
                    },
                });
                outputs.push(CompiledDefinitionOutput::Hazard { pred });
            }
            ValidatedTarget::Subgoal => {
                let pred = sub_pred_name(idx);
                derived_preds.insert(pred.clone());
                register_pred(
                    &mut merged,
                    &mut declared_preds,
                    def_schema_pred(&pred, vec![ScalarType::U64, ScalarType::U64]),
                )?;
                merged.queries.push(Query {
                    atom: Atom {
                        predicate: pred.clone(),
                        terms: vec![
                            Term::Variable("GoalId".to_string()),
                            Term::Variable("ScoreBp".to_string()),
                        ],
                    },
                });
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

        let mut def_target_clauses = Vec::new();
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
            let mut body = gate_literals.clone();
            body.extend(
                rule.body
                    .iter()
                    .map(|lit| rewrite_body_literal(lit, &rename)),
            );
            merged.rules.push(Rule { head, body });
        }
        target_clauses.push(def_target_clauses);
    }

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

    Ok(CompiledRelationalProgram {
        program,
        definitions: defs.to_vec(),
        outputs,
        transitive_ancestors,
        transitive_descendants,
        edb_relations,
        uses_selected_action,
        uses_selected_click,
        target_clauses,
    })
}

impl CompiledRelationalProgram {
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
    let slices: Vec<&[u8]> = col_bytes.iter().map(Vec::as_slice).collect();
    provider.create_buffer_from_slices(&slices, schema.clone())
}

fn upload_u64_set(provider: &CudaKernelProvider, values: &BTreeSet<u64>) -> Result<CudaBuffer> {
    let schema = Schema::new(vec![("col0".to_string(), ScalarType::U64)]);
    if values.is_empty() {
        return provider.create_empty_buffer(schema);
    }
    let slice: Vec<u64> = values.iter().copied().collect();
    provider.create_buffer_from_slice::<u64>(&slice, schema)
}

fn upload_u64_pair_single(
    provider: &CudaKernelProvider,
    schema: &Schema,
    pair: Option<(u64, u64)>,
) -> Result<CudaBuffer> {
    let Some((a, b)) = pair else {
        return provider.create_empty_buffer(schema.clone());
    };
    let c0 = a.to_le_bytes();
    let c1 = b.to_le_bytes();
    provider.create_buffer_from_slices(&[&c0[..], &c1[..]], schema.clone())
}

fn download_u64_pair(provider: &CudaKernelProvider, buf: &CudaBuffer) -> Result<Vec<(u64, u64)>> {
    let c0 = provider.download_column::<u64>(buf, 0)?;
    let c1 = provider.download_column::<u64>(buf, 1)?;
    let mut rows: Vec<(u64, u64)> = c0.into_iter().zip(c1).collect();
    rows.sort_unstable();
    rows.dedup();
    Ok(rows)
}

fn download_u64_triple(
    provider: &CudaKernelProvider,
    buf: &CudaBuffer,
) -> Result<Vec<(u64, u64, u64)>> {
    let c0 = provider.download_column::<u64>(buf, 0)?;
    let c1 = provider.download_column::<u64>(buf, 1)?;
    let c2 = provider.download_column::<u64>(buf, 2)?;
    let mut rows: Vec<(u64, u64, u64)> = c0
        .into_iter()
        .zip(c1)
        .zip(c2)
        .map(|((a, b), c)| (a, b, c))
        .collect();
    rows.sort_unstable();
    rows.dedup();
    Ok(rows)
}

fn download_u64_quad(
    provider: &CudaKernelProvider,
    buf: &CudaBuffer,
) -> Result<Vec<(u64, u64, u64, u64)>> {
    let c0 = provider.download_column::<u64>(buf, 0)?;
    let c1 = provider.download_column::<u64>(buf, 1)?;
    let c2 = provider.download_column::<u64>(buf, 2)?;
    let c3 = provider.download_column::<u64>(buf, 3)?;
    let mut rows: Vec<(u64, u64, u64, u64)> = c0
        .into_iter()
        .zip(c1)
        .zip(c2)
        .zip(c3)
        .map(|(((a, b), c), d)| (a, b, c, d))
        .collect();
    rows.sort_unstable();
    rows.dedup();
    Ok(rows)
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
        let store = RelationStore::new(Arc::clone(&provider));
        Ok(Self {
            compiled,
            provider,
            store,
            cached_store: None,
            session_runtime: None,
            enabled_ids: BTreeSet::new(),
            last_selected_action: None,
            last_selected_click: None,
        })
    }

    /// Apply a live GPU DRed delta on `__xlog_rule_enabled` when activity flags change.
    pub(super) fn set_enabled_ids(
        &mut self,
        next_enabled: BTreeSet<u64>,
    ) -> Result<Option<LogicDeltaReport>> {
        if self.session_runtime.is_none() || self.cached_store.is_none() {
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
            .then(|| upload_u64_set(&self.provider, &to_insert))
            .transpose()?;
        let delete_buf = (!to_delete.is_empty())
            .then(|| upload_u64_set(&self.provider, &to_delete))
            .transpose()?;
        let mut deltas = HashMap::new();
        deltas.insert(
            RULE_ENABLED_PRED.to_string(),
            RelationDelta::new(insert_buf, delete_buf),
        );
        let report = self
            .compiled
            .program
            .apply_relation_deltas_with_session_runtime(
                Arc::clone(&self.provider),
                &mut self.store,
                &mut self.cached_store,
                &mut self.session_runtime,
                deltas,
            )?;
        self.enabled_ids = next_enabled;
        Ok(Some(report))
    }

    fn sync_scene_edb(
        &mut self,
        scene_facts: &SceneFacts,
        action: Option<GridAction>,
        enabled_target: &BTreeSet<u64>,
    ) -> Result<(bool, bool)> {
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
        let mut next_edb: HashMap<String, CudaBuffer> = HashMap::new();
        for edb_name in &self.compiled.edb_relations {
            let schema = self
                .compiled
                .program
                .schemas()
                .get(edb_name)
                .ok_or_else(|| invalid(format!("missing schema for EDB relation {edb_name:?}")))?;
            let buf = match scene_facts.relations.get(edb_name) {
                Some(SceneRelationData::Rows(rows)) => {
                    pack_rows_for_schema(&self.provider, edb_name, rows, schema)?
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
                    self.provider
                        .from_dlpack_tensors_with_schema(schema.clone(), tensors)?
                }
                None if edb_name == SELECTED_ACTION_PRED => {
                    if let Some(act) = action {
                        let row = vec![vec![act.id as i128]];
                        pack_rows_for_schema(&self.provider, edb_name, &row, schema)?
                    } else {
                        self.provider.create_empty_buffer(schema.clone())?
                    }
                }
                None if edb_name == SELECTED_CLICK_PRED => {
                    if let Some((x, y)) = action.and_then(|act| act.click) {
                        let row = vec![vec![x as i128, y as i128]];
                        pack_rows_for_schema(&self.provider, edb_name, &row, schema)?
                    } else {
                        self.provider.create_empty_buffer(schema.clone())?
                    }
                }
                None => self.provider.create_empty_buffer(schema.clone())?,
            };
            next_edb.insert(edb_name.clone(), buf);
        }

        if self.session_runtime.is_none() || self.cached_store.is_none() {
            let enabled_buf = upload_u64_set(&self.provider, enabled_target)?;
            self.store.put(RULE_ENABLED_PRED, enabled_buf);
            for (name, buf) in next_edb {
                self.store.put(&name, buf);
            }
            let mut runtime = self.compiled.program.create_session_runtime(
                Arc::clone(&self.provider),
                &self.store,
                false,
            )?;
            let (_, mat_store) = self
                .compiled
                .program
                .evaluate_with_session_runtime(Arc::clone(&self.provider), &mut runtime)?;
            self.cached_store = Some(mat_store);
            self.session_runtime = Some(runtime);
            self.enabled_ids = enabled_target.clone();
        } else {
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
                    .then(|| upload_u64_set(&self.provider, &to_ins))
                    .transpose()?;
                let del_buf = (!to_del.is_empty())
                    .then(|| upload_u64_set(&self.provider, &to_del))
                    .transpose()?;
                deltas.insert(
                    RULE_ENABLED_PRED.to_string(),
                    RelationDelta::new(ins_buf, del_buf),
                );
            }
            for (name, new_buf) in next_edb {
                let new_rows = self.provider.device_row_count(&new_buf)?;
                let old_buf_opt = self.store.get(&name);
                let old_rows = match old_buf_opt {
                    Some(b) => self.provider.device_row_count(b)?,
                    None => 0,
                };
                if new_rows == 0 && old_rows == 0 {
                    continue;
                }
                let del = if old_rows > 0 {
                    Some(
                        self.provider
                            .clone_buffer(old_buf_opt.expect("old_rows > 0 implies Some"))?,
                    )
                } else {
                    None
                };
                let ins = if new_rows > 0 { Some(new_buf) } else { None };
                deltas.insert(name, RelationDelta::new(ins, del));
            }
            if !deltas.is_empty() {
                self.compiled
                    .program
                    .apply_relation_deltas_with_session_runtime(
                        Arc::clone(&self.provider),
                        &mut self.store,
                        &mut self.cached_store,
                        &mut self.session_runtime,
                        deltas,
                    )?;
                self.enabled_ids = enabled_target.clone();
            }
        }
        self.last_selected_action = if !caller_owns_action && self.compiled.uses_selected_action {
            action.map(|a| a.id as u64)
        } else {
            None
        };
        self.last_selected_click = if !caller_owns_click && self.compiled.uses_selected_click {
            action.and_then(|a| a.click.map(|(x, y)| (x as u64, y as u64)))
        } else {
            None
        };
        Ok((caller_owns_action, caller_owns_click))
    }

    fn update_selected_action_delta(
        &mut self,
        action: GridAction,
        caller_owns_action: bool,
        caller_owns_click: bool,
    ) -> Result<()> {
        let mut deltas = HashMap::new();
        let next_act = action.id as u64;
        if self.compiled.uses_selected_action
            && !caller_owns_action
            && self.last_selected_action != Some(next_act)
        {
            let ins = Some(upload_u64_set(&self.provider, &BTreeSet::from([next_act]))?);
            let del = self
                .last_selected_action
                .map(|prev| upload_u64_set(&self.provider, &BTreeSet::from([prev])))
                .transpose()?;
            deltas.insert(
                SELECTED_ACTION_PRED.to_string(),
                RelationDelta::new(ins, del),
            );
            self.last_selected_action = Some(next_act);
        }
        let next_click = action.click.map(|(x, y)| (x as u64, y as u64));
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
            self.last_selected_click = next_click;
        }
        if !deltas.is_empty() {
            self.compiled
                .program
                .apply_relation_deltas_with_session_runtime(
                    Arc::clone(&self.provider),
                    &mut self.store,
                    &mut self.cached_store,
                    &mut self.session_runtime,
                    deltas,
                )?;
        }
        Ok(())
    }

    fn read_enabled_and_ablated(
        &mut self,
        action_role_width: Option<usize>,
        base_action_role_features: Option<&[u8]>,
        enabled_target: &BTreeSet<u64>,
        disabled_rule_id: Option<&str>,
        collect_provenance: bool,
    ) -> Result<RelationalEvaluationPair> {
        let enabled = self.read_current_outputs(
            action_role_width,
            base_action_role_features,
            collect_provenance,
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
        let _ = self.set_enabled_ids(ablated_target)?;
        let ablated_res = self.read_current_outputs(
            action_role_width,
            base_action_role_features,
            collect_provenance,
        );
        // Always restore the session's active rule set before returning, even on read error.
        let restore_res = self.set_enabled_ids(enabled_target.clone());
        let ablated = ablated_res?;
        restore_res?;

        let disabled_calls = enabled
            .derived_tuples
            .difference(&ablated.derived_tuples)
            .count();
        let ablated_patch_mask = match action_role_width {
            Some(width) if width > 0 => {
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
        action_role_width: Option<usize>,
        base_action_role_features: Option<&[u8]>,
        disabled_rule_id: Option<&str>,
        collect_provenance: bool,
    ) -> Result<RelationalEvaluationPair> {
        let enabled_target = self.compiled.effective_enabled_indices(None)?;
        let _ = self.sync_scene_edb(scene_facts, action, &enabled_target)?;
        self.read_enabled_and_ablated(
            action_role_width,
            base_action_role_features,
            &enabled_target,
            disabled_rule_id,
            collect_provenance,
        )
    }

    /// Evaluate a menu of actions sharing one static `scene_facts`: uploads static board EDB
    /// once and updates `selected_action` / `selected_click` via 1-row GPU DRed deltas.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_menu_shared_scene(
        &mut self,
        scene_facts: &SceneFacts,
        actions: &[GridAction],
        action_role_width: Option<usize>,
        base_action_role_features: Option<&[u8]>,
        disabled_rule_id: Option<&str>,
        collect_provenance: bool,
    ) -> Result<Vec<RelationalEvaluationPair>> {
        if actions.is_empty() {
            return Ok(Vec::new());
        }
        let enabled_target = self.compiled.effective_enabled_indices(None)?;
        let (caller_owns_action, caller_owns_click) =
            self.sync_scene_edb(scene_facts, Some(actions[0]), &enabled_target)?;
        let action_dependent = (self.compiled.uses_selected_action && !caller_owns_action)
            || (self.compiled.uses_selected_click && !caller_owns_click);

        let first = self.read_enabled_and_ablated(
            action_role_width,
            base_action_role_features,
            &enabled_target,
            disabled_rule_id,
            collect_provenance,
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
            )?);
        }
        Ok(results)
    }

    fn read_current_outputs(
        &self,
        action_role_width: Option<usize>,
        base_action_role_features: Option<&[u8]>,
        collect_provenance: bool,
    ) -> Result<RelationalSceneOutput> {
        let store = self
            .cached_store
            .as_ref()
            .ok_or_else(|| invalid("relational runtime has no materialized store"))?
            .as_relation_store();

        let num_defs = self.compiled.definitions.len();
        let mut derived_patches_by_def: Vec<Vec<(u64, u64)>> = vec![Vec::new(); num_defs];
        let mut fired_rule_ids = Vec::new();
        let mut rule_provenance = Vec::new();
        let mut derived_effects = Vec::new();
        let mut derived_hazards = Vec::new();
        let mut derived_subgoals = Vec::new();
        let mut derived_tuples = BTreeSet::new();
        let mut downloaded_trace_rows: BTreeMap<String, Vec<Vec<i128>>> = BTreeMap::new();
        let mut skipped_trace_rels: BTreeSet<String> = BTreeSet::new();

        for (idx, (def, output)) in self
            .compiled
            .definitions
            .iter()
            .zip(&self.compiled.outputs)
            .enumerate()
        {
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

                    let patch_pairs: Vec<(u64, u64)> = if let Some(buf) = store.get(patch_pred) {
                        download_u64_pair(&self.provider, buf)?
                    } else {
                        Vec::new()
                    };

                    for &o in &obj_ids {
                        derived_tuples.insert((idx, "role".to_string(), vec![i128::from(o)]));
                    }
                    if !obj_ids.is_empty() || !patch_pairs.is_empty() {
                        fired_rule_ids.push(def.rule_id.clone());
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
                        rule_provenance.push(RelationalRuleProvenance {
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
                    derived_patches_by_def[idx] = patch_pairs;
                }
                CompiledDefinitionOutput::Predicate { def_pred } => {
                    let rows = if let Some(buf) = store.get(def_pred) {
                        download_relation_rows(&self.provider, buf)?.unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                    if !rows.is_empty() {
                        fired_rule_ids.push(def.rule_id.clone());
                        let mut obj_ids: Vec<u64> = rows
                            .iter()
                            .filter_map(|row| row.first().and_then(|&v| u64::try_from(v).ok()))
                            .collect();
                        obj_ids.sort_unstable();
                        obj_ids.dedup();
                        let proof_count = rows.len();
                        for row in rows {
                            derived_tuples.insert((idx, "predicate".to_string(), row));
                        }
                        rule_provenance.push(RelationalRuleProvenance {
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
                CompiledDefinitionOutput::Effect { effect_preds } => {
                    let mut proof_count = 0usize;
                    let mut obj_ids = Vec::new();
                    for &(eff_kind, ref pred_name) in effect_preds {
                        let Some(buf) = store.get(pred_name) else {
                            continue;
                        };
                        match eff_kind {
                            EffectPredicateKind::Translate => {
                                for (obj, dx_enc, dy_enc, prio) in
                                    download_u64_quad(&self.provider, buf)?
                                {
                                    let _ = decode_encoded_offset(dx_enc)?;
                                    let _ = decode_encoded_offset(dy_enc)?;
                                    proof_count += 1;
                                    obj_ids.push(obj);
                                    derived_tuples.insert((
                                        idx,
                                        eff_kind.predicate_name().to_string(),
                                        vec![
                                            i128::from(obj),
                                            i128::from(dx_enc),
                                            i128::from(dy_enc),
                                            i128::from(prio),
                                        ],
                                    ));
                                    derived_effects.push((
                                        idx,
                                        DerivedRelationalEffect::Translate {
                                            rule_id: def.rule_id.clone(),
                                            object_id: obj,
                                            dx_enc,
                                            dy_enc,
                                            priority_bp: prio,
                                            confidence_bp: def.confidence_bp,
                                        },
                                    ));
                                }
                            }
                            EffectPredicateKind::RecolorFrom => {
                                for (obj, src_obj, prio) in
                                    download_u64_triple(&self.provider, buf)?
                                {
                                    proof_count += 1;
                                    obj_ids.push(obj);
                                    derived_tuples.insert((
                                        idx,
                                        eff_kind.predicate_name().to_string(),
                                        vec![
                                            i128::from(obj),
                                            i128::from(src_obj),
                                            i128::from(prio),
                                        ],
                                    ));
                                    derived_effects.push((
                                        idx,
                                        DerivedRelationalEffect::RecolorFrom {
                                            rule_id: def.rule_id.clone(),
                                            object_id: obj,
                                            source_object_id: src_obj,
                                            priority_bp: prio,
                                            confidence_bp: def.confidence_bp,
                                        },
                                    ));
                                }
                            }
                            EffectPredicateKind::RecolorColor => {
                                for (obj, target_color, prio) in
                                    download_u64_triple(&self.provider, buf)?
                                {
                                    proof_count += 1;
                                    obj_ids.push(obj);
                                    derived_tuples.insert((
                                        idx,
                                        eff_kind.predicate_name().to_string(),
                                        vec![
                                            i128::from(obj),
                                            i128::from(target_color),
                                            i128::from(prio),
                                        ],
                                    ));
                                    derived_effects.push((
                                        idx,
                                        DerivedRelationalEffect::RecolorColor {
                                            rule_id: def.rule_id.clone(),
                                            object_id: obj,
                                            target_color,
                                            priority_bp: prio,
                                            confidence_bp: def.confidence_bp,
                                        },
                                    ));
                                }
                            }
                            EffectPredicateKind::Despawn => {
                                for (obj, bg_color, prio) in
                                    download_u64_triple(&self.provider, buf)?
                                {
                                    proof_count += 1;
                                    obj_ids.push(obj);
                                    derived_tuples.insert((
                                        idx,
                                        eff_kind.predicate_name().to_string(),
                                        vec![
                                            i128::from(obj),
                                            i128::from(bg_color),
                                            i128::from(prio),
                                        ],
                                    ));
                                    derived_effects.push((
                                        idx,
                                        DerivedRelationalEffect::Despawn {
                                            rule_id: def.rule_id.clone(),
                                            object_id: obj,
                                            bg_color,
                                            priority_bp: prio,
                                            confidence_bp: def.confidence_bp,
                                        },
                                    ));
                                }
                            }
                            EffectPredicateKind::SpawnCopy => {
                                for (src_obj, dx_enc, dy_enc, prio) in
                                    download_u64_quad(&self.provider, buf)?
                                {
                                    let _ = decode_encoded_offset(dx_enc)?;
                                    let _ = decode_encoded_offset(dy_enc)?;
                                    proof_count += 1;
                                    obj_ids.push(src_obj);
                                    derived_tuples.insert((
                                        idx,
                                        eff_kind.predicate_name().to_string(),
                                        vec![
                                            i128::from(src_obj),
                                            i128::from(dx_enc),
                                            i128::from(dy_enc),
                                            i128::from(prio),
                                        ],
                                    ));
                                    derived_effects.push((
                                        idx,
                                        DerivedRelationalEffect::SpawnCopy {
                                            rule_id: def.rule_id.clone(),
                                            source_object_id: src_obj,
                                            dx_enc,
                                            dy_enc,
                                            priority_bp: prio,
                                            confidence_bp: def.confidence_bp,
                                        },
                                    ));
                                }
                            }
                        }
                    }
                    if proof_count > 0 {
                        fired_rule_ids.push(def.rule_id.clone());
                        obj_ids.sort_unstable();
                        obj_ids.dedup();
                        rule_provenance.push(RelationalRuleProvenance {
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
                        fired_rule_ids.push(def.rule_id.clone());
                        let proof_count = rows.len();
                        for (action_id, risk_bp) in rows {
                            derived_tuples.insert((
                                idx,
                                HAZARD_FLAG_PRED.to_string(),
                                vec![i128::from(action_id), i128::from(risk_bp)],
                            ));
                            derived_hazards.push(DerivedRelationalHazard {
                                rule_id: def.rule_id.clone(),
                                action_id,
                                risk_bp,
                                confidence_bp: def.confidence_bp,
                            });
                        }
                        rule_provenance.push(RelationalRuleProvenance {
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
                        fired_rule_ids.push(def.rule_id.clone());
                        let proof_count = rows.len();
                        for (goal_id, score_bp) in rows {
                            derived_tuples.insert((
                                idx,
                                SUBGOAL_SATISFIED_PRED.to_string(),
                                vec![i128::from(goal_id), i128::from(score_bp)],
                            ));
                            derived_subgoals.push(DerivedRelationalSubgoal {
                                rule_id: def.rule_id.clone(),
                                goal_id,
                                score_bp,
                                confidence_bp: def.confidence_bp,
                            });
                        }
                        rule_provenance.push(RelationalRuleProvenance {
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

        let (role_bytes, fired_patch_mask) = match action_role_width {
            Some(width) if width > 0 => build_localized_role_bytes(
                width,
                &self.compiled.definitions,
                &self.enabled_ids,
                base_action_role_features,
                &derived_patches_by_def,
            )?,
            _ => (Vec::new(), vec![false; GRID_PATCHES]),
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
            "effect_translate",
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
            "actor_dir",
            concat!(
                "pred obj_tag(u64, u64).\n",
                "pred selected_action(u64).\n",
                "pred actor_dir(u64, u64, u64).\n",
                "actor_dir(O, 65, 64) :- obj_tag(O, 1), selected_action(4).\n",
            ),
            RelationalDefinitionKind::Predicate,
            &[],
            9000,
        );
        let p_eff = sample_typed_def(
            "move_and_paint",
            concat!(
                "pred adjacent(u64, u64).\n",
                "pred effect_translate(u64, u64, u64, u64).\n",
                "pred effect_recolor_from(u64, u64, u64).\n",
                "effect_translate(O, DxEnc, DyEnc, 8000) :- actor_dir(O, DxEnc, DyEnc).\n",
                "effect_recolor_from(O, B, 7500) :- actor_dir(O, _, _), adjacent(O, B).\n",
            ),
            RelationalDefinitionKind::Effect,
            &["actor_dir"],
            9500,
        );
        let p_haz = sample_typed_def(
            "lava_hazard",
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
                "subgoal_satisfied(1, 10000) :- actor_dir(O, _, _), on_goal(O).\n",
            ),
            RelationalDefinitionKind::Subgoal,
            &["actor_dir"],
            8000,
        );

        // Compiles cleanly even with action_role_width = None (no Role definitions present).
        let compiled = compile_relational_program(&[p_actor, p_eff, p_haz, p_sub], None).unwrap();
        assert!(compiled.uses_selected_action);
        assert!(!compiled.uses_selected_click);
        assert!(compiled.edb_relations.contains("selected_action"));
        assert!(compiled.edb_relations.contains("obj_tag"));
        assert!(!compiled.edb_relations.contains("actor_dir"));
        assert!(!compiled.edb_relations.contains("obj_patch"));
        // Retracting parent Predicate cascades to both Effect and Subgoal descendants.
        assert_eq!(
            compiled
                .effective_enabled_indices(Some("actor_dir"))
                .unwrap(),
            BTreeSet::from([2])
        );
    }

    #[test]
    fn non_role_definitions_never_clear_action_role_channels() {
        let eff = sample_typed_def(
            "eff_move",
            "pred obj_tag(u64, u64).\npred effect_translate(u64, u64, u64, u64).\neffect_translate(O, 65, 64, 5000) :- obj_tag(O, 1).",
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
        // Effect with wrong effect_translate schema (i64 instead of bias-64 u64) fails closed.
        assert!(validate_new_definition(
            &[],
            "bad_eff_schema",
            "pred a(u64).\npred effect_translate(u64, i64, i64, u64).\neffect_translate(X, 1, 0, 5000) :- a(X).",
            None,
            vec![],
            RelationalDefinitionKind::Effect,
            8000,
            None,
        )
        .is_err());
        // Offset encoding/decoding bounds.
        assert_eq!(decode_encoded_offset(0).unwrap(), -64);
        assert_eq!(decode_encoded_offset(64).unwrap(), 0);
        assert_eq!(decode_encoded_offset(128).unwrap(), 64);
        assert!(decode_encoded_offset(129).is_err());
        assert_eq!(encode_signed_offset(-64).unwrap(), 0);
        assert_eq!(encode_signed_offset(0).unwrap(), 64);
        assert_eq!(encode_signed_offset(64).unwrap(), 128);
        assert!(encode_signed_offset(65).is_err());
        assert!(encode_signed_offset(-65).is_err());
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
            "pred a(u64).\neffect_despawn(X, 0, 5000) :- a(X).",
            None,
            vec![],
            RelationalDefinitionKind::Subgoal,
            8000,
            None,
        )
        .is_err());
    }
}
