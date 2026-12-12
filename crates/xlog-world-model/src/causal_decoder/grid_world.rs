//! Native transition model over three public frames and a menu of legal actions.

use super::grid::{GridAction, ACTIONS};
use super::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::sync::Mutex;
use xlog_cuda::tensor::{
    DenseGridTarget, SparseAttentionBias, GRID_CELLS, GRID_COLORS, GRID_READOUT, GRID_SIDE,
    GRID_TOKENS,
};
use xlog_cuda::DlpackManagedTensor;

mod edits;
mod encoding;
mod graph;
pub mod meta_datalog;
pub mod relational;
pub mod symbolic_prior;
pub use edits::{
    LanguageConstraint, LanguageVersion, SpatialEdit, SpatialEditOperand, SpatialEditOperation,
    SpatialEditScore, SpatialEditorConfig, SpatialInsertion, SpatialPreferenceFit,
};
use encoding::{patch_coordinate, ActionFeatures, GridEncoding};
use graph::{GridGraphOptions, DEPTHS, ENCODE, MAX_EPISODE_STATE_SLOTS, REFINE, WORLD};
pub use meta_datalog::{
    ast_predicate_hash, RelationalAcquisitionEvaluation, RelationalAcquisitionRule,
    BUILTIN_INITIAL_ACQUISITION_RULE,
};
pub use relational::{
    DerivedRelationalEffect, DerivedRelationalHazard, DerivedRelationalSubgoal, DisabledScope,
    RelationalActivationReport, RelationalDefinition, RelationalDefinitionKind,
    RelationalProofTrace, RelationalRuleProvenance, RelationalWeightReport, SceneFacts,
    SceneRelationData, DEFAULT_CONFIDENCE_BP, GRID_PATCHES, MAX_CONFIDENCE_BP,
};
pub use symbolic_prior::{
    confidence_bp_to_probability, DirectRelationalInputs, RelationalPriorGrads,
    RelationalRouteEdge, RelationalValueEdge,
};
use xlog_ir::tensor::TensorParameter;

/// Combined exact reverse-mode gradients with respect to sparse COO relational inputs
/// (`P_sym` factorized prior path + CSR structural attention bias path).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RelationalVjpResult {
    /// Exact scalar dense-grid loss for this transition (`0.0` when returned from batch training).
    pub loss: f32,
    /// Combined `∂L/∂w_r` (`psym_grad_rule_weights + attn_grad_rule_weights`).
    pub grad_rule_weights: Vec<f32>,
    /// Combined `∂L/∂edge_val[e]` (`psym_grad_edge_weights + attn_grad_edge_weights`).
    pub grad_edge_weights: Vec<f32>,
    /// `∂L/∂edge_val[v]` through `P_sym`.
    pub grad_value_weights: Vec<f32>,
    /// `∂L/∂w_r` contribution from the `P_sym` factorized prior path alone.
    pub psym_grad_rule_weights: Vec<f32>,
    /// `∂L/∂w_r` contribution from the CSR structural attention bias path summed across passes & heads.
    pub attn_grad_rule_weights: Vec<f32>,
    /// Per-pass, per-head attention-bias gradient `∂L/∂w_{head,r}^{(t)}` in row-major
    /// `[pass_count, heads, num_rules]` order (`pass_count == 1` when tied, `DEPTHS` when untied).
    pub grad_attention_rule_weights: Vec<f32>,
    /// Shape `[pass_count, heads, num_rules]` of `grad_attention_rule_weights`.
    pub attention_rule_weights_shape: [usize; 3],
    /// `∂L/∂edge_val[e]` contribution from the `P_sym` path alone.
    pub psym_grad_edge_weights: Vec<f32>,
    /// `∂L/∂edge_val[e]` contribution from the CSR structural attention bias path alone.
    pub attn_grad_edge_weights: Vec<f32>,
}

/// Maximum number of sequential transitions per chunk in `fit_sequence`.
pub const MAX_SEQUENCE_CHUNK_LEN: usize = 32;
const VALUE_HUBER_DELTA: f32 = 1.0;

/// Last public frame of one observation, in raster order; 16 is padding.
pub type GridWorldFrame = [u8; GRID_CELLS];
/// Counts indexed by current colour and observed next colour.
pub type GridPriorCounts = [[u64; GRID_COLORS]; GRID_COLORS];

/// Calibration for the untrained colour head of a new spatial model.
pub struct GridWorldPrior {
    /// Observed transition counts. Omission gives every visible cell a 1% change probability.
    pub counts: Option<GridPriorCounts>,
    /// Pool keep and change counts across the palette and distribute change mass uniformly.
    pub symmetric: bool,
}

impl From<Option<GridPriorCounts>> for GridWorldPrior {
    fn from(counts: Option<GridPriorCounts>) -> Self {
        Self {
            counts,
            symmetric: false,
        }
    }
}

/// Cell and patch readouts for action-conditioned predictions.
pub struct GridWorldReadout {
    /// Learn a direct change and colour correction for each cell.
    pub local_residual: bool,
    /// Add a palette-equivariant neighbour-copy branch to the local readout.
    pub neighbor_copy: bool,
    /// Read each refined cell slot with shared weights and its local window. Requires local supervision.
    pub shared_cell_head: bool,
    /// Number of action-specific role features per spatial patch. Zero omits their projection.
    pub action_role_width: usize,
    /// Add per-patch zero-init symbolic AdaLN and Q/K modulation inside refinement blocks.
    pub symbolic_attention_modulation: bool,
    /// Enable sparse CSR structural attention bias `Σ_r w_{head,r}^{(t)} · A_r` in refinement attention layers.
    pub relational_attention_bias: bool,
    /// Tie relational attention bias weights across refinement passes (`[1, heads, R]` instead of `[DEPTHS, heads, R]`).
    pub tie_relational_attention_weights: bool,
    /// Zero-initialize output residual head weights (`*.outcome.weight`) so step-0 residual is exact zero.
    pub zero_init_residual_head: bool,
    /// Refinement depth (`1..=4`, default `4`) at which acquired spatial insertions execute.
    pub insertion_depth: Option<usize>,
    /// Apply 2D spatial rotary embeddings on the 32x32 patch grid (CLS unrotated) in attention.
    pub spatial_rope_2d: bool,
    /// Number of recurrent episode-state slots (`0..=8`, width `slots * hidden_width`).
    pub episode_state_slots: usize,
    /// Use slot-routed per-patch cross-projection instead of global row-0 broadcast for episode state.
    pub spatial_episode_state: bool,
    /// Use attentive `SoftmaxCols` write pooling, identity-initialized slot mixing, GRU forget-biased
    /// slot updates, and direct 1-hop FP32 memory read before cell readouts. Requires
    /// `episode_state_slots > 0` and `spatial_episode_state = true`.
    pub gated_episode_memory: bool,
    /// Add zero-initialized signed scalar value heads (`expected_value` for `V(s)` and `action_q` for `Q(s, a)`).
    pub signed_value_head: bool,
}

impl From<bool> for GridWorldReadout {
    fn from(local_residual: bool) -> Self {
        Self {
            local_residual,
            neighbor_copy: false,
            shared_cell_head: false,
            action_role_width: 0,
            symbolic_attention_modulation: false,
            relational_attention_bias: false,
            tie_relational_attention_weights: false,
            zero_init_residual_head: true,
            insertion_depth: None,
            spatial_rope_2d: false,
            episode_state_slots: 0,
            spatial_episode_state: false,
            gated_episode_memory: false,
            signed_value_head: false,
        }
    }
}

/// Per-update weighting for the fact of change, conditional colour, and optional scalar value head.
pub struct GridWorldCellLoss {
    /// Optional fixed fraction of the loss assigned to all changed cells in the batch.
    pub changed_weight: Option<f32>,
    /// Positive calibrated multiplier on the binary change loss under per-cell weighting.
    pub change_loss_scale: f32,
    /// Positive calibrated multiplier on the conditional colour cross-entropy loss for changed cells.
    pub color_loss_scale: f32,
    /// Nonnegative multiplier on the smooth Huber value loss when `value_target` is provided.
    pub value_loss_scale: f32,
}

impl<T: Into<Option<f32>>> From<T> for GridWorldCellLoss {
    fn from(changed_weight: T) -> Self {
        Self {
            changed_weight: changed_weight.into(),
            change_loss_scale: 1.0,
            color_loss_scale: 1.0,
            value_loss_scale: 1.0,
        }
    }
}

fn invalid(message: impl std::fmt::Display) -> XlogError {
    XlogError::Compilation(format!("grid world model: {message}"))
}

fn is_zero_initialized_grid_parameter(name: &str, readout: &GridWorldReadout) -> bool {
    let zero_episode_in = name == graph::EPISODE_IN_WEIGHT
        && !readout.zero_init_residual_head
        && !readout.gated_episode_memory;
    (readout.zero_init_residual_head && name.ends_with(".outcome.weight"))
        || name.ends_with(".bias")
        || name == graph::ACTION_ROLE_WEIGHT
        || zero_episode_in
        || name.contains(".sym_")
}

fn initialize_grid_parameter(
    executor: &TensorExecutor,
    parameter: &TensorParameter,
    readout: &GridWorldReadout,
    random: &mut NumericalSeed,
) -> Result<NativeTensor> {
    match parameter.name.as_str() {
        graph::EPISODE_SLOT_MIX_WEIGHT => initialize_identity_matrix(executor, parameter),
        graph::EPISODE_GATE_BIAS => {
            initialize_constant_matrix(executor, parameter, graph::EPISODE_GATE_BIAS_INIT)
        }
        graph::EPISODE_WRITE_SALIENCE_WEIGHT => {
            initialize_constant_matrix(executor, parameter, graph::EPISODE_WRITE_SALIENCE_INIT)
        }
        graph::EPISODE_GATE_SALIENCE_WEIGHT => {
            initialize_constant_matrix(executor, parameter, graph::EPISODE_GATE_SALIENCE_INIT)
        }
        graph::EPISODE_FRAME_WEIGHT => initialize_scaled_matrix(executor, parameter, random, 4.0),
        name if name.starts_with("grid.episode_gate_") && name.ends_with(".weight") => {
            initialize_scaled_matrix(executor, parameter, random, 0.1)
        }
        name => {
            let zero = is_zero_initialized_grid_parameter(name, readout);
            initialize_matrix(executor, parameter, (!zero).then_some(random))
        }
    }
}

/// Public information for a single proposed action, in raster-ordered little-endian FP32.
#[derive(Default)]
pub struct GridWorldActionInputs {
    /// Sixteen normalized log probabilities per cell, before observing this action's outcome.
    pub prior_log_probs: Option<Vec<u8>>,
    /// One row per 2-by-2 patch at the width saved with the model.
    pub action_role_features: Option<Vec<u8>>,
    /// Omit the action-specific role contribution for this prediction or update.
    pub disable_role_features: bool,
    /// Optional EDB scene facts evaluated by registered GPU Datalog/DRed relational definitions.
    pub scene_facts: Option<SceneFacts>,
    /// Optional direct sparse COO state-routing edges `(rule_slot, dst_cell, src_cell, edge_val)`.
    pub relational_edges: Option<Vec<RelationalRouteEdge>>,
    /// Optional direct sparse COO discrete value assignments `(rule_slot, dst_cell, value, edge_val)`.
    pub relational_values: Option<Vec<RelationalValueEdge>>,
    /// Optional rule weights `w_r` aligned with `relational_edges` / `relational_values`.
    pub rule_weights: Option<Vec<f32>>,
    /// Optional per-pass, per-head attention bias weights `w_{head,r}^{(t)}`
    /// (`[DEPTHS, heads, R]`, tied `[heads, R]`, or `[R]`).
    pub attention_rule_weights: Option<Vec<f32>>,
}

/// One actually played transition, with history ordered from oldest to newest.
pub struct GridWorldExample {
    /// Three public frames at the decision boundary.
    pub frames: [Box<GridWorldFrame>; 3],
    /// Legal action IDs at that decision.
    pub available_actions: Vec<usize>,
    /// Executed public move.
    pub action: GridAction,
    /// Last frame of its observed response.
    pub next_frame: Box<GridWorldFrame>,
    /// Observed nonnegative progress, absent when the outcome horizon is censored.
    pub progress: Option<f32>,
    /// Optional signed finite state-value target `V(s)`, requires `signed_value_head=true`.
    pub value_target: Option<f32>,
    /// Optional signed finite action-value target `Q(s, a)`, requires `signed_value_head=true`.
    pub q_target: Option<f32>,
    /// Optional aligned additive features, one row per patch in raster order.
    pub role_features: Option<Vec<Vec<f32>>>,
    /// Public prior and roles at the decision boundary for the played action.
    pub action_inputs: GridWorldActionInputs,
}

/// Normalized action-conditioned predictions for the whole board.
pub struct GridWorldPrediction {
    /// Probability of any change at each public cell.
    pub p_changed: Vec<f32>,
    /// Log probabilities of all sixteen colours, including the probability of copying.
    pub color_log_probs: Vec<[f32; GRID_COLORS]>,
    /// Nonnegative prediction read from the global action token.
    pub expected_progress: f32,
    /// Signed state-value prediction `V(s)` (pre-action) when created with `signed_value_head=true`.
    pub expected_value: Option<f32>,
    /// Signed action-value prediction `Q(s, a)` (post-refinement) when created with `signed_value_head=true`.
    pub action_q: Option<f32>,
    /// Number of calls or relational derivations suppressed when `disabled_definition` was requested.
    pub disabled_calls: usize,
    /// Updated recurrent episode state as little-endian FP32 bytes when `episode_state_slots > 0`.
    pub episode_state: Option<Vec<u8>>,
    /// Ordered IDs of relational definitions that derived at least one tuple on this decision.
    pub fired_rule_ids: Vec<String>,
    /// Length-1024 patch mask marking spatial patches activated by derived relational definitions.
    pub fired_patch_mask: Vec<bool>,
    /// Per-rule derivation provenance for fired relational definitions.
    pub rule_provenance: Vec<RelationalRuleProvenance>,
    /// Derived symbolic object-transition effects from active `Effect` definitions.
    pub derived_effects: Vec<DerivedRelationalEffect>,
    /// Derived action hazard flags from active `Hazard` definitions.
    pub derived_hazards: Vec<DerivedRelationalHazard>,
    /// Derived subgoal satisfaction signals from active `Subgoal` definitions.
    pub derived_subgoals: Vec<DerivedRelationalSubgoal>,
    /// Number of visible cells where active `Effect` rules supplied a calibrated symbolic prior.
    pub symbolic_prior_applied_cells: usize,
}

/// Pure-symbolic transition rollout output executing GPU DRed + `P_sym` without the transformer.
pub struct SymbolicGridPrediction {
    /// Deterministic symbolic next board frame (`4096` raster-ordered palette bytes).
    pub symbolic_next_frame: GridWorldFrame,
    /// Optional `[4096, 16]` little-endian FP32 normalized log probabilities (`return_log_probs`).
    pub symbolic_prior_log_probs: Option<Vec<u8>>,
    /// Derived symbolic object-transition effects from active `Effect` definitions.
    pub derived_effects: Vec<DerivedRelationalEffect>,
    /// Derived action hazard flags from active `Hazard` definitions.
    pub derived_hazards: Vec<DerivedRelationalHazard>,
    /// Derived subgoal satisfaction signals from active `Subgoal` definitions.
    pub derived_subgoals: Vec<DerivedRelationalSubgoal>,
    /// Ordered IDs of relational definitions that derived at least one tuple.
    pub fired_rule_ids: Vec<String>,
    /// Length-1024 patch mask marking patches activated by `Role` or `Effect` rules.
    pub fired_patch_mask: Vec<bool>,
    /// Per-rule derivation provenance for fired relational definitions.
    pub rule_provenance: Vec<RelationalRuleProvenance>,
    /// Number of visible cells touched by active `Effect` rules (including stationary locks).
    pub symbolic_prior_applied_cells: usize,
    /// Number of visible cells whose symbolic next color differs from the current frame.
    pub symbolic_changed_cells: usize,
    /// Number of derived tuples suppressed when `disabled_definition` was requested.
    pub disabled_calls: usize,
}

/// Attention distribution shift between enabled and disabled action role features.
pub struct GridWorldAttentionKl {
    /// Mean KL across refinement layers over patches marked true in `fired_patch_mask`.
    pub attn_kl_fired: f64,
    /// Mean KL across refinement layers over patches marked false in `fired_patch_mask`.
    pub attn_kl_other: f64,
    /// Per-refinement-layer mean KL over fired patches.
    pub per_layer_fired: Vec<f64>,
    /// Per-refinement-layer mean KL over non-fired patches.
    pub per_layer_other: Vec<f64>,
}

/// One published minibatch update. Missing cell groups have no empirical mean.
pub struct GridWorldFit {
    /// Mean loss across the supervised stages, including the progress fit at refinement stages.
    pub total_loss: f32,
    /// Final-depth NLL on changed cells.
    pub changed_nll: Option<f64>,
    /// Final-depth NLL on stable cells.
    pub kept_nll: Option<f64>,
    /// Joint data gradient norm before clipping and decay.
    pub grad_norm: f32,
    /// Number of successfully published updates.
    pub step: u64,
}

/// Configuration for multi-step rollout / scheduled-sampling training on predicted frames.
#[derive(Clone, Copy, Debug)]
pub struct GridWorldRollout {
    /// Maximum consecutive steps before resetting the 3-frame window to ground truth (`1..=32`).
    pub rollout_horizon: usize,
    /// Probability of feeding `argmax(color_log_probs_{t-1})` at steps `t >= 1` (`0.0..=1.0`).
    pub scheduled_sampling_prob: f32,
    /// Deterministic seed used when `0.0 < scheduled_sampling_prob < 1.0`.
    pub seed: u64,
}

/// Result of one sequence or rollout update, optionally carrying detached final episode states
/// and per-step relational gradients.
pub struct GridWorldSequenceFit {
    /// Standard published minibatch metrics.
    pub fit: GridWorldFit,
    /// Detached final episode states (one per chunk) when requested with `return_final_states=true`.
    pub final_episode_states: Vec<Option<Vec<u8>>>,
    /// Per-step relational gradients when requested with `return_relational_grads=true`.
    pub relational_grads: Vec<RelationalVjpResult>,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Configuration {
    seed: u64,
    loops: usize,
    prior_counts: Option<GridPriorCounts>,
    #[serde(default, skip_serializing_if = "GridEncoding::is_packed")]
    encoding: GridEncoding,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    symmetric_prior: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    action_role_width: Option<usize>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    symbolic_attention_modulation: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    relational_attention_bias: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    tie_relational_attention_weights: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    insertion_depth: Option<usize>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    spatial_rope_2d: bool,
    #[serde(default, skip_serializing_if = "is_zero")]
    episode_state_slots: usize,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    spatial_episode_state: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    gated_episode_memory: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    signed_value_head: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    spatial_insertions: Vec<SpatialInsertion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    spatial_editor: Option<SpatialEditorConfig>,
    #[serde(default, skip_serializing_if = "LanguageVersion::is_default")]
    language_version: LanguageVersion,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    extra_parameters: Vec<TensorParameter>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    active_trainable: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    relational_definitions: Vec<RelationalDefinition>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    relational_acquisition_rules: Vec<RelationalAcquisitionRule>,
}

impl Configuration {
    fn graph_options(&self) -> GridGraphOptions {
        GridGraphOptions {
            symbolic_attention_modulation: self.symbolic_attention_modulation,
            relational_attention_bias: self.relational_attention_bias,
            insertion_depth: self.insertion_depth.unwrap_or(DEPTHS),
            spatial_rope_2d: self.spatial_rope_2d,
            episode_state_slots: self.episode_state_slots,
            spatial_episode_state: self.spatial_episode_state,
            gated_episode_memory: self.gated_episode_memory,
            signed_value_head: self.signed_value_head,
        }
    }

    fn episode_state_width(&self) -> usize {
        self.episode_state_slots * self.encoding.width()
    }
    fn prior(&self) -> [[f32; GRID_COLORS + 1]; GRID_COLORS] {
        if let (true, Some(table)) = (self.symmetric_prior, self.prior_counts.as_ref()) {
            // Add one observation to each of the sixteen by sixteen entries before pooling.
            let mut kept = GRID_COLORS as u128;
            let mut changed = (GRID_COLORS * (GRID_COLORS - 1)) as u128;
            for (before, row) in table.iter().enumerate() {
                for (after, &count) in row.iter().enumerate() {
                    if before == after {
                        kept += u128::from(count);
                    } else {
                        changed += u128::from(count);
                    }
                }
            }
            let mut row = [-((GRID_COLORS - 1) as f32).ln(); GRID_COLORS + 1];
            row[0] = ((changed as f64).ln() - (kept as f64).ln()) as f32;
            return [row; GRID_COLORS];
        }
        std::array::from_fn(|before| {
            let counts = std::array::from_fn::<_, GRID_COLORS, _>(|after| {
                self.prior_counts.as_ref().map_or_else(
                    || if before == after { 1485.0 } else { 1.0 },
                    |table| table[before][after] as f64 + 1.0,
                )
            });
            // Sum alternatives directly, including when a very frequent diagonal
            // would make subtraction of the diagonal from the total lose precision.
            let alternatives: f64 = counts
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != before)
                .map(|(_, n)| *n)
                .sum();
            std::array::from_fn(|i| {
                if i == 0 {
                    (alternatives.ln() - counts[before].ln()) as f32
                } else {
                    (counts[i - 1].ln() - alternatives.ln()) as f32
                }
            })
        })
    }
}

/// Three-frame encoding is shared across a menu. Training composes the same
/// registered encoder and refinement definitions on one uninterrupted reverse tape.
pub struct NativeGridWorldModel {
    model: NativeCausalModel,
    config: Configuration,
    memory_budget_bytes: u64,
    prior: [[f32; GRID_COLORS + 1]; GRID_COLORS],
    positions: NativeTensor,
    empty_action_roles: Option<NativeTensor>,
    encoder: Arc<TensorProgram>,
    decoder: Arc<TensorProgram>,
    training: Arc<TensorProgram>,
    last_gradient_norms: BTreeMap<String, f32>,
    relational_runtime: Mutex<Option<relational::RelationalRuntime>>,
}

fn position_rows(width: usize) -> Vec<f32> {
    let mut result = vec![0.0; GRID_TOKENS * width];
    for (patch, row) in result[width..].chunks_exact_mut(width).enumerate() {
        let coords = [patch / (GRID_SIDE / 2), patch % (GRID_SIDE / 2)];
        for (axis, features) in row.chunks_exact_mut(width / 2).enumerate() {
            for (i, pair) in features.chunks_exact_mut(2).enumerate() {
                let phase = coords[axis] as f32 / 10_000.0f32.powf(i as f32 / (width / 4) as f32);
                (pair[0], pair[1]) = phase.sin_cos();
            }
        }
    }
    result
}

fn upload(executor: &TensorExecutor, values: &[f32], width: usize) -> Result<NativeTensor> {
    let mut tensor = executor.allocate_tensor(TensorValueShape {
        rows: GRID_TOKENS,
        columns: width,
        float32: true,
    })?;
    let bytes = values
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect::<Vec<_>>();
    executor.write_tensor(&mut tensor, 0, &bytes)?;
    Ok(tensor)
}

impl NativeGridWorldModel {
    /// Initialize standalone registered weights on one budgeted native provider.
    pub fn create(
        device: usize,
        memory_budget_bytes: u64,
        seed: u64,
        loops: usize,
        prior: impl Into<GridWorldPrior>,
    ) -> Result<Self> {
        Self::create_with_readout(device, memory_budget_bytes, seed, loops, prior, false)
    }

    /// Initialize a spatial model with an optional shared action-conditioned cell readout.
    pub fn create_with_readout(
        device: usize,
        memory_budget_bytes: u64,
        seed: u64,
        loops: usize,
        prior: impl Into<GridWorldPrior>,
        readout: impl Into<GridWorldReadout>,
    ) -> Result<Self> {
        Self::create_with_local_supervision(
            device,
            memory_budget_bytes,
            seed,
            loops,
            prior,
            readout.into(),
            false,
        )
    }

    /// Optionally train the combined local readout directly before the four global refinements.
    pub fn create_with_local_supervision(
        device: usize,
        memory_budget_bytes: u64,
        seed: u64,
        loops: usize,
        prior: impl Into<GridWorldPrior>,
        readout: GridWorldReadout,
        supervised_local: bool,
    ) -> Result<Self> {
        let prior = prior.into();
        if readout.shared_cell_head && !supervised_local {
            return Err(invalid("shared_cell_head requires supervised_local"));
        }
        let encoding = match (
            readout.local_residual,
            readout.neighbor_copy,
            supervised_local,
        ) {
            (false, false, false) => GridEncoding::CellNeighborhoods,
            (true, false, false) => GridEncoding::LocalCellReadout,
            (true, true, false) => GridEncoding::LocalNeighborReadout,
            (true, true, true) if readout.shared_cell_head => GridEncoding::SharedCellHead,
            (true, true, true) => GridEncoding::LocalSupervisedNeighborReadout,
            (false, true, _) => return Err(invalid("neighbor_copy requires local_residual")),
            (_, false, true) => return Err(invalid("supervised_local requires neighbor_copy")),
        };
        let insertion_depth = readout.insertion_depth.unwrap_or(DEPTHS);
        if !(1..=DEPTHS).contains(&insertion_depth) {
            return Err(invalid(format!(
                "insertion_depth must be between 1 and {DEPTHS}"
            )));
        }
        if readout.symbolic_attention_modulation && readout.action_role_width == 0 {
            return Err(invalid(
                "symbolic_attention_modulation requires positive action_role_width",
            ));
        }
        if readout.episode_state_slots > MAX_EPISODE_STATE_SLOTS {
            return Err(invalid(format!(
                "episode_state_slots must be at most {MAX_EPISODE_STATE_SLOTS}"
            )));
        }
        if readout.spatial_episode_state && readout.episode_state_slots == 0 {
            return Err(invalid(
                "spatial_episode_state requires episode_state_slots > 0",
            ));
        }
        if readout.gated_episode_memory
            && (readout.episode_state_slots == 0 || !readout.spatial_episode_state)
        {
            return Err(invalid(
                "gated_episode_memory requires episode_state_slots > 0 and spatial_episode_state=true",
            ));
        }
        let config = Configuration {
            seed,
            loops,
            prior_counts: prior.counts,
            encoding,
            symmetric_prior: prior.symmetric,
            action_role_width: (readout.action_role_width != 0)
                .then_some(readout.action_role_width),
            symbolic_attention_modulation: readout.symbolic_attention_modulation,
            relational_attention_bias: readout.relational_attention_bias,
            tie_relational_attention_weights: readout.tie_relational_attention_weights,
            insertion_depth: (insertion_depth != DEPTHS).then_some(insertion_depth),
            spatial_rope_2d: readout.spatial_rope_2d,
            episode_state_slots: readout.episode_state_slots,
            spatial_episode_state: readout.spatial_episode_state,
            gated_episode_memory: readout.gated_episode_memory,
            signed_value_head: readout.signed_value_head,
            spatial_insertions: Vec::new(),
            spatial_editor: None,
            language_version: LanguageVersion::default(),
            extra_parameters: Vec::new(),
            active_trainable: None,
            relational_definitions: Vec::new(),
            relational_acquisition_rules: Vec::new(),
        };
        let functions = Arc::new(graph::definitions_with_options(
            loops,
            config.encoding,
            config.action_role_width,
            &[],
            &[],
            config.graph_options(),
        )?);
        let program = functions.numerical(WORLD)?;
        let weight_bytes = program
            .parameters
            .iter()
            .try_fold(0u64, |sum, p| Ok::<_, XlogError>(sum + p.bytes()? as u64))?;
        let executor = native_executor(device, memory_budget_bytes, weight_bytes * 3)?;
        let mut random = NumericalSeed(seed);
        let mut parameters = Vec::with_capacity(program.parameters.len());
        let mut optimizers = BTreeMap::new();
        for (id, p) in program.parameters.iter().enumerate() {
            let tensor = initialize_grid_parameter(&executor, p, &readout, &mut random)?;
            optimizers.insert(id, executor.optimizer(id, &tensor)?);
            parameters.push(tensor);
        }
        let checkpoint_identity =
            Sha256::digest(serde_json::to_vec(&config).map_err(invalid)?).into();
        let trainable = (0..parameters.len()).collect();
        let model = NativeCausalModel {
            executor,
            parameters,
            functions,
            version: Arc::new(()),
            entrypoint: WORLD.into(),
            checkpoint_identity,
            device,
            optimizers,
            adaptation: NativeAdaptation {
                trainable,
                ..Default::default()
            },
            qwen4: None,
        };
        Self::from_model_with_budget(model, config, memory_budget_bytes)
    }

    fn from_model_with_budget(
        model: NativeCausalModel,
        config: Configuration,
        memory_budget_bytes: u64,
    ) -> Result<Self> {
        if model.entrypoint != WORLD || !matches!(config.loops, 1 | DEPTHS) {
            return Err(invalid("snapshot is not a supported spatial grid model"));
        }
        if !config.relational_definitions.is_empty() {
            let _ = relational::compile_relational_program(
                &config.relational_definitions,
                config.action_role_width,
            )?;
        }
        for constraint in &config.language_version.constraints {
            if let LanguageConstraint::DatalogConstraint {
                constraint_id,
                source,
            } = constraint
            {
                let _ = meta_datalog::compile_datalog_constraint(constraint_id, source)?;
            }
        }
        if !config.relational_acquisition_rules.is_empty() {
            meta_datalog::validate_acquisition_rule_registry(&config.relational_acquisition_rules)?;
        }
        let feature_abi = TensorSignature::Spatial {
            input_widths: vec![config.encoding.width(), config.encoding.width()],
            output_width: edits::SPATIAL_EDIT_WIDTH,
        };
        for insertion in &config.spatial_insertions {
            let body = model.functions.numerical(&insertion.function)?;
            if body.signature != feature_abi {
                return Err(invalid(
                    "stored spatial insertion disagrees with its calling convention",
                ));
            }
        }
        if let Some(editor) = &config.spatial_editor {
            let rule_abi = TensorSignature::Pure {
                input_widths: vec![config.encoding.width(), edits::SPATIAL_DESCRIPTOR],
                output_width: 1,
            };
            if model
                .functions
                .numerical(edits::SPATIAL_EDITOR_BASE)?
                .signature
                != rule_abi
            {
                return Err(invalid("stored spatial editor has unexpected signature"));
            }
            for rule in editor.rules.keys() {
                if model.functions.numerical(rule)?.signature != rule_abi {
                    return Err(invalid("stored spatial rule has unexpected signature"));
                }
            }
        }
        let compile = |name| {
            model
                .functions
                .compile_numerical(name, GRID_TOKENS, 0, None)
        };
        let encoder = compile(ENCODE)?;
        let decoder = compile(REFINE)?;
        let training = compile(WORLD)?;
        let width = config.encoding.width();
        let positions = upload(&model.executor, &position_rows(width), width)?;
        let empty_action_roles = config
            .action_role_width
            .map(|width| encoding::upload_action_roles(&model.executor, width, None))
            .transpose()?;
        let prior = config.prior();
        Ok(Self {
            model,
            config,
            memory_budget_bytes,
            prior,
            positions,
            empty_action_roles,
            encoder: Arc::new(encoder),
            decoder: Arc::new(decoder),
            training: Arc::new(training),
            last_gradient_norms: BTreeMap::new(),
            relational_runtime: Mutex::new(None),
        })
    }

    /// Fork this resident version on the same device, including its AdamW moments and step.
    pub fn fork(&self) -> Self {
        Self {
            model: self.model.fork_candidate(),
            config: self.config.clone(),
            memory_budget_bytes: self.memory_budget_bytes,
            prior: self.prior,
            positions: self.positions.clone(),
            empty_action_roles: self.empty_action_roles.clone(),
            encoder: Arc::clone(&self.encoder),
            decoder: Arc::clone(&self.decoder),
            training: Arc::clone(&self.training),
            last_gradient_norms: self.last_gradient_norms.clone(),
            relational_runtime: Mutex::new(None),
        }
    }

    /// Deterministic 64-bit hash of a predicate name compatible with `uses_pred_hash(EditId, Hash)`.
    pub fn ast_predicate_hash(name: &str) -> u64 {
        meta_datalog::ast_predicate_hash(name)
    }

    /// Registered GPU Datalog/DRed relational definitions persisted in this model version.
    pub fn relational_definitions(&self) -> &[RelationalDefinition] {
        &self.config.relational_definitions
    }

    /// Check whether a candidate `Role` relational definition is syntactically valid, compiles
    /// with existing definitions, and satisfies all active meta-Datalog language constraints.
    pub fn check_relational_edit_admissible(
        &self,
        rule_id: &str,
        source: &str,
        role_slot: usize,
        parent_rule_ids: Vec<String>,
    ) -> Result<()> {
        self.check_relational_edit_admissible_typed(
            rule_id,
            source,
            Some(role_slot),
            parent_rule_ids,
            RelationalDefinitionKind::Role,
            DEFAULT_CONFIDENCE_BP,
        )
    }

    /// Check whether a candidate typed relational definition (`Role`, `Predicate`, `Effect`,
    /// `Hazard`, or `Subgoal`) is syntactically valid, compiles with existing definitions, and
    /// satisfies all active meta-Datalog language constraints.
    pub fn check_relational_edit_admissible_typed(
        &self,
        rule_id: &str,
        source: &str,
        role_slot: Option<usize>,
        parent_rule_ids: Vec<String>,
        kind: RelationalDefinitionKind,
        confidence_bp: u32,
    ) -> Result<()> {
        if self.model.functions.numerical(rule_id).is_ok() {
            return Err(invalid(format!(
                "relational definition rule_id {rule_id:?} conflicts with an existing numerical definition"
            )));
        }
        let validated = relational::validate_new_definition(
            &self.config.relational_definitions,
            rule_id,
            source,
            role_slot,
            parent_rule_ids.clone(),
            kind,
            confidence_bp,
            self.config.action_role_width,
        )?;
        let ast_role_slot = if kind == RelationalDefinitionKind::Role {
            Some(validated.role_slot)
        } else {
            role_slot
        };
        let ast_facts = meta_datalog::extract_datalog_edit_ast_facts(
            source,
            meta_datalog::EDIT_KIND_RELATIONAL_DEFINITION,
            Some(kind.code()),
            ast_role_slot,
            &parent_rule_ids,
        )?;
        meta_datalog::evaluate_datalog_constraints_on_gpu(
            self.model.device,
            self.memory_budget_bytes,
            &self.config.language_version.constraints,
            &ast_facts,
        )
    }

    /// Fork and register a validated `Role` Datalog definition bound to `role_slot`, enforcing
    /// active meta-Datalog constraints and updating `program_id()`.
    pub fn add_relational_definition(
        &self,
        rule_id: &str,
        source: &str,
        role_slot: usize,
        parent_rule_ids: Vec<String>,
    ) -> Result<Self> {
        self.add_relational_definition_typed(
            rule_id,
            source,
            Some(role_slot),
            parent_rule_ids,
            RelationalDefinitionKind::Role,
            DEFAULT_CONFIDENCE_BP,
        )
    }

    /// Fork and register a validated typed relational definition (`Role`, `Predicate`, `Effect`,
    /// `Hazard`, or `Subgoal`) with initial `confidence_bp`, updating `program_id()`.
    pub fn add_relational_definition_typed(
        &self,
        rule_id: &str,
        source: &str,
        role_slot: Option<usize>,
        parent_rule_ids: Vec<String>,
        kind: RelationalDefinitionKind,
        confidence_bp: u32,
    ) -> Result<Self> {
        self.check_relational_edit_admissible_typed(
            rule_id,
            source,
            role_slot,
            parent_rule_ids.clone(),
            kind,
            confidence_bp,
        )?;
        let definition = relational::validate_new_definition(
            &self.config.relational_definitions,
            rule_id,
            source,
            role_slot,
            parent_rule_ids,
            kind,
            confidence_bp,
            self.config.action_role_width,
        )?;
        let mut child = self.fork();
        child.config.relational_definitions.push(definition);
        child.model.checkpoint_identity =
            Sha256::digest(serde_json::to_vec(&child.config).map_err(invalid)?).into();
        Ok(child)
    }

    /// Registered versioned Datalog acquisition rules persisted in this model version.
    pub fn relational_acquisition_rules(&self) -> &[RelationalAcquisitionRule] {
        &self.config.relational_acquisition_rules
    }

    /// Fork and register a validated versioned Datalog acquisition rule (`A0 -> A' -> A''`),
    /// enforcing active meta-Datalog constraints and updating `program_id()`.
    pub fn add_relational_acquisition_rule(
        &self,
        rule_id: &str,
        source: &str,
        parent_rule_ids: Vec<String>,
        abstain_margin: f64,
    ) -> Result<Self> {
        let rule = meta_datalog::validate_new_acquisition_rule(
            &self.config.relational_acquisition_rules,
            rule_id,
            source,
            parent_rule_ids.clone(),
            abstain_margin,
        )?;
        let ast_facts = meta_datalog::extract_datalog_edit_ast_facts(
            source,
            meta_datalog::EDIT_KIND_RELATIONAL_ACQUISITION_RULE,
            None,
            None,
            &parent_rule_ids,
        )?;
        meta_datalog::evaluate_datalog_constraints_on_gpu(
            self.model.device,
            self.memory_budget_bytes,
            &self.config.language_version.constraints,
            &ast_facts,
        )?;
        let mut child = self.fork();
        child.config.relational_acquisition_rules.push(rule);
        child.model.checkpoint_identity =
            Sha256::digest(serde_json::to_vec(&child.config).map_err(invalid)?).into();
        Ok(child)
    }

    /// Evaluate an immutable relational acquisition rule (`"A0"` or registered `rule_id`) on GPU
    /// over `candidate_facts` and optional `history_facts`, `editor_scores`, and `disabled_definition`.
    pub fn evaluate_relational_acquisition_rule(
        &self,
        rule_id: &str,
        candidate_facts: &SceneFacts,
        history_facts: Option<&SceneFacts>,
        editor_scores: Option<&BTreeMap<u64, f64>>,
        disabled_definition: Option<&str>,
    ) -> Result<RelationalAcquisitionEvaluation> {
        if let Some(disabled) = disabled_definition {
            let known = disabled == BUILTIN_INITIAL_ACQUISITION_RULE
                || self
                    .config
                    .relational_acquisition_rules
                    .iter()
                    .any(|r| r.rule_id == disabled)
                || self.is_relational_definition(disabled)
                || self.model.functions.numerical(disabled).is_ok();
            if !known {
                return Err(invalid(format!("unknown definition {disabled:?}")));
            }
        }
        meta_datalog::evaluate_acquisition_rule_on_gpu(
            self.model.device,
            self.memory_budget_bytes,
            &self.config.relational_acquisition_rules,
            rule_id,
            candidate_facts,
            history_facts,
            editor_scores,
            disabled_definition,
        )
    }

    /// Toggle a relational definition's active flag in place, applying GPU DRed delta retraction
    /// or insertion immediately on the live relational session without recompiling the model.
    pub fn set_relational_definition_active(
        &mut self,
        rule_id: &str,
        active: bool,
    ) -> Result<RelationalActivationReport> {
        let Some(def) = self
            .config
            .relational_definitions
            .iter_mut()
            .find(|d| d.rule_id == rule_id)
        else {
            return Err(invalid(format!(
                "unknown relational definition {rule_id:?}"
            )));
        };
        def.active = active;
        self.model.checkpoint_identity =
            Sha256::digest(serde_json::to_vec(&self.config).map_err(invalid)?).into();

        let mut guard = self
            .relational_runtime
            .lock()
            .map_err(|_| invalid("relational runtime lock poisoned"))?;
        if let Some(rt) = guard.as_mut() {
            rt.compiled.definitions = self.config.relational_definitions.clone();
            let next_enabled = rt.compiled.effective_enabled_indices(None)?;
            let effective_active_rules = rt.compiled.effective_active_rule_ids();
            let delta_report = rt.set_enabled_ids(next_enabled)?;
            let (dred_applied, affected_sccs, incremental_sccs, recomputed_sccs) =
                match delta_report {
                    Some(rep) => (
                        true,
                        rep.affected_sccs,
                        rep.incremental_sccs,
                        rep.recomputed_sccs,
                    ),
                    None => (false, 0, 0, 0),
                };
            Ok(RelationalActivationReport {
                rule_id: rule_id.to_owned(),
                active,
                effective_active_rules,
                dred_applied,
                affected_sccs,
                incremental_sccs,
                recomputed_sccs,
            })
        } else {
            let compiled = relational::compile_relational_program(
                &self.config.relational_definitions,
                self.config.action_role_width,
            )?;
            Ok(RelationalActivationReport {
                rule_id: rule_id.to_owned(),
                active,
                effective_active_rules: compiled.effective_active_rule_ids(),
                dred_applied: false,
                affected_sccs: 0,
                incremental_sccs: 0,
                recomputed_sccs: 0,
            })
        }
    }

    /// Update a relational definition's Bayesian reliability weight (`confidence_bp` in
    /// `0..=10000`) in place without recompiling the model or resetting the live GPU DRed session.
    pub fn set_relational_definition_weight(
        &mut self,
        rule_id: &str,
        confidence_bp: u32,
    ) -> Result<RelationalWeightReport> {
        relational::validate_confidence_bp(confidence_bp)?;
        let Some((idx, def)) = self
            .config
            .relational_definitions
            .iter_mut()
            .enumerate()
            .find(|(_, d)| d.rule_id == rule_id)
        else {
            return Err(invalid(format!(
                "unknown relational definition {rule_id:?}"
            )));
        };
        def.confidence_bp = confidence_bp;
        self.model.checkpoint_identity =
            Sha256::digest(serde_json::to_vec(&self.config).map_err(invalid)?).into();

        let mut guard = self
            .relational_runtime
            .lock()
            .map_err(|_| invalid("relational runtime lock poisoned"))?;
        if let Some(rt) = guard.as_mut() {
            if let Some(live_def) = rt.compiled.definitions.get_mut(idx) {
                live_def.confidence_bp = confidence_bp;
            }
        }
        Ok(RelationalWeightReport {
            rule_id: rule_id.to_owned(),
            confidence_bp,
            effective_probability: confidence_bp_to_probability(confidence_bp) as f32,
        })
    }

    fn ensure_relational_runtime<'a>(
        &self,
        guard: &'a mut Option<relational::RelationalRuntime>,
    ) -> Result<&'a mut relational::RelationalRuntime> {
        if guard.is_none() {
            let compiled = relational::compile_relational_program(
                &self.config.relational_definitions,
                self.config.action_role_width,
            )?;
            let runtime = relational::RelationalRuntime::new(
                self.model.device,
                self.memory_budget_bytes,
                compiled,
            )?;
            *guard = Some(runtime);
        }
        Ok(guard.as_mut().expect("initialized above"))
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_relational_scene(
        &self,
        scene_facts: &SceneFacts,
        action: Option<GridAction>,
        current_frame: Option<&GridWorldFrame>,
        base_action_role_features: Option<&[u8]>,
        disabled_rule_id: Option<&str>,
        collect_provenance: bool,
        need_role_bytes: bool,
    ) -> Result<relational::RelationalEvaluationPair> {
        let mut guard = self
            .relational_runtime
            .lock()
            .map_err(|_| invalid("relational runtime lock poisoned"))?;
        let runtime = self.ensure_relational_runtime(&mut guard)?;
        runtime.evaluate_scene(
            scene_facts,
            action,
            current_frame,
            self.config.action_role_width,
            base_action_role_features,
            disabled_rule_id,
            collect_provenance,
            need_role_bytes,
        )
    }

    fn evaluate_relational_menu_shared(
        &self,
        scene_facts: &SceneFacts,
        actions: &[GridAction],
        current_frame: Option<&GridWorldFrame>,
        disabled_rule_id: Option<&str>,
        collect_provenance: bool,
        need_role_bytes: bool,
    ) -> Result<Vec<relational::RelationalEvaluationPair>> {
        let mut guard = self
            .relational_runtime
            .lock()
            .map_err(|_| invalid("relational runtime lock poisoned"))?;
        let runtime = self.ensure_relational_runtime(&mut guard)?;
        runtime.evaluate_menu_shared_scene(
            scene_facts,
            actions,
            current_frame,
            self.config.action_role_width,
            None,
            disabled_rule_id,
            collect_provenance,
            need_role_bytes,
        )
    }

    fn is_relational_definition(&self, name: &str) -> bool {
        self.config
            .relational_definitions
            .iter()
            .any(|d| d.rule_id == name)
    }

    /// Keep the resident weights and definitions, with a new AdamW history and update count.
    pub fn fork_with_fresh_optimizer(&self) -> Result<Self> {
        let mut child = self.fork();
        for (&id, state) in &mut child.model.optimizers {
            *state = child
                .model
                .executor
                .optimizer(id, &child.model.parameters[id])?;
        }
        child.model.adaptation.completed_updates = 0;
        child.last_gradient_norms.clear();
        Ok(child)
    }

    /// Save graph, weights, exact optimizer moments, training step and calibrated prior.
    pub fn save(&self, path: &Path) -> Result<[u8; 32]> {
        self.model
            .save_snapshot(path, serde_json::to_vec(&self.config).map_err(invalid)?)
    }

    /// Verify the supplied SHA-256 and restore a self-contained spatial model.
    pub fn restore(
        path: &Path,
        snapshot_identity: [u8; 32],
        device: usize,
        memory_budget_bytes: u64,
    ) -> Result<Self> {
        let (model, bytes) =
            NativeCausalModel::from_snapshot(path, snapshot_identity, device, memory_budget_bytes)?;
        let config: Configuration = serde_json::from_slice(&bytes).map_err(invalid)?;
        let expected = graph::definitions_with_options(
            config.loops,
            config.encoding,
            config.action_role_width,
            &config.spatial_insertions,
            &config.extra_parameters,
            config.graph_options(),
        )?;
        for name in [WORLD, ENCODE, REFINE] {
            if model.functions.numerical(name)? != expected.numerical(name)? {
                return Err(invalid(
                    "stored grid topology disagrees with its configuration",
                ));
            }
        }
        Self::from_model_with_budget(model, config, memory_budget_bytes)
    }

    /// Gradient of the last successful minibatch for each named physical tensor.
    pub fn last_gradient_norms(&self) -> &BTreeMap<String, f32> {
        &self.last_gradient_norms
    }

    /// L2 norm of every resident physical parameter tensor, keyed by parameter name.
    pub fn parameter_norms(&self) -> Result<BTreeMap<String, f32>> {
        let refs: Vec<&NativeTensor> = self.model.parameters.iter().collect();
        let norms = self.model.executor.tensor_l2_norms(&refs)?;
        Ok(self
            .training
            .parameters
            .iter()
            .zip(norms)
            .map(|(parameter, norm)| (parameter.name.clone(), norm))
            .collect())
    }

    fn upload_episode_state_row(&self, state: Option<&[u8]>) -> Result<Option<NativeTensor>> {
        let ep_width = self.config.episode_state_width();
        if ep_width == 0 {
            if state.is_some() {
                return Err(invalid(
                    "episode_state requires a model created with episode_state_slots > 0",
                ));
            }
            return Ok(None);
        }
        let Some(bytes) = state else {
            return Ok(None);
        };
        let expected_bytes = ep_width * size_of::<f32>();
        if bytes.len() != expected_bytes
            || bytes
                .chunks_exact(4)
                .any(|word| !encoding::read_f32(word).is_finite())
        {
            return Err(invalid(format!(
                "episode_state requires {ep_width} finite little-endian float32 values ({expected_bytes} bytes)"
            )));
        }
        let mut row = self.model.executor.allocate_tensor(TensorValueShape {
            rows: 1,
            columns: ep_width,
            float32: true,
        })?;
        self.model.executor.write_tensor(&mut row, 0, bytes)?;
        Ok(Some(row))
    }

    fn episode_state_input(&self, state: Option<&[u8]>) -> Result<Option<NativeTensor>> {
        let ep_width = self.config.episode_state_width();
        let row = self.upload_episode_state_row(state)?;
        if ep_width == 0 {
            return Ok(None);
        }
        Ok(Some(self.model.executor.state_prefix(
            GRID_TOKENS,
            ep_width,
            row.as_ref(),
        )?))
    }

    fn read_episode_state(&self, tail: &NativeTensor) -> Result<Vec<u8>> {
        let ep_width = self.config.episode_state_width();
        let mut bytes = vec![0u8; ep_width * size_of::<f32>()];
        self.model.executor.read_tensor(tail, 0, &mut bytes)?;
        if bytes
            .chunks_exact(4)
            .any(|word| !encoding::read_f32(word).is_finite())
        {
            return Err(invalid("nonfinite episode_state produced by transition"));
        }
        Ok(bytes)
    }

    fn read_scalar_head(&self, value_col: &NativeTensor, label: &str) -> Result<f32> {
        let mut bytes = [0u8; size_of::<f32>()];
        self.model.executor.read_tensor(value_col, 0, &mut bytes)?;
        let value = encoding::read_f32(&bytes);
        if !value.is_finite() {
            return Err(invalid(format!("nonfinite {label} produced by transition")));
        }
        Ok(value)
    }

    fn history_inputs(
        &self,
        frames: [&GridWorldFrame; 3],
        roles: Option<&[Vec<f32>]>,
    ) -> Result<Vec<NativeTensor>> {
        let mut inputs = Vec::with_capacity(4);
        let encoding = self.config.encoding;
        for time in 0..frames.len() {
            let rows = encoding.frame_rows(frames, time)?;
            inputs.push(upload(&self.model.executor, &rows, encoding.frame_width())?);
        }
        let positions = if let Some(roles) = roles {
            let width = encoding.width();
            let role_width = roles.first().map_or(0, Vec::len);
            if roles.len() != GRID_TOKENS - 1
                || !(1..=width).contains(&role_width)
                || roles
                    .iter()
                    .any(|row| row.len() != role_width || row.iter().any(|x| !x.is_finite()))
            {
                return Err(invalid(format!(
                    "role features require 1024 equal-width finite rows of at most {width} values"
                )));
            }
            let mut positions = position_rows(width);
            for (row, role) in positions[width..].chunks_exact_mut(width).zip(roles) {
                for (value, feature) in row.iter_mut().zip(role) {
                    *value += feature;
                }
            }
            upload(&self.model.executor, &positions, width)?
        } else {
            self.positions.clone()
        };
        inputs.push(positions);
        Ok(inputs)
    }

    fn prior_input(
        &self,
        frame: &GridWorldFrame,
        log_probs: Option<&[u8]>,
    ) -> Result<NativeTensor> {
        const ROW_BYTES: usize = GRID_COLORS * size_of::<f32>();
        if log_probs.is_some_and(|data| data.len() != GRID_CELLS * ROW_BYTES) {
            return Err(invalid(
                "prior_log_probs requires 4096 rows of 16 little-endian float32 log probabilities",
            ));
        }
        let mut rows = vec![0.0; GRID_TOKENS * GRID_READOUT];
        for (cell, &colour) in frame.iter().enumerate() {
            if let Some(prior) = self.prior.get(colour as usize) {
                let (patch, sub) = patch_coordinate(cell);
                let start = patch * GRID_READOUT + sub * (GRID_COLORS + 1);
                let row = &mut rows[start..start + prior.len()];
                if let Some(logs) = log_probs {
                    let offset = cell * ROW_BYTES;
                    let logs = &logs[offset..offset + ROW_BYTES];
                    row.copy_from_slice(&encoding::factorized_prior(logs, colour as usize)?);
                } else {
                    row.copy_from_slice(prior);
                }
            }
        }
        upload(&self.model.executor, &rows, GRID_READOUT)
    }

    fn prior_input_from_synthesis(
        &self,
        synthesis: &symbolic_prior::RelationalPriorSynthesis,
    ) -> Result<NativeTensor> {
        upload(
            &self.model.executor,
            &synthesis.prior_readout_rows,
            GRID_READOUT,
        )
    }

    /// Number of attention heads per refinement pass (`width / 64`).
    pub fn attention_heads(&self) -> usize {
        self.config.encoding.width() / 64
    }

    /// Number of refinement attention passes (`DEPTHS = 4`).
    pub fn refinement_depths(&self) -> usize {
        DEPTHS
    }

    /// Whether relational attention bias weights are tied across refinement passes.
    pub fn tie_relational_attention_weights(&self) -> bool {
        self.config.tie_relational_attention_weights
    }

    fn upload_sparse_bias_from_routes(
        &self,
        route_edges: &[RelationalRouteEdge],
        rule_weights: &[f32],
        attention_rule_weights: Option<&[f32]>,
    ) -> Result<Option<SparseAttentionBias>> {
        if !self.config.relational_attention_bias
            || route_edges.is_empty()
            || rule_weights.is_empty()
        {
            return Ok(None);
        }
        let pass_count = if self.config.tie_relational_attention_weights {
            1
        } else {
            DEPTHS
        };
        let heads = self.attention_heads();
        let host = symbolic_prior::build_patch_csr_from_route_edges(
            route_edges,
            rule_weights,
            attention_rule_weights,
            pass_count,
            heads,
        )?;
        self.model.executor.upload_sparse_attention_bias(&host)
    }

    /// CUDA device ordinal owning this resident grid world model.
    pub fn device(&self) -> usize {
        self.model.device
    }

    /// Export a 1D FP32 host slice as a CUDA DLPack tensor (`[1, len]`) on the model's device.
    pub fn export_f32_row_dlpack(&self, values: &[f32]) -> Result<DlpackManagedTensor> {
        let tensor = self.model.executor.upload_f32_row(values)?;
        tensor.export()
    }

    /// Export a 2D row-major FP32 host slice as a CUDA DLPack tensor (`[rows, columns]`).
    pub fn export_f32_matrix_dlpack(
        &self,
        rows: usize,
        columns: usize,
        values: &[f32],
    ) -> Result<DlpackManagedTensor> {
        if rows.checked_mul(columns) != Some(values.len()) {
            return Err(invalid("DLPack matrix shape mismatch"));
        }
        let mut tensor = self.model.executor.allocate_tensor(TensorValueShape {
            rows,
            columns,
            float32: true,
        })?;
        let mut bytes = Vec::with_capacity(values.len() * size_of::<f32>());
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.model.executor.write_tensor(&mut tensor, 0, &bytes)?;
        tensor.export()
    }

    fn action_role_input(&self, inputs: &GridWorldActionInputs) -> Result<Option<NativeTensor>> {
        let Some(data) = inputs.action_role_features.as_deref() else {
            return Ok(self.empty_action_roles.clone());
        };
        let width = self.config.action_role_width.ok_or_else(|| {
            invalid("action_role_features require a model created with action_role_width")
        })?;
        if data.len() != (GRID_TOKENS - 1) * width * size_of::<f32>()
            || data
                .chunks_exact(4)
                .any(|word| !encoding::read_f32(word).is_finite())
        {
            return Err(invalid(format!(
                "action_role_features require 1024 rows of {width} finite float32 values"
            )));
        }
        if inputs.disable_role_features {
            return Ok(self.empty_action_roles.clone());
        }
        Ok(Some(encoding::upload_action_roles(
            &self.model.executor,
            width,
            Some(data),
        )?))
    }

    /// Encode the history once, then refine each legal action.
    pub fn predict_batch(
        &self,
        frames: [&GridWorldFrame; 3],
        available: &[usize],
        actions: &[GridAction],
        roles: Option<&[Vec<f32>]>,
    ) -> Result<Vec<GridWorldPrediction>> {
        self.predict_conditioned_batch(frames, available, actions, roles, None)
    }

    /// Refine menu actions using their individual priors and inferred roles on one shared encoding.
    pub fn predict_conditioned_batch(
        &self,
        frames: [&GridWorldFrame; 3],
        available: &[usize],
        actions: &[GridAction],
        roles: Option<&[Vec<f32>]>,
        action_inputs: Option<&[GridWorldActionInputs]>,
    ) -> Result<Vec<GridWorldPrediction>> {
        self.predict_conditioned_batch_with_intervention(
            frames,
            available,
            actions,
            roles,
            action_inputs,
            None,
        )
    }

    /// Refine menu actions with an optional causal ablation replacing every call to one
    /// acquired spatial definition with typed zeros.
    pub fn predict_conditioned_batch_with_intervention(
        &self,
        frames: [&GridWorldFrame; 3],
        available: &[usize],
        actions: &[GridAction],
        roles: Option<&[Vec<f32>]>,
        action_inputs: Option<&[GridWorldActionInputs]>,
        disabled_definition: Option<&str>,
    ) -> Result<Vec<GridWorldPrediction>> {
        self.predict_conditioned_batch_with_state(
            frames,
            available,
            actions,
            roles,
            action_inputs,
            None,
            disabled_definition,
        )
    }

    /// Refine menu actions with optional carried episode state and optional causal ablation.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_conditioned_batch_with_state(
        &self,
        frames: [&GridWorldFrame; 3],
        available: &[usize],
        actions: &[GridAction],
        roles: Option<&[Vec<f32>]>,
        action_inputs: Option<&[GridWorldActionInputs]>,
        episode_state: Option<&[u8]>,
        disabled_definition: Option<&str>,
    ) -> Result<Vec<GridWorldPrediction>> {
        self.predict_conditioned_batch_with_relational(
            frames,
            available,
            actions,
            roles,
            action_inputs,
            None,
            episode_state,
            disabled_definition,
            DisabledScope::All,
        )
    }

    /// Refine menu actions with optional GPU Datalog/DRed scene facts, carried episode state,
    /// unified `disabled_definition` (spatial or relational), and [`DisabledScope`].
    #[allow(clippy::too_many_arguments)]
    pub fn predict_conditioned_batch_with_relational(
        &self,
        frames: [&GridWorldFrame; 3],
        available: &[usize],
        actions: &[GridAction],
        roles: Option<&[Vec<f32>]>,
        action_inputs: Option<&[GridWorldActionInputs]>,
        shared_scene_facts: Option<&SceneFacts>,
        episode_state: Option<&[u8]>,
        disabled_definition: Option<&str>,
        disabled_scope: DisabledScope,
    ) -> Result<Vec<GridWorldPrediction>> {
        if action_inputs.is_some_and(|rows| rows.len() != actions.len()) {
            return Err(invalid(
                "action inputs must be aligned with the proposed menu",
            ));
        }
        let ep_width = self.config.episode_state_width();
        if disabled_scope != DisabledScope::All && disabled_definition.is_none() {
            return Err(invalid(
                "disabled_scope requires disabled_definition to be set",
            ));
        }
        if disabled_scope == DisabledScope::Memory && ep_width == 0 {
            return Err(invalid(
                "disabled_scope='memory' requires a model created with episode_state_slots > 0",
            ));
        }
        let ep_tensor = self.episode_state_input(episode_state)?;
        if actions.is_empty() {
            return Ok(Vec::new());
        }

        let relational_disabled =
            disabled_definition.filter(|name| self.is_relational_definition(name));
        let (ablated_decoder, spatial_disabled_calls): (Arc<TensorProgram>, usize) =
            if let Some(disabled) = disabled_definition {
                if relational_disabled.is_some() {
                    (Arc::clone(&self.decoder), 0)
                } else {
                    let (compiled, calls) =
                        self.model.functions.compile_numerical_with_intervention(
                            REFINE,
                            GRID_TOKENS,
                            0,
                            None,
                            Some(disabled),
                        )?;
                    (Arc::new(compiled), calls)
                }
            } else {
                (Arc::clone(&self.decoder), 0)
            };

        let current = frames[2];
        let raw_actions = actions;
        let actions = raw_actions
            .iter()
            .map(|&action| ActionFeatures::new(self.config.encoding, current, available, action))
            .collect::<Result<Vec<_>>>()?;
        let mut history = self.history_inputs(frames, roles)?;
        let current_frame_tensor = history[2].clone();
        if let Some(ep) = &ep_tensor {
            history.push(ep.clone());
        }
        let defaults = GridWorldActionInputs::default();
        let mut default_prior = None;
        let (enc_weights, dec_weights) = self
            .model
            .parameters
            .split_at(self.encoder.parameters.len());
        let (encoded, _) = self.model.executor.execute_inputs(
            &self.encoder,
            enc_weights,
            TensorInputs::Observations(&history),
            0,
            None,
            None,
        )?;

        // When one shared scene_facts applies across the menu and no per-action base role
        // override differs, evaluate via shared static EDB + 1-row selected_action DRed deltas.
        let can_share_relational = shared_scene_facts.is_some()
            && !self.config.relational_definitions.is_empty()
            && action_inputs.is_none_or(|rows| {
                rows.iter().all(|r| {
                    r.scene_facts.is_none()
                        && r.action_role_features.is_none()
                        && !r.disable_role_features
                })
            });
        let shared_evals = if can_share_relational {
            Some(self.evaluate_relational_menu_shared(
                shared_scene_facts.expect("checked is_some"),
                raw_actions,
                Some(current),
                relational_disabled,
                true,
                true,
            )?)
        } else {
            None
        };

        let run_decoder = |prog: &TensorProgram,
                           action_tensor: &NativeTensor,
                           prior: &NativeTensor,
                           component: &Option<NativeTensor>,
                           role_tensor: &Option<NativeTensor>,
                           sparse_bias: Option<&SparseAttentionBias>|
         -> Result<NativeTensor> {
            let mut obs = vec![encoded.clone(), action_tensor.clone(), prior.clone()];
            if self.config.encoding.has_local_readout() {
                obs.push(current_frame_tensor.clone());
            }
            obs.extend(component.clone());
            obs.extend(role_tensor.clone());
            if let Some(ep) = &ep_tensor {
                obs.push(ep.clone());
            }
            let (output, _) = self.model.executor.execute_inputs_with_sparse_bias(
                prog,
                dec_weights,
                TensorInputs::Observations(&obs),
                0,
                None,
                None,
                sparse_bias,
            )?;
            Ok(output)
        };

        let value_cols = if self.config.signed_value_head { 2 } else { 0 };
        let split_decoder_output =
            |prog: &TensorProgram,
             output: NativeTensor|
             -> Result<(NativeTensor, Option<(f32, f32)>, Option<Vec<u8>>)> {
                let total_tail = value_cols + ep_width;
                if total_tail > 0 {
                    let output_cols = prog.signature.output(GRID_TOKENS, GRID_COLORS)?.columns;
                    let logits_cols = output_cols.checked_sub(total_tail).ok_or_else(|| {
                        invalid("decoder output narrower than value/episode tail")
                    })?;
                    let logits = self.model.executor.slice_columns(&output, 0, logits_cols)?;
                    let signed_values = if value_cols > 0 {
                        let v_col = self.model.executor.slice_columns(&output, logits_cols, 1)?;
                        let q_col =
                            self.model
                                .executor
                                .slice_columns(&output, logits_cols + 1, 1)?;
                        Some((
                            self.read_scalar_head(&v_col, "expected_value")?,
                            self.read_scalar_head(&q_col, "action_q")?,
                        ))
                    } else {
                        None
                    };
                    let episode_state = if ep_width > 0 {
                        let tail = self.model.executor.slice_columns(
                            &output,
                            logits_cols + value_cols,
                            ep_width,
                        )?;
                        Some(self.read_episode_state(&tail)?)
                    } else {
                        None
                    };
                    Ok((logits, signed_values, episode_state))
                } else {
                    Ok((output, None, None))
                }
            };

        actions
            .iter()
            .enumerate()
            .map(|(index, action)| {
                let inputs = action_inputs.map_or(&defaults, |rows| &rows[index]);
                let per_action_eval = if let Some(shared) = &shared_evals {
                    Some(shared[index].clone())
                } else if !self.config.relational_definitions.is_empty()
                    && !inputs.disable_role_features
                {
                    if let Some(facts) = inputs.scene_facts.as_ref().or(shared_scene_facts) {
                        Some(self.evaluate_relational_scene(
                            facts,
                            Some(raw_actions[index]),
                            Some(current),
                            inputs.action_role_features.as_deref(),
                            relational_disabled,
                            true,
                            true,
                        )?)
                    } else {
                        None
                    }
                } else {
                    None
                };

                let mut get_default_prior = || -> Result<NativeTensor> {
                    if default_prior.is_none() {
                        default_prior = Some(self.prior_input(current, None)?);
                    }
                    Ok(default_prior.as_ref().expect("initialized above").clone())
                };

                let (
                    roles_enabled,
                    roles_ablated,
                    prior_enabled,
                    prior_ablated,
                    bias_enabled,
                    bias_ablated,
                    fired_rule_ids,
                    fired_patch_mask,
                    rule_provenance,
                    derived_effects,
                    derived_hazards,
                    derived_subgoals,
                    symbolic_prior_applied_cells,
                    rel_disabled_calls,
                ) = if let Some(pair) = per_action_eval {
                    let (on_tensor, off_tensor) = if let Some(width) = self.config.action_role_width
                    {
                        let on_t = Some(encoding::upload_action_roles(
                            &self.model.executor,
                            width,
                            Some(&pair.enabled.role_bytes),
                        )?);
                        let off_t = if let Some(ab) = &pair.ablated {
                            Some(encoding::upload_action_roles(
                                &self.model.executor,
                                width,
                                Some(&ab.role_bytes),
                            )?)
                        } else {
                            on_t.clone()
                        };
                        (on_t, off_t)
                    } else {
                        (None, None)
                    };

                    let (routes_on, values_on, weights_on) =
                        symbolic_prior::resolve_step_relational_coo(
                            &self.config.relational_definitions,
                            Some(&pair.enabled.derived_effects),
                            inputs.relational_edges.as_deref(),
                            inputs.relational_values.as_deref(),
                            inputs.rule_weights.as_deref(),
                        )?;
                    let syn_enabled = if !routes_on.is_empty() || !values_on.is_empty() {
                        Some(symbolic_prior::synthesize_relational_prior(
                            &self.prior,
                            current,
                            &routes_on,
                            &values_on,
                            &weights_on,
                        )?)
                    } else {
                        None
                    };
                    let b_on = self.upload_sparse_bias_from_routes(
                        &routes_on,
                        &weights_on,
                        inputs.attention_rule_weights.as_deref(),
                    )?;

                    let (syn_ablated, b_off) = if let Some(ab) = pair.ablated.as_ref() {
                        let (routes_off, values_off, weights_off) =
                            symbolic_prior::resolve_step_relational_coo(
                                &self.config.relational_definitions,
                                Some(&ab.derived_effects),
                                inputs.relational_edges.as_deref(),
                                inputs.relational_values.as_deref(),
                                inputs.rule_weights.as_deref(),
                            )?;
                        let syn_off = if !routes_off.is_empty() || !values_off.is_empty() {
                            Some(symbolic_prior::synthesize_relational_prior(
                                &self.prior,
                                current,
                                &routes_off,
                                &values_off,
                                &weights_off,
                            )?)
                        } else {
                            None
                        };
                        let bias_off = self.upload_sparse_bias_from_routes(
                            &routes_off,
                            &weights_off,
                            inputs.attention_rule_weights.as_deref(),
                        )?;
                        (syn_off, bias_off)
                    } else {
                        (None, b_on.clone())
                    };

                    let (prior_on, prior_off, manual_override) =
                        if let Some(logs) = inputs.prior_log_probs.as_deref() {
                            let manual = self.prior_input(current, Some(logs))?;
                            (manual.clone(), manual, true)
                        } else {
                            let p_on = match syn_enabled.as_ref() {
                                Some(se) if se.applied_cells > 0 => {
                                    self.prior_input_from_synthesis(se)?
                                }
                                _ => get_default_prior()?,
                            };
                            let p_off = match syn_ablated.as_ref() {
                                Some(sa) if sa.applied_cells > 0 => {
                                    self.prior_input_from_synthesis(sa)?
                                }
                                Some(_) => get_default_prior()?,
                                None if pair.ablated.is_some() => get_default_prior()?,
                                None => p_on.clone(),
                            };
                            (p_on, p_off, false)
                        };

                    let use_ablated_view = relational_disabled.is_some()
                        && matches!(disabled_scope, DisabledScope::All | DisabledScope::Readout);
                    let active_view = if use_ablated_view {
                        pair.ablated.as_ref().unwrap_or(&pair.enabled)
                    } else {
                        &pair.enabled
                    };
                    let active_syn = if use_ablated_view {
                        syn_ablated.as_ref()
                    } else {
                        syn_enabled.as_ref()
                    };
                    let mut mask = active_view.fired_patch_mask.clone();
                    if let Some(syn) = active_syn {
                        for (dst, &src) in mask.iter_mut().zip(syn.applied_patch_mask.iter()) {
                            *dst |= src;
                        }
                    }
                    let applied_cells = if manual_override {
                        0
                    } else {
                        active_syn.map_or(0, |s| s.applied_cells)
                    };
                    (
                        on_tensor,
                        off_tensor,
                        prior_on,
                        prior_off,
                        b_on,
                        b_off,
                        active_view.fired_rule_ids.clone(),
                        mask,
                        active_view.rule_provenance.clone(),
                        active_view
                            .derived_effects
                            .iter()
                            .map(|(_, e)| e.clone())
                            .collect(),
                        active_view.derived_hazards.clone(),
                        active_view.derived_subgoals.clone(),
                        applied_cells,
                        pair.disabled_calls,
                    )
                } else {
                    let (routes, values, weights) = symbolic_prior::resolve_step_relational_coo(
                        &self.config.relational_definitions,
                        None,
                        inputs.relational_edges.as_deref(),
                        inputs.relational_values.as_deref(),
                        inputs.rule_weights.as_deref(),
                    )?;
                    let syn = if !routes.is_empty() || !values.is_empty() {
                        Some(symbolic_prior::synthesize_relational_prior(
                            &self.prior,
                            current,
                            &routes,
                            &values,
                            &weights,
                        )?)
                    } else {
                        None
                    };
                    let bias = self.upload_sparse_bias_from_routes(
                        &routes,
                        &weights,
                        inputs.attention_rule_weights.as_deref(),
                    )?;
                    let (prior, applied_cells, mask) =
                        if let Some(logs) = inputs.prior_log_probs.as_deref() {
                            (
                                self.prior_input(current, Some(logs))?,
                                0,
                                syn.as_ref().map_or_else(
                                    || vec![false; GRID_PATCHES],
                                    |s| s.applied_patch_mask.clone(),
                                ),
                            )
                        } else if let Some(s) = syn.as_ref().filter(|s| s.applied_cells > 0) {
                            (
                                self.prior_input_from_synthesis(s)?,
                                s.applied_cells,
                                s.applied_patch_mask.clone(),
                            )
                        } else {
                            (get_default_prior()?, 0, vec![false; GRID_PATCHES])
                        };
                    let roles = self.action_role_input(inputs)?;
                    (
                        roles.clone(),
                        roles,
                        prior.clone(),
                        prior,
                        bias.clone(),
                        bias,
                        Vec::new(),
                        mask,
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        applied_cells,
                        0,
                    )
                };

                let (action_tensor, component) = action.upload(&self.model.executor)?;
                let (logits, signed_values, next_episode_state) = if disabled_definition.is_none() {
                    let out = run_decoder(
                        &self.decoder,
                        &action_tensor,
                        &prior_enabled,
                        &component,
                        &roles_enabled,
                        bias_enabled.as_ref(),
                    )?;
                    split_decoder_output(&self.decoder, out)?
                } else {
                    match disabled_scope {
                        DisabledScope::All => {
                            let out = run_decoder(
                                &ablated_decoder,
                                &action_tensor,
                                &prior_ablated,
                                &component,
                                &roles_ablated,
                                bias_ablated.as_ref(),
                            )?;
                            split_decoder_output(&ablated_decoder, out)?
                        }
                        DisabledScope::Memory => {
                            let out_on = run_decoder(
                                &self.decoder,
                                &action_tensor,
                                &prior_enabled,
                                &component,
                                &roles_enabled,
                                bias_enabled.as_ref(),
                            )?;
                            let (logits_on, values_on, _) =
                                split_decoder_output(&self.decoder, out_on)?;
                            let out_off = run_decoder(
                                &ablated_decoder,
                                &action_tensor,
                                &prior_ablated,
                                &component,
                                &roles_ablated,
                                bias_ablated.as_ref(),
                            )?;
                            let (_, _, ep_off) = split_decoder_output(&ablated_decoder, out_off)?;
                            (logits_on, values_on, ep_off)
                        }
                        DisabledScope::Readout => {
                            let out_off = run_decoder(
                                &ablated_decoder,
                                &action_tensor,
                                &prior_ablated,
                                &component,
                                &roles_ablated,
                                bias_ablated.as_ref(),
                            )?;
                            let (logits_off, values_off, _) =
                                split_decoder_output(&ablated_decoder, out_off)?;
                            let ep_on = if ep_width > 0 {
                                let out_on = run_decoder(
                                    &self.decoder,
                                    &action_tensor,
                                    &prior_enabled,
                                    &component,
                                    &roles_enabled,
                                    bias_enabled.as_ref(),
                                )?;
                                split_decoder_output(&self.decoder, out_on)?.2
                            } else {
                                None
                            };
                            (logits_off, values_off, ep_on)
                        }
                    }
                };
                let (expected_value, action_q) = match signed_values {
                    Some((v, q)) => (Some(v), Some(q)),
                    None => (None, None),
                };
                let values = self.model.executor.grid_distribution(&logits, current)?;
                let mut p_changed = Vec::with_capacity(GRID_CELLS);
                let mut color_log_probs = Vec::with_capacity(GRID_CELLS);
                let mut cells = values.chunks_exact(GRID_COLORS + 1);
                for row in &mut cells {
                    p_changed.push(row[0]);
                    color_log_probs.push(row[1..].try_into().expect("fixed colour readout"));
                }
                let disabled_calls = if relational_disabled.is_some() {
                    rel_disabled_calls
                } else {
                    spatial_disabled_calls
                };
                Ok(GridWorldPrediction {
                    p_changed,
                    color_log_probs,
                    expected_progress: cells.remainder()[0],
                    expected_value,
                    action_q,
                    disabled_calls,
                    episode_state: next_episode_state,
                    fired_rule_ids,
                    fired_patch_mask,
                    rule_provenance,
                    derived_effects,
                    derived_hazards,
                    derived_subgoals,
                    symbolic_prior_applied_cells,
                })
            })
            .collect()
    }

    /// Execute only the compiled GPU Datalog/DRed program and smooth relational prior
    /// synthesizer across a menu of actions from one state, skipping the neural transformer.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_symbolic_batch(
        &self,
        frames: [&GridWorldFrame; 3],
        available: &[usize],
        actions: &[GridAction],
        shared_scene_facts: Option<&SceneFacts>,
        per_action_scene_facts: Option<&[Option<SceneFacts>]>,
        per_action_direct: Option<&[Option<DirectRelationalInputs>]>,
        disabled_definition: Option<&str>,
        return_log_probs: bool,
        collect_provenance: bool,
    ) -> Result<Vec<SymbolicGridPrediction>> {
        if per_action_scene_facts.is_some_and(|rows| rows.len() != actions.len()) {
            return Err(invalid(
                "scene_facts list must be aligned with the proposed action menu",
            ));
        }
        if per_action_direct.is_some_and(|rows| rows.len() != actions.len()) {
            return Err(invalid(
                "direct relational inputs list must be aligned with the proposed action menu",
            ));
        }
        let current = frames[2];
        if current.iter().any(|&c| usize::from(c) > GRID_COLORS) {
            return Err(invalid(
                "public frame requires a colour from 0 to 15 or pad 16",
            ));
        }
        if let Some(disabled) = disabled_definition {
            if !self.is_relational_definition(disabled) {
                return Err(invalid(format!(
                    "unknown relational definition {disabled:?}"
                )));
            }
        }
        for &action in actions {
            let _ = ActionFeatures::new(self.config.encoding, current, available, action)?;
        }
        if actions.is_empty() {
            return Ok(Vec::new());
        }

        let has_defs = !self.config.relational_definitions.is_empty();
        let can_share_scene = has_defs
            && shared_scene_facts.is_some()
            && per_action_scene_facts.is_none_or(|rows| rows.iter().all(Option::is_none));
        let shared_evals = if can_share_scene {
            Some(self.evaluate_relational_menu_shared(
                shared_scene_facts.expect("checked is_some"),
                actions,
                Some(current),
                disabled_definition,
                collect_provenance,
                false,
            )?)
        } else {
            None
        };

        let mut out = Vec::with_capacity(actions.len());
        for (index, &action) in actions.iter().enumerate() {
            let pair = if let Some(shared) = &shared_evals {
                Some(shared[index].clone())
            } else if has_defs {
                let facts = per_action_scene_facts
                    .and_then(|rows| rows[index].as_ref())
                    .or(shared_scene_facts);
                if let Some(facts) = facts {
                    Some(self.evaluate_relational_scene(
                        facts,
                        Some(action),
                        Some(current),
                        None,
                        disabled_definition,
                        collect_provenance,
                        false,
                    )?)
                } else {
                    None
                }
            } else {
                None
            };

            let (
                fired_rule_ids,
                mut fired_patch_mask,
                rule_provenance,
                effect_pairs,
                derived_hazards,
                derived_subgoals,
                disabled_calls,
            ) = if let Some(pair) = pair {
                let view = if disabled_definition.is_some() {
                    pair.ablated.as_ref().unwrap_or(&pair.enabled)
                } else {
                    &pair.enabled
                };
                (
                    view.fired_rule_ids.clone(),
                    view.fired_patch_mask.clone(),
                    view.rule_provenance.clone(),
                    view.derived_effects.clone(),
                    view.derived_hazards.clone(),
                    view.derived_subgoals.clone(),
                    pair.disabled_calls,
                )
            } else {
                (
                    Vec::new(),
                    vec![false; GRID_PATCHES],
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    0,
                )
            };

            let direct = per_action_direct.and_then(|rows| rows[index].as_ref());
            let (routes, values, weights) = symbolic_prior::resolve_step_relational_coo(
                &self.config.relational_definitions,
                Some(&effect_pairs),
                direct.map(|d| d.route_edges.as_slice()),
                direct.map(|d| d.value_edges.as_slice()),
                direct.and_then(|d| d.rule_weights.as_deref()),
            )?;
            let syn = symbolic_prior::synthesize_relational_prior_with_options(
                &self.prior,
                current,
                &routes,
                &values,
                &weights,
                return_log_probs,
            )?;
            for (dst, &src) in fired_patch_mask
                .iter_mut()
                .zip(syn.applied_patch_mask.iter())
            {
                *dst |= src;
            }
            let symbolic_prior_log_probs = return_log_probs
                .then(|| symbolic_prior::build_prior_log_probs_bytes(current, &syn));
            let derived_effects = effect_pairs.into_iter().map(|(_, e)| e).collect();
            out.push(SymbolicGridPrediction {
                symbolic_next_frame: syn.next_frame,
                symbolic_prior_log_probs,
                derived_effects,
                derived_hazards,
                derived_subgoals,
                fired_rule_ids,
                fired_patch_mask,
                rule_provenance,
                symbolic_prior_applied_cells: syn.applied_cells,
                symbolic_changed_cells: syn.changed_cells,
                disabled_calls,
            });
        }
        Ok(out)
    }

    /// Measure per-layer refinement attention KL divergence between enabled action role
    /// features and either disabled roles (`baseline_action_role_features = None`) or an
    /// explicit baseline role buffer, split over fired vs other patches (`fired_patch_mask` len 1024).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_kl(
        &self,
        frames: [&GridWorldFrame; 3],
        available: &[usize],
        action: GridAction,
        fired_patch_mask: &[bool],
        roles: Option<&[Vec<f32>]>,
        action_inputs: &GridWorldActionInputs,
        baseline_action_role_features: Option<&[u8]>,
        episode_state: Option<&[u8]>,
        disabled_definition: Option<&str>,
    ) -> Result<GridWorldAttentionKl> {
        self.attention_kl_with_scene(
            frames,
            available,
            action,
            Some(fired_patch_mask),
            None,
            roles,
            action_inputs,
            baseline_action_role_features,
            episode_state,
            disabled_definition,
            DisabledScope::All,
        )
    }

    /// Measure per-layer refinement attention KL divergence, supporting native GPU Datalog/DRed
    /// `scene_facts`, relational `disabled_definition` comparison without manual baseline buffers,
    /// `disabled_scope`, and explicit `target_patch_mask`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_kl_with_scene(
        &self,
        frames: [&GridWorldFrame; 3],
        available: &[usize],
        action: GridAction,
        fired_patch_mask: Option<&[bool]>,
        target_patch_mask: Option<&[bool]>,
        roles: Option<&[Vec<f32>]>,
        action_inputs: &GridWorldActionInputs,
        baseline_action_role_features: Option<&[u8]>,
        episode_state: Option<&[u8]>,
        disabled_definition: Option<&str>,
        disabled_scope: DisabledScope,
    ) -> Result<GridWorldAttentionKl> {
        if let Some(m) = fired_patch_mask {
            if m.len() != GRID_PATCHES {
                return Err(invalid(format!(
                    "fired_patch_mask requires {GRID_PATCHES} booleans"
                )));
            }
        }
        if let Some(m) = target_patch_mask {
            if m.len() != GRID_PATCHES {
                return Err(invalid(format!(
                    "target_patch_mask requires {GRID_PATCHES} booleans"
                )));
            }
        }
        if disabled_scope != DisabledScope::All && disabled_definition.is_none() {
            return Err(invalid(
                "disabled_scope requires disabled_definition to be set",
            ));
        }
        if disabled_scope == DisabledScope::Memory && self.config.episode_state_width() == 0 {
            return Err(invalid(
                "disabled_scope='memory' requires a model created with episode_state_slots > 0",
            ));
        }
        let ep_tensor = self.episode_state_input(episode_state)?;
        let relational_disabled =
            disabled_definition.filter(|name| self.is_relational_definition(name));
        let decoder_program: Arc<TensorProgram> = if let Some(disabled) = disabled_definition {
            if relational_disabled.is_some() {
                Arc::clone(&self.decoder)
            } else {
                let (compiled, _) = self.model.functions.compile_numerical_with_intervention(
                    REFINE,
                    GRID_TOKENS,
                    0,
                    None,
                    Some(disabled),
                )?;
                Arc::new(compiled)
            }
        } else {
            Arc::clone(&self.decoder)
        };
        let current = frames[2];
        let action_features =
            ActionFeatures::new(self.config.encoding, current, available, action)?;
        let mut history = self.history_inputs(frames, roles)?;
        let current_frame_tensor = history[2].clone();
        if let Some(ep) = &ep_tensor {
            history.push(ep.clone());
        }
        let (enc_weights, dec_weights) = self
            .model
            .parameters
            .split_at(self.encoder.parameters.len());
        let (encoded, _) = self.model.executor.execute_inputs(
            &self.encoder,
            enc_weights,
            TensorInputs::Observations(&history),
            0,
            None,
            None,
        )?;
        let (action_tensor, component) = action_features.upload(&self.model.executor)?;

        let (roles_on, roles_off, prior_on, prior_off, bias_on, bias_off, effective_mask): (
            Option<NativeTensor>,
            Option<NativeTensor>,
            NativeTensor,
            NativeTensor,
            Option<SparseAttentionBias>,
            Option<SparseAttentionBias>,
            Vec<bool>,
        ) = if let (false, Some(facts)) = (
            self.config.relational_definitions.is_empty(),
            action_inputs.scene_facts.as_ref(),
        ) {
            let pair = self.evaluate_relational_scene(
                facts,
                Some(action),
                Some(current),
                action_inputs.action_role_features.as_deref(),
                relational_disabled,
                false,
                true,
            )?;
            let (on_tensor, off_tensor) = if let Some(width) = self.config.action_role_width {
                let on_t = Some(encoding::upload_action_roles(
                    &self.model.executor,
                    width,
                    Some(&pair.enabled.role_bytes),
                )?);
                let off_t = if let Some(baseline) = baseline_action_role_features {
                    let off_inputs = GridWorldActionInputs {
                        action_role_features: Some(baseline.to_vec()),
                        ..Default::default()
                    };
                    self.action_role_input(&off_inputs)?
                } else if let Some(ab) = &pair.ablated {
                    Some(encoding::upload_action_roles(
                        &self.model.executor,
                        width,
                        Some(&ab.role_bytes),
                    )?)
                } else {
                    self.empty_action_roles.clone()
                };
                (on_t, off_t)
            } else {
                (None, None)
            };
            let mut ablated_mask = pair.ablated_patch_mask;
            let mut enabled_mask = pair.enabled.fired_patch_mask;

            let (routes_on, values_on, weights_on) = symbolic_prior::resolve_step_relational_coo(
                &self.config.relational_definitions,
                Some(&pair.enabled.derived_effects),
                action_inputs.relational_edges.as_deref(),
                action_inputs.relational_values.as_deref(),
                action_inputs.rule_weights.as_deref(),
            )?;
            let syn_on = if !routes_on.is_empty() || !values_on.is_empty() {
                Some(symbolic_prior::synthesize_relational_prior(
                    &self.prior,
                    current,
                    &routes_on,
                    &values_on,
                    &weights_on,
                )?)
            } else {
                None
            };
            let b_on = self.upload_sparse_bias_from_routes(
                &routes_on,
                &weights_on,
                action_inputs.attention_rule_weights.as_deref(),
            )?;

            let (syn_off, b_off) = if let Some(ab) = pair.ablated.as_ref() {
                let (routes_off, values_off, weights_off) =
                    symbolic_prior::resolve_step_relational_coo(
                        &self.config.relational_definitions,
                        Some(&ab.derived_effects),
                        action_inputs.relational_edges.as_deref(),
                        action_inputs.relational_values.as_deref(),
                        action_inputs.rule_weights.as_deref(),
                    )?;
                let syn_o = if !routes_off.is_empty() || !values_off.is_empty() {
                    Some(symbolic_prior::synthesize_relational_prior(
                        &self.prior,
                        current,
                        &routes_off,
                        &values_off,
                        &weights_off,
                    )?)
                } else {
                    None
                };
                let b_o = self.upload_sparse_bias_from_routes(
                    &routes_off,
                    &weights_off,
                    action_inputs.attention_rule_weights.as_deref(),
                )?;
                (syn_o, b_o)
            } else {
                (None, None)
            };

            if let Some(ref s_on) = syn_on {
                for (dst, &src) in enabled_mask.iter_mut().zip(s_on.applied_patch_mask.iter()) {
                    *dst |= src;
                }
                if let Some(ref s_off) = syn_off {
                    let diff = symbolic_prior::synthesis_patch_diff_mask(s_on, s_off);
                    for (dst, &src) in ablated_mask.iter_mut().zip(diff.iter()) {
                        *dst |= src;
                    }
                } else if pair.ablated.is_some() {
                    for (dst, &src) in ablated_mask.iter_mut().zip(s_on.applied_patch_mask.iter()) {
                        *dst |= src;
                    }
                }
            }
            let (p_on, p_off) = if let Some(logs) = action_inputs.prior_log_probs.as_deref() {
                let manual = self.prior_input(current, Some(logs))?;
                (manual.clone(), manual)
            } else {
                let p_on = match syn_on.as_ref() {
                    Some(s) if s.applied_cells > 0 => self.prior_input_from_synthesis(s)?,
                    _ => self.prior_input(current, None)?,
                };
                let p_off = match syn_off.as_ref() {
                    Some(s) if s.applied_cells > 0 => self.prior_input_from_synthesis(s)?,
                    Some(_) => self.prior_input(current, None)?,
                    None if pair.ablated.is_some() => self.prior_input(current, None)?,
                    None => p_on.clone(),
                };
                (p_on, p_off)
            };
            let mask = if let Some(t) = target_patch_mask {
                t.to_vec()
            } else if let Some(f) = fired_patch_mask {
                f.to_vec()
            } else if pair.ablated.is_some() && ablated_mask.iter().any(|&b| b) {
                ablated_mask
            } else {
                enabled_mask
            };
            (on_tensor, off_tensor, p_on, p_off, b_on, b_off, mask)
        } else {
            let (routes, values, weights) = symbolic_prior::resolve_step_relational_coo(
                &self.config.relational_definitions,
                None,
                action_inputs.relational_edges.as_deref(),
                action_inputs.relational_values.as_deref(),
                action_inputs.rule_weights.as_deref(),
            )?;
            let syn = if !routes.is_empty() || !values.is_empty() {
                Some(symbolic_prior::synthesize_relational_prior(
                    &self.prior,
                    current,
                    &routes,
                    &values,
                    &weights,
                )?)
            } else {
                None
            };
            let b_on = self.upload_sparse_bias_from_routes(
                &routes,
                &weights,
                action_inputs.attention_rule_weights.as_deref(),
            )?;
            let prior = if let Some(logs) = action_inputs.prior_log_probs.as_deref() {
                self.prior_input(current, Some(logs))?
            } else if let Some(s) = syn.as_ref().filter(|s| s.applied_cells > 0) {
                self.prior_input_from_synthesis(s)?
            } else {
                self.prior_input(current, None)?
            };
            let mask = if let Some(t) = target_patch_mask {
                t.to_vec()
            } else if let Some(f) = fired_patch_mask {
                f.to_vec()
            } else if let Some(s) = syn.as_ref() {
                s.applied_patch_mask.clone()
            } else {
                return Err(invalid(
                    "attention_kl requires fired_patch_mask, target_patch_mask, relational_edges, or scene_facts",
                ));
            };
            let on_inputs = GridWorldActionInputs {
                action_role_features: action_inputs.action_role_features.clone(),
                ..Default::default()
            };
            let roles_on = self.action_role_input(&on_inputs)?;
            let roles_off = if let Some(baseline) = baseline_action_role_features {
                let off_inputs = GridWorldActionInputs {
                    action_role_features: Some(baseline.to_vec()),
                    ..Default::default()
                };
                self.action_role_input(&off_inputs)?
            } else {
                self.empty_action_roles.clone()
            };
            (roles_on, roles_off, prior.clone(), prior, b_on, None, mask)
        };

        let build_inputs = |prior_tensor: NativeTensor, role_tensor: Option<NativeTensor>| {
            let mut inputs = vec![encoded.clone(), action_tensor.clone(), prior_tensor];
            if self.config.encoding.has_local_readout() {
                inputs.push(current_frame_tensor.clone());
            }
            inputs.extend(component.clone());
            inputs.extend(role_tensor);
            if let Some(ep) = &ep_tensor {
                inputs.push(ep.clone());
            }
            inputs
        };
        let inputs_on = build_inputs(prior_on, roles_on);
        let inputs_off = build_inputs(prior_off, roles_off);
        // When a spatial definition is disabled alongside explicit role inputs, preserve
        // legacy semantics by comparing role-enabled vs role-disabled under the ablated decoder.
        // When comparing a pure spatial ablation (no role/scene inputs) or a relational rule,
        // compare the unablated decoder (`self.decoder`) against `decoder_program`.
        let on_program = if disabled_definition.is_some()
            && relational_disabled.is_none()
            && (action_inputs.action_role_features.is_some()
                || baseline_action_role_features.is_some()
                || action_inputs.scene_facts.is_some())
        {
            &decoder_program
        } else {
            &self.decoder
        };
        let (_, probs_on) = self
            .model
            .executor
            .execute_inputs_with_attention_probs_and_sparse_bias(
                on_program,
                dec_weights,
                TensorInputs::Observations(&inputs_on),
                0,
                None,
                bias_on.as_ref(),
            )?;
        let (_, probs_off) = self
            .model
            .executor
            .execute_inputs_with_attention_probs_and_sparse_bias(
                &decoder_program,
                dec_weights,
                TensorInputs::Observations(&inputs_off),
                0,
                None,
                bias_off.as_ref(),
            )?;
        if probs_on.len() != probs_off.len() || probs_on.is_empty() {
            return Err(invalid(
                "refinement attention layers differ between role-enabled and role-disabled passes",
            ));
        }
        let mut per_layer_fired = Vec::with_capacity(probs_on.len());
        let mut per_layer_other = Vec::with_capacity(probs_on.len());
        for ((heads_on, p_on), (heads_off, p_off)) in probs_on.iter().zip(&probs_off) {
            if heads_on != heads_off {
                return Err(invalid("attention head count mismatch across passes"));
            }
            let row_kl = self
                .model
                .executor
                .attention_row_kl(p_on, p_off, *heads_on)?;
            if row_kl.len() != GRID_TOKENS {
                return Err(invalid("unexpected attention row KL length"));
            }
            let mut fired_sum = 0.0f64;
            let mut fired_count = 0usize;
            let mut other_sum = 0.0f64;
            let mut other_count = 0usize;
            for (patch, &is_fired) in effective_mask.iter().enumerate() {
                let value = f64::from(row_kl[1 + patch]);
                if is_fired {
                    fired_sum += value;
                    fired_count += 1;
                } else {
                    other_sum += value;
                    other_count += 1;
                }
            }
            per_layer_fired.push(if fired_count > 0 {
                fired_sum / fired_count as f64
            } else {
                0.0
            });
            per_layer_other.push(if other_count > 0 {
                other_sum / other_count as f64
            } else {
                0.0
            });
        }
        let layers = per_layer_fired.len() as f64;
        let attn_kl_fired = per_layer_fired.iter().sum::<f64>() / layers;
        let attn_kl_other = per_layer_other.iter().sum::<f64>() / layers;
        Ok(GridWorldAttentionKl {
            attn_kl_fired,
            attn_kl_other,
            per_layer_fired,
            per_layer_other,
        })
    }

    /// Compute one legal action's whole-frame distribution.
    pub fn predict(
        &self,
        frames: [&GridWorldFrame; 3],
        available: &[usize],
        action: GridAction,
        roles: Option<&[Vec<f32>]>,
    ) -> Result<GridWorldPrediction> {
        Ok(self
            .predict_batch(frames, available, &[action], roles)?
            .pop()
            .expect("single legal action produces one prediction"))
    }

    /// Apply one observed transition using the same optimizer and objective as a larger minibatch.
    pub fn fit(
        &mut self,
        example: &GridWorldExample,
        learning_rate: f32,
        cell_loss: impl Into<GridWorldCellLoss>,
        weight_decay: f32,
    ) -> Result<GridWorldFit> {
        self.fit_batch(
            std::slice::from_ref(example),
            learning_rate,
            cell_loss,
            weight_decay,
        )
    }

    /// Backpropagate the dense objective through all three frames and all four depths.
    /// Average over all visible cells, or give the changed and kept groups explicit weights.
    pub fn fit_batch(
        &mut self,
        examples: &[GridWorldExample],
        learning_rate: f32,
        cell_loss: impl Into<GridWorldCellLoss>,
        weight_decay: f32,
    ) -> Result<GridWorldFit> {
        self.fit_batch_with_scope(examples, learning_rate, cell_loss, weight_decay, false)
    }

    /// Fit all world parameters (`trainable_only = false`) or only the active newly inserted
    /// spatial definition (`trainable_only = true`), freezing base weights and predecessors.
    pub fn fit_batch_with_scope(
        &mut self,
        examples: &[GridWorldExample],
        learning_rate: f32,
        cell_loss: impl Into<GridWorldCellLoss>,
        weight_decay: f32,
        trainable_only: bool,
    ) -> Result<GridWorldFit> {
        if examples.is_empty() {
            return Err(invalid("training requires a nonempty batch"));
        }
        let chunks: Vec<&[GridWorldExample]> = examples.iter().map(std::slice::from_ref).collect();
        self.fit_sequence_with_scope(
            &chunks,
            learning_rate,
            cell_loss,
            weight_decay,
            trainable_only,
        )
    }

    /// Backpropagate across sequential episode chunks (`1..=32` steps each), carrying recurrent
    /// episode state through exact checkpointed truncated-BPTT when `episode_state_slots > 0`
    /// and resetting state to zero at every chunk boundary.
    pub fn fit_sequence_with_scope(
        &mut self,
        chunks: &[&[GridWorldExample]],
        learning_rate: f32,
        cell_loss: impl Into<GridWorldCellLoss>,
        weight_decay: f32,
        trainable_only: bool,
    ) -> Result<GridWorldFit> {
        self.fit_sequence_with_options(
            chunks,
            learning_rate,
            cell_loss,
            weight_decay,
            trainable_only,
            None,
            false,
            None,
        )
        .map(|out| out.fit)
    }

    fn build_step_base_inputs(
        &self,
        frames: [&GridWorldFrame; 3],
        example: &GridWorldExample,
    ) -> Result<(Vec<NativeTensor>, StepRelationalBundle)> {
        let current = frames[2];
        let mut inputs = self.history_inputs(frames, example.role_features.as_deref())?;
        let (action, component) = ActionFeatures::new(
            self.config.encoding,
            current,
            &example.available_actions,
            example.action,
        )?
        .upload(&self.model.executor)?;
        inputs.push(action);

        let relational_pair = if !self.config.relational_definitions.is_empty()
            && !example.action_inputs.disable_role_features
        {
            if let Some(facts) = example.action_inputs.scene_facts.as_ref() {
                Some(self.evaluate_relational_scene(
                    facts,
                    Some(example.action),
                    Some(current),
                    example.action_inputs.action_role_features.as_deref(),
                    None,
                    false,
                    true,
                )?)
            } else {
                None
            }
        } else {
            None
        };

        let (route_edges, value_edges, rule_weights) = symbolic_prior::resolve_step_relational_coo(
            &self.config.relational_definitions,
            relational_pair
                .as_ref()
                .map(|p| p.enabled.derived_effects.as_slice()),
            example.action_inputs.relational_edges.as_deref(),
            example.action_inputs.relational_values.as_deref(),
            example.action_inputs.rule_weights.as_deref(),
        )?;
        let sparse_bias = self.upload_sparse_bias_from_routes(
            &route_edges,
            &rule_weights,
            example.action_inputs.attention_rule_weights.as_deref(),
        )?;

        let (prior_tensor, used_manual_prior) =
            if let Some(logs) = example.action_inputs.prior_log_probs.as_deref() {
                (self.prior_input(current, Some(logs))?, true)
            } else if !route_edges.is_empty() || !value_edges.is_empty() {
                let syn = symbolic_prior::synthesize_relational_prior(
                    &self.prior,
                    current,
                    &route_edges,
                    &value_edges,
                    &rule_weights,
                )?;
                if syn.applied_cells > 0 {
                    (self.prior_input_from_synthesis(&syn)?, false)
                } else {
                    (self.prior_input(current, None)?, false)
                }
            } else {
                (self.prior_input(current, None)?, false)
            };
        inputs.push(prior_tensor);
        inputs.extend(component);

        let role_tensor = if let Some(pair) = relational_pair {
            if let Some(width) = self.config.action_role_width {
                Some(encoding::upload_action_roles(
                    &self.model.executor,
                    width,
                    Some(&pair.enabled.role_bytes),
                )?)
            } else {
                None
            }
        } else {
            self.action_role_input(&example.action_inputs)?
        };
        inputs.extend(role_tensor);
        Ok((
            inputs,
            StepRelationalBundle {
                route_edges,
                value_edges,
                rule_weights,
                sparse_bias,
                used_manual_prior,
            },
        ))
    }

    fn combine_step_relational_vjp(
        &self,
        loss: f32,
        current: &GridWorldFrame,
        bundle: &StepRelationalBundle,
        prior_cotangent: Option<&NativeTensor>,
        attn_grads: Option<&xlog_cuda::tensor::SparseAttentionBiasGrads>,
    ) -> Result<RelationalVjpResult> {
        let num_rules = bundle.rule_weights.len();
        let num_edges = bundle.route_edges.len();
        let num_values = bundle.value_edges.len();

        let psym = if !bundle.used_manual_prior {
            if let Some(dp_tensor) = prior_cotangent {
                let d_prior_host = self.model.executor.read_f32_vec(dp_tensor)?;
                symbolic_prior::relational_prior_vjp(
                    &self.prior,
                    current,
                    &bundle.route_edges,
                    &bundle.value_edges,
                    &bundle.rule_weights,
                    &d_prior_host,
                )?
            } else {
                RelationalPriorGrads {
                    grad_rule_weights: vec![0.0; num_rules],
                    grad_edge_weights: vec![0.0; num_edges],
                    grad_value_weights: vec![0.0; num_values],
                }
            }
        } else {
            RelationalPriorGrads {
                grad_rule_weights: vec![0.0; num_rules],
                grad_edge_weights: vec![0.0; num_edges],
                grad_value_weights: vec![0.0; num_values],
            }
        };

        let default_pass_count = if self.config.tie_relational_attention_weights {
            1
        } else {
            DEPTHS
        };
        let default_heads = self.attention_heads();
        let (attn_rule, grad_attn_per_pass, attn_shape, attn_edge) = if let Some(ag) = attn_grads {
            let flat = self.model.executor.read_f32_vec(&ag.grad_rule_weights)?;
            let mut summed = vec![0.0f32; num_rules];
            for p in 0..ag.pass_count {
                for h in 0..ag.heads {
                    let base = (p * ag.heads + h) * ag.num_rules;
                    for r in 0..num_rules.min(ag.num_rules) {
                        summed[r] += flat[base + r];
                    }
                }
            }
            (
                summed,
                flat,
                [ag.pass_count, ag.heads, ag.num_rules],
                self.model.executor.read_f32_vec(&ag.grad_edge_val)?,
            )
        } else {
            (
                vec![0.0; num_rules],
                vec![0.0; default_pass_count * default_heads * num_rules],
                [default_pass_count, default_heads, num_rules],
                vec![0.0; num_edges],
            )
        };

        let grad_rule_weights: Vec<f32> = psym
            .grad_rule_weights
            .iter()
            .zip(&attn_rule)
            .map(|(&a, &b)| a + b)
            .collect();
        let grad_edge_weights: Vec<f32> = psym
            .grad_edge_weights
            .iter()
            .zip(&attn_edge)
            .map(|(&a, &b)| a + b)
            .collect();

        Ok(RelationalVjpResult {
            loss,
            grad_rule_weights,
            grad_edge_weights,
            grad_value_weights: psym.grad_value_weights,
            psym_grad_rule_weights: psym.grad_rule_weights,
            attn_grad_rule_weights: attn_rule,
            grad_attention_rule_weights: grad_attn_per_pass,
            attention_rule_weights_shape: attn_shape,
            psym_grad_edge_weights: psym.grad_edge_weights,
            attn_grad_edge_weights: attn_edge,
        })
    }

    /// Evaluate exact non-mutating reverse-mode gradients (`∂L/∂w_r`, `∂L/∂edge_val`,
    /// `∂L/∂val_weight`) combining the smooth `P_sym` prior path and CSR structural
    /// attention bias path on a single transition without modifying model parameters.
    pub fn relational_vjp(
        &self,
        example: &GridWorldExample,
        cell_loss: impl Into<GridWorldCellLoss>,
        episode_state: Option<&[u8]>,
    ) -> Result<RelationalVjpResult> {
        let GridWorldCellLoss {
            changed_weight,
            change_loss_scale,
            color_loss_scale,
            value_loss_scale,
        } = cell_loss.into();
        if !change_loss_scale.is_finite() || change_loss_scale <= 0.0 {
            return Err(invalid("change_loss_scale must be finite and positive"));
        }
        if !color_loss_scale.is_finite() || color_loss_scale <= 0.0 {
            return Err(invalid("color_loss_scale must be finite and positive"));
        }
        if !value_loss_scale.is_finite() || value_loss_scale < 0.0 {
            return Err(invalid("value_loss_scale must be finite and nonnegative"));
        }
        if changed_weight.is_some() && change_loss_scale != 1.0 {
            return Err(invalid(
                "an explicit changed_weight requires change_loss_scale=1",
            ));
        }
        if changed_weight.is_some_and(|w| !(0.0..=1.0).contains(&w)) {
            return Err(invalid("changed_weight must be in [0, 1]"));
        }
        if example
            .next_frame
            .iter()
            .any(|&after| after as usize > GRID_COLORS)
        {
            return Err(invalid("next frame contains an unknown colour or pad code"));
        }
        let current = example.frames[2].as_ref();
        let mut counts = [0usize; 2];
        for (&before, &after) in current.iter().zip(example.next_frame.iter()) {
            if (before as usize) < GRID_COLORS && (after as usize) < GRID_COLORS {
                counts[usize::from(before == after)] += 1;
            }
        }
        let weights = if let Some(changed) = changed_weight {
            let group_mass = [changed, 1.0 - changed];
            let mass: f64 = counts
                .iter()
                .zip(group_mass)
                .filter(|(count, _)| **count != 0)
                .map(|(_, w)| f64::from(w))
                .sum();
            std::array::from_fn(|i| {
                if counts[i] == 0 || mass == 0.0 {
                    0.0
                } else {
                    (f64::from(group_mass[i]) / (mass * counts[i] as f64)) as f32
                }
            })
        } else {
            let visible = counts[0] + counts[1];
            let per_cell = if visible == 0 {
                0.0
            } else {
                (1.0 / visible as f64) as f32
            };
            [per_cell; 2]
        };
        let (mut step_inputs, bundle) =
            self.build_step_base_inputs(example.frames.each_ref().map(Box::as_ref), example)?;
        let ep_width = self.config.episode_state_width();
        if ep_width > 0 {
            let ep_row = self.upload_episode_state_row(episode_state)?;
            step_inputs.push(self.model.executor.state_prefix(
                GRID_TOKENS,
                ep_width,
                ep_row.as_ref(),
            )?);
        }
        let loss = TensorLoss::DenseGrid(DenseGridTarget {
            current,
            next: &example.next_frame,
            progress: example.progress.unwrap_or_default(),
            progress_weight: example.progress.map_or(0.0, |_| 0.05),
            changed_weight: weights[0],
            kept_weight: weights[1],
            change_loss_scale,
            color_loss_scale,
            has_signed_value_head: self.config.signed_value_head,
            value: example.value_target.unwrap_or_default(),
            value_weight: example.value_target.map_or(0.0, |_| value_loss_scale),
            q_value: example.q_target.unwrap_or_default(),
            q_weight: example.q_target.map_or(0.0, |_| value_loss_scale),
            value_huber_delta: VALUE_HUBER_DELTA,
        });
        let collect_sparse = self.config.relational_attention_bias && bundle.sparse_bias.is_some();
        let vjp = self.model.executor.evaluate_vjp_only(
            &self.training,
            &self.model.parameters,
            TensorInputs::Observations(&step_inputs),
            0,
            None,
            loss,
            ep_width,
            Some(5), // argument 5 is always the factorized prior in WORLD
            bundle.sparse_bias.as_ref(),
            collect_sparse,
        )?;
        self.combine_step_relational_vjp(
            vjp.loss,
            current,
            &bundle,
            vjp.input_cotangent.as_ref(),
            vjp.sparse_bias_grads.as_ref(),
        )
    }

    /// Fit all world parameters (or only newly inserted spatial definitions when `trainable_only`)
    /// and simultaneously return exact per-example relational gradients in the same reverse pass.
    pub fn fit_batch_with_relational_grads(
        &mut self,
        examples: &[GridWorldExample],
        learning_rate: f32,
        cell_loss: impl Into<GridWorldCellLoss>,
        weight_decay: f32,
        trainable_only: bool,
    ) -> Result<(GridWorldFit, Vec<RelationalVjpResult>)> {
        if examples.is_empty() {
            return Err(invalid("training requires a nonempty batch"));
        }
        let chunks: Vec<&[GridWorldExample]> = examples.iter().map(std::slice::from_ref).collect();
        let out = self.fit_sequence_with_relational_options(
            &chunks,
            learning_rate,
            cell_loss,
            weight_decay,
            trainable_only,
            None,
            false,
            None,
            true,
        )?;
        Ok((out.fit, out.relational_grads))
    }

    /// Backpropagate across sequential episode chunks (`1..=32` steps each) with optional
    /// detached `initial_episode_states`, optional `return_final_states` extraction, optional
    /// signed `value_target` supervision, and optional open-loop / scheduled-sampling `rollout`.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_sequence_with_options(
        &mut self,
        chunks: &[&[GridWorldExample]],
        learning_rate: f32,
        cell_loss: impl Into<GridWorldCellLoss>,
        weight_decay: f32,
        trainable_only: bool,
        initial_episode_states: Option<&[Option<&[u8]>]>,
        return_final_states: bool,
        rollout: Option<GridWorldRollout>,
    ) -> Result<GridWorldSequenceFit> {
        self.fit_sequence_with_relational_options(
            chunks,
            learning_rate,
            cell_loss,
            weight_decay,
            trainable_only,
            initial_episode_states,
            return_final_states,
            rollout,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_sequence_with_relational_options(
        &mut self,
        chunks: &[&[GridWorldExample]],
        learning_rate: f32,
        cell_loss: impl Into<GridWorldCellLoss>,
        weight_decay: f32,
        trainable_only: bool,
        initial_episode_states: Option<&[Option<&[u8]>]>,
        return_final_states: bool,
        rollout: Option<GridWorldRollout>,
        return_relational_grads: bool,
    ) -> Result<GridWorldSequenceFit> {
        let GridWorldCellLoss {
            changed_weight,
            change_loss_scale,
            color_loss_scale,
            value_loss_scale,
        } = cell_loss.into();
        if !change_loss_scale.is_finite() || change_loss_scale <= 0.0 {
            return Err(invalid("change_loss_scale must be finite and positive"));
        }
        if !color_loss_scale.is_finite() || color_loss_scale <= 0.0 {
            return Err(invalid("color_loss_scale must be finite and positive"));
        }
        if !value_loss_scale.is_finite() || value_loss_scale < 0.0 {
            return Err(invalid("value_loss_scale must be finite and nonnegative"));
        }
        if changed_weight.is_some() && change_loss_scale != 1.0 {
            return Err(invalid(
                "an explicit changed_weight requires change_loss_scale=1",
            ));
        }
        if chunks.is_empty()
            || chunks
                .iter()
                .any(|chunk| chunk.is_empty() || chunk.len() > MAX_SEQUENCE_CHUNK_LEN)
            || changed_weight.is_some_and(|w| !(0.0..=1.0).contains(&w))
        {
            return Err(invalid(format!(
                "training requires nonempty chunks of length 1..={MAX_SEQUENCE_CHUNK_LEN} and any explicit changed weight in [0,1]"
            )));
        }
        if !learning_rate.is_finite()
            || learning_rate <= 0.0
            || !weight_decay.is_finite()
            || weight_decay < 0.0
        {
            return Err(invalid(
                "learning rate must be finite and positive and weight decay finite and nonnegative",
            ));
        }
        if let Some(cfg) = rollout {
            if cfg.rollout_horizon == 0 || cfg.rollout_horizon > MAX_SEQUENCE_CHUNK_LEN {
                return Err(invalid(format!(
                    "rollout_horizon must be in 1..={MAX_SEQUENCE_CHUNK_LEN}"
                )));
            }
            if !cfg.scheduled_sampling_prob.is_finite()
                || !(0.0..=1.0).contains(&cfg.scheduled_sampling_prob)
            {
                return Err(invalid(
                    "scheduled_sampling_prob must be finite and in [0, 1]",
                ));
            }
        }
        let initial_rows: Vec<Option<NativeTensor>> = if let Some(init) = initial_episode_states {
            if init.len() != chunks.len() {
                return Err(invalid(
                    "initial_episode_states must match the number of chunks",
                ));
            }
            init.iter()
                .map(|state| self.upload_episode_state_row(*state))
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![None; chunks.len()]
        };

        let total_steps = chunks
            .iter()
            .try_fold(0usize, |acc, chunk| acc.checked_add(chunk.len()))
            .ok_or_else(|| invalid("sequence step count overflow"))?;
        let mut progress_count = 0usize;
        let mut value_count = 0usize;
        let mut q_count = 0usize;
        for &chunk in chunks {
            for example in chunk {
                if let Some(progress) = example.progress {
                    if !progress.is_finite() || progress < 0.0 {
                        return Err(invalid("observed progress must be finite and nonnegative"));
                    }
                    progress_count += 1;
                }
                if let Some(value) = example.value_target {
                    if !self.config.signed_value_head {
                        return Err(invalid(
                            "value_target requires a model created with signed_value_head=true",
                        ));
                    }
                    if !value.is_finite() {
                        return Err(invalid("observed value_target must be finite"));
                    }
                    value_count += 1;
                }
                if let Some(q_val) = example.q_target {
                    if !self.config.signed_value_head {
                        return Err(invalid(
                            "q_target requires a model created with signed_value_head=true",
                        ));
                    }
                    if !q_val.is_finite() {
                        return Err(invalid("observed q_target must be finite"));
                    }
                    q_count += 1;
                }
                if example
                    .next_frame
                    .iter()
                    .any(|&after| after as usize > GRID_COLORS)
                {
                    return Err(invalid("next frame contains an unknown colour or pad code"));
                }
            }
        }

        let ep_width = self.config.episode_state_width();
        let value_cols = if self.config.signed_value_head { 2 } else { 0 };
        let mut counts = [0usize; 2];
        let mut chunk_observations: Vec<Vec<Vec<NativeTensor>>> = Vec::with_capacity(chunks.len());
        let mut chunk_bundles: Vec<Vec<StepRelationalBundle>> = Vec::with_capacity(chunks.len());
        let mut rollout_currents: Vec<Vec<Box<GridWorldFrame>>> = Vec::new();
        let mut precomputed_carried: Option<Vec<Vec<Option<NativeTensor>>>> = None;

        if let Some(rollout_cfg) = rollout {
            rollout_currents.reserve(chunks.len());
            let mut carried_all = if ep_width > 0 {
                Vec::with_capacity(chunks.len())
            } else {
                Vec::new()
            };
            for (ci, &chunk) in chunks.iter().enumerate() {
                let mut observations = Vec::with_capacity(chunk.len());
                let mut bundles = Vec::with_capacity(chunk.len());
                let mut currents = Vec::with_capacity(chunk.len());
                let mut carried_chunk = if ep_width > 0 {
                    Vec::with_capacity(chunk.len())
                } else {
                    Vec::new()
                };
                let mut window: [Box<GridWorldFrame>; 3] = [
                    chunk[0].frames[0].clone(),
                    chunk[0].frames[1].clone(),
                    chunk[0].frames[2].clone(),
                ];
                let mut current_row = initial_rows[ci].clone();
                let mut prev_predicted: Option<Box<GridWorldFrame>> = None;
                for (t, example) in chunk.iter().enumerate() {
                    if t > 0 {
                        if rollout_use_predicted(rollout_cfg, ci, t) {
                            let predicted = prev_predicted
                                .take()
                                .ok_or_else(|| invalid("missing predicted rollout frame"))?;
                            let f1 = std::mem::replace(&mut window[2], predicted);
                            window[0] = std::mem::replace(&mut window[1], f1);
                        } else {
                            prev_predicted = None;
                            window = [
                                example.frames[0].clone(),
                                example.frames[1].clone(),
                                example.frames[2].clone(),
                            ];
                        }
                    }
                    let model_current = window[2].clone();
                    for (&before, &after) in model_current.iter().zip(example.next_frame.iter()) {
                        if (before as usize) < GRID_COLORS && (after as usize) < GRID_COLORS {
                            counts[usize::from(before == after)] += 1;
                        }
                    }
                    let (base_inputs, bundle) =
                        self.build_step_base_inputs(window.each_ref().map(Box::as_ref), example)?;
                    if ep_width > 0 {
                        carried_chunk.push(current_row.clone());
                    }
                    let next_needs_pred =
                        t + 1 < chunk.len() && rollout_use_predicted(rollout_cfg, ci, t + 1);
                    let next_needs_ep = t + 1 < chunk.len() && ep_width > 0;
                    if next_needs_pred || next_needs_ep {
                        let mut step_inputs =
                            Vec::with_capacity(base_inputs.len() + usize::from(ep_width > 0));
                        step_inputs.extend(base_inputs.iter().cloned());
                        if ep_width > 0 {
                            step_inputs.push(self.model.executor.state_prefix(
                                GRID_TOKENS,
                                ep_width,
                                current_row.as_ref(),
                            )?);
                        }
                        let (output, _) = self.model.executor.execute_inputs_with_sparse_bias(
                            &self.training,
                            &self.model.parameters,
                            TensorInputs::Observations(&step_inputs),
                            0,
                            None,
                            None,
                            bundle.sparse_bias.as_ref(),
                        )?;
                        if next_needs_pred {
                            let total_tail = value_cols + ep_width;
                            let logits = if total_tail > 0 {
                                let output_cols = self
                                    .training
                                    .signature
                                    .output(GRID_TOKENS, GRID_COLORS)?
                                    .columns;
                                let logits_cols =
                                    output_cols.checked_sub(total_tail).ok_or_else(|| {
                                        invalid("rollout output narrower than value/episode tail")
                                    })?;
                                self.model.executor.slice_columns(&output, 0, logits_cols)?
                            } else {
                                output.clone()
                            };
                            let dist = self
                                .model
                                .executor
                                .grid_distribution(&logits, &model_current)?;
                            prev_predicted =
                                Some(argmax_frame_from_distribution(&model_current, &dist)?);
                        }
                        if next_needs_ep {
                            let output_cols = self
                                .training
                                .signature
                                .output(GRID_TOKENS, GRID_COLORS)?
                                .columns;
                            let tail_start =
                                output_cols.checked_sub(ep_width).ok_or_else(|| {
                                    invalid("rollout output narrower than episode_state")
                                })?;
                            let tail = self
                                .model
                                .executor
                                .slice_columns(&output, tail_start, ep_width)?;
                            current_row = Some(self.model.executor.extract_row(&tail, 0)?);
                        }
                    }
                    observations.push(base_inputs);
                    bundles.push(bundle);
                    currents.push(model_current);
                }
                chunk_observations.push(observations);
                chunk_bundles.push(bundles);
                rollout_currents.push(currents);
                if ep_width > 0 {
                    carried_all.push(carried_chunk);
                }
            }
            if ep_width > 0 {
                precomputed_carried = Some(carried_all);
            }
        } else {
            for &chunk in chunks {
                let mut observations = Vec::with_capacity(chunk.len());
                let mut bundles = Vec::with_capacity(chunk.len());
                for example in chunk {
                    let current = example.frames[2].as_ref();
                    for (&before, &after) in current.iter().zip(example.next_frame.iter()) {
                        if (before as usize) < GRID_COLORS && (after as usize) < GRID_COLORS {
                            counts[usize::from(before == after)] += 1;
                        }
                    }
                    let (obs, bundle) = self.build_step_base_inputs(
                        example.frames.each_ref().map(Box::as_ref),
                        example,
                    )?;
                    observations.push(obs);
                    bundles.push(bundle);
                }
                chunk_observations.push(observations);
                chunk_bundles.push(bundles);
            }
        }

        let batch_size = total_steps as f64;
        let weights = if let Some(changed) = changed_weight {
            let group_mass = [changed, 1.0 - changed];
            let mass: f64 = counts
                .iter()
                .zip(group_mass)
                .filter(|(count, _)| **count != 0)
                .map(|(_, w)| f64::from(w))
                .sum();
            std::array::from_fn(|i| {
                if counts[i] == 0 || mass == 0.0 {
                    0.0
                } else {
                    (batch_size * f64::from(group_mass[i]) / (mass * counts[i] as f64)) as f32
                }
            })
        } else {
            let visible = counts[0] + counts[1];
            let per_cell = if visible == 0 {
                0.0
            } else {
                (batch_size / visible as f64) as f32
            };
            [per_cell; 2]
        };
        if weights == [0.0; 2]
            && progress_count == 0
            && ((value_count == 0 && q_count == 0) || value_loss_scale == 0.0)
        {
            return Err(invalid(
                "minibatch contains no positively weighted observed target",
            ));
        }
        let states: Vec<_> = if trainable_only {
            let active = self.config.active_trainable.as_ref().ok_or_else(|| {
                invalid("trainable_only requires an installed spatial definition")
            })?;
            active
                .iter()
                .map(|id| {
                    self.model
                        .optimizers
                        .get(id)
                        .map(|state| (state, learning_rate))
                        .ok_or_else(|| {
                            invalid("missing optimizer state for active spatial definition")
                        })
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let editor_ids = self.editor_parameter_ids();
            self.model
                .optimizers
                .iter()
                .filter(|(id, _)| !editor_ids.contains(id))
                .map(|(_, state)| (state, learning_rate))
                .collect()
        };
        let next = self
            .model
            .adaptation
            .completed_updates
            .checked_add(1)
            .ok_or_else(|| invalid("training step overflow"))?;
        let prior_cotangent_arg = return_relational_grads.then_some(5usize);
        let collect_sparse_grads = return_relational_grads && self.config.relational_attention_bias;
        let (updates, result, final_episode_states, per_step_aux) = if ep_width > 0 {
            let state_argument = self
                .training
                .signature
                .arguments(GRID_TOKENS)?
                .len()
                .checked_sub(1)
                .ok_or_else(|| invalid("missing episode state argument"))?;
            let seq_chunks: Vec<Vec<(Vec<NativeTensor>, DenseGridTarget<'_>)>> = chunks
                .iter()
                .enumerate()
                .zip(chunk_observations)
                .map(|((ci, &chunk), observations)| {
                    chunk
                        .iter()
                        .enumerate()
                        .zip(observations)
                        .map(|((t, example), inputs)| {
                            let current: &GridWorldFrame = if rollout.is_some() {
                                rollout_currents[ci][t].as_ref()
                            } else {
                                example.frames[2].as_ref()
                            };
                            let target = DenseGridTarget {
                                current,
                                next: &example.next_frame,
                                progress: example.progress.unwrap_or_default(),
                                progress_weight: example.progress.map_or(0.0, |_| {
                                    0.05 * batch_size as f32 / progress_count as f32
                                }),
                                changed_weight: weights[0],
                                kept_weight: weights[1],
                                change_loss_scale,
                                color_loss_scale,
                                has_signed_value_head: self.config.signed_value_head,
                                value: example.value_target.unwrap_or_default(),
                                value_weight: example.value_target.map_or(0.0, |_| {
                                    if value_loss_scale == 0.0 {
                                        0.0
                                    } else {
                                        value_loss_scale * batch_size as f32 / value_count as f32
                                    }
                                }),
                                q_value: example.q_target.unwrap_or_default(),
                                q_weight: example.q_target.map_or(0.0, |_| {
                                    if value_loss_scale == 0.0 {
                                        0.0
                                    } else {
                                        value_loss_scale * batch_size as f32 / q_count as f32
                                    }
                                }),
                                value_huber_delta: VALUE_HUBER_DELTA,
                            };
                            (inputs, target)
                        })
                        .collect()
                })
                .collect();
            let step_sparse_biases: Vec<Vec<Option<SparseAttentionBias>>> = chunk_bundles
                .iter()
                .map(|cb| cb.iter().map(|b| b.sparse_bias.clone()).collect())
                .collect();
            let has_any_bias = step_sparse_biases
                .iter()
                .any(|cb| cb.iter().any(Option::is_some));
            let (updates, result, final_rows, aux) =
                self.model.executor.train_sequences_with_sparse_bias(
                    &self.training,
                    &self.model.parameters,
                    &states,
                    &seq_chunks,
                    has_any_bias.then_some(step_sparse_biases.as_slice()),
                    state_argument,
                    ep_width,
                    if precomputed_carried.is_none() {
                        Some(&initial_rows)
                    } else {
                        None
                    },
                    precomputed_carried.as_deref(),
                    return_final_states,
                    prior_cotangent_arg,
                    collect_sparse_grads,
                    weight_decay,
                )?;
            let final_bytes = if return_final_states {
                final_rows
                    .iter()
                    .map(|row| Ok(Some(self.read_episode_state(row)?)))
                    .collect::<Result<Vec<_>>>()?
            } else {
                Vec::new()
            };
            (updates, result, final_bytes, aux)
        } else {
            let mut batch = Vec::with_capacity(total_steps);
            let mut flat_biases = Vec::with_capacity(total_steps);
            for ((ci, &chunk), (observations, bundles)) in chunks
                .iter()
                .enumerate()
                .zip(chunk_observations.iter().zip(chunk_bundles.iter()))
            {
                for ((t, example), (inputs, bundle)) in chunk
                    .iter()
                    .enumerate()
                    .zip(observations.iter().zip(bundles.iter()))
                {
                    let current: &GridWorldFrame = if rollout.is_some() {
                        rollout_currents[ci][t].as_ref()
                    } else {
                        example.frames[2].as_ref()
                    };
                    let loss = TensorLoss::DenseGrid(DenseGridTarget {
                        current,
                        next: &example.next_frame,
                        progress: example.progress.unwrap_or_default(),
                        progress_weight: example
                            .progress
                            .map_or(0.0, |_| 0.05 * batch_size as f32 / progress_count as f32),
                        changed_weight: weights[0],
                        kept_weight: weights[1],
                        change_loss_scale,
                        color_loss_scale,
                        has_signed_value_head: self.config.signed_value_head,
                        value: example.value_target.unwrap_or_default(),
                        value_weight: example.value_target.map_or(0.0, |_| {
                            if value_loss_scale == 0.0 {
                                0.0
                            } else {
                                value_loss_scale * batch_size as f32 / value_count as f32
                            }
                        }),
                        q_value: example.q_target.unwrap_or_default(),
                        q_weight: example.q_target.map_or(0.0, |_| {
                            if value_loss_scale == 0.0 {
                                0.0
                            } else {
                                value_loss_scale * batch_size as f32 / q_count as f32
                            }
                        }),
                        value_huber_delta: VALUE_HUBER_DELTA,
                    });
                    batch.push((
                        self.training.as_ref(),
                        TensorInputs::Observations(inputs),
                        0,
                        None,
                        loss,
                    ));
                    flat_biases.push(bundle.sparse_bias.clone());
                }
            }
            let has_any_bias = flat_biases.iter().any(Option::is_some);
            let (updates, result, aux) = self.model.executor.train_inputs_with_sparse_bias(
                &self.model.parameters,
                &states,
                &batch,
                has_any_bias.then_some(flat_biases.as_slice()),
                prior_cotangent_arg,
                collect_sparse_grads,
                weight_decay,
            )?;
            let final_bytes = if return_final_states {
                vec![None; chunks.len()]
            } else {
                Vec::new()
            };
            (updates, result, final_bytes, aux)
        };
        let mut relational_grads = Vec::new();
        if return_relational_grads {
            relational_grads.reserve(total_steps);
            let mut slot = 0usize;
            for (ci, (&chunk, bundles)) in chunks.iter().zip(chunk_bundles.iter()).enumerate() {
                for (t, (example, bundle)) in chunk.iter().zip(bundles.iter()).enumerate() {
                    let current: &GridWorldFrame = if rollout.is_some() {
                        rollout_currents[ci][t].as_ref()
                    } else {
                        example.frames[2].as_ref()
                    };
                    let (ref dp_opt, ref ag_opt) = per_step_aux[slot];
                    relational_grads.push(self.combine_step_relational_vjp(
                        result.mean_loss,
                        current,
                        bundle,
                        dp_opt.as_ref(),
                        ag_opt.as_ref(),
                    )?);
                    slot += 1;
                }
            }
        }
        let result = self.model.publish_update(updates, result, next);
        self.last_gradient_norms = result
            .parameter_gradient_norms
            .iter()
            .map(|&(i, norm)| (self.training.parameters[i].name.clone(), norm))
            .collect();
        let mean = |i: usize| (counts[i] != 0).then(|| result.grid_nll_sums[i] / counts[i] as f64);
        Ok(GridWorldSequenceFit {
            fit: GridWorldFit {
                total_loss: result.mean_loss,
                changed_nll: mean(0),
                kept_nll: mean(1),
                grad_norm: result.gradient_norm,
                step: result.step,
            },
            final_episode_states,
            relational_grads,
        })
    }
}

struct StepRelationalBundle {
    route_edges: Vec<RelationalRouteEdge>,
    value_edges: Vec<RelationalValueEdge>,
    rule_weights: Vec<f32>,
    sparse_bias: Option<SparseAttentionBias>,
    used_manual_prior: bool,
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn rollout_use_predicted(rollout: GridWorldRollout, chunk_index: usize, step_index: usize) -> bool {
    if step_index == 0 || step_index % rollout.rollout_horizon == 0 {
        return false;
    }
    if rollout.scheduled_sampling_prob <= 0.0 {
        return false;
    }
    if rollout.scheduled_sampling_prob >= 1.0 {
        return true;
    }
    let mixed = splitmix64(
        rollout
            .seed
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add((chunk_index as u64).wrapping_mul(0x517c_c1b7_2722_0a95))
            .wrapping_add(step_index as u64),
    );
    let uniform = ((mixed >> 11) as f64) / ((1u64 << 53) as f64);
    uniform < f64::from(rollout.scheduled_sampling_prob)
}

fn argmax_frame_from_distribution(
    current: &GridWorldFrame,
    values: &[f32],
) -> Result<Box<GridWorldFrame>> {
    let expected = GRID_CELLS * (GRID_COLORS + 1) + 1;
    if values.len() != expected {
        return Err(invalid(format!(
            "unexpected grid distribution length {} (expected {expected})",
            values.len()
        )));
    }
    let mut frame = Box::new([GRID_COLORS as u8; GRID_CELLS]);
    for (cell, (&before, row)) in current
        .iter()
        .zip(values[..GRID_CELLS * (GRID_COLORS + 1)].chunks_exact(GRID_COLORS + 1))
        .enumerate()
    {
        if before as usize == GRID_COLORS {
            frame[cell] = GRID_COLORS as u8;
            continue;
        }
        let log_probs = &row[1..];
        let mut best_color = 0usize;
        let mut best_logp = f32::NEG_INFINITY;
        for (color, &logp) in log_probs.iter().enumerate() {
            if !logp.is_finite() {
                return Err(invalid("nonfinite colour log probability in rollout"));
            }
            if logp > best_logp {
                best_logp = logp;
                best_color = color;
            }
        }
        frame[cell] = best_color as u8;
    }
    Ok(frame)
}

#[cfg(test)]
mod config_tests {
    use super::*;

    #[test]
    fn configuration_json_preserves_legacy_serialization_and_roundtrips_new_fields() {
        let legacy_config = Configuration {
            seed: 42,
            loops: 1,
            prior_counts: None,
            encoding: GridEncoding::SharedCellHead,
            symmetric_prior: false,
            action_role_width: Some(16),
            symbolic_attention_modulation: false,
            relational_attention_bias: false,
            tie_relational_attention_weights: false,
            insertion_depth: None,
            spatial_rope_2d: false,
            episode_state_slots: 0,
            spatial_episode_state: false,
            gated_episode_memory: false,
            signed_value_head: false,
            spatial_insertions: Vec::new(),
            spatial_editor: None,
            language_version: LanguageVersion::default(),
            extra_parameters: Vec::new(),
            active_trainable: None,
            relational_definitions: Vec::new(),
            relational_acquisition_rules: Vec::new(),
        };
        let encoded = serde_json::to_string(&legacy_config).unwrap();
        for omitted in [
            "symbolic_attention_modulation",
            "relational_attention_bias",
            "tie_relational_attention_weights",
            "insertion_depth",
            "spatial_rope_2d",
            "episode_state_slots",
            "spatial_episode_state",
            "gated_episode_memory",
            "signed_value_head",
            "relational_definitions",
            "relational_acquisition_rules",
        ] {
            assert!(
                !encoded.contains(omitted),
                "default configuration JSON must omit {omitted}: {encoded}"
            );
        }
        let decoded: Configuration = serde_json::from_str(&encoded).unwrap();
        assert!(!decoded.symbolic_attention_modulation);
        assert_eq!(decoded.insertion_depth, None);
        assert!(!decoded.spatial_rope_2d);
        assert_eq!(decoded.episode_state_slots, 0);
        assert!(!decoded.spatial_episode_state);
        assert!(!decoded.gated_episode_memory);
        assert!(!decoded.signed_value_head);
        assert!(decoded.relational_definitions.is_empty());
        assert!(decoded.relational_acquisition_rules.is_empty());
        assert_eq!(decoded.graph_options(), GridGraphOptions::default());

        let def_digest = RelationalDefinition::compute_digest(
            "push_rule",
            "pred obj_color(u64, u64).\nfires(O) :- obj_color(O, 2).",
            3,
            &[],
        )
        .unwrap();
        let acq_src = "pred cand(u64).\npred cand_gain_bp(u64, u64).\naccept_cand(C) :- cand(C), cand_gain_bp(C, G), G >= 100.";
        let acq_digest =
            RelationalAcquisitionRule::compute_digest("A1", acq_src, &["A0".to_string()], 0.05)
                .unwrap();
        let lang_v1 = LanguageVersion::default()
            .extended(LanguageConstraint::DatalogConstraint {
                constraint_id: "require_join".to_string(),
                source: "reject_edit(E) :- edit_id(E), edit_kind(E, 2), not uses_join_var(E)."
                    .to_string(),
            })
            .unwrap();
        let extended = Configuration {
            symbolic_attention_modulation: true,
            relational_attention_bias: true,
            insertion_depth: Some(2),
            spatial_rope_2d: true,
            episode_state_slots: 8,
            spatial_episode_state: true,
            gated_episode_memory: true,
            signed_value_head: true,
            language_version: lang_v1.clone(),
            relational_definitions: vec![RelationalDefinition {
                rule_id: "push_rule".to_string(),
                source: "pred obj_color(u64, u64).\nfires(O) :- obj_color(O, 2).".to_string(),
                role_slot: 3,
                parent_rule_ids: Vec::new(),
                active: true,
                kind: RelationalDefinitionKind::Role,
                confidence_bp: DEFAULT_CONFIDENCE_BP,
                digest: def_digest,
            }],
            relational_acquisition_rules: vec![RelationalAcquisitionRule {
                rule_id: "A1".to_string(),
                source: acq_src.to_string(),
                parent_rule_ids: vec!["A0".to_string()],
                abstain_margin: 0.05,
                active: true,
                digest: acq_digest,
            }],
            ..legacy_config
        };
        let encoded_ext = serde_json::to_string(&extended).unwrap();
        assert!(encoded_ext.contains("\"kind\":\"datalog_constraint\""));
        let decoded_ext: Configuration = serde_json::from_str(&encoded_ext).unwrap();
        assert_eq!(decoded_ext.language_version, lang_v1);
        assert_eq!(
            decoded_ext.relational_definitions,
            extended.relational_definitions
        );
        assert_eq!(
            decoded_ext.relational_acquisition_rules,
            extended.relational_acquisition_rules
        );
        assert_eq!(
            decoded_ext.graph_options(),
            GridGraphOptions {
                symbolic_attention_modulation: true,
                relational_attention_bias: true,
                insertion_depth: 2,
                spatial_rope_2d: true,
                episode_state_slots: 8,
                spatial_episode_state: true,
                gated_episode_memory: true,
                signed_value_head: true,
            }
        );
    }

    #[test]
    fn argmax_frame_preserves_padding_breaks_ties_deterministically_and_rejects_nonfinite() {
        let mut current = Box::new([GRID_COLORS as u8; GRID_CELLS]);
        current[0] = 3;
        current[1] = 7;
        current[2] = GRID_COLORS as u8;
        let mut values = vec![-10.0f32; GRID_CELLS * (GRID_COLORS + 1) + 1];
        // Cell 0: clear winner colour 9.
        values[1 + 9] = -0.1;
        // Cell 1: tie between colours 4 and 11 -> smallest index 4 wins deterministically.
        values[(GRID_COLORS + 1) + 1 + 4] = -0.5;
        values[(GRID_COLORS + 1) + 1 + 11] = -0.5;
        // Cell 2 is padding -> even if colour 5 has high log_prob, padding (16) is preserved.
        values[2 * (GRID_COLORS + 1) + 1 + 5] = 0.0;

        let predicted = argmax_frame_from_distribution(&current, &values).unwrap();
        assert_eq!(predicted[0], 9);
        assert_eq!(predicted[1], 4);
        assert_eq!(predicted[2], GRID_COLORS as u8);
        assert_eq!(predicted[GRID_CELLS - 1], GRID_COLORS as u8);

        values[1 + 2] = f32::NAN;
        assert!(argmax_frame_from_distribution(&current, &values).is_err());
    }

    #[test]
    fn rollout_sampling_schedule_respects_horizon_and_determinism() {
        let open_loop = GridWorldRollout {
            rollout_horizon: 4,
            scheduled_sampling_prob: 1.0,
            seed: 7,
        };
        assert!(!rollout_use_predicted(open_loop, 0, 0));
        assert!(rollout_use_predicted(open_loop, 0, 1));
        assert!(rollout_use_predicted(open_loop, 0, 2));
        assert!(rollout_use_predicted(open_loop, 0, 3));
        // Resets to ground-truth window at every rollout_horizon boundary.
        assert!(!rollout_use_predicted(open_loop, 0, 4));
        assert!(rollout_use_predicted(open_loop, 0, 5));

        let teacher = GridWorldRollout {
            rollout_horizon: 4,
            scheduled_sampling_prob: 0.0,
            seed: 7,
        };
        for step in 0..8 {
            assert!(!rollout_use_predicted(teacher, 0, step));
        }

        let mixed = GridWorldRollout {
            rollout_horizon: 16,
            scheduled_sampling_prob: 0.5,
            seed: 12345,
        };
        let first: Vec<bool> = (1..16)
            .map(|t| rollout_use_predicted(mixed, 0, t))
            .collect();
        let second: Vec<bool> = (1..16)
            .map(|t| rollout_use_predicted(mixed, 0, t))
            .collect();
        assert_eq!(first, second);
        let hits = first.iter().filter(|&&b| b).count();
        assert!(hits > 0 && hits < first.len());
    }

    #[test]
    fn configuration_json_preserves_legacy_snapshot_compatibility_and_symmetric_prior_round_trip() {
        let digest = RelationalDefinition::compute_digest(
            "legacy_r0",
            "pred a(u64).\nfires(X) :- a(X).",
            2,
            &[],
        )
        .unwrap();
        let legacy_cfg = serde_json::json!({
            "seed": 42,
            "loops": 1,
            "prior_counts": null,
            "action_role_width": 4,
            "relational_definitions": [{
                "rule_id": "legacy_r0",
                "source": "pred a(u64).\nfires(X) :- a(X).",
                "role_slot": 2,
                "active": true,
                "digest": digest,
            }]
        });
        let parsed: Configuration =
            serde_json::from_value(legacy_cfg).expect("legacy Configuration JSON must parse");
        assert_eq!(parsed.relational_definitions.len(), 1);
        assert_eq!(
            parsed.relational_definitions[0].kind,
            RelationalDefinitionKind::Role
        );
        assert_eq!(
            parsed.relational_definitions[0].confidence_bp,
            DEFAULT_CONFIDENCE_BP
        );
        // Changing mutable confidence_bp changes serialized Configuration bytes without invalidating digest.
        let before_bytes = serde_json::to_vec(&parsed).unwrap();
        let mut updated = parsed.clone();
        updated.relational_definitions[0].confidence_bp = 9250;
        let after_bytes = serde_json::to_vec(&updated).unwrap();
        assert_ne!(before_bytes, after_bytes);
        let restored: Configuration = serde_json::from_slice(&after_bytes).unwrap();
        assert_eq!(restored.relational_definitions[0].confidence_bp, 9250);
        assert!(
            relational::compile_relational_program(&restored.relational_definitions, Some(4))
                .is_ok()
        );

        // Verify symmetric_prior round-trips cleanly through factorized_prior_to_log_probs.
        let mut counts: GridPriorCounts = [[1; GRID_COLORS]; GRID_COLORS];
        for (i, row) in counts.iter_mut().enumerate() {
            row[i] = 200;
        }
        let mut sym_cfg = parsed;
        sym_cfg.prior_counts = Some(counts);
        sym_cfg.symmetric_prior = true;
        let base_prior = sym_cfg.prior();
        for before in 0..GRID_COLORS {
            let logs = symbolic_prior::factorized_prior_to_log_probs(&base_prior[before], before);
            let bytes: Vec<u8> = logs.iter().flat_map(|v| v.to_le_bytes()).collect();
            let rebuilt = encoding::factorized_prior(&bytes, before).unwrap();
            assert!((rebuilt[0] - base_prior[before][0]).abs() < 1e-4);
            assert!((rebuilt[1 + before] + rebuilt[0]).abs() < 1e-4);
            for c in 0..GRID_COLORS {
                if c != before {
                    assert!(
                        (rebuilt[1 + c] - base_prior[before][1 + c]).abs() < 1e-4,
                        "alt color {c} mismatch for before={before}: {} vs {}",
                        rebuilt[1 + c],
                        base_prior[before][1 + c]
                    );
                }
            }
        }
    }
}
