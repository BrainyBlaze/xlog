//! Native transition model over three public frames and a menu of legal actions.

use super::grid::{GridAction, ACTIONS};
use super::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use xlog_cuda::tensor::{
    DenseGridTarget, GRID_CELLS, GRID_COLORS, GRID_READOUT, GRID_SIDE, GRID_TOKENS,
};

mod edits;
mod encoding;
mod graph;
pub use edits::{
    LanguageConstraint, LanguageVersion, SpatialEdit, SpatialEditOperand, SpatialEditOperation,
    SpatialEditScore, SpatialEditorConfig, SpatialInsertion, SpatialPreferenceFit,
};
use encoding::{patch_coordinate, ActionFeatures, GridEncoding};
use graph::{GridGraphOptions, DEPTHS, ENCODE, MAX_EPISODE_STATE_SLOTS, REFINE, WORLD};
use xlog_ir::tensor::TensorParameter;

/// Maximum number of sequential transitions per chunk in `fit_sequence`.
pub const MAX_SEQUENCE_CHUNK_LEN: usize = 16;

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
    /// Refinement depth (`1..=4`, default `4`) at which acquired spatial insertions execute.
    pub insertion_depth: Option<usize>,
    /// Apply 2D spatial rotary embeddings on the 32x32 patch grid (CLS unrotated) in attention.
    pub spatial_rope_2d: bool,
    /// Number of recurrent episode-state slots (`0..=4`, width `slots * hidden_width`).
    pub episode_state_slots: usize,
}

impl From<bool> for GridWorldReadout {
    fn from(local_residual: bool) -> Self {
        Self {
            local_residual,
            neighbor_copy: false,
            shared_cell_head: false,
            action_role_width: 0,
            symbolic_attention_modulation: false,
            insertion_depth: None,
            spatial_rope_2d: false,
            episode_state_slots: 0,
        }
    }
}

/// Per-update weighting for the fact of change and its conditional colour.
pub struct GridWorldCellLoss {
    /// Optional fixed fraction of the loss assigned to all changed cells in the batch.
    pub changed_weight: Option<f32>,
    /// Positive calibrated multiplier on the binary change loss under per-cell weighting.
    pub change_loss_scale: f32,
}

impl<T: Into<Option<f32>>> From<T> for GridWorldCellLoss {
    fn from(changed_weight: T) -> Self {
        Self {
            changed_weight: changed_weight.into(),
            change_loss_scale: 1.0,
        }
    }
}

fn invalid(message: impl std::fmt::Display) -> XlogError {
    XlogError::Compilation(format!("grid world model: {message}"))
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
    /// Number of calls replaced by typed zeros when `disabled_definition` was requested.
    pub disabled_calls: usize,
    /// Updated recurrent episode state as little-endian FP32 bytes when `episode_state_slots > 0`.
    pub episode_state: Option<Vec<u8>>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    insertion_depth: Option<usize>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    spatial_rope_2d: bool,
    #[serde(default, skip_serializing_if = "is_zero")]
    episode_state_slots: usize,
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
}

impl Configuration {
    fn graph_options(&self) -> GridGraphOptions {
        GridGraphOptions {
            symbolic_attention_modulation: self.symbolic_attention_modulation,
            insertion_depth: self.insertion_depth.unwrap_or(DEPTHS),
            spatial_rope_2d: self.spatial_rope_2d,
            episode_state_slots: self.episode_state_slots,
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
    prior: [[f32; GRID_COLORS + 1]; GRID_COLORS],
    positions: NativeTensor,
    empty_action_roles: Option<NativeTensor>,
    encoder: Arc<TensorProgram>,
    decoder: Arc<TensorProgram>,
    training: Arc<TensorProgram>,
    last_gradient_norms: BTreeMap<String, f32>,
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
        let config = Configuration {
            seed,
            loops,
            prior_counts: prior.counts,
            encoding,
            symmetric_prior: prior.symmetric,
            action_role_width: (readout.action_role_width != 0)
                .then_some(readout.action_role_width),
            symbolic_attention_modulation: readout.symbolic_attention_modulation,
            insertion_depth: (insertion_depth != DEPTHS).then_some(insertion_depth),
            spatial_rope_2d: readout.spatial_rope_2d,
            episode_state_slots: readout.episode_state_slots,
            spatial_insertions: Vec::new(),
            spatial_editor: None,
            language_version: LanguageVersion::default(),
            extra_parameters: Vec::new(),
            active_trainable: None,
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
            let zero = p.name.ends_with(".outcome.weight")
                || p.name.ends_with(".bias")
                || p.name == graph::ACTION_ROLE_WEIGHT
                || p.name == graph::EPISODE_IN_WEIGHT
                || p.name.contains(".sym_");
            let tensor = initialize_matrix(&executor, p, (!zero).then_some(&mut random))?;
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
        };
        Self::from_model(model, config)
    }

    fn from_model(model: NativeCausalModel, config: Configuration) -> Result<Self> {
        if model.entrypoint != WORLD || !matches!(config.loops, 1 | DEPTHS) {
            return Err(invalid("snapshot is not a supported spatial grid model"));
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
            prior,
            positions,
            empty_action_roles,
            encoder: Arc::new(encoder),
            decoder: Arc::new(decoder),
            training: Arc::new(training),
            last_gradient_norms: BTreeMap::new(),
        })
    }

    /// Fork this resident version on the same device, including its AdamW moments and step.
    pub fn fork(&self) -> Self {
        Self {
            model: self.model.fork_candidate(),
            config: self.config.clone(),
            prior: self.prior,
            positions: self.positions.clone(),
            empty_action_roles: self.empty_action_roles.clone(),
            encoder: Arc::clone(&self.encoder),
            decoder: Arc::clone(&self.decoder),
            training: Arc::clone(&self.training),
            last_gradient_norms: self.last_gradient_norms.clone(),
        }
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
        Self::from_model(model, config)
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

    fn episode_state_input(&self, state: Option<&[u8]>) -> Result<Option<NativeTensor>> {
        let ep_width = self.config.episode_state_width();
        if ep_width == 0 {
            if state.is_some() {
                return Err(invalid(
                    "episode_state requires a model created with episode_state_slots > 0",
                ));
            }
            return Ok(None);
        }
        let row = if let Some(bytes) = state {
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
            Some(row)
        } else {
            None
        };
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
        if action_inputs.is_some_and(|rows| rows.len() != actions.len()) {
            return Err(invalid(
                "action inputs must be aligned with the proposed menu",
            ));
        }
        let ep_tensor = self.episode_state_input(episode_state)?;
        if actions.is_empty() {
            return Ok(Vec::new());
        }
        let (decoder_program, disabled_calls): (Arc<TensorProgram>, usize) =
            if let Some(disabled) = disabled_definition {
                let (compiled, calls) = self.model.functions.compile_numerical_with_intervention(
                    REFINE,
                    GRID_TOKENS,
                    0,
                    None,
                    Some(disabled),
                )?;
                (Arc::new(compiled), calls)
            } else {
                (Arc::clone(&self.decoder), 0)
            };
        let current = frames[2];
        let actions = actions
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
        let ep_width = self.config.episode_state_width();
        actions
            .iter()
            .enumerate()
            .map(|(index, action)| {
                let inputs = action_inputs.map_or(&defaults, |rows| &rows[index]);
                let prior = if let Some(logs) = inputs.prior_log_probs.as_deref() {
                    self.prior_input(current, Some(logs))?
                } else {
                    if default_prior.is_none() {
                        default_prior = Some(self.prior_input(current, None)?);
                    }
                    default_prior.as_ref().expect("initialized above").clone()
                };
                let roles = self.action_role_input(inputs)?;
                let (action, component) = action.upload(&self.model.executor)?;
                let mut inputs = vec![encoded.clone(), action, prior];
                if self.config.encoding.has_local_readout() {
                    inputs.push(current_frame_tensor.clone());
                }
                inputs.extend(component);
                inputs.extend(roles);
                if let Some(ep) = &ep_tensor {
                    inputs.push(ep.clone());
                }
                let (output, _) = self.model.executor.execute_inputs(
                    &decoder_program,
                    dec_weights,
                    TensorInputs::Observations(&inputs),
                    0,
                    None,
                    None,
                )?;
                let (logits, next_episode_state) = if ep_width > 0 {
                    let output_cols = decoder_program
                        .signature
                        .output(GRID_TOKENS, GRID_COLORS)?
                        .columns;
                    let logits_cols = output_cols
                        .checked_sub(ep_width)
                        .ok_or_else(|| invalid("decoder output narrower than episode_state"))?;
                    let logits = self.model.executor.slice_columns(&output, 0, logits_cols)?;
                    let tail = self
                        .model
                        .executor
                        .slice_columns(&output, logits_cols, ep_width)?;
                    (logits, Some(self.read_episode_state(&tail)?))
                } else {
                    (output, None)
                };
                let values = self.model.executor.grid_distribution(&logits, current)?;
                let mut p_changed = Vec::with_capacity(GRID_CELLS);
                let mut color_log_probs = Vec::with_capacity(GRID_CELLS);
                let mut cells = values.chunks_exact(GRID_COLORS + 1);
                for row in &mut cells {
                    p_changed.push(row[0]);
                    color_log_probs.push(row[1..].try_into().expect("fixed colour readout"));
                }
                Ok(GridWorldPrediction {
                    p_changed,
                    color_log_probs,
                    expected_progress: cells.remainder()[0],
                    disabled_calls,
                    episode_state: next_episode_state,
                })
            })
            .collect()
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
        if fired_patch_mask.len() != GRID_TOKENS - 1 {
            return Err(invalid(format!(
                "fired_patch_mask requires {} booleans",
                GRID_TOKENS - 1
            )));
        }
        let ep_tensor = self.episode_state_input(episode_state)?;
        let decoder_program: Arc<TensorProgram> = if let Some(disabled) = disabled_definition {
            let (compiled, _) = self.model.functions.compile_numerical_with_intervention(
                REFINE,
                GRID_TOKENS,
                0,
                None,
                Some(disabled),
            )?;
            Arc::new(compiled)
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
        let prior = self.prior_input(current, action_inputs.prior_log_probs.as_deref())?;
        let (action_tensor, component) = action_features.upload(&self.model.executor)?;
        let on_inputs = GridWorldActionInputs {
            prior_log_probs: None,
            action_role_features: action_inputs.action_role_features.clone(),
            disable_role_features: false,
        };
        let roles_on = self.action_role_input(&on_inputs)?;
        let roles_off = if let Some(baseline) = baseline_action_role_features {
            let off_inputs = GridWorldActionInputs {
                prior_log_probs: None,
                action_role_features: Some(baseline.to_vec()),
                disable_role_features: false,
            };
            self.action_role_input(&off_inputs)?
        } else {
            self.empty_action_roles.clone()
        };
        let build_inputs = |role_tensor: Option<NativeTensor>| {
            let mut inputs = vec![encoded.clone(), action_tensor.clone(), prior.clone()];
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
        let inputs_on = build_inputs(roles_on);
        let inputs_off = build_inputs(roles_off);
        let (_, probs_on) = self.model.executor.execute_inputs_with_attention_probs(
            &decoder_program,
            dec_weights,
            TensorInputs::Observations(&inputs_on),
            0,
            None,
        )?;
        let (_, probs_off) = self.model.executor.execute_inputs_with_attention_probs(
            &decoder_program,
            dec_weights,
            TensorInputs::Observations(&inputs_off),
            0,
            None,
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
            for (patch, &is_fired) in fired_patch_mask.iter().enumerate() {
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

    /// Backpropagate across sequential episode chunks (`1..=16` steps each), carrying recurrent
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
        let GridWorldCellLoss {
            changed_weight,
            change_loss_scale,
        } = cell_loss.into();
        if !change_loss_scale.is_finite() || change_loss_scale <= 0.0 {
            return Err(invalid("change_loss_scale must be finite and positive"));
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
        let total_steps = chunks
            .iter()
            .try_fold(0usize, |acc, chunk| acc.checked_add(chunk.len()))
            .ok_or_else(|| invalid("sequence step count overflow"))?;
        let mut counts = [0usize; 2];
        let mut progress_count = 0usize;
        let mut chunk_observations = Vec::with_capacity(chunks.len());
        for &chunk in chunks {
            let mut observations = Vec::with_capacity(chunk.len());
            for example in chunk {
                let current = example.frames[2].as_ref();
                if let Some(progress) = example.progress {
                    if !progress.is_finite() || progress < 0.0 {
                        return Err(invalid("observed progress must be finite and nonnegative"));
                    }
                    progress_count += 1;
                }
                for (&before, &after) in current.iter().zip(example.next_frame.iter()) {
                    if after as usize > GRID_COLORS {
                        return Err(invalid("next frame contains an unknown colour or pad code"));
                    }
                    if (before as usize) < GRID_COLORS && (after as usize) < GRID_COLORS {
                        counts[usize::from(before == after)] += 1;
                    }
                }
                let mut inputs = self.history_inputs(
                    example.frames.each_ref().map(Box::as_ref),
                    example.role_features.as_deref(),
                )?;
                let (action, component) = ActionFeatures::new(
                    self.config.encoding,
                    current,
                    &example.available_actions,
                    example.action,
                )?
                .upload(&self.model.executor)?;
                inputs.push(action);
                inputs.push(
                    self.prior_input(current, example.action_inputs.prior_log_probs.as_deref())?,
                );
                inputs.extend(component);
                inputs.extend(self.action_role_input(&example.action_inputs)?);
                observations.push(inputs);
            }
            chunk_observations.push(observations);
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
        if weights == [0.0; 2] && progress_count == 0 {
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
        let ep_width = self.config.episode_state_width();
        let (updates, result) = if ep_width > 0 {
            let state_argument = self
                .training
                .signature
                .arguments(GRID_TOKENS)?
                .len()
                .checked_sub(1)
                .ok_or_else(|| invalid("missing episode state argument"))?;
            let seq_chunks: Vec<Vec<(Vec<NativeTensor>, DenseGridTarget<'_>)>> = chunks
                .iter()
                .zip(chunk_observations)
                .map(|(&chunk, observations)| {
                    chunk
                        .iter()
                        .zip(observations)
                        .map(|(example, inputs)| {
                            let target = DenseGridTarget {
                                current: &example.frames[2],
                                next: &example.next_frame,
                                progress: example.progress.unwrap_or_default(),
                                progress_weight: example.progress.map_or(0.0, |_| {
                                    0.05 * batch_size as f32 / progress_count as f32
                                }),
                                changed_weight: weights[0],
                                kept_weight: weights[1],
                                change_loss_scale,
                            };
                            (inputs, target)
                        })
                        .collect()
                })
                .collect();
            self.model.executor.train_sequences_with_weight_decay(
                &self.training,
                &self.model.parameters,
                &states,
                &seq_chunks,
                state_argument,
                ep_width,
                weight_decay,
            )?
        } else {
            let batch = chunks
                .iter()
                .zip(&chunk_observations)
                .flat_map(|(&chunk, observations)| {
                    chunk.iter().zip(observations).map(|(example, inputs)| {
                        let loss = TensorLoss::DenseGrid(DenseGridTarget {
                            current: &example.frames[2],
                            next: &example.next_frame,
                            progress: example.progress.unwrap_or_default(),
                            progress_weight: example
                                .progress
                                .map_or(0.0, |_| 0.05 * batch_size as f32 / progress_count as f32),
                            changed_weight: weights[0],
                            kept_weight: weights[1],
                            change_loss_scale,
                        });
                        (
                            self.training.as_ref(),
                            TensorInputs::Observations(inputs),
                            0,
                            None,
                            loss,
                        )
                    })
                })
                .collect::<Vec<_>>();
            self.model.executor.train_inputs_with_weight_decay(
                &self.model.parameters,
                &states,
                &batch,
                weight_decay,
            )?
        };
        let result = self.model.publish_update(updates, result, next);
        self.last_gradient_norms = result
            .parameter_gradient_norms
            .iter()
            .map(|&(i, norm)| (self.training.parameters[i].name.clone(), norm))
            .collect();
        let mean = |i: usize| (counts[i] != 0).then(|| result.grid_nll_sums[i] / counts[i] as f64);
        Ok(GridWorldFit {
            total_loss: result.mean_loss,
            changed_nll: mean(0),
            kept_nll: mean(1),
            grad_norm: result.gradient_norm,
            step: result.step,
        })
    }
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
            insertion_depth: None,
            spatial_rope_2d: false,
            episode_state_slots: 0,
            spatial_insertions: Vec::new(),
            spatial_editor: None,
            language_version: LanguageVersion::default(),
            extra_parameters: Vec::new(),
            active_trainable: None,
        };
        let encoded = serde_json::to_string(&legacy_config).unwrap();
        for omitted in [
            "symbolic_attention_modulation",
            "insertion_depth",
            "spatial_rope_2d",
            "episode_state_slots",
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
        assert_eq!(decoded.graph_options(), GridGraphOptions::default());

        let extended = Configuration {
            symbolic_attention_modulation: true,
            insertion_depth: Some(2),
            spatial_rope_2d: true,
            episode_state_slots: 1,
            ..legacy_config
        };
        let encoded_ext = serde_json::to_string(&extended).unwrap();
        let decoded_ext: Configuration = serde_json::from_str(&encoded_ext).unwrap();
        assert_eq!(
            decoded_ext.graph_options(),
            GridGraphOptions {
                symbolic_attention_modulation: true,
                insertion_depth: 2,
                spatial_rope_2d: true,
                episode_state_slots: 1,
            }
        );
    }
}
