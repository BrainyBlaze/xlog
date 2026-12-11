//! Native BF16 inference engine for Qwen4 hybrid DeltaNet + QSA + Sparse MoE + PLE models.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use xlog_core::{MemoryBudget, Result, XlogError};
use xlog_cuda::memory::TrackedCudaSlice;
use xlog_cuda::tensor::{
    NativeTensor, Qwen4FullAttnState, Qwen4LinearAttnState, Qwen4PleState, RetainedHostUpload,
    TensorAdamState, TensorExecutor, TensorLoss, TensorTrainingResult,
};
use xlog_cuda::CudaProviderBuilder;
use xlog_ir::tensor::TensorValueShape;

pub mod config;
pub mod delta_snapshot;
pub(crate) mod loader;
#[cfg(test)]
mod reference_cpu;
pub mod vision;

pub use config::{
    build_ple_head_tables, build_ple_layer_multipliers, compute_ple_ngram_row_ids, PleStorageMode,
    Qwen4LayerKind, Qwen4TextConfig, Qwen4VisionConfig,
};
pub use delta_snapshot::{
    is_qwen4_delta_snapshot, read_verified_delta_snapshot, write_delta_snapshot,
    Qwen4DeltaMetadata, Qwen4DeltaParamBytes, VerifiedQwen4Delta,
};
use loader::{
    GatedResidualWeights, LayerAttnWeights, PleShardStorage, PleWeights, Qwen4CheckpointPlan,
    Qwen4ModelWeights, SparseMoeWeights,
};
pub use vision::{
    compute_multimodal_3d_position_ids, compute_vision_bilinear_interp,
    compute_vision_position_ids, compute_vision_segment_bounds, validate_grid_thw,
    Qwen4PixelValues,
};

/// Explicit execution schedule mapping each step to `(layer_idx, loop_pass)`.
///
/// Default inference executes every layer once with `loop_pass == 0`. Supporting
/// `(layer_idx, loop_pass)` keys in every cache enables future multi-pass recurrence
/// over middle layers without rewriting attention or DeltaNet kernels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4LoopSchedule {
    pub steps: Vec<(usize, usize)>,
}

impl Qwen4LoopSchedule {
    /// Standard single-pass schedule `[(0, 0), (1, 0), ..., (num_layers - 1, 0)]`.
    pub fn single_pass(num_layers: usize) -> Self {
        Self {
            steps: (0..num_layers).map(|layer| (layer, 0)).collect(),
        }
    }

    /// Multi-pass schedule repeating `loop_start..loop_end` `loop_count` times with distinct
    /// `loop_pass` indices `0..loop_count`.
    pub fn with_repeated_range(
        num_layers: usize,
        loop_start: usize,
        loop_end: usize,
        loop_count: usize,
    ) -> Result<Self> {
        if loop_start > loop_end || loop_end > num_layers || loop_count == 0 {
            return Err(XlogError::Compilation(
                "invalid Qwen4 loop schedule bounds".into(),
            ));
        }
        let mut steps = Vec::with_capacity(num_layers + (loop_end - loop_start) * (loop_count - 1));
        for layer in 0..loop_start {
            steps.push((layer, 0));
        }
        for pass in 0..loop_count {
            for layer in loop_start..loop_end {
                steps.push((layer, pass));
            }
        }
        for layer in loop_end..num_layers {
            steps.push((layer, 0));
        }
        Ok(Self { steps })
    }
}

/// Mutable per-sequence hybrid cache indexed by `(layer_idx, loop_pass)` across all
/// full-attention (KV + compressed QSA keys), linear-attention (conv + FP32 recurrent state),
/// and PLE layers.
pub struct Qwen4HybridCache {
    pub max_seq_len: usize,
    pub seen_tokens: usize,
    /// Offset `max_3d_pos + 1 - prefill_seq_len` applied to subsequent text decode positions
    /// after multimodal 3D M-RoPE prefills (matches `Qwen4MoeModel.rope_deltas`).
    pub rope_delta: i32,
    pub full_attn: BTreeMap<(usize, usize), Qwen4FullAttnState>,
    pub linear_attn: BTreeMap<(usize, usize), Qwen4LinearAttnState>,
    pub ple: BTreeMap<(usize, usize), Qwen4PleState>,
}

impl Qwen4HybridCache {
    /// Allocate an empty cache with capacity `max_seq_len`.
    pub fn new(max_seq_len: usize) -> Self {
        Self {
            max_seq_len,
            seen_tokens: 0,
            rope_delta: 0,
            full_attn: BTreeMap::new(),
            linear_attn: BTreeMap::new(),
            ple: BTreeMap::new(),
        }
    }

    /// Number of tokens processed into this cache so far.
    pub fn seq_len(&self) -> usize {
        self.seen_tokens
    }

    /// Distinct `(layer_idx, loop_pass)` keys currently populated across all cache maps.
    pub fn populated_slot_count(&self) -> usize {
        self.full_attn.len() + self.linear_attn.len() + self.ple.len()
    }
}

/// Output of one native Qwen4 text forward pass at `prediction_position`.
pub struct Qwen4ForwardOutput {
    /// `[1, vocab_size]` FP32 next-token logits on the model CUDA device.
    pub logits: NativeTensor,
    /// `[1, hidden_size]` FP32 post-`hyper_connection_mixer` hidden state at `prediction_position`.
    pub last_hidden_state: NativeTensor,
    /// Zero-based position within the supplied chunk that was projected.
    pub prediction_position: usize,
    /// Device-side nonfinite indicator set by the fused BF16->FP32 casts of `last_hidden_state` and `logits`.
    pub nonfinite_flag: TrackedCudaSlice<u32>,
    /// Asynchronous pinned H2D upload guards retained until the consumer synchronizes the stream.
    pub pending_uploads: Vec<RetainedHostUpload>,
}

enum PreloadedPleBatch {
    Host {
        embeddings: NativeTensor,
        layer_offsets: BTreeMap<usize, (usize, Vec<u32>)>,
    },
    Device {
        row_ids_dev: TrackedCudaSlice<u64>,
        layer_offsets: BTreeMap<usize, (usize, Vec<u32>)>,
    },
    Empty,
}

/// Copy-on-write trainable top-layer parameter (`layers.{L-1}.mlp.shared_expert.down_proj.weight`)
/// and its immutable FP32 AdamW state. Because every MoE router sits strictly upstream of this
/// projection, updating it guarantees exact `0.0` MoE router drift across all layers.
#[derive(Clone)]
struct Qwen4TrainableState {
    layer_idx: usize,
    param_name: String,
    weight_override: NativeTensor,
    optimizer: TensorAdamState,
}

/// Minimal single-row activations captured at `prediction_position` during top-block training.
struct TopBlockTap {
    mlp_inject_row: NativeTensor,
    shared_gate_logit_row: NativeTensor,
    shared_mid_row: NativeTensor,
    h_post_mlp_row: NativeTensor,
    final_normed_row: NativeTensor,
    final_down_row: NativeTensor,
    final_mix_logits_row: NativeTensor,
}

/// Native BF16 Qwen4 MoE engine sharing XLOG's canonical `TensorExecutor`.
pub struct Qwen4MoeEngine {
    executor: Arc<TensorExecutor>,
    config: Qwen4TextConfig,
    weights: Arc<Qwen4ModelWeights>,
    checkpoint_identity: [u8; 32],
    base_checkpoint_dir: PathBuf,
    ple_storage: PleStorageMode,
    device: usize,
    vram_weight_bytes: u64,
    trainable: Option<Qwen4TrainableState>,
    completed_updates: u64,
}

impl Qwen4MoeEngine {
    /// Load a Qwen4 MoE checkpoint from local `config.json` and SafeTensors shards.
    pub fn from_checkpoint(
        directory: &Path,
        device: usize,
        memory_budget_bytes: u64,
        max_context: usize,
        ple_storage: PleStorageMode,
    ) -> Result<Self> {
        let plan = Qwen4CheckpointPlan::open(directory, max_context, ple_storage)?;
        let vram_weight_bytes = plan.vram_weight_bytes;
        if memory_budget_bytes <= vram_weight_bytes {
            return Err(XlogError::Compilation(format!(
                "memory budget ({memory_budget_bytes} bytes) must exceed Qwen4 VRAM weights ({vram_weight_bytes} bytes under ple_storage={})",
                ple_storage.as_str()
            )));
        }
        let executor = Arc::new(
            CudaProviderBuilder::new(device, MemoryBudget::with_limit(memory_budget_bytes))
                .build_tensor_executor()?,
        );
        let config = plan.config.clone();
        let (weights, checkpoint_identity) = plan.load(&executor)?;
        let base_checkpoint_dir =
            std::fs::canonicalize(directory).unwrap_or_else(|_| directory.to_path_buf());
        Ok(Self {
            executor,
            config,
            weights: Arc::new(weights),
            checkpoint_identity,
            base_checkpoint_dir,
            ple_storage,
            device,
            vram_weight_bytes,
            trainable: None,
            completed_updates: 0,
        })
    }

    /// Cheap shallow clone sharing all immutable GPU and host weights and optimizer versions.
    pub fn fork_shared(&self) -> Self {
        Self {
            executor: Arc::clone(&self.executor),
            config: self.config.clone(),
            weights: Arc::clone(&self.weights),
            checkpoint_identity: self.checkpoint_identity,
            base_checkpoint_dir: self.base_checkpoint_dir.clone(),
            ple_storage: self.ple_storage,
            device: self.device,
            vram_weight_bytes: self.vram_weight_bytes,
            trainable: self.trainable.clone(),
            completed_updates: self.completed_updates,
        }
    }

    /// Fork a trainable candidate adapting the top layer's shared-expert down projection
    /// (`layers.{num_hidden_layers - 1}.mlp.shared_expert.down_proj.weight`).
    ///
    /// Restricting adaptation to the final layer's post-router shared expert guarantees
    /// exact `0.0` MoE router drift across all layers while keeping the parent frozen.
    pub fn fork_trainable(&self, down_projection_layer: usize) -> Result<Self> {
        let top_layer = self.config.num_hidden_layers - 1;
        if down_projection_layer != top_layer {
            return Err(XlogError::Compilation(format!(
                "Qwen4 MoE zero-router-drift adaptation requires the top layer ({top_layer}), got {down_projection_layer}"
            )));
        }
        if let Some(existing) = &self.trainable {
            if existing.layer_idx == down_projection_layer {
                return Ok(self.fork_shared());
            }
        }
        let base_weight = &self.weights.layers[top_layer].mlp.shared_down_proj;
        let optimizer = self.executor.optimizer(top_layer, base_weight)?;
        let param_name = format!(
            "{}layers.{top_layer}.mlp.shared_expert.down_proj.weight",
            self.config.model_prefix
        );
        let mut candidate = self.fork_shared();
        candidate.trainable = Some(Qwen4TrainableState {
            layer_idx: top_layer,
            param_name,
            weight_override: base_weight.clone(),
            optimizer,
        });
        Ok(candidate)
    }

    /// Completed native optimizer steps by canonical parameter name.
    pub fn optimizer_steps(&self) -> BTreeMap<String, u64> {
        let mut out = BTreeMap::new();
        if let Some(tr) = &self.trainable {
            out.insert(tr.param_name.clone(), tr.optimizer.step());
        }
        out
    }

    /// Execute one mean-minibatch FP32 AdamW update on the top-layer shared-expert down projection,
    /// leaving all 40 MoE routers bit-identical (`0.0` router drift).
    pub fn fit_losses(
        &mut self,
        token_ids_batch: &[Vec<u32>],
        prediction_positions: &[usize],
        losses: &[TensorLoss],
    ) -> Result<TensorTrainingResult> {
        if token_ids_batch.is_empty()
            || prediction_positions.len() != token_ids_batch.len()
            || losses.len() != token_ids_batch.len()
        {
            return Err(XlogError::Compilation(
                "training requires equally sized nonempty prefixes, positions, and losses".into(),
            ));
        }
        let trainable = self.trainable.clone().ok_or_else(|| {
            XlogError::Compilation(
                "Qwen4 MoE fitting requires fork_trainable(num_hidden_layers - 1) first".into(),
            )
        })?;
        let c = &self.config;
        let exec = &self.executor;
        let grad_accum =
            exec.allocate_zero_f32(c.hidden_size, c.shared_expert_intermediate_size)?;
        let total_mass: f32 = losses.iter().map(|l| l.normalization_weight()).sum();
        if !total_mass.is_finite() || total_mass <= 0.0 {
            return Err(XlogError::Compilation(
                "training batch has non-positive loss weight".into(),
            ));
        }
        let inv_batch = 1.0f32 / total_mass;
        let mut loss_sum = 0.0f64;

        for ((tokens, &pred_pos), &loss_spec) in token_ids_batch
            .iter()
            .zip(prediction_positions.iter())
            .zip(losses.iter())
        {
            if tokens.is_empty() || tokens.len() > c.max_context || pred_pos >= tokens.len() {
                return Err(XlogError::Compilation(
                    "training prefix or prediction_position out of bounds".into(),
                ));
            }
            if tokens.iter().any(|&id| (id as usize) >= c.vocab_size) {
                return Err(XlogError::Compilation(
                    "token ID exceeds Qwen4 vocabulary size".into(),
                ));
            }
            let mut cache = Qwen4HybridCache::new(tokens.len());
            let schedule = Qwen4LoopSchedule::single_pass(c.num_hidden_layers);
            let mut pos_ids_3xs = Vec::with_capacity(3 * tokens.len());
            for _axis in 0..3 {
                for t in 0..tokens.len() {
                    pos_ids_3xs.push(t as i32);
                }
            }
            let (embeds, embed_upload) =
                exec.qwen4_embedding_bf16_async(&self.weights.embed_tokens, tokens)?;
            let mut tap_slot: Option<TopBlockTap> = None;
            let fwd = self.forward_embeds_internal(
                embeds,
                vec![embed_upload],
                tokens,
                &pos_ids_3xs,
                pred_pos,
                &mut cache,
                &schedule,
                Some(&mut tap_slot),
            )?;
            exec.check_nonfinite_flag(&fwd.nonfinite_flag, "qwen4 fit_losses")?;
            let tap = tap_slot.ok_or_else(|| {
                XlogError::Kernel(
                    "internal error: top-block activation tap was not captured".into(),
                )
            })?;

            let (ex_loss, d_logits) = exec.evaluate_loss_and_dlogits(&fwd.logits, loss_spec)?;
            loss_sum += f64::from(ex_loss);

            // Exact FP32 VJP: d_logits -> lm_head -> final_mixer -> mlp_hc.inject -> shared_gate -> down_proj.
            let d_last_hidden = exec.qwen4_matvec_t_bf16_f32(&d_logits, &self.weights.lm_head)?;
            let fm = &self.weights.final_mixer;
            let (d_normed_direct, d_mix_logits) = exec.qwen4_hc_mix_streams_vjp_f32(
                &tap.final_normed_row,
                &tap.final_mix_logits_row,
                &d_last_hidden,
                c.hidden_size,
                c.hc_count,
            )?;
            let d_act = exec.qwen4_matvec_t_bf16_f32(&d_mix_logits, &fm.mix_up)?;
            let d_down =
                exec.qwen4_hc_silu_scale_vjp_f32(&tap.final_down_row, &d_act, c.hc_count)?;
            let d_normed_gate = exec.qwen4_matvec_t_bf16_f32(&d_down, &fm.mix_down)?;
            let d_normed_total = exec.qwen4_add_f32(&d_normed_direct, &d_normed_gate)?;
            let d_h_out = exec.qwen4_rms_norm_one_plus_vjp_f32(
                &tap.h_post_mlp_row,
                &fm.hc_norm,
                &d_normed_total,
                c.hidden_size,
                c.rms_norm_eps,
            )?;
            exec.qwen4_top_shared_down_grad_f32(
                &d_h_out,
                &tap.mlp_inject_row,
                &tap.shared_gate_logit_row,
                &tap.shared_mid_row,
                &grad_accum,
                c.hc_count,
                inv_batch,
            )?;
        }

        let mean_loss = (loss_sum * f64::from(inv_batch)) as f32;
        if !mean_loss.is_finite() {
            return Err(XlogError::Kernel(
                "nonfinite Qwen4 training mean_loss".into(),
            ));
        }
        exec.check_f32_finite(&grad_accum, "qwen4 top-block gradient")?;

        let (new_weight, next_opt, gradient_norm) =
            exec.apply_adam_step_single(&trainable.optimizer, &grad_accum, 1.0e-5, 0.0)?;
        let next_updates = self
            .completed_updates
            .checked_add(1)
            .ok_or_else(|| XlogError::Compilation("completed update counter overflow".into()))?;
        let layer_idx = trainable.layer_idx;
        self.trainable = Some(Qwen4TrainableState {
            layer_idx,
            param_name: trainable.param_name,
            weight_override: new_weight,
            optimizer: next_opt,
        });
        self.completed_updates = next_updates;

        Ok(TensorTrainingResult {
            mean_loss,
            gradient_norm,
            grid_nll_sums: [0.0, 0.0],
            parameter_gradient_norms: vec![(layer_idx, gradient_norm)],
            step: next_updates,
        })
    }

    /// Save a compact, self-verifying SafeTensors delta snapshot (~14 MiB vs ~113 GiB base weights)
    /// containing adapted weights, FP32 AdamW state, `base_checkpoint_identity`, and caller `application_state`.
    pub fn save_delta_snapshot(&self, path: &Path, application_state: &[u8]) -> Result<[u8; 32]> {
        let exec = &self.executor;
        let read_all = |t: &NativeTensor| -> Result<Vec<u8>> {
            let s = t.shape();
            let elem_bytes = if s.float32 { 4 } else { 2 };
            let mut buf = vec![0u8; s.rows * s.columns * elem_bytes];
            exec.read_tensor(t, 0, &mut buf)?;
            Ok(buf)
        };

        let (trainable_info, param_bytes) = if let Some(tr) = &self.trainable {
            let shape = tr.weight_override.shape();
            let [master, first, second] = tr.optimizer.snapshot_tensors();
            let payload = Qwen4DeltaParamBytes {
                rows: shape.rows,
                cols: shape.columns,
                weight_bf16: read_all(&tr.weight_override)?,
                master_f32: read_all(master)?,
                first_f32: read_all(first)?,
                second_f32: read_all(second)?,
            };
            (
                Some((tr.layer_idx, tr.param_name.clone(), tr.optimizer.step())),
                Some(payload),
            )
        } else {
            (None, None)
        };

        write_delta_snapshot(
            path,
            self.checkpoint_identity,
            &self.base_checkpoint_dir,
            self.ple_storage,
            self.config.max_context,
            self.completed_updates,
            trainable_info,
            param_bytes.as_ref(),
            application_state,
        )
    }

    /// Cold-restore a Qwen4 MoE model from a verified delta snapshot + base checkpoint,
    /// validating both `expected_identity` (full delta file SHA-256) and `base_checkpoint_identity`.
    pub fn from_delta_snapshot(
        path: &Path,
        expected_identity: [u8; 32],
        device: usize,
        memory_budget_bytes: u64,
        base_checkpoint_dir_override: Option<&Path>,
    ) -> Result<(Self, Vec<u8>)> {
        let verified = read_verified_delta_snapshot(path, expected_identity)?;
        let expected_base_id = verified.metadata.parsed_base_identity()?;
        let ple_storage = verified.metadata.parsed_ple_storage()?;
        let base_dir_buf = PathBuf::from(&verified.metadata.base_checkpoint_dir);
        let base_dir = base_checkpoint_dir_override.unwrap_or(base_dir_buf.as_path());

        let mut engine = Self::from_checkpoint(
            base_dir,
            device,
            memory_budget_bytes,
            verified.metadata.max_context,
            ple_storage,
        )?;
        if engine.checkpoint_identity != expected_base_id {
            return Err(XlogError::Compilation(
                "base checkpoint SHA256 identity differs from delta snapshot base_checkpoint_identity"
                    .into(),
            ));
        }

        if let Some(param) = verified.param {
            let layer_idx = verified.metadata.trainable_layer.ok_or_else(|| {
                XlogError::Compilation("delta snapshot missing trainable_layer".into())
            })?;
            let param_name = verified.metadata.trainable_param_name.ok_or_else(|| {
                XlogError::Compilation("delta snapshot missing trainable_param_name".into())
            })?;
            if layer_idx != engine.config.num_hidden_layers - 1 {
                return Err(XlogError::Compilation(
                    "delta snapshot trainable_layer disagrees with Qwen4 top-layer contract".into(),
                ));
            }
            let exec = &engine.executor;
            let expected_shape = engine.weights.layers[layer_idx]
                .mlp
                .shared_down_proj
                .shape();
            if param.rows != expected_shape.rows || param.cols != expected_shape.columns {
                return Err(XlogError::Compilation(
                    "delta snapshot parameter shape disagrees with base checkpoint".into(),
                ));
            }
            let weight_override =
                exec.upload_bf16_matrix(param.rows, param.cols, &param.weight_bf16)?;
            let upload_f32 = |bytes: &[u8]| -> Result<NativeTensor> {
                let mut t = exec.allocate_tensor(TensorValueShape {
                    rows: param.rows,
                    columns: param.cols,
                    float32: true,
                })?;
                exec.write_tensor(&mut t, 0, bytes)?;
                Ok(t)
            };
            let master = upload_f32(&param.master_f32)?;
            let first = upload_f32(&param.first_f32)?;
            let second = upload_f32(&param.second_f32)?;
            let optimizer = exec.restore_optimizer(
                layer_idx,
                &weight_override,
                master,
                first,
                second,
                verified.metadata.optimizer_step,
            )?;
            engine.trainable = Some(Qwen4TrainableState {
                layer_idx,
                param_name,
                weight_override,
                optimizer,
            });
        }
        engine.completed_updates = verified.metadata.completed_updates;
        Ok((engine, verified.application_state))
    }

    pub fn executor(&self) -> &Arc<TensorExecutor> {
        &self.executor
    }

    pub fn config(&self) -> &Qwen4TextConfig {
        &self.config
    }

    pub fn checkpoint_identity(&self) -> &[u8; 32] {
        &self.checkpoint_identity
    }

    pub fn ple_storage(&self) -> PleStorageMode {
        self.ple_storage
    }

    pub fn device(&self) -> usize {
        self.device
    }

    pub fn vram_weight_bytes(&self) -> u64 {
        self.vram_weight_bytes
    }

    pub fn completed_updates(&self) -> u64 {
        self.completed_updates
    }

    /// True when the 27-layer ViT and PatchMerger weights are loaded on this engine.
    pub fn has_vision(&self) -> bool {
        self.weights.vision.is_some()
    }

    /// Vision encoder configuration when loaded.
    pub fn vision_config(&self) -> Option<&Qwen4VisionConfig> {
        if self.has_vision() {
            self.config.vision.as_ref()
        } else {
            None
        }
    }

    /// Create a fresh hybrid cache with capacity `max_seq_len` (`<= config.max_context`).
    pub fn new_cache(&self, max_seq_len: usize) -> Result<Qwen4HybridCache> {
        if max_seq_len == 0 || max_seq_len > self.config.max_context {
            return Err(XlogError::Compilation(format!(
                "cache max_seq_len {max_seq_len} out of range 1..={}",
                self.config.max_context
            )));
        }
        Ok(Qwen4HybridCache::new(max_seq_len))
    }

    /// Stateless full-prefix forward pass producing `[1, vocab_size]` FP32 logits and
    /// `[1, hidden_size]` FP32 `last_hidden_state` at `prediction_position`.
    pub fn forward_text(
        &self,
        token_ids: &[u32],
        prediction_position: usize,
    ) -> Result<Qwen4ForwardOutput> {
        if token_ids.is_empty() || token_ids.len() > self.config.max_context {
            return Err(XlogError::Compilation(format!(
                "token_ids length {} out of range 1..={}",
                token_ids.len(),
                self.config.max_context
            )));
        }
        let mut cache = Qwen4HybridCache::new(token_ids.len());
        let schedule = Qwen4LoopSchedule::single_pass(self.config.num_hidden_layers);
        self.forward_text_with_cache(token_ids, prediction_position, &mut cache, &schedule)
    }

    /// Stateful forward pass using `cache` (indexed by `(layer_idx, loop_pass)`) and `schedule`.
    pub fn forward_text_with_cache(
        &self,
        token_ids: &[u32],
        prediction_position: usize,
        cache: &mut Qwen4HybridCache,
        schedule: &Qwen4LoopSchedule,
    ) -> Result<Qwen4ForwardOutput> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(XlogError::Compilation("token_ids must be non-empty".into()));
        }
        if prediction_position >= seq_len {
            return Err(XlogError::Compilation(format!(
                "prediction_position {prediction_position} out of range 0..{seq_len}"
            )));
        }
        let past_len = cache.seen_tokens;
        if past_len + seq_len > cache.max_seq_len || past_len + seq_len > self.config.max_context {
            return Err(XlogError::Compilation(format!(
                "sequence length {} exceeds cache/context bound {}",
                past_len + seq_len,
                cache.max_seq_len.min(self.config.max_context)
            )));
        }
        if token_ids
            .iter()
            .any(|&id| (id as usize) >= self.config.vocab_size)
        {
            return Err(XlogError::Compilation(
                "token ID exceeds Qwen4 vocabulary size".into(),
            ));
        }

        // Standard 1D text positions broadcast to [3, seq_len], shifted by any multimodal rope_delta.
        let mut pos_ids_3xs = Vec::with_capacity(3 * seq_len);
        for _axis in 0..3 {
            for t in 0..seq_len {
                pos_ids_3xs.push((past_len + t) as i32 + cache.rope_delta);
            }
        }
        let (embeds, embed_upload) = self
            .executor
            .qwen4_embedding_bf16_async(&self.weights.embed_tokens, token_ids)?;
        self.forward_embeds_internal(
            embeds,
            vec![embed_upload],
            token_ids,
            &pos_ids_3xs,
            prediction_position,
            cache,
            schedule,
            None,
        )
    }

    /// Stateless multimodal forward pass combining patchified image/video inputs (`pixel_values`,
    /// `grid_thw`) and text `token_ids` with 3D M-RoPE and optional explicit `image_token_spans`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_multimodal(
        &self,
        token_ids: &[u32],
        pixel_values: Qwen4PixelValues<'_>,
        grid_thw: &[[usize; 3]],
        image_token_spans: Option<&[(usize, usize)]>,
        prediction_position: usize,
    ) -> Result<Qwen4ForwardOutput> {
        if token_ids.is_empty() || token_ids.len() > self.config.max_context {
            return Err(XlogError::Compilation(format!(
                "token_ids length {} out of range 1..={}",
                token_ids.len(),
                self.config.max_context
            )));
        }
        let mut cache = Qwen4HybridCache::new(token_ids.len());
        let schedule = Qwen4LoopSchedule::single_pass(self.config.num_hidden_layers);
        self.forward_multimodal_with_cache(
            token_ids,
            pixel_values,
            grid_thw,
            image_token_spans,
            prediction_position,
            &mut cache,
            &schedule,
        )
    }

    /// Stateful multimodal forward pass into `cache`, computing 3D M-RoPE positions and storing
    /// `cache.rope_delta` for subsequent text-only autoregressive decode steps.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_multimodal_with_cache(
        &self,
        token_ids: &[u32],
        pixel_values: Qwen4PixelValues<'_>,
        grid_thw: &[[usize; 3]],
        image_token_spans: Option<&[(usize, usize)]>,
        prediction_position: usize,
        cache: &mut Qwen4HybridCache,
        schedule: &Qwen4LoopSchedule,
    ) -> Result<Qwen4ForwardOutput> {
        let (vis_cfg, vis_weights) =
            match (self.config.vision.as_ref(), self.weights.vision.as_ref()) {
                (Some(cfg), Some(w)) => (cfg, w),
                _ => {
                    return Err(XlogError::Compilation(
                        "multimodal forward requires a checkpoint with loaded Qwen4 vision weights"
                            .into(),
                    ))
                }
            };
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(XlogError::Compilation("token_ids must be non-empty".into()));
        }
        if prediction_position >= seq_len {
            return Err(XlogError::Compilation(format!(
                "prediction_position {prediction_position} out of range 0..{seq_len}"
            )));
        }
        let past_len = cache.seen_tokens;
        if past_len + seq_len > cache.max_seq_len || past_len + seq_len > self.config.max_context {
            return Err(XlogError::Compilation(format!(
                "sequence length {} exceeds cache/context bound {}",
                past_len + seq_len,
                cache.max_seq_len.min(self.config.max_context)
            )));
        }
        if token_ids
            .iter()
            .any(|&id| (id as usize) >= self.config.vocab_size)
        {
            return Err(XlogError::Compilation(
                "token ID exceeds Qwen4 vocabulary size".into(),
            ));
        }

        let (mut pos_ids_3xs, dst_positions, chunk_rope_delta) =
            compute_multimodal_3d_position_ids(
                token_ids,
                self.config.image_token_id,
                image_token_spans,
                grid_thw,
                vis_cfg.spatial_merge_size,
            )?;
        // Shift 3D positions when appending a multimodal chunk after existing cached tokens.
        let base_pos = past_len as i32 + cache.rope_delta;
        if base_pos != 0 {
            for p in &mut pos_ids_3xs {
                *p += base_pos;
            }
        }
        cache.rope_delta += chunk_rope_delta;

        let vision_embeds = vision::run_vision_encoder(
            &self.executor,
            vis_cfg,
            vis_weights,
            pixel_values,
            grid_thw,
        )?;
        let (embeds, embed_upload) = self
            .executor
            .qwen4_embedding_bf16_async(&self.weights.embed_tokens, token_ids)?;
        self.executor
            .qwen4_scatter_vision_embeds_bf16(&vision_embeds, &dst_positions, &embeds)?;

        self.forward_embeds_internal(
            embeds,
            vec![embed_upload],
            token_ids,
            &pos_ids_3xs,
            prediction_position,
            cache,
            schedule,
            None,
        )
    }

    fn preload_ple_batch(
        &self,
        token_ids: &[u32],
        schedule: &Qwen4LoopSchedule,
        cache: &Qwen4HybridCache,
        pending_uploads: &mut Vec<RetainedHostUpload>,
    ) -> Result<PreloadedPleBatch> {
        let c = &self.config;
        let exec = &self.executor;
        let seq_len = token_ids.len();
        let ngram_heads = c.ngram_heads();
        let head_dim = c.head_dim_per_ngram();
        let mut ple_layers: Vec<usize> = Vec::new();
        for &(layer_idx, loop_pass) in &schedule.steps {
            if loop_pass == 0
                && self
                    .weights
                    .layers
                    .get(layer_idx)
                    .is_some_and(|l| l.ple.is_some())
            {
                ple_layers.push(layer_idx);
            }
        }
        if ple_layers.is_empty() {
            return Ok(PreloadedPleBatch::Empty);
        }
        let first_ple = self.weights.layers[ple_layers[0]]
            .ple
            .as_ref()
            .expect("ple present");
        match &first_ple.storage {
            PleShardStorage::Host { .. } => {
                let row_bytes = head_dim * 2;
                let layer_bytes = seq_len * ngram_heads * row_bytes;
                let mut gathered = vec![0u8; ple_layers.len() * layer_bytes];
                let mut layer_offsets = BTreeMap::new();
                for (slot_idx, &layer_idx) in ple_layers.iter().enumerate() {
                    let ple = self.weights.layers[layer_idx]
                        .ple
                        .as_ref()
                        .expect("ple present");
                    let prev_ctx = cache
                        .ple
                        .get(&(layer_idx, 0))
                        .map(|st| st.prev_token_ids.as_slice());
                    let (row_ids, new_ctx) = compute_ple_ngram_row_ids(
                        token_ids,
                        prev_ctx,
                        c.eos_token_id,
                        c.ngram_size,
                        c.heads_per_ngram,
                        &ple.layer_multipliers,
                        &ple.head_vocab_sizes,
                        &ple.head_offsets,
                    );
                    let PleShardStorage::Host { shards, shard_rows } = &ple.storage else {
                        return Err(XlogError::Kernel(
                            "mixed PLE storage modes across layers are unsupported".into(),
                        ));
                    };
                    let base = slot_idx * layer_bytes;
                    for (slot, &global_row) in row_ids.iter().enumerate() {
                        let shard_idx = (global_row / *shard_rows) as usize;
                        let local_row = (global_row % *shard_rows) as usize;
                        let shard = shards.get(shard_idx).ok_or_else(|| {
                            XlogError::Kernel(format!(
                                "PLE host shard index {shard_idx} out of bounds for row {global_row}"
                            ))
                        })?;
                        let src_off = local_row * row_bytes;
                        let dst_off = base + slot * row_bytes;
                        gathered[dst_off..dst_off + row_bytes]
                            .copy_from_slice(&shard[src_off..src_off + row_bytes]);
                    }
                    layer_offsets.insert(layer_idx, (slot_idx * seq_len, new_ctx));
                }
                let (embeddings, upload) = exec.upload_bf16_matrix_async(
                    ple_layers.len() * seq_len,
                    c.ple_embed_dim,
                    &gathered,
                )?;
                pending_uploads.push(upload);
                Ok(PreloadedPleBatch::Host {
                    embeddings,
                    layer_offsets,
                })
            }
            PleShardStorage::Device { .. } => {
                let ids_per_layer = seq_len * ngram_heads;
                let mut all_row_ids = Vec::with_capacity(ple_layers.len() * ids_per_layer);
                let mut layer_offsets = BTreeMap::new();
                for &layer_idx in &ple_layers {
                    let ple = self.weights.layers[layer_idx]
                        .ple
                        .as_ref()
                        .expect("ple present");
                    let prev_ctx = cache
                        .ple
                        .get(&(layer_idx, 0))
                        .map(|st| st.prev_token_ids.as_slice());
                    let (row_ids, new_ctx) = compute_ple_ngram_row_ids(
                        token_ids,
                        prev_ctx,
                        c.eos_token_id,
                        c.ngram_size,
                        c.heads_per_ngram,
                        &ple.layer_multipliers,
                        &ple.head_vocab_sizes,
                        &ple.head_offsets,
                    );
                    let offset = all_row_ids.len();
                    all_row_ids.extend_from_slice(&row_ids);
                    layer_offsets.insert(layer_idx, (offset, new_ctx));
                }
                let (row_ids_dev, upload) = exec.upload_u64_slice_async(&all_row_ids)?;
                pending_uploads.push(upload);
                Ok(PreloadedPleBatch::Device {
                    row_ids_dev,
                    layer_offsets,
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_embeds_internal(
        &self,
        embeds: NativeTensor,
        mut pending_uploads: Vec<RetainedHostUpload>,
        token_ids: &[u32],
        pos_ids_3xs_host: &[i32],
        prediction_position: usize,
        cache: &mut Qwen4HybridCache,
        schedule: &Qwen4LoopSchedule,
        mut top_tap: Option<&mut Option<TopBlockTap>>,
    ) -> Result<Qwen4ForwardOutput> {
        let seq_len = token_ids.len();
        if pos_ids_3xs_host.len() != 3 * seq_len {
            return Err(XlogError::Compilation(
                "pos_ids_3xs length must equal 3 * seq_len".into(),
            ));
        }
        let c = &self.config;
        let exec = &self.executor;
        let (pos_ids_dev, pos_upload) = exec.upload_i32_slice_async(pos_ids_3xs_host)?;
        pending_uploads.push(pos_upload);
        let ple_batch = self.preload_ple_batch(token_ids, schedule, cache, &mut pending_uploads)?;

        let mut hidden = exec.qwen4_repeat_streams_bf16(&embeds, c.hc_count)?;
        let top_layer_idx = c.num_hidden_layers - 1;
        let mut captured_top_mlp: Option<(NativeTensor, NativeTensor, NativeTensor)> = None;

        for &(layer_idx, loop_pass) in &schedule.steps {
            let layer = self.weights.layers.get(layer_idx).ok_or_else(|| {
                XlogError::Compilation(format!("loop schedule layer_idx {layer_idx} out of range"))
            })?;
            let cache_key = (layer_idx, loop_pass);

            if let Some(ple) = &layer.ple {
                if loop_pass == 0 {
                    let ple_out =
                        self.run_ple(ple, &hidden, seq_len, cache_key, cache, &ple_batch)?;
                    hidden = exec.qwen4_add_bf16(&hidden, &ple_out)?;
                }
            }

            // Attention hyper-connection + mixer.
            let (attn_in, attn_inject) = self.run_gated_residual(&layer.attn_hc, &hidden)?;
            let attn_out = match &layer.attn {
                LayerAttnWeights::Linear(lin) => {
                    self.run_linear_attn(lin, &attn_in, cache_key, cache)?
                }
                LayerAttnWeights::Full(full) => {
                    self.run_full_attn(full, &attn_in, &pos_ids_dev, cache_key, cache)?
                }
            };
            hidden = exec.qwen4_hc_inject_add_bf16(
                &hidden,
                &attn_out,
                attn_inject
                    .as_ref()
                    .expect("layer hyper-connection requires block_inject"),
                c.hc_count,
            )?;

            // MLP hyper-connection + Sparse MoE + gated shared expert.
            let (mlp_in, mlp_inject) = self.run_gated_residual(&layer.mlp_hc, &hidden)?;
            let mlp_inject_ref = mlp_inject
                .as_ref()
                .expect("layer hyper-connection requires block_inject");
            let shared_down_override = self
                .trainable
                .as_ref()
                .filter(|tr| tr.layer_idx == layer_idx)
                .map(|tr| &tr.weight_override);
            let want_capture = top_tap.is_some() && layer_idx == top_layer_idx && loop_pass == 0;
            let (mlp_out, sh_gate_opt, sh_mid_opt) = self.run_sparse_moe(
                &layer.mlp,
                &mlp_in,
                shared_down_override,
                want_capture.then_some(prediction_position),
            )?;
            if let (Some(sh_gate_row), Some(sh_mid_row)) = (sh_gate_opt, sh_mid_opt) {
                let inj_row = exec.qwen4_select_row_bf16(mlp_inject_ref, prediction_position)?;
                captured_top_mlp = Some((inj_row, sh_gate_row, sh_mid_row));
            }
            hidden =
                exec.qwen4_hc_inject_add_bf16(&hidden, &mlp_out, mlp_inject_ref, c.hc_count)?;
        }

        cache.seen_tokens += seq_len;

        // Final hyper-connection mixer reduces [seq_len, hc_count * hidden_size] -> [seq_len, hidden_size].
        let (last_hidden_bf16, final_tap_rows) = if top_tap.is_some() {
            let h_post_mlp_row = exec.qwen4_select_row_bf16(&hidden, prediction_position)?;
            let fm = &self.weights.final_mixer;
            let normed_row = exec.qwen4_rms_norm_one_plus_bf16(
                &h_post_mlp_row,
                &fm.hc_norm,
                c.hidden_size,
                c.rms_norm_eps,
            )?;
            let down_row = exec.qwen4_linear_bf16(&normed_row, &fm.mix_down)?;
            let act_row = exec.qwen4_hc_silu_scale_bf16(&down_row, c.hc_count)?;
            let mix_logits_row = exec.qwen4_linear_bf16(&act_row, &fm.mix_up)?;
            let last_hidden_bf16 = exec.qwen4_hc_mix_streams_bf16(
                &normed_row,
                &mix_logits_row,
                c.hidden_size,
                c.hc_count,
            )?;
            (
                last_hidden_bf16,
                Some((h_post_mlp_row, normed_row, down_row, mix_logits_row)),
            )
        } else {
            let (final_seq, _) = self.run_gated_residual(&self.weights.final_mixer, &hidden)?;
            (
                exec.qwen4_select_row_bf16(&final_seq, prediction_position)?,
                None,
            )
        };
        if let (
            Some(slot),
            Some((mlp_inject_row, shared_gate_logit_row, shared_mid_row)),
            Some((h_post_mlp_row, final_normed_row, final_down_row, final_mix_logits_row)),
        ) = (top_tap.as_deref_mut(), captured_top_mlp, final_tap_rows)
        {
            *slot = Some(TopBlockTap {
                mlp_inject_row,
                shared_gate_logit_row,
                shared_mid_row,
                h_post_mlp_row,
                final_normed_row,
                final_down_row,
                final_mix_logits_row,
            });
        }
        let nonfinite_flag = exec.allocate_zero_u32_flag()?;
        let last_hidden_state =
            exec.qwen4_bf16_to_f32_flagged(&last_hidden_bf16, &nonfinite_flag)?;
        let logits_bf16 = exec.qwen4_linear_bf16(&last_hidden_bf16, &self.weights.lm_head)?;
        let logits = exec.qwen4_bf16_to_f32_flagged(&logits_bf16, &nonfinite_flag)?;

        Ok(Qwen4ForwardOutput {
            logits,
            last_hidden_state,
            prediction_position,
            nonfinite_flag,
            pending_uploads,
        })
    }

    fn run_gated_residual(
        &self,
        w: &GatedResidualWeights,
        hyper_input: &NativeTensor,
    ) -> Result<(NativeTensor, Option<NativeTensor>)> {
        let c = &self.config;
        let exec = &self.executor;
        let normed = exec.qwen4_rms_norm_one_plus_bf16(
            hyper_input,
            &w.hc_norm,
            c.hidden_size,
            c.rms_norm_eps,
        )?;
        let (down, inject) = if w.has_block_inject {
            let combined = exec.qwen4_linear_bf16(&normed, &w.mix_down)?;
            let (d, inj) = exec.qwen4_split_last_dim_bf16(&combined, c.hc_lowrank, c.hc_count)?;
            (d, Some(inj))
        } else {
            (exec.qwen4_linear_bf16(&normed, &w.mix_down)?, None)
        };
        let act = exec.qwen4_hc_silu_scale_bf16(&down, c.hc_count)?;
        let mix_logits = exec.qwen4_linear_bf16(&act, &w.mix_up)?;
        let mixed =
            exec.qwen4_hc_mix_streams_bf16(&normed, &mix_logits, c.hidden_size, c.hc_count)?;
        Ok((mixed, inject))
    }

    fn run_ple(
        &self,
        ple: &PleWeights,
        hidden_states: &NativeTensor,
        seq_len: usize,
        cache_key: (usize, usize),
        cache: &mut Qwen4HybridCache,
        ple_batch: &PreloadedPleBatch,
    ) -> Result<NativeTensor> {
        let c = &self.config;
        let exec = &self.executor;
        let ngram_heads = c.ngram_heads();
        let head_dim = c.head_dim_per_ngram();

        let (embeddings, new_ctx) = match (&ple.storage, ple_batch) {
            (
                PleShardStorage::Host { .. },
                PreloadedPleBatch::Host {
                    embeddings,
                    layer_offsets,
                },
            ) => {
                let (row_start, ctx) = layer_offsets.get(&cache_key.0).ok_or_else(|| {
                    XlogError::Kernel(format!(
                        "missing preloaded host PLE slice for layer {}",
                        cache_key.0
                    ))
                })?;
                (embeddings.slice_rows(*row_start, seq_len)?, ctx.clone())
            }
            (
                PleShardStorage::Device {
                    shards,
                    shard_ptrs,
                    shard_rows,
                },
                PreloadedPleBatch::Device {
                    row_ids_dev,
                    layer_offsets,
                },
            ) => {
                let (id_offset, ctx) = layer_offsets.get(&cache_key.0).ok_or_else(|| {
                    XlogError::Kernel(format!(
                        "missing preloaded device PLE row_ids for layer {}",
                        cache_key.0
                    ))
                })?;
                let gathered = exec.qwen4_ple_gather_device_preloaded_bf16(
                    row_ids_dev,
                    *id_offset,
                    shards,
                    shard_ptrs,
                    seq_len,
                    ngram_heads,
                    head_dim,
                    *shard_rows,
                )?;
                (gathered, ctx.clone())
            }
            _ => {
                return Err(XlogError::Kernel(
                    "preloaded PLE batch does not match layer PLE storage mode".into(),
                ));
            }
        };

        let kv_proj = exec.qwen4_linear_bf16(&embeddings, &ple.key_value_proj)?;
        let (key_proj, value) =
            exec.qwen4_split_last_dim_bf16(&kv_proj, c.hc_hidden_size(), c.hidden_size)?;
        let key_normed = exec.qwen4_rms_norm_one_plus_bf16(
            &key_proj,
            &ple.norm_key,
            c.hidden_size,
            c.rms_norm_eps,
        )?;
        let query_normed = exec.qwen4_rms_norm_one_plus_bf16(
            hidden_states,
            &ple.norm_query,
            c.hidden_size,
            c.rms_norm_eps,
        )?;
        let gated_value =
            exec.qwen4_ple_gate_bf16(&key_normed, &query_normed, &value, c.hc_count)?;
        let gated_normed = exec.qwen4_rms_norm_one_plus_bf16(
            &gated_value,
            &ple.norm_conv,
            c.hidden_size,
            c.rms_norm_eps,
        )?;

        let state_len = c.ple_short_conv_state_len();
        let prev_conv = cache
            .ple
            .get(&cache_key)
            .and_then(|st| st.short_conv_state.as_ref());
        let (conv_out, next_conv) = exec.qwen4_causal_conv1d_silu_bf16(
            &gated_normed,
            prev_conv,
            &ple.conv1d,
            c.ple_conv_kernel_size,
            c.ngram_size,
            state_len,
        )?;
        cache.ple.insert(
            cache_key,
            Qwen4PleState {
                prev_token_ids: new_ctx,
                short_conv_state: next_conv,
            },
        );
        exec.qwen4_add_bf16(&gated_value, &conv_out)
    }

    fn run_linear_attn(
        &self,
        lin: &loader::LinearAttnWeights,
        hidden_states: &NativeTensor,
        cache_key: (usize, usize),
        cache: &mut Qwen4HybridCache,
    ) -> Result<NativeTensor> {
        let c = &self.config;
        let exec = &self.executor;

        let proj = exec.qwen4_linear_bf16(hidden_states, &lin.in_proj_qkvzba)?;
        let (mixed_qkv_pre, z, b, a) = exec.qwen4_split4_last_dim_bf16(
            &proj,
            c.linear_conv_dim(),
            c.linear_value_dim(),
            c.linear_num_value_heads,
            c.linear_num_value_heads,
        )?;

        let state_entry = match cache.linear_attn.entry(cache_key) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => {
                let rec = exec.allocate_zero_f32(
                    c.linear_num_value_heads * c.linear_key_head_dim,
                    c.linear_value_head_dim,
                )?;
                entry.insert(Qwen4LinearAttnState {
                    conv_state: None,
                    recurrent_state: rec,
                })
            }
        };

        let conv_state_len = c.linear_conv_kernel_dim.saturating_sub(1);
        let (mixed_qkv, next_conv) = exec.qwen4_causal_conv1d_silu_bf16(
            &mixed_qkv_pre,
            state_entry.conv_state.as_ref(),
            &lin.conv1d,
            c.linear_conv_kernel_dim,
            1,
            conv_state_len,
        )?;
        state_entry.conv_state = next_conv;

        let (g_decay, beta) =
            exec.qwen4_deltanet_prep_decay_beta_f32(&a, &b, &lin.a_log, &lin.dt_bias)?;
        let core_attn = exec.qwen4_deltanet_recurrent_bf16(
            &mixed_qkv,
            &g_decay,
            &beta,
            &state_entry.recurrent_state,
            c.linear_num_key_heads,
            c.linear_num_value_heads,
            c.linear_key_head_dim,
            c.linear_value_head_dim,
        )?;

        let normed = exec.qwen4_rms_norm_gated_bf16(
            &core_attn,
            &z,
            &lin.norm,
            c.rms_norm_eps,
            c.output_gate_use_sigmoid,
        )?;
        exec.qwen4_linear_bf16(&normed, &lin.out_proj)
    }

    fn run_full_attn(
        &self,
        full: &loader::FullAttnWeights,
        hidden_states: &NativeTensor,
        pos_ids_dev: &xlog_cuda::memory::TrackedCudaSlice<i32>,
        cache_key: (usize, usize),
        cache: &mut Qwen4HybridCache,
    ) -> Result<NativeTensor> {
        let c = &self.config;
        let exec = &self.executor;
        let seq_len = hidden_states.shape().rows;

        let q_dim = c.num_attention_heads * c.head_dim;
        let kv_dim = c.num_key_value_heads * c.head_dim;
        let idx_q_width = c.indexer_n_heads * c.indexer_head_dim;
        let idx_k_width = c.indexer_kv_heads * c.indexer_head_dim;
        let qkv_idx = exec.qwen4_linear_bf16(hidden_states, &full.qkv_idx_proj)?;
        let (q_gate, k_raw, v_new, idx_qk) = exec.qwen4_split4_last_dim_bf16(
            &qkv_idx,
            q_dim * 2,
            kv_dim,
            kv_dim,
            idx_q_width + idx_k_width,
        )?;
        let (q_raw, gate) =
            exec.qwen4_split_q_gate_bf16(&q_gate, c.num_attention_heads, c.head_dim)?;

        let q_normed =
            exec.qwen4_rms_norm_one_plus_bf16(&q_raw, &full.q_norm, c.head_dim, c.rms_norm_eps)?;
        let k_normed =
            exec.qwen4_rms_norm_one_plus_bf16(&k_raw, &full.k_norm, c.head_dim, c.rms_norm_eps)?;

        let q_rot = exec.qwen4_partial_mrope_bf16(
            &q_normed,
            pos_ids_dev,
            c.num_attention_heads,
            c.head_dim,
            c.rotary_dim,
            c.mrope_section,
            c.rope_theta,
        )?;
        let k_rot = exec.qwen4_partial_mrope_bf16(
            &k_normed,
            pos_ids_dev,
            c.num_key_value_heads,
            c.head_dim,
            c.rotary_dim,
            c.mrope_section,
            c.rope_theta,
        )?;

        let max_seq = cache.max_seq_len;
        let kv_width = c.num_key_value_heads * c.head_dim;
        let max_groups = max_seq.div_ceil(c.indexer_compress_ratio).max(1);
        let state = match cache.full_attn.entry(cache_key) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => {
                let k_cache = exec.allocate_parameter(max_seq, kv_width)?;
                let v_cache = exec.allocate_parameter(max_seq, kv_width)?;
                let compressed_k_cache = exec.allocate_parameter(max_groups, c.indexer_head_dim)?;
                let tail_k =
                    exec.allocate_zero_bf16(c.indexer_compress_ratio, c.indexer_head_dim)?;
                let tail_pos = exec.allocate_zero_i32(3 * c.indexer_compress_ratio)?;
                entry.insert(Qwen4FullAttnState {
                    k_cache,
                    v_cache,
                    compressed_k_cache,
                    tail_k,
                    tail_pos,
                    tail_len: 0,
                    num_compressed_groups: 0,
                    seq_len: 0,
                })
            }
        };

        let past_len = state.seq_len;
        exec.qwen4_append_kv_cache_bf16(&k_rot, &state.k_cache, past_len)?;
        exec.qwen4_append_kv_cache_bf16(&v_new, &state.v_cache, past_len)?;
        state.seq_len += seq_len;

        // QSA Indexer key compression (always maintained in cache for seamless long-context decode).
        let (idx_q_raw, idx_k_raw) =
            exec.qwen4_split_last_dim_bf16(&idx_qk, idx_q_width, idx_k_width)?;

        let (compressed_pair, new_tail_k, new_tail_pos, new_tail_len) = exec
            .qwen4_qsa_compress_groups_bf16(
                &idx_k_raw,
                pos_ids_dev,
                &state.tail_k,
                &state.tail_pos,
                state.tail_len,
                c.indexer_compress_ratio,
            )?;
        state.tail_k = new_tail_k;
        state.tail_pos = new_tail_pos;
        state.tail_len = new_tail_len;

        if let Some((comp_raw, group_pos_dev)) = compressed_pair {
            let comp_normed = exec.qwen4_rms_norm_one_plus_bf16(
                &comp_raw,
                &full.indexer_k_norm,
                c.indexer_head_dim,
                c.rms_norm_eps,
            )?;
            let comp_rot = exec.qwen4_partial_mrope_bf16(
                &comp_normed,
                &group_pos_dev,
                1,
                c.indexer_head_dim,
                c.rotary_dim,
                c.mrope_section,
                c.rope_theta,
            )?;
            let new_groups = comp_rot.shape().rows;
            exec.qwen4_append_kv_cache_bf16(
                &comp_rot,
                &state.compressed_k_cache,
                state.num_compressed_groups,
            )?;
            state.num_compressed_groups += new_groups;
        }

        // Only run top-k group selection when total sequence exceeds the QSA token budget;
        // for total_len <= indexer_budget, every causal position is selected identically.
        let total_len = past_len + seq_len;
        let max_selected = c.indexer_budget + c.indexer_compress_ratio.saturating_sub(1);
        let topk_indices = if total_len > c.indexer_budget {
            let idx_q_normed = exec.qwen4_rms_norm_one_plus_bf16(
                &idx_q_raw,
                &full.indexer_q_norm,
                c.indexer_head_dim,
                c.rms_norm_eps,
            )?;
            let idx_q_rot = exec.qwen4_partial_mrope_bf16(
                &idx_q_normed,
                pos_ids_dev,
                c.indexer_n_heads,
                c.indexer_head_dim,
                c.rotary_dim,
                c.mrope_section,
                c.rope_theta,
            )?;
            Some(exec.qwen4_qsa_select_topk_i32(
                &idx_q_rot,
                &state.compressed_k_cache,
                seq_len,
                past_len,
                state.num_compressed_groups,
                c.indexer_n_heads,
                c.indexer_head_dim,
                c.indexer_compress_ratio,
                c.indexer_budget,
            )?)
        } else {
            None
        };

        let attn_gated = exec.qwen4_qsa_attention_bf16(
            &q_rot,
            &state.k_cache,
            &state.v_cache,
            &gate,
            topk_indices.as_ref(),
            past_len,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            max_selected,
        )?;
        exec.qwen4_linear_bf16(&attn_gated, &full.o_proj)
    }

    fn run_sparse_moe(
        &self,
        mlp: &SparseMoeWeights,
        hidden_states: &NativeTensor,
        shared_down_override: Option<&NativeTensor>,
        capture_row: Option<usize>,
    ) -> Result<(NativeTensor, Option<NativeTensor>, Option<NativeTensor>)> {
        let c = &self.config;
        let exec = &self.executor;
        let seq_len = hidden_states.shape().rows;

        // Fused projection for router + shared expert (gate, up, expert_gate); shared_down stays separate.
        let router_shared = exec.qwen4_linear_bf16(hidden_states, &mlp.router_shared_proj)?;
        let (router_logits, sh_gate, sh_up, shared_gate_logit) = exec.qwen4_split4_last_dim_bf16(
            &router_shared,
            c.num_experts,
            c.shared_expert_intermediate_size,
            c.shared_expert_intermediate_size,
            1,
        )?;
        let sh_mid = exec.qwen4_silu_gate_bf16(&sh_gate, &sh_up)?;
        let down_weight = shared_down_override.unwrap_or(&mlp.shared_down_proj);
        let shared_out = exec.qwen4_linear_bf16(&sh_mid, down_weight)?;

        // Sparse routed experts branch:
        // - For single-token decode (seq_len == 1, top_k <= 64): zero-sync GPU-resident GEMV + SwiGLU
        //   + deterministic ascending-expert reduction fused with shared-expert sigmoid add.
        // - For multi-token prefill (seq_len > 1): grouped cuBLAS Tensor Core path.
        let combined = if seq_len == 1 && c.num_experts_per_tok <= 64 {
            let (topk_indices_dev, topk_weights_dev) = exec.qwen4_moe_topk_router_device(
                &router_logits,
                c.num_experts_per_tok,
                c.norm_topk_prob,
            )?;
            exec.qwen4_moe_decode_sparse_shared_bf16(
                hidden_states,
                &mlp.experts_gate_up,
                &mlp.experts_down,
                &topk_indices_dev,
                &topk_weights_dev,
                &shared_out,
                &shared_gate_logit,
                c.num_experts,
                c.moe_intermediate_size,
                c.num_experts_per_tok,
            )?
        } else {
            let routing = exec.qwen4_moe_topk_router(
                &router_logits,
                c.num_experts_per_tok,
                c.norm_topk_prob,
            )?;

            let mut expert_tokens: Vec<Vec<u32>> = vec![Vec::new(); c.num_experts];
            let mut expert_weights: Vec<Vec<f32>> = vec![Vec::new(); c.num_experts];
            for t in 0..seq_len {
                let base = t * c.num_experts_per_tok;
                for k in 0..c.num_experts_per_tok {
                    let e = routing.topk_indices[base + k] as usize;
                    let w = routing.topk_weights[base + k];
                    if e < c.num_experts {
                        expert_tokens[e].push(t as u32);
                        expert_weights[e].push(w);
                    }
                }
            }

            let moe_accum = exec.allocate_zero_bf16(seq_len, c.hidden_size)?;
            let gate_up_rows = 2 * c.moe_intermediate_size;
            for expert_idx in 0..c.num_experts {
                let toks = &expert_tokens[expert_idx];
                if toks.is_empty() {
                    continue;
                }
                let gathered = exec.qwen4_gather_rows_bf16(hidden_states, toks)?;
                let gate_up = exec.qwen4_linear_bf16_slice(
                    &gathered,
                    &mlp.experts_gate_up,
                    expert_idx,
                    gate_up_rows,
                )?;
                let swiglu = exec.qwen4_swiglu_split_bf16(&gate_up)?;
                let down = exec.qwen4_linear_bf16_slice(
                    &swiglu,
                    &mlp.experts_down,
                    expert_idx,
                    c.hidden_size,
                )?;
                exec.qwen4_scatter_weighted_add_bf16(
                    &down,
                    toks,
                    &expert_weights[expert_idx],
                    &moe_accum,
                )?;
            }

            exec.qwen4_shared_expert_gate_add_bf16(&moe_accum, &shared_out, &shared_gate_logit)?
        };
        let (cap_gate, cap_mid) = if let Some(pos) = capture_row {
            (
                Some(exec.qwen4_select_row_bf16(&shared_gate_logit, pos)?),
                Some(exec.qwen4_select_row_bf16(&sh_mid, pos)?),
            )
        } else {
            (None, None)
        };
        Ok((combined, cap_gate, cap_mid))
    }
}
