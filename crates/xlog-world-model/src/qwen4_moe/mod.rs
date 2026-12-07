//! Native BF16 inference engine for Qwen4 hybrid DeltaNet + QSA + Sparse MoE + PLE models.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use xlog_core::{MemoryBudget, Result, XlogError};
use xlog_cuda::tensor::{
    NativeTensor, Qwen4FullAttnState, Qwen4LinearAttnState, Qwen4PleState, TensorExecutor,
};
use xlog_cuda::CudaProviderBuilder;

pub mod config;
pub(crate) mod loader;
#[cfg(test)]
mod reference_cpu;
pub mod vision;

pub use config::{
    build_ple_head_tables, build_ple_layer_multipliers, compute_ple_ngram_row_ids, PleStorageMode,
    Qwen4LayerKind, Qwen4TextConfig, Qwen4VisionConfig,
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
}

/// Native BF16 Qwen4 MoE text engine sharing XLOG's canonical `TensorExecutor`.
pub struct Qwen4MoeEngine {
    executor: Arc<TensorExecutor>,
    config: Qwen4TextConfig,
    weights: Arc<Qwen4ModelWeights>,
    checkpoint_identity: [u8; 32],
    ple_storage: PleStorageMode,
    device: usize,
    vram_weight_bytes: u64,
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
        Ok(Self {
            executor,
            config,
            weights: Arc::new(weights),
            checkpoint_identity,
            ple_storage,
            device,
            vram_weight_bytes,
        })
    }

    /// Cheap shallow clone sharing all immutable GPU and host weights.
    pub fn fork_shared(&self) -> Self {
        Self {
            executor: Arc::clone(&self.executor),
            config: self.config.clone(),
            weights: Arc::clone(&self.weights),
            checkpoint_identity: self.checkpoint_identity,
            ple_storage: self.ple_storage,
            device: self.device,
            vram_weight_bytes: self.vram_weight_bytes,
        }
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
        let embeds = self
            .executor
            .qwen4_embedding_bf16(&self.weights.embed_tokens, token_ids)?;
        self.forward_embeds_internal(
            embeds,
            token_ids,
            &pos_ids_3xs,
            prediction_position,
            cache,
            schedule,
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
        let embeds = self
            .executor
            .qwen4_embedding_bf16(&self.weights.embed_tokens, token_ids)?;
        self.executor
            .qwen4_scatter_vision_embeds_bf16(&vision_embeds, &dst_positions, &embeds)?;

        self.forward_embeds_internal(
            embeds,
            token_ids,
            &pos_ids_3xs,
            prediction_position,
            cache,
            schedule,
        )
    }

    fn forward_embeds_internal(
        &self,
        embeds: NativeTensor,
        token_ids: &[u32],
        pos_ids_3xs_host: &[i32],
        prediction_position: usize,
        cache: &mut Qwen4HybridCache,
        schedule: &Qwen4LoopSchedule,
    ) -> Result<Qwen4ForwardOutput> {
        let seq_len = token_ids.len();
        if pos_ids_3xs_host.len() != 3 * seq_len {
            return Err(XlogError::Compilation(
                "pos_ids_3xs length must equal 3 * seq_len".into(),
            ));
        }
        let c = &self.config;
        let exec = &self.executor;
        let pos_ids_dev = exec.upload_i32_slice(pos_ids_3xs_host)?;

        let mut hidden = exec.qwen4_repeat_streams_bf16(&embeds, c.hc_count)?;

        for &(layer_idx, loop_pass) in &schedule.steps {
            let layer = self.weights.layers.get(layer_idx).ok_or_else(|| {
                XlogError::Compilation(format!("loop schedule layer_idx {layer_idx} out of range"))
            })?;
            let cache_key = (layer_idx, loop_pass);

            if let Some(ple) = &layer.ple {
                if loop_pass == 0 {
                    let ple_out = self.run_ple(ple, &hidden, token_ids, cache_key, cache)?;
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
            let mlp_out = self.run_sparse_moe(&layer.mlp, &mlp_in)?;
            hidden = exec.qwen4_hc_inject_add_bf16(
                &hidden,
                &mlp_out,
                mlp_inject
                    .as_ref()
                    .expect("layer hyper-connection requires block_inject"),
                c.hc_count,
            )?;
        }

        cache.seen_tokens += seq_len;

        // Final hyper-connection mixer reduces [seq_len, hc_count * hidden_size] -> [seq_len, hidden_size].
        let (final_hidden_seq, _) = self.run_gated_residual(&self.weights.final_mixer, &hidden)?;
        let last_hidden_bf16 =
            exec.qwen4_select_row_bf16(&final_hidden_seq, prediction_position)?;
        let last_hidden_state = exec.qwen4_bf16_to_f32(&last_hidden_bf16)?;
        exec.check_f32_finite(&last_hidden_state, "qwen4 last_hidden_state")?;

        let logits_bf16 = exec.qwen4_linear_bf16(&last_hidden_bf16, &self.weights.lm_head)?;
        let logits = exec.qwen4_bf16_to_f32(&logits_bf16)?;
        exec.check_f32_finite(&logits, "qwen4 logits")?;

        Ok(Qwen4ForwardOutput {
            logits,
            last_hidden_state,
            prediction_position,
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
        let down = exec.qwen4_linear_bf16(&normed, &w.mix_down)?;
        let act = exec.qwen4_hc_silu_scale_bf16(&down, c.hc_count)?;
        let mix_logits = exec.qwen4_linear_bf16(&act, &w.mix_up)?;
        let mixed =
            exec.qwen4_hc_mix_streams_bf16(&normed, &mix_logits, c.hidden_size, c.hc_count)?;
        let inject = match &w.block_inject {
            Some(inj_w) => Some(exec.qwen4_linear_bf16(&normed, inj_w)?),
            None => None,
        };
        Ok((mixed, inject))
    }

    fn run_ple(
        &self,
        ple: &PleWeights,
        hidden_states: &NativeTensor,
        token_ids: &[u32],
        cache_key: (usize, usize),
        cache: &mut Qwen4HybridCache,
    ) -> Result<NativeTensor> {
        let c = &self.config;
        let exec = &self.executor;
        let seq_len = token_ids.len();
        let ngram_heads = c.ngram_heads();
        let head_dim = c.head_dim_per_ngram();

        let prev_ctx = cache
            .ple
            .get(&cache_key)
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

        let embeddings = match &ple.storage {
            PleShardStorage::Host { shards, shard_rows } => {
                let row_bytes = head_dim * 2;
                let mut gathered = vec![0u8; seq_len * ngram_heads * row_bytes];
                for (slot, &global_row) in row_ids.iter().enumerate() {
                    let shard_idx = (global_row / *shard_rows) as usize;
                    let local_row = (global_row % *shard_rows) as usize;
                    let shard = shards.get(shard_idx).ok_or_else(|| {
                        XlogError::Kernel(format!(
                            "PLE host shard index {shard_idx} out of bounds for row {global_row}"
                        ))
                    })?;
                    let src_off = local_row * row_bytes;
                    let dst_off = slot * row_bytes;
                    gathered[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&shard[src_off..src_off + row_bytes]);
                }
                exec.upload_bf16_matrix(seq_len, c.ple_embed_dim, &gathered)?
            }
            PleShardStorage::Device { shards, shard_rows } => exec.qwen4_ple_gather_device_bf16(
                &row_ids,
                shards,
                seq_len,
                ngram_heads,
                head_dim,
                *shard_rows,
            )?,
        };

        let key_proj = exec.qwen4_linear_bf16(&embeddings, &ple.key_proj)?;
        let key_normed = exec.qwen4_rms_norm_one_plus_bf16(
            &key_proj,
            &ple.norm_key,
            c.hidden_size,
            c.rms_norm_eps,
        )?;
        let value = exec.qwen4_linear_bf16(&embeddings, &ple.value_proj)?;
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

        let mixed_qkv_pre = exec.qwen4_linear_bf16(hidden_states, &lin.in_proj_qkv)?;
        let z = exec.qwen4_linear_bf16(hidden_states, &lin.in_proj_z)?;
        let b = exec.qwen4_linear_bf16(hidden_states, &lin.in_proj_b)?;
        let a = exec.qwen4_linear_bf16(hidden_states, &lin.in_proj_a)?;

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

        let q_gate = exec.qwen4_linear_bf16(hidden_states, &full.q_proj)?;
        let (q_raw, gate) =
            exec.qwen4_split_q_gate_bf16(&q_gate, c.num_attention_heads, c.head_dim)?;
        let k_raw = exec.qwen4_linear_bf16(hidden_states, &full.k_proj)?;
        let v_new = exec.qwen4_linear_bf16(hidden_states, &full.v_proj)?;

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
        let idx_qk = exec.qwen4_linear_bf16(hidden_states, &full.indexer_qk_proj)?;
        let idx_q_width = c.indexer_n_heads * c.indexer_head_dim;
        let idx_k_width = c.indexer_kv_heads * c.indexer_head_dim;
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
    ) -> Result<NativeTensor> {
        let c = &self.config;
        let exec = &self.executor;
        let seq_len = hidden_states.shape().rows;

        // Shared expert branch: sigmoid(shared_expert_gate(x)) * down(silu(gate(x)) * up(x)).
        let sh_gate = exec.qwen4_linear_bf16(hidden_states, &mlp.shared_gate_proj)?;
        let sh_up = exec.qwen4_linear_bf16(hidden_states, &mlp.shared_up_proj)?;
        let sh_mid = exec.qwen4_silu_gate_bf16(&sh_gate, &sh_up)?;
        let shared_out = exec.qwen4_linear_bf16(&sh_mid, &mlp.shared_down_proj)?;
        let shared_gate_logit = exec.qwen4_linear_bf16(hidden_states, &mlp.shared_expert_gate)?;

        // Sparse routed experts branch: top-k router -> deterministic expert grouping -> cuBLAS slices.
        let router_logits = exec.qwen4_linear_bf16(hidden_states, &mlp.router_gate)?;
        let routing =
            exec.qwen4_moe_topk_router(&router_logits, c.num_experts_per_tok, c.norm_topk_prob)?;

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

        exec.qwen4_shared_expert_gate_add_bf16(&moe_accum, &shared_out, &shared_gate_logit)
    }
}
