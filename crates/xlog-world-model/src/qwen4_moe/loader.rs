//! Streaming SafeTensors checkpoint loader for Qwen4 MoE text models.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path};
use std::sync::Arc;

use safetensors::tensor::Dtype;
use serde_json::Value;
use sha2::{Digest, Sha256};
use xlog_core::{Result, XlogError};
use xlog_cuda::tensor::{NativeTensor, TensorExecutor};

use crate::tensor_archive::{TensorArchive, MAX_HEADER_BYTES as MAX_JSON_BYTES};

use super::config::{
    build_ple_head_tables, build_ple_layer_multipliers, PleStorageMode, Qwen4LayerKind,
    Qwen4TextConfig,
};

fn invalid(msg: impl Into<String>) -> XlogError {
    XlogError::Compilation(msg.into())
}

fn io_error(error: std::io::Error) -> XlogError {
    invalid(format!("qwen4 checkpoint I/O: {error}"))
}

pub(crate) fn read_json_file(path: &Path) -> Result<Vec<u8>> {
    let file = File::open(path).map_err(io_error)?;
    if file.metadata().map_err(io_error)?.len() > MAX_JSON_BYTES {
        return Err(invalid("checkpoint JSON exceeds header bound"));
    }
    let mut bytes = Vec::new();
    file.take(MAX_JSON_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if bytes.len() as u64 > MAX_JSON_BYTES {
        return Err(invalid("checkpoint JSON grew beyond header bound"));
    }
    Ok(bytes)
}

fn safe_shard_name(name: &str) -> Result<&str> {
    let mut components = Path::new(name).components();
    if matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(_)), None)
    ) {
        Ok(name)
    } else {
        Err(invalid(format!(
            "qwen4 checkpoint shard path must be a plain filename, got {name:?}"
        )))
    }
}

/// Device weights for one `Qwen4MoeTextGatedResidual` hyper-connection module.
/// When `has_block_inject` is true, `mix_down` holds the row-concatenated
/// `[mix_down; block_inject]` matrix (`[hc_lowrank + hc_count, hc_hidden_size]`).
pub(crate) struct GatedResidualWeights {
    pub hc_norm: NativeTensor,
    pub mix_down: NativeTensor,
    pub mix_up: NativeTensor,
    pub has_block_inject: bool,
}

/// Device weights for one `Qwen4MoeTextGatedDeltaNet` layer.
pub(crate) struct LinearAttnWeights {
    /// Row-concatenated `[in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]` BF16.
    pub in_proj_qkvzba: NativeTensor,
    pub conv1d: NativeTensor,
    pub a_log: NativeTensor,
    pub dt_bias: NativeTensor,
    pub norm: NativeTensor,
    pub out_proj: NativeTensor,
}

/// Device weights for one `Qwen4MoeTextAttention` + `Qwen4MoeTextQSAIndexer` layer.
pub(crate) struct FullAttnWeights {
    /// Row-concatenated `[q_proj; k_proj; v_proj; indexer_qk_proj]` BF16.
    pub qkv_idx_proj: NativeTensor,
    pub o_proj: NativeTensor,
    pub q_norm: NativeTensor,
    pub k_norm: NativeTensor,
    pub indexer_q_norm: NativeTensor,
    pub indexer_k_norm: NativeTensor,
}

pub(crate) enum LayerAttnWeights {
    Linear(LinearAttnWeights),
    Full(FullAttnWeights),
}

/// Device weights for one `Qwen4MoeTextSparseMoeBlock` layer.
pub(crate) struct SparseMoeWeights {
    /// Row-concatenated `[router_gate; shared_gate_proj; shared_up_proj; shared_expert_gate]` BF16.
    pub router_shared_proj: NativeTensor,
    /// Packed `[num_experts * 2 * moe_intermediate_size, hidden_size]` BF16.
    pub experts_gate_up: NativeTensor,
    /// Packed `[num_experts * hidden_size, moe_intermediate_size]` BF16.
    pub experts_down: NativeTensor,
    /// Separate `[hidden_size, shared_expert_intermediate_size]` BF16 (trainable on top layer).
    pub shared_down_proj: NativeTensor,
}

/// Storage backend for PLE n-gram embedding shards.
pub(crate) enum PleShardStorage {
    Host {
        /// Each shard holds `shard_rows * head_dim_per_ngram * 2` raw BF16 bytes.
        shards: Vec<Vec<u8>>,
        shard_rows: u64,
    },
    Device {
        shards: Vec<NativeTensor>,
        /// Pre-uploaded device pointer table (`shards.len()` entries), uploaded once at checkpoint load.
        shard_ptrs: xlog_cuda::memory::TrackedCudaSlice<u64>,
        shard_rows: u64,
    },
}

/// Weights and lookup tables for one `Qwen4MoeTextPLELayer`.
pub(crate) struct PleWeights {
    pub layer_multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub storage: PleShardStorage,
    /// Row-concatenated `[key_proj; value_proj]` (`[hc_hidden_size + hidden_size, ple_embed_dim]`) BF16.
    pub key_value_proj: NativeTensor,
    pub norm_key: NativeTensor,
    pub norm_query: NativeTensor,
    pub norm_conv: NativeTensor,
    pub conv1d: NativeTensor,
}

/// All device/host weights for one `Qwen4MoeTextDecoderLayer`.
pub(crate) struct DecoderLayerWeights {
    pub ple: Option<PleWeights>,
    pub attn_hc: GatedResidualWeights,
    pub attn: LayerAttnWeights,
    pub mlp_hc: GatedResidualWeights,
    pub mlp: SparseMoeWeights,
}

/// Device weights for one `Qwen4MoeVisionBlock`.
pub(crate) struct VisionBlockWeights {
    pub norm1_weight: NativeTensor,
    pub norm1_bias: NativeTensor,
    pub qkv_weight: NativeTensor,
    pub qkv_bias: NativeTensor,
    pub proj_weight: NativeTensor,
    pub proj_bias: NativeTensor,
    pub norm2_weight: NativeTensor,
    pub norm2_bias: NativeTensor,
    pub mlp_fc1_weight: NativeTensor,
    pub mlp_fc1_bias: NativeTensor,
    pub mlp_fc2_weight: NativeTensor,
    pub mlp_fc2_bias: NativeTensor,
}

/// Device weights for `Qwen4MoeVisionPatchMerger` (`use_postshuffle_norm = false`).
pub(crate) struct VisionMergerWeights {
    pub norm_weight: NativeTensor,
    pub norm_bias: NativeTensor,
    pub fc1_weight: NativeTensor,
    pub fc1_bias: NativeTensor,
    pub fc2_weight: NativeTensor,
    pub fc2_bias: NativeTensor,
}

/// Complete device weights for `Qwen4MoeVisionModel`.
pub(crate) struct Qwen4VisionWeights {
    /// `[vision_hidden, patch_input_dim]` BF16 flattened from Conv3d `[H, C, T, P, P]`.
    pub patch_embed_weight: NativeTensor,
    pub patch_embed_bias: NativeTensor,
    pub pos_embed: NativeTensor,
    pub blocks: Vec<VisionBlockWeights>,
    pub merger: VisionMergerWeights,
}

/// Complete validated Qwen4 text + optional vision weights resident on one executor.
pub(crate) struct Qwen4ModelWeights {
    pub embed_tokens: NativeTensor,
    pub lm_head: NativeTensor,
    pub layers: Vec<DecoderLayerWeights>,
    pub final_mixer: GatedResidualWeights,
    pub vision: Option<Qwen4VisionWeights>,
}

/// Pre-allocation validated checkpoint descriptor (CPU-only metadata check before GPU allocation).
pub(crate) struct Qwen4CheckpointPlan {
    pub config: Qwen4TextConfig,
    pub config_bytes: Vec<u8>,
    pub ple_storage: PleStorageMode,
    shards: BTreeMap<String, TensorArchive>,
    locations: BTreeMap<String, String>,
    /// PLE shard layout per `ple_layer_index`: `(tensor_keys, rows_per_shard)`.
    ple_shard_plans: Vec<(Vec<String>, u64)>,
    /// True when `config.vision` is configured and `model.visual.*` weights are present.
    pub load_vision: bool,
    /// Total VRAM bytes required for GPU-resident weights under `ple_storage`.
    pub vram_weight_bytes: u64,
}

fn f32_bytes_to_bf16_bytes(src: &[u8]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(4) {
        return Err(invalid("F32 tensor byte length must be a multiple of 4"));
    }
    let mut out = Vec::with_capacity(src.len() / 2);
    for chunk in src.chunks_exact(4) {
        let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let bits = f.to_bits();
        let bf16 = if (bits & 0x7fff_ffff) > 0x7f80_0000 {
            ((bits >> 16) | 0x40) as u16
        } else {
            ((bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1)) >> 16) as u16
        };
        out.extend_from_slice(&bf16.to_le_bytes());
    }
    Ok(out)
}

impl Qwen4CheckpointPlan {
    /// Open `config.json` and all SafeTensors shards, verify every required text tensor shape/dtype,
    /// and compute the exact VRAM footprint before allocating any GPU memory.
    pub(crate) fn open(
        directory: &Path,
        max_context: usize,
        ple_storage: PleStorageMode,
    ) -> Result<Self> {
        let config_bytes = read_json_file(&directory.join("config.json"))?;
        let root: Value = serde_json::from_slice(&config_bytes)
            .map_err(|e| invalid(format!("qwen4 config.json parse error: {e}")))?;
        let config = Qwen4TextConfig::from_json(&root, max_context)?;

        let index_path = directory.join("model.safetensors.index.json");
        let single_path = directory.join("model.safetensors");
        let mut shards = BTreeMap::new();
        let mut locations = BTreeMap::new();

        if index_path.exists() {
            let index_val: Value = serde_json::from_slice(&read_json_file(&index_path)?)
                .map_err(|e| invalid(format!("safetensors index parse error: {e}")))?;
            let map = index_val["weight_map"]
                .as_object()
                .filter(|m| !m.is_empty())
                .ok_or_else(|| invalid("safetensors index requires non-empty weight_map"))?;
            for (tensor_name, shard_val) in map {
                let shard_name =
                    safe_shard_name(shard_val.as_str().ok_or_else(|| {
                        invalid("safetensors index shard name must be a string")
                    })?)?;
                if !shards.contains_key(shard_name) {
                    let archive = TensorArchive::open(&directory.join(shard_name))?;
                    shards.insert(shard_name.to_owned(), archive);
                }
                locations.insert(tensor_name.clone(), shard_name.to_owned());
            }
        } else if single_path.exists() {
            let archive = TensorArchive::open(&single_path)?;
            for name in archive.metadata.tensors().keys() {
                locations.insert(name.clone(), "model.safetensors".to_owned());
            }
            shards.insert("model.safetensors".to_owned(), archive);
        } else {
            return Err(invalid(
                "checkpoint directory requires model.safetensors or model.safetensors.index.json",
            ));
        }

        let mut plan = Self {
            config,
            config_bytes,
            ple_storage,
            shards,
            locations,
            ple_shard_plans: Vec::new(),
            load_vision: false,
            vram_weight_bytes: 0,
        };
        plan.validate_all_tensors()?;
        Ok(plan)
    }

    fn tensor_info(&self, name: &str) -> Result<(Dtype, Vec<usize>)> {
        let shard_name = self
            .locations
            .get(name)
            .ok_or_else(|| invalid(format!("missing required Qwen4 tensor {name:?}")))?;
        let archive = self
            .shards
            .get(shard_name)
            .ok_or_else(|| invalid(format!("missing shard {shard_name:?} for {name:?}")))?;
        let info = archive
            .metadata
            .info(name)
            .ok_or_else(|| invalid(format!("tensor {name:?} absent from shard {shard_name:?}")))?;
        Ok((info.dtype, info.shape.clone()))
    }

    fn check_bf16(&self, name: &str, expected_shapes: &[&[usize]], allow_f32: bool) -> Result<u64> {
        let (dtype, shape) = self.tensor_info(name)?;
        let dtype_ok = dtype == Dtype::BF16 || (allow_f32 && dtype == Dtype::F32);
        if !dtype_ok {
            return Err(invalid(format!(
                "Qwen4 tensor {name:?} has unsupported dtype {dtype:?}"
            )));
        }
        if !expected_shapes.iter().any(|&exp| shape.as_slice() == exp) {
            return Err(invalid(format!(
                "Qwen4 tensor {name:?} has shape {shape:?}, expected one of {expected_shapes:?}"
            )));
        }
        let elems = shape.iter().try_fold(1u64, |acc, &d| {
            acc.checked_mul(d as u64)
                .ok_or_else(|| invalid("tensor element count overflow"))
        })?;
        elems
            .checked_mul(2)
            .ok_or_else(|| invalid("tensor byte size overflow"))
    }

    fn validate_hc(&self, prefix: &str, use_combine: bool) -> Result<u64> {
        let hc_h = self.config.hc_hidden_size();
        let lr = self.config.hc_lowrank;
        let mut bytes = 0u64;
        bytes += self.check_bf16(&format!("{prefix}.hc_norm.weight"), &[&[hc_h]], false)?;
        bytes += self.check_bf16(
            &format!("{prefix}.input_mix_weight_down.weight"),
            &[&[lr, hc_h]],
            false,
        )?;
        bytes += self.check_bf16(
            &format!("{prefix}.input_mix_weight_up.weight"),
            &[&[hc_h, lr]],
            false,
        )?;
        if use_combine {
            bytes += self.check_bf16(
                &format!("{prefix}.block_inject_weight.weight"),
                &[&[self.config.hc_count, hc_h]],
                false,
            )?;
        }
        Ok(bytes)
    }

    fn validate_all_tensors(&mut self) -> Result<()> {
        let c = self.config.clone();
        let p = &c.model_prefix;
        let mut vram_bytes = 0u64;

        vram_bytes += self.check_bf16(
            &format!("{p}embed_tokens.weight"),
            &[&[c.vocab_size, c.hidden_size]],
            false,
        )?;
        if !c.tie_word_embeddings || self.locations.contains_key("lm_head.weight") {
            let lm_bytes =
                self.check_bf16("lm_head.weight", &[&[c.vocab_size, c.hidden_size]], false)?;
            if !c.tie_word_embeddings {
                vram_bytes += lm_bytes;
            }
        }
        vram_bytes += self.validate_hc(&format!("{p}hyper_connection_mixer"), false)?;

        let mut ple_shard_plans = Vec::with_capacity(c.ple_layer_ids.len());
        let mut expected_ple_idx = 0usize;

        for layer_idx in 0..c.num_hidden_layers {
            let lp = format!("{p}layers.{layer_idx}");
            vram_bytes += self.validate_hc(&format!("{lp}.attn_hyper_connection"), true)?;
            vram_bytes += self.validate_hc(&format!("{lp}.mlp_hyper_connection"), true)?;

            match c.layer_types[layer_idx] {
                Qwen4LayerKind::LinearAttention => {
                    let la = format!("{lp}.linear_attn");
                    let conv_dim = c.linear_conv_dim();
                    let v_dim = c.linear_value_dim();
                    let nv = c.linear_num_value_heads;
                    vram_bytes += self.check_bf16(
                        &format!("{la}.in_proj_qkv.weight"),
                        &[&[conv_dim, c.hidden_size]],
                        false,
                    )?;
                    vram_bytes += self.check_bf16(
                        &format!("{la}.in_proj_z.weight"),
                        &[&[v_dim, c.hidden_size]],
                        false,
                    )?;
                    vram_bytes += self.check_bf16(
                        &format!("{la}.in_proj_b.weight"),
                        &[&[nv, c.hidden_size]],
                        false,
                    )?;
                    vram_bytes += self.check_bf16(
                        &format!("{la}.in_proj_a.weight"),
                        &[&[nv, c.hidden_size]],
                        false,
                    )?;
                    vram_bytes += self.check_bf16(
                        &format!("{la}.conv1d.weight"),
                        &[
                            &[conv_dim, 1, c.linear_conv_kernel_dim],
                            &[conv_dim, c.linear_conv_kernel_dim],
                        ],
                        false,
                    )?;
                    vram_bytes += self.check_bf16(&format!("{la}.A_log"), &[&[nv]], true)?;
                    vram_bytes += self.check_bf16(&format!("{la}.dt_bias"), &[&[nv]], true)?;
                    vram_bytes += self.check_bf16(
                        &format!("{la}.norm.weight"),
                        &[&[c.linear_value_head_dim]],
                        true,
                    )?;
                    vram_bytes += self.check_bf16(
                        &format!("{la}.out_proj.weight"),
                        &[&[c.hidden_size, v_dim]],
                        false,
                    )?;
                }
                Qwen4LayerKind::FullAttention => {
                    let sa = format!("{lp}.self_attn");
                    let q_dim = c.num_attention_heads * c.head_dim;
                    let kv_dim = c.num_key_value_heads * c.head_dim;
                    let idx_qk = (c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim;
                    vram_bytes += self.check_bf16(
                        &format!("{sa}.q_proj.weight"),
                        &[&[q_dim * 2, c.hidden_size]],
                        false,
                    )?;
                    vram_bytes += self.check_bf16(
                        &format!("{sa}.k_proj.weight"),
                        &[&[kv_dim, c.hidden_size]],
                        false,
                    )?;
                    vram_bytes += self.check_bf16(
                        &format!("{sa}.v_proj.weight"),
                        &[&[kv_dim, c.hidden_size]],
                        false,
                    )?;
                    vram_bytes += self.check_bf16(
                        &format!("{sa}.o_proj.weight"),
                        &[&[c.hidden_size, q_dim]],
                        false,
                    )?;
                    vram_bytes +=
                        self.check_bf16(&format!("{sa}.q_norm.weight"), &[&[c.head_dim]], false)?;
                    vram_bytes +=
                        self.check_bf16(&format!("{sa}.k_norm.weight"), &[&[c.head_dim]], false)?;
                    vram_bytes += self.check_bf16(
                        &format!("{sa}.indexer.index_qk_proj.weight"),
                        &[&[idx_qk, c.hidden_size]],
                        false,
                    )?;
                    vram_bytes += self.check_bf16(
                        &format!("{sa}.indexer.q_layernorm.weight"),
                        &[&[c.indexer_head_dim]],
                        false,
                    )?;
                    vram_bytes += self.check_bf16(
                        &format!("{sa}.indexer.k_layernorm.weight"),
                        &[&[c.indexer_head_dim]],
                        false,
                    )?;
                }
            }

            let mlp = format!("{lp}.mlp");
            vram_bytes += self.check_bf16(
                &format!("{mlp}.gate.weight"),
                &[&[c.num_experts, c.hidden_size]],
                false,
            )?;
            vram_bytes += self.check_bf16(
                &format!("{mlp}.experts.gate_up_proj"),
                &[&[c.num_experts, 2 * c.moe_intermediate_size, c.hidden_size]],
                false,
            )?;
            vram_bytes += self.check_bf16(
                &format!("{mlp}.experts.down_proj"),
                &[&[c.num_experts, c.hidden_size, c.moe_intermediate_size]],
                false,
            )?;
            vram_bytes += self.check_bf16(
                &format!("{mlp}.shared_expert.gate_proj.weight"),
                &[&[c.shared_expert_intermediate_size, c.hidden_size]],
                false,
            )?;
            vram_bytes += self.check_bf16(
                &format!("{mlp}.shared_expert.up_proj.weight"),
                &[&[c.shared_expert_intermediate_size, c.hidden_size]],
                false,
            )?;
            vram_bytes += self.check_bf16(
                &format!("{mlp}.shared_expert.down_proj.weight"),
                &[&[c.hidden_size, c.shared_expert_intermediate_size]],
                false,
            )?;
            vram_bytes += self.check_bf16(
                &format!("{mlp}.shared_expert_gate.weight"),
                &[&[1, c.hidden_size]],
                false,
            )?;

            if let Some(ple_idx) = c.ple_layer_index(layer_idx) {
                if ple_idx != expected_ple_idx {
                    return Err(invalid("ple_layer_ids must be strictly sorted ascending"));
                }
                expected_ple_idx += 1;
                let ple = format!("{lp}.ple");
                let hc_h = c.hc_hidden_size();
                vram_bytes += self.check_bf16(
                    &format!("{ple}.key_proj.weight"),
                    &[&[hc_h, c.ple_embed_dim]],
                    false,
                )?;
                vram_bytes += self.check_bf16(
                    &format!("{ple}.value_proj.weight"),
                    &[&[c.hidden_size, c.ple_embed_dim]],
                    false,
                )?;
                vram_bytes +=
                    self.check_bf16(&format!("{ple}.norm_key.weight"), &[&[hc_h]], false)?;
                vram_bytes +=
                    self.check_bf16(&format!("{ple}.norm_query.weight"), &[&[hc_h]], false)?;
                vram_bytes +=
                    self.check_bf16(&format!("{ple}.norm_conv.weight"), &[&[hc_h]], false)?;
                vram_bytes += self.check_bf16(
                    &format!("{ple}.conv1d.weight"),
                    &[
                        &[hc_h, 1, c.ple_conv_kernel_size],
                        &[hc_h, c.ple_conv_kernel_size],
                    ],
                    false,
                )?;

                let (_, _, padded_vocab) = build_ple_head_tables(
                    c.ngram_vocab_size_base,
                    c.ngram_heads(),
                    ple_idx,
                    c.make_ngram_vocab_size_divisible_by,
                );
                let head_dim = c.head_dim_per_ngram();
                let single_key = format!("{ple}.ple_embedding.ngram_embedding.weight");
                let shard0_key = format!("{ple}.ple_embedding.ngram_embedding.shard_0.weight");
                let (shard_keys, shard_rows) = if self.locations.contains_key(&single_key) {
                    let b =
                        self.check_bf16(&single_key, &[&[padded_vocab as usize, head_dim]], false)?;
                    if self.ple_storage == PleStorageMode::Device {
                        vram_bytes += b;
                    }
                    (vec![single_key], padded_vocab)
                } else if self.locations.contains_key(&shard0_key) {
                    if !padded_vocab.is_multiple_of(c.split_ngram_parts as u64) {
                        return Err(invalid(
                            "padded PLE vocab size must be divisible by split_ngram_parts",
                        ));
                    }
                    let rows_per_shard = padded_vocab / (c.split_ngram_parts as u64);
                    let mut keys = Vec::with_capacity(c.split_ngram_parts);
                    for s in 0..c.split_ngram_parts {
                        let k = format!("{ple}.ple_embedding.ngram_embedding.shard_{s}.weight");
                        let b =
                            self.check_bf16(&k, &[&[rows_per_shard as usize, head_dim]], false)?;
                        if self.ple_storage == PleStorageMode::Device {
                            vram_bytes += b;
                        }
                        keys.push(k);
                    }
                    (keys, rows_per_shard)
                } else {
                    return Err(invalid(format!(
                        "missing PLE embedding weight ({single_key} or {shard0_key})"
                    )));
                };
                ple_shard_plans.push((shard_keys, shard_rows));
            }
        }

        let mut load_vision = false;
        if let Some(vis) = c.vision.as_ref() {
            if self
                .locations
                .contains_key("model.visual.patch_embed.proj.weight")
            {
                load_vision = true;
                let vh = vis.hidden_size;
                let vi = vis.intermediate_size;
                let mh = vis.merged_hidden_size();
                vram_bytes += self.check_bf16(
                    "model.visual.patch_embed.proj.weight",
                    &[
                        &[
                            vh,
                            vis.in_channels,
                            vis.temporal_patch_size,
                            vis.patch_size,
                            vis.patch_size,
                        ],
                        &[vh, vis.patch_input_dim()],
                    ],
                    false,
                )?;
                vram_bytes +=
                    self.check_bf16("model.visual.patch_embed.proj.bias", &[&[vh]], false)?;
                vram_bytes += self.check_bf16(
                    "model.visual.pos_embed.weight",
                    &[&[vis.num_position_embeddings, vh]],
                    false,
                )?;
                for blk in 0..vis.depth {
                    let bp = format!("model.visual.blocks.{blk}");
                    vram_bytes +=
                        self.check_bf16(&format!("{bp}.norm1.weight"), &[&[vh]], false)?;
                    vram_bytes += self.check_bf16(&format!("{bp}.norm1.bias"), &[&[vh]], false)?;
                    vram_bytes +=
                        self.check_bf16(&format!("{bp}.attn.qkv.weight"), &[&[3 * vh, vh]], false)?;
                    vram_bytes +=
                        self.check_bf16(&format!("{bp}.attn.qkv.bias"), &[&[3 * vh]], false)?;
                    vram_bytes +=
                        self.check_bf16(&format!("{bp}.attn.proj.weight"), &[&[vh, vh]], false)?;
                    vram_bytes +=
                        self.check_bf16(&format!("{bp}.attn.proj.bias"), &[&[vh]], false)?;
                    vram_bytes +=
                        self.check_bf16(&format!("{bp}.norm2.weight"), &[&[vh]], false)?;
                    vram_bytes += self.check_bf16(&format!("{bp}.norm2.bias"), &[&[vh]], false)?;
                    vram_bytes += self.check_bf16(
                        &format!("{bp}.mlp.linear_fc1.weight"),
                        &[&[vi, vh]],
                        false,
                    )?;
                    vram_bytes +=
                        self.check_bf16(&format!("{bp}.mlp.linear_fc1.bias"), &[&[vi]], false)?;
                    vram_bytes += self.check_bf16(
                        &format!("{bp}.mlp.linear_fc2.weight"),
                        &[&[vh, vi]],
                        false,
                    )?;
                    vram_bytes +=
                        self.check_bf16(&format!("{bp}.mlp.linear_fc2.bias"), &[&[vh]], false)?;
                }
                vram_bytes +=
                    self.check_bf16("model.visual.merger.norm.weight", &[&[vh]], false)?;
                vram_bytes += self.check_bf16("model.visual.merger.norm.bias", &[&[vh]], false)?;
                vram_bytes +=
                    self.check_bf16("model.visual.merger.linear_fc1.weight", &[&[mh, mh]], false)?;
                vram_bytes +=
                    self.check_bf16("model.visual.merger.linear_fc1.bias", &[&[mh]], false)?;
                vram_bytes += self.check_bf16(
                    "model.visual.merger.linear_fc2.weight",
                    &[&[vis.out_hidden_size, mh]],
                    false,
                )?;
                vram_bytes += self.check_bf16(
                    "model.visual.merger.linear_fc2.bias",
                    &[&[vis.out_hidden_size]],
                    false,
                )?;
            }
        }

        // Fail closed on unexpected non-MTP, non-vision keys so no silent weight drops occur.
        let mut ignored_prefixes = BTreeSet::new();
        ignored_prefixes.insert("mtp.");
        ignored_prefixes.insert("model.visual.");
        for key in self.locations.keys() {
            let ignored = ignored_prefixes.iter().any(|pre| key.starts_with(pre));
            let known_text = key == "lm_head.weight" || key.starts_with(p);
            if !ignored && !known_text {
                return Err(invalid(format!(
                    "unexpected tensor {key:?} in Qwen4 checkpoint"
                )));
            }
        }

        self.ple_shard_plans = ple_shard_plans;
        self.load_vision = load_vision;
        self.vram_weight_bytes = vram_bytes;
        Ok(())
    }

    fn read_tensor_into_device_offset(
        &mut self,
        executor: &TensorExecutor,
        name: &str,
        tensor: &mut NativeTensor,
        byte_offset: usize,
        digest: &mut Sha256,
    ) -> Result<()> {
        let (dtype, _) = self.tensor_info(name)?;
        let shard_name = self.locations[name].clone();
        let archive = self
            .shards
            .get_mut(&shard_name)
            .ok_or_else(|| invalid(format!("missing shard {shard_name:?}")))?;
        let tensor_digest = if dtype == Dtype::BF16 {
            archive.read_tensor(name, |offset, bytes| {
                let dst_offset = byte_offset
                    .checked_add(offset)
                    .ok_or_else(|| invalid("fused tensor byte offset overflow"))?;
                executor.write_tensor(tensor, dst_offset, bytes)
            })?
        } else {
            let mut raw = Vec::new();
            let d = archive.read_tensor(name, |_offset, bytes| {
                raw.extend_from_slice(bytes);
                Ok(())
            })?;
            let bf16 = f32_bytes_to_bf16_bytes(&raw)?;
            executor.write_tensor(tensor, byte_offset, &bf16)?;
            d
        };
        digest.update((name.len() as u64).to_le_bytes());
        digest.update(name.as_bytes());
        digest.update(tensor_digest);
        Ok(())
    }

    fn read_tensor_to_device(
        &mut self,
        executor: &TensorExecutor,
        name: &str,
        rows: usize,
        columns: usize,
        digest: &mut Sha256,
    ) -> Result<NativeTensor> {
        let mut tensor = executor.allocate_parameter(rows, columns)?;
        self.read_tensor_into_device_offset(executor, name, &mut tensor, 0, digest)?;
        Ok(tensor)
    }

    fn read_i64_vec(
        &mut self,
        name: &str,
        expected_len: usize,
        digest: &mut Sha256,
    ) -> Result<Vec<i64>> {
        let (dtype, shape) = self.tensor_info(name)?;
        if dtype != Dtype::I64 || shape != [expected_len] {
            return Err(invalid(format!(
                "expected I64 [{expected_len}] for {name:?}, got {dtype:?} {shape:?}"
            )));
        }
        let shard_name = self.locations[name].clone();
        let archive = self
            .shards
            .get_mut(&shard_name)
            .ok_or_else(|| invalid(format!("missing shard {shard_name:?}")))?;
        let mut raw = Vec::with_capacity(expected_len * 8);
        let d = archive.read_tensor(name, |_offset, bytes| {
            raw.extend_from_slice(bytes);
            Ok(())
        })?;
        digest.update((name.len() as u64).to_le_bytes());
        digest.update(name.as_bytes());
        digest.update(d);
        Ok(raw
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect())
    }

    fn read_raw_bytes(
        &mut self,
        name: &str,
        expected_bytes: usize,
        digest: &mut Sha256,
    ) -> Result<Vec<u8>> {
        let shard_name = self.locations[name].clone();
        let archive = self
            .shards
            .get_mut(&shard_name)
            .ok_or_else(|| invalid(format!("missing shard {shard_name:?}")))?;
        let mut out = vec![0u8; expected_bytes];
        let d = archive.read_tensor(name, |offset, bytes| {
            let end = offset
                .checked_add(bytes.len())
                .filter(|&e| e <= out.len())
                .ok_or_else(|| invalid("host tensor read exceeded buffer"))?;
            out[offset..end].copy_from_slice(bytes);
            Ok(())
        })?;
        digest.update((name.len() as u64).to_le_bytes());
        digest.update(name.as_bytes());
        digest.update(d);
        Ok(out)
    }

    fn load_hc(
        &mut self,
        executor: &TensorExecutor,
        prefix: &str,
        use_combine: bool,
        digest: &mut Sha256,
    ) -> Result<GatedResidualWeights> {
        let hc_h = self.config.hc_hidden_size();
        let lr = self.config.hc_lowrank;
        let hc_norm = self.read_tensor_to_device(
            executor,
            &format!("{prefix}.hc_norm.weight"),
            1,
            hc_h,
            digest,
        )?;
        let mix_down_rows = if use_combine {
            lr + self.config.hc_count
        } else {
            lr
        };
        let mut mix_down = executor.allocate_parameter(mix_down_rows, hc_h)?;
        self.read_tensor_into_device_offset(
            executor,
            &format!("{prefix}.input_mix_weight_down.weight"),
            &mut mix_down,
            0,
            digest,
        )?;
        let mix_up = self.read_tensor_to_device(
            executor,
            &format!("{prefix}.input_mix_weight_up.weight"),
            hc_h,
            lr,
            digest,
        )?;
        if use_combine {
            self.read_tensor_into_device_offset(
                executor,
                &format!("{prefix}.block_inject_weight.weight"),
                &mut mix_down,
                lr * hc_h * 2,
                digest,
            )?;
        }
        Ok(GatedResidualWeights {
            hc_norm,
            mix_down,
            mix_up,
            has_block_inject: use_combine,
        })
    }

    fn load_linear_attn(
        &mut self,
        executor: &TensorExecutor,
        la: &str,
        c: &Qwen4TextConfig,
        digest: &mut Sha256,
    ) -> Result<LinearAttnWeights> {
        let conv_dim = c.linear_conv_dim();
        let v_dim = c.linear_value_dim();
        let nv = c.linear_num_value_heads;
        let row_bytes = c.hidden_size * 2;
        let mut in_proj_qkvzba =
            executor.allocate_parameter(conv_dim + v_dim + nv + nv, c.hidden_size)?;
        self.read_tensor_into_device_offset(
            executor,
            &format!("{la}.in_proj_qkv.weight"),
            &mut in_proj_qkvzba,
            0,
            digest,
        )?;
        self.read_tensor_into_device_offset(
            executor,
            &format!("{la}.in_proj_z.weight"),
            &mut in_proj_qkvzba,
            conv_dim * row_bytes,
            digest,
        )?;
        self.read_tensor_into_device_offset(
            executor,
            &format!("{la}.in_proj_b.weight"),
            &mut in_proj_qkvzba,
            (conv_dim + v_dim) * row_bytes,
            digest,
        )?;
        self.read_tensor_into_device_offset(
            executor,
            &format!("{la}.in_proj_a.weight"),
            &mut in_proj_qkvzba,
            (conv_dim + v_dim + nv) * row_bytes,
            digest,
        )?;
        Ok(LinearAttnWeights {
            in_proj_qkvzba,
            conv1d: self.read_tensor_to_device(
                executor,
                &format!("{la}.conv1d.weight"),
                conv_dim,
                c.linear_conv_kernel_dim,
                digest,
            )?,
            a_log: self.read_tensor_to_device(executor, &format!("{la}.A_log"), 1, nv, digest)?,
            dt_bias: self.read_tensor_to_device(
                executor,
                &format!("{la}.dt_bias"),
                1,
                nv,
                digest,
            )?,
            norm: self.read_tensor_to_device(
                executor,
                &format!("{la}.norm.weight"),
                1,
                c.linear_value_head_dim,
                digest,
            )?,
            out_proj: self.read_tensor_to_device(
                executor,
                &format!("{la}.out_proj.weight"),
                c.hidden_size,
                v_dim,
                digest,
            )?,
        })
    }

    fn load_full_attn(
        &mut self,
        executor: &TensorExecutor,
        sa: &str,
        c: &Qwen4TextConfig,
        digest: &mut Sha256,
    ) -> Result<FullAttnWeights> {
        let q_dim = c.num_attention_heads * c.head_dim;
        let kv_dim = c.num_key_value_heads * c.head_dim;
        let idx_qk = (c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim;
        let row_bytes = c.hidden_size * 2;
        let mut qkv_idx_proj =
            executor.allocate_parameter(q_dim * 2 + kv_dim + kv_dim + idx_qk, c.hidden_size)?;
        self.read_tensor_into_device_offset(
            executor,
            &format!("{sa}.q_proj.weight"),
            &mut qkv_idx_proj,
            0,
            digest,
        )?;
        self.read_tensor_into_device_offset(
            executor,
            &format!("{sa}.k_proj.weight"),
            &mut qkv_idx_proj,
            (q_dim * 2) * row_bytes,
            digest,
        )?;
        self.read_tensor_into_device_offset(
            executor,
            &format!("{sa}.v_proj.weight"),
            &mut qkv_idx_proj,
            (q_dim * 2 + kv_dim) * row_bytes,
            digest,
        )?;
        let o_proj = self.read_tensor_to_device(
            executor,
            &format!("{sa}.o_proj.weight"),
            c.hidden_size,
            q_dim,
            digest,
        )?;
        let q_norm = self.read_tensor_to_device(
            executor,
            &format!("{sa}.q_norm.weight"),
            1,
            c.head_dim,
            digest,
        )?;
        let k_norm = self.read_tensor_to_device(
            executor,
            &format!("{sa}.k_norm.weight"),
            1,
            c.head_dim,
            digest,
        )?;
        self.read_tensor_into_device_offset(
            executor,
            &format!("{sa}.indexer.index_qk_proj.weight"),
            &mut qkv_idx_proj,
            (q_dim * 2 + 2 * kv_dim) * row_bytes,
            digest,
        )?;
        let indexer_q_norm = self.read_tensor_to_device(
            executor,
            &format!("{sa}.indexer.q_layernorm.weight"),
            1,
            c.indexer_head_dim,
            digest,
        )?;
        let indexer_k_norm = self.read_tensor_to_device(
            executor,
            &format!("{sa}.indexer.k_layernorm.weight"),
            1,
            c.indexer_head_dim,
            digest,
        )?;
        Ok(FullAttnWeights {
            qkv_idx_proj,
            o_proj,
            q_norm,
            k_norm,
            indexer_q_norm,
            indexer_k_norm,
        })
    }

    fn load_sparse_moe(
        &mut self,
        executor: &TensorExecutor,
        mlp: &str,
        c: &Qwen4TextConfig,
        digest: &mut Sha256,
    ) -> Result<SparseMoeWeights> {
        let row_bytes = c.hidden_size * 2;
        let sh_inter = c.shared_expert_intermediate_size;
        let mut router_shared_proj =
            executor.allocate_parameter(c.num_experts + 2 * sh_inter + 1, c.hidden_size)?;
        self.read_tensor_into_device_offset(
            executor,
            &format!("{mlp}.gate.weight"),
            &mut router_shared_proj,
            0,
            digest,
        )?;
        let experts_gate_up = self.read_tensor_to_device(
            executor,
            &format!("{mlp}.experts.gate_up_proj"),
            c.num_experts * 2 * c.moe_intermediate_size,
            c.hidden_size,
            digest,
        )?;
        let experts_down = self.read_tensor_to_device(
            executor,
            &format!("{mlp}.experts.down_proj"),
            c.num_experts * c.hidden_size,
            c.moe_intermediate_size,
            digest,
        )?;
        self.read_tensor_into_device_offset(
            executor,
            &format!("{mlp}.shared_expert.gate_proj.weight"),
            &mut router_shared_proj,
            c.num_experts * row_bytes,
            digest,
        )?;
        self.read_tensor_into_device_offset(
            executor,
            &format!("{mlp}.shared_expert.up_proj.weight"),
            &mut router_shared_proj,
            (c.num_experts + sh_inter) * row_bytes,
            digest,
        )?;
        let shared_down_proj = self.read_tensor_to_device(
            executor,
            &format!("{mlp}.shared_expert.down_proj.weight"),
            c.hidden_size,
            sh_inter,
            digest,
        )?;
        self.read_tensor_into_device_offset(
            executor,
            &format!("{mlp}.shared_expert_gate.weight"),
            &mut router_shared_proj,
            (c.num_experts + 2 * sh_inter) * row_bytes,
            digest,
        )?;
        Ok(SparseMoeWeights {
            router_shared_proj,
            experts_gate_up,
            experts_down,
            shared_down_proj,
        })
    }

    /// Stream all validated weights into `executor` (and host RAM for `HostPinned` PLE shards),
    /// returning `(weights, checkpoint_identity_sha256)`.
    pub(crate) fn load(
        mut self,
        executor: &Arc<TensorExecutor>,
    ) -> Result<(Qwen4ModelWeights, [u8; 32])> {
        let c = self.config.clone();
        let p = c.model_prefix.clone();
        let mut digest = Sha256::new();
        digest.update(b"xlog-qwen4-moe-v1");
        digest.update((self.config_bytes.len() as u64).to_le_bytes());
        digest.update(&self.config_bytes);

        let embed_tokens = self.read_tensor_to_device(
            executor,
            &format!("{p}embed_tokens.weight"),
            c.vocab_size,
            c.hidden_size,
            &mut digest,
        )?;
        let lm_head = if c.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            self.read_tensor_to_device(
                executor,
                "lm_head.weight",
                c.vocab_size,
                c.hidden_size,
                &mut digest,
            )?
        };
        let final_mixer = self.load_hc(
            executor,
            &format!("{p}hyper_connection_mixer"),
            false,
            &mut digest,
        )?;

        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for layer_idx in 0..c.num_hidden_layers {
            let lp = format!("{p}layers.{layer_idx}");
            let ple = if let Some(ple_idx) = c.ple_layer_index(layer_idx) {
                let ple_prefix = format!("{lp}.ple");
                let hc_h = c.hc_hidden_size();
                let mut key_value_proj =
                    executor.allocate_parameter(hc_h + c.hidden_size, c.ple_embed_dim)?;
                self.read_tensor_into_device_offset(
                    executor,
                    &format!("{ple_prefix}.key_proj.weight"),
                    &mut key_value_proj,
                    0,
                    &mut digest,
                )?;
                self.read_tensor_into_device_offset(
                    executor,
                    &format!("{ple_prefix}.value_proj.weight"),
                    &mut key_value_proj,
                    hc_h * c.ple_embed_dim * 2,
                    &mut digest,
                )?;
                let norm_key = self.read_tensor_to_device(
                    executor,
                    &format!("{ple_prefix}.norm_key.weight"),
                    1,
                    hc_h,
                    &mut digest,
                )?;
                let norm_query = self.read_tensor_to_device(
                    executor,
                    &format!("{ple_prefix}.norm_query.weight"),
                    1,
                    hc_h,
                    &mut digest,
                )?;
                let norm_conv = self.read_tensor_to_device(
                    executor,
                    &format!("{ple_prefix}.norm_conv.weight"),
                    1,
                    hc_h,
                    &mut digest,
                )?;
                let conv1d = self.read_tensor_to_device(
                    executor,
                    &format!("{ple_prefix}.conv1d.weight"),
                    hc_h,
                    c.ple_conv_kernel_size,
                    &mut digest,
                )?;

                let mult_key = format!("{ple_prefix}.ple_embedding.layer_multipliers");
                let layer_multipliers = if self.locations.contains_key(&mult_key) {
                    self.read_i64_vec(&mult_key, c.ngram_size, &mut digest)?
                } else {
                    build_ple_layer_multipliers(c.vocab_size, c.ngram_size, ple_idx, c.seed)
                };
                let (default_vs, default_off, _) = build_ple_head_tables(
                    c.ngram_vocab_size_base,
                    c.ngram_heads(),
                    ple_idx,
                    c.make_ngram_vocab_size_divisible_by,
                );
                let vs_key = format!("{ple_prefix}.ple_embedding.ngram_heads_vocab_sizes");
                let head_vocab_sizes = if self.locations.contains_key(&vs_key) {
                    self.read_i64_vec(&vs_key, c.ngram_heads(), &mut digest)?
                } else {
                    default_vs
                };
                let off_key = format!("{ple_prefix}.ple_embedding.ngram_heads_offsets");
                let head_offsets = if self.locations.contains_key(&off_key) {
                    self.read_i64_vec(&off_key, c.ngram_heads(), &mut digest)?
                } else {
                    default_off
                };

                let (shard_keys, shard_rows) = self.ple_shard_plans[ple_idx].clone();
                let head_dim = c.head_dim_per_ngram();
                let storage = match self.ple_storage {
                    PleStorageMode::HostPinned => {
                        let expected_bytes = (shard_rows as usize) * head_dim * 2;
                        let mut host_shards = Vec::with_capacity(shard_keys.len());
                        for key in &shard_keys {
                            host_shards.push(self.read_raw_bytes(
                                key,
                                expected_bytes,
                                &mut digest,
                            )?);
                        }
                        PleShardStorage::Host {
                            shards: host_shards,
                            shard_rows,
                        }
                    }
                    PleStorageMode::Device => {
                        let mut dev_shards = Vec::with_capacity(shard_keys.len());
                        for key in &shard_keys {
                            dev_shards.push(self.read_tensor_to_device(
                                executor,
                                key,
                                shard_rows as usize,
                                head_dim,
                                &mut digest,
                            )?);
                        }
                        let shard_ptrs_host: Vec<u64> = dev_shards
                            .iter()
                            .map(NativeTensor::device_pointer)
                            .collect();
                        let shard_ptrs = executor.upload_u64_slice(&shard_ptrs_host)?;
                        PleShardStorage::Device {
                            shards: dev_shards,
                            shard_ptrs,
                            shard_rows,
                        }
                    }
                };
                Some(PleWeights {
                    layer_multipliers,
                    head_vocab_sizes,
                    head_offsets,
                    storage,
                    key_value_proj,
                    norm_key,
                    norm_query,
                    norm_conv,
                    conv1d,
                })
            } else {
                None
            };

            let attn_hc = self.load_hc(
                executor,
                &format!("{lp}.attn_hyper_connection"),
                true,
                &mut digest,
            )?;

            let attn = match c.layer_types[layer_idx] {
                Qwen4LayerKind::LinearAttention => LayerAttnWeights::Linear(
                    self.load_linear_attn(executor, &format!("{lp}.linear_attn"), &c, &mut digest)?,
                ),
                Qwen4LayerKind::FullAttention => LayerAttnWeights::Full(self.load_full_attn(
                    executor,
                    &format!("{lp}.self_attn"),
                    &c,
                    &mut digest,
                )?),
            };

            let mlp_hc = self.load_hc(
                executor,
                &format!("{lp}.mlp_hyper_connection"),
                true,
                &mut digest,
            )?;

            let mlp_weights =
                self.load_sparse_moe(executor, &format!("{lp}.mlp"), &c, &mut digest)?;

            layers.push(DecoderLayerWeights {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                mlp: mlp_weights,
            });
        }

        let vision = if self.load_vision {
            let vis = c
                .vision
                .as_ref()
                .ok_or_else(|| invalid("internal error: load_vision set without vision_config"))?;
            let vh = vis.hidden_size;
            let vi = vis.intermediate_size;
            let mh = vis.merged_hidden_size();
            let patch_embed_weight = self.read_tensor_to_device(
                executor,
                "model.visual.patch_embed.proj.weight",
                vh,
                vis.patch_input_dim(),
                &mut digest,
            )?;
            let patch_embed_bias = self.read_tensor_to_device(
                executor,
                "model.visual.patch_embed.proj.bias",
                1,
                vh,
                &mut digest,
            )?;
            let pos_embed = self.read_tensor_to_device(
                executor,
                "model.visual.pos_embed.weight",
                vis.num_position_embeddings,
                vh,
                &mut digest,
            )?;
            let mut blocks = Vec::with_capacity(vis.depth);
            for blk in 0..vis.depth {
                let bp = format!("model.visual.blocks.{blk}");
                blocks.push(VisionBlockWeights {
                    norm1_weight: self.read_tensor_to_device(
                        executor,
                        &format!("{bp}.norm1.weight"),
                        1,
                        vh,
                        &mut digest,
                    )?,
                    norm1_bias: self.read_tensor_to_device(
                        executor,
                        &format!("{bp}.norm1.bias"),
                        1,
                        vh,
                        &mut digest,
                    )?,
                    qkv_weight: self.read_tensor_to_device(
                        executor,
                        &format!("{bp}.attn.qkv.weight"),
                        3 * vh,
                        vh,
                        &mut digest,
                    )?,
                    qkv_bias: self.read_tensor_to_device(
                        executor,
                        &format!("{bp}.attn.qkv.bias"),
                        1,
                        3 * vh,
                        &mut digest,
                    )?,
                    proj_weight: self.read_tensor_to_device(
                        executor,
                        &format!("{bp}.attn.proj.weight"),
                        vh,
                        vh,
                        &mut digest,
                    )?,
                    proj_bias: self.read_tensor_to_device(
                        executor,
                        &format!("{bp}.attn.proj.bias"),
                        1,
                        vh,
                        &mut digest,
                    )?,
                    norm2_weight: self.read_tensor_to_device(
                        executor,
                        &format!("{bp}.norm2.weight"),
                        1,
                        vh,
                        &mut digest,
                    )?,
                    norm2_bias: self.read_tensor_to_device(
                        executor,
                        &format!("{bp}.norm2.bias"),
                        1,
                        vh,
                        &mut digest,
                    )?,
                    mlp_fc1_weight: self.read_tensor_to_device(
                        executor,
                        &format!("{bp}.mlp.linear_fc1.weight"),
                        vi,
                        vh,
                        &mut digest,
                    )?,
                    mlp_fc1_bias: self.read_tensor_to_device(
                        executor,
                        &format!("{bp}.mlp.linear_fc1.bias"),
                        1,
                        vi,
                        &mut digest,
                    )?,
                    mlp_fc2_weight: self.read_tensor_to_device(
                        executor,
                        &format!("{bp}.mlp.linear_fc2.weight"),
                        vh,
                        vi,
                        &mut digest,
                    )?,
                    mlp_fc2_bias: self.read_tensor_to_device(
                        executor,
                        &format!("{bp}.mlp.linear_fc2.bias"),
                        1,
                        vh,
                        &mut digest,
                    )?,
                });
            }
            let merger = VisionMergerWeights {
                norm_weight: self.read_tensor_to_device(
                    executor,
                    "model.visual.merger.norm.weight",
                    1,
                    vh,
                    &mut digest,
                )?,
                norm_bias: self.read_tensor_to_device(
                    executor,
                    "model.visual.merger.norm.bias",
                    1,
                    vh,
                    &mut digest,
                )?,
                fc1_weight: self.read_tensor_to_device(
                    executor,
                    "model.visual.merger.linear_fc1.weight",
                    mh,
                    mh,
                    &mut digest,
                )?,
                fc1_bias: self.read_tensor_to_device(
                    executor,
                    "model.visual.merger.linear_fc1.bias",
                    1,
                    mh,
                    &mut digest,
                )?,
                fc2_weight: self.read_tensor_to_device(
                    executor,
                    "model.visual.merger.linear_fc2.weight",
                    vis.out_hidden_size,
                    mh,
                    &mut digest,
                )?,
                fc2_bias: self.read_tensor_to_device(
                    executor,
                    "model.visual.merger.linear_fc2.bias",
                    1,
                    vis.out_hidden_size,
                    &mut digest,
                )?,
            };
            Some(Qwen4VisionWeights {
                patch_embed_weight,
                patch_embed_bias,
                pos_embed,
                blocks,
                merger,
            })
        } else {
            None
        };

        Ok((
            Qwen4ModelWeights {
                embed_tokens,
                lm_head,
                layers,
                final_mixer,
                vision,
            },
            digest.finalize().into(),
        ))
    }
}
