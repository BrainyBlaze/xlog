//! Configuration parsing, validation, and deterministic PLE hash table math for Qwen4 MoE.

use serde_json::Value;
use xlog_core::{Result, XlogError};

/// Where the large PLE n-gram embedding shards reside at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PleStorageMode {
    /// Keep PLE n-gram shards in host RAM and transfer only active token rows per forward.
    /// Reduces VRAM footprint by ~41 GiB on 35B-A3B checkpoints while remaining bit-identical.
    #[default]
    HostPinned,
    /// Keep all PLE n-gram shards resident on the CUDA device and gather rows via GPU kernel.
    Device,
}

impl PleStorageMode {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "host_pinned" | "host" => Ok(Self::HostPinned),
            "device" | "gpu" => Ok(Self::Device),
            other => Err(XlogError::Compilation(format!(
                "unsupported ple_storage {other:?}; expected 'host_pinned' or 'device'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::HostPinned => "host_pinned",
            Self::Device => "device",
        }
    }
}

/// Layer attention family in the hybrid Qwen4 architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4LayerKind {
    LinearAttention,
    FullAttention,
}

/// Validated Qwen4 vision encoder (`Qwen4MoeVisionModel`) geometry parsed from `vision_config`.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
    pub num_grid_per_side: usize,
    /// `true` -> `gelu_pytorch_tanh` (Qwen4 ViT default), `false` -> exact erf GELU.
    pub approx_gelu_tanh: bool,
    pub rope_theta: f32,
}

impl Qwen4VisionConfig {
    pub fn from_json(vis: &Value, expected_out_hidden: usize) -> Result<Self> {
        let depth = opt_usize(vis, "depth", 27)?;
        let hidden_size = opt_usize(vis, "hidden_size", 1152)?;
        let intermediate_size = opt_usize(vis, "intermediate_size", 4304)?;
        let num_heads = opt_usize(vis, "num_heads", 16)?;
        let in_channels = opt_usize(vis, "in_channels", 3)?;
        let patch_size = opt_usize(vis, "patch_size", 16)?;
        let temporal_patch_size = opt_usize(vis, "temporal_patch_size", 2)?;
        let spatial_merge_size = opt_usize(vis, "spatial_merge_size", 2)?;
        let out_hidden_size = opt_usize(vis, "out_hidden_size", expected_out_hidden)?;
        let num_position_embeddings = opt_usize(vis, "num_position_embeddings", 2304)?;
        let num_grid_per_side = (num_position_embeddings as f64).sqrt().round() as usize;
        if num_grid_per_side * num_grid_per_side != num_position_embeddings {
            return Err(invalid(
                "vision_config num_position_embeddings must be a perfect square",
            ));
        }
        if hidden_size % num_heads != 0 {
            return Err(invalid(
                "vision_config hidden_size must be divisible by num_heads",
            ));
        }
        let head_dim = hidden_size / num_heads;
        if head_dim == 0 || head_dim > 128 || head_dim % 4 != 0 {
            return Err(invalid(
                "vision_config head_dim must be a multiple of 4 in 4..=128",
            ));
        }
        if out_hidden_size != expected_out_hidden {
            return Err(invalid(format!(
                "vision_config out_hidden_size ({out_hidden_size}) differs from text hidden_size ({expected_out_hidden})"
            )));
        }
        if let Some(ds) = vis
            .get("deepstack_visual_indexes")
            .and_then(Value::as_array)
        {
            if !ds.is_empty() {
                return Err(invalid(
                    "non-empty deepstack_visual_indexes is not supported",
                ));
            }
        }
        let approx_gelu_tanh = match vis
            .get("hidden_act")
            .and_then(Value::as_str)
            .unwrap_or("gelu_pytorch_tanh")
        {
            "gelu_pytorch_tanh" | "gelu_new" => true,
            "gelu" => false,
            other => {
                return Err(invalid(format!(
                    "unsupported vision_config hidden_act {other:?}"
                )))
            }
        };
        let rope_theta = vis
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .or_else(|| vis.get("rope_theta"))
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .unwrap_or(10_000.0);
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(invalid("vision_config rope_theta must be finite positive"));
        }
        Ok(Self {
            depth,
            hidden_size,
            intermediate_size,
            num_heads,
            in_channels,
            patch_size,
            temporal_patch_size,
            spatial_merge_size,
            out_hidden_size,
            num_position_embeddings,
            num_grid_per_side,
            approx_gelu_tanh,
            rope_theta,
        })
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Flat patch feature dimension expected by `patch_embed.proj`: `C * T * P * P`.
    pub fn patch_input_dim(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Post-merge hidden width entering `PatchMerger.linear_fc1`: `hidden_size * merge^2`.
    pub fn merged_hidden_size(&self) -> usize {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }
}

/// Validated Qwen4 text-backbone geometry parsed from `config.json`.
#[derive(Clone, Debug)]
pub struct Qwen4TextConfig {
    /// Checkpoint tensor key prefix (`"model.language_model."` or `"model."`).
    pub model_prefix: String,
    /// Original root `model_type` string (`"qwen4_moe"` or `"qwen4_moe_text"`).
    pub root_model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<Qwen4LayerKind>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rotary_dim: usize,
    pub mrope_section: [usize; 3],
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    /// `true` -> `sigmoid` (Qwen4-35B-A3B default), `false` -> `silu`.
    pub output_gate_use_sigmoid: bool,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    /// One-indexed layer IDs containing a PLE module (e.g. `[2]` -> layer_idx `1`).
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: u64,
    pub make_ngram_vocab_size_divisible_by: u64,
    pub split_ngram_parts: usize,
    pub seed: u64,
    pub eos_token_id: u32,
    pub tie_word_embeddings: bool,
    pub max_position_embeddings: usize,
    pub max_context: usize,
    /// Optional 27-layer ViT + PatchMerger geometry for multimodal checkpoints.
    pub vision: Option<Qwen4VisionConfig>,
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    pub vision_start_token_id: Option<u32>,
    pub vision_end_token_id: Option<u32>,
}

fn invalid(msg: impl Into<String>) -> XlogError {
    XlogError::Compilation(msg.into())
}

fn req_usize(obj: &Value, key: &str) -> Result<usize> {
    obj.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0 && v <= i32::MAX as usize)
        .ok_or_else(|| invalid(format!("qwen4_moe config requires positive integer {key}")))
}

fn opt_usize(obj: &Value, key: &str, default: usize) -> Result<usize> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0 && n <= i32::MAX as usize)
            .ok_or_else(|| invalid(format!("qwen4_moe config invalid integer {key}"))),
    }
}

fn opt_u64(obj: &Value, key: &str, default: u64) -> Result<u64> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid(format!("qwen4_moe config invalid u64 {key}"))),
    }
}

fn opt_f32(obj: &Value, key: &str, default: f32) -> Result<f32> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let val = v
                .as_f64()
                .ok_or_else(|| invalid(format!("qwen4_moe config invalid numeric {key}")))?
                as f32;
            if val.is_finite() && val > 0.0 {
                Ok(val)
            } else {
                Err(invalid(format!(
                    "qwen4_moe config requires finite positive {key}"
                )))
            }
        }
    }
}

impl Qwen4TextConfig {
    /// Detect whether a parsed `config.json` describes a Qwen4 MoE checkpoint.
    pub fn is_qwen4_config(root: &Value) -> bool {
        matches!(
            root.get("model_type").and_then(Value::as_str),
            Some("qwen4_moe" | "qwen4_moe_text")
        )
    }

    /// Parse and strictly validate a Qwen4 `config.json` document.
    pub fn from_json(root: &Value, max_context: usize) -> Result<Self> {
        let root_type = root
            .get("model_type")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("missing model_type in config.json"))?;
        let (text, model_prefix) = match root_type {
            "qwen4_moe" => {
                let text = root
                    .get("text_config")
                    .ok_or_else(|| invalid("qwen4_moe config.json requires text_config object"))?;
                (text, "model.language_model.".to_string())
            }
            "qwen4_moe_text" => (root, "model.".to_string()),
            other => {
                return Err(invalid(format!(
                    "expected qwen4_moe or qwen4_moe_text model_type, got {other:?}"
                )))
            }
        };

        let dtype = text
            .get("dtype")
            .or_else(|| text.get("torch_dtype"))
            .or_else(|| root.get("dtype"))
            .or_else(|| root.get("torch_dtype"))
            .and_then(Value::as_str);
        if dtype != Some("bfloat16") {
            return Err(invalid(
                "qwen4_moe native engine requires an explicitly bfloat16 checkpoint",
            ));
        }
        if !text["quantization_config"].is_null() || !root["quantization_config"].is_null() {
            return Err(invalid(
                "qwen4_moe native engine does not accept quantized checkpoints",
            ));
        }
        if text["hidden_act"].as_str().unwrap_or("silu") != "silu" {
            return Err(invalid("qwen4_moe native engine requires hidden_act=silu"));
        }
        if text["attention_bias"].as_bool().unwrap_or(false) {
            return Err(invalid(
                "qwen4_moe native engine requires attention_bias=false",
            ));
        }
        if text["attention_dropout"].as_f64().unwrap_or(0.0) != 0.0 {
            return Err(invalid(
                "qwen4_moe native engine requires attention_dropout=0.0",
            ));
        }

        let vocab_size = req_usize(text, "vocab_size")?;
        let hidden_size = req_usize(text, "hidden_size")?;
        let num_hidden_layers = req_usize(text, "num_hidden_layers")?;
        let num_attention_heads = req_usize(text, "num_attention_heads")?;
        let num_key_value_heads = req_usize(text, "num_key_value_heads")?;
        let head_dim = opt_usize(text, "head_dim", hidden_size / num_attention_heads)?;
        if num_attention_heads % num_key_value_heads != 0 || head_dim == 0 || head_dim > 256 {
            return Err(invalid("qwen4_moe invalid attention head geometry"));
        }

        let layer_types_val = text
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("qwen4_moe config requires layer_types array"))?;
        if layer_types_val.len() != num_hidden_layers {
            return Err(invalid(
                "qwen4_moe layer_types length must equal num_hidden_layers",
            ));
        }
        let mut layer_types = Vec::with_capacity(num_hidden_layers);
        for (idx, entry) in layer_types_val.iter().enumerate() {
            match entry.as_str() {
                Some("linear_attention") => layer_types.push(Qwen4LayerKind::LinearAttention),
                Some("full_attention") => layer_types.push(Qwen4LayerKind::FullAttention),
                other => {
                    return Err(invalid(format!(
                        "qwen4_moe unsupported layer_types[{idx}] = {other:?}"
                    )))
                }
            }
        }

        let rms_norm_eps = opt_f32(text, "rms_norm_eps", 1.0e-6)?;
        let rope_params = text.get("rope_parameters").filter(|v| v.is_object());
        let rope_theta = match rope_params.and_then(|rp| rp.get("rope_theta")) {
            Some(v) => v
                .as_f64()
                .ok_or_else(|| invalid("invalid rope_parameters.rope_theta"))?
                as f32,
            None => opt_f32(text, "rope_theta", 10_000_000.0)?,
        };
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(invalid("rope_theta must be finite and positive"));
        }
        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .or_else(|| text.get("partial_rotary_factor"))
            .and_then(Value::as_f64)
            .unwrap_or(0.25) as f32;
        if !partial_rotary_factor.is_finite()
            || partial_rotary_factor <= 0.0
            || partial_rotary_factor > 1.0
        {
            return Err(invalid("partial_rotary_factor must be in (0, 1]"));
        }
        let rotary_dim = ((head_dim as f32) * partial_rotary_factor).round() as usize;
        if rotary_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 {
            return Err(invalid(
                "rotary_dim must be an even positive integer <= head_dim",
            ));
        }

        let mrope_section = match rope_params.and_then(|rp| rp.get("mrope_section")) {
            Some(arr) => {
                let items = arr
                    .as_array()
                    .filter(|a| a.len() == 3)
                    .ok_or_else(|| invalid("mrope_section must be a 3-element integer array"))?;
                [
                    items[0]
                        .as_u64()
                        .ok_or_else(|| invalid("invalid mrope_section[0]"))?
                        as usize,
                    items[1]
                        .as_u64()
                        .ok_or_else(|| invalid("invalid mrope_section[1]"))?
                        as usize,
                    items[2]
                        .as_u64()
                        .ok_or_else(|| invalid("invalid mrope_section[2]"))?
                        as usize,
                ]
            }
            None => [11, 11, 10],
        };

        let hc_count = opt_usize(text, "hc_count", 4)?;
        let hc_lowrank = opt_usize(text, "hc_lowrank", 256)?;

        let linear_conv_kernel_dim = opt_usize(text, "linear_conv_kernel_dim", 4)?;
        let linear_key_head_dim = opt_usize(text, "linear_key_head_dim", 128)?;
        let linear_value_head_dim = opt_usize(text, "linear_value_head_dim", 128)?;
        let linear_num_key_heads = opt_usize(text, "linear_num_key_heads", 16)?;
        let linear_num_value_heads = opt_usize(text, "linear_num_value_heads", 32)?;
        if linear_key_head_dim > 128 || linear_num_value_heads % linear_num_key_heads != 0 {
            return Err(invalid("qwen4_moe unsupported linear attention geometry"));
        }

        let output_gate_use_sigmoid = match text.get("output_gate_type").and_then(Value::as_str) {
            Some("sigmoid") => true,
            Some("silu") | None => false,
            Some(other) => {
                return Err(invalid(format!(
                    "unsupported qwen4_moe output_gate_type {other:?}"
                )))
            }
        };

        let num_experts = req_usize(text, "num_experts")?;
        let num_experts_per_tok = req_usize(text, "num_experts_per_tok")?;
        let moe_intermediate_size = req_usize(text, "moe_intermediate_size")?;
        let shared_expert_intermediate_size = opt_usize(
            text,
            "shared_expert_intermediate_size",
            moe_intermediate_size,
        )?;
        let norm_topk_prob = text
            .get("norm_topk_prob")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if num_experts > 1024 || num_experts_per_tok > num_experts {
            return Err(invalid("qwen4_moe unsupported expert count or top_k"));
        }

        let indexer_n_heads = opt_usize(text, "indexer_n_heads", 4)?;
        let indexer_kv_heads = opt_usize(text, "indexer_kv_heads", 1)?;
        let indexer_head_dim = opt_usize(text, "indexer_head_dim", 128)?;
        let indexer_budget = opt_usize(text, "indexer_budget", 2048)?;
        let indexer_compress_ratio = opt_usize(text, "indexer_compress_ratio", 4)?;
        if indexer_kv_heads != 1
            || rotary_dim > indexer_head_dim
            || indexer_budget % indexer_compress_ratio != 0
        {
            return Err(invalid("qwen4_moe invalid QSA indexer configuration"));
        }

        let ple_layer_ids = match text.get("ple_layer_ids") {
            None | Some(Value::Null) => Vec::new(),
            Some(v) => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| invalid("ple_layer_ids must be an integer array"))?;
                let mut ids = Vec::with_capacity(arr.len());
                for item in arr {
                    let id = item
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .filter(|&n| n >= 1 && n <= num_hidden_layers)
                        .ok_or_else(|| {
                            invalid("ple_layer_ids entry out of 1..=num_hidden_layers")
                        })?;
                    ids.push(id);
                }
                ids
            }
        };
        let ple_embed_dim = opt_usize(text, "ple_embed_dim", hidden_size)?;
        let ple_conv_kernel_size = opt_usize(text, "ple_conv_kernel_size", 4)?;
        let ngram_size = opt_usize(text, "ngram_size", 3)?;
        let heads_per_ngram = opt_usize(text, "heads_per_ngram", 8)?;
        if ngram_size < 2 {
            return Err(invalid("qwen4_moe ngram_size must be >= 2"));
        }
        let ngram_heads = (ngram_size - 1) * heads_per_ngram;
        if !ple_layer_ids.is_empty() && ple_embed_dim % ngram_heads != 0 {
            return Err(invalid(
                "ple_embed_dim must be divisible by (ngram_size - 1) * heads_per_ngram",
            ));
        }
        let ngram_vocab_size_base = opt_u64(text, "ngram_vocab_size_base", 20_000_000)?;
        let make_ngram_vocab_size_divisible_by =
            opt_u64(text, "make_ngram_vocab_size_divisible_by", 128)?;
        let split_ngram_parts = opt_usize(text, "split_ngram_parts", 512)?;
        let seed = opt_u64(text, "seed", 1234)?;

        let eos_token_id = match text
            .get("eos_token_id")
            .or_else(|| root.get("eos_token_id"))
        {
            Some(Value::Number(n)) => n
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| invalid("invalid eos_token_id"))?,
            Some(Value::Array(arr)) => arr
                .first()
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| invalid("invalid eos_token_id array"))?,
            _ => 0,
        };

        let tie_word_embeddings = text
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let max_position_embeddings = req_usize(text, "max_position_embeddings")?;
        if max_context == 0 || max_context > max_position_embeddings {
            return Err(invalid(format!(
                "max_context {max_context} out of range 1..={max_position_embeddings}"
            )));
        }

        let language_model_only = root
            .get("language_model_only")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let vision = if !language_model_only {
            match root.get("vision_config").filter(|v| v.is_object()) {
                Some(vis_json) => Some(Qwen4VisionConfig::from_json(vis_json, hidden_size)?),
                None => None,
            }
        } else {
            None
        };
        let opt_tok = |k: &str| -> Option<u32> {
            root.get(k)
                .or_else(|| text.get(k))
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
        };
        let image_token_id = opt_tok("image_token_id");
        let video_token_id = opt_tok("video_token_id");
        let vision_start_token_id = opt_tok("vision_start_token_id");
        let vision_end_token_id = opt_tok("vision_end_token_id");

        Ok(Self {
            model_prefix,
            root_model_type: root_type.to_string(),
            vocab_size,
            hidden_size,
            num_hidden_layers,
            layer_types,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            rotary_dim,
            mrope_section,
            hc_count,
            hc_lowrank,
            linear_conv_kernel_dim,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_num_key_heads,
            linear_num_value_heads,
            output_gate_use_sigmoid,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            norm_topk_prob,
            indexer_n_heads,
            indexer_kv_heads,
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by,
            split_ngram_parts,
            seed,
            eos_token_id,
            tie_word_embeddings,
            max_position_embeddings,
            max_context,
            vision,
            image_token_id,
            video_token_id,
            vision_start_token_id,
            vision_end_token_id,
        })
    }

    /// Total width across all hyper-connection residual streams (`hc_count * hidden_size`).
    pub fn hc_hidden_size(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    /// Key projection width of linear attention (`linear_num_key_heads * linear_key_head_dim`).
    pub fn linear_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    /// Value projection width of linear attention (`linear_num_value_heads * linear_value_head_dim`).
    pub fn linear_value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Combined QKV convolution channels for linear attention (`2 * key_dim + value_dim`).
    pub fn linear_conv_dim(&self) -> usize {
        2 * self.linear_key_dim() + self.linear_value_dim()
    }

    /// Total hashed n-gram heads per PLE layer (`(ngram_size - 1) * heads_per_ngram`).
    pub fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Embedding width per hashed n-gram head (`ple_embed_dim / ngram_heads`).
    pub fn head_dim_per_ngram(&self) -> usize {
        self.ple_embed_dim / self.ngram_heads()
    }

    /// PLE layer index (`0..ple_layer_ids.len()`) for zero-based `layer_idx`, if present.
    pub fn ple_layer_index(&self, layer_idx: usize) -> Option<usize> {
        let one_based = layer_idx + 1;
        self.ple_layer_ids.iter().position(|&id| id == one_based)
    }

    /// Dilated conv history length for PLE (`(ple_conv_kernel_size - 1) * ngram_size`).
    pub fn ple_short_conv_state_len(&self) -> usize {
        (self.ple_conv_kernel_size - 1) * self.ngram_size
    }
}

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// Deterministic odd hash multipliers matching `Qwen4MoeTextNGramEmbedding._build_layer_multipliers`.
pub fn build_ple_layer_multipliers(
    vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u64,
) -> Vec<i64> {
    let max_long: u64 = i64::MAX as u64;
    let multiplier_max = max_long / (vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((index + 1) as u64));
            (2 * (splitmix64(value) % half_bound) + 1) as i64
        })
        .collect()
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3u64;
    while divisor <= value / divisor {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

fn find_nth_prime_after(start: u64, count: usize) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// Build `(head_vocab_sizes, head_offsets, padded_vocab_size)` matching `Qwen4MoeTextNGramEmbedding`.
pub fn build_ple_head_tables(
    ngram_vocab_size_base: u64,
    ngram_heads: usize,
    ple_layer_index: usize,
    divisible_by: u64,
) -> (Vec<i64>, Vec<i64>, u64) {
    let mut vocab_sizes = Vec::with_capacity(ngram_heads);
    let mut offsets = Vec::with_capacity(ngram_heads);
    let mut total: u64 = 0;
    for head_idx in 0..ngram_heads {
        let global_head = ple_layer_index * ngram_heads + head_idx;
        let size = find_nth_prime_after(ngram_vocab_size_base - 1, global_head + 1);
        vocab_sizes.push(size as i64);
        offsets.push(total as i64);
        total += size;
    }
    let padded = total.div_ceil(divisible_by) * divisible_by;
    (vocab_sizes, offsets, padded)
}

/// Compute exact PLE n-gram lookup row IDs `[input_ids.len() * ngram_heads]` and updated
/// `context_len = ngram_size - 1` trailing token history, matching `Qwen4MoeTextNGramEmbedding.forward`.
#[allow(clippy::too_many_arguments)]
pub fn compute_ple_ngram_row_ids(
    input_ids: &[u32],
    prev_context: Option<&[u32]>,
    eos_token_id: u32,
    ngram_size: usize,
    heads_per_ngram: usize,
    layer_multipliers: &[i64],
    head_vocab_sizes: &[i64],
    head_offsets: &[i64],
) -> (Vec<u64>, Vec<u32>) {
    let context_len = ngram_size - 1;
    let mut token_history: Vec<u32> = Vec::with_capacity(context_len + input_ids.len());
    if let Some(ctx) = prev_context {
        if ctx.len() >= context_len {
            token_history.extend_from_slice(&ctx[ctx.len() - context_len..]);
        } else {
            token_history.resize(context_len - ctx.len(), eos_token_id);
            token_history.extend_from_slice(ctx);
        }
    } else {
        token_history.resize(context_len, eos_token_id);
    }
    token_history.extend_from_slice(input_ids);

    // Exact new trailing context of length context_len.
    let new_context = token_history[token_history.len() - context_len..].to_vec();

    let hist_len = token_history.len();
    // Exact `_shift_right_ignore_eos`: segment starts immediately after any strictly prior EOS.
    let mut segment_start = vec![0usize; hist_len];
    let mut last_eos: Option<usize> = None;
    for (pos, &tok) in token_history.iter().enumerate() {
        segment_start[pos] = match last_eos {
            Some(prev) => prev + 1,
            None => 0,
        };
        if tok == eos_token_id {
            last_eos = Some(pos);
        }
    }

    let mut shifted: Vec<Vec<i64>> = Vec::with_capacity(ngram_size);
    for shift in 0..ngram_size {
        let mut row = Vec::with_capacity(hist_len);
        for pos in 0..hist_len {
            let pos_in_seg = pos - segment_start[pos];
            if shift == 0 {
                row.push(i64::from(token_history[pos]));
            } else if pos_in_seg >= shift && pos >= shift {
                row.push(i64::from(token_history[pos - shift]));
            } else {
                row.push(i64::from(eos_token_id));
            }
        }
        shifted.push(row);
    }

    let ngram_heads = (ngram_size - 1) * heads_per_ngram;
    let seq_len = input_ids.len();
    let mut out = vec![0u64; seq_len * ngram_heads];

    for t in 0..seq_len {
        let h_pos = context_len + t;
        for ngram in 2..=ngram_size {
            let start_head = (ngram - 2) * heads_per_ngram;
            let mut mixed = shifted[0][h_pos].wrapping_mul(layer_multipliers[0]);
            for shift in 1..ngram {
                mixed ^= shifted[shift][h_pos].wrapping_mul(layer_multipliers[shift]);
            }
            for local_h in 0..heads_per_ngram {
                let head = start_head + local_h;
                let vs = head_vocab_sizes[head];
                let off = head_offsets[head];
                let row_id = mixed.rem_euclid(vs) + off;
                out[t * ngram_heads + head] = row_id as u64;
            }
        }
    }

    (out, new_context)
}
