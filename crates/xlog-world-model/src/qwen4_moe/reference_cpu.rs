//! Pure-CPU unit tests and reference numerical verification for Qwen4 MoE text engine.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use safetensors::tensor::{Dtype, TensorView};
use serde_json::json;

use super::config::{
    build_ple_head_tables, build_ple_layer_multipliers, compute_ple_ngram_row_ids, PleStorageMode,
    Qwen4LayerKind, Qwen4TextConfig,
};
use super::delta_snapshot::{
    is_qwen4_delta_snapshot, read_verified_delta_snapshot, write_delta_snapshot,
    Qwen4DeltaParamBytes,
};
use super::loader::Qwen4CheckpointPlan;
use super::vision::{
    compute_multimodal_3d_position_ids, compute_vision_bilinear_interp,
    compute_vision_position_ids, compute_vision_segment_bounds,
};
use super::Qwen4LoopSchedule;

fn temp_test_dir(tag: &str) -> PathBuf {
    let mut dir = std::env::temp_dir();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    dir.push(format!("xlog_qwen4_{tag}_{}_{}", std::process::id(), nanos));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn zero_bf16(shape: &[usize]) -> Vec<u8> {
    let elems: usize = shape.iter().product();
    vec![0u8; elems * 2]
}

fn write_synthetic_qwen4_checkpoint(
    dir: &std::path::Path,
    sharded_ple: bool,
    extra_unexpected_key: Option<&str>,
) -> serde_json::Value {
    let vocab = 64usize;
    let hidden = 16usize;
    let hc_count = 4usize;
    let hc_hidden = hc_count * hidden;
    let hc_lowrank = 8usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 16usize;
    let lin_k_heads = 2usize;
    let lin_v_heads = 4usize;
    let lin_head_dim = 8usize;
    let lin_conv_k = 4usize;
    let lin_conv_dim = 2 * lin_k_heads * lin_head_dim + lin_v_heads * lin_head_dim;
    let lin_v_dim = lin_v_heads * lin_head_dim;
    let num_experts = 4usize;
    let moe_inter = 8usize;
    let sh_inter = 8usize;
    let idx_n_heads = 2usize;
    let idx_kv_heads = 1usize;
    let idx_head_dim = 8usize;
    let ple_embed_dim = 16usize;
    let ngram_size = 3usize;
    let heads_per_ngram = 2usize;
    let ngram_heads = (ngram_size - 1) * heads_per_ngram;
    let ple_head_dim = ple_embed_dim / ngram_heads;
    let ple_base = 31u64;
    let ple_div = 8u64;
    let split_parts = 4usize;

    let config: serde_json::Value = serde_json::from_str(&format!(
        r#"{{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "tie_word_embeddings": false,
        "text_config": {{
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": 1,
            "dtype": "bfloat16",
            "eos_token_id": 2,
            "hc_count": {hc_count},
            "hc_lowrank": {hc_lowrank},
            "head_dim": {head_dim},
            "heads_per_ngram": {heads_per_ngram},
            "hidden_act": "silu",
            "hidden_size": {hidden},
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": {idx_head_dim},
            "indexer_kv_heads": {idx_kv_heads},
            "indexer_n_heads": {idx_n_heads},
            "layer_types": ["linear_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": {lin_conv_k},
            "linear_key_head_dim": {lin_head_dim},
            "linear_num_key_heads": {lin_k_heads},
            "linear_num_value_heads": {lin_v_heads},
            "linear_value_head_dim": {lin_head_dim},
            "make_ngram_vocab_size_divisible_by": {ple_div},
            "max_position_embeddings": 1024,
            "model_type": "qwen4_moe_text",
            "moe_intermediate_size": {moe_inter},
            "ngram_size": {ngram_size},
            "ngram_vocab_size_base": {ple_base},
            "num_attention_heads": {heads},
            "num_experts": {num_experts},
            "num_experts_per_tok": 2,
            "num_hidden_layers": 3,
            "num_key_value_heads": {kv_heads},
            "output_gate_type": "sigmoid",
            "partial_rotary_factor": 0.5,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": {ple_embed_dim},
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-6,
            "rope_parameters": {{
                "mrope_interleaved": true,
                "mrope_section": [2, 1, 1],
                "partial_rotary_factor": 0.5,
                "rope_theta": 10000000,
                "rope_type": "default"
            }},
            "shared_expert_intermediate_size": {sh_inter},
            "split_ngram_parts": {split_parts},
            "tie_word_embeddings": false,
            "vocab_size": {vocab}
        }}
    }}"#
    ))
    .unwrap();
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    let mut shard0: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut shard1: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();

    let add_bf16 = |map: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
                    name: String,
                    shape: Vec<usize>| {
        let data = zero_bf16(&shape);
        map.insert(name, (Dtype::BF16, shape, data));
    };

    let p = "model.language_model.";
    add_bf16(
        &mut shard0,
        format!("{p}embed_tokens.weight"),
        vec![vocab, hidden],
    );
    add_bf16(&mut shard0, "lm_head.weight".into(), vec![vocab, hidden]);
    add_bf16(
        &mut shard0,
        format!("{p}hyper_connection_mixer.hc_norm.weight"),
        vec![hc_hidden],
    );
    add_bf16(
        &mut shard0,
        format!("{p}hyper_connection_mixer.input_mix_weight_down.weight"),
        vec![hc_lowrank, hc_hidden],
    );
    add_bf16(
        &mut shard0,
        format!("{p}hyper_connection_mixer.input_mix_weight_up.weight"),
        vec![hc_hidden, hc_lowrank],
    );

    // Ignored MTP and vision weights must pass validation cleanly.
    add_bf16(
        &mut shard1,
        "mtp.fc_hidden.weight".into(),
        vec![hidden, hidden],
    );
    add_bf16(
        &mut shard1,
        "model.visual.pos_embed.weight".into(),
        vec![16, 16],
    );
    if let Some(extra) = extra_unexpected_key {
        add_bf16(&mut shard1, extra.into(), vec![hidden]);
    }

    for layer_idx in 0..3usize {
        let lp = format!("{p}layers.{layer_idx}");
        let dst = if layer_idx < 2 {
            &mut shard0
        } else {
            &mut shard1
        };
        for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
            add_bf16(dst, format!("{lp}.{hc}.hc_norm.weight"), vec![hc_hidden]);
            add_bf16(
                dst,
                format!("{lp}.{hc}.input_mix_weight_down.weight"),
                vec![hc_lowrank, hc_hidden],
            );
            add_bf16(
                dst,
                format!("{lp}.{hc}.input_mix_weight_up.weight"),
                vec![hc_hidden, hc_lowrank],
            );
            add_bf16(
                dst,
                format!("{lp}.{hc}.block_inject_weight.weight"),
                vec![hc_count, hc_hidden],
            );
        }

        if layer_idx < 2 {
            let la = format!("{lp}.linear_attn");
            add_bf16(
                dst,
                format!("{la}.in_proj_qkv.weight"),
                vec![lin_conv_dim, hidden],
            );
            add_bf16(
                dst,
                format!("{la}.in_proj_z.weight"),
                vec![lin_v_dim, hidden],
            );
            add_bf16(
                dst,
                format!("{la}.in_proj_b.weight"),
                vec![lin_v_heads, hidden],
            );
            add_bf16(
                dst,
                format!("{la}.in_proj_a.weight"),
                vec![lin_v_heads, hidden],
            );
            add_bf16(
                dst,
                format!("{la}.conv1d.weight"),
                vec![lin_conv_dim, 1, lin_conv_k],
            );
            add_bf16(dst, format!("{la}.A_log"), vec![lin_v_heads]);
            add_bf16(dst, format!("{la}.dt_bias"), vec![lin_v_heads]);
            add_bf16(dst, format!("{la}.norm.weight"), vec![lin_head_dim]);
            add_bf16(
                dst,
                format!("{la}.out_proj.weight"),
                vec![hidden, lin_v_dim],
            );
        } else {
            let sa = format!("{lp}.self_attn");
            add_bf16(
                dst,
                format!("{sa}.q_proj.weight"),
                vec![heads * head_dim * 2, hidden],
            );
            add_bf16(
                dst,
                format!("{sa}.k_proj.weight"),
                vec![kv_heads * head_dim, hidden],
            );
            add_bf16(
                dst,
                format!("{sa}.v_proj.weight"),
                vec![kv_heads * head_dim, hidden],
            );
            add_bf16(
                dst,
                format!("{sa}.o_proj.weight"),
                vec![hidden, heads * head_dim],
            );
            add_bf16(dst, format!("{sa}.q_norm.weight"), vec![head_dim]);
            add_bf16(dst, format!("{sa}.k_norm.weight"), vec![head_dim]);
            add_bf16(
                dst,
                format!("{sa}.indexer.index_qk_proj.weight"),
                vec![(idx_n_heads + idx_kv_heads) * idx_head_dim, hidden],
            );
            add_bf16(
                dst,
                format!("{sa}.indexer.q_layernorm.weight"),
                vec![idx_head_dim],
            );
            add_bf16(
                dst,
                format!("{sa}.indexer.k_layernorm.weight"),
                vec![idx_head_dim],
            );
        }

        let mlp = format!("{lp}.mlp");
        add_bf16(dst, format!("{mlp}.gate.weight"), vec![num_experts, hidden]);
        add_bf16(
            dst,
            format!("{mlp}.experts.gate_up_proj"),
            vec![num_experts, 2 * moe_inter, hidden],
        );
        add_bf16(
            dst,
            format!("{mlp}.experts.down_proj"),
            vec![num_experts, hidden, moe_inter],
        );
        add_bf16(
            dst,
            format!("{mlp}.shared_expert.gate_proj.weight"),
            vec![sh_inter, hidden],
        );
        add_bf16(
            dst,
            format!("{mlp}.shared_expert.up_proj.weight"),
            vec![sh_inter, hidden],
        );
        add_bf16(
            dst,
            format!("{mlp}.shared_expert.down_proj.weight"),
            vec![hidden, sh_inter],
        );
        add_bf16(
            dst,
            format!("{mlp}.shared_expert_gate.weight"),
            vec![1, hidden],
        );

        if layer_idx == 1 {
            let ple = format!("{lp}.ple");
            add_bf16(
                dst,
                format!("{ple}.key_proj.weight"),
                vec![hc_hidden, ple_embed_dim],
            );
            add_bf16(
                dst,
                format!("{ple}.value_proj.weight"),
                vec![hidden, ple_embed_dim],
            );
            add_bf16(dst, format!("{ple}.norm_key.weight"), vec![hc_hidden]);
            add_bf16(dst, format!("{ple}.norm_query.weight"), vec![hc_hidden]);
            add_bf16(dst, format!("{ple}.norm_conv.weight"), vec![hc_hidden]);
            add_bf16(dst, format!("{ple}.conv1d.weight"), vec![hc_hidden, 1, 4]);
            let (vs, offs, padded) = build_ple_head_tables(ple_base, ngram_heads, 0, ple_div);
            let mult = build_ple_layer_multipliers(vocab, ngram_size, 0, 1234);
            let to_i64_bytes =
                |v: &[i64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            dst.insert(
                format!("{ple}.ple_embedding.layer_multipliers"),
                (Dtype::I64, vec![ngram_size], to_i64_bytes(&mult)),
            );
            dst.insert(
                format!("{ple}.ple_embedding.ngram_heads_vocab_sizes"),
                (Dtype::I64, vec![ngram_heads], to_i64_bytes(&vs)),
            );
            dst.insert(
                format!("{ple}.ple_embedding.ngram_heads_offsets"),
                (Dtype::I64, vec![ngram_heads], to_i64_bytes(&offs)),
            );
            if sharded_ple {
                let rows_per_shard = (padded / split_parts as u64) as usize;
                for s in 0..split_parts {
                    add_bf16(
                        &mut shard1,
                        format!("{ple}.ple_embedding.ngram_embedding.shard_{s}.weight"),
                        vec![rows_per_shard, ple_head_dim],
                    );
                }
            } else {
                add_bf16(
                    &mut shard1,
                    format!("{ple}.ple_embedding.ngram_embedding.weight"),
                    vec![padded as usize, ple_head_dim],
                );
            }
        }
    }

    let mut weight_map = serde_json::Map::new();
    for (shard_file, tensors) in [
        ("model-00001-of-00002.safetensors", &shard0),
        ("model-00002-of-00002.safetensors", &shard1),
    ] {
        let mut views = BTreeMap::new();
        for (name, (dtype, shape, bytes)) in tensors {
            views.insert(
                name.as_str(),
                TensorView::new(*dtype, shape.clone(), bytes.as_slice()).unwrap(),
            );
            weight_map.insert(name.clone(), json!(shard_file));
        }
        let serialized = safetensors::tensor::serialize(&views, None).unwrap();
        fs::write(dir.join(shard_file), serialized).unwrap();
    }
    let index = json!({ "weight_map": weight_map });
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index).unwrap(),
    )
    .unwrap();
    config
}

#[test]
fn parses_full_35b_a3b_config_and_matches_golden_ple_tables_and_hashes() {
    let mut layer_types = Vec::with_capacity(40);
    for i in 0..40 {
        layer_types.push(if (i + 1) % 4 == 0 {
            "full_attention"
        } else {
            "linear_attention"
        });
    }
    let layer_types_json = serde_json::to_string(&layer_types).unwrap();
    let cfg_json: serde_json::Value = serde_json::from_str(&format!(
        r#"{{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "tie_word_embeddings": false,
        "text_config": {{
            "attention_bias": false,
            "attention_dropout": 0.0,
            "dtype": "bfloat16",
            "eos_token_id": 248044,
            "hc_count": 4,
            "hc_lowrank": 256,
            "head_dim": 256,
            "heads_per_ngram": 8,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "layer_types": {layer_types_json},
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "make_ngram_vocab_size_divisible_by": 512,
            "max_position_embeddings": 1048576,
            "model_type": "qwen4_moe_text",
            "moe_intermediate_size": 512,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10000000,
            "num_attention_heads": 16,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 40,
            "num_key_value_heads": 2,
            "output_gate_type": "sigmoid",
            "partial_rotary_factor": 0.25,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-6,
            "rope_parameters": {{
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default"
            }},
            "shared_expert_intermediate_size": 512,
            "split_ngram_parts": 128,
            "tie_word_embeddings": false,
            "vocab_size": 248320
        }}
    }}"#
    ))
    .unwrap();

    let cfg = Qwen4TextConfig::from_json(&cfg_json, 32768).unwrap();
    assert_eq!(cfg.model_prefix, "model.language_model.");
    assert_eq!(cfg.rotary_dim, 64);
    assert_eq!(cfg.hc_hidden_size(), 8192);
    assert_eq!(cfg.linear_conv_dim(), 8192);
    assert_eq!(cfg.linear_value_dim(), 4096);
    assert_eq!(cfg.ngram_heads(), 16);
    assert_eq!(cfg.head_dim_per_ngram(), 128);
    assert_eq!(cfg.ple_short_conv_state_len(), 9);
    assert!(cfg.output_gate_use_sigmoid);
    assert!(cfg.norm_topk_prob);
    assert_eq!(cfg.ple_layer_index(0), None);
    assert_eq!(cfg.ple_layer_index(1), Some(0));
    assert_eq!(cfg.layer_types[0], Qwen4LayerKind::LinearAttention);
    assert_eq!(cfg.layer_types[3], Qwen4LayerKind::FullAttention);

    let mult = build_ple_layer_multipliers(cfg.vocab_size, cfg.ngram_size, 0, cfg.seed);
    assert_eq!(
        mult,
        vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
    );

    let (vs, offs, padded) = build_ple_head_tables(
        cfg.ngram_vocab_size_base,
        cfg.ngram_heads(),
        0,
        cfg.make_ngram_vocab_size_divisible_by,
    );
    assert_eq!(padded, 160_003_584);
    assert_eq!(padded / cfg.split_ngram_parts as u64, 1_250_028);

    // Golden check against reference Python Qwen4MoeTextNGramEmbedding including EOS resets.
    let seq = [10u32, 20, 248_044, 30, 40];
    let (full_rows, full_ctx) = compute_ple_ngram_row_ids(
        &seq,
        None,
        cfg.eos_token_id,
        cfg.ngram_size,
        cfg.heads_per_ngram,
        &mult,
        &vs,
        &offs,
    );
    assert_eq!(full_ctx, vec![30, 40]);
    assert_eq!(
        &full_rows[0..4],
        &[5_034_035, 15_106_116, 23_687_950, 32_831_337]
    );
    assert_eq!(
        &full_rows[16..20],
        &[2_576_470, 13_502_223, 29_878_907, 32_163_675]
    );
    assert_eq!(
        &full_rows[32..36],
        &[372_247, 14_984_337, 29_363_104, 37_096_898]
    );
    assert_eq!(
        &full_rows[48..52],
        &[7_504_151, 12_174_247, 28_605_638, 31_139_916]
    );
    assert_eq!(
        &full_rows[64 + 8..64 + 12],
        &[82_018_282, 90_958_602, 106_408_538, 111_101_573]
    );

    // Chunked streaming (prefill [10, 20] + decode 1 token at a time) must be bit-identical.
    let (r0, mut ctx) = compute_ple_ngram_row_ids(
        &seq[..2],
        None,
        cfg.eos_token_id,
        cfg.ngram_size,
        cfg.heads_per_ngram,
        &mult,
        &vs,
        &offs,
    );
    let mut streamed = r0;
    for &tok in &seq[2..] {
        let (rk, next_ctx) = compute_ple_ngram_row_ids(
            &[tok],
            Some(&ctx),
            cfg.eos_token_id,
            cfg.ngram_size,
            cfg.heads_per_ngram,
            &mult,
            &vs,
            &offs,
        );
        streamed.extend_from_slice(&rk);
        ctx = next_ctx;
    }
    assert_eq!(streamed, full_rows);
    assert_eq!(ctx, full_ctx);
}

#[test]
fn checkpoint_plan_validates_sharded_and_unsharded_ple_and_vram_accounting() {
    let dir_sharded = temp_test_dir("sharded");
    write_synthetic_qwen4_checkpoint(&dir_sharded, true, None);

    let host_plan =
        Qwen4CheckpointPlan::open(&dir_sharded, 128, PleStorageMode::HostPinned).unwrap();
    let dev_plan = Qwen4CheckpointPlan::open(&dir_sharded, 128, PleStorageMode::Device).unwrap();
    let (_, _, padded) = build_ple_head_tables(31, 4, 0, 8);
    let ple_bytes = padded * (16 / 4) * 2;
    assert_eq!(
        dev_plan.vram_weight_bytes - host_plan.vram_weight_bytes,
        ple_bytes
    );

    let dir_single = temp_test_dir("single");
    write_synthetic_qwen4_checkpoint(&dir_single, false, None);
    let single_dev = Qwen4CheckpointPlan::open(&dir_single, 128, PleStorageMode::Device).unwrap();
    assert_eq!(single_dev.vram_weight_bytes, dev_plan.vram_weight_bytes);

    // Unexpected non-MTP/non-vision key must fail closed.
    let dir_bad = temp_test_dir("bad_key");
    write_synthetic_qwen4_checkpoint(&dir_bad, true, Some("stray.mystery.weight"));
    assert!(Qwen4CheckpointPlan::open(&dir_bad, 128, PleStorageMode::HostPinned).is_err());

    let _ = fs::remove_dir_all(&dir_sharded);
    let _ = fs::remove_dir_all(&dir_single);
    let _ = fs::remove_dir_all(&dir_bad);
}

#[test]
fn loop_schedule_indexes_repeated_middle_layers_by_layer_and_pass() {
    let single = Qwen4LoopSchedule::single_pass(40);
    assert_eq!(single.steps.len(), 40);
    assert!(single
        .steps
        .iter()
        .enumerate()
        .all(|(i, &(l, p))| l == i && p == 0));

    let looped = Qwen4LoopSchedule::with_repeated_range(40, 12, 28, 3).unwrap();
    assert_eq!(looped.steps.len(), 40 + 16 * 2);
    // Prefix 0..12 has pass 0.
    assert_eq!(looped.steps[11], (11, 0));
    // First pass through 12..28.
    assert_eq!(looped.steps[12], (12, 0));
    assert_eq!(looped.steps[27], (27, 0));
    // Second and third passes through 12..28 get distinct loop_pass indices 1 and 2.
    assert_eq!(looped.steps[28], (12, 1));
    assert_eq!(looped.steps[43], (27, 1));
    assert_eq!(looped.steps[44], (12, 2));
    assert_eq!(looped.steps[59], (27, 2));
    // Suffix 28..40 has pass 0.
    assert_eq!(looped.steps[60], (28, 0));
    assert_eq!(looped.steps[71], (39, 0));
}

#[test]
fn cpu_deltanet_recurrent_prefill_matches_step_by_step_decode_and_mrope_interleaving() {
    // Verify recurrent Gated DeltaNet FP32 state law matches prefill == token-by-token decode.
    let head_k = 4usize;
    let head_v = 4usize;
    let seq = 5usize;
    let mut q = vec![vec![0.0f32; head_k]; seq];
    let mut k = vec![vec![0.0f32; head_k]; seq];
    let mut v = vec![vec![0.0f32; head_v]; seq];
    let mut g = vec![0.0f32; seq];
    let mut beta = vec![0.0f32; seq];
    for t in 0..seq {
        for i in 0..head_k {
            q[t][i] = ((t * 7 + i * 3) as f32 * 0.17).sin();
            k[t][i] = ((t * 5 + i * 11) as f32 * 0.13).cos();
        }
        for j in 0..head_v {
            v[t][j] = ((t * 3 + j * 13) as f32 * 0.19).sin();
        }
        g[t] = -0.15 * (1.0 + t as f32 * 0.1);
        beta[t] = 1.0 / (1.0 + (-(0.2 * t as f32 - 0.4)).exp());
    }

    let run_scan = |state: &mut Vec<f32>, range: std::ops::Range<usize>| -> Vec<Vec<f32>> {
        let mut outs = Vec::new();
        for t in range {
            let q_norm: f32 = (q[t].iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            let k_norm: f32 = (k[t].iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            let q_t: Vec<f32> = q[t]
                .iter()
                .map(|x| x / q_norm / (head_k as f32).sqrt())
                .collect();
            let k_t: Vec<f32> = k[t].iter().map(|x| x / k_norm).collect();
            let decay = g[t].exp();
            for s in state.iter_mut() {
                *s *= decay;
            }
            let mut kv_mem = vec![0.0f32; head_v];
            for i in 0..head_k {
                for j in 0..head_v {
                    kv_mem[j] += state[i * head_v + j] * k_t[i];
                }
            }
            for i in 0..head_k {
                for j in 0..head_v {
                    let delta = (v[t][j] - kv_mem[j]) * beta[t];
                    state[i * head_v + j] += k_t[i] * delta;
                }
            }
            let mut out = vec![0.0f32; head_v];
            for i in 0..head_k {
                for j in 0..head_v {
                    out[j] += state[i * head_v + j] * q_t[i];
                }
            }
            outs.push(out);
        }
        outs
    };

    let mut state_full = vec![0.0f32; head_k * head_v];
    let out_full = run_scan(&mut state_full, 0..seq);

    let mut state_inc = vec![0.0f32; head_k * head_v];
    let mut out_inc = run_scan(&mut state_inc, 0..3);
    out_inc.extend(run_scan(&mut state_inc, 3..4));
    out_inc.extend(run_scan(&mut state_inc, 4..5));

    assert_eq!(out_full, out_inc);
    assert_eq!(state_full, state_inc);

    // Verify interleaved 3D M-RoPE axis selection matches [11, 11, 10] across 32 pairs.
    let sec_h = 11usize;
    let sec_w = 10usize;
    let mut counts = [0usize; 3];
    for pair in 0..32usize {
        let axis = if pair % 3 == 1 && pair < sec_h * 3 {
            1
        } else if pair % 3 == 2 && pair < sec_w * 3 {
            2
        } else {
            0
        };
        counts[axis] += 1;
    }
    // Exactly 11 T, 11 H, 10 W pairs summing to 32 (rotary_dim = 64).
    assert_eq!(counts, [11, 11, 10]);
}

#[test]
fn vision_bilinear_interp_positions_and_segment_bounds_match_reference() {
    let grid_thw = [[1usize, 4, 6]];
    let pos = compute_vision_position_ids(&grid_thw, 2).unwrap();
    assert_eq!(pos.len(), 24 * 2);
    // Block-major order over 2x2 merge blocks: (0,0), (0,1), (1,0), (1,1), (0,2), (0,3)...
    assert_eq!(&pos[0..12], &[0, 0, 0, 1, 1, 0, 1, 1, 0, 2, 0, 3]);
    assert_eq!(&pos[pos.len() - 4..], &[3, 4, 3, 5]);

    let (idxs, wts) = compute_vision_bilinear_interp(&grid_thw, 48, 2).unwrap();
    assert_eq!(idxs.len(), 24 * 4);
    assert_eq!(wts.len(), 24 * 4);
    assert_eq!(&idxs[0..4], &[0, 1, 48, 49]);
    assert_eq!(&idxs[4..8], &[9, 10, 57, 58]);
    assert_eq!(&idxs[8..12], &[720, 721, 768, 769]);
    assert_eq!(&idxs[12..16], &[729, 730, 777, 778]);
    let approx = |a: f32, b: f32| (a - b).abs() < 1e-5;
    assert!(approx(wts[0], 1.0) && approx(wts[1], 0.0));
    assert!(approx(wts[4], 0.6) && approx(wts[5], 0.4));
    assert!(approx(wts[8], 1.0 / 3.0) && approx(wts[10], 2.0 / 3.0));
    assert!(
        approx(wts[12], 0.2)
            && approx(wts[13], 2.0 / 15.0)
            && approx(wts[14], 0.4)
            && approx(wts[15], 4.0 / 15.0)
    );

    // Multi-frame video splits attention segments per frame (merge_temporal = false).
    let video_bounds = compute_vision_segment_bounds(&[[2, 4, 4]], 2).unwrap();
    assert_eq!(video_bounds.len(), 32 * 2);
    assert_eq!(&video_bounds[0..2], &[0, 16]);
    assert_eq!(&video_bounds[15 * 2..16 * 2], &[0, 16]);
    assert_eq!(&video_bounds[16 * 2..17 * 2], &[16, 32]);
    assert_eq!(&video_bounds[31 * 2..32 * 2], &[16, 32]);
}

#[test]
fn multimodal_3d_mrope_positions_auto_and_explicit_spans_match_reference() {
    let img_tok = 248_056u32;
    let tokens = vec![
        10, 11, img_tok, img_tok, img_tok, img_tok, img_tok, img_tok, 12, 13,
    ];
    let grid = [[1usize, 4, 6]];

    let (pos_auto, dst_auto, delta_auto) =
        compute_multimodal_3d_position_ids(&tokens, Some(img_tok), None, &grid, 2).unwrap();
    let (pos_exp, dst_exp, delta_exp) =
        compute_multimodal_3d_position_ids(&tokens, Some(img_tok), Some(&[(2, 8)]), &grid, 2)
            .unwrap();
    assert_eq!(pos_auto, pos_exp);
    assert_eq!(dst_auto, dst_exp);
    assert_eq!(delta_auto, delta_exp);

    let seq = tokens.len();
    assert_eq!(&pos_auto[0..seq], &[0, 1, 2, 2, 2, 2, 2, 2, 5, 6]);
    assert_eq!(&pos_auto[seq..2 * seq], &[0, 1, 2, 2, 2, 3, 3, 3, 5, 6]);
    assert_eq!(&pos_auto[2 * seq..3 * seq], &[0, 1, 2, 3, 4, 2, 3, 4, 5, 6]);
    assert_eq!(dst_auto, vec![2, 3, 4, 5, 6, 7]);
    assert_eq!(delta_auto, -3);

    // Mismatched span length must fail closed.
    assert!(
        compute_multimodal_3d_position_ids(&tokens, Some(img_tok), Some(&[(2, 7)]), &grid, 2,)
            .is_err()
    );
}

#[test]
fn checkpoint_plan_validates_multimodal_vision_weights_and_vram_accounting() {
    let dir = temp_test_dir("multimodal_vit");
    write_synthetic_qwen4_checkpoint(&dir, true, None);
    let base_plan = Qwen4CheckpointPlan::open(&dir, 128, PleStorageMode::HostPinned).unwrap();
    assert!(!base_plan.load_vision);

    // Augment config.json with vision_config and write all visual tensors into a 3rd shard.
    let mut cfg: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
    cfg["image_token_id"] = json!(50);
    cfg["video_token_id"] = json!(51);
    cfg["vision_config"] = json!({
        "depth": 2,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 16,
        "in_channels": 3,
        "intermediate_size": 32,
        "model_type": "qwen4_moe_vision",
        "num_heads": 2,
        "num_position_embeddings": 16,
        "out_hidden_size": 16,
        "patch_size": 2,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let vh = 16usize;
    let vi = 32usize;
    let mh = vh * 4;
    let mut vis_tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut add = |name: String, shape: Vec<usize>| {
        let data = zero_bf16(&shape);
        vis_tensors.insert(name, (Dtype::BF16, shape, data));
    };
    add(
        "model.visual.patch_embed.proj.weight".into(),
        vec![vh, 3, 2, 2, 2],
    );
    add("model.visual.patch_embed.proj.bias".into(), vec![vh]);
    add("model.visual.pos_embed.weight".into(), vec![16, vh]);
    for b in 0..2 {
        let bp = format!("model.visual.blocks.{b}");
        add(format!("{bp}.norm1.weight"), vec![vh]);
        add(format!("{bp}.norm1.bias"), vec![vh]);
        add(format!("{bp}.attn.qkv.weight"), vec![3 * vh, vh]);
        add(format!("{bp}.attn.qkv.bias"), vec![3 * vh]);
        add(format!("{bp}.attn.proj.weight"), vec![vh, vh]);
        add(format!("{bp}.attn.proj.bias"), vec![vh]);
        add(format!("{bp}.norm2.weight"), vec![vh]);
        add(format!("{bp}.norm2.bias"), vec![vh]);
        add(format!("{bp}.mlp.linear_fc1.weight"), vec![vi, vh]);
        add(format!("{bp}.mlp.linear_fc1.bias"), vec![vi]);
        add(format!("{bp}.mlp.linear_fc2.weight"), vec![vh, vi]);
        add(format!("{bp}.mlp.linear_fc2.bias"), vec![vh]);
    }
    add("model.visual.merger.norm.weight".into(), vec![vh]);
    add("model.visual.merger.norm.bias".into(), vec![vh]);
    add("model.visual.merger.linear_fc1.weight".into(), vec![mh, mh]);
    add("model.visual.merger.linear_fc1.bias".into(), vec![mh]);
    add("model.visual.merger.linear_fc2.weight".into(), vec![16, mh]);
    add("model.visual.merger.linear_fc2.bias".into(), vec![16]);

    let vis_bytes: u64 = vis_tensors.values().map(|(_, _, b)| b.len() as u64).sum();
    let mut views = BTreeMap::new();
    let mut idx_json: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("model.safetensors.index.json")).unwrap())
            .unwrap();
    let wm = idx_json["weight_map"].as_object_mut().unwrap();
    for (name, (dtype, shape, bytes)) in &vis_tensors {
        views.insert(
            name.as_str(),
            TensorView::new(*dtype, shape.clone(), bytes.as_slice()).unwrap(),
        );
        wm.insert(name.clone(), json!("model-00003-of-00003.safetensors"));
    }
    fs::write(
        dir.join("model-00003-of-00003.safetensors"),
        safetensors::tensor::serialize(&views, None).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&idx_json).unwrap(),
    )
    .unwrap();

    let mm_plan = Qwen4CheckpointPlan::open(&dir, 128, PleStorageMode::HostPinned).unwrap();
    assert!(mm_plan.load_vision);
    assert_eq!(mm_plan.config.image_token_id, Some(50));
    assert_eq!(
        mm_plan.vram_weight_bytes - base_plan.vram_weight_bytes,
        vis_bytes
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn top_block_vjp_matches_f64_finite_differences_for_token_and_binary_losses() {
    // Exact reference verification of the top-block reverse-mode chain:
    // shared_expert.down_proj -> shared_expert_gate_add -> mlp_hc.inject_add ->
    // final_mixer (grouped (1+w) RMSNorm -> mix_down -> silu(/S) -> mix_up -> sigmoid mean_s) ->
    // lm_head -> CrossEntropy / Binary margin loss.
    let h = 8usize;
    let inter = 6usize;
    let s_cnt = 4usize;
    let mix_rank = 4usize;
    let vocab = 11usize;
    let eps = 1e-6f64;

    let det = |seed: usize, scale: f64| -> f64 { ((seed as f64 * 0.7319 + 0.17).sin()) * scale };
    let sigmoid = |x: f64| -> f64 { 1.0 / (1.0 + (-x).exp()) };

    let mut w_down: Vec<f64> = (0..h * inter).map(|i| det(100 + i, 0.35)).collect();
    let shared_mid: Vec<f64> = (0..inter).map(|i| det(200 + i, 0.8)).collect();
    let moe_out: Vec<f64> = (0..h).map(|i| det(300 + i, 0.5)).collect();
    let h_pre_mlp: Vec<f64> = (0..s_cnt * h).map(|i| det(400 + i, 0.7)).collect();
    let mlp_inject_logits: Vec<f64> = (0..s_cnt).map(|i| det(500 + i, 1.1)).collect();
    let shared_gate_logit: f64 = 0.42;
    let hc_norm_w: Vec<f64> = (0..s_cnt * h).map(|i| det(600 + i, 0.25)).collect();
    let mix_down_w: Vec<f64> = (0..mix_rank * s_cnt * h)
        .map(|i| det(700 + i, 0.3))
        .collect();
    let mix_up_w: Vec<f64> = (0..s_cnt * h * mix_rank)
        .map(|i| det(800 + i, 0.3))
        .collect();
    let lm_head_w: Vec<f64> = (0..vocab * h).map(|i| det(900 + i, 0.4)).collect();

    #[derive(Clone, Copy)]
    enum LossMode {
        Token(usize),
        Binary {
            neg: usize,
            pos: usize,
            outcome: bool,
        },
    }

    let forward_loss =
        |w: &[f64], mode: LossMode| -> (f64, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
            // 1. shared_expert.down_proj + shared_expert_gate_add
            let sh_gate = sigmoid(shared_gate_logit);
            let mut mlp_out = vec![0.0f64; h];
            for row in 0..h {
                let mut dot = 0.0f64;
                for col in 0..inter {
                    dot += w[row * inter + col] * shared_mid[col];
                }
                mlp_out[row] = moe_out[row] + sh_gate * dot;
            }
            // 2. mlp_hc.inject_add
            let mut h_post_mlp = vec![0.0f64; s_cnt * h];
            for s in 0..s_cnt {
                let inj = 2.0 * sigmoid(mlp_inject_logits[s] / s_cnt as f64);
                for c in 0..h {
                    h_post_mlp[s * h + c] = h_pre_mlp[s * h + c] + mlp_out[c] * inj;
                }
            }
            // 3. final_mixer grouped (1 + w) RMSNorm over each stream of width h
            let mut normed = vec![0.0f64; s_cnt * h];
            for s in 0..s_cnt {
                let base = s * h;
                let sq: f64 = (0..h).map(|c| h_post_mlp[base + c].powi(2)).sum();
                let inv_rms = 1.0 / (sq / h as f64 + eps).sqrt();
                for c in 0..h {
                    normed[base + c] = h_post_mlp[base + c] * inv_rms * (1.0 + hc_norm_w[base + c]);
                }
            }
            // 4. mix_down -> silu(/S) -> mix_up
            let mut down = vec![0.0f64; mix_rank];
            for r in 0..mix_rank {
                let mut acc = 0.0;
                for j in 0..s_cnt * h {
                    acc += mix_down_w[r * (s_cnt * h) + j] * normed[j];
                }
                down[r] = acc;
            }
            let act: Vec<f64> = down
                .iter()
                .map(|&d| {
                    let y = d / s_cnt as f64;
                    y * sigmoid(y)
                })
                .collect();
            let mut mix_logits = vec![0.0f64; s_cnt * h];
            for i in 0..s_cnt * h {
                let mut acc = 0.0;
                for r in 0..mix_rank {
                    acc += mix_up_w[i * mix_rank + r] * act[r];
                }
                mix_logits[i] = acc;
            }
            // 5. hc_mix_streams
            let mut last_hidden = vec![0.0f64; h];
            for c in 0..h {
                let mut acc = 0.0;
                for s in 0..s_cnt {
                    let idx = s * h + c;
                    acc += sigmoid(mix_logits[idx]) * normed[idx];
                }
                last_hidden[c] = acc / s_cnt as f64;
            }
            // 6. lm_head
            let mut logits = vec![0.0f64; vocab];
            for v in 0..vocab {
                let mut acc = 0.0;
                for c in 0..h {
                    acc += lm_head_w[v * h + c] * last_hidden[c];
                }
                logits[v] = acc;
            }
            // 7. Loss
            let loss = match mode {
                LossMode::Token(target) => {
                    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let sum_exp: f64 = logits.iter().map(|&x| (x - max_l).exp()).sum();
                    max_l - logits[target] + sum_exp.ln()
                }
                LossMode::Binary { neg, pos, outcome } => {
                    let a = logits[pos] - logits[neg];
                    let e = (-a.abs()).exp();
                    let signed_margin = if outcome { -a } else { a };
                    signed_margin.max(0.0) + e.ln_1p()
                }
            };
            (loss, logits, h_post_mlp, normed, down, mix_logits)
        };

    for mode in [
        LossMode::Token(4),
        LossMode::Binary {
            neg: 2,
            pos: 7,
            outcome: true,
        },
        LossMode::Binary {
            neg: 2,
            pos: 7,
            outcome: false,
        },
    ] {
        let (_, logits, h_post_mlp, normed, down, mix_logits) = forward_loss(&w_down, mode);

        // Exact analytic VJP matching the 5 CUDA VJP kernels + tensor_loss_f32.
        let mut d_logits = vec![0.0f64; vocab];
        match mode {
            LossMode::Token(target) => {
                let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum_exp: f64 = logits.iter().map(|&x| (x - max_l).exp()).sum();
                for v in 0..vocab {
                    d_logits[v] =
                        (logits[v] - max_l).exp() / sum_exp - if v == target { 1.0 } else { 0.0 };
                }
            }
            LossMode::Binary { neg, pos, outcome } => {
                let a = logits[pos] - logits[neg];
                let e = (-a.abs()).exp();
                let small = e / (1.0 + e);
                let large = 1.0 / (1.0 + e);
                let deriv = if outcome {
                    if a >= 0.0 {
                        -small
                    } else {
                        -large
                    }
                } else if a >= 0.0 {
                    large
                } else {
                    small
                };
                d_logits[pos] = deriv;
                d_logits[neg] = -deriv;
            }
        }

        // qwen4_matvec_t_bf16_f32(d_logits, lm_head)
        let mut d_last_hidden = vec![0.0f64; h];
        for c in 0..h {
            for v in 0..vocab {
                d_last_hidden[c] += d_logits[v] * lm_head_w[v * h + c];
            }
        }

        // qwen4_hc_mix_streams_vjp_f32
        let mut d_normed_direct = vec![0.0f64; s_cnt * h];
        let mut d_mix_logits = vec![0.0f64; s_cnt * h];
        for i in 0..s_cnt * h {
            let c = i % h;
            let g = d_last_hidden[c] / s_cnt as f64;
            let w = sigmoid(mix_logits[i]);
            d_normed_direct[i] = g * w;
            d_mix_logits[i] = g * normed[i] * w * (1.0 - w);
        }

        // qwen4_matvec_t_bf16_f32(d_mix_logits, mix_up)
        let mut d_act = vec![0.0f64; mix_rank];
        for r in 0..mix_rank {
            for i in 0..s_cnt * h {
                d_act[r] += d_mix_logits[i] * mix_up_w[i * mix_rank + r];
            }
        }

        // qwen4_hc_silu_scale_vjp_f32
        let inv_s = 1.0 / s_cnt as f64;
        let mut d_down = vec![0.0f64; mix_rank];
        for r in 0..mix_rank {
            let y = down[r] * inv_s;
            let sig = sigmoid(y);
            d_down[r] = d_act[r] * inv_s * sig * (1.0 + y * (1.0 - sig));
        }

        // qwen4_matvec_t_bf16_f32(d_down, mix_down) + qwen4_add_f32
        let mut d_normed_total = d_normed_direct;
        for j in 0..s_cnt * h {
            for r in 0..mix_rank {
                d_normed_total[j] += d_down[r] * mix_down_w[r * (s_cnt * h) + j];
            }
        }

        // qwen4_rms_norm_one_plus_vjp_f32
        let mut d_h_out = vec![0.0f64; s_cnt * h];
        for s in 0..s_cnt {
            let base = s * h;
            let mut sq = 0.0;
            let mut prod = 0.0;
            for c in 0..h {
                let x = h_post_mlp[base + c];
                let w = 1.0 + hc_norm_w[base + c];
                sq += x * x;
                prod += x * w * d_normed_total[base + c];
            }
            let inv_rms = 1.0 / (sq / h as f64 + eps).sqrt();
            let corr = prod * inv_rms.powi(3) / h as f64;
            for c in 0..h {
                let x = h_post_mlp[base + c];
                let w = 1.0 + hc_norm_w[base + c];
                d_h_out[base + c] = w * d_normed_total[base + c] * inv_rms - x * corr;
            }
        }

        // qwen4_top_shared_down_grad_f32
        let mut grad_analytic = vec![0.0f64; h * inter];
        let sh_gate = sigmoid(shared_gate_logit);
        for row in 0..h {
            let mut d_mlp = 0.0;
            for s in 0..s_cnt {
                let inj = 2.0 * sigmoid(mlp_inject_logits[s] / s_cnt as f64);
                d_mlp += d_h_out[s * h + row] * inj;
            }
            for col in 0..inter {
                grad_analytic[row * inter + col] = (d_mlp * sh_gate) * shared_mid[col];
            }
        }

        // Central finite differences on every element of w_down.
        let fd_eps = 1e-6f64;
        let mut max_err = 0.0f64;
        for idx in 0..w_down.len() {
            let orig = w_down[idx];
            w_down[idx] = orig + fd_eps;
            let l_plus = forward_loss(&w_down, mode).0;
            w_down[idx] = orig - fd_eps;
            let l_minus = forward_loss(&w_down, mode).0;
            w_down[idx] = orig;
            let fd = (l_plus - l_minus) / (2.0 * fd_eps);
            let err = (grad_analytic[idx] - fd).abs();
            max_err = max_err.max(err);
        }
        assert!(
            max_err < 1e-7,
            "analytic top-block VJP diverged from f64 central differences: max_err={max_err}"
        );
    }
}

#[test]
fn delta_snapshot_roundtrip_enforces_no_overwrite_and_sha256_integrity() {
    let dir = temp_test_dir("delta_snapshot");
    let snap_path = dir.join("top_block_delta.safetensors");
    let base_id = [0xABu8; 32];
    let base_dir = dir.join("base_checkpoint");
    let rows = 8usize;
    let cols = 6usize;
    let param = Qwen4DeltaParamBytes {
        rows,
        cols,
        weight_bf16: (0..rows * cols * 2).map(|i| (i % 251) as u8).collect(),
        master_f32: (0..rows * cols * 4)
            .map(|i| ((i * 3) % 251) as u8)
            .collect(),
        first_f32: (0..rows * cols * 4)
            .map(|i| ((i * 5) % 251) as u8)
            .collect(),
        second_f32: (0..rows * cols * 4)
            .map(|i| ((i * 7) % 251) as u8)
            .collect(),
    };
    let app_state = b"caller-state-payload-v1".to_vec();
    let param_name =
        "model.language_model.layers.39.mlp.shared_expert.down_proj.weight".to_string();

    let digest = write_delta_snapshot(
        &snap_path,
        base_id,
        &base_dir,
        PleStorageMode::HostPinned,
        4096,
        7,
        Some((39, param_name.clone(), 7)),
        Some(&param),
        &app_state,
    )
    .unwrap();

    assert!(is_qwen4_delta_snapshot(&snap_path).unwrap());

    // Overwriting an existing snapshot path must fail closed.
    assert!(write_delta_snapshot(
        &snap_path,
        base_id,
        &base_dir,
        PleStorageMode::HostPinned,
        4096,
        7,
        Some((39, param_name.clone(), 7)),
        Some(&param),
        &app_state,
    )
    .is_err());

    // Wrong expected_identity must fail closed.
    let mut wrong_id = digest;
    wrong_id[0] ^= 0x01;
    assert!(read_verified_delta_snapshot(&snap_path, wrong_id).is_err());

    // Valid read restores exact metadata, parameter bytes, AdamW moments, and application_state.
    let verified = read_verified_delta_snapshot(&snap_path, digest).unwrap();
    assert_eq!(verified.metadata.parsed_base_identity().unwrap(), base_id);
    assert_eq!(
        verified.metadata.parsed_ple_storage().unwrap(),
        PleStorageMode::HostPinned
    );
    assert_eq!(verified.metadata.max_context, 4096);
    assert_eq!(verified.metadata.completed_updates, 7);
    assert_eq!(verified.metadata.trainable_layer, Some(39));
    assert_eq!(
        verified.metadata.trainable_param_name.as_deref(),
        Some(param_name.as_str())
    );
    assert_eq!(verified.metadata.trainable_shape, Some([rows, cols]));
    assert_eq!(verified.metadata.optimizer_step, 7);
    assert_eq!(verified.application_state, app_state);
    let restored = verified.param.expect("adapted parameter payload");
    assert_eq!(restored.rows, rows);
    assert_eq!(restored.cols, cols);
    assert_eq!(restored.weight_bf16, param.weight_bf16);
    assert_eq!(restored.master_f32, param.master_f32);
    assert_eq!(restored.first_f32, param.first_f32);
    assert_eq!(restored.second_f32, param.second_f32);

    // 1-bit tamper in serialized file must be rejected against the recorded digest.
    let tampered_path = dir.join("tampered_delta.safetensors");
    let mut raw = fs::read(&snap_path).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0x80;
    fs::write(&tampered_path, &raw).unwrap();
    assert!(read_verified_delta_snapshot(&tampered_path, digest).is_err());

    // Frozen (non-trainable) Qwen4 delta snapshot also round-trips cleanly.
    let frozen_path = dir.join("frozen_delta.safetensors");
    let frozen_digest = write_delta_snapshot(
        &frozen_path,
        base_id,
        &base_dir,
        PleStorageMode::Device,
        2048,
        0,
        None,
        None,
        b"frozen-state",
    )
    .unwrap();
    let frozen = read_verified_delta_snapshot(&frozen_path, frozen_digest).unwrap();
    assert!(frozen.param.is_none());
    assert_eq!(
        frozen.metadata.parsed_ple_storage().unwrap(),
        PleStorageMode::Device
    );
    assert_eq!(frozen.application_state, b"frozen-state");

    // Non-delta SafeTensors file returns false from is_qwen4_delta_snapshot.
    let plain_path = dir.join("plain.safetensors");
    let zeros = zero_bf16(&[2, 2]);
    let mut views = BTreeMap::new();
    views.insert(
        "w",
        TensorView::new(Dtype::BF16, vec![2, 2], &zeros).unwrap(),
    );
    fs::write(
        &plain_path,
        safetensors::tensor::serialize(&views, None).unwrap(),
    )
    .unwrap();
    assert!(!is_qwen4_delta_snapshot(&plain_path).unwrap());

    let _ = fs::remove_dir_all(&dir);
}
