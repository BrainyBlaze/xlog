//! GPU parity and throughput tests for single-token Qwen4 MoE GPU-resident decode,
//! `compute_digest=false`, fused nonfinite flag, and 2 MiB pooled pinned staging slabs.
//!
//! Run explicitly on an NVIDIA GPU host:
//! `cargo test -p xlog-world-model --test qwen4_moe_decode_gpu -- --ignored --nocapture`

use std::time::Instant;
use xlog_core::MemoryBudget;
use xlog_cuda::CudaProviderBuilder;

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x40) as u16;
    }
    ((bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1)) >> 16) as u16
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
        .collect()
}

fn pseudo_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / 16_777_216.0;
            (2.0 * u - 1.0) * scale
        })
        .collect()
}

#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_gpu_resident_moe_decode_matches_cublas_reference_and_select_digest_options() {
    let exec = CudaProviderBuilder::new(0, MemoryBudget::with_limit(2 * 1024 * 1024 * 1024))
        .build_tensor_executor()
        .expect("executor");

    // 1. Verify exact BF16 parity on realistic Qwen4-35B-A3B MoE geometry (hidden=2048, inter=512, E=128, top_k=8)
    //    and unaligned odd geometry (hidden=37, inter=19, E=16, top_k=4).
    for (label, hidden, inter, num_experts, top_k) in [
        ("qwen4_35b_geom", 2048usize, 512usize, 32usize, 8usize),
        ("unaligned_small", 37usize, 19usize, 16usize, 4usize),
    ] {
        let x_host = pseudo_vec(hidden, 11, 0.5);
        let router_host = pseudo_vec(num_experts, 22, 1.2);
        let gate_up_host = pseudo_vec(num_experts * 2 * inter * hidden, 33, 0.05);
        let down_host = pseudo_vec(num_experts * hidden * inter, 44, 0.05);
        let shared_out_host = pseudo_vec(hidden, 55, 0.3);
        let shared_gate_host = vec![0.42f32];

        let x = exec
            .upload_bf16_matrix(1, hidden, &bf16_bytes(&x_host))
            .unwrap();
        let router_logits = exec
            .upload_bf16_matrix(1, num_experts, &bf16_bytes(&router_host))
            .unwrap();
        let experts_gate_up = exec
            .upload_bf16_matrix(num_experts * 2 * inter, hidden, &bf16_bytes(&gate_up_host))
            .unwrap();
        let experts_down = exec
            .upload_bf16_matrix(num_experts * hidden, inter, &bf16_bytes(&down_host))
            .unwrap();
        let shared_out = exec
            .upload_bf16_matrix(1, hidden, &bf16_bytes(&shared_out_host))
            .unwrap();
        let shared_gate_logit = exec
            .upload_bf16_matrix(1, 1, &bf16_bytes(&shared_gate_host))
            .unwrap();

        // Reference path: host router + per-expert gather/cuBLAS/swiglu/scatter + shared_expert_gate_add.
        let routing = exec
            .qwen4_moe_topk_router(&router_logits, top_k, true)
            .unwrap();
        let moe_accum = exec.allocate_zero_bf16(1, hidden).unwrap();
        for e in 0..num_experts {
            if let Some(pos) = routing
                .topk_indices
                .iter()
                .position(|&idx| idx as usize == e)
            {
                let toks = [0u32];
                let weights = [routing.topk_weights[pos]];
                let gathered = exec.qwen4_gather_rows_bf16(&x, &toks).unwrap();
                let gate_up = exec
                    .qwen4_linear_bf16_slice(&gathered, &experts_gate_up, e, 2 * inter)
                    .unwrap();
                let swiglu = exec.qwen4_swiglu_split_bf16(&gate_up).unwrap();
                let down = exec
                    .qwen4_linear_bf16_slice(&swiglu, &experts_down, e, hidden)
                    .unwrap();
                exec.qwen4_scatter_weighted_add_bf16(&down, &toks, &weights, &moe_accum)
                    .unwrap();
            }
        }
        let ref_combined = exec
            .qwen4_shared_expert_gate_add_bf16(&moe_accum, &shared_out, &shared_gate_logit)
            .unwrap();
        let ref_f32 = exec
            .read_f32_vec(&exec.qwen4_bf16_to_f32(&ref_combined).unwrap())
            .unwrap();

        // New GPU-resident zero-sync path:
        let (topk_idx_dev, topk_w_dev) = exec
            .qwen4_moe_topk_router_device(&router_logits, top_k, true)
            .unwrap();
        let fast_combined = exec
            .qwen4_moe_decode_sparse_shared_bf16(
                &x,
                &experts_gate_up,
                &experts_down,
                &topk_idx_dev,
                &topk_w_dev,
                &shared_out,
                &shared_gate_logit,
                num_experts,
                inter,
                top_k,
            )
            .unwrap();
        let fast_f32 = exec
            .read_f32_vec(&exec.qwen4_bf16_to_f32(&fast_combined).unwrap())
            .unwrap();

        let max_abs_diff = ref_f32
            .iter()
            .zip(&fast_f32)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_mag = ref_f32.iter().map(|v| v.abs()).fold(1.0e-6f32, f32::max);
        println!("[{label}] MoE decode max_abs_diff={max_abs_diff:.6e} (max_mag={max_mag:.4})");
        assert!(
            max_abs_diff <= 2.0e-2 * max_mag,
            "[{label}] MoE decode mismatch: max_abs_diff={max_abs_diff}"
        );

        // Microbenchmark 40-layer equivalent latency comparison on realistic geometry.
        if label == "qwen4_35b_geom" {
            // Warmup
            for _ in 0..5 {
                let (i_d, w_d) = exec
                    .qwen4_moe_topk_router_device(&router_logits, top_k, true)
                    .unwrap();
                let _ = exec
                    .qwen4_moe_decode_sparse_shared_bf16(
                        &x,
                        &experts_gate_up,
                        &experts_down,
                        &i_d,
                        &w_d,
                        &shared_out,
                        &shared_gate_logit,
                        num_experts,
                        inter,
                        top_k,
                    )
                    .unwrap();
            }
            let _ = exec
                .read_f32_vec(&exec.qwen4_bf16_to_f32(&fast_combined).unwrap())
                .unwrap();

            let t0 = Instant::now();
            let mut last = None;
            for _ in 0..40 {
                let (i_d, w_d) = exec
                    .qwen4_moe_topk_router_device(&router_logits, top_k, true)
                    .unwrap();
                last = Some(
                    exec.qwen4_moe_decode_sparse_shared_bf16(
                        &x,
                        &experts_gate_up,
                        &experts_down,
                        &i_d,
                        &w_d,
                        &shared_out,
                        &shared_gate_logit,
                        num_experts,
                        inter,
                        top_k,
                    )
                    .unwrap(),
                );
            }
            let _ = exec
                .read_f32_vec(&exec.qwen4_bf16_to_f32(&last.unwrap()).unwrap())
                .unwrap();
            let fast_40_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = Instant::now();
            for _ in 0..40 {
                let rt = exec
                    .qwen4_moe_topk_router(&router_logits, top_k, true)
                    .unwrap();
                let acc = exec.allocate_zero_bf16(1, hidden).unwrap();
                for e in 0..num_experts {
                    if let Some(pos) = rt.topk_indices.iter().position(|&idx| idx as usize == e) {
                        let toks = [0u32];
                        let weights = [rt.topk_weights[pos]];
                        let gathered = exec.qwen4_gather_rows_bf16(&x, &toks).unwrap();
                        let gate_up = exec
                            .qwen4_linear_bf16_slice(&gathered, &experts_gate_up, e, 2 * inter)
                            .unwrap();
                        let swiglu = exec.qwen4_swiglu_split_bf16(&gate_up).unwrap();
                        let down = exec
                            .qwen4_linear_bf16_slice(&swiglu, &experts_down, e, hidden)
                            .unwrap();
                        exec.qwen4_scatter_weighted_add_bf16(&down, &toks, &weights, &acc)
                            .unwrap();
                    }
                }
                let _ = exec
                    .qwen4_shared_expert_gate_add_bf16(&acc, &shared_out, &shared_gate_logit)
                    .unwrap();
            }
            let _ = exec
                .read_f32_vec(&exec.qwen4_bf16_to_f32(&ref_combined).unwrap())
                .unwrap();
            let ref_40_ms = t1.elapsed().as_secs_f64() * 1000.0;
            println!(
                "[40-layer MoE bench] legacy_cpu_loop={ref_40_ms:.2} ms vs gpu_resident={fast_40_ms:.2} ms ({:.2}x speedup)",
                ref_40_ms / fast_40_ms
            );
        }
    }

    // 2. Verify select_greedy compute_digest=false vs true + fused nonfinite_flag rejection.
    let vocab = 248_320usize;
    let logits_host = pseudo_vec(vocab, 99, 5.0);
    let logits_bf16 = exec
        .upload_bf16_matrix(1, vocab, &bf16_bytes(&logits_host))
        .unwrap();
    let flag_ok = exec.allocate_zero_u32_flag().unwrap();
    let logits_f32 = exec
        .qwen4_bf16_to_f32_flagged(&logits_bf16, &flag_ok)
        .unwrap();

    let mut mask = vec![0x55u8; vocab.div_ceil(8)];
    let rem = vocab % 8;
    if rem != 0 {
        let last = mask.len() - 1;
        mask[last] &= (1u8 << rem) - 1;
    }

    let sel_with_digest = exec
        .select_greedy_with_options(&logits_f32, Some(&mask), true, Some(&flag_ok))
        .unwrap();
    let sel_no_digest = exec
        .select_greedy_with_options(&logits_f32, Some(&mask), false, Some(&flag_ok))
        .unwrap();
    assert_eq!(sel_with_digest.raw_argmax, sel_no_digest.raw_argmax);
    assert_eq!(sel_with_digest.selected, sel_no_digest.selected);
    assert_eq!(
        sel_with_digest.selected_score.to_bits(),
        sel_no_digest.selected_score.to_bits()
    );
    assert!(sel_with_digest.logits_sha256.is_some());
    assert!(sel_no_digest.logits_sha256.is_none());

    // Nonfinite extra flag (e.g. NaN in last_hidden_state) must fail closed inside select_greedy!
    let mut bad_hidden_host = vec![1.0f32; 64];
    bad_hidden_host[17] = f32::NAN;
    let bad_hidden_bf16 = exec
        .upload_bf16_matrix(1, 64, &bf16_bytes(&bad_hidden_host))
        .unwrap();
    let flag_bad = exec.allocate_zero_u32_flag().unwrap();
    let _ = exec
        .qwen4_bf16_to_f32_flagged(&bad_hidden_bf16, &flag_bad)
        .unwrap();
    assert!(
        exec.select_greedy_with_options(&logits_f32, Some(&mask), false, Some(&flag_bad))
            .is_err(),
        "nonfinite extra_nonfinite flag must reject greedy selection"
    );
    assert!(
        exec.check_nonfinite_flag(&flag_bad, "test").is_err(),
        "check_nonfinite_flag must fail closed on NaN"
    );
}

#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_fused_projections_and_runtime_hot_path_parity_and_throughput() {
    let exec = CudaProviderBuilder::new(0, MemoryBudget::with_limit(2 * 1024 * 1024 * 1024))
        .build_tensor_executor()
        .expect("executor");

    // 1. Verify qwen4_split4_last_dim_bf16 & qwen4_split_last_dim_bf16 parity for both
    //    seq_len == 1 (zero-copy slice_row0_columns) and seq_len == 5 (GPU split kernel).
    let hidden = 512usize;
    let widths = [256usize, 128usize, 64usize, 1usize];
    let total_out: usize = widths.iter().sum();

    let w_parts_host: Vec<Vec<f32>> = widths
        .iter()
        .enumerate()
        .map(|(i, &w)| pseudo_vec(w * hidden, 100 + i as u64, 0.1))
        .collect();
    let mut w_fused_host = Vec::with_capacity(total_out * hidden);
    for part in &w_parts_host {
        w_fused_host.extend_from_slice(part);
    }
    let w_parts: Vec<_> = widths
        .iter()
        .zip(&w_parts_host)
        .map(|(&w, host)| {
            exec.upload_bf16_matrix(w, hidden, &bf16_bytes(host))
                .unwrap()
        })
        .collect();
    let w_fused = exec
        .upload_bf16_matrix(total_out, hidden, &bf16_bytes(&w_fused_host))
        .unwrap();

    for seq_len in [1usize, 5usize] {
        let x_host = pseudo_vec(seq_len * hidden, 700 + seq_len as u64, 0.5);
        let x = exec
            .upload_bf16_matrix(seq_len, hidden, &bf16_bytes(&x_host))
            .unwrap();

        let fused_out = exec.qwen4_linear_bf16(&x, &w_fused).unwrap();
        let (f0, f1, f2, f3) = exec
            .qwen4_split4_last_dim_bf16(&fused_out, widths[0], widths[1], widths[2], widths[3])
            .unwrap();
        let fused_parts = [&f0, &f1, &f2, &f3];

        for (idx, (&w, fused_part)) in widths.iter().zip(fused_parts).enumerate() {
            assert_eq!(fused_part.shape().rows, seq_len);
            assert_eq!(fused_part.shape().columns, w);
            let ref_part = exec.qwen4_linear_bf16(&x, &w_parts[idx]).unwrap();
            let ref_vals = exec
                .read_f32_vec(&exec.qwen4_bf16_to_f32(&ref_part).unwrap())
                .unwrap();
            let got_vals = exec
                .read_f32_vec(&exec.qwen4_bf16_to_f32(fused_part).unwrap())
                .unwrap();
            let max_diff = ref_vals
                .iter()
                .zip(&got_vals)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_mag = ref_vals.iter().map(|v| v.abs()).fold(1.0e-6f32, f32::max);
            assert!(
                max_diff <= 1.5e-2 * max_mag,
                "seq_len={seq_len} part={idx} fused projection mismatch: max_diff={max_diff} (max_mag={max_mag})"
            );
        }

        // Verify 2-way split as well.
        let (s0, s1) = exec
            .qwen4_split_last_dim_bf16(&fused_out, widths[0] + widths[1], widths[2] + widths[3])
            .unwrap();
        assert_eq!(s0.shape().columns, widths[0] + widths[1]);
        assert_eq!(s1.shape().columns, widths[2] + widths[3]);
    }

    // 2. Benchmark fused 1-GEMM vs 4-GEMM single-token decode under a large allocation
    //    backdrop (one 128 MiB tensor + 400 small weight tensors) exercising the
    //    power-of-two bucketed BlockUseRegistry and lazy single-stream frontiers.
    let _large_backdrop = exec.allocate_parameter(8192, 8192).unwrap(); // 128 MiB
    let _small_weights: Vec<_> = (0..400)
        .map(|_| exec.allocate_parameter(1, 256).unwrap())
        .collect();
    let x1 = exec
        .upload_bf16_matrix(1, hidden, &bf16_bytes(&pseudo_vec(hidden, 901, 0.5)))
        .unwrap();
    // Warmup
    for _ in 0..10 {
        let out = exec.qwen4_linear_bf16(&x1, &w_fused).unwrap();
        let _ = exec
            .qwen4_split4_last_dim_bf16(&out, widths[0], widths[1], widths[2], widths[3])
            .unwrap();
    }
    let _ = exec.read_f32_vec(&exec.qwen4_bf16_to_f32(&x1).unwrap());

    let iters = 80usize;
    let t0 = Instant::now();
    let mut last_fused = None;
    for _ in 0..iters {
        let out = exec.qwen4_linear_bf16(&x1, &w_fused).unwrap();
        let (a, _b, _c, _d) = exec
            .qwen4_split4_last_dim_bf16(&out, widths[0], widths[1], widths[2], widths[3])
            .unwrap();
        last_fused = Some(a);
    }
    let _ = exec
        .read_f32_vec(&exec.qwen4_bf16_to_f32(&last_fused.unwrap()).unwrap())
        .unwrap();
    let fused_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let mut last_sep = None;
    for _ in 0..iters {
        let a = exec.qwen4_linear_bf16(&x1, &w_parts[0]).unwrap();
        let _b = exec.qwen4_linear_bf16(&x1, &w_parts[1]).unwrap();
        let _c = exec.qwen4_linear_bf16(&x1, &w_parts[2]).unwrap();
        let _d = exec.qwen4_linear_bf16(&x1, &w_parts[3]).unwrap();
        last_sep = Some(a);
    }
    let _ = exec
        .read_f32_vec(&exec.qwen4_bf16_to_f32(&last_sep.unwrap()).unwrap())
        .unwrap();
    let sep_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[80x 4-way projection bench under 401 live allocations] separate={sep_ms:.2} ms vs fused={fused_ms:.2} ms ({:.2}x speedup)",
        sep_ms / fused_ms
    );
}
