mod common;

use xlog_cuda::kernel_manifest_data::KERNEL_MODULES;
use xlog_cuda::provider::circuit_kernels;
use xlog_ir::semantic_measure::SemiringKind;

#[cfg(feature = "host-io")]
use xlog_cuda::semantic_measure::GpuXgcf;
#[cfg(feature = "host-io")]
use xlog_ir::semantic_measure::{levelize_xgcf, Xgcf, XgcfNodeType};

#[cfg(feature = "host-io")]
fn build_parity_circuit() -> Xgcf {
    // Nodes:
    // 0: Const0, 1: Const1, 2: Lit(+1), 3: Lit(+2), 4: Lit(-3), 5: Lit(+3)
    // 6: Or(3, 4), 7: And(2, 6), 8: Decision(var=2, f=5, t=1), 9: And(8, 2), 10: Or(7, 9, 0)
    let node_type = vec![
        XgcfNodeType::Const0,
        XgcfNodeType::Const1,
        XgcfNodeType::Lit,
        XgcfNodeType::Lit,
        XgcfNodeType::Lit,
        XgcfNodeType::Lit,
        XgcfNodeType::Or,
        XgcfNodeType::And,
        XgcfNodeType::Decision,
        XgcfNodeType::And,
        XgcfNodeType::Or,
    ];
    let mut child_indices = Vec::new();
    let mut child_offsets = Vec::with_capacity(node_type.len() + 1);
    for (idx, ty) in node_type.iter().enumerate() {
        child_offsets.push(child_indices.len() as u32);
        match (idx, ty) {
            (6, XgcfNodeType::Or) => child_indices.extend_from_slice(&[3, 4]),
            (7, XgcfNodeType::And) => child_indices.extend_from_slice(&[2, 6]),
            (9, XgcfNodeType::And) => child_indices.extend_from_slice(&[8, 2]),
            (10, XgcfNodeType::Or) => child_indices.extend_from_slice(&[7, 9, 0]),
            _ => {}
        }
    }
    child_offsets.push(child_indices.len() as u32);
    let lit = vec![0, 0, 1, 2, -3, 3, 0, 0, 0, 0, 0];
    let decision_var = vec![0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0];
    let decision_child_false = vec![0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0];
    let decision_child_true = vec![0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0];
    let roots = vec![10];
    let (level_offsets, level_nodes) = levelize_xgcf(
        &node_type,
        &child_offsets,
        &child_indices,
        &decision_child_false,
        &decision_child_true,
        &roots,
    )
    .expect("levelize parity circuit");
    Xgcf {
        node_type,
        child_offsets,
        child_indices,
        lit,
        decision_var,
        decision_child_false,
        decision_child_true,
        roots,
        level_offsets,
        level_nodes,
    }
}

#[test]
fn semiring_kernels_are_registered_in_circuit_manifest() {
    let circuit_spec = KERNEL_MODULES
        .iter()
        .find(|spec| spec.cu_name == "circuit")
        .expect("circuit kernel module spec");
    for required in [
        circuit_kernels::XGCF_SEMIRING_FORWARD_LEVEL,
        circuit_kernels::XGCF_SEMIRING_BACKWARD_LEVEL_PROPAGATE,
        circuit_kernels::XGCF_SEMIRING_BACKWARD_LEVEL_DECISION_GRAD,
        circuit_kernels::XGCF_SEMIRING_BACKWARD_LEVEL_LIT_GRAD,
        circuit_kernels::XGCF_SEMIRING_FREE_VAR_APPLY_GRAD,
        circuit_kernels::XGCF_SEMIRING_FREE_VAR_REDUCE_STAGE,
        circuit_kernels::XGCF_SEMIRING_EVAL_ALL_LEVELS_CACHED,
        circuit_kernels::XGCF_SEMIRING_BACKWARD_ALL_LEVELS_CACHED,
        circuit_kernels::XGCF_SEMIRING_EVAL_ALL_LEVELS_CACHED_BATCHED,
        circuit_kernels::XGCF_SEMIRING_BACKWARD_ALL_LEVELS_CACHED_BATCHED,
        circuit_kernels::XGCF_SEMIRING_FREE_VAR_APPLY_GRAD_CACHED,
        circuit_kernels::XGCF_SEMIRING_FREE_VAR_REDUCE_STAGE_CACHED,
        circuit_kernels::XGCF_SEMIRING_EVAL_ALL_LEVELS_BATCHED,
        circuit_kernels::XGCF_SEMIRING_BACKWARD_ALL_LEVELS_BATCHED,
    ] {
        assert!(
            circuit_spec.kernels.contains(&required),
            "circuit manifest missing semiring kernel {required}"
        );
    }
    assert_eq!(SemiringKind::LogProb.kernel_mode(), 0);
    assert_eq!(SemiringKind::TropicalMaxPlus.kernel_mode(), 1);
    assert_eq!(SemiringKind::TropicalMinPlus.kernel_mode(), 2);
    assert_eq!(SemiringKind::SmoothMax { beta: 2.0 }.kernel_mode(), 3);
    assert_eq!(SemiringKind::SmoothMin { beta: 2.0 }.kernel_mode(), 4);
}

#[cfg(feature = "host-io")]
#[test]
fn gpu_semiring_eval_and_grads_match_cpu_reference() {
    let Some(provider) = common::setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };
    let circuit = build_parity_circuit();
    let mut gpu = GpuXgcf::upload(&provider, &circuit).expect("upload XGCF");

    let weights = vec![(0.0, 0.0), (-0.45, -1.10), (-0.92, -0.51), (-0.31, -1.38)];
    for semiring in [
        SemiringKind::LogProb,
        SemiringKind::TropicalMaxPlus,
        SemiringKind::TropicalMinPlus,
        SemiringKind::SmoothMax { beta: 3.5 },
        SemiringKind::SmoothMin { beta: 3.5 },
        SemiringKind::SmoothMax { beta: 1e18 },
    ] {
        let (cpu_v, cpu_gt, cpu_gf) = circuit
            .eval_semiring_and_grads(semiring, &weights)
            .expect("cpu eval_semiring_and_grads");
        let gpu_v_only = gpu
            .eval_semiring(&provider, semiring, &weights)
            .expect("gpu eval_semiring");
        let (gpu_v, gpu_gt, gpu_gf) = gpu
            .eval_semiring_and_grads(&provider, semiring, &weights)
            .expect("gpu eval_semiring_and_grads");

        assert!(
            (cpu_v - gpu_v_only).abs() < 1e-11,
            "{semiring:?} value-only mismatch: cpu={cpu_v} gpu={gpu_v_only}"
        );
        assert!(
            (cpu_v - gpu_v).abs() < 1e-11,
            "{semiring:?} value mismatch: cpu={cpu_v} gpu={gpu_v}"
        );
        for var in 1..weights.len() {
            assert!(
                (cpu_gt[var] - gpu_gt[var]).abs() < 1e-11,
                "{semiring:?} grad_true[{var}]: cpu={} gpu={}",
                cpu_gt[var],
                gpu_gt[var]
            );
            assert!(
                (cpu_gf[var] - gpu_gf[var]).abs() < 1e-11,
                "{semiring:?} grad_false[{var}]: cpu={} gpu={}",
                cpu_gf[var],
                gpu_gf[var]
            );
        }
    }
}

#[cfg(feature = "host-io")]
#[test]
fn gpu_batched_semiring_vjp_matches_cpu_reference() {
    let Some(provider) = common::setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };
    let circuit = build_parity_circuit();
    let gpu = GpuXgcf::upload(&provider, &circuit).expect("upload XGCF");

    let worlds = vec![
        vec![(0.0, 0.0), (-0.45, -1.10), (-0.92, -0.51), (-0.31, -1.38)],
        vec![(0.0, 0.0), (-1.20, -0.35), (-0.40, -1.15), (-0.80, -0.60)],
        vec![(0.0, 0.0), (-0.69, -0.69), (-0.69, -0.69), (-0.25, -1.50)],
    ];
    let world_slices: Vec<&[(f64, f64)]> = worlds.iter().map(Vec::as_slice).collect();
    let upstream = vec![1.0, -0.65, 2.25];

    for semiring in [
        SemiringKind::LogProb,
        SemiringKind::TropicalMaxPlus,
        SemiringKind::TropicalMinPlus,
        SemiringKind::SmoothMax { beta: 3.5 },
        SemiringKind::SmoothMin { beta: 3.5 },
        SemiringKind::SmoothMax { beta: 1e18 },
    ] {
        let (cpu_vals, cpu_gt, cpu_gf) = circuit
            .eval_semiring_and_grads_batched(semiring, &world_slices, Some(&upstream))
            .expect("cpu batched semiring VJP");
        let (gpu_vals, gpu_gt, gpu_gf) = gpu
            .eval_semiring_and_grads_batched(&provider, semiring, &world_slices, Some(&upstream))
            .expect("gpu batched semiring VJP");

        assert_eq!(cpu_vals.len(), gpu_vals.len());
        for w in 0..worlds.len() {
            assert!(
                (cpu_vals[w] - gpu_vals[w]).abs() < 1e-11,
                "{semiring:?} world[{w}] value mismatch: cpu={} gpu={}",
                cpu_vals[w],
                gpu_vals[w]
            );
            for var in 1..worlds[w].len() {
                assert!(
                    (cpu_gt[w][var] - gpu_gt[w][var]).abs() < 1e-11,
                    "{semiring:?} world[{w}] grad_true[{var}]: cpu={} gpu={}",
                    cpu_gt[w][var],
                    gpu_gt[w][var]
                );
                assert!(
                    (cpu_gf[w][var] - gpu_gf[w][var]).abs() < 1e-11,
                    "{semiring:?} world[{w}] grad_false[{var}]: cpu={} gpu={}",
                    cpu_gf[w][var],
                    gpu_gf[w][var]
                );
            }
        }
    }
}
