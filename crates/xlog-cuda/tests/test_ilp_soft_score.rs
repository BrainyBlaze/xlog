//! Tests for the differentiable soft-ILP GPU kernel registration and parity.

mod common;

use common::setup_provider;
use xlog_core::{ScalarType, Schema};
use xlog_cuda::kernel_manifest_data::KERNEL_MODULES;
use xlog_cuda::{
    ilp_exact_kernels, CudaKernelProvider, IlpSoftEnsembleFitRequest, IlpSoftEnsembleVjpRequest,
    IlpSoftSemantics, ILP_EXACT_MODULE,
};

#[test]
fn ilp_soft_score_f64_is_registered_in_kernel_manifest() {
    let spec = KERNEL_MODULES
        .iter()
        .find(|m| m.module_name == ILP_EXACT_MODULE)
        .expect("xlog_ilp_exact module must exist in kernel manifest");
    for kernel in [
        ilp_exact_kernels::ILP_SOFT_SCORE_F64,
        ilp_exact_kernels::ILP_SOFT_ENSEMBLE_FORWARD_ACTIVATIONS_F64,
        ilp_exact_kernels::ILP_SOFT_ENSEMBLE_COMBINE_VJP_F64,
        ilp_exact_kernels::ILP_SOFT_ENSEMBLE_BACKPROP_FACTS_F64,
        ilp_exact_kernels::ILP_SOFT_ENSEMBLE_FINALIZE_RULE_GRADS_F64,
        ilp_exact_kernels::ILP_SOFT_ENSEMBLE_BCE_STEP_F64,
        ilp_exact_kernels::ILP_SOFT_ENSEMBLE_ADAM_STEP_F64,
    ] {
        assert!(
            spec.kernels.contains(&kernel),
            "{kernel} missing from xlog_ilp_exact kernel manifest"
        );
    }
}

#[test]
fn ilp_soft_semantics_rejects_non_positive_or_non_finite_beta() {
    for bad_beta in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = IlpSoftSemantics::SmoothMaxProduct { beta: bad_beta }
            .validate()
            .expect_err("invalid beta must fail validation");
        assert!(err.to_string().contains("beta"));
    }
    assert!(IlpSoftSemantics::ProbabilisticNoisyOr.validate().is_ok());
    assert!(IlpSoftSemantics::GodelMaxMin.validate().is_ok());
    assert!(IlpSoftSemantics::SmoothMaxProduct { beta: 2.5 }
        .validate()
        .is_ok());
}

fn make_weighted_pair_buffer(
    provider: &CudaKernelProvider,
    arg0: &[u64],
    arg1: &[u64],
    probs: &[f64],
) -> xlog_cuda::CudaBuffer {
    assert_eq!(arg0.len(), arg1.len());
    assert_eq!(arg0.len(), probs.len());
    let schema = Schema::new(vec![
        ("arg0".to_string(), ScalarType::U64),
        ("arg1".to_string(), ScalarType::U64),
        ("prob".to_string(), ScalarType::F64),
    ]);
    if arg0.is_empty() {
        return provider
            .create_empty_buffer(schema)
            .expect("empty weighted pair buffer");
    }
    provider
        .create_buffer_from_slices(
            &[
                bytemuck::cast_slice(arg0),
                bytemuck::cast_slice(arg1),
                bytemuck::cast_slice(probs),
            ],
            schema,
        )
        .expect("weighted pair buffer")
}

fn make_u64_pair_buffer(
    provider: &CudaKernelProvider,
    arg0: &[u64],
    arg1: &[u64],
) -> xlog_cuda::CudaBuffer {
    assert_eq!(arg0.len(), arg1.len());
    let schema = Schema::new(vec![
        ("arg0".to_string(), ScalarType::U64),
        ("arg1".to_string(), ScalarType::U64),
    ]);
    if arg0.is_empty() {
        return provider
            .create_empty_buffer(schema)
            .expect("empty pair buffer");
    }
    provider
        .create_buffer_from_slices(
            &[bytemuck::cast_slice(arg0), bytemuck::cast_slice(arg1)],
            schema,
        )
        .expect("pair buffer")
}

#[test]
fn ilp_soft_score_f64_gpu_matches_analytic_expectations() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    // Relation 0: {(1, 2, 0.8), (1, 3, 0.5)}
    // Relation 1: {(2, 4, 0.9), (3, 4, 0.6)}
    // Query positive (1, 4): two chain witnesses with conj values 0.72 and 0.30.
    //   Noisy-OR: 1 - (1 - 0.72) * (1 - 0.30) = 1 - 0.28 * 0.70 = 0.804
    //   Godel:    max(min(0.8, 0.9), min(0.5, 0.6)) = max(0.8, 0.5) = 0.8
    // Query negative (9, 9): 0 witnesses -> 0.0.
    let rel0 = make_weighted_pair_buffer(&provider, &[1, 1], &[2, 3], &[0.8, 0.5]);
    let rel1 = make_weighted_pair_buffer(&provider, &[2, 3], &[4, 4], &[0.9, 0.6]);
    let pos = make_u64_pair_buffer(&provider, &[1], &[4]);
    let neg = make_u64_pair_buffer(&provider, &[9], &[9]);

    let noisy = provider
        .ilp_soft_score_f64(
            &[&rel0, &rel1],
            &pos,
            &neg,
            IlpSoftSemantics::ProbabilisticNoisyOr,
        )
        .expect("noisy_or gpu score");
    // Slot for topology=Chain(0), L=0, R=1 with C=2 is 0*4 + 0*2 + 1 = 1.
    assert!((noisy.pos_soft_covered[1] - 0.804).abs() < 1e-12);
    assert!(noisy.neg_soft_covered[1].abs() < 1e-12);
    assert!(noisy.mean_bce[1].is_finite() && noisy.mean_bce[1] > 0.0);

    let godel = provider
        .ilp_soft_score_f64(&[&rel0, &rel1], &pos, &neg, IlpSoftSemantics::GodelMaxMin)
        .expect("godel gpu score");
    assert!((godel.pos_soft_covered[1] - 0.8).abs() < 1e-12);
    assert!(godel.neg_soft_covered[1].abs() < 1e-12);
}

#[test]
fn ilp_soft_ensemble_vjp_device_f64_zero_d2h_and_boundary_exactness() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };
    let device = provider.device().inner();

    // Rel 0: {(1,2,0.8), (1,3,1.0), (1,4,0.5)}
    // Rel 1: {(2,4,0.9), (3,4,1.0), (1,4,0.7)}
    // Includes exact 1.0 witness probability to exercise zero-safe Noisy-OR backward.
    let rel0 = make_weighted_pair_buffer(&provider, &[1, 1, 1], &[2, 3, 4], &[0.8, 1.0, 0.5]);
    let rel1 = make_weighted_pair_buffer(&provider, &[2, 3, 1], &[4, 4, 4], &[0.9, 1.0, 0.7]);
    let queries = make_u64_pair_buffer(&provider, &[1, 9], &[4, 9]);

    let upstream_host = [0.75f64, -0.25f64];
    let mut d_upstream = provider.memory().alloc::<f64>(upstream_host.len()).unwrap();
    device
        .htod_sync_copy_into(&upstream_host, &mut d_upstream)
        .unwrap();

    // Cover all 4 topologies: Chain(0), Star(1), Fanout(2), Fanin(3).
    let logits_host = [0.5f64, -0.3f64, 0.2f64, 1.1f64];
    let mut d_logits = provider.memory().alloc::<f64>(logits_host.len()).unwrap();
    device
        .htod_sync_copy_into(&logits_host, &mut d_logits)
        .unwrap();

    for semantics in [
        IlpSoftSemantics::ProbabilisticNoisyOr,
        IlpSoftSemantics::GodelMaxMin,
        IlpSoftSemantics::SmoothMaxProduct { beta: 3.5 },
    ] {
        provider.reset_host_transfer_stats();
        let out = provider
            .ilp_soft_ensemble_vjp_device_f64(&IlpSoftEnsembleVjpRequest {
                candidate_buffers: &[&rel0, &rel1],
                queries: &queries,
                upstream_grad_pred: &d_upstream,
                rule_topologies: &[0, 1, 2, 3],
                rule_left_idx: &[0, 0, 0, 0],
                rule_right_idx: &[1, 1, 1, 1],
                rule_logits: &d_logits,
                semantics,
                l1_penalty: 0.05,
            })
            .expect("gpu batched vjp");
        assert_eq!(
            provider.d2h_transfer_count(),
            0,
            "ilp_soft_ensemble_vjp_device_f64 must perform zero D2H transfers"
        );
        assert_eq!(out.relation_offsets, vec![0, 3, 6]);

        provider.device().synchronize().unwrap();
        let mut preds = vec![0.0f64; 2];
        let mut g_logits = vec![0.0f64; 4];
        let mut g_facts = vec![0.0f64; 6];
        device
            .dtoh_sync_copy_into(&out.predictions, &mut preds)
            .unwrap();
        device
            .dtoh_sync_copy_into(&out.grad_rule_logits, &mut g_logits)
            .unwrap();
        device
            .dtoh_sync_copy_into(&out.grad_fact_probs, &mut g_facts)
            .unwrap();

        assert!(preds[0].is_finite() && preds[0] > 0.0 && preds[0] <= 1.0);
        assert!(preds[1].abs() < 1e-12);
        assert!(g_logits.iter().all(|v| v.is_finite()));
        assert!(g_facts.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn ilp_soft_ensemble_diag_proj_and_fit_device_f64_zero_d2h() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };
    let device = provider.device().inner();

    // Rel 0 has edges from 1 and 2; Rel 1 is intentionally empty to confirm DiagProj ignores R.
    let rel0 = make_weighted_pair_buffer(&provider, &[1, 1, 2], &[10, 11, 20], &[0.8, 0.5, 0.9]);
    let rel1 = make_weighted_pair_buffer(&provider, &[], &[], &[]);
    let queries = make_u64_pair_buffer(&provider, &[1, 2, 1, 9], &[1, 2, 2, 9]);
    let labels_host = [1.0f64, 1.0, 0.0, 0.0];
    let mut d_labels = provider.memory().alloc::<f64>(labels_host.len()).unwrap();
    device
        .htod_sync_copy_into(&labels_host, &mut d_labels)
        .unwrap();

    // Rule 0 = DiagProj(rel0, right=rel1), Rule 1 = Chain(rel0, rel1) distractor.
    let init_logits_host = [-1.0f64, -1.0f64];
    let mut d_init_logits = provider
        .memory()
        .alloc::<f64>(init_logits_host.len())
        .unwrap();
    device
        .htod_sync_copy_into(&init_logits_host, &mut d_init_logits)
        .unwrap();

    // 1. Zero-D2H GPU Adam fitting over 40 steps.
    provider.reset_host_transfer_stats();
    let fit = provider
        .ilp_soft_ensemble_fit_device_f64(&IlpSoftEnsembleFitRequest {
            candidate_buffers: &[&rel0, &rel1],
            queries: &queries,
            query_labels: &d_labels,
            rule_topologies: &[4, 0],
            rule_left_idx: &[0, 0],
            rule_right_idx: &[1, 1],
            initial_rule_logits: &d_init_logits,
            semantics: IlpSoftSemantics::ProbabilisticNoisyOr,
            learning_rate: 0.25,
            steps: 40,
            l1_penalty: 0.02,
        })
        .expect("gpu soft ensemble fit");
    assert_eq!(
        provider.d2h_transfer_count(),
        0,
        "ilp_soft_ensemble_fit_device_f64 must perform zero D2H transfers"
    );

    provider.device().synchronize().unwrap();
    let mut init_loss = [0.0f64; 1];
    let mut final_loss = [0.0f64; 1];
    let mut weights = [0.0f64; 2];
    let mut init_check = [0.0f64; 2];
    device
        .dtoh_sync_copy_into(&fit.initial_loss, &mut init_loss)
        .unwrap();
    device
        .dtoh_sync_copy_into(&fit.final_loss, &mut final_loss)
        .unwrap();
    device
        .dtoh_sync_copy_into(&fit.rule_weights, &mut weights)
        .unwrap();
    device
        .dtoh_sync_copy_into(&d_init_logits, &mut init_check)
        .unwrap();
    assert_eq!(
        init_check, init_logits_host,
        "initial_rule_logits must not be mutated in place"
    );
    assert!(
        final_loss[0].is_finite() && final_loss[0] < init_loss[0],
        "expected loss decrease: initial={} final={}",
        init_loss[0],
        final_loss[0]
    );
    assert!(
        weights[0] > 0.8 && weights[1] < 0.25,
        "expected DiagProj rule weight > 0.8 and distractor < 0.25, got {weights:?}"
    );

    // 2. steps == 0 preserves initial loss and weights with zero D2H.
    provider.reset_host_transfer_stats();
    let fit0 = provider
        .ilp_soft_ensemble_fit_device_f64(&IlpSoftEnsembleFitRequest {
            candidate_buffers: &[&rel0, &rel1],
            queries: &queries,
            query_labels: &d_labels,
            rule_topologies: &[4, 0],
            rule_left_idx: &[0, 0],
            rule_right_idx: &[1, 1],
            initial_rule_logits: &d_init_logits,
            semantics: IlpSoftSemantics::ProbabilisticNoisyOr,
            learning_rate: 0.1,
            steps: 0,
            l1_penalty: 0.02,
        })
        .expect("gpu soft ensemble fit steps=0");
    assert_eq!(provider.d2h_transfer_count(), 0);
    provider.device().synchronize().unwrap();
    let mut l0 = [0.0f64; 1];
    let mut l1 = [0.0f64; 1];
    device
        .dtoh_sync_copy_into(&fit0.initial_loss, &mut l0)
        .unwrap();
    device
        .dtoh_sync_copy_into(&fit0.final_loss, &mut l1)
        .unwrap();
    assert!((l0[0] - l1[0]).abs() < 1e-12);

    // 3. Fail-closed host validation for bad topology / learning_rate / l1_penalty.
    assert!(provider
        .ilp_soft_ensemble_fit_device_f64(&IlpSoftEnsembleFitRequest {
            candidate_buffers: &[&rel0, &rel1],
            queries: &queries,
            query_labels: &d_labels,
            rule_topologies: &[5, 0],
            rule_left_idx: &[0, 0],
            rule_right_idx: &[1, 1],
            initial_rule_logits: &d_init_logits,
            semantics: IlpSoftSemantics::ProbabilisticNoisyOr,
            learning_rate: 0.1,
            steps: 1,
            l1_penalty: 0.0,
        })
        .is_err());
    assert!(provider
        .ilp_soft_ensemble_fit_device_f64(&IlpSoftEnsembleFitRequest {
            candidate_buffers: &[&rel0, &rel1],
            queries: &queries,
            query_labels: &d_labels,
            rule_topologies: &[4, 0],
            rule_left_idx: &[0, 0],
            rule_right_idx: &[1, 1],
            initial_rule_logits: &d_init_logits,
            semantics: IlpSoftSemantics::ProbabilisticNoisyOr,
            learning_rate: 0.0,
            steps: 1,
            l1_penalty: 0.0,
        })
        .is_err());
}
