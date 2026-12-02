//! Tests for the differentiable soft-ILP GPU kernel registration and parity.

mod common;

use common::setup_provider;
use xlog_core::{ScalarType, Schema};
use xlog_cuda::kernel_manifest_data::KERNEL_MODULES;
use xlog_cuda::{ilp_exact_kernels, CudaKernelProvider, IlpSoftSemantics, ILP_EXACT_MODULE};

#[test]
fn ilp_soft_score_f64_is_registered_in_kernel_manifest() {
    let spec = KERNEL_MODULES
        .iter()
        .find(|m| m.module_name == ILP_EXACT_MODULE)
        .expect("xlog_ilp_exact module must exist in kernel manifest");
    assert!(
        spec.kernels
            .contains(&ilp_exact_kernels::ILP_SOFT_SCORE_F64),
        "ilp_soft_score_f64 missing from xlog_ilp_exact kernel manifest"
    );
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
