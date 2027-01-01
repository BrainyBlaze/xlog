//! Tests for the ILP CUDA kernel (extract_nonzero_indices)

mod common;
use common::setup_provider;
use xlog_core::{ScalarType, Schema};
use xlog_cuda::CudaKernelProvider;

fn make_mask_buffer<T: xlog_cuda::type_seam::GpuScalar>(
    provider: &CudaKernelProvider,
    data: &[T],
) -> xlog_cuda::CudaBuffer {
    let schema = Schema::new(vec![("value".to_string(), T::allowed_scalar_types()[0])]);
    provider.create_buffer_from_slice(data, schema).unwrap()
}

#[test]
fn test_extract_nonzero_3x3x3_single_active() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    let n = 3;
    let total = n * n * n; // 27
    let mut hard = vec![0.0f32; total];
    let mut soft = vec![0.0f32; total];

    // Set (i=0, j=1, k=2) active: flat index = 0*9 + 1*3 + 2 = 5
    hard[5] = 1.0;
    soft[5] = 0.9;

    let hard_buf = make_mask_buffer(&provider, &hard);
    let soft_buf = make_mask_buffer(&provider, &soft);

    let result = provider
        .extract_active_rule_indices(&hard_buf, &soft_buf, n, 32)
        .expect("kernel launch");

    assert_eq!(result.len(), 1);
    assert_eq!(result[0], (0, 1, 2));
}

#[test]
fn test_extract_nonzero_budget_cap_top_priority() {
    // We use N=4 (64 total) with 50 active, cap at 10, and verify the
    // returned entries are exactly the 10 with highest soft-mask values.
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    let n = 4;
    let total = n * n * n; // 64
    let mut hard = vec![0.0f32; total];
    // Assign distinct priorities so top-K is deterministic
    let mut soft = vec![0.0f32; total];
    // Activate exactly 50 elements (indices 0..50)
    for idx in 0..50 {
        hard[idx] = 1.0;
        soft[idx] = (idx + 1) as f32; // priority 1..50
    }

    let hard_buf = make_mask_buffer(&provider, &hard);
    let soft_buf = make_mask_buffer(&provider, &soft);

    // Budget cap = 10
    let result = provider
        .extract_active_rule_indices(&hard_buf, &soft_buf, n, 10)
        .expect("kernel launch");

    assert_eq!(result.len(), 10, "Budget cap must truncate to 10");

    // The top 10 by priority should be flat indices 40..49 (priority 41..50).
    // Convert returned (i,j,k) back to flat indices and verify they are
    // the 10 highest-priority entries.
    let flat_indices: Vec<usize> = result
        .iter()
        .map(|(i, j, k)| (*i as usize) * n * n + (*j as usize) * n + (*k as usize))
        .collect();
    for &fi in &flat_indices {
        assert!(
            (40..50).contains(&fi),
            "Expected top-10 entries (flat indices 40..49), got {}",
            fi
        );
    }
}

#[test]
fn test_extract_nonzero_empty_mask() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    let n = 3;
    let total = n * n * n;
    let hard = vec![0.0f32; total];
    let soft = vec![0.0f32; total];

    let hard_buf = make_mask_buffer(&provider, &hard);
    let soft_buf = make_mask_buffer(&provider, &soft);

    let result = provider
        .extract_active_rule_indices(&hard_buf, &soft_buf, n, 32)
        .expect("kernel launch");

    assert!(result.is_empty());
}

#[test]
fn test_ilp_module_loads() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };
    use xlog_cuda::provider::{ilp_kernels, ILP_MODULE};
    let func = provider
        .device()
        .inner()
        .get_func(ILP_MODULE, ilp_kernels::EXTRACT_NONZERO_INDICES);
    assert!(
        func.is_some(),
        "extract_nonzero_indices kernel must be loadable"
    );
}

#[test]
fn test_extract_nonzero_multiple_active() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    let n = 3;
    let total = n * n * n;
    let mut hard = vec![0.0f32; total];
    let mut soft = vec![0.0f32; total];

    // Activate 3 entries with distinct priorities
    // (0,1,2) at flat 5, priority 0.9
    hard[5] = 1.0;
    soft[5] = 0.9;
    // (1,0,1) at flat 10, priority 0.5
    hard[10] = 1.0;
    soft[10] = 0.5;
    // (2,2,0) at flat 24, priority 0.8
    hard[24] = 1.0;
    soft[24] = 0.8;

    let hard_buf = make_mask_buffer(&provider, &hard);
    let soft_buf = make_mask_buffer(&provider, &soft);

    let result = provider
        .extract_active_rule_indices(&hard_buf, &soft_buf, n, 32)
        .expect("kernel launch");

    assert_eq!(result.len(), 3);
    // Sorted by priority descending: (0,1,2)=0.9, (2,2,0)=0.8, (1,0,1)=0.5
    assert_eq!(result[0], (0, 1, 2));
    assert_eq!(result[1], (2, 2, 0));
    assert_eq!(result[2], (1, 0, 1));
}

#[test]
fn dense_rule_priorities_preserve_both_input_types() {
    let Some(provider) = setup_provider() else {
        return;
    };
    let close = 0.5_f64 + 2.0_f64.powi(-31);
    assert_eq!(close as f32, 0.5);
    let hard64 = make_mask_buffer(&provider, &[0.0, 0.5, close, 1.0, 0.0, 1.0, 1.0, 1.0]);
    let hard32 = make_mask_buffer(&provider, &[0.0_f32, 0.5, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]);
    let soft64 = make_mask_buffer(&provider, &[4.0, 3.0, 0.5, close, 2.0, -0.0, 0.0, 0.0]);
    let soft32 = make_mask_buffer(&provider, &[4.0_f32, 3.0, 0.5, 0.75, 2.0, -0.0, 0.0, 0.0]);
    for hard in [&hard32, &hard64] {
        for soft in [&soft32, &soft64] {
            let selected = provider
                .extract_active_rule_indices(hard, soft, 2, 8)
                .unwrap();
            assert_eq!(
                selected,
                [(0, 1, 1), (0, 1, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]
            );
        }
    }
}

#[test]
fn dense_rule_budget_downloads_only_the_ordered_prefix() {
    let Some(provider) = setup_provider() else {
        return;
    };
    // Exercise radix sort with equal priorities spanning many thread blocks.
    let n = 17_usize;
    let cells = n.pow(3);
    let hard = make_mask_buffer(&provider, &vec![1.0_f32; cells]);
    let mut scores = vec![0.5_f64; cells];
    scores[cells - 1] += f64::EPSILON;
    let soft = make_mask_buffer(&provider, &scores);
    provider.reset_host_transfer_stats();
    for _ in 0..2 {
        let selected = provider
            .extract_active_rule_indices(&hard, &soft, n, 4)
            .unwrap();
        assert_eq!(selected, [(16, 16, 16), (0, 0, 0), (0, 0, 1), (0, 0, 2)]);
    }
    let stats = provider.host_transfer_stats();
    assert_eq!(stats.dtoh_calls, 2);
    assert_eq!(stats.dtoh_bytes, 2 * 4 * 4);

    provider.enable_strict_deterministic_d2h();
    let result = provider.extract_active_rule_indices(&hard, &soft, n, 1);
    provider.disable_strict_deterministic_d2h();
    assert!(
        matches!(result, Err(xlog_core::XlogError::Execution(message))
        if message.contains("deterministic D2H gate"))
    );
}

#[test]
fn dense_rule_masks_validate_live_rows_and_ignore_padding() {
    let Some(provider) = setup_provider() else {
        return;
    };
    let mut padded = make_mask_buffer(&provider, &[1.0_f64; 9]);
    let valid = make_mask_buffer(&provider, &[1.0_f32; 8]);
    let invalid_type = make_mask_buffer(&provider, &[1_u32; 8]);
    let short = make_mask_buffer(&provider, &[1.0_f64; 7]);
    let floats = [1.0_f32; 8];
    let column = bytemuck::cast_slice(&floats);
    let wide = provider
        .create_buffer_from_slices(
            &[column, column],
            Schema::new(vec![
                ("a".into(), ScalarType::F32),
                ("b".into(), ScalarType::F32),
            ]),
        )
        .unwrap();
    for invalid in [&invalid_type, &short, &padded, &wide] {
        assert!(provider
            .extract_active_rule_indices(invalid, &valid, 2, 1)
            .is_err());
        assert!(provider
            .extract_active_rule_indices(&valid, invalid, 2, 0)
            .is_err());
    }
    for n in [1626, usize::MAX] {
        let error = provider
            .extract_active_rule_indices(&valid, &valid, n, 1)
            .unwrap_err();
        assert!(error.to_string().contains("exceeds u32"));
    }
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&[8_u32], padded.num_rows_device_mut())
        .unwrap();
    let selected = provider
        .extract_active_rule_indices(&padded, &padded, 2, 9)
        .unwrap();
    assert_eq!(selected.len(), 8);
    assert_eq!(selected[7], (1, 1, 1));
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&[10_u32], padded.num_rows_device_mut())
        .unwrap();
    assert!(provider
        .extract_active_rule_indices(&padded, &valid, 2, 8)
        .is_err());
    let empty = provider
        .create_empty_buffer(valid.schema().clone())
        .unwrap();
    assert!(provider
        .extract_active_rule_indices(&empty, &empty, 0, 1)
        .unwrap()
        .is_empty());
    assert!(provider
        .extract_active_rule_indices(&valid, &valid, 2, 0)
        .unwrap()
        .is_empty());
}
