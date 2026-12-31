//! Regression tests for full-tensor L2 gradient norm and finiteness checks in
//! `TensorExecutor::apply_adam_step_single` beyond the 1024-block (262,144-element)
//! partial-reduction cap.

use xlog_core::MemoryBudget;
use xlog_cuda::tensor::TensorExecutor;
use xlog_cuda::CudaProviderBuilder;

fn setup_tensor_executor() -> Option<TensorExecutor> {
    let require_cuda = std::env::var("XLOG_REQUIRE_CUDA").as_deref() == Ok("1");
    match CudaProviderBuilder::new(0, MemoryBudget::with_limit(256 * 1024 * 1024))
        .build_tensor_executor()
    {
        Ok(executor) => Some(executor),
        Err(error) if !require_cuda => {
            eprintln!("Skipping CUDA tensor Adam norm test: {error}");
            None
        }
        Err(error) => panic!("XLOG_REQUIRE_CUDA=1 requires CUDA tensor executor: {error}"),
    }
}

#[test]
fn apply_adam_step_single_reduces_full_gradient_beyond_262144_elements() {
    let Some(executor) = setup_tensor_executor() else {
        return;
    };

    const LEN: usize = 300_003; // Exceeds 1024 * 256 = 262,144 and is non-multiple of 256.
    let zeros = vec![0.0f32; LEN];
    let param = executor.upload_f32_row(&zeros).expect("upload param");
    let state = executor.optimizer(0, &param).expect("init adam state");

    // Nonzero entries strictly beyond 262,144: exact L2 norm = sqrt(3^2 + 4^2) = 5.0.
    let mut tail_only = vec![0.0f32; LEN];
    tail_only[262_144] = 3.0;
    tail_only[LEN - 1] = 4.0;
    let grad_tail = executor
        .upload_f32_row(&tail_only)
        .expect("upload tail gradient");
    let (updated, next_state, norm) = executor
        .apply_adam_step_single(&state, &grad_tail, 0.01, 0.0)
        .expect("apply_adam_step_single on tail-only gradient");
    assert!(
        (norm - 5.0).abs() < 1e-4,
        "expected full-tensor L2 norm 5.0 beyond 262,144 elements, got {norm}"
    );
    let updated_host = executor.read_f32_vec(&updated).expect("read updated param");
    assert_eq!(updated_host[0], 0.0);
    assert!(
        updated_host[262_144] < 0.0,
        "expected negative update at tail index 262,144, got {}",
        updated_host[262_144]
    );
    assert!(
        updated_host[LEN - 1] < 0.0,
        "expected negative update at final index {}, got {}",
        LEN - 1,
        updated_host[LEN - 1]
    );

    // Combined head + tail gradient: exact L2 norm = sqrt(6^2 + 8^2) = 10.0.
    let mut head_and_tail = vec![0.0f32; LEN];
    head_and_tail[0] = 6.0;
    head_and_tail[LEN - 4] = 8.0;
    let grad_both = executor
        .upload_f32_row(&head_and_tail)
        .expect("upload combined gradient");
    let (_, _, combined_norm) = executor
        .apply_adam_step_single(&next_state, &grad_both, 0.01, 0.0)
        .expect("apply_adam_step_single on head+tail gradient");
    assert!(
        (combined_norm - 10.0).abs() < 1e-4,
        "expected combined head+tail L2 norm 10.0, got {combined_norm}"
    );
}

#[test]
fn apply_adam_step_single_rejects_nonfinite_gradient_beyond_262144_elements() {
    let Some(executor) = setup_tensor_executor() else {
        return;
    };

    const LEN: usize = 300_003;
    let zeros = vec![0.0f32; LEN];
    let param = executor.upload_f32_row(&zeros).expect("upload param");
    let state = executor.optimizer(0, &param).expect("init adam state");

    let mut nan_tail = vec![0.0f32; LEN];
    nan_tail[290_000] = f32::NAN;
    let grad_nan = executor
        .upload_f32_row(&nan_tail)
        .expect("upload NaN tail gradient");
    let Err(err) = executor.apply_adam_step_single(&state, &grad_nan, 0.01, 0.0) else {
        panic!("NaN in gradient tail beyond 262,144 must fail closed");
    };
    assert!(
        err.to_string().contains("nonfinite gradient norm"),
        "unexpected error for NaN gradient tail: {err}"
    );
}
