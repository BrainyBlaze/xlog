use std::sync::Arc;

use xlog_core::{resolve_bool, MemoryBudget};
use xlog_cuda::{CudaKernelProvider, CudaProviderBuilder};

/// Allow a missing CUDA device only when the caller made GPU execution optional.
pub(super) fn try_provider() -> Option<Arc<CudaKernelProvider>> {
    let required = resolve_bool(None, "XLOG_REQUIRE_CUDA", false)
        .unwrap_or_else(|error| panic!("invalid CUDA test configuration: {error}"));
    let budget = MemoryBudget::with_limit(1024 * 1024 * 1024);
    match CudaProviderBuilder::new(0, budget).build() {
        Ok(provider) => Some(Arc::new(provider)),
        Err(error) if required => {
            panic!("XLOG_REQUIRE_CUDA=1 but CUDA kernel provider initialization failed: {error}")
        }
        Err(error) => {
            eprintln!("Skipping test: failed to create CUDA kernel provider: {error}");
            None
        }
    }
}
