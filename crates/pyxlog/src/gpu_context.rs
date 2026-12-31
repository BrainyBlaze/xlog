//! Explicit sharing of one provider and its memory budget across GPU workloads.

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use xlog_cuda::CudaKernelProvider;

use super::solve::GpuSatSession;
use super::{gpu_config, provider_memory_stats, types, CompiledLogicProgram, ProviderSource};

/// Reuse one CUDA provider across independent logic programs and SAT formulas.
///
/// Allocations, transfer counters and strict transfer settings belong to
/// the context. Programs and solvers retain it for as long as needed.
#[pyclass(frozen, module = "pyxlog._native")]
pub(super) struct GpuContext {
    provider: Arc<CudaKernelProvider>,
}

#[pymethods]
impl GpuContext {
    #[new]
    #[pyo3(signature = (device=0, memory_mb=32768))]
    fn new(py: Python<'_>, device: usize, memory_mb: u64) -> PyResult<Self> {
        let config = gpu_config(device, memory_mb)?;
        let provider = py
            .detach(|| ProviderSource::New(config).acquire())
            .map_err(types::xlog_err)?;
        Ok(Self { provider })
    }

    /// Compile a logic program with this context's provider.
    fn compile_logic(&self, source: &str) -> PyResult<CompiledLogicProgram> {
        ProviderSource::Shared(self.provider.clone()).compile_logic(source)
    }

    /// Compile an entry file and its imports with this context's provider.
    #[pyo3(
        signature = (entrypoint, module_paths=Vec::new()),
        text_signature = "($self, /, entrypoint, module_paths=())",
    )]
    fn compile_logic_file(
        &self,
        entrypoint: PathBuf,
        module_paths: Vec<PathBuf>,
    ) -> PyResult<CompiledLogicProgram> {
        ProviderSource::Shared(self.provider.clone()).compile_logic_file(entrypoint, module_paths)
    }

    /// Upload a fixed CNF into a private workspace on this context.
    #[pyo3(signature = (clauses, *, num_vars=None))]
    fn sat_session(
        &self,
        py: Python<'_>,
        clauses: Vec<Vec<i32>>,
        num_vars: Option<u32>,
    ) -> PyResult<GpuSatSession> {
        GpuSatSession::from_clauses(
            py,
            clauses,
            num_vars,
            ProviderSource::Shared(self.provider.clone()),
        )
    }

    /// Provider counters shared across this context's logic programs and SAT sessions.
    fn host_transfer_stats(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        super::provider_transfer_stats(py, &self.provider)
    }

    /// Return the shared memory budget, current usage and peak usage in bytes.
    fn memory_stats(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        provider_memory_stats(py, &self.provider)
    }
}
