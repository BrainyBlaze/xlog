//! Load the owning consumer's required modules from the canonical kernel manifest.

use std::sync::Arc;
use std::time::Instant;

use cudarc::nvrtc::Ptx;
use xlog_core::{resolve_bool, Result, XlogError};

use super::{CudaKernelProvider, KernelModuleSource, PtxLoadProfile};
use crate::device::{CudaDeviceInner, CudaFunction};
use crate::kernel_manifest_data::{
    is_semantic_module, is_semantic_transition_module, KernelModuleSpec, KERNEL_MODULES,
};
use crate::CudaDevice;

#[derive(Clone, Copy)]
pub(super) enum KernelModuleSet {
    #[allow(dead_code)]
    All,
    Core,
    Tensor,
}

/// Look up a runtime kernel module descriptor by its cudarc module name (e.g. `"xlog_join"`).
pub(crate) fn kernel_module_spec(module_name: &str) -> Option<&'static KernelModuleSpec> {
    KERNEL_MODULES
        .iter()
        .find(|spec| spec.module_name == module_name)
}

fn eager_cuda_modules_enabled() -> Result<bool> {
    resolve_bool(None, "XLOG_EAGER_CUDA_MODULES", false)
}

impl CudaDevice {
    /// Resolve a transition entry in the same module roster used for loading,
    /// lazily loading the owning semantic-transition module on first access.
    pub(crate) fn semantic_transition_kernel(&self, name: &str) -> Option<CudaFunction> {
        let module = KERNEL_MODULES.iter().find(|module| {
            is_semantic_transition_module(module.cu_name) && module.kernels.contains(&name)
        })?;
        self.inner().get_func(module.module_name, name)
    }
}

impl CudaKernelProvider {
    /// Preload the named manifest modules before entering CUDA stream capture.
    pub fn ensure_modules_loaded(&self, module_names: &[&str]) -> Result<()> {
        self.device.ensure_modules_loaded(module_names)
    }

    pub(crate) fn load_single_module_inner(
        device: &CudaDeviceInner,
        spec: &KernelModuleSpec,
        cc: u32,
        profiling: bool,
        profile: &mut PtxLoadProfile,
    ) -> Result<()> {
        // Module insertion publishes only after all symbols resolve. Reuse
        // that same image when another provider requests a larger set, also
        // after a previous load stopped at a different module's error.
        if spec
            .kernels
            .iter()
            .all(|name| device.has_func(spec.module_name, name))
        {
            return Ok(());
        }
        let t0 = if profiling {
            Some(Instant::now())
        } else {
            None
        };

        let sources = super::load_module_sources(spec.cu_name, cc)?;
        let mut loaded_from_cubin = false;
        let mut loaded = false;
        let mut load_errors = Vec::new();

        for source in sources {
            match source {
                KernelModuleSource::File { path, is_cubin } => {
                    let artifact_name = path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .unwrap_or("file-artifact");
                    let source_load = std::fs::read(&path)
                        .map_err(|error| error.to_string())
                        .and_then(|bytes| {
                            device
                                .load_artifact_bytes(
                                    &bytes,
                                    is_cubin,
                                    spec.module_name,
                                    artifact_name,
                                    spec.kernels,
                                )
                                .map_err(|error| error.to_string())
                        });
                    match source_load {
                        Ok(()) => {
                            loaded_from_cubin = is_cubin;
                            loaded = true;
                            load_errors.clear();
                            break;
                        }
                        Err(e) => load_errors.push(format!(
                            "{} from {}: {}",
                            if is_cubin { "cubin" } else { "portable PTX" },
                            path.display(),
                            e
                        )),
                    }
                }
                KernelModuleSource::EmbeddedPortablePtx { ptx } => {
                    match device.load_ptx_named(
                        Ptx::from_src(ptx),
                        spec.module_name,
                        &format!("{}.portable.ptx", spec.cu_name),
                        spec.kernels,
                    ) {
                        Ok(()) => {
                            loaded_from_cubin = false;
                            loaded = true;
                            load_errors.clear();
                            break;
                        }
                        Err(e) => {
                            load_errors.push(format!("embedded portable PTX: {}", e));
                        }
                    }
                }
            }
        }
        // Fail CLOSED: never proceed without a successfully loaded module.
        // This covers both "every source failed" and "no source was
        // available" (e.g. all staged artifacts skipped as stale and no
        // embedded PTX) — the latter would otherwise silently load nothing.
        if !loaded {
            let detail = if load_errors.is_empty() {
                "no kernel artifact source available (staged artifacts skipped as stale \
                 and no embedded portable PTX present)"
                    .to_string()
            } else {
                load_errors.join("; ")
            };
            return Err(XlogError::Kernel(format!(
                "Failed to load {} module: {}",
                spec.cu_name, detail
            )));
        }

        if let Some(t0) = t0 {
            if profiling {
                device.synchronize().map_err(|e| {
                    XlogError::Kernel(format!("sync after {} load: {}", spec.cu_name, e))
                })?;
            }
            let elapsed = t0.elapsed().as_secs_f64();
            profile
                .per_module_sec
                .push((spec.cu_name.to_string(), elapsed));
            profile.total_sec += elapsed;
            if loaded_from_cubin {
                profile.cubin_loaded += 1;
            } else {
                profile.ptx_fallback += 1;
            }
        }
        Ok(())
    }

    /// Load the selected manifest modules without replacing existing complete images.
    ///
    /// By default (`KernelModuleSet::Core` with neither `XLOG_EAGER_CUDA_MODULES=1`
    /// nor `XLOG_WARMUP_PROFILE=1`), modules are loaded strictly lazily on first
    /// kernel lookup (`CudaDeviceInner::get_func`) or explicit `ensure_modules_loaded`
    /// before CUDA stream capture. `KernelModuleSet::Tensor` preloads only `xlog_tensor`
    /// so tensor executors stay ready for graph capture.
    pub(super) fn load_kernel_modules(
        device: &Arc<CudaDevice>,
        modules: KernelModuleSet,
        profiling: bool,
    ) -> Result<Option<PtxLoadProfile>> {
        let eager = eager_cuda_modules_enabled()? || profiling;
        if !eager && matches!(modules, KernelModuleSet::Core) {
            return Ok(None);
        }

        let cc = super::detect_compute_capability(device)?;
        let mut profile = PtxLoadProfile::default();

        for spec in KERNEL_MODULES {
            if matches!(modules, KernelModuleSet::Tensor) && spec.module_name != "xlog_tensor" {
                continue;
            }
            if matches!(modules, KernelModuleSet::Core) && is_semantic_module(spec.cu_name) {
                continue;
            }
            if matches!(modules, KernelModuleSet::All)
                && !crate::embedded_kernel_data::SEMANTIC_KERNELS_BUILT
                && is_semantic_module(spec.cu_name)
            {
                continue;
            }
            Self::load_single_module_inner(device.inner(), spec, cc, profiling, &mut profile)?;
        }

        Ok(if profiling && !profile.per_module_sec.is_empty() {
            Some(profile)
        } else {
            None
        })
    }
}
