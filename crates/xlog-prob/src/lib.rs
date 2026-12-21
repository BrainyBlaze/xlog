//! Probabilistic reasoning tier for XLOG.
#![warn(missing_docs)]

mod aggregates;
pub mod cnf;
#[cfg(feature = "cuda")]
pub mod compilation;
#[cfg(any(feature = "cuda", test))]
mod decision_order;
#[cfg(feature = "cuda")]
pub mod epistemic;
#[cfg(feature = "cuda")]
pub mod epistemic_production;
#[cfg(feature = "cuda")]
pub mod exact;
/// Knowledge-compilation circuit representations.
pub mod kc;
#[cfg(feature = "cuda")]
pub mod mc;
#[cfg(feature = "cuda")]
pub mod neural_fast_path;
pub mod pir;
pub mod provenance;
mod value;
pub mod wfs;
pub mod xgcf;

pub use pir::{ChoiceVarId, LeafId, PirGraph, PirNode, PirNodeId};
pub use provenance::{
    AggregateLiftReport, AggregateLiftStatus, ChoiceSource, GroundAtom, Provenance, Value,
};

// Primary entry points (convenience re-exports)
#[cfg(feature = "cuda")]
pub use compilation::{
    compile_gpu_d4_and_verify, compile_gpu_d4_and_verify_cached, CircuitCompileProfile,
    GpuCompileConfig,
};
#[cfg(feature = "cuda")]
pub use exact::{
    ExactDdnnfProgram, ExactResult, ExactSemiringResult, ExactSemiringResultWithGrads, GpuConfig,
    ProbVarInfo, QuerySemiringGradients, QuerySemiringValue,
};
#[cfg(feature = "cuda")]
pub use mc::{
    EvidenceForcing, ForceabilityReason, McCountStrategy, McDeviceResult, McEvalConfig,
    McHotLoopTransfers, McProgram, McResult, McSamplingMethod,
};
pub use wfs::{
    evaluate_wfs_rules, evaluate_wfs_with_rules, TruthValue, WfsAtom, WfsConfig, WfsLiteral,
    WfsResult, WfsRule,
};
pub use xlog_ir::SemiringKind;

#[cfg(all(test, feature = "cuda"))]
pub(crate) mod test_gpu_lock {
    use std::sync::{Mutex, MutexGuard, OnceLock};

    pub(crate) fn lock() -> MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}
