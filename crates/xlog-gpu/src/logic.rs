//! GPU-accelerated evaluation of compiled Datalog programs.

pub use xlog_logic::normalize_program_for_execution;

use std::cmp::Ordering as CmpOrdering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use xlog_core::{
    resolve_bool, symbol, ConstraintViolationDetails, ConstraintWitnessValue, RelId, Result,
    RuntimeConfig, ScalarType, Schema, XlogError,
};
use xlog_cuda::{CudaBuffer, CudaColumn, CudaKernelProvider};
use xlog_ir::{EpistemicExecutablePlan, ExecutionPlan};
use xlog_logic::ast::{PredColumn, PredDecl, TypeRef};
use xlog_logic::compile::{constraint_witness_variables, CompilationAllocationScope};
use xlog_logic::epistemic::{
    compile_epistemic_gpu_execution, compile_epistemic_gpu_split_execution,
    epistemic_extensional_multi_arity_predicates, prepare_epistemic_program,
    reduce_epistemic_program_to_ordinary,
    reduce_epistemic_program_to_ordinary_for_stratified_schema_from_plan,
    try_plan_stratified_epistemic_program, try_prepare_g91_compatibility_reduction,
    try_reduce_prepared_recursive_epistemic_program, EpistemicSplitExecutablePlan,
    G91CompatibilityReduction,
};
use xlog_logic::ground_term_encoding::append_ground_term_bytes;
use xlog_logic::{
    format_constraint_body, Atom, BodyLiteral, Compiler, Constraint, EpistemicLiteral, EpistemicOp,
    Program, Query, Rule, Term,
};
use xlog_runtime::executor::{
    CoalescedRelationDeltas, JoinIndexCacheStats, PreparedResidentGraph, RelationDeltaInput,
};
pub use xlog_runtime::executor::{RelationDeltaCancellation, RelationDeltaDirection};
use xlog_runtime::resident_graph::{
    ResidentGraphCertifiedPlan, ResidentGraphCoreTransferStats, ResidentGraphDeclineReason,
    ResidentGraphDeferredProfile, ResidentGraphExecutionError, ResidentGraphExecutionStats,
    ResidentGraphFinalObservationStats, ResidentGraphPrepareOptions, ResidentGraphSchemaCatalog,
    ResidentGraphSelectionKind,
};
use xlog_runtime::{
    DeltaRecomputeStats, EpistemicGpuExecutionResult, EpistemicGpuWorkspaceCapacities,
    ExecutionStats, Executor, OpStats, RelationDelta, RelationStore, StratumStats,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResidentSelectionMode {
    Auto,
    Disabled,
    Require,
}

impl ResidentSelectionMode {
    fn from_env() -> Result<Self> {
        let disabled = resolve_bool(None, "XLOG_DISABLE_RESIDENT_RECURSION", false)?;
        let required = resolve_bool(None, "XLOG_REQUIRE_RESIDENT_RECURSION", false)?;
        if disabled && required {
            return Err(XlogError::Execution(
                "resident execution environment flags are mutually exclusive".to_string(),
            ));
        }
        Ok(if disabled {
            Self::Disabled
        } else if required {
            Self::Require
        } else {
            Self::Auto
        })
    }

    fn enabled(self) -> bool {
        self != Self::Disabled
    }
}

struct ResidentCompletedProfile {
    telemetry: ResidentGraphExecutionStats,
    iterations: u32,
}

const RESIDENT_LATENCY_DIAGNOSTICS_ENV: &str = "XLOG_RESIDENT_LATENCY_DIAGNOSTICS";
static RESIDENT_LATENCY_SAMPLE: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct ResidentLatencyDiagnostic {
    sample: u64,
    certificate_input_ns: u64,
    certificate_cache_was_warm: bool,
    certificate_initialized_here: bool,
    certificate_initialization_ns: u64,
    certificate_cache_access_ns: u64,
    input_setup_ns: u64,
    prepare_capture_allocation_ns: u64,
    launch_submission_ns: u64,
    sync_wall_ns: u64,
    device_event_ns: u64,
    receipt_d2h_ns: u64,
    receipt_decode_schema_staging_ns: u64,
    owner_teardown_residual_ns: u64,
    commit_ns: u64,
    result_stats_construction_ns: u64,
    executor_store_teardown_ns: u64,
    staged_outputs: u64,
    relation_registrations: usize,
    remaining_store_relations_before_drop: usize,
    runtime_bytes: [usize; 8],
    manager_bytes: [u64; 8],
}

#[cfg(test)]
mod resident_latency_diagnostic_tests {
    use super::{
        finalized_resident_latency_diagnostic_lines, resident_latency_diagnostic_line,
        ResidentLatencyDiagnostic,
    };

    #[test]
    fn certificate_latency_distinguishes_cold_initialization_from_warm_access() {
        let mut cold = ResidentLatencyDiagnostic::new();
        cold.sample = 3;
        cold.certificate_cache_was_warm = false;
        cold.certificate_initialized_here = true;
        cold.certificate_initialization_ns = 41;
        let cold_line =
            resident_latency_diagnostic_line(Some(&cold), 101).expect("cold diagnostic line");
        assert!(cold_line.contains("sample=3"));
        assert!(cold_line.contains("certificate_cache_was_warm=false"));
        assert!(cold_line.contains("certificate_initialized_here=true"));
        assert!(cold_line.contains("certificate_initialization_ns=41"));
        assert!(cold_line.contains("certificate_cache_access_ns=0"));

        let mut warm = ResidentLatencyDiagnostic::new();
        warm.sample = 4;
        warm.certificate_cache_was_warm = true;
        warm.certificate_cache_access_ns = 7;
        let warm_line =
            resident_latency_diagnostic_line(Some(&warm), 102).expect("warm diagnostic line");
        assert!(warm_line.contains("sample=4"));
        assert!(warm_line.contains("certificate_cache_was_warm=true"));
        assert!(warm_line.contains("certificate_initialized_here=false"));
        assert!(warm_line.contains("certificate_initialization_ns=0"));
        assert!(warm_line.contains("certificate_cache_access_ns=7"));
        assert_eq!(resident_latency_diagnostic_line(None, 0), None);
    }

    #[test]
    fn finalized_latency_diagnostics_derive_after_total_and_preserve_sample_order() {
        let mut outer = ResidentLatencyDiagnostic::new();
        outer.sample = 17;
        let prepare_derived = std::cell::Cell::new(false);
        let outer_derived = std::cell::Cell::new(false);

        let lines = finalized_resident_latency_diagnostic_lines(
            101,
            Some(&outer),
            Some(|| {
                prepare_derived.set(true);
                "resident prepare phases: sample=17 total_ns=53".to_string()
            }),
            |diagnostic, total_ns| {
                outer_derived.set(true);
                diagnostic.format_line(total_ns)
            },
        )
        .expect("enabled diagnostics finalize one fixed pair");

        assert!(prepare_derived.get());
        assert!(outer_derived.get());
        assert_eq!(lines.len(), 2);
        assert!(lines[0]
            .as_deref()
            .is_some_and(|line| line.starts_with("resident prepare phases: sample=17 ")));
        assert!(lines[1].as_deref().is_some_and(|line| {
            line.starts_with("resident latency phases: sample=17 total_ns=101 ")
        }));

        let disabled_prepare_called = std::cell::Cell::new(false);
        let disabled_outer_called = std::cell::Cell::new(false);
        let disabled = finalized_resident_latency_diagnostic_lines(
            0,
            None,
            Some(|| {
                disabled_prepare_called.set(true);
                String::new()
            }),
            |diagnostic, total_ns| {
                disabled_outer_called.set(true);
                diagnostic.format_line(total_ns)
            },
        );
        assert!(disabled.is_none());
        assert!(!disabled_prepare_called.get());
        assert!(!disabled_outer_called.get());
    }
}

impl ResidentLatencyDiagnostic {
    fn new() -> Self {
        Self {
            sample: RESIDENT_LATENCY_SAMPLE.fetch_add(1, Ordering::Relaxed),
            ..Self::default()
        }
    }

    fn format_line(&self, total_ns: u64) -> String {
        let additive_phases = [
            self.certificate_input_ns,
            self.prepare_capture_allocation_ns,
            self.launch_submission_ns,
            self.sync_wall_ns,
            self.receipt_d2h_ns,
            self.receipt_decode_schema_staging_ns,
            self.owner_teardown_residual_ns,
            self.commit_ns,
            self.result_stats_construction_ns,
            self.executor_store_teardown_ns,
        ];
        let unattributed_host_ns = resident_latency_unattributed_ns(total_ns, &additive_phases);
        let owner_runtime_bytes_released =
            self.runtime_bytes[4].saturating_sub(self.runtime_bytes[5]);
        let owner_manager_bytes_released =
            self.manager_bytes[4].saturating_sub(self.manager_bytes[5]);
        let executor_runtime_bytes_released =
            self.runtime_bytes[6].saturating_sub(self.runtime_bytes[7]);
        let executor_manager_bytes_released =
            self.manager_bytes[6].saturating_sub(self.manager_bytes[7]);
        format!(
            "resident latency phases: sample={} total_ns={} certificate_input_ns={} certificate_cache_was_warm={} certificate_initialized_here={} certificate_initialization_ns={} certificate_cache_access_ns={} input_setup_ns={} certificate_input_unattributed_ns={} prepare_capture_allocation_ns={} launch_submission_ns={} sync_wall_ns={} device_event_ns_nonadditive={} receipt_d2h_ns={} receipt_decode_schema_staging_ns={} owner_teardown_residual_ns={} commit_ns={} result_stats_construction_ns={} executor_store_teardown_ns={} unattributed_host_ns={} staged_outputs={} relation_registrations={} remaining_store_relations_before_drop={} allocation_snapshot_order=runtime_ready|after_setup|after_prepare|after_launch|after_sync|after_observe|after_commit|after_executor_drop runtime_bytes={:?} manager_bytes={:?} owner_runtime_bytes_released={} owner_manager_bytes_released={} executor_runtime_bytes_released={} executor_manager_bytes_released={} deallocation_calls=unavailable",
            self.sample,
            total_ns,
            self.certificate_input_ns,
            self.certificate_cache_was_warm,
            self.certificate_initialized_here,
            self.certificate_initialization_ns,
            self.certificate_cache_access_ns,
            self.input_setup_ns,
            self.certificate_input_ns
                .saturating_sub(self.certificate_initialization_ns)
                .saturating_sub(self.certificate_cache_access_ns)
                .saturating_sub(self.input_setup_ns),
            self.prepare_capture_allocation_ns,
            self.launch_submission_ns,
            self.sync_wall_ns,
            self.device_event_ns,
            self.receipt_d2h_ns,
            self.receipt_decode_schema_staging_ns,
            self.owner_teardown_residual_ns,
            self.commit_ns,
            self.result_stats_construction_ns,
            self.executor_store_teardown_ns,
            unattributed_host_ns,
            self.staged_outputs,
            self.relation_registrations,
            self.remaining_store_relations_before_drop,
            self.runtime_bytes,
            self.manager_bytes,
            owner_runtime_bytes_released,
            owner_manager_bytes_released,
            executor_runtime_bytes_released,
            executor_manager_bytes_released,
        )
    }
}

#[cfg(test)]
fn resident_latency_diagnostic_line(
    diagnostic: Option<&ResidentLatencyDiagnostic>,
    total_ns: u64,
) -> Option<String> {
    diagnostic.map(|diagnostic| diagnostic.format_line(total_ns))
}

fn finalized_resident_latency_diagnostic_lines<F, G>(
    total_ns: u64,
    diagnostic: Option<&ResidentLatencyDiagnostic>,
    prepare_line: Option<F>,
    format_outer: G,
) -> Option<[Option<String>; 2]>
where
    F: FnOnce() -> String,
    G: FnOnce(&ResidentLatencyDiagnostic, u64) -> String,
{
    let diagnostic = diagnostic?;
    Some([
        prepare_line.map(|prepare_line| prepare_line()),
        Some(format_outer(diagnostic, total_ns)),
    ])
}

fn resident_latency_diagnostics_enabled() -> Result<bool> {
    resolve_bool(None, RESIDENT_LATENCY_DIAGNOSTICS_ENV, false)
}

fn resident_latency_elapsed_ns(started: Option<std::time::Instant>) -> u64 {
    started
        .map(|started| u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

fn resident_latency_unattributed_ns(total_ns: u64, phases: &[u64]) -> u64 {
    phases.iter().copied().fold(total_ns, u64::saturating_sub)
}

/// Result of evaluating a single query in a Datalog program.
pub struct LogicQueryResult {
    /// Display relation name. Ordinary query projections use an internal name such as
    /// `__xlog_query_0`; epistemic materializations use the source predicate name.
    pub relation_name: String,
    /// Output variable names in column order.
    pub columns: Vec<String>,
    /// Per-output-column sort labels in column order.
    pub sort_labels: Vec<String>,
    /// GPU-resident column buffer with the result tuples.
    pub buffer: CudaBuffer,
}

/// A typed scalar downloaded from a completed GPU relation.
///
/// This representation is intentionally independent of Arrow so runtime
/// consumers can serialize exact relation rows without losing XLOG's logical
/// scalar types. Symbol IDs are resolved through the process symbol table and
/// invalid IDs fail closed.
#[derive(Clone, Debug, PartialEq)]
pub enum LogicScalarValue {
    /// Unsigned 32-bit integer.
    U32(u32),
    /// Unsigned 64-bit integer.
    U64(u64),
    /// Signed 32-bit integer.
    I32(i32),
    /// Signed 64-bit integer.
    I64(i64),
    /// 32-bit IEEE 754 floating-point value.
    F32(f32),
    /// 64-bit IEEE 754 floating-point value.
    F64(f64),
    /// Boolean value.
    Bool(bool),
    /// Resolved dictionary-encoded symbol.
    Symbol(String),
}

enum DownloadedLogicColumn {
    U32(Vec<u32>),
    U64(Vec<u64>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Bool(Vec<bool>),
    Symbol(Vec<String>),
}

impl DownloadedLogicColumn {
    fn value(&self, row: usize) -> LogicScalarValue {
        match self {
            Self::U32(values) => LogicScalarValue::U32(values[row]),
            Self::U64(values) => LogicScalarValue::U64(values[row]),
            Self::I32(values) => LogicScalarValue::I32(values[row]),
            Self::I64(values) => LogicScalarValue::I64(values[row]),
            Self::F32(values) => LogicScalarValue::F32(values[row]),
            Self::F64(values) => LogicScalarValue::F64(values[row]),
            Self::Bool(values) => LogicScalarValue::Bool(values[row]),
            Self::Symbol(values) => LogicScalarValue::Symbol(values[row].clone()),
        }
    }
}

/// Default upper bound on witness tuples captured into
/// [`XlogError::ConstraintViolation`] for the first violated constraint before
/// rolling back a staged delta batch. When `witness_rows` exceeds this limit,
/// only the leading prefix of rows is transferred from GPU before host sorting.
pub const DEFAULT_CONSTRAINT_WITNESS_SAMPLE_LIMIT: usize = 256;

impl From<LogicScalarValue> for ConstraintWitnessValue {
    fn from(value: LogicScalarValue) -> Self {
        match value {
            LogicScalarValue::U32(v) => Self::U32(v),
            LogicScalarValue::U64(v) => Self::U64(v),
            LogicScalarValue::I32(v) => Self::I32(v),
            LogicScalarValue::I64(v) => Self::I64(v),
            LogicScalarValue::F32(v) => Self::F32(v),
            LogicScalarValue::F64(v) => Self::F64(v),
            LogicScalarValue::Bool(v) => Self::Bool(v),
            LogicScalarValue::Symbol(v) => Self::Symbol(v),
        }
    }
}

/// Download all logical rows from a GPU relation buffer in deterministic sorted order.
///
/// This is an explicit post-run D2H export for external evidence consumers; it is not
/// part of the resident evaluation hot loop.
pub fn download_logic_rows(
    provider: &CudaKernelProvider,
    buffer: &CudaBuffer,
) -> Result<Vec<Vec<LogicScalarValue>>> {
    download_logic_rows_limited(provider, buffer, None)
}

/// Download at most `max_rows` logical rows from a GPU relation buffer.
pub fn download_logic_rows_prefix(
    provider: &CudaKernelProvider,
    buffer: &CudaBuffer,
    max_rows: usize,
) -> Result<Vec<Vec<LogicScalarValue>>> {
    download_logic_rows_limited(provider, buffer, Some(max_rows))
}

fn download_logic_column_limited(
    provider: &CudaKernelProvider,
    buffer: &CudaBuffer,
    column_index: usize,
    scalar_type: ScalarType,
    max_rows: Option<usize>,
) -> Result<DownloadedLogicColumn> {
    macro_rules! dl {
        ($ty:ty) => {
            match max_rows {
                Some(limit) => {
                    provider.download_column_prefix::<$ty>(buffer, column_index, limit)?
                }
                None => provider.download_column::<$ty>(buffer, column_index)?,
            }
        };
    }
    Ok(match scalar_type {
        ScalarType::U32 => DownloadedLogicColumn::U32(dl!(u32)),
        ScalarType::U64 => DownloadedLogicColumn::U64(dl!(u64)),
        ScalarType::I32 => DownloadedLogicColumn::I32(dl!(i32)),
        ScalarType::I64 => DownloadedLogicColumn::I64(dl!(i64)),
        ScalarType::F32 => DownloadedLogicColumn::F32(dl!(f32)),
        ScalarType::F64 => DownloadedLogicColumn::F64(dl!(f64)),
        ScalarType::Bool => DownloadedLogicColumn::Bool(dl!(bool)),
        ScalarType::Symbol => {
            let ids = dl!(u32);
            let values = ids
                .into_iter()
                .map(|id| {
                    symbol::resolve_checked(id).ok_or_else(|| {
                        XlogError::Execution(format!(
                            "relation column {column_index} contains unknown symbol ID {id}"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            DownloadedLogicColumn::Symbol(values)
        }
    })
}

fn download_logic_rows_limited(
    provider: &CudaKernelProvider,
    buffer: &CudaBuffer,
    max_rows: Option<usize>,
) -> Result<Vec<Vec<LogicScalarValue>>> {
    let logical_rows = provider.validated_logical_row_count(buffer)?;
    let row_count = max_rows.map_or(logical_rows, |limit| logical_rows.min(limit));
    let schema = buffer.schema();
    if schema.arity() == 0 {
        return Ok(vec![Vec::new(); row_count]);
    }

    let mut columns = Vec::with_capacity(schema.arity());
    for column_index in 0..schema.arity() {
        let scalar_type = schema.column_type(column_index).ok_or_else(|| {
            XlogError::Execution(format!(
                "relation schema is missing scalar type for column {column_index}"
            ))
        })?;
        columns.push(download_logic_column_limited(
            provider,
            buffer,
            column_index,
            scalar_type,
            max_rows,
        )?);
    }

    let mut rows = (0..row_count)
        .map(|row| columns.iter().map(|column| column.value(row)).collect())
        .collect::<Vec<Vec<LogicScalarValue>>>();
    rows.sort_by(|left, right| compare_logic_rows(left, right));
    Ok(rows)
}

fn compare_logic_rows(left: &[LogicScalarValue], right: &[LogicScalarValue]) -> CmpOrdering {
    left.iter()
        .zip(right)
        .map(|(left, right)| compare_logic_values(left, right))
        .find(|ordering| *ordering != CmpOrdering::Equal)
        .unwrap_or_else(|| left.len().cmp(&right.len()))
}

fn compare_logic_values(left: &LogicScalarValue, right: &LogicScalarValue) -> CmpOrdering {
    match (left, right) {
        (LogicScalarValue::U32(left), LogicScalarValue::U32(right)) => left.cmp(right),
        (LogicScalarValue::U64(left), LogicScalarValue::U64(right)) => left.cmp(right),
        (LogicScalarValue::I32(left), LogicScalarValue::I32(right)) => left.cmp(right),
        (LogicScalarValue::I64(left), LogicScalarValue::I64(right)) => left.cmp(right),
        (LogicScalarValue::F32(left), LogicScalarValue::F32(right)) => left.total_cmp(right),
        (LogicScalarValue::F64(left), LogicScalarValue::F64(right)) => left.total_cmp(right),
        (LogicScalarValue::Bool(left), LogicScalarValue::Bool(right)) => left.cmp(right),
        (LogicScalarValue::Symbol(left), LogicScalarValue::Symbol(right)) => left.cmp(right),
        _ => logic_value_rank(left).cmp(&logic_value_rank(right)),
    }
}

fn logic_value_rank(value: &LogicScalarValue) -> u8 {
    match value {
        LogicScalarValue::U32(_) => 0,
        LogicScalarValue::U64(_) => 1,
        LogicScalarValue::I32(_) => 2,
        LogicScalarValue::I64(_) => 3,
        LogicScalarValue::F32(_) => 4,
        LogicScalarValue::F64(_) => 5,
        LogicScalarValue::Bool(_) => 6,
        LogicScalarValue::Symbol(_) => 7,
    }
}

/// Result of evaluating an entire Datalog program.
pub struct LogicEvalResult {
    /// One result per `?-` query in the source program.
    pub queries: Vec<LogicQueryResult>,
    /// Execution statistics (populated when profiling is enabled).
    pub stats: Option<ExecutionStats>,
}

/// Runtime state retained by a persistent logic session.
pub struct LogicSessionRuntime {
    reusable_state_identity: Arc<LogicProgramIdentity>,
    executor: Executor,
    /// Extensional base facts retained only for hybrid EDB+IDB predicates so
    /// in-place delta updates preserve base seeds across DRed and recompute.
    hybrid_base_facts: RelationStore,
    profiling: bool,
}

struct ResidentEvaluationOwner {
    provider: Arc<CudaKernelProvider>,
    input_shape: Vec<(String, Schema, u64)>,
    profiling: bool,
    executor: Executor,
    prepared: PreparedResidentGraph,
}

struct LogicProgramIdentity {
    resident_certification: OnceLock<
        std::result::Result<Arc<ResidentGraphCertifiedPlan>, ResidentCertificationFailure>,
    >,
    resident_evaluation_owner: Mutex<Option<ResidentEvaluationOwner>>,
    #[cfg(test)]
    resident_certification_initializations: AtomicU64,
}

enum ResidentCertificationFailure {
    Ordinary(Arc<str>),
    Owned {
        _original: XlogError,
        reported: Arc<xlog_core::error::OwnedDiagnostic>,
    },
}

impl ResidentCertificationFailure {
    fn report(&self) -> XlogError {
        match self {
            Self::Ordinary(message) => {
                XlogError::Execution(format!("resident route certification failed: {message}"))
            }
            Self::Owned { reported, .. } => XlogError::OwnedDiagnostic(Arc::clone(reported)),
        }
    }

    fn report_with_allocation_owner(
        &self,
        scope: &mut CompilationAllocationScope<'_>,
    ) -> XlogError {
        match self {
            Self::Owned { reported, .. } => XlogError::OwnedDiagnostic(Arc::clone(reported)),
            Self::Ordinary(message) => {
                let mut owned = scope.child_scope();
                if let Err(error) = owned.prepare_owner() {
                    return error;
                }
                let result = xlog_core::error::formatted_text_allocation_bytes(format_args!(
                    "resident route certification failed: {message}"
                ))
                .and_then(|bytes| owned.acquire(bytes));
                let error = match result {
                    Ok(_) => XlogError::Execution(format!(
                        "resident route certification failed: {message}"
                    )),
                    Err(error) => error,
                };
                owned.into_failure(error)
            }
        }
    }
}

impl LogicProgramIdentity {
    fn new() -> Self {
        Self {
            resident_certification: OnceLock::new(),
            resident_evaluation_owner: Mutex::new(None),
            #[cfg(test)]
            resident_certification_initializations: AtomicU64::new(0),
        }
    }

    fn take_resident_evaluation_owner(
        &self,
        provider: &Arc<CudaKernelProvider>,
        input_shape: &[(String, Schema, u64)],
        profiling: bool,
    ) -> Result<Option<ResidentEvaluationOwner>> {
        let mut cached = self.resident_evaluation_owner.lock().map_err(|_| {
            XlogError::Execution("resident evaluation owner lock is poisoned".into())
        })?;
        let matches = cached.as_ref().is_some_and(|owner| {
            Arc::ptr_eq(&owner.provider, provider)
                && owner.input_shape == input_shape
                && owner.profiling == profiling
        });
        let owner = cached.take();
        drop(cached);
        Ok(owner.filter(|_| matches))
    }

    fn retain_resident_evaluation_owner(&self, owner: ResidentEvaluationOwner) -> Result<()> {
        let mut cached = self.resident_evaluation_owner.lock().map_err(|_| {
            XlogError::Execution("resident evaluation owner lock is poisoned".into())
        })?;
        let previous = cached.replace(owner);
        drop(cached);
        drop(previous);
        Ok(())
    }

    fn get_or_init_resident_certification(
        &self,
        initialize: impl FnOnce() -> Result<ResidentGraphCertifiedPlan>,
    ) -> Result<Arc<ResidentGraphCertifiedPlan>> {
        let cached = self.resident_certification.get_or_init(|| {
            #[cfg(test)]
            self.resident_certification_initializations
                .fetch_add(1, Ordering::Relaxed);
            initialize().map(Arc::new).map_err(|error| {
                ResidentCertificationFailure::Ordinary(Arc::<str>::from(error.to_string()))
            })
        });
        cached
            .as_ref()
            .map(Arc::clone)
            .map_err(ResidentCertificationFailure::report)
    }

    fn get_or_init_resident_certification_with_outcome(
        &self,
        initialize: impl FnOnce() -> Result<ResidentGraphCertifiedPlan>,
    ) -> Result<(Arc<ResidentGraphCertifiedPlan>, bool, bool)> {
        let cache_was_warm = self.resident_certification.get().is_some();
        let mut initialized_here = false;
        let cached = self.resident_certification.get_or_init(|| {
            initialized_here = true;
            #[cfg(test)]
            self.resident_certification_initializations
                .fetch_add(1, Ordering::Relaxed);
            initialize().map(Arc::new).map_err(|error| {
                ResidentCertificationFailure::Ordinary(Arc::<str>::from(error.to_string()))
            })
        });
        cached
            .as_ref()
            .map(|certified| (Arc::clone(certified), cache_was_warm, initialized_here))
            .map_err(ResidentCertificationFailure::report)
    }

    fn get_or_init_resident_certification_with_allocation_owner(
        &self,
        initialize: impl FnOnce(
            &mut CompilationAllocationScope<'_>,
        ) -> Result<ResidentGraphCertifiedPlan>,
        scope: &mut CompilationAllocationScope<'_>,
    ) -> Result<Arc<ResidentGraphCertifiedPlan>> {
        if let Some(cached) = self.resident_certification.get() {
            return cached
                .as_ref()
                .map(Arc::clone)
                .map_err(|failure| failure.report_with_allocation_owner(scope));
        }
        let mut owned = scope.child_scope();
        owned.prepare_owner()?;
        let mut attempt = Some(owned);
        let cached = self.resident_certification.get_or_init(|| {
            let mut owned = attempt.take().expect("original certificate attempt");
            match initialize(&mut owned) {
                Ok(certificate) => Ok(Arc::new(certificate)),
                Err(original) => {
                    let reported = match original.unowned() {
                        XlogError::AllocationRefused { operation, reason } => {
                            XlogError::AllocationRefused {
                                operation,
                                reason: *reason,
                            }
                        }
                        _ => {
                            let result = xlog_core::error::formatted_text_allocation_bytes(
                                format_args!("resident route certification failed: {original}"),
                            )
                            .and_then(|bytes| owned.acquire(bytes));
                            match result {
                                Ok(_) => XlogError::Execution(format!(
                                    "resident route certification failed: {original}"
                                )),
                                Err(error) => error,
                            }
                        }
                    };
                    let XlogError::OwnedDiagnostic(reported) = owned.into_failure(reported) else {
                        unreachable!("prepared certificate failure owns its diagnostic")
                    };
                    Err(ResidentCertificationFailure::Owned {
                        _original: original,
                        reported,
                    })
                }
            }
        });
        drop(attempt);
        cached
            .as_ref()
            .map(Arc::clone)
            .map_err(|failure| failure.report_with_allocation_owner(scope))
    }

    #[cfg(test)]
    fn resident_certification_initializations(&self) -> u64 {
        self.resident_certification_initializations
            .load(Ordering::Relaxed)
    }
}

/// A materialized derived store produced by one compiled logic program.
///
/// The store's program identity is intentionally opaque. It can be inspected
/// read-only, but only the originating [`LogicProgram`] (or one of its clones)
/// can accept it as reusable execution state.
pub struct LogicMaterializedStore {
    reusable_state_identity: Arc<LogicProgramIdentity>,
    store: RelationStore,
    upper_store: Option<RelationStore>,
}

impl LogicMaterializedStore {
    /// Borrow the lower-bound (`True` / `know`) materialized relations for read-only inspection.
    pub fn as_relation_store(&self) -> &RelationStore {
        &self.store
    }

    /// Borrow the upper-bound (`Possible` / `U`) materialized relations.
    ///
    /// For 2-valued (ordinary) plans where `L == U`, this returns the same store as
    /// [`Self::as_relation_store`]. For 3-valued GPU WFS plans, this returns the
    /// converged upper-bound store `U`.
    pub fn upper_relation_store(&self) -> &RelationStore {
        self.upper_store.as_ref().unwrap_or(&self.store)
    }

    /// Return `true` when this materialized store carries distinct 3-valued `(L, U)` bounds.
    pub fn is_three_valued(&self) -> bool {
        self.upper_store.is_some()
    }

    /// Create an isolated copy-on-write GPU fork of this materialized store
    /// without copying owned relation buffers or recompiling the program.
    ///
    /// Both lower (`L`) and three-valued upper (`U`) relation stores retain
    /// shared references to existing GPU allocations while allowing independent
    /// hypothesis delta evaluations on the forked snapshot.
    pub fn fork_cow(&self) -> Result<Self> {
        let store = self.store.fork_cow()?;
        let upper_store = self
            .upper_store
            .as_ref()
            .map(RelationStore::fork_cow)
            .transpose()?;
        Ok(Self {
            reusable_state_identity: Arc::clone(&self.reusable_state_identity),
            store,
            upper_store,
        })
    }

    /// Return `true` when `name` is present in either bound store (`L` or `U`)
    /// and its underlying GPU storage is currently shared with another view
    /// (for example a sibling [`Self::fork_cow`] snapshot or external DLPack
    /// buffer).
    ///
    /// Callers transferring ownership via [`Self::into_bounds`] can inspect
    /// this before consuming the snapshot so a fail-closed refusal leaves the
    /// materialized state intact.
    pub fn has_shared_relation(&self, name: &str) -> bool {
        self.store.is_cow_shared(name)
            || self
                .upper_store
                .as_ref()
                .is_some_and(|upper| upper.is_cow_shared(name))
    }

    /// Consume this materialized snapshot and return owned `(lower, upper)`
    /// relation stores without copying GPU buffers or performing device-to-host
    /// transfers.
    ///
    /// Consuming `self` retires the reusable program-state identity so the
    /// caller cannot accidentally reuse buffers handed off to external mutable
    /// consumers (such as zero-copy DLPack exports). For two-valued plans,
    /// `upper` is `None`.
    pub fn into_bounds(self) -> (RelationStore, Option<RelationStore>) {
        (self.store, self.upper_store)
    }

    /// Compute the GPU-resident undefined extension `U \ L` for `predicate`.
    ///
    /// Returns `Ok(None)` if `predicate` is absent from the store, an empty GPU buffer
    /// for 2-valued plans (`L == U`), or `provider.diff_gpu(U, L)` for 3-valued WFS plans.
    pub fn undefined_buffer(
        &self,
        provider: &CudaKernelProvider,
        predicate: &str,
    ) -> Result<Option<CudaBuffer>> {
        let Some(upper_store) = self.upper_store.as_ref() else {
            return match self.store.get(predicate) {
                Some(lower) => Ok(Some(provider.create_empty_buffer(lower.schema().clone())?)),
                None => Ok(None),
            };
        };
        let Some(upper) = upper_store.get(predicate) else {
            return Ok(None);
        };
        let Some(lower) = self.store.get(predicate) else {
            return Ok(Some(provider.clone_buffer(upper)?));
        };
        Ok(Some(provider.diff_gpu(upper, lower)?))
    }

    /// Download the deterministic undefined tuples (`U \ L`) for `predicate`.
    pub fn undefined_tuples(
        &self,
        provider: &CudaKernelProvider,
        predicate: &str,
    ) -> Result<Vec<Vec<LogicScalarValue>>> {
        match self.undefined_buffer(provider, predicate)? {
            Some(buffer) => download_logic_rows(provider, &buffer),
            None => Ok(Vec::new()),
        }
    }
}

impl LogicSessionRuntime {
    /// Borrow the live materialized relation store directly without cloning GPU buffers.
    pub fn materialized_store(&self) -> &RelationStore {
        self.executor.store()
    }

    /// Borrow the active runtime configuration of this session executor.
    pub fn runtime_config(&self) -> &RuntimeConfig {
        self.executor.config()
    }

    /// Update the runtime configuration (including execution quotas and profiling)
    /// on this session executor.
    pub fn set_runtime_config(&mut self, config: RuntimeConfig) {
        self.profiling = config.profile;
        self.executor.set_profiling(config.profile);
        self.executor.set_config(config);
    }

    /// Enable or disable runtime common-subexpression elimination on this session executor.
    pub fn set_common_subexpression_elimination(&mut self, enabled: bool) {
        self.executor.set_common_subexpression_elimination(enabled);
    }

    /// Enable or disable persistent build-side hash index caching on this session executor.
    pub fn set_persistent_hash_indexes(&mut self, enabled: bool) {
        self.executor.set_persistent_hash_indexes(enabled);
    }

    /// Return persistent hash-index cache telemetry for the retained executor.
    pub fn join_index_cache_stats(&self) -> JoinIndexCacheStats {
        self.executor.join_index_cache_stats()
    }

    /// Return multiway/Free-Join dispatch telemetry for the retained executor.
    pub fn wcoj_dispatch_stats(&self) -> WcojDispatchStats {
        WcojDispatchStats {
            free_join_dispatch_count: self.executor.free_join_dispatch_count(),
            factorized_delta_dispatch_count: self.executor.factorized_delta_dispatch_count(),
            wcoj_groupby_fusion_dispatch_count: self.executor.wcoj_groupby_fusion_dispatch_count(),
            wcoj_error_decline_count: self.executor.wcoj_error_decline_count(),
            wcoj_fallback: self.executor.wcoj_fallback_stats(),
        }
    }
}

/// Multiway/Free-Join dispatch telemetry counters for a retained session
/// executor. Counts accumulate across evaluates within the session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WcojDispatchStats {
    /// Free Join dispatches taken through the multiway plan.
    pub free_join_dispatch_count: u64,
    /// Factorized recursive-delta dispatches taken in the semi-naive
    /// fixpoint (dense bitvector or sparse hash-set route).
    pub factorized_delta_dispatch_count: u64,
    /// Aggregate-fused group-by-root dispatches (no materialized join rows).
    pub wcoj_groupby_fusion_dispatch_count: u64,
    /// WCOJ pipeline errors that declined to the binary-join fallback.
    pub wcoj_error_decline_count: u64,
    /// Actual fallbacks classified by the route that was attempted.
    pub wcoj_fallback: xlog_runtime::WcojFallbackStats,
}

/// Planner-grade telemetry for a persistent-session relation delta update.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeltaPlannerTelemetry {
    /// True when the relation-delta path reused an existing session/cache.
    pub cache_reused: bool,
    /// Planner decision used for this delta update.
    pub fallback_decision: String,
    /// Number of SCCs affected by the delta dependency closure.
    pub affected_sccs: usize,
    /// Number of SCCs recomputed from scratch.
    pub recomputed_sccs: usize,
    /// Number of SCCs updated incrementally.
    pub incremental_sccs: usize,
    /// Estimated speedup of delta evaluation over full recompute when available.
    pub estimated_delta_speedup: Option<f64>,
    /// Measured speedup of delta evaluation over full recompute when both timings are available.
    pub measured_delta_speedup: Option<f64>,
    /// Human-readable planner guidance for downstream diagnostics.
    pub planner_advice: Vec<String>,
}

impl DeltaPlannerTelemetry {
    /// Build planner telemetry from a delta report and optional timing evidence.
    pub fn from_delta_report(
        report: &LogicDeltaReport,
        cache_reused: bool,
        measured_micros: Option<(u64, u64)>,
    ) -> Self {
        let fallback_decision = if report.affected_sccs == 0 {
            "no_op"
        } else if report.has_deletes || report.recomputed_sccs > 0 {
            "full_recompute_fallback"
        } else {
            "incremental"
        }
        .to_string();
        let estimated_delta_speedup = if report.affected_sccs > 0 {
            Some((report.affected_sccs.max(1) as f64) / (report.incremental_sccs.max(1) as f64))
        } else {
            None
        };
        let measured_delta_speedup = measured_micros.and_then(|(delta_us, full_us)| {
            if delta_us == 0 {
                None
            } else {
                Some(full_us as f64 / delta_us as f64)
            }
        });

        let mut planner_advice = Vec::new();
        if fallback_decision == "full_recompute_fallback" {
            planner_advice.push(
                "full recompute fallback selected; inspect deletes or affected SCC fanout"
                    .to_string(),
            );
        } else if let Some(speedup) = measured_delta_speedup {
            if speedup >= 1.0 {
                planner_advice.push(format!("delta path is faster by {speedup:.2}x"));
            } else {
                planner_advice.push(format!(
                    "full recompute may be faster; delta measured {speedup:.2}x"
                ));
            }
        } else if fallback_decision == "incremental" {
            planner_advice.push(
                "incremental delta path selected; run equivalence timing to measure speedup"
                    .to_string(),
            );
        }

        Self {
            cache_reused,
            fallback_decision,
            affected_sccs: report.affected_sccs,
            recomputed_sccs: report.recomputed_sccs,
            incremental_sccs: report.incremental_sccs,
            estimated_delta_speedup,
            measured_delta_speedup,
            planner_advice,
        }
    }
}

/// Summary for a persistent-session relation delta update.
pub struct LogicDeltaReport {
    /// Number of relation delta entries supplied by the caller before coalescing.
    pub input_delta_count: usize,
    /// Number of changed relation names in the delta batch.
    pub changed_relations: usize,
    /// Changed relation names after coalescing.
    pub changed_relation_names: Vec<String>,
    /// Total inserted rows across all changed relations.
    pub insert_rows: u64,
    /// Total deleted rows across all changed relations.
    pub delete_rows: u64,
    /// True when at least one relation supplied delete rows.
    pub has_deletes: bool,
    /// Number of SCCs whose dependency closure was affected.
    pub affected_sccs: usize,
    /// Number of affected SCCs that were cleared and fully recomputed.
    pub recomputed_sccs: usize,
    /// Number of affected SCCs updated without clearing prior output.
    pub incremental_sccs: usize,
    /// Net insert rows after batch coalescing and insert/delete cancellation.
    pub coalesced_insert_rows: u64,
    /// Net delete rows after batch coalescing and insert/delete cancellation.
    pub coalesced_delete_rows: u64,
    /// Rows canceled because an insert and delete for the same relation matched in the batch.
    pub canceled_rows: u64,
    /// Planner-grade cache, fallback, and speedup telemetry.
    pub planner_telemetry: DeltaPlannerTelemetry,
    /// Metadata-only debug trace for the delta recompute.
    pub debug_trace: Vec<String>,
}

#[derive(Clone, Copy)]
struct PreparedRelationDeltaReportSeed {
    input_delta_count: usize,
    changed_relations: usize,
    coalesced_insert_rows: u64,
    coalesced_delete_rows: u64,
    canceled_rows: u64,
}

struct WfsDeltaCommitMeta<'a> {
    deltas: &'a HashMap<String, RelationDelta>,
    changed_relation_names: Vec<String>,
    insert_rows: u64,
    delete_rows: u64,
    report_seed: Option<PreparedRelationDeltaReportSeed>,
}

/// Device-coalesced relation updates prepared for validation and later application.
///
/// Dropping this value releases its GPU-resident net-delta and cancellation
/// buffers without changing any relation store.
#[must_use = "prepared relation deltas have no effect until they are committed"]
pub struct PreparedRelationDeltaBatch {
    deltas: CoalescedRelationDeltas,
    cancellations: HashMap<String, Vec<RelationDeltaCancellation>>,
    report_seed: PreparedRelationDeltaReportSeed,
}

impl PreparedRelationDeltaBatch {
    /// Borrow the final net relation deltas produced by the device coalescer.
    pub fn net_deltas(&self) -> &HashMap<String, RelationDelta> {
        self.deltas.net_deltas()
    }

    /// Borrow per-relation cancellation traces in global update order.
    pub fn cancellations(&self) -> &HashMap<String, Vec<RelationDeltaCancellation>> {
        &self.cancellations
    }

    fn into_application_parts(self) -> (CoalescedRelationDeltas, PreparedRelationDeltaReportSeed) {
        (self.deltas, self.report_seed)
    }
}

/// A fully staged relation update bound to its authoritative and derived state.
///
/// The exclusive borrows prevent callers from mutating or substituting the
/// authoritative store, cache, or runtime between preparation and commit.
/// Dropping this value discards every staged update and prospective derived
/// state. The authoritative store remains unchanged, while the borrowed cache
/// and runtime slots remain empty because their prior values were consumed by
/// preparation.
///
/// A prepared commit has no API for selecting a different destination:
///
/// ```compile_fail
/// use xlog_gpu::logic::PreparedRelationDeltaCommit;
/// use xlog_runtime::RelationStore;
///
/// fn commit_into_another_store(
///     prepared: PreparedRelationDeltaCommit<'_>,
///     other: &mut RelationStore,
/// ) {
///     prepared.commit(other);
/// }
/// ```
///
/// The source store also remains exclusively borrowed until commit:
///
/// ```compile_fail
/// use std::sync::Arc;
/// use xlog_core::Result;
/// use xlog_cuda::{CudaBuffer, CudaKernelProvider};
/// use xlog_gpu::logic::{
///     LogicMaterializedStore, LogicProgram, LogicSessionRuntime, PreparedRelationDeltaBatch,
/// };
/// use xlog_runtime::RelationStore;
///
/// fn mutate_after_prepare(
///     program: &LogicProgram,
///     provider: Arc<CudaKernelProvider>,
///     store: &mut RelationStore,
///     cache: &mut Option<LogicMaterializedStore>,
///     runtime: &mut Option<LogicSessionRuntime>,
///     batch: PreparedRelationDeltaBatch,
///     replacement: CudaBuffer,
/// ) -> Result<()> {
///     let prepared = program.prepare_relation_delta_commit_with_session_runtime(
///         provider, store, cache, runtime, batch,
///     )?;
///     store.put("fact", replacement);
///     prepared.commit();
///     Ok(())
/// }
/// ```
#[must_use = "dropping a prepared commit discards its staged relation updates"]
pub struct PreparedRelationDeltaCommit<'a> {
    provider: Arc<CudaKernelProvider>,
    authoritative_relation_store: &'a mut RelationStore,
    cached_store_slot: &'a mut Option<LogicMaterializedStore>,
    session_runtime_slot: &'a mut Option<LogicSessionRuntime>,
    staged_base_updates: Vec<(String, CudaBuffer)>,
    prospective_cached_store: Option<LogicMaterializedStore>,
    prospective_session_runtime: Option<LogicSessionRuntime>,
    report: LogicDeltaReport,
}

impl PreparedRelationDeltaCommit<'_> {
    /// Borrow the prospective materialized derived/cache store.
    ///
    /// This store is suitable for direct query-result comparison. It must not
    /// seed an independent full recompute because it contains intensional heads
    /// that an executor may union with newly derived rows. For a no-op batch it
    /// returns retained derived state when available, or the unchanged
    /// authoritative store otherwise.
    pub fn prospective_derived_store(&self) -> &RelationStore {
        if let Some(store) = self.prospective_cached_store.as_ref() {
            return &store.store;
        }
        if let Some(runtime) = self.prospective_session_runtime.as_ref() {
            return runtime.executor.store();
        }
        &*self.authoritative_relation_store
    }

    /// Borrow the staged upper bound for a three-valued query comparison.
    /// Two-valued plans and batches without a materialized snapshot return `None`.
    pub fn prospective_upper_derived_store(&self) -> Option<&RelationStore> {
        self.prospective_cached_store.as_ref()?.upper_store.as_ref()
    }

    /// Clone the authoritative base snapshot with every staged base update overlaid.
    ///
    /// This fallible, on-demand snapshot is the correct seed for an independent
    /// full recompute. It includes staged relations that were absent from the
    /// authoritative store and does not mutate authoritative contents or
    /// versions. Ordinary prepare and commit paths do not pay for these clones.
    pub fn clone_prospective_base_store(&self) -> Result<RelationStore> {
        let mut authoritative_names = self
            .authoritative_relation_store
            .names()
            .filter(|name| {
                !self
                    .staged_base_updates
                    .iter()
                    .any(|(staged_name, _)| staged_name == name)
            })
            .collect::<Vec<_>>();
        authoritative_names.sort_unstable();
        let mut cloned = RelationStore::new(self.provider.clone());
        cloned.try_reserve_relations(authoritative_names.len() + self.staged_base_updates.len())?;

        for name in authoritative_names {
            let buffer = self.authoritative_relation_store.get(name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Authoritative relation {name} disappeared while cloning prospective base state"
                ))
            })?;
            let context = format!("cloning prospective base relation '{name}'");
            let cloned_buffer = self
                .provider
                .clone_buffer(buffer)
                .map_err(|error| relation_clone_error(context, error))?;
            cloned.put(name, cloned_buffer);
        }

        for (name, buffer) in &self.staged_base_updates {
            let context = format!("cloning staged prospective base relation '{name}'");
            let cloned_buffer = self
                .provider
                .clone_buffer(buffer)
                .map_err(|error| relation_clone_error(context, error))?;
            cloned.put(name, cloned_buffer);
        }
        Ok(cloned)
    }

    /// Install every staged base update and derived-state replacement together.
    ///
    /// All allocation, destination-capacity reservation, recomputation,
    /// constraint validation, and buffer cloning has completed before this
    /// method is available, so committing only moves owned values and is
    /// infallible.
    pub fn commit(self) -> LogicDeltaReport {
        for (name, buffer) in self.staged_base_updates {
            self.authoritative_relation_store.put_owned(name, buffer);
        }
        *self.cached_store_slot = self.prospective_cached_store;
        *self.session_runtime_slot = self.prospective_session_runtime;
        self.report
    }
}

/// Metadata describing one violated authored integrity constraint observed
/// in a staged prospective GPU relation store before rollback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViolatedGpuConstraint {
    /// Source-order constraint index encoded by the compiler-generated relation.
    pub constraint_index: usize,
    /// Compiler-generated witness relation name (`__xlog_constraint_{i}`).
    pub relation_name: String,
    /// Human-readable constraint body when available.
    pub body: Option<String>,
    /// Projected variable names corresponding to each witness column.
    pub witness_columns: Vec<String>,
    /// Number of materialized witness rows on GPU.
    pub witness_rows: usize,
}

/// Exact distinct values projected from one witness column across every
/// violated constraint in a staged GPU delta batch before rollback.
#[derive(Debug, Clone, PartialEq)]
pub struct DistinctConstraintKeySummary {
    /// Canonically sorted, deduplicated witness values for the requested column.
    pub distinct_values: Vec<ConstraintWitnessValue>,
    /// Source-order indices of violated constraints that did not project the
    /// requested column (for example ground constraints or constraints without
    /// that variable) and therefore apply unconditionally to the entire batch.
    pub unmatched_constraint_indices: Vec<usize>,
}

enum ViolatedProspectiveState {
    SessionRuntime(LogicSessionRuntime),
    WfsStore(RelationStore),
}

impl ViolatedProspectiveState {
    fn store(&self) -> &RelationStore {
        match self {
            Self::SessionRuntime(runtime) => runtime.executor.store(),
            Self::WfsStore(store) => store,
        }
    }
}

/// Staged GPU relation-delta evaluation that violated one or more integrity
/// constraints and cannot be committed.
///
/// While alive, callers can inspect every violated constraint in source order,
/// borrow live GPU witness buffers with zero host payload transfer, build a
/// GPU-deduplicated single-column key buffer across all violated constraints,
/// or download the complete deduplicated key set without prefix truncation.
/// Dropping this handle rolls back cleanly by discarding the failed prospective
/// GPU state while keeping the authoritative base relation store unchanged.
#[must_use = "inspect violations or convert to an error before dropping"]
pub struct ViolatedRelationDelta {
    provider: Arc<CudaKernelProvider>,
    prospective: ViolatedProspectiveState,
    violations: Vec<ViolatedGpuConstraint>,
}

impl ViolatedRelationDelta {
    /// Return every violated ordinary integrity constraint in source order.
    pub fn violations(&self) -> &[ViolatedGpuConstraint] {
        &self.violations
    }

    /// Borrow the uncommitted prospective derived lower store before rollback.
    pub fn prospective_derived_store(&self) -> &RelationStore {
        self.prospective.store()
    }

    /// Borrow the GPU-resident witness buffer for one violated constraint
    /// without transferring payload rows to the host.
    pub fn constraint_buffer(&self, constraint_index: usize) -> Option<&CudaBuffer> {
        let violation = self
            .violations
            .iter()
            .find(|violation| violation.constraint_index == constraint_index)?;
        self.prospective.store().get(&violation.relation_name)
    }

    /// Build a single deduplicated GPU buffer containing every distinct value
    /// at `column_index` across all violated constraints that project that
    /// column, with zero host payload transfer.
    ///
    /// Constraints with fewer witness columns than `column_index + 1` (such as
    /// zero-variable ground constraints) are reported in the returned
    /// `unmatched_constraint_indices` vector. Returns an error if matched
    /// constraints disagree on the column's scalar type.
    pub fn distinct_column_buffer_on_gpu(
        &self,
        column_index: usize,
    ) -> Result<(Option<CudaBuffer>, Vec<usize>)> {
        self.collect_distinct_column_buffer_on_gpu(|violation| {
            (column_index < violation.witness_columns.len()).then_some(column_index)
        })
    }

    /// Build a single deduplicated GPU buffer containing every distinct value
    /// of witness variable `column_name` across all violated constraints that
    /// project it, with zero host payload transfer.
    ///
    /// Constraints that do not project `column_name` are reported in the
    /// returned `unmatched_constraint_indices` vector. Returns an error if
    /// matched constraints disagree on the column's scalar type.
    pub fn distinct_column_buffer_by_name_on_gpu(
        &self,
        column_name: &str,
    ) -> Result<(Option<CudaBuffer>, Vec<usize>)> {
        self.collect_distinct_column_buffer_on_gpu(|violation| {
            violation
                .witness_columns
                .iter()
                .position(|name| name == column_name)
        })
    }

    /// Extract the complete, canonically sorted, deduplicated set of values at
    /// `column_index` across all violated constraints by deduplicating on GPU
    /// before downloading only the unique keys.
    pub fn distinct_column_values(
        &self,
        column_index: usize,
    ) -> Result<DistinctConstraintKeySummary> {
        self.collect_distinct_column_values(|violation| {
            (column_index < violation.witness_columns.len()).then_some(column_index)
        })
    }

    /// Extract the complete, canonically sorted, deduplicated set of values
    /// for witness variable `column_name` across all violated constraints by
    /// deduplicating on GPU before downloading only the unique keys.
    pub fn distinct_column_values_by_name(
        &self,
        column_name: &str,
    ) -> Result<DistinctConstraintKeySummary> {
        self.collect_distinct_column_values(|violation| {
            violation
                .witness_columns
                .iter()
                .position(|name| name == column_name)
        })
    }

    /// Convert this staged violation handle into the standard
    /// [`XlogError::ConstraintViolation`] error for the first violated
    /// constraint, capturing its bounded witness sample before rollback.
    pub fn into_error(self) -> Result<XlogError> {
        let first = self.violations.first().ok_or_else(|| {
            XlogError::Execution(
                "ViolatedRelationDelta constructed without any violated constraints".to_string(),
            )
        })?;
        build_constraint_violation_error_from_store(
            self.provider.as_ref(),
            self.prospective.store(),
            first,
        )
    }

    fn collect_distinct_column_buffer_on_gpu(
        &self,
        mut resolve_col: impl FnMut(&ViolatedGpuConstraint) -> Option<usize>,
    ) -> Result<(Option<CudaBuffer>, Vec<usize>)> {
        let store = self.prospective.store();
        let mut matched: Vec<CudaBuffer> = Vec::new();
        let mut expected_type: Option<ScalarType> = None;
        let mut unmatched = Vec::new();

        for violation in &self.violations {
            let buf = store.get(&violation.relation_name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Missing constraint witness relation {} in prospective store",
                    violation.relation_name
                ))
            })?;
            let Some(col_idx) = resolve_col(violation) else {
                unmatched.push(violation.constraint_index);
                continue;
            };
            let Some(scalar_type) = buf.schema().column_type(col_idx) else {
                unmatched.push(violation.constraint_index);
                continue;
            };
            if let Some(prev_type) = expected_type {
                if prev_type != scalar_type {
                    return Err(XlogError::Execution(format!(
                        "Cannot merge GPU constraint key buffers with mismatched scalar types ({prev_type:?} vs {scalar_type:?}); use distinct_column_values* for heterogeneous columns"
                    )));
                }
            } else {
                expected_type = Some(scalar_type);
            }
            matched.push(self.provider.extract_column(buf, col_idx)?);
        }

        if matched.is_empty() {
            return Ok((None, unmatched));
        }
        let refs: Vec<&CudaBuffer> = matched.iter().collect();
        let deduped = self.provider.union_many_gpu(&refs)?;
        Ok((Some(deduped), unmatched))
    }

    fn collect_distinct_column_values(
        &self,
        mut resolve_col: impl FnMut(&ViolatedGpuConstraint) -> Option<usize>,
    ) -> Result<DistinctConstraintKeySummary> {
        let store = self.prospective.store();
        let mut groups: Vec<(ScalarType, Vec<CudaBuffer>)> = Vec::new();
        let mut unmatched = Vec::new();

        for violation in &self.violations {
            let buf = store.get(&violation.relation_name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Missing constraint witness relation {} in prospective store",
                    violation.relation_name
                ))
            })?;
            let Some(col_idx) = resolve_col(violation) else {
                unmatched.push(violation.constraint_index);
                continue;
            };
            let Some(scalar_type) = buf.schema().column_type(col_idx) else {
                unmatched.push(violation.constraint_index);
                continue;
            };
            let extracted = self.provider.extract_column(buf, col_idx)?;
            if let Some((_, buffers)) = groups.iter_mut().find(|(ty, _)| *ty == scalar_type) {
                buffers.push(extracted);
            } else {
                groups.push((scalar_type, vec![extracted]));
            }
        }

        let mut logic_values = Vec::new();
        for (scalar_type, buffers) in groups {
            let refs: Vec<&CudaBuffer> = buffers.iter().collect();
            let deduped = self.provider.union_many_gpu(&refs)?;
            let row_count = self.provider.validated_logical_row_count(&deduped)?;
            let column = download_logic_column_limited(
                self.provider.as_ref(),
                &deduped,
                0,
                scalar_type,
                None,
            )?;
            for row in 0..row_count {
                logic_values.push(column.value(row));
            }
        }

        logic_values.sort_by(compare_logic_values);
        logic_values
            .dedup_by(|left, right| compare_logic_values(left, right) == CmpOrdering::Equal);
        let distinct_values = logic_values
            .into_iter()
            .map(ConstraintWitnessValue::from)
            .collect();

        Ok(DistinctConstraintKeySummary {
            distinct_values,
            unmatched_constraint_indices: unmatched,
        })
    }
}

/// Outcome of staging a GPU relation-delta batch before commit.
#[must_use = "commit a ready delta or inspect violations before dropping"]
pub enum StagedRelationDeltaOutcome<'a> {
    /// Every authored integrity constraint passed; the caller may commit
    /// infallibly via [`PreparedRelationDeltaCommit::commit`].
    Ready(PreparedRelationDeltaCommit<'a>),
    /// One or more integrity constraints produced witness rows; the batch
    /// cannot be committed and dropping the handle rolls back atomically.
    Violated(ViolatedRelationDelta),
}

/// One stratum of a stratified epistemic plan: the epistemic head(s) it
/// materializes plus the GPU executable plan that computes them.
///
/// Lower strata are executed first; their GATED head outputs are written into the
/// relation store as base relations BEFORE higher strata run, so a higher
/// stratum's `know`/`possible` over a lower head gates against the materialized
/// (now-base) relation through the existing tuple-key membership filter.
#[derive(Clone)]
struct StratumExecutable {
    /// The stratum's GPU plan: single-head or joint multi-head split. The gated
    /// head relation name(s) are recovered from the plan's reductions at runtime.
    plan: StratumPlanKind,
}

#[derive(Clone)]
struct StratifiedExecutable {
    strata: Vec<StratumExecutable>,
    /// Single ordinary closure and authored-constraint stage executed only after
    /// every modal stratum has materialized its gated heads.
    ordinary_post: GpuOrdinaryPass,
}

#[derive(Clone)]
enum StratumPlanKind {
    Single(Box<EpistemicExecutablePlan>),
    Split(Box<EpistemicSplitExecutablePlan>),
    /// A higher stratum that RECURSES over a lower stratum's materialized
    /// (now-base) determined head. Once the determined head is a base relation in
    /// the store, its `know`/`possible` modal is over an invariant relation, so the
    /// stratum is admissible Case-A: the modal resolves to an ordinary join (no
    /// second gate) and the recursive semi-naive engine iterates the fixpoint. The
    /// reduced ordinary program drives an ordinary RIR plan whose head IS this
    /// stratum's user-visible output relation.
    Ordinary {
        plan: Box<ExecutionPlan>,
        /// User-visible output head predicate(s) this stratum computes.
        head_predicates: Vec<String>,
    },
}

#[derive(Clone)]
enum LogicExecutionPlan {
    Ordinary(Box<ExecutionPlan>),
    EpistemicG91Compatibility(Box<EpistemicG91CompatibilityGpuPlan>),
    EpistemicWfsGpu(Box<EpistemicWfsGpuPlan>),
    EpistemicSingle(Box<EpistemicExecutablePlan>),
    EpistemicSplit(Box<EpistemicSplitExecutablePlan>),
    /// Stratified epistemic execution: ordered strata, each materializing its
    /// gated head(s) into the store before the next stratum runs.
    EpistemicStratified(Box<StratifiedExecutable>),
}

#[derive(Clone)]
struct EpistemicG91CompatibilityGpuPlan {
    upper_bound: GpuEvaluationPass,
    refinement: GpuEvaluationPass,
    snapshot_relations: BTreeMap<String, String>,
    convergence_predicates: Vec<String>,
    max_iterations: usize,
}

#[derive(Clone)]
enum GpuEvaluationPass {
    Ordinary(Box<GpuOrdinaryPass>),
    Wfs(Box<EpistemicWfsGpuPlan>),
}

#[derive(Clone)]
struct EpistemicWfsGpuPlan {
    overapprox: GpuOrdinaryPass,
    lower: GpuOrdinaryPass,
    upper: GpuOrdinaryPass,
    intensional_predicates: Vec<String>,
    upper_fixed_names: HashMap<String, String>,
    lower_fixed_names: HashMap<String, String>,
    max_iterations: usize,
}

#[derive(Clone)]
struct GpuOrdinaryPass {
    plan: ExecutionPlan,
    schemas: HashMap<String, Schema>,
    rel_ids: HashMap<String, RelId>,
}

/// Compile-time epistemic provenance, retained even when the executable plan is
/// `Ordinary` (e.g. a Case-A recursive epistemic fixpoint whose modal literals were
/// resolved into invariant joins). This carries the source's epistemic literals so
/// the epistemic plan dump can emit a stable id for a recursive epistemic fixpoint that no
/// longer carries an epistemic GPU plan.
#[derive(Clone)]
struct EpistemicProvenance {
    /// How the epistemic source was reduced for execution.
    reduction: &'static str,
    /// Epistemic `know`/`possible` literals (with negation) seen in the source EIR.
    literals: Vec<xlog_ir::EirEpistemicLiteral>,
    /// Whether ordinary-plan query results retain the source epistemic relation name
    /// and logical zero-column shape instead of exposing compiler projection details.
    surface_source_queries: bool,
}

/// A compiled Datalog program ready for GPU evaluation.
#[derive(Clone)]
pub struct LogicProgram {
    reusable_state_identity: Arc<LogicProgramIdentity>,
    /// Merged authored program retained for public diagnostics and result labels.
    source_program: Program,
    /// Normalized or reduced program used by compilation and execution.
    program: Program,
    /// Normalized program retained before modal-stripping epistemic reductions
    /// so Why-Provenance preserves authored modal premise kinds (`know`,
    /// `not know`, `possible`, `not possible`).
    provenance_source_program: Option<Program>,
    /// Integrity constraints as authored before normalization, retained only when
    /// their order matches the source-order constraint provenance used by the plan.
    authored_constraints: Option<Vec<Constraint>>,
    plan: LogicExecutionPlan,
    schemas: HashMap<String, Schema>,
    rel_ids: HashMap<String, RelId>,
    fact_arity_qualifications: OnceLock<BTreeSet<String>>,
    fact_relation_names: OnceLock<HashSet<String>>,
    /// `Some` iff the source program contained epistemic literals (regardless of
    /// whether the executable plan ended up epistemic or ordinary).
    epistemic_provenance: Option<EpistemicProvenance>,
}

/// A self-contained XLOG program whose selected zero-arity queries define
/// a semantic task's positive support. Compilation preserves the authored
/// source; observation executes the canonical GPU evaluator before deriving any
/// result. Presence is `True` and absence is `Neither`, never negative support.
/// Other native observers may produce `False` or `Both`; all four values share
/// the same task-result contract. Source facts are the complete concrete inputs,
/// and query ordinals retain the caller's order. No caller-supplied answers enter
/// this adapter.
pub struct SemanticLogicTaskProgram {
    source: String,
    query_ordinals: Vec<usize>,
    program: LogicProgram,
    editable: Option<Arc<xlog_cuda::SemanticProgramAdmission>>,
    // The actual input owner retires after the source, selector, and program.
    allocation_owner: Option<Arc<dyn Send + Sync>>,
    compiler_allocations: Option<Arc<dyn Send + Sync>>,
    endpoint_allocations: Option<Arc<dyn Send + Sync>>,
}

impl std::fmt::Debug for SemanticLogicTaskProgram {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SemanticLogicTaskProgram")
            .field("source", &self.source)
            .field("query_ordinals", &self.query_ordinals)
            .finish_non_exhaustive()
    }
}

impl SemanticLogicTaskProgram {
    /// Compile a complete source program and select its original query roster.
    /// This performs no GPU execution; the native semantic owner calls `observe`
    /// during cold binding, including when restoring a retained task.
    pub fn compile(source: String, query_ordinals: Vec<usize>) -> Result<Self> {
        Self::compile_owned(source, query_ordinals, &mut None)
    }

    /// Compile the same complete canonical source using its original host
    /// allocation owner. This performs no model construction or GPU execution.
    pub fn compile_with_allocation_owner(
        source: String,
        query_ordinals: Vec<usize>,
        reserve: &mut dyn FnMut(u64) -> Result<Arc<dyn Send + Sync>>,
    ) -> Result<Self> {
        Self::compile_owned(source, query_ordinals, &mut Some(reserve))
    }

    fn compile_owned(
        source: String,
        query_ordinals: Vec<usize>,
        reserve: &mut Option<&mut dyn FnMut(u64) -> Result<Arc<dyn Send + Sync>>>,
    ) -> Result<Self> {
        let mut scope = reserve.as_deref_mut().map(|reserve| {
            xlog_logic::compile::CompilationAllocationScope::new(
                reserve as &mut dyn FnMut(u64) -> Result<Arc<dyn Send + Sync>>,
            )
        });
        if let Some(scope) = scope.as_mut() {
            scope.prepare_owner()?;
        }
        let result = Self::compile_owned_core(source, query_ordinals, &mut scope.as_mut());
        match (result, scope) {
            (Ok(mut program), Some(scope)) => {
                program.endpoint_allocations = Some(scope.into_owner()?);
                Ok(program)
            }
            (Err(error), Some(scope)) => Err(scope.into_failure(error)),
            (result, None) => result,
        }
    }

    fn compile_owned_core(
        source: String,
        query_ordinals: Vec<usize>,
        scope: &mut Option<&mut xlog_logic::compile::CompilationAllocationScope<'_>>,
    ) -> Result<Self> {
        if query_ordinals.is_empty() || query_ordinals.len() > u32::MAX as usize {
            return Err(semantic_task_compilation_error(
                scope,
                format_args!("semantic task requires a finite nonempty query roster"),
            ));
        }
        let (program, compiler_allocations) = match scope.as_deref_mut() {
            Some(scope) => {
                let (program, owner) =
                    LogicProgram::compile_source_with_allocation_owner(&source, &mut |bytes| {
                        scope.reserve_allocation(bytes)
                    })?;
                (program, Some(owner))
            }
            None => (LogicProgram::compile(&source)?, None),
        };
        let program = TemporaryCompilation {
            value: program,
            _owner: compiler_allocations,
        };
        if !program.value.source_program.imports.is_empty() {
            return Err(semantic_task_compilation_error(
                scope,
                format_args!(
                    "semantic task source must contain its complete program without imports"
                ),
            ));
        }
        for &ordinal in &query_ordinals {
            let query = program
                .value
                .source_program
                .queries
                .get(ordinal)
                .ok_or_else(|| {
                    semantic_task_compilation_error(
                        scope,
                        format_args!("semantic task query ordinal {ordinal} is absent"),
                    )
                })?;
            let _validation_owner = match scope.as_deref_mut() {
                Some(scope) => Some(
                    scope.reserve_allocation(semantic_query_validation_allocation_bytes(query)?)?,
                ),
                None => None,
            };
            if !query_output_vars(query).is_empty() {
                return Err(semantic_task_compilation_error(
                    scope,
                    format_args!(
                        "semantic task query ordinal {ordinal} must have a zero-arity result",
                    ),
                ));
            }
        }
        Ok(Self {
            source,
            query_ordinals,
            program: program.value,
            editable: None,
            allocation_owner: None,
            compiler_allocations: program._owner,
            endpoint_allocations: None,
        })
    }

    /// Retain the original task-input allocation owner through this program's
    /// actual lifetime. Repeated attachment must name the same original owner.
    pub fn retain_allocation_owner(mut self, owner: Arc<dyn Send + Sync>) -> Self {
        if let Some(original) = &self.allocation_owner {
            assert!(
                Arc::ptr_eq(original, &owner),
                "semantic task input allocation owner is already attached"
            );
        } else {
            self.allocation_owner = Some(owner);
        }
        self
    }

    /// Bind the independently admitted editable source to the observer without
    /// deriving candidate syntax or order from the observer's expected answers.
    pub fn with_editable_program(
        mut self,
        editable: Arc<xlog_cuda::SemanticProgramAdmission>,
    ) -> Self {
        self.editable = Some(editable);
        self
    }
}

fn semantic_task_compilation_error(
    scope: &mut Option<&mut xlog_logic::compile::CompilationAllocationScope<'_>>,
    arguments: std::fmt::Arguments<'_>,
) -> XlogError {
    if let Some(scope) = scope.as_deref_mut() {
        let bytes = match xlog_core::error::formatted_text_allocation_bytes(arguments) {
            Ok(bytes) => bytes,
            Err(error) => return error,
        };
        if let Err(error) = scope.acquire(bytes) {
            return error;
        }
    }
    XlogError::Compilation(std::fmt::format(arguments))
}

fn semantic_query_validation_allocation_bytes(query: &Query) -> Result<u64> {
    let mut variables = 0usize;
    let mut text = 0u64;
    let mut overflow = false;
    query.atom.visit_variables(&mut |name| {
        if let Some(count) = variables.checked_add(1) {
            variables = count;
        } else {
            overflow = true;
        }
        if let Some(bytes) = text.checked_add(name.len() as u64) {
            text = bytes;
        } else {
            overflow = true;
        }
    });
    if overflow {
        return Err(XlogError::allocation_extent_overflow("semantic query"));
    }
    // Original per-term variable lists, deduplication table and owned result
    // strings are acquired before the unchanged zero-arity validation runs.
    xlog_logic::compile::push_vector_allocation_bytes::<&str>(variables)?
        .checked_add(xlog_logic::compile::hash_allocation_bytes::<&str, ()>(
            variables,
        )?)
        .and_then(|n| {
            n.checked_add(
                xlog_logic::compile::push_vector_allocation_bytes::<String>(variables).ok()?,
            )
        })
        .and_then(|n| n.checked_add(text))
        .ok_or_else(|| XlogError::allocation_extent_overflow("semantic query"))
}

/// Lower an admitted editable source to the exact positive scalar program bank
/// consumed by the resident semantic evaluator. The independent observer is
/// deliberately absent: it may supply expected truth, never candidate syntax.
pub fn compile_positive_task(
    initial_theory: &str,
    input_facts: &str,
    statements: &[&str],
    query_records: &[u32],
) -> Result<xlog_cuda::SemanticProgramAdmission> {
    compile_positive_task_owned(initial_theory, input_facts, statements, query_records, None)
        .map(|(program, _)| program)
}

/// Original positive task compiler with a retained owner for the resulting
/// native program. Transient parser/compiler/certificate leases retire only
/// after their real ASTs and plans; global symbol leases stay in that registry.
pub struct PositiveTaskAllocations {
    _result: Arc<dyn Send + Sync>,
}

/// Reserve actual source and typed compiler geometry through the caller's
/// original capacity owner, then use the same validators and full compiler.
pub fn compile_positive_task_with_allocation_owner(
    initial_theory: &str,
    input_facts: &str,
    statements: &[&str],
    query_records: &[u32],
    reserve: &mut dyn FnMut(u64) -> Result<Arc<dyn Send + Sync>>,
) -> Result<(xlog_cuda::SemanticProgramAdmission, PositiveTaskAllocations)> {
    let (program, owner) = compile_positive_task_owned(
        initial_theory,
        input_facts,
        statements,
        query_records,
        Some(reserve),
    )?;
    Ok((
        program,
        PositiveTaskAllocations {
            _result: owner.expect("original compiler allocation owner"),
        },
    ))
}

fn reserve_positive_host(
    reserve: &mut Option<&mut dyn FnMut(u64) -> Result<Arc<dyn Send + Sync>>>,
    bytes: u64,
) -> Result<Option<Arc<dyn Send + Sync>>> {
    reserve
        .as_deref_mut()
        .map(|reserve| reserve(bytes))
        .transpose()
}

struct OwnedPositiveSource {
    program: Program,
    _owner: Option<Arc<dyn Send + Sync>>,
}

fn parse_positive_source(
    source: &str,
    reserve: &mut Option<&mut dyn FnMut(u64) -> Result<Arc<dyn Send + Sync>>>,
) -> Result<OwnedPositiveSource> {
    let owner = match reserve.as_deref_mut() {
        Some(reserve) => Some(reserve(
            xlog_logic::parser::parse_program_allocation_bound(source)?,
        )?),
        None => None,
    };
    let program = match reserve.as_deref_mut() {
        Some(reserve) => {
            xlog_logic::parser::parse_program_with_symbol_allocation_owner(source, &mut |bytes| {
                reserve(u64::try_from(bytes).map_err(|_| {
                    XlogError::Compilation("symbol allocation extent overflow".into())
                })?)
            })?
        }
        None => xlog_logic::parse_program(source)?,
    };
    Ok(OwnedPositiveSource {
        program,
        _owner: owner,
    })
}

fn positive_source_extent(
    initial_theory: &str,
    input_facts: &str,
    statements: &[&str],
) -> Result<u64> {
    let overflow = || XlogError::Compilation("editable source allocation extent overflow".into());
    let mut bytes = initial_theory
        .len()
        .checked_add(input_facts.len())
        .and_then(|n| n.checked_add(2))
        .ok_or_else(overflow)?;
    for statement in statements {
        bytes = bytes
            .checked_add(statement.len())
            .and_then(|n| n.checked_add(5))
            .ok_or_else(overflow)?;
    }
    u64::try_from(bytes).map_err(|_| overflow())
}

fn positive_debug_extent(value: impl std::fmt::Debug) -> Result<usize> {
    struct Counter(usize);
    impl std::fmt::Write for Counter {
        fn write_str(&mut self, text: &str) -> std::fmt::Result {
            self.0 = self.0.checked_add(text.len()).ok_or(std::fmt::Error)?;
            Ok(())
        }
    }
    let mut counter = Counter(0);
    std::fmt::write(&mut counter, format_args!("{value:#?}"))
        .map_err(|_| XlogError::Compilation("resident certificate text extent overflow".into()))?;
    Ok(counter.0)
}

fn positive_schema_extent(schema: &Schema) -> Result<usize> {
    let overflow = || XlogError::Compilation("resident schema allocation extent overflow".into());
    let mut bytes = std::mem::size_of::<Schema>();
    for (name, _) in &schema.columns {
        bytes = bytes
            .checked_add(std::mem::size_of::<(String, ScalarType)>())
            .and_then(|n| n.checked_add(name.len()))
            .ok_or_else(overflow)?;
    }
    for label in schema.sort_labels() {
        bytes = bytes
            .checked_add(std::mem::size_of::<String>())
            .and_then(|n| n.checked_add(label.len()))
            .ok_or_else(overflow)?;
    }
    bytes
        .checked_add(
            schema
                .key_columns
                .len()
                .checked_mul(std::mem::size_of::<usize>())
                .ok_or_else(overflow)?,
        )
        .ok_or_else(overflow)
}

fn compile_positive_task_owned(
    initial_theory: &str,
    input_facts: &str,
    statements: &[&str],
    query_records: &[u32],
    mut reserve: Option<&mut dyn FnMut(u64) -> Result<Arc<dyn Send + Sync>>>,
) -> Result<(
    xlog_cuda::SemanticProgramAdmission,
    Option<Arc<dyn Send + Sync>>,
)> {
    use xlog_cuda::{SemanticProgramAdmission, SemanticProgramFact};

    if statements.is_empty()
        || statements.len() > u32::MAX as usize
        || query_records.is_empty()
        || query_records.len() > u32::MAX as usize
        || query_records
            .iter()
            .any(|record| *record as usize >= statements.len())
    {
        return Err(XlogError::Compilation(
            "editable semantic task requires a finite nonempty query roster".into(),
        ));
    }

    let theory_owner = parse_positive_source(initial_theory, &mut reserve)?;
    let theory = &theory_owner.program;
    let facts_owner = parse_positive_source(input_facts, &mut reserve)?;
    let facts = &facts_owner.program;
    if theory.predicates.len() > u32::MAX as usize
        || !positive_task_source_only(&theory)
        || !positive_task_source_only(&facts)
        || !facts.predicates.is_empty()
        || facts.rules.iter().any(|rule| !rule.is_fact())
    {
        return Err(XlogError::Compilation(
            "editable semantic source requires declarations, positive scalar rules and separate ground facts only".into(),
        ));
    }
    // The ordered source and selector storage are reserved before collection.
    let selector_bytes = query_records
        .len()
        .checked_mul(std::mem::size_of::<&str>())
        .ok_or_else(|| {
            XlogError::Compilation("editable selector allocation extent overflow".into())
        })?;
    let _selector_owner = reserve_positive_host(&mut reserve, selector_bytes as u64)?;
    let selected_statements = query_records
        .iter()
        .map(|record| statements[*record as usize])
        .collect::<Vec<_>>();
    let selected_source_bytes =
        positive_source_extent(initial_theory, input_facts, &selected_statements)?;
    let _executable_owner = reserve_positive_host(&mut reserve, selected_source_bytes)?;
    let executable_source = positive_task_source(initial_theory, input_facts, &selected_statements);
    // One B-tree node per original declaration is an upper envelope even at
    // minimum occupancy; all eleven key/value slots and twelve edges are real
    // canonical B-tree node geometry, not a source-name tariff.
    let predicate_bytes = theory
        .predicates
        .iter()
        .try_fold(0usize, |total, declaration| {
            total
                .checked_add(declaration.name.len())
                .and_then(|n| {
                    n.checked_add(
                        2 * std::mem::size_of::<usize>()
                            + 2 * std::mem::size_of::<u16>()
                            + 11 * std::mem::size_of::<(String, u32)>()
                            + 12 * std::mem::size_of::<usize>(),
                    )
                })
                .ok_or_else(|| {
                    XlogError::Compilation("editable predicate allocation extent overflow".into())
                })
        })?;
    let _predicate_owner = reserve_positive_host(&mut reserve, predicate_bytes as u64)?;
    let mut predicate_indices = BTreeMap::new();
    for (index, declaration) in theory.predicates.iter().enumerate() {
        if !(1..=2).contains(&declaration.types.len())
            || declaration
                .types
                .iter()
                .any(|typ| *typ != xlog_logic::ast::TypeRef::Scalar(ScalarType::U32))
            || predicate_indices
                .insert(declaration.name.clone(), index as u32)
                .is_some()
        {
            return Err(XlogError::Compilation(
                "editable semantic predicates must be distinct unary or binary u32 declarations"
                    .into(),
            ));
        }
    }
    if predicate_indices.is_empty() {
        return Err(XlogError::Compilation(
            "editable semantic source has no declared predicates".into(),
        ));
    }

    let fact_count = theory
        .rules
        .iter()
        .chain(&facts.rules)
        .filter(|rule| rule.is_fact())
        .count();
    let rule_count = theory
        .rules
        .len()
        .checked_add(facts.rules.len())
        .and_then(|n| n.checked_sub(fact_count))
        .ok_or_else(|| {
            XlogError::Compilation("editable program allocation extent overflow".into())
        })?;
    let result_bytes = [
        (theory.predicates.len(), std::mem::size_of::<u32>()),
        (fact_count, std::mem::size_of::<SemanticProgramFact>()),
        (
            1,
            std::mem::size_of::<u32>()
                + std::mem::size_of::<xlog_cuda::SemanticProgramNode>()
                + 2 * std::mem::size_of::<xlog_cuda::SemanticProgramLeaf>()
                + std::mem::size_of::<Vec<u32>>(),
        ),
        (rule_count, std::mem::size_of::<u32>()),
        (
            query_records.len(),
            std::mem::size_of::<SemanticProgramFact>() + std::mem::size_of::<u32>(),
        ),
        (
            rule_count,
            std::mem::size_of::<xlog_cuda::SemanticProgramRule>(),
        ),
        (
            statements.len(),
            std::mem::size_of::<(u32, SemanticProgramFact)>(),
        ),
        (
            query_records.len(),
            std::mem::size_of::<SemanticProgramFact>() + std::mem::size_of::<u32>(),
        ),
    ]
    .into_iter()
    .try_fold(
        std::mem::size_of::<SemanticProgramAdmission>() + 2 * std::mem::size_of::<usize>(),
        |total, (count, width)| {
            count
                .checked_mul(width)
                .and_then(|n| total.checked_add(n))
                .ok_or_else(|| {
                    XlogError::Compilation("editable program allocation extent overflow".into())
                })
        },
    )?;
    let result_owner = reserve_positive_host(&mut reserve, result_bytes as u64)?;
    let predicate_arities = theory
        .predicates
        .iter()
        .map(|declaration| declaration.types.len() as u32)
        .collect::<Vec<_>>();
    let mut initial_facts = Vec::with_capacity(fact_count);
    let mut initial_rules = Vec::with_capacity(rule_count);
    for rule in theory.rules.iter().chain(&facts.rules) {
        if rule.is_fact() {
            initial_facts.push(lower_positive_fact(
                &rule.head,
                &predicate_indices,
                &predicate_arities,
            )?);
        } else {
            initial_rules.push(lower_positive_rule(
                rule,
                &predicate_indices,
                &predicate_arities,
            )?);
        }
    }
    let statement_source_bytes = positive_source_extent(initial_theory, input_facts, statements)?;
    let _statement_source_owner = reserve_positive_host(&mut reserve, statement_source_bytes)?;
    let statement_source = positive_task_source(initial_theory, input_facts, statements);
    let mut statements_owner = parse_positive_source(&statement_source, &mut reserve)?;
    let parsed_statements = &mut statements_owner.program;
    let parsed_queries = std::mem::take(&mut parsed_statements.queries);
    if parsed_queries.len() != statements.len()
        || !positive_task_source_only(&parsed_statements)
        || parsed_statements.predicates.len() != theory.predicates.len()
        || parsed_statements.rules.len() != theory.rules.len() + facts.rules.len()
    {
        return Err(XlogError::Compilation(
            "each admitted Statement must contain exactly one ground query".into(),
        ));
    }
    let mut observation_facts = Vec::with_capacity(parsed_queries.len());
    for (record, query) in parsed_queries.iter().enumerate() {
        observation_facts.push((
            record as u32,
            lower_positive_fact(&query.atom, &predicate_indices, &predicate_arities)?,
        ));
    }
    // Validate the same native subset before entering the general compiler so
    // its finite typed storage envelope is derived from authentic scalar ASTs.
    // The production compiler remains the syntax/type authority and its full
    // normalization, lowering, optimization and finalization still run once.
    let compiler_input = parse_positive_source(&executable_source, &mut reserve)?;
    let _compiler_owner = match reserve.as_deref_mut() {
        Some(reserve) => Some(reserve(
            xlog_logic::compile::positive_task_compiler_allocation_bound(&compiler_input.program)?,
        )?),
        None => None,
    };
    let (compiled, certificate_owner) =
        LogicProgram::compile_program_owned(compiler_input.program, &mut reserve)?;
    drop(compiled);
    drop(certificate_owner);
    let queries: Vec<SemanticProgramFact> = query_records
        .iter()
        .map(|record| observation_facts[*record as usize].1)
        .collect();
    let image = xlog_cuda::SemanticProgramImageAdmission::flat(
        &queries,
        query_records,
        initial_rules.len(),
    )
    .map_err(|message| XlogError::Compilation(message.into()))?;
    Ok((
        SemanticProgramAdmission {
            image,
            predicate_count: theory.predicates.len() as u32,
            predicate_arities,
            initial_facts,
            initial_rules,
            observation_facts,
            queries,
            query_records: query_records.to_vec(),
        },
        result_owner,
    ))
}

/// The original admitted initial theory and facts with their ordered ground
/// queries. Both cold execution and resident lowering use this exact source.
pub fn positive_task_source(
    initial_theory: &str,
    input_facts: &str,
    statements: &[&str],
) -> String {
    let extent = positive_source_extent(initial_theory, input_facts, statements)
        .expect("original source extent fits host address space");
    let mut source = String::with_capacity(extent as usize);
    source.push_str(initial_theory);
    source.push('\n');
    source.push_str(input_facts);
    source.push('\n');
    for statement in statements {
        source.push_str("?- ");
        source.push_str(statement);
        source.push_str(".\n");
    }
    source
}

fn positive_task_source_only(program: &Program) -> bool {
    program.imports.is_empty()
        && program.functions.is_empty()
        && program.domains.is_empty()
        && program.constraints.is_empty()
        && program.authored_constraint_source_bound.is_none()
        && program.queries.is_empty()
        && program.prob_facts.is_empty()
        && program.annotated_disjunctions.is_empty()
        && program.evidence.is_empty()
        && program.prob_queries.is_empty()
        && program.neural_predicates.is_empty()
        && program.learnable_rules.is_empty()
        && program.directives == Default::default()
}

/// Validate one authored rule record through the same positive source parser.
/// Library framing must preserve the one-to-one relation between record order
/// and rule order before the complete task compiler lowers predicate bindings.
pub fn validate_positive_rule_library_record_with_allocation_owner(
    source: &str,
    reserve: &mut dyn FnMut(u64) -> Result<Arc<dyn Send + Sync>>,
) -> Result<()> {
    let mut reserve = Some(reserve);
    let owner = parse_positive_source(source, &mut reserve)?;
    let program = &owner.program;
    if !positive_task_source_only(program)
        || !program.predicates.is_empty()
        || program.rules.len() != 1
        || program.rules[0].is_fact()
    {
        return Err(XlogError::Compilation(
            "rule library record must contain exactly one positive rule".into(),
        ));
    }
    Ok(())
}

fn positive_atom_predicate(
    atom: &Atom,
    predicates: &BTreeMap<String, u32>,
    predicate_arities: &[u32],
) -> Result<u32> {
    let predicate = *predicates.get(&atom.predicate).ok_or_else(|| {
        XlogError::Compilation(format!("undeclared editable predicate {}", atom.predicate))
    })?;
    if atom.terms.len() != predicate_arities[predicate as usize] as usize {
        return Err(XlogError::Compilation(
            "editable atom arity must match its declaration".into(),
        ));
    }
    Ok(predicate)
}

fn positive_ground_value(term: &Term) -> Result<u32> {
    match term {
        Term::Integer(value) => u32::try_from(*value).map_err(|_| {
            XlogError::Compilation("editable constant requires a u32 ground value".into())
        }),
        _ => Err(XlogError::Compilation(
            "editable constant requires a u32 ground value".into(),
        )),
    }
}

fn lower_positive_fact(
    atom: &Atom,
    predicates: &BTreeMap<String, u32>,
    predicate_arities: &[u32],
) -> Result<xlog_cuda::SemanticProgramFact> {
    use xlog_cuda::SemanticProgramFact;
    let predicate = positive_atom_predicate(atom, predicates, predicate_arities)?;
    Ok(SemanticProgramFact {
        predicate,
        arity: atom.terms.len() as u32,
        first: positive_ground_value(&atom.terms[0])?,
        second: atom
            .terms
            .get(1)
            .map(positive_ground_value)
            .transpose()?
            .unwrap_or(0),
    })
}

fn lower_positive_rule(
    rule: &Rule,
    predicates: &BTreeMap<String, u32>,
    predicate_arities: &[u32],
) -> Result<xlog_cuda::SemanticProgramRule> {
    use xlog_cuda::{SemanticProgramAtom, SemanticProgramRule, SemanticProgramTerm};
    if !(1..=3).contains(&rule.body.len()) {
        return Err(XlogError::Compilation(
            "editable rule requires one to three positive scalar body atoms".into(),
        ));
    }
    let inactive_term = SemanticProgramTerm { kind: 0, value: 0 };
    let inactive_atom = SemanticProgramAtom {
        predicate: 0,
        arity: 0,
        terms: [inactive_term; 2],
    };
    // At most six authored body coordinates exist. Borrowed names and inline
    // atom storage require no heap allocation or detached lowering workspace.
    let mut names: [Option<&str>; 6] = [None; 6];
    let mut next = 0usize;
    let mut body = [inactive_atom; 3];
    for (body_position, literal) in rule.body.iter().enumerate() {
        let BodyLiteral::Positive(atom) = literal else {
            return Err(XlogError::Compilation(
                "editable rule body must contain positive atoms only".into(),
            ));
        };
        let predicate = positive_atom_predicate(atom, predicates, predicate_arities)?;
        let mut terms = [inactive_term; 2];
        for (position, term) in atom.terms.iter().enumerate() {
            terms[position] = match term {
                Term::Variable(name) => {
                    let variable = match names[..next]
                        .iter()
                        .position(|entry| *entry == Some(name.as_str()))
                    {
                        Some(variable) => variable,
                        None => {
                            let variable = next;
                            names[next] = Some(name.as_str());
                            next += 1;
                            variable
                        }
                    };
                    SemanticProgramTerm {
                        kind: 0,
                        value: variable as u32,
                    }
                }
                Term::Anonymous => {
                    let variable = next;
                    next += 1;
                    SemanticProgramTerm {
                        kind: 0,
                        value: variable as u32,
                    }
                }
                _ => SemanticProgramTerm {
                    kind: 1,
                    value: positive_ground_value(term)?,
                },
            };
        }
        body[body_position] = SemanticProgramAtom {
            predicate,
            arity: atom.terms.len() as u32,
            terms,
        };
    }
    let predicate = positive_atom_predicate(&rule.head, predicates, predicate_arities)?;
    let mut head_terms = [inactive_term; 2];
    for (position, term) in rule.head.terms.iter().enumerate() {
        head_terms[position] = match term {
            Term::Variable(name) => {
                let variable = names[..next]
                    .iter()
                    .position(|entry| *entry == Some(name.as_str()))
                    .ok_or_else(|| {
                        XlogError::Compilation("editable rule head variable is unbound".into())
                    })?;
                SemanticProgramTerm {
                    kind: 0,
                    value: variable as u32,
                }
            }
            _ => SemanticProgramTerm {
                kind: 1,
                value: positive_ground_value(term)?,
            },
        };
    }
    Ok(SemanticProgramRule {
        head: SemanticProgramAtom {
            predicate,
            arity: rule.head.terms.len() as u32,
            terms: head_terms,
        },
        body,
        body_count: rule.body.len() as u32,
    })
}

#[cfg(test)]
mod semantic_program_lowering_tests {
    use super::compile_positive_task;
    use xlog_cuda::{
        SemanticProgramAtom, SemanticProgramFact, SemanticProgramRule, SemanticProgramTerm,
    };

    #[test]
    fn admitted_source_lowers_base_rules_facts_and_ordered_queries() {
        let theory = "pred p(u32, u32).\npred q(u32, u32).\npred t(u32, u32).\n\
                      t(X, Y) :- q(X, Y).\n";
        let facts = "p(1, 2).\nq(6, 7).\np(4, 5).\n";
        let queries = ["t(1, 3)", "t(6, 7)", "t(4, 3)"];
        let admission = compile_positive_task(theory, facts, &queries, &[2, 0, 1]).unwrap();
        assert_eq!(admission.predicate_count, 3);
        assert_eq!(admission.initial_facts.len(), 3);
        assert_eq!(admission.initial_rules.len(), 1);
        assert_eq!(
            admission.queries,
            [(4, 3), (1, 3), (6, 7)].map(|(first, second)| SemanticProgramFact {
                predicate: 2,
                arity: 2,
                first,
                second,
            })
        );
        let atom = |predicate| SemanticProgramAtom {
            predicate,
            arity: 2,
            terms: [0, 1].map(|value| SemanticProgramTerm { kind: 0, value }),
        };
        assert_eq!(
            admission.initial_rules[0],
            SemanticProgramRule {
                head: atom(2),
                body: [
                    atom(1),
                    SemanticProgramAtom::default(),
                    SemanticProgramAtom::default()
                ],
                body_count: 1,
            }
        );
    }

    #[test]
    fn separate_rule_and_fact_sources_preserve_missing_composition() {
        let theory = "pred p(u32, u32).\npred q(u32, u32).\npred r(u32, u32).\n\
                      pred u(u32, u32).\npred t(u32, u32).\n\
                      u(X, Y) :- p(X, Y).\nu(X, Y) :- r(X, Y).\nt(X, Y) :- r(X, Y).\n";
        let facts = "p(1, 2).\np(4, 5).\nq(2, 3).\nq(1, 4).\nr(6, 7).\n";
        let queries = ["t(1, 3)", "t(1, 4)", "t(4, 3)"];
        let admission = compile_positive_task(theory, facts, &queries, &[0, 1, 2]).unwrap();
        assert_eq!(admission.predicate_count, 5);
        assert_eq!(admission.initial_facts.len(), 5);
        assert_eq!(admission.initial_rules.len(), 3);
        assert_eq!(admission.queries[0].predicate, 4);
        assert_eq!(admission.queries[0].first, 1);
        assert_eq!(admission.queries[0].second, 3);
        assert!(admission
            .initial_rules
            .iter()
            .all(|rule| rule.body_count == 1));
        assert_eq!(
            admission
                .initial_rules
                .iter()
                .map(|rule| (rule.head.predicate, rule.body[0].predicate))
                .collect::<Vec<_>>(),
            [(3, 0), (3, 2), (4, 2)]
        );
    }

    #[test]
    fn unsupported_or_unsafe_source_cannot_become_partial_program() {
        let declaration = "pred p(u32, u32).\npred t(u32, u32).\n";
        let queries = ["t(1, 2)", "t(2, 3)", "t(3, 4)"];
        let records = &[0, 1, 2];
        assert!(compile_positive_task(
            &(declaration.to_owned() + "t(X, Z) :- p(X, Y).\n"),
            "p(1, 2).\n",
            &queries,
            records,
        )
        .is_err());
        assert!(compile_positive_task(
            &(declaration.to_owned() + "t(X, Y) :- not p(X, Y).\n"),
            "p(1, 2).\n",
            &queries,
            records,
        )
        .is_err());
        assert!(compile_positive_task(
            declaration,
            "p(1, 2).\nt(X, Y) :- p(X, Y).\n",
            &queries,
            records,
        )
        .is_err());
        assert!(compile_positive_task(
            declaration,
            "p(1, 2).\n",
            &["t(1, 2)", "t(X, 2)", "t(3, 4)"],
            records,
        )
        .is_err());
    }
}

impl xlog_cuda::SemanticTaskProgram for SemanticLogicTaskProgram {
    fn editable_program(&self) -> Option<&xlog_cuda::SemanticProgramAdmission> {
        self.editable.as_deref()
    }

    fn observe(
        &self,
        provider: Arc<CudaKernelProvider>,
    ) -> std::result::Result<xlog_cuda::SemanticTaskObservation, xlog_cuda::SemanticTransitionError>
    {
        let execution_error = |error: XlogError| xlog_cuda::SemanticTransitionError::InvalidInput {
            detail: format!("native semantic task program: {error}"),
        };
        let result = self
            .program
            .evaluate(Arc::clone(&provider), HashMap::new())
            .map_err(execution_error)?;
        // Query counts may already be cached on the host. Complete every
        // executor stream explicitly before treating any result as observed;
        // the semantic owner's cold binding poisons the session on failure.
        let context = provider.device().inner().stream().context();
        context.bind_to_thread().map_err(|error| {
            execution_error(XlogError::Kernel(format!(
                "task observer context binding failed: {error}"
            )))
        })?;
        context.synchronize().map_err(|error| {
            execution_error(XlogError::Kernel(format!(
                "task observer completion failed: {error}"
            )))
        })?;
        let mut input_bytes = b"xlog.semantic-task.query-selection.v1\0".to_vec();
        let mut result_bytes = b"xlog.semantic-task.four-valued-results.v1\0".to_vec();
        let mut actual_truths = Vec::with_capacity(self.query_ordinals.len());
        for &ordinal in &self.query_ordinals {
            let query = result.queries.get(ordinal).ok_or_else(|| {
                execution_error(XlogError::Execution(format!(
                    "semantic task query ordinal {ordinal} was not returned"
                )))
            })?;
            if query.buffer.schema().arity() != 0 {
                return Err(execution_error(XlogError::Execution(format!(
                    "semantic task query ordinal {ordinal} returned a nonzero-arity relation",
                ))));
            }
            // This is the canonical completed-result boundary. Device validity
            // and logical row count are checked before the cold result is used;
            // no observation or host transfer occurs in the transition hot loop.
            let rows = provider
                .validated_logical_row_count(&query.buffer)
                .map_err(execution_error)?;
            if rows > 1 {
                return Err(execution_error(XlogError::Execution(format!(
                    "semantic task query ordinal {ordinal} returned multiple zero-arity rows",
                ))));
            }
            input_bytes.extend_from_slice(&(ordinal as u64).to_le_bytes());
            let truth = if rows == 1 {
                xlog_cuda::SemanticTruth::True
            } else {
                xlog_cuda::SemanticTruth::Neither
            };
            result_bytes.extend_from_slice(&(truth as u64).to_le_bytes());
            actual_truths.push(truth);
        }
        Ok(xlog_cuda::SemanticTaskObservation {
            program_source: self.source.as_bytes().to_vec(),
            input_bytes,
            result_bytes,
            actual_truths,
        })
    }
}

/// Read-only metadata for one argument of a compiled relation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogicArgumentSchema {
    name: String,
    source_named: bool,
    sort: Option<String>,
    scalar_type: ScalarType,
}

impl LogicArgumentSchema {
    /// Return the compiled column name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return whether the column name was written in the source declaration.
    pub fn source_named(&self) -> bool {
        self.source_named
    }

    /// Return the source domain alias, when the argument used one.
    pub fn sort(&self) -> Option<&str> {
        self.sort.as_deref()
    }

    /// Return the resolved scalar type from the compiled relation schema.
    pub fn scalar_type(&self) -> ScalarType {
        self.scalar_type
    }
}

/// Kill switch disabling the in-process [`LogicProgram::compile`] and
/// [`LogicProgram::compile_file`] LRU cache.
pub const ENV_DISABLE_COMPILE_CACHE: &str = "XLOG_DISABLE_COMPILE_CACHE";

/// Maximum number of compiled [`LogicProgram`] templates retained in the
/// in-process LRU compilation cache (default 16; `0` disables caching).
pub const ENV_COMPILE_CACHE_CAPACITY: &str = "XLOG_COMPILE_CACHE_CAPACITY";

/// Default capacity of the in-process compilation cache.
pub const DEFAULT_COMPILE_CACHE_CAPACITY: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
struct CompileCacheKey {
    source: String,
    buried_skew_threshold: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileCompileCacheKey {
    entry_file: PathBuf,
    search_paths: Vec<PathBuf>,
    buried_skew_threshold: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SourceBytesDigest {
    len: usize,
    fnv1a: u64,
    siphash: u64,
}

impl SourceBytesDigest {
    fn of(bytes: &[u8]) -> Self {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut fnv1a: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            fnv1a ^= b as u64;
            fnv1a = fnv1a.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let mut hasher = DefaultHasher::new();
        bytes.hash(&mut hasher);
        Self {
            len: bytes.len(),
            fnv1a,
            siphash: hasher.finish(),
        }
    }
}

struct FileCompileCacheEntry {
    key: FileCompileCacheKey,
    source_digests: Vec<(PathBuf, SourceBytesDigest)>,
    template: LogicProgram,
}

struct CompileCache {
    entries: std::collections::VecDeque<(CompileCacheKey, LogicProgram)>,
    file_entries: std::collections::VecDeque<FileCompileCacheEntry>,
}

impl CompileCache {
    fn new() -> Self {
        Self {
            entries: std::collections::VecDeque::new(),
            file_entries: std::collections::VecDeque::new(),
        }
    }

    fn clone_with_fresh_identity(template: &LogicProgram) -> LogicProgram {
        let mut cloned = template.clone();
        // Always mint a fresh execution identity so distinct compilation callers
        // never share mutable resident-graph state or materialized-store identity.
        cloned.reusable_state_identity = Arc::new(LogicProgramIdentity::new());
        cloned
    }

    fn get(&mut self, key: &CompileCacheKey) -> Option<LogicProgram> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        let (k, template) = self.entries.remove(pos)?;
        let cloned = Self::clone_with_fresh_identity(&template);
        self.entries.push_back((k, template));
        Some(cloned)
    }

    fn insert(&mut self, key: CompileCacheKey, mut compiled: LogicProgram, capacity: usize) {
        if capacity == 0 {
            return;
        }
        // Keep the cached template's identity clean (no runtime GPU handles attached).
        compiled.reusable_state_identity = Arc::new(LogicProgramIdentity::new());
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == &key) {
            self.entries.remove(pos);
        }
        while self.entries.len() >= capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((key, compiled));
    }

    fn get_file(&mut self, key: &FileCompileCacheKey) -> Option<LogicProgram> {
        let pos = self.file_entries.iter().position(|e| &e.key == key)?;
        let entry = self.file_entries.remove(pos)?;
        // Verify exact byte-for-byte content digests of the entry file and every
        // transitively imported module so edits (even within the same filesystem
        // timestamp tick) invalidate immediately.
        let valid = !entry.source_digests.is_empty()
            && entry.source_digests.iter().all(|(path, expected)| {
                std::fs::read(path)
                    .map(|bytes| SourceBytesDigest::of(&bytes) == *expected)
                    .unwrap_or(false)
            });
        if !valid {
            return None;
        }
        let cloned = Self::clone_with_fresh_identity(&entry.template);
        self.file_entries.push_back(entry);
        Some(cloned)
    }

    fn insert_file(
        &mut self,
        key: FileCompileCacheKey,
        source_digests: Vec<(PathBuf, SourceBytesDigest)>,
        mut compiled: LogicProgram,
        capacity: usize,
    ) {
        if capacity == 0 || source_digests.is_empty() {
            return;
        }
        compiled.reusable_state_identity = Arc::new(LogicProgramIdentity::new());
        if let Some(pos) = self.file_entries.iter().position(|e| e.key == key) {
            self.file_entries.remove(pos);
        }
        while self.file_entries.len() >= capacity {
            self.file_entries.pop_front();
        }
        self.file_entries.push_back(FileCompileCacheEntry {
            key,
            source_digests,
            template: compiled,
        });
    }
}

fn normalize_cache_path(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn compile_cache() -> &'static Mutex<CompileCache> {
    static CACHE: OnceLock<Mutex<CompileCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(CompileCache::new()))
}

fn compile_cache_capacity() -> usize {
    if resolve_bool(None, ENV_DISABLE_COMPILE_CACHE, false).unwrap_or(false) {
        return 0;
    }
    std::env::var(ENV_COMPILE_CACHE_CAPACITY)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_COMPILE_CACHE_CAPACITY)
}

impl LogicProgram {
    /// Compile a Datalog source string into a GPU-executable program.
    pub fn compile(source: &str) -> Result<Self> {
        let capacity = compile_cache_capacity();
        let cache_key = if capacity > 0 {
            let key = CompileCacheKey {
                source: source.to_owned(),
                buried_skew_threshold: std::env::var("XLOG_BURIED_SKEW_THRESHOLD").ok(),
            };
            let cached_hit = compile_cache()
                .lock()
                .ok()
                .and_then(|mut cache| cache.get(&key));
            if let Some(hit) = cached_hit {
                return Ok(hit.finalize_compilation());
            }
            Some(key)
        } else {
            None
        };
        let program = xlog_logic::parse_program(source)?;
        let compiled = Self::compile_program(program)?;
        if let Some(key) = cache_key {
            if let Ok(mut cache) = compile_cache().lock() {
                cache.insert(key, compiled.clone(), capacity);
            }
        }
        Ok(compiled)
    }

    /// Compile an entry file and its complete transitive module closure.
    pub fn compile_file(entry_file: &Path, search_paths: Vec<PathBuf>) -> Result<Self> {
        let capacity = compile_cache_capacity();
        let cache_key = if capacity > 0 {
            let key = FileCompileCacheKey {
                entry_file: normalize_cache_path(entry_file),
                search_paths: search_paths
                    .iter()
                    .map(|p| normalize_cache_path(p))
                    .collect(),
                buried_skew_threshold: std::env::var("XLOG_BURIED_SKEW_THRESHOLD").ok(),
            };
            let cached_hit = compile_cache()
                .lock()
                .ok()
                .and_then(|mut cache| cache.get_file(&key));
            if let Some(hit) = cached_hit {
                return Ok(hit.finalize_compilation());
            }
            Some(key)
        } else {
            None
        };
        let resolver = xlog_logic::compile::load_modules(entry_file, search_paths)
            .map_err(|error| XlogError::Compilation(error.to_string()))?;
        let source_digests = if cache_key.is_some() {
            resolver
                .loaded_source_files()
                .into_iter()
                .map(|(path, text)| (path, SourceBytesDigest::of(text.as_bytes())))
                .collect()
        } else {
            Vec::new()
        };
        let entry_program = resolver
            .entry()
            .ok_or_else(|| XlogError::Compilation("module resolver has no entry program".into()))?
            .program
            .clone();
        let merged = resolver
            .merge_imports(entry_program)
            .map_err(|error| XlogError::Compilation(error.to_string()))?;
        let compiled = Self::compile_program(merged)?;
        if let Some(key) = cache_key {
            if let Ok(mut cache) = compile_cache().lock() {
                cache.insert_file(key, source_digests, compiled.clone(), capacity);
            }
        }
        Ok(compiled)
    }

    /// Compile an already parsed program into a GPU-executable program.
    ///
    /// This method does not resolve imports; import-aware callers merge them
    /// first. The program enters the canonical execution normalizer once here.
    pub fn compile_program(program: Program) -> Result<Self> {
        Self::compile_program_owned(program, &mut None).map(|(program, _)| program)
    }

    fn compile_source_with_allocation_owner(
        source: &str,
        reserve: &mut dyn FnMut(u64) -> Result<Arc<dyn Send + Sync>>,
    ) -> Result<(Self, Arc<dyn Send + Sync>)> {
        let mut scope = CompilationAllocationScope::new(reserve);
        scope.prepare_owner()?;
        let compiled = (|| {
            scope.acquire(xlog_logic::parser::parse_program_allocation_bound(source)?)?;
            let program = xlog_logic::parser::parse_program_with_symbol_allocation_owner(
                source,
                &mut |bytes| {
                    scope.reserve_allocation(u64::try_from(bytes).map_err(|_| {
                        compilation_allocation_overflow("source symbol allocation extent overflow")
                    })?)
                },
            )?;
            Self::compile_program_core(program, &mut Some(&mut scope))
        })();
        let compiled = match compiled {
            Ok(compiled) => compiled,
            Err(error) => return Err(scope.into_failure(error)),
        };
        Ok((compiled, scope.into_owner()?))
    }

    fn compile_program_owned(
        program: Program,
        reserve: &mut Option<&mut dyn FnMut(u64) -> Result<Arc<dyn Send + Sync>>>,
    ) -> Result<(Self, Option<Arc<dyn Send + Sync>>)> {
        match reserve.as_deref_mut() {
            Some(reserve) => {
                let mut scope = CompilationAllocationScope::new(reserve);
                scope.prepare_owner()?;
                let program = match Self::compile_program_core(program, &mut Some(&mut scope)) {
                    Ok(program) => program,
                    Err(error) => return Err(scope.into_failure(error)),
                };
                Ok((program, Some(scope.into_owner()?)))
            }
            None => Ok((Self::compile_program_core(program, &mut None)?, None)),
        }
    }

    fn compile_program_core(
        mut program: Program,
        scope: &mut Option<&mut CompilationAllocationScope<'_>>,
    ) -> Result<Self> {
        if program.authored_constraint_source_bound.is_some() {
            validate_authored_constraint_identity_with_scope(&program, scope)?;
        } else {
            prepare_authored_constraint_identity_with_scope(&mut program, scope)?;
        }
        acquire_compilation(scope, program.owned_allocation_bytes()?)?;
        let source_program = program.clone();
        let normalized = normalize_program_for_execution_core(program, scope)?;
        Self::compile_normalized_program(normalized, source_program, scope)
    }

    fn compile_normalized_program(
        normalized: Program,
        source_program: Program,
        scope: &mut Option<&mut CompilationAllocationScope<'_>>,
    ) -> Result<Self> {
        for query_index in 0..normalized.queries.len() {
            let generated_head = compile_temporary(scope, |scope| {
                acquire_compilation_text(scope, format_args!("__xlog_query_{query_index}"))?;
                Ok(format!("__xlog_query_{query_index}"))
            })?;
            let authored_collision = source_program
                .predicates
                .iter()
                .any(|declaration| declaration.name == generated_head.value)
                || source_program
                    .rules
                    .iter()
                    .any(|rule| rule.head.predicate == generated_head.value);
            if authored_collision {
                return Err(compilation_diagnostic(
                    scope,
                    format_args!(
                        "authored relation {} collides with generated query head",
                        generated_head.value
                    ),
                )?);
            }
        }
        // Function, meta-term, list, and shared-variable normalization preserve
        // constraint count and source order. Keep the authored snapshot only
        // while that one-to-one invariant remains observable.
        let authored_constraints =
            if source_program.constraints.len() == normalized.constraints.len() {
                acquire_compilation_vector::<Constraint>(scope, source_program.constraints.len())?;
                for constraint in &source_program.constraints {
                    acquire_compilation_vector::<BodyLiteral>(scope, constraint.body.len())?;
                    for literal in &constraint.body {
                        acquire_compilation(scope, literal.owned_allocation_bytes()?)?;
                    }
                }
                Some(source_program.constraints.clone())
            } else {
                None
            };
        acquire_compilation(
            scope,
            (std::mem::size_of::<LogicProgramIdentity>() + 2 * std::mem::size_of::<usize>()) as u64,
        )?;
        let reusable_state_identity = Arc::new(LogicProgramIdentity::new());
        let compiled = if program_has_epistemic_literals(&normalized) {
            Self::compile_epistemic_program(
                normalized,
                source_program,
                authored_constraints,
                reusable_state_identity,
                scope,
            )?
        } else {
            let mut compiler = Compiler::new();
            let plan = match qualify_same_name_multi_arity_program_core(&normalized, scope)? {
                Some(qualified) => compile_prepared_with_scope(&mut compiler, &qualified, scope)?,
                None => compile_prepared_with_scope(&mut compiler, &normalized, scope)?,
            };
            let mut schemas = clone_compilation_schemas(compiler.schemas(), scope)?;
            augment_same_name_multi_arity_schemas_core(&normalized, &mut schemas, scope)?;
            acquire_compilation(scope, std::mem::size_of::<ExecutionPlan>() as u64)?;
            Self {
                reusable_state_identity,
                source_program,
                program: normalized,
                provenance_source_program: None,
                authored_constraints,
                plan: LogicExecutionPlan::Ordinary(Box::new(plan)),
                schemas,
                rel_ids: clone_compilation_rel_ids(compiler.rel_ids(), scope)?,
                fact_arity_qualifications: OnceLock::new(),
                fact_relation_names: OnceLock::new(),
                epistemic_provenance: None,
            }
        };
        match scope.as_deref_mut() {
            Some(scope) => compiled.finalize_compilation_with_allocation_owner(scope),
            None => Ok(compiled.finalize_compilation()),
        }
    }

    fn finalize_compilation_with_allocation_owner(
        self,
        scope: &mut CompilationAllocationScope<'_>,
    ) -> Result<Self> {
        if !self.program.queries.is_empty() {
            if let LogicExecutionPlan::Ordinary(plan) = &self.plan {
                self.reusable_state_identity
                    .get_or_init_resident_certification_with_allocation_owner(
                        |scope| self.inspect_resident_plan_with_allocation_owner(plan, scope),
                        scope,
                    )?;
            }
        }
        Ok(self)
    }

    fn finalize_compilation(self) -> Self {
        if !self.program.queries.is_empty() {
            if let LogicExecutionPlan::Ordinary(plan) = &self.plan {
                let _ = self.resident_certified_plan_for_plan(plan);
            }
        }
        self
    }

    fn validate_reusable_state_identity(
        &self,
        state_identity: &Arc<LogicProgramIdentity>,
        state_name: &str,
    ) -> Result<()> {
        if Arc::ptr_eq(&self.reusable_state_identity, state_identity) {
            return Ok(());
        }
        Err(XlogError::Execution(format!(
            "{state_name} belongs to a different compiled logic program"
        )))
    }

    fn validate_reusable_state_slots(
        &self,
        cached_store: Option<&LogicMaterializedStore>,
        session_runtime: Option<&LogicSessionRuntime>,
    ) -> Result<()> {
        if let Some(cached_store) = cached_store {
            self.validate_reusable_state_identity(
                &cached_store.reusable_state_identity,
                "materialized cache",
            )?;
        }
        if let Some(session_runtime) = session_runtime {
            self.validate_reusable_state_identity(
                &session_runtime.reusable_state_identity,
                "session runtime",
            )?;
        }
        Ok(())
    }

    fn bind_materialized_store(&self, store: RelationStore) -> LogicMaterializedStore {
        LogicMaterializedStore {
            reusable_state_identity: self.reusable_state_identity.clone(),
            store,
            upper_store: None,
        }
    }

    fn bind_wfs_materialized_store(
        &self,
        lower_store: RelationStore,
        upper_store: RelationStore,
    ) -> LogicMaterializedStore {
        LogicMaterializedStore {
            reusable_state_identity: self.reusable_state_identity.clone(),
            store: lower_store,
            upper_store: Some(upper_store),
        }
    }

    pub(crate) fn validate_materialized_store_identity(
        &self,
        materialized: &LogicMaterializedStore,
    ) -> Result<()> {
        self.validate_reusable_state_identity(
            &materialized.reusable_state_identity,
            "materialized store",
        )
    }

    pub(crate) fn provenance_ast(&self) -> &Program {
        self.provenance_source_program
            .as_ref()
            .unwrap_or(&self.program)
    }

    pub(crate) fn user_schemas(&self) -> HashMap<String, Schema> {
        self.schemas
            .iter()
            .filter(|(name, _)| is_user_visible_relation(name))
            .map(|(name, schema)| (name.clone(), schema.clone()))
            .collect()
    }

    /// Return `true` when this compiled program executes via the GPU 3-valued WFS plan.
    pub fn is_wfs_plan(&self) -> bool {
        matches!(self.plan, LogicExecutionPlan::EpistemicWfsGpu(_))
    }

    /// Return the set of intensional predicates evaluated under 3-valued `(L, U)` WFS bounds.
    pub fn wfs_predicates(&self) -> HashSet<String> {
        match &self.plan {
            LogicExecutionPlan::EpistemicWfsGpu(wfs) => {
                wfs.intensional_predicates.iter().cloned().collect()
            }
            _ => HashSet::new(),
        }
    }

    fn compile_epistemic_program(
        normalized: Program,
        source_program: Program,
        authored_constraints: Option<Vec<Constraint>>,
        reusable_state_identity: Arc<LogicProgramIdentity>,
        scope: &mut Option<&mut CompilationAllocationScope<'_>>,
    ) -> Result<Self> {
        // Capture epistemic provenance up front: the source-EIR modal literals are
        // retained even when a Case-A recursive reduction lowers the program to an
        // Ordinary executable plan, so the epistemic plan dump can still emit a stable id
        // for a recursive epistemic fixpoint.
        let provenance_literals = collect_eir_epistemic_literals_core(&normalized, scope)?;
        let prepared = compile_temporary(scope, |scope| {
            Ok(match scope.as_deref_mut() {
                Some(scope) => {
                    xlog_logic::epistemic::prepare_epistemic_program_with_allocation_owner(
                        &normalized,
                        scope,
                    )?
                }
                None => prepare_epistemic_program(&normalized)?,
            })
        })?;
        let active_program = prepared.value.active_program();

        // Positive Gelfond-1991 `possible` cycles require tuple-level dynamic
        // compatibility. Predicate SCC membership alone cannot prove that the same
        // concrete tuple survives every edge's ordinary body filters. Route the
        // complete active program through a descending GPU fixpoint before any
        // stratified or ordinary least-fixpoint reduction can erase those gates.
        let compatibility_checkpoint = scope
            .as_deref()
            .map(CompilationAllocationScope::receipt_checkpoint);
        let compatibility = compile_temporary(scope, |scope| {
            Ok(match scope.as_deref_mut() {
            Some(scope) => xlog_logic::epistemic::try_prepare_g91_compatibility_reduction_with_allocation_owner(&prepared.value, scope)?,
            None => try_prepare_g91_compatibility_reduction(&prepared.value)?,
        })
        })?;
        if let Some(reduction) = compatibility.value.as_ref() {
            let plan = compile_g91_compatibility_gpu_plan_core(reduction, scope)?;
            let schemas = g91_plan_combined_schemas_core(&plan, scope)?;
            let rel_ids = g91_plan_combined_rel_ids_core(&plan, scope)?;
            acquire_compilation(
                scope,
                reduction.refinement_program().owned_allocation_bytes()?,
            )?;
            acquire_compilation(
                scope,
                std::mem::size_of::<EpistemicG91CompatibilityGpuPlan>() as u64,
            )?;
            return Ok(Self {
                reusable_state_identity,
                source_program,
                program: reduction.refinement_program().clone(),
                provenance_source_program: Some(normalized),
                authored_constraints,
                plan: LogicExecutionPlan::EpistemicG91Compatibility(Box::new(plan)),
                schemas,
                rel_ids,
                fact_arity_qualifications: OnceLock::new(),
                fact_relation_names: OnceLock::new(),
                epistemic_provenance: Some(EpistemicProvenance {
                    reduction: "g91_tuple_compatibility",
                    literals: provenance_literals,
                    surface_source_queries: true,
                }),
            });
        }

        drop(compatibility);
        if let (Some(scope), Some(checkpoint)) = (scope.as_deref_mut(), compatibility_checkpoint) {
            scope.retire_since(checkpoint)?;
        }

        // Stratified epistemic execution FIRST: a modal literal ranges over an
        // epistemically-DETERMINED derived head (`b :- know a` where `a :- know p`,
        // `p` invariant — possibly with the higher stratum RECURSING over the
        // determined head, e.g. `reach :- reach, know a`). Partition into strata;
        // each is compiled through the existing epistemic OR Case-A ordinary path,
        // and at runtime each lower stratum's GATED head is materialized into the
        // store as a base relation before the higher stratum gates against it (via
        // the existing tuple-key membership filter or — once the head is a materialized
        // base relation — Case-A resolve-into-body; either way NO double-gating
        // against a still-modal relation). A shared BASE modal `q` (EDB, not a
        // determined derived head) returns `None` here and falls through to
        // the joint path UNCHANGED; plain Case-A recursion over an EDB modal
        // (`know edge`) also returns `None` and falls through to Case-A below.
        let stratified_checkpoint = scope
            .as_deref()
            .map(CompilationAllocationScope::receipt_checkpoint);
        let stratified = compile_temporary(scope, |scope| {
            Ok(match scope.as_deref_mut() {
            Some(scope) => {
                xlog_logic::epistemic::try_plan_stratified_epistemic_program_with_allocation_owner(
                    active_program,
                    scope,
                )?
            }
            None => try_plan_stratified_epistemic_program(active_program)?,
        })
        })?;
        if let Some(stratified) = stratified.value.as_ref() {
            // SCHEMA-ONLY reduction: resolve augmenting positive modals over INVARIANT
            // *or* epistemically-DETERMINED targets into positive ordinary atoms, so an
            // augmented head whose extra output column is bound by a modal over a
            // multi-column determined head (`out(X) :- node(X), know r(X, Y)`, `r`
            // determined) types its appended `Y` column from `r`'s declaration instead
            // of failing closed as `UnsafeVariable`. This drives ONLY plan schema
            // inference; per-stratum EXECUTION compiles below over sub-programs where
            // the determined head is already a materialized base relation (strict
            // invariant resolve), so no modal is ever resolved over an un-gated
            // candidate at runtime.
            let reduced = compile_temporary(scope, |scope| {
                Ok(match scope.as_deref_mut() {
                Some(scope) => xlog_logic::epistemic::reduce_epistemic_program_to_ordinary_for_stratified_schema_from_plan_with_allocation_owner(active_program, stratified, scope)?,
                None => reduce_epistemic_program_to_ordinary_for_stratified_schema_from_plan(active_program, stratified)?,
            })
            })?;
            let schema_compiler = compile_temporary(scope, |scope| {
                let mut compiler = Compiler::new();
                match scope.as_deref_mut() {
                    Some(scope) => {
                        compiler
                            .infer_schemas_prepared_with_allocation_owner(&reduced.value, scope)?;
                    }
                    None => {
                        compiler.infer_schemas_prepared(&reduced.value)?;
                    }
                }
                Ok(compiler)
            })?;
            let mut schemas = clone_compilation_schemas(schema_compiler.value.schemas(), scope)?;
            drop(schema_compiler);
            drop(reduced);
            augment_same_name_multi_arity_schemas_core(active_program, &mut schemas, scope)?;

            acquire_compilation_vector::<StratumExecutable>(scope, stratified.strata.len())?;
            let mut strata = Vec::with_capacity(stratified.strata.len());
            for stratum in &stratified.strata {
                strata.push(StratumExecutable {
                    plan: Self::compile_stratum_plan_core(
                        &stratum.program,
                        stratum.recursive_reduced.as_ref(),
                        scope,
                    )?,
                });
            }
            let ordinary_post =
                compile_gpu_ordinary_pass_core(&stratified.ordinary_post_program, scope)?;
            for (name, schema) in &ordinary_post.schemas {
                insert_compilation_schema(&mut schemas, name, schema, scope)?;
            }
            acquire_compilation(scope, std::mem::size_of::<StratifiedExecutable>() as u64)?;
            let plan = LogicExecutionPlan::EpistemicStratified(Box::new(StratifiedExecutable {
                strata,
                ordinary_post,
            }));
            let rel_ids = epistemic_relation_ids_core(&plan, scope)?;
            return Ok(Self {
                reusable_state_identity,
                source_program,
                program: normalized,
                provenance_source_program: None,
                authored_constraints,
                plan,
                schemas,
                rel_ids,
                fact_arity_qualifications: OnceLock::new(),
                fact_relation_names: OnceLock::new(),
                epistemic_provenance: Some(EpistemicProvenance {
                    reduction: "stratified",
                    literals: provenance_literals,
                    surface_source_queries: true,
                }),
            });
        }

        drop(stratified);
        if let (Some(scope), Some(checkpoint)) = (scope.as_deref_mut(), stratified_checkpoint) {
            scope.retire_since(checkpoint)?;
        }

        // Case A/B: reduce admissible recursive epistemic programs to ordinary
        // recursion. Stratified reduced programs route through the existing ordinary
        // semi-naive engine; non-monotone reduced SCCs route through the GPU-native
        // WFS alternating-fixpoint plan below. Recursive shapes outside the admissible
        // fragment still fail closed in `try_reduce_case_a_recursive_epistemic_program`.
        let recursive_checkpoint = scope
            .as_deref()
            .map(CompilationAllocationScope::receipt_checkpoint);
        let recursive_reduced = match scope.as_deref_mut() {
            Some(scope) => xlog_logic::epistemic::try_reduce_prepared_recursive_epistemic_program_with_allocation_owner(&prepared.value, scope)?,
            None => try_reduce_prepared_recursive_epistemic_program(&prepared.value)?,
        };
        if let Some(recursive_reduced) = recursive_reduced {
            let strat = compile_temporary(scope, |scope| {
                analyze_stratification_with_scope(&recursive_reduced, scope)
            })?;
            if !strat.value.non_monotone_sccs.is_empty() {
                let wfs_plan = compile_epistemic_wfs_gpu_plan_core(&recursive_reduced, scope)?;
                let schemas = wfs_plan_combined_schemas_core(&wfs_plan, scope)?;
                let rel_ids = wfs_plan_combined_rel_ids_core(&wfs_plan, scope)?;
                acquire_compilation(scope, std::mem::size_of::<EpistemicWfsGpuPlan>() as u64)?;
                return Ok(Self {
                    reusable_state_identity,
                    source_program,
                    program: recursive_reduced,
                    provenance_source_program: Some(normalized),
                    authored_constraints,
                    plan: LogicExecutionPlan::EpistemicWfsGpu(Box::new(wfs_plan)),
                    schemas,
                    rel_ids,
                    fact_arity_qualifications: OnceLock::new(),
                    fact_relation_names: OnceLock::new(),
                    epistemic_provenance: Some(EpistemicProvenance {
                        reduction: "wfs_gpu_recursive",
                        literals: provenance_literals,
                        surface_source_queries: true,
                    }),
                });
            }
            let mut compiler = Compiler::new();
            let plan = compile_prepared_with_scope(&mut compiler, &recursive_reduced, scope)?;
            acquire_compilation(scope, std::mem::size_of::<ExecutionPlan>() as u64)?;
            return Ok(Self {
                reusable_state_identity,
                source_program,
                program: recursive_reduced,
                provenance_source_program: Some(normalized),
                authored_constraints,
                plan: LogicExecutionPlan::Ordinary(Box::new(plan)),
                schemas: clone_compilation_schemas(compiler.schemas(), scope)?,
                rel_ids: clone_compilation_rel_ids(compiler.rel_ids(), scope)?,
                fact_arity_qualifications: OnceLock::new(),
                fact_relation_names: OnceLock::new(),
                epistemic_provenance: Some(EpistemicProvenance {
                    reduction: "ordinary_recursive_modal_reduction",
                    literals: provenance_literals,
                    surface_source_queries: true,
                }),
            });
        }

        if let (Some(scope), Some(checkpoint)) = (scope.as_deref_mut(), recursive_checkpoint) {
            scope.retire_since(checkpoint)?;
        }
        let reduced = compile_temporary(scope, |scope| {
            reduce_epistemic_with_scope(active_program, scope)
        })?;
        let schema_compiler = compile_temporary(scope, |scope| {
            let mut compiler = Compiler::new();
            compile_prepared_with_scope(&mut compiler, &reduced.value, scope)?;
            Ok(compiler)
        })?;
        let mut schemas = clone_compilation_schemas(schema_compiler.value.schemas(), scope)?;
        drop(schema_compiler);
        drop(reduced);
        augment_same_name_multi_arity_schemas_core(active_program, &mut schemas, scope)?;

        let single_checkpoint = scope
            .as_deref()
            .map(CompilationAllocationScope::receipt_checkpoint);
        let plan = if epistemic_output_head_predicate_count_core(active_program, scope)? > 1 {
            acquire_compilation(
                scope,
                std::mem::size_of::<EpistemicSplitExecutablePlan>() as u64,
            )?;
            LogicExecutionPlan::EpistemicSplit(Box::new(compile_epistemic_split_with_scope(
                active_program,
                scope,
            )?))
        } else {
            acquire_compilation(scope, std::mem::size_of::<EpistemicExecutablePlan>() as u64)?;
            match compile_epistemic_single_with_scope(active_program, scope) {
                Ok(executable) => LogicExecutionPlan::EpistemicSingle(Box::new(executable)),
                Err(error)
                    if matches!(error.unowned(), XlogError::UnsupportedEpistemicConstruct { construct, .. }
                        if construct == "epistemic GPU final output relation") =>
                {
                    drop(error);
                    if let (Some(scope), Some(checkpoint)) =
                        (scope.as_deref_mut(), single_checkpoint)
                    {
                        scope.retire_since(checkpoint)?;
                    }
                    acquire_compilation(
                        scope,
                        std::mem::size_of::<EpistemicSplitExecutablePlan>() as u64,
                    )?;
                    LogicExecutionPlan::EpistemicSplit(Box::new(
                        compile_epistemic_split_with_scope(active_program, scope)?,
                    ))
                }
                Err(err) => return Err(err),
            }
        };
        let rel_ids = epistemic_relation_ids_core(&plan, scope)?;
        Ok(Self {
            reusable_state_identity,
            source_program,
            program: normalized,
            provenance_source_program: None,
            authored_constraints,
            plan,
            schemas,
            rel_ids,
            fact_arity_qualifications: OnceLock::new(),
            fact_relation_names: OnceLock::new(),
            epistemic_provenance: Some(EpistemicProvenance {
                reduction: "epistemic_executable",
                literals: provenance_literals,
                surface_source_queries: false,
            }),
        })
    }

    /// Compile one stratum sub-program into its plan kind.
    ///
    /// A stratum whose epistemic heads gate only over invariant or
    /// already-materialized lower-stratum relations is either an admissible Case-A
    /// recursion (the modal resolves to an ordinary join over the now-base relation)
    /// or a plain single/joint epistemic plan. Case-A is tried first so a recursive
    /// higher stratum (`reach :- reach, know a`, `a` materialized base) routes
    /// through the ordinary semi-naive engine.
    fn compile_stratum_plan(stratum_program: &Program) -> Result<StratumPlanKind> {
        Self::compile_stratum_plan_core(stratum_program, None, &mut None)
    }

    fn compile_stratum_plan_core(
        stratum_program: &Program,
        precomputed_recursive_reduced: Option<&Program>,
        scope: &mut Option<&mut CompilationAllocationScope<'_>>,
    ) -> Result<StratumPlanKind> {
        if let Some(case_a_reduced) = precomputed_recursive_reduced {
            let mut compiler = Compiler::new();
            let plan = compile_prepared_with_scope(&mut compiler, case_a_reduced, scope)?;
            acquire_compilation(scope, std::mem::size_of::<ExecutionPlan>() as u64)?;
            let head_predicates = epistemic_stratum_output_heads_core(stratum_program, scope)?;
            return Ok(StratumPlanKind::Ordinary {
                plan: Box::new(plan),
                head_predicates,
            });
        }
        if epistemic_output_head_predicate_count_core(stratum_program, scope)? > 1 {
            acquire_compilation(
                scope,
                std::mem::size_of::<EpistemicSplitExecutablePlan>() as u64,
            )?;
            Ok(StratumPlanKind::Split(Box::new(
                compile_epistemic_split_with_scope(stratum_program, scope)?,
            )))
        } else {
            acquire_compilation(scope, std::mem::size_of::<EpistemicExecutablePlan>() as u64)?;
            Ok(StratumPlanKind::Single(Box::new(
                compile_epistemic_single_with_scope(stratum_program, scope)?,
            )))
        }
    }

    /// Compile a program with module resolution.
    ///
    /// This method resolves all imports using the provided resolver and merges
    /// imported predicates, functions, and rules into the main program.
    ///
    /// Pragmas are entry-file-scoped: directives declared in imported modules
    /// are dropped at merge time. This library entry point does not surface
    /// them — embedders that want the CLI's `warning[W0510]` behavior should
    /// call `resolver.ignored_import_pragmas()` before compiling and report
    /// the returned records on their own diagnostics channel.
    ///
    /// # Arguments
    /// * `source` - The source code of the main program
    /// * `resolver` - A pre-loaded ModuleResolver with all dependencies resolved
    ///
    /// # Returns
    /// The compiled LogicProgram with all imports merged
    pub fn compile_with_resolver(
        source: &str,
        resolver: &xlog_logic::resolver::ModuleResolver,
    ) -> Result<Self> {
        let program = xlog_logic::parse_program(source)?;

        // Merge imports from the resolver
        let merged = resolver
            .merge_imports(program)
            .map_err(|e| XlogError::Compilation(format!("Module resolution failed: {}", e)))?;

        Self::compile_program(merged)
    }

    /// Serialize the compiled epistemic execution plan to a JSON summary.
    ///
    /// Returns `None` for ordinary (non-epistemic) programs. For epistemic
    /// programs this dumps the EIR-derived GPU plan(s): selected mode, the
    /// epistemic `know`/`possible` literals (with negation), required GPU hot-path
    /// phases/kernels, world-view integrity constraints, reduced-program head
    /// summaries, the fail-closed GPU execution policy, and a deterministic plan
    /// id (a stable hash of the canonical summary). Runtime evidence separately
    /// records observed dispatch, kernel, device-buffer, candidate-accounting,
    /// solver/probability event, and scoped-transfer behavior.
    pub fn epistemic_plan_json(&self) -> Option<String> {
        let mut has_ordinary_post = false;
        let gpu_plans: Vec<(String, &xlog_ir::EpistemicGpuPlan)> = match &self.plan {
            // A program whose source was epistemic but whose executable plan is
            // ordinary either resolved admissible recursive modal literals into joins
            // or removed every unfounded FAEEL modal rule. It carries no epistemic GPU
            // plan and executes through the ordinary GPU engine under the same
            // reject-unsupported policy. Emit a provenance summary with a stable id so the reduction is
            // auditable.
            LogicExecutionPlan::Ordinary(_) => {
                let prov = self.epistemic_provenance.as_ref()?;
                return Some(epistemic_provenance_summary_json(
                    "epistemic_reduced_ordinary",
                    prov,
                    None,
                    None,
                ));
            }
            LogicExecutionPlan::EpistemicWfsGpu(wfs) => {
                let prov = self.epistemic_provenance.as_ref()?;
                return Some(epistemic_provenance_summary_json(
                    self.plan_kind_label(),
                    prov,
                    Some(wfs.max_iterations),
                    Some(wfs),
                ));
            }
            LogicExecutionPlan::EpistemicG91Compatibility(g91) => {
                let prov = self.epistemic_provenance.as_ref()?;
                return Some(g91_compatibility_summary_json(
                    self.plan_kind_label(),
                    prov,
                    g91,
                ));
            }
            LogicExecutionPlan::EpistemicSingle(plan) => {
                vec![("single".to_string(), &plan.gpu_plan)]
            }
            LogicExecutionPlan::EpistemicSplit(split) => split
                .components
                .iter()
                .enumerate()
                .map(|(i, c)| (format!("split[{i}]"), &c.executable.gpu_plan))
                .collect(),
            LogicExecutionPlan::EpistemicStratified(stratified) => {
                let mut plans = Vec::new();
                for (i, stratum) in stratified.strata.iter().enumerate() {
                    match &stratum.plan {
                        StratumPlanKind::Single(plan) => {
                            plans.push((format!("stratum[{i}]"), &plan.gpu_plan));
                        }
                        StratumPlanKind::Split(split) => {
                            for (j, c) in split.components.iter().enumerate() {
                                plans.push((
                                    format!("stratum[{i}].split[{j}]"),
                                    &c.executable.gpu_plan,
                                ));
                            }
                        }
                        // Recursive/ordinary higher strata carry no epistemic GPU
                        // plan (the modal already resolved to an ordinary join over
                        // a materialized base); the enclosing summary carries the
                        // same fail-closed GPU execution policy.
                        StratumPlanKind::Ordinary { .. } => {}
                    }
                }
                has_ordinary_post = true;
                plans
            }
        };
        Some(epistemic_plan_summary_json(
            self.plan_kind_label(),
            &gpu_plans,
            has_ordinary_post,
        ))
    }

    fn plan_kind_label(&self) -> &'static str {
        match &self.plan {
            LogicExecutionPlan::Ordinary(_) => "ordinary",
            LogicExecutionPlan::EpistemicG91Compatibility(_) => "epistemic_g91_compatibility_gpu",
            LogicExecutionPlan::EpistemicWfsGpu(_) => "epistemic_wfs_gpu",
            LogicExecutionPlan::EpistemicSingle(_) => "epistemic_single",
            LogicExecutionPlan::EpistemicSplit(_) => "epistemic_split",
            LogicExecutionPlan::EpistemicStratified(_) => "epistemic_stratified",
        }
    }

    /// Look up the schema for a named relation.
    pub fn schema(&self, relation: &str) -> Option<&Schema> {
        self.schemas.get(relation)
    }

    /// Return the full schema map (relation name to schema).
    pub fn schemas(&self) -> &HashMap<String, Schema> {
        &self.schemas
    }

    /// Return ordered argument metadata for a compiled relation.
    ///
    /// Column names and scalar types come from the compiled schema. Source
    /// declarations additionally preserve whether each name was explicit and
    /// which domain alias, if any, supplied its scalar type.
    pub fn argument_schema(&self, relation: &str) -> Option<Vec<LogicArgumentSchema>> {
        let schema = self.schemas.get(relation)?;
        let presentation_program = self.presentation_program();
        let source_declaration = presentation_program
            .predicates
            .iter()
            .rev()
            .find(|decl| arity_qualified_name(&decl.name, decl.arity()) == relation)
            .or_else(|| {
                presentation_program
                    .predicates
                    .iter()
                    .rev()
                    .find(|decl| decl.name == relation)
            });
        let source_columns = source_declaration.map(|declaration| declaration.schema_columns());

        Some(
            schema
                .columns
                .iter()
                .enumerate()
                .map(|(index, (name, scalar_type))| {
                    let source_column = source_columns
                        .as_ref()
                        .and_then(|columns| columns.get(index));
                    LogicArgumentSchema {
                        name: name.clone(),
                        source_named: source_column
                            .and_then(|column| column.name.as_ref())
                            .is_some(),
                        sort: source_column.and_then(|column| match &column.typ {
                            TypeRef::Domain(name) => Some(name.clone()),
                            _ => None,
                        }),
                        scalar_type: *scalar_type,
                    }
                })
                .collect(),
        )
    }

    /// Return stable rule provenance for source-visible rules.
    pub fn rule_provenance(&self) -> Vec<xlog_logic::RuleProvenance> {
        xlog_logic::source_diagnostics(&self.source_program, &self.program, None).0
    }

    /// Return direct proof traces for source queries.
    pub fn proof_traces(&self) -> Vec<xlog_logic::QueryProofTrace> {
        xlog_logic::source_diagnostics(&self.source_program, &self.program, None).1
    }

    fn presentation_program(&self) -> &Program {
        &self.source_program
    }

    /// Create a persistent user-visible relation store initialized with inline facts.
    pub fn create_relation_store(
        &self,
        provider: Arc<CudaKernelProvider>,
    ) -> Result<RelationStore> {
        let mut store = RelationStore::new(provider.clone());
        for (name, schema) in &self.schemas {
            if is_user_visible_relation(name) || is_list_helper_relation(name) {
                store.put(name, provider.create_empty_buffer(schema.clone())?);
            }
        }
        self.load_facts_into_store(provider.as_ref(), &mut store)?;
        Ok(store)
    }

    /// Evaluate using a persistent base relation store.
    ///
    /// The provided store is treated as immutable seed state. Buffers are cloned
    /// into a fresh executor for each evaluation so repeated evaluations reuse
    /// stored relations without mutating the persistent store itself.
    pub fn evaluate_with_relation_store(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &RelationStore,
        profiling: bool,
    ) -> Result<LogicEvalResult> {
        let (result, _) =
            self.evaluate_with_relation_store_and_cache(provider, relation_store, profiling)?;
        Ok(result)
    }

    /// Evaluate using a persistent relation store and return the complete runtime store.
    pub fn evaluate_with_relation_store_and_cache(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &RelationStore,
        profiling: bool,
    ) -> Result<(LogicEvalResult, LogicMaterializedStore)> {
        let mut config = RuntimeConfig::default();
        config.profile = profiling;
        self.evaluate_with_relation_store_and_cache_config(provider, relation_store, config)
    }

    /// Evaluate using a persistent relation store and explicit [`RuntimeConfig`],
    /// returning the query result and complete runtime store.
    pub fn evaluate_with_relation_store_and_cache_config(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &RelationStore,
        runtime_config: RuntimeConfig,
    ) -> Result<(LogicEvalResult, LogicMaterializedStore)> {
        runtime_config.validate_execution_quotas()?;
        let profiling = runtime_config.profile;
        self.reject_compiler_generated_query_relation_names(
            relation_store.names(),
            "persistent caller",
        )?;
        let resident_mode = ResidentSelectionMode::from_env()?;
        if let LogicExecutionPlan::EpistemicWfsGpu(wfs) = &self.plan {
            if resident_mode == ResidentSelectionMode::Require {
                return Err(XlogError::Execution(
                    "resident conditional-graph execution was required, but GPU WFS evaluation requires the alternating-fixpoint GPU path"
                        .to_string(),
                ));
            }
            let eval_started_at = std::time::Instant::now();
            runtime_config.check_eval_timeout(eval_started_at, "epistemic WFS evaluation")?;
            let base_store = self
                .executor_from_materialized_store_shallow_with_config(
                    provider.clone(),
                    relation_store,
                    runtime_config.clone(),
                )?
                .into_store();
            let mut stats = profiling.then(ExecutionStats::default);
            let (lower_store, upper_store) = self.run_wfs_gpu_fixpoint(
                &provider,
                &base_store,
                wfs,
                profiling,
                &runtime_config,
                eval_started_at,
                &mut stats,
            )?;
            self.enforce_constraints_in_store(provider.as_ref(), &lower_store)?;
            if stats.is_some() {
                let total_output_rows = self.total_query_rows(provider.as_ref(), &lower_store)?;
                finalize_iterative_execution_stats(&mut stats, total_output_rows);
            }
            let result = self.logic_result_from_store(provider.as_ref(), &lower_store, stats)?;
            return Ok((
                result,
                self.bind_wfs_materialized_store(lower_store, upper_store),
            ));
        }
        let mut executor = self.executor_from_materialized_store_with_config(
            provider.clone(),
            relation_store,
            runtime_config,
        )?;
        executor.execute_plan(self.ordinary_plan("relation-store evaluation")?)?;
        self.enforce_constraints(&provider, &executor)?;

        let mut stats = if profiling {
            let total_output_rows = self.total_query_rows(provider.as_ref(), executor.store())?;
            Some(executor.execution_stats(total_output_rows))
        } else {
            None
        };
        if resident_mode.enabled() {
            if resident_mode == ResidentSelectionMode::Require {
                return Err(XlogError::Execution(
                    "resident conditional-graph execution was required, but complete-store evaluation requires the existing GPU path"
                        .to_string(),
                ));
            }
            if let Some(stats) = stats.as_mut() {
                stats.resident_graph = Some(ResidentGraphExecutionStats::declined(
                    ResidentGraphDeclineReason::FullStoreRequested,
                ));
            }
        }

        let mut cached_store = executor.into_store();
        detach_shared_store_aliases(&mut cached_store)?;
        let result = self.logic_result_from_store(provider.as_ref(), &cached_store, stats)?;
        Ok((result, self.bind_materialized_store(cached_store)))
    }

    /// Create retained runtime state for a persistent relation session.
    pub fn create_session_runtime(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &RelationStore,
        profiling: bool,
    ) -> Result<LogicSessionRuntime> {
        let mut config = RuntimeConfig::default();
        config.profile = profiling;
        self.create_session_runtime_with_config(provider, relation_store, config)
    }

    /// Create retained runtime state for a persistent relation session using an
    /// explicit [`RuntimeConfig`].
    pub fn create_session_runtime_with_config(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &RelationStore,
        runtime_config: RuntimeConfig,
    ) -> Result<LogicSessionRuntime> {
        runtime_config.validate_execution_quotas()?;
        let profiling = runtime_config.profile;
        self.reject_compiler_generated_query_relation_names(
            relation_store.names(),
            "persistent caller",
        )?;
        let plan = self.ordinary_plan("persistent relation session")?;
        let hybrid_base_facts = self.retain_hybrid_base_facts(&provider, relation_store, plan)?;
        let executor = self.executor_from_materialized_store_with_config(
            provider,
            relation_store,
            runtime_config,
        )?;
        Ok(LogicSessionRuntime {
            reusable_state_identity: self.reusable_state_identity.clone(),
            executor,
            hybrid_base_facts,
            profiling,
        })
    }

    /// Create retained runtime state by moving owned EDB buffers directly into the executor
    /// without cloning them, initializing all remaining declared relations as empty buffers.
    pub fn create_session_runtime_from_edb(
        &self,
        provider: Arc<CudaKernelProvider>,
        edb_relations: HashMap<String, CudaBuffer>,
        profiling: bool,
    ) -> Result<LogicSessionRuntime> {
        let mut config = RuntimeConfig::default();
        config.profile = profiling;
        self.create_session_runtime_from_edb_with_config(provider, edb_relations, config)
    }

    /// Create retained runtime state by moving owned EDB buffers directly into an
    /// executor configured with `runtime_config`.
    pub fn create_session_runtime_from_edb_with_config(
        &self,
        provider: Arc<CudaKernelProvider>,
        edb_relations: HashMap<String, CudaBuffer>,
        runtime_config: RuntimeConfig,
    ) -> Result<LogicSessionRuntime> {
        runtime_config.validate_execution_quotas()?;
        let profiling = runtime_config.profile;
        self.reject_compiler_generated_query_relation_names(
            edb_relations.keys().map(String::as_str),
            "persistent caller",
        )?;
        let plan = self.ordinary_plan("persistent relation session")?;
        for (name, buffer) in &edb_relations {
            let schema = self.schemas.get(name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Persistent relation {} not declared in program schemas",
                    name
                ))
            })?;
            ensure_schema_type_compatible(schema, buffer.schema()).map_err(|e| {
                XlogError::Execution(format!(
                    "Persistent relation {} schema mismatch: {}",
                    name, e
                ))
            })?;
        }
        let mut executor = Executor::new_with_config(provider.clone(), runtime_config);
        executor.set_profiling(profiling);
        for (name, rel_id) in &self.rel_ids {
            executor.register_relation(*rel_id, name);
        }
        let mut empty_names = Vec::new();
        let mut empty_schemas = Vec::new();
        for (name, schema) in &self.schemas {
            if edb_relations.contains_key(name) {
                continue;
            }
            empty_names.push(name);
            empty_schemas.push(schema.clone());
        }
        for (name, buffer) in empty_names
            .into_iter()
            .zip(provider.create_empty_buffers(&empty_schemas)?)
        {
            executor.store_mut().put(name, buffer);
        }
        for (name, buffer) in edb_relations {
            executor.store_mut().put(&name, buffer);
        }
        let hybrid_base_facts = self.retain_hybrid_base_facts(&provider, executor.store(), plan)?;
        Ok(LogicSessionRuntime {
            reusable_state_identity: self.reusable_state_identity.clone(),
            executor,
            hybrid_base_facts,
            profiling,
        })
    }

    /// Evaluate a retained session runtime in place without cloning the materialized store.
    pub fn evaluate_in_place_session_runtime(
        &self,
        provider: &Arc<CudaKernelProvider>,
        runtime: &mut LogicSessionRuntime,
    ) -> Result<()> {
        self.validate_reusable_state_identity(&runtime.reusable_state_identity, "session runtime")?;
        let plan = self.ordinary_plan("session runtime evaluation")?;
        runtime.executor.set_profiling(runtime.profiling);
        runtime.executor.execute_plan(plan)?;
        self.enforce_constraints(provider, &runtime.executor)?;
        Ok(())
    }

    /// Replace changed EDB relations in place while preserving unchanged GPU EDB buffers,
    /// clear derived relations, and run one forward evaluation pass without store snapshot clones.
    pub fn reload_edb_and_evaluate_session_runtime(
        &self,
        provider: &Arc<CudaKernelProvider>,
        runtime: &mut LogicSessionRuntime,
        mut updated_edb: HashMap<String, CudaBuffer>,
        preserve_edb: &[&str],
    ) -> Result<()> {
        self.validate_reusable_state_identity(&runtime.reusable_state_identity, "session runtime")?;
        self.reject_compiler_generated_query_relation_names(
            preserve_edb.iter().copied(),
            "persistent caller",
        )?;
        self.reject_compiler_generated_query_relation_names(
            updated_edb.keys().map(String::as_str),
            "persistent caller",
        )?;
        let plan = self.ordinary_plan("session runtime reload evaluation")?;
        for &name in preserve_edb {
            if !self.schemas.contains_key(name) {
                return Err(XlogError::Execution(format!(
                    "Preserved relation {} not declared in program schemas",
                    name
                )));
            }
            if !runtime.executor.store().contains(name) {
                return Err(XlogError::Execution(format!(
                    "Preserved relation {} missing from session runtime store",
                    name
                )));
            }
        }
        for (name, buffer) in &updated_edb {
            let schema = self.schemas.get(name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Persistent relation {} not declared in program schemas",
                    name
                ))
            })?;
            ensure_schema_type_compatible(schema, buffer.schema()).map_err(|e| {
                XlogError::Execution(format!(
                    "Persistent relation {} schema mismatch: {}",
                    name, e
                ))
            })?;
        }
        let (reloaded_hybrid_base_facts, effective_preserve) = self
            .prepare_reloaded_hybrid_base_facts(
                provider,
                plan,
                &runtime.hybrid_base_facts,
                &mut updated_edb,
                preserve_edb,
            )?;
        let preserve_set: std::collections::HashSet<&str> =
            effective_preserve.iter().copied().collect();
        let mut empty_relations: Vec<(&str, Schema)> = Vec::new();
        for (name, schema) in &self.schemas {
            if preserve_set.contains(name.as_str()) || updated_edb.contains_key(name) {
                continue;
            }
            empty_relations.push((name.as_str(), schema.clone()));
        }
        runtime.executor.reload_relations_preserving_caches(
            &effective_preserve,
            &empty_relations,
            updated_edb,
        )?;
        runtime.hybrid_base_facts = reloaded_hybrid_base_facts;
        runtime.executor.set_profiling(runtime.profiling);
        runtime.executor.execute_plan_preserving_caches(plan)?;
        self.enforce_constraints(provider, &runtime.executor)?;
        Ok(())
    }

    /// Apply incremental relation deltas directly to a retained session runtime in place,
    /// avoiding full-store snapshot clones when the caller exclusively owns the runtime.
    pub fn apply_relation_deltas_in_place_session_runtime(
        &self,
        provider: &Arc<CudaKernelProvider>,
        runtime: &mut LogicSessionRuntime,
        deltas: HashMap<String, RelationDelta>,
    ) -> Result<LogicDeltaReport> {
        self.validate_reusable_state_identity(&runtime.reusable_state_identity, "session runtime")?;
        self.reject_compiler_generated_query_relation_names(
            deltas.keys().map(String::as_str),
            "caller delta",
        )?;
        let plan = self.ordinary_plan("session relation-delta recompute")?;
        if deltas.is_empty() {
            return Ok(logic_delta_report(DeltaRecomputeStats::default(), 0, 0));
        }
        let (insert_rows, delete_rows) = delta_row_counts(provider, &deltas)?;
        let mut changed_relation_names = deltas.keys().cloned().collect::<Vec<_>>();
        changed_relation_names.sort();

        let (delta_stats, updated_hybrid_bases) = runtime
            .executor
            .apply_deltas_and_recompute_with_base_facts(
                plan,
                &deltas,
                Some(&runtime.hybrid_base_facts),
            )?;
        for (name, buf) in updated_hybrid_bases {
            runtime.hybrid_base_facts.put_owned(name, buf);
        }
        self.enforce_constraints(provider, &runtime.executor)?;

        let mut report = logic_delta_report(delta_stats, insert_rows, delete_rows);
        report.changed_relation_names = changed_relation_names;
        report.planner_telemetry = DeltaPlannerTelemetry::from_delta_report(&report, true, None);
        report.debug_trace = delta_debug_trace(&report);
        Ok(report)
    }

    fn create_session_runtime_from_materialized_store(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &LogicMaterializedStore,
        base_store: &RelationStore,
        profiling: bool,
    ) -> Result<LogicSessionRuntime> {
        self.validate_reusable_state_identity(
            &relation_store.reusable_state_identity,
            "materialized cache",
        )?;
        let plan = self.ordinary_plan("materialized relation session")?;
        let hybrid_base_facts = self.retain_hybrid_base_facts(&provider, base_store, plan)?;
        Ok(LogicSessionRuntime {
            reusable_state_identity: self.reusable_state_identity.clone(),
            executor: self.executor_from_materialized_store_shallow(
                provider,
                &relation_store.store,
                profiling,
            )?,
            hybrid_base_facts,
            profiling,
        })
    }

    /// Evaluate with retained session runtime state and return a materialized store snapshot.
    pub fn evaluate_with_session_runtime(
        &self,
        provider: Arc<CudaKernelProvider>,
        runtime: &mut LogicSessionRuntime,
    ) -> Result<(LogicEvalResult, LogicMaterializedStore)> {
        self.validate_reusable_state_identity(&runtime.reusable_state_identity, "session runtime")?;
        let resident_mode = ResidentSelectionMode::from_env()?;
        runtime.executor.set_profiling(runtime.profiling);
        runtime
            .executor
            .execute_plan(self.ordinary_plan("session runtime evaluation")?)?;
        self.enforce_constraints(&provider, &runtime.executor)?;

        let mut stats = if runtime.profiling {
            let total_output_rows =
                self.total_query_rows(provider.as_ref(), runtime.executor.store())?;
            Some(runtime.executor.execution_stats(total_output_rows))
        } else {
            None
        };
        if resident_mode.enabled() {
            if resident_mode == ResidentSelectionMode::Require {
                return Err(XlogError::Execution(
                    "resident conditional-graph execution was required, but persistent session evaluation requires the existing GPU path"
                        .to_string(),
                ));
            }
            if let Some(stats) = stats.as_mut() {
                stats.resident_graph = Some(ResidentGraphExecutionStats::declined(
                    ResidentGraphDeclineReason::FullStoreRequested,
                ));
            }
        }

        let cached_store = self.clone_relation_store(&provider, runtime.executor.store())?;
        let result = self.logic_result_from_store(provider.as_ref(), &cached_store, stats)?;
        Ok((result, self.bind_materialized_store(cached_store)))
    }

    /// Build query results from an already materialized runtime store.
    ///
    /// A raw relation store cannot attest that it was materialized by this
    /// compiled program:
    ///
    /// ```compile_fail
    /// use std::sync::Arc;
    /// use xlog_core::Result;
    /// use xlog_cuda::CudaKernelProvider;
    /// use xlog_gpu::logic::LogicProgram;
    /// use xlog_runtime::RelationStore;
    ///
    /// fn evaluate_untrusted_store(
    ///     program: &LogicProgram,
    ///     provider: Arc<CudaKernelProvider>,
    ///     raw_store: &RelationStore,
    /// ) -> Result<()> {
    ///     program.evaluate_cached_relation_store(provider, raw_store)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn evaluate_cached_relation_store(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &LogicMaterializedStore,
    ) -> Result<LogicEvalResult> {
        self.validate_reusable_state_identity(
            &relation_store.reusable_state_identity,
            "materialized cache",
        )?;
        self.logic_result_from_store(provider.as_ref(), &relation_store.store, None)
    }

    /// Return query results from a cached materialized store while enforcing
    /// configured runtime execution quotas (timeout and tuple limits).
    pub fn evaluate_cached_relation_store_with_config(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &LogicMaterializedStore,
        runtime_config: &RuntimeConfig,
    ) -> Result<LogicEvalResult> {
        runtime_config.validate_execution_quotas()?;
        let started_at = std::time::Instant::now();
        self.validate_reusable_state_identity(
            &relation_store.reusable_state_identity,
            "materialized cache",
        )?;
        runtime_config.check_eval_timeout(started_at, "cached relation store")?;
        if runtime_config.max_tuples_per_relation.is_some()
            || runtime_config.max_total_tuples.is_some()
        {
            Self::check_cached_store_tuple_quotas(
                provider.as_ref(),
                &relation_store.store,
                runtime_config,
                "cached relation store",
            )?;
            if let Some(upper_store) = relation_store.upper_store.as_ref() {
                Self::check_cached_store_tuple_quotas(
                    provider.as_ref(),
                    upper_store,
                    runtime_config,
                    "cached WFS upper relation store",
                )?;
            }
        }
        self.logic_result_from_store(provider.as_ref(), &relation_store.store, None)
    }

    fn check_cached_store_tuple_quotas(
        provider: &CudaKernelProvider,
        store: &RelationStore,
        runtime_config: &RuntimeConfig,
        context: &str,
    ) -> Result<()> {
        let mut total_rows = 0u64;
        for name in store.names() {
            if name.starts_with("__delta_")
                || name.starts_with("__dred_")
                || name.starts_with("__wfs_lower_")
                || name.starts_with("__wfs_upper_")
            {
                continue;
            }
            if let Some(buffer) = store.get(name) {
                let rows = u64::try_from(provider.device_row_count(buffer)?).unwrap_or(u64::MAX);
                runtime_config.check_per_relation_tuples(name, rows)?;
                total_rows = total_rows.saturating_add(rows);
            }
        }
        runtime_config.check_total_tuples(total_rows, context)
    }

    /// Apply relation deltas to a persistent session store through the runtime delta path.
    ///
    /// A cache from another compiled program is rejected without consuming it.
    /// After identity validation, an operational preparation failure leaves the
    /// authoritative relation store unchanged but discards the consumed cache.
    pub fn apply_relation_deltas(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &mut RelationStore,
        cached_store: &mut Option<LogicMaterializedStore>,
        deltas: HashMap<String, RelationDelta>,
    ) -> Result<LogicDeltaReport> {
        self.validate_reusable_state_slots(cached_store.as_ref(), None)?;
        let mut session_runtime = None;
        let prepared = self.prepare_relation_delta_commit(
            provider,
            relation_store,
            cached_store,
            &mut session_runtime,
            RelationDeltaInput::Raw(&deltas),
            None,
        )?;
        Ok(prepared.commit())
    }

    /// Apply relation deltas while preserving retained session runtime state.
    ///
    /// State from another compiled program is rejected without consuming it.
    /// After identity validation, an operational preparation failure leaves the
    /// authoritative store unchanged and the derived-state slots empty.
    pub fn apply_relation_deltas_with_session_runtime(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &mut RelationStore,
        cached_store: &mut Option<LogicMaterializedStore>,
        session_runtime: &mut Option<LogicSessionRuntime>,
        deltas: HashMap<String, RelationDelta>,
    ) -> Result<LogicDeltaReport> {
        self.validate_reusable_state_slots(cached_store.as_ref(), session_runtime.as_ref())?;
        let prepared = self.prepare_relation_delta_commit(
            provider,
            relation_store,
            cached_store,
            session_runtime,
            RelationDeltaInput::Raw(&deltas),
            None,
        )?;
        Ok(prepared.commit())
    }

    /// Prepare raw relation deltas without ordered-batch coalescing.
    ///
    /// This preserves the runtime's delete-then-insert semantics when one
    /// relation delta contains both directions. Callers that accept an ordered
    /// batch must use [`LogicProgram::prepare_relation_delta_batch`] exactly
    /// once and pass its result to
    /// [`LogicProgram::prepare_relation_delta_commit_with_session_runtime`].
    /// Foreign reusable state is rejected before it is consumed. Once identity
    /// validation succeeds, the current cache and runtime are consumed during
    /// preparation; on operational error their caller slots remain empty while
    /// the authoritative store remains unchanged.
    pub fn prepare_relation_deltas_commit_with_session_runtime<'a>(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &'a mut RelationStore,
        cached_store: &'a mut Option<LogicMaterializedStore>,
        session_runtime: &'a mut Option<LogicSessionRuntime>,
        deltas: HashMap<String, RelationDelta>,
    ) -> Result<PreparedRelationDeltaCommit<'a>> {
        self.validate_reusable_state_slots(cached_store.as_ref(), session_runtime.as_ref())?;
        self.prepare_relation_delta_commit(
            provider,
            relation_store,
            cached_store,
            session_runtime,
            RelationDeltaInput::Raw(&deltas),
            None,
        )
    }

    /// Coalesce an ordered batch on the device and retain cancellation tuples
    /// for selected relations.
    pub fn prepare_relation_delta_batch(
        &self,
        provider: &CudaKernelProvider,
        delta_batch: Vec<(String, RelationDelta)>,
        cancellation_capture_relations: &BTreeSet<String>,
    ) -> Result<PreparedRelationDeltaBatch> {
        self.reject_compiler_generated_query_relation_names(
            delta_batch.iter().map(|(name, _)| name.as_str()),
            "caller delta",
        )?;
        let input_delta_count = delta_batch.len();
        let (deltas, cancellations) = CoalescedRelationDeltas::from_ordered(
            provider,
            delta_batch,
            cancellation_capture_relations,
        )?;
        let (coalesced_insert_rows, coalesced_delete_rows) =
            delta_row_counts(provider, deltas.net_deltas())?;
        let report_seed = PreparedRelationDeltaReportSeed {
            input_delta_count,
            changed_relations: deltas.net_deltas().len(),
            coalesced_insert_rows,
            coalesced_delete_rows,
            canceled_rows: deltas.canceled_rows(),
        };
        Ok(PreparedRelationDeltaBatch {
            deltas,
            cancellations,
            report_seed,
        })
    }

    /// Build the prospective authoritative base store for an independent
    /// full-recompute diagnostic without consuming retained session state.
    ///
    /// This must run before preparing the retained-runtime commit. If cloning
    /// or applying a base delta fails, the caller's cache and session runtime
    /// remain available for subsequent evaluations.
    pub fn clone_prospective_base_for_prepared_delta_batch(
        &self,
        provider: &Arc<CudaKernelProvider>,
        authoritative_relation_store: &RelationStore,
        prepared_batch: &PreparedRelationDeltaBatch,
    ) -> Result<RelationStore> {
        self.clone_prospective_base_store_with_deltas(
            provider,
            authoritative_relation_store,
            prepared_batch.net_deltas(),
        )
    }

    fn clone_prospective_base_store_with_deltas(
        &self,
        provider: &Arc<CudaKernelProvider>,
        authoritative_relation_store: &RelationStore,
        deltas: &HashMap<String, RelationDelta>,
    ) -> Result<RelationStore> {
        self.reject_compiler_generated_query_relation_names(
            authoritative_relation_store.names(),
            "persistent caller",
        )?;

        let mut unchanged_names = authoritative_relation_store
            .names()
            .filter(|name| !deltas.contains_key(*name))
            .collect::<Vec<_>>();
        unchanged_names.sort_unstable();

        let mut changed_names = deltas.keys().map(String::as_str).collect::<Vec<_>>();
        changed_names.sort_unstable();

        let mut prospective = RelationStore::new(provider.clone());
        prospective.try_reserve_relations(unchanged_names.len() + changed_names.len())?;

        for name in unchanged_names {
            let buffer = authoritative_relation_store.get(name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Authoritative relation {name} disappeared while cloning prospective base state"
                ))
            })?;
            let context = format!("retaining prospective base relation '{name}'");
            let retained = provider
                .retain_buffer_shallow(buffer)
                .map_err(|error| relation_clone_error(context, error))?;
            prospective.put(name, retained);
        }

        for name in changed_names {
            let delta = deltas.get(name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Prepared relation delta for {name} disappeared while cloning prospective base state"
                ))
            })?;
            let existing = authoritative_relation_store.get(name);
            let schema = existing
                .map(|buffer| buffer.schema().clone())
                .or_else(|| delta.insert.as_ref().map(|buffer| buffer.schema().clone()))
                .or_else(|| delta.delete.as_ref().map(|buffer| buffer.schema().clone()))
                .ok_or_else(|| {
                    XlogError::Execution(format!(
                        "Delta update for {name} has no existing relation and no schema"
                    ))
                })?;
            let context = format!("staging prospective base relation '{name}'");
            let mut updated = match existing {
                Some(buffer) if delta.delete.is_some() || delta.insert.is_some() => provider
                    .retain_buffer_shallow(buffer)
                    .map_err(|error| relation_clone_error(context, error))?,
                Some(buffer) => provider
                    .clone_buffer(buffer)
                    .map_err(|error| relation_clone_error(context, error))?,
                None => provider.create_empty_buffer(schema)?,
            };
            if let Some(delete) = &delta.delete {
                updated = provider.diff_gpu(&updated, delete)?;
            }
            if let Some(insert) = &delta.insert {
                updated = provider.union_gpu(&updated, insert)?;
            }
            prospective.put(name, updated);
        }

        Ok(prospective)
    }

    /// Prepare a fully staged retained-runtime commit from a coalesced batch.
    ///
    /// Foreign reusable state is rejected before the coalesced batch is consumed.
    /// Once identity validation succeeds, the current runtime and cache move into
    /// the transaction. An operational preparation failure discards those values
    /// and leaves the caller slots empty; the authoritative store is unchanged.
    pub fn prepare_relation_delta_commit_with_session_runtime<'a>(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &'a mut RelationStore,
        cached_store: &'a mut Option<LogicMaterializedStore>,
        session_runtime: &'a mut Option<LogicSessionRuntime>,
        prepared_batch: PreparedRelationDeltaBatch,
    ) -> Result<PreparedRelationDeltaCommit<'a>> {
        self.validate_reusable_state_slots(cached_store.as_ref(), session_runtime.as_ref())?;
        let (deltas, report_seed) = prepared_batch.into_application_parts();
        self.prepare_relation_delta_commit(
            provider,
            relation_store,
            cached_store,
            session_runtime,
            RelationDeltaInput::Coalesced(&deltas),
            Some(report_seed),
        )
    }

    /// Stage a prepared relation-delta batch, returning either an infallible
    /// commit handle or a non-committable [`ViolatedRelationDelta`] handle
    /// when one or more authored integrity constraints fire.
    ///
    /// Unlike [`Self::prepare_relation_delta_commit_with_session_runtime`],
    /// this method preserves access to every violated constraint's prospective
    /// GPU witness buffer until the caller drops the returned violation handle.
    pub fn stage_relation_delta_commit_with_session_runtime<'a>(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &'a mut RelationStore,
        cached_store: &'a mut Option<LogicMaterializedStore>,
        session_runtime: &'a mut Option<LogicSessionRuntime>,
        prepared_batch: PreparedRelationDeltaBatch,
    ) -> Result<StagedRelationDeltaOutcome<'a>> {
        self.validate_reusable_state_slots(cached_store.as_ref(), session_runtime.as_ref())?;
        let (deltas, report_seed) = prepared_batch.into_application_parts();
        self.stage_relation_delta_commit(
            provider,
            relation_store,
            cached_store,
            session_runtime,
            RelationDeltaInput::Coalesced(&deltas),
            Some(report_seed),
            true,
        )
    }

    /// Coalesce and stage an ordered batch of relation deltas while preserving
    /// session runtime state, returning [`StagedRelationDeltaOutcome::Violated`]
    /// for full multi-constraint inspection before rollback instead of
    /// truncating to the first violated constraint.
    pub fn stage_relation_delta_batch_with_session_runtime<'a>(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &'a mut RelationStore,
        cached_store: &'a mut Option<LogicMaterializedStore>,
        session_runtime: &'a mut Option<LogicSessionRuntime>,
        delta_batch: Vec<(String, RelationDelta)>,
    ) -> Result<StagedRelationDeltaOutcome<'a>> {
        self.validate_reusable_state_slots(cached_store.as_ref(), session_runtime.as_ref())?;
        self.reject_compiler_generated_query_relation_names(
            relation_store.names(),
            "persistent caller",
        )?;
        let prepared_batch =
            self.prepare_relation_delta_batch(provider.as_ref(), delta_batch, &BTreeSet::new())?;
        self.stage_relation_delta_commit_with_session_runtime(
            provider,
            relation_store,
            cached_store,
            session_runtime,
            prepared_batch,
        )
    }

    fn prepare_relation_delta_commit<'a>(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &'a mut RelationStore,
        cached_store: &'a mut Option<LogicMaterializedStore>,
        session_runtime: &'a mut Option<LogicSessionRuntime>,
        updates: RelationDeltaInput<'_>,
        report_seed: Option<PreparedRelationDeltaReportSeed>,
    ) -> Result<PreparedRelationDeltaCommit<'a>> {
        match self.stage_relation_delta_commit(
            provider,
            relation_store,
            cached_store,
            session_runtime,
            updates,
            report_seed,
            false,
        )? {
            StagedRelationDeltaOutcome::Ready(commit) => Ok(commit),
            StagedRelationDeltaOutcome::Violated(violated) => Err(violated.into_error()?),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_relation_delta_commit<'a>(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &'a mut RelationStore,
        cached_store: &'a mut Option<LogicMaterializedStore>,
        session_runtime: &'a mut Option<LogicSessionRuntime>,
        updates: RelationDeltaInput<'_>,
        report_seed: Option<PreparedRelationDeltaReportSeed>,
        preserve_cache_on_violation: bool,
    ) -> Result<StagedRelationDeltaOutcome<'a>> {
        let deltas = updates.deltas();
        self.validate_reusable_state_slots(cached_store.as_ref(), session_runtime.as_ref())?;
        self.reject_compiler_generated_query_relation_names(
            relation_store.names(),
            "persistent caller",
        )?;
        self.reject_compiler_generated_query_relation_names(
            deltas.keys().map(String::as_str),
            "caller delta",
        )?;
        let (insert_rows, delete_rows) = report_seed.map_or_else(
            || delta_row_counts(&provider, deltas),
            |seed| Ok((seed.coalesced_insert_rows, seed.coalesced_delete_rows)),
        )?;
        let cache_reused = session_runtime.is_some() || cached_store.is_some();
        let mut changed_relation_names = deltas.keys().cloned().collect::<Vec<_>>();
        changed_relation_names.sort();

        let missing_relation_count = changed_relation_names
            .iter()
            .filter(|name| !relation_store.contains(name))
            .count();
        relation_store.try_reserve_relations(missing_relation_count)?;

        if deltas.is_empty() {
            if let Some(seed) = report_seed {
                let prior_cached_store = cached_store.take();
                let prior_session_runtime = session_runtime.take();
                return Ok(StagedRelationDeltaOutcome::Ready(
                    PreparedRelationDeltaCommit {
                        provider,
                        authoritative_relation_store: relation_store,
                        cached_store_slot: cached_store,
                        session_runtime_slot: session_runtime,
                        staged_base_updates: Vec::new(),
                        prospective_cached_store: prior_cached_store,
                        prospective_session_runtime: prior_session_runtime,
                        report: no_op_delta_report(seed),
                    },
                ));
            }
        }

        if let LogicExecutionPlan::EpistemicWfsGpu(wfs) = &self.plan {
            let meta = WfsDeltaCommitMeta {
                deltas,
                changed_relation_names,
                insert_rows,
                delete_rows,
                report_seed,
            };
            return self.stage_wfs_relation_delta_commit(
                provider,
                relation_store,
                cached_store,
                session_runtime,
                wfs,
                meta,
            );
        }

        let prior_cached_store = cached_store.take();
        let prior_session_runtime = session_runtime.take();

        let mut working_runtime = match prior_session_runtime {
            Some(runtime) => runtime,
            None => {
                if let Some(materialized_store) = prior_cached_store.as_ref() {
                    self.create_session_runtime_from_materialized_store(
                        provider.clone(),
                        materialized_store,
                        relation_store,
                        false,
                    )?
                } else {
                    self.create_session_runtime(provider.clone(), relation_store, false)?
                }
            }
        };

        if prior_cached_store.is_none() {
            self.evaluate_with_session_runtime(provider.clone(), &mut working_runtime)?;
        }

        let ordinary_plan = self.ordinary_plan("session relation-delta recompute")?;
        let (delta_stats, updated_hybrid_bases) = working_runtime
            .executor
            .apply_relation_updates_with_base_facts(ordinary_plan, updates, Some(relation_store))?;
        let violations = self.collect_violated_constraints_in_store(
            provider.as_ref(),
            working_runtime.executor.store(),
        )?;
        if !violations.is_empty() {
            // Preserve the unmutated pre-delta materialized snapshot on staged
            // constraint rejection (matching `stage_wfs_relation_delta_commit`),
            // while dropping the mutated `working_runtime`.
            if preserve_cache_on_violation {
                *cached_store = prior_cached_store;
            }
            return Ok(StagedRelationDeltaOutcome::Violated(
                ViolatedRelationDelta {
                    provider,
                    prospective: ViolatedProspectiveState::SessionRuntime(working_runtime),
                    violations,
                },
            ));
        }

        let staged_base_updates = self.stage_ordinary_base_updates(
            provider.as_ref(),
            working_runtime.executor.store(),
            &updated_hybrid_bases,
            &changed_relation_names,
        )?;
        for (name, buf) in updated_hybrid_bases {
            working_runtime.hybrid_base_facts.put_owned(name, buf);
        }
        let prospective_cached_store = Some(self.bind_materialized_store(
            self.clone_prepared_relation_snapshot(&provider, working_runtime.executor.store())?,
        ));

        let mut report = logic_delta_report(delta_stats, insert_rows, delete_rows);
        report.changed_relation_names = changed_relation_names;
        report.planner_telemetry =
            DeltaPlannerTelemetry::from_delta_report(&report, cache_reused, None);
        report.debug_trace = delta_debug_trace(&report);
        if let Some(seed) = report_seed {
            report.input_delta_count = seed.input_delta_count;
            report.changed_relations = seed.changed_relations;
            report.coalesced_insert_rows = seed.coalesced_insert_rows;
            report.coalesced_delete_rows = seed.coalesced_delete_rows;
            report.canceled_rows = seed.canceled_rows;
            report.planner_telemetry =
                DeltaPlannerTelemetry::from_delta_report(&report, cache_reused, None);
            report.debug_trace = delta_debug_trace(&report);
        }

        Ok(StagedRelationDeltaOutcome::Ready(
            PreparedRelationDeltaCommit {
                provider,
                authoritative_relation_store: relation_store,
                cached_store_slot: cached_store,
                session_runtime_slot: session_runtime,
                staged_base_updates,
                prospective_cached_store,
                prospective_session_runtime: Some(working_runtime),
                report,
            },
        ))
    }

    fn non_identity_idb_heads<'a>(&self, plan: &'a ExecutionPlan) -> HashSet<&'a str> {
        let rel_names: HashMap<RelId, &str> = self
            .rel_ids
            .iter()
            .map(|(name, rel_id)| (*rel_id, name.as_str()))
            .collect();
        plan.rules_by_scc
            .iter()
            .flat_map(|rules| rules.iter())
            .filter(|rule| {
                !matches!(
                    &rule.body,
                    xlog_ir::RirNode::Scan { rel }
                        if rel_names.get(rel).is_some_and(|name| *name == rule.head.as_str())
                )
            })
            .map(|rule| rule.head.as_str())
            .collect()
    }

    fn retain_hybrid_base_facts(
        &self,
        provider: &Arc<CudaKernelProvider>,
        source: &RelationStore,
        plan: &ExecutionPlan,
    ) -> Result<RelationStore> {
        let mut retained = RelationStore::new(provider.clone());
        let idb_heads = self.non_identity_idb_heads(plan);
        for head in idb_heads {
            if let Some(buffer) = source.get(head) {
                if !buffer.is_empty() {
                    retained.put(head, provider.retain_buffer_shallow(buffer)?);
                }
            }
        }
        Ok(retained)
    }

    fn prepare_reloaded_hybrid_base_facts<'a>(
        &self,
        provider: &Arc<CudaKernelProvider>,
        plan: &ExecutionPlan,
        prior_hybrid_base: &RelationStore,
        updated_edb: &mut HashMap<String, CudaBuffer>,
        preserve_edb: &[&'a str],
    ) -> Result<(RelationStore, Vec<&'a str>)> {
        let idb_heads = self.non_identity_idb_heads(plan);
        let preserve_set: HashSet<&str> = preserve_edb.iter().copied().collect();
        let mut reloaded = RelationStore::new(provider.clone());
        // Preserved hybrid EDB+IDB heads cannot stay in `preserve_edb` verbatim
        // because the executor store contains prior derived rows alongside base
        // facts. Move non-empty retained base facts into `updated_edb` (unless
        // explicitly replaced by caller `updated_edb`), and let empty hybrid
        // heads clear via `empty_relations` so dependent caches invalidate.
        for head in &idb_heads {
            if let Some(buffer) = updated_edb.get(*head) {
                if !buffer.is_empty() {
                    reloaded.put(head, provider.retain_buffer_shallow(buffer)?);
                }
            } else if preserve_set.contains(head) {
                if let Some(buffer) = prior_hybrid_base.get(head) {
                    if !buffer.is_empty() {
                        let base_for_store = provider.retain_buffer_shallow(buffer)?;
                        let base_for_retain = provider.retain_buffer_shallow(buffer)?;
                        updated_edb.insert((*head).to_string(), base_for_store);
                        reloaded.put(head, base_for_retain);
                    }
                }
            }
        }
        let effective_preserve = preserve_edb
            .iter()
            .copied()
            .filter(|name| !idb_heads.contains(name))
            .collect();
        Ok((reloaded, effective_preserve))
    }

    fn stage_ordinary_base_updates(
        &self,
        provider: &CudaKernelProvider,
        working_store: &RelationStore,
        updated_hybrid_bases: &HashMap<String, CudaBuffer>,
        changed_relation_names: &[String],
    ) -> Result<Vec<(String, CudaBuffer)>> {
        let mut staged_base_updates = Vec::with_capacity(changed_relation_names.len());
        for name in changed_relation_names {
            let context = format!("cloning staged base relation '{name}'");
            let source = match updated_hybrid_bases.get(name) {
                Some(buf) => buf,
                None => working_store.get(name).ok_or_else(|| {
                    XlogError::Execution(format!(
                        "Delta relation {} missing after runtime recompute",
                        name
                    ))
                })?,
            };
            staged_base_updates.push((
                name.clone(),
                provider
                    .clone_buffer(source)
                    .map_err(|error| relation_clone_error(context, error))?,
            ));
        }
        Ok(staged_base_updates)
    }

    fn stage_wfs_relation_delta_commit<'a>(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &'a mut RelationStore,
        cached_store: &'a mut Option<LogicMaterializedStore>,
        session_runtime: &'a mut Option<LogicSessionRuntime>,
        wfs: &EpistemicWfsGpuPlan,
        meta: WfsDeltaCommitMeta<'_>,
    ) -> Result<StagedRelationDeltaOutcome<'a>> {
        let WfsDeltaCommitMeta {
            deltas,
            changed_relation_names,
            insert_rows,
            delete_rows,
            report_seed,
        } = meta;
        let runtime_config = RuntimeConfig::default();
        runtime_config.validate_execution_quotas()?;
        let eval_started_at = std::time::Instant::now();
        runtime_config.check_eval_timeout(eval_started_at, "epistemic WFS delta evaluation")?;

        let mut prospective_base =
            self.clone_prospective_base_store_with_deltas(&provider, relation_store, deltas)?;
        let base_store = self
            .executor_from_materialized_store_shallow_with_config(
                provider.clone(),
                &prospective_base,
                runtime_config.clone(),
            )?
            .into_store();
        let (lower_store, upper_store) = self.run_wfs_gpu_fixpoint(
            &provider,
            &base_store,
            wfs,
            false,
            &runtime_config,
            eval_started_at,
            &mut None,
        )?;
        drop(base_store);
        let violations =
            self.collect_violated_constraints_in_store(provider.as_ref(), &lower_store)?;
        if !violations.is_empty() {
            return Ok(StagedRelationDeltaOutcome::Violated(
                ViolatedRelationDelta {
                    provider,
                    prospective: ViolatedProspectiveState::WfsStore(lower_store),
                    violations,
                },
            ));
        }

        let mut staged_base_updates = Vec::with_capacity(changed_relation_names.len());
        for name in &changed_relation_names {
            let updated = prospective_base.remove(name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Delta relation {} missing after WFS base staging",
                    name
                ))
            })?;
            staged_base_updates.push((name.clone(), updated));
        }
        let prospective_cached_store =
            Some(self.bind_wfs_materialized_store(lower_store, upper_store));

        let affected_sccs = wfs.lower.plan.sccs.len();
        let delta_stats = DeltaRecomputeStats {
            changed_relations: changed_relation_names.len(),
            has_deletes: delete_rows > 0,
            affected_sccs,
            recomputed_sccs: affected_sccs,
            incremental_sccs: 0,
        };
        let mut report = logic_delta_report(delta_stats, insert_rows, delete_rows);
        report.changed_relation_names = changed_relation_names;
        report.planner_telemetry = DeltaPlannerTelemetry::from_delta_report(&report, false, None);
        report.debug_trace = delta_debug_trace(&report);
        if let Some(seed) = report_seed {
            report.input_delta_count = seed.input_delta_count;
            report.changed_relations = seed.changed_relations;
            report.coalesced_insert_rows = seed.coalesced_insert_rows;
            report.coalesced_delete_rows = seed.coalesced_delete_rows;
            report.canceled_rows = seed.canceled_rows;
            report.planner_telemetry =
                DeltaPlannerTelemetry::from_delta_report(&report, false, None);
            report.debug_trace = delta_debug_trace(&report);
        }

        Ok(StagedRelationDeltaOutcome::Ready(
            PreparedRelationDeltaCommit {
                provider,
                authoritative_relation_store: relation_store,
                cached_store_slot: cached_store,
                session_runtime_slot: session_runtime,
                staged_base_updates,
                prospective_cached_store,
                prospective_session_runtime: None,
                report,
            },
        ))
    }

    /// Apply an ordered batch of relation deltas after device-side coalescing.
    ///
    /// A fully canceled batch returns a no-op report without changing the
    /// authoritative store or advancing derived runtime state. If preparation
    /// fails, the authoritative store remains unchanged. A foreign cache is
    /// rejected before device coalescing and is not consumed; after successful
    /// identity validation an operational failure may discard the cache.
    pub fn apply_relation_delta_batch(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &mut RelationStore,
        cached_store: &mut Option<LogicMaterializedStore>,
        delta_batch: Vec<(String, RelationDelta)>,
    ) -> Result<LogicDeltaReport> {
        self.validate_reusable_state_slots(cached_store.as_ref(), None)?;
        self.reject_compiler_generated_query_relation_names(
            relation_store.names(),
            "persistent caller",
        )?;
        let prepared_batch =
            self.prepare_relation_delta_batch(provider.as_ref(), delta_batch, &BTreeSet::new())?;
        let mut session_runtime = None;
        let prepared = self.prepare_relation_delta_commit_with_session_runtime(
            provider,
            relation_store,
            cached_store,
            &mut session_runtime,
            prepared_batch,
        )?;
        Ok(prepared.commit())
    }

    /// Apply an ordered batch of relation deltas while preserving session runtime state.
    ///
    /// A fully canceled batch returns a no-op report without changing the
    /// authoritative store or advancing derived runtime state. If preparation
    /// fails, the authoritative store remains unchanged while the derived cache
    /// and retained runtime slots are left empty. Foreign state is rejected
    /// before device coalescing and remains in the caller slots.
    pub fn apply_relation_delta_batch_with_session_runtime(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &mut RelationStore,
        cached_store: &mut Option<LogicMaterializedStore>,
        session_runtime: &mut Option<LogicSessionRuntime>,
        delta_batch: Vec<(String, RelationDelta)>,
    ) -> Result<LogicDeltaReport> {
        self.validate_reusable_state_slots(cached_store.as_ref(), session_runtime.as_ref())?;
        self.reject_compiler_generated_query_relation_names(
            relation_store.names(),
            "persistent caller",
        )?;
        let prepared_batch =
            self.prepare_relation_delta_batch(provider.as_ref(), delta_batch, &BTreeSet::new())?;
        let prepared = self.prepare_relation_delta_commit_with_session_runtime(
            provider,
            relation_store,
            cached_store,
            session_runtime,
            prepared_batch,
        )?;
        Ok(prepared.commit())
    }

    /// Evaluate the program with the given input relations (no profiling).
    pub fn evaluate(
        &self,
        provider: Arc<CudaKernelProvider>,
        inputs: HashMap<String, CudaBuffer>,
    ) -> Result<LogicEvalResult> {
        self.evaluate_with_options(provider, inputs, false)
    }

    fn finish_nonordinary_resident_selection(
        &self,
        mut result: LogicEvalResult,
        mode: ResidentSelectionMode,
    ) -> Result<LogicEvalResult> {
        match mode {
            ResidentSelectionMode::Disabled => Ok(result),
            ResidentSelectionMode::Auto => {
                if let Some(stats) = result.stats.as_mut() {
                    stats.resident_graph = Some(ResidentGraphExecutionStats::declined(
                        ResidentGraphDeclineReason::NonOrdinaryPlan,
                    ));
                }
                Ok(result)
            }
            ResidentSelectionMode::Require => Err(XlogError::Execution(
                "resident conditional-graph execution was required for a non-ordinary program"
                    .to_string(),
            )),
        }
    }

    fn compiler_generated_query_heads(&self) -> Result<BTreeSet<String>> {
        match &self.plan {
            LogicExecutionPlan::Ordinary(plan) => {
                if plan.generated_query_rules.len() != self.program.queries.len() {
                    return Err(XlogError::Execution(format!(
                            "compiler-generated query provenance count {} does not match authored query count {}",
                            plan.generated_query_rules.len(),
                            self.program.queries.len()
                        )));
                }
                let mut heads = BTreeSet::new();
                let mut rule_positions = BTreeSet::new();
                for (position, provenance) in plan.generated_query_rules.iter().enumerate() {
                    if provenance.query_index != position {
                        return Err(XlogError::Execution(format!(
                                "compiler-generated query provenance position {position} carries query index {}",
                                provenance.query_index
                            )));
                    }
                    if !rule_positions.insert((provenance.scc_index, provenance.rule_index)) {
                        return Err(XlogError::Execution(format!(
                                "compiler-generated query provenance {} reuses compiled rule scc={} rule={}",
                                provenance.query_index, provenance.scc_index, provenance.rule_index
                            )));
                    }
                    let expected_head = format!("__xlog_query_{}", provenance.query_index);
                    let rule = plan
                            .rules_by_scc
                            .get(provenance.scc_index)
                            .and_then(|rules| rules.get(provenance.rule_index))
                            .ok_or_else(|| {
                                XlogError::Execution(format!(
                                    "compiler-generated query provenance {} references missing compiled rule scc={} rule={}",
                                    provenance.query_index,
                                    provenance.scc_index,
                                    provenance.rule_index
                                ))
                            })?;
                    if rule.head != expected_head {
                        return Err(XlogError::Execution(format!(
                                "compiler-generated query provenance {} expects head {expected_head} but references authored head {}",
                                provenance.query_index, rule.head
                            )));
                    }
                    let occurrence_count = plan
                        .rules_by_scc
                        .iter()
                        .flatten()
                        .filter(|candidate| candidate.head == expected_head)
                        .count();
                    if occurrence_count != 1 {
                        return Err(XlogError::Execution(format!(
                                "compiler-generated query head {expected_head} must have exactly one compiled rule, found {occurrence_count}"
                            )));
                    }
                    heads.insert(expected_head);
                }
                Ok(heads)
            }
            _ => Ok((0..self.program.queries.len())
                .map(|index| format!("__xlog_query_{index}"))
                .collect()),
        }
    }

    fn reject_compiler_generated_query_relation_names<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
        relation_source: &str,
    ) -> Result<()> {
        let generated_query_heads = self.compiler_generated_query_heads()?;
        if let Some(name) = names
            .into_iter()
            .find(|name| generated_query_heads.contains(*name))
        {
            return Err(XlogError::Execution(format!(
                "{relation_source} relation {name} collides with generated query head"
            )));
        }
        Ok(())
    }

    fn evaluate_ordinary_with_resident_mode(
        &self,
        provider: Arc<CudaKernelProvider>,
        inputs: HashMap<String, CudaBuffer>,
        runtime_config: RuntimeConfig,
        mode: ResidentSelectionMode,
    ) -> Result<LogicEvalResult> {
        let profiling = runtime_config.profile;
        let mut latency_diagnostic =
            resident_latency_diagnostics_enabled()?.then(ResidentLatencyDiagnostic::new);
        let total_started = latency_diagnostic
            .as_ref()
            .map(|_| std::time::Instant::now());
        let certificate_input_started = latency_diagnostic
            .as_ref()
            .map(|_| std::time::Instant::now());
        let ordinary_plan = self.ordinary_plan("resident route certification")?;
        if self.program.queries.is_empty() {
            return self.evaluate_existing_gpu_after_resident_decline(
                provider,
                inputs,
                runtime_config,
                ordinary_plan,
                mode,
                ResidentGraphDeclineReason::FullStoreRequested,
            );
        }
        let certificate_initialization_started = latency_diagnostic
            .as_ref()
            .map(|_| std::time::Instant::now());
        let certification = if latency_diagnostic.is_some() {
            self.resident_certified_plan_with_outcome_for_plan(ordinary_plan)
        } else {
            self.resident_certified_plan_for_plan(ordinary_plan)
                .map(|certified| (certified, false, false))
        };
        let (certified_plan, certificate_cache_was_warm, certificate_initialized_here) =
            match certification {
                Ok(outcome) => outcome,
                Err(error) => {
                    return self.evaluate_existing_gpu_after_resident_decline(
                        provider,
                        inputs,
                        runtime_config,
                        ordinary_plan,
                        mode,
                        ResidentGraphDeclineReason::WorkspaceUnbounded {
                            detail: error.to_string(),
                        },
                    )
                }
            };
        let certificate = certified_plan.certificate();
        if !certificate.is_supported() {
            let reason = certificate.declines().first().cloned().unwrap_or_else(|| {
                ResidentGraphDeclineReason::WorkspaceUnbounded {
                    detail: "route inspection did not produce a resident certificate".into(),
                }
            });
            return self.evaluate_existing_gpu_after_resident_decline(
                provider,
                inputs,
                runtime_config,
                ordinary_plan,
                mode,
                reason,
            );
        }
        if let Some(diagnostic) = latency_diagnostic.as_mut() {
            let elapsed_ns = resident_latency_elapsed_ns(certificate_initialization_started);
            diagnostic.certificate_cache_was_warm = certificate_cache_was_warm;
            diagnostic.certificate_initialized_here = certificate_initialized_here;
            if certificate_initialized_here {
                diagnostic.certificate_initialization_ns = elapsed_ns;
            } else {
                diagnostic.certificate_cache_access_ns = elapsed_ns;
            }
        }
        let input_setup_started = latency_diagnostic
            .as_ref()
            .map(|_| std::time::Instant::now());

        for (name, buffer) in &inputs {
            let expected_schema = self.schemas.get(name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Input relation {name} not declared in program schemas"
                ))
            })?;
            ensure_schema_type_compatible(expected_schema, buffer.schema()).map_err(|error| {
                XlogError::Execution(format!("Input relation {name} schema mismatch: {error}"))
            })?;
        }

        if let Some(relation) = inputs.iter().find_map(|(name, buffer)| {
            (!Self::resident_input_is_local(&provider, buffer)).then(|| name.clone())
        }) {
            return self.evaluate_existing_gpu_after_resident_decline(
                provider,
                inputs,
                runtime_config,
                ordinary_plan,
                mode,
                ResidentGraphDeclineReason::ImportedInputUnsupported { relation },
            );
        }

        for (name, buffer) in &inputs {
            if !buffer.canonical_full_row_set_certified() {
                provider
                    .validated_logical_row_count(buffer)
                    .map_err(|error| {
                        XlogError::Execution(format!(
                            "Input relation {name} has invalid logical row metadata: {error}"
                        ))
                    })?;
            }
        }

        let runtime = Arc::clone(provider.memory().runtime().ok_or_else(|| {
            XlogError::Execution(
                "internal invariant violated: CUDA provider has no owned runtime".into(),
            )
        })?);
        if !Arc::ptr_eq(provider.device(), provider.memory().device())
            || !Arc::ptr_eq(provider.device(), runtime.device())
            || !runtime.supports_block_use_tracking()
        {
            return Err(XlogError::Execution(
                "internal invariant violated: CUDA provider runtime ownership graph is inconsistent"
                    .into(),
            ));
        }
        let resident_provider = provider;
        if let Some(diagnostic) = latency_diagnostic.as_mut() {
            diagnostic.runtime_bytes[0] = runtime.bytes_outstanding();
            diagnostic.manager_bytes[0] = resident_provider.memory().allocated_bytes();
        }

        let resident_inputs = inputs;

        let mut canonical_replacements = HashMap::new();
        let canonicalization = resident_inputs.iter().try_for_each(|(name, buffer)| {
            let expected_schema = self.schemas.get(name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Input relation {name} not declared in program schemas"
                ))
            })?;
            ensure_schema_type_compatible(expected_schema, buffer.schema()).map_err(|error| {
                XlogError::Execution(format!("Input relation {name} schema mismatch: {error}"))
            })?;
            if buffer.schema() == expected_schema && buffer.canonical_full_row_set_certified() {
                return Ok(());
            }
            let mut normalized = None;
            let canonical_source = if buffer.schema() == expected_schema {
                buffer
            } else {
                let mut clone = resident_provider.clone_buffer(buffer)?;
                clone.set_schema(expected_schema.clone());
                normalized.insert(clone)
            };
            let canonical = resident_provider.union_many_gpu(&[canonical_source])?;
            if !canonical.canonical_full_row_set_certified() {
                return Err(XlogError::Execution(format!(
                    "resident input {name} did not acquire a full-row set proof"
                )));
            }
            canonical_replacements.insert(name.clone(), canonical);
            Ok(())
        });
        if let Err(error) = canonicalization {
            drop(canonical_replacements);
            resident_provider.device().synchronize().map_err(|cleanup| {
                    XlogError::Kernel(format!(
                        "resident input canonicalization failed ({error}); cleanup synchronization failed: {cleanup}"
                    ))
                })?;
            runtime.reap_pending().map_err(|cleanup| {
                    XlogError::Kernel(format!(
                        "resident input canonicalization failed ({error}); cleanup reap failed: {cleanup}"
                    ))
                })?;
            return self.evaluate_existing_gpu_after_resident_decline(
                resident_provider,
                resident_inputs,
                runtime_config,
                ordinary_plan,
                mode,
                ResidentGraphDeclineReason::WorkspaceUnbounded {
                    detail: format!("input full-row canonicalization failed: {error}"),
                },
            );
        }
        let mut resident_inputs = resident_inputs
            .into_iter()
            .map(|(name, buffer)| {
                let canonical = canonical_replacements.remove(&name).unwrap_or(buffer);
                (name, canonical)
            })
            .collect::<HashMap<_, _>>();
        let mut input_shape = resident_inputs
            .iter()
            .map(|(name, buffer)| (name.clone(), buffer.schema().clone(), buffer.num_rows()))
            .collect::<Vec<_>>();
        input_shape.sort_by(|left, right| left.0.cmp(&right.0));
        // Replacing a merged source would discard its authored rows, and its
        // union can change size even when the caller supplies the same shape.
        // The iteration limit is also fixed at capture time.
        let reusable_source_shape = runtime_config.max_iterations
            == RuntimeConfig::default().max_iterations
            && self.resident_inputs_disjoint_from_facts(&input_shape);

        if let Some(diagnostic) = latency_diagnostic.as_mut() {
            diagnostic.input_setup_ns = resident_latency_elapsed_ns(input_setup_started);
            diagnostic.certificate_input_ns =
                resident_latency_elapsed_ns(certificate_input_started);
            diagnostic.runtime_bytes[1] = runtime.bytes_outstanding();
            diagnostic.manager_bytes[1] = resident_provider.memory().allocated_bytes();
        }
        let prepare_started = latency_diagnostic
            .as_ref()
            .map(|_| std::time::Instant::now());
        let prepare_options = latency_diagnostic
            .as_ref()
            .map(|diagnostic| {
                ResidentGraphPrepareOptions::default()
                    .with_latency_diagnostic_sample(diagnostic.sample)
            })
            .unwrap_or_default();
        let cached = if reusable_source_shape {
            self.reusable_state_identity
                .take_resident_evaluation_owner(&resident_provider, &input_shape, profiling)?
        } else {
            None
        };
        let (mut executor, mut prepared) = if let Some(mut owner) = cached {
            // The cache owns these inputs exclusively. Its launch recorder also
            // retains the allocations, so copy-on-write would change graph addresses.
            // Re-insertion resets the entry version. Resident replay checks the
            // store epoch and refreshes source snapshots before launch.
            let store = owner.executor.store_mut();
            for (name, input) in resident_inputs {
                let mut target = store.remove(&name).ok_or_else(|| {
                    XlogError::Execution(format!(
                        "resident source {name} disappeared before in-place replacement"
                    ))
                })?;
                resident_provider.overwrite_resident_source(&mut target, &input)?;
                store.put_owned(name, target);
            }
            owner
                .prepared
                .refresh_source_set_snapshots(&owner.executor)
                .map_err(Self::resident_execution_error)?;
            (owner.executor, owner.prepared)
        } else {
            // A canonical set may still share columns or just the device count
            // with its caller. Copy-on-write during replay would move the
            // addresses bound by the graph. Detach once, before capture.
            if reusable_source_shape {
                for input in resident_inputs
                    .values_mut()
                    .filter(|input| input.has_shared_storage())
                {
                    *input = resident_provider.clone_buffer(input)?;
                }
            }
            let mut executor = self.prepare_resident_executor_with_config(
                &resident_provider,
                resident_inputs,
                runtime_config,
                ordinary_plan,
            )?;
            let prepared = match executor
                .prepare_certified_resident_graph(certified_plan.as_ref(), prepare_options)
            {
                Ok(prepared) => prepared,
                Err(ResidentGraphExecutionError::Declined(reason)) => {
                    runtime
                        .reap_pending()
                        .map_err(|error| XlogError::Kernel(error.to_string()))?;
                    return match mode {
                        ResidentSelectionMode::Auto => {
                            executor.execute_plan(ordinary_plan)?;
                            let mut result = self.finish_ordinary_evaluation(
                                &resident_provider,
                                executor,
                                profiling,
                                None,
                                None,
                            )?;
                            if let Some(stats) = result.stats.as_mut() {
                                stats.resident_graph =
                                    Some(ResidentGraphExecutionStats::declined(reason));
                            }
                            Ok(result)
                        }
                        ResidentSelectionMode::Require => Err(XlogError::Execution(format!(
                            "resident conditional-graph execution was required but declined: {reason:?}"
                        ))),
                        ResidentSelectionMode::Disabled => unreachable!(
                            "disabled resident selection does not call the resident evaluator"
                        ),
                    };
                }
                Err(error) => return Err(Self::resident_execution_error(error)),
            };
            (executor, prepared)
        };
        if let Some(diagnostic) = latency_diagnostic.as_mut() {
            diagnostic.prepare_capture_allocation_ns = resident_latency_elapsed_ns(prepare_started);
            diagnostic.runtime_bytes[2] = runtime.bytes_outstanding();
            diagnostic.manager_bytes[2] = resident_provider.memory().allocated_bytes();
        }
        let prepare_diagnostic = prepared.take_prepare_diagnostic();

        let transfer_scope = resident_provider.begin_resident_host_transfer_scope();

        let launch_started = latency_diagnostic
            .as_ref()
            .map(|_| std::time::Instant::now());
        let in_flight = prepared
            .launch(&executor)
            .map_err(Self::resident_execution_error)?;
        if let Some(diagnostic) = latency_diagnostic.as_mut() {
            diagnostic.launch_submission_ns = resident_latency_elapsed_ns(launch_started);
            diagnostic.runtime_bytes[3] = runtime.bytes_outstanding();
            diagnostic.manager_bytes[3] = resident_provider.memory().allocated_bytes();
        }
        let sync_started = latency_diagnostic
            .as_ref()
            .map(|_| std::time::Instant::now());
        let synchronized = in_flight
            .synchronize_core()
            .map_err(Self::resident_execution_error)?;
        if let Some(diagnostic) = latency_diagnostic.as_mut() {
            diagnostic.sync_wall_ns = resident_latency_elapsed_ns(sync_started);
            diagnostic.runtime_bytes[4] = runtime.bytes_outstanding();
            diagnostic.manager_bytes[4] = resident_provider.memory().allocated_bytes();
        }

        let core_snapshot = transfer_scope.snapshot();
        let core_transfers = ResidentGraphCoreTransferStats {
            tracked_htod_calls: core_snapshot.tracked_htod_calls,
            tracked_htod_bytes: core_snapshot.tracked_htod_bytes,
            tracked_dtoh_calls: core_snapshot.tracked_dtoh_calls,
            tracked_dtoh_bytes: core_snapshot.tracked_dtoh_bytes,
            provider_dtoh_calls: core_snapshot.provider_dtoh_calls,
            untracked_metadata_dtoh_calls: core_snapshot.untracked_metadata_dtoh_calls,
        };
        if core_transfers.tracked_htod_calls != 0
            || core_transfers.tracked_htod_bytes != 0
            || core_transfers.tracked_dtoh_calls != 0
            || core_transfers.tracked_dtoh_bytes != 0
            || core_transfers.provider_dtoh_calls != 0
            || core_transfers.untracked_metadata_dtoh_calls != 0
            || core_snapshot.final_dtoh_calls != 0
            || core_snapshot.final_dtoh_bytes != 0
            || core_snapshot.final_pinned_receipts != 0
        {
            return Err(XlogError::Execution(
                "resident conditional-graph core performed a host transfer".into(),
            ));
        }
        // The successful launch and one successful completion wait above are
        // owned by this invocation. Provider-wide telemetry also includes
        // concurrent callers and cannot establish these per-call counts.
        let graph_launches = 1;
        let terminal_synchronizations = 1;
        let host_iterations = 0;
        let host_allocations = 0;
        let host_status_injections = 0;
        let deterministic_d2h_violations = core_snapshot.deterministic_dtoh_violations;
        if deterministic_d2h_violations != 0 {
            return Err(XlogError::Execution(format!(
                "resident conditional-graph core attempted {deterministic_d2h_violations} forbidden device-to-host transfers"
            )));
        }

        let observation_started = latency_diagnostic
            .as_ref()
            .map(|_| std::time::Instant::now());
        let observed = synchronized
            .observe_final_receipt()
            .map_err(Self::resident_execution_error)?;
        if let Some(diagnostic) = latency_diagnostic.as_mut() {
            let observation_ns = resident_latency_elapsed_ns(observation_started);
            let phase = observed.phase_timings().ok_or_else(|| {
                XlogError::Execution(
                    "resident latency diagnostics missing final-observation timings".into(),
                )
            })?;
            diagnostic.receipt_d2h_ns = phase.receipt_d2h_ns;
            diagnostic.receipt_decode_schema_staging_ns = phase.decode_schema_staging_ns;
            diagnostic.owner_teardown_residual_ns = observation_ns
                .saturating_sub(phase.receipt_d2h_ns)
                .saturating_sub(phase.decode_schema_staging_ns);
            diagnostic.staged_outputs = observed.staged_output_count();
            diagnostic.relation_registrations = observed.relation_registration_count();
            diagnostic.runtime_bytes[5] = runtime.bytes_outstanding();
            diagnostic.manager_bytes[5] = resident_provider.memory().allocated_bytes();
        }
        let encoded_len = u64::try_from(observed.encoded_len())
            .map_err(|_| XlogError::Execution("resident receipt byte length exceeds u64".into()))?;
        let device_elapsed_ns = observed.device_elapsed_ns();
        let device_scan_invocations = observed.device_scan_invocations();
        let device_filter_invocations = observed.device_filter_invocations();
        let semantic_scan_invocations = observed.semantic_scan_invocations();
        let semantic_filter_invocations = observed.semantic_filter_invocations();
        let staged_store_mutations = observed.staged_output_count();
        let iterations = observed.iterations();
        let final_after = transfer_scope.snapshot();
        let final_observation = ResidentGraphFinalObservationStats {
            dtoh_calls: final_after.final_dtoh_calls,
            dtoh_bytes: final_after.final_dtoh_bytes,
            pinned_receipts: final_after.final_pinned_receipts,
        };
        if final_observation.dtoh_calls != 1
            || final_observation.dtoh_bytes != encoded_len
            || final_observation.pinned_receipts != 1
        {
            return Err(XlogError::Execution(format!(
                    "resident final observation invariant failed: calls={}, bytes={}, pinned={} expected_bytes={encoded_len}",
                    final_observation.dtoh_calls,
                    final_observation.dtoh_bytes,
                    final_observation.pinned_receipts,
                )));
        }
        if let Some(diagnostic) = latency_diagnostic.as_mut() {
            diagnostic.device_event_ns = device_elapsed_ns;
        }
        let commit_started = latency_diagnostic
            .as_ref()
            .map(|_| std::time::Instant::now());
        let prepared = if reusable_source_shape {
            Some(
                observed
                    .commit_for_reuse(&mut executor)
                    .map_err(Self::resident_execution_error)?,
            )
        } else {
            observed
                .commit(&mut executor)
                .map_err(Self::resident_execution_error)?;
            None
        };
        if let Some(diagnostic) = latency_diagnostic.as_mut() {
            diagnostic.commit_ns = resident_latency_elapsed_ns(commit_started);
            diagnostic.runtime_bytes[6] = runtime.bytes_outstanding();
            diagnostic.manager_bytes[6] = resident_provider.memory().allocated_bytes();
        }

        let telemetry_started = latency_diagnostic
            .as_ref()
            .map(|_| std::time::Instant::now());
        let timed_scan_filter_invocations = device_scan_invocations
            .checked_add(device_filter_invocations)
            .ok_or_else(|| {
                XlogError::Execution("resident device invocation count overflow".into())
            })?;
        let telemetry = ResidentGraphExecutionStats {
            selection: ResidentGraphSelectionKind::ResidentConditionalGraph,
            decline: None,
            conditional_graph_launches: graph_launches,
            terminal_synchronizations,
            host_iterations,
            host_allocations,
            host_status_injections,
            deterministic_d2h_violations,
            host_dispatched_scan_ops: 0,
            host_dispatched_filter_ops: 0,
            device_scan_invocations,
            device_filter_invocations,
            semantic_scan_invocations,
            semantic_filter_invocations,
            staged_store_mutations,
            deferred_profile: ResidentGraphDeferredProfile {
                timed_scan_filter_invocations,
                device_elapsed_ns,
                final_sync_misattributed_ns: 0,
            },
            core_transfers,
            final_observation,
        };
        if let Some(diagnostic) = latency_diagnostic.as_mut() {
            diagnostic.result_stats_construction_ns =
                resident_latency_elapsed_ns(telemetry_started);
        }
        let completed_profile = Some(ResidentCompletedProfile {
            telemetry,
            iterations,
        });
        let result = if let Some(mut prepared) = prepared {
            let result = self.collect_ordinary_evaluation(
                &resident_provider,
                &mut executor,
                profiling,
                completed_profile,
                true,
                latency_diagnostic.as_mut(),
            )?;
            prepared
                .restore_outputs(&mut executor)
                .map_err(Self::resident_execution_error)?;
            self.reusable_state_identity
                .retain_resident_evaluation_owner(ResidentEvaluationOwner {
                    provider: Arc::clone(&resident_provider),
                    input_shape,
                    profiling,
                    executor,
                    prepared,
                })?;
            result
        } else {
            self.finish_ordinary_evaluation(
                &resident_provider,
                executor,
                profiling,
                completed_profile,
                latency_diagnostic.as_mut(),
            )?
        };
        if let Some(diagnostic) = latency_diagnostic.as_mut() {
            diagnostic.runtime_bytes[7] = runtime.bytes_outstanding();
            diagnostic.manager_bytes[7] = resident_provider.memory().allocated_bytes();
        }
        let diagnostic_lines = if latency_diagnostic.is_some() {
            let total_ns = resident_latency_elapsed_ns(total_started);
            finalized_resident_latency_diagnostic_lines(
                total_ns,
                latency_diagnostic.as_ref(),
                prepare_diagnostic
                    .map(|diagnostic| move || diagnostic.into_snapshot().format_line()),
                ResidentLatencyDiagnostic::format_line,
            )
        } else {
            None
        };
        if let Some(diagnostic_lines) = diagnostic_lines {
            for line in diagnostic_lines.into_iter().flatten() {
                eprintln!("{line}");
            }
        }
        Ok(result)
    }

    fn evaluate_existing_gpu_after_resident_decline(
        &self,
        provider: Arc<CudaKernelProvider>,
        inputs: HashMap<String, CudaBuffer>,
        runtime_config: RuntimeConfig,
        plan: &ExecutionPlan,
        mode: ResidentSelectionMode,
        reason: ResidentGraphDeclineReason,
    ) -> Result<LogicEvalResult> {
        let profiling = runtime_config.profile;
        match mode {
            ResidentSelectionMode::Require => Err(XlogError::Execution(format!(
                "resident conditional-graph execution was required but declined: {reason:?}"
            ))),
            ResidentSelectionMode::Auto | ResidentSelectionMode::Disabled => {
                let mut executor =
                    self.prepare_executor_with_config(&provider, inputs, runtime_config)?;
                executor.execute_plan(plan)?;
                let mut result =
                    self.finish_ordinary_evaluation(&provider, executor, profiling, None, None)?;
                if let Some(stats) = result.stats.as_mut() {
                    stats.resident_graph = Some(ResidentGraphExecutionStats::declined(reason));
                }
                Ok(result)
            }
        }
    }

    fn resident_input_is_local(provider: &CudaKernelProvider, buffer: &CudaBuffer) -> bool {
        let expected_manager = Arc::as_ptr(provider.memory()) as usize;
        buffer.num_rows_device().memory_manager_ptr_value() == expected_manager
            && buffer.columns().iter().all(|column| {
                matches!(
                    column,
                    CudaColumn::Owned(slice)
                        if slice.memory_manager_ptr_value() == expected_manager
                )
            })
    }

    fn resident_execution_error(error: ResidentGraphExecutionError) -> XlogError {
        XlogError::Execution(error.to_string())
    }

    fn finish_ordinary_evaluation(
        &self,
        provider: &Arc<CudaKernelProvider>,
        mut executor: Executor,
        profiling: bool,
        resident_profile: Option<ResidentCompletedProfile>,
        mut latency_diagnostic: Option<&mut ResidentLatencyDiagnostic>,
    ) -> Result<LogicEvalResult> {
        let result = self.collect_ordinary_evaluation(
            provider,
            &mut executor,
            profiling,
            resident_profile,
            false,
            latency_diagnostic.as_deref_mut(),
        )?;
        let executor_drop_started = latency_diagnostic
            .as_ref()
            .map(|_| std::time::Instant::now());
        drop(executor);
        if let Some(diagnostic) = latency_diagnostic.as_mut() {
            diagnostic.executor_store_teardown_ns =
                resident_latency_elapsed_ns(executor_drop_started);
        }
        Ok(result)
    }

    fn collect_ordinary_evaluation(
        &self,
        provider: &Arc<CudaKernelProvider>,
        executor: &mut Executor,
        profiling: bool,
        resident_profile: Option<ResidentCompletedProfile>,
        retain_query_owners: bool,
        mut latency_diagnostic: Option<&mut ResidentLatencyDiagnostic>,
    ) -> Result<LogicEvalResult> {
        let result_started = latency_diagnostic
            .as_ref()
            .map(|_| std::time::Instant::now());
        self.enforce_constraints(provider, executor)?;

        let mut queries = Vec::with_capacity(self.program.queries.len());
        for (index, query) in self.program.queries.iter().enumerate() {
            let internal_relation_name = format!("__xlog_query_{index}");
            let missing_query = || {
                XlogError::Execution(format!(
                    "Missing query result relation {internal_relation_name} (compiler bug?)"
                ))
            };
            let buffer = if retain_query_owners {
                provider.clone_buffer(
                    executor
                        .store()
                        .get(&internal_relation_name)
                        .ok_or_else(missing_query)?,
                )?
            } else {
                executor
                    .store_mut()
                    .remove(&internal_relation_name)
                    .ok_or_else(missing_query)?
            };
            queries.push(self.logic_query_result(
                provider.as_ref(),
                index,
                query,
                internal_relation_name,
                buffer,
            )?);
        }

        let mut stats = if profiling {
            let total_output_rows =
                total_logical_rows(provider.as_ref(), queries.iter().map(|query| &query.buffer))?;
            Some(executor.execution_stats(total_output_rows))
        } else {
            None
        };
        if let (Some(stats), Some(profile)) = (stats.as_mut(), resident_profile) {
            let scan_count =
                usize::try_from(profile.telemetry.device_scan_invocations).map_err(|_| {
                    XlogError::Execution("resident scan profile count exceeds usize".into())
                })?;
            let filter_count = usize::try_from(profile.telemetry.device_filter_invocations)
                .map_err(|_| {
                    XlogError::Execution("resident filter profile count exceeds usize".into())
                })?;
            let (num_rules, is_recursive) = match &self.plan {
                LogicExecutionPlan::Ordinary(plan) => (
                    plan.rules_by_scc.iter().map(Vec::len).sum(),
                    plan.sccs.iter().any(|scc| scc.is_recursive),
                ),
                _ => (0, false),
            };
            let mut stratum = StratumStats::new(0, num_rules, is_recursive);
            stratum.iterations = profile.iterations as usize;
            stratum.duration_us = profile.telemetry.deferred_profile.device_elapsed_ns / 1_000;
            stratum.ops.reserve(scan_count.saturating_add(filter_count));
            stratum.ops.extend((0..scan_count).map(|_| OpStats {
                op_name: "scan".to_string(),
                ..OpStats::default()
            }));
            stratum.ops.extend((0..filter_count).map(|_| OpStats {
                op_name: "filter".to_string(),
                ..OpStats::default()
            }));
            stats.total_duration_us = stratum.duration_us;
            stats.strata = vec![stratum];
            stats.resident_graph = Some(profile.telemetry);
        }

        let result = LogicEvalResult { queries, stats };
        if let Some(diagnostic) = latency_diagnostic.as_mut() {
            diagnostic.result_stats_construction_ns = diagnostic
                .result_stats_construction_ns
                .saturating_add(resident_latency_elapsed_ns(result_started));
            diagnostic.remaining_store_relations_before_drop = executor.store().len();
        }
        Ok(result)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn prepare_resident_executor(
        &self,
        provider: &Arc<CudaKernelProvider>,
        inputs: HashMap<String, CudaBuffer>,
        profiling: bool,
        plan: &ExecutionPlan,
    ) -> Result<Executor> {
        let mut config = RuntimeConfig::default();
        config.profile = profiling;
        self.prepare_resident_executor_with_config(provider, inputs, config, plan)
    }

    fn prepare_resident_executor_with_config(
        &self,
        provider: &Arc<CudaKernelProvider>,
        inputs: HashMap<String, CudaBuffer>,
        runtime_config: RuntimeConfig,
        plan: &ExecutionPlan,
    ) -> Result<Executor> {
        let derived_relations = plan
            .rules_by_scc
            .iter()
            .flatten()
            .map(|rule| rule.head.clone())
            .collect::<BTreeSet<_>>();
        self.prepare_executor_excluding_derived_placeholders(
            provider,
            inputs,
            runtime_config,
            Some(&derived_relations),
        )
    }

    fn prepare_executor_excluding_derived_placeholders(
        &self,
        provider: &Arc<CudaKernelProvider>,
        inputs: HashMap<String, CudaBuffer>,
        runtime_config: RuntimeConfig,
        derived_relations: Option<&BTreeSet<String>>,
    ) -> Result<Executor> {
        let profiling = runtime_config.profile;
        let mut executor = Executor::new_with_config(provider.clone(), runtime_config);
        executor.set_profiling(profiling);
        for (name, rel_id) in &self.rel_ids {
            executor.register_relation(*rel_id, name);
        }

        let fact_rows = self.fact_rows_by_relation();
        // Multi-row fact-only sources must be sorted and certified before
        // resident capture. Caller inputs still need a device union.
        let directly_loaded_fact_names = fact_rows
            .iter()
            .filter(|(name, rows)| {
                !inputs.contains_key(*name)
                    && (rows.len() == 1
                        || self
                            .schemas
                            .get(*name)
                            .is_some_and(Self::host_fact_rows_can_be_canonicalized))
            })
            .map(|(name, _)| name.clone())
            .collect::<BTreeSet<_>>();

        let mut empty_names = Vec::new();
        let mut empty_schemas = Vec::new();
        for (name, schema) in &self.schemas {
            let is_derived_placeholder = derived_relations.is_some_and(|set| set.contains(name))
                && !fact_rows.contains_key(name);
            if is_derived_placeholder
                || inputs.contains_key(name)
                || directly_loaded_fact_names.contains(name)
            {
                continue;
            }
            empty_names.push(name);
            empty_schemas.push(schema.clone());
        }
        for (name, buffer) in empty_names
            .into_iter()
            .zip(provider.create_empty_buffers(&empty_schemas)?)
        {
            executor.store_mut().put(name, buffer);
        }

        for (name, buffer) in inputs {
            let schema = self.schemas.get(&name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Input relation {} not declared in program schemas",
                    name
                ))
            })?;
            ensure_schema_type_compatible(schema, buffer.schema()).map_err(|e| {
                XlogError::Execution(format!("Input relation {} schema mismatch: {}", name, e))
            })?;
            executor.store_mut().put(&name, buffer);
        }

        self.load_grouped_facts_into_store(
            provider,
            executor.store_mut(),
            fact_rows,
            &directly_loaded_fact_names,
        )?;
        Ok(executor)
    }

    fn executor_from_materialized_store_shallow(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &RelationStore,
        profiling: bool,
    ) -> Result<Executor> {
        let mut config = RuntimeConfig::default();
        config.profile = profiling;
        self.executor_from_materialized_store_with_mode(provider, relation_store, config, true)
    }

    fn executor_from_materialized_store_shallow_with_config(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &RelationStore,
        runtime_config: RuntimeConfig,
    ) -> Result<Executor> {
        self.executor_from_materialized_store_with_mode(
            provider,
            relation_store,
            runtime_config,
            true,
        )
    }

    fn executor_from_materialized_store_with_config(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &RelationStore,
        runtime_config: RuntimeConfig,
    ) -> Result<Executor> {
        self.executor_from_materialized_store_with_mode(
            provider,
            relation_store,
            runtime_config,
            false,
        )
    }

    fn executor_from_materialized_store_with_mode(
        &self,
        provider: Arc<CudaKernelProvider>,
        relation_store: &RelationStore,
        runtime_config: RuntimeConfig,
        retain_shallow: bool,
    ) -> Result<Executor> {
        let profiling = runtime_config.profile;
        let mut executor = Executor::new_with_config(provider.clone(), runtime_config);
        executor.set_profiling(profiling);
        for (name, rel_id) in &self.rel_ids {
            executor.register_relation(*rel_id, name);
        }

        for (name, schema) in &self.schemas {
            executor
                .store_mut()
                .put(name, provider.create_empty_buffer(schema.clone())?);
        }

        for name in relation_store.names() {
            let buffer = relation_store.get(name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Persistent relation {} disappeared during evaluation",
                    name
                ))
            })?;
            let schema = self.schemas.get(name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Persistent relation {} not declared in program schemas",
                    name
                ))
            })?;
            ensure_schema_type_compatible(schema, buffer.schema()).map_err(|e| {
                XlogError::Execution(format!(
                    "Persistent relation {} schema mismatch: {}",
                    name, e
                ))
            })?;
            let prepared = if retain_shallow {
                provider.retain_buffer_shallow(buffer)?
            } else {
                provider.clone_buffer(buffer)?
            };
            executor.store_mut().put(name, prepared);
        }

        Ok(executor)
    }

    #[cfg(test)]
    fn resident_certified_plan(&self) -> Result<Arc<ResidentGraphCertifiedPlan>> {
        let plan = self.ordinary_plan("resident route certification")?;
        self.resident_certified_plan_for_plan(plan)
    }

    #[cfg(test)]
    fn resident_certified_plan_with_outcome(
        &self,
    ) -> Result<(Arc<ResidentGraphCertifiedPlan>, bool, bool)> {
        let plan = self.ordinary_plan("resident route certification")?;
        self.resident_certified_plan_with_outcome_for_plan(plan)
    }

    fn resident_certified_plan_with_outcome_for_plan(
        &self,
        plan: &ExecutionPlan,
    ) -> Result<(Arc<ResidentGraphCertifiedPlan>, bool, bool)> {
        self.reusable_state_identity
            .get_or_init_resident_certification_with_outcome(|| self.inspect_resident_plan(plan))
    }

    fn resident_certified_plan_for_plan(
        &self,
        plan: &ExecutionPlan,
    ) -> Result<Arc<ResidentGraphCertifiedPlan>> {
        self.reusable_state_identity
            .get_or_init_resident_certification(|| self.inspect_resident_plan(plan))
    }

    fn inspect_resident_plan(&self, plan: &ExecutionPlan) -> Result<ResidentGraphCertifiedPlan> {
        let resident_plan = self.resident_dependency_closed_plan(plan);
        let catalog = ResidentGraphSchemaCatalog::from_named_schemas(
            self.rel_ids.iter().filter_map(|(name, relation)| {
                self.schemas
                    .get(name)
                    .cloned()
                    .map(|schema| (name.clone(), *relation, schema))
            }),
        );
        ResidentGraphCertifiedPlan::inspect(Arc::new(resident_plan), &catalog)
    }

    fn inspect_resident_plan_with_allocation_owner(
        &self,
        plan: &ExecutionPlan,
        scope: &mut CompilationAllocationScope<'_>,
    ) -> Result<ResidentGraphCertifiedPlan> {
        let mut owned = scope.child_scope();
        owned.prepare_owner()?;
        let result = (|| {
            owned.acquire(
                (std::mem::size_of::<ResidentGraphCertifiedPlan>()
                    + 2 * std::mem::size_of::<usize>()) as u64,
            )?;
            owned.acquire(
                (std::mem::size_of::<ExecutionPlan>() + 2 * std::mem::size_of::<usize>()) as u64,
            )?;
            let resident_plan =
                self.resident_dependency_closed_plan_core(plan, &mut Some(&mut owned))?;
            let catalog =
                ResidentGraphSchemaCatalog::from_named_schema_references_with_allocation_owner(
                    self.rel_ids.iter().filter_map(|(name, relation)| {
                        self.schemas
                            .get(name)
                            .map(|schema| (name.as_str(), *relation, schema))
                    }),
                    &mut owned,
                )?;
            Ok((Arc::new(resident_plan), catalog))
        })();
        let (resident_plan, catalog) = match result {
            Ok(value) => value,
            Err(error) => return Err(owned.into_failure(error)),
        };
        let owner = owned.into_owner()?;
        ResidentGraphCertifiedPlan::inspect_with_allocation_owner(
            resident_plan,
            &catalog,
            scope,
            owner,
        )
    }

    fn resident_dependency_closed_plan(&self, plan: &ExecutionPlan) -> ExecutionPlan {
        self.resident_dependency_closed_plan_core(plan, &mut None)
            .expect("ordinary dependency closure has no allocation callback")
    }

    fn resident_dependency_closed_plan_core(
        &self,
        plan: &ExecutionPlan,
        scope: &mut Option<&mut CompilationAllocationScope<'_>>,
    ) -> Result<ExecutionPlan> {
        match self.try_resident_dependency_closed_plan_core(plan, scope)? {
            Some(plan) => Ok(plan),
            None => {
                if scope.is_some() {
                    acquire_compilation(scope, plan.owned_allocation_bytes()?)?;
                }
                Ok(plan.clone())
            }
        }
    }

    fn try_resident_dependency_closed_plan(&self, plan: &ExecutionPlan) -> Option<ExecutionPlan> {
        self.try_resident_dependency_closed_plan_core(plan, &mut None)
            .expect("ordinary dependency closure has no allocation callback")
    }

    fn try_resident_dependency_closed_plan_core(
        &self,
        plan: &ExecutionPlan,
        scope: &mut Option<&mut CompilationAllocationScope<'_>>,
    ) -> Result<Option<ExecutionPlan>> {
        let scratch = compile_temporary(scope, |scratch_scope| {
            let mut failure = None;
            macro_rules! allocation {
                ($result:expr) => {
                    if let Err(error) = $result {
                        failure = Some(error);
                        return None;
                    }
                };
            }
            macro_rules! allocation_value {
                ($result:expr) => {
                    match $result {
                        Ok(value) => value,
                        Err(error) => {
                            failure = Some(error);
                            return None;
                        }
                    }
                };
            }
            let value = (|| -> Option<_> {
                if self.program.queries.is_empty()
                    || plan.generated_query_rules.len() != self.program.queries.len()
                {
                    return None;
                }

                let count = allocation_value!(plan
                    .generated_query_rules
                    .len()
                    .checked_add(self.program.constraints.len())
                    .ok_or_else(|| compilation_allocation_overflow("resident dependency roots")));
                allocation!(acquire_compilation_vector::<usize>(scratch_scope, count));
                let mut roots = Vec::with_capacity(count);
                allocation!(acquire_compilation(
                    scratch_scope,
                    allocation_value!(xlog_core::hash_allocation_bytes::<String, ()>(
                        roots.capacity()
                    ))
                ));
                let mut root_heads = std::collections::HashSet::with_capacity(roots.capacity());
                allocation!(acquire_compilation_vector::<bool>(
                    scratch_scope,
                    self.program.queries.len()
                ));
                let mut seen_queries = vec![false; self.program.queries.len()];
                for query in &plan.generated_query_rules {
                    allocation!(acquire_compilation_text(
                        scratch_scope,
                        format_args!("__xlog_query_{}", query.query_index)
                    ));
                    let expected_head = format!("__xlog_query_{}", query.query_index);
                    let rule = plan
                        .rules_by_scc
                        .get(query.scc_index)?
                        .get(query.rule_index)?;
                    let seen = seen_queries.get_mut(query.query_index)?;
                    if *seen || rule.head != expected_head {
                        return None;
                    }
                    let occurrences = plan
                        .rules_by_scc
                        .iter()
                        .flatten()
                        .filter(|candidate| candidate.head == expected_head)
                        .count();
                    if occurrences != 1 {
                        return None;
                    }
                    *seen = true;
                    roots.push(query.scc_index);
                    if !root_heads.insert(expected_head) {
                        return None;
                    }
                }
                if seen_queries.iter().any(|seen| !seen) {
                    return None;
                }

                for constraint_index in 0..self.program.constraints.len() {
                    allocation!(acquire_compilation_text(
                        scratch_scope,
                        format_args!("__xlog_constraint_{constraint_index}")
                    ));
                    let expected_head = format!("__xlog_constraint_{constraint_index}");
                    let positions = allocation_value!(compile_temporary(scratch_scope, |scope| {
                        let count = plan
                            .rules_by_scc
                            .iter()
                            .flatten()
                            .filter(|rule| rule.head == expected_head)
                            .count();
                        acquire_compilation_vector::<usize>(scope, count)?;
                        Ok(plan
                            .rules_by_scc
                            .iter()
                            .enumerate()
                            .flat_map(|(scc_index, rules)| {
                                rules
                                    .iter()
                                    .filter(|rule| rule.head == expected_head)
                                    .map(move |_| scc_index)
                            })
                            .collect::<Vec<_>>())
                    }));
                    let [scc_index] = positions.value.as_slice() else {
                        return None;
                    };
                    roots.push(*scc_index);
                    if !root_heads.insert(expected_head) {
                        return None;
                    }
                }

                let mut defining_sccs = HashMap::new();
                for (scc_index, rules) in plan.rules_by_scc.iter().enumerate() {
                    for rule in rules {
                        let Some(relation) = self.rel_ids.get(&rule.head).copied() else {
                            if root_heads.contains(&rule.head) {
                                continue;
                            }
                            return None;
                        };
                        if !defining_sccs.contains_key(&relation)
                            && defining_sccs.len() == defining_sccs.capacity()
                        {
                            let count = allocation_value!(defining_sccs
                                .len()
                                .checked_add(1)
                                .ok_or_else(|| compilation_allocation_overflow(
                                    "resident defining relations"
                                )));
                            allocation!(acquire_compilation(
                                scratch_scope,
                                allocation_value!(
                                    xlog_core::hash_allocation_bytes::<RelId, usize>(count)
                                )
                            ));
                        }
                        match defining_sccs.insert(relation, scc_index) {
                            Some(previous) if previous != scc_index => return None,
                            _ => {}
                        }
                    }
                }

                Some((roots, defining_sccs, root_heads, seen_queries))
            })();
            match failure {
                Some(error) => Err(error),
                None => Ok(value),
            }
        })?;
        let Some((roots, defining_sccs, _, _)) = scratch.value.as_ref() else {
            return Ok(None);
        };
        match scope.as_deref_mut() {
            Some(scope) => {
                plan.dependency_closed_subplan_with_allocation_owner(roots, defining_sccs, scope)
            }
            None => Ok(plan.dependency_closed_subplan(roots, defining_sccs)),
        }
    }

    #[cfg(test)]
    fn resident_certification_initializations(&self) -> u64 {
        self.reusable_state_identity
            .resident_certification_initializations()
    }

    /// Evaluate the program with optional profiling
    ///
    /// # Arguments
    /// * `provider` - The CUDA kernel provider
    /// * `inputs` - Input relations
    /// * `profiling` - Whether to collect execution statistics
    pub fn evaluate_with_options(
        &self,
        provider: Arc<CudaKernelProvider>,
        inputs: HashMap<String, CudaBuffer>,
        profiling: bool,
    ) -> Result<LogicEvalResult> {
        let mut config = RuntimeConfig::default();
        config.profile = profiling;
        self.evaluate_with_config(provider, inputs, config)
    }

    /// Evaluate the program with an explicit [`RuntimeConfig`] (profiling,
    /// fixpoint iteration cap, tuple cardinality quotas, and wall-clock timeout).
    pub fn evaluate_with_config(
        &self,
        provider: Arc<CudaKernelProvider>,
        inputs: HashMap<String, CudaBuffer>,
        runtime_config: RuntimeConfig,
    ) -> Result<LogicEvalResult> {
        runtime_config.validate_execution_quotas()?;
        let profiling = runtime_config.profile;
        self.reject_compiler_generated_query_relation_names(
            inputs.keys().map(String::as_str),
            "caller input",
        )?;
        let resident_mode = ResidentSelectionMode::from_env()?;
        if matches!(&self.plan, LogicExecutionPlan::Ordinary(_)) && resident_mode.enabled() {
            if runtime_config.has_host_execution_quotas() {
                if resident_mode == ResidentSelectionMode::Require {
                    return Err(XlogError::Execution(
                        "resident conditional-graph execution was required, but host-enforced \
                         execution quotas require the host-checked GPU executor path"
                            .to_string(),
                    ));
                }
            } else {
                return self.evaluate_ordinary_with_resident_mode(
                    provider,
                    inputs,
                    runtime_config,
                    resident_mode,
                );
            }
        }
        let mut executor = self.prepare_executor_with_config(&provider, inputs, runtime_config)?;

        if let LogicExecutionPlan::EpistemicG91Compatibility(g91_plan) = &self.plan {
            let result = self
                .evaluate_g91_compatibility_gpu_program(provider, executor, g91_plan, profiling)?;
            return self.finish_nonordinary_resident_selection(result, resident_mode);
        }

        if let LogicExecutionPlan::EpistemicWfsGpu(wfs_plan) = &self.plan {
            let result = self.evaluate_wfs_gpu_program(provider, executor, wfs_plan, profiling)?;
            return self.finish_nonordinary_resident_selection(result, resident_mode);
        }

        let LogicExecutionPlan::Ordinary(plan) = &self.plan else {
            let result = self.evaluate_epistemic_with_executor(&provider, executor, profiling)?;
            return self.finish_nonordinary_resident_selection(result, resident_mode);
        };

        executor.execute_plan(plan)?;

        self.enforce_constraints(&provider, &executor)?;

        let mut queries: Vec<LogicQueryResult> = Vec::with_capacity(self.program.queries.len());
        for (i, query) in self.program.queries.iter().enumerate() {
            let internal_relation_name = format!("__xlog_query_{}", i);
            let buffer = executor
                .store_mut()
                .remove(&internal_relation_name)
                .ok_or_else(|| {
                    XlogError::Execution(format!(
                        "Missing query result relation {} (compiler bug?)",
                        internal_relation_name
                    ))
                })?;

            queries.push(self.logic_query_result(
                provider.as_ref(),
                i,
                query,
                internal_relation_name,
                buffer,
            )?);
        }

        let stats = if profiling {
            let total_output_rows =
                total_logical_rows(provider.as_ref(), queries.iter().map(|query| &query.buffer))?;
            let mut stats = executor.execution_stats(total_output_rows);
            if resident_mode.enabled() {
                stats.resident_graph = Some(ResidentGraphExecutionStats::declined(
                    ResidentGraphDeclineReason::WorkspaceUnbounded {
                        detail: "host-enforced execution quotas require host-checked GPU executor"
                            .into(),
                    },
                ));
            }
            Some(stats)
        } else {
            None
        };

        Ok(LogicEvalResult { queries, stats })
    }

    /// Build an executor seeded with declared schemas, caller inputs and program facts.
    ///
    /// Shared by ordinary evaluation and by the epistemic evidence handoff so both
    /// paths seed relations identically.
    fn prepare_executor(
        &self,
        provider: &Arc<CudaKernelProvider>,
        inputs: HashMap<String, CudaBuffer>,
        profiling: bool,
    ) -> Result<Executor> {
        let mut config = RuntimeConfig::default();
        config.profile = profiling;
        self.prepare_executor_with_config(provider, inputs, config)
    }

    fn prepare_executor_with_config(
        &self,
        provider: &Arc<CudaKernelProvider>,
        inputs: HashMap<String, CudaBuffer>,
        runtime_config: RuntimeConfig,
    ) -> Result<Executor> {
        self.prepare_executor_excluding_derived_placeholders(provider, inputs, runtime_config, None)
    }

    /// Execute an epistemic program and return its accepted GPU execution evidence.
    ///
    /// `evaluate` reduces the epistemic result to query rows and drops the accepted
    /// world-view evidence with it. The probabilistic production adapter needs that
    /// evidence itself, so this entry point keeps the raw execution result.
    ///
    /// Only single-component epistemic plans are supported: split, stratified and WFS
    /// plans produce several world views whose probabilistic conditioning contract is
    /// not settled yet, so they are rejected loudly rather than silently reduced.
    ///
    /// "Ordinary" here names a plan kind, not the source. An admissible recursive modal
    /// program (`reach(X, Z) :- reach(X, Y), know link(Y, Z).`) is lowered by the Case-A
    /// reduction to ordinary recursion: the world-view machinery is erased, so no
    /// accepted world view survives to hand over and the program is rejected here
    /// despite being full of `know`. The rejection names the `epistemic_provenance`
    /// reduction class so the message explains the lowering instead of reading as a
    /// misclassification.
    pub fn execute_epistemic_evidence(
        &self,
        provider: Arc<CudaKernelProvider>,
        inputs: HashMap<String, CudaBuffer>,
    ) -> Result<EpistemicGpuExecutionResult> {
        let LogicExecutionPlan::EpistemicSingle(executable) = &self.plan else {
            let reduction = self
                .epistemic_provenance
                .as_ref()
                .map(|provenance| provenance.reduction)
                .unwrap_or("none");
            return Err(XlogError::UnsupportedEpistemicConstruct {
                construct: "epistemic accepted-evidence handoff".to_string(),
                context: format!(
                    "execute_epistemic_evidence requires a single-component epistemic plan; \
                     ordinary, split, stratified, recursive G91-compatibility and WFS plans \
                     are not supported (epistemic_provenance reduction: {reduction}). A \
                     recursive modal program reduced to ordinary recursion \
                     (ordinary_recursive_modal_reduction) is rejected here by design: the \
                     reduction erases the world-view machinery, so no accepted world view \
                     survives to condition on"
                ),
            });
        };

        let mut executor = self.prepare_executor(&provider, inputs, false)?;
        let result = executor
            .execute_epistemic_gpu_execution(
                executable,
                capacities_for_epistemic_executable(executable)?,
            )
            .map_err(|error| self.present_epistemic_constraint_violation(error))?;
        result.require_runtime_dispatch_certification()?;
        Ok(result)
    }

    /// Compare query result relations between two stores using GPU set difference.
    pub fn relation_stores_query_equivalent(
        &self,
        provider: &CudaKernelProvider,
        left: &RelationStore,
        right: &RelationStore,
    ) -> Result<bool> {
        for idx in 0..self.program.queries.len() {
            let name = format!("__xlog_query_{}", idx);
            let Some(left_buffer) = left.get(&name) else {
                return Ok(false);
            };
            let Some(right_buffer) = right.get(&name) else {
                return Ok(false);
            };
            if !buffers_gpu_set_equivalent(provider, left_buffer, right_buffer)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn clone_relation_store(
        &self,
        provider: &Arc<CudaKernelProvider>,
        source: &RelationStore,
    ) -> Result<RelationStore> {
        let mut cloned = RelationStore::new(provider.clone());
        for name in source.names() {
            let buffer = source.get(name).ok_or_else(|| {
                XlogError::Execution(format!("Relation {} disappeared during clone", name))
            })?;
            cloned.put(name, provider.clone_buffer(buffer)?);
        }
        Ok(cloned)
    }

    fn clone_prepared_relation_snapshot(
        &self,
        provider: &Arc<CudaKernelProvider>,
        source: &RelationStore,
    ) -> Result<RelationStore> {
        let mut relation_names = source.names().collect::<Vec<_>>();
        relation_names.sort_unstable();
        let mut cloned = RelationStore::new(provider.clone());
        cloned.try_reserve_relations(relation_names.len())?;
        for name in relation_names {
            let buffer = source.get(name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Relation {name} disappeared while cloning prepared snapshot"
                ))
            })?;
            let context = format!("cloning prospective relation snapshot '{name}'");
            let cloned_buffer = provider
                .clone_buffer(buffer)
                .map_err(|error| relation_clone_error(context, error))?;
            cloned.put(name, cloned_buffer);
        }
        Ok(cloned)
    }

    fn total_query_rows(
        &self,
        provider: &CudaKernelProvider,
        store: &RelationStore,
    ) -> Result<u64> {
        (0..self.program.queries.len()).try_fold(0_u64, |total, index| {
            let relation_name = format!("__xlog_query_{index}");
            let buffer = store.get(&relation_name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Missing query result relation {relation_name} (compiler bug?)"
                ))
            })?;
            add_logical_row_count(provider, total, buffer)
        })
    }

    fn logic_result_from_store(
        &self,
        provider: &CudaKernelProvider,
        store: &RelationStore,
        stats: Option<ExecutionStats>,
    ) -> Result<LogicEvalResult> {
        let mut queries: Vec<LogicQueryResult> = Vec::with_capacity(self.program.queries.len());
        for (i, query) in self.program.queries.iter().enumerate() {
            let relation_name = format!("__xlog_query_{}", i);
            let buffer = store.get(&relation_name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Missing query result relation {} (compiler bug?)",
                    relation_name
                ))
            })?;

            queries.push(self.logic_query_result(
                provider,
                i,
                query,
                relation_name,
                provider.clone_buffer(buffer)?,
            )?);
        }

        Ok(LogicEvalResult { queries, stats })
    }

    fn logic_query_result(
        &self,
        provider: &CudaKernelProvider,
        query_index: usize,
        query: &Query,
        internal_relation_name: String,
        buffer: CudaBuffer,
    ) -> Result<LogicQueryResult> {
        let provenance = self.epistemic_provenance.as_ref();
        let surface_source_query = provenance.is_some_and(|value| value.surface_source_queries);
        let presentation_query = if surface_source_query {
            self.source_program
                .queries
                .get(query_index)
                .ok_or_else(|| {
                    XlogError::Execution(format!(
                        "missing authored metadata for query {query_index}"
                    ))
                })?
        } else {
            query
        };
        let columns = query_output_vars(presentation_query);
        let buffer = if columns.is_empty() {
            let row_count = provider.device_row_count(&buffer)?;
            let row_count = u32::try_from(row_count).map_err(|_| {
                XlogError::Execution(format!(
                    "query result row count {row_count} exceeds the GPU row-count range"
                ))
            })?;
            provider.create_zero_arity_buffer(Schema::new(Vec::new()), row_count)?
        } else {
            buffer
        };
        let relation_name = if surface_source_query {
            presentation_query.atom.predicate.clone()
        } else {
            internal_relation_name
        };

        Ok(LogicQueryResult {
            relation_name,
            sort_labels: columns.clone(),
            columns,
            buffer,
        })
    }

    fn arity_qualified_fact_predicates(&self) -> &BTreeSet<String> {
        self.fact_arity_qualifications.get_or_init(|| {
            if self.epistemic_provenance.is_some() {
                epistemic_extensional_multi_arity_predicates(&self.program)
            } else {
                predicate_arities(&self.program)
                    .into_iter()
                    .filter_map(|(predicate, arities)| (arities.len() > 1).then_some(predicate))
                    .collect()
            }
        })
    }

    fn named_facts(&self) -> impl Iterator<Item = (String, &[Term])> {
        let arity_qualified_predicates = self.arity_qualified_fact_predicates();
        self.program.facts().map(move |fact| {
            let predicate = fact.head.predicate.as_str();
            let relation = if arity_qualified_predicates.contains(predicate) {
                arity_qualified_name(predicate, fact.head.terms.len())
            } else {
                predicate.to_string()
            };
            (relation, fact.head.terms.as_slice())
        })
    }

    fn resident_inputs_disjoint_from_facts(&self, input_shape: &[(String, Schema, u64)]) -> bool {
        if input_shape.is_empty() {
            return true;
        }
        let facts = self
            .fact_relation_names
            .get_or_init(|| self.named_facts().map(|(name, _)| name).collect());
        input_shape.iter().all(|(name, _, _)| !facts.contains(name))
    }

    fn fact_rows_by_relation(&self) -> HashMap<String, Vec<&[Term]>> {
        let mut rows_by_pred = HashMap::new();
        for (relation, row) in self.named_facts() {
            rows_by_pred
                .entry(relation)
                .or_insert_with(Vec::new)
                .push(row);
        }
        rows_by_pred
    }

    fn load_facts_into_store(
        &self,
        provider: &CudaKernelProvider,
        store: &mut RelationStore,
    ) -> Result<()> {
        let rows_by_pred = self.fact_rows_by_relation();
        self.load_grouped_facts_into_store(provider, store, rows_by_pred, &BTreeSet::new())
    }

    fn host_fact_row_equality_matches_union(schema: &Schema) -> bool {
        // The GPU's unary float dedup equates signed zeros. Multi-column set
        // dedup uses full-row encoded-byte equality instead.
        schema.arity() != 1
            || !matches!(
                schema.column_type(0),
                Some(ScalarType::F32 | ScalarType::F64)
            )
    }

    fn host_fact_rows_can_be_canonicalized(schema: &Schema) -> bool {
        (0..schema.arity()).all(|index| {
            matches!(
                schema.column_type(index),
                Some(ScalarType::U32 | ScalarType::Symbol)
            )
        })
    }

    fn load_grouped_facts_into_store(
        &self,
        provider: &CudaKernelProvider,
        store: &mut RelationStore,
        rows_by_pred: HashMap<String, Vec<&[Term]>>,
        directly_loaded_fact_names: &BTreeSet<String>,
    ) -> Result<()> {
        let mut names = Vec::with_capacity(rows_by_pred.len());
        let mut host_relations = Vec::with_capacity(rows_by_pred.len());
        for (pred, rows) in rows_by_pred {
            let schema = self.schemas.get(pred.as_str()).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Missing inferred schema for fact predicate {}",
                    pred
                ))
            })?;

            if rows.iter().any(|r| r.len() != schema.arity()) {
                return Err(XlogError::Execution(format!(
                    "Fact arity mismatch for {} (expected {} columns)",
                    pred,
                    schema.arity()
                )));
            }

            let mut seen_rows = Self::host_fact_row_equality_matches_union(schema)
                .then(|| HashSet::with_capacity(rows.len()));
            let mut fact_rows = 0;
            let mut columns: Vec<Vec<u8>> = vec![Vec::new(); schema.arity()];
            let mut column_starts = Vec::with_capacity(schema.arity());
            for row in rows {
                column_starts.clear();
                let mut row_key = Vec::with_capacity(schema.row_size_bytes());
                for (col_idx, term) in row.iter().enumerate() {
                    let typ = schema.column_type(col_idx).ok_or_else(|| {
                        XlogError::Execution(format!("Missing type for column {}", col_idx))
                    })?;
                    column_starts.push(columns[col_idx].len());
                    append_ground_term_bytes(&mut columns[col_idx], term, typ).map_err(|error| {
                        XlogError::Execution(format!(
                            "Failed to encode fact for predicate {pred} at column {col_idx}: {error}"
                        ))
                    })?;
                    if seen_rows.is_some() {
                        row_key.extend_from_slice(&columns[col_idx][column_starts[col_idx]..]);
                    }
                }
                if seen_rows.as_mut().is_some_and(|seen| !seen.insert(row_key)) {
                    for (column, start) in columns.iter_mut().zip(&column_starts) {
                        column.truncate(*start);
                    }
                } else {
                    fact_rows += 1;
                }
            }
            if directly_loaded_fact_names.contains(&pred) && fact_rows > 1 {
                let mut order = (0..fact_rows).collect::<Vec<_>>();
                order.sort_unstable_by(|&left, &right| {
                    columns
                        .iter()
                        .map(|column| {
                            let left_start = left * std::mem::size_of::<u32>();
                            let right_start = right * std::mem::size_of::<u32>();
                            let left_value = u32::from_le_bytes(
                                column[left_start..left_start + 4]
                                    .try_into()
                                    .expect("u32 fact column"),
                            );
                            let right_value = u32::from_le_bytes(
                                column[right_start..right_start + 4]
                                    .try_into()
                                    .expect("u32 fact column"),
                            );
                            left_value.cmp(&right_value)
                        })
                        .find(|ordering| *ordering != CmpOrdering::Equal)
                        .unwrap_or(CmpOrdering::Equal)
                });
                for column in &mut columns {
                    let mut sorted = Vec::with_capacity(column.len());
                    for &row in &order {
                        let start = row * std::mem::size_of::<u32>();
                        sorted.extend_from_slice(&column[start..start + 4]);
                    }
                    *column = sorted;
                }
            }
            // Every asserted nullary fact denotes the same unit tuple.
            names.push(pred);
            host_relations.push((schema.clone(), columns, fact_rows));
        }

        for (pred, fact_buf) in names
            .into_iter()
            .zip(provider.create_buffers_from_host_columns(&host_relations)?)
        {
            if directly_loaded_fact_names.contains(&pred) {
                store.put(pred.as_str(), fact_buf);
                continue;
            }
            let existing = store.get(&pred).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Missing base relation {} while loading facts",
                    pred
                ))
            })?;

            let merged = provider.union(existing, &fact_buf)?;
            store.put(pred.as_str(), merged);
        }

        Ok(())
    }

    fn evaluate_wfs_gpu_program(
        &self,
        provider: Arc<CudaKernelProvider>,
        base_executor: Executor,
        wfs: &EpistemicWfsGpuPlan,
        profiling: bool,
    ) -> Result<LogicEvalResult> {
        let runtime_config = base_executor.config().clone();
        let eval_started_at = std::time::Instant::now();
        runtime_config.check_eval_timeout(eval_started_at, "epistemic WFS evaluation")?;
        let base_store = base_executor.into_store();
        let mut stats = profiling.then(ExecutionStats::default);
        let (lower_store, _upper_store) = self.run_wfs_gpu_fixpoint(
            &provider,
            &base_store,
            wfs,
            profiling,
            &runtime_config,
            eval_started_at,
            &mut stats,
        )?;
        self.enforce_constraints_in_store(provider.as_ref(), &lower_store)?;
        if stats.is_some() {
            let total_output_rows = self.total_query_rows(provider.as_ref(), &lower_store)?;
            finalize_iterative_execution_stats(&mut stats, total_output_rows);
        }
        self.logic_result_from_store(provider.as_ref(), &lower_store, stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_wfs_gpu_fixpoint(
        &self,
        provider: &Arc<CudaKernelProvider>,
        base_store: &RelationStore,
        wfs: &EpistemicWfsGpuPlan,
        profiling: bool,
        runtime_config: &RuntimeConfig,
        eval_started_at: std::time::Instant,
        stats: &mut Option<ExecutionStats>,
    ) -> Result<(RelationStore, RelationStore)> {
        let upper_executor = self.run_gpu_ordinary_pass(
            provider,
            &wfs.overapprox,
            base_store,
            &[],
            profiling,
            runtime_config,
            eval_started_at,
        )?;
        collect_iterative_execution_stats(stats, &upper_executor);
        let mut upper_store = upper_executor.into_store();
        let mut lower_store = base_store.fork_cow()?;

        let effective_max_iterations = wfs
            .max_iterations
            .min(runtime_config.max_iterations as usize);
        for iteration in 0..effective_max_iterations {
            runtime_config.check_eval_timeout(
                eval_started_at,
                &format!("epistemic WFS iteration {}", iteration + 1),
            )?;
            let upper_fixed: Vec<_> = wfs
                .upper_fixed_names
                .iter()
                .map(|(source, fixed)| (source.as_str(), fixed.as_str(), &upper_store))
                .collect();
            let lower_executor = self.run_gpu_ordinary_pass(
                provider,
                &wfs.lower,
                base_store,
                &upper_fixed,
                profiling,
                runtime_config,
                eval_started_at,
            )?;
            collect_iterative_execution_stats(stats, &lower_executor);
            let mut next_lower = lower_executor.into_store();
            // Drop internal fixed-input aliases referencing prior `upper_store` so
            // stale iteration buffers are released immediately.
            for fixed in wfs.upper_fixed_names.values() {
                next_lower.remove(fixed);
            }

            let lower_fixed: Vec<_> = wfs
                .lower_fixed_names
                .iter()
                .map(|(source, fixed)| (source.as_str(), fixed.as_str(), &next_lower))
                .collect();
            let next_upper_executor = self.run_gpu_ordinary_pass(
                provider,
                &wfs.upper,
                base_store,
                &lower_fixed,
                profiling,
                runtime_config,
                eval_started_at,
            )?;
            collect_iterative_execution_stats(stats, &next_upper_executor);
            let mut next_upper = next_upper_executor.into_store();
            // Drop internal fixed-input aliases referencing `next_lower` so converged
            // lower bounds keep exclusive storage ownership for zero-copy device handoff.
            for fixed in wfs.lower_fixed_names.values() {
                next_upper.remove(fixed);
            }

            let lower_converged =
                self.wfs_gpu_stores_equivalent(provider, wfs, &lower_store, &next_lower)?;
            let upper_converged =
                self.wfs_gpu_stores_equivalent(provider, wfs, &upper_store, &next_upper)?;
            lower_store = next_lower;
            upper_store = next_upper;
            if lower_converged && upper_converged {
                detach_shared_store_aliases(&mut lower_store)?;
                detach_shared_store_aliases(&mut upper_store)?;
                return Ok((lower_store, upper_store));
            }
        }

        Err(XlogError::Execution(format!(
            "GPU-backed WFS did not converge within {} alternating-fixpoint iterations; raise \
             #pragma max_recursion_depth or max_iterations only when the finite relation domain requires it",
            effective_max_iterations
        )))
    }

    fn evaluate_g91_compatibility_gpu_program(
        &self,
        provider: Arc<CudaKernelProvider>,
        base_executor: Executor,
        g91: &EpistemicG91CompatibilityGpuPlan,
        profiling: bool,
    ) -> Result<LogicEvalResult> {
        let runtime_config = base_executor.config().clone();
        let eval_started_at = std::time::Instant::now();
        runtime_config
            .check_eval_timeout(eval_started_at, "Gelfond-1991 compatibility evaluation")?;
        let base_store = base_executor.into_store();
        let mut stats = profiling.then(ExecutionStats::default);
        let mut current_store = self.run_gpu_evaluation_pass(
            &provider,
            &g91.upper_bound,
            &base_store,
            &[],
            profiling,
            &runtime_config,
            eval_started_at,
            &mut stats,
        )?;
        let refinement_schemas = gpu_evaluation_pass_schemas(&g91.refinement);

        let effective_max_iterations = g91
            .max_iterations
            .min(runtime_config.max_iterations as usize);
        for iteration in 0..effective_max_iterations {
            runtime_config.check_eval_timeout(
                eval_started_at,
                &format!("Gelfond-1991 refinement iteration {}", iteration + 1),
            )?;
            let snapshots = g91
                .snapshot_relations
                .iter()
                .map(|(source, snapshot)| (source.as_str(), snapshot.as_str(), &current_store))
                .collect::<Vec<_>>();
            let next_store = self.run_gpu_evaluation_pass(
                &provider,
                &g91.refinement,
                &base_store,
                &snapshots,
                profiling,
                &runtime_config,
                eval_started_at,
                &mut stats,
            )?;
            let converged = self.gpu_stores_equivalent(
                &provider,
                &refinement_schemas,
                &g91.convergence_predicates,
                &current_store,
                &next_store,
            )?;
            if converged {
                self.enforce_constraints_in_store(&provider, &next_store)?;
                if stats.is_some() {
                    let total_output_rows =
                        self.total_query_rows(provider.as_ref(), &next_store)?;
                    finalize_iterative_execution_stats(&mut stats, total_output_rows);
                }
                return self.logic_result_from_store(provider.as_ref(), &next_store, stats);
            }
            current_store = next_store;
        }

        Err(XlogError::Execution(format!(
            "Gelfond-1991 tuple compatibility did not converge within {} refinement iterations; \
             raise #pragma max_recursion_depth or max_iterations only when the finite relation domain requires it",
            effective_max_iterations
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gpu_ordinary_pass(
        &self,
        provider: &Arc<CudaKernelProvider>,
        pass: &GpuOrdinaryPass,
        base_store: &RelationStore,
        fixed_relations: &[(&str, &str, &RelationStore)],
        profiling: bool,
        runtime_config: &RuntimeConfig,
        eval_started_at: std::time::Instant,
    ) -> Result<Executor> {
        let mut executor = Executor::new_with_config(provider.clone(), runtime_config.clone());
        executor.set_profiling(profiling);
        executor.set_eval_started_at(Some(eval_started_at));
        for (name, rel_id) in &pass.rel_ids {
            executor.register_relation(*rel_id, name);
        }
        for (name, schema) in &pass.schemas {
            executor
                .store_mut()
                .put(name, provider.create_empty_buffer(schema.clone())?);
        }
        for name in base_store.names() {
            // Query and constraint relations are outputs of this compiled pass.
            // Seeding them from an earlier epistemic stratum would union stale,
            // ungated candidates into the authoritative recomputation.
            if pass.schemas.contains_key(name)
                && !name.starts_with("__xlog_query_")
                && !name.starts_with("__xlog_constraint_")
            {
                let buffer = base_store.get(name).ok_or_else(|| {
                    XlogError::Execution(format!("WFS base relation {name} disappeared"))
                })?;
                executor
                    .store_mut()
                    .put(name, provider.clone_buffer(buffer)?);
            }
        }
        for &(source, fixed, source_store) in fixed_relations {
            let buffer =
                self.gpu_clone_or_empty(provider, &pass.schemas, source, fixed, source_store)?;
            executor.store_mut().put(fixed, buffer);
        }
        executor.execute_plan(&pass.plan)?;
        Ok(executor)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gpu_evaluation_pass(
        &self,
        provider: &Arc<CudaKernelProvider>,
        pass: &GpuEvaluationPass,
        base_store: &RelationStore,
        fixed_relations: &[(&str, &str, &RelationStore)],
        profiling: bool,
        runtime_config: &RuntimeConfig,
        eval_started_at: std::time::Instant,
        stats: &mut Option<ExecutionStats>,
    ) -> Result<RelationStore> {
        match pass {
            GpuEvaluationPass::Ordinary(ordinary) => {
                let executor = self.run_gpu_ordinary_pass(
                    provider,
                    ordinary,
                    base_store,
                    fixed_relations,
                    profiling,
                    runtime_config,
                    eval_started_at,
                )?;
                collect_iterative_execution_stats(stats, &executor);
                Ok(executor.into_store())
            }
            GpuEvaluationPass::Wfs(wfs) => {
                let schemas = wfs_plan_combined_schemas(wfs);
                let mut pass_base = base_store.fork_cow()?;
                for &(source, fixed, source_store) in fixed_relations {
                    let buffer =
                        self.gpu_clone_or_empty(provider, &schemas, source, fixed, source_store)?;
                    pass_base.put(fixed, buffer);
                }
                let (lower_store, _upper_store) = self.run_wfs_gpu_fixpoint(
                    provider,
                    &pass_base,
                    wfs,
                    profiling,
                    runtime_config,
                    eval_started_at,
                    stats,
                )?;
                Ok(lower_store)
            }
        }
    }

    fn gpu_clone_or_empty(
        &self,
        provider: &Arc<CudaKernelProvider>,
        schemas: &HashMap<String, Schema>,
        source_name: &str,
        target_name: &str,
        store: &RelationStore,
    ) -> Result<CudaBuffer> {
        let target_schema = schemas
            .get(target_name)
            .or_else(|| self.schemas.get(target_name))
            .ok_or_else(|| {
                XlogError::Execution(format!(
                    "missing iterative GPU relation schema for {target_name}"
                ))
            })?;
        if let Some(buffer) = store.get(source_name) {
            // Nullary fixed relations use a unary unit marker inside WFS passes.
            // CUDA anti-join kernels then distinguish the absent and present unit
            // tuples using their ordinary nonzero-arity path.
            if buffer.schema().arity() == 0 && target_schema.arity() == 1 {
                if provider.device_row_count(buffer)? == 0 {
                    return provider.create_empty_buffer(target_schema.clone());
                }
                let marker = 1u32.to_le_bytes();
                return provider
                    .create_buffer_from_slices(&[marker.as_slice()], target_schema.clone());
            }
            return provider.retain_buffer_shallow(buffer);
        }
        provider.create_empty_buffer(target_schema.clone())
    }

    fn wfs_gpu_stores_equivalent(
        &self,
        provider: &Arc<CudaKernelProvider>,
        wfs: &EpistemicWfsGpuPlan,
        left: &RelationStore,
        right: &RelationStore,
    ) -> Result<bool> {
        self.gpu_stores_equivalent(
            provider,
            &wfs.lower.schemas,
            &wfs.intensional_predicates,
            left,
            right,
        )
    }

    fn gpu_stores_equivalent(
        &self,
        provider: &Arc<CudaKernelProvider>,
        schemas: &HashMap<String, Schema>,
        predicates: &[String],
        left: &RelationStore,
        right: &RelationStore,
    ) -> Result<bool> {
        for pred in predicates {
            let left_buf = self.gpu_clone_or_empty(provider, schemas, pred, pred, left)?;
            let right_buf = self.gpu_clone_or_empty(provider, schemas, pred, pred, right)?;
            if !buffers_gpu_set_equivalent(provider.as_ref(), &left_buf, &right_buf)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn ordinary_plan(&self, context: &str) -> Result<&ExecutionPlan> {
        match &self.plan {
            LogicExecutionPlan::Ordinary(plan) => Ok(plan),
            LogicExecutionPlan::EpistemicG91Compatibility(_)
            | LogicExecutionPlan::EpistemicWfsGpu(_)
            | LogicExecutionPlan::EpistemicSingle(_)
            | LogicExecutionPlan::EpistemicSplit(_)
            | LogicExecutionPlan::EpistemicStratified(_) => {
                Err(XlogError::UnsupportedEpistemicConstruct {
                    construct: "epistemic high-level persistent execution".to_string(),
                    context: format!(
                        "{context} requires an ordinary RIR plan; use evaluate/evaluate_with_options \
                         for production epistemic GPU dispatch"
                    ),
                })
            }
        }
    }

    fn evaluate_epistemic_with_executor(
        &self,
        provider: &Arc<CudaKernelProvider>,
        mut executor: Executor,
        profiling: bool,
    ) -> Result<LogicEvalResult> {
        let runtime_config = executor.config().clone();
        let eval_started_at = std::time::Instant::now();
        executor.set_eval_started_at(Some(eval_started_at));
        runtime_config.check_eval_timeout(eval_started_at, "epistemic evaluation")?;
        let mut queries = Vec::new();
        let mut accumulated_stats = None;
        match &self.plan {
            LogicExecutionPlan::EpistemicSingle(executable) => {
                let result = executor
                    .execute_epistemic_gpu_execution(
                        executable,
                        capacities_for_epistemic_executable(executable)?,
                    )
                    .map_err(|error| self.present_epistemic_constraint_violation(error))?;
                result.require_runtime_dispatch_certification()?;
                queries.extend(epistemic_result_to_query_results(
                    epistemic_output_relation_name(executable)?,
                    result,
                ));
            }
            LogicExecutionPlan::EpistemicSplit(split) => {
                let executables: Vec<_> = split
                    .components
                    .iter()
                    .map(|component| &component.executable)
                    .collect();
                let batch = executor
                    .execute_epistemic_gpu_execution_batch_with_trace(
                        &executables,
                        capacities_for_epistemic_split(split)?,
                    )
                    .map_err(|error| self.present_epistemic_constraint_violation(error))?;
                batch
                    .require_trace_matches_components("xlog high-level epistemic GPU execution")?;
                for result in &batch.results {
                    result.require_runtime_dispatch_certification()?;
                }
                for (component, result) in split.components.iter().zip(batch.results) {
                    // A JOINT-SOLVED coalesced multi-head component yields one query
                    // per coupled head: the primary head from `final_output` plus
                    // each additional head materialized against the SAME accepted
                    // world view. Single-head components yield exactly one query.
                    queries.extend(epistemic_result_to_query_results(
                        epistemic_output_relation_name(&component.executable)?,
                        result,
                    ));
                }
            }
            LogicExecutionPlan::EpistemicStratified(stratified) => {
                // Execute strata in topological order on the SAME executor. After
                // each stratum, write its GATED head output(s) into the store as
                // base relations so the NEXT stratum's `know`/`possible` over a
                // lower head reads the gated extension through the existing tuple-key
                // membership filter (or, once the head is a materialized base
                // relation, Case-A resolve-into-body) — never double-gating against
                // a still-modal relation.
                //
                // Every authored query is evaluated by its compiled query rule only
                // after the modal heads and ordinary closure are final. This preserves
                // source order, constants, repeated-variable filters, projections and
                // logical zero-column truth without exposing whole head relations.
                let has_authored_queries = !self.program.queries.is_empty();
                let stratum_count = stratified.strata.len();
                for (stratum_index, stratum) in stratified.strata.iter().enumerate() {
                    runtime_config.check_eval_timeout(
                        eval_started_at,
                        &format!("epistemic stratum {stratum_index}"),
                    )?;
                    let is_last = stratum_index + 1 == stratum_count;
                    match &stratum.plan {
                        StratumPlanKind::Single(executable) => {
                            let result = executor
                                .execute_epistemic_gpu_execution(
                                    executable,
                                    capacities_for_epistemic_executable(executable)?,
                                )
                                .map_err(|error| {
                                    self.present_epistemic_constraint_violation(error)
                                })?;
                            result.require_runtime_dispatch_certification()?;
                            let primary_head = epistemic_output_relation_name(executable)?;
                            Self::materialize_epistemic_stratum_result(
                                &mut executor,
                                primary_head,
                                result,
                                is_last && !has_authored_queries,
                                &mut queries,
                            )?;
                        }
                        StratumPlanKind::Split(split) => {
                            let executables: Vec<_> = split
                                .components
                                .iter()
                                .map(|component| &component.executable)
                                .collect();
                            let batch = executor
                                .execute_epistemic_gpu_execution_batch_with_trace(
                                    &executables,
                                    capacities_for_epistemic_split(split)?,
                                )
                                .map_err(|error| {
                                    self.present_epistemic_constraint_violation(error)
                                })?;
                            batch.require_trace_matches_components(
                                "xlog high-level stratified epistemic GPU execution",
                            )?;
                            for result in &batch.results {
                                result.require_runtime_dispatch_certification()?;
                            }
                            let primaries: Vec<String> = split
                                .components
                                .iter()
                                .map(|component| {
                                    epistemic_output_relation_name(&component.executable)
                                })
                                .collect::<Result<Vec<_>>>()?;
                            for (primary_head, result) in primaries.into_iter().zip(batch.results) {
                                Self::materialize_epistemic_stratum_result(
                                    &mut executor,
                                    primary_head,
                                    result,
                                    is_last && !has_authored_queries,
                                    &mut queries,
                                )?;
                            }
                        }
                        StratumPlanKind::Ordinary {
                            plan,
                            head_predicates,
                        } => {
                            // Case-A recursive stratum over the materialized base
                            // determined head: the ordinary semi-naive engine writes
                            // the (correctly gated) head relation into the store.
                            executor.execute_plan(plan)?;
                            for head in head_predicates {
                                if is_last && !has_authored_queries {
                                    let buffer =
                                        executor.store().get(head.as_str()).ok_or_else(|| {
                                            XlogError::Execution(format!(
                                            "missing stratified ordinary stratum output relation \
                                             {head}"
                                        ))
                                        })?;
                                    let cloned = executor.clone_store_relation(buffer)?;
                                    queries.push(epistemic_buffer_to_query_result(
                                        head.clone(),
                                        cloned,
                                    ));
                                }
                            }
                        }
                    }
                }

                // Compiler-local relation IDs cannot safely be registered into the
                // modal executor. Run the ordinary closure, authored query rules and
                // generated constraint relations in an isolated executor seeded from
                // the final gated store, then make that store authoritative.
                if profiling {
                    accumulated_stats = Some(executor.execution_stats(0));
                }
                executor = self.run_gpu_ordinary_pass(
                    provider,
                    &stratified.ordinary_post,
                    executor.store(),
                    &[],
                    profiling,
                    &runtime_config,
                    eval_started_at,
                )?;
                if profiling {
                    collect_iterative_execution_stats(&mut accumulated_stats, &executor);
                }
                for (query_index, query) in self.program.queries.iter().enumerate() {
                    let internal_relation_name = format!("__xlog_query_{query_index}");
                    let buffer = executor
                        .store_mut()
                        .remove(&internal_relation_name)
                        .ok_or_else(|| {
                            XlogError::Execution(format!(
                                "missing stratified post-stage query relation \
                                 {internal_relation_name}"
                            ))
                        })?;
                    queries.push(self.logic_query_result(
                        provider,
                        query_index,
                        query,
                        internal_relation_name,
                        buffer,
                    )?);
                }
            }
            LogicExecutionPlan::EpistemicG91Compatibility(_)
            | LogicExecutionPlan::EpistemicWfsGpu(_) => {
                unreachable!("iterative GPU epistemic plans are handled earlier")
            }
            LogicExecutionPlan::Ordinary(_) => {
                unreachable!("ordinary plans are handled earlier")
            }
        }

        self.enforce_constraints_in_store(provider, executor.store())?;
        if runtime_config.max_tuples_per_relation.is_some()
            || runtime_config.max_total_tuples.is_some()
        {
            let mut total_rows = 0u64;
            for query in &queries {
                let rows =
                    u64::try_from(provider.device_row_count(&query.buffer)?).unwrap_or(u64::MAX);
                runtime_config.check_per_relation_tuples(&query.relation_name, rows)?;
                total_rows = total_rows.saturating_add(rows);
            }
            runtime_config.check_total_tuples(total_rows, "epistemic query results")?;
        }
        let stats = if profiling {
            let total_output_rows =
                total_logical_rows(provider, queries.iter().map(|query| &query.buffer))?;
            if let Some(mut stats) = accumulated_stats {
                stats.total_output_rows = total_output_rows;
                Some(stats)
            } else {
                Some(executor.execution_stats(total_output_rows))
            }
        } else {
            None
        };
        Ok(LogicEvalResult { queries, stats })
    }

    /// Materialize one epistemic stratum result's GATED head(s) into the store.
    ///
    /// Every gated head (primary `final_output` plus joint additional heads) is
    /// written to the store so higher strata can gate against it. Explicit authored
    /// queries are projected from this store after all strata and the ordinary post
    /// stage complete.
    fn materialize_epistemic_stratum_result(
        executor: &mut Executor,
        primary_head: String,
        result: EpistemicGpuExecutionResult,
        surface_default_results: bool,
        queries: &mut Vec<LogicQueryResult>,
    ) -> Result<()> {
        executor.materialize_epistemic_head_relation(&primary_head, &result.final_output)?;
        for (head, buffer) in &result.additional_head_outputs {
            executor.materialize_epistemic_head_relation(head, buffer)?;
        }
        if surface_default_results {
            queries.extend(epistemic_result_to_query_results(primary_head, result));
        }
        Ok(())
    }

    /// Return the projected witness variable names for the authored constraint
    /// at `constraint_index` (empty for 0-variable ground/wildcard constraints).
    pub fn constraint_witness_columns(&self, constraint_index: usize) -> Option<Vec<String>> {
        self.presentation_constraint(constraint_index)
            .map(|constraint| constraint_witness_variables(&constraint.body))
    }

    fn presentation_constraint(&self, constraint_index: usize) -> Option<&Constraint> {
        self.authored_constraints
            .as_ref()
            .and_then(|constraints| {
                constraints
                    .iter()
                    .find(|constraint| constraint.authored_index == Some(constraint_index))
            })
            .or_else(|| {
                self.source_program
                    .constraints
                    .iter()
                    .find(|constraint| constraint.authored_index == Some(constraint_index))
            })
            .or_else(|| {
                self.program
                    .constraints
                    .iter()
                    .find(|constraint| constraint.authored_index == Some(constraint_index))
            })
    }

    fn enforce_constraints(
        &self,
        provider: &CudaKernelProvider,
        executor: &Executor,
    ) -> Result<()> {
        self.enforce_constraints_in_store(provider, executor.store())
    }

    fn constraint_violation_error(
        &self,
        constraint_index: usize,
        relation_name: String,
        witness_rows: usize,
        sample_rows: Vec<Vec<ConstraintWitnessValue>>,
        truncated: bool,
    ) -> XlogError {
        let presentation_constraint = self.presentation_constraint(constraint_index);
        let (body, witness_columns) = match presentation_constraint {
            Some(constraint) => (
                Some(format_constraint_body(&constraint.body)),
                constraint_witness_variables(&constraint.body),
            ),
            None => (None, Vec::new()),
        };
        XlogError::ConstraintViolation {
            constraint_index,
            relation_name,
            witness_rows,
            details: Some(Box::new(ConstraintViolationDetails {
                body,
                witness_columns,
                sample_rows,
                truncated,
            })),
        }
    }

    fn present_epistemic_constraint_violation(&self, error: XlogError) -> XlogError {
        match error {
            XlogError::ConstraintViolation {
                constraint_index,
                relation_name,
                witness_rows,
                details: None,
            } => self.constraint_violation_error(
                constraint_index,
                relation_name,
                witness_rows,
                Vec::new(),
                witness_rows > 0,
            ),
            other => other,
        }
    }

    fn collect_violated_constraints_in_store(
        &self,
        provider: &CudaKernelProvider,
        store: &RelationStore,
    ) -> Result<Vec<ViolatedGpuConstraint>> {
        let mut violations = Vec::new();
        for constraint in &self.program.constraints {
            if constraint
                .body
                .iter()
                .any(|literal| matches!(literal, BodyLiteral::Epistemic(_)))
            {
                continue;
            }
            let i = constraint.authored_index.ok_or_else(|| {
                XlogError::Execution(
                    "ordinary constraint reached execution without an authored identity"
                        .to_string(),
                )
            })?;
            let name = format!("__xlog_constraint_{i}");
            let buf = store.get(&name).ok_or_else(|| {
                XlogError::Execution(format!(
                    "Missing constraint result relation {} (compiler bug?)",
                    name
                ))
            })?;

            let witness_rows = provider.validated_logical_row_count(buf)?;
            if witness_rows > 0 {
                let (body, witness_columns) = match self.presentation_constraint(i) {
                    Some(presentation) => (
                        Some(format_constraint_body(&presentation.body)),
                        constraint_witness_variables(&presentation.body),
                    ),
                    None => (None, Vec::new()),
                };
                violations.push(ViolatedGpuConstraint {
                    constraint_index: i,
                    relation_name: name,
                    body,
                    witness_columns,
                    witness_rows,
                });
            }
        }
        Ok(violations)
    }

    fn enforce_constraints_in_store(
        &self,
        provider: &CudaKernelProvider,
        store: &RelationStore,
    ) -> Result<()> {
        let violations = self.collect_violated_constraints_in_store(provider, store)?;
        if let Some(first) = violations.first() {
            return Err(build_constraint_violation_error_from_store(
                provider, store, first,
            )?);
        }
        Ok(())
    }
}

fn build_constraint_violation_error_from_store(
    provider: &CudaKernelProvider,
    store: &RelationStore,
    violation: &ViolatedGpuConstraint,
) -> Result<XlogError> {
    let buf = store.get(&violation.relation_name).ok_or_else(|| {
        XlogError::Execution(format!(
            "Missing constraint result relation {} (compiler bug?)",
            violation.relation_name
        ))
    })?;
    let (sample_rows, truncated) = if violation.witness_columns.is_empty() {
        (vec![Vec::new()], false)
    } else if provider.strict_deterministic_d2h_enabled() {
        (Vec::new(), true)
    } else {
        let rows =
            download_logic_rows_prefix(provider, buf, DEFAULT_CONSTRAINT_WITNESS_SAMPLE_LIMIT)?
                .into_iter()
                .map(|row| row.into_iter().map(ConstraintWitnessValue::from).collect())
                .collect::<Vec<Vec<ConstraintWitnessValue>>>();
        let truncated = violation.witness_rows > rows.len();
        (rows, truncated)
    };
    Ok(XlogError::ConstraintViolation {
        constraint_index: violation.constraint_index,
        relation_name: violation.relation_name.clone(),
        witness_rows: violation.witness_rows,
        details: Some(Box::new(ConstraintViolationDetails {
            body: violation.body.clone(),
            witness_columns: violation.witness_columns.clone(),
            sample_rows,
            truncated,
        })),
    })
}

fn collect_iterative_execution_stats(stats: &mut Option<ExecutionStats>, executor: &Executor) {
    let Some(combined) = stats.as_mut() else {
        return;
    };
    let mut pass = executor.execution_stats(0);
    let stratum_offset = combined.strata.len();
    for (index, stratum) in pass.strata.iter_mut().enumerate() {
        stratum.stratum_id = stratum_offset + index;
    }
    combined.total_duration_us = combined
        .total_duration_us
        .saturating_add(pass.total_duration_us);
    combined.peak_memory_bytes = combined.peak_memory_bytes.max(pass.peak_memory_bytes);
    combined.memory_budget_bytes = combined.memory_budget_bytes.max(pass.memory_budget_bytes);
    combined.wcoj_triangle_dispatch_count = combined
        .wcoj_triangle_dispatch_count
        .saturating_add(pass.wcoj_triangle_dispatch_count);
    combined.wcoj_4cycle_dispatch_count = combined
        .wcoj_4cycle_dispatch_count
        .saturating_add(pass.wcoj_4cycle_dispatch_count);
    combined.wcoj_groupby_fusion_dispatch_count = combined
        .wcoj_groupby_fusion_dispatch_count
        .saturating_add(pass.wcoj_groupby_fusion_dispatch_count);
    combined.free_join_dispatch_count = combined
        .free_join_dispatch_count
        .saturating_add(pass.free_join_dispatch_count);
    combined.factorized_delta_dispatch_count = combined
        .factorized_delta_dispatch_count
        .saturating_add(pass.factorized_delta_dispatch_count);
    combined.wcoj_error_decline_count = combined
        .wcoj_error_decline_count
        .saturating_add(pass.wcoj_error_decline_count);
    combined
        .wcoj_fallback
        .saturating_add_assign(pass.wcoj_fallback);
    combined.strata.append(&mut pass.strata);
}

fn finalize_iterative_execution_stats(stats: &mut Option<ExecutionStats>, total_output_rows: u64) {
    if let Some(stats) = stats {
        stats.total_output_rows = total_output_rows;
    }
}

fn total_logical_rows<'a>(
    provider: &CudaKernelProvider,
    buffers: impl IntoIterator<Item = &'a CudaBuffer>,
) -> Result<u64> {
    buffers.into_iter().try_fold(0_u64, |total, buffer| {
        add_logical_row_count(provider, total, buffer)
    })
}

fn add_logical_row_count(
    provider: &CudaKernelProvider,
    total: u64,
    buffer: &CudaBuffer,
) -> Result<u64> {
    let rows = u64::try_from(provider.validated_logical_row_count(buffer)?)
        .map_err(|_| XlogError::Execution("logical query row count exceeds u64".into()))?;
    total
        .checked_add(rows)
        .ok_or_else(|| XlogError::Execution("total logical query rows exceed u64".into()))
}

const DEFAULT_EPISTEMIC_MAX_MODELS_PER_REDUCTION: usize = 1024;

fn acquire_compilation(
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
    bytes: u64,
) -> Result<()> {
    if let Some(scope) = scope.as_deref_mut() {
        scope.acquire(bytes)?;
    }
    Ok(())
}

fn compilation_allocation_overflow(operation: &'static str) -> XlogError {
    XlogError::AllocationRefused {
        operation,
        reason: xlog_core::error::AllocationRefusal::ExtentOverflow,
    }
}

fn unsupported_compilation_diagnostic(
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
    construct: &str,
    context: std::fmt::Arguments<'_>,
) -> Result<XlogError> {
    if scope.is_some() {
        acquire_compilation(scope, construct.len() as u64)?;
        acquire_compilation_text(scope, context)?;
    }
    Ok(XlogError::UnsupportedEpistemicConstruct {
        construct: construct.to_owned(),
        context: format!("{context}"),
    })
}

fn compilation_diagnostic(
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
    context: std::fmt::Arguments<'_>,
) -> Result<XlogError> {
    acquire_compilation_text(scope, context)?;
    Ok(XlogError::Compilation(format!("{context}")))
}

fn validate_authored_constraint_identity_with_scope(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<()> {
    match scope.as_deref_mut() {
        Some(scope) => program
            .validate_prepared_authored_constraint_identity_with_allocation_owner(&mut |bytes| {
                scope.reserve_allocation(bytes)
            }),
        None => program.validate_prepared_authored_constraint_identity(),
    }
}

fn prepare_authored_constraint_identity_with_scope(
    program: &mut Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<()> {
    match scope.as_deref_mut() {
        Some(scope) => program.prepare_authored_constraint_identity_at_root_with_allocation_owner(
            &mut |bytes| scope.reserve_allocation(bytes),
        ),
        None => program.prepare_authored_constraint_identity_at_root(),
    }
}

struct TemporaryCompilation<T> {
    value: T,
    _owner: Option<Arc<dyn Send + Sync>>,
}

fn compile_temporary<T>(
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
    build: impl FnOnce(&mut Option<&mut CompilationAllocationScope<'_>>) -> Result<T>,
) -> Result<TemporaryCompilation<T>> {
    match scope.as_deref_mut() {
        Some(scope) => {
            let mut child = scope.child_scope();
            child.prepare_owner()?;
            let value = match build(&mut Some(&mut child)) {
                Ok(value) => value,
                Err(error) => return Err(child.into_failure(error)),
            };
            let owner = child.into_owner()?;
            Ok(TemporaryCompilation {
                value,
                _owner: Some(owner),
            })
        }
        None => Ok(TemporaryCompilation {
            value: build(&mut None)?,
            _owner: None,
        }),
    }
}

fn acquire_compilation_vector<T>(
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
    count: usize,
) -> Result<()> {
    if scope.is_some() {
        acquire_compilation(
            scope,
            xlog_logic::compile::push_vector_allocation_bytes::<T>(count)?,
        )?;
    }
    Ok(())
}

fn acquire_compilation_text(
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
    arguments: std::fmt::Arguments<'_>,
) -> Result<()> {
    if scope.is_some() {
        acquire_compilation(
            scope,
            xlog_logic::compile::formatted_text_allocation_bytes(arguments)?,
        )?;
    }
    Ok(())
}

fn clone_compilation_schemas(
    schemas: &HashMap<String, Schema>,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<HashMap<String, Schema>> {
    if scope.is_some() {
        acquire_compilation(
            scope,
            xlog_logic::compile::hash_allocation_bytes::<String, Schema>(schemas.capacity())?,
        )?;
        for (name, schema) in schemas {
            acquire_compilation(scope, name.len() as u64)?;
            acquire_compilation(scope, schema.owned_allocation_bytes()?)?;
        }
    }
    Ok(schemas.clone())
}

fn clone_compilation_rel_ids(
    rel_ids: &HashMap<String, RelId>,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<HashMap<String, RelId>> {
    if scope.is_some() {
        acquire_compilation(
            scope,
            xlog_logic::compile::hash_allocation_bytes::<String, RelId>(rel_ids.capacity())?,
        )?;
        for name in rel_ids.keys() {
            acquire_compilation(scope, name.len() as u64)?;
        }
    }
    Ok(rel_ids.clone())
}

fn compile_prepared_with_scope(
    compiler: &mut Compiler,
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<ExecutionPlan> {
    match scope.as_deref_mut() {
        Some(scope) => compiler.compile_prepared_program_with_allocation_owner(program, scope),
        None => compiler.compile_prepared_program(program),
    }
}

fn analyze_stratification_with_scope(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<xlog_logic::stratify::StratificationResult> {
    match scope.as_deref_mut() {
        Some(scope) => {
            xlog_logic::stratify::analyze_stratification_with_allocation_owner(program, scope)
        }
        None => Ok(xlog_logic::stratify::analyze_stratification(program)),
    }
}

fn reduce_epistemic_with_scope(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<Program> {
    match scope.as_deref_mut() {
        Some(scope) => {
            xlog_logic::epistemic::reduce_epistemic_program_to_ordinary_with_allocation_owner(
                program, scope,
            )
        }
        None => reduce_epistemic_program_to_ordinary(program),
    }
}

fn compile_epistemic_single_with_scope(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<EpistemicExecutablePlan> {
    match scope.as_deref_mut() {
        Some(scope) => {
            xlog_logic::epistemic::compile_epistemic_gpu_execution_with_allocation_owner(
                program, scope,
            )
        }
        None => compile_epistemic_gpu_execution(program),
    }
}

fn compile_epistemic_split_with_scope(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<EpistemicSplitExecutablePlan> {
    match scope.as_deref_mut() {
        Some(scope) => {
            xlog_logic::epistemic::compile_epistemic_gpu_split_execution_with_allocation_owner(
                program, scope,
            )
        }
        None => compile_epistemic_gpu_split_execution(program),
    }
}

fn normalize_program_for_execution_core(
    mut program: Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<Program> {
    if scope.is_none() {
        return xlog_logic::normalize_program_for_execution(program);
    }
    if program.authored_constraint_source_bound.is_some() {
        validate_authored_constraint_identity_with_scope(&program, scope)?;
    } else {
        prepare_authored_constraint_identity_with_scope(&mut program, scope)?;
    }
    let max_recursion = program.directives.max_recursion_depth_or_default();
    let expanded = match match scope.as_deref_mut() {
        Some(scope) => xlog_logic::expand::expand_program_functions_owned_with_allocation_owner(
            program,
            max_recursion,
            scope,
        ),
        None => xlog_logic::expand_program_functions_owned(program, max_recursion),
    } {
        Ok(expanded) => expanded,
        Err(error) => return Err(compilation_diagnostic(scope, format_args!("{error}"))?),
    };
    let normalized = match scope.as_deref_mut() {
        Some(scope) => {
            xlog_logic::meta_normalize::normalize_meta_builtins_owned_with_allocation_owner(
                expanded, scope,
            )?
        }
        None => xlog_logic::normalize_meta_builtins_owned(expanded)?,
    };
    let listed = match scope.as_deref_mut() {
        Some(scope) => {
            xlog_logic::list_normalize::normalize_list_builtins_owned_with_allocation_owner(
                normalized, scope,
            )?
        }
        None => xlog_logic::normalize_list_builtins_owned(normalized)?,
    };
    desugar_shared_variable_epistemic_constraints_core(listed, scope)
}

enum WfsNegationTransform<'a> {
    Drop,
    Rename {
        names: &'a HashMap<String, String>,
        source_schemas: &'a HashMap<String, Schema>,
    },
}

fn compile_g91_compatibility_gpu_plan(
    reduction: &G91CompatibilityReduction,
) -> Result<EpistemicG91CompatibilityGpuPlan> {
    compile_g91_compatibility_gpu_plan_core(reduction, &mut None)
}

fn compile_g91_compatibility_gpu_plan_core(
    reduction: &G91CompatibilityReduction,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<EpistemicG91CompatibilityGpuPlan> {
    let upper_bound = compile_gpu_evaluation_pass_core(reduction.upper_bound_program(), scope)?;
    let upper_schemas = compile_temporary(scope, |scope| {
        gpu_evaluation_pass_schemas_core(&upper_bound, scope)
    })?;
    let refinement_program = compile_temporary(scope, |scope| {
        acquire_compilation(
            scope,
            reduction.refinement_program().owned_allocation_bytes()?,
        )?;
        let mut program = reduction.refinement_program().clone();
        add_inferred_g91_snapshot_declarations_core(
            &mut program,
            reduction.snapshot_relations(),
            &upper_schemas.value,
            scope,
        )?;
        Ok(program)
    })?;
    let max_iterations = (refinement_program
        .value
        .directives
        .max_recursion_depth_or_default() as usize)
        .max(1);
    let refinement = compile_gpu_evaluation_pass_core(&refinement_program.value, scope)?;
    for (index, (source, snapshot)) in reduction.snapshot_relations().iter().enumerate() {
        acquire_compilation(
            scope,
            xlog_logic::compile::btree_insert_allocation_bytes::<String, String>(index)?,
        )?;
        acquire_compilation(scope, source.len() as u64)?;
        acquire_compilation(scope, snapshot.len() as u64)?;
    }
    acquire_compilation_vector::<String>(scope, reduction.convergence_predicates().len())?;
    for predicate in reduction.convergence_predicates() {
        acquire_compilation(scope, predicate.len() as u64)?;
    }
    Ok(EpistemicG91CompatibilityGpuPlan {
        upper_bound,
        refinement,
        snapshot_relations: reduction.snapshot_relations().clone(),
        convergence_predicates: reduction.convergence_predicates().to_vec(),
        max_iterations,
    })
}

fn compile_gpu_evaluation_pass(program: &Program) -> Result<GpuEvaluationPass> {
    compile_gpu_evaluation_pass_core(program, &mut None)
}

fn compile_gpu_evaluation_pass_core(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<GpuEvaluationPass> {
    let stratification = compile_temporary(scope, |scope| {
        analyze_stratification_with_scope(program, scope)
    })?;
    if stratification.value.non_monotone_sccs.is_empty() {
        acquire_compilation(scope, std::mem::size_of::<GpuOrdinaryPass>() as u64)?;
        Ok(GpuEvaluationPass::Ordinary(Box::new(
            compile_gpu_ordinary_pass_core(program, scope)?,
        )))
    } else {
        acquire_compilation(scope, std::mem::size_of::<EpistemicWfsGpuPlan>() as u64)?;
        Ok(GpuEvaluationPass::Wfs(Box::new(
            compile_epistemic_wfs_gpu_plan_core(program, scope)?,
        )))
    }
}

fn add_inferred_g91_snapshot_declarations(
    refinement: &mut Program,
    snapshots: &BTreeMap<String, String>,
    upper_schemas: &HashMap<String, Schema>,
) -> Result<()> {
    add_inferred_g91_snapshot_declarations_core(refinement, snapshots, upper_schemas, &mut None)
}

fn add_inferred_g91_snapshot_declarations_core(
    refinement: &mut Program,
    snapshots: &BTreeMap<String, String>,
    upper_schemas: &HashMap<String, Schema>,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<()> {
    let existing = compile_temporary(scope, |scope| {
        acquire_compilation_tree::<String, ()>(scope, refinement.predicates.len())?;
        for declaration in &refinement.predicates {
            acquire_compilation(scope, declaration.name.len() as u64)?;
        }
        Ok(refinement
            .predicates
            .iter()
            .map(|declaration| declaration.name.clone())
            .collect::<BTreeSet<_>>())
    })?;
    let mut inferred = Vec::new();
    for (source, snapshot) in snapshots {
        if existing.value.contains(snapshot) {
            continue;
        }
        let schema = match upper_schemas.get(source) {
            Some(schema) => schema,
            None => {
                return Err(unsupported_compilation_diagnostic(
                    scope,
                    "Gelfond-1991 compatibility snapshot schema",
                    format_args!(
                        "upper-bound compilation produced no schema for compatibility relation \
                     `{source}`"
                    ),
                )?)
            }
        };
        acquire_compilation_vector::<PredColumn>(scope, schema.columns.len())?;
        for (name, _) in &schema.columns {
            acquire_compilation(scope, name.len() as u64)?;
        }
        let columns = schema
            .columns
            .iter()
            .map(|(name, scalar_type)| PredColumn {
                name: Some(name.clone()),
                typ: TypeRef::Scalar(*scalar_type),
            })
            .collect::<Vec<_>>();
        acquire_compilation_vector::<TypeRef>(scope, columns.len())?;
        acquire_compilation(scope, snapshot.len() as u64)?;
        if inferred.len() == inferred.capacity() {
            acquire_compilation_vector::<PredDecl>(
                scope,
                inferred.len().checked_add(1).ok_or_else(|| {
                    compilation_allocation_overflow("snapshot declaration count overflow")
                })?,
            )?;
        }
        inferred.push(PredDecl {
            name: snapshot.clone(),
            types: columns.iter().map(|column| column.typ.clone()).collect(),
            columns,
            is_private: false,
        });
    }
    if refinement
        .predicates
        .capacity()
        .saturating_sub(refinement.predicates.len())
        < inferred.len()
    {
        acquire_compilation_vector::<PredDecl>(
            scope,
            refinement
                .predicates
                .len()
                .checked_add(inferred.len())
                .ok_or_else(|| {
                    compilation_allocation_overflow("snapshot declaration count overflow")
                })?,
        )?;
    }
    refinement.predicates.extend(inferred);
    Ok(())
}

fn compile_epistemic_wfs_gpu_plan(program: &Program) -> Result<EpistemicWfsGpuPlan> {
    compile_epistemic_wfs_gpu_plan_core(program, &mut None)
}

fn compile_epistemic_wfs_gpu_plan_core(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<EpistemicWfsGpuPlan> {
    let negated = compile_temporary(scope, |scope| wfs_negated_predicates_core(program, scope))?;
    let upper_fixed_names = wfs_fixed_names_core(program, &negated.value, "__wfs_upper", scope)?;
    let lower_fixed_names = wfs_fixed_names_core(program, &negated.value, "__wfs_lower", scope)?;
    let source_schemas =
        compile_temporary(scope, |scope| infer_wfs_source_schemas_core(program, scope))?;

    let mut overapprox_program = compile_temporary(scope, |scope| {
        wfs_transform_program_core(program, WfsNegationTransform::Drop, scope)
    })?;
    // Constraints do not influence the alternating fixpoint. Evaluate them only in
    // the lower pass, where positive atoms read the true extension and negated atoms
    // read the frozen upper extension.
    overapprox_program.value.constraints.clear();
    let lower_program = compile_temporary(scope, |scope| {
        wfs_transform_program_core(
            program,
            WfsNegationTransform::Rename {
                names: &upper_fixed_names,
                source_schemas: &source_schemas.value,
            },
            scope,
        )
    })?;
    let mut upper_program = compile_temporary(scope, |scope| {
        wfs_transform_program_core(
            program,
            WfsNegationTransform::Rename {
                names: &lower_fixed_names,
                source_schemas: &source_schemas.value,
            },
            scope,
        )
    })?;
    upper_program.value.constraints.clear();

    Ok(EpistemicWfsGpuPlan {
        overapprox: compile_gpu_ordinary_pass_core(&overapprox_program.value, scope)?,
        lower: compile_gpu_ordinary_pass_core(&lower_program.value, scope)?,
        upper: compile_gpu_ordinary_pass_core(&upper_program.value, scope)?,
        intensional_predicates: wfs_intensional_predicates_core(program, scope)?,
        upper_fixed_names,
        lower_fixed_names,
        max_iterations: (program.directives.max_recursion_depth_or_default() as usize).max(1),
    })
}

fn infer_wfs_source_schemas(program: &Program) -> Result<HashMap<String, Schema>> {
    infer_wfs_source_schemas_core(program, &mut None)
}

fn infer_wfs_source_schemas_core(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<HashMap<String, Schema>> {
    // Ordinary compilation cannot plan a cycle through negation, but its schema
    // inference treats positive and negated atoms identically. Make a monotone copy
    // that retains every atom, compile it through the authoritative compiler path,
    // and use the resulting schemas for the private fixed relations.
    let inference_program = compile_temporary(scope, |scope| {
        acquire_compilation(scope, program.owned_allocation_bytes()?)?;
        let mut inference_program = program.clone();
        for rule in &mut inference_program.rules {
            for literal in &mut rule.body {
                if let BodyLiteral::Negated(atom) = literal {
                    acquire_compilation(scope, atom.owned_allocation_bytes()?)?;
                    *literal = BodyLiteral::Positive(atom.clone());
                }
            }
        }
        Ok(inference_program)
    })?;
    let compiler = compile_temporary(scope, |scope| {
        let mut compiler = Compiler::new();
        compile_prepared_with_scope(&mut compiler, &inference_program.value, scope)?;
        Ok(compiler)
    })?;
    clone_compilation_schemas(compiler.value.schemas(), scope)
}

fn compile_gpu_ordinary_pass(program: &Program) -> Result<GpuOrdinaryPass> {
    compile_gpu_ordinary_pass_core(program, &mut None)
}

fn compile_gpu_ordinary_pass_core(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<GpuOrdinaryPass> {
    let mut compiler = Compiler::new();
    let plan = compile_prepared_with_scope(&mut compiler, program, scope)?;
    Ok(GpuOrdinaryPass {
        plan,
        schemas: clone_compilation_schemas(compiler.schemas(), scope)?,
        rel_ids: clone_compilation_rel_ids(compiler.rel_ids(), scope)?,
    })
}

fn wfs_transform_program(program: &Program, negation: WfsNegationTransform<'_>) -> Result<Program> {
    wfs_transform_program_core(program, negation, &mut None)
}

fn wfs_transform_program_core(
    program: &Program,
    negation: WfsNegationTransform<'_>,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<Program> {
    acquire_compilation(scope, program.owned_allocation_bytes()?)?;
    let mut out = program.clone();
    acquire_compilation_vector::<Rule>(scope, program.rules.len())?;
    out.rules = program
        .rules
        .iter()
        .map(|rule| {
            acquire_compilation(scope, rule.owned_allocation_bytes()?)?;
            let mut rule = rule.clone();
            let was_fact = rule.body.is_empty();
            let mut body = transform_wfs_body_core(&rule.body, &negation, scope)?;
            if !was_fact && body.is_empty() {
                // Dropping every negated literal computes the WFS upper
                // over-approximation. Keep the transformed clause executable as a
                // unit-derived rule; an empty body would otherwise be reclassified as
                // an extensional fact and never derived by the pass.
                body.push(BodyLiteral::Comparison(xlog_logic::ast::Comparison {
                    left: Term::Integer(1),
                    op: xlog_logic::ast::CompOp::Eq,
                    right: Term::Integer(1),
                }));
            }
            rule.body = body;
            Ok(rule)
        })
        .collect::<Result<Vec<_>>>()?;
    acquire_compilation_vector::<Constraint>(scope, program.constraints.len())?;
    out.constraints = program
        .constraints
        .iter()
        .map(|constraint| {
            acquire_compilation_vector::<BodyLiteral>(scope, constraint.body.len())?;
            for literal in &constraint.body {
                acquire_compilation(scope, literal.owned_allocation_bytes()?)?;
            }
            let mut constraint = constraint.clone();
            constraint.body = transform_wfs_body_core(&constraint.body, &negation, scope)?;
            Ok(constraint)
        })
        .collect::<Result<Vec<_>>>()?;
    if let WfsNegationTransform::Rename {
        names,
        source_schemas,
    } = negation
    {
        add_wfs_fixed_predicates_core(&mut out, names, source_schemas, scope)?;
    }
    Ok(out)
}

fn transform_wfs_body(
    body: &[BodyLiteral],
    negation: &WfsNegationTransform<'_>,
) -> Result<Vec<BodyLiteral>> {
    transform_wfs_body_core(body, negation, &mut None)
}

fn transform_wfs_body_core(
    body: &[BodyLiteral],
    negation: &WfsNegationTransform<'_>,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<Vec<BodyLiteral>> {
    acquire_compilation_vector::<BodyLiteral>(scope, body.len().max(1))?;
    let mut transformed = Vec::with_capacity(body.len());
    for literal in body {
        match (literal, negation) {
            (BodyLiteral::Negated(_), WfsNegationTransform::Drop) => {}
            (BodyLiteral::Negated(atom), WfsNegationTransform::Rename { names, .. }) => {
                acquire_compilation(scope, atom.owned_allocation_bytes()?)?;
                let mut atom = atom.clone();
                if let Some(name) = names.get(&atom.predicate) {
                    acquire_compilation(scope, name.len() as u64)?;
                }
                atom.predicate = names.get(&atom.predicate).cloned().ok_or_else(|| {
                    XlogError::Execution(format!(
                        "missing WFS fixed relation name for {}",
                        atom.predicate
                    ))
                })?;
                if atom.terms.is_empty() {
                    acquire_compilation_vector::<Term>(scope, 1)?;
                    atom.terms.push(Term::Integer(1));
                }
                transformed.push(BodyLiteral::Negated(atom));
            }
            _ => {
                acquire_compilation(scope, literal.owned_allocation_bytes()?)?;
                transformed.push(literal.clone());
            }
        }
    }
    Ok(transformed)
}

fn add_wfs_fixed_predicates(
    program: &mut Program,
    names: &HashMap<String, String>,
    source_schemas: &HashMap<String, Schema>,
) -> Result<()> {
    add_wfs_fixed_predicates_core(program, names, source_schemas, &mut None)
}

fn add_wfs_fixed_predicates_core(
    program: &mut Program,
    names: &HashMap<String, String>,
    source_schemas: &HashMap<String, Schema>,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<()> {
    let existing = compile_temporary(scope, |scope| {
        acquire_compilation_tree::<String, ()>(scope, program.predicates.len())?;
        for declaration in &program.predicates {
            acquire_compilation(scope, declaration.name.len() as u64)?;
        }
        Ok(program
            .predicates
            .iter()
            .map(|decl| decl.name.clone())
            .collect::<BTreeSet<String>>())
    })?;
    for (source, fixed) in names {
        if existing.value.contains(fixed) {
            return Err(unsupported_compilation_diagnostic(
                scope,
                "GPU WFS fixed relation name",
                format_args!("internal fixed relation {fixed} collides with a declared predicate"),
            )?);
        }
        let Some(schema) = source_schemas.get(source) else {
            return Err(unsupported_compilation_diagnostic(
                scope,
                "GPU WFS fixed relation schema",
                format_args!(
                    "ordinary schema inference produced no schema for negated predicate {source}"
                ),
            )?);
        };

        let is_private = program
            .predicates
            .iter()
            .find(|declaration| declaration.name == *source)
            .is_some_and(|declaration| declaration.is_private);
        acquire_compilation_vector::<PredColumn>(scope, schema.arity().max(1))?;
        if schema.arity() == 0 {
            acquire_compilation(scope, "present".len() as u64)?;
        }
        for (name, _) in &schema.columns {
            acquire_compilation(scope, name.len() as u64)?;
        }
        let columns = if schema.arity() == 0 {
            vec![PredColumn {
                name: Some("present".to_string()),
                typ: TypeRef::Scalar(ScalarType::U32),
            }]
        } else {
            schema
                .columns
                .iter()
                .map(|(name, scalar_type)| PredColumn {
                    name: Some(name.clone()),
                    typ: TypeRef::Scalar(*scalar_type),
                })
                .collect::<Vec<_>>()
        };
        acquire_compilation_vector::<TypeRef>(scope, columns.len())?;
        acquire_compilation(scope, fixed.len() as u64)?;
        if program.predicates.len() == program.predicates.capacity() {
            acquire_compilation_vector::<PredDecl>(
                scope,
                program.predicates.len().checked_add(1).ok_or_else(|| {
                    compilation_allocation_overflow("fixed declaration count overflow")
                })?,
            )?;
        }
        program.predicates.push(PredDecl {
            name: fixed.clone(),
            types: columns.iter().map(|column| column.typ.clone()).collect(),
            columns,
            is_private,
        });
    }
    Ok(())
}

fn wfs_negated_predicates(program: &Program) -> BTreeSet<String> {
    wfs_negated_predicates_core(program, &mut None)
        .expect("unbounded negated predicate census has no owner refusal")
}

fn wfs_negated_predicates_core(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<BTreeSet<String>> {
    let mut predicates = BTreeSet::new();
    for literal in program
        .rules
        .iter()
        .map(|rule| &rule.body)
        .chain(
            program
                .constraints
                .iter()
                .map(|constraint| &constraint.body),
        )
        .flatten()
    {
        if let BodyLiteral::Negated(atom) = literal {
            if !predicates.contains(atom.predicate.as_str()) {
                acquire_compilation(
                    scope,
                    xlog_logic::compile::btree_insert_allocation_bytes::<String, ()>(
                        predicates.len(),
                    )?,
                )?;
                acquire_compilation(scope, atom.predicate.len() as u64)?;
                predicates.insert(atom.predicate.clone());
            }
        }
    }
    Ok(predicates)
}

fn wfs_intensional_predicates(program: &Program) -> Vec<String> {
    wfs_intensional_predicates_core(program, &mut None)
        .expect("unbounded intensional census has no owner refusal")
}

fn wfs_intensional_predicates_core(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<Vec<String>> {
    let _tree_owner =
        reserve_compilation_tree::<String, ()>(scope, program.proper_rules().count())?;
    let mut predicates = BTreeSet::new();
    for rule in program.proper_rules() {
        if !predicates.contains(rule.head.predicate.as_str()) {
            acquire_compilation(scope, rule.head.predicate.len() as u64)?;
            predicates.insert(rule.head.predicate.clone());
        }
    }
    acquire_compilation_vector::<String>(scope, predicates.len())?;
    Ok(predicates.into_iter().collect())
}

fn wfs_fixed_names(
    program: &Program,
    predicates: &BTreeSet<String>,
    prefix: &str,
) -> HashMap<String, String> {
    wfs_fixed_names_core(program, predicates, prefix, &mut None)
        .expect("unbounded fixed predicate names have no owner refusal")
}

fn wfs_fixed_names_core(
    program: &Program,
    predicates: &BTreeSet<String>,
    prefix: &str,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<HashMap<String, String>> {
    let reserved_count = program
        .predicates
        .len()
        .checked_add(predicates.len())
        .ok_or_else(|| compilation_allocation_overflow("fixed-name census count overflow"))?;
    let _tree_owner = reserve_compilation_tree::<String, ()>(scope, reserved_count)?;
    let _receipt_storage = match scope.as_deref_mut() {
        Some(scope) => Some(scope.reserve_allocation(
            xlog_logic::compile::push_vector_allocation_bytes::<Arc<dyn Send + Sync>>(
                reserved_count,
            )?,
        )?),
        None => None,
    };
    let mut reserved_string_owners =
        Vec::with_capacity(if scope.is_some() { reserved_count } else { 0 });
    for declaration in &program.predicates {
        if let Some(scope) = scope.as_deref_mut() {
            reserved_string_owners.push(scope.reserve_allocation(declaration.name.len() as u64)?);
        }
    }
    let mut reserved: BTreeSet<String> = program
        .predicates
        .iter()
        .map(|decl| decl.name.clone())
        .collect();
    let mut names = HashMap::new();
    for pred in predicates {
        let mut candidate = compile_temporary(scope, |scope| {
            acquire_compilation_text(scope, format_args!("{prefix}_{pred}"))?;
            Ok(format!("{prefix}_{pred}"))
        })?;
        if reserved.contains(&candidate.value) {
            let mut suffix = 0usize;
            loop {
                let suffixed = compile_temporary(scope, |scope| {
                    acquire_compilation_text(scope, format_args!("{prefix}_{suffix}_{pred}"))?;
                    Ok(format!("{prefix}_{suffix}_{pred}"))
                })?;
                if !reserved.contains(&suffixed.value) {
                    candidate = suffixed;
                    break;
                }
                suffix += 1;
            }
        }
        if let Some(scope) = scope.as_deref_mut() {
            reserved_string_owners.push(scope.reserve_allocation(candidate.value.len() as u64)?);
            if let Some(owner) = candidate._owner.as_ref() {
                scope.retain(Arc::clone(owner))?;
            }
        }
        reserved.insert(candidate.value.clone());
        if names.len() == names.capacity() {
            acquire_compilation(
                scope,
                xlog_logic::compile::hash_allocation_bytes::<String, String>(
                    names.len().checked_add(1).ok_or_else(|| {
                        compilation_allocation_overflow("fixed-name output count overflow")
                    })?,
                )?,
            )?;
        }
        acquire_compilation(scope, pred.len() as u64)?;
        names.insert(pred.clone(), candidate.value);
    }
    Ok(names)
}

fn wfs_plan_combined_schemas(plan: &EpistemicWfsGpuPlan) -> HashMap<String, Schema> {
    wfs_plan_combined_schemas_core(plan, &mut None)
        .expect("unbounded schema collection has no owner refusal")
}

fn insert_compilation_schema(
    schemas: &mut HashMap<String, Schema>,
    name: &str,
    schema: &Schema,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<()> {
    if schemas.contains_key(name) {
        return Ok(());
    }
    if scope.is_some() && schemas.len() == schemas.capacity() {
        acquire_compilation(
            scope,
            xlog_logic::compile::hash_allocation_bytes::<String, Schema>(
                schemas.len().checked_add(1).ok_or_else(|| {
                    compilation_allocation_overflow("compiler schema count overflow")
                })?,
            )?,
        )?;
    }
    acquire_compilation(scope, name.len() as u64)?;
    acquire_compilation(scope, schema.owned_allocation_bytes()?)?;
    schemas.insert(name.to_owned(), schema.clone());
    Ok(())
}

fn insert_compilation_rel_id(
    rel_ids: &mut HashMap<String, RelId>,
    name: &str,
    rel_id: RelId,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<()> {
    if scope.is_some() && !rel_ids.contains_key(name) && rel_ids.len() == rel_ids.capacity() {
        acquire_compilation(
            scope,
            xlog_logic::compile::hash_allocation_bytes::<String, RelId>(
                rel_ids.len().checked_add(1).ok_or_else(|| {
                    compilation_allocation_overflow("compiler relation count overflow")
                })?,
            )?,
        )?;
    }
    acquire_compilation(scope, name.len() as u64)?;
    rel_ids.insert(name.to_owned(), rel_id);
    Ok(())
}

fn wfs_plan_combined_schemas_core(
    plan: &EpistemicWfsGpuPlan,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<HashMap<String, Schema>> {
    let mut schemas = HashMap::new();
    for ordinary in [&plan.overapprox, &plan.lower, &plan.upper] {
        for (name, schema) in &ordinary.schemas {
            insert_compilation_schema(&mut schemas, name, schema, scope)?;
        }
    }
    Ok(schemas)
}

fn g91_plan_combined_schemas(plan: &EpistemicG91CompatibilityGpuPlan) -> HashMap<String, Schema> {
    g91_plan_combined_schemas_core(plan, &mut None)
        .expect("unbounded schema collection has no owner refusal")
}

fn g91_plan_combined_schemas_core(
    plan: &EpistemicG91CompatibilityGpuPlan,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<HashMap<String, Schema>> {
    let mut schemas = HashMap::new();
    for pass in [&plan.upper_bound, &plan.refinement] {
        let pass_schemas =
            compile_temporary(scope, |scope| gpu_evaluation_pass_schemas_core(pass, scope))?;
        for (name, schema) in &pass_schemas.value {
            insert_compilation_schema(&mut schemas, &name, &schema, scope)?;
        }
    }
    Ok(schemas)
}

fn gpu_evaluation_pass_schemas(pass: &GpuEvaluationPass) -> HashMap<String, Schema> {
    gpu_evaluation_pass_schemas_core(pass, &mut None)
        .expect("unbounded schema collection has no owner refusal")
}

fn gpu_evaluation_pass_schemas_core(
    pass: &GpuEvaluationPass,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<HashMap<String, Schema>> {
    match pass {
        GpuEvaluationPass::Ordinary(ordinary) => {
            clone_compilation_schemas(&ordinary.schemas, scope)
        }
        GpuEvaluationPass::Wfs(wfs) => wfs_plan_combined_schemas_core(wfs, scope),
    }
}

fn g91_plan_combined_rel_ids(plan: &EpistemicG91CompatibilityGpuPlan) -> HashMap<String, RelId> {
    g91_plan_combined_rel_ids_core(plan, &mut None)
        .expect("unbounded relation collection has no owner refusal")
}

fn g91_plan_combined_rel_ids_core(
    plan: &EpistemicG91CompatibilityGpuPlan,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<HashMap<String, RelId>> {
    let mut rel_ids = HashMap::new();
    for pass in [&plan.upper_bound, &plan.refinement] {
        let pass_rel_ids =
            compile_temporary(scope, |scope| gpu_evaluation_pass_rel_ids_core(pass, scope))?;
        for (name, rel_id) in &pass_rel_ids.value {
            insert_compilation_rel_id(&mut rel_ids, name, *rel_id, scope)?;
        }
    }
    Ok(rel_ids)
}

fn gpu_evaluation_pass_rel_ids(pass: &GpuEvaluationPass) -> HashMap<String, RelId> {
    gpu_evaluation_pass_rel_ids_core(pass, &mut None)
        .expect("unbounded relation collection has no owner refusal")
}

fn gpu_evaluation_pass_rel_ids_core(
    pass: &GpuEvaluationPass,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<HashMap<String, RelId>> {
    match pass {
        GpuEvaluationPass::Ordinary(ordinary) => {
            clone_compilation_rel_ids(&ordinary.rel_ids, scope)
        }
        GpuEvaluationPass::Wfs(wfs) => wfs_plan_combined_rel_ids_core(wfs, scope),
    }
}

fn wfs_plan_combined_rel_ids(plan: &EpistemicWfsGpuPlan) -> HashMap<String, RelId> {
    wfs_plan_combined_rel_ids_core(plan, &mut None)
        .expect("unbounded relation collection has no owner refusal")
}

fn wfs_plan_combined_rel_ids_core(
    plan: &EpistemicWfsGpuPlan,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<HashMap<String, RelId>> {
    let mut rel_ids = HashMap::new();
    for ordinary in [&plan.overapprox, &plan.lower, &plan.upper] {
        for (name, rel_id) in &ordinary.rel_ids {
            insert_compilation_rel_id(&mut rel_ids, name, *rel_id, scope)?;
        }
    }
    Ok(rel_ids)
}

fn schema_from_pred_decl(
    decl: &xlog_logic::ast::PredDecl,
    domains: &HashMap<String, ScalarType>,
) -> Result<Schema> {
    schema_from_pred_decl_core(decl, domains, &mut None)
}

fn schema_from_pred_decl_core(
    decl: &PredDecl,
    domains: &HashMap<String, ScalarType>,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<Schema> {
    acquire_compilation(scope, decl.owned_allocation_bytes()?)?;
    let columns = decl.schema_columns();
    acquire_compilation_vector::<(String, ScalarType)>(scope, columns.len())?;
    for (index, column) in columns.iter().enumerate() {
        match &column.name {
            Some(name) => acquire_compilation(scope, name.len() as u64)?,
            None => acquire_compilation_text(scope, format_args!("c{index}"))?,
        }
    }
    let resolved = columns
        .iter()
        .enumerate()
        .map(|(idx, column)| {
            let name = column.name.clone().unwrap_or_else(|| format!("c{idx}"));
            resolve_pred_column_type(&decl.name, idx, &column.typ, domains).map(|typ| (name, typ))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Schema::new(resolved))
}

fn resolve_pred_column_type(
    predicate: &str,
    index: usize,
    typ: &TypeRef,
    domains: &HashMap<String, ScalarType>,
) -> Result<ScalarType> {
    match typ {
        TypeRef::Scalar(ty) => Ok(*ty),
        TypeRef::Domain(name) => domains.get(name).copied().ok_or_else(|| {
            XlogError::Compilation(format!(
                "unknown domain alias '{}' in predicate '{}' column {}",
                name, predicate, index
            ))
        }),
        TypeRef::List(_) | TypeRef::Term | TypeRef::Compound | TypeRef::PredRef => {
            Ok(ScalarType::U64)
        }
    }
}

fn schema_from_terms(terms: &[Term]) -> Schema {
    schema_from_terms_core(terms, &mut None)
        .expect("unbounded schema construction has no owner refusal")
}

fn schema_from_terms_core(
    terms: &[Term],
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<Schema> {
    acquire_compilation_vector::<(String, ScalarType)>(scope, terms.len())?;
    for index in 0..terms.len() {
        acquire_compilation_text(scope, format_args!("c{index}"))?;
    }
    let columns = terms
        .iter()
        .enumerate()
        .map(|(idx, term)| (format!("c{idx}"), term.inferred_scalar_type()))
        .collect();
    Ok(Schema::new(columns))
}

fn reserve_compilation_tree<K, V>(
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
    count: usize,
) -> Result<Option<Arc<dyn Send + Sync>>> {
    match scope.as_deref_mut() {
        Some(scope) => {
            let bytes = (0..count).try_fold(0u64, |bytes, length| {
                bytes
                    .checked_add(xlog_logic::compile::btree_insert_allocation_bytes::<K, V>(
                        length,
                    )?)
                    .ok_or_else(|| {
                        compilation_allocation_overflow("compiler tree allocation extent overflow")
                    })
            })?;
            Ok(Some(scope.reserve_allocation(bytes)?))
        }
        None => Ok(None),
    }
}

fn acquire_compilation_tree<K, V>(
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
    count: usize,
) -> Result<()> {
    if let Some(owner) = reserve_compilation_tree::<K, V>(scope, count)? {
        scope
            .as_deref_mut()
            .expect("tree receipt has its original scope")
            .retain(owner)?;
    }
    Ok(())
}

fn desugar_shared_variable_epistemic_constraints_core(
    mut program: Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<Program> {
    let mut has_candidate = false;
    for constraint in &program.constraints {
        if constraint
            .body
            .iter()
            .any(|lit| matches!(lit, BodyLiteral::Epistemic(_)))
            && constraint_has_shared_variable_core(&constraint.body, scope)?
        {
            has_candidate = true;
            break;
        }
    }
    if !has_candidate {
        return Ok(program);
    }
    // Any predicate that is modal-derived, participates in a non-monotone cycle
    // (negative/aggregate SCC where WFS `L != U`), or transitively depends on one
    // may violate `know p == possible p == p`. Ordinaryizing constraints touching
    // such predicates would be UNSOUND.
    let non_crisp = xlog_logic::non_crisp_epistemic_predicates(&program);
    let _modal_owner = reserve_compilation_tree::<String, ()>(scope, non_crisp.len())?;
    for pred in &non_crisp {
        acquire_compilation(scope, pred.len() as u64)?;
    }
    let mut extraction_rules: Vec<Rule> = Vec::new();
    let mut counter = 0usize;
    for constraint in &mut program.constraints {
        let has_epistemic = constraint
            .body
            .iter()
            .any(|lit| matches!(lit, BodyLiteral::Epistemic(_)));
        if !has_epistemic || !constraint_has_shared_variable_core(&constraint.body, scope)? {
            continue;
        }
        // Sound only when EVERY referenced predicate in the constraint is crisp
        // (`know p == possible p == p`).
        let references_non_crisp = constraint.body.iter().any(|lit| {
            lit.atom()
                .is_some_and(|atom| non_crisp.contains(&atom.predicate))
        });
        if references_non_crisp {
            continue;
        }
        let distinct = distinct_body_variables_core(&constraint.body, scope)?;
        acquire_compilation_text(scope, format_args!("__epi_join_{counter}"))?;
        let helper = format!("__epi_join_{counter}");
        counter += 1;
        acquire_compilation_vector::<Term>(scope, distinct.len())?;
        for variable in &distinct {
            acquire_compilation(scope, variable.len() as u64)?;
        }
        let helper_terms: Vec<Term> = distinct.iter().map(|v| Term::Variable(v.clone())).collect();
        acquire_compilation_vector::<BodyLiteral>(scope, constraint.body.len())?;
        for literal in &constraint.body {
            acquire_compilation(scope, literal.owned_allocation_bytes()?)?;
        }
        let helper_body: Vec<BodyLiteral> = constraint
            .body
            .iter()
            .map(ordinaryize_modal_literal)
            .collect();
        if extraction_rules.len() == extraction_rules.capacity() {
            acquire_compilation_vector::<Rule>(
                scope,
                extraction_rules.len().checked_add(1).ok_or_else(|| {
                    compilation_allocation_overflow("constraint extraction rule count overflow")
                })?,
            )?;
        }
        acquire_compilation(scope, helper.len() as u64)?;
        acquire_compilation_vector::<Term>(scope, helper_terms.len())?;
        for term in &helper_terms {
            acquire_compilation(scope, term.owned_allocation_bytes()?)?;
        }
        extraction_rules.push(Rule {
            head: Atom {
                predicate: helper.clone(),
                terms: helper_terms.clone(),
            },
            body: helper_body,
        });
        // Replace the whole constraint with a single-occurrence modal over the join helper.
        acquire_compilation_vector::<BodyLiteral>(scope, 1)?;
        constraint.body = vec![BodyLiteral::Epistemic(EpistemicLiteral {
            op: EpistemicOp::Know,
            negated: false,
            atom: Atom {
                predicate: helper,
                terms: helper_terms,
            },
        })];
    }
    drop(non_crisp);
    if program.rules.capacity().saturating_sub(program.rules.len()) < extraction_rules.len() {
        acquire_compilation_vector::<Rule>(
            scope,
            program
                .rules
                .len()
                .checked_add(extraction_rules.len())
                .ok_or_else(|| compilation_allocation_overflow("normalized rule count overflow"))?,
        )?;
    }
    program.rules.extend(extraction_rules);
    Ok(program)
}

/// Replace a modal literal with its ordinary counterpart (`know/possible r` -> `r`,
/// `not know/possible r` -> `not r`); non-modal literals are returned unchanged. Sound for
/// the shared-variable constraint desugaring when the modal target is non-modal-derived,
/// where `know r == possible r == r`.
fn ordinaryize_modal_literal(lit: &BodyLiteral) -> BodyLiteral {
    match lit {
        BodyLiteral::Epistemic(e) if e.negated => BodyLiteral::Negated(e.atom.clone()),
        BodyLiteral::Epistemic(e) => BodyLiteral::Positive(e.atom.clone()),
        other => other.clone(),
    }
}

fn constraint_has_shared_variable_core(
    body: &[BodyLiteral],
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<bool> {
    let count = body
        .iter()
        .filter_map(BodyLiteral::atom)
        .try_fold(0usize, |count, atom| {
            count.checked_add(atom.terms.len()).ok_or_else(|| {
                compilation_allocation_overflow("constraint variable count overflow")
            })
        })?;
    let _counts_owner = reserve_compilation_tree::<&str, usize>(scope, count)?;
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for lit in body {
        if let Some(atom) = lit.atom() {
            for term in &atom.terms {
                if let Term::Variable(name) = term {
                    *counts.entry(name.as_str()).or_insert(0) += 1;
                }
            }
        }
    }
    Ok(counts.values().any(|&count| count > 1))
}

fn distinct_body_variables_core(
    body: &[BodyLiteral],
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<Vec<String>> {
    let count = body
        .iter()
        .filter_map(BodyLiteral::atom)
        .try_fold(0usize, |count, atom| {
            count.checked_add(atom.terms.len()).ok_or_else(|| {
                compilation_allocation_overflow("constraint variable count overflow")
            })
        })?;
    let _seen_owner = reserve_compilation_tree::<&str, ()>(scope, count)?;
    let mut seen = BTreeSet::new();
    let mut order = Vec::new();
    for lit in body {
        if let Some(atom) = lit.atom() {
            for term in &atom.terms {
                if let Term::Variable(name) = term {
                    if seen.insert(name.as_str()) {
                        acquire_compilation(scope, name.len() as u64)?;
                        if order.len() == order.capacity() {
                            acquire_compilation_vector::<String>(
                                scope,
                                order.len().checked_add(1).ok_or_else(|| {
                                    compilation_allocation_overflow(
                                        "constraint variable count overflow",
                                    )
                                })?,
                            )?;
                        }
                        order.push(name.clone());
                    }
                }
            }
        }
    }
    Ok(order)
}

fn augment_same_name_multi_arity_schemas(
    program: &Program,
    schemas: &mut HashMap<String, Schema>,
) -> Result<()> {
    augment_same_name_multi_arity_schemas_core(program, schemas, &mut None)
}

fn augment_same_name_multi_arity_schemas_core(
    program: &Program,
    schemas: &mut HashMap<String, Schema>,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<()> {
    let predicates = compile_temporary(scope, |scope| {
        Ok(if program_has_epistemic_literals(program) {
            match scope.as_deref_mut() {
            Some(scope) => xlog_logic::epistemic::epistemic_extensional_multi_arity_predicates_with_allocation_owner(program, scope)?,
            None => epistemic_extensional_multi_arity_predicates(program),
        }
        } else {
            let arities = predicate_arities_core(program, scope)?;
            acquire_compilation_tree::<String, ()>(scope, arities.len())?;
            arities
                .into_iter()
                .filter_map(|(predicate, arities)| (arities.len() > 1).then_some(predicate))
                .collect()
        })
    })?;
    let domains = compile_temporary(scope, |scope| {
        acquire_compilation(
            scope,
            xlog_logic::compile::hash_allocation_bytes::<String, ScalarType>(
                program.domains.len(),
            )?,
        )?;
        for domain in &program.domains {
            acquire_compilation(scope, domain.name.len() as u64)?;
        }
        Ok(program
            .domains
            .iter()
            .map(|domain| (domain.name.clone(), domain.typ))
            .collect::<HashMap<String, ScalarType>>())
    })?;

    for decl in &program.predicates {
        if !predicates.value.contains(&decl.name) {
            continue;
        }
        acquire_compilation_text(scope, format_args!("{}/{}", decl.name, decl.arity()))?;
        let key = arity_qualified_name(&decl.name, decl.arity());
        let schema = schema_from_pred_decl_core(decl, &domains.value, scope)?;
        if scope.is_some() && !schemas.contains_key(&key) && schemas.len() == schemas.capacity() {
            acquire_compilation(
                scope,
                xlog_logic::compile::hash_allocation_bytes::<String, Schema>(
                    schemas
                        .len()
                        .checked_add(1)
                        .ok_or_else(|| compilation_allocation_overflow("schema count overflow"))?,
                )?,
            )?;
        }
        schemas.insert(key, schema);
    }

    for fact in program.facts() {
        let pred = fact.head.predicate.as_str();
        let arity = fact.head.terms.len();
        if !predicates.value.contains(pred) {
            continue;
        }
        acquire_compilation_text(scope, format_args!("{pred}/{arity}"))?;
        let key = arity_qualified_name(pred, arity);
        if !schemas.contains_key(&key) {
            let schema = schema_from_terms_core(&fact.head.terms, scope)?;
            if scope.is_some() && schemas.len() == schemas.capacity() {
                acquire_compilation(
                    scope,
                    xlog_logic::compile::hash_allocation_bytes::<String, Schema>(
                        schemas.len().checked_add(1).ok_or_else(|| {
                            compilation_allocation_overflow("schema count overflow")
                        })?,
                    )?,
                )?;
            }
            schemas.insert(key, schema);
        }
    }

    for rule in &program.rules {
        augment_atom_schema_if_needed_core(&rule.head, &predicates.value, schemas, scope)?;
        for literal in &rule.body {
            match literal {
                BodyLiteral::Positive(atom) | BodyLiteral::Negated(atom) => {
                    augment_atom_schema_if_needed_core(atom, &predicates.value, schemas, scope)?;
                }
                BodyLiteral::Epistemic(epistemic) => {
                    augment_atom_schema_if_needed_core(
                        &epistemic.atom,
                        &predicates.value,
                        schemas,
                        scope,
                    )?;
                }
                BodyLiteral::Comparison(_) | BodyLiteral::IsExpr(_) | BodyLiteral::Univ(_) => {}
            }
        }
    }

    for query in &program.queries {
        augment_atom_schema_if_needed_core(&query.atom, &predicates.value, schemas, scope)?;
    }

    Ok(())
}

/// Arity-qualify same-name multi-arity predicates; `None` when the program has
/// no such overloads (the caller then compiles `program` itself, unchanged).
fn qualify_same_name_multi_arity_program(program: &Program) -> Option<Program> {
    qualify_same_name_multi_arity_program_core(program, &mut None)
        .expect("unbounded arity qualification has no owner refusal")
}

fn qualify_same_name_multi_arity_program_core(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<Option<Program>> {
    let overloaded = compile_temporary(scope, |scope| {
        let arities = predicate_arities_core(program, scope)?;
        acquire_compilation_tree::<String, ()>(scope, arities.len())?;
        Ok(arities
            .into_iter()
            .filter_map(|(predicate, arities)| (arities.len() > 1).then_some(predicate))
            .collect::<BTreeSet<_>>())
    })?;
    if overloaded.value.is_empty() {
        return Ok(None);
    }

    acquire_compilation(scope, program.owned_allocation_bytes()?)?;
    let mut qualified = program.clone();
    for declaration in &mut qualified.predicates {
        if overloaded.value.contains(&declaration.name) {
            acquire_compilation_text(
                scope,
                format_args!("{}/{}", declaration.name, declaration.arity()),
            )?;
            declaration.name = arity_qualified_name(&declaration.name, declaration.arity());
        }
    }
    for rule in &mut qualified.rules {
        qualify_atom_arity_core(&mut rule.head, &overloaded.value, scope)?;
        qualify_body_literal_arities_core(&mut rule.body, &overloaded.value, scope)?;
    }
    for constraint in &mut qualified.constraints {
        qualify_body_literal_arities_core(&mut constraint.body, &overloaded.value, scope)?;
    }
    for query in &mut qualified.queries {
        qualify_atom_arity_core(&mut query.atom, &overloaded.value, scope)?;
    }
    Ok(Some(qualified))
}

fn qualify_body_literal_arities(literals: &mut [BodyLiteral], overloaded: &BTreeSet<String>) {
    qualify_body_literal_arities_core(literals, overloaded, &mut None)
        .expect("unbounded arity qualification has no owner refusal")
}

fn qualify_body_literal_arities_core(
    literals: &mut [BodyLiteral],
    overloaded: &BTreeSet<String>,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<()> {
    for literal in literals {
        match literal {
            BodyLiteral::Positive(atom) | BodyLiteral::Negated(atom) => {
                qualify_atom_arity_core(atom, overloaded, scope)?;
            }
            BodyLiteral::Epistemic(epistemic) => {
                qualify_atom_arity_core(&mut epistemic.atom, overloaded, scope)?;
            }
            BodyLiteral::Comparison(_) | BodyLiteral::IsExpr(_) | BodyLiteral::Univ(_) => {}
        }
    }
    Ok(())
}

fn qualify_atom_arity(atom: &mut Atom, overloaded: &BTreeSet<String>) {
    qualify_atom_arity_core(atom, overloaded, &mut None)
        .expect("unbounded arity qualification has no owner refusal")
}

fn qualify_atom_arity_core(
    atom: &mut Atom,
    overloaded: &BTreeSet<String>,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<()> {
    if overloaded.contains(&atom.predicate) {
        acquire_compilation_text(
            scope,
            format_args!("{}/{}", atom.predicate, atom.terms.len()),
        )?;
        atom.predicate = arity_qualified_name(&atom.predicate, atom.terms.len());
    }
    Ok(())
}

fn augment_atom_schema_if_needed(
    atom: &Atom,
    predicates: &BTreeSet<String>,
    schemas: &mut HashMap<String, Schema>,
) {
    augment_atom_schema_if_needed_core(atom, predicates, schemas, &mut None)
        .expect("unbounded schema augmentation has no owner refusal")
}

fn augment_atom_schema_if_needed_core(
    atom: &Atom,
    predicates: &BTreeSet<String>,
    schemas: &mut HashMap<String, Schema>,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<()> {
    if !predicates.contains(&atom.predicate) {
        return Ok(());
    }
    acquire_compilation_text(
        scope,
        format_args!("{}/{}", atom.predicate, atom.terms.len()),
    )?;
    let key = arity_qualified_name(&atom.predicate, atom.terms.len());
    if !schemas.contains_key(&key) {
        let schema = schema_from_terms_core(&atom.terms, scope)?;
        if scope.is_some() && schemas.len() == schemas.capacity() {
            acquire_compilation(
                scope,
                xlog_logic::compile::hash_allocation_bytes::<String, Schema>(
                    schemas
                        .len()
                        .checked_add(1)
                        .ok_or_else(|| compilation_allocation_overflow("schema count overflow"))?,
                )?,
            )?;
        }
        schemas.insert(key, schema);
    }
    Ok(())
}

fn predicate_arities(program: &Program) -> HashMap<String, BTreeSet<usize>> {
    predicate_arities_core(program, &mut None).expect("unbounded arity census has no owner refusal")
}

fn predicate_arities_core(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<HashMap<String, BTreeSet<usize>>> {
    let mut arities = HashMap::new();
    for decl in &program.predicates {
        add_predicate_arity_core(&mut arities, &decl.name, decl.arity(), scope)?;
    }
    for rule in &program.rules {
        add_predicate_arity_core(
            &mut arities,
            &rule.head.predicate,
            rule.head.terms.len(),
            scope,
        )?;
        for literal in &rule.body {
            match literal {
                BodyLiteral::Positive(atom) | BodyLiteral::Negated(atom) => {
                    add_predicate_arity_core(
                        &mut arities,
                        &atom.predicate,
                        atom.terms.len(),
                        scope,
                    )?;
                }
                BodyLiteral::Epistemic(epistemic) => {
                    add_predicate_arity_core(
                        &mut arities,
                        &epistemic.atom.predicate,
                        epistemic.atom.terms.len(),
                        scope,
                    )?;
                }
                BodyLiteral::Comparison(_) | BodyLiteral::IsExpr(_) | BodyLiteral::Univ(_) => {}
            }
        }
    }
    for query in &program.queries {
        add_predicate_arity_core(
            &mut arities,
            &query.atom.predicate,
            query.atom.terms.len(),
            scope,
        )?;
    }
    for constraint in &program.constraints {
        for literal in &constraint.body {
            match literal {
                BodyLiteral::Positive(atom) | BodyLiteral::Negated(atom) => {
                    add_predicate_arity_core(
                        &mut arities,
                        &atom.predicate,
                        atom.terms.len(),
                        scope,
                    )?;
                }
                BodyLiteral::Epistemic(epistemic) => {
                    add_predicate_arity_core(
                        &mut arities,
                        &epistemic.atom.predicate,
                        epistemic.atom.terms.len(),
                        scope,
                    )?;
                }
                BodyLiteral::Comparison(_) | BodyLiteral::IsExpr(_) | BodyLiteral::Univ(_) => {}
            }
        }
    }
    Ok(arities)
}

fn add_predicate_arity(
    arities: &mut HashMap<String, BTreeSet<usize>>,
    predicate: &str,
    arity: usize,
) {
    add_predicate_arity_core(arities, predicate, arity, &mut None)
        .expect("unbounded arity census has no owner refusal")
}

fn add_predicate_arity_core(
    arities: &mut HashMap<String, BTreeSet<usize>>,
    predicate: &str,
    arity: usize,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<()> {
    if scope.is_some() && !arities.contains_key(predicate) && arities.len() == arities.capacity() {
        acquire_compilation(
            scope,
            xlog_logic::compile::hash_allocation_bytes::<String, BTreeSet<usize>>(
                arities.len().checked_add(1).ok_or_else(|| {
                    compilation_allocation_overflow("arity census count overflow")
                })?,
            )?,
        )?;
    }
    let set = arities.get(predicate);
    if scope.is_some() && set.is_none_or(|arities| !arities.contains(&arity)) {
        acquire_compilation(
            scope,
            xlog_logic::compile::btree_insert_allocation_bytes::<usize, ()>(
                set.map_or(0, BTreeSet::len),
            )?,
        )?;
    }
    acquire_compilation(scope, predicate.len() as u64)?;
    arities
        .entry(predicate.to_string())
        .or_default()
        .insert(arity);
    Ok(())
}

fn arity_qualified_name(predicate: &str, arity: usize) -> String {
    format!("{predicate}/{arity}")
}

fn program_has_epistemic_literals(program: &Program) -> bool {
    program.rules.iter().any(|rule| {
        rule.body
            .iter()
            .any(|lit| matches!(lit, BodyLiteral::Epistemic(_)))
    }) || program.constraints.iter().any(|constraint| {
        constraint
            .body
            .iter()
            .any(|lit| matches!(lit, BodyLiteral::Epistemic(_)))
    })
}

fn epistemic_output_head_predicate_count(program: &Program) -> usize {
    epistemic_output_head_predicate_count_core(program, &mut None)
        .expect("unbounded output-head census has no owner refusal")
}

fn epistemic_output_head_predicate_count_core(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<usize> {
    let _heads_owner = reserve_compilation_tree::<&str, ()>(scope, program.rules.len())?;
    Ok(program
        .rules
        .iter()
        .filter(|rule| {
            rule.body
                .iter()
                .any(|lit| matches!(lit, BodyLiteral::Epistemic(_)))
        })
        .map(|rule| rule.head.predicate.as_str())
        .collect::<BTreeSet<_>>()
        .len())
}

/// The user-visible output head predicate(s) of a stratum's epistemic-bearing
/// rules. For a recursive stratum (`reach :- reach, know a`) this is the recursive
/// head whose materialized relation is the stratum's output.
fn epistemic_stratum_output_heads(program: &Program) -> Vec<String> {
    epistemic_stratum_output_heads_core(program, &mut None)
        .expect("unbounded output-head collection has no owner refusal")
}

fn epistemic_stratum_output_heads_core(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<Vec<String>> {
    let _heads_owner = reserve_compilation_tree::<String, ()>(scope, program.rules.len())?;
    acquire_compilation_vector::<String>(scope, program.rules.len())?;
    for rule in &program.rules {
        if rule
            .body
            .iter()
            .any(|literal| matches!(literal, BodyLiteral::Epistemic(_)))
        {
            acquire_compilation(scope, rule.head.predicate.len() as u64)?;
        }
    }
    Ok(program
        .rules
        .iter()
        .filter(|rule| {
            rule.body
                .iter()
                .any(|lit| matches!(lit, BodyLiteral::Epistemic(_)))
        })
        .map(|rule| rule.head.predicate.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect())
}

fn epistemic_relation_ids(plan: &LogicExecutionPlan) -> Result<HashMap<String, RelId>> {
    epistemic_relation_ids_core(plan, &mut None)
}

fn epistemic_relation_ids_core(
    plan: &LogicExecutionPlan,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<HashMap<String, RelId>> {
    let mut rel_ids = HashMap::new();
    match plan {
        LogicExecutionPlan::EpistemicSingle(executable) => {
            for (name, rel_id) in &executable.relation_ids {
                insert_epistemic_relation_id_core(&mut rel_ids, name, *rel_id, scope)?;
            }
        }
        LogicExecutionPlan::EpistemicSplit(split) => {
            for component in &split.components {
                for (name, rel_id) in &component.executable.relation_ids {
                    insert_epistemic_relation_id_core(&mut rel_ids, name, *rel_id, scope)?;
                }
            }
        }
        LogicExecutionPlan::EpistemicStratified(stratified) => {
            for stratum in &stratified.strata {
                match &stratum.plan {
                    StratumPlanKind::Single(executable) => {
                        for (name, rel_id) in &executable.relation_ids {
                            // Each stratum is a distinct sub-program compiled with a
                            // fresh compiler, so relation ids legitimately differ
                            // across strata; keep the last writer per name.
                            insert_compilation_rel_id(&mut rel_ids, name, *rel_id, scope)?;
                        }
                    }
                    StratumPlanKind::Split(split) => {
                        for component in &split.components {
                            for (name, rel_id) in &component.executable.relation_ids {
                                insert_compilation_rel_id(&mut rel_ids, name, *rel_id, scope)?;
                            }
                        }
                    }
                    // An ordinary (Case-A recursive) stratum carries no epistemic
                    // relation-id map; its relations are owned by its own ordinary
                    // RIR plan and surfaced from the store after execution.
                    StratumPlanKind::Ordinary { .. } => {}
                }
            }
        }
        LogicExecutionPlan::EpistemicWfsGpu(wfs) => {
            for plan in [&wfs.overapprox, &wfs.lower, &wfs.upper] {
                for (name, rel_id) in &plan.rel_ids {
                    insert_compilation_rel_id(&mut rel_ids, name, *rel_id, scope)?;
                }
            }
        }
        LogicExecutionPlan::EpistemicG91Compatibility(g91) => {
            for pass in [&g91.upper_bound, &g91.refinement] {
                for (name, rel_id) in gpu_evaluation_pass_rel_ids_core(pass, scope)? {
                    insert_compilation_rel_id(&mut rel_ids, &name, rel_id, scope)?;
                }
            }
        }
        LogicExecutionPlan::Ordinary(_) => {}
    }
    Ok(rel_ids)
}

fn insert_epistemic_relation_id(
    rel_ids: &mut HashMap<String, RelId>,
    name: &str,
    rel_id: RelId,
) -> Result<()> {
    insert_epistemic_relation_id_core(rel_ids, name, rel_id, &mut None)
}

fn insert_epistemic_relation_id_core(
    rel_ids: &mut HashMap<String, RelId>,
    name: &str,
    rel_id: RelId,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<()> {
    if let Some(previous) = rel_ids.get(name).copied() {
        if previous != rel_id {
            return Err(compilation_diagnostic(
                scope,
                format_args!(
                    "epistemic split components assigned conflicting relation ids for {name}: \
                 {previous:?} vs {rel_id:?}"
                ),
            )?);
        }
    }
    insert_compilation_rel_id(rel_ids, name, rel_id, scope)?;
    Ok(())
}

fn capacities_for_epistemic_executable(
    executable: &EpistemicExecutablePlan,
) -> Result<EpistemicGpuWorkspaceCapacities> {
    let literal_count = executable.gpu_plan.epistemic_literals.len();
    let max_candidates = 1usize.checked_shl(literal_count as u32).ok_or_else(|| {
        XlogError::UnsupportedEpistemicConstruct {
            construct: "epistemic GPU execution candidate generation".to_string(),
            context: format!("literal count {literal_count} exceeds target pointer width"),
        }
    })?;
    Ok(EpistemicGpuWorkspaceCapacities {
        max_candidates,
        max_worlds: 1,
        max_models_per_reduction: DEFAULT_EPISTEMIC_MAX_MODELS_PER_REDUCTION,
    })
}

fn capacities_for_epistemic_split(
    split: &EpistemicSplitExecutablePlan,
) -> Result<EpistemicGpuWorkspaceCapacities> {
    let mut capacities = EpistemicGpuWorkspaceCapacities {
        max_candidates: 1,
        max_worlds: 1,
        max_models_per_reduction: DEFAULT_EPISTEMIC_MAX_MODELS_PER_REDUCTION,
    };
    for component in &split.components {
        let component_capacities = capacities_for_epistemic_executable(&component.executable)?;
        capacities.max_candidates = capacities
            .max_candidates
            .max(component_capacities.max_candidates);
    }
    Ok(capacities)
}

fn epistemic_output_relation_name(executable: &EpistemicExecutablePlan) -> Result<String> {
    executable
        .gpu_plan
        .reductions
        .last()
        .map(|reduction| reduction.head_predicate.clone())
        .ok_or_else(|| XlogError::UnsupportedEpistemicConstruct {
            construct: "epistemic GPU reduced output".to_string(),
            context: "executable plan has no epistemic reductions".to_string(),
        })
}

fn epistemic_buffer_to_query_result(relation_name: String, buffer: CudaBuffer) -> LogicQueryResult {
    let schema = buffer.schema();
    let columns = schema
        .columns
        .iter()
        .map(|(name, _)| name.clone())
        .collect();
    let sort_labels = schema.sort_labels().to_vec();
    LogicQueryResult {
        relation_name,
        columns,
        sort_labels,
        buffer,
    }
}

/// Convert an epistemic GPU execution result into one query result per output head.
///
/// `primary_relation_name` is the primary head (from `final_output`). A
/// JOINT-SOLVED coalesced multi-head component also carries
/// `additional_head_outputs`, each materialized against the SAME accepted world
/// view; every coupled head becomes its own query result so `xlog run` displays
/// all coupled epistemic outputs.
fn epistemic_result_to_query_results(
    primary_relation_name: String,
    result: EpistemicGpuExecutionResult,
) -> Vec<LogicQueryResult> {
    let mut results = Vec::with_capacity(1 + result.additional_head_outputs.len());
    for (head, buffer) in result.additional_head_outputs {
        results.push(epistemic_buffer_to_query_result(head, buffer));
    }
    results.push(epistemic_buffer_to_query_result(
        primary_relation_name,
        result.final_output,
    ));
    results
}

fn is_user_visible_relation(name: &str) -> bool {
    !name.starts_with("__")
}

/// Detach intra-store shallow aliases (such as `__xlog_query_*` scan outputs or
/// executor-cached empty templates) before exposing a freshly materialized store.
///
/// Internal (`__*`) relations sort first (`false < true`) and are privatized via
/// [`RelationStore::try_get_mut`] so the user predicates they reference drop back
/// to exclusive ownership without copying user tables or bumping their versions.
fn detach_shared_store_aliases(store: &mut RelationStore) -> Result<()> {
    let mut shared_names: Vec<(bool, String)> = store
        .names()
        .filter(|name| store.is_cow_shared(name))
        .map(|name| (is_user_visible_relation(name), name.to_owned()))
        .collect();
    shared_names.sort_unstable();
    for (_, name) in shared_names {
        if store.is_cow_shared(&name) {
            let _ = store.try_get_mut(&name)?;
        }
    }
    Ok(())
}

fn is_list_helper_relation(name: &str) -> bool {
    name.starts_with("__xlog_list_")
}

fn relation_clone_error(context: String, error: XlogError) -> XlogError {
    match error {
        XlogError::ResourceExhausted {
            context: source_context,
            estimated_bytes,
            budget_bytes,
        } => XlogError::ResourceExhausted {
            context: format!("{context}: {source_context}"),
            estimated_bytes,
            budget_bytes,
        },
        XlogError::Kernel(message) => XlogError::Kernel(format!("{context}: {message}")),
        error => error,
    }
}

fn logic_delta_report(
    stats: DeltaRecomputeStats,
    insert_rows: u64,
    delete_rows: u64,
) -> LogicDeltaReport {
    LogicDeltaReport {
        input_delta_count: stats.changed_relations,
        changed_relations: stats.changed_relations,
        changed_relation_names: Vec::new(),
        insert_rows,
        delete_rows,
        has_deletes: stats.has_deletes,
        affected_sccs: stats.affected_sccs,
        recomputed_sccs: stats.recomputed_sccs,
        incremental_sccs: stats.incremental_sccs,
        coalesced_insert_rows: insert_rows,
        coalesced_delete_rows: delete_rows,
        canceled_rows: 0,
        planner_telemetry: DeltaPlannerTelemetry::default(),
        debug_trace: Vec::new(),
    }
}

fn no_op_delta_report(seed: PreparedRelationDeltaReportSeed) -> LogicDeltaReport {
    LogicDeltaReport {
        input_delta_count: seed.input_delta_count,
        changed_relations: 0,
        changed_relation_names: Vec::new(),
        insert_rows: 0,
        delete_rows: 0,
        has_deletes: false,
        affected_sccs: 0,
        recomputed_sccs: 0,
        incremental_sccs: 0,
        coalesced_insert_rows: 0,
        coalesced_delete_rows: 0,
        canceled_rows: seed.canceled_rows,
        planner_telemetry: DeltaPlannerTelemetry {
            fallback_decision: "no_op".to_string(),
            ..DeltaPlannerTelemetry::default()
        },
        debug_trace: vec![format!("canceled_rows={}", seed.canceled_rows)],
    }
}

fn delta_debug_trace(report: &LogicDeltaReport) -> Vec<String> {
    vec![
        format!("changed_relation_names={:?}", report.changed_relation_names),
        format!("affected_sccs={}", report.affected_sccs),
        format!("recomputed_sccs={}", report.recomputed_sccs),
        format!("incremental_sccs={}", report.incremental_sccs),
        format!("insert_rows={}", report.insert_rows),
        format!("delete_rows={}", report.delete_rows),
        format!(
            "planner_fallback_decision={}",
            report.planner_telemetry.fallback_decision
        ),
        format!(
            "estimated_delta_speedup={:?}",
            report.planner_telemetry.estimated_delta_speedup
        ),
    ]
}

fn buffers_gpu_set_equivalent(
    provider: &CudaKernelProvider,
    left: &CudaBuffer,
    right: &CudaBuffer,
) -> Result<bool> {
    if left.schema() != right.schema() {
        return Ok(false);
    }
    let left_rows = provider.device_row_count(left)?;
    let right_rows = provider.device_row_count(right)?;
    if left_rows != right_rows {
        return Ok(false);
    }

    let left_minus_right = provider.diff_full_row(left, right)?;
    if provider.device_row_count(&left_minus_right)? != 0 {
        return Ok(false);
    }
    let right_minus_left = provider.diff_full_row(right, left)?;
    Ok(provider.device_row_count(&right_minus_left)? == 0)
}

fn delta_row_counts(
    provider: &CudaKernelProvider,
    deltas: &HashMap<String, RelationDelta>,
) -> Result<(u64, u64)> {
    let (mut inserts, mut deletes) = (0, 0);
    for delta in deltas.values() {
        if let Some(insert) = &delta.insert {
            inserts += provider.validated_logical_row_count(insert)? as u64;
        }
        if let Some(delete) = &delta.delete {
            deletes += provider.validated_logical_row_count(delete)? as u64;
        }
    }
    Ok((inserts, deletes))
}

fn ensure_schema_type_compatible(expected: &Schema, actual: &Schema) -> Result<()> {
    if expected.arity() != actual.arity() {
        return Err(XlogError::Execution(format!(
            "Expected {} columns, got {}",
            expected.arity(),
            actual.arity()
        )));
    }
    for i in 0..expected.arity() {
        let exp = expected.column_type(i).ok_or_else(|| {
            XlogError::Execution(format!("Missing expected type for column {}", i))
        })?;
        let act = actual
            .column_type(i)
            .ok_or_else(|| XlogError::Execution(format!("Missing actual type for column {}", i)))?;
        if exp != act {
            return Err(XlogError::Execution(format!(
                "Column {} type mismatch: expected {:?}, got {:?}",
                i, exp, act
            )));
        }
    }
    Ok(())
}

fn query_output_vars(Query { atom }: &Query) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for term in &atom.terms {
        for name in term.variables() {
            if seen.insert(name) {
                out.push(name.to_string());
            }
        }
    }
    out
}

// --------------------------------------------------------------------------- //
// Epistemic-plan / EIR JSON dump
// --------------------------------------------------------------------------- //

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Deterministic 64-bit FNV-1a hash of a string (stable across runs/processes,
/// unlike `std::hash::DefaultHasher` which is randomized). Used as the stable
/// epistemic plan id so two dumps of the same plan compare equal.
fn fnv1a_64(s: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Extract every `know`/`possible` literal (with negation) from a program's EIR.
/// Used to retain epistemic provenance when a Case-A recursive reduction lowers the
/// program to an ordinary executable plan.
fn collect_eir_epistemic_literals(program: &Program) -> Vec<xlog_ir::EirEpistemicLiteral> {
    collect_eir_epistemic_literals_core(program, &mut None)
        .expect("unbounded EIR collection has no owner refusal")
}

fn collect_eir_epistemic_literals_core(
    program: &Program,
    scope: &mut Option<&mut CompilationAllocationScope<'_>>,
) -> Result<Vec<xlog_ir::EirEpistemicLiteral>> {
    let mut lits = Vec::new();
    let eir = compile_temporary(scope, |scope| {
        Ok(match scope.as_deref_mut() {
            Some(scope) => Some(xlog_logic::eir::build_eir_with_allocation_owner(
                program, scope,
            )?),
            None => xlog_logic::build_eir(program).ok(),
        })
    })?;
    if let Some(eir) = eir.value.as_ref() {
        for rule in &eir.rules {
            for lit in &rule.body {
                if let xlog_ir::EirBodyLiteral::Epistemic(e) = lit {
                    if lits.len() == lits.capacity() {
                        acquire_compilation_vector::<xlog_ir::EirEpistemicLiteral>(
                            scope,
                            lits.len().checked_add(1).ok_or_else(|| {
                                compilation_allocation_overflow(
                                    "epistemic provenance count overflow",
                                )
                            })?,
                        )?;
                    }
                    acquire_compilation(scope, e.atom.predicate.len() as u64)?;
                    acquire_compilation_vector::<xlog_ir::EirTerm>(scope, e.atom.terms.len())?;
                    for term in &e.atom.terms {
                        acquire_compilation(
                            scope,
                            xlog_logic::eir::term_clone_allocation_bytes(term)?,
                        )?;
                    }
                    lits.push(e.clone());
                }
            }
        }
    }
    Ok(lits)
}

/// JSON summary for an epistemic source that reduced to a high-level recursive
/// execution plan without single-pass epistemic GPU candidate units. Case-A/B
/// stratified reductions use the ordinary semi-naive engine; cyclic negated-modal
/// reductions use the GPU-backed WFS alternating-fixpoint plan. In both cases the
/// modal literals and the fail-closed GPU execution policy are recorded.
fn epistemic_provenance_summary_json(
    plan_kind: &str,
    prov: &EpistemicProvenance,
    max_iterations: Option<usize>,
    wfs: Option<&EpistemicWfsGpuPlan>,
) -> String {
    let literals = prov
        .literals
        .iter()
        .map(epistemic_literal_json)
        .collect::<Vec<_>>()
        .join(",");
    let wfs_fixed_relations = wfs
        .map(wfs_fixed_relations_json)
        .unwrap_or_else(|| "null".to_string());
    let wfs_convergence_predicates = wfs
        .map(wfs_convergence_predicates_json)
        .unwrap_or_else(|| "null".to_string());
    let wfs_gpu_passes = if wfs.is_some() {
        "[\"overapprox\",\"lower\",\"upper\"]"
    } else {
        "null"
    };
    let body = format!(
        "{{\"plan_kind\":\"{}\",\"reduction\":\"{}\",\
\"epistemic_literals\":[{}],\"units\":[],\"max_iterations\":{},\
\"wfs_fixed_relations\":{},\"wfs_convergence_predicates\":{},\
\"wfs_gpu_passes\":{},\"execution_backend\":\"{}\",\
\"fallback_policy\":\"{}\"}}",
        json_escape(plan_kind),
        json_escape(prov.reduction),
        literals,
        max_iterations
            .map(|value| value.to_string())
            .unwrap_or_else(|| "null".to_string()),
        wfs_fixed_relations,
        wfs_convergence_predicates,
        wfs_gpu_passes,
        epistemic_execution_backend_json(xlog_ir::EpistemicExecutionBackend::Gpu),
        epistemic_fallback_policy_json(xlog_ir::EpistemicFallbackPolicy::RejectUnsupported)
    );
    let plan_id = fnv1a_64(&body);
    format!(
        "{{\"plan_id\":\"epi-{:016x}\",\"plan_kind\":\"{}\",\
\"reduction\":\"{}\",\"epistemic_literals\":[{}],\"units\":[],\
\"max_iterations\":{},\"wfs_fixed_relations\":{},\
\"wfs_convergence_predicates\":{},\"wfs_gpu_passes\":{},\"execution_backend\":\"{}\",\
\"fallback_policy\":\"{}\"}}",
        plan_id,
        json_escape(plan_kind),
        json_escape(prov.reduction),
        literals,
        max_iterations
            .map(|value| value.to_string())
            .unwrap_or_else(|| "null".to_string()),
        wfs_fixed_relations,
        wfs_convergence_predicates,
        wfs_gpu_passes,
        epistemic_execution_backend_json(xlog_ir::EpistemicExecutionBackend::Gpu),
        epistemic_fallback_policy_json(xlog_ir::EpistemicFallbackPolicy::RejectUnsupported)
    )
}

fn g91_compatibility_summary_json(
    plan_kind: &str,
    provenance: &EpistemicProvenance,
    plan: &EpistemicG91CompatibilityGpuPlan,
) -> String {
    let literals = provenance
        .literals
        .iter()
        .map(epistemic_literal_json)
        .collect::<Vec<_>>()
        .join(",");
    let snapshots = plan
        .snapshot_relations
        .iter()
        .map(|(source, snapshot)| {
            format!("\"{}\":\"{}\"", json_escape(source), json_escape(snapshot))
        })
        .collect::<Vec<_>>()
        .join(",");
    let convergence = plan
        .convergence_predicates
        .iter()
        .map(|predicate| format!("\"{}\"", json_escape(predicate)))
        .collect::<Vec<_>>()
        .join(",");
    let body = format!(
        "{{\"plan_kind\":\"{}\",\"reduction\":\"{}\",\
\"epistemic_literals\":[{}],\"units\":[],\"max_iterations\":{},\
\"snapshot_relations\":{{{}}},\"convergence_predicates\":[{}],\
\"gpu_passes\":[\"upper_bound\",\"refinement\"],\
\"execution_backend\":\"{}\",\"fallback_policy\":\"{}\"}}",
        json_escape(plan_kind),
        json_escape(provenance.reduction),
        literals,
        plan.max_iterations,
        snapshots,
        convergence,
        epistemic_execution_backend_json(xlog_ir::EpistemicExecutionBackend::Gpu),
        epistemic_fallback_policy_json(xlog_ir::EpistemicFallbackPolicy::RejectUnsupported)
    );
    let plan_id = fnv1a_64(&body);
    format!(
        "{{\"plan_id\":\"epi-{plan_id:016x}\",\"plan_kind\":\"{}\",\
\"reduction\":\"{}\",\"epistemic_literals\":[{}],\"units\":[],\
\"max_iterations\":{},\"snapshot_relations\":{{{}}},\
\"convergence_predicates\":[{}],\
\"gpu_passes\":[\"upper_bound\",\"refinement\"],\
\"execution_backend\":\"{}\",\"fallback_policy\":\"{}\"}}",
        json_escape(plan_kind),
        json_escape(provenance.reduction),
        literals,
        plan.max_iterations,
        snapshots,
        convergence,
        epistemic_execution_backend_json(xlog_ir::EpistemicExecutionBackend::Gpu),
        epistemic_fallback_policy_json(xlog_ir::EpistemicFallbackPolicy::RejectUnsupported)
    )
}

fn wfs_fixed_relations_json(wfs: &EpistemicWfsGpuPlan) -> String {
    let mut sources: BTreeSet<&str> = BTreeSet::new();
    for source in wfs.upper_fixed_names.keys() {
        sources.insert(source.as_str());
    }
    for source in wfs.lower_fixed_names.keys() {
        sources.insert(source.as_str());
    }
    let entries = sources
        .into_iter()
        .map(|source| {
            let upper = wfs
                .upper_fixed_names
                .get(source)
                .map(String::as_str)
                .unwrap_or("");
            let lower = wfs
                .lower_fixed_names
                .get(source)
                .map(String::as_str)
                .unwrap_or("");
            format!(
                "\"{}\":{{\"upper\":\"{}\",\"lower\":\"{}\"}}",
                json_escape(source),
                json_escape(upper),
                json_escape(lower)
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!("{{{entries}}}")
}

fn wfs_convergence_predicates_json(wfs: &EpistemicWfsGpuPlan) -> String {
    let entries = wfs
        .intensional_predicates
        .iter()
        .map(|pred| format!("\"{}\"", json_escape(pred)))
        .collect::<Vec<_>>()
        .join(",");
    format!("[{entries}]")
}

fn epistemic_literal_json(lit: &xlog_ir::EirEpistemicLiteral) -> String {
    let op = match lit.op {
        xlog_ir::EirEpistemicOp::Know => "know",
        xlog_ir::EirEpistemicOp::Possible => "possible",
    };
    format!(
        "{{\"op\":\"{}\",\"negated\":{},\"predicate\":\"{}\",\"arity\":{}}}",
        op,
        lit.negated,
        json_escape(&lit.atom.predicate),
        lit.atom.arity
    )
}

fn epistemic_execution_backend_json(backend: xlog_ir::EpistemicExecutionBackend) -> &'static str {
    match backend {
        xlog_ir::EpistemicExecutionBackend::Gpu => "gpu",
    }
}

fn epistemic_fallback_policy_json(policy: xlog_ir::EpistemicFallbackPolicy) -> &'static str {
    match policy {
        xlog_ir::EpistemicFallbackPolicy::RejectUnsupported => "reject_unsupported",
    }
}

fn epistemic_gpu_plan_json(plan: &xlog_ir::EpistemicGpuPlan) -> String {
    let mode = match plan.mode {
        xlog_ir::EirEpistemicMode::G91 => "g91",
        xlog_ir::EirEpistemicMode::Faeel => "faeel",
    };
    let literals = plan
        .epistemic_literals
        .iter()
        .map(epistemic_literal_json)
        .collect::<Vec<_>>()
        .join(",");
    let phases = plan
        .required_phases
        .iter()
        .map(|p| format!("\"{:?}\"", p))
        .collect::<Vec<_>>()
        .join(",");
    let kernels = plan
        .required_kernel_phases
        .iter()
        .map(|p| format!("\"{:?}\"", p))
        .collect::<Vec<_>>()
        .join(",");
    let constraints = plan
        .constraints
        .iter()
        .map(|c| {
            let idx = c
                .literal_indices
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "{{\"constraint_index\":{},\"literal_indices\":[{}]}}",
                c.constraint_index, idx
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let reductions = plan
        .reductions
        .iter()
        .map(|r| {
            format!(
                "{{\"rule_index\":{},\"head\":\"{}\",\"public_head_arity\":{},\"relational_body_atoms\":{}}}",
                r.rule_index,
                json_escape(&r.head_predicate),
                r.public_head_arity,
                r.relational_body_atoms
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"mode\":\"{}\",\"epistemic_literals\":[{}],\"required_phases\":[{}],\
\"required_kernel_phases\":[{}],\"constraints\":[{}],\"reductions\":[{}],\
\"execution_backend\":\"{}\",\"fallback_policy\":\"{}\"}}",
        mode,
        literals,
        phases,
        kernels,
        constraints,
        reductions,
        epistemic_execution_backend_json(plan.execution_backend),
        epistemic_fallback_policy_json(plan.fallback_policy)
    )
}

fn epistemic_plan_summary_json(
    plan_kind: &str,
    gpu_plans: &[(String, &xlog_ir::EpistemicGpuPlan)],
    has_ordinary_post: bool,
) -> String {
    let mut units = gpu_plans
        .iter()
        .map(|(label, plan)| {
            format!(
                "{{\"unit\":\"{}\",\"plan\":{}}}",
                json_escape(label),
                epistemic_gpu_plan_json(plan)
            )
        })
        .collect::<Vec<_>>();
    if has_ordinary_post {
        units.push(
            "{\"unit\":\"ordinary_post\",\"stage_kind\":\"ordinary_closure_and_constraints\"}"
                .to_string(),
        );
    }
    let units = units.join(",");
    // Canonical body (without the id) hashed for the stable plan id.
    let body = format!(
        "{{\"plan_kind\":\"{}\",\"units\":[{}],\"execution_backend\":\"{}\",\"fallback_policy\":\"{}\"}}",
        json_escape(plan_kind),
        units,
        epistemic_execution_backend_json(xlog_ir::EpistemicExecutionBackend::Gpu),
        epistemic_fallback_policy_json(xlog_ir::EpistemicFallbackPolicy::RejectUnsupported)
    );
    let plan_id = fnv1a_64(&body);
    format!(
        "{{\"plan_id\":\"epi-{:016x}\",\"plan_kind\":\"{}\",\"units\":[{}],\"execution_backend\":\"{}\",\"fallback_policy\":\"{}\"}}",
        plan_id,
        json_escape(plan_kind),
        units,
        epistemic_execution_backend_json(xlog_ir::EpistemicExecutionBackend::Gpu),
        epistemic_fallback_policy_json(xlog_ir::EpistemicFallbackPolicy::RejectUnsupported)
    )
}

#[cfg(test)]
fn finish_test_provider_setup<T>(provider: Result<T>, require_cuda: bool) -> Option<T> {
    match provider {
        Ok(provider) => Some(provider),
        Err(error) if require_cuda => {
            panic!("XLOG_REQUIRE_CUDA=1 but CUDA provider construction failed: {error}")
        }
        Err(error) => {
            eprintln!("Skipping test: no CUDA device available ({error})");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn semantic_task_program_compiles_distinct_domains_and_preserves_query_order() {
        for source in [
            "pred rainfall(u32). rainfall(8). ?- rainfall(8). ?- rainfall(2).",
            "pred connected(u32,u32). connected(3,4). ?- connected(3,4). ?- connected(4,3).",
        ] {
            let observer =
                SemanticLogicTaskProgram::compile(source.to_owned(), vec![1, 0, 1]).unwrap();
            assert_eq!(observer.source, source);
            assert_eq!(observer.query_ordinals, [1, 0, 1]);
        }
    }

    #[test]
    fn semantic_task_program_rejects_non_boolean_or_missing_queries() {
        let source = "pred rainfall(u32). rainfall(8). ?- rainfall(X). ?- rainfall(8).";
        assert!(SemanticLogicTaskProgram::compile(source.to_owned(), vec![0, 1, 1]).is_err());
        assert!(SemanticLogicTaskProgram::compile(source.to_owned(), vec![1, 2, 1]).is_err());
        assert!(
            SemanticLogicTaskProgram::compile("invalid program".to_owned(), vec![0, 1, 0]).is_err()
        );
    }

    use xlog_core::{symbol, MemoryBudget, ScalarType};
    use xlog_cuda::cuda_graph::CudaGraphNodeKind;
    use xlog_ir::RirNode;
    use xlog_runtime::resident_graph::{
        ResidentGraphDeclineReason, ResidentGraphRouteCertificate, ResidentGraphSchemaCatalog,
        ResidentGraphSelectionKind,
    };

    fn ground_term_encoding_test_provider() -> Option<Arc<CudaKernelProvider>> {
        let provider = (|| -> Result<Arc<CudaKernelProvider>> {
            Ok(Arc::new(
                xlog_cuda::CudaProviderBuilder::new(0, MemoryBudget::with_limit(256 * 1024 * 1024))
                    .build()?,
            ))
        })();

        finish_test_provider_setup(
            provider,
            std::env::var("XLOG_REQUIRE_CUDA").as_deref() == Ok("1"),
        )
    }

    fn pinned_corpus_test_provider() -> Option<Arc<CudaKernelProvider>> {
        let provider = (|| -> Result<Arc<CudaKernelProvider>> {
            Ok(Arc::new(
                xlog_cuda::CudaProviderBuilder::new(
                    0,
                    MemoryBudget::with_limit(2 * 1024 * 1024 * 1024),
                )
                .build()?,
            ))
        })();
        finish_test_provider_setup(
            provider,
            std::env::var("XLOG_REQUIRE_CUDA").as_deref() == Ok("1"),
        )
    }

    const PINNED_CORPUS_SHA: &str = "74f2895486737b4caa42229389d309994e7ad3ea";
    const RESIDENT_ENV_NAMES: [&str; 3] = [
        "XLOG_DISABLE_RESIDENT_RECURSION",
        "XLOG_REQUIRE_RESIDENT_RECURSION",
        RESIDENT_LATENCY_DIAGNOSTICS_ENV,
    ];

    fn git_output(corpus: &std::path::Path, args: &[&str]) -> String {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(corpus)
            .args(args)
            .output()
            .unwrap_or_else(|error| panic!("git {args:?} failed to start: {error}"));
        assert!(
            output.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).expect("git output must be UTF-8")
    }

    fn assert_exact_clean_corpus(corpus: &std::path::Path) {
        assert_eq!(
            git_output(corpus, &["rev-parse", "HEAD"]).trim(),
            PINNED_CORPUS_SHA
        );
        assert!(
            git_output(
                corpus,
                &["status", "--porcelain=v1", "--untracked-files=all"]
            )
            .is_empty(),
            "pinned corpus must have no tracked or untracked modifications"
        );
        assert!(
            git_output(corpus, &["diff", "--no-ext-diff", "--submodule=diff"]).is_empty(),
            "pinned corpus working tree must match HEAD"
        );
        assert!(
            git_output(
                corpus,
                &["diff", "--cached", "--no-ext-diff", "--submodule=diff"]
            )
            .is_empty(),
            "pinned corpus index must match HEAD"
        );
        let submodules = git_output(corpus, &["submodule", "status", "--recursive"]);
        assert!(
            submodules.lines().all(|line| line.starts_with(' ')),
            "every recursive submodule must be initialized at its recorded commit: {submodules}"
        );
        let clean_submodules = std::process::Command::new("git")
            .arg("-C")
            .arg(corpus)
            .args([
                "submodule",
                "foreach",
                "--quiet",
                "--recursive",
                "test -z \"$(git status --porcelain=v1 --untracked-files=all)\"",
            ])
            .status()
            .expect("recursive submodule cleanliness command must start");
        assert!(
            clean_submodules.success(),
            "recursive submodule checkout is dirty"
        );
    }

    #[test]
    #[ignore = "requires authorized CUDA execution"]
    fn logic_observer_derives_task_truth_from_native_query_execution() -> Result<()> {
        let provider = ground_term_encoding_test_provider().ok_or_else(|| {
            XlogError::Execution("authorized CUDA observer test requires a working provider".into())
        })?;
        let source = "pred connected(u32,u32). pred reachable(u32,u32). connected(3,4). reachable(X,Y) :- connected(X,Y). ?- reachable(3,4). ?- reachable(4,3).";
        let forward = SemanticLogicTaskProgram::compile(source.to_owned(), vec![0, 1, 1])?;
        let reversed = SemanticLogicTaskProgram::compile(source.to_owned(), vec![1, 0, 0])?;
        let observed = xlog_cuda::SemanticTaskProgram::observe(&forward, Arc::clone(&provider))
            .map_err(|error| XlogError::Execution(error.to_string()))?;
        let reordered = xlog_cuda::SemanticTaskProgram::observe(&reversed, provider)
            .map_err(|error| XlogError::Execution(error.to_string()))?;
        assert_eq!(
            observed.actual_truths,
            [
                xlog_cuda::SemanticTruth::True,
                xlog_cuda::SemanticTruth::Neither,
                xlog_cuda::SemanticTruth::Neither,
            ]
        );
        assert_eq!(
            reordered.actual_truths,
            [
                xlog_cuda::SemanticTruth::Neither,
                xlog_cuda::SemanticTruth::True,
                xlog_cuda::SemanticTruth::True,
            ]
        );
        assert_eq!(observed.program_source, source.as_bytes());
        assert_ne!(observed.input_bytes, reordered.input_bytes);
        assert_ne!(observed.result_bytes, reordered.result_bytes);
        Ok(())
    }

    struct ResidentEnvGuard {
        old: Vec<(&'static str, Option<std::ffi::OsString>)>,
    }

    impl ResidentEnvGuard {
        fn set(active: &[(&'static str, &'static str)]) -> Self {
            let old = RESIDENT_ENV_NAMES
                .into_iter()
                .map(|name| (name, std::env::var_os(name)))
                .collect();
            for name in RESIDENT_ENV_NAMES {
                // SAFETY: every test using this helper holds `resident_env_lock`.
                unsafe { std::env::remove_var(name) };
            }
            for (name, value) in active {
                // SAFETY: every test using this helper holds `resident_env_lock`.
                unsafe { std::env::set_var(name, value) };
            }
            Self { old }
        }
    }

    impl Drop for ResidentEnvGuard {
        fn drop(&mut self) {
            for (name, value) in self.old.drain(..) {
                match value {
                    Some(value) => {
                        // SAFETY: every test using this helper holds `resident_env_lock`.
                        unsafe { std::env::set_var(name, value) };
                    }
                    None => {
                        // SAFETY: every test using this helper holds `resident_env_lock`.
                        unsafe { std::env::remove_var(name) };
                    }
                }
            }
        }
    }

    fn resident_env_lock() -> &'static std::sync::Mutex<()> {
        static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| std::sync::Mutex::new(()))
    }

    #[test]
    fn resident_selection_rejects_malformed_boolean_environment() {
        let _lock = resident_env_lock().lock().unwrap();
        let _env = ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "sometimes")]);
        assert!(matches!(
            ResidentSelectionMode::from_env(),
            Err(XlogError::Configuration { ref name, .. })
                if name == "XLOG_REQUIRE_RESIDENT_RECURSION"
        ));
    }

    #[test]
    fn resident_selection_defaults_to_auto_and_honors_explicit_policy() {
        let _lock = resident_env_lock().lock().unwrap();

        let automatic = ResidentEnvGuard::set(&[]);
        assert_eq!(
            ResidentSelectionMode::from_env().unwrap(),
            ResidentSelectionMode::Auto
        );
        drop(automatic);

        let disabled = ResidentEnvGuard::set(&[("XLOG_DISABLE_RESIDENT_RECURSION", "1")]);
        assert_eq!(
            ResidentSelectionMode::from_env().unwrap(),
            ResidentSelectionMode::Disabled
        );
        drop(disabled);

        let _required = ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")]);
        assert_eq!(
            ResidentSelectionMode::from_env().unwrap(),
            ResidentSelectionMode::Require
        );
    }

    #[test]
    fn resident_selection_rejects_conflicting_explicit_policy() {
        let _lock = resident_env_lock().lock().unwrap();
        let _env = ResidentEnvGuard::set(&[
            ("XLOG_DISABLE_RESIDENT_RECURSION", "1"),
            ("XLOG_REQUIRE_RESIDENT_RECURSION", "1"),
        ]);
        assert!(matches!(
            ResidentSelectionMode::from_env(),
            Err(XlogError::Execution(ref message))
                if message.contains("mutually exclusive")
        ));
    }

    fn corpus_program(corpus: &std::path::Path) -> Result<LogicProgram> {
        let entry = corpus.join("scenarios/acceptance/issue1/q01_blind.xlog");
        let source = std::fs::read_to_string(&entry).map_err(|error| {
            XlogError::Execution(format!("failed to read {}: {error}", entry.display()))
        })?;
        let resolver = xlog_logic::compile::load_modules(&entry, vec![corpus.join("programs")])
            .map_err(|error| XlogError::Compilation(error.to_string()))?;
        LogicProgram::compile_with_resolver(&source, &resolver)
    }

    fn schema_catalog(program: &LogicProgram) -> ResidentGraphSchemaCatalog {
        ResidentGraphSchemaCatalog::from_named_schemas(program.rel_ids.iter().filter_map(
            |(name, rel)| {
                program
                    .schemas
                    .get(name)
                    .cloned()
                    .map(|schema| (name.clone(), *rel, schema))
            },
        ))
    }

    struct RouteWalk<'a> {
        scc_index: usize,
        rule_index: usize,
        recursive: bool,
        identities: &'a mut BTreeSet<String>,
    }

    impl RouteWalk<'_> {
        fn visit(&mut self, node: &RirNode, path: &str) {
            assert!(
                self.identities.insert(format!(
                    "scc={};rule={};recursive={};path={path}",
                    self.scc_index, self.rule_index, self.recursive
                )),
                "route occurrence paths must be unique"
            );
            match node {
                RirNode::Unit | RirNode::Scan { .. } | RirNode::TensorMaskedJoin { .. } => {}
                RirNode::Filter { input, .. }
                | RirNode::Project { input, .. }
                | RirNode::GroupBy { input, .. }
                | RirNode::Distinct { input, .. } => self.visit(input, &format!("{path}/input")),
                RirNode::Join { left, right, .. } | RirNode::Diff { left, right } => {
                    self.visit(left, &format!("{path}/left"));
                    self.visit(right, &format!("{path}/right"));
                }
                RirNode::ChainJoin {
                    left,
                    right,
                    fallback,
                    ..
                } => {
                    self.visit(left, &format!("{path}/primary/left"));
                    self.visit(right, &format!("{path}/primary/right"));
                    self.visit(fallback, &format!("{path}/alternative/captured_fallback"));
                }
                RirNode::Union { inputs } => {
                    for (index, input) in inputs.iter().enumerate() {
                        self.visit(input, &format!("{path}/input[{index}]"));
                    }
                }
                RirNode::Fixpoint {
                    base, recursive, ..
                } => {
                    self.visit(base, &format!("{path}/base"));
                    self.visit(recursive, &format!("{path}/recursive"));
                }
                RirNode::MultiWayJoin {
                    inputs, fallback, ..
                } => {
                    for (index, input) in inputs.iter().enumerate() {
                        self.visit(input, &format!("{path}/primary/input[{index}]"));
                    }
                    self.visit(fallback, &format!("{path}/alternative/captured_fallback"));
                }
            }
        }
    }

    fn independent_route_identities(plan: &ExecutionPlan) -> BTreeSet<String> {
        let mut identities = BTreeSet::new();
        for (scc_index, scc) in plan.sccs.iter().enumerate() {
            let rules = plan
                .rules_by_scc
                .get(scc_index)
                .unwrap_or_else(|| panic!("missing rule vector for SCC {scc_index}"));
            for (rule_index, rule) in rules.iter().enumerate() {
                RouteWalk {
                    scc_index,
                    rule_index,
                    recursive: scc.is_recursive,
                    identities: &mut identities,
                }
                .visit(&rule.body, "primary/root");
                let rule_identity = format!(
                    "scc={scc_index};rule={rule_index};head={};schema={:#?}",
                    rule.head, rule.meta.schema
                );
                identities.insert(format!("{rule_identity};implicit=rule_result_union"));
                identities.insert(format!("{rule_identity};implicit=full_row_dedup"));
                if scc.is_recursive {
                    identities.insert(format!("{rule_identity};implicit=novel_tuple_difference"));
                    identities.insert(format!("{rule_identity};implicit=device_convergence"));
                }
            }
        }
        identities
    }

    fn op_count(stats: &ExecutionStats, name: &str) -> usize {
        stats
            .strata
            .iter()
            .flat_map(|stratum| &stratum.ops)
            .filter(|op| op.op_name == name)
            .count()
    }

    fn strata_op_profile(stats: &ExecutionStats) -> BTreeMap<String, (usize, u64, u64)> {
        let mut profile = BTreeMap::new();
        for op in stats.strata.iter().flat_map(|stratum| &stratum.ops) {
            let entry = profile.entry(op.op_name.clone()).or_insert((0, 0, 0));
            entry.0 += 1;
            entry.1 += op.input_rows;
            entry.2 += op.output_rows;
        }
        profile
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct HostQuerySnapshot {
        relation_name: String,
        columns: Vec<String>,
        sort_labels: Vec<String>,
        schema: Schema,
        rows: Vec<Vec<u64>>,
    }

    fn snapshot_query_results(
        provider: &CudaKernelProvider,
        result: &LogicEvalResult,
    ) -> Result<Vec<HostQuerySnapshot>> {
        result
            .queries
            .iter()
            .map(|query| {
                let row_count = provider.device_row_count(&query.buffer)?;
                let mut columns = Vec::with_capacity(query.buffer.schema().arity());
                for index in 0..query.buffer.schema().arity() {
                    let ty = query
                        .buffer
                        .schema()
                        .column_type(index)
                        .expect("schema arity checked");
                    let values = match ty {
                        ScalarType::U32 | ScalarType::Symbol => provider
                            .download_column::<u32>(&query.buffer, index)?
                            .into_iter()
                            .map(u64::from)
                            .collect(),
                        ScalarType::U64 => provider.download_column::<u64>(&query.buffer, index)?,
                        ScalarType::I32 => provider
                            .download_column::<i32>(&query.buffer, index)?
                            .into_iter()
                            .map(|value| value as i64 as u64)
                            .collect(),
                        ScalarType::I64 => provider
                            .download_column::<i64>(&query.buffer, index)?
                            .into_iter()
                            .map(|value| value as u64)
                            .collect(),
                        ScalarType::F32 => provider
                            .download_column::<f32>(&query.buffer, index)?
                            .into_iter()
                            .map(|value| u64::from(value.to_bits()))
                            .collect(),
                        ScalarType::F64 => provider
                            .download_column::<f64>(&query.buffer, index)?
                            .into_iter()
                            .map(f64::to_bits)
                            .collect(),
                        ScalarType::Bool => provider
                            .download_column::<u8>(&query.buffer, index)?
                            .into_iter()
                            .map(u64::from)
                            .collect(),
                    };
                    if values.len() != row_count {
                        return Err(XlogError::Execution(format!(
                            "query column {index} has {} rows but metadata reports {row_count}",
                            values.len()
                        )));
                    }
                    columns.push(values);
                }
                let mut rows = (0..row_count)
                    .map(|row| columns.iter().map(|column| column[row]).collect::<Vec<_>>())
                    .collect::<Vec<_>>();
                rows.sort_unstable();
                Ok(HostQuerySnapshot {
                    relation_name: query.relation_name.clone(),
                    columns: query.columns.clone(),
                    sort_labels: query.sort_labels.clone(),
                    schema: query.buffer.schema().clone(),
                    rows,
                })
            })
            .collect()
    }

    #[test]
    #[ignore = "requires a serialized release-mode CUDA acceptance run"]
    fn resident_semantic_profile_excludes_noop_recursive_variants() -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred seed(u32).
                pred dead(u32).
                pred a(u32).
                pred b(u32).

                seed(1).
                a(X) :- seed(X).
                b(X) :- dead(X).
                a(X) :- b(X), X = 1.
                b(X) :- a(X), X = 1.

                ?- a(X).
                ?- b(X).
            "#,
        )?;
        let empty_recursive_inputs = || -> Result<HashMap<String, CudaBuffer>> {
            Ok(HashMap::from([
                (
                    "a".to_string(),
                    provider.create_empty_buffer(program.schema("a").expect("a schema").clone())?,
                ),
                (
                    "b".to_string(),
                    provider.create_empty_buffer(program.schema("b").expect("b schema").clone())?,
                ),
            ]))
        };
        let baseline = {
            let _env = ResidentEnvGuard::set(&[("XLOG_DISABLE_RESIDENT_RECURSION", "1")]);
            program.evaluate_with_options(provider.clone(), empty_recursive_inputs()?, true)?
        };
        let expected = snapshot_query_results(provider.as_ref(), &baseline)?;
        let baseline_stats = baseline.stats.as_ref().expect("baseline profile");
        let baseline_scans = op_count(baseline_stats, "scan");
        let baseline_filters = op_count(baseline_stats, "filter");
        let expected_semantic_scans =
            baseline_scans as u64 + baseline_stats.chain_fallback_scan_equivalents;
        let expected_semantic_filters =
            baseline_filters as u64 + baseline_stats.chain_fallback_filter_equivalents;
        drop(baseline);

        let resident = {
            let _env = ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")]);
            program.evaluate_with_options(provider.clone(), empty_recursive_inputs()?, true)?
        };
        assert_eq!(
            snapshot_query_results(provider.as_ref(), &resident)?,
            expected
        );
        let resident_stats = resident.stats.as_ref().expect("resident profile");
        let graph = resident_stats
            .resident_graph
            .as_ref()
            .expect("resident telemetry");
        assert_eq!(graph.semantic_scan_invocations, expected_semantic_scans);
        assert_eq!(graph.semantic_filter_invocations, expected_semantic_filters);
        assert_eq!(
            op_count(resident_stats, "scan") as u64,
            graph.device_scan_invocations
        );
        assert_eq!(
            op_count(resident_stats, "filter") as u64,
            graph.device_filter_invocations
        );
        assert!(graph.device_scan_invocations >= graph.semantic_scan_invocations);
        assert!(graph.device_filter_invocations >= graph.semantic_filter_invocations);
        assert!(
            graph.device_scan_invocations > graph.semantic_scan_invocations
                || graph.device_filter_invocations > graph.semantic_filter_invocations,
            "the witness must schedule at least one empty-delta recursive variant"
        );
        Ok(())
    }

    #[test]
    fn resident_latency_phase_accounting_reports_only_unmeasured_host_work() {
        assert_eq!(resident_latency_unattributed_ns(100, &[10, 20, 30]), 40);
        assert_eq!(resident_latency_unattributed_ns(50, &[30, 30]), 0);
    }

    #[test]
    fn resident_certification_cache_is_eager_clone_shared_thread_safe_and_compile_isolated(
    ) -> Result<()> {
        let source = r#"
            pred input(u32).
            pred output(u32).
            output(X) :- input(X).
            ?- output(X).
        "#;
        let program = LogicProgram::compile(source)?;
        assert_eq!(program.resident_certification_initializations(), 1);

        let barrier = Arc::new(std::sync::Barrier::new(8));
        let certified = std::thread::scope(|scope| {
            let handles = (0..8)
                .map(|_| {
                    let clone = program.clone();
                    let barrier = Arc::clone(&barrier);
                    scope.spawn(move || {
                        barrier.wait();
                        clone.resident_certified_plan()
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("resident certification worker"))
                .collect::<Result<Vec<_>>>()
        })?;
        assert_eq!(program.resident_certification_initializations(), 1);
        assert!(certified
            .iter()
            .all(|candidate| Arc::ptr_eq(&certified[0], candidate)));

        let outcome_program = LogicProgram::compile(source)?;
        assert_eq!(outcome_program.resident_certification_initializations(), 1);
        let (seeded, cache_was_warm, initialized_here) =
            outcome_program.resident_certified_plan_with_outcome()?;
        assert!(cache_was_warm);
        assert!(!initialized_here);
        let (warm, cache_was_warm, initialized_here) =
            outcome_program.resident_certified_plan_with_outcome()?;
        assert!(cache_was_warm);
        assert!(!initialized_here);
        assert!(Arc::ptr_eq(&seeded, &warm));

        let fresh = LogicProgram::compile(source)?;
        assert_eq!(fresh.resident_certification_initializations(), 1);
        let fresh_certified = fresh.resident_certified_plan()?;
        assert_eq!(fresh.resident_certification_initializations(), 1);
        assert!(!Arc::ptr_eq(&certified[0], &fresh_certified));
        Ok(())
    }

    #[test]
    fn resident_compile_file_cache_hit_preserves_eager_certification_and_isolation() -> Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "xlog_compile_file_cache_hit_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp test directory");
        let ordinary_path = dir.join("ordinary.xlog");
        let epistemic_path = dir.join("epistemic.xlog");
        std::fs::write(
            &ordinary_path,
            "pred input(u32).\npred output(u32).\noutput(X) :- input(X).\n?- output(X).\n",
        )
        .expect("write ordinary test source");
        std::fs::write(
            &epistemic_path,
            "pred p(u32).\npred q(u32).\np(1).\nq(X) :- p(X), know p(X).\n?- q(X).\n",
        )
        .expect("write epistemic test source");

        let result = (|| -> Result<()> {
            let first = LogicProgram::compile_file(&ordinary_path, vec![dir.clone()])?;
            let second = LogicProgram::compile_file(&ordinary_path, vec![dir.clone()])?;
            assert_eq!(first.resident_certification_initializations(), 1);
            assert_eq!(second.resident_certification_initializations(), 1);
            let (first_cert, first_warm, first_init) =
                first.resident_certified_plan_with_outcome()?;
            let (second_cert, second_warm, second_init) =
                second.resident_certified_plan_with_outcome()?;
            assert!(first_warm && !first_init);
            assert!(second_warm && !second_init);
            assert!(!Arc::ptr_eq(&first_cert, &second_cert));

            let epistemic_first = LogicProgram::compile_file(&epistemic_path, vec![dir.clone()])?;
            let epistemic_second = LogicProgram::compile_file(&epistemic_path, vec![dir.clone()])?;
            assert_eq!(epistemic_first.resident_certification_initializations(), 0);
            assert_eq!(epistemic_second.resident_certification_initializations(), 0);
            assert!(epistemic_second.resident_certified_plan().is_err());
            Ok(())
        })();
        let _ = std::fs::remove_dir_all(&dir);
        result
    }

    #[test]
    fn resident_certification_retains_only_query_and_constraint_dependencies() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                pred base(u32).
                pred edge(u32, u32).
                pred reachable(u32).
                pred audited(u32).
                pred disconnected_seed(u32).
                pred disconnected(u32).

                base(1).
                edge(1, 2).
                reachable(X) :- base(X).
                reachable(Y) :- reachable(X), edge(X, Y).
                audited(X) :- base(X).
                disconnected(X) :- disconnected_seed(X).

                :- audited(99).
                ?- reachable(X).
            "#,
        )?;

        let full = program.ordinary_plan("resident reachability test")?;
        let full_heads = full
            .rules_by_scc
            .iter()
            .flatten()
            .map(|rule| rule.head.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        assert!(full_heads.contains("disconnected"));

        let certified = program.resident_certified_plan()?;
        let resident = certified.plan();
        let resident_heads = resident
            .rules_by_scc
            .iter()
            .flatten()
            .map(|rule| rule.head.as_str())
            .collect::<std::collections::BTreeSet<_>>();

        assert!(resident_heads.contains("reachable"));
        assert!(resident_heads.contains("audited"));
        assert!(resident_heads.contains("__xlog_constraint_0"));
        assert!(resident_heads.contains("__xlog_query_0"));
        assert!(!resident_heads.contains("disconnected"));
        assert!(resident.rules_by_scc.len() < full.rules_by_scc.len());
        assert!(resident
            .sccs
            .iter()
            .enumerate()
            .all(|(index, scc)| scc.id == index as u32));
        assert!(resident
            .strata
            .iter()
            .flat_map(|stratum| &stratum.sccs)
            .all(|scc| (*scc as usize) < resident.sccs.len()));
        assert_eq!(resident.generated_query_rules.len(), 1);
        let query = &resident.generated_query_rules[0];
        assert_eq!(query.query_index, 0);
        assert_eq!(
            resident.rules_by_scc[query.scc_index][query.rule_index].head,
            "__xlog_query_0"
        );

        let full_heads_after_certification = full
            .rules_by_scc
            .iter()
            .flatten()
            .map(|rule| rule.head.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        assert!(full_heads_after_certification.contains("disconnected"));
        Ok(())
    }

    #[test]
    fn resident_dependency_closure_fails_closed_on_missing_duplicate_or_ambiguous_proof(
    ) -> Result<()> {
        #[derive(Debug, PartialEq, Eq)]
        struct ResidentPlanStructure {
            sccs: Vec<(u32, Vec<String>)>,
            strata: Vec<(u32, Vec<u32>)>,
            rule_heads: Vec<Vec<String>>,
            generated_query_rules: Vec<(usize, usize, usize)>,
        }

        fn plan_structure(plan: &ExecutionPlan) -> ResidentPlanStructure {
            ResidentPlanStructure {
                sccs: plan
                    .sccs
                    .iter()
                    .map(|scc| (scc.id, scc.predicates.clone()))
                    .collect(),
                strata: plan
                    .strata
                    .iter()
                    .map(|stratum| (stratum.id, stratum.sccs.clone()))
                    .collect(),
                rule_heads: plan
                    .rules_by_scc
                    .iter()
                    .map(|rules| rules.iter().map(|rule| rule.head.clone()).collect())
                    .collect(),
                generated_query_rules: plan
                    .generated_query_rules
                    .iter()
                    .map(|query| (query.query_index, query.scc_index, query.rule_index))
                    .collect(),
            }
        }

        let program = LogicProgram::compile(
            r#"
                pred input(u32).
                pred output(u32).
                input(1).
                output(X) :- input(X).
                ?- output(X).
            "#,
        )?;
        let full = program.ordinary_plan("resident fail-closed test")?;

        let mut missing = full.clone();
        missing.generated_query_rules.clear();
        assert_eq!(
            plan_structure(&program.resident_dependency_closed_plan(&missing)),
            plan_structure(&missing)
        );

        let mut duplicate = full.clone();
        duplicate
            .generated_query_rules
            .push(duplicate.generated_query_rules[0].clone());
        assert_eq!(
            plan_structure(&program.resident_dependency_closed_plan(&duplicate)),
            plan_structure(&duplicate)
        );

        let mut ambiguous = full.clone();
        let duplicated_rule = ambiguous
            .rules_by_scc
            .iter()
            .flatten()
            .find(|rule| rule.head == "output")
            .expect("output rule")
            .clone();
        let duplicate_scc = ambiguous.sccs.len() as u32;
        ambiguous.sccs.push(xlog_ir::Scc {
            id: duplicate_scc,
            predicates: vec!["output".into()],
            is_recursive: false,
        });
        ambiguous.rules_by_scc.push(vec![duplicated_rule]);
        ambiguous.strata.push(xlog_ir::Stratum {
            id: ambiguous.strata.len() as u32,
            sccs: vec![duplicate_scc],
        });
        assert_eq!(
            plan_structure(&program.resident_dependency_closed_plan(&ambiguous)),
            plan_structure(&ambiguous)
        );

        let mut missing_nonroot_rel_id = full.clone();
        missing_nonroot_rel_id
            .rules_by_scc
            .iter_mut()
            .flatten()
            .find(|rule| rule.head == "output")
            .expect("output rule")
            .head = "missing_nonroot_rel_id".into();
        assert!(program
            .try_resident_dependency_closed_plan(&missing_nonroot_rel_id)
            .is_none());
        assert_eq!(
            plan_structure(&program.resident_dependency_closed_plan(&missing_nonroot_rel_id)),
            plan_structure(&missing_nonroot_rel_id)
        );

        let no_query = LogicProgram::compile(
            r#"
                pred input(u32).
                pred output(u32).
                input(1).
                output(X) :- input(X).
            "#,
        )?;
        let no_query_full = no_query.ordinary_plan("resident no-query test")?;
        assert_eq!(
            plan_structure(&no_query.resident_dependency_closed_plan(no_query_full)),
            plan_structure(no_query_full)
        );
        Ok(())
    }

    #[test]
    fn compile_finalizer_preserves_and_replays_deterministic_certification_errors() -> Result<()> {
        let mut program = LogicProgram::compile(
            r#"
                pred output(u32).
                output(7).
                ?- output(X).
            "#,
        )?;
        program.reusable_state_identity = Arc::new(LogicProgramIdentity::new());
        let first = program
            .reusable_state_identity
            .get_or_init_resident_certification(|| -> Result<ResidentGraphCertifiedPlan> {
                Err(XlogError::Execution(
                    "deterministic certification failure".into(),
                ))
            })
            .expect_err("injected certification must fail");
        let program = program.finalize_compilation();
        let second = program
            .resident_certified_plan()
            .expect_err("cached certification must fail identically");

        assert_eq!(first.to_string(), second.to_string());
        assert_eq!(program.resident_certification_initializations(), 1);
        Ok(())
    }

    #[test]
    fn resident_certification_cache_is_ordinary_only_and_caches_declines_without_policy(
    ) -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        for policy in [
            &[][..],
            &[("XLOG_DISABLE_RESIDENT_RECURSION", "1")][..],
            &[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")][..],
        ] {
            let program = {
                let _env = ResidentEnvGuard::set(policy);
                LogicProgram::compile(
                    r#"
                        pred input(u32).
                        pred output(u32).
                        output(X) :- input(X).
                        ?- output(X).
                    "#,
                )?
            };
            assert_eq!(program.resident_certification_initializations(), 1);
        }

        let epistemic = LogicProgram::compile(
            r#"
                pred p(u32). pred q(u32).
                p(1). q(X) :- p(X), know p(X). ?- q(X).
            "#,
        )?;
        assert!(!matches!(epistemic.plan, LogicExecutionPlan::Ordinary(_)));
        assert!(epistemic.resident_certified_plan().is_err());
        assert_eq!(epistemic.resident_certification_initializations(), 0);

        let reduced_ordinary = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred node(u32).
                pred seed(u32, u32).
                pred trust(u32, u32).
                pred reach(u32, u32).
                node(1). node(2). node(3).
                seed(1, 2).
                reach(X, Y) :- seed(X, Y).
                reach(X, Z) :- reach(X, Y), trust(Y, Z).
                trust(2, 3) :- know reach(1, 2).
                trust(3, 1) :- know reach(3, 3).
                ?- reach(X, Y).
            "#,
        )?;
        assert!(matches!(
            reduced_ordinary.plan,
            LogicExecutionPlan::Ordinary(_)
        ));
        assert_eq!(reduced_ordinary.resident_certification_initializations(), 1);

        let unsupported = LogicProgram::compile(
            r#"
                pred unsupported(f64).
                unsupported(7.5).
                ?- unsupported(X).
            "#,
        )?;
        let first = unsupported.resident_certified_plan()?;
        let second = unsupported.resident_certified_plan()?;
        assert!(Arc::ptr_eq(&first, &second));
        assert!(!first.certificate().is_supported());
        assert_eq!(unsupported.resident_certification_initializations(), 1);
        Ok(())
    }

    fn median_seconds(samples: &mut [f64]) -> f64 {
        assert!(!samples.is_empty());
        samples.sort_by(f64::total_cmp);
        samples[samples.len() / 2]
    }

    #[test]
    #[ignore = "requires the exact external issue corpus checkout and CUDA"]
    fn pinned_corpus_prepares_resident_graph_without_launching_it() -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let corpus = std::path::PathBuf::from(
            std::env::var("XLOG_PINNED_CORPUS_ROOT")
                .expect("XLOG_PINNED_CORPUS_ROOT must name the pinned corpus checkout"),
        );
        assert_exact_clean_corpus(&corpus);
        let program = corpus_program(&corpus)?;
        let plan = program.ordinary_plan("resident graph preflight")?;
        let certificate = ResidentGraphRouteCertificate::inspect(plan, &schema_catalog(&program))?;
        assert!(certificate.is_supported(), "{:#?}", certificate.declines());

        let Some(provider) = pinned_corpus_test_provider() else {
            return Ok(());
        };
        let resident_provider = Arc::clone(&provider);
        let executor =
            program.prepare_resident_executor(&resident_provider, HashMap::new(), false, plan)?;
        let runtime = resident_provider
            .memory()
            .runtime()
            .expect("canonical provider must own an async runtime");
        let graph_before = runtime.conditional_graph_stats();
        let allocated_before = resident_provider.memory().allocated_bytes();

        let prepared = executor
            .prepare_resident_graph(plan, &certificate, ResidentGraphPrepareOptions::default())
            .map_err(LogicProgram::resident_execution_error)?;
        let report = prepared.preflight_report();
        let graph_after = runtime.conditional_graph_stats();
        assert_eq!(graph_after.launches, graph_before.launches);
        assert_eq!(
            graph_after.terminal_synchronizations,
            graph_before.terminal_synchronizations
        );
        assert_eq!(
            resident_provider
                .memory()
                .allocated_bytes()
                .saturating_sub(allocated_before),
            report.tracked_device_allocation_bytes
        );
        assert!(report.relation_capacity > 0);
        assert_eq!(report.parent_graph_nodes, 5);
        assert_eq!(report.conditional_while_nodes, 2);
        assert_eq!(
            report.parent_graph_node_kinds,
            vec![
                CudaGraphNodeKind::Kernel,
                CudaGraphNodeKind::Conditional,
                CudaGraphNodeKind::Kernel,
                CudaGraphNodeKind::Conditional,
                CudaGraphNodeKind::Kernel,
            ]
        );
        assert_eq!(
            report.conditional_body_node_kinds,
            vec![
                vec![CudaGraphNodeKind::Kernel],
                vec![CudaGraphNodeKind::Kernel],
            ]
        );
        assert_eq!(report.conditional_body_kernel_counts, vec![1, 1]);
        assert_eq!(report.hierarchical_graph_nodes, 7);
        eprintln!(
            "resident corpus preflight: capacity={} estimated_bytes={} available_bytes={} tracked_allocated_bytes={} parent_nodes={} conditional_while_nodes={}",
            report.relation_capacity,
            report.estimated_required_bytes,
            report.available_bytes_at_admission,
            report.tracked_device_allocation_bytes,
            report.parent_graph_nodes,
            report.conditional_while_nodes,
        );
        drop(prepared);
        assert_eq!(
            runtime.conditional_graph_stats().launches,
            graph_before.launches
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires the exact external issue corpus checkout and CUDA"]
    fn pinned_corpus_certifies_and_runs_through_the_resident_production_path() -> Result<()> {
        fn fallback_scan_filter_counts(node: &RirNode) -> (usize, usize) {
            match node {
                RirNode::Unit | RirNode::TensorMaskedJoin { .. } => (0, 0),
                RirNode::Scan { .. } => (1, 0),
                RirNode::Filter { input, .. } => {
                    let (scans, filters) = fallback_scan_filter_counts(input);
                    (scans, filters + 1)
                }
                RirNode::Project { input, .. }
                | RirNode::GroupBy { input, .. }
                | RirNode::Distinct { input, .. } => fallback_scan_filter_counts(input),
                RirNode::Join { left, right, .. } | RirNode::Diff { left, right } => {
                    let (left_scans, left_filters) = fallback_scan_filter_counts(left);
                    let (right_scans, right_filters) = fallback_scan_filter_counts(right);
                    (left_scans + right_scans, left_filters + right_filters)
                }
                RirNode::ChainJoin { fallback, .. } | RirNode::MultiWayJoin { fallback, .. } => {
                    fallback_scan_filter_counts(fallback)
                }
                RirNode::Union { inputs } => inputs.iter().fold((0, 0), |total, input| {
                    let current = fallback_scan_filter_counts(input);
                    (total.0 + current.0, total.1 + current.1)
                }),
                RirNode::Fixpoint {
                    base, recursive, ..
                } => {
                    let (base_scans, base_filters) = fallback_scan_filter_counts(base);
                    let (recursive_scans, recursive_filters) =
                        fallback_scan_filter_counts(recursive);
                    (
                        base_scans + recursive_scans,
                        base_filters + recursive_filters,
                    )
                }
            }
        }

        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let corpus = std::path::PathBuf::from(
            std::env::var("XLOG_PINNED_CORPUS_ROOT")
                .expect("XLOG_PINNED_CORPUS_ROOT must name the pinned corpus checkout"),
        );
        assert_exact_clean_corpus(&corpus);
        let compile_and_certification_started = std::time::Instant::now();
        let program = corpus_program(&corpus)?;
        let compile_and_certification_seconds =
            compile_and_certification_started.elapsed().as_secs_f64();
        assert_eq!(
            program.resident_certification_initializations(),
            1,
            "ordinary compilation must eagerly seed one resident certification"
        );
        let plan = program.ordinary_plan("resident graph capability certificate")?;
        assert_eq!(plan.sccs.iter().filter(|scc| scc.is_recursive).count(), 2);
        assert_eq!(
            plan.sccs.iter().filter(|scc| !scc.is_recursive).count(),
            1_751
        );
        assert_eq!(plan.rules_by_scc.iter().map(Vec::len).sum::<usize>(), 4_559);
        let projected_reference_plan = program.resident_certified_plan()?.plan().clone();
        assert!(projected_reference_plan.sccs.len() < plan.sccs.len());
        assert!(
            projected_reference_plan
                .rules_by_scc
                .iter()
                .map(Vec::len)
                .sum::<usize>()
                < plan.rules_by_scc.iter().map(Vec::len).sum::<usize>()
        );
        let chain_fallbacks = plan
            .rules_by_scc
            .iter()
            .enumerate()
            .flat_map(|(scc_index, rules)| {
                rules.iter().filter_map(move |rule| {
                    let RirNode::ChainJoin { fallback, .. } = &rule.body else {
                        return None;
                    };
                    let (scans, filters) = fallback_scan_filter_counts(fallback.as_ref());
                    Some((
                        scc_index,
                        plan.sccs[scc_index].is_recursive,
                        rule.head.clone(),
                        scans,
                        filters,
                    ))
                })
            })
            .collect::<Vec<_>>();
        let projected_chain_fallbacks = projected_reference_plan
            .rules_by_scc
            .iter()
            .enumerate()
            .flat_map(|(scc_index, rules)| {
                let is_recursive = projected_reference_plan.sccs[scc_index].is_recursive;
                rules.iter().filter_map(move |rule| {
                    let RirNode::ChainJoin { fallback, .. } = &rule.body else {
                        return None;
                    };
                    let (scans, filters) = fallback_scan_filter_counts(fallback);
                    Some((scc_index, is_recursive, rule.head.clone(), scans, filters))
                })
            })
            .collect::<Vec<_>>();
        eprintln!(
            "chain fallback inventory: routes={} scans={} filters={} details={chain_fallbacks:?}",
            chain_fallbacks.len(),
            chain_fallbacks.iter().map(|route| route.3).sum::<usize>(),
            chain_fallbacks.iter().map(|route| route.4).sum::<usize>()
        );

        // Prove occurrence completeness independently without duplicating the
        // certificate's bounded local-node encoding. `matches_plan` and the
        // resident-graph mutation tests verify that semantic binding.
        let expected_route_identities = independent_route_identities(plan);
        let certificate = ResidentGraphRouteCertificate::inspect(plan, &schema_catalog(&program))?;
        assert!(certificate.is_supported(), "{:#?}", certificate.declines());
        assert!(certificate.matches_plan(plan)?);
        let mut covered_structural_bindings = BTreeSet::new();
        let mut covered_physical_route_identities = BTreeSet::new();
        for descriptor in certificate.covered_route_descriptors() {
            if descriptor.starts_with("plan;") {
                covered_structural_bindings.insert(descriptor.clone());
            } else if descriptor.starts_with("scc=") {
                let identity = descriptor
                    .split_once(";node=")
                    .map_or(descriptor.as_str(), |(identity, _)| identity);
                covered_physical_route_identities.insert(identity.to_owned());
            } else {
                panic!("unknown resident certificate descriptor class: {descriptor}");
            }
        }
        assert!(!covered_structural_bindings.is_empty());
        assert!(!covered_physical_route_identities.is_empty());
        assert_eq!(covered_physical_route_identities, expected_route_identities);

        let Some(provider) = pinned_corpus_test_provider() else {
            return Ok(());
        };
        let baseline = {
            let _env = ResidentEnvGuard::set(&[("XLOG_DISABLE_RESIDENT_RECURSION", "1")]);
            program.evaluate_with_options(provider.clone(), HashMap::new(), true)?
        };
        let baseline_snapshot = snapshot_query_results(provider.as_ref(), &baseline)?;
        let baseline_stats = baseline.stats.as_ref().expect("baseline profile");
        let baseline_scans = op_count(baseline_stats, "scan");
        let baseline_filters = op_count(baseline_stats, "filter");
        let chain_fallback_scan_equivalents = baseline_stats.chain_fallback_scan_equivalents;
        let chain_fallback_filter_equivalents = baseline_stats.chain_fallback_filter_equivalents;
        let full_semantic_scans = baseline_scans as u64 + chain_fallback_scan_equivalents;
        let full_semantic_filters = baseline_filters as u64 + chain_fallback_filter_equivalents;
        assert_eq!(
            chain_fallback_scan_equivalents,
            chain_fallbacks
                .iter()
                .map(|route| route.3 as u64)
                .sum::<u64>()
        );
        assert_eq!(
            chain_fallback_filter_equivalents,
            chain_fallbacks
                .iter()
                .map(|route| route.4 as u64)
                .sum::<u64>()
        );
        eprintln!(
            "full-plan baseline operation profile: physical_scans={baseline_scans} physical_filters={baseline_filters} chain_fallback_scan_equivalents={chain_fallback_scan_equivalents} chain_fallback_filter_equivalents={chain_fallback_filter_equivalents} semantic_scans={full_semantic_scans} semantic_filters={full_semantic_filters} triangle={} four_cycle={} free_join={} factorized_delta={}",
            baseline_stats.wcoj_triangle_dispatch_count,
            baseline_stats.wcoj_4cycle_dispatch_count,
            baseline_stats.free_join_dispatch_count,
            baseline_stats.factorized_delta_dispatch_count
        );
        let mut projected_program = program.clone();
        projected_program.plan =
            LogicExecutionPlan::Ordinary(Box::new(projected_reference_plan.clone()));
        let projected_baseline = {
            let _env = ResidentEnvGuard::set(&[("XLOG_DISABLE_RESIDENT_RECURSION", "1")]);
            projected_program.evaluate_with_options(provider.clone(), HashMap::new(), true)?
        };
        assert_eq!(
            snapshot_query_results(provider.as_ref(), &projected_baseline)?,
            baseline_snapshot,
            "dependency-closed ordinary reference changed full-plan query semantics"
        );
        let projected_stats = projected_baseline
            .stats
            .as_ref()
            .expect("dependency-closed ordinary reference profile");
        let projected_scans = op_count(projected_stats, "scan");
        let projected_filters = op_count(projected_stats, "filter");
        assert_eq!(
            projected_stats.chain_fallback_scan_equivalents,
            projected_chain_fallbacks
                .iter()
                .map(|route| route.3 as u64)
                .sum::<u64>()
        );
        assert_eq!(
            projected_stats.chain_fallback_filter_equivalents,
            projected_chain_fallbacks
                .iter()
                .map(|route| route.4 as u64)
                .sum::<u64>()
        );
        let expected_semantic_scans =
            projected_scans as u64 + projected_stats.chain_fallback_scan_equivalents;
        let expected_semantic_filters =
            projected_filters as u64 + projected_stats.chain_fallback_filter_equivalents;
        eprintln!(
            "dependency-closed ordinary reference: physical_scans={projected_scans} physical_filters={projected_filters} chain_fallback_scan_equivalents={} chain_fallback_filter_equivalents={} semantic_scans={expected_semantic_scans} semantic_filters={expected_semantic_filters}",
            projected_stats.chain_fallback_scan_equivalents,
            projected_stats.chain_fallback_filter_equivalents,
        );
        drop(projected_baseline);
        assert!(
            baseline_scans >= 9_000,
            "unexpected baseline scan count: {baseline_scans}"
        );
        assert!(
            baseline_filters >= 7_000,
            "unexpected baseline filter count: {baseline_filters}"
        );
        drop(baseline);
        assert_eq!(
            program.resident_certification_initializations(),
            1,
            "external certificate audits and the disabled-resident baseline must reuse the compile-time certification"
        );

        const WARMUP_RUNS: usize = 2;
        const MEASURED_RUNS: usize = 5;
        let latency_diagnostics_enabled = resident_latency_diagnostics_enabled()?;
        let mut warmup_seconds = Vec::with_capacity(WARMUP_RUNS);
        let mut warmup_device_seconds = Vec::with_capacity(WARMUP_RUNS);
        let mut resident_seconds = Vec::with_capacity(MEASURED_RUNS);
        let mut device_seconds = Vec::with_capacity(MEASURED_RUNS);
        for run in 0..(WARMUP_RUNS + MEASURED_RUNS) {
            let started = std::time::Instant::now();
            let resident = {
                let _env = if latency_diagnostics_enabled {
                    ResidentEnvGuard::set(&[
                        ("XLOG_REQUIRE_RESIDENT_RECURSION", "1"),
                        (RESIDENT_LATENCY_DIAGNOSTICS_ENV, "1"),
                    ])
                } else {
                    ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")])
                };
                program.evaluate_with_options(provider.clone(), HashMap::new(), true)?
            };
            assert_eq!(
                program.resident_certification_initializations(),
                1,
                "resident corpus run {run} must reuse the single cached certification"
            );
            let elapsed_seconds = started.elapsed().as_secs_f64();
            if run < WARMUP_RUNS {
                warmup_seconds.push(elapsed_seconds);
            } else {
                resident_seconds.push(elapsed_seconds);
            }
            assert_eq!(
                snapshot_query_results(provider.as_ref(), &resident)?,
                baseline_snapshot,
                "resident corpus run {run} changed query semantics"
            );

            let resident_stats = resident.stats.as_ref().expect("resident profile");
            let resident_physical_scans = op_count(resident_stats, "scan");
            let resident_physical_filters = op_count(resident_stats, "filter");
            let graph = resident_stats
                .resident_graph
                .as_ref()
                .expect("resident selection telemetry");
            eprintln!(
                "resident operation profile run {run}: semantic_scans={} semantic_filters={} physical_scans={resident_physical_scans} physical_filters={resident_physical_filters}",
                graph.semantic_scan_invocations, graph.semantic_filter_invocations
            );
            assert_eq!(graph.semantic_scan_invocations, expected_semantic_scans);
            assert_eq!(graph.semantic_filter_invocations, expected_semantic_filters);
            assert_eq!(
                resident_physical_scans as u64,
                graph.device_scan_invocations
            );
            assert_eq!(
                resident_physical_filters as u64,
                graph.device_filter_invocations
            );
            assert_eq!(
                graph.selection,
                ResidentGraphSelectionKind::ResidentConditionalGraph
            );
            assert_eq!(graph.conditional_graph_launches, 1);
            assert_eq!(graph.terminal_synchronizations, 1);
            assert_eq!(graph.host_iterations, 0);
            assert_eq!(graph.host_allocations, 0);
            assert_eq!(graph.host_status_injections, 0);
            assert_eq!(graph.deterministic_d2h_violations, 0);
            assert_eq!(graph.host_dispatched_scan_ops, 0);
            assert_eq!(graph.host_dispatched_filter_ops, 0);
            assert!(graph.device_scan_invocations >= graph.semantic_scan_invocations);
            assert!(graph.device_filter_invocations >= graph.semantic_filter_invocations);
            assert_eq!(
                graph.deferred_profile.timed_scan_filter_invocations,
                graph.device_scan_invocations + graph.device_filter_invocations
            );
            assert!(graph.deferred_profile.device_elapsed_ns > 0);
            assert_eq!(graph.deferred_profile.final_sync_misattributed_ns, 0);
            let device_elapsed_seconds =
                graph.deferred_profile.device_elapsed_ns as f64 / 1_000_000_000.0;
            if run < WARMUP_RUNS {
                warmup_device_seconds.push(device_elapsed_seconds);
            } else {
                device_seconds.push(device_elapsed_seconds);
            }
            assert_eq!(graph.core_transfers.tracked_htod_calls, 0);
            assert_eq!(graph.core_transfers.tracked_htod_bytes, 0);
            assert_eq!(graph.core_transfers.tracked_dtoh_calls, 0);
            assert_eq!(graph.core_transfers.tracked_dtoh_bytes, 0);
            assert_eq!(graph.core_transfers.provider_dtoh_calls, 0);
            assert_eq!(graph.core_transfers.untracked_metadata_dtoh_calls, 0);
            assert_eq!(graph.final_observation.dtoh_calls, 1);
            assert_eq!(
                graph.final_observation.dtoh_bytes,
                60 + 8 * graph.staged_store_mutations
            );
            assert_eq!(graph.final_observation.pinned_receipts, 1);
            let json = resident_stats.format_json();
            assert!(json.contains("\"resident_graph\""), "{json}");
            assert!(
                json.contains("\"selection\":\"resident_conditional_graph\""),
                "{json}"
            );
            assert!(
                json.contains(&format!(
                    "\"semantic_scan_invocations\":{expected_semantic_scans}"
                )),
                "{json}"
            );
            assert!(
                json.contains(&format!(
                    "\"semantic_filter_invocations\":{expected_semantic_filters}"
                )),
                "{json}"
            );
            drop(resident);
        }
        assert_eq!(program.resident_certification_initializations(), 1);
        assert_eq!(warmup_seconds.len(), WARMUP_RUNS);
        assert_eq!(resident_seconds.len(), MEASURED_RUNS);
        let compile_plus_first_resident_seconds =
            compile_and_certification_seconds + warmup_seconds[0];
        let max_seconds = warmup_seconds
            .iter()
            .chain(&resident_seconds)
            .copied()
            .fold(0.0_f64, f64::max);
        let mut sorted_resident_seconds = resident_seconds.clone();
        let median_seconds = median_seconds(&mut sorted_resident_seconds);
        eprintln!(
            "resident corpus latency: compile_and_certification_seconds={compile_and_certification_seconds:.6} compile_plus_first_resident_seconds={compile_plus_first_resident_seconds:.6} warmup_end_to_end_seconds={warmup_seconds:?} measured_end_to_end_seconds={resident_seconds:?} warmup_device_event_seconds={warmup_device_seconds:?} measured_device_event_seconds={device_seconds:?} median_measured_end_to_end_seconds={median_seconds:.6} max_all_end_to_end_seconds={max_seconds:.6}"
        );
        assert!(
            median_seconds <= 1.25,
            "five-run steady-state resident corpus median {median_seconds:.6}s exceeds 1.25s: {resident_seconds:?}"
        );
        assert!(
            max_seconds <= 1.75,
            "seven-run resident corpus max {max_seconds:.6}s exceeds 1.75s: warmup={warmup_seconds:?} measured={resident_seconds:?}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires the exact external issue corpus checkout and serialized CUDA"]
    fn pinned_corpus_resident_latency_phase_diagnostic() -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let corpus = std::path::PathBuf::from(
            std::env::var("XLOG_PINNED_CORPUS_ROOT")
                .expect("XLOG_PINNED_CORPUS_ROOT must name the pinned corpus checkout"),
        );
        assert_exact_clean_corpus(&corpus);
        let compile_started = std::time::Instant::now();
        let program = corpus_program(&corpus)?;
        eprintln!(
            "resident latency setup: compile_ns={}",
            u64::try_from(compile_started.elapsed().as_nanos()).unwrap_or(u64::MAX)
        );
        let Some(provider) = pinned_corpus_test_provider() else {
            return Ok(());
        };
        let baseline = {
            let _env = ResidentEnvGuard::set(&[("XLOG_DISABLE_RESIDENT_RECURSION", "1")]);
            program.evaluate_with_options(provider.clone(), HashMap::new(), true)?
        };
        let expected = snapshot_query_results(provider.as_ref(), &baseline)?;
        drop(baseline);

        RESIDENT_LATENCY_SAMPLE.store(0, Ordering::Relaxed);
        for run in 0..5 {
            let evaluate_started = std::time::Instant::now();
            let resident = {
                let _env = ResidentEnvGuard::set(&[
                    ("XLOG_REQUIRE_RESIDENT_RECURSION", "1"),
                    (RESIDENT_LATENCY_DIAGNOSTICS_ENV, "1"),
                ]);
                program.evaluate_with_options(provider.clone(), HashMap::new(), true)?
            };
            let evaluate_return_ns =
                u64::try_from(evaluate_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            assert_eq!(
                snapshot_query_results(provider.as_ref(), &resident)?,
                expected,
                "resident latency diagnostic run {run} changed query semantics"
            );
            let graph = resident
                .stats
                .as_ref()
                .and_then(|stats| stats.resident_graph.as_ref())
                .expect("resident latency diagnostic telemetry");
            assert_eq!(
                graph.selection,
                ResidentGraphSelectionKind::ResidentConditionalGraph
            );
            let query_buffers = resident.queries.len();
            let manager_bytes_before_result_drop = provider.memory().allocated_bytes();
            let result_drop_started = std::time::Instant::now();
            drop(resident);
            let result_drop_ns =
                u64::try_from(result_drop_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let manager_bytes_after_result_drop = provider.memory().allocated_bytes();
            let result_manager_bytes_released =
                manager_bytes_before_result_drop.saturating_sub(manager_bytes_after_result_drop);
            eprintln!(
                "resident latency result teardown: sample={run} evaluate_return_ns={evaluate_return_ns} result_drop_ns={result_drop_ns} query_buffers={query_buffers} manager_bytes_before={manager_bytes_before_result_drop} manager_bytes_after={manager_bytes_after_result_drop} manager_bytes_released={result_manager_bytes_released} deallocation_calls=unavailable"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a serialized release-mode CUDA acceptance run"]
    fn resident_disconnected_four_thousand_rule_scaling_acceptance() -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let corpus = std::path::PathBuf::from(
            std::env::var("XLOG_PINNED_CORPUS_ROOT")
                .expect("XLOG_PINNED_CORPUS_ROOT must name the pinned corpus checkout"),
        );
        assert_exact_clean_corpus(&corpus);
        let base_program = corpus_program(&corpus)?;
        let entry = corpus.join("scenarios/acceptance/issue1/q01_blind.xlog");
        let mut augmented_source = std::fs::read_to_string(&entry).map_err(|error| {
            XlogError::Execution(format!("failed to read {}: {error}", entry.display()))
        })?;
        augmented_source.push_str("\npred disconnected_seed(u32).\n");
        for family in 0..4_000 {
            augmented_source.push_str(&format!("pred disconnected_family_{family}(u32).\n"));
            augmented_source.push_str(&format!(
                "disconnected_family_{family}(X) :- disconnected_seed(X).\n"
            ));
        }
        let resolver = xlog_logic::compile::load_modules(&entry, vec![corpus.join("programs")])
            .map_err(|error| XlogError::Compilation(error.to_string()))?;
        let augmented_program = LogicProgram::compile_with_resolver(&augmented_source, &resolver)?;
        let Some(provider) = pinned_corpus_test_provider() else {
            return Ok(());
        };

        const WARMUP_PAIRS: usize = 2;
        const MEASURED_PAIRS: usize = 5;

        let mut warmup_base_seconds = Vec::with_capacity(WARMUP_PAIRS);
        let mut warmup_augmented_seconds = Vec::with_capacity(WARMUP_PAIRS);
        let mut base_seconds = Vec::with_capacity(MEASURED_PAIRS);
        let mut augmented_seconds = Vec::with_capacity(MEASURED_PAIRS);
        let mut expected_snapshot = None;
        let mut expected_profile = None;
        for pair in 0..(WARMUP_PAIRS + MEASURED_PAIRS) {
            let augmented_order = if pair % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for augmented in augmented_order {
                let program = if augmented {
                    &augmented_program
                } else {
                    &base_program
                };
                let started = std::time::Instant::now();
                let result = {
                    let _env = ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")]);
                    program.evaluate_with_options(provider.clone(), HashMap::new(), true)?
                };
                let elapsed = started.elapsed().as_secs_f64();
                match (pair < WARMUP_PAIRS, augmented) {
                    (true, false) => warmup_base_seconds.push(elapsed),
                    (true, true) => warmup_augmented_seconds.push(elapsed),
                    (false, false) => base_seconds.push(elapsed),
                    (false, true) => augmented_seconds.push(elapsed),
                }

                let sample_kind = if augmented { "augmented" } else { "base" };
                let snapshot = snapshot_query_results(provider.as_ref(), &result)?;
                if let Some(expected) = &expected_snapshot {
                    assert_eq!(
                        &snapshot, expected,
                        "{sample_kind} resident pair {pair} changed query output"
                    );
                } else {
                    assert!(
                        !augmented,
                        "first resident scaling sample must be the base plan"
                    );
                    expected_snapshot = Some(snapshot);
                }

                let stats = result.stats.as_ref().expect("resident scaling profile");
                let graph = stats
                    .resident_graph
                    .as_ref()
                    .expect("resident scaling graph telemetry");
                assert_eq!(
                    graph.selection,
                    ResidentGraphSelectionKind::ResidentConditionalGraph
                );
                assert_eq!(graph.conditional_graph_launches, 1);
                assert_eq!(
                    op_count(stats, "scan") as u64,
                    graph.device_scan_invocations
                );
                assert_eq!(
                    op_count(stats, "filter") as u64,
                    graph.device_filter_invocations
                );
                let profile = (
                    strata_op_profile(stats),
                    graph.device_scan_invocations,
                    graph.device_filter_invocations,
                    graph.semantic_scan_invocations,
                    graph.semantic_filter_invocations,
                    graph.deferred_profile.timed_scan_filter_invocations,
                );
                if let Some(expected) = &expected_profile {
                    assert_eq!(
                        &profile, expected,
                        "{sample_kind} resident pair {pair} changed semantic or device op counts"
                    );
                } else {
                    assert!(
                        !augmented,
                        "first resident scaling profile must be the base plan"
                    );
                    expected_profile = Some(profile);
                }
                drop(result);
            }
        }

        let mut base_median_samples = base_seconds.clone();
        let mut augmented_median_samples = augmented_seconds.clone();
        let base_median = median_seconds(&mut base_median_samples);
        let augmented_median = median_seconds(&mut augmented_median_samples);
        let paired_deltas = augmented_seconds
            .iter()
            .zip(&base_seconds)
            .map(|(augmented, base)| augmented - base)
            .collect::<Vec<_>>();
        let mut paired_delta_samples = paired_deltas.clone();
        let paired_delta_median = median_seconds(&mut paired_delta_samples);
        let allowed_delta = (base_median * 0.10).max(0.100);
        eprintln!(
            "disconnected 4,000-rule resident timings: warmup_base={warmup_base_seconds:?} warmup_augmented={warmup_augmented_seconds:?} measured_base={base_seconds:?} measured_augmented={augmented_seconds:?} paired_deltas={paired_deltas:?} base_median={base_median:.6}s augmented_median={augmented_median:.6}s paired_delta_median={paired_delta_median:.6}s allowed_delta={allowed_delta:.6}s"
        );
        assert!(
            augmented_median - base_median <= allowed_delta,
            "disconnected 4,000-rule resident median delta {:.6}s exceeds {:.6}s: base={base_seconds:?} augmented={augmented_seconds:?}",
            augmented_median - base_median,
            allowed_delta,
        );
        assert!(
            paired_delta_median <= allowed_delta,
            "disconnected 4,000-rule resident paired median delta {paired_delta_median:.6}s exceeds {allowed_delta:.6}s: base={base_seconds:?} augmented={augmented_seconds:?} paired={paired_deltas:?}"
        );
        Ok(())
    }

    fn assert_required_resident_semantics(
        source: &str,
        case: &str,
        expected_query_schema: Option<&Schema>,
        expected_query_types: Option<&[ScalarType]>,
        expected_query_rows: Option<usize>,
    ) -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let program = LogicProgram::compile(source)?;
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let baseline = {
            let _env = ResidentEnvGuard::set(&[("XLOG_DISABLE_RESIDENT_RECURSION", "1")]);
            program.evaluate_with_options(provider.clone(), HashMap::new(), true)?
        };
        let expected = snapshot_query_results(provider.as_ref(), &baseline)?;
        if let Some(expected_query_schema) = expected_query_schema {
            assert_eq!(expected.len(), 1, "schema witness must have one query");
            assert_eq!(
                &expected[0].schema, expected_query_schema,
                "pre-change legacy query schema witness changed for {case}"
            );
        }
        if let Some(expected_query_types) = expected_query_types {
            assert_eq!(expected.len(), 1, "type witness must have one query");
            assert_eq!(
                expected[0]
                    .schema
                    .columns
                    .iter()
                    .map(|(_, scalar)| *scalar)
                    .collect::<Vec<_>>(),
                expected_query_types,
                "pre-change legacy query types changed for {case}"
            );
        }
        if let Some(expected_query_rows) = expected_query_rows {
            assert_eq!(expected.len(), 1, "row witness must have one query");
            assert_eq!(
                expected[0].rows.len(),
                expected_query_rows,
                "pre-change legacy query row count changed for {case}"
            );
        }
        drop(baseline);
        let resident = {
            let _env = ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")]);
            program.evaluate_with_options(provider.clone(), HashMap::new(), true)?
        };
        assert_eq!(
            snapshot_query_results(provider.as_ref(), &resident)?,
            expected,
            "resident semantic case {case} diverged"
        );
        let graph = resident
            .stats
            .as_ref()
            .and_then(|stats| stats.resident_graph.as_ref())
            .expect("resident semantic telemetry");
        assert_eq!(
            graph.selection,
            ResidentGraphSelectionKind::ResidentConditionalGraph,
            "resident semantic case {case} did not use the production graph"
        );
        assert_eq!(graph.conditional_graph_launches, 1);
        assert_eq!(graph.core_transfers.tracked_htod_calls, 0);
        assert_eq!(graph.core_transfers.tracked_htod_bytes, 0);
        assert_eq!(graph.core_transfers.tracked_dtoh_calls, 0);
        assert_eq!(graph.core_transfers.tracked_dtoh_bytes, 0);
        assert_eq!(graph.core_transfers.provider_dtoh_calls, 0);
        assert_eq!(graph.core_transfers.untracked_metadata_dtoh_calls, 0);
        assert_eq!(graph.deterministic_d2h_violations, 0);
        assert_eq!(graph.final_observation.dtoh_calls, 1);
        assert_eq!(graph.final_observation.pinned_receipts, 1);
        Ok(())
    }

    fn program_with_authored_query_prefix(
        source: &str,
        original_head: &str,
        authored_head: &str,
    ) -> Result<Program> {
        let mut program = xlog_logic::parse_program(source)?;
        let mut renamed_declarations = 0usize;
        for declaration in &mut program.predicates {
            if declaration.name == original_head {
                declaration.name = authored_head.to_string();
                renamed_declarations += 1;
            }
        }
        let mut renamed_rules = 0usize;
        for rule in &mut program.rules {
            if rule.head.predicate == original_head {
                rule.head.predicate = authored_head.to_string();
                renamed_rules += 1;
            }
        }
        let mut renamed_queries = 0usize;
        for query in &mut program.queries {
            if query.atom.predicate == original_head {
                query.atom.predicate = authored_head.to_string();
                renamed_queries += 1;
            }
        }
        assert_eq!(renamed_declarations, 1);
        assert!(renamed_rules >= 1);
        assert_eq!(renamed_queries, 1);
        Ok(program)
    }

    fn compile_program_with_authored_query_prefix(
        source: &str,
        original_head: &str,
        authored_head: &str,
    ) -> Result<LogicProgram> {
        LogicProgram::compile_program(program_with_authored_query_prefix(
            source,
            original_head,
            authored_head,
        )?)
    }

    fn assert_required_resident_authored_prefix_semantics(source: &str, case: &str) -> Result<()> {
        const AUTHORED_HEAD: &str = "__xlog_query_authored";
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let program = compile_program_with_authored_query_prefix(source, "answer", AUTHORED_HEAD)?;
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let explicit_schema = Schema::new(vec![("external_value".to_string(), ScalarType::Symbol)]);
        let baseline = {
            let _env = ResidentEnvGuard::set(&[("XLOG_DISABLE_RESIDENT_RECURSION", "1")]);
            program.evaluate_with_options(
                provider.clone(),
                HashMap::from([(
                    AUTHORED_HEAD.to_string(),
                    provider.create_empty_buffer(explicit_schema.clone())?,
                )]),
                true,
            )?
        };
        let expected = snapshot_query_results(provider.as_ref(), &baseline)?;
        assert_eq!(expected.len(), 1);
        drop(baseline);
        let resident = {
            let _env = ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")]);
            program.evaluate_with_options(
                provider.clone(),
                HashMap::from([(
                    AUTHORED_HEAD.to_string(),
                    provider.create_empty_buffer(explicit_schema)?,
                )]),
                true,
            )?
        };
        assert_eq!(
            snapshot_query_results(provider.as_ref(), &resident)?,
            expected,
            "resident authored-prefix case {case} diverged"
        );
        let graph = resident
            .stats
            .as_ref()
            .and_then(|stats| stats.resident_graph.as_ref())
            .expect("resident authored-prefix telemetry");
        assert_eq!(
            graph.selection,
            ResidentGraphSelectionKind::ResidentConditionalGraph,
            "resident authored-prefix case {case} declined"
        );
        assert_eq!(graph.conditional_graph_launches, 1);
        Ok(())
    }

    #[test]
    fn required_resident_preserves_programmatic_authored_query_prefix_empty_input() -> Result<()> {
        assert_required_resident_authored_prefix_semantics(
            r#"
                pred source(symbol).
                pred answer(symbol).
                answer(X) :- source(X).
                ?- answer(X).
            "#,
            "one authored rule",
        )
    }

    #[test]
    fn required_resident_does_not_treat_programmatic_authored_prefix_rules_as_generated(
    ) -> Result<()> {
        assert_required_resident_authored_prefix_semantics(
            r#"
                pred left_source(symbol).
                pred right_source(symbol).
                pred answer(symbol).
                answer(X) :- left_source(X).
                answer(X) :- right_source(X).
                ?- answer(X).
            "#,
            "two authored rules",
        )
    }

    #[test]
    fn compile_program_rejects_exact_generated_query_head_collision() -> Result<()> {
        let program = program_with_authored_query_prefix(
            r#"
                pred source(symbol).
                pred answer(symbol).
                answer(X) :- source(X).
                ?- answer(X).
            "#,
            "answer",
            "__xlog_query_0",
        )?;
        let error = match LogicProgram::compile_program(program) {
            Ok(_) => panic!("exact compiler-generated query head collision must be rejected"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("authored relation __xlog_query_0 collides with generated query head"),
            "unexpected collision error: {error}"
        );
        Ok(())
    }

    #[test]
    fn compiler_generated_query_relation_validation_is_exact_and_host_only() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                pred source(symbol).
                ?- source(X).
            "#,
        )?;

        let error = program
            .reject_compiler_generated_query_relation_names(["__xlog_query_0"], "persistent caller")
            .expect_err("an exact compiler-generated query head must be rejected");
        match error {
            XlogError::Execution(message) => assert_eq!(
                message,
                "persistent caller relation __xlog_query_0 collides with generated query head"
            ),
            other => panic!("expected typed execution rejection, got {other:?}"),
        }

        program.reject_compiler_generated_query_relation_names(
            ["__xlog_query_authored"],
            "persistent caller",
        )?;
        Ok(())
    }

    #[test]
    fn compiler_generated_query_relation_validation_rejects_provenance_mutation() -> Result<()> {
        let source = r#"
            pred source(symbol).
            ?- source(X).
        "#;

        let mut omitted = LogicProgram::compile(source)?;
        let LogicExecutionPlan::Ordinary(plan) = &mut omitted.plan else {
            panic!("ordinary program must compile to an ordinary plan");
        };
        plan.generated_query_rules.clear();
        let error = omitted
            .reject_compiler_generated_query_relation_names(std::iter::empty(), "caller input")
            .expect_err("omitted compiler provenance must be rejected");
        assert!(error.to_string().contains(
            "compiler-generated query provenance count 0 does not match authored query count 1"
        ));

        let mut repositioned = LogicProgram::compile(source)?;
        let LogicExecutionPlan::Ordinary(plan) = &mut repositioned.plan else {
            panic!("ordinary program must compile to an ordinary plan");
        };
        plan.generated_query_rules[0].query_index = 1;
        let error = repositioned
            .reject_compiler_generated_query_relation_names(std::iter::empty(), "caller input")
            .expect_err("repositioned compiler provenance must be rejected");
        assert!(error
            .to_string()
            .contains("compiler-generated query provenance position 0 carries query index 1"));

        let mut renamed = LogicProgram::compile(source)?;
        let LogicExecutionPlan::Ordinary(plan) = &mut renamed.plan else {
            panic!("ordinary program must compile to an ordinary plan");
        };
        let provenance = &plan.generated_query_rules[0];
        plan.rules_by_scc[provenance.scc_index][provenance.rule_index].head =
            "__xlog_query_spoof".to_string();
        let error = renamed
            .reject_compiler_generated_query_relation_names(std::iter::empty(), "caller input")
            .expect_err("renamed compiler-generated query head must be rejected");
        assert!(error.to_string().contains(
            "compiler-generated query provenance 0 expects head __xlog_query_0 but references authored head __xlog_query_spoof"
        ));
        Ok(())
    }

    #[test]
    fn cloned_program_shares_reusable_state_identity_but_recompile_does_not() -> Result<()> {
        let source = r#"
            pred source(symbol).
            ?- source(X).
        "#;
        let original = LogicProgram::compile(source)?;
        let cloned = original.clone();
        let recompiled = LogicProgram::compile(source)?;

        cloned.validate_reusable_state_identity(
            &original.reusable_state_identity,
            "materialized cache",
        )?;
        let error = recompiled
            .validate_reusable_state_identity(
                &original.reusable_state_identity,
                "materialized cache",
            )
            .expect_err("independent compilation must have a distinct reusable-state identity");
        assert!(matches!(error, XlogError::Execution(_)));
        assert_eq!(
            error.to_string(),
            "Execution error: materialized cache belongs to a different compiled logic program"
        );
        Ok(())
    }

    #[test]
    fn foreign_cache_and_runtime_are_rejected_before_evaluation_work() -> Result<()> {
        let source = r#"
            pred source(u32).
            pred out(u32).
            out(X) :- source(X).
            ?- out(X).
        "#;
        let program = LogicProgram::compile(source)?;
        let foreign_program = LogicProgram::compile(source)?;
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let base_store = program.create_relation_store(provider.clone())?;
        let (_, cache) =
            program.evaluate_with_relation_store_and_cache(provider.clone(), &base_store, false)?;
        let allocations_before_cache = provider.memory().alloc_count();

        let error = match foreign_program.evaluate_cached_relation_store(provider.clone(), &cache) {
            Ok(_) => panic!("independently compiled program must reject a foreign cache"),
            Err(error) => error,
        };
        assert_eq!(
            error.to_string(),
            "Execution error: materialized cache belongs to a different compiled logic program"
        );
        assert_eq!(provider.memory().alloc_count(), allocations_before_cache);

        let mut runtime = program.create_session_runtime(provider.clone(), &base_store, false)?;
        let runtime_store_before = std::ptr::from_ref(runtime.executor.store());
        let source_version_before = runtime.executor.store().version("source");
        let allocations_before_runtime = provider.memory().alloc_count();
        let error =
            match foreign_program.evaluate_with_session_runtime(provider.clone(), &mut runtime) {
                Ok(_) => panic!("independently compiled program must reject a foreign runtime"),
                Err(error) => error,
            };
        assert_eq!(
            error.to_string(),
            "Execution error: session runtime belongs to a different compiled logic program"
        );
        assert_eq!(provider.memory().alloc_count(), allocations_before_runtime);
        assert_eq!(
            std::ptr::from_ref(runtime.executor.store()),
            runtime_store_before
        );
        assert_eq!(
            runtime.executor.store().version("source"),
            source_version_before
        );
        Ok(())
    }

    #[test]
    fn foreign_reusable_state_is_rejected_before_delta_take_or_device_work() -> Result<()> {
        let source = r#"
            pred source(u32).
            pred out(u32).
            source(1).
            out(X) :- source(X).
            ?- out(X).
        "#;
        let program = LogicProgram::compile(source)?;
        let foreign_program = LogicProgram::compile(source)?;
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let mut base_store = program.create_relation_store(provider.clone())?;
        let (_, initial_cache) =
            program.evaluate_with_relation_store_and_cache(provider.clone(), &base_store, false)?;
        let mut cache = Some(initial_cache);
        let mut runtime = None;
        let cache_before = cache.as_ref().map(std::ptr::from_ref);
        let source_version_before = base_store.version("source");
        let mut raw_delta_store = program.create_relation_store(provider.clone())?;
        let raw_insert = raw_delta_store
            .remove("source")
            .expect("inline source fact must materialize a nonempty raw delta");
        let raw_deltas = HashMap::from([(
            "source".to_string(),
            RelationDelta::new(Some(raw_insert), None),
        )]);
        let allocations_before_raw = provider.memory().alloc_count();

        let error = match foreign_program.prepare_relation_deltas_commit_with_session_runtime(
            provider.clone(),
            &mut base_store,
            &mut cache,
            &mut runtime,
            raw_deltas,
        ) {
            Ok(_) => panic!("raw delta preparation must reject a foreign cache"),
            Err(error) => error,
        };
        assert_eq!(
            error.to_string(),
            "Execution error: materialized cache belongs to a different compiled logic program"
        );
        assert_eq!(provider.memory().alloc_count(), allocations_before_raw);
        assert_eq!(cache.as_ref().map(std::ptr::from_ref), cache_before);
        assert!(runtime.is_none());
        assert_eq!(base_store.version("source"), source_version_before);

        let mut no_cache = None;
        let mut foreign_runtime =
            Some(program.create_session_runtime(provider.clone(), &base_store, false)?);
        let runtime_before = foreign_runtime.as_ref().map(std::ptr::from_ref);
        let mut prepared_delta_store = program.create_relation_store(provider.clone())?;
        let prepared_insert = prepared_delta_store
            .remove("source")
            .expect("inline source fact must materialize a nonempty prepared delta");
        let prepared_batch = program.prepare_relation_delta_batch(
            provider.as_ref(),
            vec![(
                "source".to_string(),
                RelationDelta::new(Some(prepared_insert), None),
            )],
            &BTreeSet::new(),
        )?;
        let allocations_before_prepared = provider.memory().alloc_count();
        let error = match foreign_program.prepare_relation_delta_commit_with_session_runtime(
            provider.clone(),
            &mut base_store,
            &mut no_cache,
            &mut foreign_runtime,
            prepared_batch,
        ) {
            Ok(_) => panic!("prepared delta commit must reject a foreign runtime"),
            Err(error) => error,
        };
        assert_eq!(
            error.to_string(),
            "Execution error: session runtime belongs to a different compiled logic program"
        );
        assert_eq!(provider.memory().alloc_count(), allocations_before_prepared);
        assert!(no_cache.is_none());
        assert_eq!(
            foreign_runtime.as_ref().map(std::ptr::from_ref),
            runtime_before
        );
        assert_eq!(base_store.version("source"), source_version_before);

        let mut ordered_delta_store = program.create_relation_store(provider.clone())?;
        let ordered_insert = ordered_delta_store
            .remove("source")
            .expect("inline source fact must materialize a nonempty ordered delta");
        let allocations_before_ordered = provider.memory().alloc_count();
        let error = match foreign_program.apply_relation_delta_batch(
            provider.clone(),
            &mut base_store,
            &mut cache,
            vec![(
                "source".to_string(),
                RelationDelta::new(Some(ordered_insert), None),
            )],
        ) {
            Ok(_) => panic!("ordered delta application must reject a foreign cache"),
            Err(error) => error,
        };
        assert_eq!(
            error.to_string(),
            "Execution error: materialized cache belongs to a different compiled logic program"
        );
        assert_eq!(
            provider.memory().alloc_count(),
            allocations_before_ordered,
            "identity validation must run before ordered device coalescing"
        );
        assert_eq!(cache.as_ref().map(std::ptr::from_ref), cache_before);
        assert_eq!(base_store.version("source"), source_version_before);
        Ok(())
    }

    #[test]
    fn persistent_relation_store_rejects_generated_query_head_before_setup() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                pred source(symbol).
                ?- source(X).
            "#,
        )?;
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let mut store = program.create_relation_store(provider.clone())?;
        let query_schema = program
            .schemas
            .get("__xlog_query_0")
            .expect("compiler-generated query schema")
            .clone();
        store.put(
            "__xlog_query_0",
            provider.create_empty_buffer(query_schema)?,
        );
        let mut store_before = store
            .names()
            .map(|name| {
                (
                    name.to_string(),
                    store.get(name).expect("named relation").num_rows(),
                )
            })
            .collect::<Vec<_>>();
        store_before.sort_unstable();
        let allocations_before = provider.memory().alloc_count();

        let error = match program.evaluate_with_relation_store(provider.clone(), &store, false) {
            Ok(_) => panic!("persistent caller must not seed a generated query head"),
            Err(error) => error,
        };
        assert!(matches!(error, XlogError::Execution(_)));
        assert!(error.to_string().contains(
            "persistent caller relation __xlog_query_0 collides with generated query head"
        ));
        assert_eq!(provider.memory().alloc_count(), allocations_before);
        let mut store_after = store
            .names()
            .map(|name| {
                (
                    name.to_string(),
                    store.get(name).expect("named relation").num_rows(),
                )
            })
            .collect::<Vec<_>>();
        store_after.sort_unstable();
        assert_eq!(store_after, store_before);
        Ok(())
    }

    #[test]
    fn persistent_session_rejects_generated_query_head_before_setup() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                pred source(symbol).
                ?- source(X).
            "#,
        )?;
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let mut store = program.create_relation_store(provider.clone())?;
        let query_schema = program
            .schemas
            .get("__xlog_query_0")
            .expect("compiler-generated query schema")
            .clone();
        store.put(
            "__xlog_query_0",
            provider.create_empty_buffer(query_schema)?,
        );
        let mut store_before = store
            .names()
            .map(|name| {
                (
                    name.to_string(),
                    store.get(name).expect("named relation").num_rows(),
                )
            })
            .collect::<Vec<_>>();
        store_before.sort_unstable();
        let allocations_before = provider.memory().alloc_count();

        let error = match program.create_session_runtime(provider.clone(), &store, false) {
            Ok(_) => panic!("persistent session must not seed a generated query head"),
            Err(error) => error,
        };
        assert!(matches!(error, XlogError::Execution(_)));
        assert!(error.to_string().contains(
            "persistent caller relation __xlog_query_0 collides with generated query head"
        ));
        assert_eq!(provider.memory().alloc_count(), allocations_before);
        let mut store_after = store
            .names()
            .map(|name| {
                (
                    name.to_string(),
                    store.get(name).expect("named relation").num_rows(),
                )
            })
            .collect::<Vec<_>>();
        store_after.sort_unstable();
        assert_eq!(store_after, store_before);
        Ok(())
    }

    #[test]
    fn raw_delta_preparation_rejects_generated_query_head_without_consuming_state() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                pred source(symbol).
                ?- source(X).
            "#,
        )?;
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let mut store = program.create_relation_store(provider.clone())?;
        let (_, cached_store) =
            program.evaluate_with_relation_store_and_cache(provider.clone(), &store, false)?;
        let mut cached_store = Some(cached_store);
        let cached_store_before = cached_store.as_ref().map(std::ptr::from_ref);
        let mut session_runtime = None;
        let mut store_before = store
            .names()
            .map(|name| {
                (
                    name.to_string(),
                    store.get(name).expect("named relation").num_rows(),
                )
            })
            .collect::<Vec<_>>();
        store_before.sort_unstable();
        let allocations_before = provider.memory().alloc_count();
        let deltas =
            HashMap::from([("__xlog_query_0".to_string(), RelationDelta::new(None, None))]);

        let error = match program.prepare_relation_deltas_commit_with_session_runtime(
            provider.clone(),
            &mut store,
            &mut cached_store,
            &mut session_runtime,
            deltas,
        ) {
            Ok(_) => panic!("delta preparation must reject a generated query head"),
            Err(error) => error,
        };
        assert!(matches!(error, XlogError::Execution(_)));
        assert!(error
            .to_string()
            .contains("caller delta relation __xlog_query_0 collides with generated query head"));
        assert_eq!(provider.memory().alloc_count(), allocations_before);
        assert_eq!(
            cached_store.as_ref().map(std::ptr::from_ref),
            cached_store_before
        );
        assert!(session_runtime.is_none());
        let mut store_after = store
            .names()
            .map(|name| {
                (
                    name.to_string(),
                    store.get(name).expect("named relation").num_rows(),
                )
            })
            .collect::<Vec<_>>();
        store_after.sort_unstable();
        assert_eq!(store_after, store_before);
        Ok(())
    }

    #[test]
    fn ordered_delta_preparation_rejects_generated_query_head_before_device_work() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                pred source(symbol).
                source("payload").
                ?- source(X).
            "#,
        )?;
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let mut insert_store = program.create_relation_store(provider.clone())?;
        let insert = insert_store
            .remove("source")
            .expect("inline source fact must materialize a nonempty insert");
        let mut delete_store = program.create_relation_store(provider.clone())?;
        let delete = delete_store
            .remove("source")
            .expect("inline source fact must materialize a nonempty delete");
        let allocations_before = provider.memory().alloc_count();

        let error = match program.prepare_relation_delta_batch(
            provider.as_ref(),
            vec![
                (
                    "__xlog_query_0".to_string(),
                    RelationDelta::new(Some(insert), None),
                ),
                (
                    "__xlog_query_0".to_string(),
                    RelationDelta::new(None, Some(delete)),
                ),
            ],
            &BTreeSet::from(["__xlog_query_0".to_string()]),
        ) {
            Ok(_) => panic!("ordered delta preparation must reject a generated query head"),
            Err(error) => error,
        };
        assert!(matches!(error, XlogError::Execution(_)));
        assert!(error
            .to_string()
            .contains("caller delta relation __xlog_query_0 collides with generated query head"));
        assert_eq!(provider.memory().alloc_count(), allocations_before);
        Ok(())
    }

    #[test]
    fn resident_rejects_caller_input_for_exact_generated_query_head_before_setup() -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let program = LogicProgram::compile(
            r#"
                pred source(symbol).
                ?- source(X).
            "#,
        )?;
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let generated_schema = program
            .schemas
            .get("__xlog_query_0")
            .expect("generated query schema")
            .clone();
        for policy in [
            &[][..],
            &[("XLOG_DISABLE_RESIDENT_RECURSION", "1")][..],
            &[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")][..],
        ] {
            let input = provider.create_empty_buffer(generated_schema.clone())?;
            let allocations_before = provider.memory().alloc_count();
            let _env = ResidentEnvGuard::set(policy);
            let error = match program.evaluate_with_options(
                provider.clone(),
                HashMap::from([("__xlog_query_0".to_string(), input)]),
                true,
            ) {
                Ok(_) => panic!("caller input must not occupy a generated query head"),
                Err(error) => error,
            };
            assert!(
                error.to_string().contains(
                    "caller input relation __xlog_query_0 collides with generated query head"
                ),
                "unexpected caller-input collision error: {error}"
            );
            assert_eq!(
                provider.memory().alloc_count(),
                allocations_before,
                "generated-head collision must fail before resident setup"
            );
        }
        Ok(())
    }

    #[test]
    fn resident_executor_distinguishes_derived_placeholders_from_explicit_empty_inputs(
    ) -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                pred source(symbol).
                pred answer(symbol, symbol).
                pred seeded_derived(symbol).
                seeded_derived("seed").
                seeded_derived(X) :- source(X).
                answer("yes", X) :- source(X).
                ?- answer(Outcome, Claim).
            "#,
        )?;
        let LogicExecutionPlan::Ordinary(plan) = &program.plan else {
            panic!("ordinary test program must compile to an ordinary plan");
        };
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };

        let compiler_seeded =
            program.prepare_resident_executor(&provider, HashMap::new(), false, plan)?;
        assert!(compiler_seeded.store().get("source").is_some());
        assert!(compiler_seeded.store().get("answer").is_none());
        assert_eq!(
            compiler_seeded
                .store()
                .get("seeded_derived")
                .expect("derived relation with inline facts must be seeded")
                .cached_row_count(),
            Some(1),
        );

        let explicit_schema = Schema::new(vec![
            ("external_outcome".into(), ScalarType::Symbol),
            ("external_claim".into(), ScalarType::Symbol),
        ]);
        let explicit_empty = provider.create_empty_buffer(explicit_schema.clone())?;
        let explicitly_seeded = program.prepare_resident_executor(
            &provider,
            HashMap::from([("answer".to_string(), explicit_empty)]),
            false,
            plan,
        )?;
        assert_eq!(
            explicitly_seeded
                .store()
                .get("answer")
                .expect("explicit empty input must be retained")
                .schema(),
            &explicit_schema,
        );
        Ok(())
    }

    #[test]
    fn required_resident_query_schema_matches_legacy_for_nonempty_result() -> Result<()> {
        let expected_schema = Schema::new(vec![
            ("computed_0".into(), ScalarType::Symbol),
            ("c0".into(), ScalarType::Symbol),
        ]);
        assert_required_resident_semantics(
            r#"
                pred source(symbol).
                pred answer(symbol, symbol).
                source("claim").
                answer("yes", X) :- source(X).
                ?- answer(Outcome, Claim).
            "#,
            "nonempty synthetic query schema",
            Some(&expected_schema),
            None,
            None,
        )
    }

    #[test]
    fn required_resident_query_schema_matches_legacy_for_empty_result() -> Result<()> {
        let expected_schema = Schema::new(vec![
            ("computed_0".into(), ScalarType::Symbol),
            ("c0".into(), ScalarType::Symbol),
        ]);
        assert_required_resident_semantics(
            r#"
                pred source(symbol).
                pred answer(symbol, symbol).
                answer("yes", X) :- source(X).
                ?- answer(Outcome, Claim).
            "#,
            "empty synthetic query schema",
            Some(&expected_schema),
            None,
            None,
        )
    }

    #[test]
    fn required_resident_recursive_query_schema_matches_legacy() -> Result<()> {
        let expected_schema = Schema::new(vec![("c0".into(), ScalarType::U32)]);
        assert_required_resident_semantics(
            r#"
                pred seed(u32).
                pred edge(u32, u32).
                pred reach(u32).
                seed(1).
                edge(1, 2).
                reach(X) :- seed(X).
                reach(X) :- reach(X), edge(X, Y).
                ?- reach(X).
            "#,
            "recursive synthetic query schema",
            Some(&expected_schema),
            None,
            None,
        )
    }

    #[test]
    fn required_resident_recursive_constant_projection_schema_matches_legacy() -> Result<()> {
        let expected_schema = Schema::new(vec![
            ("item".into(), ScalarType::U32),
            ("computed_1".into(), ScalarType::U32),
        ]);
        assert_required_resident_semantics(
            r#"
                pred seed(item: u32).
                pred path(item: u32, category: u32).
                seed(7).
                path(X, 1) :- seed(X).
                path(X, 2) :- path(X, 1).
                ?- path(Item, Category).
            "#,
            "recursive constant-projection schema",
            Some(&expected_schema),
            Some(&[ScalarType::U32, ScalarType::U32]),
            Some(2),
        )
    }

    #[test]
    #[ignore = "requires a serialized release-mode CUDA acceptance run"]
    fn resident_semantic_acceptance_matrix() -> Result<()> {
        let ordinary_cases = [
            (
                "recursion",
                r#"
                    pred edge(u32, u32).
                    pred reach(u32, u32).
                    edge(1, 2). edge(2, 3).
                    reach(X, Y) :- edge(X, Y).
                    reach(X, Z) :- reach(X, Y), edge(Y, Z).
                    ?- reach(X, Y).
                "#,
            ),
            (
                "negation",
                r#"
                    pred item(u32). pred blocked(u32). pred visible(u32).
                    item(1). item(2). blocked(2).
                    visible(X) :- item(X), not blocked(X).
                    ?- visible(X).
                "#,
            ),
            (
                "constraint",
                r#"
                    pred safe(u32).
                    safe(1).
                    :- safe(2).
                    ?- safe(X).
                "#,
            ),
            (
                "multiple queries",
                r#"
                    pred seed(u32). pred left(u32). pred right(u32).
                    seed(7).
                    left(X) :- seed(X).
                    right(X) :- seed(X).
                    ?- left(X).
                    ?- right(X).
                "#,
            ),
            (
                "nullary set",
                r#"
                    pred ready(). pred answer().
                    ready().
                    answer() :- ready().
                    ?- answer().
                "#,
            ),
            (
                "same name with multiple arities",
                r#"
                    pred item(u32). pred item(u32, u32).
                    pred unary(u32). pred binary(u32, u32).
                    item(1). item(1, 2).
                    unary(X) :- item(X).
                    binary(X, Y) :- item(X, Y).
                    ?- unary(X).
                    ?- binary(X, Y).
                "#,
            ),
        ];
        for (case, source) in ordinary_cases {
            assert_required_resident_semantics(source, case, None, None, None)?;
        }

        let output_cases: [(&str, &str, &[ScalarType], usize); 7] = [
            (
                "zero-row output",
                r#"
                    pred empty(u32).
                    ?- empty(X).
                "#,
                &[ScalarType::U32],
                0,
            ),
            (
                "identity output",
                r#"
                    pred source(u32). pred copied(u32).
                    source(2). source(1).
                    copied(X) :- source(X).
                    ?- copied(X).
                "#,
                &[ScalarType::U32],
                2,
            ),
            (
                "u64 output",
                r#"
                    pred wide(u64).
                    wide(5000000000).
                    ?- wide(X).
                "#,
                &[ScalarType::U64],
                1,
            ),
            (
                "symbol output",
                r#"
                    pred labeled(symbol).
                    labeled("claim").
                    ?- labeled(X).
                "#,
                &[ScalarType::Symbol],
                1,
            ),
            (
                "mixed output",
                r#"
                    pred mixed(u32, u64, symbol).
                    mixed(7, 5000000000, "claim").
                    ?- mixed(Small, Wide, Label).
                "#,
                &[ScalarType::U32, ScalarType::U64, ScalarType::Symbol],
                1,
            ),
            (
                "nullary output",
                r#"
                    pred ready(). pred answer().
                    ready().
                    answer() :- ready().
                    ?- answer().
                "#,
                &[],
                1,
            ),
            (
                "arity-seventeen output",
                r#"
                    pred wide(u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32).
                    wide(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17).
                    ?- wide(A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q).
                "#,
                &[ScalarType::U32; 17],
                1,
            ),
        ];
        for (case, source, expected_types, expected_rows) in output_cases {
            assert_required_resident_semantics(
                source,
                case,
                None,
                Some(expected_types),
                Some(expected_rows),
            )?;
        }

        assert!(
            LogicProgram::compile(
                r#"
                    pred seed(u32). pred invalid(u32).
                    seed(1).
                    invalid(X) :- seed(X), X = "wrong type".
                    ?- seed(X).
                "#,
            )
            .is_err(),
            "invalid unreachable rules must still be validated"
        );

        required_resident_evaluation_canonicalizes_a_caller_input_only_relation()?;
        complete_store_evaluation_declines_resident_partial_execution_and_materializes_all_heads()?;

        {
            let _env_lock = resident_env_lock().lock().expect("resident env lock");
            let Some(provider) = ground_term_encoding_test_provider() else {
                return Ok(());
            };
            let program = LogicProgram::compile(
                r#"
                    pred seed(u32). pred out(u32).
                    seed(1). out(X) :- seed(X). ?- out(X).
                "#,
            )?;
            let store = program.create_relation_store(provider.clone())?;
            let mut session = program.create_session_runtime(provider.clone(), &store, true)?;
            let (result, _) = program.evaluate_with_session_runtime(provider, &mut session)?;
            let graph = result
                .stats
                .as_ref()
                .and_then(|stats| stats.resident_graph.as_ref())
                .expect("session resident decline telemetry");
            assert_eq!(graph.selection, ResidentGraphSelectionKind::ExistingGpu);
            assert_eq!(
                graph.decline,
                Some(ResidentGraphDeclineReason::FullStoreRequested)
            );
            assert_eq!(graph.conditional_graph_launches, 0);
        }

        {
            let _env_lock = resident_env_lock().lock().expect("resident env lock");
            let Some(provider) = ground_term_encoding_test_provider() else {
                return Ok(());
            };
            let program = LogicProgram::compile(
                r#"
                    pred p(u32). pred q(u32).
                    p(1). q(X) :- p(X), know p(X). ?- q(X).
                "#,
            )?;
            let baseline = {
                let _env = ResidentEnvGuard::set(&[("XLOG_DISABLE_RESIDENT_RECURSION", "1")]);
                program.evaluate_with_options(provider.clone(), HashMap::new(), true)?
            };
            let expected = snapshot_query_results(provider.as_ref(), &baseline)?;
            drop(baseline);
            let automatic =
                program.evaluate_with_options(provider.clone(), HashMap::new(), true)?;
            assert_eq!(
                snapshot_query_results(provider.as_ref(), &automatic)?,
                expected
            );
            let graph = automatic
                .stats
                .as_ref()
                .and_then(|stats| stats.resident_graph.as_ref())
                .expect("nonordinary resident decline telemetry");
            assert_eq!(graph.selection, ResidentGraphSelectionKind::ExistingGpu);
            assert_eq!(
                graph.decline,
                Some(ResidentGraphDeclineReason::NonOrdinaryPlan)
            );
            assert_eq!(graph.conditional_graph_launches, 0);
        }
        Ok(())
    }

    #[test]
    fn complete_store_evaluation_declines_resident_partial_execution_and_materializes_all_heads(
    ) -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred base(u32).
                pred edge(u32, u32).
                pred queried(u32).
                pred disconnected(u32).
                base(7).
                edge(7, 8).
                queried(X) :- base(X).
                queried(Y) :- queried(X), edge(X, Y).
                disconnected(X) :- base(X).
                ?- queried(X).
            "#,
        )?;
        let seed = program.create_relation_store(provider.clone())?;
        let (result, store) =
            program.evaluate_with_relation_store_and_cache(provider.clone(), &seed, true)?;

        assert_eq!(
            provider.download_column::<u32>(&result.queries[0].buffer, 0)?,
            vec![7, 8]
        );
        assert_eq!(
            provider.download_column::<u32>(
                store
                    .as_relation_store()
                    .get("disconnected")
                    .expect("complete disconnected head"),
                0,
            )?,
            vec![7]
        );
        let graph = result
            .stats
            .as_ref()
            .and_then(|stats| stats.resident_graph.as_ref())
            .expect("resident decline telemetry");
        assert_eq!(graph.selection, ResidentGraphSelectionKind::ExistingGpu);
        assert_eq!(
            graph.decline,
            Some(ResidentGraphDeclineReason::FullStoreRequested)
        );
        assert_eq!(graph.conditional_graph_launches, 0);
        assert_eq!(graph.staged_store_mutations, 0);
        assert!(result
            .stats
            .as_ref()
            .expect("profile")
            .format_json()
            .contains("resident_graph_declined"));
        Ok(())
    }

    #[test]
    fn no_query_program_bypasses_resident_certification_and_executes_the_full_plan() -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let program = LogicProgram::compile(
            r#"
                pred seed(u32).
                pred disconnected(u32).
                seed(1).
                disconnected(X) :- seed(X).
            "#,
        )?;
        assert_eq!(program.resident_certification_initializations(), 0);
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };

        let baseline = {
            let _env = ResidentEnvGuard::set(&[("XLOG_DISABLE_RESIDENT_RECURSION", "1")]);
            program.evaluate_with_options(provider.clone(), HashMap::new(), true)?
        };
        assert!(baseline.queries.is_empty());
        let baseline_profile =
            strata_op_profile(baseline.stats.as_ref().expect("baseline profile"));
        assert_eq!(op_count(baseline.stats.as_ref().unwrap(), "scan"), 1);
        assert_eq!(program.resident_certification_initializations(), 0);
        drop(baseline);

        let automatic = program.evaluate_with_options(provider.clone(), HashMap::new(), true)?;
        assert!(automatic.queries.is_empty());
        assert_eq!(
            strata_op_profile(automatic.stats.as_ref().expect("automatic profile")),
            baseline_profile
        );
        let graph = automatic
            .stats
            .as_ref()
            .and_then(|stats| stats.resident_graph.as_ref())
            .expect("resident decline telemetry");
        assert_eq!(graph.selection, ResidentGraphSelectionKind::ExistingGpu);
        assert_eq!(
            graph.decline,
            Some(ResidentGraphDeclineReason::FullStoreRequested)
        );
        assert_eq!(graph.conditional_graph_launches, 0);
        assert_eq!(program.resident_certification_initializations(), 0);
        drop(automatic);

        let required_result = {
            let _env = ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")]);
            program.evaluate_with_options(provider, HashMap::new(), true)
        };
        let required = match required_result {
            Ok(_) => panic!("no-query evaluation cannot use the resident partial-result route"),
            Err(error) => error,
        };
        assert!(required
            .to_string()
            .contains("resident conditional-graph execution was required but declined"));
        assert!(required.to_string().contains("FullStoreRequested"));
        assert_eq!(program.resident_certification_initializations(), 0);
        Ok(())
    }

    #[test]
    fn automatic_resident_decline_executes_the_untouched_full_plan() -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred unsupported(f64).
                pred seed(u32).
                pred disconnected(u32).
                unsupported(7.5).
                seed(1).
                disconnected(X) :- seed(X).
                ?- unsupported(X).
            "#,
        )?;
        let baseline = {
            let _env = ResidentEnvGuard::set(&[("XLOG_DISABLE_RESIDENT_RECURSION", "1")]);
            program.evaluate_with_options(provider.clone(), HashMap::new(), true)?
        };
        let baseline_snapshot = snapshot_query_results(provider.as_ref(), &baseline)?;
        let baseline_profile =
            strata_op_profile(baseline.stats.as_ref().expect("baseline profile"));
        assert_eq!(op_count(baseline.stats.as_ref().unwrap(), "scan"), 2);
        drop(baseline);

        let automatic = program.evaluate_with_options(provider.clone(), HashMap::new(), true)?;
        assert_eq!(
            snapshot_query_results(provider.as_ref(), &automatic)?,
            baseline_snapshot
        );
        assert_eq!(
            strata_op_profile(automatic.stats.as_ref().expect("automatic profile")),
            baseline_profile
        );
        let graph = automatic
            .stats
            .as_ref()
            .and_then(|stats| stats.resident_graph.as_ref())
            .expect("resident decline telemetry");
        assert_eq!(graph.selection, ResidentGraphSelectionKind::ExistingGpu);
        assert!(graph.decline.is_some());
        assert_eq!(graph.conditional_graph_launches, 0);
        Ok(())
    }

    #[test]
    fn ordinary_unsupported_scalar_types_decline_before_launch() -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let programs = [
            r#"
                pred unsupported(i64).
                unsupported(7).
                ?- unsupported(X).
            "#,
            r#"
                pred unsupported(f64).
                unsupported(7.5).
                ?- unsupported(X).
            "#,
            r#"
                pred unsupported(u32, f64).
                unsupported(7, 8.5).
                ?- unsupported(X, Y).
            "#,
        ];
        for source in programs {
            let program = LogicProgram::compile(source)?;
            let automatic =
                program.evaluate_with_options(provider.clone(), HashMap::new(), true)?;
            assert_eq!(automatic.queries[0].buffer.cached_row_count(), Some(1));
            let graph = automatic
                .stats
                .as_ref()
                .and_then(|stats| stats.resident_graph.as_ref())
                .expect("resident decline telemetry");
            assert_eq!(graph.selection, ResidentGraphSelectionKind::ExistingGpu);
            assert!(graph.decline.is_some());
            assert_eq!(graph.conditional_graph_launches, 0);
            drop(automatic);

            let error = {
                let _env = ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")]);
                match program.evaluate_with_options(provider.clone(), HashMap::new(), true) {
                    Ok(_) => {
                        panic!("required resident execution must reject a prelaunch decline")
                    }
                    Err(error) => error,
                }
            };
            assert!(error
                .to_string()
                .contains("resident conditional-graph execution was required but declined"));
            assert_eq!(program.resident_certification_initializations(), 1);
        }

        let mut cached_failure = LogicProgram::compile(
            r#"
                pred output(u32).
                output(7).
                ?- output(X).
            "#,
        )?;
        assert_eq!(cached_failure.resident_certification_initializations(), 1);
        cached_failure.reusable_state_identity = Arc::new(LogicProgramIdentity::new());
        cached_failure
            .reusable_state_identity
            .get_or_init_resident_certification(|| -> Result<ResidentGraphCertifiedPlan> {
                Err(XlogError::Execution(
                    "deterministic certification failure".into(),
                ))
            })
            .expect_err("injected certification must fail");
        let automatic =
            cached_failure.evaluate_with_options(provider.clone(), HashMap::new(), true)?;
        assert_eq!(automatic.queries[0].buffer.cached_row_count(), Some(1));
        let decline = automatic
            .stats
            .as_ref()
            .and_then(|stats| stats.resident_graph.as_ref())
            .and_then(|stats| stats.decline.as_ref())
            .expect("automatic certification failure must report its decline");
        assert!(format!("{decline:?}").contains("deterministic certification failure"));
        drop(automatic);

        let required = {
            let _env = ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")]);
            match cached_failure.evaluate_with_options(provider, HashMap::new(), true) {
                Ok(_) => panic!("required resident execution must reject cached certification"),
                Err(error) => error,
            }
        };
        assert!(required
            .to_string()
            .contains("resident conditional-graph execution was required but declined"));
        assert!(required
            .to_string()
            .contains("deterministic certification failure"));
        assert_eq!(cached_failure.resident_certification_initializations(), 1);
        Ok(())
    }

    #[test]
    fn ordinary_evaluation_uses_the_required_resident_graph_on_the_callers_cuda_context(
    ) -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        assert!(provider.memory().runtime().is_some());
        let program = LogicProgram::compile(
            r#"
                pred seed(u32).
                pred edge(u32, u32).
                pred reach(u32).
                seed(1).
                edge(1, 2).
                edge(2, 3).
                reach(X) :- seed(X).
                reach(Y) :- reach(X), edge(X, Y), Y >= 2.
                ?- reach(X).
            "#,
        )?;
        let _env = ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")]);
        let result = program.evaluate_with_options(provider.clone(), HashMap::new(), true)?;
        assert_eq!(
            provider.download_column::<u32>(&result.queries[0].buffer, 0)?,
            vec![1, 2, 3]
        );
        let graph = result
            .stats
            .as_ref()
            .and_then(|stats| stats.resident_graph.as_ref())
            .expect("resident selection telemetry");
        assert_eq!(
            graph.selection,
            ResidentGraphSelectionKind::ResidentConditionalGraph
        );
        assert_eq!(graph.conditional_graph_launches, 1);
        assert!(graph.device_scan_invocations > 0);
        assert!(graph.device_filter_invocations > 0);
        assert_eq!(graph.core_transfers.tracked_htod_calls, 0);
        assert_eq!(graph.core_transfers.tracked_dtoh_calls, 0);
        assert_eq!(graph.core_transfers.provider_dtoh_calls, 0);
        assert_eq!(graph.core_transfers.untracked_metadata_dtoh_calls, 0);
        assert_eq!(graph.final_observation.dtoh_calls, 1);
        assert_eq!(graph.final_observation.pinned_receipts, 1);
        assert!(graph.deferred_profile.device_elapsed_ns > 0);
        Ok(())
    }

    #[test]
    fn required_resident_evaluation_canonicalizes_a_caller_input_only_relation() -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred input(u32).
                pred output(u32).
                output(X) :- input(X).
                ?- output(X).
            "#,
        )?;
        let input = provider.create_buffer_from_slice::<u32>(
            &[2, 1, 2],
            Schema::new(vec![("x".into(), ScalarType::U32)]),
        )?;
        assert!(!input.canonical_full_row_set_certified());
        let _env = ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")]);
        let result = program.evaluate_with_options(
            provider.clone(),
            HashMap::from([("input".to_string(), input)]),
            true,
        )?;
        assert_eq!(
            provider.download_column::<u32>(&result.queries[0].buffer, 0)?,
            vec![1, 2]
        );
        let graph = result
            .stats
            .as_ref()
            .and_then(|stats| stats.resident_graph.as_ref())
            .expect("resident selection telemetry");
        assert_eq!(
            graph.selection,
            ResidentGraphSelectionKind::ResidentConditionalGraph
        );
        assert_eq!(graph.conditional_graph_launches, 1);
        Ok(())
    }

    const DISJOINT_FACT_SOURCE: &str = "
        pred input(u32). pred fixed(u32). pred output(u32).
        fixed(5). output(X) :- input(X). output(X) :- fixed(X). ?- output(X).
    ";
    const OVERLOADED_FACT_SOURCE: &str = "
        pred item(u32). pred item(u32,u32). pred answer(u32).
        item(5). answer(X) :- item(X). answer(X) :- item(X,Y). ?- answer(X).
    ";

    #[test]
    fn resident_source_names_match_fact_loading_for_each_arity() -> Result<()> {
        for (source, fixed, external) in [
            (OVERLOADED_FACT_SOURCE, "item/1", "item/2"),
            (
                "pred item(u32). pred item(u32,u32). item(5,2). ?- item(X).",
                "item/2",
                "item/1",
            ),
            (DISJOINT_FACT_SOURCE, "fixed", "input"),
        ] {
            let program = LogicProgram::compile(source)?;
            let shape = |name: &str| (name.to_owned(), program.schemas()[name].clone(), 2);
            assert!(program.resident_inputs_disjoint_from_facts(&[]));
            assert!(program.resident_inputs_disjoint_from_facts(&[shape(external)]));
            assert!(!program.resident_inputs_disjoint_from_facts(&[shape(fixed)]));
            assert!(!program.resident_inputs_disjoint_from_facts(&[shape(external), shape(fixed)]));
            let names = program
                .fact_relation_names
                .get()
                .expect("cached fact names");
            assert_eq!(names.len(), 1);
            assert!(names.contains(fixed));
            assert_eq!(
                names,
                &program
                    .fact_rows_by_relation()
                    .into_keys()
                    .collect::<HashSet<_>>()
            );
        }
        Ok(())
    }

    fn with_resident_fact_provider(
        check: impl FnOnce(&Arc<CudaKernelProvider>) -> Result<()>,
    ) -> Result<()> {
        let _lock = resident_env_lock().lock().expect("resident env lock");
        let _env = ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")]);
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        check(&provider)
    }

    /// Return the logical rows and number of graph executables created by this call.
    fn resident_fact_query<const N: usize>(
        provider: &Arc<CudaKernelProvider>,
        program: &LogicProgram,
        name: &str,
        rows: &[[u32; N]],
        config: Option<RuntimeConfig>,
    ) -> Result<(Vec<u32>, u64)> {
        let input = upload_u32_rows(provider, program.schemas()[name].clone(), rows)?;
        let inputs = HashMap::from([(name.to_owned(), input)]);
        let runtime = provider.memory().runtime().expect("CUDA runtime");
        let captures = || {
            runtime
                .resident_graph_handle_lifecycle_stats()
                .created_graph_execs
        };
        let before = captures();
        let launches = runtime.conditional_graph_stats().launches;
        let answer = match config {
            Some(config) => program.evaluate_with_config(provider.clone(), inputs, config)?,
            None => program.evaluate_with_options(provider.clone(), inputs, true)?,
        };
        assert_eq!(runtime.conditional_graph_stats().launches, launches + 1);
        assert_eq!(answer.queries.len(), 1);
        let mut result = provider.download_column::<u32>(&answer.queries[0].buffer, 0)?;
        result.sort_unstable();
        Ok((result, captures() - before))
    }

    #[test]
    fn resident_replay_reuses_graph_for_disjoint_fact_sources() -> Result<()> {
        with_resident_fact_provider(|provider| {
            let program = LogicProgram::compile(DISJOINT_FACT_SOURCE)?;
            let run =
                |rows: &[[u32; 1]]| resident_fact_query(provider, &program, "input", rows, None);
            assert_eq!(run(&[[2], [1]])?, (vec![1, 2, 5], 1));
            assert_eq!(run(&[[3], [4]])?, (vec![3, 4, 5], 0));
            assert_eq!(run(&[[4], [5]])?, (vec![4, 5], 0));
            Ok(())
        })
    }

    #[test]
    fn resident_replay_rebuilds_only_for_overlapping_fact_arities() -> Result<()> {
        with_resident_fact_provider(|provider| {
            let program = LogicProgram::compile(OVERLOADED_FACT_SOURCE)?;
            let binary =
                |rows: &[[u32; 2]]| resident_fact_query(provider, &program, "item/2", rows, None);
            let unary =
                |rows: &[[u32; 1]]| resident_fact_query(provider, &program, "item/1", rows, None);
            assert_eq!(binary(&[[1, 2], [3, 4]])?, (vec![1, 3, 5], 1));
            assert_eq!(binary(&[[4, 2], [7, 4]])?, (vec![4, 5, 7], 0));
            // Same input size, but the union with item(5) changes from two rows to three.
            assert_eq!(unary(&[[5], [8]])?, (vec![5, 8], 1));
            assert_eq!(unary(&[[7], [9]])?, (vec![5, 7, 9], 1));
            assert_eq!(binary(&[[1, 2], [3, 4]])?, (vec![1, 3, 5], 0));
            Ok(())
        })
    }

    #[test]
    fn resident_replay_restores_authored_rows_of_a_derived_head() -> Result<()> {
        with_resident_fact_provider(|provider| {
            let program = LogicProgram::compile(
                "pred input(u32). pred output(u32). output(5). output(X) :- input(X). ?- output(X).",
            )?;
            for (value, created) in [(1, 1), (2, 0), (3, 0)] {
                let step = resident_fact_query(provider, &program, "input", &[[value]], None)?;
                assert_eq!(step, (vec![value, 5], created));
                let cache = program
                    .reusable_state_identity
                    .resident_evaluation_owner
                    .lock()
                    .expect("resident cache lock");
                let owner = cache.as_ref().expect("cached resident graph");
                let seed = owner
                    .executor
                    .store()
                    .get("output")
                    .expect("restored facts");
                assert_eq!(provider.download_column::<u32>(seed, 0)?, [5]);
            }
            Ok(())
        })
    }

    #[test]
    fn resident_fact_replay_respects_shape_profile_and_iteration_limit() -> Result<()> {
        with_resident_fact_provider(|provider| {
            let program = LogicProgram::compile(DISJOINT_FACT_SOURCE)?;
            let run = |rows: &[[u32; 1]], profile, limit| {
                let mut config = RuntimeConfig::default();
                config.profile = profile;
                if let Some(limit) = limit {
                    config = config.with_max_iterations(limit);
                }
                resident_fact_query(provider, &program, "input", rows, Some(config))
            };
            assert_eq!(run(&[[1]], false, None)?, (vec![1, 5], 1));
            assert_eq!(run(&[[2]], false, None)?, (vec![2, 5], 0));
            assert_eq!(run(&[[1], [2]], false, None)?, (vec![1, 2, 5], 1));
            assert_eq!(run(&[[1], [2]], true, None)?, (vec![1, 2, 5], 1));
            assert_eq!(run(&[[1], [2]], true, Some(9))?, (vec![1, 2, 5], 1));
            assert_eq!(run(&[[3], [4]], true, Some(9))?, (vec![3, 4, 5], 1));
            assert_eq!(run(&[[3], [4]], true, None)?, (vec![3, 4, 5], 0));
            Ok(())
        })
    }

    #[test]
    fn resident_replay_keeps_shared_inputs_separate_from_captured_storage() -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let _env = ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")]);
        // Sorting a unique input can retain its count. A certified input
        // can retain every allocation. Keep the caller alive across replay.
        for certified in [false, true] {
            let program = LogicProgram::compile(
                "pred input(u32). pred output(u32). output(X) :- input(X). ?- output(X).",
            )?;
            let schema = program.schemas()["input"].clone();
            let caller = provider.create_buffer_from_slice(&[2_u32, 1], schema.clone())?;
            let caller = if certified {
                provider.dedup_full_row(&caller)?
            } else {
                caller
            };
            assert_eq!(caller.canonical_full_row_set_certified(), certified);
            let captured_addresses = || {
                let cache = program
                    .reusable_state_identity
                    .resident_evaluation_owner
                    .lock()
                    .expect("resident cache lock");
                let owner = cache.as_ref().expect("cached resident graph");
                let source = owner.executor.store().get("input").expect("captured input");
                assert!(source.canonical_full_row_set_certified());
                assert_ne!(
                    *source.columns()[0].device_ptr(),
                    *caller.columns()[0].device_ptr()
                );
                assert_ne!(
                    source.num_rows_device().device_ptr_value(),
                    caller.num_rows_device().device_ptr_value()
                );
                (
                    *source.columns()[0].device_ptr(),
                    source.num_rows_device().device_ptr_value(),
                )
            };
            let evaluate = |input| {
                program.evaluate_with_options(
                    provider.clone(),
                    HashMap::from([("input".to_owned(), input)]),
                    true,
                )
            };
            let first = evaluate(provider.retain_buffer_shallow(&caller)?)?;
            let addresses = captured_addresses();
            let next = provider.create_buffer_from_slice(&[4_u32, 3], schema)?;
            let second = evaluate(next)?;
            assert_eq!(addresses, captured_addresses());
            let again = evaluate(provider.retain_buffer_shallow(&caller)?)?;
            assert_eq!(addresses, captured_addresses());
            assert_eq!(
                provider.download_column::<u32>(&again.queries[0].buffer, 0)?,
                [1, 2]
            );
            assert_eq!(
                provider.download_column::<u32>(&first.queries[0].buffer, 0)?,
                [1, 2]
            );
            assert_eq!(
                provider.download_column::<u32>(&second.queries[0].buffer, 0)?,
                [3, 4]
            );
            assert_eq!(
                provider.download_column::<u32>(&caller, 0)?,
                if certified { [1, 2] } else { [2, 1] }
            );
        }
        Ok(())
    }

    #[test]
    fn incompatible_caller_input_type_fails_before_resident_allocation_or_launch() -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred input(u32).
                pred output(u32).
                output(X) :- input(X).
                ?- output(X).
            "#,
        )?;
        let input = provider.create_buffer_from_slice::<u64>(
            &[1],
            Schema::new(vec![("x".into(), ScalarType::U64)]),
        )?;
        provider.memory().reset_alloc_count();
        let allocated_before = provider.memory().allocated_bytes();
        let _env = ResidentEnvGuard::set(&[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")]);
        let error = match program.evaluate_with_options(
            provider.clone(),
            HashMap::from([("input".to_string(), input)]),
            false,
        ) {
            Err(error) => error,
            Ok(_) => panic!("incompatible input type unexpectedly reached resident setup"),
        };
        assert!(error.to_string().contains("schema mismatch"));
        assert!(provider.memory().allocated_bytes() <= allocated_before);
        assert_eq!(provider.memory().alloc_count(), 0);
        assert!(provider.memory().runtime().is_some());
        Ok(())
    }

    #[test]
    fn malformed_caller_device_count_fails_before_resident_allocation_or_launch() -> Result<()> {
        let _env_lock = resident_env_lock().lock().expect("resident env lock");
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred input(u32).
                pred output(u32).
                output(X) :- input(X).
                ?- output(X).
            "#,
        )?;
        for (selection, policy) in [
            ("automatic", &[][..]),
            ("required", &[("XLOG_REQUIRE_RESIDENT_RECURSION", "1")][..]),
        ] {
            let mut column = provider.memory().alloc::<u8>(4)?;
            provider
                .device()
                .inner()
                .htod_sync_copy_into(&7u32.to_ne_bytes(), &mut column)
                .map_err(|error| XlogError::Kernel(error.to_string()))?;
            let mut device_count = provider.memory().alloc::<u32>(1)?;
            provider
                .device()
                .inner()
                .htod_sync_copy_into(&[2], &mut device_count)
                .map_err(|error| XlogError::Kernel(error.to_string()))?;
            let input = CudaBuffer::from_columns(
                vec![column.into()],
                1,
                device_count,
                Schema::new(vec![("x".into(), ScalarType::U32)]),
            );
            provider.memory().reset_alloc_count();
            let allocated_before = provider.memory().allocated_bytes();
            let _env = ResidentEnvGuard::set(policy);
            let error = match program.evaluate_with_options(
                provider.clone(),
                HashMap::from([("input".to_string(), input)]),
                false,
            ) {
                Err(error) => error,
                Ok(_) => panic!("malformed input count unexpectedly reached resident setup"),
            };
            assert!(
                error
                    .to_string()
                    .contains("Logical row count 2 exceeds row capacity 1"),
                "unexpected error for {selection}: {error}"
            );
            assert!(provider.memory().allocated_bytes() <= allocated_before);
            assert_eq!(provider.memory().alloc_count(), 0);
            assert!(provider.memory().runtime().is_some());
        }
        Ok(())
    }

    #[test]
    fn program_fact_loader_uses_shared_ground_term_encoding() -> Result<()> {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred encoded(u32, u64, i32, i64, f32, f64, bool, bool, symbol, symbol).
                encoded(42, 43, -44, -45, 1.5, 2.25, true, 0, "hello", world).
            "#,
        )?;
        let store = program.create_relation_store(provider.clone())?;
        let encoded = store
            .get("encoded")
            .ok_or_else(|| XlogError::Execution("missing encoded fact buffer".to_string()))?;

        assert_eq!(provider.download_column::<u32>(encoded, 0)?, vec![42]);
        assert_eq!(provider.download_column::<u64>(encoded, 1)?, vec![43]);
        assert_eq!(provider.download_column::<i32>(encoded, 2)?, vec![-44]);
        assert_eq!(provider.download_column::<i64>(encoded, 3)?, vec![-45]);
        assert_eq!(provider.download_column::<f32>(encoded, 4)?, vec![1.5]);
        assert_eq!(provider.download_column::<f64>(encoded, 5)?, vec![2.25]);
        assert_eq!(provider.download_column::<bool>(encoded, 6)?, vec![true]);
        assert_eq!(provider.download_column::<bool>(encoded, 7)?, vec![false]);
        assert_eq!(
            provider.download_column::<u32>(encoded, 8)?,
            vec![symbol::intern("hello")]
        );
        assert_eq!(
            provider.download_column::<u32>(encoded, 9)?,
            vec![symbol::intern("world")]
        );

        let invalid = LogicProgram::compile(
            r#"
                pred invalid(u32).
                invalid(X).
            "#,
        )?;
        let error = match invalid.create_relation_store(provider) {
            Ok(_) => panic!("a variable in a fact must be rejected"),
            Err(error) => error,
        };
        let XlogError::Execution(message) = error else {
            panic!("fact encoding must remain an Execution error, got {error:?}");
        };
        assert_eq!(
            message,
            "Failed to encode fact for predicate invalid at column 0: Fact cannot contain variable X"
        );
        Ok(())
    }

    #[test]
    fn grouped_facts_preserve_fact_and_rule_results_without_seed_operations() -> Result<()> {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred base(u32).
                pred derived(u32).
                base(1).
                base(1).
                base(2).
                derived(X) :- base(X).
                ?- base(X).
                ?- derived(X).
            "#,
        )?;
        let LogicExecutionPlan::Ordinary(plan) = &program.plan else {
            panic!("ordinary source must compile to an ordinary plan");
        };
        let executable_rule_count = plan.rules_by_scc.iter().map(Vec::len).sum::<usize>();
        assert_eq!(program.program.facts().count(), 3);
        let expected_executable_rules =
            program.program.proper_rules().count() + program.program.queries.len();
        assert_eq!(
            executable_rule_count, expected_executable_rules,
            "compiled rules must correspond only to executable source and query rules"
        );

        provider.reset_host_transfer_stats();
        let mut executor = program.prepare_executor(&provider, HashMap::new(), true)?;
        let fact_load_transfers = provider.host_transfer_stats();
        assert_eq!(fact_load_transfers.htod_calls, 1);
        assert_eq!(
            fact_load_transfers.htod_bytes,
            2 * std::mem::size_of::<u32>() as u64
        );
        assert_eq!(fact_load_transfers.dtoh_calls, 0);
        assert_eq!(fact_load_transfers.dtoh_bytes, 0);
        let base = executor
            .store()
            .get("base")
            .ok_or_else(|| XlogError::Execution("missing grouped base facts".to_string()))?;
        assert_eq!(base.cached_row_count(), Some(2));
        let mut materialized_base = provider.download_column::<u32>(base, 0)?;
        materialized_base.sort_unstable();
        assert_eq!(materialized_base, vec![1, 2]);

        executor.execute_plan(plan)?;
        for query_index in 0..2 {
            let relation_name = format!("__xlog_query_{query_index}");
            let query = executor.store().get(&relation_name).ok_or_else(|| {
                XlogError::Execution(format!("missing query relation {relation_name}"))
            })?;
            let mut rows = provider.download_column::<u32>(query, 0)?;
            rows.sort_unstable();
            assert_eq!(rows, vec![1, 2]);
        }

        let stats = executor.execution_stats(4);
        let scan_count = stats
            .strata
            .iter()
            .flat_map(|stratum| &stratum.ops)
            .filter(|op| op.op_name == "scan")
            .count();
        let union_count = stats
            .strata
            .iter()
            .flat_map(|stratum| &stratum.ops)
            .filter(|op| op.op_name == "union")
            .count();
        assert_eq!(scan_count, executable_rule_count);
        assert_eq!(union_count, executable_rule_count);
        Ok(())
    }

    #[test]
    fn ordinary_execution_after_fact_setup_has_no_host_transfers() -> Result<()> {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred base(u32).
                pred derived(u32).
                base(7).
                derived(X) :- base(X).
                ?- derived(X).
            "#,
        )?;
        let LogicExecutionPlan::Ordinary(plan) = &program.plan else {
            panic!("ordinary source must compile to an ordinary plan");
        };

        let mut executor = program.prepare_executor(&provider, HashMap::new(), false)?;
        provider.reset_host_transfer_stats();
        provider.reset_d2h_transfer_count();
        provider.reset_untracked_metadata_dtoh_count();
        provider.reset_deterministic_d2h_violations();
        executor.execute_plan(plan)?;

        let transfers = provider.host_transfer_stats();
        assert_eq!(
            transfers.htod_calls, 0,
            "execution must not upload host data"
        );
        assert_eq!(
            transfers.htod_bytes, 0,
            "execution must not upload host bytes"
        );
        assert_eq!(
            transfers.dtoh_calls, 0,
            "execution must not download device data"
        );
        assert_eq!(
            transfers.dtoh_bytes, 0,
            "execution must not download device bytes"
        );
        assert_eq!(provider.d2h_transfer_count(), 0);
        assert_eq!(provider.untracked_metadata_dtoh_count(), 0);
        assert_eq!(provider.deterministic_d2h_violation_count(), 0);

        let query = executor
            .store()
            .get("__xlog_query_0")
            .ok_or_else(|| XlogError::Execution("missing query result".to_string()))?;
        assert_eq!(provider.download_column::<u32>(query, 0)?, vec![7]);
        Ok(())
    }

    #[test]
    fn ordinary_constraints_use_validated_counts_without_payload_downloads() -> Result<()> {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            "pred forbidden(u32). forbidden(9). :- forbidden(8). :- forbidden(X). ?- forbidden(X).",
        )?;
        let mut executor = program.prepare_executor(&provider, HashMap::new(), false)?;
        executor.execute_plan(program.ordinary_plan("constraint count test")?)?;

        provider.enable_strict_deterministic_d2h();
        let violation = program.enforce_constraints(&provider, &executor);
        provider.disable_strict_deterministic_d2h();
        assert!(matches!(
            violation,
            Err(XlogError::ConstraintViolation {
                constraint_index: 1,
                witness_rows: 1,
                ..
            })
        ));
        let strict_details = violation
            .as_ref()
            .expect_err("expected constraint violation")
            .constraint_violation_details()
            .expect("constraint violation details");
        assert_eq!(strict_details.witness_columns, vec!["X"]);
        assert!(strict_details.sample_rows.is_empty());
        assert!(strict_details.truncated);
        assert_eq!(provider.deterministic_d2h_violation_count(), 0);

        // Without strict D2H guard, bounded witness tuples are captured directly.
        let captured = program
            .enforce_constraints(&provider, &executor)
            .expect_err("expected constraint violation with witness sample");
        let captured_details = captured
            .constraint_violation_details()
            .expect("captured details");
        assert_eq!(captured_details.witness_columns, vec!["X"]);
        assert_eq!(
            captured_details.sample_rows,
            vec![vec![ConstraintWitnessValue::U32(9)]]
        );
        assert!(!captured_details.truncated);

        // Keep the device count intact but make the reported capacity inconsistent.
        executor
            .store_mut()
            .get_mut("__xlog_constraint_1")
            .expect("second constraint result")
            .set_row_capacity(0);
        assert!(matches!(
            program.enforce_constraints(&provider, &executor),
            Err(XlogError::Kernel(message)) if message.contains("exceeds row capacity")
        ));
        Ok(())
    }

    #[test]
    fn recursive_query_with_satisfied_constraint_returns_exact_logical_rows() -> Result<()> {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            "edge(1,2). edge(2,3). reach(X,Y) :- edge(X,Y). \
             reach(X,Z) :- reach(X,Y), edge(Y,Z). :- reach(1,99). ?- reach(1,Z).",
        )?;
        let result = program.evaluate(provider.clone(), HashMap::new())?;
        let query = &result.queries[0].buffer;
        assert_eq!(provider.validated_logical_row_count(query)?, 2);
        assert_eq!(
            download_logic_rows(&provider, query)?,
            vec![
                vec![LogicScalarValue::U32(2)],
                vec![LogicScalarValue::U32(3)]
            ]
        );
        Ok(())
    }

    #[test]
    fn crisp_shared_var_epistemic_constraint_compiles_and_prunes_logical_rows() -> Result<()> {
        let constrained = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred node(u32).
                pred active(u32).
                pred crisp(u32).
                pred known_node(u32).
                node(1).
                active(1).
                crisp(X) :- node(X).
                known_node(X) :- know node(X).
                :- possible crisp(X), active(X).
                ?- known_node(X).
            "#,
        )?;
        assert_eq!(constrained.plan_kind_label(), "epistemic_single");
        let plan_json = constrained
            .epistemic_plan_json()
            .expect("epistemic plan summary");
        assert!(plan_json.contains("__epi_join_0"), "{plan_json}");

        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let result = constrained.evaluate(provider.clone(), HashMap::new())?;
        let query = &result.queries[0].buffer;
        assert_eq!(provider.validated_logical_row_count(query)?, 0);
        assert!(download_logic_rows(&provider, query)?.is_empty());
        Ok(())
    }

    #[test]
    fn wfs_materialized_store_exports_upper_undefined_and_demand_provenance() -> Result<()> {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred edge(u32, u32).
                pred base(u32).
                pred unused_heavy(u32, u32).
                pred cyc(u32).
                pred ok_node(u32).
                edge(1, 2).
                edge(2, 1).
                base(10).
                unused_heavy(99, 100).
                cyc(X) :- edge(X, Y), not know cyc(Y).
                ok_node(X) :- base(X), not edge(X, _).
                ?- cyc(X).
            "#,
        )?;
        assert!(program.is_wfs_plan());
        let edb_store = program.create_relation_store(provider.clone())?;
        let (eval_result, materialized) =
            program.evaluate_with_relation_store_and_cache(provider.clone(), &edb_store, false)?;
        assert!(materialized.is_three_valued());
        assert_eq!(
            provider.validated_logical_row_count(&eval_result.queries[0].buffer)?,
            0
        );
        let lower_cyc = download_logic_rows(
            &provider,
            materialized
                .as_relation_store()
                .get("cyc")
                .expect("lower cyc"),
        )?;
        let upper_cyc = download_logic_rows(
            &provider,
            materialized
                .upper_relation_store()
                .get("cyc")
                .expect("upper cyc"),
        )?;
        let undefined_cyc = materialized.undefined_tuples(&provider, "cyc")?;
        assert!(lower_cyc.is_empty());
        assert_eq!(
            upper_cyc,
            vec![
                vec![LogicScalarValue::U32(1)],
                vec![LogicScalarValue::U32(2)]
            ]
        );
        assert_eq!(undefined_cyc, upper_cyc);

        let prov_program = program.provenance_program();
        let mut source =
            crate::provenance::GpuProvenanceSource::new(&provider, &edb_store, &materialized);
        let dag = xlog_provenance::explain_with_source(
            &prov_program,
            &mut source,
            "ok_node",
            &[xlog_provenance::ScalarValue::U32(10)],
            4,
        )?;
        assert!(dag.is_explained());
        assert!(!source.downloaded_predicates().contains("unused_heavy"));
        assert!(dag.root().derivations[0].premises.iter().any(|p| {
            p.kind == xlog_provenance::PremiseKind::Negated
                && p.text == "not edge(10, _)"
                && p.atom.is_none()
        }));
        Ok(())
    }

    #[test]
    fn wfs_and_slot_batched_dag_programs_compile_for_persistent_batching() -> Result<()> {
        let wfs_program = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred edge(u32, u32).
                pred forbidden(u32).
                pred cyc(u32).
                edge(1, 2).
                edge(2, 1).
                cyc(X) :- edge(X, Y), not know cyc(Y).
                :- forbidden(X).
                ?- cyc(X).
            "#,
        )?;
        assert!(wfs_program.is_wfs_plan());

        let slot_dag_program = LogicProgram::compile(
            r#"
                pred dag_node(u32).
                pred dag_inherits(u32, u32).
                pred prop_a(u32, u32, u32).
                pred override_mod(u32, u32, u32).
                pred blocked(u32, u32, u32).
                pred direct_verdict(u32, u32, u32, u32).
                pred eff_verdict(u32, u32, u32, u32).

                dag_node(1). dag_node(2). dag_node(3).
                dag_inherits(2, 1).
                dag_inherits(3, 2).

                :- prop_a(S, X, 1), prop_a(S, X, 2).

                blocked(S, N, R) :- override_mod(S, N, R).
                blocked(S, Child, R) :- dag_inherits(Child, Parent), blocked(S, Parent, R).
                direct_verdict(S, 1, 10, X) :- prop_a(S, X, 1).
                eff_verdict(S, N, R, X) :- dag_node(N), direct_verdict(S, N, R, X), not blocked(S, N, R).
                eff_verdict(S, Child, R, X) :- dag_inherits(Child, Parent), eff_verdict(S, Parent, R, X), not blocked(S, Child, R).

                ?- eff_verdict(S, N, R, X).
            "#,
        )?;
        assert_eq!(slot_dag_program.plan_kind_label(), "ordinary");
        assert_eq!(
            slot_dag_program.constraint_witness_columns(0),
            Some(vec!["S".to_string(), "X".to_string()])
        );
        let witness_schema = slot_dag_program
            .schema("__xlog_constraint_0")
            .expect("projected constraint schema");
        assert_eq!(witness_schema.arity(), 2);
        assert_eq!(witness_schema.column_type(0), Some(ScalarType::U32));
        assert_eq!(witness_schema.column_type(1), Some(ScalarType::U32));

        // Ground / anonymous-wildcard constraints retain empty witness_columns and 1-col marker.
        let ground_and_wildcard = LogicProgram::compile(
            r#"
                pred p(u32, u32).
                pred q(u32, u32).
                p(1, 2).
                :- p(1, 2).
                :- p(X, _), not q(X, _).
                ?- p(X, Y).
            "#,
        )?;
        assert_eq!(
            ground_and_wildcard.constraint_witness_columns(0),
            Some(vec![])
        );
        assert_eq!(
            ground_and_wildcard
                .schema("__xlog_constraint_0")
                .unwrap()
                .arity(),
            1
        );
        assert_eq!(
            ground_and_wildcard.constraint_witness_columns(1),
            Some(vec!["X".to_string()])
        );
        assert_eq!(
            ground_and_wildcard
                .schema("__xlog_constraint_1")
                .unwrap()
                .arity(),
            1
        );
        assert_eq!(
            ground_and_wildcard
                .schema("__xlog_constraint_1")
                .unwrap()
                .column_type(0),
            Some(ScalarType::U32)
        );
        Ok(())
    }

    #[test]
    fn wfs_relation_delta_batch_updates_bounds_and_rolls_back_on_constraint_violation() -> Result<()>
    {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred edge(u32, u32).
                pred forbidden(u32).
                pred cyc(u32).
                edge(1, 2).
                edge(2, 1).
                cyc(X) :- edge(X, Y), not know cyc(Y).
                :- forbidden(X).
                ?- cyc(X).
            "#,
        )?;
        assert!(program.is_wfs_plan());

        let mut base_store = program.create_relation_store(provider.clone())?;
        let mut cached_store = None;
        let mut session_runtime = None;

        // Break the 2-cycle by deleting edge(2, 1): cyc(2) becomes False, cyc(1) becomes True.
        let edge_schema = program.schema("edge").expect("edge schema").clone();
        let delete_edge = upload_u32_rows(&provider, edge_schema, &[[2, 1]])?;
        let report = program.apply_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut base_store,
            &mut cached_store,
            &mut session_runtime,
            vec![(
                "edge".to_string(),
                RelationDelta {
                    insert: None,
                    delete: Some(delete_edge),
                },
            )],
        )?;
        assert_eq!(report.changed_relations, 1);
        assert!(!report.planner_telemetry.cache_reused);
        assert!(session_runtime.is_none());
        let materialized = cached_store.as_ref().expect("WFS materialized store");
        assert!(materialized.is_three_valued());
        assert_eq!(
            download_logic_rows(
                &provider,
                materialized.as_relation_store().get("cyc").expect("cyc L"),
            )?,
            vec![vec![LogicScalarValue::U32(1)]]
        );
        assert!(materialized.undefined_tuples(&provider, "cyc")?.is_empty());

        // Inject a constraint violation: must fail and leave authoritative base_store untouched.
        let forbidden_schema = program
            .schema("forbidden")
            .expect("forbidden schema")
            .clone();
        let bad_insert = upload_u32_rows(&provider, forbidden_schema, &[[99]])?;
        let Err(err) = program.apply_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut base_store,
            &mut cached_store,
            &mut session_runtime,
            vec![(
                "forbidden".to_string(),
                RelationDelta {
                    insert: Some(bad_insert),
                    delete: None,
                },
            )],
        ) else {
            panic!("constraint violation must reject WFS delta batch");
        };
        assert!(err.to_string().contains("Constraint 0 violated"), "{err}");
        let wfs_details = err
            .constraint_violation_details()
            .expect("WFS constraint violation details captured before rollback");
        assert_eq!(wfs_details.witness_columns, vec!["X"]);
        assert_eq!(
            wfs_details.sample_rows,
            vec![vec![ConstraintWitnessValue::U32(99)]]
        );
        assert!(!wfs_details.truncated);
        assert_eq!(
            provider.validated_logical_row_count(
                base_store.get("forbidden").expect("base forbidden"),
            )?,
            0
        );
        assert_eq!(
            download_logic_rows(&provider, base_store.get("edge").expect("base edge"))?,
            vec![vec![LogicScalarValue::U32(1), LogicScalarValue::U32(2)]]
        );
        // The prior materialized (L, U) snapshot must also remain intact on rollback.
        let preserved = cached_store
            .as_ref()
            .expect("prior WFS materialized store preserved on rollback");
        assert!(preserved.is_three_valued());
        assert_eq!(
            download_logic_rows(
                &provider,
                preserved.as_relation_store().get("cyc").expect("cyc L"),
            )?,
            vec![vec![LogicScalarValue::U32(1)]]
        );
        assert!(preserved.undefined_tuples(&provider, "cyc")?.is_empty());
        Ok(())
    }

    #[test]
    fn slot_keyed_relation_delta_batch_isolates_scenarios_and_rolls_back_conflict() -> Result<()> {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred dag_node(u32).
                pred dag_inherits(u32, u32).
                pred prop_a(u32, u32, u32).
                pred override_mod(u32, u32, u32).
                pred blocked(u32, u32, u32).
                pred direct_verdict(u32, u32, u32, u32).
                pred eff_verdict(u32, u32, u32, u32).

                dag_node(1). dag_node(2). dag_node(3).
                dag_inherits(2, 1).
                dag_inherits(3, 2).

                :- prop_a(S, X, 1), prop_a(S, X, 2).

                blocked(S, N, R) :- override_mod(S, N, R).
                blocked(S, Child, R) :- dag_inherits(Child, Parent), blocked(S, Parent, R).
                direct_verdict(S, 1, 10, X) :- prop_a(S, X, 1).
                eff_verdict(S, N, R, X) :- dag_node(N), direct_verdict(S, N, R, X), not blocked(S, N, R).
                eff_verdict(S, Child, R, X) :- dag_inherits(Child, Parent), eff_verdict(S, Parent, R, X), not blocked(S, Child, R).

                ?- eff_verdict(S, N, R, X).
            "#,
        )?;
        let prop_schema = program.schema("prop_a").expect("prop_a schema").clone();

        for batch_size in [1_u32, 16, 64] {
            let mut base_store = program.create_relation_store(provider.clone())?;
            let mut cached_store = None;
            let mut session_runtime = None;

            let rows: Vec<[u32; 3]> = (0..batch_size).map(|slot| [slot, 42, 1]).collect();
            let insert_buf = upload_u32_rows(&provider, prop_schema.clone(), &rows)?;
            program.apply_relation_delta_batch_with_session_runtime(
                provider.clone(),
                &mut base_store,
                &mut cached_store,
                &mut session_runtime,
                vec![(
                    "prop_a".to_string(),
                    RelationDelta {
                        insert: Some(insert_buf),
                        delete: None,
                    },
                )],
            )?;
            let mat = cached_store.as_ref().expect("materialized store");
            let verdict_buf = mat.as_relation_store().get("eff_verdict").expect("verdict");
            assert_eq!(
                provider.validated_logical_row_count(verdict_buf)?,
                (batch_size as usize) * 3
            );

            // Inject a conflict in one slot: entire batch rolls back atomically.
            let mut bad_rows = rows.clone();
            bad_rows.push([batch_size / 2, 42, 2]);
            let bad_buf = upload_u32_rows(&provider, prop_schema.clone(), &bad_rows)?;
            let Err(err) = program.apply_relation_delta_batch_with_session_runtime(
                provider.clone(),
                &mut base_store,
                &mut cached_store,
                &mut session_runtime,
                vec![(
                    "prop_a".to_string(),
                    RelationDelta {
                        insert: Some(bad_buf),
                        delete: None,
                    },
                )],
            ) else {
                panic!("single conflicting slot must reject batch");
            };
            assert!(err.to_string().contains("Constraint 0 violated"), "{err}");
            let slot_details = err
                .constraint_violation_details()
                .expect("slot conflict witness captured before rollback");
            assert_eq!(slot_details.witness_columns, vec!["S", "X"]);
            assert_eq!(
                slot_details.sample_rows,
                vec![vec![
                    ConstraintWitnessValue::U32(batch_size / 2),
                    ConstraintWitnessValue::U32(42),
                ]]
            );
            assert!(!slot_details.truncated);
            assert_eq!(
                provider
                    .validated_logical_row_count(base_store.get("prop_a").expect("base prop_a"),)?,
                batch_size as usize
            );
        }
        Ok(())
    }

    #[test]
    fn staged_delta_violation_collects_all_constraints_and_distinct_keys_beyond_sample_limit(
    ) -> Result<()> {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred c0_bad(u32, u32).
                pred c1_bad(u32, u32).
                pred global_bad(u32).
                pred ok_fact(u32).

                :- c0_bad(S, X).
                :- c1_bad(X, S).
                :- global_bad(1).

                ?- ok_fact(X).
            "#,
        )?;
        let c0_schema = program.schema("c0_bad").expect("c0_bad schema").clone();
        let c1_schema = program.schema("c1_bad").expect("c1_bad schema").clone();
        let global_schema = program
            .schema("global_bad")
            .expect("global_bad schema")
            .clone();
        let ok_schema = program.schema("ok_fact").expect("ok_fact schema").clone();

        let mut base_store = program.create_relation_store(provider.clone())?;
        let mut cached_store = None;
        let mut session_runtime = None;

        // Seed one clean committed row first.
        let initial_ok = upload_u32_rows(&provider, ok_schema.clone(), &[[7]])?;
        match program.stage_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut base_store,
            &mut cached_store,
            &mut session_runtime,
            vec![(
                "ok_fact".to_string(),
                RelationDelta {
                    insert: Some(initial_ok),
                    delete: None,
                },
            )],
        )? {
            StagedRelationDeltaOutcome::Ready(commit) => {
                let _ = commit.commit();
            }
            StagedRelationDeltaOutcome::Violated(violated) => {
                panic!(
                    "clean batch must not violate constraints: {:?}",
                    violated.violations()
                );
            }
        }

        // Build a batch that violates all three constraints at once:
        // - Constraint 0: 300 rows across 30 distinct S keys (0..30), exceeding the 256-row sample limit.
        // - Constraint 1: 10 rows where S is in column 1 (25..35: 5 overlapping, 5 new).
        // - Constraint 2: 0-variable ground constraint (must report as unmatched for column S and col 0).
        let mut c0_rows = Vec::with_capacity(300);
        for s in 0..30_u32 {
            for x in 0..10_u32 {
                c0_rows.push([s, x]);
            }
        }
        let c1_rows: Vec<[u32; 2]> = (25..35_u32).map(|s| [500 + s, s]).collect();
        let bad_ok = upload_u32_rows(&provider, ok_schema, &[[8]])?;
        let c0_buf = upload_u32_rows(&provider, c0_schema, &c0_rows)?;
        let c1_buf = upload_u32_rows(&provider, c1_schema, &c1_rows)?;
        let global_buf = upload_u32_rows(&provider, global_schema, &[[1]])?;

        let violated = match program.stage_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut base_store,
            &mut cached_store,
            &mut session_runtime,
            vec![
                (
                    "ok_fact".to_string(),
                    RelationDelta {
                        insert: Some(bad_ok),
                        delete: None,
                    },
                ),
                (
                    "c0_bad".to_string(),
                    RelationDelta {
                        insert: Some(c0_buf),
                        delete: None,
                    },
                ),
                (
                    "c1_bad".to_string(),
                    RelationDelta {
                        insert: Some(c1_buf),
                        delete: None,
                    },
                ),
                (
                    "global_bad".to_string(),
                    RelationDelta {
                        insert: Some(global_buf),
                        delete: None,
                    },
                ),
            ],
        )? {
            StagedRelationDeltaOutcome::Ready(_) => {
                panic!("multi-constraint conflict batch must not be committable")
            }
            StagedRelationDeltaOutcome::Violated(violated) => violated,
        };

        assert_eq!(violated.violations().len(), 3);
        assert_eq!(violated.violations()[0].constraint_index, 0);
        assert_eq!(violated.violations()[0].witness_columns, vec!["S", "X"]);
        assert_eq!(violated.violations()[0].witness_rows, 300);
        assert_eq!(violated.violations()[1].constraint_index, 1);
        assert_eq!(violated.violations()[1].witness_columns, vec!["X", "S"]);
        assert_eq!(violated.violations()[1].witness_rows, 10);
        assert_eq!(violated.violations()[2].constraint_index, 2);
        assert!(violated.violations()[2].witness_columns.is_empty());
        assert_eq!(violated.violations()[2].witness_rows, 1);

        // GPU-only path must operate with zero D2H payload violations under strict guard.
        provider.reset_deterministic_d2h_violations();
        provider.enable_strict_deterministic_d2h();
        let gpu_c0 = violated
            .constraint_buffer(0)
            .expect("constraint 0 GPU buffer");
        assert_eq!(provider.validated_logical_row_count(gpu_c0)?, 300);
        let (gpu_keys, gpu_unmatched) = violated.distinct_column_buffer_by_name_on_gpu("S")?;
        provider.disable_strict_deterministic_d2h();
        assert_eq!(provider.deterministic_d2h_violation_count(), 0);
        assert_eq!(gpu_unmatched, vec![2]);
        let gpu_keys = gpu_keys.expect("deduplicated GPU key buffer");
        assert_eq!(provider.validated_logical_row_count(&gpu_keys)?, 35);

        // Full distinct-key extraction by variable name recovers all 35 unique S values without truncation.
        let by_name = violated.distinct_column_values_by_name("S")?;
        let expected_s: Vec<ConstraintWitnessValue> =
            (0..35_u32).map(ConstraintWitnessValue::U32).collect();
        assert_eq!(by_name.distinct_values, expected_s);
        assert_eq!(by_name.unmatched_constraint_indices, vec![2]);

        // Ground constraint must also be classified unmatched for column index 0 (never leaking marker 0).
        let by_col0 = violated.distinct_column_values(0)?;
        assert_eq!(by_col0.unmatched_constraint_indices, vec![2]);
        assert_eq!(by_col0.distinct_values.len(), 40);

        // Standard error conversion keeps backwards-compatible bounded sample on the first violation.
        let err = violated.into_error()?;
        assert!(err.to_string().contains("Constraint 0 violated"), "{err}");
        let details = err
            .constraint_violation_details()
            .expect("first constraint violation details");
        assert_eq!(details.witness_columns, vec!["S", "X"]);
        assert_eq!(
            details.sample_rows.len(),
            DEFAULT_CONSTRAINT_WITNESS_SAMPLE_LIMIT
        );
        assert!(details.truncated);

        // Authoritative base_store must remain completely untouched after rollback.
        assert_eq!(
            download_logic_rows(&provider, base_store.get("ok_fact").expect("base ok_fact"))?,
            vec![vec![LogicScalarValue::U32(7)]]
        );
        assert_eq!(
            provider.validated_logical_row_count(base_store.get("c0_bad").expect("base c0_bad"))?,
            0
        );
        assert_eq!(
            provider.validated_logical_row_count(base_store.get("c1_bad").expect("base c1_bad"))?,
            0
        );
        assert_eq!(
            provider.validated_logical_row_count(
                base_store.get("global_bad").expect("base global_bad"),
            )?,
            0
        );
        Ok(())
    }

    #[test]
    fn staged_wfs_delta_violation_exposes_all_constraints_and_preserves_prior_bounds() -> Result<()>
    {
        let program = LogicProgram::compile(
            r#"
                pred edge(u32, u32).
                pred bad_a(symbol, u32).
                pred bad_b(u32, symbol).
                pred cyc(u32).

                cyc(X) :- edge(X, Y), not know cyc(Y).
                :- bad_a(S, X).
                :- bad_b(X, S).

                ?- cyc(X).
            "#,
        )?;
        assert!(program.is_wfs_plan());

        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        // Intern symbols in reverse lexicographic order to verify canonical sorting of distinct keys.
        let sym_z = symbol::intern("staged_wfs_slot_z");
        let sym_m = symbol::intern("staged_wfs_slot_m");
        let sym_a = symbol::intern("staged_wfs_slot_a");
        assert!(sym_z < sym_a);

        let edge_schema = program.schema("edge").expect("edge schema").clone();
        let bad_a_schema = program.schema("bad_a").expect("bad_a schema").clone();
        let bad_b_schema = program.schema("bad_b").expect("bad_b schema").clone();

        let mut base_store = program.create_relation_store(provider.clone())?;
        let mut cached_store = None;
        let mut session_runtime = None;

        // First commit a clean 2-cycle so cached_store holds a valid three-valued (L, U) snapshot.
        let clean_edges = upload_u32_rows(&provider, edge_schema, &[[1, 2], [2, 1]])?;
        match program.stage_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut base_store,
            &mut cached_store,
            &mut session_runtime,
            vec![(
                "edge".to_string(),
                RelationDelta {
                    insert: Some(clean_edges),
                    delete: None,
                },
            )],
        )? {
            StagedRelationDeltaOutcome::Ready(commit) => {
                let _ = commit.commit();
            }
            StagedRelationDeltaOutcome::Violated(violated) => {
                panic!("clean WFS batch must succeed: {:?}", violated.violations());
            }
        }

        // Now violate both constraints simultaneously across three symbol keys.
        let bad_a_buf = upload_u32_rows(&provider, bad_a_schema, &[[sym_z, 1], [sym_m, 2]])?;
        let bad_b_buf = upload_u32_rows(&provider, bad_b_schema, &[[3, sym_m], [4, sym_a]])?;
        let violated = match program.stage_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut base_store,
            &mut cached_store,
            &mut session_runtime,
            vec![
                (
                    "bad_a".to_string(),
                    RelationDelta {
                        insert: Some(bad_a_buf),
                        delete: None,
                    },
                ),
                (
                    "bad_b".to_string(),
                    RelationDelta {
                        insert: Some(bad_b_buf),
                        delete: None,
                    },
                ),
            ],
        )? {
            StagedRelationDeltaOutcome::Ready(_) => {
                panic!("violated WFS batch must not be committable")
            }
            StagedRelationDeltaOutcome::Violated(violated) => violated,
        };

        assert_eq!(violated.violations().len(), 2);
        let summary = violated.distinct_column_values_by_name("S")?;
        assert_eq!(
            summary.distinct_values,
            vec![
                ConstraintWitnessValue::Symbol("staged_wfs_slot_a".to_string()),
                ConstraintWitnessValue::Symbol("staged_wfs_slot_m".to_string()),
                ConstraintWitnessValue::Symbol("staged_wfs_slot_z".to_string()),
            ]
        );
        assert!(summary.unmatched_constraint_indices.is_empty());

        // Dropping violated rolls back while preserving both base_store and prior (L, U) cache.
        drop(violated);
        assert_eq!(
            provider.validated_logical_row_count(base_store.get("bad_a").expect("base bad_a"))?,
            0
        );
        assert_eq!(
            provider.validated_logical_row_count(base_store.get("bad_b").expect("base bad_b"))?,
            0
        );
        let preserved = cached_store
            .as_ref()
            .expect("prior WFS materialized store must survive staged violation rollback");
        assert!(preserved.is_three_valued());
        assert_eq!(
            preserved.undefined_tuples(&provider, "cyc")?,
            vec![
                vec![LogicScalarValue::U32(1)],
                vec![LogicScalarValue::U32(2)],
            ]
        );
        Ok(())
    }

    #[test]
    fn cow_fork_isolates_wfs_and_ordinary_gpu_hypothesis_deltas_with_zero_copy() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                pred edge(u32, u32).
                pred cyc(u32).
                pred blocked(u32).

                cyc(X) :- edge(X, Y), not know cyc(Y).
                :- blocked(X).

                ?- cyc(X).
            "#,
        )?;
        assert!(program.is_wfs_plan());

        let ordinary_program = LogicProgram::compile(
            r#"
                pred edge(u32, u32).
                pred reach(u32, u32).
                pred blocked(u32).

                reach(X, Y) :- edge(X, Y).
                reach(X, Z) :- reach(X, Y), edge(Y, Z).
                :- blocked(X).

                ?- reach(X, Y).
            "#,
        )?;
        assert!(!ordinary_program.is_wfs_plan());

        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let edge_schema = program.schema("edge").expect("edge schema").clone();

        let mut base_store = program.create_relation_store(provider.clone())?;
        let mut base_cache = None;
        let mut base_runtime = None;

        // Commit an initial 2-cycle: both 1 and 2 are undefined in (L, U).
        let init_edges = upload_u32_rows(&provider, edge_schema.clone(), &[[1, 2], [2, 1]])?;
        program.apply_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut base_store,
            &mut base_cache,
            &mut base_runtime,
            vec![(
                "edge".to_string(),
                RelationDelta {
                    insert: Some(init_edges),
                    delete: None,
                },
            )],
        )?;
        let parent_mat = base_cache.as_ref().expect("parent WFS materialized store");
        assert!(
            !parent_mat.has_shared_relation("cyc") && !parent_mat.has_shared_relation("edge"),
            "unforked WFS snapshot must keep exclusive ownership across lower and upper bounds"
        );
        let parent_edge_ptr = *base_store
            .get("edge")
            .expect("parent edge")
            .column(0)
            .expect("col 0")
            .device_ptr();
        let bytes_before_fork = provider.memory().allocated_bytes();

        provider.reset_untracked_metadata_dtoh_count();
        provider.reset_deterministic_d2h_violations();
        provider.enable_strict_deterministic_d2h();
        let mut fork_base = base_store.fork_cow()?;
        let mut fork_cache = Some(parent_mat.fork_cow()?);
        let sibling_base = base_store.fork_cow()?;
        let sibling_cache = parent_mat.fork_cow()?;
        provider.disable_strict_deterministic_d2h();

        assert_eq!(provider.memory().allocated_bytes(), bytes_before_fork);
        assert_eq!(provider.untracked_metadata_dtoh_count(), 0);
        assert_eq!(provider.deterministic_d2h_violation_count(), 0);
        assert_eq!(
            *fork_base
                .get("edge")
                .expect("fork edge")
                .column(0)
                .expect("col 0")
                .device_ptr(),
            parent_edge_ptr
        );

        // Rejected WFS delta on fork must preserve parent, sibling, and fork data + row counts.
        let wfs_blocked_schema = program
            .schema("blocked")
            .expect("wfs blocked schema")
            .clone();
        let wfs_bad_edge = upload_u32_rows(&provider, edge_schema.clone(), &[[2, 1]])?;
        let wfs_bad_block = upload_u32_rows(&provider, wfs_blocked_schema, &[[7]])?;
        let mut fork_runtime = None;
        let wfs_bad_batch = program.prepare_relation_delta_batch(
            &provider,
            vec![
                (
                    "edge".to_string(),
                    RelationDelta {
                        insert: None,
                        delete: Some(wfs_bad_edge),
                    },
                ),
                (
                    "blocked".to_string(),
                    RelationDelta {
                        insert: Some(wfs_bad_block),
                        delete: None,
                    },
                ),
            ],
            &BTreeSet::new(),
        )?;
        let wfs_rejected = program.stage_relation_delta_commit_with_session_runtime(
            provider.clone(),
            &mut fork_base,
            &mut fork_cache,
            &mut fork_runtime,
            wfs_bad_batch,
        )?;
        assert!(matches!(
            wfs_rejected,
            StagedRelationDeltaOutcome::Violated(_)
        ));
        drop(wfs_rejected);
        for (label, base, mat) in [
            (
                "parent",
                &base_store,
                base_cache.as_ref().expect("parent WFS cache"),
            ),
            ("sibling", &sibling_base, &sibling_cache),
            (
                "fork",
                &fork_base,
                fork_cache.as_ref().expect("fork WFS cache"),
            ),
        ] {
            assert_eq!(
                provider.validated_logical_row_count(base.get("edge").expect(label))?,
                2,
                "{label} base edge row count must survive WFS rejection"
            );
            assert_eq!(
                provider.validated_logical_row_count(
                    mat.as_relation_store().get("cyc").expect(label),
                )?,
                0,
                "{label} lower cyc row count must survive WFS rejection"
            );
            assert_eq!(
                provider.validated_logical_row_count(
                    mat.upper_relation_store().get("cyc").expect(label),
                )?,
                2,
                "{label} upper cyc row count must survive WFS rejection"
            );
        }

        // Hypothesis on fork deletes edge(2, 1) -> cyc(1) becomes true (L={1}, U={1}, undef={}).
        let del_edge = upload_u32_rows(&provider, edge_schema, &[[2, 1]])?;
        program.apply_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut fork_base,
            &mut fork_cache,
            &mut fork_runtime,
            vec![(
                "edge".to_string(),
                RelationDelta {
                    insert: None,
                    delete: Some(del_edge),
                },
            )],
        )?;

        let fork_mat = fork_cache.as_ref().expect("fork WFS materialized store");
        assert!(
            !fork_mat.has_shared_relation("cyc") && !fork_mat.has_shared_relation("edge"),
            "fresh WFS snapshot after delta must retain exclusive ownership for device handoff"
        );
        assert_eq!(
            download_logic_rows(
                &provider,
                fork_mat.as_relation_store().get("cyc").expect("fork cyc L"),
            )?,
            vec![vec![LogicScalarValue::U32(1)]]
        );
        assert!(fork_mat.undefined_tuples(&provider, "cyc")?.is_empty());

        // Sibling and parent base_store and (L, U) snapshots remain completely unchanged.
        assert_eq!(
            download_logic_rows(&provider, sibling_base.get("edge").expect("sibling edge"))?,
            vec![
                vec![LogicScalarValue::U32(1), LogicScalarValue::U32(2)],
                vec![LogicScalarValue::U32(2), LogicScalarValue::U32(1)],
            ]
        );
        assert_eq!(
            sibling_cache.undefined_tuples(&provider, "cyc")?,
            vec![
                vec![LogicScalarValue::U32(1)],
                vec![LogicScalarValue::U32(2)],
            ]
        );
        drop(sibling_cache);
        drop(sibling_base);

        // Parent base_store and parent (L, U) materialized snapshot remain completely unchanged.
        assert_eq!(
            download_logic_rows(&provider, base_store.get("edge").expect("parent edge"))?,
            vec![
                vec![LogicScalarValue::U32(1), LogicScalarValue::U32(2)],
                vec![LogicScalarValue::U32(2), LogicScalarValue::U32(1)],
            ]
        );
        let parent_mat_after = base_cache.as_ref().expect("parent WFS cache intact");
        assert!(download_logic_rows(
            &provider,
            parent_mat_after
                .as_relation_store()
                .get("cyc")
                .expect("parent cyc L"),
        )?
        .is_empty());
        assert_eq!(
            parent_mat_after.undefined_tuples(&provider, "cyc")?,
            vec![
                vec![LogicScalarValue::U32(1)],
                vec![LogicScalarValue::U32(2)],
            ]
        );

        // Verify has_shared_relation and zero-copy consuming ownership handoff via into_bounds.
        let parent_clone_for_handoff = parent_mat_after.fork_cow()?;
        assert!(parent_clone_for_handoff.has_shared_relation("cyc"));
        assert!(parent_mat_after.has_shared_relation("cyc"));
        drop(base_cache);
        assert!(!parent_clone_for_handoff.has_shared_relation("cyc"));
        let expected_upper_ptr = *parent_clone_for_handoff
            .upper_relation_store()
            .get("cyc")
            .expect("upper cyc")
            .column(0)
            .expect("col 0")
            .device_ptr();
        let bytes_before_handoff = provider.memory().allocated_bytes();
        let (owned_lower, owned_upper) = parent_clone_for_handoff.into_bounds();
        assert_eq!(provider.memory().allocated_bytes(), bytes_before_handoff);
        let owned_upper = owned_upper.expect("WFS snapshot must yield owned upper store");
        assert_eq!(
            *owned_upper
                .get("cyc")
                .expect("owned upper cyc")
                .column(0)
                .expect("col 0")
                .device_ptr(),
            expected_upper_ptr
        );
        assert_eq!(
            provider.validated_logical_row_count(owned_lower.get("cyc").expect("owned lower"))?,
            0
        );
        assert_eq!(
            provider.validated_logical_row_count(owned_upper.get("cyc").expect("owned upper"))?,
            2
        );

        // Verify ordinary (2-valued) plan CoW fork isolation as well.
        let ord_edge_schema = ordinary_program
            .schema("edge")
            .expect("ordinary edge schema")
            .clone();
        let mut ord_base = ordinary_program.create_relation_store(provider.clone())?;
        let mut ord_cache = None;
        let mut ord_runtime = None;
        let ord_init = upload_u32_rows(&provider, ord_edge_schema.clone(), &[[1, 2]])?;
        let ord_cold_report = ordinary_program.apply_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut ord_base,
            &mut ord_cache,
            &mut ord_runtime,
            vec![(
                "edge".to_string(),
                RelationDelta {
                    insert: Some(ord_init),
                    delete: None,
                },
            )],
        )?;
        assert!(!ord_cold_report.planner_telemetry.cache_reused);
        let (_, ord_eval_mat) = ordinary_program.evaluate_with_relation_store_and_cache(
            provider.clone(),
            &ord_base,
            false,
        )?;
        assert!(
            !ord_eval_mat.has_shared_relation("reach") && !ord_eval_mat.has_shared_relation("edge"),
            "unforked ordinary materialized store must keep exclusive ownership on queried predicates"
        );
        drop(ord_eval_mat);
        let ord_parent_mat = ord_cache.as_ref().expect("ordinary parent cache");
        let ord_bytes_before = provider.memory().allocated_bytes();
        let mut ord_fork_base = ord_base.fork_cow()?;
        let mut ord_fork_cache = Some(ord_parent_mat.fork_cow()?);
        let ord_sibling_base = ord_base.fork_cow()?;
        let ord_sibling_cache = ord_parent_mat.fork_cow()?;
        assert_eq!(provider.memory().allocated_bytes(), ord_bytes_before);

        // Rejected first ordinary delta on fork must preserve parent, sibling, and fork
        // data + row counts, and leave a subsequent valid delta reusable.
        let ord_blocked_schema = ordinary_program
            .schema("blocked")
            .expect("ordinary blocked schema")
            .clone();
        let ord_bad_edge = upload_u32_rows(&provider, ord_edge_schema.clone(), &[[2, 3]])?;
        let ord_bad_block = upload_u32_rows(&provider, ord_blocked_schema, &[[42]])?;
        let mut ord_fork_runtime = None;
        let ord_bad_batch = ordinary_program.prepare_relation_delta_batch(
            &provider,
            vec![
                (
                    "edge".to_string(),
                    RelationDelta {
                        insert: Some(ord_bad_edge),
                        delete: None,
                    },
                ),
                (
                    "blocked".to_string(),
                    RelationDelta {
                        insert: Some(ord_bad_block),
                        delete: None,
                    },
                ),
            ],
            &BTreeSet::new(),
        )?;
        let ord_rejected = ordinary_program.stage_relation_delta_commit_with_session_runtime(
            provider.clone(),
            &mut ord_fork_base,
            &mut ord_fork_cache,
            &mut ord_fork_runtime,
            ord_bad_batch,
        )?;
        assert!(matches!(
            ord_rejected,
            StagedRelationDeltaOutcome::Violated(_)
        ));
        drop(ord_rejected);
        for (label, base, mat) in [
            (
                "parent",
                &ord_base,
                ord_cache.as_ref().expect("ordinary parent cache"),
            ),
            ("sibling", &ord_sibling_base, &ord_sibling_cache),
            (
                "fork",
                &ord_fork_base,
                ord_fork_cache.as_ref().expect("ordinary fork cache"),
            ),
        ] {
            assert_eq!(
                provider.validated_logical_row_count(base.get("edge").expect(label))?,
                1,
                "{label} base edge row count must survive ordinary rejection"
            );
            assert_eq!(
                provider.validated_logical_row_count(
                    mat.as_relation_store().get("reach").expect(label),
                )?,
                1,
                "{label} reach row count must survive ordinary rejection"
            );
            assert_eq!(
                download_logic_rows(
                    &provider,
                    mat.as_relation_store().get("reach").expect(label),
                )?,
                vec![vec![LogicScalarValue::U32(1), LogicScalarValue::U32(2)]]
            );
        }

        let ord_hyp = upload_u32_rows(&provider, ord_edge_schema, &[[2, 3]])?;
        let ord_fork_report = ordinary_program.apply_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut ord_fork_base,
            &mut ord_fork_cache,
            &mut ord_fork_runtime,
            vec![(
                "edge".to_string(),
                RelationDelta {
                    insert: Some(ord_hyp),
                    delete: None,
                },
            )],
        )?;
        assert!(ord_fork_report.planner_telemetry.cache_reused);
        let ord_fork_mat = ord_fork_cache.as_ref().expect("ordinary fork cache");
        assert!(
            !ord_fork_mat.has_shared_relation("reach") && !ord_fork_mat.has_shared_relation("edge"),
            "fresh ordinary snapshot after delta must retain exclusive ownership for device handoff"
        );
        assert_eq!(
            download_logic_rows(
                &provider,
                ord_fork_mat
                    .as_relation_store()
                    .get("reach")
                    .expect("fork reach"),
            )?,
            vec![
                vec![LogicScalarValue::U32(1), LogicScalarValue::U32(2)],
                vec![LogicScalarValue::U32(1), LogicScalarValue::U32(3)],
                vec![LogicScalarValue::U32(2), LogicScalarValue::U32(3)],
            ]
        );
        for (label, mat) in [
            (
                "parent",
                ord_cache.as_ref().expect("ordinary parent cache intact"),
            ),
            ("sibling", &ord_sibling_cache),
        ] {
            assert_eq!(
                provider.validated_logical_row_count(
                    mat.as_relation_store().get("reach").expect(label),
                )?,
                1
            );
            assert_eq!(
                download_logic_rows(
                    &provider,
                    mat.as_relation_store().get("reach").expect(label),
                )?,
                vec![vec![LogicScalarValue::U32(1), LogicScalarValue::U32(2)]]
            );
        }
        Ok(())
    }

    fn upload_u32_rows<const N: usize>(
        provider: &CudaKernelProvider,
        schema: Schema,
        rows: &[[u32; N]],
    ) -> Result<CudaBuffer> {
        if rows.is_empty() {
            return provider.create_empty_buffer(schema);
        }
        let mut cols = vec![Vec::with_capacity(rows.len()); N];
        for row in rows {
            for (c, &val) in row.iter().enumerate() {
                cols[c].push(val);
            }
        }
        let col_slices: Vec<&[u32]> = cols.iter().map(Vec::as_slice).collect();
        provider.create_buffer_from_u32_columns(&col_slices, schema)
    }

    #[test]
    fn ordinary_routes_profile_logical_query_rows() -> Result<()> {
        let _lock = resident_env_lock().lock().unwrap();
        let _env = ResidentEnvGuard::set(&[("XLOG_DISABLE_RESIDENT_RECURSION", "1")]);
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred input(u32).
                pred answer(u32).
                input(1).
                answer(X) :- input(X).
                answer(X) :- input(X).
                ?- answer(X).
            "#,
        )?;
        assert_eq!(program.plan_kind_label(), "ordinary");

        let direct = program.evaluate_with_options(provider.clone(), HashMap::new(), true)?;
        let direct_logical =
            u64::try_from(provider.validated_logical_row_count(&direct.queries[0].buffer)?)
                .map_err(|_| XlogError::Execution("test row count exceeds u64".into()))?;
        assert!(direct.queries[0].buffer.num_rows() > direct_logical);
        assert_eq!(
            direct.stats.as_ref().map(|stats| stats.total_output_rows),
            Some(1)
        );

        let store = program.create_relation_store(provider.clone())?;
        let stored = program.evaluate_with_relation_store(provider.clone(), &store, true)?;
        assert_eq!(
            stored.stats.as_ref().map(|stats| stats.total_output_rows),
            Some(1)
        );

        let mut session = program.create_session_runtime(provider.clone(), &store, true)?;
        let (retained, _) = program.evaluate_with_session_runtime(provider, &mut session)?;
        assert_eq!(retained.stats.map(|stats| stats.total_output_rows), Some(1));
        Ok(())
    }

    #[test]
    fn unprofiled_ordinary_completion_does_not_read_query_row_metadata() -> Result<()> {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred input(u32).
                pred answer(u32).
                input(1).
                answer(X) :- input(X).
                answer(X) :- input(X).
                ?- answer(X).
            "#,
        )?;

        let mut executor = program.prepare_executor(&provider, HashMap::new(), false)?;
        executor.execute_plan(program.ordinary_plan("unprofiled completion test")?)?;
        let query = executor
            .store_mut()
            .get_mut("__xlog_query_0")
            .expect("compiled query relation");
        query.set_row_capacity(query.num_rows());
        assert_eq!(query.cached_row_count(), None);
        provider.reset_untracked_metadata_dtoh_count();
        let result = program.finish_ordinary_evaluation(&provider, executor, false, None, None)?;
        assert!(result.stats.is_none());
        assert_eq!(provider.untracked_metadata_dtoh_count(), 0);
        Ok(())
    }

    fn assert_profiled_nonordinary_query_rows(
        source: &str,
        expected_plan_kind: &str,
    ) -> Result<()> {
        let _lock = resident_env_lock().lock().unwrap();
        let _env = ResidentEnvGuard::set(&[("XLOG_DISABLE_RESIDENT_RECURSION", "1")]);
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(source)?;
        assert_eq!(program.plan_kind_label(), expected_plan_kind);

        let result = program.evaluate_with_options(provider.clone(), HashMap::new(), true)?;
        let row_counts = result
            .queries
            .iter()
            .map(|query| {
                Ok::<_, XlogError>((
                    query.buffer.num_rows(),
                    u64::try_from(provider.validated_logical_row_count(&query.buffer)?)
                        .map_err(|_| XlogError::Execution("test row count exceeds u64".into()))?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let logical_rows = row_counts.iter().map(|(_, logical)| logical).sum();
        assert!(
            row_counts
                .iter()
                .any(|(physical, logical)| physical > logical),
            "fixture must distinguish physical capacity from logical rows: {row_counts:?}"
        );
        assert_eq!(
            result.stats.map(|stats| stats.total_output_rows),
            Some(logical_rows)
        );
        Ok(())
    }

    #[test]
    fn wfs_profiles_logical_query_rows_with_capacity_slack() -> Result<()> {
        assert_profiled_nonordinary_query_rows(
            r#"
                #pragma epistemic_mode = faeel
                pred vertex(u32).
                pred seed(u32, u32).
                pred linked(u32, u32).
                pred reach(u32, u32).
                pred answer(u32, u32).
                vertex(1). vertex(2). vertex(3).
                seed(1, 2).
                reach(X, Y) :- linked(X, Y).
                reach(X, Z) :- reach(X, Y), linked(Y, Z).
                linked(X, Y) :- vertex(X), vertex(Y), not know reach(X, Y).
                linked(X, Y) :- seed(X, Y).
                answer(X, Y) :- reach(X, Y).
                answer(X, Y) :- reach(X, Y).
                ?- answer(X, Y).
            "#,
            "epistemic_wfs_gpu",
        )
    }

    #[test]
    fn g91_profiles_logical_query_rows_with_capacity_slack() -> Result<()> {
        assert_profiled_nonordinary_query_rows(
            r#"
                #pragma epistemic_mode = g91
                pred domain(u32).
                pred p(u32).
                pred q(u32).
                pred answer(u32).
                domain(7).
                p(X) :- domain(X), possible q(X).
                q(X) :- domain(X), possible p(X).
                answer(X) :- p(X).
                answer(X) :- p(X).
                ?- answer(X).
            "#,
            "epistemic_g91_compatibility_gpu",
        )
    }

    #[test]
    fn stratified_epistemic_profiles_logical_query_rows() -> Result<()> {
        assert_profiled_nonordinary_query_rows(
            r#"
                #pragma epistemic_mode = faeel
                pred node(u32).
                pred edge(u32, u32).
                pred accepted_edge(u32, u32).
                pred accepted_path(u32, u32).
                node(1). node(2). node(3).
                edge(1, 2). edge(2, 3).
                accepted_edge(X, Y) :- node(X), node(Y), know edge(X, Y).
                accepted_path(X, Y) :- node(X), node(Y), know accepted_edge(X, Y).
            "#,
            "epistemic_stratified",
        )
    }

    #[test]
    fn grouped_fact_loading_preserves_arity_qualified_relations() -> Result<()> {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred node(symbol).
                pred source(symbol, i64).
                pred source(u32).
                pred result(symbol).
                node(key).
                source(key, 5000000000).
                source(key, 5000000000).
                source(1).
                source(1).
                result(X) :- node(X), know source(X, Y).
                ?- result(X).
            "#,
        )?;
        let store = program.create_relation_store(provider.clone())?;
        let unary = store
            .get("source/1")
            .ok_or_else(|| XlogError::Execution("missing unary source facts".to_string()))?;
        let binary = store
            .get("source/2")
            .ok_or_else(|| XlogError::Execution("missing binary source facts".to_string()))?;

        assert_eq!(unary.cached_row_count(), Some(1));
        assert_eq!(binary.cached_row_count(), Some(1));
        assert_eq!(provider.download_column::<u32>(unary, 0)?, vec![1]);
        assert_eq!(
            provider.download_column::<u32>(binary, 0)?,
            vec![symbol::intern("key")]
        );
        assert_eq!(
            provider.download_column::<i64>(binary, 1)?,
            vec![5_000_000_000]
        );

        let evidence = program.execute_epistemic_evidence(provider.clone(), HashMap::new())?;
        assert_eq!(
            evidence.final_output.schema().arity(),
            1,
            "the epistemic evidence path must project the public result arity"
        );
        assert_eq!(
            provider.download_column::<u32>(&evidence.final_output, 0)?,
            vec![symbol::intern("key")],
            "the epistemic evidence path must execute the binary modal source facts"
        );
        Ok(())
    }

    #[test]
    fn ordinary_compile_qualifies_same_name_multi_arity_relations() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                pred item(u32). pred item(u32, u32).
                pred unary(u32). pred binary(u32, u32).
                item(1). item(1, 2).
                unary(X) :- item(X).
                binary(X, Y) :- item(X, Y).
                ?- unary(X).
                ?- binary(X, Y).
            "#,
        )?;

        let unary_item = *program
            .rel_ids
            .get("item/1")
            .expect("ordinary compiler registers item/1");
        let binary_item = *program
            .rel_ids
            .get("item/2")
            .expect("ordinary compiler registers item/2");
        assert_ne!(unary_item, binary_item);

        let LogicExecutionPlan::Ordinary(plan) = &program.plan else {
            panic!("ordinary source must compile to an ordinary execution plan");
        };
        let unary_rule = plan
            .rules_by_scc
            .iter()
            .flatten()
            .find(|rule| rule.head == "unary")
            .expect("compiled unary rule");
        let binary_rule = plan
            .rules_by_scc
            .iter()
            .flatten()
            .find(|rule| rule.head == "binary")
            .expect("compiled binary rule");
        assert_eq!(unary_rule.body.referenced_relations(), vec![unary_item]);
        assert_eq!(binary_rule.body.referenced_relations(), vec![binary_item]);
        Ok(())
    }

    #[test]
    fn recursive_execution_preserves_inline_fact_semantics() -> Result<()> {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred edge(u32, u32).
                pred reach(u32, u32).
                edge(1, 2).
                edge(2, 3).
                reach(X, Y) :- edge(X, Y).
                reach(X, Z) :- reach(X, Y), edge(Y, Z).
                ?- reach(X, Z).
            "#,
        )?;

        let result = program.evaluate(provider.clone(), HashMap::new())?;
        assert_eq!(result.queries.len(), 1);
        let xs = provider.download_column::<u32>(&result.queries[0].buffer, 0)?;
        let zs = provider.download_column::<u32>(&result.queries[0].buffer, 1)?;
        let mut rows = xs.into_iter().zip(zs).collect::<Vec<_>>();
        rows.sort_unstable();
        assert_eq!(
            rows,
            vec![(1, 2), (1, 3), (2, 3)],
            "recursive production execution must derive the transitive inline-fact result"
        );
        Ok(())
    }

    #[test]
    fn nullary_execution_preserves_asserted_inline_fact_truth() -> Result<()> {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred enabled().
                pred result().
                enabled().
                result() :- enabled().
                ?- result().
            "#,
        )?;

        let result = program.evaluate(provider.clone(), HashMap::new())?;
        assert_eq!(result.queries.len(), 1);
        assert_eq!(
            provider.device_row_count(&result.queries[0].buffer)?,
            1,
            "an asserted nullary fact must make the derived nullary query true"
        );
        Ok(())
    }

    #[test]
    fn caller_input_is_unioned_with_inline_facts_before_execution() -> Result<()> {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred source(u32).
                pred result(u32).
                source(1).
                result(X) :- source(X).
                ?- result(X).
            "#,
        )?;
        let source_schema = program
            .schema("source")
            .ok_or_else(|| XlogError::Execution("missing source schema".to_string()))?
            .clone();
        let caller_value = 2u32.to_le_bytes();
        let caller_input =
            provider.create_buffer_from_slices(&[caller_value.as_slice()], source_schema)?;

        let result = program.evaluate(
            provider.clone(),
            HashMap::from([("source".to_string(), caller_input)]),
        )?;
        let mut rows = provider.download_column::<u32>(&result.queries[0].buffer, 0)?;
        rows.sort_unstable();
        assert_eq!(
            rows,
            vec![1, 2],
            "caller-provided rows and inline facts must both reach the executable plan"
        );
        Ok(())
    }

    struct RecursiveDuplicateFactProfile {
        executable_rule_count: usize,
        scan_count: usize,
        union_count: usize,
        rows: Vec<(u32, u32)>,
    }

    fn recursive_duplicate_fact_profile(
        provider: Arc<CudaKernelProvider>,
        fact_count: usize,
    ) -> Result<RecursiveDuplicateFactProfile> {
        let facts = "edge(1, 2).\n".repeat(fact_count);
        let program = LogicProgram::compile(&format!(
            r#"
                pred edge(u32, u32).
                pred reach(u32, u32).
                {facts}
                reach(X, Y) :- edge(X, Y).
                reach(X, Z) :- reach(X, Y), edge(Y, Z).
                ?- reach(X, Z).
            "#
        ))?;
        assert_eq!(program.program.facts().count(), fact_count);
        assert_eq!(
            program.program.proper_rules().count(),
            2,
            "the recursive rule shape must remain constant across fact counts"
        );
        let LogicExecutionPlan::Ordinary(plan) = &program.plan else {
            panic!("recursive source must compile to an ordinary plan");
        };
        let executable_rule_count = plan.rules_by_scc.iter().map(Vec::len).sum::<usize>();

        let result = program.evaluate_with_options(provider.clone(), HashMap::new(), true)?;
        let stats = result
            .stats
            .as_ref()
            .ok_or_else(|| XlogError::Execution("missing execution profile".to_string()))?;
        let scan_count = stats
            .strata
            .iter()
            .flat_map(|stratum| &stratum.ops)
            .filter(|op| op.op_name == "scan")
            .count();
        let union_count = stats
            .strata
            .iter()
            .flat_map(|stratum| &stratum.ops)
            .filter(|op| op.op_name == "union")
            .count();
        let xs = provider.download_column::<u32>(&result.queries[0].buffer, 0)?;
        let ys = provider.download_column::<u32>(&result.queries[0].buffer, 1)?;
        let mut rows = xs.into_iter().zip(ys).collect::<Vec<_>>();
        rows.sort_unstable();
        Ok(RecursiveDuplicateFactProfile {
            executable_rule_count,
            scan_count,
            union_count,
            rows,
        })
    }

    #[test]
    fn recursive_plan_operations_are_invariant_to_duplicate_fact_count() -> Result<()> {
        let Some(provider) = ground_term_encoding_test_provider() else {
            return Ok(());
        };

        let one_fact = recursive_duplicate_fact_profile(provider.clone(), 1)?;
        let many_facts = recursive_duplicate_fact_profile(provider, 64)?;
        assert_eq!(one_fact.rows, vec![(1, 2)]);
        assert_eq!(many_facts.rows, one_fact.rows);
        assert_eq!(
            many_facts.executable_rule_count, one_fact.executable_rule_count,
            "executable rule count must not scale with source fact count"
        );
        assert_eq!(
            many_facts.scan_count, one_fact.scan_count,
            "executable scan count must not scale with source fact count"
        );
        assert_eq!(
            many_facts.union_count, one_fact.union_count,
            "executable union count must not scale with source fact count"
        );
        Ok(())
    }

    #[test]
    fn g91_compatibility_plan_records_gpu_upper_and_refinement_passes() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = g91
                pred domain(u32).
                pred p(u32).
                pred q(u32).
                domain(7).
                p(X) :- domain(X), possible q(X).
                q(X) :- domain(X), possible p(X).
                ?- p(X).
                ?- q(X).
            "#,
        )?;

        let LogicExecutionPlan::EpistemicG91Compatibility(plan) = &program.plan else {
            panic!("mutual G91 possibility cycle must select compatibility iteration");
        };
        assert_eq!(plan.snapshot_relations.len(), 2);
        assert_eq!(plan.convergence_predicates, vec!["p", "q"]);
        let summary = program
            .epistemic_plan_json()
            .expect("epistemic compatibility summary");
        assert!(summary.contains("epistemic_g91_compatibility_gpu"));
        assert!(summary.contains("\"gpu_passes\":[\"upper_bound\",\"refinement\"]"));
        assert!(summary.contains("\"execution_backend\":\"gpu\""));
        assert!(summary.contains("\"fallback_policy\":\"reject_unsupported\""));
        assert!(!summary.contains("\"cpu_fallback_total_zero\""));
        assert!(!summary.contains("\"cpu_fallback_is_zero\""));
        Ok(())
    }

    #[test]
    fn g91_compatibility_infers_undeclared_snapshot_schema() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = g91
                domain(1).
                p(X) :- domain(X), possible p(X).
                ?- p(X).
            "#,
        )?;

        let LogicExecutionPlan::EpistemicG91Compatibility(plan) = &program.plan else {
            panic!("undeclared G91 relation must select compatibility iteration");
        };
        let snapshot = plan
            .snapshot_relations
            .get("p")
            .expect("snapshot name for p");
        let refinement_schemas = gpu_evaluation_pass_schemas(&plan.refinement);
        let schema = refinement_schemas
            .get(snapshot)
            .expect("inferred snapshot schema");
        assert_eq!(schema.arity(), 1);
        assert_eq!(schema.column_type(0), Some(ScalarType::U32));
        Ok(())
    }

    #[test]
    fn g91_compatibility_compile_rejects_a_recursive_aggregate_component() {
        let result = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = g91
                pred seed(u32).
                pred p(u32).
                pred totals(u64).
                seed(1).
                p(X) :- seed(X), possible p(X).
                p(X) :- seed(X), totals(_).
                totals(count(X)) :- p(X).
                ?- p(X).
            "#,
        );
        let error = match result {
            Ok(_) => panic!("recursive aggregation must not enter compatibility refinement"),
            Err(error) => error,
        };
        let message = error.to_string();
        assert!(message.contains("Gelfond-1991 compatibility"), "{message}");
        assert!(message.contains("aggregate"), "{message}");
        assert!(message.contains("totals"), "{message}");
    }

    #[test]
    fn g91_introspection_preserves_authored_rules_and_queries() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = g91
                pred base(u32).
                pred p(u32).
                base(1).
                p(X) :- base(X), possible p(X).
                ?- p(X).
            "#,
        )?;

        let provenance = program.rule_provenance();
        let p_rule = provenance
            .iter()
            .find(|rule| rule.head == "p(X)")
            .expect("authored p rule provenance");
        assert_eq!(p_rule.support_relation_ids, vec!["base", "p"]);
        assert!(provenance.iter().all(|rule| {
            rule.support_relation_ids
                .iter()
                .all(|relation| !relation.starts_with("__xlog_"))
        }));

        let traces = program.proof_traces();
        assert_eq!(traces.len(), 1);
        assert_eq!(traces[0].query, "p(X)");
        assert!(traces[0].source_facts.iter().any(|fact| fact == "base(1)."));
        Ok(())
    }

    #[test]
    fn predicate_function_proof_traces_preserve_source_names_and_normalized_support() -> Result<()>
    {
        let program = LogicProgram::compile(
            r#"
                pred candidate(i32, i32).
                pred blocked(i32).
                pred forbidden(i32).
                pred answer(i32).
                candidate(1, 2).
                func visible(X) = Y :- candidate(X, Y), not blocked(Y).
                answer(Y) :- Y is visible(1), not forbidden(Y).
                ?- answer(Y).
            "#,
        )?;

        let provenance = program.rule_provenance();
        let answer_rule = provenance
            .iter()
            .find(|rule| rule.head == "answer(Y)")
            .expect("answer rule provenance");
        assert!(
            ["candidate", "blocked", "forbidden"]
                .iter()
                .all(|relation| answer_rule
                    .support_relation_ids
                    .iter()
                    .any(|id| id == relation)),
            "{:?}",
            answer_rule.support_relation_ids
        );

        let traces = program.proof_traces();
        assert_eq!(traces.len(), 1);
        assert!(traces[0]
            .rejected_alternatives
            .iter()
            .any(|alternative| alternative == "not blocked(Y)"));
        assert!(traces[0]
            .rejected_alternatives
            .iter()
            .any(|alternative| alternative == "not forbidden(Y)"));
        assert!(traces[0]
            .source_facts
            .iter()
            .any(|fact| fact == "candidate(1, 2)."));
        assert!(!format!("{provenance:?}{traces:?}").contains("__XLOG_FUNCTION"));
        Ok(())
    }

    #[test]
    fn relation_clone_context_preserves_cuda_error_variants() {
        let kernel = relation_clone_error(
            "cloning relation 'fact'".to_string(),
            XlogError::Kernel("launch failed".to_string()),
        );
        assert!(matches!(
            kernel,
            XlogError::Kernel(message)
                if message == "cloning relation 'fact': launch failed"
        ));

        let exhausted = relation_clone_error(
            "cloning relation 'fact'".to_string(),
            XlogError::ResourceExhausted {
                context: "GPU memory pressure: layer=manager_alloc current_bytes=60 requested_bytes=4 required_bytes=64 required_u64_overflow=false budget_bytes=63 prior_peak_bytes=60".to_string(),
                estimated_bytes: 64,
                budget_bytes: 63,
            },
        );
        match exhausted {
            XlogError::ResourceExhausted {
                context,
                estimated_bytes,
                budget_bytes,
            } => {
                assert_eq!(
                    context,
                    "cloning relation 'fact': GPU memory pressure: layer=manager_alloc current_bytes=60 requested_bytes=4 required_bytes=64 required_u64_overflow=false budget_bytes=63 prior_peak_bytes=60"
                );
                assert_eq!(estimated_bytes, 64);
                assert_eq!(budget_bytes, 63);
            }
            error => panic!("expected resource exhaustion, got {error}"),
        }
    }

    #[test]
    fn compiled_argument_preserves_declared_names_domains_and_order() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                domain party: u32.
                pred transfer(giver: party, receiver: party, asset: u32, time: i64).
                pred positional(u32, i64, symbol).
            "#,
        )?;

        let transfer = program
            .argument_schema("transfer")
            .expect("compiled transfer argument schema");
        assert_eq!(
            transfer
                .iter()
                .map(|argument| (
                    argument.name(),
                    argument.source_named(),
                    argument.sort(),
                    argument.scalar_type(),
                ))
                .collect::<Vec<_>>(),
            vec![
                ("giver", true, Some("party"), ScalarType::U32),
                ("receiver", true, Some("party"), ScalarType::U32),
                ("asset", true, None, ScalarType::U32),
                ("time", true, None, ScalarType::I64),
            ]
        );

        let positional = program
            .argument_schema("positional")
            .expect("compiled positional argument schema");
        assert_eq!(
            positional
                .iter()
                .map(|argument| (
                    argument.name(),
                    argument.source_named(),
                    argument.sort(),
                    argument.scalar_type(),
                ))
                .collect::<Vec<_>>(),
            vec![
                ("c0", false, None, ScalarType::U32),
                ("c1", false, None, ScalarType::I64),
                ("c2", false, None, ScalarType::Symbol),
            ]
        );

        Ok(())
    }

    #[test]
    fn compiled_argument_uses_schema_metadata_for_inferred_relations() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                pred source(value: i64).
                inferred(X) :- source(X).
            "#,
        )?;

        let inferred = program
            .argument_schema("inferred")
            .expect("compiled inferred argument schema");
        assert_eq!(
            inferred
                .iter()
                .map(|argument| (
                    argument.name(),
                    argument.source_named(),
                    argument.sort(),
                    argument.scalar_type(),
                ))
                .collect::<Vec<_>>(),
            vec![("c0", false, None, ScalarType::I64)]
        );
        assert!(program.argument_schema("unknown").is_none());

        Ok(())
    }

    #[test]
    fn compiled_argument_recovers_source_metadata_for_arity_qualified_relations() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                domain identity: u32.
                pred joined(u32, u32).
                pred seed(u32, u32).
                pred polymorphic(value: identity).
                pred polymorphic(left: identity, right: identity).

                joined(X, Y) :- seed(X, Y), know polymorphic(X), possible polymorphic(X, Y).
            "#,
        )?;

        let unary = program
            .argument_schema("polymorphic/1")
            .expect("compiled arity-qualified argument schema");
        assert_eq!(
            unary
                .iter()
                .map(|argument| (
                    argument.name(),
                    argument.source_named(),
                    argument.sort(),
                    argument.scalar_type(),
                ))
                .collect::<Vec<_>>(),
            vec![("value", true, Some("identity"), ScalarType::U32)]
        );

        Ok(())
    }

    #[test]
    fn epistemic_compile_qualifies_extensional_signatures_used_by_reduction() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred node(symbol).
                pred source(symbol, i64).
                pred source(u32).
                pred result(symbol).
                node(key).
                source(key, 5000000000).
                source(1).
                result(X) :- node(X), know source(X, Y).
                ?- result(X).
            "#,
        )?;

        let source = program
            .schema("source/2")
            .expect("missing arity-qualified binary source schema");
        assert_eq!(source.column_type(0), Some(ScalarType::Symbol));
        assert_eq!(source.column_type(1), Some(ScalarType::I64));
        assert!(program.schema("source/1").is_some());
        assert_eq!(
            program
                .schema("result")
                .expect("missing augmented result schema")
                .arity(),
            2
        );

        Ok(())
    }

    #[test]
    fn epistemic_compile_infers_hidden_column_types_from_runtime_binders() -> Result<()> {
        let inferred_source = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred node(symbol).
                pred result(symbol).
                node(key).
                raw(key, 5000000000).
                edge(X, Y) :- raw(X, Y).
                result(X) :- node(X), know edge(X, Y).
                ?- result(X).
            "#,
        )?;
        assert_eq!(
            inferred_source
                .schema("result")
                .expect("missing inferred-source result schema")
                .column_type(1),
            Some(ScalarType::I64)
        );

        let arithmetic_binding = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred node(symbol).
                pred allowed(u64).
                pred result(symbol).
                node(key).
                allowed(1).
                result(X) :- node(X), Y is cast(1, u64), not know allowed(Y).
                ?- result(X).
            "#,
        )?;
        assert_eq!(
            arithmetic_binding
                .schema("result")
                .expect("missing arithmetic-bound result schema")
                .column_type(1),
            Some(ScalarType::U64)
        );

        Ok(())
    }

    #[test]
    fn epistemic_compile_uses_one_extensional_arity_census() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                p(a).
                result(X) :- p(X), know p(X).
                :- p(X, Y).
                ?- result(X).
            "#,
        )?;

        assert!(program.schema("p/1").is_some());
        assert!(program.schema("p/2").is_some());
        Ok(())
    }

    #[test]
    fn epistemic_compile_preserves_recursive_stratum_schema() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred node(u32).
                pred edge(u32, u32).
                pred accepted_edge(u32, u32).
                pred reach(u32, u32).
                node(1).
                node(2).
                node(3).
                edge(1, 2).
                edge(2, 3).
                accepted_edge(X, Y) :- node(X), node(Y), know edge(X, Y).
                reach(X, Y) :- node(X), node(Y), know accepted_edge(X, Y).
                reach(X, Z) :- reach(X, Y), node(Z), know accepted_edge(Y, Z).
                ?- reach(X, Z).
            "#,
        )?;

        assert_eq!(
            program
                .schema("reach")
                .expect("missing recursive reach schema")
                .arity(),
            2
        );
        assert_eq!(program.plan_kind_label(), "epistemic_stratified");
        Ok(())
    }

    #[test]
    fn epistemic_compile_rejects_unscoped_same_head_rule_unions() {
        let error = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred p().
                pred q().
                pred result(symbol).
                q().
                result(a) :- know p().
                result(b) :- know q().
                ?- result(X).
            "#,
        )
        .err()
        .expect("same-head modal clauses require per-clause provenance");
        let message = error.to_string();
        assert!(message.contains("epistemic rule-union materialization"));
        assert!(message.contains("result/1"), "{message}");
    }

    #[test]
    fn epistemic_compile_rejects_derived_source_arity_collisions() {
        let sources = [
            r#"
                #pragma epistemic_mode = faeel
                unary(a).
                binary(a, b).
                result(X) :- unary(X), know unary(X).
                result(X, Y) :- binary(X, Y), know binary(X, Y).
            "#,
            r#"
                #pragma epistemic_mode = faeel
                node(key).
                edge(key, 5000000000).
                result(X) :- node(X), know edge(X, Y).
                ?- result(A, B).
            "#,
        ];

        for source in sources {
            let error = match LogicProgram::compile(source) {
                Ok(_) => panic!("derived source-arity collisions must fail compilation"),
                Err(error) => error,
            };
            assert!(
                matches!(
                    &error,
                    XlogError::UnsupportedEpistemicConstruct { construct, .. }
                        if construct == "epistemic derived predicate schema"
                ),
                "{error}"
            );
        }
    }

    #[test]
    fn epistemic_compile_rejects_constrained_augmented_head_query() {
        let error = match LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                node(key).
                edge(key, 5000000000).
                result(X) :- node(X), know edge(X, Y).
                ?- result(other).
            "#,
        ) {
            Ok(_) => panic!("a constrained augmented-head query must fail compilation"),
            Err(error) => error,
        };

        assert!(
            matches!(
                &error,
                XlogError::UnsupportedEpistemicConstruct { construct, .. }
                    if construct == "epistemic augmented head query"
            ),
            "{error}"
        );
    }

    #[test]
    fn epistemic_compile_rejects_divergent_ordinary_bound_internal_arities() {
        let error = match LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred node(symbol).
                pred edge(symbol, i64).
                pred allowed(i64).
                pred result(symbol).
                node(key).
                edge(key, 5000000000).
                allowed(5000000000).
                result(X) :- node(X).
                result(X) :- node(X), edge(X, Y), know allowed(Y).
                ?- result(X).
            "#,
        ) {
            Ok(_) => panic!("divergent internal arities must fail compilation"),
            Err(error) => error,
        };

        assert!(
            matches!(
                &error,
                XlogError::UnsupportedEpistemicConstruct { construct, .. }
                    if construct == "epistemic augmented predicate schema"
            ),
            "{error}"
        );
    }

    #[test]
    fn compiled_argument_preserves_declared_prefix_when_schema_is_wider() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                domain identity: u32.
                pred node(id: identity).
                pred edge(source: identity, target: identity).
                pred one_hop(node: identity).

                one_hop(X) :- node(X), know edge(X, Y).
            "#,
        )?;

        let one_hop = program
            .argument_schema("one_hop")
            .expect("compiled widened argument schema");
        assert_eq!(
            one_hop
                .iter()
                .map(|argument| (
                    argument.name(),
                    argument.source_named(),
                    argument.sort(),
                    argument.scalar_type(),
                ))
                .collect::<Vec<_>>(),
            vec![
                ("node", true, Some("identity"), ScalarType::U32),
                ("c1", false, None, ScalarType::U32),
            ]
        );

        Ok(())
    }

    #[test]
    fn compiled_argument_uses_the_declaration_selected_by_compilation() -> Result<()> {
        let program = LogicProgram::compile(
            r#"
                domain first: u32.
                domain second: i64.
                pred duplicate(value: first).
                pred duplicate(value: second).
            "#,
        )?;

        let duplicate = program
            .argument_schema("duplicate")
            .expect("compiled duplicate argument schema");
        assert_eq!(
            duplicate
                .iter()
                .map(|argument| (
                    argument.name(),
                    argument.source_named(),
                    argument.sort(),
                    argument.scalar_type(),
                ))
                .collect::<Vec<_>>(),
            vec![("value", true, Some("second"), ScalarType::I64)]
        );

        Ok(())
    }
}

#[cfg(test)]
mod relation_delta_coalesce_tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Arc;

    use xlog_core::{MemoryBudget, ScalarType};

    fn test_provider() -> Option<Arc<CudaKernelProvider>> {
        let provider = (|| -> Result<Arc<CudaKernelProvider>> {
            Ok(Arc::new(
                xlog_cuda::CudaProviderBuilder::new(
                    0,
                    MemoryBudget::with_limit(1024 * 1024 * 1024),
                )
                .build()?,
            ))
        })();

        finish_test_provider_setup(
            provider,
            std::env::var("XLOG_REQUIRE_CUDA").as_deref() == Ok("1"),
        )
    }

    #[test]
    #[should_panic(expected = "XLOG_REQUIRE_CUDA=1 but CUDA provider construction failed")]
    fn required_cuda_provider_failure_is_not_silently_skipped() {
        finish_test_provider_setup::<()>(
            Err(XlogError::Execution("forced provider failure".to_string())),
            true,
        );
    }

    fn test_buffer(provider: &CudaKernelProvider, rows: &[u32]) -> CudaBuffer {
        let schema = Schema::new(vec![("id".to_string(), ScalarType::U32)]);
        let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut col = provider.memory().alloc::<u8>(bytes.len()).expect("alloc");
        provider
            .device()
            .inner()
            .htod_sync_copy_into(&bytes, &mut col)
            .expect("upload rows");
        let mut d_num_rows = provider.memory().alloc::<u32>(1).expect("alloc rows");
        let row_count = rows.len() as u32;
        provider
            .device()
            .inner()
            .htod_sync_copy_into(&[row_count], &mut d_num_rows)
            .expect("upload row count");
        CudaBuffer::from_columns(vec![col.into()], rows.len() as u64, d_num_rows, schema)
    }

    fn read_u32(provider: &CudaKernelProvider, buffer: &CudaBuffer) -> Vec<u32> {
        provider
            .download_column::<u32>(buffer, 0)
            .expect("download")
    }

    fn sorted_query_rows(provider: &CudaKernelProvider, result: &LogicEvalResult) -> Vec<u32> {
        let mut rows = read_u32(provider, &result.queries[0].buffer);
        rows.sort_unstable();
        rows
    }

    fn assert_empty_modal_cycle_query_result(
        provider: &CudaKernelProvider,
        result: &LogicEvalResult,
    ) -> Result<()> {
        assert_eq!(result.queries.len(), 1);
        let query = &result.queries[0];
        assert_eq!(query.relation_name, "p");
        assert!(query.columns.is_empty());
        assert_eq!(query.buffer.schema().arity(), 0);
        assert_eq!(provider.device_row_count(&query.buffer)?, 0);
        Ok(())
    }

    #[test]
    fn modal_cycle_query_presentation_is_consistent_across_evaluation_apis() -> Result<()> {
        let Some(provider) = test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred p().
                p() :- possible p().
                ?- p().
            "#,
        )?;

        let direct = program.evaluate(provider.clone(), HashMap::new())?;
        assert_empty_modal_cycle_query_result(provider.as_ref(), &direct)?;

        let relation_store = program.create_relation_store(provider.clone())?;
        let (from_store, cached_store) = program.evaluate_with_relation_store_and_cache(
            provider.clone(),
            &relation_store,
            false,
        )?;
        assert_empty_modal_cycle_query_result(provider.as_ref(), &from_store)?;

        let cached = program.evaluate_cached_relation_store(provider.clone(), &cached_store)?;
        assert_empty_modal_cycle_query_result(provider.as_ref(), &cached)?;

        let mut runtime =
            program.create_session_runtime(provider.clone(), &relation_store, false)?;
        let (from_session, _) =
            program.evaluate_with_session_runtime(provider.clone(), &mut runtime)?;
        assert_empty_modal_cycle_query_result(provider.as_ref(), &from_session)?;
        Ok(())
    }

    #[test]
    fn coalesce_batch_cancels_insert_delete_pairs_on_device() {
        let provider = match test_provider() {
            Some(provider) => provider,
            None => {
                eprintln!("Skipping test: no CUDA device available");
                return;
            }
        };

        let batch = vec![
            (
                "streamed_fact".to_string(),
                RelationDelta::new(Some(test_buffer(&provider, &[7, 8])), None),
            ),
            (
                "streamed_fact".to_string(),
                RelationDelta::new(None, Some(test_buffer(&provider, &[8]))),
            ),
            (
                "streamed_fact".to_string(),
                RelationDelta::new(Some(test_buffer(&provider, &[9])), None),
            ),
        ];

        let program = LogicProgram::compile("pred streamed_fact(u32). ?- streamed_fact(X).")
            .expect("compile streamed relation");
        let report = program
            .prepare_relation_delta_batch(provider.as_ref(), batch, &BTreeSet::new())
            .expect("coalesce relation delta batch");
        let delta = report
            .net_deltas()
            .get("streamed_fact")
            .expect("coalesced relation");
        let insert = delta.insert.as_ref().expect("coalesced insert");
        assert_eq!(read_u32(&provider, insert), vec![7, 9]);
        assert!(delta.delete.as_ref().map(|b| b.is_empty()).unwrap_or(true));
        assert_eq!(report.report_seed.input_delta_count, 3);
        assert_eq!(report.report_seed.changed_relations, 1);
        assert_eq!(report.report_seed.coalesced_insert_rows, 2);
        assert_eq!(report.report_seed.coalesced_delete_rows, 0);
        assert_eq!(report.report_seed.canceled_rows, 1);
    }

    #[test]
    fn relation_delta_batch_updates_runtime_store_and_reports_coalesced_counts() -> Result<()> {
        let Some(provider) = test_provider() else {
            eprintln!("Skipping test: no CUDA device available");
            return Ok(());
        };

        let source = r#"
            pred streamed_fact(u32).
            pred out(u32).

            out(X) :- streamed_fact(X).

            ?- out(X).
        "#;
        let program = LogicProgram::compile(source)?;
        let mut coalesced_store = program.create_relation_store(provider.clone())?;
        let mut coalesced_cache = None;

        provider.reset_host_transfer_stats();
        provider.reset_d2h_transfer_count();
        let report = program.apply_relation_delta_batch(
            provider.clone(),
            &mut coalesced_store,
            &mut coalesced_cache,
            vec![
                (
                    "streamed_fact".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[1, 2, 3])), None),
                ),
                (
                    "streamed_fact".to_string(),
                    RelationDelta::new(None, Some(test_buffer(&provider, &[2]))),
                ),
                (
                    "streamed_fact".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[4])), None),
                ),
            ],
        )?;
        let transfer_stats = provider.host_transfer_stats();

        assert_eq!(report.input_delta_count, 3);
        assert_eq!(report.changed_relations, 1);
        assert_eq!(report.insert_rows, 3);
        assert_eq!(report.delete_rows, 0);
        assert_eq!(report.coalesced_insert_rows, 3);
        assert_eq!(report.coalesced_delete_rows, 0);
        assert_eq!(report.canceled_rows, 1);
        assert_eq!(transfer_stats.dtoh_bytes, 0);
        assert_eq!(transfer_stats.dtoh_calls, 0);
        assert_eq!(provider.d2h_transfer_count(), 0);

        let coalesced = program.evaluate_cached_relation_store(
            provider.clone(),
            coalesced_cache
                .as_ref()
                .expect("cached store after delta batch"),
        )?;
        let coalesced_rows = sorted_query_rows(&provider, &coalesced);

        let mut sequential_store = program.create_relation_store(provider.clone())?;
        let mut sequential_cache = None;
        for delta in [
            RelationDelta::new(Some(test_buffer(&provider, &[1, 2, 3])), None),
            RelationDelta::new(None, Some(test_buffer(&provider, &[2]))),
            RelationDelta::new(Some(test_buffer(&provider, &[4])), None),
        ] {
            program.apply_relation_deltas(
                provider.clone(),
                &mut sequential_store,
                &mut sequential_cache,
                HashMap::from([("streamed_fact".to_string(), delta)]),
            )?;
        }
        let sequential = program.evaluate_cached_relation_store(
            provider.clone(),
            sequential_cache
                .as_ref()
                .expect("cached store after sequential deltas"),
        )?;
        let sequential_rows = sorted_query_rows(&provider, &sequential);

        let mut replacement_store = program.create_relation_store(provider.clone())?;
        replacement_store.put("streamed_fact", test_buffer(&provider, &[1, 3, 4]));
        let replacement =
            program.evaluate_with_relation_store(provider.clone(), &replacement_store, false)?;
        let replacement_rows = sorted_query_rows(&provider, &replacement);

        assert_eq!(coalesced_rows, vec![1, 3, 4]);
        assert_eq!(coalesced_rows, sequential_rows);
        assert_eq!(coalesced_rows, replacement_rows);
        Ok(())
    }
}

#[cfg(test)]
mod relation_delta_preparation_tests {
    use super::*;
    use std::sync::Arc;

    use xlog_core::{MemoryBudget, ScalarType};

    fn test_provider_with_budget(limit: u64) -> Option<Arc<CudaKernelProvider>> {
        let provider = (|| -> Result<Arc<CudaKernelProvider>> {
            Ok(Arc::new(
                xlog_cuda::CudaProviderBuilder::new(0, MemoryBudget::with_limit(limit)).build()?,
            ))
        })();

        match provider {
            Ok(provider) => Some(provider),
            Err(error) if std::env::var("XLOG_REQUIRE_CUDA").as_deref() == Ok("1") => {
                panic!(
                    "XLOG_REQUIRE_CUDA=1 but CUDA provider construction failed: {}",
                    error
                )
            }
            Err(error) => {
                eprintln!("Skipping test: no CUDA device available ({error})");
                None
            }
        }
    }

    fn test_provider() -> Option<Arc<CudaKernelProvider>> {
        test_provider_with_budget(1024 * 1024 * 1024)
    }

    fn test_buffer(provider: &CudaKernelProvider, rows: &[u32]) -> CudaBuffer {
        let schema = Schema::new(vec![("id".to_string(), ScalarType::U32)]);
        let bytes: Vec<u8> = rows.iter().flat_map(|value| value.to_le_bytes()).collect();
        let mut column = provider.memory().alloc::<u8>(bytes.len()).expect("alloc");
        provider
            .device()
            .inner()
            .htod_sync_copy_into(&bytes, &mut column)
            .expect("upload rows");
        let mut device_row_count = provider.memory().alloc::<u32>(1).expect("alloc rows");
        provider
            .device()
            .inner()
            .htod_sync_copy_into(&[rows.len() as u32], &mut device_row_count)
            .expect("upload row count");
        CudaBuffer::from_columns(
            vec![column.into()],
            rows.len() as u64,
            device_row_count,
            schema,
        )
    }

    fn sorted_u32(provider: &CudaKernelProvider, buffer: &CudaBuffer) -> Vec<u32> {
        let mut rows = provider
            .download_column::<u32>(buffer, 0)
            .expect("download rows");
        rows.sort_unstable();
        rows
    }

    fn insert_rows(
        provider: &CudaKernelProvider,
        prepared: &PreparedRelationDeltaBatch,
        relation: &str,
    ) -> Vec<u32> {
        let delta = prepared
            .net_deltas()
            .get(relation)
            .expect("prepared relation delta");
        sorted_u32(
            provider,
            delta.insert.as_ref().expect("prepared net insert buffer"),
        )
    }

    fn cancellation_batch(provider: &CudaKernelProvider) -> Vec<(String, RelationDelta)> {
        vec![
            (
                "fact".to_string(),
                RelationDelta::new(Some(test_buffer(provider, &[5])), None),
            ),
            (
                "fact".to_string(),
                RelationDelta::new(None, Some(test_buffer(provider, &[5]))),
            ),
            (
                "fact".to_string(),
                RelationDelta::new(Some(test_buffer(provider, &[6])), None),
            ),
        ]
    }

    fn report_counts(report: &LogicDeltaReport) -> (usize, usize, u64, u64, u64) {
        (
            report.input_delta_count,
            report.changed_relations,
            report.coalesced_insert_rows,
            report.coalesced_delete_rows,
            report.canceled_rows,
        )
    }

    #[test]
    fn prepared_batch_exposes_net_deltas_and_ordered_cancellation_buffers() -> Result<()> {
        let Some(provider) = test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile("pred fact(u32).")?;

        let prepared = program.prepare_relation_delta_batch(
            provider.as_ref(),
            vec![
                (
                    "fact".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[1, 2])), None),
                ),
                (
                    "fact".to_string(),
                    RelationDelta::new(None, Some(test_buffer(&provider, &[2]))),
                ),
                (
                    "fact".to_string(),
                    RelationDelta::new(None, Some(test_buffer(&provider, &[3]))),
                ),
                (
                    "fact".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[3, 4])), None),
                ),
            ],
            &BTreeSet::from(["fact".to_string()]),
        )?;

        assert_eq!(insert_rows(&provider, &prepared, "fact"), vec![1, 4]);
        let cancellations = prepared
            .cancellations()
            .get("fact")
            .expect("fact cancellation trace");
        assert_eq!(cancellations.len(), 2);
        assert_eq!(cancellations[0].update_index(), 1);
        assert_eq!(
            cancellations[0].incoming_direction(),
            RelationDeltaDirection::Delete
        );
        assert_eq!(sorted_u32(&provider, cancellations[0].tuples()), vec![2]);
        assert_eq!(cancellations[1].update_index(), 3);
        assert_eq!(
            cancellations[1].incoming_direction(),
            RelationDeltaDirection::Insert
        );
        assert_eq!(sorted_u32(&provider, cancellations[1].tuples()), vec![3]);
        Ok(())
    }

    #[test]
    fn cancellation_trace_distinguishes_canceled_and_surviving_insert_occurrences() -> Result<()> {
        let Some(provider) = test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile("pred fact(u32).")?;

        let insert_delete_insert = program.prepare_relation_delta_batch(
            provider.as_ref(),
            vec![
                (
                    "fact".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[7])), None),
                ),
                (
                    "fact".to_string(),
                    RelationDelta::new(None, Some(test_buffer(&provider, &[7]))),
                ),
                (
                    "fact".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[7])), None),
                ),
            ],
            &BTreeSet::from(["fact".to_string()]),
        )?;
        assert_eq!(
            insert_rows(&provider, &insert_delete_insert, "fact"),
            vec![7]
        );
        let first_trace = insert_delete_insert
            .cancellations()
            .get("fact")
            .expect("first cancellation trace");
        assert_eq!(first_trace.len(), 1);
        assert_eq!(first_trace[0].update_index(), 1);
        assert_eq!(
            first_trace[0].incoming_direction(),
            RelationDeltaDirection::Delete
        );
        assert_eq!(sorted_u32(&provider, first_trace[0].tuples()), vec![7]);

        let delete_insert_insert = program.prepare_relation_delta_batch(
            provider.as_ref(),
            vec![
                (
                    "fact".to_string(),
                    RelationDelta::new(None, Some(test_buffer(&provider, &[7]))),
                ),
                (
                    "fact".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[7])), None),
                ),
                (
                    "fact".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[7])), None),
                ),
            ],
            &BTreeSet::from(["fact".to_string()]),
        )?;
        assert_eq!(
            insert_rows(&provider, &delete_insert_insert, "fact"),
            vec![7]
        );
        let second_trace = delete_insert_insert
            .cancellations()
            .get("fact")
            .expect("second cancellation trace");
        assert_eq!(second_trace.len(), 1);
        assert_eq!(second_trace[0].update_index(), 1);
        assert_eq!(
            second_trace[0].incoming_direction(),
            RelationDeltaDirection::Insert
        );
        assert_eq!(sorted_u32(&provider, second_trace[0].tuples()), vec![7]);
        Ok(())
    }

    #[test]
    fn padded_difference_counts_reach_staged_and_in_place_delta_reports() -> Result<()> {
        let Some(provider) = test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile("pred fact(u32).")?;
        let mut store = program.create_relation_store(provider.clone())?;
        store.put("fact", test_buffer(&provider, &[1, 2]));
        let mut runtime = program.create_session_runtime(provider.clone(), &store, false)?;

        let make_delta = || -> Result<HashMap<String, RelationDelta>> {
            let difference = |rows: &[u32], removed| {
                provider.diff_full_row(
                    &test_buffer(&provider, rows),
                    &test_buffer(&provider, &[removed]),
                )
            };
            let insert = difference(&[3, 4, 5], 4)?;
            let delete = difference(&[1, 2], 2)?;
            assert_eq!((insert.num_rows(), delete.num_rows()), (3, 2));
            assert_eq!(
                (insert.cached_row_count(), delete.cached_row_count()),
                (None, None)
            );
            Ok(HashMap::from([(
                "fact".to_string(),
                RelationDelta::new(Some(insert), Some(delete)),
            )]))
        };
        let in_place = program.apply_relation_deltas_in_place_session_runtime(
            &provider,
            &mut runtime,
            make_delta()?,
        )?;
        let mut cache = None;
        let mut staged_runtime = None;
        let staged = program
            .prepare_relation_deltas_commit_with_session_runtime(
                provider.clone(),
                &mut store,
                &mut cache,
                &mut staged_runtime,
                make_delta()?,
            )?
            .commit();
        for report in [in_place, staged] {
            assert_eq!((report.insert_rows, report.delete_rows), (2, 1));
            assert_eq!(report_counts(&report), (1, 1, 2, 1, 0));
        }
        for relations in [&store, runtime.materialized_store()] {
            assert_eq!(
                sorted_u32(&provider, relations.get("fact").unwrap()),
                vec![2, 3, 5]
            );
        }
        Ok(())
    }

    #[test]
    fn coalesced_replacements_preserve_derived_rows_on_rollback_and_restore() -> Result<()> {
        let Some(provider) = test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred fact(u32).
                pred forbidden(u32).
                pred out(u32).
                forbidden(7).
                out(X) :- fact(X).
                :- out(X), forbidden(X).
                ?- out(X).
            "#,
        )?;
        let mut store = program.create_relation_store(provider.clone())?;
        let mut cache = None;
        let mut runtime = None;
        let batch = |insert: &[u32], delete: &[u32]| {
            vec![(
                "fact".to_owned(),
                RelationDelta::new(
                    Some(test_buffer(&provider, insert)),
                    (!delete.is_empty()).then(|| test_buffer(&provider, delete)),
                ),
            )]
        };
        program.apply_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut store,
            &mut cache,
            &mut runtime,
            batch(&[1, 2], &[]),
        )?;
        let initial_version = store.version("fact");
        {
            let prepared = program.prepare_relation_delta_batch(
                &provider,
                batch(&[3, 4, 9], &[1, 2, 9]),
                &BTreeSet::from(["fact".to_owned()]),
            )?;
            let trace = &prepared.cancellations()["fact"];
            assert_eq!(trace.len(), 1);
            assert_eq!(sorted_u32(&provider, trace[0].tuples()), vec![9]);
            let staged = program.prepare_relation_delta_commit_with_session_runtime(
                provider.clone(),
                &mut store,
                &mut cache,
                &mut runtime,
                prepared,
            )?;
            assert_eq!(
                sorted_u32(
                    &provider,
                    staged.prospective_derived_store().get("out").unwrap()
                ),
                vec![3, 4]
            );
        }
        assert_eq!(store.version("fact"), initial_version);
        assert_eq!(
            sorted_u32(&provider, store.get("fact").unwrap()),
            vec![1, 2]
        );

        for (insert, delete) in [([3, 4], [1, 2]), ([7, 8], [3, 4]), ([1, 2], [3, 4])] {
            let version = store.version("fact");
            let result = program.apply_relation_delta_batch_with_session_runtime(
                provider.clone(),
                &mut store,
                &mut cache,
                &mut runtime,
                batch(&insert, &delete),
            );
            if insert.contains(&7) {
                let Err(error) = result else {
                    panic!("forbidden derived row was accepted")
                };
                assert!(error.constraint_violation_details().is_some());
                assert_eq!(store.version("fact"), version);
                assert_eq!(sorted_u32(&provider, store.get("fact").unwrap()), delete);
                continue;
            }
            result?;
            assert_eq!(sorted_u32(&provider, store.get("fact").unwrap()), insert);
            let derived = cache.as_ref().unwrap().as_relation_store();
            assert_eq!(sorted_u32(&provider, derived.get("out").unwrap()), insert);
        }
        Ok(())
    }

    #[test]
    fn raw_combined_delta_preserves_delete_then_insert_while_batch_cancels() -> Result<()> {
        let Some(provider) = test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile("pred fact(u32).")?;

        let mut raw_store = program.create_relation_store(provider.clone())?;
        raw_store.put("fact", test_buffer(&provider, &[7]));
        let mut raw_cache = None;
        let mut raw_runtime = None;
        let mut raw_delta = HashMap::new();
        raw_delta.insert(
            "fact".to_string(),
            RelationDelta::new(
                Some(test_buffer(&provider, &[7])),
                Some(test_buffer(&provider, &[7])),
            ),
        );

        let raw_commit = program.prepare_relation_deltas_commit_with_session_runtime(
            provider.clone(),
            &mut raw_store,
            &mut raw_cache,
            &mut raw_runtime,
            raw_delta,
        )?;
        let raw_report = raw_commit.commit();
        assert_eq!(
            sorted_u32(&provider, raw_store.get("fact").unwrap()),
            vec![7]
        );
        assert_eq!(raw_report.insert_rows, 1);
        assert_eq!(raw_report.delete_rows, 1);
        assert_eq!(raw_report.canceled_rows, 0);
        assert_eq!(raw_report.changed_relations, 1);

        let mut batch_store = program.create_relation_store(provider.clone())?;
        batch_store.put("fact", test_buffer(&provider, &[7]));
        let before_batch_version = batch_store.version("fact");
        let mut batch_cache = None;
        let mut batch_runtime = None;
        let batch = program.prepare_relation_delta_batch(
            provider.as_ref(),
            vec![
                (
                    "fact".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[7])), None),
                ),
                (
                    "fact".to_string(),
                    RelationDelta::new(None, Some(test_buffer(&provider, &[7]))),
                ),
            ],
            &BTreeSet::from(["fact".to_string()]),
        )?;
        let batch_commit = program.prepare_relation_delta_commit_with_session_runtime(
            provider.clone(),
            &mut batch_store,
            &mut batch_cache,
            &mut batch_runtime,
            batch,
        )?;
        let batch_report = batch_commit.commit();
        assert_eq!(batch_store.version("fact"), before_batch_version);
        assert_eq!(
            sorted_u32(&provider, batch_store.get("fact").unwrap()),
            vec![7]
        );
        assert_eq!(batch_report.insert_rows, 0);
        assert_eq!(batch_report.delete_rows, 0);
        assert_eq!(batch_report.canceled_rows, 1);
        assert_eq!(batch_report.changed_relations, 0);
        Ok(())
    }

    #[test]
    fn cancellation_capture_is_scoped_to_selected_relations() -> Result<()> {
        let Some(provider) = test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred evidenced(u32).
                pred positional(u32).
            "#,
        )?;
        let prepared = program.prepare_relation_delta_batch(
            provider.as_ref(),
            vec![
                (
                    "evidenced".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[1])), None),
                ),
                (
                    "positional".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[2])), None),
                ),
                (
                    "evidenced".to_string(),
                    RelationDelta::new(None, Some(test_buffer(&provider, &[1]))),
                ),
                (
                    "positional".to_string(),
                    RelationDelta::new(None, Some(test_buffer(&provider, &[2]))),
                ),
                (
                    "evidenced".to_string(),
                    RelationDelta::new(None, Some(test_buffer(&provider, &[3]))),
                ),
                (
                    "evidenced".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[3])), None),
                ),
            ],
            &BTreeSet::from(["evidenced".to_string()]),
        )?;

        assert_eq!(
            prepared
                .cancellations()
                .keys()
                .map(String::as_str)
                .collect::<BTreeSet<_>>(),
            BTreeSet::from(["evidenced"])
        );
        let evidenced = prepared
            .cancellations()
            .get("evidenced")
            .expect("selected relation cancellation trace");
        assert_eq!(
            evidenced
                .iter()
                .map(RelationDeltaCancellation::update_index)
                .collect::<Vec<_>>(),
            vec![2, 5]
        );
        assert_eq!(prepared.report_seed.canceled_rows, 3);
        Ok(())
    }

    #[test]
    fn disabled_cancellation_capture_preserves_net_data_and_stats_without_trace_work() -> Result<()>
    {
        let Some(provider) = test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred fact(u32).
                pred out(u32).
                out(X) :- fact(X).
                ?- out(X).
            "#,
        )?;
        let mut uncaptured_store = program.create_relation_store(provider.clone())?;
        let mut uncaptured_cache = None;
        let mut uncaptured_runtime = None;
        let mut captured_store = program.create_relation_store(provider.clone())?;
        let mut captured_cache = None;
        let mut captured_runtime = None;

        let uncaptured_batch = cancellation_batch(&provider);
        provider.memory().reset_alloc_count();
        let uncaptured = program.prepare_relation_delta_batch(
            provider.as_ref(),
            uncaptured_batch,
            &BTreeSet::new(),
        )?;
        let uncaptured_allocations = provider.memory().alloc_count();
        assert!(uncaptured.cancellations().is_empty());
        assert_eq!(insert_rows(&provider, &uncaptured, "fact"), vec![6]);
        let uncaptured_commit = program.prepare_relation_delta_commit_with_session_runtime(
            provider.clone(),
            &mut uncaptured_store,
            &mut uncaptured_cache,
            &mut uncaptured_runtime,
            uncaptured,
        )?;
        let uncaptured_report = uncaptured_commit.commit();

        let captured_batch = cancellation_batch(&provider);
        provider.memory().reset_alloc_count();
        let captured = program.prepare_relation_delta_batch(
            provider.as_ref(),
            captured_batch,
            &BTreeSet::from(["fact".to_string()]),
        )?;
        let captured_allocations = provider.memory().alloc_count();
        assert_eq!(insert_rows(&provider, &captured, "fact"), vec![6]);
        assert_eq!(
            captured
                .cancellations()
                .get("fact")
                .expect("captured cancellation")
                .len(),
            1
        );
        assert!(
            captured_allocations > uncaptured_allocations,
            "capturing cancellation tuples should add device allocation requests in this fixture: captured={captured_allocations}, uncaptured={uncaptured_allocations}"
        );
        let captured_commit = program.prepare_relation_delta_commit_with_session_runtime(
            provider.clone(),
            &mut captured_store,
            &mut captured_cache,
            &mut captured_runtime,
            captured,
        )?;
        let captured_report = captured_commit.commit();

        assert_eq!(
            report_counts(&uncaptured_report),
            report_counts(&captured_report)
        );
        assert_eq!(report_counts(&uncaptured_report), (3, 1, 1, 0, 1));
        assert_eq!(
            sorted_u32(
                &provider,
                uncaptured_store.get("fact").expect("uncaptured base fact")
            ),
            vec![6]
        );
        assert_eq!(
            sorted_u32(
                &provider,
                captured_store.get("fact").expect("captured base fact")
            ),
            vec![6]
        );
        Ok(())
    }

    #[test]
    fn retained_preparation_failure_discards_mutated_runtime_without_base_puts() -> Result<()> {
        let Some(provider) = test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred safe(u32).
                pred forbidden(u32).
                pred out(u32).
                out(X) :- safe(X).
                :- forbidden(X).
                ?- out(X).
            "#,
        )?;
        let mut base_store = program.create_relation_store(provider.clone())?;
        let safe_version = base_store.version("safe").expect("safe version");
        let forbidden_version = base_store.version("forbidden").expect("forbidden version");
        let mut runtime =
            Some(program.create_session_runtime(provider.clone(), &base_store, false)?);
        let (_, initial_cache) = program.evaluate_with_session_runtime(
            provider.clone(),
            runtime.as_mut().expect("initial runtime"),
        )?;
        let mut cache = Some(initial_cache);
        let prepared = program.prepare_relation_delta_batch(
            provider.as_ref(),
            vec![
                (
                    "safe".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[1])), None),
                ),
                (
                    "forbidden".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[9])), None),
                ),
            ],
            &BTreeSet::new(),
        )?;

        let error = match program.prepare_relation_delta_commit_with_session_runtime(
            provider.clone(),
            &mut base_store,
            &mut cache,
            &mut runtime,
            prepared,
        ) {
            Ok(_) => panic!("constraint-violating preparation must fail"),
            Err(error) => error,
        };

        assert!(
            error.to_string().contains("Constraint 0 violated"),
            "unexpected preparation error: {error}"
        );
        assert!(cache.is_none(), "failed preparation must discard cache");
        assert!(runtime.is_none(), "failed preparation must discard runtime");
        assert_eq!(base_store.version("safe"), Some(safe_version));
        assert_eq!(base_store.version("forbidden"), Some(forbidden_version));
        assert_eq!(base_store.get("safe").expect("safe base").num_rows(), 0);
        assert_eq!(
            base_store
                .get("forbidden")
                .expect("forbidden base")
                .num_rows(),
            0
        );
        Ok(())
    }

    #[test]
    fn successful_preparation_binds_and_stages_all_state_until_infallible_commit() -> Result<()> {
        let Some(provider) = test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred left_input(u32).
                pred right_input(u32).
                pred out(u32).
                out(X) :- left_input(X).
                out(X) :- right_input(X).
                ?- out(X).
            "#,
        )?;
        let mut base_store = program.create_relation_store(provider.clone())?;
        let left_version = base_store
            .version("left_input")
            .expect("left input version");
        let right_version = base_store
            .version("right_input")
            .expect("right input version");
        let mut runtime =
            Some(program.create_session_runtime(provider.clone(), &base_store, false)?);
        let (_, initial_cache) = program.evaluate_with_session_runtime(
            provider.clone(),
            runtime.as_mut().expect("initial runtime"),
        )?;
        let mut cache = Some(initial_cache);
        let authoritative_store_pointer = &mut base_store as *mut RelationStore;
        let cache_slot_pointer = &mut cache as *mut Option<LogicMaterializedStore>;
        let runtime_slot_pointer = &mut runtime as *mut Option<LogicSessionRuntime>;
        let prepared = program.prepare_relation_delta_batch(
            provider.as_ref(),
            vec![
                (
                    "left_input".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[1])), None),
                ),
                (
                    "right_input".to_string(),
                    RelationDelta::new(Some(test_buffer(&provider, &[2])), None),
                ),
            ],
            &BTreeSet::new(),
        )?;

        let commit = program.prepare_relation_delta_commit_with_session_runtime(
            provider.clone(),
            &mut base_store,
            &mut cache,
            &mut runtime,
            prepared,
        )?;

        assert!(
            std::ptr::eq(
                &*commit.authoritative_relation_store,
                authoritative_store_pointer
            ),
            "prepared commit must remain bound to its authoritative store"
        );
        assert!(
            std::ptr::eq(&*commit.cached_store_slot, cache_slot_pointer),
            "prepared commit must remain bound to its cache slot"
        );
        assert!(
            std::ptr::eq(&*commit.session_runtime_slot, runtime_slot_pointer),
            "prepared commit must remain bound to its runtime slot"
        );
        assert!(
            commit.cached_store_slot.is_none(),
            "prepared cache must be transaction-owned"
        );
        assert!(
            commit.session_runtime_slot.is_none(),
            "prepared runtime must be transaction-owned"
        );
        assert_eq!(
            commit.authoritative_relation_store.version("left_input"),
            Some(left_version)
        );
        assert_eq!(
            commit.authoritative_relation_store.version("right_input"),
            Some(right_version)
        );
        assert_eq!(
            commit
                .authoritative_relation_store
                .get("left_input")
                .expect("left input base")
                .num_rows(),
            0
        );
        assert_eq!(
            commit
                .authoritative_relation_store
                .get("right_input")
                .expect("right input base")
                .num_rows(),
            0
        );
        assert_eq!(commit.staged_base_updates.len(), 2);
        assert!(commit.prospective_cached_store.is_some());
        assert!(commit.prospective_session_runtime.is_some());

        let prospective_store = commit.prospective_derived_store();
        assert_eq!(
            sorted_u32(
                &provider,
                prospective_store
                    .get("left_input")
                    .expect("prospective left input")
            ),
            vec![1]
        );
        assert_eq!(
            sorted_u32(
                &provider,
                prospective_store
                    .get("right_input")
                    .expect("prospective right input")
            ),
            vec![2]
        );

        provider.memory().reset_alloc_count();
        let report = commit.commit();
        assert_eq!(
            provider.memory().alloc_count(),
            0,
            "commit must issue zero GPU allocation requests because preparation already staged every buffer"
        );

        assert_eq!(base_store.version("left_input"), Some(left_version + 1));
        assert_eq!(base_store.version("right_input"), Some(right_version + 1));
        assert_eq!(
            sorted_u32(
                &provider,
                base_store.get("left_input").expect("committed left input")
            ),
            vec![1]
        );
        assert_eq!(
            sorted_u32(
                &provider,
                base_store
                    .get("right_input")
                    .expect("committed right input")
            ),
            vec![2]
        );
        let result = program.evaluate_cached_relation_store(
            provider.clone(),
            cache.as_ref().expect("committed cache"),
        )?;
        assert_eq!(sorted_u32(&provider, &result.queries[0].buffer), vec![1, 2]);
        assert!(runtime.is_some(), "commit must install the runtime");
        assert_eq!(report_counts(&report), (2, 2, 2, 0, 0));
        Ok(())
    }

    #[test]
    fn prospective_base_snapshot_recomputes_deletion_without_stale_derived_rows() -> Result<()> {
        let Some(provider) = test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred fact(u32).
                pred out(u32).
                out(X) :- fact(X).
                ?- out(X).
            "#,
        )?;
        let mut base_store = program.create_relation_store(provider.clone())?;
        base_store.put("fact", test_buffer(&provider, &[1, 2]));
        let mut runtime =
            Some(program.create_session_runtime(provider.clone(), &base_store, false)?);
        let (_, initial_cache) = program.evaluate_with_session_runtime(
            provider.clone(),
            runtime.as_mut().expect("initial runtime"),
        )?;
        let mut cache = Some(initial_cache);
        drop(base_store.remove("fact").expect("authoritative fact"));

        let prepared = program.prepare_relation_delta_batch(
            provider.as_ref(),
            vec![(
                "fact".to_string(),
                RelationDelta::new(None, Some(test_buffer(&provider, &[2]))),
            )],
            &BTreeSet::new(),
        )?;
        let commit = program.prepare_relation_delta_commit_with_session_runtime(
            provider.clone(),
            &mut base_store,
            &mut cache,
            &mut runtime,
            prepared,
        )?;

        let prospective_derived = commit.prospective_derived_store();
        assert_eq!(
            sorted_u32(
                &provider,
                prospective_derived
                    .get("__xlog_query_0")
                    .expect("prospective query")
            ),
            vec![1]
        );

        provider.memory().reset_alloc_count();
        let prospective_base = commit.clone_prospective_base_store()?;
        assert_eq!(
            provider.memory().alloc_count(),
            4,
            "one-column authoritative and staged relations should each be cloned exactly once"
        );
        assert_eq!(
            sorted_u32(
                &provider,
                prospective_base
                    .get("fact")
                    .expect("staged missing base relation")
            ),
            vec![1]
        );
        assert_eq!(
            prospective_base
                .get("out")
                .expect("empty authoritative derived relation")
                .num_rows(),
            0
        );
        let (_, independently_recomputed) = program.evaluate_with_relation_store_and_cache(
            provider.clone(),
            &prospective_base,
            false,
        )?;
        assert!(program.relation_stores_query_equivalent(
            provider.as_ref(),
            independently_recomputed.as_relation_store(),
            prospective_derived,
        )?);

        let mut stale_derived_seed = commit.clone_prospective_base_store()?;
        stale_derived_seed.put("out", test_buffer(&provider, &[1, 2]));
        let (_, stale_seed_recompute) = program.evaluate_with_relation_store_and_cache(
            provider.clone(),
            &stale_derived_seed,
            false,
        )?;
        assert_eq!(
            sorted_u32(
                &provider,
                stale_seed_recompute
                    .as_relation_store()
                    .get("__xlog_query_0")
                    .expect("stale-seeded query")
            ),
            vec![1, 2],
            "seeding full recompute with an intensional head retains the deleted row"
        );
        Ok(())
    }

    #[test]
    fn prospective_base_snapshot_skips_superseded_authoritative_buffer_clone() -> Result<()> {
        let Some(provider) = test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred fact(u32).
                pred out(u32).
                out(X) :- fact(X).
                ?- out(X).
            "#,
        )?;
        let mut base_store = program.create_relation_store(provider.clone())?;
        base_store.put("fact", test_buffer(&provider, &[1, 2]));
        let mut runtime =
            Some(program.create_session_runtime(provider.clone(), &base_store, false)?);
        let (_, initial_cache) = program.evaluate_with_session_runtime(
            provider.clone(),
            runtime.as_mut().expect("initial runtime"),
        )?;
        let mut cache = Some(initial_cache);
        let prepared = program.prepare_relation_delta_batch(
            provider.as_ref(),
            vec![(
                "fact".to_string(),
                RelationDelta::new(None, Some(test_buffer(&provider, &[2]))),
            )],
            &BTreeSet::new(),
        )?;
        let commit = program.prepare_relation_delta_commit_with_session_runtime(
            provider.clone(),
            &mut base_store,
            &mut cache,
            &mut runtime,
            prepared,
        )?;

        provider.memory().reset_alloc_count();
        let prospective_base = commit.clone_prospective_base_store()?;
        assert_eq!(
            provider.memory().alloc_count(),
            4,
            "the empty authoritative head and final staged base must each be cloned once"
        );
        assert_eq!(
            sorted_u32(
                &provider,
                prospective_base.get("fact").expect("prospective fact")
            ),
            vec![1]
        );
        Ok(())
    }

    #[test]
    fn prospective_base_clone_budget_failure_discards_prepared_transaction() -> Result<()> {
        let Some(calibration_provider) = test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred alpha_input(u32).
                pred stable_input(u32).
            "#,
        )?;
        let stable_rows = (10_000..75_536).collect::<Vec<u32>>();

        let mut calibration_store = program.create_relation_store(calibration_provider.clone())?;
        calibration_store.put(
            "stable_input",
            test_buffer(&calibration_provider, &stable_rows),
        );
        let mut calibration_runtime = Some(program.create_session_runtime(
            calibration_provider.clone(),
            &calibration_store,
            false,
        )?);
        let (_, calibration_cache) = program.evaluate_with_session_runtime(
            calibration_provider.clone(),
            calibration_runtime.as_mut().expect("calibration runtime"),
        )?;
        let mut calibration_cache = Some(calibration_cache);
        let calibration_batch = program.prepare_relation_delta_batch(
            calibration_provider.as_ref(),
            vec![(
                "alpha_input".to_string(),
                RelationDelta::new(Some(test_buffer(&calibration_provider, &[1])), None),
            )],
            &BTreeSet::new(),
        )?;
        calibration_provider.memory().reset_peak();
        let calibration_commit = program.prepare_relation_delta_commit_with_session_runtime(
            calibration_provider.clone(),
            &mut calibration_store,
            &mut calibration_cache,
            &mut calibration_runtime,
            calibration_batch,
        )?;
        assert_eq!(calibration_commit.staged_base_updates.len(), 1);
        assert_eq!(calibration_commit.staged_base_updates[0].0, "alpha_input");
        assert_eq!(calibration_commit.staged_base_updates[0].1.num_rows(), 1);
        let preparation_peak = calibration_provider.memory().peak_bytes();
        drop(calibration_commit);
        drop(calibration_store);
        drop(calibration_cache);
        drop(calibration_runtime);
        drop(calibration_provider);

        let tight_budget = preparation_peak
            .checked_add(4096)
            .expect("calibrated preparation budget must fit in u64");
        let tight_provider = test_provider_with_budget(tight_budget)
            .expect("calibrated byte budget must construct a CUDA provider");
        let mut base_store = program.create_relation_store(tight_provider.clone())?;
        base_store.put("stable_input", test_buffer(&tight_provider, &stable_rows));
        let authoritative_gpu_bytes = tight_provider.memory().allocated_bytes();
        let alpha_version = base_store.version("alpha_input").expect("alpha version");
        let stable_version = base_store.version("stable_input").expect("stable version");
        let mut runtime =
            Some(program.create_session_runtime(tight_provider.clone(), &base_store, false)?);
        let (_, initial_cache) = program.evaluate_with_session_runtime(
            tight_provider.clone(),
            runtime.as_mut().expect("initial runtime"),
        )?;
        let mut cache = Some(initial_cache);
        let prepared_batch = program.prepare_relation_delta_batch(
            tight_provider.as_ref(),
            vec![(
                "alpha_input".to_string(),
                RelationDelta::new(Some(test_buffer(&tight_provider, &[1])), None),
            )],
            &BTreeSet::new(),
        )?;
        tight_provider.memory().reset_peak();
        let prepared_commit = program.prepare_relation_delta_commit_with_session_runtime(
            tight_provider.clone(),
            &mut base_store,
            &mut cache,
            &mut runtime,
            prepared_batch,
        )?;
        assert_eq!(prepared_commit.staged_base_updates.len(), 1);
        assert_eq!(prepared_commit.staged_base_updates[0].0, "alpha_input");
        assert_eq!(prepared_commit.staged_base_updates[0].1.num_rows(), 1);
        assert!(
            tight_provider.memory().peak_bytes() <= preparation_peak,
            "identical preparation must fit within the calibrated peak"
        );

        let stable_clone_bytes = u64::try_from(stable_rows.len())
            .expect("stable row count must fit in u64")
            .checked_mul(u64::try_from(std::mem::size_of::<u32>()).expect("u32 width fits in u64"))
            .and_then(|bytes| {
                bytes.checked_add(
                    u64::try_from(std::mem::size_of::<u32>())
                        .expect("device row-count width fits in u64"),
                )
            })
            .expect("stable clone size must fit in u64");
        let staged_column_bytes =
            u64::try_from(std::mem::size_of::<u32>()).expect("staged column width fits in u64");
        let clone_headroom = stable_clone_bytes
            .checked_add(staged_column_bytes - 1)
            .expect("clone headroom must fit in u64");
        let pressure_bytes = tight_provider
            .memory()
            .remaining_bytes()
            .checked_sub(clone_headroom)
            .expect("calibrated provider must have room for the authoritative clone");
        let pressure_len = usize::try_from(pressure_bytes)
            .expect("calibrated pressure allocation must fit in usize");
        let pressure_guard = tight_provider.memory().alloc::<u8>(pressure_len)?;
        let clone_start_bytes = tight_provider.memory().allocated_bytes();
        let expected_current_bytes = clone_start_bytes
            .checked_add(stable_clone_bytes)
            .expect("current bytes before the refused staged clone must fit in u64");
        let expected_required_bytes = expected_current_bytes
            .checked_add(staged_column_bytes)
            .expect("cumulative required bytes must fit in u64");
        assert_eq!(
            expected_required_bytes,
            tight_budget + 1,
            "the calibrated request must exceed the configured budget by exactly one byte"
        );

        let error = match prepared_commit.clone_prospective_base_store() {
            Ok(_) => panic!("one-byte-tight prospective base cloning must fail"),
            Err(error) => error,
        };
        let XlogError::ResourceExhausted {
            context,
            estimated_bytes,
            budget_bytes,
        } = &error
        else {
            panic!("expected GPU resource exhaustion, got {error}");
        };
        assert_eq!(*budget_bytes, tight_budget);
        assert_eq!(*estimated_bytes, expected_required_bytes);
        assert_eq!(
            context,
            &format!(
                "cloning staged prospective base relation 'alpha_input': GPU memory pressure: layer=manager_alloc current_bytes={expected_current_bytes} requested_bytes={staged_column_bytes} required_bytes={expected_required_bytes} required_u64_overflow=false budget_bytes={tight_budget} prior_peak_bytes={expected_current_bytes}"
            ),
            "the authoritative base clone must complete before the staged overlay exhausts memory"
        );
        assert_eq!(
            tight_provider.memory().peak_bytes(),
            expected_current_bytes,
            "the refused request must not enter the admitted allocation high-water mark"
        );
        drop(prepared_commit);

        assert!(cache.is_none(), "failed diagnostic must discard its cache");
        assert!(
            runtime.is_none(),
            "failed diagnostic must discard its retained runtime"
        );
        assert_eq!(
            tight_provider.memory().allocated_bytes(),
            authoritative_gpu_bytes + pressure_bytes,
            "dropping the prepared transaction must release every prospective buffer while preserving external memory pressure"
        );
        drop(pressure_guard);
        assert_eq!(
            tight_provider.memory().allocated_bytes(),
            authoritative_gpu_bytes,
            "releasing the pressure allocation must leave only authoritative data"
        );
        assert_eq!(base_store.version("alpha_input"), Some(alpha_version));
        assert_eq!(base_store.version("stable_input"), Some(stable_version));
        assert_eq!(
            base_store
                .get("alpha_input")
                .expect("authoritative alpha")
                .num_rows(),
            0
        );
        assert_eq!(
            sorted_u32(
                &tight_provider,
                base_store
                    .get("stable_input")
                    .expect("authoritative stable input")
            ),
            stable_rows
        );
        Ok(())
    }

    #[test]
    fn later_snapshot_clone_failure_discards_staged_updates_and_derived_state() -> Result<()> {
        let Some(calibration_provider) = test_provider() else {
            return Ok(());
        };
        let program = LogicProgram::compile(
            r#"
                pred alpha_input(u32).
                pred omega_input(u32).
                pred stable_input(u32).
                pred out(u32).
                out(X) :- alpha_input(X).
                out(X) :- omega_input(X).
                ?- out(X).
            "#,
        )?;
        let alpha_rows = (0..512).collect::<Vec<u32>>();
        let omega_rows = (10_000..10_512).collect::<Vec<u32>>();
        let stable_rows = (20_000..85_536).collect::<Vec<u32>>();

        let mut calibration_store = program.create_relation_store(calibration_provider.clone())?;
        calibration_store.put(
            "stable_input",
            test_buffer(&calibration_provider, &stable_rows),
        );
        let mut calibration_runtime = Some(program.create_session_runtime(
            calibration_provider.clone(),
            &calibration_store,
            false,
        )?);
        let (_, calibration_cache) = program.evaluate_with_session_runtime(
            calibration_provider.clone(),
            calibration_runtime.as_mut().expect("calibration runtime"),
        )?;
        let mut calibration_cache = Some(calibration_cache);
        let calibration_batch = program.prepare_relation_delta_batch(
            calibration_provider.as_ref(),
            vec![
                (
                    "alpha_input".to_string(),
                    RelationDelta::new(Some(test_buffer(&calibration_provider, &alpha_rows)), None),
                ),
                (
                    "omega_input".to_string(),
                    RelationDelta::new(Some(test_buffer(&calibration_provider, &omega_rows)), None),
                ),
            ],
            &BTreeSet::new(),
        )?;
        calibration_provider.memory().reset_peak();
        calibration_provider.memory().reset_alloc_count();
        let calibration_commit = program.prepare_relation_delta_commit_with_session_runtime(
            calibration_provider.clone(),
            &mut calibration_store,
            &mut calibration_cache,
            &mut calibration_runtime,
            calibration_batch,
        )?;
        let successful_peak = calibration_provider.memory().peak_bytes();
        let successful_preparation_allocations = calibration_provider.memory().alloc_count();
        assert!(
            successful_peak >= calibration_provider.memory().allocated_bytes(),
            "the calibrated peak must cover every live staged GPU allocation"
        );
        drop(calibration_commit);
        drop(calibration_store);
        drop(calibration_cache);
        drop(calibration_runtime);
        drop(calibration_provider);

        let tight_budget = successful_peak
            .checked_sub(1)
            .expect("successful preparation must allocate GPU memory");
        let tight_provider = test_provider_with_budget(tight_budget)
            .expect("calibrated budget must still construct a CUDA provider");
        let mut base_store = program.create_relation_store(tight_provider.clone())?;
        base_store.put("stable_input", test_buffer(&tight_provider, &stable_rows));
        let authoritative_gpu_bytes = tight_provider.memory().allocated_bytes();
        let alpha_version = base_store.version("alpha_input").expect("alpha version");
        let omega_version = base_store.version("omega_input").expect("omega version");
        let stable_version = base_store.version("stable_input").expect("stable version");
        let mut runtime =
            Some(program.create_session_runtime(tight_provider.clone(), &base_store, false)?);
        let (_, initial_cache) = program.evaluate_with_session_runtime(
            tight_provider.clone(),
            runtime.as_mut().expect("initial runtime"),
        )?;
        let mut cache = Some(initial_cache);
        let prepared = program.prepare_relation_delta_batch(
            tight_provider.as_ref(),
            vec![
                (
                    "alpha_input".to_string(),
                    RelationDelta::new(Some(test_buffer(&tight_provider, &alpha_rows)), None),
                ),
                (
                    "omega_input".to_string(),
                    RelationDelta::new(Some(test_buffer(&tight_provider, &omega_rows)), None),
                ),
            ],
            &BTreeSet::new(),
        )?;

        tight_provider.memory().reset_alloc_count();
        let final_row_count_clone_bytes =
            u64::try_from(std::mem::size_of::<u32>()).expect("device row-count width fits in u64");
        let expected_current_bytes = tight_budget
            .checked_sub(final_row_count_clone_bytes - 1)
            .expect("one-byte-tight budget must cover earlier snapshot clones");
        let expected_required_bytes = expected_current_bytes
            .checked_add(final_row_count_clone_bytes)
            .expect("cumulative required bytes must fit in u64");
        assert_eq!(
            expected_required_bytes,
            tight_budget + 1,
            "the calibrated final clone must exceed the configured budget by exactly one byte"
        );
        let error = match program.prepare_relation_delta_commit_with_session_runtime(
            tight_provider.clone(),
            &mut base_store,
            &mut cache,
            &mut runtime,
            prepared,
        ) {
            Ok(_) => panic!("one-byte-tight preparation must fail during the final clone"),
            Err(error) => error,
        };
        let XlogError::ResourceExhausted {
            context,
            estimated_bytes,
            budget_bytes,
        } = &error
        else {
            panic!("expected GPU resource exhaustion, got {error}");
        };
        assert_eq!(*budget_bytes, tight_budget);
        assert_eq!(*estimated_bytes, expected_required_bytes);
        assert_eq!(
            context,
            &format!(
                "cloning prospective relation snapshot 'stable_input': GPU memory pressure: layer=manager_alloc current_bytes={expected_current_bytes} requested_bytes={final_row_count_clone_bytes} required_bytes={expected_required_bytes} required_u64_overflow=false budget_bytes={tight_budget} prior_peak_bytes={expected_current_bytes}"
            )
        );
        assert_eq!(
            tight_provider.memory().peak_bytes(),
            expected_current_bytes,
            "the refused final clone must leave the high-water mark at the last admitted allocation"
        );
        let failed_preparation_allocations = tight_provider.memory().alloc_count();
        assert!(
            successful_preparation_allocations > 4,
            "calibration must include both staged-base and snapshot clones"
        );
        assert_eq!(
            failed_preparation_allocations,
            successful_preparation_allocations,
            "the one-byte-tight run must reach the final calibrated clone allocation after every earlier staged clone succeeds"
        );
        assert!(cache.is_none(), "failed preparation must discard its cache");
        assert!(
            runtime.is_none(),
            "failed preparation must discard its runtime"
        );
        assert_eq!(
            tight_provider.memory().allocated_bytes(),
            authoritative_gpu_bytes,
            "failed preparation must release every transaction-owned GPU allocation"
        );
        assert_eq!(base_store.version("alpha_input"), Some(alpha_version));
        assert_eq!(base_store.version("omega_input"), Some(omega_version));
        assert_eq!(base_store.version("stable_input"), Some(stable_version));
        assert_eq!(
            base_store
                .get("alpha_input")
                .expect("authoritative alpha")
                .num_rows(),
            0
        );
        assert_eq!(
            base_store
                .get("omega_input")
                .expect("authoritative omega")
                .num_rows(),
            0
        );
        assert_eq!(
            sorted_u32(
                &tight_provider,
                base_store
                    .get("stable_input")
                    .expect("authoritative stable input")
            ),
            stable_rows
        );
        Ok(())
    }

    #[test]
    fn hybrid_edb_idb_predicates_preserve_base_facts_across_dred_and_recompute() -> Result<()> {
        let Some(provider) = test_provider() else {
            return Ok(());
        };

        // 1) Recursive hybrid EDB+IDB cycle with surviving branch and fork isolation.
        let rec_program = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred edge(u32, u32).
                pred cyc(u32).
                edge(1, 2).
                edge(2, 1).
                edge(3, 1).
                cyc(1).
                cyc(X) :- edge(X, Y), know cyc(Y).
                ?- cyc(X).
            "#,
        )?;
        let edge_schema = rec_program.schema("edge").expect("edge schema").clone();
        let cyc_schema = rec_program.schema("cyc").expect("cyc schema").clone();

        let parent_base = rec_program.create_relation_store(provider.clone())?;
        let (_, parent_mat) = rec_program.evaluate_with_relation_store_and_cache(
            provider.clone(),
            &parent_base,
            false,
        )?;
        assert_eq!(
            sorted_u32(
                &provider,
                parent_mat
                    .as_relation_store()
                    .get("cyc")
                    .expect("parent cyc")
            ),
            vec![1, 2, 3]
        );

        let mut child_base = parent_base.fork_cow()?;
        let mut child_cache = Some(parent_mat.fork_cow()?);
        let mut child_runtime = None;

        let del_edge =
            provider.create_buffer_from_u32_columns(&[&[2], &[1]], edge_schema.clone())?;
        rec_program.apply_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut child_base,
            &mut child_cache,
            &mut child_runtime,
            vec![(
                "edge".to_string(),
                RelationDelta {
                    insert: None,
                    delete: Some(del_edge),
                },
            )],
        )?;
        assert_eq!(
            sorted_u32(
                &provider,
                child_cache
                    .as_ref()
                    .expect("child cache after delete")
                    .as_relation_store()
                    .get("cyc")
                    .expect("child cyc")
            ),
            vec![1, 3],
            "DRed must preserve inline base fact cyc(1) and rederive surviving branch cyc(3)"
        );
        assert_eq!(
            sorted_u32(
                &provider,
                parent_mat
                    .as_relation_store()
                    .get("cyc")
                    .expect("parent cyc")
            ),
            vec![1, 2, 3],
            "parent CoW snapshot must remain unaffected by child retraction"
        );

        // Restoring edge(2, 1) must recover cyc(2).
        let ins_edge = provider.create_buffer_from_u32_columns(&[&[2], &[1]], edge_schema)?;
        rec_program.apply_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut child_base,
            &mut child_cache,
            &mut child_runtime,
            vec![(
                "edge".to_string(),
                RelationDelta {
                    insert: Some(ins_edge),
                    delete: None,
                },
            )],
        )?;
        assert_eq!(
            sorted_u32(
                &provider,
                child_cache
                    .as_ref()
                    .expect("child cache after restore")
                    .as_relation_store()
                    .get("cyc")
                    .expect("child cyc")
            ),
            vec![1, 2, 3]
        );

        // Direct deletion of hybrid base fact cyc(1) must clear cyc and its base store cleanly.
        let del_cyc = provider.create_buffer_from_u32_columns(&[&[1]], cyc_schema)?;
        rec_program.apply_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut child_base,
            &mut child_cache,
            &mut child_runtime,
            vec![(
                "cyc".to_string(),
                RelationDelta {
                    insert: None,
                    delete: Some(del_cyc),
                },
            )],
        )?;
        assert!(
            sorted_u32(
                &provider,
                child_cache
                    .as_ref()
                    .expect("child cache after base delete")
                    .as_relation_store()
                    .get("cyc")
                    .expect("child cyc")
            )
            .is_empty(),
            "deleting sole base seed cyc(1) must remove self-supporting cycle tuples"
        );
        assert!(
            sorted_u32(&provider, child_base.get("cyc").expect("child base cyc")).is_empty(),
            "authoritative base store for hybrid predicate must not retain derived tuples"
        );

        // 2) Non-recursive hybrid EDB+IDB with full upstream deletion (DRed fast path 2).
        let nonrec_program = LogicProgram::compile(
            r#"
                pred a(u32).
                pred b(u32).
                a(1).
                b(10).
                b(X) :- a(X).
                ?- b(X).
            "#,
        )?;
        let a_schema = nonrec_program.schema("a").expect("a schema").clone();
        let mut nr_base = nonrec_program.create_relation_store(provider.clone())?;
        let (_, nr_mat) = nonrec_program.evaluate_with_relation_store_and_cache(
            provider.clone(),
            &nr_base,
            false,
        )?;
        let mut nr_cache = Some(nr_mat);
        let mut nr_runtime = None;
        let del_a = provider.create_buffer_from_u32_columns(&[&[1]], a_schema)?;
        nonrec_program.apply_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut nr_base,
            &mut nr_cache,
            &mut nr_runtime,
            vec![(
                "a".to_string(),
                RelationDelta {
                    insert: None,
                    delete: Some(del_a),
                },
            )],
        )?;
        assert_eq!(
            sorted_u32(
                &provider,
                nr_cache
                    .as_ref()
                    .expect("non-recursive cache")
                    .as_relation_store()
                    .get("b")
                    .expect("b")
            ),
            vec![10]
        );

        // 3) Non-monotone (recompute) hybrid EDB+IDB predicate.
        let nonmono_program = LogicProgram::compile(
            r#"
                pred a(u32).
                pred block(u32).
                pred b(u32).
                a(1).
                b(10).
                b(X) :- a(X), not block(X).
                ?- b(X).
            "#,
        )?;
        let block_schema = nonmono_program
            .schema("block")
            .expect("block schema")
            .clone();
        let mut nm_base = nonmono_program.create_relation_store(provider.clone())?;
        let (_, nm_mat) = nonmono_program.evaluate_with_relation_store_and_cache(
            provider.clone(),
            &nm_base,
            false,
        )?;
        let mut nm_cache = Some(nm_mat);
        let mut nm_runtime = None;
        let ins_block = provider.create_buffer_from_u32_columns(&[&[1]], block_schema)?;
        nonmono_program.apply_relation_delta_batch_with_session_runtime(
            provider.clone(),
            &mut nm_base,
            &mut nm_cache,
            &mut nm_runtime,
            vec![(
                "block".to_string(),
                RelationDelta {
                    insert: Some(ins_block),
                    delete: None,
                },
            )],
        )?;
        assert_eq!(
            sorted_u32(
                &provider,
                nm_cache
                    .as_ref()
                    .expect("non-monotone cache")
                    .as_relation_store()
                    .get("b")
                    .expect("b")
            ),
            vec![10]
        );

        // 4) In-place session runtime path (`create_session_runtime_from_edb` +
        //    `apply_relation_deltas_in_place_session_runtime`) must also retain
        //    hybrid base facts across upstream retractions and direct base deletes.
        let in_place_program = LogicProgram::compile(
            r#"
                pred edge(u32, u32).
                pred cyc(u32).
                cyc(X) :- edge(X, Y), cyc(Y).
                ?- cyc(X).
            "#,
        )?;
        let ip_edge_schema = in_place_program.schema("edge").expect("ip edge").clone();
        let ip_cyc_schema = in_place_program.schema("cyc").expect("ip cyc").clone();
        let mut ip_edb = HashMap::new();
        ip_edb.insert(
            "edge".to_string(),
            provider.create_buffer_from_u32_columns(
                &[&[1, 2, 3], &[2, 1, 1]],
                ip_edge_schema.clone(),
            )?,
        );
        ip_edb.insert(
            "cyc".to_string(),
            provider.create_buffer_from_u32_columns(&[&[1]], ip_cyc_schema.clone())?,
        );
        let mut ip_runtime =
            in_place_program.create_session_runtime_from_edb(provider.clone(), ip_edb, false)?;
        in_place_program.evaluate_in_place_session_runtime(&provider, &mut ip_runtime)?;
        assert_eq!(
            sorted_u32(
                &provider,
                ip_runtime.materialized_store().get("cyc").expect("ip cyc")
            ),
            vec![1, 2, 3]
        );
        // Reloading `edge` to `{(1, 2)}` while preserving hybrid head `cyc` must
        // drop prior derived tuples (`2`, `3`) and re-seed strictly from base `{1}`.
        let mut reload_edges = HashMap::new();
        reload_edges.insert(
            "edge".to_string(),
            provider.create_buffer_from_u32_columns(&[&[1], &[2]], ip_edge_schema.clone())?,
        );
        in_place_program.reload_edb_and_evaluate_session_runtime(
            &provider,
            &mut ip_runtime,
            reload_edges,
            &["cyc"],
        )?;
        assert_eq!(
            sorted_u32(
                &provider,
                ip_runtime
                    .materialized_store()
                    .get("cyc")
                    .expect("ip cyc after reload")
            ),
            vec![1],
            "reload_edb preserving hybrid head must discard stale derived rows and keep base seed"
        );
        // Restore full graph before testing in-place delta retraction and base delete.
        let mut restore_edges = HashMap::new();
        restore_edges.insert(
            "edge".to_string(),
            provider.create_buffer_from_u32_columns(
                &[&[1, 2, 3], &[2, 1, 1]],
                ip_edge_schema.clone(),
            )?,
        );
        in_place_program.reload_edb_and_evaluate_session_runtime(
            &provider,
            &mut ip_runtime,
            restore_edges,
            &["cyc"],
        )?;
        assert_eq!(
            sorted_u32(
                &provider,
                ip_runtime
                    .materialized_store()
                    .get("cyc")
                    .expect("ip cyc after restore reload")
            ),
            vec![1, 2, 3]
        );
        let mut ip_del_edge = HashMap::new();
        ip_del_edge.insert(
            "edge".to_string(),
            RelationDelta {
                insert: None,
                delete: Some(
                    provider.create_buffer_from_u32_columns(&[&[2], &[1]], ip_edge_schema)?,
                ),
            },
        );
        in_place_program.apply_relation_deltas_in_place_session_runtime(
            &provider,
            &mut ip_runtime,
            ip_del_edge,
        )?;
        assert_eq!(
            sorted_u32(
                &provider,
                ip_runtime
                    .materialized_store()
                    .get("cyc")
                    .expect("ip cyc after edge delete")
            ),
            vec![1, 3]
        );
        let mut ip_del_cyc = HashMap::new();
        ip_del_cyc.insert(
            "cyc".to_string(),
            RelationDelta {
                insert: None,
                delete: Some(provider.create_buffer_from_u32_columns(&[&[1]], ip_cyc_schema)?),
            },
        );
        in_place_program.apply_relation_deltas_in_place_session_runtime(
            &provider,
            &mut ip_runtime,
            ip_del_cyc,
        )?;
        assert!(sorted_u32(
            &provider,
            ip_runtime
                .materialized_store()
                .get("cyc")
                .expect("ip cyc after base delete")
        )
        .is_empty());
        Ok(())
    }
}
