//! Stream-ordered assumption queries on a reusable CDCL workspace.

use std::{ffi::c_void, sync::Arc};

use xlog_core::{Result, ScalarType, XlogError};
use xlog_cuda::device_runtime::StreamId;
use xlog_cuda::launch::LaunchRecorder;
use xlog_cuda::memory::{DeviceRead, TrackedCudaSlice};
use xlog_cuda::provider::{sat_kernels, SAT_MODULE};
use xlog_cuda::{
    CudaBuffer, CudaColumn, CudaKernelProvider, DeviceRepr, DeviceSlice, LaunchAsync, LaunchConfig,
};

use super::{
    GpuCdclSolver, GpuCdclWorkspace, SAT_ERR_LEARNED_CLAUSES_OVERFLOW,
    SAT_ERR_LEARNED_LITS_OVERFLOW, SAT_ERR_WATCH_OVERFLOW, SAT_STATUS_BUDGET_EXHAUSTED,
    SAT_STATUS_SAT, SAT_STATUS_TRIMMED, SAT_STATUS_UNSAT,
};
use crate::GpuCnf;

mod batch;
pub use batch::GpuMusBatch;

// The first formula is a by-value kernel argument. A reusable device table
// supplies the remaining formulas and their offsets in the packed workspace.
#[derive(Clone, Copy)]
#[repr(C)]
struct SatInstance {
    clause_offsets: u64,
    clause_lits: u64,
    num_vars: u64,
    num_clauses: u64,
    num_lits: u64,
    vars_before: u64,
    clauses_before: u64,
    var_cap: u32,
    clause_cap: u32,
    lit_cap: u32,
    capacity: u32,
}
const _: () = assert!(size_of::<SatInstance>() == 72 && align_of::<SatInstance>() == 8);

// SAFETY: all fields are fixed-width integers with no padding. Addresses
// belong to retained formula allocations, never to Rust host references.
unsafe impl DeviceRepr for SatInstance {}

impl SatInstance {
    fn new(cnf: &GpuCnf, capacity: u32, vars_before: usize, clauses_before: usize) -> Self {
        Self {
            clause_offsets: *cnf.clause_offsets.device_ptr(),
            clause_lits: *cnf.literals.device_ptr(),
            num_vars: *cnf.num_vars.device_ptr(),
            num_clauses: *cnf.num_clauses.device_ptr(),
            num_lits: *cnf.num_lits.device_ptr(),
            vars_before: vars_before as u64,
            clauses_before: clauses_before as u64,
            var_cap: cnf.var_cap,
            clause_cap: cnf.clause_cap,
            lit_cap: cnf.lit_cap,
            capacity,
        }
    }
}

fn read_formula(rec: &mut LaunchRecorder, cnf: &GpuCnf) {
    rec.read(&cnf.clause_offsets)
        .read(&cnf.literals)
        .read(&cnf.num_vars)
        .read(&cnf.num_clauses)
        .read(&cnf.num_lits);
}

#[repr(C)]
struct SatInputs {
    first: SatInstance,
    remaining: u64,
    assumptions: u64,
    num_assumptions: u64,
    data_rows: u64,
    length_rows: u64,
}
const _: () = assert!(size_of::<SatInputs>() == 112 && align_of::<SatInputs>() == 8);

#[repr(C)]
struct SatLimits {
    minimize: u32,
    max_learned_clauses: u32,
    max_learned_lits: u32,
    restart_base: u32,
    reduce_interval: u32,
    max_conflicts: u32,
}
const _: () = assert!(size_of::<SatLimits>() == 24 && align_of::<SatLimits>() == 4);

#[repr(C)]
struct SatArena {
    assign: u64,
    level: u64,
    reason: u64,
    var_activity: u64,
    var_phase: u64,
    decision_heap: u64,
    decision_heap_pos: u64,
    trail: u64,
    trail_lim: u64,
    seen: u64,
    learnt_tmp: u64,
    proof_vars_tmp: u64,
    proof_reason_tmp: u64,
    watch0_pos: u64,
    watch1_pos: u64,
    watch_head: u64,
    watch_next: u64,
    watch_prev: u64,
    learned_offsets: u64,
    learned_lits: u64,
    learned_deleted: u64,
    learned_lbd: u64,
    learned_activity: u64,
    learned_locked: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<SatArena>() == 200 && align_of::<SatArena>() == 8);

#[repr(C)]
struct SatReport {
    core: u64,
    core_len: u64,
    status: u64,
    error: u64,
    conflicts: u64,
}
const _: () = assert!(size_of::<SatReport>() == 40 && align_of::<SatReport>() == 8);

/// CUDA results in request order. Each row has an independent status, error,
/// conflict count and valid core length. Reuse never mutates prior results.
pub struct GpuDeviceMus {
    /// One i32 per row. See the status constants on this type.
    pub status: TrackedCudaSlice<i32>,
    /// One i32 CDCL error per row. Zero for all search outcomes.
    pub error: TrackedCudaSlice<i32>,
    /// Total conflicts per row across its initial solve and deletion trials.
    pub conflicts: TrackedCudaSlice<u64>,
    /// Signed DIMACS literals in row-major order. Each row has
    /// `core.len() / status.len()` entries. Unused entries are zero.
    pub core: TrackedCudaSlice<i32>,
    /// Length of each valid prefix. Only trust a core with a proven UNSAT
    /// status. A minimal core of length zero means the base is unsatisfiable.
    pub core_len: TrackedCudaSlice<u32>,
}

impl GpuDeviceMus {
    /// The input or solver failed. The error column gives the reason.
    pub const ERROR: i32 = -1;
    /// The core is unsatisfiable and inclusion-minimal.
    pub const MINIMAL: i32 = SAT_STATUS_UNSAT;
    /// All assumptions hold in some model of the base.
    pub const SAT: i32 = SAT_STATUS_SAT;
    /// Search stopped without establishing satisfiability or unsatisfiability.
    pub const BUDGET_EXHAUSTED: i32 = SAT_STATUS_BUDGET_EXHAUSTED;
    /// The last proven unsatisfiable core may contain redundant literals.
    pub const TRIMMED_WITHIN_BUDGET: i32 = SAT_STATUS_TRIMMED;
    /// The learned clause arena is full.
    pub const LEARNED_CLAUSES_OVERFLOW: i32 = SAT_ERR_LEARNED_CLAUSES_OVERFLOW;
    /// The learned literal arena is full.
    pub const LEARNED_LITS_OVERFLOW: i32 = SAT_ERR_LEARNED_LITS_OVERFLOW;
    /// The watch storage is full.
    pub const WATCH_OVERFLOW: i32 = SAT_ERR_WATCH_OVERFLOW;
    /// Error code for an invalid count or signed DIMACS literal.
    pub const INVALID_INPUT: i32 = 7;

    pub(super) fn allocate(provider: &CudaKernelProvider, capacity: usize) -> Result<Self> {
        Self::allocate_rows(provider, 1, capacity)
    }

    fn allocate_rows(provider: &CudaKernelProvider, rows: usize, capacity: usize) -> Result<Self> {
        let memory = provider.memory();
        let cells = rows
            .checked_mul(capacity.max(1))
            .ok_or_else(|| XlogError::Kernel("GPU assumption output size overflow".into()))?;
        Ok(Self {
            status: memory.alloc(rows)?,
            error: memory.alloc(rows)?,
            conflicts: memory.alloc(rows)?,
            core: memory.alloc(cells)?,
            core_len: memory.alloc(rows)?,
        })
    }
}

pub(super) struct AssumptionQuery<'a, Input> {
    pub(super) data: &'a Input,
    pub(super) count: &'a TrackedCudaSlice<u32>,
    pub(super) capacity: u32,
    pub(super) max_conflicts: u32,
    pub(super) minimize: bool,
}

impl GpuCdclSolver {
    /// Enqueue inclusion-minimal core extraction without reading the device.
    ///
    /// The input is a single i32 CUDA column of signed, one-based DIMACS
    /// literals. The device count selects the valid prefix. Repetitions and
    /// opposite signs are allowed. A zero conflict limit means unlimited
    /// search. The budget covers the initial solve and all deletion trials.
    /// The call reports launch and storage failures through `Result`. Inspect
    /// the device status and error for the actual search result.
    pub fn extract_mus_device_ws(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        assumptions: &CudaBuffer,
        max_conflicts: u32,
    ) -> Result<GpuDeviceMus> {
        self.check_assumption_workspace(ws, cnf)?;
        let query = self.device_query(assumptions, max_conflicts)?;
        let capacity = query.capacity as usize;
        self.prepare_assumption_scratch(ws, capacity)?;
        let output = GpuDeviceMus::allocate(&self.provider, capacity)?;
        self.launch_assumptions(ws, cnf, query, &output)?;
        Ok(output)
    }

    fn device_query<'a>(
        &self,
        input: &'a CudaBuffer,
        max_conflicts: u32,
    ) -> Result<AssumptionQuery<'a, CudaColumn>> {
        let (data, capacity) = self.assumption_column(input, ScalarType::I32)?;
        Ok(AssumptionQuery {
            data,
            count: input.num_rows_device(),
            capacity,
            max_conflicts,
            minimize: true,
        })
    }

    fn assumption_column<'a>(
        &self,
        input: &'a CudaBuffer,
        scalar: ScalarType,
    ) -> Result<(&'a CudaColumn, u32)> {
        let data = input
            .column(0)
            .filter(|_| input.arity() == 1 && input.schema().column_type(0) == Some(scalar))
            .ok_or_else(|| {
                XlogError::Compilation(match scalar {
                    ScalarType::I32 => "GPU assumptions require one i32 DIMACS column".into(),
                    _ => "GPU assumption lengths require one u32 column".into(),
                })
            })?;
        let capacity =
            u32::try_from(input.num_rows()).map_err(|_| XlogError::CapacityExceeded {
                context: "GPU CDCL assumption capacity exceeded u32".into(),
                required: input.num_rows(),
                limit: u64::from(u32::MAX),
                unit: "assumptions".into(),
            })?;
        let count = input.num_rows_device();
        let owner = Arc::as_ptr(self.provider.memory()) as usize;
        if count.memory_manager_ptr_value() != owner
            || data
                .memory_manager_ptr_value()
                .is_some_and(|id| id != owner)
        {
            return Err(XlogError::Kernel(
                "GPU assumption buffer belongs to a different provider".into(),
            ));
        }
        let bytes = capacity as usize * size_of::<i32>();
        if count.len() != 1
            || data.len() < bytes
            || !data.device_ptr().is_multiple_of(align_of::<i32>() as u64)
        {
            return Err(XlogError::Kernel(
                "Invalid GPU assumption storage or count shape".into(),
            ));
        }
        Ok((data, capacity))
    }

    pub(super) fn check_assumption_workspace(
        &self,
        ws: &GpuCdclWorkspace,
        cnf: &GpuCnf,
    ) -> Result<()> {
        cnf.require_provider_memory(
            &self.provider,
            "GPU CDCL assumption solver provider boundary",
        )?;
        self.require_workspace_on_provider(ws)?;
        self.require_workspace_capacity_for_cnf(ws, cnf.var_cap, cnf.clause_cap)
    }

    pub(super) fn prepare_assumption_scratch(
        &self,
        ws: &mut GpuCdclWorkspace,
        capacity: usize,
    ) -> Result<()> {
        // Trial, candidate core and original deletion order share one allocation.
        let len = capacity
            .max(1)
            .checked_mul(3)
            .ok_or_else(|| XlogError::Kernel("GPU assumption scratch size overflow".into()))?;
        if ws.assumption_scratch.as_ref().is_none_or(|s| s.len() < len) {
            ws.assumption_scratch = None;
            ws.assumption_scratch = Some(self.provider.memory().alloc(len)?);
        }
        Ok(())
    }

    pub(super) fn launch_assumptions<T: DeviceRepr, Input: DeviceRead<T>>(
        &self,
        ws: &GpuCdclWorkspace,
        cnf: &GpuCnf,
        query: AssumptionQuery<'_, Input>,
        output: &GpuDeviceMus,
    ) -> Result<()> {
        let mut rec = LaunchRecorder::new_strict(StreamId::DEFAULT);
        read_formula(&mut rec, cnf);
        rec.read(query.data).read(query.count);
        let inputs = SatInputs {
            first: SatInstance::new(cnf, query.capacity, 0, 0),
            remaining: 0,
            assumptions: *query.data.device_view().device_ptr(),
            num_assumptions: *query.count.device_ptr(),
            data_rows: 0,
            length_rows: 0,
        };
        let limits = self.assumption_limits(query.minimize, query.max_conflicts);
        self.submit_assumptions(ws, rec, inputs, limits, output)
    }

    fn assumption_limits(&self, minimize: bool, max_conflicts: u32) -> SatLimits {
        SatLimits {
            minimize: u32::from(minimize),
            max_learned_clauses: self.config.max_learned_clauses,
            max_learned_lits: self.config.max_learned_lits,
            restart_base: self.config.restart_base,
            reduce_interval: self.config.reduce_interval,
            max_conflicts,
        }
    }

    fn submit_assumptions(
        &self,
        ws: &GpuCdclWorkspace,
        mut rec: LaunchRecorder,
        inputs: SatInputs,
        limits: SatLimits,
        output: &GpuDeviceMus,
    ) -> Result<()> {
        let sat_fn = self
            .provider
            .device()
            .inner()
            .get_func(SAT_MODULE, sat_kernels::SAT_CDCL_SOLVE_ASSUMPTIONS)
            .ok_or_else(|| {
                XlogError::Kernel("sat_cdcl_solve_assumptions kernel not found".to_string())
            })?;
        let runtime = self.provider.memory().runtime().ok_or_else(|| {
            XlogError::Kernel("GPU assumption queries require a CUDA runtime".into())
        })?;
        let scratch = ws
            .assumption_scratch
            .as_ref()
            .expect("prepared before launch");
        rec.read_write(scratch)
            .read_write(&output.core)
            .write(&output.core_len)
            .write(&output.status)
            .write(&output.error)
            .write(&output.conflicts);
        let arena = SatArena {
            assign: workspace_ptr(&mut rec, &ws.assign),
            level: workspace_ptr(&mut rec, &ws.level),
            reason: workspace_ptr(&mut rec, &ws.reason),
            var_activity: workspace_ptr(&mut rec, &ws.var_activity),
            var_phase: workspace_ptr(&mut rec, &ws.var_phase),
            decision_heap: workspace_ptr(&mut rec, &ws.decision_heap),
            decision_heap_pos: workspace_ptr(&mut rec, &ws.decision_heap_pos),
            trail: workspace_ptr(&mut rec, &ws.trail),
            trail_lim: workspace_ptr(&mut rec, &ws.trail_lim),
            seen: workspace_ptr(&mut rec, &ws.seen),
            learnt_tmp: workspace_ptr(&mut rec, &ws.learnt_tmp),
            proof_vars_tmp: workspace_ptr(&mut rec, &ws.proof_vars_tmp),
            proof_reason_tmp: workspace_ptr(&mut rec, &ws.proof_reason_tmp),
            watch0_pos: workspace_ptr(&mut rec, &ws.watch0_pos),
            watch1_pos: workspace_ptr(&mut rec, &ws.watch1_pos),
            watch_head: workspace_ptr(&mut rec, &ws.watch_head),
            watch_next: workspace_ptr(&mut rec, &ws.watch_next),
            watch_prev: workspace_ptr(&mut rec, &ws.watch_prev),
            learned_offsets: workspace_ptr(&mut rec, &ws.learned_offsets),
            learned_lits: workspace_ptr(&mut rec, &ws.learned_lits),
            learned_deleted: workspace_ptr(&mut rec, &ws.learned_deleted),
            learned_lbd: workspace_ptr(&mut rec, &ws.learned_lbd),
            learned_activity: workspace_ptr(&mut rec, &ws.learned_activity),
            learned_locked: workspace_ptr(&mut rec, &ws.learned_locked),
            scratch: *scratch.device_ptr(),
        };
        let report = SatReport {
            core: *output.core.device_ptr(),
            core_len: *output.core_len.device_ptr(),
            status: *output.status.device_ptr(),
            error: *output.error.device_ptr(),
            conflicts: *output.conflicts.device_ptr(),
        };
        let mut params: [*mut c_void; 4] = [
            std::ptr::from_ref(&inputs).cast_mut().cast(),
            std::ptr::from_ref(&limits).cast_mut().cast(),
            std::ptr::from_ref(&arena).cast_mut().cast(),
            std::ptr::from_ref(&report).cast_mut().cast(),
        ];
        let cfg = LaunchConfig {
            grid_dim: (output.status.len() as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the parameters match sat_cdcl_solve_assumptions. The input
        // count is bounded on device before reading literals. Each of the
        // three scratch regions and the output cover the entire input.
        // The recorder retains every allocation (including imported columns)
        // and orders the next use of workspace memory after this submission.
        let launch = unsafe {
            rec.enqueue(runtime, |enqueue| {
                sat_fn
                    .clone()
                    .launch_in(enqueue, cfg, params.as_mut_slice())
            })
        }
        .map_err(|error| XlogError::Kernel(format!("GPU assumption launch failed: {error}")))?;
        launch.commit().map_err(|error| {
            XlogError::Kernel(format!("GPU assumption submission failed: {error}"))
        })
    }
}

// Bind each mutable workspace argument and its access record together.
fn workspace_ptr<T: DeviceRepr>(recorder: &mut LaunchRecorder, slice: &TrackedCudaSlice<T>) -> u64 {
    recorder.read_write(slice);
    *slice.device_ptr()
}
