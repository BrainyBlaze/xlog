use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::LaunchConfig;
#[cfg(debug_assertions)]
use xlog_core::resolve_bool;
use xlog_core::{Result, XlogError};
use xlog_cuda::memory::TrackedCudaSlice;
use xlog_cuda::provider::{sat_kernels, SAT_MODULE};
use xlog_cuda::{AsKernelParam, CudaKernelProvider, LaunchAsync};

use crate::gpu_cnf::GpuCnf;

// Must match kernels/sat.cu.
const SAT_STATUS_UNSAT: i32 = 0;
const SAT_STATUS_SAT: i32 = 1;
/// Conflict budget reached before the search terminated (mirrors the kernel's
/// `SAT_STATUS_BUDGET_EXHAUSTED`). INDETERMINATE — the verifier must treat this
/// as a fail-closed decline, never as a proof.
const SAT_STATUS_BUDGET_EXHAUSTED: i32 = 2;

const SAT_ERR_OK: i32 = 0;
const SAT_ERR_LEARNED_CLAUSES_OVERFLOW: i32 = 1;
const SAT_ERR_LEARNED_LITS_OVERFLOW: i32 = 2;
const SAT_ERR_PROOF_OVERFLOW: i32 = 3;
const SAT_ERR_WATCH_OVERFLOW: i32 = 4;

/// Terminal outcome of a standalone GPU CDCL SAT solve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuCdclOutcome {
    /// Satisfiable with a 0-indexed boolean assignment (`len == num_vars`).
    Sat {
        /// Boolean assignment for variables `0..num_vars`.
        assignment: Vec<bool>,
        /// Learned clauses (conflicts) recorded during this solve.
        learned_clauses: u32,
    },
    /// Proven unsatisfiable.
    Unsat {
        /// Learned clauses (conflicts) recorded during this solve.
        learned_clauses: u32,
    },
    /// Conflict budget reached before terminating (indeterminate).
    BudgetExhausted {
        /// Learned clauses (conflicts) recorded before stopping.
        learned_clauses: u32,
    },
}

/// Terminal outcome of an assumption-driven GPU CDCL SAT solve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuCdclAssumptionOutcome {
    /// Satisfiable under all supplied assumptions, with 0-indexed boolean assignment.
    Sat {
        /// Boolean assignment for variables `0..num_vars`.
        assignment: Vec<bool>,
        /// Conflicts incurred during this solve.
        conflicts: u32,
    },
    /// Unsatisfiable under the supplied assumptions, with a certified UNSAT core
    /// (subset of the input assumptions whose conjunction conflicts with the base CNF;
    /// empty when the base CNF itself is unsatisfiable).
    Unsat {
        /// Subset of input assumptions (0-indexed [`crate::Literal`]s) forming an UNSAT core.
        core: Vec<crate::Literal>,
        /// Conflicts incurred during this solve.
        conflicts: u32,
    },
    /// Conflict budget reached before terminating (indeterminate).
    BudgetExhausted {
        /// Conflicts incurred before stopping.
        conflicts: u32,
    },
}

struct GpuCdclRun {
    assignment: TrackedCudaSlice<i8>,
    // Every buffer passed to the asynchronous sat_cdcl_solve launch must remain
    // owned until the first status read or explicit synchronization completes.
    _level: TrackedCudaSlice<u32>,
    _reason: TrackedCudaSlice<i32>,
    _var_activity: TrackedCudaSlice<u32>,
    _var_phase: TrackedCudaSlice<i8>,
    _decision_heap: TrackedCudaSlice<u32>,
    _decision_heap_pos: TrackedCudaSlice<u32>,
    _trail: TrackedCudaSlice<i32>,
    _trail_lim: TrackedCudaSlice<u32>,
    _seen: TrackedCudaSlice<u8>,
    _learnt_tmp: TrackedCudaSlice<i32>,
    _proof_vars_tmp: TrackedCudaSlice<u32>,
    _proof_reason_tmp: TrackedCudaSlice<u32>,
    _watch0_pos: TrackedCudaSlice<u32>,
    _watch1_pos: TrackedCudaSlice<u32>,
    _watch_head: TrackedCudaSlice<i32>,
    _watch_next: TrackedCudaSlice<i32>,
    _watch_prev: TrackedCudaSlice<i32>,

    learned_offsets: TrackedCudaSlice<u32>,
    learned_lits: TrackedCudaSlice<i32>,
    _learned_deleted: TrackedCudaSlice<u8>,
    _learned_lbd: TrackedCudaSlice<u32>,
    _learned_activity: TrackedCudaSlice<u32>,
    _learned_locked: TrackedCudaSlice<u8>,
    proof_offsets: TrackedCudaSlice<u32>,
    proof_data: TrackedCudaSlice<u32>,

    out_status: TrackedCudaSlice<i32>,
    out_error: TrackedCudaSlice<i32>,
    out_learned_count: TrackedCudaSlice<u32>,
}

/// Configuration for the GPU CDCL (Conflict-Driven Clause Learning) solver.
///
/// Controls arena sizes for learned clauses, proof traces, and the
/// deterministic restart/reduce schedule. The defaults are tuned for
/// equivalence verification of circuits with up to ~10 000 variables;
/// larger problems may need proportionally larger arenas.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct GpuCdclConfig {
    /// Maximum number of learned clauses retained in the arena.
    pub max_learned_clauses: u32,
    /// Maximum total literals across all learned clauses.
    pub max_learned_lits: u32,
    /// Maximum size (in u32 words) of the resolution proof trace.
    pub max_proof_u32: u32,
    /// Base conflict count between deterministic restarts.
    pub restart_base: u32,
    /// Conflict count between clause-database reductions.
    pub reduce_interval: u32,
    /// Conflict budget: `0` = unlimited (default; no behavior change). When
    /// nonzero, the solver bails with status `BUDGET_EXHAUSTED` after this many
    /// conflicts without terminating, bounding wall-clock so a treewidth-hard
    /// instance returns gracefully instead of running to a CUDA launch timeout
    /// that poisons the primary context.
    pub max_conflicts: u32,
}

impl Default for GpuCdclConfig {
    fn default() -> Self {
        Self {
            max_learned_clauses: 32_768,
            max_learned_lits: 262_144,
            max_proof_u32: 1_048_576,
            restart_base: 100,
            reduce_interval: 2000,
            max_conflicts: 0,
        }
    }
}

/// GPU-native CDCL SAT solver backed by CUDA kernels.
pub struct GpuCdclSolver {
    provider: Arc<CudaKernelProvider>,
    config: GpuCdclConfig,
}

/// Pre-allocated solver arena for reuse across multiple CDCL solves.
///
/// Owns the 30 device buffers that `launch_cdcl_with_decision_ranges_gated` normally
/// allocates per call. Does NOT own CNF storage (clause_offsets/literals stay on GpuCnf).
///
/// Created via [`GpuCdclSolver::new_workspace`]. Passed as `&mut` to `_ws` solver methods.
///
/// `reset_for_solve()` is intentionally a no-op: the `sat_cdcl_solve` kernel initializes
/// mutable state at launch. The learned-import path preserves the learned/proof arenas
/// below `out_learned_count[0]` and initializes the remaining workspace buffers.
pub struct GpuCdclWorkspace {
    // Capacity limits (used for overflow checks)
    pub(crate) var_cap: usize,
    pub(crate) clause_total_cap: usize,

    // Variable state (var_cap + 1 each)
    pub(crate) assign: TrackedCudaSlice<i8>,
    pub(crate) level: TrackedCudaSlice<u32>,
    pub(crate) reason: TrackedCudaSlice<i32>,
    pub(crate) var_activity: TrackedCudaSlice<u32>,
    pub(crate) var_phase: TrackedCudaSlice<i8>,
    pub(crate) decision_heap: TrackedCudaSlice<u32>,
    pub(crate) decision_heap_pos: TrackedCudaSlice<u32>,

    // Trail (var_cap + 1 each)
    pub(crate) trail: TrackedCudaSlice<i32>,
    pub(crate) trail_lim: TrackedCudaSlice<u32>,

    // Analysis scratch (var_cap + 1 each)
    pub(crate) seen: TrackedCudaSlice<u8>,
    pub(crate) learnt_tmp: TrackedCudaSlice<i32>,
    pub(crate) proof_vars_tmp: TrackedCudaSlice<u32>,
    pub(crate) proof_reason_tmp: TrackedCudaSlice<u32>,

    // Watch lists
    pub(crate) watch0_pos: TrackedCudaSlice<u32>, // clause_total_cap
    pub(crate) watch1_pos: TrackedCudaSlice<u32>, // clause_total_cap
    pub(crate) watch_head: TrackedCudaSlice<i32>, // 2 * var_cap
    pub(crate) watch_next: TrackedCudaSlice<i32>, // 2 * clause_total_cap
    pub(crate) watch_prev: TrackedCudaSlice<i32>, // 2 * clause_total_cap

    // Learned clause arena
    pub(crate) learned_offsets: TrackedCudaSlice<u32>, // max_learned_clauses + 1
    pub(crate) learned_lits: TrackedCudaSlice<i32>,    // max_learned_lits
    pub(crate) learned_deleted: TrackedCudaSlice<u8>,  // max_learned_clauses
    pub(crate) learned_lbd: TrackedCudaSlice<u32>,     // max_learned_clauses
    pub(crate) learned_activity: TrackedCudaSlice<u32>, // max_learned_clauses
    pub(crate) learned_locked: TrackedCudaSlice<u8>,   // max_learned_clauses

    // Proof trace
    pub(crate) proof_offsets: TrackedCudaSlice<u32>, // max_learned_clauses + 1
    pub(crate) proof_data: TrackedCudaSlice<u32>,    // max_proof_u32

    // Scalar outputs
    pub(crate) out_status: TrackedCudaSlice<i32>, // 1
    pub(crate) out_error: TrackedCudaSlice<i32>,  // 1
    pub(crate) out_learned_count: TrackedCudaSlice<u32>, // 1
}

impl GpuCdclWorkspace {
    /// No-op: the sat_cdcl_solve kernel initializes mutable state at launch.
    #[inline]
    pub(crate) fn reset_for_solve(&mut self) {
        // Intentionally empty; launch flags decide whether learned/proof arenas are imported.
    }

    /// Device pointer of the assignment buffer (for diagnostics / reuse verification).
    #[inline]
    pub fn assign_device_ptr(&self) -> cudarc::driver::sys::CUdeviceptr {
        self.assign.device_ptr_value()
    }
}

/// Raw CDCL outputs (device-resident) for debugging and research.
///
/// Production verifier paths should prefer `solve_expect_sat*` / `solve_expect_unsat*`,
/// which validate results on GPU and return typed errors for status mismatches.
pub struct GpuCdclRawOutput {
    /// Device-resident variable assignment indexed by one-based SAT variable identifier.
    pub assignment: TrackedCudaSlice<i8>,
    /// Device-resident terminal solver status.
    pub out_status: TrackedCudaSlice<i32>,
    /// Device-resident kernel error code; zero indicates no kernel error.
    pub out_error: TrackedCudaSlice<i32>,
    /// Device-resident count of learned clauses retained by the solve.
    pub out_learned_count: TrackedCudaSlice<u32>,
}

fn checked_solver_len_add_one(context: &str, value: usize) -> Result<usize> {
    value
        .checked_add(1)
        .ok_or_else(|| XlogError::Kernel(format!("{context} length overflow")))
}

fn checked_solver_len_double(context: &str, value: usize) -> Result<usize> {
    value
        .checked_mul(2)
        .ok_or_else(|| XlogError::Kernel(format!("{context} length overflow")))
}

impl GpuCdclSolver {
    fn require_expected_status(
        &self,
        out_status: &TrackedCudaSlice<i32>,
        out_error: &TrackedCudaSlice<i32>,
        expected_status: i32,
        context: &'static str,
    ) -> Result<()> {
        let actual_status = self
            .provider
            .dtoh_scalar_untracked(out_status, 0)
            .map_err(|e| XlogError::Kernel(format!("Failed to read {context} status: {e}")))?;
        let actual_error = self
            .provider
            .dtoh_scalar_untracked(out_error, 0)
            .map_err(|e| XlogError::Kernel(format!("Failed to read {context} error: {e}")))?;
        // A conflict-budget bail is not a solver error and not a proof: it is a
        // fail-closed decline (the search was cut short on purpose to avoid a
        // context-poisoning launch timeout). Surface it as the typed,
        // catchable VerifyBudgetExceeded rather than a generic kernel error.
        if actual_error == 0 && actual_status == SAT_STATUS_BUDGET_EXHAUSTED {
            return Err(XlogError::VerifyBudgetExceeded {
                context: context.to_string(),
                detail: "CDCL conflict budget exhausted before the search \
                         terminated (indeterminate; verify declined fail-closed)"
                    .to_string(),
            });
        }
        if actual_error != 0 || actual_status != expected_status {
            return Err(XlogError::Kernel(format!(
                "{context} expected status {expected_status}, got status {actual_status} error {actual_error}"
            )));
        }
        Ok(())
    }

    fn provider_memory_ptr(&self) -> usize {
        Arc::as_ptr(self.provider.memory()) as usize
    }

    fn require_slice_on_provider<T: cudarc::driver::DeviceRepr>(
        &self,
        name: &'static str,
        slice: &TrackedCudaSlice<T>,
    ) -> Result<()> {
        let expected_memory = self.provider_memory_ptr();
        let actual_memory = slice.memory_manager_ptr_value();
        if actual_memory != expected_memory {
            return Err(XlogError::UnsupportedEpistemicConstruct {
                construct: "GPU CDCL solver provider boundary".to_string(),
                context: format!(
                    "{name} belongs to memory manager {actual_memory}, expected {expected_memory}"
                ),
            });
        }
        Ok(())
    }

    pub(crate) fn require_workspace_on_provider(&self, ws: &GpuCdclWorkspace) -> Result<()> {
        macro_rules! require_workspace_slice {
            ($field:ident) => {
                self.require_slice_on_provider(
                    concat!("workspace.", stringify!($field)),
                    &ws.$field,
                )?
            };
        }

        require_workspace_slice!(assign);
        require_workspace_slice!(level);
        require_workspace_slice!(reason);
        require_workspace_slice!(var_activity);
        require_workspace_slice!(var_phase);
        require_workspace_slice!(decision_heap);
        require_workspace_slice!(decision_heap_pos);
        require_workspace_slice!(trail);
        require_workspace_slice!(trail_lim);
        require_workspace_slice!(seen);
        require_workspace_slice!(learnt_tmp);
        require_workspace_slice!(proof_vars_tmp);
        require_workspace_slice!(proof_reason_tmp);
        require_workspace_slice!(watch0_pos);
        require_workspace_slice!(watch1_pos);
        require_workspace_slice!(watch_head);
        require_workspace_slice!(watch_next);
        require_workspace_slice!(watch_prev);
        require_workspace_slice!(learned_offsets);
        require_workspace_slice!(learned_lits);
        require_workspace_slice!(learned_deleted);
        require_workspace_slice!(learned_lbd);
        require_workspace_slice!(learned_activity);
        require_workspace_slice!(learned_locked);
        require_workspace_slice!(proof_offsets);
        require_workspace_slice!(proof_data);
        require_workspace_slice!(out_status);
        require_workspace_slice!(out_error);
        require_workspace_slice!(out_learned_count);
        Ok(())
    }

    pub(crate) fn require_workspace_capacity_for_cnf(
        &self,
        ws: &GpuCdclWorkspace,
        var_cap: u32,
        clause_cap: u32,
    ) -> Result<()> {
        let num_vars_cap = var_cap as usize;
        if num_vars_cap > ws.var_cap {
            return Err(XlogError::Kernel(format!(
                "CNF var_cap {} exceeds workspace var_cap {}",
                num_vars_cap, ws.var_cap
            )));
        }

        let max_learned_clauses = self.config.max_learned_clauses as usize;
        let max_total_clauses = (clause_cap as usize)
            .checked_add(max_learned_clauses)
            .ok_or_else(|| XlogError::Kernel("SAT clause capacity overflow".to_string()))?;
        if max_total_clauses > ws.clause_total_cap {
            return Err(XlogError::Kernel(format!(
                "CNF clause_total {} exceeds workspace clause_total_cap {}",
                max_total_clauses, ws.clause_total_cap
            )));
        }

        Ok(())
    }

    /// Create a solver that allocates and launches through `provider` using `config`.
    pub fn new(provider: Arc<CudaKernelProvider>, config: GpuCdclConfig) -> Self {
        Self { provider, config }
    }

    /// Borrow the active GPU CDCL solver configuration.
    pub fn config(&self) -> &GpuCdclConfig {
        &self.config
    }

    /// Pre-allocate a reusable solver arena.
    ///
    /// `max_var_cap` and `max_clause_cap` must be >= the `var_cap` / `clause_cap` of any
    /// `GpuCnf` that will be solved with this workspace. If a solve call exceeds these
    /// capacities, it returns `XlogError::Kernel`.
    pub fn new_workspace(&self, max_var_cap: u32, max_clause_cap: u32) -> Result<GpuCdclWorkspace> {
        let num_vars_cap = max_var_cap as usize;
        let num_clauses_cap = max_clause_cap as usize;
        let max_learned_clauses = self.config.max_learned_clauses as usize;
        let max_learned_lits = self.config.max_learned_lits as usize;
        let max_proof_u32 = self.config.max_proof_u32 as usize;

        if max_var_cap == 0 {
            return Err(XlogError::Compilation(
                "GpuCdclSolver workspace requires max_var_cap > 0".to_string(),
            ));
        }
        if self.config.max_learned_clauses == 0 {
            return Err(XlogError::Compilation(
                "GpuCdclSolver requires max_learned_clauses > 0".to_string(),
            ));
        }
        if self.config.max_learned_lits == 0 {
            return Err(XlogError::Compilation(
                "GpuCdclSolver requires max_learned_lits > 0".to_string(),
            ));
        }
        if self.config.max_proof_u32 < 2 {
            return Err(XlogError::Compilation(
                "GpuCdclSolver requires max_proof_u32 >= 2".to_string(),
            ));
        }

        let max_total_clauses = num_clauses_cap
            .checked_add(max_learned_clauses)
            .ok_or_else(|| XlogError::Kernel("SAT clause capacity overflow".to_string()))?;
        let vars_plus_one =
            checked_solver_len_add_one("SAT workspace variable arena", num_vars_cap)?;
        let learned_offsets_len =
            checked_solver_len_add_one("SAT workspace learned offsets", max_learned_clauses)?;
        let watch_head_len = checked_solver_len_double("SAT workspace watch head", num_vars_cap)?;
        let watch_clause_len =
            checked_solver_len_double("SAT workspace watch clauses", max_total_clauses)?;

        let memory = self.provider.memory();

        Ok(GpuCdclWorkspace {
            var_cap: num_vars_cap,
            clause_total_cap: max_total_clauses,

            // Variable state
            assign: memory.alloc::<i8>(vars_plus_one)?,
            level: memory.alloc::<u32>(vars_plus_one)?,
            reason: memory.alloc::<i32>(vars_plus_one)?,
            var_activity: memory.alloc::<u32>(vars_plus_one)?,
            var_phase: memory.alloc::<i8>(vars_plus_one)?,
            decision_heap: memory.alloc::<u32>(vars_plus_one)?,
            decision_heap_pos: memory.alloc::<u32>(vars_plus_one)?,

            // Trail
            trail: memory.alloc::<i32>(vars_plus_one)?,
            trail_lim: memory.alloc::<u32>(vars_plus_one)?,

            // Analysis scratch
            seen: memory.alloc::<u8>(vars_plus_one)?,
            learnt_tmp: memory.alloc::<i32>(vars_plus_one)?,
            proof_vars_tmp: memory.alloc::<u32>(vars_plus_one)?,
            proof_reason_tmp: memory.alloc::<u32>(vars_plus_one)?,

            // Watch lists
            watch0_pos: memory.alloc::<u32>(max_total_clauses)?,
            watch1_pos: memory.alloc::<u32>(max_total_clauses)?,
            watch_head: memory.alloc::<i32>(watch_head_len)?,
            watch_next: memory.alloc::<i32>(watch_clause_len)?,
            watch_prev: memory.alloc::<i32>(watch_clause_len)?,

            // Learned
            learned_offsets: memory.alloc::<u32>(learned_offsets_len)?,
            learned_lits: memory.alloc::<i32>(max_learned_lits)?,
            learned_deleted: memory.alloc::<u8>(max_learned_clauses)?,
            learned_lbd: memory.alloc::<u32>(max_learned_clauses)?,
            learned_activity: memory.alloc::<u32>(max_learned_clauses)?,
            learned_locked: memory.alloc::<u8>(max_learned_clauses)?,

            // Proof
            proof_offsets: memory.alloc::<u32>(learned_offsets_len)?,
            proof_data: memory.alloc::<u32>(max_proof_u32)?,

            // Outputs
            out_status: memory.alloc::<i32>(1)?,
            out_error: memory.alloc::<i32>(1)?,
            out_learned_count: memory.alloc::<u32>(1)?,
        })
    }

    fn alloc_u32_scalar(&self, value: u32) -> Result<TrackedCudaSlice<u32>> {
        let memory = self.provider.memory();
        let mut gate = memory.alloc::<u32>(1)?;
        self.provider
            .htod_launch_metadata_sync_copy_into(&[value], &mut gate)
            .map_err(|e| XlogError::Kernel(format!("GpuCdclSolver gate upload failed: {}", e)))?;
        Ok(gate)
    }

    fn launch_cdcl_with_decision_ranges_gated(
        &self,
        cnf: &GpuCnf,
        compile_needed: &TrackedCudaSlice<u32>,
        decision_base_limit: &TrackedCudaSlice<u32>,
        decision_extra_base: &TrackedCudaSlice<u32>,
        decision_extra_count: &TrackedCudaSlice<u32>,
    ) -> Result<GpuCdclRun> {
        let num_vars_cap = cnf.var_cap as usize;
        let num_clauses_cap = cnf.clause_cap as usize;

        cnf.require_provider_memory(&self.provider, "GPU CDCL solver provider boundary")?;
        self.require_slice_on_provider("compile_needed", compile_needed)?;
        self.require_slice_on_provider("decision_base_limit", decision_base_limit)?;
        self.require_slice_on_provider("decision_extra_base", decision_extra_base)?;
        self.require_slice_on_provider("decision_extra_count", decision_extra_count)?;
        if compile_needed.len() != 1 {
            return Err(XlogError::Compilation(format!(
                "GpuCdclSolver requires compile_needed len=1, got {}",
                compile_needed.len()
            )));
        }

        if cnf.var_cap == 0 {
            return Err(XlogError::Compilation(
                "GpuCdclSolver requires num_vars > 0".to_string(),
            ));
        }
        if decision_base_limit.len() != 1 {
            return Err(XlogError::Compilation(format!(
                "GpuCdclSolver requires decision_base_limit len=1, got {}",
                decision_base_limit.len()
            )));
        }
        if decision_extra_base.len() != 1 {
            return Err(XlogError::Compilation(format!(
                "GpuCdclSolver requires decision_extra_base len=1, got {}",
                decision_extra_base.len()
            )));
        }
        if decision_extra_count.len() != 1 {
            return Err(XlogError::Compilation(format!(
                "GpuCdclSolver requires decision_extra_count len=1, got {}",
                decision_extra_count.len()
            )));
        }
        if self.config.max_learned_clauses == 0 {
            return Err(XlogError::Compilation(
                "GpuCdclSolver requires max_learned_clauses > 0".to_string(),
            ));
        }
        if self.config.max_learned_lits == 0 {
            return Err(XlogError::Compilation(
                "GpuCdclSolver requires max_learned_lits > 0".to_string(),
            ));
        }
        if self.config.max_proof_u32 < 2 {
            return Err(XlogError::Compilation(
                "GpuCdclSolver requires max_proof_u32 >= 2".to_string(),
            ));
        }

        let max_learned_clauses = self.config.max_learned_clauses as usize;
        let max_learned_lits = self.config.max_learned_lits as usize;
        let max_proof_u32 = self.config.max_proof_u32 as usize;

        let max_total_clauses = num_clauses_cap
            .checked_add(max_learned_clauses)
            .ok_or_else(|| XlogError::Kernel("SAT clause capacity overflow".to_string()))?;
        let vars_plus_one = checked_solver_len_add_one("SAT variable arena", num_vars_cap)?;
        let learned_offsets_len =
            checked_solver_len_add_one("SAT learned offsets", max_learned_clauses)?;
        let watch_head_len = checked_solver_len_double("SAT watch head", num_vars_cap)?;
        let watch_clause_len = checked_solver_len_double("SAT watch clauses", max_total_clauses)?;

        let memory = self.provider.memory();

        // Variable state
        let assign = memory.alloc::<i8>(vars_plus_one)?;
        let level = memory.alloc::<u32>(vars_plus_one)?;
        let reason = memory.alloc::<i32>(vars_plus_one)?;
        let var_activity = memory.alloc::<u32>(vars_plus_one)?;
        let var_phase = memory.alloc::<i8>(vars_plus_one)?;
        let decision_heap = memory.alloc::<u32>(vars_plus_one)?;
        let decision_heap_pos = memory.alloc::<u32>(vars_plus_one)?;

        // Trail / levels
        let trail = memory.alloc::<i32>(vars_plus_one)?;
        let trail_lim = memory.alloc::<u32>(vars_plus_one)?;

        // Analysis scratch
        let seen = memory.alloc::<u8>(vars_plus_one)?;
        let learnt_tmp = memory.alloc::<i32>(vars_plus_one)?;
        let proof_vars_tmp = memory.alloc::<u32>(vars_plus_one)?;
        let proof_reason_tmp = memory.alloc::<u32>(vars_plus_one)?;

        // Watched literals
        let watch0_pos = memory.alloc::<u32>(max_total_clauses)?;
        let watch1_pos = memory.alloc::<u32>(max_total_clauses)?;
        let watch_head = memory.alloc::<i32>(watch_head_len)?;
        let watch_next = memory.alloc::<i32>(watch_clause_len)?;
        let watch_prev = memory.alloc::<i32>(watch_clause_len)?;

        // Learned clause arena
        let learned_offsets = memory.alloc::<u32>(learned_offsets_len)?;
        let learned_lits = memory.alloc::<i32>(max_learned_lits)?;
        let learned_deleted = memory.alloc::<u8>(max_learned_clauses)?;
        let learned_lbd = memory.alloc::<u32>(max_learned_clauses)?;
        let learned_activity = memory.alloc::<u32>(max_learned_clauses)?;
        let learned_locked = memory.alloc::<u8>(max_learned_clauses)?;

        // Proof trace arena
        let proof_offsets = memory.alloc::<u32>(learned_offsets_len)?;
        let proof_data = memory.alloc::<u32>(max_proof_u32)?;

        // Device-resident outputs
        let out_status = memory.alloc::<i32>(1)?;
        let out_error = memory.alloc::<i32>(1)?;
        let mut out_learned_count = memory.alloc::<u32>(1)?;
        self.provider
            .htod_launch_metadata_sync_copy_into(&[0u32], &mut out_learned_count)
            .map_err(|e| {
                XlogError::Kernel(format!("Failed to init learned import count: {}", e))
            })?;

        let sat_fn = self
            .provider
            .device()
            .inner()
            .get_func(SAT_MODULE, sat_kernels::SAT_CDCL_SOLVE)
            .ok_or_else(|| XlogError::Kernel("sat_cdcl_solve kernel not found".to_string()))?;

        // IMPORTANT: When launching with an explicit `Vec<*mut c_void>` parameter list, scalar
        // kernel arguments MUST be backed by stable host storage until `cuLaunchKernel` copies
        // them. Do not pass temporaries like `self.config.restart_base.as_kernel_param()`.
        let cnf_var_cap = cnf.var_cap;
        let cnf_clause_cap = cnf.clause_cap;
        let cfg_max_learned_clauses = self.config.max_learned_clauses;
        let cfg_max_learned_lits = self.config.max_learned_lits;
        let cfg_max_proof_u32 = self.config.max_proof_u32;
        let cfg_restart_base = self.config.restart_base;
        let cfg_reduce_interval = self.config.reduce_interval;
        let cfg_max_conflicts = self.config.max_conflicts;
        let learned_import_count_param = (&out_learned_count).as_kernel_param();

        let mut params: Vec<*mut c_void> = vec![
            compile_needed.as_kernel_param(),
            (&cnf.clause_offsets).as_kernel_param(),
            (&cnf.literals).as_kernel_param(),
            (&cnf.num_vars).as_kernel_param(),
            (&cnf.num_clauses).as_kernel_param(),
            decision_base_limit.as_kernel_param(),
            decision_extra_base.as_kernel_param(),
            decision_extra_count.as_kernel_param(),
            cnf_var_cap.as_kernel_param(),
            cnf_clause_cap.as_kernel_param(),
            cfg_max_learned_clauses.as_kernel_param(),
            cfg_max_learned_lits.as_kernel_param(),
            cfg_max_proof_u32.as_kernel_param(),
            cfg_restart_base.as_kernel_param(),
            cfg_reduce_interval.as_kernel_param(),
            cfg_max_conflicts.as_kernel_param(),
            learned_import_count_param,
            (&assign).as_kernel_param(),
            (&level).as_kernel_param(),
            (&reason).as_kernel_param(),
            (&var_activity).as_kernel_param(),
            (&var_phase).as_kernel_param(),
            (&decision_heap).as_kernel_param(),
            (&decision_heap_pos).as_kernel_param(),
            (&trail).as_kernel_param(),
            (&trail_lim).as_kernel_param(),
            (&seen).as_kernel_param(),
            (&learnt_tmp).as_kernel_param(),
            (&proof_vars_tmp).as_kernel_param(),
            (&proof_reason_tmp).as_kernel_param(),
            (&watch0_pos).as_kernel_param(),
            (&watch1_pos).as_kernel_param(),
            (&watch_head).as_kernel_param(),
            (&watch_next).as_kernel_param(),
            (&watch_prev).as_kernel_param(),
            (&learned_offsets).as_kernel_param(),
            (&learned_lits).as_kernel_param(),
            (&learned_deleted).as_kernel_param(),
            (&learned_lbd).as_kernel_param(),
            (&learned_activity).as_kernel_param(),
            (&learned_locked).as_kernel_param(),
            (&proof_offsets).as_kernel_param(),
            (&proof_data).as_kernel_param(),
            (&out_status).as_kernel_param(),
            (&out_error).as_kernel_param(),
            (&out_learned_count).as_kernel_param(),
        ];

        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            sat_fn.clone().launch(
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    // One block per SAT instance; use a full block so sat_cdcl_solve can do
                    // block-parallel propagation and initialization.
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                &mut params,
            )
        }
        .map_err(|e| XlogError::Kernel(format!("Failed to launch SAT solver kernel: {}", e)))?;

        Ok(GpuCdclRun {
            assignment: assign,
            _level: level,
            _reason: reason,
            _var_activity: var_activity,
            _var_phase: var_phase,
            _decision_heap: decision_heap,
            _decision_heap_pos: decision_heap_pos,
            _trail: trail,
            _trail_lim: trail_lim,
            _seen: seen,
            _learnt_tmp: learnt_tmp,
            _proof_vars_tmp: proof_vars_tmp,
            _proof_reason_tmp: proof_reason_tmp,
            _watch0_pos: watch0_pos,
            _watch1_pos: watch1_pos,
            _watch_head: watch_head,
            _watch_next: watch_next,
            _watch_prev: watch_prev,
            learned_offsets,
            learned_lits,
            _learned_deleted: learned_deleted,
            _learned_lbd: learned_lbd,
            _learned_activity: learned_activity,
            _learned_locked: learned_locked,
            proof_offsets,
            proof_data,
            out_status,
            out_error,
            out_learned_count,
        })
    }

    /// Launch CDCL using pre-allocated workspace buffers.
    ///
    /// Like `launch_cdcl_with_decision_ranges_gated` but uses `ws` buffers instead of
    /// allocating per call. Returns `Result<()>` — the caller reads `ws.out_*` directly.
    #[expect(
        clippy::too_many_arguments,
        reason = "the kernel launch contract keeps its workspace, CNF, four device-side decision bounds, and learned-arena mode explicit"
    )]
    fn launch_cdcl_with_workspace_gated(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        compile_needed: &TrackedCudaSlice<u32>,
        decision_base_limit: &TrackedCudaSlice<u32>,
        decision_extra_base: &TrackedCudaSlice<u32>,
        decision_extra_count: &TrackedCudaSlice<u32>,
        import_existing_learned: bool,
    ) -> Result<()> {
        self.launch_cdcl_with_workspace_gated_with_conflicts(
            ws,
            cnf,
            compile_needed,
            decision_base_limit,
            decision_extra_base,
            decision_extra_count,
            import_existing_learned,
            self.config.max_conflicts,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the kernel launch contract keeps its workspace, CNF, decision bounds, learned-arena mode, and per-call conflict limit explicit"
    )]
    fn launch_cdcl_with_workspace_gated_with_conflicts(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        compile_needed: &TrackedCudaSlice<u32>,
        decision_base_limit: &TrackedCudaSlice<u32>,
        decision_extra_base: &TrackedCudaSlice<u32>,
        decision_extra_count: &TrackedCudaSlice<u32>,
        import_existing_learned: bool,
        max_conflicts: u32,
    ) -> Result<()> {
        cnf.require_provider_memory(&self.provider, "GPU CDCL solver provider boundary")?;
        self.require_workspace_on_provider(ws)?;
        self.require_slice_on_provider("compile_needed", compile_needed)?;
        self.require_slice_on_provider("decision_base_limit", decision_base_limit)?;
        self.require_slice_on_provider("decision_extra_base", decision_extra_base)?;
        self.require_slice_on_provider("decision_extra_count", decision_extra_count)?;
        if compile_needed.len() != 1 {
            return Err(XlogError::Compilation(format!(
                "GpuCdclSolver requires compile_needed len=1, got {}",
                compile_needed.len()
            )));
        }

        self.require_workspace_capacity_for_cnf(ws, cnf.var_cap, cnf.clause_cap)?;

        // Replicate all validation checks from the existing launch method.
        if cnf.var_cap == 0 {
            return Err(XlogError::Compilation(
                "GpuCdclSolver requires num_vars > 0".to_string(),
            ));
        }
        if decision_base_limit.len() != 1 {
            return Err(XlogError::Compilation(format!(
                "GpuCdclSolver requires decision_base_limit len=1, got {}",
                decision_base_limit.len()
            )));
        }
        if decision_extra_base.len() != 1 {
            return Err(XlogError::Compilation(format!(
                "GpuCdclSolver requires decision_extra_base len=1, got {}",
                decision_extra_base.len()
            )));
        }
        if decision_extra_count.len() != 1 {
            return Err(XlogError::Compilation(format!(
                "GpuCdclSolver requires decision_extra_count len=1, got {}",
                decision_extra_count.len()
            )));
        }
        if self.config.max_learned_clauses == 0 {
            return Err(XlogError::Compilation(
                "GpuCdclSolver requires max_learned_clauses > 0".to_string(),
            ));
        }
        if self.config.max_learned_lits == 0 {
            return Err(XlogError::Compilation(
                "GpuCdclSolver requires max_learned_lits > 0".to_string(),
            ));
        }
        if self.config.max_proof_u32 < 2 {
            return Err(XlogError::Compilation(
                "GpuCdclSolver requires max_proof_u32 >= 2".to_string(),
            ));
        }

        // No-op: the sat_cdcl_solve kernel initializes all mutable state at launch.
        ws.reset_for_solve();
        if !import_existing_learned {
            self.provider
                .htod_launch_metadata_sync_copy_into(&[0u32], &mut ws.out_learned_count)
                .map_err(|e| {
                    XlogError::Kernel(format!("Failed to init learned import count: {}", e))
                })?;
        }

        let sat_fn = self
            .provider
            .device()
            .inner()
            .get_func(SAT_MODULE, sat_kernels::SAT_CDCL_SOLVE)
            .ok_or_else(|| XlogError::Kernel("sat_cdcl_solve kernel not found".to_string()))?;

        // Scalar kernel arguments must be backed by stable host storage until cuLaunchKernel
        // copies them.
        let cnf_var_cap = cnf.var_cap;
        let cnf_clause_cap = cnf.clause_cap;
        let cfg_max_learned_clauses = self.config.max_learned_clauses;
        let cfg_max_learned_lits = self.config.max_learned_lits;
        let cfg_max_proof_u32 = self.config.max_proof_u32;
        let cfg_restart_base = self.config.restart_base;
        let cfg_reduce_interval = self.config.reduce_interval;
        let cfg_max_conflicts = max_conflicts;
        let learned_import_count_param = (&ws.out_learned_count).as_kernel_param();

        // Parameter order MUST match launch_cdcl_with_decision_ranges_gated exactly.
        let mut params: Vec<*mut c_void> = vec![
            compile_needed.as_kernel_param(),
            (&cnf.clause_offsets).as_kernel_param(),
            (&cnf.literals).as_kernel_param(),
            (&cnf.num_vars).as_kernel_param(),
            (&cnf.num_clauses).as_kernel_param(),
            decision_base_limit.as_kernel_param(),
            decision_extra_base.as_kernel_param(),
            decision_extra_count.as_kernel_param(),
            cnf_var_cap.as_kernel_param(),
            cnf_clause_cap.as_kernel_param(),
            cfg_max_learned_clauses.as_kernel_param(),
            cfg_max_learned_lits.as_kernel_param(),
            cfg_max_proof_u32.as_kernel_param(),
            cfg_restart_base.as_kernel_param(),
            cfg_reduce_interval.as_kernel_param(),
            cfg_max_conflicts.as_kernel_param(),
            learned_import_count_param,
            (&ws.assign).as_kernel_param(),
            (&ws.level).as_kernel_param(),
            (&ws.reason).as_kernel_param(),
            (&ws.var_activity).as_kernel_param(),
            (&ws.var_phase).as_kernel_param(),
            (&ws.decision_heap).as_kernel_param(),
            (&ws.decision_heap_pos).as_kernel_param(),
            (&ws.trail).as_kernel_param(),
            (&ws.trail_lim).as_kernel_param(),
            (&ws.seen).as_kernel_param(),
            (&ws.learnt_tmp).as_kernel_param(),
            (&ws.proof_vars_tmp).as_kernel_param(),
            (&ws.proof_reason_tmp).as_kernel_param(),
            (&ws.watch0_pos).as_kernel_param(),
            (&ws.watch1_pos).as_kernel_param(),
            (&ws.watch_head).as_kernel_param(),
            (&ws.watch_next).as_kernel_param(),
            (&ws.watch_prev).as_kernel_param(),
            (&ws.learned_offsets).as_kernel_param(),
            (&ws.learned_lits).as_kernel_param(),
            (&ws.learned_deleted).as_kernel_param(),
            (&ws.learned_lbd).as_kernel_param(),
            (&ws.learned_activity).as_kernel_param(),
            (&ws.learned_locked).as_kernel_param(),
            (&ws.proof_offsets).as_kernel_param(),
            (&ws.proof_data).as_kernel_param(),
            (&ws.out_status).as_kernel_param(),
            (&ws.out_error).as_kernel_param(),
            (&ws.out_learned_count).as_kernel_param(),
        ];

        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            sat_fn.clone().launch(
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                &mut params,
            )
        }
        .map_err(|e| XlogError::Kernel(format!("Failed to launch SAT solver kernel: {}", e)))?;

        Ok(())
    }

    /// Solve a GPU-resident CNF using a pre-allocated workspace and return its
    /// terminal SAT / UNSAT / conflict-budget outcome to host control flow.
    ///
    /// `decision_var_limit` restricts CDCL branching to variables `1..=decision_var_limit`
    /// (pass `num_vars` to branch on all variables, or the original problem-variable
    /// count when auxiliary Tseitin variables are uniquely forced by unit propagation).
    /// `max_conflicts == 0` disables the per-call conflict cap. Fixed-capacity
    /// solver arena overflows surface as typed [`XlogError::CapacityExceeded`]
    /// errors so callers (such as anytime MaxSAT) can handle them fail-closed.
    pub fn solve_cnf_ws(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        num_vars: u32,
        decision_var_limit: u32,
        max_conflicts: u32,
    ) -> Result<GpuCdclOutcome> {
        let compile_needed = self.alloc_u32_scalar(1)?;
        let decision_limit = self.alloc_u32_scalar(decision_var_limit.min(num_vars))?;
        let zero = self.alloc_u32_scalar(0)?;
        self.launch_cdcl_with_workspace_gated_with_conflicts(
            ws,
            cnf,
            &compile_needed,
            &decision_limit,
            &zero,
            &zero,
            false,
            max_conflicts,
        )?;
        self.provider.device().synchronize()?;

        let status = self
            .provider
            .dtoh_scalar_untracked(&ws.out_status, 0)
            .map_err(|e| XlogError::Kernel(format!("Failed to read GPU CDCL status: {e}")))?;
        let error = self
            .provider
            .dtoh_scalar_untracked(&ws.out_error, 0)
            .map_err(|e| XlogError::Kernel(format!("Failed to read GPU CDCL error: {e}")))?;
        let learned_clauses = self
            .provider
            .dtoh_scalar_untracked(&ws.out_learned_count, 0)
            .map_err(|e| {
                XlogError::Kernel(format!("Failed to read GPU CDCL learned count: {e}"))
            })?;

        if error != SAT_ERR_OK {
            return match error {
                SAT_ERR_LEARNED_CLAUSES_OVERFLOW => Err(XlogError::CapacityExceeded {
                    context: "GPU CDCL learned clause arena overflow".to_string(),
                    required: u64::from(self.config.max_learned_clauses).saturating_add(1),
                    limit: u64::from(self.config.max_learned_clauses),
                    unit: "learned clauses".to_string(),
                }),
                SAT_ERR_LEARNED_LITS_OVERFLOW => Err(XlogError::CapacityExceeded {
                    context: "GPU CDCL learned literal arena overflow".to_string(),
                    required: u64::from(self.config.max_learned_lits).saturating_add(1),
                    limit: u64::from(self.config.max_learned_lits),
                    unit: "learned literals".to_string(),
                }),
                SAT_ERR_PROOF_OVERFLOW => Err(XlogError::CapacityExceeded {
                    context: "GPU CDCL proof arena overflow".to_string(),
                    required: u64::from(self.config.max_proof_u32).saturating_add(1),
                    limit: u64::from(self.config.max_proof_u32),
                    unit: "proof words".to_string(),
                }),
                SAT_ERR_WATCH_OVERFLOW => Err(XlogError::CapacityExceeded {
                    context: "GPU CDCL watch-list arena overflow".to_string(),
                    required: (ws.clause_total_cap as u64).saturating_add(1),
                    limit: ws.clause_total_cap as u64,
                    unit: "clauses".to_string(),
                }),
                other => Err(XlogError::Kernel(format!(
                    "GPU CDCL solver kernel failed with status={status} error={other}"
                ))),
            };
        }

        match status {
            SAT_STATUS_UNSAT => Ok(GpuCdclOutcome::Unsat { learned_clauses }),
            SAT_STATUS_BUDGET_EXHAUSTED => Ok(GpuCdclOutcome::BudgetExhausted { learned_clauses }),
            SAT_STATUS_SAT => {
                let expected_vars = num_vars as usize;
                let mut host_assign = vec![0i8; ws.assign.len()];
                self.provider
                    .device()
                    .inner()
                    .dtoh_sync_copy_into_slice(&ws.assign, &mut host_assign)
                    .map_err(|e| {
                        XlogError::Kernel(format!("Failed to copy GPU CDCL assignment: {e}"))
                    })?;
                if host_assign.len() <= expected_vars {
                    return Err(XlogError::Kernel(format!(
                        "GPU CDCL assignment buffer too small: len={} num_vars={expected_vars}",
                        host_assign.len()
                    )));
                }
                let mut assignment = Vec::with_capacity(expected_vars);
                for &val in &host_assign[1..=expected_vars] {
                    assignment.push(val > 0);
                }
                Ok(GpuCdclOutcome::Sat {
                    assignment,
                    learned_clauses,
                })
            }
            other => Err(XlogError::Kernel(format!(
                "GPU CDCL solver returned unknown status {other}"
            ))),
        }
    }

    /// Solve a GPU-resident CNF under a set of assumptions and extract a certified
    /// UNSAT core on unsatisfiability, reusing a pre-allocated [`GpuCdclWorkspace`].
    ///
    /// Deduplicates repeated assumptions on host and short-circuits complementary
    /// assumptions (`+v` and `-v`) immediately into a 2-literal UNSAT core.
    /// `max_conflicts == 0` disables the per-call conflict cap. Fixed-capacity
    /// learned-arena overflows surface as typed [`XlogError::CapacityExceeded`].
    pub fn solve_assumptions_ws(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        num_vars: u32,
        assumptions: &[crate::Literal],
        max_conflicts: u32,
    ) -> Result<GpuCdclAssumptionOutcome> {
        cnf.require_provider_memory(
            &self.provider,
            "GPU CDCL assumption solver provider boundary",
        )?;
        self.require_workspace_on_provider(ws)?;
        self.require_workspace_capacity_for_cnf(ws, cnf.var_cap, cnf.clause_cap)?;

        // Canonicalize assumptions to pairwise-distinct variables (required by kernel trail_lim).
        let mut seen_var: std::collections::HashMap<u32, bool> =
            std::collections::HashMap::with_capacity(assumptions.len());
        let mut dimacs_assumptions: Vec<i32> = Vec::with_capacity(assumptions.len());
        for &lit in assumptions {
            if lit.var >= num_vars {
                return Err(XlogError::Compilation(format!(
                    "assumption variable {} out of range for num_vars={num_vars}",
                    lit.var
                )));
            }
            if let Some(&prev_neg) = seen_var.get(&lit.var) {
                if prev_neg != lit.negated {
                    return Ok(GpuCdclAssumptionOutcome::Unsat {
                        core: vec![crate::Literal::new(lit.var, prev_neg), lit],
                        conflicts: 0,
                    });
                }
                continue;
            }
            seen_var.insert(lit.var, lit.negated);
            dimacs_assumptions.push(lit.to_dimacs());
        }

        let num_assumptions =
            u32::try_from(dimacs_assumptions.len()).map_err(|_| XlogError::CapacityExceeded {
                context: "GPU CDCL assumption count exceeded u32".to_string(),
                required: dimacs_assumptions.len() as u64,
                limit: u64::from(u32::MAX),
                unit: "assumptions".to_string(),
            })?;

        let compile_needed = self.alloc_u32_scalar(1)?;
        let d_num_assumptions = self.alloc_u32_scalar(num_assumptions)?;
        let alloc_len = dimacs_assumptions.len().max(1);
        let mut d_assumptions = self.provider.memory().alloc::<i32>(alloc_len)?;
        if !dimacs_assumptions.is_empty() {
            self.provider
                .htod_sync_copy_into_tracked(&dimacs_assumptions, &mut d_assumptions)
                .map_err(|e| {
                    XlogError::Kernel(format!("Failed to upload GPU CDCL assumptions: {e}"))
                })?;
        }
        let d_out_core = self.provider.memory().alloc::<i32>(alloc_len)?;
        let d_out_core_len = self.alloc_u32_scalar(0)?;

        let sat_fn = self
            .provider
            .device()
            .inner()
            .get_func(SAT_MODULE, sat_kernels::SAT_CDCL_SOLVE_ASSUMPTIONS)
            .ok_or_else(|| {
                XlogError::Kernel("sat_cdcl_solve_assumptions kernel not found".to_string())
            })?;

        let cnf_var_cap = cnf.var_cap;
        let cnf_clause_cap = cnf.clause_cap;
        let cfg_max_learned_clauses = self.config.max_learned_clauses;
        let cfg_max_learned_lits = self.config.max_learned_lits;
        let cfg_restart_base = self.config.restart_base;
        let cfg_reduce_interval = self.config.reduce_interval;
        let cfg_max_conflicts = max_conflicts;

        let mut params: Vec<*mut c_void> = vec![
            (&compile_needed).as_kernel_param(),
            (&cnf.clause_offsets).as_kernel_param(),
            (&cnf.literals).as_kernel_param(),
            (&cnf.num_vars).as_kernel_param(),
            (&cnf.num_clauses).as_kernel_param(),
            (&cnf.num_vars).as_kernel_param(), // decision_base_limit = all vars
            (&d_assumptions).as_kernel_param(),
            (&d_num_assumptions).as_kernel_param(),
            cnf_var_cap.as_kernel_param(),
            cnf_clause_cap.as_kernel_param(),
            cfg_max_learned_clauses.as_kernel_param(),
            cfg_max_learned_lits.as_kernel_param(),
            cfg_restart_base.as_kernel_param(),
            cfg_reduce_interval.as_kernel_param(),
            cfg_max_conflicts.as_kernel_param(),
            (&ws.assign).as_kernel_param(),
            (&ws.level).as_kernel_param(),
            (&ws.reason).as_kernel_param(),
            (&ws.var_activity).as_kernel_param(),
            (&ws.var_phase).as_kernel_param(),
            (&ws.decision_heap).as_kernel_param(),
            (&ws.decision_heap_pos).as_kernel_param(),
            (&ws.trail).as_kernel_param(),
            (&ws.trail_lim).as_kernel_param(),
            (&ws.seen).as_kernel_param(),
            (&ws.learnt_tmp).as_kernel_param(),
            (&ws.proof_vars_tmp).as_kernel_param(),
            (&ws.proof_reason_tmp).as_kernel_param(),
            (&ws.watch0_pos).as_kernel_param(),
            (&ws.watch1_pos).as_kernel_param(),
            (&ws.watch_head).as_kernel_param(),
            (&ws.watch_next).as_kernel_param(),
            (&ws.watch_prev).as_kernel_param(),
            (&ws.learned_offsets).as_kernel_param(),
            (&ws.learned_lits).as_kernel_param(),
            (&ws.learned_deleted).as_kernel_param(),
            (&ws.learned_lbd).as_kernel_param(),
            (&ws.learned_activity).as_kernel_param(),
            (&ws.learned_locked).as_kernel_param(),
            (&ws.out_status).as_kernel_param(),
            (&ws.out_error).as_kernel_param(),
            (&ws.out_learned_count).as_kernel_param(),
            (&d_out_core).as_kernel_param(),
            (&d_out_core_len).as_kernel_param(),
        ];

        // SAFETY: parameter list matches `sat_cdcl_solve_assumptions` in kernels/sat.cu
        // and all device buffers remain live until synchronization completes below.
        unsafe {
            sat_fn.clone().launch(
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                &mut params,
            )
        }
        .map_err(|e| {
            XlogError::Kernel(format!(
                "Failed to launch sat_cdcl_solve_assumptions kernel: {e}"
            ))
        })?;

        self.provider.device().synchronize()?;

        let status = self
            .provider
            .dtoh_scalar_untracked(&ws.out_status, 0)
            .map_err(|e| XlogError::Kernel(format!("Failed to read GPU CDCL status: {e}")))?;
        let error = self
            .provider
            .dtoh_scalar_untracked(&ws.out_error, 0)
            .map_err(|e| XlogError::Kernel(format!("Failed to read GPU CDCL error: {e}")))?;
        let conflicts = self
            .provider
            .dtoh_scalar_untracked(&ws.out_learned_count, 0)
            .map_err(|e| XlogError::Kernel(format!("Failed to read GPU CDCL conflicts: {e}")))?;

        if error != SAT_ERR_OK {
            return match error {
                SAT_ERR_LEARNED_CLAUSES_OVERFLOW => Err(XlogError::CapacityExceeded {
                    context: "GPU CDCL assumption learned clause arena overflow".to_string(),
                    required: u64::from(self.config.max_learned_clauses).saturating_add(1),
                    limit: u64::from(self.config.max_learned_clauses),
                    unit: "learned clauses".to_string(),
                }),
                SAT_ERR_LEARNED_LITS_OVERFLOW => Err(XlogError::CapacityExceeded {
                    context: "GPU CDCL assumption learned literal arena overflow".to_string(),
                    required: u64::from(self.config.max_learned_lits).saturating_add(1),
                    limit: u64::from(self.config.max_learned_lits),
                    unit: "learned literals".to_string(),
                }),
                SAT_ERR_WATCH_OVERFLOW => Err(XlogError::CapacityExceeded {
                    context: "GPU CDCL assumption watch-list arena overflow".to_string(),
                    required: (ws.clause_total_cap as u64).saturating_add(1),
                    limit: ws.clause_total_cap as u64,
                    unit: "clauses".to_string(),
                }),
                other => Err(XlogError::Kernel(format!(
                    "GPU CDCL assumption kernel failed with status={status} error={other}"
                ))),
            };
        }

        match status {
            SAT_STATUS_BUDGET_EXHAUSTED => {
                Ok(GpuCdclAssumptionOutcome::BudgetExhausted { conflicts })
            }
            SAT_STATUS_UNSAT => {
                let core_len = self
                    .provider
                    .dtoh_scalar_untracked(&d_out_core_len, 0)
                    .map_err(|e| {
                        XlogError::Kernel(format!("Failed to read GPU CDCL core length: {e}"))
                    })? as usize;
                if core_len == 0 {
                    return Ok(GpuCdclAssumptionOutcome::Unsat {
                        core: Vec::new(),
                        conflicts,
                    });
                }
                if core_len > alloc_len {
                    return Err(XlogError::Kernel(format!(
                        "GPU CDCL returned core_len={core_len} exceeding buffer len={alloc_len}"
                    )));
                }
                let mut host_core = vec![0i32; alloc_len];
                self.provider
                    .device()
                    .inner()
                    .dtoh_sync_copy_into_slice(&d_out_core, &mut host_core)
                    .map_err(|e| {
                        XlogError::Kernel(format!("Failed to copy GPU CDCL UNSAT core: {e}"))
                    })?;
                let mut core = Vec::with_capacity(core_len);
                for &dimacs in &host_core[..core_len] {
                    if dimacs == 0 || dimacs == i32::MIN {
                        return Err(XlogError::Kernel(format!(
                            "GPU CDCL returned invalid core literal {dimacs}"
                        )));
                    }
                    core.push(crate::Literal::from_dimacs(dimacs));
                }
                Ok(GpuCdclAssumptionOutcome::Unsat { core, conflicts })
            }
            SAT_STATUS_SAT => {
                let expected_vars = num_vars as usize;
                let mut host_assign = vec![0i8; ws.assign.len()];
                self.provider
                    .device()
                    .inner()
                    .dtoh_sync_copy_into_slice(&ws.assign, &mut host_assign)
                    .map_err(|e| {
                        XlogError::Kernel(format!("Failed to copy GPU CDCL assignment: {e}"))
                    })?;
                if host_assign.len() <= expected_vars {
                    return Err(XlogError::Kernel(format!(
                        "GPU CDCL assignment buffer too small: len={} num_vars={expected_vars}",
                        host_assign.len()
                    )));
                }
                let mut assignment = Vec::with_capacity(expected_vars);
                for &val in &host_assign[1..=expected_vars] {
                    assignment.push(val > 0);
                }
                Ok(GpuCdclAssumptionOutcome::Sat {
                    assignment,
                    conflicts,
                })
            }
            other => Err(XlogError::Kernel(format!(
                "GPU CDCL assumption solver returned unknown status {other}"
            ))),
        }
    }

    /// Launch CDCL and return raw device outputs without enforcing SAT/UNSAT on device.
    ///
    /// This is intentionally **not** used in production verifier paths. It exists so tests and
    /// debugging tools can inspect `out_status/out_error` without modifying kernel behavior.
    pub fn solve_raw_with_branch_limit(
        &self,
        cnf: &GpuCnf,
        branch_var_limit: &TrackedCudaSlice<u32>,
    ) -> Result<GpuCdclRawOutput> {
        let compile_needed = self.alloc_u32_scalar(1)?;
        self.solve_raw_with_branch_limit_gated(cnf, &compile_needed, branch_var_limit)
    }

    /// Gated variant of `solve_raw_with_branch_limit`.
    pub fn solve_raw_with_branch_limit_gated(
        &self,
        cnf: &GpuCnf,
        compile_needed: &TrackedCudaSlice<u32>,
        branch_var_limit: &TrackedCudaSlice<u32>,
    ) -> Result<GpuCdclRawOutput> {
        let zero = self.alloc_u32_scalar(0)?;
        let run = self.launch_cdcl_with_decision_ranges_gated(
            cnf,
            compile_needed,
            branch_var_limit,
            &zero,
            &zero,
        )?;
        // Ensure kernel completion so `out_*` are valid for inspection.
        self.provider.device().synchronize()?;

        let GpuCdclRun {
            assignment,
            out_status,
            out_error,
            out_learned_count,
            ..
        } = run;

        Ok(GpuCdclRawOutput {
            assignment,
            out_status,
            out_error,
            out_learned_count,
        })
    }

    /// Launch CDCL and return raw device outputs without enforcing SAT/UNSAT on device, using an
    /// explicit decision variable set:
    /// - decision vars include all `v` in `1..=decision_base_limit[0]` and
    ///   `decision_extra_base[0]..(decision_extra_base[0] + decision_extra_count[0] - 1)`.
    ///
    /// Production verifier paths should prefer `solve_expect_*` methods which enforce results on
    /// GPU without host reads.
    pub fn solve_raw_with_decision_ranges(
        &self,
        cnf: &GpuCnf,
        decision_base_limit: &TrackedCudaSlice<u32>,
        decision_extra_base: &TrackedCudaSlice<u32>,
        decision_extra_count: &TrackedCudaSlice<u32>,
    ) -> Result<GpuCdclRawOutput> {
        let compile_needed = self.alloc_u32_scalar(1)?;
        self.solve_raw_with_decision_ranges_gated(
            cnf,
            &compile_needed,
            decision_base_limit,
            decision_extra_base,
            decision_extra_count,
        )
    }

    /// Gated variant of `solve_raw_with_decision_ranges`.
    pub fn solve_raw_with_decision_ranges_gated(
        &self,
        cnf: &GpuCnf,
        compile_needed: &TrackedCudaSlice<u32>,
        decision_base_limit: &TrackedCudaSlice<u32>,
        decision_extra_base: &TrackedCudaSlice<u32>,
        decision_extra_count: &TrackedCudaSlice<u32>,
    ) -> Result<GpuCdclRawOutput> {
        let run = self.launch_cdcl_with_decision_ranges_gated(
            cnf,
            compile_needed,
            decision_base_limit,
            decision_extra_base,
            decision_extra_count,
        )?;
        // Ensure kernel completion so `out_*` are valid for inspection.
        self.provider.device().synchronize()?;

        let GpuCdclRun {
            assignment,
            out_status,
            out_error,
            out_learned_count,
            ..
        } = run;

        Ok(GpuCdclRawOutput {
            assignment,
            out_status,
            out_error,
            out_learned_count,
        })
    }

    /// Solve and enforce SAT entirely on GPU (no device->host reads).
    pub fn solve_expect_sat(&self, cnf: &GpuCnf) -> Result<TrackedCudaSlice<i8>> {
        let compile_needed = self.alloc_u32_scalar(1)?;
        self.solve_expect_sat_gated(cnf, &compile_needed)
    }

    /// Solve and enforce SAT entirely on GPU (no device->host reads),
    /// skipping all GPU work if `compile_needed` is 0.
    pub fn solve_expect_sat_gated(
        &self,
        cnf: &GpuCnf,
        compile_needed: &TrackedCudaSlice<u32>,
    ) -> Result<TrackedCudaSlice<i8>> {
        self.solve_expect_sat_with_branch_limit_gated(cnf, compile_needed, &cnf.num_vars)
    }

    /// Solve and enforce SAT entirely on GPU (no device->host reads), using an explicit decision
    /// variable set:
    /// - decision vars include all `v` in `1..=decision_base_limit[0]` and
    ///   `decision_extra_base[0]..(decision_extra_base[0] + decision_extra_count[0] - 1)`.
    pub fn solve_expect_sat_with_decision_ranges(
        &self,
        cnf: &GpuCnf,
        decision_base_limit: &TrackedCudaSlice<u32>,
        decision_extra_base: &TrackedCudaSlice<u32>,
        decision_extra_count: &TrackedCudaSlice<u32>,
    ) -> Result<TrackedCudaSlice<i8>> {
        let compile_needed = self.alloc_u32_scalar(1)?;
        self.solve_expect_sat_with_decision_ranges_gated(
            cnf,
            &compile_needed,
            decision_base_limit,
            decision_extra_base,
            decision_extra_count,
        )
    }

    /// Gated variant of `solve_expect_sat_with_decision_ranges`.
    pub fn solve_expect_sat_with_decision_ranges_gated(
        &self,
        cnf: &GpuCnf,
        compile_needed: &TrackedCudaSlice<u32>,
        decision_base_limit: &TrackedCudaSlice<u32>,
        decision_extra_base: &TrackedCudaSlice<u32>,
        decision_extra_count: &TrackedCudaSlice<u32>,
    ) -> Result<TrackedCudaSlice<i8>> {
        #[cfg(debug_assertions)]
        let trace = resolve_bool(None, "XLOG_CDCL_TRACE", false)?;
        #[cfg(debug_assertions)]
        let t0 = std::time::Instant::now();

        let run = self.launch_cdcl_with_decision_ranges_gated(
            cnf,
            compile_needed,
            decision_base_limit,
            decision_extra_base,
            decision_extra_count,
        )?;
        self.require_expected_status(
            &run.out_status,
            &run.out_error,
            SAT_STATUS_SAT,
            "GPU CDCL SAT expectation",
        )?;

        let device = self.provider.device().inner();
        let memory = self.provider.memory();

        let assert_status_fn = device
            .get_func(SAT_MODULE, sat_kernels::SAT_ASSERT_STATUS)
            .ok_or_else(|| XlogError::Kernel("sat_assert_status kernel not found".to_string()))?;
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            assert_status_fn
                .clone()
                .launch(
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (
                        compile_needed,
                        &run.out_status,
                        &run.out_error,
                        SAT_STATUS_SAT,
                    ),
                )
                .map_err(|e| {
                    XlogError::Kernel(format!("Failed to launch sat_assert_status: {}", e))
                })?;
        }
        // Fail-fast if the solver did not produce SAT.
        self.provider.device().synchronize()?;
        #[cfg(debug_assertions)]
        if trace {
            eprintln!("[xlog-solve] cdcl(sat) time: {:?}", t0.elapsed());
        }

        let mut out_ok = memory.alloc::<i32>(1)?;
        let check_fn = device
            .get_func(SAT_MODULE, sat_kernels::SAT_CHECK_MODEL)
            .ok_or_else(|| XlogError::Kernel("sat_check_model kernel not found".to_string()))?;
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            check_fn
                .clone()
                .launch(
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (
                        compile_needed,
                        &cnf.clause_offsets,
                        &cnf.literals,
                        &cnf.num_clauses,
                        &run.assignment,
                        &mut out_ok,
                    ),
                )
                .map_err(|e| {
                    XlogError::Kernel(format!("Failed to launch SAT model check: {}", e))
                })?;
        }

        let assert_ok_fn = device
            .get_func(SAT_MODULE, sat_kernels::SAT_ASSERT_OK)
            .ok_or_else(|| XlogError::Kernel("sat_assert_ok kernel not found".to_string()))?;
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            assert_ok_fn
                .clone()
                .launch(
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (compile_needed, &out_ok),
                )
                .map_err(|e| XlogError::Kernel(format!("Failed to launch sat_assert_ok: {}", e)))?;
        }
        self.provider.device().synchronize()?;
        #[cfg(debug_assertions)]
        if trace {
            eprintln!(
                "[xlog-solve] cdcl(sat)+model_check time: {:?}",
                t0.elapsed()
            );
        }

        Ok(run.assignment)
    }

    /// Solve and enforce SAT entirely on GPU (no device->host reads),
    /// restricting branching to variables in `1..=branch_var_limit[0]`.
    pub fn solve_expect_sat_with_branch_limit(
        &self,
        cnf: &GpuCnf,
        branch_var_limit: &TrackedCudaSlice<u32>,
    ) -> Result<TrackedCudaSlice<i8>> {
        let compile_needed = self.alloc_u32_scalar(1)?;
        self.solve_expect_sat_with_branch_limit_gated(cnf, &compile_needed, branch_var_limit)
    }

    /// Solve and enforce SAT entirely on GPU (no device->host reads),
    /// skipping all GPU work if `compile_needed` is 0, and restricting branching to
    /// variables in `1..=branch_var_limit[0]`.
    pub fn solve_expect_sat_with_branch_limit_gated(
        &self,
        cnf: &GpuCnf,
        compile_needed: &TrackedCudaSlice<u32>,
        branch_var_limit: &TrackedCudaSlice<u32>,
    ) -> Result<TrackedCudaSlice<i8>> {
        let zero = self.alloc_u32_scalar(0)?;
        self.solve_expect_sat_with_decision_ranges_gated(
            cnf,
            compile_needed,
            branch_var_limit,
            &zero,
            &zero,
        )
    }

    /// Solve and enforce UNSAT entirely on GPU (no device->host reads).
    pub fn solve_expect_unsat(&self, cnf: &GpuCnf) -> Result<()> {
        let compile_needed = self.alloc_u32_scalar(1)?;
        self.solve_expect_unsat_gated(cnf, &compile_needed)
    }

    /// Solve and enforce UNSAT entirely on GPU (no device->host reads),
    /// skipping all GPU work if `compile_needed` is 0.
    pub fn solve_expect_unsat_gated(
        &self,
        cnf: &GpuCnf,
        compile_needed: &TrackedCudaSlice<u32>,
    ) -> Result<()> {
        self.solve_expect_unsat_with_branch_limit_gated(cnf, compile_needed, &cnf.num_vars)
    }

    /// Solve and enforce UNSAT entirely on GPU (no device->host reads),
    /// restricting branching to variables in `1..=branch_var_limit[0]`.
    pub fn solve_expect_unsat_with_branch_limit(
        &self,
        cnf: &GpuCnf,
        branch_var_limit: &TrackedCudaSlice<u32>,
    ) -> Result<()> {
        let compile_needed = self.alloc_u32_scalar(1)?;
        self.solve_expect_unsat_with_branch_limit_gated(cnf, &compile_needed, branch_var_limit)
    }

    /// Solve and enforce UNSAT with GPU proof verification, using an explicit decision variable set:
    /// - decision vars include all `v` in `1..=decision_base_limit[0]` and
    ///   `decision_extra_base[0]..(decision_extra_base[0] + decision_extra_count[0] - 1)`.
    pub fn solve_expect_unsat_with_decision_ranges(
        &self,
        cnf: &GpuCnf,
        decision_base_limit: &TrackedCudaSlice<u32>,
        decision_extra_base: &TrackedCudaSlice<u32>,
        decision_extra_count: &TrackedCudaSlice<u32>,
    ) -> Result<()> {
        let compile_needed = self.alloc_u32_scalar(1)?;
        self.solve_expect_unsat_with_decision_ranges_gated(
            cnf,
            &compile_needed,
            decision_base_limit,
            decision_extra_base,
            decision_extra_count,
        )
    }

    /// Solve and enforce UNSAT entirely on GPU (no device->host reads),
    /// skipping all GPU work if `compile_needed` is 0, and restricting branching to
    /// variables in `1..=branch_var_limit[0]`.
    pub fn solve_expect_unsat_with_branch_limit_gated(
        &self,
        cnf: &GpuCnf,
        compile_needed: &TrackedCudaSlice<u32>,
        branch_var_limit: &TrackedCudaSlice<u32>,
    ) -> Result<()> {
        let zero = self.alloc_u32_scalar(0)?;
        self.solve_expect_unsat_with_decision_ranges_gated(
            cnf,
            compile_needed,
            branch_var_limit,
            &zero,
            &zero,
        )
    }

    /// Solve and enforce UNSAT entirely on GPU (no device->host reads), using an explicit decision
    /// variable set:
    /// - decision vars include all `v` in `1..=decision_base_limit[0]` and
    ///   `decision_extra_base[0]..(decision_extra_base[0] + decision_extra_count[0] - 1)`.
    pub fn solve_expect_unsat_with_decision_ranges_gated(
        &self,
        cnf: &GpuCnf,
        compile_needed: &TrackedCudaSlice<u32>,
        decision_base_limit: &TrackedCudaSlice<u32>,
        decision_extra_base: &TrackedCudaSlice<u32>,
        decision_extra_count: &TrackedCudaSlice<u32>,
    ) -> Result<()> {
        #[cfg(debug_assertions)]
        let trace = resolve_bool(None, "XLOG_CDCL_TRACE", false)?;
        #[cfg(debug_assertions)]
        let t0 = std::time::Instant::now();

        let run = self.launch_cdcl_with_decision_ranges_gated(
            cnf,
            compile_needed,
            decision_base_limit,
            decision_extra_base,
            decision_extra_count,
        )?;
        self.require_expected_status(
            &run.out_status,
            &run.out_error,
            SAT_STATUS_UNSAT,
            "GPU CDCL UNSAT expectation",
        )?;

        let device = self.provider.device().inner();
        let memory = self.provider.memory();

        let assert_status_fn = device
            .get_func(SAT_MODULE, sat_kernels::SAT_ASSERT_STATUS)
            .ok_or_else(|| XlogError::Kernel("sat_assert_status kernel not found".to_string()))?;
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            assert_status_fn
                .clone()
                .launch(
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (
                        compile_needed,
                        &run.out_status,
                        &run.out_error,
                        SAT_STATUS_UNSAT,
                    ),
                )
                .map_err(|e| {
                    XlogError::Kernel(format!("Failed to launch sat_assert_status: {}", e))
                })?;
        }
        // Fail-fast if the solver did not produce UNSAT.
        self.provider.device().synchronize()?;
        #[cfg(debug_assertions)]
        if trace {
            eprintln!("[xlog-solve] cdcl(unsat) time: {:?}", t0.elapsed());
        }

        let mut out_ok = memory.alloc::<i32>(1)?;
        self.provider
            .htod_launch_metadata_sync_copy_into(&[1i32], &mut out_ok)
            .map_err(|e| XlogError::Kernel(format!("Failed to init proof out_ok: {}", e)))?;

        // sat_proof_check uses scratch buffers sized to `scratch_cap` per verifier block. To keep
        // proof checking fast on large instances, allocate multiple scratch regions and verify
        // learned clauses in parallel across blocks.
        let scratch_cap_u32 = cnf
            .var_cap
            .checked_add(1)
            .ok_or_else(|| XlogError::Kernel("Proof scratch capacity overflow".to_string()))?;
        let scratch_cap = scratch_cap_u32 as usize;

        let mut proof_blocks: usize = 1;
        let mut scratch_a = None;
        let mut scratch_b = None;
        let mut scratch_map = None;
        let mut last_alloc_err: Option<XlogError> = None;
        for blocks in [512usize, 256, 128, 64, 32, 16, 8, 4, 2, 1] {
            let len = match scratch_cap.checked_mul(blocks) {
                Some(v) => v,
                None => {
                    last_alloc_err = Some(XlogError::Kernel(
                        "Proof scratch allocation length overflow".to_string(),
                    ));
                    continue;
                }
            };

            let a = match memory.alloc::<i32>(len) {
                Ok(buf) => buf,
                Err(e) => {
                    last_alloc_err = Some(e);
                    continue;
                }
            };
            let b = match memory.alloc::<i32>(len) {
                Ok(buf) => buf,
                Err(e) => {
                    last_alloc_err = Some(e);
                    // Drop `a` before retrying with a smaller configuration.
                    drop(a);
                    continue;
                }
            };
            let m = match memory.alloc::<u32>(len) {
                Ok(buf) => buf,
                Err(e) => {
                    last_alloc_err = Some(e);
                    drop(a);
                    drop(b);
                    continue;
                }
            };

            proof_blocks = blocks;
            scratch_a = Some(a);
            scratch_b = Some(b);
            scratch_map = Some(m);
            break;
        }
        let scratch_a = scratch_a.ok_or_else(|| {
            last_alloc_err.unwrap_or_else(|| {
                XlogError::Kernel("Failed to allocate proof scratch buffers".to_string())
            })
        })?;
        let scratch_b = scratch_b
            .ok_or_else(|| XlogError::Kernel("Missing proof scratch buffer".to_string()))?;
        let mut scratch_map = scratch_map
            .ok_or_else(|| XlogError::Kernel("Missing proof scratch map buffer".to_string()))?;
        device
            .memset_zeros(&mut scratch_map)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero proof scratch map: {}", e)))?;
        #[cfg(debug_assertions)]
        if trace {
            eprintln!("[xlog-solve] proof_check blocks: {}", proof_blocks);
        }
        #[cfg(debug_assertions)]
        let t_mark = std::time::Instant::now();

        let needed_cap_u32 = self.config.max_learned_clauses;
        let needed_cap = needed_cap_u32 as usize;
        let mut needed = memory.alloc::<u8>(needed_cap)?;
        device
            .memset_zeros(&mut needed)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero proof needed mask: {}", e)))?;

        let mark_needed_fn = device
            .get_func(SAT_MODULE, sat_kernels::SAT_PROOF_MARK_NEEDED)
            .ok_or_else(|| {
                XlogError::Kernel("sat_proof_mark_needed kernel not found".to_string())
            })?;
        let mut mark_params: Vec<*mut c_void> = vec![
            compile_needed.as_kernel_param(),
            (&cnf.num_clauses).as_kernel_param(),
            (&run.out_learned_count).as_kernel_param(),
            (&run.proof_offsets).as_kernel_param(),
            (&run.proof_data).as_kernel_param(),
            needed_cap_u32.as_kernel_param(),
            (&needed).as_kernel_param(),
        ];
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            mark_needed_fn
                .clone()
                .launch(
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    &mut mark_params,
                )
                .map_err(|e| {
                    XlogError::Kernel(format!("Failed to launch sat_proof_mark_needed: {}", e))
                })?;
        }
        self.provider.device().synchronize()?;
        #[cfg(debug_assertions)]
        if trace {
            eprintln!(
                "[xlog-solve] proof_mark_needed time: {:?}",
                t_mark.elapsed()
            );
        }

        let proof_fn = device
            .get_func(SAT_MODULE, sat_kernels::SAT_PROOF_CHECK)
            .ok_or_else(|| XlogError::Kernel("sat_proof_check kernel not found".to_string()))?;
        #[cfg(debug_assertions)]
        let t_proof = std::time::Instant::now();
        let proof_blocks_u32 = u32::try_from(proof_blocks)
            .map_err(|_| XlogError::Kernel("Proof check grid dim exceeds u32::MAX".to_string()))?;
        let mut proof_params: Vec<*mut c_void> = vec![
            compile_needed.as_kernel_param(),
            (&cnf.clause_offsets).as_kernel_param(),
            (&cnf.literals).as_kernel_param(),
            (&cnf.num_clauses).as_kernel_param(),
            (&run.learned_offsets).as_kernel_param(),
            (&run.learned_lits).as_kernel_param(),
            (&run.out_learned_count).as_kernel_param(),
            (&run.proof_offsets).as_kernel_param(),
            (&run.proof_data).as_kernel_param(),
            (&needed).as_kernel_param(),
            needed_cap_u32.as_kernel_param(),
            (&scratch_a).as_kernel_param(),
            (&scratch_b).as_kernel_param(),
            (&scratch_map).as_kernel_param(),
            scratch_cap_u32.as_kernel_param(),
            (&out_ok).as_kernel_param(),
        ];
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            proof_fn
                .clone()
                .launch(
                    LaunchConfig {
                        grid_dim: (proof_blocks_u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    &mut proof_params,
                )
                .map_err(|e| {
                    XlogError::Kernel(format!("Failed to launch SAT proof check: {}", e))
                })?;
        }

        let assert_ok_fn = device
            .get_func(SAT_MODULE, sat_kernels::SAT_ASSERT_OK)
            .ok_or_else(|| XlogError::Kernel("sat_assert_ok kernel not found".to_string()))?;
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            assert_ok_fn
                .clone()
                .launch(
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (compile_needed, &out_ok),
                )
                .map_err(|e| XlogError::Kernel(format!("Failed to launch sat_assert_ok: {}", e)))?;
        }
        self.provider.device().synchronize()?;
        #[cfg(debug_assertions)]
        if trace {
            eprintln!("[xlog-solve] proof_check time: {:?}", t_proof.elapsed());
            eprintln!(
                "[xlog-solve] cdcl(unsat)+proof_check time: {:?}",
                t0.elapsed()
            );
        }

        Ok(())
    }

    // ── Workspace-reuse variants ──────────────────────────────────────────

    /// Solve and enforce UNSAT entirely on GPU using a pre-allocated workspace,
    /// restricting branching to variables in `1..=branch_var_limit[0]`.
    pub fn solve_expect_unsat_with_branch_limit_ws(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        branch_var_limit: &TrackedCudaSlice<u32>,
    ) -> Result<()> {
        let compile_needed = self.alloc_u32_scalar(1)?;
        self.solve_expect_unsat_with_branch_limit_gated_ws(
            ws,
            cnf,
            &compile_needed,
            branch_var_limit,
        )
    }

    /// Gated workspace variant: solve and enforce UNSAT entirely on GPU,
    /// restricting branching to variables in `1..=branch_var_limit[0]`.
    /// Skips all GPU work if `compile_needed` is 0.
    pub fn solve_expect_unsat_with_branch_limit_gated_ws(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        compile_needed: &TrackedCudaSlice<u32>,
        branch_var_limit: &TrackedCudaSlice<u32>,
    ) -> Result<()> {
        let zero = self.alloc_u32_scalar(0)?;
        self.solve_expect_unsat_with_decision_ranges_gated_ws(
            ws,
            cnf,
            compile_needed,
            branch_var_limit,
            &zero,
            &zero,
        )
    }

    /// Solve and enforce UNSAT entirely on GPU using a pre-allocated workspace,
    /// with explicit decision variable ranges.
    pub fn solve_expect_unsat_with_decision_ranges_ws(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        decision_base_limit: &TrackedCudaSlice<u32>,
        decision_extra_base: &TrackedCudaSlice<u32>,
        decision_extra_count: &TrackedCudaSlice<u32>,
    ) -> Result<()> {
        let compile_needed = self.alloc_u32_scalar(1)?;
        self.solve_expect_unsat_with_decision_ranges_gated_ws(
            ws,
            cnf,
            &compile_needed,
            decision_base_limit,
            decision_extra_base,
            decision_extra_count,
        )
    }

    /// Gated workspace variant (LEAF): solve and enforce UNSAT entirely on GPU
    /// using a pre-allocated workspace, with explicit decision variable ranges.
    /// Skips all GPU work if `compile_needed` is 0.
    ///
    /// This is the leaf implementation for all `_ws` UNSAT methods. It:
    /// 1. Launches CDCL via `launch_cdcl_with_workspace_gated`
    /// 2. Asserts UNSAT status on GPU
    /// 3. Verifies the UNSAT proof on GPU (sat_proof_mark_needed + sat_proof_check + sat_assert_ok)
    pub fn solve_expect_unsat_with_decision_ranges_gated_ws(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        compile_needed: &TrackedCudaSlice<u32>,
        decision_base_limit: &TrackedCudaSlice<u32>,
        decision_extra_base: &TrackedCudaSlice<u32>,
        decision_extra_count: &TrackedCudaSlice<u32>,
    ) -> Result<()> {
        self.solve_expect_unsat_with_decision_ranges_gated_ws_inner(
            ws,
            cnf,
            compile_needed,
            decision_base_limit,
            decision_extra_base,
            decision_extra_count,
            false,
        )
    }

    /// Solve and enforce UNSAT on GPU while importing the current workspace learned arena.
    ///
    /// The imported learned count is read from `ws.out_learned_count` on device. Callers must only
    /// use this when the imported learned clauses are valid for `cnf`.
    pub fn solve_expect_unsat_with_branch_limit_ws_importing_learned(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        branch_var_limit: &TrackedCudaSlice<u32>,
    ) -> Result<()> {
        let compile_needed = self.alloc_u32_scalar(1)?;
        let zero = self.alloc_u32_scalar(0)?;
        self.solve_expect_unsat_with_decision_ranges_gated_ws_inner(
            ws,
            cnf,
            &compile_needed,
            branch_var_limit,
            &zero,
            &zero,
            true,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the workspace UNSAT operation preserves the exact kernel decision-range contract and learned-arena mode"
    )]
    fn solve_expect_unsat_with_decision_ranges_gated_ws_inner(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        compile_needed: &TrackedCudaSlice<u32>,
        decision_base_limit: &TrackedCudaSlice<u32>,
        decision_extra_base: &TrackedCudaSlice<u32>,
        decision_extra_count: &TrackedCudaSlice<u32>,
        import_existing_learned: bool,
    ) -> Result<()> {
        #[cfg(debug_assertions)]
        let trace = resolve_bool(None, "XLOG_CDCL_TRACE", false)?;
        #[cfg(debug_assertions)]
        let t0 = std::time::Instant::now();

        self.launch_cdcl_with_workspace_gated(
            ws,
            cnf,
            compile_needed,
            decision_base_limit,
            decision_extra_base,
            decision_extra_count,
            import_existing_learned,
        )?;
        self.require_expected_status(
            &ws.out_status,
            &ws.out_error,
            SAT_STATUS_UNSAT,
            "GPU CDCL workspace UNSAT expectation",
        )?;

        let device = self.provider.device().inner();
        let memory = self.provider.memory();

        let assert_status_fn = device
            .get_func(SAT_MODULE, sat_kernels::SAT_ASSERT_STATUS)
            .ok_or_else(|| XlogError::Kernel("sat_assert_status kernel not found".to_string()))?;
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            assert_status_fn
                .clone()
                .launch(
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (
                        compile_needed,
                        &ws.out_status,
                        &ws.out_error,
                        SAT_STATUS_UNSAT,
                    ),
                )
                .map_err(|e| {
                    XlogError::Kernel(format!("Failed to launch sat_assert_status: {}", e))
                })?;
        }
        // Fail-fast if the solver did not produce UNSAT.
        self.provider.device().synchronize()?;
        #[cfg(debug_assertions)]
        if trace {
            eprintln!("[xlog-solve] cdcl_ws(unsat) time: {:?}", t0.elapsed());
        }

        let mut out_ok = memory.alloc::<i32>(1)?;
        self.provider
            .htod_launch_metadata_sync_copy_into(&[1i32], &mut out_ok)
            .map_err(|e| XlogError::Kernel(format!("Failed to init proof out_ok: {}", e)))?;

        // sat_proof_check uses scratch buffers sized to `scratch_cap` per verifier block. To keep
        // proof checking fast on large instances, allocate multiple scratch regions and verify
        // learned clauses in parallel across blocks.
        let scratch_cap_u32 = cnf
            .var_cap
            .checked_add(1)
            .ok_or_else(|| XlogError::Kernel("Proof scratch capacity overflow".to_string()))?;
        let scratch_cap = scratch_cap_u32 as usize;

        let mut proof_blocks: usize = 1;
        let mut scratch_a = None;
        let mut scratch_b = None;
        let mut scratch_map = None;
        let mut last_alloc_err: Option<XlogError> = None;
        for blocks in [512usize, 256, 128, 64, 32, 16, 8, 4, 2, 1] {
            let len = match scratch_cap.checked_mul(blocks) {
                Some(v) => v,
                None => {
                    last_alloc_err = Some(XlogError::Kernel(
                        "Proof scratch allocation length overflow".to_string(),
                    ));
                    continue;
                }
            };

            let a = match memory.alloc::<i32>(len) {
                Ok(buf) => buf,
                Err(e) => {
                    last_alloc_err = Some(e);
                    continue;
                }
            };
            let b = match memory.alloc::<i32>(len) {
                Ok(buf) => buf,
                Err(e) => {
                    last_alloc_err = Some(e);
                    // Drop `a` before retrying with a smaller configuration.
                    drop(a);
                    continue;
                }
            };
            let m = match memory.alloc::<u32>(len) {
                Ok(buf) => buf,
                Err(e) => {
                    last_alloc_err = Some(e);
                    drop(a);
                    drop(b);
                    continue;
                }
            };

            proof_blocks = blocks;
            scratch_a = Some(a);
            scratch_b = Some(b);
            scratch_map = Some(m);
            break;
        }
        let scratch_a = scratch_a.ok_or_else(|| {
            last_alloc_err.unwrap_or_else(|| {
                XlogError::Kernel("Failed to allocate proof scratch buffers".to_string())
            })
        })?;
        let scratch_b = scratch_b
            .ok_or_else(|| XlogError::Kernel("Missing proof scratch buffer".to_string()))?;
        let mut scratch_map = scratch_map
            .ok_or_else(|| XlogError::Kernel("Missing proof scratch map buffer".to_string()))?;
        device
            .memset_zeros(&mut scratch_map)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero proof scratch map: {}", e)))?;
        #[cfg(debug_assertions)]
        if trace {
            eprintln!("[xlog-solve] proof_check_ws blocks: {}", proof_blocks);
        }
        #[cfg(debug_assertions)]
        let t_mark = std::time::Instant::now();

        let needed_cap_u32 = self.config.max_learned_clauses;
        let needed_cap = needed_cap_u32 as usize;
        let mut needed = memory.alloc::<u8>(needed_cap)?;
        device
            .memset_zeros(&mut needed)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero proof needed mask: {}", e)))?;

        let mark_needed_fn = device
            .get_func(SAT_MODULE, sat_kernels::SAT_PROOF_MARK_NEEDED)
            .ok_or_else(|| {
                XlogError::Kernel("sat_proof_mark_needed kernel not found".to_string())
            })?;
        let mut mark_params: Vec<*mut c_void> = vec![
            compile_needed.as_kernel_param(),
            (&cnf.num_clauses).as_kernel_param(),
            (&ws.out_learned_count).as_kernel_param(),
            (&ws.proof_offsets).as_kernel_param(),
            (&ws.proof_data).as_kernel_param(),
            needed_cap_u32.as_kernel_param(),
            (&needed).as_kernel_param(),
        ];
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            mark_needed_fn
                .clone()
                .launch(
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    &mut mark_params,
                )
                .map_err(|e| {
                    XlogError::Kernel(format!("Failed to launch sat_proof_mark_needed: {}", e))
                })?;
        }
        self.provider.device().synchronize()?;
        #[cfg(debug_assertions)]
        if trace {
            eprintln!(
                "[xlog-solve] proof_mark_needed_ws time: {:?}",
                t_mark.elapsed()
            );
        }

        let proof_fn = device
            .get_func(SAT_MODULE, sat_kernels::SAT_PROOF_CHECK)
            .ok_or_else(|| XlogError::Kernel("sat_proof_check kernel not found".to_string()))?;
        #[cfg(debug_assertions)]
        let t_proof = std::time::Instant::now();
        let proof_blocks_u32 = u32::try_from(proof_blocks)
            .map_err(|_| XlogError::Kernel("Proof check grid dim exceeds u32::MAX".to_string()))?;
        let mut proof_params: Vec<*mut c_void> = vec![
            compile_needed.as_kernel_param(),
            (&cnf.clause_offsets).as_kernel_param(),
            (&cnf.literals).as_kernel_param(),
            (&cnf.num_clauses).as_kernel_param(),
            (&ws.learned_offsets).as_kernel_param(),
            (&ws.learned_lits).as_kernel_param(),
            (&ws.out_learned_count).as_kernel_param(),
            (&ws.proof_offsets).as_kernel_param(),
            (&ws.proof_data).as_kernel_param(),
            (&needed).as_kernel_param(),
            needed_cap_u32.as_kernel_param(),
            (&scratch_a).as_kernel_param(),
            (&scratch_b).as_kernel_param(),
            (&scratch_map).as_kernel_param(),
            scratch_cap_u32.as_kernel_param(),
            (&out_ok).as_kernel_param(),
        ];
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            proof_fn
                .clone()
                .launch(
                    LaunchConfig {
                        grid_dim: (proof_blocks_u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    &mut proof_params,
                )
                .map_err(|e| {
                    XlogError::Kernel(format!("Failed to launch SAT proof check: {}", e))
                })?;
        }

        let assert_ok_fn = device
            .get_func(SAT_MODULE, sat_kernels::SAT_ASSERT_OK)
            .ok_or_else(|| XlogError::Kernel("sat_assert_ok kernel not found".to_string()))?;
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            assert_ok_fn
                .clone()
                .launch(
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (compile_needed, &out_ok),
                )
                .map_err(|e| XlogError::Kernel(format!("Failed to launch sat_assert_ok: {}", e)))?;
        }
        self.provider.device().synchronize()?;
        #[cfg(debug_assertions)]
        if trace {
            eprintln!("[xlog-solve] proof_check_ws time: {:?}", t_proof.elapsed());
            eprintln!(
                "[xlog-solve] cdcl_ws(unsat)+proof_check time: {:?}",
                t0.elapsed()
            );
        }

        Ok(())
    }
}
