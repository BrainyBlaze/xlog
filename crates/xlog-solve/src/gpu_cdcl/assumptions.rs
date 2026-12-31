use std::collections::HashSet;

use xlog_core::{Result, XlogError};
use xlog_cuda::memory::TrackedCudaSlice;
use xlog_cuda::CudaKernelProvider;

use super::device::AssumptionQuery;
use super::{
    GpuCdclAssumptionOutcome, GpuCdclSolver, GpuCdclWorkspace, GpuDeviceMus,
    SAT_ERR_LEARNED_CLAUSES_OVERFLOW, SAT_ERR_LEARNED_LITS_OVERFLOW, SAT_ERR_OK,
    SAT_ERR_WATCH_OVERFLOW, SAT_STATUS_BUDGET_EXHAUSTED, SAT_STATUS_SAT, SAT_STATUS_TRIMMED,
    SAT_STATUS_UNSAT,
};
use crate::{GpuCnf, Literal};

fn validate_assumptions(
    assumptions: &[Literal],
    num_vars: u32,
    device_vars: u32,
    var_cap: u32,
) -> Result<()> {
    if num_vars == 0 || num_vars > i32::MAX as u32 || num_vars > var_cap || num_vars != device_vars
    {
        return Err(XlogError::Compilation(format!(
            "invalid assumption variable count {num_vars} for GPU CNF with {device_vars} variables and capacity {var_cap}"
        )));
    }
    if let Some(lit) = assumptions.iter().find(|lit| lit.var >= num_vars) {
        return Err(XlogError::Compilation(format!(
            "assumption variable {} out of range for num_vars={num_vars}",
            lit.var
        )));
    }
    Ok(())
}

pub(super) struct AssumptionBuffers {
    count: TrackedCudaSlice<u32>,
    input: TrackedCudaSlice<i32>,
    output: GpuDeviceMus,
}

impl AssumptionBuffers {
    fn upload(
        slot: &mut Option<Self>,
        provider: &CudaKernelProvider,
        literals: &[Literal],
    ) -> Result<()> {
        let count = u32::try_from(literals.len()).map_err(|_| XlogError::CapacityExceeded {
            context: "GPU CDCL assumption count exceeded u32".into(),
            required: literals.len() as u64,
            limit: u64::from(u32::MAX),
            unit: "assumptions".into(),
        })?;
        let capacity = literals.len().max(1);
        if slot.as_ref().is_none_or(|b| b.input.len() < capacity) {
            // Release scratch before growth so a replacement fits the same memory budget.
            *slot = None;
            *slot = Some(Self {
                count: provider.memory().alloc(1)?,
                input: provider.memory().alloc(capacity)?,
                output: GpuDeviceMus::allocate(provider, capacity)?,
            });
        }
        let buffers = slot.as_mut().expect("assumption buffers allocated above");
        provider.htod_launch_metadata_sync_copy_into(&[count], &mut buffers.count)?;
        if !literals.is_empty() {
            let input: Vec<_> = literals.iter().map(|lit| lit.to_dimacs()).collect();
            provider
                .htod_sync_copy_into_tracked(&input, &mut buffers.input.slice_mut(..input.len()))?;
        }
        Ok(())
    }
}

impl GpuDeviceMus {
    fn read_core(&self, provider: &CudaKernelProvider, input: &[Literal]) -> Result<Vec<Literal>> {
        let len = provider.dtoh_scalar_untracked(&self.core_len, 0)? as usize;
        if len > input.len() || len > self.core.len() {
            return Err(XlogError::Kernel(format!(
                "GPU CDCL returned core length {len} exceeding assumption count {}",
                input.len()
            )));
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut host = vec![0i32; len];
        provider
            .device()
            .inner()
            .dtoh_sync_copy_into_slice(&self.core.slice(..len), &mut host)
            .map_err(|e| XlogError::Kernel(format!("Failed to copy GPU CDCL UNSAT core: {e}")))?;
        decode_core(&host, input.iter().copied().collect())
    }
}

fn decode_core(host: &[i32], mut signs: HashSet<Literal>) -> Result<Vec<Literal>> {
    host.iter()
        .map(|&dimacs| {
            if dimacs == 0 || dimacs == i32::MIN {
                return Err(XlogError::Kernel(format!(
                    "GPU CDCL returned invalid core literal {dimacs}"
                )));
            }
            let lit = Literal::from_dimacs(dimacs);
            if !signs.remove(&lit) {
                return Err(XlogError::Kernel(format!(
                    "GPU CDCL returned a repeated or unknown assumption {dimacs}"
                )));
            }
            Ok(lit)
        })
        .collect()
}

pub(super) struct AssumptionReport {
    pub(super) status: i32,
    pub(super) conflicts: u64,
    pub(super) core: Vec<Literal>,
}

impl GpuCdclSolver {
    /// Solve a GPU-resident CNF under a set of assumptions and extract an
    /// UNSAT core on unsatisfiability, reusing a pre-allocated [`GpuCdclWorkspace`].
    ///
    /// Validates `num_vars` against the logical variable count on the device.
    /// Checks every input literal, deduplicates repetitions and short-circuits
    /// complementary assumptions (`+v` and `-v`) into a two-literal core.
    /// For an inclusion-minimal result use [`Self::extract_mus_ws`].
    /// `max_conflicts == 0` disables the per-call conflict cap. Fixed-capacity
    /// learned-arena overflows surface as typed [`XlogError::CapacityExceeded`].
    pub fn solve_assumptions_ws(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        num_vars: u32,
        assumptions: &[Literal],
        max_conflicts: u32,
    ) -> Result<GpuCdclAssumptionOutcome> {
        let report = self.host_assumptions(ws, cnf, num_vars, assumptions, max_conflicts, false)?;
        let conflicts = u32::try_from(report.conflicts)
            .map_err(|_| XlogError::Kernel("Single CDCL trial exceeded u32 conflicts".into()))?;
        match report.status {
            SAT_STATUS_SAT => Ok(GpuCdclAssumptionOutcome::Sat {
                assignment: self.read_assignment(ws, num_vars)?,
                conflicts,
            }),
            SAT_STATUS_UNSAT => Ok(GpuCdclAssumptionOutcome::Unsat {
                core: report.core,
                conflicts,
            }),
            SAT_STATUS_BUDGET_EXHAUSTED => {
                Ok(GpuCdclAssumptionOutcome::BudgetExhausted { conflicts })
            }
            other => Err(XlogError::Kernel(format!(
                "Invalid GPU assumption status {other}"
            ))),
        }
    }

    pub(super) fn host_assumptions(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        num_vars: u32,
        assumptions: &[Literal],
        max_conflicts: u32,
        minimize: bool,
    ) -> Result<AssumptionReport> {
        self.check_assumption_workspace(ws, cnf)?;
        let actual_vars = self.provider.dtoh_scalar_untracked(&cnf.num_vars, 0)?;
        validate_assumptions(assumptions, num_vars, actual_vars, cnf.var_cap)?;
        AssumptionBuffers::upload(&mut ws.assumption_buffers, &self.provider, assumptions)?;
        self.prepare_assumption_scratch(ws, assumptions.len())?;
        let buffers = ws.assumption_buffers.as_ref().expect("uploaded above");
        let query = AssumptionQuery {
            data: &buffers.input,
            count: &buffers.count,
            capacity: assumptions.len() as u32,
            max_conflicts,
            minimize,
        };
        self.launch_assumptions(ws, cnf, query, &buffers.output)?;
        let output = &buffers.output;
        let status = self.provider.dtoh_scalar_untracked(&output.status, 0)?;
        let error = self.provider.dtoh_scalar_untracked(&output.error, 0)?;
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
        let conflicts = self.provider.dtoh_scalar_untracked(&output.conflicts, 0)?;
        let core = if matches!(status, SAT_STATUS_UNSAT | SAT_STATUS_TRIMMED) {
            output.read_core(&self.provider, assumptions)?
        } else {
            Vec::new()
        };
        Ok(AssumptionReport {
            status,
            conflicts,
            core,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_assumptions_are_checked_before_a_complementary_pair_can_short_circuit() {
        let x = Literal::positive(0);
        let invalid = Literal::positive(1);
        for input in [[x, x.negate(), invalid], [invalid, x, x.negate()]] {
            assert!(matches!(
                validate_assumptions(&input, 1, 1, 1),
                Err(XlogError::Compilation(_))
            ));
        }
        assert!(validate_assumptions(&[x, x, x.negate()], 1, 1, 2).is_ok());
        assert!(validate_assumptions(&[x], 2, 1, 2).is_err());
    }

    #[test]
    fn core_must_be_a_signed_subset_without_duplicates() {
        let signs = HashSet::from([Literal::positive(0), Literal::negative(2)]);
        assert_eq!(
            decode_core(&[-3, 1], signs.clone()).unwrap(),
            [Literal::negative(2), Literal::positive(0)]
        );
        for invalid in [vec![0], vec![i32::MIN], vec![-1], vec![2], vec![1, 1]] {
            assert!(matches!(
                decode_core(&invalid, signs.clone()),
                Err(XlogError::Kernel(_))
            ));
        }
    }
}
