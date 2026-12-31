use super::assumptions::AssumptionReport;
use super::{
    GpuCdclSolver, GpuCdclWorkspace, SAT_STATUS_BUDGET_EXHAUSTED, SAT_STATUS_SAT,
    SAT_STATUS_TRIMMED, SAT_STATUS_UNSAT,
};
use crate::{GpuCnf, Literal};
use xlog_core::{Result, XlogError};

/// Result of minimizing a set of assumptions against a fixed base formula.
///
/// Conflict counts include the initial solve and all deletion checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuMusOutcome {
    /// All assumptions hold in the returned model.
    Sat {
        /// Assignment in zero-based variable order.
        assignment: Vec<bool>,
        /// Total conflicts.
        conflicts: u64,
    },
    /// The core is unsatisfiable and deleting any one member makes it satisfiable.
    Minimal {
        /// An inclusion-minimal subset of the input. Empty for an unsatisfiable base.
        core: Vec<Literal>,
        /// Total conflicts.
        conflicts: u64,
    },
    /// The budget ran out after unsatisfiability was established.
    TrimmedWithinBudget {
        /// Last proven unsatisfiable subset. Some members may be redundant.
        core: Vec<Literal>,
        /// Total conflicts.
        conflicts: u64,
    },
    /// The initial solve stopped before establishing satisfiability or unsatisfiability.
    BudgetExhausted {
        /// Total conflicts.
        conflicts: u64,
    },
}

impl GpuCdclSolver {
    /// Extract an inclusion-minimal unsatisfiable subset (MUS) of `assumptions`.
    ///
    /// The base CNF stays on the device. One initial solve and at most one deletion
    /// check per member of its core reuse the same workspace. The conflict budget
    /// spans all trials in one launch, with zero meaning unlimited. Capacity and device failures
    /// propagate as errors. Minimality is by inclusion, with no cardinality guarantee.
    pub fn extract_mus_ws(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        num_vars: u32,
        assumptions: &[Literal],
        max_conflicts: u32,
    ) -> Result<GpuMusOutcome> {
        let report = self.host_assumptions(ws, cnf, num_vars, assumptions, max_conflicts, true)?;
        report.into_mus(|| self.read_assignment(ws, num_vars))
    }
}

impl AssumptionReport {
    fn into_mus(
        self,
        read_assignment: impl FnOnce() -> Result<Vec<bool>>,
    ) -> Result<GpuMusOutcome> {
        let conflicts = self.conflicts;
        match self.status {
            SAT_STATUS_SAT => Ok(GpuMusOutcome::Sat {
                assignment: read_assignment()?,
                conflicts,
            }),
            SAT_STATUS_UNSAT => Ok(GpuMusOutcome::Minimal {
                core: self.core,
                conflicts,
            }),
            SAT_STATUS_TRIMMED if !self.core.is_empty() => Ok(GpuMusOutcome::TrimmedWithinBudget {
                core: self.core,
                conflicts,
            }),
            SAT_STATUS_BUDGET_EXHAUSTED => Ok(GpuMusOutcome::BudgetExhausted { conflicts }),
            other => Err(XlogError::Kernel(format!(
                "Invalid GPU minimization status {other}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_proven_unsatisfiable_base_has_an_empty_minimal_core() {
        let conflicts = u64::from(u32::MAX) + 1;
        let decode = |status, core| {
            AssumptionReport {
                status,
                conflicts,
                core,
            }
            .into_mus(|| panic!("assignments are only valid for SAT"))
        };
        assert_eq!(
            decode(SAT_STATUS_UNSAT, vec![]).unwrap(),
            GpuMusOutcome::Minimal {
                core: vec![],
                conflicts
            }
        );
        assert_eq!(
            decode(SAT_STATUS_BUDGET_EXHAUSTED, vec![]).unwrap(),
            GpuMusOutcome::BudgetExhausted { conflicts }
        );
        let core = vec![Literal::negative(1)];
        assert_eq!(
            decode(SAT_STATUS_TRIMMED, core.clone()).unwrap(),
            GpuMusOutcome::TrimmedWithinBudget { core, conflicts }
        );
        assert!(decode(SAT_STATUS_TRIMMED, vec![]).is_err());
        assert!(decode(-1, vec![]).is_err());
    }

    #[test]
    fn a_failed_model_read_does_not_return_sat() {
        let report = AssumptionReport {
            status: SAT_STATUS_SAT,
            conflicts: 0,
            core: vec![],
        };
        let outcome = report.into_mus(|| Err(XlogError::Kernel("assignment read failed".into())));
        assert!(matches!(outcome, Err(XlogError::Kernel(_))));
    }
}
