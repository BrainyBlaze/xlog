use super::{
    remaining_conflict_budget, AssumptionVerdict, GpuCdclAssumptionOutcome, GpuCdclSolver,
    GpuCdclWorkspace,
};
use crate::{GpuCnf, Literal};
use xlog_core::Result;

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
    /// spans all calls, with zero meaning unlimited. Capacity and device failures
    /// propagate as errors. Minimality is by inclusion, with no cardinality guarantee.
    pub fn extract_mus_ws(
        &self,
        ws: &mut GpuCdclWorkspace,
        cnf: &GpuCnf,
        num_vars: u32,
        assumptions: &[Literal],
        max_conflicts: u32,
    ) -> Result<GpuMusOutcome> {
        match self.solve_assumptions_ws(ws, cnf, num_vars, assumptions, max_conflicts)? {
            GpuCdclAssumptionOutcome::Sat {
                assignment,
                conflicts,
            } => Ok(GpuMusOutcome::Sat {
                assignment,
                conflicts: u64::from(conflicts),
            }),
            GpuCdclAssumptionOutcome::BudgetExhausted { conflicts } => {
                Ok(GpuMusOutcome::BudgetExhausted {
                    conflicts: u64::from(conflicts),
                })
            }
            GpuCdclAssumptionOutcome::Unsat { core, conflicts } => minimize_core(
                core,
                u64::from(conflicts),
                max_conflicts,
                |trial, budget| self.check_assumptions(ws, cnf, trial, budget),
            ),
        }
    }
}

fn minimize_core(
    mut core: Vec<Literal>,
    mut conflicts: u64,
    max_conflicts: u32,
    mut check: impl FnMut(&[Literal], u32) -> Result<(AssumptionVerdict, u32)>,
) -> Result<GpuMusOutcome> {
    // Deleting a necessary literal stays satisfiable as the core shrinks.
    // Track literals by identity because the kernel can reorder the next core.
    let mut trial = Vec::with_capacity(core.len());
    for candidate in core.clone() {
        if !core.contains(&candidate) {
            continue;
        }
        let Some(budget) = remaining_conflict_budget(max_conflicts, conflicts) else {
            return Ok(GpuMusOutcome::TrimmedWithinBudget { core, conflicts });
        };
        trial.clear();
        trial.extend(core.iter().copied().filter(|&lit| lit != candidate));
        let (verdict, used) = check(&trial, budget)?;
        conflicts += u64::from(used);
        match verdict {
            AssumptionVerdict::Sat => {}
            AssumptionVerdict::Unsat(smaller) => core = smaller,
            AssumptionVerdict::BudgetExhausted => {
                return Ok(GpuMusOutcome::TrimmedWithinBudget { core, conflicts });
            }
        }
    }
    Ok(GpuMusOutcome::Minimal { core, conflicts })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Clause, SolveInstance};
    use xlog_core::XlogError;

    #[test]
    fn deletion_is_minimal_for_every_two_variable_truth_table_and_assumption_set() {
        let literals = [
            Literal::positive(0),
            Literal::negative(0),
            Literal::positive(1),
            Literal::negative(1),
        ];
        let assignments = [[false, false], [false, true], [true, false], [true, true]];
        for excluded in 0..16 {
            // Each clause rules out exactly one assignment.
            let clauses = assignments
                .iter()
                .enumerate()
                .filter(|(i, _)| excluded & (1 << i) != 0)
                .map(|(_, &[x, y])| Clause::new(vec![Literal::new(0, x), Literal::new(1, y)]))
                .collect();
            let cnf = SolveInstance::new(2, clauses);
            let has_model = |assumptions: &[Literal]| {
                assignments
                    .iter()
                    .any(|a| cnf.is_satisfied(a) && assumptions.iter().all(|lit| lit.eval(a)))
            };
            for selected in 0..16 {
                let input: Vec<_> = literals
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| selected & (1 << i) != 0)
                    .map(|(_, &lit)| lit)
                    .collect();
                if has_model(&input) {
                    continue;
                }
                let result = minimize_core(input.clone(), 0, 0, |trial, budget| {
                    assert_eq!(budget, 0);
                    let verdict = if has_model(trial) {
                        AssumptionVerdict::Sat
                    } else {
                        AssumptionVerdict::Unsat(trial.iter().rev().copied().collect())
                    };
                    Ok((verdict, 0))
                })
                .unwrap();
                let GpuMusOutcome::Minimal { core, .. } = result else {
                    panic!("unlimited minimization returned {result:?}");
                };
                assert!(core.iter().all(|lit| input.contains(lit)));
                assert!(!has_model(&core));
                for index in 0..core.len() {
                    let mut subset = core.clone();
                    subset.remove(index);
                    assert!(has_model(&subset));
                }
            }
        }
    }

    #[test]
    fn interrupted_deletion_retains_the_last_proven_core_and_counts_all_conflicts() {
        let [a, b, c, d] = [0, 1, 2, 3].map(Literal::positive);
        let result = minimize_core(vec![a, b, c, d], 2, 5, |trial, budget| {
            if budget == 3 {
                assert_eq!(trial, [b, c, d]);
                return Ok((AssumptionVerdict::Unsat(vec![d, c]), 1));
            }
            assert_eq!(budget, 2);
            assert_eq!(trial, [d]);
            Ok((AssumptionVerdict::BudgetExhausted, 2))
        })
        .unwrap();
        assert_eq!(
            result,
            GpuMusOutcome::TrimmedWithinBudget {
                core: vec![d, c],
                conflicts: 5
            }
        );

        let stopped = minimize_core(vec![a], 1, 1, |_, _| {
            panic!("zero must not disable the cap")
        })
        .unwrap();
        assert_eq!(
            stopped,
            GpuMusOutcome::TrimmedWithinBudget {
                core: vec![a],
                conflicts: 1
            }
        );
        let done = minimize_core(vec![a], 0, 1, |trial, _| {
            assert!(trial.is_empty());
            Ok((AssumptionVerdict::Unsat(vec![]), 1))
        })
        .unwrap();
        assert_eq!(
            done,
            GpuMusOutcome::Minimal {
                core: vec![],
                conflicts: 1
            }
        );
    }

    #[test]
    fn deletion_propagates_solver_failures() {
        let result = minimize_core(vec![Literal::positive(0)], 0, 0, |_, _| {
            Err(XlogError::CapacityExceeded {
                context: "learned clause arena".into(),
                required: 2,
                limit: 1,
                unit: "clauses".into(),
            })
        });
        assert!(matches!(result, Err(XlogError::CapacityExceeded { .. })));
    }
}
