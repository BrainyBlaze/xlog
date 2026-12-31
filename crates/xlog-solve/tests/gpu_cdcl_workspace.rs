mod common;

use common::try_provider;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use xlog_core::{ScalarType, Schema};
use xlog_cuda::{CudaBuffer, CudaKernelProvider};
use xlog_solve::GpuDeviceMus;

use xlog_solve::{
    Clause, GpuCdclAssumptionOutcome, GpuCdclConfig, GpuCdclOutcome, GpuCdclSolver, GpuCnf,
    GpuMusOutcome, GpuSolverProductionAdapter, Literal, SolveInstance,
};

/// Serializes the tests in this binary. Concurrent CDCL solves from
/// parallel test threads share one CUDA context and interleave on the
/// solver launch path; measured on an A40, that intermittently corrupts
/// a sibling's status readback (expected 0, observed 511). One solve at
/// a time keeps each workspace's status channel unambiguous.
fn solver_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[test]
fn watch_propagation_crosses_chunk_boundaries() -> xlog_core::Result<()> {
    let _guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return Ok(());
    };
    let solver = GpuCdclSolver::new(provider.clone(), GpuCdclConfig::default());
    let mut ws = solver.new_workspace(514, 514)?;
    let root = Literal::positive(0);
    for width in [1, 255, 256, 257, 513] {
        // A root unit activates one watch list. Its last chunk must enqueue
        // every remaining implication, even if it contains just one node.
        let mut clauses = vec![Clause::new(vec![root])];
        clauses.extend((1..=width).map(|v| Clause::new(vec![root.negate(), Literal::positive(v)])));
        let vars = width + 1;
        let instance = SolveInstance::new(vars, clauses);
        let cnf = GpuCnf::from_host(&instance, &provider)?;
        let result = solver.solve_cnf_ws(&mut ws, &cnf, vars, vars, 0)?;
        let GpuCdclOutcome::Sat { assignment, .. } = result else {
            panic!("expected SAT with {width} watchers, got {result:?}");
        };
        assert!(instance.is_satisfied(&assignment));

        let denied = Literal::negative(1);
        let result = solver.solve_assumptions_ws(&mut ws, &cnf, vars, &[denied], 0)?;
        assert!(matches!(result, GpuCdclAssumptionOutcome::Unsat { core, .. } if core == [denied]));
    }
    Ok(())
}

#[test]
fn shared_workspace_checks_learned_and_proof_storage_independently() -> xlog_core::Result<()> {
    let _guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return Ok(());
    };
    let instance = SolveInstance::new(1, vec![Clause::new(vec![Literal::positive(0)])]);
    let cnf = GpuCnf::from_host(&instance, &provider)?;
    let mut config = GpuCdclConfig::default();
    config.max_learned_clauses = 2;
    config.max_learned_lits = 4;
    config.max_proof_u32 = 8;
    let owner = GpuCdclSolver::new(provider.clone(), config);
    let mut ws = owner.new_workspace(1, 16)?;

    // Spare base capacity lets the combined watch-list check pass in all cases.
    let mut larger = config;
    larger.max_learned_clauses += 1;
    let solver = GpuCdclSolver::new(provider.clone(), larger);
    assert!(matches!(
        solver.solve_assumptions_ws(&mut ws, &cnf, 1, &[], 0),
        Err(xlog_core::XlogError::CapacityExceeded {
            required: 3,
            limit: 2,
            ..
        })
    ));
    larger = config;
    larger.max_learned_lits += 1;
    let solver = GpuCdclSolver::new(provider.clone(), larger);
    assert!(matches!(
        solver.extract_mus_ws(&mut ws, &cnf, 1, &[], 0),
        Err(xlog_core::XlogError::CapacityExceeded {
            required: 5,
            limit: 4,
            ..
        })
    ));
    larger = config;
    larger.max_proof_u32 += 1;
    let solver = GpuCdclSolver::new(provider, larger);
    assert!(matches!(
        solver.solve_cnf_ws(&mut ws, &cnf, 1, 1, 0),
        Err(xlog_core::XlogError::CapacityExceeded {
            required: 9,
            limit: 8,
            ..
        })
    ));
    assert!(matches!(
        owner.solve_assumptions_ws(&mut ws, &cnf, 1, &[], 0)?,
        GpuCdclAssumptionOutcome::Sat { .. }
    ));
    Ok(())
}

fn assumption_column(
    provider: &CudaKernelProvider,
    data: &[i32],
    count: u32,
) -> xlog_core::Result<CudaBuffer> {
    let bytes: Vec<_> = data.iter().flat_map(|x| x.to_ne_bytes()).collect();
    let mut buffer = provider.create_buffer_from_slices(
        &[&bytes],
        Schema::new(vec![("literal".to_string(), ScalarType::I32)]),
    )?;
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&[count], buffer.num_rows_device_mut())
        .expect("logical assumption count");
    Ok(buffer)
}

fn check_device_core(
    provider: &CudaKernelProvider,
    result: &GpuDeviceMus,
    status: i32,
    error: i32,
    expected: &[i32],
) -> xlog_core::Result<()> {
    assert_eq!(provider.dtoh_scalar_untracked(&result.status, 0)?, status);
    assert_eq!(provider.dtoh_scalar_untracked(&result.error, 0)?, error);
    let len = provider.dtoh_scalar_untracked(&result.core_len, 0)? as usize;
    assert_eq!(len, expected.len());
    let mut actual = vec![0; result.core.len()];
    provider
        .device()
        .inner()
        .dtoh_sync_copy_into_slice(&result.core, &mut actual)
        .expect("core readback after measurement");
    assert!(actual[len..].iter().all(|&x| x == 0));
    actual[..len].sort_unstable();
    assert_eq!(&actual[..len], expected);
    Ok(())
}

fn retained_literal_input(provider: &CudaKernelProvider) -> xlog_core::Result<CudaBuffer> {
    let schema = Schema::new(vec![
        ("batch".into(), ScalarType::U32),
        ("literal".into(), ScalarType::I32),
    ])
    .with_sort_labels(vec!["batch".into(), "signed".into()])
    .expect("one sort label per column");
    let batches = [1u32; 4].map(u32::to_ne_bytes).concat();
    let data = [5i32, 2, -3, 0].map(i32::to_ne_bytes).concat();
    let mut buffer = provider.create_buffer_from_slices(&[&batches, &data], schema)?;
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&[3u32], buffer.num_rows_device_mut())
        .expect("set logical length");
    let col_ptr = *buffer.column(1).unwrap().device_ptr();
    let count_ptr = *buffer.num_rows_device().device_ptr();
    let table = provider.to_dlpack_table(buffer);
    // Populate the legacy host cache before measuring native retention.
    drop(table.column(1)?);
    let allocations = provider.memory().alloc_count();
    let reads = provider.untracked_metadata_dtoh_count();
    assert!(table.retain_owned_column(2).is_err());
    let retained = table.retain_owned_column(1)?;
    assert_eq!(provider.memory().alloc_count(), allocations);
    assert_eq!(provider.untracked_metadata_dtoh_count(), reads);
    assert!(retained.has_shared_storage());
    drop(table);
    assert_eq!(retained.cached_row_count(), None);
    assert_eq!(retained.arity(), 1);
    assert_eq!(retained.schema().column_sort_label(0), Some("signed"));
    assert_eq!(retained.schema().column_index("literal"), Some(0));
    assert_eq!(retained.num_rows(), 4);
    assert_eq!(*retained.column(0).unwrap().device_ptr(), col_ptr);
    assert_eq!(*retained.num_rows_device().device_ptr(), count_ptr);
    Ok(retained)
}

#[test]
fn retained_literals_survive_table_drop_and_match_proof_and_model_checks() -> xlog_core::Result<()>
{
    let _guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return Ok(());
    };
    let retained = retained_literal_input(&provider)?;
    // Once 2 and -3 hold, the four clauses exclude all assignments to
    // variables 1 and 4. The proof requires branching. Variable 5 is unused.
    let clauses = (0..4)
        .map(|pair| {
            Clause::new(vec![
                Literal::negative(1),
                Literal::positive(2),
                Literal::new(0, pair & 1 != 0),
                Literal::new(3, pair & 2 != 0),
            ])
        })
        .collect();
    let instance = SolveInstance::new(5, clauses);
    let cnf = GpuCnf::from_host(&instance, &provider)?;
    let solver = GpuCdclSolver::new(provider.clone(), GpuCdclConfig::default());
    let mut ws = solver.new_workspace(5, 4)?;
    let result = solver.extract_mus_device_ws(&mut ws, &cnf, &retained, 0)?;
    drop(retained);
    let expected = [-3, 2];
    check_device_core(&provider, &result, GpuDeviceMus::MINIMAL, 0, &expected)?;
    assert!(provider.dtoh_scalar_untracked(&result.conflicts, 0)? > 0);

    // Check the obstruction and both deletions with the ordinary CDCL
    // proof and model verifiers, independently of assumption analysis.
    let with_units = |units: &[i32]| {
        let mut formula = instance.clone();
        for &lit in units {
            formula.add_clause(Clause::unit(Literal::from_dimacs(lit)));
        }
        GpuCnf::from_host(&formula, &provider)
    };
    solver.solve_expect_unsat(&with_units(&expected)?)?;
    for lit in expected {
        let _model = solver.solve_expect_sat(&with_units(&[lit])?)?;
    }
    provider.device().synchronize()?;
    Ok(())
}

#[test]
fn retained_literal_column_rejects_foreign_or_invalid_storage() -> xlog_core::Result<()> {
    let _guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return Ok(());
    };
    let original = provider.to_dlpack_table(assumption_column(&provider, &[1, 2], 2)?);
    let tensor = original.column_capacity_for_stream(0, 0)?;
    let imported = provider.from_dlpack_tensors(vec![tensor])?;
    let table = provider.to_dlpack_table(imported);
    assert!(table.retain_owned_column(0).is_err());

    let mut small = assumption_column(&provider, &[1], 1)?;
    small.set_row_capacity(2);
    assert!(provider
        .to_dlpack_table(small)
        .retain_owned_column(0)
        .is_err());
    let mut many = assumption_column(&provider, &[1], 1)?;
    *many.num_rows_device_mut() = provider.memory().alloc::<u32>(2)?;
    assert!(provider
        .to_dlpack_table(many)
        .retain_owned_column(0)
        .is_err());
    Ok(())
}

#[test]
fn device_cores_keep_distinct_storage_and_do_not_transfer_counts_or_payloads(
) -> xlog_core::Result<()> {
    let _guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return Ok(());
    };
    let instance = SolveInstance::new(
        4,
        vec![
            Clause::new(vec![Literal::positive(0)]),
            Clause::new(vec![Literal::negative(1), Literal::negative(2)]),
        ],
    );
    let cnf = GpuCnf::from_host(&instance, &provider)?;
    let solver = GpuCdclSolver::new(provider.clone(), GpuCdclConfig::default());
    let mut ws = solver.new_workspace(4, 2)?;
    // The logical prefix ends before both invalid tail values.
    let first = assumption_column(&provider, &[4, 2, 2, 3, 0, i32::MIN], 4)?;
    let second = assumption_column(&provider, &[1, -1], 2)?;
    let empty = assumption_column(&provider, &[0], 0)?;

    provider.reset_host_transfer_stats();
    provider.reset_final_observation_transfer_stats();
    provider.reset_d2h_transfer_count();
    provider.reset_untracked_metadata_dtoh_count();
    provider.reset_deterministic_d2h_violations();
    provider.enable_strict_deterministic_d2h();
    let a = solver.extract_mus_device_ws(&mut ws, &cnf, &first, 0)?;
    let b = solver.extract_mus_device_ws(&mut ws, &cnf, &second, 0)?;
    let c = solver.extract_mus_device_ws(&mut ws, &cnf, &empty, 0)?;
    provider.disable_strict_deterministic_d2h();
    let transfers = provider.host_transfer_stats();
    let metadata = provider.host_launch_metadata_transfer_stats();
    let observations = provider.final_observation_transfer_stats();
    assert_eq!((transfers.dtoh_calls, transfers.dtoh_bytes), (0, 0));
    assert_eq!((transfers.htod_calls, transfers.htod_bytes), (0, 0));
    assert_eq!((metadata.htod_calls, metadata.htod_bytes), (0, 0));
    assert_eq!((observations.dtoh_calls, observations.dtoh_bytes), (0, 0));
    assert_eq!(provider.untracked_metadata_dtoh_count(), 0);
    assert_eq!(provider.d2h_transfer_count(), 0);
    assert_eq!(provider.deterministic_d2h_violation_count(), 0);

    check_device_core(&provider, &a, GpuDeviceMus::MINIMAL, 0, &[2, 3])?;
    check_device_core(&provider, &b, GpuDeviceMus::MINIMAL, 0, &[-1])?;
    check_device_core(&provider, &c, GpuDeviceMus::SAT, 0, &[])?;
    Ok(())
}

#[test]
fn device_assumptions_validate_the_whole_prefix_before_reporting_unsat() -> xlog_core::Result<()> {
    let _guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return Ok(());
    };
    let instance = SolveInstance::new(1, vec![Clause::new(vec![Literal::positive(0)])]);
    let cnf = GpuCnf::from_host(&instance, &provider)?;
    let solver = GpuCdclSolver::new(provider.clone(), GpuCdclConfig::default());
    let mut ws = solver.new_workspace(1, 1)?;
    for (last, count) in [(0, 3), (i32::MIN, 3), (-2, 3), (2, 3), (1, 4)] {
        let input = assumption_column(&provider, &[1, -1, last], count)?;
        let result = solver.extract_mus_device_ws(&mut ws, &cnf, &input, 0)?;
        check_device_core(
            &provider,
            &result,
            GpuDeviceMus::ERROR,
            GpuDeviceMus::INVALID_INPUT,
            &[],
        )?;
        assert_eq!(provider.dtoh_scalar_untracked(&result.conflicts, 0)?, 0);
    }
    Ok(())
}

#[test]
fn deletion_surfaces_learned_arena_exhaustion_even_with_a_proven_pair() -> xlog_core::Result<()> {
    let _guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return Ok(());
    };
    // Exclude every three-variable assignment. The initial pair is
    // contradictory, and deleting either member requires learning a binary clause.
    let clauses = (0..8)
        .map(|mask| {
            Clause::new(
                (0..3)
                    .map(|v| Literal::new(v, mask & (1 << v) != 0))
                    .collect(),
            )
        })
        .collect();
    let cnf = GpuCnf::from_host(&SolveInstance::new(4, clauses), &provider)?;
    let mut config = GpuCdclConfig::default();
    config.max_learned_lits = 1;
    let solver = GpuCdclSolver::new(provider.clone(), config);
    let mut ws = solver.new_workspace(4, 8)?;
    let pair = [Literal::positive(3), Literal::negative(3)];
    let result = solver.extract_mus_ws(&mut ws, &cnf, 4, &pair, 0);
    assert!(matches!(
        result,
        Err(xlog_core::XlogError::CapacityExceeded { limit: 1, .. })
    ));
    let input = assumption_column(&provider, &[4, -4], 2)?;
    let result = solver.extract_mus_device_ws(&mut ws, &cnf, &input, 0)?;
    check_device_core(
        &provider,
        &result,
        GpuDeviceMus::ERROR,
        GpuDeviceMus::LEARNED_LITS_OVERFLOW,
        &[],
    )?;
    Ok(())
}

#[test]
fn deletion_is_minimal_for_every_two_variable_truth_table_and_assumption_set(
) -> xlog_core::Result<()> {
    let _guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return Ok(());
    };
    let solver = GpuCdclSolver::new(provider.clone(), GpuCdclConfig::default());
    let mut ws = solver.new_workspace(2, 4)?;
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
        let device_cnf = GpuCnf::from_host(&cnf, &provider)?;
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
            let result = solver.extract_mus_ws(&mut ws, &device_cnf, 2, &input, 0)?;
            match result {
                GpuMusOutcome::Sat { assignment, .. } => {
                    assert!(cnf.is_satisfied(&assignment));
                    assert!(input.iter().all(|lit| lit.eval(&assignment)));
                }
                GpuMusOutcome::Minimal { core, .. } => {
                    assert!(core.iter().all(|lit| input.contains(lit)));
                    assert!(!has_model(&core));
                    for index in 0..core.len() {
                        let mut subset = core.clone();
                        subset.remove(index);
                        assert!(has_model(&subset));
                    }
                }
                other => panic!("unlimited minimization returned {other:?}"),
            }
        }
    }
    Ok(())
}

#[test]
fn assumption_queries_minimize_only_unsatisfiable_subsets_on_one_workspace() -> xlog_core::Result<()>
{
    let _guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return Ok(());
    };
    let [x, a, b, spare] = [0, 1, 2, 3].map(Literal::positive);
    let instance = SolveInstance::new(
        4,
        vec![
            Clause::new(vec![x]),
            Clause::new(vec![a.negate(), b.negate()]),
        ],
    );
    let cnf = GpuCnf::from_host(&instance, &provider)?;
    let solver = GpuCdclSolver::new(provider.clone(), GpuCdclConfig::default());
    let mut ws = solver.new_workspace(4, 2)?;
    let ptr = ws.assign_device_ptr();

    let result = solver.extract_mus_ws(&mut ws, &cnf, 4, &[spare, a, b, a], 0)?;
    let GpuMusOutcome::Minimal { core, .. } = result else {
        panic!("expected a minimal core, got {result:?}");
    };
    assert_eq!(core.len(), 2);
    assert!(core.contains(&a) && core.contains(&b));
    let allocations = provider.memory().alloc_count();
    for remaining in core {
        let result = solver.solve_assumptions_ws(&mut ws, &cnf, 4, &[remaining], 0)?;
        let GpuCdclAssumptionOutcome::Sat { assignment, .. } = result else {
            panic!("each single deletion must be SAT, got {result:?}");
        };
        assert!(instance.is_satisfied(&assignment) && remaining.eval(&assignment));
    }

    let pair = [x, x.negate()];
    let raw = solver.solve_assumptions_ws(&mut ws, &cnf, 4, &pair, 0)?;
    assert!(matches!(raw, GpuCdclAssumptionOutcome::Unsat {core, ..} if core == pair));
    let minimal = solver.extract_mus_ws(&mut ws, &cnf, 4, &pair, 0)?;
    assert!(matches!(minimal, GpuMusOutcome::Minimal {core, ..} if core == [x.negate()]));
    let invalid = [x, x.negate(), Literal::positive(4)];
    assert!(matches!(
        solver.solve_assumptions_ws(&mut ws, &cnf, 4, &invalid, 0),
        Err(xlog_core::XlogError::Compilation(_))
    ));
    assert!(solver.extract_mus_ws(&mut ws, &cnf, 3, &pair, 0).is_err());
    let sat = solver.extract_mus_ws(&mut ws, &cnf, 4, &[a, a], 0)?;
    assert!(matches!(sat, GpuMusOutcome::Sat {assignment, ..}
        if instance.is_satisfied(&assignment) && a.eval(&assignment)));
    assert_eq!(ws.assign_device_ptr(), ptr);
    assert_eq!(provider.memory().alloc_count(), allocations);
    Ok(())
}

#[test]
fn assumption_conflict_budget_distinguishes_unknown_from_proven_unsat() -> xlog_core::Result<()> {
    let _guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return Ok(());
    };
    let [x, y, spare] = [0, 1, 2].map(Literal::positive);
    // Exclude every assignment of x and y without introducing a root unit.
    let instance = SolveInstance::new(
        3,
        vec![
            Clause::new(vec![x, y]),
            Clause::new(vec![x, y.negate()]),
            Clause::new(vec![x.negate(), y]),
            Clause::new(vec![x.negate(), y.negate()]),
        ],
    );
    let cnf = GpuCnf::from_host(&instance, &provider)?;
    let solver = GpuCdclSolver::new(provider.clone(), GpuCdclConfig::default());
    let mut ws = solver.new_workspace(3, 4)?;
    assert_eq!(
        solver.extract_mus_ws(&mut ws, &cnf, 3, &[], 1)?,
        GpuMusOutcome::BudgetExhausted { conflicts: 1 }
    );
    let pair = [spare, spare.negate()];
    assert_eq!(
        solver.extract_mus_ws(&mut ws, &cnf, 3, &pair, 1)?,
        GpuMusOutcome::TrimmedWithinBudget {
            core: pair.to_vec(),
            conflicts: 1
        }
    );
    assert!(matches!(solver.extract_mus_ws(&mut ws, &cnf, 3, &pair, 0)?,
        GpuMusOutcome::Minimal { core, .. } if core.is_empty()));

    let input = assumption_column(&provider, &[3, -3], 2)?;
    let none = assumption_column(&provider, &[0], 0)?;
    let unknown = solver.extract_mus_device_ws(&mut ws, &cnf, &none, 1)?;
    let trimmed = solver.extract_mus_device_ws(&mut ws, &cnf, &input, 1)?;
    let base = solver.extract_mus_device_ws(&mut ws, &cnf, &input, 0)?;
    check_device_core(&provider, &unknown, GpuDeviceMus::BUDGET_EXHAUSTED, 0, &[])?;
    check_device_core(
        &provider,
        &trimmed,
        GpuDeviceMus::TRIMMED_WITHIN_BUDGET,
        0,
        &[-3, 3],
    )?;
    check_device_core(&provider, &base, GpuDeviceMus::MINIMAL, 0, &[])?;
    for result in [unknown, trimmed] {
        assert_eq!(provider.dtoh_scalar_untracked(&result.conflicts, 0)?, 1);
    }
    Ok(())
}

/// Two consecutive solves on the same workspace both return UNSAT and reuse
/// the same device buffers (no reallocation).
#[test]
fn test_workspace_reuse_two_solves() {
    let _solver_test_guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return;
    };

    // Trivially UNSAT: (x0) AND (NOT x0)
    let instance = SolveInstance::new(
        1,
        vec![
            Clause::new(vec![Literal::positive(0)]),
            Clause::new(vec![Literal::negative(0)]),
        ],
    );
    let cnf = GpuCnf::from_host(&instance, &provider).expect("GpuCnf upload");

    let config = GpuCdclConfig::default();
    let solver = GpuCdclSolver::new(provider.clone(), config);

    // Create workspace with capacity matching the CNF.
    let mut ws = solver
        .new_workspace(cnf.var_cap, cnf.clause_cap)
        .expect("new_workspace");

    // Record the device pointer of ws.assign before the first solve.
    let assign_ptr_before = ws.assign_device_ptr();

    // Allocate branch_limit = 1 as a GPU scalar.
    let branch_limit = solver_alloc_u32(&provider, 1);

    // First solve: should succeed with UNSAT.
    solver
        .solve_expect_unsat_with_branch_limit_ws(&mut ws, &cnf, &branch_limit)
        .expect("first solve should return UNSAT");

    // Verify workspace buffers were reused (same device pointer).
    let assign_ptr_after_first = ws.assign_device_ptr();
    assert_eq!(
        assign_ptr_before, assign_ptr_after_first,
        "workspace assign buffer was reallocated after first solve"
    );

    // Second solve: should also succeed with UNSAT (kernel reinitializes state).
    solver
        .solve_expect_unsat_with_branch_limit_ws(&mut ws, &cnf, &branch_limit)
        .expect("second solve should return UNSAT");

    // Verify workspace buffers still reused after second solve.
    let assign_ptr_after_second = ws.assign_device_ptr();
    assert_eq!(
        assign_ptr_before, assign_ptr_after_second,
        "workspace assign buffer was reallocated after second solve"
    );
}

/// A workspace with tiny capacity should produce a clean error when given
/// a CNF that exceeds its var_cap.
#[test]
fn test_workspace_capacity_overflow() {
    let _solver_test_guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return;
    };

    let config = GpuCdclConfig::default();
    let solver = GpuCdclSolver::new(provider.clone(), config);

    // Create workspace with tiny capacity: var_cap=1, clause_cap=1.
    let mut ws = solver.new_workspace(1, 1).expect("new_workspace");

    // Build a CNF with var_cap=10, which exceeds workspace var_cap of 1.
    // We need at least 1 clause so the CNF is valid.
    let instance = SolveInstance::new(10, vec![Clause::new(vec![Literal::positive(0)])]);
    let cnf = GpuCnf::from_host(&instance, &provider).expect("GpuCnf upload");

    let branch_limit = solver_alloc_u32(&provider, 1);

    let result = solver.solve_expect_unsat_with_branch_limit_ws(&mut ws, &cnf, &branch_limit);

    assert!(
        result.is_err(),
        "should fail when CNF exceeds workspace capacity"
    );
    let err_msg = format!("{}", result.unwrap_err());
    assert!(
        err_msg.contains("exceeds workspace"),
        "error should mention 'exceeds workspace', got: {}",
        err_msg
    );
}

/// Solve with explicit decision ranges (base limit only, no extra range)
/// returns UNSAT on a trivially unsatisfiable CNF.
#[test]
fn test_workspace_decision_ranges_ws() {
    let _solver_test_guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return;
    };

    // Trivially UNSAT: (x0) AND (NOT x0)
    let instance = SolveInstance::new(
        1,
        vec![
            Clause::new(vec![Literal::positive(0)]),
            Clause::new(vec![Literal::negative(0)]),
        ],
    );
    let cnf = GpuCnf::from_host(&instance, &provider).expect("GpuCnf upload");

    let config = GpuCdclConfig::default();
    let solver = GpuCdclSolver::new(provider.clone(), config);

    let mut ws = solver
        .new_workspace(cnf.var_cap, cnf.clause_cap)
        .expect("new_workspace");

    // decision_base_limit = var_cap (all vars allowed as decisions)
    let decision_base_limit = solver_alloc_u32(&provider, cnf.var_cap as u32);
    // No extra decision range.
    let decision_extra_base = solver_alloc_u32(&provider, 0);
    let decision_extra_count = solver_alloc_u32(&provider, 0);

    solver
        .solve_expect_unsat_with_decision_ranges_ws(
            &mut ws,
            &cnf,
            &decision_base_limit,
            &decision_extra_base,
            &decision_extra_count,
        )
        .expect("decision_ranges_ws should return UNSAT");
}

/// When `compile_needed == 0`, the gated workspace variant early-returns
/// without performing any CDCL work. The workspace buffers remain untouched.
#[test]
fn test_workspace_gated_ws_compile_not_needed() {
    let _solver_test_guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return;
    };

    // Trivially UNSAT: (x0) AND (NOT x0)
    let instance = SolveInstance::new(
        1,
        vec![
            Clause::new(vec![Literal::positive(0)]),
            Clause::new(vec![Literal::negative(0)]),
        ],
    );
    let cnf = GpuCnf::from_host(&instance, &provider).expect("GpuCnf upload");

    let config = GpuCdclConfig::default();
    let solver = GpuCdclSolver::new(provider.clone(), config);

    let mut ws = solver
        .new_workspace(cnf.var_cap, cnf.clause_cap)
        .expect("new_workspace");

    // compile_needed = 0 → kernel early-returns at sat.cu:1137
    let compile_needed = solver_alloc_u32(&provider, 0);
    let branch_limit = solver_alloc_u32(&provider, 1);

    solver
        .solve_expect_unsat_with_branch_limit_gated_ws(
            &mut ws,
            &cnf,
            &compile_needed,
            &branch_limit,
        )
        .expect("gated_ws with compile_needed=0 should succeed (early-return)");
}

#[test]
fn production_adapter_counts_real_gpu_sat_unsat_workspace_paths() {
    let _solver_test_guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return;
    };

    let sat_instance = SolveInstance::new(1, vec![Clause::new(vec![Literal::positive(0)])]);
    let sat_cnf = GpuCnf::from_host(&sat_instance, &provider).expect("SAT GpuCnf upload");

    let unsat_instance = SolveInstance::new(
        1,
        vec![
            Clause::new(vec![Literal::positive(0)]),
            Clause::new(vec![Literal::negative(0)]),
        ],
    );
    let unsat_cnf = GpuCnf::from_host(&unsat_instance, &provider).expect("UNSAT GpuCnf upload");

    let mut adapter = GpuSolverProductionAdapter::new(provider.clone(), GpuCdclConfig::default());
    let mut ws = adapter
        .new_workspace(unsat_cnf.var_cap, unsat_cnf.clause_cap)
        .expect("new production workspace");
    let branch_limit = solver_alloc_u32(&provider, unsat_cnf.var_cap as u32);
    let assign_ptr_before = ws.assign_device_ptr();

    let assignment = adapter
        .solve_expect_sat(&sat_cnf)
        .expect("production adapter SAT solve");
    assert_eq!(assignment.len(), 2);
    adapter
        .solve_expect_unsat(&unsat_cnf)
        .expect("production adapter UNSAT solve");
    adapter
        .solve_expect_unsat_with_branch_limit_ws(&mut ws, &unsat_cnf, &branch_limit)
        .expect("production adapter workspace UNSAT solve");
    assert_eq!(assign_ptr_before, ws.assign_device_ptr());

    let trace = adapter.trace();
    assert_eq!(trace.gpu_cdcl_sat_solves, 1);
    assert_eq!(trace.gpu_cdcl_unsat_solves, 1);
    assert_eq!(trace.gpu_cdcl_workspace_unsat_solves, 1);
}

/// Helper: upload a u32 scalar to the GPU.
fn solver_alloc_u32(
    provider: &Arc<CudaKernelProvider>,
    value: u32,
) -> xlog_cuda::memory::TrackedCudaSlice<u32> {
    let memory = provider.memory();
    let mut slot = memory.alloc::<u32>(1).expect("alloc u32 scalar");
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&[value], &mut slot)
        .expect("upload u32 scalar");
    slot
}
