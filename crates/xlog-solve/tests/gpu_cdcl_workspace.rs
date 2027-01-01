mod common;

use common::try_provider;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use xlog_core::{ScalarType, Schema};
use xlog_cuda::{CudaBuffer, CudaKernelProvider};
use xlog_solve::GpuDeviceMus;

use xlog_solve::{
    Clause, GpuCdclAssumptionOutcome, GpuCdclConfig, GpuCdclOutcome, GpuCdclRawOutput,
    GpuCdclSolver, GpuCnf, GpuMusOutcome, GpuSolverProductionAdapter, Literal, SolveInstance,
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

fn without_host_transfers<T>(
    provider: &CudaKernelProvider,
    run: impl FnOnce() -> xlog_core::Result<T>,
) -> xlog_core::Result<T> {
    provider.reset_host_transfer_stats();
    provider.reset_final_observation_transfer_stats();
    provider.reset_d2h_transfer_count();
    provider.reset_untracked_metadata_dtoh_count();
    provider.reset_deterministic_d2h_violations();
    provider.enable_strict_deterministic_d2h();
    let result = run();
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
    result
}

fn length_column(provider: &CudaKernelProvider, lengths: &[u32]) -> xlog_core::Result<CudaBuffer> {
    let bytes: Vec<_> = lengths.iter().flat_map(|x| x.to_ne_bytes()).collect();
    provider.create_buffer_from_slices(
        &[&bytes],
        Schema::new(vec![("length".into(), ScalarType::U32)]),
    )
}

#[derive(Debug, PartialEq, Eq)]
struct CoreRow {
    status: i32,
    error: i32,
    conflicts: u64,
    literals: Vec<i32>,
}

fn read_core_rows(provider: &CudaKernelProvider, result: &GpuDeviceMus) -> Vec<CoreRow> {
    let device = provider.device().inner();
    let status = device.dtoh_sync_copy(&result.status).unwrap();
    let errors = device.dtoh_sync_copy(&result.error).unwrap();
    let conflicts = device.dtoh_sync_copy(&result.conflicts).unwrap();
    let cores = device.dtoh_sync_copy(&result.core).unwrap();
    let lengths = device.dtoh_sync_copy(&result.core_len).unwrap();
    let stride = cores.len() / status.len();
    assert_eq!(cores.len(), stride * status.len());
    status
        .into_iter()
        .enumerate()
        .map(|(i, status)| {
            let row = &cores[i * stride..(i + 1) * stride];
            let (prefix, tail) = row.split_at(lengths[i] as usize);
            assert!(tail.iter().all(|&x| x == 0));
            CoreRow {
                status,
                error: errors[i],
                conflicts: conflicts[i],
                literals: prefix.to_vec(),
            }
        })
        .collect()
}

fn exclude_all_pairs() -> SolveInstance {
    let [x, y] = [0, 1].map(Literal::positive);
    SolveInstance::new(
        3,
        vec![
            Clause::new(vec![x, y]),
            Clause::new(vec![x, y.negate()]),
            Clause::new(vec![x.negate(), y]),
            Clause::new(vec![x.negate(), y.negate()]),
        ],
    )
}

fn batch_solver(provider: &Arc<CudaKernelProvider>) -> GpuCdclSolver {
    let mut config = GpuCdclConfig::default();
    config.max_learned_clauses = 32;
    config.max_learned_lits = 128;
    GpuCdclSolver::new(provider.clone(), config)
}

#[test]
fn independent_assumption_rows_match_singles_and_survive_reuse() -> xlog_core::Result<()> {
    let _guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return Ok(());
    };
    let solver = batch_solver(&provider);
    let base = Arc::new(GpuCnf::from_host(
        &SolveInstance::new(
            4,
            vec![Clause::new(vec![
                Literal::negative(1),
                Literal::negative(2),
            ])],
        ),
        &provider,
    )?);
    let hard = Arc::new(GpuCnf::from_host(&exclude_all_pairs(), &provider)?);
    let unit = Arc::new(GpuCnf::from_host(
        &SolveInstance::new(1, vec![Clause::new(vec![Literal::positive(0)])]),
        &provider,
    )?);
    // Duplicate formula references must share only read-only storage.
    let instances = [&base, &hard, &unit, &base, &hard, &base].map(Arc::clone);
    let data = [
        [2, 2, 3, 0],
        [3, -3, 0, 0],
        [-1, i32::MIN, 0, 0],
        [1, -1, 5, 0],
        [0; 4],
        [2, 4, 0, 0],
    ];
    let counts = [3, 2, 1, 3, 0, 2];
    let input = assumption_column(&provider, &data.concat(), 24)?;
    let lengths = length_column(&provider, &counts)?;
    let next = assumption_column(&provider, &[0; 24], 24)?;
    let zeros = length_column(&provider, &[0; 6])?;
    provider.reset_host_transfer_stats();
    let mut batch = solver.prepare_mus_batch(&instances, 4)?;
    assert_eq!(provider.host_launch_metadata_transfer_stats().htod_calls, 1);
    let (a, b) = without_host_transfers(&provider, || {
        Ok((
            batch.extract_mus_device(&input, &lengths, 1)?,
            batch.extract_mus_device(&next, &zeros, 0)?,
        ))
    })?;
    drop(batch);
    let result = read_core_rows(&provider, &a);
    let changed = read_core_rows(&provider, &b);
    assert_eq!(result.len(), instances.len());
    assert_eq!(changed.len(), instances.len());
    assert_eq!(result[0].status, GpuDeviceMus::MINIMAL);
    assert_eq!(result[1].status, GpuDeviceMus::TRIMMED_WITHIN_BUDGET);
    assert_eq!(result[2].literals, [-1]);
    assert_eq!(result[3].error, GpuDeviceMus::INVALID_INPUT);
    assert_eq!(result[4].status, GpuDeviceMus::BUDGET_EXHAUSTED);
    assert_eq!(result[5].status, GpuDeviceMus::SAT);
    let mut ws = solver.new_workspace(4, 4)?;
    for (i, cnf) in instances.iter().enumerate() {
        let one = assumption_column(&provider, &data[i], counts[i])?;
        let reference = solver.extract_mus_device_ws(&mut ws, cnf, &one, 1)?;
        assert_eq!(result[i], read_core_rows(&provider, &reference)[0]);
        assert_eq!(
            changed[i].status,
            if Arc::ptr_eq(cnf, &hard) {
                GpuDeviceMus::MINIMAL
            } else {
                GpuDeviceMus::SAT
            }
        );
        assert!(changed[i].literals.is_empty());
    }
    Ok(())
}

#[test]
fn assumption_batch_checks_dimensions_and_isolates_invalid_device_data() -> xlog_core::Result<()> {
    let _guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return Ok(());
    };
    let solver = GpuCdclSolver::new(provider.clone(), GpuCdclConfig::default());
    let instance = SolveInstance::new(2, vec![Clause::new(vec![Literal::positive(0)])]);
    let good = Arc::new(GpuCnf::from_host(&instance, &provider)?);
    assert!(solver.prepare_mus_batch(&[], 1).is_err());
    let empty = assumption_column(&provider, &[], 0)?;
    let zeros = length_column(&provider, &[0])?;
    let mut one = solver.prepare_mus_batch(std::slice::from_ref(&good), 0)?;
    let result = one.extract_mus_device(&empty, &zeros, 0)?;
    check_device_core(&provider, &result, GpuDeviceMus::SAT, 0, &[])?;
    let mut invalid = GpuCnf::from_host(&instance, &provider)?;
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&[0u32, 2], &mut invalid.clause_offsets)
        .unwrap();
    let instances = [good.clone(), Arc::new(invalid), good.clone(), good];
    let mut batch = solver.prepare_mus_batch(&instances, 1)?;
    drop(instances);
    let values = assumption_column(&provider, &[-1; 4], 4)?;
    let lengths = length_column(&provider, &[1, 1, 2, 0])?;
    assert!(batch.extract_mus_device(&values, &zeros, 0).is_err());
    assert!(batch.extract_mus_device(&values, &values, 0).is_err());
    assert!(batch.extract_mus_device(&empty, &lengths, 0).is_err());
    let short = assumption_column(&provider, &[-1; 4], 3)?;
    let (a, b) = without_host_transfers(&provider, || {
        Ok((
            batch.extract_mus_device(&values, &lengths, 0)?,
            batch.extract_mus_device(&short, &lengths, 0)?,
        ))
    })?;
    let actual = read_core_rows(&provider, &a);
    assert_eq!(actual[0].literals, [-1]);
    assert_eq!(actual[3].status, GpuDeviceMus::SAT);
    let short_rows = read_core_rows(&provider, &b);
    for row in actual[1..3].iter().chain(&short_rows) {
        assert_eq!(row.status, GpuDeviceMus::ERROR);
        assert_eq!(row.error, GpuDeviceMus::INVALID_INPUT);
        assert!(row.literals.is_empty());
    }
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

    let (a, b, c) = without_host_transfers(&provider, || {
        let a = solver.extract_mus_device_ws(&mut ws, &cnf, &first, 0)?;
        let b = solver.extract_mus_device_ws(&mut ws, &cnf, &second, 0)?;
        let c = solver.extract_mus_device_ws(&mut ws, &cnf, &empty, 0)?;
        Ok((a, b, c))
    })?;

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
    let (mut formulas, mut expected, mut packed, mut lengths) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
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
        let device_cnf = Arc::new(GpuCnf::from_host(&cnf, &provider)?);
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
            let (status, conflicts, core) = match result {
                GpuMusOutcome::Sat {
                    assignment,
                    conflicts,
                } => {
                    assert!(cnf.is_satisfied(&assignment));
                    assert!(input.iter().all(|lit| lit.eval(&assignment)));
                    (GpuDeviceMus::SAT, conflicts, Vec::new())
                }
                GpuMusOutcome::Minimal { core, conflicts } => {
                    assert!(core.iter().all(|lit| input.contains(lit)));
                    assert!(!has_model(&core));
                    for index in 0..core.len() {
                        let mut subset = core.clone();
                        subset.remove(index);
                        assert!(has_model(&subset));
                    }
                    (GpuDeviceMus::MINIMAL, conflicts, core)
                }
                other => panic!("unlimited minimization returned {other:?}"),
            };
            formulas.push(Arc::clone(&device_cnf));
            expected.push(CoreRow {
                status,
                error: 0,
                conflicts,
                literals: core.iter().map(|lit| lit.to_dimacs()).collect(),
            });
            lengths.push(input.len() as u32);
            packed.extend(input.iter().map(|lit| lit.to_dimacs()));
            packed.resize(formulas.len() * literals.len(), i32::MIN);
        }
    }

    // One block per row must reproduce all 256 independently checked searches,
    // including the exact conflict counts and any empty core.
    let rows = assumption_column(&provider, &packed, packed.len() as u32)?;
    let counts = length_column(&provider, &lengths)?;
    let mut batch = batch_solver(&provider).prepare_mus_batch(&formulas, literals.len() as u32)?;
    drop(formulas);
    let result = without_host_transfers(&provider, || batch.extract_mus_device(&rows, &counts, 0))?;
    assert_eq!(expected.len(), 256);
    assert_eq!(read_core_rows(&provider, &result), expected);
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
    let spare = Literal::positive(2);
    let instance = exclude_all_pairs();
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

#[test]
fn test_workspace_gated_ws_compile_not_needed() -> xlog_core::Result<()> {
    let _guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return Ok(());
    };

    let sat = GpuCnf::from_host(
        &SolveInstance::new(1, vec![Clause::new(vec![Literal::positive(0)])]),
        &provider,
    )?;
    let unsat = GpuCnf::from_host(&exclude_all_pairs(), &provider)?;
    let solver = GpuCdclSolver::new(provider.clone(), GpuCdclConfig::default());
    let mut ws = solver.new_workspace(3, 4)?;
    let disabled = solver_alloc_u32(&provider, 0);
    let enabled = solver_alloc_u32(&provider, 1);
    let limit = solver_alloc_u32(&provider, 3);

    // In particular, a fresh zero-filled status would look like UNSAT.
    solver.solve_expect_unsat_with_branch_limit_gated_ws(&mut ws, &sat, &disabled, &enabled)?;
    assert!(matches!(
        solver.solve_cnf_ws(&mut ws, &sat, 1, 1, 0)?,
        GpuCdclOutcome::Sat { .. }
    ));
    let before = provider.memory().alloc_count();
    solver.solve_expect_unsat_with_decision_ranges_gated_ws(
        &mut ws, &sat, &disabled, &enabled, &disabled, &disabled,
    )?;
    // A skip must not allocate the proof checker or consume the previous SAT.
    assert_eq!(provider.memory().alloc_count(), before);
    assert!(matches!(
        solver.solve_cnf_ws(&mut ws, &unsat, 3, 3, 1)?,
        GpuCdclOutcome::BudgetExhausted { .. }
    ));
    solver.solve_expect_unsat_with_branch_limit_gated_ws(&mut ws, &unsat, &disabled, &limit)?;
    solver.solve_expect_unsat_with_branch_limit_gated_ws(&mut ws, &unsat, &enabled, &limit)?;
    assert!(matches!(
        solver.solve_expect_unsat_with_branch_limit_gated_ws(&mut ws, &sat, &enabled, &enabled),
        Err(xlog_core::XlogError::Kernel(_))
    ));
    Ok(())
}

#[test]
fn disabled_search_publishes_no_model_or_unsat_certificate() -> xlog_core::Result<()> {
    let _guard = solver_test_lock();
    let Some(provider) = try_provider() else {
        return Ok(());
    };
    let cnf = GpuCnf::from_host(&exclude_all_pairs(), &provider)?;
    let disabled = solver_alloc_u32(&provider, 0);
    let mut config = GpuCdclConfig::default();
    config.max_conflicts = 1;
    let solver = GpuCdclSolver::new(provider.clone(), config);
    let raw = solver.solve_raw_with_branch_limit_gated(&cnf, &disabled, &cnf.num_vars)?;
    assert_eq!(
        provider.dtoh_scalar_untracked(&raw.out_status, 0)?,
        GpuCdclRawOutput::SKIPPED
    );
    assert_eq!(provider.dtoh_scalar_untracked(&raw.out_error, 0)?, 0);
    assert_eq!(
        provider.dtoh_scalar_untracked(&raw.out_learned_count, 0)?,
        0
    );

    let model = solver.solve_expect_sat_gated(&cnf, &disabled)?;
    for assignment in [&raw.assignment, &model] {
        assert_eq!(
            provider
                .device()
                .inner()
                .dtoh_sync_copy(assignment)
                .unwrap(),
            vec![0i8; cnf.var_cap as usize + 1]
        );
    }
    solver.solve_expect_unsat_gated(&cnf, &disabled)?;
    assert!(matches!(
        solver.solve_expect_unsat(&cnf),
        Err(xlog_core::XlogError::VerifyBudgetExceeded { .. })
    ));
    Ok(())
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
