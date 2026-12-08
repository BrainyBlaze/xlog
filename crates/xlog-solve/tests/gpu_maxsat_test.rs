use std::sync::Arc;

use xlog_core::MemoryBudget;
use xlog_cuda::{CudaKernelProvider, CudaProviderBuilder};
use xlog_solve::{GpuMaxSatConfig, GpuMaxSatSolver, MaxSatStatus, WcnfInstance};

fn create_gpu_provider() -> Option<Arc<CudaKernelProvider>> {
    let budget = MemoryBudget::with_limit(1024 * 1024 * 1024);
    CudaProviderBuilder::new(0, budget)
        .build()
        .ok()
        .map(Arc::new)
}

#[test]
fn gpu_maxsat_solves_weighted_partial_wcnf_to_exact_optimum() {
    let Some(provider) = create_gpu_provider() else {
        eprintln!("Skipping test: no CUDA device available");
        return;
    };

    // Hard: (x1 v x2) & (-x3 v x4)
    // Soft: w=10 (-x1), w=30 (-x2), w=25 (x3), w=40 (-x4), w=50 (-x1 v -x2)
    // Best feasible assignment: x1=true (cost 10), x2=false (cost 0), x3=false (cost 25),
    // x4=false (cost 0) -> total cost 35. (If x3=true, hard forces x4=true -> cost 40 > 25.)
    let wcnf = "\
c weighted partial MaxSAT GPU test
p wcnf 4 7 1000
1000 1 2 0
1000 -3 4 0
10 -1 0
30 -2 0
25 3 0
40 -4 0
50 -1 -2 0
";
    let instance = WcnfInstance::from_dimacs_wcnf(wcnf).expect("parse WCNF");
    let solver = GpuMaxSatSolver::new(provider, GpuMaxSatConfig::default());
    let res = solver.solve(&instance).expect("GPU MaxSAT solve");

    assert_eq!(res.status, MaxSatStatus::Optimal);
    assert_eq!(res.cost, Some(35));
    assert_eq!(res.lower_bound, Some(35));
    assert_eq!(res.upper_bound, Some(35));
    let model = res.assignment.as_ref().expect("assignment present");
    assert_eq!(instance.evaluate_assignment(model), Some(35));
}

#[test]
fn gpu_maxsat_reports_unsat_for_inconsistent_hard_clauses() {
    let Some(provider) = create_gpu_provider() else {
        eprintln!("Skipping test: no CUDA device available");
        return;
    };

    let wcnf = "\
h 1 0
h -1 0
10 2 0
";
    let solver = GpuMaxSatSolver::new(provider, GpuMaxSatConfig::default());
    let res = solver.solve_wcnf(wcnf).expect("GPU MaxSAT unsat solve");

    assert_eq!(res.status, MaxSatStatus::Unsat);
    assert_eq!(res.cost, None);
    assert_eq!(res.lower_bound, None);
    assert_eq!(res.upper_bound, None);
    assert_eq!(res.assignment, None);
}

#[test]
fn gpu_maxsat_solves_plain_cnf_with_zero_cost() {
    let Some(provider) = create_gpu_provider() else {
        eprintln!("Skipping test: no CUDA device available");
        return;
    };

    let cnf = "\
p cnf 3 3
1 2 0
-1 3 0
-2 -3 0
";
    let instance = WcnfInstance::from_dimacs_wcnf(cnf).expect("parse CNF");
    let solver = GpuMaxSatSolver::new(provider, GpuMaxSatConfig::default());
    let res = solver.solve(&instance).expect("GPU CNF solve");

    assert_eq!(res.status, MaxSatStatus::Optimal);
    assert_eq!(res.cost, Some(0));
    let model = res.assignment.as_ref().expect("assignment present");
    assert_eq!(instance.evaluate_assignment(model), Some(0));
}
