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

#[test]
fn gpu_maxsat_oll_proves_optimal_on_200_var_one_hot_dag_hubo_cluster() {
    let Some(provider) = create_gpu_provider() else {
        eprintln!("Skipping test: no CUDA device available");
        return;
    };

    // Synthetic 200-variable wave-scheduling cluster:
    // - 50 assets x 4 wave slots (one-hot hard constraints: >=1 and pairwise <=1)
    // - DAG ordering hard constraints between consecutive assets
    // - Unit risk penalties (weights 1..500) + 2-lit and 3-lit pairwise/triple interaction softs.
    let assets = 50u32;
    let waves = 4u32;
    let num_vars = assets * waves; // 200 vars
    let var_id = |a: u32, w: u32| -> i32 { (a * waves + w + 1) as i32 };

    let mut hard: Vec<Vec<i32>> = Vec::new();
    let mut soft: Vec<(u64, Vec<i32>)> = Vec::new();

    for a in 0..assets {
        // At least one wave.
        hard.push((0..waves).map(|w| var_id(a, w)).collect());
        // At most one wave.
        for w1 in 0..waves {
            for w2 in (w1 + 1)..waves {
                hard.push(vec![-var_id(a, w1), -var_id(a, w2)]);
            }
        }
        // Unit risk penalties per (asset, wave) in 10..480.
        for w in 0..waves {
            let weight = 10 + u64::from((a * 17 + w * 97) % 470);
            soft.push((weight, vec![-var_id(a, w)]));
        }
    }
    // DAG precedence: asset a must finish no later than asset a+1 along chains of length 5.
    for a in 0..assets {
        if (a + 1) % 5 != 0 {
            for w_a in 0..waves {
                for w_b in 0..w_a {
                    hard.push(vec![-var_id(a, w_a), -var_id(a + 1, w_b)]);
                }
            }
        }
    }
    // 2-lit and 3-lit interaction soft penalties across neighboring assets.
    for a in 0..(assets - 2) {
        for w in 0..waves {
            let w2 = 15 + u64::from((a * 31 + w * 43) % 250);
            soft.push((w2, vec![-var_id(a, w), -var_id(a + 1, w)]));
            if a % 2 == 0 {
                let w3 = 20 + u64::from((a * 53 + w * 29) % 300);
                soft.push((
                    w3,
                    vec![-var_id(a, w), -var_id(a + 1, w), -var_id(a + 2, w)],
                ));
            }
        }
    }

    let instance = WcnfInstance::from_dimacs_clauses(Some(num_vars), hard, soft)
        .expect("build 200-var HUBO WCNF");
    let config = GpuMaxSatConfig::default().with_timeout_ms(Some(15_000));
    let solver = GpuMaxSatSolver::new(provider, config);
    let res = solver.solve(&instance).expect("GPU OLL solve on 200 vars");

    eprintln!(
        "200-var HUBO GPU OLL: status={} cost={:?} lb={:?} ub={:?} sat_calls={} conflicts={} elapsed_ms={}",
        res.status.as_str(),
        res.cost,
        res.lower_bound,
        res.upper_bound,
        res.sat_calls,
        res.conflicts,
        res.elapsed_ms
    );

    assert_eq!(res.status, MaxSatStatus::Optimal);
    let cost = res.cost.expect("optimal cost");
    assert_eq!(res.lower_bound, Some(cost));
    assert_eq!(res.upper_bound, Some(cost));
    let model = res.assignment.as_ref().expect("optimal model");
    assert_eq!(instance.evaluate_assignment(model), Some(cost));
}
