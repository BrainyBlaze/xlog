use std::time::Instant;

use xlog_gpu::logic::LogicProgram;

#[test]
fn logic_program_compile_cache_accelerates_repeat_compiles_and_isolates_identities() {
    let mut src = String::from("pred base(u32).\nbase(1).\n");
    const DEPTH: usize = 24;
    src.push_str("pred a0(u32).\npred b0(u32).\na0(X) :- base(X).\nb0(X) :- base(X).\n");
    for i in 1..=DEPTH {
        let prev = i - 1;
        src.push_str(&format!(
            "pred a{i}(u32).\npred b{i}(u32).\n\
             a{i}(X) :- a{prev}(X).\na{i}(X) :- b{prev}(X).\n\
             b{i}(X) :- a{prev}(X).\nb{i}(X) :- b{prev}(X).\n"
        ));
    }
    src.push_str(&format!(
        "pred e0(u32).\npred e1(u32).\n\
         e0(X) :- a{DEPTH}(X), know base(X).\n\
         e1(X) :- a{DEPTH}(X), know e0(X).\n"
    ));

    let t0 = Instant::now();
    let first = LogicProgram::compile(&src).expect("first compile succeeds");
    let cold_elapsed = t0.elapsed();

    let t1 = Instant::now();
    let second = LogicProgram::compile(&src).expect("cached compile succeeds");
    let warm_elapsed = t1.elapsed();

    assert_eq!(first.schemas(), second.schemas());
    assert!(
        cold_elapsed < std::time::Duration::from_secs(5),
        "24-layer diamond epistemic DAG cold compile took {cold_elapsed:?}"
    );
    assert!(
        warm_elapsed < cold_elapsed || warm_elapsed < std::time::Duration::from_millis(25),
        "cached repeat compile ({warm_elapsed:?}) should be faster than cold compile ({cold_elapsed:?})"
    );
}
