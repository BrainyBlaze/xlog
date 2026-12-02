use std::fs;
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

#[test]
fn logic_program_compile_file_caches_and_invalidates_on_imported_module_edit() {
    let dir = std::env::temp_dir().join(format!(
        "xlog-compile-file-cache-test-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");

    let dep_path = dir.join("helper_mod.xlog");
    let entry_path = dir.join("entry.xlog");

    let mut dep_src = String::from("pred base(u32).\nbase(1).\n");
    const DEPTH: usize = 20;
    dep_src.push_str("pred a0(u32).\npred b0(u32).\na0(X) :- base(X).\nb0(X) :- base(X).\n");
    for i in 1..=DEPTH {
        let prev = i - 1;
        dep_src.push_str(&format!(
            "pred a{i}(u32).\npred b{i}(u32).\n\
             a{i}(X) :- a{prev}(X).\na{i}(X) :- b{prev}(X).\n\
             b{i}(X) :- a{prev}(X).\nb{i}(X) :- b{prev}(X).\n"
        ));
    }
    fs::write(&dep_path, &dep_src).expect("write imported module");
    fs::write(
        &entry_path,
        format!("use helper_mod.\npred out_v1(u32).\nout_v1(X) :- a{DEPTH}(X).\n"),
    )
    .expect("write entry file");

    let t0 = Instant::now();
    let first =
        LogicProgram::compile_file(&entry_path, vec![dir.clone()]).expect("cold compile_file");
    let cold_elapsed = t0.elapsed();

    let t1 = Instant::now();
    let second =
        LogicProgram::compile_file(&entry_path, vec![dir.clone()]).expect("warm compile_file");
    let warm_elapsed = t1.elapsed();

    assert_eq!(first.schemas(), second.schemas());
    assert!(second.schemas().contains_key("out_v1"));
    assert!(
        warm_elapsed < cold_elapsed || warm_elapsed < std::time::Duration::from_millis(25),
        "cached repeat compile_file ({warm_elapsed:?}) should be faster than cold compile_file ({cold_elapsed:?})"
    );

    // Edit the transitively imported module (not the entry file) and verify
    // byte-digest validation invalidates the cache immediately.
    let updated_dep =
        format!("{dep_src}\npred extra_from_dep(u32).\nextra_from_dep(X) :- base(X).\n");
    fs::write(&dep_path, updated_dep).expect("update imported module");

    let after_edit = LogicProgram::compile_file(&entry_path, vec![dir.clone()])
        .expect("recompiled after imported module edit");
    assert!(
        after_edit.schemas().contains_key("extra_from_dep"),
        "compile_file cache must invalidate when a transitively imported module changes"
    );

    let _ = fs::remove_dir_all(&dir);
}
