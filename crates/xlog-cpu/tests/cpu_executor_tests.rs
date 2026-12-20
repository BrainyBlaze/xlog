//! End-to-end tests for `xlog-cpu`: stratified Datalog, 3-valued WFS,
//! single-agent founded FAEEL, 3-phase DRed IVM differential equivalence,
//! on-demand Why-Provenance DAGs, and fail-closed resource quotas with atomic rollback.

use xlog_core::XlogError;
use xlog_cpu::{
    CpuConfig, CpuProgram, CpuSession, EdbDelta, PremiseKind, ScalarValue, TruthValue, Tuple,
};

fn sym(s: &str) -> ScalarValue {
    ScalarValue::symbol(s)
}

fn sym1(a: &str) -> Tuple {
    Tuple::new(vec![sym(a)])
}

fn sym2(a: &str, b: &str) -> Tuple {
    Tuple::new(vec![sym(a), sym(b)])
}

fn sorted_symbols(session: &CpuSession, pred: &str) -> Vec<String> {
    let mut rows: Vec<String> = session
        .relation(pred)
        .expect("relation exists")
        .iter()
        .map(|t| {
            t.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect();
    rows.sort();
    rows
}

fn sorted_possible_symbols(session: &CpuSession, pred: &str) -> Vec<String> {
    let mut rows: Vec<String> = session
        .possible_relation(pred)
        .expect("possible relation exists")
        .iter()
        .map(|t| {
            t.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect();
    rows.sort();
    rows
}

/// Assert that an incrementally updated `session` matches a fresh from-scratch
/// evaluation of the same compiled program and current EDB state on every predicate
/// (both `L` and `U` extensions).
fn assert_matches_fresh_oracle(program: &CpuProgram, session: &CpuSession, predicates: &[&str]) {
    let mut fresh =
        CpuSession::with_config(program.clone(), session.config().clone()).expect("fresh session");
    for (pred, schema) in program.schemas() {
        let _ = schema;
        if pred.starts_with("__xlog_cpu_") {
            continue;
        }
        if let Some(edb_rel) = session.edb_relation(pred) {
            // Clear any static facts that may have been deleted in `session`, then load exact EDB.
            let static_rows: Vec<Tuple> = fresh
                .edb_relation(pred)
                .map(|r| r.iter().cloned().collect())
                .unwrap_or_default();
            for row in static_rows {
                if !edb_rel.contains_tuple(&row) {
                    fresh.delete_edb(pred, row).expect("delete static EDB");
                }
            }
            for row in edb_rel.iter() {
                fresh.insert_edb(pred, row.clone()).expect("insert EDB");
            }
        }
    }
    fresh.evaluate().expect("fresh oracle evaluate");

    for &pred in predicates {
        let inc_l = session.relation(pred).expect("inc L");
        let ora_l = fresh.relation(pred).expect("oracle L");
        assert!(
            inc_l.set_eq(ora_l),
            "L mismatch on predicate '{pred}':\n  incremental: {:?}\n  oracle:      {:?}",
            inc_l.sorted_tuples(),
            ora_l.sorted_tuples()
        );

        let inc_u = session.possible_relation(pred).expect("inc U");
        let ora_u = fresh.possible_relation(pred).expect("oracle U");
        assert!(
            inc_u.set_eq(ora_u),
            "U mismatch on predicate '{pred}':\n  incremental: {:?}\n  oracle:      {:?}",
            inc_u.sorted_tuples(),
            ora_u.sorted_tuples()
        );
    }
}

#[test]
fn stratified_datalog_arithmetic_aggregates_queries_and_escaped_strings() {
    let src = r#"
        pred edge(symbol, symbol, u64).
        pred label(symbol, symbol).
        pred reach(symbol, symbol).
        pred out_deg(symbol, u64).
        pred total_weight(symbol, u64).
        pred min_weight(symbol, u64).
        pred max_weight(symbol, u64).
        pred heavy_edge(symbol, symbol, i64).

        edge("a", "b", 10).
        edge("b", "c", 20).
        edge("a", "c", 5).
        label("a", "line1\n\"quoted\"\\path\tend").

        reach(X, Y) :- edge(X, Y, _).
        reach(X, Z) :- reach(X, Y), edge(Y, Z, _).

        out_deg(X, count(Y)) :- edge(X, Y, _).
        total_weight(X, sum(W)) :- edge(X, _, W).
        min_weight(X, min(W)) :- edge(X, _, W).
        max_weight(X, max(W)) :- edge(X, _, W).
        heavy_edge(X, Y, D) :- edge(X, Y, W), W >= 10, D is cast(W, i64) * 2 + 1.

        ?- reach("a", Z).
    "#;

    let program = CpuProgram::compile(src).expect("compile stratified program");
    let mut session = CpuSession::new(program).expect("new session");
    let stats = session.evaluate().expect("evaluate");
    assert!(stats.strata_evaluated >= 4);

    assert_eq!(sorted_symbols(&session, "reach"), vec!["a,b", "a,c", "b,c"]);
    assert_eq!(sorted_symbols(&session, "out_deg"), vec!["a,2", "b,1"]);
    assert_eq!(
        sorted_symbols(&session, "total_weight"),
        vec!["a,15", "b,20"]
    );
    assert_eq!(sorted_symbols(&session, "min_weight"), vec!["a,5", "b,20"]);
    assert_eq!(sorted_symbols(&session, "max_weight"), vec!["a,10", "b,20"]);
    assert_eq!(
        sorted_symbols(&session, "heavy_edge"),
        vec!["a,b,21", "b,c,41"]
    );

    // Verify escaped string literal unescaped cleanly without string interpolation.
    let expected_label = Tuple::new(vec![sym("a"), sym("line1\n\"quoted\"\\path\tend")]);
    assert!(session
        .relation("label")
        .unwrap()
        .contains_tuple(&expected_label));

    // Verify authored query result.
    let q0 = session.query_results(0).expect("query 0 materialized");
    assert_eq!(q0.len(), 2);
    assert!(q0.contains(&[sym("b")]));
    assert!(q0.contains(&[sym("c")]));
}

#[test]
fn typed_edb_all_scalar_types_without_string_interpolation() {
    let src = r#"
        pred metric(symbol, i64, f64, bool, u32, i32, u64, f32).
        pred active_high(symbol, i64, f64).
        active_high(Name, Count, Score) :-
            metric(Name, Count, Score, Flag, _, _, _, _),
            Flag = true,
            Count > 5,
            Score >= 0.75.
    "#;
    let program = CpuProgram::compile(src).expect("compile");
    let mut session = CpuSession::new(program).expect("session");

    // Inject structured typed values directly (including quotes/newlines in symbols).
    session
        .insert_edb(
            "metric",
            vec![
                sym("node:\"alpha\"\nline2"),
                ScalarValue::I64(12),
                ScalarValue::F64(0.95),
                ScalarValue::Bool(true),
                ScalarValue::U32(7),
                ScalarValue::I32(-3),
                ScalarValue::U64(100),
                ScalarValue::F32(1.5),
            ],
        )
        .expect("insert 1");
    session
        .insert_edb(
            "metric",
            vec![
                sym("node:beta"),
                ScalarValue::I64(2),
                ScalarValue::F64(0.99),
                ScalarValue::Bool(true),
                ScalarValue::U32(1),
                ScalarValue::I32(0),
                ScalarValue::U64(10),
                ScalarValue::F32(0.25),
            ],
        )
        .expect("insert 2");
    session
        .insert_edb(
            "metric",
            vec![
                sym("node:gamma"),
                ScalarValue::I64(20),
                ScalarValue::F64(0.99),
                ScalarValue::Bool(false),
                ScalarValue::U32(1),
                ScalarValue::I32(0),
                ScalarValue::U64(10),
                ScalarValue::F32(0.25),
            ],
        )
        .expect("insert 3");

    session.evaluate().expect("evaluate");
    let rel = session.relation("active_high").unwrap();
    assert_eq!(rel.len(), 1);
    assert!(rel.contains(&[
        sym("node:\"alpha\"\nline2"),
        ScalarValue::I64(12),
        ScalarValue::F64(0.95),
    ]));
}

#[test]
fn well_founded_semantics_cycles_and_grounded_chains() {
    let src = r#"
        pred node(symbol).
        pred supersedes(symbol, symbol).
        pred eff_superseded(symbol).
        pred active_wfs(symbol).

        // 2-cycle: a <-> b (both Undefined)
        node("a"). node("b").
        supersedes("a", "b").
        supersedes("b", "a").

        // 3-cycle: c -> d -> e -> c (all Undefined)
        node("c"). node("d"). node("e").
        supersedes("c", "d").
        supersedes("d", "e").
        supersedes("e", "c").

        // Grounded root breaking a 2-cycle: root -> x <-> y
        // root is False (not superseded) => x is True (superseded by root)
        // => y is False (x is definitely superseded, so x does not supersede y!)
        node("root"). node("x"). node("y").
        supersedes("root", "x").
        supersedes("x", "y").
        supersedes("y", "x").

        eff_superseded(T) :- supersedes(S, T), not eff_superseded(S).
        active_wfs(N) :- node(N), not eff_superseded(N).
    "#;

    let program = CpuProgram::compile(src).expect("compile WFS");
    assert!(program.is_three_valued("eff_superseded"));
    assert!(program.is_three_valued("active_wfs"));

    let mut session = CpuSession::new(program).expect("session");
    let stats = session.evaluate().expect("evaluate");
    assert!(stats.wfs_iterations >= 2);

    // 2-cycle: Undefined
    assert_eq!(
        session.truth_value("eff_superseded", &[sym("a")]),
        TruthValue::Undefined
    );
    assert_eq!(
        session.truth_value("eff_superseded", &[sym("b")]),
        TruthValue::Undefined
    );
    // 3-cycle: Undefined
    for n in ["c", "d", "e"] {
        assert_eq!(
            session.truth_value("eff_superseded", &[sym(n)]),
            TruthValue::Undefined
        );
    }
    // Grounded chain breaking 2-cycle: crisp True/False!
    assert_eq!(
        session.truth_value("eff_superseded", &[sym("root")]),
        TruthValue::False
    );
    assert_eq!(
        session.truth_value("eff_superseded", &[sym("x")]),
        TruthValue::True
    );
    assert_eq!(
        session.truth_value("eff_superseded", &[sym("y")]),
        TruthValue::False
    );

    // Cross-stratum 3-valued propagation on `active_wfs`:
    assert_eq!(
        session.truth_value("active_wfs", &[sym("root")]),
        TruthValue::True
    );
    assert_eq!(
        session.truth_value("active_wfs", &[sym("x")]),
        TruthValue::False
    );
    assert_eq!(
        session.truth_value("active_wfs", &[sym("y")]),
        TruthValue::True
    );
    assert_eq!(
        session.truth_value("active_wfs", &[sym("a")]),
        TruthValue::Undefined
    );
    let mut undef_names: Vec<String> = session
        .undefined_tuples("eff_superseded")
        .into_iter()
        .map(|t| t[0].to_string())
        .collect();
    undef_names.sort();
    assert_eq!(undef_names, vec!["a", "b", "c", "d", "e"]);
    assert_eq!(
        sorted_possible_symbols(&session, "eff_superseded"),
        vec!["a", "b", "c", "d", "e", "x"]
    );
}

#[test]
fn positive_unfounded_cycle_is_false_not_undefined() {
    let src = r#"
        pred p(symbol).
        pred q(symbol).
        pred seed(symbol).

        seed("ok").
        p(X) :- seed(X).
        p(X) :- q(X).
        q(X) :- p(X).
    "#;
    let program = CpuProgram::compile(src).expect("compile");
    let mut session = CpuSession::new(program).expect("session");
    session.evaluate().expect("evaluate");

    assert_eq!(session.truth_value("p", &[sym("ok")]), TruthValue::True);
    assert_eq!(session.truth_value("q", &[sym("ok")]), TruthValue::True);
    assert_eq!(session.truth_value("p", &[sym("ghost")]), TruthValue::False);
    assert_eq!(session.truth_value("q", &[sym("ghost")]), TruthValue::False);
}

#[test]
fn single_agent_founded_faeel_modals_and_dpo_nac_candidates() {
    let src = r#"
        #pragma epistemic_mode = faeel

        pred node(symbol).
        pred supersedes(symbol, symbol).
        pred blocks(symbol, symbol).
        pred grounds(symbol, symbol).
        pred pinned(symbol).

        pred eff_superseded(symbol).
        pred definitely_superseded(symbol).
        pred contested_supersede(symbol).
        pred strictly_active(symbol).
        pred maybe_active(symbol).
        pred trans_blocked(symbol, symbol).
        pred grounded(symbol).
        pred unfounded_node(symbol).
        pred prune_candidate(symbol).

        // WFS stratum: supersession over cycles
        eff_superseded(T) :- supersedes(S, T), not eff_superseded(S).

        // FAEEL modal projections collapsing 3-valued (L, U) into crisp 2-valued views
        definitely_superseded(N) :- know eff_superseded(N).
        contested_supersede(N) :- possible eff_superseded(N), not know eff_superseded(N).
        strictly_active(N) :- node(N), not possible eff_superseded(N).
        maybe_active(N) :- node(N), not know eff_superseded(N).

        // Transitive blocking over strictly active nodes
        trans_blocked(A, B) :- blocks(A, B), strictly_active(A).
        trans_blocked(A, C) :- trans_blocked(A, B), blocks(B, C), strictly_active(B).

        // Founded grounding: a node is grounded if it has a strictly active grounder
        grounded(N) :- grounds(G, N), strictly_active(G).
        unfounded_node(N) :- strictly_active(N), not grounded(N).

        // DPO+NAC candidate detection: strictly active, unfounded, and NOT pinned (NAC)
        prune_candidate(N) :- unfounded_node(N), not pinned(N).
    "#;

    let program = CpuProgram::compile(src).expect("compile FAEEL");
    assert!(program.has_epistemic_modals());
    assert!(program.is_three_valued("eff_superseded"));
    assert!(!program.is_three_valued("contested_supersede"));

    let mut session = CpuSession::new(program).expect("session");
    let init = EdbDelta::new()
        .insert("node", sym1("root"))
        .insert("node", sym1("n1"))
        .insert("node", sym1("n2"))
        .insert("node", sym1("cyc1"))
        .insert("node", sym1("cyc2"))
        .insert("node", sym1("old"))
        .insert("supersedes", sym2("root", "old"))
        .insert("supersedes", sym2("cyc1", "cyc2"))
        .insert("supersedes", sym2("cyc2", "cyc1"))
        .insert("grounds", sym2("root", "n1"))
        .insert("blocks", sym2("root", "n1"))
        .insert("blocks", sym2("n1", "n2"))
        .insert("pinned", sym1("root"));

    session.apply_delta(&init).expect("initial FAEEL delta");

    assert_eq!(
        sorted_symbols(&session, "definitely_superseded"),
        vec!["old"]
    );
    assert_eq!(
        sorted_symbols(&session, "contested_supersede"),
        vec!["cyc1", "cyc2"]
    );
    assert_eq!(
        sorted_symbols(&session, "strictly_active"),
        vec!["n1", "n2", "root"]
    );
    assert_eq!(
        sorted_symbols(&session, "maybe_active"),
        vec!["cyc1", "cyc2", "n1", "n2", "root"]
    );
    assert_eq!(
        sorted_symbols(&session, "trans_blocked"),
        vec!["n1,n2", "root,n1", "root,n2"]
    );
    // `root` is pinned (fails NAC), `n1` is grounded by `root`, so only `n2` is a DPO+NAC candidate!
    assert_eq!(sorted_symbols(&session, "prune_candidate"), vec!["n2"]);

    // Now break the cycle by having `root` supersede `cyc1`, and pin `n2`:
    let delta2 = EdbDelta::new()
        .insert("supersedes", sym2("root", "cyc1"))
        .insert("pinned", sym1("n2"));
    session.apply_delta(&delta2).expect("delta2");

    assert_eq!(
        sorted_symbols(&session, "definitely_superseded"),
        vec!["cyc1", "old"]
    );
    assert!(sorted_symbols(&session, "contested_supersede").is_empty());
    // `cyc2` is now strictly active and ungrounded & unpinned => becomes DPO+NAC prune candidate!
    assert_eq!(sorted_symbols(&session, "prune_candidate"), vec!["cyc2"]);
}

#[test]
fn faeel_positive_modal_cycle_computes_empty_founded_extension_and_rejects_g91() {
    // Positive FAEEL cycle without independent support -> empty founded extension.
    let empty_cycle = r#"
        #pragma epistemic_mode = faeel
        pred a().
        pred b().
        a() :- know b().
        b() :- know a().
    "#;
    let p1 = CpuProgram::compile(empty_cycle).expect("compile empty modal cycle");
    let mut s1 = CpuSession::new(p1).expect("session");
    s1.evaluate().expect("eval");
    assert_eq!(s1.truth_value("a", &[]), TruthValue::False);
    assert_eq!(s1.truth_value("b", &[]), TruthValue::False);

    // Same cycle WITH independent base foundation -> both founded True.
    let founded_cycle = r#"
        #pragma epistemic_mode = faeel
        pred base().
        pred a().
        pred b().
        base().
        a() :- base().
        a() :- know b().
        b() :- know a().
    "#;
    let p2 = CpuProgram::compile(founded_cycle).expect("compile founded modal cycle");
    let mut s2 = CpuSession::new(p2).expect("session");
    s2.evaluate().expect("eval");
    assert_eq!(s2.truth_value("a", &[]), TruthValue::True);
    assert_eq!(s2.truth_value("b", &[]), TruthValue::True);

    // Explicit G91 mode must fail closed with UnsupportedEpistemicConstruct.
    let g91_src = r#"
        #pragma epistemic_mode = g91
        pred a().
        a() :- possible a().
    "#;
    let err = CpuProgram::compile(g91_src).expect_err("G91 must fail closed");
    assert!(
        matches!(err, XlogError::UnsupportedEpistemicConstruct { .. }),
        "expected UnsupportedEpistemicConstruct, got {err:?}"
    );
}

#[test]
fn dred_differential_oracle_recursive_diamonds_cycles_and_mixed_deltas() {
    let src = r#"
        pred edge(symbol, symbol).
        pred reach(symbol, symbol).
        pred same_scc(symbol, symbol).

        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).
        same_scc(X, Y) :- reach(X, Y), reach(Y, X).
    "#;
    let program = CpuProgram::compile(src).expect("compile");
    let mut session = CpuSession::new(program.clone()).expect("session");
    session.evaluate().expect("initial empty eval");

    let nodes: Vec<String> = (0..12).map(|i| format!("n{i}")).collect();
    let mut active_edges: Vec<(usize, usize)> = Vec::new();
    let mut seed: u64 = 0x5EED_CAFE_1234_5678;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    // Seed initial diamond + cycle structure.
    let mut init = EdbDelta::new();
    for &(u, v) in &[(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 1)] {
        active_edges.push((u, v));
        init.push_insert("edge", sym2(&nodes[u], &nodes[v]));
    }
    session.apply_delta(&init).expect("seed diamond+cycle");
    assert_matches_fresh_oracle(&program, &session, &["edge", "reach", "same_scc"]);

    // Delete ONE branch of diamond (0->1): (0, 3) MUST be rederived via (0->2->3)!
    let del_one = EdbDelta::new().delete("edge", sym2("n0", "n1"));
    active_edges.retain(|&e| e != (0, 1));
    let st = session.apply_delta(&del_one).expect("delete one branch");
    assert!(st.dred_strata >= 1);
    assert!(session
        .relation("reach")
        .unwrap()
        .contains(&[sym("n0"), sym("n3")]));
    assert_matches_fresh_oracle(&program, &session, &["edge", "reach", "same_scc"]);

    // 60 randomized mixed insert+delete batches verified against fresh oracle on EVERY step.
    for _step in 0..60 {
        let mut delta = EdbDelta::new();
        let num_dels = (next_u64() % 3) as usize;
        for _ in 0..num_dels {
            if !active_edges.is_empty() {
                let idx = (next_u64() as usize) % active_edges.len();
                let (u, v) = active_edges.swap_remove(idx);
                delta.push_delete("edge", sym2(&nodes[u], &nodes[v]));
            }
        }
        let num_ins = (next_u64() % 4) as usize;
        for _ in 0..num_ins {
            let u = (next_u64() as usize) % nodes.len();
            let v = (next_u64() as usize) % nodes.len();
            if u != v && !active_edges.contains(&(u, v)) {
                active_edges.push((u, v));
                delta.push_insert("edge", sym2(&nodes[u], &nodes[v]));
            }
        }
        // Occasionally delete & re-insert the same existing edge in the same batch (must cancel cleanly).
        if !active_edges.is_empty() && next_u64() % 5 == 0 {
            let (u, v) = active_edges[0];
            delta.push_delete("edge", sym2(&nodes[u], &nodes[v]));
            delta.push_insert("edge", sym2(&nodes[u], &nodes[v]));
        }

        session.apply_delta(&delta).expect("apply random delta");
        assert_matches_fresh_oracle(&program, &session, &["edge", "reach", "same_scc"]);
    }
}

#[test]
fn dred_differential_oracle_combined_wfs_faeel_and_stratified_graph() {
    let src = r#"
        #pragma epistemic_mode = faeel

        pred node(symbol).
        pred supersedes(symbol, symbol).
        pred blocks(symbol, symbol).
        pred grounds(symbol, symbol).

        pred eff_superseded(symbol).
        pred active_wfs(symbol).
        pred strictly_active(symbol).
        pred contested(symbol).
        pred trans_blocked(symbol, symbol).
        pred grounded(symbol).
        pred unfounded(symbol).

        eff_superseded(T) :- supersedes(S, T), not eff_superseded(S).
        active_wfs(N) :- node(N), not eff_superseded(N).
        strictly_active(N) :- node(N), not possible eff_superseded(N).
        contested(N) :- possible eff_superseded(N), not know eff_superseded(N).

        trans_blocked(A, B) :- blocks(A, B), strictly_active(A).
        trans_blocked(A, C) :- trans_blocked(A, B), blocks(B, C), strictly_active(B).

        grounded(N) :- grounds(G, N), strictly_active(G).
        unfounded(N) :- strictly_active(N), not grounded(N).
    "#;

    let program = CpuProgram::compile(src).expect("compile combined");
    let mut session = CpuSession::new(program.clone()).expect("session");
    let nodes: Vec<String> = (0..10).map(|i| format!("v{i}")).collect();
    for n in &nodes {
        session.insert_edb("node", sym1(n)).expect("node");
    }
    session.evaluate().expect("initial eval");

    let mut sup_edges: Vec<(usize, usize)> = Vec::new();
    let mut blk_edges: Vec<(usize, usize)> = Vec::new();
    let mut gnd_edges: Vec<(usize, usize)> = Vec::new();

    let mut seed: u64 = 0xDEAD_BEEF_9876_5432;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    let all_preds = [
        "eff_superseded",
        "active_wfs",
        "strictly_active",
        "contested",
        "trans_blocked",
        "grounded",
        "unfounded",
    ];

    for _ in 0..50 {
        let mut delta = EdbDelta::new();
        // Mutate supersedes (creates & breaks WFS cycles)
        if next_u64() % 2 == 0 {
            let u = (next_u64() as usize) % nodes.len();
            let v = (next_u64() as usize) % nodes.len();
            if u != v && !sup_edges.contains(&(u, v)) {
                sup_edges.push((u, v));
                delta.push_insert("supersedes", sym2(&nodes[u], &nodes[v]));
            }
        } else if !sup_edges.is_empty() {
            let idx = (next_u64() as usize) % sup_edges.len();
            let (u, v) = sup_edges.swap_remove(idx);
            delta.push_delete("supersedes", sym2(&nodes[u], &nodes[v]));
        }

        // Mutate blocks (exercises DRed transitive closure)
        if next_u64() % 2 == 0 {
            let u = (next_u64() as usize) % nodes.len();
            let v = (next_u64() as usize) % nodes.len();
            if u != v && !blk_edges.contains(&(u, v)) {
                blk_edges.push((u, v));
                delta.push_insert("blocks", sym2(&nodes[u], &nodes[v]));
            }
        } else if !blk_edges.is_empty() {
            let idx = (next_u64() as usize) % blk_edges.len();
            let (u, v) = blk_edges.swap_remove(idx);
            delta.push_delete("blocks", sym2(&nodes[u], &nodes[v]));
        }

        // Mutate grounds
        if next_u64() % 2 == 0 {
            let u = (next_u64() as usize) % nodes.len();
            let v = (next_u64() as usize) % nodes.len();
            if u != v && !gnd_edges.contains(&(u, v)) {
                gnd_edges.push((u, v));
                delta.push_insert("grounds", sym2(&nodes[u], &nodes[v]));
            }
        } else if !gnd_edges.is_empty() {
            let idx = (next_u64() as usize) % gnd_edges.len();
            let (u, v) = gnd_edges.swap_remove(idx);
            delta.push_delete("grounds", sym2(&nodes[u], &nodes[v]));
        }

        session.apply_delta(&delta).expect("apply combined delta");
        assert_matches_fresh_oracle(&program, &session, &all_preds);
    }
}

#[test]
fn on_demand_why_provenance_dag_chains_modals_cycles_and_depth_limit() {
    let src = r#"
        #pragma epistemic_mode = faeel

        pred node(symbol).
        pred edge(symbol, symbol).
        pred supersedes(symbol, symbol).
        pred reach(symbol, symbol).
        pred eff_superseded(symbol).
        pred contested(symbol).

        node("a"). node("b"). node("c").
        edge("a", "b").
        edge("b", "c").
        edge("c", "a").
        supersedes("a", "b").
        supersedes("b", "a").

        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).

        eff_superseded(T) :- supersedes(S, T), not eff_superseded(S).
        contested(N) :- possible eff_superseded(N), not know eff_superseded(N).
    "#;

    let program = CpuProgram::compile(src).expect("compile");
    let mut session = CpuSession::new(program).expect("session");
    session.evaluate().expect("eval");

    // 1. Recursive positive derivation with cycle in graph: terminates cleanly & explains reach(a, c).
    let dag = session
        .explain("reach", &[sym("a"), sym("c")], 6)
        .expect("explain reach(a, c)");
    assert!(dag.is_explained());
    assert_eq!(dag.root().atom.truth, TruthValue::True);
    assert!(!dag.root().derivations.is_empty());
    // Must link back to EDB edges (a, b) and (b, c).
    assert!(
        dag.nodes
            .iter()
            .any(|n| n.is_edb && n.atom.predicate == "edge" && n.atom.tuple == sym2("a", "b")),
        "expected EDB edge(a, b) in provenance DAG"
    );
    assert!(
        dag.nodes
            .iter()
            .any(|n| n.is_edb && n.atom.predicate == "edge" && n.atom.tuple == sym2("b", "c")),
        "expected EDB edge(b, c) in provenance DAG"
    );

    // 2. Depth truncation: max_depth = 0 stops immediately and marks truncated_by_depth.
    let shallow = session
        .explain("reach", &[sym("a"), sym("c")], 0)
        .expect("shallow explain");
    assert!(shallow.root().truncated_by_depth);
    assert_eq!(shallow.nodes.len(), 1);

    // 3. FAEEL modal provenance: contested(a) supported by `possible eff_superseded(a)` and `not know eff_superseded(a)`.
    let modal_dag = session
        .explain("contested", &[sym("a")], 4)
        .expect("explain contested(a)");
    assert!(modal_dag.is_explained());
    let step = &modal_dag.root().derivations[0];
    assert!(
        step.rule_text.starts_with("contested(N) :- ")
            && !step.rule_text.contains(":- :-")
            && step.rule_text.ends_with('.')
            && !step.rule_text.ends_with(".."),
        "unexpected provenance rule_text formatting: {:?}",
        step.rule_text
    );
    assert!(step
        .premises
        .iter()
        .any(|p| p.kind == PremiseKind::Possible && p.node_id.is_some()));
    assert!(step
        .premises
        .iter()
        .any(|p| p.kind == PremiseKind::NotKnow && p.node_id.is_none()));

    // 4. False atom returns cleanly with truth == False and is_explained() == false.
    let false_dag = session
        .explain("contested", &[sym("c")], 4)
        .expect("explain false atom");
    assert_eq!(false_dag.root().atom.truth, TruthValue::False);
    assert!(!false_dag.is_explained());
}

#[test]
fn fail_closed_quotas_and_constraint_violations_roll_back_atomically() {
    let src = r#"
        pred edge(symbol, symbol).
        pred reach(symbol, symbol).
        pred forbidden(symbol).

        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).

        :- forbidden(X), reach(X, X).
    "#;
    let program = CpuProgram::compile(src).expect("compile");

    // 1. Constraint violation rolls back atomically.
    let mut session = CpuSession::new(program.clone()).expect("session");
    let ok_delta = EdbDelta::new()
        .insert("edge", sym2("a", "b"))
        .insert("forbidden", sym1("a"));
    session.apply_delta(&ok_delta).expect("ok delta");
    assert_eq!(sorted_symbols(&session, "reach"), vec!["a,b"]);

    let bad_cycle = EdbDelta::new().insert("edge", sym2("b", "a"));
    let err = session
        .apply_delta(&bad_cycle)
        .expect_err("self-cycle on forbidden node must violate constraint");
    assert!(
        matches!(err, XlogError::ConstraintViolation { .. }),
        "expected ConstraintViolation, got {err:?}"
    );
    // Verify exact atomic rollback of both EDB and derived `reach`.
    assert!(!session
        .edb_relation("edge")
        .unwrap()
        .contains(&[sym("b"), sym("a")]));
    assert_eq!(sorted_symbols(&session, "reach"), vec!["a,b"]);

    // 2. max_tuples_per_relation rolls back atomically.
    let cfg_rel = CpuConfig::default().with_max_tuples_per_relation(Some(3));
    session.set_config(cfg_rel).expect("set config");
    let big_delta = EdbDelta::new()
        .insert("edge", sym2("b", "c"))
        .insert("edge", sym2("c", "d"));
    let err = session
        .apply_delta(&big_delta)
        .expect_err("6 reach tuples exceeds limit of 3");
    assert!(
        matches!(err, XlogError::CapacityExceeded { .. }),
        "expected CapacityExceeded, got {err:?}"
    );
    assert_eq!(sorted_symbols(&session, "edge"), vec!["a,b"]);
    assert_eq!(sorted_symbols(&session, "reach"), vec!["a,b"]);

    // 3. max_total_tuples rolls back atomically.
    let cfg_tot = CpuConfig::default().with_max_total_tuples(Some(4));
    session.set_config(cfg_tot).expect("set config");
    let err = session
        .apply_delta(&big_delta)
        .expect_err("total tuples exceeds limit of 4");
    assert!(matches!(err, XlogError::CapacityExceeded { .. }));
    assert_eq!(sorted_symbols(&session, "edge"), vec!["a,b"]);
    assert_eq!(sorted_symbols(&session, "reach"), vec!["a,b"]);

    // 4. max_memory_bytes rolls back atomically.
    let cfg_mem = CpuConfig::default().with_max_memory_bytes(Some(128));
    session.set_config(cfg_mem).expect("set config");
    let err = session
        .apply_delta(&big_delta)
        .expect_err("memory exceeds 128 bytes");
    assert!(matches!(err, XlogError::CapacityExceeded { .. }));
    assert_eq!(sorted_symbols(&session, "edge"), vec!["a,b"]);
    assert_eq!(sorted_symbols(&session, "reach"), vec!["a,b"]);

    // 5. max_iterations rolls back atomically on deep chain.
    let cfg_iter = CpuConfig::default().with_max_iterations(1);
    session.set_config(cfg_iter).expect("set config");
    let chain = EdbDelta::new()
        .insert("edge", sym2("b", "c"))
        .insert("edge", sym2("c", "d"))
        .insert("edge", sym2("d", "e"));
    let err = session
        .apply_delta(&chain)
        .expect_err("chain depth exceeds max_iterations=1");
    assert!(matches!(err, XlogError::Execution(_)));
    assert_eq!(sorted_symbols(&session, "edge"), vec!["a,b"]);
    assert_eq!(sorted_symbols(&session, "reach"), vec!["a,b"]);

    // 6. Zero memory quota fails closed at validation time; zero wall-clock quota trips Timeout and rolls back.
    assert!(CpuConfig::default()
        .with_max_memory_bytes(Some(0))
        .validate()
        .is_err());
    session
        .set_config(CpuConfig::default().with_max_eval_ms(Some(0)))
        .expect("set zero timeout");
    let err = session
        .apply_delta(&big_delta)
        .expect_err("max_eval_ms=0 must trip Timeout fail-closed");
    assert!(
        matches!(err, XlogError::Timeout { .. }),
        "expected Timeout, got {err:?}"
    );
    assert_eq!(sorted_symbols(&session, "edge"), vec!["a,b"]);
    assert_eq!(sorted_symbols(&session, "reach"), vec!["a,b"]);

    // 7. Type mismatch fails closed without mutating session.
    session
        .set_config(CpuConfig::default())
        .expect("reset config");
    let wrong_type = EdbDelta::new().insert("edge", vec![ScalarValue::I64(1), ScalarValue::I64(2)]);
    assert!(matches!(
        session.apply_delta(&wrong_type),
        Err(XlogError::Type(_))
    ));
    assert_eq!(sorted_symbols(&session, "edge"), vec!["a,b"]);
}

#[test]
fn non_enforced_constraints_are_reportable_via_constraint_violations() {
    let src = r#"
        pred bad(symbol).
        bad("oops").
        :- bad(X).
    "#;
    let program = CpuProgram::compile(src).expect("compile");
    let mut session = CpuSession::with_config(
        program,
        CpuConfig::default().with_enforce_constraints(false),
    )
    .expect("session");
    session.evaluate().expect("eval without throwing");
    let violations = session.constraint_violations();
    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].index, 0);
    assert!(violations[0].description.contains("bad"));
    assert!(
        violations[0].description.starts_with(":- ")
            && !violations[0].description.contains(":- :-")
            && violations[0].description.ends_with('.')
            && !violations[0].description.ends_with(".."),
        "unexpected constraint description formatting: {:?}",
        violations[0].description
    );
}

#[test]
fn wfs_cyclic_epistemic_constraints_fire_with_exact_lu_semantics() {
    let src = r#"
        #pragma epistemic_mode = faeel
        pred node(symbol).
        pred supersedes(symbol, symbol).
        pred active_work(symbol).
        pred eff_superseded(symbol).
        pred downstream(symbol).

        eff_superseded(Target) :-
            supersedes(Src, Target),
            not eff_superseded(Src).
        downstream(N) :- eff_superseded(N).

        node("a").
        node("b").
        node("c").
        supersedes("a", "b").
        supersedes("b", "a").
        active_work("a").
        active_work("c").

        :- possible eff_superseded(N), active_work(N).
        :- active_work(N), not know eff_superseded(N).
        :- know eff_superseded(N), active_work(N).
        :- possible downstream(N), active_work(N).
    "#;
    let program = CpuProgram::compile(src).expect("compile");
    let mut session = CpuSession::with_config(
        program,
        CpuConfig::default().with_enforce_constraints(false),
    )
    .expect("session");
    session.evaluate().expect("eval");

    assert_eq!(
        session.truth_value("eff_superseded", &[sym("a")]),
        TruthValue::Undefined
    );
    assert_eq!(
        session.truth_value("eff_superseded", &[sym("c")]),
        TruthValue::False
    );

    let violations = session.constraint_violations();
    let indices: std::collections::BTreeSet<usize> = violations.iter().map(|v| v.index).collect();
    // Constraint 0 (`possible eff_superseded(a)`), 1 (`not know eff_superseded`), and 3 (`possible downstream(a)`) fire;
    // Constraint 2 (`know eff_superseded`) must NOT fire on Undefined atom `a`.
    assert!(indices.contains(&0));
    assert!(indices.contains(&1));
    assert!(!indices.contains(&2));
    assert!(indices.contains(&3));
}
