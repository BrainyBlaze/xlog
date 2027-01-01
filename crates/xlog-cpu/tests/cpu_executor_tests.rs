//! End-to-end tests for `xlog-cpu`: stratified Datalog, 3-valued WFS,
//! single-agent founded FAEEL, 3-phase DRed IVM differential equivalence,
//! on-demand Why-Provenance DAGs, and fail-closed resource quotas with atomic rollback.

use std::collections::{BTreeSet, HashMap, HashSet};

use xlog_core::{Result as XlogResult, XlogError};
use xlog_cpu::{
    explain_with_source, CpuConfig, CpuProgram, CpuRelation, CpuSession, EdbDelta, PremiseKind,
    ProvenanceProgram, ProvenanceRelationSource, ScalarValue, TruthValue, Tuple,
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
fn overloaded_predicates_keep_distinct_facts_updates_queries_and_proofs() -> XlogResult<()> {
    let program = CpuProgram::compile(
        r#"
        pred item(symbol). pred item(symbol, symbol).
        item("a"). item("a", "b").
        result(X) :- item(X).
        result(X, Y) :- item(X, Y).
        ?- result(X). ?- result(X, Y).
        "#,
    )?;
    for name in ["item", "result"] {
        assert!(program.schema(name).is_none());
        for arity in [1, 2] {
            assert_eq!(program.schemas()[&format!("{name}/{arity}")].arity(), arity);
        }
    }
    let mut session = CpuSession::new(program.clone())?;
    assert!(session.insert_edb("item", vec![sym("ambiguous")]).is_err());
    session.insert_edb("item/1", vec![sym("c")])?;
    session.evaluate()?;
    assert_eq!(sorted_symbols(&session, "result/1"), ["a", "c"]);
    assert_eq!(sorted_symbols(&session, "result/2"), ["a,b"]);
    assert!(session.query_results(0).unwrap().contains(&[sym("a")]));
    assert!(session
        .query_results(1)
        .unwrap()
        .contains(&[sym("a"), sym("b")]));
    let delta = EdbDelta::new()
        .delete("item/1", sym1("c"))
        .insert("item/2", sym2("c", "d"));
    session.apply_delta(&delta)?;
    assert_eq!(sorted_symbols(&session, "result/1"), ["a"]);
    assert_eq!(sorted_symbols(&session, "result/2"), ["a,b", "c,d"]);
    assert_matches_fresh_oracle(
        &program,
        &session,
        &["item/1", "item/2", "result/1", "result/2"],
    );
    for (name, args, fact) in [
        ("result/1", vec![sym("a")], "item/1"),
        ("result/2", vec![sym("c"), sym("d")], "item/2"),
    ] {
        let dag = session.explain(name, &args, 3)?;
        assert!(dag.is_explained());
        assert!(dag
            .nodes
            .iter()
            .any(|node| node.is_edb && node.atom.predicate == fact));
    }
    Ok(())
}

#[test]
fn overload_seen_only_in_a_query_or_constraint_keeps_its_schema() -> XlogResult<()> {
    let program = CpuProgram::compile(
        r#"
        item(5). other(5).
        ?- item(X). ?- item(X,Y).
        :- other(X,Y).
        "#,
    )?;
    assert_eq!(program.schemas()["item/2"].arity(), 2);
    assert_eq!(program.schemas()["other/2"].arity(), 2);
    let mut session = CpuSession::new(program)?;
    session.evaluate()?;
    assert_eq!(session.query_results(0).unwrap().len(), 1);
    assert!(session.query_results(1).unwrap().is_empty());
    assert!(CpuProgram::compile("item(5). ?- item(X,Y). ?- missing(X).").is_err());
    Ok(())
}

#[test]
fn structured_modal_keys_use_the_flat_signature_in_execution_and_proofs() -> XlogResult<()> {
    for key in ["[X,Y]", "pair(X,Y)"] {
        let program = CpuProgram::compile(&format!(
            "#pragma epistemic_mode = faeel\n\
             pred src(u32,u32). pred item(u32). pred item(u32,u32). pred seen(u32,u32). \
             src(5,9). item(5,9). item(4). seen(X,Y) :- src(X,Y), know item({key})."
        ))?;
        let mut session = CpuSession::new(program)?;
        session.evaluate()?;
        let dag = session.explain("seen", &[ScalarValue::U32(5), ScalarValue::U32(9)], 3)?;
        assert!(dag.is_explained());
        assert!(dag.root().derivations[0]
            .premises
            .iter()
            .any(|p| p.kind == PremiseKind::Know));
        assert!(dag
            .nodes
            .iter()
            .any(|n| n.is_edb && n.atom.predicate == "item/2"));
    }
    Ok(())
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
    assert_eq!(violations[0].witness_columns, vec!["X"]);
    assert_eq!(violations[0].witnesses, vec![sym1("oops")]);
    assert_eq!(
        session.constraint_witnesses(0).unwrap().sorted_tuples(),
        vec![sym1("oops")]
    );
}

#[test]
fn wfs_cyclic_epistemic_constraints_fire_with_exact_lu_semantics_and_witnesses() {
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
    let by_idx: std::collections::HashMap<usize, _> =
        violations.into_iter().map(|v| (v.index, v)).collect();

    // Constraint 0: `:- possible eff_superseded(N), active_work(N).` -> fires for `a` (`U`), not `c`.
    let c0 = by_idx
        .get(&0)
        .expect("possible eff_superseded(a) must trigger constraint 0");
    assert_eq!(c0.witness_columns, vec!["N"]);
    assert_eq!(c0.witnesses, vec![sym1("a")]);

    // Constraint 1: `:- not know eff_superseded(N), active_work(N).` -> fires for BOTH `a` (Undefined) and `c` (False).
    let c1 = by_idx
        .get(&1)
        .expect("not know eff_superseded must trigger constraint 1");
    assert_eq!(c1.witness_columns, vec!["N"]);
    let mut expected_c1 = vec![sym1("a"), sym1("c")];
    expected_c1.sort();
    assert_eq!(c1.witnesses, expected_c1);

    // Constraint 2: `:- know eff_superseded(N), active_work(N).` -> must NOT fire (`a` is Undefined, not True).
    assert!(
        !by_idx.contains_key(&2),
        "know eff_superseded must not fire on Undefined atom"
    );

    // Constraint 3: transitive dependent `downstream` -> fires for `a` via `possible downstream(a)`.
    let c3 = by_idx
        .get(&3)
        .expect("possible downstream(a) must trigger constraint 3");
    assert_eq!(c3.witness_columns, vec!["N"]);
    assert_eq!(c3.witnesses, vec![sym1("a")]);
}

#[test]
fn constraint_witness_tuples_report_multi_column_and_zero_arity_bindings() {
    let src = r#"
        pred edge(symbol, symbol).
        pred bad_pair(symbol, symbol).
        pred flag(symbol).

        bad_pair(X, Y) :- edge(X, Y), edge(Y, X).

        :- bad_pair(X, Y).
        :- flag(_).
    "#;
    let program = CpuProgram::compile(src).expect("compile");
    let mut session = CpuSession::with_config(
        program,
        CpuConfig::default().with_enforce_constraints(false),
    )
    .expect("session");
    session
        .apply_delta(
            &EdbDelta::new()
                .insert("edge", sym2("u", "v"))
                .insert("edge", sym2("v", "u"))
                .insert("flag", sym1("on")),
        )
        .expect("apply");

    let violations = session.constraint_violations();
    assert_eq!(violations.len(), 2);
    assert_eq!(violations[0].index, 0);
    assert_eq!(violations[0].witness_columns, vec!["X", "Y"]);
    let mut expected_pairs = vec![sym2("u", "v"), sym2("v", "u")];
    expected_pairs.sort();
    assert_eq!(violations[0].witnesses, expected_pairs);

    // Wildcard constraint compiles as 0-ary witness `{()}`.
    assert_eq!(violations[1].index, 1);
    assert!(violations[1].witness_columns.is_empty());
    assert_eq!(violations[1].witnesses, vec![Tuple::empty()]);

    // Enforced mode reports exact `witness_rows == 2` for constraint 0.
    session
        .set_config(CpuConfig::default().with_enforce_constraints(true))
        .expect("config");
    let err = session.evaluate().expect_err("must reject");
    match err {
        XlogError::ConstraintViolation {
            constraint_index,
            witness_rows,
            ..
        } => {
            assert_eq!(constraint_index, 0);
            assert_eq!(witness_rows, 2);
        }
        other => panic!("expected ConstraintViolation, got {other:?}"),
    }
}

#[test]
fn apply_delta_with_changes_returns_exact_net_user_deltas() {
    let src = r#"
        pred edge(symbol, symbol).
        pred reach(symbol, symbol).
        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).
    "#;
    let program = CpuProgram::compile(src).expect("compile");
    let mut session = CpuSession::new(program).expect("session");

    // 1. Unmaterialized initial delta returns full initial additions.
    let (_stats, init_changes) = session
        .apply_delta_with_changes(
            &EdbDelta::new()
                .insert("edge", sym2("a", "b"))
                .insert("edge", sym2("b", "c")),
        )
        .expect("init delta");
    assert_eq!(init_changes["edge"].added.len(), 2);
    assert!(init_changes["edge"].removed.is_empty());
    assert_eq!(init_changes["reach"].added.len(), 3);
    assert!(init_changes.keys().all(|k| !k.starts_with("__xlog_cpu_")));

    // 2. Mixed delete + insert delta returns exact net added/removed across EDB and IDB.
    let (_stats, mixed) = session
        .apply_delta_with_changes(
            &EdbDelta::new()
                .delete("edge", sym2("b", "c"))
                .insert("edge", sym2("b", "d")),
        )
        .expect("mixed delta");
    assert_eq!(mixed["edge"].added, vec![sym2("b", "d")]);
    assert_eq!(mixed["edge"].removed, vec![sym2("b", "c")]);

    let mut reach_added = mixed["reach"].added.clone();
    reach_added.sort();
    let mut exp_added = vec![sym2("a", "d"), sym2("b", "d")];
    exp_added.sort();
    assert_eq!(reach_added, exp_added);

    let mut reach_removed = mixed["reach"].removed.clone();
    reach_removed.sort();
    let mut exp_removed = vec![sym2("a", "c"), sym2("b", "c")];
    exp_removed.sort();
    assert_eq!(reach_removed, exp_removed);

    // 3. No-op delta returns empty change map.
    let (_stats, noop) = session
        .apply_delta_with_changes(&EdbDelta::new().insert("edge", sym2("a", "b")))
        .expect("noop");
    assert!(noop.is_empty());
}

#[test]
fn fork_cow_shares_untouched_relations_and_isolates_mutations() {
    let src = r#"
        pred base_a(symbol).
        pred base_b(symbol).
        pred derived_a(symbol).
        pred derived_b(symbol).
        pred joined(symbol, symbol).

        derived_a(X) :- base_a(X).
        derived_b(Y) :- base_b(Y).
        joined(X, Y) :- derived_a(X), derived_b(Y).
    "#;
    let program = CpuProgram::compile(src).expect("compile");
    let mut parent = CpuSession::new(program).expect("session");
    let mut init = EdbDelta::new();
    for i in 0..50 {
        init.push_insert("base_a", sym1(&format!("a_{i}")));
    }
    init.push_insert("base_b", sym1("b_0"));
    parent.apply_delta(&init).expect("init");

    let mut fork = parent.fork_cow();
    // Before mutation, both `base_a` and `derived_a` share the exact same allocation.
    assert!(std::ptr::eq(
        parent.relation("base_a").unwrap(),
        fork.relation("base_a").unwrap()
    ));
    assert!(std::ptr::eq(
        parent.relation("derived_a").unwrap(),
        fork.relation("derived_a").unwrap()
    ));

    // Mutate only `base_b` in the fork (which reads `derived_a` via join!).
    fork.apply_delta(&EdbDelta::new().insert("base_b", sym1("b_1")))
        .expect("fork delta");

    // Untouched `base_a` and `derived_a` MUST remain zero-copy shared with parent!
    assert!(std::ptr::eq(
        parent.relation("base_a").unwrap(),
        fork.relation("base_a").unwrap()
    ));
    assert!(std::ptr::eq(
        parent.relation("derived_a").unwrap(),
        fork.relation("derived_a").unwrap()
    ));
    // Mutated relations diverged cleanly without touching parent!
    assert_eq!(parent.relation("derived_b").unwrap().len(), 1);
    assert_eq!(fork.relation("derived_b").unwrap().len(), 2);
    assert_eq!(parent.relation("joined").unwrap().len(), 50);
    assert_eq!(fork.relation("joined").unwrap().len(), 100);
}

#[test]
fn key_restricted_dred_phase3_matches_fresh_eval_across_mixed_and_diamond_deltas() {
    let src = r#"
        pred edge(symbol, symbol).
        pred reach(symbol, symbol).
        pred two_hop(symbol, symbol).
        pred diag(symbol, symbol).

        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- edge(X, Y), reach(Y, Z).
        two_hop(X, Z) :- edge(X, Y), edge(Y, Z).
        diag(X, X) :- edge(X, X).
    "#;
    let program = CpuProgram::compile(src).expect("compile");
    let mut inc = CpuSession::new(program.clone()).expect("inc");

    // Seed a diamond + unrelated 40-edge chain so Phase 3 exercises key restriction.
    let mut edges: std::collections::BTreeSet<(String, String)> = std::collections::BTreeSet::new();
    for (u, v) in [
        ("a", "b"),
        ("b", "d"),
        ("a", "c"),
        ("c", "d"),
        ("d", "e"),
        ("e", "e"),
    ] {
        edges.insert((u.to_string(), v.to_string()));
    }
    for i in 0..40 {
        edges.insert((format!("n{i}"), format!("n{}", i + 1)));
    }
    let mut seed = EdbDelta::new();
    for (u, v) in &edges {
        seed.push_insert("edge", sym2(u, v));
    }
    inc.apply_delta(&seed).expect("seed");

    type EdgeDeltaStep<'a> = (Vec<(&'a str, &'a str)>, Vec<(&'a str, &'a str)>);
    let steps: Vec<EdgeDeltaStep<'_>> = vec![
        // Delete one branch of the diamond: reach(a, d) and reach(a, e) MUST survive via a->c->d!
        (vec![("a", "b")], vec![]),
        // Mixed delete + insert: delete the second branch while adding a shortcut and a new unrelated edge.
        (
            vec![("a", "c"), ("e", "e")],
            vec![("a", "d"), ("n40", "n41")],
        ),
        // Delete shortcut and break middle of chain, simultaneously bridging back.
        (
            vec![("a", "d"), ("n10", "n11")],
            vec![("n10", "n12"), ("b", "b")],
        ),
        // Delete all remaining diamond edges.
        (vec![("b", "d"), ("c", "d"), ("d", "e")], vec![("a", "e")]),
    ];

    for (dels, ins) in steps {
        let mut delta = EdbDelta::new();
        for (u, v) in dels {
            edges.remove(&(u.to_string(), v.to_string()));
            delta.push_delete("edge", sym2(u, v));
        }
        for (u, v) in ins {
            edges.insert((u.to_string(), v.to_string()));
            delta.push_insert("edge", sym2(u, v));
        }
        inc.apply_delta(&delta).expect("incremental delta");

        // Compare against a fresh from-scratch session.
        let mut fresh = CpuSession::new(program.clone()).expect("fresh");
        for (u, v) in &edges {
            fresh.insert_edb("edge", sym2(u, v)).expect("edb");
        }
        fresh.evaluate().expect("fresh eval");

        for pred in ["edge", "reach", "two_hop", "diag"] {
            assert_eq!(
                sorted_symbols(&inc, pred),
                sorted_symbols(&fresh, pred),
                "DRed Phase 3 mismatch on predicate '{pred}'"
            );
        }
    }
}

#[test]
fn provenance_hash_indexed_truncation_flags_and_node_limit() {
    let src = r#"
        pred grounds(symbol, symbol).
        pred base(symbol).
        pred supported(symbol).

        supported(T) :- grounds(S, T), base(S).
    "#;
    let program = CpuProgram::compile(src).expect("compile");
    let mut session = CpuSession::new(program).expect("session");
    let mut delta = EdbDelta::new();
    for i in 0..12 {
        let src_id = format!("ev_{i:02}");
        delta.push_insert("base", sym1(&src_id));
        delta.push_insert("grounds", sym2(&src_id, "rfc"));
    }
    // Add unrelated noise tuples to exercise hash-indexed filtering in `search_body`.
    for i in 0..500 {
        let noise = format!("noise_{i}");
        delta.push_insert("base", sym1(&noise));
        delta.push_insert("grounds", sym2(&noise, "other_target"));
    }
    session.apply_delta(&delta).expect("apply");

    // 1. Cap at 8 of 12 -> marks `truncated_by_derivations == true`.
    let cap8 = session
        .explain_with_limits("supported", &[sym("rfc")], 4, 8)
        .expect("explain cap 8");
    assert_eq!(cap8.root().derivations.len(), 8);
    assert!(cap8.root().truncated_by_derivations);
    assert!(cap8.is_truncated());

    // 2. Cap at exact count 12 -> ZERO false positive truncation!
    let cap12 = session
        .explain_with_limits("supported", &[sym("rfc")], 4, 12)
        .expect("explain cap 12");
    assert_eq!(cap12.root().derivations.len(), 12);
    assert!(!cap12.root().truncated_by_derivations);
    assert!(!cap12.truncated_by_node_limit);
    assert!(!cap12.is_truncated());

    // 3. Global `max_nodes = 4` bounds DAG node allocation and marks truncation explicitly.
    let bounded = session
        .explain_with_node_limit("supported", &[sym("rfc")], 4, 12, 4)
        .expect("explain max_nodes 4");
    assert_eq!(bounded.nodes.len(), 4);
    assert!(bounded.truncated_by_node_limit);
    assert!(bounded.root().truncated_by_node_limit);
    assert!(bounded.is_truncated());
}

#[test]
fn scalar_value_lookup_symbol_never_interns_unknown_strings() {
    let unique = "xlog_cpu_never_interned_probe_9e3779b97f4a7c15";
    // Other tests intern unrelated names in this process while this lookup runs.
    assert_eq!(xlog_core::symbol::lookup(unique), None);
    assert_eq!(ScalarValue::lookup_symbol(unique), None);
    assert_eq!(xlog_core::symbol::lookup(unique), None);

    let interned = ScalarValue::symbol("xlog_cpu_known_probe_sym");
    assert_eq!(
        ScalarValue::lookup_symbol("xlog_cpu_known_probe_sym"),
        Some(interned)
    );
}

#[test]
fn explain_handles_anonymous_wildcards_in_negated_and_modal_literals() {
    let src = r#"
        #pragma epistemic_mode = faeel

        pred base(i64).
        pred blocked(i64, i64).
        pred flag(i64, i64).
        pred tagged(i64, i64, i64).
        pred allowed_right(i64).
        pred allowed_left(i64).
        pred allowed_all(i64).
        pred allowed_const_mix(i64).
        pred allowed_ground(i64).
        pred cyc(i64, i64).
        pred active(i64).
        pred not_known_blocked(i64).
        pred not_possible_blocked(i64).

        base(1).
        base(2).
        blocked(2, 7).
        tagged(2, 7, 99).
        active(1).
        active(2).
        cyc(2, 10) :- active(2), not cyc(2, 10).

        allowed_right(X) :- base(X), not blocked(X, _).
        allowed_left(X) :- base(X), not blocked(_, X).
        allowed_all(X) :- base(X), not flag(_, _).
        allowed_const_mix(X) :- base(X), not tagged(X, 7, _).
        allowed_ground(X) :- base(X), not blocked(X, 7).
        not_known_blocked(X) :- active(X), not know cyc(X, _).
        not_possible_blocked(X) :- active(X), not possible cyc(X, _).
    "#;

    let program = CpuProgram::compile(src).expect("compile");
    let mut session = CpuSession::new(program).expect("session");
    session.evaluate().expect("eval");

    // 1. Right-side anonymous wildcard `not blocked(X, _)`: explains (1) without fabricating values.
    let dag = session
        .explain("allowed_right", &[ScalarValue::I64(1)], 4)
        .expect("explain allowed_right(1)");
    assert_eq!(dag.root().atom.truth, TruthValue::True);
    assert!(dag.is_explained());
    assert!(!dag.is_truncated());
    assert_eq!(dag.root().derivations.len(), 1);
    let neg_premise = dag.root().derivations[0]
        .premises
        .iter()
        .find(|p| p.kind == PremiseKind::Negated)
        .expect("negated wildcard premise");
    assert_eq!(neg_premise.text, "not blocked(1, _)");
    assert!(neg_premise.atom.is_none());
    assert!(neg_premise.node_id.is_none());

    // Blocked tuple (2) is False and not explained.
    let dag_blocked = session
        .explain("allowed_right", &[ScalarValue::I64(2)], 4)
        .expect("explain allowed_right(2)");
    assert_eq!(dag_blocked.root().atom.truth, TruthValue::False);
    assert!(!dag_blocked.is_explained());

    // 2. Reversed wildcard `not blocked(_, X)`: both 1 and 2 are not in col 1 (only 7 is).
    let dag_left = session
        .explain("allowed_left", &[ScalarValue::I64(1)], 4)
        .expect("explain allowed_left(1)");
    assert!(dag_left.is_explained());
    let left_neg = dag_left.root().derivations[0]
        .premises
        .iter()
        .find(|p| p.kind == PremiseKind::Negated)
        .expect("reversed wildcard premise");
    assert_eq!(left_neg.text, "not blocked(_, 1)");
    assert!(left_neg.atom.is_none());

    // 3. All-wildcard `not flag(_, _)`: holds while `flag` is empty.
    let dag_all = session
        .explain("allowed_all", &[ScalarValue::I64(1)], 4)
        .expect("explain allowed_all(1)");
    assert!(dag_all.is_explained());
    let all_neg = dag_all.root().derivations[0]
        .premises
        .iter()
        .find(|p| p.kind == PremiseKind::Negated)
        .expect("all-wildcard premise");
    assert_eq!(all_neg.text, "not flag(_, _)");
    assert!(all_neg.atom.is_none());

    // 4. Constant + wildcard mix `not tagged(X, 7, _)`.
    let dag_mix = session
        .explain("allowed_const_mix", &[ScalarValue::I64(1)], 4)
        .expect("explain allowed_const_mix(1)");
    assert!(dag_mix.is_explained());
    let mix_neg = dag_mix.root().derivations[0]
        .premises
        .iter()
        .find(|p| p.kind == PremiseKind::Negated)
        .expect("const-wildcard premise");
    assert_eq!(mix_neg.text, "not tagged(1, 7, _)");
    assert!(mix_neg.atom.is_none());

    // 5. Ground control `not blocked(X, 7)` keeps its structured ground `ProvenanceAtom`.
    let dag_ground = session
        .explain("allowed_ground", &[ScalarValue::I64(1)], 4)
        .expect("explain allowed_ground(1)");
    assert!(dag_ground.is_explained());
    let ground_neg = dag_ground.root().derivations[0]
        .premises
        .iter()
        .find(|p| p.kind == PremiseKind::Negated)
        .expect("ground negated premise");
    assert_eq!(ground_neg.text, "not blocked(1, 7)");
    let ground_atom = ground_neg.atom.as_ref().expect("ground atom preserved");
    assert_eq!(ground_atom.predicate, "blocked");
    assert_eq!(
        ground_atom.tuple,
        Tuple::new(vec![ScalarValue::I64(1), ScalarValue::I64(7)])
    );
    assert_eq!(ground_atom.truth, TruthValue::False);

    // 6. Negated epistemic modals with wildcard under 3-valued WFS:
    // `cyc(2, 10)` is Undefined (`in U`, `not in L`), so for X=2:
    // `not know cyc(2, _)` holds, while `not possible cyc(2, _)` fails.
    let dag_not_know_2 = session
        .explain("not_known_blocked", &[ScalarValue::I64(2)], 4)
        .expect("explain not_known_blocked(2)");
    assert!(dag_not_know_2.is_explained());
    let nk_premise = dag_not_know_2.root().derivations[0]
        .premises
        .iter()
        .find(|p| p.kind == PremiseKind::NotKnow)
        .expect("not know wildcard premise");
    assert_eq!(nk_premise.text, "not know cyc(2, _)");
    assert!(nk_premise.atom.is_none());

    let dag_not_possible_2 = session
        .explain("not_possible_blocked", &[ScalarValue::I64(2)], 4)
        .expect("explain not_possible_blocked(2)");
    assert_eq!(dag_not_possible_2.root().atom.truth, TruthValue::False);
    assert!(!dag_not_possible_2.is_explained());

    let dag_not_possible_1 = session
        .explain("not_possible_blocked", &[ScalarValue::I64(1)], 4)
        .expect("explain not_possible_blocked(1)");
    assert!(dag_not_possible_1.is_explained());
    let np_premise = dag_not_possible_1.root().derivations[0]
        .premises
        .iter()
        .find(|p| p.kind == PremiseKind::NotPossible)
        .expect("not possible wildcard premise");
    assert_eq!(np_premise.text, "not possible cyc(1, _)");
    assert!(np_premise.atom.is_none());

    // 7. Delta insert removes the tuple and explanation; delta delete restores both cleanly.
    let mut insert_delta = EdbDelta::new();
    insert_delta.push_insert(
        "blocked",
        Tuple::new(vec![ScalarValue::I64(1), ScalarValue::I64(42)]),
    );
    insert_delta.push_insert(
        "flag",
        Tuple::new(vec![ScalarValue::I64(5), ScalarValue::I64(6)]),
    );
    session.apply_delta(&insert_delta).expect("insert delta");

    let after_insert = session
        .explain("allowed_right", &[ScalarValue::I64(1)], 4)
        .expect("explain after insert");
    assert_eq!(after_insert.root().atom.truth, TruthValue::False);
    assert!(!after_insert.is_explained());

    let all_after_insert = session
        .explain("allowed_all", &[ScalarValue::I64(1)], 4)
        .expect("explain all-wildcard after insert");
    assert_eq!(all_after_insert.root().atom.truth, TruthValue::False);
    assert!(!all_after_insert.is_explained());

    let mut delete_delta = EdbDelta::new();
    delete_delta.push_delete(
        "blocked",
        Tuple::new(vec![ScalarValue::I64(1), ScalarValue::I64(42)]),
    );
    delete_delta.push_delete(
        "flag",
        Tuple::new(vec![ScalarValue::I64(5), ScalarValue::I64(6)]),
    );
    session.apply_delta(&delete_delta).expect("delete delta");

    let after_restore = session
        .explain("allowed_right", &[ScalarValue::I64(1)], 4)
        .expect("explain after restore");
    assert_eq!(after_restore.root().atom.truth, TruthValue::True);
    assert!(after_restore.is_explained());
    assert!(!after_restore.is_truncated());
    assert_eq!(after_restore.root().derivations.len(), 1);
    assert!(after_restore.root().derivations[0]
        .premises
        .iter()
        .any(|p| p.kind == PremiseKind::Negated
            && p.text == "not blocked(1, _)"
            && p.atom.is_none()));
}

#[test]
fn demand_driven_provenance_source_only_touches_predicates_in_target_cone() {
    let src = r#"
        pred base(symbol).
        pred blocked(symbol, symbol).
        pred unused_heavy(symbol, symbol).
        pred allowed(symbol).
        pred unused_derived(symbol).

        base("a").
        base("b").
        blocked("b", "k1").
        unused_heavy("x", "y").

        allowed(X) :- base(X), not blocked(X, _).
        unused_derived(X) :- unused_heavy(X, _).
    "#;

    let parsed = xlog_logic::parse_program(src).expect("parse");
    let normalized = xlog_logic::normalize_program_for_execution(parsed).expect("normalize");
    let cpu_prog = CpuProgram::compile(src).expect("compile");
    let mut session = CpuSession::new(cpu_prog.clone()).expect("session");
    session.evaluate().expect("eval");

    let prov_prog = ProvenanceProgram::from_normalized_program(
        &normalized,
        cpu_prog.schemas().clone(),
        HashSet::new(),
    );

    struct LazyCountingSource<'a> {
        session: &'a CpuSession,
        accessed_relations: BTreeSet<String>,
        cache: HashMap<String, CpuRelation>,
    }

    impl ProvenanceRelationSource for LazyCountingSource<'_> {
        fn edb_contains(&mut self, predicate: &str, tuple: &Tuple) -> XlogResult<bool> {
            Ok(self
                .session
                .edb_relation(predicate)
                .is_some_and(|rel| rel.contains_tuple(tuple)))
        }

        fn lower_relation(&mut self, predicate: &str) -> XlogResult<Option<&CpuRelation>> {
            self.accessed_relations.insert(predicate.to_string());
            if !self.cache.contains_key(predicate) {
                if let Some(rel) = self.session.relation(predicate) {
                    self.cache.insert(predicate.to_string(), rel.clone());
                }
            }
            Ok(self.cache.get(predicate))
        }
    }

    let mut lazy = LazyCountingSource {
        session: &session,
        accessed_relations: BTreeSet::new(),
        cache: HashMap::new(),
    };

    let dag_from_source =
        explain_with_source(&prov_prog, &mut lazy, "allowed", &[sym("a")], 4).expect("explain");
    let dag_from_session = session
        .explain("allowed", &[sym("a")], 4)
        .expect("session explain");

    assert_eq!(dag_from_source, dag_from_session);
    assert!(dag_from_source.is_explained());
    assert!(
        !lazy.accessed_relations.contains("unused_heavy"),
        "demand-driven provenance must not touch unrelated EDB predicates"
    );
    assert!(
        !lazy.accessed_relations.contains("unused_derived"),
        "demand-driven provenance must not touch unrelated IDB predicates"
    );
    assert!(lazy.accessed_relations.contains("allowed"));
    assert!(lazy.accessed_relations.contains("base"));
    assert!(lazy.accessed_relations.contains("blocked"));
}
