use xlog_cpu::{CpuProgram, CpuSession, EdbDelta, PremiseKind, ScalarValue, TruthValue, Tuple};

fn u32_tuple(values: &[u32]) -> Tuple {
    Tuple::new(values.iter().copied().map(ScalarValue::U32).collect())
}

#[test]
fn cyclic_negated_modal_wfs_converges_and_matches_ordinary_negation() {
    let variants = [
        ("cyc(X) :- edge(X, Y), not cyc(Y).", PremiseKind::Negated),
        (
            "cyc(X) :- edge(X, Y), not know cyc(Y).",
            PremiseKind::NotKnow,
        ),
        (
            "cyc(X) :- edge(X, Y), not possible cyc(Y).",
            PremiseKind::NotPossible,
        ),
    ];

    for (rule, kind) in variants {
        let src = format!(
            r#"
            #pragma epistemic_mode = faeel
            pred edge(u32, u32).
            pred base(u32).
            pred cyc(u32).
            pred ok_node(u32).
            edge(1, 2).
            edge(2, 1).
            base(10).
            {rule}
            ok_node(X) :- base(X), not edge(X, _).
            ?- cyc(X).
            "#
        );
        let program = CpuProgram::compile(&src).expect("compile cyclic WFS program");
        let mut session = CpuSession::new(program).expect("create session");
        let stats = session.evaluate().expect("cyclic WFS must converge");
        assert!(
            stats.wfs_iterations <= 4,
            "rule `{rule}` took too many WFS iterations: {}",
            stats.wfs_iterations
        );

        assert!(
            session.relation("cyc").expect("lower cyc").is_empty(),
            "rule `{rule}` lower bound must be empty on symmetric 2-cycle"
        );
        let mut upper_rows: Vec<_> = session
            .possible_relation("cyc")
            .expect("upper cyc")
            .iter()
            .cloned()
            .collect();
        upper_rows.sort();
        assert_eq!(
            upper_rows,
            vec![u32_tuple(&[1]), u32_tuple(&[2])],
            "rule `{rule}` upper bound mismatch"
        );
        assert_eq!(
            session.truth_value("cyc", &[ScalarValue::U32(1)]),
            TruthValue::Undefined
        );
        assert_eq!(
            session.truth_value("cyc", &[ScalarValue::U32(2)]),
            TruthValue::Undefined
        );
        assert_eq!(
            session.truth_value("ok_node", &[ScalarValue::U32(10)]),
            TruthValue::True
        );

        for id in [1, 2] {
            let dag = session.explain("cyc", &[ScalarValue::U32(id)], 4).unwrap();
            assert!(dag.is_explained(), "missing derivation for {rule} on {id}");
            assert!(dag.root().derivations[0]
                .premises
                .iter()
                .any(|p| p.kind == kind));
        }

        // Breaking the 2-cycle resolves cyc(2)=False and cyc(1)=True.
        let delta = EdbDelta::new().delete("edge", u32_tuple(&[2, 1]));
        session
            .apply_delta(&delta)
            .expect("apply cycle-breaking delta");
        assert_eq!(
            session.truth_value("cyc", &[ScalarValue::U32(1)]),
            TruthValue::True
        );
        assert_eq!(
            session.truth_value("cyc", &[ScalarValue::U32(2)]),
            TruthValue::False
        );

        // A true head can use the false neighbor (3), never the undefined one (2).
        let delta = EdbDelta::new()
            .insert("edge", u32_tuple(&[1, 3]))
            .insert("edge", u32_tuple(&[2, 2]));
        session.apply_delta(&delta).unwrap();
        assert_eq!(
            session.truth_value("cyc", &[ScalarValue::U32(2)]),
            TruthValue::Undefined
        );
        let dag = session.explain("cyc", &[ScalarValue::U32(1)], 4).unwrap();
        assert_eq!(dag.target.truth, TruthValue::True);
        assert_eq!(
            dag.root().derivations.len(),
            1,
            "unsupported proof for {rule}"
        );
        let guard = dag.root().derivations[0]
            .premises
            .iter()
            .find(|premise| premise.kind == kind)
            .expect("negative premise");
        assert_eq!(guard.atom.as_ref().unwrap().tuple, u32_tuple(&[3]));
    }
}

#[test]
fn positive_intra_scc_possible_cycle_remains_founded_and_lower_strata_modals_stay_exact() {
    let src = r#"
        #pragma epistemic_mode = faeel
        pred edge(u32, u32).
        pred cyc(u32).
        pred self_pos(u32).
        pred known_cyc(u32).
        pred not_known_cyc(u32).
        pred possible_cyc(u32).
        pred node(u32).

        node(1).
        node(2).
        node(3).
        edge(1, 2).
        edge(2, 1).

        cyc(X) :- edge(X, Y), not know cyc(Y).
        self_pos(X) :- node(X), possible self_pos(X).

        known_cyc(X) :- node(X), know cyc(X).
        not_known_cyc(X) :- node(X), not know cyc(X).
        possible_cyc(X) :- node(X), possible cyc(X).
    "#;
    let program = CpuProgram::compile(src).expect("compile");
    let mut session = CpuSession::new(program).expect("session");
    session.evaluate().expect("eval");

    // Unfounded positive `possible` cycle has empty extension under FAEEL.
    assert!(session.relation("self_pos").unwrap().is_empty());
    assert!(session.possible_relation("self_pos").unwrap().is_empty());

    // Strictly lower WFS predicate `cyc` (1,2 Undefined; 3 False) preserves exact L/U modal semantics.
    assert!(session.relation("known_cyc").unwrap().is_empty());
    let mut not_known_rows: Vec<_> = session
        .relation("not_known_cyc")
        .unwrap()
        .iter()
        .cloned()
        .collect();
    not_known_rows.sort();
    assert_eq!(
        not_known_rows,
        vec![u32_tuple(&[1]), u32_tuple(&[2]), u32_tuple(&[3])]
    );
    let mut possible_rows: Vec<_> = session
        .relation("possible_cyc")
        .unwrap()
        .iter()
        .cloned()
        .collect();
    possible_rows.sort();
    assert_eq!(possible_rows, vec![u32_tuple(&[1]), u32_tuple(&[2])]);
    for name in ["not_known_cyc", "possible_cyc"] {
        let dag = session.explain(name, &[ScalarValue::U32(1)], 4).unwrap();
        assert_eq!(dag.target.truth, TruthValue::True);
        assert!(
            dag.is_explained(),
            "missing lower-stratum support for {name}"
        );
    }
}
