"""GPU-only: accepted epistemic evidence must condition the exact probability path.

Without CUDA these tests skip via the repo's `skip_unless_pyxlog_cuda()` gate
(see conftest.py): it raises instead of skipping when XLOG_REQUIRE_CUDA=1, the
environment variable `.github/workflows/cuda-ci.yml` sets globally. A skipped
run proves nothing: the acceptance protocol counts skip markers separately, and
a bare skip on that runner would misreport a real failure as an environment gap.
"""

import math

import pytest

from conftest import skip_unless_pyxlog_cuda

skip_unless_pyxlog_cuda()

torch = pytest.importorskip("torch")
pyxlog = pytest.importorskip("pyxlog")

KNOWN_FACT = """
pred fact().
pred accepted().

fact().

accepted() :- know fact().
"""

PROB_SOURCE = """
0.6::fact().
query(fact()).
"""


def _first_prob(result) -> float:
    from torch.utils.dlpack import from_dlpack

    return float(from_dlpack(result.prob).cpu().reshape(-1)[0])


def _wfs_cycle_session():
    program = pyxlog.LogicProgram.compile(
        """
        #pragma epistemic_mode = faeel
        pred edge(u32, u32).
        pred forbidden(u32).
        pred cyc(u32).
        edge(1, 2).
        edge(2, 1).
        cyc(X) :- edge(X, Y), not know cyc(Y).
        :- forbidden(X).
        ?- cyc(X).
        """,
        memory_mb=256,
    )
    return program.session()


def test_fork_cow_keeps_both_wfs_bounds_and_separate_hypotheses() -> None:
    parent = _wfs_cycle_session()
    parent.evaluate()
    before = parent.explain("cyc", (1,)).to_dict()
    parent.reset_deterministic_d2h_violations()
    parent.set_strict_deterministic_d2h(True)
    try:
        reads = parent.untracked_metadata_dtoh_count()
        allocated = parent.memory_stats()["allocated_bytes"]
        left, right = parent.fork_cow(), parent.fork_cow()
        assert parent.untracked_metadata_dtoh_count() == reads
        assert parent.deterministic_d2h_violation_count() == 0
        assert parent.memory_stats()["allocated_bytes"] == allocated
    finally:
        parent.set_strict_deterministic_d2h(False)
    for branch in (left, right):
        assert branch.undefined_tuples("cyc") == [(1,), (2,)]
        assert branch.explain("cyc", (1,)).to_dict() == before

    def column(value):
        return torch.tensor([value], device="cuda", dtype=torch.int32)

    def cut(x, y):
        return {"name": "edge", "delete_columns": [column(x), column(y)]}

    with pytest.raises(pyxlog.ConstraintViolationError) as rejected:
        left.apply_relation_delta_batch(
            [cut(2, 1), {"name": "forbidden", "insert_columns": [column(99)]}],
            constraint_key="X",
        )
    assert rejected.value.constraint_keys.values == (99,)
    assert left.undefined_tuples("cyc") == [(1,), (2,)]
    left.apply_relation_delta_batch([cut(2, 1)])
    assert right.undefined_tuples("cyc") == [(1,), (2,)]
    right.apply_relation_delta_batch([cut(1, 2)])
    assert parent.undefined_tuples("cyc") == [(1,), (2,)]
    assert parent.explain("cyc", (1,)).to_dict() == before
    for branch, true_value in ((left, 1), (right, 2)):
        assert branch.undefined_tuples("cyc") == []
        assert branch.export_relation_rows("cyc") == [[str(true_value)]]
        assert branch.explain("cyc", (true_value,)).target.truth == "true"
        assert branch.explain("cyc", (3 - true_value,)).target.truth == "false"


def test_recursive_know_premise_survives_fork_and_child_retraction() -> None:
    program = pyxlog.LogicProgram.compile(
        """
        #pragma epistemic_mode = faeel
        pred edge(u32, u32).
        pred cyc(u32).
        edge(1, 2).
        edge(2, 1).
        cyc(1).
        cyc(X) :- edge(X, Y), know cyc(Y).
        ?- cyc(X).
        """,
        memory_mb=256,
    )
    parent = program.session()
    parent.evaluate()
    proof = parent.explain("cyc", (2,))
    assert proof.target.truth == "true"
    support = proof.root().derivations[0].premises
    expected = {
        ("positive", (2, 1)),
        ("know", (1,)),
    }
    assert {(p.kind, p.atom.tuple) for p in support} == expected
    child = parent.fork_cow()
    assert child.explain("cyc", (2,)).to_dict() == proof.to_dict()
    columns = [torch.tensor([x], device="cuda", dtype=torch.int32) for x in (2, 1)]
    child.delete_relation("edge", columns)
    assert child.explain("cyc", (1,)).target.truth == "true"
    assert child.explain("cyc", (2,)).target.truth == "false"
    assert parent.explain("cyc", (2,)).to_dict() == proof.to_dict()
    child.insert_relation("edge", columns)
    restored = child.explain("cyc", (2,))
    assert restored.target.truth == "true"
    support = restored.root().derivations[0].premises
    assert {(p.kind, p.atom.tuple) for p in support} == expected
    assert parent.explain("cyc", (2,)).to_dict() == proof.to_dict()


def test_session_uses_both_wfs_bounds_and_keeps_them_on_delta_rejection() -> None:
    session = _wfs_cycle_session()

    def column(value: int):
        return torch.tensor([value], device="cuda", dtype=torch.int32)

    with pytest.raises(RuntimeError, match="evaluate"):
        session.undefined_tuples("cyc")
    session.evaluate()
    assert session.undefined_tuples("cyc") == [(1,), (2,)]
    assert session.undefined_tuples("edge") == []
    targets = [("cyc", (1,)), ("cyc", (2,)), ("cyc", (3,))]
    proofs = session.explain_many(targets)
    assert [proof.target.truth for proof in proofs] == ["undefined", "undefined", "false"]
    support = proofs[0].root().derivations[0].premises
    assert {p.kind for p in support} == {"positive", "not_know"}
    modal = next(p for p in support if p.kind == "not_know")
    assert modal.atom.tuple == (2,) and modal.atom.truth == "undefined"
    assert proofs[0].node(proofs[0].root_id).atom.tuple == (1,)
    with pytest.raises(KeyError):
        session.undefined_tuples("missing")
    events = []
    session.register_relation_callback(events.append)
    updates = [
        {"name": "edge", "delete_columns": [column(2), column(1)]},
        {"name": "forbidden", "insert_columns": [column(99)]},
    ]
    with pytest.raises(pyxlog.ConstraintViolationError) as rejected:
        session.apply_relation_delta_batch(updates, constraint_key="X")
    violation = rejected.value.violation
    assert rejected.value.violations == (violation,)
    assert rejected.value.constraint_keys.values == (99,)
    assert rejected.value.constraint_keys.unmatched_constraint_indices == ()
    assert violation.device is None
    assert isinstance(violation, pyxlog.ConstraintViolation)
    assert violation.index == 0
    assert violation.witness_columns == ("X",)
    assert violation.witnesses == ((99,),)
    assert violation.witness_count == 1
    assert violation.truncated is False
    with pytest.raises(AttributeError):
        violation.truncated = True
    with pytest.raises(TypeError):
        violation.witnesses[0][0] = 0
    assert events == []
    assert session.undefined_tuples("cyc") == [(1,), (2,)]
    assert sorted(session.export_relation_rows("edge")) == [["1", "2"], ["2", "1"]]
    assert session.export_relation_rows("forbidden") == []
    assert session.explain(*targets[0]).to_dict() == proofs[0].to_dict()

    stats = session.apply_relation_delta_debug(
        [{"name": "edge", "delete_columns": [column(2), column(1)]}],
        check_equivalence=True,
    )
    assert stats["equivalent_to_full_recompute"] is True
    assert session.undefined_tuples("cyc") == []
    assert session.export_relation_rows("cyc") == [["1"]]
    assert [g.target.truth for g in session.explain_many(targets)] == ["true", "false", "false"]
    assert [g.target.truth for g in proofs] == ["undefined", "undefined", "false"]
    session.apply_relation_delta("edge", insert_columns=[column(2), column(1)])
    session.evaluate()
    assert session.undefined_tuples("cyc") == [(1,), (2,)]
    assert violation.witnesses == ((99,),)
    session.clear_relations()
    with pytest.raises(RuntimeError, match="evaluate"):
        session.undefined_tuples("cyc")


def test_cached_wfs_quota_checks_rows_only_in_the_upper_bound() -> None:
    session = pyxlog.LogicProgram.compile(
        """
        #pragma epistemic_mode = faeel
        pred domain(u32).
        pred open_item(u32).
        pred pair(u32, u32).
        pred seen(u32).
        domain(1).
        domain(2).
        open_item(X) :- domain(X), not open_item(X).
        pair(X, Y) :- open_item(X), open_item(Y).
        seen(X) :- domain(X), possible open_item(X).
        ?- pair(X, Y).
        """,
        memory_mb=256,
    ).session()
    session.evaluate()
    expected = [(1, 1), (1, 2), (2, 1), (2, 2)]
    assert session.export_relation_rows("pair") == []
    assert session.undefined_tuples("pair") == expected
    with pytest.raises(RuntimeError, match="max_tuples_per_relation"):
        session.evaluate(max_tuples_per_relation=2)
    assert session.undefined_tuples("pair") == expected
    session.evaluate(max_tuples_per_relation=4)


def test_epistemic_evidence_reports_an_accepted_world_view() -> None:
    program = pyxlog.LogicProgram.compile(KNOWN_FACT)
    evidence = program.epistemic_evidence()

    assert evidence.epistemic_mode == "faeel"
    assert evidence.know_operator_count == 1
    assert evidence.accepted_world_views >= 1


def test_know_evidence_conditions_the_exact_query() -> None:
    program = pyxlog.LogicProgram.compile(KNOWN_FACT)
    result = program.evaluate_conditioned(PROB_SOURCE)

    # The unconditioned program gives 0.6; conditioning on `know fact()` must
    # drive it to certainty. If this is 0.6, the broadcast did not reach the
    # circuit and the whole surface is decorative.
    assert abs(_first_prob(result) - 1.0) < 1e-9

    # log Z_E is log P(evidence) by weighted model counting over the circuit.
    # fact() is an independent root at prior 0.6, so here that is ln(0.6).
    # Measured, not predicted.
    assert abs(result.log_z_e - math.log(0.6)) < 1e-9

    trace = result.trace
    assert trace["gpu_conditioned_know_evidence_facts"] == 1
    assert trace["gpu_conditioned_evidence_facts"] == 1
    assert trace["accepted_faeel_world_view_evidence_consumed"] == 1
    assert trace["gpu_knowledge_compilation_end_to_end_runs"] == 1
    assert trace["gpu_exact_query_evaluations"] == 1
    assert "cpu_only_probability_recomputations" not in trace
    assert "fixture_circuit_evaluations" not in trace


TUPLE_KEY = """
#pragma epistemic_mode = faeel

pred pair(u32, u32).
pred link(u32, u32).
pred matched(u32, u32).

pair(1, 2). pair(3, 3). pair(2, 9).
link(1, 2). link(3, 3).

matched(X, Y) :- pair(X, Y), know link(X, Y).

?- matched(X, Y).
"""

TUPLE_KEY_PROB = """
0.5::link(1, 2).
0.5::link(3, 3).
0.5::link(9, 9).
query(link(1, 2)).
query(link(3, 3)).
query(link(9, 9)).
"""


def test_only_known_atoms_are_conditioned() -> None:
    """The sharpest check: a fact outside the world view must keep its prior.

    link(1,2) and link(3,3) are known, link(9,9) is not. If all three came back
    at 1.0 the adapter would be conditioning on everything; if all three stayed
    at 0.5 it would be conditioning on nothing. Measured on GPU: 1.0, 1.0, 0.5.
    """
    program = pyxlog.LogicProgram.compile(TUPLE_KEY)
    result = program.evaluate_conditioned(TUPLE_KEY_PROB)

    from torch.utils.dlpack import from_dlpack

    # Pin the atom order instead of assuming it: without this, a consistent
    # reorder of the query results would fail the probability assertions below
    # for the wrong reason, and an atoms-vs-probabilities desync would not fail
    # them at all.
    assert [atom.replace(" ", "") for atom in result.atoms] == [
        "link(1,2)",
        "link(3,3)",
        "link(9,9)",
    ]

    probs = [float(x) for x in from_dlpack(result.prob).cpu().reshape(-1).tolist()]
    assert len(probs) == 3
    assert abs(probs[0] - 1.0) < 1e-9
    assert abs(probs[1] - 1.0) < 1e-9
    assert abs(probs[2] - 0.5) < 1e-9

    # `log_prob` comes out of a second device buffer and a second DLPack column
    # extraction: read it, or a swapped capsule ships green.
    log_probs = [
        float(x) for x in from_dlpack(result.log_prob).cpu().reshape(-1).tolist()
    ]
    assert len(log_probs) == 3
    for prob, log_prob in zip(probs, log_probs):
        assert abs(log_prob - math.log(prob)) < 1e-9

    # Two known facts at prior 0.5 each: ln(0.25) = -2 ln 2.
    assert abs(result.log_z_e - math.log(0.25)) < 1e-9
    assert result.trace["gpu_conditioned_know_evidence_facts"] == 2
    assert result.trace["gpu_conditioned_evidence_facts"] == 2
    assert "cpu_only_probability_recomputations" not in result.trace
    assert "fixture_circuit_evaluations" not in result.trace


def test_unconditioned_baseline_differs() -> None:
    """The same probabilistic program, without evidence, must give 0.6."""
    # skip_unless_pyxlog_cuda() already confirmed a live CUDA device at module
    # import time, so compile() and evaluate() run unconditionally here: a real
    # failure in either must raise, not be relabeled as a CUDA skip.
    plain = pyxlog.Program.compile(PROB_SOURCE)
    baseline = plain.evaluate()

    from torch.utils.dlpack import from_dlpack

    value = float(from_dlpack(baseline.prob).cpu().reshape(-1)[0])
    assert abs(value - 0.6) < 1e-9


def test_ordinary_program_is_rejected() -> None:
    program = pyxlog.LogicProgram.compile("pred a(u32).\na(1).\n?- a(X).\n")
    # Match the typed reason, not the bare word "epistemic": a G91 or recursion
    # rejection would also contain "epistemic" and would pass a substring check
    # while proving the wrong thing.
    reason = "Unsupported epistemic construct"
    with pytest.raises(RuntimeError, match=reason) as excinfo:
        program.epistemic_evidence()
    message = str(excinfo.value)
    assert "epistemic accepted-evidence handoff" in message
    assert "ordinary" in message


SPLIT_PROGRAM = """
pred fact().
pred accepted_a().
pred accepted_b().

fact().

accepted_a() :- know fact().
accepted_b() :- know fact().
"""


def test_multi_head_epistemic_program_is_rejected() -> None:
    """Two epistemic output heads compile to a split plan, which has no single
    accepted world view to hand to the probabilistic tier."""
    program = pyxlog.LogicProgram.compile(SPLIT_PROGRAM)
    reason = "Unsupported epistemic construct"
    with pytest.raises(RuntimeError, match=reason) as excinfo:
        program.epistemic_evidence()
    assert "single-component epistemic plan" in str(excinfo.value)


G91_KNOWN_FACT = """
#pragma epistemic_mode = g91

pred fact().
pred accepted().

fact().

accepted() :- know fact().
"""


def test_non_recursive_g91_program_conditions_and_names_its_mode() -> None:
    """The surface is not FAEEL-only: a non-recursive `#pragma epistemic_mode =
    g91` program lowers to a single-component epistemic plan and conditions
    exactly like its FAEEL twin. Only the recursive G91 shapes (positive
    `possible` cycles needing tuple-level compatibility) get a dedicated
    G91-compatibility plan and are rejected at planning. The two mode counters
    are what let a caller tell which mode supplied the evidence.
    """
    program = pyxlog.LogicProgram.compile(G91_KNOWN_FACT)

    evidence = program.epistemic_evidence()
    assert evidence.epistemic_mode == "g91"
    assert evidence.accepted_world_views >= 1

    result = program.evaluate_conditioned(PROB_SOURCE)
    assert abs(_first_prob(result) - 1.0) < 1e-9
    assert abs(result.log_z_e - math.log(0.6)) < 1e-9

    trace = result.trace
    assert trace["accepted_g91_world_view_evidence_consumed"] == 1
    assert trace["accepted_faeel_world_view_evidence_consumed"] == 0
    assert trace["gpu_conditioned_evidence_facts"] == 1
    assert "cpu_only_probability_recomputations" not in trace
    assert "fixture_circuit_evaluations" not in trace


MISSING_CALLER_RELATION = """
pred input_rel(u32).
pred flag().
pred accepted().

flag() :- input_rel(1).

accepted() :- know flag().
"""

MISSING_CALLER_RELATION_PROB = """
0.6::flag().
query(flag()).
"""


def test_empty_world_view_reports_zero_then_fails_closed() -> None:
    """`evaluate_conditioned` does NOT fall back to the unconditioned prior.

    `input_rel` is never supplied (this surface takes no `dlpack_inputs`), so no
    world view is accepted. `epistemic_evidence()` reports that without raising;
    `evaluate_conditioned()` raises rather than quietly returning the 0.6 prior.
    Fail-closed is the contract: a conditioned query that silently became
    unconditioned would be indistinguishable from a successful one, which is the
    failure the trace counters exist to expose.
    """
    program = pyxlog.LogicProgram.compile(MISSING_CALLER_RELATION)

    evidence = program.epistemic_evidence()
    assert evidence.accepted_world_views == 0
    assert evidence.accepted_candidates == 0
    assert evidence.final_output_rows == 0
    # The operator census comes from the plan, not the execution, so it stays
    # non-zero: "every counter at 0" was never the right check.
    assert evidence.know_operator_count == 1

    reason = "Unsupported epistemic construct"
    with pytest.raises(RuntimeError, match=reason) as excinfo:
        program.evaluate_conditioned(MISSING_CALLER_RELATION_PROB)
    message = str(excinfo.value)
    assert "accepted GPU world-view evidence" in message
    assert "non-empty accepted GPU final output" in message
