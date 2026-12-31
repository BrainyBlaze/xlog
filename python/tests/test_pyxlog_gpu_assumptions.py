"""Integration tests for the resident assumption solver in the installed GPU package."""

import pytest
import pyxlog

from conftest import skip_unless_pyxlog_cuda

skip_unless_pyxlog_cuda()


def test_session_keeps_base_clauses_and_replaces_previous_assumptions():
    session = pyxlog.GpuSatSession([[1], [-2, -3]], num_vars=4)
    raw = session.solve_assumptions([1, -1])
    assert raw == {"status": "unsat", "assignment": None, "core": [1, -1], "conflicts": 0}
    minimal = session.extract_mus([1, -1])
    assert minimal["status"] == "minimal"
    assert minimal["core"] == [-1]

    answer = session.extract_mus([4, 2, 3, 2])
    assert answer["status"] == "minimal"
    assert answer["assignment"] is None
    assert sorted(answer["core"]) == [2, 3]
    for remaining in answer["core"]:
        sat = session.solve_assumptions([remaining])
        assert sat["status"] == "sat"
        assert sat["core"] is None
        model = sat["assignment"]
        assert len(model) == 4 and model[0] and model[remaining - 1]
        assert not (model[1] and model[2])

    with pytest.raises(ValueError):
        session.solve_assumptions([1, -1, 5])
    for literal in (0, -(1 << 31), -5):
        with pytest.raises(ValueError):
            session.extract_mus([literal])
    result = session.extract_mus([-4, -4])
    assert result["status"] == "sat"
    assert result["assignment"][3] is False
    assert result["core"] is None


def test_empty_core_differs_from_an_undecided_search():
    session = pyxlog.GpuSatSession([[1, 2], [1, -2], [-1, 2], [-1, -2]], num_vars=3)
    for solve in (session.solve_assumptions, session.extract_mus):
        assert solve([], max_conflicts=1) == {
            "status": "budget_exhausted",
            "conflicts": 1,
            "assignment": None,
            "core": None,
        }
    assert session.extract_mus([3, -3], max_conflicts=1) == {
        "status": "trimmed_within_budget",
        "conflicts": 1,
        "assignment": None,
        "core": [3, -3],
    }
    complete = session.extract_mus([3, -3])
    assert complete["status"] == "minimal"
    assert complete["core"] == []
    assert complete["assignment"] is None


def test_constructor_validates_dimacs_input_and_memory_limit():
    for clauses in ([[0]], [[-(1 << 31)]], [[3]]):
        with pytest.raises(ValueError):
            pyxlog.GpuSatSession(clauses, num_vars=2)
    for memory in (0, 1 << 50):
        with pytest.raises(ValueError):
            pyxlog.GpuSatSession([[1]], memory_mb=memory)


def test_device_core_is_owned_and_stream_ordered_without_provider_transfers():
    import torch

    session = pyxlog.GpuSatSession([[1], [-2, -3]], num_vars=4)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        # The producer and consumer use a non-default stream. The solver
        # handoff must cover preceding writes and the result read.
        source = torch.tensor([4, 2, 2, 1], device="cuda", dtype=torch.int32)
        source[-1] = 3
        pair = torch.tensor([1, -1], device="cuda", dtype=torch.int32)
        before = session.host_transfer_stats()
        first = session.extract_mus_device(source)
        del source
        second = session.extract_mus_device(pair)
        core = torch.from_dlpack(first.core)
        count = torch.from_dlpack(first.core_len)
        status = torch.from_dlpack(first.status)
        error = torch.from_dlpack(first.error)
        conflicts = torch.from_dlpack(first.conflicts)
        other = torch.from_dlpack(second.core)
        same = torch.from_dlpack(first.core)
        # Read on this stream before the host observes either result.
        ordered = core.clone()
        assert session.host_transfer_stats() == before
        assert core.dtype == status.dtype == error.dtype == torch.int32
        assert count.dtype == torch.uint32
        assert conflicts.dtype == torch.uint64
        assert all(t.shape == (1,) for t in (status, error, count, conflicts))
        assert first.core.shape == (4,)
        assert core.data_ptr() == same.data_ptr() != other.data_ptr()
        assert status.item() == pyxlog.DeviceMusResult.MINIMAL
        assert error.item() == 0
        assert count.item() == 2
        assert sorted(ordered[:2].tolist()) == [2, 3]
        assert ordered[2:].tolist() == [0, 0]
        assert other.tolist() == [-1, 0]
        assert pair.tolist() == [1, -1]
        with pytest.raises(AttributeError):
            first.core = second.core

        # A foreign consumer can write its views. A later query must still
        # solve the original formula and return a private copy of its answer.
        core.fill_(0)
        count.zero_()
        status.fill_(-1)
        assert same.tolist() == [0, 0, 0, 0]
        assert other.tolist() == [-1, 0]
        assert session.extract_mus([1, -1])["core"] == [-1]
        del session, first, second
        assert other.tolist() == [-1, 0]


def test_device_core_reuse_preserves_the_logical_prefix_across_sat_sessions():
    import torch

    context = pyxlog.GpuContext(memory_mb=512)
    origin = context.sat_session([[1], [-2, -3]], num_vars=4)
    target = context.sat_session([[-2, -3]], num_vars=4)
    other = pyxlog.GpuContext(memory_mb=512).sat_session([[-2, -3]], num_vars=4)
    source = torch.tensor([4, 2, 2, 3], device="cuda", dtype=torch.int32)
    before = target.host_transfer_stats()
    first = origin.extract_mus_device(source)
    repeated = origin.extract_mus_device(first.core)
    transferred = target.extract_mus_device(repeated.core)
    # A plain DLPack vector describes all four entries, including the zero padding.
    padded = target.extract_mus_device(torch.from_dlpack(first.core))
    assert target.host_transfer_stats() == before

    with pytest.raises(RuntimeError, match="different provider"):
        other.extract_mus_device(first.core)
    with pytest.raises(ValueError, match="data column"):
        target.extract_mus_device(first.core_len)
    with pytest.raises(RuntimeError, match="i32"):
        target.extract_mus_device(first.conflicts)
    del context, origin, source, first, repeated
    assert torch.from_dlpack(transferred.status).item() == pyxlog.DeviceMusResult.MINIMAL
    assert torch.from_dlpack(transferred.core_len).item() == 2
    core = torch.from_dlpack(transferred.core)
    assert sorted(core[:2].tolist()) == [2, 3] and core[2:].tolist() == [0, 0]
    assert torch.from_dlpack(padded.status).item() == pyxlog.DeviceMusResult.ERROR
    assert torch.from_dlpack(padded.error).item() == pyxlog.DeviceMusResult.INVALID_INPUT


def test_native_column_reuse_reads_the_current_device_count_and_rejects_overflow():
    import torch

    session = pyxlog.GpuSatSession([[-2, -3]], num_vars=4)
    with torch.cuda.stream(torch.cuda.default_stream()):
        source = torch.tensor([2, 3, 4], device="cuda", dtype=torch.int32)
        result = session.extract_mus_device(source)
        count = torch.from_dlpack(result.core_len).view(torch.int32)
        before = session.host_transfer_stats()
        count.zero_()
        empty = session.extract_mus_device(result.core)
        count.fill_(4)
        bad = session.extract_mus_device(result.core)
        count.fill_(2)
        restored = session.extract_mus_device(result.core)
        assert session.host_transfer_stats() == before
        assert torch.from_dlpack(empty.status).item() == pyxlog.DeviceMusResult.SAT
        assert torch.from_dlpack(bad.status).item() == pyxlog.DeviceMusResult.ERROR
        assert torch.from_dlpack(bad.error).item() == pyxlog.DeviceMusResult.INVALID_INPUT
        assert torch.from_dlpack(bad.core_len).item() == 0
        assert torch.from_dlpack(restored.status).item() == pyxlog.DeviceMusResult.MINIMAL
        assert torch.from_dlpack(restored.core_len).item() == 2


def test_gpu_logic_bounds_feed_independent_sat_queries_with_their_own_counts():
    import torch

    context = pyxlog.GpuContext(memory_mb=512)
    logic = context.compile_logic(
        """
        #pragma epistemic_mode = faeel
        pred edge(i32, i32).
        pred literal(i32).
        edge(2, 3).
        edge(3, 2).
        literal(X) :- edge(X, Y), not know literal(Y).
        ?- literal(X).
        """
    ).session()
    solver = context.sat_session([[1], [-2, -3]], num_vars=4)
    logic.evaluate()
    bounds = logic.take_device_bounds(["literal"], copy_shared=True)["literal"]
    lower, upper = bounds.lower.columns[0], bounds.upper.columns[0]
    del bounds
    before = solver.host_transfer_stats()
    logic.set_strict_deterministic_d2h(True)
    try:
        certain = solver.extract_mus_device(lower)
        possible = solver.extract_mus_device(upper)
    finally:
        logic.set_strict_deterministic_d2h(False)
    assert solver.host_transfer_stats() == before
    del context, logic, solver, lower, upper
    assert torch.from_dlpack(certain.status).item() == pyxlog.DeviceMusResult.SAT
    assert torch.from_dlpack(certain.core_len).item() == 0
    assert torch.from_dlpack(possible.status).item() == pyxlog.DeviceMusResult.MINIMAL
    assert torch.from_dlpack(possible.core_len).item() == 2
    assert sorted(torch.from_dlpack(possible.core)[:2].tolist()) == [2, 3]


def test_device_core_distinguishes_empty_proof_unknown_and_trimmed():
    import torch

    session = pyxlog.GpuSatSession([[1, 2], [1, -2], [-1, 2], [-1, -2]], num_vars=3)
    result_type = pyxlog.DeviceMusResult
    for data, budget, outcome in (
        ([], 1, result_type.BUDGET_EXHAUSTED),
        ([3, -3], 1, result_type.TRIMMED_WITHIN_BUDGET),
        ([3, -3], 0, result_type.MINIMAL),
        ([], 0, result_type.MINIMAL),
    ):
        source = torch.tensor(data, device="cuda", dtype=torch.int32)
        before = session.host_transfer_stats()
        result = session.extract_mus_device(source, max_conflicts=budget)
        status = torch.from_dlpack(result.status)
        error = torch.from_dlpack(result.error)
        count = torch.from_dlpack(result.core_len)
        core = torch.from_dlpack(result.core)
        conflicts = torch.from_dlpack(result.conflicts)
        assert session.host_transfer_stats() == before
        assert status.item() == outcome
        assert error.item() == 0
        host = session.extract_mus(data, max_conflicts=budget)
        assert conflicts.item() == host["conflicts"]
        expected = host["core"] or []
        assert count.item() == len(expected)
        assert core.tolist() == expected + [0] * (len(core) - len(expected))


def test_device_assumptions_reject_bad_storage_and_report_invalid_logical_values():
    import torch

    session = pyxlog.GpuSatSession([[1]], num_vars=2)
    for wrong in (
        torch.ones(2, dtype=torch.int64, device="cuda"),
        torch.tensor([1, 1], dtype=torch.uint32, device="cuda"),
        torch.ones((2, 1), dtype=torch.int32, device="cuda"),
        torch.ones(4, dtype=torch.int32, device="cuda")[::2],
    ):
        with pytest.raises(RuntimeError):
            session.extract_mus_device(wrong)

    for invalid in (0, 3, -3, -(1 << 31)):
        source = torch.tensor([1, -1, invalid], device="cuda", dtype=torch.int32)
        result = session.extract_mus_device(source)
        assert torch.from_dlpack(result.status).item() == pyxlog.DeviceMusResult.ERROR
        assert torch.from_dlpack(result.error).item() == pyxlog.DeviceMusResult.INVALID_INPUT
        assert torch.from_dlpack(result.core_len).item() == 0
        assert torch.from_dlpack(result.core).tolist() == [0, 0, 0]

    result = session.extract_mus_device(torch.tensor([2, 2], device="cuda", dtype=torch.int32))
    assert torch.from_dlpack(result.status).item() == pyxlog.DeviceMusResult.SAT
    assert torch.from_dlpack(result.error).item() == 0
    assert torch.from_dlpack(result.core_len).item() == 0
