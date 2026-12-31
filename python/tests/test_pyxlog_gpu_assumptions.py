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
