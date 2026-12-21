import pytest

torch = pytest.importorskip("torch")
pyxlog = pytest.importorskip("pyxlog")

from conftest import skip_unless_pyxlog_cuda

skip_unless_pyxlog_cuda()


SOURCE = """
pred left(i32).
pred right(i32).
pred out(i32).
out(X) :- left(X), right(X).
?- out(X).
"""


def _col(values):
    return torch.tensor(values, device="cuda", dtype=torch.int32)


@pytest.mark.parametrize("chain_enabled", [True, False], ids=["chain", "binary"])
def test_pyxlog_session_reuses_persistent_hash_index_after_relation_delta(
    monkeypatch, chain_enabled
):
    monkeypatch.setenv("XLOG_WCOJ_CHAIN_ENABLE", "1" if chain_enabled else "0")
    program = pyxlog.LogicProgram.compile(SOURCE, device=0, memory_mb=512)
    session = program.session()
    assert hasattr(session, "join_index_cache_stats")

    values = torch.arange(2500, device="cuda", dtype=torch.int32)
    session.put_relation("left", [values])
    session.put_relation("right", [values])
    session.reset_host_transfer_stats()

    result = session.evaluate()
    assert result.queries[0].num_rows == 2500

    for value in range(10_000, 10_005):
        stats = session.apply_relation_delta("left", insert_columns=[_col([value])])
        assert stats["changed_relations"] == 1
        assert stats["affected_sccs"] >= 1

    cache_stats = session.join_index_cache_stats()
    dispatch_stats = session.wcoj_dispatch_stats()
    assert cache_stats["builds"] >= 1
    assert cache_stats["hits"] >= 1
    assert cache_stats["entries"] >= 1
    assert cache_stats["stale_rejections"] == 0
    assert dispatch_stats["wcoj_error_decline_count"] == 0
    fallback = dispatch_stats["wcoj_fallback"]
    if chain_enabled:
        assert fallback["chain"] == 0
    else:
        assert fallback["chain"] > 0
    assert fallback["total"] == sum(
        fallback[route]
        for route in (
            "chain",
            "dedicated_multiway",
            "free_join",
            "planned_hash",
            "factorized_delta",
            "groupby_fusion",
        )
    )

    # One new key already exists on the left. The other arrives in the next delta.
    session.apply_relation_delta("right", insert_columns=[_col([10_000, 20_000])])
    updated = session.join_index_cache_stats()
    assert updated["invalidations"] > cache_stats["invalidations"]
    session.apply_relation_delta("left", insert_columns=[_col([20_000])])
    (query,) = session.evaluate().queries
    (column,) = query.tensors
    actual = torch.from_dlpack(column)
    assert actual.is_cuda
    expected = torch.cat((values, _col([10_000, 20_000])))
    torch.testing.assert_close(actual.sort().values, expected)
    assert session.join_index_cache_stats()["stale_rejections"] == 0
    transfer_stats = session.host_transfer_stats()
    assert transfer_stats["dtoh_calls"] == 0
    assert transfer_stats["htod_calls"] == 0
