"""Guard tests: sparse trainer path must not fall back to dense APIs."""

import pytest

torch = pytest.importorskip("torch")
pyxlog = pytest.importorskip("pyxlog")

from conftest import skip_unless_pyxlog_cuda

skip_unless_pyxlog_cuda()

from pyxlog.ilp import train_only, TrainConfig
import pyxlog.ilp.backend as backend_mod
from pyxlog.ilp import trainer as trainer_mod


SOURCE = """
edge(1, 2). edge(2, 3). edge(3, 4). edge(4, 5).
learnable(W) :: reach(X, Y) :- bL(X, Z), bR(Z, Y).
"""
POS = [("reach", [1, 3]), ("reach", [2, 4])]
NEG = [("reach", [1, 1])]
SESSION_SOURCE = """
pred edge(u32, u32).
pred reach(u32, u32).
learnable(W) :: reach(X, Y) :- bL(X, Z), bR(Z, Y).
"""


def _u32_columns(left: list[int], right: list[int]) -> "list[torch.Tensor]":  # type: ignore[name-defined]
    return [
        torch.tensor(left, device="cuda", dtype=torch.int32),
        torch.tensor(right, device="cuda", dtype=torch.int32),
    ]


def test_sparse_backend_training_completes_an_attempt():
    """Execute a short training run through the sparse backend."""
    config = TrainConfig(
        step_budget_per_attempt=10,
        max_attempts=1,
        seed=42,
        debug_dense_mask=False,  # sparse backend
    )
    result = train_only(SOURCE, "W", POS, NEG, config)
    assert result.attempt_count >= 1


def test_compiled_ilp_program_put_relation_persists_across_reset_runtime():
    prog = pyxlog.IlpProgramFactory.compile(SESSION_SOURCE, device=0, memory_mb=512)
    assert hasattr(prog, "put_relation"), (
        "CompiledIlpProgram.put_relation must exist for relation-native strict training"
    )
    prog.put_relation("edge", _u32_columns([1, 2, 3], [2, 3, 4]))
    prog.reset_runtime()

    mask_dl = prog.batch_fact_membership_device("edge", [[1, 2], [2, 3], [9, 9]])
    mask = torch.from_dlpack(mask_dl)
    assert mask.device.type == "cuda"
    assert mask.cpu().tolist() == [True, True, False]


def test_train_on_compiled_relations_is_strict_only():
    train_from_compiled = getattr(trainer_mod, "train_on_compiled_relations", None)
    assert train_from_compiled is not None, (
        "trainer.train_on_compiled_relations must exist for relation-native strict training"
    )

    prog = pyxlog.IlpProgramFactory.compile(SESSION_SOURCE, device=0, memory_mb=512)
    prog.put_relation("edge", _u32_columns([1, 2, 3], [2, 3, 4]))
    positives = {"reach": _u32_columns([1], [3])}
    negatives = {}

    with pytest.raises(Exception, match="strict_gpu_native"):
        train_from_compiled(
            prog,
            "W",
            positives,
            negatives,
            TrainConfig(strict_gpu_native=False),
        )


def test_sparse_backend_internal_strict_apply_mask_is_hard_gated():
    prog = pyxlog.IlpProgramFactory.compile(SOURCE, device=0, memory_mb=512)
    backend = backend_mod.SparseMaskBackend()
    candidates = prog.valid_candidates("W", False)
    W = torch.zeros(len(candidates), device="cuda", requires_grad=True)

    with pytest.raises(RuntimeError, match="train_only"):
        backend.apply_mask(
            prog=prog,
            mask_name="W",
            W=W,
            tau=1.0,
            budget=2,
            candidates=candidates,
            n=prog.ilp_schema_size(),
            allow_recursive=False,
            strict_gpu_native=True,
        )


def test_sparse_backend_apply_mask_selected_path_is_zero_device_to_host():
    prog = pyxlog.IlpProgramFactory.compile(SOURCE, device=0, memory_mb=512)
    backend = backend_mod.SparseMaskBackend()
    candidates = prog.valid_candidates("W", False)
    W = torch.zeros(len(candidates), device="cuda", requires_grad=True)

    prog.reset_host_transfer_stats()
    backend.apply_mask(
        prog=prog,
        mask_name="W",
        W=W,
        tau=1.0,
        budget=2,
        candidates=candidates,
        n=prog.ilp_schema_size(),
        allow_recursive=False,
    )
    after = prog.host_transfer_stats()

    assert after["dtoh_calls"] == 0
    assert after["dtoh_bytes"] == 0


def test_sparse_device_to_host_counter_clean_after_mask_setup():
    """set_rule_mask_sparse must not increment the device-to-host transfer counter.

    The Rust implementation uses download_f64_untracked for the DLPack
    soft-probs import, so the device-to-host counter should remain at zero.
    """
    prog = pyxlog.IlpProgramFactory.compile(SOURCE, device=0, memory_mb=512)
    cands = prog.valid_candidates("W", False)
    c = len(cands)

    soft = torch.tensor([1.0 / c] * c, device="cuda", dtype=torch.float64)
    prog.reset_d2h_transfer_count()
    prog.set_rule_mask_sparse("W", list(range(c)), soft, 32)

    assert prog.d2h_transfer_count() == 0, (
        f"set_rule_mask_sparse incremented device-to-host counter to {prog.d2h_transfer_count()}"
    )


def test_legacy_sparse_api_rejected_in_strict_zero_device_to_host_mode():
    prog = pyxlog.IlpProgramFactory.compile(SOURCE, device=0, memory_mb=512)
    cands = prog.valid_candidates("W", False)
    c = len(cands)

    soft = torch.tensor([1.0 / c] * c, device="cuda", dtype=torch.float64)
    prog.set_strict_zero_dtoh(True)

    with pytest.raises(RuntimeError, match="strict_zero_dtoh"):
        prog.set_rule_mask_sparse("W", list(range(c)), soft, 32)


def test_strict_selected_device_mask_is_stored_as_runtime_sparse_device_variant():
    prog = pyxlog.IlpProgramFactory.compile(SOURCE, device=0, memory_mb=512)
    rel_names = prog.ilp_relation_names()
    k_reach = rel_names.index("reach")
    i_edge = rel_names.index("edge")

    prog.set_candidate_map([(i_edge, i_edge, k_reach)])
    prog.set_strict_zero_dtoh(True)
    prog.set_rule_mask_sparse_selected_device(
        "W",
        torch.tensor([0], device="cuda", dtype=torch.int32),
        torch.tensor([1.0], device="cuda", dtype=torch.float64),
    )

    assert prog.debug_ilp_mask_kind("W") == "sparse_device"


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.uint32, torch.uint64])
def test_device_mask_limits_the_ordered_selection_after_validating_all_ids(dtype):
    # Every candidate yields a distinct fact. The first candidate in the
    # catalog comes last in this request, just outside the rule budget.
    source = "\n".join(f"pred r{i}(u32, u32). r{i}({i}, 18)." for i in range(17))
    source += """
    pred via(u32, u32).
    via(18, 19).
    learnable(W) :: reach(X, Y) :- bL(X, Z), bR(Z, Y).
    """
    prog = pyxlog.IlpProgramFactory.compile(source, device=0, memory_mb=512, max_active_rules=16)
    names = prog.ilp_relation_names()
    right, head = names.index("via"), names.index("reach")
    candidates = [(names.index(f"r{i}"), right, head) for i in range(17)]
    prog.set_candidate_map(candidates)
    with pytest.raises(ValueError, match="duplicate candidate"):
        prog.set_candidate_map([candidates[-1], candidates[0], candidates[-1]])
    assert prog.candidate_map_len() == len(candidates)
    soft = torch.ones(17, dtype=torch.float32, device="cuda")

    def select(ids):
        selected = torch.tensor(ids, dtype=dtype, device="cuda")
        prog.set_rule_mask_sparse_selected_device("W", selected, soft)

    order = list(reversed(range(17)))
    select(order)
    for tail, reason in [(16, "duplicate"), (17, "out of range")]:
        with pytest.raises(ValueError, match=reason):
            select([*order[:-1], tail])
    prog.evaluate()
    assert sorted(prog.relation_facts("reach")) == [[i, 19] for i in range(1, 17)]
    assert sorted(prog.get_tagged_results()) == sorted((*entry, 1) for entry in candidates[1:])

    select(list(range(17)))
    prog.evaluate()
    assert sorted(prog.relation_facts("reach")) == [[i, 19] for i in range(16)]
    assert sorted(prog.get_tagged_results()) == sorted((*entry, 1) for entry in candidates[:16])


def test_strict_selected_device_public_api_rejects_out_of_range_ids():
    prog = pyxlog.IlpProgramFactory.compile(SOURCE, device=0, memory_mb=512)
    rel_names = prog.ilp_relation_names()
    k_reach = rel_names.index("reach")
    i_edge = rel_names.index("edge")

    prog.set_candidate_map([(i_edge, i_edge, k_reach)])
    prog.set_strict_zero_dtoh(True)

    with pytest.raises(ValueError, match="out of range"):
        prog.set_rule_mask_sparse_selected_device(
            "W",
            torch.tensor([7], device="cuda", dtype=torch.int64),
            torch.tensor([1.0], device="cuda", dtype=torch.float64),
        )


def test_strict_selected_device_public_api_rejects_duplicate_ids():
    prog = pyxlog.IlpProgramFactory.compile(SOURCE, device=0, memory_mb=512)
    rel_names = prog.ilp_relation_names()
    k_reach = rel_names.index("reach")
    i_edge = rel_names.index("edge")

    prog.set_candidate_map([(i_edge, i_edge, k_reach)])
    prog.set_strict_zero_dtoh(True)

    with pytest.raises(ValueError, match="duplicate"):
        prog.set_rule_mask_sparse_selected_device(
            "W",
            torch.tensor([0, 0], device="cuda", dtype=torch.int64),
            torch.tensor([1.0, 1.0], device="cuda", dtype=torch.float64),
        )


def test_strict_dense_selection_stops_before_reset_in_mixed_training():
    source = SOURCE + "learnable(V) :: reach(Y, X) :- bL(X, Z), bR(Z, Y)."
    prog = pyxlog.IlpProgramFactory.compile(source, device=0, memory_mb=512)
    names = prog.ilp_relation_names()
    edge, reach = names.index("edge"), names.index("reach")
    n = len(names)
    mask = torch.zeros(n ** 3, device="cuda", dtype=torch.float64)
    mask[(edge * n + edge) * n + reach] = 1.0
    prog.set_rule_mask("W", mask, mask, n)
    prog.evaluate()
    saved = prog.get_tagged_results()
    assert saved == [(edge, edge, reach, 3)]
    prog.set_strict_zero_dtoh(True)
    with pytest.raises(RuntimeError, match="strict_zero_dtoh.*dense"):
        prog.evaluate()

    prog.set_candidate_map([(edge, edge, reach)])
    probabilities = torch.tensor([0.75], device="cuda", dtype=torch.float64)
    prog.set_rule_mask_sparse_selected_device(
        "V", torch.tensor([0], device="cuda", dtype=torch.int32), probabilities,
    )
    prog.reset_host_transfer_stats()
    with pytest.raises(RuntimeError, match="strict_zero_dtoh.*dense"):
        prog.evaluate()
    with pytest.raises(RuntimeError, match="strict_zero_dtoh.*dense"):
        prog.compute_ilp_loss_grad_gpu(POS, NEG, probabilities)
    with pytest.raises(RuntimeError, match="strict_zero_dtoh.*dense"):
        prog.compute_ilp_loss_grad_gpu_relations(
            {"reach": _u32_columns([1], [3])}, {}, probabilities,
        )
    assert prog.host_transfer_stats()["dtoh_calls"] == 0
    prog.set_strict_zero_dtoh(False)
    assert prog.get_tagged_results() == saved
    assert sorted(prog.relation_facts("reach")) == [[1, 3], [2, 4], [3, 5]]


def test_strict_selected_device_evaluate_is_hard_gated_in_strict_mode():
    prog = pyxlog.IlpProgramFactory.compile(SOURCE, device=0, memory_mb=512)
    rel_names = prog.ilp_relation_names()
    k_reach = rel_names.index("reach")
    i_edge = rel_names.index("edge")

    prog.set_candidate_map([(i_edge, i_edge, k_reach)])
    prog.set_strict_zero_dtoh(True)
    prog.set_rule_mask_sparse_selected_device(
        "W",
        torch.tensor([0], device="cuda", dtype=torch.int64),
        torch.tensor([1.0], device="cuda", dtype=torch.float64),
    )

    with pytest.raises(RuntimeError, match="SparseDevice.*strict_zero_dtoh"):
        prog.evaluate()
