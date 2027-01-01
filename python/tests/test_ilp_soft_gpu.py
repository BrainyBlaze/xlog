"""Tests for Python Soft-ILP DiagProj ergonomics and zero-D2H GPU DLPack VJP/fit paths."""
from __future__ import annotations

import gc
import os

import pytest
import torch

import pyxlog
from pyxlog.ilp import evaluate_soft_ensemble_vjp, fit_soft_rule_ensemble

REQUIRE_CUDA = os.environ.get("XLOG_REQUIRE_CUDA") == "1"


def _require_cuda_or_skip() -> None:
    if not torch.cuda.is_available():
        if REQUIRE_CUDA:
            pytest.fail("XLOG_REQUIRE_CUDA=1 but torch.cuda.is_available() is False")
        pytest.skip("CUDA unavailable")


def test_diag_proj_and_backend_validation_on_cpu() -> None:
    rels = [
        ("edge", [1, 1, 2], [10, 11, 20], [0.8, 0.5, 0.9]),
        ("empty", [], [], []),
    ]
    queries = [(1, 1, 1.0), (2, 2, 1.0), (1, 2, 0.0), (9, 9, 0.0)]
    rules = [
        ("diag_proj", "edge"),
        {"topology": "diag_proj", "left_relation": "empty"},
        ("chain", "edge", "empty"),
    ]

    fit = fit_soft_rule_ensemble(
        rels,
        queries,
        rules,
        initial_logits=[-1.0, -1.0, -1.0],
        semantics="noisy_or",
        learning_rate=0.25,
        steps=40,
        l1_penalty=0.02,
        backend="cpu",
    )
    assert fit["final_loss"] < fit["initial_loss"]
    assert fit["rule_weights"][0] > 0.8
    assert fit["rule_weights"][1] < 0.25
    assert fit["rule_weights"][2] < 0.25

    # Generator inputs must only be iterated once (even with backend="cpu").
    gen_fit = fit_soft_rule_ensemble(
        (r for r in rels),
        (q for q in queries),
        rules,
        initial_logits=[-1.0, -1.0, -1.0],
        semantics="noisy_or",
        learning_rate=0.25,
        steps=40,
        l1_penalty=0.02,
        backend="cpu",
    )
    assert abs(gen_fit["final_loss"] - fit["final_loss"]) < 1e-12

    with pytest.raises(ValueError, match="right_relation"):
        fit_soft_rule_ensemble(rels, queries, [("chain", "edge")], backend="cpu")

    with pytest.raises(ValueError, match="incompatible"):
        fit_soft_rule_ensemble(
            rels, queries, rules, return_dlpack_outputs=True, backend="cpu"
        )

    with pytest.raises(ValueError, match="unsupported backend"):
        fit_soft_rule_ensemble(rels, queries, rules, backend="invalid")


def test_soft_ilp_one_shot_iterators_preserve_all_relation_keys() -> None:
    edge = ("edge", [1, 3], [3, 4], [0.8, 0.2])
    unused = ("valid", [1], [1], [0.5])
    q_pairs = ([1], [4])
    rules = [("chain", "edge", "edge")]
    logits = [0.0]
    upstream = [1.0]

    for backend in ("auto", "cpu"):
        ref_two = evaluate_soft_ensemble_vjp(
            [unused, edge],
            q_pairs,
            rules,
            logits,
            upstream,
            semantics="noisy_or",
            backend=backend,
        )
        assert set(ref_two["grad_fact_probs"].keys()) == {"valid", "edge"}
        assert ref_two["grad_fact_probs"]["valid"] == [0.0]
        assert ref_two["grad_fact_probs"]["edge"] == pytest.approx([0.1, 0.4], abs=1e-12)

        for candidate in (
            iter([unused, edge]),
            (item for item in [unused, edge]),
            [iter(unused), iter(edge)],
        ):
            got = evaluate_soft_ensemble_vjp(
                candidate,
                q_pairs,
                rules,
                logits,
                upstream,
                semantics="noisy_or",
                backend=backend,
            )
            assert set(got["grad_fact_probs"].keys()) == {"valid", "edge"}
            assert got["grad_fact_probs"]["valid"] == pytest.approx(
                ref_two["grad_fact_probs"]["valid"], abs=1e-12
            )
            assert got["grad_fact_probs"]["edge"] == pytest.approx(
                ref_two["grad_fact_probs"]["edge"], abs=1e-12
            )
            assert got["predictions"] == pytest.approx(ref_two["predictions"], abs=1e-12)
            assert got["grad_rule_logits"] == pytest.approx(
                ref_two["grad_rule_logits"], abs=1e-12
            )

        ref_one = evaluate_soft_ensemble_vjp(
            [edge],
            q_pairs,
            rules,
            logits,
            upstream,
            semantics="noisy_or",
            backend=backend,
        )
        for candidate in (iter([edge]), (item for item in [edge]), [iter(edge)]):
            got = evaluate_soft_ensemble_vjp(
                candidate,
                q_pairs,
                rules,
                logits,
                upstream,
                semantics="noisy_or",
                backend=backend,
            )
            assert set(got["grad_fact_probs"].keys()) == {"edge"}
            assert got["grad_fact_probs"]["edge"] == pytest.approx(
                ref_one["grad_fact_probs"]["edge"], abs=1e-12
            )
            assert got["predictions"] == pytest.approx(ref_one["predictions"], abs=1e-12)

        ref_fit = fit_soft_rule_ensemble(
            [unused, edge],
            ([1], [4], [1.0]),
            rules,
            initial_logits=[0.0],
            semantics="noisy_or",
            steps=5,
            backend=backend,
        )
        for candidate in (iter([unused, edge]), [iter(unused), iter(edge)]):
            got_fit = fit_soft_rule_ensemble(
                candidate,
                ([1], [4], [1.0]),
                rules,
                initial_logits=[0.0],
                semantics="noisy_or",
                steps=5,
                backend=backend,
            )
            assert got_fit["final_loss"] == pytest.approx(ref_fit["final_loss"], abs=1e-12)
            assert got_fit["rule_logits"] == pytest.approx(ref_fit["rule_logits"], abs=1e-12)


def test_gpu_dlpack_vjp_and_fit_zero_d2h_parity_with_cpu() -> None:
    _require_cuda_or_skip()

    host_rels = [
        ("rel0", [1, 1, 2], [10, 11, 20], [0.8, 0.5, 0.9]),
        ("rel1", [10, 11, 20], [4, 4, 5], [0.7, 0.6, 0.4]),
    ]
    cuda_rels = [
        (
            name,
            torch.tensor(a0, dtype=torch.uint64, device="cuda"),
            torch.tensor(a1, dtype=torch.uint64, device="cuda"),
            torch.tensor(p, dtype=torch.float64, device="cuda"),
        )
        for name, a0, a1, p in host_rels
    ]

    rules = [
        ("chain", "rel0", "rel1"),
        ("star", "rel0", "rel1"),
        ("fanout", "rel0", "rel1"),
        ("fanin", "rel0", "rel1"),
        ("diag_proj", "rel0"),
    ]
    q_x_host = [1, 2, 1, 9]
    q_y_host = [1, 2, 4, 9]
    labels_host = [1.0, 1.0, 0.0, 0.0]
    init_logits_host = [-0.5, -0.5, -0.5, -0.5, -0.5]
    upstream_host = [0.75, -0.4, 0.6, 0.25]

    q_x = torch.tensor(q_x_host, dtype=torch.uint64, device="cuda")
    q_y = torch.tensor(q_y_host, dtype=torch.uint64, device="cuda")
    q_labels = torch.tensor(labels_host, dtype=torch.float64, device="cuda")
    d_init_logits = torch.tensor(init_logits_host, dtype=torch.float64, device="cuda")
    d_upstream = torch.tensor(upstream_host, dtype=torch.float64, device="cuda")

    prog = pyxlog.IlpProgramFactory.compile(
        "rel0(1, 2). rel1(2, 3).\nlearnable(W) :: head(X, Y) :- rel0(X, Z), rel1(Z, Y).\n",
        device=0,
        memory_mb=64,
    )

    # 1. Zero-D2H VJP across all 3 semantics + exact parity vs CPU.
    for semantics, beta in [
        ("noisy_or", 10.0),
        ("godel", 10.0),
        ("smooth_max", 4.5),
    ]:
        cpu_vjp = evaluate_soft_ensemble_vjp(
            host_rels,
            (q_x_host, q_y_host),
            rules,
            init_logits_host,
            upstream_host,
            semantics=semantics,
            beta=beta,
            l1_penalty=0.02,
            backend="cpu",
        )

        prog.reset_d2h_transfer_count()
        gpu_vjp = prog.evaluate_soft_ensemble_vjp(
            cuda_rels,
            (q_x, q_y),
            rules,
            d_init_logits,
            d_upstream,
            semantics=semantics,
            beta=beta,
            l1_penalty=0.02,
            return_dlpack_outputs=True,
        )
        assert prog.d2h_transfer_count() == 0, f"{semantics}: expected 0 D2H on GPU VJP"

        for key in ("predictions", "rule_weights", "grad_rule_weights", "grad_rule_logits"):
            t = torch.from_dlpack(gpu_vjp[key])
            assert t.is_cuda and t.dtype == torch.float64
            assert torch.allclose(
                t.cpu(),
                torch.tensor(cpu_vjp[key], dtype=torch.float64),
                atol=1e-10,
                rtol=1e-10,
            ), f"{semantics} {key} mismatch"
        for name, _, _, _ in host_rels:
            gt = torch.from_dlpack(gpu_vjp["grad_fact_probs"][name])
            assert gt.is_cuda and gt.dtype == torch.float64
            assert torch.allclose(
                gt.cpu(),
                torch.tensor(cpu_vjp["grad_fact_probs"][name], dtype=torch.float64),
                atol=1e-10,
                rtol=1e-10,
            ), f"{semantics} grad_fact_probs[{name}] mismatch"

    # 2. Zero-D2H GPU Adam fitting + exact parity vs CPU.
    cpu_fit = fit_soft_rule_ensemble(
        host_rels,
        (q_x_host, q_y_host, labels_host),
        rules,
        initial_logits=init_logits_host,
        semantics="noisy_or",
        learning_rate=0.25,
        steps=40,
        l1_penalty=0.02,
        backend="cpu",
    )

    prog.reset_d2h_transfer_count()
    gpu_fit = prog.fit_soft_rule_ensemble(
        cuda_rels,
        (q_x, q_y, q_labels),
        rules,
        initial_logits=d_init_logits,
        semantics="noisy_or",
        learning_rate=0.25,
        steps=40,
        l1_penalty=0.02,
        return_dlpack_outputs=True,
    )
    assert prog.d2h_transfer_count() == 0, "expected 0 D2H on GPU fit with DLPack outputs"

    init_loss_t = torch.from_dlpack(gpu_fit["initial_loss"])
    final_loss_t = torch.from_dlpack(gpu_fit["final_loss"])
    logits_t = torch.from_dlpack(gpu_fit["rule_logits"])
    weights_t = torch.from_dlpack(gpu_fit["rule_weights"])
    assert all(t.is_cuda and t.dtype == torch.float64 for t in (init_loss_t, final_loss_t, logits_t, weights_t))
    assert abs(float(init_loss_t.item()) - cpu_fit["initial_loss"]) < 1e-10
    assert abs(float(final_loss_t.item()) - cpu_fit["final_loss"]) < 1e-10
    assert torch.allclose(
        logits_t.cpu(),
        torch.tensor(cpu_fit["rule_logits"], dtype=torch.float64),
        atol=1e-10,
        rtol=1e-10,
    )
    assert torch.allclose(
        weights_t.cpu(),
        torch.tensor(cpu_fit["rule_weights"], dtype=torch.float64),
        atol=1e-10,
        rtol=1e-10,
    )

    # 3. Standalone wrappers with return_dlpack_outputs=True, initial_logits=None,
    #    and return_dlpack_grads=True (device grad_fact_probs + host scalars).
    standalone_fit = fit_soft_rule_ensemble(
        cuda_rels,
        (q_x, q_y, q_labels),
        rules,
        semantics="noisy_or",
        learning_rate=0.25,
        steps=20,
        l1_penalty=0.01,
        return_dlpack_outputs=True,
        backend="gpu",
    )
    assert torch.from_dlpack(standalone_fit["final_loss"]).item() < torch.from_dlpack(
        standalone_fit["initial_loss"]
    ).item()

    grads_only_vjp = prog.evaluate_soft_ensemble_vjp(
        cuda_rels,
        (q_x, q_y),
        rules,
        d_init_logits,
        d_upstream,
        semantics="noisy_or",
        l1_penalty=0.02,
        return_dlpack_grads=True,
        return_dlpack_outputs=False,
    )
    assert isinstance(grads_only_vjp["predictions"], list)
    for name, _, _, _ in host_rels:
        gt = torch.from_dlpack(grads_only_vjp["grad_fact_probs"][name])
        assert gt.is_cuda and gt.dtype == torch.float64

    # 4. Mixed inputs (CUDA DLPack relations/queries + Python list initial_logits/upstream)
    #    must import per input with zero D2H of CUDA inputs, and host outputs must be accounted.
    prog.reset_d2h_transfer_count()
    prog.reset_host_transfer_stats()
    mixed_fit = prog.fit_soft_rule_ensemble(
        (r for r in cuda_rels),
        (q_x, q_y, q_labels),
        rules,
        initial_logits=init_logits_host,
        semantics="noisy_or",
        learning_rate=0.25,
        steps=40,
        l1_penalty=0.02,
        return_dlpack_outputs=True,
        backend="gpu",
    )
    assert prog.d2h_transfer_count() == 0
    assert prog.host_transfer_stats()["dtoh_calls"] == 0
    assert abs(float(torch.from_dlpack(mixed_fit["final_loss"]).item()) - cpu_fit["final_loss"]) < 1e-10

    prog.reset_d2h_transfer_count()
    prog.reset_host_transfer_stats()
    host_out_fit = prog.fit_soft_rule_ensemble(
        cuda_rels,
        (q_x, q_y, q_labels),
        rules,
        initial_logits=d_init_logits,
        semantics="noisy_or",
        learning_rate=0.25,
        steps=10,
        l1_penalty=0.02,
        return_dlpack_outputs=False,
        backend="gpu",
    )
    assert prog.d2h_transfer_count() > 0, "host downloads must be accounted by provider"
    assert isinstance(host_out_fit["final_loss"], float)

    # 5. Independent non-default PyTorch CUDA producer streams -> XLOG fit -> chained DeviceColumn VJP ->
    #    independent consumer stream: every producer verifies stream negotiation (`stream=1`) and sleeps
    #    before overwriting poisoned sentinel buffers, so missing stream order fails deterministically.
    class _DelayedStreamProducer:
        def __init__(self, stream: torch.cuda.Stream, sentinel: torch.Tensor, target: torch.Tensor):
            self.stream = stream
            self.requests: list[int | None] = []
            self.data = sentinel
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                torch.cuda._sleep(20_000_000)
                self.data.copy_(target, non_blocking=True)

        def __dlpack_device__(self):
            return self.data.__dlpack_device__()

        def __dlpack__(self, *, stream=None):
            self.requests.append(stream)
            with torch.cuda.stream(self.stream):
                return self.data.__dlpack__(stream=stream)

    producer_stream_a = torch.cuda.Stream()
    producer_stream_b = torch.cuda.Stream()
    consumer_stream = torch.cuda.Stream()

    p_rel0_a0 = _DelayedStreamProducer(
        producer_stream_a,
        torch.tensor([99, 99, 99], dtype=torch.uint64, device="cuda"),
        cuda_rels[0][1],
    )
    p_rel0_a1 = _DelayedStreamProducer(
        producer_stream_a,
        torch.tensor([99, 99, 99], dtype=torch.uint64, device="cuda"),
        cuda_rels[0][2],
    )
    p_rel0_p = _DelayedStreamProducer(
        producer_stream_a,
        torch.tensor([0.01, 0.01, 0.01], dtype=torch.float64, device="cuda"),
        cuda_rels[0][3],
    )
    p_qx = _DelayedStreamProducer(
        producer_stream_b,
        torch.tensor([999, 999, 999, 999], dtype=torch.uint64, device="cuda"),
        q_x,
    )
    p_qy = _DelayedStreamProducer(
        producer_stream_b,
        torch.tensor([888, 888, 888, 888], dtype=torch.uint64, device="cuda"),
        q_y,
    )
    p_labels = _DelayedStreamProducer(
        producer_stream_b,
        torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float64, device="cuda"),
        q_labels,
    )
    p_init_logits = _DelayedStreamProducer(
        producer_stream_b,
        torch.tensor([4.0, 4.0, 4.0, 4.0, 4.0], dtype=torch.float64, device="cuda"),
        d_init_logits,
    )
    p_upstream = _DelayedStreamProducer(
        producer_stream_a,
        torch.tensor([-9.0, -9.0, -9.0, -9.0], dtype=torch.float64, device="cuda"),
        d_upstream,
    )

    live_cuda_rels = [
        ("rel0", p_rel0_a0, p_rel0_a1, p_rel0_p),
        cuda_rels[1],
    ]
    prog.reset_d2h_transfer_count()
    prog.reset_host_transfer_stats()
    stream_fit = prog.fit_soft_rule_ensemble(
        live_cuda_rels,
        (p_qx, p_qy, p_labels),
        rules,
        initial_logits=p_init_logits,
        semantics="noisy_or",
        learning_rate=0.25,
        steps=40,
        l1_penalty=0.02,
        return_dlpack_outputs=True,
    )
    # Chain DeviceColumn output directly into evaluate_soft_ensemble_vjp with zero D2H.
    stream_vjp = prog.evaluate_soft_ensemble_vjp(
        live_cuda_rels,
        (p_qx, p_qy),
        rules,
        stream_fit["rule_logits"],
        p_upstream,
        semantics="noisy_or",
        l1_penalty=0.02,
        return_dlpack_outputs=True,
    )
    assert prog.d2h_transfer_count() == 0
    assert prog.host_transfer_stats()["dtoh_calls"] == 0
    assert p_rel0_a0.requests == [1, 1]
    assert p_qx.requests == [1, 1]
    assert p_init_logits.requests == [1]
    assert p_upstream.requests == [1]
    assert hasattr(stream_fit["rule_logits"], "__dlpack__")
    assert hasattr(stream_vjp["predictions"], "__dlpack__")
    assert stream_fit["rule_logits"].shape == (len(rules),)
    assert stream_fit["rule_logits"].scalar_type == "f64"

    with torch.cuda.stream(consumer_stream):
        c_final_loss = torch.from_dlpack(stream_fit["final_loss"]).clone()
        c_logits = torch.from_dlpack(stream_fit["rule_logits"]).clone()
        c_preds = torch.from_dlpack(stream_vjp["predictions"]).clone()
        c_grad_rel0 = torch.from_dlpack(stream_vjp["grad_fact_probs"]["rel0"]).clone()
    consumer_stream.synchronize()
    del stream_fit, stream_vjp
    gc.collect()

    assert abs(float(c_final_loss.item()) - cpu_fit["final_loss"]) < 1e-10
    assert torch.allclose(
        c_logits.cpu(),
        torch.tensor(cpu_fit["rule_logits"], dtype=torch.float64),
        atol=1e-10,
        rtol=1e-10,
    )
    expected_vjp_after_fit = evaluate_soft_ensemble_vjp(
        host_rels,
        (q_x_host, q_y_host),
        rules,
        cpu_fit["rule_logits"],
        upstream_host,
        semantics="noisy_or",
        l1_penalty=0.02,
        backend="cpu",
    )
    assert torch.allclose(
        c_preds.cpu(),
        torch.tensor(expected_vjp_after_fit["predictions"], dtype=torch.float64),
        atol=1e-10,
        rtol=1e-10,
    )
    assert torch.allclose(
        c_grad_rel0.cpu(),
        torch.tensor(expected_vjp_after_fit["grad_fact_probs"]["rel0"], dtype=torch.float64),
        atol=1e-10,
        rtol=1e-10,
    )

    # 6. Fail-closed on non-u64/f64 CUDA dtypes in auto/gpu (no silent D2H) and explicit widening on cpu,
    #    plus fail-closed on mixed column types within one relation.
    bad_q_x = torch.tensor(q_x_host, dtype=torch.int64, device="cuda")
    f32_labels = torch.tensor(labels_host, dtype=torch.float32, device="cuda")
    for mode in ("auto", "gpu"):
        with pytest.raises((ValueError, RuntimeError)):
            prog.fit_soft_rule_ensemble(
                cuda_rels,
                (bad_q_x, q_y, q_labels),
                rules,
                backend=mode,
            )
        with pytest.raises((ValueError, RuntimeError)):
            prog.fit_soft_rule_ensemble(
                cuda_rels,
                (q_x, q_y, f32_labels),
                rules,
                backend=mode,
            )
    widened_cpu_fit = prog.fit_soft_rule_ensemble(
        cuda_rels,
        (bad_q_x, q_y, f32_labels),
        rules,
        initial_logits=init_logits_host,
        semantics="noisy_or",
        learning_rate=0.25,
        steps=40,
        l1_penalty=0.02,
        backend="cpu",
    )
    assert abs(widened_cpu_fit["final_loss"] - cpu_fit["final_loss"]) < 1e-6
    with pytest.raises(ValueError, match="cannot mix"):
        prog.fit_soft_rule_ensemble(
            [("rel0", cuda_rels[0][1], [10, 11, 20], cuda_rels[0][3]), cuda_rels[1]],
            (q_x, q_y, q_labels),
            rules,
            backend="gpu",
        )
