"""Tests for Python Soft-ILP DiagProj ergonomics and zero-D2H GPU DLPack VJP/fit paths."""
from __future__ import annotations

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

    with pytest.raises(ValueError, match="right_relation"):
        fit_soft_rule_ensemble(rels, queries, [("chain", "edge")], backend="cpu")

    with pytest.raises(ValueError, match="incompatible"):
        fit_soft_rule_ensemble(
            rels, queries, rules, return_dlpack_outputs=True, backend="cpu"
        )

    with pytest.raises(ValueError, match="unsupported backend"):
        fit_soft_rule_ensemble(rels, queries, rules, backend="invalid")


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

    # 4. Fail-closed on wrong dtype in GPU DLPack path (int64 instead of uint64).
    bad_q_x = torch.tensor(q_x_host, dtype=torch.int64, device="cuda")
    with pytest.raises((ValueError, RuntimeError)):
        prog.fit_soft_rule_ensemble(
            cuda_rels,
            (bad_q_x, q_y, q_labels),
            rules,
            backend="gpu",
        )
