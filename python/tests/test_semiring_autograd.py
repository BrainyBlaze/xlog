"""Pure-CPU verification that SemiringCircuitLayer forwards dynamic weights and passes gradcheck."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from pyxlog.autograd import SemiringCircuitLayer


class _ExactOrCircuitStub:
    """Analytic 2-variable OR query: Q = (x1 OR x2), unconditioned (E = true).

    Computes exact conditional semiring value V(Q) - V(true) and exact literal
    log-weight gradients for ``log_prob`` (beta=1) and ``smooth_max`` (beta > 0)
    so ``torch.autograd.gradcheck`` verifies SemiringCircuitLayer end-to-end on CPU.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[list[float], list[float], str, float, bool]] = []

    def evaluate_semiring(self, *args, **kwargs):  # pragma: no cover - must never be called
        raise AssertionError("SemiringCircuitLayer must call evaluate_semiring_with_weights")

    def evaluate_semiring_with_weights(
        self,
        log_weights_true,
        log_weights_false,
        *,
        semiring: str = "log_prob",
        beta: float = 1.0,
        return_grads: bool = False,
        memory_mb=None,
    ):
        import torch

        wt = [float(x) for x in log_weights_true]
        wf = [float(x) for x in log_weights_false]
        assert len(wt) == 3 and len(wf) == 3
        self.calls.append((wt, wf, semiring, float(beta), bool(return_grads)))

        b = 1.0 if semiring == "log_prob" else float(beta)

        def smooth_add(vals: list[float]) -> tuple[float, list[float]]:
            scaled = [b * v for v in vals]
            m = max(scaled)
            exps = [math.exp(s - m) for s in scaled]
            z = sum(exps)
            return (m + math.log(z)) / b, [e / z for e in exps]

        # 4 worlds for (x1, x2): (T,T), (T,F), (F,T), (F,F)
        w_all = [
            wt[1] + wt[2],
            wt[1] + wf[2],
            wf[1] + wt[2],
            wf[1] + wf[2],
        ]
        v_e, p_e = smooth_add(w_all)
        v_q, p_q = smooth_add(w_all[:3])  # Q = x1 OR x2 holds on first 3 worlds
        cond = v_q - v_e

        # Gradients of V(Q) - V(E) w.r.t. wt[0..3], wf[0..3]
        gt = [
            0.0,
            (p_q[0] + p_q[1]) - (p_e[0] + p_e[1]),
            (p_q[0] + p_q[2]) - (p_e[0] + p_e[2]),
        ]
        gf = [
            0.0,
            p_q[2] - (p_e[2] + p_e[3]),
            p_q[1] - (p_e[1] + p_e[3]),
        ]
        return SimpleNamespace(
            conditional_values=torch.tensor([cond], dtype=torch.float64),
            grad_true=[torch.tensor(gt, dtype=torch.float64)],
            grad_false=[torch.tensor(gf, dtype=torch.float64)],
        )


@pytest.mark.parametrize(("semiring", "beta"), [("log_prob", 1.0), ("smooth_max", 3.5)])
def test_semiring_circuit_layer_forwards_weights_and_passes_gradcheck(
    semiring: str, beta: float
) -> None:
    torch = pytest.importorskip("torch")
    stub = _ExactOrCircuitStub()
    layer = SemiringCircuitLayer(stub, semiring=semiring, beta=beta, query_index=0)

    wt = torch.tensor([0.0, math.log(0.6), math.log(0.3)], dtype=torch.float64, requires_grad=True)
    wf = torch.tensor([0.0, math.log(0.4), math.log(0.7)], dtype=torch.float64, requires_grad=True)

    y1 = layer(wt, wf)
    assert len(stub.calls) == 1
    assert stub.calls[0][2] == semiring
    assert stub.calls[0][4] is True

    wt2 = torch.tensor([0.0, math.log(0.2), math.log(0.8)], dtype=torch.float64, requires_grad=True)
    wf2 = torch.tensor([0.0, math.log(0.8), math.log(0.2)], dtype=torch.float64, requires_grad=True)
    y2 = layer(wt2, wf2)
    assert not torch.isclose(y1, y2)

    assert torch.autograd.gradcheck(layer, (wt, wf), eps=1e-6, atol=1e-5, rtol=1e-4)
