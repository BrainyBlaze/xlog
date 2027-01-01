"""Differentiable Soft-ILP ensemble forward, reverse-mode VJP, and Adam fitting wrappers."""
from __future__ import annotations

from pyxlog import _native


def evaluate_soft_ensemble_and_grads(
    relations,
    queries,
    rules,
    rule_logits,
    *,
    semantics: str = "noisy_or",
    beta: float = 10.0,
    l1_penalty: float = 0.0,
    return_dlpack_grads: bool = False,
    device: int = 0,
) -> dict:
    """Evaluate a soft 2-body rule ensemble and compute exact reverse-mode gradients.

    Accepts either CUDA DLPack tensors or host sequences for ``relations``
    (``[(name, arg0, arg1, prob), ...]`` or ``[(name, [(arg0, arg1, prob), ...]), ...]``),
    ``queries`` (``(arg0, arg1, label)`` or ``[(arg0, arg1, label), ...]``), and
    ``rule_logits``. ``rules`` accepts ``(topology, left_relation, right_relation)``
    tuples or candidate dicts returned by ``induce_soft_native`` / ``induce_exact_native``.
    """
    return _native.evaluate_soft_ensemble_and_grads(
        relations,
        queries,
        rules,
        rule_logits,
        semantics=semantics,
        beta=beta,
        l1_penalty=l1_penalty,
        return_dlpack_grads=return_dlpack_grads,
        device=device,
    )


def evaluate_soft_ensemble_vjp(
    relations,
    query_pairs,
    rules,
    rule_logits,
    upstream_grad_pred,
    *,
    semantics: str = "noisy_or",
    beta: float = 10.0,
    l1_penalty: float = 0.0,
    return_dlpack_grads: bool = False,
    return_dlpack_outputs: bool = False,
    backend: str = "auto",
    device: int = 0,
) -> dict:
    """Propagate arbitrary upstream cotangents ``dL/dpred[q]`` back into rule logits and fact probs.

    Parameters
    ----------
    rules
        Sequence of 3-tuples ``(topology, left_relation, right_relation)`` for
        ``"chain" | "star" | "fanout" | "fanin"``, 2-tuples ``("diag_proj", left_relation)``,
        or rule dicts (``right_relation`` optional for ``"diag_proj"``).
    return_dlpack_outputs
        When ``True``, returns stream-ordered CUDA DLPack views (``__dlpack__(stream=...)``)
        for all output tensors; when all tensor inputs are CUDA DLPack objects, the call runs
        with zero D2H and zero host synchronization before return, retaining imported foreign
        DLPack inputs and async metadata uploads until all returned device outputs are released.
        Incompatible with ``backend="cpu"``.
    backend
        ``"auto"`` (default: executes on GPU if any input is a DLPack object or
        ``return_dlpack_outputs=True``, otherwise CPU), ``"gpu"``, or ``"cpu"``.
        The GPU path strictly requires ``uint64`` entity IDs and ``float64`` probabilities,
        logits, and cotangents (failing closed on other CUDA dtypes without silent D2H).
        Pass ``backend="cpu"`` to download and widen ``int64/int32/uint32`` IDs or ``float32``
        floats on the host.
    """
    return _native.evaluate_soft_ensemble_vjp(
        relations,
        query_pairs,
        rules,
        rule_logits,
        upstream_grad_pred,
        semantics=semantics,
        beta=beta,
        l1_penalty=l1_penalty,
        return_dlpack_grads=return_dlpack_grads,
        return_dlpack_outputs=return_dlpack_outputs,
        backend=backend,
        device=device,
    )


def fit_soft_rule_ensemble(
    relations,
    queries,
    rules,
    *,
    initial_logits=None,
    semantics: str = "noisy_or",
    beta: float = 10.0,
    learning_rate: float = 0.05,
    steps: int = 100,
    l1_penalty: float = 0.0,
    return_dlpack_outputs: bool = False,
    backend: str = "auto",
    device: int = 0,
) -> dict:
    """Fit soft rule logits with Adam over smoothed BCE + L1 regularization.

    Parameters
    ----------
    rules
        Sequence of 3-tuples ``(topology, left_relation, right_relation)`` for
        ``"chain" | "star" | "fanout" | "fanin"``, 2-tuples ``("diag_proj", left_relation)``,
        or rule dicts (``right_relation`` optional for ``"diag_proj"``).
    return_dlpack_outputs
        When ``True``, returns stream-ordered CUDA DLPack views (``__dlpack__(stream=...)``)
        for ``initial_loss``, ``final_loss``, ``rule_logits``, and ``rule_weights``; when all
        tensor inputs are CUDA DLPack objects, the call runs with zero D2H and zero host
        synchronization before return, retaining imported foreign DLPack inputs and async
        metadata uploads until all returned device outputs are released. Incompatible with
        ``backend="cpu"``.
    backend
        ``"auto"`` (default: executes on GPU if any input is a DLPack object or
        ``return_dlpack_outputs=True``, otherwise CPU), ``"gpu"``, or ``"cpu"``.
        The GPU path strictly requires ``uint64`` entity IDs and ``float64`` probabilities,
        labels, and logits (failing closed on other CUDA dtypes without silent D2H).
        Pass ``backend="cpu"`` to download and widen ``int64/int32/uint32`` IDs or ``float32``
        floats on the host.
    """
    return _native.fit_soft_rule_ensemble(
        relations,
        queries,
        rules,
        initial_logits=initial_logits,
        semantics=semantics,
        beta=beta,
        learning_rate=learning_rate,
        steps=steps,
        l1_penalty=l1_penalty,
        return_dlpack_outputs=return_dlpack_outputs,
        backend=backend,
        device=device,
    )


__all__ = [
    "evaluate_soft_ensemble_and_grads",
    "evaluate_soft_ensemble_vjp",
    "fit_soft_rule_ensemble",
]
