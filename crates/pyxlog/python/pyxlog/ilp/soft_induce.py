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
    """Propagate arbitrary upstream cotangents ``dL/dpred[q]`` back into rule logits and fact probs."""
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
    """Fit soft rule logits with Adam over smoothed BCE + L1 regularization."""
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
