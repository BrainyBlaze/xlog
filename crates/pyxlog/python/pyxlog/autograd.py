"""PyTorch autograd and temperature-annealing helpers for differentiable XLOG semirings.

Provides:
- ``parse_semiring_spec``: strict semiring name and inverse-temperature validation.
- ``SemiringAnnealingSchedule``: smooth inverse-temperature ``beta`` annealing from
  exact probabilistic WMC (``beta = 1.0``) toward hard tropical MPE decoding.
- ``SemiringCircuitLayer``: zero-copy DLPack ``torch.nn.Module`` wrapper integrating
  ``CompiledProgram.evaluate_semiring`` with PyTorch autograd (lazy-imports ``torch``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

_CANONICAL_SEMIRINGS = {
    "log_prob": "log_prob",
    "logprob": "log_prob",
    "wmc": "log_prob",
    "max_plus": "tropical_max_plus",
    "tropical_max_plus": "tropical_max_plus",
    "mpe": "tropical_max_plus",
    "viterbi": "tropical_max_plus",
    "min_plus": "tropical_min_plus",
    "tropical_min_plus": "tropical_min_plus",
    "smooth_max": "smooth_max",
    "smoothmax": "smooth_max",
    "smooth_min": "smooth_min",
    "smoothmin": "smooth_min",
}


def parse_semiring_spec(semiring: str, beta: float = 1.0) -> tuple[str, float]:
    """Validate and canonicalize a semiring name and inverse temperature ``beta``."""
    if not isinstance(semiring, str):
        raise ValueError(f"semiring must be a str, got {type(semiring).__name__}")
    key = semiring.strip().lower()
    if key not in _CANONICAL_SEMIRINGS:
        raise ValueError(
            f"Unknown semiring {semiring!r}. Expected one of: 'log_prob', "
            "'max_plus' ('mpe'/'viterbi'), 'min_plus', 'smooth_max', 'smooth_min'."
        )
    canonical = _CANONICAL_SEMIRINGS[key]
    beta_f = float(beta)
    if canonical in ("smooth_max", "smooth_min"):
        if not math.isfinite(beta_f) or beta_f <= 0.0:
            raise ValueError(
                f"semiring inverse temperature beta must be finite and > 0, got {beta!r}"
            )
        return canonical, beta_f
    return canonical, 1.0


@dataclass(frozen=True)
class SemiringAnnealingSchedule:
    """Inverse-temperature schedule for smooth-tropical neurosymbolic training.

    Interpolates ``beta`` from ``beta_start`` (e.g. ``1.0`` = exact ``LogProb``) to
    ``beta_end`` (e.g. ``32.0`` ≈ hard MPE/Viterbi) across ``total_steps`` steps.
    """

    beta_start: float = 1.0
    beta_end: float = 16.0
    total_steps: int = 1000
    mode: str = "exponential"

    def __post_init__(self) -> None:
        if not math.isfinite(self.beta_start) or self.beta_start <= 0.0:
            raise ValueError(f"beta_start must be finite and > 0, got {self.beta_start!r}")
        if not math.isfinite(self.beta_end) or self.beta_end <= 0.0:
            raise ValueError(f"beta_end must be finite and > 0, got {self.beta_end!r}")
        if self.total_steps < 0:
            raise ValueError(f"total_steps must be >= 0, got {self.total_steps!r}")
        if self.mode not in ("exponential", "linear"):
            raise ValueError(f"mode must be 'exponential' or 'linear', got {self.mode!r}")

    def beta_at(self, step: int) -> float:
        """Return the scheduled inverse temperature at optimization ``step``."""
        if step <= 0 or self.total_steps == 0:
            return self.beta_start if step <= 0 else self.beta_end
        progress = min(1.0, float(step) / float(self.total_steps))
        if self.mode == "linear":
            return self.beta_start + progress * (self.beta_end - self.beta_start)
        ratio = self.beta_end / self.beta_start
        return self.beta_start * (ratio ** progress)


def make_semiring_autograd_function() -> Any:
    """Construct the zero-copy DLPack ``torch.autograd.Function`` for semiring queries."""
    import torch

    class _SemiringProgramFunction(torch.autograd.Function):
        @staticmethod
        def forward(  # type: ignore[override]
            ctx: Any,
            log_weights_true: Any,
            log_weights_false: Any,
            program: Any,
            semiring: str,
            beta: float,
            query_index: int,
        ) -> Any:
            canonical, beta_f = parse_semiring_spec(semiring, beta)
            if log_weights_true.ndim != 1 or log_weights_false.ndim != 1:
                raise ValueError(
                    "SemiringCircuitLayer expects 1D log_weights_true and log_weights_false tensors"
                )
            wt_detached = log_weights_true.detach()
            wf_detached = log_weights_false.detach()
            wt_arg = (
                wt_detached.to(dtype=torch.float64).contiguous()
                if wt_detached.is_cuda
                else wt_detached.to(dtype=torch.float64).tolist()
            )
            wf_arg = (
                wf_detached.to(dtype=torch.float64).contiguous()
                if wf_detached.is_cuda
                else wf_detached.to(dtype=torch.float64).tolist()
            )
            result = program.evaluate_semiring_with_weights(
                wt_arg,
                wf_arg,
                semiring=canonical,
                beta=beta_f,
                return_grads=True,
            )
            cond = torch.from_dlpack(result.conditional_values)
            if query_index < 0 or query_index >= cond.shape[0]:
                raise IndexError(
                    f"query_index {query_index} out of bounds for {cond.shape[0]} compiled queries"
                )
            grad_t = torch.from_dlpack(result.grad_true[query_index])
            grad_f = torch.from_dlpack(result.grad_false[query_index])
            ctx.save_for_backward(grad_t, grad_f)
            ctx.in_true_shape = tuple(log_weights_true.shape)
            ctx.in_false_shape = tuple(log_weights_false.shape)
            ctx.in_true_dtype = log_weights_true.dtype
            ctx.in_false_dtype = log_weights_false.dtype
            ctx.in_true_device = log_weights_true.device
            ctx.in_false_device = log_weights_false.device
            return cond[query_index].to(
                device=log_weights_true.device, dtype=log_weights_true.dtype
            )

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> tuple[Any, ...]:  # type: ignore[override]
            grad_t, grad_f = ctx.saved_tensors
            g_out_t = grad_output.to(device=ctx.in_true_device, dtype=ctx.in_true_dtype)
            g_out_f = grad_output.to(device=ctx.in_false_device, dtype=ctx.in_false_dtype)
            gt = (
                g_out_t
                * grad_t[: ctx.in_true_shape[-1]].to(
                    device=ctx.in_true_device, dtype=ctx.in_true_dtype
                )
            ).reshape(ctx.in_true_shape)
            gf = (
                g_out_f
                * grad_f[: ctx.in_false_shape[-1]].to(
                    device=ctx.in_false_device, dtype=ctx.in_false_dtype
                )
            ).reshape(ctx.in_false_shape)
            return gt, gf, None, None, None, None

    return _SemiringProgramFunction


class SemiringCircuitLayer:
    """Differentiable neurosymbolic layer over a compiled XLOG exact program.

    Wraps ``CompiledProgram.evaluate_semiring`` in a zero-copy DLPack PyTorch
    ``autograd.Function`` with optional smooth-tropical inverse-temperature annealing.
    """

    def __init__(
        self,
        program: Any,
        *,
        semiring: str = "log_prob",
        beta: float = 1.0,
        query_index: int = 0,
        schedule: SemiringAnnealingSchedule | None = None,
    ) -> None:
        self.program = program
        self.semiring, self.beta = parse_semiring_spec(semiring, beta)
        self.query_index = int(query_index)
        self.schedule = schedule
        self._fn: Any = None

    def set_semiring(self, semiring: str, beta: float = 1.0) -> None:
        """Update the active semiring and inverse temperature."""
        self.semiring, self.beta = parse_semiring_spec(semiring, beta)

    def step_annealing(self, step: int) -> float:
        """Advance smooth-tropical inverse temperature according to ``self.schedule``."""
        if self.schedule is None:
            return self.beta
        self.beta = self.schedule.beta_at(step)
        return self.beta

    def __call__(self, log_weights_true: Any, log_weights_false: Any) -> Any:
        if self._fn is None:
            self._fn = make_semiring_autograd_function()
        return self._fn.apply(
            log_weights_true,
            log_weights_false,
            self.program,
            self.semiring,
            self.beta,
            self.query_index,
        )


__all__ = [
    "SemiringAnnealingSchedule",
    "SemiringCircuitLayer",
    "make_semiring_autograd_function",
    "parse_semiring_spec",
]
