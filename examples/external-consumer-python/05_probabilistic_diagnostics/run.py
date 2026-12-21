#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path

import pyxlog
import torch


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for external consumer examples")

    source = Path(__file__).with_name("program.xlog").read_text(encoding="utf-8")
    exact_program = pyxlog.Program.compile(
        source, device=0, memory_mb=512, prob_engine="exact_ddnnf"
    )
    exact_program.reset_host_transfer_stats()
    exact_result = exact_program.evaluate(memory_mb=512)
    exact_tensor = torch.from_dlpack(exact_result.prob)

    mc_program = pyxlog.Program.compile(source, device=0, memory_mb=512, prob_engine="mc")
    mc_program.reset_host_transfer_stats()
    mc_result = mc_program.evaluate(
        samples=128,
        seed=7,
        confidence=0.9,
        sampling_method="rejection",
        memory_mb=512,
    )
    mc_tensor = torch.from_dlpack(mc_result.prob)
    if not (exact_tensor.is_cuda and mc_tensor.is_cuda):
        raise AssertionError("Expected both probability tensors on CUDA")

    # Both queries describe the same event, rain or sprinkler.
    expected = 1.0 - (1.0 - 0.6) * (1.0 - 0.2)
    exact = exact_tensor.cpu().tolist()
    sampled = mc_tensor.cpu().tolist()
    for result in (exact_result, mc_result):
        if sorted(result.atoms) != ["alert()", "wet_grass()"]:
            raise AssertionError(result.atoms)
    if exact_result.approx or len(exact) != 2 or not all(
        math.isclose(value, expected, abs_tol=1e-8) for value in exact
    ):
        raise AssertionError(exact)
    if (
        not mc_result.approx
        or mc_result.mc_engine != "gpu-resident"
        or mc_result.samples != 128
        or mc_result.seed != 7
        or len(sampled) != 2
        or sampled[0] != sampled[1]
        or not 0.0 < sampled[0] < 1.0
    ):
        raise AssertionError((mc_result.mc_engine, mc_result.samples, mc_result.seed, sampled))

    summary = {
        "example": "05_probabilistic_diagnostics",
        "status": "PASS",
        "probabilistic_modes": {
            "exact_atoms": exact_result.atoms,
            "exact_probabilities": exact,
            "mc_atoms": mc_result.atoms,
            "mc_probabilities": sampled,
            "mc_engine": mc_result.mc_engine,
            "mc_approx": mc_result.approx,
            "mc_samples": mc_result.samples,
            "mc_seed": mc_result.seed,
        },
        "host_transfer_diagnostics": {
            "exact": exact_program.host_transfer_stats(),
            "mc": mc_program.host_transfer_stats(),
        },
        "graph_diagnostics": {
            "exact": exact_program.cuda_graph_stats(),
            "mc": mc_program.cuda_graph_stats(),
        },
        "memory_stats": {
            "exact": exact_program.memory_stats(),
            "mc": mc_program.memory_stats(),
        },
        "cuda_tensor_checks": {
            "exact_probability_tensor_cuda": exact_tensor.is_cuda,
            "mc_probability_tensor_cuda": mc_tensor.is_cuda,
        },
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
