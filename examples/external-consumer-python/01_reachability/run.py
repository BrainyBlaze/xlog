#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import pyxlog
import torch


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for external consumer examples")

    source = Path(__file__).with_name("program.xlog").read_text(encoding="utf-8")
    program = pyxlog.LogicProgram.compile(source, device=0, memory_mb=512)
    session = program.session()
    session.reset_host_transfer_stats()

    edge_src = torch.tensor([1, 2, 3, 10], device="cuda", dtype=torch.int32)
    edge_dst = torch.tensor([2, 3, 4, 11], device="cuda", dtype=torch.int32)
    session.put_relation("edge", [edge_src, edge_dst])

    result = session.evaluate(memory_mb=512)
    (query,) = result.queries
    left, right = (torch.from_dlpack(column) for column in query.tensors)
    if not (left.is_cuda and right.is_cuda):
        raise AssertionError("Expected both query columns on CUDA")

    expected = [[1, 2], [1, 3], [1, 4], [2, 3], [2, 4], [3, 4], [10, 11]]
    pairs = sorted(torch.stack([left, right], dim=1).cpu().tolist())
    if pairs != expected or query.num_rows != len(expected):
        raise AssertionError({"rows": query.num_rows, "pairs": pairs})

    summary = {
        "example": "01_reachability",
        "status": "PASS",
        "cuda_tensor_checks": {
            "left_column_cuda": left.is_cuda,
            "right_column_cuda": right.is_cuda,
        },
        "host_transfer_diagnostics": session.host_transfer_stats(),
        "graph_diagnostics": session.cuda_graph_stats(),
        "memory_stats": session.memory_stats(),
        "reachability_rows": query.num_rows,
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
