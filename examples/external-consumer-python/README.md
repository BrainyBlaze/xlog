# External Consumer Example Suite

These examples exercise the public Python APIs for graph queries, relation updates,
neural training and rule induction. Each directory contains a small `.xlog` program and a
self-checking `run.py` that emits one JSON result.

From the repository root, run the full suite on an authorized CUDA execution host:

```bash
python scripts/validate_external_consumer_examples.py --python /usr/local/bin/python \
  --output /tmp/xlog-external-consumer-summary.json
```

Each example must report `status="PASS"`. The validator combines those reports in
the selected JSON file. The examples require CUDA and an installed `pyxlog` wheel
with packaged kernels in the selected interpreter. For a source build, use
`scripts/install_pyxlog_for_python.py --python /usr/local/bin/python` on an
authorized CUDA build host.

| Example | Purpose | Surfaces |
|---|---|---|
| `01_reachability` | Verify all reachable pairs in a directed graph | `LogicProgram`, `session.evaluate()`, CUDA query columns via DLPack, memory and transfer counters |
| `02_relation_deltas` | Relation maintenance analog | `put_relation`, `insert_relation`, `delete_relation`, `apply_relation_delta`, `delta_stats`, full-replacement equivalence |
| `03_neural_bridge_topk_belnap` | Neural bridge fixture | `.xlog` neural predicate, `register_network(k=..., det=True)`, `forward_backward_tensor`, deterministic top-k, cache stats, Belnap helper |
| `04_native_exact_induction` | external consumer-shaped exact ILP topology selection | learnable `.xlog`, `IlpProgramFactory`, `induce_exact(..., backend="native")`, Python/native parity |
| `05_probabilistic_diagnostics` | Check two equivalent queries using exact and Monte Carlo inference | `Program.compile()`, `evaluate()`, CUDA probability tensors, sampling and runtime diagnostics |

The summary reports the observed reachability row count and the probabilities
from both engines. CUDA tensor checks establish output location. They do not
measure allocation sharing. Review the separate transfer counters for the
operations XLOG measures. The examples also copy small results to the host
to check the answers.
