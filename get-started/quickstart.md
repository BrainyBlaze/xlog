# Quickstart

Write, run, and inspect your first XLOG program from the CLI or Python, then explore probabilistic inference, GPU MaxSAT solving, and profiling.

XLOG lets you write logic rules — like "if there is an edge from `X` to `Y`, then `Y` is reachable from `X`" — and execute them on an NVIDIA GPU. This page takes you from an empty file to a verified query result in a couple of minutes.

## Your first program (CLI)

<Steps>
<Step title="Write the program">

Create a file named `reachability.xlog`. It declares two typed relations, asserts three edges, defines transitive reachability recursively, and asks which nodes `1` can reach:

```xlog
pred edge(u32, u32).
pred reach(u32, u32).

edge(1, 2).
edge(2, 3).
edge(3, 4).

reach(X, Y) :- edge(X, Y).
reach(X, Z) :- reach(X, Y), edge(Y, Z).

?- reach(1, N).
```

</Step>
<Step title="Run it">

```bash
xlog run reachability.xlog
```

(If you built from source without installing onto `PATH`, run `./target/release/xlog` instead of `xlog`.)

</Step>
<Step title="Confirm it worked">

XLOG prints the query answer as a table. Starting from node `1` you can reach `2`, `3`, and `4`:

```text
__xlog_query_0
+-------+
| col_0 |
+-------+
| 2     |
| 3     |
| 4     |
+-------+
```

Seeing these three rows confirms your CUDA runtime and compiler path are working.

</Step>
</Steps>

## Your first program (Python + PyTorch)

Install `pyxlog` (`pip install pyxlog`) and hand CUDA query results straight to PyTorch over zero-copy DLPack:

```python
import pyxlog
import torch

program = pyxlog.LogicProgram.compile("""
    pred edge(u32, u32).
    pred reach(u32, u32).

    edge(1, 2). edge(2, 3). edge(3, 4).

    reach(X, Y) :- edge(X, Y).
    reach(X, Z) :- reach(X, Y), edge(Y, Z).

    ?- reach(1, N).
""")

result = program.evaluate()
nodes = torch.from_dlpack(result.queries[0].tensors[0])
print(nodes.device, nodes.tolist())
# cuda:0 [2, 3, 4]
```

To supply dynamic input relations from PyTorch tensors or apply incremental updates (including GPU-native Delete-and-Rederive deletions), see [Python API (pyxlog)](/reference/python#logicprogram-deterministic).

<Note>
The repository's `examples/` directory contains annotated programs for basics, lists and meta-predicates, magic sets, probabilistic inference, epistemic reasoning (`examples/epistemic/`), and Python neural-symbolic training (`examples/python/`).
</Note>

## CLI at a glance

The `xlog` binary covers deterministic Datalog, probabilistic inference, standalone GPU SAT/MaxSAT solving, and static plan inspection:

```bash
# Deterministic execution, structured output, and fail-closed execution quotas
xlog run program.xlog
xlog run program.xlog --output csv
xlog run program.xlog --output json --materialize-relation reach
xlog run program.xlog --output arrow --output-dir ./results
xlog run program.xlog --max-iterations 100 --max-total-tuples 500000 --max-eval-ms 5000

# External data via Arrow IPC
xlog run program.xlog --input edge=graph.arrow

# Worst-case-optimal join (WCOJ) and profiling statistics
xlog run triangles.xlog --wcoj --stats
xlog run program.xlog --stats --stats-format json

# Probabilistic inference (exact Decision-DNNF or GPU-resident Monte Carlo)
xlog prob program.xlog --prob-engine exact_ddnnf
xlog prob program.xlog --prob-engine mc --samples 10000 --seed 42

# Standalone GPU SAT / weighted partial MaxSAT (DIMACS .cnf / .wcnf)
xlog solve instance.wcnf --output json

# Static plan, provenance, and proof-trace diagnostics (no GPU required)
xlog explain program.xlog
xlog explain --format json program.xlog
```

Run `xlog <subcommand> --help` or see the [CLI reference](/reference/cli) for all eight subcommands and flags.

## Next steps

<CardGroup cols={2}>
  <Card title="Installation" icon="download" href="/get-started/installation">
    Supported platforms, source builds, PyPI wheels, crates.io, and CUDA kernel artifacts.
  </Card>
  <Card title="How XLOG works" icon="diagram-project" href="/core-concepts/how-xlog-works">
    Mental model of the shared frontend, IR routes, and GPU residency contract.
  </Card>
</CardGroup>
