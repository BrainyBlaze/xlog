# `pyxlog-cpu`

Pure-CPU Python bindings (PyO3) for the `xlog-cpu` execution engine, with **zero CUDA** and **zero Arrow** dependencies.

`pyxlog-cpu` is an explicit opt-in CPU package separate from the GPU-native `pyxlog` package. It exposes:

- `CpuProgram.compile(source)` — compile `.xlog` programs once (stratified Datalog, 3-valued Well-Founded Semantics, single-agent founded FAEEL `know`/`possible`, integrity constraints, queries).
- `CpuConfig(...)` — fail-closed resource quotas (`max_iterations`, `max_tuples_per_relation`, `max_total_tuples`, `max_memory_bytes`, `max_eval_ms`, `enforce_constraints`).
- `CpuSession(program, config=None)` — transactional execution session with `evaluate()`, incremental DRed/WFS `apply_delta()` and `apply_delta_with_changes()`, copy-on-write `fork_cow()`, `relation()`, `possible_relation()`, `edb_relation()`, `truth_value()`, `undefined_tuples()`, `query_results()`, `constraint_violations()`, `constraint_witnesses()`, and on-demand `explain()` returning a structured `WhyProvenanceDag`.
- Read-only symbol lookup on read/query/delete paths (`lookup_symbol`, `intern_symbol`, `resolve_symbol`) so read queries never grow the global symbol table.

## Identifying a build

After `import pyxlog_cpu`, inspect `pyxlog_cpu.__git_sha__` for the commit and
`pyxlog_cpu.__features__` for the sorted Cargo features. A modified checkout
adds `-dirty` to the commit. When building an archive without Git metadata,
set `XLOG_GIT_SHA` to the full commit ID or the package will report `None`
for it. The CPU extension always reports `pyxlog_cpu.__cuda_arch__` as `None`.

## Building locally

Build a wheel with Maturin:

```bash
maturin build --release -m crates/pyxlog-cpu/Cargo.toml
```

Or build the extension shared library directly with Cargo:

```bash
cargo build --release -p pyxlog-cpu --features extension-module
```
