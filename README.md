# XLOG

**A GPU-native logic programming language for unified symbolic reasoning.**

[![CI](https://github.com/BrainyBlaze/xlog/actions/workflows/ci.yml/badge.svg)](https://github.com/BrainyBlaze/xlog/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](#license)
[![crates.io](https://img.shields.io/crates/v/xlog-cli.svg?label=xlog-cli&color=blue)](https://crates.io/crates/xlog-cli)
[![PyPI](https://img.shields.io/pypi/v/pyxlog.svg?label=pyxlog&color=blue)](https://pypi.org/project/pyxlog/)
[![Docs](https://img.shields.io/badge/docs-xlog.md-8A2BE2.svg)](https://xlog.md)

**Documentation: [xlog.md](https://xlog.md)** · [Whitepaper (PDF)](paper/main.pdf) · [Language reference](https://xlog.md/reference/language) · [Examples](examples/)

When symbolic reasoning runs on the CPU and neural computation runs on the GPU,
training can pay for host–device transfers between the two. XLOG addresses that
boundary with a shared compiler and provider-owned CUDA runtime
services supporting four reasoning paradigms — deterministic Datalog, exact and approximate
probabilistic inference, epistemic reasoning, and differentiable neural-symbolic training —
with SAT/MaxSAT verification available as a shared solver service. Transfer-free claims are
route-specific: the certified resident recursive core and resident Monte Carlo sampled core
record zero tracked host–device transfers within their measured regions. The recursive
graph then reads one pinned terminal receipt; Monte Carlo reads a three-word postflight
record, with query results read separately when requested.

Implemented in Rust with custom CUDA kernels, XLOG caches compiled circuits across training
iterations and exposes GPU-resident results as zero-copy DLPack and Arrow C Device
views to PyTorch, JAX, and cuDF; persistent Python relation replacements instead take owned
device-to-device snapshots (Arrow IPC covers host-side interchange). On the MNIST-addition
neural-symbolic benchmark, circuit caching
yields a measured **2.74× end-to-end training speedup** (95% CI `[2.29, 3.18]`) in a
cached-vs-uncached ablation of XLOG's own pipeline. A separate MNIST-addition comparison
with Scallop supports accuracy parity, not an epoch-time speedup: host and CPU-quota
confounding prevented a controlled timing claim.

---

## Why XLOG

XLOG is not a DSL bolted onto a tensor framework. It is a full typed logic programming language:

- **Typed predicates** over a closed scalar set (`u32`, `u64`, `i32`, `i64`, `f32`, `f64`, `bool`, `symbol`) with single-pass type inference that rejects ill-typed programs before any GPU kernel runs.
- **User-defined functions, modules and imports, stratified aggregation, and integrity constraints**, so programs decompose cleanly instead of collapsing into flat rule lists.
- **One syntax for four paradigms:** deterministic rules, probabilistic facts and annotated disjunctions, epistemic operators, and neural predicate declarations (`nn/k`) share the same typed language.
- **Shared solver services:** SAT/MaxSAT features and verification use the GPU-resident `GpuCnf` representation and CDCL service rather than defining another reasoning paradigm.
- **CUDA-backed semantics:** relational operators, circuit evaluation, and verification paths use device-resident data planes, with host orchestration and bounded control reads documented per route.
- **A runtime inside your training loop, not a service:** CUDA-backed DLPack producers provide
  zero-copy transient inputs, while DLPack capsules and the Arrow C Device interface expose
  zero-copy device views of query results and gradients; Arrow IPC handles host-side interchange.

## When to use XLOG

- **Neural-symbolic training** where the logic structure depends on the program, not on network weights: compiled circuits are cached across iterations, so only weights change, never the DAG.
- **Probabilistic reasoning** where exact inference benefits from a compile-once, evaluate-many discipline across repeated queries or training loops.
- **Graph analytics, program analysis, and recursive queries** over device-resident data, with semi-naive fixpoint evaluation and minimal host round-trips.
- **Learned-rule induction (differentiable ILP)** with GPU-resident credit assignment, sparse candidate masks, and transactional promotion gates.

---

## Quick start

Create `reachability.xlog`:

```prolog
pred edge(u32, u32).
pred reach(u32, u32).

edge(1, 2).
edge(2, 3).
edge(3, 4).

reach(X, Y) :- edge(X, Y).
reach(X, Z) :- reach(X, Y), edge(Y, Z).

?- reach(1, N).
```

Run it:

```bash
./target/release/xlog run reachability.xlog
```

Expected output:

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

The [language reference](https://xlog.md/reference/language) covers the full surface, and the
[examples](examples/) directory contains annotated programs for lists and meta-predicates,
magic sets, probabilistic aggregates, approximate inference, epistemic reasoning
([`examples/epistemic/`](examples/epistemic/)), and Python neural-symbolic training
([`examples/python/`](examples/python/)).

---

## Features

| Category | Capabilities |
|---|---|
| **Datalog core** | Rules, facts, recursion (semi-naive fixpoint), stratified negation, aggregation, magic sets, incremental parsing, fail-closed multi-tenant execution quotas (`max_iterations`, `max_tuples_per_relation`, `max_total_tuples`, `max_eval_ms`) |
| **Type system & modules** | Typed predicates, user-defined functions, modules with `use` imports, `private` visibility, reversible symbols |
| **Arithmetic** | `is` expressions, `+ - * / %`, builtins (`abs`, `min`, `max`, `pow`, `cast`), `if/then/else` |
| **Lists & meta-predicates** | Finite `list<T>` and `term` values, safe `findall` / `maplist` / term-inspection predicates, deterministic negation-as-failure |
| **Aggregation** | Head-positional `count`, `sum`, `min`, `max`, `logsumexp`, aggregate lifting |
| **Probabilistic inference** | Exact inference via knowledge compilation (compiling the program to decision-DNNF — a circuit form that turns exact probability into one arithmetic pass — then evaluating it as a GPU arithmetic circuit), differentiable semirings (`log_prob`, `max_plus`, `min_plus`, `smooth_max`, `smooth_min`) with dynamic runtime weights (`evaluate_semiring_with_weights`), batched multi-world circuits, and PyTorch DLPack autograd (`SemiringCircuitLayer`, `SemiringAnnealingSchedule`), Monte Carlo sampling, well-founded-semantics negation, approximate-inference pragmas |
| **Epistemic reasoning** | Epistemic operators with finite nested modal chains; two selectable semantics — `faeel` (the default: a fact counts only if the program derives it) and `g91` (the classical 1991 reading, which also accepts a self-supporting cycle); Generate-Propagate-Test for acyclic programs; a GPU-backed descending tuple-compatibility fixpoint for supported `g91` `possible` cycles; GPU-backed well-founded evaluation for supported cycles through negation; epistemic splitting; probabilistic epistemic evidence and prepared conditioned evaluation with dynamic `dlpack_inputs` and reverse-mode `return_grads` |
| **SAT / MaxSAT** | GPU CDCL verifier with on-device model, assumption-solving UNSAT cores (`sat_cdcl_solve_assumptions`), and proof validation; standalone GPU weighted partial MaxSAT solver (`xlog solve`, `pyxlog.solve_wcnf`, `pyxlog.solve_maxsat`) with stratified core-guided OLL/RC2 and Wallace binary-adder PB-to-CNF encoding; joint constraint carrier |
| **Neural-symbolic training** | Neural predicates (`nn/k`), PyTorch autograd integration, circuit caching across iterations, term embeddings, joint neural + symbolic rule-weight training |
| **Rule induction** | Differentiable ILP with sparse GPU masks, deterministic mode, promotion pipeline, holdout validation, bounded exact binary (`induce_exact`) and n-ary (`induce_exact_nary`, head arity `1..=8`) induction (`xlog-induce`) with Bloom-filter + 4-tier shared hash join `CHAIN` scoring and top-K CUDA selection, and differentiable soft-ILP (`induce_soft_native`, `evaluate_soft_ensemble_vjp`, `fit_soft_rule_ensemble`) over continuous probabilistic relations |
| **GPU execution** | Custom CUDA kernels for hash joins, host-sync-free radix sort, 4,096-row single-block shared-memory full-row sort, warp-cooperative relational operators, filter, dedup, union, difference, group-by; GPU-native Delete-and-Rederive (DRed) incremental view maintenance; worst-case-optimal joins; lazy CUDA module loading; stream-ordered `CUmemoryPool` with 64-bucket `BlockUseRegistry` and lazy stream frontiers; reusable 64 KiB + 2 MiB pinned host staging pools; LRU compile cache; delta coalescing; selective runtime CSE; adaptive re-optimization; persistent hash-index reuse |
| **World models & semantic sessions** | Modular `xlog-world-model` crate (`NativeCausalModel` backing dense Qwen3 and hybrid BF16 `Qwen4MoeEngine` text + 27-layer ViT multimodal vision + 3D M-RoPE + zero-router-drift top-block training + verified delta snapshots + zero-sync GPU-resident Sparse MoE decode; `NativeGridWorldModel` with universal sparse COO `relational_route`/`relational_value` prior + CSR attention bias VJP, GPU DRed relational definitions, 2D RoPE, calibrated `color_loss_scale`, and `gated_episode_memory`) behind the default `world-model` feature in `pyxlog`, plus `DirectSemanticSession` 2-slab GPU runtime with GPU-sealed dual retention anchor barriers (`semantic-policy`) |
| **Float semantics** | Deterministic IEEE 754 total ordering for `f32`/`f64`, including signed zeros and the sign and payload ordering of NaNs |
| **Diagnostics & provenance** | Rule and fact provenance, proof traces, planner telemetry, host-transfer audits, module-boundary diagnostics, `--stats` per-stratum timing and memory accounting |
| **Interop** | CUDA-backed DLPack producers and capsules, Arrow C Device interface (zero-copy transient/device views; owned device snapshots for persistent Python relations), Arrow IPC (host serialization), PyTorch, JAX, cuDF, Python bindings (`pyxlog`) |

---

## How it works

XLOG programs are **typed logic programs**. The shared frontend parses and
normalizes source into an AST, validates schemas and safety, and analyzes strongly
connected components (SCCs) in the dependency graph. Three purpose-built reasoning
IRs then fan out from the normalized AST; there is no universal AST-to-RIR lowering
step. The execution paths are:

- deterministic RIR evaluation via semi-naive fixpoints (`xlog-runtime` and
  `xlog-gpu`);
- probabilistic PIR inference via knowledge compilation to device-resident
  arithmetic circuits (`xlog-prob`);
- epistemic EIR dispatch — chosen from the program's dependency shape — to
  Generate-Propagate-Test, a founded least fixpoint (`faeel`), a descending
  tuple-compatibility fixpoint (`g91`), or GPU-backed well-founded evaluation
  (`xlog-logic` and `xlog-gpu`);
- differentiable training via PyTorch autograd integration (`xlog-neural` and
  `pyxlog`), composing neural predicates with the relevant reasoning IR.

SAT/MaxSAT features and circuit verification use the shared GPU-resident `GpuCnf`
and CDCL solver service in `xlog-solve`; the service is not another reasoning IR.

Language features worth naming:

- **Reversible symbols** provide bidirectional string↔ID mapping, so query output stays human-readable without giving up GPU-friendly dense integer identifiers.
- **Stratified aggregation** compiles to `GroupBy` RIR nodes executed as radix-sort-and-reduce kernels.
- **Integrity constraints** are headless rules desugared into auxiliary rules whose output must be empty at evaluation completion.
- **Pragma directives** influence compiler behavior from within a program.

For the design rationale, see the [technical whitepaper](paper/main.pdf).

---

## Supported platform

Public releases of XLOG are supported on Linux `x86_64` with an NVIDIA GPU and CUDA Toolkit 12.x or 13.x:

- Linux `x86_64`
- `nvidia-smi` sees the GPU
- `nvcc --version` works
- Rust `rustc` and `cargo` are available
- Python 3.8 or newer
- `xlog prob` host-readable output requires `xlog-cli` built with `host-io`

Run the doctor first after cloning:

```bash
python scripts/xlog_doctor.py
```

---

## Installation

### Source install

```bash
git clone https://github.com/BrainyBlaze/xlog.git
cd xlog
python scripts/xlog_doctor.py

# Recommended: build the CLI with host-readable output enabled.
# Without `host-io`, `xlog prob` cannot print results and fails with
# "Host output is disabled".
cargo build --release -p xlog-cli --features host-io

# Full workspace build (libraries and binaries; CLI without host-io):
cargo build --release
```

The release binary is `./target/release/xlog`.

Published artifacts correspond to tagged releases. Check the selected artifact's
release notes for its API surface; build from source for later source-tree APIs.

### GitHub release binary install

Download the Linux `x86_64` archive from the GitHub Releases page, unpack it, and run the bundled
`xlog` binary from the extracted directory. Public release archives are built with `host-io`, so
`xlog prob` has host-readable output without a rebuild.

### PyPI install

Install the latest published `pyxlog` wheel from PyPI:

```bash
pip install pyxlog
```

`pyxlog` auto-configures `XLOG_CUBIN_DIR` from its packaged `pyxlog/kernels/` directory when the
wheel includes staged CUDA artifacts. If you are running probe scripts, artifact replays, or
source-tree experiments outside that packaged layout, export `XLOG_CUBIN_DIR` yourself before
importing `pyxlog`:

```bash
export XLOG_CUBIN_DIR=/path/to/xlog/crates/pyxlog/python/pyxlog/kernels
```

For an API present in a source checkout but absent from the selected wheel, use
the local development install below.

### crates.io install

Install a published CLI crate from crates.io:

```bash
cargo install xlog-cli --features host-io
```

As with the GitHub and PyPI artifacts, published crate versions correspond to
tagged releases. Their release notes define the included API surface. The
Cargo-installed binary embeds portable PTX for all runtime kernels, so it can run
without a sidecar `kernels/` directory. If a staged `kernels/` directory or
`XLOG_CUBIN_DIR` is present, xlog still prefers those filesystem artifacts so
release archives and local builds can use architecture-specific cubins first.

### CUDA kernel artifact model

XLOG does not track generated `.ptx` or `.cubin` files in git. Kernel artifacts are produced from
`crates/xlog-cuda/kernels/*.cu` by the Rust build (defaulting to multi-architecture cubins for
`sm_80,sm_89,sm_90`, plus `sm_100,sm_120` on CUDA 12.8+, with `--frandom-seed` auto-gated on NVCC >= 13.0)
and are resolved at runtime in this order:

1. `XLOG_CUBIN_DIR`
2. a package- or binary-adjacent `kernels/` directory
3. Cargo build output for source-tree builds
4. embedded portable PTX compiled into the Cargo-installed binary

All 40 CUDA kernel modules (575 kernel entry points) lazy-load on first kernel lookup (or via `ensure_modules_loaded` before
CUDA graph capture); set `XLOG_EAGER_CUDA_MODULES=1` to preload all non-semantic modules at provider
startup. Consumers that do not need semantic-transition kernels can build with
`XLOG_SKIP_SEMANTIC_KERNELS=1` for faster source compilation.

This means `cargo install xlog-cli --features host-io` works without a sidecar `kernels/` directory,
while GitHub release archives and PyPI wheels still ship staged kernel artifacts for faster,
architecture-specific startup when available.

### Local Python development install

Install into the exact Python interpreter used by your downstream project. Do not rely on bare
`maturin develop` from the xlog checkout: if this repository has its own `.venv`, maturin can
install into that environment while your project imports a different Python.

```bash
python scripts/install_pyxlog_for_python.py --python /usr/local/bin/python --user
```

The helper stages CUDA kernels, builds a local wheel for the requested interpreter, installs that
wheel with the same interpreter's `pip`, and verifies that the installed `pyxlog` package contains
`pyxlog/kernels/`.

---

## CLI reference

```bash
# Deterministic execution (with optional multi-tenant execution quotas)
./target/release/xlog run program.xlog
./target/release/xlog run program.xlog --max-iterations 64 --max-tuples-per-relation 50000 --max-eval-ms 250
./target/release/xlog run program.xlog --output csv
./target/release/xlog run program.xlog --output arrow --output-dir ./results

# External data (Arrow IPC)
./target/release/xlog run program.xlog --input edge=graph.arrow

# Probabilistic execution
./target/release/xlog prob program.xlog --prob-engine exact_ddnnf
./target/release/xlog prob program.xlog --prob-engine mc --samples 10000 --seed 42

# Standalone GPU weighted partial MaxSAT (DIMACS WCNF / CNF)
./target/release/xlog solve instance.wcnf --timeout-ms 5000 --output json

# Profiling
./target/release/xlog run program.xlog --stats
./target/release/xlog run program.xlog --stats --stats-format json

# Explain diagnostics
./target/release/xlog explain program.xlog
./target/release/xlog explain --format json program.xlog

./target/release/xlog run --help
```

See the [CLI reference](https://xlog.md/reference/cli) for the complete flag reference.

---

## Documentation

The documentation website is **[xlog.md](https://xlog.md)**. Key references in this repository:

| Document | Scope |
|---|---|
| [Whitepaper (PDF)](paper/main.pdf) | Primary technical reference: language, architecture, probabilistic inference, epistemic reasoning, neural-symbolic bridge, evaluation, and related work |
| [Language reference](https://xlog.md/reference/language) | Full language surface: types, predicates, rules, modules, UDFs, aggregations, pragmas |
| [Architecture](https://xlog.md/architecture/overview) | System design, crate structure, IR layers, GPU execution model |
| [Benchmarks](https://xlog.md/guides/benchmarking) | Performance methodology and benchmark artifacts |
| [Probabilistic tier](https://xlog.md/probabilistic/engines) | Exact knowledge compilation and Monte Carlo inference |
| [Solver services](https://xlog.md/architecture/solver-services) | GPU CDCL verifier, SAT/MaxSAT services, workspace arena reuse |
| [Differentiable ILP training](https://xlog.md/neural/rule-learning) | Trainer architecture and the GPU hot-loop contract |
| [Exact induction](https://xlog.md/neural/exact-induction) | End-to-end rule-induction training results |
| [WCOJ architecture guide](https://xlog.md/architecture/wcoj) | Worst-case-optimal joins: RIR, promoter, dispatch, cost model, recursive integration |
| [WCOJ user guide](https://xlog.md/guides/wcoj-tuning) | Eligibility, fallback behavior, performance tuning, troubleshooting |
| [CLI reference](https://xlog.md/reference/cli) | Full flag and subcommand reference |
| [Arrow / DLPack interop](https://xlog.md/guides/interop) | Zero-copy transient and result handoff, owned persistent relation snapshots, and Arrow IPC interchange with cuDF, PyTorch, and JAX |
| [Python bindings](https://xlog.md/reference/python) | `pyxlog` API surface |
| [CUDA certification](https://xlog.md/architecture/certification) | Kernel certification suite coverage |
| [Roadmap](ROADMAP.md) | Feature status and planned work |
| [Examples](examples/) | Annotated programs: basics, arithmetic, graphs, aggregations, probabilistic, epistemic, and neural |

---

## Project structure

```text
xlog/
├── crates/
│   ├── xlog-core/             # Foundation types and traits
│   ├── xlog-ir/               # Intermediate representations (RIR, PIR, EIR, XGCF semirings)
│   ├── xlog-logic/            # Language frontend: parser, stratifier, lowerer, optimizer
│   ├── xlog-runtime/          # Deterministic query executor and GPU-native DRed IVM
│   ├── xlog-cuda/             # CUDA kernel sources (40 .cu modules in kernels/), device runtime, and memory management
│   ├── xlog-stats/            # Runtime statistics and optimizer feedback
│   ├── xlog-prob/             # Probabilistic inference (exact d-DNNF, semirings, MC)
│   ├── xlog-neural/           # Neural-symbolic integration
│   ├── xlog-solve/            # SAT/MaxSAT solver services
│   ├── xlog-gpu/              # High-level Rust API and LRU compile cache
│   ├── xlog-induce/           # Native exact and differentiable soft-ILP induction engine
│   ├── xlog-world-model/      # Causal decoder, SafeTensors snapshots, and NativeGridWorldModel
│   ├── pyxlog/                # Python bindings, autograd helpers, and training API
│   ├── xlog-cli/              # Command-line interface
│   ├── xlog-cuda-tests/       # CUDA certification suite
│   └── xlog-integration/      # Cross-crate integration tests and benchmarks
├── examples/                  # Example .xlog programs + Python neural-symbolic demos
├── docs/                      # Documentation site source (published to xlog.md)
└── paper/                     # Technical whitepaper (LaTeX source)
```

---

## Development

Automatic CI runs host-only source checks across the full Rust workspace (via
`XLOG_NO_CUDA_CHECK=1`) plus pure-CPU crate test suites. GPU builds are manual and LOCAL;
CUDA runtime tests, benchmarks, and certification are explicit manual procedures under the
[engineering policy](ENGINEERING.md#source-ci-and-manual-validation).

```bash
# Fast host-only workspace compilation and pure-CPU tests (matches CI; no CUDA toolkit required)
XLOG_NO_CUDA_CHECK=1 cargo check --locked --workspace --lib --bins --exclude pyxlog
XLOG_NO_CUDA_CHECK=1 cargo check --locked -p pyxlog --lib --features extension-module
XLOG_NO_CUDA_CHECK=1 cargo test --locked \
  -p xlog-core -p xlog-ir -p xlog-stats -p xlog-logic -p xlog-neural
XLOG_NO_CUDA_CHECK=1 cargo test --locked -p xlog-world-model --lib
XLOG_NO_CUDA_CHECK=1 cargo test --locked -p xlog-induce --lib
XLOG_NO_CUDA_CHECK=1 cargo test --locked -p xlog-gpu --test test_compile_cache

# Manual full suite on an authorized GPU host, never automatic CI
cargo test --workspace --all-targets --exclude pyxlog --release

# Manual CUDA certification; does not replace complete runtime/release acceptance
cargo test -p xlog-cuda-tests --test certification_suite --release

# Canonical manual GPU release validation
bash scripts/validate_release_gpu.sh --mode release

# Run an example program
cargo run -p xlog-cli --release -- run examples/xlog/00-basics/01_tc_reachability.xlog
```

---

## Contributing

Contributions are welcome. Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) and the
[architecture overview](https://xlog.md/architecture/overview) first for the crate layout and
layering rules and bounded source checks before submitting. GPU compilation and
hardware acceptance are separate manual steps, not pull-request CI work.

---

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
- MIT License ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.

---

## Acknowledgments

XLOG builds on research in logic programming languages, GPU-accelerated Datalog, probabilistic
logic programming, and neural-symbolic AI. Primary influences:

- [Prolog (SWI-Prolog)](https://www.swi-prolog.org/) and [Mercury](https://mercurylang.org/) — typed logic programming traditions
- [Souffle](https://souffle-lang.github.io/) — typed Datalog with ahead-of-time compilation
- [GPUlog](https://dl.acm.org/doi/10.1145/3183713.3183727) — HISA indexing and parallel fixpoint on GPU
- [VFLog](https://dl.acm.org/doi/10.1145/3639310) — columnar GPU Datalog
- [ProbLog](https://dtai.cs.kuleuven.be/problog/) and [DeepProbLog](https://github.com/ML-KULeuven/deepproblog) — probabilistic logic programming and neural-symbolic integration
- [d4](https://github.com/crillab/d4) — decision-DNNF compilation reference
