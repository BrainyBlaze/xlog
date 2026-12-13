# XLOG Documentation

A GPU-native logic programming language and CUDA runtime for deterministic Datalog, probabilistic circuits, epistemic reasoning, MaxSAT solving, rule induction, and world models.

XLOG is a typed logic programming language with a shared compiler and CUDA runtime. Write rules once, keep relation tables, compiled circuits, solver workspaces, and world-model state resident on NVIDIA GPUs, and hand results zero-copy to PyTorch, JAX, or cuDF over DLPack and the Arrow C Device interface.

## What XLOG gives you

| Capability | What it does | Start here |
|---|---|---|
| **Deterministic Datalog** | Typed relations, semi-naive recursion, stratified negation, aggregation, worst-case-optimal joins (WCOJ / Free Join), GPU-native Delete-and-Rederive (DRed) incremental deletions, and fail-closed multi-tenant execution quotas | [Quickstart](/get-started/quickstart), [Language Reference](/reference/language) |
| **Probabilistic & Semirings** | Exact knowledge compilation to GPU Decision-DNNF (`XGCF`), dynamic-weight differentiable semirings (`log_prob`, `max_plus`, `min_plus`, `smooth_max`, `smooth_min`) with PyTorch DLPack autograd, batched multi-world evaluation, and GPU-resident Monte Carlo sampling | [Probabilistic Engines](/probabilistic/engines) |
| **Epistemic Reasoning** | Modal `know` and `possible` reasoning under founded (`faeel`) and Gelfond-1991 (`g91`) semantics, GPU-backed well-founded recursion, caller-side DLPack inputs, and conditioned exact probabilistic gradients | [Epistemic Reasoning](/epistemic/overview) |
| **GPU SAT & MaxSAT** | Standalone GPU CDCL SAT and weighted partial MaxSAT (`xlog solve`, `pyxlog.solve_wcnf`, `pyxlog.solve_maxsat`) with Wallace-tree pseudo-Boolean search and stratified core-guided OLL/RC2, plus GPU-resident `JointConstraintCarrier` label assignment | [GPU SAT & MaxSAT](/solving/maxsat) |
| **Neural-Symbolic & World Models** | Neural predicates (`nn/4`, `nn/3`), differentiable ILP (dILP), bounded exact binary and n-ary induction, soft-ILP reverse-mode VJP, and native GPU world models (`NativeCausalModel` for dense Qwen3 and Sparse MoE Qwen4, plus `NativeGridWorldModel`) | [Rule Learning](/neural/rule-learning), [Native World Models](/neural/world-models) |

## Why keep symbolic state on the GPU

When symbolic reasoning runs on the CPU beside a GPU neural model, each training step pays for PCIe round-trips and host serialization. XLOG moves the symbolic data plane onto CUDA while keeping residency claims route-scoped and measurable:

- **Certified resident cores:** Both the resident recursive conditional-graph core and the resident Monte Carlo sampled core record zero tracked host–device transfers within their measured regions (followed by a single bounded control/status read; query exports are read separately when requested).
- **Compile once, reuse many:** Compiled `XGCF` circuits, `LogicProgram` compile templates (in-process LRU cache), and build-side hash indexes stay resident across queries and training steps.
- **Measured speedups:** On the MNIST-addition neural-symbolic benchmark, circuit caching yields a measured **2.74× end-to-end training speedup** (95% CI `[2.29, 3.18]`) in a cached-vs-uncached ablation of XLOG's own pipeline, and WCOJ yields **10.5×–33.8×** over binary joins on skewed super-hub triangle benchmarks. See [Benchmarks](/guides/benchmarking) for committed evidence and reproduction commands.

## Explore the docs

<CardGroup cols={2}>
  <Card title="Quickstart" icon="rocket" href="/get-started/quickstart">
    Install XLOG, run your first Datalog program from the CLI or Python, and try `xlog prob` and `xlog solve`.
  </Card>
  <Card title="Language Reference" icon="book" href="/reference/language">
    Complete syntax, types, rules, arithmetic, aggregation, modules, pragmas, and authoritative PEG grammar.
  </Card>
  <Card title="Probabilistic & Semirings" icon="dice" href="/probabilistic/engines">
    Exact GPU knowledge compilation, differentiable semirings with PyTorch autograd, and resident Monte Carlo.
  </Card>
  <Card title="GPU SAT & MaxSAT" icon="check-double" href="/solving/maxsat">
    Solve DIMACS CNF/WCNF instances with Wallace PB and stratified core-guided OLL/RC2 on CUDA.
  </Card>
  <Card title="Native GPU World Models" icon="microchip" href="/neural/world-models">
    Run Qwen3 / Sparse MoE Qwen4 causal & multimodal decoders and relational Datalog grid world models on GPU.
  </Card>
  <Card title="Python, Rust & CUDA APIs" icon="code" href="/reference/python">
    Full `pyxlog` reference, workspace rustdoc links, CLI flags, environment variables, and CUDA kernel modules.
  </Card>
</CardGroup>
