# XLOG Documentation

A GPU-native logic programming language for unified symbolic reasoning

XLOG is a full typed logic programming language with a shared compiler and provider-owned CUDA
runtime services supporting four reasoning paradigms: deterministic Datalog (with GPU-native
Delete-and-Rederive incremental maintenance), exact and approximate probabilistic inference (with
differentiable semirings and batched multi-world circuits), epistemic reasoning, and differentiable
neural-symbolic training and rule induction (dILP, bounded exact induction, and soft-ILP).
SAT/MaxSAT verification is available through a shared GPU-resident solver service, not as a
paradigm of its own.

When symbolic reasoning runs on the CPU and neural computation runs on the GPU,
training can pay for transfers between the two. XLOG moves symbolic data planes
onto CUDA. Transfer-free claims are measured and
route-specific: the certified resident recursive core and resident Monte Carlo sampled core record
zero tracked host–device transfers within their measured regions. The recursive graph
then reads one pinned terminal receipt; Monte Carlo reads a three-word postflight
record, with query results read separately when requested. Compiled circuits are
cached across training iterations. GPU-resident results are exposed zero-copy through DLPack and
the Arrow C Device interface to PyTorch, JAX, and cuDF (Arrow IPC covers host-side interchange). On the
MNIST-addition neural-symbolic benchmark, circuit caching yields a measured **2.74× end-to-end
training speedup** (95% CI `[2.29, 3.18]`) in a cached-vs-uncached ablation of XLOG's own
pipeline. The separate Scallop comparison supports accuracy parity, not an epoch-time
speedup; host and CPU-quota confounding prevented a controlled timing claim.

<CardGroup cols={2}>
  <Card title="Quickstart" icon="rocket" href="/get-started/quickstart">
    Install XLOG, write your first program, and run it on the GPU in five minutes.
  </Card>
  <Card title="Language Reference" icon="book" href="/reference/language">
    The full language surface: types, predicates, rules, modules, aggregation, and pragmas.
  </Card>
  <Card title="Probabilistic & Semiring Reasoning" icon="dice" href="/probabilistic/engines">
    Exact inference via GPU knowledge compilation, differentiable semirings with PyTorch DLPack autograd, and Monte Carlo sampling.
  </Card>
  <Card title="Architecture" icon="microchip" href="/architecture/overview">
    How the compiler, IR stack, and CUDA runtime fit together.
  </Card>
</CardGroup>
