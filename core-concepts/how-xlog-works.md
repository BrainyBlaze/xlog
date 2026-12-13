# How XLOG works

How one typed compiler frontend and a shared CUDA runtime drive deterministic Datalog, probabilistic circuits, epistemic reasoning, GPU MaxSAT solving, and neural-symbolic world models.

XLOG lets you write deterministic Datalog, probabilistic models, epistemic programs, and differentiable neural-symbolic programs in one typed language, backed by a shared CUDA runtime. Standalone GPU SAT/MaxSAT solving and modular GPU world models (`xlog-world-model`) run on that same CUDA provider.

Device result buffers can be handed straight to PyTorch, JAX, or cuDF over DLPack or the Arrow C Device interface instead of round-tripping through host memory. Because some routes still use host orchestration and bounded control reads, residency claims always name their measured execution region.

## When this matters

Read this page when you want a clear mental model of how a program travels from `.xlog` source to GPU kernels, how XLOG's reasoning paths share one frontend, and why compiled plans and circuits are cheap to reuse inside a training loop. For a hands-on start, see the [Quickstart](/get-started/quickstart).

## The deterministic pipeline

Every XLOG program shares frontend parsing, normalization, type checking, and dependency analysis on the host. The host executor then dispatches CUDA kernels over device-resident relation buffers.

<Frame caption="A deterministic program is parsed, stratified, lowered to relational IR, optimized, and executed by dispatching CUDA kernels over device-resident relations.">
  <img className="block dark:hidden" src="/assets/diagrams/compilation-pipeline-light.svg" alt="Deterministic XLOG compilation pipeline: Source, Parser, Stratifier, Lowerer, Optimizer, and Executor run on the host; CUDA kernels and the relation store are GPU-resident." />
  <img className="hidden dark:block" src="/assets/diagrams/compilation-pipeline-dark.svg" alt="Deterministic XLOG compilation pipeline: Source, Parser, Stratifier, Lowerer, Optimizer, and Executor run on the host; CUDA kernels and the relation store are GPU-resident." />
</Frame>

<Steps>
  <Step title="Parse">
    A PEG grammar (a formal grammar that tries alternatives in fixed order, giving every input one unambiguous parse) turns your source into an abstract syntax tree (AST). The grammar is the exact language surface: if a construct is not in `grammar.pest`, it does not parse.
  </Step>
  <Step title="Stratify">
    For deterministic rules, XLOG finds cycles in the predicate dependency graph (strongly connected components, or SCCs) and orders them into *strata* so negation and aggregation run only after their inputs settle. Unstratifiable negation or aggregation cycles are rejected at compile time.
  </Step>
  <Step title="Lower">
    The stratified program lowers to XLOG's relational intermediate representation (`RIR`) — joins, filters, projections, aggregations, and recursive fixpoints — lifting ground guards before non-ground joins to avoid wasted work.
  </Step>
  <Step title="Optimize">
    Lowering picks a deterministic greedy join order; predicate pushdown moves filters next to scans; shape-specific selectivity rewrites improve recognized triangles and 4-cycles; and multiway promotion marks eligible bodies for *worst-case-optimal joins (WCOJ)* or *Free Join* so multiway patterns avoid large binary intermediates.
  </Step>
  <Step title="Execute">
    The host executor enforces configured `ExecutionQuotas` and dispatches CUDA kernels over GPU-resident relations. Eligible recursive plans automatically run inside a certified resident conditional graph (one recorded launch + one pinned terminal receipt). Persistent sessions maintain monotone recursive and non-recursive SCCs under deletions with GPU-native Delete-and-Rederive (DRed).
  </Step>
</Steps>

## Paradigms, IR routes, and shared GPU services

All four logic-programming paradigms share frontend parsing, normalization, type checking, and dependency analysis, then branch directly from the normalized AST into **three reasoning IRs** — `RIR`, `PIR`, and `EIR` — plus shared GPU services (`GpuCnf` / CDCL / OLL-RC2 solver and `xlog-world-model`). Probabilistic and epistemic routes are siblings of deterministic `RIR`, not layers stacked on top of it.

<Frame caption="One typed frontend fans into three reasoning IR routes (RIR, PIR -> XGCF, EIR) alongside XLOG's shared GPU solver and world-model substrate.">
  <img className="block dark:hidden" src="/assets/diagrams/architecture-overview-light.svg" alt="XLOG architecture: Source feeds a shared frontend that fans into deterministic RIR, probabilistic PIR to XGCF, epistemic EIR, and the shared GPU solver service over one GPU kernel provider." />
  <img className="hidden dark:block" src="/assets/diagrams/architecture-overview-dark.svg" alt="XLOG architecture: Source feeds a shared frontend that fans into deterministic RIR, probabilistic PIR to XGCF, epistemic EIR, and the shared GPU solver service over one GPU kernel provider." />
</Frame>

| Paradigm / Service | What it computes | IR / Substrate | Learn more |
|---|---|---|---|
| **Deterministic Datalog** | Least-model semantics with stratified negation, aggregation, WCOJ/Free Join, GPU-native DRed deletions, and fail-closed `ExecutionQuotas` | `RIR` | [Language Reference](/reference/language) |
| **Probabilistic & Semirings** | Exact marginals/conditionals, dynamic-weight differentiable semirings (`log_prob`, tropical, smooth-max/min) with PyTorch autograd, batched multi-world circuits, or GPU Monte Carlo sampling | `PIR` → `XGCF` | [Probabilistic Engines](/probabilistic/engines) |
| **Epistemic Reasoning** | World-view semantics over modal `know` and `possible` operators (`faeel` default, `g91` compatibility, GPU WFS for negative cycles) plus conditioned exact gradients | `EIR` | [Epistemic Reasoning](/epistemic/overview) |
| **SAT & MaxSAT Solving** | Standalone DIMACS CNF/WCNF optimization via Wallace-tree PB search and stratified core-guided OLL/RC2, plus `JointConstraintCarrier` label assignment | `GpuCnf` / CDCL | [GPU SAT & MaxSAT](/solving/maxsat) |
| **Neural-Symbolic & World Models** | Neural predicates (`nn/4`, `nn/3`), dILP, bounded exact binary/n-ary induction, soft-ILP reverse-mode VJP, and native GPU world models (`NativeCausalModel`, `NativeGridWorldModel`) | Composes with `RIR` / `XGCF` + `xlog-world-model` | [Rule Learning](/neural/rule-learning), [World Models](/neural/world-models) |

Plain-language definitions for key terms above:

- **Least-model semantics** — the unique smallest set of facts forced to be true by positive rules.
- **Knowledge compilation (`XGCF`)** — compiling a probabilistic program once into a GPU-evaluable circuit (`XGCF`) so marginals, semiring scores, and exact gradients evaluate without re-solving each step.
- **World-view semantics** — reasoning across the set of models a program considers possible at once (`know` holds in every model; `possible` holds in at least one).
- **Semi-naive fixpoint** — repeating recursive rules until no new tuples appear, reading only the newly derived *delta* from the previous round.

<Frame caption="The normalized AST fans into RIR, PIR -> XGCF, and EIR. SAT/MaxSAT and verification share a separate GPU-resident GpuCnf/CDCL service.">
  <img className="block dark:hidden" src="/assets/diagrams/ir-stack-light.svg" alt="XLOG intermediate forms: the normalized AST fans into deterministic RIR and a relational plan, probabilistic PIR and the XGCF circuit format, and epistemic EIR with route dispatch. A separate shared GpuCnf and CDCL service supports SAT, MaxSAT, and verification." />
  <img className="hidden dark:block" src="/assets/diagrams/ir-stack-dark.svg" alt="XLOG intermediate forms: the normalized AST fans into deterministic RIR and a relational plan, probabilistic PIR and the XGCF circuit format, and epistemic EIR with route dispatch. A separate shared GpuCnf and CDCL service supports SAT, MaxSAT, and verification." />
</Frame>

Inside the epistemic route, XLOG classifies modal dependency cycles automatically and picks the matching GPU plan:

| Epistemic program shape | Evaluation route |
|---|---|
| Acyclic modal rules | *Generate-Propagate-Test* on GPU: enumerate candidate world views, prune contradictions, test survivors. |
| Positive cycle under `faeel` (default) | Founded least-fixpoint loop — self-supporting cycles without an external derivation yield empty extensions. |
| Positive exact-tuple `possible` cycle under `g91` | GPU upper-bound pass followed by descending frozen-snapshot refinements to the greatest compatible tuple fixpoint. |
| Cycle through negation | GPU-backed *well-founded* alternating fixpoint (three-valued: true, false, or undefined). |

## Compile once, evaluate many

Because a program's compiled plan structure stays fixed while inputs and weights change across steps:

- Repeated calls to `LogicProgram.compile` and `LogicProgram.compile_file` hit a bounded in-process LRU compilation cache (default capacity `16`, keyed by source text or transitive module content digests; configured by `XLOG_COMPILE_CACHE_CAPACITY` and `XLOG_DISABLE_COMPILE_CACHE`).
- Exact probabilistic and semiring programs reuse compiled `XGCF` circuits across epochs (`evaluate_semiring_with_weights`, `SemiringCircuitLayer`, `prepare_conditioned`).
- Persistent sessions retain build-side hash indexes and static-EDB caches across incremental updates and reloads.

## Device result handoff

Device-output APIs expose query columns, hidden states, and gradient vectors through DLPack capsules and the Arrow C Device interface for zero-copy sharing on CUDA. Host-shaped tables and Arrow IPC files are separate explicit copy paths. Remember that a CUDA tensor's `.device` confirms where the final buffer lives — not the full transfer history of the run; use route telemetry and the strict DtoH gate on the next page to audit residency.

<Card title="GPU residency and budgets" icon="microchip" href="/core-concepts/gpu-residency">
  What XLOG's residency contract guarantees, how `ExecutionQuotas` and byte budgets fail closed, and how to enforce strict transfer checks.
</Card>
