# Rust API

Generated rustdoc entry points for the xlog workspace, plus docs.rs fallbacks for published crates.

This page links to the generated Rust API documentation for every crate in the xlog workspace, plus hosted fallbacks for the crates published to crates.io. "rustdoc" is Rust's standard tool for turning source comments into browsable HTML API reference.

The explicitly dispatched manual docs build generates rustdoc for the full workspace in a temporary build directory, then attaches it to the exported site at `/generated/rust/` after the Mintlify export step. This keeps the generated Rustdoc HTML out of the Mintlify source tree. Its rustdoc-only CUDA artifact mode documents the Rust API without compiling PTX or cubin files (the two compiled GPU-code formats that a release build would normally emit). Ordinary source CI does not run this full documentation build, and neither source CI nor manual Actions build GPU artifacts.

<CardGroup cols={2}>
  <Card title="Workspace rustdoc" href="https://xlog.md/generated/rust/index.html">
    Generated index for every documented crate in the current checkout.
  </Card>
  <Card title="Python extension crate" href="https://xlog.md/generated/rust/pyxlog/index.html">
    Native Rust layer used by the Python package.
  </Card>
</CardGroup>

## Workspace Crates

Every crate in the xlog source tree, with a link to its generated API docs and a one-line summary of what it owns. Terms in parentheses are the exact type or module names as they appear in the API.

| Crate | Generated API | Responsibility |
|-------|---------------|----------------|
| `xlog-core` | [rustdoc](https://xlog.md/generated/rust/xlog_core/index.html) | Shared types (`ScalarType`, `Schema`, `AggOp`), `ExecutionQuotas`, strict configuration parsing, memory budgets, floating-point ordering, and common errors (`XlogError`, `Timeout`). |
| `xlog-ir` | [rustdoc](https://xlog.md/generated/rust/xlog_ir/index.html) | Relational intermediate-representation nodes (`RirNode`), expressions (`Expr`), execution plans, and `XGCF` differentiable semiring types (`SemiringKind`, batched evaluation). |
| `xlog-cuda` | [rustdoc](https://xlog.md/generated/rust/xlog_cuda/index.html) | CUDA provider (lazy 40-module loading, `CUmemoryPool`, 64 KiB + 2 MiB pinned staging slabs, 64-bucket `BlockUseRegistry`, lazy stream frontiers), GPU buffers, PTX embedding, `DirectSemanticSession`, Arrow IPC/C Data interop, and DLPack support. |
| `xlog-stats` | [rustdoc](https://xlog.md/generated/rust/xlog_stats/index.html) | Runtime and compiler feedback through `StatsManager` and `StatsSnapshot`. |
| `xlog-runtime` | [rustdoc](https://xlog.md/generated/rust/xlog_runtime/index.html) | Host-side executor, relation stores, fail-closed `ExecutionQuotas` enforcement, profiling, GPU-native Delete-and-Rederive (DRed) incremental maintenance, and join index caches. |
| `xlog-logic` | [rustdoc](https://xlog.md/generated/rust/xlog_logic/index.html) | Parser, stratification, AST-to-RIR lowering, memoized epistemic invariance analysis, ground-guard lifting, optimization, and neural predicate syntax. |
| `xlog-solve` | [rustdoc](https://xlog.md/generated/rust/xlog_solve/index.html) | Solver services, including GPU CDCL verification, incremental assumption solving with `analyzeFinal` UNSAT cores (`solve_assumptions_ws`), and standalone GPU weighted partial MaxSAT (`GpuMaxSatSolver`, Wallace binary-adder PB + stratified core-guided OLL/RC2). |
| `xlog-gpu` | [rustdoc](https://xlog.md/generated/rust/xlog_gpu/index.html) | High-level GPU execution API, `evaluate_with_quotas`, bounded in-process LRU compile cache, and integration buffers. |
| `xlog-prob` | [rustdoc](https://xlog.md/generated/rust/xlog_prob/index.html) | Probabilistic provenance, CNF lowering, Decision-DNNF compilation, exact and dynamic-weight differentiable semiring inference (single and batched multi-world), and Monte Carlo sampling. |
| `xlog-cli` | [rustdoc](https://xlog.md/generated/rust/xlog/index.html) | Command-line execution surface for deterministic (`xlog run`), probabilistic (`xlog prob`), and standalone GPU MaxSAT (`xlog solve`) runs, plus inspection tools. The package renders under the Rust crate root `xlog`. |
| `pyxlog` | [rustdoc](https://xlog.md/generated/rust/pyxlog/index.html) | Native Python extension crate. It is built for the Python package rather than published to crates.io. |
| `xlog-neural` | [rustdoc](https://xlog.md/generated/rust/xlog_neural/index.html) | Neural-symbolic rule learning implementation. It is not a published crates.io package. |
| `xlog-induce` | [rustdoc](https://xlog.md/generated/rust/xlog_induce/index.html) | Bounded exact binary and n-ary induction (`induce_exact`, `induce_exact_nary`) and differentiable soft-ILP (`induce_soft_gpu`, `evaluate_ensemble_and_grads`, `evaluate_ensemble_vjp`, `fit_soft_rule_ensemble`). Not published to crates.io. |
| `xlog-world-model` | [rustdoc](https://xlog.md/generated/rust/xlog_world_model/index.html) | Checkpoint-backed causal decoders (`NativeCausalModel` for dense Qwen3 and native BF16 `Qwen4MoeEngine`), SafeTensors and delta snapshots (`CausalDecoderCheckpoint`), and `NativeGridWorldModel`. Not published to crates.io. |
| `xlog-cuda-tests` | [rustdoc](https://xlog.md/generated/rust/xlog_cuda_tests/index.html) | CUDA-facing workspace test crate. It is not a published crates.io package. |
| `xlog-integration` | [rustdoc](https://xlog.md/generated/rust/xlog_integration/index.html) | Integration test crate. It is not a published crates.io package. |

## Accepted world-view evidence

`xlog_prob::epistemic::AcceptedWorldViewEvidence` is the canonical boundary
between an epistemic GPU execution and probabilistic conditioning. Construct it
with `AcceptedWorldViewEvidence::from_gpu_execution_result`; construction
validates provider identity, GPU dispatch certification, kernel evidence,
transfer bounds, constraint results, and a non-empty accepted output. Invalid or
empty execution results return a typed error and never reach probabilistic
evaluation.

Pass the validated value to an adapter method whose name ends in
`_with_accepted_world_view`. Direct evaluation and reusable preparation share
the same evidence contract:

```rust
let accepted = AcceptedWorldViewEvidence::from_gpu_execution_result(
    &provider,
    &epistemic_result,
    Vec::new(), // derive accepted assumptions from the GPU result
)?;

let exact = adapter.compile_and_evaluate_conditioned_source_with_accepted_world_view(
    probabilistic_source,
    &accepted,
)?;

let prepared = adapter.prepare_conditioned_source_with_accepted_world_view(
    probabilistic_source,
    &accepted,
)?;
let (updated, trace) = prepared.evaluate()?;
```

An empty assumptions vector requests GPU-derived assumptions. Conditioned
source, parsed-program, gradient, and reusable-preparation methods retain only
derived assumptions that have a matching provenance formula in the target
program. Caller-supplied assumptions are explicit and are not silently discarded.
Both FAEEL and acyclic Gelfond 1991 (G91) evidence use this boundary; no
unconditioned or CPU fallback is substituted when validation fails.

## Differentiable semirings, GPU DRed, soft-ILP, and world models

Recent workspace additions extend the public Rust surfaces across four crates:

- **Differentiable `XGCF` semirings & batched multi-world evaluation** (`xlog-ir`, `xlog-prob`):
  `xlog_ir::SemiringKind` (`LogProb`, `TropicalMaxPlus`, `TropicalMinPlus`,
  `SmoothMax { beta }`, `SmoothMin { beta }`) drives both CPU reference evaluators
  (`eval_semiring`, `eval_semiring_and_grads`, `eval_semiring_batched`,
  `eval_semiring_and_grads_batched`) and GPU evaluators on `ExactDdnnfProgram`
  (`evaluate_semiring`, `evaluate_semiring_with_grads`, and dynamic-weight
  `evaluate_semiring_with_weights`) plus cached multi-world kernels
  (`eval_semiring_grads_inplace_fused_batched`).
- **Multi-tenant execution quotas & GPU-native Delete-and-Rederive (DRed)** (`xlog-core`, `xlog-runtime`, `xlog-gpu`):
  `xlog_core::ExecutionQuotas` (`max_iterations`, `max_tuples_per_relation`,
  `max_total_tuples`, `max_eval_ms`) enforces fail-closed tuple-cardinality caps
  (`XlogError::CapacityExceeded`), iteration bounds, and host-boundary wall-clock
  timeouts (`XlogError::Timeout`) across `Executor` and `LogicProgram::evaluate_with_quotas`.
  `Executor::apply_deltas_and_recompute` automatically maintains positive monotone
  SCCs incrementally under deletions (`over-delete → subtract → rederive + insert`),
  while falling back cleanly to exact full-SCC recomputation for non-monotone SCCs
  or when `XLOG_DISABLE_DRED_IVM=1` is set.
- **Standalone GPU weighted partial MaxSAT** (`xlog-solve`):
  `GpuMaxSatSolver`, `WcnfInstance::from_dimacs_wcnf`, and
  `GpuCdclWorkspace::solve_assumptions_ws` solve DIMACS `.cnf` and `.wcnf` instances
  on GPU by combining Wallace-tree binary-adder pseudo-Boolean encoding with
  stratified core-guided OLL/RC2 search and GPU `sat_analyze_final` UNSAT cores.
- **Bounded exact n-ary induction & differentiable soft-ILP VJP** (`xlog-induce`):
  `induce_exact_nary` scores multi-atom rules with `head_arity` in `1..=8`;
  `SoftLogicSemantics` (`ProbabilisticNoisyOr`, `GodelMaxMin`,
  `SmoothMaxProduct { beta }`), `score_soft_candidate_rules`, `induce_soft_gpu`,
  `evaluate_ensemble_and_grads`, `evaluate_ensemble_vjp` (arbitrary upstream
  `∂L/∂pred[q]` into `∂L/∂θ`, `∂L/∂logit`, `∂L/∂p_fact`), and
  `fit_soft_rule_ensemble` (Adam over smoothed BCE + L1) support end-to-end
  differentiable rule learning.
- **Modular world models** (`xlog-world-model`):
  re-exports `NativeCausalModel` (dense Qwen3 plus native BF16 `Qwen4MoeEngine`
  with `Qwen4KvCache`, multimodal ViT + 3D M-RoPE, top-block training, delta
  snapshots, and zero-sync GPU-resident Sparse MoE decode), `NativeLogits`,
  `CausalDecoderCheckpoint`, `NativeGridWorldModel` (2D spatial RoPE, symbolic
  attention modulation, up to 8 recurrent episode-state slots with optional
  `spatial_episode_state` and input-conditioned `gated_episode_memory`, up to
  32-step truncated-BPTT `fit_sequence_with_options`, `color_loss_scale`,
  `signed_value_head`, `GridWorldRollout`, `parameter_norms`, and `attention_kl`),
  typed relational definitions (`role`, `predicate`, `effect`, `hazard`, `subgoal`,
  `predict_symbolic_batch`, universal sparse COO relational priors + CSR attention
  bias with exact reverse-mode `relational_vjp`), executable meta-Datalog language
  constraints (`LanguageConstraint::DatalogConstraint`, `ast_predicate_hash`), and
  versioned Datalog acquisition rules.
- **Direct semantic session** (`xlog-cuda`, feature `semantic-policy`):
  `DirectSemanticSession` and `SemanticFrozenModelContext::for_member` provide the
  two-slab GPU runtime, CUDA graph segment capture, shared frozen-member rule
  descriptors, standalone FP32 `mode == 0` policy backward, monotonic dual-anchor
  retention barriers (`configure_retention_anchor`, `retention_anchor_state`,
  `DIRECT_CKPT_VERSION = 2`), Merkle `v3` `model_contract_layout`, and
  multi-generation checkpoint restore.

## Semantic task programs

`xlog_cuda::SemanticTaskEvaluationSpec` binds a nonempty ordered query roster of
admitted statement records, their allowed supports, a native `SemanticTaskProgram`, explicit
`SemanticTaskScoring` coefficients, ordered task-local priority levels, and
one truth-eligibility mask per query. XLOG does
not prescribe the statement predicate, arguments, task answers, or reward
weights. The roster retains its original order and may select the same statement
more than once. The resident transition has two candidate lanes; each evaluates
the complete admitted query roster.

Use `xlog_gpu::logic::SemanticLogicTaskProgram::compile(source, query_ordinals)`
for a self-contained XLOG source program with a nonempty selection of zero-arity
queries, meaning queries that return truth rather than columns of answer values.
Source facts provide its concrete inputs. During cold task binding, the native
owner runs the canonical GPU evaluator. Logical tasks derive reference Boolean
truth from those completed queries; Coding tasks retain actual initial results
without a reference-answer vector. Python cannot inject an expected-answer array.
This adapter does not resolve imports or accept external relation buffers.

The same specification retains `task_ground`, including Coding observation
bindings and the ordered dependency requirements for every query. It also
freezes the application's ex-ante `actor_eligible` decision. Query truth alone
does not satisfy a Coding goal whose required observations or prerequisites
are absent.

Selection first excludes candidates outside any query's hard truth mask. It then
compares ordered `SemanticTaskPriorityLevel` values lexicographically. Each
`SemanticTaskPriorityGoal` names one native query, target truth and positive
weight. Progress is the candidate's zero-or-one attainment minus the acquired
base's attainment for the current step. Logical tasks match each goal's target
truth; Coding tasks also require their protected goal dependencies. With `Q` queries,
there may be at most `Q` nonempty levels and `Q` distinct query goals in total;
each query can appear in only one goal. Coding tasks require a target for every
query. Predictive query agreement,
lower measured work, then earlier candidate index break ties. The six
`SemanticTaskScoring` coefficients remain measurement and return inputs, not
priority levels: return separately prices improvement, refusals and spent work.
They are required nonnegative `u32` values; combinations that can overflow the
signed return are rejected.
Each nonzero four-bit mask permits truth value `n` through bit `n`.

Task identity binds the exact program source, query mapping, observed result
bytes, expected truths, scoring, ordered priorities, masks, and admitted record
selections.
Cold binding also freezes `SemanticTaskObjectiveLaw`: the native scoring law's
full signed return bound, its outward-rounded FP64 interval, the nine FP32
objective coefficients, and the structural-cost unit/cap. The task and checkpoint
scoring identities bind the exact interval and coefficient bits. Both initial
training-arena admission and post-restore arena transfer reject a different law;
training-group membership does not choose or refit it. This law alone does not
bound future group geometry or certify physical model gradients.
The proposal's original native preflight consumes that retained return bound and
the original baseline domains to enclose the ordered raw FP32 sum of 136 squared
differences. Upward reward conversion, subtraction-magnitude enclosure, squaring
and addition cover every admitted baseline and legal-count mask before drawing.
Nonrepresentable raw arithmetic follows the existing numerical refusal; a later
denominator or small critic coefficient cannot repair it. This check is not an
actor/full gradient-error certificate, and does not change either coefficient law.
`SemanticTaskEvaluationSpec::training_domain` additionally retains
`SemanticTrainingDomain`: the hash-sorted sealed manifest identities and all four
caps, the original window/padding/mask/block geometry, batch size, mask permille,
arbitrary-width decimal training seed, and mask-policy identity. Native binding
validates and retains this domain before actions. `None` explicitly denotes no
prospective arena; training admission cannot invent a domain afterwards.
`task_training_domain()` reads the same retained owner without a device transfer.
`task_actor_eligible()` reads the original ex-ante actor decision from the bound
task as `Option<bool>` (`None` only when no task is bound). This decision is sealed
into task identity and restored from the original checkpoint, without deriving
new eligibility from current rights or completed actions. Reading it performs no
device transfer and grants no training use.
The task and checkpoint scoring identities seal the entire domain. Initial and
restored arena admission check the real rows against its manifest/seed/mask and
packed geometry, separate episode/anchor record bounds, and each group's actual
nonempty member count. The record bound is the minimum original records-per-input
cap, never a storage or byte capacity. The application remains responsible for
validating the sealed manifests and their hash/cap association. This domain binds
future geometry but does not establish a uniform physical numerical certificate.
The scoring identity binds immutable content independently of task-use authority,
so a cold arena transfer can advance authority while retaining the evaluator.
Restoration re-executes the observer and checks this identity. Observer failures
poison the session; previous bindings cannot be reused after such a failure.
Cold observer reads are outside the resident transition loop, and must not be
reported as measured zero-transfer execution.

For an admitted `SemanticProgramAdmission`, the resident proposal can insert a
range-restricted rule with exactly two binary body atoms in either edit slot.
Its typed result is `SemanticTransitionLane::program_rules`; graph support
insertions remain in `SemanticTransitionLane::edits`. A rule attempt is retained
in `program_rules` even if its lane later fails a hard constraint. Graph support
insertion is unavailable for editable-program tasks because it would not change
their program closure. All admitted task queries are evaluated from each candidate's
actual closure, with rule and query receipts checked at observation.

### Supplied numerical policy

The `semantic-policy` Cargo feature requires all three build inputs:

- `XLOG_SEMANTIC_POLICY_HEADER`: the producer's self-contained numerical header.
- `XLOG_SEMANTIC_POLICY_SHA256`: its expected 64-digit hexadecimal SHA-256.
- `XLOG_SEMANTIC_POLICY_NAMESPACE`: its C++ namespace, for example
  `policy_provider::numeric`.

There is no default producer or digest. The build stages the verified header
bytes and checks numerical ABI version 4: FP32 vectors of width 128, 18 fields,
the field and adjoint layouts, and the five forward/derivative operations and
their domain transfers. `PrimalEnvelope` has 24-byte stride: ordinary and
underflow errors followed by an independent ideal magnitude. `DomainValue`
has 32-byte stride in `(M,O,U,I)` order: actual magnitude, ordinary error,
underflow error and independent ideal magnitude. `CoherentCotangent` has
64-byte stride and carries actor/full labels alongside one actual FP32
cotangent. Both labels use the rounding case of that full operation; the actor
label is real-valued, not a second FP32 backward.

These are explicit supported-ABI constraints, not support for an
arbitrary model architecture. The selected header digest and namespace are
included in restoration compatibility identity. Integrity and ABI checks do
not establish numerical correctness or GPU equivalence. Older header versions
and three-field domains are rejected, not converted.

## Retained learning-phase admission

Use `SemanticLearningPhaseAdmission::from_loaded(material, budget)` to move an
original guarded, nonempty signed Admission into a native learning transition.
The constructor checks the original memory pool and keeps the same byte owner,
range and reservation. It does not copy the bytes or create another permission.

`SemanticLearningPhaseTransition::admission` is `None` for an unbound recipe and
`Some(admission)` only after its original signed record is confirmed. Applying the
transition requires that Admission; the receiving Session also checks its own
memory pool. `SemanticLearningPhaseRecord` retains the real owner and exposes its
ordered operations and retained Admission through the borrowed `recipe()` and
`admission()` getters. Neither retained field can be replaced to detach the
original allocation guard while the other remains live. Cloning records
or checkpoint proofs shares Admission, and bounded history decoding keeps a
checked view of the original checkpoint. The serialized history and signed-byte
comparisons are unchanged. Recipe and other metadata allocations still require
their original reservations; shared Admission is not a whole-process memory or
zero-transfer certificate.

See the [Python learning-phase contract](/reference/python) for original issuer
pinning, durable readback, unknown completion and cold recovery.

## Breaking changes

Changes on this list stop downstream Rust code from compiling. Each entry names
the release it landed in and the edit that fixes the call site.

### 0.13.0 — `xlog-cuda`

`LaunchRecorder` uses a consuming enqueue guard instead of exposing its manual
preflight and commit protocol. Obtain the provider-owned runtime through
`GpuMemoryManager::runtime`; this API requires `xlog-cuda` 0.13.0 or newer.

```rust
// Before: xlog-cuda 0.12.x
let mut recorder = LaunchRecorder::new_strict(stream_id);
recorder.read(&source).write(&destination);
recorder
    .preflight(runtime.as_ref())
    .expect("launch preflight");
stream
    .memcpy_dtod(&source, &mut destination)
    .expect("copy enqueue");
recorder
    .commit(runtime.as_ref())
    .expect("launch commit");

// After: xlog-cuda 0.13.0+; source and destination are tracked u32 slices.
let runtime = Arc::clone(
    provider
        .memory()
        .runtime()
        .expect("provider-owned CUDA runtime"),
);
let mut recorder = LaunchRecorder::new_strict(stream_id);
recorder.read(&source).write(&destination);
assert!(destination.len() >= source.len());

// SAFETY: every tracked allocation touched by the closure was recorded with
// its exact access, and the closure enqueues only on the supplied stream.
let enqueued = unsafe {
    recorder.enqueue(&runtime, |enqueue| {
        let result = cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
            destination.device_ptr_value(),
            source.device_ptr_value(),
            source.len() * std::mem::size_of::<u32>(),
            enqueue.stream().cu_stream(),
        );
        if result == cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS {
            Ok(())
        } else {
            Err(cudarc::driver::result::DriverError(result))
        }
    })
}
.expect("copy enqueue");
enqueued.commit().expect("launch commit");
```

`enqueue` supplies a borrowed `CudaEnqueue` capability, not a bare stream.
Nested kernels use `launch_in(enqueue, ...)` and nested graphs reuse the same
capability; they must not start another admission inside the closure.
`enqueue` is unsafe because Rust cannot verify that the recorder describes every
allocation the closure touches or that the closure uses only its supplied
capability. If the closure returns `Err(E)`, XLOG aborts automatically and returns
the typed error as `LaunchEnqueueError::Operation(E)`; cleanup failures are
reported together with the preparation or operation error. A successful call
returns an opaque `EnqueuedLaunch`, which must be consumed by `commit` or
`abort`.

`ResidentExecutionDomain` no longer exposes the split `preflight`, `stream`, and
`commit` methods. Consume its bound recorder with
`domain.enqueue(recorder, |stream| ...)`, enqueue all work on the supplied
stream, then consume the returned `ResidentEnqueuedLaunch` with `commit` or
`abort`.

The raw `XlogDeviceRuntime::prepare_block_use` and `finish_block_use` hooks are
now crate-internal, and the `prepare_first_use` and `finish_first_use`
convenience methods were removed. External callers should register each access
on a `LaunchRecorder`, use its consuming `enqueue` method, and finish through
the returned `EnqueuedLaunch` owner.

### 0.12.0 — `xlog-runtime`

`ExecutionStats` and `StratumStats` — the two structs behind `xlog run --stats` —
are now `#[non_exhaustive]`. Code outside `xlog-runtime` can no longer build
either one from a struct literal, and can no longer match all of its fields
exhaustively.

Two edits fix a call site:

```rust
// Construct: start from Default and override the fields you set.
let mut stats = ExecutionStats::default();
stats.total_duration_us = 42;

// Match: add a `..` arm so future fields do not break the pattern.
let ExecutionStats { total_duration_us, .. } = stats;
```

In exchange, later releases can add counter fields without breaking the API
again. The field names and values that `--stats` prints are unchanged, so
anything that only reads the CLI output is unaffected.

### 0.12.0 — `xlog-logic`

Two public functions in `xlog_logic::epistemic` now return a fallible result
instead of a bare `Program`:

- `reduce_epistemic_program_to_ordinary(&Program) -> Result<Program>`
- `reduce_epistemic_program_to_ordinary_for_stratified_schema(&Program) -> Result<Program>`

Both previously returned `Program` directly. The reduction can now fail — for
example when an augmenting modal cannot be resolved — and reports that instead of
producing a program that would fail later. `Result` here is
`xlog_core::Result`, whose error type is `XlogError`.

One edit fixes a call site:

```rust
// Before: the reduced program came back directly.
let reduced = reduce_epistemic_program_to_ordinary(&program);

// After: propagate the error, or handle it.
let reduced = reduce_epistemic_program_to_ordinary(&program)?;
```

### 0.12.0 — `xlog-prob`

`ChoiceSource::choices` — on the struct re-exported at the `xlog_prob` crate
root — is retyped from `Vec<(GroundAtom, f64)>` to
`Arc<[(GroundAtom, f64)]>`. A k-head annotated disjunction now pays for one
shared k-length slice rather than one clone per Bernoulli chain variable.

Struct literals and any `Vec`-only method call (`push`, `truncate`,
`extend`) stop compiling. Indexing, `len()`, `iter()`, and slice patterns are
unaffected.

Two edits fix a call site:

```rust
use std::sync::Arc;

// Construct: convert the vector into the shared slice.
let source = ChoiceSource {
    choices: Arc::from(pairs),          // pairs: Vec<(GroundAtom, f64)>
    choice_index,
    source_id,
};

// Mutate: build the full vector first, then share it — the field is no
// longer growable in place.
let mut pairs = Vec::new();
pairs.push((atom, p));
let choices: Arc<[(GroundAtom, f64)]> = Arc::from(pairs);
```

## Published Crates

These crates are published on crates.io and also have hosted docs.rs pages:

| Crate | docs.rs |
|-------|---------|
| `xlog-core` | [docs.rs](https://docs.rs/xlog-core) |
| `xlog-ir` | [docs.rs](https://docs.rs/xlog-ir) |
| `xlog-cuda` | [docs.rs](https://docs.rs/xlog-cuda) |
| `xlog-stats` | [docs.rs](https://docs.rs/xlog-stats) |
| `xlog-runtime` | [docs.rs](https://docs.rs/xlog-runtime) |
| `xlog-logic` | [docs.rs](https://docs.rs/xlog-logic) |
| `xlog-solve` | [docs.rs](https://docs.rs/xlog-solve) |
| `xlog-gpu` | [docs.rs](https://docs.rs/xlog-gpu) |
| `xlog-prob` | [docs.rs](https://docs.rs/xlog-prob) |
| `xlog-cli` | [docs.rs](https://docs.rs/xlog-cli) |

<Note>
  docs.rs builds can omit CUDA-gated modules because the hosted build environment has no CUDA toolkit or GPU. The generated site rustdoc is built from the current checkout with `XLOG_RUSTDOC_NO_CUDA=1 cargo doc --workspace --no-deps --locked`, so it is the reference API surface for this documentation site. Release builds still require `nvcc` and CUDA Toolkit 12.x or 13.x to compile kernel artifacts.
</Note>

See the [architecture overview](/architecture/overview) for how these crates fit together, and the [CLI Reference](/reference/cli) for the command-line surface built on top of them.
