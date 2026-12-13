# Probabilistic engines

Attach probabilities to facts and let XLOG compute marginals and conditionals — exactly by GPU knowledge compilation, or approximately by a GPU-resident Monte Carlo megakernel.

Mark some facts as uncertain, tell XLOG what you have observed, and ask how
likely a conclusion is. You write ordinary rules; XLOG carries the probabilities
through them and hands back a probability.

You can ask for two kinds of answer:

- a **marginal** — how likely a fact is, overall;
- a **conditional** — how likely a fact is, *given* what you observed.

XLOG answers with one of two engines: an **exact** engine that computes the true
probability, or an **approximate** Monte Carlo engine that estimates it by
sampling and reports error bars.

## Smallest runnable example

The classic wet-grass model: rain and the sprinkler each make the grass wet, you
observe that the grass is wet, and you ask how likely each cause was.

```xlog
0.7::rain().
0.2::sprinkler().

wet() :- rain().
wet() :- sprinkler().

evidence(wet(), true).

query(rain()).
query(sprinkler()).
```

Run it with the exact engine:

```bash
xlog prob wet-grass.xlog
```

Probabilistic programs go through `xlog prob`. `xlog run` is the deterministic
runner — it will not produce a probability. The exact engine is the default, so
`--prob-engine exact_ddnnf` is optional.

**What you should see.** Because the grass is wet, both causes come back more
likely than their starting probabilities (`0.7` and `0.2`), and `rain()` — the
stronger prior — carries most of the posterior mass.

## When to use each engine

Reach for the **exact** engine when you need the true answer and your program is
small — for example when it uses negation, recursion, or small aggregates.

Reach for the **Monte Carlo** engine when the model fits its bounded positive-rule
subset and a sampled estimate with error bars is good enough. Its production
subset is narrower than the exact engine's: negation and aggregates require the
explicitly selected CPU reference oracle.

| Engine | Pragma | What it computes | When to reach for it |
|---|---|---|---|
| Exact | `exact_ddnnf` | Exact marginals and conditionals via knowledge compilation, with gradients | Negation, recursion, and small aggregates where you need an exact answer |
| Monte Carlo | `mc` | Sampled estimates with a confidence interval | Bounded positive rules, positive recursion, and grounded annotated disjunctions |

## Writing a probabilistic program

A **probabilistic fact** is a fact prefixed with a probability and `::`. It holds
with that probability and fails otherwise:

```xlog
0.7::rain().
0.2::sprinkler().
```

An **annotated disjunction** puts several mutually exclusive outcomes on one line,
separated by `;`, each with its own probability. Exactly one outcome is chosen. If
the probabilities sum to less than `1`, the remaining mass is an implicit "none"
outcome:

```xlog
0.6::coin(heads); 0.4::coin(tails).
```

You state what you observed with `evidence(...)` and ask for a probability with
`query(...)`:

```xlog
evidence(wet(), true).
query(rain()).
```

Rules are written exactly as in a deterministic program. The probability lives on
the facts, and the engine propagates it through the derivations.

Rules can also come from another module, imported with `use`. Pass `--module-path`
so `xlog prob` can find those modules:

```bash
xlog prob wet-grass.xlog --module-path ./lib
```

<Warning>
Before 0.12.0, `--module-path` only checked that the modules loaded — the imported
rules were never merged into the program that was actually evaluated, so a
probabilistic program that imported its rules reported the wrong probabilities. If
you are pinned to an older wheel or binary, keep the rules a probabilistic program
depends on in the entry file. See the
[CLI reference](/reference/cli) for the full note.
</Warning>

<Note>
Select the engine with `#pragma prob_engine = exact_ddnnf` or
`#pragma prob_engine = mc`, declared
in the entry file — a pragma in an imported module is ignored and reported as
`warning[W0510]` (see the
[pragmas guide](/language-guide/pragmas#pragmas-apply-only-in-the-entry-file)). From Python, the `prob_engine` argument to
`Program.compile(...)` takes precedence over the pragma.
</Note>

## Exact inference

The exact engine (`exact_ddnnf`) computes the true probability by turning your
program into a circuit and then adding up the probability of every world in which
the query holds. Turning a program into a circuit like this is called **knowledge
compilation**; adding up those world probabilities is **weighted model counting**.
The source frontend constructs provenance on the host. On the normal circuit
route, that graph is then uploaded for GPU CNF encoding, Decision-DNNF compilation,
verification, and circuit evaluation. These stages are host-orchestrated:

<Frame caption="After host provenance construction and upload, the normal exact circuit path encodes CNF, compiles a verified GPU Decision-DNNF, and evaluates XGCF; the circuit can be reused, with gradients flowing back through it.">
  <img className="block dark:hidden" src="/assets/diagrams/knowledge-compilation-light.svg" alt="Exact circuit pipeline after host provenance construction and upload: PIR to CNF, GPU Decision-DNNF compilation and verification, XGCF, and weighted model counting; gradients flow backward through XGCF." />
  <img className="hidden dark:block" src="/assets/diagrams/knowledge-compilation-dark.svg" alt="Exact circuit pipeline after host provenance construction and upload: PIR to CNF, GPU Decision-DNNF compilation and verification, XGCF, and weighted model counting; gradients flow backward through XGCF." />
</Frame>

<Steps>
  <Step title="Provenance">
    Host rule evaluation records, for every derived tuple, which probabilistic choices
    support it. This record — a graph over the probabilistic facts and annotated
    disjunctions — is called the tuple's *provenance*. Accepted non-monotone
    probabilistic rules use the host well-founded-semantics (WFS) evaluator here;
    this is separate from the epistemic engine's GPU WFS path.
  </Step>
  <Step title="CNF">
    The host provenance graph and roots are uploaded, then encoded into a Boolean formula in the standard
    AND-of-ORs form (`CNF`, conjunctive normal form), with a variable map that
    lives on the device.
  </Step>
  <Step title="Decision-DNNF">
    A GPU compiler turns the `CNF` into a Decision-DNNF circuit — a circuit form
    whose worlds can be counted exactly in a single pass. XLOG smooths the circuit,
    then certifies that final smoothed circuit before caching or evaluating it. A GPU
    SAT solver (using `CDCL`, the standard conflict-driven clause-learning algorithm)
    checks logical equivalence to the formula; bounded status and error scalars are
    observed on the host, while the proof trace is checked on the GPU.
  </Step>
  <Step title="Weighted model counting">
    The verified circuit — XLOG's GPU circuit format, `XGCF` — is evaluated in
    log-space to produce `log P(Q and E)` and `log P(E)`. Their difference is the
    conditional probability `log P(Q | E)`.
  </Step>
</Steps>

### Reading the exact result from Python

From Python, `result = program.evaluate()` carries the same two quantities the
circuit produced:

- `result.log_z_e` is the exact log-evidence — the `log P(E)` above, as a natural
  log. It is `None` for Monte Carlo results.
- `program.prob_var_map()` says what each position in `result.grad_true` /
  `result.grad_false` stands for: `{"kind": "fact", ...}` for a probabilistic fact,
  `{"kind": "choice", ...}` for one branch of an annotated disjunction, or
  `{"kind": "other"}` for a variable that is not a source of randomness. That is how
  you attribute a gradient back to the fact that produced it. Those two vectors are
  filled in only by `program.evaluate(return_grads=True)`; the plain `evaluate()`
  above leaves both `None`.

`prob_var_map()` is exact-engine only. It raises `ValueError` for Monte Carlo
programs, and also for exact programs compiled through the GPU count-lift fast path,
which never builds the encoding the map describes. See the
[Python reference](/reference/python#probabilistic-results) for the full field list.

Gradients flow back through the same circuit, so a probabilistic program stays
differentiable end to end and can sit inside a training loop. This works through
negation too: a negated literal contributes with the correct sign flip.

### Differentiable semirings and PyTorch autograd

A *semiring* swaps the arithmetic operations used at the circuit's `AND` and `OR`
gates while keeping the compiled Decision-DNNF (`XGCF`) structure fixed. Every
variant represents conjunction (`AND`) as addition (`+`) with identity `0.0`, and
parameterizes disjunction (`OR` / `Decision`):

| `semiring` value | Disjunction (`⊕`) | Typical use | Gradient behavior |
|---|---|---|---|
| `"log_prob"` (aliases `"logprob"`, `"wmc"`) | `logsumexp(x)` | Exact marginal / conditional log-probability | Exact softmax adjoints |
| `"max_plus"` (aliases `"tropical_max_plus"`, `"mpe"`, `"viterbi"`) | `max(x)` | Most-probable explanation (MPE / Viterbi decoding) | Symmetric `1/k` subgradient split across ties |
| `"min_plus"` (alias `"tropical_min_plus"`) | `min(x)` | Shortest-path / minimum-cost proof | Symmetric `1/k` subgradient split across ties |
| `"smooth_max"` (alias `"smoothmax"`) | `(1/β) log Σ exp(β x_i)` | Temperature-annealed relaxation from WMC (`β=1`) to MPE (`β→∞`) | Exact `softmax(β x)` adjoints |
| `"smooth_min"` (alias `"smoothmin"`) | `-(1/β) log Σ exp(-β x_i)` | Smooth minimum-cost proof relaxation (`β > 0`) | Exact `softmin(β x)` adjoints |

**When to use this:** choose `"smooth_max"` with inverse-temperature annealing when
you want smooth gradients early in training (`beta = 1.0`, identical to exact WMC)
and crisp single-proof selection later (`beta >> 1`), or `"max_plus"` / `"min_plus"`
when you need exact tropical decoding without recompiling the program.

```python
import torch
import pyxlog
from pyxlog import SemiringAnnealingSchedule, SemiringCircuitLayer

prog = pyxlog.Program.compile("""
    0.3::rain.
    0.7::sprinkler.
    wet :- rain.
    wet :- sprinkler.
    query(wet).
""", prob_engine="exact_ddnnf")

# One-shot semiring evaluation with DLPack outputs and gradients
res = prog.evaluate_semiring(semiring="smooth_max", beta=4.0, return_grads=True)
cond = torch.from_dlpack(res.conditional_values)   # f64 CUDA tensor, shape [num_queries]
grad_true0 = torch.from_dlpack(res.grad_true[0])   # f64 CUDA tensor, shape [num_vars]

# PyTorch autograd wrapper with exponential beta annealing (beta=1.0 -> 32.0)
schedule = SemiringAnnealingSchedule(beta_start=1.0, beta_end=32.0, total_steps=500)
layer = SemiringCircuitLayer(prog, semiring="smooth_max", query_index=0, schedule=schedule)
beta_step_100 = layer.step_annealing(100)
```

When caller-owned literal log-weights change on every forward pass (such as neural
logit outputs fed through `SemiringCircuitLayer`), `prog.evaluate_semiring_with_weights(log_weights_true, log_weights_false, semiring=..., beta=..., return_grads=...)`
evaluates the compiled circuit against 1D FP64 CUDA DLPack tensors or float sequences
of length `len(prog.prob_var_map())` without mutating the program's static circuit
weights.

For multi-world and batched workloads, the underlying `xlog-ir`, `xlog-cuda`
(`xgcf_semiring_eval_all_levels_batched` / `xgcf_semiring_backward_all_levels_batched`),
and `xlog-prob` layers also evaluate and differentiate batches of independent weight
worlds across one compiled `XGCF` topology in parallel (`eval_semiring_batched`,
`eval_semiring_grads_inplace_fused_batched`).

**Limits:** `evaluate_semiring` is supported only for `prob_engine="exact_ddnnf"`
(calling it on an `"mc"` program raises `ValueError`) and requires the `host-io`
build feature. For `"smooth_max"` and `"smooth_min"`, `beta` must be finite and
strictly positive (`beta > 0.0`).

### Conditioning on accepted epistemic evidence

Rust integrations can condition exact inference on a world view accepted by the
epistemic GPU runtime. `EpistemicProbProductionAdapter` validates the runtime
provider identity, the typed `execution_backend = gpu` and
`fallback_policy = reject_unsupported` policy, semantic trace, tuple-membership
evidence, and final tuple materialization before it passes that evidence to the
exact source or parsed-program path. Eligibility also requires positive observations
from the executed route: recorded CUDA-event timing, GPU kernel and dispatch counts,
device-backed final output, and transfer accounting. The same accepted-evidence
boundary covers PIR and CNF encoding, knowledge compilation, query evaluation, and
gradients. The bounded `EpistemicCircuit` test fixture is excluded from
production-path metrics.
Methods with `conditioned` in their name translate accepted assumptions into
probabilistic `evidence(...)` clauses, so they can change the returned probabilities;
the other accepted-evidence methods use the world view as an admission gate without
modifying the probabilistic model.

This accepted-world-view axis is available for direct and split-batch GPU execution
evidence. It covers caller-owned incremental circuits, source and parsed-program
compilation, conditioned and unconditioned evaluation, gradient evaluation, and PIR/CNF
encoding. Every entry point passes through the same evidence validation and transactional
trace accounting; batch methods apply that contract independently to each accepted world
view rather than bypassing it through a separate implementation.

The policy-key migration also changes every epistemic `plan_id`: the identifier is
the hash of the canonical plan summary, so removing the old fallback keys and adding
the typed policy keys deliberately invalidates identifiers generated by earlier
versions. Consumers must regenerate plan-id goldens, caches, and evidence-ledger
references rather than treating old and new identifiers as interchangeable.

`production_capabilities()` is a static inventory of backend stages implemented by
the adapter. It is not a CUDA probe, a Cargo-feature report, or a claim that every
epistemic planner returns compatible evidence. The typed policy rejects unsupported
shapes instead of reporting a default-zero fallback counter; production eligibility
still depends on the observed GPU evidence above. This contract does not claim zero
host traffic, because concrete tuple evidence is read from accepted output columns
after the certified hot path.

The public Rust capability report replaces
`GpuSolverProductionCapabilities::cpu_oracle_solver_allowed` with the exhaustive
`production_metric_backend` policy. Consumers must match its current
`GpuSolverProductionMetricBackend::GpuOnly` variant instead of treating a constant
boolean as evidence that CPU solving was excluded. The production metric gate still
requires positive accepted-candidate and GPU solver event evidence from the executed
route.

The public Rust `EpistemicGpuSemanticTrace` and specialized epistemic runtime JSON
no longer include `rejection_reason_device_reads`. Rust callers and fixed-schema
JSON consumers must remove that field or key and use
`rejection_reason_metadata_bytes` for the bounded rejection-reason payload. The
retained byte count is derived from the length of the rejection-reason vector
returned by the device read and must match one `u32` reason slot per generated
candidate. The separate bounded read of constraint-violation indices remains part
of the runtime boundary but is not folded into this rejection-reason-specific byte
count.

This handoff consumes `EpistemicGpuExecutionResult` records produced by the
single-pass Generate-Propagate-Test route, including split batches. Recursive
epistemic programs take a different route: the high-level `LogicProgram` evaluator
runs the applicable founded, Gelfond-1991 compatibility, or well-founded fixpoint
and returns a `LogicEvalResult` containing relation results. That result type is not
an input to `EpistemicProbProductionAdapter`, so backend availability does not claim
recursive-world-view conditioning. A recursive source must use the high-level
evaluator; it cannot be sent to `compile_epistemic_gpu_execution`, whose contract is
intentionally limited to acyclic single-pass programs.

<Frame caption="The XGCF circuit is a levelized DAG: literal leaves feed AND and OR nodes evaluated one level per kernel launch in log space, and adjoints propagate back down to produce gradients at the leaves.">
  <img className="block dark:hidden" src="/assets/diagrams/xgcf-circuit-light.svg" alt="XGCF circuit structure: LIT leaf nodes at level 0 feed AND nodes at level 1 and an OR root using logsumexp at level 2, producing the log probability of the query; a dashed backward path carries adjoints from the root back to gradients at the leaves." />
  <img className="hidden dark:block" src="/assets/diagrams/xgcf-circuit-dark.svg" alt="XGCF circuit structure: LIT leaf nodes at level 0 feed AND nodes at level 1 and an OR root using logsumexp at level 2, producing the log probability of the query; a dashed backward path carries adjoints from the root back to gradients at the leaves." />
</Frame>

### Aggregates in exact inference

The exact engine can push aggregates through uncertainty, up to fixed bounds:

- For `sum`, `min`, `max`, and `logsumexp`, it enumerates the outcomes of up to
  `16` uncertain rows per group exactly.
- For `count`, a dedicated count-lifting path handles up to `64` uncertain rows
  per group.

Beyond those caps the engine stops with a typed rejection rather than silently
approximating. Reduce the finite domain to use the production exact path. The
error's suggestion to select `mc` does not enable aggregate GPU execution:
aggregates need explicit CPU-oracle opt-in and return labeled reference results.

## Monte Carlo inference

The Monte Carlo engine (`mc`) estimates probabilities by sampling many possible
worlds and counting how often the query holds.

Its production path is a **megakernel** — a single GPU kernel that evaluates every
sampled world in one launch, followed by synchronization. Seeded samples and plan
buffers are prepared before this measured region. With **rejection sampling**,
only worlds satisfying `evidence(...)` count. `evidence_clamping` instead forces
observations directly when they refer to forceable probabilistic facts or positive
annotated-disjunction choices. With no requested method, XLOG selects clamping
when all evidence is forceable and rejection otherwise. Explicitly requesting
clamping for non-forceable evidence raises an `Execution` error rather than
silently selecting rejection; explicit rejection stays rejection.

Each query reports an estimate `prob` (with `log_prob`), a standard error
`stderr`, a two-sided confidence interval (`ci_low`, `ci_high`), the sample counts,
and the `seed`. The confidence interval is how you tell whether you drew enough
samples: if it is too wide for your needs, draw more.

<Frame caption="After sample preparation, one engine launch derives all sampled worlds on the device. A bounded status read follows the measured region; host-readable estimates require separate count reads.">
  <img className="block dark:hidden" src="/assets/diagrams/mc-resident-megakernel-light.svg" alt="Monte Carlo resident path: a fragment gate checks the program, setup prepares seeded samples and buffers, and one measured GPU engine launch derives each world and counts query and evidence matches. A bounded status read follows that region; optional result reads produce host estimates." />
  <img className="hidden dark:block" src="/assets/diagrams/mc-resident-megakernel-dark.svg" alt="Monte Carlo resident path: a fragment gate checks the program, setup prepares seeded samples and buffers, and one measured GPU engine launch derives each world and counts query and evidence matches. A bounded status read follows that region; optional result reads produce host estimates." />
</Frame>

### Limits of the Monte Carlo engine

The megakernel sizes its GPU memory once, up front, before it allocates anything.
For that to be possible, a program is accepted only when it stays within these
bounds:

| Bound | Limit |
|---|---|
| Predicate arity | `<= 3` |
| Body literals per rule | `<= 3` |
| Distinct variables per rule | `<= 8` |
| Universe (bounded domain) | `<= 65536` |
| Domain size | `<= 256` |

The planner reports structural and domain limits as a typed `ResidentRejection`,
surfaced as a `Compilation` error. A sample count above `u32::MAX` is an `Execution`
error. After execution, sparse-row overflow produces `CapacityExceeded`, while
unconverged worlds produce `ConvergenceFailure`. The configured resident byte budget
produces `ResourceExhausted` before allocation when the estimate exceeds it.

The engine also rejects negation, aggregate heads, comparisons, arithmetic
bindings, and modal literals. Grounded annotated disjunctions are encoded within
the same bounded domain and universe as probabilistic facts.

<Warning>
The `--allow-cpu-oracle` flag (Python: `allow_cpu_oracle=True`) is an explicit,
labeled opt-in that runs a CPU oracle instead of the GPU engine. Its results are
marked `mc_engine: "cpu-oracle"` and are **never** valid GPU-native or zero-host
evidence — treat them as a reference check, not a production result.
</Warning>

## Diagnostics and guarantees

This section is for readers who need to reason about where computation runs and
what the engines promise. You do not need it to write a probabilistic program.

**Monte Carlo — measured resident core.** `McResidentResult.no_host` measures the
engine launch and its completion synchronization, after allocation, uploads, and
seeded sample preparation. A ZERO TRANSFER acceptance check requires zero tracked
host-to-device and device-to-host calls, zero untracked metadata reads, zero host
sample/fixpoint loops, zero per-sample launches, and zero allocations in that region.
The engine reports its launch count separately. These fields must be checked on
the actual run; this source description is not a measurement of a new workload.

After the measured region, the engine reads three device status words and checks
sparse overflow and convergence before returning. Counts, per-world iteration
traces, and sparse metadata remain device buffers. A host-readable estimate reads
the requested counts afterward. The status check is not a pinned receipt containing
all results, and zero tracked count transfers alone does not prove the full
resident-core contract.

**Exact engine — host provenance, GPU circuit execution.** Source compilation
builds provenance on the host, including host WFS evaluation for accepted
non-monotone probabilistic rules. On the normal circuit route, the graph and roots
are uploaded before GPU encoding and compilation. Forward circuit evaluation is
driven from a host loop that launches one kernel per circuit level. No per-level
data is read back — the circuit and its intermediate
values stay on the device. Device-result APIs retain requested result and gradient
buffers on the GPU; host-convenience APIs copy the result fields the caller requests.
The exact route also observes bounded solver status and error scalars. It therefore
does **not** offer the single-launch sampled-core guarantee of the Monte Carlo engine.

**No CPU Decision-DNNF compiler.** The production Decision-DNNF compilation route
uses the GPU compiler and verifier described above; this does not make the host
provenance frontend GPU-resident. XLOG never bundles a CPU d-DNNF compiler and
never shells out to an external `d4` binary. Decision-DNNF parsing exists only for
tests and fixtures.

<Card title="Rule learning" icon="brain" href="/neural/rule-learning">
  The exact engine's differentiable circuits are the same infrastructure that
  trains neural predicates and learned rules end to end with PyTorch.
</Card>
