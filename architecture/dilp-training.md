# dILP Training

Differentiable ILP on the tensorized super-graph: candidate masks, tagged credit, the neurosymbolic joint mixture, and the neural join-body path with its measured limits.

<Note>
For contributors — how the rule-learning trainer works internally. If you want to
learn rules from data, read [Rule learning](/neural/rule-learning) instead.
</Note>

XLOG can learn Datalog rules from labelled examples by gradient descent rather
than by searching over programs. This page describes how that trainer — the
**dILP** (differentiable Inductive Logic Programming) subsystem — is built.

The idea in one paragraph. Compiling every candidate rule into an executable
program is too slow to do per training step. So xlog compiles all candidates
*once* into a single program and attaches a learnable weight to each one. During
training those weights are turned into a soft on/off mask with **Gumbel-Softmax**
— a way to sample a near-discrete choice that still passes gradients — and the
mask is annealed toward picking exactly one rule. At the end, the
highest-weighted candidate is the learned rule.

## Design Goals

1. **Learn rules, not weights** — discover symbolic Datalog clauses (e.g., `reach(X,Y) :- edge(X,Z), edge(Z,Y).`) from data
2. **GPU-resident hot loop** — no semantic column downloads in the training step loop
3. **Sparse by default** — candidate-indexed soft-probs instead of materializing N³ tensors
4. **Transactional promotion** — learned rules pass gate checks before entering the knowledge base
5. **Auditable transfer evidence** — learned rules carry fold, held-out-domain, gate, and base-kernel checksum metadata

## Core Idea: Tensorized Super-Graph Masking

Traditional ILP systems compile candidate rules into executable programs — impossible at millisecond
timescales. XLOG instead pre-compiles a *super-graph* — one program holding every candidate rule at
once — and activates individual candidates through continuous mask tensors optimized with
Gumbel-Softmax:

```
Candidate rules          Logit tensor W (C floats)
  ┌──────────┐              ┌───────────┐
  │ r1: A←B,C│              │ w1  w2 .. │ ─── Gumbel-Softmax(τ) ──►  soft mask
  │ r2: A←B,D│              │           │                               │
  │ ...       │              └───────────┘                               ▼
  └──────────┘                                              set_rule_mask_sparse()
                                                                        │
                                                                        ▼
                                                            xlog evaluate (GPU)
                                                                        │
                                                                        ▼
                                                              BCE loss + ∇W
```

At convergence, `argmax(W)` picks the winning rule. Temperature annealing (τ → τ_floor) drives the
soft mask toward a one-hot selection.

## Architecture Overview

```
                           Python (pyxlog.ilp)
     ┌─────────────────────────────────────────────────────┐
     │  train_only()                                       │
     │    ├─ valid_candidates()  → candidate map           │
     │    ├─ SparseMaskBackend.init_weights()              │
     │    ├─ fixed-budget temperature schedule             │
     │    └─ step loop ──────────────────────────┐         │
     │         ├─ selected mask tensors          │         │
     │         ├─ native ILP loss + credit       │ CUDA    │
     │         ├─ DLPack loss / gradient         │         │
     │         ├─ cand_probs.backward(credit)    │         │
     │         └─ optimizer.step()               │         │
     │                                           │         │
     │  train_and_promote()                      │         │
     │    ├─ train_only()                        │         │
     │    ├─ trial compile (Rust)                │         │
     │    └─ promotion gates                     │         │
     └───────────────────────────────────────────┘         │
                        │                                   │
                        ▼                                   │
     ┌────────────────────────────────────┐                │
     │  Rust (xlog-runtime, xlog-cuda)   │                │
     │    ├─ selected-device mask upload │◄───────────────┘
     │    ├─ IlpRegistry (mask storage)  │
     │    ├─ native loss/gradient path   │
     │    ├─ batch_fact_membership()     │
     │    ├─ batch_fact_membership_device() │
     │    ├─ batch_tagged_credit()       │
     │    └─ batch_tagged_credit_device()│
     └────────────────────────────────────┘
                        │
                        ▼
     ┌────────────────────────────────────┐
     │  CUDA (kernels/ilp.cu)            │
     │    └─ extract_nonzero_indices()   │
     └────────────────────────────────────┘
```

## Key Entry Points

### Python (pyxlog.ilp)

| File | Purpose |
|------|---------|
| `pyxlog/ilp/trainer.py` | `train_only()` — multi-start training loop |
| `pyxlog/ilp/promoter.py` | `train_and_promote()` — training + gate pipeline |
| `pyxlog/ilp/neurosymbolic.py` | `train_neurosymbolic_program()` — joint `nn/4` and symbolic rule-weight training |
| `pyxlog/ilp/inventory.py` | `build_rule_inventory()` — selected/rejected clause inventory with transfer metadata |
| `pyxlog/ilp/backend.py` | Sparse weight initialization and host-reporting mask backends; strict application lives in the trainer |
| `pyxlog/ilp/temperature.py` | `AdaptiveTempController` — host-reporting τ controller with linear cooling, plateau holds, and warmup |
| `pyxlog/ilp/entropy.py` | Entropy regularization helpers |
| `pyxlog/ilp/holdout.py` | `holdout_f1_and_variance()` — LOO (`<=20`) and k-fold (`>20`) F1 scoring |
| `pyxlog/ilp/types.py` | `TrainConfig`, `TrainResult`, `PromotionResult`, `LearnedArtifact`, etc. |
| `pyxlog/ilp/exceptions.py` | `IlpConfigError`, `IlpCandidateError`, `IlpTrainingError` |

### Rust (xlog-runtime, xlog-cuda)

| File | Purpose |
|------|---------|
| `crates/xlog-runtime/src/ilp_registry.rs` | `IlpRegistry` — mask storage, `IlpTaggedResult` metadata |
| `crates/xlog-runtime/tests/ilp_integration_tests.rs` | Rust-side integration tests for mask round-trips |
| `crates/xlog-cuda/tests/ilp_kernel_tests.rs` | CUDA kernel unit tests (extract_nonzero_indices) |

### CUDA Kernels

| File | Purpose |
|------|---------|
| `crates/xlog-cuda/kernels/ilp.cu` | `extract_nonzero_indices()` — N³ mask → sparse index extraction |
| `crates/xlog-cuda/kernels/ilp_exact.cu` | Bounded exact 2-body rule scoring (`ilp_exact_score`, `ilp_exact_score_chain_smem` with Bloom filter + 4-tier shared hash join, `ilp_exact_select_topk`) and differentiable soft-ILP scoring (`ilp_soft_score_f64`) — see [Bounded exact induction and soft-ILP](/neural/exact-induction) |

## Mask Backends

The `MaskBackend` protocol abstracts how the learnable tensor W is applied to the XLOG executor:

### SparseMaskBackend (default)

```
W (C logits) → Gumbel-Softmax(τ) → candidate_soft_probs (C,)
                                          │
                    argsort/top-k on CUDA in Python/Torch
                                          │
             set_rule_mask_sparse_selected_device(selected_ids, selected_soft_probs)
                                          │
                                          ▼
                              Rust builds executor mask internally
                              (no N³ tensor materialized, no full soft-vector device-to-host transfer)
```

- Learnable params: `C` floats (one per candidate rule)
- Memory: O(C) — typically C < 100
- Strict training calls `set_rule_mask_sparse_selected_device()` with CUDA ids and probabilities
- Host-reporting sparse training calls `set_rule_mask_sparse_selected()` and copies selected ids to the host
- `set_rule_mask_sparse()` ranks on the Rust side and downloads soft probabilities;
  it does not have the selected-candidate path's transfer boundary

### DenseMaskBackend (debug)

```
W (N×N×N logits) → Gumbel-Softmax(τ) → 3D soft mask
                                              │
                           flatten → DLPack → set_rule_mask()
                                              │
                                              ▼
                                    Rust imports N³ tensor
```

- Learnable params: N³ floats (N = schema size)
- Memory: O(N³) — expensive for large schemas
- Enabled via `TrainConfig(debug_dense_mask=True)` for parity testing

## Training Pipeline

### train_only()

1. **Candidate enumeration** — `prog.valid_candidates(mask_name, allow_recursive)` returns supported body-pair assignments from the compiled program
2. **Multi-start** — up to `max_attempts` independent restarts with fresh logits
3. **Step loop** (per attempt, up to `step_budget_per_attempt`):
   - In strict mode, rank candidate probabilities on CUDA and pass selected tensors to `set_rule_mask_sparse_selected_device`
   - Compute native loss and candidate credit with `compute_ilp_loss_grad_gpu`; the relation-input entry point uses `compute_ilp_loss_grad_gpu_relations`
   - Import the loss and credit through DLPack, then backpropagate credit through the candidate probabilities
   - Optimizer step on W
   - Temperature anneal: τ_start → τ_floor (fixed-budget linear schedule in strict mode; adaptive linear cooling with plateau holds and warmup in host-reporting mode)
   - Optional deterministic controls (`deterministic=True`) for reproducible attempt seeding
   - Strict attempts run the configured budget and reject any counted D2H transfer; the host-reporting mode has convergence-based early stopping
4. **Finalize** — retain final device state, select the attempt, and return the rule identity; host metrics and persistence require explicit export in strict mode

### train_and_promote()

1. Call `train_only()` — get `TrainResult`
2. If not converged → `PromotionStatus.NOT_CONVERGED`
3. **Trial compile** — substitute discovered rule into source, compile via Rust
4. **Six promotion gates** (all executed gates must pass for `PROMOTED`):
   - **Training positives** — derive every training positive
   - **Training negatives** — derive no training negative
   - **Novel-rate gate** — fraction of non-example derivations ≤ `max_novel_rate`
   - **Protected-relation gate** — no existing protected fact is lost
   - **Holdout F1 gate** — trainer's internal LOO/k-fold F1 ≥ threshold
   - **Typed-schema gate** — optional enforcement of relation metadata; an untyped waiver still requires manual review
5. Optional ambiguity scan reports alternatives; it is informational, not gating
6. If neither explicit held-out set is supplied → `MANUAL_REVIEW_REQUIRED`
7. For each nonempty explicit holdout set, check positive coverage or absence of negative derivations
8. All executed gates pass → `PromotionStatus.PROMOTED` with `committed_source`; no source file is written

Promotion requires `TrainConfig(strict_gpu_native=False)` and rejects the default
strict mode. `train_only` defaults to strict training and returns
`StrictTrainResult`; call `export_compat_result()` explicitly to materialize host
summaries. Strict training rejects dense masks, host negative mining, per-step
telemetry, and recursive candidates.

### External Consumer Training Surface

A higher-level training entry point covers sources that mix neural predicates and
trainable symbolic clauses:

```python
from pyxlog.ilp.neurosymbolic import NeuroSymbolicTrainingConfig, train_neurosymbolic_program

result = train_neurosymbolic_program(
    source,
    networks={"score": torch_module},
    examples=training_rows,
    config=NeuroSymbolicTrainingConfig(steps=16, learning_rate=0.05),
)
```

The source owns declarative `nn(...)`, `trainable_rule(...)`, and `train(...)`
declarations. The result reports neural gradient norms, symbolic gradients,
final symbolic weights, and a `RuleInventory` suitable for transfer audits.

**Backbone coupling (since 0.12.0).** By default a neural body spec detaches the
entity features `phi(x)` before uploading them for training, so gradient stops at
the feature producer. Setting `NeuralBodySpec.train_phi_gradient = True` leaves
`phi` attached, so gradient flows back into whatever computed the features. Only
the autograd linkage changes — the uploaded values are byte-identical either way
(`crates/pyxlog/python/pyxlog/ilp/neurosymbolic.py:114`).

**Typed network registration (since 0.11.0).** `CompiledProgram.register_network`
accepts keyword-only `arity=`, `arg_sorts=`, and `artifact_hash=`. The arity is
*validated* against every `nn/4` declaration bound to that network name in the
program rather than trusted: a mismatch raises `ValueError` naming both the
declared and the passed arity (`crates/pyxlog/src/neural.rs:290`). Passing
`arg_sorts` without `arity` is rejected, as is an `arg_sorts` whose length differs
from `arity`, or one containing a bool or a non-int element.
`CompiledProgram.network_metadata(name)` reads the registration back as
`{arity, arg_sorts, artifact_hash, declared}`; embedding-declared names are
refused, since they carry no registration metadata.

#### Existential-join trainable bodies

A `trainable_rule` body may join a neural predicate to an ordinary relation on an
**existential** (non-head) variable — the neural predicate is grounded over the
**real join domain inside the circuit** and OR-aggregated at the head:

```
plastic(Edge) :- saliency(Event, strengthen), pre_before_post(Event, Edge).
```

Here `Event` appears only in the body. The engine materializes the join domain
from `pre_before_post`'s ground facts, emits one neural leaf per joined event, and
the differentiable provenance OR-aggregates the per-event contributions per head
binding, yielding `P(plastic(Edge)) = σ(w) · (1 − ∏_{e : pre_before_post(e,Edge)} (1 − p_saliency(e)))`.
Gradient flows into the neural predicate (all joined events) and the rule guard,
but never into the deterministic join relation. The per-event features arrive
through a `domain_inputs={"net": features}` channel, with a companion
`domain_ids={"net": ids}` naming the domain constant each row holds (see the
`domain_ids` contract below), and `examples` carry only per-head-binding
`targets`. Because `saliency` is learned as a function of the event feature (not an
id lookup), the trained predicate generalizes to unseen events.

Constraints: the join domain must be ground facts (a derived relation is rejected,
since its extension is not materialized); head-binding ids must be `0..N-1`
row-aligned with `targets`; a single join network is supported; and the exact
**d-DNNF** compiler — d-DNNF is a circuit form of a Boolean formula whose
satisfying assignments can be weighted and summed in one pass instead of
enumerated — builds one circuit over all head-binding queries, so the planted
graph must stay within the compiler's fixed buffer (empirically ~6–7 events).
Worked example + CUDA-gated recovery test:
[`examples/plasticity_incircuit/`](https://github.com/BrainyBlaze/xlog/tree/main/examples/plasticity_incircuit) and
`python/tests/test_plasticity_incircuit.py`. Head-variable ("hard filter") joins
remain supported as pre-filters; only the existential-join case is new.

#### Neural join bodies in the joint mixture

A rule that puts a neural predicate on an **existential join variable** is no longer
confined to being the program's only trainable rule: it now competes as **one of
several same-head candidates** in the joint mixture. Give the mixture a relation
vocabulary and it will find which relation the rule joins on, while learning the
neural predicate from scratch:

```
trainable_rule(cand_pre_before_post, weight=0.0) :: plastic(E) :- saliency(Ev, strengthen), pre_before_post(Ev, E).
trainable_rule(cand_post_before_pre, weight=0.0) :: plastic(E) :- saliency(Ev, strengthen), post_before_pre(Ev, E).
trainable_rule(cand_co_occurs,       weight=0.0) :: plastic(E) :- saliency(Ev, strengthen), co_occurs(Ev, E).
```

For one candidate rule, xlog needs the probability that its head fires. It gets
there in three steps.

First, it asks the engine which domain constants actually join to each head
binding — the candidate's *join extension*. This always comes from the engine's
own relation facts (`relation_facts`); a caller cannot supply the
binding-to-constants map by hand.

Second, it runs the network on each of those constants to get a per-constant
probability.

Third, it combines them. The head fires if *any* joined constant does, so the
mask is one minus the product of the complements — a **noisy-OR**. xlog computes
this in log space for numerical stability:

```
mask_k[h] = 1 − ∏_{e ∈ ext_k(h)} (1 − p_net(e))
```

**The `domain_ids` contract.** `domain_ids` is the **one** map from a domain constant
to its feature row, and **both** engines — the exact d-DNNF circuit and the torch-side
mixture — resolve rows through it:

```python
train_neurosymbolic_program(
    source,
    networks={"sal_net": net},
    domain_inputs={"sal_net": features},      # [D, k]: one row per join-domain constant
    domain_ids={"sal_net": [0, 2, 4, ...]},   # which CONSTANT each row holds
    examples=[{"targets": targets}],
    config=NeuroSymbolicTrainingConfig(steps=1500, learning_rate=0.05),
)
```

The ids must be **distinct**; they may be in **any order** and need not be contiguous
(a joined constant absent from `domain_ids` is refused, not silently mis-indexed).
Omitting `domain_ids` defaults it to `[0 … D-1]`. There is no rank-indexing fallback:
the map is the only path from a constant to a feature row.

**Semantics anchor.** With a *single* candidate, the torch-side OR reproduces the exact
d-DNNF circuit to ~2e-07 (tolerance 1e-4) on **four** domain layouts — dense, sparse,
superset (rows for constants that are never joined) and shuffled (`domain_ids` in
non-sorted order). See `python/tests/test_join_semantics_anchor.py`.

**This is candidate SELECTION, not rule induction.** `build_join_candidates` fills the
single free slot of a fixed body template once per relation name **supplied by the
caller** — `|R|` candidates, no conjunctions, no chaining through an intermediate
variable, no recursion, no negation. It is a different and *narrower* search than the
engine-side dILP enumerator (`valid_candidates`, `|R|²` chained candidates with
recursion), and it does **not** call it: the two induction paths remain disjoint. What is
new here is the neural predicate on an existential variable, trained *through* the logic
— not an enlargement of the hypothesis space.

Worked example + CUDA-gated tests:
[`examples/neural_join_discovery/`](https://github.com/BrainyBlaze/xlog/tree/main/examples/neural_join_discovery),
`python/tests/test_join_discovery.py` and `python/tests/test_join_identifiability.py`.

**Limits — stated plainly:**

1. **One join network per program.** `domain_inputs` currently supports a single join
   network.
2. **Head arity must be 1.** The multi-outcome form
   `plastic(Edge, L) :- saliency(Event, L), pre_before_post(Event, Edge).` **does not
   compile** — the mixture's eligibility call is fixed at arity 1. Multi-outcome
   plasticity (a learned label on the head) is **not** supported and must not be
   claimed.
3. **The inter-candidate noisy-OR is a modelling choice, not compiled semantics.** The
   anchor above pins the **per-candidate** mask against the exact circuit. The rule that
   **combines** several candidates into one head probability has no exact-circuit
   counterpart and cannot have one: declaring more than one `trainable_rule` is
   precisely what routes execution away from the circuit and into the torch-side
   mixture.
4. **Saturation.** The noisy-OR saturates as the number of joined constants per head
   binding grows: at the default init (`p ≈ 0.5`) a binding with `k` joined constants
   starts at `1 − (1−p)^k ≈ 1`, the gradient to the detector vanishes, and the optimizer
   lands in a degenerate *inverted* minimum that more steps do not escape (seed 0,
   `k = 6`, bare: loss pinned at the base-rate entropy 0.640 at 1500/3000/6000/12000
   steps, with the wrong candidate hardened to 1.0). Shifting the detector's initial
   logit for the positive label by `−2.0` (a "quiet prior": an *initialization* encoding
   the prior that constants are mostly negative) removes the basin. Measured over 5
   seeds at `n_edges = 40` — seeds discovering the rule / mean accuracy:

   | joined constants per binding | bare      | with quiet prior |
   | ---------------------------- | --------- | ---------------- |
   | 1                            | 5/5 1.000 | 5/5 1.000        |
   | 2                            | 5/5 1.000 | 5/5 1.000        |
   | 4                            | 4/5 0.915 | 5/5 1.000        |
   | 6                            | 3/5 0.840 | 5/5 1.000        |
   | 8                            | 3/5 0.860 | 4/5 0.930        |
   | 16                           | 4/5 0.835 | 5/5 0.920        |

   Beyond roughly 4–6 joined constants per head binding the detector stops converging
   reliably without a sparsity prior. Saturation hits the **detector** before it hits
   the **selection**: at `k = 16` with the prior all 5 seeds still pick the correct
   relation, but one never converges its detector (accuracy 0.600).

5. **Identifiability — the mixture cannot rank relations it cannot distinguish.** The
   inter-candidate noisy-OR is **monotone** and the objective carries **no sparsity term
   at all** (no L1, no `weight_decay`, no simplex over candidate weights). Two candidates
   with the same extension are therefore exactly degenerate: `1 − (1−w₁m)(1−w₂m)` is
   reachable with the mass **split**, so the loss is flat between them. Measured
   (`python/tests/test_join_identifiability.py`):

   | vocabulary contains…                        | outcome                                        |
   | ------------------------------------------- | ---------------------------------------------- |
   | label-independent distractors (the demo)     | correct relation wins by **3333×**             |
   | a distractor sharing 5 of 6 of the edge's own events | correct relation still wins by **971×** |
   | a nested superset (same salient events)      | margin collapses to **1.003×** → reported as a **tie** |
   | an exact extensional duplicate               | weights equal to **12 decimals** → a **tie**   |
   | a trivially-true relation                    | **1 of 2 seeds** lands in a degenerate minimum and selects the **wrong** relation *confidently* (0.955, accuracy 0.500 — far below the head-gate baseline); the other seed recovered when the distractor became exactly class-independent |

   Three consequences, all load-bearing. **(a) `argmax` over candidate weights is not a
   selection signal.** Python's `max` returns the *first* key holding the maximum, so on
   indistinguishable relations it reports whichever the caller listed first — a confident
   wrong answer. Use `discovery.select_rule`, which claims a rule only when one candidate
   is both *believed* (weight ≥ 0.5) and *alone* at the top (runner-up > 0.01 behind),
   and abstains otherwise. **(b) Accuracy is not evidence that the relation was
   identified** — it is 1.000 in every tied case above. **(c) Weight alone catches
   ambiguity, not degeneracy** — in the trivially-true world the wrong candidate can come
   back *believed and alone* on weight, so the weight/tie gates pass it through. **The
   fit gate ships in `select_rule(fits=...)`**: the joint mixture
   (`neurosymbolic._train_joint_mixture`) exports `candidate_train_fit`, each
   candidate's TRAIN-set agreement `mean((mask ≥ 0.5) == targets)` off the final step's
   own mask, independent of its guard weight or its rank among the others. Passing it
   through (`select_rule(weights, fits=candidate_train_fit, min_fit=0.75)`) drops any
   candidate below `min_fit` *before* ranking; if none survive, the run abstains and
   names the fit gate in `reason`. Measured on the trivially-true world: the recovered
   seed's winner fits at ~1.0 and is selected exactly as before; the seed that used to
   derail selects `co_occurs` at weight 0.955 but fit 0.500 — a coin flip — and is now
   caught and abstained on rather than confidently misreported
   (`python/tests/test_join_identifiability.py`).

6. **The mixture does not use the engine enumerator.** Its relation vocabulary
   is supplied by the caller. A separate witness-credit path can enumerate and
   train supported neural-bodied candidates; that is not this mixture builder.

### Engine-enumerated witness credit

`pyxlog.ilp.neural_credit.train_engine_mode` trains candidate logits and a neural
detector against witnesses read from the compiled engine. A witness is a concrete
binding that supports a head fact. Neural witnesses combine by noisy-OR at that
fact's own label; relational candidates carry fixed binary coverage.

`kfold_select` trains on inner training folds and ranks each candidate by its
held-out score, rather than its trained weight. It applies coverage and fit gates
and abstains on unresolved ties. `frozen_select` scores an already trained
detector without optimization; the caller must put that detector in evaluation
mode. Witness masking withholds evidence and applies a coverage gate on the
accuracy path; it cannot be combined with the F1 holdout.

The CAVIAR neural examples use this path. They do not execute the certified
probabilistic circuit for their training credit. Their host-side bookkeeping
also means they are not evidence of ZERO TRANSFER for strict dILP training.

`train_and_promote(...)` also accepts `training_fold`, `held_out_domains`,
`base_kernel_checksum_before`, and `base_kernel_checksum_after`. These fields are
recorded on `PromotionResult.rule_inventory`, along with selected and rejected
candidate clauses and gate outcomes.

## Artifact Persistence

`LearnedArtifact` captures host-materialized training results. A strict artifact
must first be exported explicitly; calling `save` on it raises an error:

```python
artifact = strict_result.artifact.export_compat_artifact()
artifact.save("artifact.json")   # JSON with SHA-256 candidate-map hash
loaded = LearnedArtifact.load("artifact.json", verify_hash=True)
```

Schema version: `beta-v1`. Fields: discovered rule, logits, candidate map, config, telemetry,
precision/recall, metadata (timestamp, schema version, candidate map hash).

## GPU Contract

Strict training rejects counted device-to-host transfers during each step.
That source guard is not a measurement of ZERO TRANSFER in both directions for
an entire learning run. Setup, host-shaped example uploads, final reporting, and
explicit exports must be accounted for at the boundary being measured.
*Tagged credit* below
means: for each derived fact, which candidate rules derived it — the coverage
matrix the loss gradient is built from.

- `evaluate_device()` — no host reads for semantic results
- `batch_fact_membership_device()` — returns a CUDA bool mask via DLPack with zero semantic-loop device-to-host transfer
- `batch_tagged_credit_device()` — returns CSR-style CUDA credit data via DLPack with zero semantic-loop device-to-host transfer
- `batch_fact_membership()` / `batch_tagged_credit()` remain available when host materialization is desired
- `AtomicU64` device-to-host counter on `CudaKernelProvider` — hard gate raises if `download_column_*` is observed during step loop
- `host_transfer_stats()` / `reset_host_transfer_stats()` expose broader host transfer accounting for profiling
- `set_rule_mask_sparse()` downloads soft probabilities; the selected-device path avoids that download

## Validation surfaces

- Python ILP tests include parametrized reliability and transfer checks; their
  presence is not evidence of a fresh passing run
- **Reliability gate**: 20 consecutive `train_only()` runs must all converge
- **GA reliability gate**: default 50-seed statistical run (`test_ilp_ga_reliability.py`)
- **GA performance/transfer tests**: `forward_p95_us` + host transfer accounting (`test_ilp_performance.py`)
- **Dense/sparse parity**: every sparse-path test has a `debug_dense_mask=True` variant
- Rust-side: `ilp_integration_tests.rs`, `ilp_kernel_tests.rs`
- CUDA certification: `extract_nonzero_indices` covered by kernel test suite

## See Also

- [Python API reference](/reference/python) — user-facing API reference
- [Diagnostics guide](/guides/diagnostics) — proof traces, rule inventories, runtime audits, and transfer metrics
- [GPU Execution](/architecture/gpu-execution) — mask DAG evaluation, stream compaction
- [Probabilistic reasoning](/probabilistic/engines) — XGCF circuits, provenance (shared infrastructure)
- [Interop guide](/guides/interop) — DLPack details
