# Bounded exact induction

A non-gradient, GPU-native rule miner — it enumerates every candidate 2-body Datalog rule across four fixed topologies and returns the top-K per topology, deterministically.

Bounded exact induction finds the best simple rules that explain your data,
without any training loop and without randomness. You give it a target relation,
a list of candidate relations, and some positive and negative example pairs. It
scores every possible two-part rule on the GPU and hands back the highest-scoring
rules for each rule shape.

The payoff is repeatability. Because it *enumerates* every rule rather than
*searching* with gradients, the same inputs always produce the exact same ranked
output — no seeds, no temperature, no run-to-run drift.

This is the exhaustive counterpart to
[differentiable ILP](/neural/rule-learning) (inductive logic programming — learning
logical rules from labelled examples). That page learns a clause with gradients;
this one enumerates the whole space instead.

## When to use this

Reach for bounded exact induction when you want to mine short rules from example
pairs and you need the answer to be exactly reproducible.

It fits when your rules have the shape `H(X, Y) :- <two body atoms>` — a head
relation `H` explained by two candidate relations (`induce_exact`), or bounded
multi-atom n-ary rules with `head_arity` in `1..=8` (`induce_exact_nary`). If you
need soft/probabilistic matches or a gradient-trained ensemble, see
[Differentiable soft-ILP](#differentiable-soft-ilp-induce_soft_native-and-vjp-ensemble-training)
below or [differentiable ILP](/neural/rule-learning).

## The smallest example

First compile an ILP program that declares the relations, and upload the rows each
candidate relation holds. Relations go up as a pair of 1-D CUDA tensors — one per
column — matching the column types the program declared:

```python
import torch
import pyxlog
from pyxlog.ilp import induce_exact

SOURCE = """
pred p_A(u64, u64).
pred p_B(u64, u64).
pred p_C(u64, u64).
pred p_D(u64, u64).

learnable(W_chain_p_A)  :: p_A(X, Y) :- p_B(X, Z), p_C(Z, Y).
learnable(W_star_p_A)   :: p_A(X, Y) :- p_B(X, Y), p_C(X, Y).
learnable(W_fanout_p_A) :: p_A(X, Y) :- p_B(X, Z), p_D(X, Y).
learnable(W_fanin_p_A)  :: p_A(X, Y) :- p_D(X, Y), p_C(Z, Y).
"""

prog = pyxlog.IlpProgramFactory.compile(SOURCE, device=0, memory_mb=64)
device = torch.device("cuda")

def pairs(rows):
    return [
        torch.tensor([x for x, _ in rows], dtype=torch.int64, device=device),
        torch.tensor([y for _, y in rows], dtype=torch.int64, device=device),
    ]

prog.put_relation("p_B", pairs([(1, 2), (2, 3)]))
prog.put_relation("p_C", pairs([(2, 4), (3, 5), (4, 6)]))
prog.put_relation("p_D", pairs([(1, 4), (2, 5)]))

positives = pairs([(1, 4), (2, 5)])   # p_A pairs the rule should cover
negatives = pairs([(7, 8)])           # pairs it should not
```

The `learnable(...)` clauses belong to the gradient-trained path. Bounded exact
induction ignores them and works from the relation schema and the rows you
uploaded; this example keeps them so the source is a complete ILP program.

Now score every candidate. `induce_exact` takes the compiled program, the head and
candidate relation names, and the positive (and optional negative) example pairs as
device tensors:

```python
result = induce_exact(
    prog,                        # CompiledIlpProgram
    head_relation="p_A",
    candidate_relations=["p_B", "p_C", "p_D"],
    positive_arg0=positives[0],  # 1-D device torch tensors
    positive_arg1=positives[1],
    negative_arg0=negatives[0],  # optional
    negative_arg1=negatives[1],
    k_per_topology=2,
    backend="native",
)

for cand in result.candidates:
    print(cand.topology, cand.left_relation, cand.right_relation,
          cand.positives_covered, cand.negatives_covered)
    print("   ", cand.rule_text)
```

Each printed line is one ranked rule: its shape, the names of the two body
relations, and how many positive and negative examples it covered. The loop prints
up to `k_per_topology × 4` of them — the top `k` for each of the four topologies.

With the rows above, the chain candidate `(p_B, p_C)` derives both positive pairs
and neither negative, so it leads its topology:

```
chain p_B p_C 2 0
    p_A(X, Y) :- p_B(X, Z), p_C(Z, Y).
```

`induce_exact` returns an `ExactInductionResult` whose `candidates` list holds the
ranked `ScoredCandidate` records. Each record carries its topology, the head and the
two body relation **names**, positive and negative coverage counts, and its rank
within that topology (`local_rank`). `cand.rule_text` renders the record back as the
Datalog clause it stands for.

Two edge cases are handled for you. When you pass no negatives, the engine
synthesizes an empty negative buffer so the kernel signature stays uniform. When
there are no candidates, it returns an all-zero result without scoring. With no
positives, the candidate list and `total_scored` are empty/zero while the candidate
and negative input counts remain available.

## Confirm it worked

You get a `ScoredCandidate` for the top rules of each shape, ordered by rank. A
rule that covers many positives and few negatives is a good rule; the ranking puts
those first.

To check that the run stayed on its efficient single-transfer path, read
`prog.d2h_transfer_count()` — see [One counted transfer per call](#one-counted-transfer-per-call).

## Four fixed topologies

A "2-body" rule has a head `H(X, Y)` and two body atoms drawn from candidate
relations `L` (left) and `R` (right). A **topology** is simply the way those two
atoms share variables. The engine considers exactly four:

| Topology | Rule shape | A pair `(x, y)` is covered when |
|---|---|---|
| `chain` | `H(X,Y) :- L(X,Z), R(Z,Y)` | some `z` has `(x, z)` in `L` and `(z, y)` in `R` |
| `star` | `H(X,Y) :- L(X,Y), R(X,Y)` | `(x, y)` is in both `L` and `R` |
| `fanout` | `H(X,Y) :- L(X,Z), R(X,Y)` | `(x, y)` is in `R` and `x` has some outgoing `L` edge |
| `fanin` | `H(X,Y) :- L(X,Y), R(Z,Y)` | `(x, y)` is in `L` and `y` has some incoming `R` edge |

Each `(topology, L, R)` combination is scored in isolation against its own template.
The kernel checks these four coverage rules directly on the candidate row sets; it
does not route through general rule evaluation. As a result, no candidate's score can
leak into another's, by construction.

## How a call runs

One CUDA launch covers the whole sweep. The grid is `(C, C, 4)` blocks — one block
per `(left, right, topology)` triple over the `C` candidate relations.

Each block scans all positive and negative query pairs for its triple and writes
exactly one coverage slot. Because every block owns a distinct output slot, the
scoring path never has two threads updating the same location (no cross-block
atomics). That is what makes the result bit-for-bit identical on every run.

After scoring, a second kernel selects the top-`K` per topology on the device.
It orders candidates by positive coverage descending, negative coverage ascending,
then left and right candidate positions in the supplied list. Candidates covering
zero positives are omitted. Equal scores are therefore repeatable for a fixed
candidate order; reordering that list can change which tied rule comes first.

For the `chain` topology (`H(X, Y) :- L(X, Z), R(Z, Y)`), `ilp_exact.cu`
accelerates large relations with a per-block 16,384-bit Bloom filter, a 4-tier
lock-free 1,024-slot shared-memory hash join coordinated via hardware
`__syncthreads_or`, and ascending `R`-match caching. Controlled by
`XLOG_ILP_EXACT_CHAIN_SMEM` (on by default) and `XLOG_ILP_EXACT_CHAIN_SMEM_MIN_ROWS`
(default `256`), this path produces bit-identical exact counts and 0-ULP soft-ILP
scores relative to the plain scan path.

The Python binding drops unknown candidate names and declared relations without
loaded buffers. Check `result.candidate_count` against your intended pool and
upload every relation you want scored. An unknown head returns an empty result.

### Column types

The kernel picks its code path by column type. `u64` columns use one kernel; `u32`
and `symbol` columns use another. Symbol columns keep their logical schema and are
never silently narrowed to a smaller integer type.

A request that mixes `u32` and `symbol` candidate types is rejected with a typed
error rather than coerced into one type.

## Bounded exact n-ary induction (`induce_exact_nary`)

When your target head has arity `1..=8` or requires multi-atom join bodies with
existential join variables beyond the four binary templates, call
`pyxlog.ilp.induce_exact_nary` (or `prog.induce_exact_nary_native`):

```python
from pyxlog.ilp import induce_exact_nary

nary = induce_exact_nary(
    prog,
    head_relation="p_A",
    candidate_relations=["p_B", "p_C"],
    positives=[(1, 4), (2, 5)],
    negatives=[(7, 8)],
    max_body_atoms=2,
    max_join_vars=1,
    k=5,
)
for cand in nary["candidates"]:
    print(cand["positives_covered"], cand["negatives_covered"], cand["rule_text"])
```

The n-ary engine (`ilp_exact_nary.cu` / `xlog_induce::induce_exact_nary`) enforces
explicit `max_patterns` and `max_traversal_nodes` bounds fail-closed and returns
deterministic tie-broken rankings (`tie_class_size`, `next_positives_covered`,
`next_negatives_covered`).

## One counted transfer per call

The scoring sweep does no host round-trips — nothing is copied back from the GPU to
the CPU while scoring runs.

The setup work scales with the input: the candidate-offset upload has one entry
per candidate boundary, and device-to-device concatenation scales with the
candidate rows. These operations prepare device buffers; they are not
device-to-host (GPU-to-CPU) transfers.

For a nontrivial request, the production `induce_exact` call copies results back
from the GPU exactly **once**: a compact export of the selected top-`K` rows, no matter how many
candidates, queries, or topologies are involved. You can verify this with
`prog.d2h_transfer_count()`, which counts those GPU-to-CPU transfers.

The count is higher if you run with `backend="python"`, the gated reference scorer
— that path reads per-slot count arrays back to the host so its result can be
compared against the native one. It is not a production path, and it refuses to run
unless you also set
[`XLOG_ALLOW_PYTHON_ILP_REFERENCE=1`](/reference/environment-variables).
For a semantic comparison with native topology isolation, also pass
`strict_per_topology=True`; the reference default preserves older cross-topology
mask behavior and is not the matching oracle.

## Differentiable soft-ILP (`induce_soft_native` and VJP ensemble training)

When candidate facts come from a neural model or uncertain data source — carrying
continuous probabilities `prob` in `[0.0, 1.0]` rather than hard 0/1 membership —
use `CompiledIlpProgram.induce_soft_native(...)` to score all `4 * C * C`
two-body candidates across the same four topologies on GPU via `ilp_soft_score_f64`.

Three differentiable semantics are supported for combining body conjunctions and
existential witness disjunctions:

| `semantics` value | Conjunction (`AND`) | Witness disjunction (`OR`) | Parameters |
|---|---|---|---|
| `"noisy_or"` (default) | Product (`a * b`) | Noisy-OR (`1 - Π(1 - s_k)`) | — |
| `"godel"` | Gödel t-norm (`min(a, b)`) | Max (`max_k s_k`) | — |
| `"smooth_max"` | Product (`a * b`) | Boltzmann weighted average | `beta > 0.0` (finite) |

```python
import torch
import pyxlog

prog = pyxlog.IlpProgramFactory.compile("""
pred p_A(u64, u64).
pred p_B(u64, u64).
pred p_C(u64, u64).
""", device=0, memory_mb=64)

dev = torch.device("cuda")
cand_b = (
    "p_B",
    torch.tensor([1, 2], dtype=torch.uint64, device=dev),
    torch.tensor([2, 3], dtype=torch.uint64, device=dev),
    torch.tensor([0.9, 0.8], dtype=torch.float64, device=dev),
)
cand_c = (
    "p_C",
    torch.tensor([2, 3], dtype=torch.uint64, device=dev),
    torch.tensor([4, 5], dtype=torch.uint64, device=dev),
    torch.tensor([0.85, 0.95], dtype=torch.float64, device=dev),
)
pos_a0 = torch.tensor([1, 2], dtype=torch.uint64, device=dev)
pos_a1 = torch.tensor([4, 5], dtype=torch.uint64, device=dev)
neg_a0 = torch.tensor([7], dtype=torch.uint64, device=dev)
neg_a1 = torch.tensor([8], dtype=torch.uint64, device=dev)

soft_result = prog.induce_soft_native(
    head_relation="p_A",
    candidate_relations=[cand_b, cand_c],
    positive_arg0=pos_a0,
    positive_arg1=pos_a1,
    negative_arg0=neg_a0,
    negative_arg1=neg_a1,
    semantics="noisy_or",
    k_per_topology=2,
)
for cand in soft_result["candidates"]:
    print(cand["topology"], cand["left_relation"], cand["right_relation"],
          round(cand["soft_f1"], 4), round(cand["mean_bce"], 4))
```

Each candidate dictionary reports `expected_positives`, `expected_negatives`,
`soft_precision`, `soft_recall`, `soft_f1`, `mean_bce`, and `local_rank`.

### End-to-end soft-ILP VJP and ensemble fitting

For end-to-end differentiable rule-ensemble optimization and backpropagation into
upstream neural fact probabilities, both `CompiledIlpProgram` and top-level `pyxlog`
(backed by `xlog-induce`) expose `evaluate_soft_ensemble_and_grads`,
`evaluate_soft_ensemble_vjp`, and `fit_soft_rule_ensemble`:

```python
import pyxlog

relations = [
    ("p_B", [1, 2], [2, 3], [0.9, 0.8]),
    ("p_C", [2, 3], [4, 5], [0.85, 0.95]),
]
rules = [("chain", "p_B", "p_C")]
queries = [(1, 4, 1.0), (2, 5, 1.0), (7, 8, 0.0)]

# Propagate an arbitrary upstream cotangent dL/dpred into rule weights and input facts
vjp = pyxlog.evaluate_soft_ensemble_vjp(
    relations=relations,
    query_pairs=[(1, 4), (2, 5), (7, 8)],
    rules=rules,
    rule_logits=[0.5],
    upstream_grad_pred=[-1.0, -1.0, 1.0],
    semantics="noisy_or",
    return_dlpack_grads=True,   # exports f64 CUDA DLPack tensors when inputs are CUDA
)

# Optimize ensemble rule logits with Adam over smoothed BCE + L1 penalty
fit = pyxlog.fit_soft_rule_ensemble(
    relations=relations,
    queries=queries,
    rules=rules,
    semantics="noisy_or",
    learning_rate=0.05,
    steps=100,
)
```

## Availability

<Note>
Native bounded exact induction (`u64`, `u32`, and `symbol` pair columns) and
differentiable soft-ILP (`(u64, u64, f64)` weighted binary facts via
`induce_soft_native`) are compiled into `ilp_exact.cu` by `xlog-cuda/build.rs`
and bundled in `pyxlog` wheels. Compiled `.cubin` / `.portable.ptx` artifacts are
generated at build time and never committed to git. See
[CUDA certification](/architecture/certification) for the manual GPU certification
boundary.
</Note>

## See also

<Card title="Rule learning (differentiable ILP)" icon="brain" href="/neural/rule-learning">
  The gradient-trained counterpart — learn a clause with Gumbel-Softmax masking and
  promote it through reliability gates.
</Card>

<Card title="Event-Calculus rule induction" icon="clock" href="/neural/event-calculus-induction">
  The third rule-discovery path: multi-clause theories over when a situation starts and
  stops, selected by held-out arbitration against a permutation-null gate that abstains
  rather than report a rule it cannot distinguish from noise.
</Card>

<Card title="Diagnostics and provenance" icon="clipboard-list" href="/guides/diagnostics">
  Audit records for mined rules — support rows, rejected alternatives, and selection
  traces.
</Card>
