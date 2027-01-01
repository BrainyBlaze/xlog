# pyxlog

`pyxlog` provides Python bindings for the XLOG GPU-accelerated probabilistic
logic programming runtime:

- **GPU-backed Datalog** evaluation with CUDA-backed DLPack producers and
  zero-copy transient inputs and query-result handoffs (PyTorch, JAX, cuDF),
  GPU-native Delete-and-Rederive (DRed) incremental deletion maintenance, and
  fail-closed multi-tenant execution quotas (`max_iterations`,
  `max_tuples_per_relation`, `max_total_tuples`, `max_eval_ms`).
  Persistent relation replacements and stored-relation exports use owned
  device-to-device copies.
- **Probabilistic & semiring inference**: exact weighted model counting via
  knowledge compilation to device-resident arithmetic circuits, differentiable
  semirings (`log_prob`, `max_plus`, `min_plus`, `smooth_max`, `smooth_min`)
  with dynamic runtime weights (`evaluate_semiring_with_weights`), batched
  multi-world circuits, and PyTorch DLPack autograd (`SemiringCircuitLayer`,
  `SemiringAnnealingSchedule`), plus seeded Monte Carlo sampling with confidence
  intervals and conditioned epistemic evaluation with `dlpack_inputs` and
  `return_grads`.
- **Assumption-based GPU SAT** uses `GpuSatSession` to reuse one formula and
  extract conflicting assumptions or an inclusion-minimal core.
- **Standalone GPU MaxSAT**: `solve_wcnf` and `solve_maxsat` backed by
  stratified core-guided OLL/RC2, GPU assumption UNSAT-core extraction, and
  Wallace binary-adder PB-to-CNF encoding.
- **Neural-symbolic training**: neural predicates, circuit caching across
  iterations, and PyTorch autograd integration.
- **Rule induction (dILP, exact, and soft-ILP)**: differentiable ILP with
  GPU-resident credit assignment, bounded exact binary (`induce_exact`) and
  n-ary (`induce_exact_nary`, head arity `1..=8`) induction with Bloom-filter +
  shared hash join `CHAIN` scoring, and differentiable soft-ILP
  (`induce_soft_native`, `evaluate_soft_ensemble_and_grads`,
  `evaluate_soft_ensemble_vjp`, `fit_soft_rule_ensemble`) over continuous
  probabilistic relations.
- **Native world models** (default `world-model` feature): `NativeCausalModel`
  (supporting dense Qwen3 and hybrid BF16 `Qwen4MoeEngine` text + 27-layer ViT
  multimodal vision + 3D M-RoPE, incremental `NativeCausalCache`, zero-router-drift
  `fork_trainable`, verified delta snapshots, zero-sync GPU-resident Sparse MoE
  decode, and `compute_digest=False` fast greedy/categorical selection) and
  `NativeGridWorldModel` (with universal sparse COO `relational_route` /
  `relational_value` prior + CSR attention bias VJP, GPU DRed relational
  definitions, 2D spatial RoPE, symbolic attention modulation, calibrated
  `color_loss_scale`, recurrent episode-state truncated BPTT `fit_sequence`,
  and opt-in `gated_episode_memory`) with SafeTensors snapshots.
- **Native relation evidence** with ordered roles, whole-fact provenance, and
  exact versioned manifest export/import paired with DLPack relation columns.

Requires Linux x86_64 with an NVIDIA GPU and CUDA 12.x or 13.x.

## Identifying a build

After `import pyxlog`, inspect `pyxlog.__git_sha__` for the commit,
`pyxlog.__features__` for the sorted Cargo features, and `pyxlog.__cuda_arch__`
for comma-separated cubin targets or `"ptx-only"`. A modified checkout adds
`-dirty` to the commit. When building an archive without Git metadata, set
`XLOG_GIT_SHA` to the full commit ID or the package will report `None` for it.
Builds that skip kernel compilation report `None` for the CUDA targets.

## Quick start

```python
import torch
from pyxlog import LogicProgram

prog = LogicProgram.compile("""
pred edge(i64, i64).
pred reach(i64, i64).

reach(X, Y) :- edge(X, Y).
reach(X, Z) :- reach(X, Y), edge(Y, Z).

?- reach(X, Y).
""".strip(), device=0, memory_mb=1024)

edge_src = torch.tensor([1, 2], device="cuda", dtype=torch.int64)
edge_dst = torch.tensor([2, 3], device="cuda", dtype=torch.int64)
result = prog.evaluate({"edge": [edge_src, edge_dst]})

q0 = result.queries[0]
out_src = torch.utils.dlpack.from_dlpack(q0.tensors[0])
out_dst = torch.utils.dlpack.from_dlpack(q0.tensors[1])
print(sorted(torch.stack([out_src, out_dst], dim=1).cpu().tolist()))
# [[1, 2], [1, 3], [2, 3]]
```

The example reads rows on the host for display. A CUDA result or a DLPack handoff
does not establish ZERO TRANSFER for the complete evaluation; measure transfers
over the actual operation interval when that is required.

The package is built from the `BrainyBlaze/xlog` repository and exposes the
native extension module together with the staged CUDA kernel artifacts needed by
the runtime.

At import time, `pyxlog` prefers packaged kernel artifacts under
`pyxlog/kernels/` and exports that path to `XLOG_CUBIN_DIR` automatically when
the wheel includes them. For source-tree validation, ad-hoc probe scripts, or
artifact runners that execute without the packaged kernel directory, set
`XLOG_CUBIN_DIR` explicitly to a directory containing `.cubin` or
`.portable.ptx` files before importing `pyxlog`.

Project documentation, setup instructions, and release notes live in the
repository root:

- https://github.com/BrainyBlaze/xlog

Use the root project README for installation requirements, CUDA expectations,
and end-to-end examples. For local source-tree installs, use the repository
helper from the root directory so the wheel is built for and installed into the
same Python interpreter your downstream project uses:

```bash
python scripts/install_pyxlog_for_python.py --python /usr/local/bin/python --user
```

## Reuse a CUDA provider

Create one `GpuContext` to share a device memory budget and stream pool across
logic programs and SAT formulas. Use `compile_logic_file` for programs with
module imports. Each logic session has its own relation data, and each SAT
session has its own clauses and solver workspace.

```python
import pyxlog

gpu = pyxlog.GpuContext(device=0, memory_mb=1024)
program = gpu.compile_logic("pred p(i64). p(2). ?- p(X).")
session = program.session()
solver = gpu.sat_session([[1], [-2, -3]], num_vars=4)
print(gpu.memory_stats()["allocated_bytes"])
```

All clients created from `gpu` contribute to the same live and peak allocation
totals. A per-call memory limit includes memory held by other clients of that
context. Resetting transfer counters or changing strict transfer checks in a
logic session affects every client of the same provider. Use separate contexts
for independent budgets or settings. The standalone `LogicProgram` and
`GpuSatSession` constructors still create separate providers.

Programs and sessions retain the provider after the Python context object is
released. Reuse avoids repeated provider construction. Tensor imports and
exports still follow the stream rules for each operation.

## Three-valued relation sessions

A `LogicRelationSession` evaluates a well-founded program on the GPU. Its
snapshot contains definitely true rows (the lower bound) and possible rows
(the upper bound). Call `undefined_tuples(predicate)` for a sorted host list
of the rows in the upper bound only. This explicit read downloads the result.
Replacing or clearing input relations invalidates the snapshot.

```python
import pyxlog

program = pyxlog.LogicProgram.compile("""
#pragma epistemic_mode = faeel
pred edge(u32, u32).
pred cyc(u32).
edge(1, 2).
edge(2, 1).
cyc(X) :- edge(X, Y), not know cyc(Y).
?- cyc(X).
""")
session = program.session()
session.evaluate()
assert session.undefined_tuples("cyc") == [(1,), (2,)]
```

Use `undefined_buffer(predicate)` to keep these rows on the GPU. It returns
a writable `DeviceRelation` independent of the evaluated snapshot and any
forked sessions. For example, the same session above can export a vector
and its valid prefix to PyTorch.

```python
import torch

rows = session.undefined_buffer("cyc")
values = torch.from_dlpack(rows.columns[0])
count = torch.from_dlpack(rows.row_count)
valid = torch.arange(rows.capacity, device=values.device) < count.long()
```

Only entries selected by `valid` represent rows. For a predicate with no
columns, the count alone distinguishes an empty set from one empty tuple.
Two-valued predicates return a typed empty relation. When both bounds are
certified sorted sets, the difference uses their CUDA counts and passes
column descriptors as kernel arguments. The output capacity can exceed its
logical count. Sorting other inputs may read scalar counts. Exporting the
columns and count through DLPack performs no host read. Use
`take_device_bounds` to take ownership of both existing bounds.

A changed WFS batch recomputes both bounds before commit. A rejected
batch preserves the base inputs and the previous WFS snapshot. Use
`apply_relation_delta_debug(updates, check_equivalence=True)` to compare
both query bounds with an independent evaluation.

Catch `pyxlog.ConstraintViolationError` (a `RuntimeError`) to inspect
`exc.violation`. The snapshot describes the first failed constraint.
`witness_columns` names up to 16 projected variables in source order.
`witness_count` counts projected rows. The sample in `witnesses` contains
up to 256 tuples. `truncated` indicates an incomplete host sample, which
can be empty under strict transfer controls. A ground violation has one
empty tuple.

For a staged batch rejection, `exc.violations` reports **all violated
ordinary constraints** in source order. The first is `exc.violation`.
Additional entries report counts and column names without downloading
more samples. Outside staged batch inspection, `exc.violations` and
`exc.constraint_keys` are `None`. Retry a corrected batch as a whole.
An ordinary rejection discards the working runtime and cache. The base
inputs and their metadata stay intact. Call `evaluate()` again before
requesting derived results or explanations in that case.

Select a variable by name or zero-based column to find all distinct keys
across the matching constraints, including keys outside the host sample.

```python
try:
    session.apply_relation_delta_batch(updates, constraint_key="K")
except pyxlog.ConstraintViolationError as exc:
    keys = exc.constraint_keys
    if keys is None or keys.unmatched_constraint_indices:
        raise  # Some violations cannot be assigned to individual keys.
    affected = list(zip(keys.scalar_types, keys.values))
```

Names match an exact projected variable even if it occupies different
columns. The parallel host tuples preserve the difference between e.g.
`u32` and `u64` values. Requesting host keys downloads the projection.

Set `constraint_tensors=True` to skip host samples. With a key, this
exports one distinct CUDA column in `exc.constraint_keys.device`. If no
constraint matches, the table is `None`. Incompatible key types raise a
`RuntimeError` with the original rejection as its cause. Without a key,
each non-ground violation exposes its full table in `violation.device`.

```python
try:
    session.apply_relation_delta_batch(
        updates, constraint_key="K", constraint_tensors=True
    )
except pyxlog.ConstraintViolationError as exc:
    import torch

    keys = exc.constraint_keys
    if keys is None or keys.unmatched_constraint_indices or keys.device is None:
        raise
    table = keys.device
    values = torch.from_dlpack(table.columns[0])
    count = torch.from_dlpack(table.row_count)
    valid = torch.arange(table.capacity, device=values.device) < count.to(torch.int64)
```

Only the prefix below the logical count is valid. Columns have a fixed
capacity and the count is a one-element CUDA `u32` tensor. Symbols are
device `u32` IDs. The DLPack producer orders writes onto the consumer
stream. It can issue multiple capsules, which share the same writable
result storage. Keep consumer tensors alive until their last device use.
The handoff avoids reading the count on the host. Staging and projection
can still read metadata and may allocate separate device storage.

## Explaining a result

After `session.evaluate()`, ask for a typed tuple or pass several targets
to `explain_many`. For the cycle above, the first two graphs record why
each target remains undefined. The third is a fact.

```python
queries = [("cyc", (1,)), ("cyc", (2,)), ("edge", (1, 2))]
graphs = session.explain_many(queries, max_depth=4, max_nodes=64)
assert [g.target.truth for g in graphs] == ["undefined", "undefined", "true"]
assert graphs[0].to_dict() == session.explain("cyc", (1,), max_depth=4, max_nodes=64).to_dict()
```

The Python values must match the predicate's column types. A lookup of an
unknown symbol yields a false target without interning the symbol. Each
graph keeps its own depth, derivation and node limits. Check
`is_truncated()` before drawing conclusions about completeness.

Proof construction runs on the host. A batch validates all targets first,
then shares a rule index and lazily downloads each needed relation once per
bound or input layer. A touched relation can be large. Graphs preserve
input order and remain valid across later updates. Each new call reads
the current evaluated snapshot.

For an isolated measurement, subtract two readings of
`session.untracked_metadata_dtoh_count()` to count provider metadata reads.
`session.host_transfer_stats()` reports tracked payload transfers separately.
`context.host_transfer_stats()` also reports metadata reads, launch metadata
uploads and final observation reads. These counters cover all sessions on
the provider, including SAT. Measure with other users of that context idle.
Direct CUDA copies can bypass the counters. Use a device trace for
end-to-end transfer claims.

## Forking a session

Use `session.fork_cow()` to explore an alternative while keeping the parent
available. For example, from the evaluated two-cycle above, deleting one
edge resolves the cycle in the child.

```python
import torch

child = session.fork_cow()
child.apply_relation_delta(
    "edge",
    delete_columns=[
        torch.tensor([2], device="cuda:0", dtype=torch.int32),
        torch.tensor([1], device="cuda:0", dtype=torch.int32),
    ],
)
assert child.undefined_tuples("cyc") == []
assert child.export_relation_rows("cyc") == [["1"]]
assert session.undefined_tuples("cyc") == [(1,), (2,)]
```

A fork retains the inputs, fact evidence, relation generations and any
evaluated snapshot, including both WFS bounds. It starts with no callbacks,
delta report or mutable executor. If the parent has no evaluated snapshot,
call `evaluate()` on the child before asking for derived results.

The branches share a compiled program, provider, memory budget, transfer
counters and strict transfer setting. Owned buffers share device allocations
at fork time. External storage is copied for isolation. A later update can
copy data on the GPU when building an executor and staging a new snapshot.
`export_relation()` and `export_relation_with_provenance()` return writable
device copies. Mutating an exported tensor cannot change either branch.

## Taking evaluated bounds as CUDA tensors

After evaluating the parent above, use `take_device_bounds` to transfer
selected relations to the caller. The operation consumes the entire evaluated
snapshot, including unselected bounds. It keeps the committed inputs, evidence
and callbacks. Evaluate again or apply a new delta to obtain another snapshot.

```python
bounds = session.take_device_bounds(["cyc", "edge"])
possible = bounds["cyc"].upper
values = torch.from_dlpack(possible.columns[0])
count = torch.from_dlpack(possible.row_count)
valid = torch.arange(possible.capacity, device=values.device) < count.to(torch.int64)
```

Each `DeviceBounds` has a `lower` table of true tuples and an `upper`
table of possible tuples. Their set difference gives the undefined tuples.
In a two-valued plan both fields are the same table. In a well-founded plan,
match tuples by value, including any scenario columns. The two tables can have
different lengths and row orders.

Only the prefix below each table's CUDA count is valid. The example creates
a device mask without reading that count on the host. A relation with no
columns still has a count. Keep the imported tensors alive through their last
use on the consumer stream.

The transfer retains exclusive allocations without copying their contents.
If a selected buffer is shared with another fork or backed by external storage,
the call raises `BufferError` and leaves the snapshot in place. Pass
`copy_shared=True` to allow a private device copy of shared buffers. Copies
may synchronize the device. Consumer writes to the returned columns or counts
cannot change later evaluations or other branches. Keep the counts intact to
preserve the prefix lengths. Evaluation itself may read GPU metadata.

### Reusing a table as logic input

Programs compiled by the same `GpuContext` can pass a `DeviceRelation`
directly to `evaluate`, session replacements, or relation deltas. The input
uses the current logical row count. Passing the table also preserves the
truth value of a relation that has zero columns.

```python
context = pyxlog.GpuContext(memory_mb=512)
source = context.compile_logic("""
    #pragma epistemic_mode = faeel
    pred edge(u32, u32, u32).
    pred cyc(u32, u32).
    cyc(K, X) :- edge(K, X, Y), not know cyc(K, Y).
    ?- cyc(K, X).
""").session()
source.put_relation_rows("edge", [["7", "1", "2"], ["7", "2", "1"], ["19", "2", "1"]])
source.evaluate()
rows = source.undefined_buffer("cyc")
target = context.compile_logic("pred uncertain(u32, u32). ?- uncertain(K, X).")
result = target.evaluate(dlpack_inputs={"uncertain": rows})
assert result.queries[0].num_rows == 2
```

Pass `rows.columns` to keep every column or select and reorder individual
columns in a sequence. Columns from one table share a count. A sequence of
ordinary DLPack tensors uses their supplied shapes, including any padding in
a full-capacity PyTorch view. When mixing native columns with other tensors,
each native column supplies its live length and all lengths must agree.

Finish external writes before the call and leave the input unchanged until
it returns. The native view shares the CUDA allocations. Python validates the
writable count against capacity with a scalar device-to-host read for a shared
table, or one per independent native column in a mixed sequence. Persistent
replacements and native insertions take a private device copy so subsequent
writes cannot change stored facts. A different provider, invalid count or
incompatible column type raises `RuntimeError` before updating the session.

### Independent positive and negative evidence

The lower bound is a subset of the upper bound. That gives three
well-founded states per key. To represent all four Belnap states,
store support and opposition in two independent relations. Enumerate
the keys of interest in `domain` so a key can have neither sign.
Here `S` selects a scenario and `X` selects a key.

```python
context = pyxlog.GpuContext()
program = context.compile_logic("""
pred domain(u32, u32).
pred support(u32, u32).
pred opposition(u32, u32).
pred state(u32, u32, u32).
state(S, X, 0) :- domain(S, X), not support(S, X), not opposition(S, X).
state(S, X, 1) :- domain(S, X), support(S, X), not opposition(S, X).
state(S, X, 2) :- domain(S, X), not support(S, X), opposition(S, X).
state(S, X, 3) :- domain(S, X), support(S, X), opposition(S, X).
?- state(S, X, V).
""")
session = program.session()
session.put_relation_rows("domain", [["0", str(k)] for k in range(4)])
session.put_relation_rows("support", [["0", "1"], ["0", "3"]])
session.put_relation_rows("opposition", [["0", "2"], ["0", "3"]])
session.evaluate()
before = context.host_transfer_stats()
states = session.take_device_bounds(["state"])["state"].lower
codes = torch.from_dlpack(states.columns[2])
count = torch.from_dlpack(states.row_count)
assert context.host_transfer_stats() == before
```

Within the valid prefix, code 0 means neither, 1 support alone, 2
opposition alone and 3 both. Use the first two columns to match codes
to keys. Both signs can change in one `apply_relation_delta_batch`
on a fork. The parent keeps its original evidence.

## Repeated SAT queries and minimal conflicts

`GpuSatSession` uploads a formula in conjunctive normal form (CNF) once and
keeps it and the solver workspace on the GPU. Each call supplies a fresh
assumption list. Use signed, one-based DIMACS integers without zero
terminators. Set `num_vars` if an assumption can refer to a variable absent
from the clauses.

```python
import pyxlog

session = pyxlog.GpuSatSession([[1], [-2, -3]], num_vars=4)
answer = session.solve_assumptions([2, -4])
assert answer["status"] == "sat"
assert answer["assignment"] == [True, True, False, False]

conflict = session.extract_mus([4, 2, 3])
assert conflict["status"] == "minimal"
assert sorted(conflict["core"]) == [2, 3]
```

Both methods return a dictionary with `status`, `assignment`, `core` and
`conflicts`. The assignment for variable `i` is at index `i - 1`. An empty
core proves that the base formula is unsatisfiable. Fields without a result
contain `None`. Assumptions and results cross the host boundary.

| Status | Meaning |
| --- | --- |
| `sat` | The assignment satisfies the base and every assumption. |
| `unsat` | `solve_assumptions` found a conflicting subset. It may contain redundant assumptions. |
| `minimal` | `extract_mus` found a minimal unsatisfiable subset (MUS). Removing any one member restores satisfiability. Other cores may be smaller. |
| `trimmed_within_budget` | The returned core is unsatisfiable. The conflict budget stopped minimization early. |
| `budget_exhausted` | The initial solve stopped without a verdict. |

`max_conflicts=0` means unlimited search. For `extract_mus`, the budget and
reported conflict count include the initial solve and all deletion checks.
Malformed literals raise `ValueError`. Device and capacity failures raise
`RuntimeError`.

### Use a core on CUDA

`GpuSatSession.extract_mus_device` accepts a contiguous, one-dimensional CUDA
DLPack vector of signed `int32` literals on the session's device. The solver
checks all literals and runs the initial solve and deletion checks in one
launch. A device result owns its storage independently of the session and of
other queries. It has no host verdict or model. Use `extract_mus` when you need
a satisfying assignment on the host.

```python
import torch
import pyxlog

session = pyxlog.GpuSatSession([[1], [-2, -3]], num_vars=4)
assumptions = torch.tensor([4, 2, 3, 2], dtype=torch.int32, device="cuda")
result = session.extract_mus_device(assumptions)
core = torch.from_dlpack(result.core)
length = torch.from_dlpack(result.core_len)
status = torch.from_dlpack(result.status)
proven = (status == result.MINIMAL) | (status == result.TRIMMED_WITHIN_BUDGET)
valid = proven & (torch.arange(core.numel(), device=core.device) < length.long())
```

`core` holds signed literals in a buffer of capacity
`max(1, assumptions.numel())`. Its unused suffix is zero. `core_len` is a
one-element `uint32` tensor. The mask above keeps the shape fixed without
reading the count on the host. A zero length proves the base unsatisfiable
only for `MINIMAL`.

Pass an XLOG `DeviceColumn` directly to reuse its current logical length on
the GPU. The producing program or solver must share the receiving solver's
provider. Use the same solver or create both sessions with one `GpuContext`.
For example, the following repeats the search over just the returned prefix.

```python
again = session.extract_mus_device(result.core)
```

The same rule applies to signed `int32` literal columns from
`take_device_bounds`. A column carries values and the current device count.
Check the original status before treating a result as a proven core. A plain DLPack
tensor such as `torch.from_dlpack(result.core)` covers the full capacity, so zero padding
is invalid input. Order any external writes to either the data or count
onto the default CUDA stream before reusing a native column.

| Device status (one `int32`) | Meaning |
| --- | --- |
| `MINIMAL` | Removing any one member of the returned core restores satisfiability. |
| `TRIMMED_WITHIN_BUDGET` | The core is unsatisfiable. Some deletion checks remain undecided. |
| `SAT` | A model satisfies the entire input. |
| `BUDGET_EXHAUSTED` | The initial solve stopped without a verdict. |
| `ERROR` | The query failed. Inspect `error` before using any other result. |

`conflicts` contains one `uint64` total across trials. `error` contains one
`int32` code, zero for all search outcomes. `INVALID_INPUT` covers an invalid
literal. `LEARNED_CLAUSES_OVERFLOW`, `LEARNED_LITS_OVERFLOW` and
`WATCH_OVERFLOW` identify storage limits. DLPack layout, allocation and launch
failures raise exceptions during submission.

Pass a DLPack producer so it can order writes onto the solver's default CUDA
stream. Consumers can request a different stream through DLPack. Keep external
writes to the input ordered after the solve. Each export of the same column
shares its storage, so writes through one view are visible through the others.
Compare `session.host_transfer_stats()` snapshots around submission and
export to check provider counters for payloads, launch metadata, metadata
reads and final observations. These counters exclude external framework work.

### Batched assumption cores

Use `GpuMusBatch` with sessions from one `GpuContext`. Repeat a session to try
different hypotheses against the same immutable formula. Each row has its own
search workspace. Preparing the batch retains the formulas and uploads the
row descriptors once. Repeating the search submits all rows in one solver launch.

```python
import pyxlog
import torch

ctx = pyxlog.GpuContext()
first = ctx.sat_session([[1]], num_vars=3)
second = ctx.sat_session([[-2, -3]], num_vars=3)
batch = pyxlog.GpuMusBatch([first, second, first], capacity=3)
literals = torch.tensor([-1, 0, 0, 2, 3, 0, 1, 0, 0], dtype=torch.int32, device="cuda")
lengths = torch.tensor([1, 2, 1], dtype=torch.uint32, device="cuda")
result = batch.extract_mus_device(literals, lengths)
cores = torch.from_dlpack(result.core).view(3, 3)
sizes = torch.from_dlpack(result.core_len).long()
status = torch.from_dlpack(result.status)
proven = (status == result.MINIMAL) | (status == result.TRIMMED_WITHIN_BUDGET)
valid = proven[:, None] & (torch.arange(3, device="cuda") < sizes[:, None])
```

For `B` sessions and capacity `K`, pass full, contiguous vectors of `B * K`
signed literals and `B` lengths. The solver ignores padding beyond each
length. A bad literal or length above `K` fails only its row. A short device
count invalidates the whole batch. A nonzero `max_conflicts` limits each
row separately across all its trials.

The four report fields have `B` entries. The flat core has `B` rows of
`max(1, K)` entries with zero padding. For positive `K`, pass `result.core`
and `result.core_len` directly to a batch of the same shape to use the
returned prefixes as hypotheses. An unproven row has no valid core. A row
of length zero on the next call asks about the base formula alone. For
`K = 0`, supply an empty literal vector and zero lengths.

For both single and batched calls, keep the result while the solver uses
foreign inputs. The result retains their DLPack owners so submission can return
before device reads finish. Dropping the last owner can wait for those reads.
Native XLOG inputs retain their device counts without a host read.

## Direct semantic transitions (`semantic-policy` feature)

When built with `--features semantic-policy`, `pyxlog` exposes
`DirectSemanticSession` — a two-slab GPU runtime backed by CUDA graph segment
capture (`capture_segment`, `launch_segment`, `observe_segment`,
`release_segment`), standalone FP32 `mode == 0` policy backward
(`stage_standalone_policy_rows`, `record_standalone_policy_backward`,
`observe_standalone_policy_rows`), cold task diagnostics
(`observe_cold_task_content`, `export_segment_proposal_diagnostics`), rule
encoding (`encode_rule_insertion`), multi-session frozen context sharing
(`freeze_model_contexts`, `handoff_model_context`, `frozen_member_index`),
GPU-sealed dual retention anchor barriers (`configure_retention_anchor`,
`retention_anchor_state`), opt-in 32 KiB Merkle SHA-256 model contract profiles,
and multi-generation checkpoint save/restore (`save_checkpoint`,
`restore_checkpoint`).

The obsolete legacy yield-loop and custody controller classes
(`SemanticTransitionController`, `SemanticModelEvaluation`,
`SemanticModelEvaluationPending`, `SemanticCompletedModelEvaluation`,
`SemanticEvaluationCohort`, `SemanticCompletedExecutionObservation`) were
removed in v0.12.0; use `DirectSemanticSession` and the immutable
`SemanticCompleted*` / `SemanticMaterial*` value types instead. See the
[Python bindings reference](https://xlog.md/reference/python) for the complete
API surface.
