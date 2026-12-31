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

A changed WFS batch recomputes both bounds before commit. A rejected
batch preserves the base inputs and the previous WFS snapshot. Use
`apply_relation_delta_debug(updates, check_equivalence=True)` to compare
both query bounds with an independent evaluation.

Catch `pyxlog.ConstraintViolationError` (a `RuntimeError`) to inspect
`exc.violation`. The immutable snapshot describes the first failed
constraint. Its `witness_columns` tuple names up to 16 projected variables in
source order. `witness_count` counts projected rows. `witnesses` is a tuple
containing up to 256 sampled tuples. A ground constraint has one empty
tuple. If `truncated` is true the sample is incomplete and can be empty under
strict transfer controls. Other constraints can still fail after those rows
are addressed. Retry a corrected batch as a whole.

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
`host_transfer_stats()` reports tracked payload transfers separately.
Sessions of one compiled program share a provider. Its counters exclude
copies issued directly through CUDA. Use a device trace for end-to-end
transfer claims.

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
