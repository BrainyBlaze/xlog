# GPU SAT & MaxSAT solving

Solve Boolean satisfiability (CNF) and weighted partial MaxSAT (WCNF) instances on the GPU from the CLI, Python, or Rust — plus GPU-resident joint label assignment.

XLOG solves Boolean satisfiability (SAT) and weighted partial MaxSAT optimization problems directly on NVIDIA GPUs. You give it hard constraints that must hold and weighted soft preferences that you want to satisfy as cheaply as possible, and XLOG returns an optimal Boolean assignment with exact lower and upper bounds.

Two user-facing solver surfaces share XLOG's CUDA substrate:

- **Standalone GPU SAT / MaxSAT (`xlog solve`, `pyxlog.solve_wcnf`, `pyxlog.solve_maxsat`)** — solves DIMACS `.cnf` and `.wcnf` formulas using a GPU conflict-driven clause-learning (CDCL) engine with Wallace-tree pseudo-Boolean binary search and stratified core-guided OLL/RC2 search.
- **Joint constraint carrier (`pyxlog.JointConstraintCarrier`)** — assigns one label per entity under pairwise or multi-role signature masks inside a GPU-resident workspace whose buffers export zero-copy through DLPack.

## Smallest runnable example

This weighted partial MaxSAT instance has one hard clause (`x1 ∨ x2`, meaning at least one variable must be true) and two weighted soft clauses (`¬x1` with weight `5`, `¬x2` with weight `2`). Setting `x1 = false, x2 = true` satisfies the hard clause and pays the cheaper penalty (`2`).

### From the CLI

```bash
cat <<'EOF' > demo.wcnf
h 1 2 0
5 -1 0
2 -2 0
EOF

xlog solve demo.wcnf --output json
```

Pass `-` instead of a filename to read a `.cnf` or `.wcnf` stream from standard input.

### From Python

```python
import pyxlog

res = pyxlog.solve_maxsat(
    {
        "hard": [[1, 2]],
        "soft": [
            {"weight": 5, "lits": [-1]},
            {"weight": 2, "lits": [-2]},
        ],
    },
    device=0,
)
print(res["status"], res["cost"], res["assignment"])
# optimal 2 [False, True]
```

You can also pass raw DIMACS `.cnf` or `.wcnf` text directly to `pyxlog.solve_wcnf(source, device=0)`.

### Confirm it worked

A solved instance returns `status == "optimal"` with matching `lower_bound == upper_bound == cost`:

```json
{
  "assignment": [false, true],
  "conflicts": 0,
  "cost": 2,
  "elapsed_ms": 1,
  "lower_bound": 2,
  "num_vars": 2,
  "sat_calls": 2,
  "status": "optimal",
  "upper_bound": 2
}
```

Four status values are possible:

| Status | Meaning |
|---|---|
| `optimal` | Hard clauses are satisfiable and `assignment` achieves proved minimum `cost` (`lower_bound == upper_bound`). |
| `feasible` | A timeout or conflict budget stopped search early, but a valid hard-feasible `assignment` with `cost <= upper_bound` was found. |
| `unsat` | Hard clauses are unsatisfiable; no valid assignment exists (`assignment` is `null`). |
| `unknown` | Search hit a timeout or conflict budget before proving `unsat` or finding a feasible assignment. |

## When to use this

- Use **`xlog solve` / `pyxlog.solve_wcnf` / `pyxlog.solve_maxsat`** when you have a combinatorial optimization, scheduling, configuration, or rule-repair problem expressed as hard clauses plus weighted soft preferences and want deterministic GPU solving with explicit anytime bounds.
- Use **`pyxlog.JointConstraintCarrier`** when a neural model scores candidate entity labels on CUDA and you want feasibility pruning, top-two decoding, and exact connected-component MAP inference without copying score matrices through host memory.
- Use **XLOG Datalog / probabilistic / epistemic programs** when your problem is expressed as relational rules over tables rather than propositional clauses.

## Supported input formats

`WcnfInstance::from_dimacs_wcnf` (used by both `xlog solve` and `pyxlog.solve_wcnf`) accepts all three standard DIMACS formats automatically:

1. **MSE-2022+ headerless WCNF** — hard clauses prefixed with `h <lits...> 0` and soft clauses prefixed with `<positive-weight> <lits...> 0`.
2. **Classic `p wcnf` DIMACS** — header `p wcnf <vars> <clauses> <top>`, where clauses with weight `>= top` are hard and smaller positive weights are soft.
3. **Plain SAT (`p cnf`)** — header `p cnf <vars> <clauses>`, treated as hard-only satisfiability (`cost = 0` when SAT).

## How it works

<Frame caption="Input CNF/WCNF formulas are weight-normalized and routed automatically between compact Wallace-tree binary-adder search (<= 48 soft goals) and weight-stratified core-guided OLL/RC2 search backed by GPU CDCL assumption solving and UNSAT-core extraction.">
  <img className="block dark:hidden" src="/assets/diagrams/maxsat-oll-rc2-light.svg" alt="GPU SAT and weighted partial MaxSAT architecture: CNF/WCNF input with GCD weight normalization branches at 48 soft goals into Wallace-tree PB search or Stratified OLL/RC2, both invoking a GPU-resident GpuCdclWorkspace (sat_cdcl_solve_assumptions and sat_analyze_final) with epoch-cached CNF reuse." />
  <img className="hidden dark:block" src="/assets/diagrams/maxsat-oll-rc2-dark.svg" alt="GPU SAT and weighted partial MaxSAT architecture: CNF/WCNF input with GCD weight normalization branches at 48 soft goals into Wallace-tree PB search or Stratified OLL/RC2, both invoking a GPU-resident GpuCdclWorkspace (sat_cdcl_solve_assumptions and sat_analyze_final) with epoch-cached CNF reuse." />
</Frame>

1. **Weight normalization and reduction.** Positive soft weights are divided by their greatest common divisor (GCD) to shrink objective bit-widths, and complementary unit soft clauses are reduced before search starts.
2. **Automatic solver routing.**
   - Instances with at most **48 soft goals** encode the weighted objective into a bidirectional Wallace-tree binary-adder pseudo-Boolean (PB) network and restrict CDCL branching strictly to original problem variables while running deterministic anytime binary search over cost.
   - Larger or heavily weighted instances switch automatically to **stratified core-guided OLL / RC2**: the solver reuses an epoch-cached GPU-resident CNF across assumption-solving calls (`sat_cdcl_solve_assumptions`), harvests pairwise-disjoint GPU UNSAT cores (`sat_analyze_final`), trims cores, and adds lazy incremental monotone Totalizer cardinality constraints while tracking the best hard-feasible incumbent.
3. **Fail-closed budgets.** Both `--timeout-ms` (`timeout_ms`) and `--max-conflicts` (`max_conflicts`) are enforced deterministically across calls. An arena limit (`max_learned_clauses`, `max_learned_lits`, `max_proof_u32`) or budget expiry never produces an unverified `optimal` claim.

## Budgets and options

| CLI flag | Python keyword | Default | Effect |
|---|---|---|---|
| `--device <N>` | `device` | `0` | CUDA device ordinal. |
| `--memory-mb <MB>` | `memory_mb` | `1024` | GPU memory budget in MiB. |
| `--timeout-ms <MS>` | `timeout_ms` | unset | Wall-clock timeout in ms checked between GPU CDCL steps. |
| `--max-conflicts <N>` | `max_conflicts` | `0` | Total GPU CDCL conflict budget across all SAT calls (`0` = unlimited). |
| `--max-learned-clauses <N>` | `max_learned_clauses` | `65536` | GPU CDCL learned-clause arena capacity. |
| `--max-learned-lits <N>` | `max_learned_lits` | `524288` | GPU CDCL learned-literal arena capacity. |
| `--max-proof-u32 <N>` | `max_proof_u32` | `2097152` | GPU CDCL proof-trace arena capacity in `u32` words. |

## Joint constraint carrier (GPU label assignment)

When a neural network produces a `(candidates, labels)` score tensor on CUDA and labels must satisfy structural role constraints, use `pyxlog.JointConstraintCarrier` to run feasibility filtering, top-two selection, and exact component MAP inference directly over XLOG-owned GPU buffers:

```python
import pyxlog
import torch
from torch.utils.dlpack import from_dlpack

carrier = pyxlog.JointConstraintCarrier(
    device=0,
    entities=128,
    domain_lanes=4,
    candidates=16,
    labels=8,
    fuel_limit=1_000_000,
    max_arity=2,
)
carrier.register_schema(catalog_sha, pyxlog.SOLVER_ABI_IDENTITY)
carrier.bind_signatures(head_masks, tail_masks)

scores = from_dlpack(carrier.export_buffer("scores"))
scores.copy_(model_logits)  # writes straight into solver VRAM

carrier.solve_label_feasibility(abstain_label=7)
carrier.solve_label_map_top2()
carrier.solve_components_exact()

map_results = from_dlpack(carrier.export_buffer("map_results"))
solve_status = from_dlpack(carrier.export_buffer("solve_status"))
```

Pass `max_arity > 2` and call `bind_role_signatures(role_masks)` for higher-arity role constraints. Always check `solve_status` after `solve_components_exact()` (`2` = exact enumeration, `4` = exact chain DP, `5` = exact branch-and-bound, `3` = fuel refusal) rather than assuming every component reached exact authority. See [Arrow, DLPack, and cuDF interop](/guides/interop#joint-solver-carrier-buffers--writing-into-xlogs-own-allocation) for stream-handoff rules (`note_producer_stream` / `note_consumer_stream`).

## Limits

- `xlog solve`, `pyxlog.solve_wcnf`, and `pyxlog.solve_maxsat` require a CUDA GPU.
- Extremely large formulas that exceed `max_learned_clauses`, `max_learned_lits`, or `memory_mb` stop fail-closed rather than spilling to host memory; increase those limits or `timeout_ms` if search stops with `feasible` or `unknown`.
- `JointConstraintCarrier` owns its exported DLPack allocations; keep the carrier alive while any exported view is in use, and pass a non-default CUDA stream to `note_producer_stream` / `note_consumer_stream`.

## See also

<CardGroup cols={2}>
  <Card title="CLI reference: xlog solve" icon="terminal" href="/reference/cli#xlog-solve">
    Full command-line flags and output schema for `xlog solve`.
  </Card>
  <Card title="Solver services internals" icon="microchip" href="/architecture/solver-services">
    Contributor architecture for `GpuCnf`, `GpuCdclWorkspace`, `GpuMaxSatSolver`, and `JointConstraintCarrier`.
  </Card>
</CardGroup>
