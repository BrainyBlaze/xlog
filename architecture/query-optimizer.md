# Query Optimizer

The layered optimizer stack behind XLOG plans: lowerer ordering, predicate pushdown, shape-specific selectivity rewrites, and runtime route planning.

<Note>
For contributors — how XLOG's optimizer works internally. This page is dense on
purpose; it explains the planning stack for people who work on XLOG's internals,
not for people writing queries.
</Note>

XLOG does not have one monolithic SQL-style optimizer. Instead it has a layered
planning stack. Each layer preserves Datalog semantics — the meaning of a rule
never changes — while exposing enough structure for the GPU to pick a fast
execution route.

A few internal names recur below. **RIR** is XLOG's relational intermediate
representation: the compiled plan tree the rest of the stack operates on.
**WCOJ** (worst-case-optimal join) is a family of multiway-join routes that
compute patterns like triangles directly, instead of building large intermediate
tables. **Free Join** is a related multiway route. An **SCC** (strongly connected
component) is a group of mutually recursive rules; **stratum order** is the order
in which such groups must run.

The active layers are:

1. lowering-time atom ordering and RIR (compiled plan tree) construction;
2. generic predicate pushdown;
3. statistics-backed rewrites for recognized triangle and 4-cycle shapes;
4. multiway promotion into WCOJ / Free Join candidates;
5. runtime dispatch gates and counters.

## Lowering-Time Planning

`xlog-logic::lower::Lowerer` converts frontend rules into RIR (the compiled plan
tree). It owns the first join-tree shape for ordinary positive atoms. When it
builds scan and join nodes, it uses greedy ordering and planning helpers, and
lifts ground/constant positive body atoms (such as rule-enable gates and action
selectors) to outer left 0-arity `Join(Inner, [], [])` guards before non-ground
joins so inactive rules short-circuit before scanning large relations.

This layer does three more things. Predicate names become relation IDs. Schemas
are inferred. And the stratum order from the dependency analyzer — the required
run order for recursive rule groups — becomes executable SCC order.

## Predicate Pushdown

Predicate pushdown moves a filter as close to the data scan as possible, so rows
are dropped early. `xlog_logic::optimizer::Optimizer` currently applies this as
its one generic transformation. A filter is moved closer to a scan when the
predicate can be evaluated on one side of a join, or safely through a projection.

The optimizer does carry a cost type, a default transfer multiplier, and a
`dp_threshold` configuration field. But broad dynamic-programming join ordering
is **not** the active generic planner. XLOG's generic planner is predicate
pushdown, not a universal SQL-style join optimizer.

## Selectivity Rewrites

A selectivity rewrite reorders the joins inside one recognized query shape when
statistics say a cheaper order exists. Selectivity is how sharply a filter or
join cuts the row count.

The `selectivity_pass` is shape-specific. It recognizes canonical lowered
triangle and 4-cycle bodies. For those, it estimates candidate inner pairings
with `StatsManager::estimate_join_cardinality`. It rewrites only when statistics
make a valid lower-cost pairing available.

Safety floors keep the pass conservative:

- unrecognized shapes are left unchanged;
- missing or zero cardinality entries leave the body unchanged;
- ties keep the existing order;
- recursive SCC bodies (mutually recursive rule groups) stay on the safe default order.

The pass runs after generic optimization and before multiway promotion. So a
rewritten triangle or 4-cycle can still promote into the WCOJ route afterward.

## Multiway Promotion

Multiway promotion marks a join body as a candidate for a multiway route rather
than a chain of binary joins. `promote_multiway` identifies eligible bodies and
emits `RirNode::MultiWayJoin` for runtime dispatch. It coordinates with
statistics, variable-order settings, and shape rules. This lets the runtime later
choose between:

- dedicated WCOJ (worst-case-optimal join) kernels;
- Free Join routes;
- ordinary binary-join fallback.

Promotion is not the same as dispatch. The runtime can still decline a promoted
candidate if a final gate fails.

## Runtime Planning

The executor adds runtime information the compiler cannot know:

- actual relation buffers and row counts;
- relation generations and cache state;
- available device budget;
- CUDA provider capabilities;
- kill switches (runtime flags that force a route off);
- route-specific counters and error-decline counts.

For factorized routes, `wcoj_cost_model` also plans Free Join order. It applies a
factorized-loss veto: a route can decline itself when the known workload would
lose the intended benefit.

During RIR evaluation, the runtime also applies local execution-level fusions that
preserve exact row sets:

- **Fused filter conjunctions & scalar-immediate comparisons** — merges consecutive
  `Filter` nodes and evaluates constant comparisons directly via
  `compare_column_const_mask`.
- **`Semi + Diff -> Anti` join fusion** — rewrites lowered
  `Semi(L, Diff(Project(L, k), R))` negation plans into a single `Anti(L, R)` hash
  join on GPU.
- **Exact arithmetic identity folding** — elides `X + 0`, `X - 0`, `X * 1`, and
  same-type `cast` in `expression.rs`.
- **Canonical col-0 ordering propagation** — preserves strict ascending column-0
  certifications across filters, semi/anti joins, diffs, and prefix-preserving
  projections to skip redundant re-sorting.

## Statistics Layer

`xlog-stats::StatsManager` stores:

- relation cardinality and byte-size estimates;
- column statistics where available;
- join selectivity observations;
- heat used by adaptive indexing decisions.

Stats are advisory. They can improve plan shape, but correctness must never
depend on their precision. When stats are missing, the layer should produce a
conservative no-op or a fallback route.

## Reference: Naming

These are the precise names for each optimizer stage, so counters, logs, and code
line up:

- "predicate pushdown" — the generic optimizer transformation;
- "shape-specific selectivity rewrite" — triangle and 4-cycle pairing;
- "multiway promotion" — RIR conversion into dispatch candidates;
- "runtime dispatch" — actual WCOJ, Free Join, nested-loop, or hash-join execution.

Note: "DP optimizer" is not a current stage. The `dp_threshold` field exists, but
dynamic-programming join ordering is not implemented as the active planner.
