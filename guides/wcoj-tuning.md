# Worst-case-optimal join tuning

When XLOG routes a rule through a worst-case-optimal join, why an eligible rule can still fall back, and the environment variables and config builders that control it.

Some queries — counting triangles, 4-cycles, or small cliques in a large graph —
make an ordinary join build a huge intermediate table before returning a small
answer. XLOG can instead route these shapes through a **worst-case-optimal join
(WCOJ)**: a join that computes the whole pattern at once instead of joining two
relations at a time. This can avoid the large intermediate relations created by
a chain of ordinary two-relation ("binary") joins. Input layouts, workspaces,
and output rows still consume memory; WCOJ does not promise constant peak memory
as a graph or its result grows.

This page is for tuning that routing. It answers three questions:

- **Will my rule use WCOJ?** (which shapes and key types qualify)
- **Why did an eligible rule still fall back to the ordinary join?**
- **Which settings move the decision, and how do I confirm the change?**

For the internal kernel design (a contributor-facing page), see the
[WCOJ architecture guide](/architecture/wcoj).

## When to use this

Reach for this page when you have a triangle, 4-cycle, or clique query over a
large, skewed graph and you want to confirm — or force — that XLOG runs it with
WCOJ. It is also the page to open when a rule you expected to speed up did not,
and you need to find out why.

## How you confirm it worked

Two signals, together, tell you a tuning change did what you wanted:

1. **Dispatch counters** report whether the WCOJ route actually fired for your
   rule, or whether XLOG quietly ran the ordinary binary join instead.
2. **Row-set equality** confirms correctness: the WCOJ route and the ordinary
   join must return the identical set of rows.

Read the dispatch counters by running with `--wcoj --stats`:

```bash
xlog run triangles.xlog --wcoj --stats
```

If a WCOJ kernel fired, the stats output (written to stderr) reports the count per
shape:

```
WCOJ kernels dispatched: triangle 1, 4-cycle 0, groupby-fusion 0, free-join 0, factorized-delta 0 (fallbacks 0, pipeline errors 0)
```

A non-zero `triangle` count means your triangle rule dispatched to WCOJ. If instead
you see

```
WARNING: --wcoj set but no WCOJ kernel dispatched (fallbacks 1, pipeline errors 0); the run fell back to binary joins
```

then none of the routes counted by this CLI summary fired. `fallbacks` counts
ordinary fallback executions; `pipeline errors` counts failures in specialized
pipelines. The two counts are independent.

The summary covers triangle, 4-cycle, aggregate fusion, Free Join, and factorized
delta. It does not include the dedicated clique counters, so this warning alone
cannot diagnose a clique run. Rust callers inspect
`Executor::wcoj_clique5_dispatch_count()` through
`wcoj_clique8_dispatch_count()` for those routes. `--wcoj` sets the triangle and
4-cycle force gates; it does not force clique planning. For JSON statistics, use
`--stats-format json` and inspect the `wcoj` object.

Never trust a speedup you have not proven row-equivalent. When you A/B a tuning
change, compare a forced-on run against a forced-off run and confirm the row sets
match before you believe any timing difference.

## When WCOJ dispatches

<Frame caption="The promoter recognizes eligible join shapes; planning and runtime gates select the multiway route or its ordinary fallback. Both routes must preserve the row set.">
  <img className="block dark:hidden" src="/assets/diagrams/wcoj-dispatch-light.svg" alt="WCOJ dispatch: a promoter recognizes supported join shapes, then planning and runtime gates select GPU multiway execution or an ordinary binary-join route; both must preserve the same rows." />
  <img className="hidden dark:block" src="/assets/diagrams/wcoj-dispatch-dark.svg" alt="WCOJ dispatch: a promoter recognizes supported join shapes, then planning and runtime gates select GPU multiway execution or an ordinary binary-join route; both must preserve the same rows." />
</Frame>

A rule is a candidate for WCOJ only when three things line up. Miss any one and
the rule runs on the ordinary binary plan.

<Steps>
  <Step title="The join body fits a supported relational pattern">
    Dedicated routes require the expected relation scans and key bindings.
    Unsupported computed keys, non-relational subplans, or incompatible projections
    keep that join on its ordinary route. Supported aggregate wrappers have separate
    promotion and fusion paths; aggregation is not a blanket disqualification.
  </Step>
  <Step title="The body matches a supported shape">
    Dedicated multiway routes recognize a triangle `e(X,Y), e(Y,Z), e(X,Z)`,
    a 4-cycle `e(W,X), e(X,Y), e(Y,Z), e(Z,W)`, and cliques with 5 through 8
    nodes (`K5` through `K8`, with every one of the `K*(K-1)/2` possible edges
    present). Other eligible multiway bodies may use Free Join; chains have their
    own dispatcher. Recognition alone does not establish hardware acceptance for
    a particular workload.
  </Step>
  <Step title="The join keys are a supported type">
    WCOJ join keys must be `u32`, `u64`, or `Symbol`, and a single dispatch cannot mix
    width classes — that is, it cannot mix 32-bit and 64-bit keys. (`Symbol` shares
    `u32`'s physical layout.)
  </Step>
</Steps>

## Eligible is not the same as dispatched

This is the point most people miss. A rule can clear every check above and still
run on ordinary binary joins.

Planning and dispatch are separate decisions. First the rule is **promoted** into a
`MultiWayJoin` plan node — the plan step that represents the whole multiway
pattern. Promotion makes the rule **eligible**. A clique planner can select a
planned hash route before execution. Runtime gates, cost decisions, and buffer
validation then determine whether an eligible specialized route is actually
**dispatched** to WCOJ.

Every promoted `MultiWayJoin` carries an embedded fallback: the post-optimizer binary
plan that would have run without promotion. When the dispatcher declines WCOJ,
the executor runs that embedded fallback instead.

Common reasons the dispatcher declines an eligible rule:

- The cost model, given the available statistics, predicts the binary plan wins.
- Statistics are missing or too thin for the cost model to justify WCOJ.
- The best available join order would have to start from a bad prefix — one that
  materializes a larger intermediate than the binary plan — so the planner
  declines rather than dispatch the loss.
- A kill switch (a hard off switch) or a force-off setting is active (see below).
- Runtime validation fails — missing relation buffers, mixed width classes, or a
  projection that does not match the certified shape.
- For a `K`-clique, the statistics are incomplete or a hash-join route is predicted
  to win. This is a *planned* hash route, not a missed recognition.

<Warning>
An ordinary fallback executes the embedded post-optimizer plan and must preserve
the row set. Specialized pipeline errors are counted separately; with
`XLOG_WCOJ_STRICT=1` they propagate as errors. A correct answer from a fallback
does not demonstrate specialized dispatch or satisfy a strict residency contract.
</Warning>

## Environment-variable controls

Environment variables are process-global: set them once at process startup. In
tests, prefer the per-runtime builders below so one test's setting does not bleed
into another. Boolean gates accept `1`/`true`/`yes`/`on` and
`0`/`false`/`no`/`off`, ignoring case and surrounding whitespace. An unset
variable uses its default; a present empty, unknown, or non-Unicode value returns
`XlogError::Configuration` when that gate is read.

| Variable | Values | Controls | Effect |
|---|---|---|---|
| `XLOG_USE_WCOJ_TRIANGLE_U32` | strict boolean | Triangle force gate | True bypasses the adaptive cost decision; false leaves adaptive routing available. |
| `XLOG_DISABLE_WCOJ_TRIANGLE` | strict boolean | Triangle kill switch | The effective disable value stops triangle dispatch before force and adaptive are considered. |
| `XLOG_USE_WCOJ_4CYCLE` | strict boolean | 4-cycle force gate | True bypasses the cost decision for a recognized 4-cycle; false leaves the adaptive gate available. |
| `XLOG_USE_WCOJ_4CYCLE_ADAPTIVE` | strict boolean | 4-cycle adaptive opt-in | Lets the cost model decide 4-cycle dispatch. Off by default. |
| `XLOG_DISABLE_WCOJ_4CYCLE` | strict boolean | 4-cycle kill switch | The effective disable value stops 4-cycle dispatch before force and adaptive. |
| `XLOG_WCOJ_COST_MODEL` | `cardinality`, `skew`, `skewclassifier` | Runtime cost model | Trimmed, case-insensitive values select the model. Any other present Unicode value, including empty text, selects `SkewClassifier`; unset or non-Unicode selects `Cardinality`. Explicit runtime config takes precedence. |
| `XLOG_WCOJ_BLOCK_WORK_UNIT` | integer `1..8192` | Block-slice work unit | Default `1024`. Malformed, empty, negative, or out-of-range Unicode values warn and use the default. Unset/non-Unicode uses the default without this warning. |

<Note>
Triangle adaptive dispatch is configured by
`with_wcoj_triangle_dispatch_adaptive(...)` and defaults on; it has no environment
counterpart. The triangle hard-disable builder also has the environment counterpart
listed above.
</Note>

Each explicit `RuntimeConfig` field takes precedence over its matching environment
variable. After resolving that field, the dispatcher checks disable first, force
second, and adaptive last. `with_wcoj_triangle_dispatch(Some(false))` stops triangle
dispatch, even if adaptive is enabled; setting the force environment variable to
`false` alone does not. The same distinction applies to 4-cycles. An explicit
disable value of `Some(false)` overrides a true disable environment variable.

## Factorized execution controls

<Note>
The three variables below govern **factorized execution** — an extension that computes
larger join and aggregate patterns without expanding them into full intermediate tables.
It covers three features: GPU Free Join (a WCOJ-style engine for general multiway
bodies), factorized recursive deltas (compact incremental updates during recursion),
and aggregate-fused WCOJ (combining a count/sum/min/max with the join in one pass).

These features and controls have been available since 0.10.0. See the
[factorized execution guide](/architecture/factorized-execution) for details.
</Note>

| Variable | Values | Gates | Effect |
|---|---|---|---|
| `XLOG_DISABLE_FREE_JOIN` | strict boolean | GPU Free Join | Disables the generalized Free Join route; other eligible specialized routes remain separate. |
| `XLOG_DISABLE_WCOJ_GROUPBY_FUSION` | strict boolean | Aggregate-fused WCOJ | Disables aggregate-fused dispatch so ordinary materialization and grouping remain available. |
| `XLOG_DISABLE_FACTORIZED_DELTA` | strict boolean | Factorized recursive deltas | Disables factorized recursive updates, leaving the ordinary join/difference path available. |
| `XLOG_FACTORIZED_DELTA_MAX_DOMAIN` | unsigned integer | Factorized recursive deltas | Dense-domain cap, default `16384`, clamped at `65536`; malformed values use the default. A larger domain may use the sparse or ordinary route. |

## Per-runtime and compile-time builders

When one process needs different WCOJ behavior for different executors — or you want to
avoid process-global environment variables in tests — configure `RuntimeConfig` and
attach it to the executor. Forcing triangle WCOJ, as below, is the usual first step in
an A/B row-set comparison:

```rust
use std::sync::Arc;
use xlog_core::{CostModelKind, RuntimeConfig};
use xlog_runtime::Executor;

// Production default: triangle adaptive on, 4-cycle adaptive off, Cardinality model.
let default_runtime = RuntimeConfig::default();

// Force triangle WCOJ for an A/B row-set comparison.
let force_triangle = RuntimeConfig::default().with_wcoj_triangle_dispatch(Some(true));

// Runtime-local triangle hard stop. Beats force and adaptive.
let triangle_off = RuntimeConfig::default().with_wcoj_triangle_dispatch_disabled(Some(true));

// Enable 4-cycle adaptive routing, or pick the runtime cost model explicitly.
let adaptive_4cycle = RuntimeConfig::default().with_wcoj_4cycle_dispatch_adaptive(Some(true));
let conservative = RuntimeConfig::default().with_wcoj_cost_model(Some(CostModelKind::SkewClassifier));

let config = RuntimeConfig::default().with_wcoj_triangle_dispatch(Some(true));
let mut executor = Executor::new_with_config(Arc::clone(&provider), config);
```

`RuntimeConfig` decides whether a recognized shape dispatches at runtime.
`CompilerConfig` is a separate setting: it decides whether the compiler emits a
non-default **variable ordering** for triangle and 4-cycle plans — the order in which
the join binds its variables, which fixes the "leader" relation the join starts from.

The default preserves the baseline leader order. Enable a heat-aware ordering (one that
prefers relations the workload touches most) only when statistics are meaningful:

```rust
use xlog_logic::compiler_config::{CompilerConfig, WcojVarOrderingKind};

let config = CompilerConfig {
    wcoj_variable_ordering: WcojVarOrderingKind::HeatAware,
    wcoj_var_ordering_threshold: 0.5,
};

let plan =
    compiler.compile_with_config_and_stats_snapshot(source, &config, Some(&stats_snapshot))?;
```

`wcoj_var_ordering_threshold` is a ratio gate. The model rotates the leader only when
`candidate_score / default_leader_score` is at or below the threshold. The default is
`0.5`; smaller values demand a clearer win before rotating. Values outside the interval
`(0.0, 1.0]`, plus `NaN` and infinity, clamp back to the default.

## Choosing a cost model

There are two independent cost-model layers. One picks whether to use WCOJ at all; the
other picks the join order once you do.

**Runtime dispatch** picks whether an eligible shape dispatches:

- `CostModelKind::Cardinality` is the default. Use it when relation cardinalities and
  observed selectivity are populated, or when you just want the production route.
- `CostModelKind::SkewClassifier` is the conservative opt-out: its current triangle
  and 4-cycle adaptive decisions both return false, rather than applying a histogram
  classifier. Force gates are separate. Use it to prove fallback behavior or to
  bisect a suspected dispatch regression.

**Compile-time variable ordering** picks the join leader:

- `WcojVarOrderingKind::Disabled` (default) keeps bit-identical leader order to the
  original slices.
- `LeaderCardinality` picks the smallest relation as leader when the threshold gate
  shows a clear win — the simplest useful model.
- `HeatAware` combines cardinality, relation heat (how often a relation is touched),
  and observed selectivity. Use it for skewed graphs or repeated workloads where the
  `StatsManager` (XLOG's runtime statistics tracker) has enough evidence to identify
  hot relations.

| Situation | Runtime model | Compiler ordering |
|---|---|---|
| First run, little statistics | `Cardinality` (or force only for experiments) | `Disabled` |
| Stable batch with seeded cardinalities | `Cardinality` | `LeaderCardinality` |
| Repeated skewed workload with heat evidence | `Cardinality` | `HeatAware` |
| Debugging fallback or bisecting | `SkewClassifier` or explicit force-off | `Disabled` |
| `K`-clique with incomplete statistics | Planned hash is expected | Seed complete statistics first |

## Tuning workflow

Tune one knob at a time, and for each change record both the dispatch counters and
row-set equality. Never trust a speedup you have not proven row-equivalent.

- **`wcoj_var_ordering_threshold`** — lower it (for example `0.25`) when leader rotation
  is too eager and layout overhead dominates; raise it toward `0.75` only after row
  parity is stable and profiling shows the default leader is repeatedly expensive.
- **`XLOG_WCOJ_BLOCK_WORK_UNIT`** — lower it for severe leader-key skew where a few keys
  dominate work; raise it for uniform inputs where launch overhead dominates. Stay within
  `1..8192`. This knob must not change row sets.
- **Force gates** — use them to prove the WCOJ route produces the same rows, not as a
  permanent substitute for a cost model. Leave them on only for a fixed, benchmarked
  workload.

## Debug checklist

When WCOJ did not run:

1. Check the shape — is it a triangle, 4-cycle, `K5`–`K8` clique, or eligible chain/general multiway body?
2. Check the key types — are they `u32`, `u64`, or `Symbol`?
3. Check env and config — did you force off or disable the route?
4. Check statistics — does the cost model have enough cardinality and selectivity?
5. Check counters — did the route fire but emit zero rows?
6. Check fallback parity — does forced-off output match the expected rows?

When WCOJ ran but was slower:

1. Confirm the input is large enough to amortize layout and launch overhead.
2. Try `LeaderCardinality` or `HeatAware`, but only with meaningful statistics.
3. Tune `XLOG_WCOJ_BLOCK_WORK_UNIT` in one direction at a time.
4. For 4-cycle, verify adaptive mode was intentionally enabled.
5. For `K`-clique, inspect its selected variable order, layout cost, and output size;
   a planned hash route bypasses dedicated clique dispatch, and `--wcoj` does not override it.

When rows differ, stop tuning and treat it as a correctness bug: capture the forced-off
fallback rows and the forced WCOJ rows, record the plan shape and projection, and do not
resume tuning until parity is restored.

<Card title="Factorized execution" icon="layer-group" href="/architecture/factorized-execution">
  GPU Free Join, factorized recursive deltas, and aggregate-fused WCOJ — the
  routes available since 0.10.0 that extend WCOJ beyond the certified shapes.
</Card>
