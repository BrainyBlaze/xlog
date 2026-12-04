# Benchmarks

XLOG's benchmarking methodology and results, with a hard line between measured, source-backed numbers and aspirational performance targets.

This page lets you do two things: reproduce XLOG's performance measurements on
your own machine, and tell which of XLOG's published numbers you can trust as
evidence.

Not every number on this page is equal. Some are **measured** — they come from a
real benchmark run, and this page names the harness or the procedure that produced
them so you can rerun it. Others are **targets** — a number a benchmark is *aimed*
at, which no run backs at all. When you quote XLOG's performance, quote the
measured numbers only.

XLOG's Rust query and kernel benchmarks use
[Criterion.rs](https://github.com/bheisler/criterion.rs), a harness that repeats
measurements and reports confidence intervals. Neural training and the paper's
head-to-head comparisons have separate Python runners and protocols; their
measurement regions must not be inferred from Criterion settings.

## When to use this page

Reach for this page when you want to:

- Check what XLOG's real, backed-by-evidence speedups are before you cite them.
- Rerun a benchmark yourself to confirm a number or to check for a regression on
  your own hardware.
- Understand how the numbers were produced, so you can judge whether they apply
  to your workload.

## Measured results

All three rows below carry a measured speedup. They differ in how much of the
underlying run you can inspect. The neural-symbolic cache ablation publishes its
per-run data in this repository at
`examples/neural/results/evidence/cache_ablation_20260218.json`, so you can open
that file and recompute the ratio yourself. The two WCOJ rows are reported from
measured runs whose per-run data is not published, so the way to check those two is
to measure them yourself.

How you reproduce a row differs too. `wcoj_triangle_bench` ships, so the super-hub row
reproduces with one `cargo bench` invocation. No bench target for the
aggregate-fusion route exists in the repository, so that row reproduces as an A/B
against the kill switch that turns fusion off. The last column gives the exact
procedure for each row, and a speedup you measure that way on your own hardware is
the one to trust for your own deployment.

| Result | Speedup | Fixture / setup | Reproduce |
|---|---|---|---|
| WCOJ super-hub | `10.5x` to `33.8x` | Deterministic super-hub triangle fixtures (`crates/xlog-integration/benches/wcoj_triangle_bench.rs`) | Worst-case-optimal join versus binary-join chain on skewed graphs. Run `cargo bench -p xlog-integration --bench wcoj_triangle_bench -- wcoj_triangle/superhub`, then divide the `off` cell's time by the `force` cell's time at the same width and row count (for example `u32-50K-off` over `u32-50K-force`). Needs a CUDA device. |
| Aggregate-fused WCOJ | `6.05x` / `5.37x` | Hub fixtures | count/sum/min/max-by-root fused over a triangle body. No bench target for this route ships in the repository, so time your own such query twice: once normally, and once with `XLOG_DISABLE_WCOJ_GROUPBY_FUSION=1`, which forces the materialize-then-group-by path. |
| Neural-symbolic cache ablation | `2.74x` | `01_minimal` MNIST addition, end-to-end | Circuit caching vs no caching; 95% CI `[2.29, 3.18]`, measured 2026-02-18. Committed evidence: `examples/neural/results/evidence/cache_ablation_20260218.json`. |

A **worst-case-optimal join (WCOJ)** computes multi-way patterns — such as
triangles in a graph — directly, instead of joining two tables at a time and
building a large intermediate result on the way to a small answer. That is why
it can be many times faster on skewed graphs.

**Aggregate fusion** folds a `count`/`sum`/`min`/`max` directly into the join
instead of computing the join first and aggregating after. It has been available
since 0.10.0 and applies automatically to the shapes it covers, so the only way to
see what it saves is to turn it off and compare — which is what the row above asks
you to do.

**Circuit caching** reuses the compiled inference circuit across training steps
instead of rebuilding it each time; the `2.74x` above is the speedup from turning
that reuse on.

<Note>
A WCOJ speedup is not a constant. It moves with the GPU, the fixture size, and the
key width — which is why the super-hub row is a range rather than a single figure.
The numbers above are what XLOG measured on the fixtures named beside them; a
number for any other hardware has to be measured on that hardware.
</Note>

### Neural-symbolic training detail

Two different runs sit behind the neural-symbolic numbers on this page. They used
different settings, so read each number against its own run rather than mixing
them.

**The cache ablation** — the run the `2.74x` comes from — used the `01_minimal`
example (MNIST addition) over 512 training images for 3 epochs, repeated across 3
seeds (7, 42, 123), once with circuit caching on and once off:

| Configuration | Mean wall time | Per-seed wall times |
|---|---|---|
| Caching on | `88.89 s` | 85.02 s, 91.77 s, 89.89 s |
| Caching off | `242.90 s` | 249.88 s, 244.94 s, 233.88 s |

The published `2.74x` is the mean of the three per-seed ratios (`2.94`, `2.67`,
`2.60`), which is why it is not exactly `242.90 / 88.89`. Its 95% confidence
interval is `[2.29, 3.18]`. Evidence:
`examples/neural/results/evidence/cache_ablation_20260218.json`.

**Where the time goes within a run.** A separate timing run — the same
`01_minimal` example over 512 images, but 5 epochs at `batch_size=64`, on
development hardware — records the per-epoch shape:

| Metric | Value | What it measures |
|---|---|---|
| `PTX JIT (cold)` | 0.02 s | Cubin loading |
| `first_epoch_sec` | ~75 s | Epoch 1, which pays the Decision-DNNF compile and verify; warm starts drop to ~0.26 s |
| `steady_epoch_sec_mean` | ~0.25 s | Mean of epochs 2–5, after the circuit is cached; batched evaluation |
| `per_query_ms` | ~1.0 ms | **Steady-state** cost of one query's forward and backward pass — a steady epoch divided by its 256 pairs. Not to be confused with the amortized `per_query_ms` written into the run artifacts, which divides *total* training time by queries × epochs and so carries the cold first epoch. |

These are reported development timings from a separate, uncommitted run, not
fresh measurements of the current checkout. Their per-run evidence is not among
the committed neural artifacts, so they do not qualify the current pipeline.

The first epoch is slow because XLOG compiles the logic program into a
**Decision-DNNF** — a circuit form that makes exact probability counting cheap to
evaluate — and verifies it. Once that circuit is cached, later epochs skip the
compile and run in a fraction of a second.

## Aspirational targets — not measured

<Warning>
The tables in this section are **aspirational targets, not measured results**
(audited 2026-06-10). No run backs them at all. The Criterion harnesses
exist (`crates/xlog-gpu/benches/`, `crates/xlog-prob/benches/`), but their output
is git-ignored and no baseline has been committed. **Do not cite these numbers as
evidence** or state them as achieved. They describe where each benchmark is aimed;
only the numbers under [Measured results](#measured-results) are backed by a run.
</Warning>

### Transitive closure (targets — unmeasured)

Transitive closure repeatedly follows edges until no new reachable pairs appear.

| Configuration | Target | Notes |
|---|---|---|
| 100K random edges | `>1M rows/sec` | Sparse graph |
| 1M random edges | `>5M rows/sec` | Medium graph |
| `K_{500,500}` bipartite | `>10M rows/sec` | Dense output |

### Hash join (targets — unmeasured)

| Configuration | Target | Notes |
|---|---|---|
| 100K × 100K | `>50M rows/sec` | Medium cardinality |
| 1M × 100K | `>100M rows/sec` | Large left relation |
| High selectivity | `>20M rows/sec` | Many output rows |

### Exact inference (targets — unmeasured)

Exact inference computes an exact probability over the compiled circuit, rather
than estimating it by sampling.

| Configuration | Target | Notes |
|---|---|---|
| 20-variable path | `<100ms` | Small circuit |
| 50-variable Bayesian | `<500ms` | Medium complexity |
| With gradients | `<2x base` | Backward-pass overhead |

### Monte Carlo (targets — unmeasured)

Monte Carlo estimates the same probability by drawing many random possible
worlds and averaging, trading exactness for speed on larger problems.

| Configuration | Target | Notes |
|---|---|---|
| 100K samples, 100 vars | `>10M worlds/sec` | Throughput mode |
| 10K samples, 500 vars | `>5M worlds/sec` | Complexity mode |

## Running benchmarks

<Steps>
<Step title="Check prerequisites">

- An NVIDIA GPU supported by the selected kernel artifacts and workload.
  The reported development device was an RTX PRO 3000 Blackwell, `SM120`, 12 GB;
  that is not a minimum-memory guarantee for every training run.
- CUDA Toolkit 12.x or 13.x, with `nvcc` on `PATH`, to compile kernels, and a compatible
  NVIDIA driver. Portable PTX packaging does not by itself prove that every
  kernel or conditional-graph API runs on an older driver.
- Enough GPU memory for the selected fixture, output and workspaces. Record the
  actual budget and peak rather than assuming one universal training minimum.

</Step>
<Step title="Run a suite">

```bash
# Run all benchmarks
cargo bench

# Run a specific suite
cargo bench -p xlog-gpu    # Transitive closure, joins, aggregation
cargo bench -p xlog-prob   # Exact inference, Monte Carlo
cargo bench -p xlog-solve  # SAT solver

# Run one benchmark target, filtered to one Criterion group
cargo bench -p xlog-integration --bench wcoj_triangle_bench -- wcoj_triangle/superhub
```

The WCOJ benchmarks need a CUDA device. Without one they print a `Skipping …: No
CUDA device` line and exit successfully rather than failing, so check for that line
before concluding a run produced nothing.

</Step>
<Step title="Save and compare a baseline">

To catch regressions, save one run as a named baseline and compare later runs
against it:

```bash
cargo bench -- --save-baseline my_baseline
cargo bench -- --baseline my_baseline
```

</Step>
</Steps>

## Reading Criterion output

A benchmark run prints a block like this for each case:

```text
tc_random/edges/100K_edges
                        time:   [12.345 ms 12.456 ms 12.567 ms]
                        thrpt:  [7.9567 Melem/s 8.0283 Melem/s 8.1003 Melem/s]
                 change: [-2.5% -1.2% +0.1%] (p = 0.12 > 0.10)
                        No change in performance detected.
```

| Field | Meaning |
|---|---|
| `time` | Lower bound, estimate, upper bound at 95% CI |
| `thrpt` | Throughput in million elements per second |
| `change` | Comparison against the saved baseline |
| `p` | Statistical significance |

Judge a regression against the selected target's significance/noise configuration
and its recorded baseline. A `+5%` threshold or `p < 0.10` is not a uniform
repository-wide rule.

Two common noise sources can distort a run. GPU thermal throttling inflates
variance, so let the card cool down between runs. And the first sample is slow
because of one-time compilation, which the warm-up phase absorbs.

## Methodology

### Measurement approach

Each benchmark target owns its measurement settings. For example,
`wcoj_triangle_bench` sets Criterion's sample size to 10; it does not set a
repository-wide three-iteration warm-up, significance level or noise threshold.
Record the actual target configuration with a result. Python training runners
and the paper's comparison scripts have their own warm-up and repetition laws.

Throughput is elements per unit time, where "elements" varies by benchmark: input
edges for transitive closure, total input rows for joins, input rows for
aggregation, circuit variables for exact inference, and samples × variables for
Monte Carlo.

### Warm-up and reproducibility

GPU benchmarks warm up so the timed region excludes one-time costs: PTX modules
compile and cache, memory pools initialize, and the CUDA context is established.

The synthetic triangle fixtures use a fixed-seed linear congruential generator,
so the same fixture seed produces the same graph. Other datasets and training
runners have their own source identities and random-state owners; record those
alongside the command rather than assuming this generator applies to all runs.

### The WCOJ triangle harness

`crates/xlog-integration/benches/wcoj_triangle_bench.rs` is the harness behind the
super-hub row above, and the one you run to measure WCOJ for yourself. It compares
the GPU 3-way worst-case-optimal join against the ordinary binary-join chain on
identical fixtures across `u32`, `u64`, and a `Symbol` sanity case.

Each case runs three modes: `Off` (binary join), `Force` (WCOJ always), and
`Adaptive` (the default cardinality cost model). The mode is set explicitly via
`RuntimeConfig`. The harness seeds cardinality statistics to fix each adaptive
cell's intended route: uniform/empty use the binary path, while super-hub uses
WCOJ. This measures those controlled cells, not an unconstrained optimizer choice.

Two guards keep the numbers honest:

- **Same answer.** Before timing, each case asserts that the binary and WCOJ paths
  produce identical row sets.
- **Right path.** During timing, it asserts the dispatch counter advances by
  exactly the iteration count on the WCOJ path and by zero on the binary path. A
  silent fallback anywhere in the hot loop fails the benchmark instead of quietly
  reporting the wrong path's time.

The super-hub fixture — which concentrates roughly half the edges on a single key —
is the one where WCOJ has the most to gain, and it is where the `10.5x` to `33.8x`
range above was measured. It runs at 10K and 50K rows per relation by default; set
`WCOJ_BENCH_FULL=1` to add the 100K and 250K sizes. Criterion names each cell
`<width>-<rows>-<mode>`, for example `u32-50K-off` and `u32-50K-force`, so the ratio
of those two reported times is your local speedup. Nothing about that ratio is
portable: report it with the GPU and the fixture size you ran it on.

## Reference: benchmark environment variables

These variables tune benchmark coverage and route selection. Force and disable
flags diagnose triangle dispatch; the union setting controls input grouping.

| Variable | Description | Default |
|---|---|---|
| `WCOJ_BENCH_FULL` | Run the full WCOJ triangle matrix (adds 100K + 250K row sizes) | `0` |
| `XLOG_USE_WCOJ_TRIANGLE_U32` | Force-on triangle dispatch (bypasses the adaptive cost decision, unless explicitly disabled) | unset |
| `XLOG_DISABLE_WCOJ_TRIANGLE` | Hard kill switch — pins all triangle WCOJ off, beats every other flag | unset |
| `XLOG_UNION_CHUNK_BYTES` | Input-grouping target for same-head multiway union; not a ceiling on live input, accumulator, output or sort-workspace memory | `1073741824` (1 GiB) |

## See also

- [WCOJ tuning](/guides/wcoj-tuning) — when a rule routes through a worst-case-optimal join
- [Architecture overview](/architecture/overview) — system design
- [Roadmap](/architecture/roadmap) — development plans
