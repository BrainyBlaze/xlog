# CLI reference

Every xlog subcommand and flag, with input and output formats, environment variables, and exit codes.

The `xlog` binary runs, solves, inspects, and watches XLOG programs and constraint
instances. It has eight subcommands: `run` and `prob` execute programs; `solve` solves
DIMACS CNF and weighted partial MaxSAT (`.wcnf`) instances on the GPU; `explain`,
`repl`, and `watch` support development; `manifest` inventories resolved sources;
`extract` exports their selected program. An unsupported subcommand fails explicitly
rather than falling back to another mode.

<Note>
Host-readable output from `xlog prob` requires the CLI to be built with the `host-io`
feature. Without it, `xlog prob` fails closed — it stops with a message telling you to
rebuild, rather than silently continuing. This keeps code paths that are meant to stay
on the GPU from accidentally copying results back to the host (CPU) machine.
</Note>

## Installation

```bash
cargo install xlog-cli --features host-io
```

This requires Rust, Cargo, the CUDA Toolkit 12.x or 13.x, and `nvcc` at install time. The
installed binary embeds portable PTX for every runtime kernel. (PTX is NVIDIA's
portable GPU assembly; it is compiled to your specific device when a kernel is loaded.)
Because the PTX is embedded, the binary needs no separate `kernels/` directory next to
it. If `XLOG_CUBIN_DIR` or a binary-adjacent `kernels/` directory is present, xlog
prefers those pre-built artifacts before falling back to the embedded PTX.

To build from a workspace checkout instead:

```bash
cargo build --release -p xlog-cli --features host-io
# binary at target/release/xlog
```

## xlog run

Execute a deterministic program — one with a single definite answer, no probabilities.

```bash
xlog run [OPTIONS] <FILE>
```

In the table below, an *EDB relation* is an input table of facts the program reads (as
opposed to facts it derives). An *Arrow IPC file* is a file in Apache Arrow's columnar
format, used to exchange tables between tools.

| Option | Description | Default |
|---|---|---|
| `--input <REL>=<PATH>` | Load an Arrow IPC file as an EDB relation. Repeatable. | — |
| `--output <FORMAT>` | `pretty`, `csv`, `arrow`, or `json`. | `pretty` |
| `--materialize-relation <NAME>` | Include a completed runtime relation in JSON output. Repeatable; requires `--output json`. | — |
| `--output-dir <DIR>` | Directory for Arrow output files (with `--output arrow`). | — |
| `--device <N>` | CUDA device index. | `0` |
| `--memory-mb <MB>` | GPU memory budget in mebibytes. | `1024` |
| `--stats` | Emit per-stratum timing and memory statistics to stderr, followed by a `WCOJ dispatch:` line carrying the triangle, 4-cycle, group-by-fusion, Free Join, and factorized-delta dispatch counts, the number of fallbacks actually executed, and the separate pipeline-error count. Successful chain dispatches also produce a `chain fallback equivalents:` line with the number of scan and filter operations in the equivalent embedded fallback. Under `--stats-format json`, `peak_memory_mb` remains an integer formed by flooring the provider-lifetime manager reservation high-water in bytes to whole MiB; it is not physical/NVML usage and excludes direct allocations that bypass the manager. The dispatch counts appear in a `wcoj` object. `error_decline` counts pipeline errors only; `fallback` contains `total` plus route-level `chain`, `dedicated_multiway`, `free_join`, `planned_hash`, `factorized_delta`, and `groupby_fusion` counts recorded where the ordinary path actually runs. The logical work avoided by successful chain dispatches remains in `chain_fallback_scan_equivalents` and `chain_fallback_filter_equivalents`. | off |
| `--stats-format <FORMAT>` | `human` or `json` (written to stderr). | `human` |
| `--module-path <DIR[:DIR...]>` | Extra module search paths. | — |
| `--epistemic-plan-json <PATH>` | Write the compiled epistemic execution plan as JSON. The plan describes how the program reasons about what it knows and does not know. | — |
| `--wcoj` | Turn on the worst-case-optimal join routes (triangle and 4-cycle) for eligible multiway rules. A worst-case-optimal join computes a multi-way graph pattern — a triangle, a 4-cycle — in one step instead of joining two relations at a time, so it never builds the large intermediate table a binary-join chain would on a skewed cyclic query. Combine with `--stats` to confirm a route actually fired. | off |
| `--max-iterations <N>` | Fail-closed cap on fixpoint iterations in any recursive SCC or iterative epistemic refinement loop. | — |
| `--max-tuples-per-relation <N>` | Fail-closed cap on materialized tuples in any single relation or intermediate operator output (`CapacityExceeded`). | — |
| `--max-total-tuples <N>` | Fail-closed cap on total materialized tuples across all live non-scratch relations in the runtime store (`CapacityExceeded`). | — |
| `--max-eval-ms <MS>` | Fail-closed host wall-clock evaluation timeout in milliseconds, checked on host operator, stratum, and fixpoint boundaries (`Timeout`). | — |

The operations in `strata[*].ops` describe work that actually executed, including physical scan and filter counts. The chain fallback-equivalent counters are logical comparison metadata: they increase only when the specialized chain join and its projection both succeed, and they are not added to `strata[*].ops`. For resident-graph runs, the `resident_graph` object exposes `device_scan_invocations` and `device_filter_invocations` as physical GPU work. Its `semantic_scan_invocations` and `semantic_filter_invocations` describe the selected dependency-closed logical plan, including successful chain fallback equivalents and excluding recursive variants whose input delta was empty. They are not counts for unreachable rules in the full authored plan; resident `strata[*].ops` continues to use the physical device counts.

```bash
xlog run examples/xlog/00-basics/01_tc_reachability.xlog
xlog run --input edge=graph.arrow program.xlog
xlog run --output arrow --output-dir ./results program.xlog
xlog run --device 1 --memory-mb 2048 --stats program.xlog
xlog run --max-iterations 100 --max-tuples-per-relation 500000 --max-eval-ms 5000 program.xlog
xlog run triangles.xlog --wcoj --stats
```

**Confirming `--wcoj`.** The flag only opens the route; whether a kernel fires
depends on the rule shape. With `--wcoj` set, xlog prints
`WCOJ dispatch gates set (triangle + 4-cycle); run with --stats to confirm a kernel fired`
on stderr as it starts. If you also pass `--stats` and at least one route fired,
it then prints a `WCOJ kernels dispatched: ...` line with the per-route counts.
If nothing fired, it prints instead:

```text
WARNING: --wcoj set but no WCOJ kernel dispatched (fallbacks <n>, pipeline errors <m>); the run fell back to binary joins
```

`<n>` counts ordinary fallback executions; `<m>` counts pipeline errors. A
fallback can run without an error. Both lines carry these counts; only the
`dispatched` line means a specialized kernel fired. In JSON statistics, inspect
`wcoj.triangle_dispatch` and `wcoj.four_cycle_dispatch` for the individual routes.

The answer is the same either way — only the execution route differs.

With `--output json`, stdout contains one `xlog.deterministic-run.v1` object.
`queries` contains each query's relation name, projected column names, scalar
types, and rows. `materialized_relations` contains the requested stored relations,
deduplicated and ordered by name. An absent requested relation is an error.
Floating-point NaNs and infinities cannot be encoded in this JSON output and
cause an error. `--output-dir` cannot be combined with JSON.

JSON rows are copied to the host after evaluation completes; the payload labels
this as `materialization_transfer: "post_fixpoint_d2h"`. This output operation
does not establish that the preceding evaluation met a strict residency contract.

## xlog prob

Execute a probabilistic program — one whose facts carry probabilities, so answers come
back with a probability rather than a plain yes/no.

```bash
xlog prob [OPTIONS] <SOURCE>
```

| Option | Description | Default |
|---|---|---|
| `--prob-engine <ENGINE>` | `exact_ddnnf` or `mc`. | resolved from the entry file's `#pragma prob_engine` |
| `--samples <N>` | Monte Carlo sample count (`mc` only). | from the entry file's `#pragma prob_samples` |
| `--seed <N>` | Random seed (`mc` only). | from the entry file's `#pragma prob_seed` |
| `--confidence <LEVEL>` | Confidence level for MC intervals. | `0.95` |
| `--prob-method <METHOD>` | `rejection` or `evidence_clamping` (`mc` only). | from the entry file's directives |
| `--prob-max-nonmonotone-iterations <N>` | Cap on non-monotone iterations — passes where adding facts can retract earlier conclusions (from negation) and so may not settle on their own. Alias: `--max-nonmonotone-iterations`. | `1024` |
| `--allow-cpu-oracle` | Permit the labeled CPU oracle when the GPU-resident MC engine rejects a program. Fail-closed when unset. | off |
| `--output <FORMAT>` | `pretty`, `csv`, `arrow`, or `json`. | `pretty` |
| `--output-dir <DIR>` | Directory for Arrow output files. | — |
| `--device <N>` | CUDA device index. | `0` |
| `--memory-mb <MB>` | GPU memory budget in mebibytes. | `1024` |
| `--module-path <DIR[:DIR...]>` | Extra module search paths. | — |

`xlog prob` loads the entry file from the exact path supplied, then resolves its
direct and transitive `use` imports before compiling either engine. Imported module
paths resolve to `.xlog` files. Public deterministic facts and rules from resolved
modules participate in probabilistic derivations; a missing module is an error.

Program-level probabilistic constructs are entry-file-scoped. An imported module
that contains probabilistic facts, annotated disjunctions, evidence, integrity
constraints, neural predicate declarations, or learnable rule templates is rejected
with `error[E0405]`. An exported rule or function that depends on a private item, or
on an item omitted by a selective import, is rejected with `error[E0406]`. Put the
program-level constructs in the entry file and include every public dependency in a
selective import. See [Modules](/language-guide/modules) for the full import contract.

<Note>
Pragmas apply only when declared in the entry file. If an imported module declares a
`#pragma`, `xlog run`, `xlog prob`, and `xlog explain` print `warning[W0510]` on
stderr naming the module and the dropped directive once per source file, then ignore
the pragma; the exit code is unaffected. See
[Pragmas](/language-guide/pragmas#pragmas-apply-only-in-the-entry-file).
</Note>

Two engines compute the probabilities. The exact engine (`exact_ddnnf`) compiles the
program to a compact Boolean form that lets it count probabilities exactly. The Monte
Carlo engine (`mc`) estimates them instead by running many random samples. The two do
not share sampling options — `--samples` and `--seed` apply only to `mc`.

<Warning>
The production Monte Carlo engine runs entirely on the GPU and rejects programs it
cannot run on the device (for example, ones using negation or aggregates), rather than
silently degrading. Passing `--allow-cpu-oracle` lets a rejected program fall back to a
labeled CPU oracle — a reference implementation that runs on the CPU. Its result is
tagged `mc_engine: "cpu-oracle"` and is never treated as GPU-native evidence. Without
the flag, a rejected program fails.
</Warning>

```bash
xlog prob examples/prob/01-wet-conditioning.xlog --prob-engine exact_ddnnf
xlog prob program.xlog --prob-engine mc --samples 10000 --seed 42
xlog prob program.xlog --prob-engine mc --confidence 0.99 --output json
```

## xlog solve

Solve a standalone Boolean satisfiability (DIMACS `.cnf`) or weighted partial MaxSAT
(`.wcnf`, classic `p wcnf` and MaxSAT Evaluation `h` / integer-weight soft lines)
instance on the GPU through `xlog-solve`'s `GpuMaxSatSolver`. Small weighted goals use
a Wallace-tree binary-adder pseudo-Boolean encoding with binary search over objective
cost; larger goals automatically run stratified core-guided OLL/RC2 search backed by
GPU `sat_cdcl_solve_assumptions` and `sat_analyze_final` UNSAT-core extraction.

```bash
xlog solve [OPTIONS] <FILE|->
```

Pass `-` as the path to read the instance from standard input.

| Option | Description | Default |
|---|---|---|
| `--device <N>` | CUDA device index. | `0` |
| `--memory-mb <MB>` | GPU memory budget in mebibytes. | `1024` |
| `--timeout-ms <MS>` | Optional host wall-clock timeout in milliseconds checked between GPU CDCL steps. | — |
| `--max-conflicts <N>` | Total GPU CDCL conflict budget across all SAT calls (`0` = unlimited). | `0` |
| `--max-learned-clauses <N>` | GPU CDCL learned-clause arena capacity. | `65536` |
| `--max-learned-lits <N>` | GPU CDCL learned-literal arena capacity. | `524288` |
| `--max-proof-u32 <N>` | GPU CDCL resolution-proof arena capacity (in `u32` words). | `2097152` |
| `--output <FORMAT>` | `pretty` or `json`. | `pretty` |

Minimal runnable example (`demo.wcnf` with one hard clause `x1 v x2` and two weighted
soft clauses):

```bash
cat <<'EOF' > demo.wcnf
h 1 2 0
5 -1 0
2 -2 0
EOF
xlog solve demo.wcnf --output json
```

Expected output (`status` is one of `optimal`, `feasible`, `unsat`, or `unknown` when a
timeout or conflict budget stops search before optimality is proved):

```json
{
  "assignment": [
    false,
    true
  ],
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

## xlog explain

Inspect how a source file compiles, and see its diagnostics, without running it on the
GPU.

Explain resolves imports and completes execution normalization before it runs
stratification, rewrite, compiler, optimizer, WCOJ, aggregate, epistemic, or
generated-row analysis. Source provenance and proof traces remain source-formatted.

```bash
xlog explain [OPTIONS] <SOURCE>
```

| Option | Description | Default |
|---|---|---|
| `--format <FORMAT>` | `text`, `json`, or `dot`. | `text` |
| `--module-path <DIR[:DIR...]>` | Extra module search paths. | — |

`text` prints compact sections for the following, in order:

- **parse and AST summaries** — statement-cache statistics and source-program counts;
- **stratification** — status and number of evaluation layers;
- **RIR compilation** — relational intermediate representation status and strongly connected component count;
- **optimizer** — status and estimated peak memory;
- **WCOJ reporting** — whether worst-case-optimal join reporting was available for the compiled program;
- **epistemic lowering** — status of the epistemic intermediate form, GPU plan, and executable plan;
- **magic-set rewrites** — status, adorned predicates, generated predicates, and decline reasons;
- **aggregate lifting** — status and per-aggregate input summary when present;
- **rule provenance** — stable rule identifiers, source or generated origin, and support relations;
- **proof traces** — source rules, facts, and rejected alternatives associated with each query;
- **generated-rule diagnostics** — whether per-row acceptance diagnostics are
  available and how many generated rules they cover.

`json` emits full `rule_provenance`, `proof_traces`, and `generated_rule_diagnostics`
arrays. The generated-rule array has sibling `generated_rule_diagnostics_status` and
`generated_rule_diagnostics_reason` fields. When execution normalization fails,
analyses that require normalized input report `not_available` with the normalization
error as their reason; their result collections remain empty. For schema compatibility,
the magic-set section represents the same condition as `declined` and carries the
normalization error in `declined_reasons`. `dot` prints a magic-set summary graph
with rewrite status, generated/adorned predicates, and decline reasons when the
rewrite was not attempted.

```bash
xlog explain program.xlog
xlog explain --format json program.xlog
```

For the shared generated-rule diagnostics model, see [Diagnostics and provenance](/guides/diagnostics).

## xlog extract

Export a resolved program as JSON when you need to inspect its rules, declarations,
dependencies, and every authored provider. Import selection is the same selection
used by compilation. The command does not execute the program or certify that all
extracted constructs can compile for a particular runtime.

```bash
xlog extract --source-root . examples/xlog/00-basics/01_tc_reachability.xlog > program.json
```

The output has `schema_version: "xlog.resolved-program-extraction.v4"` and four
data fields:

| Field | Meaning |
|---|---|
| `source_manifest` | Complete resolved source inventory, retaining `xlog.resolved-program-manifest.v1`, exact source hashes, object spans, and import selections. |
| `source_object_dispositions` | Exactly one row for each manifest source object, ordered by manifest module and authored object order. |
| `executable_program` | Selected native declarations, rules, constraints, queries, probabilistic and neural constructs, dependencies, and strongly connected components. Function parameters carry `type_reference` and results carry `return_type`, each describing a scalar or a tensor with explicit element representation and dimensions; numerical bodies retain their operations and shared parameter indices alongside ordinary function bodies. |
| `native_values` | Contextual scalar encodings and compiler-stage diagnostics, with `schema_version: "xlog.contextual-values.v1"`. |

`--source-root <DIR>` is required. Every resolved source must be inside this
directory; paths in the output are relative to it. `--module-path <DIR[:DIR...]>`
adds colon-separated module search paths. `xlog manifest` accepts the same arguments
and emits only the source inventory as JSON. Source-loading, resolution, extraction,
and serialization failures are command errors.

### Authored provider ownership

Each disposition row identifies `module_id` and `source_object_id`. Its
`disposition` explains what happened under the import selections of
`source_manifest.entry_module_id`:

| Disposition | Meaning and additional fields |
|---|---|
| `admitted` | The object was retained. `executable_source_object_id` is its own source-object ID. |
| `coalesced` | The selected object was merged into an existing object. `executable_source_object_id` identifies the retained owner's source object; `equivalence` describes the comparison. No extra executable clause is added. |
| `private` | An imported private declaration, function, or clause was excluded. |
| `unselected` | Every actual import selection of this source omitted the public object. |
| `not_merged` | The construct does not merge from an imported module, such as its query, probabilistic query, or pragma. |
| `resolution` | An import declaration was consumed by module resolution. |
| `configuration` | An entrypoint pragma was retained as compilation configuration. |

For `coalesced` rows, `equivalence: "ast_equal"` means complete native parsed
objects compared equal. `equivalence: "native_schema"` means the parsed
declarations differ, but module validation established equal normalized schemas.
For example, a predicate column using a domain alias can have the same native
schema as a column using that alias's scalar type. A name match alone does not
establish equivalence. Neither value claims that distinct source objects have
the same identity or that differently written constants compare equal at runtime.

When two imported modules both contain `shared(same).`, extraction retains the
actual first rule owner and links the other provider to it. Private clauses stay
excluded. Repeated imports and source aliases produce one effective disposition
per authored object: a later omission cannot erase an earlier admission. Entry
clauses retain the compiler's existing behavior, including repeated clauses.

Provider mappings apply only to the stated entrypoint. The same source object
can be selected by one entrypoint and omitted by another. Domain aliases merge
even with selective imports. Private objects are retained when their own module
is the entrypoint. To list all providers of a retained declaration or clause,
collect the `admitted` and `coalesced` rows targeting its source-object ID.
The executable object's owner fields and relation declaration IDs continue to
identify retained objects.

### Relation graph coverage

Every emitted relation belongs to one strongly connected component (SCC), a group
of relations connected by recursive dependencies. This includes isolated
declarations and relations used only by constraints, queries, probabilistic
constructs, evidence, or neural declarations. Registering an isolated relation
adds no dependency edge and no executable rule.

Each relation's `scc_id`, `stratum`, and `non_monotone` agree with its SCC record.
A stratum is an evaluation layer; isolated relations have stratum zero. Components
containing a cycle through negation, aggregation, or epistemic literals are marked
`non_monotone` and have no stratum. Positive, negative, aggregate, and epistemic
rule dependencies keep their native meanings. SCC IDs are local to one extraction
and may change when its relation universe changes.

Extraction preserves authored constructs before runtime lowering. For example,
learnable templates with non-positive bodies remain visible in the export, while
compilation still rejects them: supported learnable templates require exactly two
positive atoms and variable-only heads. Their graph follows the native conservative
template analysis; extraction is not evidence that an unsupported template ran.
Use `xlog explain --format json` to inspect compilation and check `rir.status`
and its reason as well as the process exit status.

### Contextual scalar values

Use contextual values to compare literals under their column types while keeping
their original spelling and source ownership. Save this as `values.xlog`:

```prolog
pred label(symbol).
label(example).
label("example").
```

Run `xlog extract --source-root . values.xlog`. The two retained occurrences have
different `authored_term` values and the same constant `value`:
`{"kind":"symbol","value":"example"}`. Check the stage statuses before treating
the complete program as compilable.

`native_values.entry_module_id` binds the report to the selected program. Its
`normalization`, `frontend`, `schema_validation`, and `ordinary_rir` fields each
have a `status` of `accepted`, `rejected`, or `unavailable`; the latter two include
a `reason`. Normalization expands functions and term/list syntax. Frontend
preparation handles queries, constraints, and safety checks. Schema validation
checks native column and variable types. `ordinary_rir` includes
stratification and construction of the unoptimized relational intermediate plan.
It does not certify optimizer, epistemic execution, probabilistic evaluation, or
device support. A failed stage leaves later dependent stages unavailable.

Each `occurrences` row has a `source_object_id`, the retained
`executable_source_object_id`, `ownership`, and a structured `path`. Paths identify
a head term, body atom term, comparison operand, standalone atom term, or annotated
disjunction choice term; all ordinals are zero-based. `ownership: "authored"`
reads each admitted or coalesced provider's original AST. `ownership: "retained"`
reads the selected merged AST. Private, unselected, and non-merged objects remain
in the source inventory and dispositions without receiving a selected-program
value context. `authored_term` always preserves the original term structure.

For a relation column, `context` gives its relation ID, column index, selected
`type_reference`, and the provider's own `authored_type_reference` when that
provider declares it. The latter is null when the provider has no declaration;
it never borrows another provider's nominal domain. Nominal references remain
distinct even when their native scalar types are compatible. `column_name` and
`authored_column_name` likewise retain the optional declared column names.
Comparison contexts
identify the peer variable, when present. `scalar_type` gives the native storage
scalar when it can be established.

`scope` is `declared_scalar_carrier`, `inferred_scalar_carrier`,
`comparison_operand`, or `unavailable`. These are local carrier encodings of
authored terms, not mappings to generated or optimized occurrences and not proof
that a complete rule can execute. Declared scalar encodings can therefore remain
available beside a rejected program stage. Undeclared carriers come from the
successfully validated prepared program's native schemas. Variable compatibility
uses the compiler's scalar checks rather than nominal-name equality.

`outcome` is a tagged `constant`, `variable`, `anonymous`, or `unavailable` value.
Constants carry a typed `value`: `u32`, `u64`, `i32`, and `i64` use decimal strings;
`f32` and `f64` use eight or sixteen lowercase hexadecimal `bits`; `bool` uses a
JSON Boolean; and `symbol` uses a string. Thus `p(x)` and `p("x")` have equal
values under `pred p(symbol)`, while the same authored integer can encode as
different native types in different columns. The exact floating bits preserve
native same-scalar total-order equality, including distinct positive and negative
zero. Mixed-type comparison evaluation is not supplied by this report. Authored
integer syntax preserves the inclusive range `i64::MIN..=u64::MAX`. The source
payload is wider than the runtime scalar; conversion to a declared column type
still rejects values outside that type's range.

Import coalescing is a separate operation: native AST equality can coalesce
`p(0.0)` and `p(-0.0)`. Each authored row keeps its own carrier conversion; the
retained row keeps the selected first provider's bits. Never copy a retained
value to every coalesced provider or interpret `ast_equal` as runtime equality.

Unavailable outcomes retain `reason_code` and `reason`. Term, compound, list,
and predicate-reference carriers need normalization and do not receive fabricated
program-local scalar IDs. Aggregate results are computed values. Missing or
rejected schemas and rejected constant conversions remain explicit. Variables
and anonymous wildcards are non-constants; a wildcard's path identifies its
independent occurrence. `source_diagnostics` records rule-variable and transformed
expression/meta-literal limitations beside the preserved authored constructs.

### Consuming earlier exports

The current producer emits v4 only. Frozen v1–v3 payloads lack complete provider
dispositions, contextual scalar values, and/or isolated relations in their SCCs.
Decode those payloads under their original version when replaying old evidence;
absence of v4 fields is not complete provider coverage. Re-extract with the current
binary to obtain v4, retaining the old payload and its original binary/source
identities separately.

## xlog repl

Read a program from standard input, parse it, and print a summary.

```bash
xlog repl [OPTIONS]
```

| Option | Description |
|---|---|
| `--module-path <DIR[:DIR...]>` | Extra module search paths. |

<Note>
`repl` reads all of standard input to end-of-file, parses it once, and prints a
parse and cache summary. It does not run normalization or compilation, is not an
interactive line-by-line session, and does not evaluate queries.
</Note>

## xlog watch

Re-read and re-check a source file at a fixed interval.

```bash
xlog watch [OPTIONS] <SOURCE>
```

| Option | Description | Default |
|---|---|---|
| `--debounce-ms <MS>` | Interval between re-reads. | `250` |
| `--explain` | Print explain output on each pass. | off |
| `--module-path <DIR[:DIR...]>` | Extra module search paths used by `--explain`. | — |
| `--once` | Run a single pass and exit. | off |

`watch` re-reads the file on each interval; it is not driven by filesystem events.
With `--explain`, it resolves sibling and `--module-path` imports again on every
pass before building the report.

## Input and output

**Arrow IPC input.** `--input <REL>=<PATH>` binds an Arrow IPC file to an EDB relation
(an input table of facts the program reads). The file's column count must match the
predicate's arity and its column types must be compatible with the declared types.

**Output formats.** `pretty` renders human-readable tables (the default). `csv` writes
comma-separated rows. `arrow` writes one Arrow IPC file per query into `--output-dir`.
Both execution commands support `json`, with distinct deterministic and probabilistic
result schemas.

## Environment variables

The CLI reads no environment variables of its own, but it does *write* two:
`xlog run --wcoj` sets `XLOG_USE_WCOJ_TRIANGLE_U32=1` and `XLOG_USE_WCOJ_4CYCLE=1`
for the process before compiling, so the flag and that pair of variables are
equivalent. The commonly relevant variables
affecting the layers beneath it are listed below; see
[Environment variables](/reference/environment-variables) for the full runtime
index.

| Variable | Read by | Effect |
|---|---|---|
| `XLOG_CUBIN_DIR` | kernel loader | Directory of pre-built CUDA artifacts, preferred over the embedded PTX (portable GPU assembly). |
| `CUDA_VISIBLE_DEVICES` | CUDA driver | Restricts which GPUs are visible. |
| `XLOG_UNION_CHUNK_BYTES` | runtime | Byte budget per chunk for the multiway union that merges same-head rule outputs. Default 1 GiB. |

## Exit codes

`xlog` returns `0` when a command completes and `1` when command processing fails,
including input, parsing, import-resolution, compilation, execution, I/O, and memory
budget failures. `xlog explain` is report-oriented: after a program has been parsed and
its imports resolved, normalization or compiler failures are recorded as unavailable
report sections and the command still returns `0`. Command-line usage and argument
errors are reported by the argument parser with exit code `2`.

## See also

- [GPU execution](/architecture/gpu-execution) — how programs run on the device
- [Probabilistic engines](/probabilistic/engines) — exact and Monte Carlo inference
- [Arrow, DLPack, and cuDF interop](/guides/interop) — data exchange formats
