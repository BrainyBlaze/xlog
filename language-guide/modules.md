# Modules

Split an XLOG program across files, import predicates and functions by path, and control what each module exposes with private and domain.

An XLOG source file is a **module**. Larger programs are assembled by importing modules
into one another, so you can keep predicates, functions, and domain aliases where they
belong and pull in only what a given file needs. The entry file is loaded from the exact
path passed to the CLI, regardless of its extension. A `use` path resolves to a `.xlog`
file.

## Importing

Bring another module into scope with `use`, giving its path. The `/` character is the path
separator between path segments:

```xlog
use utils/math.
```

To import only specific names, list them in braces after `::`:

```xlog
use utils/math::{abs_diff, clamp}.
```

### Selective imports and clause merging

The selective form imports the named predicates and functions; `domain` aliases from the
module are also merged. If an imported rule or function depends on another public item
from the same module, include that dependency in the selective list. Repeated `use`
declarations for the same module combine their selections before merging.

When separate resolved import branches (or the entry file and an import) contribute
public facts or rules to the same predicate, their clauses merge into one relation.

### Schema and inferred type validation

- **Declared schemas (`error[E0408]`):** Every `pred` declaration in the entry file and
  every selected public `pred` declaration in resolved imports must agree on arity,
  column names, and resolved scalar types. Private declarations and unselected public
  declarations do not participate.
- **Undeclared predicates (`error[E0412]`, `error[E0413]`):** When no participating
  declaration supplies a schema, resolution compares inferred clause-head column types
  across source files by predicate name and arity (using constants, body-typed variables,
  arithmetic bindings, and aggregate outputs). Conflicting types fail with `E0412`;
  invalid arithmetic or aggregate evidence fails with `E0413`. Different arities remain
  distinct signatures.
- **Consistent visibility (`error[E0411]`):** All declarations of one predicate inside an
  imported module must share the same visibility (mixing public and `private` is rejected).

### Function conflicts

Functions have a single body. Separate import branches cannot define the same function,
and an entry file or importer cannot redefine an imported function (`error[E0402]`); use
selective imports so only one definition is visible. An imported module that declares an
exported function name more than once fails with `error[E0410]`.

### Resolution search order

Each `use` resolves relative to the file that contains it: first in the entry path's
directory (or the importing module's canonical source directory for nested imports), then
across configured `--module-path` directories. Distinct files reached via the same written
path stay distinct modules, while different paths resolving to the same canonical source
file merge only once.

## Visibility

Predicates and functions are **public by default**, which makes them eligible for import.
Mark a declaration `private` to hide it, so it stays internal to its own module and never
leaks across a `use`:

```xlog
private pred scratch(u32).

private func normalize(X: f64) -> f64 = X / total().
```

Both `pred` and `func` accept the `private` modifier. Private items can be used within the
file that declares them, but they are never merged into an importing program. An exported
rule or function therefore cannot depend on a private item. It also cannot depend on a
public item omitted by a selective import. Module resolution rejects either case with
`error[E0406]` instead of compiling an incomplete definition. A selective import that
names an item the module does not export fails with `error[E0404]`.

## Domain aliases

A `domain` declaration names a reusable type. Write `domain name : type.` to introduce an
alias you can then use anywhere a type is expected:

```xlog
domain node : u32.

pred edge(src: node, dst: node).
```

Here `node` stands for `u32`, so the intent of each column is visible at a glance and a
later change to the underlying type is made in one place.

One domain alias name must resolve to one scalar type throughout the entry program and its
import closure. Conflicting declarations are rejected with `error[E0409]`.

## Importable program content

Imports merge public deterministic predicate and function declarations, deterministic
facts and rules for those predicates, and domain aliases. The import closure is resolved
transitively before compilation.

The following constructs belong in the entry file and cause `error[E0405]` when they
appear in an imported module:

- probabilistic facts;
- annotated disjunctions;
- evidence statements;
- integrity constraints;
- neural predicate declarations;
- learnable rule templates.

Queries, probabilistic queries, and compiler pragmas are also entry-file-scoped. Queries
from imported modules are not merged. Imported pragmas follow the warning behavior below.

## Pragma scoping

`#pragma` directives are honored only in the **entry file** — the file passed to
`xlog run`, `xlog prob`, or `xlog explain`. A pragma inside an imported module is ignored at
merge time, and the CLI emits `warning[W0510]` naming the module and the dropped
directive. Restate the pragma in the entry file if the program needs it. See
[Pragmas apply only in the entry file](/language-guide/pragmas#pragmas-apply-only-in-the-entry-file).

<Card title="Pragmas" icon="sliders" href="/language-guide/pragmas">
  Set compiler and engine behavior from inside a program with `#pragma` directives.
</Card>
