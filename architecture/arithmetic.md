# Arithmetic Expressions

How XLOG compiles and executes arithmetic expressions on the GPU, from AST representation through type inference, lowering, and evaluation.

<Note>
For contributors — how XLOG compiles and runs arithmetic internally. If you only
need the surface language (syntax, precedence, built-ins, worked examples), read
the user-facing arithmetic syntax reference in the language reference instead.
</Note>

This page traces one arithmetic expression through the compiler and onto the GPU.
The path has four stages: the parser builds a tree, the type checker assigns a
type to every node, the lowerer turns the tree into a column computation, and the
GPU evaluates it. Each section below covers one stage.

## AST Representation

The parser represents an arithmetic expression as an abstract syntax tree (AST) —
a tree where each node is one operation or value. `ArithExpr` is that tree type,
and `IsExpr` wraps a single `is` binding (a fresh variable plus the expression
that computes it).

```rust
/// Arithmetic expression tree
pub enum ArithExpr {
    Variable(String),
    Integer(i128),
    Float(f64),

    // Binary operations
    Add(Box<ArithExpr>, Box<ArithExpr>),
    Sub(Box<ArithExpr>, Box<ArithExpr>),
    Mul(Box<ArithExpr>, Box<ArithExpr>),
    Div(Box<ArithExpr>, Box<ArithExpr>),
    Mod(Box<ArithExpr>, Box<ArithExpr>),

    // Built-in functions
    Abs(Box<ArithExpr>),
    Min(Box<ArithExpr>, Box<ArithExpr>),
    Max(Box<ArithExpr>, Box<ArithExpr>),
    Pow(Box<ArithExpr>, Box<ArithExpr>),

    // Type cast: cast(expr, target_type)
    Cast(Box<ArithExpr>, ScalarType),

    // Conditional result (both branches are normalized before execution)
    Conditional {
        cond_left: Box<ArithExpr>,
        cond_op: CompOp,
        cond_right: Box<ArithExpr>,
        then_expr: Box<ArithExpr>,
        else_expr: Box<ArithExpr>,
    },

    // User-defined function call (inlined before lowering)
    FuncCall { name: String, args: Vec<ArithExpr> },
}

/// Is-expression for variable binding
pub struct IsExpr {
    pub target: String,      // Must be fresh (unbound) variable
    pub expr: ArithExpr,
}
```

The source integer payload preserves the full signed and unsigned 64-bit ranges.
It is lowered to the declared native scalar type with range checking; there is no
128-bit runtime scalar. Structured extraction keeps the `integer` tag and exact
JSON number. Rust callers constructing integer AST or EIR variants must widen
typed integer values with `i128::from(value)`.

## Type Inference Rules

Before lowering, every expression node gets a scalar type. The rules below are
applied bottom-up over the tree. Most binary operations require both sides to
share a type; a few (like `pow` and `cast`) fix the result type regardless of the
inputs.

| Expression | Rule | Result Type |
|------------|------|-------------|
| `X + Y` | `type(X) == type(Y)` required | `type(X)` |
| `X % Y` | Must be integer types | `type(X)` |
| `abs(X)` | Any numeric | `type(X)` |
| `min(X, Y)` | `type(X) == type(Y)` required | `type(X)` |
| `pow(X, Y)` | Any numeric | `f64` always |
| `cast(X, T)` | Any numeric | `T` |
| Integer literal | Source range `i64::MIN..=u64::MAX` | `i64` when representable, otherwise `u64` |
| Float literal | - | `f64` |

Type mismatches are rejected during inference with a source-located diagnostic
that directs users to `cast()` when needed.

## Lowering to RIR

Lowering turns the type-checked tree into a query-plan node. XLOG's internal
query plan is the relational intermediate representation (RIR) — the form the
compiler works with after parsing and before it hits the GPU. Here the lowerer
converts each `IsExpr` into a computed projection: it appends one new column to
the current plan, and that column holds the value of the expression.

Program-wide validation checks binding freshness and source order before schema
inference, so those diagnostics cannot be hidden by a later type error.
`Lowerer::lower_is_expr_with_owner` then infers the result type, converts the
arithmetic tree to an IR expression, and constructs pass-through projections for
the existing columns plus one `ProjectExpr::Computed` column. At runtime, the
expression evaluator (`expression.rs`) folds exact integer identities (`X + 0`,
`X - 0`, `X * 1`, and same-type `cast`) before launching arithmetic kernels. It
binds the target to that new column and returns `RirNode::Project`. When a
compilation allocation owner is supplied, the same method reserves the expression,
projection, and variable-storage extents through that owner.

### ProjectExpr

Each column in a projection is either passed through unchanged or computed from an
expression. `ProjectExpr` is the enum that captures that choice:

```rust
pub enum ProjectExpr {
    Column(usize),                    // Pass-through column
    Computed(Expr, ScalarType),       // Computed from expression
}
```

## GPU Execution

Arithmetic expressions are evaluated on the GPU through the arithmetic support
inside `CudaKernelProvider` (the component that runs XLOG kernels on CUDA).

### Evaluation Strategy

The expression tree is compiled into column references and operations, its inputs
are staged as GPU buffers, and the CUDA helpers apply the operations to produce
one output column.

<Frame caption="An ArithExpr tree compiles on the host into column references and typed operations, then stages inputs and runs arith.cu kernels on the GPU to produce one projected output column.">
  <img className="block dark:hidden" src="/assets/diagrams/arithmetic-evaluation-pipeline-light.svg" alt="GPU arithmetic expression evaluation pipeline: host ArithExpr tree compiles to Expr column references and operations, dispatching to GPU-resident staged column buffers, CudaKernelProvider arith.cu typed operations, and a projected CudaBuffer output column." />
  <img className="hidden dark:block" src="/assets/diagrams/arithmetic-evaluation-pipeline-dark.svg" alt="GPU arithmetic expression evaluation pipeline: host ArithExpr tree compiles to Expr column references and operations, dispatching to GPU-resident staged column buffers, CudaKernelProvider arith.cu typed operations, and a projected CudaBuffer output column." />
</Frame>

### Relational floating-point order

XLOG maps every `f32` and `f64` bit pattern to one unsigned ordering key. The
mapping is shared by host evaluation and CUDA and matches Rust's
`f32::total_cmp` and `f64::total_cmp`. All six comparison operators, arithmetic
`min` and `max`, probabilistic `min` and `max`, sorting, difference, and
deduplication therefore agree on one total order.

The order distinguishes negative zero from positive zero and preserves the
sign, signaling state, and payload of NaNs. Equality is equality in that total
order: two values compare equal only when their bit patterns are identical.
Consequently, `-0.0` is not equal to `0.0`, and a NaN compares equal to the
same NaN bit pattern. Division and exponentiation normalize NaN results to one
positive quiet-NaN bit pattern in both the shared host evaluator and CUDA helpers.
The low-level remainder helper does too, although source lowering rejects float
`%`. Addition, subtraction, and multiplication do not canonicalize NaNs.

### Error Handling

Arithmetic faults do not raise an error at runtime. Instead they produce special
sentinel values, which flow through like any other data. The table shows what
each fault yields for integer versus float columns.

| Condition | Integer Behavior | Float Behavior |
|-----------|------------------|----------------|
| Division by zero | Maximum value of the operand type (`i32`, `i64`, `u32`, or `u64`) | `NaN` / `Inf` |
| Remainder by zero | `0` | Source `%` rejects float operands |
| Overflow | Wraps (standard semantics) | IEEE 754 |

Because faults become values rather than errors, filter them out explicitly when
you need to exclude them:

```prolog
safe_ratio(X, Y, R) :-
    value(X), value(Y),
    Y != 0,
    R is X / Y.
```

## Scoping Rules

- `is` bindings are body-only and cannot appear in rule heads.
- The target variable must be fresh at the point of the `is`.
- All variables referenced by the expression must already be bound.

## See Also

- [GPU Execution](/architecture/gpu-execution) — execution details for computed expressions
- [Query Optimizer](/architecture/query-optimizer) — projection and pushdown behavior
