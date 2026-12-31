//! Scalar expression and aggregate evaluation over typed CPU tuples.

use std::cmp::Ordering;

use xlog_core::float_order::{f32_total_order_key, f64_total_order_key};
use xlog_core::{AggOp, Result, ScalarType, XlogError};
use xlog_ir::{CompareOp, Expr, ProjectExpr};

use crate::value::ScalarValue;

/// Evaluate a boolean filter [`Expr`] against a tuple row.
pub fn eval_predicate(expr: &Expr, row: &[ScalarValue]) -> Result<bool> {
    match eval_expr(expr, row)? {
        ScalarValue::Bool(b) => Ok(b),
        other => Err(XlogError::Type(format!(
            "Filter predicate expected Bool, got {:?}",
            other.scalar_type()
        ))),
    }
}

/// Evaluate a [`ProjectExpr`] against a tuple row.
pub fn eval_project(proj: &ProjectExpr, row: &[ScalarValue]) -> Result<ScalarValue> {
    match proj {
        ProjectExpr::Column(idx) => row.get(*idx).copied().ok_or_else(|| {
            XlogError::Execution(format!(
                "Projection column index {idx} out of bounds for row arity {}",
                row.len()
            ))
        }),
        ProjectExpr::Computed(expr, target_ty) => eval_expr(expr, row)?.coerce_to(*target_ty),
    }
}

/// Evaluate a general scalar [`Expr`] against a tuple row.
pub fn eval_expr(expr: &Expr, row: &[ScalarValue]) -> Result<ScalarValue> {
    match expr {
        Expr::Column(idx) => row.get(*idx).copied().ok_or_else(|| {
            XlogError::Execution(format!(
                "Expression column index {idx} out of bounds for row arity {}",
                row.len()
            ))
        }),
        Expr::Const(c) => Ok(ScalarValue::from_const(c)),
        Expr::Compare { left, op, right } => {
            let l = eval_expr(left, row)?;
            let r = eval_expr(right, row)?;
            Ok(ScalarValue::Bool(compare_values(l, r, *op)?))
        }
        Expr::And(items) => {
            for item in items {
                if !eval_predicate(item, row)? {
                    return Ok(ScalarValue::Bool(false));
                }
            }
            Ok(ScalarValue::Bool(true))
        }
        Expr::Or(items) => {
            for item in items {
                if eval_predicate(item, row)? {
                    return Ok(ScalarValue::Bool(true));
                }
            }
            Ok(ScalarValue::Bool(false))
        }
        Expr::Not(inner) => Ok(ScalarValue::Bool(!eval_predicate(inner, row)?)),
        Expr::Add(l, r) => eval_binary_arith(eval_expr(l, row)?, eval_expr(r, row)?, ArithOp::Add),
        Expr::Sub(l, r) => eval_binary_arith(eval_expr(l, row)?, eval_expr(r, row)?, ArithOp::Sub),
        Expr::Mul(l, r) => eval_binary_arith(eval_expr(l, row)?, eval_expr(r, row)?, ArithOp::Mul),
        Expr::Div(l, r) => eval_binary_arith(eval_expr(l, row)?, eval_expr(r, row)?, ArithOp::Div),
        Expr::Mod(l, r) => eval_binary_arith(eval_expr(l, row)?, eval_expr(r, row)?, ArithOp::Mod),
        Expr::Abs(inner) => match eval_expr(inner, row)? {
            ScalarValue::I32(v) => v
                .checked_abs()
                .map(ScalarValue::I32)
                .ok_or_else(|| XlogError::Execution("i32 abs overflow".to_string())),
            ScalarValue::I64(v) => v
                .checked_abs()
                .map(ScalarValue::I64)
                .ok_or_else(|| XlogError::Execution("i64 abs overflow".to_string())),
            ScalarValue::U32(v) => Ok(ScalarValue::U32(v)),
            ScalarValue::U64(v) => Ok(ScalarValue::U64(v)),
            ScalarValue::F32(v) => Ok(ScalarValue::F32(v.abs())),
            ScalarValue::F64(v) => Ok(ScalarValue::F64(v.abs())),
            other => Err(XlogError::Type(format!(
                "abs() unsupported for {:?}",
                other.scalar_type()
            ))),
        },
        Expr::Min(l, r) => {
            let (lv, rv) = align_numeric_pair(eval_expr(l, row)?, eval_expr(r, row)?)?;
            Ok(if lv <= rv { lv } else { rv })
        }
        Expr::Max(l, r) => {
            let (lv, rv) = align_numeric_pair(eval_expr(l, row)?, eval_expr(r, row)?)?;
            Ok(if lv >= rv { lv } else { rv })
        }
        Expr::Pow(l, r) => eval_pow(eval_expr(l, row)?, eval_expr(r, row)?),
        Expr::Cast(inner, target) => eval_expr(inner, row)?.coerce_to(*target),
        Expr::Conditional {
            condition,
            then_expr,
            else_expr,
        } => {
            if eval_predicate(condition, row)? {
                eval_expr(then_expr, row)
            } else {
                eval_expr(else_expr, row)
            }
        }
    }
}

/// Compare two [`ScalarValue`] operands with numeric widening and canonical IEEE-754 float order.
/// Compare two typed scalar values with `op`, aligning compatible numeric types.
pub fn compare_values(left: ScalarValue, right: ScalarValue, op: CompareOp) -> Result<bool> {
    let ord = match (left, right) {
        (ScalarValue::Bool(a), ScalarValue::Bool(b)) => a.cmp(&b),
        (ScalarValue::Symbol(a), ScalarValue::Symbol(b)) => a.cmp(&b),
        (ScalarValue::U32(a), ScalarValue::U32(b)) => a.cmp(&b),
        (ScalarValue::I32(a), ScalarValue::I32(b)) => a.cmp(&b),
        (ScalarValue::U64(a), ScalarValue::U64(b)) => a.cmp(&b),
        (ScalarValue::I64(a), ScalarValue::I64(b)) => a.cmp(&b),
        (ScalarValue::F32(a), ScalarValue::F32(b)) => {
            f32_total_order_key(a).cmp(&f32_total_order_key(b))
        }
        (ScalarValue::F64(a), ScalarValue::F64(b)) => {
            f64_total_order_key(a).cmp(&f64_total_order_key(b))
        }
        (a, b) if is_numeric(a) && is_numeric(b) => {
            let (la, lb) = align_numeric_pair(a, b)?;
            la.cmp(&lb)
        }
        (a, b) => {
            return Err(XlogError::Type(format!(
                "Cannot compare incompatible types {:?} and {:?}",
                a.scalar_type(),
                b.scalar_type()
            )));
        }
    };

    Ok(match op {
        CompareOp::Eq => ord == Ordering::Equal,
        CompareOp::Ne => ord != Ordering::Equal,
        CompareOp::Lt => ord == Ordering::Less,
        CompareOp::Le => ord != Ordering::Greater,
        CompareOp::Gt => ord == Ordering::Greater,
        CompareOp::Ge => ord != Ordering::Less,
    })
}

/// Evaluate an aggregation operator over a non-empty slice of values.
/// Evaluate a relational aggregate over a group of rows.
pub fn eval_aggregate(
    op: AggOp,
    values: &[ScalarValue],
    expected_out_type: Option<ScalarType>,
) -> Result<ScalarValue> {
    if values.is_empty() {
        return Err(XlogError::Execution(
            "Aggregate evaluated over empty group".to_string(),
        ));
    }
    let raw = match op {
        AggOp::Count => ScalarValue::U64(values.len() as u64),
        AggOp::Min => values
            .iter()
            .copied()
            .min()
            .expect("non-empty group has min"),
        AggOp::Max => values
            .iter()
            .copied()
            .max()
            .expect("non-empty group has max"),
        AggOp::Sum => match values[0] {
            ScalarValue::I32(_) => {
                let mut acc = 0i64;
                for v in values {
                    let ScalarValue::I32(x) = *v else {
                        return Err(XlogError::Type("Heterogeneous i32 sum group".to_string()));
                    };
                    acc = acc
                        .checked_add(i64::from(x))
                        .ok_or_else(|| XlogError::Execution("i32 sum overflow".to_string()))?;
                }
                i32::try_from(acc)
                    .map(ScalarValue::I32)
                    .unwrap_or(ScalarValue::I64(acc))
            }
            ScalarValue::I64(_) => {
                let mut acc = 0i64;
                for v in values {
                    let ScalarValue::I64(x) = *v else {
                        return Err(XlogError::Type("Heterogeneous i64 sum group".to_string()));
                    };
                    acc = acc
                        .checked_add(x)
                        .ok_or_else(|| XlogError::Execution("i64 sum overflow".to_string()))?;
                }
                ScalarValue::I64(acc)
            }
            ScalarValue::U32(_) => {
                let mut acc = 0u64;
                for v in values {
                    let ScalarValue::U32(x) = *v else {
                        return Err(XlogError::Type("Heterogeneous u32 sum group".to_string()));
                    };
                    acc = acc
                        .checked_add(u64::from(x))
                        .ok_or_else(|| XlogError::Execution("u32 sum overflow".to_string()))?;
                }
                u32::try_from(acc)
                    .map(ScalarValue::U32)
                    .unwrap_or(ScalarValue::U64(acc))
            }
            ScalarValue::U64(_) => {
                let mut acc = 0u64;
                for v in values {
                    let ScalarValue::U64(x) = *v else {
                        return Err(XlogError::Type("Heterogeneous u64 sum group".to_string()));
                    };
                    acc = acc
                        .checked_add(x)
                        .ok_or_else(|| XlogError::Execution("u64 sum overflow".to_string()))?;
                }
                ScalarValue::U64(acc)
            }
            ScalarValue::F32(_) => {
                let mut acc = 0.0f64;
                for v in values {
                    let ScalarValue::F32(x) = *v else {
                        return Err(XlogError::Type("Heterogeneous f32 sum group".to_string()));
                    };
                    acc += f64::from(x);
                }
                ScalarValue::F32(acc as f32)
            }
            ScalarValue::F64(_) => {
                let mut acc = 0.0f64;
                for v in values {
                    let ScalarValue::F64(x) = *v else {
                        return Err(XlogError::Type("Heterogeneous f64 sum group".to_string()));
                    };
                    acc += x;
                }
                ScalarValue::F64(acc)
            }
            other => {
                return Err(XlogError::Type(format!(
                    "sum() unsupported for {:?}",
                    other.scalar_type()
                )));
            }
        },
        AggOp::LogSumExp => {
            let mut floats = Vec::with_capacity(values.len());
            for v in values {
                let x = match *v {
                    ScalarValue::F32(f) => f64::from(f),
                    ScalarValue::F64(f) => f,
                    ScalarValue::I32(n) => f64::from(n),
                    ScalarValue::I64(n) => n as f64,
                    ScalarValue::U32(n) => f64::from(n),
                    ScalarValue::U64(n) => n as f64,
                    other => {
                        return Err(XlogError::Type(format!(
                            "logsumexp() unsupported for {:?}",
                            other.scalar_type()
                        )));
                    }
                };
                if x.is_nan() {
                    return Err(XlogError::Execution(
                        "logsumexp() encountered NaN input".to_string(),
                    ));
                }
                floats.push(x);
            }
            let max_v = floats.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if max_v.is_infinite() {
                ScalarValue::F64(max_v)
            } else {
                let sum_exp: f64 = floats.iter().map(|&x| (x - max_v).exp()).sum();
                ScalarValue::F64(max_v + sum_exp.ln())
            }
        }
    };

    match expected_out_type {
        Some(ty) if raw.scalar_type() != ty => raw.coerce_to(ty),
        _ => Ok(raw),
    }
}

#[derive(Clone, Copy)]
enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

fn is_numeric(v: ScalarValue) -> bool {
    matches!(
        v,
        ScalarValue::U32(_)
            | ScalarValue::I32(_)
            | ScalarValue::U64(_)
            | ScalarValue::I64(_)
            | ScalarValue::F32(_)
            | ScalarValue::F64(_)
    )
}

fn align_numeric_pair(a: ScalarValue, b: ScalarValue) -> Result<(ScalarValue, ScalarValue)> {
    if a.scalar_type() == b.scalar_type() {
        return Ok((a, b));
    }
    let promoted = match (a.scalar_type(), b.scalar_type()) {
        (ScalarType::F64, _) | (_, ScalarType::F64) => ScalarType::F64,
        (ScalarType::F32, _) | (_, ScalarType::F32) => ScalarType::F32,
        (ScalarType::I64, _) | (_, ScalarType::I64) => ScalarType::I64,
        (ScalarType::U64, ScalarType::I32) | (ScalarType::I32, ScalarType::U64) => ScalarType::I64,
        (ScalarType::U64, _) | (_, ScalarType::U64) => ScalarType::U64,
        (ScalarType::I32, ScalarType::U32) | (ScalarType::U32, ScalarType::I32) => ScalarType::I64,
        (lhs, rhs) => {
            return Err(XlogError::Type(format!(
                "Cannot promote non-numeric pair ({lhs:?}, {rhs:?})"
            )));
        }
    };
    Ok((a.coerce_to(promoted)?, b.coerce_to(promoted)?))
}

fn eval_binary_arith(a: ScalarValue, b: ScalarValue, op: ArithOp) -> Result<ScalarValue> {
    let (lv, rv) = align_numeric_pair(a, b)?;
    match (lv, rv) {
        (ScalarValue::I32(x), ScalarValue::I32(y)) => match op {
            ArithOp::Add => x
                .checked_add(y)
                .map(ScalarValue::I32)
                .ok_or_else(|| XlogError::Execution("i32 addition overflow".to_string())),
            ArithOp::Sub => x
                .checked_sub(y)
                .map(ScalarValue::I32)
                .ok_or_else(|| XlogError::Execution("i32 subtraction overflow".to_string())),
            ArithOp::Mul => x
                .checked_mul(y)
                .map(ScalarValue::I32)
                .ok_or_else(|| XlogError::Execution("i32 multiplication overflow".to_string())),
            ArithOp::Div => {
                if y == 0 {
                    return Err(XlogError::Execution("Division by zero".to_string()));
                }
                x.checked_div(y)
                    .map(ScalarValue::I32)
                    .ok_or_else(|| XlogError::Execution("i32 division overflow".to_string()))
            }
            ArithOp::Mod => {
                if y == 0 {
                    return Err(XlogError::Execution("Modulo by zero".to_string()));
                }
                x.checked_rem(y)
                    .map(ScalarValue::I32)
                    .ok_or_else(|| XlogError::Execution("i32 modulo overflow".to_string()))
            }
        },
        (ScalarValue::I64(x), ScalarValue::I64(y)) => match op {
            ArithOp::Add => x
                .checked_add(y)
                .map(ScalarValue::I64)
                .ok_or_else(|| XlogError::Execution("i64 addition overflow".to_string())),
            ArithOp::Sub => x
                .checked_sub(y)
                .map(ScalarValue::I64)
                .ok_or_else(|| XlogError::Execution("i64 subtraction overflow".to_string())),
            ArithOp::Mul => x
                .checked_mul(y)
                .map(ScalarValue::I64)
                .ok_or_else(|| XlogError::Execution("i64 multiplication overflow".to_string())),
            ArithOp::Div => {
                if y == 0 {
                    return Err(XlogError::Execution("Division by zero".to_string()));
                }
                x.checked_div(y)
                    .map(ScalarValue::I64)
                    .ok_or_else(|| XlogError::Execution("i64 division overflow".to_string()))
            }
            ArithOp::Mod => {
                if y == 0 {
                    return Err(XlogError::Execution("Modulo by zero".to_string()));
                }
                x.checked_rem(y)
                    .map(ScalarValue::I64)
                    .ok_or_else(|| XlogError::Execution("i64 modulo overflow".to_string()))
            }
        },
        (ScalarValue::U32(x), ScalarValue::U32(y)) => match op {
            ArithOp::Add => x
                .checked_add(y)
                .map(ScalarValue::U32)
                .ok_or_else(|| XlogError::Execution("u32 addition overflow".to_string())),
            ArithOp::Sub => x
                .checked_sub(y)
                .map(ScalarValue::U32)
                .ok_or_else(|| XlogError::Execution("u32 subtraction underflow".to_string())),
            ArithOp::Mul => x
                .checked_mul(y)
                .map(ScalarValue::U32)
                .ok_or_else(|| XlogError::Execution("u32 multiplication overflow".to_string())),
            ArithOp::Div => {
                if y == 0 {
                    return Err(XlogError::Execution("Division by zero".to_string()));
                }
                Ok(ScalarValue::U32(x / y))
            }
            ArithOp::Mod => {
                if y == 0 {
                    return Err(XlogError::Execution("Modulo by zero".to_string()));
                }
                Ok(ScalarValue::U32(x % y))
            }
        },
        (ScalarValue::U64(x), ScalarValue::U64(y)) => match op {
            ArithOp::Add => x
                .checked_add(y)
                .map(ScalarValue::U64)
                .ok_or_else(|| XlogError::Execution("u64 addition overflow".to_string())),
            ArithOp::Sub => x
                .checked_sub(y)
                .map(ScalarValue::U64)
                .ok_or_else(|| XlogError::Execution("u64 subtraction underflow".to_string())),
            ArithOp::Mul => x
                .checked_mul(y)
                .map(ScalarValue::U64)
                .ok_or_else(|| XlogError::Execution("u64 multiplication overflow".to_string())),
            ArithOp::Div => {
                if y == 0 {
                    return Err(XlogError::Execution("Division by zero".to_string()));
                }
                Ok(ScalarValue::U64(x / y))
            }
            ArithOp::Mod => {
                if y == 0 {
                    return Err(XlogError::Execution("Modulo by zero".to_string()));
                }
                Ok(ScalarValue::U64(x % y))
            }
        },
        (ScalarValue::F32(x), ScalarValue::F32(y)) => Ok(ScalarValue::F32(match op {
            ArithOp::Add => x + y,
            ArithOp::Sub => x - y,
            ArithOp::Mul => x * y,
            ArithOp::Div => x / y,
            ArithOp::Mod => x % y,
        })),
        (ScalarValue::F64(x), ScalarValue::F64(y)) => Ok(ScalarValue::F64(match op {
            ArithOp::Add => x + y,
            ArithOp::Sub => x - y,
            ArithOp::Mul => x * y,
            ArithOp::Div => x / y,
            ArithOp::Mod => x % y,
        })),
        (l, r) => Err(XlogError::Type(format!(
            "Unsupported arithmetic operands ({:?}, {:?})",
            l.scalar_type(),
            r.scalar_type()
        ))),
    }
}

fn eval_pow(base: ScalarValue, exp: ScalarValue) -> Result<ScalarValue> {
    let (b, e) = align_numeric_pair(base, exp)?;
    match (b, e) {
        (ScalarValue::I32(x), ScalarValue::I32(y)) => {
            let p = u32::try_from(y)
                .map_err(|_| XlogError::Execution(format!("Negative integer exponent {y}")))?;
            x.checked_pow(p)
                .map(ScalarValue::I32)
                .ok_or_else(|| XlogError::Execution("i32 pow overflow".to_string()))
        }
        (ScalarValue::I64(x), ScalarValue::I64(y)) => {
            let p = u32::try_from(y)
                .map_err(|_| XlogError::Execution(format!("Negative integer exponent {y}")))?;
            x.checked_pow(p)
                .map(ScalarValue::I64)
                .ok_or_else(|| XlogError::Execution("i64 pow overflow".to_string()))
        }
        (ScalarValue::U32(x), ScalarValue::U32(y)) => x
            .checked_pow(y)
            .map(ScalarValue::U32)
            .ok_or_else(|| XlogError::Execution("u32 pow overflow".to_string())),
        (ScalarValue::U64(x), ScalarValue::U64(y)) => {
            let p = u32::try_from(y)
                .map_err(|_| XlogError::Execution(format!("Exponent {y} exceeds u32")))?;
            x.checked_pow(p)
                .map(ScalarValue::U64)
                .ok_or_else(|| XlogError::Execution("u64 pow overflow".to_string()))
        }
        (ScalarValue::F32(x), ScalarValue::F32(y)) => Ok(ScalarValue::F32(x.powf(y))),
        (ScalarValue::F64(x), ScalarValue::F64(y)) => Ok(ScalarValue::F64(x.powf(y))),
        (l, r) => Err(XlogError::Type(format!(
            "Unsupported pow() operands ({:?}, {:?})",
            l.scalar_type(),
            r.scalar_type()
        ))),
    }
}
