//! Schema-checked input and output for native Python relation tuples.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyInt, PySequence, PyString, PyTuple};
use xlog_core::{symbol, ScalarType, Schema};
use xlog_provenance::{ScalarValue, Tuple};

fn scalar_to_py(py: Python<'_>, value: ScalarValue) -> PyResult<Py<PyAny>> {
    let obj = match value {
        ScalarValue::Bool(v) => v.into_pyobject(py)?.to_owned().into_any().unbind(),
        ScalarValue::U32(v) => v.into_pyobject(py)?.into_any().unbind(),
        ScalarValue::I32(v) => v.into_pyobject(py)?.into_any().unbind(),
        ScalarValue::U64(v) => v.into_pyobject(py)?.into_any().unbind(),
        ScalarValue::I64(v) => v.into_pyobject(py)?.into_any().unbind(),
        ScalarValue::F32(v) => f64::from(v).into_pyobject(py)?.into_any().unbind(),
        ScalarValue::F64(v) => v.into_pyobject(py)?.into_any().unbind(),
        ScalarValue::Symbol(id) => symbol::resolve(id).into_pyobject(py)?.into_any().unbind(),
    };
    Ok(obj)
}

pub fn tuple_to_py(py: Python<'_>, tuple: &Tuple) -> PyResult<Py<PyTuple>> {
    let mut items = Vec::with_capacity(tuple.len());
    for value in tuple.iter() {
        items.push(scalar_to_py(py, *value)?);
    }
    Ok(PyTuple::new(py, items)?.unbind())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SymbolMode {
    /// Intern symbol strings (for inserts).
    Intern,
    /// Look up existing symbols only; never grow the global symbol registry.
    ReadOnlyLookup,
}

pub enum ParsedTuple {
    /// Every column matched the schema and every symbol existed (or was interned).
    Present(Tuple),
    /// Every column matched the schema, but at least one symbol argument is not interned.
    MissingSymbol {
        py_values: Vec<Py<PyAny>>,
        formatted_args: Vec<String>,
    },
}

fn format_scalar_for_missing_atom(value: ScalarValue) -> String {
    value.to_string()
}

fn parse_py_scalar(
    obj: &Bound<'_, PyAny>,
    ty: ScalarType,
    predicate: &str,
    col_idx: usize,
    mode: SymbolMode,
) -> PyResult<Option<ScalarValue>> {
    match ty {
        ScalarType::Bool => {
            if !obj.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects bool"
                )));
            }
            Ok(Some(ScalarValue::Bool(obj.extract::<bool>()?)))
        }
        ScalarType::U32 => {
            if obj.is_instance_of::<PyBool>() || !obj.is_instance_of::<PyInt>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects u32 integer"
                )));
            }
            let v = obj.extract::<u32>().map_err(|_| {
                PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} value out of range for u32"
                ))
            })?;
            Ok(Some(ScalarValue::U32(v)))
        }
        ScalarType::I32 => {
            if obj.is_instance_of::<PyBool>() || !obj.is_instance_of::<PyInt>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects i32 integer"
                )));
            }
            let v = obj.extract::<i32>().map_err(|_| {
                PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} value out of range for i32"
                ))
            })?;
            Ok(Some(ScalarValue::I32(v)))
        }
        ScalarType::U64 => {
            if obj.is_instance_of::<PyBool>() || !obj.is_instance_of::<PyInt>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects u64 integer"
                )));
            }
            let v = obj.extract::<u64>().map_err(|_| {
                PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} value out of range for u64"
                ))
            })?;
            Ok(Some(ScalarValue::U64(v)))
        }
        ScalarType::I64 => {
            if obj.is_instance_of::<PyBool>() || !obj.is_instance_of::<PyInt>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects i64 integer"
                )));
            }
            let v = obj.extract::<i64>().map_err(|_| {
                PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} value out of range for i64"
                ))
            })?;
            Ok(Some(ScalarValue::I64(v)))
        }
        ScalarType::F32 => {
            if obj.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects f32 float"
                )));
            }
            let v = obj.extract::<f64>().map_err(|_| {
                PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects f32 float"
                ))
            })?;
            Ok(Some(ScalarValue::F32(v as f32)))
        }
        ScalarType::F64 => {
            if obj.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects f64 float"
                )));
            }
            let v = obj.extract::<f64>().map_err(|_| {
                PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects f64 float"
                ))
            })?;
            Ok(Some(ScalarValue::F64(v)))
        }
        ScalarType::Symbol => {
            if !obj.is_instance_of::<PyString>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects symbol str"
                )));
            }
            let text = obj.extract::<&str>()?;
            match mode {
                SymbolMode::Intern => Ok(Some(ScalarValue::symbol(text))),
                SymbolMode::ReadOnlyLookup => Ok(ScalarValue::lookup_symbol(text)),
            }
        }
    }
}

pub fn parse_py_tuple(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    predicate: &str,
    schema: &Schema,
    mode: SymbolMode,
    capture_missing_details: bool,
) -> PyResult<ParsedTuple> {
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyByteArray>()
    {
        return Err(PyTypeError::new_err(format!(
            "Predicate '{predicate}' expects a sequence of column values (e.g. tuple/list), not str/bytes"
        )));
    }
    let seq = obj.cast::<PySequence>().map_err(|_| {
        PyTypeError::new_err(format!(
            "Predicate '{predicate}' expects a sequence of column values"
        ))
    })?;
    let got_len = seq.len()?;
    if got_len != schema.arity() {
        return Err(PyValueError::new_err(format!(
            "Predicate '{predicate}' arity mismatch: expected {}, got {got_len}",
            schema.arity()
        )));
    }

    let mut values = Vec::with_capacity(got_len);
    let mut missing = false;
    for (idx, (_, col_ty)) in schema.columns.iter().enumerate() {
        let item = seq.get_item(idx)?;
        let parsed = parse_py_scalar(&item, *col_ty, predicate, idx, mode)?;
        if parsed.is_none() {
            missing = true;
        }
        // A Python sequence may yield a different symbol on a second read.
        values.push(parsed.ok_or(item));
    }

    if !missing {
        let row: Vec<ScalarValue> = values
            .into_iter()
            .map(|v| v.expect("non-missing scalar"))
            .collect();
        return Ok(ParsedTuple::Present(Tuple::new(row)));
    }

    if !capture_missing_details {
        return Ok(ParsedTuple::MissingSymbol {
            py_values: Vec::new(),
            formatted_args: Vec::new(),
        });
    }

    let mut py_values = Vec::with_capacity(got_len);
    let mut formatted_args = Vec::with_capacity(got_len);
    for cell in values {
        match cell {
            Ok(val) => {
                py_values.push(scalar_to_py(py, val)?);
                formatted_args.push(format_scalar_for_missing_atom(val));
            }
            Err(item) => {
                let text = item.extract::<String>()?;
                py_values.push(text.clone().into_pyobject(py)?.into_any().unbind());
                formatted_args.push(text);
            }
        }
    }
    Ok(ParsedTuple::MissingSymbol {
        py_values,
        formatted_args,
    })
}
