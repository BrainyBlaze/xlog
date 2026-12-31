//! Python snapshots of typed GPU rows and constraint rejection details.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use pyo3::IntoPyObjectExt;
use xlog_core::{ConstraintViolationDetails, ConstraintWitnessValue, XlogError};

pyo3::create_exception!(
    pyxlog,
    ConstraintViolationError,
    PyRuntimeError,
    "A logic constraint was violated. The violation attribute holds a read-only snapshot."
);

/// The first violated constraint. Counts and samples describe its projected rows.
#[pyclass(frozen, get_all, module = "pyxlog._native")]
struct ConstraintViolation {
    index: usize,
    relation_name: String,
    body: Option<String>,
    witness_columns: Py<PyTuple>,
    witnesses: Py<PyTuple>,
    witness_count: usize,
    truncated: bool,
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ConstraintViolation>()?;
    module.add(
        "ConstraintViolationError",
        module.py().get_type::<ConstraintViolationError>(),
    )
}

pub(super) fn typed_row(
    py: Python<'_>,
    row: Vec<impl Into<ConstraintWitnessValue>>,
) -> PyResult<Py<PyTuple>> {
    use ConstraintWitnessValue::*;
    let cells = row
        .into_iter()
        .map(|value| match value.into() {
            U32(v) => v.into_py_any(py),
            U64(v) => v.into_py_any(py),
            I32(v) => v.into_py_any(py),
            I64(v) => v.into_py_any(py),
            F32(v) => v.into_py_any(py),
            F64(v) => v.into_py_any(py),
            Bool(v) => v.into_py_any(py),
            Symbol(v) => v.into_py_any(py),
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyTuple::new(py, cells)?.unbind())
}

impl ConstraintViolation {
    fn snapshot(
        py: Python<'_>,
        index: usize,
        relation_name: String,
        witness_count: usize,
        details: Option<Box<ConstraintViolationDetails>>,
    ) -> PyResult<Self> {
        let (body, columns, rows, truncated) = match details {
            Some(details) => (
                details.body,
                details.witness_columns,
                details.sample_rows,
                details.truncated,
            ),
            None => (None, Vec::new(), Vec::new(), witness_count > 0),
        };
        let witnesses = rows
            .into_iter()
            .map(|row| typed_row(py, row))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            index,
            relation_name,
            body,
            witness_columns: PyTuple::new(py, columns)?.unbind(),
            witnesses: PyTuple::new(py, witnesses)?.unbind(),
            witness_count,
            truncated,
        })
    }
}

/// Preserve the original diagnostic and attach only immutable, host-owned values.
pub(super) fn logic_error(py: Python<'_>, error: XlogError) -> PyErr {
    let message = error.to_string();
    let XlogError::ConstraintViolation {
        constraint_index,
        relation_name,
        witness_rows,
        details,
    } = error
    else {
        return PyRuntimeError::new_err(message);
    };
    let exception = ConstraintViolationError::new_err(message);
    let violation =
        ConstraintViolation::snapshot(py, constraint_index, relation_name, witness_rows, details);
    if let Err(failure) =
        violation.and_then(|value| exception.value(py).setattr("violation", value))
    {
        failure.set_cause(py, Some(exception));
        return failure;
    }
    exception
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlog_gpu::logic::LogicScalarValue;

    #[test]
    fn typed_rows_preserve_python_values_and_scalar_kinds() -> PyResult<()> {
        Python::initialize();
        Python::attach(|py| {
            let row = typed_row(
                py,
                vec![
                    LogicScalarValue::U64(u64::MAX),
                    LogicScalarValue::I64(i64::MIN),
                    LogicScalarValue::U32(u32::MAX),
                    LogicScalarValue::I32(i32::MIN),
                    LogicScalarValue::Bool(true),
                    LogicScalarValue::F32(1.25),
                    LogicScalarValue::F64(-2.5),
                    LogicScalarValue::Symbol("café".into()),
                ],
            )?;
            let tuple = row.bind(py);
            assert!(tuple.get_item(4)?.is_instance_of::<pyo3::types::PyBool>());
            let values = tuple.extract::<(u64, i64, u32, i32, bool, f32, f64, String)>()?;
            assert_eq!(
                values,
                (
                    u64::MAX,
                    i64::MIN,
                    u32::MAX,
                    i32::MIN,
                    true,
                    1.25,
                    -2.5,
                    "café".into()
                )
            );
            Ok(())
        })
    }

    #[test]
    fn suppressed_witness_payload_is_distinct_from_a_ground_constraint() -> PyResult<()> {
        Python::initialize();
        Python::attach(|py| {
            for (columns, rows, truncated) in [
                (vec!["X".to_owned()], Vec::new(), true),
                (Vec::new(), vec![Vec::new()], false),
            ] {
                let error = XlogError::ConstraintViolation {
                    constraint_index: 2,
                    relation_name: "__xlog_constraint_2".into(),
                    witness_rows: 1,
                    details: Some(Box::new(ConstraintViolationDetails {
                        body: None,
                        witness_columns: columns.clone(),
                        sample_rows: rows,
                        truncated,
                    })),
                };
                let message = error.to_string();
                let err = logic_error(py, error);
                assert!(err.is_instance_of::<ConstraintViolationError>(py));
                assert_eq!(err.value(py).str()?.to_str()?, message);
                let violation = err.value(py).getattr("violation")?;
                assert_eq!(violation.getattr("witness_count")?.extract::<usize>()?, 1);
                assert_eq!(
                    violation
                        .getattr("witness_columns")?
                        .extract::<Vec<String>>()?,
                    columns
                );
                assert_eq!(
                    violation.getattr("truncated")?.extract::<bool>()?,
                    truncated
                );
                let sample = violation.getattr("witnesses")?;
                let sample = sample.cast::<PyTuple>()?;
                if truncated {
                    assert!(sample.is_empty());
                } else {
                    assert_eq!(sample.len(), 1);
                    assert!(sample.get_item(0)?.cast::<PyTuple>()?.is_empty());
                }
                assert!(violation.setattr("truncated", !truncated).is_err());
                assert!(violation
                    .setattr("witness_columns", PyTuple::empty(py))
                    .is_err());
                assert!(violation.setattr("witnesses", PyTuple::empty(py)).is_err());
            }
            Ok(())
        })
    }
}
