//! Python snapshots of typed GPU rows and constraint rejection details.

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyInt, PyString, PyTuple};
use pyo3::IntoPyObjectExt;
use xlog_core::{ConstraintViolationDetails, ConstraintWitnessValue, ScalarType, XlogError};
use xlog_cuda::{CudaBuffer, CudaKernelProvider};
use xlog_gpu::logic::{DistinctConstraintKeySummary, ViolatedGpuConstraint, ViolatedRelationDelta};

use super::device::{DeviceBounds, DeviceColumn, DeviceRelation};
use crate::types;

pyo3::create_exception!(
    pyxlog,
    ConstraintViolationError,
    PyRuntimeError,
    "A logic constraint was violated. The violation attribute holds a read-only snapshot."
);

/// Counts and samples describe the projected rows of one constraint.
#[pyclass(frozen, get_all, module = "pyxlog._native")]
struct ConstraintViolation {
    index: usize,
    relation_name: String,
    body: Option<String>,
    witness_columns: Py<PyTuple>,
    witnesses: Py<PyTuple>,
    witness_count: usize,
    truncated: bool,
    device: Option<Py<DeviceRelation>>,
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<DeviceColumn>()?;
    module.add_class::<DeviceRelation>()?;
    module.add_class::<DeviceBounds>()?;
    module.add_class::<ConstraintKeys>()?;
    module.add_class::<ConstraintViolation>()?;
    module.add(
        "ConstraintViolationError",
        module.py().get_type::<ConstraintViolationError>(),
    )
}

fn typed_cell(py: Python<'_>, cell: ConstraintWitnessValue) -> PyResult<(ScalarType, Py<PyAny>)> {
    use ConstraintWitnessValue::*;
    Ok(match cell {
        U32(v) => (ScalarType::U32, v.into_py_any(py)?),
        U64(v) => (ScalarType::U64, v.into_py_any(py)?),
        I32(v) => (ScalarType::I32, v.into_py_any(py)?),
        I64(v) => (ScalarType::I64, v.into_py_any(py)?),
        F32(v) => (ScalarType::F32, v.into_py_any(py)?),
        F64(v) => (ScalarType::F64, v.into_py_any(py)?),
        Bool(v) => (ScalarType::Bool, v.into_py_any(py)?),
        Symbol(v) => (ScalarType::Symbol, v.into_py_any(py)?),
    })
}

pub(super) fn typed_row(
    py: Python<'_>,
    row: Vec<impl Into<ConstraintWitnessValue>>,
) -> PyResult<Py<PyTuple>> {
    let cells = row
        .into_iter()
        .map(|value| typed_cell(py, value.into()).map(|(_, item)| item))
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
            device: None,
        })
    }
}

pub(super) enum ConstraintKey {
    Position(usize),
    Variable(String),
}

/// All distinct values of one projection and the constraints that lack it.
#[pyclass(frozen, get_all, module = "pyxlog._native")]
pub(super) struct ConstraintKeys {
    values: Option<Py<PyTuple>>,
    scalar_types: Option<Py<PyTuple>>,
    device: Option<Py<DeviceRelation>>,
    unmatched_constraint_indices: Py<PyTuple>,
}

impl ConstraintKeys {
    fn from_values(py: Python<'_>, summary: DistinctConstraintKeySummary) -> PyResult<Self> {
        let cells = summary
            .distinct_values
            .into_iter()
            .map(|v| typed_cell(py, v))
            .collect::<PyResult<Vec<_>>>()?;
        let types = PyTuple::new(py, cells.iter().map(|(ty, _)| types::scalar_type_name(ty)))?;
        let values = PyTuple::new(py, cells.into_iter().map(|(_, item)| item))?;
        Ok(Self {
            values: Some(values.unbind()),
            scalar_types: Some(types.unbind()),
            device: None,
            unmatched_constraint_indices: PyTuple::new(py, summary.unmatched_constraint_indices)?
                .unbind(),
        })
    }
}

impl ConstraintKey {
    pub(super) fn parse(column: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(name) = column.cast::<PyString>() {
            let name = name.to_str()?;
            if name.trim().is_empty() {
                return Err(PyValueError::new_err(
                    "constraint_key requires a variable name",
                ));
            }
            return Ok(Self::Variable(name.to_owned()));
        }
        if column.is_instance_of::<PyInt>() && !column.is_instance_of::<PyBool>() {
            return column.extract().map(Self::Position);
        }
        Err(PyTypeError::new_err(
            "constraint_key must be a variable name or a nonnegative column index",
        ))
    }
}

enum Projection {
    Host(DistinctConstraintKeySummary),
    Keys(Option<CudaBuffer>, Vec<usize>),
    Witnesses(Vec<Option<CudaBuffer>>),
}

impl Projection {
    fn capture(
        provider: &CudaKernelProvider,
        rejected: &ViolatedRelationDelta,
        key: Option<ConstraintKey>,
        tensors: bool,
    ) -> xlog_core::Result<Option<Self>> {
        use ConstraintKey::{Position, Variable};
        Ok(Some(match (key, tensors) {
            (None, false) => return Ok(None),
            (Some(column), false) => Self::Host(match column {
                Position(i) => rejected.distinct_column_values(i)?,
                Variable(name) => rejected.distinct_column_values_by_name(&name)?,
            }),
            (Some(column), true) => {
                let (buffer, unmatched) = match column {
                    Position(i) => rejected.distinct_column_buffer_on_gpu(i)?,
                    Variable(name) => rejected.distinct_column_buffer_by_name_on_gpu(&name)?,
                };
                Self::Keys(buffer, unmatched)
            }
            (None, true) => {
                let store = rejected.prospective_derived_store();
                let mut buffers = Vec::with_capacity(rejected.violations().len());
                for v in rejected.violations() {
                    let buffer = if v.witness_columns.is_empty() {
                        None
                    } else {
                        let source = store.get(&v.relation_name).ok_or_else(|| {
                            XlogError::Execution(format!(
                                "Missing witness buffer for constraint {}",
                                v.constraint_index
                            ))
                        })?;
                        Some(provider.retain_buffer_shallow(source)?)
                    };
                    buffers.push(buffer);
                }
                Self::Witnesses(buffers)
            }
        }))
    }
}

fn metadata_only(v: &ViolatedGpuConstraint) -> Box<ConstraintViolationDetails> {
    let ground = v.witness_columns.is_empty();
    Box::new(ConstraintViolationDetails {
        body: v.body.clone(),
        witness_columns: v.witness_columns.clone(),
        sample_rows: if ground { vec![Vec::new()] } else { Vec::new() },
        truncated: !ground,
    })
}

struct BatchInspection {
    first_device: Option<Py<DeviceRelation>>,
    others: Vec<ConstraintViolation>,
    keys: Option<ConstraintKeys>,
}

impl BatchInspection {
    fn summaries(py: Python<'_>, rest: &[ViolatedGpuConstraint]) -> PyResult<Self> {
        let others = rest
            .iter()
            .map(|v| {
                ConstraintViolation::snapshot(
                    py,
                    v.constraint_index,
                    v.relation_name.clone(),
                    v.witness_rows,
                    Some(metadata_only(v)),
                )
            })
            .collect::<PyResult<_>>()?;
        Ok(Self {
            first_device: None,
            others,
            keys: None,
        })
    }

    fn attach(
        &mut self,
        py: Python<'_>,
        provider: &CudaKernelProvider,
        projection: Option<Projection>,
    ) -> PyResult<()> {
        let export = |buffer: Option<CudaBuffer>| {
            buffer
                .map(|buffer| DeviceRelation::from_buffer(py, provider, buffer))
                .transpose()
        };
        match projection {
            None => (),
            Some(Projection::Host(summary)) => {
                self.keys = Some(ConstraintKeys::from_values(py, summary)?)
            }
            Some(Projection::Keys(buffer, unmatched)) => {
                self.keys = Some(ConstraintKeys {
                    values: None,
                    scalar_types: None,
                    device: export(buffer)?,
                    unmatched_constraint_indices: PyTuple::new(py, unmatched)?.unbind(),
                });
            }
            Some(Projection::Witnesses(buffers)) => {
                let tables = buffers
                    .into_iter()
                    .map(export)
                    .collect::<PyResult<Vec<_>>>()?;
                let slots = std::iter::once(&mut self.first_device)
                    .chain(self.others.iter_mut().map(|v| &mut v.device));
                for (slot, table) in slots.zip(tables) {
                    *slot = table;
                }
            }
        }
        Ok(())
    }
}

/// Keep only the selected outputs. Release the staged store before exposing
/// writable DLPack data so sole ownership can be established without a copy.
pub(super) fn batch_error(
    py: Python<'_>,
    provider: &CudaKernelProvider,
    rejected: ViolatedRelationDelta,
    key: Option<ConstraintKey>,
    tensors: bool,
) -> PyErr {
    let Some((first, rest)) = rejected.violations().split_first() else {
        return PyRuntimeError::new_err("Empty constraint rejection");
    };
    let mut batch = match BatchInspection::summaries(py, rest) {
        Ok(batch) => batch,
        Err(failure) => return failure,
    };
    let projection = Projection::capture(provider, &rejected, key, tensors);
    let error = if tensors {
        let error = XlogError::ConstraintViolation {
            constraint_index: first.constraint_index,
            relation_name: first.relation_name.clone(),
            witness_rows: first.witness_rows,
            details: Some(metadata_only(first)),
        };
        drop(rejected);
        error
    } else {
        match rejected.into_error() {
            Ok(error) => error,
            Err(error) => return types::xlog_err(error),
        }
    };
    let result = projection
        .map_err(types::xlog_err)
        .and_then(|projection| batch.attach(py, provider, projection));
    let cause = violation_error(py, error, Some(batch));
    if let Err(failure) = result {
        failure.set_cause(py, Some(cause));
        return failure;
    }
    cause
}

pub(super) fn logic_error(py: Python<'_>, error: XlogError) -> PyErr {
    violation_error(py, error, None)
}

fn violation_error(py: Python<'_>, error: XlogError, batch: Option<BatchInspection>) -> PyErr {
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
    let attach = || -> PyResult<()> {
        let mut first = ConstraintViolation::snapshot(
            py,
            constraint_index,
            relation_name,
            witness_rows,
            details,
        )?;
        let exc = exception.value(py);
        if let Some(batch) = batch {
            first.device = batch.first_device;
            let first = Py::new(py, first)?;
            exc.setattr("violation", first.clone_ref(py))?;
            let mut all = Vec::with_capacity(1 + batch.others.len());
            all.push(first);
            for v in batch.others {
                all.push(Py::new(py, v)?);
            }
            exc.setattr("violations", PyTuple::new(py, all)?)?;
            exc.setattr("constraint_keys", batch.keys)?;
        } else {
            exc.setattr("violation", first)?;
            exc.setattr("violations", py.None())?;
            exc.setattr("constraint_keys", py.None())?;
        }
        Ok(())
    };
    if let Err(failure) = attach() {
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
    fn constraint_keys_validate_before_updates_are_parsed() -> PyResult<()> {
        Python::initialize();
        Python::attach(|py| {
            let name = PyString::new(py, "K");
            assert!(matches!(ConstraintKey::parse(&name)?, ConstraintKey::Variable(v) if v == "K"));
            let position = 0usize.into_py_any(py)?;
            assert!(matches!(
                ConstraintKey::parse(position.bind(py))?,
                ConstraintKey::Position(0)
            ));
            for invalid in [
                "  ".into_py_any(py)?,
                true.into_py_any(py)?,
                (-1i64).into_py_any(py)?,
                1.0f64.into_py_any(py)?,
            ] {
                assert!(ConstraintKey::parse(invalid.bind(py)).is_err());
            }
            Ok(())
        })
    }

    #[test]
    fn batch_error_preserves_typed_keys_identity_and_ground_rejections() -> PyResult<()> {
        Python::initialize();
        Python::attach(|py| {
            let keys = ConstraintKeys::from_values(
                py,
                DistinctConstraintKeySummary {
                    distinct_values: vec![
                        ConstraintWitnessValue::U32(1),
                        ConstraintWitnessValue::U64(1),
                        ConstraintWitnessValue::Bool(true),
                    ],
                    unmatched_constraint_indices: vec![3],
                },
            )?;
            let ground = ViolatedGpuConstraint {
                constraint_index: 3,
                relation_name: "__xlog_constraint_3".into(),
                body: None,
                witness_columns: Vec::new(),
                witness_rows: 1,
            };
            let other = ConstraintViolation::snapshot(
                py,
                ground.constraint_index,
                ground.relation_name.clone(),
                ground.witness_rows,
                Some(metadata_only(&ground)),
            )?;
            let error = XlogError::ConstraintViolation {
                constraint_index: 0,
                relation_name: "__xlog_constraint_0".into(),
                witness_rows: 300,
                details: Some(Box::new(ConstraintViolationDetails {
                    body: None,
                    witness_columns: vec!["K".to_owned()],
                    sample_rows: Vec::new(),
                    truncated: true,
                })),
            };
            let batch = BatchInspection {
                first_device: None,
                others: vec![other],
                keys: Some(keys),
            };
            let rejected = violation_error(py, error, Some(batch));
            let exc = rejected.value(py);
            let all = exc.getattr("violations")?.cast_into::<PyTuple>()?;
            assert_eq!(all.len(), 2);
            assert!(exc.getattr("violation")?.is(&all.get_item(0)?));
            let ground = all.get_item(1)?;
            assert_eq!(ground.getattr("index")?.extract::<usize>()?, 3);
            assert_eq!(
                ground.getattr("witnesses")?.extract::<Vec<Vec<u32>>>()?,
                vec![Vec::<u32>::new()]
            );
            assert!(!ground.getattr("truncated")?.extract::<bool>()?);
            let keys = exc.getattr("constraint_keys")?;
            let values = keys.getattr("values")?;
            assert_eq!(values.extract::<(u32, u64, bool)>()?, (1, 1, true));
            assert!(values.get_item(2)?.is_instance_of::<PyBool>());
            assert_eq!(
                keys.getattr("scalar_types")?.extract::<Vec<String>>()?,
                ["u32", "u64", "bool"]
            );
            assert_eq!(
                keys.getattr("unmatched_constraint_indices")?
                    .extract::<Vec<usize>>()?,
                [3]
            );
            assert!(keys.getattr("device")?.is_none());
            assert!(keys.setattr("values", PyTuple::empty(py)).is_err());
            Ok(())
        })
    }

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
                assert!(err.value(py).getattr("violations")?.is_none());
                assert!(err.value(py).getattr("constraint_keys")?.is_none());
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
