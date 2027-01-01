//! Stream-ordered DLPack views of GPU results owned by the recipient.

use std::collections::HashSet;
use std::sync::Arc;

use pyo3::exceptions::{PyBufferError, PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySequence, PyTuple};
use xlog_core::{ScalarType, Schema};
use xlog_cuda::{
    dlpack::{DlpackStreamTensor, K_DLCUDA},
    CudaBuffer, CudaKernelProvider, DlpackTable,
};
use xlog_runtime::RelationStore;

use crate::{
    dlpack_capsule_from_tensor, take_dlpack_pointer_guarded, types, LogicRelationSession,
    DLPACK_CUDA_LEGACY_DEFAULT_STREAM,
};

/// One CUDA column, or the logical row count of its table.
#[pyclass(frozen, module = "pyxlog._native")]
pub(crate) struct DeviceColumn {
    table: Arc<DlpackTable>,
    index: Option<usize>,
    ordinal: usize,
    #[pyo3(get)]
    scalar_type: String,
    #[pyo3(get)]
    shape: (u64,),
}

fn consumer_stream(stream: Option<i64>) -> PyResult<u64> {
    match stream {
        None | Some(DLPACK_CUDA_LEGACY_DEFAULT_STREAM) => Ok(0),
        Some(-1) => Err(PyBufferError::new_err(
            "A consumer stream is required to order outstanding CUDA writes",
        )),
        Some(value) if value >= 2 => Ok(value as u64),
        _ => Err(PyValueError::new_err("Invalid DLPack CUDA stream")),
    }
}

impl DeviceColumn {
    /// Preserve the live count when another XLOG operation takes this column.
    pub(crate) fn retain_buffer(&self) -> PyResult<CudaBuffer> {
        let index = self
            .index
            .ok_or_else(|| PyValueError::new_err("Expected a data column, received a row count"))?;
        self.table
            .retain_owned_column(index)
            .map_err(types::xlog_err)
    }
}

#[pymethods]
impl DeviceColumn {
    fn __dlpack_device__(&self) -> (i32, usize) {
        (K_DLCUDA, self.ordinal)
    }

    /// Issue a new single-use capsule. The producer uses the unversioned DLPack ABI.
    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__(
        &self,
        py: Python<'_>,
        stream: Option<i64>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, usize)>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        // max_version describes the consumer. This exporter supports DLManagedTensor.
        let _ = max_version;
        if copy == Some(true) || dl_device.is_some_and(|d| d != self.__dlpack_device__()) {
            return Err(PyBufferError::new_err(
                "DLPack export requires a view on the original CUDA device",
            ));
        }
        let stream = consumer_stream(stream)?;
        let tensor = match self.index {
            Some(i) => self.table.column_capacity_for_stream(i, stream),
            None => self.table.logical_row_count_tensor_for_stream(stream),
        }
        .map_err(types::xlog_err)?;
        dlpack_capsule_from_tensor(py, tensor)
    }
}

/// Column buffers of fixed capacity and a one-element u32 logical count on CUDA.
/// Only the prefix selected by row_count is valid.
#[pyclass(frozen, get_all, module = "pyxlog._native")]
pub(super) struct DeviceRelation {
    capacity: u64,
    columns: Py<PyTuple>,
    row_count: Py<DeviceColumn>,
}

impl DeviceRelation {
    pub(super) fn from_buffer(
        py: Python<'_>,
        provider: &CudaKernelProvider,
        buffer: CudaBuffer,
    ) -> PyResult<Py<Self>> {
        // A DLPack consumer may write either the payload or the row count.
        // Detach from surviving session and sibling storage before publishing.
        let buffer = if buffer.has_shared_storage() {
            provider.clone_buffer(&buffer).map_err(types::xlog_err)?
        } else {
            buffer
        };
        Self::wrap_buffer(py, provider, buffer)
    }

    fn wrap_buffer(
        py: Python<'_>,
        provider: &CudaKernelProvider,
        buffer: CudaBuffer,
    ) -> PyResult<Py<Self>> {
        let capacity = buffer.num_rows();
        let (columns, row_count) = device_columns(py, provider, buffer)?;
        Py::new(
            py,
            Self {
                capacity,
                columns: PyTuple::new(py, columns)?.unbind(),
                row_count,
            },
        )
    }
}

/// Wrap caller-owned storage. The caller must detach any writable aliases.
pub(crate) fn device_columns(
    py: Python<'_>,
    provider: &CudaKernelProvider,
    buffer: CudaBuffer,
) -> PyResult<(Vec<Py<DeviceColumn>>, Py<DeviceColumn>)> {
    let ordinal = provider.device().ordinal();
    let capacity = buffer.num_rows();
    let schema = buffer.schema().clone();
    let table = Arc::new(provider.to_dlpack_table(buffer));
    let column = |index, scalar_type, length| {
        Py::new(
            py,
            DeviceColumn {
                table: table.clone(),
                index,
                ordinal,
                scalar_type: types::scalar_type_name(scalar_type),
                shape: (length,),
            },
        )
    };
    let columns = schema
        .columns
        .iter()
        .enumerate()
        .map(|(i, (_, ty))| column(Some(i), ty, capacity))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((columns, column(None, &ScalarType::U32, 1)?))
}

/// Read-only arguments and deletions never enter the stored relation. A
/// replacement always needs independent storage. An insertion must also
/// detach native views, which a singleton union can otherwise retain.
#[derive(Clone, Copy)]
pub(super) enum RelationInput {
    Argument,
    Replacement,
    Insert,
    Delete,
}

impl RelationInput {
    pub(super) fn import(
        self,
        provider: &CudaKernelProvider,
        schema: &Schema,
        name: &str,
        input: &Bound<'_, PyAny>,
    ) -> PyResult<CudaBuffer> {
        if let Ok(relation) = input.cast::<DeviceRelation>() {
            let relation = relation.get();
            let table = &relation.row_count.get().table;
            let indices = (0..relation.columns.bind(input.py()).len()).collect::<Vec<_>>();
            return self.import_table(provider, schema, table, &indices);
        }

        let seq = input.cast::<PySequence>().map_err(|_| {
            let label = match self {
                Self::Argument => format!("Input relation {name}"),
                Self::Replacement => format!("Relation {name}"),
                Self::Insert | Self::Delete => format!("Relation {name} delta"),
            };
            PyValueError::new_err(format!("{label} must be a sequence of DLPack columns"))
        })?;
        let items = checked_columns(seq, schema.arity())?;
        if let Some((table, indices)) = shared_projection(&items) {
            return self.import_table(provider, schema, table, &indices);
        }

        let stream = provider.device().inner().stream().cu_stream() as u64;
        let tensors = items
            .iter()
            .zip(&schema.columns)
            .map(|(item, column)| input_tensor(provider, item, column, stream))
            .collect::<PyResult<_>>()?;
        let buffer = provider
            .from_dlpack_tensors_with_schema_for_stream(schema.clone(), tensors, stream)
            .map_err(types::xlog_err)?;
        if matches!(self, Self::Replacement) {
            return provider.clone_buffer(&buffer).map_err(types::xlog_err);
        }
        Ok(buffer)
    }

    fn import_table(
        self,
        provider: &CudaKernelProvider,
        schema: &Schema,
        table: &DlpackTable,
        indices: &[usize],
    ) -> PyResult<CudaBuffer> {
        let view = provider
            .from_dlpack_table_with_schema(schema.clone(), table, indices)
            .map_err(types::xlog_err)?;
        // A DLPack recipient can write the count. Validate it once before
        // accepting any input, even a replacement with no provenance rows.
        provider
            .validated_logical_row_count(&view)
            .map_err(types::xlog_err)?;
        if matches!(self, Self::Replacement | Self::Insert) {
            return provider.clone_buffer(&view).map_err(types::xlog_err);
        }
        Ok(view)
    }
}

fn checked_columns<'py>(
    seq: &Bound<'py, PySequence>,
    expected_arity: usize,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let mut iterator = seq.try_iter()?;
    let mut items = Vec::with_capacity(expected_arity);
    for column in 0..expected_arity {
        let item = iterator.next().transpose()?.ok_or_else(|| {
            PyRuntimeError::new_err(format!(
                "Schema arity {expected_arity} does not match tensor count {column}"
            ))
        })?;
        items.push(item);
    }
    if iterator.next().transpose()?.is_some() {
        return Err(PyRuntimeError::new_err(format!(
            "Schema arity {expected_arity} does not match tensor count greater than {expected_arity}"
        )));
    }
    Ok(items)
}

fn shared_projection<'a>(items: &'a [Bound<'_, PyAny>]) -> Option<(&'a DlpackTable, Vec<usize>)> {
    let table = &items.first()?.cast::<DeviceColumn>().ok()?.get().table;
    let mut indices = Vec::with_capacity(items.len());
    for item in items {
        let column = item.cast::<DeviceColumn>().ok()?.get();
        if !Arc::ptr_eq(table, &column.table) {
            return None;
        }
        indices.push(column.index?);
    }
    Some((table, indices))
}

// Independent producers have no common device count. Expose each native
// data column at its live length so the DLPack importer checks equal lengths.
fn input_tensor(
    provider: &CudaKernelProvider,
    item: &Bound<'_, PyAny>,
    target: &(String, ScalarType),
    stream: u64,
) -> PyResult<DlpackStreamTensor> {
    let native = item.cast::<DeviceColumn>().ok().map(|column| column.get());
    let ptr = if let Some((column, index)) = native.and_then(|c| c.index.map(|i| (c, i))) {
        let view = provider
            .from_dlpack_table_with_schema(
                Schema::new(vec![target.clone()]),
                &column.table,
                &[index],
            )
            .map_err(types::xlog_err)?;
        provider
            .to_dlpack_table(view)
            .column_for_stream(0, stream)
            .map_err(types::xlog_err)?
            .into_raw()
    } else {
        let consumer = if stream == 0 {
            DLPACK_CUDA_LEGACY_DEFAULT_STREAM
        } else {
            i64::try_from(stream).map_err(|_| PyValueError::new_err("Invalid CUDA stream"))?
        };
        take_dlpack_pointer_guarded(item, consumer, &|| Ok(()))?
    };
    // SAFETY: each branch transfers one owner with producer writes ordered
    // onto the provider stream. A raw capsule must already carry that order.
    Ok(unsafe { DlpackStreamTensor::from_raw(ptr, stream) })
}

/// Device-resident lower (true) and upper (possible) relation bounds.
/// The same table represents both bounds for a two-valued plan.
#[pyclass(frozen, get_all, module = "pyxlog._native")]
pub(super) struct DeviceBounds {
    lower: Py<DeviceRelation>,
    upper: Py<DeviceRelation>,
}

#[pymethods]
impl LogicRelationSession {
    /// Compute the undefined rows on CUDA and keep the evaluated snapshot.
    /// Certified sorted sets keep their logical counts on the device.
    /// Sorting other inputs may read counts before the difference runs.
    fn undefined_buffer(&self, py: Python<'_>, predicate: &str) -> PyResult<Py<DeviceRelation>> {
        let snapshot = self.evaluated_snapshot()?;
        let schema = self.device_predicate_schema(predicate)?;
        let provider = &self.provider;
        let mut buffer = py
            .detach(|| match snapshot.undefined_buffer(provider, predicate)? {
                Some(buffer) => Ok(buffer),
                None => provider.create_empty_buffer(schema.clone()),
            })
            .map_err(types::xlog_err)?;
        // Compaction can reserve the whole upper bound but fill only a prefix.
        // Hide unused capacity whenever the exact count is already available.
        if let Some(rows) = buffer.cached_row_count() {
            if u64::from(rows) < buffer.num_rows() {
                buffer.set_row_capacity(u64::from(rows));
            }
        }
        DeviceRelation::from_buffer(py, provider, buffer)
    }

    /// Transfer selected bounds out of the evaluated snapshot. The base is retained.
    /// A shared allocation requires explicit permission to copy on this GPU.
    #[pyo3(signature = (predicates, *, copy_shared=false))]
    fn take_device_bounds(
        &mut self,
        py: Python<'_>,
        predicates: Vec<String>,
        copy_shared: bool,
    ) -> PyResult<Py<PyDict>> {
        let snapshot = self.evaluated_snapshot()?;
        if predicates.is_empty() {
            return Err(PyValueError::new_err("Specify at least one predicate"));
        }
        let mut seen = HashSet::with_capacity(predicates.len());
        for name in &predicates {
            self.device_predicate_schema(name)?;
            if !seen.insert(name) {
                return Err(PyValueError::new_err(format!(
                    "Repeated predicate '{name}'"
                )));
            }
            if !copy_shared && snapshot.has_shared_relation(name) {
                return Err(PyBufferError::new_err(format!(
                    "Predicate '{name}' shares device storage. Pass copy_shared=True to copy shared buffers"
                )));
            }
        }

        // Retain selected allocations until the complete Python result exists.
        // On error the temporary handles drop and the original snapshot stays live.
        let result = PyDict::new(py);
        for name in &predicates {
            let lower = self.prepare_device_bound(py, snapshot.as_relation_store(), name)?;
            let upper = if snapshot.is_three_valued() {
                self.prepare_device_bound(py, snapshot.upper_relation_store(), name)?
            } else {
                lower.clone_ref(py)
            };
            result.set_item(name, Py::new(py, DeviceBounds { lower, upper })?)?;
        }
        // No writable view escapes while the snapshot is still reusable.
        self.evaluation_store = None;
        Ok(result.unbind())
    }
}

impl LogicRelationSession {
    fn device_predicate_schema(&self, name: &str) -> PyResult<&xlog_core::Schema> {
        self.program
            .schema(name)
            .filter(|_| !name.starts_with("__"))
            .ok_or_else(|| PyKeyError::new_err(format!("Unknown predicate '{name}'")))
    }

    fn prepare_device_bound(
        &self,
        py: Python<'_>,
        store: &RelationStore,
        name: &str,
    ) -> PyResult<Py<DeviceRelation>> {
        let source = store.get(name).ok_or_else(|| {
            PyKeyError::new_err(format!("No materialized bound for predicate '{name}'"))
        })?;
        let buffer = if source.has_shared_storage() {
            self.provider.clone_buffer(source)
        } else {
            self.provider.retain_buffer_shallow(source)
        }
        .map_err(types::xlog_err)?;
        DeviceRelation::wrap_buffer(py, &self.provider, buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlpack_cuda_consumer_streams_are_translated_before_export() {
        Python::initialize();
        Python::attach(|py| {
            assert_eq!(consumer_stream(None).unwrap(), 0);
            assert_eq!(consumer_stream(Some(1)).unwrap(), 0);
            assert_eq!(consumer_stream(Some(2)).unwrap(), 2);
            assert_eq!(consumer_stream(Some(99123)).unwrap(), 99123);
            assert!(consumer_stream(Some(-1))
                .unwrap_err()
                .is_instance_of::<PyBufferError>(py));
            for invalid in [0, -2, i64::MIN] {
                assert!(consumer_stream(Some(invalid))
                    .unwrap_err()
                    .is_instance_of::<PyValueError>(py));
            }
        });
    }
}
