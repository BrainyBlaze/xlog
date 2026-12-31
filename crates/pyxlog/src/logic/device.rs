//! Stream-ordered DLPack views of GPU results owned by the recipient.

use std::sync::Arc;

use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use xlog_core::ScalarType;
use xlog_cuda::{dlpack::K_DLCUDA, CudaBuffer, CudaKernelProvider, DlpackTable};

use crate::{dlpack_capsule_from_tensor, types, DLPACK_CUDA_LEGACY_DEFAULT_STREAM};

/// One CUDA column, or the logical row count of its table.
#[pyclass(frozen, module = "pyxlog._native")]
pub(super) struct DeviceColumn {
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
        Py::new(
            py,
            Self {
                capacity,
                columns: PyTuple::new(py, columns)?.unbind(),
                row_count: column(None, &ScalarType::U32, 1)?,
            },
        )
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
