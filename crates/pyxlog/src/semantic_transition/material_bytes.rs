//! Immutable cold material and its original, pre-reserved producer allocation.

use super::*;
use pyo3::exceptions::PyBufferError;
use pyo3::ffi;
use std::ffi::{c_int, c_void};
use std::sync::Mutex;

struct OriginalMaterialBytes {
    payload: xlog_cuda::SemanticReplayLoadedMaterial,
    budget: xlog_cuda::SemanticReplayMaterialBudget,
    _metadata: xlog_cuda::SemanticReplayMaterialReservation,
}

pub(crate) fn python_instance_extent<T: pyo3::PyTypeInfo>(py: Python<'_>) -> PyResult<usize> {
    let class = T::type_object_raw(py);
    // SAFETY: PyTypeInfo supplies the live original type object while attached
    // to Python. Its fixed instance size includes the entire Rust pyclass.
    let extent = usize::try_from(unsafe { (*class).tp_basicsize })
        .map_err(|_| invalid("material class has an invalid instance extent"))?;
    // A garbage-collected instance also has CPython's two-word GC header.
    let gc = unsafe { ffi::PyType_HasFeature(class, ffi::Py_TPFLAGS_HAVE_GC) } != 0;
    let extent = extent
        .checked_add(if gc {
            2 * std::mem::size_of::<usize>()
        } else {
            0
        })
        .ok_or_else(|| invalid("material instance metadata extent overflow"))?;
    Ok(extent)
}

pub(crate) fn python_integer_extent(py: Python<'_>) -> PyResult<usize> {
    python_instance_extent::<pyo3::types::PyInt>(py)?
        .checked_add(std::mem::size_of::<u64>() * std::mem::size_of::<u32>())
        .ok_or_else(|| invalid("original integer metadata extent overflow"))
}

pub(super) fn reserve_python_material<T: pyo3::PyTypeInfo>(
    py: Python<'_>,
    budget: &xlog_cuda::SemanticReplayMaterialBudget,
) -> PyResult<xlog_cuda::SemanticReplayMaterialReservation> {
    reserve_material_metadata(budget, python_instance_extent::<T>(py)?)
}

pub(super) fn reserve_material_metadata(
    budget: &xlog_cuda::SemanticReplayMaterialBudget,
    extent: usize,
) -> PyResult<xlog_cuda::SemanticReplayMaterialReservation> {
    budget
        .reserve_auxiliary(
            u64::try_from(extent).map_err(|_| invalid("material metadata exceeds u64"))?,
        )
        .map_err(xlog_err)
}

fn reserve_material_owner(
    budget: &xlog_cuda::SemanticReplayMaterialBudget,
) -> PyResult<xlog_cuda::SemanticReplayMaterialReservation> {
    let extent = std::mem::size_of::<OriginalMaterialBytes>()
        .checked_add(2 * std::mem::size_of::<usize>())
        .ok_or_else(|| invalid("material owner metadata extent overflow"))?;
    reserve_material_metadata(budget, extent)
}

#[pyclass(name = "SemanticMaterialBytes", module = "pyxlog._native", frozen)]
pub(crate) struct PySemanticMaterialBytes {
    original: Arc<OriginalMaterialBytes>,
    range: std::ops::Range<usize>,
    _metadata: xlog_cuda::SemanticReplayMaterialReservation,
}

impl PySemanticMaterialBytes {
    pub(super) fn from_native(
        py: Python<'_>,
        payload: xlog_cuda::SemanticReplayLoadedMaterial,
        budget: &xlog_cuda::SemanticReplayMaterialBudget,
    ) -> PyResult<Self> {
        payload.require_budget(budget).map_err(xlog_err)?;
        let owner_metadata = reserve_material_owner(budget)?;
        let view_metadata = reserve_python_material::<Self>(py, budget)?;
        let extent = payload.as_bytes().len();
        Ok(Self {
            original: Arc::new(OriginalMaterialBytes {
                payload,
                budget: budget.clone(),
                _metadata: owner_metadata,
            }),
            range: 0..extent,
            _metadata: view_metadata,
        })
    }

    pub(super) fn as_bytes(&self) -> &[u8] {
        &self.original.payload.as_bytes()[self.range.clone()]
    }

    pub(super) fn original_loaded(
        &self,
        budget: &xlog_cuda::SemanticReplayMaterialBudget,
    ) -> PyResult<xlog_cuda::SemanticReplayLoadedMaterial> {
        self.original
            .payload
            .require_budget(budget)
            .map_err(xlog_err)?;
        self.original
            .payload
            .slice_payload(self.range.clone())
            .map_err(xlog_err)
    }
}

#[pymethods]
impl PySemanticMaterialBytes {
    fn __len__(&self) -> usize {
        self.as_bytes().len()
    }

    fn reserve_read_workspace(
        &self,
        py: Python<'_>,
        allocation_bytes: u64,
    ) -> PyResult<Py<material_owner::PySemanticMaterialReadWorkspace>> {
        material_owner::prepare_material_read_workspace(
            py,
            self.original_loaded(&self.original.budget)?,
            &self.original.budget,
            allocation_bytes,
        )
    }

    fn slice(&self, py: Python<'_>, begin: usize, end: usize) -> PyResult<Py<Self>> {
        if begin > end || end > self.range.len() {
            return Err(invalid("material slice exceeds its original extent"));
        }
        let metadata = reserve_python_material::<Self>(py, &self.original.budget)?;
        Py::new(
            py,
            Self {
                original: Arc::clone(&self.original),
                range: (self.range.start + begin)..(self.range.start + end),
                _metadata: metadata,
            },
        )
    }

    fn range_equals(
        &self,
        py: Python<'_>,
        begin: usize,
        end: usize,
        source: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        if begin > end || end > self.range.len() {
            return Err(invalid("material comparison exceeds its original extent"));
        }
        with_readonly_material_buffer(py, source, |source| {
            Ok(self.as_bytes()[begin..end] == *source)
        })
    }

    // SAFETY: the immutable native allocation cannot be resized or mutated.
    // FillInfo retains the exporter in view.obj; every memoryview and slice
    // therefore keeps the same original allocation and byte receipt alive.
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("material buffer view is null"));
        }
        let material = slf.borrow();
        let bytes = material.as_bytes();
        let extent = isize::try_from(bytes.len())
            .map_err(|_| PyBufferError::new_err("material buffer exceeds Python extent"))?;
        let status = unsafe {
            ffi::PyBuffer_FillInfo(
                view,
                slf.as_ptr(),
                bytes.as_ptr().cast::<c_void>().cast_mut(),
                extent,
                1,
                flags,
            )
        };
        if status != 0 {
            return Err(PyErr::fetch(slf.py()));
        }
        Ok(())
    }
}

struct OriginalMaterialWrite {
    output: Option<xlog_cuda::SemanticReplayMaterialOutput>,
    owner_metadata: Option<xlog_cuda::SemanticReplayMaterialReservation>,
    sealed: Option<Arc<OriginalMaterialBytes>>,
    handoff: Option<Py<PySemanticMaterialBytes>>,
}

pub(super) struct OriginalMaterialScratch {
    native: xlog_cuda::SemanticReplayMaterialScratch,
    _metadata: xlog_cuda::SemanticReplayMaterialReservation,
}

pub(super) fn prepare_material_scratch(
    budget: &xlog_cuda::SemanticReplayMaterialBudget,
    working_bytes: u64,
) -> PyResult<Arc<OriginalMaterialScratch>> {
    let native = budget
        .prepare_material_scratch(working_bytes)
        .map_err(xlog_err)?;
    retain_material_scratch(budget, native)
}

fn retain_material_scratch(
    budget: &xlog_cuda::SemanticReplayMaterialBudget,
    native: xlog_cuda::SemanticReplayMaterialScratch,
) -> PyResult<Arc<OriginalMaterialScratch>> {
    let metadata = reserve_material_metadata(
        budget,
        std::mem::size_of::<OriginalMaterialScratch>() + 2 * std::mem::size_of::<usize>(),
    )?;
    Ok(Arc::new(OriginalMaterialScratch {
        native,
        _metadata: metadata,
    }))
}

#[pyclass(name = "SemanticMaterialWriter", module = "pyxlog._native", unsendable)]
pub(crate) struct PySemanticMaterialWriter {
    original: Mutex<OriginalMaterialWrite>,
    scratch: Mutex<Option<Arc<OriginalMaterialScratch>>>,
    budget: xlog_cuda::SemanticReplayMaterialBudget,
    _metadata: xlog_cuda::SemanticReplayMaterialReservation,
}

impl PySemanticMaterialWriter {
    fn reserve_metadata(
        py: Python<'_>,
        budget: &xlog_cuda::SemanticReplayMaterialBudget,
    ) -> PyResult<xlog_cuda::SemanticReplayMaterialReservation> {
        let extent = python_instance_extent::<Self>(py)?;
        reserve_material_metadata(budget, extent)
    }

    fn activate_original_output(&self) -> PyResult<()> {
        let original = self
            .original
            .lock()
            .map_err(|_| invalid("material writer custody is poisoned"))?;
        if original.output.is_some() {
            if let Some(scratch) = self
                .scratch
                .lock()
                .map_err(|_| invalid("material scratch custody is poisoned"))?
                .as_ref()
            {
                scratch.native.enter_codec_workspace().map_err(xlog_err)?;
            }
            return Ok(());
        }
        Err(invalid("material writer has no original output"))
    }

    pub(super) fn prepare(
        py: Python<'_>,
        budget: &xlog_cuda::SemanticReplayMaterialBudget,
        capacity: usize,
        working_bytes: u64,
    ) -> PyResult<Py<Self>> {
        let scratch = prepare_material_scratch(budget, working_bytes)?;
        let owner_metadata = reserve_material_owner(budget)?;
        let metadata = Self::reserve_metadata(py, budget)?;
        let output = budget.prepare_material_output(capacity).map_err(xlog_err)?;
        Py::new(
            py,
            Self {
                original: Mutex::new(OriginalMaterialWrite {
                    output: Some(output),
                    owner_metadata: Some(owner_metadata),
                    sealed: None,
                    handoff: None,
                }),
                scratch: Mutex::new(Some(scratch)),
                budget: budget.clone(),
                _metadata: metadata,
            },
        )
    }

    fn original_output(&self) -> PyResult<xlog_cuda::SemanticReplayMaterialOutput> {
        Ok(self
            .original
            .lock()
            .map_err(|_| invalid("material writer custody is poisoned"))?
            .output
            .as_ref()
            .ok_or_else(|| invalid("material writer requires its original admitted activation"))?
            .clone())
    }

    pub(super) fn complete_producer(&self) -> PyResult<()> {
        if self
            .original
            .lock()
            .map_err(|_| invalid("material writer custody is poisoned"))?
            .sealed
            .is_none()
        {
            return Err(invalid(
                "material producer has not sealed its original output",
            ));
        }
        let scratch = self
            .scratch
            .lock()
            .map_err(|_| invalid("material scratch custody is poisoned"))?
            .take();
        drop(scratch);
        Ok(())
    }

    pub(super) fn require_output(&self, output: &PySemanticMaterialBytes) -> PyResult<()> {
        let original = self
            .original
            .lock()
            .map_err(|_| invalid("material writer custody is poisoned"))?;
        if original.sealed.as_ref().is_none_or(|sealed| {
            !Arc::ptr_eq(sealed, &output.original)
                || output.range != (0..sealed.payload.as_bytes().len())
        }) {
            return Err(invalid(
                "material producer returned a different original output",
            ));
        }
        Ok(())
    }

    pub(super) fn require_sealed_material(
        &self,
        py: Python<'_>,
        payload: &Bound<'_, PyAny>,
    ) -> PyResult<xlog_cuda::SemanticReplayLoadedMaterial> {
        if !payload.is_exact_instance_of::<PySemanticMaterialBytes>() {
            return Err(invalid(
                "material producer must return its original sealed carrier",
            ));
        }
        let original = self
            .original
            .lock()
            .map_err(|_| invalid("material writer custody is poisoned"))?;
        if original
            .handoff
            .as_ref()
            .is_none_or(|handoff| !handoff.bind(py).as_any().is(payload))
        {
            return Err(invalid(
                "material producer returned a different sealed object",
            ));
        }
        drop(original);
        let material = payload.extract::<PyRef<'_, PySemanticMaterialBytes>>()?;
        self.require_output(&material)?;
        material.original_loaded(&self.budget)
    }
}

struct OriginalBorrowedBuffer<'a>(&'a mut ffi::Py_buffer);

impl Drop for OriginalBorrowedBuffer<'_> {
    fn drop(&mut self) {
        // SAFETY: successful GetBuffer initialized this original stable stack
        // view; this guard is its sole release owner.
        unsafe { ffi::PyBuffer_Release(self.0) };
    }
}

fn with_readonly_material_buffer<T>(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    read: impl FnOnce(&[u8]) -> PyResult<T>,
) -> PyResult<T> {
    let mut storage = std::mem::MaybeUninit::<ffi::Py_buffer>::zeroed();
    // SAFETY: storage remains at this stack address until ReleaseBuffer.
    // GetBuffer acquires the original exporter; no borrowed data escapes.
    if unsafe {
        ffi::PyObject_GetBuffer(source.as_ptr(), storage.as_mut_ptr(), ffi::PyBUF_CONTIG_RO)
    } != 0
    {
        return Err(PyErr::fetch(py));
    }
    // SAFETY: GetBuffer succeeded and fully initialized this view.
    let buffer = OriginalBorrowedBuffer(unsafe { storage.assume_init_mut() });
    if buffer.0.readonly == 0 || buffer.0.itemsize != 1 || buffer.0.ndim != 1 || buffer.0.len < 0 {
        return Err(PyBufferError::new_err(
            "material access requires a read-only contiguous byte buffer",
        ));
    }
    let length =
        usize::try_from(buffer.0.len).map_err(|_| invalid("material buffer exceeds this host"))?;
    let source = if length == 0 {
        &[]
    } else {
        if buffer.0.buf.is_null() {
            return Err(PyBufferError::new_err(
                "material access has no original buffer",
            ));
        }
        // SAFETY: CONTIG_RO supplies this initialized source span while the
        // original exporter remains acquired by the sole release guard.
        unsafe { std::slice::from_raw_parts(buffer.0.buf.cast::<u8>(), length) }
    };
    let result = read(source);
    drop(buffer);
    result
}

#[pymethods]
impl PySemanticMaterialWriter {
    fn declare_spans(
        &self,
        _py: Python<'_>,
        extent: usize,
        spans: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.activate_original_output()?;
        if !spans.is_exact_instance_of::<PyTuple>() {
            return Err(invalid("material spans require an exact immutable tuple"));
        }
        let declared = spans.cast::<PyTuple>()?;
        let metadata_extent = declared
            .len()
            .checked_mul(std::mem::size_of::<(usize, usize)>())
            .and_then(|size| size.checked_add(std::mem::size_of::<Vec<(usize, usize)>>()))
            .ok_or_else(|| invalid("material span metadata extent overflow"))?;
        let _metadata = reserve_material_metadata(&self.budget, metadata_extent)?;
        let mut roster = Vec::new();
        roster
            .try_reserve_exact(declared.len())
            .map_err(|_| invalid("material span allocation failed"))?;
        for entry in declared.iter() {
            if !entry.is_exact_instance_of::<PyTuple>() {
                return Err(invalid("material span requires an exact immutable pair"));
            }
            let entry = entry.cast::<PyTuple>()?;
            if entry.len() != 2 {
                return Err(invalid("material span requires begin and end"));
            }
            let begin = entry.get_item(0)?;
            let end = entry.get_item(1)?;
            if !begin.is_exact_instance_of::<pyo3::types::PyInt>()
                || !end.is_exact_instance_of::<pyo3::types::PyInt>()
            {
                return Err(invalid(
                    "material span offsets require exact nonnegative integers",
                ));
            }
            roster.push((begin.extract::<usize>()?, end.extract::<usize>()?));
        }
        self.original_output()?
            .declare_spans(extent, &roster)
            .map_err(xlog_err)
    }

    fn write(&self, py: Python<'_>, offset: usize, source: &Bound<'_, PyAny>) -> PyResult<()> {
        with_readonly_material_buffer(py, source, |source| {
            self.original_output()?
                .write_model(offset, source)
                .map_err(xlog_err)
        })
    }

    fn seal(&self, py: Python<'_>) -> PyResult<Py<PySemanticMaterialBytes>> {
        let view_metadata = reserve_python_material::<PySemanticMaterialBytes>(py, &self.budget)?;
        let sealed = {
            let mut original = self
                .original
                .lock()
                .map_err(|_| invalid("material writer custody is poisoned"))?;
            if original.handoff.is_some() {
                return Err(invalid(
                    "material writer has already sealed its original output",
                ));
            }
            if original.sealed.is_none() {
                let payload = original
                    .output
                    .as_ref()
                    .ok_or_else(|| invalid("material writer has no original output"))?
                    .seal_model()
                    .map_err(xlog_err)?;
                let metadata = original.owner_metadata.take().ok_or_else(|| {
                    invalid("material writer lost its original owner metadata receipt")
                })?;
                original.sealed = Some(Arc::new(OriginalMaterialBytes {
                    payload,
                    budget: self.budget.clone(),
                    _metadata: metadata,
                }));
            }
            Arc::clone(
                original
                    .sealed
                    .as_ref()
                    .expect("retained original sealed output"),
            )
        };
        let extent = sealed.payload.as_bytes().len();
        let result = Py::new(
            py,
            PySemanticMaterialBytes {
                original: sealed,
                range: 0..extent,
                _metadata: view_metadata,
            },
        )?;
        self.original
            .lock()
            .map_err(|_| invalid("material writer custody is poisoned"))?
            .handoff = Some(result.clone_ref(py));
        Ok(result)
    }
}
