//! DLPack interop for zero-copy GPU exchange.
//!
//! This module provides a minimal DLPack implementation for exporting XLOG GPU
//! buffers to other ecosystems (e.g., Python cuDF) without device↔host copies.

use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use cudarc::driver::{result, sys};
use xlog_core::{Result, ScalarType, Schema, XlogError};

use crate::device_runtime::{Access, ResourceResult};
use crate::memory::{
    validate_logical_row_count, with_memory_access, CudaBuffer, CudaColumn, DeviceMemoryAccess,
    DeviceRead,
};
use crate::provider::CudaKernelProvider;
use crate::{CudaDevice, CudaStream};

pub type DLDeviceType = i32;

pub const K_DLCPU: DLDeviceType = 1;
pub const K_DLCUDA: DLDeviceType = 2;

pub type DLDataTypeCode = u8;
pub const K_DLINT: DLDataTypeCode = 0;
pub const K_DLUINT: DLDataTypeCode = 1;
pub const K_DLFLOAT: DLDataTypeCode = 2;
pub const K_DLBOOL: DLDataTypeCode = 6;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DLDevice {
    pub device_type: DLDeviceType,
    pub device_id: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DLDataType {
    pub code: DLDataTypeCode,
    pub bits: u8,
    pub lanes: u16,
}

#[repr(C)]
#[derive(Debug)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

pub type DLDeleter = Option<unsafe extern "C" fn(*mut DLManagedTensor)>;

#[repr(C)]
#[derive(Debug)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: DLDeleter,
}

struct DlpackCtx {
    _buffer: Arc<CudaBuffer>,
    shape: Box<[i64]>,
}

unsafe extern "C" fn dlpack_deleter(ptr: *mut DLManagedTensor) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: ptr is non-null (checked above); manager_ctx was set from a Box<DlpackCtx> raw pointer
    let ctx_ptr = unsafe { (*ptr).manager_ctx as *mut DlpackCtx };
    if !ctx_ptr.is_null() {
        // SAFETY: ctx_ptr was originally created via Box::into_raw; we are the sole owner
        unsafe {
            drop(Box::from_raw(ctx_ptr));
        }
    }
    // SAFETY: ptr was originally created via Box::into_raw in DlpackManagedTensor::into_raw; we are the sole owner
    unsafe {
        drop(Box::from_raw(ptr));
    }
}

fn scalar_to_dl_dtype(ty: ScalarType) -> DLDataType {
    match ty {
        ScalarType::U32 | ScalarType::Symbol => DLDataType {
            code: K_DLUINT,
            bits: 32,
            lanes: 1,
        },
        ScalarType::U64 => DLDataType {
            code: K_DLUINT,
            bits: 64,
            lanes: 1,
        },
        ScalarType::I32 => DLDataType {
            code: K_DLINT,
            bits: 32,
            lanes: 1,
        },
        ScalarType::I64 => DLDataType {
            code: K_DLINT,
            bits: 64,
            lanes: 1,
        },
        ScalarType::F32 => DLDataType {
            code: K_DLFLOAT,
            bits: 32,
            lanes: 1,
        },
        ScalarType::F64 => DLDataType {
            code: K_DLFLOAT,
            bits: 64,
            lanes: 1,
        },
        ScalarType::Bool => DLDataType {
            code: K_DLBOOL,
            bits: 8,
            lanes: 1,
        },
    }
}

fn dl_dtype_to_scalar(dtype: DLDataType) -> Result<ScalarType> {
    if dtype.lanes != 1 {
        return Err(XlogError::Kernel(format!(
            "Unsupported DLPack dtype lanes {} (expected 1)",
            dtype.lanes
        )));
    }
    match (dtype.code, dtype.bits) {
        (K_DLUINT, 32) => Ok(ScalarType::U32),
        (K_DLUINT, 64) => Ok(ScalarType::U64),
        (K_DLINT, 32) => Ok(ScalarType::I32),
        (K_DLINT, 64) => Ok(ScalarType::I64),
        (K_DLFLOAT, 32) => Ok(ScalarType::F32),
        (K_DLFLOAT, 64) => Ok(ScalarType::F64),
        // XLOG represents bool as one byte per row today (not bitpacked).
        (K_DLBOOL, 8) => Ok(ScalarType::Bool),
        _ => Err(XlogError::Kernel(format!(
            "Unsupported DLPack dtype code={} bits={} lanes={}",
            dtype.code, dtype.bits, dtype.lanes
        ))),
    }
}

/// Owned DLPack tensor handle.
///
/// Dropping this value will call the DLPack deleter and free the underlying GPU memory.
pub struct DlpackManagedTensor {
    ptr: *mut DLManagedTensor,
}

// SAFETY: DLPack tensors are GPU device pointers with a deleter callback.
// GPU memory is accessible from any CPU thread, and the deleter is a plain
// function pointer with no thread affinity. The pointer is never dereferenced
// concurrently — it is only read during column access and freed on drop.
unsafe impl Send for DlpackManagedTensor {}
unsafe impl Sync for DlpackManagedTensor {}

impl DlpackManagedTensor {
    /// Construct an owned DLPack tensor from a raw pointer.
    ///
    /// # Safety
    /// `ptr` must be a valid `DLManagedTensor*` obtained from a DLPack producer, and ownership
    /// must be transferred to the caller (the returned value will call the DLPack deleter on drop).
    /// All tensor data must be live and producer-ready at handoff. The producer
    /// must coordinate subsequent non-XLOG accesses for the imported lifetime.
    /// Metadata and the deleter must support use from any host thread.
    pub unsafe fn from_raw(ptr: *mut DLManagedTensor) -> Self {
        Self { ptr }
    }

    pub fn as_ptr(&self) -> *mut DLManagedTensor {
        self.ptr
    }

    pub fn into_raw(self) -> *mut DLManagedTensor {
        let ptr = self.ptr;
        std::mem::forget(self);
        ptr
    }
}

impl Drop for DlpackManagedTensor {
    fn drop(&mut self) {
        // SAFETY: ptr is non-null (checked), was created by the DLPack producer; deleter is the registered cleanup function
        unsafe {
            if !self.ptr.is_null() {
                if let Some(deleter) = (*self.ptr).deleter {
                    deleter(self.ptr);
                }
            }
        }
    }
}

/// An owned DLPack input whose writes are ordered on a particular CUDA stream.
///
/// The host descriptor is ready to inspect, but the device data may still be
/// in flight. Only the stream-aware provider imports can consume this owner.
pub struct DlpackStreamTensor {
    tensor: DlpackManagedTensor,
    producer_stream: u64,
}

impl DlpackStreamTensor {
    /// Take ownership after the producer has submitted all writes or a wait
    /// for them on `producer_stream`. Use a raw CUDA handle, not a pool index.
    ///
    /// # Safety
    /// The ownership, metadata and thread-safety requirements of
    /// [`DlpackManagedTensor::from_raw`] apply. Device writes may be pending
    /// on the specified stream. Keep that stream live in the allocation's
    /// context and exclude capture through import. The deleter must be safe
    /// even if the tensor is dropped before import or validation fails.
    /// Order producer writes after earlier uses of overlapping storage before
    /// submission. Import only orders subsequent recorded XLOG accesses.
    /// Coordinate external accesses throughout the imported lifetime.
    pub unsafe fn from_raw(ptr: *mut DLManagedTensor, producer_stream: u64) -> Self {
        Self {
            tensor: DlpackManagedTensor { ptr },
            producer_stream,
        }
    }
}

unsafe fn dlpack_tensor_info(
    provider: &CudaKernelProvider,
    tensor: &DlpackManagedTensor,
) -> Result<(u64, ScalarType, cudarc::driver::sys::CUdeviceptr, usize)> {
    let ptr = tensor.as_ptr();
    if ptr.is_null() {
        return Err(XlogError::Kernel(
            "Null DLManagedTensor pointer".to_string(),
        ));
    }

    // SAFETY: ptr is non-null (checked above); DlpackManagedTensor holds a valid DLManagedTensor for its lifetime
    let dl = unsafe { &(*ptr).dl_tensor };

    // SAFETY: the genuine managed owner retains the original descriptor arrays.
    unsafe { dlpack_tensor_metadata(provider.device().ordinal() as i32, dl) }
}

/// Inspect the canonical rank-one DLPack metadata without reading device cells.
///
/// # Safety
/// Non-null shape and stride pointers must address their original descriptor
/// arrays for the duration of this call. No allocation ownership is transferred.
pub(crate) unsafe fn dlpack_tensor_metadata(
    device_id: i32,
    dl: &DLTensor,
) -> Result<(u64, ScalarType, cudarc::driver::sys::CUdeviceptr, usize)> {
    if dl.device.device_type != K_DLCUDA {
        return Err(XlogError::Kernel(format!(
            "Unsupported DLPack device type {} (expected CUDA)",
            dl.device.device_type
        )));
    }
    if dl.device.device_id != device_id {
        return Err(XlogError::Kernel(format!(
            "DLPack tensor device_id {} does not match provider device_id {}",
            dl.device.device_id, device_id
        )));
    }

    if dl.ndim != 1 {
        return Err(XlogError::Kernel(format!(
            "Unsupported DLPack ndim {} (expected 1)",
            dl.ndim
        )));
    }
    if dl.shape.is_null() {
        return Err(XlogError::Kernel("DLPack tensor shape is null".to_string()));
    }
    if !dl.strides.is_null() {
        // SAFETY: dl.strides is non-null (checked above); points to a valid C array of ndim elements
        let stride0 = unsafe { *dl.strides };
        if stride0 != 1 {
            return Err(XlogError::Kernel(format!(
                "Non-contiguous DLPack tensor stride {} (expected 1)",
                stride0
            )));
        }
    }

    // SAFETY: dl.shape is non-null (checked above); points to a valid C array of ndim elements
    let shape0 = unsafe { *dl.shape };
    if shape0 < 0 {
        return Err(XlogError::Kernel(format!(
            "Negative DLPack tensor shape {}",
            shape0
        )));
    }
    let num_rows = shape0 as u64;

    let scalar = dl_dtype_to_scalar(dl.dtype)?;
    let elem_size = scalar.size_bytes();
    if !dl.byte_offset.is_multiple_of(elem_size as u64) {
        return Err(XlogError::Kernel(format!(
            "DLPack byte_offset {} is not aligned to element size {}",
            dl.byte_offset, elem_size
        )));
    }

    if dl.data.is_null() && num_rows > 0 {
        return Err(XlogError::Kernel(
            "DLPack tensor data pointer is null".to_string(),
        ));
    }

    let base = dl.data as usize;
    let ptr_with_offset = base
        .checked_add(dl.byte_offset as usize)
        .ok_or_else(|| XlogError::Kernel("DLPack data pointer overflow".to_string()))?;

    if ptr_with_offset % elem_size != 0 {
        return Err(XlogError::Kernel(
            "DLPack tensor data is not properly aligned".to_string(),
        ));
    }

    let len_bytes = usize::try_from(num_rows)
        .ok()
        .and_then(|n| n.checked_mul(elem_size))
        .ok_or_else(|| XlogError::Kernel("DLPack tensor length overflow".to_string()))?;
    ptr_with_offset
        .checked_add(len_bytes)
        .ok_or_else(|| XlogError::Kernel("DLPack tensor address range overflow".into()))?;

    Ok((num_rows, scalar, ptr_with_offset as u64, len_bytes))
}

fn dlpack_logical_row_count(
    device: &Arc<CudaDevice>,
    buffer: &CudaBuffer,
    provider_identity: u64,
    metadata_dtoh_count: &AtomicU64,
) -> Result<usize> {
    if let Some(cached_rows) = buffer.cached_row_count() {
        return validate_logical_row_count(buffer.num_rows(), cached_rows as usize);
    }

    CudaKernelProvider::record_external_metadata_dtoh(provider_identity, metadata_dtoh_count);
    let mut host_rows = [0u32];
    device
        .inner()
        .dtoh_sync_copy_into(buffer.num_rows_device(), &mut host_rows)
        .map_err(|e| XlogError::Kernel(format!("Failed to read row count: {}", e)))?;
    buffer.set_cached_row_count_if_unset(host_rows[0]);
    validate_logical_row_count(buffer.num_rows(), host_rows[0] as usize)
}

fn order_streams(producer: sys::CUstream, consumer: sys::CUstream) -> ResourceResult<()> {
    if producer == consumer {
        return Ok(());
    }
    // SAFETY: the live streams are outside capture. CUDA defers reclamation
    // of a destroyed event until the submitted work no longer needs it.
    unsafe {
        let event = result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)?;
        let wait = result::event::record(event, producer).and_then(|()| {
            result::stream::wait_event(
                consumer,
                event,
                sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
            )
        });
        let destroy = result::event::destroy(event);
        wait?;
        destroy?;
    }
    Ok(())
}

fn record_producer_to_consumer_stream_handoff(
    producer_stream: &Arc<CudaStream>,
    access: DeviceMemoryAccess,
    consumer_stream: u64,
) -> Result<()> {
    let _ordinary = crate::cuda_graph::reserve_uncaptured_stream(producer_stream)
        .map_err(|error| XlogError::Kernel(format!("DLPack export stream admission: {error}")))?;
    with_memory_access(Arc::clone(producer_stream), vec![access], |_| {
        order_streams(
            producer_stream.cu_stream(),
            consumer_stream as sys::CUstream,
        )
    })
    .map_err(|error| XlogError::Kernel(format!("DLPack producer stream handoff: {error}")))
}

fn check_producer_stream(stream: sys::CUstream, consumer: &CudaStream) -> Result<()> {
    if stream.is_null() || stream == consumer.cu_stream() {
        return Ok(());
    }
    let mut context = std::ptr::null_mut();
    let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    // SAFETY: the import verified this handle against each transferred
    // owner. Admission bound the consumer context and excludes managed capture.
    unsafe {
        sys::cuStreamGetCtx(stream, &mut context)
            .result()
            .map_err(|e| XlogError::Kernel(format!("DLPack producer stream context: {e}")))?;
        if context != consumer.context().cu_ctx() {
            return Err(XlogError::Kernel(
                "DLPack producer stream belongs to another CUDA context".into(),
            ));
        }
        sys::cuStreamIsCapturing(stream, &mut status)
            .result()
            .map_err(|e| XlogError::Kernel(format!("DLPack producer stream capture: {e}")))?;
    }
    if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
        return Err(XlogError::Kernel(
            "DLPack producer stream must be outside capture".into(),
        ));
    }
    Ok(())
}

fn record_imported_writes(
    producer: sys::CUstream,
    consumer: &Arc<CudaStream>,
    columns: &[CudaColumn],
) -> Result<()> {
    // Publish a writer even for a same-stream handoff. A first read on an
    // unrelated stream must wait for the producer of every aliased range.
    let writes = columns
        .iter()
        .map(|column| column.device_view().access(Access::Write))
        .collect::<ResourceResult<Vec<_>>>()
        .map_err(|error| XlogError::Kernel(format!("DLPack import range: {error}")))?;
    with_memory_access(Arc::clone(consumer), writes, |_| {
        order_streams(producer, consumer.cu_stream())
    })
    .map_err(|error| XlogError::Kernel(format!("DLPack import stream handoff: {error}")))
}

fn wrap_buffer_1d_managed_tensor(
    buffer: &Arc<CudaBuffer>,
    device: DLDevice,
    device_ptr: *mut c_void,
    dtype: ScalarType,
    len: usize,
) -> DlpackManagedTensor {
    let mut ctx = Box::new(DlpackCtx {
        _buffer: Arc::clone(buffer),
        shape: vec![len as i64].into_boxed_slice(),
    });
    let shape_ptr = ctx.shape.as_mut_ptr();

    let dl_tensor = DLTensor {
        data: device_ptr,
        device,
        ndim: 1,
        dtype: scalar_to_dl_dtype(dtype),
        shape: shape_ptr,
        strides: std::ptr::null_mut(),
        byte_offset: 0,
    };

    let managed = Box::new(DLManagedTensor {
        dl_tensor,
        manager_ctx: Box::into_raw(ctx) as *mut c_void,
        deleter: Some(dlpack_deleter),
    });

    DlpackManagedTensor {
        ptr: Box::into_raw(managed),
    }
}

/// A table-like wrapper that can export individual columns as DLPack tensors without copies.
///
/// The underlying `CudaBuffer` is reference-counted so multiple DLPack exports can share it.
pub struct DlpackTable {
    buffer: Arc<CudaBuffer>,
    cuda_device: Arc<CudaDevice>,
    device: DLDevice,
    provider_identity: u64,
    metadata_dtoh_count: Arc<AtomicU64>,
}

impl DlpackTable {
    /// Retain the selected XLOG-owned column and its live device count.
    ///
    /// The new buffer aliases both tracked allocations, including for an empty
    /// column. It inherits neither a host count nor an ordering certificate,
    /// since a DLPack consumer may have changed the data. Order any external
    /// writes before using the view and keep it read-only while shared.
    pub fn retain_owned_column(&self, col_idx: usize) -> Result<CudaBuffer> {
        let source = self.buffer.schema();
        let (column, label) = source
            .columns
            .get(col_idx)
            .zip(source.column_sort_label(col_idx))
            .ok_or_else(|| XlogError::Kernel(format!("Missing column {col_idx} or sort label")))?;
        let schema = Schema::new(vec![column.clone()])
            .with_sort_labels(vec![label.to_owned()])
            .map_err(XlogError::Kernel)?;
        self.retain_projection(&[col_idx], schema)
    }

    fn retain_projection(&self, indices: &[usize], schema: Schema) -> Result<CudaBuffer> {
        check_column_count(&schema, indices.len())?;
        let count = self.buffer.num_rows_device();
        if count.len() != 1 {
            return Err(XlogError::Kernel(
                "Expected a single device row count".into(),
            ));
        }
        let mut columns = Vec::with_capacity(indices.len());
        for (position, &index) in indices.iter().enumerate() {
            let source = self
                .buffer
                .schema()
                .column_type(index)
                .ok_or_else(|| XlogError::Kernel(format!("Missing column {index}")))?;
            let physical = dl_dtype_to_scalar(scalar_to_dl_dtype(source))?;
            check_column_type(&schema, position, physical)?;
            columns.push(self.retain_data(index, source.size_bytes())?);
        }
        Ok(CudaBuffer::from_columns(
            columns,
            self.buffer.num_rows(),
            count.retain(),
            schema,
        ))
    }

    fn retain_data(&self, col_idx: usize, width: usize) -> Result<CudaColumn> {
        let Some(CudaColumn::Owned(data)) = self.buffer.column(col_idx) else {
            return Err(XlogError::Kernel(format!(
                "Column {col_idx} requires XLOG-owned storage"
            )));
        };
        if data.memory_manager_ptr_value()
            != self.buffer.num_rows_device().memory_manager_ptr_value()
        {
            return Err(XlogError::Kernel(
                "Column and row count belong to different providers".into(),
            ));
        }
        let capacity = self.buffer.num_rows();
        if capacity > (data.len() / width) as u64 || !data.device_ptr().is_multiple_of(width as u64)
        {
            return Err(XlogError::Kernel(format!(
                "Invalid storage for column {col_idx} with capacity {capacity}"
            )));
        }
        Ok(CudaColumn::Owned(data.retain()))
    }

    /// Export a column after waiting for its recorded producer uses. This legacy
    /// managed-tensor interface has no consumer-stream argument or sync event.
    pub fn column(&self, col_idx: usize) -> Result<DlpackManagedTensor> {
        let logical_rows = dlpack_logical_row_count(
            &self.cuda_device,
            &self.buffer,
            self.provider_identity,
            &self.metadata_dtoh_count,
        )?;
        let dtype =
            self.buffer.schema().column_type(col_idx).ok_or_else(|| {
                XlogError::Kernel(format!("Column index {} out of bounds", col_idx))
            })?;

        let col = self
            .buffer
            .columns
            .get(col_idx)
            .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", col_idx)))?;

        let stream = col.stream();
        let _ordinary = crate::cuda_graph::reserve_uncaptured_stream(stream).map_err(|error| {
            XlogError::Kernel(format!("DLPack export stream admission: {error}"))
        })?;
        let view = col.device_view();
        with_memory_access(
            Arc::clone(stream),
            vec![view
                .access(Access::Read)
                .map_err(|error| XlogError::Kernel(error.to_string()))?],
            |_| Ok(stream.synchronize()?),
        )
        .map_err(|error| XlogError::Kernel(format!("DLPack producer readiness: {error}")))?;
        let device_ptr = *col.device_ptr() as usize as *mut c_void;

        Ok(wrap_buffer_1d_managed_tensor(
            &self.buffer,
            self.device,
            device_ptr,
            dtype,
            logical_rows,
        ))
    }

    /// Export a column with its logical row count ordered onto `consumer_stream`
    /// via a one-shot CUDA event (no host stream synchronization).
    ///
    /// `consumer_stream` is a raw `CUstream` handle on this device (`0` denotes
    /// the CUDA legacy default stream). When the buffer's logical row count is
    /// already cached on the host, this performs zero device-to-host copies;
    /// otherwise the single `u32` count read is recorded in the owning
    /// provider's metadata D2H counter.
    pub fn column_for_stream(
        &self,
        col_idx: usize,
        consumer_stream: u64,
    ) -> Result<DlpackManagedTensor> {
        let logical_rows = dlpack_logical_row_count(
            &self.cuda_device,
            &self.buffer,
            self.provider_identity,
            &self.metadata_dtoh_count,
        )?;
        let dtype =
            self.buffer.schema().column_type(col_idx).ok_or_else(|| {
                XlogError::Kernel(format!("Column index {} out of bounds", col_idx))
            })?;
        let col = self
            .buffer
            .columns
            .get(col_idx)
            .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", col_idx)))?;

        let access = col
            .device_view()
            .access(Access::Read)
            .map_err(|error| XlogError::Kernel(error.to_string()))?;
        record_producer_to_consumer_stream_handoff(col.stream(), access, consumer_stream)?;
        let device_ptr = *col.device_ptr() as usize as *mut c_void;

        Ok(wrap_buffer_1d_managed_tensor(
            &self.buffer,
            self.device,
            device_ptr,
            dtype,
            logical_rows,
        ))
    }

    /// Export a column using its static physical capacity (`row_cap`) ordered
    /// onto `consumer_stream` via a one-shot CUDA event, with zero device-to-host
    /// transfers and zero host stream synchronization even when the logical row
    /// count cache is cold.
    ///
    /// Pair with [`Self::logical_row_count_tensor_for_stream`] when the consumer
    /// needs the exact valid prefix length on device.
    pub fn column_capacity_for_stream(
        &self,
        col_idx: usize,
        consumer_stream: u64,
    ) -> Result<DlpackManagedTensor> {
        let dtype =
            self.buffer.schema().column_type(col_idx).ok_or_else(|| {
                XlogError::Kernel(format!("Column index {} out of bounds", col_idx))
            })?;
        let col = self
            .buffer
            .columns
            .get(col_idx)
            .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", col_idx)))?;

        let access = col
            .device_view()
            .access(Access::Read)
            .map_err(|error| XlogError::Kernel(error.to_string()))?;
        record_producer_to_consumer_stream_handoff(col.stream(), access, consumer_stream)?;
        let device_ptr = *col.device_ptr() as usize as *mut c_void;
        let capacity = usize::try_from(self.buffer.num_rows()).map_err(|_| {
            XlogError::Kernel(format!(
                "DLPack column capacity {} overflows usize",
                self.buffer.num_rows()
            ))
        })?;

        Ok(wrap_buffer_1d_managed_tensor(
            &self.buffer,
            self.device,
            device_ptr,
            dtype,
            capacity,
        ))
    }

    /// Export the device-resident logical row count (`[1]` `u32` CUDA tensor)
    /// ordered onto `consumer_stream` via a one-shot CUDA event, with zero
    /// device-to-host transfers and zero host stream synchronization.
    pub fn logical_row_count_tensor_for_stream(
        &self,
        consumer_stream: u64,
    ) -> Result<DlpackManagedTensor> {
        let count_slice = self.buffer.num_rows_device();
        let access = count_slice
            .view()
            .access(Access::Read)
            .map_err(|error| XlogError::Kernel(error.to_string()))?;
        record_producer_to_consumer_stream_handoff(count_slice.stream(), access, consumer_stream)?;
        let device_ptr = *count_slice.device_ptr() as usize as *mut c_void;

        Ok(wrap_buffer_1d_managed_tensor(
            &self.buffer,
            self.device,
            device_ptr,
            ScalarType::U32,
            1,
        ))
    }
}

fn check_column_count(schema: &Schema, count: usize) -> Result<()> {
    if schema.arity() != count {
        return Err(XlogError::Kernel(format!(
            "Schema arity {} does not match tensor count {count}",
            schema.arity(),
        )));
    }
    Ok(())
}

fn check_column_type(schema: &Schema, index: usize, ty: ScalarType) -> Result<()> {
    let expected = schema
        .column_type(index)
        .ok_or_else(|| XlogError::Kernel(format!("Missing schema type for column {index}")))?;
    if !expected.dlpack_compatible(ty) {
        return Err(XlogError::Kernel(format!(
            "DLPack column {index} dtype {ty:?} does not match schema {expected:?}"
        )));
    }
    Ok(())
}

impl CudaKernelProvider {
    /// Convert a `CudaBuffer` into a DLPack-exportable table without device↔host copies.
    ///
    /// Export each column with `DlpackTable::column(...)`, `column_for_stream(...)`,
    /// or `column_capacity_for_stream(...)`.
    pub fn to_dlpack_table(&self, buffer: CudaBuffer) -> DlpackTable {
        let (provider_identity, metadata_dtoh_count) = self.metadata_dtoh_tracker();
        DlpackTable {
            buffer: Arc::new(buffer),
            cuda_device: Arc::clone(self.device()),
            device: DLDevice {
                device_type: K_DLCUDA,
                device_id: self.device().ordinal() as i32,
            },
            provider_identity,
            metadata_dtoh_count,
        }
    }

    /// Import one producer-ready tensor per column without copying device data.
    ///
    /// The buffer retains the tensors and calls their deleters on retirement.
    /// For pending writes, use [`Self::from_dlpack_tensors_for_stream`].
    pub fn from_dlpack_tensors(&self, tensors: Vec<DlpackManagedTensor>) -> Result<CudaBuffer> {
        self.import_dlpack_columns(None, tensors.into_iter())
    }

    /// Import producer-ready columns with an explicit, type-checked schema.
    pub fn from_dlpack_tensors_with_schema(
        &self,
        schema: Schema,
        tensors: Vec<DlpackManagedTensor>,
    ) -> Result<CudaBuffer> {
        self.import_dlpack_columns(Some(schema), tensors.into_iter())
    }

    /// Import columns ordered on the same raw producer `CUstream`.
    ///
    /// Use the handle passed to [`DlpackStreamTensor::from_raw`] for each
    /// column. Zero denotes the legacy default stream. Per-thread defaults
    /// cannot carry a handoff between host threads. A different producer
    /// stream in this context is joined with one device event. Subsequent
    /// recorded reads on other XLOG streams inherit the dependency.
    ///
    /// No host wait or data copy is needed to order the writes. Dropping
    /// the last owner can wait for outstanding GPU accesses.
    pub fn from_dlpack_tensors_for_stream(
        &self,
        tensors: Vec<DlpackStreamTensor>,
        producer_stream: u64,
    ) -> Result<CudaBuffer> {
        self.import_stream_tensors(None, tensors, producer_stream)
    }

    /// As [`Self::from_dlpack_tensors_for_stream`], with a type-checked schema.
    pub fn from_dlpack_tensors_with_schema_for_stream(
        &self,
        schema: Schema,
        tensors: Vec<DlpackStreamTensor>,
        producer_stream: u64,
    ) -> Result<CudaBuffer> {
        self.import_stream_tensors(Some(schema), tensors, producer_stream)
    }

    fn import_stream_tensors(
        &self,
        schema: Option<Schema>,
        tensors: Vec<DlpackStreamTensor>,
        producer_stream: u64,
    ) -> Result<CudaBuffer> {
        if producer_stream == 2 || producer_stream == u64::MAX {
            return Err(XlogError::Kernel(
                "DLPack import requires a shareable CUDA stream".into(),
            ));
        }
        if tensors.iter().any(|t| t.producer_stream != producer_stream) {
            return Err(XlogError::Kernel(
                "DLPack producer stream does not match the input".into(),
            ));
        }
        if tensors.is_empty() {
            return self.import_dlpack_columns(schema, std::iter::empty());
        }
        let consumer = self.device().inner().stream();
        let _ordinary =
            crate::cuda_graph::reserve_uncaptured_stream(consumer).map_err(|error| {
                XlogError::Kernel(format!("DLPack import stream admission: {error}"))
            })?;
        // Both raw zero and CUDA's explicit legacy handle refer to this default.
        let producer = if producer_stream == 1 {
            0
        } else {
            producer_stream
        } as sys::CUstream;
        check_producer_stream(producer, consumer)?;
        let buffer = self.import_dlpack_columns(schema, tensors.into_iter().map(|t| t.tensor))?;
        record_imported_writes(producer, consumer, buffer.columns())?;
        Ok(buffer)
    }

    fn import_dlpack_columns(
        &self,
        schema: Option<Schema>,
        tensors: impl ExactSizeIterator<Item = DlpackManagedTensor>,
    ) -> Result<CudaBuffer> {
        if let Some(schema) = &schema {
            check_column_count(schema, tensors.len())?;
        }
        if tensors.len() == 0 {
            return self.create_empty_buffer(schema.unwrap_or_else(|| Schema::new(vec![])));
        }
        let mut columns = Vec::with_capacity(tensors.len());
        let mut inferred = Vec::new();
        let mut num_rows = None;
        for (i, tensor) in tensors.enumerate() {
            // SAFETY: the owner retains the host descriptor. No device cells are read.
            let (rows, ty, ptr, len_bytes) = unsafe { dlpack_tensor_info(self, &tensor)? };
            if let Some(schema) = &schema {
                check_column_type(schema, i, ty)?;
            } else {
                inferred.push((format!("col_{i}"), ty));
            }
            if *num_rows.get_or_insert(rows) != rows {
                return Err(XlogError::Kernel(
                    "DLPack column row counts do not match".into(),
                ));
            }
            // SAFETY: metadata covers this range. Stream imports keep the
            // buffer private until all pending writes have been registered.
            columns.push(unsafe {
                CudaColumn::dlpack(
                    ptr,
                    len_bytes,
                    Arc::clone(self.device().inner().stream()),
                    tensor,
                )
            });
        }
        self.buffer_from_columns(
            columns,
            num_rows.unwrap_or(0),
            schema.unwrap_or_else(|| Schema::new(inferred)),
        )
    }

    /// Borrow selected columns and the live row count of a table from this provider.
    ///
    /// The selection may repeat or reorder columns. An empty selection preserves
    /// the device count, including the truth value of a nullary relation. The
    /// view shares storage, without an ordering certificate or cached host count.
    /// Order producer writes before this call and keep the view read-only while
    /// shared. Validate the device count before using it as a host length.
    pub fn from_dlpack_table_with_schema(
        &self,
        schema: Schema,
        table: &DlpackTable,
        indices: &[usize],
    ) -> Result<CudaBuffer> {
        if table.provider_identity != self.provider_identity()
            || table.buffer.num_rows_device().memory_manager_ptr_value()
                != Arc::as_ptr(self.memory()) as usize
        {
            return Err(XlogError::Kernel(
                "DLPack table belongs to a different provider".into(),
            ));
        }
        table.retain_projection(indices, schema)
    }
}

/// Manager context for a slice-backed export: keeps the runtime-backed
/// allocation alive until the consumer invokes the deleter.
struct SliceExportCtx {
    _slice: Arc<crate::memory::TrackedCudaSlice<u8>>,
    shape: Box<[i64; 2]>,
}

unsafe extern "C" fn slice_export_deleter(ptr: *mut DLManagedTensor) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: ptr is non-null (checked above); manager_ctx was set from a Box<SliceExportCtx> raw pointer
    let ctx_ptr = unsafe { (*ptr).manager_ctx as *mut SliceExportCtx };
    if !ctx_ptr.is_null() {
        // SAFETY: ctx_ptr was originally created via Box::into_raw; we are the sole owner
        unsafe {
            drop(Box::from_raw(ctx_ptr));
        }
    }
    // SAFETY: ptr was originally created via Box::into_raw; we are the sole owner
    unsafe {
        drop(Box::from_raw(ptr));
    }
}

/// Export an xlog-owned runtime-backed slice as a 2-D DLPack managed
/// tensor without copies. The manager context holds the slice's `Arc`,
/// so the export shares the exact producer allocation and the memory
/// stays alive until the consumer's deleter runs; xlog remains the
/// owner throughout. The declared `rows x cols x dtype` view must
/// cover the allocation exactly — a mismatched shape is a typed error,
/// never a truncated or padded view.
/// Recorded producer uses complete before return because this legacy managed
/// tensor has no consumer-stream synchronization field. Registering future
/// external producer/consumer work remains the caller's interop responsibility.
pub fn export_slice_managed_tensor(
    slice: Arc<crate::memory::TrackedCudaSlice<u8>>,
    device_id: i32,
    dtype: DLDataType,
    rows: usize,
    cols: usize,
) -> Result<DlpackManagedTensor> {
    let elem_bytes = (dtype.bits as usize / 8) * dtype.lanes as usize;
    let needed = rows
        .checked_mul(cols)
        .and_then(|cells| cells.checked_mul(elem_bytes))
        .ok_or_else(|| XlogError::Kernel("export shape overflows".to_string()))?;
    if needed != slice.len() {
        return Err(XlogError::Kernel(format!(
            "export view {rows}x{cols}x{elem_bytes}B = {needed} bytes does not \
             cover the {}-byte allocation exactly",
            slice.len()
        )));
    }

    let stream = slice.stream();
    let _ordinary = crate::cuda_graph::reserve_uncaptured_stream(stream)
        .map_err(|error| XlogError::Kernel(format!("DLPack export stream admission: {error}")))?;
    let view = slice.view();
    with_memory_access(
        Arc::clone(stream),
        vec![view
            .access(Access::Read)
            .map_err(|error| XlogError::Kernel(error.to_string()))?],
        |_| Ok(stream.synchronize()?),
    )
    .map_err(|error| XlogError::Kernel(format!("DLPack producer readiness: {error}")))?;
    let data = *slice.device_ptr() as usize as *mut c_void;
    let mut ctx = Box::new(SliceExportCtx {
        _slice: slice,
        shape: Box::new([rows as i64, cols as i64]),
    });
    let shape_ptr = ctx.shape.as_mut_ptr();

    let dl_tensor = DLTensor {
        data,
        device: DLDevice {
            device_type: K_DLCUDA,
            device_id,
        },
        ndim: 2,
        dtype,
        shape: shape_ptr,
        strides: std::ptr::null_mut(),
        byte_offset: 0,
    };

    let managed = Box::new(DLManagedTensor {
        dl_tensor,
        manager_ctx: Box::into_raw(ctx) as *mut c_void,
        deleter: Some(slice_export_deleter),
    });

    Ok(DlpackManagedTensor {
        ptr: Box::into_raw(managed),
    })
}
