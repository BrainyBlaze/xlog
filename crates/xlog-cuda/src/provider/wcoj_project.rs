//! Owned, recorded helpers for WCOJ variable-ordering column
//! projection on `CudaBuffer`s.
//!
//! Two helpers share one recorded projection core:
//!
//! * [`CudaKernelProvider::wcoj_project_2col_swap_recorded`] —
//!   2-col-only swap helper used by the variable-ordering dispatcher when
//!   triangle non-default leaders need a `(col1, col0)` rotated
//!   lookup atom before [`CudaKernelProvider::wcoj_layout_u32_recorded`]
//!   can sort it.
//!
//! * [`CudaKernelProvider::wcoj_project_output_columns_recorded`] —
//!   N-col arbitrary-permutation helper that the variable-ordering dispatcher
//!   applies to the kernel-direct output buffer to remap kernel
//!   columns into the rule's head order.
//!
//! Both helpers preserve the strict recorded contract without reading
//! uninitialized tail storage past logical `num_rows`:
//!
//! 1. Empty inputs (`row_cap == 0` or `cached_row_count == Some(0)`) return
//!    an empty owned buffer via [`CudaKernelProvider::create_empty_buffer`].
//! 2. When `cached_row_count == Some(live_rows)`, only the live prefix
//!    (`live_rows × dtype.size_bytes()`) is allocated and DtoD-copied on
//!    `launch_stream`, avoiding uninitialized tail reads and shrinking
//!    `row_cap` to `live_rows`.
//! 3. When `cached_row_count == None`, columns are copied on `launch_stream`
//!    with `xlog_pack::unpack_column_counted` bounded by `src.num_rows_device()`
//!    (zero DtoH, zero uninitialized tail accesses).
//! 4. On any error after preflight, the recorder aborts cleanly, draining the
//!    stream if enqueue may have started.

use cudarc::driver::sys;
use xlog_core::{Result, Schema, XlogError};

use crate::cuda_compat::{DeviceSlice, LaunchAsync};
use crate::device_runtime::StreamId;
use crate::launch::LaunchRecorder;
use crate::memory::{CudaColumn, TrackedCudaSlice};
use crate::{CudaBuffer, LaunchConfig};

use super::{pack_kernels, CudaKernelProvider, PACK_MODULE};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProjectedColumnCopyPlan {
    Empty,
    HostCountedPrefix { live_rows: u32 },
    DeviceCounted { row_cap: u32 },
}

fn plan_projected_column_copy(
    row_cap: u64,
    cached_row_count: Option<u32>,
    op_name: &str,
) -> Result<ProjectedColumnCopyPlan> {
    if let Some(live_rows) = cached_row_count {
        if u64::from(live_rows) > row_cap {
            return Err(XlogError::Kernel(format!(
                "{op_name}: cached row count {live_rows} exceeds row capacity {row_cap}"
            )));
        }
        if live_rows == 0 {
            return Ok(ProjectedColumnCopyPlan::Empty);
        }
        return Ok(ProjectedColumnCopyPlan::HostCountedPrefix { live_rows });
    }
    if row_cap == 0 {
        return Ok(ProjectedColumnCopyPlan::Empty);
    }
    let row_cap = u32::try_from(row_cap).map_err(|_| {
        XlogError::Kernel(format!(
            "{op_name}: row capacity {row_cap} exceeds u32 for device-counted projection"
        ))
    })?;
    Ok(ProjectedColumnCopyPlan::DeviceCounted { row_cap })
}

fn validated_column_copy_bytes(
    rows: usize,
    elem_bytes: usize,
    src_len: usize,
    op_name: &str,
    out_col: usize,
    src_col: usize,
) -> Result<usize> {
    if elem_bytes == 0 {
        return Err(XlogError::Kernel(format!(
            "{op_name}: column perm[{out_col}] = {src_col} has zero element width"
        )));
    }
    let copy_bytes = rows.checked_mul(elem_bytes).ok_or_else(|| {
        XlogError::Kernel(format!(
            "{op_name}: byte size overflow for perm[{out_col}] = {src_col} ({rows} × {elem_bytes})"
        ))
    })?;
    if copy_bytes > src_len {
        return Err(XlogError::Kernel(format!(
            "{op_name}: perm[{out_col}] = {src_col} requires {copy_bytes} bytes but source column has {src_len}"
        )));
    }
    Ok(copy_bytes)
}

fn validate_projection_spec(
    src: &CudaBuffer,
    perm: &[usize],
    out_schema: &Schema,
    op_name: &str,
) -> Result<Vec<usize>> {
    if perm.len() != out_schema.arity() {
        return Err(XlogError::Kernel(format!(
            "{op_name}: perm len {} must equal head_schema arity {}",
            perm.len(),
            out_schema.arity()
        )));
    }
    let mut elem_widths = Vec::with_capacity(perm.len());
    for (i, &p) in perm.iter().enumerate() {
        if p >= src.arity() {
            return Err(XlogError::Kernel(format!(
                "{op_name}: perm[{i}] = {p} out of bounds (src arity {})",
                src.arity()
            )));
        }
        let src_ty = src.schema.column_type(p).ok_or_else(|| {
            XlogError::Kernel(format!("{op_name}: source column {p} schema missing"))
        })?;
        let out_ty = out_schema.column_type(i).ok_or_else(|| {
            XlogError::Kernel(format!("{op_name}: output column {i} schema missing"))
        })?;
        if src_ty.size_bytes() != out_ty.size_bytes() {
            return Err(XlogError::Kernel(format!(
                "{op_name}: perm[{i}] = {p} width mismatch (src {:?} vs out {:?})",
                src_ty, out_ty
            )));
        }
        elem_widths.push(src_ty.size_bytes());
    }
    Ok(elem_widths)
}

fn allocate_projected_columns(
    memory: &std::sync::Arc<crate::GpuMemoryManager>,
    src: &CudaBuffer,
    perm: &[usize],
    elem_widths: &[usize],
    copy_rows: usize,
    op_name: &str,
) -> Result<(Vec<usize>, Vec<TrackedCudaSlice<u8>>)> {
    let mut col_bytes = Vec::with_capacity(perm.len());
    let mut new_columns = Vec::with_capacity(perm.len());
    for (i, (&p, &elem_bytes)) in perm.iter().zip(elem_widths).enumerate() {
        let src_len = src.column(p).expect("src column validated").len();
        let bytes = validated_column_copy_bytes(copy_rows, elem_bytes, src_len, op_name, i, p)?;
        col_bytes.push(bytes);
        new_columns.push(memory.alloc::<u8>(bytes)?);
    }
    Ok((col_bytes, new_columns))
}

fn enqueue_host_counted_copies(
    stream: &crate::launch::CudaEnqueue<'_>,
    src: &CudaBuffer,
    perm: &[usize],
    col_bytes: &[usize],
    new_columns: &[TrackedCudaSlice<u8>],
    op_name: &str,
) -> Result<()> {
    for (i, (&p, &bytes)) in perm.iter().zip(col_bytes).enumerate() {
        let src_col = src.column(p).expect("src column validated");
        // SAFETY: device pointers are live and `bytes` is bounded
        // by both `live_rows * elem_bytes` and `src_col.len()`.
        unsafe {
            let res = sys::cuMemcpyDtoDAsync_v2(
                *new_columns[i].device_ptr(),
                *src_col.device_ptr(),
                bytes,
                stream.stream().cu_stream(),
            );
            if res != sys::cudaError_enum::CUDA_SUCCESS {
                return Err(XlogError::Kernel(format!(
                    "{op_name}: dtod perm[{i}] = src col {p} failed: {res:?}"
                )));
            }
        }
    }
    Ok(())
}

struct DeviceCountedCopy<'a> {
    src: &'a CudaBuffer,
    perm: &'a [usize],
    elem_widths: &'a [usize],
    row_cap: u32,
    op_name: &'a str,
}

fn enqueue_device_counted_copies(
    stream: &crate::launch::CudaEnqueue<'_>,
    unpack_fn: Option<&crate::CudaFunction>,
    copy: &DeviceCountedCopy<'_>,
    new_columns: &mut [TrackedCudaSlice<u8>],
) -> Result<()> {
    let Some(unpack_fn) = unpack_fn else {
        return Ok(());
    };
    let config = LaunchConfig::for_num_elems(copy.row_cap);
    for (i, (&p, &elem_bytes)) in copy.perm.iter().zip(copy.elem_widths).enumerate() {
        let src_col = copy.src.column(p).expect("src column validated");
        let width = u32::try_from(elem_bytes).map_err(|_| {
            XlogError::Kernel(format!(
                "{}: element width {elem_bytes} exceeds u32",
                copy.op_name
            ))
        })?;
        // SAFETY: unpack_column_counted(src, row_size, col_offset, col_size,
        // num_rows, capacity_rows, dst) only reads rows strictly below both
        // `capacity_rows` and `*num_rows`.
        unsafe {
            unpack_fn.clone().launch_in(
                stream,
                config,
                (
                    src_col,
                    width,
                    0u32,
                    width,
                    copy.src.num_rows_device(),
                    copy.row_cap,
                    &mut new_columns[i],
                ),
            )
        }
        .map_err(|e| {
            XlogError::Kernel(format!(
                "{}: device-counted copy perm[{i}] = src col {p} failed: {e}",
                copy.op_name
            ))
        })?;
    }
    Ok(())
}

fn enqueue_num_rows_copy(
    stream: &crate::launch::CudaEnqueue<'_>,
    src_num_rows: &TrackedCudaSlice<u32>,
    dst_num_rows: &TrackedCudaSlice<u32>,
    op_name: &str,
) -> Result<()> {
    // SAFETY: both device pointers refer to live 1-element u32 scalars.
    unsafe {
        let res = sys::cuMemcpyDtoDAsync_v2(
            *dst_num_rows.device_ptr(),
            *src_num_rows.device_ptr(),
            std::mem::size_of::<u32>(),
            stream.stream().cu_stream(),
        );
        if res != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(XlogError::Kernel(format!(
                "{op_name}: dtod num_rows_device failed: {res:?}"
            )));
        }
    }
    Ok(())
}

impl CudaKernelProvider {
    /// Produce an owned 2-col `CudaBuffer` whose columns are
    /// `[src.col(1), src.col(0)]`. See module docs for the full
    /// recorded / failure-drain contract.
    ///
    /// Used by the variable-ordering dispatcher when a triangle non-default
    /// leader requires a col-swap before
    /// [`Self::wcoj_layout_u32_recorded`] sorts the result. The
    /// 4-cycle path is rotation-only and never invokes this
    /// helper.
    ///
    /// # Errors
    /// * `XlogError::Kernel` if the manager has no runtime, the
    ///   stream doesn't resolve, the input isn't 2-col, or any
    ///   queued copy/kernel fails. On any failure after preflight
    ///   enqueue starts, the launch stream is synchronized before
    ///   the function returns.
    pub fn wcoj_project_2col_swap_recorded(
        &self,
        src: &CudaBuffer,
        launch_stream: StreamId,
    ) -> Result<CudaBuffer> {
        let op_name = "wcoj_project_2col_swap_recorded";
        if src.arity() != 2 {
            return Err(XlogError::Kernel(format!(
                "{op_name}: src must be 2-column, got arity {}",
                src.arity()
            )));
        }
        let swapped_schema = Schema::new(vec![
            src.schema.columns[1].clone(),
            src.schema.columns[0].clone(),
        ])
        .with_sort_labels(vec![
            src.schema
                .column_sort_label(1)
                .unwrap_or("col1")
                .to_string(),
            src.schema
                .column_sort_label(0)
                .unwrap_or("col0")
                .to_string(),
        ])
        .expect("swapped sort labels match schema arity");
        self.wcoj_project_columns_recorded(src, &[1, 0], swapped_schema, launch_stream, op_name)
    }

    /// Produce an owned N-col `CudaBuffer` with columns
    /// reordered per `perm` and the schema replaced with
    /// `head_schema`.
    ///
    /// `perm[i]` is the source column index that becomes output
    /// column `i`. The dispatcher uses this post-kernel to remap
    /// the kernel-direct output (in leader's `(a, b, c[, d])`
    /// order) into the rule's head order.
    ///
    /// See module docs for the full recorded / failure-drain
    /// contract.
    ///
    /// # Errors
    /// * `XlogError::Kernel` if the manager has no runtime, the
    ///   stream doesn't resolve, `perm.len() != head_schema.arity()`,
    ///   any `perm` index is ≥ `src.arity()`, or any queued
    ///   copy/kernel fails. Failure-drain on Err.
    pub fn wcoj_project_output_columns_recorded(
        &self,
        src: &CudaBuffer,
        perm: &[usize],
        head_schema: Schema,
        launch_stream: StreamId,
    ) -> Result<CudaBuffer> {
        self.wcoj_project_columns_recorded(
            src,
            perm,
            head_schema,
            launch_stream,
            "wcoj_project_output_columns_recorded",
        )
    }

    fn wcoj_project_columns_recorded(
        &self,
        src: &CudaBuffer,
        perm: &[usize],
        out_schema: Schema,
        launch_stream: StreamId,
        op_name: &str,
    ) -> Result<CudaBuffer> {
        let runtime = self.memory().runtime().ok_or_else(|| {
            XlogError::Kernel(format!(
                "{op_name} requires a runtime-backed GpuMemoryManager (constructed via with_runtime)"
            ))
        })?;
        let cu_stream = runtime
            .stream_pool()
            .resolve(launch_stream)
            .ok_or_else(|| {
                XlogError::Kernel(format!(
                    "{op_name}: launch_stream StreamId({}) does not resolve",
                    launch_stream.0
                ))
            })?;
        let elem_widths = validate_projection_spec(src, perm, &out_schema, op_name)?;
        let copy_plan = plan_projected_column_copy(src.row_cap, src.cached_row_count(), op_name)?;
        let copy_rows = match copy_plan {
            ProjectedColumnCopyPlan::Empty => return self.create_empty_buffer(out_schema),
            ProjectedColumnCopyPlan::HostCountedPrefix { live_rows } => live_rows as usize,
            ProjectedColumnCopyPlan::DeviceCounted { row_cap } => row_cap as usize,
        };
        let unpack_fn = match copy_plan {
            ProjectedColumnCopyPlan::DeviceCounted { .. } if !perm.is_empty() => Some(
                self.device
                    .inner()
                    .get_func(PACK_MODULE, pack_kernels::UNPACK_COLUMN_COUNTED)
                    .ok_or_else(|| {
                        XlogError::Kernel(format!(
                            "{op_name}: unpack_column_counted kernel not found"
                        ))
                    })?,
            ),
            _ => None,
        };

        let (col_bytes, mut new_columns) =
            allocate_projected_columns(&self.memory, src, perm, &elem_widths, copy_rows, op_name)?;
        let new_num_rows: TrackedCudaSlice<u32> = self.memory.alloc::<u32>(1)?;

        let mut rec = LaunchRecorder::new_strict(launch_stream);
        for &p in perm {
            rec.read_column(src.column(p).expect("src column validated"));
        }
        rec.read(src.num_rows_device());
        for col in &new_columns {
            rec.write(col);
        }
        rec.write(&new_num_rows);
        rec.preflight(runtime).map_err(|e| {
            XlogError::Kernel(format!("{op_name}: launch recorder preflight failed: {e}"))
        })?;

        let enqueue = |stream: &crate::launch::CudaEnqueue<'_>| -> Result<()> {
            match copy_plan {
                ProjectedColumnCopyPlan::HostCountedPrefix { .. } => enqueue_host_counted_copies(
                    stream,
                    src,
                    perm,
                    &col_bytes,
                    &new_columns,
                    op_name,
                )?,
                ProjectedColumnCopyPlan::DeviceCounted { row_cap } => {
                    let copy = DeviceCountedCopy {
                        src,
                        perm,
                        elem_widths: &elem_widths,
                        row_cap,
                        op_name,
                    };
                    enqueue_device_counted_copies(
                        stream,
                        unpack_fn.as_ref(),
                        &copy,
                        &mut new_columns,
                    )?
                }
                ProjectedColumnCopyPlan::Empty => unreachable!("empty handled before preflight"),
            }
            enqueue_num_rows_copy(stream, src.num_rows_device(), &new_num_rows, op_name)
        };
        // SAFETY: preflight retained the accessed buffers and bound this stream.
        let rec = unsafe { rec.enqueue_prepared_with(&cu_stream, enqueue) }
            .map_err(|error| error.into_xlog_error())?;

        rec.commit().map_err(|e| {
            XlogError::Kernel(format!("{op_name}: launch recorder commit failed: {e}"))
        })?;

        let columns: Vec<CudaColumn> = new_columns.into_iter().map(|c| c.into()).collect();
        let buf = match copy_plan {
            ProjectedColumnCopyPlan::HostCountedPrefix { live_rows } => {
                CudaBuffer::from_columns_with_host_count(
                    columns,
                    u64::from(live_rows),
                    new_num_rows,
                    out_schema,
                    live_rows,
                )
            }
            ProjectedColumnCopyPlan::DeviceCounted { row_cap } => {
                CudaBuffer::from_columns(columns, u64::from(row_cap), new_num_rows, out_schema)
            }
            ProjectedColumnCopyPlan::Empty => unreachable!("empty handled before preflight"),
        };
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::{plan_projected_column_copy, validated_column_copy_bytes, ProjectedColumnCopyPlan};

    #[test]
    fn copy_plan_selects_empty_live_prefix_or_device_counted_safely() {
        assert_eq!(
            plan_projected_column_copy(0, None, "test").unwrap(),
            ProjectedColumnCopyPlan::Empty
        );
        assert_eq!(
            plan_projected_column_copy(0, Some(0), "test").unwrap(),
            ProjectedColumnCopyPlan::Empty
        );
        assert_eq!(
            plan_projected_column_copy(8, Some(0), "test").unwrap(),
            ProjectedColumnCopyPlan::Empty
        );
        assert_eq!(
            plan_projected_column_copy(8, Some(3), "test").unwrap(),
            ProjectedColumnCopyPlan::HostCountedPrefix { live_rows: 3 }
        );
        assert_eq!(
            plan_projected_column_copy(8, None, "test").unwrap(),
            ProjectedColumnCopyPlan::DeviceCounted { row_cap: 8 }
        );
        assert!(plan_projected_column_copy(0, Some(1), "test").is_err());
        assert!(plan_projected_column_copy(2, Some(3), "test").is_err());
        assert!(plan_projected_column_copy(u64::from(u32::MAX) + 1, None, "test").is_err());
    }

    #[test]
    fn validated_copy_bytes_bounds_prefix_and_rejects_overflow_or_short_source() {
        assert_eq!(
            validated_column_copy_bytes(1, 4, 8, "test", 0, 0).unwrap(),
            4
        );
        assert_eq!(
            validated_column_copy_bytes(3, 8, 24, "test", 1, 2).unwrap(),
            24
        );
        assert!(validated_column_copy_bytes(1, 0, 8, "test", 0, 0).is_err());
        assert!(validated_column_copy_bytes(3, 4, 8, "test", 0, 0).is_err());
        assert!(validated_column_copy_bytes(usize::MAX, 4, usize::MAX, "test", 0, 0).is_err());
    }
}
