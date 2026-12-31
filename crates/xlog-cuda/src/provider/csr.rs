//! Zero-D2H stream-ordered GPU `CudaBuffer` → CSR (Compressed Sparse Row) packing.

use xlog_core::{Result, ScalarType, XlogError};

use crate::cuda_compat::{DeviceSlice, LaunchAsync, LaunchConfig};
use crate::device_runtime::StreamId;
use crate::launch::{LaunchEnqueueError, LaunchRecorder};
use crate::memory::{CudaColumn, TrackedCudaSlice};
use crate::provider::{pack_kernels, CudaKernelProvider, PACK_MODULE};
use crate::CudaBuffer;

/// Device-resident CSR (Compressed Sparse Row) representation packed directly
/// from a GPU [`CudaBuffer`] without host transfers or host synchronization.
pub struct DeviceCsrMatrix {
    /// Number of rows covered by `row_offsets` (`row_offsets.len() == num_rows + 1`).
    pub num_rows: u32,
    /// Allocated element capacity of `col_indices` (and optional `weights`).
    pub edge_capacity: u64,
    /// Device-resident logical edge count (`[1] u32`); valid prefix is `0..nnz`.
    pub d_num_edges: TrackedCudaSlice<u32>,
    /// Device-resident CSR row offsets (`[num_rows + 1] u32`).
    pub row_offsets: TrackedCudaSlice<u32>,
    /// Device-resident sorted column indices (`[edge_capacity] u32`, valid prefix `0..nnz`).
    pub col_indices: TrackedCudaSlice<u32>,
    /// Optional device-resident FP32 edge weights aligned with `col_indices`.
    pub weights: Option<TrackedCudaSlice<f32>>,
    /// Device-resident fail-closed status bitmask (`[1] u32`):
    /// `0` when the device count fits within `edge_capacity` and all logical
    /// row indices are in `0..num_rows`; non-zero when
    /// [`Self::FLAG_ROW_OUT_OF_BOUNDS`] or [`Self::FLAG_COUNT_EXCEEDS_CAPACITY`]
    /// is set.
    pub d_row_out_of_bounds: TrackedCudaSlice<u32>,
}

impl DeviceCsrMatrix {
    /// Bit 0 of `d_row_out_of_bounds`: at least one logical row index is `>= num_rows`.
    pub const FLAG_ROW_OUT_OF_BOUNDS: u32 = 1;
    /// Bit 1 of `d_row_out_of_bounds`: input device row count exceeded `edge_capacity`.
    pub const FLAG_COUNT_EXCEEDS_CAPACITY: u32 = 2;
}

impl CudaKernelProvider {
    /// Pack a GPU [`CudaBuffer`] into a device-resident [`DeviceCsrMatrix`] on
    /// `launch_stream` with zero D2H transfers and zero host synchronization.
    ///
    /// - `row_col` and `col_col` must have type `ScalarType::U32` or `ScalarType::Symbol`.
    /// - `weight_col`, when `Some(idx)`, must have type `ScalarType::F32`.
    /// - When `input` is already canonically sorted by `(row_col, col_col)` and
    ///   uses XLOG-owned columns with exact byte length `row_cap * 4`, skips radix
    ///   sort and shallow-retains `col_indices` and optional `weights` with zero
    ///   D2D copies (`d_num_edges` is always a fresh `[1] u32` clamped to
    ///   `edge_capacity` so the input count is never mutated or aliased).
    /// - Otherwise runs stream-ordered [`Self::sort_recorded`] on `[row_col, col_col]`
    ///   before computing `row_offsets` on `launch_stream`.
    pub fn pack_csr_on_stream(
        &self,
        input: &CudaBuffer,
        num_rows: u32,
        row_col: usize,
        col_col: usize,
        weight_col: Option<usize>,
        launch_stream: StreamId,
    ) -> Result<DeviceCsrMatrix> {
        if num_rows == u32::MAX {
            return Err(XlogError::Kernel(
                "pack_csr_on_stream: num_rows must be < u32::MAX so row_offsets has length num_rows + 1"
                    .to_string(),
            ));
        }
        if input.num_rows() > u32::MAX as u64 {
            return Err(XlogError::Kernel(format!(
                "pack_csr_on_stream supports at most {} rows, got {}",
                u32::MAX,
                input.num_rows()
            )));
        }
        if input.num_rows_device().len() != 1 {
            return Err(XlogError::Kernel(format!(
                "pack_csr_on_stream: num_rows_device must have length 1, got {}",
                input.num_rows_device().len()
            )));
        }
        validate_csr_index_column(input, row_col, "row_col")?;
        validate_csr_index_column(input, col_col, "col_col")?;
        if let Some(w_col) = weight_col {
            if w_col >= input.arity() {
                return Err(XlogError::Kernel(format!(
                    "pack_csr_on_stream: weight_col {} out of bounds (arity {})",
                    w_col,
                    input.arity()
                )));
            }
            let ty = input.schema.column_type(w_col).ok_or_else(|| {
                XlogError::Kernel(format!(
                    "pack_csr_on_stream: weight_col {} has no type",
                    w_col
                ))
            })?;
            if ty != ScalarType::F32 {
                return Err(XlogError::Kernel(format!(
                    "pack_csr_on_stream: weight_col {} must be F32, got {:?}",
                    w_col, ty
                )));
            }
        }
        validate_buffer_column_byte_lengths(input)?;

        let runtime = self.memory.runtime().ok_or_else(|| {
            XlogError::Kernel(
                "pack_csr_on_stream requires a runtime-backed GpuMemoryManager".to_string(),
            )
        })?;
        let cu_stream = runtime
            .stream_pool()
            .resolve(launch_stream)
            .ok_or_else(|| {
                XlogError::Kernel(format!(
                    "pack_csr_on_stream: launch_stream StreamId({}) does not resolve",
                    launch_stream.0
                ))
            })?;

        let row_cap = input.num_rows() as u32;
        let expected_u32_bytes = (row_cap as usize) * std::mem::size_of::<u32>();
        let can_zero_copy_fast_path = row_cap == 0
            || (is_already_sorted_for_csr(input, row_col, col_col)
                && owned_column_matches_byte_len(input, col_col, expected_u32_bytes)
                && weight_col
                    .is_none_or(|w| owned_column_matches_byte_len(input, w, expected_u32_bytes)));

        let sorted_owned: Option<CudaBuffer> = if can_zero_copy_fast_path {
            None
        } else {
            let keys: &[usize] = if row_col == col_col {
                &[row_col]
            } else {
                &[row_col, col_col]
            };
            Some(self.sort_recorded(input, keys, launch_stream)?)
        };
        let source = sorted_owned.as_ref().unwrap_or(input);

        let input_d_num_rows = source.num_rows_device();
        let col_indices = if row_cap == 0 {
            self.memory.alloc::<u32>(0)?
        } else {
            owned_column_slice(source, col_col)?.try_into_typed::<u32>()?
        };
        let weights = match weight_col {
            None => None,
            Some(_) if row_cap == 0 => Some(self.memory.alloc::<f32>(0)?),
            Some(w_col) => Some(owned_column_slice(source, w_col)?.try_into_typed::<f32>()?),
        };

        let row_offsets_len = (num_rows as usize) + 1;
        let mut row_offsets = self.memory.alloc::<u32>(row_offsets_len)?;
        let mut d_num_edges = self.memory.alloc::<u32>(1)?;
        let mut d_row_out_of_bounds = self.memory.alloc::<u32>(1)?;

        let mut rec = LaunchRecorder::new_strict(launch_stream);
        rec.read(input_d_num_rows);
        if row_cap > 0 {
            let row_col_buf = source.column(row_col).ok_or_else(|| {
                XlogError::Kernel(format!(
                    "pack_csr_on_stream: row_col {} missing from source buffer",
                    row_col
                ))
            })?;
            rec.read_column(row_col_buf);
        }
        rec.write(&row_offsets);
        rec.write(&d_num_edges);
        rec.write(&d_row_out_of_bounds);
        rec.preflight(runtime).map_err(|e| {
            XlogError::Kernel(format!("pack_csr_on_stream: preflight failed: {}", e))
        })?;

        let block_size = 256u32;
        let grid_size = (row_offsets_len as u32).div_ceil(block_size);
        let launch_config = LaunchConfig {
            grid_dim: (grid_size, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };
        let csr_fn = self
            .device
            .inner()
            .get_func(PACK_MODULE, pack_kernels::PACK_CSR_ROW_OFFSETS_U32)
            .ok_or_else(|| {
                XlogError::Kernel("pack_csr_row_offsets_u32 kernel not found".to_string())
            })?;

        let sorted_rows_view = if row_cap > 0 {
            let row_col_buf = source.column(row_col).ok_or_else(|| {
                XlogError::Kernel(format!(
                    "pack_csr_on_stream: row_col {} missing before launch",
                    row_col
                ))
            })?;
            Some(self.column_as_u32_view(row_col_buf, row_cap as usize)?)
        } else {
            None
        };

        let enqueue = |enqueue: &crate::launch::CudaEnqueue<'_>| -> Result<()> {
            match sorted_rows_view.as_ref() {
                Some(rows_view) => {
                    // SAFETY: preflight retained every accessed slice for launch_stream;
                    // kernel signature matches pack_csr_row_offsets_u32 in pack.cu.
                    unsafe {
                        csr_fn.clone().launch_in(
                            enqueue,
                            launch_config,
                            (
                                rows_view,
                                input_d_num_rows,
                                row_cap,
                                num_rows,
                                &mut row_offsets,
                                &mut d_num_edges,
                                &mut d_row_out_of_bounds,
                            ),
                        )
                    }
                }
                None => {
                    // row_cap == 0 forces actual == 0 in kernel so sorted_rows is never read;
                    // pass input_d_num_rows as a valid non-null device pointer.
                    // SAFETY: preflight retained every accessed slice for launch_stream.
                    unsafe {
                        csr_fn.clone().launch_in(
                            enqueue,
                            launch_config,
                            (
                                input_d_num_rows,
                                input_d_num_rows,
                                0u32,
                                num_rows,
                                &mut row_offsets,
                                &mut d_num_edges,
                                &mut d_row_out_of_bounds,
                            ),
                        )
                    }
                }
            }
            .map_err(|e| {
                XlogError::Kernel(format!("pack_csr_row_offsets_u32 launch failed: {}", e))
            })?;
            Ok(())
        };

        // SAFETY: preflight retained every accessed allocation for this exact stream.
        let rec = unsafe { rec.enqueue_prepared_with(&cu_stream, enqueue) }
            .map_err(LaunchEnqueueError::into_xlog_error)?;
        rec.commit()
            .map_err(|e| XlogError::Kernel(format!("pack_csr_on_stream: commit failed: {}", e)))?;

        Ok(DeviceCsrMatrix {
            num_rows,
            edge_capacity: source.num_rows(),
            d_num_edges,
            row_offsets,
            col_indices,
            weights,
            d_row_out_of_bounds,
        })
    }
}

fn validate_csr_index_column(input: &CudaBuffer, col: usize, label: &str) -> Result<()> {
    if col >= input.arity() {
        return Err(XlogError::Kernel(format!(
            "pack_csr_on_stream: {label} {} out of bounds (arity {})",
            col,
            input.arity()
        )));
    }
    let ty = input.schema.column_type(col).ok_or_else(|| {
        XlogError::Kernel(format!("pack_csr_on_stream: {label} {} has no type", col))
    })?;
    if !matches!(ty, ScalarType::U32 | ScalarType::Symbol) {
        return Err(XlogError::Kernel(format!(
            "pack_csr_on_stream: {label} {} must be U32 or Symbol, got {:?}",
            col, ty
        )));
    }
    Ok(())
}

fn is_already_sorted_for_csr(input: &CudaBuffer, row_col: usize, col_col: usize) -> bool {
    (row_col == 0 && input.canonical_col0_strictly_ascending())
        || (row_col == 0
            && (col_col == 0 || col_col == 1)
            && input.canonical_full_row_set_certified())
}

fn validate_buffer_column_byte_lengths(input: &CudaBuffer) -> Result<()> {
    let row_cap = usize::try_from(input.num_rows()).map_err(|_| {
        XlogError::Kernel("pack_csr_on_stream: row_cap overflows usize".to_string())
    })?;
    for col_idx in 0..input.arity() {
        let col = input.column(col_idx).ok_or_else(|| {
            XlogError::Kernel(format!(
                "pack_csr_on_stream: missing column {} for arity {}",
                col_idx,
                input.arity()
            ))
        })?;
        let elem_size = input
            .schema
            .column_type(col_idx)
            .ok_or_else(|| {
                XlogError::Kernel(format!(
                    "pack_csr_on_stream: column {} has no schema type",
                    col_idx
                ))
            })?
            .size_bytes();
        let required_bytes = row_cap.checked_mul(elem_size).ok_or_else(|| {
            XlogError::Kernel(format!(
                "pack_csr_on_stream: byte length overflow for column {}",
                col_idx
            ))
        })?;
        let actual_bytes = DeviceSlice::len(col);
        if actual_bytes < required_bytes {
            return Err(XlogError::Kernel(format!(
                "pack_csr_on_stream: column {} has {} bytes, fewer than row_cap({}) * elem_size({}) = {}",
                col_idx, actual_bytes, row_cap, elem_size, required_bytes
            )));
        }
    }
    Ok(())
}

fn owned_column_matches_byte_len(input: &CudaBuffer, col: usize, expected_bytes: usize) -> bool {
    matches!(input.column(col), Some(CudaColumn::Owned(slice)) if slice.len() == expected_bytes)
}

fn owned_column_slice(input: &CudaBuffer, col: usize) -> Result<TrackedCudaSlice<u8>> {
    match input.column(col) {
        Some(CudaColumn::Owned(slice)) => Ok(slice.retain()),
        Some(_) => Err(XlogError::Kernel(format!(
            "pack_csr_on_stream: expected owned column {} after sort",
            col
        ))),
        None => Err(XlogError::Kernel(format!(
            "pack_csr_on_stream: column {} missing",
            col
        ))),
    }
}
