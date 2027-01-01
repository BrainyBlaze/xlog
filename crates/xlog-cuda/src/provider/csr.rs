//! Zero-D2H stream-ordered GPU `CudaBuffer` → CSR (Compressed Sparse Row) packing
//! and reverse-mode edge-weight VJP scattering.

use std::sync::Arc;

use xlog_core::{Result, ScalarType, XlogError};

use crate::cuda_compat::{CudaStream, DeviceSlice, LaunchAsync, LaunchConfig};
use crate::device_runtime::{StreamId, XlogDeviceRuntime};
use crate::launch::{LaunchEnqueueError, LaunchRecorder};
use crate::memory::{CudaColumn, DeviceMemoryView, TrackedCudaSlice};
use crate::provider::{pack_kernels, CudaKernelProvider, PACK_MODULE};
use crate::CudaBuffer;

/// Sealed, immutable device-resident mapping used by
/// [`CudaKernelProvider::scatter_csr_weights_vjp_on_stream`].
///
/// Keeping `edge_capacity`, a private copy of `d_num_edges`, and
/// `orig_edge_indices` behind a private boundary guarantees that no safe Rust
/// caller can replace fields or mutate backing slices via
/// [`TrackedCudaSlice::slice`] to break the bijection invariant on `0..actual`.
struct CsrVjpMapping {
    edge_capacity: u32,
    d_num_edges: TrackedCudaSlice<u32>,
    orig_edge_indices: Option<TrackedCudaSlice<u32>>,
}

/// Device-resident CSR (Compressed Sparse Row) representation packed directly
/// from a GPU [`CudaBuffer`] without host transfers or host synchronization.
///
/// Fields are exposed through read-only accessors so callers cannot replace
/// `edge_capacity`, `d_num_edges`, or the internal edge permutation after
/// packing. Reverse-mode VJP scattering uses an internal immutable copy of
/// `(edge_capacity, d_num_edges, orig_edge_indices)` that is never aliased by
/// any public slice accessor.
pub struct DeviceCsrMatrix {
    num_rows: u32,
    edge_capacity: u64,
    d_num_edges: TrackedCudaSlice<u32>,
    row_offsets: TrackedCudaSlice<u32>,
    col_indices: TrackedCudaSlice<u32>,
    weights: Option<TrackedCudaSlice<f32>>,
    d_row_out_of_bounds: TrackedCudaSlice<u32>,
    vjp: CsrVjpMapping,
}

impl DeviceCsrMatrix {
    /// Bit 0 of `d_row_out_of_bounds`: at least one logical row or batch index is out of bounds.
    pub const FLAG_ROW_OUT_OF_BOUNDS: u32 = 1;
    /// Bit 1 of `d_row_out_of_bounds`: input device row count exceeded `edge_capacity`.
    pub const FLAG_COUNT_EXCEEDS_CAPACITY: u32 = 2;

    /// Number of rows covered by `row_offsets` (`row_offsets().len() == num_rows() + 1`).
    pub fn num_rows(&self) -> u32 {
        self.num_rows
    }

    /// Allocated element capacity of `col_indices` (and optional `weights`).
    pub fn edge_capacity(&self) -> u64 {
        self.edge_capacity
    }

    /// Device-resident logical edge count (`[1] u32`); valid prefix is `0..nnz`.
    pub fn d_num_edges(&self) -> &TrackedCudaSlice<u32> {
        &self.d_num_edges
    }

    /// Device-resident CSR row offsets (`[num_rows + 1] u32`).
    pub fn row_offsets(&self) -> &TrackedCudaSlice<u32> {
        &self.row_offsets
    }

    /// Device-resident sorted column indices (`[edge_capacity] u32`, valid prefix `0..nnz`).
    pub fn col_indices(&self) -> &TrackedCudaSlice<u32> {
        &self.col_indices
    }

    /// Optional device-resident FP32 edge weights aligned with `col_indices`.
    pub fn weights(&self) -> Option<&TrackedCudaSlice<f32>> {
        self.weights.as_ref()
    }

    /// Device-resident fail-closed status bitmask (`[1] u32`):
    /// `0` when the device count fits within `edge_capacity` and all logical
    /// row (and batch, for batched CSR) indices are in bounds; non-zero when
    /// [`Self::FLAG_ROW_OUT_OF_BOUNDS`] or [`Self::FLAG_COUNT_EXCEEDS_CAPACITY`]
    /// is set.
    pub fn d_row_out_of_bounds(&self) -> &TrackedCudaSlice<u32> {
        &self.d_row_out_of_bounds
    }

    /// Whether packing recorded a non-identity edge permutation (`false` on the
    /// zero-copy canonical fast path or zero edge capacity).
    pub fn has_orig_edge_indices(&self) -> bool {
        self.vjp.orig_edge_indices.is_some()
    }
}

/// Device-resident row-grouped batched CSR representation across
/// `num_batches` graphs of `rows_per_batch` rows each, packed in one
/// stream-ordered launch.
///
/// The inner [`DeviceCsrMatrix`] has `num_rows = num_batches * rows_per_batch`
/// and `row_offsets` of length `num_batches * rows_per_batch + 1`:
/// - Rows are grouped by `(batch, local_row)`: local row `(b, r)` spans
///   `csr.col_indices()[row_offsets[b * rows_per_batch + r] .. row_offsets[b * rows_per_batch + r + 1]]`.
/// - Entire batch `b` spans
///   `row_offsets[b * rows_per_batch] .. row_offsets[(b + 1) * rows_per_batch]`.
/// - **`col_indices` are preserved verbatim without any per-batch column offset.**
///   Multiplying directly against a single flat vector therefore treats all
///   batches as sharing one column space; consumers whose graphs use local
///   per-batch column numbering must either index per batch `b` using its
///   `row_offsets` segment or shift `col_indices` by `b * cols_per_batch` for
///   isolated block-diagonal SpMV/SpMM.
/// - [`CudaKernelProvider::scatter_csr_weights_vjp_on_stream`] applies directly
///   to `batched.csr()`.
pub struct DeviceBatchedCsrMatrix {
    num_batches: u32,
    rows_per_batch: u32,
    csr: DeviceCsrMatrix,
}

impl DeviceBatchedCsrMatrix {
    /// Number of graphs in the batch.
    pub fn num_batches(&self) -> u32 {
        self.num_batches
    }

    /// Number of rows per graph.
    pub fn rows_per_batch(&self) -> u32 {
        self.rows_per_batch
    }

    /// Underlying flattened row-grouped CSR storage.
    pub fn csr(&self) -> &DeviceCsrMatrix {
        &self.csr
    }
}

impl CudaKernelProvider {
    /// Pack a GPU [`CudaBuffer`] into a device-resident [`DeviceCsrMatrix`] on
    /// `launch_stream` with zero D2H transfers and zero host synchronization.
    ///
    /// - `row_col` and `col_col` must have type `ScalarType::U32` or `ScalarType::Symbol`.
    /// - `weight_col`, when `Some(idx)`, must have type `ScalarType::F32`.
    /// - When `input` is already canonically sorted by `(row_col, col_col)` and
    ///   uses XLOG-owned columns with exact byte length `row_cap * 4`, skips radix
    ///   sort (identity VJP mapping; [`DeviceCsrMatrix::has_orig_edge_indices`] is
    ///   `false`) and shallow-retains `col_indices` and optional `weights` while
    ///   still registering read dependencies on all retained columns so
    ///   `launch_stream` waits for their producers.
    /// - Otherwise runs stream-ordered [`Self::sort_recorded_with_permutation`]
    ///   on `[row_col, col_col]` and retains the exact stable permutation inside
    ///   the sealed VJP mapping for [`Self::scatter_csr_weights_vjp_on_stream`]
    ///   and [`Self::copy_csr_orig_edge_indices_on_stream`].
    pub fn pack_csr_on_stream(
        &self,
        input: &CudaBuffer,
        num_rows: u32,
        row_col: usize,
        col_col: usize,
        weight_col: Option<usize>,
        launch_stream: StreamId,
    ) -> Result<DeviceCsrMatrix> {
        const OP: &str = "pack_csr_on_stream";
        if num_rows == u32::MAX {
            return Err(XlogError::Kernel(format!(
                "{OP}: num_rows must be < u32::MAX so row_offsets has length num_rows + 1"
            )));
        }
        validate_csr_common_inputs(input, weight_col, OP)?;
        validate_csr_index_column(input, row_col, "row_col", OP)?;
        validate_csr_index_column(input, col_col, "col_col", OP)?;

        let (runtime, cu_stream) = self.resolve_csr_runtime_stream(launch_stream, OP)?;
        let row_cap = input.num_rows() as u32;
        let can_fast_path = can_use_zero_copy_csr_fast_path(
            input,
            row_cap,
            is_already_sorted_for_csr(input, row_col, col_col),
            col_col,
            weight_col,
        );
        let keys = dedup_key_cols(&[row_col, col_col]);
        let (sorted_owned, orig_edge_indices) =
            self.prepare_csr_source(input, &keys, can_fast_path, launch_stream)?;
        let source = sorted_owned.as_ref().unwrap_or(input);

        let input_d_num_rows = source.num_rows_device();
        let (col_indices, weights) =
            self.extract_csr_payload(source, row_cap, col_col, weight_col, OP)?;
        let row_offsets_len = (num_rows as usize) + 1;
        let mut row_offsets = self.memory.alloc::<u32>(row_offsets_len)?;
        let mut d_num_edges = self.memory.alloc::<u32>(1)?;
        let vjp_d_num_edges = self.memory.alloc::<u32>(1)?;
        let mut d_row_out_of_bounds = self.memory.alloc::<u32>(1)?;

        let mut rec = LaunchRecorder::new_strict(launch_stream);
        rec.read(input_d_num_rows);
        if row_cap > 0 {
            let read_cols = collect_unique_cols(&[Some(row_col), Some(col_col), weight_col]);
            record_csr_column_reads(&mut rec, source, &read_cols, OP)?;
        }
        rec.write(&row_offsets);
        rec.write(&d_num_edges);
        rec.write(&vjp_d_num_edges);
        rec.write(&d_row_out_of_bounds);
        rec.preflight(runtime)
            .map_err(|e| XlogError::Kernel(format!("{OP}: preflight failed: {e}")))?;

        let launch_config = csr_launch_config(row_offsets_len as u32);
        let csr_fn = self
            .device
            .inner()
            .get_func(PACK_MODULE, pack_kernels::PACK_CSR_ROW_OFFSETS_U32)
            .ok_or_else(|| {
                XlogError::Kernel("pack_csr_row_offsets_u32 kernel not found".to_string())
            })?;
        let sorted_rows_view = if row_cap > 0 {
            Some(self.csr_column_u32_view(source, row_col, row_cap as usize, OP)?)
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
                    // row_cap == 0 forces actual == 0 so sorted_rows is never read;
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
                XlogError::Kernel(format!("pack_csr_row_offsets_u32 launch failed: {e}"))
            })?;
            copy_u32_slice_async(&vjp_d_num_edges, &d_num_edges, 1, &cu_stream, OP)
        };

        // SAFETY: preflight retained every accessed allocation for this exact stream.
        let rec = unsafe { rec.enqueue_prepared_with(&cu_stream, enqueue) }
            .map_err(LaunchEnqueueError::into_xlog_error)?;
        rec.commit()
            .map_err(|e| XlogError::Kernel(format!("{OP}: commit failed: {e}")))?;

        Ok(DeviceCsrMatrix {
            num_rows,
            edge_capacity: source.num_rows(),
            d_num_edges,
            row_offsets,
            col_indices,
            weights,
            d_row_out_of_bounds,
            vjp: CsrVjpMapping {
                edge_capacity: row_cap,
                d_num_edges: vjp_d_num_edges,
                orig_edge_indices,
            },
        })
    }

    /// Pack a batched GPU [`CudaBuffer`] containing `(batch_col, row_col, col_col, [weight_col])`
    /// edges across `num_batches` graphs of `rows_per_batch` rows each into a
    /// row-grouped [`DeviceBatchedCsrMatrix`] in one stream-ordered launch
    /// with zero D2H transfers and zero host synchronization.
    ///
    /// Rows are grouped by `(batch_col, row_col)` into global rows
    /// `0..num_batches * rows_per_batch`, while `col_col` values are retained
    /// verbatim without adding a per-batch column offset.
    /// - `batch_col`, `row_col`, and `col_col` must have type `ScalarType::U32`
    ///   or `ScalarType::Symbol`.
    /// - `weight_col`, when `Some(idx)`, must have type `ScalarType::F32`.
    /// - `num_batches * rows_per_batch` must fit in `u32` and be `< u32::MAX`.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched CSR packing specifies graph dimensions, three index columns, optional weight column, and stream"
    )]
    pub fn pack_batched_csr_on_stream(
        &self,
        input: &CudaBuffer,
        num_batches: u32,
        rows_per_batch: u32,
        batch_col: usize,
        row_col: usize,
        col_col: usize,
        weight_col: Option<usize>,
        launch_stream: StreamId,
    ) -> Result<DeviceBatchedCsrMatrix> {
        const OP: &str = "pack_batched_csr_on_stream";
        let total_rows = num_batches.checked_mul(rows_per_batch).ok_or_else(|| {
            XlogError::Kernel(format!(
                "{OP}: num_batches({num_batches}) * rows_per_batch({rows_per_batch}) overflows u32"
            ))
        })?;
        if total_rows == u32::MAX {
            return Err(XlogError::Kernel(format!(
                "{OP}: num_batches * rows_per_batch must be < u32::MAX"
            )));
        }
        validate_csr_common_inputs(input, weight_col, OP)?;
        validate_csr_index_column(input, batch_col, "batch_col", OP)?;
        validate_csr_index_column(input, row_col, "row_col", OP)?;
        validate_csr_index_column(input, col_col, "col_col", OP)?;

        let (runtime, cu_stream) = self.resolve_csr_runtime_stream(launch_stream, OP)?;
        let row_cap = input.num_rows() as u32;
        let can_fast_path = can_use_zero_copy_csr_fast_path(
            input,
            row_cap,
            is_already_sorted_for_batched_csr(input, batch_col, row_col, col_col),
            col_col,
            weight_col,
        );
        let keys = dedup_key_cols(&[batch_col, row_col, col_col]);
        let (sorted_owned, orig_edge_indices) =
            self.prepare_csr_source(input, &keys, can_fast_path, launch_stream)?;
        let source = sorted_owned.as_ref().unwrap_or(input);

        let input_d_num_rows = source.num_rows_device();
        let (col_indices, weights) =
            self.extract_csr_payload(source, row_cap, col_col, weight_col, OP)?;
        let row_offsets_len = (total_rows as usize) + 1;
        let mut row_offsets = self.memory.alloc::<u32>(row_offsets_len)?;
        let mut d_num_edges = self.memory.alloc::<u32>(1)?;
        let vjp_d_num_edges = self.memory.alloc::<u32>(1)?;
        let mut d_row_out_of_bounds = self.memory.alloc::<u32>(1)?;

        let mut rec = LaunchRecorder::new_strict(launch_stream);
        rec.read(input_d_num_rows);
        if row_cap > 0 {
            let read_cols =
                collect_unique_cols(&[Some(batch_col), Some(row_col), Some(col_col), weight_col]);
            record_csr_column_reads(&mut rec, source, &read_cols, OP)?;
        }
        rec.write(&row_offsets);
        rec.write(&d_num_edges);
        rec.write(&vjp_d_num_edges);
        rec.write(&d_row_out_of_bounds);
        rec.preflight(runtime)
            .map_err(|e| XlogError::Kernel(format!("{OP}: preflight failed: {e}")))?;

        let launch_config = csr_launch_config(row_offsets_len as u32);
        let csr_fn = self
            .device
            .inner()
            .get_func(PACK_MODULE, pack_kernels::PACK_BATCHED_CSR_ROW_OFFSETS_U32)
            .ok_or_else(|| {
                XlogError::Kernel("pack_batched_csr_row_offsets_u32 kernel not found".to_string())
            })?;
        let sorted_views = if row_cap > 0 {
            Some((
                self.csr_column_u32_view(source, batch_col, row_cap as usize, OP)?,
                self.csr_column_u32_view(source, row_col, row_cap as usize, OP)?,
            ))
        } else {
            None
        };

        let packed_dims = (num_batches as u64) | ((rows_per_batch as u64) << 32);
        let enqueue = |enqueue: &crate::launch::CudaEnqueue<'_>| -> Result<()> {
            // SAFETY: d_row_out_of_bounds is a live owned 1-element u32 slice retained by preflight.
            let memset_res = unsafe {
                cudarc::driver::sys::cuMemsetD8Async(
                    d_row_out_of_bounds.device_ptr_value(),
                    0,
                    std::mem::size_of::<u32>(),
                    cu_stream.cu_stream(),
                )
            };
            if memset_res != cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS {
                return Err(XlogError::Kernel(format!(
                    "{OP}: cuMemsetD8Async(d_row_out_of_bounds) failed: {memset_res:?}"
                )));
            }

            match sorted_views.as_ref() {
                Some((batches_view, rows_view)) => {
                    // SAFETY: preflight retained every accessed slice for launch_stream;
                    // kernel signature matches pack_batched_csr_row_offsets_u32 in pack.cu.
                    unsafe {
                        csr_fn.clone().launch_in(
                            enqueue,
                            launch_config,
                            (
                                batches_view,
                                rows_view,
                                input_d_num_rows,
                                row_cap,
                                packed_dims,
                                &mut row_offsets,
                                &mut d_num_edges,
                                &mut d_row_out_of_bounds,
                            ),
                        )
                    }
                }
                None => {
                    // row_cap == 0 forces actual == 0 so batch/row arrays are never read;
                    // pass input_d_num_rows as a valid non-null device pointer.
                    // SAFETY: preflight retained every accessed slice for launch_stream.
                    unsafe {
                        csr_fn.clone().launch_in(
                            enqueue,
                            launch_config,
                            (
                                input_d_num_rows,
                                input_d_num_rows,
                                input_d_num_rows,
                                0u32,
                                packed_dims,
                                &mut row_offsets,
                                &mut d_num_edges,
                                &mut d_row_out_of_bounds,
                            ),
                        )
                    }
                }
            }
            .map_err(|e| {
                XlogError::Kernel(format!(
                    "pack_batched_csr_row_offsets_u32 launch failed: {e}"
                ))
            })?;
            copy_u32_slice_async(&vjp_d_num_edges, &d_num_edges, 1, &cu_stream, OP)
        };

        // SAFETY: preflight retained every accessed allocation for this exact stream.
        let rec = unsafe { rec.enqueue_prepared_with(&cu_stream, enqueue) }
            .map_err(LaunchEnqueueError::into_xlog_error)?;
        rec.commit()
            .map_err(|e| XlogError::Kernel(format!("{OP}: commit failed: {e}")))?;

        Ok(DeviceBatchedCsrMatrix {
            num_batches,
            rows_per_batch,
            csr: DeviceCsrMatrix {
                num_rows: total_rows,
                edge_capacity: source.num_rows(),
                d_num_edges,
                row_offsets,
                col_indices,
                weights,
                d_row_out_of_bounds,
                vjp: CsrVjpMapping {
                    edge_capacity: row_cap,
                    d_num_edges: vjp_d_num_edges,
                    orig_edge_indices,
                },
            },
        })
    }

    /// Copy the device-resident stable edge permutation (`[edge_capacity] u32`,
    /// valid prefix `0..nnz` and zero-filled padded tail `[nnz..edge_capacity)`)
    /// from a packed [`DeviceCsrMatrix`] into a fresh owned slice on
    /// `launch_stream` with zero D2H transfers and zero host sync.
    ///
    /// Returns `Ok(None)` when packing took the zero-copy identity fast path or
    /// had zero edge capacity. Copying preserves the immutability of the
    /// internal VJP mapping inside `csr`.
    pub fn copy_csr_orig_edge_indices_on_stream(
        &self,
        csr: &DeviceCsrMatrix,
        launch_stream: StreamId,
    ) -> Result<Option<TrackedCudaSlice<u32>>> {
        const OP: &str = "copy_csr_orig_edge_indices_on_stream";
        let (runtime, cu_stream) = self.resolve_csr_runtime_stream(launch_stream, OP)?;
        let Some(perm) = csr.vjp.orig_edge_indices.as_ref() else {
            return Ok(None);
        };
        let len = perm.len();
        let copy = self.memory.alloc::<u32>(len)?;
        if len == 0 {
            return Ok(Some(copy));
        }

        let mut rec = LaunchRecorder::new_strict(launch_stream);
        rec.read(perm);
        rec.write(&copy);
        rec.preflight(runtime)
            .map_err(|e| XlogError::Kernel(format!("{OP}: preflight failed: {e}")))?;

        let enqueue = |_enqueue: &crate::launch::CudaEnqueue<'_>| -> Result<()> {
            copy_u32_slice_async(&copy, perm, len, &cu_stream, OP)
        };
        // SAFETY: preflight retained both allocations for launch_stream.
        let rec = unsafe { rec.enqueue_prepared_with(&cu_stream, enqueue) }
            .map_err(LaunchEnqueueError::into_xlog_error)?;
        rec.commit()
            .map_err(|e| XlogError::Kernel(format!("{OP}: commit failed: {e}")))?;

        Ok(Some(copy))
    }

    /// Scatter reverse-mode FP32 edge-weight gradients from packed CSR order
    /// back into the original input edge order on `launch_stream` with zero
    /// D2H transfers and zero host synchronization.
    ///
    /// Works identically for single-graph [`DeviceCsrMatrix`] and
    /// [`DeviceBatchedCsrMatrix::csr`], supporting both sorted permutations
    /// and canonical identity fast-path CSRs. Unused padded tail slots
    /// `[nnz..edge_capacity)` are deterministically zeroed (`0.0f32`).
    pub fn scatter_csr_weights_vjp_on_stream(
        &self,
        csr: &DeviceCsrMatrix,
        grad_csr_weights: &TrackedCudaSlice<f32>,
        launch_stream: StreamId,
    ) -> Result<TrackedCudaSlice<f32>> {
        const OP: &str = "scatter_csr_weights_vjp_on_stream";
        let edge_cap = csr.vjp.edge_capacity as usize;
        if grad_csr_weights.len() < edge_cap {
            return Err(XlogError::Kernel(format!(
                "{OP}: grad_csr_weights length {} is smaller than edge_capacity {}",
                grad_csr_weights.len(),
                edge_cap
            )));
        }
        debug_assert_eq!(csr.vjp.d_num_edges.len(), 1);
        debug_assert!(csr
            .vjp
            .orig_edge_indices
            .as_ref()
            .is_none_or(|p| p.len() == edge_cap));

        let (runtime, cu_stream) = self.resolve_csr_runtime_stream(launch_stream, OP)?;
        if edge_cap == 0 {
            return self.memory.alloc::<f32>(0);
        }

        let mut grad_input_weights = self.memory.alloc::<f32>(edge_cap)?;
        let mut rec = LaunchRecorder::new_strict(launch_stream);
        rec.read(&csr.vjp.d_num_edges);
        rec.read(grad_csr_weights);
        if let Some(perm) = csr.vjp.orig_edge_indices.as_ref() {
            rec.read(perm);
        }
        rec.write(&grad_input_weights);
        rec.preflight(runtime)
            .map_err(|e| XlogError::Kernel(format!("{OP}: preflight failed: {e}")))?;

        let launch_config = csr_launch_config(edge_cap as u32);
        let scatter_fn = self
            .device
            .inner()
            .get_func(PACK_MODULE, pack_kernels::SCATTER_CSR_WEIGHTS_VJP_F32)
            .ok_or_else(|| {
                XlogError::Kernel("scatter_csr_weights_vjp_f32 kernel not found".to_string())
            })?;

        let enqueue = |enqueue: &crate::launch::CudaEnqueue<'_>| -> Result<()> {
            let (perm_slice, has_permutation) = match csr.vjp.orig_edge_indices.as_ref() {
                Some(perm) => (perm, 1u32),
                None => (&csr.vjp.d_num_edges, 0u32),
            };
            // SAFETY: preflight retained every accessed slice for launch_stream;
            // vjp mapping is immutable and sealed inside DeviceCsrMatrix so
            // orig_edge_indices[0..actual] is a bijection onto 0..actual, and
            // when has_permutation == 0 the kernel never reads perm_slice.
            unsafe {
                scatter_fn.clone().launch_in(
                    enqueue,
                    launch_config,
                    (
                        grad_csr_weights,
                        perm_slice,
                        &csr.vjp.d_num_edges,
                        csr.vjp.edge_capacity,
                        has_permutation,
                        &mut grad_input_weights,
                    ),
                )
            }
            .map_err(|e| {
                XlogError::Kernel(format!("scatter_csr_weights_vjp_f32 launch failed: {e}"))
            })?;
            Ok(())
        };

        // SAFETY: preflight retained every accessed allocation for this exact stream.
        let rec = unsafe { rec.enqueue_prepared_with(&cu_stream, enqueue) }
            .map_err(LaunchEnqueueError::into_xlog_error)?;
        rec.commit()
            .map_err(|e| XlogError::Kernel(format!("{OP}: commit failed: {e}")))?;

        Ok(grad_input_weights)
    }

    fn resolve_csr_runtime_stream(
        &self,
        launch_stream: StreamId,
        op_name: &str,
    ) -> Result<(&Arc<XlogDeviceRuntime>, Arc<CudaStream>)> {
        let runtime = self.memory.runtime().ok_or_else(|| {
            XlogError::Kernel(format!(
                "{op_name} requires a runtime-backed GpuMemoryManager"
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
        Ok((runtime, cu_stream))
    }

    fn prepare_csr_source(
        &self,
        input: &CudaBuffer,
        keys: &[usize],
        can_fast_path: bool,
        launch_stream: StreamId,
    ) -> Result<(Option<CudaBuffer>, Option<TrackedCudaSlice<u32>>)> {
        if can_fast_path {
            return Ok((None, None));
        }
        let (sorted, perm) = self.sort_recorded_with_permutation(input, keys, launch_stream)?;
        Ok((Some(sorted), Some(perm)))
    }

    fn extract_csr_payload(
        &self,
        source: &CudaBuffer,
        row_cap: u32,
        col_col: usize,
        weight_col: Option<usize>,
        op_name: &str,
    ) -> Result<(TrackedCudaSlice<u32>, Option<TrackedCudaSlice<f32>>)> {
        let col_indices = if row_cap == 0 {
            self.memory.alloc::<u32>(0)?
        } else {
            owned_column_slice(source, col_col, op_name)?.try_into_typed::<u32>()?
        };
        let weights = match weight_col {
            None => None,
            Some(_) if row_cap == 0 => Some(self.memory.alloc::<f32>(0)?),
            Some(w_col) => {
                Some(owned_column_slice(source, w_col, op_name)?.try_into_typed::<f32>()?)
            }
        };
        Ok((col_indices, weights))
    }

    fn csr_column_u32_view(
        &self,
        source: &CudaBuffer,
        col_idx: usize,
        row_cap: usize,
        op_name: &str,
    ) -> Result<DeviceMemoryView<u32>> {
        let col_buf = source.column(col_idx).ok_or_else(|| {
            XlogError::Kernel(format!("{op_name}: column {col_idx} missing before launch"))
        })?;
        self.column_as_u32_view(col_buf, row_cap)
    }
}

fn copy_u32_slice_async(
    dst: &TrackedCudaSlice<u32>,
    src: &TrackedCudaSlice<u32>,
    len: usize,
    cu_stream: &CudaStream,
    op_name: &str,
) -> Result<()> {
    let bytes = len
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| XlogError::Kernel(format!("{op_name}: copy byte length overflow")))?;
    // SAFETY: caller retained live src/dst allocations of at least `len` u32 elements
    // through LaunchRecorder::preflight for cu_stream.
    let res = unsafe {
        cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
            dst.device_ptr_value(),
            src.device_ptr_value(),
            bytes,
            cu_stream.cu_stream(),
        )
    };
    if res != cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS {
        return Err(XlogError::Kernel(format!(
            "{op_name}: cuMemcpyDtoDAsync_v2 failed: {res:?}"
        )));
    }
    Ok(())
}

fn csr_launch_config(num_threads: u32) -> LaunchConfig {
    let block_size = 256u32;
    let grid_size = num_threads.div_ceil(block_size);
    LaunchConfig {
        grid_dim: (grid_size, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn dedup_key_cols(raw: &[usize]) -> Vec<usize> {
    let mut keys = Vec::with_capacity(raw.len());
    for &col in raw {
        if !keys.contains(&col) {
            keys.push(col);
        }
    }
    keys
}

fn collect_unique_cols(raw: &[Option<usize>]) -> Vec<usize> {
    let mut cols = Vec::with_capacity(raw.len());
    for col in raw.iter().flatten().copied() {
        if !cols.contains(&col) {
            cols.push(col);
        }
    }
    cols
}

fn record_csr_column_reads(
    rec: &mut LaunchRecorder,
    source: &CudaBuffer,
    cols: &[usize],
    op_name: &str,
) -> Result<()> {
    for &col_idx in cols {
        let col_buf = source.column(col_idx).ok_or_else(|| {
            XlogError::Kernel(format!(
                "{op_name}: column {col_idx} missing from source buffer"
            ))
        })?;
        rec.read_column(col_buf);
    }
    Ok(())
}

fn validate_csr_common_inputs(
    input: &CudaBuffer,
    weight_col: Option<usize>,
    op_name: &str,
) -> Result<()> {
    if input.num_rows() > u32::MAX as u64 {
        return Err(XlogError::Kernel(format!(
            "{op_name} supports at most {} rows, got {}",
            u32::MAX,
            input.num_rows()
        )));
    }
    if input.num_rows_device().len() != 1 {
        return Err(XlogError::Kernel(format!(
            "{op_name}: num_rows_device must have length 1, got {}",
            input.num_rows_device().len()
        )));
    }
    if let Some(w_col) = weight_col {
        if w_col >= input.arity() {
            return Err(XlogError::Kernel(format!(
                "{op_name}: weight_col {w_col} out of bounds (arity {})",
                input.arity()
            )));
        }
        let ty = input.schema.column_type(w_col).ok_or_else(|| {
            XlogError::Kernel(format!("{op_name}: weight_col {w_col} has no type"))
        })?;
        if ty != ScalarType::F32 {
            return Err(XlogError::Kernel(format!(
                "{op_name}: weight_col {w_col} must be F32, got {ty:?}"
            )));
        }
    }
    validate_buffer_column_byte_lengths(input, op_name)
}

fn validate_csr_index_column(
    input: &CudaBuffer,
    col: usize,
    label: &str,
    op_name: &str,
) -> Result<()> {
    if col >= input.arity() {
        return Err(XlogError::Kernel(format!(
            "{op_name}: {label} {col} out of bounds (arity {})",
            input.arity()
        )));
    }
    let ty = input
        .schema
        .column_type(col)
        .ok_or_else(|| XlogError::Kernel(format!("{op_name}: {label} {col} has no type")))?;
    if !matches!(ty, ScalarType::U32 | ScalarType::Symbol) {
        return Err(XlogError::Kernel(format!(
            "{op_name}: {label} {col} must be U32 or Symbol, got {ty:?}"
        )));
    }
    Ok(())
}

fn can_use_zero_copy_csr_fast_path(
    input: &CudaBuffer,
    row_cap: u32,
    already_sorted: bool,
    col_col: usize,
    weight_col: Option<usize>,
) -> bool {
    let expected_u32_bytes = (row_cap as usize) * std::mem::size_of::<u32>();
    row_cap == 0
        || (already_sorted
            && owned_column_matches_byte_len(input, col_col, expected_u32_bytes)
            && weight_col
                .is_none_or(|w| owned_column_matches_byte_len(input, w, expected_u32_bytes)))
}

fn is_already_sorted_for_csr(input: &CudaBuffer, row_col: usize, col_col: usize) -> bool {
    (row_col == 0 && input.canonical_col0_strictly_ascending())
        || (row_col == 0
            && (col_col == 0 || col_col == 1)
            && input.canonical_full_row_set_certified())
}

fn is_already_sorted_for_batched_csr(
    input: &CudaBuffer,
    batch_col: usize,
    row_col: usize,
    col_col: usize,
) -> bool {
    (batch_col == 0 && input.canonical_col0_strictly_ascending())
        || (batch_col == 0
            && row_col == 1
            && matches!(col_col, 0..=2)
            && input.canonical_full_row_set_certified())
}

fn validate_buffer_column_byte_lengths(input: &CudaBuffer, op_name: &str) -> Result<()> {
    let row_cap = usize::try_from(input.num_rows())
        .map_err(|_| XlogError::Kernel(format!("{op_name}: row_cap overflows usize")))?;
    for col_idx in 0..input.arity() {
        let col = input.column(col_idx).ok_or_else(|| {
            XlogError::Kernel(format!(
                "{op_name}: missing column {col_idx} for arity {}",
                input.arity()
            ))
        })?;
        let elem_size = input
            .schema
            .column_type(col_idx)
            .ok_or_else(|| {
                XlogError::Kernel(format!("{op_name}: column {col_idx} has no schema type"))
            })?
            .size_bytes();
        let required_bytes = row_cap.checked_mul(elem_size).ok_or_else(|| {
            XlogError::Kernel(format!(
                "{op_name}: byte length overflow for column {col_idx}"
            ))
        })?;
        let actual_bytes = DeviceSlice::len(col);
        if actual_bytes < required_bytes {
            return Err(XlogError::Kernel(format!(
                "{op_name}: column {col_idx} has {actual_bytes} bytes, fewer than row_cap({row_cap}) * elem_size({elem_size}) = {required_bytes}"
            )));
        }
    }
    Ok(())
}

fn owned_column_matches_byte_len(input: &CudaBuffer, col: usize, expected_bytes: usize) -> bool {
    matches!(input.column(col), Some(CudaColumn::Owned(slice)) if slice.len() == expected_bytes)
}

fn owned_column_slice(
    input: &CudaBuffer,
    col: usize,
    op_name: &str,
) -> Result<TrackedCudaSlice<u8>> {
    match input.column(col) {
        Some(CudaColumn::Owned(slice)) => Ok(slice.retain()),
        Some(_) => Err(XlogError::Kernel(format!(
            "{op_name}: expected owned column {col} after sort"
        ))),
        None => Err(XlogError::Kernel(format!(
            "{op_name}: column {col} missing"
        ))),
    }
}
