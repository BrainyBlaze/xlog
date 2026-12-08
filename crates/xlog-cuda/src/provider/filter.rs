//! Filter and compare operations on GPU buffers.
//!
//! Generic versions of `filter`, `compare_columns`, plus the shared helpers
//! `compare_const_mask` and `compare_columns_mask` (moved from mod.rs).

use crate::{DeviceRepr, DeviceSlice, KernelScalar, LaunchAsync, LaunchConfig};
use xlog_core::{Result, ScalarType, XlogError};

use super::{filter_kernels, scan_kernels, FILTER_MODULE, SCAN_MODULE};
use crate::device_runtime::StreamId;
use crate::launch::LaunchRecorder;
use crate::memory::{CudaColumn, DeviceMemoryView, DeviceRead, TrackedCudaSlice};
use crate::type_seam::GpuScalar;
use crate::{CompareOp, CudaBuffer};

impl super::CudaKernelProvider {
    // ------------------------------------------------------------------
    // Generic public API
    // ------------------------------------------------------------------

    /// Generic compare-columns: produce a device mask for `left <op> right`.
    ///
    /// Replaces: `compare_columns_u32`, `compare_columns_i32`, `compare_columns_i64`,
    /// `compare_columns_u64`, `compare_columns_f32`, `compare_columns_f64`,
    /// `compare_columns_u8`.
    pub fn compare_columns<T: GpuScalar>(
        &self,
        input: &CudaBuffer,
        left: usize,
        right: usize,
        op: CompareOp,
    ) -> Result<TrackedCudaSlice<u8>> {
        self.compare_columns_mask::<T>(
            input,
            left,
            right,
            op,
            T::allowed_scalar_types(),
            T::compare_col_kernel(),
        )
    }

    /// Generic filter: keep rows where `column[col] <op> value`.
    ///
    /// Dispatches between fused compare+scan+compact (u32, f64) and
    /// mask+compact (all other types).
    ///
    /// Replaces: `filter_u32`, `filter_f64`, `filter_i32`, `filter_u64`,
    /// `filter_f32`, `filter_bool`.
    pub fn filter<T: GpuScalar>(
        &self,
        input: &CudaBuffer,
        col: usize,
        value: T,
        op: CompareOp,
    ) -> Result<CudaBuffer> {
        // Opt-in dispatch: route through the recorded filter path
        // when the env var is set AND the manager is runtime-backed
        // AND a launch stream can be acquired from the pool.
        // Default behavior is unchanged (legacy fused / mask+compact).
        if Self::use_recorded_filters_env()? {
            if let Some(launch_stream) = self.recorded_op_stream_or_init() {
                return self.filter_recorded::<T>(input, col, value, op, launch_stream);
            }
        }

        if input.is_empty() {
            return self.create_empty_buffer(input.schema.clone());
        }

        if T::filter_scan_phase1_kernel().is_some() {
            // Fused compare+scan+compact path (u32, f64).
            self.filter_fused_scan::<T>(input, col, value, op)
        } else {
            // Mask + compact path (i32, u64, f32, i64, u8, bool).
            let mask = self.compare_const_mask::<T>(
                input,
                col,
                value,
                op,
                T::allowed_scalar_types(),
                T::filter_compare_kernel(),
            )?;
            self.filter_by_device_mask(input, &mask)
        }
    }

    /// Strict-recorder, end-to-end variant of [`Self::filter`] —
    /// the first composed migrated DATA path.
    ///
    /// Composes [`Self::compare_const_mask_recorded`] and
    /// [`Self::compact_buffer_by_device_mask_counted_recorded`]
    /// on a single `launch_stream`. Each primitive builds its
    /// own [`crate::launch::LaunchRecorder`], records its uses,
    /// preflights, runs its kernels, and commits independently.
    ///
    /// Composition correctness rests on the runtime's
    /// "record-all, wait-all" semantics: every
    /// `record_block_use` call APPENDS a fresh event to the
    /// live entry's `last_use_events: Vec<CudaEvent>`, and
    /// `deallocate` waits on EVERY event in that vector before
    /// queueing `cuMemFreeAsync`. So the compare's commit and
    /// the compact's later commit each push their own event
    /// for `input.column[i]` (and other shared buffers), and
    /// the deallocate gates the free behind both — closing
    /// the cross-stream lifetime gap end-to-end. (Latest-event
    /// coalescing per `(block, launch_stream)` is a possible
    /// future optimization; today every recorded use is
    /// retained and waited on.)
    ///
    /// # Dispatch
    /// For types with a fused `filter_compare_*_scan_phase1`
    /// kernel (`u32`, `f64`), routes to
    /// [`Self::filter_fused_scan_recorded`] — single-pass
    /// compare+scan+compact mirror of the legacy fast path.
    /// For all other types, composes
    /// [`Self::compare_const_mask_recorded`] +
    /// [`Self::compact_buffer_by_device_mask_counted_recorded`].
    ///
    /// # Errors
    /// Propagates the structured `XlogError::Kernel` errors
    /// produced by either underlying recorded primitive
    /// (legacy manager, unresolved launch_stream, external
    /// column, preflight / commit failures, kernel launch
    /// failures, `cu_stream.synchronize()` before host scalar
    /// read).
    pub fn filter_recorded<T: GpuScalar>(
        &self,
        input: &CudaBuffer,
        col: usize,
        value: T,
        op: CompareOp,
        launch_stream: StreamId,
    ) -> Result<CudaBuffer> {
        if input.is_empty() {
            return self.create_empty_buffer(input.schema.clone());
        }
        if T::filter_scan_phase1_kernel().is_some() {
            return self.filter_fused_scan_recorded::<T>(input, col, value, op, launch_stream);
        }
        let d_mask = self.compare_const_mask_recorded::<T>(input, col, value, op, launch_stream)?;
        self.compact_buffer_by_device_mask_counted_recorded(input, &d_mask, launch_stream)
    }

    /// Strict-recorder variant of [`Self::filter_fused_scan`] —
    /// the migrated fused compare+scan+compact fast path for
    /// `u32` and `f64`.
    ///
    /// Mirrors the legacy chain on a single explicit
    /// `launch_stream`:
    ///   1. `filter_compare_T_scan_phase1` — fused compare +
    ///      block-local scan that produces `d_mask`,
    ///      `d_prefix_sum`, `d_block_sums` in one launch.
    ///   2. When `num_blocks > 1`,
    ///      `multiblock_scan_u32_inplace_on_stream` on
    ///      `d_block_sums` followed by
    ///      `multiblock_scan_phase3` to propagate block offsets
    ///      into `d_prefix_sum`.
    ///   3. `capture_compact_count` — writes `d_out_count` for
    ///      the masked total.
    ///   4. Per-input-column `compact_bytes_by_mask` on the
    ///      same `launch_stream`, including an all-zero mask.
    ///   5. Commit the complete chain, then read `d_out_count`
    ///      through its published dependency to obtain `output_rows`.
    ///
    /// This method returns a host row count and excludes stream capture before
    /// allocating or enqueueing work. The exclusion lasts through readback.
    ///
    /// # Strict-mode contract
    /// Identical to
    /// [`Self::compact_buffer_by_device_mask_counted_recorded`]:
    /// `input.num_rows_device()` and every `input.column(i)`
    /// recorded as reads BEFORE preflight; every fresh
    /// runtime-backed allocation (`d_mask`, `d_prefix_sum`,
    /// `d_block_sums`, `d_out_count`, each `dst_col`) recorded
    /// via `write` BEFORE preflight; the recorder snapshots
    /// block identity at record time and drops the source
    /// borrow, so kernel `&mut` borrows after preflight remain
    /// valid before the kernels enqueue.
    ///
    /// # Panics
    /// `T::filter_scan_phase1_kernel()` must be `Some` —
    /// callers should only reach this method for `u32` / `f64`.
    pub fn filter_fused_scan_recorded<T: GpuScalar>(
        &self,
        input: &CudaBuffer,
        col: usize,
        value: T,
        op: CompareOp,
        launch_stream: StreamId,
    ) -> Result<CudaBuffer> {
        let runtime = self.memory.runtime().ok_or_else(|| {
            XlogError::Kernel(
                "filter_fused_scan_recorded requires a runtime-backed GpuMemoryManager \
                 (constructed via with_runtime)"
                    .to_string(),
            )
        })?;
        let pool = runtime.stream_pool();
        let cu_stream = pool.resolve(launch_stream).ok_or_else(|| {
            XlogError::Kernel(format!(
                "filter_fused_scan_recorded: launch_stream StreamId({}) does not resolve",
                launch_stream.0
            ))
        })?;
        let _capture_exclusion =
            crate::cuda_graph::reserve_uncaptured_stream(&cu_stream).map_err(|error| {
                XlogError::Kernel(format!(
                    "filter_fused_scan_recorded requires an uncaptured stream: {error}"
                ))
            })?;

        if input.num_rows() > u32::MAX as u64 {
            return Err(XlogError::Kernel(format!(
                "filter supports at most {} rows, got {}",
                u32::MAX,
                input.num_rows()
            )));
        }
        if col >= input.arity() {
            return Err(XlogError::Kernel(format!(
                "Column index {} out of bounds (arity {})",
                col,
                input.arity()
            )));
        }
        let col_type = input
            .schema()
            .column_type(col)
            .ok_or_else(|| XlogError::Kernel("Missing column type".into()))?;
        if !T::allowed_scalar_types().contains(&col_type) {
            return Err(XlogError::Kernel(format!(
                "Column {} is {:?} (expected one of {:?})",
                col,
                col_type,
                T::allowed_scalar_types()
            )));
        }
        if input.is_empty() {
            return self.create_empty_buffer(input.schema.clone());
        }

        let n = input.num_rows() as usize;
        let num_rows = input.num_rows() as u32;
        let block_size = 256u32;
        let num_blocks = num_rows.div_ceil(block_size);
        let row_cap = u64::from(num_rows);
        let device = self.device.inner();

        let col_data = input
            .column(col)
            .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", col)))?;
        let col_view = Self::column_as_typed_view::<T>(col_data, n)?;

        // Allocate ALL fresh runtime-backed buffers BEFORE the
        // recorder (Rust drop order — these are recorded as
        // pre-launch writes via the standard `write` API; the
        // recorder snapshots block identity at record time so
        // the kernel `&mut` borrow after preflight is unaffected).
        let d_mask = self.memory.alloc::<u8>(n)?;
        let d_prefix_sum = self.memory.alloc::<u32>(n)?;
        let mut d_block_sums = self.memory.alloc::<u32>(num_blocks as usize)?;
        let mut d_out_count = self.memory.alloc::<u32>(1)?;

        let mut dst_cols: Vec<TrackedCudaSlice<u8>> = Vec::with_capacity(input.columns.len());
        for col_idx in 0..input.columns.len() {
            let elem_size = input
                .schema
                .column_type(col_idx)
                .map(|t| t.size_bytes())
                .unwrap_or(4);
            let output_bytes = (row_cap as usize) * elem_size;
            dst_cols.push(self.memory.alloc::<u8>(output_bytes)?);
        }

        let mut scan_scratch = self.multiblock_scan_u32_scratch_for_len(num_blocks)?;
        let mut rec = LaunchRecorder::new_strict(launch_stream);
        rec.read(input.num_rows_device());
        for col_idx in 0..input.columns.len() {
            let src_col = input
                .column(col_idx)
                .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", col_idx)))?;
            rec.read_column(src_col);
        }
        rec.write(&d_mask);
        rec.write(&d_prefix_sum);
        rec.write(&d_block_sums);
        rec.write(&d_out_count);
        for dst_col in &dst_cols {
            rec.write(dst_col);
        }
        for level in scan_scratch.levels() {
            rec.read_write(level);
        }
        rec.preflight(runtime).map_err(|e| {
            XlogError::Kernel(format!(
                "filter_fused_scan_recorded: launch recorder preflight failed: {}",
                e
            ))
        })?;

        // Step 1: fused compare + block-local scan.
        let scan_kernel_name = T::filter_scan_phase1_kernel()
            .expect("filter_fused_scan_recorded called without scan phase1 kernel");
        let filter_scan_fn = device
            .get_func(FILTER_MODULE, scan_kernel_name)
            .ok_or_else(|| XlogError::Kernel(format!("{} kernel not found", scan_kernel_name)))?;
        let enqueue = |stream: &crate::launch::CudaEnqueue<'_>| -> Result<()> {
            // SAFETY: filter_compare_*_scan_phase1(column, constant, num_rows,
            // num_rows_device, op, mask, prefix_sum, block_sums)
            unsafe {
                filter_scan_fn.clone().launch_in(
                    stream,
                    LaunchConfig {
                        grid_dim: (num_blocks, 1, 1),
                        block_dim: (block_size, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (
                        &col_view,
                        value,
                        num_rows,
                        input.num_rows_device(),
                        op as u8,
                        &d_mask,
                        &d_prefix_sum,
                        &d_block_sums,
                    ),
                )
            }
            .map_err(|e| {
                XlogError::Kernel(format!("{} (on_stream) failed: {}", scan_kernel_name, e))
            })?;

            // Step 2: multi-block scan propagation (only when there
            // is more than one block).
            if num_blocks > 1 {
                self.multiblock_scan_u32_inplace_on_stream(
                    &mut d_block_sums,
                    num_blocks,
                    stream,
                    &mut scan_scratch,
                )?;

                let phase3_fn = device
                    .get_func(SCAN_MODULE, scan_kernels::MULTIBLOCK_SCAN_PHASE3)
                    .ok_or_else(|| {
                        XlogError::Kernel("Failed to get multiblock_scan_phase3 kernel".to_string())
                    })?;
                // SAFETY: multiblock_scan_phase3(prefix_sum, block_offsets, n)
                unsafe {
                    phase3_fn.clone().launch_in(
                        stream,
                        LaunchConfig {
                            grid_dim: (num_blocks, 1, 1),
                            block_dim: (block_size, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (&d_prefix_sum, &d_block_sums, num_rows),
                    )
                }
                .map_err(|e| {
                    XlogError::Kernel(format!("multiblock_scan_phase3 (on_stream) failed: {}", e))
                })?;
            }

            // Step 3: capture compact count on launch_stream.
            let capture_fn = device
                .get_func(FILTER_MODULE, filter_kernels::CAPTURE_COMPACT_COUNT)
                .ok_or_else(|| {
                    XlogError::Kernel("capture_compact_count kernel not found".to_string())
                })?;
            // SAFETY: capture_compact_count(prefix_sum, mask, n, out_count)
            unsafe {
                capture_fn.clone().launch_in(
                    stream,
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (&d_prefix_sum, &d_mask, num_rows, &mut d_out_count),
                )
            }
            .map_err(|e| {
                XlogError::Kernel(format!("capture_compact_count (on_stream) failed: {}", e))
            })?;

            // Step 4: compact every column on this stream. The kernel writes
            // only rows whose mask is nonzero, including an all-zero result.
            let compact_fn = device
                .get_func(FILTER_MODULE, filter_kernels::COMPACT_BYTES_BY_MASK)
                .ok_or_else(|| {
                    XlogError::Kernel("compact_bytes_by_mask kernel not found".to_string())
                })?;
            let cfg = LaunchConfig {
                grid_dim: (num_blocks, 1, 1),
                block_dim: (block_size, 1, 1),
                shared_mem_bytes: 0,
            };
            for (col_idx, dst_col) in dst_cols.iter().enumerate() {
                let src_col = input
                    .column(col_idx)
                    .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", col_idx)))?;
                let elem_size = input
                    .schema
                    .column_type(col_idx)
                    .map(|t| t.size_bytes())
                    .unwrap_or(4) as u32;
                // SAFETY: compact_bytes_by_mask(input, mask, prefix_sum, n, elem_size, output)
                unsafe {
                    compact_fn.clone().launch_in(
                        stream,
                        cfg,
                        (
                            src_col,
                            &d_mask,
                            &d_prefix_sum,
                            num_rows,
                            elem_size,
                            dst_col,
                        ),
                    )
                }
                .map_err(|e| {
                    XlogError::Kernel(format!("compact_bytes_by_mask (on_stream) failed: {}", e))
                })?;
            }

            Ok(())
        };
        // SAFETY: the callback uses the preflighted stream and only buffers
        // owned by this recorder; it completes before their borrows end.
        let rec = unsafe { rec.enqueue_prepared_with(&cu_stream, enqueue) }
            .map_err(|error| error.into_xlog_error())?;

        rec.commit().map_err(|e| {
            XlogError::Kernel(format!(
                "filter_fused_scan_recorded: launch recorder commit failed: {}",
                e
            ))
        })?;

        // Commit publishes the complete producer chain before the separate
        // metadata read admits its default-stream read dependency.
        let output_rows = self.dtoh_scalar_untracked(&d_out_count, 0)?;

        let new_columns: Vec<CudaColumn> = dst_cols.into_iter().map(|s| s.into()).collect();
        Ok(CudaBuffer::from_columns_with_host_count(
            new_columns,
            row_cap,
            d_out_count,
            input.schema.clone(),
            output_rows,
        ))
    }

    /// Strict-recorder, end-to-end variant of column-column
    /// filter: keep rows where `column[left] <op> column[right]`.
    ///
    /// Composes [`Self::compare_columns_mask_recorded`] and
    /// [`Self::compact_buffer_by_device_mask_counted_recorded`]
    /// on a single `launch_stream`. Same composition contract
    /// as [`Self::filter_recorded`]: each primitive builds its
    /// own recorder and commits independently; the runtime
    /// appends every recorded event to `last_use_events`, and
    /// `deallocate` waits on every event, so input columns
    /// referenced by BOTH the compare AND the per-column
    /// compacts are correctly gated end-to-end.
    ///
    /// # Errors
    /// Propagates the structured `XlogError::Kernel` errors
    /// produced by either underlying recorded primitive
    /// (legacy manager, unresolved launch_stream, external
    /// column on either input side, preflight / commit
    /// failures, kernel launch failures,
    /// `cu_stream.synchronize()` before host scalar read).
    pub fn filter_columns_recorded<T: GpuScalar>(
        &self,
        input: &CudaBuffer,
        left: usize,
        right: usize,
        op: CompareOp,
        launch_stream: StreamId,
    ) -> Result<CudaBuffer> {
        if input.is_empty() {
            return self.create_empty_buffer(input.schema.clone());
        }
        let d_mask =
            self.compare_columns_mask_recorded::<T>(input, left, right, op, launch_stream)?;
        self.compact_buffer_by_device_mask_counted_recorded(input, &d_mask, launch_stream)
    }

    // ------------------------------------------------------------------
    // Private helpers (moved from mod.rs)
    // ------------------------------------------------------------------

    /// Generate a device mask by comparing a column against a constant value.
    ///
    /// Each output byte is 1 if the comparison holds, 0 otherwise.
    pub(crate) fn compare_const_mask<T: KernelScalar>(
        &self,
        input: &CudaBuffer,
        col: usize,
        value: T,
        op: CompareOp,
        allowed_types: &[ScalarType],
        kernel: &str,
    ) -> Result<TrackedCudaSlice<u8>> {
        if input.num_rows() > u32::MAX as u64 {
            return Err(XlogError::Kernel(format!(
                "Filter supports at most {} rows, got {}",
                u32::MAX,
                input.num_rows()
            )));
        }
        if col >= input.arity() {
            return Err(XlogError::Kernel(format!(
                "Column index {} out of bounds (arity {})",
                col,
                input.arity()
            )));
        }

        if input.is_empty() {
            return self.memory.alloc::<u8>(0);
        }

        let col_type = input
            .schema()
            .column_type(col)
            .ok_or_else(|| XlogError::Kernel("Missing column type".into()))?;
        if !allowed_types.contains(&col_type) {
            return Err(XlogError::Kernel(format!(
                "Column {} is {:?} (expected {:?})",
                col, col_type, allowed_types
            )));
        }

        let num_rows = input.num_rows() as u32;
        let expected_bytes = (num_rows as usize)
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| XlogError::Kernel("filter compare size overflow".into()))?;
        let col_data = input
            .column(col)
            .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", col)))?;
        if col_data.num_bytes() != expected_bytes {
            return Err(XlogError::Kernel(format!(
                "Column {} has {} bytes but expected {} for {} rows",
                col,
                col_data.num_bytes(),
                expected_bytes,
                input.num_rows()
            )));
        }

        let block_size = 256u32;
        let num_blocks = num_rows.div_ceil(block_size);
        let config = LaunchConfig {
            grid_dim: (num_blocks, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };

        let mut d_mask = self.memory.alloc::<u8>(num_rows as usize)?;
        let func = self
            .device
            .inner()
            .get_func(FILTER_MODULE, kernel)
            .ok_or_else(|| XlogError::Kernel("filter compare kernel not found".into()))?;

        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            func.clone()
                .launch(config, (col_data, value, num_rows, op as u8, &mut d_mask))
        }
        .map_err(|e| XlogError::Kernel(format!("filter compare failed: {}", e)))?;

        Ok(d_mask)
    }

    /// Strict-recorder variant of [`Self::compare_const_mask`].
    ///
    /// Runs the filter compare kernel on the caller-supplied
    /// `launch_stream` and threads the column read through the
    /// runtime via [`LaunchRecorder`]. This is the second
    /// migrated launch path (after `memset_recorded`) and the
    /// first kernel-driven one — it is intentionally a sibling
    /// of the legacy [`Self::compare_const_mask`] rather than a
    /// replacement. Existing callers stay on the legacy path
    /// until the broader filter migration lands.
    ///
    /// # Strict-mode contract
    /// * Requires the provider's manager to be built via
    ///   [`crate::GpuMemoryManager::with_runtime`]; otherwise
    ///   returns `XlogError::Kernel` before any allocation.
    /// * `input.column(col)` is recorded as a read; external
    ///   (`CudaColumn::Dlpack` / `CudaColumn::ArrowDevice`)
    ///   columns are rejected at preflight, before the kernel
    ///   is enqueued.
    /// * `d_mask` is freshly allocated through the same
    ///   runtime-backed manager. By construction its
    ///   `runtime_block()` is `Some`. Its owning slice is
    ///   registered as a write before preflight, which snapshots
    ///   the allocation identity without retaining the borrow.
    ///   Preflight queues its dependency waits, the kernel is
    ///   then enqueued with `&mut d_mask`, and commit afterward
    ///   finalizes the use by publishing the write event. Future
    ///   recorded launchers must likewise register each owning
    ///   slice or column before preflight.
    ///
    /// # Errors
    ///   * `XlogError::Kernel` if the manager has no runtime,
    ///     or if `launch_stream` does not resolve.
    ///   * `XlogError::Kernel` from preflight (external column,
    ///     unsupported active resource).
    ///   * `XlogError::Kernel` from the underlying CUDA launch.
    ///   * `XlogError::Kernel` from commit on transient
    ///     `record_block_use` failure.
    pub fn compare_const_mask_recorded<T: GpuScalar>(
        &self,
        input: &CudaBuffer,
        col: usize,
        value: T,
        op: CompareOp,
        launch_stream: StreamId,
    ) -> Result<TrackedCudaSlice<u8>> {
        let allowed_types = T::allowed_scalar_types();
        let kernel = T::filter_compare_kernel();
        let runtime = self.memory.runtime().ok_or_else(|| {
            XlogError::Kernel(
                "compare_const_mask_recorded requires a runtime-backed GpuMemoryManager \
                 (constructed via with_runtime)"
                    .to_string(),
            )
        })?;
        let pool = runtime.stream_pool();
        let cu_stream = pool.resolve(launch_stream).ok_or_else(|| {
            XlogError::Kernel(format!(
                "compare_const_mask_recorded: launch_stream StreamId({}) does not resolve",
                launch_stream.0
            ))
        })?;

        if input.num_rows() > u32::MAX as u64 {
            return Err(XlogError::Kernel(format!(
                "Filter supports at most {} rows, got {}",
                u32::MAX,
                input.num_rows()
            )));
        }
        if col >= input.arity() {
            return Err(XlogError::Kernel(format!(
                "Column index {} out of bounds (arity {})",
                col,
                input.arity()
            )));
        }

        if input.is_empty() {
            return self.memory.alloc::<u8>(0);
        }

        let col_type = input
            .schema()
            .column_type(col)
            .ok_or_else(|| XlogError::Kernel("Missing column type".into()))?;
        if !allowed_types.contains(&col_type) {
            return Err(XlogError::Kernel(format!(
                "Column {} is {:?} (expected {:?})",
                col, col_type, allowed_types
            )));
        }

        let num_rows = input.num_rows() as u32;
        let expected_bytes = (num_rows as usize)
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| XlogError::Kernel("filter compare size overflow".into()))?;
        let col_data = input
            .column(col)
            .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", col)))?;
        if col_data.num_bytes() != expected_bytes {
            return Err(XlogError::Kernel(format!(
                "Column {} has {} bytes but expected {} for {} rows",
                col,
                col_data.num_bytes(),
                expected_bytes,
                input.num_rows()
            )));
        }

        let block_size = 256u32;
        let num_blocks = num_rows.div_ceil(block_size);
        let config = LaunchConfig {
            grid_dim: (num_blocks, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };

        let mut d_mask = self.memory.alloc::<u8>(num_rows as usize)?;
        let func = self
            .device
            .inner()
            .get_func(FILTER_MODULE, kernel)
            .ok_or_else(|| XlogError::Kernel("filter compare kernel not found".into()))?;

        // Strict recorder + PREFLIGHT before the kernel queues.
        // External columns (DLPack / Arrow) and unsupported
        // active resources are caught here without any CUDA
        // work in flight.
        let mut rec = LaunchRecorder::new_strict(launch_stream);
        rec.read_column(col_data);
        rec.write(&d_mask);
        rec.preflight(runtime).map_err(|e| {
            XlogError::Kernel(format!(
                "compare_const_mask_recorded: launch recorder preflight failed: {}",
                e
            ))
        })?;

        // SAFETY: PTX kernel signature matches the params tuple;
        // col_data is validated above and lives through the
        // launch (held by `input`); d_mask was allocated by the
        // same runtime-backed manager and matches `num_rows`.
        // launch_on_stream queues on `cu_stream` and returns
        // immediately.
        let rec = unsafe {
            rec.enqueue_prepared_with(&cu_stream, |stream| {
                func.clone()
                    .launch_in(
                        stream,
                        config,
                        (col_data, value, num_rows, op as u8, &mut d_mask),
                    )
                    .map_err(|e| {
                        XlogError::Kernel(format!(
                            "compare_const_mask_recorded launch failed: {}",
                            e
                        ))
                    })
            })
        }
        .map_err(|error| error.into_xlog_error())?;

        // Finalize the preflighted write registration AFTER the
        // launch enqueues: commit publishes the write event for
        // future dependent uses. See the "Strict-mode contract"
        // on this method.
        rec.commit().map_err(|e| {
            XlogError::Kernel(format!(
                "compare_const_mask_recorded: launch recorder commit failed: {}",
                e
            ))
        })?;

        Ok(d_mask)
    }

    /// Generate a device mask by comparing two columns element-wise.
    pub(crate) fn compare_columns_mask<T: DeviceRepr>(
        &self,
        input: &CudaBuffer,
        left: usize,
        right: usize,
        op: CompareOp,
        allowed_types: &[ScalarType],
        kernel: &str,
    ) -> Result<TrackedCudaSlice<u8>> {
        if input.num_rows() > u32::MAX as u64 {
            return Err(XlogError::Kernel(format!(
                "Filter supports at most {} rows, got {}",
                u32::MAX,
                input.num_rows()
            )));
        }
        if left >= input.arity() || right >= input.arity() {
            return Err(XlogError::Kernel(format!(
                "Column indices {} or {} out of bounds (arity {})",
                left,
                right,
                input.arity()
            )));
        }

        if input.is_empty() {
            return self.memory.alloc::<u8>(0);
        }

        let left_type = input
            .schema()
            .column_type(left)
            .ok_or_else(|| XlogError::Kernel("Missing left column type".into()))?;
        let right_type = input
            .schema()
            .column_type(right)
            .ok_or_else(|| XlogError::Kernel("Missing right column type".into()))?;

        if left_type != right_type {
            return Err(XlogError::Kernel(
                "Column-column compare requires matching types".into(),
            ));
        }
        if !allowed_types.contains(&left_type) {
            return Err(XlogError::Kernel(format!(
                "Column type {:?} not supported for compare",
                left_type
            )));
        }

        let num_rows = input.num_rows() as u32;
        let expected_bytes = (num_rows as usize)
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| XlogError::Kernel("compare columns size overflow".into()))?;

        let left_col = input
            .column(left)
            .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", left)))?;
        let right_col = input
            .column(right)
            .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", right)))?;

        if left_col.num_bytes() != expected_bytes || right_col.num_bytes() != expected_bytes {
            return Err(XlogError::Kernel(format!(
                "Compare columns expect {} bytes per column for {} rows",
                expected_bytes,
                input.num_rows()
            )));
        }

        let block_size = 256u32;
        let num_blocks = num_rows.div_ceil(block_size);
        let config = LaunchConfig {
            grid_dim: (num_blocks, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };

        let mut d_mask = self.memory.alloc::<u8>(num_rows as usize)?;
        let func = self
            .device
            .inner()
            .get_func(FILTER_MODULE, kernel)
            .ok_or_else(|| XlogError::Kernel("filter compare kernel not found".into()))?;

        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            func.clone().launch(
                config,
                (left_col, right_col, num_rows, op as u8, &mut d_mask),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("filter compare failed: {}", e)))?;

        Ok(d_mask)
    }

    /// Strict-recorder variant of [`Self::compare_columns_mask`].
    ///
    /// Runs the column-column compare kernel on the
    /// caller-supplied `launch_stream` and threads BOTH column
    /// reads through the runtime via [`LaunchRecorder`]. Sibling
    /// of the legacy [`Self::compare_columns_mask`]; existing
    /// callers stay on the legacy path.
    ///
    /// # Strict-mode contract
    /// * Requires the provider's manager to be built via
    ///   [`crate::GpuMemoryManager::with_runtime`]; otherwise
    ///   returns `XlogError::Kernel` before any allocation.
    /// * `input.column(left)` and `input.column(right)` are both
    ///   recorded as reads BEFORE preflight. External (DLPack /
    ///   Arrow) columns on either side are rejected at preflight,
    ///   before the kernel is enqueued.
    /// * `d_mask` is freshly allocated by the same runtime-backed
    ///   manager; its write is recorded via the standard `write`
    ///   API BEFORE preflight (the recorder snapshots block
    ///   identity, so the kernel `&mut d_mask` borrow after
    ///   preflight is unaffected).
    ///
    /// # Errors
    ///   * `XlogError::Kernel` if the manager has no runtime,
    ///     or if `launch_stream` does not resolve.
    ///   * `XlogError::Kernel` from preflight (external column
    ///     on either side, unsupported active resource).
    ///   * `XlogError::Kernel` from the underlying CUDA launch.
    ///   * `XlogError::Kernel` from commit on transient
    ///     `record_block_use` failure.
    pub fn compare_columns_mask_recorded<T: GpuScalar>(
        &self,
        input: &CudaBuffer,
        left: usize,
        right: usize,
        op: CompareOp,
        launch_stream: StreamId,
    ) -> Result<TrackedCudaSlice<u8>> {
        let allowed_types = T::allowed_scalar_types();
        let kernel = T::compare_col_kernel();

        let runtime = self.memory.runtime().ok_or_else(|| {
            XlogError::Kernel(
                "compare_columns_mask_recorded requires a runtime-backed GpuMemoryManager \
                 (constructed via with_runtime)"
                    .to_string(),
            )
        })?;
        let pool = runtime.stream_pool();
        let cu_stream = pool.resolve(launch_stream).ok_or_else(|| {
            XlogError::Kernel(format!(
                "compare_columns_mask_recorded: launch_stream StreamId({}) does not resolve",
                launch_stream.0
            ))
        })?;

        if input.num_rows() > u32::MAX as u64 {
            return Err(XlogError::Kernel(format!(
                "Filter supports at most {} rows, got {}",
                u32::MAX,
                input.num_rows()
            )));
        }
        if left >= input.arity() || right >= input.arity() {
            return Err(XlogError::Kernel(format!(
                "Column indices {} or {} out of bounds (arity {})",
                left,
                right,
                input.arity()
            )));
        }

        if input.is_empty() {
            return self.memory.alloc::<u8>(0);
        }

        let left_type = input
            .schema()
            .column_type(left)
            .ok_or_else(|| XlogError::Kernel("Missing left column type".into()))?;
        let right_type = input
            .schema()
            .column_type(right)
            .ok_or_else(|| XlogError::Kernel("Missing right column type".into()))?;
        if left_type != right_type {
            return Err(XlogError::Kernel(
                "Column-column compare requires matching types".into(),
            ));
        }
        if !allowed_types.contains(&left_type) {
            return Err(XlogError::Kernel(format!(
                "Column type {:?} not supported for compare",
                left_type
            )));
        }

        let num_rows = input.num_rows() as u32;
        let expected_bytes = (num_rows as usize)
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| XlogError::Kernel("compare columns size overflow".into()))?;
        let left_col = input
            .column(left)
            .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", left)))?;
        let right_col = input
            .column(right)
            .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", right)))?;
        if left_col.num_bytes() != expected_bytes || right_col.num_bytes() != expected_bytes {
            return Err(XlogError::Kernel(format!(
                "Compare columns expect {} bytes per column for {} rows",
                expected_bytes,
                input.num_rows()
            )));
        }

        let block_size = 256u32;
        let num_blocks = num_rows.div_ceil(block_size);
        let config = LaunchConfig {
            grid_dim: (num_blocks, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };

        let mut d_mask = self.memory.alloc::<u8>(num_rows as usize)?;
        let func = self
            .device
            .inner()
            .get_func(FILTER_MODULE, kernel)
            .ok_or_else(|| XlogError::Kernel("filter compare kernel not found".into()))?;

        // Record BOTH column reads BEFORE preflight. Strict mode
        // catches external columns on either side here, before
        // any CUDA work is queued.
        let mut rec = LaunchRecorder::new_strict(launch_stream);
        rec.read_column(left_col);
        rec.read_column(right_col);
        rec.write(&d_mask);
        rec.preflight(runtime).map_err(|e| {
            XlogError::Kernel(format!(
                "compare_columns_mask_recorded: launch recorder preflight failed: {}",
                e
            ))
        })?;

        // SAFETY: PTX kernel signature matches the params tuple;
        // both columns are validated above and live through the
        // launch (held by `input`); d_mask was allocated by the
        // same runtime-backed manager and matches `num_rows`.
        // launch_on_stream queues on `cu_stream` and returns
        // immediately.
        let rec = unsafe {
            rec.enqueue_prepared_with(&cu_stream, |stream| {
                func.clone()
                    .launch_in(
                        stream,
                        config,
                        (left_col, right_col, num_rows, op as u8, &mut d_mask),
                    )
                    .map_err(|e| {
                        XlogError::Kernel(format!(
                            "compare_columns_mask_recorded launch failed: {}",
                            e
                        ))
                    })
            })
        }
        .map_err(|error| error.into_xlog_error())?;

        // d_mask was registered as a write before preflight;
        // preflight waited for dependencies, and the kernel is now
        // enqueued. Commit publishes the write event for future uses.
        rec.commit().map_err(|e| {
            XlogError::Kernel(format!(
                "compare_columns_mask_recorded: launch recorder commit failed: {}",
                e
            ))
        })?;

        Ok(d_mask)
    }

    // ------------------------------------------------------------------
    // Fused compare+scan+compact path (generic over T)
    // ------------------------------------------------------------------

    /// Fused compare+scan+compact filter. Used for types with a dedicated
    /// `filter_scan_phase1` kernel (u32 and f64).
    fn filter_fused_scan<T: GpuScalar>(
        &self,
        input: &CudaBuffer,
        col: usize,
        value: T,
        op: CompareOp,
    ) -> Result<CudaBuffer> {
        if input.num_rows() > u32::MAX as u64 {
            return Err(XlogError::Kernel(format!(
                "filter supports at most {} rows, got {}",
                u32::MAX,
                input.num_rows()
            )));
        }

        let n = input.num_rows() as usize;
        let num_rows = input.num_rows() as u32;
        let device = self.device.inner();

        // Validate column index
        if col >= input.arity() {
            return Err(XlogError::Kernel(format!(
                "Column index {} out of bounds (arity {})",
                col,
                input.arity()
            )));
        }

        // Validate column type
        let col_type = input
            .schema()
            .column_type(col)
            .ok_or_else(|| XlogError::Kernel("Missing column type".into()))?;
        if !T::allowed_scalar_types().contains(&col_type) {
            return Err(XlogError::Kernel(format!(
                "Column {} is {:?} (expected one of {:?})",
                col,
                col_type,
                T::allowed_scalar_types()
            )));
        }

        // Get the filter column as a typed view
        let col_data = input
            .column(col)
            .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", col)))?;
        let col_view = Self::column_as_typed_view::<T>(col_data, n)?;

        let block_size = 256u32;
        let num_blocks = num_rows.div_ceil(block_size);
        let config = LaunchConfig {
            grid_dim: (num_blocks, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };

        // Fused compare + scan phase1.
        let d_mask = self.memory.alloc::<u8>(n)?;
        let d_prefix_sum = self.memory.alloc::<u32>(n)?;
        let mut d_block_sums = self.memory.alloc::<u32>(num_blocks as usize)?;

        let scan_kernel_name = T::filter_scan_phase1_kernel()
            .expect("filter_fused_scan called without scan phase1 kernel");
        let filter_scan_fn = device
            .get_func(FILTER_MODULE, scan_kernel_name)
            .ok_or_else(|| XlogError::Kernel(format!("{} kernel not found", scan_kernel_name)))?;

        // SAFETY: filter_compare_*_scan_phase1(column, constant, num_rows, num_rows_device, op, mask, prefix_sum, block_sums)
        unsafe {
            filter_scan_fn.clone().launch(
                config,
                (
                    &col_view,
                    value,
                    num_rows,
                    input.num_rows_device(),
                    op as u8,
                    &d_mask,
                    &d_prefix_sum,
                    &d_block_sums,
                ),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("{} failed: {}", scan_kernel_name, e)))?;

        if num_blocks > 1 {
            self.multiblock_scan_u32_inplace(&mut d_block_sums, num_blocks)?;

            let phase3_fn = device
                .get_func(SCAN_MODULE, scan_kernels::MULTIBLOCK_SCAN_PHASE3)
                .ok_or_else(|| {
                    XlogError::Kernel("Failed to get multiblock_scan_phase3 kernel".to_string())
                })?;

            // SAFETY: multiblock_scan_phase3(uint32_t* prefix_sum, const uint32_t* block_offsets, uint32_t n)
            unsafe {
                phase3_fn.clone().launch(
                    LaunchConfig {
                        grid_dim: (num_blocks, 1, 1),
                        block_dim: (block_size, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (&d_prefix_sum, &d_block_sums, num_rows),
                )
            }
            .map_err(|e| XlogError::Kernel(format!("multiblock_scan_phase3 failed: {}", e)))?;
        }

        self.device.synchronize()?;

        let d_out_count = self.capture_compact_count(&d_prefix_sum, &d_mask, num_rows)?;
        self.compact_buffer_by_device_mask_device_count(input, &d_mask, &d_prefix_sum, d_out_count)
    }

    // ------------------------------------------------------------------
    // Generic column view helper
    // ------------------------------------------------------------------

    /// Reinterpret a `CudaColumn` as a typed owner-bearing view for kernel access.
    ///
    /// This is the generic equivalent of `column_as_u32_view`, `column_as_f64_view`, etc.
    fn column_as_typed_view<T: GpuScalar>(
        col: &CudaColumn,
        num_elements: usize,
    ) -> Result<DeviceMemoryView<T>> {
        let required_bytes = num_elements * T::BYTE_WIDTH;
        if col.num_bytes() < required_bytes {
            return Err(XlogError::Kernel(format!(
                "Column has {} bytes but {} required for {} elements of size {}",
                col.num_bytes(),
                required_bytes,
                num_elements,
                T::BYTE_WIDTH,
            )));
        }
        let ptr = *col.device_ptr();
        if T::BYTE_WIDTH > 1 && !(ptr as usize).is_multiple_of(T::BYTE_WIDTH) {
            return Err(XlogError::Kernel(format!(
                "Column device pointer is not {}-byte aligned",
                T::BYTE_WIDTH,
            )));
        }
        // SAFETY: GpuScalar defines the column representation; the cast
        // validates alignment and keeps the original storage owner.
        unsafe { col.device_view().slice(..required_bytes).cast() }
            .ok_or_else(|| XlogError::Kernel("device column cast is invalid".into()))
    }

    // ------------------------------------------------------------------
    // Host-mask prefix sum + filter/compact infrastructure
    // (moved from mod.rs)
    // ------------------------------------------------------------------

    pub fn prefix_sum_mask(&self, mask: &[u8]) -> Result<(Vec<u32>, u32)> {
        if mask.is_empty() {
            return Ok((vec![], 0));
        }

        let n = mask.len();
        if n > u32::MAX as usize {
            return Err(XlogError::Kernel(format!(
                "Mask length {} exceeds u32::MAX",
                n
            )));
        }

        // For small inputs, use CPU scan (faster than kernel launch overhead)
        if n <= 256 {
            return self.prefix_sum_mask_cpu(mask);
        }

        // For larger inputs, use multi-block GPU scan
        self.prefix_sum_mask_gpu_multiblock(mask)
    }

    /// CPU implementation for small prefix sums (avoids kernel launch overhead)
    fn prefix_sum_mask_cpu(&self, mask: &[u8]) -> Result<(Vec<u32>, u32)> {
        let mut prefix_sum = Vec::with_capacity(mask.len());
        let mut sum = 0u32;
        for &m in mask {
            prefix_sum.push(sum);
            sum += m as u32;
        }
        Ok((prefix_sum, sum))
    }

    /// Multi-block GPU implementation for large prefix sums
    /// Uses three-phase algorithm:
    /// 1. Each block computes local exclusive scan and outputs block total
    /// 2. Scan the block totals to get block offsets
    /// 3. Add block offsets to each element
    fn prefix_sum_mask_gpu_multiblock(&self, mask: &[u8]) -> Result<(Vec<u32>, u32)> {
        let n = mask.len();
        let device = self.device.inner();
        let block_size = 256u32;
        let num_blocks = (n as u32).div_ceil(block_size);

        // Upload mask to GPU
        let d_mask = self
            .htod_sync_copy_tracked(mask)
            .map_err(|e| XlogError::Kernel(format!("Failed to upload mask: {}", e)))?;

        // Allocate output for prefix sum (using memory manager for budget enforcement)
        let d_prefix_sum = self.memory.alloc::<u32>(n)?;

        // Allocate block sums array (using memory manager for budget enforcement)
        let mut d_block_sums = self.memory.alloc::<u32>(num_blocks as usize)?;

        // Phase 1: Block-level exclusive scans + collect block totals
        let phase1_fn = device
            .get_func(SCAN_MODULE, scan_kernels::MULTIBLOCK_SCAN_PHASE1)
            .ok_or_else(|| {
                XlogError::Kernel("Failed to get multiblock_scan_phase1 kernel".to_string())
            })?;

        // SAFETY: Kernel parameters match expected signature:
        // multiblock_scan_phase1(const uint8_t* mask, uint32_t* prefix_sum, uint32_t* block_sums, uint32_t n)
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            phase1_fn.clone().launch(
                LaunchConfig {
                    grid_dim: (num_blocks, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                },
                (&d_mask, &d_prefix_sum, &d_block_sums, n as u32),
            )
        }
        .map_err(|e| {
            XlogError::Kernel(format!("Failed to launch multiblock_scan_phase1: {}", e))
        })?;

        // Phase 2: Scan block sums (only if we have more than 1 block)
        if num_blocks > 1 {
            self.multiblock_scan_u32_inplace(&mut d_block_sums, num_blocks)?;

            // Phase 3: Add block offsets
            let phase3_fn = device
                .get_func(SCAN_MODULE, scan_kernels::MULTIBLOCK_SCAN_PHASE3)
                .ok_or_else(|| {
                    XlogError::Kernel("Failed to get multiblock_scan_phase3 kernel".to_string())
                })?;

            // SAFETY: Kernel parameters match expected signature:
            // multiblock_scan_phase3(uint32_t* prefix_sum, const uint32_t* block_offsets, uint32_t n)
            // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
            unsafe {
                phase3_fn.clone().launch(
                    LaunchConfig {
                        grid_dim: (num_blocks, 1, 1),
                        block_dim: (block_size, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (&d_prefix_sum, &d_block_sums, n as u32),
                )
            }
            .map_err(|e| {
                XlogError::Kernel(format!("Failed to launch multiblock_scan_phase3: {}", e))
            })?;
        }

        // Synchronize and download results
        self.device.synchronize()?;

        let prefix_sum = device
            .dtoh_sync_copy(&d_prefix_sum)
            .map_err(|e| XlogError::Kernel(format!("Failed to download prefix_sum: {}", e)))?;

        // Compute count from the last prefix sum value + last mask value
        let count = prefix_sum[n - 1] + mask[n - 1] as u32;

        Ok((prefix_sum, count))
    }

    /// Filter buffer by pre-computed mask.
    ///
    /// # Arguments
    /// * `input` - The input buffer to filter
    /// * `mask` - Mask slice where non-zero means keep the row
    ///
    /// # Errors
    /// Returns error if mask length doesn't match buffer rows.
    pub fn filter_by_mask(&self, input: &CudaBuffer, mask: &[u8]) -> Result<CudaBuffer> {
        if input.num_rows() == 0 {
            return self.create_empty_buffer(input.schema.clone());
        }

        let n = input.num_rows() as usize;
        if mask.len() != n {
            return Err(XlogError::Kernel(format!(
                "Mask length {} doesn't match buffer rows {}",
                mask.len(),
                n
            )));
        }

        // Compute prefix sum and count
        let (prefix_sum, count) = self.prefix_sum_mask(mask)?;

        if count == 0 {
            return self.create_empty_buffer(input.schema.clone());
        }

        // Compact all columns using mask
        self.compact_buffer_by_mask(input, mask, &prefix_sum, count as u64)
    }

    /// Compact buffer columns using mask and prefix sum indices
    fn compact_buffer_by_mask(
        &self,
        input: &CudaBuffer,
        mask: &[u8],
        prefix_sum: &[u32],
        output_count: u64,
    ) -> Result<CudaBuffer> {
        // Upload mask and prefix sum to GPU
        let d_mask = self
            .htod_sync_copy_tracked(mask)
            .map_err(|e| XlogError::Kernel(format!("Failed to upload mask: {}", e)))?;
        let d_prefix_sum = self
            .htod_sync_copy_tracked(prefix_sum)
            .map_err(|e| XlogError::Kernel(format!("Failed to upload prefix_sum: {}", e)))?;

        self.compact_buffer_by_device_mask(input, &d_mask, &d_prefix_sum, output_count)
    }

    /// Compact a buffer using a device-resident mask.
    ///
    /// Computes prefix sum and output count fully on-device.
    /// Strict-recorder variant of
    /// [`Self::compact_buffer_by_device_mask_counted`] — the
    /// first migrated COMPACT path.
    ///
    /// The compact pipeline is a multi-kernel chain:
    /// `mask_clamp_rows` → `multiblock_scan_phase1` →
    /// `multiblock_scan_u32_inplace_on_stream` (recursive,
    /// only when `num_blocks > 1`) → `multiblock_scan_phase3` →
    /// `capture_compact_count` → per-column `compact_bytes_by_mask`.
    /// **Every kernel runs on the same explicit `launch_stream`
    /// via `launch_on_stream`**. After commit publishes the complete chain,
    /// the separate host scalar read of `d_out_count` waits on that dependency.
    /// This host-count-returning method excludes stream capture before
    /// allocating or enqueueing work, and holds the exclusion through readback.
    ///
    /// # Strict-mode contract
    /// * Requires the provider's manager to be built via
    ///   [`crate::GpuMemoryManager::with_runtime`]; otherwise
    ///   returns `XlogError::Kernel` before any allocation.
    /// * `d_mask` is recorded as a read.
    /// * `input.num_rows_device()` is recorded as a read.
    /// * Each `input.column(i)` is recorded as a read; external
    ///   columns on any side are rejected at preflight, before
    ///   any CUDA work is enqueued.
    /// * Every fresh runtime-backed allocation that this
    ///   function makes (`d_mask_clamped`, `d_prefix_sum`,
    ///   `d_block_sums`, `d_out_count`, each `dst_col`) is
    ///   recorded via `write` BEFORE the
    ///   kernel chain enqueues. Locals that drop at end-of-scope
    ///   (`d_mask_clamped`, `d_prefix_sum`, `d_block_sums`)
    ///   stay safe because the runtime's deallocate queues
    ///   `cuStreamWaitEvent(alloc_stream, recorded_event)`
    ///   BEFORE `cuMemFreeAsync`, gating the free on the
    ///   launch_stream chain.
    /// * Intermediate `block_sums` allocations created by the
    ///   recursive scan helper are recorded directly inside the
    ///   helper (they don't outlive the helper call).
    ///
    /// # Errors
    ///   * `XlogError::Kernel` if the manager has no runtime,
    ///     or if `launch_stream` does not resolve.
    ///   * `XlogError::Kernel` from preflight (external column
    ///     on any side, unsupported active resource).
    ///   * `XlogError::Kernel` if capture admission is unavailable, or from any
    ///     underlying CUDA launch or the post-commit host scalar read.
    ///   * `XlogError::Kernel` from commit on transient
    ///     `record_block_use` failure.
    pub fn compact_buffer_by_device_mask_counted_recorded(
        &self,
        input: &CudaBuffer,
        d_mask: &TrackedCudaSlice<u8>,
        launch_stream: StreamId,
    ) -> Result<CudaBuffer> {
        let runtime = self.memory.runtime().ok_or_else(|| {
            XlogError::Kernel(
                "compact_buffer_by_device_mask_counted_recorded requires a \
                 runtime-backed GpuMemoryManager (constructed via with_runtime)"
                    .to_string(),
            )
        })?;
        let pool = runtime.stream_pool();
        let cu_stream = pool.resolve(launch_stream).ok_or_else(|| {
            XlogError::Kernel(format!(
                "compact_buffer_by_device_mask_counted_recorded: launch_stream \
                 StreamId({}) does not resolve",
                launch_stream.0
            ))
        })?;
        let _capture_exclusion = crate::cuda_graph::reserve_uncaptured_stream(&cu_stream)
            .map_err(|error| {
                XlogError::Kernel(format!(
                    "compact_buffer_by_device_mask_counted_recorded requires an uncaptured stream: {error}"
                ))
            })?;

        let n = input.num_rows() as u32;
        if n == 0 {
            return self.create_empty_buffer(input.schema.clone());
        }
        // The bound `d_mask.len() >= n (row_cap)` is too
        // strict — `mask_clamp_rows` only reads `d_mask[i]`
        // for `i < num_rows_device` (logical count). Real
        // callers (hash_join_semi/anti recorded) pass masks
        // sized to logical count which can be < row_cap. We
        // require only that the mask is non-empty; OOB reads
        // are bounded by the kernel's own check against the
        // device-resident logical row count.
        if d_mask.is_empty() {
            return Err(XlogError::Kernel(
                "compact_buffer_by_device_mask_counted_recorded: empty d_mask".to_string(),
            ));
        }

        let device = self.device.inner();
        let block_size = 256u32;
        let num_blocks = n.div_ceil(block_size);
        let row_cap = u64::from(n);

        // Allocate ALL fresh runtime-backed buffers up front,
        // BEFORE the recorder is constructed. The recorder
        // snapshots each block's identity at record time and
        // drops the slice borrow, so the buffers can be
        // mutably borrowed by kernel launches after preflight.
        // Output column sizes are known up front from
        // `row_cap = n`, so this
        // is sound — the host scalar read of `d_out_count` only
        // tells us `output_rows`, which we use as metadata, not
        // for sizing.
        let mut d_mask_clamped = self.memory.alloc::<u8>(n as usize)?;
        let d_prefix_sum = self.memory.alloc::<u32>(n as usize)?;
        let mut d_block_sums = self.memory.alloc::<u32>(num_blocks as usize)?;
        let mut d_out_count = self.memory.alloc::<u32>(1)?;

        let mut dst_cols: Vec<TrackedCudaSlice<u8>> = Vec::with_capacity(input.columns.len());
        for col_idx in 0..input.columns.len() {
            let elem_size = input
                .schema
                .column_type(col_idx)
                .map(|t| t.size_bytes())
                .unwrap_or(4);
            let output_bytes = (row_cap as usize) * elem_size;
            dst_cols.push(self.memory.alloc::<u8>(output_bytes)?);
        }

        // Build recorder, record reads BEFORE preflight.
        let mut scan_scratch = self.multiblock_scan_u32_scratch_for_len(num_blocks)?;
        let mut rec = LaunchRecorder::new_strict(launch_stream);
        rec.read(d_mask);
        rec.read(input.num_rows_device());
        for col_idx in 0..input.columns.len() {
            let src_col = input
                .column(col_idx)
                .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", col_idx)))?;
            rec.read_column(src_col);
        }
        rec.write(&d_mask_clamped);
        rec.write(&d_prefix_sum);
        rec.write(&d_block_sums);
        rec.write(&d_out_count);
        for dst_col in &dst_cols {
            rec.write(dst_col);
        }
        for level in scan_scratch.levels() {
            rec.read_write(level);
        }
        rec.preflight(runtime).map_err(|e| {
            XlogError::Kernel(format!(
                "compact_buffer_by_device_mask_counted_recorded: launch recorder \
                 preflight failed: {}",
                e
            ))
        })?;

        // Step 1: mask_clamp_rows on launch_stream.
        let clamp_fn = device
            .get_func(FILTER_MODULE, filter_kernels::MASK_CLAMP_ROWS)
            .ok_or_else(|| XlogError::Kernel("mask_clamp_rows kernel not found".to_string()))?;
        let enqueue = |stream: &crate::launch::CudaEnqueue<'_>| -> Result<()> {
            // SAFETY: mask_clamp_rows(in_mask, num_rows_device, row_cap, out_mask)
            unsafe {
                clamp_fn.clone().launch_in(
                    stream,
                    LaunchConfig {
                        grid_dim: (num_blocks, 1, 1),
                        block_dim: (block_size, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (d_mask, input.num_rows_device(), n, &mut d_mask_clamped),
                )
            }
            .map_err(|e| XlogError::Kernel(format!("mask_clamp_rows (on_stream) failed: {}", e)))?;

            // Step 2: multiblock_scan_phase1 on launch_stream.
            let phase1_fn = device
                .get_func(SCAN_MODULE, scan_kernels::MULTIBLOCK_SCAN_PHASE1)
                .ok_or_else(|| {
                    XlogError::Kernel("Failed to get multiblock_scan_phase1 kernel".to_string())
                })?;
            // SAFETY: multiblock_scan_phase1(const u8 mask, u32 prefix_sum, u32 block_sums, u32 n)
            unsafe {
                phase1_fn.clone().launch_in(
                    stream,
                    LaunchConfig {
                        grid_dim: (num_blocks, 1, 1),
                        block_dim: (block_size, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (&d_mask_clamped, &d_prefix_sum, &d_block_sums, n),
                )
            }
            .map_err(|e| {
                XlogError::Kernel(format!("multiblock_scan_phase1 (on_stream) failed: {}", e))
            })?;

            // Step 3: scan inplace on block_sums + phase3 propagate
            // (only when there is more than one block).
            if num_blocks > 1 {
                self.multiblock_scan_u32_inplace_on_stream(
                    &mut d_block_sums,
                    num_blocks,
                    stream,
                    &mut scan_scratch,
                )?;

                let phase3_fn = device
                    .get_func(SCAN_MODULE, scan_kernels::MULTIBLOCK_SCAN_PHASE3)
                    .ok_or_else(|| {
                        XlogError::Kernel("Failed to get multiblock_scan_phase3 kernel".to_string())
                    })?;
                // SAFETY: multiblock_scan_phase3(prefix_sum, block_offsets, n)
                unsafe {
                    phase3_fn.clone().launch_in(
                        stream,
                        LaunchConfig {
                            grid_dim: (num_blocks, 1, 1),
                            block_dim: (block_size, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (&d_prefix_sum, &d_block_sums, n),
                    )
                }
                .map_err(|e| {
                    XlogError::Kernel(format!("multiblock_scan_phase3 (on_stream) failed: {}", e))
                })?;
            }

            // Step 4: capture_compact_count on launch_stream.
            // (`d_out_count` was pre-allocated up front; see header.)
            let capture_fn = device
                .get_func(FILTER_MODULE, filter_kernels::CAPTURE_COMPACT_COUNT)
                .ok_or_else(|| {
                    XlogError::Kernel("capture_compact_count kernel not found".to_string())
                })?;
            // SAFETY: capture_compact_count(prefix_sum, mask, n, out_count)
            //
            // Use the clamped mask, not the caller's original mask.
            // Some recorded callers provide a mask sized to the
            // device-resident logical row count while `n` is the
            // buffer row capacity. `mask_clamp_rows` expanded that
            // shorter domain into a row-capacity-sized mask with
            // slack rows forced to zero; every downstream consumer
            // in this compaction chain must use that expanded mask.
            unsafe {
                capture_fn.clone().launch_in(
                    stream,
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (&d_prefix_sum, &d_mask_clamped, n, &mut d_out_count),
                )
            }
            .map_err(|e| {
                XlogError::Kernel(format!("capture_compact_count (on_stream) failed: {}", e))
            })?;

            // Step 5: compact every column with the clamped capacity-domain
            // mask. An all-zero mask writes nothing; slack rows stay excluded.
            let compact_fn = device
                .get_func(FILTER_MODULE, filter_kernels::COMPACT_BYTES_BY_MASK)
                .ok_or_else(|| {
                    XlogError::Kernel("compact_bytes_by_mask kernel not found".to_string())
                })?;
            let grid_size = n.div_ceil(block_size);
            let cfg = LaunchConfig {
                grid_dim: (grid_size, 1, 1),
                block_dim: (block_size, 1, 1),
                shared_mem_bytes: 0,
            };
            for (col_idx, dst_col) in dst_cols.iter().enumerate() {
                let src_col = input
                    .column(col_idx)
                    .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", col_idx)))?;
                let elem_size = input
                    .schema
                    .column_type(col_idx)
                    .map(|t| t.size_bytes())
                    .unwrap_or(4) as u32;
                // SAFETY: compact_bytes_by_mask(input, mask, prefix_sum, n, elem_size, output)
                //
                // Same domain rule as capture_compact_count:
                // compact over the row-capacity-sized clamped
                // mask so rows >= logical_count are never
                // materialized from valid-looking slack.
                unsafe {
                    compact_fn.clone().launch_in(
                        stream,
                        cfg,
                        (
                            src_col,
                            &d_mask_clamped,
                            &d_prefix_sum,
                            n,
                            elem_size,
                            dst_col,
                        ),
                    )
                }
                .map_err(|e| {
                    XlogError::Kernel(format!("compact_bytes_by_mask (on_stream) failed: {}", e))
                })?;
            }

            Ok(())
        };
        // SAFETY: the callback uses the preflighted stream and only buffers
        // owned by this recorder; it completes before their borrows end.
        let rec = unsafe { rec.enqueue_prepared_with(&cu_stream, enqueue) }
            .map_err(|error| error.into_xlog_error())?;

        rec.commit().map_err(|e| {
            XlogError::Kernel(format!(
                "compact_buffer_by_device_mask_counted_recorded: launch recorder \
                 commit failed: {}",
                e
            ))
        })?;

        // Commit publishes the complete producer chain before the separate
        // metadata read admits its default-stream read dependency.
        let output_rows = self.dtoh_scalar_untracked(&d_out_count, 0)?;

        let new_columns: Vec<CudaColumn> = dst_cols.into_iter().map(|s| s.into()).collect();
        Ok(CudaBuffer::from_columns_with_host_count(
            new_columns,
            row_cap,
            d_out_count,
            input.schema.clone(),
            output_rows,
        ))
    }

    pub fn compact_buffer_by_device_mask_counted(
        &self,
        input: &CudaBuffer,
        d_mask: &TrackedCudaSlice<u8>,
    ) -> Result<CudaBuffer> {
        let n = input.num_rows() as u32;
        if n == 0 {
            return self.create_empty_buffer(input.schema.clone());
        }
        if n as usize > d_mask.len() {
            return Err(XlogError::Kernel(format!(
                "compact_buffer_by_device_mask_counted: mask len {} < rows {}",
                d_mask.len(),
                n
            )));
        }

        let device = self.device.inner();
        let block_size = 256u32;
        let num_blocks = n.div_ceil(block_size);

        let mut d_mask_clamped = self.memory.alloc::<u8>(n as usize)?;
        let clamp_fn = device
            .get_func(FILTER_MODULE, filter_kernels::MASK_CLAMP_ROWS)
            .ok_or_else(|| XlogError::Kernel("mask_clamp_rows kernel not found".to_string()))?;

        // SAFETY: mask_clamp_rows(in_mask, num_rows_device, row_cap, out_mask)
        unsafe {
            clamp_fn.clone().launch(
                LaunchConfig {
                    grid_dim: (num_blocks, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                },
                (d_mask, input.num_rows_device(), n, &mut d_mask_clamped),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("mask_clamp_rows failed: {}", e)))?;

        let d_prefix_sum = self.memory.alloc::<u32>(n as usize)?;
        let mut d_block_sums = self.memory.alloc::<u32>(num_blocks as usize)?;

        let phase1_fn = device
            .get_func(SCAN_MODULE, scan_kernels::MULTIBLOCK_SCAN_PHASE1)
            .ok_or_else(|| {
                XlogError::Kernel("Failed to get multiblock_scan_phase1 kernel".to_string())
            })?;

        // SAFETY: multiblock_scan_phase1(const uint8_t* mask, uint32_t* prefix_sum, uint32_t* block_sums, uint32_t n)
        unsafe {
            phase1_fn.clone().launch(
                LaunchConfig {
                    grid_dim: (num_blocks, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                },
                (&d_mask_clamped, &d_prefix_sum, &d_block_sums, n),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("multiblock_scan_phase1 failed: {}", e)))?;

        if num_blocks > 1 {
            self.multiblock_scan_u32_inplace(&mut d_block_sums, num_blocks)?;

            let phase3_fn = device
                .get_func(SCAN_MODULE, scan_kernels::MULTIBLOCK_SCAN_PHASE3)
                .ok_or_else(|| {
                    XlogError::Kernel("Failed to get multiblock_scan_phase3 kernel".to_string())
                })?;

            // SAFETY: multiblock_scan_phase3(prefix_sum, block_offsets, n)
            unsafe {
                phase3_fn.clone().launch(
                    LaunchConfig {
                        grid_dim: (num_blocks, 1, 1),
                        block_dim: (block_size, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (&d_prefix_sum, &d_block_sums, n),
                )
            }
            .map_err(|e| XlogError::Kernel(format!("multiblock_scan_phase3 failed: {}", e)))?;
        }

        let d_out_count = self.capture_compact_count(&d_prefix_sum, d_mask, n)?;

        self.compact_buffer_by_device_mask_device_count(input, d_mask, &d_prefix_sum, d_out_count)
    }

    pub(crate) fn capture_compact_count(
        &self,
        d_prefix_sum: &impl DeviceRead<u32>,
        d_mask: &impl DeviceRead<u8>,
        n: u32,
    ) -> Result<TrackedCudaSlice<u32>> {
        let d_prefix_sum = &d_prefix_sum.device_view();
        let d_mask = &d_mask.device_view();
        let mut d_out_count = self.memory.alloc::<u32>(1)?;
        let device = self.device.inner();
        let capture_fn = device
            .get_func(FILTER_MODULE, filter_kernels::CAPTURE_COMPACT_COUNT)
            .ok_or_else(|| {
                XlogError::Kernel("capture_compact_count kernel not found".to_string())
            })?;
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            capture_fn.clone().launch(
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                },
                (d_prefix_sum, d_mask, n, &mut d_out_count),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("capture_compact_count failed: {}", e)))?;
        Ok(d_out_count)
    }

    pub(crate) fn compact_buffer_by_device_mask_device_count(
        &self,
        input: &CudaBuffer,
        d_mask: &impl DeviceRead<u8>,
        d_prefix_sum: &impl DeviceRead<u32>,
        d_out_count: TrackedCudaSlice<u32>,
    ) -> Result<CudaBuffer> {
        self.compact_buffer_by_device_mask_device_count_known(
            input,
            d_mask,
            d_prefix_sum,
            d_out_count,
            None,
        )
    }

    pub(crate) fn compact_buffer_by_device_mask_device_count_known(
        &self,
        input: &CudaBuffer,
        d_mask: &impl DeviceRead<u8>,
        d_prefix_sum: &impl DeviceRead<u32>,
        d_out_count: TrackedCudaSlice<u32>,
        known_output_rows: Option<u64>,
    ) -> Result<CudaBuffer> {
        let d_mask = &d_mask.device_view();
        let d_prefix_sum = &d_prefix_sum.device_view();
        let mask_len = u32::try_from(d_mask.len()).map_err(|_| {
            XlogError::Kernel(format!(
                "compact_buffer_by_device_mask_device_count: mask len {} exceeds u32::MAX",
                d_mask.len()
            ))
        })?;
        let prefix_len = u32::try_from(d_prefix_sum.len()).map_err(|_| {
            XlogError::Kernel(format!(
                "compact_buffer_by_device_mask_device_count: prefix sum len {} exceeds u32::MAX",
                d_prefix_sum.len()
            ))
        })?;
        if prefix_len < mask_len {
            return Err(XlogError::Kernel(format!(
                "compact_buffer_by_device_mask_device_count: prefix sum len {} < mask len {}",
                prefix_len, mask_len
            )));
        }
        if mask_len as u64 > input.num_rows() {
            return Err(XlogError::Kernel(format!(
                "compact_buffer_by_device_mask_device_count: mask len {} > row cap {}",
                mask_len,
                input.num_rows()
            )));
        }
        if mask_len == 0 {
            return self.create_empty_buffer(input.schema.clone());
        }
        let n = mask_len;
        let device = self.device.inner();

        let compact_fn = device
            .get_func(FILTER_MODULE, filter_kernels::COMPACT_BYTES_BY_MASK)
            .ok_or_else(|| {
                XlogError::Kernel("compact_bytes_by_mask kernel not found".to_string())
            })?;

        let block_size = 256u32;
        let grid_size = n.div_ceil(block_size);
        let config = LaunchConfig {
            grid_dim: (grid_size, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };

        // The compact kernel only writes `output_rows` elements, but downstream
        // metadata must still remember the logical span covered by the mask.
        // This keeps host-visible `row_cap` aligned with the masked prefix while
        // the device-side row count tracks the actual compacted cardinality.
        let output_rows = match known_output_rows {
            Some(rows) => rows,
            None => self.dtoh_scalar_untracked(&d_out_count, 0)? as u64,
        };
        let row_cap = u64::from(n);

        if output_rows == 0 {
            let mut new_columns = Vec::with_capacity(input.columns.len());
            for col_idx in 0..input.columns.len() {
                let elem_size = input
                    .schema
                    .column_type(col_idx)
                    .map(|t| t.size_bytes())
                    .unwrap_or(4);
                let output_bytes = (row_cap as usize) * elem_size;
                new_columns.push(self.memory.alloc::<u8>(output_bytes)?.into());
            }
            return Ok(CudaBuffer::from_columns_with_host_count(
                new_columns,
                row_cap,
                d_out_count,
                input.schema.clone(),
                0,
            ));
        }

        if output_rows == row_cap
            && input.cached_row_count() == Some(n)
            && input.num_rows() == row_cap
        {
            return self.retain_buffer_shallow(input);
        }

        let mut new_columns = Vec::with_capacity(input.columns.len());
        for col_idx in 0..input.columns.len() {
            let src_col = input
                .column(col_idx)
                .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", col_idx)))?;

            let elem_size = input
                .schema
                .column_type(col_idx)
                .map(|t| t.size_bytes())
                .unwrap_or(4) as u32;

            let output_bytes = (row_cap as usize) * (elem_size as usize);
            let dst_col = self.memory.alloc::<u8>(output_bytes)?;

            // SAFETY: Kernel signature matches:
            // compact_bytes_by_mask(input, mask, prefix_sum, num_rows, elem_size, output)
            // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
            unsafe {
                compact_fn.clone().launch(
                    config,
                    (src_col, d_mask, d_prefix_sum, n, elem_size, &dst_col),
                )
            }
            .map_err(|e| XlogError::Kernel(format!("compact_bytes_by_mask failed: {}", e)))?;

            new_columns.push(dst_col.into());
        }

        if !(self.memory.uses_stream_ordered_async_mempool() && input.has_only_owned_columns()) {
            self.device.synchronize()?;
        }

        Ok(CudaBuffer::from_columns_with_host_count(
            new_columns,
            row_cap,
            d_out_count,
            input.schema.clone(),
            output_rows as u32,
        ))
    }

    fn compact_buffer_by_device_mask(
        &self,
        input: &CudaBuffer,
        d_mask: &impl DeviceRead<u8>,
        d_prefix_sum: &impl DeviceRead<u32>,
        output_count: u64,
    ) -> Result<CudaBuffer> {
        let d_mask = &d_mask.device_view();
        let d_prefix_sum = &d_prefix_sum.device_view();
        let n = input.num_rows() as u32;
        let device = self.device.inner();

        // Get compact kernel
        let compact_fn = device
            .get_func(FILTER_MODULE, filter_kernels::COMPACT_BYTES_BY_MASK)
            .ok_or_else(|| {
                XlogError::Kernel("compact_bytes_by_mask kernel not found".to_string())
            })?;

        let block_size = 256u32;
        let grid_size = n.div_ceil(block_size);
        let config = LaunchConfig {
            grid_dim: (grid_size, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };

        // Compact each column
        let mut new_columns = Vec::with_capacity(input.columns.len());
        for col_idx in 0..input.columns.len() {
            let src_col = input
                .column(col_idx)
                .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", col_idx)))?;

            let elem_size = input
                .schema
                .column_type(col_idx)
                .map(|t| t.size_bytes())
                .unwrap_or(4) as u32;

            let output_bytes = (output_count as usize) * (elem_size as usize);
            let dst_col = self.memory.alloc::<u8>(output_bytes)?;

            // SAFETY: Kernel signature matches:
            // compact_bytes_by_mask(input, mask, prefix_sum, num_rows, elem_size, output)
            // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
            unsafe {
                compact_fn.clone().launch(
                    config,
                    (src_col, d_mask, d_prefix_sum, n, elem_size, &dst_col),
                )
            }
            .map_err(|e| XlogError::Kernel(format!("compact_bytes_by_mask failed: {}", e)))?;

            new_columns.push(dst_col.into());
        }

        self.device.synchronize()?;

        self.buffer_from_columns(new_columns, output_count, input.schema.clone())
    }

    pub fn filter_by_device_mask(
        &self,
        input: &CudaBuffer,
        d_mask: &impl DeviceRead<u8>,
    ) -> Result<CudaBuffer> {
        let d_mask = &d_mask.device_view();
        if input.is_empty() {
            return self.create_empty_buffer(input.schema().clone());
        }

        if input.num_rows() > u32::MAX as u64 {
            return Err(XlogError::Kernel(format!(
                "Device-mask filtering supports at most {} rows, got {}",
                u32::MAX,
                input.num_rows()
            )));
        }

        let n = input.num_rows() as u32;
        let device = self.device.inner();

        let block_size = 256u32;
        let num_blocks = n.div_ceil(block_size);

        let owned_clamped_mask = if input.cached_row_count() == Some(n) {
            None
        } else {
            let mut d_mask_clamped = self.memory.alloc::<u8>(n as usize)?;
            let clamp_fn = device
                .get_func(FILTER_MODULE, filter_kernels::MASK_CLAMP_ROWS)
                .ok_or_else(|| XlogError::Kernel("mask_clamp_rows kernel not found".to_string()))?;

            // SAFETY: mask_clamp_rows(in_mask, num_rows_device, row_cap, out_mask)
            unsafe {
                clamp_fn.clone().launch(
                    LaunchConfig {
                        grid_dim: (num_blocks, 1, 1),
                        block_dim: (block_size, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (d_mask, input.num_rows_device(), n, &mut d_mask_clamped),
                )
            }
            .map_err(|e| XlogError::Kernel(format!("mask_clamp_rows failed: {}", e)))?;
            Some(d_mask_clamped)
        };
        let effective_mask = owned_clamped_mask
            .as_ref()
            .map(|m| m.device_view())
            .unwrap_or_else(|| d_mask.clone());

        let d_prefix_sum = self.memory.alloc::<u32>(n as usize)?;
        let mut d_block_sums = self.memory.alloc::<u32>(num_blocks as usize)?;

        let phase1_fn = device
            .get_func(SCAN_MODULE, scan_kernels::MULTIBLOCK_SCAN_PHASE1)
            .ok_or_else(|| {
                XlogError::Kernel("Failed to get multiblock_scan_phase1 kernel".to_string())
            })?;

        // SAFETY: multiblock_scan_phase1(const uint8_t* mask, uint32_t* prefix_sum, uint32_t* block_sums, uint32_t n)
        unsafe {
            phase1_fn.clone().launch(
                LaunchConfig {
                    grid_dim: (num_blocks, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                },
                (&effective_mask, &d_prefix_sum, &d_block_sums, n),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("multiblock_scan_phase1 failed: {}", e)))?;

        let mut scan_scratch = Vec::new();
        if num_blocks > 1 {
            let mut block_sums_view = d_block_sums.slice_mut(0..num_blocks as usize);
            if let Err(err) = self.multiblock_scan_u32_view_inplace_async_keep_scratch(
                &mut block_sums_view,
                num_blocks,
                &mut scan_scratch,
            ) {
                let _ = self.device.synchronize();
                return Err(err);
            }

            let phase3_fn = match device.get_func(SCAN_MODULE, scan_kernels::MULTIBLOCK_SCAN_PHASE3)
            {
                Some(func) => func,
                None => {
                    let _ = self.device.synchronize();
                    return Err(XlogError::Kernel(
                        "Failed to get multiblock_scan_phase3 kernel".to_string(),
                    ));
                }
            };

            // SAFETY: multiblock_scan_phase3(uint32_t* prefix_sum, const uint32_t* block_offsets, uint32_t n)
            let launch_res = unsafe {
                phase3_fn.clone().launch(
                    LaunchConfig {
                        grid_dim: (num_blocks, 1, 1),
                        block_dim: (block_size, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (&d_prefix_sum, &d_block_sums, n),
                )
            };
            if let Err(e) = launch_res {
                let _ = self.device.synchronize();
                return Err(XlogError::Kernel(format!(
                    "multiblock_scan_phase3 failed: {}",
                    e
                )));
            }
        }

        let d_out_count = match self.capture_compact_count(&d_prefix_sum, &effective_mask, n) {
            Ok(count) => count,
            Err(err) => {
                let _ = self.device.synchronize();
                return Err(err);
            }
        };
        let mut compacted = self.compact_buffer_by_device_mask_device_count(
            input,
            &effective_mask,
            &d_prefix_sum,
            d_out_count,
        );
        if compacted.is_err() {
            let _ = self.device.synchronize();
        }
        drop(scan_scratch);
        // Order-preserving subsequence compaction preserves strict ascending canonical order.
        if let Ok(buf) = compacted.as_mut() {
            if input.canonical_col0_strictly_ascending() {
                buf.certify_canonical_col0_strictly_ascending();
            } else if input.canonical_full_row_set_certified() {
                buf.certify_canonical_full_row_set();
            }
        }
        compacted
    }

    /// Compare a single buffer column directly against a host scalar constant
    /// using the scalar-immediate `filter_compare_*` kernels without allocating
    /// a temporary constant column or synchronizing the stream.
    pub fn compare_column_const_mask(
        &self,
        input: &CudaBuffer,
        col_idx: usize,
        op: u8,
        scalar_bytes: &[u8],
    ) -> Result<TrackedCudaSlice<u8>> {
        let col_type = input
            .schema()
            .column_type(col_idx)
            .ok_or_else(|| XlogError::Kernel(format!("Column {} not found", col_idx)))?;
        if scalar_bytes.len() != col_type.size_bytes() {
            return Err(XlogError::Kernel(format!(
                "compare_column_const_mask: scalar byte len {} does not match {:?} ({})",
                scalar_bytes.len(),
                col_type,
                col_type.size_bytes()
            )));
        }
        if input.is_empty() {
            return self.memory.alloc::<u8>(0);
        }
        let n = u32::try_from(input.num_rows()).map_err(|_| {
            XlogError::Kernel(format!(
                "compare_column_const_mask supports at most {} rows, got {}",
                u32::MAX,
                input.num_rows()
            ))
        })?;
        let col = input
            .column(col_idx)
            .ok_or_else(|| XlogError::Kernel(format!("Column {} not found in buffer", col_idx)))?;
        let expected_bytes = (n as usize)
            .checked_mul(col_type.size_bytes())
            .ok_or_else(|| XlogError::Kernel("compare_column_const_mask size overflow".into()))?;
        if col.num_bytes() < expected_bytes {
            return Err(XlogError::Kernel(format!(
                "Column {} has {} bytes but expected at least {}",
                col_idx,
                col.num_bytes(),
                expected_bytes
            )));
        }

        let mut d_mask = self.memory.alloc::<u8>(n as usize)?;
        let device = self.device.inner();
        let config = LaunchConfig::for_num_elems(n);

        macro_rules! launch_scalar_cmp {
            ($kernel_name:expr, $val:expr) => {{
                let func = device
                    .get_func(FILTER_MODULE, $kernel_name)
                    .ok_or_else(|| XlogError::Kernel(format!("{} kernel not found", $kernel_name)))?;
                // SAFETY: kernel signature matches filter_compare_*(col, constant, num_rows, op, mask).
                unsafe { func.clone().launch(config, (col, $val, n, op, &mut d_mask)) }
                    .map_err(|e| XlogError::Kernel(format!("{} failed: {}", $kernel_name, e)))?;
            }};
        }

        match col_type {
            ScalarType::U32 | ScalarType::Symbol => {
                let value = u32::from_le_bytes(scalar_bytes.try_into().unwrap());
                launch_scalar_cmp!(filter_kernels::FILTER_COMPARE_U32, value);
            }
            ScalarType::I32 => {
                let value = i32::from_le_bytes(scalar_bytes.try_into().unwrap());
                launch_scalar_cmp!(filter_kernels::FILTER_COMPARE_I32, value);
            }
            ScalarType::U64 => {
                let value = u64::from_le_bytes(scalar_bytes.try_into().unwrap());
                launch_scalar_cmp!(filter_kernels::FILTER_COMPARE_U64, value);
            }
            ScalarType::I64 => {
                let value = i64::from_le_bytes(scalar_bytes.try_into().unwrap());
                launch_scalar_cmp!(filter_kernels::FILTER_COMPARE_I64, value);
            }
            ScalarType::F32 => {
                let value = f32::from_le_bytes(scalar_bytes.try_into().unwrap());
                launch_scalar_cmp!(filter_kernels::FILTER_COMPARE_F32, value);
            }
            ScalarType::F64 => {
                let value = f64::from_le_bytes(scalar_bytes.try_into().unwrap());
                launch_scalar_cmp!(filter_kernels::FILTER_COMPARE_F64, value);
            }
            ScalarType::Bool => {
                launch_scalar_cmp!(filter_kernels::FILTER_COMPARE_U8, scalar_bytes[0]);
            }
        }

        Ok(d_mask)
    }

    /// Count active entries in `d_mask[..logical_rows]` on GPU without
    /// allocating prefix-sum arrays or compacting any data columns.
    pub fn count_device_mask(
        &self,
        input: &CudaBuffer,
        d_mask: &impl DeviceRead<u8>,
    ) -> Result<u32> {
        let d_mask = &d_mask.device_view();
        let logical_rows = self.device_row_count(input)?;
        if logical_rows == 0 || d_mask.is_empty() {
            return Ok(0);
        }
        let n = u32::try_from(logical_rows.min(d_mask.len())).map_err(|_| {
            XlogError::Kernel(format!(
                "count_device_mask supports at most {} rows, got {}",
                u32::MAX,
                logical_rows
            ))
        })?;
        let device = self.device.inner();
        let mut d_count = self.memory.alloc::<u32>(1)?;
        device
            .memset_zeros_async(&mut d_count)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero mask count: {}", e)))?;

        let count_fn = device
            .get_func(SCAN_MODULE, scan_kernels::COUNT_MASK)
            .ok_or_else(|| XlogError::Kernel("count_mask kernel not found".to_string()))?;
        let config = LaunchConfig::for_num_elems(n);

        // SAFETY: count_mask(const uint8_t* mask, uint32_t n, uint32_t* count)
        unsafe { count_fn.clone().launch(config, (d_mask, n, &mut d_count)) }
            .map_err(|e| XlogError::Kernel(format!("count_mask failed: {}", e)))?;

        // `dtoh_scalar_untracked` synchronizes the stream before returning.
        self.dtoh_scalar_untracked::<u32>(&d_count, 0)
    }
}
