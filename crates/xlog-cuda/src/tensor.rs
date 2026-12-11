//! Native dense programs on the provider's recorded streams and budgeted storage.

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use cudarc::cublas::{result as blas_result, sys as blas_sys, CudaBlas};
use sha2::{Digest, Sha256};
use xlog_core::{Result, XlogError};
use xlog_ir::tensor::{TensorOperation as Op, TensorProgram, TensorSignature, TensorValueShape};

use crate::device_runtime::StreamId;
use crate::dlpack::{export_slice_managed_tensor, DLDataType, DlpackManagedTensor};
use crate::launch::{LaunchEnqueueError, LaunchRecorder};
use crate::memory::{DeviceMemoryView, TrackedCudaSlice};
use crate::{CudaFunction, CudaKernelProvider, LaunchAsync, LaunchConfig};

const BLAS_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;

mod dense_grid;
pub use dense_grid::{
    DenseGridTarget, GRID_CELLS, GRID_COLORS, GRID_READOUT, GRID_SIDE, GRID_TOKENS,
};
mod functions;
mod qwen4_moe;
pub use qwen4_moe::{
    Qwen4FullAttnState, Qwen4LinearAttnState, Qwen4PleState, Qwen4RouterSelection,
};
mod sparse_bias;
pub use sparse_bias::{
    SparseAttentionBias, SparseAttentionBiasGrads, SparseAttentionBiasHost, SparseAttentionEdge,
    TensorVjpOutput, MAX_SPARSE_BIAS_SEQUENCE,
};
mod training;
mod workspace;
pub use training::{TensorAdamState, TensorLoss, TensorTrainingResult};
use workspace::TensorWorkspace;

/// External inputs supplied to one compiled numerical entrypoint.
#[derive(Clone, Copy)]
pub enum TensorInputs<'a> {
    /// Original vocabulary IDs for a token decoder.
    Tokens(&'a [u32]),
    /// FP32 sequences on the model device, in the entrypoint's declared order.
    Observations(&'a [NativeTensor]),
}

impl TensorInputs<'_> {
    fn rows(self) -> usize {
        match self {
            Self::Tokens(tokens) => tokens.len(),
            Self::Observations(inputs) => inputs.first().map_or(0, |input| input.shape.rows),
        }
    }
}

/// CUDA token selection and optional digest of the complete original FP32 vocabulary row.
pub struct LogitSelection {
    /// Maximum over the whole vocabulary, with the lowest ID breaking ties.
    pub raw_argmax: u32,
    /// Original FP32 score of the unmasked maximum.
    pub raw_score: f32,
    /// Token chosen among allowed tokens by the requested selection law.
    pub selected: u32,
    /// Original FP32 score of the selected token, before masking.
    pub selected_score: f32,
    /// SHA256 of every original little-endian FP32 logit in vocabulary order (`None` when `compute_digest = false`).
    pub logits_sha256: Option<[u8; 32]>,
}

enum RetainedUploadInner {
    Bytes(crate::device::RetainedDeviceWrite<u8>),
    U32(crate::device::RetainedDeviceWrite<u32>),
    I32(crate::device::RetainedDeviceWrite<i32>),
    U64(crate::device::RetainedDeviceWrite<u64>),
}

/// Asynchronous pinned host-to-device upload guard. Calling [`Self::resolve`] (or dropping after
/// downstream stream synchronization) completes the transfer and recycles its pooled pinned slab.
pub struct RetainedHostUpload(Option<RetainedUploadInner>);

impl RetainedHostUpload {
    pub(crate) fn from_bytes(write: crate::device::RetainedDeviceWrite<u8>) -> Self {
        Self(Some(RetainedUploadInner::Bytes(write)))
    }

    pub(crate) fn from_u32(write: crate::device::RetainedDeviceWrite<u32>) -> Self {
        Self(Some(RetainedUploadInner::U32(write)))
    }

    pub(crate) fn from_i32(write: crate::device::RetainedDeviceWrite<i32>) -> Self {
        Self(Some(RetainedUploadInner::I32(write)))
    }

    pub(crate) fn from_u64(write: crate::device::RetainedDeviceWrite<u64>) -> Self {
        Self(Some(RetainedUploadInner::U64(write)))
    }

    /// Wait for the asynchronous DMA completion and recycle the pinned staging slab.
    pub fn resolve(&mut self) -> Result<()> {
        let Some(inner) = self.0.take() else {
            return Ok(());
        };
        match inner {
            RetainedUploadInner::Bytes(mut w) => w.resolve().map_err(failure),
            RetainedUploadInner::U32(mut w) => w.resolve().map_err(failure),
            RetainedUploadInner::I32(mut w) => w.resolve().map_err(failure),
            RetainedUploadInner::U64(mut w) => w.resolve().map_err(failure),
        }
    }
}

impl Drop for RetainedHostUpload {
    fn drop(&mut self) {
        let _ = self.resolve();
    }
}

fn failure(error: impl std::fmt::Display) -> XlogError {
    XlogError::Kernel(format!("native numerical execution: {error}"))
}

fn enqueue_error(error: LaunchEnqueueError<XlogError>) -> XlogError {
    match error {
        LaunchEnqueueError::Preparation(error) => failure(error),
        LaunchEnqueueError::PreparationAndCleanup {
            preparation,
            cleanup,
        } => failure(format!("{preparation}; reservation cleanup: {cleanup}")),
        LaunchEnqueueError::Operation(error) => error,
        LaunchEnqueueError::OperationAndCleanup { operation, cleanup } => {
            failure(format!("{operation}; reservation cleanup: {cleanup}"))
        }
    }
}

fn dimension(value: usize) -> Result<u32> {
    u32::try_from(value)
        .ok()
        .filter(|&v| v > 0 && v <= i32::MAX as u32)
        .ok_or_else(|| failure("dimension exceeds the CUDA integer contract"))
}

fn grid(blocks: usize) -> Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (dimension(blocks)?, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    })
}

fn grid_with_shared(blocks: usize, shared_mem_bytes: u32) -> Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (dimension(blocks)?, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes,
    })
}

/// A retained allocation, including its exact logical extent and storage type.
/// Clones share storage; they do not make additional parameter copies.
#[derive(Clone)]
pub struct NativeTensor {
    storage: Arc<TrackedCudaSlice<u8>>,
    shape: TensorValueShape,
    device: usize,
}

impl NativeTensor {
    fn pointer(&self) -> u64 {
        self.storage.device_ptr_value()
    }

    /// Raw CUDA device pointer of this tensor's retained backing allocation.
    pub fn device_pointer(&self) -> u64 {
        self.storage.device_ptr_value()
    }
    fn elements(&self) -> usize {
        self.shape.rows * self.shape.columns
    }

    /// Logical shape and scalar storage type of this retained tensor.
    pub fn shape(&self) -> TensorValueShape {
        self.shape
    }

    /// Zero-copy 2D reshape preserving total element count and storage ownership.
    pub fn reshape(&self, rows: usize, columns: usize) -> Result<Self> {
        let new_elems = rows
            .checked_mul(columns)
            .ok_or_else(|| failure("tensor reshape element count overflow"))?;
        if new_elems != self.elements() {
            return Err(failure(format!(
                "cannot reshape [{}, {}] tensor into [{rows}, {columns}]",
                self.shape.rows, self.shape.columns
            )));
        }
        Ok(Self {
            storage: Arc::clone(&self.storage),
            shape: TensorValueShape {
                rows,
                columns,
                float32: self.shape.float32,
            },
            device: self.device,
        })
    }

    /// Zero-copy contiguous row slice `[start_row..start_row + rows, columns]`.
    pub fn slice_rows(&self, start_row: usize, rows: usize) -> Result<Self> {
        let end_row = start_row
            .checked_add(rows)
            .filter(|&end| rows > 0 && end <= self.shape.rows)
            .ok_or_else(|| failure("tensor row slice out of bounds"))?;
        let elem_bytes = if self.shape.float32 { 4 } else { 2 };
        let row_bytes = self
            .shape
            .columns
            .checked_mul(elem_bytes)
            .ok_or_else(|| failure("tensor row byte stride overflow"))?;
        let byte_start = start_row
            .checked_mul(row_bytes)
            .ok_or_else(|| failure("tensor row slice byte start overflow"))?;
        let byte_end = end_row
            .checked_mul(row_bytes)
            .ok_or_else(|| failure("tensor row slice byte end overflow"))?;
        let sub = self
            .storage
            .try_owned_subslice(byte_start..byte_end)
            .ok_or_else(|| failure("tensor row slice failed"))?;
        Ok(Self {
            storage: Arc::new(sub),
            shape: TensorValueShape {
                rows,
                columns: self.shape.columns,
                float32: self.shape.float32,
            },
            device: self.device,
        })
    }

    /// Zero-copy contiguous column slice `[1, start_col..start_col + cols]` of a
    /// single-row tensor. Avoids split allocations and kernel launches during
    /// single-token decode.
    pub fn slice_row0_columns(&self, start_col: usize, cols: usize) -> Result<Self> {
        if self.shape.rows != 1 {
            return Err(failure("tensor row0 column slice requires rows == 1"));
        }
        let end_col = start_col
            .checked_add(cols)
            .filter(|&end| cols > 0 && end <= self.shape.columns)
            .ok_or_else(|| failure("tensor row0 column slice out of bounds"))?;
        let elem_bytes = if self.shape.float32 { 4 } else { 2 };
        let byte_start = start_col
            .checked_mul(elem_bytes)
            .ok_or_else(|| failure("tensor column slice byte start overflow"))?;
        let byte_end = end_col
            .checked_mul(elem_bytes)
            .ok_or_else(|| failure("tensor column slice byte end overflow"))?;
        let sub = self
            .storage
            .try_owned_subslice(byte_start..byte_end)
            .ok_or_else(|| failure("tensor column slice failed"))?;
        Ok(Self {
            storage: Arc::new(sub),
            shape: TensorValueShape {
                rows: 1,
                columns: cols,
                float32: self.shape.float32,
            },
            device: self.device,
        })
    }

    /// Export the actual retained producer allocation after its recorded writes.
    pub fn export(&self) -> Result<DlpackManagedTensor> {
        export_slice_managed_tensor(
            Arc::clone(&self.storage),
            self.device as i32,
            DLDataType {
                code: if self.shape.float32 { 2 } else { 4 },
                bits: if self.shape.float32 { 32 } else { 16 },
                lanes: 1,
            },
            self.shape.rows,
            self.shape.columns,
        )
    }
}

struct BlasState {
    handle: CudaBlas,
    workspace: TrackedCudaSlice<u8>,
}

/// Dense operation dispatcher sharing the canonical provider's ownership graph.
pub struct TensorExecutor {
    provider: Arc<CudaKernelProvider>,
    stream: StreamId,
    cuda_stream: Arc<cudarc::driver::CudaStream>,
    blas: Mutex<BlasState>,
    workspace: Mutex<TensorWorkspace>,
}

impl TensorExecutor {
    /// Bind one cuBLAS handle and its budgeted workspace to a provider-owned stream.
    pub fn new(provider: Arc<CudaKernelProvider>) -> Result<Self> {
        if crate::provider::detect_compute_capability(provider.device())? < 80 {
            return Err(failure(
                "BF16 numerical programs require compute capability 8.0 or newer",
            ));
        }
        let runtime = provider
            .memory()
            .runtime()
            .ok_or_else(|| failure("provider has no device runtime"))?;
        let stream = runtime.stream_pool().acquire().map_err(failure)?;
        let cuda_stream = runtime
            .stream_pool()
            .resolve(stream)
            .ok_or_else(|| failure("unresolved stream"))?;
        cuda_stream.context().bind_to_thread().map_err(failure)?;
        let handle = CudaBlas::new(Arc::clone(&cuda_stream)).map_err(failure)?;
        // SAFETY: a newly owned handle; the flag prevents split reductions from
        // narrowing accumulators to the BF16 output type before completion.
        let status = unsafe {
            blas_sys::cublasSetMathMode(
                *handle.handle(),
                blas_sys::cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
            )
        };
        if status != blas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return Err(failure(format!("cuBLAS accumulation mode: {status:?}")));
        }
        let workspace = provider.memory().alloc::<u8>(BLAS_WORKSPACE_BYTES)?;
        // SAFETY: the budgeted allocation is CUDA aligned, retained with this handle,
        // and every GEMM records it as writable on this same immutable stream.
        let status = unsafe {
            blas_sys::cublasSetWorkspace_v2(
                *handle.handle(),
                workspace.device_ptr_value() as usize as *mut c_void,
                BLAS_WORKSPACE_BYTES,
            )
        };
        if status != blas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return Err(failure(format!("cuBLAS workspace: {status:?}")));
        }
        Ok(Self {
            provider,
            stream,
            cuda_stream,
            blas: Mutex::new(BlasState { handle, workspace }),
            workspace: Mutex::default(),
        })
    }

    /// Allocate one BF16 parameter through the canonical memory manager.
    pub fn allocate_parameter(&self, rows: usize, columns: usize) -> Result<NativeTensor> {
        self.allocate_tensor(TensorValueShape {
            rows,
            columns,
            float32: false,
        })
    }

    /// Allocate checked BF16/FP32 native storage for execution or unpublished restore.
    pub fn allocate_tensor(&self, shape: TensorValueShape) -> Result<NativeTensor> {
        dimension(shape.rows)?;
        dimension(shape.columns)?;
        let bytes = shape
            .rows
            .checked_mul(shape.columns)
            .and_then(|n| n.checked_mul(if shape.float32 { 4 } else { 2 }))
            .ok_or_else(|| failure("tensor byte extent overflow"))?;
        Ok(NativeTensor {
            storage: Arc::new(self.workspace_buffer::<u8>(bytes)?),
            shape,
            device: self.provider.device().ordinal(),
        })
    }

    /// Fill an unpublished allocation from a checked checkpoint or snapshot byte range.
    pub fn write_tensor(
        &self,
        tensor: &mut NativeTensor,
        offset: usize,
        bytes: &[u8],
    ) -> Result<()> {
        if tensor.device != self.provider.device().ordinal() {
            return Err(failure("tensor storage does not belong to this device"));
        }
        let end = offset
            .checked_add(bytes.len())
            .filter(|&n| n <= tensor.storage.len())
            .ok_or_else(|| failure("checkpoint write exceeds parameter allocation"))?;
        let storage = Arc::get_mut(&mut tensor.storage)
            .ok_or_else(|| failure("cannot overwrite a published parameter alias"))?;
        let mut view = storage.slice_mut(offset..end);
        self.provider
            .htod_sync_copy_into_tracked_on_stream(&self.cuda_stream, bytes, &mut view)
    }

    /// Read exact retained bytes through tracked host I/O for durable snapshots.
    pub fn read_tensor(
        &self,
        tensor: &NativeTensor,
        offset: usize,
        bytes: &mut [u8],
    ) -> Result<()> {
        let end = offset
            .checked_add(bytes.len())
            .filter(|&end| end <= tensor.storage.len())
            .ok_or_else(|| failure("snapshot read exceeds tensor allocation"))?;
        if tensor.device != self.provider.device().ordinal() {
            return Err(failure("snapshot tensor is on another device"));
        }
        self.provider.dtoh_sync_copy_into_tracked_on_stream(
            &self.cuda_stream,
            &tensor.storage.slice(offset..end),
            bytes,
        )
    }

    /// Read an entire resident FP32 tensor into a host `Vec<f32>`.
    pub fn read_f32_vec(&self, tensor: &NativeTensor) -> Result<Vec<f32>> {
        if !tensor.shape.float32 || tensor.device != self.provider.device().ordinal() {
            return Err(failure(
                "read_f32_vec requires an FP32 tensor on this executor's device",
            ));
        }
        let mut bytes = vec![0u8; tensor.storage.len()];
        self.read_tensor(tensor, 0, &mut bytes)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Upload a 1D host FP32 slice as a `[1, len]` resident `NativeTensor` (for DLPack export).
    pub fn upload_f32_row(&self, values: &[f32]) -> Result<NativeTensor> {
        let mut tensor = self.allocate_tensor(TensorValueShape {
            rows: 1,
            columns: values.len(),
            float32: true,
        })?;
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.write_tensor(&mut tensor, 0, &bytes)?;
        Ok(tensor)
    }

    fn recorder(&self, inputs: &[&NativeTensor], output: &NativeTensor) -> LaunchRecorder {
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        for input in inputs {
            recorder.read(input.storage.as_ref());
        }
        recorder.write(output.storage.as_ref());
        recorder
    }

    fn launch<P>(
        &self,
        recorder: LaunchRecorder,
        name: &str,
        config: LaunchConfig,
        parameters: P,
    ) -> Result<()>
    where
        CudaFunction: LaunchAsync<P>,
    {
        let function = self
            .provider
            .device()
            .inner()
            .get_func("xlog_tensor", name)
            .ok_or_else(|| failure(format!("missing kernel {name}")))?;
        let runtime = self
            .provider
            .memory()
            .runtime()
            .ok_or_else(|| failure("missing runtime"))?;
        // SAFETY: all callers validate shapes before allocation/launch, use the ABI
        // in tensor.cu, and register every accessed allocation in this recorder.
        // The synchronous closure enqueues only on the admitted stream.
        unsafe {
            recorder.enqueue(runtime, |enqueue| {
                function
                    .launch_in(enqueue, config, parameters)
                    .map_err(failure)
            })
        }
        .map_err(enqueue_error)?
        .commit()
        .map_err(failure)
    }

    fn gemm(
        &self,
        a: &NativeTensor,
        b: &NativeTensor,
        output: &NativeTensor,
        transpose_a: bool,
        transpose_b: bool,
        m: usize,
        n: usize,
        k: usize,
        batches: usize,
    ) -> Result<()> {
        let (m, n, k, batches) = (
            dimension(m)? as i32,
            dimension(n)? as i32,
            dimension(k)? as i32,
            dimension(batches)? as i32,
        );
        let state = self
            .blas
            .lock()
            .map_err(|_| failure("cuBLAS ownership lock poisoned"))?;
        let mut recorder = self.recorder(&[a, b], output);
        recorder.write(&state.workspace);
        let runtime = self
            .provider
            .memory()
            .runtime()
            .ok_or_else(|| failure("missing runtime"))?;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let lda = if transpose_a { k } else { m };
        let transa = if transpose_a {
            blas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            blas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let transb = if transpose_b {
            blas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            blas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let extent = |rows: i32, columns: i32| {
            (rows as usize)
                .checked_mul(columns as usize)
                .and_then(|n| n.checked_mul(batches as usize))
        };
        if a.shape.float32 != output.shape.float32
            || b.shape.float32 != output.shape.float32
            || Some(a.elements()) != extent(m, k)
            || Some(b.elements()) != extent(k, n)
            || Some(output.elements()) != extent(m, n)
        {
            return Err(failure("GEMM storage type or extent mismatch"));
        }
        let dtype = if output.shape.float32 {
            blas_sys::cudaDataType::CUDA_R_32F
        } else {
            blas_sys::cudaDataType::CUDA_R_16BF
        };
        // SAFETY: execute() has checked every matrix extent and type. This handle
        // is bound permanently to the recorder's stream. Inputs, output, and
        // workspace are retained/registered; host alpha/beta live until enqueue.
        unsafe {
            recorder.enqueue(runtime, |enqueue| {
                enqueue
                    .stream()
                    .context()
                    .bind_to_thread()
                    .map_err(failure)?;
                blas_result::gemm_strided_batched_ex(
                    *state.handle.handle(),
                    transa,
                    transb,
                    m,
                    n,
                    k,
                    (&alpha as *const f32).cast(),
                    a.pointer() as usize as *const c_void,
                    dtype,
                    lda,
                    i64::from(m) * i64::from(k),
                    b.pointer() as usize as *const c_void,
                    dtype,
                    if transpose_b { n } else { k },
                    i64::from(k) * i64::from(n),
                    (&beta as *const f32).cast(),
                    output.pointer() as usize as *mut c_void,
                    dtype,
                    m,
                    i64::from(m) * i64::from(n),
                    batches,
                    if output.shape.float32 {
                        blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F_PEDANTIC
                    } else {
                        blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F
                    },
                    blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
                .map_err(failure)
            })
        }
        .map_err(enqueue_error)?
        .commit()
        .map_err(failure)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        query: &NativeTensor,
        key: &NativeTensor,
        value: &NativeTensor,
        output: &NativeTensor,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        bidirectional: bool,
        sparse_bias: Option<&SparseAttentionBias>,
        sparse_pass_idx: usize,
        read_mass: Option<(usize, usize)>,
        collect_probabilities: Option<&mut Vec<(usize, NativeTensor)>>,
    ) -> Result<Option<NativeTensor>> {
        let sequence = query.shape.rows;
        let packed_shape = TensorValueShape {
            rows: heads * sequence,
            columns: head_dim,
            float32: false,
        };
        let q = self.attention_pack(query, heads, heads, head_dim)?;
        let k = self.attention_pack(key, heads, kv_heads, head_dim)?;
        let v = self.attention_pack(value, heads, kv_heads, head_dim)?;
        let scores = self.allocate_tensor(TensorValueShape {
            rows: heads * sequence,
            columns: sequence,
            float32: false,
        })?;
        self.gemm(
            &k, &q, &scores, true, false, sequence, sequence, head_dim, heads,
        )?;
        drop(q);
        drop(k);
        let probabilities = self.attention_probabilities(
            &scores,
            sequence,
            heads,
            head_dim,
            bidirectional,
            sparse_bias,
            sparse_pass_idx,
        )?;
        drop(scores);
        if let Some(collected) = collect_probabilities {
            collected.push((heads, probabilities.clone()));
        }
        let mass = if let Some((query_row, key_row)) = read_mass {
            if query_row >= sequence || key_row >= sequence {
                return Err(failure("attention coordinate is outside the sequence"));
            }
            let result = self.allocate_tensor(TensorValueShape {
                rows: 1,
                columns: 1,
                float32: true,
            })?;
            self.launch(
                self.recorder(&[&probabilities], &result),
                "tensor_attention_mass_f32",
                grid(1)?,
                (
                    probabilities.pointer(),
                    result.pointer(),
                    sequence as u32,
                    heads as u32,
                    query_row as u32,
                    key_row as u32,
                ),
            )?;
            Some(result)
        } else {
            None
        };
        let attended = self.allocate_tensor(packed_shape)?;
        self.gemm(
            &v,
            &probabilities,
            &attended,
            false,
            false,
            head_dim,
            sequence,
            sequence,
            heads,
        )?;
        self.launch(
            self.recorder(&[&attended], output),
            "tensor_attention_unpack_bf16",
            grid(output.elements().div_ceil(256))?,
            (
                attended.pointer(),
                output.pointer(),
                output.elements() as u64,
                sequence as u32,
                heads as u32,
                head_dim as u32,
            ),
        )?;
        Ok(mass)
    }

    /// Execute the validated graph, freeing intermediates after their last consumer.
    /// Input IDs are the caller's original IDs; no text/tokenizer conversion occurs.
    pub fn execute(
        &self,
        program: &TensorProgram,
        parameters: &[NativeTensor],
        token_ids: &[u32],
        prediction_position: usize,
        history_span: Option<(usize, usize)>,
    ) -> Result<NativeTensor> {
        self.execute_inputs(
            program,
            parameters,
            TensorInputs::Tokens(token_ids),
            prediction_position,
            history_span,
            None,
        )
        .map(|(value, _)| value)
    }

    /// Execute on the declared inputs. An optional (attention layer, key row)
    /// reads the mean attention mass from the queried position in this same pass.
    pub fn execute_inputs(
        &self,
        program: &TensorProgram,
        parameters: &[NativeTensor],
        inputs: TensorInputs<'_>,
        prediction_position: usize,
        history_span: Option<(usize, usize)>,
        attention_key: Option<(usize, usize)>,
    ) -> Result<(NativeTensor, Option<f32>)> {
        self.execute_inputs_with_sparse_bias(
            program,
            parameters,
            inputs,
            prediction_position,
            history_span,
            attention_key,
            None,
        )
    }

    /// Execute on the declared inputs with an optional sparse CSR attention bias applied
    /// to every `Op::Attention` marked `relational_bias: true`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_inputs_with_sparse_bias(
        &self,
        program: &TensorProgram,
        parameters: &[NativeTensor],
        inputs: TensorInputs<'_>,
        prediction_position: usize,
        history_span: Option<(usize, usize)>,
        attention_key: Option<(usize, usize)>,
        sparse_bias: Option<&SparseAttentionBias>,
    ) -> Result<(NativeTensor, Option<f32>)> {
        let (mut values, mass) = self.execute_retaining(
            program,
            parameters,
            inputs,
            prediction_position,
            history_span,
            &[],
            attention_key,
            None,
            sparse_bias,
        )?;
        let value = values[program.output]
            .take()
            .ok_or_else(|| failure("missing numerical output"))?;
        self.require_finite(&value, "program output")?;
        if attention_key.is_some() && mass.is_none() {
            return Err(failure("requested attention layer was not executed"));
        }
        let mass = mass
            .map(|mass| self.read_logits(&mass, &[0]).map(|values| values[0]))
            .transpose()?;
        Ok((value, mass))
    }

    /// Diagnostic execution that retains BF16 post-softmax attention probability
    /// matrices `[heads * sequence, sequence]` for every `Op::Attention` layer.
    pub fn execute_inputs_with_attention_probs(
        &self,
        program: &TensorProgram,
        parameters: &[NativeTensor],
        inputs: TensorInputs<'_>,
        prediction_position: usize,
        history_span: Option<(usize, usize)>,
    ) -> Result<(NativeTensor, Vec<(usize, NativeTensor)>)> {
        self.execute_inputs_with_attention_probs_and_sparse_bias(
            program,
            parameters,
            inputs,
            prediction_position,
            history_span,
            None,
        )
    }

    /// Diagnostic execution with optional sparse CSR attention bias that retains BF16
    /// post-softmax attention probability matrices for every `Op::Attention` layer.
    pub fn execute_inputs_with_attention_probs_and_sparse_bias(
        &self,
        program: &TensorProgram,
        parameters: &[NativeTensor],
        inputs: TensorInputs<'_>,
        prediction_position: usize,
        history_span: Option<(usize, usize)>,
        sparse_bias: Option<&SparseAttentionBias>,
    ) -> Result<(NativeTensor, Vec<(usize, NativeTensor)>)> {
        let mut collected = Vec::new();
        let (mut values, _) = self.execute_retaining(
            program,
            parameters,
            inputs,
            prediction_position,
            history_span,
            &[],
            None,
            Some(&mut collected),
            sparse_bias,
        )?;
        let value = values[program.output]
            .take()
            .ok_or_else(|| failure("missing numerical output"))?;
        self.require_finite(&value, "program output")?;
        Ok((value, collected))
    }

    /// Mean per-query-row KL divergence `KL(p_on || p_off)` across `heads`.
    pub fn attention_row_kl(
        &self,
        p_on: &NativeTensor,
        p_off: &NativeTensor,
        heads: usize,
    ) -> Result<Vec<f32>> {
        let sequence = p_on.shape.columns;
        if p_on.device != self.provider.device().ordinal()
            || p_off.device != self.provider.device().ordinal()
            || p_on.shape != p_off.shape
            || p_on.shape.float32
            || heads == 0
            || sequence == 0
            || heads.checked_mul(sequence) != Some(p_on.shape.rows)
        {
            return Err(failure(
                "invalid BF16 attention probability tensors for row KL",
            ));
        }
        let output = self.workspace_buffer::<f32>(sequence)?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(p_on.storage.as_ref())
            .read(p_off.storage.as_ref())
            .write(&output);
        self.launch(
            recorder,
            "tensor_attention_row_kl_f32",
            grid(sequence)?,
            (
                p_on.pointer(),
                p_off.pointer(),
                output.device_ptr_value(),
                dimension(sequence)?,
                dimension(heads)?,
            ),
        )?;
        let mut values = vec![0.0f32; sequence];
        self.provider
            .dtoh_sync_copy_into_tracked(&output, &mut values)?;
        if values.iter().any(|x| !x.is_finite()) {
            return Err(failure("nonfinite attention KL values"));
        }
        Ok(values)
    }

    /// Compute the L2 norm of each resident tensor on this device.
    pub fn tensor_l2_norms(&self, tensors: &[&NativeTensor]) -> Result<Vec<f32>> {
        if tensors.is_empty() {
            return Ok(Vec::new());
        }
        let squares = self.workspace_buffer::<f32>(tensors.len())?;
        for (slot, &tensor) in tensors.iter().enumerate() {
            if tensor.device != self.provider.device().ordinal() {
                return Err(failure("tensor norm requires this provider's device"));
            }
            let converted = (!tensor.shape.float32)
                .then(|| self.as_float(tensor))
                .transpose()?;
            let source = converted.as_ref().unwrap_or(tensor);
            let partials = self.float_shape(TensorValueShape {
                rows: 1,
                columns: source.elements().div_ceil(256),
                float32: true,
            })?;
            self.launch(
                self.recorder(&[source], &partials),
                "tensor_sum_squares_f32",
                grid(partials.elements())?,
                (
                    source.pointer(),
                    partials.pointer(),
                    source.elements() as u64,
                ),
            )?;
            let square = squares.slice(slot..slot + 1);
            let mut reduce = LaunchRecorder::new_strict(self.stream);
            reduce.read(partials.storage.as_ref()).write(&square);
            self.launch(
                reduce,
                "tensor_sum_f32",
                grid(1)?,
                (
                    partials.pointer(),
                    *square.device_ptr(),
                    partials.elements() as u64,
                ),
            )?;
        }
        let mut host = vec![0.0f32; tensors.len()];
        self.provider
            .dtoh_sync_copy_into_tracked(&squares, &mut host)?;
        let mut norms = Vec::with_capacity(host.len());
        for (index, sq) in host.into_iter().enumerate() {
            if !sq.is_finite() || sq < 0.0 {
                return Err(failure(format!(
                    "nonfinite or negative squared norm for tensor {index}"
                )));
            }
            norms.push(sq.sqrt());
        }
        Ok(norms)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_retaining(
        &self,
        program: &TensorProgram,
        parameters: &[NativeTensor],
        inputs: TensorInputs<'_>,
        prediction_position: usize,
        history_span: Option<(usize, usize)>,
        retained: &[bool],
        attention_key: Option<(usize, usize)>,
        mut collect_attention: Option<&mut Vec<(usize, NativeTensor)>>,
        sparse_bias: Option<&SparseAttentionBias>,
    ) -> Result<(Vec<Option<NativeTensor>>, Option<NativeTensor>)> {
        let rows = inputs.rows();
        let shapes = program.shapes(rows, prediction_position)?;
        if parameters.len() != program.parameters.len() {
            return Err(failure(
                "parameter roster differs from the numerical program",
            ));
        }
        for (parameter, expected) in parameters.iter().zip(&program.parameters) {
            if parameter.storage.len() != expected.bytes()?
                || parameter.shape.float32 != expected.float32
                || parameter.device != self.provider.device().ordinal()
            {
                return Err(failure(
                    "parameter allocation differs from its numerical program",
                ));
            }
        }
        let tokens = match (&program.signature, inputs) {
            (TensorSignature::Decoder, TensorInputs::Tokens(ids)) => {
                if ids.iter().any(|&id| id as usize >= program.vocabulary) {
                    return Err(failure("token ID is outside the numerical program"));
                }
                let mut tokens = self.workspace_buffer::<u32>(ids.len())?;
                self.provider
                    .htod_sync_copy_into_tracked(ids, &mut tokens)?;
                Some(tokens)
            }
            (
                TensorSignature::Observations { .. } | TensorSignature::Spatial { .. },
                TensorInputs::Observations(values),
            ) => {
                let expected = program.signature.arguments(rows)?;
                if values.len() != expected.len()
                    || values.iter().zip(expected).any(|(v, shape)| {
                        v.shape != shape || v.device != self.provider.device().ordinal()
                    })
                {
                    return Err(failure(
                        "observation tensors differ from the declared device or shape",
                    ));
                }
                None
            }
            _ => {
                return Err(failure(
                    "external inputs differ from the entrypoint signature",
                ))
            }
        };
        let mut uses = vec![0usize; program.operations.len()];
        uses[program.output] = 1;
        for (id, &keep) in retained.iter().enumerate() {
            uses[id] += usize::from(keep);
        }
        for operation in &program.operations {
            for input in operation.inputs() {
                uses[input] += 1;
            }
        }
        let mut values: Vec<Option<NativeTensor>> = vec![None; program.operations.len()];
        let mut attention_layer = 0;
        let mut relational_pass_idx = 0usize;
        let mut attention_mass = None;
        for (id, operation) in program.operations.iter().enumerate() {
            if let Op::Argument { argument } = *operation {
                let TensorInputs::Observations(external) = inputs else {
                    return Err(failure("numerical argument has no external input"));
                };
                if uses[id] != 0 {
                    values[id] = Some(external[argument].clone());
                }
                continue;
            }
            let output = self.allocate_tensor(shapes[id])?;
            let input = |index: usize| -> Result<&NativeTensor> {
                values[index]
                    .as_ref()
                    .ok_or_else(|| failure("missing live numerical value"))
            };
            let count = output.elements() as u64;
            let vector_grid = grid(output.elements().div_ceil(256))?;
            match *operation {
                Op::Embedding { weight } => {
                    let tokens = tokens
                        .as_ref()
                        .ok_or_else(|| failure("embedding requires token inputs"))?;
                    let weight = &parameters[weight];
                    let mut recorder = self.recorder(&[weight], &output);
                    recorder.read(tokens);
                    self.launch(
                        recorder,
                        "tensor_embedding_bf16",
                        vector_grid,
                        (
                            tokens.device_ptr_value(),
                            weight.pointer(),
                            output.pointer(),
                            count,
                            shapes[id].columns as u32,
                        ),
                    )?;
                }
                Op::Linear {
                    input: source,
                    weight,
                } => {
                    let source = input(source)?;
                    self.gemm(
                        &parameters[weight],
                        source,
                        &output,
                        true,
                        false,
                        output.shape.columns,
                        source.shape.rows,
                        source.shape.columns,
                        1,
                    )?;
                }
                Op::RmsNorm {
                    input: source,
                    weight,
                    epsilon,
                } => {
                    let source = input(source)?;
                    let weight = &parameters[weight];
                    let width = weight.elements();
                    self.launch(
                        self.recorder(&[source, weight], &output),
                        "tensor_rms_norm_bf16",
                        grid(output.elements() / width)?,
                        (
                            source.pointer(),
                            weight.pointer(),
                            output.pointer(),
                            width as u32,
                            epsilon,
                        ),
                    )?;
                }
                Op::Rotary {
                    input: source,
                    heads,
                    head_dim,
                    theta,
                    spatial_grid_side,
                } => {
                    let source = input(source)?;
                    if let Some(grid_side) = spatial_grid_side {
                        self.launch(
                            self.recorder(&[source], &output),
                            "tensor_rotary_2d_bf16",
                            vector_grid,
                            (
                                source.pointer(),
                                output.pointer(),
                                count,
                                heads as u32,
                                head_dim as u32,
                                grid_side as u32,
                                theta,
                            ),
                        )?;
                    } else {
                        self.launch(
                            self.recorder(&[source], &output),
                            "tensor_rotary_bf16",
                            vector_grid,
                            (
                                source.pointer(),
                                output.pointer(),
                                count,
                                heads as u32,
                                head_dim as u32,
                                theta,
                            ),
                        )?;
                    }
                }
                Op::Attention {
                    bidirectional,
                    relational_bias,
                    query,
                    key,
                    value,
                    heads,
                    kv_heads,
                    head_dim,
                } => {
                    let read_mass = attention_key
                        .filter(|(layer, _)| *layer == attention_layer)
                        .map(|(_, key)| (prediction_position, key));
                    let active_bias = if relational_bias { sparse_bias } else { None };
                    let pass_idx = relational_pass_idx;
                    if relational_bias {
                        relational_pass_idx += 1;
                    }
                    let mass = self.attention(
                        input(query)?,
                        input(key)?,
                        input(value)?,
                        &output,
                        heads,
                        kv_heads,
                        head_dim,
                        bidirectional,
                        active_bias,
                        pass_idx,
                        read_mass,
                        collect_attention.as_deref_mut(),
                    )?;
                    if mass.is_some() {
                        attention_mass = mass;
                    }
                    attention_layer += 1;
                }
                Op::Add { left, right }
                | Op::SiluGate {
                    gate: left,
                    value: right,
                } => {
                    let (left, right) = (input(left)?, input(right)?);
                    let name = if matches!(operation, Op::Add { .. }) {
                        if output.shape.float32 {
                            "tensor_accumulate_f32"
                        } else {
                            "tensor_add_bf16"
                        }
                    } else {
                        "tensor_silu_gate_bf16"
                    };
                    self.launch(
                        self.recorder(&[left, right], &output),
                        name,
                        vector_grid,
                        (left.pointer(), right.pointer(), output.pointer(), count),
                    )?;
                }
                Op::PredictionRow { input: source } => {
                    let source = input(source)?;
                    if source.shape.float32 {
                        self.copy_row(source, prediction_position, &output, 0)?;
                    } else {
                        self.launch(
                            self.recorder(&[source], &output),
                            "tensor_prediction_row_bf16",
                            vector_grid,
                            (
                                source.pointer(),
                                output.pointer(),
                                output.shape.columns as u32,
                                prediction_position as u32,
                            ),
                        )?;
                    }
                }
                Op::Float32 { input: source } => {
                    let source = input(source)?;
                    self.launch(
                        self.recorder(&[source], &output),
                        "tensor_bf16_to_f32",
                        vector_grid,
                        (source.pointer(), output.pointer(), count),
                    )?;
                }
                _ => self.function_operation(
                    operation,
                    parameters,
                    &values,
                    tokens.as_ref(),
                    history_span,
                    &output,
                )?,
            }
            if uses[id] != 0 {
                values[id] = Some(output);
            }
            for source in operation.inputs() {
                uses[source] -= 1;
                if uses[source] == 0 {
                    values[source] = None;
                }
            }
        }
        Ok((values, attention_mass))
    }

    fn flag_nonfinite(&self, tensor: &NativeTensor, invalid: &DeviceMemoryView<f32>) -> Result<()> {
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder.read(tensor.storage.as_ref());
        recorder.read_write(invalid);
        self.launch(
            recorder,
            "tensor_check_finite_f32",
            grid(tensor.elements().div_ceil(256))?,
            (
                tensor.pointer(),
                *invalid.device_ptr(),
                tensor.elements() as u64,
            ),
        )
    }

    fn is_finite(&self, tensor: &NativeTensor) -> Result<bool> {
        let mut invalid = self.workspace_buffer::<f32>(1)?;
        self.provider
            .htod_sync_copy_into_tracked(&[0.0], &mut invalid)?;
        self.flag_nonfinite(tensor, &invalid.view())?;
        let mut flag = [0.0];
        self.provider
            .dtoh_sync_copy_into_tracked(&invalid, &mut flag)?;
        Ok(flag[0] == 0.0)
    }

    fn require_finite(&self, tensor: &NativeTensor, role: &str) -> Result<()> {
        if !self.is_finite(tensor)? {
            return Err(failure(format!(
                "numerical execution produced nonfinite FP32 values in {role}"
            )));
        }
        Ok(())
    }

    /// Read a device-side `u32` nonfinite flag and fail closed if non-zero.
    pub fn check_nonfinite_flag(&self, flag: &TrackedCudaSlice<u32>, role: &str) -> Result<()> {
        let mut host = [0u32; 1];
        self.provider
            .dtoh_sync_copy_into_tracked_on_stream(&self.cuda_stream, flag, &mut host)?;
        if host[0] != 0 {
            return Err(failure(format!(
                "numerical execution produced nonfinite FP32 values in {role}"
            )));
        }
        Ok(())
    }

    /// Read requested output coordinates, preserving order and repeated indices.
    pub fn read_logits(&self, tensor: &NativeTensor, indices: &[u32]) -> Result<Vec<f32>> {
        if !tensor.shape.float32
            || tensor.shape.rows != 1
            || tensor.device != self.provider.device().ordinal()
            || indices
                .iter()
                .any(|&index| index as usize >= tensor.shape.columns)
        {
            return Err(failure(
                "logit read requires this device's FP32 output and in-range indices",
            ));
        }
        if indices.is_empty() {
            return Ok(Vec::new());
        }
        let count = dimension(indices.len())?;
        let mut selection = self.workspace_buffer::<u32>(indices.len())?;
        let mut upload = self.provider.htod_async_copy_into_tracked_on_stream(
            &self.cuda_stream,
            indices,
            &mut selection,
        )?;
        let output = self.workspace_buffer::<f32>(indices.len())?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(tensor.storage.as_ref())
            .read(&selection)
            .write(&output);
        self.launch(
            recorder,
            "tensor_select_f32",
            grid(indices.len().div_ceil(256))?,
            (
                tensor.pointer(),
                selection.device_ptr_value(),
                output.device_ptr_value(),
                count,
            ),
        )?;
        let mut values = vec![0.0f32; indices.len()];
        self.provider.dtoh_sync_copy_into_tracked_on_stream(
            &self.cuda_stream,
            &output,
            &mut values,
        )?;
        upload.resolve().map_err(failure)?;
        Ok(values)
    }

    /// Select raw and masked maxima on CUDA, then hash the retained row's exact
    /// little-endian FP32 bytes through tracked host I/O.
    pub fn select_greedy(
        &self,
        tensor: &NativeTensor,
        allowed_mask: Option<&[u8]>,
    ) -> Result<LogitSelection> {
        self.select_logits(tensor, allowed_mask, None, true, None)
    }

    /// Select raw and masked maxima on CUDA with optional full-row SHA-256 digest and optional
    /// fused device-side nonfinite flag check.
    pub fn select_greedy_with_options(
        &self,
        tensor: &NativeTensor,
        allowed_mask: Option<&[u8]>,
        compute_digest: bool,
        extra_nonfinite: Option<&TrackedCudaSlice<u32>>,
    ) -> Result<LogitSelection> {
        self.select_logits(tensor, allowed_mask, None, compute_digest, extra_nonfinite)
    }

    /// Temperature-one categorical selection with Philox-addressed Gumbel noise.
    /// The address is supplied by the caller; no device RNG state is advanced.
    pub fn select_categorical(
        &self,
        tensor: &NativeTensor,
        allowed_mask: Option<&[u8]>,
        seed: u64,
        sequence: u64,
        position: u32,
    ) -> Result<LogitSelection> {
        self.select_logits(
            tensor,
            allowed_mask,
            Some((seed, sequence, position)),
            true,
            None,
        )
    }

    /// Temperature-one categorical selection with optional full-row SHA-256 digest and optional
    /// fused device-side nonfinite flag check.
    #[allow(clippy::too_many_arguments)]
    pub fn select_categorical_with_options(
        &self,
        tensor: &NativeTensor,
        allowed_mask: Option<&[u8]>,
        seed: u64,
        sequence: u64,
        position: u32,
        compute_digest: bool,
        extra_nonfinite: Option<&TrackedCudaSlice<u32>>,
    ) -> Result<LogitSelection> {
        self.select_logits(
            tensor,
            allowed_mask,
            Some((seed, sequence, position)),
            compute_digest,
            extra_nonfinite,
        )
    }

    fn select_logits(
        &self,
        tensor: &NativeTensor,
        allowed_mask: Option<&[u8]>,
        sampling: Option<(u64, u64, u32)>,
        compute_digest: bool,
        extra_nonfinite: Option<&TrackedCudaSlice<u32>>,
    ) -> Result<LogitSelection> {
        let law = if sampling.is_some() {
            "categorical"
        } else {
            "greedy"
        };
        if !tensor.shape.float32
            || tensor.shape.rows != 1
            || tensor.device != self.provider.device().ordinal()
        {
            return Err(failure(format!(
                "{law} selection requires this device's FP32 vocabulary row"
            )));
        }
        let vocabulary = dimension(tensor.shape.columns)?;
        if let Some(mask) = allowed_mask {
            let remainder = vocabulary % 8;
            if mask.len() != tensor.shape.columns.div_ceil(8)
                || (remainder != 0 && mask[mask.len() - 1] >> remainder != 0)
                || !mask.iter().any(|&byte| byte != 0)
            {
                return Err(failure(format!(
                    "{law} mask must contain in-range tokens at the exact vocabulary extent"
                )));
            }
        }
        let mask_pair = allowed_mask
            .map(|bytes| {
                let mut mask = self.workspace_buffer::<u8>(bytes.len())?;
                let upload = self.provider.htod_async_copy_into_tracked_on_stream(
                    &self.cuda_stream,
                    bytes,
                    &mut mask,
                )?;
                Ok::<_, XlogError>((mask, upload))
            })
            .transpose()?;
        let mask = mask_pair.as_ref().map(|(mask, _)| mask);
        let groups = tensor.shape.columns.div_ceil(256).min(1024);
        let partials = self.workspace_buffer::<u32>(groups * 5)?;
        let output = self.workspace_buffer::<u32>(5)?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder.read(tensor.storage.as_ref()).write(&partials);
        if let Some(mask) = mask {
            recorder.read(mask);
        }
        self.launch(
            recorder,
            "tensor_greedy_partial_f32",
            grid(groups)?,
            (
                tensor.pointer(),
                mask.map_or(0, |mask| mask.device_ptr_value()),
                partials.device_ptr_value(),
                vocabulary,
            ),
        )?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder.read(&partials).write(&output);
        if let Some(flag) = extra_nonfinite {
            recorder.read(flag);
        }
        self.launch(
            recorder,
            "tensor_greedy_reduce_f32",
            grid(1)?,
            (
                partials.device_ptr_value(),
                extra_nonfinite.map_or(0, |flag| flag.device_ptr_value()),
                output.device_ptr_value(),
                groups as u32,
            ),
        )?;
        let sampled = if let Some((seed, sequence, position)) = sampling {
            let samples = self.workspace_buffer::<u64>(groups * 2)?;
            let selected = self.workspace_buffer::<u32>(5)?;
            let mut recorder = LaunchRecorder::new_strict(self.stream);
            recorder
                .read(tensor.storage.as_ref())
                .read(&output)
                .write(&samples);
            if let Some(mask) = mask {
                recorder.read(mask);
            }
            self.launch(
                recorder,
                "tensor_categorical_partial_f32",
                grid(groups)?,
                (
                    tensor.pointer(),
                    mask.map_or(0, |mask| mask.device_ptr_value()),
                    output.device_ptr_value(),
                    samples.device_ptr_value(),
                    vocabulary,
                    seed,
                    sequence,
                    position,
                ),
            )?;
            let mut recorder = LaunchRecorder::new_strict(self.stream);
            recorder
                .read(tensor.storage.as_ref())
                .read(&output)
                .read(&samples)
                .write(&selected);
            self.launch(
                recorder,
                "tensor_categorical_reduce_f32",
                grid(1)?,
                (
                    tensor.pointer(),
                    output.device_ptr_value(),
                    samples.device_ptr_value(),
                    selected.device_ptr_value(),
                    groups as u32,
                ),
            )?;
            // Retain both allocations through the final result synchronization.
            Some((samples, selected))
        } else {
            None
        };
        let mut result = [0u32; 5];
        self.provider.dtoh_sync_copy_into_tracked_on_stream(
            &self.cuda_stream,
            sampled.as_ref().map_or(&output, |(_, selected)| selected),
            &mut result,
        )?;
        if let Some((_, mut upload)) = mask_pair {
            upload.resolve().map_err(failure)?;
        }
        if result[4] != 0 {
            return Err(failure(format!(
                "{law} selection requires a finite full-vocabulary row"
            )));
        }
        if result[0] >= vocabulary || result[2] >= vocabulary {
            return Err(failure(format!(
                "{law} selection produced no admissible token"
            )));
        }
        let logits_sha256 = if compute_digest {
            let mut bytes = vec![0u8; tensor.shape.columns * 4];
            self.read_tensor(tensor, 0, &mut bytes)?;
            Some(Sha256::digest(&bytes).into())
        } else {
            None
        };
        Ok(LogitSelection {
            raw_argmax: result[0],
            raw_score: f32::from_bits(result[1]),
            selected: result[2],
            selected_score: f32::from_bits(result[3]),
            logits_sha256,
        })
    }
}
