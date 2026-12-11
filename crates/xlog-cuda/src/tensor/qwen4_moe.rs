//! Native BF16/FP32 CUDA kernel wrappers for Qwen4 hybrid DeltaNet + QSA + Sparse MoE + PLE models.

use super::*;

fn grid_128(blocks: usize) -> Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (dimension(blocks)?, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    })
}

/// Device-resident FP32/BF16 linear-attention cache for one `(layer_idx, loop_pass)` slot.
pub struct Qwen4LinearAttnState {
    /// `[conv_state_len, conv_dim]` BF16 depthwise convolution history.
    pub conv_state: Option<NativeTensor>,
    /// `[num_v_heads * head_k_dim, head_v_dim]` FP32 recurrent DeltaNet state.
    pub recurrent_state: NativeTensor,
}

/// Device-resident QSA full-attention KV and compressed-key cache for one `(layer_idx, loop_pass)`.
pub struct Qwen4FullAttnState {
    /// Preallocated `[max_context, kv_heads * head_dim]` BF16 key cache.
    pub k_cache: NativeTensor,
    /// Preallocated `[max_context, kv_heads * head_dim]` BF16 value cache.
    pub v_cache: NativeTensor,
    /// Preallocated `[max_groups, index_head_dim]` BF16 compressed indexer key cache.
    pub compressed_k_cache: NativeTensor,
    /// `[compress_ratio, index_head_dim]` BF16 unfinished compression tail keys.
    pub tail_k: NativeTensor,
    /// `[3 * compress_ratio]` int32 unfinished compression tail 3D positions.
    pub tail_pos: TrackedCudaSlice<i32>,
    /// Number of valid tokens stored in `tail_k` (`0..compress_ratio`).
    pub tail_len: usize,
    /// Number of complete compressed groups stored in `compressed_k_cache`.
    pub num_compressed_groups: usize,
    /// Number of tokens currently stored in `k_cache` and `v_cache`.
    pub seq_len: usize,
}

/// Device-resident PLE dilated convolution history for one `(layer_idx, loop_pass)` slot.
pub struct Qwen4PleState {
    /// Previous `ngram_size - 1` token IDs (padded with `eos_token_id` initially).
    pub prev_token_ids: Vec<u32>,
    /// `[short_conv_state_len, hc_count * hidden_size]` BF16 dilated conv history.
    pub short_conv_state: Option<NativeTensor>,
}

/// Output of the sparse MoE top-k router on GPU (copied to host for deterministic expert grouping).
pub struct Qwen4RouterSelection {
    pub topk_indices: Vec<u32>,
    pub topk_weights: Vec<f32>,
}

impl TensorExecutor {
    /// CUDA device ordinal owned by this executor.
    pub fn device_ordinal(&self) -> usize {
        self.provider.device().ordinal()
    }

    pub(super) fn launch_qwen4<P>(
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
            .get_func("xlog_qwen4_moe", name)
            .ok_or_else(|| failure(format!("missing Qwen4 kernel {name}")))?;
        let runtime = self
            .provider
            .memory()
            .runtime()
            .ok_or_else(|| failure("missing runtime"))?;
        // SAFETY: callers validate extents and register every device buffer in `recorder`.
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

    /// Allocate a zero-initialized BF16 tensor of shape `[rows, columns]`.
    pub fn allocate_zero_bf16(&self, rows: usize, columns: usize) -> Result<NativeTensor> {
        let out = self.allocate_tensor(TensorValueShape {
            rows,
            columns,
            float32: false,
        })?;
        self.qwen4_zero_bf16(&out)?;
        Ok(out)
    }

    /// Allocate a zero-initialized FP32 tensor of shape `[rows, columns]`.
    pub fn allocate_zero_f32(&self, rows: usize, columns: usize) -> Result<NativeTensor> {
        let out = self.allocate_tensor(TensorValueShape {
            rows,
            columns,
            float32: true,
        })?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder.write(out.storage.as_ref());
        self.launch(
            recorder,
            "tensor_fill_f32",
            grid(out.elements().div_ceil(256))?,
            (out.pointer(), out.elements() as u64),
        )?;
        Ok(out)
    }

    /// Zero-fill an existing BF16 tensor in place.
    pub fn qwen4_zero_bf16(&self, output: &NativeTensor) -> Result<()> {
        if output.shape.float32 {
            return Err(failure("qwen4_zero_bf16 requires BF16 tensor"));
        }
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder.write(output.storage.as_ref());
        self.launch_qwen4(
            recorder,
            "qwen4_zero_bf16",
            grid(output.elements().div_ceil(256))?,
            (output.pointer(), output.elements() as u64),
        )
    }

    /// Upload BF16 raw bytes as a `[rows, columns]` BF16 `NativeTensor`.
    pub fn upload_bf16_matrix(
        &self,
        rows: usize,
        columns: usize,
        bytes: &[u8],
    ) -> Result<NativeTensor> {
        let expected = rows
            .checked_mul(columns)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| failure("BF16 upload byte count overflow"))?;
        if bytes.len() != expected {
            return Err(failure(format!(
                "BF16 upload length {} differs from expected {expected}",
                bytes.len()
            )));
        }
        let mut tensor = self.allocate_parameter(rows, columns)?;
        self.write_tensor(&mut tensor, 0, bytes)?;
        Ok(tensor)
    }

    /// Upload BF16 raw bytes as a `[rows, columns]` BF16 `NativeTensor` asynchronously on `self.cuda_stream`.
    pub fn upload_bf16_matrix_async(
        &self,
        rows: usize,
        columns: usize,
        bytes: &[u8],
    ) -> Result<(NativeTensor, RetainedHostUpload)> {
        let expected = rows
            .checked_mul(columns)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| failure("BF16 upload byte count overflow"))?;
        if bytes.len() != expected {
            return Err(failure(format!(
                "BF16 upload length {} differs from expected {expected}",
                bytes.len()
            )));
        }
        let mut tensor = self.allocate_parameter(rows, columns)?;
        let storage = Arc::get_mut(&mut tensor.storage)
            .ok_or_else(|| failure("cannot overwrite a shared tensor allocation"))?;
        let upload = self.provider.htod_async_copy_into_tracked_on_stream(
            &self.cuda_stream,
            bytes,
            storage,
        )?;
        Ok((tensor, RetainedHostUpload::from_bytes(upload)))
    }

    /// Upload an `i32` slice onto this executor's device on `self.cuda_stream`.
    pub fn upload_i32_slice(&self, values: &[i32]) -> Result<TrackedCudaSlice<i32>> {
        let mut buf = self.workspace_buffer::<i32>(values.len())?;
        self.provider
            .htod_sync_copy_into_tracked_on_stream(&self.cuda_stream, values, &mut buf)?;
        Ok(buf)
    }

    /// Upload an `i32` slice asynchronously on `self.cuda_stream`.
    pub fn upload_i32_slice_async(
        &self,
        values: &[i32],
    ) -> Result<(TrackedCudaSlice<i32>, RetainedHostUpload)> {
        let mut buf = self.workspace_buffer::<i32>(values.len())?;
        let upload = self.provider.htod_async_copy_into_tracked_on_stream(
            &self.cuda_stream,
            values,
            &mut buf,
        )?;
        Ok((buf, RetainedHostUpload::from_i32(upload)))
    }

    /// Allocate a zero-filled `i32` buffer on this executor's device.
    pub fn allocate_zero_i32(&self, len: usize) -> Result<TrackedCudaSlice<i32>> {
        let zeros = vec![0i32; len];
        self.upload_i32_slice(&zeros)
    }

    /// Allocate a 1-element zero-initialized `u32` flag asynchronously on `self.cuda_stream`.
    pub fn allocate_zero_u32_flag(&self) -> Result<TrackedCudaSlice<u32>> {
        let mut buf = self.workspace_buffer::<u32>(1)?;
        self.provider
            .memset_u32_async_on_stream(&self.cuda_stream, &mut buf, 0)?;
        Ok(buf)
    }

    /// Upload a `u64` slice onto this executor's device on `self.cuda_stream`.
    pub fn upload_u64_slice(&self, values: &[u64]) -> Result<TrackedCudaSlice<u64>> {
        let mut buf = self.workspace_buffer::<u64>(values.len())?;
        self.provider
            .htod_sync_copy_into_tracked_on_stream(&self.cuda_stream, values, &mut buf)?;
        Ok(buf)
    }

    /// Upload a `u64` slice asynchronously on `self.cuda_stream`.
    pub fn upload_u64_slice_async(
        &self,
        values: &[u64],
    ) -> Result<(TrackedCudaSlice<u64>, RetainedHostUpload)> {
        let mut buf = self.workspace_buffer::<u64>(values.len())?;
        let upload = self.provider.htod_async_copy_into_tracked_on_stream(
            &self.cuda_stream,
            values,
            &mut buf,
        )?;
        Ok((buf, RetainedHostUpload::from_u64(upload)))
    }

    /// BF16 embedding lookup: `weight[token_ids]` -> `[token_ids.len(), hidden_size]` BF16,
    /// using an asynchronous H2D token upload on `self.cuda_stream`.
    pub fn qwen4_embedding_bf16_async(
        &self,
        weight: &NativeTensor,
        token_ids: &[u32],
    ) -> Result<(NativeTensor, RetainedHostUpload)> {
        if weight.shape.float32 || token_ids.is_empty() {
            return Err(failure(
                "embedding lookup requires BF16 weight and nonempty tokens",
            ));
        }
        let vocab = weight.shape.rows;
        if token_ids.iter().any(|&id| id as usize >= vocab) {
            return Err(failure("token ID out of vocabulary range"));
        }
        let mut tokens = self.workspace_buffer::<u32>(token_ids.len())?;
        let upload = self.provider.htod_async_copy_into_tracked_on_stream(
            &self.cuda_stream,
            token_ids,
            &mut tokens,
        )?;
        let out = self.allocate_parameter(token_ids.len(), weight.shape.columns)?;
        let mut recorder = self.recorder(&[weight], &out);
        recorder.read(&tokens);
        self.launch(
            recorder,
            "tensor_embedding_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                tokens.device_ptr_value(),
                weight.pointer(),
                out.pointer(),
                out.elements() as u64,
                weight.shape.columns as u32,
            ),
        )?;
        Ok((out, RetainedHostUpload::from_u32(upload)))
    }

    /// BF16 embedding lookup: `weight[token_ids]` -> `[token_ids.len(), hidden_size]` BF16.
    pub fn qwen4_embedding_bf16(
        &self,
        weight: &NativeTensor,
        token_ids: &[u32],
    ) -> Result<NativeTensor> {
        let (out, mut upload) = self.qwen4_embedding_bf16_async(weight, token_ids)?;
        upload.resolve()?;
        Ok(out)
    }

    /// Dense BF16 linear projection `input @ weight^T` (`[rows, in_dim] x [out_dim, in_dim]`).
    pub fn qwen4_linear_bf16(
        &self,
        input: &NativeTensor,
        weight: &NativeTensor,
    ) -> Result<NativeTensor> {
        if input.shape.float32
            || weight.shape.float32
            || input.shape.columns != weight.shape.columns
        {
            return Err(failure("BF16 linear shape or dtype mismatch"));
        }
        let out = self.allocate_parameter(input.shape.rows, weight.shape.rows)?;
        self.gemm(
            weight,
            input,
            &out,
            true,
            false,
            weight.shape.rows,
            input.shape.rows,
            input.shape.columns,
            1,
        )?;
        Ok(out)
    }

    /// BF16 linear projection against one expert slice of a packed 3D tensor
    /// `[num_experts * out_dim, in_dim]` without copying expert weights.
    pub fn qwen4_linear_bf16_slice(
        &self,
        input: &NativeTensor,
        packed_weight: &NativeTensor,
        expert_idx: usize,
        out_dim: usize,
    ) -> Result<NativeTensor> {
        if input.shape.float32
            || packed_weight.shape.float32
            || input.shape.columns != packed_weight.shape.columns
        {
            return Err(failure("BF16 expert linear shape or dtype mismatch"));
        }
        let in_dim = input.shape.columns;
        let row_start = expert_idx
            .checked_mul(out_dim)
            .ok_or_else(|| failure("expert slice row offset overflow"))?;
        let row_end = row_start
            .checked_add(out_dim)
            .ok_or_else(|| failure("expert slice row end overflow"))?;
        if row_end > packed_weight.shape.rows {
            return Err(failure("expert index exceeds packed expert tensor rows"));
        }
        let byte_offset = row_start
            .checked_mul(in_dim)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| failure("expert slice byte offset overflow"))?;
        let out = self.allocate_parameter(input.shape.rows, out_dim)?;
        let (m, n, k) = (
            dimension(out_dim)? as i32,
            dimension(input.shape.rows)? as i32,
            dimension(in_dim)? as i32,
        );
        let state = self
            .blas
            .lock()
            .map_err(|_| failure("cuBLAS ownership lock poisoned"))?;
        let mut recorder = self.recorder(&[packed_weight, input], &out);
        recorder.write(&state.workspace);
        let runtime = self
            .provider
            .memory()
            .runtime()
            .ok_or_else(|| failure("missing runtime"))?;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let a_ptr = packed_weight.pointer() + byte_offset as u64;
        // SAFETY: row_end <= packed_weight.shape.rows validated above; packed_weight, input, out,
        // and cuBLAS workspace are all registered in `recorder` on this stream.
        unsafe {
            recorder.enqueue(runtime, |enqueue| {
                enqueue
                    .stream()
                    .context()
                    .bind_to_thread()
                    .map_err(failure)?;
                blas_result::gemm_strided_batched_ex(
                    *state.handle.handle(),
                    blas_sys::cublasOperation_t::CUBLAS_OP_T,
                    blas_sys::cublasOperation_t::CUBLAS_OP_N,
                    m,
                    n,
                    k,
                    (&alpha as *const f32).cast(),
                    a_ptr as usize as *const c_void,
                    blas_sys::cudaDataType::CUDA_R_16BF,
                    k,
                    i64::from(m) * i64::from(k),
                    input.pointer() as usize as *const c_void,
                    blas_sys::cudaDataType::CUDA_R_16BF,
                    k,
                    i64::from(k) * i64::from(n),
                    (&beta as *const f32).cast(),
                    out.pointer() as usize as *mut c_void,
                    blas_sys::cudaDataType::CUDA_R_16BF,
                    m,
                    i64::from(m) * i64::from(n),
                    1,
                    blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
                .map_err(failure)
            })
        }
        .map_err(enqueue_error)?
        .commit()
        .map_err(failure)?;
        Ok(out)
    }

    /// Elementwise BF16 addition `left + right`.
    pub fn qwen4_add_bf16(
        &self,
        left: &NativeTensor,
        right: &NativeTensor,
    ) -> Result<NativeTensor> {
        if left.shape != right.shape || left.shape.float32 {
            return Err(failure("qwen4_add_bf16 requires matching BF16 shapes"));
        }
        let out = self.allocate_parameter(left.shape.rows, left.shape.columns)?;
        self.launch(
            self.recorder(&[left, right], &out),
            "tensor_add_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                left.pointer(),
                right.pointer(),
                out.pointer(),
                out.elements() as u64,
            ),
        )?;
        Ok(out)
    }

    /// Extract one row from a BF16 matrix as `[1, columns]` BF16.
    pub fn qwen4_select_row_bf16(
        &self,
        input: &NativeTensor,
        position: usize,
    ) -> Result<NativeTensor> {
        if input.shape.float32 || position >= input.shape.rows {
            return Err(failure("qwen4_select_row_bf16 position out of range"));
        }
        if input.shape.rows == 1 && position == 0 {
            return Ok(input.clone());
        }
        let out = self.allocate_parameter(1, input.shape.columns)?;
        self.launch(
            self.recorder(&[input], &out),
            "tensor_prediction_row_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                input.pointer(),
                out.pointer(),
                input.shape.columns as u32,
                position as u32,
            ),
        )?;
        Ok(out)
    }

    /// Cast a BF16 tensor to FP32 with identical shape.
    pub fn qwen4_bf16_to_f32(&self, input: &NativeTensor) -> Result<NativeTensor> {
        if input.shape.float32 {
            return Err(failure("qwen4_bf16_to_f32 expects BF16 input"));
        }
        let out = self.allocate_tensor(TensorValueShape {
            rows: input.shape.rows,
            columns: input.shape.columns,
            float32: true,
        })?;
        self.launch(
            self.recorder(&[input], &out),
            "tensor_bf16_to_f32",
            grid(out.elements().div_ceil(256))?,
            (input.pointer(), out.pointer(), out.elements() as u64),
        )?;
        Ok(out)
    }

    /// Cast a BF16 tensor to FP32 and record any nonfinite value into `nonfinite_flag` (0 syncs).
    pub fn qwen4_bf16_to_f32_flagged(
        &self,
        input: &NativeTensor,
        nonfinite_flag: &TrackedCudaSlice<u32>,
    ) -> Result<NativeTensor> {
        if input.shape.float32 {
            return Err(failure("qwen4_bf16_to_f32_flagged expects BF16 input"));
        }
        let out = self.allocate_tensor(TensorValueShape {
            rows: input.shape.rows,
            columns: input.shape.columns,
            float32: true,
        })?;
        let mut recorder = self.recorder(&[input], &out);
        recorder.read_write(nonfinite_flag);
        self.launch(
            recorder,
            "tensor_bf16_to_f32_flag_nonfinite",
            grid(out.elements().div_ceil(256))?,
            (
                input.pointer(),
                out.pointer(),
                nonfinite_flag.device_ptr_value(),
                out.elements() as u64,
            ),
        )?;
        Ok(out)
    }

    /// Verify all FP32 values in `tensor` are finite, failing closed otherwise.
    pub fn check_f32_finite(&self, tensor: &NativeTensor, role: &str) -> Result<()> {
        self.require_finite(tensor, role)
    }

    /// `Qwen4MoeTextRMSNorm`: optional per-group norm with `(1.0 + weight)` scaling.
    pub fn qwen4_rms_norm_one_plus_bf16(
        &self,
        input: &NativeTensor,
        weight: &NativeTensor,
        group_size: usize,
        epsilon: f32,
    ) -> Result<NativeTensor> {
        let width = weight.elements();
        if input.shape.float32
            || weight.shape.float32
            || input.elements() % width != 0
            || group_size == 0
            || width % group_size != 0
        {
            return Err(failure(
                "qwen4_rms_norm_one_plus_bf16 invalid width or group_size",
            ));
        }
        let logical_rows = input.elements() / width;
        let num_groups = width / group_size;
        let out = self.allocate_parameter(input.shape.rows, input.shape.columns)?;
        self.launch_qwen4(
            self.recorder(&[input, weight], &out),
            "qwen4_rms_norm_one_plus_bf16",
            grid(logical_rows * num_groups)?,
            (
                input.pointer(),
                weight.pointer(),
                out.pointer(),
                width as u32,
                group_size as u32,
                epsilon,
            ),
        )?;
        Ok(out)
    }

    /// `Qwen4MoeTextRMSNormGated`: `weight * rms_norm(x) * act(gate)` (`use_sigmoid`: true = sigmoid, false = silu).
    pub fn qwen4_rms_norm_gated_bf16(
        &self,
        input: &NativeTensor,
        gate: &NativeTensor,
        weight: &NativeTensor,
        epsilon: f32,
        use_sigmoid: bool,
    ) -> Result<NativeTensor> {
        let width = weight.elements();
        if input.shape != gate.shape
            || input.shape.float32
            || weight.shape.float32
            || input.elements() % width != 0
        {
            return Err(failure("qwen4_rms_norm_gated_bf16 shape mismatch"));
        }
        let logical_rows = input.elements() / width;
        let out = self.allocate_parameter(input.shape.rows, input.shape.columns)?;
        self.launch_qwen4(
            self.recorder(&[input, gate, weight], &out),
            "qwen4_rms_norm_gated_bf16",
            grid(logical_rows)?,
            (
                input.pointer(),
                gate.pointer(),
                weight.pointer(),
                out.pointer(),
                width as u32,
                epsilon,
                u32::from(!use_sigmoid),
            ),
        )?;
        Ok(out)
    }

    /// Broadcast `[seq_len, hidden_size]` into `[seq_len, hc_count * hidden_size]`.
    pub fn qwen4_repeat_streams_bf16(
        &self,
        input: &NativeTensor,
        hc_count: usize,
    ) -> Result<NativeTensor> {
        let seq_len = input.shape.rows;
        let hidden = input.shape.columns;
        let out = self.allocate_parameter(seq_len, hc_count * hidden)?;
        self.launch_qwen4(
            self.recorder(&[input], &out),
            "qwen4_repeat_streams_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                input.pointer(),
                out.pointer(),
                seq_len as u32,
                hidden as u32,
                hc_count as u32,
            ),
        )?;
        Ok(out)
    }

    /// `F.silu(input / hc_count)`.
    pub fn qwen4_hc_silu_scale_bf16(
        &self,
        input: &NativeTensor,
        hc_count: usize,
    ) -> Result<NativeTensor> {
        let out = self.allocate_parameter(input.shape.rows, input.shape.columns)?;
        self.launch_qwen4(
            self.recorder(&[input], &out),
            "qwen4_hc_silu_scale_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                input.pointer(),
                out.pointer(),
                out.elements() as u64,
                1.0f32 / hc_count as f32,
            ),
        )?;
        Ok(out)
    }

    /// `mean_s(sigmoid(mix_logits[t, s, c]) * normed[t, s, c])` -> `[seq_len, hidden_size]`.
    pub fn qwen4_hc_mix_streams_bf16(
        &self,
        normed: &NativeTensor,
        mix_logits: &NativeTensor,
        hidden_size: usize,
        hc_count: usize,
    ) -> Result<NativeTensor> {
        if normed.shape != mix_logits.shape || normed.shape.columns != hc_count * hidden_size {
            return Err(failure("qwen4_hc_mix_streams_bf16 shape mismatch"));
        }
        let seq_len = normed.shape.rows;
        let out = self.allocate_parameter(seq_len, hidden_size)?;
        self.launch_qwen4(
            self.recorder(&[normed, mix_logits], &out),
            "qwen4_hc_mix_streams_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                normed.pointer(),
                mix_logits.pointer(),
                out.pointer(),
                seq_len as u32,
                hidden_size as u32,
                hc_count as u32,
            ),
        )?;
        Ok(out)
    }

    /// `hyper_input + (block_out.unsqueeze(-2) * (2 * sigmoid(inject_logits / hc_count)).unsqueeze(-1)).flatten(-2)`.
    pub fn qwen4_hc_inject_add_bf16(
        &self,
        hyper_input: &NativeTensor,
        block_out: &NativeTensor,
        inject_logits: &NativeTensor,
        hc_count: usize,
    ) -> Result<NativeTensor> {
        let seq_len = block_out.shape.rows;
        let hidden = block_out.shape.columns;
        if hyper_input.shape.rows != seq_len
            || hyper_input.shape.columns != hc_count * hidden
            || inject_logits.shape.rows != seq_len
            || inject_logits.shape.columns != hc_count
        {
            return Err(failure("qwen4_hc_inject_add_bf16 shape mismatch"));
        }
        let out = self.allocate_parameter(seq_len, hc_count * hidden)?;
        self.launch_qwen4(
            self.recorder(&[hyper_input, block_out, inject_logits], &out),
            "qwen4_hc_inject_add_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                hyper_input.pointer(),
                block_out.pointer(),
                inject_logits.pointer(),
                out.pointer(),
                seq_len as u32,
                hidden as u32,
                hc_count as u32,
            ),
        )?;
        Ok(out)
    }

    /// Gather device-resident sharded PLE n-gram rows using pre-uploaded device `row_ids` and `shard_ptrs`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_ple_gather_device_preloaded_bf16(
        &self,
        row_ids_dev: &TrackedCudaSlice<u64>,
        row_ids_offset: usize,
        shards: &[NativeTensor],
        shard_ptrs_dev: &TrackedCudaSlice<u64>,
        seq_len: usize,
        ngram_heads: usize,
        head_dim: usize,
        shard_rows: u64,
    ) -> Result<NativeTensor> {
        let required_ids = seq_len
            .checked_mul(ngram_heads)
            .ok_or_else(|| failure("qwen4_ple_gather_device_preloaded_bf16 length overflow"))?;
        if row_ids_offset
            .checked_add(required_ids)
            .is_none_or(|end| end > row_ids_dev.len())
            || shards.is_empty()
            || shard_ptrs_dev.len() != shards.len()
            || shard_rows == 0
        {
            return Err(failure(
                "qwen4_ple_gather_device_preloaded_bf16 invalid arguments",
            ));
        }
        let out = self.allocate_parameter(seq_len, ngram_heads * head_dim)?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder.read(row_ids_dev).read(shard_ptrs_dev);
        for shard in shards {
            recorder.read(shard.storage.as_ref());
        }
        recorder.write(out.storage.as_ref());
        let row_ids_ptr = row_ids_dev
            .device_ptr_value()
            .checked_add((row_ids_offset as u64) * 8)
            .ok_or_else(|| failure("PLE row_ids pointer offset overflow"))?;
        self.launch_qwen4(
            recorder,
            "qwen4_ple_gather_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                row_ids_ptr,
                shard_ptrs_dev.device_ptr_value(),
                out.pointer(),
                seq_len as u32,
                ngram_heads as u32,
                head_dim as u32,
                shard_rows,
                shards.len() as u32,
            ),
        )?;
        Ok(out)
    }

    /// Gather device-resident sharded PLE n-gram rows into `[seq_len, ngram_heads * head_dim]` BF16.
    pub fn qwen4_ple_gather_device_bf16(
        &self,
        row_ids: &[u64],
        shards: &[NativeTensor],
        seq_len: usize,
        ngram_heads: usize,
        head_dim: usize,
        shard_rows: u64,
    ) -> Result<NativeTensor> {
        let row_ids_dev = self.upload_u64_slice(row_ids)?;
        let shard_ptrs: Vec<u64> = shards.iter().map(NativeTensor::pointer).collect();
        let shard_ptrs_dev = self.upload_u64_slice(&shard_ptrs)?;
        self.qwen4_ple_gather_device_preloaded_bf16(
            &row_ids_dev,
            0,
            shards,
            &shard_ptrs_dev,
            seq_len,
            ngram_heads,
            head_dim,
            shard_rows,
        )
    }

    /// PLE signed-sqrt stream gate: `sigmoid(sqrt(max(|dot|, 1e-6)) * sign(dot)) * value`.
    pub fn qwen4_ple_gate_bf16(
        &self,
        key_normed: &NativeTensor,
        query_normed: &NativeTensor,
        value: &NativeTensor,
        hc_count: usize,
    ) -> Result<NativeTensor> {
        let seq_len = value.shape.rows;
        let hidden = value.shape.columns;
        if key_normed.shape != query_normed.shape
            || key_normed.shape.rows != seq_len
            || key_normed.shape.columns != hc_count * hidden
        {
            return Err(failure("qwen4_ple_gate_bf16 shape mismatch"));
        }
        let out = self.allocate_parameter(seq_len, hc_count * hidden)?;
        self.launch_qwen4(
            self.recorder(&[key_normed, query_normed, value], &out),
            "qwen4_ple_gate_bf16",
            grid(seq_len * hc_count)?,
            (
                key_normed.pointer(),
                query_normed.pointer(),
                value.pointer(),
                out.pointer(),
                seq_len as u32,
                hidden as u32,
                hc_count as u32,
            ),
        )?;
        Ok(out)
    }

    /// Causal depthwise conv1d + SiLU with optional dilation and rolling history state.
    /// Returns `(output [seq_len, channels], new_conv_state [state_len, channels])`.
    pub fn qwen4_causal_conv1d_silu_bf16(
        &self,
        input: &NativeTensor,
        conv_state_in: Option<&NativeTensor>,
        weight: &NativeTensor,
        kernel_size: usize,
        dilation: usize,
        state_len: usize,
    ) -> Result<(NativeTensor, Option<NativeTensor>)> {
        let seq_len = input.shape.rows;
        let channels = input.shape.columns;
        if weight.elements() != channels * kernel_size {
            return Err(failure(
                "qwen4_causal_conv1d_silu_bf16 weight size mismatch",
            ));
        }
        let out = self.allocate_parameter(seq_len, channels)?;
        let mut recorder = self.recorder(&[input, weight], &out);
        let state_in_ptr = if let Some(st) = conv_state_in {
            if st.shape.rows != state_len || st.shape.columns != channels {
                return Err(failure("conv_state_in shape mismatch"));
            }
            recorder.read(st.storage.as_ref());
            st.pointer()
        } else {
            0u64
        };
        self.launch_qwen4(
            recorder,
            "qwen4_causal_conv1d_silu_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                input.pointer(),
                state_in_ptr,
                weight.pointer(),
                out.pointer(),
                seq_len as u32,
                channels as u32,
                kernel_size as u32,
                dilation as u32,
                state_len as u32,
            ),
        )?;

        let new_state = if state_len > 0 {
            let st_out = self.allocate_parameter(state_len, channels)?;
            let mut st_rec = self.recorder(&[input], &st_out);
            if let Some(st) = conv_state_in {
                st_rec.read(st.storage.as_ref());
            }
            self.launch_qwen4(
                st_rec,
                "qwen4_update_conv_state_bf16",
                grid(st_out.elements().div_ceil(256))?,
                (
                    state_in_ptr,
                    input.pointer(),
                    st_out.pointer(),
                    seq_len as u32,
                    channels as u32,
                    state_len as u32,
                ),
            )?;
            Some(st_out)
        } else {
            None
        };
        Ok((out, new_state))
    }

    /// Compute FP32 `g = -exp(A_log) * softplus(a + dt_bias)` and `beta = sigmoid(b)`.
    pub fn qwen4_deltanet_prep_decay_beta_f32(
        &self,
        a_in: &NativeTensor,
        b_in: &NativeTensor,
        a_log: &NativeTensor,
        dt_bias: &NativeTensor,
    ) -> Result<(NativeTensor, NativeTensor)> {
        let seq_len = a_in.shape.rows;
        let num_v_heads = a_in.shape.columns;
        if b_in.shape != a_in.shape
            || a_log.elements() != num_v_heads
            || dt_bias.elements() != num_v_heads
        {
            return Err(failure("qwen4_deltanet_prep_decay_beta_f32 shape mismatch"));
        }
        let g_out = self.allocate_tensor(TensorValueShape {
            rows: seq_len,
            columns: num_v_heads,
            float32: true,
        })?;
        let beta_out = self.allocate_tensor(TensorValueShape {
            rows: seq_len,
            columns: num_v_heads,
            float32: true,
        })?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(a_in.storage.as_ref())
            .read(b_in.storage.as_ref())
            .read(a_log.storage.as_ref())
            .read(dt_bias.storage.as_ref())
            .write(g_out.storage.as_ref())
            .write(beta_out.storage.as_ref());
        self.launch_qwen4(
            recorder,
            "qwen4_deltanet_prep_decay_beta_f32",
            grid(g_out.elements().div_ceil(256))?,
            (
                a_in.pointer(),
                b_in.pointer(),
                a_log.pointer(),
                dt_bias.pointer(),
                g_out.pointer(),
                beta_out.pointer(),
                seq_len as u32,
                num_v_heads as u32,
            ),
        )?;
        Ok((g_out, beta_out))
    }

    /// Exact FP32 recurrent Gated DeltaNet scan (updates `state_inout` in place).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_deltanet_recurrent_bf16(
        &self,
        mixed_qkv: &NativeTensor,
        g_decay: &NativeTensor,
        beta: &NativeTensor,
        state_inout: &NativeTensor,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
    ) -> Result<NativeTensor> {
        let seq_len = mixed_qkv.shape.rows;
        if head_k_dim == 0
            || head_k_dim > 128
            || num_k_heads == 0
            || num_v_heads % num_k_heads != 0
            || !state_inout.shape.float32
            || state_inout.shape.rows != num_v_heads * head_k_dim
            || state_inout.shape.columns != head_v_dim
        {
            return Err(failure(
                "qwen4_deltanet_recurrent_bf16 invalid geometry or state shape",
            ));
        }
        let out = self.allocate_parameter(seq_len, num_v_heads * head_v_dim)?;
        let tiles_per_head = head_v_dim.div_ceil(16);
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(mixed_qkv.storage.as_ref())
            .read(g_decay.storage.as_ref())
            .read(beta.storage.as_ref())
            .read_write(state_inout.storage.as_ref())
            .write(out.storage.as_ref());
        self.launch_qwen4(
            recorder,
            "qwen4_deltanet_recurrent_bf16",
            grid_128(num_v_heads * tiles_per_head)?,
            (
                mixed_qkv.pointer(),
                g_decay.pointer(),
                beta.pointer(),
                state_inout.pointer(),
                out.pointer(),
                seq_len as u32,
                num_k_heads as u32,
                num_v_heads as u32,
                head_k_dim as u32,
                head_v_dim as u32,
            ),
        )?;
        Ok(out)
    }

    /// Split `[seq_len, heads, 2 * head_dim]` into `(q, gate)` of `[seq_len, heads * head_dim]`.
    pub fn qwen4_split_q_gate_bf16(
        &self,
        q_gate: &NativeTensor,
        heads: usize,
        head_dim: usize,
    ) -> Result<(NativeTensor, NativeTensor)> {
        let seq_len = q_gate.shape.rows;
        if q_gate.shape.columns != heads * head_dim * 2 {
            return Err(failure("qwen4_split_q_gate_bf16 width mismatch"));
        }
        let q_out = self.allocate_parameter(seq_len, heads * head_dim)?;
        let gate_out = self.allocate_parameter(seq_len, heads * head_dim)?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(q_gate.storage.as_ref())
            .write(q_out.storage.as_ref())
            .write(gate_out.storage.as_ref());
        self.launch_qwen4(
            recorder,
            "qwen4_split_q_gate_bf16",
            grid(q_out.elements().div_ceil(256))?,
            (
                q_gate.pointer(),
                q_out.pointer(),
                gate_out.pointer(),
                seq_len as u32,
                heads as u32,
                head_dim as u32,
            ),
        )?;
        Ok((q_out, gate_out))
    }

    /// Split `[seq_len, first_width + second_width]` along the last dimension.
    /// Uses zero-copy subslice views when `seq_len == 1`.
    pub fn qwen4_split_last_dim_bf16(
        &self,
        input: &NativeTensor,
        first_width: usize,
        second_width: usize,
    ) -> Result<(NativeTensor, NativeTensor)> {
        let seq_len = input.shape.rows;
        if input.shape.columns != first_width + second_width {
            return Err(failure("qwen4_split_last_dim_bf16 width mismatch"));
        }
        if seq_len == 1 {
            return Ok((
                input.slice_row0_columns(0, first_width)?,
                input.slice_row0_columns(first_width, second_width)?,
            ));
        }
        let first = self.allocate_parameter(seq_len, first_width)?;
        let second = self.allocate_parameter(seq_len, second_width)?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(input.storage.as_ref())
            .write(first.storage.as_ref())
            .write(second.storage.as_ref());
        self.launch_qwen4(
            recorder,
            "qwen4_split_last_dim_bf16",
            grid(input.elements().div_ceil(256))?,
            (
                input.pointer(),
                first.pointer(),
                second.pointer(),
                seq_len as u32,
                first_width as u32,
                second_width as u32,
            ),
        )?;
        Ok((first, second))
    }

    /// Split `[seq_len, w0 + w1 + w2 + w3]` along the last dimension into four
    /// contiguous BF16 outputs. Uses zero-copy subslice views when `seq_len == 1`.
    pub fn qwen4_split4_last_dim_bf16(
        &self,
        input: &NativeTensor,
        w0: usize,
        w1: usize,
        w2: usize,
        w3: usize,
    ) -> Result<(NativeTensor, NativeTensor, NativeTensor, NativeTensor)> {
        let seq_len = input.shape.rows;
        let total = w0
            .checked_add(w1)
            .and_then(|v| v.checked_add(w2))
            .and_then(|v| v.checked_add(w3))
            .ok_or_else(|| failure("qwen4_split4_last_dim_bf16 width overflow"))?;
        if input.shape.columns != total {
            return Err(failure("qwen4_split4_last_dim_bf16 width mismatch"));
        }
        if seq_len == 1 {
            return Ok((
                input.slice_row0_columns(0, w0)?,
                input.slice_row0_columns(w0, w1)?,
                input.slice_row0_columns(w0 + w1, w2)?,
                input.slice_row0_columns(w0 + w1 + w2, w3)?,
            ));
        }
        let out0 = self.allocate_parameter(seq_len, w0)?;
        let out1 = self.allocate_parameter(seq_len, w1)?;
        let out2 = self.allocate_parameter(seq_len, w2)?;
        let out3 = self.allocate_parameter(seq_len, w3)?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(input.storage.as_ref())
            .write(out0.storage.as_ref())
            .write(out1.storage.as_ref())
            .write(out2.storage.as_ref())
            .write(out3.storage.as_ref());
        self.launch_qwen4(
            recorder,
            "qwen4_split4_last_dim_bf16",
            grid(input.elements().div_ceil(256))?,
            (
                input.pointer(),
                out0.pointer(),
                out1.pointer(),
                out2.pointer(),
                out3.pointer(),
                seq_len as u32,
                w0 as u32,
                w1 as u32,
                w2 as u32,
                w3 as u32,
            ),
        )?;
        Ok((out0, out1, out2, out3))
    }

    /// Partial interleaved 3D M-RoPE on `[seq_len, heads * head_dim]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_partial_mrope_bf16(
        &self,
        input: &NativeTensor,
        pos_ids_3xs: &TrackedCudaSlice<i32>,
        heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        mrope_section: [usize; 3],
        theta: f32,
    ) -> Result<NativeTensor> {
        let seq_len = input.shape.rows;
        if input.shape.columns != heads * head_dim || rotary_dim > head_dim || rotary_dim % 2 != 0 {
            return Err(failure("qwen4_partial_mrope_bf16 invalid geometry"));
        }
        let out = self.allocate_parameter(seq_len, heads * head_dim)?;
        let mut recorder = self.recorder(&[input], &out);
        recorder.read(pos_ids_3xs);
        self.launch_qwen4(
            recorder,
            "qwen4_partial_mrope_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                input.pointer(),
                pos_ids_3xs.device_ptr_value(),
                out.pointer(),
                seq_len as u32,
                heads as u32,
                head_dim as u32,
                rotary_dim as u32,
                mrope_section[1] as u32,
                mrope_section[2] as u32,
                theta,
            ),
        )?;
        Ok(out)
    }

    /// Append `[seq_len, width]` BF16 rows into a preallocated cache starting at row `past_len`.
    pub fn qwen4_append_kv_cache_bf16(
        &self,
        src: &NativeTensor,
        dst_cache: &NativeTensor,
        past_len: usize,
    ) -> Result<()> {
        let seq_len = src.shape.rows;
        let width = src.shape.columns;
        if dst_cache.shape.columns != width || past_len + seq_len > dst_cache.shape.rows {
            return Err(failure("KV cache capacity exceeded"));
        }
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(src.storage.as_ref())
            .read_write(dst_cache.storage.as_ref());
        self.launch_qwen4(
            recorder,
            "qwen4_append_kv_cache_bf16",
            grid(src.elements().div_ceil(256))?,
            (
                src.pointer(),
                dst_cache.pointer(),
                past_len as u32,
                seq_len as u32,
                width as u32,
            ),
        )
    }

    /// Compress QSA indexer keys into complete groups of size `compress_ratio`, updating tail state.
    /// Returns `(Option<(compressed_k_raw, group_pos_3xg)>, new_tail_k, new_tail_pos, new_tail_len)`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_compress_groups_bf16(
        &self,
        k_in: &NativeTensor,
        pos_ids_3xs: &TrackedCudaSlice<i32>,
        tail_k_in: &NativeTensor,
        tail_pos_in: &TrackedCudaSlice<i32>,
        tail_len: usize,
        compress_ratio: usize,
    ) -> Result<(
        Option<(NativeTensor, TrackedCudaSlice<i32>)>,
        NativeTensor,
        TrackedCudaSlice<i32>,
        usize,
    )> {
        let seq_len = k_in.shape.rows;
        let head_dim = k_in.shape.columns;
        let total_tokens = tail_len + seq_len;
        let num_groups = total_tokens / compress_ratio;
        let new_tail_len = total_tokens % compress_ratio;

        let new_tail_k = self.allocate_parameter(compress_ratio, head_dim)?;
        let new_tail_pos = self.workspace_buffer::<i32>(3 * compress_ratio)?;

        let compressed_pair = if num_groups > 0 {
            let ck = self.allocate_parameter(num_groups, head_dim)?;
            let gp = self.workspace_buffer::<i32>(3 * num_groups)?;
            Some((ck, gp))
        } else {
            None
        };

        let work = (num_groups + compress_ratio) * head_dim;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(k_in.storage.as_ref())
            .read(pos_ids_3xs)
            .read(tail_k_in.storage.as_ref())
            .read(tail_pos_in)
            .write(new_tail_k.storage.as_ref())
            .write(&new_tail_pos);
        let (ck_ptr, gp_ptr) = if let Some((ck, gp)) = compressed_pair.as_ref() {
            recorder.write(ck.storage.as_ref()).write(gp);
            (ck.pointer(), gp.device_ptr_value())
        } else {
            (0u64, 0u64)
        };
        self.launch_qwen4(
            recorder,
            "qwen4_qsa_compress_groups_bf16",
            grid(work.div_ceil(256))?,
            (
                k_in.pointer(),
                pos_ids_3xs.device_ptr_value(),
                tail_k_in.pointer(),
                tail_pos_in.device_ptr_value(),
                ck_ptr,
                gp_ptr,
                new_tail_k.pointer(),
                new_tail_pos.device_ptr_value(),
                tail_len as u32,
                seq_len as u32,
                head_dim as u32,
                compress_ratio as u32,
            ),
        )?;
        Ok((compressed_pair, new_tail_k, new_tail_pos, new_tail_len))
    }

    /// Score compressed QSA key groups and select top-`token_budget` KV indices + unfinished tail.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_select_topk_i32(
        &self,
        index_q: &NativeTensor,
        compressed_k_cache: &NativeTensor,
        seq_len: usize,
        past_len: usize,
        num_compressed_groups: usize,
        index_n_heads: usize,
        index_head_dim: usize,
        compress_ratio: usize,
        token_budget: usize,
    ) -> Result<TrackedCudaSlice<i32>> {
        let max_selected = token_budget + compress_ratio.saturating_sub(1);
        let topk_out = self.workspace_buffer::<i32>(seq_len * max_selected)?;
        let max_groups = num_compressed_groups.max(1);
        let scores = self.workspace_buffer::<f32>(seq_len * max_groups)?;

        let mut score_rec = LaunchRecorder::new_strict(self.stream);
        score_rec
            .read(index_q.storage.as_ref())
            .read(compressed_k_cache.storage.as_ref())
            .write(&scores);
        self.launch_qwen4(
            score_rec,
            "qwen4_qsa_score_groups_f32",
            grid(seq_len * max_groups)?,
            (
                index_q.pointer(),
                compressed_k_cache.pointer(),
                scores.device_ptr_value(),
                seq_len as u32,
                past_len as u32,
                max_groups as u32,
                index_n_heads as u32,
                index_head_dim as u32,
                compress_ratio as u32,
            ),
        )?;

        let mut sel_rec = LaunchRecorder::new_strict(self.stream);
        sel_rec.read_write(&scores).write(&topk_out);
        self.launch_qwen4(
            sel_rec,
            "qwen4_qsa_select_topk_i32",
            grid(seq_len)?,
            (
                scores.device_ptr_value(),
                topk_out.device_ptr_value(),
                seq_len as u32,
                past_len as u32,
                max_groups as u32,
                token_budget as u32,
                compress_ratio as u32,
            ),
        )?;
        Ok(topk_out)
    }

    /// Online-softmax GQA attention with optional QSA `topk_kv_indices` and fused sigmoid gate.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_attention_bf16(
        &self,
        query: &NativeTensor,
        k_cache: &NativeTensor,
        v_cache: &NativeTensor,
        gate: &NativeTensor,
        topk_kv_indices: Option<&TrackedCudaSlice<i32>>,
        past_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        max_selected: usize,
    ) -> Result<NativeTensor> {
        let seq_len = query.shape.rows;
        if head_dim == 0 || head_dim > 256 || heads % kv_heads != 0 {
            return Err(failure("qwen4_qsa_attention_bf16 invalid head geometry"));
        }
        let out = self.allocate_parameter(seq_len, heads * head_dim)?;
        let mut recorder = self.recorder(&[query, k_cache, v_cache, gate], &out);
        let topk_ptr = if let Some(idx) = topk_kv_indices {
            recorder.read(idx);
            idx.device_ptr_value()
        } else {
            0u64
        };
        let scale = (head_dim as f32).powf(-0.5);
        self.launch_qwen4(
            recorder,
            "qwen4_qsa_attention_bf16",
            grid(seq_len * heads)?,
            (
                query.pointer(),
                k_cache.pointer(),
                v_cache.pointer(),
                gate.pointer(),
                topk_ptr,
                out.pointer(),
                seq_len as u32,
                past_len as u32,
                heads as u32,
                kv_heads as u32,
                head_dim as u32,
                scale,
                max_selected as u32,
            ),
        )?;
        Ok(out)
    }

    /// Sparse MoE top-k router in FP32 keeping `(topk_indices_dev, topk_weights_dev)` on GPU (0 D2H).
    pub fn qwen4_moe_topk_router_device(
        &self,
        router_logits: &NativeTensor,
        top_k: usize,
        norm_topk_prob: bool,
    ) -> Result<(TrackedCudaSlice<u32>, TrackedCudaSlice<f32>)> {
        let seq_len = router_logits.shape.rows;
        let num_experts = router_logits.shape.columns;
        if num_experts == 0 || num_experts > 1024 || top_k == 0 || top_k > num_experts {
            return Err(failure(
                "qwen4_moe_topk_router_device invalid expert geometry",
            ));
        }
        let total = seq_len * top_k;
        let topk_indices_dev = self.workspace_buffer::<u32>(total)?;
        let topk_weights_dev = self.workspace_buffer::<f32>(total)?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(router_logits.storage.as_ref())
            .write(&topk_indices_dev)
            .write(&topk_weights_dev);
        self.launch_qwen4(
            recorder,
            "qwen4_moe_topk_router_f32",
            grid(seq_len)?,
            (
                router_logits.pointer(),
                topk_indices_dev.device_ptr_value(),
                topk_weights_dev.device_ptr_value(),
                seq_len as u32,
                num_experts as u32,
                top_k as u32,
                u32::from(norm_topk_prob),
            ),
        )?;
        Ok((topk_indices_dev, topk_weights_dev))
    }

    /// Sparse MoE top-k router in FP32, downloading compact `(topk_indices, topk_weights)` to host.
    pub fn qwen4_moe_topk_router(
        &self,
        router_logits: &NativeTensor,
        top_k: usize,
        norm_topk_prob: bool,
    ) -> Result<Qwen4RouterSelection> {
        let (topk_indices_dev, topk_weights_dev) =
            self.qwen4_moe_topk_router_device(router_logits, top_k, norm_topk_prob)?;
        let total = router_logits.shape.rows * top_k;
        let mut topk_indices = vec![0u32; total];
        let mut topk_weights = vec![0.0f32; total];
        self.provider.dtoh_sync_copy_into_tracked_on_stream(
            &self.cuda_stream,
            &topk_indices_dev,
            &mut topk_indices,
        )?;
        self.provider.dtoh_sync_copy_into_tracked_on_stream(
            &self.cuda_stream,
            &topk_weights_dev,
            &mut topk_weights,
        )?;
        Ok(Qwen4RouterSelection {
            topk_indices,
            topk_weights,
        })
    }

    /// Zero-sync GPU-resident single-token (`seq_len == 1`) Sparse MoE decode fused with
    /// deterministic ascending-expert reduction and sigmoid-gated shared-expert addition.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_moe_decode_sparse_shared_bf16(
        &self,
        hidden_states: &NativeTensor,
        experts_gate_up: &NativeTensor,
        experts_down: &NativeTensor,
        topk_indices_dev: &TrackedCudaSlice<u32>,
        topk_weights_dev: &TrackedCudaSlice<f32>,
        shared_out: &NativeTensor,
        shared_gate_logit: &NativeTensor,
        num_experts: usize,
        moe_intermediate_size: usize,
        top_k: usize,
    ) -> Result<NativeTensor> {
        let hidden_size = hidden_states.shape.columns;
        if hidden_states.shape.rows != 1
            || hidden_states.shape.float32
            || experts_gate_up.shape.float32
            || experts_down.shape.float32
            || shared_out.shape != hidden_states.shape
            || shared_gate_logit.shape.rows != 1
            || shared_gate_logit.shape.columns != 1
            || experts_gate_up.shape.rows != num_experts * 2 * moe_intermediate_size
            || experts_gate_up.shape.columns != hidden_size
            || experts_down.shape.rows != num_experts * hidden_size
            || experts_down.shape.columns != moe_intermediate_size
            || top_k == 0
            || top_k > 64
            || topk_indices_dev.len() != top_k
            || topk_weights_dev.len() != top_k
        {
            return Err(failure(
                "qwen4_moe_decode_sparse_shared_bf16 shape or geometry mismatch",
            ));
        }

        let mid = self.allocate_parameter(top_k, moe_intermediate_size)?;
        let mut rec1 = LaunchRecorder::new_strict(self.stream);
        rec1.read(hidden_states.storage.as_ref())
            .read(experts_gate_up.storage.as_ref())
            .read(topk_indices_dev)
            .write(mid.storage.as_ref());
        self.launch_qwen4(
            rec1,
            "qwen4_moe_decode_gate_up_swiglu_bf16",
            LaunchConfig {
                grid_dim: (
                    dimension(moe_intermediate_size.div_ceil(4))?,
                    top_k as u32,
                    1,
                ),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            },
            (
                hidden_states.pointer(),
                experts_gate_up.pointer(),
                topk_indices_dev.device_ptr_value(),
                mid.pointer(),
                hidden_size as u32,
                moe_intermediate_size as u32,
                num_experts as u32,
                top_k as u32,
            ),
        )?;

        let expert_outs = self.allocate_parameter(top_k, hidden_size)?;
        let mut rec2 = LaunchRecorder::new_strict(self.stream);
        rec2.read(mid.storage.as_ref())
            .read(experts_down.storage.as_ref())
            .read(topk_indices_dev)
            .write(expert_outs.storage.as_ref());
        self.launch_qwen4(
            rec2,
            "qwen4_moe_decode_down_bf16",
            LaunchConfig {
                grid_dim: (dimension(hidden_size.div_ceil(4))?, top_k as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            },
            (
                mid.pointer(),
                experts_down.pointer(),
                topk_indices_dev.device_ptr_value(),
                expert_outs.pointer(),
                hidden_size as u32,
                moe_intermediate_size as u32,
                num_experts as u32,
                top_k as u32,
            ),
        )?;

        let output = self.allocate_parameter(1, hidden_size)?;
        let mut rec3 = LaunchRecorder::new_strict(self.stream);
        rec3.read(expert_outs.storage.as_ref())
            .read(topk_indices_dev)
            .read(topk_weights_dev)
            .read(shared_out.storage.as_ref())
            .read(shared_gate_logit.storage.as_ref())
            .write(output.storage.as_ref());
        self.launch_qwen4(
            rec3,
            "qwen4_moe_decode_reduce_shared_add_bf16",
            grid(hidden_size.div_ceil(256))?,
            (
                expert_outs.pointer(),
                topk_indices_dev.device_ptr_value(),
                topk_weights_dev.device_ptr_value(),
                shared_out.pointer(),
                shared_gate_logit.pointer(),
                output.pointer(),
                hidden_size as u32,
                num_experts as u32,
                top_k as u32,
            ),
        )?;
        Ok(output)
    }

    /// Gather rows from `[seq_len, width]` BF16 by host `token_indices`.
    pub fn qwen4_gather_rows_bf16(
        &self,
        input: &NativeTensor,
        token_indices: &[u32],
    ) -> Result<NativeTensor> {
        if token_indices.is_empty() {
            return Err(failure("qwen4_gather_rows_bf16 requires nonempty indices"));
        }
        let width = input.shape.columns;
        let mut idx_dev = self.workspace_buffer::<u32>(token_indices.len())?;
        self.provider.htod_sync_copy_into_tracked_on_stream(
            &self.cuda_stream,
            token_indices,
            &mut idx_dev,
        )?;
        let out = self.allocate_parameter(token_indices.len(), width)?;
        let mut recorder = self.recorder(&[input], &out);
        recorder.read(&idx_dev);
        self.launch_qwen4(
            recorder,
            "qwen4_gather_rows_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                input.pointer(),
                idx_dev.device_ptr_value(),
                out.pointer(),
                token_indices.len() as u32,
                width as u32,
            ),
        )?;
        Ok(out)
    }

    /// SwiGLU on `[rows, 2 * intermediate_dim]` -> `[rows, intermediate_dim]` BF16.
    pub fn qwen4_swiglu_split_bf16(&self, gate_up: &NativeTensor) -> Result<NativeTensor> {
        if gate_up.shape.float32 || gate_up.shape.columns % 2 != 0 {
            return Err(failure("qwen4_swiglu_split_bf16 requires even BF16 width"));
        }
        let rows = gate_up.shape.rows;
        let intermediate = gate_up.shape.columns / 2;
        let out = self.allocate_parameter(rows, intermediate)?;
        self.launch_qwen4(
            self.recorder(&[gate_up], &out),
            "qwen4_swiglu_split_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                gate_up.pointer(),
                out.pointer(),
                rows as u32,
                intermediate as u32,
            ),
        )?;
        Ok(out)
    }

    /// Accumulate weighted expert output rows back into `accum_bf16` (unique `token_indices`).
    pub fn qwen4_scatter_weighted_add_bf16(
        &self,
        expert_out: &NativeTensor,
        token_indices: &[u32],
        weights: &[f32],
        accum_bf16: &NativeTensor,
    ) -> Result<()> {
        if token_indices.len() != weights.len()
            || expert_out.shape.rows != token_indices.len()
            || expert_out.shape.columns != accum_bf16.shape.columns
        {
            return Err(failure("qwen4_scatter_weighted_add_bf16 shape mismatch"));
        }
        let mut idx_dev = self.workspace_buffer::<u32>(token_indices.len())?;
        self.provider.htod_sync_copy_into_tracked_on_stream(
            &self.cuda_stream,
            token_indices,
            &mut idx_dev,
        )?;
        let mut w_dev = self.workspace_buffer::<f32>(weights.len())?;
        self.provider.htod_sync_copy_into_tracked_on_stream(
            &self.cuda_stream,
            weights,
            &mut w_dev,
        )?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(expert_out.storage.as_ref())
            .read(&idx_dev)
            .read(&w_dev)
            .read_write(accum_bf16.storage.as_ref());
        self.launch_qwen4(
            recorder,
            "qwen4_scatter_weighted_add_bf16",
            grid(expert_out.elements().div_ceil(256))?,
            (
                expert_out.pointer(),
                idx_dev.device_ptr_value(),
                w_dev.device_ptr_value(),
                accum_bf16.pointer(),
                token_indices.len() as u32,
                expert_out.shape.columns as u32,
            ),
        )
    }

    /// Combine sparse MoE output with sigmoid-gated shared expert output.
    pub fn qwen4_shared_expert_gate_add_bf16(
        &self,
        moe_out: &NativeTensor,
        shared_out: &NativeTensor,
        shared_gate_logit: &NativeTensor,
    ) -> Result<NativeTensor> {
        if moe_out.shape != shared_out.shape
            || shared_gate_logit.shape.rows != moe_out.shape.rows
            || shared_gate_logit.shape.columns != 1
        {
            return Err(failure("qwen4_shared_expert_gate_add_bf16 shape mismatch"));
        }
        let out = self.allocate_parameter(moe_out.shape.rows, moe_out.shape.columns)?;
        self.launch_qwen4(
            self.recorder(&[moe_out, shared_out, shared_gate_logit], &out),
            "qwen4_shared_expert_gate_add_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                moe_out.pointer(),
                shared_out.pointer(),
                shared_gate_logit.pointer(),
                out.pointer(),
                moe_out.shape.rows as u32,
                moe_out.shape.columns as u32,
            ),
        )?;
        Ok(out)
    }

    /// Elementwise BF16 SiLU-gate (`silu(gate) * value`), reusing `tensor_silu_gate_bf16`.
    pub fn qwen4_silu_gate_bf16(
        &self,
        gate: &NativeTensor,
        value: &NativeTensor,
    ) -> Result<NativeTensor> {
        if gate.shape != value.shape || gate.shape.float32 {
            return Err(failure(
                "qwen4_silu_gate_bf16 requires matching BF16 shapes",
            ));
        }
        let out = self.allocate_parameter(gate.shape.rows, gate.shape.columns)?;
        self.launch(
            self.recorder(&[gate, value], &out),
            "tensor_silu_gate_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                gate.pointer(),
                value.pointer(),
                out.pointer(),
                out.elements() as u64,
            ),
        )?;
        Ok(out)
    }

    /// Upload a host FP32 matrix as `[rows, cols]` BF16 on device.
    pub fn upload_f32_matrix_as_bf16(
        &self,
        rows: usize,
        cols: usize,
        values: &[f32],
    ) -> Result<NativeTensor> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| failure("FP32 matrix element count overflow"))?;
        if values.len() != expected {
            return Err(failure(format!(
                "FP32 matrix length {} differs from expected {expected}",
                values.len()
            )));
        }
        let mut src_dev = self.workspace_buffer::<f32>(expected)?;
        self.provider
            .htod_sync_copy_into_tracked(values, &mut src_dev)?;
        let out = self.allocate_parameter(rows, cols)?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder.read(&src_dev).write(out.storage.as_ref());
        self.launch_qwen4(
            recorder,
            "qwen4_f32_to_bf16",
            grid(expected.div_ceil(256))?,
            (src_dev.device_ptr_value(), out.pointer(), expected as u64),
        )?;
        Ok(out)
    }

    /// Copy a contiguous 2D CUDA DLPack tensor (`BF16` or `FP32`) into a freshly owned
    /// `[expected_rows, expected_cols]` BF16 `NativeTensor` on this executor's device.
    pub fn import_dlpack_matrix_as_bf16(
        &self,
        tensor: &DlpackManagedTensor,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<NativeTensor> {
        let raw_ptr = tensor.as_ptr();
        if raw_ptr.is_null() {
            return Err(failure("null DLManagedTensor pointer"));
        }
        // SAFETY: `tensor` owns a valid `DLManagedTensor` for the duration of this call.
        let dl = unsafe { &(*raw_ptr).dl_tensor };
        if dl.device.device_type != crate::dlpack::K_DLCUDA
            || dl.device.device_id != self.device_ordinal() as i32
        {
            return Err(failure(format!(
                "DLPack pixel_values must reside on CUDA device {}",
                self.device_ordinal()
            )));
        }
        if dl.ndim != 2 || dl.shape.is_null() {
            return Err(failure("DLPack pixel_values must be a 2D tensor"));
        }
        // SAFETY: ndim == 2 and shape is non-null.
        let (rows, cols) = unsafe { (*dl.shape, *dl.shape.add(1)) };
        if rows < 0 || cols < 0 || rows as usize != expected_rows || cols as usize != expected_cols
        {
            return Err(failure(format!(
                "DLPack pixel_values shape [{rows}, {cols}] differs from expected [{expected_rows}, {expected_cols}]"
            )));
        }
        if !dl.strides.is_null() {
            // SAFETY: ndim == 2 and strides is non-null.
            let (s0, s1) = unsafe { (*dl.strides, *dl.strides.add(1)) };
            if s1 != 1 || (expected_rows > 1 && s0 != expected_cols as i64) {
                return Err(failure("DLPack pixel_values must be row-major contiguous"));
            }
        }
        let is_bf16 = dl.dtype.code == 4 && dl.dtype.bits == 16 && dl.dtype.lanes == 1;
        let is_f32 =
            dl.dtype.code == crate::dlpack::K_DLFLOAT && dl.dtype.bits == 32 && dl.dtype.lanes == 1;
        if !is_bf16 && !is_f32 {
            return Err(failure("DLPack pixel_values must have dtype BF16 or FP32"));
        }
        let src_ptr = (dl.data as usize as u64)
            .checked_add(dl.byte_offset)
            .ok_or_else(|| failure("DLPack pointer overflow"))?;
        let elements = expected_rows
            .checked_mul(expected_cols)
            .ok_or_else(|| failure("DLPack element count overflow"))?;
        let out = self.allocate_parameter(expected_rows, expected_cols)?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder.write(out.storage.as_ref());
        let kernel = if is_bf16 {
            "qwen4_copy_bf16"
        } else {
            "qwen4_f32_to_bf16"
        };
        self.launch_qwen4(
            recorder,
            kernel,
            grid(elements.div_ceil(256))?,
            (src_ptr, out.pointer(), elements as u64),
        )?;
        // Synchronize before returning so the caller may safely release the foreign DLPack buffer.
        let runtime = self
            .provider
            .memory()
            .runtime()
            .ok_or_else(|| failure("missing runtime"))?;
        let cuda_stream = runtime
            .stream_pool()
            .resolve(self.stream)
            .ok_or_else(|| failure("unresolved stream"))?;
        cuda_stream.synchronize().map_err(failure)?;
        Ok(out)
    }

    /// Add 1D BF16 bias `[width]` to `[rows, width]` BF16.
    pub fn qwen4_add_bias_bf16(
        &self,
        input: &NativeTensor,
        bias: &NativeTensor,
    ) -> Result<NativeTensor> {
        let rows = input.shape.rows;
        let width = input.shape.columns;
        if input.shape.float32 || bias.shape.float32 || bias.elements() != width {
            return Err(failure("qwen4_add_bias_bf16 shape mismatch"));
        }
        let out = self.allocate_parameter(rows, width)?;
        self.launch_qwen4(
            self.recorder(&[input, bias], &out),
            "qwen4_add_bias_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                input.pointer(),
                bias.pointer(),
                out.pointer(),
                rows as u32,
                width as u32,
            ),
        )?;
        Ok(out)
    }

    /// Dense BF16 affine linear layer `input @ weight^T + bias`.
    pub fn qwen4_linear_bias_bf16(
        &self,
        input: &NativeTensor,
        weight: &NativeTensor,
        bias: &NativeTensor,
    ) -> Result<NativeTensor> {
        let proj = self.qwen4_linear_bf16(input, weight)?;
        self.qwen4_add_bias_bf16(&proj, bias)
    }

    /// Standard affine `LayerNorm(width, eps)` in FP32 -> BF16.
    pub fn qwen4_layer_norm_bf16(
        &self,
        input: &NativeTensor,
        weight: &NativeTensor,
        bias: &NativeTensor,
        epsilon: f32,
    ) -> Result<NativeTensor> {
        let width = weight.elements();
        if input.shape.float32
            || weight.shape.float32
            || bias.shape.float32
            || bias.elements() != width
            || input.shape.columns != width
        {
            return Err(failure("qwen4_layer_norm_bf16 shape mismatch"));
        }
        let out = self.allocate_parameter(input.shape.rows, width)?;
        self.launch_qwen4(
            self.recorder(&[input, weight, bias], &out),
            "qwen4_layer_norm_bf16",
            grid(input.shape.rows)?,
            (
                input.pointer(),
                weight.pointer(),
                bias.pointer(),
                out.pointer(),
                width as u32,
                epsilon,
            ),
        )?;
        Ok(out)
    }

    /// Elementwise GELU on BF16 (`approx_tanh == true` -> `gelu_pytorch_tanh`, `false` -> exact erf).
    pub fn qwen4_gelu_bf16(&self, input: &NativeTensor, approx_tanh: bool) -> Result<NativeTensor> {
        if input.shape.float32 {
            return Err(failure("qwen4_gelu_bf16 requires BF16 tensor"));
        }
        let out = self.allocate_parameter(input.shape.rows, input.shape.columns)?;
        self.launch_qwen4(
            self.recorder(&[input], &out),
            "qwen4_gelu_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                input.pointer(),
                out.pointer(),
                out.elements() as u64,
                u32::from(approx_tanh),
            ),
        )?;
        Ok(out)
    }

    /// Add bilinear 4-tap interpolated learned position embeddings to vision patch embeddings.
    pub fn qwen4_vision_pos_embed_add_bf16(
        &self,
        hidden: &NativeTensor,
        pos_table: &NativeTensor,
        interp_indices: &[u32],
        interp_weights: &[f32],
    ) -> Result<NativeTensor> {
        let num_patches = hidden.shape.rows;
        let hidden_size = hidden.shape.columns;
        if interp_indices.len() != num_patches * 4
            || interp_weights.len() != num_patches * 4
            || pos_table.shape.columns != hidden_size
        {
            return Err(failure("qwen4_vision_pos_embed_add_bf16 shape mismatch"));
        }
        let mut idx_dev = self.workspace_buffer::<u32>(interp_indices.len())?;
        self.provider
            .htod_sync_copy_into_tracked(interp_indices, &mut idx_dev)?;
        let mut w_dev = self.workspace_buffer::<f32>(interp_weights.len())?;
        self.provider
            .htod_sync_copy_into_tracked(interp_weights, &mut w_dev)?;
        let out = self.allocate_parameter(num_patches, hidden_size)?;
        let mut recorder = self.recorder(&[hidden, pos_table], &out);
        recorder.read(&idx_dev).read(&w_dev);
        self.launch_qwen4(
            recorder,
            "qwen4_vision_pos_embed_add_bf16",
            grid(out.elements().div_ceil(256))?,
            (
                hidden.pointer(),
                pos_table.pointer(),
                idx_dev.device_ptr_value(),
                w_dev.device_ptr_value(),
                out.pointer(),
                num_patches as u32,
                hidden_size as u32,
            ),
        )?;
        Ok(out)
    }

    /// Split vision QKV and apply 2D axial rotary embeddings to Q and K.
    pub fn qwen4_vision_qkv_rope_bf16(
        &self,
        qkv: &NativeTensor,
        pos_ids_2d: &TrackedCudaSlice<i32>,
        num_heads: usize,
        head_dim: usize,
        theta: f32,
    ) -> Result<(NativeTensor, NativeTensor, NativeTensor)> {
        let seq_len = qkv.shape.rows;
        let width = num_heads * head_dim;
        if qkv.shape.columns != 3 * width || head_dim % 4 != 0 {
            return Err(failure("qwen4_vision_qkv_rope_bf16 invalid geometry"));
        }
        let q_out = self.allocate_parameter(seq_len, width)?;
        let k_out = self.allocate_parameter(seq_len, width)?;
        let v_out = self.allocate_parameter(seq_len, width)?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(qkv.storage.as_ref())
            .read(pos_ids_2d)
            .write(q_out.storage.as_ref())
            .write(k_out.storage.as_ref())
            .write(v_out.storage.as_ref());
        self.launch_qwen4(
            recorder,
            "qwen4_vision_qkv_rope_bf16",
            grid(q_out.elements().div_ceil(256))?,
            (
                qkv.pointer(),
                pos_ids_2d.device_ptr_value(),
                q_out.pointer(),
                k_out.pointer(),
                v_out.pointer(),
                seq_len as u32,
                num_heads as u32,
                head_dim as u32,
                theta,
            ),
        )?;
        Ok((q_out, k_out, v_out))
    }

    /// Packed variable-length bidirectional vision self-attention via online softmax.
    pub fn qwen4_vision_attention_bf16(
        &self,
        q: &NativeTensor,
        k: &NativeTensor,
        v: &NativeTensor,
        seg_bounds: &TrackedCudaSlice<i32>,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<NativeTensor> {
        let seq_len = q.shape.rows;
        let width = num_heads * head_dim;
        if q.shape != k.shape || q.shape != v.shape || q.shape.columns != width || head_dim > 128 {
            return Err(failure("qwen4_vision_attention_bf16 shape mismatch"));
        }
        let out = self.allocate_parameter(seq_len, width)?;
        let mut recorder = self.recorder(&[q, k, v], &out);
        recorder.read(seg_bounds);
        let scale = (head_dim as f32).powf(-0.5);
        self.launch_qwen4(
            recorder,
            "qwen4_vision_attention_bf16",
            grid_128(seq_len * num_heads)?,
            (
                q.pointer(),
                k.pointer(),
                v.pointer(),
                seg_bounds.device_ptr_value(),
                out.pointer(),
                seq_len as u32,
                num_heads as u32,
                head_dim as u32,
                scale,
            ),
        )?;
        Ok(out)
    }

    /// Scatter merged vision embeddings into freshly allocated text embeddings at `dst_positions`.
    pub fn qwen4_scatter_vision_embeds_bf16(
        &self,
        vision_embeds: &NativeTensor,
        dst_positions: &[u32],
        text_embeds_inout: &NativeTensor,
    ) -> Result<()> {
        let num_vision = dst_positions.len();
        let hidden = text_embeds_inout.shape.columns;
        if vision_embeds.shape.rows != num_vision
            || vision_embeds.shape.columns != hidden
            || dst_positions
                .iter()
                .any(|&p| p as usize >= text_embeds_inout.shape.rows)
        {
            return Err(failure(
                "qwen4_scatter_vision_embeds_bf16 shape or position mismatch",
            ));
        }
        let mut pos_dev = self.workspace_buffer::<u32>(num_vision)?;
        self.provider
            .htod_sync_copy_into_tracked(dst_positions, &mut pos_dev)?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(vision_embeds.storage.as_ref())
            .read(&pos_dev)
            .read_write(text_embeds_inout.storage.as_ref());
        self.launch_qwen4(
            recorder,
            "qwen4_scatter_vision_embeds_bf16",
            grid(vision_embeds.elements().div_ceil(256))?,
            (
                vision_embeds.pointer(),
                pos_dev.device_ptr_value(),
                text_embeds_inout.pointer(),
                num_vision as u32,
                hidden as u32,
            ),
        )
    }

    /// Single-row FP32 transposed matvec against a BF16 matrix:
    /// `d_in[1, in_cols] = d_out[1, out_rows] @ weight_bf16[out_rows, in_cols]`.
    pub fn qwen4_matvec_t_bf16_f32(
        &self,
        d_out: &NativeTensor,
        weight_bf16: &NativeTensor,
    ) -> Result<NativeTensor> {
        let out_rows = weight_bf16.shape.rows;
        let in_cols = weight_bf16.shape.columns;
        if !d_out.shape.float32 || weight_bf16.shape.float32 || d_out.elements() != out_rows {
            return Err(failure("qwen4_matvec_t_bf16_f32 shape or dtype mismatch"));
        }
        let d_in = self.allocate_tensor(TensorValueShape {
            rows: 1,
            columns: in_cols,
            float32: true,
        })?;
        self.launch_qwen4(
            self.recorder(&[d_out, weight_bf16], &d_in),
            "qwen4_matvec_t_bf16_f32",
            grid(in_cols)?,
            (
                d_out.pointer(),
                weight_bf16.pointer(),
                d_in.pointer(),
                out_rows as u32,
                in_cols as u32,
            ),
        )?;
        Ok(d_in)
    }

    /// Reverse-mode VJP through single-row hyper-connection stream mixing.
    pub fn qwen4_hc_mix_streams_vjp_f32(
        &self,
        normed_bf16: &NativeTensor,
        mix_logits_bf16: &NativeTensor,
        d_mixed_f32: &NativeTensor,
        hidden_size: usize,
        hc_count: usize,
    ) -> Result<(NativeTensor, NativeTensor)> {
        let total = hc_count * hidden_size;
        if normed_bf16.elements() != total
            || mix_logits_bf16.elements() != total
            || !d_mixed_f32.shape.float32
            || d_mixed_f32.elements() != hidden_size
        {
            return Err(failure("qwen4_hc_mix_streams_vjp_f32 shape mismatch"));
        }
        let d_normed = self.allocate_tensor(TensorValueShape {
            rows: 1,
            columns: total,
            float32: true,
        })?;
        let d_mix_logits = self.allocate_tensor(TensorValueShape {
            rows: 1,
            columns: total,
            float32: true,
        })?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(normed_bf16.storage.as_ref())
            .read(mix_logits_bf16.storage.as_ref())
            .read(d_mixed_f32.storage.as_ref())
            .write(d_normed.storage.as_ref())
            .write(d_mix_logits.storage.as_ref());
        self.launch_qwen4(
            recorder,
            "qwen4_hc_mix_streams_vjp_f32",
            grid(total.div_ceil(256))?,
            (
                normed_bf16.pointer(),
                mix_logits_bf16.pointer(),
                d_mixed_f32.pointer(),
                d_normed.pointer(),
                d_mix_logits.pointer(),
                hidden_size as u32,
                hc_count as u32,
            ),
        )?;
        Ok((d_normed, d_mix_logits))
    }

    /// Reverse-mode VJP through `silu(down / hc_count)`.
    pub fn qwen4_hc_silu_scale_vjp_f32(
        &self,
        down_bf16: &NativeTensor,
        d_act_f32: &NativeTensor,
        hc_count: usize,
    ) -> Result<NativeTensor> {
        if !d_act_f32.shape.float32 || down_bf16.elements() != d_act_f32.elements() {
            return Err(failure("qwen4_hc_silu_scale_vjp_f32 shape mismatch"));
        }
        let d_down = self.allocate_tensor(d_act_f32.shape)?;
        self.launch_qwen4(
            self.recorder(&[down_bf16, d_act_f32], &d_down),
            "qwen4_hc_silu_scale_vjp_f32",
            grid(d_down.elements().div_ceil(256))?,
            (
                down_bf16.pointer(),
                d_act_f32.pointer(),
                d_down.pointer(),
                d_down.elements() as u64,
                1.0f32 / hc_count as f32,
            ),
        )?;
        Ok(d_down)
    }

    /// Elementwise FP32 addition `left + right`, reusing `tensor_accumulate_f32`.
    pub fn qwen4_add_f32(&self, left: &NativeTensor, right: &NativeTensor) -> Result<NativeTensor> {
        if !left.shape.float32 || left.shape != right.shape {
            return Err(failure("qwen4_add_f32 requires matching FP32 shapes"));
        }
        let out = self.allocate_tensor(left.shape)?;
        self.launch(
            self.recorder(&[left, right], &out),
            "tensor_accumulate_f32",
            grid(out.elements().div_ceil(256))?,
            (
                left.pointer(),
                right.pointer(),
                out.pointer(),
                out.elements() as u64,
            ),
        )?;
        Ok(out)
    }

    /// Reverse-mode VJP through single-row grouped `(1 + weight)` RMSNorm.
    pub fn qwen4_rms_norm_one_plus_vjp_f32(
        &self,
        input_bf16: &NativeTensor,
        weight_bf16: &NativeTensor,
        d_out_f32: &NativeTensor,
        group_size: usize,
        epsilon: f32,
    ) -> Result<NativeTensor> {
        let width = weight_bf16.elements();
        if !d_out_f32.shape.float32
            || input_bf16.elements() != width
            || d_out_f32.elements() != width
            || group_size == 0
            || width % group_size != 0
        {
            return Err(failure("qwen4_rms_norm_one_plus_vjp_f32 shape mismatch"));
        }
        let d_in = self.allocate_tensor(d_out_f32.shape)?;
        self.launch_qwen4(
            self.recorder(&[input_bf16, weight_bf16, d_out_f32], &d_in),
            "qwen4_rms_norm_one_plus_vjp_f32",
            grid(width / group_size)?,
            (
                input_bf16.pointer(),
                weight_bf16.pointer(),
                d_out_f32.pointer(),
                d_in.pointer(),
                width as u32,
                group_size as u32,
                epsilon,
            ),
        )?;
        Ok(d_in)
    }

    /// Fused top-layer gradient accumulation into `grad_down_accum [hidden_size, intermediate_size]`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_top_shared_down_grad_f32(
        &self,
        d_h_out_f32: &NativeTensor,
        mlp_inject_logits_bf16: &NativeTensor,
        shared_gate_logit_bf16: &NativeTensor,
        shared_mid_bf16: &NativeTensor,
        grad_down_accum_f32: &NativeTensor,
        hc_count: usize,
        scale: f32,
    ) -> Result<()> {
        let hidden = grad_down_accum_f32.shape.rows;
        let inter = grad_down_accum_f32.shape.columns;
        if !d_h_out_f32.shape.float32
            || !grad_down_accum_f32.shape.float32
            || d_h_out_f32.elements() != hc_count * hidden
            || mlp_inject_logits_bf16.elements() != hc_count
            || shared_gate_logit_bf16.elements() != 1
            || shared_mid_bf16.elements() != inter
        {
            return Err(failure("qwen4_top_shared_down_grad_f32 shape mismatch"));
        }
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(d_h_out_f32.storage.as_ref())
            .read(mlp_inject_logits_bf16.storage.as_ref())
            .read(shared_gate_logit_bf16.storage.as_ref())
            .read(shared_mid_bf16.storage.as_ref())
            .read_write(grad_down_accum_f32.storage.as_ref());
        self.launch_qwen4(
            recorder,
            "qwen4_top_shared_down_grad_f32",
            grid(grad_down_accum_f32.elements().div_ceil(256))?,
            (
                d_h_out_f32.pointer(),
                mlp_inject_logits_bf16.pointer(),
                shared_gate_logit_bf16.pointer(),
                shared_mid_bf16.pointer(),
                grad_down_accum_f32.pointer(),
                hidden as u32,
                inter as u32,
                hc_count as u32,
                scale,
            ),
        )
    }
}
