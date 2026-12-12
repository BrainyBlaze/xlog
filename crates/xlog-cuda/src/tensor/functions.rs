//! FP32 function primitives on the existing recorded native executor.

use super::*;

impl TensorExecutor {
    fn indices(&self, indices: &[u32]) -> Result<TrackedCudaSlice<u32>> {
        let mut result = self.workspace_buffer::<u32>(indices.len())?;
        self.provider
            .htod_sync_copy_into_tracked(indices, &mut result)?;
        Ok(result)
    }

    pub(super) fn function_operation(
        &self,
        operation: &Op,
        parameters: &[NativeTensor],
        values: &[Option<NativeTensor>],
        tokens: Option<&TrackedCudaSlice<u32>>,
        history_span: Option<(usize, usize)>,
        output: &NativeTensor,
    ) -> Result<()> {
        let input = |id: usize| {
            values[id]
                .as_ref()
                .ok_or_else(|| failure("missing numerical function input"))
        };
        let count = output.elements() as u64;
        let config = grid(output.elements().div_ceil(256))?;
        match operation {
            Op::Zeros { .. } => self.launch(
                self.recorder(&[], output),
                "tensor_fill_f32",
                config,
                (output.pointer(), count),
            ),
            Op::Finite { input: source } => {
                let source = input(*source)?;
                if !self.is_finite(source)? {
                    return Err(XlogError::FunctionResultNonFinite);
                }
                self.launch(
                    self.recorder(&[source], output),
                    "tensor_scale_f32",
                    config,
                    (source.pointer(), output.pointer(), count, 1.0f32),
                )
            }
            Op::Parameter { weight } => {
                let source = &parameters[*weight];
                self.launch(
                    self.recorder(&[source], output),
                    "tensor_scale_f32",
                    config,
                    (source.pointer(), output.pointer(), count, 1.0f32),
                )
            }
            Op::TokenIndicators { token_ids } => {
                let tokens =
                    tokens.ok_or_else(|| failure("token indicators require token inputs"))?;
                let (start, end) = history_span
                    .ok_or_else(|| failure("token indicators require a raw history span"))?;
                let ids = self.indices(token_ids)?;
                let mut recorder = self.recorder(&[], output);
                recorder.read(tokens).read(&ids);
                self.launch(
                    recorder,
                    "tensor_token_indicators_f32",
                    config,
                    (
                        tokens.device_ptr_value(),
                        ids.device_ptr_value(),
                        output.pointer(),
                        count,
                        output.shape.columns as u32,
                        start as u32,
                        end as u32,
                    ),
                )
            }
            Op::Broadcast { input: source } => {
                let source = input(*source)?;
                self.launch(
                    self.recorder(&[source], output),
                    "tensor_broadcast_f32",
                    config,
                    (
                        source.pointer(),
                        output.pointer(),
                        count,
                        output.shape.columns as u32,
                    ),
                )
            }
            Op::Tanh { input: source }
            | Op::Sigmoid { input: source }
            | Op::Bfloat16 { input: source } => {
                let source = input(*source)?;
                let kernel = match operation {
                    Op::Tanh { .. } => "tensor_tanh_f32",
                    Op::Sigmoid { .. } => "tensor_sigmoid_f32",
                    _ => "tensor_f32_to_bf16",
                };
                self.launch(
                    self.recorder(&[source], output),
                    kernel,
                    config,
                    (source.pointer(), output.pointer(), count),
                )
            }
            Op::SoftmaxCols { input: source } => {
                let source = input(*source)?;
                self.launch(
                    self.recorder(&[source], output),
                    "tensor_softmax_cols_f32",
                    grid(source.shape.columns)?,
                    (
                        source.pointer(),
                        output.pointer(),
                        dimension(source.shape.rows)?,
                        dimension(source.shape.columns)?,
                    ),
                )
            }
            Op::SoftplusColumn {
                input: source,
                column,
            } => {
                let source = input(*source)?;
                self.launch(
                    self.recorder(&[source], output),
                    "tensor_softplus_column_f32",
                    config,
                    (
                        source.pointer(),
                        output.pointer(),
                        count,
                        output.shape.columns as u32,
                        *column as u32,
                    ),
                )
            }
            Op::LayerNorm {
                input: source,
                epsilon,
            } => {
                let x = input(*source)?;
                self.launch(
                    self.recorder(&[x], output),
                    "tensor_layer_norm_f32",
                    grid(x.shape.rows)?,
                    (
                        x.pointer(),
                        output.pointer(),
                        dimension(x.shape.columns)?,
                        *epsilon,
                    ),
                )
            }
            Op::ConcatColumns { inputs } => {
                let mut offset = 0;
                for &id in inputs {
                    let source = input(id)?;
                    self.copy_columns(source, 0, output, offset, source.shape.columns)?;
                    offset += source.shape.columns;
                }
                Ok(())
            }
            Op::MatMul {
                left,
                right,
                transpose_left,
            } => {
                let (left, right) = (input(*left)?, input(*right)?);
                if *transpose_left {
                    // Row-major C = A^T * B is column-major C^T = B^T * A.
                    self.gemm(
                        right,
                        left,
                        output,
                        false,
                        true,
                        right.shape.columns,
                        left.shape.columns,
                        left.shape.rows,
                        1,
                    )
                } else {
                    // Row-major C=A*B is column-major C^T=B^T*A^T on the same bytes.
                    self.gemm(
                        right,
                        left,
                        output,
                        false,
                        false,
                        right.shape.columns,
                        left.shape.rows,
                        left.shape.columns,
                        1,
                    )
                }
            }
            Op::Multiply { left, right }
            | Op::Subtract { left, right }
            | Op::Divide { left, right } => {
                let (left, right) = (input(*left)?, input(*right)?);
                self.launch(
                    self.recorder(&[left, right], output),
                    "tensor_binary_f32",
                    config,
                    (
                        left.pointer(),
                        right.pointer(),
                        output.pointer(),
                        count,
                        binary_kind(operation),
                    ),
                )
            }
            Op::Select {
                condition,
                positive,
                negative,
            } => {
                let (condition, positive, negative) =
                    (input(*condition)?, input(*positive)?, input(*negative)?);
                self.launch(
                    self.recorder(&[condition, positive, negative], output),
                    "tensor_mask_f32",
                    config,
                    (
                        condition.pointer(),
                        positive.pointer(),
                        negative.pointer(),
                        output.pointer(),
                        count,
                    ),
                )
            }
            Op::GatherColumns {
                input: source,
                indices,
            } => {
                let source = input(*source)?;
                let ids = self.gather_indices(indices)?;
                let mut recorder = self.recorder(&[source], output);
                recorder.read(&ids);
                self.launch(
                    recorder,
                    "tensor_gather_columns_f32",
                    config,
                    (
                        source.pointer(),
                        ids.device_ptr_value(),
                        output.pointer(),
                        count,
                        source.shape.columns as u32,
                        output.shape.columns as u32,
                    ),
                )
            }
            Op::Row { input: source, row } => self.copy_row(input(*source)?, *row, output, 0),
            Op::Stack { inputs } => {
                for (row, &source) in inputs.iter().enumerate() {
                    self.copy_row(input(source)?, 0, output, row)?;
                }
                Ok(())
            }
            _ => Err(failure(
                "numerical calls and arguments must be resolved before execution",
            )),
        }
    }

    /// Make a numerical sequence with the retained state in its first row.
    pub fn state_prefix(
        &self,
        rows: usize,
        columns: usize,
        state: Option<&NativeTensor>,
    ) -> Result<NativeTensor> {
        let output = self.zeros(TensorValueShape {
            rows,
            columns,
            float32: true,
        })?;
        if let Some(state) = state {
            if state.shape
                != (TensorValueShape {
                    rows: 1,
                    columns,
                    float32: true,
                })
                || state.device != self.provider.device().ordinal()
            {
                return Err(failure(
                    "retained state differs from this execution boundary",
                ));
            }
            self.copy_row(state, 0, &output, 0)?;
        }
        Ok(output)
    }

    pub(super) fn copy_columns(
        &self,
        source: &NativeTensor,
        start: usize,
        output: &NativeTensor,
        destination: usize,
        width: usize,
    ) -> Result<()> {
        let elements = source.shape.rows * width;
        self.launch(
            self.recorder(&[source], output),
            "tensor_copy_columns_f32",
            grid(elements.div_ceil(256))?,
            (
                source.pointer(),
                output.pointer(),
                elements as u64,
                dimension(width)?,
                dimension(source.shape.columns)?,
                dimension(output.shape.columns)?,
                start as u32,
                destination as u32,
            ),
        )
    }

    /// Extract a contiguous column slice from an FP32 matrix.
    pub fn slice_columns(
        &self,
        source: &NativeTensor,
        start: usize,
        width: usize,
    ) -> Result<NativeTensor> {
        if source.device != self.provider.device().ordinal()
            || !source.shape.float32
            || width == 0
            || start
                .checked_add(width)
                .is_none_or(|end| end > source.shape.columns)
        {
            return Err(failure("invalid FP32 column slice bounds or device"));
        }
        let output = self.float_shape(TensorValueShape {
            rows: source.shape.rows,
            columns: width,
            float32: true,
        })?;
        self.copy_columns(source, start, &output, 0, width)?;
        Ok(output)
    }

    /// Extract one row from an FP32 matrix as a `[1, columns]` tensor.
    pub fn extract_row(&self, source: &NativeTensor, row: usize) -> Result<NativeTensor> {
        if source.device != self.provider.device().ordinal()
            || !source.shape.float32
            || row >= source.shape.rows
        {
            return Err(failure("invalid FP32 row extraction bounds or device"));
        }
        let output = self.float_shape(TensorValueShape {
            rows: 1,
            columns: source.shape.columns,
            float32: true,
        })?;
        self.copy_row(source, row, &output, 0)?;
        Ok(output)
    }

    pub(super) fn copy_row(
        &self,
        source: &NativeTensor,
        source_row: usize,
        output: &NativeTensor,
        output_row: usize,
    ) -> Result<()> {
        self.launch(
            self.recorder(&[source], output),
            "tensor_copy_row_f32",
            grid(output.shape.columns.div_ceil(256))?,
            (
                source.pointer(),
                output.pointer(),
                output.shape.columns as u32,
                source_row as u32,
                output_row as u32,
            ),
        )
    }

    pub(super) fn function_vjp(
        &self,
        operation: &Op,
        values: &[Option<NativeTensor>],
        dy: &NativeTensor,
    ) -> Result<Vec<(usize, NativeTensor)>> {
        let input = |id: usize| {
            values[id]
                .as_ref()
                .ok_or_else(|| failure("missing numerical function primal"))
        };
        let mut contributions = Vec::new();
        match operation {
            Op::Bfloat16 { input } | Op::Finite { input } => {
                contributions.push((*input, dy.clone()))
            }
            Op::Tanh { input: source } | Op::Sigmoid { input: source } => {
                let x = input(*source)?;
                let dx = self.float_shape(x.shape)?;
                self.launch(
                    self.recorder(&[x, dy], &dx),
                    if matches!(operation, Op::Tanh { .. }) {
                        "tensor_tanh_vjp_f32"
                    } else {
                        "tensor_sigmoid_vjp_f32"
                    },
                    grid(dx.elements().div_ceil(256))?,
                    (
                        x.pointer(),
                        dy.pointer(),
                        dx.pointer(),
                        dx.elements() as u64,
                    ),
                )?;
                contributions.push((*source, dx));
            }
            Op::SoftmaxCols { input: source } => {
                let x = input(*source)?;
                let dx = self.float_shape(x.shape)?;
                self.launch(
                    self.recorder(&[x, dy], &dx),
                    "tensor_softmax_cols_vjp_f32",
                    grid(x.shape.columns)?,
                    (
                        x.pointer(),
                        dy.pointer(),
                        dx.pointer(),
                        dimension(x.shape.rows)?,
                        dimension(x.shape.columns)?,
                    ),
                )?;
                contributions.push((*source, dx));
            }
            Op::SoftplusColumn {
                input: source,
                column,
            } => {
                let x = input(*source)?;
                let dx = self.float_shape(x.shape)?;
                self.launch(
                    self.recorder(&[x, dy], &dx),
                    "tensor_softplus_column_vjp_f32",
                    grid(dx.elements().div_ceil(256))?,
                    (
                        x.pointer(),
                        dy.pointer(),
                        dx.pointer(),
                        dx.elements() as u64,
                        dx.shape.columns as u32,
                        *column as u32,
                    ),
                )?;
                contributions.push((*source, dx));
            }
            Op::LayerNorm {
                input: source,
                epsilon,
            } => {
                let x = input(*source)?;
                let dx = self.float_shape(x.shape)?;
                self.launch(
                    self.recorder(&[x, dy], &dx),
                    "tensor_layer_norm_vjp_f32",
                    grid(x.shape.rows)?,
                    (
                        x.pointer(),
                        dy.pointer(),
                        dx.pointer(),
                        dimension(x.shape.columns)?,
                        *epsilon,
                    ),
                )?;
                contributions.push((*source, dx));
            }
            Op::ConcatColumns { inputs } => {
                let mut offset = 0;
                for &id in inputs {
                    let dx = self.float_shape(input(id)?.shape)?;
                    self.copy_columns(dy, offset, &dx, 0, dx.shape.columns)?;
                    offset += dx.shape.columns;
                    contributions.push((id, dx));
                }
            }
            Op::MatMul {
                left,
                right,
                transpose_left,
            } => {
                let (a, b) = (input(*left)?, input(*right)?);
                let (da, db) = (self.float_shape(a.shape)?, self.float_shape(b.shape)?);
                if *transpose_left {
                    // For C = A^T * B: dA = B * dC^T and dB = A * dC.
                    self.gemm(
                        dy,
                        b,
                        &da,
                        true,
                        false,
                        a.shape.columns,
                        a.shape.rows,
                        b.shape.columns,
                        1,
                    )?;
                    self.gemm(
                        dy,
                        a,
                        &db,
                        false,
                        false,
                        b.shape.columns,
                        a.shape.rows,
                        a.shape.columns,
                        1,
                    )?;
                } else {
                    // dA=dC*B^T and dB=A^T*dC, using the forward row-major storage.
                    self.gemm(
                        b,
                        dy,
                        &da,
                        true,
                        false,
                        a.shape.columns,
                        a.shape.rows,
                        b.shape.columns,
                        1,
                    )?;
                    self.gemm(
                        dy,
                        a,
                        &db,
                        false,
                        true,
                        b.shape.columns,
                        a.shape.columns,
                        a.shape.rows,
                        1,
                    )?;
                }
                contributions.extend([(*left, da), (*right, db)]);
            }
            Op::Multiply { left, right }
            | Op::Subtract { left, right }
            | Op::Divide { left, right } => {
                let (x, y) = (input(*left)?, input(*right)?);
                let (dx, dy_right) = (self.float_shape(dy.shape)?, self.float_shape(dy.shape)?);
                let mut recorder = self.recorder(&[x, y, dy], &dx);
                recorder.write(dy_right.storage.as_ref());
                self.launch(
                    recorder,
                    "tensor_binary_vjp_f32",
                    grid(dx.elements().div_ceil(256))?,
                    (
                        x.pointer(),
                        y.pointer(),
                        dy.pointer(),
                        dx.pointer(),
                        dy_right.pointer(),
                        dx.elements() as u64,
                        binary_kind(operation),
                    ),
                )?;
                contributions.extend([(*left, dx), (*right, dy_right)]);
            }
            Op::Select {
                condition,
                positive,
                negative,
            } => {
                let condition = input(*condition)?;
                for (source, branch) in [(*positive, 1u32), (*negative, 0u32)] {
                    let dx = self.float_shape(dy.shape)?;
                    self.launch(
                        self.recorder(&[condition, dy], &dx),
                        "tensor_mask_vjp_f32",
                        grid(dx.elements().div_ceil(256))?,
                        (
                            condition.pointer(),
                            dy.pointer(),
                            dx.pointer(),
                            dx.elements() as u64,
                            branch,
                        ),
                    )?;
                    contributions.push((source, dx));
                }
            }
            Op::Broadcast { input: source } => {
                let dx = self.float_shape(input(*source)?.shape)?;
                self.launch(
                    self.recorder(&[dy], &dx),
                    "tensor_broadcast_vjp_f32",
                    grid(dx.elements().div_ceil(256))?,
                    (
                        dy.pointer(),
                        dx.pointer(),
                        dy.shape.rows as u32,
                        dx.shape.columns as u32,
                    ),
                )?;
                contributions.push((*source, dx));
            }
            Op::GatherColumns {
                input: source,
                indices,
            } => {
                let dx = self.zeros(input(*source)?.shape)?;
                let ids = self.gather_indices(indices)?;
                let mut recorder = LaunchRecorder::new_strict(self.stream);
                recorder
                    .read(dy.storage.as_ref())
                    .read(&ids)
                    .read_write(dx.storage.as_ref());
                self.launch(
                    recorder,
                    "tensor_gather_columns_vjp_f32",
                    grid(dy.elements().div_ceil(256))?,
                    (
                        dy.pointer(),
                        ids.device_ptr_value(),
                        dx.pointer(),
                        dy.elements() as u64,
                        dx.shape.columns as u32,
                        dy.shape.columns as u32,
                    ),
                )?;
                contributions.push((*source, dx));
            }
            Op::Row { input: source, row } => {
                let dx = self.zeros(input(*source)?.shape)?;
                self.copy_row(dy, 0, &dx, *row)?;
                contributions.push((*source, dx));
            }
            Op::Stack { inputs } => {
                for (row, &source) in inputs.iter().enumerate() {
                    let dx = self.float_shape(input(source)?.shape)?;
                    self.copy_row(dy, row, &dx, 0)?;
                    contributions.push((source, dx));
                }
            }
            Op::Zeros { .. } | Op::TokenIndicators { .. } => {}
            _ => return Err(failure("unresolved numerical function reverse operation")),
        }
        Ok(contributions)
    }
}

fn binary_kind(operation: &Op) -> u32 {
    match operation {
        Op::Multiply { .. } => 0,
        Op::Subtract { .. } => 1,
        Op::Divide { .. } => 2,
        _ => unreachable!("binary arithmetic dispatcher"),
    }
}
