//! Reverse execution of the same numerical graph, with FP32 cotangents.

use super::*;

// Loss, changed NLL sum, kept NLL sum, and a flag for any nonfinite forward output.
const EXAMPLE_SCALARS: usize = 4;

/// A supervised loss on a native numerical output row.
#[derive(Clone, Copy)]
pub enum TensorLoss<'a> {
    /// Whole-frame event and conditional-colour NLL at every refinement depth.
    DenseGrid(DenseGridTarget<'a>),
    /// Cross entropy over every original vocabulary coordinate.
    Token {
        /// Original vocabulary ID of the supervised next token.
        target: u32,
    },
    /// Categorical NLL on all but the last coordinate, optionally fitting a continuous target.
    CategoricalRegression {
        /// Observed class in the categorical part of the row.
        target: u32,
        /// Optional target for the final scalar, with half squared error.
        regression: Option<f32>,
    },
    /// Weighted categorical NLL and an independently observed, unit-weight regression loss.
    WeightedCategoricalRegression {
        /// Observed class in the categorical part of the row.
        target: u32,
        /// Optional target for the final scalar, with half squared error.
        regression: Option<f32>,
        /// Contribution of this class observation to the objective and its normalization.
        class_weight: f32,
    },
    /// Pairwise preference loss weighted by the measured difference between alternatives.
    WeightedBinary {
        /// Coordinate subtracted in the margin.
        negative: u32,
        /// Coordinate added in the margin.
        positive: u32,
        /// Whether the positive coordinate should rank higher.
        outcome: bool,
        /// Positive, finite strength of the observed preference.
        weight: f32,
    },
    /// Bernoulli NLL of sigmoid(logit[positive] - logit[negative]).
    Binary {
        /// Original ID whose logit is subtracted.
        negative: u32,
        /// Original ID whose logit represents outcome one.
        positive: u32,
        /// Observed binary target.
        outcome: bool,
    },
}

impl TensorLoss<'_> {
    fn normalization_weight(self) -> f32 {
        match self {
            Self::WeightedCategoricalRegression { class_weight, .. } => class_weight,
            _ => 1.0,
        }
    }

    fn arguments(self, vocabulary: usize) -> Result<(u32, u32, u32, u32, f32)> {
        match self {
            Self::Token { target } if (target as usize) < vocabulary => Ok((0, target, 0, 0, 0.0)),
            Self::CategoricalRegression { target, regression }
            | Self::WeightedCategoricalRegression {
                target, regression, ..
            } if vocabulary >= 2
                && (target as usize) < vocabulary - 1
                && regression.is_none_or(f32::is_finite) =>
            {
                Ok((
                    if regression.is_some() { 3 } else { 2 },
                    target,
                    0,
                    0,
                    regression.unwrap_or_default(),
                ))
            }
            Self::WeightedBinary {
                negative,
                positive,
                outcome,
                weight,
            } if negative != positive
                && (negative as usize) < vocabulary
                && (positive as usize) < vocabulary
                && weight.is_finite()
                && weight > 0.0 =>
            {
                Ok((4, u32::from(outcome), negative, positive, weight))
            }
            Self::Binary {
                negative,
                positive,
                outcome,
            } if negative != positive
                && (negative as usize) < vocabulary
                && (positive as usize) < vocabulary =>
            {
                Ok((1, u32::from(outcome), negative, positive, 0.0))
            }
            _ => Err(failure(
                "training target is outside the vocabulary or binary IDs coincide",
            )),
        }
    }
}

/// Immutable per-parameter optimizer version. Forks share old state until update.
#[derive(Clone)]
pub struct TensorAdamState {
    parameter: usize,
    forward: NativeTensor,
    master: NativeTensor,
    first: NativeTensor,
    second: NativeTensor,
    step: u64,
}

impl TensorAdamState {
    /// Retained master, first and second moments in their durable storage order.
    pub fn snapshot_tensors(&self) -> [&NativeTensor; 3] {
        [&self.master, &self.first, &self.second]
    }

    /// Completed updates for the exact retained parameter version.
    pub fn step(&self) -> u64 {
        self.step
    }
}

/// Scalars from a completed minibatch update, before publication by its owner.
pub struct TensorTrainingResult {
    /// Mean pre-update loss across the supplied causal prefixes.
    pub mean_loss: f32,
    /// L2 norm of the mean FP32 gradient, before clipping to one.
    pub gradient_norm: f32,
    /// Unweighted final-depth NLL sums over the changed and kept cells.
    pub grid_nll_sums: [f64; 2],
    /// Mean data gradient norms by physical parameter, before clipping and weight decay.
    pub parameter_gradient_norms: Vec<(usize, f32)>,
    /// Completed update count supplied by the publishing model owner.
    pub step: u64,
}

impl TensorExecutor {
    /// Restore optimizer bytes only when they agree with their actual typed
    /// forward view, have finite moments and satisfy the zero-step contract.
    pub fn restore_optimizer(
        &self,
        parameter: usize,
        forward: &NativeTensor,
        master: NativeTensor,
        first: NativeTensor,
        second: NativeTensor,
        step: u64,
    ) -> Result<TensorAdamState> {
        if forward.device != self.provider.device().ordinal()
            || [&master, &first, &second].iter().any(|tensor| {
                !tensor.shape.float32
                    || tensor.device != forward.device
                    || tensor.shape.rows != forward.shape.rows
                    || tensor.shape.columns != forward.shape.columns
            })
        {
            return Err(failure(
                "restored optimizer storage differs from its physical parameter",
            ));
        }
        let state = TensorAdamState {
            parameter,
            forward: forward.clone(),
            master,
            first,
            second,
            step,
        };
        let invalid = self.adam_error_flag()?;
        self.check_adam_state(&state, &invalid, 0)?;
        let mut flag = [u32::MAX];
        self.provider
            .dtoh_sync_copy_into_tracked(&invalid, &mut flag)?;
        if flag[0] != u32::MAX {
            return Err(failure(
                "snapshot optimizer/master/forward bytes violate the numerical state contract",
            ));
        }
        Ok(state)
    }

    fn adam_error_flag(&self) -> Result<TrackedCudaSlice<u32>> {
        let mut flag = self.workspace_buffer::<u32>(1)?;
        self.provider
            .htod_sync_copy_into_tracked(&[u32::MAX], &mut flag)?;
        Ok(flag)
    }

    fn check_adam_state(
        &self,
        state: &TensorAdamState,
        invalid: &TrackedCudaSlice<u32>,
        slot: u32,
    ) -> Result<()> {
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        for tensor in [&state.master, &state.first, &state.second] {
            recorder.read(tensor.storage.as_ref());
        }
        if !Arc::ptr_eq(&state.forward.storage, &state.master.storage) {
            recorder.read(state.forward.storage.as_ref());
        }
        recorder.read_write(invalid);
        self.launch(
            recorder,
            "tensor_check_adam_state_f32",
            grid(state.master.elements().div_ceil(256))?,
            (
                state.forward.pointer(),
                state.master.pointer(),
                state.first.pointer(),
                state.second.pointer(),
                invalid.device_ptr_value(),
                state.master.elements() as u64,
                state.step,
                u32::from(state.forward.shape.float32),
                slot,
            ),
        )
    }

    pub(super) fn float_shape(&self, shape: TensorValueShape) -> Result<NativeTensor> {
        self.allocate_tensor(TensorValueShape {
            float32: true,
            ..shape
        })
    }

    pub(super) fn as_float(&self, input: &NativeTensor) -> Result<NativeTensor> {
        if input.shape.float32 {
            return Ok(input.clone());
        }
        let output = self.float_shape(input.shape)?;
        self.launch(
            self.recorder(&[input], &output),
            "tensor_bf16_to_f32",
            grid(output.elements().div_ceil(256))?,
            (input.pointer(), output.pointer(), output.elements() as u64),
        )?;
        Ok(output)
    }

    pub(super) fn zeros(&self, shape: TensorValueShape) -> Result<NativeTensor> {
        let output = self.float_shape(shape)?;
        self.launch(
            self.recorder(&[], &output),
            "tensor_fill_f32",
            grid(output.elements().div_ceil(256))?,
            (output.pointer(), output.elements() as u64),
        )?;
        Ok(output)
    }

    pub(super) fn accumulate(
        &self,
        slot: &mut Option<NativeTensor>,
        contribution: NativeTensor,
    ) -> Result<()> {
        if let Some(previous) = slot.as_ref() {
            if previous.shape != contribution.shape {
                return Err(failure("cotangent shape mismatch"));
            }
            let output = self.float_shape(previous.shape)?;
            self.launch(
                self.recorder(&[previous, &contribution], &output),
                "tensor_accumulate_f32",
                grid(output.elements().div_ceil(256))?,
                (
                    previous.pointer(),
                    contribution.pointer(),
                    output.pointer(),
                    output.elements() as u64,
                ),
            )?;
            *slot = Some(output);
        } else {
            *slot = Some(contribution);
        }
        Ok(())
    }

    pub(super) fn attention_pack(
        &self,
        input: &NativeTensor,
        heads: usize,
        source_heads: usize,
        head_dim: usize,
    ) -> Result<NativeTensor> {
        let output = self.allocate_tensor(TensorValueShape {
            rows: heads * input.shape.rows,
            columns: head_dim,
            float32: input.shape.float32,
        })?;
        self.launch(
            self.recorder(&[input], &output),
            if input.shape.float32 {
                "tensor_attention_pack_f32"
            } else {
                "tensor_attention_pack_bf16"
            },
            grid(output.elements().div_ceil(256))?,
            (
                input.pointer(),
                output.pointer(),
                output.elements() as u64,
                input.shape.rows as u32,
                heads as u32,
                source_heads as u32,
                head_dim as u32,
            ),
        )?;
        Ok(output)
    }

    fn attention_reduce(
        &self,
        input: &NativeTensor,
        sequence: usize,
        heads: usize,
        source_heads: usize,
        head_dim: usize,
    ) -> Result<NativeTensor> {
        let output = self.float_shape(TensorValueShape {
            rows: sequence,
            columns: source_heads * head_dim,
            float32: true,
        })?;
        self.launch(
            self.recorder(&[input], &output),
            "tensor_attention_reduce_f32",
            grid(output.elements().div_ceil(256))?,
            (
                input.pointer(),
                output.pointer(),
                output.elements() as u64,
                sequence as u32,
                heads as u32,
                source_heads as u32,
                head_dim as u32,
            ),
        )?;
        Ok(output)
    }

    pub(super) fn attention_probabilities(
        &self,
        scores: &NativeTensor,
        sequence: usize,
        head_dim: usize,
        bidirectional: bool,
    ) -> Result<NativeTensor> {
        let output = self.allocate_tensor(scores.shape)?;
        self.launch(
            self.recorder(&[scores], &output),
            "tensor_attention_softmax_bf16",
            grid(scores.shape.rows)?,
            (
                scores.pointer(),
                output.pointer(),
                sequence as u32,
                1.0f32 / (head_dim as f32).sqrt(),
                u32::from(bidirectional),
            ),
        )?;
        Ok(output)
    }

    fn attention_vjp(
        &self,
        query: &NativeTensor,
        key: &NativeTensor,
        value: &NativeTensor,
        cotangent: &NativeTensor,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        bidirectional: bool,
    ) -> Result<(NativeTensor, NativeTensor, NativeTensor)> {
        let sequence = query.shape.rows;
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
        let probabilities = self.as_float(&self.attention_probabilities(
            &scores,
            sequence,
            head_dim,
            bidirectional,
        )?)?;
        let (q, k, v) = (self.as_float(&q)?, self.as_float(&k)?, self.as_float(&v)?);
        let dy = self.attention_pack(cotangent, heads, heads, head_dim)?;
        let dv = self.float_shape(v.shape)?;
        self.gemm(
            &dy,
            &probabilities,
            &dv,
            false,
            true,
            head_dim,
            sequence,
            sequence,
            heads,
        )?;
        let dp = self.float_shape(scores.shape)?;
        self.gemm(
            &v, &dy, &dp, true, false, sequence, sequence, head_dim, heads,
        )?;
        drop(v);
        drop(dy);
        drop(probabilities);
        let ds = self.float_shape(scores.shape)?;
        self.launch(
            self.recorder(&[&scores, &dp], &ds),
            "tensor_attention_softmax_vjp_f32",
            grid(heads * sequence)?,
            (
                scores.pointer(),
                dp.pointer(),
                ds.pointer(),
                sequence as u32,
                1.0f32 / (head_dim as f32).sqrt(),
                u32::from(bidirectional),
            ),
        )?;
        drop(dp);
        drop(scores);
        let dq = self.float_shape(q.shape)?;
        self.gemm(
            &k, &ds, &dq, false, false, head_dim, sequence, sequence, heads,
        )?;
        let dk = self.float_shape(k.shape)?;
        self.gemm(
            &q, &ds, &dk, false, true, head_dim, sequence, sequence, heads,
        )?;
        Ok((
            self.attention_reduce(&dq, sequence, heads, heads, head_dim)?,
            self.attention_reduce(&dk, sequence, heads, kv_heads, head_dim)?,
            self.attention_reduce(&dv, sequence, heads, kv_heads, head_dim)?,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn gradients(
        &self,
        program: &TensorProgram,
        parameters: &[NativeTensor],
        trainable: &[usize],
        inputs: TensorInputs<'_>,
        prediction_position: usize,
        history_span: Option<(usize, usize)>,
        loss: TensorLoss<'_>,
        scalars: &DeviceMemoryView<f32>,
    ) -> Result<Vec<NativeTensor>> {
        self.gradients_with_io(
            program,
            parameters,
            trainable,
            inputs,
            prediction_position,
            history_span,
            loss,
            scalars,
            0,
            None,
            None,
            false,
        )
        .map(|(grads, _, _)| grads)
    }

    #[allow(clippy::too_many_arguments)]
    fn gradients_with_io(
        &self,
        program: &TensorProgram,
        parameters: &[NativeTensor],
        trainable: &[usize],
        inputs: TensorInputs<'_>,
        prediction_position: usize,
        history_span: Option<(usize, usize)>,
        loss: TensorLoss<'_>,
        scalars: &DeviceMemoryView<f32>,
        trailing_state_columns: usize,
        extra_output_cotangent: Option<&NativeTensor>,
        input_cotangent_arg: Option<usize>,
        capture_final_state: bool,
    ) -> Result<(
        Vec<NativeTensor>,
        Option<NativeTensor>,
        Option<NativeTensor>,
    )> {
        let mut trainable_active = vec![false; program.operations.len()];
        let mut active = vec![false; program.operations.len()];
        for (id, operation) in program.operations.iter().enumerate() {
            let is_trainable = operation
                .parameter()
                .is_some_and(|parameter| trainable.contains(&parameter));
            let is_tracked_arg = input_cotangent_arg.is_some_and(
                |arg| matches!(operation, Op::Argument { argument } if *argument == arg),
            );
            trainable_active[id] = is_trainable
                || operation
                    .inputs()
                    .iter()
                    .any(|&input| trainable_active[input]);
            active[id] = is_trainable
                || is_tracked_arg
                || operation.inputs().iter().any(|&input| active[input]);
        }
        if !trainable_active[program.output] {
            return Err(failure("trainable parameter does not reach the output"));
        }
        let mut retained = vec![false; program.operations.len()];
        for (id, operation) in program.operations.iter().enumerate().rev() {
            if active[id] && (id == program.output || retained[id]) {
                for input in operation.inputs() {
                    retained[input] = true;
                }
            }
        }
        let (mut values, _) = self.execute_retaining(
            program,
            parameters,
            inputs,
            prediction_position,
            history_span,
            &retained,
            None,
            None,
        )?;
        let logits = values[program.output]
            .as_ref()
            .ok_or_else(|| failure("missing training logits"))?;
        self.flag_nonfinite(logits, &scalars.slice(3..4))?;
        let captured_final_state = if capture_final_state {
            if trailing_state_columns == 0 {
                return Err(failure(
                    "final state capture requires positive trailing_state_columns",
                ));
            }
            let tail_start = logits
                .shape
                .columns
                .checked_sub(trailing_state_columns)
                .ok_or_else(|| failure("trailing state columns exceed output width"))?;
            let tail = self.slice_columns(logits, tail_start, trailing_state_columns)?;
            Some(self.extract_row(&tail, 0)?)
        } else {
            None
        };
        let losses = scalars.slice(..3);
        let seed = if let TensorLoss::DenseGrid(target) = loss {
            let value_columns: usize = if target.has_signed_value_head { 2 } else { 0 };
            let tail_columns = value_columns
                .checked_add(trailing_state_columns)
                .ok_or_else(|| failure("trailing column count overflow"))?;
            if tail_columns > 0 {
                let logits_columns = logits
                    .shape
                    .columns
                    .checked_sub(tail_columns)
                    .filter(|&cols| cols > 0)
                    .ok_or_else(|| {
                        failure("trailing value or state columns exceed output width")
                    })?;
                let logits_slice = self.slice_columns(logits, 0, logits_columns)?;
                let loss_seed = self.dense_grid_loss(&logits_slice, target, &losses)?;
                let full_seed = self.zeros(logits.shape)?;
                self.copy_columns(&loss_seed, 0, &full_seed, 0, logits_columns)?;
                if value_columns > 0 {
                    self.dense_grid_scalar_loss(
                        logits,
                        &full_seed,
                        &losses.slice(..1),
                        logits_columns,
                        target.value,
                        target.value_weight,
                        target.value_huber_delta,
                    )?;
                    self.dense_grid_scalar_loss(
                        logits,
                        &full_seed,
                        &losses.slice(..1),
                        logits_columns + 1,
                        target.q_value,
                        target.q_weight,
                        target.value_huber_delta,
                    )?;
                }
                if let Some(extra) = extra_output_cotangent {
                    if trailing_state_columns == 0
                        || extra.shape.rows != logits.shape.rows
                        || extra.shape.columns != trailing_state_columns
                        || !extra.shape.float32
                        || extra.device != self.provider.device().ordinal()
                    {
                        return Err(failure("trailing state cotangent shape or device differs"));
                    }
                    self.copy_columns(
                        extra,
                        0,
                        &full_seed,
                        logits_columns + value_columns,
                        trailing_state_columns,
                    )?;
                }
                full_seed
            } else {
                if extra_output_cotangent.is_some() {
                    return Err(failure(
                        "trailing state cotangent supplied without trailing state columns",
                    ));
                }
                if target.value_weight != 0.0 || target.q_weight != 0.0 {
                    return Err(failure(
                        "value or q target supplied without signed_value_head",
                    ));
                }
                self.dense_grid_loss(logits, target, &losses)?
            }
        } else {
            if trailing_state_columns > 0 || extra_output_cotangent.is_some() {
                return Err(failure(
                    "trailing state cotangents are only supported with dense grid targets",
                ));
            }
            let seed = self.float_shape(logits.shape)?;
            let width = logits.elements();
            let (kind, target, negative, positive, regression) = loss.arguments(width)?;
            let mut recorder = self.recorder(&[logits], &seed);
            recorder.write(&losses.slice(..1));
            self.launch(
                recorder,
                "tensor_loss_f32",
                grid(1)?,
                (
                    logits.pointer(),
                    seed.pointer(),
                    *losses.device_ptr(),
                    u32::try_from(width)
                        .map_err(|_| failure("supervised output width exceeds u32"))?,
                    kind,
                    target,
                    negative,
                    positive,
                    regression,
                    loss.normalization_weight(),
                ),
            )?;
            seed
        };
        let mut cotangents: Vec<Option<NativeTensor>> = vec![None; program.operations.len()];
        cotangents[program.output] = Some(seed);
        let mut parameter_gradients: Vec<Option<NativeTensor>> = vec![None; trainable.len()];
        let mut input_cotangent: Option<NativeTensor> = None;
        for id in (0..program.operations.len()).rev() {
            // Later consumers have finished. This VJP reads the operation's inputs.
            values[id] = None;
            let Some(dy) = cotangents[id].take() else {
                continue;
            };
            let input = |index: usize| {
                values[index]
                    .as_ref()
                    .ok_or_else(|| failure("missing retained primal"))
            };
            let mut contributions = Vec::new();
            match program.operations[id] {
                Op::Linear {
                    input: source,
                    weight,
                } => {
                    let shape = input(source)?.shape;
                    if let Some(slot) = trainable.iter().position(|&id| id == weight) {
                        let x = self.as_float(input(source)?)?;
                        let dw = self.float_shape(parameters[weight].shape)?;
                        self.gemm(
                            &x,
                            &dy,
                            &dw,
                            false,
                            true,
                            shape.columns,
                            dy.shape.columns,
                            shape.rows,
                            1,
                        )?;
                        self.accumulate(&mut parameter_gradients[slot], dw)?;
                    }
                    if active[source] {
                        let w = self.as_float(&parameters[weight])?;
                        let dx = self.float_shape(shape)?;
                        self.gemm(
                            &w,
                            &dy,
                            &dx,
                            false,
                            false,
                            shape.columns,
                            shape.rows,
                            dy.shape.columns,
                            1,
                        )?;
                        contributions.push((source, dx));
                    }
                }
                Op::RmsNorm {
                    input: source,
                    weight,
                    epsilon,
                } => {
                    let x = input(source)?;
                    let w = &parameters[weight];
                    let dx = self.float_shape(x.shape)?;
                    self.launch(
                        self.recorder(&[x, w, &dy], &dx),
                        "tensor_rms_norm_vjp_f32",
                        grid(dx.elements() / w.elements())?,
                        (
                            x.pointer(),
                            w.pointer(),
                            dy.pointer(),
                            dx.pointer(),
                            w.elements() as u32,
                            epsilon,
                        ),
                    )?;
                    contributions.push((source, dx));
                }
                Op::Rotary {
                    input: source,
                    heads,
                    head_dim,
                    theta,
                    spatial_grid_side,
                } => {
                    let dx = self.float_shape(dy.shape)?;
                    if let Some(grid_side) = spatial_grid_side {
                        self.launch(
                            self.recorder(&[&dy], &dx),
                            "tensor_rotary_2d_vjp_f32",
                            grid(dx.elements().div_ceil(256))?,
                            (
                                dy.pointer(),
                                dx.pointer(),
                                dx.elements() as u64,
                                heads as u32,
                                head_dim as u32,
                                grid_side as u32,
                                theta,
                            ),
                        )?;
                    } else {
                        self.launch(
                            self.recorder(&[&dy], &dx),
                            "tensor_rotary_vjp_f32",
                            grid(dx.elements().div_ceil(256))?,
                            (
                                dy.pointer(),
                                dx.pointer(),
                                dx.elements() as u64,
                                heads as u32,
                                head_dim as u32,
                                theta,
                            ),
                        )?;
                    }
                    contributions.push((source, dx));
                }
                Op::Attention {
                    bidirectional,
                    query,
                    key,
                    value,
                    heads,
                    kv_heads,
                    head_dim,
                } => {
                    let (dq, dk, dv) = self.attention_vjp(
                        input(query)?,
                        input(key)?,
                        input(value)?,
                        &dy,
                        heads,
                        kv_heads,
                        head_dim,
                        bidirectional,
                    )?;
                    contributions.extend([(query, dq), (key, dk), (value, dv)]);
                }
                Op::Add { left, right } => contributions.extend([(left, dy.clone()), (right, dy)]),
                Op::SiluGate { gate, value } => {
                    let (x, y) = (input(gate)?, input(value)?);
                    let (dx, dv) = (self.float_shape(x.shape)?, self.float_shape(y.shape)?);
                    let mut recorder = self.recorder(&[x, y, &dy], &dx);
                    recorder.write(dv.storage.as_ref());
                    self.launch(
                        recorder,
                        "tensor_silu_gate_vjp_f32",
                        grid(dx.elements().div_ceil(256))?,
                        (
                            x.pointer(),
                            y.pointer(),
                            dy.pointer(),
                            dx.pointer(),
                            dv.pointer(),
                            dx.elements() as u64,
                        ),
                    )?;
                    contributions.extend([(gate, dx), (value, dv)]);
                }
                Op::PredictionRow { input: source } => {
                    let dx = self.float_shape(input(source)?.shape)?;
                    self.launch(
                        self.recorder(&[&dy], &dx),
                        "tensor_prediction_row_vjp_f32",
                        grid(dx.elements().div_ceil(256))?,
                        (
                            dy.pointer(),
                            dx.pointer(),
                            dx.elements() as u64,
                            dx.shape.columns as u32,
                            prediction_position as u32,
                        ),
                    )?;
                    contributions.push((source, dx));
                }
                Op::Float32 { input: source } => contributions.push((source, dy)),
                Op::Parameter { weight } => {
                    if let Some(slot) = trainable.iter().position(|&id| id == weight) {
                        self.accumulate(&mut parameter_gradients[slot], dy)?;
                    }
                }
                Op::Argument { argument } => {
                    if input_cotangent_arg == Some(argument) {
                        self.accumulate(&mut input_cotangent, dy)?;
                    }
                }
                Op::Embedding { .. } => {
                    return Err(failure(
                        "linear training reached an unsupported embedding gradient",
                    ))
                }
                _ => contributions.extend(self.function_vjp(
                    &program.operations[id],
                    &values,
                    &dy,
                )?),
            }
            for (source, contribution) in contributions {
                if active[source] {
                    self.accumulate(&mut cotangents[source], contribution)?;
                }
            }
        }
        let grads = parameter_gradients
            .into_iter()
            .zip(trainable)
            .map(|(gradient, &id)| gradient.map_or_else(|| self.zeros(parameters[id].shape), Ok))
            .collect::<Result<Vec<_>>>()?;
        Ok((grads, input_cotangent, captured_final_state))
    }

    /// Initialize an FP32 master and zero moments from the actual physical parameter.
    pub fn optimizer(&self, parameter: usize, value: &NativeTensor) -> Result<TensorAdamState> {
        if value.device != self.provider.device().ordinal() {
            return Err(failure("optimizer requires this provider's parameter"));
        }
        let master = self.as_float(value)?;
        self.require_finite(&master, &format!("parameter {parameter} initial master"))?;
        Ok(TensorAdamState {
            parameter,
            forward: value.clone(),
            master,
            first: self.zeros(value.shape)?,
            second: self.zeros(value.shape)?,
            step: 0,
        })
    }

    /// Train the selected parameters on original token prefixes.
    pub fn train_parameters(
        &self,
        parameters: &[NativeTensor],
        states: &[(&TensorAdamState, f32)],
        batch: &[(
            &TensorProgram,
            &[u32],
            usize,
            Option<(usize, usize)>,
            TensorLoss<'_>,
        )],
    ) -> Result<(
        Vec<(usize, NativeTensor, TensorAdamState)>,
        TensorTrainingResult,
    )> {
        let inputs = batch
            .iter()
            .map(|&(program, ids, position, span, loss)| {
                (program, TensorInputs::Tokens(ids), position, span, loss)
            })
            .collect::<Vec<_>>();
        self.train_inputs(parameters, states, &inputs)
    }

    /// Differentiate all selected parameters in one reverse pass per prefix,
    /// clip their joint mean gradient, and prepare an atomic set of Adam updates.
    pub fn train_inputs(
        &self,
        parameters: &[NativeTensor],
        states: &[(&TensorAdamState, f32)],
        batch: &[(
            &TensorProgram,
            TensorInputs<'_>,
            usize,
            Option<(usize, usize)>,
            TensorLoss<'_>,
        )],
    ) -> Result<(
        Vec<(usize, NativeTensor, TensorAdamState)>,
        TensorTrainingResult,
    )> {
        self.train_inputs_with_weight_decay(parameters, states, batch, 0.0)
    }

    fn validate_optimizer_states(
        parameters: &[NativeTensor],
        states: &[(&TensorAdamState, f32)],
        weight_decay: f32,
    ) -> Result<Vec<usize>> {
        if !weight_decay.is_finite() || weight_decay < 0.0 {
            return Err(failure("weight decay must be finite and nonnegative"));
        }
        if states.is_empty() {
            return Err(failure("training requires data and selected parameters"));
        }
        // The shared Adam status encodes four possible failing fields per parameter.
        if states.len() > u32::MAX as usize / 4 {
            return Err(failure("too many optimizer states for a minibatch"));
        }
        let ids = states
            .iter()
            .map(|(state, _)| state.parameter)
            .collect::<Vec<_>>();
        let mut unique = std::collections::HashSet::new();
        for (state, rate) in states {
            let parameter = parameters
                .get(state.parameter)
                .ok_or_else(|| failure("optimizer parameter is absent"))?;
            if !unique.insert(state.parameter)
                || !rate.is_finite()
                || *rate <= 0.0
                || !Arc::ptr_eq(&parameter.storage, &state.forward.storage)
            {
                return Err(failure(
                    "optimizer identity, uniqueness or learning rate differs",
                ));
            }
            state
                .step
                .checked_add(1)
                .ok_or_else(|| failure("optimizer step overflow"))?;
        }
        Ok(ids)
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_adam_update(
        &self,
        parameters: &[NativeTensor],
        states: &[(&TensorAdamState, f32)],
        ids: &[usize],
        sums: Vec<Option<NativeTensor>>,
        scalars: &TrackedCudaSlice<f32>,
        loss_slots: usize,
        inverse_mass: f32,
        weight_decay: f32,
    ) -> Result<(
        Vec<(usize, NativeTensor, TensorAdamState)>,
        TensorTrainingResult,
    )> {
        let mut gradients = Vec::with_capacity(ids.len());
        for (slot, sum) in sums.into_iter().enumerate() {
            let sum = sum.ok_or_else(|| failure("empty gradient accumulation"))?;
            let gradient = self.float_shape(sum.shape)?;
            self.launch(
                self.recorder(&[&sum], &gradient),
                "tensor_scale_f32",
                grid(sum.elements().div_ceil(256))?,
                (
                    sum.pointer(),
                    gradient.pointer(),
                    sum.elements() as u64,
                    inverse_mass,
                ),
            )?;
            let partials = self.float_shape(TensorValueShape {
                rows: 1,
                columns: gradient.elements().div_ceil(256),
                float32: true,
            })?;
            self.launch(
                self.recorder(&[&gradient], &partials),
                "tensor_sum_squares_f32",
                grid(partials.elements())?,
                (
                    gradient.pointer(),
                    partials.pointer(),
                    gradient.elements() as u64,
                ),
            )?;
            let square = scalars.slice(loss_slots + slot..loss_slots + slot + 1);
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
            gradients.push(gradient);
        }

        // A nonfinite contribution remains nonfinite through gradient addition, scaling
        // and the sum of squares. Check it together with the losses before clipping.
        let slots = loss_slots + ids.len();
        let mut host = vec![0.0f32; slots];
        self.provider
            .dtoh_sync_copy_into_tracked(scalars, &mut host)?;
        let (losses, squares) = host.split_at(loss_slots);
        let mut mean_loss = 0.0f32;
        let mut grid_nll_sums = [0.0f64; 2];
        for (i, values) in losses.chunks_exact(EXAMPLE_SCALARS).enumerate() {
            if values[3] != 0.0 {
                return Err(failure(format!(
                    "nonfinite program output in minibatch example {i}"
                )));
            }
            if values[..3].iter().any(|v| !v.is_finite()) {
                return Err(failure(format!("nonfinite loss in minibatch example {i}")));
            }
            mean_loss += values[0] * inverse_mass;
            grid_nll_sums[0] += f64::from(values[1]);
            grid_nll_sums[1] += f64::from(values[2]);
        }
        if !mean_loss.is_finite() {
            return Err(failure("nonfinite minibatch loss"));
        }
        let mut squared_norm = 0.0f32;
        let mut parameter_gradient_norms = Vec::with_capacity(ids.len());
        for (&id, &square) in ids.iter().zip(squares) {
            if !square.is_finite() {
                return Err(failure(format!(
                    "nonfinite gradient norm for parameter {id}"
                )));
            }
            squared_norm += square;
            parameter_gradient_norms.push((id, square.sqrt()));
        }
        let gradient_norm = squared_norm.sqrt();
        if !gradient_norm.is_finite() {
            return Err(failure("nonfinite global gradient norm"));
        }
        let mut updates = Vec::with_capacity(states.len());
        let invalid = self.adam_error_flag()?;
        for (slot, ((state, rate), gradient)) in states.iter().zip(gradients).enumerate() {
            let step = state.step + 1;
            let master = self.float_shape(state.master.shape)?;
            let forward = if parameters[state.parameter].shape.float32 {
                master.clone()
            } else {
                self.allocate_tensor(parameters[state.parameter].shape)?
            };
            let next = TensorAdamState {
                parameter: state.parameter,
                forward: forward.clone(),
                master,
                first: self.float_shape(state.first.shape)?,
                second: self.float_shape(state.second.shape)?,
                step,
            };
            let mut recorder = self.recorder(
                &[&state.master, &state.first, &state.second, &gradient],
                &next.master,
            );
            recorder
                .write(next.first.storage.as_ref())
                .write(next.second.storage.as_ref());
            self.launch(
                recorder,
                "tensor_adam_f32",
                grid(gradient.elements().div_ceil(256))?,
                (
                    state.master.pointer(),
                    state.first.pointer(),
                    state.second.pointer(),
                    gradient.pointer(),
                    next.master.pointer(),
                    next.first.pointer(),
                    next.second.pointer(),
                    gradient.elements() as u64,
                    *rate,
                    1.0f32 / gradient_norm.max(1.0),
                    1.0f32 - 0.9f32.powf(step as f32),
                    1.0f32 - 0.999f32.powf(step as f32),
                    weight_decay,
                ),
            )?;
            if !forward.shape.float32 {
                self.launch(
                    self.recorder(&[&next.master], &forward),
                    "tensor_f32_to_bf16",
                    grid(forward.elements().div_ceil(256))?,
                    (
                        next.master.pointer(),
                        forward.pointer(),
                        forward.elements() as u64,
                    ),
                )?;
            }
            self.check_adam_state(&next, &invalid, slot as u32)?;
            updates.push((state.parameter, forward, next));
        }
        let mut flag = [u32::MAX];
        self.provider
            .dtoh_sync_copy_into_tracked(&invalid, &mut flag)?;
        if flag[0] != u32::MAX {
            let id = ids[flag[0] as usize / 4];
            let field =
                ["master", "first moment", "second moment", "forward view"][flag[0] as usize % 4];
            return Err(failure(format!("invalid Adam {field} for parameter {id}")));
        }
        Ok((
            updates,
            TensorTrainingResult {
                mean_loss,
                grid_nll_sums,
                parameter_gradient_norms,
                gradient_norm,
                step: states
                    .iter()
                    .map(|(state, _)| state.step + 1)
                    .max()
                    .unwrap_or(0),
            },
        ))
    }

    /// Apply one AdamW update after accumulating and clipping the whole batch gradient.
    pub fn train_inputs_with_weight_decay(
        &self,
        parameters: &[NativeTensor],
        states: &[(&TensorAdamState, f32)],
        batch: &[(
            &TensorProgram,
            TensorInputs<'_>,
            usize,
            Option<(usize, usize)>,
            TensorLoss<'_>,
        )],
        weight_decay: f32,
    ) -> Result<(
        Vec<(usize, NativeTensor, TensorAdamState)>,
        TensorTrainingResult,
    )> {
        if batch.is_empty() {
            return Err(failure("training requires data and selected parameters"));
        }
        let ids = Self::validate_optimizer_states(parameters, states, weight_decay)?;
        let mut mass = 0.0f64;
        for (_, _, _, _, loss) in batch {
            let weight = loss.normalization_weight();
            if !weight.is_finite() || weight < 0.0 {
                return Err(failure("categorical weight must be finite and nonnegative"));
            }
            mass += f64::from(weight);
        }
        let inverse_mass = mass.recip() as f32;
        if !inverse_mass.is_finite() || inverse_mass <= 0.0 {
            return Err(failure(
                "training requires positive representable normalization",
            ));
        }
        let loss_slots = batch
            .len()
            .checked_mul(EXAMPLE_SCALARS)
            .ok_or_else(|| failure("minibatch scalar count overflow"))?;
        let slots = loss_slots
            .checked_add(ids.len())
            .ok_or_else(|| failure("minibatch scalar count overflow"))?;
        let scalars = self.workspace_buffer::<f32>(slots)?;
        let mut clear = LaunchRecorder::new_strict(self.stream);
        clear.write(&scalars);
        self.launch(
            clear,
            "tensor_fill_f32",
            grid(slots.div_ceil(256))?,
            (scalars.device_ptr_value(), slots as u64),
        )?;

        let mut sums: Vec<Option<NativeTensor>> = vec![None; ids.len()];
        for (i, &(program, tokens, position, history_span, loss)) in batch.iter().enumerate() {
            let gradients = self.gradients(
                program,
                parameters,
                &ids,
                tokens,
                position,
                history_span,
                loss,
                &scalars.slice(i * EXAMPLE_SCALARS..(i + 1) * EXAMPLE_SCALARS),
            )?;
            for (sum, gradient) in sums.iter_mut().zip(gradients) {
                self.accumulate(sum, gradient)?;
            }
        }
        self.finalize_adam_update(
            parameters,
            states,
            &ids,
            sums,
            &scalars,
            loss_slots,
            inverse_mass,
            weight_decay,
        )
    }

    /// Apply one AdamW update using exact checkpointed truncated-BPTT across chunks.
    /// Each step carries its recurrent state row `[1, state_columns]` into row 0 of
    /// argument `state_argument`, reading the next state from the trailing `state_columns`
    /// of the program output. State resets to zero at the start of every chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn train_sequences_with_weight_decay(
        &self,
        program: &TensorProgram,
        parameters: &[NativeTensor],
        states: &[(&TensorAdamState, f32)],
        chunks: &[Vec<(Vec<NativeTensor>, DenseGridTarget<'_>)>],
        state_argument: usize,
        state_columns: usize,
        weight_decay: f32,
    ) -> Result<(
        Vec<(usize, NativeTensor, TensorAdamState)>,
        TensorTrainingResult,
    )> {
        let (updates, result, _) = self.train_sequences_with_options(
            program,
            parameters,
            states,
            chunks,
            state_argument,
            state_columns,
            None,
            None,
            false,
            weight_decay,
        )?;
        Ok((updates, result))
    }

    /// Apply one AdamW update using exact checkpointed truncated-BPTT across chunks,
    /// with optional per-chunk detached initial states (or precomputed carried states from
    /// an open-loop rollout forward pass) and optional extraction of each chunk's final
    /// detached `[1, state_columns]` state row without an extra forward pass.
    #[allow(clippy::too_many_arguments)]
    pub fn train_sequences_with_options(
        &self,
        program: &TensorProgram,
        parameters: &[NativeTensor],
        states: &[(&TensorAdamState, f32)],
        chunks: &[Vec<(Vec<NativeTensor>, DenseGridTarget<'_>)>],
        state_argument: usize,
        state_columns: usize,
        initial_states: Option<&[Option<NativeTensor>]>,
        precomputed_carried_rows: Option<&[Vec<Option<NativeTensor>>]>,
        return_final_states: bool,
        weight_decay: f32,
    ) -> Result<(
        Vec<(usize, NativeTensor, TensorAdamState)>,
        TensorTrainingResult,
        Vec<NativeTensor>,
    )> {
        if chunks.is_empty() || chunks.iter().any(Vec::is_empty) {
            return Err(failure("sequence training requires nonempty chunks"));
        }
        if state_columns == 0 {
            return Err(failure(
                "sequence training with recurrent state requires positive state_columns",
            ));
        }
        if initial_states.is_some() && precomputed_carried_rows.is_some() {
            return Err(failure(
                "initial_states and precomputed_carried_rows cannot both be supplied",
            ));
        }
        let expected_state_shape = TensorValueShape {
            rows: 1,
            columns: state_columns,
            float32: true,
        };
        let validate_state_row = |row: &NativeTensor| -> Result<()> {
            if row.shape != expected_state_shape || row.device != self.provider.device().ordinal() {
                return Err(failure(
                    "carried sequence state row differs from expected shape or device",
                ));
            }
            Ok(())
        };
        if let Some(init) = initial_states {
            if init.len() != chunks.len() {
                return Err(failure("initial_states length differs from chunks length"));
            }
            for row in init.iter().flatten() {
                validate_state_row(row)?;
            }
        }
        if let Some(precomputed) = precomputed_carried_rows {
            if precomputed.len() != chunks.len() {
                return Err(failure(
                    "precomputed_carried_rows length differs from chunks length",
                ));
            }
            for (chunk, carried) in chunks.iter().zip(precomputed) {
                if carried.len() != chunk.len() {
                    return Err(failure(
                        "precomputed_carried_rows chunk length differs from chunk length",
                    ));
                }
                for row in carried.iter().flatten() {
                    validate_state_row(row)?;
                }
            }
        }
        let ids = Self::validate_optimizer_states(parameters, states, weight_decay)?;
        let total_steps = chunks
            .iter()
            .try_fold(0usize, |acc, chunk| acc.checked_add(chunk.len()))
            .ok_or_else(|| failure("sequence step count overflow"))?;
        let inverse_mass = (total_steps as f64).recip() as f32;
        if !inverse_mass.is_finite() || inverse_mass <= 0.0 {
            return Err(failure(
                "training requires positive representable normalization",
            ));
        }
        let loss_slots = total_steps
            .checked_mul(EXAMPLE_SCALARS)
            .ok_or_else(|| failure("minibatch scalar count overflow"))?;
        let slots = loss_slots
            .checked_add(ids.len())
            .ok_or_else(|| failure("minibatch scalar count overflow"))?;
        let scalars = self.workspace_buffer::<f32>(slots)?;
        let mut clear = LaunchRecorder::new_strict(self.stream);
        clear.write(&scalars);
        self.launch(
            clear,
            "tensor_fill_f32",
            grid(slots.div_ceil(256))?,
            (scalars.device_ptr_value(), slots as u64),
        )?;

        let mut sums: Vec<Option<NativeTensor>> = vec![None; ids.len()];
        let mut final_states: Vec<NativeTensor> = if return_final_states {
            Vec::with_capacity(chunks.len())
        } else {
            Vec::new()
        };
        let mut step_offset = 0usize;
        for (chunk_idx, chunk) in chunks.iter().enumerate() {
            let carried_rows: Vec<Option<NativeTensor>> =
                if let Some(pre) = precomputed_carried_rows {
                    for (base_inputs, _) in chunk {
                        if base_inputs.len() != state_argument {
                            return Err(failure(
                                "sequence step base inputs differ from state_argument index",
                            ));
                        }
                        if base_inputs.is_empty() {
                            return Err(failure("sequence step requires at least one observation"));
                        }
                    }
                    pre[chunk_idx].clone()
                } else {
                    // Forward pass retaining only the [1, state_columns] carried row per step (O(1) VRAM).
                    let mut rows_out: Vec<Option<NativeTensor>> = Vec::with_capacity(chunk.len());
                    let mut current_row: Option<NativeTensor> =
                        initial_states.and_then(|init| init[chunk_idx].clone());
                    for (t, (base_inputs, _)) in chunk.iter().enumerate() {
                        if base_inputs.len() != state_argument {
                            return Err(failure(
                                "sequence step base inputs differ from state_argument index",
                            ));
                        }
                        let rows = base_inputs
                            .first()
                            .ok_or_else(|| {
                                failure("sequence step requires at least one observation")
                            })?
                            .shape
                            .rows;
                        rows_out.push(current_row.clone());
                        if t + 1 < chunk.len() {
                            let mut step_inputs = Vec::with_capacity(base_inputs.len() + 1);
                            step_inputs.extend(base_inputs.iter().cloned());
                            step_inputs.push(self.state_prefix(
                                rows,
                                state_columns,
                                current_row.as_ref(),
                            )?);
                            let (output, _) = self.execute_inputs(
                                program,
                                parameters,
                                TensorInputs::Observations(&step_inputs),
                                0,
                                None,
                                None,
                            )?;
                            let tail_start =
                                output.shape.columns.checked_sub(state_columns).ok_or_else(
                                    || failure("sequence output narrower than state_columns"),
                                )?;
                            let tail = self.slice_columns(&output, tail_start, state_columns)?;
                            current_row = Some(self.extract_row(&tail, 0)?);
                        }
                    }
                    rows_out
                };

            // Reverse pass recomputing one step at a time and propagating dh_{t+1} -> dh_t.
            let mut dh_next: Option<NativeTensor> = None;
            let mut chunk_final_state: Option<NativeTensor> = None;
            for (t, (base_inputs, target)) in chunk.iter().enumerate().rev() {
                let rows = base_inputs[0].shape.rows;
                let mut step_inputs = Vec::with_capacity(base_inputs.len() + 1);
                step_inputs.extend(base_inputs.iter().cloned());
                step_inputs.push(self.state_prefix(
                    rows,
                    state_columns,
                    carried_rows[t].as_ref(),
                )?);
                let slot = step_offset + t;
                let capture_final = return_final_states && t + 1 == chunk.len();
                let (step_grads, dx_ep, captured) = self.gradients_with_io(
                    program,
                    parameters,
                    &ids,
                    TensorInputs::Observations(&step_inputs),
                    0,
                    None,
                    TensorLoss::DenseGrid(*target),
                    &scalars.slice(slot * EXAMPLE_SCALARS..(slot + 1) * EXAMPLE_SCALARS),
                    state_columns,
                    dh_next.as_ref(),
                    (t > 0).then_some(state_argument),
                    capture_final,
                )?;
                if capture_final {
                    chunk_final_state = captured;
                }
                for (sum, gradient) in sums.iter_mut().zip(step_grads) {
                    self.accumulate(sum, gradient)?;
                }
                dh_next = dx_ep;
            }
            if return_final_states {
                final_states.push(
                    chunk_final_state
                        .ok_or_else(|| failure("missing captured final sequence state"))?,
                );
            }
            step_offset += chunk.len();
        }
        let (updates, result) = self.finalize_adam_update(
            parameters,
            states,
            &ids,
            sums,
            &scalars,
            loss_slots,
            inverse_mass,
            weight_decay,
        )?;
        Ok((updates, result, final_states))
    }
}
