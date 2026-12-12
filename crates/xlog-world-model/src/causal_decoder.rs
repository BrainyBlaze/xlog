//! Checkpoint-backed causal numerical programs and their retained outputs.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::causal_snapshot::{
    CausalDecoderSnapshot, CausalSnapshotDescription, NativeAdaptation, OptimizerSnapshot,
};
use crate::checkpoint::CausalDecoderCheckpoint;
use crate::qwen4_moe::loader::read_json_file as read_qwen4_json_file;
use crate::qwen4_moe::{
    is_qwen4_delta_snapshot, PleStorageMode, Qwen4HybridCache, Qwen4LoopSchedule, Qwen4MoeEngine,
    Qwen4PixelValues, Qwen4TextConfig,
};
use xlog_core::{MemoryBudget, Result, XlogError};
use xlog_cuda::memory::TrackedCudaSlice;
use xlog_cuda::tensor::{
    LogitSelection, NativeTensor, RetainedHostUpload, TensorAdamState, TensorExecutor,
    TensorInputs, TensorLoss, TensorTrainingResult,
};
use xlog_cuda::{CudaProviderBuilder, DlpackManagedTensor};
use xlog_ir::tensor::{TensorProgram, TensorSignature, TensorValueShape};
use xlog_logic::function::FunctionRegistry;

pub mod acquired;
mod comparison;
pub mod edits;
pub mod grid;
pub mod grid_world;

fn native_executor(
    device: usize,
    memory_budget_bytes: u64,
    state_bytes: u64,
) -> Result<Arc<TensorExecutor>> {
    if memory_budget_bytes <= state_bytes {
        return Err(XlogError::Compilation(
            "memory budget must exceed actual native state bytes to admit execution workspace"
                .into(),
        ));
    }
    Ok(Arc::new(
        CudaProviderBuilder::new(device, MemoryBudget::with_limit(memory_budget_bytes))
            .build_tensor_executor()?,
    ))
}

/// Seeded SplitMix64 stream used for numerical initialization and proposal sampling.
struct NumericalSeed(u64);

impl NumericalSeed {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }

    fn index(&mut self, upper: usize) -> usize {
        ((u128::from(self.next()) * upper as u128) >> 64) as usize
    }

    fn weight(&mut self, fan_in: usize) -> f32 {
        let uniform = (self.next() >> 40) as f32 / 16_777_216.0;
        (2.0 * uniform - 1.0) * (3.0 / fan_in as f32).sqrt()
    }
}

fn initialize_matrix(
    executor: &TensorExecutor,
    parameter: &xlog_ir::tensor::TensorParameter,
    random: Option<&mut NumericalSeed>,
) -> Result<NativeTensor> {
    let [rows, columns] = parameter.linear_dimensions()?;
    let mut bytes = vec![0u8; parameter.bytes()?];
    if let Some(seed) = random {
        for word in bytes.chunks_exact_mut(4) {
            word.copy_from_slice(&seed.weight(columns).to_le_bytes());
        }
    }
    let mut tensor = executor.allocate_tensor(TensorValueShape {
        rows,
        columns,
        float32: true,
    })?;
    executor.write_tensor(&mut tensor, 0, &bytes)?;
    Ok(tensor)
}

fn initialize_scaled_matrix(
    executor: &TensorExecutor,
    parameter: &xlog_ir::tensor::TensorParameter,
    random: &mut NumericalSeed,
    scale: f32,
) -> Result<NativeTensor> {
    let [rows, columns] = parameter.linear_dimensions()?;
    let mut bytes = vec![0u8; parameter.bytes()?];
    for word in bytes.chunks_exact_mut(4) {
        word.copy_from_slice(&(random.weight(columns) * scale).to_le_bytes());
    }
    let mut tensor = executor.allocate_tensor(TensorValueShape {
        rows,
        columns,
        float32: true,
    })?;
    executor.write_tensor(&mut tensor, 0, &bytes)?;
    Ok(tensor)
}

fn initialize_constant_matrix(
    executor: &TensorExecutor,
    parameter: &xlog_ir::tensor::TensorParameter,
    value: f32,
) -> Result<NativeTensor> {
    let [rows, columns] = parameter.linear_dimensions()?;
    let mut bytes = vec![0u8; parameter.bytes()?];
    let encoded = value.to_le_bytes();
    for word in bytes.chunks_exact_mut(4) {
        word.copy_from_slice(&encoded);
    }
    let mut tensor = executor.allocate_tensor(TensorValueShape {
        rows,
        columns,
        float32: true,
    })?;
    executor.write_tensor(&mut tensor, 0, &bytes)?;
    Ok(tensor)
}

fn initialize_identity_matrix(
    executor: &TensorExecutor,
    parameter: &xlog_ir::tensor::TensorParameter,
) -> Result<NativeTensor> {
    let [rows, columns] = parameter.linear_dimensions()?;
    let mut bytes = vec![0u8; parameter.bytes()?];
    let one = 1.0f32.to_le_bytes();
    for i in 0..rows.min(columns) {
        let offset = (i * columns + i) * 4;
        bytes[offset..offset + 4].copy_from_slice(&one);
    }
    let mut tensor = executor.allocate_tensor(TensorValueShape {
        rows,
        columns,
        float32: true,
    })?;
    executor.write_tensor(&mut tensor, 0, &bytes)?;
    Ok(tensor)
}

/// Versioned weights and executable numerical definition on one native provider.
pub struct NativeCausalModel {
    executor: Arc<TensorExecutor>,
    parameters: Vec<NativeTensor>,
    functions: Arc<FunctionRegistry>,
    version: Arc<()>,
    entrypoint: String,
    checkpoint_identity: [u8; 32],
    device: usize,
    optimizers: BTreeMap<usize, TensorAdamState>,
    adaptation: NativeAdaptation,
    qwen4: Option<Box<Qwen4MoeEngine>>,
}

/// One retained `[1, hidden_size]` FP32 final hidden-state row on the model CUDA device.
pub struct NativeHiddenState {
    executor: Arc<TensorExecutor>,
    tensor: NativeTensor,
    nonfinite_flag: Option<Arc<TrackedCudaSlice<u32>>>,
    /// Hidden width of the model backbone.
    pub hidden_size: usize,
    /// CUDA device ordinal of the retained hidden state.
    pub device: usize,
}

impl NativeHiddenState {
    fn ensure_finite(&self) -> Result<()> {
        if let Some(flag) = &self.nonfinite_flag {
            self.executor
                .check_nonfinite_flag(flag, "qwen4 last_hidden_state")?;
        }
        Ok(())
    }

    /// Export the native `[1, hidden_size]` FP32 tensor via DLPack with retained ownership.
    pub fn export(&self) -> Result<DlpackManagedTensor> {
        self.ensure_finite()?;
        self.tensor.export()
    }

    /// Copy the `[1, hidden_size]` FP32 hidden state to host memory.
    pub fn read(&self) -> Result<Vec<f32>> {
        self.ensure_finite()?;
        self.executor.read_f32_vec(&self.tensor)
    }
}

/// One complete vocabulary row, retaining its storage and original provider.
pub struct NativeLogits {
    executor: Arc<TensorExecutor>,
    tensor: NativeTensor,
    last_hidden_state: Option<NativeTensor>,
    nonfinite_flag: Option<Arc<TrackedCudaSlice<u32>>>,
    pending_uploads: Mutex<Vec<RetainedHostUpload>>,
    entrypoint: String,
    disabled_definition: Option<String>,
    /// Calls to the selected definition replaced in this prefix, including scan steps.
    pub disabled_calls: usize,
    /// Zero-based input position whose next-token distribution was computed.
    pub prediction_position: usize,
    /// Width of the complete vocabulary, including reserved token IDs.
    pub vocabulary_size: usize,
    /// CUDA device ordinal of the retained output.
    pub device: usize,
}

fn register(registry: &mut FunctionRegistry, name: &str, program: TensorProgram) -> Result<()> {
    registry.register(xlog_logic::ast::FuncDef::numerical(
        name.to_owned(),
        program,
    )?)?;
    Ok(())
}

impl NativeCausalModel {
    fn numerical_body(&self, signature: TensorSignature) -> TensorProgram {
        TensorProgram {
            signature,
            parameters: vec![],
            operations: vec![],
            output: 0,
            vocabulary: self.program().vocabulary,
            max_context: self.program().max_context,
        }
    }

    fn program(&self) -> &TensorProgram {
        self.functions
            .numerical(&self.entrypoint)
            .expect("validated immutable decoder definition")
    }

    fn add_matrix(
        &mut self,
        program: &mut TensorProgram,
        name: String,
        rows: usize,
        columns: usize,
        seed: &mut NumericalSeed,
    ) -> Result<usize> {
        let id = self.add_frozen_matrix(program, name, rows, columns, seed)?;
        self.optimizers
            .insert(id, self.executor.optimizer(id, &self.parameters[id])?);
        Ok(id)
    }

    fn add_frozen_matrix(
        &mut self,
        program: &mut TensorProgram,
        name: String,
        rows: usize,
        columns: usize,
        seed: &mut NumericalSeed,
    ) -> Result<usize> {
        let parameter = xlog_ir::tensor::TensorParameter {
            name,
            shape: vec![rows, columns],
            float32: true,
        };
        let tensor = initialize_matrix(&self.executor, &parameter, Some(seed))?;
        let id = program.parameters.len();
        self.parameters.push(tensor);
        program.parameters.push(parameter);
        Ok(id)
    }

    fn add_zero_projection(
        &mut self,
        program: &mut TensorProgram,
        parameter: xlog_ir::tensor::TensorParameter,
    ) -> Result<usize> {
        let id = program.parameters.len();
        let (value, optimizer) = self.zero_projection(id, &parameter)?;
        self.parameters.push(value);
        self.optimizers.insert(id, optimizer);
        program.parameters.push(parameter);
        Ok(id)
    }

    fn zero_projection(
        &self,
        id: usize,
        parameter: &xlog_ir::tensor::TensorParameter,
    ) -> Result<(NativeTensor, TensorAdamState)> {
        let tensor = initialize_matrix(&self.executor, parameter, None)?;
        let optimizer = self.executor.optimizer(id, &tensor)?;
        Ok((tensor, optimizer))
    }

    /// Import local config.json and authentic SafeTensors shards, then publish
    /// the model only after every parameter and tied alias has been checked.
    pub fn from_checkpoint(
        directory: &Path,
        device: usize,
        memory_budget_bytes: u64,
        max_context: usize,
    ) -> Result<Self> {
        Self::from_checkpoint_with_options(
            directory,
            device,
            memory_budget_bytes,
            max_context,
            PleStorageMode::HostPinned,
        )
    }

    /// Import a local SafeTensors checkpoint with explicit PLE storage selection for Qwen4 MoE.
    pub fn from_checkpoint_with_options(
        directory: &Path,
        device: usize,
        memory_budget_bytes: u64,
        max_context: usize,
        ple_storage: PleStorageMode,
    ) -> Result<Self> {
        let config_bytes = read_qwen4_json_file(&directory.join("config.json"))?;
        let config_json: serde_json::Value = serde_json::from_slice(&config_bytes)
            .map_err(|error| XlogError::Compilation(format!("decoder checkpoint JSON: {error}")))?;
        if Qwen4TextConfig::is_qwen4_config(&config_json) {
            let engine = Qwen4MoeEngine::from_checkpoint(
                directory,
                device,
                memory_budget_bytes,
                max_context,
                ple_storage,
            )?;
            let executor = Arc::clone(engine.executor());
            let checkpoint_identity = *engine.checkpoint_identity();
            return Ok(Self {
                executor,
                parameters: Vec::new(),
                functions: Arc::new(FunctionRegistry::new()),
                version: Arc::new(()),
                entrypoint: "qwen4_moe::forward".into(),
                checkpoint_identity,
                device,
                optimizers: BTreeMap::new(),
                adaptation: NativeAdaptation::default(),
                qwen4: Some(Box::new(engine)),
            });
        }
        let mut checkpoint = CausalDecoderCheckpoint::open(directory, max_context)?;
        let weight_bytes =
            checkpoint
                .program()
                .parameters
                .iter()
                .try_fold(0u64, |total, parameter| {
                    total
                        .checked_add(parameter.bytes()? as u64)
                        .ok_or_else(|| XlogError::Compilation("checkpoint size overflow".into()))
                })?;
        let executor = native_executor(device, memory_budget_bytes, weight_bytes)?;
        let mut parameters = Vec::with_capacity(checkpoint.program().parameters.len());
        for parameter in &checkpoint.program().parameters {
            let (rows, columns) = match parameter.shape.as_slice() {
                &[columns] => (1, columns),
                &[rows, columns] => (rows, columns),
                _ => {
                    return Err(XlogError::Compilation(
                        "decoder parameter must be a vector or matrix".into(),
                    ))
                }
            };
            parameters.push(executor.allocate_parameter(rows, columns)?);
        }
        let checkpoint_identity = checkpoint
            .load(|id, offset, bytes| executor.write_tensor(&mut parameters[id], offset, bytes))?;
        Ok(Self {
            executor,
            parameters,
            functions: Arc::clone(checkpoint.functions()),
            version: Arc::new(()),
            entrypoint: checkpoint.entrypoint().into(),
            checkpoint_identity,
            device,
            optimizers: BTreeMap::new(),
            adaptation: NativeAdaptation::default(),
            qwen4: None,
        })
    }

    /// Save actual program/parameter/optimizer bytes and a caller-owned immutable
    /// application payload. Existing paths are never overwritten. The returned
    /// identity is SHA256 of this entire self-contained SafeTensors snapshot.
    pub fn save_snapshot(&self, path: &Path, application_state: Vec<u8>) -> Result<[u8; 32]> {
        if let Some(engine) = self.qwen4.as_deref() {
            return engine.save_delta_snapshot(path, &application_state);
        }
        let optimizers = self
            .optimizers
            .iter()
            .map(|(parameter, state)| OptimizerSnapshot {
                parameter: *parameter,
                step: state.step(),
            })
            .collect();
        let description = CausalSnapshotDescription::new(
            Arc::clone(&self.functions),
            self.entrypoint.clone(),
            self.checkpoint_identity,
            optimizers,
            self.adaptation.clone(),
            application_state,
        );
        let mut tensors = self.parameters.iter().collect::<Vec<_>>();
        for state in self.optimizers.values() {
            tensors.extend(state.snapshot_tensors());
        }
        CausalDecoderSnapshot::write(path, &description, |id, offset, bytes| {
            self.executor.read_tensor(tensors[id], offset, bytes)
        })
    }

    /// Restore the exact saved bytes on a fresh native provider. Supports both full Qwen3
    /// snapshots and compact SHA-256-verified Qwen4 MoE delta snapshots.
    pub fn from_snapshot(
        path: &Path,
        expected_identity: [u8; 32],
        device: usize,
        memory_budget_bytes: u64,
    ) -> Result<(Self, Vec<u8>)> {
        Self::from_snapshot_with_base(path, expected_identity, device, memory_budget_bytes, None)
    }

    /// Cold-restore from a snapshot with an optional `base_checkpoint_dir` override for
    /// Qwen4 MoE delta snapshots (whose `base_checkpoint_identity` SHA-256 is always verified).
    pub fn from_snapshot_with_base(
        path: &Path,
        expected_identity: [u8; 32],
        device: usize,
        memory_budget_bytes: u64,
        base_checkpoint_dir: Option<&Path>,
    ) -> Result<(Self, Vec<u8>)> {
        if is_qwen4_delta_snapshot(path)? {
            let (engine, application_state) = Qwen4MoeEngine::from_delta_snapshot(
                path,
                expected_identity,
                device,
                memory_budget_bytes,
                base_checkpoint_dir,
            )?;
            let executor = Arc::clone(engine.executor());
            let checkpoint_identity = *engine.checkpoint_identity();
            let completed_updates = engine.completed_updates();
            return Ok((
                Self {
                    executor,
                    parameters: Vec::new(),
                    functions: Arc::new(FunctionRegistry::new()),
                    version: Arc::new(()),
                    entrypoint: "qwen4_moe::forward".into(),
                    checkpoint_identity,
                    device,
                    optimizers: BTreeMap::new(),
                    adaptation: NativeAdaptation {
                        completed_updates,
                        ..NativeAdaptation::default()
                    },
                    qwen4: Some(Box::new(engine)),
                },
                application_state,
            ));
        }
        let snapshot = CausalDecoderSnapshot::open(path, expected_identity)?;
        let roster = snapshot.description().tensors()?;
        let state_bytes = roster.iter().try_fold(0u64, |total, tensor| {
            total
                .checked_add(tensor.bytes()? as u64)
                .ok_or_else(|| XlogError::Compilation("snapshot allocation extent overflow".into()))
        })?;
        let executor = native_executor(device, memory_budget_bytes, state_bytes)?;
        let mut tensors = roster
            .iter()
            .map(|tensor| {
                executor.allocate_tensor(TensorValueShape {
                    rows: tensor.rows,
                    columns: tensor.columns,
                    float32: tensor.float32,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let description = snapshot
            .load(|id, offset, bytes| executor.write_tensor(&mut tensors[id], offset, bytes))?;
        let state = tensors.split_off(description.program()?.parameters.len());
        let mut state = state.into_iter();
        let mut optimizers = BTreeMap::new();
        for optimizer in &description.optimizers {
            let mut take = || {
                state.next().ok_or_else(|| {
                    XlogError::Compilation("snapshot optimizer roster is incomplete".into())
                })
            };
            let restored = executor.restore_optimizer(
                optimizer.parameter,
                &tensors[optimizer.parameter],
                take()?,
                take()?,
                take()?,
                optimizer.step,
            )?;
            optimizers.insert(optimizer.parameter, restored);
        }
        Ok((
            Self {
                executor,
                parameters: tensors,
                functions: description.functions,
                version: Arc::new(()),
                entrypoint: description.entrypoint,
                checkpoint_identity: description.checkpoint_identity,
                device,
                optimizers,
                adaptation: description.adaptation,
                qwen4: None,
            },
            description.application_state,
        ))
    }

    /// Fork a candidate with one trainable MLP down projection. Frozen weights
    /// and existing optimizer versions share storage until a successful update.
    pub fn fork_trainable(&self, down_projection_layer: usize) -> Result<Self> {
        if let Some(engine) = self.qwen4.as_deref() {
            let forked = engine.fork_trainable(down_projection_layer)?;
            return Ok(Self {
                executor: Arc::clone(&self.executor),
                parameters: Vec::new(),
                functions: Arc::clone(&self.functions),
                version: Arc::new(()),
                entrypoint: self.entrypoint.clone(),
                checkpoint_identity: self.checkpoint_identity,
                device: self.device,
                optimizers: BTreeMap::new(),
                adaptation: self.adaptation.clone(),
                qwen4: Some(Box::new(forked)),
            });
        }
        let name = format!("model.layers.{down_projection_layer}.mlp.down_proj.weight");
        let parameter = self
            .program()
            .parameters
            .iter()
            .position(|entry| entry.name == name)
            .ok_or_else(|| XlogError::Compilation("trainable decoder layer is absent".into()))?;
        if !self.adaptation.insertions.is_empty() {
            if self.adaptation.down_projection != Some(parameter) {
                return Err(XlogError::Compilation(
                    "fork_candidate preserves an acquired model's actual trainable roles".into(),
                ));
            }
            return Ok(self.fork_candidate());
        }
        if self
            .adaptation
            .down_projection
            .is_some_and(|id| id != parameter)
        {
            return Err(XlogError::Compilation(
                "a candidate retains its selected down projection".into(),
            ));
        }
        let mut candidate = self.fork_candidate();
        if !candidate.optimizers.contains_key(&parameter) {
            candidate.optimizers.insert(
                parameter,
                self.executor
                    .optimizer(parameter, &self.parameters[parameter])?,
            );
        }
        candidate.adaptation.down_projection = Some(parameter);
        candidate.adaptation.trainable = vec![parameter];
        if let Some(grid) = &candidate.adaptation.grid {
            candidate
                .adaptation
                .trainable
                .extend([grid.sensor, grid.readout]);
        }
        Ok(candidate)
    }

    /// Continue an immutable model version with exactly the same active roles,
    /// definitions, physical aliases and optimizer states, including frozen controls.
    pub fn fork_candidate(&self) -> Self {
        Self {
            executor: Arc::clone(&self.executor),
            parameters: self.parameters.clone(),
            functions: Arc::clone(&self.functions),
            version: Arc::clone(&self.version),
            entrypoint: self.entrypoint.clone(),
            checkpoint_identity: self.checkpoint_identity,
            device: self.device,
            optimizers: self.optimizers.clone(),
            adaptation: self.adaptation.clone(),
            qwen4: self.qwen4.as_ref().map(|e| Box::new(e.fork_shared())),
        }
    }

    /// One mean-minibatch binary NLL update, using only the supplied original IDs.
    /// The caller owns data selection and the global attempt/update budget.
    pub fn fit_binary(
        &mut self,
        token_ids: &[Vec<u32>],
        prediction_positions: &[usize],
        outcomes: &[bool],
        negative_token_id: u32,
        positive_token_id: u32,
        history_spans: Option<&[(usize, usize)]>,
    ) -> Result<TensorTrainingResult> {
        if outcomes.len() != token_ids.len() {
            return Err(XlogError::Compilation(
                "one outcome is required per training prefix".into(),
            ));
        }
        let losses = outcomes
            .iter()
            .map(|&outcome| TensorLoss::Binary {
                negative: negative_token_id,
                positive: positive_token_id,
                outcome,
            })
            .collect::<Vec<_>>();
        self.fit(
            token_ids,
            prediction_positions,
            &losses,
            history_spans,
            false,
        )
    }

    /// One full-vocabulary next-token cross-entropy update. Every target is scored
    /// against all original vocabulary entries, including for editor training.
    /// Train only the permitted down projection unless train_acquired selects the
    /// candidate's current trainable set, leaving older insertions frozen.
    pub fn fit_tokens(
        &mut self,
        token_ids: &[Vec<u32>],
        prediction_positions: &[usize],
        target_ids: &[u32],
        history_spans: Option<&[(usize, usize)]>,
        train_acquired: bool,
    ) -> Result<TensorTrainingResult> {
        if target_ids.len() != token_ids.len() {
            return Err(XlogError::Compilation(
                "one next-token target is required per training prefix".into(),
            ));
        }
        let losses = target_ids
            .iter()
            .map(|&target| TensorLoss::Token { target })
            .collect::<Vec<_>>();
        self.fit(
            token_ids,
            prediction_positions,
            &losses,
            history_spans,
            !train_acquired,
        )
    }

    fn fit(
        &mut self,
        token_ids: &[Vec<u32>],
        prediction_positions: &[usize],
        losses: &[TensorLoss],
        history_spans: Option<&[(usize, usize)]>,
        down_only: bool,
    ) -> Result<TensorTrainingResult> {
        if let Some(engine) = self.qwen4.as_deref_mut() {
            if history_spans.is_some() {
                return Err(XlogError::Compilation(
                    "history_spans is not used by Qwen4 MoE top-block fitting".into(),
                ));
            }
            let _ = down_only;
            let result = engine.fit_losses(token_ids, prediction_positions, losses)?;
            self.version = Arc::new(());
            self.adaptation.completed_updates = result.step;
            return Ok(result);
        }
        if token_ids.is_empty()
            || prediction_positions.len() != token_ids.len()
            || losses.len() != token_ids.len()
        {
            return Err(XlogError::Compilation(
                "training requires equally sized nonempty prefixes, positions and targets".into(),
            ));
        }
        if history_spans.is_some_and(|spans| spans.len() != token_ids.len()) {
            return Err(XlogError::Compilation(
                "one raw history span is required per prefix".into(),
            ));
        }
        let ids = if down_only {
            self.adaptation
                .down_projection
                .into_iter()
                .collect::<Vec<_>>()
        } else {
            self.adaptation.trainable.clone()
        };
        let mut programs = Vec::with_capacity(token_ids.len());
        for (index, (tokens, &position)) in token_ids.iter().zip(prediction_positions).enumerate() {
            let span = history_spans.map(|spans| spans[index]);
            self.validate_history_span(tokens.len(), span)?;
            programs.push(self.functions.compile_numerical(
                &self.entrypoint,
                tokens.len(),
                position,
                span,
            )?);
        }
        let batch = token_ids
            .iter()
            .zip(prediction_positions)
            .zip(losses)
            .enumerate()
            .map(|(index, ((tokens, &position), &loss))| {
                (
                    &programs[index],
                    TensorInputs::Tokens(tokens),
                    position,
                    history_spans.map(|spans| spans[index]),
                    loss,
                )
            })
            .collect::<Vec<_>>();
        self.fit_inputs(&ids, &batch)
    }

    fn fit_inputs(
        &mut self,
        ids: &[usize],
        batch: &[(
            &TensorProgram,
            TensorInputs<'_>,
            usize,
            Option<(usize, usize)>,
            TensorLoss,
        )],
    ) -> Result<TensorTrainingResult> {
        if self
            .adaptation
            .comparison
            .as_ref()
            .is_some_and(|c| ids != [c.projection])
        {
            return Err(XlogError::Compilation(
                "only the comparison's output connection can be fitted".into(),
            ));
        }
        let states = ids
            .iter()
            .map(|id| {
                self.optimizers
                    .get(id)
                    .map(|state| {
                        (
                            state,
                            if self.program().parameters[*id].float32 {
                                1.0e-3
                            } else {
                                1.0e-5
                            },
                        )
                    })
                    .ok_or_else(|| {
                        XlogError::Compilation("trainable parameter has no optimizer".into())
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let next_step = self
            .adaptation
            .completed_updates
            .checked_add(1)
            .ok_or_else(|| XlogError::Compilation("completed update counter overflow".into()))?;
        let (updates, result) = self
            .executor
            .train_inputs(&self.parameters, &states, batch)?;
        Ok(self.publish_update(updates, result, next_step))
    }

    fn publish_update(
        &mut self,
        updates: Vec<(usize, NativeTensor, TensorAdamState)>,
        mut result: TensorTrainingResult,
        next_step: u64,
    ) -> TensorTrainingResult {
        // Publish only after every new parameter and optimizer version is finite.
        for (id, forward, state) in updates {
            self.parameters[id] = forward;
            self.optimizers.insert(id, state);
        }
        self.version = Arc::new(());
        self.adaptation.completed_updates = next_step;
        result.step = next_step;
        result
    }

    fn validate_history_span(&self, tokens: usize, span: Option<(usize, usize)>) -> Result<()> {
        if (!self.adaptation.insertions.is_empty() && span.is_none())
            || span.is_some_and(|(start, end)| start > end || end > tokens)
        {
            return Err(XlogError::Compilation(
                "acquired execution requires an explicit raw history span within this prefix"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Recompute the supplied causal prefix and return its requested vocabulary row.
    /// With acquired residuals excluded, execute the original decoder definition
    /// using its current trained parameter prefix, without changing model state.
    pub fn forward(
        &self,
        token_ids: &[u32],
        prediction_position: usize,
        history_span: Option<(usize, usize)>,
        include_acquired: bool,
    ) -> Result<NativeLogits> {
        self.forward_with_intervention(
            token_ids,
            prediction_position,
            history_span,
            include_acquired,
            None,
        )
    }

    /// Allocate a fresh hybrid cache for stateful autoregressive Qwen4 MoE decoding.
    pub fn new_qwen4_cache(&self, max_seq_len: Option<usize>) -> Result<Qwen4HybridCache> {
        let engine = self.qwen4.as_deref().ok_or_else(|| {
            XlogError::Compilation(
                "hybrid incremental decoding cache is available only for Qwen4 MoE models".into(),
            )
        })?;
        let cap = max_seq_len.unwrap_or_else(|| engine.config().max_context);
        engine.new_cache(cap)
    }

    /// Execute one prefill or decode chunk against a stateful Qwen4 MoE hybrid cache
    /// (indexed by `(layer_idx, loop_pass)`).
    pub fn forward_with_cache(
        &self,
        token_ids: &[u32],
        prediction_position: usize,
        cache: &mut Qwen4HybridCache,
    ) -> Result<NativeLogits> {
        let engine = self.qwen4.as_deref().ok_or_else(|| {
            XlogError::Compilation(
                "forward_with_cache is available only for Qwen4 MoE models".into(),
            )
        })?;
        let schedule = Qwen4LoopSchedule::single_pass(engine.config().num_hidden_layers);
        let output =
            engine.forward_text_with_cache(token_ids, prediction_position, cache, &schedule)?;
        Ok(NativeLogits {
            executor: Arc::clone(&self.executor),
            tensor: output.logits,
            last_hidden_state: Some(output.last_hidden_state),
            nonfinite_flag: Some(Arc::new(output.nonfinite_flag)),
            pending_uploads: Mutex::new(output.pending_uploads),
            entrypoint: self.entrypoint.clone(),
            disabled_definition: None,
            disabled_calls: 0,
            prediction_position: output.prediction_position,
            vocabulary_size: engine.config().vocab_size,
            device: self.device,
        })
    }

    /// Execute a prefix while optionally disabling one named numerical callee
    /// in the active model. Other calls and their physical parameters are shared.
    pub fn forward_with_intervention(
        &self,
        token_ids: &[u32],
        prediction_position: usize,
        history_span: Option<(usize, usize)>,
        include_acquired: bool,
        disabled_definition: Option<&str>,
    ) -> Result<NativeLogits> {
        if let Some(engine) = self.qwen4.as_deref() {
            if disabled_definition.is_some() {
                return Err(XlogError::Compilation(
                    "named definition intervention is not supported on Qwen4 MoE models".into(),
                ));
            }
            if history_span.is_some() {
                return Err(XlogError::Compilation(
                    "history_span is not used by Qwen4 MoE text forward".into(),
                ));
            }
            let _ = include_acquired;
            let output = engine.forward_text(token_ids, prediction_position)?;
            return Ok(NativeLogits {
                executor: Arc::clone(&self.executor),
                tensor: output.logits,
                last_hidden_state: Some(output.last_hidden_state),
                nonfinite_flag: Some(Arc::new(output.nonfinite_flag)),
                pending_uploads: Mutex::new(output.pending_uploads),
                entrypoint: self.entrypoint.clone(),
                disabled_definition: None,
                disabled_calls: 0,
                prediction_position: output.prediction_position,
                vocabulary_size: engine.config().vocab_size,
                device: self.device,
            });
        }
        self.validate_history_span(token_ids.len(), history_span)?;
        let (entrypoint, parameters) = if include_acquired {
            (self.entrypoint.as_str(), self.parameters.as_slice())
        } else {
            if disabled_definition.is_some() {
                return Err(XlogError::Compilation(
                    "disabling a named definition requires the active decoder".into(),
                ));
            }
            let entrypoint = "model::forward";
            let backbone = self.functions.numerical(entrypoint)?;
            let active = self.program();
            if backbone.signature != TensorSignature::Decoder
                || backbone.vocabulary != active.vocabulary
                || backbone.max_context != active.max_context
                || active.parameters.get(..backbone.parameters.len())
                    != Some(backbone.parameters.as_slice())
            {
                return Err(XlogError::Compilation(
                    "original decoder contract or parameter prefix differs from the active model"
                        .into(),
                ));
            }
            let parameters = self
                .parameters
                .get(..backbone.parameters.len())
                .ok_or_else(|| {
                    XlogError::Compilation(
                        "original decoder parameter allocations are absent".into(),
                    )
                })?;
            (entrypoint, parameters)
        };
        let (program, disabled_calls) = self.functions.compile_numerical_with_intervention(
            entrypoint,
            token_ids.len(),
            prediction_position,
            history_span,
            disabled_definition,
        )?;
        let tensor = self.executor.execute(
            &program,
            parameters,
            token_ids,
            prediction_position,
            history_span,
        )?;
        Ok(NativeLogits {
            executor: Arc::clone(&self.executor),
            tensor,
            last_hidden_state: None,
            nonfinite_flag: None,
            pending_uploads: Mutex::new(Vec::new()),
            entrypoint: entrypoint.to_owned(),
            disabled_definition: disabled_definition.map(str::to_owned),
            disabled_calls,
            prediction_position,
            vocabulary_size: program.vocabulary,
            device: self.device,
        })
    }

    /// Digest of the actual imported configuration and canonical parameter bytes.
    pub fn checkpoint_identity(&self) -> &[u8; 32] {
        &self.checkpoint_identity
    }

    /// Canonical parameter names and completed native optimizer updates.
    /// Imported models return an empty map; frozen trained versions retain their counters.
    pub fn optimizer_steps(&self) -> BTreeMap<String, u64> {
        if let Some(engine) = self.qwen4.as_deref() {
            return engine.optimizer_steps();
        }
        self.optimizers
            .iter()
            .map(|(parameter, state)| {
                (
                    self.program().parameters[*parameter].name.clone(),
                    state.step(),
                )
            })
            .collect()
    }

    /// Maximum accepted input length; longer input is rejected without truncation.
    pub fn max_context(&self) -> usize {
        match self.qwen4.as_deref() {
            Some(engine) => engine.config().max_context,
            None => self.program().max_context,
        }
    }

    /// Complete vocabulary width.
    pub fn vocabulary_size(&self) -> usize {
        match self.qwen4.as_deref() {
            Some(engine) => engine.config().vocab_size,
            None => self.program().vocabulary,
        }
    }

    /// Model family identifier (`"qwen4_moe"`, `"qwen4_moe_text"`, or `"qwen3"`).
    pub fn model_type(&self) -> &str {
        match self.qwen4.as_deref() {
            Some(engine) => engine.config().root_model_type.as_str(),
            None => "qwen3",
        }
    }

    /// Backbone hidden dimension when exposed by the engine (always present for Qwen4 MoE).
    pub fn hidden_size(&self) -> Option<usize> {
        self.qwen4.as_deref().map(|e| e.config().hidden_size)
    }

    /// Execute one multimodal Qwen4 MoE forward pass (stateless when `cache` is `None`, or
    /// updating `cache` with 3D M-RoPE `rope_delta` for subsequent autoregressive decoding).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_multimodal(
        &self,
        token_ids: &[u32],
        pixel_values: Qwen4PixelValues<'_>,
        grid_thw: &[[usize; 3]],
        image_token_spans: Option<&[(usize, usize)]>,
        prediction_position: usize,
        cache: Option<&mut Qwen4HybridCache>,
    ) -> Result<NativeLogits> {
        let engine = self.qwen4.as_deref().ok_or_else(|| {
            XlogError::Compilation(
                "multimodal vision forward is available only for Qwen4 MoE models".into(),
            )
        })?;
        let output = match cache {
            Some(c) => {
                let schedule = Qwen4LoopSchedule::single_pass(engine.config().num_hidden_layers);
                engine.forward_multimodal_with_cache(
                    token_ids,
                    pixel_values,
                    grid_thw,
                    image_token_spans,
                    prediction_position,
                    c,
                    &schedule,
                )?
            }
            None => engine.forward_multimodal(
                token_ids,
                pixel_values,
                grid_thw,
                image_token_spans,
                prediction_position,
            )?,
        };
        Ok(NativeLogits {
            executor: Arc::clone(&self.executor),
            tensor: output.logits,
            last_hidden_state: Some(output.last_hidden_state),
            nonfinite_flag: Some(Arc::new(output.nonfinite_flag)),
            pending_uploads: Mutex::new(output.pending_uploads),
            entrypoint: self.entrypoint.clone(),
            disabled_definition: None,
            disabled_calls: 0,
            prediction_position: output.prediction_position,
            vocabulary_size: engine.config().vocab_size,
            device: self.device,
        })
    }

    /// True when the loaded checkpoint includes a native vision encoder.
    pub fn has_vision(&self) -> bool {
        self.qwen4
            .as_deref()
            .is_some_and(Qwen4MoeEngine::has_vision)
    }

    /// Configured image placeholder token ID for multimodal checkpoints, if present.
    pub fn image_token_id(&self) -> Option<u32> {
        self.qwen4
            .as_deref()
            .and_then(|e| e.config().image_token_id)
    }

    /// Active PLE shard placement mode for Qwen4 MoE models.
    pub fn ple_storage(&self) -> Option<PleStorageMode> {
        self.qwen4.as_deref().map(Qwen4MoeEngine::ple_storage)
    }
}

impl NativeLogits {
    fn resolve_pending_uploads(&self) -> Result<()> {
        let mut uploads = self
            .pending_uploads
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for upload in uploads.iter_mut() {
            upload.resolve()?;
        }
        uploads.clear();
        Ok(())
    }

    fn ensure_finite(&self) -> Result<()> {
        if let Some(flag) = &self.nonfinite_flag {
            self.executor.check_nonfinite_flag(flag, "qwen4 logits")?;
        }
        self.resolve_pending_uploads()
    }

    /// Optional `[1, hidden_size]` FP32 final hidden state produced alongside these logits.
    pub fn last_hidden_state(&self) -> Option<NativeHiddenState> {
        self.last_hidden_state
            .as_ref()
            .map(|tensor| NativeHiddenState {
                executor: Arc::clone(&self.executor),
                tensor: tensor.clone(),
                nonfinite_flag: self.nonfinite_flag.as_ref().map(Arc::clone),
                hidden_size: tensor.shape().columns,
                device: self.device,
            })
    }

    /// Hidden state width if retained by the producing backend.
    pub fn hidden_size(&self) -> Option<usize> {
        self.last_hidden_state.as_ref().map(|t| t.shape().columns)
    }
    /// Optional callee selected for this invocation, even when its call count is zero.
    pub fn disabled_definition(&self) -> Option<&str> {
        self.disabled_definition.as_deref()
    }

    /// Numerical entrypoint actually executed to produce this vocabulary row.
    pub fn entrypoint(&self) -> &str {
        &self.entrypoint
    }

    /// Read only the explicitly requested token logits, in caller order.
    pub fn read(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.ensure_finite()?;
        self.executor.read_logits(&self.tensor, token_ids)
    }

    /// CUDA maxima with minimum-ID ties and the original full-row FP32 digest.
    /// A supplied mask is an exact little-endian bitset; absent means every token.
    pub fn select_greedy(&self, allowed_mask: Option<&[u8]>) -> Result<LogitSelection> {
        self.select_greedy_with_digest(allowed_mask, true)
    }

    /// CUDA maxima with minimum-ID ties and optional full-row SHA-256 digest.
    pub fn select_greedy_with_digest(
        &self,
        allowed_mask: Option<&[u8]>,
        compute_digest: bool,
    ) -> Result<LogitSelection> {
        let out = self.executor.select_greedy_with_options(
            &self.tensor,
            allowed_mask,
            compute_digest,
            self.nonfinite_flag.as_deref(),
        )?;
        self.resolve_pending_uploads()?;
        Ok(out)
    }

    /// CUDA categorical draw at temperature one, with an explicit Philox address.
    /// Scores and the full-row digest refer to the original unperturbed logits.
    pub fn select_categorical(
        &self,
        allowed_mask: Option<&[u8]>,
        seed: u64,
        sequence: u64,
        position: u32,
    ) -> Result<LogitSelection> {
        self.select_categorical_with_digest(allowed_mask, seed, sequence, position, true)
    }

    /// CUDA categorical draw at temperature one with optional full-row SHA-256 digest.
    pub fn select_categorical_with_digest(
        &self,
        allowed_mask: Option<&[u8]>,
        seed: u64,
        sequence: u64,
        position: u32,
        compute_digest: bool,
    ) -> Result<LogitSelection> {
        let out = self.executor.select_categorical_with_options(
            &self.tensor,
            allowed_mask,
            seed,
            sequence,
            position,
            compute_digest,
            self.nonfinite_flag.as_deref(),
        )?;
        self.resolve_pending_uploads()?;
        Ok(out)
    }

    /// Export the native [1, vocabulary] FP32 allocation with retained ownership.
    pub fn export(&self) -> Result<DlpackManagedTensor> {
        self.ensure_finite()?;
        self.tensor.export()
    }
}
