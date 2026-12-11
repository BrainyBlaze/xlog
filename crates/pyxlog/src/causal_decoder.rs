//! Public native decoder ownership; no external model owns the numerical work.

use std::path::PathBuf;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
#[cfg(feature = "host-io")]
use pyo3::types::PyBytes;
use pyo3::types::PyDict;
use xlog_world_model::causal_decoder::grid::GridFitScope;
use xlog_world_model::causal_decoder::{NativeCausalModel, NativeHiddenState, NativeLogits};
use xlog_world_model::qwen4_moe::{PleStorageMode, Qwen4HybridCache, Qwen4PixelValues};

use super::{dlpack_capsule_from_tensor, dlpack_from_py, types::xlog_err};

mod acquisition;
mod edits;
mod grid;
mod grid_world;
pub(crate) use acquisition::PyNativeAcquisitionMask;
pub(crate) use grid::PyGridMemory;
pub(crate) use grid_world::PyNativeGridWorldModel;

pyo3::create_exception!(
    pyxlog,
    NativeFunctionResultNonFiniteError,
    PyRuntimeError,
    "A native finite check observed a nonfinite causal-function result during fit_binary, before committing an update."
);

#[cfg(feature = "host-io")]
fn parse_snapshot_identity(snapshot_identity: &str) -> PyResult<[u8; 32]> {
    if snapshot_identity.len() != 64
        || !snapshot_identity
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(PyValueError::new_err(
            "snapshot_identity must be a 64-digit SHA256",
        ));
    }
    let mut identity = [0u8; 32];
    for (id, byte) in identity.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&snapshot_identity[id * 2..id * 2 + 2], 16)
            .map_err(|_| PyValueError::new_err("invalid snapshot SHA256"))?;
    }
    Ok(identity)
}

/// Stateful incremental KV/QSA/DeltaNet/PLE cache for Qwen4 MoE decoding,
/// indexed internally by `(layer_idx, loop_pass)`.
#[pyclass(name = "NativeCausalCache", module = "pyxlog._native")]
pub(crate) struct PyNativeCausalCache {
    inner: Qwen4HybridCache,
}

#[pymethods]
impl PyNativeCausalCache {
    #[getter]
    fn seq_len(&self) -> usize {
        self.inner.seq_len()
    }

    #[getter]
    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len
    }

    #[getter]
    fn populated_slots(&self) -> usize {
        self.inner.populated_slot_count()
    }

    #[getter]
    fn rope_delta(&self) -> i32 {
        self.inner.rope_delta
    }
}

enum ExtractedPixelValues {
    Host(Vec<f32>),
    Dlpack(xlog_cuda::DlpackManagedTensor),
}

fn extract_pixel_values(obj: &Bound<'_, PyAny>) -> PyResult<ExtractedPixelValues> {
    if obj.hasattr("__dlpack__")? || obj.is_instance_of::<pyo3::types::PyCapsule>() {
        return Ok(ExtractedPixelValues::Dlpack(dlpack_from_py(obj)?));
    }
    if let Ok(flat) = obj.extract::<Vec<f32>>() {
        return Ok(ExtractedPixelValues::Host(flat));
    }
    if let Ok(rows) = obj.extract::<Vec<Vec<f32>>>() {
        let total: usize = rows.iter().map(Vec::len).sum();
        let mut flat = Vec::with_capacity(total);
        for row in rows {
            flat.extend_from_slice(&row);
        }
        return Ok(ExtractedPixelValues::Host(flat));
    }
    Err(PyValueError::new_err(
        "pixel_values must be a CUDA DLPack tensor (BF16/FP32) or a 1D/2D sequence of floats",
    ))
}

/// Retained `[1, hidden_size]` FP32 final hidden state on the model CUDA device.
#[pyclass(name = "NativeHiddenState", module = "pyxlog._native")]
pub(crate) struct PyNativeHiddenState {
    inner: NativeHiddenState,
}

#[pymethods]
impl PyNativeHiddenState {
    #[getter]
    fn shape(&self) -> (usize, usize) {
        (1, self.inner.hidden_size)
    }

    #[getter]
    fn hidden_size(&self) -> usize {
        self.inner.hidden_size
    }

    fn __dlpack_device__(&self) -> (i32, usize) {
        (2, self.inner.device)
    }

    #[pyo3(signature = (stream=None))]
    fn __dlpack__(&self, py: Python<'_>, stream: Option<i64>) -> PyResult<Py<PyAny>> {
        if stream.is_some_and(|value| value == 0 || value < -1) {
            return Err(PyValueError::new_err("invalid DLPack CUDA stream"));
        }
        let tensor = py.detach(|| self.inner.export()).map_err(xlog_err)?;
        dlpack_capsule_from_tensor(py, tensor)
    }

    #[cfg(feature = "host-io")]
    fn read(&self, py: Python<'_>) -> PyResult<Vec<f32>> {
        py.detach(|| self.inner.read()).map_err(xlog_err)
    }
}

/// Native BF16 causal decoder imported from a local SafeTensors checkpoint.
#[pyclass(name = "NativeCausalModel", module = "pyxlog._native")]
pub(crate) struct PyNativeCausalModel {
    inner: NativeCausalModel,
}

#[pymethods]
impl PyNativeCausalModel {
    /// Save a cold native state and application bytes; returns its SHA256 identity.
    #[cfg(feature = "host-io")]
    #[pyo3(signature = (path, *, application_state))]
    fn save_snapshot(
        &self,
        py: Python<'_>,
        path: PathBuf,
        application_state: Vec<u8>,
    ) -> PyResult<String> {
        py.detach(|| self.inner.save_snapshot(&path, application_state))
            .map(|identity| identity.iter().map(|byte| format!("{byte:02x}")).collect())
            .map_err(xlog_err)
    }

    /// Restore a self-contained state and its application bytes after digest validation.
    /// For Qwen4 MoE delta snapshots, `base_checkpoint_dir` optionally overrides the stored
    /// base checkpoint path (whose SHA-256 `base_checkpoint_identity` is always verified).
    #[cfg(feature = "host-io")]
    #[staticmethod]
    #[pyo3(signature = (path, *, snapshot_identity, device, memory_budget_bytes, base_checkpoint_dir=None))]
    fn from_snapshot(
        py: Python<'_>,
        path: PathBuf,
        snapshot_identity: &str,
        device: usize,
        memory_budget_bytes: u64,
        base_checkpoint_dir: Option<PathBuf>,
    ) -> PyResult<(Self, Py<PyBytes>)> {
        let identity = parse_snapshot_identity(snapshot_identity)?;
        let (inner, application_state) = py
            .detach(|| {
                NativeCausalModel::from_snapshot_with_base(
                    &path,
                    identity,
                    device,
                    memory_budget_bytes,
                    base_checkpoint_dir.as_deref(),
                )
            })
            .map_err(xlog_err)?;
        Ok((
            Self { inner },
            PyBytes::new(py, &application_state).unbind(),
        ))
    }

    /// Import config.json and model.safetensors or its indexed shards.
    /// The explicit byte budget covers weights, activations and cuBLAS workspace.
    /// For Qwen4 MoE checkpoints, `ple_storage` chooses `"host_pinned"` (default) or `"device"`.
    #[staticmethod]
    #[pyo3(signature = (directory, *, device, memory_budget_bytes, max_context, ple_storage="host_pinned"))]
    fn from_checkpoint(
        py: Python<'_>,
        directory: PathBuf,
        device: usize,
        memory_budget_bytes: u64,
        max_context: usize,
        ple_storage: &str,
    ) -> PyResult<Self> {
        let storage = PleStorageMode::parse(ple_storage).map_err(xlog_err)?;
        py.detach(move || {
            NativeCausalModel::from_checkpoint_with_options(
                &directory,
                device,
                memory_budget_bytes,
                max_context,
                storage,
            )
        })
        .map(|inner| Self { inner })
        .map_err(xlog_err)
    }

    /// Allocate a fresh hybrid incremental cache for stateful Qwen4 MoE decoding.
    #[pyo3(signature = (max_seq_len=None))]
    fn new_cache(
        &self,
        py: Python<'_>,
        max_seq_len: Option<usize>,
    ) -> PyResult<PyNativeCausalCache> {
        py.detach(|| self.inner.new_qwen4_cache(max_seq_len))
            .map(|inner| PyNativeCausalCache { inner })
            .map_err(xlog_err)
    }

    /// Use original token IDs and a zero-based prediction position. This computes
    /// next-token logits at that position, with full-prefix causal attention.
    /// Excluding acquired residuals retains the current trained backbone weights.
    /// When `pixel_values` and `grid_thw` are supplied on a multimodal Qwen4 MoE model,
    /// runs the native 27-layer ViT + PatchMerger with 3D M-RoPE.
    #[pyo3(signature = (token_ids, *, prediction_position, history_span=None, include_acquired=true, disabled_definition=None, cache=None, pixel_values=None, grid_thw=None, image_token_spans=None))]
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        py: Python<'_>,
        token_ids: Vec<u32>,
        prediction_position: usize,
        history_span: Option<(usize, usize)>,
        include_acquired: bool,
        disabled_definition: Option<&str>,
        mut cache: Option<PyRefMut<'_, PyNativeCausalCache>>,
        pixel_values: Option<&Bound<'_, PyAny>>,
        grid_thw: Option<Vec<[usize; 3]>>,
        image_token_spans: Option<Vec<(usize, usize)>>,
    ) -> PyResult<PyNativeLogits> {
        if pixel_values.is_some() || grid_thw.is_some() || image_token_spans.is_some() {
            if history_span.is_some() || disabled_definition.is_some() {
                return Err(PyValueError::new_err(
                    "multimodal forward cannot be combined with history_span or disabled_definition",
                ));
            }
            let pv_obj = pixel_values.ok_or_else(|| {
                PyValueError::new_err("grid_thw/image_token_spans require pixel_values")
            })?;
            let grids =
                grid_thw.ok_or_else(|| PyValueError::new_err("pixel_values requires grid_thw"))?;
            let extracted = extract_pixel_values(pv_obj)?;
            let cache_opt = cache.as_deref_mut().map(|c| &mut c.inner);
            let _ = include_acquired;
            return py
                .detach(|| {
                    let pv_ref = match &extracted {
                        ExtractedPixelValues::Host(v) => Qwen4PixelValues::HostF32(v.as_slice()),
                        ExtractedPixelValues::Dlpack(d) => Qwen4PixelValues::Dlpack(d),
                    };
                    self.inner.forward_multimodal(
                        &token_ids,
                        pv_ref,
                        &grids,
                        image_token_spans.as_deref(),
                        prediction_position,
                        cache_opt,
                    )
                })
                .map(|inner| PyNativeLogits { inner })
                .map_err(xlog_err);
        }
        if let Some(cache_ref) = cache.as_deref_mut() {
            if history_span.is_some() || disabled_definition.is_some() {
                return Err(PyValueError::new_err(
                    "cache cannot be combined with history_span or disabled_definition",
                ));
            }
            let _ = include_acquired;
            let cache_inner = &mut cache_ref.inner;
            return py
                .detach(|| {
                    self.inner
                        .forward_with_cache(&token_ids, prediction_position, cache_inner)
                })
                .map(|inner| PyNativeLogits { inner })
                .map_err(xlog_err);
        }
        py.detach(|| {
            self.inner.forward_with_intervention(
                &token_ids,
                prediction_position,
                history_span,
                include_acquired,
                disabled_definition,
            )
        })
        .map(|inner| PyNativeLogits { inner })
        .map_err(xlog_err)
    }

    /// Create a trainable grid sensor and prediction head sharing the checkpoint backbone.
    #[pyo3(signature = (*, seed, insertion_layer=17))]
    fn fork_grid(&self, py: Python<'_>, seed: u64, insertion_layer: usize) -> PyResult<Self> {
        py.detach(|| self.inner.fork_grid(seed, insertion_layer))
            .map(|inner| Self { inner })
            .map_err(xlog_err)
    }

    /// Start outcome fitting at the supplied add-one-smoothed colour counts and positive mean progress.
    #[pyo3(signature = (counts, *, progress_prior))]
    fn fork_grid_priors(
        &self,
        py: Python<'_>,
        counts: [[u64; 16]; 16],
        progress_prior: f32,
    ) -> PyResult<Self> {
        py.detach(|| self.inner.fork_grid_priors(&counts, progress_prior))
            .map(|inner| Self { inner })
            .map_err(xlog_err)
    }

    /// Incorporate one public grid, the turn boundary and the move actually executed.
    #[pyo3(signature = (frame, *, memory, turn_start, executed_action=None, disabled_definition=None))]
    fn observe_grid(
        &self,
        py: Python<'_>,
        frame: Vec<Vec<u8>>,
        memory: Option<&PyGridMemory>,
        turn_start: bool,
        executed_action: Option<grid::Action>,
        disabled_definition: Option<&str>,
    ) -> PyResult<PyGridMemory> {
        let action = executed_action.map(grid::action).transpose()?;
        let memory = memory.map(|m| &m.inner);
        py.detach(|| {
            self.inner
                .observe_grid(&frame, memory, turn_start, action, disabled_definition)
        })
        .map(|inner| PyGridMemory { inner })
        .map_err(xlog_err)
    }

    /// Predict sixteen colour log probabilities and progress, reading attention from the same forward.
    #[pyo3(signature = (memory, queries, *, disabled_definition=None))]
    fn predict_grid_actions(
        &self,
        py: Python<'_>,
        memory: &PyGridMemory,
        queries: Vec<grid::Query>,
        disabled_definition: Option<&str>,
    ) -> PyResult<Vec<Py<PyDict>>> {
        let queries = queries
            .into_iter()
            .map(grid::Query::into_query)
            .collect::<PyResult<Vec<_>>>()?;
        let memory = &memory.inner;
        let results = py
            .detach(|| {
                self.inner
                    .predict_grid_actions(memory, &queries, disabled_definition)
            })
            .map_err(xlog_err)?;
        results
            .into_iter()
            .map(|value| {
                let row = PyDict::new(py);
                row.set_item("color_log_probs", value.color_log_probs)?;
                row.set_item("expected_progress", value.expected_progress)?;
                row.set_item("attention_mass", value.attention_mass)?;
                row.set_item("disabled_calls", value.disabled_calls)?;
                Ok(row.unbind())
            })
            .collect()
    }

    /// Read one predicted level gain per action from the retained history in a single position.
    #[pyo3(signature = (memory, available_actions, actions, *, disabled_definition=None))]
    fn predict_grid_progress(
        &self,
        py: Python<'_>,
        memory: &PyGridMemory,
        available_actions: Vec<usize>,
        actions: Vec<grid::Action>,
        disabled_definition: Option<&str>,
    ) -> PyResult<Vec<Py<PyDict>>> {
        let actions = actions
            .into_iter()
            .map(grid::action)
            .collect::<PyResult<Vec<_>>>()?;
        let memory = &memory.inner;
        let results = py
            .detach(|| {
                self.inner.predict_grid_progress(
                    memory,
                    &available_actions,
                    &actions,
                    disabled_definition,
                )
            })
            .map_err(xlog_err)?;
        results
            .into_iter()
            .map(|(progress, disabled_calls)| {
                let row = PyDict::new(py);
                row.set_item("expected_progress", progress)?;
                row.set_item("disabled_calls", disabled_calls)?;
                Ok(row.unbind())
            })
            .collect()
    }

    /// Fit recorded moves with independently weighted colour labels and one gain label per move.
    #[pyo3(signature = (examples, *, shared_only=false, definition_only=false, color_weights=None))]
    fn fit_grid_batch(
        &mut self,
        py: Python<'_>,
        examples: Vec<(PyRef<'_, PyGridMemory>, grid::Query, u32, Option<f32>)>,
        shared_only: bool,
        definition_only: bool,
        color_weights: Option<Vec<f32>>,
    ) -> PyResult<(f32, f32, u64)> {
        let scope = match (shared_only, definition_only) {
            (false, false) => GridFitScope::Active,
            (true, false) => GridFitScope::Shared,
            (false, true) => GridFitScope::Definition,
            (true, true) => {
                return Err(PyValueError::new_err("select only one grid fitting scope"))
            }
        };
        let examples = examples
            .into_iter()
            .map(|(memory, query, color, progress)| {
                Ok((memory.inner.clone(), query.into_query()?, color, progress))
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| {
            self.inner
                .fit_weighted_grid_batch(&examples, color_weights.as_deref(), scope)
        })
        .map(|r| (r.mean_loss, r.gradient_norm, r.step))
        .map_err(xlog_err)
    }

    /// Return acquired and fixed-recurrent grid branches with matched trainable connections.
    #[pyo3(signature = (definition_id, *, seed))]
    fn fork_grid_function_comparison(
        &self,
        py: Python<'_>,
        definition_id: &str,
        seed: u64,
    ) -> PyResult<(Self, Self)> {
        py.detach(|| {
            self.inner
                .fork_grid_function_comparison(definition_id, seed)
        })
        .map(|(acquired, fixed)| (Self { inner: acquired }, Self { inner: fixed }))
        .map_err(xlog_err)
    }

    /// Name of the feature used at the comparison site, if this model is a comparison branch.
    #[getter]
    fn comparison_function(&self) -> Option<&str> {
        self.inner.comparison_function()
    }

    /// Equip a previously saved grid without a numerical editor.
    #[pyo3(signature = (*, seed))]
    fn fork_grid_editor(&self, py: Python<'_>, seed: u64) -> PyResult<Self> {
        py.detach(|| self.inner.fork_grid_editor(seed))
            .map(|inner| Self { inner })
            .map_err(xlog_err)
    }

    /// Immutable structural identity of the active program.
    #[getter]
    fn program_id(&self) -> PyResult<String> {
        self.inner.program_id().map_err(xlog_err)
    }

    /// Executable rule that contributes zero to ordinary edit scores.
    #[getter]
    fn initial_rule_id(&self) -> PyResult<&'static str> {
        self.inner.initial_rule_id().map_err(xlog_err)
    }

    /// Enumerate complete typed edits to a named version or to the current residual.
    #[pyo3(signature = (*, target, limit, seed, shared_seed=false))]
    fn enumerate_edits(
        &self,
        py: Python<'_>,
        target: Option<&str>,
        limit: usize,
        seed: u64,
        shared_seed: bool,
    ) -> PyResult<Vec<Py<PyDict>>> {
        py.detach(|| {
            self.inner
                .enumerate_edits_with_seed(target, limit, seed, shared_seed)
        })
        .map_err(xlog_err)?
        .into_iter()
        .map(|edit| edits::record(py, edit))
        .collect()
    }

    /// Return the ordinary and rule contribution for every edit in proposal order.
    #[pyo3(signature = (memory, edits, *, rule_id))]
    fn score_edits(
        &self,
        py: Python<'_>,
        memory: &PyGridMemory,
        edits: Vec<Bound<'_, PyDict>>,
        rule_id: &str,
    ) -> PyResult<Vec<Py<PyDict>>> {
        let choices = edits
            .iter()
            .map(edits::extract)
            .collect::<PyResult<Vec<_>>>()?;
        let state = &memory.inner;
        py.detach(|| self.inner.score_edits(state, &choices, rule_id))
            .map_err(xlog_err)?
            .into_iter()
            .map(|value| edits::score(py, value))
            .collect()
    }

    /// Apply one structural edit on a fork and retain the identity of the new function.
    #[pyo3(signature = (edit, *, seed))]
    fn apply_edit(
        &self,
        py: Python<'_>,
        edit: &Bound<'_, PyDict>,
        seed: u64,
    ) -> PyResult<(Self, String)> {
        let edit = edits::extract(edit)?;
        py.detach(|| self.inner.apply_edit(&edit, seed))
            .map(|(inner, name)| (Self { inner }, name))
            .map_err(|e| match e {
                xlog_core::XlogError::Compilation(message) => PyValueError::new_err(message),
                other => xlog_err(other),
            })
    }

    /// Apply a linear feature at this edit's site with matched initialization and parameter count.
    #[pyo3(signature = (edit, *, seed))]
    fn apply_edit_control(
        &self,
        py: Python<'_>,
        edit: &Bound<'_, PyDict>,
        seed: u64,
    ) -> PyResult<(Self, String)> {
        let edit = edits::extract(edit)?;
        py.detach(|| self.inner.apply_edit_control(&edit, seed))
            .map(|(inner, name)| (Self { inner }, name))
            .map_err(xlog_err)
    }

    /// Fit an observed pairwise preference on this fork. Tied losses leave all optimizer slots intact.
    #[pyo3(signature = (memory, left_edit, right_edit, *, left_loss, right_loss, rule_id))]
    fn fit_edit_preference(
        &mut self,
        py: Python<'_>,
        memory: &PyGridMemory,
        left_edit: &Bound<'_, PyDict>,
        right_edit: &Bound<'_, PyDict>,
        left_loss: f64,
        right_loss: f64,
        rule_id: &str,
    ) -> PyResult<Option<(f32, f32, u64)>> {
        let left = edits::extract(left_edit)?;
        let right = edits::extract(right_edit)?;
        let state = &memory.inner;
        py.detach(|| {
            self.inner
                .fit_edit_preference(state, &left, &right, left_loss, right_loss, rule_id)
        })
        .map(|result| result.map(|r| (r.mean_loss, r.gradient_norm, r.step)))
        .map_err(xlog_err)
    }

    /// Fork a candidate; the source model and its retained outputs stay unchanged.
    #[pyo3(signature = (*, down_projection_layer))]
    fn fork_trainable(&self, py: Python<'_>, down_projection_layer: usize) -> PyResult<Self> {
        py.detach(|| self.inner.fork_trainable(down_projection_layer))
            .map(|inner| Self { inner })
            .map_err(xlog_err)
    }

    /// Exact continuation retaining definitions, trainable roles and all Adam states.
    fn fork_candidate(&self) -> Self {
        Self {
            inner: self.inner.fork_candidate(),
        }
    }

    /// Contextual wire schema and ABI from this model's actual function registry.
    #[pyo3(signature = (*, insertion_layer=17, language_version=1, raw_token_ids=None))]
    fn acquisition_language(
        &self,
        insertion_layer: usize,
        language_version: usize,
        raw_token_ids: Option<Vec<u32>>,
    ) -> PyResult<String> {
        let context = if matches!(language_version, 35..=49) {
            self.inner
                .acquisition_context_with_feature_output(insertion_layer)
        } else if language_version == 34 {
            self.inner
                .acquisition_context_with_predicate_dependencies(insertion_layer)
        } else if matches!(language_version, 31..=33) {
            self.inner
                .acquisition_context_with_value_dependencies(insertion_layer)
        } else if matches!(language_version, 12..=30) {
            self.inner
                .acquisition_context_with_output_dependencies(insertion_layer)
        } else {
            self.inner.acquisition_context(insertion_layer)
        }
        .map_err(xlog_err)?;
        acquisition::language(context, language_version, raw_token_ids)
    }

    /// Construct an acquired candidate from actual canonical definitions and FP32 arrays.
    #[cfg(feature = "host-io")]
    #[pyo3(signature = (definition_json, parameter_values, *, insertion_layer=17, train_down_projection=true, source_encoding="funcdef-json-v1", require_output_dependencies=false))]
    fn fork_acquired(
        &self,
        py: Python<'_>,
        definition_json: String,
        parameter_values: std::collections::BTreeMap<String, Vec<f32>>,
        insertion_layer: usize,
        train_down_projection: bool,
        source_encoding: &str,
        require_output_dependencies: bool,
    ) -> PyResult<Self> {
        py.detach(|| match source_encoding {
            "funcdef-json-v1" => self
                .inner
                .fork_acquired_with_dependencies(
                    &definition_json,
                    parameter_values,
                    insertion_layer,
                    train_down_projection,
                    require_output_dependencies,
                )
                .map_err(xlog_err),
            acquisition::NUMERICAL_ROWS_ENCODING
            | acquisition::CONTEXT_ENTRY_ROWS_ENCODING
            | acquisition::INTENT_ROWS_ENCODING
            | acquisition::COMPACT_INDICES_ROWS_ENCODING
            | acquisition::COMPACT_METADATA_ROWS_ENCODING
            | acquisition::SELF_DELIMITED_ROWS_ENCODING
            | acquisition::NAMED_BODY_ROWS_ENCODING
            | acquisition::FEATURE_ROWS_ENCODING
            | acquisition::OPEN_ROW_ENCODING
            | acquisition::MATRIX_PRODUCT_ENCODING
            | acquisition::FORMAL_INPUT_ENCODING
            | acquisition::PARAMETER_VALUE_ENCODING
            | acquisition::BOUNDED_NODE_ENCODING
            | acquisition::NUMERICAL_EXPRESSIONS_ENCODING
            | acquisition::EXPRESSION_REFERENCES_ENCODING
            | acquisition::VALUE_DEPENDENCIES_ENCODING
            | acquisition::PREDICATE_DEPENDENCIES_ENCODING
            | acquisition::FINITE_FEATURE_ENCODING
            | acquisition::COUNTED_EXPRESSION_ENCODING => {
                let feature_rows = matches!(
                    source_encoding,
                    acquisition::FEATURE_ROWS_ENCODING
                        | acquisition::OPEN_ROW_ENCODING
                        | acquisition::MATRIX_PRODUCT_ENCODING
                        | acquisition::FORMAL_INPUT_ENCODING
                        | acquisition::PARAMETER_VALUE_ENCODING
                        | acquisition::BOUNDED_NODE_ENCODING
                );
                let bounded_nodes = source_encoding == acquisition::BOUNDED_NODE_ENCODING;
                let bound_parameters =
                    source_encoding == acquisition::PARAMETER_VALUE_ENCODING || bounded_nodes;
                let formal_inputs =
                    source_encoding == acquisition::FORMAL_INPUT_ENCODING || bound_parameters;
                let counted_expressions =
                    source_encoding == acquisition::COUNTED_EXPRESSION_ENCODING;
                let feature_output = feature_rows
                    || source_encoding == acquisition::FINITE_FEATURE_ENCODING
                    || counted_expressions;
                let predicate_values = source_encoding
                    == acquisition::PREDICATE_DEPENDENCIES_ENCODING
                    || feature_output;
                let value_identities =
                    source_encoding == acquisition::VALUE_DEPENDENCIES_ENCODING || predicate_values;
                let value_references = !feature_rows
                    && (source_encoding == acquisition::EXPRESSION_REFERENCES_ENCODING
                        || value_identities);
                let expressions = source_encoding == acquisition::NUMERICAL_EXPRESSIONS_ENCODING
                    || value_references;
                let named_body = source_encoding == acquisition::NAMED_BODY_ROWS_ENCODING
                    || expressions
                    || feature_rows;
                let self_delimited =
                    source_encoding == acquisition::SELF_DELIMITED_ROWS_ENCODING || named_body;
                let compact_metadata = source_encoding
                    == acquisition::COMPACT_METADATA_ROWS_ENCODING
                    || self_delimited;
                let compact_indices = source_encoding == acquisition::COMPACT_INDICES_ROWS_ENCODING
                    || compact_metadata;
                let mut context = if feature_output {
                    self.inner
                        .acquisition_context_with_feature_output(insertion_layer)
                } else if predicate_values {
                    self.inner
                        .acquisition_context_with_predicate_dependencies(insertion_layer)
                } else if value_identities {
                    self.inner
                        .acquisition_context_with_value_dependencies(insertion_layer)
                } else if compact_indices {
                    self.inner
                        .acquisition_context_with_output_dependencies(insertion_layer)
                } else {
                    self.inner.acquisition_context(insertion_layer)
                }
                .map_err(xlog_err)?;
                if bounded_nodes {
                    acquisition::bound_acquisition_nodes(&mut context);
                }
                let (entrypoint, definitions) = acquisition::decode_numerical_rows(
                    definition_json.as_bytes(),
                    &context,
                    source_encoding != acquisition::NUMERICAL_ROWS_ENCODING,
                    source_encoding == acquisition::INTENT_ROWS_ENCODING || compact_indices,
                    compact_indices,
                    compact_metadata,
                    self_delimited,
                    named_body,
                    expressions,
                    value_references,
                    feature_output,
                    counted_expressions,
                    source_encoding == acquisition::MATRIX_PRODUCT_ENCODING || formal_inputs,
                    formal_inputs,
                    bound_parameters,
                )?;
                if feature_output {
                    self.inner.fork_acquired_definitions_with_feature_output(
                        entrypoint,
                        definitions,
                        parameter_values,
                        insertion_layer,
                        train_down_projection,
                    )
                } else if predicate_values {
                    self.inner
                        .fork_acquired_definitions_with_predicate_dependencies(
                            entrypoint,
                            definitions,
                            parameter_values,
                            insertion_layer,
                            train_down_projection,
                        )
                } else if value_identities {
                    self.inner
                        .fork_acquired_definitions_with_value_dependencies(
                            entrypoint,
                            definitions,
                            parameter_values,
                            insertion_layer,
                            train_down_projection,
                        )
                } else {
                    self.inner.fork_acquired_definitions_with_dependencies(
                        entrypoint,
                        definitions,
                        parameter_values,
                        insertion_layer,
                        train_down_projection,
                        require_output_dependencies,
                    )
                }
                .map_err(xlog_err)
            }
            _ => Err(PyValueError::new_err(
                "unsupported acquired source encoding",
            )),
        })
        .map(|inner| Self { inner })
    }

    /// Versioned JSON with actual insertion, parameter and optimizer roles.
    #[getter]
    fn adaptation_manifest(&self) -> PyResult<String> {
        self.inner.adaptation_manifest().map_err(xlog_err)
    }

    /// Canonical JSON definitions available to subsequent acquisition proposals.
    #[getter]
    fn function_definitions(&self) -> PyResult<String> {
        self.inner.function_definitions().map_err(xlog_err)
    }

    /// One binary NLL minibatch update. Returns (mean_loss, gradient_norm, step).
    /// A nonfinite causal-function result raises NativeFunctionResultNonFiniteError.
    #[cfg(feature = "host-io")]
    #[pyo3(signature = (token_ids, *, prediction_positions, outcomes, negative_token_id, positive_token_id, history_spans=None))]
    fn fit_binary(
        &mut self,
        py: Python<'_>,
        token_ids: Vec<Vec<u32>>,
        prediction_positions: Vec<usize>,
        outcomes: Vec<bool>,
        negative_token_id: u32,
        positive_token_id: u32,
        history_spans: Option<Vec<(usize, usize)>>,
    ) -> PyResult<(f32, f32, u64)> {
        py.detach(|| {
            self.inner.fit_binary(
                &token_ids,
                &prediction_positions,
                &outcomes,
                negative_token_id,
                positive_token_id,
                history_spans.as_deref(),
            )
        })
        .map(|result| (result.mean_loss, result.gradient_norm, result.step))
        .map_err(|error| {
            if matches!(
                error.unowned(),
                xlog_core::XlogError::FunctionResultNonFinite
            ) {
                NativeFunctionResultNonFiniteError::new_err(error.to_string())
            } else {
                xlog_err(error)
            }
        })
    }

    /// One complete-vocabulary CE update. Returns (mean_loss, gradient_norm, step).
    /// Optionally train the current acquired parameters and permitted down projection.
    #[cfg(feature = "host-io")]
    #[pyo3(signature = (token_ids, *, prediction_positions, target_ids, history_spans=None, train_acquired=false))]
    fn fit_tokens(
        &mut self,
        py: Python<'_>,
        token_ids: Vec<Vec<u32>>,
        prediction_positions: Vec<usize>,
        target_ids: Vec<u32>,
        history_spans: Option<Vec<(usize, usize)>>,
        train_acquired: bool,
    ) -> PyResult<(f32, f32, u64)> {
        py.detach(|| {
            self.inner.fit_tokens(
                &token_ids,
                &prediction_positions,
                &target_ids,
                history_spans.as_deref(),
                train_acquired,
            )
        })
        .map(|result| (result.mean_loss, result.gradient_norm, result.step))
        .map_err(xlog_err)
    }

    #[getter]
    fn checkpoint_identity(&self) -> String {
        self.inner
            .checkpoint_identity()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    #[getter]
    fn optimizer_steps(&self) -> std::collections::BTreeMap<String, u64> {
        self.inner.optimizer_steps()
    }

    #[getter]
    fn max_context(&self) -> usize {
        self.inner.max_context()
    }

    #[getter]
    fn vocabulary_size(&self) -> usize {
        self.inner.vocabulary_size()
    }

    #[getter]
    fn model_type(&self) -> &str {
        self.inner.model_type()
    }

    #[getter]
    fn hidden_size(&self) -> Option<usize> {
        self.inner.hidden_size()
    }

    #[getter]
    fn ple_storage(&self) -> Option<&'static str> {
        self.inner.ple_storage().map(PleStorageMode::as_str)
    }

    #[getter]
    fn has_vision(&self) -> bool {
        self.inner.has_vision()
    }

    #[getter]
    fn image_token_id(&self) -> Option<u32> {
        self.inner.image_token_id()
    }
}

/// Retained native FP32 logits for one prediction position.
#[pyclass(name = "NativeLogits", module = "pyxlog._native")]
pub(crate) struct PyNativeLogits {
    inner: NativeLogits,
}

#[cfg(feature = "host-io")]
fn selection_record(
    py: Python<'_>,
    result: xlog_cuda::tensor::LogitSelection,
) -> PyResult<Py<PyDict>> {
    let selected = PyDict::new(py);
    selected.set_item("raw_argmax", result.raw_argmax)?;
    selected.set_item("raw_score", result.raw_score)?;
    selected.set_item("selected", result.selected)?;
    selected.set_item("selected_score", result.selected_score)?;
    let digest = result.logits_sha256.map(|bytes| {
        bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    });
    selected.set_item("logits_sha256", digest)?;
    Ok(selected.unbind())
}

#[pymethods]
impl PyNativeLogits {
    /// Name selected for this prefix's intervention.
    #[getter]
    fn disabled_definition(&self) -> Option<&str> {
        self.inner.disabled_definition()
    }

    /// Actual substitutions in the numerical execution graph for this prefix.
    #[getter]
    fn disabled_calls(&self) -> usize {
        self.inner.disabled_calls
    }

    /// Numerical entrypoint actually executed to produce this vocabulary row.
    #[getter]
    fn entrypoint(&self) -> &str {
        self.inner.entrypoint()
    }

    /// Read specified token IDs to the host, in exactly the requested order.
    #[cfg(feature = "host-io")]
    fn read(&self, py: Python<'_>, token_ids: Vec<u32>) -> PyResult<Vec<f32>> {
        py.detach(|| self.inner.read(&token_ids)).map_err(xlog_err)
    }

    /// Select on CUDA without materializing the vocabulary as Python floats.
    /// Pass `compute_digest=False` to skip the full-row D2H transfer and SHA-256 hash (`logits_sha256=None`).
    #[cfg(feature = "host-io")]
    #[pyo3(signature = (allowed_mask=None, compute_digest=true))]
    fn select_greedy(
        &self,
        py: Python<'_>,
        allowed_mask: Option<Vec<u8>>,
        compute_digest: bool,
    ) -> PyResult<Py<PyDict>> {
        let result = py
            .detach(|| {
                self.inner
                    .select_greedy_with_digest(allowed_mask.as_deref(), compute_digest)
            })
            .map_err(xlog_err)?;
        selection_record(py, result)
    }

    /// Draw on CUDA at temperature one using an explicit Philox seed/address.
    /// Pass `compute_digest=False` to skip the full-row D2H transfer and SHA-256 hash (`logits_sha256=None`).
    #[cfg(feature = "host-io")]
    #[pyo3(signature = (allowed_mask=None, *, seed, sequence, position, compute_digest=true))]
    fn select_categorical(
        &self,
        py: Python<'_>,
        allowed_mask: Option<Vec<u8>>,
        seed: u64,
        sequence: u64,
        position: u32,
        compute_digest: bool,
    ) -> PyResult<Py<PyDict>> {
        let result = py
            .detach(|| {
                self.inner.select_categorical_with_digest(
                    allowed_mask.as_deref(),
                    seed,
                    sequence,
                    position,
                    compute_digest,
                )
            })
            .map_err(xlog_err)?;
        selection_record(py, result)
    }

    #[getter]
    fn prediction_position(&self) -> usize {
        self.inner.prediction_position
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (1, self.inner.vocabulary_size)
    }

    /// Optional `[1, hidden_size]` FP32 final hidden state supporting DLPack export.
    #[getter]
    fn last_hidden_state(&self) -> Option<PyNativeHiddenState> {
        self.inner
            .last_hidden_state()
            .map(|inner| PyNativeHiddenState { inner })
    }

    /// Hidden width if `last_hidden_state` is present.
    #[getter]
    fn hidden_size(&self) -> Option<usize> {
        self.inner.hidden_size()
    }

    fn __dlpack_device__(&self) -> (i32, usize) {
        (2, self.inner.device)
    }

    /// The legacy export synchronizes recorded producer writes before transfer.
    #[pyo3(signature = (stream=None))]
    fn __dlpack__(&self, py: Python<'_>, stream: Option<i64>) -> PyResult<Py<PyAny>> {
        if stream.is_some_and(|value| value == 0 || value < -1) {
            return Err(PyValueError::new_err("invalid DLPack CUDA stream"));
        }
        let tensor = py.detach(|| self.inner.export()).map_err(xlog_err)?;
        dlpack_capsule_from_tensor(py, tensor)
    }
}
