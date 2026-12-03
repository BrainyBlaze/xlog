//! Public whole-frame prediction, minibatch training and cold restoration.

use super::grid::{action as parse_action, Action};
use super::*;
use pyo3::types::PyBytes;
use std::collections::BTreeMap;
use xlog_world_model::causal_decoder::grid_world::{
    GridPriorCounts, GridWorldActionInputs, GridWorldAttentionKl, GridWorldCellLoss,
    GridWorldExample, GridWorldFit, GridWorldFrame, GridWorldPrediction, GridWorldPrior,
    GridWorldReadout, LanguageConstraint, NativeGridWorldModel, SpatialEdit, SpatialEditScore,
    SpatialPreferenceFit,
};

type FitMetrics = (f32, Option<f64>, Option<f64>, f32, u64);
type Frames = [Vec<u8>; 3];
type ActionBuffers = Vec<Option<Vec<u8>>>;

fn menu_buffers(buffers: Option<ActionBuffers>, count: usize) -> PyResult<ActionBuffers> {
    match buffers {
        Some(rows) if rows.len() != count => Err(PyValueError::new_err(
            "supply one prior or role buffer per action in menu order",
        )),
        Some(rows) => Ok(rows),
        None => Ok(vec![None; count]),
    }
}

fn frame(cells: Vec<u8>) -> PyResult<Box<GridWorldFrame>> {
    cells.into_boxed_slice().try_into().map_err(|_| {
        PyValueError::new_err("each public frame must contain 4096 raster-ordered bytes")
    })
}

fn history([first, second, current]: Frames) -> PyResult<[Box<GridWorldFrame>; 3]> {
    Ok([frame(first)?, frame(second)?, frame(current)?])
}

fn fit_metrics(value: GridWorldFit) -> FitMetrics {
    (
        value.total_loss,
        value.changed_nll,
        value.kept_nll,
        value.grad_norm,
        value.step,
    )
}

fn prediction_dict(py: Python<'_>, value: GridWorldPrediction) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("p_changed", value.p_changed)?;
    result.set_item("color_log_probs", value.color_log_probs)?;
    result.set_item("expected_progress", value.expected_progress)?;
    if value.disabled_calls > 0 {
        result.set_item("disabled_calls", value.disabled_calls)?;
    }
    if let Some(episode_state) = value.episode_state {
        result.set_item("episode_state", PyBytes::new(py, &episode_state))?;
    }
    Ok(result)
}

fn attention_kl_dict(py: Python<'_>, value: GridWorldAttentionKl) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("attn_kl_fired", value.attn_kl_fired)?;
    result.set_item("attn_kl_other", value.attn_kl_other)?;
    result.set_item("per_layer_fired", value.per_layer_fired)?;
    result.set_item("per_layer_other", value.per_layer_other)?;
    Ok(result)
}

fn to_py_json<'py, T: serde::Serialize>(py: Python<'py>, value: &T) -> PyResult<Bound<'py, PyAny>> {
    let encoded =
        serde_json::to_string(value).map_err(|error| PyValueError::new_err(error.to_string()))?;
    py.import("json")?.call_method1("loads", (encoded,))
}

fn from_py_json<T: serde::de::DeserializeOwned>(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
) -> PyResult<T> {
    let encoded: String = py
        .import("json")?
        .call_method1("dumps", (value,))?
        .extract()?;
    serde_json::from_str(&encoded).map_err(|error| PyValueError::new_err(error.to_string()))
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Example {
    frames: Frames,
    available_actions: Vec<usize>,
    action: Action,
    next_frame: Vec<u8>,
    progress: Option<f32>,
    #[pyo3(default)]
    role_features: Option<Vec<Vec<f32>>>,
    #[pyo3(default)]
    prior_log_probs: Option<Vec<u8>>,
    #[pyo3(default)]
    action_role_features: Option<Vec<u8>>,
}

impl Example {
    fn into_example(self, enable_role_features: bool) -> PyResult<GridWorldExample> {
        Ok(GridWorldExample {
            frames: history(self.frames)?,
            action: parse_action(self.action)?,
            available_actions: self.available_actions,
            next_frame: frame(self.next_frame)?,
            progress: self.progress,
            role_features: self.role_features,
            action_inputs: GridWorldActionInputs {
                prior_log_probs: self.prior_log_probs,
                action_role_features: self.action_role_features,
                disable_role_features: !enable_role_features,
            },
        })
    }
}

/// A three-frame spatial transition model owned by the native function registry.
#[pyclass(name = "NativeGridWorldModel", module = "pyxlog._native")]
pub(crate) struct PyNativeGridWorldModel {
    inner: NativeGridWorldModel,
}

#[pymethods]
impl PyNativeGridWorldModel {
    /// Initialize four independent or tied refinements, optionally with a local cell readout.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, device, seed, loops, prior_counts=None, symmetric_prior=false, local_residual=false, neighbor_copy=false, supervised_local=false, shared_cell_head=false, action_role_width=0, symbolic_attention_modulation=false, insertion_depth=None, spatial_rope_2d=false, episode_state_slots=0, memory_budget_bytes=8_589_934_592))]
    fn create(
        py: Python<'_>,
        device: usize,
        seed: u64,
        loops: usize,
        prior_counts: Option<GridPriorCounts>,
        symmetric_prior: bool,
        local_residual: bool,
        neighbor_copy: bool,
        supervised_local: bool,
        shared_cell_head: bool,
        action_role_width: usize,
        symbolic_attention_modulation: bool,
        insertion_depth: Option<usize>,
        spatial_rope_2d: bool,
        episode_state_slots: usize,
        memory_budget_bytes: u64,
    ) -> PyResult<Self> {
        py.detach(|| {
            NativeGridWorldModel::create_with_local_supervision(
                device,
                memory_budget_bytes,
                seed,
                loops,
                GridWorldPrior {
                    counts: prior_counts,
                    symmetric: symmetric_prior,
                },
                GridWorldReadout {
                    local_residual,
                    neighbor_copy,
                    shared_cell_head,
                    action_role_width,
                    symbolic_attention_modulation,
                    insertion_depth,
                    spatial_rope_2d,
                    episode_state_slots,
                },
                supervised_local,
            )
        })
        .map(|inner| Self { inner })
        .map_err(xlog_err)
    }

    /// Predict all cells for each action in menu order after one shared history encoding.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (frames, available_actions, actions, *, role_features=None, prior_log_probs=None, action_role_features=None, enable_role_features=true, episode_state=None, disabled_definition=None))]
    fn predict_batch<'py>(
        &self,
        py: Python<'py>,
        frames: Frames,
        available_actions: Vec<usize>,
        actions: Vec<Action>,
        role_features: Option<Vec<Vec<f32>>>,
        prior_log_probs: Option<ActionBuffers>,
        action_role_features: Option<ActionBuffers>,
        enable_role_features: bool,
        episode_state: Option<Vec<u8>>,
        disabled_definition: Option<String>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let frames = history(frames)?;
        let actions = actions
            .into_iter()
            .map(parse_action)
            .collect::<PyResult<Vec<_>>>()?;
        let inputs = menu_buffers(prior_log_probs, actions.len())?
            .into_iter()
            .zip(menu_buffers(action_role_features, actions.len())?)
            .map(
                |(prior_log_probs, action_role_features)| GridWorldActionInputs {
                    prior_log_probs,
                    action_role_features,
                    disable_role_features: !enable_role_features,
                },
            )
            .collect::<Vec<_>>();
        let results = py
            .detach(|| {
                self.inner.predict_conditioned_batch_with_state(
                    frames.each_ref().map(Box::as_ref),
                    &available_actions,
                    &actions,
                    role_features.as_deref(),
                    Some(&inputs),
                    episode_state.as_deref(),
                    disabled_definition.as_deref(),
                )
            })
            .map_err(xlog_err)?;
        results
            .into_iter()
            .map(|value| prediction_dict(py, value))
            .collect()
    }

    /// Predict one complete frame for a proposed legal action.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (frames, available_actions, action, *, role_features=None, prior_log_probs=None, action_role_features=None, enable_role_features=true, episode_state=None, disabled_definition=None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        frames: Frames,
        available_actions: Vec<usize>,
        action: Action,
        role_features: Option<Vec<Vec<f32>>>,
        prior_log_probs: Option<Vec<u8>>,
        action_role_features: Option<Vec<u8>>,
        enable_role_features: bool,
        episode_state: Option<Vec<u8>>,
        disabled_definition: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        Ok(self
            .predict_batch(
                py,
                frames,
                available_actions,
                vec![action],
                role_features,
                Some(vec![prior_log_probs]),
                Some(vec![action_role_features]),
                enable_role_features,
                episode_state,
                disabled_definition,
            )?
            .pop()
            .expect("single action produces one prediction"))
    }

    /// Fit played transitions with one AdamW update. NLL is absent for unobserved cell groups.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (examples, *, learning_rate, changed_weight=None, change_loss_scale=1.0, weight_decay=0.01, enable_role_features=true, trainable_only=false))]
    fn fit_batch(
        &mut self,
        py: Python<'_>,
        examples: Vec<Example>,
        learning_rate: f32,
        changed_weight: Option<f32>,
        change_loss_scale: f32,
        weight_decay: f32,
        enable_role_features: bool,
        trainable_only: bool,
    ) -> PyResult<FitMetrics> {
        let examples = examples
            .into_iter()
            .map(|example| example.into_example(enable_role_features))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| {
            self.inner.fit_batch_with_scope(
                &examples,
                learning_rate,
                GridWorldCellLoss {
                    changed_weight,
                    change_loss_scale,
                },
                weight_decay,
                trainable_only,
            )
        })
        .map(fit_metrics)
        .map_err(xlog_err)
    }

    /// Fit sequential episode chunks (1..=16 steps each) with exact checkpointed truncated-BPTT
    /// through carried episode state when `episode_state_slots > 0`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (chunks, *, learning_rate, changed_weight=None, change_loss_scale=1.0, weight_decay=0.01, enable_role_features=true, trainable_only=false))]
    fn fit_sequence(
        &mut self,
        py: Python<'_>,
        chunks: Vec<Vec<Example>>,
        learning_rate: f32,
        changed_weight: Option<f32>,
        change_loss_scale: f32,
        weight_decay: f32,
        enable_role_features: bool,
        trainable_only: bool,
    ) -> PyResult<FitMetrics> {
        let parsed: Vec<Vec<GridWorldExample>> = chunks
            .into_iter()
            .map(|chunk| {
                chunk
                    .into_iter()
                    .map(|example| example.into_example(enable_role_features))
                    .collect::<PyResult<Vec<_>>>()
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| {
            let chunk_slices: Vec<&[GridWorldExample]> = parsed.iter().map(Vec::as_slice).collect();
            self.inner.fit_sequence_with_scope(
                &chunk_slices,
                learning_rate,
                GridWorldCellLoss {
                    changed_weight,
                    change_loss_scale,
                },
                weight_decay,
                trainable_only,
            )
        })
        .map(fit_metrics)
        .map_err(xlog_err)
    }

    /// Fit one played action through the same whole-frame minibatch objective.
    #[pyo3(signature = (frames, available_actions, action, next_frame, progress, *, learning_rate, role_features=None, changed_weight=None, change_loss_scale=1.0, weight_decay=0.01, prior_log_probs=None, action_role_features=None, enable_role_features=true, trainable_only=false))]
    fn fit(
        &mut self,
        py: Python<'_>,
        frames: Frames,
        available_actions: Vec<usize>,
        action: Action,
        next_frame: Vec<u8>,
        progress: Option<f32>,
        learning_rate: f32,
        role_features: Option<Vec<Vec<f32>>>,
        changed_weight: Option<f32>,
        change_loss_scale: f32,
        weight_decay: f32,
        prior_log_probs: Option<Vec<u8>>,
        action_role_features: Option<Vec<u8>>,
        enable_role_features: bool,
        trainable_only: bool,
    ) -> PyResult<FitMetrics> {
        let example = Example {
            frames,
            available_actions,
            action,
            next_frame,
            progress,
            role_features,
            prior_log_probs,
            action_role_features,
        };
        self.fit_batch(
            py,
            vec![example],
            learning_rate,
            changed_weight,
            change_loss_scale,
            weight_decay,
            enable_role_features,
            trainable_only,
        )
    }

    /// Structural SHA-256 identity of the active function registry and language version.
    #[getter]
    fn program_id(&self) -> PyResult<String> {
        self.inner.program_id().map_err(xlog_err)
    }

    /// Active immutable language version (`L0`, `L1::...`, ...).
    #[getter]
    fn language_version<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_py_json(py, self.inner.language_version())
    }

    /// Ordered registry names of all installed acquired spatial feature definitions.
    #[getter]
    fn spatial_definitions(&self) -> Vec<String> {
        self.inner.spatial_definitions()
    }

    /// Ordered registry names of all registered spatial acquisition rules.
    #[getter]
    fn acquisition_rules(&self) -> Vec<String> {
        self.inner.acquisition_rules()
    }

    /// Registry identity of the initial zero-valued acquisition rule.
    #[getter]
    fn initial_rule_id(&self) -> PyResult<&'static str> {
        self.inner.initial_rule_id().map_err(xlog_err)
    }

    /// Fork and install the spatial edit scorer and zero acquisition rule (`A0`).
    #[pyo3(signature = (*, seed))]
    fn install_spatial_editor(&self, py: Python<'_>, seed: u64) -> PyResult<Self> {
        py.detach(|| self.inner.install_spatial_editor(seed))
            .map(|inner| Self { inner })
            .map_err(xlog_err)
    }

    /// Fork and append an executable T3 language usage constraint, preserving old programs.
    fn revise_language(&self, py: Python<'_>, constraint: &Bound<'_, PyAny>) -> PyResult<Self> {
        let parsed: LanguageConstraint = from_py_json(py, constraint)?;
        py.detach(|| self.inner.revise_language(parsed))
            .map(|inner| Self { inner })
            .map_err(xlog_err)
    }

    /// Test whether an edit composition is admissible under the active language version.
    /// Returns `(True, None)` if admissible or `(False, reason)` if rejected.
    fn check_spatial_edit_admissible(
        &self,
        py: Python<'_>,
        edit: &Bound<'_, PyAny>,
    ) -> PyResult<(bool, Option<String>)> {
        let parsed: SpatialEdit = from_py_json(py, edit)?;
        match py.detach(|| self.inner.check_spatial_edit_admissible(&parsed)) {
            Ok(()) => Ok((true, None)),
            Err(error) => Ok((false, Some(error.to_string()))),
        }
    }

    /// Sample typed, shape-admissible spatial feature or acquisition rule edits.
    #[pyo3(signature = (*, target=None, limit=16, seed, shared_seed=false))]
    fn enumerate_spatial_edits<'py>(
        &self,
        py: Python<'py>,
        target: Option<String>,
        limit: usize,
        seed: u64,
        shared_seed: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let edits = py
            .detach(|| {
                self.inner
                    .enumerate_spatial_edits(target.as_deref(), limit, seed, shared_seed)
            })
            .map_err(xlog_err)?;
        to_py_json(py, &edits)
    }

    /// Apply a typed spatial feature (`F1`/`F2`) or acquisition rule (`A1`/`A2`) edit on a fork.
    #[pyo3(signature = (edit, *, seed))]
    fn apply_spatial_edit(
        &self,
        py: Python<'_>,
        edit: &Bound<'_, PyAny>,
        seed: u64,
    ) -> PyResult<(Self, String)> {
        let parsed: SpatialEdit = from_py_json(py, edit)?;
        let (inner, name) = py
            .detach(|| self.inner.apply_spatial_edit(&parsed, seed))
            .map_err(xlog_err)?;
        Ok((Self { inner }, name))
    }

    /// Fork a capacity-matched seeded linear feature control with identical parameter budget.
    #[pyo3(signature = (edit, *, seed))]
    fn apply_spatial_edit_control(
        &self,
        py: Python<'_>,
        edit: &Bound<'_, PyAny>,
        seed: u64,
    ) -> PyResult<(Self, String)> {
        let parsed: SpatialEdit = from_py_json(py, edit)?;
        let (inner, name) = py
            .detach(|| self.inner.apply_spatial_edit_control(&parsed, seed))
            .map_err(xlog_err)?;
        Ok((Self { inner }, name))
    }

    /// Encode three public frames and return the global CLS summary row as little-endian FP32 bytes.
    #[pyo3(signature = (frames, *, role_features=None))]
    fn summarize_history(
        &self,
        py: Python<'_>,
        frames: Frames,
        role_features: Option<Vec<Vec<f32>>>,
    ) -> PyResult<Vec<u8>> {
        let frames = history(frames)?;
        py.detach(|| {
            self.inner
                .summarize_history(frames.each_ref().map(Box::as_ref), role_features.as_deref())
        })
        .map_err(xlog_err)
    }

    /// Score candidate spatial edits with the ordinary editor and selected immutable rule.
    #[pyo3(signature = (history_summary, edits, *, rule))]
    fn score_spatial_edits<'py>(
        &self,
        py: Python<'py>,
        history_summary: Vec<u8>,
        edits: &Bound<'_, PyAny>,
        rule: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let parsed: Vec<SpatialEdit> = from_py_json(py, edits)?;
        let scores: Vec<SpatialEditScore> = py
            .detach(|| {
                self.inner
                    .score_spatial_edits(&history_summary, &parsed, &rule)
            })
            .map_err(xlog_err)?;
        to_py_json(py, &scores)
    }

    /// Update only the selected rule's parameters on one observed pair of edit losses.
    #[pyo3(signature = (history_summary, left, right, left_loss, right_loss, *, rule, learning_rate=1.0e-3))]
    fn fit_spatial_edit_preference<'py>(
        &mut self,
        py: Python<'py>,
        history_summary: Vec<u8>,
        left: &Bound<'_, PyAny>,
        right: &Bound<'_, PyAny>,
        left_loss: f64,
        right_loss: f64,
        rule: String,
        learning_rate: f32,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let left_edit: SpatialEdit = from_py_json(py, left)?;
        let right_edit: SpatialEdit = from_py_json(py, right)?;
        let fit: Option<SpatialPreferenceFit> = py
            .detach(|| {
                self.inner.fit_spatial_edit_preference(
                    &history_summary,
                    &left_edit,
                    &right_edit,
                    left_loss,
                    right_loss,
                    &rule,
                    learning_rate,
                )
            })
            .map_err(xlog_err)?;
        fit.map(|value| to_py_json(py, &value)).transpose()
    }

    /// Mean data gradient norms by physical tensor from the last successful update.
    #[getter]
    fn last_gradient_norms(&self) -> BTreeMap<String, f32> {
        self.inner.last_gradient_norms().clone()
    }

    /// L2 norm of every physical parameter tensor, keyed by parameter name.
    fn parameter_norms(&self, py: Python<'_>) -> PyResult<BTreeMap<String, f32>> {
        py.detach(|| self.inner.parameter_norms()).map_err(xlog_err)
    }

    /// Measure per-layer refinement attention KL divergence between enabled action role
    /// features and either disabled roles (`baseline_action_role_features=None`) or an
    /// explicit baseline buffer, aggregated over fired vs other patches.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (frames, available_actions, action, *, fired_patch_mask, role_features=None, prior_log_probs=None, action_role_features=None, baseline_action_role_features=None, episode_state=None, disabled_definition=None))]
    fn attention_kl<'py>(
        &self,
        py: Python<'py>,
        frames: Frames,
        available_actions: Vec<usize>,
        action: Action,
        fired_patch_mask: Vec<bool>,
        role_features: Option<Vec<Vec<f32>>>,
        prior_log_probs: Option<Vec<u8>>,
        action_role_features: Option<Vec<u8>>,
        baseline_action_role_features: Option<Vec<u8>>,
        episode_state: Option<Vec<u8>>,
        disabled_definition: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let frames = history(frames)?;
        let action = parse_action(action)?;
        let action_inputs = GridWorldActionInputs {
            prior_log_probs,
            action_role_features,
            disable_role_features: false,
        };
        let result = py
            .detach(|| {
                self.inner.attention_kl(
                    frames.each_ref().map(Box::as_ref),
                    &available_actions,
                    action,
                    &fired_patch_mask,
                    role_features.as_deref(),
                    &action_inputs,
                    baseline_action_role_features.as_deref(),
                    episode_state.as_deref(),
                    disabled_definition.as_deref(),
                )
            })
            .map_err(xlog_err)?;
        attention_kl_dict(py, result)
    }

    /// Fork resident weights and optionally start AdamW with zero moments and update count.
    #[pyo3(signature = (*, reset_optimizer=false))]
    fn fork(&self, py: Python<'_>, reset_optimizer: bool) -> PyResult<Self> {
        py.detach(|| {
            if reset_optimizer {
                self.inner.fork_with_fresh_optimizer()
            } else {
                Ok(self.inner.fork())
            }
        })
        .map(|inner| Self { inner })
        .map_err(xlog_err)
    }

    /// Store the full immutable model and optimizer, returning the SHA-256 identity.
    #[cfg(feature = "host-io")]
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<String> {
        py.detach(|| self.inner.save(&path))
            .map(|digest| digest.iter().map(|byte| format!("{byte:02x}")).collect())
            .map_err(xlog_err)
    }

    /// Verify the expected digest before publishing the restored model on the chosen device.
    #[cfg(feature = "host-io")]
    #[staticmethod]
    #[pyo3(signature = (path, *, snapshot_identity, device, memory_budget_bytes))]
    fn restore(
        py: Python<'_>,
        path: PathBuf,
        snapshot_identity: &str,
        device: usize,
        memory_budget_bytes: u64,
    ) -> PyResult<Self> {
        let digest = parse_snapshot_identity(snapshot_identity)?;
        py.detach(|| NativeGridWorldModel::restore(&path, digest, device, memory_budget_bytes))
            .map(|inner| Self { inner })
            .map_err(xlog_err)
    }
}
