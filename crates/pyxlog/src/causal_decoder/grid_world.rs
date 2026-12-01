//! Public whole-frame prediction, minibatch training and cold restoration.

use super::grid::{action as parse_action, Action};
use super::*;
use std::collections::BTreeMap;
use xlog_runtime::causal_decoder::grid_world::{
    GridPriorCounts, GridWorldActionInputs, GridWorldCellLoss, GridWorldExample, GridWorldFit,
    GridWorldFrame, GridWorldPrediction, GridWorldPrior, GridWorldReadout, NativeGridWorldModel,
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
    Ok(result)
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
    #[pyo3(signature = (*, device, seed, loops, prior_counts=None, symmetric_prior=false, local_residual=false, neighbor_copy=false, supervised_local=false, shared_cell_head=false, action_role_width=0, memory_budget_bytes=8_589_934_592))]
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
                },
                supervised_local,
            )
        })
        .map(|inner| Self { inner })
        .map_err(xlog_err)
    }

    /// Predict all cells for each action in menu order after one shared history encoding.
    #[pyo3(signature = (frames, available_actions, actions, *, role_features=None, prior_log_probs=None, action_role_features=None, enable_role_features=true))]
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
                self.inner.predict_conditioned_batch(
                    frames.each_ref().map(Box::as_ref),
                    &available_actions,
                    &actions,
                    role_features.as_deref(),
                    Some(&inputs),
                )
            })
            .map_err(xlog_err)?;
        results
            .into_iter()
            .map(|value| prediction_dict(py, value))
            .collect()
    }

    /// Predict one complete frame for a proposed legal action.
    #[pyo3(signature = (frames, available_actions, action, *, role_features=None, prior_log_probs=None, action_role_features=None, enable_role_features=true))]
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
            )?
            .pop()
            .expect("single action produces one prediction"))
    }

    /// Fit played transitions with one AdamW update. NLL is absent for unobserved cell groups.
    #[pyo3(signature = (examples, *, learning_rate, changed_weight=None, change_loss_scale=1.0, weight_decay=0.01, enable_role_features=true))]
    fn fit_batch(
        &mut self,
        py: Python<'_>,
        examples: Vec<Example>,
        learning_rate: f32,
        changed_weight: Option<f32>,
        change_loss_scale: f32,
        weight_decay: f32,
        enable_role_features: bool,
    ) -> PyResult<FitMetrics> {
        let examples = examples
            .into_iter()
            .map(|example| example.into_example(enable_role_features))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| {
            self.inner.fit_batch(
                &examples,
                learning_rate,
                GridWorldCellLoss {
                    changed_weight,
                    change_loss_scale,
                },
                weight_decay,
            )
        })
        .map(fit_metrics)
        .map_err(xlog_err)
    }

    /// Fit one played action through the same whole-frame minibatch objective.
    #[pyo3(signature = (frames, available_actions, action, next_frame, progress, *, learning_rate, role_features=None, changed_weight=None, change_loss_scale=1.0, weight_decay=0.01, prior_log_probs=None, action_role_features=None, enable_role_features=true))]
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
        )
    }

    /// Mean data gradient norms by physical tensor from the last successful update.
    #[getter]
    fn last_gradient_norms(&self) -> BTreeMap<String, f32> {
        self.inner.last_gradient_norms().clone()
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
