//! Public whole-frame prediction, minibatch training and cold restoration.

use super::grid::{action as parse_action, Action};
use super::*;
use pyo3::types::{PyByteArray, PyBytes, PyList, PyString};
use std::collections::BTreeMap;
use xlog_world_model::causal_decoder::grid_world::{
    decode_encoded_offset, DerivedRelationalEffect, DerivedRelationalHazard,
    DerivedRelationalSubgoal, DisabledScope, GridPriorCounts, GridWorldActionInputs,
    GridWorldAttentionKl, GridWorldCellLoss, GridWorldExample, GridWorldFit, GridWorldFrame,
    GridWorldPrediction, GridWorldPrior, GridWorldReadout, GridWorldRollout, GridWorldSequenceFit,
    LanguageConstraint, NativeGridWorldModel, RelationalAcquisitionEvaluation,
    RelationalActivationReport, RelationalDefinitionKind, RelationalRuleProvenance,
    RelationalWeightReport, SceneFacts, SceneRelationData, SpatialEdit, SpatialEditScore,
    SpatialPreferenceFit, SymbolicGridPrediction, DEFAULT_CONFIDENCE_BP,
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

fn sequence_fit_result(
    py: Python<'_>,
    outcome: GridWorldSequenceFit,
    return_final_states: bool,
) -> PyResult<Py<PyAny>> {
    let metrics = fit_metrics(outcome.fit);
    if !return_final_states {
        return Ok(metrics.into_pyobject(py)?.into_any().unbind());
    }
    let states = PyList::empty(py);
    for state in outcome.final_episode_states {
        match state {
            Some(bytes) => states.append(PyBytes::new(py, &bytes))?,
            None => states.append(py.None())?,
        }
    }
    Ok((metrics, states).into_pyobject(py)?.into_any().unbind())
}

fn provenance_list<'py>(
    py: Python<'py>,
    items: Vec<RelationalRuleProvenance>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for item in items {
        let entry = PyDict::new(py);
        entry.set_item("rule_id", item.rule_id)?;
        entry.set_item("digest", item.digest)?;
        entry.set_item("role_slot", item.role_slot)?;
        entry.set_item("kind", item.kind.as_str())?;
        entry.set_item("confidence_bp", item.confidence_bp)?;
        entry.set_item("object_ids", item.object_ids)?;
        entry.set_item("proof_count", item.proof_count)?;
        let traces = PyList::empty(py);
        for trace in item.proof_traces {
            let trace_dict = PyDict::new(py);
            trace_dict.set_item("object_id", trace.object_id)?;
            trace_dict.set_item("patches", trace.patches)?;
            trace_dict.set_item("supporting_facts", trace.supporting_facts)?;
            traces.append(trace_dict)?;
        }
        entry.set_item("proof_traces", traces)?;
        list.append(entry)?;
    }
    Ok(list)
}

fn derived_effects_list<'py>(
    py: Python<'py>,
    items: Vec<DerivedRelationalEffect>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for effect in items {
        let entry = PyDict::new(py);
        match effect {
            DerivedRelationalEffect::Translate {
                rule_id,
                object_id,
                dx_enc,
                dy_enc,
                priority_bp,
                confidence_bp,
            } => {
                let dx = decode_encoded_offset(dx_enc).map_err(xlog_err)?;
                let dy = decode_encoded_offset(dy_enc).map_err(xlog_err)?;
                entry.set_item("effect_type", "translate")?;
                entry.set_item("rule_id", rule_id)?;
                entry.set_item("object_id", object_id)?;
                entry.set_item("dx", dx)?;
                entry.set_item("dy", dy)?;
                entry.set_item("dx_enc", dx_enc)?;
                entry.set_item("dy_enc", dy_enc)?;
                entry.set_item("priority_bp", priority_bp)?;
                entry.set_item("confidence_bp", confidence_bp)?;
            }
            DerivedRelationalEffect::RecolorFrom {
                rule_id,
                object_id,
                source_object_id,
                priority_bp,
                confidence_bp,
            } => {
                entry.set_item("effect_type", "recolor_from")?;
                entry.set_item("rule_id", rule_id)?;
                entry.set_item("object_id", object_id)?;
                entry.set_item("source_object_id", source_object_id)?;
                entry.set_item("priority_bp", priority_bp)?;
                entry.set_item("confidence_bp", confidence_bp)?;
            }
            DerivedRelationalEffect::RecolorColor {
                rule_id,
                object_id,
                target_color,
                priority_bp,
                confidence_bp,
            } => {
                entry.set_item("effect_type", "recolor_color")?;
                entry.set_item("rule_id", rule_id)?;
                entry.set_item("object_id", object_id)?;
                entry.set_item("target_color", target_color)?;
                entry.set_item("priority_bp", priority_bp)?;
                entry.set_item("confidence_bp", confidence_bp)?;
            }
            DerivedRelationalEffect::Despawn {
                rule_id,
                object_id,
                bg_color,
                priority_bp,
                confidence_bp,
            } => {
                entry.set_item("effect_type", "despawn")?;
                entry.set_item("rule_id", rule_id)?;
                entry.set_item("object_id", object_id)?;
                entry.set_item("bg_color", bg_color)?;
                entry.set_item("priority_bp", priority_bp)?;
                entry.set_item("confidence_bp", confidence_bp)?;
            }
            DerivedRelationalEffect::SpawnCopy {
                rule_id,
                source_object_id,
                dx_enc,
                dy_enc,
                priority_bp,
                confidence_bp,
            } => {
                let dx = decode_encoded_offset(dx_enc).map_err(xlog_err)?;
                let dy = decode_encoded_offset(dy_enc).map_err(xlog_err)?;
                entry.set_item("effect_type", "spawn_copy")?;
                entry.set_item("rule_id", rule_id)?;
                entry.set_item("source_object_id", source_object_id)?;
                entry.set_item("dx", dx)?;
                entry.set_item("dy", dy)?;
                entry.set_item("dx_enc", dx_enc)?;
                entry.set_item("dy_enc", dy_enc)?;
                entry.set_item("priority_bp", priority_bp)?;
                entry.set_item("confidence_bp", confidence_bp)?;
            }
        }
        list.append(entry)?;
    }
    Ok(list)
}

fn derived_hazards_list<'py>(
    py: Python<'py>,
    items: Vec<DerivedRelationalHazard>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for item in items {
        let entry = PyDict::new(py);
        entry.set_item("rule_id", item.rule_id)?;
        entry.set_item("action_id", item.action_id)?;
        entry.set_item("risk_bp", item.risk_bp)?;
        entry.set_item("confidence_bp", item.confidence_bp)?;
        list.append(entry)?;
    }
    Ok(list)
}

fn derived_subgoals_list<'py>(
    py: Python<'py>,
    items: Vec<DerivedRelationalSubgoal>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for item in items {
        let entry = PyDict::new(py);
        entry.set_item("rule_id", item.rule_id)?;
        entry.set_item("goal_id", item.goal_id)?;
        entry.set_item("score_bp", item.score_bp)?;
        entry.set_item("confidence_bp", item.confidence_bp)?;
        list.append(entry)?;
    }
    Ok(list)
}

fn weight_report_dict(
    py: Python<'_>,
    report: RelationalWeightReport,
) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("rule_id", report.rule_id)?;
    result.set_item("confidence_bp", report.confidence_bp)?;
    result.set_item("effective_probability", report.effective_probability)?;
    Ok(result)
}

fn parse_batch_optional_bytes(
    obj: Option<&Bound<'_, PyAny>>,
    count: usize,
) -> PyResult<(Option<Vec<u8>>, Vec<Option<Vec<u8>>>)> {
    let Some(obj) = obj else {
        return Ok((None, vec![None; count]));
    };
    if obj.is_instance_of::<PyBytes>() || obj.is_instance_of::<PyByteArray>() {
        let bytes: Vec<u8> = obj.extract()?;
        return Ok((Some(bytes), vec![None; count]));
    }
    if obj.is_instance_of::<PyString>() {
        return Err(PyValueError::new_err(
            "cell_object_ids must be bytes or a sequence of per-action bytes/None",
        ));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyValueError::new_err(
            "cell_object_ids must be bytes or a sequence of per-action bytes/None",
        )
    })?;
    let mut per_action = Vec::with_capacity(count);
    for item_res in iter {
        let item = item_res?;
        if item.is_none() {
            per_action.push(None);
        } else {
            let bytes: Vec<u8> = item.extract().map_err(|_| {
                PyValueError::new_err("each per-action cell_object_ids entry must be bytes or None")
            })?;
            per_action.push(Some(bytes));
        }
    }
    if per_action.len() != count {
        return Err(PyValueError::new_err(
            "supply either one shared cell_object_ids buffer or one entry per action in menu order",
        ));
    }
    Ok((None, per_action))
}

fn acquisition_eval_dict(
    py: Python<'_>,
    value: RelationalAcquisitionEvaluation,
) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("rule_invoked", value.rule_invoked)?;
    result.set_item(
        "invoked_acquisition_rule_id",
        value.invoked_acquisition_rule_id,
    )?;
    result.set_item("digest", value.digest)?;
    result.set_item("selected_candidate_id", value.selected_candidate_id)?;
    result.set_item("abstained", value.abstained)?;
    result.set_item("accepted_ids", value.accepted_ids)?;
    result.set_item("rejected_ids", value.rejected_ids)?;
    result.set_item("candidate_scores", value.candidate_scores)?;
    result.set_item("disabled_calls", value.disabled_calls)?;
    result.set_item("provenance", provenance_list(py, value.provenance)?)?;
    Ok(result)
}

fn activation_report_dict(
    py: Python<'_>,
    report: RelationalActivationReport,
) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("rule_id", report.rule_id)?;
    result.set_item("active", report.active)?;
    result.set_item("effective_active_rules", report.effective_active_rules)?;
    result.set_item("dred_applied", report.dred_applied)?;
    result.set_item("affected_sccs", report.affected_sccs)?;
    result.set_item("incremental_sccs", report.incremental_sccs)?;
    result.set_item("recomputed_sccs", report.recomputed_sccs)?;
    Ok(result)
}

fn parse_scene_facts(obj: &Bound<'_, PyAny>) -> PyResult<SceneFacts> {
    let dict = obj.cast::<PyDict>().map_err(|_| {
        PyValueError::new_err(
            "scene_facts must be a dict mapping predicate names to row tuples or DLPack tensors",
        )
    })?;
    let mut relations = BTreeMap::new();
    for (k, v) in dict.iter() {
        let name: String = k.extract().map_err(|_| {
            PyValueError::new_err("scene_facts keys must be predicate name strings")
        })?;
        if v.is_instance_of::<PyString>() || v.is_instance_of::<PyBytes>() {
            return Err(PyValueError::new_err(format!(
                "scene_facts relation {name:?} must be a sequence of tuples or DLPack column tensors"
            )));
        }
        if v.hasattr("__dlpack__")? {
            let tensor = crate::dlpack_from_py(&v)?;
            relations.insert(name, SceneRelationData::from_dlpack(vec![tensor]));
            continue;
        }
        let mut iter = v.try_iter().map_err(|_| {
            PyValueError::new_err(format!(
                "scene_facts relation {name:?} must be a sequence of tuples or DLPack column tensors"
            ))
        })?;
        let Some(first_res) = iter.next() else {
            relations.insert(name, SceneRelationData::Rows(Vec::new()));
            continue;
        };
        let first = first_res?;
        if first.hasattr("__dlpack__")? {
            let mut tensors = vec![crate::dlpack_from_py(&first)?];
            for item_res in iter {
                let item = item_res?;
                if !item.hasattr("__dlpack__")? {
                    return Err(PyValueError::new_err(format!(
                        "scene_facts relation {name:?} mixes DLPack tensors and non-DLPack entries"
                    )));
                }
                tensors.push(crate::dlpack_from_py(&item)?);
            }
            relations.insert(name, SceneRelationData::from_dlpack(tensors));
        } else {
            let parse_row = |entry: &Bound<'_, PyAny>| -> PyResult<Vec<i128>> {
                if entry.is_instance_of::<PyString>() || entry.is_instance_of::<PyBytes>() {
                    return Err(PyValueError::new_err(format!(
                        "scene_facts relation {name:?} rows must be integer tuples"
                    )));
                }
                if let Ok(scalar) = entry.extract::<i128>() {
                    return Ok(vec![scalar]);
                }
                let mut row = Vec::new();
                let row_iter = entry.try_iter().map_err(|_| {
                    PyValueError::new_err(format!(
                        "scene_facts relation {name:?} rows must be integer tuples"
                    ))
                })?;
                for cell_res in row_iter {
                    let cell = cell_res?;
                    if cell.is_instance_of::<PyString>() || cell.is_instance_of::<PyBytes>() {
                        return Err(PyValueError::new_err(format!(
                            "scene_facts relation {name:?} cells must be integers"
                        )));
                    }
                    let val: i128 = cell.extract().map_err(|_| {
                        PyValueError::new_err(format!(
                            "scene_facts relation {name:?} cells must be integers"
                        ))
                    })?;
                    row.push(val);
                }
                Ok(row)
            };
            let mut rows = vec![parse_row(&first)?];
            for item_res in iter {
                rows.push(parse_row(&item_res?)?);
            }
            relations.insert(name, SceneRelationData::Rows(rows));
        }
    }
    Ok(SceneFacts::new(relations))
}

fn parse_batch_scene_facts(
    scene_facts: Option<&Bound<'_, PyAny>>,
    count: usize,
) -> PyResult<(Option<SceneFacts>, Vec<Option<SceneFacts>>)> {
    let Some(obj) = scene_facts else {
        return Ok((None, (0..count).map(|_| None).collect()));
    };
    if obj.is_instance_of::<PyDict>() {
        return Ok((
            Some(parse_scene_facts(obj)?),
            (0..count).map(|_| None).collect(),
        ));
    }
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyValueError::new_err(
            "scene_facts must be a dict or a sequence of per-action dicts/None",
        ));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyValueError::new_err("scene_facts must be a dict or a sequence of per-action dicts/None")
    })?;
    let mut per_action = Vec::with_capacity(count);
    for item_res in iter {
        let item = item_res?;
        if item.is_none() {
            per_action.push(None);
        } else {
            per_action.push(Some(parse_scene_facts(&item)?));
        }
    }
    if per_action.len() != count {
        return Err(PyValueError::new_err(
            "supply either one shared scene_facts dict or one entry per action in menu order",
        ));
    }
    Ok((None, per_action))
}

fn prediction_dict(py: Python<'_>, value: GridWorldPrediction) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("p_changed", value.p_changed)?;
    result.set_item("color_log_probs", value.color_log_probs)?;
    result.set_item("expected_progress", value.expected_progress)?;
    if let Some(expected_value) = value.expected_value {
        result.set_item("expected_value", expected_value)?;
    }
    if let Some(action_q) = value.action_q {
        result.set_item("action_q", action_q)?;
    }
    result.set_item("disabled_calls", value.disabled_calls)?;
    result.set_item("fired_rule_ids", value.fired_rule_ids)?;
    result.set_item("fired_patch_mask", value.fired_patch_mask)?;
    result.set_item(
        "rule_provenance",
        provenance_list(py, value.rule_provenance)?,
    )?;
    result.set_item(
        "derived_effects",
        derived_effects_list(py, value.derived_effects)?,
    )?;
    result.set_item(
        "derived_hazards",
        derived_hazards_list(py, value.derived_hazards)?,
    )?;
    result.set_item(
        "derived_subgoals",
        derived_subgoals_list(py, value.derived_subgoals)?,
    )?;
    result.set_item(
        "symbolic_prior_applied_cells",
        value.symbolic_prior_applied_cells,
    )?;
    if let Some(episode_state) = value.episode_state {
        result.set_item("episode_state", PyBytes::new(py, &episode_state))?;
    }
    Ok(result)
}

fn symbolic_prediction_dict(
    py: Python<'_>,
    value: SymbolicGridPrediction,
) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    result.set_item(
        "symbolic_next_frame",
        PyBytes::new(py, &value.symbolic_next_frame),
    )?;
    if let Some(log_probs) = value.symbolic_prior_log_probs {
        result.set_item("symbolic_prior_log_probs", PyBytes::new(py, &log_probs))?;
    }
    result.set_item(
        "derived_effects",
        derived_effects_list(py, value.derived_effects)?,
    )?;
    result.set_item(
        "derived_hazards",
        derived_hazards_list(py, value.derived_hazards)?,
    )?;
    result.set_item(
        "derived_subgoals",
        derived_subgoals_list(py, value.derived_subgoals)?,
    )?;
    result.set_item("fired_rule_ids", value.fired_rule_ids)?;
    result.set_item("fired_patch_mask", value.fired_patch_mask)?;
    result.set_item(
        "rule_provenance",
        provenance_list(py, value.rule_provenance)?,
    )?;
    result.set_item(
        "symbolic_prior_applied_cells",
        value.symbolic_prior_applied_cells,
    )?;
    result.set_item("symbolic_changed_cells", value.symbolic_changed_cells)?;
    result.set_item("disabled_calls", value.disabled_calls)?;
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

fn to_py_json<'py, T: serde::Serialize + ?Sized>(
    py: Python<'py>,
    value: &T,
) -> PyResult<Bound<'py, PyAny>> {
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
    value_target: Option<f32>,
    #[pyo3(default)]
    q_target: Option<f32>,
    #[pyo3(default)]
    role_features: Option<Vec<Vec<f32>>>,
    #[pyo3(default)]
    prior_log_probs: Option<Vec<u8>>,
    #[pyo3(default)]
    action_role_features: Option<Vec<u8>>,
    #[pyo3(default)]
    scene_facts: Option<Py<PyAny>>,
    #[pyo3(default)]
    cell_object_ids: Option<Vec<u8>>,
    #[pyo3(default)]
    bg_color: Option<u8>,
}

impl Example {
    fn into_example(
        self,
        py: Python<'_>,
        enable_role_features: bool,
    ) -> PyResult<GridWorldExample> {
        let scene_facts = self
            .scene_facts
            .as_ref()
            .map(|obj| parse_scene_facts(obj.bind(py)))
            .transpose()?;
        Ok(GridWorldExample {
            frames: history(self.frames)?,
            action: parse_action(self.action)?,
            available_actions: self.available_actions,
            next_frame: frame(self.next_frame)?,
            progress: self.progress,
            value_target: self.value_target,
            q_target: self.q_target,
            role_features: self.role_features,
            action_inputs: GridWorldActionInputs {
                prior_log_probs: self.prior_log_probs,
                action_role_features: self.action_role_features,
                disable_role_features: !enable_role_features,
                scene_facts,
                cell_object_ids: self.cell_object_ids,
                bg_color: self.bg_color,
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
    #[pyo3(signature = (*, device, seed, loops, prior_counts=None, symmetric_prior=false, local_residual=false, neighbor_copy=false, supervised_local=false, shared_cell_head=false, action_role_width=0, symbolic_attention_modulation=false, insertion_depth=None, spatial_rope_2d=false, episode_state_slots=0, spatial_episode_state=false, signed_value_head=false, memory_budget_bytes=8_589_934_592))]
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
        spatial_episode_state: bool,
        signed_value_head: bool,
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
                    spatial_episode_state,
                    signed_value_head,
                },
                supervised_local,
            )
        })
        .map(|inner| Self { inner })
        .map_err(xlog_err)
    }

    /// Predict all cells for each action in menu order after one shared history encoding.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (frames, available_actions, actions, *, role_features=None, prior_log_probs=None, action_role_features=None, scene_facts=None, cell_object_ids=None, bg_color=None, enable_role_features=true, episode_state=None, disabled_definition=None, disabled_scope="all"))]
    fn predict_batch<'py>(
        &self,
        py: Python<'py>,
        frames: Frames,
        available_actions: Vec<usize>,
        actions: Vec<Action>,
        role_features: Option<Vec<Vec<f32>>>,
        prior_log_probs: Option<ActionBuffers>,
        action_role_features: Option<ActionBuffers>,
        scene_facts: Option<&Bound<'_, PyAny>>,
        cell_object_ids: Option<&Bound<'_, PyAny>>,
        bg_color: Option<u8>,
        enable_role_features: bool,
        episode_state: Option<Vec<u8>>,
        disabled_definition: Option<String>,
        disabled_scope: &str,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let scope = DisabledScope::parse(disabled_scope).map_err(xlog_err)?;
        let frames = history(frames)?;
        let actions = actions
            .into_iter()
            .map(parse_action)
            .collect::<PyResult<Vec<_>>>()?;
        let (shared_scene_facts, per_action_scene_facts) =
            parse_batch_scene_facts(scene_facts, actions.len())?;
        let (shared_cell_ids, per_action_cell_ids) =
            parse_batch_optional_bytes(cell_object_ids, actions.len())?;
        let inputs = menu_buffers(prior_log_probs, actions.len())?
            .into_iter()
            .zip(menu_buffers(action_role_features, actions.len())?)
            .zip(per_action_scene_facts)
            .zip(per_action_cell_ids)
            .map(
                |(((prior_log_probs, action_role_features), scene_facts), cell_ids)| {
                    GridWorldActionInputs {
                        prior_log_probs,
                        action_role_features,
                        disable_role_features: !enable_role_features,
                        scene_facts,
                        cell_object_ids: cell_ids.or_else(|| shared_cell_ids.clone()),
                        bg_color,
                    }
                },
            )
            .collect::<Vec<_>>();
        let results = py
            .detach(|| {
                self.inner.predict_conditioned_batch_with_relational(
                    frames.each_ref().map(Box::as_ref),
                    &available_actions,
                    &actions,
                    role_features.as_deref(),
                    Some(&inputs),
                    shared_scene_facts.as_ref(),
                    episode_state.as_deref(),
                    disabled_definition.as_deref(),
                    scope,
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
    #[pyo3(signature = (frames, available_actions, action, *, role_features=None, prior_log_probs=None, action_role_features=None, scene_facts=None, cell_object_ids=None, bg_color=None, enable_role_features=true, episode_state=None, disabled_definition=None, disabled_scope="all"))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        frames: Frames,
        available_actions: Vec<usize>,
        action: Action,
        role_features: Option<Vec<Vec<f32>>>,
        prior_log_probs: Option<Vec<u8>>,
        action_role_features: Option<Vec<u8>>,
        scene_facts: Option<&Bound<'_, PyAny>>,
        cell_object_ids: Option<Vec<u8>>,
        bg_color: Option<u8>,
        enable_role_features: bool,
        episode_state: Option<Vec<u8>>,
        disabled_definition: Option<String>,
        disabled_scope: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        if let Some(obj) = scene_facts {
            if !obj.is_instance_of::<PyDict>() {
                return Err(PyValueError::new_err(
                    "predict scene_facts must be a dict mapping predicate names to rows or DLPack tensors",
                ));
            }
        }
        let scope = DisabledScope::parse(disabled_scope).map_err(xlog_err)?;
        let frames = history(frames)?;
        let action = parse_action(action)?;
        let shared_scene_facts = scene_facts.map(parse_scene_facts).transpose()?;
        let inputs = vec![GridWorldActionInputs {
            prior_log_probs,
            action_role_features,
            disable_role_features: !enable_role_features,
            scene_facts: None,
            cell_object_ids,
            bg_color,
        }];
        let mut results = py
            .detach(|| {
                self.inner.predict_conditioned_batch_with_relational(
                    frames.each_ref().map(Box::as_ref),
                    &available_actions,
                    &[action],
                    role_features.as_deref(),
                    Some(&inputs),
                    shared_scene_facts.as_ref(),
                    episode_state.as_deref(),
                    disabled_definition.as_deref(),
                    scope,
                )
            })
            .map_err(xlog_err)?;
        prediction_dict(
            py,
            results
                .pop()
                .expect("single action produces one prediction"),
        )
    }

    /// Execute only GPU Datalog/DRed + deterministic symbolic prior synthesis across a menu
    /// of candidate actions from one state, skipping the neural transformer pass.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (frames, available_actions, actions, *, scene_facts=None, cell_object_ids=None, bg_color=None, disabled_definition=None, return_log_probs=false, collect_provenance=false))]
    fn predict_symbolic_batch<'py>(
        &self,
        py: Python<'py>,
        frames: Frames,
        available_actions: Vec<usize>,
        actions: Vec<Action>,
        scene_facts: Option<&Bound<'_, PyAny>>,
        cell_object_ids: Option<&Bound<'_, PyAny>>,
        bg_color: Option<u8>,
        disabled_definition: Option<String>,
        return_log_probs: bool,
        collect_provenance: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let frames = history(frames)?;
        let actions = actions
            .into_iter()
            .map(parse_action)
            .collect::<PyResult<Vec<_>>>()?;
        let (shared_scene_facts, per_action_scene_facts) =
            parse_batch_scene_facts(scene_facts, actions.len())?;
        let (shared_cell_ids, per_action_cell_ids) =
            parse_batch_optional_bytes(cell_object_ids, actions.len())?;
        let has_per_action_scene = per_action_scene_facts.iter().any(Option::is_some);
        let has_per_action_cells = per_action_cell_ids.iter().any(Option::is_some);
        let results = py
            .detach(|| {
                self.inner.predict_symbolic_batch(
                    frames.each_ref().map(Box::as_ref),
                    &available_actions,
                    &actions,
                    shared_scene_facts.as_ref(),
                    has_per_action_scene.then_some(per_action_scene_facts.as_slice()),
                    shared_cell_ids.as_deref(),
                    has_per_action_cells.then_some(per_action_cell_ids.as_slice()),
                    bg_color,
                    disabled_definition.as_deref(),
                    return_log_probs,
                    collect_provenance,
                )
            })
            .map_err(xlog_err)?;
        results
            .into_iter()
            .map(|value| symbolic_prediction_dict(py, value))
            .collect()
    }

    /// Fit played transitions with one AdamW update. NLL is absent for unobserved cell groups.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (examples, *, learning_rate, changed_weight=None, change_loss_scale=1.0, value_loss_scale=1.0, weight_decay=0.01, enable_role_features=true, trainable_only=false))]
    fn fit_batch(
        &mut self,
        py: Python<'_>,
        examples: Vec<Example>,
        learning_rate: f32,
        changed_weight: Option<f32>,
        change_loss_scale: f32,
        value_loss_scale: f32,
        weight_decay: f32,
        enable_role_features: bool,
        trainable_only: bool,
    ) -> PyResult<FitMetrics> {
        let examples = examples
            .into_iter()
            .map(|example| example.into_example(py, enable_role_features))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| {
            self.inner.fit_batch_with_scope(
                &examples,
                learning_rate,
                GridWorldCellLoss {
                    changed_weight,
                    change_loss_scale,
                    value_loss_scale,
                },
                weight_decay,
                trainable_only,
            )
        })
        .map(fit_metrics)
        .map_err(xlog_err)
    }

    /// Fit sequential episode chunks (1..=16 steps each) with exact checkpointed truncated-BPTT
    /// through carried episode state when `episode_state_slots > 0`, optionally seeded with
    /// detached `initial_episode_states` and returning `(metrics, final_episode_states)` when
    /// `return_final_states=True`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (chunks, *, learning_rate, initial_episode_states=None, changed_weight=None, change_loss_scale=1.0, value_loss_scale=1.0, weight_decay=0.01, enable_role_features=true, trainable_only=false, return_final_states=false))]
    fn fit_sequence(
        &mut self,
        py: Python<'_>,
        chunks: Vec<Vec<Example>>,
        learning_rate: f32,
        initial_episode_states: Option<ActionBuffers>,
        changed_weight: Option<f32>,
        change_loss_scale: f32,
        value_loss_scale: f32,
        weight_decay: f32,
        enable_role_features: bool,
        trainable_only: bool,
        return_final_states: bool,
    ) -> PyResult<Py<PyAny>> {
        self.run_sequence_fit(
            py,
            chunks,
            learning_rate,
            initial_episode_states,
            changed_weight,
            change_loss_scale,
            value_loss_scale,
            weight_decay,
            enable_role_features,
            trainable_only,
            return_final_states,
            None,
        )
    }

    /// Fit multi-step episode chunks on the model's own predicted frames (`argmax(color_log_probs)`
    /// at steps `t >= 1` with scheduled sampling and carried `episode_state`), directly training
    /// against multi-step open-loop rollout drift on GPU.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (sequences, *, learning_rate, rollout_horizon=4, scheduled_sampling_prob=1.0, seed=0, initial_episode_states=None, changed_weight=None, change_loss_scale=1.0, value_loss_scale=1.0, weight_decay=0.01, enable_role_features=true, trainable_only=false, return_final_states=false))]
    fn fit_rollout(
        &mut self,
        py: Python<'_>,
        sequences: Vec<Vec<Example>>,
        learning_rate: f32,
        rollout_horizon: usize,
        scheduled_sampling_prob: f32,
        seed: u64,
        initial_episode_states: Option<ActionBuffers>,
        changed_weight: Option<f32>,
        change_loss_scale: f32,
        value_loss_scale: f32,
        weight_decay: f32,
        enable_role_features: bool,
        trainable_only: bool,
        return_final_states: bool,
    ) -> PyResult<Py<PyAny>> {
        self.run_sequence_fit(
            py,
            sequences,
            learning_rate,
            initial_episode_states,
            changed_weight,
            change_loss_scale,
            value_loss_scale,
            weight_decay,
            enable_role_features,
            trainable_only,
            return_final_states,
            Some(GridWorldRollout {
                rollout_horizon,
                scheduled_sampling_prob,
                seed,
            }),
        )
    }

    /// Fit one played action through the same whole-frame minibatch objective.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (frames, available_actions, action, next_frame, progress, *, learning_rate, value_target=None, q_target=None, role_features=None, changed_weight=None, change_loss_scale=1.0, value_loss_scale=1.0, weight_decay=0.01, prior_log_probs=None, action_role_features=None, scene_facts=None, cell_object_ids=None, bg_color=None, enable_role_features=true, trainable_only=false))]
    fn fit(
        &mut self,
        py: Python<'_>,
        frames: Frames,
        available_actions: Vec<usize>,
        action: Action,
        next_frame: Vec<u8>,
        progress: Option<f32>,
        learning_rate: f32,
        value_target: Option<f32>,
        q_target: Option<f32>,
        role_features: Option<Vec<Vec<f32>>>,
        changed_weight: Option<f32>,
        change_loss_scale: f32,
        value_loss_scale: f32,
        weight_decay: f32,
        prior_log_probs: Option<Vec<u8>>,
        action_role_features: Option<Vec<u8>>,
        scene_facts: Option<Py<PyAny>>,
        cell_object_ids: Option<Vec<u8>>,
        bg_color: Option<u8>,
        enable_role_features: bool,
        trainable_only: bool,
    ) -> PyResult<FitMetrics> {
        let example = Example {
            frames,
            available_actions,
            action,
            next_frame,
            progress,
            value_target,
            q_target,
            role_features,
            prior_log_probs,
            action_role_features,
            scene_facts,
            cell_object_ids,
            bg_color,
        };
        self.fit_batch(
            py,
            vec![example],
            learning_rate,
            changed_weight,
            change_loss_scale,
            value_loss_scale,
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

    /// Deterministic 64-bit hash of a predicate name compatible with `uses_pred_hash`.
    #[staticmethod]
    fn ast_predicate_hash(name: &str) -> u64 {
        NativeGridWorldModel::ast_predicate_hash(name)
    }

    /// Registered GPU Datalog/DRed relational definitions and their SHA-256 digests.
    #[getter]
    fn relational_definitions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_py_json(py, self.inner.relational_definitions())
    }

    /// Registered versioned Datalog acquisition rules and their SHA-256 digests.
    #[getter]
    fn relational_acquisition_rules<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_py_json(py, self.inner.relational_acquisition_rules())
    }

    /// Test whether a candidate relational definition is admissible under active constraints.
    /// Returns `(True, None)` if admissible or `(False, reason)` if rejected.
    #[pyo3(signature = (rule_id, source, role_slot=None, parent_rule_ids=None, *, kind="role", confidence_bp=DEFAULT_CONFIDENCE_BP))]
    fn check_relational_edit_admissible(
        &self,
        py: Python<'_>,
        rule_id: String,
        source: String,
        role_slot: Option<usize>,
        parent_rule_ids: Option<Vec<String>>,
        kind: &str,
        confidence_bp: u32,
    ) -> PyResult<(bool, Option<String>)> {
        let parsed_kind = RelationalDefinitionKind::parse(kind).map_err(xlog_err)?;
        let parents = parent_rule_ids.unwrap_or_default();
        match py.detach(|| {
            self.inner.check_relational_edit_admissible_typed(
                &rule_id,
                &source,
                role_slot,
                parents,
                parsed_kind,
                confidence_bp,
            )
        }) {
            Ok(()) => Ok((true, None)),
            Err(error) => Ok((false, Some(error.to_string()))),
        }
    }

    /// Fork and register a validated typed Datalog definition (`role`, `predicate`, `effect`,
    /// `hazard`, or `subgoal`), updating `program_id`.
    #[pyo3(signature = (rule_id, source, role_slot=None, parent_rule_ids=None, *, kind="role", confidence_bp=DEFAULT_CONFIDENCE_BP))]
    fn add_relational_definition(
        &self,
        py: Python<'_>,
        rule_id: String,
        source: String,
        role_slot: Option<usize>,
        parent_rule_ids: Option<Vec<String>>,
        kind: &str,
        confidence_bp: u32,
    ) -> PyResult<Self> {
        let parsed_kind = RelationalDefinitionKind::parse(kind).map_err(xlog_err)?;
        let parents = parent_rule_ids.unwrap_or_default();
        py.detach(|| {
            self.inner.add_relational_definition_typed(
                &rule_id,
                &source,
                role_slot,
                parents,
                parsed_kind,
                confidence_bp,
            )
        })
        .map(|inner| Self { inner })
        .map_err(xlog_err)
    }

    /// Update a relational definition's Bayesian reliability weight (`confidence_bp` in
    /// `0..=10000`) in place without recompiling the model.
    #[pyo3(signature = (rule_id, confidence_bp))]
    fn set_relational_definition_weight<'py>(
        &mut self,
        py: Python<'py>,
        rule_id: String,
        confidence_bp: u32,
    ) -> PyResult<Bound<'py, PyDict>> {
        let report = py
            .detach(|| {
                self.inner
                    .set_relational_definition_weight(&rule_id, confidence_bp)
            })
            .map_err(xlog_err)?;
        weight_report_dict(py, report)
    }

    /// Fork and register a versioned Datalog acquisition rule (`A0 -> A' -> A''`), updating `program_id`.
    #[pyo3(signature = (rule_id, source, parent_rule_ids=None, abstain_margin=0.0))]
    fn add_relational_acquisition_rule(
        &self,
        py: Python<'_>,
        rule_id: String,
        source: String,
        parent_rule_ids: Option<Vec<String>>,
        abstain_margin: f64,
    ) -> PyResult<Self> {
        let parents = parent_rule_ids.unwrap_or_default();
        py.detach(|| {
            self.inner
                .add_relational_acquisition_rule(&rule_id, &source, parents, abstain_margin)
        })
        .map(|inner| Self { inner })
        .map_err(xlog_err)
    }

    /// Evaluate an immutable relational acquisition rule (`"A0"` or registered `rule_id`) on GPU.
    #[pyo3(signature = (rule_id, candidate_facts, history_facts=None, *, editor_scores=None, disabled_definition=None))]
    fn evaluate_relational_acquisition_rule<'py>(
        &self,
        py: Python<'py>,
        rule_id: String,
        candidate_facts: &Bound<'py, PyAny>,
        history_facts: Option<&Bound<'py, PyAny>>,
        editor_scores: Option<BTreeMap<u64, f64>>,
        disabled_definition: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let parsed_candidates = parse_scene_facts(candidate_facts)?;
        let parsed_history = history_facts.map(parse_scene_facts).transpose()?;
        let eval = py
            .detach(|| {
                self.inner.evaluate_relational_acquisition_rule(
                    &rule_id,
                    &parsed_candidates,
                    parsed_history.as_ref(),
                    editor_scores.as_ref(),
                    disabled_definition.as_deref(),
                )
            })
            .map_err(xlog_err)?;
        acquisition_eval_dict(py, eval)
    }

    /// Toggle a relational definition's active flag via live GPU DRed without model recompilation.
    #[pyo3(signature = (rule_id, active))]
    fn set_relational_definition_active<'py>(
        &mut self,
        py: Python<'py>,
        rule_id: String,
        active: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let report = py
            .detach(|| {
                self.inner
                    .set_relational_definition_active(&rule_id, active)
            })
            .map_err(xlog_err)?;
        activation_report_dict(py, report)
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
    /// features (or native GPU Datalog/DRed scene facts) and either disabled roles, an explicit
    /// baseline buffer, or a retracted relational `disabled_definition`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (frames, available_actions, action, *, fired_patch_mask=None, target_patch_mask=None, role_features=None, prior_log_probs=None, action_role_features=None, baseline_action_role_features=None, scene_facts=None, cell_object_ids=None, bg_color=None, episode_state=None, disabled_definition=None, disabled_scope="all"))]
    fn attention_kl<'py>(
        &self,
        py: Python<'py>,
        frames: Frames,
        available_actions: Vec<usize>,
        action: Action,
        fired_patch_mask: Option<Vec<bool>>,
        target_patch_mask: Option<Vec<bool>>,
        role_features: Option<Vec<Vec<f32>>>,
        prior_log_probs: Option<Vec<u8>>,
        action_role_features: Option<Vec<u8>>,
        baseline_action_role_features: Option<Vec<u8>>,
        scene_facts: Option<&Bound<'_, PyAny>>,
        cell_object_ids: Option<Vec<u8>>,
        bg_color: Option<u8>,
        episode_state: Option<Vec<u8>>,
        disabled_definition: Option<String>,
        disabled_scope: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let scope = DisabledScope::parse(disabled_scope).map_err(xlog_err)?;
        let frames = history(frames)?;
        let action = parse_action(action)?;
        let parsed_scene_facts = scene_facts.map(parse_scene_facts).transpose()?;
        let action_inputs = GridWorldActionInputs {
            prior_log_probs,
            action_role_features,
            disable_role_features: false,
            scene_facts: parsed_scene_facts,
            cell_object_ids,
            bg_color,
        };
        let result = py
            .detach(|| {
                self.inner.attention_kl_with_scene(
                    frames.each_ref().map(Box::as_ref),
                    &available_actions,
                    action,
                    fired_patch_mask.as_deref(),
                    target_patch_mask.as_deref(),
                    role_features.as_deref(),
                    &action_inputs,
                    baseline_action_role_features.as_deref(),
                    episode_state.as_deref(),
                    disabled_definition.as_deref(),
                    scope,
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

impl PyNativeGridWorldModel {
    #[allow(clippy::too_many_arguments)]
    fn run_sequence_fit(
        &mut self,
        py: Python<'_>,
        chunks: Vec<Vec<Example>>,
        learning_rate: f32,
        initial_episode_states: Option<ActionBuffers>,
        changed_weight: Option<f32>,
        change_loss_scale: f32,
        value_loss_scale: f32,
        weight_decay: f32,
        enable_role_features: bool,
        trainable_only: bool,
        return_final_states: bool,
        rollout: Option<GridWorldRollout>,
    ) -> PyResult<Py<PyAny>> {
        let parsed: Vec<Vec<GridWorldExample>> = chunks
            .into_iter()
            .map(|chunk| {
                chunk
                    .into_iter()
                    .map(|example| example.into_example(py, enable_role_features))
                    .collect::<PyResult<Vec<_>>>()
            })
            .collect::<PyResult<Vec<_>>>()?;
        let outcome = py
            .detach(|| {
                let chunk_slices: Vec<&[GridWorldExample]> =
                    parsed.iter().map(Vec::as_slice).collect();
                let init_refs: Option<Vec<Option<&[u8]>>> =
                    initial_episode_states.as_ref().map(|rows| {
                        rows.iter()
                            .map(|state| state.as_deref())
                            .collect::<Vec<_>>()
                    });
                self.inner.fit_sequence_with_options(
                    &chunk_slices,
                    learning_rate,
                    GridWorldCellLoss {
                        changed_weight,
                        change_loss_scale,
                        value_loss_scale,
                    },
                    weight_decay,
                    trainable_only,
                    init_refs.as_deref(),
                    return_final_states,
                    rollout,
                )
            })
            .map_err(xlog_err)?;
        sequence_fit_result(py, outcome, return_final_states)
    }
}
