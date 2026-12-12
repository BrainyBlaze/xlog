//! Public whole-frame prediction, minibatch training and cold restoration.

use super::grid::{action as parse_action, Action};
use super::*;
use crate::ilp_exact::{extract_f64_column, extract_u64_column, LazyProvider};
use pyo3::types::{PyBool, PyBytes, PyFloat, PyInt, PyList, PyString};
use std::collections::BTreeMap;
use xlog_world_model::causal_decoder::grid_world::{
    DerivedRelationalEffect, DerivedRelationalHazard, DerivedRelationalSubgoal,
    DirectRelationalInputs, DisabledScope, GridPriorCounts, GridWorldActionInputs,
    GridWorldAttentionKl, GridWorldCellLoss, GridWorldExample, GridWorldFit, GridWorldFrame,
    GridWorldPrediction, GridWorldPrior, GridWorldReadout, GridWorldRollout, GridWorldSequenceFit,
    LanguageConstraint, NativeGridWorldModel, RelationalAcquisitionEvaluation,
    RelationalActivationReport, RelationalDefinitionKind, RelationalRouteEdge,
    RelationalRuleProvenance, RelationalValueEdge, RelationalVjpResult, RelationalWeightReport,
    SceneFacts, SceneRelationData, SpatialEdit, SpatialEditScore, SpatialPreferenceFit,
    SymbolicGridPrediction, DEFAULT_CONFIDENCE_BP,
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
            DerivedRelationalEffect::RelationalRoute {
                rule_id,
                dst_cell,
                src_cell,
                weight_bp,
                confidence_bp,
            } => {
                entry.set_item("effect_type", "relational_route")?;
                entry.set_item("rule_id", rule_id)?;
                entry.set_item("dst_cell", dst_cell)?;
                entry.set_item("src_cell", src_cell)?;
                entry.set_item("weight_bp", weight_bp)?;
                entry.set_item("confidence_bp", confidence_bp)?;
            }
            DerivedRelationalEffect::RelationalValue {
                rule_id,
                dst_cell,
                value,
                weight_bp,
                confidence_bp,
            } => {
                entry.set_item("effect_type", "relational_value")?;
                entry.set_item("rule_id", rule_id)?;
                entry.set_item("dst_cell", dst_cell)?;
                entry.set_item("value", value)?;
                entry.set_item("weight_bp", weight_bp)?;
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

fn is_scalar_py(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_instance_of::<PyInt>()
        || obj.is_instance_of::<PyFloat>()
        || obj.is_instance_of::<PyBool>()
}

fn parse_relational_edges(
    obj: &Bound<'_, PyAny>,
    provider: &mut LazyProvider<'_>,
) -> PyResult<Vec<RelationalRouteEdge>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyValueError::new_err(
            "relational_edges must be a columnar dict or sequence of (rule_slot, dst_cell, src_cell, edge_val) tuples",
        ));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let dst_obj = dict
            .get_item("dst_cell")?
            .ok_or_else(|| PyValueError::new_err("relational_edges dict requires 'dst_cell'"))?;
        let src_obj = dict
            .get_item("src_cell")?
            .ok_or_else(|| PyValueError::new_err("relational_edges dict requires 'src_cell'"))?;
        let dst = extract_u64_column(&dst_obj, provider, "relational_edges.dst_cell")?;
        let src = extract_u64_column(&src_obj, provider, "relational_edges.src_cell")?;
        let n = dst.len();
        if src.len() != n {
            return Err(PyValueError::new_err(format!(
                "relational_edges column length mismatch: dst_cell={n}, src_cell={}",
                src.len()
            )));
        }
        let slots = if let Some(slot_obj) = dict.get_item("rule_slot")? {
            let s = extract_u64_column(&slot_obj, provider, "relational_edges.rule_slot")?;
            if s.len() != n {
                return Err(PyValueError::new_err(format!(
                    "relational_edges.rule_slot length {} differs from dst_cell length {n}",
                    s.len()
                )));
            }
            s
        } else {
            vec![0u64; n]
        };
        let vals = if let Some(val_obj) = dict.get_item("edge_val")? {
            let v = extract_f64_column(&val_obj, provider, "relational_edges.edge_val")?;
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "relational_edges.edge_val length {} differs from dst_cell length {n}",
                    v.len()
                )));
            }
            v
        } else {
            vec![1.0f64; n]
        };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let rule_slot = usize::try_from(slots[i]).map_err(|_| {
                PyValueError::new_err(format!("relational_edges.rule_slot[{i}] overflows usize"))
            })?;
            let dst_cell = u32::try_from(dst[i]).map_err(|_| {
                PyValueError::new_err(format!("relational_edges.dst_cell[{i}] overflows u32"))
            })?;
            let src_cell = u32::try_from(src[i]).map_err(|_| {
                PyValueError::new_err(format!("relational_edges.src_cell[{i}] overflows u32"))
            })?;
            out.push(RelationalRouteEdge {
                rule_slot,
                dst_cell,
                src_cell,
                edge_val: vals[i] as f32,
            });
        }
        return Ok(out);
    }

    let iter = obj.try_iter().map_err(|_| {
        PyValueError::new_err(
            "relational_edges must be a columnar dict or sequence of (rule_slot, dst_cell, src_cell, edge_val) tuples",
        )
    })?;
    let mut out = Vec::new();
    for (idx, row_res) in iter.enumerate() {
        let row = row_res?;
        let items: Vec<Bound<'_, PyAny>> = row
            .try_iter()
            .map_err(|_| {
                PyValueError::new_err(format!("relational_edges[{idx}] must be a 3- or 4-tuple"))
            })?
            .collect::<PyResult<Vec<_>>>()?;
        let (rule_slot, dst_cell, src_cell, edge_val): (usize, u32, u32, f32) = match items.len() {
            3 => (
                0,
                items[0].extract()?,
                items[1].extract()?,
                items[2].extract::<f64>()? as f32,
            ),
            4 => (
                items[0].extract()?,
                items[1].extract()?,
                items[2].extract()?,
                items[3].extract::<f64>()? as f32,
            ),
            other => {
                return Err(PyValueError::new_err(format!(
                    "relational_edges[{idx}] must have 3 or 4 fields, got {other}"
                )));
            }
        };
        out.push(RelationalRouteEdge {
            rule_slot,
            dst_cell,
            src_cell,
            edge_val,
        });
    }
    Ok(out)
}

fn parse_relational_values(
    obj: &Bound<'_, PyAny>,
    provider: &mut LazyProvider<'_>,
) -> PyResult<Vec<RelationalValueEdge>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyValueError::new_err(
            "relational_values must be a columnar dict or sequence of (rule_slot, dst_cell, value, edge_val) tuples",
        ));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let dst_obj = dict
            .get_item("dst_cell")?
            .ok_or_else(|| PyValueError::new_err("relational_values dict requires 'dst_cell'"))?;
        let val_col_obj = dict
            .get_item("value")?
            .ok_or_else(|| PyValueError::new_err("relational_values dict requires 'value'"))?;
        let dst = extract_u64_column(&dst_obj, provider, "relational_values.dst_cell")?;
        let values = extract_u64_column(&val_col_obj, provider, "relational_values.value")?;
        let n = dst.len();
        if values.len() != n {
            return Err(PyValueError::new_err(format!(
                "relational_values column length mismatch: dst_cell={n}, value={}",
                values.len()
            )));
        }
        let slots = if let Some(slot_obj) = dict.get_item("rule_slot")? {
            let s = extract_u64_column(&slot_obj, provider, "relational_values.rule_slot")?;
            if s.len() != n {
                return Err(PyValueError::new_err(format!(
                    "relational_values.rule_slot length {} differs from dst_cell length {n}",
                    s.len()
                )));
            }
            s
        } else {
            vec![0u64; n]
        };
        let weights = if let Some(w_obj) = dict.get_item("edge_val")? {
            let w = extract_f64_column(&w_obj, provider, "relational_values.edge_val")?;
            if w.len() != n {
                return Err(PyValueError::new_err(format!(
                    "relational_values.edge_val length {} differs from dst_cell length {n}",
                    w.len()
                )));
            }
            w
        } else {
            vec![1.0f64; n]
        };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let rule_slot = usize::try_from(slots[i]).map_err(|_| {
                PyValueError::new_err(format!("relational_values.rule_slot[{i}] overflows usize"))
            })?;
            let dst_cell = u32::try_from(dst[i]).map_err(|_| {
                PyValueError::new_err(format!("relational_values.dst_cell[{i}] overflows u32"))
            })?;
            let value = u8::try_from(values[i]).map_err(|_| {
                PyValueError::new_err(format!("relational_values.value[{i}] overflows u8"))
            })?;
            out.push(RelationalValueEdge {
                rule_slot,
                dst_cell,
                value,
                edge_val: weights[i] as f32,
            });
        }
        return Ok(out);
    }

    let iter = obj.try_iter().map_err(|_| {
        PyValueError::new_err(
            "relational_values must be a columnar dict or sequence of (rule_slot, dst_cell, value, edge_val) tuples",
        )
    })?;
    let mut out = Vec::new();
    for (idx, row_res) in iter.enumerate() {
        let row = row_res?;
        let items: Vec<Bound<'_, PyAny>> = row
            .try_iter()
            .map_err(|_| {
                PyValueError::new_err(format!("relational_values[{idx}] must be a 3- or 4-tuple"))
            })?
            .collect::<PyResult<Vec<_>>>()?;
        let (rule_slot, dst_cell, value, edge_val): (usize, u32, u8, f32) = match items.len() {
            3 => (
                0,
                items[0].extract()?,
                items[1].extract()?,
                items[2].extract::<f64>()? as f32,
            ),
            4 => (
                items[0].extract()?,
                items[1].extract()?,
                items[2].extract()?,
                items[3].extract::<f64>()? as f32,
            ),
            other => {
                return Err(PyValueError::new_err(format!(
                    "relational_values[{idx}] must have 3 or 4 fields, got {other}"
                )));
            }
        };
        out.push(RelationalValueEdge {
            rule_slot,
            dst_cell,
            value,
            edge_val,
        });
    }
    Ok(out)
}

fn parse_rule_weights(
    obj: &Bound<'_, PyAny>,
    provider: &mut LazyProvider<'_>,
) -> PyResult<Vec<f32>> {
    let vals = extract_f64_column(obj, provider, "rule_weights")?;
    Ok(vals.into_iter().map(|v| v as f32).collect())
}

fn flatten_nested_f32(obj: &Bound<'_, PyAny>, out: &mut Vec<f32>) -> PyResult<()> {
    if obj.is_instance_of::<PyBool>()
        || obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
    {
        return Err(PyValueError::new_err(
            "attention_rule_weights elements must be finite floating-point numbers",
        ));
    }
    if obj.is_instance_of::<PyInt>() || obj.is_instance_of::<PyFloat>() {
        let v: f64 = obj.extract()?;
        out.push(v as f32);
        return Ok(());
    }
    let iter = obj.try_iter().map_err(|_| {
        PyValueError::new_err(
            "attention_rule_weights must be a 1D/2D/3D float tensor or nested sequence",
        )
    })?;
    for item in iter {
        flatten_nested_f32(&item?, out)?;
    }
    Ok(())
}

fn parse_attention_rule_weights(
    obj: &Bound<'_, PyAny>,
    provider: &mut LazyProvider<'_>,
) -> PyResult<Vec<f32>> {
    if obj.hasattr("__dlpack__")? {
        let flat_obj = if obj.hasattr("ndim")? {
            let ndim: usize = obj.getattr("ndim")?.extract()?;
            if ndim > 1 && obj.hasattr("reshape")? {
                obj.call_method1("reshape", (-1i64,))?
            } else {
                obj.clone()
            }
        } else {
            obj.clone()
        };
        let vals = extract_f64_column(&flat_obj, provider, "attention_rule_weights")?;
        return Ok(vals.into_iter().map(|v| v as f32).collect());
    }
    let mut out = Vec::new();
    flatten_nested_f32(obj, &mut out)?;
    Ok(out)
}

fn is_single_coo_tuple_list(items: &[Bound<'_, PyAny>]) -> PyResult<bool> {
    let Some(first) = items.first() else {
        return Ok(true);
    };
    if first.is_none() || first.is_instance_of::<PyDict>() {
        return Ok(false);
    }
    if let Ok(mut sub) = first.try_iter() {
        if let Some(first_cell) = sub.next() {
            return Ok(is_scalar_py(&first_cell?));
        }
    }
    Ok(false)
}

fn parse_batch_relational_edges(
    obj: Option<&Bound<'_, PyAny>>,
    count: usize,
    provider: &mut LazyProvider<'_>,
) -> PyResult<(
    Option<Vec<RelationalRouteEdge>>,
    Vec<Option<Vec<RelationalRouteEdge>>>,
)> {
    let Some(obj) = obj else {
        return Ok((None, vec![None; count]));
    };
    if obj.is_instance_of::<PyDict>() {
        return Ok((
            Some(parse_relational_edges(obj, provider)?),
            vec![None; count],
        ));
    }
    let items: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| {
            PyValueError::new_err(
                "relational_edges must be a dict, sequence of edge tuples, or per-action sequence",
            )
        })?
        .collect::<PyResult<Vec<_>>>()?;
    if items.is_empty() {
        return Ok((Some(Vec::new()), vec![None; count]));
    }
    if is_single_coo_tuple_list(&items)? {
        return Ok((
            Some(parse_relational_edges(obj, provider)?),
            vec![None; count],
        ));
    }
    if items.len() != count {
        return Err(PyValueError::new_err(
            "supply either shared relational_edges or one entry per action in menu order",
        ));
    }
    let mut per_action = Vec::with_capacity(count);
    for item in items {
        if item.is_none() {
            per_action.push(None);
        } else {
            per_action.push(Some(parse_relational_edges(&item, provider)?));
        }
    }
    Ok((None, per_action))
}

fn parse_batch_relational_values(
    obj: Option<&Bound<'_, PyAny>>,
    count: usize,
    provider: &mut LazyProvider<'_>,
) -> PyResult<(
    Option<Vec<RelationalValueEdge>>,
    Vec<Option<Vec<RelationalValueEdge>>>,
)> {
    let Some(obj) = obj else {
        return Ok((None, vec![None; count]));
    };
    if obj.is_instance_of::<PyDict>() {
        return Ok((
            Some(parse_relational_values(obj, provider)?),
            vec![None; count],
        ));
    }
    let items: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| {
            PyValueError::new_err(
                "relational_values must be a dict, sequence of value tuples, or per-action sequence",
            )
        })?
        .collect::<PyResult<Vec<_>>>()?;
    if items.is_empty() {
        return Ok((Some(Vec::new()), vec![None; count]));
    }
    if is_single_coo_tuple_list(&items)? {
        return Ok((
            Some(parse_relational_values(obj, provider)?),
            vec![None; count],
        ));
    }
    if items.len() != count {
        return Err(PyValueError::new_err(
            "supply either shared relational_values or one entry per action in menu order",
        ));
    }
    let mut per_action = Vec::with_capacity(count);
    for item in items {
        if item.is_none() {
            per_action.push(None);
        } else {
            per_action.push(Some(parse_relational_values(&item, provider)?));
        }
    }
    Ok((None, per_action))
}

fn parse_batch_rule_weights(
    obj: Option<&Bound<'_, PyAny>>,
    count: usize,
    provider: &mut LazyProvider<'_>,
) -> PyResult<(Option<Vec<f32>>, Vec<Option<Vec<f32>>>)> {
    let Some(obj) = obj else {
        return Ok((None, vec![None; count]));
    };
    if obj.hasattr("__dlpack__")? {
        return Ok((Some(parse_rule_weights(obj, provider)?), vec![None; count]));
    }
    let items: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| {
            PyValueError::new_err(
                "rule_weights must be a 1D float sequence/DLPack tensor or per-action sequence",
            )
        })?
        .collect::<PyResult<Vec<_>>>()?;
    if items.is_empty() {
        return Ok((Some(Vec::new()), vec![None; count]));
    }
    if is_scalar_py(&items[0]) {
        return Ok((Some(parse_rule_weights(obj, provider)?), vec![None; count]));
    }
    if items.len() != count {
        return Err(PyValueError::new_err(
            "supply either shared rule_weights or one entry per action in menu order",
        ));
    }
    let mut per_action = Vec::with_capacity(count);
    for item in items {
        if item.is_none() {
            per_action.push(None);
        } else {
            per_action.push(Some(parse_rule_weights(&item, provider)?));
        }
    }
    Ok((None, per_action))
}

fn export_f32_grad_field(
    py: Python<'_>,
    model: &NativeGridWorldModel,
    values: Vec<f32>,
    return_dlpack: bool,
) -> PyResult<Py<PyAny>> {
    if return_dlpack && !values.is_empty() {
        let managed = model.export_f32_row_dlpack(&values).map_err(xlog_err)?;
        let capsule = crate::dlpack_capsule_from_tensor(py, managed)?;
        return Ok(capsule.into_any());
    }
    Ok(values.into_pyobject(py)?.into_any().unbind())
}

fn relational_vjp_dict<'py>(
    py: Python<'py>,
    model: &NativeGridWorldModel,
    res: RelationalVjpResult,
    return_dlpack_grads: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("loss", res.loss)?;
    out.set_item(
        "grad_rule_weights",
        export_f32_grad_field(py, model, res.grad_rule_weights, return_dlpack_grads)?,
    )?;
    out.set_item(
        "grad_edge_weights",
        export_f32_grad_field(py, model, res.grad_edge_weights, return_dlpack_grads)?,
    )?;
    out.set_item(
        "grad_value_weights",
        export_f32_grad_field(py, model, res.grad_value_weights, return_dlpack_grads)?,
    )?;
    out.set_item(
        "psym_grad_rule_weights",
        export_f32_grad_field(py, model, res.psym_grad_rule_weights, return_dlpack_grads)?,
    )?;
    out.set_item(
        "attn_grad_rule_weights",
        export_f32_grad_field(py, model, res.attn_grad_rule_weights, return_dlpack_grads)?,
    )?;
    let [p_dim, h_dim, r_dim] = res.attention_rule_weights_shape;
    let attn_per_pass_field =
        if return_dlpack_grads && !res.grad_attention_rule_weights.is_empty() && r_dim > 0 {
            let managed = model
                .export_f32_matrix_dlpack(p_dim * h_dim, r_dim, &res.grad_attention_rule_weights)
                .map_err(xlog_err)?;
            crate::dlpack_capsule_from_tensor(py, managed)?.into_any()
        } else {
            res.grad_attention_rule_weights
                .into_pyobject(py)?
                .into_any()
                .unbind()
        };
    out.set_item("grad_attention_rule_weights", attn_per_pass_field)?;
    out.set_item("attention_rule_weights_shape", [p_dim, h_dim, r_dim])?;
    out.set_item(
        "psym_grad_edge_weights",
        export_f32_grad_field(py, model, res.psym_grad_edge_weights, return_dlpack_grads)?,
    )?;
    out.set_item(
        "attn_grad_edge_weights",
        export_f32_grad_field(py, model, res.attn_grad_edge_weights, return_dlpack_grads)?,
    )?;
    Ok(out)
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
                if let Ok(tup) = entry.cast::<pyo3::types::PyTuple>() {
                    let mut row = Vec::with_capacity(tup.len());
                    for cell in tup.iter() {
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
                    return Ok(row);
                }
                if let Ok(list) = entry.cast::<pyo3::types::PyList>() {
                    let mut row = Vec::with_capacity(list.len());
                    for cell in list.iter() {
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
                    return Ok(row);
                }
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
            let mut rows = Vec::with_capacity(v.len().unwrap_or(1).max(1));
            rows.push(parse_row(&first)?);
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
    relational_edges: Option<Py<PyAny>>,
    #[pyo3(default)]
    relational_values: Option<Py<PyAny>>,
    #[pyo3(default)]
    rule_weights: Option<Py<PyAny>>,
    #[pyo3(default)]
    attention_rule_weights: Option<Py<PyAny>>,
}

impl Example {
    fn into_example(
        self,
        py: Python<'_>,
        enable_role_features: bool,
        device: usize,
    ) -> PyResult<GridWorldExample> {
        let mut provider = LazyProvider::Owned(None, device);
        let scene_facts = self
            .scene_facts
            .as_ref()
            .map(|obj| parse_scene_facts(obj.bind(py)))
            .transpose()?;
        let relational_edges = self
            .relational_edges
            .as_ref()
            .map(|obj| parse_relational_edges(obj.bind(py), &mut provider))
            .transpose()?;
        let relational_values = self
            .relational_values
            .as_ref()
            .map(|obj| parse_relational_values(obj.bind(py), &mut provider))
            .transpose()?;
        let rule_weights = self
            .rule_weights
            .as_ref()
            .map(|obj| parse_rule_weights(obj.bind(py), &mut provider))
            .transpose()?;
        let attention_rule_weights = self
            .attention_rule_weights
            .as_ref()
            .map(|obj| parse_attention_rule_weights(obj.bind(py), &mut provider))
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
                relational_edges,
                relational_values,
                rule_weights,
                attention_rule_weights,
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
    #[pyo3(signature = (*, device, seed, loops, prior_counts=None, symmetric_prior=false, local_residual=false, neighbor_copy=false, supervised_local=false, shared_cell_head=false, action_role_width=0, symbolic_attention_modulation=false, relational_attention_bias=false, tie_relational_attention_weights=false, zero_init_residual_head=true, insertion_depth=None, spatial_rope_2d=false, episode_state_slots=0, spatial_episode_state=false, gated_episode_memory=false, signed_value_head=false, memory_budget_bytes=8_589_934_592))]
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
        relational_attention_bias: bool,
        tie_relational_attention_weights: bool,
        zero_init_residual_head: bool,
        insertion_depth: Option<usize>,
        spatial_rope_2d: bool,
        episode_state_slots: usize,
        spatial_episode_state: bool,
        gated_episode_memory: bool,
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
                    relational_attention_bias,
                    tie_relational_attention_weights,
                    zero_init_residual_head,
                    insertion_depth,
                    spatial_rope_2d,
                    episode_state_slots,
                    spatial_episode_state,
                    gated_episode_memory,
                    signed_value_head,
                },
                supervised_local,
            )
        })
        .map(|inner| Self { inner })
        .map_err(xlog_err)
    }

    /// Number of attention heads per refinement pass (`width / 64`).
    #[getter]
    fn attention_heads(&self) -> usize {
        self.inner.attention_heads()
    }

    /// Number of refinement attention passes (`DEPTHS = 4`).
    #[getter]
    fn refinement_depths(&self) -> usize {
        self.inner.refinement_depths()
    }

    /// Predict all cells for each action in menu order after one shared history encoding.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (frames, available_actions, actions, *, role_features=None, prior_log_probs=None, action_role_features=None, scene_facts=None, relational_edges=None, relational_values=None, rule_weights=None, attention_rule_weights=None, enable_role_features=true, episode_state=None, disabled_definition=None, disabled_scope="all"))]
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
        relational_edges: Option<&Bound<'_, PyAny>>,
        relational_values: Option<&Bound<'_, PyAny>>,
        rule_weights: Option<&Bound<'_, PyAny>>,
        attention_rule_weights: Option<&Bound<'_, PyAny>>,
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
        let mut provider = LazyProvider::Owned(None, self.inner.device());
        let (shared_edges, per_action_edges) =
            parse_batch_relational_edges(relational_edges, actions.len(), &mut provider)?;
        let (shared_values, per_action_values) =
            parse_batch_relational_values(relational_values, actions.len(), &mut provider)?;
        let (shared_weights, per_action_weights) =
            parse_batch_rule_weights(rule_weights, actions.len(), &mut provider)?;
        let shared_attn_weights = attention_rule_weights
            .map(|obj| parse_attention_rule_weights(obj, &mut provider))
            .transpose()?;
        let inputs = menu_buffers(prior_log_probs, actions.len())?
            .into_iter()
            .zip(menu_buffers(action_role_features, actions.len())?)
            .zip(per_action_scene_facts)
            .zip(per_action_edges)
            .zip(per_action_values)
            .zip(per_action_weights)
            .map(
                |(
                    ((((prior_log_probs, action_role_features), scene_facts), edges), values),
                    weights,
                )| {
                    GridWorldActionInputs {
                        prior_log_probs,
                        action_role_features,
                        disable_role_features: !enable_role_features,
                        scene_facts,
                        relational_edges: edges.or_else(|| shared_edges.clone()),
                        relational_values: values.or_else(|| shared_values.clone()),
                        rule_weights: weights.or_else(|| shared_weights.clone()),
                        attention_rule_weights: shared_attn_weights.clone(),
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
    #[pyo3(signature = (frames, available_actions, action, *, role_features=None, prior_log_probs=None, action_role_features=None, scene_facts=None, relational_edges=None, relational_values=None, rule_weights=None, attention_rule_weights=None, enable_role_features=true, episode_state=None, disabled_definition=None, disabled_scope="all"))]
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
        relational_edges: Option<&Bound<'_, PyAny>>,
        relational_values: Option<&Bound<'_, PyAny>>,
        rule_weights: Option<&Bound<'_, PyAny>>,
        attention_rule_weights: Option<&Bound<'_, PyAny>>,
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
        let mut provider = LazyProvider::Owned(None, self.inner.device());
        let parsed_edges = relational_edges
            .map(|obj| parse_relational_edges(obj, &mut provider))
            .transpose()?;
        let parsed_values = relational_values
            .map(|obj| parse_relational_values(obj, &mut provider))
            .transpose()?;
        let parsed_weights = rule_weights
            .map(|obj| parse_rule_weights(obj, &mut provider))
            .transpose()?;
        let parsed_attn_weights = attention_rule_weights
            .map(|obj| parse_attention_rule_weights(obj, &mut provider))
            .transpose()?;
        let inputs = vec![GridWorldActionInputs {
            prior_log_probs,
            action_role_features,
            disable_role_features: !enable_role_features,
            scene_facts: None,
            relational_edges: parsed_edges,
            relational_values: parsed_values,
            rule_weights: parsed_weights,
            attention_rule_weights: parsed_attn_weights,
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

    /// Execute only GPU Datalog/DRed + smooth relational prior synthesis across a menu
    /// of candidate actions from one state, skipping the neural transformer pass.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (frames, available_actions, actions, *, scene_facts=None, relational_edges=None, relational_values=None, rule_weights=None, disabled_definition=None, return_log_probs=false, collect_provenance=false))]
    fn predict_symbolic_batch<'py>(
        &self,
        py: Python<'py>,
        frames: Frames,
        available_actions: Vec<usize>,
        actions: Vec<Action>,
        scene_facts: Option<&Bound<'_, PyAny>>,
        relational_edges: Option<&Bound<'_, PyAny>>,
        relational_values: Option<&Bound<'_, PyAny>>,
        rule_weights: Option<&Bound<'_, PyAny>>,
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
        let mut provider = LazyProvider::Owned(None, self.inner.device());
        let (shared_edges, per_action_edges) =
            parse_batch_relational_edges(relational_edges, actions.len(), &mut provider)?;
        let (shared_values, per_action_values) =
            parse_batch_relational_values(relational_values, actions.len(), &mut provider)?;
        let (shared_weights, per_action_weights) =
            parse_batch_rule_weights(rule_weights, actions.len(), &mut provider)?;
        let per_action_direct: Vec<Option<DirectRelationalInputs>> = per_action_edges
            .into_iter()
            .zip(per_action_values)
            .zip(per_action_weights)
            .map(|((edges, values), weights)| {
                let r = edges.or_else(|| shared_edges.clone());
                let v = values.or_else(|| shared_values.clone());
                let w = weights.or_else(|| shared_weights.clone());
                if r.is_some() || v.is_some() || w.is_some() {
                    Some(DirectRelationalInputs {
                        route_edges: r.unwrap_or_default(),
                        value_edges: v.unwrap_or_default(),
                        rule_weights: w,
                        attention_rule_weights: None,
                    })
                } else {
                    None
                }
            })
            .collect();
        let has_per_action_scene = per_action_scene_facts.iter().any(Option::is_some);
        let has_per_action_direct = per_action_direct.iter().any(Option::is_some);
        let results = py
            .detach(|| {
                self.inner.predict_symbolic_batch(
                    frames.each_ref().map(Box::as_ref),
                    &available_actions,
                    &actions,
                    shared_scene_facts.as_ref(),
                    has_per_action_scene.then_some(per_action_scene_facts.as_slice()),
                    has_per_action_direct.then_some(per_action_direct.as_slice()),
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

    /// Evaluate exact non-mutating reverse-mode gradients (`∂L/∂w_r`, `∂L/∂w_{head,r}^{(t)}`,
    /// `∂L/∂edge_val`, `∂L/∂val_weight`) across `P_sym` and CSR structural attention bias on one transition.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (frames, available_actions, action, next_frame, progress=None, *, value_target=None, q_target=None, role_features=None, changed_weight=None, change_loss_scale=1.0, color_loss_scale=1.0, value_loss_scale=1.0, prior_log_probs=None, action_role_features=None, scene_facts=None, relational_edges=None, relational_values=None, rule_weights=None, attention_rule_weights=None, enable_role_features=true, episode_state=None, return_dlpack_grads=false))]
    fn relational_vjp<'py>(
        &self,
        py: Python<'py>,
        frames: Frames,
        available_actions: Vec<usize>,
        action: Action,
        next_frame: Vec<u8>,
        progress: Option<f32>,
        value_target: Option<f32>,
        q_target: Option<f32>,
        role_features: Option<Vec<Vec<f32>>>,
        changed_weight: Option<f32>,
        change_loss_scale: f32,
        color_loss_scale: f32,
        value_loss_scale: f32,
        prior_log_probs: Option<Vec<u8>>,
        action_role_features: Option<Vec<u8>>,
        scene_facts: Option<Py<PyAny>>,
        relational_edges: Option<Py<PyAny>>,
        relational_values: Option<Py<PyAny>>,
        rule_weights: Option<Py<PyAny>>,
        attention_rule_weights: Option<Py<PyAny>>,
        enable_role_features: bool,
        episode_state: Option<Vec<u8>>,
        return_dlpack_grads: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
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
            relational_edges,
            relational_values,
            rule_weights,
            attention_rule_weights,
        }
        .into_example(py, enable_role_features, self.inner.device())?;
        let res = py
            .detach(|| {
                self.inner.relational_vjp(
                    &example,
                    GridWorldCellLoss {
                        changed_weight,
                        change_loss_scale,
                        color_loss_scale,
                        value_loss_scale,
                    },
                    episode_state.as_deref(),
                )
            })
            .map_err(xlog_err)?;
        relational_vjp_dict(py, &self.inner, res, return_dlpack_grads)
    }

    /// Fit played transitions with one AdamW update. NLL is absent for unobserved cell groups.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (examples, *, learning_rate, changed_weight=None, change_loss_scale=1.0, color_loss_scale=1.0, value_loss_scale=1.0, weight_decay=0.01, enable_role_features=true, trainable_only=false, return_relational_grads=false, return_dlpack_grads=false))]
    fn fit_batch(
        &mut self,
        py: Python<'_>,
        examples: Vec<Example>,
        learning_rate: f32,
        changed_weight: Option<f32>,
        change_loss_scale: f32,
        color_loss_scale: f32,
        value_loss_scale: f32,
        weight_decay: f32,
        enable_role_features: bool,
        trainable_only: bool,
        return_relational_grads: bool,
        return_dlpack_grads: bool,
    ) -> PyResult<Py<PyAny>> {
        let device = self.inner.device();
        let examples = examples
            .into_iter()
            .map(|example| example.into_example(py, enable_role_features, device))
            .collect::<PyResult<Vec<_>>>()?;
        let loss_cfg = GridWorldCellLoss {
            changed_weight,
            change_loss_scale,
            color_loss_scale,
            value_loss_scale,
        };
        if !return_relational_grads {
            let fit = py
                .detach(|| {
                    self.inner.fit_batch_with_scope(
                        &examples,
                        learning_rate,
                        loss_cfg,
                        weight_decay,
                        trainable_only,
                    )
                })
                .map_err(xlog_err)?;
            return Ok(fit_metrics(fit).into_pyobject(py)?.into_any().unbind());
        }
        let (fit, grads) = py
            .detach(|| {
                self.inner.fit_batch_with_relational_grads(
                    &examples,
                    learning_rate,
                    loss_cfg,
                    weight_decay,
                    trainable_only,
                )
            })
            .map_err(xlog_err)?;
        let grad_list = PyList::empty(py);
        for g in grads {
            grad_list.append(relational_vjp_dict(
                py,
                &self.inner,
                g,
                return_dlpack_grads,
            )?)?;
        }
        Ok((fit_metrics(fit), grad_list)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }

    /// Fit sequential episode chunks (1..=32 steps each) with exact checkpointed truncated-BPTT
    /// through carried episode state when `episode_state_slots > 0`, optionally seeded with
    /// detached `initial_episode_states` and returning `(metrics, final_episode_states)` when
    /// `return_final_states=True`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (chunks, *, learning_rate, initial_episode_states=None, changed_weight=None, change_loss_scale=1.0, color_loss_scale=1.0, value_loss_scale=1.0, weight_decay=0.01, enable_role_features=true, trainable_only=false, return_final_states=false))]
    fn fit_sequence(
        &mut self,
        py: Python<'_>,
        chunks: Vec<Vec<Example>>,
        learning_rate: f32,
        initial_episode_states: Option<ActionBuffers>,
        changed_weight: Option<f32>,
        change_loss_scale: f32,
        color_loss_scale: f32,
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
            color_loss_scale,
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
    #[pyo3(signature = (sequences, *, learning_rate, rollout_horizon=4, scheduled_sampling_prob=1.0, seed=0, initial_episode_states=None, changed_weight=None, change_loss_scale=1.0, color_loss_scale=1.0, value_loss_scale=1.0, weight_decay=0.01, enable_role_features=true, trainable_only=false, return_final_states=false))]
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
        color_loss_scale: f32,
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
            color_loss_scale,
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
    #[pyo3(signature = (frames, available_actions, action, next_frame, progress, *, learning_rate, value_target=None, q_target=None, role_features=None, changed_weight=None, change_loss_scale=1.0, color_loss_scale=1.0, value_loss_scale=1.0, weight_decay=0.01, prior_log_probs=None, action_role_features=None, scene_facts=None, relational_edges=None, relational_values=None, rule_weights=None, attention_rule_weights=None, enable_role_features=true, trainable_only=false, return_relational_grads=false, return_dlpack_grads=false))]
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
        color_loss_scale: f32,
        value_loss_scale: f32,
        weight_decay: f32,
        prior_log_probs: Option<Vec<u8>>,
        action_role_features: Option<Vec<u8>>,
        scene_facts: Option<Py<PyAny>>,
        relational_edges: Option<Py<PyAny>>,
        relational_values: Option<Py<PyAny>>,
        rule_weights: Option<Py<PyAny>>,
        attention_rule_weights: Option<Py<PyAny>>,
        enable_role_features: bool,
        trainable_only: bool,
        return_relational_grads: bool,
        return_dlpack_grads: bool,
    ) -> PyResult<Py<PyAny>> {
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
            relational_edges,
            relational_values,
            rule_weights,
            attention_rule_weights,
        };
        let out = self.fit_batch(
            py,
            vec![example],
            learning_rate,
            changed_weight,
            change_loss_scale,
            color_loss_scale,
            value_loss_scale,
            weight_decay,
            enable_role_features,
            trainable_only,
            return_relational_grads,
            return_dlpack_grads,
        )?;
        if return_relational_grads {
            let (metrics, grads): (FitMetrics, Bound<'_, PyList>) = out.extract(py)?;
            let first = grads.get_item(0)?;
            return Ok((metrics, first).into_pyobject(py)?.into_any().unbind());
        }
        Ok(out)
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
    /// features / sparse relational inputs (or native GPU Datalog/DRed scene facts) and
    /// either disabled roles, an explicit baseline buffer, or a retracted relational
    /// `disabled_definition`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (frames, available_actions, action, *, fired_patch_mask=None, target_patch_mask=None, role_features=None, prior_log_probs=None, action_role_features=None, baseline_action_role_features=None, scene_facts=None, relational_edges=None, relational_values=None, rule_weights=None, attention_rule_weights=None, episode_state=None, disabled_definition=None, disabled_scope="all"))]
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
        relational_edges: Option<&Bound<'_, PyAny>>,
        relational_values: Option<&Bound<'_, PyAny>>,
        rule_weights: Option<&Bound<'_, PyAny>>,
        attention_rule_weights: Option<&Bound<'_, PyAny>>,
        episode_state: Option<Vec<u8>>,
        disabled_definition: Option<String>,
        disabled_scope: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let scope = DisabledScope::parse(disabled_scope).map_err(xlog_err)?;
        let frames = history(frames)?;
        let action = parse_action(action)?;
        let parsed_scene_facts = scene_facts.map(parse_scene_facts).transpose()?;
        let mut provider = LazyProvider::Owned(None, self.inner.device());
        let parsed_edges = relational_edges
            .map(|obj| parse_relational_edges(obj, &mut provider))
            .transpose()?;
        let parsed_values = relational_values
            .map(|obj| parse_relational_values(obj, &mut provider))
            .transpose()?;
        let parsed_weights = rule_weights
            .map(|obj| parse_rule_weights(obj, &mut provider))
            .transpose()?;
        let parsed_attn_weights = attention_rule_weights
            .map(|obj| parse_attention_rule_weights(obj, &mut provider))
            .transpose()?;
        let action_inputs = GridWorldActionInputs {
            prior_log_probs,
            action_role_features,
            disable_role_features: false,
            scene_facts: parsed_scene_facts,
            relational_edges: parsed_edges,
            relational_values: parsed_values,
            rule_weights: parsed_weights,
            attention_rule_weights: parsed_attn_weights,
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
        color_loss_scale: f32,
        value_loss_scale: f32,
        weight_decay: f32,
        enable_role_features: bool,
        trainable_only: bool,
        return_final_states: bool,
        rollout: Option<GridWorldRollout>,
    ) -> PyResult<Py<PyAny>> {
        let device = self.inner.device();
        let parsed: Vec<Vec<GridWorldExample>> = chunks
            .into_iter()
            .map(|chunk| {
                chunk
                    .into_iter()
                    .map(|example| example.into_example(py, enable_role_features, device))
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
                        color_loss_scale,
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
