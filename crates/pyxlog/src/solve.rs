use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySequence};
use xlog_prob::exact::GpuConfig;
use xlog_solve::{GpuCdclConfig, GpuMaxSatConfig, GpuMaxSatResult, GpuMaxSatSolver, WcnfInstance};

use super::{provider_from_config, types};

#[allow(clippy::too_many_arguments)]
fn build_maxsat_config(
    memory_mb: u64,
    timeout_ms: Option<u64>,
    max_conflicts: u32,
    max_learned_clauses: u32,
    max_learned_lits: u32,
    max_proof_u32: u32,
) -> PyResult<GpuMaxSatConfig> {
    if memory_mb == 0 {
        return Err(PyValueError::new_err("memory_mb must be > 0"));
    }
    let mut cdcl = GpuCdclConfig::default();
    cdcl.max_learned_clauses = max_learned_clauses;
    cdcl.max_learned_lits = max_learned_lits;
    cdcl.max_proof_u32 = max_proof_u32;
    let config = GpuMaxSatConfig::default()
        .with_timeout_ms(timeout_ms)
        .with_max_conflicts(max_conflicts)
        .with_cdcl(cdcl);
    config.validate().map_err(types::val_err)?;
    Ok(config)
}

fn parse_structured_maxsat_instance(instance: &Bound<'_, PyDict>) -> PyResult<WcnfInstance> {
    let num_vars: Option<u32> = match instance.get_item("num_vars")? {
        Some(obj) if !obj.is_none() => Some(obj.extract::<u32>()?),
        _ => None,
    };

    let mut hard: Vec<Vec<i32>> = Vec::new();
    if let Some(hard_obj) = instance.get_item("hard")? {
        if !hard_obj.is_none() {
            let seq = hard_obj.cast::<PySequence>().map_err(|_| {
                PyValueError::new_err("instance['hard'] must be a sequence of integer clauses")
            })?;
            for idx in 0..seq.len()? {
                let item = seq.get_item(idx)?;
                let clause: Vec<i32> = item.extract()?;
                hard.push(clause);
            }
        }
    }

    let mut soft: Vec<(u64, Vec<i32>)> = Vec::new();
    if let Some(soft_obj) = instance.get_item("soft")? {
        if !soft_obj.is_none() {
            let seq = soft_obj.cast::<PySequence>().map_err(|_| {
                PyValueError::new_err(
                    "instance['soft'] must be a sequence of {'weight', 'lits'} dicts or (weight, lits) pairs",
                )
            })?;
            for idx in 0..seq.len()? {
                let item = seq.get_item(idx)?;
                if let Ok(dict) = item.cast::<PyDict>() {
                    let weight_obj = dict.get_item("weight")?.ok_or_else(|| {
                        PyValueError::new_err(format!("soft[{idx}] missing required key 'weight'"))
                    })?;
                    let lits_obj = dict.get_item("lits")?.ok_or_else(|| {
                        PyValueError::new_err(format!("soft[{idx}] missing required key 'lits'"))
                    })?;
                    let weight: u64 = weight_obj.extract()?;
                    let lits: Vec<i32> = lits_obj.extract()?;
                    soft.push((weight, lits));
                } else {
                    let (weight, lits): (u64, Vec<i32>) = item.extract().map_err(|_| {
                        PyValueError::new_err(format!(
                            "soft[{idx}] must be {{'weight': int, 'lits': list[int]}} or (weight, lits)"
                        ))
                    })?;
                    soft.push((weight, lits));
                }
            }
        }
    }

    WcnfInstance::from_dimacs_clauses(num_vars, hard, soft).map_err(types::val_err)
}

fn pack_maxsat_result(py: Python<'_>, result: GpuMaxSatResult) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("status", result.status.as_str())?;
    dict.set_item("cost", result.cost)?;
    dict.set_item("lower_bound", result.lower_bound)?;
    dict.set_item("upper_bound", result.upper_bound)?;
    dict.set_item("num_vars", result.num_vars)?;
    match result.assignment {
        Some(assign) => {
            let py_assign = PyList::new(py, assign)?;
            dict.set_item("assignment", py_assign)?;
        }
        None => {
            dict.set_item("assignment", py.None())?;
        }
    }
    dict.set_item("conflicts", result.conflicts)?;
    dict.set_item("sat_calls", result.sat_calls)?;
    dict.set_item("elapsed_ms", result.elapsed_ms)?;
    Ok(dict.into_any().unbind())
}

fn execute_gpu_maxsat(
    py: Python<'_>,
    instance: WcnfInstance,
    device: usize,
    memory_mb: u64,
    config: GpuMaxSatConfig,
) -> PyResult<Py<PyAny>> {
    let memory_bytes = memory_mb
        .checked_mul(1024 * 1024)
        .ok_or_else(|| PyValueError::new_err("memory_mb overflows byte count"))?;
    let mut gpu_cfg = GpuConfig::default();
    gpu_cfg.device_ordinal = device;
    gpu_cfg.memory_bytes = memory_bytes;

    let result = py
        .detach(move || {
            let provider = Arc::new(provider_from_config(gpu_cfg)?);
            let solver = GpuMaxSatSolver::new(provider, config);
            solver.solve(&instance)
        })
        .map_err(types::xlog_err)?;
    pack_maxsat_result(py, result)
}

/// Parse and solve a DIMACS WCNF or CNF string on GPU using `xlog-solve`.
#[pyfunction]
#[pyo3(signature = (
    source,
    *,
    device=0,
    memory_mb=1024,
    timeout_ms=None,
    max_conflicts=0,
    max_learned_clauses=65536,
    max_learned_lits=524288,
    max_proof_u32=2097152,
))]
#[allow(clippy::too_many_arguments)]
pub fn solve_wcnf(
    py: Python<'_>,
    source: &str,
    device: usize,
    memory_mb: u64,
    timeout_ms: Option<u64>,
    max_conflicts: u32,
    max_learned_clauses: u32,
    max_learned_lits: u32,
    max_proof_u32: u32,
) -> PyResult<Py<PyAny>> {
    let config = build_maxsat_config(
        memory_mb,
        timeout_ms,
        max_conflicts,
        max_learned_clauses,
        max_learned_lits,
        max_proof_u32,
    )?;
    let instance = WcnfInstance::from_dimacs_wcnf(source).map_err(types::val_err)?;
    execute_gpu_maxsat(py, instance, device, memory_mb, config)
}

/// Solve a structured weighted partial MaxSAT dictionary on GPU using `xlog-solve`.
///
/// Expected format: `{"hard": [[int, ...], ...], "soft": [{"weight": int, "lits": [int, ...]}, ...]}`
/// with optional `"num_vars": int`. Soft entries also accept `(weight, lits)` tuples.
#[pyfunction]
#[pyo3(signature = (
    instance,
    *,
    device=0,
    memory_mb=1024,
    timeout_ms=None,
    max_conflicts=0,
    max_learned_clauses=65536,
    max_learned_lits=524288,
    max_proof_u32=2097152,
))]
#[allow(clippy::too_many_arguments)]
pub fn solve_maxsat(
    py: Python<'_>,
    instance: &Bound<'_, PyDict>,
    device: usize,
    memory_mb: u64,
    timeout_ms: Option<u64>,
    max_conflicts: u32,
    max_learned_clauses: u32,
    max_learned_lits: u32,
    max_proof_u32: u32,
) -> PyResult<Py<PyAny>> {
    let config = build_maxsat_config(
        memory_mb,
        timeout_ms,
        max_conflicts,
        max_learned_clauses,
        max_learned_lits,
        max_proof_u32,
    )?;
    let parsed = parse_structured_maxsat_instance(instance)?;
    execute_gpu_maxsat(py, parsed, device, memory_mb, config)
}
