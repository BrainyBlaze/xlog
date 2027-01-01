use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySequence};
use xlog_core::{ScalarType, Schema};
use xlog_cuda::{CudaBuffer, CudaKernelProvider};
use xlog_prob::exact::GpuConfig;
use xlog_solve::{
    GpuCdclAssumptionOutcome, GpuCdclConfig, GpuCdclSolver, GpuCdclWorkspace, GpuCnf, GpuDeviceMus,
    GpuMaxSatConfig, GpuMaxSatResult, GpuMaxSatSolver, GpuMusOutcome, Literal, SolveInstance,
    WcnfInstance,
};

use super::{
    dlpack_input_for_stream, gpu_config,
    logic::{device_columns, DeviceColumn},
    provider_from_config, types, ProviderSource,
};

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GpuSatSession>()?;
    m.add_class::<GpuMusBatch>()?;
    m.add_class::<DeviceMusResult>()?;
    m.add_function(wrap_pyfunction!(solve_wcnf, m)?)?;
    m.add_function(wrap_pyfunction!(solve_maxsat, m)?)
}

/// A fixed CNF and reusable GPU workspace for successive assumption sets.
///
/// Use signed, one-based DIMACS literals, without zero terminators. Supply
/// num_vars when variables occur only in assumptions. Each method replaces
/// the entire assumption list and leaves the original clauses unchanged.
#[pyclass(module = "pyxlog._native")]
pub(super) struct GpuSatSession {
    provider: Arc<CudaKernelProvider>,
    solver: GpuCdclSolver,
    cnf: Arc<GpuCnf>,
    workspace: GpuCdclWorkspace,
    num_vars: u32,
}

impl GpuSatSession {
    pub(super) fn from_clauses(
        py: Python<'_>,
        clauses: Vec<Vec<i32>>,
        num_vars: Option<u32>,
        source: ProviderSource,
    ) -> PyResult<Self> {
        let parsed =
            WcnfInstance::from_dimacs_clauses(num_vars, clauses, vec![]).map_err(types::val_err)?;
        let num_vars = parsed.num_vars;
        if num_vars == 0 || num_vars > i32::MAX as u32 {
            return Err(PyValueError::new_err(
                "num_vars must be a positive DIMACS variable count",
            ));
        }
        let instance = SolveInstance::new(num_vars, parsed.hard_clauses);
        py.detach(move || -> xlog_core::Result<Self> {
            let provider = source.acquire()?;
            let cnf = GpuCnf::from_host(&instance, &provider)?;
            let solver = GpuCdclSolver::new(provider.clone(), GpuCdclConfig::default());
            let workspace = solver.new_workspace(cnf.var_cap, cnf.clause_cap)?;
            Ok(Self {
                provider,
                solver,
                cnf: Arc::new(cnf),
                workspace,
                num_vars,
            })
        })
        .map_err(types::xlog_err)
    }
}

#[pymethods]
impl GpuSatSession {
    #[new]
    #[pyo3(signature = (clauses, *, num_vars=None, device=0, memory_mb=1024))]
    fn new(
        py: Python<'_>,
        clauses: Vec<Vec<i32>>,
        num_vars: Option<u32>,
        device: usize,
        memory_mb: u64,
    ) -> PyResult<Self> {
        let source = ProviderSource::New(gpu_config(device, memory_mb)?);
        Self::from_clauses(py, clauses, num_vars, source)
    }

    /// Return a satisfying assignment, an unsatisfiable core, or an undecided result.
    /// A zero conflict limit means unlimited search. A raw core may be reducible.
    #[pyo3(signature = (assumptions, *, max_conflicts=0))]
    fn solve_assumptions(
        &mut self,
        py: Python<'_>,
        assumptions: Vec<i32>,
        max_conflicts: u32,
    ) -> PyResult<Py<PyDict>> {
        let literals = assumption_literals(assumptions, self.num_vars)?;
        let outcome = py
            .detach(|| {
                self.solver.solve_assumptions_ws(
                    &mut self.workspace,
                    &self.cnf,
                    self.num_vars,
                    &literals,
                    max_conflicts,
                )
            })
            .map_err(types::xlog_err)?;
        let (status, assignment, core, conflicts) = match outcome {
            GpuCdclAssumptionOutcome::Sat {
                assignment,
                conflicts,
            } => ("sat", Some(assignment), None, conflicts),
            GpuCdclAssumptionOutcome::Unsat { core, conflicts } => {
                ("unsat", None, Some(core), conflicts)
            }
            GpuCdclAssumptionOutcome::BudgetExhausted { conflicts } => {
                ("budget_exhausted", None, None, conflicts)
            }
        };
        pack_assumption_result(py, status, assignment, core, u64::from(conflicts))
    }

    /// Minimize the unsatisfiable assumptions by inclusion under one conflict budget.
    ///
    /// A minimal core can be empty when the base CNF is unsatisfiable.
    /// A trimmed core is proven unsatisfiable with minimality still undecided.
    #[pyo3(signature = (assumptions, *, max_conflicts=0))]
    fn extract_mus(
        &mut self,
        py: Python<'_>,
        assumptions: Vec<i32>,
        max_conflicts: u32,
    ) -> PyResult<Py<PyDict>> {
        let literals = assumption_literals(assumptions, self.num_vars)?;
        let outcome = py
            .detach(|| {
                self.solver.extract_mus_ws(
                    &mut self.workspace,
                    &self.cnf,
                    self.num_vars,
                    &literals,
                    max_conflicts,
                )
            })
            .map_err(types::xlog_err)?;
        let (status, assignment, core, conflicts) = match outcome {
            GpuMusOutcome::Sat {
                assignment,
                conflicts,
            } => ("sat", Some(assignment), None, conflicts),
            GpuMusOutcome::Minimal { core, conflicts } => ("minimal", None, Some(core), conflicts),
            GpuMusOutcome::TrimmedWithinBudget { core, conflicts } => {
                ("trimmed_within_budget", None, Some(core), conflicts)
            }
            GpuMusOutcome::BudgetExhausted { conflicts } => {
                ("budget_exhausted", None, None, conflicts)
            }
        };
        pack_assumption_result(py, status, assignment, core, conflicts)
    }

    /// Minimize a signed int32 CUDA vector of DIMACS assumptions.
    /// A native column from this provider uses its current device count.
    /// Other DLPack inputs use the whole vector. Read DeviceMusResult.status
    /// for the outcome. A zero conflict limit means unlimited search.
    #[pyo3(signature = (assumptions, *, max_conflicts=0))]
    fn extract_mus_device(
        &mut self,
        py: Python<'_>,
        assumptions: &Bound<'_, PyAny>,
        max_conflicts: u32,
    ) -> PyResult<DeviceMusResult> {
        let input = solver_input(&self.provider, assumptions)?;
        let result = py
            .detach(|| {
                self.solver.extract_mus_device_ws(
                    &mut self.workspace,
                    &self.cnf,
                    &input,
                    max_conflicts,
                )
            })
            .map_err(types::xlog_err)?;
        DeviceMusResult::wrap(py, &self.provider, result, input, None)
    }

    /// Cumulative provider counters shared with the owning context, including CNF upload.
    fn host_transfer_stats(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        super::provider_transfer_stats(py, &self.provider)
    }
}

/// Independent searches over immutable CNFs from a shared CUDA provider.
///
/// Pass one GpuSatSession per row. Repeat a session to test different
/// hypotheses on the same formula. The batch owns its search workspace
/// and retains its formulas independently of the original sessions.
#[pyclass(module = "pyxlog._native")]
struct GpuMusBatch {
    provider: Arc<CudaKernelProvider>,
    batch: xlog_solve::GpuMusBatch,
}

#[pymethods]
impl GpuMusBatch {
    #[new]
    #[pyo3(signature = (sessions, *, capacity))]
    fn new(py: Python<'_>, sessions: Vec<Py<GpuSatSession>>, capacity: u32) -> PyResult<Self> {
        let first = sessions
            .first()
            .ok_or_else(|| PyValueError::new_err("Expected at least one SAT session"))?
            .try_borrow(py)?;
        let formulas = sessions
            .iter()
            .map(|session| session.try_borrow(py).map(|s| s.cnf.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        let solver = &first.solver;
        let batch = py
            .detach(|| solver.prepare_mus_batch(&formulas, capacity))
            .map_err(types::xlog_err)?;
        Ok(Self {
            provider: first.provider.clone(),
            batch,
        })
    }

    /// Submit flat int32 rows and one uint32 prefix length per row.
    /// Each row has capacity entries and its own conflict budget. A zero
    /// budget is unlimited. Check each status before consuming its core.
    #[pyo3(signature = (literals, lengths, *, max_conflicts=0))]
    fn extract_mus_device(
        &mut self,
        py: Python<'_>,
        literals: &Bound<'_, PyAny>,
        lengths: &Bound<'_, PyAny>,
        max_conflicts: u32,
    ) -> PyResult<DeviceMusResult> {
        let data = solver_input(&self.provider, literals)?;
        let counts = solver_input(&self.provider, lengths)?;
        let result = py
            .detach(|| self.batch.extract_mus_device(&data, &counts, max_conflicts))
            .map_err(types::xlog_err)?;
        DeviceMusResult::wrap(py, &self.provider, result, data, Some(counts))
    }

    /// Cumulative counters for the shared provider, including batch preparation.
    fn host_transfer_stats(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        super::provider_transfer_stats(py, &self.provider)
    }
}

fn solver_input(provider: &CudaKernelProvider, input: &Bound<'_, PyAny>) -> PyResult<CudaBuffer> {
    if let Ok(column) = input.cast::<DeviceColumn>() {
        return column.get().retain_buffer();
    }
    let stream = provider.device().inner().stream().cu_stream() as u64;
    let tensor = dlpack_input_for_stream(input, stream)?;
    input
        .py()
        .detach(move || provider.from_dlpack_tensors_for_stream(vec![tensor], stream))
        .map_err(types::xlog_err)
}

/// Owned CUDA tensors from one solve or batch. A later call never reuses
/// their storage. Only proven cores have a valid prefix of length core_len.
#[pyclass(frozen, module = "pyxlog._native")]
struct DeviceMusResult {
    #[pyo3(get)]
    status: Py<DeviceColumn>,
    #[pyo3(get)]
    error: Py<DeviceColumn>,
    #[pyo3(get)]
    conflicts: Py<DeviceColumn>,
    #[pyo3(get)]
    core: Py<DeviceColumn>,
    #[pyo3(get)]
    core_len: Py<DeviceColumn>,
    // Retiring a foreign pointer can wait for the solver on the host. Keep
    // these owners until the caller releases the result, outside submission.
    _foreign_inputs: Vec<CudaBuffer>,
}

#[pymethods]
impl DeviceMusResult {
    #[classattr]
    const ERROR: i32 = GpuDeviceMus::ERROR;
    #[classattr]
    const MINIMAL: i32 = GpuDeviceMus::MINIMAL;
    #[classattr]
    const SAT: i32 = GpuDeviceMus::SAT;
    #[classattr]
    const BUDGET_EXHAUSTED: i32 = GpuDeviceMus::BUDGET_EXHAUSTED;
    #[classattr]
    const TRIMMED_WITHIN_BUDGET: i32 = GpuDeviceMus::TRIMMED_WITHIN_BUDGET;
    #[classattr]
    const INVALID_INPUT: i32 = GpuDeviceMus::INVALID_INPUT;
    #[classattr]
    const LEARNED_CLAUSES_OVERFLOW: i32 = GpuDeviceMus::LEARNED_CLAUSES_OVERFLOW;
    #[classattr]
    const LEARNED_LITS_OVERFLOW: i32 = GpuDeviceMus::LEARNED_LITS_OVERFLOW;
    #[classattr]
    const WATCH_OVERFLOW: i32 = GpuDeviceMus::WATCH_OVERFLOW;
}

impl DeviceMusResult {
    fn wrap(
        py: Python<'_>,
        provider: &CudaKernelProvider,
        result: GpuDeviceMus,
        literals: CudaBuffer,
        lengths: Option<CudaBuffer>,
    ) -> PyResult<Self> {
        let fixed_count = |n: usize| {
            let count = u32::try_from(n)
                .map_err(|_| PyRuntimeError::new_err("Device result exceeds the row limit"))?;
            let mut rows = provider.memory().alloc::<u32>(1).map_err(types::xlog_err)?;
            provider
                .device()
                .inner()
                .memset_u32_async(&mut rows, count)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            Ok::<_, PyErr>(rows)
        };
        let rows = result.status.len();
        let capacity = result.core.len();
        let mut columns = vec![
            result.status.into_bytes().into(),
            result.error.into_bytes().into(),
            result.conflicts.into_bytes().into(),
        ];
        let mut schema = vec![
            ("status".into(), ScalarType::I32),
            ("error".into(), ScalarType::I32),
            ("conflicts".into(), ScalarType::U64),
        ];

        // A single core is a logical prefix. A batch always keeps its
        // physical stride, with a separate length in every report row.
        let core_rows = if lengths.is_some() {
            columns.push(result.core_len.into_bytes().into());
            schema.push(("core_len".into(), ScalarType::U32));
            fixed_count(capacity)?
        } else {
            result.core_len
        };
        let core = CudaBuffer::from_columns(
            vec![result.core.into_bytes().into()],
            capacity as u64,
            core_rows,
            Schema::new(vec![("literal".into(), ScalarType::I32)]),
        );
        let report = CudaBuffer::from_columns(
            columns,
            rows as u64,
            fixed_count(rows)?,
            Schema::new(schema),
        );
        let (data, count) = device_columns(py, provider, core)?;
        let [core]: [_; 1] = data
            .try_into()
            .map_err(|_| PyRuntimeError::new_err("Expected a single device core column"))?;
        let (mut fields, _) = device_columns(py, provider, report)?;
        if lengths.is_none() {
            fields.push(count);
        }
        let [status, error, conflicts, core_len]: [_; 4] = fields
            .try_into()
            .map_err(|_| PyRuntimeError::new_err("Expected four device solver report fields"))?;
        Ok(Self {
            status,
            error,
            conflicts,
            core,
            core_len,
            _foreign_inputs: std::iter::once(literals)
                .chain(lengths)
                .filter(|input| input.column(0).is_some_and(|c| c.is_external()))
                .collect(),
        })
    }
}

fn assumption_literals(values: Vec<i32>, num_vars: u32) -> PyResult<Vec<Literal>> {
    values
        .into_iter()
        .map(|lit| {
            if lit == 0 || lit.unsigned_abs() > num_vars {
                return Err(PyValueError::new_err(format!(
                "assumption {lit} must be a signed literal in the range 1..={num_vars} by magnitude"
            )));
            }
            Ok(Literal::from_dimacs(lit))
        })
        .collect()
}

fn pack_assumption_result(
    py: Python<'_>,
    status: &str,
    assignment: Option<Vec<bool>>,
    core: Option<Vec<Literal>>,
    conflicts: u64,
) -> PyResult<Py<PyDict>> {
    let result = PyDict::new(py);
    result.set_item("status", status)?;
    result.set_item("assignment", assignment)?;
    result.set_item(
        "core",
        core.map(|values| {
            values
                .into_iter()
                .map(Literal::to_dimacs)
                .collect::<Vec<_>>()
        }),
    )?;
    result.set_item("conflicts", conflicts)?;
    Ok(result.unbind())
}

fn build_maxsat_config(
    timeout_ms: Option<u64>,
    max_conflicts: u32,
    max_learned_clauses: u32,
    max_learned_lits: u32,
    max_proof_u32: u32,
) -> PyResult<GpuMaxSatConfig> {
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
    gpu_cfg: GpuConfig,
    config: GpuMaxSatConfig,
) -> PyResult<Py<PyAny>> {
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
fn solve_wcnf(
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
    let gpu_cfg = gpu_config(device, memory_mb)?;
    let config = build_maxsat_config(
        timeout_ms,
        max_conflicts,
        max_learned_clauses,
        max_learned_lits,
        max_proof_u32,
    )?;
    let instance = WcnfInstance::from_dimacs_wcnf(source).map_err(types::val_err)?;
    execute_gpu_maxsat(py, instance, gpu_cfg, config)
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
fn solve_maxsat(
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
    let gpu_cfg = gpu_config(device, memory_mb)?;
    let config = build_maxsat_config(
        timeout_ms,
        max_conflicts,
        max_learned_clauses,
        max_learned_lits,
        max_proof_u32,
    )?;
    let parsed = parse_structured_maxsat_instance(instance)?;
    execute_gpu_maxsat(py, parsed, gpu_cfg, config)
}
