//! Pure-CPU PyO3 bindings for [`xlog_cpu`] with zero CUDA and zero Arrow dependencies.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyInt, PyList, PyMapping, PySequence, PyString, PyTuple,
};

use xlog_core::{symbol, ScalarType, Schema, XlogError as CoreXlogError};
use xlog_cpu::{
    ConstraintViolation as NativeConstraintViolation, CpuConfig as NativeCpuConfig,
    CpuProgram as NativeCpuProgram, CpuRelation, CpuSession as NativeCpuSession,
    DerivationStep as NativeDerivationStep, EdbDelta, EvalStats as NativeEvalStats, PremiseKind,
    PremiseRef as NativePremiseRef, ProvenanceAtom as NativeProvenanceAtom,
    ProvenanceNode as NativeProvenanceNode, RelationDelta as NativeRelationDelta, ScalarValue,
    TruthValue, Tuple, WhyProvenanceDag as NativeWhyProvenanceDag,
    DEFAULT_MAX_DERIVATIONS_PER_ATOM,
};

create_exception!(
    pyxlog_cpu,
    XlogError,
    PyRuntimeError,
    "Base runtime exception raised by the pure-CPU XLOG engine."
);
create_exception!(
    pyxlog_cpu,
    CompilationError,
    XlogError,
    "Raised when parsing, stratification, or compilation of an XLOG program fails."
);
create_exception!(
    pyxlog_cpu,
    ConstraintViolationError,
    XlogError,
    "Raised when an authored integrity constraint fails with enforce_constraints=True."
);
create_exception!(
    pyxlog_cpu,
    QuotaExceededError,
    XlogError,
    "Raised when a configured iteration, tuple, memory, or wall-clock quota is exceeded."
);

fn map_xlog_err(err: CoreXlogError) -> PyErr {
    let message = err.to_string();
    match err.unowned() {
        CoreXlogError::ConstraintViolation { .. } => ConstraintViolationError::new_err(message),
        CoreXlogError::CapacityExceeded { .. }
        | CoreXlogError::ResourceExhausted { .. }
        | CoreXlogError::Timeout { .. }
        | CoreXlogError::ConvergenceFailure { .. }
        | CoreXlogError::AllocationRefused { .. } => QuotaExceededError::new_err(message),
        CoreXlogError::Parse(_)
        | CoreXlogError::Compilation(_)
        | CoreXlogError::StratificationCycle(_)
        | CoreXlogError::UnsafeVariable(_)
        | CoreXlogError::UnsupportedEpistemicConstruct { .. } => CompilationError::new_err(message),
        CoreXlogError::Type(_) | CoreXlogError::Configuration { .. } => {
            PyValueError::new_err(message)
        }
        _ => XlogError::new_err(message),
    }
}

fn scalar_type_name(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::Bool => "bool",
        ScalarType::U32 => "u32",
        ScalarType::I32 => "i32",
        ScalarType::U64 => "u64",
        ScalarType::I64 => "i64",
        ScalarType::F32 => "f32",
        ScalarType::F64 => "f64",
        ScalarType::Symbol => "symbol",
    }
}

fn truth_value_str(truth: TruthValue) -> &'static str {
    match truth {
        TruthValue::True => "true",
        TruthValue::Undefined => "undefined",
        TruthValue::False => "false",
    }
}

fn premise_kind_str(kind: PremiseKind) -> &'static str {
    match kind {
        PremiseKind::Positive => "positive",
        PremiseKind::Negated => "negated",
        PremiseKind::Know => "know",
        PremiseKind::NotKnow => "not_know",
        PremiseKind::Possible => "possible",
        PremiseKind::NotPossible => "not_possible",
        PremiseKind::Comparison => "comparison",
        PremiseKind::Assignment => "assignment",
    }
}

fn scalar_to_py(py: Python<'_>, value: ScalarValue) -> PyResult<Py<PyAny>> {
    let obj = match value {
        ScalarValue::Bool(v) => v.into_pyobject(py)?.to_owned().into_any().unbind(),
        ScalarValue::U32(v) => v.into_pyobject(py)?.into_any().unbind(),
        ScalarValue::I32(v) => v.into_pyobject(py)?.into_any().unbind(),
        ScalarValue::U64(v) => v.into_pyobject(py)?.into_any().unbind(),
        ScalarValue::I64(v) => v.into_pyobject(py)?.into_any().unbind(),
        ScalarValue::F32(v) => f64::from(v).into_pyobject(py)?.into_any().unbind(),
        ScalarValue::F64(v) => v.into_pyobject(py)?.into_any().unbind(),
        ScalarValue::Symbol(id) => symbol::resolve(id).into_pyobject(py)?.into_any().unbind(),
    };
    Ok(obj)
}

fn tuple_to_py(py: Python<'_>, tuple: &Tuple) -> PyResult<Py<PyTuple>> {
    let mut items = Vec::with_capacity(tuple.len());
    for value in tuple.iter() {
        items.push(scalar_to_py(py, *value)?);
    }
    Ok(PyTuple::new(py, items)?.unbind())
}

fn tuples_to_py_list(py: Python<'_>, tuples: &[Tuple]) -> PyResult<Py<PyList>> {
    let mut rows = Vec::with_capacity(tuples.len());
    for tuple in tuples {
        rows.push(tuple_to_py(py, tuple)?);
    }
    Ok(PyList::new(py, rows)?.unbind())
}

fn relation_to_py_list(py: Python<'_>, relation: &CpuRelation) -> PyResult<Py<PyList>> {
    let sorted = relation.sorted_tuples();
    tuples_to_py_list(py, &sorted)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SymbolMode {
    /// Intern symbol strings (for inserts).
    Intern,
    /// Look up existing symbols only; never grow the global symbol registry.
    ReadOnlyLookup,
}

enum ParsedTuple {
    /// Every column matched the schema and every symbol existed (or was interned).
    Present(Tuple),
    /// Every column matched the schema, but at least one symbol argument is not interned.
    MissingSymbol {
        py_values: Vec<Py<PyAny>>,
        formatted_args: Vec<String>,
    },
}

fn format_scalar_for_missing_atom(value: ScalarValue) -> String {
    value.to_string()
}

fn parse_py_scalar(
    obj: &Bound<'_, PyAny>,
    ty: ScalarType,
    predicate: &str,
    col_idx: usize,
    mode: SymbolMode,
) -> PyResult<Option<ScalarValue>> {
    match ty {
        ScalarType::Bool => {
            if !obj.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects bool"
                )));
            }
            Ok(Some(ScalarValue::Bool(obj.extract::<bool>()?)))
        }
        ScalarType::U32 => {
            if obj.is_instance_of::<PyBool>() || !obj.is_instance_of::<PyInt>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects u32 integer"
                )));
            }
            let v = obj.extract::<u32>().map_err(|_| {
                PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} value out of range for u32"
                ))
            })?;
            Ok(Some(ScalarValue::U32(v)))
        }
        ScalarType::I32 => {
            if obj.is_instance_of::<PyBool>() || !obj.is_instance_of::<PyInt>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects i32 integer"
                )));
            }
            let v = obj.extract::<i32>().map_err(|_| {
                PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} value out of range for i32"
                ))
            })?;
            Ok(Some(ScalarValue::I32(v)))
        }
        ScalarType::U64 => {
            if obj.is_instance_of::<PyBool>() || !obj.is_instance_of::<PyInt>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects u64 integer"
                )));
            }
            let v = obj.extract::<u64>().map_err(|_| {
                PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} value out of range for u64"
                ))
            })?;
            Ok(Some(ScalarValue::U64(v)))
        }
        ScalarType::I64 => {
            if obj.is_instance_of::<PyBool>() || !obj.is_instance_of::<PyInt>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects i64 integer"
                )));
            }
            let v = obj.extract::<i64>().map_err(|_| {
                PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} value out of range for i64"
                ))
            })?;
            Ok(Some(ScalarValue::I64(v)))
        }
        ScalarType::F32 => {
            if obj.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects f32 float"
                )));
            }
            let v = obj.extract::<f64>().map_err(|_| {
                PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects f32 float"
                ))
            })?;
            Ok(Some(ScalarValue::F32(v as f32)))
        }
        ScalarType::F64 => {
            if obj.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects f64 float"
                )));
            }
            let v = obj.extract::<f64>().map_err(|_| {
                PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects f64 float"
                ))
            })?;
            Ok(Some(ScalarValue::F64(v)))
        }
        ScalarType::Symbol => {
            if !obj.is_instance_of::<PyString>() {
                return Err(PyValueError::new_err(format!(
                    "Predicate '{predicate}' column {col_idx} expects symbol str"
                )));
            }
            let text = obj.extract::<&str>()?;
            match mode {
                SymbolMode::Intern => Ok(Some(ScalarValue::symbol(text))),
                SymbolMode::ReadOnlyLookup => Ok(ScalarValue::lookup_symbol(text)),
            }
        }
    }
}

fn parse_py_tuple(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    predicate: &str,
    schema: &Schema,
    mode: SymbolMode,
    capture_missing_details: bool,
) -> PyResult<ParsedTuple> {
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyByteArray>()
    {
        return Err(PyTypeError::new_err(format!(
            "Predicate '{predicate}' expects a sequence of column values (e.g. tuple/list), not str/bytes"
        )));
    }
    let seq = obj.cast::<PySequence>().map_err(|_| {
        PyTypeError::new_err(format!(
            "Predicate '{predicate}' expects a sequence of column values"
        ))
    })?;
    let got_len = seq.len()?;
    if got_len != schema.arity() {
        return Err(PyValueError::new_err(format!(
            "Predicate '{predicate}' arity mismatch: expected {}, got {got_len}",
            schema.arity()
        )));
    }

    let mut values: Vec<Option<ScalarValue>> = Vec::with_capacity(got_len);
    let mut missing = false;
    for (idx, (_, col_ty)) in schema.columns.iter().enumerate() {
        let item = seq.get_item(idx)?;
        let parsed = parse_py_scalar(&item, *col_ty, predicate, idx, mode)?;
        if parsed.is_none() {
            missing = true;
        }
        values.push(parsed);
    }

    if !missing {
        let row: Vec<ScalarValue> = values
            .into_iter()
            .map(|v| v.expect("non-missing scalar"))
            .collect();
        return Ok(ParsedTuple::Present(Tuple::new(row)));
    }

    if !capture_missing_details {
        return Ok(ParsedTuple::MissingSymbol {
            py_values: Vec::new(),
            formatted_args: Vec::new(),
        });
    }

    let mut py_values = Vec::with_capacity(got_len);
    let mut formatted_args = Vec::with_capacity(got_len);
    for (idx, maybe_val) in values.into_iter().enumerate() {
        match maybe_val {
            Some(val) => {
                py_values.push(scalar_to_py(py, val)?);
                formatted_args.push(format_scalar_for_missing_atom(val));
            }
            None => {
                let item = seq.get_item(idx)?;
                let text = item.extract::<String>()?;
                py_values.push(text.clone().into_pyobject(py)?.into_any().unbind());
                formatted_args.push(text);
            }
        }
    }
    Ok(ParsedTuple::MissingSymbol {
        py_values,
        formatted_args,
    })
}

fn parse_delta_mapping(
    py: Python<'_>,
    program: &NativeCpuProgram,
    inserts: Option<&Bound<'_, PyAny>>,
    deletes: Option<&Bound<'_, PyAny>>,
) -> PyResult<EdbDelta> {
    let mut delta = EdbDelta::new();

    if let Some(deletes_obj) = deletes {
        let mapping = deletes_obj.cast::<PyMapping>().map_err(|_| {
            PyTypeError::new_err(
                "deletes must be a mapping of predicate name -> sequence of tuples",
            )
        })?;
        let items = mapping.items()?;
        for entry in items.iter() {
            let (pred_obj, rows_obj): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry.extract()?;
            let pred: String = pred_obj.extract()?;
            let schema = program.schema(&pred).ok_or_else(|| {
                CompilationError::new_err(format!("Unknown EDB predicate '{pred}'"))
            })?;
            if rows_obj.is_instance_of::<PyString>()
                || rows_obj.is_instance_of::<PyBytes>()
                || rows_obj.is_instance_of::<PyByteArray>()
            {
                return Err(PyTypeError::new_err(format!(
                    "deletes['{pred}'] must be a sequence of tuples, not str/bytes"
                )));
            }
            let rows_seq = rows_obj.cast::<PySequence>().map_err(|_| {
                PyTypeError::new_err(format!("deletes['{pred}'] must be a sequence of tuples"))
            })?;
            for idx in 0..rows_seq.len()? {
                let row_obj = rows_seq.get_item(idx)?;
                if let ParsedTuple::Present(tuple) = parse_py_tuple(
                    py,
                    &row_obj,
                    &pred,
                    schema,
                    SymbolMode::ReadOnlyLookup,
                    false,
                )? {
                    delta.push_delete(pred.clone(), tuple);
                }
            }
        }
    }

    if let Some(inserts_obj) = inserts {
        let mapping = inserts_obj.cast::<PyMapping>().map_err(|_| {
            PyTypeError::new_err(
                "inserts must be a mapping of predicate name -> sequence of tuples",
            )
        })?;
        let items = mapping.items()?;
        for entry in items.iter() {
            let (pred_obj, rows_obj): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry.extract()?;
            let pred: String = pred_obj.extract()?;
            let schema = program.schema(&pred).ok_or_else(|| {
                CompilationError::new_err(format!("Unknown EDB predicate '{pred}'"))
            })?;
            if rows_obj.is_instance_of::<PyString>()
                || rows_obj.is_instance_of::<PyBytes>()
                || rows_obj.is_instance_of::<PyByteArray>()
            {
                return Err(PyTypeError::new_err(format!(
                    "inserts['{pred}'] must be a sequence of tuples, not str/bytes"
                )));
            }
            let rows_seq = rows_obj.cast::<PySequence>().map_err(|_| {
                PyTypeError::new_err(format!("inserts['{pred}'] must be a sequence of tuples"))
            })?;
            for idx in 0..rows_seq.len()? {
                let row_obj = rows_seq.get_item(idx)?;
                if let ParsedTuple::Present(tuple) =
                    parse_py_tuple(py, &row_obj, &pred, schema, SymbolMode::Intern, false)?
                {
                    delta.push_insert(pred.clone(), tuple);
                }
            }
        }
    }

    Ok(delta)
}

/// Fail-closed execution configuration and resource quotas for `CpuSession`.
#[pyclass(name = "CpuConfig", from_py_object)]
#[derive(Debug, Clone)]
struct PyCpuConfig {
    inner: NativeCpuConfig,
}

#[pymethods]
impl PyCpuConfig {
    #[new]
    #[pyo3(signature = (
        *,
        max_iterations = None,
        max_tuples_per_relation = None,
        max_total_tuples = None,
        max_memory_bytes = None,
        max_eval_ms = None,
        enforce_constraints = true,
    ))]
    fn new(
        max_iterations: Option<u32>,
        max_tuples_per_relation: Option<u64>,
        max_total_tuples: Option<u64>,
        max_memory_bytes: Option<u64>,
        max_eval_ms: Option<u64>,
        enforce_constraints: bool,
    ) -> PyResult<Self> {
        let mut cfg = NativeCpuConfig::default()
            .with_max_tuples_per_relation(max_tuples_per_relation)
            .with_max_total_tuples(max_total_tuples)
            .with_max_memory_bytes(max_memory_bytes)
            .with_max_eval_ms(max_eval_ms)
            .with_enforce_constraints(enforce_constraints);
        if let Some(iters) = max_iterations {
            cfg = cfg.with_max_iterations(iters);
        }
        cfg.validate().map_err(map_xlog_err)?;
        Ok(Self { inner: cfg })
    }

    #[getter]
    fn max_iterations(&self) -> u32 {
        self.inner.runtime.max_iterations
    }

    #[getter]
    fn max_tuples_per_relation(&self) -> Option<u64> {
        self.inner.runtime.max_tuples_per_relation
    }

    #[getter]
    fn max_total_tuples(&self) -> Option<u64> {
        self.inner.runtime.max_total_tuples
    }

    #[getter]
    fn max_memory_bytes(&self) -> Option<u64> {
        self.inner.max_memory_bytes
    }

    #[getter]
    fn max_eval_ms(&self) -> Option<u64> {
        self.inner.runtime.max_eval_ms
    }

    #[getter]
    fn enforce_constraints(&self) -> bool {
        self.inner.enforce_constraints
    }

    fn validate(&self) -> PyResult<()> {
        self.inner.validate().map_err(map_xlog_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "CpuConfig(max_iterations={}, max_tuples_per_relation={:?}, max_total_tuples={:?}, max_memory_bytes={:?}, max_eval_ms={:?}, enforce_constraints={})",
            self.inner.runtime.max_iterations,
            self.inner.runtime.max_tuples_per_relation,
            self.inner.runtime.max_total_tuples,
            self.inner.max_memory_bytes,
            self.inner.runtime.max_eval_ms,
            self.inner.enforce_constraints
        )
    }
}

/// Compiled pure-CPU XLOG program that can be shared across multiple `CpuSession` instances.
#[pyclass(name = "CpuProgram", frozen)]
#[derive(Debug, Clone)]
struct PyCpuProgram {
    inner: Arc<NativeCpuProgram>,
}

#[pymethods]
impl PyCpuProgram {
    #[staticmethod]
    fn compile(py: Python<'_>, source: &str) -> PyResult<Self> {
        let src = source.to_owned();
        let compiled = py
            .detach(move || NativeCpuProgram::compile(&src))
            .map_err(map_xlog_err)?;
        Ok(Self {
            inner: Arc::new(compiled),
        })
    }

    fn schemas(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new(py);
        let mut names: Vec<&String> = self.inner.schemas().keys().collect();
        names.sort();
        for name in names {
            let schema = &self.inner.schemas()[name];
            let cols: Vec<(&str, &str)> = schema
                .columns
                .iter()
                .map(|(col_name, ty)| (col_name.as_str(), scalar_type_name(*ty)))
                .collect();
            dict.set_item(name, cols)?;
        }
        Ok(dict.unbind())
    }

    fn schema(&self, predicate: &str) -> Option<Vec<(String, String)>> {
        self.inner.schema(predicate).map(|schema| {
            schema
                .columns
                .iter()
                .map(|(col_name, ty)| (col_name.clone(), scalar_type_name(*ty).to_string()))
                .collect()
        })
    }

    fn is_three_valued(&self, predicate: &str) -> bool {
        self.inner.is_three_valued(predicate)
    }

    fn has_epistemic_modals(&self) -> bool {
        self.inner.has_epistemic_modals()
    }

    fn stratum_count(&self) -> usize {
        self.inner.stratum_count()
    }

    fn query_count(&self) -> usize {
        self.inner.query_count()
    }

    fn constraint_count(&self) -> usize {
        self.inner.constraint_count()
    }

    fn __repr__(&self) -> String {
        format!(
            "CpuProgram(predicates={}, strata={}, queries={}, constraints={}, epistemic={})",
            self.inner.schemas().len(),
            self.inner.stratum_count(),
            self.inner.query_count(),
            self.inner.constraint_count(),
            self.inner.has_epistemic_modals()
        )
    }
}

/// Execution statistics returned by `CpuSession.evaluate()` and `CpuSession.apply_delta*()`.
#[pyclass(name = "EvalStats", frozen)]
#[derive(Debug, Clone)]
struct PyEvalStats {
    #[pyo3(get)]
    elapsed_us: u64,
    #[pyo3(get)]
    strata_evaluated: usize,
    #[pyo3(get)]
    strata_skipped: usize,
    #[pyo3(get)]
    dred_strata: usize,
    #[pyo3(get)]
    wfs_iterations: usize,
    #[pyo3(get)]
    total_live_tuples: usize,
    #[pyo3(get)]
    estimated_memory_bytes: u64,
}

impl From<NativeEvalStats> for PyEvalStats {
    fn from(stats: NativeEvalStats) -> Self {
        Self {
            elapsed_us: stats.elapsed_us,
            strata_evaluated: stats.strata_evaluated,
            strata_skipped: stats.strata_skipped,
            dred_strata: stats.dred_strata,
            wfs_iterations: stats.wfs_iterations,
            total_live_tuples: stats.total_live_tuples,
            estimated_memory_bytes: stats.estimated_memory_bytes,
        }
    }
}

#[pymethods]
impl PyEvalStats {
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("elapsed_us", self.elapsed_us)?;
        d.set_item("strata_evaluated", self.strata_evaluated)?;
        d.set_item("strata_skipped", self.strata_skipped)?;
        d.set_item("dred_strata", self.dred_strata)?;
        d.set_item("wfs_iterations", self.wfs_iterations)?;
        d.set_item("total_live_tuples", self.total_live_tuples)?;
        d.set_item("estimated_memory_bytes", self.estimated_memory_bytes)?;
        Ok(d.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "EvalStats(elapsed_us={}, strata_evaluated={}, strata_skipped={}, dred_strata={}, wfs_iterations={}, total_live_tuples={}, estimated_memory_bytes={})",
            self.elapsed_us,
            self.strata_evaluated,
            self.strata_skipped,
            self.dred_strata,
            self.wfs_iterations,
            self.total_live_tuples,
            self.estimated_memory_bytes
        )
    }
}

/// Net tuple additions and removals observed on one relation during `apply_delta_with_changes`.
#[pyclass(name = "RelationDelta", frozen)]
struct PyRelationDelta {
    added: Py<PyList>,
    removed: Py<PyList>,
    added_len: usize,
    removed_len: usize,
}

impl PyRelationDelta {
    fn from_native(py: Python<'_>, mut delta: NativeRelationDelta) -> PyResult<Self> {
        delta.added.sort();
        delta.removed.sort();
        let added_len = delta.added.len();
        let removed_len = delta.removed.len();
        let added = tuples_to_py_list(py, &delta.added)?;
        let removed = tuples_to_py_list(py, &delta.removed)?;
        Ok(Self {
            added,
            removed,
            added_len,
            removed_len,
        })
    }
}

#[pymethods]
impl PyRelationDelta {
    #[getter]
    fn added(&self, py: Python<'_>) -> Py<PyList> {
        self.added.clone_ref(py)
    }

    #[getter]
    fn removed(&self, py: Python<'_>) -> Py<PyList> {
        self.removed.clone_ref(py)
    }

    fn is_empty(&self) -> bool {
        self.added_len == 0 && self.removed_len == 0
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("added", self.added.bind(py))?;
        d.set_item("removed", self.removed.bind(py))?;
        Ok(d.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "RelationDelta(added={}, removed={})",
            self.added_len, self.removed_len
        )
    }
}

/// One violated integrity constraint (`:- body.`) with deterministic witness rows.
#[pyclass(name = "ConstraintViolation", frozen)]
struct PyConstraintViolation {
    #[pyo3(get)]
    index: usize,
    #[pyo3(get)]
    description: String,
    #[pyo3(get)]
    witness_columns: Vec<String>,
    witnesses: Py<PyList>,
    witness_count: usize,
}

impl PyConstraintViolation {
    fn from_native(py: Python<'_>, violation: NativeConstraintViolation) -> PyResult<Self> {
        let witness_count = violation.witnesses.len();
        let witnesses = tuples_to_py_list(py, &violation.witnesses)?;
        Ok(Self {
            index: violation.index,
            description: violation.description,
            witness_columns: violation.witness_columns,
            witnesses,
            witness_count,
        })
    }
}

#[pymethods]
impl PyConstraintViolation {
    #[getter]
    fn witnesses(&self, py: Python<'_>) -> Py<PyList> {
        self.witnesses.clone_ref(py)
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("index", self.index)?;
        d.set_item("description", &self.description)?;
        d.set_item("witness_columns", &self.witness_columns)?;
        d.set_item("witnesses", self.witnesses.bind(py))?;
        Ok(d.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "ConstraintViolation(index={}, witness_columns={:?}, witnesses={})",
            self.index, self.witness_columns, self.witness_count
        )
    }
}

/// Ground atom paired with its 3-valued truth status (`"true"`, `"undefined"`, `"false"`).
#[pyclass(name = "ProvenanceAtom", frozen)]
struct PyProvenanceAtom {
    #[pyo3(get)]
    predicate: String,
    tuple: Py<PyTuple>,
    #[pyo3(get)]
    truth: String,
    formatted: String,
}

impl PyProvenanceAtom {
    fn from_native(py: Python<'_>, atom: &NativeProvenanceAtom) -> PyResult<Self> {
        let tuple = tuple_to_py(py, &atom.tuple)?;
        Ok(Self {
            predicate: atom.predicate.clone(),
            tuple,
            truth: truth_value_str(atom.truth).to_string(),
            formatted: atom.format_atom(),
        })
    }

    fn clone_ref_py(&self, py: Python<'_>) -> Self {
        Self {
            predicate: self.predicate.clone(),
            tuple: self.tuple.clone_ref(py),
            truth: self.truth.clone(),
            formatted: self.formatted.clone(),
        }
    }
}

#[pymethods]
impl PyProvenanceAtom {
    #[getter]
    fn tuple(&self, py: Python<'_>) -> Py<PyTuple> {
        self.tuple.clone_ref(py)
    }

    fn format_atom(&self) -> &str {
        &self.formatted
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("predicate", &self.predicate)?;
        d.set_item("tuple", self.tuple.bind(py))?;
        d.set_item("truth", &self.truth)?;
        Ok(d.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "ProvenanceAtom({:?}, truth={:?})",
            self.formatted, self.truth
        )
    }
}

/// One grounded body premise supporting a `DerivationStep`.
#[pyclass(name = "PremiseRef", frozen)]
struct PyPremiseRef {
    #[pyo3(get)]
    kind: String,
    #[pyo3(get)]
    text: String,
    atom: Option<Py<PyProvenanceAtom>>,
    #[pyo3(get)]
    node_id: Option<usize>,
}

impl PyPremiseRef {
    fn from_native(py: Python<'_>, premise: &NativePremiseRef) -> PyResult<Self> {
        let atom = match &premise.atom {
            Some(a) => Some(Py::new(py, PyProvenanceAtom::from_native(py, a)?)?),
            None => None,
        };
        Ok(Self {
            kind: premise_kind_str(premise.kind).to_string(),
            text: premise.text.clone(),
            atom,
            node_id: premise.node_id,
        })
    }
}

#[pymethods]
impl PyPremiseRef {
    #[getter]
    fn atom(&self, py: Python<'_>) -> Option<Py<PyProvenanceAtom>> {
        self.atom.as_ref().map(|a| a.clone_ref(py))
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("kind", &self.kind)?;
        d.set_item("text", &self.text)?;
        match &self.atom {
            Some(a) => d.set_item("atom", a.borrow(py).to_dict(py)?)?,
            None => d.set_item("atom", py.None())?,
        }
        d.set_item("node_id", self.node_id)?;
        Ok(d.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "PremiseRef(kind={:?}, text={:?}, node_id={:?})",
            self.kind, self.text, self.node_id
        )
    }
}

/// One concrete rule instantiation justifying a `ProvenanceNode`.
#[pyclass(name = "DerivationStep", frozen)]
struct PyDerivationStep {
    #[pyo3(get)]
    rule_index: usize,
    #[pyo3(get)]
    rule_text: String,
    premises: Vec<Py<PyPremiseRef>>,
}

impl PyDerivationStep {
    fn from_native(py: Python<'_>, step: &NativeDerivationStep) -> PyResult<Self> {
        let mut premises = Vec::with_capacity(step.premises.len());
        for p in &step.premises {
            premises.push(Py::new(py, PyPremiseRef::from_native(py, p)?)?);
        }
        Ok(Self {
            rule_index: step.rule_index,
            rule_text: step.rule_text.clone(),
            premises,
        })
    }
}

#[pymethods]
impl PyDerivationStep {
    #[getter]
    fn premises(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
        let items: Vec<Py<PyPremiseRef>> = self.premises.iter().map(|p| p.clone_ref(py)).collect();
        Ok(PyList::new(py, items)?.unbind())
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("rule_index", self.rule_index)?;
        d.set_item("rule_text", &self.rule_text)?;
        let mut prem_dicts = Vec::with_capacity(self.premises.len());
        for p in &self.premises {
            prem_dicts.push(p.borrow(py).to_dict(py)?);
        }
        d.set_item("premises", prem_dicts)?;
        Ok(d.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "DerivationStep(rule_index={}, premises={})",
            self.rule_index,
            self.premises.len()
        )
    }
}

/// One node in a `WhyProvenanceDag`, corresponding to a unique ground atom.
#[pyclass(name = "ProvenanceNode", frozen)]
struct PyProvenanceNode {
    #[pyo3(get)]
    id: usize,
    atom: Py<PyProvenanceAtom>,
    #[pyo3(get)]
    is_edb: bool,
    #[pyo3(get)]
    truncated_by_depth: bool,
    #[pyo3(get)]
    truncated_by_cycle: bool,
    #[pyo3(get)]
    truncated_by_derivations: bool,
    #[pyo3(get)]
    truncated_by_node_limit: bool,
    derivations: Vec<Py<PyDerivationStep>>,
}

impl PyProvenanceNode {
    fn from_native(py: Python<'_>, node: &NativeProvenanceNode) -> PyResult<Self> {
        let atom = Py::new(py, PyProvenanceAtom::from_native(py, &node.atom)?)?;
        let mut derivations = Vec::with_capacity(node.derivations.len());
        for step in &node.derivations {
            derivations.push(Py::new(py, PyDerivationStep::from_native(py, step)?)?);
        }
        Ok(Self {
            id: node.id,
            atom,
            is_edb: node.is_edb,
            truncated_by_depth: node.truncated_by_depth,
            truncated_by_cycle: node.truncated_by_cycle,
            truncated_by_derivations: node.truncated_by_derivations,
            truncated_by_node_limit: node.truncated_by_node_limit,
            derivations,
        })
    }
}

#[pymethods]
impl PyProvenanceNode {
    #[getter]
    fn atom(&self, py: Python<'_>) -> Py<PyProvenanceAtom> {
        self.atom.clone_ref(py)
    }

    #[getter]
    fn derivations(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
        let items: Vec<Py<PyDerivationStep>> =
            self.derivations.iter().map(|s| s.clone_ref(py)).collect();
        Ok(PyList::new(py, items)?.unbind())
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("id", self.id)?;
        d.set_item("atom", self.atom.borrow(py).to_dict(py)?)?;
        d.set_item("is_edb", self.is_edb)?;
        d.set_item("truncated_by_depth", self.truncated_by_depth)?;
        d.set_item("truncated_by_cycle", self.truncated_by_cycle)?;
        d.set_item("truncated_by_derivations", self.truncated_by_derivations)?;
        d.set_item("truncated_by_node_limit", self.truncated_by_node_limit)?;
        let mut deriv_dicts = Vec::with_capacity(self.derivations.len());
        for step in &self.derivations {
            deriv_dicts.push(step.borrow(py).to_dict(py)?);
        }
        d.set_item("derivations", deriv_dicts)?;
        Ok(d.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "ProvenanceNode(id={}, is_edb={}, derivations={})",
            self.id,
            self.is_edb,
            self.derivations.len()
        )
    }
}

/// On-demand targeted Why-Provenance DAG explaining one ground atom.
#[pyclass(name = "WhyProvenanceDag", frozen)]
struct PyWhyProvenanceDag {
    target: Py<PyProvenanceAtom>,
    #[pyo3(get)]
    root_id: usize,
    nodes: Vec<Py<PyProvenanceNode>>,
    #[pyo3(get)]
    truncated_by_node_limit: bool,
    explained: bool,
    any_truncated: bool,
}

impl PyWhyProvenanceDag {
    fn from_native(py: Python<'_>, dag: &NativeWhyProvenanceDag) -> PyResult<Self> {
        let target = Py::new(py, PyProvenanceAtom::from_native(py, &dag.target)?)?;
        let mut nodes = Vec::with_capacity(dag.nodes.len());
        for node in &dag.nodes {
            nodes.push(Py::new(py, PyProvenanceNode::from_native(py, node)?)?);
        }
        Ok(Self {
            target,
            root_id: dag.root_id,
            nodes,
            truncated_by_node_limit: dag.truncated_by_node_limit,
            explained: dag.is_explained(),
            any_truncated: dag.is_truncated(),
        })
    }

    fn false_uninterned(
        py: Python<'_>,
        predicate: String,
        py_values: Vec<Py<PyAny>>,
        formatted_args: Vec<String>,
    ) -> PyResult<Self> {
        let tuple = PyTuple::new(py, py_values)?.unbind();
        let formatted = if formatted_args.is_empty() {
            format!("{predicate}()")
        } else {
            format!("{predicate}({})", formatted_args.join(", "))
        };
        let atom = PyProvenanceAtom {
            predicate,
            tuple,
            truth: "false".to_string(),
            formatted,
        };
        let target_atom = Py::new(py, atom.clone_ref_py(py))?;
        let root_atom = Py::new(py, atom)?;
        let root_node = Py::new(
            py,
            PyProvenanceNode {
                id: 0,
                atom: root_atom,
                is_edb: false,
                truncated_by_depth: false,
                truncated_by_cycle: false,
                truncated_by_derivations: false,
                truncated_by_node_limit: false,
                derivations: Vec::new(),
            },
        )?;
        Ok(Self {
            target: target_atom,
            root_id: 0,
            nodes: vec![root_node],
            truncated_by_node_limit: false,
            explained: false,
            any_truncated: false,
        })
    }
}

#[pymethods]
impl PyWhyProvenanceDag {
    #[getter]
    fn target(&self, py: Python<'_>) -> Py<PyProvenanceAtom> {
        self.target.clone_ref(py)
    }

    #[getter]
    fn nodes(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
        let items: Vec<Py<PyProvenanceNode>> = self.nodes.iter().map(|n| n.clone_ref(py)).collect();
        Ok(PyList::new(py, items)?.unbind())
    }

    fn root(&self, py: Python<'_>) -> Py<PyProvenanceNode> {
        self.nodes[self.root_id].clone_ref(py)
    }

    fn node(&self, py: Python<'_>, node_id: usize) -> Option<Py<PyProvenanceNode>> {
        self.nodes.get(node_id).map(|n| n.clone_ref(py))
    }

    fn is_explained(&self) -> bool {
        self.explained
    }

    fn is_truncated(&self) -> bool {
        self.any_truncated
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("target", self.target.borrow(py).to_dict(py)?)?;
        d.set_item("root_id", self.root_id)?;
        let mut node_dicts = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            node_dicts.push(node.borrow(py).to_dict(py)?);
        }
        d.set_item("nodes", node_dicts)?;
        d.set_item("truncated_by_node_limit", self.truncated_by_node_limit)?;
        d.set_item("is_explained", self.explained)?;
        d.set_item("is_truncated", self.any_truncated)?;
        Ok(d.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "WhyProvenanceDag(root_id={}, nodes={}, is_explained={}, is_truncated={})",
            self.root_id,
            self.nodes.len(),
            self.explained,
            self.any_truncated
        )
    }
}

/// Stateful pure-CPU execution session with DRed IVM, 3-valued WFS/FAEEL,
/// copy-on-write forks, integrity constraint witnesses, and on-demand provenance.
#[pyclass(name = "CpuSession", frozen)]
struct PyCpuSession {
    program: Arc<NativeCpuProgram>,
    inner: Mutex<NativeCpuSession>,
}

impl PyCpuSession {
    fn lock_session(&self) -> PyResult<std::sync::MutexGuard<'_, NativeCpuSession>> {
        self.inner
            .lock()
            .map_err(|_| XlogError::new_err("CPU session lock is poisoned"))
    }
}

#[pymethods]
impl PyCpuSession {
    #[new]
    #[pyo3(signature = (program, config = None))]
    fn new(program: &PyCpuProgram, config: Option<PyCpuConfig>) -> PyResult<Self> {
        let native_cfg = config.map(|c| c.inner).unwrap_or_default();
        let shared = Arc::clone(&program.inner);
        let session =
            NativeCpuSession::from_shared(Arc::clone(&shared), native_cfg).map_err(map_xlog_err)?;
        Ok(Self {
            program: shared,
            inner: Mutex::new(session),
        })
    }

    #[getter]
    fn program(&self) -> PyCpuProgram {
        PyCpuProgram {
            inner: Arc::clone(&self.program),
        }
    }

    #[getter]
    fn config(&self) -> PyResult<PyCpuConfig> {
        let guard = self.lock_session()?;
        Ok(PyCpuConfig {
            inner: guard.config().clone(),
        })
    }

    fn set_config(&self, config: PyCpuConfig) -> PyResult<()> {
        let mut guard = self.lock_session()?;
        guard.set_config(config.inner).map_err(map_xlog_err)
    }

    fn insert_edb(
        &self,
        py: Python<'_>,
        predicate: &str,
        tuple: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let schema = self.program.schema(predicate).ok_or_else(|| {
            CompilationError::new_err(format!("Unknown EDB predicate '{predicate}'"))
        })?;
        let parsed = match parse_py_tuple(py, tuple, predicate, schema, SymbolMode::Intern, false)?
        {
            ParsedTuple::Present(t) => t,
            ParsedTuple::MissingSymbol { .. } => {
                unreachable!("Intern mode never returns MissingSymbol")
            }
        };
        let mut guard = self.lock_session()?;
        guard.insert_edb(predicate, parsed).map_err(map_xlog_err)
    }

    fn delete_edb(
        &self,
        py: Python<'_>,
        predicate: &str,
        tuple: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let schema = self.program.schema(predicate).ok_or_else(|| {
            CompilationError::new_err(format!("Unknown EDB predicate '{predicate}'"))
        })?;
        let parsed = match parse_py_tuple(
            py,
            tuple,
            predicate,
            schema,
            SymbolMode::ReadOnlyLookup,
            false,
        )? {
            ParsedTuple::Present(t) => t,
            ParsedTuple::MissingSymbol { .. } => return Ok(false),
        };
        let mut guard = self.lock_session()?;
        guard.delete_edb(predicate, parsed).map_err(map_xlog_err)
    }

    fn evaluate(&self, py: Python<'_>) -> PyResult<PyEvalStats> {
        let stats = py.detach(|| {
            let mut guard = self.lock_session()?;
            guard.evaluate().map_err(map_xlog_err)
        })?;
        Ok(PyEvalStats::from(stats))
    }

    #[pyo3(signature = (inserts = None, deletes = None))]
    fn apply_delta(
        &self,
        py: Python<'_>,
        inserts: Option<&Bound<'_, PyAny>>,
        deletes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyEvalStats> {
        let delta = parse_delta_mapping(py, &self.program, inserts, deletes)?;
        let stats = py.detach(|| {
            let mut guard = self.lock_session()?;
            guard.apply_delta(&delta).map_err(map_xlog_err)
        })?;
        Ok(PyEvalStats::from(stats))
    }

    #[pyo3(signature = (inserts = None, deletes = None))]
    fn apply_delta_with_changes(
        &self,
        py: Python<'_>,
        inserts: Option<&Bound<'_, PyAny>>,
        deletes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PyEvalStats, Py<PyDict>)> {
        let delta = parse_delta_mapping(py, &self.program, inserts, deletes)?;
        let (stats, mut changes): (NativeEvalStats, HashMap<String, NativeRelationDelta>) = py
            .detach(|| {
                let mut guard = self.lock_session()?;
                guard.apply_delta_with_changes(&delta).map_err(map_xlog_err)
            })?;

        let py_changes = PyDict::new(py);
        let mut keys: Vec<String> = changes.keys().cloned().collect();
        keys.sort();
        for key in keys {
            if let Some(rel_delta) = changes.remove(&key) {
                let py_delta = Py::new(py, PyRelationDelta::from_native(py, rel_delta)?)?;
                py_changes.set_item(key, py_delta)?;
            }
        }
        Ok((PyEvalStats::from(stats), py_changes.unbind()))
    }

    fn fork_cow(&self) -> PyResult<Self> {
        let guard = self.lock_session()?;
        let forked = guard.fork_cow();
        Ok(Self {
            program: Arc::clone(&self.program),
            inner: Mutex::new(forked),
        })
    }

    fn relation(&self, py: Python<'_>, predicate: &str) -> PyResult<Option<Py<PyList>>> {
        let guard = self.lock_session()?;
        match guard.relation(predicate) {
            Some(rel) => Ok(Some(relation_to_py_list(py, rel)?)),
            None => Ok(None),
        }
    }

    fn possible_relation(&self, py: Python<'_>, predicate: &str) -> PyResult<Option<Py<PyList>>> {
        let guard = self.lock_session()?;
        match guard.possible_relation(predicate) {
            Some(rel) => Ok(Some(relation_to_py_list(py, rel)?)),
            None => Ok(None),
        }
    }

    fn edb_relation(&self, py: Python<'_>, predicate: &str) -> PyResult<Option<Py<PyList>>> {
        let guard = self.lock_session()?;
        match guard.edb_relation(predicate) {
            Some(rel) => Ok(Some(relation_to_py_list(py, rel)?)),
            None => Ok(None),
        }
    }

    fn truth_value(
        &self,
        py: Python<'_>,
        predicate: &str,
        tuple: &Bound<'_, PyAny>,
    ) -> PyResult<&'static str> {
        let Some(schema) = self.program.schema(predicate) else {
            return Ok("false");
        };
        let parsed = match parse_py_tuple(
            py,
            tuple,
            predicate,
            schema,
            SymbolMode::ReadOnlyLookup,
            false,
        )? {
            ParsedTuple::Present(t) => t,
            ParsedTuple::MissingSymbol { .. } => return Ok("false"),
        };
        let guard = self.lock_session()?;
        Ok(truth_value_str(guard.truth_value(predicate, &parsed)))
    }

    fn undefined_tuples(&self, py: Python<'_>, predicate: &str) -> PyResult<Py<PyList>> {
        let guard = self.lock_session()?;
        let tuples = guard.undefined_tuples(predicate);
        tuples_to_py_list(py, &tuples)
    }

    fn query_results(&self, py: Python<'_>, query_index: usize) -> PyResult<Option<Py<PyList>>> {
        let guard = self.lock_session()?;
        match guard.query_results(query_index) {
            Some(rel) => Ok(Some(relation_to_py_list(py, rel)?)),
            None => Ok(None),
        }
    }

    fn constraint_violations(&self, py: Python<'_>) -> PyResult<Vec<Py<PyConstraintViolation>>> {
        let guard = self.lock_session()?;
        let violations = guard.constraint_violations();
        let mut out = Vec::with_capacity(violations.len());
        for v in violations {
            out.push(Py::new(py, PyConstraintViolation::from_native(py, v)?)?);
        }
        Ok(out)
    }

    fn constraint_witnesses(
        &self,
        py: Python<'_>,
        constraint_index: usize,
    ) -> PyResult<Option<Py<PyList>>> {
        let guard = self.lock_session()?;
        match guard.constraint_witnesses(constraint_index) {
            Some(rel) => Ok(Some(relation_to_py_list(py, rel)?)),
            None => Ok(None),
        }
    }

    #[pyo3(signature = (
        predicate,
        tuple,
        max_depth = 16,
        max_derivations_per_atom = DEFAULT_MAX_DERIVATIONS_PER_ATOM,
        max_nodes = None,
    ))]
    fn explain(
        &self,
        py: Python<'_>,
        predicate: &str,
        tuple: &Bound<'_, PyAny>,
        max_depth: usize,
        max_derivations_per_atom: usize,
        max_nodes: Option<usize>,
    ) -> PyResult<PyWhyProvenanceDag> {
        if max_derivations_per_atom == 0 {
            return Err(PyValueError::new_err(
                "max_derivations_per_atom must be >= 1",
            ));
        }
        let node_limit = match max_nodes {
            Some(0) => return Err(PyValueError::new_err("max_nodes must be >= 1")),
            Some(n) => n,
            None => usize::MAX,
        };

        let schema = self.program.schema(predicate).ok_or_else(|| {
            CompilationError::new_err(format!("Cannot explain unknown predicate '{predicate}'"))
        })?;
        let parsed = match parse_py_tuple(
            py,
            tuple,
            predicate,
            schema,
            SymbolMode::ReadOnlyLookup,
            true,
        )? {
            ParsedTuple::Present(t) => t,
            ParsedTuple::MissingSymbol {
                py_values,
                formatted_args,
            } => {
                return PyWhyProvenanceDag::false_uninterned(
                    py,
                    predicate.to_string(),
                    py_values,
                    formatted_args,
                );
            }
        };

        let pred_owned = predicate.to_string();
        let dag = py.detach(|| {
            let guard = self.lock_session()?;
            guard
                .explain_with_node_limit(
                    &pred_owned,
                    &parsed,
                    max_depth,
                    max_derivations_per_atom,
                    node_limit,
                )
                .map_err(map_xlog_err)
        })?;
        PyWhyProvenanceDag::from_native(py, &dag)
    }

    fn __repr__(&self) -> String {
        format!(
            "CpuSession(predicates={}, strata={})",
            self.program.schemas().len(),
            self.program.stratum_count()
        )
    }
}

/// Look up an already-interned symbol ID without mutating the global symbol table.
#[pyfunction]
fn lookup_symbol(text: &str) -> Option<u32> {
    symbol::lookup(text)
}

/// Intern a symbol string and return its global symbol ID.
#[pyfunction]
fn intern_symbol(text: &str) -> u32 {
    symbol::intern(text)
}

/// Resolve an interned symbol ID back to its string text.
#[pyfunction]
fn resolve_symbol(symbol_id: u32) -> String {
    symbol::resolve(symbol_id)
}

#[pymodule]
#[pyo3(name = "_native")]
fn pyxlog_cpu(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("__git_sha__", option_env!("XLOG_PYTHON_GIT_SHA"))?;
    m.add(
        "__features__",
        env!("XLOG_PYTHON_FEATURES")
            .split_whitespace()
            .collect::<Vec<_>>(),
    )?;
    m.add("__cuda_arch__", py.None())?;
    m.add(
        "DEFAULT_MAX_DERIVATIONS_PER_ATOM",
        DEFAULT_MAX_DERIVATIONS_PER_ATOM,
    )?;
    m.add("TRUTH_TRUE", "true")?;
    m.add("TRUTH_UNDEFINED", "undefined")?;
    m.add("TRUTH_FALSE", "false")?;

    m.add("XlogError", py.get_type::<XlogError>())?;
    m.add("CompilationError", py.get_type::<CompilationError>())?;
    m.add(
        "ConstraintViolationError",
        py.get_type::<ConstraintViolationError>(),
    )?;
    m.add("QuotaExceededError", py.get_type::<QuotaExceededError>())?;

    m.add_class::<PyCpuConfig>()?;
    m.add_class::<PyCpuProgram>()?;
    m.add_class::<PyCpuSession>()?;
    m.add_class::<PyEvalStats>()?;
    m.add_class::<PyRelationDelta>()?;
    m.add_class::<PyConstraintViolation>()?;
    m.add_class::<PyProvenanceAtom>()?;
    m.add_class::<PyPremiseRef>()?;
    m.add_class::<PyDerivationStep>()?;
    m.add_class::<PyProvenanceNode>()?;
    m.add_class::<PyWhyProvenanceDag>()?;

    m.add_function(wrap_pyfunction!(lookup_symbol, m)?)?;
    m.add_function(wrap_pyfunction!(intern_symbol, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_symbol, m)?)?;
    Ok(())
}
