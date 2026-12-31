//! Frozen Python snapshots of on-demand explanations.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use xlog_provenance::{
    DerivationStep as NativeDerivationStep, PremiseKind, PremiseRef as NativePremiseRef,
    ProvenanceAtom as NativeProvenanceAtom, ProvenanceNode as NativeProvenanceNode, TruthValue,
    WhyProvenanceDag as NativeWhyProvenanceDag,
};

use crate::tuple_to_py;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "DEFAULT_MAX_DERIVATIONS_PER_ATOM",
        crate::DEFAULT_MAX_DERIVATIONS_PER_ATOM,
    )?;
    m.add_class::<PyProvenanceAtom>()?;
    m.add_class::<PyPremiseRef>()?;
    m.add_class::<PyDerivationStep>()?;
    m.add_class::<PyProvenanceNode>()?;
    m.add_class::<PyWhyProvenanceDag>()?;
    Ok(())
}

pub fn truth_value_str(truth: TruthValue) -> &'static str {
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
pub struct PyWhyProvenanceDag {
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
    pub(super) fn from_native(py: Python<'_>, dag: &NativeWhyProvenanceDag) -> PyResult<Self> {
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

    pub(super) fn false_uninterned(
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
