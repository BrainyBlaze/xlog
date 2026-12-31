//! Demand-driven explanations for an evaluated relation session.

use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyxlog_provenance::{
    explanation_limits, ExplanationTarget, PyWhyProvenanceDag, DEFAULT_MAX_DERIVATIONS_PER_ATOM,
};
use xlog_gpu::provenance::{ExplainLimits, GpuProvenanceSession};

use super::{logic_error, LogicRelationSession};

impl LogicRelationSession {
    fn proof_session(&self, py: Python<'_>) -> PyResult<GpuProvenanceSession<'_>> {
        let snapshot = self.evaluated_snapshot()?;
        let program = &self.program;
        let provider = &self.provider;
        let base = &self.relation_store;
        py.detach(|| program.provenance_session(provider, base, snapshot))
            .map_err(|error| logic_error(py, error))
    }
}

fn parse_target(
    py: Python<'_>,
    session: &GpuProvenanceSession<'_>,
    predicate: &str,
    tuple: &Bound<'_, PyAny>,
) -> PyResult<ExplanationTarget> {
    let schema = session.schema(predicate).ok_or_else(|| {
        PyKeyError::new_err(format!("Cannot explain unknown predicate '{predicate}'"))
    })?;
    ExplanationTarget::parse(py, predicate, tuple, schema)
}

fn explain_target(
    py: Python<'_>,
    session: &mut GpuProvenanceSession<'_>,
    target: ExplanationTarget,
    limits: ExplainLimits,
) -> PyResult<PyWhyProvenanceDag> {
    target.explain(py, |name, values| {
        py.detach(|| session.explain_with_limits(name, values, limits))
            .map_err(|error| logic_error(py, error))
    })
}

#[pymethods]
impl LogicRelationSession {
    /// Build a host proof graph for one typed tuple in the evaluated snapshot.
    #[pyo3(
        signature = (
            predicate,
            tuple,
            max_depth = 16,
            max_derivations_per_atom = DEFAULT_MAX_DERIVATIONS_PER_ATOM,
            max_nodes = None,
        ),
        text_signature = "($self, predicate, tuple, max_depth=16, max_derivations_per_atom=16, max_nodes=None)",
    )]
    fn explain(
        &self,
        py: Python<'_>,
        predicate: &str,
        tuple: &Bound<'_, PyAny>,
        max_depth: usize,
        max_derivations_per_atom: usize,
        max_nodes: Option<usize>,
    ) -> PyResult<PyWhyProvenanceDag> {
        let limits = explanation_limits(max_depth, max_derivations_per_atom, max_nodes)?;
        let mut session = self.proof_session(py)?;
        let target = parse_target(py, &session, predicate, tuple)?;
        explain_target(py, &mut session, target, limits)
    }

    /// Explain (predicate, tuple) pairs in order, sharing relation downloads for this call.
    /// Each target has independent depth, derivation and node limits.
    #[pyo3(
        signature = (
            targets,
            max_depth = 16,
            max_derivations_per_atom = DEFAULT_MAX_DERIVATIONS_PER_ATOM,
            max_nodes = None,
        ),
        text_signature = "($self, targets, max_depth=16, max_derivations_per_atom=16, max_nodes=None)",
    )]
    fn explain_many(
        &self,
        py: Python<'_>,
        targets: &Bound<'_, PyAny>,
        max_depth: usize,
        max_derivations_per_atom: usize,
        max_nodes: Option<usize>,
    ) -> PyResult<Vec<PyWhyProvenanceDag>> {
        let limits = explanation_limits(max_depth, max_derivations_per_atom, max_nodes)?;
        let mut session = self.proof_session(py)?;
        // Validate the entire request before the first relation download.
        let mut parsed = Vec::new();
        for pair in targets.try_iter()? {
            let (predicate, tuple) = pair?.extract::<(String, Bound<'_, PyAny>)>()?;
            parsed.push(parse_target(py, &session, &predicate, &tuple)?);
        }
        parsed
            .into_iter()
            .map(|target| explain_target(py, &mut session, target, limits))
            .collect()
    }
}
