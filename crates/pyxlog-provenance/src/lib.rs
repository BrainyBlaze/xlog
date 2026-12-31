//! Shared data conversion for the CPU and GPU Python extensions.

mod dag;
mod tuples;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use xlog_core::Schema;
use xlog_provenance::{ExplainLimits, ScalarValue, WhyProvenanceDag};

pub use dag::{register, truth_value_str, PyWhyProvenanceDag};
pub use tuples::{parse_py_tuple, tuple_to_py, ParsedTuple, SymbolMode};
pub use xlog_provenance::DEFAULT_MAX_DERIVATIONS_PER_ATOM;

/// Validate Python limits before reading any relation.
pub fn explanation_limits(
    max_depth: usize,
    max_derivations_per_atom: usize,
    max_nodes: Option<usize>,
) -> PyResult<ExplainLimits> {
    if max_derivations_per_atom == 0 {
        return Err(PyValueError::new_err(
            "max_derivations_per_atom must be >= 1",
        ));
    }
    if max_nodes == Some(0) {
        return Err(PyValueError::new_err("max_nodes must be >= 1"));
    }
    Ok(ExplainLimits {
        max_depth,
        max_derivations_per_atom,
        max_nodes: max_nodes.unwrap_or(usize::MAX),
    })
}

/// A validated request. Parsing uses only the existing symbol table.
pub struct ExplanationTarget {
    predicate: String,
    arguments: ParsedTuple,
}

impl ExplanationTarget {
    pub fn parse(
        py: Python<'_>,
        predicate: &str,
        tuple: &Bound<'_, PyAny>,
        schema: &Schema,
    ) -> PyResult<Self> {
        let arguments = parse_py_tuple(
            py,
            tuple,
            predicate,
            schema,
            SymbolMode::ReadOnlyLookup,
            true,
        )?;
        Ok(Self {
            predicate: predicate.to_owned(),
            arguments,
        })
    }

    /// A missing symbol cannot occur in the snapshot and needs no backend query.
    pub fn explain(
        self,
        py: Python<'_>,
        expand: impl FnOnce(&str, &[ScalarValue]) -> PyResult<WhyProvenanceDag>,
    ) -> PyResult<PyWhyProvenanceDag> {
        match self.arguments {
            ParsedTuple::Present(values) => {
                let dag = expand(&self.predicate, &values)?;
                PyWhyProvenanceDag::from_native(py, &dag)
            }
            ParsedTuple::MissingSymbol {
                py_values,
                formatted_args,
            } => {
                PyWhyProvenanceDag::false_uninterned(py, self.predicate, py_values, formatted_args)
            }
        }
    }
}
