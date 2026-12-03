//! Cold learning-phase recipe and process resource observer bindings.

use super::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods};
use xlog_cuda::{
    SemanticLearningCopyReset, SemanticLearningPhase, SemanticLearningPhaseTransition,
};

mod resource_observer;
#[cfg(feature = "semantic-policy")]
pub(super) use resource_observer::ResourceObserver;
pub(crate) use resource_observer::{
    register_process_resource_observer, resource_observer_device_certificate,
};

fn phase(value: &str) -> PyResult<SemanticLearningPhase> {
    match value {
        "alignment" => Ok(SemanticLearningPhase::Alignment),
        "fast" => Ok(SemanticLearningPhase::Fast),
        "consolidation" => Ok(SemanticLearningPhase::Consolidation),
        _ => Err(invalid(
            "learning phase must be alignment, fast or consolidation",
        )),
    }
}

fn phase_name(value: SemanticLearningPhase) -> &'static str {
    match value {
        SemanticLearningPhase::Alignment => "alignment",
        SemanticLearningPhase::Fast => "fast",
        SemanticLearningPhase::Consolidation => "consolidation",
    }
}

/// Complete producer recipe; constructing it grants no acceptance or execution.
#[pyclass(
    name = "SemanticLearningPhaseRecipe",
    module = "pyxlog._native",
    frozen
)]
pub(crate) struct PySemanticLearningPhaseRecipe {
    inner: SemanticLearningPhaseTransition,
}

#[pymethods]
impl PySemanticLearningPhaseRecipe {
    #[new]
    #[pyo3(signature = (*, source, target, phase_index, completed_updates_index, views))]
    fn new(
        source: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        phase_index: &Bound<'_, PyAny>,
        completed_updates_index: &Bound<'_, PyAny>,
        views: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let source = phase(ColdValue::read(source, &mut 128, 0)?.text()?)?;
        let target = phase(ColdValue::read(target, &mut 128, 0)?.text()?)?;
        let phase_index = ColdValue::read(phase_index, &mut 128, 0)?.unsigned()?;
        let completed_updates_index =
            ColdValue::read(completed_updates_index, &mut 128, 0)?.unsigned()?;
        let values = ColdValue::read(views, &mut (16 * 1024 * 1024), 0)?;
        let recipe = values
            .sequence()?
            .iter()
            .map(|value| {
                let fields = value.fields(5)?;
                let role = fields[0].unsigned()?;
                let index = fields[1].unsigned()?;
                let source_role = fields[3].unsigned()?;
                let source_index = fields[4].unsigned()?;
                Ok(match fields[2].text()? {
                    "preserve" if source_role == 0 && source_index == 0 => {
                        SemanticLearningCopyReset::Preserve { role, index }
                    }
                    "zero" if source_role == 0 && source_index == 0 => {
                        SemanticLearningCopyReset::Zero { role, index }
                    }
                    "master-from-effective" if role == 21 => {
                        SemanticLearningCopyReset::MasterFromEffective {
                            index,
                            effective_role: source_role,
                            effective_index: source_index,
                        }
                    }
                    "phase"
                        if role == 23
                            && index == phase_index
                            && source_role == 0
                            && source_index == 0 =>
                    {
                        SemanticLearningCopyReset::Phase { index }
                    }
                    _ => {
                        return Err(invalid(
                            "copy/reset view has an invalid operation or unused source fields",
                        ));
                    }
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            inner: SemanticLearningPhaseTransition {
                source,
                target,
                phase_index,
                completed_updates_index,
                recipe,
                admission: None,
            },
        })
    }

    #[getter]
    fn recipe_digest(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.recipe_digest().as_bytes()).unbind()
    }

    #[getter]
    fn source(&self) -> &'static str {
        phase_name(self.inner.source)
    }

    #[getter]
    fn target(&self) -> &'static str {
        phase_name(self.inner.target)
    }

    #[getter]
    fn phase_index(&self) -> u64 {
        self.inner.phase_index
    }

    #[getter]
    fn completed_updates_index(&self) -> u64 {
        self.inner.completed_updates_index
    }

    #[getter]
    fn views(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        PyTuple::new(
            py,
            self.inner.recipe.iter().map(|operation| match *operation {
                SemanticLearningCopyReset::Preserve { role, index } => {
                    (role, index, "preserve", 0, 0)
                }
                SemanticLearningCopyReset::Zero { role, index } => (role, index, "zero", 0, 0),
                SemanticLearningCopyReset::Phase { index } => (23, index, "phase", 0, 0),
                SemanticLearningCopyReset::MasterFromEffective {
                    index,
                    effective_role,
                    effective_index,
                } => (
                    21,
                    index,
                    "master-from-effective",
                    effective_role,
                    effective_index,
                ),
            }),
        )
        .map(Bound::unbind)
    }
}
