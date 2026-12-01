use super::*;
use learning_phase::cold_model_work::{ColdCallbackScope, PySemanticColdModelWork};

#[derive(Clone, Copy, PartialEq, Eq)]
struct InitialPrefillGeometry {
    source: [u64; 5],
    model_generation: u64,
    memory_capacity_bytes: u64,
    other_external_cuda_bytes: u64,
    model_work_capacity: Option<usize>,
}

pub(super) struct InitialPrefillPreparation {
    task_use: Py<PySemanticTransitionTaskUse>,
    scope: Arc<()>,
    geometry: InitialPrefillGeometry,
    layout: SemanticInitialSourceLayout,
    prepare_callback: Py<PyAny>,
    initialize_callback: Py<PyAny>,
    work: Option<Py<PySemanticColdModelWork>>,
    prepared: Option<Py<PyAny>>,
    _external_preparation: Option<Py<PyAny>>,
    stage: Option<Py<PySemanticInitialPrefillStage>>,
    result: Option<Py<PyAny>>,
    joined: bool,
    executing: bool,
    prepare_entered: bool,
    initialize_entered: bool,
    failed: bool,
}

impl TaskUseState {
    fn begin_initial_prefill_preparation(&mut self, scope: Arc<()>) -> PyResult<Arc<()>> {
        if !matches!(self.phase, TaskUsePhase::Imported) {
            return Err(invalid(
                "initial preparation requires its original imported task",
            ));
        }
        self.phase = TaskUsePhase::InitialPrefillPreparing {
            scope: Arc::clone(&scope),
        };
        Ok(scope)
    }

    fn begin_prepared_initial_prefill(&mut self, scope: &Arc<()>) -> PyResult<()> {
        if !matches!(&self.phase, TaskUsePhase::InitialPrefillPreparing { scope: original }
            if Arc::ptr_eq(original, scope))
        {
            return Err(invalid("initial preparation lost its original task scope"));
        }
        self.phase = TaskUsePhase::InitialPrefill {
            scope: Arc::clone(scope),
        };
        Ok(())
    }
}

impl PySemanticTransitionSession {
    pub(super) fn require_initial_prefill_idle(&self) -> PyResult<()> {
        let retained = self
            .initial_prefill_preparation
            .lock()
            .map_err(|_| invalid("initial prefill custody mutex is poisoned"))?;
        if let Some(original) = retained.as_ref() {
            if original
                .lock()
                .map_err(|_| invalid("initial prefill custody mutex is poisoned"))?
                .executing
            {
                return Err(invalid(
                    "terminal release cannot interrupt original initial preparation",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn require_initial_prefill_joined(
        &self,
        py: Python<'_>,
        task_use: &PySemanticTransitionTaskUse,
    ) -> PyResult<()> {
        let retained = self
            .initial_prefill_preparation
            .lock()
            .map_err(|_| invalid("initial prefill custody mutex is poisoned"))?;
        if let Some(original) = retained.as_ref() {
            let original = original
                .lock()
                .map_err(|_| invalid("initial prefill custody mutex is poisoned"))?;
            if std::ptr::eq(&*original.task_use.borrow(py), task_use)
                && (!original.joined || original.executing || original.failed)
            {
                return Err(invalid(
                    "parent binding requires the original completed initial preparation join",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn take_initial_prefill_preparation(
        &self,
        py: Python<'_>,
        issuance: Option<&TaskIssuance>,
    ) -> Option<Arc<Mutex<InitialPrefillPreparation>>> {
        {
            let mut retained = self
                .initial_prefill_preparation
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let same_task = retained.as_ref().is_some_and(|original| {
                let original = original
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .task_use
                    .borrow(py)
                    .issuance
                    .clone();
                issuance.is_none_or(|issuance| original.same_as(issuance))
            });
            if same_task {
                retained.take()
            } else {
                None
            }
        }
    }
}

impl PySemanticInitialPrefillStage {
    fn bind_external_memory(&self, py: Python<'_>, slab: &Bound<'_, PyAny>) -> PyResult<()> {
        self.require_active(py)?;
        let session = self.session.borrow(py);
        let _operation = TensorProducerOperation::begin(&session)?;
        let stream = session
            .owner()?
            .initial_prefill_external_stream(&self.lease)
            .map_err(xlog_err)?;
        let check = || self.require_active(py);
        validate_producer_device_guarded(slab, session.device_ordinal, &check)?;
        let slab = crate::dlpack_from_py_for_stream_guarded(
            slab,
            i64::try_from(stream)
                .map_err(|_| invalid("consumer stream exceeds DLPack address space"))?,
            &check,
        )?;
        check()?;
        let bound = session
            .owner()?
            .bind_initial_prefill_external_memory(&self.lease, slab)
            .map_err(xlog_err);
        bound
    }
}

#[pymethods]
impl PySemanticTransitionTaskUse {
    /// Prepare and initialize one original pre-parent model invocation. Retain
    /// both callback objects across Pending; a retry joins, never calls them again.
    /// With `model_work_capacity=0`, preparation receives the concrete stream and
    /// returns `(preparation, slab_backing)` for the fixed CUDA pool.
    #[pyo3(signature = (prepare_callback, initialize_callback, *, prefix_capacity, feedback_capacity, max_position, pad_token, provenance_capacity_records, model_generation, memory_capacity_bytes, other_external_cuda_bytes, model_work_capacity=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "the original prefill binds source, model and memory geometry"
    )]
    fn prepare_initial_prefill(
        slf: Py<Self>,
        py: Python<'_>,
        prepare_callback: Py<PyAny>,
        initialize_callback: Py<PyAny>,
        prefix_capacity: u64,
        feedback_capacity: u64,
        max_position: u64,
        pad_token: u64,
        provenance_capacity_records: u64,
        model_generation: u64,
        memory_capacity_bytes: u64,
        other_external_cuda_bytes: u64,
        model_work_capacity: Option<usize>,
    ) -> PyResult<(Py<PySemanticInitialPrefillStage>, Py<PyAny>)> {
        if !prepare_callback.bind(py).is_callable() || !initialize_callback.bind(py).is_callable() {
            return Err(invalid(
                "initial prefill requires two original callable owners",
            ));
        }
        if model_work_capacity.is_some_and(|capacity| capacity != 0) {
            return Err(invalid(
                "initial prefill accepts zero capacity or the original callback-defined work layout",
            ));
        }
        let external = model_work_capacity == Some(0);
        let issued = slf.borrow(py);
        let session = issued.session.borrow(py);
        session.require_creator()?;
        if issued.frozen_model_context.load(Ordering::Acquire) {
            return Err(invalid(
                "context initial prefill requires its original continuation",
            ));
        }
        issued.require_identity(&*session.owner()?)?;
        let geometry = InitialPrefillGeometry {
            source: [
                prefix_capacity,
                feedback_capacity,
                max_position,
                pad_token,
                provenance_capacity_records,
            ],
            model_generation,
            memory_capacity_bytes,
            other_external_cuda_bytes,
            model_work_capacity,
        };
        let existing = session
            .initial_prefill_preparation
            .lock()
            .map_err(|_| invalid("initial prefill custody mutex is poisoned"))?
            .as_ref()
            .map(Arc::clone);
        let preparation = if let Some(original) = existing {
            original
        } else {
            // Layout admission drains deferred export owners. Their Python
            // finalizers may reenter; never hold callback custody across it.
            let layout = issued.checked_initial_source_layout(
                py,
                prefix_capacity,
                feedback_capacity,
                max_position,
                pad_token,
                provenance_capacity_records,
            )?;
            if layout.prefill_tokens.is_empty() || model_generation == 0 {
                return Err(invalid(
                    "initial preparation requires a nonempty original prefix and model generation",
                ));
            }
            let mut original = session
                .initial_prefill_preparation
                .lock()
                .map_err(|_| invalid("initial prefill custody mutex is poisoned"))?;
            if original.is_some() {
                return Err(invalid(
                    "initial preparation was entered during source admission",
                ));
            }
            let scope = session.initial_model_scope(&issued)?.ok_or_else(|| {
                invalid("initial preparation requires its registered original model")
            })?;
            let scope = issued.state()?.begin_initial_prefill_preparation(scope)?;
            let retained = Arc::new(Mutex::new(InitialPrefillPreparation {
                task_use: slf.clone_ref(py),
                scope,
                geometry,
                layout,
                prepare_callback: prepare_callback.clone_ref(py),
                initialize_callback: initialize_callback.clone_ref(py),
                work: None,
                prepared: None,
                _external_preparation: None,
                stage: None,
                result: None,
                joined: false,
                executing: false,
                prepare_entered: false,
                initialize_entered: false,
                failed: false,
            }));
            *original = Some(Arc::clone(&retained));
            retained
        };
        let retained = || {
            preparation
                .lock()
                .map_err(|_| invalid("initial prefill custody mutex is poisoned"))
        };
        {
            let mut original = retained()?;
            if original.task_use.as_ptr() != slf.as_ptr()
                || original.geometry != geometry
                || original.prepare_callback.as_ptr() != prepare_callback.as_ptr()
                || original.initialize_callback.as_ptr() != initialize_callback.as_ptr()
                || original.failed
                || original.executing
                || (original.prepare_entered && original.prepared.is_none())
                || (original.initialize_entered && original.result.is_none())
            {
                return Err(invalid("retain the original initial prefill callbacks, arguments and returned owners without reentry"));
            }
            match &issued.state()?.phase {
                TaskUsePhase::InitialPrefillPreparing { scope }
                | TaskUsePhase::InitialPrefill { scope }
                | TaskUsePhase::InitialPrefillReady { scope }
                    if Arc::ptr_eq(scope, &original.scope) => {}
                _ => return Err(invalid("initial preparation lost its original task phase")),
            }
            original.executing = true;
        }
        let mut native_pending = false;
        let result = (|| {
            if !external && retained()?.work.is_none() {
                let inner = session
                    .owner()?
                    .prepare_initial_prefill_cold_model_work(
                        memory_capacity_bytes,
                        other_external_cuda_bytes,
                    )
                    .map_err(xlog_err)?;
                let scope = Arc::clone(&retained()?.scope);
                let work = Py::new(
                    py,
                    PySemanticColdModelWork::new_initial_prefill(
                        issued.session.clone_ref(py),
                        slf.clone_ref(py),
                        scope,
                        inner,
                    ),
                )?;
                retained()?.work = Some(work);
            }
            let work = retained()?.work.as_ref().map(|work| work.clone_ref(py));
            if external && retained()?.stage.is_none() {
                let (scope, layout) = {
                    let original = retained()?;
                    (Arc::clone(&original.scope), original.layout.clone())
                };
                let parts = initial_source_parts(py, layout.clone())?;
                issued.state()?.begin_prepared_initial_prefill(&scope)?;
                let stage = issue_initial_prefill_stage(
                    py,
                    slf.clone_ref(py),
                    scope,
                    layout,
                    parts,
                    model_generation,
                    InitialPrefillAdmission::ExternalMemory(
                        xlog_cuda::SemanticSegmentColdCapacity {
                            segment_capacity_bytes: memory_capacity_bytes,
                            other_external_cuda_bytes,
                        },
                    ),
                )?;
                retained()?.stage = Some(stage);
            }
            let needs_preparation = retained()?.prepared.is_none();
            if let (true, Some(work)) = (needs_preparation, work.as_ref()) {
                let work_ref = work.borrow(py);
                let _callback =
                    ColdCallbackScope::enter(py, &session, &work_ref, work.clone_ref(py))?;
                retained()?.prepare_entered = true;
                let prepared = prepare_callback
                    .bind(py)
                    .call1((work.clone_ref(py),))?
                    .unbind();
                retained()?.prepared = Some(prepared);
            }
            if external && needs_preparation {
                let stage = retained()?
                    .stage
                    .as_ref()
                    .ok_or_else(|| invalid("external prefill lost its original stage"))?
                    .clone_ref(py);
                let stage = stage.borrow(py);
                let stream = session
                    .owner()?
                    .initial_prefill_external_stream(&stage.lease)
                    .map_err(xlog_err)?;
                retained()?.prepare_entered = true;
                let result = prepare_callback.bind(py).call1((stream,))?;
                retained()?._external_preparation = Some(result.clone().unbind());
                if !result.is_exact_instance_of::<PyTuple>() {
                    return Err(invalid(
                        "external prefill requires (preparation, slab_backing)",
                    ));
                }
                let result = result.cast::<PyTuple>()?;
                if result.len() != 2 {
                    return Err(invalid(
                        "external prefill requires (preparation, slab_backing)",
                    ));
                }
                let slab = result.get_item(1)?;
                retained()?.prepared = Some(result.get_item(0)?.unbind());
                stage.bind_external_memory(py, &slab)?;
            }
            if retained()?.stage.is_none() {
                let (scope, layout) = {
                    let original = retained()?;
                    (Arc::clone(&original.scope), original.layout.clone())
                };
                let parts = initial_source_parts(py, layout.clone())?;
                let original_work = work
                    .as_ref()
                    .ok_or_else(|| invalid("initial preparation lost its original native report"))?
                    .borrow(py)
                    .custody(py)?
                    .inner
                    .clone();
                issued.state()?.begin_prepared_initial_prefill(&scope)?;
                let stage = issue_initial_prefill_stage(
                    py,
                    slf.clone_ref(py),
                    scope,
                    layout,
                    parts,
                    model_generation,
                    InitialPrefillAdmission::Recorded(&original_work),
                )?;
                retained()?.stage = Some(stage);
            }
            if retained()?.result.is_none() {
                let (stage, prepared) = {
                    let original = retained()?;
                    (
                        original
                            .stage
                            .as_ref()
                            .ok_or_else(|| invalid("initial prefill lost its stage"))?
                            .clone_ref(py),
                        original
                            .prepared
                            .as_ref()
                            .ok_or_else(|| invalid("initial prefill lost its preparation"))?
                            .clone_ref(py),
                    )
                };
                let work_ref = work.as_ref().map(|work| work.borrow(py));
                let _callback = work
                    .as_ref()
                    .zip(work_ref.as_ref())
                    .map(|(work, work_ref)| {
                        ColdCallbackScope::enter(py, &session, work_ref, work.clone_ref(py))
                    })
                    .transpose()?;
                retained()?.initialize_entered = true;
                let result = initialize_callback
                    .bind(py)
                    .call1((stage, prepared))?
                    .unbind();
                retained()?.result = Some(result);
            }
            if !retained()?.joined {
                let mut owner = session.owner()?;
                let completion = if let Some(work) = &work {
                    let work_ref = work.borrow(py);
                    let custody = work_ref.custody(py)?;
                    let stream = owner
                        .cold_model_work_stream(&custody.inner)
                        .map_err(xlog_err)?;
                    let completion = owner
                        .finish_initial_prefill_cold_model_work(
                            &custody.inner,
                            &[stream],
                            xlog_cuda::SemanticColdModelWorkDisposition::Complete,
                        )
                        .map(|_| ());
                    if completion.is_err() {
                        native_pending = owner
                            .initial_prefill_cold_model_work_pending(&custody.inner)
                            .map_err(xlog_err)?;
                    }
                    completion
                } else {
                    let stage = retained()?
                        .stage
                        .as_ref()
                        .ok_or_else(|| invalid("external prefill lost its original stage"))?
                        .clone_ref(py);
                    let completion = owner.finish_initial_prefill_external(&stage.borrow(py).lease);
                    native_pending = matches!(
                        &completion,
                        Err(xlog_cuda::SemanticTransitionError::NativeCompletionPending { .. })
                    );
                    completion
                };
                match completion {
                    Ok(()) => retained()?.joined = true,
                    Err(error) => {
                        let original = xlog_err(error);
                        if !native_pending {
                            return Err(original);
                        }
                        let pending = SemanticInitialPrefillPending::new_err(
                            "retain task_use and both original callbacks, then repeat prepare_initial_prefill with the unchanged arguments; do not repeat begin, reset or forward",
                        );
                        pending.value(py).setattr("task_use", slf.bind(py))?;
                        pending
                            .value(py)
                            .setattr("prepare_callback", prepare_callback.bind(py))?;
                        pending
                            .value(py)
                            .setattr("initialize_callback", initialize_callback.bind(py))?;
                        pending.set_cause(py, Some(original));
                        return Err(pending);
                    }
                }
            }
            let original = retained()?;
            Ok((
                original
                    .stage
                    .as_ref()
                    .ok_or_else(|| invalid("initial prefill has no original stage"))?
                    .clone_ref(py),
                original
                    .result
                    .as_ref()
                    .ok_or_else(|| invalid("initial prefill has no known original result"))?
                    .clone_ref(py),
            ))
        })();
        {
            let mut original = retained()?;
            original.executing = false;
            if result.is_err() && !native_pending {
                original.failed = true;
            }
        }
        if result.is_err() && !native_pending {
            // A callback or known native failure is terminal, not a permission
            // to repeat any effect. Custody survives until the original abort join.
            if let Ok(mut owner) = session.owner() {
                owner.abort();
            }
        }
        result
    }
}
