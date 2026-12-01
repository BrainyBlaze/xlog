//! The original numerical model, retained before choosing an initial prefix.

use super::*;

#[cfg(feature = "semantic-policy")]
pub(super) struct InitialPrefillExternalMemory {
    authority: actor_refresh_program::InitialPrefillProgramAuthority,
    capacity: SemanticSegmentColdCapacity,
    pub(super) slab: Option<PreparedSemanticTensor>,
    joined: bool,
}

#[cfg(feature = "semantic-policy")]
impl InitialPrefillExternalMemory {
    pub(super) fn is_bound(&self) -> bool {
        self.slab.is_some()
    }

    pub(super) fn is_joined(&self) -> bool {
        self.joined
    }

    fn require_budget(
        &self,
        owned_bytes: u64,
        slab_bytes: u64,
    ) -> Result<(), SemanticTransitionError> {
        let peak = owned_bytes
            .checked_add(self.capacity.other_external_cuda_bytes)
            .and_then(|bytes| bytes.checked_add(slab_bytes))
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        if peak > self.authority.budget[1] || self.authority.budget[2] == 0 {
            return Err(publication_input_error(
                "external initial prefill exceeds its original memory or invocation allowance",
            ));
        }
        Ok(())
    }
}

#[cfg(feature = "semantic-policy")]
impl SemanticTransitionSession {
    /// Admit the original prefill and its physical model reserve on the session stream.
    pub fn begin_initial_prefill_with_external_memory(
        &mut self,
        layout: SemanticInitialSourceLayout,
        model_generation: u64,
        capacity: SemanticSegmentColdCapacity,
    ) -> Result<SemanticInitialPrefillLease, SemanticTransitionError> {
        self.ensure_rebindable_with_prefill()?;
        self.require_initial_model_origin(self.initial_model.as_ref().ok_or_else(|| {
            publication_input_error("initial preparation requires its registered original model")
        })?)?;
        capacity.external_floor()?;
        let authority = self.initial_prefill_program_authority(
            capacity.segment_capacity_bytes,
            capacity.other_external_cuda_bytes,
        )?;
        let memory = InitialPrefillExternalMemory {
            authority,
            capacity,
            slab: None,
            joined: false,
        };
        memory.require_budget(
            self.provider.memory().allocated_bytes(),
            capacity.segment_capacity_bytes,
        )?;
        let lease = self.begin_initial_prefill(layout, model_generation)?;
        let stage = self
            .initial_prefill
            .as_mut()
            .expect("original prefill stage");
        stage.consumer_stream = Some(self.stream.cu_stream() as u64);
        stage.external_memory = Some(memory);
        Ok(lease)
    }

    fn original_external_prefill(
        &self,
        lease: &SemanticInitialPrefillLease,
    ) -> Result<&InitialPrefillStage, SemanticTransitionError> {
        let stage = self
            .initial_prefill
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let memory = stage
            .external_memory
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        self.require_initial_prefill_program_authority(&memory.authority)?;
        if !Arc::ptr_eq(&self.publication_issuer, &lease.issuer)
            || !Arc::ptr_eq(&stage.scope, &lease.scope)
            || self.publication.is_some()
            || stage.task_epoch != self.task_epoch
            || self.task_evaluation_identity() != Some(stage.task_identity)
            || stage.consumer_stream != Some(self.stream.cu_stream() as u64)
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        Ok(stage)
    }

    /// Return the concrete CUDA stream of the admitted original prefill.
    pub fn initial_prefill_external_stream(
        &self,
        lease: &SemanticInitialPrefillLease,
    ) -> Result<u64, SemanticTransitionError> {
        let stage = self.original_external_prefill(lease)?;
        stage
            .consumer_stream
            .ok_or(SemanticTransitionError::ObservationMismatch)
    }

    /// Retain the actual UInt8 backing allocation before entering the model.
    pub fn bind_initial_prefill_external_memory(
        &mut self,
        lease: &SemanticInitialPrefillLease,
        slab: DlpackManagedTensor,
    ) -> Result<(), SemanticTransitionError> {
        self.ensure_quiescent()?;
        let stage = self.original_external_prefill(lease)?;
        let memory = stage
            .external_memory
            .as_ref()
            .expect("external prefill owner");
        if memory.is_bound() || stage.model_content.is_some() {
            return Err(publication_input_error(
                "initial prefill memory can bind only before its original model",
            ));
        }
        let bytes = memory.capacity.segment_capacity_bytes;
        let slab = SemanticTensorInput {
            layout: SemanticTensorLayout {
                role: 0,
                index: 0,
                element_bytes: 1,
                scalar_type: 1,
                rank: 1,
                logical_axis: u64::MAX,
                dimensions: [bytes, 0, 0, 0],
                strides_bytes: [1, 0, 0, 0],
            },
            logical_begin: 0,
            logical_end: 0,
            tensor: slab,
            native_allocation: None,
        };
        let mut slabs = prepare_semantic_tensors(&self.provider, vec![slab])?;
        let slab = slabs.pop().expect("one original prefill reserve");
        let (_, reserved) = accounted_tensor_allocations(&[], &slab)?;
        memory.require_budget(self.provider.memory().allocated_bytes(), reserved)?;
        self.initial_prefill
            .as_mut()
            .expect("original prefill stage")
            .external_memory
            .as_mut()
            .expect("external prefill owner")
            .slab = Some(slab);
        Ok(())
    }

    /// Join the admitted provider stream after its original input and output hooks.
    pub fn finish_initial_prefill_external(
        &mut self,
        lease: &SemanticInitialPrefillLease,
    ) -> Result<(), SemanticTransitionError> {
        let stage = self.original_external_prefill(lease)?;
        let memory = stage
            .external_memory
            .as_ref()
            .expect("external prefill owner");
        if memory.joined {
            return Ok(());
        }
        let slab = memory
            .slab
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if stage.input.is_none() || stage.model_content.is_none() || stage.output_content.is_none()
        {
            return Err(publication_input_error(
                "initial prefill needs its completed original model input and outputs",
            ));
        }
        let (_, reserved) = accounted_tensor_allocations(&[], slab)?;
        memory.require_budget(self.provider.memory().allocated_bytes(), reserved)?;
        self.stream
            .context()
            .bind_to_thread()
            .and_then(|_| self.stream.synchronize())
            .map_err(|error| {
                let error = native_runtime_error("original external prefill stream join", error);
                if cold_model_work::cold_completion_is_pending(&error) {
                    SemanticTransitionError::NativeCompletionPending {
                        operation: "original external prefill stream join",
                    }
                } else {
                    error
                }
            })?;
        self.initial_prefill
            .as_mut()
            .expect("original prefill stage")
            .external_memory
            .as_mut()
            .expect("external prefill owner")
            .joined = true;
        Ok(())
    }
}

pub(super) struct InitialModelContent {
    task_identity: Identity256,
    task_epoch: u64,
    generation: u64,
    record: SemanticStateRecord,
    layout: SemanticModelContractLayout,
    memory: ModelMemoryGeometry,
    pub(super) model: Option<InitialPrefillTensorOwners>,
    producer_stream: u64,
    ready_event: cudarc::driver::CudaEvent,
}

fn same_roster<'a>(
    original: &InitialPrefillTensorOwners,
    actual: impl Iterator<Item = &'a PreparedSemanticTensor>,
) -> bool {
    let actual = actual.collect::<Vec<_>>();
    original.tensors.len() == actual.len()
        && original
            .tensors
            .iter()
            .zip(actual)
            .all(|(expected, actual)| same_tensor_content_owner(expected, actual))
}

impl SemanticTransitionSession {
    /// Retain one complete, actual model before either empty-prefix binding or
    /// prefill. The first version belongs to these owners, independently of the
    /// optimizer's update count. Publication later finalizes its model identity.
    pub fn bind_initial_model_content(
        &mut self,
        record: SemanticStateRecord,
        layout: SemanticModelContractLayout,
        tensors: Vec<SemanticTensorInput>,
        mut memory: SemanticModelMemory,
        consumer_stream: u64,
    ) -> Result<u64, SemanticTransitionError> {
        let model_count = tensors.len();
        let mut inputs = tensors;
        inputs.append(&mut memory.allocations);
        let inputs = complete_tensor_handoff(&self.provider, inputs)?;
        self.ensure_rebindable_with_prefill()?;
        #[cfg(feature = "semantic-policy")]
        if self.model_context_continuation.is_some() {
            return Err(publication_input_error("model continuation retains its selected source instead of issuing an initial version"));
        }
        dlpack_consumer_stream(consumer_stream)?;
        let task_identity = self
            .task_evaluation_identity()
            .ok_or(SemanticTransitionError::NotBound)?;
        if self.publication.is_some()
            || record.role != SemanticStateRole::ModelContract
            || record.index != 0
            || record.bytes.len() > record.capacity_bytes
            || model_count == 0
            || inputs[..model_count]
                .iter()
                .any(|tensor| !matches!(tensor.layout.role, 18..=25))
        {
            return Err(publication_input_error(
                "initial model requires an unpublished task and its complete model contract and owners",
            ));
        }
        layout.validate(record.bytes.len() as u64)?;
        for (offset, length) in [
            (layout.schema_digest_offset, 32),
            (layout.generation_offset, 8),
            (layout.identity_offset, 32),
        ] {
            if record.bytes[offset as usize..(offset + length) as usize]
                .iter()
                .any(|byte| *byte != 0)
            {
                return Err(publication_input_error(
                    "initial model contract must reserve native digest, generation and identity outputs",
                ));
            }
        }
        let mut prepared = prepare_semantic_tensors(&self.provider, inputs)?;
        let allocations = prepared.split_off(model_count);
        let geometry =
            prepare_model_memory(&allocations, memory.storages, memory.views, &prepared)?;
        prepared.extend(allocations);
        validate_content_coordinates_after(
            prepared
                .iter()
                .map(|tensor| (tensor.layout.role, tensor.layout.index)),
            model_count,
        )?;
        if let Some(original) = &self.initial_model {
            self.require_initial_model_origin(original)?;
            let owners = original.model.as_ref().or_else(|| {
                self.initial_prefill
                    .as_ref()
                    .and_then(|stage| stage.model_content.as_ref())
            });
            if original.record.bytes != record.bytes
                || original.record.capacity_bytes != record.capacity_bytes
                || original.layout != layout
                || original.memory != geometry
                || original.producer_stream != consumer_stream
                || owners.is_none_or(|owners| !same_roster(owners, prepared.iter()))
            {
                return Err(publication_input_error(
                    "initial model cannot replace its original contract or tensor owners",
                ));
            }
            return Ok(original.generation);
        }
        if self.initial_prefill.is_some() || !self.model_owners.is_empty() {
            return Err(publication_input_error(
                "initial model must precede prefill and selected model ownership",
            ));
        }
        let generation = 1;
        let ready_event = self
            .stream
            .context()
            .new_event(None)
            .map_err(|error| runtime_error("initial model ready event", error))?;
        self.initial_model = Some(InitialModelContent {
            task_identity,
            task_epoch: self.task_epoch,
            generation,
            record,
            layout,
            memory: geometry,
            model: Some(InitialPrefillTensorOwners { tensors: prepared }),
            producer_stream: consumer_stream,
            ready_event,
        });
        let result = self
            .order_tensor_producer_inputs(consumer_stream)
            .and_then(|()| {
                let original = self.initial_model.as_ref().expect("original model");
                self.record_content_guard_event(&original.ready_event, consumer_stream)
            });
        if result.is_err() {
            self.poisoned = true;
        }
        result.map(|()| generation)
    }

    pub(super) fn require_initial_model_origin(
        &self,
        original: &InitialModelContent,
    ) -> Result<(), SemanticTransitionError> {
        if original.task_epoch != self.task_epoch
            || self.task_evaluation_identity() != Some(original.task_identity)
        {
            return Err(publication_input_error(
                "initial model belongs to another original task",
            ));
        }
        Ok(())
    }

    pub(super) fn require_initial_model_generation(
        &self,
        generation: u64,
    ) -> Result<(), SemanticTransitionError> {
        if let Some(original) = &self.initial_model {
            self.require_initial_model_origin(original)?;
            if original.generation != generation {
                return Err(publication_input_error(
                    "prefill changed its original model generation",
                ));
            }
            return Ok(());
        }
        #[cfg(feature = "semantic-policy")]
        if let Some(original) = &self.model_context_continuation {
            let source = SemanticModelContextContinuation {
                inner: Arc::clone(original),
            };
            if source.model_parent_coordinates(self)?.0 == generation {
                return Ok(());
            }
        }
        Err(publication_input_error(
            "prefill requires its registered original model version",
        ))
    }

    pub(super) fn take_initial_model_for_prefill(
        &mut self,
        actual: &[PreparedSemanticTensor],
        consumer_stream: u64,
    ) -> Result<InitialPrefillTensorOwners, SemanticTransitionError> {
        let Some(original) = &self.initial_model else {
            return Err(publication_input_error(
                "prefill requires its registered original model owners",
            ));
        };
        self.require_initial_model_origin(original)?;
        if original
            .model
            .as_ref()
            .is_none_or(|model| !same_roster(model, actual.iter()))
        {
            return Err(publication_input_error(
                "prefill changed its original model tensor owners",
            ));
        }
        // Registration precedes allocation of the prefill execution domain.
        // Join its fixed producer-ready event on that actual consumer stream;
        // recording the producer again could include unrelated later writes.
        if let Err(error) = self.wait_content_guard_event(&original.ready_event, consumer_stream) {
            self.poisoned = true;
            return Err(error);
        }
        self.initial_model
            .as_mut()
            .expect("original model")
            .model
            .take()
            .ok_or_else(|| publication_input_error("initial model owners already joined prefill"))
    }

    pub(super) fn join_initial_model_parent(
        &self,
        parent: &SemanticParentBinding,
        memory: &ModelMemoryGeometry,
        tensors: &[PreparedSemanticTensor],
        allocations: &[PreparedSemanticTensor],
        #[cfg(feature = "semantic-policy")] continuation: Option<&SemanticModelContextContinuation>,
    ) -> Result<(), SemanticTransitionError> {
        let Some(original) = &self.initial_model else {
            #[cfg(feature = "semantic-policy")]
            if let Some(continuation) = continuation {
                return continuation.inner.require_parent_binding(
                    self,
                    parent,
                    memory,
                    tensors,
                    allocations,
                );
            }
            return Err(publication_input_error(
                "fresh parent requires its registered original model",
            ));
        };
        #[cfg(feature = "semantic-policy")]
        if continuation.is_some() {
            return Err(publication_input_error(
                "initial model cannot replace a selected model continuation",
            ));
        }
        self.require_initial_model_origin(original)?;
        let owners = original.model.as_ref().or_else(|| {
            self.initial_prefill
                .as_ref()
                .and_then(|stage| stage.model_content.as_ref())
        });
        let records = parent
            .records
            .iter()
            .filter(|record| record.role == SemanticStateRole::ModelContract)
            .collect::<Vec<_>>();
        if parent.model_generation != original.generation
            || u64::from(parent.rng.model_generation) != original.generation
            || parent.model_contract_layout != original.layout
            || *memory != original.memory
            || records.len() != 1
            || records[0].index != 0
            || records[0].bytes != original.record.bytes
            || records[0].capacity_bytes != original.record.capacity_bytes
            || owners.is_none_or(|model| {
                !same_roster(
                    model,
                    tensors
                        .iter()
                        .filter(|tensor| matches!(tensor.layout.role, 18..=25))
                        .chain(allocations),
                )
            })
        {
            return Err(publication_input_error(
                "parent changed its original model version, contract or tensor owners",
            ));
        }
        Ok(())
    }
}
