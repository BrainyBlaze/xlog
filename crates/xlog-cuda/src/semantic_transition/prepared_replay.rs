//! Private original-step custody. Only canonical cold replay material escapes.

use super::*;

// The complete immutable world binding is already retained by the parent.
const SUCCESSOR_CUSTODY_ROLES: [u64; 11] = [2, 14, 27, 28, 30, 31, 32, 33, 39, 48, 60];

/// Canonical replay roots belonging to one original completed Proposal.
#[cfg(feature = "semantic-policy")]
pub struct SemanticCompletedReplayMaterials<B = Vec<u8>> {
    pub predecessor: SemanticPublishedIdentity,
    pub successor: SemanticPublishedIdentity,
    pub parent: B,
    pub provenance: B,
    pub evidence: B,
    /// Canonical absent-prefill section for a late predecessor checkpoint.
    pub checkpoint_initial_prefill: B,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct ReplayCopyRow {
    pub(super) role: u64,
    pub(super) index: u64,
    pub(super) model: u64,
    pub(super) slots: [u64; 2],
    pub(super) offsets: [u64; 2],
    pub(super) bytes: [u64; 2],
    pub(super) destination: u64,
    pub(super) capacity: u64,
}

// SAFETY: fixed integer-only device ABI; no host references or drop state.
unsafe impl DeviceRepr for ReplayCopyRow {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct ReplayCopyDescriptor {
    pub(super) rows: u64,
    pub(super) count: u64,
    pub(super) bank: u64,
    pub(super) directory: u64,
    pub(super) directory_count: u64,
    pub(super) arena: u64,
    pub(super) arena_words: u64,
    pub(super) actual: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct PreparedReplayDescriptor {
    pub(super) parent: ReplayCopyDescriptor,
    pub(super) successor: ReplayCopyDescriptor,
}

struct ReplaySnapshot {
    rows: TrackedCudaSlice<ReplayCopyRow>,
    plan: Vec<ReplayCopyRow>,
    bank: TrackedCudaSlice<PublicationBank>,
    directory: TrackedCudaSlice<PublicationRange>,
    backings: Vec<PublicationAllocation>,
    _model_owners: Vec<Arc<ModelGenerationOwner>>,
    arena: Option<TrackedCudaSlice<u64>>,
    actual: TrackedCudaSlice<u64>,
}

pub(super) struct PreparedReplayCustody {
    parent: ReplaySnapshot,
    successor: ReplaySnapshot,
    input_bindings: TrackedCudaSlice<PublicationStepInput>,
    input_views: BTreeMap<(u64, u64), (DeviceMemoryView<u8>, SemanticTensorLayout)>,
    original_inputs: Arc<PreparedStepInputs>,
    measure_status: [Option<DeviceMemoryView<u64>>; 2],
    copy: CudaFunction,
    #[cfg(feature = "semantic-policy")]
    learning_phases: Vec<SemanticLearningPhaseRecord>,
    #[cfg(feature = "semantic-policy")]
    checkpoint_native_digest: Option<Identity256>,
    #[cfg(feature = "semantic-policy")]
    pub(super) checkpoint_child: Option<SemanticCompletedStepWitnessMaterial>,
}

fn replay_plan(
    storage: &PublicationStorage,
    parent: bool,
    model_slots: &[[usize; 2]],
) -> Result<Vec<ReplayCopyRow>, SemanticTransitionError> {
    let mut rows = Vec::new();
    if parent {
        for (index, slots) in model_slots.iter().enumerate() {
            rows.push(ReplayCopyRow {
                index: index as u64,
                model: if storage.allocations[slots[0]].immutable() && slots[0] == slots[1] {
                    2
                } else {
                    1
                },
                slots: slots.map(|slot| slot as u64),
                bytes: slots.map(|slot| storage.allocations[slot].len() as u64),
                ..ReplayCopyRow::default()
            });
        }
    }
    for range in &storage.bank_templates[0] {
        if matches!(range.role, 18..=25)
            || (!parent && !SUCCESSOR_CUSTODY_ROLES.contains(&range.role))
        {
            continue;
        }
        let mut row = ReplayCopyRow {
            role: range.role,
            index: range.index,
            ..ReplayCopyRow::default()
        };
        for bank in 0..2 {
            let range = storage.bank_templates[bank]
                .iter()
                .find(|item| (item.role, item.index) == (row.role, row.index))
                .ok_or(SemanticTransitionError::ObservationMismatch)?;
            let allocation = storage
                .allocations
                .get(range.storage_slot as usize)
                .ok_or(SemanticTransitionError::ObservationMismatch)?;
            let offset = usize::try_from(range.offset_bytes)
                .map_err(|_| SemanticTransitionError::ObservationMismatch)?;
            row.slots[bank] = range.storage_slot;
            row.offsets[bank] = range.offset_bytes;
            row.bytes[bank] = allocation
                .len()
                .checked_sub(offset)
                .ok_or(SemanticTransitionError::ObservationMismatch)?
                as u64;
        }
        rows.push(row);
    }
    for row in &mut rows {
        row.capacity = row.bytes[0].max(row.bytes[1]);
    }
    Ok(rows)
}

fn snapshot_allocation_bytes(
    rows: &[ReplayCopyRow],
    directory_count: usize,
    arena_words: usize,
) -> Result<u64, SemanticTransitionError> {
    let metadata = rows
        .len()
        .checked_mul(size_of::<ReplayCopyRow>())
        .and_then(|bytes| bytes.checked_add(size_of::<PublicationBank>()))
        .and_then(|bytes| {
            bytes.checked_add(directory_count.checked_mul(size_of::<PublicationRange>())?)
        })
        .and_then(|bytes| bytes.checked_add(arena_words.checked_mul(8)?))
        .and_then(|bytes| bytes.checked_add(3 * 8))
        .ok_or(SemanticTransitionError::GenerationExhausted)?;
    rows.iter().try_fold(metadata as u64, |bytes, row| {
        bytes
            .checked_add(if row.model == 2 { 0 } else { row.capacity })
            .ok_or(SemanticTransitionError::GenerationExhausted)
    })
}

impl PreparedReplayCustody {
    pub(super) fn allocation_bytes(
        storage: &PublicationStorage,
        arena_words: usize,
    ) -> Result<u64, SemanticTransitionError> {
        let count = storage.bank_templates[0].len();
        // Prepared numerical generations are read-leased, independent of the
        // PublicationWord bank. Only per-step nonnumerical state is copied.
        let model_slots = storage
            .model_slots
            .iter()
            .map(|slots| [slots[0]; 2])
            .collect::<Vec<_>>();
        let parent = snapshot_allocation_bytes(
            &replay_plan(storage, true, &model_slots)?,
            count,
            arena_words,
        )?;
        let successor =
            snapshot_allocation_bytes(&replay_plan(storage, false, &model_slots)?, count, 0)?;
        let input_bytes = PreparedStepInputs::plan(storage)?
            .len()
            .checked_mul(size_of::<PublicationStepInput>())
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        parent
            .checked_add(successor)
            .and_then(|bytes| bytes.checked_add(input_bytes as u64))
            .ok_or(SemanticTransitionError::GenerationExhausted)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "stage the original replay allocations and initialization writes in one admitted roster"
    )]
    pub(super) fn allocate(
        provider: &CudaKernelProvider,
        stream: &CudaStream,
        storage: &PublicationStorage,
        inputs: &Arc<PreparedStepInputs>,
        measure_status: [Option<DeviceMemoryView<u64>>; 2],
        arena_words: usize,
        reservation: &mut GpuMemoryReservation,
        learning_phases: &[SemanticLearningPhaseRecord],
        writes: &mut Vec<state_restoration::OriginalDeviceWrite>,
    ) -> Result<Self, SemanticTransitionError> {
        let copy = provider
            .device()
            .semantic_transition_kernel("semantic_prepared_replay_parent")
            .ok_or_else(|| runtime_error("kernel lookup", "prepared replay custody unavailable"))?;
        #[cfg(not(feature = "semantic-policy"))]
        let _ = learning_phases;
        let parent = ReplaySnapshot::allocate(
            stream,
            storage,
            replay_plan(storage, true, &inputs.model_slots)?,
            storage.bank_templates[0].len(),
            arena_words,
            reservation,
            writes,
        )?;
        let mut input_views = BTreeMap::new();
        let mut values = inputs.binding_values[0].clone();
        for binding in &mut values {
            if !matches!(binding.role, 1 | 4 | 5 | 18..=25) {
                continue;
            }
            let model = matches!(binding.role, 18..=25);
            let (row, offset) = if model {
                let (allocation, offset) =
                    storage.model_memory.location(binding.role, binding.index)?;
                (allocation, offset)
            } else {
                (
                    parent
                        .plan
                        .iter()
                        .position(|row| (row.role, row.index) == (binding.role, binding.index))
                        .ok_or(SemanticTransitionError::ObservationMismatch)?,
                    0,
                )
            };
            let backing = parent.backings[row].slice()?.view();
            let end = offset
                .checked_add(binding.capacity_bytes as usize)
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
            let view = backing
                .try_slice(offset..end)
                .ok_or(SemanticTransitionError::ObservationMismatch)?;
            binding.destination = *view.device_ptr();
            binding.backing = if model {
                *backing.device_ptr()
            } else {
                *view.device_ptr()
            };
            binding.backing_bytes = if model {
                backing.len() as u64
            } else {
                view.len() as u64
            };
            input_views.insert((binding.role, binding.index), (view, binding.layout));
        }
        let input_bindings = reservation
            .alloc(values.len())
            .map_err(|error| runtime_error("retained input guard reservation", error))?;
        writes.push(state_restoration::OriginalDeviceWrite::new(
            stream,
            &values,
            input_bindings.view(),
            false,
        )?);
        Ok(Self {
            parent,
            input_bindings,
            input_views,
            original_inputs: Arc::clone(inputs),
            measure_status,
            successor: ReplaySnapshot::allocate(
                stream,
                storage,
                replay_plan(storage, false, &inputs.model_slots)?,
                storage.bank_templates[0].len(),
                0,
                reservation,
                writes,
            )?,
            copy,
            #[cfg(feature = "semantic-policy")]
            learning_phases: learning_phases.to_vec(),
            #[cfg(feature = "semantic-policy")]
            checkpoint_native_digest: None,
            #[cfg(feature = "semantic-policy")]
            checkpoint_child: None,
        })
    }

    pub(super) fn input_view(
        &self,
        role: u64,
        index: u64,
    ) -> Result<(DeviceMemoryView<u8>, SemanticTensorLayout), SemanticTransitionError> {
        self.input_views
            .get(&(role, index))
            .cloned()
            .ok_or(SemanticTransitionError::ObservationMismatch)
    }

    pub(super) fn input_bindings(&self) -> &TrackedCudaSlice<PublicationStepInput> {
        &self.input_bindings
    }

    pub(super) fn owns_inputs(&self, inputs: &PreparedStepInputs) -> bool {
        std::ptr::eq(inputs, Arc::as_ptr(&self.original_inputs))
    }

    pub(super) fn model_content_view(
        &self,
        tensor: &PreparedSemanticTensor,
        bank: usize,
    ) -> Result<Option<(DeviceMemoryView<u8>, SemanticTensorLayout)>, SemanticTransitionError> {
        // A separately owned model operand still verifies its own original
        // bytes. Only authentic aliases of the reused native bank are replaced
        // by the private copy taken before that bank's first original read.
        if !self.original_inputs.owns_bank_model_tensor(bank, tensor)? {
            return Ok(None);
        }
        self.input_view(tensor.layout.role, tensor.layout.index)
            .map(Some)
    }

    pub(super) fn descriptor(&self) -> PreparedReplayDescriptor {
        PreparedReplayDescriptor {
            parent: self.parent.descriptor(),
            successor: self.successor.descriptor(),
        }
    }

    pub(super) fn copy_work_bound(&self) -> Result<u64, SemanticTransitionError> {
        let bound = |snapshot: &ReplaySnapshot| {
            let metadata = snapshot
                .directory
                .len()
                .checked_mul(size_of::<PublicationRange>())
                .and_then(|bytes| bytes.checked_add(size_of::<PublicationBank>() + 3 * 8))
                .and_then(|bytes| {
                    bytes.checked_add(
                        snapshot
                            .arena
                            .as_ref()
                            .map_or(0, |arena| arena.len())
                            .checked_mul(8)?,
                    )
                })
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
            snapshot
                .plan
                .iter()
                .try_fold(metadata as u64, |bytes, row| {
                    bytes
                        .checked_add(if row.model == 2 { 0 } else { row.capacity })
                        .ok_or(SemanticTransitionError::GenerationExhausted)
                })
        };
        bound(&self.parent)?
            .checked_add(bound(&self.successor)?)
            .ok_or(SemanticTransitionError::GenerationExhausted)
    }

    #[cfg(feature = "semantic-policy")]
    pub(super) fn parent_metadata_native_work_ceiling(
        &self,
    ) -> Result<[u64; 9], SemanticTransitionError> {
        let mut ceiling = native_work_bound::replay_metadata_native_work_ceiling(
            self.parent.plan.len() as u64,
            self.parent.directory.len() as u64,
        )?;
        // One parent-copy command and the acquired lease/bank identity checks.
        ceiling[0] = 1;
        ceiling[1] = ceiling[1]
            .checked_add(8)
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        // Charge the original result headers separately from snapshot bytes.
        let status_bytes = self
            .measure_status
            .iter()
            .flatten()
            .map(|view| view.len() as u64 * size_of::<u64>() as u64)
            .sum::<u64>();
        ceiling[8] = ceiling[8]
            .checked_add(status_bytes)
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        Ok(ceiling)
    }

    #[cfg(feature = "semantic-policy")]
    pub(super) fn successor_metadata_native_work_ceiling(
        &self,
    ) -> Result<[u64; 9], SemanticTransitionError> {
        native_work_bound::replay_metadata_native_work_ceiling(
            self.successor.plan.len() as u64,
            self.successor.directory.len() as u64,
        )
    }

    pub(super) fn record(&self, recorder: &mut LaunchRecorder) {
        self.parent.record(recorder);
        self.successor.record(recorder);
    }

    #[cfg(feature = "semantic-policy")]
    pub(super) fn material_capacity(
        &self,
        storage: &PublicationStorage,
        graph_bytes: usize,
    ) -> Result<(usize, usize), SemanticTransitionError> {
        let mut geometry = Vec::new();
        storage.model_memory.encode_into(&mut geometry)?;
        let mut history = Vec::new();
        learning_phase::encode_history(&self.learning_phases, &mut history)?;
        let mut parent = completed_material_extent(&[
            b"XLOG-PUBLICATION-MATERIAL\0".len(),
            4 + 32,
            4 + graph_bytes,
            4 + size_of::<PublicationBank>(),
            4 + size_of::<PublicationContract>(),
            4 + PUBLICATION_ROLE_COUNT * 8,
            4 + storage.terminals.len() * 8,
            4 + storage.layouts.len() * (4 + size_of::<SemanticTensorLayout>()),
            geometry.len(),
            history.len(),
            4,
        ])?;
        for row in &self.parent.plan {
            parent = completed_material_extent(&[
                parent,
                if row.model == 1 {
                    4 + usize::try_from(row.capacity)
                        .map_err(|_| SemanticTransitionError::GenerationExhausted)?
                } else {
                    Self::range_capacity(row)?
                },
            ])?;
        }
        for range in &storage.bank_templates[0] {
            if matches!(range.role, 18..=25) {
                parent =
                    completed_material_extent(&[parent, 4 + size_of::<PublicationRange>() + 8])?;
            }
        }
        let authority = self
            .parent
            .plan
            .iter()
            .find(|row| (row.role, row.index) == (38, 0))
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let decision = self
            .successor
            .plan
            .iter()
            .find(|row| (row.role, row.index) == (39, 0))
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let provenance = completed_material_extent(&[
            REPLAY_PROVENANCE_MAGIC.len(),
            4 + 32,
            3 * 32 + 8,
            Self::range_capacity(authority)?,
            Self::range_capacity(decision)?,
        ])?;
        Ok((parent, provenance))
    }

    #[cfg(feature = "semantic-policy")]
    fn range_capacity(row: &ReplayCopyRow) -> Result<usize, SemanticTransitionError> {
        completed_material_extent(&[
            4 + size_of::<PublicationRange>() + 8 + 4,
            usize::try_from(row.capacity)
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
        ])
    }

    pub(super) fn enqueue_parent(
        &self,
        domain: &ResidentExecutionDomain,
        poisoned: &mut bool,
        storage: &PublicationStorage,
        lease: &TrackedCudaSlice<PublicationLease>,
        graph: &SemanticHypergraph,
        native_work: Option<[DeviceMemoryView<u64>; 2]>,
    ) -> Result<(), SemanticTransitionError> {
        let mut recorder = domain.new_strict_recorder();
        storage.record(&mut recorder);
        graph.record_transition(&mut recorder);
        recorder.read(lease);
        if let Some(work) = &native_work {
            for counter in work {
                recorder.read_write(counter);
            }
        }
        self.parent.record(&mut recorder);
        for status in self.measure_status.iter().flatten() {
            recorder.write(status);
        }
        enqueue_recorded(domain, poisoned, recorder, |enqueue| {
            // SAFETY: source publication/arena and every private destination are
            // retained by the original step. Native selection validates the exact
            // acquired directory, backing spans, and frozen capacity before copying.
            unsafe {
                self.copy.clone().launch_in(
                    enqueue,
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (
                        storage.control.device_ptr_value(),
                        lease.device_ptr_value(),
                        *graph.transition_arena_view().device_ptr(),
                        self.parent.descriptor(),
                        self.measure_status[0]
                            .as_ref()
                            .map_or(0, |status| *status.device_ptr()),
                        self.measure_status[1]
                            .as_ref()
                            .map_or(0, |status| *status.device_ptr()),
                        native_work.as_ref().map_or(0, |work| *work[0].device_ptr()),
                        native_work.as_ref().map_or(0, |work| *work[1].device_ptr()),
                    ),
                )
            }
            .map_err(|error| XlogError::Kernel(error.to_string()))
        })
    }
}

#[cfg(feature = "semantic-policy")]
struct RetainedSnapshot {
    bank: DeviceMemoryView<PublicationBank>,
    directory: DeviceMemoryView<PublicationRange>,
    backings: Vec<DeviceMemoryView<u8>>,
    arena: Option<DeviceMemoryView<u64>>,
    actual: DeviceMemoryView<u64>,
    plan: Vec<ReplayCopyRow>,
}

#[cfg(feature = "semantic-policy")]
struct RetainedPublication {
    bank: PublicationBank,
    directory: Vec<PublicationRange>,
    ranges: Vec<PublicationMaterialRange>,
    models: Vec<Vec<u8>>,
}

#[cfg(feature = "semantic-policy")]
impl RetainedSnapshot {
    fn new(snapshot: &ReplaySnapshot) -> Result<Self, SemanticTransitionError> {
        Ok(Self {
            bank: snapshot.bank.view(),
            directory: snapshot.directory.view(),
            backings: snapshot
                .backings
                .iter()
                .map(|allocation| Ok(allocation.slice()?.view()))
                .collect::<Result<_, SemanticTransitionError>>()?,
            arena: snapshot.arena.as_ref().map(TrackedCudaSlice::view),
            actual: snapshot.actual.view(),
            plan: snapshot.plan.clone(),
        })
    }

    fn read(
        &self,
        session: &mut SemanticTransitionSession,
        reservation: Option<&Arc<SemanticReplayMaterialReservation>>,
    ) -> Result<RetainedPublication, SemanticTransitionError> {
        let actual =
            session.publication_read_with_owner(self.actual.clone(), reservation.cloned())?;
        let bank = session.publication_read_with_owner(self.bank.clone(), reservation.cloned())?[0];
        let directory =
            session.publication_read_with_owner(self.directory.clone(), reservation.cloned())?;
        if actual[2] != 1
            || actual[1] != bank.header.publication_word
            || bank.header.range_count as usize != directory.len()
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let mut ranges = Vec::new();
        let mut models = Vec::new();
        let mut copied = size_of::<PublicationBank>()
            + 3 * size_of::<u64>()
            + directory.len() * size_of::<PublicationRange>()
            + self.arena.as_ref().map_or(0, |arena| arena.len() * 8);
        for (row, backing) in self.plan.iter().zip(&self.backings) {
            let mut selected = None;
            let mut original = None;
            for range in &directory {
                let matches = if row.model != 0 {
                    matches!(range.role, 18..=25) && row.slots.contains(&range.storage_slot)
                } else {
                    (range.role, range.index) == (row.role, row.index)
                };
                if !matches {
                    continue;
                }
                let bank = (0..2)
                    .find(|&bank| {
                        range.storage_slot == row.slots[bank]
                            && (row.model != 0 || range.offset_bytes == row.offsets[bank])
                    })
                    .ok_or(SemanticTransitionError::ObservationMismatch)?;
                if selected
                    .replace(bank)
                    .is_some_and(|previous| previous != bank)
                {
                    return Err(SemanticTransitionError::ObservationMismatch);
                }
                original = Some(*range);
            }
            let selected = if row.model != 0 {
                selected.unwrap_or((bank.header.publication_word & 1) as usize)
            } else {
                selected.ok_or(SemanticTransitionError::ObservationMismatch)?
            };
            let capacity = usize::try_from(row.bytes[selected])
                .map_err(|_| SemanticTransitionError::ObservationMismatch)?;
            copied = copied
                .checked_add(if row.model == 2 { 0 } else { capacity })
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
            let bytes = if capacity == 0 {
                Vec::new()
            } else {
                session.publication_read_with_owner(
                    backing
                        .try_slice(0..capacity)
                        .ok_or(SemanticTransitionError::ObservationMismatch)?,
                    reservation.cloned(),
                )?
            };
            if row.model != 0 {
                models.push(bytes);
            } else {
                let range = original.ok_or(SemanticTransitionError::ObservationMismatch)?;
                let used = usize::try_from(range.length_bytes)
                    .map_err(|_| SemanticTransitionError::ObservationMismatch)?;
                ranges.push(PublicationMaterialRange {
                    range,
                    capacity,
                    bytes: bytes
                        .get(..used)
                        .ok_or(SemanticTransitionError::ObservationMismatch)?
                        .to_vec(),
                });
            }
        }
        if copied as u64 != actual[0] {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        Ok(RetainedPublication {
            bank,
            directory,
            ranges,
            models,
        })
    }
}

impl SemanticTransitionSession {
    pub(super) fn prepared_completed_parent_bank(
        &mut self,
        token: u64,
    ) -> Result<usize, SemanticTransitionError> {
        self.ensure_quiescent()?;
        let original = self
            .steps
            .get(&token)
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let prepared = original
            .prepared
            .as_ref()
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        if !prepared.observed
            || !self
                .prepared_segment
                .as_ref()
                .is_some_and(|build| build.completed && build.tokens.contains(&token))
        {
            return Err(publication_input_error(
                "retained input requires this step's known completed execution",
            ));
        }
        let inputs = original
            .inputs
            .as_ref()
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let header = inputs.header.view();
        let lease = prepared.reader.view();
        let result = prepared.result.view();
        let custody = prepared
            .replay_custody
            .as_ref()
            .map(|custody| (custody.parent.bank.view(), custody.parent.actual.view()));
        let header = self.publication_read(header)?[0];
        let lease = self.publication_read(lease)?[0];
        let result = self.publication_read(result)?[0];
        if validate_prepared_completion(&lease, &header, &result, header.instance).is_err() {
            self.poisoned = true;
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        if let Some((bank, actual)) = custody {
            let actual = self.publication_read(actual)?;
            if actual[2] != 1
                || actual[1] != header.publication_word
                || self.publication_read(bank)?[0].header != header
            {
                self.poisoned = true;
                return Err(SemanticTransitionError::ObservationMismatch);
            }
        }
        usize::try_from(lease.bank).map_err(|_| SemanticTransitionError::ObservationMismatch)
    }

    /// Decode the actual acquired root from this step's pre-mutation arena copy.
    #[cfg(feature = "semantic-policy")]
    pub(super) fn prepared_parent_root_material(
        &mut self,
        step: &SemanticPreparedStep,
        header: &PublicationHeader,
    ) -> Result<SemanticRootMaterial, SemanticTransitionError> {
        self.prepared_parent_root_material_with_owner(step, header, None)
    }

    #[cfg(feature = "semantic-policy")]
    fn prepared_parent_root_material_with_owner(
        &mut self,
        step: &SemanticPreparedStep,
        header: &PublicationHeader,
        reservation: Option<Arc<SemanticReplayMaterialReservation>>,
    ) -> Result<SemanticRootMaterial, SemanticTransitionError> {
        let original = self.checked_prepared_step(step, false)?;
        let prepared = original.prepared.as_ref().expect("checked original owner");
        if !prepared.observed
            || !self
                .prepared_segment
                .as_ref()
                .expect("checked prepared scope")
                .completed
        {
            return Err(publication_input_error(
                "retained root requires this step's known completed execution",
            ));
        }
        let parent = &prepared
            .replay_custody
            .as_ref()
            .ok_or(SemanticTransitionError::ObservationMismatch)?
            .parent;
        let bank = parent.bank.view();
        let actual = parent.actual.view();
        let arena = parent
            .arena
            .as_ref()
            .ok_or(SemanticTransitionError::ObservationMismatch)?
            .view();
        let actual = self.publication_read_with_owner(actual, reservation.clone())?;
        if actual[2] != 1
            || actual[1] != header.publication_word
            || self.publication_read_with_owner(bank, reservation.clone())?[0].header != *header
        {
            self.poisoned = true;
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let arena = self.publication_read_with_owner(arena, reservation)?;
        self.graph
            .export_retained_transition_root(
                &arena,
                header.semantic_owner,
                header.semantic_slot,
                header.semantic_generation,
                *header.semantic_digest.as_bytes(),
                header.semantic_extents,
            )
            .map_err(|error| {
                self.poisoned = true;
                SemanticTransitionError::Semantic(error)
            })
    }

    /// Original task ground from the same retained predecessor replay custody.
    #[cfg(feature = "semantic-policy")]
    pub(super) fn prepared_parent_task_ground(
        &mut self,
        step: &SemanticPreparedStep,
        header: &PublicationHeader,
    ) -> Result<Vec<u8>, SemanticTransitionError> {
        let original = self.checked_prepared_step(step, false)?;
        let prepared = original.prepared.as_ref().expect("checked original owner");
        if !prepared.observed
            || !self
                .prepared_segment
                .as_ref()
                .is_some_and(|segment| segment.completed)
        {
            return Err(publication_input_error(
                "retained task ground requires known completed execution",
            ));
        }
        let parent = &prepared
            .replay_custody
            .as_ref()
            .ok_or(SemanticTransitionError::ObservationMismatch)?
            .parent;
        let slot = parent
            .plan
            .iter()
            .position(|row| (row.role, row.index) == (SemanticStateRole::TaskGround as u64, 0))
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let bytes = parent.backings[slot].slice()?.view();
        let bank = parent.bank.view();
        let actual = parent.actual.view();
        let actual = self.publication_read(actual)?;
        if actual[2] != 1
            || actual[1] != header.publication_word
            || self.publication_read(bank)?[0].header != *header
        {
            self.poisoned = true;
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        self.publication_read(bytes)
    }

    #[cfg(feature = "semantic-policy")]
    fn completed_replay_observation_allocation_bound(
        &self,
        step: &SemanticPreparedStep,
    ) -> Result<u64, SemanticTransitionError> {
        let original = self.checked_prepared_step(step, false)?;
        let inputs = original
            .inputs
            .as_ref()
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let custody = original
            .prepared
            .as_ref()
            .and_then(|prepared| prepared.replay_custody.as_ref())
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let parent = &custody.parent;
        let successor = &custody.successor;
        let mut requested = self.publication_material_observation_allocation_bound(
            &inputs.storage,
            parent.directory.len(),
            inputs.storage.bank_templates[0].iter().map(|range| {
                if matches!(range.role, 18..=25) {
                    return Ok((range.role, range.length_bytes));
                }
                let row = parent
                    .plan
                    .iter()
                    .find(|row| {
                        row.model == 0 && (row.role, row.index) == (range.role, range.index)
                    })
                    .ok_or(SemanticTransitionError::ObservationMismatch)?;
                Ok((range.role, row.bytes[0].max(row.bytes[1])))
            }),
            false,
            &custody.learning_phases,
        )?;
        let mut add = |count: u64, width: usize| -> Result<(), SemanticTransitionError> {
            let width =
                u64::try_from(width).map_err(|_| SemanticTransitionError::GenerationExhausted)?;
            requested = requested
                .checked_add(
                    count
                        .checked_mul(width)
                        .ok_or(SemanticTransitionError::GenerationExhausted)?,
                )
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
            Ok(())
        };
        // Retained view/plan copies are made before reading either original snapshot.
        for snapshot in [parent, successor] {
            add(1, size_of::<RetainedSnapshot>())?;
            add(snapshot.plan.len() as u64, size_of::<ReplayCopyRow>())?;
            add(
                snapshot.backings.len() as u64,
                size_of::<DeviceMemoryView<u8>>(),
            )?;
            let ranges = snapshot.plan.iter().filter(|row| row.model == 0).count();
            let models = snapshot.plan.len() - ranges;
            for (count, width) in [
                (ranges, size_of::<PublicationMaterialRange>()),
                (models, size_of::<Vec<u8>>()),
            ] {
                if count != 0 {
                    let capacity = count
                        .checked_mul(2)
                        .ok_or(SemanticTransitionError::GenerationExhausted)?
                        .max(4);
                    add(capacity as u64, width)?;
                }
            }
        }
        // The successor exports only its original evidence ranges, never another
        // full model. Read staging/result, range extraction and proof copies use
        // the same five non-model byte visits as the canonical observation bound.
        add(2, size_of::<PublicationBank>() + 3 * size_of::<u64>())?;
        add(
            successor.directory.len() as u64,
            2 * size_of::<PublicationRange>(),
        )?;
        for row in &successor.plan {
            add(row.bytes[0].max(row.bytes[1]), 5)?;
        }
        add(
            inputs.model_slots.len() as u64,
            size_of::<(u64, Arc<ModelGenerationOwner>)>(),
        )?;
        add(
            4,
            size_of::<SemanticReplayLoadedMaterial>()
                + size_of::<PublicationMaterialBytesOwner>()
                + 2 * size_of::<usize>(),
        )?;
        Ok(requested)
    }

    #[cfg(feature = "semantic-policy")]
    pub fn prepared_completed_replay_materials(
        &mut self,
        step: &SemanticPreparedStep,
        consumer_streams: &[u64],
    ) -> Result<Option<SemanticCompletedReplayMaterials>, SemanticTransitionError> {
        self.completed_replay_materials(
            step,
            consumer_streams,
            None,
            |material, _| material.encode(),
            |bytes, _| Ok(bytes),
        )
    }

    /// Pure original predecessor capacity; no snapshot read or fresh owner.
    #[cfg(feature = "semantic-policy")]
    pub fn prepared_completed_replay_material_capacity(
        &self,
        step: &SemanticPreparedStep,
    ) -> Result<(usize, usize), SemanticTransitionError> {
        let original = self.checked_prepared_step(step, false)?;
        let inputs = original
            .inputs
            .as_ref()
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let custody = original
            .prepared
            .as_ref()
            .and_then(|prepared| prepared.replay_custody.as_ref())
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        self.publication_material_encoded_capacity(
            &inputs.storage,
            inputs.storage.bank_templates[0].iter().map(|range| {
                if matches!(range.role, 18..=25) {
                    return Ok((range.role, range.length_bytes));
                }
                let row = custody
                    .parent
                    .plan
                    .iter()
                    .find(|row| {
                        row.model == 0 && (row.role, row.index) == (range.role, range.index)
                    })
                    .ok_or(SemanticTransitionError::ObservationMismatch)?;
                Ok((range.role, row.bytes[0].max(row.bytes[1])))
            }),
            &custody.learning_phases,
        )
        .map(|native| (native, CheckpointInitialPrefill::MAGIC.len() + 8 + 1))
    }

    /// Original completed predecessor bytes with live shared-pool custody.
    #[cfg(feature = "semantic-policy")]
    pub fn prepared_completed_replay_loaded_materials(
        &mut self,
        step: &SemanticPreparedStep,
        consumer_streams: &[u64],
    ) -> Result<
        Option<SemanticCompletedReplayMaterials<SemanticReplayLoadedMaterial>>,
        SemanticTransitionError,
    > {
        let budget = self
            .replay_material_budget
            .as_ref()
            .ok_or_else(|| {
                publication_input_error("completed checkpoint requires its original byte pool")
            })?
            .clone();
        self.completed_replay_materials(
            step,
            consumer_streams,
            Some(&budget),
            |material, reservation| {
                material
                    .encode_loaded(reservation.ok_or(SemanticTransitionError::ObservationMismatch)?)
            },
            |bytes, reservation| {
                let reservation =
                    reservation.ok_or(SemanticTransitionError::ObservationMismatch)?;
                if u64::try_from(bytes.capacity())
                    .ok()
                    .is_none_or(|capacity| capacity > reservation.charged_bytes)
                {
                    return Err(SemanticTransitionError::ObservationMismatch);
                }
                Ok(SemanticReplayLoadedMaterial {
                    bytes: PublicationMaterialBytes::readback(bytes, Some(Arc::clone(reservation))),
                    decoded: None,
                })
            },
        )
    }

    #[cfg(feature = "semantic-policy")]
    fn completed_replay_materials<B: AsRef<[u8]>>(
        &mut self,
        step: &SemanticPreparedStep,
        consumer_streams: &[u64],
        budget: Option<&SemanticReplayMaterialBudget>,
        encode_material: impl Fn(
            &OwnedPublicationMaterial,
            Option<&Arc<SemanticReplayMaterialReservation>>,
        ) -> Result<B, SemanticTransitionError>,
        retain_bytes: impl Fn(
            Vec<u8>,
            Option<&Arc<SemanticReplayMaterialReservation>>,
        ) -> Result<B, SemanticTransitionError>,
    ) -> Result<Option<SemanticCompletedReplayMaterials<B>>, SemanticTransitionError> {
        let reservation = budget
            .map(|budget| {
                self.completed_replay_observation_allocation_bound(step)
                    .and_then(|bytes| budget.reserve_auxiliary(bytes))
                    .map(Arc::new)
            })
            .transpose()?;
        if self.completed_prepared_transition_kind(step)? != SemanticTransitionKind::Proposal {
            return Err(publication_input_error(
                "completed replay export requires an original Proposal",
            ));
        }
        let original = self.checked_prepared_step(step, false)?;
        let inputs = original
            .inputs
            .as_ref()
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let original_generations = inputs
            .model_slots
            .iter()
            .map(|slots| {
                if slots[0] != slots[1] {
                    return Err(SemanticTransitionError::ObservationMismatch);
                }
                let owner = inputs.storage.allocations[slots[0]]
                    .model_generation_owner()
                    .ok_or(SemanticTransitionError::ObservationMismatch)?;
                Ok((slots[0] as u64, owner))
            })
            .collect::<Result<Vec<_>, SemanticTransitionError>>()?;
        let prepared = original.prepared.as_ref().expect("checked original owner");
        let custody = prepared
            .replay_custody
            .as_ref()
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let parent = RetainedSnapshot::new(&custody.parent)?;
        let successor = RetainedSnapshot::new(&custody.successor)?;
        let history = custody.learning_phases.clone();
        let result_view = prepared.result.view();
        let reader_view = prepared.reader.view();
        let parent_header = original
            .inputs
            .as_ref()
            .ok_or(SemanticTransitionError::ObservationMismatch)?
            .header
            .view();
        let storage = Arc::clone(
            self.publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
        );
        let _ordinary = crate::cuda_graph::reserve_uncaptured_stream(&self.stream)
            .map_err(|error| runtime_error("completed replay stream admission", error))?;
        self.complete_step_consumers_by_token(step.token, consumer_streams)?;
        let result = self.publication_read(result_view)?[0];
        let lease = self.publication_read(reader_view)?[0];
        let header = self.publication_read(parent_header)?[0];
        let kind = validate_prepared_completion(&lease, &header, &result, storage.instance)?;
        if result.advanced == 0 {
            return Ok(None);
        }
        if kind != SemanticTransitionKind::Proposal {
            return Err(publication_input_error(
                "completed replay export requires the actual Proposal publication",
            ));
        }
        let observation = (|| {
            let RetainedPublication {
                bank,
                directory,
                ranges,
                models: model_allocations,
            } = parent.read(self, reservation.as_ref())?;
            let model_allocations: Vec<PublicationMaterialBytes> = model_allocations
                .into_iter()
                .map(|bytes| PublicationMaterialBytes::readback(bytes, reservation.clone()))
                .collect();
            let mut ranges: Vec<OwnedPublicationMaterialRange> = ranges
                .into_iter()
                .map(|item| OwnedPublicationMaterialRange {
                    range: item.range,
                    capacity: item.capacity,
                    bytes: PublicationMaterialBytes::readback(item.bytes, reservation.clone()),
                })
                .collect();
            if bank.header != header {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
            let graph =
                self.prepared_parent_root_material_with_owner(step, &header, reservation.clone())?;
            for range in &directory {
                if matches!(range.role, 18..=25) {
                    let (allocation, offset) =
                        storage.model_memory.location(range.role, range.index)?;
                    let allocation = model_allocations
                        .get(allocation)
                        .ok_or(SemanticTransitionError::ObservationMismatch)?;
                    let used = usize::try_from(range.length_bytes)
                        .map_err(|_| SemanticTransitionError::ObservationMismatch)?;
                    let end = offset
                        .checked_add(used)
                        .ok_or(SemanticTransitionError::ObservationMismatch)?;
                    ranges.push(OwnedPublicationMaterialRange {
                        range: *range,
                        capacity: allocation
                            .len()
                            .checked_sub(offset)
                            .ok_or(SemanticTransitionError::ObservationMismatch)?,
                        bytes: allocation.slice_bytes(offset..end)?,
                    });
                }
            }
            ranges.sort_by_key(|item| {
                directory.iter().position(|range| {
                    (range.role, range.index) == (item.range.role, item.range.index)
                })
            });
            let counts = self.publication_read(storage.role_counts.view())?;
            if counts.len() != PUBLICATION_ROLE_COUNT {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
            let mut role_counts = [0; PUBLICATION_ROLE_COUNT];
            for (index, count) in counts.iter().enumerate() {
                if count.role != index as u64 + 1 {
                    return Err(SemanticTransitionError::ObservationMismatch);
                }
                role_counts[index] = count.count;
            }
            let terminals = if storage.terminals.is_empty() {
                Vec::new()
            } else {
                self.publication_read(storage.terminals.view())?
            };
            let mut contract = storage.contract_value;
            contract.terminal_tokens = 0;
            contract.role_counts = 0;
            contract.semantic_owner = 0;
            let material = OwnedPublicationMaterial {
                bank,
                contract,
                role_counts,
                terminals,
                layouts: storage.layouts.clone(),
                model_memory: storage.model_memory.clone(),
                model_allocations,
                ranges,
                graph,
                learning_phases: history,
                evaluation_fork: self.evaluation_fork.clone(),
                _decode_reservation: None,
            };
            let RetainedPublication {
                bank: next,
                ranges: next_ranges,
                ..
            } = successor.read(self, reservation.as_ref())?;
            if next.header != result.header {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
            let identity = |header: PublicationHeader| SemanticPublishedIdentity {
                instance: header.instance,
                word: header.publication_word,
                logical_digest: header.logical_digest,
            };
            let range = |role| {
                next_ranges
                    .iter()
                    .find(|item| (item.range.role, item.range.index) == (role, 0))
                    .ok_or(SemanticTransitionError::ObservationMismatch)
            };
            let evidence = PublicationReplayEvidence {
                successor: identity(next.header),
                ranges: REPLAY_EVIDENCE_ROLES
                    .iter()
                    .map(|&role| range(role).cloned())
                    .collect::<Result<_, _>>()?,
            };
            evidence.validate_observed(&material, &next, range(14)?, range(48)?)?;
            let provenance = PublicationReplayProvenance {
                predecessor: identity(header),
                authority: material
                    .ranges
                    .iter()
                    .find(|item| (item.range.role, item.range.index) == (38, 0))
                    .ok_or(SemanticTransitionError::ObservationMismatch)?
                    .to_owned_range(),
                decision: range(39)?.clone(),
            };
            provenance.validate(&material)?;
            // Full native observation above authenticated the actual acquired
            // origin and bytes. Historical import can now read-lease these
            // genuine immutable owners, including on its first restoration.
            replay_model_backing::register_original_model_generations(
                &self.provider,
                &material,
                &original_generations,
            )?;
            if next.state.actor_eligible == 1 && self.actor_refresh.is_none() {
                self.register_prepared_actor_refresh_origin(
                    step,
                    crate::semantic_training_view::origin_record(SemanticTrainingViewOrigin {
                        transition: SemanticTransitionKind::Proposal,
                        predecessor: identity(header),
                        successor: identity(next.header),
                        invocation: header.rng_binding()?,
                        model_geometry_digest: header.model_geometry_digest,
                    }),
                    next.state.action_batch_root,
                    publication_abi_bytes(&[next.state.action_batch]),
                )?;
            }
            Ok(Some(SemanticCompletedReplayMaterials {
                predecessor: identity(header),
                successor: identity(next.header),
                parent: encode_material(&material, reservation.as_ref())?,
                provenance: retain_bytes(provenance.encode()?, reservation.as_ref())?,
                evidence: retain_bytes(evidence.encode()?, reservation.as_ref())?,
                checkpoint_initial_prefill: retain_bytes(
                    CheckpointInitialPrefill::encode_section(None)?,
                    reservation.as_ref(),
                )?,
            }))
        })();
        if observation.is_err() {
            self.poisoned = true;
        }
        if let Ok(Some(material)) = &observation {
            let digest = Identity256::from_bytes(Sha256::digest(material.parent.as_ref()).into());
            let custody = self
                .steps
                .get_mut(&step.token)
                .and_then(|owner| owner.prepared.as_mut())
                .and_then(|prepared| prepared.replay_custody.as_mut())
                .ok_or(SemanticTransitionError::ObservationMismatch)?;
            if custody
                .checkpoint_native_digest
                .is_some_and(|original| original != digest)
            {
                self.poisoned = true;
                return Err(SemanticTransitionError::ObservationMismatch);
            }
            custody.checkpoint_native_digest = Some(digest);
        }
        observation
    }

    /// Bind the complete checkpoint's compact record to the same immutable
    /// pre-action material exported above, not the current publication bank.
    #[cfg(feature = "semantic-policy")]
    pub fn bind_prepared_checkpoint_referent(
        &mut self,
        step: &SemanticPreparedStep,
        native_digest: Identity256,
        referent: &[u8],
        consumer_streams: &[u64],
    ) -> Result<(), SemanticTransitionError> {
        let projection = self.prepared_completed_action_projection(step, consumer_streams)?;
        if projection.initial_prefill.is_some()
            || referent.len() != Self::CHECKPOINT_REFERENT_BYTES
            || referent.last() != Some(&3)
        {
            return Err(publication_input_error(
                "late checkpoint requires its own pre-action-bound source",
            ));
        }
        let child = completed_action_child_material(
            projection.owner.identity,
            b"pre-action-checkpoint",
            0,
            referent,
        );
        let custody = self
            .steps
            .get_mut(&step.token)
            .and_then(|owner| owner.prepared.as_mut())
            .and_then(|prepared| prepared.replay_custody.as_mut())
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        if custody.checkpoint_native_digest != Some(native_digest) {
            return Err(publication_input_error(
                "checkpoint source differs from retained pre-action custody",
            ));
        }
        if let Some(original) = &custody.checkpoint_child {
            if original.identity != child.identity || original.bytes != child.bytes {
                return Err(publication_input_error(
                    "original action already owns another checkpoint referent",
                ));
            }
        } else {
            custody.checkpoint_child = Some(child);
        }
        Ok(())
    }
}

impl ReplaySnapshot {
    fn allocate(
        stream: &CudaStream,
        storage: &PublicationStorage,
        mut plan: Vec<ReplayCopyRow>,
        count: usize,
        arena_words: usize,
        reservation: &mut GpuMemoryReservation,
        writes: &mut Vec<state_restoration::OriginalDeviceWrite>,
    ) -> Result<Self, SemanticTransitionError> {
        let mut backings = Vec::with_capacity(plan.len());
        let mut model_owners = Vec::new();
        for row in &mut plan {
            let backing = if row.model == 2 {
                let original = &storage.allocations[row.slots[0] as usize];
                if !original.immutable() || row.slots[0] != row.slots[1] {
                    return Err(SemanticTransitionError::ObservationMismatch);
                }
                model_owners.push(
                    original
                        .model_owner()
                        .ok_or(SemanticTransitionError::ObservationMismatch)?,
                );
                original.retain()
            } else {
                PublicationAllocation::Writable(
                    reservation
                        .alloc::<u8>(
                            usize::try_from(row.capacity)
                                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
                        )
                        .map_err(|error| runtime_error("replay backing reservation", error))?,
                )
            };
            row.destination = backing.slice()?.device_ptr_value();
            backings.push(backing);
        }
        let rows = reservation
            .alloc(plan.len())
            .map_err(|error| runtime_error("replay roster reservation", error))?;
        writes.push(state_restoration::OriginalDeviceWrite::new(
            stream,
            &plan,
            rows.view(),
            false,
        )?);
        let bank = reservation
            .alloc(1)
            .map_err(|error| runtime_error("replay bank reservation", error))?;
        let directory = reservation
            .alloc(count)
            .map_err(|error| runtime_error("replay directory reservation", error))?;
        let arena = if arena_words == 0 {
            None
        } else {
            Some(
                reservation
                    .alloc(arena_words)
                    .map_err(|error| runtime_error("replay arena reservation", error))?,
            )
        };
        let actual = reservation
            .alloc(3)
            .map_err(|error| runtime_error("replay work reservation", error))?;
        writes.push(state_restoration::OriginalDeviceWrite::new(
            stream,
            &[0u64; 3],
            actual.view(),
            false,
        )?);
        Ok(Self {
            rows,
            plan,
            bank,
            directory,
            backings,
            _model_owners: model_owners,
            arena,
            actual,
        })
    }

    fn descriptor(&self) -> ReplayCopyDescriptor {
        ReplayCopyDescriptor {
            rows: self.rows.device_ptr_value(),
            count: self.rows.len() as u64,
            bank: self.bank.device_ptr_value(),
            directory: self.directory.device_ptr_value(),
            directory_count: self.directory.len() as u64,
            arena: self
                .arena
                .as_ref()
                .map_or(0, TrackedCudaSlice::device_ptr_value),
            arena_words: self.arena.as_ref().map_or(0, |arena| arena.len() as u64),
            actual: self.actual.device_ptr_value(),
        }
    }

    fn record(&self, recorder: &mut LaunchRecorder) {
        recorder.read(&self.rows);
        recorder.read_write(&self.bank);
        recorder.read_write(&self.directory);
        recorder.read_write(&self.actual);
        for backing in &self.backings {
            let owner = backing
                .live_slice()
                .expect("snapshot retains its exact model owners");
            if backing.immutable() {
                recorder.read(&owner);
            } else {
                recorder.read_write(&owner);
            }
        }
        if let Some(arena) = &self.arena {
            recorder.read_write(arena);
        }
    }
}
