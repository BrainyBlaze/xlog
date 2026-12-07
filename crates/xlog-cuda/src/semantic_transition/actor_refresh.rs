use super::*;

/// Native custody of an original policy row and one Update's actual input owners.
/// This proof does not claim that a pending model generation has executed.
#[derive(Clone)]
pub struct SemanticPreparedActorRefresh {
    pub(super) inner: Arc<PreparedActorRefreshOwner>,
}

impl SemanticPreparedActorRefresh {
    pub fn is_demonstration(&self) -> bool {
        self.inner.kind == SemanticSourceContentGeometryKind::CurrentDemonstration
    }

    pub(super) fn contribution_kind(&self) -> ImportedPolicyContributionKind {
        if self.is_demonstration() {
            ImportedPolicyContributionKind::CurrentDemonstration
        } else {
            ImportedPolicyContributionKind::CurrentActor
        }
    }

    pub(super) fn material_reservation(&self) -> Arc<SemanticReplayMaterialReservation> {
        Arc::clone(&self.inner._material_reservation)
    }

    pub(super) fn require_frozen_member<B: AsRef<[u8]>>(
        &self,
        training: &SemanticSelectedTrainingView,
        row: &SemanticTrainingViewRow<B>,
    ) -> Result<Option<usize>, SemanticTransitionError> {
        if self.is_demonstration() {
            if training
                .edit_group_member_index(self.inner.member.ordinal, row)?
                .is_none()
            {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
            Ok(None)
        } else {
            training
                .actor_group_member_index(self.inner.member.ordinal, row)
                .map(Some)
        }
    }
}

impl SemanticTrainingViewRow<SemanticReplayTrainingViewBytes> {
    /// Retain native qualification bound to this row and its original execution.
    pub fn qualify_edit_demonstration(
        mut self,
        material: &SemanticReplayMaterial,
        batch_identity: Identity256,
        batch_bytes: &[u8],
        action: &SemanticCompletedStepWitnessMaterial,
        codebook: &SemanticCompletedStepWitnessMaterial,
        solution: &SemanticCompletedStepWitnessMaterial,
        ground: &SemanticCompletedStepWitnessMaterial,
    ) -> Result<Self, SemanticTransitionError> {
        if self.edit_demonstration.is_some()
            || self.basis != SemanticTrainingViewBasis::Episode
            || self.origin != Some(material.training_view_origin()?)
            || Identity256::from_bytes(Sha256::digest(self.bytes.as_ref()).into())
                != self.bytes_identity
        {
            return Err(publication_input_error(
                "Edit qualification requires its original native training row",
            ));
        }
        let budget = self.bytes.material.bytes.budget().ok_or_else(|| {
            publication_input_error("Edit qualification lost its original material pool")
        })?;
        let bytes = size_of::<crate::semantic_training_view::QualifiedEditDemonstration>()
            .checked_add(4 * size_of::<usize>())
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let reservation = budget.reserve_auxiliary(
            u64::try_from(bytes).map_err(|_| SemanticTransitionError::GenerationExhausted)?,
        )?;
        let maximum_payload = COMPLETED_COMPONENT_RECEIPT_BYTES.max(42 * size_of::<u64>());
        let maximum_kind = b"component-receipt".len().max(b"hard-decode-receipt".len());
        let workspace = completed_material_extent(&[
            maximum_payload,
            maximum_payload,
            b"XLOG-COMPLETED-ACTION-CHILD\0".len(),
            4 * size_of::<u64>(),
            32,
            maximum_kind,
        ])?;
        let _workspace = budget.reserve_auxiliary(
            u64::try_from(workspace).map_err(|_| SemanticTransitionError::GenerationExhausted)?,
        )?;
        OriginalEditDemonstration::decode(
            material,
            batch_identity,
            batch_bytes,
            action,
            codebook,
            solution,
            ground,
        )?;
        self.edit_demonstration = Some(Arc::new(
            crate::semantic_training_view::QualifiedEditDemonstration {
                roots: [action, codebook, solution, ground].map(|original| {
                    Identity256::from_bytes(Sha256::digest(&original.bytes).into())
                }),
                origin: material.training_view_origin()?,
                identity: self.identity,
                bytes_identity: self.bytes_identity,
                content_identity: self.content_identity,
                _reservation: reservation,
            },
        ));
        Ok(self)
    }
}

pub(super) struct OriginalEditDemonstration {
    pub(super) lane: u64,
    pub(super) choices: [u64; COMPONENT_COUNT],
}

impl OriginalEditDemonstration {
    fn decode(
        material: &SemanticReplayMaterial,
        batch_identity: Identity256,
        batch_bytes: &[u8],
        action: &SemanticCompletedStepWitnessMaterial,
        codebook: &SemanticCompletedStepWitnessMaterial,
        solution: &SemanticCompletedStepWitnessMaterial,
        ground: &SemanticCompletedStepWitnessMaterial,
    ) -> Result<Self, SemanticTransitionError> {
        let (origin, _) = initial_episode_actor(material, batch_identity, batch_bytes)?;
        let completed_action::OriginalCompletedAction {
            predecessor,
            successor,
            bank,
            state,
            receipts,
        } = completed_action::decode(&action.bytes)?;
        if predecessor != material.predecessor_identity()
            || successor != material.evidence.successor
            || bank != (predecessor.word & 1)
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        if state.status != 0
            || state.blocks != COMPONENT_COUNT as u64
            || u64::from(state.model_generation) != origin.model_generation
            || u64::from(state.family_id) != origin.family_id
            || state.stream_serial != origin.stream_serial
            || state.proposal != origin.proposal
            || origin.proposal.checked_add(1) != Some(state.next_proposal)
            || publication_abi_bytes(&[state.action_batch]) != batch_bytes
            || state.action_batch_root != batch_identity
            || state.action_batch.actor_eligible != state.actor_eligible
            || state.action_batch.winner != state.task_evaluation.winner
            || state.action_batch.abi != ACTION_BATCH_ABI as u64
            || state.action_batch.total_return_bits != state.task_evaluation.return_bits
            || publication_semantic_receipts_digest(&state.semantic_receipts)
                != state.action_batch.semantic_receipts_digest
            || publication_action_receipts_digest_bytes(&codebook.bytes, &receipts)?
                != state.action_batch.component_receipts_digest
            || codebook.identity != state.binding_digest
            || receipts.iter().enumerate().any(|(ordinal, receipt)| {
                receipt.ordinal as usize != ordinal
                    || receipt.proposal != state.proposal
                    || receipt.catalogue_generation != state.catalogue_generation
                    || receipt.catalogue_digest != state.catalogue_digest
                    || receipt.admission_binding != state.binding_digest
            })
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let base_solves = state.task_evaluation.facts[0].eligible == 1
            && state.task_evaluation.facts[0].complete == 1;
        let lane = (0..2)
            .find(|&lane| {
                let facts = &state.task_evaluation.facts[lane + 1];
                !base_solves
                    && state.task_evaluation.lane_refusal[lane] == 0
                    && state.semantic_receipts[3 + lane * 3][0] == 0
                    && state.work[lane].added_supports > 0
                    && facts.eligible == 1
                    && facts.complete == 1
            })
            .ok_or_else(|| {
                publication_input_error(
                    "supervised edit requires its original genuinely solving native lane",
                )
            })?;
        let payload =
            completed_child_payload(solution, action.identity, b"edit-solution", lane as u64)?;
        let mut reader = SemanticMaterialReader::new(payload);
        let magic = b"XLOG-COMPLETED-EDIT-SOLUTION\0";
        if reader
            .take(magic.len())
            .map_err(SemanticTransitionError::Semantic)?
            != magic
            || reader.u64().map_err(SemanticTransitionError::Semantic)? != 1
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        require_completed_child_binding(&mut reader, ground)?;
        if reader.take(32).map_err(SemanticTransitionError::Semantic)? != batch_identity.as_bytes()
            || reader.u64().map_err(SemanticTransitionError::Semantic)? != lane as u64 + 1
            || reader.u64().map_err(SemanticTransitionError::Semantic)? != (lane * 68 + 32) as u64
            || reader.u64().map_err(SemanticTransitionError::Semantic)? != (lane * 68 + 68) as u64
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        for value in [
            state.work[lane].edit_commands,
            state.work[lane].added_supports,
            state.work[lane].defined_truth_changes,
        ] {
            if reader.u64().map_err(SemanticTransitionError::Semantic)? != value {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
        }
        require_completed_child_binding(
            &mut reader,
            &completed_receipt_material(
                action.identity,
                b"lane-admission",
                lane as u64,
                &state.semantic_receipts[3 + lane * 3],
            ),
        )?;
        for slot in 0..2 {
            require_completed_child_binding(
                &mut reader,
                &completed_receipt_material(
                    action.identity,
                    b"hard-decode-receipt",
                    (lane * 2 + slot) as u64,
                    &state.semantic_receipts[1 + lane * 3 + slot],
                ),
            )?;
        }
        for ordinal in lane * 68..(lane + 1) * 68 {
            let mut payload = Vec::with_capacity(COMPLETED_COMPONENT_RECEIPT_BYTES);
            encode_completed_component_receipt(&mut payload, receipts[ordinal]);
            require_completed_child_binding(
                &mut reader,
                &completed_action_child_material(
                    action.identity,
                    b"component-receipt",
                    ordinal as u64,
                    &payload,
                ),
            )?;
            // Historical masks, cells and pullbacks remain original evidence;
            // current scoring computes all four anew on the demonstrated prefix.
            reader
                .take(4 * 64)
                .map_err(SemanticTransitionError::Semantic)?;
        }
        reader.finish().map_err(SemanticTransitionError::Semantic)?;
        let payload = completed_child_payload(ground, action.identity, b"task-ground", 0)?;
        let mut reader = SemanticMaterialReader::new(payload);
        let magic = b"XLOG-COMPLETED-TASK-GROUND\0";
        if reader
            .take(magic.len())
            .map_err(SemanticTransitionError::Semantic)?
            != magic
            || reader.u64().map_err(SemanticTransitionError::Semantic)? != 7
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        reader
            .take(32 + 8 + 4 * 32)
            .map_err(SemanticTransitionError::Semantic)?;
        for _ in 0..4 {
            if reader
                .take(32)
                .map_err(SemanticTransitionError::Semantic)?
                .iter()
                .all(|&byte| byte == 0)
            {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
        }
        if reader.u64().map_err(SemanticTransitionError::Semantic)? == 0
            || reader.u64().map_err(SemanticTransitionError::Semantic)? == 0
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        Ok(Self {
            lane: lane as u64 + 1,
            choices: receipts.map(|receipt| u64::from(receipt.choice)),
        })
    }
}

fn completed_child_payload<'a>(
    material: &'a SemanticCompletedStepWitnessMaterial,
    owner: Identity256,
    kind: &[u8],
    ordinal: u64,
) -> Result<&'a [u8], SemanticTransitionError> {
    let mut reader = SemanticMaterialReader::new(&material.bytes);
    let magic = b"XLOG-COMPLETED-ACTION-CHILD\0";
    if reader
        .take(magic.len())
        .map_err(SemanticTransitionError::Semantic)?
        != magic
        || reader.u64().map_err(SemanticTransitionError::Semantic)? != 2
        || reader.take(32).map_err(SemanticTransitionError::Semantic)? != owner.as_bytes()
        || reader.u64().map_err(SemanticTransitionError::Semantic)? != kind.len() as u64
        || reader
            .take(kind.len())
            .map_err(SemanticTransitionError::Semantic)?
            != kind
        || reader.u64().map_err(SemanticTransitionError::Semantic)? != ordinal
    {
        return Err(SemanticTransitionError::ObservationMismatch);
    }
    let count = usize::try_from(reader.u64().map_err(SemanticTransitionError::Semantic)?)
        .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
    let payload = reader
        .take(count)
        .map_err(SemanticTransitionError::Semantic)?;
    reader.finish().map_err(SemanticTransitionError::Semantic)?;
    if completed_action_child_identity(owner, kind, ordinal) != material.identity {
        return Err(SemanticTransitionError::ObservationMismatch);
    }
    Ok(payload)
}

fn require_completed_child_binding(
    reader: &mut SemanticMaterialReader<'_>,
    material: &SemanticCompletedStepWitnessMaterial,
) -> Result<(), SemanticTransitionError> {
    if reader.take(32).map_err(SemanticTransitionError::Semantic)? != material.identity.as_bytes()
        || reader.take(32).map_err(SemanticTransitionError::Semantic)?
            != Sha256::digest(&material.bytes).as_slice()
    {
        return Err(SemanticTransitionError::ObservationMismatch);
    }
    Ok(())
}

/// The original outer execution reached this child's initializer, refused it,
/// and authenticated its actual native prefix. No child model outcome is implied.
#[derive(Clone)]
pub struct SemanticActorRefreshInitializerRefusal {
    inner: Arc<ActorRefreshInitializerRefusalOwner>,
}

struct ActorRefreshInitializerRefusalOwner {
    issuer: Arc<()>,
    scope: Arc<()>,
    proof: Arc<PreparedActorRefreshOwner>,
    target_bank: usize,
    observation: ActorRefreshInitializerObservation,
    _material_reservation: Arc<SemanticReplayMaterialReservation>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ActorRefreshInitializerObservation {
    marker: PreparedActorRefreshDevice,
    native_work: [u64; 11],
}

type ActorRefreshInitializerObservationCustody = (
    Mutex<Option<ActorRefreshInitializerObservation>>,
    Arc<SemanticReplayMaterialReservation>,
);

/// The original parent map retains both its weak proof allocation and the
/// same capacity receipt even when construction never obtains a child owner.
pub(super) struct ActorRefreshPreparationEntry {
    pub(super) proof: std::sync::Weak<PreparedActorRefreshOwner>,
    _material_reservation: Arc<SemanticReplayMaterialReservation>,
}

impl ActorRefreshPreparationEntry {
    pub(super) fn new(proof: &Arc<PreparedActorRefreshOwner>) -> Self {
        Self {
            proof: Arc::downgrade(proof),
            _material_reservation: Arc::clone(&proof._material_reservation),
        }
    }
}

pub(super) struct PreparedActorRefreshOwner {
    pub(super) kind: SemanticSourceContentGeometryKind,
    pub(super) demonstration: Option<OriginalEditDemonstration>,
    pub(super) actor_group_rows: u64,
    pub(super) edit_group_rows: u64,
    pub(super) objective_law: SemanticTaskObjectiveLaw,
    pub(super) issuer: Arc<()>,
    pub(super) scope: Arc<()>,
    pub(super) step: u64,
    logical_update: u64,
    program: Identity256,
    phase: Identity256,
    pub(super) minimum_generation: u64,
    pub(super) rng: SemanticRngBinding,
    pub(super) member: crate::semantic_training_view::FrozenPolicyGroupMember,
    pub(super) inputs: Arc<PreparedStepInputs>,
    pub(super) models: Vec<Arc<ModelGenerationOwner>>,
    pub(super) provider: Arc<CudaKernelProvider>,
    pub(super) domain: ResidentExecutionDomain,
    pub(super) execution: Arc<Mutex<ActorRefreshParentExecution>>,
    pub(super) cancelled: Arc<AtomicBool>,
    pub(super) recording_ready: Arc<AtomicBool>,
    pub(super) target: Arc<PublicationStorage>,
    pub(super) content_geometry: [SemanticPreparedSourceContentGeometry; 2],
    work: Arc<ActorRefreshWork>,
    children: Mutex<[Option<Arc<()>>; 2]>,
    construction_pending: [Arc<AtomicBool>; 2],
    _material_reservation: Arc<SemanticReplayMaterialReservation>,
}

pub(super) struct ActorRefreshConstructionBinding {
    pub(super) proof: SemanticPreparedActorRefresh,
    pub(super) bank: usize,
    pub(super) issuer: Arc<()>,
    pub(super) pending: Arc<AtomicBool>,
}

/// Only the original native segment submission may advance this owner.
/// An uncertain launch retains LaunchEntered until that same launch is joined.
pub(super) enum ActorRefreshParentExecution {
    Constructing,
    Frozen,
    LaunchEntered,
    Completed,
    NeverSubmitted,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ActorRefreshCaptureState {
    Staged,
    Recording,
    Recorded,
    Frozen,
}

/// The target reader and copied header are original prepared-step producers.
/// Acquired basis fields are written only inside the original Update bank.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct PreparedActorRefreshDevice {
    pub(super) abi: u64,
    pub(super) status: u64,
    target_control: u64,
    target_lease: u64,
    target_header: u64,
    pub(super) target_bank: u64,
    child_control: u64,
    member_ordinal: u64,
    minimum_generation: u64,
    stream_serial: u64,
    family_id: u64,
    proposal: u64,
    program: Identity256,
    phase: Identity256,
    original_origin: SemanticTrainingViewOriginRecord,
    pub(super) acquired_generation: u64,
    pub(super) model_geometry_digest: Identity256,
    pub(super) role: u64,
    pub(super) demonstrated_lane: u64,
    pub(super) demonstrated_choices: [u64; COMPONENT_COUNT],
}

// SAFETY: the padding-free C representation contains only initialized integers.
unsafe impl DeviceRepr for PreparedActorRefreshDevice {}

const _: () = assert!(size_of::<PreparedActorRefreshDevice>() == 1560);

pub(super) struct StagedActorRefresh {
    pub(super) proof: SemanticPreparedActorRefresh,
    pub(super) target_bank: usize,
    pub(super) state: ActorRefreshCaptureState,
    pub(super) device: Arc<TrackedCudaSlice<PreparedActorRefreshDevice>>,
    pub(super) native_work: Arc<TrackedCudaSlice<u64>>,
    retirement_complete: bool,
    context: Arc<Mutex<ActorRefreshContextPreparation>>,
    context_issuance: Arc<()>,
    context_pending: Arc<AtomicBool>,
    native_ceiling: [u64; 9],
    initializer_observation: Arc<ActorRefreshInitializerObservationCustody>,
    initializer_refusal: Option<SemanticActorRefreshInitializerRefusal>,
    cancellation: Option<SemanticPreparedSegmentNonSubmission>,
}

struct ActorRefreshContextPreparation {
    material: Option<OwnedPublicationMaterial>,
    material_digest: Identity256,
    material_owner: Arc<()>,
    zero: crate::device::RetainedDeviceWrite<u64>,
    marker: Option<crate::device::RetainedDeviceWrite<PreparedActorRefreshDevice>>,
    admitted: [bool; 2],
    dma_recorded: [bool; 2],
    dma_allowance: Option<std::sync::Weak<Mutex<ColdNativeAllowance>>>,
    zero_done: bool,
    restore_done: bool,
    ready: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ActorRefreshWorkInput {
    abi: u64,
    entries: u64,
    count: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ActorRefreshWorkEntry {
    member_ordinal: u64,
    proof: u64,
    native_work: u64,
    states: [u64; 2],
    readers: [u64; 2],
    results: [u64; 2],
    parents: [u64; 2],
    model_work: [ModelWorkInput; 2],
    native_ceiling: [u64; 9],
    transition_ceilings: [[u64; 9]; 2],
}

// SAFETY: both original-work ABIs contain only initialized integer fields.
unsafe impl DeviceRepr for ActorRefreshWorkInput {}
unsafe impl DeviceRepr for ActorRefreshWorkEntry {}
const _: () = assert!(size_of::<ActorRefreshWorkInput>() == 24);
const _: () = assert!(size_of::<ActorRefreshWorkEntry>() == 368);

/// One original Update's complete actor roster, not a caller-supplied count.
/// Both conditional banks retain the same member order and distinct actual
/// producers; only the bank entered by the original graph can charge work.
pub(super) struct ActorRefreshWork {
    members: Vec<(SemanticSourceContentGeometryKind, u64)>,
    inputs: [TrackedCudaSlice<ActorRefreshWorkInput>; 2],
    entries: [TrackedCudaSlice<ActorRefreshWorkEntry>; 2],
    components: Mutex<[Vec<Option<ActorRefreshObservedComponent>>; 2]>,
    frozen: Mutex<[Vec<bool>; 2]>,
    initialization: Mutex<[ActorRefreshMetadataUploads; 2]>,
    uploads: Mutex<[Option<ActorRefreshMetadataUploads>; 2]>,
    material_reservation: Arc<SemanticReplayMaterialReservation>,
}

struct ActorRefreshMetadataUploads {
    entries: state_restoration::OriginalDeviceWrite,
    header: state_restoration::OriginalDeviceWrite,
    poisoned: bool,
    cursor: usize,
}

impl ActorRefreshMetadataUploads {
    fn complete(
        &mut self,
        domain: &ResidentExecutionDomain,
        provider: &CudaKernelProvider,
        stream: &Arc<CudaStream>,
        may_submit: bool,
        allowance: Option<&Arc<Mutex<ColdNativeAllowance>>>,
    ) -> Result<(), SemanticTransitionError> {
        while self.cursor < 2 {
            let write = if self.cursor == 0 {
                &mut self.entries
            } else {
                &mut self.header
            };
            let may_submit = may_submit && !self.poisoned;
            write.resolve_with_dma(
                domain,
                stream,
                provider,
                &mut self.poisoned,
                may_submit,
                allowance,
            )?;
            self.cursor += 1;
        }
        Ok(())
    }

    fn retire(&mut self, stream: &Arc<CudaStream>) -> Result<(), SemanticTransitionError> {
        self.entries.retire_without_result(stream)?;
        self.header.retire_without_result(stream)
    }

    fn unresolved(&self) -> bool {
        self.poisoned || self.entries.pending() || self.header.pending()
    }
}

#[derive(Clone)]
pub(super) struct ActorRefreshObservedComponent {
    pub(super) kind: SemanticSourceContentGeometryKind,
    pub(super) member_ordinal: u64,
    pub(super) instance: Identity256,
    pub(super) marker: DeviceMemoryView<PreparedActorRefreshDevice>,
    pub(super) native_work: DeviceMemoryView<u64>,
    pub(super) states: [DeviceMemoryView<DeviceState>; 2],
    pub(super) readers: [DeviceMemoryView<PublicationLease>; 2],
    pub(super) results: [DeviceMemoryView<PreparedStepResult>; 2],
    pub(super) parents: [DeviceMemoryView<PublicationHeader>; 2],
    pub(super) model_actual: [DeviceMemoryView<u64>; 2],
    pub(super) model_recordings: [crate::semantic_work::FrozenModelWorkRecording; 2],
    pub(super) model_event_records: [Vec<ModelWorkEvent>; 2],
    pub(super) native_ceiling: [u64; 9],
    pub(super) transition_ceilings: [[u64; 9]; 2],
    initializer_observation: Arc<ActorRefreshInitializerObservationCustody>,
    model_events: [Option<DeviceMemoryView<ModelWorkEvent>>; 2],
    model_inputs: [ModelWorkInput; 2],
    pub(super) material_reservation: Arc<SemanticReplayMaterialReservation>,
    pub(super) completion_reservation: Arc<SemanticReplayMaterialReservation>,
}

impl ActorRefreshObservedComponent {
    pub(super) fn retain_initializer_refusal(
        &self,
        marker: PreparedActorRefreshDevice,
        native_work: &[u64],
    ) -> Result<(), SemanticTransitionError> {
        if marker.abi != 1
            || marker.status != 2
            || marker.member_ordinal != self.member_ordinal
            || marker.role
                != u64::from(self.kind == SemanticSourceContentGeometryKind::CurrentDemonstration)
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let observation = ActorRefreshInitializerObservation {
            marker,
            native_work: native_work
                .try_into()
                .map_err(|_| SemanticTransitionError::ObservationMismatch)?,
        };
        let mut original = self
            .initializer_observation
            .as_ref()
            .0
            .lock()
            .map_err(|_| {
                publication_input_error("original actor refusal observation lock is poisoned")
            })?;
        if original.is_some_and(|original| original != observation) {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        *original = Some(observation);
        Ok(())
    }
}

impl ActorRefreshWork {
    fn allocate(
        provider: &CudaKernelProvider,
        stream: &Arc<CudaStream>,
        members: Vec<(SemanticSourceContentGeometryKind, u64)>,
        budget: &SemanticReplayMaterialBudget,
    ) -> Result<Self, SemanticTransitionError> {
        let rows = members.len();
        let observation_node = OwnedPublicationMaterial::tree_node_bound(
            size_of::<(u64, SemanticSourceContentGeometryKind, u64)>(),
            size_of::<PreparedActorRefreshCompletionObservations>(),
        )?;
        let write_metadata = state_restoration::OriginalDeviceWrite::metadata_allocation_bytes::<
            ActorRefreshWorkEntry,
        >()
        .checked_add(
            state_restoration::OriginalDeviceWrite::metadata_allocation_bytes::<
                ActorRefreshWorkInput,
            >(),
        )
        .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let bytes = rows
            .checked_mul(
                size_of::<(SemanticSourceContentGeometryKind, u64)>()
                    + 2 * size_of::<Option<ActorRefreshObservedComponent>>()
                    + 2 * size_of::<bool>()
                    + 4 * size_of::<ActorRefreshWorkEntry>()
                    + observation_node,
            )
            .and_then(|bytes| bytes.checked_add(4 * size_of::<ActorRefreshWorkInput>()))
            .and_then(|bytes| bytes.checked_add(4 * write_metadata))
            .and_then(|bytes| bytes.checked_add(size_of::<Self>() + 4 * size_of::<usize>()))
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let material_reservation = Arc::new(budget.reserve_auxiliary(
            u64::try_from(bytes).map_err(|_| SemanticTransitionError::GenerationExhausted)?,
        )?);
        let inputs = [
            allocate_publication(provider, 1)?,
            allocate_publication(provider, 1)?,
        ];
        let entries = [
            allocate_publication(provider, members.len())?,
            allocate_publication(provider, members.len())?,
        ];
        let empty = vec![ActorRefreshWorkEntry::default(); members.len()];
        let stage = |bank: usize| {
            Ok::<_, SemanticTransitionError>(ActorRefreshMetadataUploads {
                entries: state_restoration::OriginalDeviceWrite::new_with_owner(
                    stream,
                    &empty,
                    entries[bank].view(),
                    false,
                    Some(Arc::clone(&material_reservation)),
                )?,
                header: state_restoration::OriginalDeviceWrite::new_with_owner(
                    stream,
                    &[ActorRefreshWorkInput {
                        abi: 0,
                        entries: entries[bank].device_ptr_value(),
                        count: members.len() as u64,
                    }],
                    inputs[bank].view(),
                    false,
                    Some(Arc::clone(&material_reservation)),
                )?,
                poisoned: false,
                cursor: 0,
            })
        };
        let initialization = [stage(0)?, stage(1)?];
        let components = [vec![None; members.len()], vec![None; members.len()]];
        let frozen = [vec![false; members.len()], vec![false; members.len()]];
        Ok(Self {
            members,
            inputs,
            entries,
            components: Mutex::new(components),
            frozen: Mutex::new(frozen),
            initialization: Mutex::new(initialization),
            uploads: Mutex::new([None, None]),
            material_reservation,
        })
    }

    fn initialize(
        &self,
        domain: &ResidentExecutionDomain,
        provider: &CudaKernelProvider,
        stream: &Arc<CudaStream>,
        may_submit: bool,
        allowance: Option<&Arc<Mutex<ColdNativeAllowance>>>,
    ) -> Result<(), SemanticTransitionError> {
        let mut original = self.initialization.lock().map_err(|_| {
            publication_input_error("original actor initialization custody is poisoned")
        })?;
        for bank in &mut *original {
            bank.complete(domain, provider, stream, may_submit, allowance)?;
        }
        Ok(())
    }

    pub(super) fn metadata_dma_native_work_ceiling(
        members: usize,
    ) -> Result<[u64; 9], SemanticTransitionError> {
        let members =
            u64::try_from(members).map_err(|_| SemanticTransitionError::GenerationExhausted)?;
        let bytes = actor_work_add(
            actor_work_mul(members, size_of::<ActorRefreshWorkEntry>() as u64)?,
            size_of::<ActorRefreshWorkInput>() as u64,
        )?;
        let ceiling = [8, 0, 0, 0, 0, 0, 0, 0, actor_work_mul(4, bytes)?];
        native_work_bound::native_work_ceiling_units(ceiling)?;
        Ok(ceiling)
    }

    fn record(
        &self,
        bank: usize,
        recorder: &mut LaunchRecorder,
    ) -> Result<(), SemanticTransitionError> {
        recorder.read(&self.inputs[bank]);
        recorder.read(&self.entries[bank]);
        let components = self
            .components
            .lock()
            .map_err(|_| publication_input_error("original actor work custody lock is poisoned"))?;
        for component in &components[bank] {
            let component = component.as_ref().ok_or_else(|| {
                publication_input_error("original Update must retain every actor refresh producer")
            })?;
            recorder.read(&component.marker);
            recorder.read(&component.native_work);
            for index in 0..2 {
                recorder.read(&component.states[index]);
                recorder.read(&component.readers[index]);
                recorder.read(&component.results[index]);
                recorder.read(&component.parents[index]);
                recorder.read(&component.model_actual[index]);
                if let Some(events) = &component.model_events[index] {
                    recorder.read(events);
                }
            }
        }
        Ok(())
    }
}

fn actor_work_add(a: u64, b: u64) -> Result<u64, SemanticTransitionError> {
    a.checked_add(b)
        .ok_or(SemanticTransitionError::GenerationExhausted)
}

fn actor_work_mul(a: u64, b: u64) -> Result<u64, SemanticTransitionError> {
    a.checked_mul(b)
        .ok_or(SemanticTransitionError::GenerationExhausted)
}

fn actor_work_hash(ceiling: &mut [u64; 9], bytes: u64) -> Result<(), SemanticTransitionError> {
    let blocks = actor_work_add(bytes, 9 + 63)? / 64;
    native_work_bound::add_native_work_ceiling(ceiling, [0, 0, 0, 0, 0, 0, 0, blocks, 32])
}

/// Bound the same operation-10 initializer from its retained publication and
/// semantic arena geometry. These are producer loop ceilings, not execution
/// charges or a substitute for the enclosing Update's original allowance.
pub(super) fn actor_initialize_native_work_ceiling(
    child: &SemanticTransitionSession,
) -> Result<[u64; 9], SemanticTransitionError> {
    let storage = child
        .publication
        .as_ref()
        .ok_or(SemanticTransitionError::NotBound)?;
    let directory = &storage.bank_templates[0];
    let range = |role| {
        directory
            .iter()
            .find(|range| range.role == role && range.index == 0)
            .ok_or(SemanticTransitionError::ObservationMismatch)
    };
    let n = directory.len() as u64;
    let t = storage.layouts.len() as u64;
    let contract = storage.contract_value;
    let rows = actor_work_add(contract.window_capacity, contract.feedback_capacity)?;
    let (task, _) = child
        .task
        .as_ref()
        .ok_or(SemanticTransitionError::NotBound)?;
    let queries = task.spec.statement_records.len() as u64;
    let mut ceiling = [0; 9];
    // Both original directories traverse the same canonical table, layout,
    // alias and storage validators. The complete step-input validator is a
    // conservative superset with an empty copy roster; reuse its counting law.
    let validation =
        native_work_bound::step_input_producer_native_work_ceiling(storage, &[], directory)?;
    native_work_bound::add_native_work_ceiling(&mut ceiling, validation)?;
    native_work_bound::add_native_work_ceiling(&mut ceiling, validation)?;
    let pairs = actor_work_mul(n, n.saturating_sub(1))? / 2;
    let window = contract.window_capacity;
    let source = actor_work_add(
        actor_work_add(
            window,
            actor_work_mul(window, window.saturating_sub(1))? / 2,
        )?,
        actor_work_add(
            actor_work_mul(window, contract.terminal_token_count)?,
            actor_work_add(window, actor_work_mul(window, actor_work_add(window, 1)?)?)?,
        )?,
    )?;
    let mut visits = actor_work_add(source, actor_work_add(contract.prefix_capacity, window)?)?;
    visits = actor_work_add(
        visits,
        actor_work_add(n, actor_work_add(actor_work_mul(n, n)?, pairs)?)?,
    )?;
    // Bound original directory, shape, source, feedback and model lookups.
    visits = actor_work_add(
        visits,
        actor_work_add(
            actor_work_mul(n, actor_work_add(actor_work_add(n, t)?, rows)?)?,
            pairs,
        )?,
    )?;
    visits = actor_work_add(
        visits,
        actor_work_add(
            actor_work_mul(8, n)?,
            actor_work_mul(queries, actor_work_add(n, 1 + 8 + 42 + 42)?)?,
        )?,
    )?;
    visits = actor_work_add(
        visits,
        actor_work_add(
            range(48)?.length_bytes / 8,
            actor_work_add(size_of::<PublicationHeader>() as u64 / 8, 2 + 3 + 4 * 3)?,
        )?,
    )?;
    let descriptor = child.descriptor();
    let statements = descriptor.arena[3];
    let supports = descriptor.arena[4];
    let versions = descriptor.arena[5];
    // Resident preflight scans each finite arena table and the original heads.
    // Noneditable restored queries perform at most two original truth calls
    // per query (initial query and feedback), each one statement-table scan.
    let truth_calls = if task.spec.program.editable_program().is_some() {
        0
    } else {
        actor_work_mul(2, queries)?
    };
    visits = actor_work_add(
        visits,
        actor_work_add(
            actor_work_add(statements, supports)?,
            actor_work_add(versions, statements)?,
        )?,
    )?;
    visits = actor_work_add(visits, actor_work_mul(truth_calls, statements)?)?;
    let graph_calls = actor_work_add(1, truth_calls)?;
    let receipt_bytes =
        size_of::<crate::semantic_hypergraph::SemanticResidentReceiptRecord>() as u64;
    // Clear/copy, refusal, view, statement, version, command and handle receipt
    // writes are separately bounded by the owner's fixed receipt extent.
    let graph_bytes = actor_work_mul(graph_calls, actor_work_mul(8, receipt_bytes)?)?;
    let intents = range(30)?
        .length_bytes
        .checked_sub(size_of::<IntentQueueHeader>() as u64)
        .filter(|bytes| bytes % size_of::<IntentEntry>() as u64 == 0)
        .map(|bytes| bytes / size_of::<IntentEntry>() as u64)
        .ok_or(SemanticTransitionError::ObservationMismatch)?;
    visits = actor_work_add(
        visits,
        actor_work_add(actor_work_mul(intents, 1 + 5 * 4)?, 4)?,
    )?;
    native_work_bound::add_native_work_ceiling(
        &mut ceiling,
        [
            actor_work_add(1, graph_calls)?,
            visits,
            0,
            0,
            0,
            0,
            0,
            0,
            actor_work_add(
                graph_bytes,
                actor_work_add(
                    actor_work_mul(
                        contract.feedback_capacity,
                        size_of::<RawFeedbackRecord>() as u64,
                    )?,
                    actor_work_add(
                        size_of::<DeviceState>() as u64,
                        actor_work_add(
                            actor_work_mul(2, 6 * 8 + 4 + 3 * 8)?,
                            actor_work_add(64 + 16, actor_work_mul(intents, 25 * 8 + 80)?)?,
                        )?,
                    )?,
                )?,
            )?,
        ],
    )?;
    // Fresh completion groups name actual input origins, never tensor contents.
    native_work_bound::add_native_work_ceiling(&mut ceiling, [0, 3 * n, 0, 0, 0, 0, 0, 0, 528])?;
    for _ in directory
        .iter()
        .filter(|range| matches!(range.role, 1 | 4..=13))
    {
        actor_work_hash(&mut ceiling, 64)?;
        actor_work_hash(&mut ceiling, 80)?;
        native_work_bound::add_native_work_ceiling(&mut ceiling, [0, 0, 0, 0, 0, 0, 0, 0, 144])?;
    }
    native_work_bound::add_native_work_ceiling(
        &mut ceiling,
        native_work_bound::publication_record_identity_native_work_ceiling(size_of::<
            CompletionCoverage,
        >() as u64)?,
    )?;
    // The original initializer derives a branch origin from compact coordinates.
    actor_work_hash(&mut ceiling, 212)?;
    native_work_bound::add_native_work_ceiling(&mut ceiling, [0, 0, 0, 0, 0, 0, 0, 0, 388])?;
    native_work_bound::add_native_work_ceiling(
        &mut ceiling,
        native_work_report::publication_model_schema_hash_ceiling(contract.model_contract_layout)?,
    )?;
    let model_identity_bytes = b"xlog.semantic.model-identity.v2\0".len() as u64 + 32 + 8 + 32;
    actor_work_hash(&mut ceiling, model_identity_bytes)?;
    native_work_bound::add_native_work_ceiling(
        &mut ceiling,
        [0, 0, 0, 0, 0, 0, 0, 0, model_identity_bytes + 8 + 72],
    )?;
    // Partitioned payload SHA padding adds at most one extra block per intent
    // above a single full-payload hash. Identity and chain hashes are distinct.
    actor_work_hash(&mut ceiling, range(31)?.length_bytes)?;
    native_work_bound::add_native_work_ceiling(
        &mut ceiling,
        [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            actor_work_mul(intents, 1 + 4 + 2)?,
            actor_work_mul(intents, 3 * 32)?,
        ],
    )?;
    native_work_bound::native_work_ceiling_units(ceiling)?;
    Ok(ceiling)
}

pub(super) struct ActorRefreshInitialEpisodes {
    pub(super) index: Identity256,
    pub(super) episodes: Vec<(SemanticTrainingViewOriginRecord, Identity256)>,
    pub(super) actors: Vec<SemanticTrainingViewOriginRecord>,
}

pub(super) fn initial_episode_actor(
    material: &SemanticReplayMaterial,
    batch_identity: Identity256,
    batch_bytes: &[u8],
) -> Result<(SemanticTrainingViewOriginRecord, bool), SemanticTransitionError> {
    if material.kind != SemanticTransitionKind::Proposal
        || batch_bytes.len() != size_of::<SemanticActionBatchReceipt>()
        || Identity256::from_bytes(Sha256::digest(batch_bytes).into()) != batch_identity
    {
        return Err(publication_input_error(
            "initial actor requires its complete original native action batch",
        ));
    }
    // SAFETY: this complete integer-only native ABI has its exact extent above.
    let batch = unsafe {
        std::ptr::read_unaligned(batch_bytes.as_ptr().cast::<SemanticActionBatchReceipt>())
    };
    let header = material.predecessor.bank.header;
    let state = material.predecessor.bank.state;
    let rng = header.rng_binding()?;
    let successor = material.evidence.successor;
    let attempt = material.evidence.range(33)?.attempt()?;
    let next = u64::from(rng.proposal)
        .checked_add(1)
        .filter(|next| *next <= u64::from(u32::MAX))
        .ok_or(SemanticTransitionError::GenerationExhausted)?;
    if batch.abi != ACTION_BATCH_ABI as u64
        || batch.actor_eligible > 1
        || batch_identity != attempt.action_receipts_digest
        || batch.proposal != u64::from(rng.proposal)
        || batch.stream_serial != rng.stream_serial
        || batch.family_id != u64::from(rng.family_id)
        || batch.model_generation != u64::from(rng.model_generation)
        || batch.action_law_generation != state.catalogue_generation
        || batch.catalogue_digest != state.catalogue_digest
        || batch.component_count != COMPONENT_COUNT as u64
        || batch.candidate_count != 3
        || batch.winner > 2
        || batch.base_word != header.publication_word
        || batch.next_word != successor.word
        || batch.base_logical_digest != header.logical_digest
        || batch.rng_base != u64::from(rng.proposal) * COMPONENT_COUNT as u64
        || batch.rng_span != COMPONENT_COUNT as u64
        || batch.rng_successor != next * COMPONENT_COUNT as u64
        || batch.semantic_receipts_digest != attempt.semantic_receipts_digest
    {
        return Err(SemanticTransitionError::ObservationMismatch);
    }
    Ok((
        crate::semantic_training_view::origin_record(material.training_view_origin()?),
        batch.actor_eligible == 1,
    ))
}

impl SemanticTransitionSession {
    /// Bind every original sealed episode in original index order. The trusted
    /// typed importer verifies complete index coverage before this call; native
    /// batch receipts, not row count or host flags, determine qualified actors.
    pub fn bind_actor_refresh_initial_episodes<B: AsRef<[u8]>>(
        &mut self,
        index_identity: Identity256,
        initial_episodes: &[(SemanticReplayMaterial, Identity256, B)],
    ) -> Result<u64, SemanticTransitionError> {
        self.ensure_quiescent()?;
        if index_identity == Identity256::default() || self.prepared_segment.is_some() {
            return Err(publication_input_error(
                "initial actor roster must precede original prepared work",
            ));
        }
        let mut episodes = Vec::with_capacity(initial_episodes.len());
        let mut actors = Vec::new();
        for (material, batch_identity, batch_bytes) in initial_episodes {
            let (origin, actor) =
                initial_episode_actor(material, *batch_identity, batch_bytes.as_ref())?;
            if episodes.iter().any(|(previous, _)| previous == &origin) {
                return Err(publication_input_error(
                    "initial episode roster repeats an original action",
                ));
            }
            episodes.push((origin, *batch_identity));
            if actor {
                actors.push(origin);
            }
        }
        let count = u64::try_from(actors.len())
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
        if let Some(original) = &self.actor_refresh_initial {
            if original.index != index_identity
                || original.episodes != episodes
                || original.actors != actors
            {
                return Err(publication_input_error(
                    "initial actor roster differs from its original sealed index",
                ));
            }
        } else {
            self.actor_refresh_initial = Some(ActorRefreshInitialEpisodes {
                index: index_identity,
                episodes,
                actors,
            });
        }
        Ok(count)
    }

    /// Retain the real model input owners of a particular original Update.
    /// The released parent authenticates the builder's immutable provenance;
    /// it is never reacquired or used as a future Update publication.
    pub fn prepare_actor_refresh(
        &mut self,
        step: &SemanticPreparedStep,
        released_parent: &SemanticPublishedLease,
        program_ordinal: u64,
        member_ordinal: u64,
        material: &SemanticReplayMaterial,
        batch_identity: Identity256,
        batch_bytes: &[u8],
        content_geometry: [SemanticPreparedSourceContentGeometry; 2],
    ) -> Result<SemanticPreparedActorRefresh, SemanticTransitionError> {
        self.prepare_policy_refresh(
            step,
            released_parent,
            program_ordinal,
            member_ordinal,
            material,
            batch_identity,
            batch_bytes,
            content_geometry,
            SemanticSourceContentGeometryKind::Current,
            None,
        )
    }

    /// Score the original solving edit under this Update's current native law.
    /// The original complete tuple supplies every causal condition; this role
    /// creates neither a sampled action nor a new world outcome.
    pub fn prepare_edit_demonstration(
        &mut self,
        step: &SemanticPreparedStep,
        released_parent: &SemanticPublishedLease,
        program_ordinal: u64,
        member_ordinal: u64,
        material: &SemanticReplayMaterial,
        batch_identity: Identity256,
        batch_bytes: &[u8],
        action: &SemanticCompletedStepWitnessMaterial,
        codebook: &SemanticCompletedStepWitnessMaterial,
        solution: &SemanticCompletedStepWitnessMaterial,
        ground: &SemanticCompletedStepWitnessMaterial,
        content_geometry: [SemanticPreparedSourceContentGeometry; 2],
    ) -> Result<SemanticPreparedActorRefresh, SemanticTransitionError> {
        self.require_prepared_replay_parent(step, released_parent)?;
        let member = self
            .checked_prepared_step(step, false)?
            .prepared
            .as_ref()
            .and_then(|prepared| prepared.training_view.as_ref())
            .and_then(|training| {
                training
                    .edit_group_members()
                    .iter()
                    .find(|member| member.ordinal == member_ordinal)
            })
            .ok_or_else(|| {
                publication_input_error(
                    "demonstration row is outside the frozen supervised-edit group",
                )
            })?;
        let roots = member.edit_demonstration_material_roots.ok_or_else(|| {
            publication_input_error("supervised edit lacks its original frozen material byte roots")
        })?;
        for (original, expected) in [action, codebook, solution, ground].into_iter().zip(roots) {
            if Sha256::digest(&original.bytes).as_slice() != expected.as_bytes() {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
        }
        for geometry in &content_geometry {
            geometry.require_original_codebook_material(codebook)?;
        }
        // The canonical encoders reserve exact payload/header extents. Only
        // one original receipt payload and one child byte buffer coexist.
        let maximum_payload = COMPLETED_COMPONENT_RECEIPT_BYTES.max(42 * size_of::<u64>());
        let maximum_kind = b"component-receipt".len().max(b"hard-decode-receipt".len());
        let workspace = completed_material_extent(&[
            maximum_payload,
            maximum_payload,
            b"XLOG-COMPLETED-ACTION-CHILD\0".len(),
            4 * size_of::<u64>(),
            32,
            maximum_kind,
        ])?;
        let _workspace = content_geometry[0].material_budget().reserve_auxiliary(
            u64::try_from(workspace).map_err(|_| SemanticTransitionError::GenerationExhausted)?,
        )?;
        let demonstration = OriginalEditDemonstration::decode(
            material,
            batch_identity,
            batch_bytes,
            action,
            codebook,
            solution,
            ground,
        )?;
        self.prepare_policy_refresh(
            step,
            released_parent,
            program_ordinal,
            member_ordinal,
            material,
            batch_identity,
            batch_bytes,
            content_geometry,
            SemanticSourceContentGeometryKind::CurrentDemonstration,
            Some(demonstration),
        )
    }

    fn prepare_policy_refresh(
        &mut self,
        step: &SemanticPreparedStep,
        released_parent: &SemanticPublishedLease,
        program_ordinal: u64,
        member_ordinal: u64,
        material: &SemanticReplayMaterial,
        batch_identity: Identity256,
        batch_bytes: &[u8],
        content_geometry: [SemanticPreparedSourceContentGeometry; 2],
        kind: SemanticSourceContentGeometryKind,
        demonstration: Option<OriginalEditDemonstration>,
    ) -> Result<SemanticPreparedActorRefresh, SemanticTransitionError> {
        self.require_prepared_replay_parent(step, released_parent)?;
        self.require_prepared_structure_mutable()?;
        if self
            .actor_refresh_preparations
            .contains_key(&(step.token, kind, member_ordinal))
        {
            return Err(publication_input_error(
                "actor refresh retains one original attempt for this Update member",
            ));
        }
        let address = self
            .prepared_segment
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?
            .program_steps
            .get(&step.token)
            .ok_or_else(|| {
                publication_input_error(
                    "actor refresh requires the original admitted program address",
                )
            })?;
        if address.ordinal != program_ordinal {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let logical_update = address
            .logical_update
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let phase = address.phase;
        let owner = self.checked_prepared_step(step, false)?;
        let prepared = owner
            .prepared
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let training = prepared.training_view.as_ref().ok_or_else(|| {
            publication_input_error("actor refresh requires the original frozen actor roster")
        })?;
        let roster = if kind == SemanticSourceContentGeometryKind::CurrentDemonstration {
            training.edit_group_members()
        } else {
            training.actor_group_members()
        };
        let member = *roster
            .iter()
            .find(|member| member.ordinal == member_ordinal)
            .ok_or_else(|| {
                publication_input_error("actor refresh row is outside the frozen actor group")
            })?;
        let actor_group_rows = u64::try_from(training.actor_group_members().len())
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
        let edit_group_rows = u64::try_from(training.edit_group_members().len())
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
        let objective_law = self
            .task_objective_law()
            .ok_or(SemanticTransitionError::NotBound)?;
        for (bank, geometry) in content_geometry.iter().enumerate() {
            if geometry.kind() != kind {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
            geometry.require_original_actor_refresh(self, step, bank, &member, material)?;
        }
        let inputs = Arc::clone(
            owner
                .inputs
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
        );
        let preparation_node = OwnedPublicationMaterial::tree_node_bound(
            size_of::<(u64, SemanticSourceContentGeometryKind, u64)>(),
            size_of::<ActorRefreshPreparationEntry>(),
        )?;
        // One marker read belongs to the parent completion cache and one to
        // each of the two child banks. A read owns at most two live payloads:
        // pinned+projected before completion, or retained+caller afterwards.
        let marker_read_bytes = size_of::<Mutex<PublicationRead<PreparedActorRefreshDevice>>>()
            .checked_add(2 * size_of::<usize>())
            .and_then(|bytes| bytes.checked_add(2 * size_of::<PreparedActorRefreshDevice>()))
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let observation_bytes = size_of::<ActorRefreshInitializerObservationCustody>()
            .checked_add(size_of::<ActorRefreshInitializerRefusalOwner>())
            .and_then(|bytes| bytes.checked_add(4 * size_of::<usize>()))
            .and_then(|bytes| bytes.checked_mul(2))
            .and_then(|bytes| bytes.checked_add(marker_read_bytes.checked_mul(3)?))
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let metadata_bytes = training
            .actor_group_members()
            .len()
            .checked_add(training.edit_group_members().len())
            .and_then(|count| {
                count.checked_mul(size_of::<(SemanticSourceContentGeometryKind, u64)>())
            })
            .and_then(|bytes| {
                bytes.checked_add(
                    inputs
                        .model_slots
                        .len()
                        .checked_mul(size_of::<Arc<ModelGenerationOwner>>())?,
                )
            })
            .and_then(|bytes| {
                bytes.checked_add(
                    size_of::<PreparedActorRefreshOwner>()
                        + 8 * size_of::<usize>()
                        + preparation_node,
                )
            })
            .and_then(|bytes| bytes.checked_add(observation_bytes))
            .and_then(|bytes| {
                bytes.checked_add(
                    size_of::<SemanticReplayMaterialReservation>() + 2 * size_of::<usize>(),
                )
            })
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let material_reservation = Arc::new(
            content_geometry[0].material_budget().reserve_auxiliary(
                u64::try_from(metadata_bytes)
                    .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            )?,
        );
        let policy_members = training
            .actor_group_members()
            .iter()
            .map(|member| (SemanticSourceContentGeometryKind::Current, member.ordinal))
            .chain(training.edit_group_members().iter().map(|member| {
                (
                    SemanticSourceContentGeometryKind::CurrentDemonstration,
                    member.ordinal,
                )
            }))
            .collect::<Vec<_>>();
        let (actual_origin, actor) = initial_episode_actor(material, batch_identity, batch_bytes)?;
        if (kind == SemanticSourceContentGeometryKind::Current && !actor)
            || actual_origin != member.origin
            || demonstration.is_some()
                != (kind == SemanticSourceContentGeometryKind::CurrentDemonstration)
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let models = inputs
            .model_slots
            .iter()
            .map(|slots| {
                if slots[0] != slots[1] {
                    return Err(SemanticTransitionError::ObservationMismatch);
                }
                inputs
                    .storage
                    .allocations
                    .get(slots[0])
                    .and_then(PublicationAllocation::model_owner)
                    .ok_or(SemanticTransitionError::ObservationMismatch)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if models.len() != inputs.storage.model_memory.allocation_bytes.len() {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let rng = if kind == SemanticSourceContentGeometryKind::CurrentDemonstration {
            material.predecessor.bank.header.rng_binding()?
        } else {
            let original = self.actor_refresh_initial.as_ref().ok_or_else(|| {
                publication_input_error("actor refresh lacks the complete initial actor roster")
            })?;
            let program = self
                .actor_refresh_program
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?;
            let initial_count = u64::try_from(original.actors.len())
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
            let actor_slot = if let Some(index) = original
                .actors
                .iter()
                .position(|origin| *origin == member.origin)
            {
                if !original
                    .episodes
                    .iter()
                    .any(|(origin, batch)| *origin == member.origin && *batch == batch_identity)
                {
                    return Err(SemanticTransitionError::ObservationMismatch);
                }
                index as u64
            } else {
                initial_count
                    .checked_add(
                        program
                            .main_origins
                            .iter()
                            .find(|assignment| {
                                assignment.origin == member.origin
                                    && assignment.batch == batch_identity
                                    && assignment.batch_bytes == batch_bytes
                            })
                            .map(|assignment| assignment.slot)
                            .ok_or_else(|| {
                                publication_input_error(
                                    "actor origin has no authenticated original program assignment",
                                )
                            })?,
                    )
                    .ok_or(SemanticTransitionError::GenerationExhausted)?
            };
            let stride = initial_count
                .checked_add(program.proposals)
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
            if actor_slot >= stride || logical_update >= program.logical_updates {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
            let mut rng = program
                .original_rng
                .ok_or(SemanticTransitionError::NotBound)?;
            let end = program
                .logical_updates
                .checked_mul(stride)
                .and_then(|span| rng.stream_serial.checked_add(span))
                .filter(|end| *end < 1u64 << 56)
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
            rng.stream_serial = logical_update
                .checked_mul(stride)
                .and_then(|offset| offset.checked_add(actor_slot))
                .and_then(|offset| rng.stream_serial.checked_add(offset))
                .and_then(|serial| serial.checked_add(1))
                .filter(|serial| *serial <= end)
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
            rng.proposal = 0;
            rng
        };
        let program = self
            .actor_refresh_program
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let work = if let Some(original) = self.actor_refresh_work.get(&step.token) {
            if original.members != policy_members {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
            Arc::clone(original)
        } else {
            let work = Arc::new(ActorRefreshWork::allocate(
                &self.provider,
                &self.stream,
                policy_members,
                &content_geometry[0].material_budget(),
            )?);
            self.actor_refresh_work
                .insert(step.token, Arc::clone(&work));
            work
        };
        // The Session owns every exact staging command before any upload can
        // enter. An uncertain command remains on this same original Update.
        work.initialize(
            &self.domain,
            &self.provider,
            &self.stream,
            self.original_session_completion_may_submit(),
            self.graph.cold_work_allowance().as_ref(),
        )?;
        let proof = SemanticPreparedActorRefresh {
            inner: Arc::new(PreparedActorRefreshOwner {
                kind,
                demonstration,
                actor_group_rows,
                edit_group_rows,
                objective_law,
                issuer: Arc::clone(&self.publication_issuer),
                scope: Arc::clone(&step.scope),
                step: step.token,
                logical_update,
                program: program.identity,
                phase,
                minimum_generation: released_parent.header.model_generation,
                rng,
                member,
                inputs,
                models,
                provider: Arc::clone(&self.provider),
                domain: self.domain.clone(),
                execution: self.prepared_parent_execution(step)?,
                cancelled: Arc::clone(
                    &self
                        .prepared_segment
                        .as_ref()
                        .ok_or(SemanticTransitionError::NotBound)?
                        .cancelled,
                ),
                recording_ready: Arc::clone(
                    &self
                        .prepared_segment
                        .as_ref()
                        .expect("original Update scope")
                        .recording_ready,
                ),
                target: Arc::clone(self.prepared_publication()?),
                content_geometry,
                _material_reservation: Arc::clone(&material_reservation),
                work,
                children: Mutex::new([None, None]),
                construction_pending: std::array::from_fn(|_| Arc::new(AtomicBool::new(false))),
            }),
        };
        for geometry in &proof.inner.content_geometry {
            geometry.bind_original_actor_refresh(&proof.inner)?;
        }
        if kind == SemanticSourceContentGeometryKind::Current {
            if let Some(assignment) = self.actor_refresh_program.as_mut().and_then(|program| {
                program
                    .main_origins
                    .iter_mut()
                    .find(|assignment| assignment.origin == member.origin)
            }) {
                match assignment.replay {
                    actor_refresh_program::AssignmentReplayProof::Unresolved => {
                        assignment.replay = actor_refresh_program::AssignmentReplayProof::Joined;
                    }
                    actor_refresh_program::AssignmentReplayProof::Joined => (),
                }
            }
        }
        self.actor_refresh_preparations.insert(
            (step.token, kind, member_ordinal),
            ActorRefreshPreparationEntry::new(&proof.inner),
        );
        Ok(proof)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "original constructor retains the admitted graph geometry, program and cold operation"
    )]
    pub fn prepare_actor_refresh_construction(
        &self,
        update: &SemanticPreparedStep,
        bank: usize,
        proof: &SemanticPreparedActorRefresh,
        records: crate::SemanticAdmissionRecords,
        capacities: crate::SemanticHypergraphCapacities,
        limits: crate::SemanticAdmissionLimits,
        program: Option<Arc<crate::SemanticProgramAdmission>>,
        semantic_context: SemanticWorldContext,
        work: SemanticColdNativeWork,
    ) -> Result<SemanticTransitionSessionConstruction, SemanticTransitionError> {
        self.ensure_quiescent()?;
        self.require_actor_refresh_construction_target(update, bank, proof)?;
        self.require_prepared_structure_mutable()?;
        if proof.inner.cancelled.load(Ordering::Acquire)
            || matches!(
                *proof
                    .inner
                    .execution
                    .lock()
                    .map_err(|_| publication_input_error(
                        "original actor submission custody lock is poisoned"
                    ))?,
                ActorRefreshParentExecution::NeverSubmitted
            )
        {
            return Err(publication_input_error(
                "cancelled actor cannot begin Session construction",
            ));
        }
        let model_context = proof.inner.content_geometry[bank].frozen_model_context(
            self.codebooks
                .model_catalogue
                .as_ref()
                .map(|(catalogue, _)| catalogue),
        )?;
        let graph = self
            .provider
            .prepare_semantic_graph_construction(
                &proof.inner.domain,
                capacities,
                records,
                limits,
                work,
                self.replay_material_budget.clone(),
            )
            .map_err(SemanticTransitionError::Semantic)?;
        let binding = Arc::new(ActorRefreshConstructionBinding {
            proof: proof.clone(),
            bank,
            issuer: Arc::new(()),
            pending: Arc::clone(&proof.inner.construction_pending[bank]),
        });
        {
            let mut children = proof.inner.children.lock().map_err(|_| {
                publication_input_error("original actor child issuance lock is poisoned")
            })?;
            if proof.inner.cancelled.load(Ordering::Acquire) || children[bank].is_some() {
                return Err(publication_input_error(
                    "actor construction is issued once per original bank",
                ));
            }
            children[bank] = Some(Arc::clone(&binding.issuer));
            binding.pending.store(true, Ordering::Release);
        }
        Ok(SemanticTransitionSessionConstruction {
            graph: Some(graph),
            admitted_graph: None,
            program,
            model_context,
            semantic_context,
            session: None,
            completed: None,
            binding,
            replay_material_budget: self.replay_material_budget.clone(),
            retired: false,
        })
    }

    pub fn resolve_actor_refresh_construction(
        &self,
        update: &SemanticPreparedStep,
        bank: usize,
        proof: &SemanticPreparedActorRefresh,
        original: &mut SemanticTransitionSessionConstruction,
    ) -> Result<Arc<Mutex<Option<SemanticTransitionSession>>>, SemanticTransitionError> {
        self.require_actor_refresh_construction_target(update, bank, proof)?;
        self.require_actor_refresh_construction_binding(bank, proof, &original.binding)?;
        let cancelled = proof.inner.cancelled.load(Ordering::Acquire)
            || matches!(
                *proof
                    .inner
                    .execution
                    .lock()
                    .map_err(|_| publication_input_error(
                        "original actor submission custody lock is poisoned"
                    ))?,
                ActorRefreshParentExecution::NeverSubmitted
            );
        let may_submit = !cancelled
            && self.original_session_completion_may_submit()
            && self.original_prepared_non_owner_effects_are_clear_except_actor_construction(Some(
                &original.binding,
            ));
        original.resolve(may_submit)
    }

    pub fn retire_actor_refresh_construction(
        &self,
        update: &SemanticPreparedStep,
        bank: usize,
        proof: &SemanticPreparedActorRefresh,
        outer: &SemanticPreparedSegmentNonSubmission,
        original: &mut SemanticTransitionSessionConstruction,
    ) -> Result<(), SemanticTransitionError> {
        self.require_actor_refresh_construction_target(update, bank, proof)?;
        self.require_actor_refresh_construction_binding(bank, proof, &original.binding)?;
        self.prepared_segment
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?
            .require_non_submission(outer)?;
        self.require_original_prepared_graph_retirement()?;
        if !proof.inner.cancelled.load(Ordering::Acquire)
            || !matches!(
                *proof
                    .inner
                    .execution
                    .lock()
                    .map_err(|_| publication_input_error(
                        "original actor submission custody lock is poisoned"
                    ))?,
                ActorRefreshParentExecution::NeverSubmitted
            )
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        original.retire()
    }

    fn require_actor_refresh_construction_target(
        &self,
        update: &SemanticPreparedStep,
        bank: usize,
        proof: &SemanticPreparedActorRefresh,
    ) -> Result<(), SemanticTransitionError> {
        let build = self
            .prepared_segment
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        build.check_retained(update, &self.publication_issuer)?;
        if bank > 1
            || !Arc::ptr_eq(&update.issuer, &proof.inner.issuer)
            || !Arc::ptr_eq(&update.scope, &proof.inner.scope)
            || update.token != proof.inner.step
            || !Arc::ptr_eq(&self.provider, &proof.inner.provider)
            || !Arc::ptr_eq(&build.actor_refresh_execution, &proof.inner.execution)
            || !Arc::ptr_eq(&build.cancelled, &proof.inner.cancelled)
            || build
                .tokens
                .iter()
                .position(|token| *token == update.token)
                .is_none_or(|index| build.transitions[index] != SemanticTransitionKind::Update)
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        Ok(())
    }

    fn require_actor_refresh_construction_binding(
        &self,
        bank: usize,
        proof: &SemanticPreparedActorRefresh,
        binding: &Arc<ActorRefreshConstructionBinding>,
    ) -> Result<(), SemanticTransitionError> {
        let children = proof.inner.children.lock().map_err(|_| {
            publication_input_error("original actor child issuance lock is poisoned")
        })?;
        if binding.bank != bank
            || !Arc::ptr_eq(&binding.proof.inner, &proof.inner)
            || !Arc::ptr_eq(&binding.pending, &proof.inner.construction_pending[bank])
            || children[bank]
                .as_ref()
                .is_none_or(|issuer| !Arc::ptr_eq(issuer, &binding.issuer))
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        Ok(())
    }

    pub(super) fn has_pending_actor_refresh_construction_except(
        &self,
        original: Option<&Arc<ActorRefreshConstructionBinding>>,
    ) -> bool {
        self.has_pending_actor_refresh_construction_except_owners(original, None)
    }

    pub(super) fn has_pending_actor_refresh_construction_except_cancellation(
        &self,
        cancellation: Option<&PreparedSegmentState>,
    ) -> bool {
        self.has_pending_actor_refresh_construction_except_owners(None, cancellation)
    }

    fn has_pending_actor_refresh_construction_except_owners(
        &self,
        original: Option<&Arc<ActorRefreshConstructionBinding>>,
        cancellation: Option<&PreparedSegmentState>,
    ) -> bool {
        self.actor_refresh_preparations
            .values()
            .filter_map(|original| original.proof.upgrade())
            .any(|proof| {
                proof
                    .construction_pending
                    .iter()
                    .enumerate()
                    .any(|(bank, pending)| {
                        pending.load(Ordering::Acquire)
                            && original.is_none_or(|original| {
                                original.bank != bank
                                    || !Arc::ptr_eq(&original.proof.inner, &proof)
                                    || !Arc::ptr_eq(&original.pending, pending)
                            })
                            && cancellation.is_none_or(|build| {
                                !Arc::ptr_eq(&build.issuer, &self.publication_issuer)
                                    || !Arc::ptr_eq(&proof.issuer, &build.issuer)
                                    || !Arc::ptr_eq(&proof.scope, &build.scope)
                                    || !Arc::ptr_eq(&proof.cancelled, &build.cancelled)
                                    || !Arc::ptr_eq(
                                        &proof.execution,
                                        &build.actor_refresh_execution,
                                    )
                                    || build
                                        .tokens
                                        .iter()
                                        .position(|token| *token == proof.step)
                                        .is_none_or(|index| {
                                            build.transitions[index]
                                                != SemanticTransitionKind::Update
                                        })
                            })
                    })
            })
    }

    /// Cold-stage original context with the target's retained CURRENT owners.
    /// No numerical model bytes are copied, zeroed, hashed, or observed here.
    /// Actual initialization and basis validation belong to the same captured
    /// Update branch before its genuine Recompute and new Proposal.
    pub fn restore_actor_refresh_context(
        &mut self,
        material: &SemanticReplayMaterial,
        resolved: SemanticResolvedReplayMaterial,
        proof: &SemanticPreparedActorRefresh,
        target_bank: usize,
    ) -> Result<(), SemanticTransitionError> {
        if target_bank > 1
            || material.kind != SemanticTransitionKind::Proposal
            || !Arc::ptr_eq(&self.provider, &proof.inner.provider)
            || crate::semantic_training_view::origin_record(material.training_view_origin()?)
                != proof.inner.member.origin
        {
            return Err(publication_input_error(
                "actor context requires its exact original row and current model owner",
            ));
        }
        let (decoded, material_digest) = resolved.into_original(material)?;
        if let Some(original) = &self.actor_refresh {
            let context = original
                .context
                .lock()
                .map_err(|_| publication_input_error("actor context custody is poisoned"))?;
            if !Arc::ptr_eq(&original.proof.inner, &proof.inner)
                || original.target_bank != target_bank
                || context.material_digest != material_digest
                || !Arc::ptr_eq(&context.material_owner, &material.proof_owner)
            {
                return Err(publication_input_error(
                    "actor context changed its original restoration",
                ));
            }
            drop(context);
            return self.resolve_actor_refresh_context(proof, target_bank);
        }
        if proof.inner.cancelled.load(Ordering::Acquire)
            || matches!(
                *proof
                    .inner
                    .execution
                    .lock()
                    .map_err(|_| publication_input_error(
                        "original actor submission custody lock is poisoned"
                    ))?,
                ActorRefreshParentExecution::NeverSubmitted
            )
        {
            return Err(publication_input_error(
                "cancelled actor context cannot begin original staging",
            ));
        }
        self.ensure_quiescent()?;
        let device = Arc::new(allocate_publication(&self.provider, 1)?);
        let native_work = Arc::new(allocate_publication(&self.provider, 11)?);
        let stream = Arc::clone(proof.inner.domain.execution_stream());
        let zero =
            crate::device::RetainedDeviceWrite::new(&stream, &[0u64; 11], native_work.view())
                .map_err(|error| runtime_error("original actor work staging", error))?;
        let context = Arc::new(Mutex::new(ActorRefreshContextPreparation {
            material: Some(decoded),
            material_digest,
            material_owner: Arc::clone(&material.proof_owner),
            zero,
            marker: None,
            admitted: [false; 2],
            dma_recorded: [false; 2],
            dma_allowance: self
                .graph
                .cold_work_allowance()
                .as_ref()
                .map(Arc::downgrade),
            zero_done: false,
            restore_done: false,
            ready: false,
        }));
        {
            let mut children =
                proof.inner.children.lock().map_err(|_| {
                    publication_input_error("actor context custody lock is poisoned")
                })?;
            if children[target_bank].as_ref().is_some_and(|issuer| {
                !Arc::ptr_eq(issuer, &self.publication_issuer)
                    || self
                        .actor_refresh_construction
                        .as_ref()
                        .is_none_or(|construction| {
                            !Arc::ptr_eq(&construction.proof.inner, &proof.inner)
                                || construction.bank != target_bank
                                || !Arc::ptr_eq(&construction.issuer, issuer)
                        })
            }) {
                return Err(publication_input_error(
                    "actor context is staged once per original conditional bank",
                ));
            }
            children[target_bank] = Some(Arc::clone(&self.publication_issuer));
        }
        self.domain = proof.inner.domain.clone();
        self.stream = stream;
        self.actor_refresh = Some(StagedActorRefresh {
            proof: proof.clone(),
            target_bank,
            state: ActorRefreshCaptureState::Staged,
            device,
            native_work,
            retirement_complete: false,
            context,
            context_issuance: Arc::new(()),
            context_pending: Arc::new(AtomicBool::new(true)),
            native_ceiling: [0; 9],
            initializer_observation: Arc::new((Mutex::new(None), proof.material_reservation())),
            initializer_refusal: None,
            cancellation: None,
        });
        self.resolve_actor_refresh_context(proof, target_bank)
    }

    /// Continue only the original child context and its retained restoration.
    pub fn resolve_actor_refresh_context(
        &mut self,
        proof: &SemanticPreparedActorRefresh,
        target_bank: usize,
    ) -> Result<(), SemanticTransitionError> {
        let original = self
            .actor_refresh
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if !Arc::ptr_eq(&original.proof.inner, &proof.inner)
            || original.target_bank != target_bank
            || original.state != ActorRefreshCaptureState::Staged
        {
            return Err(publication_input_error(
                "actor context continuation changed its original child",
            ));
        }
        let context = Arc::clone(&original.context);
        let issuance = Arc::clone(&original.context_issuance);
        let pending = Arc::clone(&original.context_pending);
        let device = Arc::clone(&original.device);
        let mut retained = context
            .lock()
            .map_err(|_| publication_input_error("actor context custody is poisoned"))?;
        if retained.ready {
            return Ok(());
        }
        let allowance = self.graph.cold_work_allowance();
        if retained.dma_allowance.as_ref().is_some_and(|issued| {
            allowance
                .as_ref()
                .is_none_or(|actual| !issued.ptr_eq(&Arc::downgrade(actual)))
        }) || retained.dma_allowance.is_none() && allowance.is_some()
        {
            return Err(publication_input_error(
                "original actor context changed its native tally owner",
            ));
        }
        if !retained.zero_done {
            if !retained.admitted[0] {
                self.provider
                    .admit_launch_metadata_htod(11 * size_of::<u64>());
                retained.admitted[0] = true;
            }
            if !retained.zero.entered() {
                self.ensure_quiescent_except_actor_context(&issuance)?;
                if let Some(allowance) = &allowance {
                    allowance
                        .lock()
                        .map_err(|_| {
                            publication_input_error("original cold allowance is poisoned")
                        })?
                        .require_submitted_dma(11 * size_of::<u64>(), retained.dma_recorded[0])?;
                }
                let ActorRefreshContextPreparation {
                    zero, dma_recorded, ..
                } = &mut *retained;
                let submission = zero.enqueue(&self.stream);
                if zero.submitted() {
                    if let Some(allowance) = &allowance {
                        allowance
                            .lock()
                            .map_err(|_| {
                                publication_input_error("original cold allowance is poisoned")
                            })?
                            .record_submitted_dma(11 * size_of::<u64>(), &mut dma_recorded[0])?;
                    } else {
                        dma_recorded[0] = true;
                    }
                }
                submission
                    .map_err(|error| runtime_error("original actor work initialization", error))?;
            }
            retained
                .zero
                .resolve()
                .map_err(|error| runtime_error("original actor work completion", error))?;
            retained.zero_done = true;
        }
        if !retained.restore_done {
            let restored = if self.state_material_restore_started() {
                self.resolve_state_material_restore()?
            } else {
                self.ensure_quiescent_except_actor_context(&issuance)?;
                let material = retained.material.take().ok_or_else(|| {
                    publication_input_error("actor context lost its original resolved material")
                })?;
                self.restore_decoded_state_material(
                    material,
                    retained.material_digest,
                    None,
                    Some(RestoredModelOwners::Current {
                        owners: &proof.inner.models,
                        minimum_generation: proof.inner.minimum_generation,
                    }),
                )?
            };
            if restored.is_some() {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
            retained.restore_done = true;
        }
        if retained.marker.is_none() {
            self.ensure_quiescent_except_actor_context(&issuance)?;
            let native_ceiling = actor_initialize_native_work_ceiling(self)?;
            self.actor_refresh
                .as_mut()
                .expect("retained original actor")
                .native_ceiling = native_ceiling;
            let child = self
                .publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?;
            let marker = PreparedActorRefreshDevice {
                abi: 1,
                status: 1,
                target_control: proof.inner.target.control.device_ptr_value(),
                target_lease: *proof.inner.inputs.reader.device_ptr(),
                target_header: proof.inner.inputs.header.device_ptr_value(),
                target_bank: target_bank as u64,
                child_control: child.control.device_ptr_value(),
                member_ordinal: proof.inner.member.ordinal,
                minimum_generation: proof.inner.minimum_generation,
                stream_serial: proof.inner.rng.stream_serial,
                family_id: u64::from(proof.inner.rng.family_id),
                proposal: u64::from(proof.inner.rng.proposal),
                program: proof.inner.program,
                phase: proof.inner.phase,
                original_origin: proof.inner.member.origin,
                acquired_generation: 0,
                model_geometry_digest: Identity256::default(),
                role: u64::from(proof.is_demonstration()),
                demonstrated_lane: proof
                    .inner
                    .demonstration
                    .as_ref()
                    .map_or(0, |original| original.lane),
                demonstrated_choices: proof
                    .inner
                    .demonstration
                    .as_ref()
                    .map_or([0; COMPONENT_COUNT], |original| original.choices),
            };
            retained.marker = Some(
                crate::device::RetainedDeviceWrite::new(&self.stream, &[marker], device.view())
                    .map_err(|error| runtime_error("original actor marker staging", error))?,
            );
        }
        if !retained.admitted[1] {
            self.provider
                .admit_launch_metadata_htod(size_of::<PreparedActorRefreshDevice>());
            retained.admitted[1] = true;
        }
        let ActorRefreshContextPreparation {
            marker,
            dma_recorded,
            ..
        } = &mut *retained;
        let marker = marker.as_mut().expect("original actor marker");
        if !marker.entered() {
            self.ensure_quiescent_except_actor_context(&issuance)?;
            if let Some(allowance) = &allowance {
                allowance
                    .lock()
                    .map_err(|_| publication_input_error("original cold allowance is poisoned"))?
                    .require_submitted_dma(
                        size_of::<PreparedActorRefreshDevice>(),
                        dma_recorded[1],
                    )?;
            }
            let submission = marker.enqueue(&self.stream);
            if marker.submitted() {
                if let Some(allowance) = &allowance {
                    allowance
                        .lock()
                        .map_err(|_| {
                            publication_input_error("original cold allowance is poisoned")
                        })?
                        .record_submitted_dma(
                            size_of::<PreparedActorRefreshDevice>(),
                            &mut dma_recorded[1],
                        )?;
                } else {
                    dma_recorded[1] = true;
                }
            }
            submission
                .map_err(|error| runtime_error("original actor marker initialization", error))?;
        }
        marker
            .resolve()
            .map_err(|error| runtime_error("original actor marker completion", error))?;
        let mut rng = proof.inner.rng;
        rng.model_generation = u32::try_from(proof.inner.minimum_generation)
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
        self.rng = Some(rng);
        self.next_proposal = u64::from(rng.proposal);
        retained.ready = true;
        pending.store(false, Ordering::Release);
        Ok(())
    }

    pub(super) fn actor_refresh_context_issuance(&self) -> Option<Arc<()>> {
        self.actor_refresh
            .as_ref()
            .map(|original| Arc::clone(&original.context_issuance))
    }

    pub(super) fn has_pending_actor_refresh_context_except(
        &self,
        except: Option<&Arc<()>>,
    ) -> bool {
        self.actor_refresh.as_ref().is_some_and(|original| {
            original.context_pending.load(Ordering::Acquire)
                && except.is_none_or(|issuer| !Arc::ptr_eq(issuer, &original.context_issuance))
        })
    }

    pub fn actor_refresh_context_started(
        &self,
        proof: &SemanticPreparedActorRefresh,
        bank: usize,
    ) -> Result<bool, SemanticTransitionError> {
        if bank > 1 || !Arc::ptr_eq(&self.provider, &proof.inner.provider) {
            return Err(publication_input_error(
                "actor context changed its original provider or bank",
            ));
        }
        match &self.actor_refresh {
            None => Ok(false),
            Some(original)
                if Arc::ptr_eq(&original.proof.inner, &proof.inner)
                    && original.target_bank == bank =>
            {
                Ok(true)
            }
            Some(_) => Err(publication_input_error(
                "actor context changed its original child",
            )),
        }
    }

    /// Record the CURRENT basis bridge inside the original target bank, after
    /// its input producer and before the child's genuine Recompute and Proposal.
    pub fn record_prepared_actor_refresh(
        &mut self,
        update: &SemanticPreparedStep,
        bank: usize,
        child: &mut SemanticTransitionSession,
        proof: &SemanticPreparedActorRefresh,
    ) -> Result<(), SemanticTransitionError> {
        self.require_prepared_actor_refresh(update, bank, proof)?;
        let staged = child
            .actor_refresh
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if staged.target_bank != bank
            || !Arc::ptr_eq(&staged.proof.inner, &proof.inner)
            || staged.state != ActorRefreshCaptureState::Staged
        {
            return Err(publication_input_error(
                "actor bridge records once in its original conditional bank",
            ));
        }
        let retirement = self
            .prepared_segment
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?
            .graph_retirement
            .clone()
            .ok_or_else(|| {
                publication_input_error(
                    "actor capture requires the original outer graph retirement owner",
                )
            })?;
        let mut recorder = child.kernel_recorder()?;
        let child_build = child
            .prepared_segment
            .as_mut()
            .ok_or(SemanticTransitionError::NotBound)?;
        if !Arc::ptr_eq(&child_build.cancelled, &proof.inner.cancelled)
            || !Arc::ptr_eq(&child_build.actor_refresh_execution, &proof.inner.execution)
            || child_build.graph_retirement.is_some()
        {
            return Err(publication_input_error(
                "actor child must retain its sole original outer executable",
            ));
        }
        child_build.graph_retirement = Some(retirement);
        child_build.capturing = true;
        child.graph.enter_transition();
        let staged = child
            .actor_refresh
            .as_mut()
            .ok_or(SemanticTransitionError::NotBound)?;
        staged.state = ActorRefreshCaptureState::Recording;
        let device = Arc::clone(&staged.device);
        let native_work = Arc::clone(&staged.native_work);
        let mut descriptor = child.descriptor();
        descriptor.publication = PublicationCommand {
            control: child
                .publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?
                .control
                .device_ptr_value(),
            lease: device.device_ptr_value(),
            operation: 10,
            native_work: native_work.device_ptr_value(),
        };
        proof.inner.target.record(&mut recorder);
        recorder.read(&proof.inner.inputs.reader);
        recorder.read(&proof.inner.inputs.header);
        recorder.read_write(device.as_ref());
        recorder.read_write(native_work.as_ref());
        let execute = child.execute.clone();
        enqueue_recorded(&child.domain, &mut child.poisoned, recorder, |enqueue| {
            let mut params = [(&mut descriptor as *mut Descriptor).cast()];
            // SAFETY: all target, child, model and proof allocations belong to
            // the original outer capture and have been retained and recorded.
            unsafe {
                execute.launch_raw_in(
                    enqueue,
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    &mut params,
                    false,
                )
            }
            .map_err(|error| XlogError::Kernel(error.to_string()))
        })?;
        child
            .actor_refresh
            .as_mut()
            .expect("retained original actor bridge")
            .state = ActorRefreshCaptureState::Recorded;
        Ok(())
    }

    /// Freeze only the metadata of the child already embedded in the outer
    /// executable. This never creates or submits an independent executable.
    pub fn finish_prepared_actor_refresh(
        &self,
        update: &SemanticPreparedStep,
        bank: usize,
        child: &mut SemanticTransitionSession,
        proof: &SemanticPreparedActorRefresh,
    ) -> Result<(), SemanticTransitionError> {
        let build = self
            .prepared_segment
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        build.check_retained(update, &self.publication_issuer)?;
        if build.submitted || build.cancelled.load(Ordering::Acquire) {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let staged = child
            .actor_refresh
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if bank != staged.target_bank
            || !Arc::ptr_eq(&staged.proof.inner, &proof.inner)
            || !Arc::ptr_eq(&update.issuer, &proof.inner.issuer)
            || !Arc::ptr_eq(&update.scope, &proof.inner.scope)
            || update.token != proof.inner.step
            || !Arc::ptr_eq(
                &self.prepared_parent_execution(update)?,
                &proof.inner.execution,
            )
            || !matches!(
                staged.state,
                ActorRefreshCaptureState::Recorded | ActorRefreshCaptureState::Frozen
            )
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        if staged.state == ActorRefreshCaptureState::Recorded {
            child.freeze_prepared_segment_metadata()?;
            child
                .actor_refresh
                .as_mut()
                .expect("retained original actor bridge")
                .state = ActorRefreshCaptureState::Frozen;
        }
        let work = &proof.inner.work;
        let slot = work
            .members
            .iter()
            .position(|member| *member == (proof.inner.kind, proof.inner.member.ordinal))
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let mut frozen = work
            .frozen
            .lock()
            .map_err(|_| publication_input_error("original actor work freeze lock is poisoned"))?;
        frozen[bank][slot] = true;
        if frozen[bank].iter().all(|frozen| *frozen) {
            let mut uploads = work.uploads.lock().map_err(|_| {
                publication_input_error("original actor metadata custody lock is poisoned")
            })?;
            if uploads[bank].is_none() {
                let components = work.components.lock().map_err(|_| {
                    publication_input_error("original actor work custody lock is poisoned")
                })?;
                let entries = components[bank]
                    .iter()
                    .map(|component| {
                        let component = component
                            .as_ref()
                            .ok_or(SemanticTransitionError::ObservationMismatch)?;
                        Ok(ActorRefreshWorkEntry {
                            member_ordinal: component.member_ordinal,
                            proof: *component.marker.device_ptr(),
                            native_work: *component.native_work.device_ptr(),
                            states: [
                                *component.states[0].device_ptr(),
                                *component.states[1].device_ptr(),
                            ],
                            readers: [
                                *component.readers[0].device_ptr(),
                                *component.readers[1].device_ptr(),
                            ],
                            results: [
                                *component.results[0].device_ptr(),
                                *component.results[1].device_ptr(),
                            ],
                            parents: [
                                *component.parents[0].device_ptr(),
                                *component.parents[1].device_ptr(),
                            ],
                            model_work: component.model_inputs,
                            native_ceiling: component.native_ceiling,
                            transition_ceilings: component.transition_ceilings,
                        })
                    })
                    .collect::<Result<Vec<_>, SemanticTransitionError>>()?;
                let entry_write = state_restoration::OriginalDeviceWrite::new_with_owner(
                    &self.stream,
                    &entries,
                    work.entries[bank].view(),
                    false,
                    Some(Arc::clone(&work.material_reservation)),
                )?;
                let header_write = state_restoration::OriginalDeviceWrite::new_with_owner(
                    &self.stream,
                    &[ActorRefreshWorkInput {
                        abi: 1,
                        entries: work.entries[bank].device_ptr_value(),
                        count: work.members.len() as u64,
                    }],
                    work.inputs[bank].view(),
                    false,
                    Some(Arc::clone(&work.material_reservation)),
                )?;
                uploads[bank] = Some(ActorRefreshMetadataUploads {
                    entries: entry_write,
                    header: header_write,
                    poisoned: false,
                    cursor: 0,
                });
            }
            uploads[bank]
                .as_mut()
                .expect("retained original actor metadata")
                .complete(
                    &self.domain,
                    &self.provider,
                    &self.stream,
                    self.original_session_completion_may_submit(),
                    self.graph.cold_work_allowance().as_ref(),
                )?;
        }
        Ok(())
    }

    pub(super) fn record_prepared_actor_refresh_work_entry(
        &self,
        proof: &SemanticPreparedActorRefresh,
        recorder: &mut LaunchRecorder,
    ) -> Result<u64, SemanticTransitionError> {
        let build = self
            .prepared_segment
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if !Arc::ptr_eq(&build.issuer, &proof.inner.issuer)
            || !Arc::ptr_eq(&build.scope, &proof.inner.scope)
            || !Arc::ptr_eq(&build.cancelled, &proof.inner.cancelled)
            || !self
                .actor_refresh_work
                .get(&proof.inner.step)
                .is_some_and(|work| Arc::ptr_eq(work, &proof.inner.work))
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let bank = self
            .steps
            .get(&proof.inner.step)
            .and_then(|owner| owner.prepared.as_ref())
            .and_then(|prepared| prepared.model_work.as_ref())
            .and_then(|work| work.capture_bank)
            .ok_or(SemanticTransitionError::NotBound)?;
        let work = &proof.inner.work;
        let slot = work
            .members
            .iter()
            .position(|member| *member == (proof.inner.kind, proof.inner.member.ordinal))
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        // These entries are filled only after the same child R/P graph and its
        // original model recordings have frozen. Capture records their stable
        // addresses without reading future execution output.
        recorder.read(&work.entries[bank]);
        let components = work
            .components
            .lock()
            .map_err(|_| publication_input_error("original actor work custody lock is poisoned"))?;
        let component = components[bank][slot]
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        recorder.read(&component.marker);
        for operation in 0..2 {
            recorder.read(&component.states[operation]);
            recorder.read(&component.readers[operation]);
            recorder.read(&component.results[operation]);
            recorder.read(&component.parents[operation]);
        }
        work.entries[bank]
            .device_ptr_value()
            .checked_add(
                slot.checked_mul(size_of::<ActorRefreshWorkEntry>())
                    .ok_or(SemanticTransitionError::GenerationExhausted)? as u64,
            )
            .ok_or(SemanticTransitionError::GenerationExhausted)
    }

    /// Authenticate a child step's retained CURRENT model owners without
    /// reading, recording, or executing the original Update or child.
    pub fn require_prepared_actor_refresh_basis(
        &self,
        update: &SemanticPreparedStep,
        bank: usize,
        child: &SemanticTransitionSession,
        child_step: &SemanticPreparedStep,
        proof: &SemanticPreparedActorRefresh,
    ) -> Result<(), SemanticTransitionError> {
        self.require_actor_refresh_construction_target(update, bank, proof)?;
        let staged = child
            .actor_refresh
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let build = child
            .prepared_segment
            .as_ref()
            .ok_or(SemanticTransitionError::NotCaptured)?;
        build.check_retained(child_step, &child.publication_issuer)?;
        let storage = child
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let inputs = child
            .steps
            .get(&child_step.token)
            .and_then(|owner| owner.inputs.as_ref())
            .ok_or(SemanticTransitionError::NotBound)?;
        if staged.target_bank != bank
            || !Arc::ptr_eq(&staged.proof.inner, &proof.inner)
            || staged.context_pending.load(Ordering::Acquire)
            || proof.inner.cancelled.load(Ordering::Acquire)
            || !Arc::ptr_eq(&child.provider, &proof.inner.provider)
            || !Arc::ptr_eq(
                child.domain.execution_stream(),
                proof.inner.domain.execution_stream(),
            )
            || !Arc::ptr_eq(&build.cancelled, &proof.inner.cancelled)
            || !Arc::ptr_eq(&build.actor_refresh_execution, &proof.inner.execution)
            || build.transitions
                != [
                    SemanticTransitionKind::Recompute,
                    SemanticTransitionKind::Proposal,
                ]
            || !Arc::ptr_eq(&inputs.storage, storage)
            || inputs.model_slots.len() != proof.inner.models.len()
            || inputs
                .model_slots
                .iter()
                .zip(&proof.inner.models)
                .any(|(slots, expected)| {
                    slots[0] != slots[1]
                        || storage
                            .allocations
                            .get(slots[0])
                            .and_then(PublicationAllocation::model_owner)
                            .is_none_or(|owner| !Arc::ptr_eq(&owner, expected))
                })
        {
            return Err(publication_input_error(
                "actor basis requires its original target and child model owners",
            ));
        }
        Ok(())
    }

    pub(super) fn require_prepared_actor_refresh(
        &self,
        update: &SemanticPreparedStep,
        bank: usize,
        proof: &SemanticPreparedActorRefresh,
    ) -> Result<(), SemanticTransitionError> {
        self.checked_prepared_step(update, true)?;
        if bank > 1
            || !Arc::ptr_eq(&update.issuer, &proof.inner.issuer)
            || !Arc::ptr_eq(&update.scope, &proof.inner.scope)
            || update.token != proof.inner.step
            || !Arc::ptr_eq(
                &self.prepared_parent_execution(update)?,
                &proof.inner.execution,
            )
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let owner = &self.steps[&update.token];
        let prepared = owner
            .prepared
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if !prepared.inputs_recorded
            || !Arc::ptr_eq(
                owner
                    .inputs
                    .as_ref()
                    .ok_or(SemanticTransitionError::NotBound)?,
                &proof.inner.inputs,
            )
            || self.prepared_transition_kind(update)? != SemanticTransitionKind::Update
        {
            return Err(publication_input_error(
                "actor bridge requires this Update's original recorded input producer",
            ));
        }
        Ok(())
    }

    pub(super) fn prepared_actor_refresh_device(
        &self,
        proof: &SemanticPreparedActorRefresh,
    ) -> Result<Arc<TrackedCudaSlice<PreparedActorRefreshDevice>>, SemanticTransitionError> {
        let staged = self
            .actor_refresh
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let build = self
            .prepared_segment
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if !Arc::ptr_eq(&staged.proof.inner, &proof.inner)
            || !matches!(
                staged.state,
                ActorRefreshCaptureState::Recorded | ActorRefreshCaptureState::Frozen
            )
            || build.transitions
                != [
                    SemanticTransitionKind::Recompute,
                    SemanticTransitionKind::Proposal,
                ]
            || build.next != 2
            || build.active
        {
            return Err(publication_input_error(
                "actor VJP requires its genuine recorded Recompute and new Proposal",
            ));
        }
        let work = &proof.inner.work;
        let slot = work
            .members
            .iter()
            .position(|member| *member == (proof.inner.kind, proof.inner.member.ordinal))
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let mut components = work
            .components
            .lock()
            .map_err(|_| publication_input_error("original actor work custody lock is poisoned"))?;
        if components[staged.target_bank][slot].is_none() {
            let recompute_owner = self
                .steps
                .get(&build.tokens[0])
                .ok_or(SemanticTransitionError::NotBound)?;
            let proposal_owner = self
                .steps
                .get(&build.tokens[1])
                .ok_or(SemanticTransitionError::NotBound)?;
            let recompute = recompute_owner
                .prepared
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?;
            let proposal = proposal_owner
                .prepared
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?;
            let recompute_work = recompute
                .model_work
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?;
            let proposal_work = proposal
                .model_work
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?;
            components[staged.target_bank][slot] = Some(ActorRefreshObservedComponent {
                kind: proof.inner.kind,
                member_ordinal: proof.inner.member.ordinal,
                instance: self
                    .publication
                    .as_ref()
                    .ok_or(SemanticTransitionError::NotBound)?
                    .instance,
                marker: staged.device.view(),
                material_reservation: proof.material_reservation(),
                completion_reservation: Arc::clone(&work.material_reservation),
                native_work: staged.native_work.view(),
                states: [
                    recompute.branches[0].state.view(),
                    proposal.branches[1].state.view(),
                ],
                readers: [recompute.reader.view(), proposal.reader.view()],
                results: [recompute.result.view(), proposal.result.view()],
                parents: [
                    recompute_owner
                        .inputs
                        .as_ref()
                        .ok_or(SemanticTransitionError::NotBound)?
                        .header
                        .view(),
                    proposal_owner
                        .inputs
                        .as_ref()
                        .ok_or(SemanticTransitionError::NotBound)?
                        .header
                        .view(),
                ],
                model_actual: [recompute_work.actual.view(), proposal_work.actual.view()],
                model_recordings: [
                    recompute_work
                        .recording_for_bank(0)
                        .frozen_certificate()
                        .map_err(publication_input_error)?,
                    proposal_work
                        .recording_for_bank(1)
                        .frozen_certificate()
                        .map_err(publication_input_error)?,
                ],
                model_event_records: [
                    recompute_work.events_for_bank(0).to_vec(),
                    proposal_work.events_for_bank(1).to_vec(),
                ],
                native_ceiling: staged.native_ceiling,
                transition_ceilings:
                    native_work_bound::actor_refresh_transition_native_work_ceilings(self)?,
                initializer_observation: Arc::clone(&staged.initializer_observation),
                model_events: [
                    recompute_work.event_view_for_bank(0),
                    proposal_work.event_view_for_bank(1),
                ],
                model_inputs: [
                    recompute_work.descriptor_for_bank(0),
                    proposal_work.descriptor_for_bank(1),
                ],
            });
        }
        Ok(Arc::clone(&staged.device))
    }

    /// Attach only the original native-owned full actor roster to the target
    /// transition. The numerical producer cannot substitute an aggregate tally.
    pub(super) fn attach_prepared_actor_refresh_work(
        &self,
        step: &SemanticPreparedStep,
        bank: usize,
        descriptor: &mut Descriptor,
        recorder: &mut LaunchRecorder,
    ) -> Result<(), SemanticTransitionError> {
        self.checked_prepared_step(step, true)?;
        if bank > 1 || descriptor.publication.operation != 0 {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        if let Some(work) = self.actor_refresh_work.get(&step.token) {
            if self.prepared_transition_kind(step)? != SemanticTransitionKind::Update {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
            work.record(bank, recorder)?;
            descriptor.publication.native_work = work.inputs[bank].device_ptr_value();
        }
        Ok(())
    }

    pub(super) fn prepared_actor_refresh_work_components(
        &self,
        step: &SemanticPreparedStep,
        bank: usize,
    ) -> Result<Vec<ActorRefreshObservedComponent>, SemanticTransitionError> {
        let build = self
            .prepared_segment
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        build.check_retained(step, &self.publication_issuer)?;
        if !build.submitted
            || build.capturing
            || !build.transfers.as_ref().is_some_and(|transfers| {
                transfers.terminal_wait == SemanticSegmentTerminalWait::Complete
            })
        {
            return Err(publication_input_error(
                "original actor work observation requires its same completed graph wait",
            ));
        }
        if self
            .steps
            .get(&step.token)
            .and_then(|step| step.prepared.as_ref())
            .is_none()
        {
            return Err(SemanticTransitionError::NotBound);
        }
        if bank > 1 {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let Some(work) = self.actor_refresh_work.get(&step.token) else {
            return Ok(Vec::new());
        };
        let frozen = work
            .frozen
            .lock()
            .map_err(|_| publication_input_error("original actor work freeze lock is poisoned"))?;
        if !frozen[bank].iter().all(|frozen| *frozen) {
            return Err(publication_input_error(
                "original actor work must be fully frozen before observation",
            ));
        }
        if !work.uploads.lock().map_err(|_| {
            publication_input_error("original actor metadata custody lock is poisoned")
        })?[bank]
            .as_ref()
            .is_some_and(|uploads| uploads.cursor == 2)
        {
            return Err(publication_input_error(
                "original actor metadata upload must complete before observation",
            ));
        }
        let components = work
            .components
            .lock()
            .map_err(|_| publication_input_error("original actor work custody lock is poisoned"))?;
        components[bank]
            .iter()
            .cloned()
            .map(|component| component.ok_or(SemanticTransitionError::ObservationMismatch))
            .collect()
    }

    pub(super) fn require_prepared_actor_refresh_work_frozen(
        &self,
    ) -> Result<(), SemanticTransitionError> {
        for (&token, work) in &self.actor_refresh_work {
            if work
                .initialization
                .lock()
                .map_err(|_| {
                    publication_input_error("original actor initialization custody is poisoned")
                })?
                .iter()
                .any(|original| original.cursor != 2 || original.unresolved())
            {
                return Err(publication_input_error(
                    "original actor metadata initialization is still unresolved",
                ));
            }
            let build = self
                .prepared_segment
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?;
            let address = build
                .program_steps
                .get(&token)
                .ok_or(SemanticTransitionError::NotBound)?;
            let prepared = self
                .steps
                .get(&token)
                .and_then(|step| step.prepared.as_ref())
                .ok_or(SemanticTransitionError::NotBound)?;
            let target = prepared
                .model_work
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?
                .recording
                .frozen_certificate()
                .map_err(publication_input_error)?;
            let frozen = work.frozen.lock().map_err(|_| {
                publication_input_error("original actor work freeze lock is poisoned")
            })?;
            let uploads = work.uploads.lock().map_err(|_| {
                publication_input_error("original actor metadata custody lock is poisoned")
            })?;
            let components = work.components.lock().map_err(|_| {
                publication_input_error("original actor work custody lock is poisoned")
            })?;
            for bank in 0..2 {
                if !frozen[bank].iter().all(|frozen| *frozen)
                    || !uploads[bank]
                        .as_ref()
                        .is_some_and(|uploads| uploads.cursor == 2)
                {
                    return Err(publication_input_error(
                        "every original actor child must freeze before its sole parent launch",
                    ));
                }
                let mut model_bound = target.bound();
                let mut model_calls = target.model_call_count();
                let mut native = prepared
                    .policy_work
                    .as_ref()
                    .ok_or(SemanticTransitionError::NotBound)?
                    .native_ceiling(bank)?;
                for component in &components[bank] {
                    let component = component
                        .as_ref()
                        .ok_or(SemanticTransitionError::ObservationMismatch)?;
                    for recording in &component.model_recordings {
                        model_bound = actor_work_add(model_bound, recording.bound())?;
                        model_calls = actor_work_add(model_calls, recording.model_call_count())?;
                    }
                    native_work_bound::add_native_work_ceiling(
                        &mut native,
                        component.native_ceiling,
                    )?;
                    for ceiling in component.transition_ceilings {
                        native_work_bound::add_native_work_ceiling(&mut native, ceiling)?;
                    }
                }
                // This necessary admission joins actual frozen MODEL producers
                // and operation-10 native ceilings to the original instruction.
                // The original operation owner additionally admits hot native
                // transition and full cold/lifecycle producers; no budget is
                // reset or replaced with a caller-authored remaining allowance.
                let known_work = actor_work_add(
                    model_bound,
                    native_work_bound::native_work_ceiling_units(native)?,
                )?;
                if known_work > address.budget[0] || model_calls > address.budget[2] {
                    return Err(publication_input_error(
                        "original Update allowance cannot admit its retained actor model and initialization producers",
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn has_unresolved_actor_refresh_metadata(&self) -> bool {
        self.actor_refresh_work.values().any(|work| {
            work.initialization.lock().map_or(true, |original| {
                original.iter().any(|write| write.unresolved())
            }) || work.uploads.lock().map_or(true, |original| {
                original.iter().flatten().any(|write| write.unresolved())
            })
        })
    }

    pub(super) fn retire_actor_refresh_work_metadata(&self) -> Result<(), SemanticTransitionError> {
        for work in self.actor_refresh_work.values() {
            let mut initialization = work.initialization.lock().map_err(|_| {
                publication_input_error("original actor initialization custody is poisoned")
            })?;
            for original in &mut *initialization {
                original.retire(&self.stream)?;
            }
            let mut uploads = work.uploads.lock().map_err(|_| {
                publication_input_error("original actor metadata custody is poisoned")
            })?;
            for original in uploads.iter_mut().flatten() {
                original.retire(&self.stream)?;
            }
        }
        Ok(())
    }

    /// Retire one genuine unused child only after its original outer whole
    /// roster was cancelled and the shared executable was destroyed.
    pub fn cancel_prepared_actor_refresh(
        &self,
        update: &SemanticPreparedStep,
        bank: usize,
        child: Option<&mut SemanticTransitionSession>,
        proof: &SemanticPreparedActorRefresh,
        outer: &SemanticPreparedSegmentNonSubmission,
    ) -> Result<Option<SemanticPreparedSegmentNonSubmission>, SemanticTransitionError> {
        self.ensure_quiescent()?;
        let build = self
            .prepared_segment
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        build.check_retained(update, &self.publication_issuer)?;
        build.require_non_submission(outer)?;
        self.require_original_prepared_graph_retirement()?;
        if bank > 1
            || !Arc::ptr_eq(&update.issuer, &proof.inner.issuer)
            || !Arc::ptr_eq(&update.scope, &proof.inner.scope)
            || update.token != proof.inner.step
            || !Arc::ptr_eq(&build.actor_refresh_execution, &proof.inner.execution)
            || !Arc::ptr_eq(&build.cancelled, &proof.inner.cancelled)
            || build
                .tokens
                .iter()
                .position(|token| *token == update.token)
                .is_none_or(|index| build.transitions[index] != SemanticTransitionKind::Update)
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        if !matches!(
            *proof.inner.execution.lock().map_err(|_| {
                publication_input_error("original actor submission custody lock is poisoned")
            })?,
            ActorRefreshParentExecution::NeverSubmitted
        ) {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let Some(child) = child else {
            let children = proof.inner.children.lock().map_err(|_| {
                publication_input_error("original actor child issuance lock is poisoned")
            })?;
            if children[bank].is_some() {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
            return Ok(None);
        };
        let staged = child
            .actor_refresh
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let child_build = child
            .prepared_segment
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if bank != staged.target_bank
            || !Arc::ptr_eq(&staged.proof.inner, &proof.inner)
            || !Arc::ptr_eq(&child.provider, &proof.inner.provider)
            || !Arc::ptr_eq(&child_build.actor_refresh_execution, &proof.inner.execution)
            || !Arc::ptr_eq(&child_build.cancelled, &proof.inner.cancelled)
            || child_build.transitions
                != [
                    SemanticTransitionKind::Recompute,
                    SemanticTransitionKind::Proposal,
                ]
            || child_build.submitted
            || child_build.completed
            || child.captured.is_some()
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        if let Some(original) = &staged.cancellation {
            child_build.require_non_submission(original)?;
            return Ok(Some(original.clone()));
        }
        let handles = child_build.handles()?;
        let cancellation = child.cancel_prepared_segment_before_submission(&handles)?;
        child
            .actor_refresh
            .as_mut()
            .expect("authenticated original actor")
            .cancellation = Some(cancellation.clone());
        Ok(Some(cancellation))
    }

    fn require_actor_refresh_final_use(
        &self,
        cancellation: Option<&SemanticPreparedSegmentNonSubmission>,
    ) -> Result<(), SemanticTransitionError> {
        let original = self
            .actor_refresh
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if let Some(cancellation) = cancellation {
            let retained = original
                .cancellation
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?;
            if !retained.matches(&cancellation.steps)
                || !original.proof.inner.cancelled.load(Ordering::Acquire)
                || !matches!(
                    *original.proof.inner.execution.lock().map_err(|_| {
                        publication_input_error(
                            "original actor submission custody lock is poisoned",
                        )
                    })?,
                    ActorRefreshParentExecution::NeverSubmitted
                )
            {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
        } else {
            if original.cancellation.is_some() {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
            self.require_actor_refresh_parent_completion()?;
        }
        Ok(())
    }

    /// Attach the same outer final-use report, never an invented child reader.
    pub fn attach_actor_refresh_retirement_work(
        &mut self,
        proof: &SemanticPreparedActorRefresh,
        bank: usize,
        work: SemanticColdNativeWork,
        cancellation: Option<&SemanticPreparedSegmentNonSubmission>,
    ) -> Result<(), SemanticTransitionError> {
        self.ensure_quiescent()?;
        self.require_actor_refresh_final_use(cancellation)?;
        let original = self
            .actor_refresh
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if !Arc::ptr_eq(&original.proof.inner, &proof.inner)
            || original.target_bank != bank
            || original.retirement_complete
        {
            return Err(publication_input_error(
                "actor retirement changed its original child",
            ));
        }
        self.attach_cold_native_work(work)
    }

    /// Preserve the actual child-completion proof after the original build is
    /// removed by the common resource-retirement implementation.
    pub fn take_actor_refresh_resources_for_retirement(
        &mut self,
        proof: &SemanticPreparedActorRefresh,
        bank: usize,
        cancellation: Option<&SemanticPreparedSegmentNonSubmission>,
    ) -> Result<Vec<Arc<dyn Send + Sync>>, SemanticTransitionError> {
        self.require_actor_refresh_final_use(cancellation)?;
        let original = self
            .actor_refresh
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if !Arc::ptr_eq(&original.proof.inner, &proof.inner)
            || original.target_bank != bank
            || original.retirement_complete
        {
            return Err(publication_input_error(
                "actor resource retirement changed its original child",
            ));
        }
        let resources = match cancellation {
            Some(cancellation) => {
                self.take_cancelled_prepared_resources_for_retirement(cancellation)?
            }
            None => self.take_prepared_resources_for_retirement()?,
        };
        self.actor_refresh
            .as_mut()
            .expect("authenticated original actor")
            .retirement_complete = true;
        Ok(resources)
    }

    /// Join only a genuinely retired CURRENT child before the common terminal
    /// allocation release. This path never constructs a publication lease.
    pub fn join_actor_refresh_release(
        &mut self,
        proof: &SemanticPreparedActorRefresh,
        bank: usize,
        cancellation: Option<&SemanticPreparedSegmentNonSubmission>,
    ) -> Result<(), SemanticTransitionError> {
        if !self.has_retired_prepared_initialization() {
            self.ensure_quiescent()?;
        } else if !self.retired_prepared_initialization_may_release() {
            return Err(SemanticTransitionError::Poisoned);
        }
        self.require_actor_refresh_final_use(cancellation)?;
        self.require_closed_evaluations()?;
        self.require_completed_graph_retirements()?;
        let original = self
            .actor_refresh
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if !Arc::ptr_eq(&original.proof.inner, &proof.inner)
            || original.target_bank != bank
            || !original.retirement_complete
            || self.training_canary_source_borrowed()
            || self.graph.borrowed_cold_work().is_some()
            || !self.readers.is_empty()
            || !self.steps.is_empty()
            || self.captured.is_some()
            || self.prepared_segment.is_some()
            || !self.prepared_resources.is_empty()
        {
            return Err(publication_input_error(
                "actor Session retains unfinished original final use",
            ));
        }
        self.stream
            .context()
            .bind_to_thread()
            .and_then(|_| self.stream.context().synchronize())
            .map_err(|error| runtime_error("original actor allocation completion", error))
    }

    pub(super) fn require_actor_refresh_parent_completion(
        &self,
    ) -> Result<(), SemanticTransitionError> {
        let staged = self
            .actor_refresh
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let execution = staged.proof.inner.execution.lock().map_err(|_| {
            publication_input_error("original actor submission custody lock is poisoned")
        })?;
        if !matches!(*execution, ActorRefreshParentExecution::Completed) {
            return Err(publication_input_error(
                "actor completion requires the same original outer submission to finish",
            ));
        }
        Ok(())
    }

    fn validate_actor_refresh_initializer_refusal(
        &self,
        observation: &ActorRefreshInitializerObservation,
    ) -> Result<(), SemanticTransitionError> {
        self.require_actor_refresh_parent_completion()?;
        let staged = self
            .actor_refresh
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let build = self
            .prepared_segment
            .as_ref()
            .ok_or(SemanticTransitionError::NotCaptured)?;
        let proof = &staged.proof.inner;
        let marker = observation.marker;
        if staged.state != ActorRefreshCaptureState::Frozen
            || !build.finished
            || build.submitted
            || build.graph_retirement.is_none()
            || !Arc::ptr_eq(&build.issuer, &self.publication_issuer)
            || !Arc::ptr_eq(&build.actor_refresh_execution, &proof.execution)
            || !Arc::ptr_eq(&build.cancelled, &proof.cancelled)
            || build.transitions
                != [
                    SemanticTransitionKind::Recompute,
                    SemanticTransitionKind::Proposal,
                ]
            || build.tokens.len() != 2
            || marker.abi != 1
            || marker.status != 2
            || marker.target_bank != staged.target_bank as u64
            || marker.target_control != proof.target.control.device_ptr_value()
            || marker.target_lease != *proof.inputs.reader.device_ptr()
            || marker.target_header != proof.inputs.header.device_ptr_value()
            || marker.child_control
                != self
                    .publication
                    .as_ref()
                    .ok_or(SemanticTransitionError::NotBound)?
                    .control
                    .device_ptr_value()
            || marker.member_ordinal != proof.member.ordinal
            || marker.minimum_generation != proof.minimum_generation
            || marker.stream_serial != proof.rng.stream_serial
            || marker.family_id != u64::from(proof.rng.family_id)
            || marker.proposal != u64::from(proof.rng.proposal)
            || marker.program != proof.program
            || marker.phase != proof.phase
            || marker.original_origin != proof.member.origin
            || marker.role
                != u64::from(proof.kind == SemanticSourceContentGeometryKind::CurrentDemonstration)
            || marker.demonstrated_lane
                != proof
                    .demonstration
                    .as_ref()
                    .map_or(0, |original| original.lane)
            || marker.demonstrated_choices
                != proof
                    .demonstration
                    .as_ref()
                    .map_or([0; COMPONENT_COUNT], |original| original.choices)
            || observation.native_work[10] != 0
            || observation.native_work[1..10]
                .iter()
                .try_fold(0u64, |sum, value| sum.checked_add(*value))
                != Some(observation.native_work[0])
            || observation.native_work[1..10]
                .iter()
                .zip(staged.native_ceiling)
                .any(|(actual, ceiling)| *actual > ceiling)
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let children = proof.children.lock().map_err(|_| {
            publication_input_error("original actor child custody lock is poisoned")
        })?;
        if children[staged.target_bank]
            .as_ref()
            .is_none_or(|issuer| !Arc::ptr_eq(issuer, &self.publication_issuer))
            || *staged
                .initializer_observation
                .as_ref()
                .0
                .lock()
                .map_err(|_| {
                    publication_input_error("original actor refusal observation lock is poisoned")
                })?
                != Some(*observation)
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        Ok(())
    }

    pub(super) fn retain_actor_refresh_initializer_refusal(
        &mut self,
        marker: PreparedActorRefreshDevice,
    ) -> Result<(), SemanticTransitionError> {
        let staged = self
            .actor_refresh
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let observation = staged
            .initializer_observation
            .as_ref()
            .0
            .lock()
            .map_err(|_| {
                publication_input_error("original actor refusal observation lock is poisoned")
            })?
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        if observation.marker != marker {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        self.validate_actor_refresh_initializer_refusal(&observation)?;
        if self.checked_actor_refresh_initializer_refusal()?.is_some() {
            return Ok(());
        }
        let refusal = SemanticActorRefreshInitializerRefusal {
            inner: Arc::new(ActorRefreshInitializerRefusalOwner {
                issuer: Arc::clone(&self.publication_issuer),
                scope: Arc::clone(
                    &self
                        .prepared_segment
                        .as_ref()
                        .expect("original actor child")
                        .scope,
                ),
                proof: Arc::clone(&staged.proof.inner),
                target_bank: staged.target_bank,
                observation,
                _material_reservation: staged.proof.material_reservation(),
            }),
        };
        self.actor_refresh
            .as_mut()
            .expect("original actor child")
            .initializer_refusal = Some(refusal);
        Ok(())
    }

    pub(super) fn checked_actor_refresh_initializer_refusal(
        &self,
    ) -> Result<Option<&SemanticActorRefreshInitializerRefusal>, SemanticTransitionError> {
        let Some(staged) = self.actor_refresh.as_ref() else {
            return Ok(None);
        };
        let Some(refusal) = staged.initializer_refusal.as_ref() else {
            return Ok(None);
        };
        let build = self
            .prepared_segment
            .as_ref()
            .ok_or(SemanticTransitionError::NotCaptured)?;
        if !Arc::ptr_eq(&refusal.inner.issuer, &self.publication_issuer)
            || !Arc::ptr_eq(&refusal.inner.scope, &build.scope)
            || !Arc::ptr_eq(&refusal.inner.proof, &staged.proof.inner)
            || refusal.inner.target_bank != staged.target_bank
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        self.validate_actor_refresh_initializer_refusal(&refusal.inner.observation)?;
        Ok(Some(refusal))
    }

    /// Return only the reached refusal authenticated by this child's original
    /// completion observer. It authorizes final-use retirement, not Recompute
    /// or Proposal outcomes.
    pub fn actor_refresh_initializer_refusal(
        &self,
    ) -> Result<Option<SemanticActorRefreshInitializerRefusal>, SemanticTransitionError> {
        Ok(self.checked_actor_refresh_initializer_refusal()?.cloned())
    }

    /// Retire the current actor or demonstration's final-use tape after the same outer
    /// execution and embedded observation. The backward pass was already
    /// recorded in that execution; this invokes only its canonical finisher.
    pub(super) fn finish_actor_refresh_policy_invocations(
        &mut self,
    ) -> Result<(), SemanticTransitionError> {
        self.require_actor_refresh_parent_completion()?;
        let build = self
            .prepared_segment
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if !build.completed
            || build.transitions
                != [
                    SemanticTransitionKind::Recompute,
                    SemanticTransitionKind::Proposal,
                ]
            || build.tokens.len() != 2
        {
            return Err(publication_input_error(
                "actor tape retirement requires its actual completed child roster",
            ));
        }
        let proposal = SemanticPreparedStep {
            issuer: Arc::clone(&build.issuer),
            scope: Arc::clone(&build.scope),
            token: build.tokens[1],
        };
        let invocations = self
            .policy_tapes
            .iter()
            .filter(|tape| tape.policy.text_binding._witness.reader_token == proposal.token)
            .map(|tape| tape.invocation)
            .collect::<Vec<_>>();
        if invocations.len() > 1 {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        for invocation in invocations {
            self.finish_prepared_policy_invocation(
                &proposal,
                invocation,
                self.stream.cu_stream() as u64,
            )?;
        }
        Ok(())
    }
}
