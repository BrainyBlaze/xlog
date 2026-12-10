use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

#[cfg(feature = "semantic-policy")]
use crate::cuda_compat::{IntoKernelParamStorage, KernelParamStorage};
use crate::launch::LaunchEnqueueError;
use crate::memory::{DeviceMemoryView, TrackedCudaSlice};
use crate::provider::resident_schedule::{validate_execution_domain, ResidentExecutionDomain};
#[cfg(feature = "semantic-policy")]
use crate::semantic_transition::OriginalNativeCommand;
use crate::semantic_transition::{
    Identity256, PublicationRange, SemanticPublishedIdentity, SemanticReplayAppendBinding,
    SemanticRngBinding, SemanticTaskContentIdentity, SemanticTransitionError,
    SemanticTransitionKind,
};
use crate::{
    CudaFunction, CudaKernelProvider, DeviceRepr, LaunchAsync, LaunchConfig, SemanticTruth,
};

type TrainingViewPort = (DeviceMemoryView<u8>, Vec<i64>, Vec<i64>, (u8, u8));
type TrainingViewPortLayout = (Vec<i64>, Vec<i64>, (u8, u8));
type ValidatedTrainingObjective = (
    SemanticTrainingObjectiveRecord,
    Vec<SemanticTrainingObjectiveGroupRecord>,
    Vec<u64>,
    Vec<SemanticTrainingCanaryRecord>,
    Vec<u64>,
);

const MODULE: &str = "xlog_semantic_training_view";
const SELECT_KERNEL: &str = "semantic_training_view_select";
const GATHER_KERNEL: &str = "semantic_training_view_gather";
const TRAINING_VIEW_HEADER_BYTES: usize = 264;
const TRAINING_VIEW_ROW_BYTES: usize = 84;
const PROPOSAL_TRANSITION: u64 = 1;
pub const SEMANTIC_TRAINING_CANARY_EVALUATOR_ABI: u64 = 3;

pub(crate) fn replay_reservation_identity(
    binding: Option<&SemanticReplayAppendBinding>,
    domain: Option<&SemanticTrainingDomain>,
) -> Identity256 {
    let mut hash = Sha256::new();
    hash.update(b"xlog.semantic.original-replay-reservation.v2\0");
    hash.update(
        domain
            .map_or(Identity256::default(), SemanticTrainingDomain::identity)
            .as_bytes(),
    );
    hash.update([u8::from(binding.is_some())]);
    if let Some(binding) = binding {
        hash.update((binding.row_capacity as u64).to_le_bytes());
        hash.update((binding.raw_byte_capacity as u64).to_le_bytes());
        hash.update((binding.append_capacity as u64).to_le_bytes());
        for value in [
            binding.metadata_bytes,
            binding.max_material_bytes,
            binding.total_material_bytes,
            binding.max_evidence_bytes,
            binding.payload_capacity_bytes as u64,
        ] {
            hash.update(value.to_le_bytes());
        }
    }
    Identity256::from_bytes(hash.finalize().into())
}
pub(crate) const SEMANTIC_TRAINING_COMMITTED_APPEND_ORIGIN: u64 = u64::MAX - 1;

/// Validated geometry of the bytes consumed by native training-view selection.
#[derive(Clone, Copy, Debug)]
pub struct SemanticTrainingViewLayout {
    pub window: usize,
    pub source_length: u64,
    pub block_size: u64,
    pub prefix_extent: u64,
    pub answer_start: u64,
    pub branch_words: [u64; 16],
}

/// Origin of one authentic replay training view.
#[repr(u64)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SemanticTrainingViewBasis {
    Episode = 1,
    CorpusLanguageAnchor = 2,
    CorpusSymbolicAnchor = 3,
}

/// Authenticated native execution that produced one episode training view.
/// Corpus anchors have no execution origin and use their independent graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SemanticTrainingViewOrigin {
    pub transition: SemanticTransitionKind,
    pub predecessor: SemanticPublishedIdentity,
    pub successor: SemanticPublishedIdentity,
    pub invocation: SemanticRngBinding,
    pub model_geometry_digest: Identity256,
}

/// Exact sealed input identity and its four admission caps, in source order:
/// entries, total keys, records per input, bytes per record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SemanticTrainingManifest {
    pub identity: Identity256,
    pub caps: [u64; 4],
}

/// Frozen objective weighting; the six mask-draw coordinates remain independent.
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SemanticMaskWeightingLaw {
    InverseProbability = 0,
    Uniform = 1,
}

impl SemanticMaskWeightingLaw {
    pub fn from_wire_name(value: &str) -> Result<Self, &'static str> {
        match value {
            "dlm-new.mask-weighting/inverse-probability/1" => Ok(Self::InverseProbability),
            "dlm-new.mask-weighting/uniform/1" => Ok(Self::Uniform),
            _ => Err("training mask weighting requires its exact original law"),
        }
    }
}

/// Original FOREST prediction conditioning, independent of masking and labels.
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SemanticCleanConditioningLaw {
    MemoryPrefix = 0,
    PredictionPrefix = 1,
}

impl SemanticCleanConditioningLaw {
    pub fn from_wire_name(value: &str) -> Result<Self, &'static str> {
        match value {
            "dlm-new.clean-conditioning/memory-prefix/1" => Ok(Self::MemoryPrefix),
            "dlm-new.clean-conditioning/prediction-prefix/1" => Ok(Self::PredictionPrefix),
            _ => Err("training clean conditioning requires its exact original law"),
        }
    }
}

/// Prospective training domain fixed before any action, not a selected roster
/// or a numerical certificate. The application supplies the original sealed
/// manifests and complete loader geometry; native admission retains them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SemanticTrainingDomain {
    /// Strictly increasing by identity; no duplicate manifest or omitted cap.
    pub manifests: Vec<SemanticTrainingManifest>,
    pub window: u64,
    pub pad_id: u64,
    pub mask_id: u64,
    pub block_size: u64,
    pub batch_size: u64,
    pub mask_permille: u64,
    /// Canonical nonnegative decimal, preserving arbitrary-width source seeds.
    pub training_seed: String,
    pub mask_policy: Identity256,
    pub mask_weighting: SemanticMaskWeightingLaw,
    /// Canonical FP32 positive zero or one, bound before the first Proposal.
    pub autoregressive_coefficient_bits: u32,
    pub clean_conditioning: SemanticCleanConditioningLaw,
}

impl SemanticTrainingDomain {
    pub(crate) fn validate(&self) -> Result<(), SemanticTransitionError> {
        let seed = self.training_seed.as_bytes();
        if self.manifests.is_empty()
            || self.manifests.iter().any(|manifest| {
                manifest.identity == Identity256::default() || manifest.caps.contains(&0)
            })
            || self
                .manifests
                .windows(2)
                .any(|pair| pair[0].identity.as_bytes() >= pair[1].identity.as_bytes())
            || self.window == 0
            || self.block_size == 0
            || self.batch_size == 0
            || !(1..=1000).contains(&self.mask_permille)
            || self.mask_policy == Identity256::default()
            || !matches!(self.autoregressive_coefficient_bits, 0 | 0x3f800000)
            || !(seed == b"0"
                || (matches!(seed.first(), Some(b'1'..=b'9'))
                    && seed.iter().all(u8::is_ascii_digit)))
        {
            return Err(input_error(
                "training domain requires exact manifests and loader geometry",
            ));
        }
        Ok(())
    }

    /// Each original episodes/anchors input is independently bounded by this
    /// minimum. It is not derived from arena storage or byte capacities.
    pub fn record_limit(&self) -> u64 {
        self.manifests
            .iter()
            .map(|manifest| manifest.caps[2])
            .min()
            .unwrap_or(0)
    }

    /// Cold metadata identity retained by task/checkpoint ownership, not a grant.
    pub fn identity(&self) -> Identity256 {
        let mut hash = Sha256::new();
        hash.update(b"xlog.semantic.training-domain.v4\0");
        hash.update((self.manifests.len() as u64).to_le_bytes());
        for manifest in &self.manifests {
            hash.update(manifest.identity.as_bytes());
            for cap in manifest.caps {
                hash.update(cap.to_le_bytes());
            }
        }
        for word in [
            self.window,
            self.pad_id,
            self.mask_id,
            self.block_size,
            self.batch_size,
            self.mask_permille,
        ] {
            hash.update(word.to_le_bytes());
        }
        hash.update((self.training_seed.len() as u64).to_le_bytes());
        hash.update(self.training_seed.as_bytes());
        hash.update(self.mask_policy.as_bytes());
        hash.update((self.mask_weighting as u64).to_le_bytes());
        hash.update(u64::from(self.autoregressive_coefficient_bits).to_le_bytes());
        hash.update((self.clean_conditioning as u64).to_le_bytes());
        Identity256::from_bytes(hash.finalize().into())
    }
}

/// One already-admitted training view retained for cold device selection.
pub struct SemanticTrainingViewRow<B = Vec<u8>> {
    pub basis: SemanticTrainingViewBasis,
    pub identity: Identity256,
    pub bytes_identity: Identity256,
    pub content_identity: Identity256,
    /// Original record's training-view identity, validated by its cold owner.
    pub data_manifest: Identity256,
    pub mask_policy: Identity256,
    pub training_seed: String,
    pub mask_weighting: SemanticMaskWeightingLaw,
    pub clean_conditioning: SemanticCleanConditioningLaw,
    /// Present only for a symbolic corpus anchor. The three identities must
    /// equal the native task content executed during this cold binding.
    pub task_content: Option<SemanticTaskContentIdentity>,
    pub origin: Option<SemanticTrainingViewOrigin>,
    /// Issued only by the native original solving-witness decoder.
    pub(crate) edit_demonstration: Option<Arc<QualifiedEditDemonstration>>,
    pub bytes: B,
}

impl<B> SemanticTrainingViewRow<B> {
    #[expect(clippy::too_many_arguments)]
    pub fn new_direct(
        basis: SemanticTrainingViewBasis,
        identity: Identity256,
        bytes_identity: Identity256,
        content_identity: Identity256,
        data_manifest: Identity256,
        mask_policy: Identity256,
        training_seed: String,
        mask_weighting: SemanticMaskWeightingLaw,
        clean_conditioning: SemanticCleanConditioningLaw,
        task_content: Option<SemanticTaskContentIdentity>,
        origin: Option<SemanticTrainingViewOrigin>,
        bytes: B,
    ) -> Self {
        Self {
            basis,
            identity,
            bytes_identity,
            content_identity,
            data_manifest,
            mask_policy,
            training_seed,
            mask_weighting,
            clean_conditioning,
            task_content,
            origin,
            edit_demonstration: None,
            bytes,
        }
    }
}

pub(crate) struct QualifiedEditDemonstration {
    pub(crate) roots: [Identity256; 4],
    pub(crate) origin: SemanticTrainingViewOrigin,
    pub(crate) identity: Identity256,
    pub(crate) bytes_identity: Identity256,
    pub(crate) content_identity: Identity256,
    pub(crate) _reservation: crate::semantic_transition::SemanticReplayMaterialReservation,
}

impl std::fmt::Debug for QualifiedEditDemonstration {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("QualifiedEditDemonstration")
            .field("roots", &self.roots)
            .field("origin", &self.origin)
            .finish_non_exhaustive()
    }
}

impl<B: AsRef<[u8]>> SemanticTrainingViewRow<B> {
    pub(crate) fn edit_demonstration_material_roots(
        &self,
    ) -> Result<Option<[Identity256; 4]>, SemanticTransitionError> {
        let Some(proof) = &self.edit_demonstration else {
            return Ok(None);
        };
        if self.basis != SemanticTrainingViewBasis::Episode
            || self.origin != Some(proof.origin)
            || self.identity != proof.identity
            || self.bytes_identity != proof.bytes_identity
            || self.content_identity != proof.content_identity
        {
            return Err(input_error(
                "Edit qualification changed its original row or execution origin",
            ));
        }
        Ok(Some(proof.roots))
    }

    /// Derive the non-actor loss membership from the original stored targets.
    /// Edit membership requires the native original solving-witness qualification.
    pub fn non_actor_group_mask(&self) -> Result<u64, SemanticTransitionError> {
        if self.basis != SemanticTrainingViewBasis::Episode {
            return Ok(0);
        }
        let bytes = self.bytes.as_ref();
        let layout = validate_training_view_layout(bytes)?;
        let window = layout.window;
        let aligned = TRAINING_VIEW_HEADER_BYTES + window * 20 + (window % 2) * 4;
        let integer = |offset: usize, position: usize| {
            let begin = offset + position * 8;
            i64::from_le_bytes(
                bytes[begin..begin + 8]
                    .try_into()
                    .expect("validated target extent"),
            )
        };
        let masked = (0..window).any(|position| {
            let offset = TRAINING_VIEW_HEADER_BYTES + window * 16 + position * 4;
            let weight = f32::from_le_bytes(
                bytes[offset..offset + 4]
                    .try_into()
                    .expect("validated mask-weight extent"),
            );
            integer(TRAINING_VIEW_HEADER_BYTES + window * 8, position) != -100 && weight > 0.0
        });
        let autoregressive = (0..window).any(|position| integer(aligned, position) != -100);
        let branch_labels = aligned + window * 16;
        let branch_ids = aligned + window * 24;
        let has_branch = |branch| {
            (0..window).any(|position| {
                integer(branch_ids, position) == branch && integer(branch_labels, position) != -100
            })
        };
        let semantic = has_branch(0);
        let execution = has_branch(1) && has_branch(2);
        if semantic != execution {
            return Err(input_error(
                "episode training targets lack a complete semantic and execution branch roster",
            ));
        }
        let edit = self.edit_demonstration_material_roots()?.is_some();
        Ok(u64::from(masked)
            | (u64::from(autoregressive) << 1)
            | (u64::from(semantic) << 2)
            | (u64::from(edit) << 3)
            | (u64::from(execution) << 4))
    }
}

/// Frozen evaluator term attached to the complete device-resident training roster.
#[repr(u64)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SemanticTrainingObjectiveGroupKind {
    MaskedLanguage = 1,
    AutoregressiveLanguage = 2,
    Semantic = 3,
    Edit = 4,
    Execution = 5,
    RetentionLanguage = 6,
    RetentionSymbolic = 7,
    ActorCriticCost = 8,
}

/// One nonempty reduction group in the frozen training objective.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SemanticTrainingObjectiveGroup {
    pub kind: SemanticTrainingObjectiveGroupKind,
    pub denominator: u64,
    pub row_ordinals: Vec<u64>,
}

/// Finite replay storage reserved before results; membership follows genuine rows.
struct SemanticTrainingReplayCapacity {
    pub row_capacity: usize,
    pub raw_byte_capacity: usize,
    pub append_capacity: usize,
}

/// Mandatory acceptance gate evaluated from original full-vocabulary logits.
#[repr(u64)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SemanticTrainingCanaryKind {
    SymbolicUtility = 1,
    RetainedBehavior = 2,
    LogitDrift = 3,
    GoalChain = 4,
    ResourceLimits = 5,
}

/// Frozen bounds and resource ceilings for one candidate-update canary.
#[derive(Clone, Debug, PartialEq)]
pub struct SemanticTrainingCanary {
    pub kind: SemanticTrainingCanaryKind,
    pub row_ordinal: u64,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub memory_limit: u64,
    pub work_limit: u64,
    /// Model-logit positions whose next-token predictions must equal the
    /// canonical truth token for each native task result, in query order. Only
    /// the symbolic-utility and goal-chain canaries use these coordinates;
    /// every other kind uses an empty roster.
    pub obligation_positions: Vec<u64>,
    /// Explicit frozen members whose individual retention is uncompensated.
    /// Only the retained-behavior canary carries this set. Aggregate retention
    /// labels remain the metric denominator and do not imply protection.
    pub protected_positions: Vec<u64>,
}

/// Native-observed immutable Logical source for the original symbolic canaries.
#[derive(Clone)]
pub struct SemanticTrainingCanarySource {
    pub(crate) content: SemanticTaskContentIdentity,
    pub(crate) statements: Vec<(Identity256, SemanticTruth)>,
    pub(crate) memory: Arc<crate::memory::GpuMemoryManager>,
}

impl SemanticTrainingCanarySource {
    pub(crate) fn observed(
        content: SemanticTaskContentIdentity,
        statements: Vec<(Identity256, SemanticTruth)>,
        memory: Arc<crate::memory::GpuMemoryManager>,
    ) -> Self {
        Self {
            content,
            statements,
            memory,
        }
    }

    /// Immutable metadata from the original native Logical observation.
    pub fn projection_words(&self) -> Vec<u64> {
        let mut words = Vec::with_capacity(13 + self.statements.len() * 5);
        words.extend(identity_words(self.content.query));
        words.extend(identity_words(self.content.theory_program));
        words.extend(identity_words(self.content.result));
        words.push(self.statements.len() as u64);
        for (statement, truth) in &self.statements {
            words.extend(identity_words(*statement));
            words.push(*truth as u64);
        }
        words
    }
}

/// Complete frozen objective carried by the canonical replay-roster owner.
#[derive(Clone, Debug, PartialEq)]
pub struct SemanticTrainingObjective {
    pub evaluator_min: f64,
    pub evaluator_max: f64,
    /// Masked-language, autoregressive, semantic, edit, execution, retention,
    /// actor, critic and cost coefficients, in that order.
    pub coefficients: [f32; 9],
    pub cost_unit: Identity256,
    pub cost_cap: u64,
    /// Vocabulary token representing NEITHER, TRUE, FALSE and BOTH.
    pub truth_tokens: [u64; 4],
    pub groups: Vec<SemanticTrainingObjectiveGroup>,
    pub canaries: Vec<SemanticTrainingCanary>,
}

/// One coefficient law shared by cold task admission and full arena validation.
pub(crate) fn frozen_training_coefficients(
    evaluator_min: f64,
    evaluator_max: f64,
    autoregressive_coefficient_bits: u32,
) -> [f32; 9] {
    let return_scale = evaluator_min.abs().max(evaluator_max.abs()).max(1.0);
    let mut coefficients = [1.0f32; 9];
    coefficients[1] = f32::from_bits(autoregressive_coefficient_bits);
    coefficients[6] = (1.0 / return_scale) as f32;
    coefficients[7] = (1.0 / (return_scale * return_scale)) as f32;
    coefficients
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SemanticTrainingObjectiveRecord {
    pub evaluator_abi: u64,
    pub identity: [u64; 4],
    pub task_identity: [u64; 4],
    pub row_count: u64,
    pub capacity: u64,
    pub group_count: u64,
    pub group_member_count: u64,
    pub canary_count: u64,
    pub protected_member_count: u64,
    pub evaluator_min_bits: u64,
    pub evaluator_max_bits: u64,
    pub coefficient_bits: [u64; 9],
    pub cost_unit: [u64; 4],
    pub cost_cap: u64,
    pub truth_tokens: [u64; 4],
    pub canary_source_offset: u64,
    pub canary_source_words: u64,
}

// SAFETY: the fixed CUDA ABI contains only u64 words.
unsafe impl DeviceRepr for SemanticTrainingObjectiveRecord {}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SemanticTrainingObjectiveGroupRecord {
    pub kind: u64,
    pub denominator: u64,
    pub member_offset: u64,
    pub member_count: u64,
}

// SAFETY: the fixed CUDA ABI contains only u64 words.
unsafe impl DeviceRepr for SemanticTrainingObjectiveGroupRecord {}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SemanticTrainingCanaryRecord {
    pub evaluator_abi: u64,
    pub kind: u64,
    pub row_ordinal: u64,
    pub lower_bound_bits: u64,
    pub upper_bound_bits: u64,
    pub memory_limit: u64,
    pub work_limit: u64,
    pub obligation_member_offset: u64,
    pub obligation_member_count: u64,
    pub protected_member_offset: u64,
    pub protected_member_count: u64,
    pub row_identity: [u64; 4],
    pub row_content_identity: [u64; 4],
    pub task_identity: [u64; 4],
    pub identity: [u64; 4],
}

// SAFETY: the fixed CUDA ABI contains only u64 words.
unsafe impl DeviceRepr for SemanticTrainingCanaryRecord {}

/// Native device-produced measurement for one frozen candidate-update canary.
///
/// The result repeats the frozen kind, row and identity so the native update
/// gate can reject a measurement produced for any other roster entry. The
/// measurement is carried as raw FP64 bits; memory and work are exact integer
/// tallies checked against the frozen ceilings.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SemanticTrainingCanaryResultRecord {
    pub abi: u64,
    pub kind: u64,
    pub row_ordinal: u64,
    /// Zero: not evaluated; one: evaluation started without a complete metric;
    /// two: the complete original metric was obtained, including refused values.
    pub availability: u64,
    pub reason: u64,
    pub measurement_bits: u64,
    pub memory_used: u64,
    pub work_used: u64,
    pub identity: [u64; 4],
}

// SAFETY: the fixed CUDA ABI contains only u64 words.
unsafe impl DeviceRepr for SemanticTrainingCanaryResultRecord {}

const _: () = assert!(size_of::<SemanticTrainingCanaryResultRecord>() == 96);

/// Closed device reason for refusing a candidate model update canary.
///
/// Deterministic precedence when multiple checks fail simultaneously on the
/// retained-behavior canary (`kind == 2`):
/// 1. `IncompleteOperands (5)` or `ProtectedRetentionLost (6)` (evaluated during metric computation)
/// 2. `NonFiniteMeasurement (1)`
/// 3. `OutsideBounds (2)` (step-to-step delta outside `[lower_bound, upper_bound]`)
/// 4. `MemoryLimitExceeded (3)`
/// 5. `RetainedAnchorBelowFloor (10)` (cumulative delta vs phase-start anchor `< anchor_lower_bound`)
/// 6. Whole-attempt `WorkLimitExceeded (4)` / `WorkOverflow (8)` in the final pass.
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SemanticTrainingCanaryRefusalReason {
    NonFiniteMeasurement = 1,
    OutsideBounds = 2,
    MemoryLimitExceeded = 3,
    WorkLimitExceeded = 4,
    IncompleteOperands = 5,
    ProtectedRetentionLost = 6,
    GoalWitnessInvalid = 7,
    WorkOverflow = 8,
    GenerationMismatch = 9,
    RetainedAnchorBelowFloor = 10,
}

/// GPU-sealed sidecar record pinning the phase-start retained-behavior count
/// for dual step-jitter + cumulative anchor floor gating on `canary.kind == 2`.
///
/// Layout matches `SemanticRetentionAnchorRecord` in `semantic_transition_device.cuh`:
/// 144 bytes (18 little-endian `u64` words), with `seal` holding the SHA-256 digest
/// over the preceding 112 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SemanticRetentionAnchorRecord {
    pub abi: u64,
    pub anchor_correct: u64,
    pub anchor_denominator: u64,
    pub anchor_model_generation: u64,
    pub phase_start_generation: u64,
    pub reserved: u64,
    pub row_content_identity: [u64; 4],
    pub phase_instance: [u64; 4],
    pub seal: [u64; 4],
}

const _: () = assert!(size_of::<SemanticRetentionAnchorRecord>() == 144);

impl SemanticRetentionAnchorRecord {
    pub fn canonical_payload_bytes(&self) -> [u8; 112] {
        let mut out = [0u8; 112];
        let words: [u64; 14] = [
            self.abi,
            self.anchor_correct,
            self.anchor_denominator,
            self.anchor_model_generation,
            self.phase_start_generation,
            self.reserved,
            self.row_content_identity[0],
            self.row_content_identity[1],
            self.row_content_identity[2],
            self.row_content_identity[3],
            self.phase_instance[0],
            self.phase_instance[1],
            self.phase_instance[2],
            self.phase_instance[3],
        ];
        for (i, w) in words.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    pub fn expected_seal(&self) -> [u64; 4] {
        let digest: [u8; 32] = Sha256::digest(self.canonical_payload_bytes()).into();
        std::array::from_fn(|i| u64::from_le_bytes(digest[i * 8..(i + 1) * 8].try_into().unwrap()))
    }

    pub fn verify_sealed(&self, expected_phase_instance: [u64; 4]) -> bool {
        self.abi == 1
            && self.reserved == 0
            && self.anchor_denominator > 0
            && self.anchor_model_generation == self.phase_start_generation
            && self.phase_instance == expected_phase_instance
            && self.seal == self.expected_seal()
    }
}

// SAFETY: the fixed CUDA ABI contains only u64 words.
unsafe impl DeviceRepr for SemanticRetentionAnchorRecord {}

/// Device-authored evidence for the highest-precedence failed update canary.
///
/// A successful canary join has ABI one and every other word zero. A refusal
/// retains the exact measured value, frozen comparison bounds, resource use and
/// limits, and both the canary and selected-view identities.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SemanticTrainingCanaryRefusalRecord {
    pub abi: u64,
    pub reason: u64,
    pub kind: u64,
    pub row_ordinal: u64,
    pub measurement_bits: u64,
    pub lower_bound_bits: u64,
    pub upper_bound_bits: u64,
    pub memory_used: u64,
    pub memory_limit: u64,
    pub work_used: u64,
    pub work_limit: u64,
    pub identity: [u64; 4],
    pub selection_identity: [u64; 4],
}

impl SemanticTrainingCanaryRefusalRecord {
    pub fn reason(&self) -> Option<SemanticTrainingCanaryRefusalReason> {
        match self.reason {
            1 => Some(SemanticTrainingCanaryRefusalReason::NonFiniteMeasurement),
            2 => Some(SemanticTrainingCanaryRefusalReason::OutsideBounds),
            3 => Some(SemanticTrainingCanaryRefusalReason::MemoryLimitExceeded),
            4 => Some(SemanticTrainingCanaryRefusalReason::WorkLimitExceeded),
            5 => Some(SemanticTrainingCanaryRefusalReason::IncompleteOperands),
            6 => Some(SemanticTrainingCanaryRefusalReason::ProtectedRetentionLost),
            7 => Some(SemanticTrainingCanaryRefusalReason::GoalWitnessInvalid),
            8 => Some(SemanticTrainingCanaryRefusalReason::WorkOverflow),
            9 => Some(SemanticTrainingCanaryRefusalReason::GenerationMismatch),
            10 => Some(SemanticTrainingCanaryRefusalReason::RetainedAnchorBelowFloor),
            _ => None,
        }
    }
}

// SAFETY: the fixed CUDA ABI contains only u64 words.
unsafe impl DeviceRepr for SemanticTrainingCanaryRefusalRecord {}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SemanticTrainingViewOriginRecord {
    pub present: u64,
    pub transition: u64,
    /// Stable historical predecessor identity. Historical rows use their
    /// original instance; a fresh replay candidate derives it from the restored
    /// predecessor's recovered-instance seal.
    pub lineage_instance: [u64; 4],
    pub predecessor_instance: [u64; 4],
    pub predecessor_word: u64,
    pub predecessor_logical: [u64; 4],
    pub successor_instance: [u64; 4],
    pub successor_word: u64,
    pub successor_logical: [u64; 4],
    pub model_generation: u64,
    pub stream_serial: u64,
    pub family_id: u64,
    pub proposal: u64,
    pub model_geometry_digest: [u64; 4],
}

// SAFETY: the fixed CUDA ABI contains only u64 words.
unsafe impl DeviceRepr for SemanticTrainingViewOriginRecord {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct TrainingViewRowDescriptor {
    pub ordinal: u64,
    pub basis: u64,
    pub mask_weighting: u64,
    pub clean_conditioning: u64,
    pub raw_offset: u64,
    pub raw_bytes: u64,
    pub window: u64,
    pub source_length: u64,
    pub block_size: u64,
    pub prefix_extent: u64,
    pub answer_start: u64,
    pub identity: [u64; 4],
    pub source_identity: [u64; 4],
    pub content_identity: [u64; 4],
    pub task_query_identity: [u64; 4],
    pub task_theory_program_identity: [u64; 4],
    pub task_result_identity: [u64; 4],
    pub origin: SemanticTrainingViewOriginRecord,
    /// Actual non-actor groups derived from the authenticated row, never capacity.
    pub non_actor_groups: u64,
    pub edit_material_roots: [[u64; 4]; 4],
}

// SAFETY: the fixed CUDA ABI contains only u64 words.
unsafe impl DeviceRepr for TrainingViewRowDescriptor {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct SemanticTrainingReplayAppendHeader {
    pub abi: u64,
    pub count: u64,
    pub capacity: u64,
    pub payload_used_bytes: u64,
    pub payload_capacity_bytes: u64,
    pub eligible_count: u64,
    pub original_stage: u64,
    pub original_count: u64,
    pub original_prefix_identity: Identity256,
    pub chain_head: Identity256,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct SemanticTrainingReplayAppendEntry {
    pub row_ordinal: u64,
    pub content_identity: [u64; 4],
    pub original_origin: SemanticTrainingViewOriginRecord,
    pub stable_intent: [u64; 4],
    pub result_receipt_digest: [u64; 4],
    pub payload_offset_bytes: u64,
    pub payload_length_bytes: u64,
    pub disposition: u64,
}

// SAFETY: the native append queue ABI contains only integer and identity words.
unsafe impl DeviceRepr for SemanticTrainingReplayAppendHeader {}
unsafe impl DeviceRepr for SemanticTrainingReplayAppendEntry {}

const _: () = assert!(size_of::<SemanticTrainingReplayAppendHeader>() == 128);
const _: () = assert!(size_of::<SemanticTrainingReplayAppendEntry>() == 384);

struct TrainingPublicationBinding {
    word: DeviceMemoryView<u64>,
    directories: [DeviceMemoryView<PublicationRange>; 2],
    storage: DeviceMemoryView<u64>,
    entries: [DeviceMemoryView<u8>; 2],
    payloads: [DeviceMemoryView<u8>; 2],
}

/// Device-written metadata for every row in the selected objective roster.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SemanticTrainingRosterRow {
    pub ordinal: u64,
    pub basis: u64,
    pub window: u64,
    pub source_length: u64,
    pub block_size: u64,
    pub prefix_extent: u64,
    pub answer_start: u64,
    pub origin_candidate: u64,
    pub identity: [u64; 4],
    pub source_identity: [u64; 4],
    pub content_identity: [u64; 4],
    /// Authenticated historical execution origin for episode rows. The separate
    /// candidate ordinal names a fresh re-execution or the committed-append marker.
    pub origin: SemanticTrainingViewOriginRecord,
}

// SAFETY: the fixed CUDA ABI contains only u64 words.
unsafe impl DeviceRepr for SemanticTrainingRosterRow {}

/// Device-written selection coordinates. Status zero is the only admissible
/// result; downstream Update work must predicate on this resident word.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SemanticTrainingViewSelection {
    pub status: u64,
    pub row_count: u64,
    pub capacity: u64,
    pub ordinal: u64,
    pub basis: u64,
    pub window: u64,
    pub source_length: u64,
    pub block_size: u64,
    pub prefix_extent: u64,
    pub answer_start: u64,
    pub identity: [u64; 4],
    pub source_identity: [u64; 4],
    pub content_identity: [u64; 4],
    pub origin: SemanticTrainingViewOriginRecord,
    pub origin_candidate: u64,
    pub training_rng: [u64; 4],
}

// SAFETY: the fixed CUDA ABI contains only u64 words.
unsafe impl DeviceRepr for SemanticTrainingViewSelection {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TrainingViewLaunch {
    mask_weighting: u64,
    autoregressive_coefficient_bits: u64,
    clean_conditioning: u64,
    descriptors: u64,
    raw: u64,
    row_count: u64,
    selected_view: u64,
    selected_view_bytes: u64,
    cursor: u64,
    training_rng: [u64; 4],
    coordinates: u64,
    origin_candidates: u64,
    origin_candidate_count: u64,
    selection: u64,
    roster_rows: u64,
    capacity: u64,
    token_ids: u64,
    mask_labels: u64,
    mask_weights: u64,
    ar_labels: u64,
    retention_labels: u64,
    branch_labels: u64,
    branch_ids: u64,
    source_slots: u64,
    logical_positions: u64,
    kinds: u64,
    parents: u64,
    cold_work: u64,
    initial_row_count: u64,
    original_slot_boundary: u64,
    objective_template: u64,
    groups_template: u64,
    group_members_template: u64,
    objective: u64,
    groups: u64,
    group_members: u64,
    group_member_capacity: u64,
    publication_word: u64,
    directories: [u64; 2],
    directory_count: u64,
    publication_storage: u64,
    publication_storage_count: u64,
    append_entries: [u64; 2],
    append_entries_bytes: [u64; 2],
    append_payloads: [u64; 2],
    append_payload_bytes: [u64; 2],
    snapshot_bound: u64,
    snapshot_archive_count: u64,
    snapshot_eligible_count: u64,
    snapshot_chain_head: [u64; 4],
}

// SAFETY: the fixed CUDA ABI contains only u64 words.
unsafe impl DeviceRepr for TrainingViewLaunch {}

struct TrainingViewLaunchParam(TrainingViewLaunch);

impl crate::cuda_compat::KernelParamStorage for TrainingViewLaunchParam {
    fn as_kernel_param(&self) -> *mut std::ffi::c_void {
        (&self.0 as *const TrainingViewLaunch).cast_mut().cast()
    }
}

impl crate::cuda_compat::IntoKernelParamStorage for TrainingViewLaunch {
    type Storage = TrainingViewLaunchParam;

    fn into_kernel_param_storage(self) -> Self::Storage {
        TrainingViewLaunchParam(self)
    }
}

struct SelectedTrainingViewStorage {
    selection: TrackedCudaSlice<SemanticTrainingViewSelection>,
    roster_rows: TrackedCudaSlice<SemanticTrainingRosterRow>,
    objective: TrackedCudaSlice<SemanticTrainingObjectiveRecord>,
    groups: TrackedCudaSlice<SemanticTrainingObjectiveGroupRecord>,
    group_members: TrackedCudaSlice<u64>,
    token_ids: TrackedCudaSlice<i64>,
    mask_labels: TrackedCudaSlice<i64>,
    mask_weights: TrackedCudaSlice<f32>,
    ar_labels: TrackedCudaSlice<i64>,
    retention_labels: TrackedCudaSlice<i64>,
    branch_labels: TrackedCudaSlice<i64>,
    branch_ids: TrackedCudaSlice<i64>,
    source_slots: TrackedCudaSlice<i64>,
    logical_positions: TrackedCudaSlice<i64>,
    kinds: TrackedCudaSlice<i64>,
    parents: TrackedCudaSlice<i64>,
    #[cfg(feature = "semantic-policy")]
    critic_terms: TrackedCudaSlice<f32>,
    #[cfg(feature = "semantic-policy")]
    critic_total: TrackedCudaSlice<f32>,
}

/// Retained native result of device selection. The views are fixed-capacity
/// CUDA ports; the resident selection record supplies their logical extent.
pub struct SemanticSelectedTrainingView {
    arena: Arc<SemanticTrainingViewArena>,
    _origin_candidates: Option<Arc<TrackedCudaSlice<SemanticTrainingViewOriginRecord>>>,
    storage: SelectedTrainingViewStorage,
    training_roster: Option<Arc<FrozenTrainingRoster>>,
}

#[cfg(feature = "semantic-policy")]
#[derive(Clone, Copy)]
pub(crate) struct FrozenPolicyGroupMember {
    pub ordinal: u64,
    pub identity: [u64; 4],
    pub source_identity: [u64; 4],
    pub bytes_identity: Identity256,
    pub content_identity: [u64; 4],
    pub origin: SemanticTrainingViewOriginRecord,
    pub edit_demonstration_material_roots: Option<[Identity256; 4]>,
}

/// Prepared before acknowledgement; installation owns no ordinary admission checks.
pub(crate) struct PreparedTrainingAppendPublication {
    arena: std::sync::Weak<SemanticTrainingViewArena>,
    expected_count: u64,
    expected_chain: Identity256,
    expected_rows: usize,
    archive_count: u64,
    chain_head: Identity256,
    rows: Vec<Arc<AuthenticatedTrainingAppendRow>>,
}

fn training_append_descriptor_bytes(row: &AuthenticatedTrainingAppendRow) -> &[u8] {
    // SAFETY: the dense integer-only descriptor has an asserted complete ABI.
    unsafe {
        std::slice::from_raw_parts(
            (&row.descriptor as *const TrainingViewRowDescriptor).cast::<u8>(),
            size_of::<TrainingViewRowDescriptor>(),
        )
    }
}

fn same_training_append(
    left: &AuthenticatedTrainingAppendRow,
    right: &AuthenticatedTrainingAppendRow,
) -> bool {
    left.bytes_identity == right.bytes_identity
        && training_append_descriptor_bytes(left) == training_append_descriptor_bytes(right)
        && left.canonical.as_ref() == right.canonical.as_ref()
}

/// Cold metadata retained only after the same native acknowledgement commits.
pub(crate) struct AuthenticatedTrainingAppendRow {
    pub(crate) descriptor: TrainingViewRowDescriptor,
    pub(crate) bytes_identity: Identity256,
    pub(crate) canonical: Arc<[u8]>,
    pub(crate) _custody: Option<Arc<dyn Send + Sync>>,
    pub(crate) _reservation: Arc<crate::semantic_transition::SemanticReplayMaterialReservation>,
}

#[derive(Default)]
struct PublishedTrainingAppendRoster {
    archive_count: u64,
    chain_head: Identity256,
    rows: Vec<Arc<AuthenticatedTrainingAppendRow>>,
}

pub(crate) struct FrozenTrainingRoster {
    arena: std::sync::Weak<SemanticTrainingViewArena>,
    archive_count: u64,
    chain_head: Identity256,
    rows: Vec<Arc<AuthenticatedTrainingAppendRow>>,
    groups: Vec<(u64, Vec<u64>)>,
    #[cfg(feature = "semantic-policy")]
    edit_members: Box<[FrozenPolicyGroupMember]>,
    _reservation: Option<Arc<crate::semantic_transition::SemanticReplayMaterialReservation>>,
}

impl FrozenTrainingRoster {
    pub(crate) fn projection(
        &self,
    ) -> Result<(Vec<Arc<[u8]>>, Vec<(u64, Vec<u64>)>), SemanticTransitionError> {
        Ok((
            self.rows
                .iter()
                .map(|row| Arc::clone(&row.canonical))
                .collect(),
            self.groups.clone(),
        ))
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn policy_members(
        &self,
    ) -> Result<(Arc<SemanticTrainingViewArena>, &[FrozenPolicyGroupMember]), SemanticTransitionError>
    {
        Ok((
            self.arena
                .upgrade()
                .ok_or(SemanticTransitionError::ObservationMismatch)?,
            &self.edit_members,
        ))
    }
}

impl SemanticTrainingViewArena {
    pub(crate) fn training_roster_allocation_bound(&self) -> Result<u64, SemanticTransitionError> {
        self.row_count
            .checked_mul(
                4 * size_of::<Arc<AuthenticatedTrainingAppendRow>>()
                    + 32 * size_of::<u64>()
                    + 4 * size_of::<TrainingViewRowDescriptor>(),
            )
            .and_then(|bytes| {
                bytes.checked_add(size_of::<FrozenTrainingRoster>() + 32 * size_of::<Vec<u64>>())
            })
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or(SemanticTransitionError::GenerationExhausted)
    }

    pub(crate) fn freeze_training_roster(
        self: &Arc<Self>,
        reservation: Option<Arc<crate::semantic_transition::SemanticReplayMaterialReservation>>,
    ) -> Result<Arc<FrozenTrainingRoster>, SemanticTransitionError> {
        self.require_authenticated_appends()?;
        let published = self
            .append_roster
            .lock()
            .map_err(|_| input_error("authenticated training archive owner is poisoned"))?;
        let rows = published.rows.clone();
        let mut groups = self.original_groups.clone();
        #[cfg(feature = "semantic-policy")]
        let mut edit_members = self.edit_group_members.to_vec();
        for row in &rows {
            let descriptor = &row.descriptor;
            for (kind, members) in &mut groups {
                if (1..=5).contains(kind)
                    && descriptor.non_actor_groups & (1u64 << (*kind - 1)) != 0
                {
                    members.push(descriptor.ordinal);
                }
            }
            #[cfg(feature = "semantic-policy")]
            if descriptor.non_actor_groups & (1 << 3) != 0 {
                edit_members.push(FrozenPolicyGroupMember {
                    ordinal: descriptor.ordinal,
                    identity: descriptor.identity,
                    source_identity: descriptor.source_identity,
                    bytes_identity: row.bytes_identity,
                    content_identity: descriptor.content_identity,
                    origin: descriptor.origin,
                    edit_demonstration_material_roots: Some(descriptor.edit_material_roots.map(
                        |words| {
                            Identity256::from_bytes(std::array::from_fn(|index| {
                                words[index / 8].to_le_bytes()[index % 8]
                            }))
                        },
                    )),
                });
            }
        }
        Ok(Arc::new(FrozenTrainingRoster {
            arena: Arc::downgrade(self),
            archive_count: published.archive_count,
            chain_head: published.chain_head,
            rows,
            groups,
            #[cfg(feature = "semantic-policy")]
            edit_members: edit_members.into_boxed_slice(),
            _reservation: reservation,
        }))
    }
}

/// Fixed device port of the native-selected complete training roster.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SemanticTrainingViewPort {
    Selection,
    RosterRows,
    Objective,
    ObjectiveGroups,
    ObjectiveGroupMembers,
    Canaries,
    TokenIds,
    MaskLabels,
    MaskWeights,
    AutoregressiveLabels,
    RetentionLabels,
    BranchLabels,
    BranchIds,
    SourceSlots,
    LogicalPositions,
    Kinds,
    Parents,
}

impl SemanticTrainingViewPort {
    /// Canonical public order of the complete selected roster.
    pub const ALL: [Self; 17] = [
        Self::Selection,
        Self::RosterRows,
        Self::Objective,
        Self::ObjectiveGroups,
        Self::ObjectiveGroupMembers,
        Self::Canaries,
        Self::TokenIds,
        Self::MaskLabels,
        Self::MaskWeights,
        Self::AutoregressiveLabels,
        Self::RetentionLabels,
        Self::BranchLabels,
        Self::BranchIds,
        Self::SourceSlots,
        Self::LogicalPositions,
        Self::Kinds,
        Self::Parents,
    ];
}

impl SemanticSelectedTrainingView {
    pub(crate) fn bind_training_roster(
        &mut self,
        roster: Arc<FrozenTrainingRoster>,
    ) -> Result<(), SemanticTransitionError> {
        let arena = roster
            .arena
            .upgrade()
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        if !Arc::ptr_eq(&self.arena, &arena)
            || self
                .training_roster
                .as_ref()
                .is_some_and(|original| !Arc::ptr_eq(original, &roster))
        {
            return Err(input_error(
                "Update changed its original training roster owner",
            ));
        }
        self.training_roster = Some(roster);
        Ok(())
    }

    pub(crate) fn training_roster_projection(
        &self,
    ) -> Result<(Vec<Arc<[u8]>>, Vec<(u64, Vec<u64>)>), SemanticTransitionError> {
        self.training_roster
            .as_ref()
            .ok_or_else(|| input_error("Update lost its registered training roster"))?
            .projection()
    }

    pub fn capacity(&self) -> usize {
        self.arena.capacity
    }

    pub fn row_count(&self) -> usize {
        self.arena.row_count
    }

    pub fn selection(&self) -> DeviceMemoryView<SemanticTrainingViewSelection> {
        self.storage.selection.view()
    }

    pub fn roster_rows(&self) -> DeviceMemoryView<SemanticTrainingRosterRow> {
        self.storage.roster_rows.view()
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn objective(&self) -> DeviceMemoryView<SemanticTrainingObjectiveRecord> {
        self.storage.objective.view()
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn objective_groups(
        &self,
    ) -> DeviceMemoryView<SemanticTrainingObjectiveGroupRecord> {
        self.storage.groups.view()
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn objective_group_members(&self) -> DeviceMemoryView<u64> {
        self.storage.group_members.view()
    }

    /// A finite loop ceiling, not a charge or an observed logical member count.
    #[cfg(feature = "semantic-policy")]
    pub(crate) fn objective_member_capacity(&self) -> Result<u64, SemanticTransitionError> {
        u64::try_from(self.storage.group_members.len())
            .map_err(|_| SemanticTransitionError::GenerationExhausted)
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn actor_group_member_count(&self) -> u64 {
        self.arena.actor_group_member_count
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn actor_group_members(&self) -> &[FrozenPolicyGroupMember] {
        &self.arena.actor_group_members
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn edit_group_members(&self) -> &[FrozenPolicyGroupMember] {
        self.training_roster
            .as_ref()
            .map_or(&self.arena.edit_group_members, |roster| {
                roster.edit_members.as_ref()
            })
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn actor_group_member_index<B: AsRef<[u8]>>(
        &self,
        ordinal: u64,
        row: &SemanticTrainingViewRow<B>,
    ) -> Result<usize, SemanticTransitionError> {
        let roots = row.edit_demonstration_material_roots()?;
        let descriptor = validate_row(
            usize::try_from(ordinal)
                .map_err(|_| input_error("actor group ordinal exceeds host address space"))?,
            row,
            0,
            &self.arena.training_domain,
        )?;
        self.actor_group_members()
            .iter()
            .position(|member| {
                member.ordinal == ordinal
                    && member.identity == descriptor.identity
                    && member.source_identity == descriptor.source_identity
                    && member.bytes_identity == row.bytes_identity
                    && member.content_identity == descriptor.content_identity
                    && member.origin == descriptor.origin
                    && member.edit_demonstration_material_roots == roots
            })
            .ok_or_else(|| input_error("original replay is not an exact frozen actor group member"))
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn edit_group_member_index<B: AsRef<[u8]>>(
        &self,
        ordinal: u64,
        row: &SemanticTrainingViewRow<B>,
    ) -> Result<Option<usize>, SemanticTransitionError> {
        let roots = row.edit_demonstration_material_roots()?;
        let descriptor = validate_row(
            usize::try_from(ordinal)
                .map_err(|_| input_error("edit group ordinal exceeds host address space"))?,
            row,
            0,
            &self.arena.training_domain,
        )?;
        Ok(self.edit_group_members().iter().position(|member| {
            member.ordinal == ordinal
                && member.identity == descriptor.identity
                && member.source_identity == descriptor.source_identity
                && member.bytes_identity == row.bytes_identity
                && member.content_identity == descriptor.content_identity
                && member.origin == descriptor.origin
                && member.edit_demonstration_material_roots == roots
        }))
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn critic_term(&self, index: usize) -> DeviceMemoryView<f32> {
        self.storage.critic_terms.slice(index..index + 1)
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn critic_terms(&self) -> DeviceMemoryView<f32> {
        self.storage.critic_terms.view()
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn critic_total(&self) -> DeviceMemoryView<f32> {
        self.storage.critic_total.view()
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn canaries(&self) -> DeviceMemoryView<SemanticTrainingCanaryRecord> {
        self.arena.canaries.view()
    }

    pub(crate) fn canary_rows(&self) -> [u64; 5] {
        self.arena.canary_rows
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn protected_members(&self) -> DeviceMemoryView<u64> {
        self.arena
            .protected_members
            .view()
            .slice(..self.arena.protected_member_count)
    }

    pub fn token_ids(&self) -> DeviceMemoryView<i64> {
        self.storage.token_ids.view()
    }

    pub fn mask_labels(&self) -> DeviceMemoryView<i64> {
        self.storage.mask_labels.view()
    }

    pub fn mask_weights(&self) -> DeviceMemoryView<f32> {
        self.storage.mask_weights.view()
    }

    pub fn ar_labels(&self) -> DeviceMemoryView<i64> {
        self.storage.ar_labels.view()
    }

    pub fn retention_labels(&self) -> DeviceMemoryView<i64> {
        self.storage.retention_labels.view()
    }

    pub fn branch_labels(&self) -> DeviceMemoryView<i64> {
        self.storage.branch_labels.view()
    }

    pub fn branch_ids(&self) -> DeviceMemoryView<i64> {
        self.storage.branch_ids.view()
    }

    pub fn source_slots(&self) -> DeviceMemoryView<i64> {
        self.storage.source_slots.view()
    }

    pub fn logical_positions(&self) -> DeviceMemoryView<i64> {
        self.storage.logical_positions.view()
    }

    pub fn kinds(&self) -> DeviceMemoryView<i64> {
        self.storage.kinds.view()
    }

    pub fn parents(&self) -> DeviceMemoryView<i64> {
        self.storage.parents.view()
    }

    pub(crate) fn port(
        &self,
        port: SemanticTrainingViewPort,
    ) -> Result<TrainingViewPort, SemanticTransitionError> {
        // SAFETY: every retained port below has its original typed allocation;
        // its original scalar layout comes from the same immutable arena.
        let view = unsafe {
            match port {
                SemanticTrainingViewPort::Selection => self.storage.selection.view().cast::<u8>(),
                SemanticTrainingViewPort::RosterRows => {
                    self.storage.roster_rows.view().cast::<u8>()
                }
                SemanticTrainingViewPort::Objective => self.storage.objective.view().cast::<u8>(),
                SemanticTrainingViewPort::ObjectiveGroups => {
                    self.storage.groups.view().cast::<u8>()
                }
                SemanticTrainingViewPort::ObjectiveGroupMembers => {
                    self.storage.group_members.view().cast::<u8>()
                }
                SemanticTrainingViewPort::Canaries => self.arena.canaries.view().cast::<u8>(),
                SemanticTrainingViewPort::TokenIds => self.storage.token_ids.view().cast::<u8>(),
                SemanticTrainingViewPort::MaskLabels => {
                    self.storage.mask_labels.view().cast::<u8>()
                }
                SemanticTrainingViewPort::MaskWeights => {
                    self.storage.mask_weights.view().cast::<u8>()
                }
                SemanticTrainingViewPort::AutoregressiveLabels => {
                    self.storage.ar_labels.view().cast::<u8>()
                }
                SemanticTrainingViewPort::RetentionLabels => {
                    self.storage.retention_labels.view().cast::<u8>()
                }
                SemanticTrainingViewPort::BranchLabels => {
                    self.storage.branch_labels.view().cast::<u8>()
                }
                SemanticTrainingViewPort::BranchIds => self.storage.branch_ids.view().cast::<u8>(),
                SemanticTrainingViewPort::SourceSlots => {
                    self.storage.source_slots.view().cast::<u8>()
                }
                SemanticTrainingViewPort::LogicalPositions => {
                    self.storage.logical_positions.view().cast::<u8>()
                }
                SemanticTrainingViewPort::Kinds => self.storage.kinds.view().cast::<u8>(),
                SemanticTrainingViewPort::Parents => self.storage.parents.view().cast::<u8>(),
            }
        }
        .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let (shape, strides, dtype) = self.arena.port_layout(port)?;
        Ok((view, shape, strides, dtype))
    }

    pub(crate) fn enqueue_device_selection(
        &self,
        selected_view: DeviceMemoryView<u8>,
        coordinates: DeviceMemoryView<u64>,
    ) -> Result<(), SemanticTransitionError> {
        if coordinates.len() != 5 {
            return Err(input_error(
                "prepared training-view coordinates require cursor and four RNG words",
            ));
        }
        self.enqueue(selected_view, 0, [0; 4], Some(coordinates), None)
    }

    fn enqueue(
        &self,
        selected_view: DeviceMemoryView<u8>,
        cursor: u64,
        training_rng: [u64; 4],
        coordinates: Option<DeviceMemoryView<u64>>,
        cold_work: Option<&DeviceMemoryView<u64>>,
    ) -> Result<(), SemanticTransitionError> {
        self.enqueue_with_original(
            selected_view,
            cursor,
            training_rng,
            coordinates,
            cold_work,
            #[cfg(feature = "semantic-policy")]
            None,
        )
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn enqueue_original(
        &self,
        selected_view: DeviceMemoryView<u8>,
        cursor: u64,
        training_rng: [u64; 4],
        cold_work: Option<&DeviceMemoryView<u64>>,
        commands: &mut [OriginalNativeCommand; 2],
        poisoned: &mut bool,
    ) -> Result<(), SemanticTransitionError> {
        self.enqueue_with_original(
            selected_view,
            cursor,
            training_rng,
            None,
            cold_work,
            Some((commands, poisoned)),
        )
    }

    fn enqueue_with_original(
        &self,
        selected_view: DeviceMemoryView<u8>,
        cursor: u64,
        training_rng: [u64; 4],
        coordinates: Option<DeviceMemoryView<u64>>,
        cold_work: Option<&DeviceMemoryView<u64>>,
        #[cfg(feature = "semantic-policy")] original: Option<(
            &mut [OriginalNativeCommand; 2],
            &mut bool,
        )>,
    ) -> Result<(), SemanticTransitionError> {
        self.arena.require_authenticated_appends()?;
        let publication = self.arena.publication.as_ref().ok_or_else(|| {
            input_error(
                "training replay requires its original publication binding before selection",
            )
        })?;
        let (origin_candidate_ptr, origin_candidate_count) =
            if let Some(candidates) = self._origin_candidates.as_ref() {
                (
                    candidates.device_ptr_value(),
                    u64::try_from(candidates.len())
                        .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
                )
            } else {
                (0, 0)
            };
        let launch = TrainingViewLaunch {
            mask_weighting: self.arena.training_domain.mask_weighting as u64,
            autoregressive_coefficient_bits: u64::from(
                self.arena.training_domain.autoregressive_coefficient_bits,
            ),
            clean_conditioning: self.arena.training_domain.clean_conditioning as u64,
            descriptors: self.arena.descriptors.device_ptr_value(),
            raw: self.arena.raw.device_ptr_value(),
            row_count: u64::try_from(self.arena.row_count)
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            selected_view: *selected_view.device_ptr(),
            selected_view_bytes: u64::try_from(selected_view.len())
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            cursor,
            training_rng,
            coordinates: coordinates.as_ref().map_or(0, |view| *view.device_ptr()),
            origin_candidates: origin_candidate_ptr,
            origin_candidate_count,
            selection: self.storage.selection.device_ptr_value(),
            roster_rows: self.storage.roster_rows.device_ptr_value(),
            capacity: u64::try_from(self.arena.capacity)
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            token_ids: self.storage.token_ids.device_ptr_value(),
            mask_labels: self.storage.mask_labels.device_ptr_value(),
            mask_weights: self.storage.mask_weights.device_ptr_value(),
            ar_labels: self.storage.ar_labels.device_ptr_value(),
            retention_labels: self.storage.retention_labels.device_ptr_value(),
            branch_labels: self.storage.branch_labels.device_ptr_value(),
            branch_ids: self.storage.branch_ids.device_ptr_value(),
            source_slots: self.storage.source_slots.device_ptr_value(),
            logical_positions: self.storage.logical_positions.device_ptr_value(),
            kinds: self.storage.kinds.device_ptr_value(),
            parents: self.storage.parents.device_ptr_value(),
            cold_work: cold_work.map_or(0, |work| *work.device_ptr()),
            initial_row_count: u64::try_from(self.arena.initial_row_count)
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            original_slot_boundary: self.arena.original_slot_boundary as u64,
            objective_template: self.arena.objective.device_ptr_value(),
            groups_template: self.arena.groups.device_ptr_value(),
            group_members_template: self.arena.group_members.device_ptr_value(),
            objective: self.storage.objective.device_ptr_value(),
            groups: self.storage.groups.device_ptr_value(),
            group_members: self.storage.group_members.device_ptr_value(),
            group_member_capacity: self.arena.group_members.len() as u64,
            publication_word: *publication.word.device_ptr(),
            directories: [
                *publication.directories[0].device_ptr(),
                *publication.directories[1].device_ptr(),
            ],
            directory_count: publication.directories[0].len() as u64,
            publication_storage: *publication.storage.device_ptr(),
            publication_storage_count: (publication.storage.len() / 3) as u64,
            append_entries: [
                *publication.entries[0].device_ptr(),
                *publication.entries[1].device_ptr(),
            ],
            append_entries_bytes: [
                publication.entries[0].len() as u64,
                publication.entries[1].len() as u64,
            ],
            append_payloads: [
                *publication.payloads[0].device_ptr(),
                *publication.payloads[1].device_ptr(),
            ],
            append_payload_bytes: [
                publication.payloads[0].len() as u64,
                publication.payloads[1].len() as u64,
            ],
            snapshot_bound: u64::from(self.training_roster.is_some()),
            snapshot_archive_count: self
                .training_roster
                .as_ref()
                .map_or(0, |roster| roster.archive_count),
            snapshot_eligible_count: self
                .training_roster
                .as_ref()
                .map_or(0, |roster| roster.rows.len() as u64),
            snapshot_chain_head: self
                .training_roster
                .as_ref()
                .map_or([0; 4], |roster| identity_words(roster.chain_head)),
        };
        let record = || {
            let mut recorder = self.arena.domain.new_strict_recorder();
            recorder.read(&self.arena.descriptors);
            recorder.read(&self.arena.raw);
            recorder.read(&self.arena.objective);
            recorder.read(&self.arena.groups);
            recorder.read(&self.arena.group_members);
            recorder.read(&publication.word);
            recorder.read(&publication.directories[0]);
            recorder.read(&publication.directories[1]);
            recorder.read(&publication.storage);
            for bank in 0..2 {
                recorder.read(&publication.entries[bank]);
                recorder.read(&publication.payloads[bank]);
            }
            recorder.read(&selected_view);
            if let Some(candidates) = &self._origin_candidates {
                recorder.read(candidates.as_ref());
            }
            if let Some(coordinates) = &coordinates {
                recorder.read(coordinates);
            }
            if let Some(work) = cold_work {
                recorder.read_write(work);
            }
            recorder.write(&self.storage.selection);
            recorder.write(&self.storage.roster_rows);
            recorder.write(&self.storage.objective);
            recorder.write(&self.storage.groups);
            recorder.write(&self.storage.group_members);
            recorder.write(&self.storage.token_ids);
            recorder.write(&self.storage.mask_labels);
            recorder.write(&self.storage.mask_weights);
            recorder.write(&self.storage.ar_labels);
            recorder.write(&self.storage.retention_labels);
            recorder.write(&self.storage.branch_labels);
            recorder.write(&self.storage.branch_ids);
            recorder.write(&self.storage.source_slots);
            recorder.write(&self.storage.logical_positions);
            recorder.write(&self.storage.kinds);
            recorder.write(&self.storage.parents);
            recorder
        };
        let select = self.arena.select.clone();
        let gather = self.arena.gather.clone();
        let gather_grid = u32::try_from(self.arena.row_count)
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
        #[cfg(feature = "semantic-policy")]
        if let Some((commands, poisoned)) = original {
            let [select_command, gather_command] = commands;
            for (command, kernel, grid) in [
                (select_command, select, 1),
                (gather_command, gather, gather_grid),
            ] {
                command.run(
                    &self.arena.domain,
                    poisoned,
                    record(),
                    |enqueue, entered, submitted| {
                        let argument = launch.into_kernel_param_storage();
                        let mut parameters = [argument.as_kernel_param()];
                        // SAFETY: this original selection retains every fixed port,
                        // source view and publication allocation registered above.
                        unsafe {
                            kernel.launch_raw_in_original(
                                enqueue,
                                LaunchConfig {
                                    grid_dim: (grid, 1, 1),
                                    block_dim: (256, 1, 1),
                                    shared_mem_bytes: 0,
                                },
                                &mut parameters,
                                false,
                                entered,
                                submitted,
                            )
                        }
                        .map_err(|error| xlog_core::XlogError::Kernel(error.to_string()))
                    },
                )?;
            }
            return Ok(());
        }
        let enqueued = unsafe {
            self.arena.domain.enqueue(record(), |stream| {
                select.clone().launch_in(
                    stream,
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (launch,),
                )?;
                gather.clone().launch_in(
                    stream,
                    LaunchConfig {
                        grid_dim: (gather_grid, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (launch,),
                )
            })
        }
        .map_err(map_enqueue_error)?;
        enqueued
            .commit()
            .map_err(|error| runtime_error("training-view launch commit", error))
    }
}

/// The genuine original roster, fully checked before any reserved device slot is written.
pub(crate) struct PreparedOriginalTrainingRoster {
    pub descriptors: Vec<TrainingViewRowDescriptor>,
    pub raw: Vec<u8>,
    pub objective: SemanticTrainingObjectiveRecord,
    pub groups: Vec<SemanticTrainingObjectiveGroupRecord>,
    pub group_members: Vec<u64>,
    original_groups: Vec<(u64, Vec<u64>)>,
    pub canaries: Vec<SemanticTrainingCanaryRecord>,
    canary_rows: [u64; 5],
    pub protected_members: Vec<u64>,
    #[cfg(feature = "semantic-policy")]
    actor_group_member_count: u64,
    #[cfg(feature = "semantic-policy")]
    actor_group_members: Box<[FrozenPolicyGroupMember]>,
    #[cfg(feature = "semantic-policy")]
    edit_group_members: Box<[FrozenPolicyGroupMember]>,
    pub initial_row_count: usize,
    pub original_slot_boundary: usize,
    row_bytes: usize,
    capacity: usize,
    row_capacity: usize,
    materialized: bool,
    protected_member_count: usize,
    pub prefix_identity: Identity256,
    pub(crate) material_reservation:
        Option<Arc<crate::semantic_transition::SemanticReplayMaterialReservation>>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct TrainingOriginalMaterializationInput {
    pub lease: u64,
    pub source: u64,
    pub source_bytes: u64,
    pub destinations: [u64; 7],
    pub lengths: [u64; 7],
    pub original_count: u64,
    pub original_prefix_identity: Identity256,
}

// SAFETY: the private materialization launch ABI contains only initialized u64 and identity words.
unsafe impl DeviceRepr for TrainingOriginalMaterializationInput {}
const _: () = assert!(size_of::<TrainingOriginalMaterializationInput>() == 176);

/// Cold-reserved replay storage used by the native Update selector.
pub(crate) struct SemanticTrainingViewArena {
    training_domain: SemanticTrainingDomain,
    provider: Arc<CudaKernelProvider>,
    domain: ResidentExecutionDomain,
    select: CudaFunction,
    gather: CudaFunction,
    descriptors: TrackedCudaSlice<TrainingViewRowDescriptor>,
    raw: TrackedCudaSlice<u8>,
    objective: TrackedCudaSlice<SemanticTrainingObjectiveRecord>,
    groups: TrackedCudaSlice<SemanticTrainingObjectiveGroupRecord>,
    group_members: TrackedCudaSlice<u64>,
    original_groups: Vec<(u64, Vec<u64>)>,
    append_roster: Mutex<PublishedTrainingAppendRoster>,
    canaries: TrackedCudaSlice<SemanticTrainingCanaryRecord>,
    canary_rows: [u64; 5],
    #[cfg(feature = "semantic-policy")]
    protected_members: TrackedCudaSlice<u64>,
    #[cfg(feature = "semantic-policy")]
    actor_group_member_count: u64,
    #[cfg(feature = "semantic-policy")]
    actor_group_members: Box<[FrozenPolicyGroupMember]>,
    #[cfg(feature = "semantic-policy")]
    edit_group_members: Box<[FrozenPolicyGroupMember]>,
    row_count: usize,
    initial_row_count: usize,
    original_slot_boundary: usize,
    materialized: bool,
    protected_member_count: usize,
    prefix_identity: Identity256,
    #[cfg(feature = "semantic-policy")]
    original_sources: Vec<(u64, u64)>,
    row_bytes: usize,
    publication: Option<TrainingPublicationBinding>,
    replay_capacity: Option<SemanticReplayAppendBinding>,
    appends_authenticated: AtomicBool,
    capacity: usize,
    material_reservation:
        Option<Arc<crate::semantic_transition::SemanticReplayMaterialReservation>>,
}

impl SemanticTrainingViewArena {
    pub(crate) fn original_roster_allocation_bound<'a, B: AsRef<[u8]> + 'a>(
        rows: impl Clone + Iterator<Item = &'a SemanticTrainingViewRow<B>>,
        objective: Option<&SemanticTrainingObjective>,
        training_domain: &SemanticTrainingDomain,
        canary_source: &SemanticTrainingCanarySource,
        replay_binding: Option<&SemanticReplayAppendBinding>,
    ) -> Result<u64, SemanticTransitionError> {
        let row_count = rows.clone().count();
        let row_bytes = rows.clone().try_fold(0usize, |sum, row| {
            sum.checked_add(row.bytes.as_ref().len())
                .ok_or(SemanticTransitionError::GenerationExhausted)
        })?;
        let row_capacity = replay_binding.map_or(row_count, |binding| binding.row_capacity);
        let raw_capacity = replay_binding.map_or(row_bytes, |binding| binding.raw_byte_capacity);
        let member_capacity = row_capacity
            .checked_mul(8)
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let window = usize::try_from(training_domain.window)
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
        let projection_words = canary_source
            .statements
            .len()
            .checked_mul(5)
            .and_then(|n| n.checked_add(13))
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let protected_capacity = canary_source
            .statements
            .len()
            .checked_mul(7)
            .and_then(|n| n.checked_add(13))
            .and_then(|n| n.checked_add(window))
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let mut bound = 0usize;
        let mut add = |count: usize, width: usize| -> Result<(), SemanticTransitionError> {
            bound = bound
                .checked_add(
                    count
                        .checked_mul(width)
                        .ok_or(SemanticTransitionError::GenerationExhausted)?,
                )
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
            Ok(())
        };
        let tree = |key: usize| {
            key.checked_mul(11)
                .and_then(|n| n.checked_add(16 * size_of::<usize>()))
                .ok_or(SemanticTransitionError::GenerationExhausted)
        };
        add(
            1,
            size_of::<Self>() + size_of::<PreparedOriginalTrainingRoster>(),
        )?;
        add(
            2,
            size_of::<crate::semantic_transition::SemanticReplayMaterialReservation>()
                + 2 * size_of::<usize>(),
        )?;
        add(
            row_count,
            size_of::<SemanticTrainingViewRow<B>>()
                + 2 * size_of::<crate::semantic_transition::SemanticReplayMaterialReservation>()
                + tree(32)?
                + size_of::<Identity256>()
                + size_of::<bool>(),
        )?;
        // Original vectors, all ABI packing copies, the growing packed buffer
        // and original upload staging coexist during materialization. Six times
        // each count-derived array extent includes their actual Vec growth.
        add(
            row_count.max(row_capacity),
            6 * size_of::<TrainingViewRowDescriptor>(),
        )?;
        add(row_bytes.max(raw_capacity), 6)?;
        add(8, 6 * size_of::<SemanticTrainingObjectiveGroupRecord>())?;
        add(5, 6 * size_of::<SemanticTrainingCanaryRecord>())?;
        add(member_capacity, 6 * size_of::<u64>())?;
        add(protected_capacity, 6 * size_of::<u64>())?;
        add(1, 6 * size_of::<SemanticTrainingObjectiveRecord>())?;
        add(projection_words, 2 * size_of::<u64>())?;
        add(4, 3 * size_of::<u64>())?;
        add(8, 1)?;
        #[cfg(feature = "semantic-policy")]
        add(row_count, 4 * size_of::<FrozenPolicyGroupMember>())?;
        add(
            training_domain.manifests.capacity(),
            size_of::<SemanticTrainingManifest>(),
        )?;
        add(training_domain.training_seed.capacity(), 1)?;
        if let Some(binding) = replay_binding {
            add(
                binding.append_capacity,
                size_of::<Arc<AuthenticatedTrainingAppendRow>>(),
            )?;
        }
        add(member_capacity, 2 * size_of::<u64>())?;
        add(8, size_of::<(u64, Vec<u64>)>())?;
        if let Some(objective) = objective {
            add(
                objective.groups.capacity(),
                size_of::<SemanticTrainingObjectiveGroup>(),
            )?;
            add(
                objective.canaries.capacity(),
                size_of::<SemanticTrainingCanary>(),
            )?;
            let mut members = 0usize;
            for group in &objective.groups {
                add(group.row_ordinals.capacity(), size_of::<u64>())?;
                members = members
                    .checked_add(group.row_ordinals.len())
                    .ok_or(SemanticTransitionError::GenerationExhausted)?;
            }
            // Refusal paths can have larger supplied rosters than the admitted
            // padded capacity; they still allocate only their visited prefix.
            add(members, 4 * size_of::<u64>())?;
            for canary in &objective.canaries {
                add(canary.obligation_positions.capacity(), size_of::<u64>())?;
                add(canary.protected_positions.capacity(), size_of::<u64>())?;
            }
            add(objective.truth_tokens.len(), tree(size_of::<u64>())?)?;
        }
        add(7, size_of::<DeviceMemoryView<u8>>())?;
        add(
            1,
            crate::semantic_transition::original_training_materialization_metadata_bytes()?,
        )?;
        add(
            1,
            crate::semantic_transition::state_restoration::OriginalDeviceWrite::metadata_allocation_bytes::<TrainingViewRowDescriptor>()
                + crate::semantic_transition::state_restoration::OriginalDeviceWrite::metadata_allocation_bytes::<u8>()
                + crate::semantic_transition::state_restoration::OriginalDeviceWrite::metadata_allocation_bytes::<SemanticTrainingObjectiveRecord>()
                + crate::semantic_transition::state_restoration::OriginalDeviceWrite::metadata_allocation_bytes::<SemanticTrainingObjectiveGroupRecord>()
                + 2 * crate::semantic_transition::state_restoration::OriginalDeviceWrite::metadata_allocation_bytes::<u64>()
                + crate::semantic_transition::state_restoration::OriginalDeviceWrite::metadata_allocation_bytes::<SemanticTrainingCanaryRecord>(),
        )?;
        add(2, size_of::<TrainingOriginalMaterializationInput>())?;
        u64::try_from(bound).map_err(|_| SemanticTransitionError::GenerationExhausted)
    }

    pub(crate) fn original_count(&self) -> usize {
        self.initial_row_count
    }

    #[cfg(feature = "semantic-policy")]
    pub(crate) fn original_policy_group_members(
        &self,
    ) -> (&[FrozenPolicyGroupMember], &[FrozenPolicyGroupMember]) {
        (&self.actor_group_members, &self.edit_group_members)
    }

    pub(crate) fn original_slot_boundary(&self) -> usize {
        self.original_slot_boundary
    }

    pub(crate) fn is_materialized(&self) -> bool {
        self.materialized
    }

    pub(crate) fn original_prefix_identity(&self) -> Identity256 {
        self.prefix_identity
    }

    pub(crate) fn physical_ordinal(
        &self,
        ordinal: usize,
    ) -> Result<usize, SemanticTransitionError> {
        if ordinal < self.initial_row_count {
            return Ok(ordinal);
        }
        self.original_slot_boundary
            .checked_add(ordinal - self.initial_row_count)
            .filter(|physical| *physical < self.row_count)
            .ok_or_else(|| input_error("training row exceeds its original reserved suffix"))
    }

    pub(crate) fn prepare_materialization(
        &self,
        rows: Vec<SemanticTrainingViewRow>,
        objective: SemanticTrainingObjective,
        task_identity: Identity256,
        task_content: SemanticTaskContentIdentity,
        canary_source: &SemanticTrainingCanarySource,
    ) -> Result<PreparedOriginalTrainingRoster, SemanticTransitionError> {
        self.prepare_materialization_rows(
            rows,
            objective,
            task_identity,
            task_content,
            canary_source,
        )
    }

    pub(crate) fn prepare_materialization_rows<B: AsRef<[u8]>>(
        &self,
        rows: Vec<SemanticTrainingViewRow<B>>,
        objective: SemanticTrainingObjective,
        task_identity: Identity256,
        task_content: SemanticTaskContentIdentity,
        canary_source: &SemanticTrainingCanarySource,
    ) -> Result<PreparedOriginalTrainingRoster, SemanticTransitionError> {
        if self.materialized || rows.is_empty() {
            return Err(input_error(
                "original training roster materializes exactly once from genuine rows",
            ));
        }
        Self::prepare_original_roster(
            rows,
            Some(objective),
            &self.training_domain,
            task_identity,
            task_content,
            canary_source,
            &self.replay_capacity,
        )
    }

    pub(crate) fn finish_materialization(&mut self, prepared: PreparedOriginalTrainingRoster) {
        #[cfg(feature = "semantic-policy")]
        {
            self.original_sources = prepared.descriptors[..prepared.initial_row_count]
                .iter()
                .map(|row| (row.raw_offset, row.raw_bytes))
                .collect();
        }
        self.material_reservation = prepared.material_reservation;
        self.initial_row_count = prepared.initial_row_count;
        self.materialized = true;
        self.protected_member_count = prepared.protected_member_count;
        self.canary_rows = prepared.canary_rows;
        self.prefix_identity = prepared.prefix_identity;
        self.original_groups = prepared.original_groups;
        #[cfg(feature = "semantic-policy")]
        {
            self.actor_group_member_count = prepared.actor_group_member_count;
            self.actor_group_members = prepared.actor_group_members;
            self.edit_group_members = prepared.edit_group_members;
        }
    }

    pub(crate) fn materialization_destinations(&self) -> Vec<DeviceMemoryView<u8>> {
        // SAFETY: these native scalar ABI buffers have fully initialized integer layouts.
        let mut views = vec![
            unsafe { self.descriptors.view().cast::<u8>() }.expect("descriptor byte layout"),
            self.raw.view(),
            unsafe { self.objective.view().cast::<u8>() }.expect("objective byte layout"),
            unsafe { self.groups.view().cast::<u8>() }.expect("group byte layout"),
            unsafe { self.group_members.view().cast::<u8>() }.expect("member byte layout"),
            unsafe { self.canaries.view().cast::<u8>() }.expect("canary byte layout"),
        ];
        #[cfg(feature = "semantic-policy")]
        views.push(
            unsafe { self.protected_members.view().cast::<u8>() }.expect("protected byte layout"),
        );
        views
    }

    pub(crate) fn row_capacity(&self) -> usize {
        self.row_count
    }

    pub(crate) fn raw_capacity_bytes(&self) -> usize {
        self.raw.len()
    }

    pub(crate) fn replay_capacity(&self) -> Option<&SemanticReplayAppendBinding> {
        self.replay_capacity.as_ref()
    }

    pub(crate) fn port_layout(
        &self,
        port: SemanticTrainingViewPort,
    ) -> Result<TrainingViewPortLayout, SemanticTransitionError> {
        let extent = |length: usize| {
            i64::try_from(length).map_err(|_| SemanticTransitionError::GenerationExhausted)
        };
        let words = |bytes: usize| extent(bytes / size_of::<u64>());
        let vector = |length| -> Result<TrainingViewPortLayout, SemanticTransitionError> {
            Ok((vec![extent(length)?], vec![1], (1, 64)))
        };
        let records = |length, bytes| -> Result<TrainingViewPortLayout, SemanticTransitionError> {
            let width = words(bytes)?;
            Ok((vec![extent(length)?, width], vec![width, 1], (1, 64)))
        };
        match port {
            SemanticTrainingViewPort::Selection => {
                vector(size_of::<SemanticTrainingViewSelection>() / size_of::<u64>())
            }
            SemanticTrainingViewPort::RosterRows => {
                records(self.row_count, size_of::<SemanticTrainingRosterRow>())
            }
            SemanticTrainingViewPort::Objective => {
                vector(size_of::<SemanticTrainingObjectiveRecord>() / size_of::<u64>())
            }
            SemanticTrainingViewPort::ObjectiveGroups => records(
                self.groups.len(),
                size_of::<SemanticTrainingObjectiveGroupRecord>(),
            ),
            SemanticTrainingViewPort::ObjectiveGroupMembers => vector(self.group_members.len()),
            SemanticTrainingViewPort::Canaries => records(
                self.canaries.len(),
                size_of::<SemanticTrainingCanaryRecord>(),
            ),
            _ => {
                let rows = extent(self.row_count)?;
                let capacity = extent(self.capacity)?;
                let dtype = if port == SemanticTrainingViewPort::MaskWeights {
                    (2, 32)
                } else {
                    (0, 64)
                };
                Ok((vec![rows, capacity], vec![capacity, 1], dtype))
            }
        }
    }

    pub(crate) fn selection_native_work_ceiling(
        &self,
        origin_candidates: Option<&TrackedCudaSlice<SemanticTrainingViewOriginRecord>>,
    ) -> Result<[u64; 9], SemanticTransitionError> {
        let publication = self.publication.as_ref().ok_or_else(|| {
            input_error("training selection work requires its original publication binding")
        })?;
        let extent = |value: usize| {
            u64::try_from(value).map_err(|_| SemanticTransitionError::GenerationExhausted)
        };
        let add = |left: u64, right: u64| {
            left.checked_add(right)
                .ok_or(SemanticTransitionError::GenerationExhausted)
        };
        let multiply = |left: u64, right: u64| {
            left.checked_mul(right)
                .ok_or(SemanticTransitionError::GenerationExhausted)
        };
        let sum = |terms: &[u64]| {
            terms
                .iter()
                .try_fold(0u64, |total, &value| add(total, value))
        };
        let rows = extent(self.row_count)?;
        // The reserved finite roster also covers deferred materialization.
        let original_rows = rows;
        let append_slots = rows
            .checked_sub(extent(self.original_slot_boundary)?)
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let members = extent(self.group_members.len())?;
        let candidates = extent(origin_candidates.map_or(0, TrackedCudaSlice::len))?;
        // These are the charged visits of the same select/gather kernels. Each
        // possible branch uses the finite original roster, not the active prefix.
        let table_slots = sum(&[
            extent(publication.directories[0].len())?,
            members,
            extent(self.raw.len())?,
            rows,
            multiply(original_rows, candidates)?,
            multiply(append_slots, append_slots)?,
            multiply(8, append_slots)?,
            12,
        ])?;
        let canonical_bytes = sum(&[
            multiply(2, extent(size_of::<SemanticTrainingViewSelection>())?)?,
            multiply(
                multiply(2, rows)?,
                extent(size_of::<SemanticTrainingRosterRow>())?,
            )?,
            multiply(members, 2 * size_of::<u64>() as u64)?,
            multiply(
                extent(self.groups.len())?,
                extent(size_of::<SemanticTrainingObjectiveGroupRecord>())?,
            )?,
            extent(size_of::<SemanticTrainingObjectiveRecord>())?,
            multiply(rows, size_of::<u64>() as u64)?,
            2 * size_of::<u64>() as u64,
            multiply(
                multiply(multiply(2, rows)?, extent(self.capacity)?)?,
                TRAINING_VIEW_ROW_BYTES as u64,
            )?,
        ])?;
        // NativeWorkEvent order: Command, TableSlot, ChainLink, Category,
        // SortComparison, CdfStep, PhiloxRound, ShaBlock, CanonicalByte.
        Ok([0, table_slots, 0, 0, 0, 0, 0, 0, canonical_bytes])
    }

    pub(crate) fn prepare_training_appends(
        self: &Arc<Self>,
        expected_count: u64,
        archive_count: u64,
        chain_head: Identity256,
        rows: Vec<Arc<AuthenticatedTrainingAppendRow>>,
    ) -> Result<PreparedTrainingAppendPublication, SemanticTransitionError> {
        let published = self
            .append_roster
            .lock()
            .map_err(|_| input_error("authenticated training archive owner is poisoned"))?;
        let capacity = self.row_count - self.original_slot_boundary;
        let reconciled = expected_count == 0
            && published.archive_count == archive_count
            && published.chain_head == chain_head
            && published.rows.len() == rows.len()
            && published
                .rows
                .iter()
                .zip(&rows)
                .all(|(left, right)| same_training_append(left, right));
        let expected_rows = if reconciled { 0 } else { published.rows.len() };
        if (!reconciled && published.archive_count != expected_count)
            || archive_count < expected_count
            || archive_count > capacity as u64
            || expected_rows > capacity
            || published.rows.capacity() < expected_rows
            || rows.len() > published.rows.capacity() - expected_rows
            || rows.len() > capacity - expected_rows
            || rows.len() as u64 > archive_count - expected_count
            || rows.iter().enumerate().any(|(index, row)| {
                row.descriptor.ordinal != (self.initial_row_count + expected_rows + index) as u64
                    || row.descriptor.non_actor_groups & !31 != 0
            })
        {
            return Err(input_error(
                "training suffix differs from its original archive prefix",
            ));
        }
        Ok(PreparedTrainingAppendPublication {
            arena: Arc::downgrade(self),
            expected_count,
            expected_chain: published.chain_head,
            expected_rows,
            archive_count,
            chain_head,
            rows,
        })
    }

    pub(crate) fn publish_training_appends(
        &self,
        prepared: &PreparedTrainingAppendPublication,
    ) -> Result<(), SemanticTransitionError> {
        // Admission, vector capacity and complete qualification were checked
        // before the native commit. Any divergence here is uncertain custody,
        // not an ordinary refusal or permission to repeat acknowledgement.
        let arena = prepared
            .arena
            .upgrade()
            .ok_or(SemanticTransitionError::Poisoned)?;
        if !std::ptr::eq(self, arena.as_ref()) {
            return Err(SemanticTransitionError::Poisoned);
        }
        let mut published = self
            .append_roster
            .lock()
            .map_err(|_| SemanticTransitionError::Poisoned)?;
        if published.archive_count == prepared.archive_count
            && published.chain_head == prepared.chain_head
        {
            if published.rows.len() != prepared.expected_rows + prepared.rows.len()
                || !published.rows[prepared.expected_rows..]
                    .iter()
                    .zip(&prepared.rows)
                    .all(|(left, right)| same_training_append(left, right))
            {
                return Err(SemanticTransitionError::Poisoned);
            }
            return Ok(());
        }
        if published.archive_count != prepared.expected_count
            || published.chain_head != prepared.expected_chain
            || published.rows.len() != prepared.expected_rows
            || published.rows.capacity() - published.rows.len() < prepared.rows.len()
        {
            return Err(SemanticTransitionError::Poisoned);
        }
        published.rows.extend(prepared.rows.iter().cloned());
        published.archive_count = prepared.archive_count;
        published.chain_head = prepared.chain_head;
        Ok(())
    }

    pub(crate) fn require_append_authentication(&self) {
        self.appends_authenticated.store(false, Ordering::Release);
    }

    pub(crate) fn authenticate_appends(&self) {
        self.appends_authenticated.store(true, Ordering::Release);
    }

    fn require_authenticated_appends(&self) -> Result<(), SemanticTransitionError> {
        if !self.materialized {
            return Err(input_error(
                "original training reservation has no admitted full roster",
            ));
        }
        if !self.appends_authenticated.load(Ordering::Acquire) {
            return Err(input_error(
                "restored replay appends require their original receipts and canonical rows to be authenticated",
            ));
        }
        Ok(())
    }

    pub(crate) fn bind_publication(
        &mut self,
        publication_word: DeviceMemoryView<u64>,
        directories: [DeviceMemoryView<PublicationRange>; 2],
        storage: DeviceMemoryView<u64>,
        entries: [DeviceMemoryView<u8>; 2],
        payloads: [DeviceMemoryView<u8>; 2],
    ) -> Result<(), SemanticTransitionError> {
        let queue_bytes = self
            .row_count
            .checked_sub(self.original_slot_boundary)
            .and_then(|slots| slots.checked_mul(size_of::<SemanticTrainingReplayAppendEntry>()))
            .and_then(|bytes| bytes.checked_add(size_of::<SemanticTrainingReplayAppendHeader>()))
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        if self.publication.is_some()
            || publication_word.len() != 1
            || directories[0].len() != directories[1].len()
            || directories[0].is_empty()
            || storage.is_empty()
            || !storage.len().is_multiple_of(3)
            || entries.iter().any(|view| view.len() < queue_bytes)
        {
            return Err(input_error(
                "training replay requires its exact original publication views",
            ));
        }
        self.publication = Some(TrainingPublicationBinding {
            word: publication_word,
            directories,
            storage,
            entries,
            payloads,
        });
        Ok(())
    }

    pub(crate) fn rebind_publication(
        &mut self,
        publication_word: DeviceMemoryView<u64>,
        directories: [DeviceMemoryView<PublicationRange>; 2],
        storage: DeviceMemoryView<u64>,
        entries: [DeviceMemoryView<u8>; 2],
        payloads: [DeviceMemoryView<u8>; 2],
    ) -> Result<(), SemanticTransitionError> {
        self.publication = None;
        self.bind_publication(publication_word, directories, storage, entries, payloads)
    }

    pub(crate) fn append_storage(
        &self,
    ) -> (
        DeviceMemoryView<TrainingViewRowDescriptor>,
        DeviceMemoryView<u8>,
    ) {
        (self.descriptors.view(), self.raw.view())
    }

    pub(crate) fn prepare_append_row<B: AsRef<[u8]>>(
        &self,
        ordinal: usize,
        row: &SemanticTrainingViewRow<B>,
    ) -> Result<TrainingViewRowDescriptor, SemanticTransitionError> {
        if !self.materialized
            || ordinal < self.initial_row_count
            || row.basis != SemanticTrainingViewBasis::Episode
            || row.bytes.as_ref().len() != self.row_bytes
        {
            return Err(input_error(
                "replay append row is outside its reserved non-actor episode slot",
            ));
        }
        validate_row(
            ordinal,
            row,
            self.physical_ordinal(ordinal)?
                .checked_mul(self.row_bytes)
                .ok_or(SemanticTransitionError::GenerationExhausted)?,
            &self.training_domain,
        )
    }

    pub(crate) fn prepare_rejected_row<B: AsRef<[u8]>>(
        &self,
        row: &SemanticTrainingViewRow<B>,
    ) -> Result<TrainingViewRowDescriptor, SemanticTransitionError> {
        if row.basis != SemanticTrainingViewBasis::Episode
            || row.bytes.as_ref().len() != self.row_bytes
        {
            return Err(input_error(
                "rejected replay outcome differs from its original episode geometry",
            ));
        }
        let mut descriptor = validate_row(0, row, 0, &self.training_domain)?;
        descriptor.ordinal = u64::MAX;
        Ok(descriptor)
    }
    #[cfg(feature = "semantic-policy")]
    pub(crate) fn training_domain_identity(&self) -> Identity256 {
        self.training_domain.identity()
    }

    pub(crate) fn selection_bytes(&self) -> Result<usize, SemanticTransitionError> {
        let roster_bytes = self
            .row_count
            .checked_mul(size_of::<SemanticTrainingRosterRow>())
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let port_bytes = self
            .capacity
            .checked_mul(self.row_count)
            .and_then(|cells| cells.checked_mul(TRAINING_VIEW_ROW_BYTES))
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let bytes = size_of::<SemanticTrainingViewSelection>()
            .checked_add(roster_bytes)
            .and_then(|bytes| bytes.checked_add(port_bytes))
            .and_then(|bytes| bytes.checked_add(size_of::<SemanticTrainingObjectiveRecord>()))
            .and_then(|bytes| {
                self.groups
                    .len()
                    .checked_mul(size_of::<SemanticTrainingObjectiveGroupRecord>())
                    .and_then(|group_bytes| bytes.checked_add(group_bytes))
            })
            .and_then(|bytes| {
                self.group_members
                    .len()
                    .checked_mul(size_of::<u64>())
                    .and_then(|member_bytes| bytes.checked_add(member_bytes))
            })
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        #[cfg(feature = "semantic-policy")]
        let bytes = bytes
            .checked_add(
                (self.actor_group_members.len() + 1)
                    .checked_mul(size_of::<f32>())
                    .ok_or(SemanticTransitionError::GenerationExhausted)?,
            )
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        Ok(bytes)
    }

    /// Reserve distinct native cells for every possible original contribution.
    /// The device producers, not this capacity, determine the actual charge.
    #[cfg(feature = "semantic-policy")]
    pub(crate) fn policy_work_capacity(
        &self,
        proposal_capacity: usize,
    ) -> Result<usize, SemanticTransitionError> {
        self.row_count
            .checked_mul(3)
            .and_then(|cells| {
                proposal_capacity
                    .checked_mul(2)
                    .and_then(|proposals| cells.checked_add(proposals))
            })
            .and_then(|cells| cells.checked_add(2))
            .ok_or(SemanticTransitionError::GenerationExhausted)
    }

    pub(crate) fn allocate_selection_reserved(
        self: &Arc<Self>,
        reservation: &mut crate::memory::GpuMemoryReservation,
        origin_candidates: Option<Arc<TrackedCudaSlice<SemanticTrainingViewOriginRecord>>>,
    ) -> Result<SemanticSelectedTrainingView, SemanticTransitionError> {
        self.require_authenticated_appends()?;
        let storage = SelectedTrainingViewStorage {
            selection: reservation
                .alloc::<SemanticTrainingViewSelection>(1)
                .map_err(|error| runtime_error("training-view selection allocation", error))?,
            roster_rows: reservation
                .alloc::<SemanticTrainingRosterRow>(self.row_count)
                .map_err(|error| runtime_error("training-view roster allocation", error))?,
            objective: reservation
                .alloc::<SemanticTrainingObjectiveRecord>(1)
                .map_err(|error| runtime_error("selected training objective allocation", error))?,
            groups: reservation
                .alloc::<SemanticTrainingObjectiveGroupRecord>(self.groups.len())
                .map_err(|error| runtime_error("selected training group allocation", error))?,
            group_members: reservation
                .alloc::<u64>(self.group_members.len())
                .map_err(|error| runtime_error("selected training member allocation", error))?,
            token_ids: allocate_port(reservation, self.row_count, self.capacity)?,
            mask_labels: allocate_port(reservation, self.row_count, self.capacity)?,
            mask_weights: allocate_port(reservation, self.row_count, self.capacity)?,
            ar_labels: allocate_port(reservation, self.row_count, self.capacity)?,
            retention_labels: allocate_port(reservation, self.row_count, self.capacity)?,
            branch_labels: allocate_port(reservation, self.row_count, self.capacity)?,
            branch_ids: allocate_port(reservation, self.row_count, self.capacity)?,
            source_slots: allocate_port(reservation, self.row_count, self.capacity)?,
            logical_positions: allocate_port(reservation, self.row_count, self.capacity)?,
            kinds: allocate_port(reservation, self.row_count, self.capacity)?,
            parents: allocate_port(reservation, self.row_count, self.capacity)?,
            #[cfg(feature = "semantic-policy")]
            critic_terms: reservation
                .alloc::<f32>(self.actor_group_members.len())
                .map_err(|error| runtime_error("group critic term allocation", error))?,
            #[cfg(feature = "semantic-policy")]
            critic_total: reservation
                .alloc::<f32>(1)
                .map_err(|error| runtime_error("group critic scalar allocation", error))?,
        };
        Ok(SemanticSelectedTrainingView {
            arena: Arc::clone(self),
            _origin_candidates: origin_candidates,
            storage,
            training_roster: None,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one original roster owns the task, objective and reserved geometry"
    )]
    fn prepare_original_roster<B: AsRef<[u8]>>(
        rows: Vec<SemanticTrainingViewRow<B>>,
        objective: Option<SemanticTrainingObjective>,
        training_domain: &SemanticTrainingDomain,
        task_identity: Identity256,
        task_content: SemanticTaskContentIdentity,
        canary_source: &SemanticTrainingCanarySource,
        replay_binding: &Option<SemanticReplayAppendBinding>,
    ) -> Result<PreparedOriginalTrainingRoster, SemanticTransitionError> {
        if let Some(binding) = replay_binding {
            binding.validate()?;
        }
        if objective.is_none() != rows.is_empty() || (rows.is_empty() && replay_binding.is_none()) {
            return Err(input_error(
                "unmaterialized training storage requires its original finite reservation and no objective",
            ));
        }
        let replay_capacity = match &replay_binding {
            Some(binding) => SemanticTrainingReplayCapacity {
                row_capacity: binding.row_capacity,
                raw_byte_capacity: binding.raw_byte_capacity,
                append_capacity: binding.append_capacity,
            },
            None => SemanticTrainingReplayCapacity {
                row_capacity: rows.len(),
                raw_byte_capacity: rows.iter().try_fold(0usize, |bytes, row| {
                    bytes
                        .checked_add(row.bytes.as_ref().len())
                        .ok_or(SemanticTransitionError::GenerationExhausted)
                })?,
                append_capacity: 0,
            },
        };
        training_domain.validate()?;
        let record_limit = training_domain.record_limit();
        let mut episode_count = 0u64;
        let mut anchor_count = 0u64;
        let mut content_identities = std::collections::BTreeSet::new();
        for row in &rows {
            let count = if row.basis == SemanticTrainingViewBasis::Episode {
                &mut episode_count
            } else {
                &mut anchor_count
            };
            *count = count
                .checked_add(1)
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
            if *count > record_limit || !content_identities.insert(*row.content_identity.as_bytes())
            {
                return Err(input_error(
                    "training rows exceed the original input bound or repeat content",
                ));
            }
        }
        let initial_row_count = rows.len();
        let append_slots = replay_capacity.append_capacity;
        let original_slot_boundary = replay_capacity
            .row_capacity
            .checked_sub(append_slots)
            .ok_or_else(|| {
                input_error("replay append slots exceed the original finite capacity")
            })?;
        if initial_row_count > original_slot_boundary
            || replay_capacity.row_capacity == 0
            || episode_count
                .checked_add(
                    u64::try_from(append_slots)
                        .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
                )
                .is_none_or(|count| count > record_limit)
        {
            return Err(input_error(
                "replay append capacity exceeds its original row or input domain",
            ));
        }
        let mut raw = Vec::new();
        let mut descriptors = Vec::with_capacity(rows.len());
        #[cfg(feature = "semantic-policy")]
        let mut row_bytes_identities = Vec::with_capacity(rows.len());
        let capacity = usize::try_from(training_domain.window)
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
        for (ordinal, row) in rows.into_iter().enumerate() {
            let descriptor = validate_row(ordinal, &row, raw.len(), training_domain)?;
            #[cfg(feature = "semantic-policy")]
            row_bytes_identities
                .push((row.bytes_identity, row.edit_demonstration_material_roots()?));
            raw.extend_from_slice(row.bytes.as_ref());
            descriptors.push(descriptor);
        }
        let row_bytes = TRAINING_VIEW_ROW_BYTES
            .checked_mul(capacity)
            .and_then(|bytes| bytes.checked_add(TRAINING_VIEW_HEADER_BYTES))
            .and_then(|bytes| bytes.checked_add((capacity % 2) * 4))
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let required_raw_bytes = replay_capacity
            .row_capacity
            .checked_mul(row_bytes)
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        if replay_capacity.raw_byte_capacity < required_raw_bytes
            || !replay_capacity.raw_byte_capacity.is_multiple_of(8)
            || descriptors
                .iter()
                .any(|row| row.raw_bytes != row_bytes as u64)
        {
            return Err(input_error(
                "replay byte capacity differs from its fixed original training geometry",
            ));
        }
        let materialized = objective.is_some();
        let (mut objective, mut groups, mut group_members, mut canaries, mut protected_members) =
            match objective {
                Some(objective) => validate_objective(
                    objective,
                    &descriptors,
                    &raw,
                    capacity,
                    task_identity,
                    task_content,
                    canary_source,
                    record_limit,
                    training_domain.autoregressive_coefficient_bits,
                )?,
                None => (
                    SemanticTrainingObjectiveRecord::default(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                ),
            };
        let original_groups = groups
            .iter()
            .map(|group| {
                let begin = group.member_offset as usize;
                let end = begin + group.member_count as usize;
                (group.kind, group_members[begin..end].to_vec())
            })
            .collect::<Vec<_>>();
        let protected_member_count = protected_members.len();
        #[cfg(feature = "semantic-policy")]
        let actor_group = groups
            .iter()
            .find(|group| group.kind == SemanticTrainingObjectiveGroupKind::ActorCriticCost as u64);
        #[cfg(feature = "semantic-policy")]
        let actor_group_member_count = actor_group.map_or(0, |group| group.member_count);
        #[cfg(feature = "semantic-policy")]
        let actor_group_members = if let Some(actor_group) = actor_group {
            let start = usize::try_from(actor_group.member_offset)
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
            let count = usize::try_from(actor_group.member_count)
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
            group_members[start..start + count]
                .iter()
                .map(|&ordinal| {
                    let row = &descriptors[ordinal as usize];
                    FrozenPolicyGroupMember {
                        ordinal,
                        identity: row.identity,
                        source_identity: row.source_identity,
                        bytes_identity: row_bytes_identities[ordinal as usize].0,
                        edit_demonstration_material_roots: row_bytes_identities[ordinal as usize].1,
                        content_identity: row.content_identity,
                        origin: row.origin,
                    }
                })
                .collect::<Vec<_>>()
                .into_boxed_slice()
        } else {
            Box::new([])
        };
        #[cfg(feature = "semantic-policy")]
        let edit_group_members = if materialized {
            let group = groups
                .iter()
                .find(|group| group.kind == SemanticTrainingObjectiveGroupKind::Edit as u64)
                .ok_or_else(|| input_error("training objective has no supervised-edit group"))?;
            let start = usize::try_from(group.member_offset)
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
            let count = usize::try_from(group.member_count)
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
            if group_members[start..start + count]
                .iter()
                .any(|&ordinal| row_bytes_identities[ordinal as usize].1.is_none())
            {
                return Err(input_error(
                    "every supervised-edit row requires its admitted original witness byte roots",
                ));
            }
            group_members[start..start + count]
                .iter()
                .map(|&ordinal| {
                    let row = &descriptors[ordinal as usize];
                    FrozenPolicyGroupMember {
                        ordinal,
                        identity: row.identity,
                        source_identity: row.source_identity,
                        bytes_identity: row_bytes_identities[ordinal as usize].0,
                        edit_demonstration_material_roots: row_bytes_identities[ordinal as usize].1,
                        content_identity: row.content_identity,
                        origin: row.origin,
                    }
                })
                .collect::<Vec<_>>()
                .into_boxed_slice()
        } else {
            Box::new([])
        };
        if materialized {
            let mut objective_hash = Sha256::new();
            objective_hash.update(b"xlog.semantic.training-replay-capacity.v2\0");
            for word in objective.identity {
                objective_hash.update(word.to_le_bytes());
            }
            objective_hash.update((replay_capacity.row_capacity as u64).to_le_bytes());
            objective_hash.update((replay_capacity.raw_byte_capacity as u64).to_le_bytes());
            objective_hash.update((replay_capacity.append_capacity as u64).to_le_bytes());
            objective.identity =
                identity_words(Identity256::from_bytes(objective_hash.finalize().into()));
        }
        let mut prefix_hash = Sha256::new();
        prefix_hash.update(b"xlog.semantic.original-training-roster.v1\0");
        prefix_hash.update((initial_row_count as u64).to_le_bytes());
        prefix_hash.update(training_domain.identity().as_bytes());
        for word in objective.identity {
            prefix_hash.update(word.to_le_bytes());
        }
        prefix_hash.update(&raw);
        let prefix_identity = if materialized {
            Identity256::from_bytes(prefix_hash.finalize().into())
        } else {
            Identity256::default()
        };
        let member_capacity = replay_capacity
            .row_capacity
            .checked_mul(8)
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let protected_capacity = canary_source
            .statements
            .len()
            .checked_mul(7)
            .and_then(|words| words.checked_add(13))
            .and_then(|words| words.checked_add(capacity))
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        if group_members.len() > member_capacity || protected_members.len() > protected_capacity {
            return Err(input_error(
                "original objective exceeds its cold finite metadata capacity",
            ));
        }
        group_members.resize(member_capacity, 0);
        groups.resize(8, SemanticTrainingObjectiveGroupRecord::default());
        canaries.resize(5, SemanticTrainingCanaryRecord::default());
        let canary_rows = std::array::from_fn(|index| canaries[index].row_ordinal);
        protected_members.resize(protected_capacity, 0);
        descriptors.resize(
            replay_capacity.row_capacity,
            TrainingViewRowDescriptor::default(),
        );
        raw.resize(replay_capacity.raw_byte_capacity, 0);

        Ok(PreparedOriginalTrainingRoster {
            material_reservation: None,
            descriptors,
            raw,
            objective,
            groups,
            group_members,
            original_groups,
            canaries,
            canary_rows,
            protected_members,
            #[cfg(feature = "semantic-policy")]
            actor_group_member_count,
            #[cfg(feature = "semantic-policy")]
            actor_group_members,
            #[cfg(feature = "semantic-policy")]
            edit_group_members,
            initial_row_count,
            original_slot_boundary,
            row_bytes,
            capacity,
            row_capacity: replay_capacity.row_capacity,
            materialized,
            protected_member_count,
            prefix_identity,
        })
    }

    pub(crate) fn allocate(
        provider: &Arc<CudaKernelProvider>,
        domain: &ResidentExecutionDomain,
        rows: Vec<SemanticTrainingViewRow>,
        objective: Option<SemanticTrainingObjective>,
        training_domain: &SemanticTrainingDomain,
        task_identity: Identity256,
        task_content: SemanticTaskContentIdentity,
        canary_source: &SemanticTrainingCanarySource,
        replay_binding: Option<SemanticReplayAppendBinding>,
    ) -> Result<Arc<Self>, SemanticTransitionError> {
        Self::allocate_rows(
            provider,
            domain,
            rows,
            objective,
            training_domain,
            task_identity,
            task_content,
            canary_source,
            replay_binding,
            None,
            &mut false,
            #[cfg(feature = "semantic-policy")]
            None,
        )
    }

    pub(crate) fn allocate_rows<B: AsRef<[u8]>>(
        provider: &Arc<CudaKernelProvider>,
        domain: &ResidentExecutionDomain,
        rows: Vec<SemanticTrainingViewRow<B>>,
        objective: Option<SemanticTrainingObjective>,
        training_domain: &SemanticTrainingDomain,
        task_identity: Identity256,
        task_content: SemanticTaskContentIdentity,
        canary_source: &SemanticTrainingCanarySource,
        replay_binding: Option<SemanticReplayAppendBinding>,
        material_reservation: Option<
            Arc<crate::semantic_transition::SemanticReplayMaterialReservation>,
        >,
        poisoned: &mut bool,
        #[cfg(feature = "semantic-policy")] dma_allowance: Option<
            &Arc<std::sync::Mutex<crate::semantic_transition::ColdNativeAllowance>>,
        >,
    ) -> Result<Arc<Self>, SemanticTransitionError> {
        validate_execution_domain(provider, domain)
            .map_err(|error| runtime_error("training-view domain validation", error))?;
        let mut prepared = Self::prepare_original_roster(
            rows,
            objective,
            training_domain,
            task_identity,
            task_content,
            canary_source,
            &replay_binding,
        )?;
        prepared.material_reservation = material_reservation;
        let select = provider
            .device()
            .inner()
            .get_func(MODULE, SELECT_KERNEL)
            .ok_or_else(|| runtime_error("training-view kernel lookup", "selector unavailable"))?;
        let gather = provider
            .device()
            .inner()
            .get_func(MODULE, GATHER_KERNEL)
            .ok_or_else(|| runtime_error("training-view kernel lookup", "gather unavailable"))?;
        let PreparedOriginalTrainingRoster {
            material_reservation,
            descriptors,
            raw,
            objective,
            groups,
            group_members,
            original_groups,
            canaries,
            canary_rows,
            protected_members,
            #[cfg(feature = "semantic-policy")]
            actor_group_member_count,
            #[cfg(feature = "semantic-policy")]
            actor_group_members,
            #[cfg(feature = "semantic-policy")]
            edit_group_members,
            initial_row_count,
            original_slot_boundary,
            row_bytes,
            capacity,
            row_capacity,
            materialized,
            protected_member_count,
            prefix_identity,
        } = prepared;
        let bytes = descriptors
            .len()
            .checked_mul(size_of::<TrainingViewRowDescriptor>())
            .and_then(|bytes| bytes.checked_add(raw.len()))
            .and_then(|bytes| bytes.checked_add(size_of::<SemanticTrainingObjectiveRecord>()))
            .and_then(|bytes| {
                groups
                    .len()
                    .checked_mul(size_of::<SemanticTrainingObjectiveGroupRecord>())
                    .and_then(|group_bytes| bytes.checked_add(group_bytes))
            })
            .and_then(|bytes| {
                group_members
                    .len()
                    .checked_mul(size_of::<u64>())
                    .and_then(|member_bytes| bytes.checked_add(member_bytes))
            })
            .and_then(|bytes| {
                canaries
                    .len()
                    .checked_mul(size_of::<SemanticTrainingCanaryRecord>())
                    .and_then(|canary_bytes| bytes.checked_add(canary_bytes))
            });
        #[cfg(feature = "semantic-policy")]
        let bytes = bytes.and_then(|bytes| {
            protected_members
                .len()
                .checked_mul(size_of::<u64>())
                .and_then(|member_bytes| bytes.checked_add(member_bytes))
        });
        let bytes = bytes.ok_or(SemanticTransitionError::GenerationExhausted)?;
        let mut reservation = provider
            .memory()
            .reserve_bytes(
                u64::try_from(bytes).map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            )
            .map_err(|error| runtime_error("training-view reservation", error))?;
        let device_descriptors = reservation
            .alloc::<TrainingViewRowDescriptor>(descriptors.len())
            .map_err(|error| runtime_error("training-view descriptor allocation", error))?;
        let device_raw = reservation
            .alloc::<u8>(raw.len())
            .map_err(|error| runtime_error("training-view byte allocation", error))?;
        let device_objective = reservation
            .alloc::<SemanticTrainingObjectiveRecord>(1)
            .map_err(|error| runtime_error("training objective allocation", error))?;
        let device_groups = reservation
            .alloc::<SemanticTrainingObjectiveGroupRecord>(groups.len())
            .map_err(|error| runtime_error("training objective group allocation", error))?;
        let device_group_members = reservation
            .alloc::<u64>(group_members.len())
            .map_err(|error| runtime_error("training objective member allocation", error))?;
        let device_canaries = reservation
            .alloc::<SemanticTrainingCanaryRecord>(canaries.len())
            .map_err(|error| runtime_error("training canary allocation", error))?;
        #[cfg(feature = "semantic-policy")]
        let device_protected_members = reservation
            .alloc::<u64>(protected_members.len())
            .map_err(|error| runtime_error("protected retention member allocation", error))?;
        if reservation.remaining_bytes() != 0 {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        // Each original retained write owns its actual destination and this
        // same roster receipt before driver entry. Completed staging retires;
        // unknown completion keeps the original pinned owner, not a retry.
        macro_rules! upload {
            ($values:expr, $destination:expr) => {
                upload_original_training_port(
                    provider,
                    domain,
                    $values,
                    $destination,
                    material_reservation.as_ref(),
                    poisoned,
                    #[cfg(feature = "semantic-policy")]
                    dma_allowance,
                )?
            };
        }
        upload!(&descriptors, device_descriptors.view());
        upload!(&raw, device_raw.view());
        upload!(&[objective], device_objective.view());
        upload!(&groups, device_groups.view());
        upload!(&group_members, device_group_members.view());
        upload!(&canaries, device_canaries.view());
        #[cfg(feature = "semantic-policy")]
        upload!(&protected_members, device_protected_members.view());
        Ok(Arc::new(Self {
            material_reservation,
            training_domain: training_domain.clone(),
            provider: Arc::clone(provider),
            domain: domain.clone(),
            select,
            gather,
            descriptors: device_descriptors,
            raw: device_raw,
            objective: device_objective,
            groups: device_groups,
            group_members: device_group_members,
            original_groups,
            append_roster: Mutex::new(PublishedTrainingAppendRoster {
                rows: Vec::with_capacity(row_capacity - original_slot_boundary),
                ..PublishedTrainingAppendRoster::default()
            }),
            canaries: device_canaries,
            canary_rows,
            #[cfg(feature = "semantic-policy")]
            protected_members: device_protected_members,
            #[cfg(feature = "semantic-policy")]
            actor_group_member_count,
            #[cfg(feature = "semantic-policy")]
            actor_group_members,
            #[cfg(feature = "semantic-policy")]
            edit_group_members,
            row_count: row_capacity,
            initial_row_count,
            original_slot_boundary,
            materialized,
            protected_member_count,
            prefix_identity,
            #[cfg(feature = "semantic-policy")]
            original_sources: descriptors[..initial_row_count]
                .iter()
                .map(|row| (row.raw_offset, row.raw_bytes))
                .collect(),
            row_bytes,
            publication: None,
            replay_capacity: replay_binding,
            appends_authenticated: AtomicBool::new(true),
            capacity,
        }))
    }

    pub(crate) fn enqueue_selection(
        self: &Arc<Self>,
        selected_view: DeviceMemoryView<u8>,
        cursor: u64,
        training_rng: [u64; 4],
        origin_candidates: Option<Arc<TrackedCudaSlice<SemanticTrainingViewOriginRecord>>>,
        cold_work: Option<&DeviceMemoryView<u64>>,
    ) -> Result<SemanticSelectedTrainingView, SemanticTransitionError> {
        let selected = self.prepare_selection(origin_candidates)?;
        selected.enqueue(selected_view, cursor, training_rng, None, cold_work)?;
        Ok(selected)
    }

    pub(crate) fn prepare_selection(
        self: &Arc<Self>,
        origin_candidates: Option<Arc<TrackedCudaSlice<SemanticTrainingViewOriginRecord>>>,
    ) -> Result<SemanticSelectedTrainingView, SemanticTransitionError> {
        let output_bytes = self.selection_bytes()?;
        let mut reservation = self
            .provider
            .memory()
            .reserve_bytes(
                u64::try_from(output_bytes)
                    .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            )
            .map_err(|error| runtime_error("selected training-view reservation", error))?;
        let selected = self.allocate_selection_reserved(&mut reservation, origin_candidates)?;
        if reservation.remaining_bytes() != 0 {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        Ok(selected)
    }
}

fn upload_original_training_port<T: DeviceRepr + Copy + Send + Sync + 'static>(
    provider: &CudaKernelProvider,
    domain: &ResidentExecutionDomain,
    values: &[T],
    destination: DeviceMemoryView<T>,
    material_reservation: Option<
        &Arc<crate::semantic_transition::SemanticReplayMaterialReservation>,
    >,
    poisoned: &mut bool,
    #[cfg(feature = "semantic-policy")] dma_allowance: Option<
        &Arc<std::sync::Mutex<crate::semantic_transition::ColdNativeAllowance>>,
    >,
) -> Result<(), SemanticTransitionError> {
    let stream = domain.execution_stream();
    let mut write =
        crate::semantic_transition::state_restoration::OriginalDeviceWrite::new_with_owner(
            stream,
            values,
            destination,
            true,
            material_reservation.cloned(),
        )?;
    #[cfg(feature = "semantic-policy")]
    let result = write.resolve_with_dma(domain, stream, provider, poisoned, true, dma_allowance);
    #[cfg(not(feature = "semantic-policy"))]
    let result = write.resolve(domain, stream, provider, poisoned, true);
    result
}

fn allocate_port<T: DeviceRepr>(
    reservation: &mut crate::memory::GpuMemoryReservation,
    row_count: usize,
    capacity: usize,
) -> Result<TrackedCudaSlice<T>, SemanticTransitionError> {
    reservation
        .alloc::<T>(
            row_count
                .checked_mul(capacity)
                .ok_or(SemanticTransitionError::GenerationExhausted)?,
        )
        .map_err(|error| runtime_error("selected training-view port allocation", error))
}

#[expect(
    clippy::too_many_arguments,
    reason = "objective admission checks task, truth and original input bound"
)]
fn validate_objective(
    objective: SemanticTrainingObjective,
    rows: &[TrainingViewRowDescriptor],
    raw: &[u8],
    capacity: usize,
    task_identity: Identity256,
    _task_content: SemanticTaskContentIdentity,
    canary_source: &SemanticTrainingCanarySource,
    record_limit: u64,
    autoregressive_coefficient_bits: u32,
) -> Result<ValidatedTrainingObjective, SemanticTransitionError> {
    if objective.groups.len() != 8 || objective.canaries.len() != 5 {
        return Err(input_error(
            "training objective requires all eight reduction groups and five canaries",
        ));
    }
    if !objective.evaluator_min.is_finite()
        || !objective.evaluator_max.is_finite()
        || objective.evaluator_min > objective.evaluator_max
        || objective
            .coefficients
            .iter()
            .enumerate()
            .any(|(index, value)| {
                !value.is_finite()
                    || if index == 1 {
                        value.to_bits() != autoregressive_coefficient_bits
                    } else {
                        *value <= 0.0
                    }
            })
        || objective.cost_unit == Identity256::default()
        || objective.cost_cap == 0
        || task_identity == Identity256::default()
        || objective
            .truth_tokens
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != objective.truth_tokens.len()
    {
        return Err(input_error(
            "training objective has invalid evaluator, coefficient or cost bounds",
        ));
    }
    let expected_query = identity_words(canary_source.content.query);
    let expected_theory_program = identity_words(canary_source.content.theory_program);
    let expected_result = identity_words(canary_source.content.result);
    for row in rows {
        let symbolic = row.basis == SemanticTrainingViewBasis::CorpusSymbolicAnchor as u64;
        let bound = row.task_query_identity == expected_query
            && row.task_theory_program_identity == expected_theory_program
            && row.task_result_identity == expected_result;
        let absent = row.task_query_identity == [0; 4]
            && row.task_theory_program_identity == [0; 4]
            && row.task_result_identity == [0; 4];
        if (symbolic && !bound) || (!symbolic && !absent) {
            return Err(input_error(
                "symbolic training view differs from the native query, theory/program or result binding",
            ));
        }
    }
    let mut seen_groups = [false; 8];
    let mut referenced_rows = vec![false; rows.len()];
    let mut groups = Vec::with_capacity(objective.groups.len());
    let mut group_members = Vec::new();
    for group in &objective.groups {
        let index = group.kind as usize - 1;
        if seen_groups[index]
            || group.row_ordinals.is_empty()
            || group.denominator > record_limit
            || group.denominator
                != u64::try_from(group.row_ordinals.len())
                    .map_err(|_| SemanticTransitionError::GenerationExhausted)?
        {
            return Err(input_error(
                "training objective groups must be unique, nonempty and use their exact member count as denominator",
            ));
        }
        seen_groups[index] = true;
        let member_offset = group_members.len();
        let mut previous = None;
        for &ordinal in &group.row_ordinals {
            let row_ordinal = usize::try_from(ordinal)
                .map_err(|_| input_error("training objective row exceeds host address space"))?;
            let row = rows
                .get(row_ordinal)
                .ok_or_else(|| input_error("training objective names an unknown replay row"))?;
            if previous.is_some_and(|value| value >= ordinal) {
                return Err(input_error(
                    "training objective row ordinals must be strictly increasing",
                ));
            }
            let policy_group = group.kind == SemanticTrainingObjectiveGroupKind::ActorCriticCost;
            let expected_anchor = match group.kind {
                SemanticTrainingObjectiveGroupKind::RetentionLanguage => {
                    Some(SemanticTrainingViewBasis::CorpusLanguageAnchor)
                }
                SemanticTrainingObjectiveGroupKind::RetentionSymbolic => {
                    Some(SemanticTrainingViewBasis::CorpusSymbolicAnchor)
                }
                _ => None,
            };
            if expected_anchor.map_or(
                row.basis != SemanticTrainingViewBasis::Episode as u64,
                |basis| row.basis != basis as u64,
            ) || (policy_group
                && (row.basis != SemanticTrainingViewBasis::Episode as u64
                    || row.origin.transition != PROPOSAL_TRANSITION))
            {
                return Err(input_error(
                    "training objective group refers to an incompatible replay basis",
                ));
            }
            referenced_rows[row_ordinal] = true;
            group_members.push(ordinal);
            previous = Some(ordinal);
        }
        groups.push(SemanticTrainingObjectiveGroupRecord {
            kind: group.kind as u64,
            denominator: group.denominator,
            member_offset: u64::try_from(member_offset)
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            member_count: u64::try_from(group.row_ordinals.len())
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
        });
    }
    if seen_groups.iter().any(|seen| !seen) || referenced_rows.iter().any(|seen| !seen) {
        return Err(input_error(
            "training objective must cover every mandatory group and replay row",
        ));
    }
    if objective.coefficients.map(f32::to_bits)
        != frozen_training_coefficients(
            objective.evaluator_min,
            objective.evaluator_max,
            autoregressive_coefficient_bits,
        )
        .map(f32::to_bits)
    {
        return Err(input_error(
            "training coefficients differ from the frozen primary and evaluator-scaled law",
        ));
    }
    let mut seen_canaries = [false; 5];
    let mut canaries = Vec::with_capacity(objective.canaries.len());
    let mut protected_members = canary_source.projection_words();
    for canary in &objective.canaries {
        let index = canary.kind as usize - 1;
        let row = usize::try_from(canary.row_ordinal)
            .ok()
            .and_then(|ordinal| rows.get(ordinal));
        let obligation_kind = matches!(
            canary.kind,
            SemanticTrainingCanaryKind::SymbolicUtility | SemanticTrainingCanaryKind::GoalChain
        );
        let positions_valid = if obligation_kind {
            row.is_some_and(|row| {
                row.basis == SemanticTrainingViewBasis::CorpusSymbolicAnchor as u64
                    && !canary_source.statements.is_empty()
                    && canary.obligation_positions.len() == canary_source.statements.len()
                    && canary
                        .obligation_positions
                        .windows(2)
                        .all(|pair| pair[0] < pair[1])
                    && canary
                        .obligation_positions
                        .iter()
                        .all(|position| *position < row.window)
                    && canary
                        .obligation_positions
                        .iter()
                        .zip(&canary_source.statements)
                        .all(|(position, (_, truth))| {
                            position
                                .checked_add(1)
                                .filter(|target| {
                                    *target >= row.answer_start
                                        && *target < row.window
                                        && *target < row.source_length
                                })
                                .and_then(|target| {
                                    usize::try_from(row.raw_offset).ok().and_then(|base| {
                                        usize::try_from(target).ok().and_then(|target| {
                                            base.checked_add(TRAINING_VIEW_HEADER_BYTES).and_then(
                                                |offset| {
                                                    target
                                                        .checked_mul(size_of::<i64>())
                                                        .and_then(|bytes| offset.checked_add(bytes))
                                                },
                                            )
                                        })
                                    })
                                })
                                .and_then(|offset| {
                                    offset
                                        .checked_add(size_of::<i64>())
                                        .and_then(|end| raw.get(offset..end))
                                })
                                .map(|bytes| {
                                    u64::from_le_bytes(
                                        bytes.try_into().expect("bounded truth token"),
                                    ) == objective.truth_tokens[*truth as usize]
                                })
                                .unwrap_or(false)
                        })
            })
        } else {
            canary.obligation_positions.is_empty()
        };
        let protected_valid = if canary.kind == SemanticTrainingCanaryKind::RetainedBehavior {
            canary
                .protected_positions
                .windows(2)
                .all(|pair| pair[0] < pair[1])
                && row.is_some_and(|row| {
                    canary
                        .protected_positions
                        .iter()
                        .all(|position| *position < row.window)
                })
        } else {
            canary.protected_positions.is_empty()
        };
        if index != canaries.len()
            || seen_canaries[index]
            || !canary.lower_bound.is_finite()
            || !canary.upper_bound.is_finite()
            || canary.lower_bound > canary.upper_bound
            || canary.memory_limit == 0
            || canary.work_limit == 0
            || row.is_none()
            || !positions_valid
            || !protected_valid
            || (canary.kind == SemanticTrainingCanaryKind::GoalChain
                && (canary.lower_bound.to_bits() != 0.0f64.to_bits()
                    || canary.upper_bound.to_bits() != 0.0f64.to_bits()))
        {
            return Err(input_error(
                "training canaries require canonical kind order, valid rows, bounds and resource ceilings",
            ));
        }
        seen_canaries[index] = true;
        let row = row.expect("checked canary row");
        let identity = canary_identity(&objective, canary, row, task_identity);
        let obligation_member_offset = protected_members.len();
        protected_members.extend_from_slice(&canary.obligation_positions);
        let protected_member_offset = protected_members.len();
        protected_members.extend_from_slice(&canary.protected_positions);
        canaries.push(SemanticTrainingCanaryRecord {
            evaluator_abi: SEMANTIC_TRAINING_CANARY_EVALUATOR_ABI,
            kind: canary.kind as u64,
            row_ordinal: canary.row_ordinal,
            lower_bound_bits: canary.lower_bound.to_bits(),
            upper_bound_bits: canary.upper_bound.to_bits(),
            memory_limit: canary.memory_limit,
            work_limit: canary.work_limit,
            obligation_member_offset: u64::try_from(obligation_member_offset)
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            obligation_member_count: u64::try_from(canary.obligation_positions.len())
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            protected_member_offset: u64::try_from(protected_member_offset)
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            protected_member_count: u64::try_from(canary.protected_positions.len())
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            row_identity: row.identity,
            row_content_identity: row.content_identity,
            task_identity: identity_words(task_identity),
            identity: identity_words(identity),
        });
    }
    if seen_canaries.iter().any(|seen| !seen) {
        return Err(input_error("training objective is incomplete"));
    }
    let identity = objective_identity(&objective, rows, task_identity, &canaries, canary_source);
    Ok((
        SemanticTrainingObjectiveRecord {
            evaluator_abi: SEMANTIC_TRAINING_CANARY_EVALUATOR_ABI,
            identity: identity_words(identity),
            task_identity: identity_words(task_identity),
            row_count: u64::try_from(rows.len())
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            capacity: u64::try_from(capacity)
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            group_count: u64::try_from(groups.len())
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            group_member_count: u64::try_from(group_members.len())
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            canary_count: u64::try_from(canaries.len())
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            protected_member_count: u64::try_from(protected_members.len())
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            evaluator_min_bits: objective.evaluator_min.to_bits(),
            evaluator_max_bits: objective.evaluator_max.to_bits(),
            coefficient_bits: objective
                .coefficients
                .map(|value| u64::from(value.to_bits())),
            cost_unit: identity_words(objective.cost_unit),
            cost_cap: objective.cost_cap,
            truth_tokens: objective.truth_tokens,
            canary_source_offset: 0,
            canary_source_words: u64::try_from(canary_source.projection_words().len())
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
        },
        groups,
        group_members,
        canaries,
        protected_members,
    ))
}

fn objective_identity(
    objective: &SemanticTrainingObjective,
    rows: &[TrainingViewRowDescriptor],
    task_identity: Identity256,
    canaries: &[SemanticTrainingCanaryRecord],
    canary_source: &SemanticTrainingCanarySource,
) -> Identity256 {
    let mut hasher = Sha256::new();
    hasher.update(b"xlog.semantic.training-objective.v3\0");
    hasher.update(SEMANTIC_TRAINING_CANARY_EVALUATOR_ABI.to_le_bytes());
    hasher.update(task_identity.as_bytes());
    for word in canary_source.projection_words() {
        hasher.update(word.to_le_bytes());
    }
    hasher.update(objective.evaluator_min.to_bits().to_le_bytes());
    hasher.update(objective.evaluator_max.to_bits().to_le_bytes());
    for coefficient in objective.coefficients {
        hasher.update(coefficient.to_bits().to_le_bytes());
    }
    hasher.update(objective.cost_unit.as_bytes());
    hasher.update(objective.cost_cap.to_le_bytes());
    for token in objective.truth_tokens {
        hasher.update(token.to_le_bytes());
    }
    hasher.update(
        u64::try_from(objective.groups.len())
            .expect("validated training objective group count")
            .to_le_bytes(),
    );
    for group in &objective.groups {
        hasher.update((group.kind as u64).to_le_bytes());
        hasher.update(group.denominator.to_le_bytes());
        hasher.update(
            u64::try_from(group.row_ordinals.len())
                .expect("validated training objective group extent")
                .to_le_bytes(),
        );
        for ordinal in &group.row_ordinals {
            hasher.update(ordinal.to_le_bytes());
            let row = &rows[*ordinal as usize];
            for word in row.identity {
                hasher.update(word.to_le_bytes());
            }
            for word in row.content_identity {
                hasher.update(word.to_le_bytes());
            }
        }
    }
    hasher.update(
        u64::try_from(objective.canaries.len())
            .expect("validated training canary count")
            .to_le_bytes(),
    );
    for canary in canaries {
        for word in canary.identity {
            hasher.update(word.to_le_bytes());
        }
    }
    Identity256::from_bytes(hasher.finalize().into())
}

fn canary_identity(
    objective: &SemanticTrainingObjective,
    canary: &SemanticTrainingCanary,
    row: &TrainingViewRowDescriptor,
    task_identity: Identity256,
) -> Identity256 {
    let mut hasher = Sha256::new();
    hasher.update(b"xlog.semantic.training-canary.v3\0");
    hasher.update(SEMANTIC_TRAINING_CANARY_EVALUATOR_ABI.to_le_bytes());
    hasher.update((canary.kind as u64).to_le_bytes());
    hasher.update(canary.row_ordinal.to_le_bytes());
    hasher.update(canary.lower_bound.to_bits().to_le_bytes());
    hasher.update(canary.upper_bound.to_bits().to_le_bytes());
    hasher.update(canary.memory_limit.to_le_bytes());
    hasher.update(canary.work_limit.to_le_bytes());
    hasher.update((canary.obligation_positions.len() as u64).to_le_bytes());
    for position in &canary.obligation_positions {
        hasher.update(position.to_le_bytes());
    }
    hasher.update(
        u64::try_from(canary.protected_positions.len())
            .expect("validated protected retention member count")
            .to_le_bytes(),
    );
    for position in &canary.protected_positions {
        hasher.update(position.to_le_bytes());
    }
    for word in row.identity {
        hasher.update(word.to_le_bytes());
    }
    for word in row.content_identity {
        hasher.update(word.to_le_bytes());
    }
    hasher.update(task_identity.as_bytes());
    for token in objective.truth_tokens {
        hasher.update(token.to_le_bytes());
    }
    Identity256::from_bytes(hasher.finalize().into())
}

/// Check the original v4 byte layout before either cold admission or device allocation.
pub fn validate_training_view_layout(
    bytes: &[u8],
) -> Result<SemanticTrainingViewLayout, SemanticTransitionError> {
    let mut schema = [0u8; 32];
    let tag = b"dlm-new/training-view/v4";
    schema[..tag.len()].copy_from_slice(tag);
    if bytes.len() < TRAINING_VIEW_HEADER_BYTES || bytes[..32] != schema {
        return Err(input_error("training-view row has another schema"));
    }
    let word = |offset: usize| {
        u64::from_le_bytes(
            bytes[offset..offset + 8]
                .try_into()
                .expect("bounded training-view header"),
        )
    };
    let window = usize::try_from(word(96))
        .map_err(|_| input_error("training-view window exceeds host address space"))?;
    let expected = window
        .checked_mul(TRAINING_VIEW_ROW_BYTES)
        .and_then(|length| length.checked_add(TRAINING_VIEW_HEADER_BYTES + (window % 2) * 4));
    if window == 0
        || word(104) == 0
        || word(112) == 0
        || word(104) > word(96)
        || word(120) > word(104)
        || word(128) == 0
        || word(128) > word(104)
        || expected != Some(bytes.len())
    {
        return Err(input_error(
            "training-view row has invalid extent or geometry",
        ));
    }
    let branch_words = std::array::from_fn(|index| word(136 + index * 8));
    let shared_context_end = branch_words[0];
    if shared_context_end == 0 {
        if branch_words[1..].iter().any(|&value| value != 0) {
            return Err(input_error(
                "training-view row has incomplete branch geometry",
            ));
        }
    } else {
        let mut next_begin = word(104)
            .checked_mul(2)
            .ok_or_else(|| input_error("training-view branch extent exceeds address space"))?;
        if shared_context_end > word(128) || next_begin > word(96) {
            return Err(input_error("training-view row has invalid branch geometry"));
        }
        for branch in 0..3 {
            let offset = 1 + branch * 5;
            let [tail_begin, tail_end, answer_begin, answer_end, answer_start] = branch_words
                [offset..offset + 5]
                .try_into()
                .expect("bounded branch words");
            if tail_begin != next_begin
                || tail_end <= tail_begin
                || answer_begin != tail_end
                || answer_end <= answer_begin
                || answer_end > word(96)
                || shared_context_end.checked_add(tail_end - tail_begin) != Some(answer_start)
                || answer_start
                    .checked_add(answer_end - answer_begin)
                    .is_none_or(|end| end > word(96))
            {
                return Err(input_error("training-view row has invalid branch geometry"));
            }
            next_begin = answer_end;
        }
    }
    let padding = TRAINING_VIEW_HEADER_BYTES + window * 20;
    if bytes[padding..padding + (window % 2) * 4]
        .iter()
        .any(|&byte| byte != 0)
    {
        return Err(input_error(
            "training-view row has noncanonical alignment padding",
        ));
    }
    Ok(SemanticTrainingViewLayout {
        window,
        source_length: word(104),
        block_size: word(112),
        prefix_extent: word(120),
        answer_start: word(128),
        branch_words,
    })
}

fn validate_row<B: AsRef<[u8]>>(
    ordinal: usize,
    row: &SemanticTrainingViewRow<B>,
    raw_offset: usize,
    training_domain: &SemanticTrainingDomain,
) -> Result<TrainingViewRowDescriptor, SemanticTransitionError> {
    let bytes = row.bytes.as_ref();
    let layout = validate_training_view_layout(bytes)?;
    if layout.window as u64 != training_domain.window
        || layout.block_size != training_domain.block_size
        || layout
            .source_length
            .checked_mul(2)
            .is_none_or(|extent| extent > training_domain.window)
        || row.mask_policy != training_domain.mask_policy
        || row.training_seed != training_domain.training_seed
        || row.mask_weighting != training_domain.mask_weighting
        || row.clean_conditioning != training_domain.clean_conditioning
        || training_domain
            .manifests
            .binary_search_by(|manifest| {
                manifest
                    .identity
                    .as_bytes()
                    .cmp(row.data_manifest.as_bytes())
            })
            .is_err()
    {
        return Err(input_error(
            "training view lies outside its original manifest or loader domain",
        ));
    }
    let source_slots_offset =
        TRAINING_VIEW_HEADER_BYTES + layout.window * 52 + (layout.window % 2) * 4;
    let kinds_offset = TRAINING_VIEW_HEADER_BYTES + layout.window * 68 + (layout.window % 2) * 4;
    for slot in 0..layout.window {
        let source_slot = i64::from_le_bytes(
            bytes[source_slots_offset + slot * 8..source_slots_offset + slot * 8 + 8]
                .try_into()
                .unwrap(),
        );
        let token_slot = usize::try_from(source_slot)
            .ok()
            .filter(|&index| index < layout.window)
            .ok_or_else(|| input_error("training view has an out-of-range source slot"))?;
        let token_offset = TRAINING_VIEW_HEADER_BYTES + token_slot * 8;
        let kind_offset = kinds_offset + slot * 8;
        let token = i64::from_le_bytes(bytes[token_offset..token_offset + 8].try_into().unwrap());
        let kind = i64::from_le_bytes(bytes[kind_offset..kind_offset + 8].try_into().unwrap());
        if row.mask_weighting == SemanticMaskWeightingLaw::Uniform {
            let label_offset = TRAINING_VIEW_HEADER_BYTES + layout.window * 8 + slot * 8;
            let weight_offset = TRAINING_VIEW_HEADER_BYTES + layout.window * 16 + slot * 4;
            let label =
                i64::from_le_bytes(bytes[label_offset..label_offset + 8].try_into().unwrap());
            let weight_bits =
                u32::from_le_bytes(bytes[weight_offset..weight_offset + 4].try_into().unwrap());
            if label != -100 && weight_bits != 1.0f32.to_bits() {
                return Err(input_error(
                    "uniform MASK supervision requires its exact unit coefficient",
                ));
            }
        }
        if (kind == 0 && u64::try_from(token).ok() != Some(training_domain.pad_id))
            || (kind == 2 && u64::try_from(token).ok() != Some(training_domain.mask_id))
        {
            return Err(input_error(
                "training view changed the original padding or mask token",
            ));
        }
    }
    if !raw_offset.is_multiple_of(8) {
        return Err(input_error("training-view row has invalid raw alignment"));
    }
    let identity: [u8; 32] = bytes[32..64].try_into().expect("bounded identity");
    let source_identity: [u8; 32] = bytes[64..96].try_into().expect("bounded identity");
    if matches!(row.basis, SemanticTrainingViewBasis::Episode) != row.origin.is_some() {
        return Err(input_error(
            "only an episode training view has an authentic execution origin",
        ));
    }
    if matches!(row.basis, SemanticTrainingViewBasis::CorpusSymbolicAnchor)
        != row.task_content.is_some()
    {
        return Err(input_error(
            "only a symbolic corpus training view carries a native task-content binding",
        ));
    }
    if identity != *row.identity.as_bytes()
        || Sha256::digest(bytes).as_slice() != row.bytes_identity.as_bytes()
        || source_identity == [0; 32]
        || row.content_identity == Identity256::default()
    {
        return Err(input_error(
            "training-view row differs from its logical identity, material bytes, source or replay content",
        ));
    }
    Ok(TrainingViewRowDescriptor {
        ordinal: u64::try_from(ordinal)
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
        basis: row.basis as u64,
        mask_weighting: row.mask_weighting as u64,
        clean_conditioning: row.clean_conditioning as u64,
        raw_offset: u64::try_from(raw_offset)
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
        raw_bytes: u64::try_from(bytes.len())
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
        window: u64::try_from(layout.window)
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
        source_length: layout.source_length,
        block_size: layout.block_size,
        prefix_extent: layout.prefix_extent,
        answer_start: layout.answer_start,
        identity: identity_words(Identity256::from_bytes(identity)),
        source_identity: identity_words(Identity256::from_bytes(source_identity)),
        content_identity: identity_words(row.content_identity),
        task_query_identity: row
            .task_content
            .map(|binding| identity_words(binding.query))
            .unwrap_or_default(),
        task_theory_program_identity: row
            .task_content
            .map(|binding| identity_words(binding.theory_program))
            .unwrap_or_default(),
        task_result_identity: row
            .task_content
            .map(|binding| identity_words(binding.result))
            .unwrap_or_default(),
        origin: row.origin.map(origin_record).unwrap_or_default(),
        non_actor_groups: row.non_actor_group_mask()?,
        edit_material_roots: row
            .edit_demonstration_material_roots()?
            .map(|roots| roots.map(identity_words))
            .unwrap_or_default(),
    })
}

pub(crate) fn origin_record(
    origin: SemanticTrainingViewOrigin,
) -> SemanticTrainingViewOriginRecord {
    SemanticTrainingViewOriginRecord {
        present: 1,
        transition: match origin.transition {
            SemanticTransitionKind::Proposal => 1,
            SemanticTransitionKind::Recompute => 2,
            SemanticTransitionKind::Drain => 3,
            SemanticTransitionKind::Update => 4,
            SemanticTransitionKind::Control => 5,
        },
        lineage_instance: identity_words(origin.predecessor.instance),
        predecessor_instance: identity_words(origin.predecessor.instance),
        predecessor_word: origin.predecessor.word,
        predecessor_logical: identity_words(origin.predecessor.logical_digest),
        successor_instance: identity_words(origin.successor.instance),
        successor_word: origin.successor.word,
        successor_logical: identity_words(origin.successor.logical_digest),
        model_generation: u64::from(origin.invocation.model_generation),
        stream_serial: origin.invocation.stream_serial,
        family_id: u64::from(origin.invocation.family_id),
        proposal: u64::from(origin.invocation.proposal),
        model_geometry_digest: identity_words(origin.model_geometry_digest),
    }
}

fn identity_words(identity: Identity256) -> [u64; 4] {
    std::array::from_fn(|index| {
        let begin = index * 8;
        u64::from_le_bytes(
            identity.as_bytes()[begin..begin + 8]
                .try_into()
                .expect("identity word"),
        )
    })
}

fn input_error(detail: impl Into<String>) -> SemanticTransitionError {
    SemanticTransitionError::InvalidInput {
        detail: detail.into(),
    }
}

fn runtime_error(
    operation: &'static str,
    error: impl std::fmt::Display,
) -> SemanticTransitionError {
    SemanticTransitionError::Runtime {
        operation,
        detail: error.to_string(),
    }
}

fn map_enqueue_error<E: std::fmt::Display>(
    error: LaunchEnqueueError<E>,
) -> SemanticTransitionError {
    runtime_error("training-view device selection", error)
}

#[cfg(feature = "semantic-policy")]
impl SemanticTrainingViewArena {
    /// Borrow the original canonical row bytes for the requested frozen member.
    /// The GPU selector still checks those bytes against its own descriptor.
    pub(crate) fn source_view_for_cursor(
        self: &Arc<Self>,
        cursor: u64,
        roster: &FrozenTrainingRoster,
    ) -> Result<DeviceMemoryView<u8>, SemanticTransitionError> {
        if !roster
            .arena
            .upgrade()
            .is_some_and(|owner| Arc::ptr_eq(&owner, self))
        {
            return Err(input_error("cohort source changed its original arena"));
        }
        let ordinal =
            usize::try_from(cursor).map_err(|_| SemanticTransitionError::GenerationExhausted)?;
        let (offset, bytes) = if ordinal < self.initial_row_count {
            *self
                .original_sources
                .get(ordinal)
                .ok_or(SemanticTransitionError::ObservationMismatch)?
        } else {
            let row = roster
                .rows
                .get(ordinal - self.initial_row_count)
                .ok_or_else(|| {
                    input_error("cohort cursor is outside its original source snapshot")
                })?;
            (row.descriptor.raw_offset, row.descriptor.raw_bytes)
        };
        let begin =
            usize::try_from(offset).map_err(|_| SemanticTransitionError::GenerationExhausted)?;
        let length =
            usize::try_from(bytes).map_err(|_| SemanticTransitionError::GenerationExhausted)?;
        let end = begin
            .checked_add(length)
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        self.raw
            .view()
            .try_slice(begin..end)
            .ok_or(SemanticTransitionError::ObservationMismatch)
    }

    pub(crate) fn frozen_source_metadata(
        self: &Arc<Self>,
        roster: &FrozenTrainingRoster,
    ) -> Result<(Identity256, u64, u64, Identity256), SemanticTransitionError> {
        if !roster
            .arena
            .upgrade()
            .is_some_and(|owner| Arc::ptr_eq(&owner, self))
        {
            return Err(input_error("cohort metadata changed its original arena"));
        }
        Ok((
            self.prefix_identity,
            roster.archive_count,
            roster.rows.len() as u64,
            roster.chain_head,
        ))
    }
}

#[cfg(feature = "semantic-policy")]
impl SemanticSelectedTrainingView {
    pub(crate) fn frozen_source_metadata(
        &self,
    ) -> Result<(Identity256, u64, u64, Identity256), SemanticTransitionError> {
        self.arena.frozen_source_metadata(
            self.training_roster
                .as_ref()
                .ok_or_else(|| input_error("cohort lost its original source snapshot"))?,
        )
    }
}

#[cfg(feature = "semantic-policy")]
impl SemanticTrainingViewArena {
    pub(crate) fn original_source_prefix(&self) -> Identity256 {
        self.prefix_identity
    }
    pub(crate) fn original_source_count(&self) -> u64 {
        self.initial_row_count as u64
    }
}

#[cfg(test)]
mod retention_anchor_tests {
    use super::*;

    #[test]
    fn retention_anchor_record_seal_and_refusal_reason_roundtrip() {
        assert_eq!(size_of::<SemanticRetentionAnchorRecord>(), 144);
        let phase_instance = [0xaaaa, 0xbbbb, 0xcccc, 0xdddd];
        let mut rec = SemanticRetentionAnchorRecord {
            abi: 1,
            anchor_correct: 1500,
            anchor_denominator: 1941,
            anchor_model_generation: 1,
            phase_start_generation: 1,
            reserved: 0,
            row_content_identity: [1, 2, 3, 4],
            phase_instance,
            seal: [0; 4],
        };
        rec.seal = rec.expected_seal();
        assert!(rec.verify_sealed(phase_instance));

        // Any tamper or phase mismatch fails verification.
        assert!(!rec.verify_sealed([0xaaaa ^ 1, 0xbbbb, 0xcccc, 0xdddd]));
        let mut bad_seal = rec;
        bad_seal.seal[0] ^= 1;
        assert!(!bad_seal.verify_sealed(phase_instance));

        let mut bad_correct = rec;
        bad_correct.anchor_correct -= 1;
        assert!(!bad_correct.verify_sealed(phase_instance));

        let mut bad_gen = rec;
        bad_gen.anchor_model_generation = 2;
        bad_gen.seal = bad_gen.expected_seal();
        assert!(!bad_gen.verify_sealed(phase_instance));

        let mut bad_reserved = rec;
        bad_reserved.reserved = 1;
        bad_reserved.seal = bad_reserved.expected_seal();
        assert!(!bad_reserved.verify_sealed(phase_instance));

        let refusal = SemanticTrainingCanaryRefusalRecord {
            abi: 1,
            reason: 10,
            kind: 2,
            ..SemanticTrainingCanaryRefusalRecord::default()
        };
        assert_eq!(
            refusal.reason(),
            Some(SemanticTrainingCanaryRefusalReason::RetainedAnchorBelowFloor)
        );
    }
}
