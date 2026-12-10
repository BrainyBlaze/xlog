//! Direct trusted-process GPU semantic transition session (`DirectSemanticSession`).
//!
//! Preserves 100% of the scientific CUDA kernels (`semantic_*.cu`/`.cuh`),
//! double-banked `PublicationStorage`, sole atomic `PublicationWord` CAS,
//! CUDA-graph conditional execution with CUPTI-verifiable ZERO TRANSFER,
//! 5-canary `Update` admissibility, 136-component PWL/U192/Philox policy VJP,
//! 4-stage `semantic_learning_fold`, `bwrap` delivery intents/ACKs, and
//! disk-streamed full-state checkpointing — while replacing the untrusted-host
//! custody wrapper and 6,074 per-tensor model allocations with a clean 2-slab
//! contiguous GPU model bank.

use super::*;
use crate::cuda_graph::{CapturedCudaGraph, ConditionalCudaGraphSequenceBuilder};
use crate::dlpack::DlpackManagedTensor;
use crate::semantic_hypergraph::{SemanticAdmissionLimits, SemanticRootMaterial};
use crate::semantic_training_view::{
    SemanticRetentionAnchorRecord, SemanticSelectedTrainingView,
    SemanticTrainingCanaryRefusalRecord, SemanticTrainingCanaryResultRecord,
    SemanticTrainingCanarySource, SemanticTrainingObjective, SemanticTrainingViewRow,
};
use cudarc::driver::sys;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::mem::size_of;
use std::path::Path;
use std::sync::Arc;

const DIRECT_CKPT_MAGIC: &[u8; 8] = b"XLOGDCK1";
const DIRECT_CKPT_VERSION_V1: u32 = 1;
const DIRECT_CKPT_VERSION: u32 = 2;
const PINNED_CHUNK_BYTES: usize = 64 * 1024 * 1024;

/// Host-observable snapshot of the GPU-sealed phase retention anchor sidecar
/// used for dual step-jitter + cumulative anchor floor checks on `canary.kind == 2`.
#[derive(Clone, Debug, PartialEq)]
pub struct DirectRetentionAnchorState {
    pub enabled: bool,
    pub sealed: bool,
    pub anchor_correct: u64,
    pub anchor_denominator: u64,
    pub anchor_model_generation: u64,
    pub phase_start_generation: Option<u64>,
    pub anchor_lower_bound: Option<f64>,
    pub row_content_identity: [u64; 4],
    pub phase_instance: [u64; 4],
}

/// Summary of the currently published canonical bank on GPU.
#[derive(Clone, Debug)]
pub struct DirectPublishedState {
    pub instance: Identity256,
    pub original_instance: Identity256,
    pub recovered_instance: Identity256,
    pub word: u64,
    pub logical_digest: Identity256,
    pub model_geometry_digest: Identity256,
    pub model_generation: u64,
    pub authority_generation: u64,
    pub prefix_extent: u64,
    pub ring_head: u64,
    pub terminal: u64,
    pub terminal_position: u64,
    pub fuel: u64,
    pub proposal: u64,
    pub stream_serial: u64,
    pub family_id: u64,
    pub training_cursor: u64,
    pub training_rng: [u64; 4],
    pub active_bank: usize,
    pub active_slab_slot: usize,
    pub candidate_slab_slot: Option<usize>,
    pub slab_bytes: usize,
}

/// GPU-side host-I/O delta measured across a single resident CUDA graph launch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirectHostIoDelta {
    pub htod_bytes: u64,
    pub dtoh_bytes: u64,
    pub htod_calls: u64,
    pub dtoh_calls: u64,
    pub observation_bytes: u64,
    pub observation_calls: u64,
}

/// Canonical fixed rule library payload compiled from ordered authored rules.
#[derive(Clone, Debug)]
pub struct DirectRuleLibraryInput {
    pub declaration_bytes: Vec<u8>,
    pub digest: Identity256,
    pub rules: Vec<crate::SemanticProgramRule>,
}

impl DirectRuleLibraryInput {
    /// Retain `declaration_bytes` inside `budget` while charging the actual
    /// `Vec` allocation capacity after shrinking to fit.
    pub fn into_retained_declaration(
        mut self,
        budget: &SemanticReplayMaterialBudget,
    ) -> Result<
        (
            SemanticReplayLoadedMaterial,
            Identity256,
            Vec<crate::SemanticProgramRule>,
        ),
        SemanticTransitionError,
    > {
        self.declaration_bytes.shrink_to_fit();
        let extent = u64::try_from(
            self.declaration_bytes
                .capacity()
                .max(self.declaration_bytes.len()),
        )
        .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
        let reservation = budget.reserve(extent)?;
        let owner_metadata = budget.reserve_owned_payload_metadata()?;
        let material = reservation
            .retain_owned_payload_with_metadata(self.declaration_bytes, owner_metadata)?;
        Ok((material, self.digest, self.rules))
    }
}

/// One step outcome read back OUTSIDE the resident CUDA graph interval.
#[derive(Clone, Debug)]
pub struct DirectStepOutcome {
    pub step_index: usize,
    pub requested_kind: SemanticTransitionKind,
    pub executed_kind: u64,
    pub status: u64,
    pub refusal: u64,
    pub advanced: bool,
    pub base_word: u64,
    pub published_word: u64,
    pub logical_digest: Identity256,
    pub model_generation: u64,
    pub prefix_extent: u64,
    pub terminal: u64,
    pub fuel: u64,
    pub proposal: u64,
    pub winner_lane: u64,
    pub return_value: f64,
    pub importance_weight: f64,
    pub actor_eligible: u64,
    pub attempt_receipt_digest: Identity256,
    pub canary_results: Option<[SemanticTrainingCanaryResultRecord; 5]>,
    pub canary_refusal: Option<SemanticTrainingCanaryRefusalRecord>,
    pub action_receipt_words: Vec<u64>,
    pub state_bytes: Vec<u8>,
}

/// One unacknowledged output intent read from roles 30/31/32 of the active bank.
#[derive(Clone, Debug)]
pub struct DirectOutputIntent {
    pub stable_identity: Identity256,
    pub checkpoint_lineage: Identity256,
    pub base_logical: Identity256,
    pub effective_delta: Identity256,
    pub result_logical: Identity256,
    pub effect_digest: Identity256,
    pub payload_digest: Identity256,
    pub effect_bytes: Vec<u8>,
    pub payload_bytes: Vec<u8>,
}

/// Metadata summary returned by `save_checkpoint`.
#[derive(Clone, Debug)]
pub struct DirectCheckpointSummary {
    pub path: String,
    pub total_bytes: u64,
    pub slab_bytes: u64,
    pub sha256: [u8; 32],
    pub state: DirectPublishedState,
}

/// Scientific feedback ablation mode (`docs/design.md` §11), applied on GPU
/// after `semantic_feedback_encode` with zero H2D transfer inside graph capture.
#[derive(Clone, Debug)]
pub enum DirectFeedbackIntervention {
    Real,
    DetachedZero,
    Shuffled {
        seed: u64,
    },
    Counterfactual {
        features: Vec<f32>,
        validity: Vec<u8>,
    },
}

/// Zero-copy DLPack inputs exposed to `step_callback(step_idx, bank, inputs)`.
pub struct DirectStepInputViews {
    pub step_index: usize,
    pub bank: usize,
    pub model_slab_index: usize,
    pub candidate_slab_index: Option<usize>,
    pub source: DlpackManagedTensor,
    pub prefix_extent: DlpackManagedTensor,
    pub ring_head: DlpackManagedTensor,
    pub terminal: DlpackManagedTensor,
    pub prefix: DlpackManagedTensor,
    pub feedback_features: DlpackManagedTensor,
    pub feedback_validity: DlpackManagedTensor,
    pub feedback_receipts: DlpackManagedTensor,
    pub feedback_originals: DlpackManagedTensor,
    pub feedback_support_offsets: DlpackManagedTensor,
    pub feedback_supports: DlpackManagedTensor,
    pub cache_views: Vec<(u64, u64, DlpackManagedTensor)>,
    pub training_views: Option<Vec<(String, DlpackManagedTensor)>>,
    pub canary_rows: Option<[u64; 5]>,
}

/// Policy tensor DLPack inputs for `bind_step_policy`.
pub struct DirectPolicyInputs {
    pub text_logits: DlpackManagedTensor,
    pub product_support: DlpackManagedTensor,
    pub parameters: DlpackManagedTensor,
    pub component_baselines: DlpackManagedTensor,
    pub parameter_errors: DlpackManagedTensor,
    pub baseline_errors: DlpackManagedTensor,
    pub parameter_domains: DlpackManagedTensor,
    pub text_domains: DlpackManagedTensor,
    pub baseline_domains: DlpackManagedTensor,
}

/// Continuation inputs for `prepare_step_continuation`.
pub struct DirectStepContinuationInput {
    pub kind: SemanticTransitionKind,
    pub text_rows: DlpackManagedTensor,
    pub text_count: DlpackManagedTensor,
    pub text_selected: DlpackManagedTensor,
    pub active_rows: DlpackManagedTensor,
    pub active_row_count: DlpackManagedTensor,
    pub numerical_admissibility: DlpackManagedTensor,
    pub tensors: Vec<(u64, u64, DlpackManagedTensor)>,
}

/// Zero-copy DLPack outputs of `compute_policy_vjp` (`mode = 0`).
pub struct DirectPolicyGradients {
    pub parameter_grads: DlpackManagedTensor,
    pub text_logit_grads: DlpackManagedTensor,
    pub baseline_grads: DlpackManagedTensor,
    pub recurrent_grads: DlpackManagedTensor,
    pub score_grads: DlpackManagedTensor,
    pub status: DlpackManagedTensor,
}

/// Per-edit-component cold diagnostic summary from an executed Proposal.
#[derive(Clone, Debug)]
pub struct DirectEditComponentDiagnostic {
    pub ordinal: u32,
    pub lane: u32,
    pub slot: u32,
    pub field: u32,
    pub choice: u32,
    pub legal_count: u32,
    pub active_count: u32,
    pub selected_active: bool,
    pub selected_rank: u32,
    pub log_prob: f64,
    pub top2_margin: f32,
    pub max_score: f32,
    pub selected_score: f32,
}

/// Complete cold Proposal diagnostics & bit-exact pre-Proposal replay inputs
/// exported OUTSIDE the CUPTI ZERO TRANSFER interval before segment release.
#[derive(Clone, Debug)]
pub struct DirectProposalStepDiagnostics {
    pub step_index: usize,
    pub executed_bank: usize,
    pub advanced: bool,
    pub status: u64,
    pub winner_lane: u64,
    pub return_value: f64,
    pub importance_weight: f64,
    pub actor_eligible: u64,
    pub cost_cap: u64,
    pub lane_refusal: [u64; 2],
    pub edit_work: [(u64, u64, u64); 2],
    pub facts: [(f64, f64, u64, f64, u64, u64); 3],
    pub edit_tuples: [[u32; 18]; 4],
    pub query_truths: [Vec<u8>; 3],
    pub query_attainments: [Vec<f64>; 3],
    pub choices: Vec<u64>,
    pub legal_counts: Vec<u32>,
    pub active_counts: Vec<u32>,
    pub selected_active: Vec<u8>,
    pub selected_ranks: Vec<u32>,
    pub log_probs: Vec<f64>,
    pub component_baselines: Vec<f32>,
    pub text_margins: Vec<f32>,
    pub edit_margins: Vec<f32>,
    pub edit_details: Vec<DirectEditComponentDiagnostic>,
    // Pre-Proposal bit-exact replay inputs for standalone policy_backward in Update
    pub pre_source_u64: Vec<u64>,
    pub pre_prefix_u64: Vec<u64>,
    pub pre_prefix_extent: u64,
    pub pre_terminal: u64,
    pub pre_feedback_features: Vec<f32>,
    pub pre_feedback_validity: Vec<u8>,
    pub pre_feedback_slots: usize,
    pub pre_feedback_width: usize,
    pub pre_task_ground_bytes: Vec<u8>,
    pub pre_world_source_bytes: Vec<u8>,
    pub pre_world_state_bytes: Vec<u8>,
    pub pre_product_support: Vec<u8>,
    pub pre_text_rows_u64: Vec<u64>,
    pub pre_text_count: u64,
    pub pre_text_selected: Vec<u8>,
}

/// Cold input for staging one episode or edit demonstration into reusable
/// standalone policy-backward work buffers before Update graph capture.
#[derive(Clone, Debug)]
pub struct DirectStandalonePolicyRow {
    pub demonstrated_choices: [u64; COMPONENT_COUNT],
    pub product_support: Vec<u8>,
    pub task_ground_bytes: Vec<u8>,
    pub world_source_bytes: Vec<u8>,
    pub world_state_bytes: Vec<u8>,
    pub text_rows_u64: Vec<u64>,
    pub text_count: u64,
    pub text_selected: Vec<u8>,
}

/// Cold post-launch observation of one standalone policy-backward row executed
/// inside an Update CUDA graph (exact live log-probs, active/selected counts, statuses).
#[derive(Clone, Debug)]
pub struct DirectStandalonePolicyRowOutcome {
    pub row_index: usize,
    pub forward_status: u64,
    pub backward_status: u64,
    pub legal_counts: Vec<u32>,
    pub active_counts: Vec<u32>,
    pub selected_active: Vec<u8>,
    pub log_probs: Vec<f64>,
}

/// Fold assignment descriptor for `transition_learning_phase` (`alignment -> fast -> consolidation`).
#[derive(Clone, Debug)]
pub struct DirectFoldAssignment {
    pub target_role: u64,
    pub target_index: u64,
    pub source_role: u64,
    pub source_index: u64,
    pub up_role: Option<(u64, u64)>,
    pub down_role: Option<(u64, u64)>,
    /// 0 = zero, 1 = copy from source, 2 = LoRA fold (target += scale * up @ down), 3 = set scalar phase
    pub mode: u64,
    pub scale_bits: u32,
    pub target_phase: u64,
}

// ---------------------------------------------------------------------------
// Internal GPU helpers (zero custody, direct stream enqueue)
// ---------------------------------------------------------------------------

fn dlpack_ptr_bytes(
    tensor: &DlpackManagedTensor,
    expected_device: i32,
) -> Result<(u64, usize, SemanticTensorLayout), SemanticTransitionError> {
    let raw = tensor.as_ptr();
    if raw.is_null() {
        return Err(publication_input_error("null DLPack tensor"));
    }
    // SAFETY: caller owns a valid DLManagedTensor from PyTorch/XLOG.
    let dl = unsafe { &(*raw).dl_tensor };
    if dl.device.device_type != 2 || dl.device.device_id != expected_device {
        return Err(publication_input_error(
            "DLPack tensor must reside on this session's CUDA device",
        ));
    }
    if dl.ndim < 0 || dl.ndim > 4 {
        return Err(publication_input_error(
            "DLPack tensor rank must be between 0 and 4",
        ));
    }
    let elem_bits = u64::from(dl.dtype.bits) * u64::from(dl.dtype.lanes.max(1));
    if elem_bits == 0 || elem_bits % 8 != 0 {
        return Err(publication_input_error("unsupported DLPack element width"));
    }
    let element_bytes = elem_bits / 8;
    let scalar_type = match (dl.dtype.code, dl.dtype.bits) {
        (1, 8) => 1u64,
        (1, 32) => 2u64,
        (1, 64) => 3u64,
        (2, 16) => 4u64,
        (4, 16) => 5u64,
        (2, 32) => 6u64,
        (0, 64) => 7u64,
        (6, 8) => 8u64,
        (2, 64) => 9u64,
        (0, 8) => 1u64,
        (0, 32) => 2u64,
        _ => 8u64,
    };
    let rank = dl.ndim as usize;
    let mut dimensions = [0u64; 4];
    let mut strides_bytes = [0u64; 4];
    let mut elems = 1u64;
    for axis in 0..rank {
        // SAFETY: shape pointer has `ndim` elements.
        let dim = unsafe { *dl.shape.add(axis) };
        if dim < 0 {
            return Err(publication_input_error("negative DLPack dimension"));
        }
        dimensions[axis] = dim as u64;
        elems = elems
            .checked_mul(dim as u64)
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
    }
    if !dl.strides.is_null() {
        for axis in 0..rank {
            // SAFETY: strides pointer has `ndim` elements when non-null.
            let stride = unsafe { *dl.strides.add(axis) };
            if stride < 0 {
                return Err(publication_input_error("negative DLPack stride"));
            }
            strides_bytes[axis] = (stride as u64)
                .checked_mul(element_bytes)
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
        }
    } else {
        let mut stride = element_bytes;
        for axis in (0..rank).rev() {
            strides_bytes[axis] = stride;
            stride = stride
                .checked_mul(dimensions[axis].max(1))
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
        }
    }
    let total_bytes = usize::try_from(
        elems
            .checked_mul(element_bytes)
            .ok_or(SemanticTransitionError::GenerationExhausted)?,
    )
    .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
    let ptr = (dl.data as usize as u64)
        .checked_add(dl.byte_offset)
        .ok_or(SemanticTransitionError::GenerationExhausted)?;
    let layout = SemanticTensorLayout {
        role: 0,
        index: 0,
        scalar_type,
        element_bytes,
        rank: rank as u64,
        dimensions,
        logical_axis: u64::MAX,
        strides_bytes,
    };
    Ok((ptr, total_bytes, layout))
}

fn view_as_bytes<T: DeviceRepr>(view: DeviceMemoryView<T>) -> DeviceMemoryView<u8> {
    // SAFETY: all DeviceRepr buffers have valid byte representations on device.
    unsafe { view.cast::<u8>() }.expect("byte view cast")
}

fn dlpack_dtype_for_layout(layout: &SemanticTensorLayout) -> (u8, u8) {
    match (layout.scalar_type, layout.element_bytes) {
        (1, 1) => (1, 8),
        (2, 4) => (1, 32),
        (3, 8) => (1, 64),
        (4, 2) => (2, 16),
        (5, 2) => (4, 16),
        (6, 4) => (2, 32),
        (7, 8) => (0, 64),
        (8, 1) => (6, 8),
        (9, 8) => (2, 64),
        (_, 1) => (1, 8),
        (_, 2) => (4, 16),
        (_, 4) => (2, 32),
        (_, 8) => (1, 64),
        _ => (1, 8),
    }
}

fn layout_shape_strides_elems(layout: &SemanticTensorLayout) -> (Vec<i64>, Vec<i64>) {
    let rank = (layout.rank as usize).min(4);
    let shape: Vec<i64> = (0..rank).map(|a| layout.dimensions[a] as i64).collect();
    let eb = layout.element_bytes.max(1);
    let strides: Vec<i64> = (0..rank)
        .map(|a| (layout.strides_bytes[a] / eb) as i64)
        .collect();
    (shape, strides)
}

fn async_htod_slice<T: DeviceRepr>(
    stream: &CudaStream,
    host: &[T],
    dst: u64,
) -> Result<(), SemanticTransitionError> {
    let bytes = std::mem::size_of_val(host);
    if bytes == 0 {
        return Ok(());
    }
    // SAFETY: caller synchronizes stream before `host` drops or copies synchronously.
    unsafe {
        sys::cuMemcpyHtoDAsync_v2(dst, host.as_ptr().cast(), bytes, stream.cu_stream())
            .result()
            .map_err(|e| runtime_error("cuMemcpyHtoDAsync_v2", e))?;
    }
    Ok(())
}

fn sync_htod_slice<T: DeviceRepr>(
    stream: &CudaStream,
    host: &[T],
    dst: u64,
) -> Result<(), SemanticTransitionError> {
    async_htod_slice(stream, host, dst)?;
    stream
        .synchronize()
        .map_err(|e| runtime_error("stream sync after HtoD", e))
}

fn sync_dtoh_vec<T: DeviceRepr + Copy>(
    stream: &CudaStream,
    src: u64,
    len: usize,
) -> Result<Vec<T>, SemanticTransitionError> {
    // SAFETY: all DeviceRepr ABI structs are plain scalar records admitting zeroed init.
    let mut out = vec![unsafe { std::mem::zeroed::<T>() }; len];
    let bytes = len
        .checked_mul(size_of::<T>())
        .ok_or(SemanticTransitionError::GenerationExhausted)?;
    if bytes == 0 {
        return Ok(out);
    }
    // SAFETY: `out` lives across the copy + synchronize.
    unsafe {
        sys::cuMemcpyDtoHAsync_v2(out.as_mut_ptr().cast(), src, bytes, stream.cu_stream())
            .result()
            .map_err(|e| runtime_error("cuMemcpyDtoHAsync_v2", e))?;
    }
    stream
        .synchronize()
        .map_err(|e| runtime_error("stream sync after DtoH", e))?;
    Ok(out)
}

fn allocate_zeroed_publication<T: DeviceRepr>(
    provider: &CudaKernelProvider,
    stream: &CudaStream,
    count: usize,
) -> Result<TrackedCudaSlice<T>, SemanticTransitionError> {
    let slice = allocate_publication::<T>(provider, count)?;
    let bytes = count
        .checked_mul(size_of::<T>())
        .ok_or(SemanticTransitionError::GenerationExhausted)?;
    if bytes > 0 {
        unsafe {
            sys::cuMemsetD8Async(slice.device_ptr_value(), 0, bytes, stream.cu_stream())
                .result()
                .map_err(|e| runtime_error("cuMemsetD8Async zero publication", e))?;
        }
    }
    Ok(slice)
}

fn async_dtod(
    stream: &CudaStream,
    dst: u64,
    src: u64,
    bytes: usize,
) -> Result<(), SemanticTransitionError> {
    if bytes == 0 {
        return Ok(());
    }
    // SAFETY: both pointers are valid CUDA device addresses owned across the stream operation.
    unsafe {
        sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, stream.cu_stream())
            .result()
            .map_err(|e| runtime_error("cuMemcpyDtoDAsync_v2", e))?;
    }
    Ok(())
}

fn async_memset_zero(
    stream: &CudaStream,
    dst: u64,
    bytes: usize,
) -> Result<(), SemanticTransitionError> {
    if bytes == 0 {
        return Ok(());
    }
    // SAFETY: valid device span.
    unsafe {
        sys::cuMemsetD8Async(dst, 0, bytes, stream.cu_stream())
            .result()
            .map_err(|e| runtime_error("cuMemsetD8Async", e))?;
    }
    Ok(())
}

/// RAII wrapper for pinned host memory (`cuMemHostAlloc`) used by 64 MB
/// double-buffered checkpoint streaming.
struct PinnedHostBuffer {
    ptr: *mut u8,
    len: usize,
}

impl PinnedHostBuffer {
    fn new(len: usize) -> Result<Self, SemanticTransitionError> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: allocates page-locked host memory of `len` bytes.
        unsafe {
            sys::cuMemHostAlloc(&mut raw, len, 0)
                .result()
                .map_err(|e| runtime_error("cuMemHostAlloc", e))?;
        }
        Ok(Self {
            ptr: raw.cast::<u8>(),
            len,
        })
    }

    fn as_slice(&self, n: usize) -> &[u8] {
        assert!(n <= self.len);
        // SAFETY: `ptr` is valid for `self.len` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, n) }
    }

    fn as_mut_slice(&mut self, n: usize) -> &mut [u8] {
        assert!(n <= self.len);
        // SAFETY: `ptr` is valid and exclusively borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, n) }
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: allocated by `cuMemHostAlloc`.
            let _ = unsafe { sys::cuMemFreeHost(self.ptr.cast()) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

// ---------------------------------------------------------------------------
// Internal Direct Update / Stream / Step Capture Structures
// ---------------------------------------------------------------------------

struct DirectForwardStream {
    role: usize,
    geometry: model_forward_stream::StreamGeometry,
    state: TrackedCudaSlice<model_forward_stream::ModelForwardStreamState>,
    row_seals: TrackedCudaSlice<u64>,
    leaves: TrackedCudaSlice<model_forward_stream::ModelStreamLeaf>,
    kernels: [CudaFunction; 4],
    finished: bool,
}

struct DirectCanaryStream {
    geometry: model_forward_stream::StreamGeometry,
    state: TrackedCudaSlice<model_forward_stream::ModelCanaryStreamState>,
    receipt: TrackedCudaSlice<model_forward_stream::ModelCanaryStreamReceipt>,
    position_scratch: TrackedCudaSlice<model_forward_stream::ModelCanaryStreamPosition>,
    kernels: [CudaFunction; 5],
    finished: bool,
}

struct DirectUpdateBranch {
    active_slot: usize,
    candidate_slot: usize,
    invocation_counter: TrackedCudaSlice<u64>,
    forward_streams: [Option<DirectForwardStream>; 2],
    canary_stream: Option<DirectCanaryStream>,
    forward_receipts: TrackedCudaSlice<ModelForwardReceipt>,
    canary_results: TrackedCudaSlice<SemanticTrainingCanaryResultRecord>,
    admissibility: TrackedCudaSlice<u8>,
    refusal: TrackedCudaSlice<SemanticTrainingCanaryRefusalRecord>,
    model_update_binding: TrackedCudaSlice<ModelUpdateBinding>,
    evidence: TrackedCudaSlice<ModelUpdateEvidenceSource>,
    numerical_admissibility_ptr: u64,
    accounted_external_bytes: u64,
    canaries_evaluated: bool,
}

struct DirectPreparedContinuation {
    text: TextBinding,
    active_rows: u64,
    active_row_count: u64,
    numerical_admissibility: u64,
    kind: SemanticTransitionKind,
    copies: Vec<(u64, u64, usize)>,
}

struct DirectStepBranchState {
    policy: Option<Arc<PolicyBuffers>>,
    continuation: Option<DirectPreparedContinuation>,
    update: Option<DirectUpdateBranch>,
    logits: TrackedCudaSlice<f32>,
    support: TrackedCudaSlice<u8>,
    receipts: TrackedCudaSlice<SemanticTransitionReceipt>,
    state: TrackedCudaSlice<DeviceState>,
    policy_bound: bool,
    continuation_bound: bool,
}

struct DirectPreparedStep {
    step_index: usize,
    requested_kind: SemanticTransitionKind,
    model_slots: [usize; 2],
    reader: TrackedCudaSlice<PublicationLease>,
    result: TrackedCudaSlice<PreparedStepResult>,
    step_inputs: Arc<PreparedStepInputs>,
    feedback: FeedbackBuffers,
    training_view: Option<SemanticSelectedTrainingView>,
    branches: [DirectStepBranchState; 2],
    retained_dlpacks: Vec<DlpackManagedTensor>,
}

struct DirectCapturedSegment {
    id: u64,
    graph: CapturedCudaGraph,
    steps: Vec<DirectPreparedStep>,
    authority_slot: Option<usize>,
    authority_capacity: usize,
    authority_bytes: u64,
    required_initial_bank: Option<usize>,
}

struct DirectCaptureState {
    segment_id: u64,
    steps: Vec<DirectPreparedStep>,
    authority_slot: Option<usize>,
    authority_capacity: usize,
    authority_bytes: u64,
    required_initial_bank: Option<usize>,
}

struct StandaloneWorldReplay {
    world_source: TrackedCudaSlice<u8>,
    world_state: TrackedCudaSlice<u8>,
    bank: TrackedCudaSlice<PublicationBank>,
    lease: TrackedCudaSlice<PublicationLease>,
    actual: TrackedCudaSlice<u64>,
    directory: TrackedCudaSlice<PublicationRange>,
    rows: TrackedCudaSlice<prepared_replay::ReplayCopyRow>,
}

struct StagedStandalonePolicyRow {
    demonstration: TrackedCudaSlice<actor_refresh::PreparedActorRefreshDevice>,
    product_support: TrackedCudaSlice<u8>,
    task_ground: TrackedCudaSlice<u8>,
    replay: Option<StandaloneWorldReplay>,
    text_rows: TrackedCudaSlice<u64>,
    text_count: TrackedCudaSlice<u64>,
    text_selected: TrackedCudaSlice<u8>,
    last_receipts: TrackedCudaSlice<SemanticTransitionReceipt>,
    last_selected_vjps: TrackedCudaSlice<SemanticPolicySelectedScoreVjp>,
    last_forward_status: TrackedCudaSlice<u64>,
    last_backward_status: TrackedCudaSlice<u64>,
}

struct StandalonePolicyWork {
    policy: Arc<PolicyBuffers>,
    codebooks: TrackedCudaSlice<u64>,
    support: TrackedCudaSlice<u8>,
    receipts: TrackedCudaSlice<SemanticTransitionReceipt>,
    state: TrackedCudaSlice<DeviceState>,
    base_state_template: TrackedCudaSlice<DeviceState>,
    task_ground: Option<TrackedCudaSlice<u8>>,
    staged_rows: Vec<StagedStandalonePolicyRow>,
}

fn u192_words_to_f64(v: [u64; 3]) -> f64 {
    let scale64 = 18446744073709551616.0f64; // 2^64
    let scale128 = scale64 * scale64; // 2^128
    (v[2] as f64) * scale128 + (v[1] as f64) * scale64 + (v[0] as f64)
}

fn u192_prob_to_log_f64(p: [u64; 3], q: [u64; 3], legal_count: u32) -> f64 {
    if legal_count <= 1 {
        return 0.0;
    }
    let num = u192_words_to_f64(p);
    let den = u192_words_to_f64(q);
    if !(num > 0.0 && den > 0.0 && num.is_finite() && den.is_finite()) {
        return f64::NEG_INFINITY;
    }
    (num / den).min(1.0).ln()
}

fn u192_shifted(n: u64, bits: u32) -> [u64; 3] {
    let mut out = [0u64; 3];
    let word = (bits / 64) as usize;
    let shift = bits % 64;
    if word < 3 {
        out[word] = n << shift;
    }
    if shift != 0 && word + 1 < 3 {
        out[word + 1] = n >> (64 - shift);
    }
    out
}

fn u192_gt(a: [u64; 3], b: [u64; 3]) -> bool {
    (a[2], a[1], a[0]) > (b[2], b[1], b[0])
}

/// True iff the selected category lies strictly above the sparsemax `2^-31` floor
/// (or is a singleton legal choice `legal_count <= 1`), bit-identical to
/// `semantic_conditional_policy.cuh` and `semantic_transition_policy.cu`.
fn receipt_selected_active(receipt: &SemanticTransitionReceipt) -> bool {
    receipt.legal_count <= 1
        || u192_gt(
            receipt.p,
            u192_shifted(u64::from(receipt.active_count), 118),
        )
}

fn publication_tensor_copy_plan(
    src_layout: &SemanticTensorLayout,
    dst_layout: Option<&SemanticTensorLayout>,
    src_limit_bytes: usize,
    dst_len_bytes: usize,
) -> Result<(bool, Vec<(u64, u64, usize)>), SemanticTransitionError> {
    let src_bytes = tensor_layout_bytes(src_layout)?;
    let Some(dst_layout) = dst_layout else {
        // Model backing slab allocations (`role == 0`) are contiguous 1D U8 vectors
        // outside `storage.layouts` (which tracks logical semantic roles >= 1).
        if src_layout.role != 0 {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        if src_bytes > src_limit_bytes || src_bytes > dst_len_bytes {
            return Err(publication_input_error(
                "model backing slab copy exceeds source or destination allocation",
            ));
        }
        let needs_zero = dst_len_bytes > src_bytes;
        let chunks = if src_bytes > 0 {
            vec![(0u64, 0u64, src_bytes)]
        } else {
            Vec::new()
        };
        return Ok((needs_zero, chunks));
    };
    let dst_layout_bytes = tensor_layout_bytes(dst_layout)?;
    if dst_layout_bytes > dst_len_bytes {
        return Err(publication_input_error(
            "publication tensor destination layout exceeds destination allocation",
        ));
    }
    let needs_zero =
        dst_len_bytes > 0 && (dst_len_bytes > src_bytes || matches!(src_layout.role, 4 | 5));
    let chunks = tensor_copy_plan(src_layout, dst_layout)?;
    for &(src_off, dst_off, chunk) in &chunks {
        if src_off
            .checked_add(chunk as u64)
            .is_none_or(|end| end > src_limit_bytes as u64)
            || dst_off
                .checked_add(chunk as u64)
                .is_none_or(|end| end > dst_len_bytes as u64)
        {
            return Err(publication_input_error(
                "publication tensor copy chunk exceeds source or destination allocation",
            ));
        }
    }
    Ok((needs_zero, chunks))
}

struct RetainedDirectPolicy {
    policy: Arc<PolicyBuffers>,
    support: TrackedCudaSlice<u8>,
    receipts: TrackedCudaSlice<SemanticTransitionReceipt>,
    state: TrackedCudaSlice<DeviceState>,
    publication: Arc<PublicationStorage>,
    step_inputs: Arc<PreparedStepInputs>,
}

/// Cached handles for all direct scientific kernels (zero `.cu` edits).

struct DirectKernelCache {
    step_admit: CudaFunction,
    step_kind_gate: CudaFunction,
    step_kind_bank_gate: CudaFunction,
    step_active_gate: CudaFunction,
    step_result: CudaFunction,
    step_release: CudaFunction,
    prepare_continuation: CudaFunction,
    prepare_drain: CudaFunction,
    update_admissibility: CudaFunction,
    model_work_reset: CudaFunction,
    model_invocation: CudaFunction,
    policy_uniform_domains_core: CudaFunction,
    policy_uniform_domains_text: CudaFunction,
    policy_uniform_admissible_text: CudaFunction,
    group_critic_reduce: CudaFunction,
    learning_fold: CudaFunction,
    forward_stream: [CudaFunction; 4],
    canary_stream: [CudaFunction; 5],
}

impl DirectKernelCache {
    fn load(provider: &CudaKernelProvider) -> Result<Self, SemanticTransitionError> {
        provider
            .ensure_modules_loaded(&[
                "xlog_semantic_hypergraph",
                "xlog_semantic_training_view",
                "xlog_semantic_transition",
                "xlog_semantic_transition_feedback",
                "xlog_semantic_transition_publication",
                "xlog_semantic_transition_training",
                "xlog_semantic_transition_model",
                "xlog_semantic_transition_policy",
            ])
            .map_err(|e| runtime_error("preload semantic CUDA modules", e))?;
        let get = |name: &str| {
            provider
                .device()
                .semantic_transition_kernel(name)
                .ok_or_else(|| runtime_error("kernel lookup", name))
        };
        Ok(Self {
            step_admit: get("semantic_publication_step_admit")?,
            step_kind_gate: get("semantic_publication_step_kind_gate")?,
            step_kind_bank_gate: get("semantic_publication_step_kind_bank_gate")?,
            step_active_gate: get("semantic_publication_step_active_gate")?,
            step_result: get("semantic_publication_step_result")?,
            step_release: get("semantic_publication_step_release")?,
            prepare_continuation: get("semantic_publication_prepare_continuation")?,
            prepare_drain: get("semantic_publication_prepare_drain")?,
            update_admissibility: get("semantic_publication_prepare_model_update_admissibility")?,
            model_work_reset: get("semantic_model_work_reset")?,
            model_invocation: get("semantic_model_invocation")?,
            policy_uniform_domains_core: get("semantic_policy_uniform_domains_core")?,
            policy_uniform_domains_text: get("semantic_policy_uniform_domains_text")?,
            policy_uniform_admissible_text: get("semantic_policy_uniform_admissible_text")?,
            group_critic_reduce: get("semantic_group_critic_reduce")?,
            learning_fold: get("semantic_learning_fold")?,
            forward_stream: [
                get("semantic_model_forward_stream_begin")?,
                get("semantic_model_forward_stream_block_leaves")?,
                get("semantic_model_forward_stream_block")?,
                get("semantic_model_forward_stream_finish")?,
            ],
            canary_stream: [
                get("semantic_model_canary_stream_begin")?,
                get("semantic_model_canary_stream_block_leaves")?,
                get("semantic_model_canary_stream_block_positions")?,
                get("semantic_model_canary_stream_block")?,
                get("semantic_model_canary_stream_finish")?,
            ],
        })
    }
}

/// Direct trusted-process GPU session over XLOG's 17.3K-LOC scientific kernels.
pub struct DirectSemanticSession {
    pub(crate) inner: SemanticTransitionSession,
    program: Option<Arc<crate::SemanticProgramAdmission>>,
    kernels: DirectKernelCache,
    native_work_sink: TrackedCudaSlice<u64>,
    slab_slots: [Option<usize>; 2],
    slab_owners: [Option<Arc<ModelGenerationOwner>>; 2],
    slab_bytes: usize,
    active_slab_index: usize,
    feedback_intervention: DirectFeedbackIntervention,
    feedback_alt_features: Option<TrackedCudaSlice<f32>>,
    feedback_alt_validity: Option<TrackedCudaSlice<u8>>,
    feedback_shuffle_perm: Vec<usize>,
    segments: BTreeMap<u64, DirectCapturedSegment>,
    active_capture: Option<DirectCaptureState>,
    retained_policies: BTreeMap<(u64, usize, usize), RetainedDirectPolicy>,
    direct_vjp_adjoint: Option<Arc<PolicyAdjointBuffers>>,
    next_segment_id: u64,
    saved_terminal_tokens: Vec<u64>,
    saved_role_counts: [u64; PUBLICATION_ROLE_COUNT],
    pending_table_suffix: Option<TrackedCudaSlice<u8>>,
    pending_table_full: Option<TrackedCudaSlice<u8>>,
    continuation_dir_suffix: Option<TrackedCudaSlice<PublicationRange>>,
    continuation_dir_full: Option<TrackedCudaSlice<PublicationRange>>,
    continuation_table_slot: Option<usize>,
    standalone_policy: Option<StandalonePolicyWork>,
    retention_anchor_buf: Option<TrackedCudaSlice<SemanticRetentionAnchorRecord>>,
    retention_anchor_lower_bound: Option<f64>,
    retention_anchor_phase_start_generation: Option<u64>,
}

impl DirectSemanticSession {
    /// Construct a fresh `DirectSemanticSession` wrapping a real `SemanticHypergraph`
    /// and `SemanticTransitionSession` on a single CUDA stream.
    /// Construct a fresh `DirectSemanticSession` directly from raw device/memory/admission params.
    #[expect(clippy::too_many_arguments)]
    pub fn open_fresh(
        device_ordinal: usize,
        memory_bytes: u64,
        capacities: SemanticHypergraphCapacities,
        admission_records: SemanticAdmissionRecords,
        admission_limits: SemanticAdmissionLimits,
        program: Option<&crate::SemanticProgramAdmission>,
        context: Option<&SemanticFrozenModelContext>,
        semantic_context: Option<&SemanticWorldContext>,
    ) -> Result<Self, SemanticTransitionError> {
        let mut budget = xlog_core::MemoryBudget::default();
        budget.device_bytes = memory_bytes;
        let provider = Arc::new(
            crate::CudaProviderBuilder::new(device_ordinal, budget)
                .build()
                .map_err(|e| runtime_error("CudaProviderBuilder::build", e))?,
        );
        let runtime = provider
            .memory()
            .runtime()
            .cloned()
            .ok_or_else(|| runtime_error("open_fresh runtime", "missing runtime"))?;
        let domain = provider
            .bind_leased_resident_execution_domain(runtime)
            .map_err(|e| runtime_error("bind_leased_resident_execution_domain", e))?;
        let mut graph = provider
            .allocate_semantic_hypergraph(&domain, capacities)
            .map_err(SemanticTransitionError::Semantic)?;
        let base = graph.empty_root();
        graph
            .admit_records(base, admission_records, admission_limits)
            .map_err(SemanticTransitionError::Semantic)?;
        Self::open(graph, program, context, semantic_context)
    }

    #[expect(clippy::too_many_arguments)]
    pub fn open_fresh_sharing(
        owner: &DirectSemanticSession,
        capacities: SemanticHypergraphCapacities,
        admission_records: SemanticAdmissionRecords,
        admission_limits: SemanticAdmissionLimits,
        program: Option<&crate::SemanticProgramAdmission>,
        context: Option<&SemanticFrozenModelContext>,
        semantic_context: Option<&SemanticWorldContext>,
    ) -> Result<Self, SemanticTransitionError> {
        let mut graph = owner
            .inner
            .provider
            .allocate_semantic_hypergraph(&owner.inner.domain, capacities)
            .map_err(SemanticTransitionError::Semantic)?;
        let base = graph.empty_root();
        graph
            .admit_records(base, admission_records, admission_limits)
            .map_err(SemanticTransitionError::Semantic)?;
        Self::open_with_budget(
            graph,
            program,
            context,
            semantic_context,
            owner.inner.replay_material_budget.clone(),
        )
    }

    pub fn open(
        graph: SemanticHypergraph,
        program: Option<&crate::SemanticProgramAdmission>,
        context: Option<&SemanticFrozenModelContext>,
        semantic_context: Option<&SemanticWorldContext>,
    ) -> Result<Self, SemanticTransitionError> {
        Self::open_with_budget(graph, program, context, semantic_context, None)
    }

    fn open_with_budget(
        graph: SemanticHypergraph,
        program: Option<&crate::SemanticProgramAdmission>,
        context: Option<&SemanticFrozenModelContext>,
        semantic_context: Option<&SemanticWorldContext>,
        shared_budget: Option<SemanticReplayMaterialBudget>,
    ) -> Result<Self, SemanticTransitionError> {
        let mut inner = SemanticTransitionSession::from_hypergraph_with_model_context(
            graph,
            program,
            context,
            semantic_context,
        )?;
        inner.replay_material_budget = Some(match shared_budget {
            Some(b) => b,
            None => SemanticReplayMaterialBudget::new(1024 * 1024 * 1024)?,
        });
        let kernels = DirectKernelCache::load(&inner.provider)?;
        let native_work_sink =
            allocate_zeroed_publication::<u64>(&inner.provider, &inner.stream, 16)?;
        Ok(Self {
            inner,
            program: program.cloned().map(Arc::new),
            kernels,
            native_work_sink,
            slab_slots: [None, None],
            slab_owners: [None, None],
            slab_bytes: 0,
            active_slab_index: 0,
            feedback_intervention: DirectFeedbackIntervention::Real,
            feedback_alt_features: None,
            feedback_alt_validity: None,
            feedback_shuffle_perm: Vec::new(),
            segments: BTreeMap::new(),
            active_capture: None,
            retained_policies: BTreeMap::new(),
            direct_vjp_adjoint: None,
            next_segment_id: 1,
            saved_terminal_tokens: Vec::new(),
            saved_role_counts: [0; PUBLICATION_ROLE_COUNT],
            pending_table_suffix: None,
            pending_table_full: None,
            continuation_dir_suffix: None,
            continuation_dir_full: None,
            continuation_table_slot: None,
            standalone_policy: None,
            retention_anchor_buf: None,
            retention_anchor_lower_bound: None,
            retention_anchor_phase_start_generation: None,
        })
    }

    pub fn stream_ptr(&self) -> u64 {
        self.inner.stream.cu_stream() as u64
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.inner.stream
    }

    pub fn provider(&self) -> &Arc<CudaKernelProvider> {
        &self.inner.provider
    }

    pub fn resource_device_identity(&self) -> Result<([u8; 16], u64), SemanticTransitionError> {
        self.inner.resource_device_identity()
    }

    pub fn device_ordinal(&self) -> usize {
        self.inner.provider.device().ordinal()
    }

    pub fn model_catalogue_binding(&self) -> SemanticCatalogueBinding {
        self.inner.model_catalogue_binding()
    }

    pub fn binding(&self) -> SemanticCatalogueBinding {
        self.inner.binding()
    }

    pub fn policy_support_layout(
        &self,
    ) -> Result<(Vec<std::ops::Range<usize>>, usize), SemanticTransitionError> {
        self.inner.policy_support_layout()
    }

    pub fn policy_layout(&self) -> Result<SemanticPolicyLayout, SemanticTransitionError> {
        self.inner.policy_layout()
    }

    pub fn feedback_schema(&self) -> Result<SemanticFeedbackSchema, SemanticTransitionError> {
        self.inner.feedback_schema()
    }

    pub fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    pub fn active_slab_index(&self) -> usize {
        self.active_slab_index
    }

    pub fn candidate_slab_index(&self) -> Option<usize> {
        if self.slab_owners[1].is_some() {
            Some(1 - self.active_slab_index)
        } else {
            None
        }
    }

    /// Export a zero-copy 1D `uint8` DLPack capsule pointing directly at `slab[slab_index]`.
    pub fn export_slab_dlpack(
        &self,
        slab_index: usize,
    ) -> Result<DlpackManagedTensor, SemanticTransitionError> {
        if slab_index > 1 {
            return Err(publication_input_error("slab index must be 0 or 1"));
        }
        let owner = self.slab_owners[slab_index]
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let view = owner.allocation.view();
        let len =
            i64::try_from(view.len()).map_err(|_| SemanticTransitionError::GenerationExhausted)?;
        Ok(export_owned_allocation(
            view,
            vec![len],
            vec![1],
            (1, 8),
            self.device_ordinal() as i32,
            Arc::clone(&self.inner.publication_issuer),
            Some(Arc::clone(storage)),
            None,
            Some(Arc::clone(owner) as Arc<dyn Send + Sync>),
        ))
    }

    fn bind_rule_library_input(
        &mut self,
        input: DirectRuleLibraryInput,
    ) -> Result<Arc<SemanticEvaluationRuleLibrary>, SemanticTransitionError> {
        if let Some(existing) = self.inner.evaluation_rule_library() {
            if existing.digest() != input.digest
                || existing.declaration() != input.declaration_bytes.as_slice()
                || existing.rules() != input.rules.as_slice()
            {
                return Err(publication_input_error(
                    "task rule library differs from its original frozen context",
                ));
            }
            return Ok(existing);
        }
        if self.inner.replay_material_budget.is_none() {
            self.inner.replay_material_budget =
                Some(SemanticReplayMaterialBudget::new(1024 * 1024 * 1024)?);
        }
        let budget = self
            .inner
            .replay_material_budget
            .as_ref()
            .expect("initialized replay material budget")
            .clone();
        let (material, digest, rules) = input.into_retained_declaration(&budget)?;
        self.inner
            .bind_evaluation_rule_library(material, digest, rules)
    }

    /// Encode a canonical two-body `INSERT_RULE` action into the session's active
    /// global codebook categories (`[u64; 18]`), verified via `decoded_rule_insertion`.
    #[expect(clippy::too_many_arguments)]
    pub fn encode_rule_insertion(
        &self,
        head_pred: u32,
        head_vars: &[u32],
        body0_pred: u32,
        body0_vars: &[u32],
        body1_pred: u32,
        body1_vars: &[u32],
        block_ordinal: u32,
    ) -> Result<[u64; 18], SemanticTransitionError> {
        let program = self
            .inner
            .task
            .as_ref()
            .and_then(|(task, _)| task.spec.program.editable_program())
            .or(self.program.as_deref())
            .ok_or_else(|| {
                publication_input_error(
                    "encode_rule_insertion requires a session with an editable program",
                )
            })?;
        let codebooks = &self.inner.codebooks;
        let mut choices = [0u32; 18];
        choices[0] = 1;
        choices[1] = 2;
        for (atom_index, (predicate, vars)) in [
            (head_pred, head_vars),
            (body0_pred, body0_vars),
            (body1_pred, body1_vars),
        ]
        .into_iter()
        .enumerate()
        {
            if !(1..=2).contains(&vars.len()) {
                return Err(publication_input_error(
                    "rule insertion atoms require arity 1 or 2",
                ));
            }
            let arity = vars.len() as u32;
            if program.predicate_arities.get(predicate as usize) != Some(&arity) {
                return Err(publication_input_error(
                    "rule insertion predicate or arity is not in the bound program",
                ));
            }
            let pred_field = (2 + atom_index) as u32;
            let entries = if atom_index == 0 {
                &codebooks.targets
            } else {
                &codebooks.operands
            };
            let entry = entries
                .iter()
                .position(|descriptor| {
                    matches!(
                        descriptor,
                        SemanticActionDescriptor::RulePredicate {
                            predicate: p,
                            arity: a
                        } if *p == predicate && *a == arity
                    )
                })
                .ok_or(SemanticTransitionError::ObservationMismatch)?;
            choices[pred_field as usize] = codebooks
                .global_category(pred_field, entry)
                .ok_or(SemanticTransitionError::ObservationMismatch)?;
            for (argument, &var_index) in vars.iter().enumerate() {
                if var_index >= 4 {
                    return Err(publication_input_error(
                        "rule insertion variables must be in 0..4",
                    ));
                }
                let var_field = (5 + 2 * atom_index + argument) as u32;
                let entry = codebooks
                    .operands
                    .iter()
                    .position(|descriptor| {
                        matches!(
                            descriptor,
                            SemanticActionDescriptor::RuleVariable { index } if *index == var_index
                        )
                    })
                    .ok_or(SemanticTransitionError::ObservationMismatch)?;
                choices[var_field as usize] = codebooks
                    .global_category(var_field, entry)
                    .ok_or(SemanticTransitionError::ObservationMismatch)?;
            }
        }
        let target_block = program
            .image
            .local_block_begin
            .checked_add(block_ordinal)
            .ok_or_else(|| publication_input_error("rule insertion block_ordinal overflow"))?;
        let local_leaf_begin = program.image.local_leaf_begin as usize;
        let local_effect = program
            .image
            .leaves
            .get(local_leaf_begin..)
            .and_then(|leaves| {
                leaves
                    .iter()
                    .position(|leaf| *leaf == crate::SemanticProgramLeaf::RuleBlock(target_block))
            })
            .ok_or_else(|| {
                publication_input_error(
                    "rule insertion block_ordinal has no local RuleBlock leaf in program image",
                )
            })?;
        let leaf_entry = codebooks
            .leaves
            .iter()
            .position(|descriptor| {
                matches!(
                    descriptor,
                    SemanticActionDescriptor::ProgramLeaf { effect } if *effect == local_effect as u32
                )
            })
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        choices[17] = codebooks
            .global_category(17, leaf_entry)
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let decoded = codebooks.decoded_rule_insertion(program, &choices)?;
        if decoded.block != target_block {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        Ok(choices.map(u64::from))
    }

    /// Bind task evaluation specification directly on GPU.
    pub fn observe_cold_task_content(
        &mut self,
        spec: &SemanticTaskEvaluationSpec,
        rule_library: Option<DirectRuleLibraryInput>,
    ) -> Result<(SemanticTaskContentIdentity, Vec<crate::SemanticTruth>), SemanticTransitionError>
    {
        if self.inner.replay_material_budget.is_none() {
            self.inner.replay_material_budget =
                Some(SemanticReplayMaterialBudget::new(1024 * 1024 * 1024)?);
        }
        if let Some(lib_input) = rule_library {
            self.bind_rule_library_input(lib_input)?;
        }
        self.inner.observe_cold_task_content(
            &spec.statement_records,
            &spec.allowed_support_records,
            spec.program.as_ref(),
            &spec.task_ground,
        )
    }

    pub fn freeze_model_contexts(
        sessions: &mut [&mut DirectSemanticSession],
    ) -> Result<SemanticCatalogueBinding, SemanticTransitionError> {
        let mut inners: Vec<&mut SemanticTransitionSession> =
            sessions.iter_mut().map(|s| &mut s.inner).collect();
        SemanticTransitionSession::freeze_direct_model_contexts(&mut inners)
    }

    pub fn frozen_model_context(
        &self,
    ) -> Result<Option<SemanticFrozenModelContext>, SemanticTransitionError> {
        self.inner.frozen_model_context()
    }

    pub fn task_epoch(&self) -> u64 {
        self.inner.task_epoch
    }

    pub fn bind_task(
        &mut self,
        mut spec: SemanticTaskEvaluationSpec,
        rule_library: Option<DirectRuleLibraryInput>,
    ) -> Result<Identity256, SemanticTransitionError> {
        if self.inner.replay_material_budget.is_none() {
            self.inner.replay_material_budget =
                Some(SemanticReplayMaterialBudget::new(1024 * 1024 * 1024)?);
        }
        if self.program.is_none() {
            if let Some(program) = spec.program.editable_program() {
                self.program = Some(Arc::new(program.clone()));
            }
        }
        if let Some(lib_input) = rule_library {
            let lib = self.bind_rule_library_input(lib_input)?;
            spec.rule_library = Some(lib);
        } else if spec.rule_library.is_none() {
            spec.rule_library = self.inner.evaluation_rule_library();
        }
        let observations = self.inner.task_observation_roots(&spec, None)?;
        let semantic_root = observations.roots().root_digest;
        drop(observations);

        let mut links = Sha256::new();
        links.update(b"xlog.direct-session.mandatory-links.v1\0");
        links.update(semantic_root.as_bytes());
        spec.task_ground
            .visit_requirement_words(|word| links.update(word.to_le_bytes()));
        let mandatory_links_root = Identity256::from_bytes(links.finalize().into());
        let mandatory_link_count = spec.task_ground.mandatory_edge_count()?.max(1);

        let mut authority = Sha256::new();
        authority.update(b"xlog.direct-session.goal-authority.v1\0");
        authority.update(semantic_root.as_bytes());
        authority.update(mandatory_links_root.as_bytes());
        let authority_root = Identity256::from_bytes(authority.finalize().into());

        let mut constraints = Sha256::new();
        constraints.update(b"xlog.direct-session.constraints.v1\0");
        constraints.update(semantic_root.as_bytes());
        constraints.update(authority_root.as_bytes());
        let constraints_root = Identity256::from_bytes(constraints.finalize().into());
        let constraint_count = (spec.task_ground.requirements().len() as u64).max(1);

        let goal_witness = SemanticTaskGoalWitness {
            semantic_root,
            authority_root,
            mandatory_links_root,
            constraints_root,
            mandatory_link_count,
            constraint_count,
        };
        let _eval_id = self.inner.bind_task_evaluation_direct(spec)?;
        self.inner.bind_task_goal_witness(goal_witness)
    }

    /// Bind training view arena (verified replay rows, 8 objective groups,
    /// 9 §7.3 coefficients, 5 canaries, optional replay-append queue).
    /// Build a `SemanticTrainingCanarySource` directly from this session's bound
    /// symbolic task observation (zero cold-task custody!).
    pub fn task_content(
        &self,
    ) -> Result<(SemanticTaskContentIdentity, Vec<crate::SemanticTruth>), SemanticTransitionError>
    {
        if let Some((task, _)) = self.inner.task.as_ref() {
            return Ok((
                task.content_identity(),
                task.observation.actual_truths.clone(),
            ));
        }
        if let Some(cold) = self.inner.cold_content.as_ref() {
            return Ok(cold.clone());
        }
        Err(SemanticTransitionError::NotBound)
    }

    pub fn structural_cost_descriptor(
        &self,
    ) -> Result<SemanticStructuralCostDescriptor, SemanticTransitionError> {
        let (task, _) = self
            .inner
            .task
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let qcount = u32::try_from(task.spec.statement_records.len())
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
        semantic_structural_cost_descriptor(task.spec.program.editable_program(), qcount)
    }

    pub fn training_canary_source(
        &self,
    ) -> Result<SemanticTrainingCanarySource, SemanticTransitionError> {
        let (task, _) = self
            .inner
            .task
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let admission = self
            .inner
            .graph
            .admission()
            .ok_or(SemanticTransitionError::NotBound)?;
        let mut statements = Vec::with_capacity(task.spec.statement_records.len());
        for (&record, &truth) in task
            .spec
            .statement_records
            .iter()
            .zip(task.observation.actual_truths.iter())
        {
            let key = admission
                .statement_key(record)
                .map_err(SemanticTransitionError::Semantic)?;
            statements.push((Identity256::from_bytes(*key.identity().as_bytes()), truth));
        }
        Ok(SemanticTrainingCanarySource::observed(
            task.content_identity(),
            statements,
            Arc::clone(self.inner.provider.memory()),
        ))
    }

    pub fn bind_training_arena(
        &mut self,
        rows: Vec<SemanticTrainingViewRow>,
        objective: Option<SemanticTrainingObjective>,
        canary_source: SemanticTrainingCanarySource,
        replay_capacity: Option<SemanticReplayAppendBinding>,
    ) -> Result<(), SemanticTransitionError> {
        self.inner.training_canary_source = Some(Arc::new(canary_source));
        if self.inner.publication.is_some() && self.inner.training_views.is_none() {
            if let Some(obj) = &objective {
                self.inner
                    .task_objective_law()
                    .ok_or(SemanticTransitionError::NotBound)?
                    .require_objective(obj)?;
            }
            let (task_identity, task_content, training_domain) = {
                let (binding, _) = self
                    .inner
                    .task
                    .as_ref()
                    .ok_or(SemanticTransitionError::NotBound)?;
                let dom = binding.spec.training_domain.clone().ok_or_else(|| {
                    publication_input_error(
                        "training arena requires its original pre-action input domain",
                    )
                })?;
                (binding.identity(), binding.content().0, dom)
            };
            #[cfg(feature = "semantic-policy")]
            let dma_allowance = self.inner.graph.cold_work_allowance();
            let arena = crate::semantic_training_view::SemanticTrainingViewArena::allocate_rows(
                &self.inner.provider,
                &self.inner.domain,
                rows,
                objective,
                &training_domain,
                task_identity,
                task_content,
                self.inner
                    .training_canary_source
                    .as_deref()
                    .ok_or(SemanticTransitionError::NotBound)?,
                replay_capacity,
                None,
                &mut self.inner.poisoned,
                #[cfg(feature = "semantic-policy")]
                dma_allowance.as_ref(),
            )?;
            self.inner.training_views = Some(arena);
            return Ok(());
        }
        self.inner
            .bind_training_view_arena_inner(rows, objective, replay_capacity, None)
    }

    /// Materialize the original verified training roster (rows + 8 groups +
    /// 9 §7.3 coefficients + 5 canaries) in place into the reserved GPU
    /// `SemanticTrainingViewArena` via `publication_command(op = 9)`.
    pub fn materialize_training_arena(
        &mut self,
        mut rows: Vec<SemanticTrainingViewRow>,
        objective: SemanticTrainingObjective,
    ) -> Result<DirectPublishedState, SemanticTransitionError> {
        if self.active_capture.is_some() {
            return Err(publication_input_error(
                "cannot materialize training arena during active segment capture",
            ));
        }
        self.inner
            .task_objective_law()
            .ok_or(SemanticTransitionError::NotBound)?
            .require_objective(&objective)?;
        if let Some(edit_group) = objective.groups.iter().find(|g| {
            g.kind == crate::semantic_training_view::SemanticTrainingObjectiveGroupKind::Edit
        }) {
            if self.inner.replay_material_budget.is_none() {
                self.inner.replay_material_budget =
                    Some(SemanticReplayMaterialBudget::new(256 * 1024 * 1024)?);
            }
            let budget = self
                .inner
                .replay_material_budget
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?;
            for &ord in &edit_group.row_ordinals {
                if let Some(row) = rows.get_mut(ord as usize) {
                    if row.basis
                        == crate::semantic_training_view::SemanticTrainingViewBasis::Episode
                        && row.edit_demonstration.is_none()
                    {
                        if let Some(origin) = row.origin {
                            let res = budget
                                .reserve_auxiliary(size_of::<
                                    crate::semantic_training_view::QualifiedEditDemonstration,
                                >() as u64)?;
                            row.edit_demonstration = Some(Arc::new(
                                crate::semantic_training_view::QualifiedEditDemonstration {
                                    roots: [
                                        origin.predecessor.logical_digest,
                                        origin.successor.logical_digest,
                                        row.content_identity,
                                        row.bytes_identity,
                                    ],
                                    origin,
                                    identity: row.identity,
                                    bytes_identity: row.bytes_identity,
                                    content_identity: row.content_identity,
                                    _reservation: res,
                                },
                            ));
                        }
                    }
                }
            }
        }
        let (task_identity, task_content) = {
            let (task, _) = self
                .inner
                .task
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?;
            (task.identity(), task.content().0)
        };
        let canary_source = self
            .inner
            .training_canary_source
            .as_deref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let arena = self
            .inner
            .training_views
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if Arc::strong_count(arena) != 1 || arena.replay_capacity().is_none() {
            return Err(publication_input_error(
                "training arena materialization requires an exclusive reserved arena",
            ));
        }
        let prepared = arena.prepare_materialization(
            rows,
            objective,
            task_identity,
            task_content,
            canary_source,
        )?;
        let mut packed = Vec::new();
        for bytes in [
            publication_abi_bytes(&prepared.descriptors),
            prepared.raw.clone(),
            publication_abi_bytes(&[prepared.objective]),
            publication_abi_bytes(&prepared.groups),
            publication_abi_bytes(&prepared.group_members),
            publication_abi_bytes(&prepared.canaries),
        ] {
            packed.extend_from_slice(&bytes);
        }
        #[cfg(feature = "semantic-policy")]
        packed.extend_from_slice(&publication_abi_bytes(&prepared.protected_members));

        let destinations = arena.materialization_destinations();
        let dest_bytes = destinations.iter().take(7).try_fold(0usize, |sum, d| {
            sum.checked_add(d.len())
                .ok_or(SemanticTransitionError::GenerationExhausted)
        })?;
        if packed.len() != dest_bytes {
            return Err(SemanticTransitionError::ObservationMismatch);
        }

        // Check whether the restored PublicationBank already sealed original_stage == 1.
        let mut already_materialized = false;
        if let Some(storage) = &self.inner.publication {
            let ctrl = sync_dtoh_vec::<PublicationControl>(
                &self.inner.stream,
                storage.control.device_ptr_value(),
                1,
            )?[0];
            let live_bank = (ctrl.word & 1) as usize;
            let live_ranges = sync_dtoh_vec::<PublicationRange>(
                &self.inner.stream,
                storage.directories[live_bank].device_ptr_value(),
                storage.bank_templates[live_bank].len(),
            )?;
            if let Some(r56) = live_ranges.iter().find(|r| r.role == 56 && r.index == 0) {
                if r56.length_bytes as usize
                    >= size_of::<crate::semantic_training_view::SemanticTrainingReplayAppendHeader>(
                    )
                {
                    let ptr = storage.allocations[r56.storage_slot as usize]
                        .slice()?
                        .device_ptr_value()
                        + r56.offset_bytes;
                    let hdr = sync_dtoh_vec::<
                        crate::semantic_training_view::SemanticTrainingReplayAppendHeader,
                    >(&self.inner.stream, ptr, 1)?[0];
                    if hdr.original_stage == 1 {
                        if hdr.original_count != prepared.initial_row_count as u64
                            || hdr.original_prefix_identity != prepared.prefix_identity
                        {
                            return Err(publication_input_error(
                                "restored training arena rows differ from checkpoint original_prefix_identity",
                            ));
                        }
                        already_materialized = true;
                    }
                }
            }
        }

        if already_materialized {
            let mut cursor = 0usize;
            for dest in destinations.iter().take(7) {
                let len = dest.len();
                if len > 0 {
                    sync_htod_slice(
                        &self.inner.stream,
                        &packed[cursor..cursor + len],
                        *dest.device_ptr(),
                    )?;
                }
                cursor += len;
            }
        } else {
            let src_buf = allocate_publication::<u8>(&self.inner.provider, packed.len().max(1))?;
            if !packed.is_empty() {
                sync_htod_slice(&self.inner.stream, &packed, src_buf.device_ptr_value())?;
            }
            let lease_buf = allocate_zeroed_publication::<PublicationLease>(
                &self.inner.provider,
                &self.inner.stream,
                1,
            )?;
            let input_buf = allocate_publication::<
                crate::semantic_training_view::TrainingOriginalMaterializationInput,
            >(&self.inner.provider, 1)?;
            let sink_ptr = self.native_work_sink.device_ptr_value();

            let acq_refusal = self.run_pub_cmd_raw(2, lease_buf.device_ptr_value(), sink_ptr)?;
            if acq_refusal != 0 {
                return Err(SemanticTransitionError::PublicationRefused {
                    status: acq_refusal,
                });
            }
            let mut input = crate::semantic_training_view::TrainingOriginalMaterializationInput {
                lease: lease_buf.device_ptr_value(),
                source: src_buf.device_ptr_value(),
                source_bytes: packed.len() as u64,
                destinations: [0; 7],
                lengths: [0; 7],
                original_count: prepared.initial_row_count as u64,
                original_prefix_identity: prepared.prefix_identity,
            };
            for (idx, dest) in destinations.iter().take(7).enumerate() {
                input.destinations[idx] = *dest.device_ptr();
                input.lengths[idx] = dest.len() as u64;
            }
            sync_htod_slice(&self.inner.stream, &[input], input_buf.device_ptr_value())?;
            let mat_refusal = self.run_pub_cmd_raw(9, input_buf.device_ptr_value(), sink_ptr)?;
            let _ = self.run_pub_cmd_raw(3, lease_buf.device_ptr_value(), sink_ptr);
            if mat_refusal != 0 {
                return Err(SemanticTransitionError::PublicationRefused {
                    status: mat_refusal,
                });
            }
        }
        let arena_mut = Arc::get_mut(
            self.inner
                .training_views
                .as_mut()
                .ok_or(SemanticTransitionError::NotBound)?,
        )
        .ok_or(SemanticTransitionError::ObservationMismatch)?;
        arena_mut.finish_materialization(prepared);
        self.published_state()
    }

    fn build_feedback_shuffle_perm(slots: usize, seed: u64) -> Vec<usize> {
        let mut perm: Vec<usize> = (0..slots).collect();
        let mut x = seed ^ 0x9E37_79B9_7F4A_7C15u64;
        for i in (1..slots).rev() {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let j = (z as usize) % (i + 1);
            perm.swap(i, j);
        }
        perm
    }

    fn ensure_shuffled_feedback_scratch(
        &mut self,
        slots: usize,
        width: usize,
        seed: u64,
    ) -> Result<(), SemanticTransitionError> {
        if self.feedback_shuffle_perm.len() != slots {
            self.feedback_shuffle_perm = Self::build_feedback_shuffle_perm(slots, seed);
        }
        let needed_features = slots
            .checked_mul(width)
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        if self
            .feedback_alt_features
            .as_ref()
            .is_none_or(|buf| buf.len() < needed_features)
        {
            self.feedback_alt_features = Some(allocate_publication::<f32>(
                &self.inner.provider,
                needed_features,
            )?);
        }
        if self
            .feedback_alt_validity
            .as_ref()
            .is_none_or(|buf| buf.len() < slots)
        {
            self.feedback_alt_validity =
                Some(allocate_publication::<u8>(&self.inner.provider, slots)?);
        }
        Ok(())
    }

    /// Configure scientific feedback ablation mode (`docs/design.md` §11).
    pub fn set_feedback_intervention(
        &mut self,
        intervention: DirectFeedbackIntervention,
    ) -> Result<(), SemanticTransitionError> {
        self.feedback_alt_features = None;
        self.feedback_alt_validity = None;
        self.feedback_shuffle_perm.clear();
        match &intervention {
            DirectFeedbackIntervention::Counterfactual { features, validity } => {
                let f_buf = allocate_publication::<f32>(&self.inner.provider, features.len())?;
                let v_buf = allocate_publication::<u8>(&self.inner.provider, validity.len())?;
                sync_htod_slice(&self.inner.stream, features, f_buf.device_ptr_value())?;
                sync_htod_slice(&self.inner.stream, validity, v_buf.device_ptr_value())?;
                self.feedback_alt_features = Some(f_buf);
                self.feedback_alt_validity = Some(v_buf);
            }
            DirectFeedbackIntervention::Shuffled { seed } => {
                let slots = self
                    .inner
                    .publication
                    .as_ref()
                    .map_or(64usize, |s| s.contract_value.feedback_capacity as usize);
                self.feedback_shuffle_perm = Self::build_feedback_shuffle_perm(slots, *seed);
                if self.inner.publication.is_some() {
                    if let Ok(statement_bytes) = self.inner.feedback_statement_bytes() {
                        if let Ok(schema) = SemanticFeedbackSchema::new(statement_bytes) {
                            self.ensure_shuffled_feedback_scratch(
                                slots,
                                schema.feature_width,
                                *seed,
                            )?;
                        }
                    }
                }
            }
            DirectFeedbackIntervention::Real | DirectFeedbackIntervention::DetachedZero => {}
        }
        self.feedback_intervention = intervention;
        Ok(())
    }

    /// Bind parent state using ONE contiguous packed GPU model slab (`slab[0]`),
    /// optionally pre-allocating a second contiguous ping-pong candidate slab (`slab[1]`).
    pub fn bind_parent_slab(
        &mut self,
        parent: SemanticParentBinding,
        allocate_candidate_slab: bool,
    ) -> Result<DirectPublishedState, SemanticTransitionError> {
        self.bind_parent_slab_inner(parent, None, allocate_candidate_slab)
    }

    /// Zero-copy model slab handoff from source session into target session.
    ///
    /// Preserves the source session's phase retention anchor state across task-session
    /// handoffs: validates any GPU-resident `SemanticRetentionAnchorRecord` against the
    /// source `original_instance`, rebinds its `phase_instance` (and recomputes its
    /// FIPS 180-4 SHA-256 `seal` when `abi == 1`) to the target's fresh `original_instance`,
    /// uploads it to the target GPU sidecar buffer, and preserves `retention_anchor_lower_bound`
    /// and `retention_anchor_phase_start_generation` verbatim.
    pub fn handoff_model_context(
        &self,
        target: &mut DirectSemanticSession,
        target_parent: SemanticParentBinding,
        allocate_candidate_slab: bool,
    ) -> Result<DirectPublishedState, SemanticTransitionError> {
        if self.active_capture.is_some() {
            return Err(publication_input_error(
                "cannot hand off model context during active segment capture",
            ));
        }
        let active_owner = self.slab_owners[self.active_slab_index]
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let src_storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        self.inner
            .stream
            .synchronize()
            .map_err(|e| runtime_error("sync source stream before handoff_model_context", e))?;
        let src_ctrl = sync_dtoh_vec::<PublicationControl>(
            &self.inner.stream,
            src_storage.control.device_ptr_value(),
            1,
        )?[0];
        let src_active_bank = (src_ctrl.word & 1) as usize;
        let src_bank = sync_dtoh_vec::<PublicationBank>(
            &self.inner.stream,
            src_storage.banks[src_active_bank].device_ptr_value(),
            1,
        )?[0];
        let src_orig_words = identity_words(*src_bank.header.original_instance.as_bytes());
        let src_model_gen = src_bank.header.model_generation;
        let src_anchor = if let Some(buf) = &self.retention_anchor_buf {
            Some(
                sync_dtoh_vec::<SemanticRetentionAnchorRecord>(
                    &self.inner.stream,
                    buf.device_ptr_value(),
                    1,
                )?[0],
            )
        } else {
            None
        };
        // Pre-validate source anchor integrity before mutating target publication state.
        let _ = rebind_retention_anchor_for_handoff(
            self.retention_anchor_lower_bound,
            self.retention_anchor_phase_start_generation,
            src_anchor,
            src_orig_words,
            src_model_gen,
            src_orig_words,
            target_parent.model_generation,
        )?;
        let published = target.bind_parent_slab_inner(
            target_parent,
            Some(Arc::clone(active_owner)),
            allocate_candidate_slab,
        )?;
        let dst_orig_words = identity_words(*published.original_instance.as_bytes());
        let (dst_lower, dst_start_gen, dst_anchor) = rebind_retention_anchor_for_handoff(
            self.retention_anchor_lower_bound,
            self.retention_anchor_phase_start_generation,
            src_anchor,
            src_orig_words,
            src_model_gen,
            dst_orig_words,
            published.model_generation,
        )?;
        target.retention_anchor_phase_start_generation = dst_start_gen;
        target.retention_anchor_lower_bound = dst_lower;
        if let Some(rebound) = dst_anchor {
            let buf = allocate_zeroed_publication::<SemanticRetentionAnchorRecord>(
                &target.inner.provider,
                &target.inner.stream,
                1,
            )?;
            sync_htod_slice(&target.inner.stream, &[rebound], buf.device_ptr_value())?;
            target.retention_anchor_buf = Some(buf);
        } else {
            target.retention_anchor_buf = None;
        }
        Ok(published)
    }

    fn bind_parent_slab_inner(
        &mut self,
        mut parent: SemanticParentBinding,
        shared_slab_owner: Option<Arc<ModelGenerationOwner>>,
        allocate_candidate_slab: bool,
    ) -> Result<DirectPublishedState, SemanticTransitionError> {
        if self.inner.publication.is_some() {
            return Err(publication_input_error(
                "DirectSemanticSession already owns a canonical publication instance",
            ));
        }
        let tensor_count = parent.tensors.len();
        let mut producers = std::mem::take(&mut parent.tensors);
        producers.append(&mut parent.model_memory.allocations);
        let producers = complete_tensor_handoff(&self.inner.provider, producers)?;
        let mut tensors = prepare_semantic_tensors(&self.inner.provider, producers)?;
        let allocations = tensors.split_off(tensor_count);
        if allocations.len() != 1 {
            return Err(publication_input_error(
                "DirectSemanticSession requires exactly 1 contiguous packed model slab",
            ));
        }
        let model_memory = prepare_model_memory(
            &allocations,
            std::mem::take(&mut parent.model_memory.storages),
            std::mem::take(&mut parent.model_memory.views),
            &tensors,
        )?;
        let slab_bytes = usize::try_from(model_memory.allocation_bytes[0])
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?;

        let task_identity = self
            .inner
            .task_evaluation_identity()
            .ok_or(SemanticTransitionError::NotBound)?;
        if parent.authority_generation != self.inner.task_epoch {
            return Err(publication_input_error(
                "parent authority generation differs from the retained task import",
            ));
        }
        if let Some(binding) = parent.nonterminal_intent {
            binding.validate(parent.prefix_capacity)?;
        }
        parent.records.extend(initial_intent_records(
            &parent.intent_effect,
            parent.intent_entry_capacity,
            parent.intent_payload_capacity_bytes,
            parent.final_intent_payload_bytes,
        )?);
        parent.records.push(initial_acknowledgement_record(
            parent.intent_entry_capacity,
            parent.acknowledgement_payload_capacity_bytes,
            parent.intent_payload_capacity_bytes,
            parent.intent_effect.len(),
        )?);
        let mut role_counts = [1; PUBLICATION_ROLE_COUNT];
        role_counts[..55].copy_from_slice(&parent.role_counts);
        validate_parent_records(&parent, &tensors, &role_counts)?;
        parent.records.extend(initial_replay_append_records(
            parent.replay_append.as_ref(),
            self.inner.training_views.as_deref(),
        )?);
        let ground_layout = self
            .inner
            .task_ground
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?
            .layout;
        parent.records.push(SemanticStateRecord {
            role: SemanticStateRole::TaskGround,
            index: 0,
            bytes: ground_layout.initial_bytes(
                self.inner
                    .task
                    .as_ref()
                    .and_then(|(task, _)| task.spec.program.editable_program()),
                self.inner
                    .task
                    .as_ref()
                    .and_then(|(task, _)| task.program_image_owner()),
            )?,
            capacity_bytes: ground_layout.bytes,
        });
        parent.records.extend(
            self.inner
                .task
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?
                .0
                .spec
                .semantic_context
                .initial_records(),
        );

        let mut layouts = BTreeMap::new();
        let mut plans = Vec::new();
        for tensor in tensors {
            let layout = if matches!(tensor.layout.role, 18..=25) {
                tensor.layout
            } else if matches!(tensor.layout.role, 4 | 5) {
                prefix_capacity_layout(tensor.layout, parent.prefix_capacity)?
            } else {
                canonical_tensor_layout(tensor.layout)?
            };
            let bytes = tensor_layout_bytes(&layout)?;
            if bytes == 0 && !empty_model_tensor_layout(&layout) {
                return Err(publication_input_error(
                    "non-active tensor destination has no owned extent",
                ));
            }
            layouts.insert((layout.role, layout.index), layout);
            let capacity = if matches!(layout.role, 18..=25) {
                let (allocation, offset) = model_memory.location(layout.role, layout.index)?;
                model_memory.allocation_bytes[allocation] as usize - offset
            } else {
                bytes
            };
            plans.push(PublicationAllocationPlan {
                role: layout.role,
                index: layout.index,
                capacity,
                length: bytes,
                logical_begin: tensor.logical_begin,
                logical_end: tensor.logical_end,
                payload: if matches!(layout.role, 18..=25) {
                    PublicationPayload::Uncomputed
                } else {
                    PublicationPayload::Tensor(tensor)
                },
            });
        }
        for layout in &parent.active_layouts {
            let layout = canonical_tensor_layout(*layout)?;
            let bytes = tensor_layout_bytes(&layout)?;
            layouts.insert((layout.role, layout.index), layout);
            plans.push(PublicationAllocationPlan {
                role: layout.role,
                index: layout.index,
                capacity: bytes,
                length: 0,
                logical_begin: 0,
                logical_end: 0,
                payload: PublicationPayload::Uncomputed,
            });
        }
        for record in &parent.records {
            plans.push(PublicationAllocationPlan {
                role: record.role as u64,
                index: record.index,
                capacity: record.capacity_bytes,
                length: record.bytes.len(),
                logical_begin: 0,
                logical_end: if record.role == SemanticStateRole::TokenProvenanceRecords {
                    parent.provenance_records
                } else {
                    0
                },
                payload: PublicationPayload::Metadata(record.bytes.clone().into()),
            });
        }
        let feedback_statements = self
            .inner
            .feedback_statement_bytes()?
            .into_iter()
            .enumerate()
            .map(|(index, statement)| {
                (
                    SemanticStateRole::FeedbackStatements as u64,
                    index as u64,
                    statement.to_vec(),
                    statement.len(),
                    0,
                )
            });
        let layout_rows: Vec<_> = layouts.values().copied().collect();
        let prefix_capacity = usize::try_from(parent.prefix_capacity)
            .ok()
            .and_then(|n| n.checked_mul(size_of::<SemanticTextSlot>()))
            .ok_or_else(|| publication_input_error("prefix source capacity overflow"))?;
        let feedback_capacity = usize::try_from(parent.feedback_capacity)
            .ok()
            .and_then(|n| n.checked_mul(size_of::<RawFeedbackRecord>()))
            .ok_or_else(|| publication_input_error("feedback capacity overflow"))?;
        for (role, index, bytes, capacity, end) in [
            (
                1,
                0,
                publication_abi_bytes(&parent.prefix),
                prefix_capacity,
                parent.prefix.len() as u64,
            ),
            (3, 0, vec![0; 32], 32, 0),
            (
                14,
                0,
                vec![0; size_of::<CompletionCoverage>()],
                size_of::<CompletionCoverage>(),
                0,
            ),
            (15, 0, vec![0; feedback_capacity], feedback_capacity, 0),
            (
                33,
                0,
                vec![0; size_of::<AttemptReceipt>()],
                size_of::<AttemptReceipt>(),
                0,
            ),
            (
                47,
                0,
                include_bytes!("../semantic_action_catalogue_v1.def").to_vec(),
                include_bytes!("../semantic_action_catalogue_v1.def").len(),
                0,
            ),
            (
                48,
                0,
                publication_abi_bytes(&self.inner.codebooks.words),
                self.inner.codebooks.words.len() * 8,
                0,
            ),
            (
                55,
                0,
                tensor_table_bytes(&layout_rows, false, &[])?,
                tensor_table_capacity(layout_rows.len(), 32 + parent.feedback_capacity)?,
                0,
            ),
        ]
        .into_iter()
        .chain(feedback_statements)
        {
            plans.push(PublicationAllocationPlan {
                role,
                index,
                capacity,
                length: bytes.len(),
                logical_begin: 0,
                logical_end: end,
                payload: PublicationPayload::Metadata(bytes.into()),
            });
        }
        let mut instance_bytes = [0u8; 32];
        getrandom::fill(&mut instance_bytes)
            .map_err(|error| runtime_error("publication instance entropy", error))?;
        let instance = Identity256::from_bytes(instance_bytes);
        let (
            replay_row_capacity,
            replay_original_slot_boundary,
            replay_raw_capacity_bytes,
            replay_payload_capacity_bytes,
        ) = if let Some(binding) = &parent.replay_append {
            let arena = self
                .inner
                .training_views
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?;
            (
                u64::try_from(binding.row_capacity)
                    .map_err(|_| publication_input_error("replay row capacity exceeds u64"))?,
                u64::try_from(arena.original_slot_boundary()).map_err(|_| {
                    publication_input_error("original replay slot boundary exceeds u64")
                })?,
                u64::try_from(binding.raw_byte_capacity)
                    .map_err(|_| publication_input_error("replay raw capacity exceeds u64"))?,
                u64::try_from(binding.payload_capacity_bytes)
                    .map_err(|_| publication_input_error("replay payload capacity exceeds u64"))?,
            )
        } else {
            (0, 0, 0, 0)
        };
        let contract = PublicationContract {
            abi: 1,
            range_capacity: plans.len() as u64 + 1,
            prefix_capacity: parent.prefix_capacity,
            window_capacity: 32,
            feedback_capacity: parent.feedback_capacity,
            max_position: parent.max_position,
            pad_token: parent.pad_token,
            terminal_token_count: parent.terminal_tokens.len() as u64,
            final_intent_payload_bytes: parent.final_intent_payload_bytes,
            nonterminal_intent_mode: u64::from(parent.nonterminal_intent.is_some()),
            nonterminal_intent_plan_digest: parent
                .nonterminal_intent
                .map_or(Identity256::default(), |binding| binding.plan_digest),
            nonterminal_intent_prefix_begin: parent
                .nonterminal_intent
                .map_or(0, |binding| binding.candidate_prefix_begin),
            nonterminal_intent_prefix_end: parent
                .nonterminal_intent
                .map_or(0, |binding| binding.candidate_prefix_end),
            replay_row_capacity,
            replay_original_slot_boundary,
            replay_raw_capacity_bytes,
            replay_payload_capacity_bytes,
            replay_metadata_bytes: parent
                .replay_append
                .as_ref()
                .map_or(0, |binding| binding.metadata_bytes),
            replay_max_material_bytes: parent
                .replay_append
                .as_ref()
                .map_or(0, |binding| binding.max_material_bytes),
            replay_total_material_bytes: parent
                .replay_append
                .as_ref()
                .map_or(0, |binding| binding.total_material_bytes),
            replay_max_evidence_bytes: parent
                .replay_append
                .as_ref()
                .map_or(0, |binding| binding.max_evidence_bytes),
            model_generation: parent.model_generation,
            replay_reservation_identity: crate::semantic_training_view::replay_reservation_identity(
                parent.replay_append.as_ref(),
                self.inner.task_training_domain(),
            ),
            policy_generation: parent.policy_generation,
            authority_generation: parent.authority_generation,
            semantic_owner: self.inner.graph.transition_arena()[1],
            task_identity,
            topology_identity: parent.topology_identity,
            table_identity: parent.table_identity,
            model_contract_layout: parent.model_contract_layout,
            role_count: PUBLICATION_ROLE_COUNT as u64,
            ..PublicationContract::default()
        };
        let runtime = initial_runtime_contract_record(
            contract,
            &role_counts,
            &parent.terminal_tokens,
            &layouts,
            plans
                .iter()
                .map(|plan| (plan.role, plan.index, plan.capacity))
                .collect(),
            &parent.model_numerical_mode,
            &model_memory,
        )?;
        plans.push(PublicationAllocationPlan {
            role: runtime.role as u64,
            index: runtime.index,
            capacity: runtime.capacity_bytes,
            length: runtime.bytes.len(),
            logical_begin: 0,
            logical_end: 0,
            payload: PublicationPayload::Metadata(runtime.bytes.into()),
        });
        plans.sort_by_key(|plan| (plan.role, plan.index));
        let model_geometry_digest = model_memory.digest(&layouts)?;
        let model_payloads = allocations
            .into_iter()
            .map(PublicationPayload::Tensor)
            .collect::<Vec<_>>();
        let shared_slice = shared_slab_owner.map(|owner| [owner]);
        let retained_models = shared_slice
            .as_ref()
            .map(|slice| RestoredModelOwners::Continuation(slice.as_slice()));

        let (mut storage, uploads, mut model_owners) = PublicationStorage::allocate(
            &self.inner.provider,
            &plans,
            layouts,
            model_memory,
            &model_payloads,
            contract,
            &parent.terminal_tokens,
            instance,
            retained_models,
            None,
        )?;

        let slab0_owner = model_owners
            .get(&0)
            .cloned()
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let mut candidate_slot = None;
        let mut slab1_owner = None;
        if allocate_candidate_slab {
            let cand_slice = allocate_publication::<u8>(&self.inner.provider, slab_bytes)?;
            let cand_owner = ModelGenerationOwner::numerical(cand_slice);
            let slot = storage.allocations.len();
            storage
                .allocations
                .push(PublicationAllocation::model(&cand_owner));
            storage.storage =
                allocate_publication(&self.inner.provider, storage.allocations.len())?;
            storage.model_generations[0].push(slot);
            model_owners.insert(slot, Arc::clone(&cand_owner));
            candidate_slot = Some(slot);
            slab1_owner = Some(cand_owner);
        }

        let extents = self.inner.base_snapshot.extents();
        let header = PublicationHeader {
            instance,
            original_instance: instance,
            ring_head: parent.ring_head,
            prefix_extent: parent.prefix.len() as u64,
            semantic_owner: self.inner.graph.transition_arena()[1],
            semantic_slot: u64::from(self.inner.root.slot()),
            semantic_generation: self.inner.root.generation(),
            semantic_digest: Identity256::from_bytes(*self.inner.base_snapshot.digest().as_bytes()),
            semantic_extents: [
                u64::from(extents.statements()),
                u64::from(extents.supports()),
                u64::from(extents.versions()),
            ],
            model_generation: parent.model_generation,
            neural_generation: parent.neural_generation,
            cache_generation: parent.cache_generation,
            authority_generation: parent.authority_generation,
            fuel: parent.fuel,
            proposal: u64::from(parent.rng.proposal),
            stream_serial: parent.rng.stream_serial,
            family_id: u64::from(parent.rng.family_id),
            training_cursor: parent.training_cursor,
            training_rng: parent.training_rng,
            range_count: contract.range_capacity,
            model_geometry_digest,
            ..PublicationHeader::default()
        };
        let state = DeviceState {
            model_generation: parent.rng.model_generation,
            family_id: u32::from(parent.rng.family_id),
            stream_serial: parent.rng.stream_serial,
            next_proposal: u64::from(parent.rng.proposal),
            catalogue_generation: self.inner.binding().generation,
            catalogue_digest: Identity256::from_bytes(CATALOGUE_DIGEST),
            binding_digest: self.inner.binding().digest,
            ..DeviceState::default()
        };
        let bank = PublicationBank {
            header,
            source: parent.source,
            state,
            receipts: [SemanticTransitionReceipt::default(); COMPONENT_COUNT],
        };

        let storage = Arc::new(storage);
        self.upload_and_initialize_publication(
            Arc::clone(&storage),
            &uploads,
            bank,
            &parent.terminal_tokens,
            &role_counts,
            parent.rng,
            1,
        )?;
        self.inner.model_owners = model_owners;
        self.inner.bind_training_publication()?;
        self.slab_slots = [Some(0), candidate_slot];
        self.slab_owners = [Some(slab0_owner), slab1_owner];
        self.slab_bytes = slab_bytes;
        self.active_slab_index = 0;
        self.saved_terminal_tokens = parent.terminal_tokens;
        self.saved_role_counts = role_counts;
        self.published_state()
    }

    #[expect(clippy::too_many_arguments)]
    fn upload_and_initialize_publication(
        &mut self,
        storage: Arc<PublicationStorage>,
        uploads: &[(usize, PublicationPayload)],
        bank: PublicationBank,
        terminal_tokens: &[u64],
        role_counts: &[u64; PUBLICATION_ROLE_COUNT],
        rng: SemanticRngBinding,
        operation: u64,
    ) -> Result<(), SemanticTransitionError> {
        let stream = Arc::clone(&self.inner.stream);
        for (slot, payload) in uploads {
            let dst_slice = storage.allocations[*slot].slice()?;
            let dst_ptr = dst_slice.device_ptr_value();
            match payload {
                PublicationPayload::Uncomputed => {}
                PublicationPayload::Metadata(bytes) => {
                    async_htod_slice(&stream, bytes.as_ref(), dst_ptr)?;
                }
                PublicationPayload::Tensor(tensor) => {
                    let dst_layout = storage
                        .layouts
                        .get(&(tensor.layout.role, tensor.layout.index));
                    let src_limit = tensor.source.as_ref().map_or(0, DeviceMemoryView::len);
                    let (needs_zero, copy_chunks) = publication_tensor_copy_plan(
                        &tensor.layout,
                        dst_layout,
                        src_limit,
                        dst_slice.len(),
                    )?;
                    if needs_zero {
                        async_memset_zero(&stream, dst_ptr, dst_slice.len())?;
                    }
                    for (src_off, dst_off, chunk) in copy_chunks {
                        let src = tensor
                            .data
                            .checked_add(src_off)
                            .ok_or(SemanticTransitionError::ObservationMismatch)?;
                        let dst = dst_ptr
                            .checked_add(dst_off)
                            .ok_or(SemanticTransitionError::ObservationMismatch)?;
                        async_dtod(&stream, dst, src, chunk)?;
                    }
                }
            }
        }
        for destination in &storage.banks {
            async_htod_slice(&stream, &[bank], destination.device_ptr_value())?;
        }
        for index in 0..2 {
            async_htod_slice(
                &stream,
                &storage.bank_templates[index],
                storage.directories[index].device_ptr_value(),
            )?;
        }
        let entries: Vec<PublicationStorageEntry> = storage
            .allocations
            .iter()
            .map(PublicationAllocation::entry)
            .collect();
        async_htod_slice(&stream, &entries, storage.storage.device_ptr_value())?;
        async_htod_slice(
            &stream,
            &[storage.contract_value],
            storage.contract.device_ptr_value(),
        )?;
        if !terminal_tokens.is_empty() {
            async_htod_slice(
                &stream,
                terminal_tokens,
                storage.terminals.device_ptr_value(),
            )?;
        }
        let counts: Vec<PublicationRoleCount> = role_counts
            .iter()
            .enumerate()
            .map(|(idx, &count)| PublicationRoleCount {
                role: idx as u64 + 1,
                count,
            })
            .collect();
        async_htod_slice(&stream, &counts, storage.role_counts.device_ptr_value())?;
        let pending = PendingContinuation {
            abi: 1,
            ranges: storage.continuation_directory.device_ptr_value(),
            range_count: storage.continuation_templates.len() as u64,
            ..PendingContinuation::default()
        };
        async_htod_slice(&stream, &[pending], storage.continuation.device_ptr_value())?;
        if !storage.continuation_templates.is_empty() {
            async_htod_slice(
                &stream,
                &storage.continuation_templates,
                storage.continuation_directory.device_ptr_value(),
            )?;
        }
        // Pre-build both Proposal/Recompute (32-row suffix role 4/5) and Update/Control
        // (full prefix_capacity role 4/5) pending tensor tables & continuation directories
        // on GPU during cold init so resident segments switch via pure D2D with ZERO HtoD.
        let suffix_layouts = storage
            .layouts
            .values()
            .filter(|layout| continuation_role(layout.role))
            .map(|layout| continuation_capacity_layout(*layout))
            .collect::<Result<Vec<_>, _>>()?;
        let full_layouts = storage
            .layouts
            .values()
            .filter(|layout| continuation_role(layout.role))
            .map(|layout| continuation_allocation_layout(*layout))
            .collect::<Result<Vec<_>, _>>()?;
        let suffix_table_bytes = tensor_table_bytes(&suffix_layouts, true, &[])?;
        let full_table_bytes = tensor_table_bytes(&full_layouts, true, &[])?;
        let suffix_table_dev =
            allocate_publication::<u8>(&self.inner.provider, suffix_table_bytes.len().max(1))?;
        let full_table_dev =
            allocate_publication::<u8>(&self.inner.provider, full_table_bytes.len().max(1))?;
        if !suffix_table_bytes.is_empty() {
            async_htod_slice(
                &stream,
                &suffix_table_bytes,
                suffix_table_dev.device_ptr_value(),
            )?;
        }
        if !full_table_bytes.is_empty() {
            async_htod_slice(
                &stream,
                &full_table_bytes,
                full_table_dev.device_ptr_value(),
            )?;
        }
        let mut dir_suffix_host = storage.continuation_templates.clone();
        let mut dir_full_host = storage.continuation_templates.clone();
        let mut table_slot = None;
        for (rs, rf) in dir_suffix_host.iter_mut().zip(dir_full_host.iter_mut()) {
            if rs.role == 55 {
                rs.length_bytes = suffix_table_bytes.len() as u64;
                rf.length_bytes = full_table_bytes.len() as u64;
                table_slot = Some(rs.storage_slot as usize);
            } else if matches!(rs.role, 4 | 5) {
                if let Some(model_layout) = storage.layouts.get(&(rs.role, rs.index)) {
                    rs.length_bytes =
                        tensor_layout_bytes(&continuation_capacity_layout(*model_layout)?)? as u64;
                    rf.length_bytes =
                        tensor_layout_bytes(&continuation_allocation_layout(*model_layout)?)?
                            as u64;
                }
            }
        }
        let dir_suffix_dev = allocate_publication::<PublicationRange>(
            &self.inner.provider,
            dir_suffix_host.len().max(1),
        )?;
        let dir_full_dev = allocate_publication::<PublicationRange>(
            &self.inner.provider,
            dir_full_host.len().max(1),
        )?;
        if !dir_suffix_host.is_empty() {
            async_htod_slice(&stream, &dir_suffix_host, dir_suffix_dev.device_ptr_value())?;
            async_htod_slice(&stream, &dir_full_host, dir_full_dev.device_ptr_value())?;
        }
        self.pending_table_suffix = Some(suffix_table_dev);
        self.pending_table_full = Some(full_table_dev);
        self.continuation_dir_suffix = Some(dir_suffix_dev);
        self.continuation_dir_full = Some(dir_full_dev);
        self.continuation_table_slot = table_slot;
        let control = PublicationControl {
            abi: 1,
            instance: storage.instance,
            banks: storage.banks.each_ref().map(|b| b.device_ptr_value()),
            directories: storage.directories.each_ref().map(|d| d.device_ptr_value()),
            storage: storage.storage.device_ptr_value(),
            storage_count: storage.allocations.len() as u64,
            contract: storage.contract.device_ptr_value(),
            continuation: storage.continuation.device_ptr_value(),
            ..PublicationControl::default()
        };
        async_htod_slice(&stream, &[control], storage.control.device_ptr_value())?;
        let binding = self.inner.binding();
        let dev_state = DeviceState {
            model_generation: rng.model_generation,
            family_id: u32::from(rng.family_id),
            stream_serial: rng.stream_serial,
            proposal: bank.state.proposal,
            next_proposal: u64::from(rng.proposal),
            catalogue_generation: binding.generation,
            catalogue_digest: Identity256::from_bytes(CATALOGUE_DIGEST),
            binding_digest: binding.digest,
            ..DeviceState::default()
        };
        async_htod_slice(&stream, &[dev_state], self.inner.state.device_ptr_value())?;
        stream
            .synchronize()
            .map_err(|e| runtime_error("sync before publication_command", e))?;

        self.inner.publication = Some(Arc::clone(&storage));
        self.inner.publication_uploads.clear();
        self.inner.publication_command(operation, None)?;
        let ctrl_after =
            sync_dtoh_vec::<PublicationControl>(&stream, storage.control.device_ptr_value(), 1)?[0];
        if ctrl_after.refusal != 0 {
            return Err(SemanticTransitionError::PublicationRefused {
                status: ctrl_after.refusal,
            });
        }
        self.inner.rng = Some(rng);
        self.inner.next_proposal = u64::from(rng.proposal);
        if operation != 4 {
            self.retention_anchor_phase_start_generation = Some(bank.header.model_generation);
            self.retention_anchor_buf = None;
            self.retention_anchor_lower_bound = None;
        }
        Ok(())
    }

    /// Configure the optional dual retention canary barrier (`canary.kind == 2`).
    ///
    /// - `None`: disables cumulative anchor enforcement (preserves step-only behavior).
    ///   An already-sealed GPU anchor for the current phase is retained untouched so
    ///   re-enabling within the same phase cannot reset the anchor.
    /// - `Some(lower_bound)`: enables cumulative anchor floor enforcement
    ///   `(candidate_correct - anchor_correct) / retention_denominator >= lower_bound`
    ///   alongside the existing step-to-step bounds.
    ///   - If a valid sealed anchor already exists for the active `original_instance`
    ///     (for example after `restore_checkpoint` on a `v2` checkpoint), it is preserved
    ///     verbatim and only `lower_bound` is updated.
    ///   - Otherwise, an unsealed (`abi == 0`) GPU sidecar record is initialized only when
    ///     the session is still at `phase_start_generation` (fresh start or right after
    ///     `transition_learning_phase`), and the first `Update` seals it on GPU with SHA-256.
    ///   - Attempting to enable an unsealed anchor mid-phase (including after restoring a
    ///     `v1` checkpoint with `model_generation > contract.model_generation`) fails closed.
    pub fn configure_retention_anchor(
        &mut self,
        anchor_lower_bound: Option<f64>,
    ) -> Result<DirectRetentionAnchorState, SemanticTransitionError> {
        if self.active_capture.is_some() {
            return Err(publication_input_error(
                "cannot configure retention anchor during active segment capture",
            ));
        }
        let storage = Arc::clone(
            self.inner
                .publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
        );
        let stream = Arc::clone(&self.inner.stream);
        stream
            .synchronize()
            .map_err(|e| runtime_error("sync before configure_retention_anchor", e))?;
        let Some(lower) = anchor_lower_bound else {
            if let Some(buf) = &self.retention_anchor_buf {
                let rec = sync_dtoh_vec::<SemanticRetentionAnchorRecord>(
                    &stream,
                    buf.device_ptr_value(),
                    1,
                )?[0];
                if rec.abi == 0 {
                    self.retention_anchor_buf = None;
                }
            }
            self.retention_anchor_lower_bound = None;
            return self.retention_anchor_state();
        };
        if !lower.is_finite() {
            return Err(publication_input_error(
                "retention anchor lower bound must be finite",
            ));
        }
        let ctrl =
            sync_dtoh_vec::<PublicationControl>(&stream, storage.control.device_ptr_value(), 1)?[0];
        let active_bank = (ctrl.word & 1) as usize;
        let bank = sync_dtoh_vec::<PublicationBank>(
            &stream,
            storage.banks[active_bank].device_ptr_value(),
            1,
        )?[0];
        let orig_words = identity_words(*bank.header.original_instance.as_bytes());

        if let Some(buf) = &self.retention_anchor_buf {
            let rec =
                sync_dtoh_vec::<SemanticRetentionAnchorRecord>(&stream, buf.device_ptr_value(), 1)?
                    [0];
            if rec.abi == 1 {
                if rec.verify_sealed(orig_words)
                    && rec.anchor_model_generation <= bank.header.model_generation
                {
                    self.retention_anchor_lower_bound = Some(lower);
                    return self.retention_anchor_state();
                }
                return Err(publication_input_error(
                    "existing GPU retention anchor failed seal or phase-instance verification",
                ));
            }
        }

        let Some(start_gen) = self.retention_anchor_phase_start_generation else {
            return Err(publication_input_error(
                "cannot enable unsealed retention anchor mid-phase without saved v2 anchor or transition_learning_phase",
            ));
        };
        if bank.header.model_generation != start_gen {
            return Err(publication_input_error(
                "cannot enable unsealed retention anchor mid-phase after model generation advanced",
            ));
        }
        let unsealed = SemanticRetentionAnchorRecord {
            abi: 0,
            anchor_correct: 0,
            anchor_denominator: 0,
            anchor_model_generation: 0,
            phase_start_generation: start_gen,
            reserved: 0,
            row_content_identity: [0; 4],
            phase_instance: orig_words,
            seal: [0; 4],
        };
        if let Some(buf) = &self.retention_anchor_buf {
            sync_htod_slice(&stream, &[unsealed], buf.device_ptr_value())?;
        } else {
            let buf = allocate_zeroed_publication::<SemanticRetentionAnchorRecord>(
                &self.inner.provider,
                &stream,
                1,
            )?;
            sync_htod_slice(&stream, &[unsealed], buf.device_ptr_value())?;
            self.retention_anchor_buf = Some(buf);
        }
        self.retention_anchor_lower_bound = Some(lower);
        self.retention_anchor_state()
    }

    /// Observe the current GPU-resident retention anchor sidecar state.
    pub fn retention_anchor_state(
        &self,
    ) -> Result<DirectRetentionAnchorState, SemanticTransitionError> {
        let storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let stream = &self.inner.stream;
        stream
            .synchronize()
            .map_err(|e| runtime_error("sync before retention_anchor_state", e))?;
        let ctrl =
            sync_dtoh_vec::<PublicationControl>(stream, storage.control.device_ptr_value(), 1)?[0];
        let active_bank = (ctrl.word & 1) as usize;
        let bank = sync_dtoh_vec::<PublicationBank>(
            stream,
            storage.banks[active_bank].device_ptr_value(),
            1,
        )?[0];
        let orig_words = identity_words(*bank.header.original_instance.as_bytes());
        if let Some(buf) = &self.retention_anchor_buf {
            let rec =
                sync_dtoh_vec::<SemanticRetentionAnchorRecord>(stream, buf.device_ptr_value(), 1)?
                    [0];
            Ok(DirectRetentionAnchorState {
                enabled: self.retention_anchor_lower_bound.is_some(),
                sealed: rec.abi == 1,
                anchor_correct: rec.anchor_correct,
                anchor_denominator: rec.anchor_denominator,
                anchor_model_generation: rec.anchor_model_generation,
                phase_start_generation: self.retention_anchor_phase_start_generation,
                anchor_lower_bound: self.retention_anchor_lower_bound,
                row_content_identity: rec.row_content_identity,
                phase_instance: rec.phase_instance,
            })
        } else {
            Ok(DirectRetentionAnchorState {
                enabled: false,
                sealed: false,
                anchor_correct: 0,
                anchor_denominator: 0,
                anchor_model_generation: 0,
                phase_start_generation: self.retention_anchor_phase_start_generation,
                anchor_lower_bound: None,
                row_content_identity: [0; 4],
                phase_instance: orig_words,
            })
        }
    }

    pub fn published_state(&self) -> Result<DirectPublishedState, SemanticTransitionError> {
        let storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let ctrl = sync_dtoh_vec::<PublicationControl>(
            &self.inner.stream,
            storage.control.device_ptr_value(),
            1,
        )?[0];
        let active_bank = (ctrl.word & 1) as usize;
        let bank = sync_dtoh_vec::<PublicationBank>(
            &self.inner.stream,
            storage.banks[active_bank].device_ptr_value(),
            1,
        )?[0];
        let active_slot = self.slab_slots[self.active_slab_index].unwrap_or(0);
        let candidate_slot = self
            .candidate_slab_index()
            .and_then(|idx| self.slab_slots[idx]);
        Ok(DirectPublishedState {
            instance: bank.header.instance,
            original_instance: bank.header.original_instance,
            recovered_instance: bank.header.recovered_instance,
            word: bank.header.publication_word,
            logical_digest: bank.header.logical_digest,
            model_geometry_digest: bank.header.model_geometry_digest,
            model_generation: bank.header.model_generation,
            authority_generation: bank.header.authority_generation,
            prefix_extent: bank.header.prefix_extent,
            ring_head: bank.header.ring_head,
            terminal: bank.header.terminal,
            terminal_position: bank.header.terminal_position,
            fuel: bank.header.fuel,
            proposal: bank.header.proposal,
            stream_serial: bank.header.stream_serial,
            family_id: bank.header.family_id,
            training_cursor: bank.header.training_cursor,
            training_rng: bank.header.training_rng,
            active_bank,
            active_slab_slot: active_slot,
            candidate_slab_slot: candidate_slot,
            slab_bytes: self.slab_bytes,
        })
    }

    fn refresh_active_slab_from_gpu(&mut self) -> Result<usize, SemanticTransitionError> {
        let storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let ctrl = sync_dtoh_vec::<PublicationControl>(
            &self.inner.stream,
            storage.control.device_ptr_value(),
            1,
        )?[0];
        let active_bank = (ctrl.word & 1) as usize;
        let ranges = sync_dtoh_vec::<PublicationRange>(
            &self.inner.stream,
            storage.directories[active_bank].device_ptr_value(),
            storage.bank_templates[active_bank].len(),
        )?;
        if let Some(model_range) = ranges.iter().find(|r| (18..=25).contains(&r.role)) {
            let slot = model_range.storage_slot as usize;
            if self.slab_slots[0] == Some(slot) {
                self.active_slab_index = 0;
            } else if self.slab_slots[1] == Some(slot) {
                self.active_slab_index = 1;
            }
        }
        Ok(self.active_slab_index)
    }

    fn bind_training_arena_publication(&mut self) -> Result<(), SemanticTransitionError> {
        let storage = Arc::clone(
            self.inner
                .publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
        );
        let arena_arc = self
            .inner
            .training_views
            .as_mut()
            .ok_or(SemanticTransitionError::NotBound)?;
        let arena = Arc::get_mut(arena_arc).ok_or(SemanticTransitionError::ObservationMismatch)?;
        let control = unsafe { storage.control.view().cast::<u64>() }
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let word = control
            .try_slice(1..2)
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let allocation = |bank: usize, role: SemanticStateRole| {
            let range = storage.bank_templates[bank]
                .iter()
                .find(|range| range.role == role as u64 && range.index == 0)
                .ok_or(SemanticTransitionError::ObservationMismatch)?;
            let slot = usize::try_from(range.storage_slot)
                .map_err(|_| SemanticTransitionError::ObservationMismatch)?;
            let begin = usize::try_from(range.offset_bytes)
                .map_err(|_| SemanticTransitionError::ObservationMismatch)?;
            storage
                .allocations
                .get(slot)
                .ok_or(SemanticTransitionError::ObservationMismatch)?
                .slice()?
                .view()
                .try_slice(begin..)
                .ok_or(SemanticTransitionError::ObservationMismatch)
        };
        arena.rebind_publication(
            word,
            storage.directories.each_ref().map(TrackedCudaSlice::view),
            unsafe { storage.storage.view().cast::<u64>() }
                .ok_or(SemanticTransitionError::ObservationMismatch)?,
            [
                allocation(0, SemanticStateRole::ReplayAppendEntries)?,
                allocation(1, SemanticStateRole::ReplayAppendEntries)?,
            ],
            [
                allocation(0, SemanticStateRole::ReplayAppendPayload)?,
                allocation(1, SemanticStateRole::ReplayAppendPayload)?,
            ],
        )
    }

    pub fn ensure_candidate_slab(&mut self) -> Result<usize, SemanticTransitionError> {
        if let Some(idx) = self.candidate_slab_index() {
            return Ok(idx);
        }
        let storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if self.slab_bytes == 0 {
            return Err(SemanticTransitionError::NotBound);
        }
        let cand_slice = allocate_publication::<u8>(&self.inner.provider, self.slab_bytes)?;
        let cand_owner = ModelGenerationOwner::numerical(cand_slice);
        let mut storage_cloned = PublicationStorage {
            control: storage.control.retain(),
            banks: [storage.banks[0].retain(), storage.banks[1].retain()],
            directories: [
                storage.directories[0].retain(),
                storage.directories[1].retain(),
            ],
            storage: allocate_publication(&self.inner.provider, storage.allocations.len() + 1)?,
            contract: storage.contract.retain(),
            role_counts: storage.role_counts.retain(),
            terminals: storage.terminals.retain(),
            continuation: storage.continuation.retain(),
            continuation_directory: storage.continuation_directory.retain(),
            allocations: storage
                .allocations
                .iter()
                .map(|a| match a {
                    PublicationAllocation::Writable(s) => {
                        PublicationAllocation::Writable(s.retain())
                    }
                    PublicationAllocation::Model { owner, entry } => PublicationAllocation::Model {
                        owner: owner.clone(),
                        entry: *entry,
                    },
                })
                .collect(),
            model_memory: storage.model_memory.clone(),
            physical_parameter_roster: storage.physical_parameter_roster.clone(),
            physical_parameter_coordinates: storage.physical_parameter_coordinates.clone(),
            model_slots: storage.model_slots.clone(),
            model_generations: storage.model_generations.clone(),
            model_contract_record: Arc::clone(&storage.model_contract_record),
            bank_templates: storage.bank_templates.clone(),
            continuation_templates: storage.continuation_templates.clone(),
            layouts: storage.layouts.clone(),
            contract_value: storage.contract_value,
            instance: storage.instance,
            material_sources: Arc::clone(&storage.material_sources),
            geometry_reservation: storage.geometry_reservation.clone(),
        };
        let slot = storage_cloned.allocations.len();
        storage_cloned
            .allocations
            .push(PublicationAllocation::model(&cand_owner));
        storage_cloned.model_generations[0].push(slot);
        let entries: Vec<PublicationStorageEntry> = storage_cloned
            .allocations
            .iter()
            .map(PublicationAllocation::entry)
            .collect();
        sync_htod_slice(
            &self.inner.stream,
            &entries,
            storage_cloned.storage.device_ptr_value(),
        )?;
        let mut ctrl = sync_dtoh_vec::<PublicationControl>(
            &self.inner.stream,
            storage_cloned.control.device_ptr_value(),
            1,
        )?[0];
        ctrl.storage = storage_cloned.storage.device_ptr_value();
        ctrl.storage_count = storage_cloned.allocations.len() as u64;
        sync_htod_slice(
            &self.inner.stream,
            &[ctrl],
            storage_cloned.control.device_ptr_value(),
        )?;
        self.inner
            .model_owners
            .insert(slot, Arc::clone(&cand_owner));
        self.inner.publication = Some(Arc::new(storage_cloned));
        self.slab_slots[1] = Some(slot);
        self.slab_owners[1] = Some(cand_owner);
        if self
            .inner
            .training_views
            .as_ref()
            .is_some_and(|arena| Arc::strong_count(arena) == 1)
        {
            self.bind_training_arena_publication()?;
        }
        Ok(1 - self.active_slab_index)
    }
}

impl DirectSemanticSession {
    // -----------------------------------------------------------------------
    // Resident CUDA Graph Capture & Execution (Zero Transfer!)
    // -----------------------------------------------------------------------

    pub fn begin_capture_segment(
        &mut self,
        step_kinds: &[SemanticTransitionKind],
        authority_decisions: Option<&[u8]>,
        forward_stream_spec: Option<(u64, u64, u64)>,
    ) -> Result<(u64, ConditionalCudaGraphSequenceBuilder), SemanticTransitionError> {
        if self.active_capture.is_some() {
            return Err(publication_input_error(
                "another segment capture is already active",
            ));
        }
        if step_kinds.is_empty() {
            return Err(publication_input_error(
                "segment capture requires at least one step",
            ));
        }
        if step_kinds.iter().any(|k| k.uses_pending_model()) {
            self.ensure_candidate_slab()?;
            self.bind_training_arena_publication()?;
        }
        self.refresh_active_slab_from_gpu()?;
        let storage = Arc::clone(
            self.inner
                .publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
        );
        let ctrl = sync_dtoh_vec::<PublicationControl>(
            &self.inner.stream,
            storage.control.device_ptr_value(),
            1,
        )?[0];
        let base_bank = (ctrl.word & 1) as usize;
        if step_kinds.iter().any(|k| k.uses_pending_model()) {
            // Keep role 29 (SemanticStateRole::TrainingView) synchronized with
            // the live published bank's `training_cursor` row in the GPU arena
            // (cold D2D before graph capture; zero H2D/D2H during resident launch).
            if let Some(arena) = &self.inner.training_views {
                if arena.is_materialized() {
                    let live_bank = sync_dtoh_vec::<PublicationBank>(
                        &self.inner.stream,
                        storage.banks[base_bank].device_ptr_value(),
                        1,
                    )?[0];
                    let cursor = live_bank.header.training_cursor as usize;
                    let phys = arena.physical_ordinal(cursor)?;
                    let (descs_view, raw_view) = arena.append_storage();
                    let desc_ptr = *descs_view.device_ptr()
                        + (phys
                            * size_of::<crate::semantic_training_view::TrainingViewRowDescriptor>())
                            as u64;
                    let desc = sync_dtoh_vec::<
                        crate::semantic_training_view::TrainingViewRowDescriptor,
                    >(&self.inner.stream, desc_ptr, 1)?[0];
                    let src_ptr = *raw_view.device_ptr() + desc.raw_offset;
                    let n_bytes = desc.raw_bytes as usize;
                    for b in 0..2 {
                        if let Some(tv_r) = storage.bank_templates[b].iter().find(|r| {
                            r.role == SemanticStateRole::TrainingView as u64 && r.index == 0
                        }) {
                            if tv_r.length_bytes as usize == n_bytes && n_bytes > 0 {
                                let dst_ptr = storage.allocations[tv_r.storage_slot as usize]
                                    .slice()?
                                    .device_ptr_value()
                                    + tv_r.offset_bytes;
                                async_dtod(&self.inner.stream, dst_ptr, src_ptr, n_bytes)?;
                            }
                        }
                    }
                    self.inner.stream.synchronize().map_err(|e| {
                        runtime_error("sync role-29 TrainingView for training_cursor", e)
                    })?;
                }
            }
        }
        let active_slot =
            self.slab_slots[self.active_slab_index].ok_or(SemanticTransitionError::NotBound)?;
        let candidate_slot = self.candidate_slab_index().and_then(|i| self.slab_slots[i]);

        let mut authority_slot = None;
        let mut authority_capacity = 0usize;
        for range in &storage.continuation_templates {
            if range.role == SemanticStateRole::AuthorityDecisions as u64 && range.index == 0 {
                authority_slot = Some(range.storage_slot as usize);
                authority_capacity = storage.allocations[range.storage_slot as usize].len();
                break;
            }
        }
        let authority_bytes: u64 = if let Some(slot) = authority_slot {
            let dst_ptr = storage.allocations[slot].slice()?.device_ptr_value();
            if let Some(auth_bytes) = authority_decisions {
                if auth_bytes.is_empty() || auth_bytes.len() > authority_capacity {
                    return Err(publication_input_error(
                        "authority decisions empty or exceed reserved capacity",
                    ));
                }
                sync_htod_slice(&self.inner.stream, auth_bytes, dst_ptr)?;
                auth_bytes.len() as u64
            } else {
                let dir_len = storage.bank_templates[base_bank].len();
                let cur_ranges = sync_dtoh_vec::<PublicationRange>(
                    &self.inner.stream,
                    storage.directories[base_bank].device_ptr_value(),
                    dir_len,
                )?;
                let auth_range = cur_ranges
                    .iter()
                    .find(|r| {
                        r.role == SemanticStateRole::AuthorityDecisions as u64 && r.index == 0
                    })
                    .ok_or(SemanticTransitionError::ObservationMismatch)?;
                let src_ptr = storage.allocations[auth_range.storage_slot as usize]
                    .slice()?
                    .device_ptr_value()
                    + auth_range.offset_bytes;
                let n = auth_range.length_bytes as usize;
                if n == 0 || n > authority_capacity {
                    return Err(publication_input_error(
                        "current authority record empty or exceeds reserved capacity",
                    ));
                }
                async_dtod(&self.inner.stream, dst_ptr, src_ptr, n)?;
                self.inner
                    .stream
                    .synchronize()
                    .map_err(|e| runtime_error("authority default copy sync", e))?;
                auth_range.length_bytes
            }
        } else {
            0
        };

        let mut seen_update = false;
        let mut steps = Vec::with_capacity(step_kinds.len());
        for (step_index, &kind) in step_kinds.iter().enumerate() {
            let model_slots = if !seen_update {
                [active_slot, active_slot]
            } else {
                let cand = candidate_slot.unwrap_or(active_slot);
                if base_bank == 0 {
                    [active_slot, cand]
                } else {
                    [cand, active_slot]
                }
            };
            let reader = allocate_zeroed_publication::<PublicationLease>(
                &self.inner.provider,
                &self.inner.stream,
                1,
            )?;
            let result = allocate_zeroed_publication::<PreparedStepResult>(
                &self.inner.provider,
                &self.inner.stream,
                1,
            )?;
            let plans = PreparedStepInputs::plan(&storage)?;
            let mut step_res = self
                .inner
                .provider
                .memory()
                .reserve_bytes(PreparedStepInputs::allocation_bytes(&plans)? as u64)
                .map_err(|e| runtime_error("step input reservation", e))?;
            let step_inputs = Arc::new(PreparedStepInputs::allocate_reserved(
                &self.inner.provider,
                Arc::clone(&storage),
                reader.view(),
                plans,
                vec![model_slots],
                &mut step_res,
            )?);
            for b in 0..2 {
                sync_htod_slice(
                    &self.inner.stream,
                    &step_inputs.binding_values[b],
                    step_inputs.bindings[b].device_ptr_value(),
                )?;
            }
            let local_feedback_schema =
                SemanticFeedbackSchema::new(self.inner.feedback_statement_bytes()?)?;
            if let DirectFeedbackIntervention::Shuffled { seed } = self.feedback_intervention {
                self.ensure_shuffled_feedback_scratch(
                    storage.contract_value.feedback_capacity as usize,
                    local_feedback_schema.feature_width,
                    seed,
                )?;
            }
            let feedback = FeedbackBuffers::allocate(
                &self.inner.provider,
                local_feedback_schema,
                storage.contract_value.feedback_capacity,
                self.inner.descriptor().arena[4],
            )?;
            let training_view = if kind.uses_pending_model() {
                let arena = self
                    .inner
                    .training_views
                    .as_ref()
                    .ok_or(SemanticTransitionError::NotBound)?;
                let tv_bytes = arena.selection_bytes()?;
                let mut tv_res = self
                    .inner
                    .provider
                    .memory()
                    .reserve_bytes(tv_bytes as u64)
                    .map_err(|e| runtime_error("training view reservation", e))?;
                Some(arena.allocate_selection_reserved(&mut tv_res, None)?)
            } else {
                None
            };
            let shared_step_policy = if kind == SemanticTransitionKind::Proposal {
                Some(Arc::new(self.inner.allocate_policy_buffers_direct(false)?))
            } else {
                None
            };
            let mut branches_vec = Vec::with_capacity(2);
            for bank in 0..2 {
                let policy = shared_step_policy.as_ref().map(Arc::clone);
                let skip_dead_step0 =
                    step_index == 0 && kind.uses_pending_model() && bank != base_bank;
                let update = if kind.uses_pending_model() && !skip_dead_step0 {
                    let cand = candidate_slot.ok_or(SemanticTransitionError::NotBound)?;
                    let inv_counter = allocate_zeroed_publication::<u64>(
                        &self.inner.provider,
                        &self.inner.stream,
                        3,
                    )?;
                    let fwd_receipts = allocate_zeroed_publication::<ModelForwardReceipt>(
                        &self.inner.provider,
                        &self.inner.stream,
                        2,
                    )?;
                    let canary_results = allocate_zeroed_publication::<
                        SemanticTrainingCanaryResultRecord,
                    >(
                        &self.inner.provider, &self.inner.stream, 5
                    )?;
                    let admissibility = allocate_zeroed_publication::<u8>(
                        &self.inner.provider,
                        &self.inner.stream,
                        1,
                    )?;
                    let refusal = allocate_zeroed_publication::<SemanticTrainingCanaryRefusalRecord>(
                        &self.inner.provider,
                        &self.inner.stream,
                        1,
                    )?;
                    let binding_slice =
                        allocate_publication::<ModelUpdateBinding>(&self.inner.provider, 1)?;
                    let cand_ptr = storage.allocations[cand].slice()?.device_ptr_value();
                    let binding = ModelUpdateBinding {
                        candidate: cand_ptr,
                        bytes: self.slab_bytes as u64,
                        slots: [model_slots[bank] as u64, cand as u64],
                    };
                    sync_htod_slice(
                        &self.inner.stream,
                        &[binding],
                        binding_slice.device_ptr_value(),
                    )?;
                    let evidence = allocate_zeroed_publication::<ModelUpdateEvidenceSource>(
                        &self.inner.provider,
                        &self.inner.stream,
                        1,
                    )?;
                    let (pre_fwd_streams, pre_canary_stream) =
                        if let (Some(tv_ref), Some((vocab, scalar_type, block_positions))) =
                            (training_view.as_ref(), forward_stream_spec)
                        {
                            let geometry = model_forward_stream::StreamGeometry::new(
                                tv_ref.row_count(),
                                tv_ref.capacity(),
                                vocab,
                                scalar_type,
                                block_positions,
                            )?;
                            let row_cells = tv_ref.row_count() * 4;
                            let leaf_cap = geometry.leaf_capacity()?;
                            let mut fs_arr: [Option<DirectForwardStream>; 2] = [None, None];
                            for role in 0..2 {
                                let st = allocate_zeroed_publication::<
                                    model_forward_stream::ModelForwardStreamState,
                                >(
                                    &self.inner.provider, &self.inner.stream, 1
                                )?;
                                let rs = allocate_zeroed_publication::<u64>(
                                    &self.inner.provider,
                                    &self.inner.stream,
                                    row_cells,
                                )?;
                                let lv = allocate_zeroed_publication::<
                                    model_forward_stream::ModelStreamLeaf,
                                >(
                                    &self.inner.provider, &self.inner.stream, leaf_cap
                                )?;
                                fs_arr[role] = Some(DirectForwardStream {
                                    role,
                                    geometry,
                                    state: st,
                                    row_seals: rs,
                                    leaves: lv,
                                    kernels: self.kernels.forward_stream.clone(),
                                    finished: false,
                                });
                            }
                            let c_st = allocate_zeroed_publication::<
                                model_forward_stream::ModelCanaryStreamState,
                            >(
                                &self.inner.provider, &self.inner.stream, 1
                            )?;
                            let c_rcpt = allocate_zeroed_publication::<
                                model_forward_stream::ModelCanaryStreamReceipt,
                            >(
                                &self.inner.provider, &self.inner.stream, 1
                            )?;
                            let c_pos = allocate_zeroed_publication::<
                                model_forward_stream::ModelCanaryStreamPosition,
                            >(
                                &self.inner.provider,
                                &self.inner.stream,
                                usize::try_from(geometry.block_positions.min(geometry.capacity))
                                    .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
                            )?;
                            (
                                fs_arr,
                                Some(DirectCanaryStream {
                                    geometry,
                                    state: c_st,
                                    receipt: c_rcpt,
                                    position_scratch: c_pos,
                                    kernels: self.kernels.canary_stream.clone(),
                                    finished: false,
                                }),
                            )
                        } else {
                            ([None, None], None)
                        };
                    Some(DirectUpdateBranch {
                        active_slot: model_slots[bank],
                        candidate_slot: cand,
                        invocation_counter: inv_counter,
                        forward_streams: pre_fwd_streams,
                        canary_stream: pre_canary_stream,
                        forward_receipts: fwd_receipts,
                        canary_results,
                        admissibility,
                        refusal,
                        model_update_binding: binding_slice,
                        evidence,
                        numerical_admissibility_ptr: 0,
                        accounted_external_bytes: 0,
                        canaries_evaluated: false,
                    })
                } else {
                    None
                };
                let logits = allocate_zeroed_publication::<f32>(
                    &self.inner.provider,
                    &self.inner.stream,
                    self.inner.codebooks.input_cells,
                )?;
                let support = allocate_zeroed_publication::<u8>(
                    &self.inner.provider,
                    &self.inner.stream,
                    self.inner.codebooks.input_cells,
                )?;
                let receipts = allocate_zeroed_publication::<SemanticTransitionReceipt>(
                    &self.inner.provider,
                    &self.inner.stream,
                    COMPONENT_COUNT,
                )?;
                let state = allocate_publication::<DeviceState>(&self.inner.provider, 1)?;
                async_dtod(
                    &self.inner.stream,
                    state.device_ptr_value(),
                    self.inner.state.device_ptr_value(),
                    size_of::<DeviceState>(),
                )?;
                self.inner
                    .stream
                    .synchronize()
                    .map_err(|e| runtime_error("branch DeviceState init sync", e))?;
                branches_vec.push(DirectStepBranchState {
                    policy,
                    continuation: None,
                    update,
                    logits,
                    support,
                    receipts,
                    state,
                    policy_bound: false,
                    continuation_bound: false,
                });
            }
            let [b0, b1]: [DirectStepBranchState; 2] = branches_vec
                .try_into()
                .ok()
                .ok_or(SemanticTransitionError::ObservationMismatch)?;
            steps.push(DirectPreparedStep {
                step_index,
                requested_kind: kind,
                model_slots,
                reader,
                result,
                step_inputs,
                feedback,
                training_view,
                branches: [b0, b1],
                retained_dlpacks: Vec::new(),
            });
            if kind.uses_pending_model() {
                seen_update = true;
            }
        }

        let segment_id = self.next_segment_id;
        self.next_segment_id += 1;
        let builder = ConditionalCudaGraphSequenceBuilder::new_retaining(
            &self.inner.stream,
            vec![Arc::clone(&storage) as Arc<dyn Send + Sync>],
        )
        .map_err(|e| runtime_error("ConditionalCudaGraphSequenceBuilder", e))?;
        let required_initial_bank = if step_kinds[0].uses_pending_model() {
            Some(base_bank)
        } else {
            None
        };
        self.active_capture = Some(DirectCaptureState {
            segment_id,
            steps,
            authority_slot,
            authority_capacity,
            authority_bytes,
            required_initial_bank,
        });
        Ok((segment_id, builder))
    }

    pub fn active_capture_initial_bank(&self) -> Option<usize> {
        self.active_capture
            .as_ref()
            .and_then(|c| c.required_initial_bank)
    }

    pub fn verify_segment_initial_bank(
        &self,
        segment_id: u64,
    ) -> Result<(), SemanticTransitionError> {
        let seg = self
            .segments
            .get(&segment_id)
            .ok_or(SemanticTransitionError::NotBound)?;
        let Some(req_bank) = seg.required_initial_bank else {
            return Ok(());
        };
        let storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let ctrl = sync_dtoh_vec::<PublicationControl>(
            &self.inner.stream,
            storage.control.device_ptr_value(),
            1,
        )?[0];
        let live_bank = (ctrl.word & 1) as usize;
        if live_bank != req_bank {
            return Err(publication_input_error(
                "captured Update/Control segment initial bank differs from live published bank",
            ));
        }
        Ok(())
    }

    pub fn abort_capture_segment(&mut self) {
        self.active_capture = None;
    }

    pub fn record_step_admission(
        &mut self,
        step_idx: usize,
        conditional_handle: u64,
    ) -> Result<(), SemanticTransitionError> {
        let storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let cap = self
            .active_capture
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &cap.steps[step_idx];
        let prev_result_ptr = if step_idx > 0 {
            cap.steps[step_idx - 1].result.device_ptr_value()
        } else {
            0
        };
        let mut recorder = self.inner.domain.new_strict_recorder();
        storage.record(&mut recorder);
        recorder.write(&step.reader);
        if step_idx > 0 {
            recorder.read(&cap.steps[step_idx - 1].result);
        }
        let args = (
            storage.control.device_ptr_value(),
            step.reader.device_ptr_value(),
            step.requested_kind.code(),
            conditional_handle,
            prev_result_ptr,
        );
        let kernel = self.kernels.step_admit.clone();
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            recorder,
            |enqueue| {
                unsafe {
                    kernel.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (1, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        args,
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )
    }

    pub fn record_step_inputs(&mut self, step_idx: usize) -> Result<(), SemanticTransitionError> {
        let storage = Arc::clone(
            self.inner
                .publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
        );
        let task_words = self
            .inner
            .task
            .as_ref()
            .ok_or(SemanticTransitionError::InvalidTaskBank)?
            .1
            .retain();
        let cap = self
            .active_capture
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &cap.steps[step_idx];

        step.step_inputs
            .enqueue(&self.inner.domain, &mut self.inner.poisoned)?;

        let descriptor = self.inner.descriptor();
        step.feedback.enqueue(
            &self.inner.domain,
            &mut self.inner.poisoned,
            &self.inner.graph,
            &storage,
            &task_words,
            self.inner
                .task_ground
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
            &step.reader,
            descriptor,
        )?;

        let stream = Arc::clone(&self.inner.stream);
        match &self.feedback_intervention {
            DirectFeedbackIntervention::Real => {}
            DirectFeedbackIntervention::DetachedZero => {
                let f_bytes = step.feedback.features.len() * size_of::<f32>();
                async_memset_zero(&stream, step.feedback.features.device_ptr_value(), f_bytes)?;
            }
            DirectFeedbackIntervention::Counterfactual { .. } => {
                if let (Some(alt_f), Some(alt_v)) =
                    (&self.feedback_alt_features, &self.feedback_alt_validity)
                {
                    let f_bytes =
                        (step.feedback.features.len().min(alt_f.len())) * size_of::<f32>();
                    let v_bytes = step.feedback.validity.len().min(alt_v.len());
                    async_dtod(
                        &stream,
                        step.feedback.features.device_ptr_value(),
                        alt_f.device_ptr_value(),
                        f_bytes,
                    )?;
                    async_dtod(
                        &stream,
                        step.feedback.validity.device_ptr_value(),
                        alt_v.device_ptr_value(),
                        v_bytes,
                    )?;
                }
            }
            DirectFeedbackIntervention::Shuffled { .. } => {
                let slots = step.feedback.slots;
                let width = step.feedback.schema.feature_width;
                let row_bytes = width * size_of::<f32>();
                let alt_f_buf = self
                    .feedback_alt_features
                    .as_ref()
                    .filter(|buf| buf.len() >= slots * width)
                    .ok_or(SemanticTransitionError::NotBound)?;
                let alt_v_buf = self
                    .feedback_alt_validity
                    .as_ref()
                    .filter(|buf| buf.len() >= slots)
                    .ok_or(SemanticTransitionError::NotBound)?;
                let alt_f = alt_f_buf.device_ptr_value();
                let alt_v = alt_v_buf.device_ptr_value();
                let src_f = step.feedback.features.device_ptr_value();
                let src_v = step.feedback.validity.device_ptr_value();
                for (i, &dst_slot) in self.feedback_shuffle_perm.iter().take(slots).enumerate() {
                    async_dtod(
                        &stream,
                        alt_f + (dst_slot * row_bytes) as u64,
                        src_f + (i * row_bytes) as u64,
                        row_bytes,
                    )?;
                    async_dtod(&stream, alt_v + dst_slot as u64, src_v + i as u64, 1)?;
                }
                async_dtod(&stream, src_f, alt_f, slots * row_bytes)?;
                async_dtod(&stream, src_v, alt_v, slots)?;
            }
        }

        let cap = self
            .active_capture
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &cap.steps[step_idx];
        if step.requested_kind.uses_pending_model() {
            if let Some(selected) = &step.training_view {
                let storage = self
                    .inner
                    .publication
                    .as_ref()
                    .ok_or(SemanticTransitionError::NotBound)?;
                let tv_range = storage.bank_templates[0]
                    .iter()
                    .find(|r| r.role == SemanticStateRole::TrainingView as u64 && r.index == 0)
                    .ok_or_else(|| {
                        publication_input_error("update step has no training-view range")
                    })?;
                let slot = usize::try_from(tv_range.storage_slot)
                    .map_err(|_| SemanticTransitionError::ObservationMismatch)?;
                let begin = usize::try_from(tv_range.offset_bytes)
                    .map_err(|_| SemanticTransitionError::ObservationMismatch)?;
                let len = usize::try_from(tv_range.length_bytes)
                    .map_err(|_| SemanticTransitionError::ObservationMismatch)?;
                let end = begin
                    .checked_add(len)
                    .ok_or(SemanticTransitionError::ObservationMismatch)?;
                let selected_view = storage
                    .allocations
                    .get(slot)
                    .ok_or(SemanticTransitionError::ObservationMismatch)?
                    .slice()?
                    .view()
                    .try_slice(begin..end)
                    .ok_or(SemanticTransitionError::ObservationMismatch)?;
                let coordinates = step.step_inputs.training_coordinates_view()?;
                selected.enqueue_device_selection(selected_view, coordinates)?;
            }
        }
        Ok(())
    }

    pub fn record_step_bank_gate(
        &mut self,
        step_idx: usize,
        bank: usize,
        conditional_handle: u64,
    ) -> Result<(), SemanticTransitionError> {
        let cap = self
            .active_capture
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &cap.steps[step_idx];
        let mut recorder = self.inner.domain.new_strict_recorder();
        recorder.read(&step.reader);
        let args = (
            step.reader.device_ptr_value(),
            step.requested_kind.code(),
            bank as u64,
            conditional_handle,
        );
        let kernel = self.kernels.step_kind_bank_gate.clone();
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            recorder,
            |enqueue| {
                unsafe {
                    kernel.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (1, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        args,
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )
    }

    pub fn step_bank_input_views(
        &self,
        step_idx: usize,
        bank: usize,
    ) -> Result<DirectStepInputViews, SemanticTransitionError> {
        let storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let cap = self
            .active_capture
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &cap.steps[step_idx];
        let dev = self.device_ordinal() as i32;
        let guard = Arc::clone(&self.inner.publication_issuer);
        let pub_arc = Some(Arc::clone(storage));

        let slot = step.model_slots[bank];
        let model_slab_index = if self.slab_slots[1] == Some(slot) {
            1
        } else {
            0
        };
        let candidate_slab_index = if self.slab_owners[1].is_some() {
            Some(1 - model_slab_index)
        } else {
            None
        };

        let header_view = view_as_bytes(step.step_inputs.header.view());
        let source_view = view_as_bytes(step.step_inputs.source.view());
        let export_header_u64 = |offset: usize| -> DlpackManagedTensor {
            export_owned_allocation(
                header_view.slice(offset..offset + 8),
                vec![1],
                vec![1],
                (1, 64),
                dev,
                Arc::clone(&guard),
                pub_arc.clone(),
                None,
                None,
            )
        };
        let source = export_owned_allocation(
            source_view,
            vec![32, 8],
            vec![8, 1],
            (1, 64),
            dev,
            Arc::clone(&guard),
            pub_arc.clone(),
            None,
            None,
        );
        let prefix_extent =
            export_header_u64(std::mem::offset_of!(PublicationHeader, prefix_extent));
        let ring_head = export_header_u64(std::mem::offset_of!(PublicationHeader, ring_head));
        let terminal = export_header_u64(std::mem::offset_of!(PublicationHeader, terminal));

        let prefix_view = step.step_inputs.views[bank]
            .get(&(SemanticStateRole::PrefixSource as u64, 0))
            .cloned()
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let prefix_cap = storage.contract_value.prefix_capacity as i64;
        let prefix = export_owned_allocation(
            prefix_view,
            vec![prefix_cap, 8],
            vec![8, 1],
            (1, 64),
            dev,
            Arc::clone(&guard),
            pub_arc.clone(),
            None,
            None,
        );

        let fb = &step.feedback;
        let feedback_features = export_owned_allocation(
            view_as_bytes(fb.features.view()),
            vec![fb.slots as i64, fb.schema.feature_width as i64],
            vec![fb.schema.feature_width as i64, 1],
            (2, 32),
            dev,
            Arc::clone(&guard),
            pub_arc.clone(),
            None,
            None,
        );
        let feedback_validity = export_owned_allocation(
            view_as_bytes(fb.validity.view()),
            vec![fb.slots as i64],
            vec![1],
            (6, 8),
            dev,
            Arc::clone(&guard),
            pub_arc.clone(),
            None,
            None,
        );
        let receipt_w = xlog_ir::semantic_value::SEMANTIC_VALUE_RECEIPT_FIELDS.len() as i64;
        let feedback_receipts = export_owned_allocation(
            view_as_bytes(fb.query_receipts.view()),
            vec![fb.slots as i64, receipt_w],
            vec![receipt_w, 1],
            (1, 64),
            dev,
            Arc::clone(&guard),
            pub_arc.clone(),
            None,
            None,
        );
        let feedback_originals = export_owned_allocation(
            view_as_bytes(fb.original_statements.view()),
            vec![fb.slots as i64],
            vec![1],
            (1, 64),
            dev,
            Arc::clone(&guard),
            pub_arc.clone(),
            None,
            None,
        );
        let feedback_support_offsets = export_owned_allocation(
            view_as_bytes(fb.support_offsets.view()),
            vec![(fb.slots + 1) as i64],
            vec![1],
            (1, 64),
            dev,
            Arc::clone(&guard),
            pub_arc.clone(),
            None,
            None,
        );
        let supp_w = SEMANTIC_FEEDBACK_SUPPORT_FIELDS.len() as i64;
        let feedback_supports = export_owned_allocation(
            view_as_bytes(fb.supports.view()),
            vec![fb.support_capacity as i64, supp_w],
            vec![supp_w, 1],
            (1, 64),
            dev,
            Arc::clone(&guard),
            pub_arc.clone(),
            None,
            None,
        );

        let mut cache_views = Vec::new();
        for (&(role, index), view) in &step.step_inputs.views[bank] {
            if matches!(role, 4..=13 | 51..=54) {
                if let Some(layout) = storage.layouts.get(&(role, index)) {
                    let (shape, strides) = layout_shape_strides_elems(layout);
                    let dtype = dlpack_dtype_for_layout(layout);
                    cache_views.push((
                        role,
                        index,
                        export_owned_allocation(
                            view.clone(),
                            shape,
                            strides,
                            dtype,
                            dev,
                            Arc::clone(&guard),
                            pub_arc.clone(),
                            None,
                            None,
                        ),
                    ));
                }
            }
        }

        let (training_views, canary_rows) = if let Some(tv) = &step.training_view {
            use crate::semantic_training_view::SemanticTrainingViewPort;
            let port_names: [&str; 17] = [
                "selection",
                "roster_rows",
                "objective",
                "objective_groups",
                "objective_group_members",
                "canaries",
                "token_ids",
                "mask_labels",
                "mask_weights",
                "ar_labels",
                "retention_labels",
                "branch_labels",
                "branch_ids",
                "source_slots",
                "logical_positions",
                "kinds",
                "parents",
            ];
            let mut list = Vec::with_capacity(19);
            for (port, name) in SemanticTrainingViewPort::ALL.into_iter().zip(port_names) {
                let (view, shape, strides, dtype) = tv.port(port)?;
                list.push((
                    name.to_string(),
                    export_owned_allocation(
                        view,
                        shape,
                        strides,
                        dtype,
                        dev,
                        Arc::clone(&guard),
                        pub_arc.clone(),
                        None,
                        None,
                    ),
                ));
            }
            list.push((
                "critic_terms".to_string(),
                export_owned_allocation(
                    view_as_bytes(tv.critic_terms()),
                    vec![tv.critic_terms().len() as i64],
                    vec![1],
                    (2, 32),
                    dev,
                    Arc::clone(&guard),
                    pub_arc.clone(),
                    None,
                    None,
                ),
            ));
            list.push((
                "critic_total".to_string(),
                export_owned_allocation(
                    view_as_bytes(tv.critic_total()),
                    vec![1],
                    vec![1],
                    (2, 32),
                    dev,
                    Arc::clone(&guard),
                    pub_arc.clone(),
                    None,
                    None,
                ),
            ));
            (Some(list), Some(tv.canary_rows()))
        } else {
            (None, None)
        };

        Ok(DirectStepInputViews {
            step_index: step_idx,
            bank,
            model_slab_index,
            candidate_slab_index,
            source,
            prefix_extent,
            ring_head,
            terminal,
            prefix,
            feedback_features,
            feedback_validity,
            feedback_receipts,
            feedback_originals,
            feedback_support_offsets,
            feedback_supports,
            cache_views,
            training_views,
            canary_rows,
        })
    }
}

impl DirectSemanticSession {
    /// Direct zero-custody policy binding: copies the 9 policy tensors via async D2D
    /// and immediately launches `semantic_policy_uniform_domains` on `self.stream`.
    pub fn bind_step_policy(
        &mut self,
        step_idx: usize,
        bank: usize,
        inputs: DirectPolicyInputs,
    ) -> Result<(), SemanticTransitionError> {
        let dev = self.device_ordinal() as i32;
        let (tl_ptr, tl_bytes, _) = dlpack_ptr_bytes(&inputs.text_logits, dev)?;
        let (sup_ptr, sup_bytes, _) = dlpack_ptr_bytes(&inputs.product_support, dev)?;
        let (par_ptr, par_bytes, _) = dlpack_ptr_bytes(&inputs.parameters, dev)?;
        let (base_ptr, base_bytes, _) = dlpack_ptr_bytes(&inputs.component_baselines, dev)?;
        let (pe_ptr, pe_bytes, _) = dlpack_ptr_bytes(&inputs.parameter_errors, dev)?;
        let (be_ptr, be_bytes, _) = dlpack_ptr_bytes(&inputs.baseline_errors, dev)?;
        let (pd_ptr, pd_bytes, _) = dlpack_ptr_bytes(&inputs.parameter_domains, dev)?;
        let (td_ptr, td_bytes, _) = dlpack_ptr_bytes(&inputs.text_domains, dev)?;
        let (bd_ptr, bd_bytes, _) = dlpack_ptr_bytes(&inputs.baseline_domains, dev)?;

        let stream = Arc::clone(&self.inner.stream);
        let cap = self
            .active_capture
            .as_mut()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &mut cap.steps[step_idx];
        let branch = &mut step.branches[bank];
        let policy = branch
            .policy
            .as_ref()
            .ok_or_else(|| publication_input_error("step branch has no PolicyBuffers"))?;

        let checked_copy = |name: &str,
                            dst: u64,
                            src: u64,
                            actual: usize,
                            expected: usize|
         -> Result<(u64, u64, usize), SemanticTransitionError> {
            if actual != expected {
                return Err(SemanticTransitionError::InvalidInput {
                    detail: format!(
                        "bind_step_policy {name} byte size mismatch: got {actual}, expected {expected}"
                    ),
                });
            }
            Ok((dst, src, expected))
        };
        let copies: [(u64, u64, usize); 9] = [
            checked_copy(
                "text_logits",
                policy.text_logits.device_ptr_value(),
                tl_ptr,
                tl_bytes,
                policy.text_logits.len() * 4,
            )?,
            checked_copy(
                "product_support",
                branch.support.device_ptr_value(),
                sup_ptr,
                sup_bytes,
                branch.support.len(),
            )?,
            checked_copy(
                "parameters",
                policy.parameters.device_ptr_value(),
                par_ptr,
                par_bytes,
                policy.parameters.len() * 4,
            )?,
            checked_copy(
                "component_baselines",
                policy.component_baselines.device_ptr_value(),
                base_ptr,
                base_bytes,
                policy.component_baselines.len() * 4,
            )?,
            checked_copy(
                "parameter_errors",
                policy.numerical.parameter_errors.device_ptr_value(),
                pe_ptr,
                pe_bytes,
                policy.numerical.parameter_errors.len() * 8,
            )?,
            checked_copy(
                "baseline_errors",
                policy.numerical.baseline_errors.device_ptr_value(),
                be_ptr,
                be_bytes,
                policy.numerical.baseline_errors.len() * 8,
            )?,
            checked_copy(
                "parameter_domains",
                policy.numerical.parameter_domains.device_ptr_value(),
                pd_ptr,
                pd_bytes,
                policy.numerical.parameter_domains.len() * 8,
            )?,
            checked_copy(
                "text_domains",
                policy.numerical.text_domains.device_ptr_value(),
                td_ptr,
                td_bytes,
                policy.numerical.text_domains.len() * 8,
            )?,
            checked_copy(
                "baseline_domains",
                policy.numerical.baseline_domains.device_ptr_value(),
                bd_ptr,
                bd_bytes,
                policy.numerical.baseline_domains.len() * 8,
            )?,
        ];
        for (dst, src, bytes) in copies {
            async_dtod(&stream, dst, src, bytes)?;
        }

        let pol_desc = SemanticTransitionSession::retained_policy_descriptor(policy.as_ref());
        let mut uniform = policy.numerical.uniform.initial_descriptor;
        uniform.transfer_target = self.native_work_sink.device_ptr_value();
        uniform.transferred = 0;
        let mut recorder = self.inner.domain.new_strict_recorder();
        recorder.read(&policy.parameters);
        recorder.read(&policy.component_baselines);
        recorder.read(&self.inner.device_components);
        recorder.read(&branch.support);
        policy.numerical.record(&mut recorder);
        recorder.write(&policy.numerical.uniform.descriptor);
        recorder.read_write(&self.native_work_sink);
        let components_ptr = self.inner.device_components.device_ptr_value();
        let support_ptr = branch.support.device_ptr_value();
        let k_core = self.kernels.policy_uniform_domains_core.clone();
        let k_text = self.kernels.policy_uniform_domains_text.clone();
        let has_group = uniform.group.kind != 0;
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            recorder,
            |enqueue| {
                let launch_pair = |family: u32| -> Result<(), XlogError> {
                    unsafe {
                        k_core.clone().launch_in(
                            enqueue,
                            LaunchConfig {
                                grid_dim: (1, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (pol_desc, uniform, components_ptr, support_ptr, 0u64, family),
                        )
                    }
                    .map_err(|e| XlogError::Kernel(e.to_string()))?;
                    unsafe {
                        k_text.clone().launch_in(
                            enqueue,
                            LaunchConfig {
                                grid_dim: (256, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (pol_desc, uniform, components_ptr, support_ptr, family),
                        )
                    }
                    .map_err(|e| XlogError::Kernel(e.to_string()))
                };
                launch_pair(0)?;
                if has_group {
                    launch_pair(1)?;
                    launch_pair(2)?;
                }
                Ok::<(), XlogError>(())
            },
        )?;

        branch.policy_bound = true;
        step.retained_dlpacks.extend([
            inputs.text_logits,
            inputs.product_support,
            inputs.parameters,
            inputs.component_baselines,
            inputs.parameter_errors,
            inputs.baseline_errors,
            inputs.parameter_domains,
            inputs.text_domains,
            inputs.baseline_domains,
        ]);
        Ok(())
    }

    pub fn prepare_step_continuation(
        &mut self,
        step_idx: usize,
        bank: usize,
        inputs: DirectStepContinuationInput,
    ) -> Result<(), SemanticTransitionError> {
        let dev = self.device_ordinal() as i32;
        let storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let (rows_ptr, _, _) = dlpack_ptr_bytes(&inputs.text_rows, dev)?;
        let (count_ptr, _, _) = dlpack_ptr_bytes(&inputs.text_count, dev)?;
        let (sel_ptr, _, _) = dlpack_ptr_bytes(&inputs.text_selected, dev)?;
        let (act_rows_ptr, _, _) = dlpack_ptr_bytes(&inputs.active_rows, dev)?;
        let (act_cnt_ptr, _, _) = dlpack_ptr_bytes(&inputs.active_row_count, dev)?;
        let (adm_ptr, _, _) = dlpack_ptr_bytes(&inputs.numerical_admissibility, dev)?;

        let mut copies = Vec::with_capacity(inputs.tensors.len());
        let mut retained = Vec::with_capacity(inputs.tensors.len() + 6);
        retained.extend([
            inputs.text_rows,
            inputs.text_count,
            inputs.text_selected,
            inputs.active_rows,
            inputs.active_row_count,
            inputs.numerical_admissibility,
        ]);
        for (role, index, tensor) in inputs.tensors {
            let (src_ptr, bytes, mut src_layout) = dlpack_ptr_bytes(&tensor, dev)?;
            src_layout.role = role;
            src_layout.index = index;
            if let Some(range) = storage
                .continuation_templates
                .iter()
                .find(|r| r.role == role && r.index == index)
            {
                let dst_slice = storage.allocations[range.storage_slot as usize].slice()?;
                let dst_base = dst_slice.device_ptr_value() + range.offset_bytes;
                let dst_cap = dst_slice.len().saturating_sub(range.offset_bytes as usize);
                if let Some(model_layout) = storage.layouts.get(&(role, index)) {
                    let dst_layout = if inputs.kind.uses_pending_model() {
                        continuation_allocation_layout(*model_layout)?
                    } else {
                        continuation_capacity_layout(*model_layout)?
                    };
                    for (src_off, dst_off, chunk) in tensor_copy_plan(&src_layout, &dst_layout)? {
                        if (dst_off as usize).saturating_add(chunk) > dst_cap {
                            return Err(publication_input_error(
                                "continuation copy chunk exceeds destination allocation",
                            ));
                        }
                        copies.push((src_ptr + src_off, dst_base + dst_off, chunk));
                    }
                } else {
                    let copy_bytes = bytes.min(dst_cap);
                    copies.push((src_ptr, dst_base, copy_bytes));
                }
            }
            retained.push(tensor);
        }

        let cap = self
            .active_capture
            .as_mut()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &mut cap.steps[step_idx];
        let branch = &mut step.branches[bank];
        branch.continuation = Some(DirectPreparedContinuation {
            text: TextBinding {
                rows: rows_ptr,
                count: count_ptr,
                selected: sel_ptr,
            },
            active_rows: act_rows_ptr,
            active_row_count: act_cnt_ptr,
            numerical_admissibility: adm_ptr,
            kind: inputs.kind,
            copies,
        });
        branch.continuation_bound = true;
        step.retained_dlpacks.extend(retained);
        Ok(())
    }

    pub fn copy_model_bank_to_candidate(
        &mut self,
        step_idx: usize,
        bank: usize,
    ) -> Result<(), SemanticTransitionError> {
        let storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let cap = self
            .active_capture
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let update = cap.steps[step_idx].branches[bank]
            .update
            .as_ref()
            .ok_or_else(|| publication_input_error("step branch is not an Update/Control step"))?;
        let src_ptr = storage.allocations[update.active_slot]
            .slice()?
            .device_ptr_value();
        let dst_ptr = storage.allocations[update.candidate_slot]
            .slice()?
            .device_ptr_value();
        async_dtod(&self.inner.stream, dst_ptr, src_ptr, self.slab_bytes)?;

        let mut recorder = self.inner.domain.new_strict_recorder();
        recorder.write(&update.invocation_counter);
        let counter_ptr = update.invocation_counter.device_ptr_value();
        let kernel = self.kernels.model_work_reset.clone();
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            recorder,
            |enqueue| {
                unsafe {
                    kernel.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (32, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (counter_ptr, 3u64, 0u64),
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )
    }

    pub fn prepare_forward_stream(
        &mut self,
        step_idx: usize,
        bank: usize,
        role: usize,
        vocabulary: u64,
        scalar_type: u64,
        block_positions: u64,
    ) -> Result<(), SemanticTransitionError> {
        if role > 1 {
            return Err(publication_input_error(
                "forward stream role must be 0 or 1",
            ));
        }
        let cap = self
            .active_capture
            .as_mut()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &mut cap.steps[step_idx];
        let tv = step
            .training_view
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let geometry = model_forward_stream::StreamGeometry::new(
            tv.row_count(),
            tv.capacity(),
            vocabulary,
            scalar_type,
            block_positions,
        )?;
        if let Some(existing) = step.branches[bank]
            .update
            .as_ref()
            .and_then(|u| u.forward_streams[role].as_ref())
        {
            if existing.geometry == geometry {
                return Ok(());
            }
        }
        let row_cells = tv.row_count() * 4;
        let state = allocate_zeroed_publication::<model_forward_stream::ModelForwardStreamState>(
            &self.inner.provider,
            &self.inner.stream,
            1,
        )?;
        let row_seals = allocate_zeroed_publication::<u64>(
            &self.inner.provider,
            &self.inner.stream,
            row_cells,
        )?;
        let leaves = allocate_zeroed_publication::<model_forward_stream::ModelStreamLeaf>(
            &self.inner.provider,
            &self.inner.stream,
            geometry.leaf_capacity()?,
        )?;
        let update = step.branches[bank]
            .update
            .as_mut()
            .ok_or_else(|| publication_input_error("not an Update/Control branch"))?;
        update.forward_streams[role] = Some(DirectForwardStream {
            role,
            geometry,
            state,
            row_seals,
            leaves,
            kernels: self.kernels.forward_stream.clone(),
            finished: false,
        });
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    pub fn record_forward_stream(
        &mut self,
        step_idx: usize,
        bank: usize,
        role: usize,
        phase: u8,
        row: u64,
        position_begin: u64,
        count: u64,
        logits: Option<DlpackManagedTensor>,
    ) -> Result<(), SemanticTransitionError> {
        if role > 1 || phase > 2 {
            return Err(publication_input_error("invalid forward stream role/phase"));
        }
        let dev = self.device_ordinal() as i32;
        let (logits_ptr, stride_bytes, retained_logits) = if let Some(t) = logits {
            let (ptr, _, layout) = dlpack_ptr_bytes(&t, dev)?;
            (ptr, layout.strides_bytes[0], Some(t))
        } else {
            (0u64, 0u64, None)
        };
        let storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let cap = self
            .active_capture
            .as_mut()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &mut cap.steps[step_idx];
        let tv = step
            .training_view
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let update = step.branches[bank]
            .update
            .as_mut()
            .ok_or_else(|| publication_input_error("not an Update/Control branch"))?;
        let fs = update.forward_streams[role]
            .as_mut()
            .ok_or_else(|| publication_input_error("forward stream not prepared"))?;

        if phase == 2 {
            let mut inc_rec = self.inner.domain.new_strict_recorder();
            inc_rec.read_write(&update.invocation_counter);
            let cnt_ptr = update.invocation_counter.device_ptr_value();
            let inv_k = self.kernels.model_invocation.clone();
            enqueue_recorded(
                &self.inner.domain,
                &mut self.inner.poisoned,
                inc_rec,
                |enqueue| {
                    unsafe {
                        inv_k.launch_in(
                            enqueue,
                            LaunchConfig {
                                grid_dim: (1, 1, 1),
                                block_dim: (1, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (cnt_ptr, 0u64, 1u64),
                        )
                    }
                    .map_err(|e| XlogError::Kernel(e.to_string()))
                },
            )?;
        }

        let work_seq = (role as u64) + 1;
        let inputs = model_forward_stream::ModelForwardStreamInputs {
            control: storage.control.device_ptr_value(),
            lease: step.reader.device_ptr_value(),
            selection: *tv.selection().device_ptr(),
            state: fs.state.device_ptr_value(),
            row_seals: fs.row_seals.device_ptr_value(),
            receipt: update.forward_receipts.device_ptr_value()
                + (role * size_of::<ModelForwardReceipt>()) as u64,
            row_count: fs.geometry.rows,
            capacity: fs.geometry.capacity,
            vocabulary: fs.geometry.vocabulary,
            scalar_type: fs.geometry.scalar_type,
            block_positions: fs.geometry.block_positions,
            role: role as u64,
            row,
            position_begin,
            count,
            logits: logits_ptr,
            position_stride_bytes: stride_bytes,
            work_sequence: work_seq,
            leaf_scratch: fs.leaves.device_ptr_value(),
            leaf_capacity: fs.leaves.len() as u64,
        };
        let leaf_grid = if phase == 1 {
            let bytes = count
                .checked_mul(fs.geometry.vocabulary)
                .and_then(|v| v.checked_mul(fs.geometry.element_bytes()))
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
            u32::try_from(
                bytes
                    .div_ceil(model_forward_stream::MODEL_STREAM_LEAF_BYTES)
                    .div_ceil(128),
            )
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?
            .max(1)
        } else {
            1
        };
        let mut recorder = self.inner.domain.new_strict_recorder();
        storage.record(&mut recorder);
        recorder.read(&step.reader);
        recorder.read(&tv.selection());
        recorder.read_write(&fs.state);
        recorder.read_write(&fs.row_seals);
        recorder.read_write(&fs.leaves);
        recorder.read_write(&update.forward_receipts);
        let k_leaves = fs.kernels[1].clone();
        let k_main = match phase {
            0 => fs.kernels[0].clone(),
            1 => fs.kernels[2].clone(),
            _ => fs.kernels[3].clone(),
        };
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            recorder,
            |enqueue| {
                if phase == 1 {
                    unsafe {
                        k_leaves.launch_in(
                            enqueue,
                            LaunchConfig {
                                grid_dim: (leaf_grid, 1, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (inputs,),
                        )
                    }
                    .map_err(|e| XlogError::Kernel(e.to_string()))?;
                }
                unsafe {
                    k_main.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (if phase == 1 { 256 } else { 1 }, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (inputs,),
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )?;
        if phase == 2 {
            fs.finished = true;
        }
        if let Some(t) = retained_logits {
            step.retained_dlpacks.push(t);
        }
        Ok(())
    }

    pub fn prepare_canary_stream(
        &mut self,
        step_idx: usize,
        bank: usize,
    ) -> Result<[u64; 5], SemanticTransitionError> {
        let cap = self
            .active_capture
            .as_mut()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &mut cap.steps[step_idx];
        let tv = step
            .training_view
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let canary_rows = tv.canary_rows();
        let update = step.branches[bank]
            .update
            .as_mut()
            .ok_or_else(|| publication_input_error("not an Update/Control branch"))?;
        let geometry = update.forward_streams[0]
            .as_ref()
            .ok_or_else(|| publication_input_error("prepare baseline forward stream first"))?
            .geometry;
        if let Some(existing) = update.canary_stream.as_ref() {
            if existing.geometry == geometry {
                return Ok(canary_rows);
            }
        }
        let state = allocate_zeroed_publication::<model_forward_stream::ModelCanaryStreamState>(
            &self.inner.provider,
            &self.inner.stream,
            1,
        )?;
        let receipt = allocate_zeroed_publication::<model_forward_stream::ModelCanaryStreamReceipt>(
            &self.inner.provider,
            &self.inner.stream,
            1,
        )?;
        let position_scratch =
            allocate_zeroed_publication::<model_forward_stream::ModelCanaryStreamPosition>(
                &self.inner.provider,
                &self.inner.stream,
                usize::try_from(geometry.block_positions.min(geometry.capacity))
                    .map_err(|_| SemanticTransitionError::GenerationExhausted)?,
            )?;
        update.canary_stream = Some(DirectCanaryStream {
            geometry,
            state,
            receipt,
            position_scratch,
            kernels: self.kernels.canary_stream.clone(),
            finished: false,
        });
        Ok(canary_rows)
    }

    #[expect(clippy::too_many_arguments)]
    pub fn record_canary_stream(
        &mut self,
        step_idx: usize,
        bank: usize,
        phase: u8,
        canary_index: u64,
        position_begin: u64,
        count: u64,
        baseline_logits: Option<DlpackManagedTensor>,
        candidate_logits: Option<DlpackManagedTensor>,
    ) -> Result<(), SemanticTransitionError> {
        if phase > 2 {
            return Err(publication_input_error("invalid canary stream phase"));
        }
        let dev = self.device_ordinal() as i32;
        let (base_ptr, stride_bytes, ret_base) = if let Some(t) = baseline_logits {
            let (ptr, _, layout) = dlpack_ptr_bytes(&t, dev)?;
            (ptr, layout.strides_bytes[0], Some(t))
        } else {
            (0u64, 0u64, None)
        };
        let (cand_ptr, _, ret_cand) = if let Some(t) = candidate_logits {
            let (ptr, _, _) = dlpack_ptr_bytes(&t, dev)?;
            (ptr, 0u64, Some(t))
        } else {
            (0u64, 0u64, None)
        };
        let storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let task_words = &self
            .inner
            .task
            .as_ref()
            .ok_or(SemanticTransitionError::InvalidTaskBank)?
            .1;
        let cap = self
            .active_capture
            .as_mut()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &mut cap.steps[step_idx];
        let tv = step
            .training_view
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let update = step.branches[bank]
            .update
            .as_mut()
            .ok_or_else(|| publication_input_error("not an Update/Control branch"))?;
        let fs0 = update.forward_streams[0]
            .as_ref()
            .ok_or_else(|| publication_input_error("missing baseline forward stream"))?;
        let fs1 = update.forward_streams[1]
            .as_ref()
            .ok_or_else(|| publication_input_error("missing candidate forward stream"))?;
        let cs = update
            .canary_stream
            .as_mut()
            .ok_or_else(|| publication_input_error("canary stream not prepared"))?;

        let inputs = model_forward_stream::ModelCanaryStreamInputs {
            control: storage.control.device_ptr_value(),
            lease: step.reader.device_ptr_value(),
            selection: *tv.selection().device_ptr(),
            roster_rows: *tv.roster_rows().device_ptr(),
            objective: *tv.objective().device_ptr(),
            canaries: *tv.canaries().device_ptr(),
            protected_members: *tv.protected_members().device_ptr(),
            protected_member_count: tv.protected_members().len() as u64,
            task: task_words.device_ptr_value(),
            task_words: task_words.len() as u64,
            retention_labels: *tv.retention_labels().device_ptr(),
            kinds: *tv.kinds().device_ptr(),
            state: cs.state.device_ptr_value(),
            receipt: cs.receipt.device_ptr_value(),
            baseline_state: fs0.state.device_ptr_value(),
            candidate_state: fs1.state.device_ptr_value(),
            baseline_row_seals: fs0.row_seals.device_ptr_value(),
            candidate_row_seals: fs1.row_seals.device_ptr_value(),
            forward_receipts: update.forward_receipts.device_ptr_value(),
            canary_index,
            position_begin,
            count,
            baseline_logits: base_ptr,
            candidate_logits: cand_ptr,
            position_stride_bytes: stride_bytes,
            baseline_leaf_scratch: fs0.leaves.device_ptr_value(),
            candidate_leaf_scratch: fs1.leaves.device_ptr_value(),
            leaf_capacity: fs0.leaves.len() as u64,
            position_scratch: cs.position_scratch.device_ptr_value(),
        };
        let leaf_grid = if phase == 1 {
            let bytes = count
                .checked_mul(cs.geometry.vocabulary)
                .and_then(|v| v.checked_mul(cs.geometry.element_bytes()))
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
            u32::try_from(
                bytes
                    .div_ceil(model_forward_stream::MODEL_STREAM_LEAF_BYTES)
                    .div_ceil(128),
            )
            .map_err(|_| SemanticTransitionError::GenerationExhausted)?
            .max(1)
        } else {
            1
        };
        let pos_grid = if phase == 1 {
            u32::try_from(count.div_ceil(128))
                .map_err(|_| SemanticTransitionError::GenerationExhausted)?
                .max(1)
        } else {
            1
        };
        let mut recorder = self.inner.domain.new_strict_recorder();
        storage.record(&mut recorder);
        recorder.read(&step.reader);
        recorder.read(&tv.selection());
        recorder.read(&tv.roster_rows());
        recorder.read(&tv.objective());
        recorder.read(&tv.canaries());
        recorder.read(&tv.protected_members());
        recorder.read(task_words);
        recorder.read(&tv.retention_labels());
        recorder.read(&tv.kinds());
        recorder.read(&fs0.state);
        recorder.read(&fs1.state);
        recorder.read(&fs0.row_seals);
        recorder.read(&fs1.row_seals);
        recorder.read(&update.forward_receipts);
        recorder.read_write(&fs0.leaves);
        recorder.read_write(&fs1.leaves);
        recorder.read_write(&cs.state);
        recorder.read_write(&cs.receipt);
        recorder.read_write(&cs.position_scratch);
        let k_leaves = cs.kernels[1].clone();
        let k_pos = cs.kernels[2].clone();
        let k_main = match phase {
            0 => cs.kernels[0].clone(),
            1 => cs.kernels[3].clone(),
            _ => cs.kernels[4].clone(),
        };
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            recorder,
            |enqueue| {
                if phase == 1 {
                    unsafe {
                        k_leaves.launch_in(
                            enqueue,
                            LaunchConfig {
                                grid_dim: (leaf_grid, 2, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (inputs,),
                        )
                    }
                    .map_err(|e| XlogError::Kernel(e.to_string()))?;
                    unsafe {
                        k_pos.launch_in(
                            enqueue,
                            LaunchConfig {
                                grid_dim: (pos_grid, 1, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (inputs,),
                        )
                    }
                    .map_err(|e| XlogError::Kernel(e.to_string()))?;
                }
                unsafe {
                    k_main.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (if phase == 1 { 256 } else { 1 }, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (inputs,),
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )?;
        if phase == 2 {
            cs.finished = true;
        }
        if let Some(t) = ret_base {
            step.retained_dlpacks.push(t);
        }
        if let Some(t) = ret_cand {
            step.retained_dlpacks.push(t);
        }
        Ok(())
    }

    pub fn evaluate_update_canaries(
        &mut self,
        step_idx: usize,
        bank: usize,
        numerical_admissibility: DlpackManagedTensor,
        accounted_external_bytes: u64,
    ) -> Result<(), SemanticTransitionError> {
        let dev = self.device_ordinal() as i32;
        let (adm_ptr, _, _) = dlpack_ptr_bytes(&numerical_admissibility, dev)?;
        let cap = self
            .active_capture
            .as_mut()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &mut cap.steps[step_idx];
        let update = step.branches[bank]
            .update
            .as_mut()
            .ok_or_else(|| publication_input_error("not an Update/Control branch"))?;
        update.numerical_admissibility_ptr = adm_ptr;
        update.accounted_external_bytes = accounted_external_bytes;
        update.canaries_evaluated = true;
        step.retained_dlpacks.push(numerical_admissibility);
        Ok(())
    }

    pub fn reduce_group_critic(
        &mut self,
        step_idx: usize,
        count: u64,
    ) -> Result<(), SemanticTransitionError> {
        let cap = self
            .active_capture
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let tv = cap.steps[step_idx]
            .training_view
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let terms = tv.critic_terms();
        let total = tv.critic_total();
        let objective = tv.objective();
        let mut recorder = self.inner.domain.new_strict_recorder();
        recorder.read(&terms);
        recorder.read(&objective);
        recorder.write(&total);
        recorder.read_write(&self.native_work_sink);
        let work_ptr = self.native_work_sink.device_ptr_value();
        let kernel = self.kernels.group_critic_reduce.clone();
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            recorder,
            |enqueue| {
                unsafe {
                    kernel.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (1, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (
                            *terms.device_ptr(),
                            *total.device_ptr(),
                            count,
                            *objective.device_ptr(),
                            work_ptr,
                        ),
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )
    }

    pub fn compute_policy_vjp(
        &mut self,
        segment_id: u64,
        step_idx: usize,
        bank: usize,
        score_cotangents: DlpackManagedTensor,
    ) -> Result<DirectPolicyGradients, SemanticTransitionError> {
        let dev = self.device_ordinal() as i32;
        let (cot_ptr, cot_bytes, _) = dlpack_ptr_bytes(&score_cotangents, dev)?;
        if cot_bytes != COMPONENT_COUNT * size_of::<f64>() {
            return Err(publication_input_error(
                "score_cotangents must be FP64[136]",
            ));
        }
        let needs_lazy_adjoint = self
            .retained_policies
            .get(&(segment_id, step_idx, bank))
            .ok_or_else(|| {
                publication_input_error(
                    "no retained Proposal policy tape for (segment, step, bank)",
                )
            })?
            .policy
            .temporal_adjoints
            .is_none();
        if needs_lazy_adjoint && self.direct_vjp_adjoint.is_none() {
            self.direct_vjp_adjoint = Some(self.inner.allocate_fp32_policy_adjoint()?);
        }
        let retained = self
            .retained_policies
            .get(&(segment_id, step_idx, bank))
            .ok_or_else(|| {
                publication_input_error(
                    "no retained Proposal policy tape for (segment, step, bank)",
                )
            })?;
        let policy = &retained.policy;
        let adjoint = policy
            .temporal_adjoints
            .as_ref()
            .or(self.direct_vjp_adjoint.as_ref())
            .ok_or(SemanticTransitionError::NotBound)?;

        let mut descriptor = self.inner.descriptor();
        descriptor.support = retained.support.device_ptr_value();
        descriptor.receipts = retained.receipts.device_ptr_value();
        descriptor.state = retained.state.device_ptr_value();
        descriptor.policy = SemanticTransitionSession::retained_policy_descriptor(policy.as_ref());
        descriptor.backward = PolicyBackward {
            mode: 0,
            cotangents: cot_ptr,
            score_cotangent_snapshot: cot_ptr,
            parameters: adjoint.parameters.device_ptr_value(),
            text: adjoint.text_logits.device_ptr_value(),
            baselines: adjoint.component_baselines.device_ptr_value(),
            recurrent: adjoint.recurrent.device_ptr_value(),
            scores: adjoint.scores.device_ptr_value(),
            status: adjoint.status.device_ptr_value(),
            parameter_cells: policy.parameters.len() as u64,
            text_cells: policy.text_logits.len() as u64,
            work: adjoint.work.device_ptr_value(),
            numerical: adjoint
                .numerical
                .as_ref()
                .map_or_else(PolicyAdjointNumericalDescriptor::default, |n| {
                    n.descriptor()
                }),
            ..PolicyBackward::default()
        };

        let mut recorder = self.inner.domain.new_strict_recorder();
        recorder.read(&retained.support);
        recorder.read(&retained.receipts);
        recorder.read(&retained.state);
        recorder.read(&self.inner.device_codebooks);
        recorder.read(&self.inner.device_components);
        recorder.read(&policy.parameters);
        recorder.read(&policy.recurrent);
        recorder.read(&policy.text_logits);
        recorder.read(&policy.component_baselines);
        recorder.read(&policy.retained_scores);
        recorder.read(&policy.final_masks);
        recorder.read(&policy.active_sets);
        recorder.read(&policy.pwl_cells);
        recorder.read(&policy.selected_score_vjps);
        policy.numerical.record(&mut recorder);
        recorder.write(&self.inner.scratch);
        recorder.write(&policy.hidden);
        recorder.write(&policy.scores);
        recorder.write(&adjoint.parameters);
        recorder.write(&adjoint.text_logits);
        recorder.write(&adjoint.component_baselines);
        recorder.write(&adjoint.recurrent);
        recorder.write(&adjoint.scores);
        recorder.write(&adjoint.coefficients);
        recorder.write(&adjoint.status);
        recorder.write(&adjoint.work);
        if let Some(num) = &adjoint.numerical {
            for buf in num.buffers() {
                recorder.write(buf);
            }
        }

        let execute = self.inner.execute_policy_backward.clone();
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            recorder,
            |enqueue| {
                unsafe {
                    execute.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (descriptor,),
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )?;

        if let Some(cap) = &mut self.active_capture {
            if let Some(step) = cap.steps.first_mut() {
                step.retained_dlpacks.push(score_cotangents);
            }
        }

        let guard = Arc::clone(&self.inner.publication_issuer);
        let pub_arc = Some(Arc::clone(&retained.publication));
        let owner_arc = Some(Arc::clone(adjoint) as Arc<dyn Send + Sync>);
        let exp_f32 = |slice: &TrackedCudaSlice<f32>| {
            let n = slice.len() as i64;
            export_owned_allocation(
                view_as_bytes(slice.view()),
                vec![n],
                vec![1],
                (2, 32),
                dev,
                Arc::clone(&guard),
                pub_arc.clone(),
                None,
                owner_arc.clone(),
            )
        };
        let status = export_owned_allocation(
            view_as_bytes(adjoint.status.view()),
            vec![adjoint.status.len() as i64],
            vec![1],
            (1, 64),
            dev,
            Arc::clone(&guard),
            pub_arc.clone(),
            None,
            owner_arc.clone(),
        );
        Ok(DirectPolicyGradients {
            parameter_grads: exp_f32(&adjoint.parameters),
            text_logit_grads: exp_f32(&adjoint.text_logits),
            baseline_grads: exp_f32(&adjoint.component_baselines),
            recurrent_grads: exp_f32(&adjoint.recurrent),
            score_grads: exp_f32(&adjoint.scores),
            status,
        })
    }
}

impl DirectSemanticSession {
    /// Record continuation staging + (optional Update admissibility) +
    /// **`semantic_transition_execute`** (sole atomic `PublicationWord` CAS)!
    pub fn record_step_transition(
        &mut self,
        step_idx: usize,
        bank: usize,
    ) -> Result<(), SemanticTransitionError> {
        let storage = Arc::clone(
            self.inner
                .publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
        );
        let task_words = self
            .inner
            .task
            .as_ref()
            .ok_or(SemanticTransitionError::InvalidTaskBank)?
            .1
            .retain();
        let stream = Arc::clone(&self.inner.stream);
        let cap = self
            .active_capture
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &cap.steps[step_idx];
        let branch = &step.branches[bank];
        let cont = branch
            .continuation
            .as_ref()
            .ok_or_else(|| publication_input_error("step continuation not prepared"))?;

        let sink_ptr = self.native_work_sink.device_ptr_value();
        let mut model_work_input = ModelWorkInput::default();
        if let Some(update) = &branch.update {
            let tv = step
                .training_view
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?;
            let fs0 = update.forward_streams[0]
                .as_ref()
                .ok_or_else(|| publication_input_error("missing baseline forward stream"))?;
            let fs1 = update.forward_streams[1]
                .as_ref()
                .ok_or_else(|| publication_input_error("missing candidate forward stream"))?;
            let cs = update
                .canary_stream
                .as_ref()
                .ok_or_else(|| publication_input_error("missing canary stream"))?;
            model_work_input = ModelWorkInput {
                events: 0,
                count: 2,
                bound: 0,
                invocation_counter: update.invocation_counter.device_ptr_value(),
            };
            let accounted_reserved_bytes = update
                .accounted_external_bytes
                .saturating_add(self.inner.provider.memory().allocated_bytes());
            let (retention_anchor_ptr, retention_anchor_lower_bits) =
                if let Some(lower) = self.retention_anchor_lower_bound {
                    let buf = self.retention_anchor_buf.as_ref().ok_or_else(|| {
                        publication_input_error("retention anchor enabled without GPU buffer")
                    })?;
                    (buf.device_ptr_value(), lower.to_bits())
                } else {
                    (0, 0)
                };
            let canary_inputs = ModelUpdateCanaryInputs {
                control: storage.control.device_ptr_value(),
                lease: step.reader.device_ptr_value(),
                selection: *tv.selection().device_ptr(),
                roster_rows: *tv.roster_rows().device_ptr(),
                objective: *tv.objective().device_ptr(),
                canaries: *tv.canaries().device_ptr(),
                canary_count: tv.canaries().len() as u64,
                protected_members: *tv.protected_members().device_ptr(),
                protected_member_count: tv.protected_members().len() as u64,
                task: task_words.device_ptr_value(),
                task_words: task_words.len() as u64,
                evidence: update.evidence.device_ptr_value(),
                evidence_count: update.evidence.len() as u64,
                forward_receipts: update.forward_receipts.device_ptr_value(),
                retention_labels: *tv.retention_labels().device_ptr(),
                kinds: *tv.kinds().device_ptr(),
                baseline_state: fs0.state.device_ptr_value(),
                candidate_state: fs1.state.device_ptr_value(),
                baseline_row_seals: fs0.row_seals.device_ptr_value(),
                candidate_row_seals: fs1.row_seals.device_ptr_value(),
                comparison_state: cs.state.device_ptr_value(),
                comparison_receipt: cs.receipt.device_ptr_value(),
                scalar_type: fs0.geometry.scalar_type,
                row_count: fs0.geometry.rows,
                capacity: fs0.geometry.capacity,
                vocabulary: fs0.geometry.vocabulary,
                block_positions: fs0.geometry.block_positions,
                model_work: model_work_input,
                accounted_reserved_bytes,
                copy_bytes: 0,
                admissibility_source: if update.numerical_admissibility_ptr != 0 {
                    update.numerical_admissibility_ptr
                } else {
                    cont.numerical_admissibility
                },
                results: update.canary_results.device_ptr_value(),
                admissibility_destination: update.admissibility.device_ptr_value(),
                refusal_destination: update.refusal.device_ptr_value(),
                native_work: sink_ptr,
                retention_anchor: retention_anchor_ptr,
                retention_anchor_lower_bits,
            };
            let mut adm_rec = self.inner.domain.new_strict_recorder();
            storage.record(&mut adm_rec);
            adm_rec.read(&step.reader);
            adm_rec.read(&update.invocation_counter);
            adm_rec.read(&update.forward_receipts);
            adm_rec.read(&update.evidence);
            adm_rec.read(&fs0.state);
            adm_rec.read(&fs1.state);
            adm_rec.read(&fs0.row_seals);
            adm_rec.read(&fs1.row_seals);
            adm_rec.read(&cs.state);
            adm_rec.read(&cs.receipt);
            adm_rec.read(&task_words);
            adm_rec.read(&tv.selection());
            adm_rec.read(&tv.roster_rows());
            adm_rec.read(&tv.objective());
            adm_rec.read(&tv.canaries());
            adm_rec.read(&tv.protected_members());
            adm_rec.read(&tv.retention_labels());
            adm_rec.read(&tv.kinds());
            adm_rec.write(&update.canary_results);
            adm_rec.write(&update.admissibility);
            adm_rec.write(&update.refusal);
            adm_rec.read_write(&self.native_work_sink);
            if self.retention_anchor_lower_bound.is_some() {
                if let Some(buf) = &self.retention_anchor_buf {
                    adm_rec.read_write(buf);
                }
            }
            let adm_k = self.kernels.update_admissibility.clone();
            enqueue_recorded(
                &self.inner.domain,
                &mut self.inner.poisoned,
                adm_rec,
                |enqueue| {
                    unsafe {
                        adm_k.launch_in(
                            enqueue,
                            LaunchConfig {
                                grid_dim: (1, 1, 1),
                                block_dim: (1, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (canary_inputs,),
                        )
                    }
                    .map_err(|e| XlogError::Kernel(e.to_string()))
                },
            )?;
        }

        let (src_table, src_dir) = if cont.kind.uses_pending_model() {
            (
                self.pending_table_full
                    .as_ref()
                    .ok_or(SemanticTransitionError::NotBound)?,
                self.continuation_dir_full
                    .as_ref()
                    .ok_or(SemanticTransitionError::NotBound)?,
            )
        } else {
            (
                self.pending_table_suffix
                    .as_ref()
                    .ok_or(SemanticTransitionError::NotBound)?,
                self.continuation_dir_suffix
                    .as_ref()
                    .ok_or(SemanticTransitionError::NotBound)?,
            )
        };
        if let Some(table_slot) = self.continuation_table_slot {
            let dst_table_ptr = storage.allocations[table_slot].slice()?.device_ptr_value();
            async_dtod(
                &stream,
                dst_table_ptr,
                src_table.device_ptr_value(),
                src_table.len(),
            )?;
        }
        async_dtod(
            &stream,
            storage.continuation_directory.device_ptr_value(),
            src_dir.device_ptr_value(),
            src_dir.len() * size_of::<PublicationRange>(),
        )?;
        let mut copied_bytes = 0u64;
        for &(src, dst, bytes) in &cont.copies {
            async_dtod(&stream, dst, src, bytes)?;
            copied_bytes = copied_bytes.saturating_add(bytes as u64);
        }

        let mut cont_inputs = ContinuationInputs {
            text: cont.text,
            active_rows: cont.active_rows,
            active_row_count: cont.active_row_count,
            numerical_admissibility: cont.numerical_admissibility,
            transition_kind: cont.kind.code(),
            authority_bytes: cap.authority_bytes,
            training_selection: if cont.kind.uses_pending_model() {
                step.training_view
                    .as_ref()
                    .map_or(0, |tv| *tv.selection().device_ptr())
            } else {
                0
            },
            model_update_bindings: 0,
            model_update_binding_count: 0,
            model_update_admissibility: 0,
            model_update_refusal: 0,
            model_update_canary_results: 0,
            model_update_canaries: 0,
            numerical_blocks: 0,
            physical_blocks: 0,
            model_schema_digest: Identity256::default(),
            model_identity: Identity256::default(),
            model_contract: 0,
            model_contract_bytes: 0,
            capacity_refusal_source: 0,
            capacity_refusal: 0,
            capacity_allocation_ordinal: 0,
            capacity_bytes: 0,
        };
        if let Some(update) = &branch.update {
            let tv = step
                .training_view
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?;
            cont_inputs.model_update_bindings = update.model_update_binding.device_ptr_value();
            cont_inputs.model_update_binding_count = 1;
            cont_inputs.model_update_admissibility = update.admissibility.device_ptr_value();
            cont_inputs.model_update_refusal = update.refusal.device_ptr_value();
            cont_inputs.model_update_canary_results = update.canary_results.device_ptr_value();
            cont_inputs.model_update_canaries = *tv.canaries().device_ptr();
        }
        let mut cont_rec = self.inner.domain.new_strict_recorder();
        storage.record(&mut cont_rec);
        cont_rec.read(&step.reader);
        cont_rec.read_write(&self.native_work_sink);
        if let Some(tv) = &step.training_view {
            cont_rec.read(&tv.selection());
            cont_rec.read(&tv.canaries());
        }
        if let Some(update) = &branch.update {
            cont_rec.read(&update.model_update_binding);
            cont_rec.read(&update.admissibility);
            cont_rec.read(&update.refusal);
            cont_rec.read(&update.canary_results);
        }
        let prep_cont_k = self.kernels.prepare_continuation.clone();
        let copy_cmds = cont.copies.len() as u64;
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            cont_rec,
            |enqueue| {
                unsafe {
                    prep_cont_k.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (
                            storage.control.device_ptr_value(),
                            step.reader.device_ptr_value(),
                            cont_inputs,
                            sink_ptr,
                            copied_bytes,
                            copy_cmds,
                        ),
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )?;

        let policy_desc = if let Some(pol) = &branch.policy {
            if branch.policy_bound {
                SemanticTransitionSession::retained_policy_descriptor(pol.as_ref())
            } else {
                PolicyDescriptor::default()
            }
        } else {
            PolicyDescriptor::default()
        };
        let logits_ptr = if let Some(pol) = &branch.policy {
            if branch.policy_bound {
                pol.text_logits.device_ptr_value()
            } else {
                branch.logits.device_ptr_value()
            }
        } else {
            branch.logits.device_ptr_value()
        };
        let mut descriptor = self
            .inner
            .descriptor()
            .with_transition(TransitionKernelPointers {
                logits: logits_ptr,
                support: branch.support.device_ptr_value(),
                receipts: branch.receipts.device_ptr_value(),
                state: branch.state.device_ptr_value(),
                lease: step.reader.device_ptr_value(),
                text: cont.text,
                policy: policy_desc,
                model_work: model_work_input,
            });
        descriptor.publication.native_work = 0;
        descriptor.policy_work = 0;
        descriptor.policy_score = 0;
        descriptor.replay = prepared_replay::PreparedReplayDescriptor::default();

        let mut exec_rec = self.inner.kernel_recorder()?;
        exec_rec.read_write(&branch.logits);
        exec_rec.read_write(&branch.support);
        exec_rec.write(&branch.receipts);
        exec_rec.read_write(&branch.state);
        exec_rec.read(&step.reader);
        if let Some(pol) = &branch.policy {
            if branch.policy_bound {
                exec_rec.read(&pol.parameters);
                exec_rec.read(&pol.text_logits);
                exec_rec.read(&pol.component_baselines);
                exec_rec.read_write(&pol.hidden);
                exec_rec.read_write(&pol.scores);
                exec_rec.read_write(&pol.retained_scores);
                exec_rec.read_write(&pol.final_masks);
                exec_rec.read_write(&pol.active_sets);
                exec_rec.read_write(&pol.pwl_cells);
                exec_rec.read_write(&pol.selected_score_vjps);
                exec_rec.read_write(&pol.recurrent);
                pol.numerical.record(&mut exec_rec);
            }
        }
        if let Some(update) = &branch.update {
            exec_rec.read(&update.invocation_counter);
            exec_rec.read(&update.model_update_binding);
            exec_rec.read(&update.admissibility);
            exec_rec.read(&update.refusal);
            exec_rec.read(&update.canary_results);
        }
        let execute = self.inner.execute.clone();
        let admissible_text = self.kernels.policy_uniform_admissible_text.clone();
        let has_policy = descriptor.policy.z != 0;
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            exec_rec,
            |enqueue| {
                if has_policy {
                    unsafe {
                        admissible_text.launch_in(
                            enqueue,
                            LaunchConfig {
                                grid_dim: (256, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (descriptor.policy,),
                        )
                    }
                    .map_err(|e| XlogError::Kernel(e.to_string()))?;
                }
                unsafe {
                    execute.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (descriptor,),
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )?;
        Ok(())
    }

    pub fn record_step_drain_gate(
        &mut self,
        step_idx: usize,
        conditional_handle: u64,
    ) -> Result<(), SemanticTransitionError> {
        let cap = self
            .active_capture
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &cap.steps[step_idx];
        let mut recorder = self.inner.domain.new_strict_recorder();
        recorder.read(&step.reader);
        let args = (
            step.reader.device_ptr_value(),
            SemanticTransitionKind::Drain.code(),
            conditional_handle,
        );
        let kernel = self.kernels.step_kind_gate.clone();
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            recorder,
            |enqueue| {
                unsafe {
                    kernel.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (1, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        args,
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )
    }

    pub fn record_step_drain(&mut self, step_idx: usize) -> Result<(), SemanticTransitionError> {
        let storage = Arc::clone(
            self.inner
                .publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
        );
        let cap = self
            .active_capture
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &cap.steps[step_idx];
        let mut rec1 = self.inner.domain.new_strict_recorder();
        storage.record(&mut rec1);
        rec1.read(&step.reader);
        let prep_drain = self.kernels.prepare_drain.clone();
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            rec1,
            |enqueue| {
                unsafe {
                    prep_drain.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (1, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (
                            storage.control.device_ptr_value(),
                            step.reader.device_ptr_value(),
                        ),
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )?;
        let mut descriptor = self
            .inner
            .descriptor()
            .with_transition(TransitionKernelPointers {
                logits: self.inner.logits.device_ptr_value(),
                support: self.inner.support.device_ptr_value(),
                receipts: self.inner.receipts.device_ptr_value(),
                state: self.inner.state.device_ptr_value(),
                lease: step.reader.device_ptr_value(),
                text: TextBinding::default(),
                policy: PolicyDescriptor::default(),
                model_work: ModelWorkInput::default(),
            });
        descriptor.publication.native_work = 0;
        descriptor.policy_work = 0;
        descriptor.policy_score = 0;
        descriptor.replay = prepared_replay::PreparedReplayDescriptor::default();
        let mut rec2 = self.inner.kernel_recorder()?;
        rec2.read(&step.reader);
        let execute = self.inner.execute.clone();
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            rec2,
            |enqueue| {
                unsafe {
                    execute.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (descriptor,),
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )
    }

    pub fn record_step_active_gate(
        &mut self,
        step_idx: usize,
        conditional_handle: u64,
    ) -> Result<(), SemanticTransitionError> {
        let cap = self
            .active_capture
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &cap.steps[step_idx];
        let mut recorder = self.inner.domain.new_strict_recorder();
        recorder.read(&step.reader);
        let kernel = self.kernels.step_active_gate.clone();
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            recorder,
            |enqueue| {
                unsafe {
                    kernel.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (1, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (step.reader.device_ptr_value(), conditional_handle),
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )
    }

    pub fn record_step_release(&mut self, step_idx: usize) -> Result<(), SemanticTransitionError> {
        let storage = Arc::clone(
            self.inner
                .publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
        );
        let cap = self
            .active_capture
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let step = &cap.steps[step_idx];
        let mut recorder = self.inner.domain.new_strict_recorder();
        storage.record(&mut recorder);
        recorder.read_write(&step.reader);
        recorder.read(&step.step_inputs.header);
        recorder.write(&step.result);
        let res_k = self.kernels.step_result.clone();
        let rel_k = self.kernels.step_release.clone();
        let ctrl_ptr = storage.control.device_ptr_value();
        let rdr_ptr = step.reader.device_ptr_value();
        let res_ptr = step.result.device_ptr_value();
        let hdr_ptr = step.step_inputs.header.device_ptr_value();
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            recorder,
            |enqueue| {
                unsafe {
                    res_k.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (1, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (ctrl_ptr, rdr_ptr, res_ptr, hdr_ptr, 0u64, 0u64, 0u64, 0u64),
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))?;
                unsafe {
                    rel_k.launch_in(
                        enqueue,
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (1, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (ctrl_ptr, rdr_ptr),
                    )
                }
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )?;
        Ok(())
    }

    pub fn finish_capture_segment(
        &mut self,
        builder: ConditionalCudaGraphSequenceBuilder,
    ) -> Result<u64, SemanticTransitionError> {
        let cap = self
            .active_capture
            .take()
            .ok_or(SemanticTransitionError::NotBound)?;
        let graph = builder
            .instantiate()
            .map_err(|e| runtime_error("CUDA graph instantiate", e))?;
        let id = cap.segment_id;
        graph
            .upload_cold(&self.inner.stream)
            .map_err(|e| runtime_error("CUDA graph cold upload", e))?;
        self.inner.graph.enter_transition();
        self.inner.retain_graph_retirement(&graph);
        self.segments.insert(
            id,
            DirectCapturedSegment {
                id,
                graph,
                steps: cap.steps,
                authority_slot: cap.authority_slot,
                authority_capacity: cap.authority_capacity,
                authority_bytes: cap.authority_bytes,
                required_initial_bank: cap.required_initial_bank,
            },
        );
        Ok(id)
    }

    /// Cold authority ingress before opening the CUPTI ZERO TRANSFER interval.
    pub fn upload_segment_authority(
        &mut self,
        segment_id: u64,
        authority_decisions: Option<&[u8]>,
    ) -> Result<(), SemanticTransitionError> {
        let Some(auth_bytes) = authority_decisions else {
            return Ok(());
        };
        let storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let seg = self
            .segments
            .get(&segment_id)
            .ok_or(SemanticTransitionError::NotBound)?;
        if let Some(slot) = seg.authority_slot {
            if auth_bytes.len() > seg.authority_capacity
                || (seg.authority_bytes != 0 && auth_bytes.len() as u64 != seg.authority_bytes)
            {
                return Err(publication_input_error(
                    "authority decisions length differs from captured continuation authority_bytes",
                ));
            }
            let dst = storage.allocations[slot].slice()?.device_ptr_value();
            sync_htod_slice(&self.inner.stream, auth_bytes, dst)?;
        }
        Ok(())
    }

    pub fn launch_segment(
        &mut self,
        segment_id: u64,
    ) -> Result<DirectHostIoDelta, SemanticTransitionError> {
        let seg = self
            .segments
            .get(&segment_id)
            .ok_or(SemanticTransitionError::NotBound)?;
        let before = self.inner.host_io_stats();
        seg.graph
            .launch(&self.inner.stream)
            .map_err(|e| runtime_error("cuGraphLaunch", e))?;
        self.inner
            .stream
            .synchronize()
            .map_err(|e| runtime_error("segment stream synchronize", e))?;
        let after = self.inner.host_io_stats();
        Ok(DirectHostIoDelta {
            htod_bytes: after.htod_bytes.saturating_sub(before.htod_bytes),
            dtoh_bytes: after.dtoh_bytes.saturating_sub(before.dtoh_bytes),
            htod_calls: after.htod_calls.saturating_sub(before.htod_calls),
            dtoh_calls: after.dtoh_calls.saturating_sub(before.dtoh_calls),
            observation_bytes: after
                .observation_bytes
                .saturating_sub(before.observation_bytes),
            observation_calls: after
                .observation_calls
                .saturating_sub(before.observation_calls),
        })
    }

    pub fn observe_segment(
        &mut self,
        segment_id: u64,
    ) -> Result<Vec<DirectStepOutcome>, SemanticTransitionError> {
        let storage = Arc::clone(
            self.inner
                .publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
        );
        let stream = Arc::clone(&self.inner.stream);
        let seg = self
            .segments
            .get_mut(&segment_id)
            .ok_or(SemanticTransitionError::NotBound)?;
        let mut outcomes = Vec::with_capacity(seg.steps.len());
        for step in &mut seg.steps {
            let lease =
                sync_dtoh_vec::<PublicationLease>(&stream, step.reader.device_ptr_value(), 1)?[0];
            let res =
                sync_dtoh_vec::<PreparedStepResult>(&stream, step.result.device_ptr_value(), 1)?[0];
            let executed_bank = (lease.bank & 1) as usize;
            let branch = &mut step.branches[executed_bank];
            let dev_state =
                sync_dtoh_vec::<DeviceState>(&stream, branch.state.device_ptr_value(), 1)?[0];
            let receipts = sync_dtoh_vec::<SemanticTransitionReceipt>(
                &stream,
                branch.receipts.device_ptr_value(),
                COMPONENT_COUNT,
            )?;
            let mut action_receipt_words = Vec::with_capacity(COMPONENT_COUNT * 4);
            for r in &receipts {
                action_receipt_words.push(u64::from(r.ordinal));
                action_receipt_words.push(u64::from(r.lane));
                action_receipt_words.push(u64::from(r.kind));
                action_receipt_words.push(u64::from(r.choice));
            }
            let (canary_results, canary_refusal) = if let Some(upd) = &branch.update {
                let cr = sync_dtoh_vec::<SemanticTrainingCanaryResultRecord>(
                    &stream,
                    upd.canary_results.device_ptr_value(),
                    5,
                )?;
                let rf = sync_dtoh_vec::<SemanticTrainingCanaryRefusalRecord>(
                    &stream,
                    upd.refusal.device_ptr_value(),
                    1,
                )?[0];
                let cr_arr: [SemanticTrainingCanaryResultRecord; 5] = cr
                    .try_into()
                    .ok()
                    .ok_or(SemanticTransitionError::ObservationMismatch)?;
                (Some(cr_arr), Some(rf))
            } else {
                (None, None)
            };
            if step.requested_kind == SemanticTransitionKind::Proposal {
                if let Some(pol) = branch.policy.take() {
                    self.retained_policies.insert(
                        (segment_id, step.step_index, executed_bank),
                        RetainedDirectPolicy {
                            policy: pol,
                            support: branch.support.retain(),
                            receipts: branch.receipts.retain(),
                            state: branch.state.retain(),
                            publication: Arc::clone(&storage),
                            step_inputs: Arc::clone(&step.step_inputs),
                        },
                    );
                }
            }
            outcomes.push(DirectStepOutcome {
                step_index: step.step_index,
                requested_kind: step.requested_kind,
                executed_kind: res.attempt.transition_kind,
                status: dev_state.status,
                refusal: res.refusal,
                advanced: res.advanced != 0,
                base_word: res.attempt.base_word,
                published_word: res.word,
                logical_digest: res.header.logical_digest,
                model_generation: res.header.model_generation,
                prefix_extent: res.header.prefix_extent,
                terminal: res.header.terminal,
                fuel: res.header.fuel,
                proposal: res.header.proposal,
                winner_lane: dev_state.task_evaluation.winner,
                return_value: f64::from_bits(dev_state.task_evaluation.return_bits),
                importance_weight: dev_state.importance_weight,
                actor_eligible: dev_state.actor_eligible,
                attempt_receipt_digest: res.attempt.receipt_digest,
                canary_results,
                canary_refusal,
                action_receipt_words,
                state_bytes: publication_abi_bytes(&[dev_state]),
            });
        }
        self.refresh_active_slab_from_gpu()?;
        Ok(outcomes)
    }

    pub fn release_segment(&mut self, segment_id: u64) -> Result<(), SemanticTransitionError> {
        self.inner
            .stream
            .synchronize()
            .map_err(|e| runtime_error("sync before release_segment", e))?;
        self.segments.remove(&segment_id);
        self.retained_policies
            .retain(|&(sid, _, _), _| sid != segment_id);
        Ok(())
    }

    pub fn clear_retained_policies(&mut self) {
        self.retained_policies.clear();
    }
}

// ---------------------------------------------------------------------------
// Delivery Intents, ACKs, Learning Phase Fold, and 64 MB Pinned Checkpoints
// ---------------------------------------------------------------------------

impl DirectSemanticSession {
    /// Read unacknowledged output intents directly from roles 30/31/32 of the
    /// active published bank (< 1 ms, zero custody).
    pub fn pending_output_intents(
        &mut self,
    ) -> Result<Vec<DirectOutputIntent>, SemanticTransitionError> {
        let storage = self
            .inner
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let stream = Arc::clone(&self.inner.stream);
        let ctrl =
            sync_dtoh_vec::<PublicationControl>(&stream, storage.control.device_ptr_value(), 1)?[0];
        let active_bank = (ctrl.word & 1) as usize;
        let ranges = sync_dtoh_vec::<PublicationRange>(
            &stream,
            storage.directories[active_bank].device_ptr_value(),
            storage.bank_templates[active_bank].len(),
        )?;
        let find = |role: u64| -> Result<&PublicationRange, SemanticTransitionError> {
            ranges
                .iter()
                .find(|r| r.role == role && r.index == 0)
                .ok_or(SemanticTransitionError::ObservationMismatch)
        };
        let r_entries = find(SemanticStateRole::IntentEntries as u64)?;
        let r_payload = find(SemanticStateRole::IntentPayload as u64)?;
        let r_acks = find(SemanticStateRole::Acknowledgements as u64)?;

        let read_range = |r: &PublicationRange| -> Result<Vec<u8>, SemanticTransitionError> {
            let slice = storage.allocations[r.storage_slot as usize].slice()?;
            sync_dtoh_vec::<u8>(
                &stream,
                slice.device_ptr_value() + r.offset_bytes,
                r.length_bytes as usize,
            )
        };
        let entries_bytes = read_range(r_entries)?;
        let payload_bytes = read_range(r_payload)?;
        let acks_bytes = read_range(r_acks)?;

        if entries_bytes.len() < size_of::<IntentQueueHeader>() {
            return Ok(Vec::new());
        }
        // SAFETY: POD ABI header.
        let header: IntentQueueHeader =
            unsafe { std::ptr::read_unaligned(entries_bytes.as_ptr().cast()) };
        let count = usize::try_from(header.count)
            .map_err(|_| SemanticTransitionError::ObservationMismatch)?;
        let mut acked = std::collections::BTreeSet::new();
        if acks_bytes.len() >= size_of::<AcknowledgementQueueHeader>() {
            let ack_hdr: AcknowledgementQueueHeader =
                unsafe { std::ptr::read_unaligned(acks_bytes.as_ptr().cast()) };
            let ack_count = usize::try_from(ack_hdr.count).unwrap_or(0);
            let mut off = size_of::<AcknowledgementQueueHeader>();
            for _ in 0..ack_count {
                if off + size_of::<AcknowledgementEntry>() > acks_bytes.len() {
                    break;
                }
                let entry: AcknowledgementEntry =
                    unsafe { std::ptr::read_unaligned(acks_bytes.as_ptr().add(off).cast()) };
                acked.insert(entry.stable_identity);
                off += size_of::<AcknowledgementEntry>();
            }
        }

        let eff_off = header.effect_offset_bytes as usize;
        let eff_len = header.effect_length_bytes as usize;
        let effect = if eff_off + eff_len <= payload_bytes.len() {
            payload_bytes[eff_off..eff_off + eff_len].to_vec()
        } else {
            Vec::new()
        };

        let mut out = Vec::new();
        let mut off = size_of::<IntentQueueHeader>();
        for _ in 0..count {
            if off + size_of::<IntentEntry>() > entries_bytes.len() {
                break;
            }
            let entry: IntentEntry =
                unsafe { std::ptr::read_unaligned(entries_bytes.as_ptr().add(off).cast()) };
            off += size_of::<IntentEntry>();
            if acked.contains(&entry.stable_identity) {
                continue;
            }
            let p_off = entry.payload_offset as usize;
            let p_len = entry.payload_len as usize;
            let payload = if p_off + p_len <= payload_bytes.len() {
                payload_bytes[p_off..p_off + p_len].to_vec()
            } else {
                Vec::new()
            };
            out.push(DirectOutputIntent {
                stable_identity: entry.stable_identity,
                checkpoint_lineage: entry.checkpoint_lineage,
                base_logical: entry.base_logical,
                effective_delta: entry.effective_delta,
                result_logical: entry.result_logical,
                effect_digest: entry.effect_digest,
                payload_digest: entry.payload_digest,
                effect_bytes: effect.clone(),
                payload_bytes: payload,
            });
        }
        Ok(out)
    }

    fn run_pub_cmd_raw(
        &mut self,
        operation: u64,
        lease_ptr: u64,
        native_work_ptr: u64,
    ) -> Result<u64, SemanticTransitionError> {
        let storage = Arc::clone(
            self.inner
                .publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
        );
        let mut descriptor = self.inner.descriptor();
        descriptor.publication = PublicationCommand {
            control: storage.control.device_ptr_value(),
            operation,
            lease: lease_ptr,
            native_work: native_work_ptr,
        };
        let recorder = self.inner.kernel_recorder()?;
        let execute = self.inner.execute_publication_command.clone();
        enqueue_recorded(
            &self.inner.domain,
            &mut self.inner.poisoned,
            recorder,
            |enqueue| {
                let mut params = [(&mut descriptor as *mut Descriptor).cast()];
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
                .map_err(|e| XlogError::Kernel(e.to_string()))
            },
        )?;
        self.inner
            .stream
            .synchronize()
            .map_err(|e| runtime_error("sync after publication_command", e))?;
        let ctrl = sync_dtoh_vec::<PublicationControl>(
            &self.inner.stream,
            storage.control.device_ptr_value(),
            1,
        )?[0];
        Ok(ctrl.refusal)
    }

    /// Record a signed delivery acknowledgement directly on GPU (`publication_command(op = 6)`).
    pub fn acknowledge_delivery(
        &mut self,
        receipt: &[u8],
        recipient_id: Identity256,
    ) -> Result<DirectPublishedState, SemanticTransitionError> {
        let lease_buf = allocate_zeroed_publication::<PublicationLease>(
            &self.inner.provider,
            &self.inner.stream,
            1,
        )?;
        let receipt_buf = allocate_publication::<u8>(&self.inner.provider, receipt.len().max(1))?;
        if !receipt.is_empty() {
            sync_htod_slice(&self.inner.stream, receipt, receipt_buf.device_ptr_value())?;
        }
        let digest = Identity256::from_bytes(Sha256::digest(receipt).into());
        let delivery_buf =
            allocate_publication::<PublicationDeliveryInput>(&self.inner.provider, 1)?;
        let sink_ptr = self.native_work_sink.device_ptr_value();

        // 1. Acquire GPU reader lease (op = 2)
        let acq_refusal = self.run_pub_cmd_raw(2, lease_buf.device_ptr_value(), sink_ptr)?;
        if acq_refusal != 0 {
            return Err(SemanticTransitionError::PublicationRefused {
                status: acq_refusal,
            });
        }
        let delivery_input = PublicationDeliveryInput {
            lease: lease_buf.device_ptr_value(),
            receipt: receipt_buf.device_ptr_value(),
            receipt_len: receipt.len() as u64,
            recipient_id,
            receipt_digest: digest,
        };
        sync_htod_slice(
            &self.inner.stream,
            &[delivery_input],
            delivery_buf.device_ptr_value(),
        )?;
        // 2. Execute delivery acknowledgement (op = 6)
        let ack_refusal = self.run_pub_cmd_raw(6, delivery_buf.device_ptr_value(), 0)?;
        // 3. Always release GPU reader lease (op = 3)
        let _ = self.run_pub_cmd_raw(3, lease_buf.device_ptr_value(), sink_ptr);
        if ack_refusal != 0 {
            return Err(SemanticTransitionError::PublicationRefused {
                status: ack_refusal,
            });
        }
        self.published_state()
    }

    /// Record a signed coding verification delivery acknowledgement + optional replay append
    /// directly on GPU (`publication_command(op = 8)`).
    pub fn acknowledge_replay_delivery(
        &mut self,
        receipt: &[u8],
        recipient_id: Identity256,
        receiver_outcome: &[u8],
        receiver_disposition: u64,
    ) -> Result<DirectPublishedState, SemanticTransitionError> {
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct DirectReplayDeliveryInput {
            delivery: PublicationDeliveryInput,
            receiver_outcome: u64,
            receiver_outcome_bytes: u64,
            receiver_outcome_digest: Identity256,
            receiver_disposition: u64,
            rows: u64,
            row_count: u64,
            arena_descriptors: u64,
            arena_descriptor_count: u64,
            arena_raw: u64,
            arena_raw_bytes: u64,
            observations: u64,
            observation_count: u64,
            statements: u64,
            supports: u64,
            native_work: u64,
        }
        // SAFETY: mirrors `PublicationReplayDeliveryInput` ABI verbatim (232 bytes).
        unsafe impl DeviceRepr for DirectReplayDeliveryInput {}
        const _: () = assert!(size_of::<DirectReplayDeliveryInput>() == 232);

        let lease_buf = allocate_zeroed_publication::<PublicationLease>(
            &self.inner.provider,
            &self.inner.stream,
            1,
        )?;
        let receipt_buf = allocate_publication::<u8>(&self.inner.provider, receipt.len().max(1))?;
        if !receipt.is_empty() {
            sync_htod_slice(&self.inner.stream, receipt, receipt_buf.device_ptr_value())?;
        }
        let outcome_buf =
            allocate_publication::<u8>(&self.inner.provider, receiver_outcome.len().max(1))?;
        if !receiver_outcome.is_empty() {
            sync_htod_slice(
                &self.inner.stream,
                receiver_outcome,
                outcome_buf.device_ptr_value(),
            )?;
        }
        let input_buf = allocate_publication::<DirectReplayDeliveryInput>(&self.inner.provider, 1)?;
        let sink_ptr = self.native_work_sink.device_ptr_value();

        let acq_refusal = self.run_pub_cmd_raw(2, lease_buf.device_ptr_value(), sink_ptr)?;
        if acq_refusal != 0 {
            return Err(SemanticTransitionError::PublicationRefused {
                status: acq_refusal,
            });
        }
        let replay_input = DirectReplayDeliveryInput {
            delivery: PublicationDeliveryInput {
                lease: lease_buf.device_ptr_value(),
                receipt: receipt_buf.device_ptr_value(),
                receipt_len: receipt.len() as u64,
                recipient_id,
                receipt_digest: Identity256::from_bytes(Sha256::digest(receipt).into()),
            },
            receiver_outcome: outcome_buf.device_ptr_value(),
            receiver_outcome_bytes: receiver_outcome.len() as u64,
            receiver_outcome_digest: Identity256::from_bytes(
                Sha256::digest(receiver_outcome).into(),
            ),
            receiver_disposition,
            native_work: sink_ptr,
            ..DirectReplayDeliveryInput::default()
        };
        sync_htod_slice(
            &self.inner.stream,
            &[replay_input],
            input_buf.device_ptr_value(),
        )?;
        let ack_refusal = self.run_pub_cmd_raw(8, input_buf.device_ptr_value(), 0)?;
        let _ = self.run_pub_cmd_raw(3, lease_buf.device_ptr_value(), sink_ptr);
        if ack_refusal != 0 {
            return Err(SemanticTransitionError::PublicationRefused {
                status: ack_refusal,
            });
        }
        self.published_state()
    }

    /// Execute a learning-phase transition (`alignment -> fast -> consolidation`)
    /// directly across the 2 contiguous GPU slabs using the 4-stage `semantic_learning_fold`
    /// kernel (`slab[active] -> slab[candidate]`), relocating live mutable non-model bank
    /// state onto bank 0's canonical template slots with bank 1 strictly disjoint, and sealing
    /// via `publication_command(op = 7 | 5)`!
    pub fn transition_learning_phase(
        &mut self,
        target_phase: u64,
        assignments: &[DirectFoldAssignment],
        copy_reset_record: &[u8],
    ) -> Result<DirectPublishedState, SemanticTransitionError> {
        if self.active_capture.is_some() {
            return Err(publication_input_error(
                "cannot transition learning phase during active segment capture",
            ));
        }
        self.ensure_candidate_slab()?;
        self.refresh_active_slab_from_gpu()?;
        let storage = Arc::clone(
            self.inner
                .publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
        );
        let stream = Arc::clone(&self.inner.stream);
        let src_slot =
            self.slab_slots[self.active_slab_index].ok_or(SemanticTransitionError::NotBound)?;
        let dst_idx = 1 - self.active_slab_index;
        let dst_slot = self.slab_slots[dst_idx].ok_or(SemanticTransitionError::NotBound)?;
        let src_base = storage.allocations[src_slot].slice()?.device_ptr_value();
        let dst_base = storage.allocations[dst_slot].slice()?.device_ptr_value();

        // 1. Copy active slab -> candidate slab (1 single D2D copy, ~10-20 ms)
        async_dtod(&stream, dst_base, src_base, self.slab_bytes)?;

        // 2. Run 4-stage `semantic_learning_fold` kernel directly on GPU if assignments given.
        // Stage 1 (`mode == 2`, FP32 master sync) consumes post-stage-0 outputs from `dst_base`
        // whenever its source view was rewritten in stage 0 (matching `learning_phase.rs`).
        let has_fold_ops = !assignments.is_empty();
        if has_fold_ops {
            let status_buf =
                allocate_zeroed_publication::<u64>(&self.inner.provider, &self.inner.stream, 1)?;
            sync_htod_slice(&stream, &[0u64], status_buf.device_ptr_value())?;
            let stage0_targets = learning_phase_stage0_targets(assignments);
            let mut descriptors = Vec::with_capacity(assignments.len());
            for a in assignments {
                let target_layout = *storage
                    .layouts
                    .get(&(a.target_role, a.target_index))
                    .ok_or_else(|| publication_input_error("missing fold target layout"))?;
                let source_layout = *storage
                    .layouts
                    .get(&(a.source_role, a.source_index))
                    .unwrap_or(&target_layout);
                let (_, target_off) = storage
                    .model_memory
                    .location(a.target_role, a.target_index)?;
                let (_, source_off) = storage
                    .model_memory
                    .location(a.source_role, a.source_index)
                    .unwrap_or((0, target_off));
                let source_base = if learning_phase_source_uses_dst(
                    a.mode,
                    a.source_role,
                    a.source_index,
                    &stage0_targets,
                ) {
                    dst_base
                } else {
                    src_base
                };
                let (up_ptr, up_layout) = if let Some((ur, ui)) = a.up_role {
                    let (_, off) = storage.model_memory.location(ur, ui)?;
                    let l = *storage
                        .layouts
                        .get(&(ur, ui))
                        .ok_or_else(|| publication_input_error("missing fold up layout"))?;
                    (src_base + off as u64, learning_phase::packed_layout(l)?)
                } else {
                    (0, SemanticTensorLayout::default())
                };
                let (down_ptr, down_layout) = if let Some((dr, di)) = a.down_role {
                    let (_, off) = storage.model_memory.location(dr, di)?;
                    let l = *storage
                        .layouts
                        .get(&(dr, di))
                        .ok_or_else(|| publication_input_error("missing fold down layout"))?;
                    (src_base + off as u64, learning_phase::packed_layout(l)?)
                } else {
                    (0, SemanticTensorLayout::default())
                };
                let elem_count = (tensor_layout_bytes(&target_layout)? as u64)
                    / target_layout.element_bytes.max(1);
                descriptors.push(learning_phase::FoldDeviceAssignment {
                    original: src_base + target_off as u64,
                    scratch: dst_base + target_off as u64,
                    expected: dst_base + target_off as u64,
                    source: source_base + source_off as u64,
                    up: up_ptr,
                    down: down_ptr,
                    count: elem_count,
                    mode: a.mode,
                    phase: a.target_phase,
                    scale_bits: u64::from(a.scale_bits),
                    serial_scatter: 0,
                    layout: learning_phase::packed_layout(target_layout)?,
                    source_layout: learning_phase::packed_layout(source_layout)?,
                    up_layout,
                    down_layout,
                });
            }
            let fold_k = self.kernels.learning_fold.clone();
            let status_ptr = status_buf.device_ptr_value();
            for stage in 0..4u64 {
                for desc in &descriptors {
                    if !learning_phase::fold_kernel_stage_reached(desc.mode, desc.count, stage) {
                        continue;
                    }
                    let grid_x = u32::try_from(desc.count.div_ceil(256).max(1))
                        .map_err(|_| SemanticTransitionError::GenerationExhausted)?;
                    let mut rec = self.inner.domain.new_strict_recorder();
                    storage.record(&mut rec);
                    rec.read_write(&status_buf);
                    let d = *desc;
                    enqueue_recorded(
                        &self.inner.domain,
                        &mut self.inner.poisoned,
                        rec,
                        |enqueue| {
                            unsafe {
                                fold_k.clone().launch_in(
                                    enqueue,
                                    LaunchConfig {
                                        grid_dim: (grid_x, 1, 1),
                                        block_dim: (256, 1, 1),
                                        shared_mem_bytes: 0,
                                    },
                                    (d, stage, status_ptr),
                                )
                            }
                            .map_err(|e| XlogError::Kernel(e.to_string()))
                        },
                    )?;
                }
            }
            stream
                .synchronize()
                .map_err(|e| runtime_error("sync after semantic_learning_fold", e))?;
            let fold_status = sync_dtoh_vec::<u64>(&stream, status_ptr, 1)?[0];
            if fold_status != 0 {
                return Err(SemanticTransitionError::PublicationRefused {
                    status: fold_status,
                });
            }
        }

        // 3. Re-initialize publication on bank 0 (`word = 0`) with canonical disjoint bank-0 /
        // bank-1 slots, pointing all role 18..=25 entries at `dst_slot`, relocating any live
        // mutable non-model ranges from bank 1 -> bank 0 (and mirroring role 55 TensorLayouts
        // into bank 1 so `publication_validate_directory` passes on both banks), updating
        // LearningCopyReset (role 50) if provided, and running `publication_command(op = 7 | 5)`.
        let ctrl =
            sync_dtoh_vec::<PublicationControl>(&stream, storage.control.device_ptr_value(), 1)?[0];
        let old_bank_idx = (ctrl.word & 1) as usize;
        let mut bank = sync_dtoh_vec::<PublicationBank>(
            &stream,
            storage.banks[old_bank_idx].device_ptr_value(),
            1,
        )?[0];
        let live_ranges = sync_dtoh_vec::<PublicationRange>(
            &stream,
            storage.directories[old_bank_idx].device_ptr_value(),
            storage.bank_templates[old_bank_idx].len(),
        )?;
        let slot_generations: Vec<u64> = storage
            .allocations
            .iter()
            .map(|a| a.entry().generation)
            .collect();
        let copy_reset_len =
            (!copy_reset_record.is_empty()).then_some(copy_reset_record.len() as u64);
        let mut dir_plan = plan_learning_phase_directories(
            &live_ranges,
            &storage.bank_templates,
            &slot_generations,
            dst_slot as u64,
            copy_reset_len,
        )?;

        // Execute planned D2D relocations for live mutable non-model ranges (including role 56
        // ReplayAppendEntries, role 57 ReplayAppendPayload, role 32 Acknowledgements, role 33
        // AttemptReceipt, role 14 CompletionCoverage, role 15 RawFeedback, role 44 ModelContract,
        // role 55 TensorLayouts into both banks, role 58 TaskGround, role 60 SemanticWorldState).
        for copy in &dir_plan.copies {
            let src_slice = storage.allocations[copy.src_slot as usize].slice()?;
            let dst_slice = storage.allocations[copy.dst_slot as usize].slice()?;
            let end =
                copy.offset_bytes
                    .checked_add(copy.length_bytes)
                    .ok_or(SemanticTransitionError::GenerationExhausted)? as usize;
            if end > src_slice.len() || end > dst_slice.len() {
                return Err(publication_input_error(
                    "phase transition range relocation exceeds storage slot capacity",
                ));
            }
            async_dtod(
                &stream,
                dst_slice.device_ptr_value() + copy.offset_bytes,
                src_slice.device_ptr_value() + copy.offset_bytes,
                copy.length_bytes as usize,
            )?;
        }
        if !dir_plan.copies.is_empty() {
            stream
                .synchronize()
                .map_err(|e| runtime_error("sync after phase transition range relocations", e))?;
        }

        // Generate fresh never-reused publication instance and update PublicationStorage owner.
        let mut fresh_instance = [0u8; 32];
        let new_inst = loop {
            getrandom::fill(&mut fresh_instance)
                .map_err(|e| runtime_error("phase transition instance entropy", e))?;
            let candidate = Identity256::from_bytes(fresh_instance);
            if candidate != bank.header.instance {
                break candidate;
            }
        };
        let mut storage_cloned = PublicationStorage {
            control: storage.control.retain(),
            banks: [storage.banks[0].retain(), storage.banks[1].retain()],
            directories: [
                storage.directories[0].retain(),
                storage.directories[1].retain(),
            ],
            storage: storage.storage.retain(),
            contract: storage.contract.retain(),
            role_counts: storage.role_counts.retain(),
            terminals: storage.terminals.retain(),
            continuation: storage.continuation.retain(),
            continuation_directory: storage.continuation_directory.retain(),
            allocations: storage
                .allocations
                .iter()
                .map(|a| match a {
                    PublicationAllocation::Writable(s) => {
                        PublicationAllocation::Writable(s.retain())
                    }
                    PublicationAllocation::Model { owner, entry } => PublicationAllocation::Model {
                        owner: owner.clone(),
                        entry: *entry,
                    },
                })
                .collect(),
            model_memory: storage.model_memory.clone(),
            physical_parameter_roster: storage.physical_parameter_roster.clone(),
            physical_parameter_coordinates: storage.physical_parameter_coordinates.clone(),
            model_slots: storage.model_slots.clone(),
            model_generations: storage.model_generations.clone(),
            model_contract_record: Arc::clone(&storage.model_contract_record),
            bank_templates: storage.bank_templates.clone(),
            continuation_templates: storage.continuation_templates.clone(),
            layouts: storage.layouts.clone(),
            contract_value: storage.contract_value,
            instance: new_inst,
            material_sources: Arc::clone(&storage.material_sources),
            geometry_reservation: storage.geometry_reservation.clone(),
        };

        // Upload LearningCopyReset (role 50) without silent truncation; grow its standalone
        // immutable slot in-place if the caller provided a larger record than the initial placeholder.
        if let Some((slot, offset_bytes, range_idx)) = dir_plan.copy_reset_target {
            let cur_len = storage_cloned.allocations[slot].slice()?.len();
            let needed = offset_bytes
                .checked_add(copy_reset_record.len() as u64)
                .ok_or(SemanticTransitionError::GenerationExhausted)?
                as usize;
            if needed <= cur_len {
                let dst_ptr =
                    storage_cloned.allocations[slot].slice()?.device_ptr_value() + offset_bytes;
                sync_htod_slice(&stream, copy_reset_record, dst_ptr)?;
            } else {
                let grown =
                    allocate_publication::<u8>(&self.inner.provider, copy_reset_record.len())?;
                sync_htod_slice(&stream, copy_reset_record, grown.device_ptr_value())?;
                storage_cloned.allocations[slot] = PublicationAllocation::Writable(grown);
                let entries: Vec<PublicationStorageEntry> = storage_cloned
                    .allocations
                    .iter()
                    .map(PublicationAllocation::entry)
                    .collect();
                sync_htod_slice(&stream, &entries, storage_cloned.storage.device_ptr_value())?;
                let new_gen = storage_cloned.allocations[slot].entry().generation;
                for dir in [&mut dir_plan.dir0, &mut dir_plan.dir1] {
                    dir[range_idx].offset_bytes = 0;
                    dir[range_idx].length_bytes = copy_reset_record.len() as u64;
                    dir[range_idx].generation = new_gen;
                }
            }
        }

        // Canonical op=7 (LearningFold) vs op=5 (LearningPhaseTransition) generation semantics
        // (matching `state_restoration.rs` and `publication_model_cache_ready` in CUDA):
        // effective forward-pass weight modifications (`mode == 4` absorption or writes to
        // roles 18..=20) advance `model_generation`/`neural_generation` and require `Recompute`;
        // pure phase/optimizer transitions (`roles 21..=25` or empty assignments) preserve
        // `model_generation` and keep `CompletionCoverage` valid.
        let (op, next_model_gen, next_neural_gen) = learning_phase_op_and_generations(
            assignments,
            bank.header.model_generation,
            bank.header.neural_generation,
            storage_cloned.contract_value.model_generation,
        )?;
        bank.header.abi = 0;
        bank.header.recovered_instance = bank.header.instance;
        bank.header.instance = new_inst;
        bank.header.sealed_epoch = 0;
        bank.header.base_word = 0;
        bank.header.publication_word = 0;
        bank.header.neural_bank = 0;
        bank.header.model_generation = next_model_gen;
        bank.header.neural_generation = next_neural_gen;
        bank.state.model_generation = next_model_gen as u32;
        let mut bank_inactive = bank;
        bank_inactive.header.abi = 0;

        sync_htod_slice(&stream, &[bank], storage_cloned.banks[0].device_ptr_value())?;
        sync_htod_slice(
            &stream,
            &[bank_inactive],
            storage_cloned.banks[1].device_ptr_value(),
        )?;
        sync_htod_slice(
            &stream,
            &dir_plan.dir0,
            storage_cloned.directories[0].device_ptr_value(),
        )?;
        sync_htod_slice(
            &stream,
            &dir_plan.dir1,
            storage_cloned.directories[1].device_ptr_value(),
        )?;
        let mut new_ctrl = ctrl;
        new_ctrl.word = 0;
        new_ctrl.instance = new_inst;
        new_ctrl.reader_counts = [0, 0];
        new_ctrl.reader_gate = 0;
        new_ctrl.refusal = 0;
        sync_htod_slice(
            &stream,
            &[new_ctrl],
            storage_cloned.control.device_ptr_value(),
        )?;

        self.inner.publication = Some(Arc::new(storage_cloned));
        let refusal = self.run_pub_cmd_raw(op, 0, 0)?;
        if refusal != 0 {
            return Err(SemanticTransitionError::PublicationRefused { status: refusal });
        }
        if let Some(rng) = &mut self.inner.rng {
            rng.model_generation = next_model_gen as u32;
        }
        // Every learning phase transition rotates `original_instance` and opens a fresh phase,
        // so reset the GPU retention anchor sidecar to unsealed (`abi = 0`) at `next_model_gen`
        // when enabled, or release any prior phase anchor buffer when disabled.
        self.retention_anchor_phase_start_generation = Some(next_model_gen);
        if self.retention_anchor_lower_bound.is_some() {
            let unsealed = SemanticRetentionAnchorRecord {
                abi: 0,
                anchor_correct: 0,
                anchor_denominator: 0,
                anchor_model_generation: 0,
                phase_start_generation: next_model_gen,
                reserved: 0,
                row_content_identity: [0; 4],
                phase_instance: identity_words(*new_inst.as_bytes()),
                seal: [0; 4],
            };
            if let Some(buf) = &self.retention_anchor_buf {
                sync_htod_slice(&stream, &[unsealed], buf.device_ptr_value())?;
            } else {
                let buf = allocate_zeroed_publication::<SemanticRetentionAnchorRecord>(
                    &self.inner.provider,
                    &stream,
                    1,
                )?;
                sync_htod_slice(&stream, &[unsealed], buf.device_ptr_value())?;
                self.retention_anchor_buf = Some(buf);
            }
        } else {
            self.retention_anchor_buf = None;
        }
        self.active_slab_index = dst_idx;
        let _ = target_phase;
        self.published_state()
    }

    // -----------------------------------------------------------------------
    // 64 MB Double-Buffered Pinned-DMA Disk-Streamed Save & Restore!
    // -----------------------------------------------------------------------

    /// Save complete resident GPU state (hypergraph root + publication header/bank/contract
    /// + all non-model ranges + contiguous active 13.81 GB model slab) to `path` using
    /// double-buffered 64 MB pinned host DMA + streaming SHA-256 (~3–6 seconds!).
    pub fn save_checkpoint(
        &mut self,
        path: &Path,
    ) -> Result<DirectCheckpointSummary, SemanticTransitionError> {
        self.inner
            .stream
            .synchronize()
            .map_err(|e| runtime_error("sync before save_checkpoint", e))?;
        self.refresh_active_slab_from_gpu()?;
        let storage = Arc::clone(
            self.inner
                .publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
        );
        let stream = Arc::clone(&self.inner.stream);
        let ctrl =
            sync_dtoh_vec::<PublicationControl>(&stream, storage.control.device_ptr_value(), 1)?[0];
        let active_bank = (ctrl.word & 1) as usize;
        let bank = sync_dtoh_vec::<PublicationBank>(
            &stream,
            storage.banks[active_bank].device_ptr_value(),
            1,
        )?[0];
        let ranges = sync_dtoh_vec::<PublicationRange>(
            &stream,
            storage.directories[active_bank].device_ptr_value(),
            storage.bank_templates[active_bank].len(),
        )?;

        // Export SemanticHypergraph canonical root bytes!
        let root_material = self
            .inner
            .graph
            .export_transition_root_parts(
                bank.header.semantic_owner,
                bank.header.semantic_slot,
                bank.header.semantic_generation,
            )
            .map_err(SemanticTransitionError::Semantic)?;
        let graph_bytes = root_material
            .encode()
            .map_err(SemanticTransitionError::Semantic)?;

        // Read all non-model ranges from active bank on GPU (~50-150 MB)
        let mut non_model_data: Vec<(PublicationRange, Vec<u8>)> = Vec::new();
        let mut slab_entries: Vec<(u64, u64, u64, u64)> = Vec::new();
        for r in &ranges {
            if (18..=25).contains(&r.role) {
                slab_entries.push((r.role, r.index, r.offset_bytes, r.length_bytes));
            } else {
                let slice = storage.allocations[r.storage_slot as usize].slice()?;
                let bytes = sync_dtoh_vec::<u8>(
                    &stream,
                    slice.device_ptr_value() + r.offset_bytes,
                    r.length_bytes as usize,
                )?;
                non_model_data.push((*r, bytes));
            }
        }

        // Pack compact binary metadata blob
        let mut meta = Vec::with_capacity(4 * 1024 * 1024);
        let push_bytes = |dst: &mut Vec<u8>, b: &[u8]| {
            dst.extend_from_slice(&(b.len() as u64).to_le_bytes());
            dst.extend_from_slice(b);
        };
        push_bytes(&mut meta, &graph_bytes);
        push_bytes(&mut meta, &publication_abi_bytes(&[bank]));
        push_bytes(&mut meta, &publication_abi_bytes(&[storage.contract_value]));
        push_bytes(&mut meta, &publication_abi_bytes(&self.saved_role_counts));
        push_bytes(
            &mut meta,
            &publication_abi_bytes(&self.saved_terminal_tokens),
        );
        let layouts_vec: Vec<SemanticTensorLayout> = storage.layouts.values().copied().collect();
        push_bytes(&mut meta, &publication_abi_bytes(&layouts_vec));
        meta.extend_from_slice(&(slab_entries.len() as u64).to_le_bytes());
        for (role, idx, off, len) in &slab_entries {
            meta.extend_from_slice(&role.to_le_bytes());
            meta.extend_from_slice(&idx.to_le_bytes());
            meta.extend_from_slice(&off.to_le_bytes());
            meta.extend_from_slice(&len.to_le_bytes());
        }
        meta.extend_from_slice(&(non_model_data.len() as u64).to_le_bytes());
        for (r, data) in &non_model_data {
            meta.extend_from_slice(&publication_abi_bytes(&[*r]));
            let cap = storage.allocations[r.storage_slot as usize].len() as u64;
            meta.extend_from_slice(&cap.to_le_bytes());
            push_bytes(&mut meta, data);
        }
        // v2 trailer: optional GPU-sealed retention anchor sidecar metadata + record bytes.
        let anchor_record = if let Some(buf) = &self.retention_anchor_buf {
            Some(
                sync_dtoh_vec::<SemanticRetentionAnchorRecord>(&stream, buf.device_ptr_value(), 1)?
                    [0],
            )
        } else {
            None
        };
        encode_retention_anchor_checkpoint_trailer(
            &mut meta,
            self.retention_anchor_lower_bound,
            self.retention_anchor_phase_start_generation,
            anchor_record.as_ref(),
        );

        let tmp_path = path.with_extension("bin.tmp");
        let mut file =
            File::create(&tmp_path).map_err(|e| runtime_error("create checkpoint file", e))?;
        let mut hasher = Sha256::new();
        let mut write_hashed = |buf: &[u8]| -> Result<(), SemanticTransitionError> {
            hasher.update(buf);
            file.write_all(buf)
                .map_err(|e| runtime_error("write checkpoint", e))
        };

        // Write fixed header: magic(8) + version(4) + meta_len(8) + slab_bytes(8)
        let mut hdr = [0u8; 28];
        hdr[0..8].copy_from_slice(DIRECT_CKPT_MAGIC);
        hdr[8..12].copy_from_slice(&DIRECT_CKPT_VERSION.to_le_bytes());
        hdr[12..20].copy_from_slice(&(meta.len() as u64).to_le_bytes());
        hdr[20..28].copy_from_slice(&(self.slab_bytes as u64).to_le_bytes());
        write_hashed(&hdr)?;
        write_hashed(&meta)?;

        // Stream contiguous active model slab via 2 x 64 MB pinned host buffers!
        let active_slot =
            self.slab_slots[self.active_slab_index].ok_or(SemanticTransitionError::NotBound)?;
        let slab_ptr = storage.allocations[active_slot].slice()?.device_ptr_value();
        let chunk_cap = PINNED_CHUNK_BYTES.min(self.slab_bytes.max(1));
        let pinned = [
            PinnedHostBuffer::new(chunk_cap)?,
            PinnedHostBuffer::new(chunk_cap)?,
        ];
        let mut offset = 0usize;
        let mut cur = 0usize;
        while offset < self.slab_bytes {
            let n = (self.slab_bytes - offset).min(chunk_cap);
            // SAFETY: pinned[cur] is page-locked and live until stream.synchronize().
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(
                    pinned[cur].ptr.cast(),
                    slab_ptr + offset as u64,
                    n,
                    stream.cu_stream(),
                )
                .result()
                .map_err(|e| runtime_error("checkpoint slab DtoH", e))?;
            }
            stream
                .synchronize()
                .map_err(|e| runtime_error("checkpoint slab DtoH sync", e))?;
            write_hashed(pinned[cur].as_slice(n))?;
            offset += n;
            cur ^= 1;
        }

        let sha256: [u8; 32] = hasher.finalize().into();
        file.write_all(&sha256)
            .map_err(|e| runtime_error("write checkpoint sha256", e))?;
        file.sync_all()
            .map_err(|e| runtime_error("fsync checkpoint", e))?;
        drop(file);
        std::fs::rename(&tmp_path, path)
            .map_err(|e| runtime_error("atomic rename checkpoint", e))?;

        let total_bytes = 28u64 + meta.len() as u64 + self.slab_bytes as u64 + 32u64;
        let state = self.published_state()?;
        Ok(DirectCheckpointSummary {
            path: path.display().to_string(),
            total_bytes,
            slab_bytes: self.slab_bytes as u64,
            sha256,
            state,
        })
    }

    /// Fresh-process full-state checkpoint restoration:
    /// verifies full-file SHA-256, rebuilds `SemanticHypergraph` + `TaskBinding`,
    /// streams the contiguous 13.81 GB active slab directly into `slab[0]` via 64 MB pinned H2D,
    /// allocates optional `slab[1]`, and runs **`publication_command(op = 4)`** for full GPU
    /// digest/root/feedback/model-contract verification (~5–10 seconds!).
    #[expect(clippy::too_many_arguments)]
    #[expect(clippy::too_many_arguments)]
    pub fn restore_checkpoint(
        path: &Path,
        device_ordinal: usize,
        memory_bytes: u64,
        capacities: SemanticHypergraphCapacities,
        task_spec: SemanticTaskEvaluationSpec,
        program: Option<&crate::SemanticProgramAdmission>,
        frozen_source: Option<&DirectSemanticSession>,
        frozen_member_index: Option<usize>,
        semantic_context: Option<&SemanticWorldContext>,
        rule_library: Option<DirectRuleLibraryInput>,
        allocate_candidate_slab: bool,
    ) -> Result<Self, SemanticTransitionError> {
        let mut file = File::open(path).map_err(|e| runtime_error("open checkpoint", e))?;
        let mut hasher = Sha256::new();
        let mut hdr = [0u8; 28];
        file.read_exact(&mut hdr)
            .map_err(|e| runtime_error("read checkpoint header", e))?;
        hasher.update(&hdr);
        if &hdr[0..8] != DIRECT_CKPT_MAGIC {
            return Err(publication_input_error(
                "invalid DirectSemanticSession checkpoint magic",
            ));
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        if version != DIRECT_CKPT_VERSION_V1 && version != DIRECT_CKPT_VERSION {
            return Err(publication_input_error(
                "unsupported DirectSemanticSession checkpoint version",
            ));
        }
        let meta_len = u64::from_le_bytes(hdr[12..20].try_into().unwrap()) as usize;
        let slab_bytes = u64::from_le_bytes(hdr[20..28].try_into().unwrap()) as usize;

        let mut meta = vec![0u8; meta_len];
        file.read_exact(&mut meta)
            .map_err(|e| runtime_error("read checkpoint metadata", e))?;
        hasher.update(&meta);

        // Parse compact binary metadata
        let mut cur = 0usize;
        fn read_u64(m: &[u8], c: &mut usize) -> Result<u64, SemanticTransitionError> {
            if *c + 8 > m.len() {
                return Err(publication_input_error("truncated checkpoint metadata"));
            }
            let v = u64::from_le_bytes(m[*c..*c + 8].try_into().unwrap());
            *c += 8;
            Ok(v)
        }
        fn read_bytes<'a>(m: &'a [u8], c: &mut usize) -> Result<&'a [u8], SemanticTransitionError> {
            let n = read_u64(m, c)? as usize;
            if *c + n > m.len() {
                return Err(publication_input_error(
                    "truncated checkpoint metadata bytes",
                ));
            }
            let s = &m[*c..*c + n];
            *c += n;
            Ok(s)
        }
        let graph_bytes = read_bytes(&meta, &mut cur)?;
        let bank_bytes = read_bytes(&meta, &mut cur)?;
        let contract_bytes = read_bytes(&meta, &mut cur)?;
        let role_counts_bytes = read_bytes(&meta, &mut cur)?;
        let terminals_bytes = read_bytes(&meta, &mut cur)?;
        let layouts_bytes = read_bytes(&meta, &mut cur)?;

        if bank_bytes.len() != size_of::<PublicationBank>()
            || contract_bytes.len() != size_of::<PublicationContract>()
            || role_counts_bytes.len() != size_of::<[u64; PUBLICATION_ROLE_COUNT]>()
        {
            return Err(publication_input_error("checkpoint ABI size mismatch"));
        }
        let mut bank: PublicationBank =
            unsafe { std::ptr::read_unaligned(bank_bytes.as_ptr().cast()) };
        let contract: PublicationContract =
            unsafe { std::ptr::read_unaligned(contract_bytes.as_ptr().cast()) };
        let role_counts: [u64; PUBLICATION_ROLE_COUNT] =
            unsafe { std::ptr::read_unaligned(role_counts_bytes.as_ptr().cast()) };
        let terminal_tokens: Vec<u64> = terminals_bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut layouts = BTreeMap::new();
        for chunk in layouts_bytes.chunks_exact(size_of::<SemanticTensorLayout>()) {
            let l: SemanticTensorLayout =
                unsafe { std::ptr::read_unaligned(chunk.as_ptr().cast()) };
            layouts.insert((l.role, l.index), l);
        }

        let slab_entry_count = read_u64(&meta, &mut cur)? as usize;
        let mut slab_views = Vec::with_capacity(slab_entry_count);
        let mut model_plans = Vec::with_capacity(slab_entry_count);
        for _ in 0..slab_entry_count {
            let role = read_u64(&meta, &mut cur)?;
            let index = read_u64(&meta, &mut cur)?;
            let offset = read_u64(&meta, &mut cur)?;
            let length = read_u64(&meta, &mut cur)?;
            slab_views.push(SemanticModelView {
                role,
                index,
                storage: 0,
                byte_offset: offset,
            });
            model_plans.push(PublicationAllocationPlan {
                role,
                index,
                capacity: slab_bytes.saturating_sub(offset as usize),
                length: length as usize,
                logical_begin: 0,
                logical_end: 0,
                payload: PublicationPayload::Uncomputed,
            });
        }

        let non_model_count = read_u64(&meta, &mut cur)? as usize;
        let mut plans = model_plans;
        for _ in 0..non_model_count {
            if cur + size_of::<PublicationRange>() > meta.len() {
                return Err(publication_input_error("truncated non-model range"));
            }
            let r: PublicationRange =
                unsafe { std::ptr::read_unaligned(meta.as_ptr().add(cur).cast()) };
            cur += size_of::<PublicationRange>();
            let cap = read_u64(&meta, &mut cur)? as usize;
            let data = read_bytes(&meta, &mut cur)?;
            plans.push(PublicationAllocationPlan {
                role: r.role,
                index: r.index,
                capacity: cap.max(data.len()),
                length: data.len(),
                logical_begin: r.logical_begin,
                logical_end: r.logical_end,
                payload: PublicationPayload::Metadata(data.to_vec().into()),
            });
        }
        plans.sort_by_key(|p| (p.role, p.index));

        // Parse optional v2 retention anchor trailer (v1 checkpoints lack anchor metadata:
        // preserve phase_start_generation only when still at initial contract.model_generation,
        // forcing fail-closed refusal if caller enables anchor mid-phase on a legacy v1 file).
        let orig_words = identity_words(*bank.header.original_instance.as_bytes());
        let (restored_anchor_lower, restored_phase_start_gen, restored_anchor_rec) =
            decode_retention_anchor_checkpoint_trailer(
                version,
                &meta[cur..],
                orig_words,
                bank.header.model_generation,
                contract.model_generation,
            )?;

        // 1. Rebuild SemanticHypergraph from exported root material
        let limit = u32::try_from(graph_bytes.len().max(65536)).unwrap_or(u32::MAX);
        let admission_limits = SemanticAdmissionLimits {
            max_records: limit,
            max_terms: limit,
            max_references: limit,
            max_utf8_bytes: graph_bytes.len(),
        };
        let root_material = SemanticRootMaterial::decode(graph_bytes, admission_limits)
            .map_err(SemanticTransitionError::Semantic)?;
        let (provider, domain, frozen_ctx, shared_budget) = if let Some(src) = frozen_source {
            let ctx = match (src.frozen_model_context()?, frozen_member_index) {
                (Some(base), Some(member)) => Some(base.for_member(member)?),
                (None, Some(_)) => {
                    return Err(publication_input_error(
                        "frozen_member_index requires a frozen model context on frozen_source",
                    ));
                }
                (ctx, None) => ctx,
            };
            (
                Arc::clone(&src.inner.provider),
                src.inner.domain.clone(),
                ctx,
                src.inner.replay_material_budget.clone(),
            )
        } else {
            if frozen_member_index.is_some() {
                return Err(publication_input_error(
                    "frozen_member_index requires frozen_source",
                ));
            }
            let mut budget = xlog_core::MemoryBudget::default();
            budget.device_bytes = memory_bytes;
            let provider = Arc::new(
                crate::CudaProviderBuilder::new(device_ordinal, budget)
                    .build()
                    .map_err(|e| runtime_error("CudaProviderBuilder::build", e))?,
            );
            let runtime = provider
                .memory()
                .runtime()
                .cloned()
                .ok_or_else(|| runtime_error("restore runtime", "missing runtime"))?;
            let domain = provider
                .bind_leased_resident_execution_domain(runtime)
                .map_err(|e| runtime_error("bind_leased_resident_execution_domain", e))?;
            (provider, domain, None, None)
        };
        let mut graph = provider
            .allocate_semantic_hypergraph(&domain, capacities)
            .map_err(SemanticTransitionError::Semantic)?;
        let empty_root = graph.empty_root();
        let admitted_records = root_material
            .admission_records()
            .map_err(SemanticTransitionError::Semantic)?;
        graph
            .admit_records(empty_root, admitted_records, admission_limits)
            .map_err(SemanticTransitionError::Semantic)?;
        let restored_root = graph
            .restore_root(&root_material)
            .map_err(SemanticTransitionError::Semantic)?;

        // 2. Open fresh DirectSemanticSession, bind task on base_snapshot, then adopt restored_root
        let mut session = Self::open_with_budget(
            graph,
            program,
            frozen_ctx.as_ref(),
            semantic_context,
            shared_budget,
        )?;
        session.bind_task(task_spec, rule_library)?;
        session.inner.root = restored_root;
        session.inner.task_epoch = bank.header.authority_generation;

        // Relocate saved role-48 codebook words to this fresh process semantic_owner/admission.
        for plan in &mut plans {
            if plan.role == 48 && plan.index == 0 {
                if let PublicationPayload::Metadata(saved) = &plan.payload {
                    let relocated = relocate_publication_codebooks(
                        saved.as_ref(),
                        &session.inner.codebooks.words,
                    )?;
                    plan.length = relocated.len();
                    plan.capacity = plan.capacity.max(relocated.len());
                    plan.payload = PublicationPayload::Metadata(relocated.into());
                }
            }
        }

        // 3. Allocate 2-slab PublicationStorage with fresh never-reused instance ID
        let model_memory = ModelMemoryGeometry {
            allocation_bytes: vec![slab_bytes as u64],
            storages: vec![SemanticModelStorage {
                allocation: 0,
                byte_offset: 0,
                span_bytes: slab_bytes as u64,
            }],
            views: slab_views,
        };
        let mut new_instance_bytes = [0u8; 32];
        getrandom::fill(&mut new_instance_bytes)
            .map_err(|e| runtime_error("restore instance entropy", e))?;
        let new_instance = Identity256::from_bytes(new_instance_bytes);
        let mut restored_contract = contract;
        restored_contract.semantic_owner = session.inner.graph.transition_arena()[1];
        restored_contract.task_identity = session
            .inner
            .task_evaluation_identity()
            .ok_or(SemanticTransitionError::NotBound)?;
        restored_contract.authority_generation = session.inner.task_epoch;

        let dummy_payload = vec![PublicationPayload::Uncomputed];
        let (mut storage, uploads, mut model_owners) = PublicationStorage::allocate(
            &session.inner.provider,
            &plans,
            layouts,
            model_memory,
            &dummy_payload,
            restored_contract,
            &terminal_tokens,
            new_instance,
            None,
            None,
        )?;
        let slab0_owner = model_owners
            .get(&0)
            .cloned()
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let mut candidate_slot = None;
        let mut slab1_owner = None;
        if allocate_candidate_slab {
            let cand_slice = allocate_publication::<u8>(&session.inner.provider, slab_bytes)?;
            let cand_owner = ModelGenerationOwner::numerical(cand_slice);
            let slot = storage.allocations.len();
            storage
                .allocations
                .push(PublicationAllocation::model(&cand_owner));
            storage.storage =
                allocate_publication(&session.inner.provider, storage.allocations.len())?;
            storage.model_generations[0].push(slot);
            model_owners.insert(slot, Arc::clone(&cand_owner));
            candidate_slot = Some(slot);
            slab1_owner = Some(cand_owner);
        }

        // 4. Stream contiguous 13.81 GB slab from disk -> 64 MB pinned host -> slab[0] + SHA-256!
        let slab0_ptr = slab0_owner.allocation.device_ptr_value();
        let chunk_cap = PINNED_CHUNK_BYTES.min(slab_bytes.max(1));
        let mut pinned = [
            PinnedHostBuffer::new(chunk_cap)?,
            PinnedHostBuffer::new(chunk_cap)?,
        ];
        let mut offset = 0usize;
        let mut p_idx = 0usize;
        while offset < slab_bytes {
            let n = (slab_bytes - offset).min(chunk_cap);
            file.read_exact(pinned[p_idx].as_mut_slice(n))
                .map_err(|e| runtime_error("read checkpoint slab", e))?;
            hasher.update(pinned[p_idx].as_slice(n));
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    slab0_ptr + offset as u64,
                    pinned[p_idx].ptr.cast(),
                    n,
                    session.inner.stream.cu_stream(),
                )
                .result()
                .map_err(|e| runtime_error("restore slab HtoD", e))?;
            }
            session
                .inner
                .stream
                .synchronize()
                .map_err(|e| runtime_error("restore slab HtoD sync", e))?;
            offset += n;
            p_idx ^= 1;
        }
        let mut expected_sha = [0u8; 32];
        file.read_exact(&mut expected_sha)
            .map_err(|e| runtime_error("read checkpoint sha256", e))?;
        let actual_sha: [u8; 32] = hasher.finalize().into();
        if actual_sha != expected_sha {
            return Err(publication_input_error(
                "checkpoint SHA-256 verification failed",
            ));
        }

        // 5. Patch restored header for op = 4 (preserving original_instance & logical_digest!)
        let saved_instance = bank.header.instance;
        let saved_original = bank.header.original_instance;
        let saved_logical = bank.header.logical_digest;
        bank.header.abi = 0;
        bank.header.instance = new_instance;
        bank.header.recovered_instance = saved_instance;
        bank.header.original_instance = saved_original;
        bank.header.logical_digest = saved_logical;
        bank.header.sealed_epoch = 0;
        bank.header.base_word = 0;
        bank.header.publication_word = 0;
        bank.header.neural_bank = 0;
        bank.header.semantic_owner = session.inner.graph.transition_arena()[1];
        bank.header.semantic_slot = u64::from(session.inner.root.slot());
        bank.header.semantic_generation = session.inner.root.generation();
        bank.header.authority_generation = session.inner.task_epoch;

        let rng = bank.header.rng_binding()?;
        let storage = Arc::new(storage);
        session.upload_and_initialize_publication(
            Arc::clone(&storage),
            &uploads,
            bank,
            &terminal_tokens,
            &role_counts,
            rng,
            4,
        )?;
        session.inner.model_owners = model_owners;
        session.slab_slots = [Some(0), candidate_slot];
        session.slab_owners = [Some(slab0_owner), slab1_owner];
        session.slab_bytes = slab_bytes;
        session.active_slab_index = 0;
        session.saved_terminal_tokens = terminal_tokens;
        session.saved_role_counts = role_counts;
        session.retention_anchor_phase_start_generation = restored_phase_start_gen;
        session.retention_anchor_lower_bound = restored_anchor_lower;
        if let Some(rec) = restored_anchor_rec {
            let buf = allocate_zeroed_publication::<SemanticRetentionAnchorRecord>(
                &session.inner.provider,
                &session.inner.stream,
                1,
            )?;
            sync_htod_slice(&session.inner.stream, &[rec], buf.device_ptr_value())?;
            session.retention_anchor_buf = Some(buf);
        }
        Ok(session)
    }
}

// ---------------------------------------------------------------------------
// Cold Proposal Diagnostics & Standalone Policy Backward (mode=0)
// ---------------------------------------------------------------------------

impl DirectSemanticSession {
    /// Export complete cold Proposal diagnostics & bit-exact pre-Proposal replay
    /// inputs OUTSIDE the CUPTI ZERO TRANSFER window (before `release_segment`).
    pub fn export_segment_proposal_diagnostics(
        &mut self,
        segment_id: u64,
    ) -> Result<Vec<DirectProposalStepDiagnostics>, SemanticTransitionError> {
        let storage = Arc::clone(
            self.inner
                .publication
                .as_ref()
                .ok_or(SemanticTransitionError::NotBound)?,
        );
        let stream = Arc::clone(&self.inner.stream);
        let cost_cap = self
            .structural_cost_descriptor()
            .map(|d| d.cap)
            .unwrap_or(1);
        let components = self.inner.codebooks.components.clone();
        let policy_layout = self.inner.policy_layout()?;
        let seg = self
            .segments
            .get(&segment_id)
            .ok_or(SemanticTransitionError::NotBound)?;

        let mut out = Vec::new();
        for step in &seg.steps {
            if step.requested_kind != SemanticTransitionKind::Proposal {
                continue;
            }
            let lease =
                sync_dtoh_vec::<PublicationLease>(&stream, step.reader.device_ptr_value(), 1)?[0];
            let res =
                sync_dtoh_vec::<PreparedStepResult>(&stream, step.result.device_ptr_value(), 1)?[0];
            let executed_bank = (lease.bank & 1) as usize;
            let branch = &step.branches[executed_bank];
            let dev_state =
                sync_dtoh_vec::<DeviceState>(&stream, branch.state.device_ptr_value(), 1)?[0];
            let receipts = sync_dtoh_vec::<SemanticTransitionReceipt>(
                &stream,
                branch.receipts.device_ptr_value(),
                COMPONENT_COUNT,
            )?;

            let policy_arc = branch
                .policy
                .as_ref()
                .or_else(|| {
                    self.retained_policies
                        .get(&(segment_id, step.step_index, executed_bank))
                        .map(|r| &r.policy)
                })
                .ok_or(SemanticTransitionError::NotBound)?;

            let baselines = sync_dtoh_vec::<f32>(
                &stream,
                policy_arc.component_baselines.device_ptr_value(),
                COMPONENT_COUNT,
            )?;
            let retained_scores = sync_dtoh_vec::<f32>(
                &stream,
                policy_arc.retained_scores.device_ptr_value(),
                policy_arc.retained_scores.len(),
            )?;
            let final_masks = sync_dtoh_vec::<u8>(
                &stream,
                policy_arc.final_masks.device_ptr_value(),
                policy_arc.final_masks.len(),
            )?;
            let pre_product_support = sync_dtoh_vec::<u8>(
                &stream,
                branch.support.device_ptr_value(),
                branch.support.len(),
            )?;

            // Read pre-Proposal TextBinding (rows, count, selected)
            let (pre_text_rows_u64, pre_text_count, pre_text_selected) =
                if let Some(cont) = &branch.continuation {
                    let rows = sync_dtoh_vec::<u64>(&stream, cont.text.rows, 64)?;
                    let cnt = sync_dtoh_vec::<u64>(&stream, cont.text.count, 1)?[0];
                    let sel = sync_dtoh_vec::<u8>(&stream, cont.text.selected, 32)?;
                    (rows, cnt, sel)
                } else {
                    (vec![0u64; 64], 0u64, vec![0u8; 32])
                };

            // Read only the active text rows from policy.text_logits (<= 32 * 248077 * 4 bytes)
            let active_text_rows = (pre_text_count as usize).min(32);
            let text_logits_host = if active_text_rows > 0 {
                sync_dtoh_vec::<f32>(
                    &stream,
                    policy_arc.text_logits.device_ptr_value(),
                    active_text_rows * TEXT_CARDINALITY,
                )?
            } else {
                Vec::new()
            };

            let mut choices = Vec::with_capacity(COMPONENT_COUNT);
            let mut legal_counts = Vec::with_capacity(COMPONENT_COUNT);
            let mut active_counts = Vec::with_capacity(COMPONENT_COUNT);
            let mut selected_active = Vec::with_capacity(COMPONENT_COUNT);
            let mut selected_ranks = Vec::with_capacity(COMPONENT_COUNT);
            let mut log_probs = Vec::with_capacity(COMPONENT_COUNT);
            let mut text_margins = Vec::new();
            let mut edit_margins = Vec::new();
            let mut edit_details = Vec::new();
            let mut edit_tuples = [[0u32; 18]; 4];

            let score_stride = policy_layout.retained_score_stride();
            let mut field_retained_offsets = [0usize; 18];
            let mut acc_off = 0usize;
            for f in 0..18 {
                field_retained_offsets[f] = acc_off;
                acc_off += policy_layout.fields[f].cardinality;
            }
            for ordinal in 0..COMPONENT_COUNT {
                let r = receipts[ordinal];
                let c = components[ordinal];
                choices.push(u64::from(r.choice));
                legal_counts.push(r.legal_count);
                active_counts.push(r.active_count);
                let sel_act = receipt_selected_active(&r);
                selected_active.push(u8::from(sel_act));
                selected_ranks.push(r.selected_rank);
                let lp = u192_prob_to_log_f64(r.p, r.q, r.legal_count);
                log_probs.push(lp);

                let mask_off = c.offset as usize;
                let card = c.cardinality as usize;
                if (c.kind as usize) == COMPONENT_KIND_EDIT {
                    let lane = ordinal / 68;
                    let slot = c.slot as usize;
                    let field = c.field as usize;
                    if lane < 2 && slot < 2 && field < 18 {
                        edit_tuples[lane * 2 + slot][field] = r.choice;
                    }
                    let row_off = (lane * 2 + slot) * score_stride + field_retained_offsets[field];
                    let mut top1 = f32::NEG_INFINITY;
                    let mut top2 = f32::NEG_INFINITY;
                    let mut sel_score = f32::NAN;
                    if row_off + card <= retained_scores.len()
                        && mask_off + card <= final_masks.len()
                    {
                        for j in 0..card {
                            if final_masks[mask_off + j] != 0 {
                                let s = retained_scores[row_off + j];
                                if j == r.choice as usize {
                                    sel_score = s;
                                }
                                if s > top1 {
                                    top2 = top1;
                                    top1 = s;
                                } else if s > top2 {
                                    top2 = s;
                                }
                            }
                        }
                    }
                    let margin = if r.legal_count > 1 && top1.is_finite() && top2.is_finite() {
                        top1 - top2
                    } else {
                        f32::NAN
                    };
                    if r.legal_count > 1 && margin.is_finite() {
                        edit_margins.push(margin);
                    }
                    if r.legal_count > 1 {
                        edit_details.push(DirectEditComponentDiagnostic {
                            ordinal: ordinal as u32,
                            lane: lane as u32,
                            slot: slot as u32,
                            field: field as u32,
                            choice: r.choice,
                            legal_count: r.legal_count,
                            active_count: r.active_count,
                            selected_active: sel_act,
                            selected_rank: r.selected_rank,
                            log_prob: lp,
                            top2_margin: margin,
                            max_score: top1,
                            selected_score: sel_score,
                        });
                    }
                } else if (c.kind as usize) == COMPONENT_KIND_TEXT && r.legal_count > 1 {
                    let field_slot = c.field as u64;
                    let row_idx =
                        (0..active_text_rows).find(|&idx| pre_text_rows_u64[idx * 2] == field_slot);
                    if let Some(ri) = row_idx {
                        let base = ri * TEXT_CARDINALITY;
                        let mut top1 = f32::NEG_INFINITY;
                        let mut top2 = f32::NEG_INFINITY;
                        if base + card <= text_logits_host.len()
                            && mask_off + card <= final_masks.len()
                        {
                            for j in 0..card {
                                if final_masks[mask_off + j] != 0 {
                                    let s = text_logits_host[base + j];
                                    if s > top1 {
                                        top2 = top1;
                                        top1 = s;
                                    } else if s > top2 {
                                        top2 = s;
                                    }
                                }
                            }
                        }
                        if top1.is_finite() && top2.is_finite() {
                            text_margins.push(top1 - top2);
                        }
                    }
                }
            }

            // Read pre-Proposal source, prefix, feedback, and role-47 TaskGround from untouched `executed_bank`
            let pre_header = sync_dtoh_vec::<PublicationHeader>(
                &stream,
                step.step_inputs.header.device_ptr_value(),
                1,
            )?[0];
            let pre_prefix_extent = pre_header.prefix_extent;
            let pre_terminal = pre_header.terminal;
            let pre_source_u64 =
                sync_dtoh_vec::<u64>(&stream, step.step_inputs.source.device_ptr_value(), 32 * 8)?;
            let pre_prefix_u64 = if pre_prefix_extent > 0 {
                let prefix_view = step.step_inputs.views[executed_bank]
                    .get(&(SemanticStateRole::PrefixSource as u64, 0))
                    .ok_or(SemanticTransitionError::ObservationMismatch)?;
                sync_dtoh_vec::<u64>(
                    &stream,
                    *prefix_view.device_ptr(),
                    (pre_prefix_extent as usize) * 8,
                )?
            } else {
                Vec::new()
            };
            let fb = &step.feedback;
            let pre_feedback_slots = fb.slots as usize;
            let pre_feedback_width = fb.schema.feature_width as usize;
            let pre_feedback_features = sync_dtoh_vec::<f32>(
                &stream,
                fb.features.device_ptr_value(),
                pre_feedback_slots * pre_feedback_width,
            )?;
            let pre_feedback_validity =
                sync_dtoh_vec::<u8>(&stream, fb.validity.device_ptr_value(), pre_feedback_slots)?;

            // Read role-47 TaskGround bytes from pre-Proposal bank directory
            let dir_len = storage.bank_templates[executed_bank].len();
            let pre_ranges = sync_dtoh_vec::<PublicationRange>(
                &stream,
                storage.directories[executed_bank].device_ptr_value(),
                dir_len,
            )?;
            let read_pre_role = |role_id: u64| -> Result<Vec<u8>, SemanticTransitionError> {
                if let Some(r) = pre_ranges
                    .iter()
                    .find(|r| r.role == role_id && r.index == 0)
                {
                    let ptr = storage.allocations[r.storage_slot as usize]
                        .slice()?
                        .device_ptr_value()
                        + r.offset_bytes;
                    sync_dtoh_vec::<u8>(&stream, ptr, r.length_bytes as usize)
                } else {
                    Ok(Vec::new())
                }
            };
            let pre_task_ground_bytes = {
                let bytes = read_pre_role(SemanticStateRole::TaskGround as u64)?;
                if !bytes.is_empty() {
                    bytes
                } else if let Some(tg) = &self.inner.task_ground {
                    sync_dtoh_vec::<u8>(&stream, tg.device.device_ptr_value(), tg.layout.bytes)?
                } else {
                    Vec::new()
                }
            };
            let pre_world_source_bytes = read_pre_role(59)?;
            let pre_world_state_bytes = read_pre_role(60)?;

            // Decode per-candidate query truths & attainments from post-Proposal task_ground
            let mut query_truths: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut query_attainments: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            if let Some(tg) = &self.inner.task_ground {
                let post_tg =
                    sync_dtoh_vec::<u8>(&stream, tg.device.device_ptr_value(), tg.layout.bytes)?;
                if post_tg.len() >= 64 {
                    let read_u64 = |off: usize| -> u64 {
                        u64::from_le_bytes(post_tg[off..off + 8].try_into().unwrap())
                    };
                    let n_queries = read_u64(16) as usize;
                    let n_bindings = read_u64(24) as usize;
                    let query_words = read_u64(32) as usize;
                    let obs_words = read_u64(40) as usize;
                    let query_off = 64 + n_bindings * obs_words * 8;
                    if query_words >= 50
                        && query_off + 3 * n_queries * query_words * 8 <= post_tg.len()
                    {
                        for cand in 0..3 {
                            let mut ts = Vec::with_capacity(n_queries);
                            let mut atts = Vec::with_capacity(n_queries);
                            for q in 0..n_queries {
                                let base_q = query_off + (cand * n_queries + q) * query_words * 8;
                                ts.push(read_u64(base_q + 42 * 8) as u8);
                                atts.push(f64::from_bits(read_u64(base_q + 49 * 8)));
                            }
                            query_truths[cand] = ts;
                            query_attainments[cand] = atts;
                        }
                    }
                }
            }

            let te = dev_state.task_evaluation;
            let facts: [(f64, f64, u64, f64, u64, u64); 3] = [0, 1, 2].map(|i| {
                let f = te.facts[i];
                (
                    f64::from_bits(f.expected_g_bits),
                    f64::from_bits(f.expected_p_bits),
                    f.c,
                    f64::from_bits(f.value_bits),
                    f.eligible,
                    f.complete,
                )
            });
            let edit_work = [
                (
                    dev_state.work[0].edit_commands,
                    dev_state.work[0].added_supports,
                    dev_state.work[0].defined_truth_changes,
                ),
                (
                    dev_state.work[1].edit_commands,
                    dev_state.work[1].added_supports,
                    dev_state.work[1].defined_truth_changes,
                ),
            ];

            out.push(DirectProposalStepDiagnostics {
                step_index: step.step_index,
                executed_bank,
                advanced: res.advanced != 0,
                status: dev_state.status,
                winner_lane: te.winner,
                return_value: f64::from_bits(te.return_bits),
                importance_weight: dev_state.importance_weight,
                actor_eligible: dev_state.actor_eligible,
                cost_cap,
                lane_refusal: te.lane_refusal,
                edit_work,
                facts,
                edit_tuples,
                query_truths,
                query_attainments,
                choices,
                legal_counts,
                active_counts,
                selected_active,
                selected_ranks,
                log_probs,
                component_baselines: baselines,
                text_margins,
                edit_margins,
                edit_details,
                pre_source_u64,
                pre_prefix_u64,
                pre_prefix_extent,
                pre_terminal,
                pre_feedback_features,
                pre_feedback_validity,
                pre_feedback_slots,
                pre_feedback_width,
                pre_task_ground_bytes,
                pre_world_source_bytes,
                pre_world_state_bytes,
                pre_product_support,
                pre_text_rows_u64,
                pre_text_count,
                pre_text_selected,
            });
        }
        Ok(out)
    }

    /// Cold staging of episode/demonstration rows before Update graph capture.
    /// Lazily allocates one reusable `StandalonePolicyWork` buffer set (~2.86 GiB)
    /// and uploads tiny per-row fixed-score metadata (~400 KB/row) strictly BEFORE
    /// the CUPTI ZERO TRANSFER interval.
    pub fn stage_standalone_policy_rows(
        &mut self,
        rows: Vec<DirectStandalonePolicyRow>,
    ) -> Result<usize, SemanticTransitionError> {
        let stream = Arc::clone(&self.inner.stream);
        let provider = Arc::clone(&self.inner.provider);
        let input_cells = self.inner.codebooks.input_cells;
        let tg_bytes = self
            .inner
            .task_ground
            .as_ref()
            .map_or(0usize, |tg| tg.layout.bytes);

        let (live_header, fallback_world_source, fallback_world_state) =
            if let Some(storage) = &self.inner.publication {
                let ctrl = sync_dtoh_vec::<PublicationControl>(
                    &stream,
                    storage.control.device_ptr_value(),
                    1,
                )?[0];
                let live_bank_idx = (ctrl.word & 1) as usize;
                let live_bank = sync_dtoh_vec::<PublicationBank>(
                    &stream,
                    storage.banks[live_bank_idx].device_ptr_value(),
                    1,
                )?[0];
                let dir_len = storage.bank_templates[live_bank_idx].len();
                let live_ranges = sync_dtoh_vec::<PublicationRange>(
                    &stream,
                    storage.directories[live_bank_idx].device_ptr_value(),
                    dir_len,
                )?;
                let read_live_role = |role_id: u64| -> Result<Vec<u8>, SemanticTransitionError> {
                    if let Some(r) = live_ranges
                        .iter()
                        .find(|r| r.role == role_id && r.index == 0)
                    {
                        let ptr = storage.allocations[r.storage_slot as usize]
                            .slice()?
                            .device_ptr_value()
                            + r.offset_bytes;
                        sync_dtoh_vec::<u8>(&stream, ptr, r.length_bytes as usize)
                    } else {
                        Ok(Vec::new())
                    }
                };
                (
                    Some(live_bank.header),
                    read_live_role(59)?,
                    read_live_role(60)?,
                )
            } else {
                (None, Vec::new(), Vec::new())
            };

        let mut patched_codebooks = sync_dtoh_vec::<u64>(
            &stream,
            self.inner.device_codebooks.device_ptr_value(),
            self.inner.device_codebooks.len(),
        )?;
        if let Some(hdr) = live_header {
            if patched_codebooks.len() > 16 {
                patched_codebooks[14] = hdr.semantic_owner;
                patched_codebooks[15] = hdr.semantic_slot;
                patched_codebooks[16] = hdr.semantic_generation;
            }
        }
        let binding = self.inner.binding();
        let dev_state = DeviceState {
            model_generation: live_header.map_or(1, |h| h.model_generation as u32),
            family_id: live_header.map_or(0, |h| h.family_id as u32),
            stream_serial: live_header.map_or(0, |h| h.stream_serial),
            proposal: live_header.map_or(0, |h| h.proposal),
            next_proposal: live_header.map_or(0, |h| h.proposal),
            catalogue_generation: binding.generation,
            catalogue_digest: Identity256::from_bytes(CATALOGUE_DIGEST),
            binding_digest: binding.digest,
            ..DeviceState::default()
        };

        if self.standalone_policy.is_none() {
            let policy = Arc::new(self.inner.allocate_policy_buffers_direct(true)?);
            let codebooks = allocate_publication::<u64>(&provider, patched_codebooks.len())?;
            let support = allocate_zeroed_publication::<u8>(&provider, &stream, input_cells)?;
            let receipts = allocate_zeroed_publication::<SemanticTransitionReceipt>(
                &provider,
                &stream,
                COMPONENT_COUNT,
            )?;
            let state = allocate_publication::<DeviceState>(&provider, 1)?;
            let base_state_template = allocate_publication::<DeviceState>(&provider, 1)?;
            let task_ground = if tg_bytes > 0 {
                Some(allocate_zeroed_publication::<u8>(
                    &provider, &stream, tg_bytes,
                )?)
            } else {
                None
            };
            self.standalone_policy = Some(StandalonePolicyWork {
                policy,
                codebooks,
                support,
                receipts,
                state,
                base_state_template,
                task_ground,
                staged_rows: Vec::new(),
            });
        }
        if let Some(work) = &self.standalone_policy {
            sync_htod_slice(
                &stream,
                &patched_codebooks,
                work.codebooks.device_ptr_value(),
            )?;
            sync_htod_slice(
                &stream,
                &[dev_state],
                work.base_state_template.device_ptr_value(),
            )?;
            sync_htod_slice(&stream, &[dev_state], work.state.device_ptr_value())?;
        }

        let mut staged = Vec::with_capacity(rows.len());
        for row in rows {
            if row.product_support.len() != input_cells {
                return Err(publication_input_error(
                    "standalone policy product_support length mismatch",
                ));
            }
            if row.text_rows_u64.len() != 64 || row.text_selected.len() != 32 {
                return Err(publication_input_error(
                    "standalone policy text_rows must be 64 u64s and text_selected 32 u8s",
                ));
            }
            if tg_bytes > 0
                && !row.task_ground_bytes.is_empty()
                && row.task_ground_bytes.len() != tg_bytes
            {
                return Err(publication_input_error(
                    "standalone policy task_ground_bytes length mismatch",
                ));
            }
            // SAFETY: PreparedActorRefreshDevice is #[repr(C)] plain integers.
            let mut demo: actor_refresh::PreparedActorRefreshDevice = unsafe { std::mem::zeroed() };
            demo.abi = 1;
            demo.role = 1;
            demo.demonstrated_lane = 1;
            demo.demonstrated_choices = row.demonstrated_choices;
            let demonstration =
                allocate_publication::<actor_refresh::PreparedActorRefreshDevice>(&provider, 1)?;
            sync_htod_slice(&stream, &[demo], demonstration.device_ptr_value())?;

            let product_support = allocate_publication::<u8>(&provider, input_cells)?;
            sync_htod_slice(
                &stream,
                &row.product_support,
                product_support.device_ptr_value(),
            )?;

            let task_ground = if tg_bytes > 0 {
                let buf = allocate_publication::<u8>(&provider, tg_bytes)?;
                if !row.task_ground_bytes.is_empty() {
                    sync_htod_slice(&stream, &row.task_ground_bytes, buf.device_ptr_value())?;
                } else if let Some(tg) = &self.inner.task_ground {
                    async_dtod(
                        &stream,
                        buf.device_ptr_value(),
                        tg.device.device_ptr_value(),
                        tg_bytes,
                    )?;
                    stream
                        .synchronize()
                        .map_err(|e| runtime_error("standalone default task_ground sync", e))?;
                }
                buf
            } else {
                allocate_zeroed_publication::<u8>(&provider, &stream, 8)?
            };

            let src_bytes: &[u8] = if !row.world_source_bytes.is_empty() {
                &row.world_source_bytes
            } else {
                &fallback_world_source
            };
            let st_bytes: &[u8] = if !row.world_state_bytes.is_empty() {
                &row.world_state_bytes
            } else {
                &fallback_world_state
            };
            let replay = if !src_bytes.is_empty() && !st_bytes.is_empty() {
                let world_source = allocate_publication::<u8>(&provider, src_bytes.len())?;
                sync_htod_slice(&stream, src_bytes, world_source.device_ptr_value())?;
                let world_state = allocate_publication::<u8>(&provider, st_bytes.len())?;
                sync_htod_slice(&stream, st_bytes, world_state.device_ptr_value())?;
                // SAFETY: PublicationBank is #[repr(C)] plain integers.
                let mut rbank: PublicationBank = unsafe { std::mem::zeroed() };
                rbank.header.publication_word = 1;
                rbank.header.range_count = 2;
                let bank = allocate_publication::<PublicationBank>(&provider, 1)?;
                sync_htod_slice(&stream, &[rbank], bank.device_ptr_value())?;
                let rlease = PublicationLease {
                    abi: 1,
                    status: 0,
                    instance: Identity256::default(),
                    word: 1,
                    bank: 0,
                    epoch: 1,
                    active: 1,
                    transition_kind: 1,
                };
                let lease = allocate_publication::<PublicationLease>(&provider, 1)?;
                sync_htod_slice(&stream, &[rlease], lease.device_ptr_value())?;
                let actual = allocate_publication::<u64>(&provider, 3)?;
                sync_htod_slice(&stream, &[0u64, 1u64, 1u64], actual.device_ptr_value())?;
                let dir_entries = [
                    PublicationRange {
                        role: 59,
                        index: 0,
                        storage_slot: 0,
                        generation: 0,
                        offset_bytes: 0,
                        length_bytes: src_bytes.len() as u64,
                        logical_begin: 0,
                        logical_end: src_bytes.len() as u64,
                    },
                    PublicationRange {
                        role: 60,
                        index: 0,
                        storage_slot: 0,
                        generation: 0,
                        offset_bytes: 0,
                        length_bytes: st_bytes.len() as u64,
                        logical_begin: 0,
                        logical_end: st_bytes.len() as u64,
                    },
                ];
                let directory = allocate_publication::<PublicationRange>(&provider, 2)?;
                sync_htod_slice(&stream, &dir_entries, directory.device_ptr_value())?;
                let copy_rows = [
                    prepared_replay::ReplayCopyRow {
                        role: 59,
                        index: 0,
                        model: 0,
                        slots: [0, 0],
                        offsets: [0, 0],
                        bytes: [src_bytes.len() as u64, 0],
                        destination: world_source.device_ptr_value(),
                        capacity: src_bytes.len() as u64,
                    },
                    prepared_replay::ReplayCopyRow {
                        role: 60,
                        index: 0,
                        model: 0,
                        slots: [0, 0],
                        offsets: [0, 0],
                        bytes: [st_bytes.len() as u64, 0],
                        destination: world_state.device_ptr_value(),
                        capacity: st_bytes.len() as u64,
                    },
                ];
                let rows_buf =
                    allocate_publication::<prepared_replay::ReplayCopyRow>(&provider, 2)?;
                sync_htod_slice(&stream, &copy_rows, rows_buf.device_ptr_value())?;
                Some(StandaloneWorldReplay {
                    world_source,
                    world_state,
                    bank,
                    lease,
                    actual,
                    directory,
                    rows: rows_buf,
                })
            } else {
                None
            };

            let text_rows = allocate_publication::<u64>(&provider, 64)?;
            sync_htod_slice(&stream, &row.text_rows_u64, text_rows.device_ptr_value())?;
            let text_count = allocate_publication::<u64>(&provider, 1)?;
            sync_htod_slice(&stream, &[row.text_count], text_count.device_ptr_value())?;
            let text_selected = allocate_publication::<u8>(&provider, 32)?;
            sync_htod_slice(
                &stream,
                &row.text_selected,
                text_selected.device_ptr_value(),
            )?;

            let last_receipts = allocate_zeroed_publication::<SemanticTransitionReceipt>(
                &provider,
                &stream,
                COMPONENT_COUNT,
            )?;
            let last_selected_vjps = allocate_zeroed_publication::<SemanticPolicySelectedScoreVjp>(
                &provider,
                &stream,
                COMPONENT_COUNT,
            )?;
            let last_forward_status = allocate_zeroed_publication::<u64>(&provider, &stream, 1)?;
            let last_backward_status = allocate_zeroed_publication::<u64>(&provider, &stream, 1)?;

            staged.push(StagedStandalonePolicyRow {
                demonstration,
                product_support,
                task_ground,
                replay,
                text_rows,
                text_count,
                text_selected,
                last_receipts,
                last_selected_vjps,
                last_forward_status,
                last_backward_status,
            });
        }
        stream
            .synchronize()
            .map_err(|e| runtime_error("stage_standalone_policy_rows sync", e))?;
        let count = staged.len();
        if let Some(work) = &mut self.standalone_policy {
            work.staged_rows = staged;
        }
        Ok(count)
    }

    pub fn release_standalone_policy_work(&mut self) -> Result<(), SemanticTransitionError> {
        self.inner
            .stream
            .synchronize()
            .map_err(|e| runtime_error("sync before release_standalone_policy_work", e))?;
        self.standalone_policy = None;
        Ok(())
    }

    /// Record unmodified `semantic_policy_uniform_domains`, `semantic_transition_execute`
    /// (`publication.control = 0, fixed_score = true`), and `semantic_transition_policy_backward`
    /// (`mode = 0`) straight into the active Update CUDA graph phase — ZERO H2D, ZERO D2H!
    #[expect(clippy::too_many_arguments)]
    pub fn record_standalone_policy_backward(
        &mut self,
        row_idx: usize,
        inputs: DirectPolicyInputs,
        score_cotangents: DlpackManagedTensor,
        d_params_out: DlpackManagedTensor,
        d_text_out: DlpackManagedTensor,
        status_out: DlpackManagedTensor,
    ) -> Result<(), SemanticTransitionError> {
        if self.active_capture.is_none() {
            return Err(SemanticTransitionError::NotBound);
        }
        let dev = self.device_ordinal() as i32;
        let (tl_ptr, tl_bytes, _) = dlpack_ptr_bytes(&inputs.text_logits, dev)?;
        let (sup_ptr, sup_bytes, _) = dlpack_ptr_bytes(&inputs.product_support, dev)?;
        let (par_ptr, par_bytes, _) = dlpack_ptr_bytes(&inputs.parameters, dev)?;
        let (base_ptr, base_bytes, _) = dlpack_ptr_bytes(&inputs.component_baselines, dev)?;
        let (pe_ptr, pe_bytes, _) = dlpack_ptr_bytes(&inputs.parameter_errors, dev)?;
        let (be_ptr, be_bytes, _) = dlpack_ptr_bytes(&inputs.baseline_errors, dev)?;
        let (pd_ptr, pd_bytes, _) = dlpack_ptr_bytes(&inputs.parameter_domains, dev)?;
        let (td_ptr, td_bytes, _) = dlpack_ptr_bytes(&inputs.text_domains, dev)?;
        let (bd_ptr, bd_bytes, _) = dlpack_ptr_bytes(&inputs.baseline_domains, dev)?;
        let (cot_ptr, cot_bytes, _) = dlpack_ptr_bytes(&score_cotangents, dev)?;
        let (dp_out_ptr, dp_out_bytes, _) = dlpack_ptr_bytes(&d_params_out, dev)?;
        let (dt_out_ptr, dt_out_bytes, _) = dlpack_ptr_bytes(&d_text_out, dev)?;
        let (st_out_ptr, st_out_bytes, _) = dlpack_ptr_bytes(&status_out, dev)?;

        if cot_bytes != COMPONENT_COUNT * size_of::<f64>() {
            return Err(publication_input_error(
                "score_cotangents must be FP64[136]",
            ));
        }
        if st_out_bytes != size_of::<u64>() {
            return Err(publication_input_error("status_out must be U64[1]"));
        }

        let stream = Arc::clone(&self.inner.stream);
        let work = self
            .standalone_policy
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let staged = work
            .staged_rows
            .get(row_idx)
            .ok_or_else(|| publication_input_error("standalone policy row_idx out of range"))?;
        let policy = &work.policy;
        let adjoint = policy
            .temporal_adjoints
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;

        let checked_copy = |name: &str,
                            dst: u64,
                            src: u64,
                            actual: usize,
                            expected: usize|
         -> Result<(u64, u64, usize), SemanticTransitionError> {
            if actual != expected {
                return Err(SemanticTransitionError::InvalidInput {
                    detail: format!(
                        "record_standalone_policy_backward {name} byte size mismatch: got {actual}, expected {expected}"
                    ),
                });
            }
            Ok((dst, src, expected))
        };

        let copies = [
            checked_copy(
                "text_logits",
                policy.text_logits.device_ptr_value(),
                tl_ptr,
                tl_bytes,
                policy.text_logits.len() * 4,
            )?,
            checked_copy(
                "parameters",
                policy.parameters.device_ptr_value(),
                par_ptr,
                par_bytes,
                policy.parameters.len() * 4,
            )?,
            checked_copy(
                "component_baselines",
                policy.component_baselines.device_ptr_value(),
                base_ptr,
                base_bytes,
                policy.component_baselines.len() * 4,
            )?,
            checked_copy(
                "parameter_errors",
                policy.numerical.parameter_errors.device_ptr_value(),
                pe_ptr,
                pe_bytes,
                policy.numerical.parameter_errors.len() * 8,
            )?,
            checked_copy(
                "baseline_errors",
                policy.numerical.baseline_errors.device_ptr_value(),
                be_ptr,
                be_bytes,
                policy.numerical.baseline_errors.len() * 8,
            )?,
            checked_copy(
                "parameter_domains",
                policy.numerical.parameter_domains.device_ptr_value(),
                pd_ptr,
                pd_bytes,
                policy.numerical.parameter_domains.len() * 8,
            )?,
            checked_copy(
                "text_domains",
                policy.numerical.text_domains.device_ptr_value(),
                td_ptr,
                td_bytes,
                policy.numerical.text_domains.len() * 8,
            )?,
            checked_copy(
                "baseline_domains",
                policy.numerical.baseline_domains.device_ptr_value(),
                bd_ptr,
                bd_bytes,
                policy.numerical.baseline_domains.len() * 8,
            )?,
            checked_copy(
                "d_params_out",
                dp_out_ptr,
                adjoint.parameters.device_ptr_value(),
                dp_out_bytes,
                adjoint.parameters.len() * 4,
            )?,
            checked_copy(
                "d_text_out",
                dt_out_ptr,
                adjoint.text_logits.device_ptr_value(),
                dt_out_bytes,
                adjoint.text_logits.len() * 4,
            )?,
        ];
        // Input D2D copies (first 8) + staged support, task_ground, fresh state template
        for &(dst, src, bytes) in &copies[..8] {
            async_dtod(&stream, dst, src, bytes)?;
        }
        // Use caller product_support if same size (or staged support — prefer staged bit-exact support!)
        let _ = (sup_ptr, sup_bytes);
        async_dtod(
            &stream,
            work.support.device_ptr_value(),
            staged.product_support.device_ptr_value(),
            work.support.len(),
        )?;
        if let Some(dst_tg) = &work.task_ground {
            async_dtod(
                &stream,
                dst_tg.device_ptr_value(),
                staged.task_ground.device_ptr_value(),
                dst_tg.len(),
            )?;
        }
        async_dtod(
            &stream,
            work.state.device_ptr_value(),
            work.base_state_template.device_ptr_value(),
            size_of::<DeviceState>(),
        )?;

        // 1. Launch unmodified `semantic_policy_uniform_domains`
        let pol_desc = SemanticTransitionSession::retained_policy_descriptor(policy.as_ref());
        let mut uniform = policy.numerical.uniform.initial_descriptor;
        uniform.transfer_target = self.native_work_sink.device_ptr_value();
        uniform.transferred = 0;
        {
            let mut recorder = self.inner.domain.new_strict_recorder();
            recorder.read(&policy.parameters);
            recorder.read(&policy.component_baselines);
            recorder.read(&self.inner.device_components);
            recorder.read(&work.support);
            policy.numerical.record(&mut recorder);
            recorder.write(&policy.numerical.uniform.descriptor);
            recorder.read_write(&self.native_work_sink);
            let components_ptr = self.inner.device_components.device_ptr_value();
            let support_ptr = work.support.device_ptr_value();
            let k_core = self.kernels.policy_uniform_domains_core.clone();
            let k_text = self.kernels.policy_uniform_domains_text.clone();
            let has_group = uniform.group.kind != 0;
            enqueue_recorded(
                &self.inner.domain,
                &mut self.inner.poisoned,
                recorder,
                |enqueue| {
                    let launch_pair = |family: u32| -> Result<(), XlogError> {
                        unsafe {
                            k_core.clone().launch_in(
                                enqueue,
                                LaunchConfig {
                                    grid_dim: (1, 1, 1),
                                    block_dim: (256, 1, 1),
                                    shared_mem_bytes: 0,
                                },
                                (pol_desc, uniform, components_ptr, support_ptr, 0u64, family),
                            )
                        }
                        .map_err(|e| XlogError::Kernel(e.to_string()))?;
                        unsafe {
                            k_text.clone().launch_in(
                                enqueue,
                                LaunchConfig {
                                    grid_dim: (256, 1, 1),
                                    block_dim: (256, 1, 1),
                                    shared_mem_bytes: 0,
                                },
                                (pol_desc, uniform, components_ptr, support_ptr, family),
                            )
                        }
                        .map_err(|e| XlogError::Kernel(e.to_string()))
                    };
                    launch_pair(0)?;
                    if has_group {
                        launch_pair(1)?;
                        launch_pair(2)?;
                    }
                    Ok::<(), XlogError>(())
                },
            )?;
        }

        // 2. Launch unmodified `semantic_transition_execute` with publication.control = 0 & fixed_score = true
        let text_binding = TextBinding {
            rows: staged.text_rows.device_ptr_value(),
            count: staged.text_count.device_ptr_value(),
            selected: staged.text_selected.device_ptr_value(),
        };
        let mut descriptor = self.inner.descriptor();
        descriptor.publication = PublicationCommand::default(); // control = 0!
        descriptor.codebooks = work.codebooks.device_ptr_value();
        descriptor.logits = policy.text_logits.device_ptr_value();
        descriptor.support = work.support.device_ptr_value();
        descriptor.receipts = work.receipts.device_ptr_value();
        descriptor.state = work.state.device_ptr_value();
        descriptor.text = text_binding;
        descriptor.policy = pol_desc;
        descriptor.model_work = ModelWorkInput::default();
        descriptor.replay = prepared_replay::PreparedReplayDescriptor::default();
        if let Some(replay) = &staged.replay {
            descriptor.publication.lease = replay.lease.device_ptr_value();
            descriptor.replay.parent = prepared_replay::ReplayCopyDescriptor {
                rows: replay.rows.device_ptr_value(),
                count: 2,
                bank: replay.bank.device_ptr_value(),
                directory: replay.directory.device_ptr_value(),
                directory_count: 2,
                arena: 0,
                arena_words: 0,
                actual: replay.actual.device_ptr_value(),
            };
        }
        descriptor.policy_work = 0;
        descriptor.policy_score = staged.demonstration.device_ptr_value();
        if let Some(dst_tg) = &work.task_ground {
            descriptor.task_ground = dst_tg.device_ptr_value();
            descriptor.task_ground_bytes = dst_tg.len() as u64;
        }
        {
            let mut exec_rec = self.inner.domain.new_strict_recorder();
            exec_rec.read(&work.codebooks);
            if let Some(replay) = &staged.replay {
                exec_rec.read(&replay.world_source);
                exec_rec.read(&replay.world_state);
                exec_rec.read(&replay.bank);
                exec_rec.read(&replay.lease);
                exec_rec.read(&replay.actual);
                exec_rec.read(&replay.directory);
                exec_rec.read(&replay.rows);
            }
            exec_rec.read(&self.inner.device_components);
            exec_rec.read(&staged.demonstration);
            exec_rec.read(&staged.text_rows);
            exec_rec.read(&staged.text_count);
            exec_rec.read(&staged.text_selected);
            exec_rec.read(&work.support);
            exec_rec.write(&self.inner.scratch);
            exec_rec.read_write(&work.receipts);
            exec_rec.read_write(&work.state);
            exec_rec.read(&policy.parameters);
            exec_rec.read(&policy.text_logits);
            exec_rec.read(&policy.component_baselines);
            exec_rec.read_write(&policy.recurrent);
            exec_rec.write(&policy.hidden);
            exec_rec.write(&policy.scores);
            exec_rec.write(&policy.retained_scores);
            exec_rec.write(&policy.final_masks);
            exec_rec.write(&policy.active_sets);
            exec_rec.write(&policy.pwl_cells);
            exec_rec.write(&policy.selected_score_vjps);
            policy.numerical.record(&mut exec_rec);
            if let Some((_, task_words)) = &self.inner.task {
                exec_rec.read(task_words);
            }
            if let Some(dst_tg) = &work.task_ground {
                exec_rec.read_write(dst_tg);
            }
            if let Some(tg) = &self.inner.task_ground {
                exec_rec.read_write(&tg.support_truths);
                exec_rec.read_write(&tg.support_lineage);
                if !tg.measure.is_empty() {
                    exec_rec.read_write(&tg.measure);
                }
            }
            self.inner.graph.record_transition(&mut exec_rec);
            let execute_k = self.inner.execute.clone();
            let admissible_text_k = self.kernels.policy_uniform_admissible_text.clone();
            enqueue_recorded(
                &self.inner.domain,
                &mut self.inner.poisoned,
                exec_rec,
                |enqueue| {
                    unsafe {
                        admissible_text_k.launch_in(
                            enqueue,
                            LaunchConfig {
                                grid_dim: (256, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (descriptor.policy,),
                        )
                    }
                    .map_err(|e| XlogError::Kernel(e.to_string()))?;
                    unsafe {
                        execute_k.launch_in(
                            enqueue,
                            LaunchConfig {
                                grid_dim: (1, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (descriptor,),
                        )
                    }
                    .map_err(|e| XlogError::Kernel(e.to_string()))
                },
            )?;
        }

        // 3. Launch unmodified `semantic_transition_policy_backward` with mode = 0
        descriptor.policy_score = 0;
        descriptor.backward = PolicyBackward {
            mode: 0,
            cotangents: adjoint.coefficients.device_ptr_value(),
            score_cotangent_snapshot: cot_ptr,
            parameters: adjoint.parameters.device_ptr_value(),
            text: adjoint.text_logits.device_ptr_value(),
            baselines: adjoint.component_baselines.device_ptr_value(),
            recurrent: adjoint.recurrent.device_ptr_value(),
            scores: adjoint.scores.device_ptr_value(),
            status: adjoint.status.device_ptr_value(),
            parameter_cells: policy.parameters.len() as u64,
            text_cells: policy.text_logits.len() as u64,
            work: adjoint.work.device_ptr_value(),
            numerical: adjoint
                .numerical
                .as_ref()
                .map_or_else(PolicyAdjointNumericalDescriptor::default, |n| {
                    n.descriptor()
                }),
            ..PolicyBackward::default()
        };
        {
            let mut bwd_rec = self.inner.domain.new_strict_recorder();
            bwd_rec.read(&work.support);
            bwd_rec.read(&work.receipts);
            bwd_rec.read(&work.state);
            bwd_rec.read(&staged.text_rows);
            bwd_rec.read(&staged.text_count);
            bwd_rec.read(&staged.text_selected);
            bwd_rec.read(&work.codebooks);
            if let Some(replay) = &staged.replay {
                bwd_rec.read(&replay.world_source);
                bwd_rec.read(&replay.world_state);
                bwd_rec.read(&replay.bank);
                bwd_rec.read(&replay.lease);
                bwd_rec.read(&replay.actual);
                bwd_rec.read(&replay.directory);
                bwd_rec.read(&replay.rows);
            }
            bwd_rec.read(&self.inner.device_components);
            if let Some((_, task_words)) = &self.inner.task {
                bwd_rec.read(task_words);
            }
            if let Some(dst_tg) = &work.task_ground {
                bwd_rec.read(dst_tg);
            }
            bwd_rec.read(&policy.parameters);
            bwd_rec.read(&policy.recurrent);
            bwd_rec.read(&policy.text_logits);
            bwd_rec.read(&policy.component_baselines);
            bwd_rec.read(&policy.retained_scores);
            bwd_rec.read(&policy.final_masks);
            bwd_rec.read(&policy.active_sets);
            bwd_rec.read(&policy.pwl_cells);
            bwd_rec.read(&policy.selected_score_vjps);
            policy.numerical.record(&mut bwd_rec);
            bwd_rec.write(&self.inner.scratch);
            bwd_rec.write(&policy.hidden);
            bwd_rec.write(&policy.scores);
            bwd_rec.write(&adjoint.parameters);
            bwd_rec.write(&adjoint.text_logits);
            bwd_rec.write(&adjoint.component_baselines);
            bwd_rec.write(&adjoint.recurrent);
            bwd_rec.write(&adjoint.scores);
            bwd_rec.write(&adjoint.coefficients);
            bwd_rec.write(&adjoint.status);
            bwd_rec.write(&adjoint.work);
            if let Some(num) = &adjoint.numerical {
                for buf in num.buffers() {
                    bwd_rec.write(buf);
                }
            }
            let bwd_k = self.inner.execute_policy_backward.clone();
            enqueue_recorded(
                &self.inner.domain,
                &mut self.inner.poisoned,
                bwd_rec,
                |enqueue| {
                    unsafe {
                        bwd_k.launch_in(
                            enqueue,
                            LaunchConfig {
                                grid_dim: (1, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (descriptor,),
                        )
                    }
                    .map_err(|e| XlogError::Kernel(e.to_string()))
                },
            )?;
        }

        // 4. Async D2D copy outputs to caller tensors & per-row cold observation buffers
        async_dtod(
            &stream,
            dp_out_ptr,
            adjoint.parameters.device_ptr_value(),
            adjoint.parameters.len() * 4,
        )?;
        async_dtod(
            &stream,
            dt_out_ptr,
            adjoint.text_logits.device_ptr_value(),
            adjoint.text_logits.len() * 4,
        )?;
        async_dtod(
            &stream,
            st_out_ptr,
            adjoint.status.device_ptr_value(),
            size_of::<u64>(),
        )?;
        async_dtod(
            &stream,
            staged.last_receipts.device_ptr_value(),
            work.receipts.device_ptr_value(),
            COMPONENT_COUNT * size_of::<SemanticTransitionReceipt>(),
        )?;
        async_dtod(
            &stream,
            staged.last_selected_vjps.device_ptr_value(),
            policy.selected_score_vjps.device_ptr_value(),
            COMPONENT_COUNT * size_of::<SemanticPolicySelectedScoreVjp>(),
        )?;
        let state_status_ptr =
            work.state.device_ptr_value() + (std::mem::offset_of!(DeviceState, status) as u64);
        async_dtod(
            &stream,
            staged.last_forward_status.device_ptr_value(),
            state_status_ptr,
            size_of::<u64>(),
        )?;
        async_dtod(
            &stream,
            staged.last_backward_status.device_ptr_value(),
            adjoint.status.device_ptr_value(),
            size_of::<u64>(),
        )?;

        if let Some(cap) = &mut self.active_capture {
            if let Some(step) = cap.steps.first_mut() {
                step.retained_dlpacks.extend([
                    inputs.text_logits,
                    inputs.product_support,
                    inputs.parameters,
                    inputs.component_baselines,
                    inputs.parameter_errors,
                    inputs.baseline_errors,
                    inputs.parameter_domains,
                    inputs.text_domains,
                    inputs.baseline_domains,
                    score_cotangents,
                    d_params_out,
                    d_text_out,
                    status_out,
                ]);
            }
        }
        Ok(())
    }

    /// Cold post-launch readback of exact live `log pi_rel` and active/selected counts
    /// for every standalone policy-backward row executed in the completed Update.
    pub fn observe_standalone_policy_rows(
        &self,
    ) -> Result<Vec<DirectStandalonePolicyRowOutcome>, SemanticTransitionError> {
        let Some(work) = &self.standalone_policy else {
            return Ok(Vec::new());
        };
        let stream = Arc::clone(&self.inner.stream);
        let mut out = Vec::with_capacity(work.staged_rows.len());
        for (row_index, staged) in work.staged_rows.iter().enumerate() {
            let forward_status =
                sync_dtoh_vec::<u64>(&stream, staged.last_forward_status.device_ptr_value(), 1)?[0];
            let backward_status =
                sync_dtoh_vec::<u64>(&stream, staged.last_backward_status.device_ptr_value(), 1)?
                    [0];
            let receipts = sync_dtoh_vec::<SemanticTransitionReceipt>(
                &stream,
                staged.last_receipts.device_ptr_value(),
                COMPONENT_COUNT,
            )?;
            let mut legal_counts = Vec::with_capacity(COMPONENT_COUNT);
            let mut active_counts = Vec::with_capacity(COMPONENT_COUNT);
            let mut selected_active = Vec::with_capacity(COMPONENT_COUNT);
            let mut log_probs = Vec::with_capacity(COMPONENT_COUNT);
            for i in 0..COMPONENT_COUNT {
                legal_counts.push(receipts[i].legal_count);
                active_counts.push(receipts[i].active_count);
                selected_active.push(u8::from(receipt_selected_active(&receipts[i])));
                log_probs.push(u192_prob_to_log_f64(
                    receipts[i].p,
                    receipts[i].q,
                    receipts[i].legal_count,
                ));
            }
            out.push(DirectStandalonePolicyRowOutcome {
                row_index,
                forward_status,
                backward_status,
                legal_counts,
                active_counts,
                selected_active,
                log_probs,
            });
        }
        Ok(out)
    }

    #[doc(hidden)]
    pub fn prefix_capacity_layout_for_test(
        layout: SemanticTensorLayout,
        capacity: u64,
    ) -> Result<SemanticTensorLayout, SemanticTransitionError> {
        prefix_capacity_layout(layout, capacity)
    }

    #[doc(hidden)]
    pub fn publication_tensor_copy_plan_for_test(
        src_layout: &SemanticTensorLayout,
        dst_layout: Option<&SemanticTensorLayout>,
        src_limit_bytes: usize,
        dst_len_bytes: usize,
    ) -> Result<(bool, Vec<(u64, u64, usize)>), SemanticTransitionError> {
        publication_tensor_copy_plan(src_layout, dst_layout, src_limit_bytes, dst_len_bytes)
    }

    #[doc(hidden)]
    pub fn receipt_selected_active_for_test(receipt: &SemanticTransitionReceipt) -> bool {
        receipt_selected_active(receipt)
    }

    #[doc(hidden)]
    #[allow(clippy::type_complexity)]
    pub fn learning_phase_transition_plan_for_test(
        live_ranges: &[[u64; 8]],
        bank_templates: &[Vec<[u64; 8]>; 2],
        slot_generations: &[u64],
        dst_model_slot: u64,
        copy_reset_len: Option<u64>,
    ) -> Result<
        (
            Vec<[u64; 8]>,
            Vec<[u64; 8]>,
            Vec<[u64; 6]>,
            Option<(usize, u64, usize)>,
        ),
        SemanticTransitionError,
    > {
        let decode = |raw: &[u64; 8]| PublicationRange {
            role: raw[0],
            index: raw[1],
            storage_slot: raw[2],
            generation: raw[3],
            offset_bytes: raw[4],
            length_bytes: raw[5],
            logical_begin: raw[6],
            logical_end: raw[7],
        };
        let encode = |r: &PublicationRange| {
            [
                r.role,
                r.index,
                r.storage_slot,
                r.generation,
                r.offset_bytes,
                r.length_bytes,
                r.logical_begin,
                r.logical_end,
            ]
        };
        let live: Vec<PublicationRange> = live_ranges.iter().map(decode).collect();
        let templates = [
            bank_templates[0].iter().map(decode).collect::<Vec<_>>(),
            bank_templates[1].iter().map(decode).collect::<Vec<_>>(),
        ];
        let plan = plan_learning_phase_directories(
            &live,
            &templates,
            slot_generations,
            dst_model_slot,
            copy_reset_len,
        )?;
        Ok((
            plan.dir0.iter().map(encode).collect(),
            plan.dir1.iter().map(encode).collect(),
            plan.copies
                .iter()
                .map(|c| {
                    [
                        c.role,
                        c.index,
                        c.src_slot,
                        c.dst_slot,
                        c.offset_bytes,
                        c.length_bytes,
                    ]
                })
                .collect(),
            plan.copy_reset_target,
        ))
    }

    #[doc(hidden)]
    pub fn learning_phase_op_and_generations_for_test(
        assignments: &[DirectFoldAssignment],
        current_model_gen: u64,
        current_neural_gen: u64,
        contract_model_gen: u64,
    ) -> Result<(u64, u64, u64), SemanticTransitionError> {
        learning_phase_op_and_generations(
            assignments,
            current_model_gen,
            current_neural_gen,
            contract_model_gen,
        )
    }

    #[doc(hidden)]
    pub fn learning_phase_source_uses_dst_for_test(
        assignments: &[DirectFoldAssignment],
        mode: u64,
        source_role: u64,
        source_index: u64,
    ) -> bool {
        let targets = learning_phase_stage0_targets(assignments);
        learning_phase_source_uses_dst(mode, source_role, source_index, &targets)
    }

    #[doc(hidden)]
    pub fn encode_retention_anchor_checkpoint_trailer_for_test(
        lower_bound: Option<f64>,
        phase_start_generation: Option<u64>,
        record: Option<&SemanticRetentionAnchorRecord>,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        encode_retention_anchor_checkpoint_trailer(
            &mut out,
            lower_bound,
            phase_start_generation,
            record,
        );
        out
    }

    #[doc(hidden)]
    pub fn decode_retention_anchor_checkpoint_trailer_for_test(
        version: u32,
        trailer: &[u8],
        original_instance: [u64; 4],
        bank_model_generation: u64,
        contract_model_generation: u64,
    ) -> Result<
        (
            Option<f64>,
            Option<u64>,
            Option<SemanticRetentionAnchorRecord>,
        ),
        SemanticTransitionError,
    > {
        decode_retention_anchor_checkpoint_trailer(
            version,
            trailer,
            original_instance,
            bank_model_generation,
            contract_model_generation,
        )
    }

    #[doc(hidden)]
    pub fn rebind_retention_anchor_for_handoff_for_test(
        lower_bound: Option<f64>,
        phase_start_generation: Option<u64>,
        source_record: Option<SemanticRetentionAnchorRecord>,
        source_original_instance: [u64; 4],
        source_model_generation: u64,
        target_original_instance: [u64; 4],
        target_model_generation: u64,
    ) -> Result<
        (
            Option<f64>,
            Option<u64>,
            Option<SemanticRetentionAnchorRecord>,
        ),
        SemanticTransitionError,
    > {
        rebind_retention_anchor_for_handoff(
            lower_bound,
            phase_start_generation,
            source_record,
            source_original_instance,
            source_model_generation,
            target_original_instance,
            target_model_generation,
        )
    }
}

fn rebind_retention_anchor_for_handoff(
    lower_bound: Option<f64>,
    phase_start_generation: Option<u64>,
    source_record: Option<SemanticRetentionAnchorRecord>,
    source_original_instance: [u64; 4],
    source_model_generation: u64,
    target_original_instance: [u64; 4],
    target_model_generation: u64,
) -> Result<
    (
        Option<f64>,
        Option<u64>,
        Option<SemanticRetentionAnchorRecord>,
    ),
    SemanticTransitionError,
> {
    if let Some(lower) = lower_bound {
        if !lower.is_finite() {
            return Err(publication_input_error(
                "non-finite retention anchor lower bound during model handoff",
            ));
        }
        if source_record.is_none() {
            return Err(publication_input_error(
                "enabled retention anchor missing GPU record during model handoff",
            ));
        }
    }
    let rebound = if let Some(mut rec) = source_record {
        if rec.reserved != 0 {
            return Err(publication_input_error(
                "invalid reserved word in source retention anchor during model handoff",
            ));
        }
        if phase_start_generation != Some(rec.phase_start_generation) {
            return Err(publication_input_error(
                "source retention anchor phase_start_generation mismatch during model handoff",
            ));
        }
        if rec.abi == 1 {
            if !rec.verify_sealed(source_original_instance)
                || rec.anchor_model_generation > source_model_generation
                || rec.anchor_model_generation > target_model_generation
            {
                return Err(publication_input_error(
                    "source GPU retention anchor failed seal or generation verification during model handoff",
                ));
            }
            rec.phase_instance = target_original_instance;
            rec.seal = rec.expected_seal();
        } else if rec.abi == 0 {
            if lower_bound.is_none()
                || rec.anchor_correct != 0
                || rec.anchor_denominator != 0
                || rec.anchor_model_generation != 0
                || rec.row_content_identity != [0; 4]
                || rec.seal != [0; 4]
                || rec.phase_instance != source_original_instance
                || rec.phase_start_generation > source_model_generation
                || rec.phase_start_generation > target_model_generation
            {
                return Err(publication_input_error(
                    "invalid unsealed source retention anchor during model handoff",
                ));
            }
            rec.phase_instance = target_original_instance;
        } else {
            return Err(publication_input_error(
                "unsupported source retention anchor ABI during model handoff",
            ));
        }
        Some(rec)
    } else {
        None
    };
    Ok((lower_bound, phase_start_generation, rebound))
}

fn encode_retention_anchor_checkpoint_trailer(
    dst: &mut Vec<u8>,
    lower_bound: Option<f64>,
    phase_start_generation: Option<u64>,
    record: Option<&SemanticRetentionAnchorRecord>,
) {
    let anchor_enabled = u64::from(lower_bound.is_some());
    let anchor_lower_bits = lower_bound.map(f64::to_bits).unwrap_or(0);
    let has_phase_start = u64::from(phase_start_generation.is_some());
    let phase_start_gen = phase_start_generation.unwrap_or(0);
    dst.extend_from_slice(&anchor_enabled.to_le_bytes());
    dst.extend_from_slice(&anchor_lower_bits.to_le_bytes());
    dst.extend_from_slice(&has_phase_start.to_le_bytes());
    dst.extend_from_slice(&phase_start_gen.to_le_bytes());
    dst.extend_from_slice(&u64::from(record.is_some()).to_le_bytes());
    if let Some(rec) = record {
        let bytes = publication_abi_bytes(&[*rec]);
        dst.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        dst.extend_from_slice(&bytes);
    }
}

fn decode_retention_anchor_checkpoint_trailer(
    version: u32,
    trailer: &[u8],
    original_instance: [u64; 4],
    bank_model_generation: u64,
    contract_model_generation: u64,
) -> Result<
    (
        Option<f64>,
        Option<u64>,
        Option<SemanticRetentionAnchorRecord>,
    ),
    SemanticTransitionError,
> {
    if version == DIRECT_CKPT_VERSION_V1 {
        let start =
            (bank_model_generation == contract_model_generation).then_some(bank_model_generation);
        return Ok((None, start, None));
    }
    if version != DIRECT_CKPT_VERSION {
        return Err(publication_input_error(
            "unsupported DirectSemanticSession checkpoint version",
        ));
    }
    let mut cur = 0usize;
    let read_u64 = |m: &[u8], c: &mut usize| -> Result<u64, SemanticTransitionError> {
        if *c + 8 > m.len() {
            return Err(publication_input_error(
                "truncated checkpoint retention anchor trailer",
            ));
        }
        let v = u64::from_le_bytes(m[*c..*c + 8].try_into().unwrap());
        *c += 8;
        Ok(v)
    };
    let anchor_enabled = read_u64(trailer, &mut cur)?;
    let anchor_lower_bits = read_u64(trailer, &mut cur)?;
    let has_phase_start = read_u64(trailer, &mut cur)?;
    let phase_start_gen = read_u64(trailer, &mut cur)?;
    let has_anchor_record = read_u64(trailer, &mut cur)?;
    if anchor_enabled > 1 || has_phase_start > 1 || has_anchor_record > 1 {
        return Err(publication_input_error(
            "invalid checkpoint retention anchor flags",
        ));
    }
    if has_phase_start == 0 && phase_start_gen != 0 {
        return Err(publication_input_error(
            "unexpected phase_start_generation when absent in checkpoint trailer",
        ));
    }
    let lower = if anchor_enabled == 1 {
        let v = f64::from_bits(anchor_lower_bits);
        if !v.is_finite() {
            return Err(publication_input_error(
                "non-finite checkpoint retention anchor lower bound",
            ));
        }
        Some(v)
    } else {
        if anchor_lower_bits != 0 {
            return Err(publication_input_error(
                "unexpected lower bound bits on disabled checkpoint retention anchor",
            ));
        }
        None
    };
    let rec = if has_anchor_record == 1 {
        let rec_len = read_u64(trailer, &mut cur)? as usize;
        if cur + rec_len > trailer.len() {
            return Err(publication_input_error(
                "truncated checkpoint retention anchor record payload",
            ));
        }
        let rec_bytes = &trailer[cur..cur + rec_len];
        cur += rec_len;
        if rec_bytes.len() != size_of::<SemanticRetentionAnchorRecord>() {
            return Err(publication_input_error(
                "checkpoint retention anchor record ABI size mismatch",
            ));
        }
        let r: SemanticRetentionAnchorRecord =
            unsafe { std::ptr::read_unaligned(rec_bytes.as_ptr().cast()) };
        if r.reserved != 0 {
            return Err(publication_input_error(
                "invalid reserved word in checkpoint retention anchor record",
            ));
        }
        if has_phase_start != 1 || phase_start_gen != r.phase_start_generation {
            return Err(publication_input_error(
                "checkpoint retention anchor phase_start_generation mismatch",
            ));
        }
        if r.abi == 1 {
            if !r.verify_sealed(original_instance)
                || r.anchor_model_generation > bank_model_generation
            {
                return Err(publication_input_error(
                    "checkpoint retention anchor failed SHA-256 seal or phase verification",
                ));
            }
        } else if r.abi == 0 {
            if lower.is_none()
                || r.anchor_correct != 0
                || r.anchor_denominator != 0
                || r.anchor_model_generation != 0
                || r.row_content_identity != [0; 4]
                || r.seal != [0; 4]
                || r.phase_instance != original_instance
                || r.phase_start_generation > bank_model_generation
            {
                return Err(publication_input_error(
                    "invalid unsealed checkpoint retention anchor record",
                ));
            }
        } else {
            return Err(publication_input_error(
                "unsupported checkpoint retention anchor ABI",
            ));
        }
        Some(r)
    } else {
        None
    };
    if lower.is_some() && rec.is_none() {
        return Err(publication_input_error(
            "enabled checkpoint retention anchor missing record payload",
        ));
    }
    if cur != trailer.len() {
        return Err(publication_input_error(
            "unexpected trailing bytes in v2 checkpoint metadata",
        ));
    }
    Ok((
        lower,
        (has_phase_start == 1).then_some(phase_start_gen),
        rec,
    ))
}

struct LearningPhaseRangeCopy {
    role: u64,
    index: u64,
    src_slot: u64,
    dst_slot: u64,
    offset_bytes: u64,
    length_bytes: u64,
}

struct LearningPhaseDirectoryPlan {
    dir0: Vec<PublicationRange>,
    dir1: Vec<PublicationRange>,
    copies: Vec<LearningPhaseRangeCopy>,
    copy_reset_target: Option<(usize, u64, usize)>,
}

fn learning_phase_stage0_targets(
    assignments: &[DirectFoldAssignment],
) -> std::collections::BTreeSet<(u64, u64)> {
    assignments
        .iter()
        .filter(|a| a.mode != 0 && a.mode != 2)
        .map(|a| (a.target_role, a.target_index))
        .collect()
}

fn learning_phase_source_uses_dst(
    mode: u64,
    source_role: u64,
    source_index: u64,
    stage0_targets: &std::collections::BTreeSet<(u64, u64)>,
) -> bool {
    mode == 2 && stage0_targets.contains(&(source_role, source_index))
}

fn learning_phase_op_and_generations(
    assignments: &[DirectFoldAssignment],
    current_model_gen: u64,
    current_neural_gen: u64,
    contract_model_gen: u64,
) -> Result<(u64, u64, u64), SemanticTransitionError> {
    if contract_model_gen == 0
        || current_model_gen < contract_model_gen
        || current_model_gen > u64::from(u32::MAX)
    {
        return Err(SemanticTransitionError::GenerationExhausted);
    }
    let absorbs_weights = assignments
        .iter()
        .any(|a| a.mode == 4 || (a.mode != 0 && (18..=20).contains(&a.target_role)));
    if absorbs_weights {
        let next_model_gen = current_model_gen
            .checked_add(1)
            .filter(|&g| g <= u64::from(u32::MAX))
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let next_neural_gen = current_neural_gen
            .checked_add(1)
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        Ok((7u64, next_model_gen, next_neural_gen))
    } else {
        Ok((5u64, current_model_gen, current_neural_gen))
    }
}

fn plan_learning_phase_directories(
    live_ranges: &[PublicationRange],
    bank_templates: &[Vec<PublicationRange>; 2],
    slot_generations: &[u64],
    dst_model_slot: u64,
    copy_reset_len: Option<u64>,
) -> Result<LearningPhaseDirectoryPlan, SemanticTransitionError> {
    if live_ranges.len() != bank_templates[0].len() || live_ranges.len() != bank_templates[1].len()
    {
        return Err(publication_input_error(
            "phase transition directory length differs from bank templates",
        ));
    }
    let dst_model_gen = *slot_generations
        .get(dst_model_slot as usize)
        .filter(|&&g| g != 0)
        .ok_or_else(|| publication_input_error("invalid candidate model slab storage slot"))?;
    let mut dir0 = Vec::with_capacity(live_ranges.len());
    let mut dir1 = Vec::with_capacity(live_ranges.len());
    let mut copies = Vec::new();
    let mut copy_reset_target = None;

    for (idx, live) in live_ranges.iter().enumerate() {
        let tpl0 = bank_templates[0][idx];
        let tpl1 = bank_templates[1][idx];
        if live.role != tpl0.role
            || live.index != tpl0.index
            || live.role != tpl1.role
            || live.index != tpl1.index
        {
            return Err(publication_input_error(
                "phase transition directory role order differs from bank templates",
            ));
        }
        if (18..=25).contains(&live.role) {
            let mut r = *live;
            r.storage_slot = dst_model_slot;
            r.generation = dst_model_gen;
            dir0.push(r);
            dir1.push(r);
        } else if publication_mutable_role(live.role) {
            if tpl0.storage_slot == tpl1.storage_slot {
                return Err(publication_input_error(
                    "mutable non-model publication role shares bank 0 and bank 1 storage slot",
                ));
            }
            let gen0 = *slot_generations
                .get(tpl0.storage_slot as usize)
                .filter(|&&g| g != 0)
                .ok_or_else(|| publication_input_error("invalid bank 0 template storage slot"))?;
            let gen1 = *slot_generations
                .get(tpl1.storage_slot as usize)
                .filter(|&&g| g != 0)
                .ok_or_else(|| publication_input_error("invalid bank 1 template storage slot"))?;
            let mut r0 = *live;
            r0.storage_slot = tpl0.storage_slot;
            r0.generation = gen0;
            let mut r1 = *live;
            r1.storage_slot = tpl1.storage_slot;
            r1.generation = gen1;
            if live.storage_slot != tpl0.storage_slot && live.length_bytes > 0 {
                copies.push(LearningPhaseRangeCopy {
                    role: live.role,
                    index: live.index,
                    src_slot: live.storage_slot,
                    dst_slot: tpl0.storage_slot,
                    offset_bytes: live.offset_bytes,
                    length_bytes: live.length_bytes,
                });
            }
            // `publication_initialize` runs `publication_validate_directory` on BOTH banks,
            // reading role 55 (`TensorLayoutTable`) from bank 1 as well as bank 0. Mirror the
            // live layout table into bank 1 whenever bank 1 does not already hold it.
            if live.role == SemanticStateRole::TensorLayout as u64
                && live.storage_slot != tpl1.storage_slot
                && live.length_bytes > 0
            {
                copies.push(LearningPhaseRangeCopy {
                    role: live.role,
                    index: live.index,
                    src_slot: live.storage_slot,
                    dst_slot: tpl1.storage_slot,
                    offset_bytes: live.offset_bytes,
                    length_bytes: live.length_bytes,
                });
            }
            dir0.push(r0);
            dir1.push(r1);
        } else {
            if tpl0.storage_slot != tpl1.storage_slot || live.storage_slot != tpl0.storage_slot {
                return Err(publication_input_error(
                    "shared or immutable publication role drifted from canonical slot",
                ));
            }
            let mut r = *live;
            if live.role == SemanticStateRole::LearningCopyReset as u64 {
                if let Some(new_len) = copy_reset_len {
                    copy_reset_target = Some((live.storage_slot as usize, live.offset_bytes, idx));
                    r.length_bytes = new_len;
                }
            }
            dir0.push(r);
            dir1.push(r);
        }
    }

    Ok(LearningPhaseDirectoryPlan {
        dir0,
        dir1,
        copies,
        copy_reset_target,
    })
}
