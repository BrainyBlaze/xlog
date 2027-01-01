//! Launcher for the native bounded exact-induction scoring kernel.
//!
//! Drives `kernels/ilp_exact.cu`'s `ilp_exact_score` kernel: scores all
//! `(topology, L, R)` triples for a single `induce_exact` call in one
//! launch and returns the positive/negative coverage count arrays to host.
//!
//! Design: `docs/plans/2026-04-17-m8-ilp-exact-kernel-design.md`.

use crate::memory::DeviceRead;
use std::ffi::c_void;
use std::sync::atomic::Ordering;

use crate::{IntoKernelParamStorage, KernelParamStorage, LaunchAsync, LaunchConfig};
use xlog_core::{resolve_bool, Result, ScalarType, XlogError};

use super::{ilp_exact_kernels, ILP_EXACT_MODULE};
use crate::memory::{CudaBuffer, TrackedCudaSlice};

const ILP_EXACT_BLOCK_SIZE: u32 = 256;
const ILP_EXACT_CHAIN_HT_SIZE: usize = 1024;
const ILP_EXACT_CHAIN_BLOOM_WORDS: usize = 512;
const ILP_EXACT_TOPK_FIELDS: usize = 9;
const ILP_SOFT_METRIC_FIELDS: usize = 3;
const ENV_ILP_EXACT_CHAIN_SMEM: &str = "XLOG_ILP_EXACT_CHAIN_SMEM";
const ENV_ILP_EXACT_CHAIN_SMEM_MIN_ROWS: &str = "XLOG_ILP_EXACT_CHAIN_SMEM_MIN_ROWS";
const DEFAULT_ILP_EXACT_CHAIN_SMEM_MIN_ROWS: u32 = 256;

/// Differentiable semantics used by `ilp_soft_score_f64` for combining
/// continuous fact probabilities across body conjunctions and witness disjunctions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IlpSoftSemantics {
    /// Product conjunction (`a * b`) and Noisy-OR disjunction (`1 - prod(1 - s_k)`).
    ProbabilisticNoisyOr,
    /// Gödel t-norm conjunction (`min(a, b)`) and max disjunction (`max_k s_k`).
    GodelMaxMin,
    /// Product conjunction (`a * b`) and bounded Boltzmann weighted-average
    /// disjunction (`sum(s_k * exp(beta * (s_k - m))) / sum(exp(beta * (s_k - m)))`).
    SmoothMaxProduct { beta: f64 },
}

impl IlpSoftSemantics {
    /// Validate hyperparameters (strictly finite positive `beta` for smooth-max).
    pub fn validate(self) -> Result<()> {
        if let Self::SmoothMaxProduct { beta } = self {
            if !beta.is_finite() || beta <= 0.0 {
                return Err(XlogError::Kernel(format!(
                    "ilp_soft_score_f64: SmoothMaxProduct beta must be finite and > 0, got {}",
                    beta
                )));
            }
        }
        Ok(())
    }

    /// Integer kernel tag matching `ILP_SOFT_SEMANTICS_*` in `kernels/ilp_exact.cu`.
    pub fn tag(self) -> u32 {
        match self {
            Self::ProbabilisticNoisyOr => 0,
            Self::GodelMaxMin => 1,
            Self::SmoothMaxProduct { .. } => 2,
        }
    }

    /// Temperature parameter passed to the kernel (`1.0` when unused).
    pub fn beta(self) -> f64 {
        match self {
            Self::SmoothMaxProduct { beta } => beta,
            Self::ProbabilisticNoisyOr | Self::GodelMaxMin => 1.0,
        }
    }
}

/// Output arrays from one batched `ilp_soft_score_f64` launch across all
/// `4 * C * C` candidate `(topology, L, R)` triples.
#[derive(Clone, Debug, PartialEq)]
pub struct IlpSoftScores {
    /// Expected positive coverage per slot (`slot = topology * C * C + L * C + R`).
    pub pos_soft_covered: Vec<f64>,
    /// Expected negative coverage per slot.
    pub neg_soft_covered: Vec<f64>,
    /// Mean smoothed binary cross-entropy loss across positive and negative queries per slot.
    pub mean_bce: Vec<f64>,
}

/// Device-resident request for [`CudaKernelProvider::ilp_soft_ensemble_vjp_device_f64`].
pub struct IlpSoftEnsembleVjpRequest<'a> {
    /// Candidate binary relations with schema `(U64, U64, F64)` (`arg0, arg1, prob`).
    pub candidate_buffers: &'a [&'a CudaBuffer],
    /// Query pairs with schema `(U64, U64)` (`arg0, arg1`) and populated `cached_row_count()`.
    pub queries: &'a CudaBuffer,
    /// Upstream loss cotangents `∂L / ∂pred[q]` on device (`len == num_queries`).
    pub upstream_grad_pred: &'a TrackedCudaSlice<f64>,
    /// Rule topology tags (`0=Chain, 1=Star, 2=Fanout, 3=Fanin, 4=DiagProj`), length `M`.
    pub rule_topologies: &'a [u32],
    /// Left relation index per rule (`< candidate_buffers.len()`), length `M`.
    pub rule_left_idx: &'a [u32],
    /// Right relation index per rule (`< candidate_buffers.len()`), length `M`.
    pub rule_right_idx: &'a [u32],
    /// Rule logits `z` on device (`len == M`).
    pub rule_logits: &'a TrackedCudaSlice<f64>,
    /// Differentiable conjunction/disjunction semantics.
    pub semantics: IlpSoftSemantics,
    /// Non-negative L1 penalty added to `grad_rule_weights` before the sigmoid Jacobian.
    pub l1_penalty: f64,
}

/// Device-resident outputs from [`CudaKernelProvider::ilp_soft_ensemble_vjp_device_f64`].
///
/// Zero device-to-host transfers are performed during execution. Callers can
/// consume all output tensors directly on GPU or slice `grad_fact_probs` per
/// relation using `relation_offsets[r]..relation_offsets[r + 1]`.
pub struct IlpSoftEnsembleVjpDevice {
    /// Per-query ensemble predictions (`len == num_queries`).
    pub predictions: TrackedCudaSlice<f64>,
    /// Sigmoid rule weights `sigmoid(rule_logits)` (`len == num_rules`).
    pub rule_weights: TrackedCudaSlice<f64>,
    /// Reverse-mode gradient `∂L / ∂w_r + l1_penalty` (`len == num_rules`).
    pub grad_rule_weights: TrackedCudaSlice<f64>,
    /// Reverse-mode gradient `∂L / ∂z_r` (`len == num_rules`).
    pub grad_rule_logits: TrackedCudaSlice<f64>,
    /// Packed reverse-mode gradients `∂L / ∂p_fact` (`len == total_facts`).
    pub grad_fact_probs: TrackedCudaSlice<f64>,
    /// Exclusive prefix offsets into `grad_fact_probs` per input relation (`len == C + 1`).
    pub relation_offsets: Vec<u32>,
}

/// Device-resident request for [`CudaKernelProvider::ilp_soft_ensemble_fit_device_f64`].
pub struct IlpSoftEnsembleFitRequest<'a> {
    /// Candidate binary relations with schema `(U64, U64, F64)` (`arg0, arg1, prob`).
    pub candidate_buffers: &'a [&'a CudaBuffer],
    /// Query pairs with schema `(U64, U64)` (`arg0, arg1`) and populated `cached_row_count()`.
    pub queries: &'a CudaBuffer,
    /// Target query labels in `[0.0, 1.0]` on device (`len == num_queries`).
    pub query_labels: &'a TrackedCudaSlice<f64>,
    /// Rule topology tags (`0=Chain, 1=Star, 2=Fanout, 3=Fanin, 4=DiagProj`), length `M`.
    pub rule_topologies: &'a [u32],
    /// Left relation index per rule (`< candidate_buffers.len()`), length `M`.
    pub rule_left_idx: &'a [u32],
    /// Right relation index per rule (`< candidate_buffers.len()`), length `M`.
    pub rule_right_idx: &'a [u32],
    /// Initial rule logits `z_0` on device (`len == M`); never mutated in place.
    pub initial_rule_logits: &'a TrackedCudaSlice<f64>,
    /// Differentiable conjunction/disjunction semantics.
    pub semantics: IlpSoftSemantics,
    /// Adam learning rate (must be finite and `> 0.0`).
    pub learning_rate: f64,
    /// Number of Adam optimization steps executed on GPU.
    pub steps: usize,
    /// Non-negative L1 sparsity penalty on rule weights `sigmoid(rule_logits)`.
    pub l1_penalty: f64,
}

/// Device-resident outputs from [`CudaKernelProvider::ilp_soft_ensemble_fit_device_f64`].
///
/// Zero device-to-host transfers are performed during training.
pub struct IlpSoftEnsembleFitDevice {
    /// Learned rule logits on device (`len == num_rules`).
    pub rule_logits: TrackedCudaSlice<f64>,
    /// Final rule weights `sigmoid(rule_logits)` on device (`len == num_rules`).
    pub rule_weights: TrackedCudaSlice<f64>,
    /// Scalar initial objective `bce_loss + l1_loss` on device (`len == 1`).
    pub initial_loss: TrackedCudaSlice<f64>,
    /// Scalar final objective `bce_loss + l1_loss` on device (`len == 1`).
    pub final_loss: TrackedCudaSlice<f64>,
}

#[repr(C)]
struct IlpSoftAdamKernelParams {
    learning_rate: f64,
    l1_penalty: f64,
    beta1: f64,
    beta2: f64,
    adam_eps: f64,
    b1_corr: f64,
    b2_corr: f64,
    num_rules: u32,
    mode: u32,
}

const _: () = assert!(std::mem::size_of::<IlpSoftAdamKernelParams>() == 64);

const ILP_SOFT_BCE_FLAG_COMPUTE_GRAD: u32 = 1;
const ILP_SOFT_BCE_FLAG_ACCUMULATE_LOSS: u32 = 2;

#[repr(C)]
struct IlpSoftEnsembleKernelParams {
    cand_arg0: u64,
    cand_arg1: u64,
    cand_probs: u64,
    cand_offsets: u64,
    rule_topologies: u64,
    rule_left_idx: u64,
    rule_right_idx: u64,
    query_arg0: u64,
    query_arg1: u64,
    beta: f64,
    num_rules: u32,
    num_queries: u32,
    semantics: u32,
    _pad0: u32,
}

const _: () = assert!(std::mem::size_of::<IlpSoftEnsembleKernelParams>() == 96);

struct PackedSoftCandidateRelations {
    cand_arg0_buf: TrackedCudaSlice<u8>,
    cand_arg1_buf: TrackedCudaSlice<u8>,
    cand_probs_buf: TrackedCudaSlice<u8>,
    cand_offsets_buf: TrackedCudaSlice<u32>,
    cand_offsets_host: Vec<u32>,
    total_rows: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IlpExactTopkCandidate {
    pub topology_idx: u32,
    pub left_idx: u32,
    pub right_idx: u32,
    pub positives_covered: u32,
    pub negatives_covered: u32,
    pub local_rank: u32,
    pub next_positives_covered: u32,
    pub next_negatives_covered: u32,
    pub tie_class_size: u32,
}

struct IlpExactDeviceScores {
    candidate_count: usize,
    #[cfg(test)]
    slot_count: usize,
    pos_covered: TrackedCudaSlice<u32>,
    neg_covered: TrackedCudaSlice<u32>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ExactPairLayout {
    U64,
    U32,
    Symbol,
}

impl ExactPairLayout {
    fn elem_size(self) -> usize {
        match self {
            Self::U64 => std::mem::size_of::<u64>(),
            Self::U32 | Self::Symbol => std::mem::size_of::<u32>(),
        }
    }
}

fn ilp_exact_chain_smem_enabled() -> Result<bool> {
    resolve_bool(None, ENV_ILP_EXACT_CHAIN_SMEM, true)
}

fn chain_smem_shared_bytes(layout: ExactPairLayout) -> u32 {
    let bytes = (ILP_EXACT_CHAIN_HT_SIZE * layout.elem_size())
        + (2usize * ILP_EXACT_CHAIN_BLOOM_WORDS * std::mem::size_of::<u32>());
    u32::try_from(bytes).expect("chain smem byte count fits in u32")
}

fn ilp_exact_chain_smem_min_rows() -> u32 {
    std::env::var(ENV_ILP_EXACT_CHAIN_SMEM_MIN_ROWS)
        .ok()
        .and_then(|value| value.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_ILP_EXACT_CHAIN_SMEM_MIN_ROWS)
}

impl super::CudaKernelProvider {
    /// Test-only full-score export for validating the scoring kernels.
    ///
    /// Returns `(pos_covered, neg_covered)`, each of length `4 * C * C`
    /// where `C = candidate_buffers.len()`. Slot ordering:
    /// `slot = topology * (C * C) + L * C + R`, with topology indices
    /// `chain=0, star=1, fanout=2, fanin=3`.
    ///
    /// Host-side contract:
    ///   * All buffers must be arity 2 with one matching pair type: `U64`,
    ///     `U32`, or `Symbol`.
    ///   * `cached_row_count()` must be populated on every buffer (DLPack
    ///     ingest and `create_empty_buffer` both guarantee this).
    ///   * `negatives` is always a valid buffer — the caller constructs
    ///     an empty pair buffer matching the positive pair type when there are
    ///     no negatives.
    ///
    /// D2H budget: **2** counter-tracked transfers (one per count array).
    /// Setup H2D / D2D copies are not D2H-counted.
    #[cfg(test)]
    fn ilp_exact_score(
        &self,
        candidate_buffers: &[&CudaBuffer],
        positives: &CudaBuffer,
        negatives: &CudaBuffer,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let scores = self.ilp_exact_score_device(candidate_buffers, positives, negatives)?;
        let device = self.device.inner();
        self.device.synchronize()?;

        let mut pos_covered = vec![0u32; scores.slot_count];
        self.d2h_transfer_count.fetch_add(1, Ordering::Relaxed);
        device
            .dtoh_sync_copy_into(&scores.pos_covered, &mut pos_covered)
            .map_err(|e| XlogError::Kernel(format!("ilp_exact_score: dtoh pos_covered: {}", e)))?;

        let mut neg_covered = vec![0u32; scores.slot_count];
        self.d2h_transfer_count.fetch_add(1, Ordering::Relaxed);
        device
            .dtoh_sync_copy_into(&scores.neg_covered, &mut neg_covered)
            .map_err(|e| XlogError::Kernel(format!("ilp_exact_score: dtoh neg_covered: {}", e)))?;

        Ok((pos_covered, neg_covered))
    }

    /// Score on GPU, reduce per-topology top-K on GPU, and transfer only the
    /// compact selected rows back to host.
    pub fn ilp_exact_score_topk(
        &self,
        candidate_buffers: &[&CudaBuffer],
        positives: &CudaBuffer,
        negatives: &CudaBuffer,
        k_per_topology: u32,
    ) -> Result<Vec<IlpExactTopkCandidate>> {
        if k_per_topology == 0 {
            return Ok(Vec::new());
        }

        let scores = self.ilp_exact_score_device(candidate_buffers, positives, negatives)?;
        let out_rows = 4usize
            .checked_mul(k_per_topology as usize)
            .ok_or_else(|| XlogError::Kernel("ilp_exact_score_topk: output row overflow".into()))?;
        let out_words = out_rows.checked_mul(ILP_EXACT_TOPK_FIELDS).ok_or_else(|| {
            XlogError::Kernel("ilp_exact_score_topk: output word overflow".into())
        })?;
        let mut selected_buf = self.memory.alloc::<u32>(out_words)?;
        let device = self.device.inner();
        let func = device
            .get_func(ILP_EXACT_MODULE, ilp_exact_kernels::ILP_EXACT_SELECT_TOPK)
            .ok_or_else(|| {
                XlogError::Kernel(format!(
                    "{} kernel not loaded",
                    ilp_exact_kernels::ILP_EXACT_SELECT_TOPK
                ))
            })?;

        unsafe {
            func.clone().launch(
                LaunchConfig {
                    grid_dim: (4, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    &scores.pos_covered,
                    &scores.neg_covered,
                    scores.candidate_count as u32,
                    k_per_topology,
                    &mut selected_buf,
                ),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("ilp_exact_select_topk launch: {}", e)))?;

        self.device.synchronize()?;
        let mut words = vec![0u32; out_words];
        self.d2h_transfer_count.fetch_add(1, Ordering::Relaxed);
        device
            .dtoh_sync_copy_into(&selected_buf, &mut words)
            .map_err(|e| {
                XlogError::Kernel(format!("ilp_exact_score_topk: dtoh selected: {}", e))
            })?;

        let mut selected = Vec::new();
        for chunk in words.as_chunks::<ILP_EXACT_TOPK_FIELDS>().0 {
            if chunk[3] == 0 {
                continue;
            }
            selected.push(IlpExactTopkCandidate {
                topology_idx: chunk[0],
                left_idx: chunk[1],
                right_idx: chunk[2],
                positives_covered: chunk[3],
                negatives_covered: chunk[4],
                local_rank: chunk[5],
                next_positives_covered: chunk[6],
                next_negatives_covered: chunk[7],
                tie_class_size: chunk[8],
            });
        }
        Ok(selected)
    }

    fn ilp_exact_score_device(
        &self,
        candidate_buffers: &[&CudaBuffer],
        positives: &CudaBuffer,
        negatives: &CudaBuffer,
    ) -> Result<IlpExactDeviceScores> {
        let c = candidate_buffers.len();
        if c == 0 {
            return Err(XlogError::Kernel(
                "ilp_exact_score: candidate list is empty (filter at the engine)".to_string(),
            ));
        }
        let c_u32 = u32::try_from(c).map_err(|_| {
            XlogError::Kernel(format!(
                "ilp_exact_score: candidate count {} exceeds u32::MAX",
                c
            ))
        })?;

        // ── Validate shapes and gather host-side row counts ────────────────
        let layout = validate_exact_pair_buffer(positives, "positives")?;
        require_exact_pair_layout(negatives, "negatives", layout)?;
        let pos_rows = cached_rows(positives, "positives")?;
        let neg_rows = cached_rows(negatives, "negatives")?;

        let mut cand_rows: Vec<u32> = Vec::with_capacity(c);
        for (i, buf) in candidate_buffers.iter().enumerate() {
            let label = format!("candidate[{}]", i);
            require_exact_pair_layout(buf, &label, layout)?;
            cand_rows.push(cached_rows(buf, &label)?);
        }

        // ── Exclusive prefix sum of row counts (cand_offsets, length C+1) ─
        let mut cand_offsets_host: Vec<u32> = Vec::with_capacity(c + 1);
        let mut running: u32 = 0;
        cand_offsets_host.push(0);
        for &r in &cand_rows {
            running = running.checked_add(r).ok_or_else(|| {
                XlogError::Kernel("ilp_exact_score: candidate row count overflow u32".to_string())
            })?;
            cand_offsets_host.push(running);
        }
        let total_rows = running as usize;
        let elem_size = layout.elem_size();
        let total_bytes = total_rows * elem_size;

        let device = self.device.inner();

        // ── Concatenate candidate columns via D2D copies ──────────────────
        // Setup-phase D→D; neither counted by the D2H gate nor by the
        // transfer tracker as a host-to-device round trip.
        let mut cand_arg0_buf = self.memory.alloc::<u8>(total_bytes)?;
        let mut cand_arg1_buf = self.memory.alloc::<u8>(total_bytes)?;
        if total_bytes > 0 {
            let mut byte_offset: usize = 0;
            for (i, buf) in candidate_buffers.iter().enumerate() {
                let rows = cand_rows[i] as usize;
                if rows == 0 {
                    continue;
                }
                let bytes = rows * elem_size;

                let src0 = buf.column(0).ok_or_else(|| {
                    XlogError::Kernel(format!("candidate[{}] missing column 0", i))
                })?;
                let src1 = buf.column(1).ok_or_else(|| {
                    XlogError::Kernel(format!("candidate[{}] missing column 1", i))
                })?;
                let src_view0 = self.column_bytes_view(src0, bytes)?;
                let src_view1 = self.column_bytes_view(src1, bytes)?;
                let mut dst0 = cand_arg0_buf.slice_mut(byte_offset..byte_offset + bytes);
                let mut dst1 = cand_arg1_buf.slice_mut(byte_offset..byte_offset + bytes);
                device.dtod_copy(&src_view0, &mut dst0).map_err(|e| {
                    XlogError::Kernel(format!(
                        "ilp_exact_score: d2d concat arg0 (candidate {}): {}",
                        i, e
                    ))
                })?;
                device.dtod_copy(&src_view1, &mut dst1).map_err(|e| {
                    XlogError::Kernel(format!(
                        "ilp_exact_score: d2d concat arg1 (candidate {}): {}",
                        i, e
                    ))
                })?;
                byte_offset += bytes;
            }
        }

        // ── Upload cand_offsets (H→D, not D2H-counted) ────────────────────
        let mut cand_offsets_buf = self.memory.alloc::<u32>(c + 1)?;
        self.htod_sync_copy_into_tracked(&cand_offsets_host, &mut cand_offsets_buf)
            .map_err(|e| XlogError::Kernel(format!("ilp_exact_score: h2d cand_offsets: {}", e)))?;

        // ── Alloc output count arrays ─────────────────────────────────────
        let n_slots = 4usize
            .checked_mul(c)
            .and_then(|v| v.checked_mul(c))
            .ok_or_else(|| {
                XlogError::Kernel("ilp_exact_score: n_slots = 4 * C * C overflow".to_string())
            })?;
        let mut pos_covered_buf = self.memory.alloc::<u32>(n_slots)?;
        let mut neg_covered_buf = self.memory.alloc::<u32>(n_slots)?;
        // Kernel writes every slot exactly once — no zero-init required.

        let pos_col0 = positives
            .column(0)
            .ok_or_else(|| XlogError::Kernel("positives: missing column 0".to_string()))?;
        let pos_col1 = positives
            .column(1)
            .ok_or_else(|| XlogError::Kernel("positives: missing column 1".to_string()))?;
        let neg_col0 = negatives
            .column(0)
            .ok_or_else(|| XlogError::Kernel("negatives: missing column 0".to_string()))?;
        let neg_col1 = negatives
            .column(1)
            .ok_or_else(|| XlogError::Kernel("negatives: missing column 1".to_string()))?;

        // ── Launch ────────────────────────────────────────────────────────
        let max_candidate_rows = cand_rows.iter().copied().max().unwrap_or(0);
        let chain_smem_enabled = ilp_exact_chain_smem_enabled()?
            && max_candidate_rows >= ilp_exact_chain_smem_min_rows();
        let shared_mem_bytes = if chain_smem_enabled {
            chain_smem_shared_bytes(layout)
        } else {
            0
        };
        match layout {
            ExactPairLayout::U64 => {
                let cand_arg0_view = unsafe { cand_arg0_buf.device_view().cast::<u64>() }
                    .and_then(|view| view.try_slice(..total_rows))
                    .ok_or_else(|| XlogError::Kernel("device scalar view is invalid".into()))?;
                let cand_arg1_view = unsafe { cand_arg1_buf.device_view().cast::<u64>() }
                    .and_then(|view| view.try_slice(..total_rows))
                    .ok_or_else(|| XlogError::Kernel("device scalar view is invalid".into()))?;
                let pos_arg0_view = self.column_as_u64_view(pos_col0, pos_rows as usize)?;
                let pos_arg1_view = self.column_as_u64_view(pos_col1, pos_rows as usize)?;
                let neg_arg0_view = self.column_as_u64_view(neg_col0, neg_rows as usize)?;
                let neg_arg1_view = self.column_as_u64_view(neg_col1, neg_rows as usize)?;
                let kernel_name = if chain_smem_enabled {
                    ilp_exact_kernels::ILP_EXACT_SCORE_CHAIN_SMEM
                } else {
                    ilp_exact_kernels::ILP_EXACT_SCORE
                };
                let func = device
                    .get_func(ILP_EXACT_MODULE, kernel_name)
                    .ok_or_else(|| {
                        XlogError::Kernel(format!("{} kernel not loaded", kernel_name))
                    })?;
                unsafe {
                    func.clone().launch(
                        LaunchConfig {
                            grid_dim: (c_u32, c_u32, 4),
                            block_dim: (ILP_EXACT_BLOCK_SIZE, 1, 1),
                            shared_mem_bytes,
                        },
                        (
                            &cand_arg0_view,
                            &cand_arg1_view,
                            &cand_offsets_buf,
                            c_u32,
                            &pos_arg0_view,
                            &pos_arg1_view,
                            pos_rows,
                            &neg_arg0_view,
                            &neg_arg1_view,
                            neg_rows,
                            &mut pos_covered_buf,
                            &mut neg_covered_buf,
                        ),
                    )
                }
                .map_err(|e| XlogError::Kernel(format!("ilp_exact_score launch: {}", e)))?;
            }
            ExactPairLayout::U32 | ExactPairLayout::Symbol => {
                let cand_arg0_view = unsafe { cand_arg0_buf.device_view().cast::<u32>() }
                    .and_then(|view| view.try_slice(..total_rows))
                    .ok_or_else(|| XlogError::Kernel("device scalar view is invalid".into()))?;
                let cand_arg1_view = unsafe { cand_arg1_buf.device_view().cast::<u32>() }
                    .and_then(|view| view.try_slice(..total_rows))
                    .ok_or_else(|| XlogError::Kernel("device scalar view is invalid".into()))?;
                let pos_arg0_view = self.column_as_u32_view(pos_col0, pos_rows as usize)?;
                let pos_arg1_view = self.column_as_u32_view(pos_col1, pos_rows as usize)?;
                let neg_arg0_view = self.column_as_u32_view(neg_col0, neg_rows as usize)?;
                let neg_arg1_view = self.column_as_u32_view(neg_col1, neg_rows as usize)?;
                let kernel_name = if chain_smem_enabled {
                    ilp_exact_kernels::ILP_EXACT_SCORE_CHAIN_SMEM_U32
                } else {
                    ilp_exact_kernels::ILP_EXACT_SCORE_U32
                };
                let func = device
                    .get_func(ILP_EXACT_MODULE, kernel_name)
                    .ok_or_else(|| {
                        XlogError::Kernel(format!("{} kernel not loaded", kernel_name))
                    })?;
                unsafe {
                    func.clone().launch(
                        LaunchConfig {
                            grid_dim: (c_u32, c_u32, 4),
                            block_dim: (ILP_EXACT_BLOCK_SIZE, 1, 1),
                            shared_mem_bytes,
                        },
                        (
                            &cand_arg0_view,
                            &cand_arg1_view,
                            &cand_offsets_buf,
                            c_u32,
                            &pos_arg0_view,
                            &pos_arg1_view,
                            pos_rows,
                            &neg_arg0_view,
                            &neg_arg1_view,
                            neg_rows,
                            &mut pos_covered_buf,
                            &mut neg_covered_buf,
                        ),
                    )
                }
                .map_err(|e| XlogError::Kernel(format!("ilp_exact_score_u32 launch: {}", e)))?;
            }
        }

        Ok(IlpExactDeviceScores {
            candidate_count: c,
            #[cfg(test)]
            slot_count: n_slots,
            pos_covered: pos_covered_buf,
            neg_covered: neg_covered_buf,
        })
    }

    fn pack_soft_candidate_relations(
        &self,
        candidate_buffers: &[&CudaBuffer],
        op_name: &str,
    ) -> Result<PackedSoftCandidateRelations> {
        let c = candidate_buffers.len();
        let mut cand_rows: Vec<u32> = Vec::with_capacity(c);
        for (i, buf) in candidate_buffers.iter().enumerate() {
            let label = format!("candidate[{i}]");
            validate_soft_weighted_pair_buffer(buf, &label, op_name)?;
            cand_rows.push(cached_rows(buf, &label)?);
        }

        let mut cand_offsets_host: Vec<u32> = Vec::with_capacity(c + 1);
        let mut running: u32 = 0;
        cand_offsets_host.push(0);
        for &r in &cand_rows {
            running = running.checked_add(r).ok_or_else(|| {
                XlogError::Kernel(format!("{op_name}: candidate row count overflow u32"))
            })?;
            cand_offsets_host.push(running);
        }
        let total_rows = running as usize;
        let total_u64_bytes = total_rows
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or_else(|| {
                XlogError::Kernel(format!("{op_name}: candidate byte count overflow"))
            })?;
        let total_f64_bytes = total_rows
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| {
                XlogError::Kernel(format!("{op_name}: candidate prob byte count overflow"))
            })?;

        let device = self.device.inner();
        let mut cand_arg0_buf = self.memory.alloc::<u8>(total_u64_bytes)?;
        let mut cand_arg1_buf = self.memory.alloc::<u8>(total_u64_bytes)?;
        let mut cand_probs_buf = self.memory.alloc::<u8>(total_f64_bytes)?;
        if total_rows > 0 {
            let mut u64_byte_offset = 0usize;
            let mut f64_byte_offset = 0usize;
            for (i, buf) in candidate_buffers.iter().enumerate() {
                let rows = cand_rows[i] as usize;
                if rows == 0 {
                    continue;
                }
                let u64_bytes = rows * std::mem::size_of::<u64>();
                let f64_bytes = rows * std::mem::size_of::<f64>();
                let src0 = buf
                    .column(0)
                    .ok_or_else(|| XlogError::Kernel(format!("candidate[{i}] missing column 0")))?;
                let src1 = buf
                    .column(1)
                    .ok_or_else(|| XlogError::Kernel(format!("candidate[{i}] missing column 1")))?;
                let src2 = buf
                    .column(2)
                    .ok_or_else(|| XlogError::Kernel(format!("candidate[{i}] missing column 2")))?;
                let src_view0 = self.column_bytes_view(src0, u64_bytes)?;
                let src_view1 = self.column_bytes_view(src1, u64_bytes)?;
                let src_view2 = self.column_bytes_view(src2, f64_bytes)?;
                let mut dst0 =
                    cand_arg0_buf.slice_mut(u64_byte_offset..u64_byte_offset + u64_bytes);
                let mut dst1 =
                    cand_arg1_buf.slice_mut(u64_byte_offset..u64_byte_offset + u64_bytes);
                let mut dst2 =
                    cand_probs_buf.slice_mut(f64_byte_offset..f64_byte_offset + f64_bytes);
                device.dtod_copy(&src_view0, &mut dst0).map_err(|e| {
                    XlogError::Kernel(format!("{op_name}: d2d concat arg0 (candidate {i}): {e}"))
                })?;
                device.dtod_copy(&src_view1, &mut dst1).map_err(|e| {
                    XlogError::Kernel(format!("{op_name}: d2d concat arg1 (candidate {i}): {e}"))
                })?;
                device.dtod_copy(&src_view2, &mut dst2).map_err(|e| {
                    XlogError::Kernel(format!("{op_name}: d2d concat prob (candidate {i}): {e}"))
                })?;
                u64_byte_offset += u64_bytes;
                f64_byte_offset += f64_bytes;
            }
        }

        let mut cand_offsets_buf = self.memory.alloc::<u32>(c + 1)?;
        self.htod_sync_copy_into_tracked(&cand_offsets_host, &mut cand_offsets_buf)
            .map_err(|e| XlogError::Kernel(format!("{op_name}: h2d offsets: {e}")))?;

        Ok(PackedSoftCandidateRelations {
            cand_arg0_buf,
            cand_arg1_buf,
            cand_probs_buf,
            cand_offsets_buf,
            cand_offsets_host,
            total_rows,
        })
    }

    /// Score all `4 * C * C` `(topology, L, R)` candidate rules over continuous
    /// probabilistic binary relations on GPU in a single batched launch.
    ///
    /// Contract:
    /// * Each candidate buffer has arity 3 with column types `(U64, U64, F64)`
    ///   (`arg0`, `arg1`, fact probability in `[0, 1]`) and populated `cached_row_count()`.
    /// * `positives` and `negatives` have arity 2 with column types `(U64, U64)`
    ///   and populated `cached_row_count()`.
    /// * Transfers all `3 * 4 * C * C` metrics back in a single D2H copy.
    pub fn ilp_soft_score_f64(
        &self,
        candidate_buffers: &[&CudaBuffer],
        positives: &CudaBuffer,
        negatives: &CudaBuffer,
        semantics: IlpSoftSemantics,
    ) -> Result<IlpSoftScores> {
        semantics.validate()?;
        let c = candidate_buffers.len();
        if c == 0 {
            return Err(XlogError::Kernel(
                "ilp_soft_score_f64: candidate list is empty".to_string(),
            ));
        }
        let c_u32 = u32::try_from(c).map_err(|_| {
            XlogError::Kernel(format!(
                "ilp_soft_score_f64: candidate count {} exceeds u32::MAX",
                c
            ))
        })?;

        require_exact_pair_layout(positives, "positives", ExactPairLayout::U64)?;
        require_exact_pair_layout(negatives, "negatives", ExactPairLayout::U64)?;
        let pos_rows = cached_rows(positives, "positives")?;
        let neg_rows = cached_rows(negatives, "negatives")?;

        let packed = self.pack_soft_candidate_relations(candidate_buffers, "ilp_soft_score_f64")?;
        let device = self.device.inner();

        let n_slots = 4usize
            .checked_mul(c)
            .and_then(|v| v.checked_mul(c))
            .ok_or_else(|| XlogError::Kernel("ilp_soft_score_f64: slot overflow".into()))?;
        let out_len = n_slots.checked_mul(ILP_SOFT_METRIC_FIELDS).ok_or_else(|| {
            XlogError::Kernel("ilp_soft_score_f64: output length overflow".into())
        })?;
        let mut out_metrics_buf = self.memory.alloc::<f64>(out_len)?;

        let cand_arg0_view = unsafe { packed.cand_arg0_buf.device_view().cast::<u64>() }
            .and_then(|view| view.try_slice(..packed.total_rows))
            .ok_or_else(|| {
                XlogError::Kernel("ilp_soft_score_f64: invalid cand_arg0 view".into())
            })?;
        let cand_arg1_view = unsafe { packed.cand_arg1_buf.device_view().cast::<u64>() }
            .and_then(|view| view.try_slice(..packed.total_rows))
            .ok_or_else(|| {
                XlogError::Kernel("ilp_soft_score_f64: invalid cand_arg1 view".into())
            })?;
        let cand_probs_view = unsafe { packed.cand_probs_buf.device_view().cast::<f64>() }
            .and_then(|view| view.try_slice(..packed.total_rows))
            .ok_or_else(|| {
                XlogError::Kernel("ilp_soft_score_f64: invalid cand_probs view".into())
            })?;

        let pos_col0 = positives
            .column(0)
            .ok_or_else(|| XlogError::Kernel("positives: missing column 0".to_string()))?;
        let pos_col1 = positives
            .column(1)
            .ok_or_else(|| XlogError::Kernel("positives: missing column 1".to_string()))?;
        let neg_col0 = negatives
            .column(0)
            .ok_or_else(|| XlogError::Kernel("negatives: missing column 0".to_string()))?;
        let neg_col1 = negatives
            .column(1)
            .ok_or_else(|| XlogError::Kernel("negatives: missing column 1".to_string()))?;

        let pos_arg0_view = self.column_as_u64_view(pos_col0, pos_rows as usize)?;
        let pos_arg1_view = self.column_as_u64_view(pos_col1, pos_rows as usize)?;
        let neg_arg0_view = self.column_as_u64_view(neg_col0, neg_rows as usize)?;
        let neg_arg1_view = self.column_as_u64_view(neg_col1, neg_rows as usize)?;

        let func = device
            .get_func(ILP_EXACT_MODULE, ilp_exact_kernels::ILP_SOFT_SCORE_F64)
            .ok_or_else(|| {
                XlogError::Kernel(format!(
                    "{} kernel not loaded",
                    ilp_exact_kernels::ILP_SOFT_SCORE_F64
                ))
            })?;

        let semantics_tag = semantics.tag();
        let beta = semantics.beta();

        let p0 = (&cand_arg0_view).into_kernel_param_storage();
        let p1 = (&cand_arg1_view).into_kernel_param_storage();
        let p2 = (&cand_probs_view).into_kernel_param_storage();
        let p3 = (&packed.cand_offsets_buf).into_kernel_param_storage();
        let p4 = c_u32.into_kernel_param_storage();
        let p5 = (&pos_arg0_view).into_kernel_param_storage();
        let p6 = (&pos_arg1_view).into_kernel_param_storage();
        let p7 = pos_rows.into_kernel_param_storage();
        let p8 = (&neg_arg0_view).into_kernel_param_storage();
        let p9 = (&neg_arg1_view).into_kernel_param_storage();
        let p10 = neg_rows.into_kernel_param_storage();
        let p11 = semantics_tag.into_kernel_param_storage();
        let p12 = beta.into_kernel_param_storage();
        let p13 = (&mut out_metrics_buf).into_kernel_param_storage();

        let mut params: Vec<*mut c_void> = vec![
            p0.as_kernel_param(),
            p1.as_kernel_param(),
            p2.as_kernel_param(),
            p3.as_kernel_param(),
            p4.as_kernel_param(),
            p5.as_kernel_param(),
            p6.as_kernel_param(),
            p7.as_kernel_param(),
            p8.as_kernel_param(),
            p9.as_kernel_param(),
            p10.as_kernel_param(),
            p11.as_kernel_param(),
            p12.as_kernel_param(),
            p13.as_kernel_param(),
        ];

        unsafe {
            func.clone().launch(
                LaunchConfig {
                    grid_dim: (c_u32, c_u32, 4),
                    block_dim: (ILP_EXACT_BLOCK_SIZE, 1, 1),
                    shared_mem_bytes: 0,
                },
                &mut params,
            )
        }
        .map_err(|e| XlogError::Kernel(format!("ilp_soft_score_f64 launch: {}", e)))?;

        self.device.synchronize()?;
        let mut flat = vec![0.0f64; out_len];
        self.d2h_transfer_count.fetch_add(1, Ordering::Relaxed);
        device
            .dtoh_sync_copy_into(&out_metrics_buf, &mut flat)
            .map_err(|e| XlogError::Kernel(format!("ilp_soft_score_f64: dtoh metrics: {}", e)))?;

        let mut pos_soft_covered = Vec::with_capacity(n_slots);
        let mut neg_soft_covered = Vec::with_capacity(n_slots);
        let mut mean_bce = Vec::with_capacity(n_slots);
        for chunk in flat.chunks_exact(ILP_SOFT_METRIC_FIELDS) {
            pos_soft_covered.push(chunk[0]);
            neg_soft_covered.push(chunk[1]);
            mean_bce.push(chunk[2]);
        }

        Ok(IlpSoftScores {
            pos_soft_covered,
            neg_soft_covered,
            mean_bce,
        })
    }

    /// Evaluate a differentiable soft-rule ensemble across a query batch and
    /// compute exact reverse-mode VJP gradients with respect to rule weights,
    /// rule logits, and every input fact probability entirely on GPU with zero
    /// device-to-host transfers.
    pub fn ilp_soft_ensemble_vjp_device_f64(
        &self,
        request: &IlpSoftEnsembleVjpRequest<'_>,
    ) -> Result<IlpSoftEnsembleVjpDevice> {
        let op = "ilp_soft_ensemble_vjp_device_f64";
        let (num_queries, num_rules) = validate_soft_ensemble_vjp_request(request, op)?;
        let packed = self.pack_soft_candidate_relations(request.candidate_buffers, op)?;
        let device = self.device.inner();

        let mut predictions = self.memory.alloc::<f64>(num_queries as usize)?;
        let mut rule_weights = self.memory.alloc::<f64>(num_rules as usize)?;
        let mut grad_rule_weights = self.memory.alloc::<f64>(num_rules as usize)?;
        let mut grad_rule_logits = self.memory.alloc::<f64>(num_rules as usize)?;
        let mut grad_fact_probs = self.memory.alloc::<f64>(packed.total_rows)?;

        if num_rules > 0 {
            device
                .memset_zeros(&mut grad_rule_weights)
                .map_err(|e| XlogError::Kernel(format!("{op}: memset grad_rule_weights: {e}")))?;
        }
        if packed.total_rows > 0 {
            device
                .memset_zeros(&mut grad_fact_probs)
                .map_err(|e| XlogError::Kernel(format!("{op}: memset grad_fact_probs: {e}")))?;
        }

        if num_queries > 0 && num_rules > 0 {
            self.launch_soft_ensemble_vjp_stages(
                request,
                &packed,
                num_queries,
                num_rules,
                &mut predictions,
                &mut grad_rule_weights,
                &mut grad_fact_probs,
            )?;
        } else if num_queries > 0 {
            device
                .memset_zeros(&mut predictions)
                .map_err(|e| XlogError::Kernel(format!("{op}: memset predictions: {e}")))?;
        }

        if num_rules > 0 {
            self.launch_soft_ensemble_finalize_rule_grads(
                request.rule_logits,
                num_rules,
                request.l1_penalty,
                &mut rule_weights,
                &mut grad_rule_weights,
                &mut grad_rule_logits,
            )?;
        }

        Ok(IlpSoftEnsembleVjpDevice {
            predictions,
            rule_weights,
            grad_rule_weights,
            grad_rule_logits,
            grad_fact_probs,
            relation_offsets: packed.cand_offsets_host,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_soft_ensemble_vjp_stages(
        &self,
        request: &IlpSoftEnsembleVjpRequest<'_>,
        packed: &PackedSoftCandidateRelations,
        num_queries: u32,
        num_rules: u32,
        predictions: &mut TrackedCudaSlice<f64>,
        grad_rule_weights: &mut TrackedCudaSlice<f64>,
        grad_fact_probs: &mut TrackedCudaSlice<f64>,
    ) -> Result<()> {
        let op = "ilp_soft_ensemble_vjp_device_f64";
        let device = self.device.inner();
        let num_rules_usize = num_rules as usize;
        let qm_total = (num_queries as usize)
            .checked_mul(num_rules_usize)
            .ok_or_else(|| XlogError::Kernel(format!("{op}: query * rule count overflow")))?;

        let mut rule_meta_host: Vec<u32> = Vec::with_capacity(num_rules_usize * 3);
        rule_meta_host.extend_from_slice(request.rule_topologies);
        rule_meta_host.extend_from_slice(request.rule_left_idx);
        rule_meta_host.extend_from_slice(request.rule_right_idx);
        let mut rule_meta_buf = self.memory.alloc::<u32>(rule_meta_host.len())?;
        self.htod_sync_copy_into_tracked(&rule_meta_host, &mut rule_meta_buf)
            .map_err(|e| XlogError::Kernel(format!("{op}: h2d rule metadata: {e}")))?;
        let d_rule_topos = rule_meta_buf.slice(0..num_rules_usize);
        let d_rule_left = rule_meta_buf.slice(num_rules_usize..num_rules_usize * 2);
        let d_rule_right = rule_meta_buf.slice(num_rules_usize * 2..num_rules_usize * 3);

        let mut activations = self.memory.alloc::<f64>(qm_total)?;
        let mut grad_activations = self.memory.alloc::<f64>(qm_total)?;

        let cand_arg0_view = unsafe { packed.cand_arg0_buf.device_view().cast::<u64>() }
            .and_then(|view| view.try_slice(..packed.total_rows))
            .ok_or_else(|| XlogError::Kernel(format!("{op}: invalid cand_arg0 view")))?;
        let cand_arg1_view = unsafe { packed.cand_arg1_buf.device_view().cast::<u64>() }
            .and_then(|view| view.try_slice(..packed.total_rows))
            .ok_or_else(|| XlogError::Kernel(format!("{op}: invalid cand_arg1 view")))?;
        let cand_probs_view = unsafe { packed.cand_probs_buf.device_view().cast::<f64>() }
            .and_then(|view| view.try_slice(..packed.total_rows))
            .ok_or_else(|| XlogError::Kernel(format!("{op}: invalid cand_probs view")))?;

        let q_col0 = request
            .queries
            .column(0)
            .ok_or_else(|| XlogError::Kernel("queries: missing column 0".to_string()))?;
        let q_col1 = request
            .queries
            .column(1)
            .ok_or_else(|| XlogError::Kernel("queries: missing column 1".to_string()))?;
        let q_arg0_view = self.column_as_u64_view(q_col0, num_queries as usize)?;
        let q_arg1_view = self.column_as_u64_view(q_col1, num_queries as usize)?;

        let mut kernel_params = IlpSoftEnsembleKernelParams {
            cand_arg0: *cand_arg0_view.device_ptr(),
            cand_arg1: *cand_arg1_view.device_ptr(),
            cand_probs: *cand_probs_view.device_ptr(),
            cand_offsets: *packed.cand_offsets_buf.device_ptr(),
            rule_topologies: *d_rule_topos.device_ptr(),
            rule_left_idx: *d_rule_left.device_ptr(),
            rule_right_idx: *d_rule_right.device_ptr(),
            query_arg0: *q_arg0_view.device_ptr(),
            query_arg1: *q_arg1_view.device_ptr(),
            beta: request.semantics.beta(),
            num_rules,
            num_queries,
            semantics: request.semantics.tag(),
            _pad0: 0,
        };
        let qm_grid = capped_1d_grid(qm_total as u64, ILP_EXACT_BLOCK_SIZE);
        let q_grid = capped_1d_grid(num_queries as u64, ILP_EXACT_BLOCK_SIZE);

        // Stage 1: per-(query, rule) activations.
        let fwd_fn = device
            .get_func(
                ILP_EXACT_MODULE,
                ilp_exact_kernels::ILP_SOFT_ENSEMBLE_FORWARD_ACTIVATIONS_F64,
            )
            .ok_or_else(|| {
                XlogError::Kernel(format!(
                    "{} kernel not loaded",
                    ilp_exact_kernels::ILP_SOFT_ENSEMBLE_FORWARD_ACTIVATIONS_F64
                ))
            })?;
        let s1_out = (&mut activations).into_kernel_param_storage();
        let mut s1_params: Vec<*mut c_void> = vec![
            (&mut kernel_params as *mut IlpSoftEnsembleKernelParams).cast(),
            s1_out.as_kernel_param(),
        ];
        unsafe {
            fwd_fn.clone().launch(
                LaunchConfig {
                    grid_dim: (qm_grid, 1, 1),
                    block_dim: (ILP_EXACT_BLOCK_SIZE, 1, 1),
                    shared_mem_bytes: 0,
                },
                &mut s1_params,
            )
        }
        .map_err(|e| XlogError::Kernel(format!("{op}: stage 1 launch: {e}")))?;

        // Stage 2: per-query Noisy-OR combination + rule-weight VJP + activation cotangents.
        let comb_fn = device
            .get_func(
                ILP_EXACT_MODULE,
                ilp_exact_kernels::ILP_SOFT_ENSEMBLE_COMBINE_VJP_F64,
            )
            .ok_or_else(|| {
                XlogError::Kernel(format!(
                    "{} kernel not loaded",
                    ilp_exact_kernels::ILP_SOFT_ENSEMBLE_COMBINE_VJP_F64
                ))
            })?;
        unsafe {
            comb_fn.clone().launch(
                LaunchConfig {
                    grid_dim: (q_grid, 1, 1),
                    block_dim: (ILP_EXACT_BLOCK_SIZE, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    &activations,
                    request.rule_logits,
                    request.upstream_grad_pred,
                    num_queries,
                    num_rules,
                    predictions,
                    grad_rule_weights,
                    &mut grad_activations,
                ),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("{op}: stage 2 launch: {e}")))?;

        // Stage 3: backprop activation cotangents into input fact probabilities.
        if packed.total_rows > 0 {
            let bwd_fn = device
                .get_func(
                    ILP_EXACT_MODULE,
                    ilp_exact_kernels::ILP_SOFT_ENSEMBLE_BACKPROP_FACTS_F64,
                )
                .ok_or_else(|| {
                    XlogError::Kernel(format!(
                        "{} kernel not loaded",
                        ilp_exact_kernels::ILP_SOFT_ENSEMBLE_BACKPROP_FACTS_F64
                    ))
                })?;
            let s3_grad_act = (&grad_activations).into_kernel_param_storage();
            let s3_grad_facts = (&mut *grad_fact_probs).into_kernel_param_storage();
            let mut s3_params: Vec<*mut c_void> = vec![
                (&mut kernel_params as *mut IlpSoftEnsembleKernelParams).cast(),
                s3_grad_act.as_kernel_param(),
                s3_grad_facts.as_kernel_param(),
            ];
            unsafe {
                bwd_fn.clone().launch(
                    LaunchConfig {
                        grid_dim: (qm_grid, 1, 1),
                        block_dim: (ILP_EXACT_BLOCK_SIZE, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    &mut s3_params,
                )
            }
            .map_err(|e| XlogError::Kernel(format!("{op}: stage 3 launch: {e}")))?;
        }
        Ok(())
    }

    fn launch_soft_ensemble_finalize_rule_grads(
        &self,
        rule_logits: &TrackedCudaSlice<f64>,
        num_rules: u32,
        l1_penalty: f64,
        rule_weights: &mut TrackedCudaSlice<f64>,
        grad_rule_weights: &mut TrackedCudaSlice<f64>,
        grad_rule_logits: &mut TrackedCudaSlice<f64>,
    ) -> Result<()> {
        let op = "ilp_soft_ensemble_vjp_device_f64";
        let device = self.device.inner();
        let fin_fn = device
            .get_func(
                ILP_EXACT_MODULE,
                ilp_exact_kernels::ILP_SOFT_ENSEMBLE_FINALIZE_RULE_GRADS_F64,
            )
            .ok_or_else(|| {
                XlogError::Kernel(format!(
                    "{} kernel not loaded",
                    ilp_exact_kernels::ILP_SOFT_ENSEMBLE_FINALIZE_RULE_GRADS_F64
                ))
            })?;
        let r_grid = capped_1d_grid(num_rules as u64, ILP_EXACT_BLOCK_SIZE);
        unsafe {
            fin_fn.clone().launch(
                LaunchConfig {
                    grid_dim: (r_grid, 1, 1),
                    block_dim: (ILP_EXACT_BLOCK_SIZE, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    rule_logits,
                    num_rules,
                    l1_penalty,
                    rule_weights,
                    grad_rule_weights,
                    grad_rule_logits,
                ),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("{op}: stage 4 launch: {e}")))?;
        Ok(())
    }

    /// Optimize rule logits of a soft-rule ensemble end-to-end on GPU with Adam
    /// over the smoothed BCE + L1 objective, performing zero D2H transfers.
    ///
    /// Rule activations `a[q, r]` are precomputed once on GPU and reused across
    /// all `request.steps` Adam updates without redundant fact scans or
    /// fact-gradient backpropagation.
    pub fn ilp_soft_ensemble_fit_device_f64(
        &self,
        request: &IlpSoftEnsembleFitRequest<'_>,
    ) -> Result<IlpSoftEnsembleFitDevice> {
        const OP: &str = "ilp_soft_ensemble_fit_device_f64";
        let (num_queries, num_rules) = validate_soft_ensemble_fit_request(request, OP)?;
        let device = self.device.inner();
        let num_rules_usize = num_rules as usize;

        let mut rule_logits = self.memory.alloc::<f64>(num_rules_usize)?;
        let mut rule_weights = self.memory.alloc::<f64>(num_rules_usize)?;
        let mut initial_loss = self.memory.alloc::<f64>(1)?;
        let mut final_loss = self.memory.alloc::<f64>(1)?;
        let mut grad_rule_weights = self.memory.alloc::<f64>(num_rules_usize.max(1))?;
        let mut adam_m = self.memory.alloc::<f64>(num_rules_usize.max(1))?;
        let mut adam_v = self.memory.alloc::<f64>(num_rules_usize.max(1))?;

        if num_rules > 0 {
            device
                .dtod_copy(request.initial_rule_logits, &mut rule_logits)
                .map_err(|e| XlogError::Kernel(format!("{OP}: copy initial_rule_logits: {e}")))?;
        }
        device
            .memset_zeros(&mut initial_loss)
            .map_err(|e| XlogError::Kernel(format!("{OP}: memset initial_loss: {e}")))?;
        device
            .memset_zeros(&mut final_loss)
            .map_err(|e| XlogError::Kernel(format!("{OP}: memset final_loss: {e}")))?;
        device
            .memset_zeros(&mut grad_rule_weights)
            .map_err(|e| XlogError::Kernel(format!("{OP}: memset grad_rule_weights: {e}")))?;
        device
            .memset_zeros(&mut adam_m)
            .map_err(|e| XlogError::Kernel(format!("{OP}: memset adam_m: {e}")))?;
        device
            .memset_zeros(&mut adam_v)
            .map_err(|e| XlogError::Kernel(format!("{OP}: memset adam_v: {e}")))?;

        let activations =
            self.precompute_soft_ensemble_activations_f64(request, num_queries, num_rules, OP)?;

        // Initial evaluation: initial_loss = bce_loss + l1_loss, plus initial grad_rule_weights.
        let initial_flags = if request.steps > 0 && num_rules > 0 {
            ILP_SOFT_BCE_FLAG_COMPUTE_GRAD | ILP_SOFT_BCE_FLAG_ACCUMULATE_LOSS
        } else {
            ILP_SOFT_BCE_FLAG_ACCUMULATE_LOSS
        };
        if num_queries > 0 {
            self.launch_soft_ensemble_bce_step(
                &activations,
                &rule_logits,
                request.query_labels,
                (num_queries, num_rules, initial_flags),
                &mut initial_loss,
                &mut grad_rule_weights,
            )?;
        }
        if num_rules > 0 {
            self.launch_soft_ensemble_adam_kernel(
                IlpSoftAdamKernelParams {
                    learning_rate: request.learning_rate,
                    l1_penalty: request.l1_penalty,
                    beta1: 0.9,
                    beta2: 0.999,
                    adam_eps: 1e-8,
                    b1_corr: 1.0,
                    b2_corr: 1.0,
                    num_rules,
                    mode: 1,
                },
                &grad_rule_weights,
                &mut rule_logits,
                &mut adam_m,
                &mut adam_v,
                &mut rule_weights,
                &mut initial_loss,
                OP,
            )?;
        }

        if request.steps == 0 {
            device
                .dtod_copy(&initial_loss, &mut final_loss)
                .map_err(|e| XlogError::Kernel(format!("{OP}: copy initial_loss: {e}")))?;
            return Ok(IlpSoftEnsembleFitDevice {
                rule_logits,
                rule_weights,
                initial_loss,
                final_loss,
            });
        }

        let beta1 = 0.9f64;
        let beta2 = 0.999f64;
        for step in 1..=request.steps {
            if num_rules > 0 {
                let b1_corr = 1.0 - beta1.powi(step as i32);
                let b2_corr = 1.0 - beta2.powi(step as i32);
                self.launch_soft_ensemble_adam_kernel(
                    IlpSoftAdamKernelParams {
                        learning_rate: request.learning_rate,
                        l1_penalty: request.l1_penalty,
                        beta1,
                        beta2,
                        adam_eps: 1e-8,
                        b1_corr,
                        b2_corr,
                        num_rules,
                        mode: 0,
                    },
                    &grad_rule_weights,
                    &mut rule_logits,
                    &mut adam_m,
                    &mut adam_v,
                    &mut rule_weights,
                    &mut final_loss,
                    OP,
                )?;
            }
            if step < request.steps && num_rules > 0 {
                device
                    .memset_zeros(&mut grad_rule_weights)
                    .map_err(|e| XlogError::Kernel(format!("{OP}: zero grad_rule_weights: {e}")))?;
                if num_queries > 0 {
                    self.launch_soft_ensemble_bce_step(
                        &activations,
                        &rule_logits,
                        request.query_labels,
                        (num_queries, num_rules, ILP_SOFT_BCE_FLAG_COMPUTE_GRAD),
                        &mut final_loss,
                        &mut grad_rule_weights,
                    )?;
                }
            }
        }

        // Final evaluation: final_loss = bce_loss + l1_loss, plus final sigmoid rule_weights.
        if num_queries > 0 {
            self.launch_soft_ensemble_bce_step(
                &activations,
                &rule_logits,
                request.query_labels,
                (num_queries, num_rules, ILP_SOFT_BCE_FLAG_ACCUMULATE_LOSS),
                &mut final_loss,
                &mut grad_rule_weights,
            )?;
        }
        if num_rules > 0 {
            self.launch_soft_ensemble_adam_kernel(
                IlpSoftAdamKernelParams {
                    learning_rate: request.learning_rate,
                    l1_penalty: request.l1_penalty,
                    beta1,
                    beta2,
                    adam_eps: 1e-8,
                    b1_corr: 1.0,
                    b2_corr: 1.0,
                    num_rules,
                    mode: 1,
                },
                &grad_rule_weights,
                &mut rule_logits,
                &mut adam_m,
                &mut adam_v,
                &mut rule_weights,
                &mut final_loss,
                OP,
            )?;
        }

        Ok(IlpSoftEnsembleFitDevice {
            rule_logits,
            rule_weights,
            initial_loss,
            final_loss,
        })
    }

    fn precompute_soft_ensemble_activations_f64(
        &self,
        request: &IlpSoftEnsembleFitRequest<'_>,
        num_queries: u32,
        num_rules: u32,
        op: &str,
    ) -> Result<TrackedCudaSlice<f64>> {
        let qm_total = (num_queries as usize)
            .checked_mul(num_rules as usize)
            .ok_or_else(|| XlogError::Kernel(format!("{op}: query * rule count overflow")))?;
        if qm_total == 0 {
            return self.memory.alloc::<f64>(1);
        }
        let packed = self.pack_soft_candidate_relations(request.candidate_buffers, op)?;
        let num_rules_usize = num_rules as usize;
        let mut rule_meta_host: Vec<u32> = Vec::with_capacity(num_rules_usize * 3);
        rule_meta_host.extend_from_slice(request.rule_topologies);
        rule_meta_host.extend_from_slice(request.rule_left_idx);
        rule_meta_host.extend_from_slice(request.rule_right_idx);
        let mut rule_meta_buf = self.memory.alloc::<u32>(rule_meta_host.len())?;
        self.htod_sync_copy_into_tracked(&rule_meta_host, &mut rule_meta_buf)
            .map_err(|e| XlogError::Kernel(format!("{op}: h2d rule metadata: {e}")))?;
        let d_rule_topos = rule_meta_buf.slice(0..num_rules_usize);
        let d_rule_left = rule_meta_buf.slice(num_rules_usize..num_rules_usize * 2);
        let d_rule_right = rule_meta_buf.slice(num_rules_usize * 2..num_rules_usize * 3);

        let mut activations = self.memory.alloc::<f64>(qm_total)?;
        let cand_arg0_view = unsafe { packed.cand_arg0_buf.device_view().cast::<u64>() }
            .and_then(|view| view.try_slice(..packed.total_rows))
            .ok_or_else(|| XlogError::Kernel(format!("{op}: invalid cand_arg0 view")))?;
        let cand_arg1_view = unsafe { packed.cand_arg1_buf.device_view().cast::<u64>() }
            .and_then(|view| view.try_slice(..packed.total_rows))
            .ok_or_else(|| XlogError::Kernel(format!("{op}: invalid cand_arg1 view")))?;
        let cand_probs_view = unsafe { packed.cand_probs_buf.device_view().cast::<f64>() }
            .and_then(|view| view.try_slice(..packed.total_rows))
            .ok_or_else(|| XlogError::Kernel(format!("{op}: invalid cand_probs view")))?;

        let q_col0 = request
            .queries
            .column(0)
            .ok_or_else(|| XlogError::Kernel(format!("{op}: queries missing column 0")))?;
        let q_col1 = request
            .queries
            .column(1)
            .ok_or_else(|| XlogError::Kernel(format!("{op}: queries missing column 1")))?;
        let q_arg0_view = self.column_as_u64_view(q_col0, num_queries as usize)?;
        let q_arg1_view = self.column_as_u64_view(q_col1, num_queries as usize)?;

        let mut kernel_params = IlpSoftEnsembleKernelParams {
            cand_arg0: *cand_arg0_view.device_ptr(),
            cand_arg1: *cand_arg1_view.device_ptr(),
            cand_probs: *cand_probs_view.device_ptr(),
            cand_offsets: *packed.cand_offsets_buf.device_ptr(),
            rule_topologies: *d_rule_topos.device_ptr(),
            rule_left_idx: *d_rule_left.device_ptr(),
            rule_right_idx: *d_rule_right.device_ptr(),
            query_arg0: *q_arg0_view.device_ptr(),
            query_arg1: *q_arg1_view.device_ptr(),
            beta: request.semantics.beta(),
            num_rules,
            num_queries,
            semantics: request.semantics.tag(),
            _pad0: 0,
        };
        let fwd_fn = self
            .device
            .inner()
            .get_func(
                ILP_EXACT_MODULE,
                ilp_exact_kernels::ILP_SOFT_ENSEMBLE_FORWARD_ACTIVATIONS_F64,
            )
            .ok_or_else(|| {
                XlogError::Kernel(format!(
                    "{} kernel not loaded",
                    ilp_exact_kernels::ILP_SOFT_ENSEMBLE_FORWARD_ACTIVATIONS_F64
                ))
            })?;
        let qm_grid = capped_1d_grid(qm_total as u64, ILP_EXACT_BLOCK_SIZE);
        let s1_out = (&mut activations).into_kernel_param_storage();
        let mut s1_params: Vec<*mut c_void> = vec![
            (&mut kernel_params as *mut IlpSoftEnsembleKernelParams).cast(),
            s1_out.as_kernel_param(),
        ];
        // SAFETY: all device pointers in kernel_params and s1_out are live owned slices
        // matching ilp_soft_ensemble_forward_activations_f64 in ilp_exact.cu.
        unsafe {
            fwd_fn.clone().launch(
                LaunchConfig {
                    grid_dim: (qm_grid, 1, 1),
                    block_dim: (ILP_EXACT_BLOCK_SIZE, 1, 1),
                    shared_mem_bytes: 0,
                },
                &mut s1_params,
            )
        }
        .map_err(|e| XlogError::Kernel(format!("{op}: forward activations launch: {e}")))?;
        Ok(activations)
    }

    fn launch_soft_ensemble_bce_step(
        &self,
        activations: &TrackedCudaSlice<f64>,
        rule_logits: &TrackedCudaSlice<f64>,
        query_labels: &TrackedCudaSlice<f64>,
        dims_and_flags: (u32, u32, u32),
        out_loss: &mut TrackedCudaSlice<f64>,
        out_grad_rule_weights: &mut TrackedCudaSlice<f64>,
    ) -> Result<()> {
        let (num_queries, num_rules, flags) = dims_and_flags;
        let bce_fn = self
            .device
            .inner()
            .get_func(
                ILP_EXACT_MODULE,
                ilp_exact_kernels::ILP_SOFT_ENSEMBLE_BCE_STEP_F64,
            )
            .ok_or_else(|| {
                XlogError::Kernel(format!(
                    "{} kernel not loaded",
                    ilp_exact_kernels::ILP_SOFT_ENSEMBLE_BCE_STEP_F64
                ))
            })?;
        let q_grid = capped_1d_grid(num_queries as u64, ILP_EXACT_BLOCK_SIZE);
        // SAFETY: all slices are live owned allocations matching ilp_soft_ensemble_bce_step_f64.
        unsafe {
            bce_fn.clone().launch(
                LaunchConfig {
                    grid_dim: (q_grid, 1, 1),
                    block_dim: (ILP_EXACT_BLOCK_SIZE, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    activations,
                    rule_logits,
                    query_labels,
                    num_queries,
                    num_rules,
                    flags,
                    out_loss,
                    out_grad_rule_weights,
                ),
            )
        }
        .map_err(|e| {
            XlogError::Kernel(format!(
                "ilp_soft_ensemble_fit_device_f64: bce step launch: {e}"
            ))
        })?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_soft_ensemble_adam_kernel(
        &self,
        mut params: IlpSoftAdamKernelParams,
        grad_rule_weights: &TrackedCudaSlice<f64>,
        rule_logits: &mut TrackedCudaSlice<f64>,
        adam_m: &mut TrackedCudaSlice<f64>,
        adam_v: &mut TrackedCudaSlice<f64>,
        out_rule_weights: &mut TrackedCudaSlice<f64>,
        out_loss: &mut TrackedCudaSlice<f64>,
        op: &str,
    ) -> Result<()> {
        let adam_fn = self
            .device
            .inner()
            .get_func(
                ILP_EXACT_MODULE,
                ilp_exact_kernels::ILP_SOFT_ENSEMBLE_ADAM_STEP_F64,
            )
            .ok_or_else(|| {
                XlogError::Kernel(format!(
                    "{} kernel not loaded",
                    ilp_exact_kernels::ILP_SOFT_ENSEMBLE_ADAM_STEP_F64
                ))
            })?;
        let r_grid = capped_1d_grid(params.num_rules as u64, ILP_EXACT_BLOCK_SIZE);
        let p_grad = grad_rule_weights.into_kernel_param_storage();
        let p_logits = rule_logits.into_kernel_param_storage();
        let p_m = adam_m.into_kernel_param_storage();
        let p_v = adam_v.into_kernel_param_storage();
        let p_w = out_rule_weights.into_kernel_param_storage();
        let p_loss = out_loss.into_kernel_param_storage();
        let mut args: Vec<*mut c_void> = vec![
            (&mut params as *mut IlpSoftAdamKernelParams).cast(),
            p_grad.as_kernel_param(),
            p_logits.as_kernel_param(),
            p_m.as_kernel_param(),
            p_v.as_kernel_param(),
            p_w.as_kernel_param(),
            p_loss.as_kernel_param(),
        ];
        // SAFETY: ABI layout matches IlpSoftAdamParams and all slices are live owned allocations.
        unsafe {
            adam_fn.clone().launch(
                LaunchConfig {
                    grid_dim: (r_grid, 1, 1),
                    block_dim: (ILP_EXACT_BLOCK_SIZE, 1, 1),
                    shared_mem_bytes: 0,
                },
                &mut args,
            )
        }
        .map_err(|e| XlogError::Kernel(format!("{op}: adam step launch: {e}")))?;
        Ok(())
    }
}

fn capped_1d_grid(total: u64, block_size: u32) -> u32 {
    let blocks = total.div_ceil(u64::from(block_size));
    blocks.clamp(1, 65_535) as u32
}

fn validate_soft_rule_metadata(
    rule_topologies: &[u32],
    rule_left_idx: &[u32],
    rule_right_idx: &[u32],
    logits_len: usize,
    candidate_count: usize,
    op: &str,
) -> Result<u32> {
    let m = rule_topologies.len();
    if rule_left_idx.len() != m || rule_right_idx.len() != m || logits_len != m {
        return Err(XlogError::Kernel(format!(
            "{op}: rule array lengths must match (topologies={}, left={}, right={}, logits={})",
            m,
            rule_left_idx.len(),
            rule_right_idx.len(),
            logits_len
        )));
    }
    let num_rules = u32::try_from(m)
        .map_err(|_| XlogError::Kernel(format!("{op}: rule count {m} exceeds u32::MAX")))?;
    for r in 0..m {
        if rule_topologies[r] >= 5 {
            return Err(XlogError::Kernel(format!(
                "{op}: rule[{r}] topology tag {} out of range 0..5",
                rule_topologies[r]
            )));
        }
        if rule_left_idx[r] as usize >= candidate_count
            || rule_right_idx[r] as usize >= candidate_count
        {
            return Err(XlogError::Kernel(format!(
                "{op}: rule[{r}] relation indices ({}, {}) out of bounds for {} relations",
                rule_left_idx[r], rule_right_idx[r], candidate_count
            )));
        }
    }
    Ok(num_rules)
}

fn validate_soft_ensemble_vjp_request(
    request: &IlpSoftEnsembleVjpRequest<'_>,
    op: &str,
) -> Result<(u32, u32)> {
    request.semantics.validate()?;
    if !request.l1_penalty.is_finite() || request.l1_penalty < 0.0 {
        return Err(XlogError::Kernel(format!(
            "{op}: l1_penalty must be finite and >= 0, got {}",
            request.l1_penalty
        )));
    }
    require_exact_pair_layout(request.queries, "queries", ExactPairLayout::U64)?;
    let num_queries = cached_rows(request.queries, "queries")?;
    if request.upstream_grad_pred.len() != num_queries as usize {
        return Err(XlogError::Kernel(format!(
            "{op}: upstream_grad_pred len {} != queries row count {}",
            request.upstream_grad_pred.len(),
            num_queries
        )));
    }
    let num_rules = validate_soft_rule_metadata(
        request.rule_topologies,
        request.rule_left_idx,
        request.rule_right_idx,
        request.rule_logits.len(),
        request.candidate_buffers.len(),
        op,
    )?;
    Ok((num_queries, num_rules))
}

fn validate_soft_ensemble_fit_request(
    request: &IlpSoftEnsembleFitRequest<'_>,
    op: &str,
) -> Result<(u32, u32)> {
    request.semantics.validate()?;
    if !request.learning_rate.is_finite() || request.learning_rate <= 0.0 {
        return Err(XlogError::Kernel(format!(
            "{op}: learning_rate must be finite and > 0, got {}",
            request.learning_rate
        )));
    }
    if !request.l1_penalty.is_finite() || request.l1_penalty < 0.0 {
        return Err(XlogError::Kernel(format!(
            "{op}: l1_penalty must be finite and >= 0, got {}",
            request.l1_penalty
        )));
    }
    if i32::try_from(request.steps).is_err() {
        return Err(XlogError::Kernel(format!(
            "{op}: steps {} exceeds i32::MAX",
            request.steps
        )));
    }
    require_exact_pair_layout(request.queries, "queries", ExactPairLayout::U64)?;
    let num_queries = cached_rows(request.queries, "queries")?;
    if request.query_labels.len() != num_queries as usize {
        return Err(XlogError::Kernel(format!(
            "{op}: query_labels len {} != queries row count {}",
            request.query_labels.len(),
            num_queries
        )));
    }
    let num_rules = validate_soft_rule_metadata(
        request.rule_topologies,
        request.rule_left_idx,
        request.rule_right_idx,
        request.initial_rule_logits.len(),
        request.candidate_buffers.len(),
        op,
    )?;
    Ok((num_queries, num_rules))
}

fn validate_soft_weighted_pair_buffer(buf: &CudaBuffer, label: &str, op: &str) -> Result<()> {
    if buf.arity() != 3 {
        return Err(XlogError::Kernel(format!(
            "{op}: {} buffer arity = {}, expected 3 (arg0: U64, arg1: U64, prob: F64)",
            label,
            buf.arity(),
        )));
    }
    let expected = [ScalarType::U64, ScalarType::U64, ScalarType::F64];
    for (col_idx, exp) in expected.iter().enumerate() {
        let actual = buf.schema().column_type(col_idx).ok_or_else(|| {
            XlogError::Kernel(format!(
                "{op}: {} buffer missing column {} type",
                label, col_idx
            ))
        })?;
        if actual != *exp {
            return Err(XlogError::Kernel(format!(
                "{op}: {} buffer column {} type = {:?}, expected {:?}",
                label, col_idx, actual, exp,
            )));
        }
    }
    Ok(())
}

fn validate_exact_pair_buffer(buf: &CudaBuffer, label: &str) -> Result<ExactPairLayout> {
    if buf.arity() != 2 {
        return Err(XlogError::Kernel(format!(
            "ilp_exact_score: {} buffer arity = {}, expected 2",
            label,
            buf.arity(),
        )));
    }
    let mut layout: Option<ExactPairLayout> = None;
    for col_idx in 0..2 {
        let t = buf.schema().column_type(col_idx).ok_or_else(|| {
            XlogError::Kernel(format!(
                "ilp_exact_score: {} buffer missing column {} type",
                label, col_idx,
            ))
        })?;
        let col_layout = match t {
            ScalarType::U64 => ExactPairLayout::U64,
            ScalarType::U32 => ExactPairLayout::U32,
            ScalarType::Symbol => ExactPairLayout::Symbol,
            _ => {
                return Err(XlogError::Kernel(format!(
                    "ilp_exact_score: {} buffer column {} type = {:?}, expected U64, U32, or Symbol",
                    label, col_idx, t,
                )));
            }
        };
        if let Some(expected) = layout {
            if expected != col_layout {
                return Err(XlogError::Kernel(format!(
                    "ilp_exact_score: {} buffer column {} type mismatch: {:?} vs {:?}",
                    label, col_idx, expected, col_layout,
                )));
            }
        } else {
            layout = Some(col_layout);
        }
    }
    Ok(layout.expect("arity 2 loop sets layout"))
}

fn require_exact_pair_layout(
    buf: &CudaBuffer,
    label: &str,
    expected: ExactPairLayout,
) -> Result<()> {
    let actual = validate_exact_pair_buffer(buf, label)?;
    if actual != expected {
        return Err(XlogError::Kernel(format!(
            "ilp_exact_score: {} buffer type mismatch: expected {:?}, got {:?}",
            label, expected, actual,
        )));
    }
    Ok(())
}

fn cached_rows(buf: &CudaBuffer, label: &str) -> Result<u32> {
    buf.cached_row_count().ok_or_else(|| {
        XlogError::Kernel(format!(
            "ilp_exact_score: {} buffer has no cached row count \
             (DLPack ingest and create_empty_buffer both populate it)",
            label
        ))
    })
}

#[cfg(test)]
mod tests {
    //! CUDA-gated correctness tests for the ilp_exact launcher.
    //!
    //! Pinned to a hand-computed fixture so the kernel's coverage arithmetic
    //! can be verified without relying on the Python backend as oracle. The
    //! fixture uses C=2 candidate relations so the expected flat output
    //! (4 × C × C = 16 slots per count array) is tractable to enumerate.

    use xlog_core::{MemoryBudget, ScalarType, Schema};

    use crate::{CudaKernelProvider, CudaProviderBuilder};

    fn make_provider() -> Option<CudaKernelProvider> {
        let budget = MemoryBudget::with_limit(1024 * 1024 * 1024);
        CudaProviderBuilder::new(0, budget).build().ok()
    }

    /// Build a `(u64, u64)` pair buffer from parallel host-side column arrays.
    /// Uses `create_buffer_from_slice` per column then recombines, relying on
    /// the provider's buffer-from-columns path to set the cached row count.
    fn pair_buffer(provider: &CudaKernelProvider, arg0: &[u64], arg1: &[u64]) -> crate::CudaBuffer {
        assert_eq!(arg0.len(), arg1.len());
        let schema = Schema::new(vec![
            ("arg0".to_string(), ScalarType::U64),
            ("arg1".to_string(), ScalarType::U64),
        ]);
        if arg0.is_empty() {
            return provider
                .create_empty_buffer(schema)
                .expect("empty pair buffer");
        }
        // Pack both columns as a single 2-column buffer by constructing
        // byte-columns manually — mirrors what `from_dlpack_tensors_with_schema`
        // does for the in-process launcher tests.
        let device = provider.device().inner();
        let arg0_bytes: Vec<u8> = arg0.iter().flat_map(|v| v.to_le_bytes()).collect();
        let arg1_bytes: Vec<u8> = arg1.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut col0 = provider
            .memory()
            .alloc::<u8>(arg0_bytes.len())
            .expect("alloc");
        let mut col1 = provider
            .memory()
            .alloc::<u8>(arg1_bytes.len())
            .expect("alloc");
        device
            .htod_sync_copy_into(&arg0_bytes, &mut col0)
            .expect("h2d arg0");
        device
            .htod_sync_copy_into(&arg1_bytes, &mut col1)
            .expect("h2d arg1");
        provider
            .buffer_from_columns(vec![col0.into(), col1.into()], arg0.len() as u64, schema)
            .expect("buffer_from_columns")
    }

    fn pair_buffer_u32(
        provider: &CudaKernelProvider,
        arg0: &[u32],
        arg1: &[u32],
        typ: ScalarType,
    ) -> crate::CudaBuffer {
        assert_eq!(arg0.len(), arg1.len());
        assert!(matches!(typ, ScalarType::U32 | ScalarType::Symbol));
        let schema = Schema::new(vec![("arg0".to_string(), typ), ("arg1".to_string(), typ)]);
        if arg0.is_empty() {
            return provider
                .create_empty_buffer(schema)
                .expect("empty pair buffer");
        }
        let device = provider.device().inner();
        let arg0_bytes: Vec<u8> = arg0.iter().flat_map(|v| v.to_le_bytes()).collect();
        let arg1_bytes: Vec<u8> = arg1.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut col0 = provider
            .memory()
            .alloc::<u8>(arg0_bytes.len())
            .expect("alloc");
        let mut col1 = provider
            .memory()
            .alloc::<u8>(arg1_bytes.len())
            .expect("alloc");
        device
            .htod_sync_copy_into(&arg0_bytes, &mut col0)
            .expect("h2d arg0");
        device
            .htod_sync_copy_into(&arg1_bytes, &mut col1)
            .expect("h2d arg1");
        provider
            .buffer_from_columns(vec![col0.into(), col1.into()], arg0.len() as u64, schema)
            .expect("buffer_from_columns")
    }

    fn pair_buffer_i32(
        provider: &CudaKernelProvider,
        arg0: &[i32],
        arg1: &[i32],
    ) -> crate::CudaBuffer {
        assert_eq!(arg0.len(), arg1.len());
        let schema = Schema::new(vec![
            ("arg0".to_string(), ScalarType::I32),
            ("arg1".to_string(), ScalarType::I32),
        ]);
        if arg0.is_empty() {
            return provider
                .create_empty_buffer(schema)
                .expect("empty pair buffer");
        }
        let device = provider.device().inner();
        let arg0_bytes: Vec<u8> = arg0.iter().flat_map(|v| v.to_le_bytes()).collect();
        let arg1_bytes: Vec<u8> = arg1.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut col0 = provider
            .memory()
            .alloc::<u8>(arg0_bytes.len())
            .expect("alloc");
        let mut col1 = provider
            .memory()
            .alloc::<u8>(arg1_bytes.len())
            .expect("alloc");
        device
            .htod_sync_copy_into(&arg0_bytes, &mut col0)
            .expect("h2d arg0");
        device
            .htod_sync_copy_into(&arg1_bytes, &mut col1)
            .expect("h2d arg1");
        provider
            .buffer_from_columns(vec![col0.into(), col1.into()], arg0.len() as u64, schema)
            .expect("buffer_from_columns")
    }

    /// Hand-computed coverage for C=2 candidates {p_B, p_C} against positives
    /// `{(1,4), (2,5)}` and negatives `{(7,8)}`. The only non-zero coverage
    /// is `chain(p_B, p_C) = 2` (both positives covered via chain joins
    /// z=2 and z=3). Everything else is zero by direct enumeration of the
    /// four topology templates — see
    /// `docs/plans/2026-04-17-m8-ilp-exact-kernel-design.md` for the
    /// templates. Also exercises the negative-scoring path with one negative
    /// that no topology-L-R combination covers.
    #[test]
    fn ilp_exact_score_matches_hand_computed_fixture() {
        let provider = match make_provider() {
            Some(p) => p,
            None => {
                eprintln!("Skipping test: no CUDA device available");
                return;
            }
        };

        // Candidate relations.
        let p_b = pair_buffer(&provider, &[1, 2], &[2, 3]);
        let p_c = pair_buffer(&provider, &[2, 3, 4], &[4, 5, 6]);

        // Positives: {(1,4), (2,5)}. Negatives: {(7,8)}.
        let positives = pair_buffer(&provider, &[1, 2], &[4, 5]);
        let negatives = pair_buffer(&provider, &[7], &[8]);

        let (pos, neg) = provider
            .ilp_exact_score(&[&p_b, &p_c], &positives, &negatives)
            .expect("ilp_exact_score launch");

        // Slot layout: topology * C² + L * C + R, with C=2.
        //   topology: chain=0, star=1, fanout=2, fanin=3.
        //   L/R: p_B=0, p_C=1.
        // Only chain(p_B=0, p_C=1) → slot 0*4 + 0*2 + 1 = 1 is non-zero.
        let mut expected_pos = vec![0u32; 16];
        expected_pos[1] = 2;
        assert_eq!(
            pos, expected_pos,
            "positives coverage mismatch: expected {:?}, got {:?}",
            expected_pos, pos,
        );

        // All negatives coverage slots are zero: no (L, R, topology) covers (7, 8).
        let expected_neg = vec![0u32; 16];
        assert_eq!(
            neg, expected_neg,
            "negatives coverage mismatch: expected {:?}, got {:?}",
            expected_neg, neg,
        );
    }

    #[test]
    fn ilp_exact_score_topk_reduces_on_device_to_compact_result() {
        let provider = match make_provider() {
            Some(p) => p,
            None => {
                eprintln!("Skipping test: no CUDA device available");
                return;
            }
        };

        let p_b = pair_buffer(&provider, &[1, 2], &[2, 3]);
        let p_c = pair_buffer(&provider, &[2, 3, 4], &[4, 5, 6]);
        let positives = pair_buffer(&provider, &[1, 2], &[4, 5]);
        let negatives = pair_buffer(&provider, &[7], &[8]);

        provider.reset_d2h_transfer_count();
        let selected = provider
            .ilp_exact_score_topk(&[&p_b, &p_c], &positives, &negatives, 2)
            .expect("ilp_exact_score_topk launch");

        assert_eq!(provider.d2h_transfer_count(), 1);
        assert_eq!(selected.len(), 1);
        let winner = selected[0];
        assert_eq!(winner.topology_idx, 0);
        assert_eq!(winner.left_idx, 0);
        assert_eq!(winner.right_idx, 1);
        assert_eq!(winner.positives_covered, 2);
        assert_eq!(winner.negatives_covered, 0);
        assert_eq!(winner.local_rank, 0);
        assert_eq!(winner.next_positives_covered, 0);
        assert_eq!(winner.next_negatives_covered, 0);
        assert_eq!(winner.tie_class_size, 1);
    }

    #[test]
    fn ilp_exact_score_topk_preserves_rank_next_and_tie_diagnostics() {
        let provider = match make_provider() {
            Some(p) => p,
            None => {
                eprintln!("Skipping test: no CUDA device available");
                return;
            }
        };

        let p_all = pair_buffer(&provider, &[1, 2], &[1, 2]);
        let p_one = pair_buffer(&provider, &[1], &[1]);
        let p_two = pair_buffer(&provider, &[2], &[2]);
        let positives = pair_buffer(&provider, &[1, 2], &[1, 2]);
        let negatives = pair_buffer(&provider, &[9], &[9]);

        let selected = provider
            .ilp_exact_score_topk(&[&p_all, &p_one, &p_two], &positives, &negatives, 2)
            .expect("ilp_exact_score_topk launch");

        let star_rank0 = selected
            .iter()
            .find(|row| row.topology_idx == 1 && row.local_rank == 0)
            .expect("star rank 0");
        assert_eq!(star_rank0.left_idx, 0);
        assert_eq!(star_rank0.right_idx, 0);
        assert_eq!(star_rank0.positives_covered, 2);
        assert_eq!(star_rank0.negatives_covered, 0);
        assert_eq!(star_rank0.next_positives_covered, 1);
        assert_eq!(star_rank0.next_negatives_covered, 0);
        assert_eq!(star_rank0.tie_class_size, 1);

        let star_rank1 = selected
            .iter()
            .find(|row| row.topology_idx == 1 && row.local_rank == 1)
            .expect("star rank 1");
        assert_eq!(star_rank1.left_idx, 0);
        assert_eq!(star_rank1.right_idx, 1);
        assert_eq!(star_rank1.positives_covered, 1);
        assert_eq!(star_rank1.negatives_covered, 0);
        assert_eq!(star_rank1.next_positives_covered, 1);
        assert_eq!(star_rank1.next_negatives_covered, 0);
        assert_eq!(star_rank1.tie_class_size, 6);
    }

    /// Determinism: the same inputs produce identical outputs on repeat runs.
    /// The kernel relies on integer counts + each block owning one unique
    /// output slot, so determinism is structural — no associativity or
    /// floating-point ordering concerns. Still worth pinning as a regression
    /// guard in case a future change swaps in atomics or shared state.
    #[test]
    fn ilp_exact_score_is_deterministic_across_runs() {
        let provider = match make_provider() {
            Some(p) => p,
            None => {
                eprintln!("Skipping test: no CUDA device available");
                return;
            }
        };

        let p_b = pair_buffer(&provider, &[1, 2], &[2, 3]);
        let p_c = pair_buffer(&provider, &[2, 3, 4], &[4, 5, 6]);
        let positives = pair_buffer(&provider, &[1, 2], &[4, 5]);
        let negatives = pair_buffer(&provider, &[7], &[8]);

        let run_a = provider
            .ilp_exact_score(&[&p_b, &p_c], &positives, &negatives)
            .unwrap();
        let run_b = provider
            .ilp_exact_score(&[&p_b, &p_c], &positives, &negatives)
            .unwrap();
        assert_eq!(run_a.0, run_b.0, "pos coverage drifted across runs");
        assert_eq!(run_a.1, run_b.1, "neg coverage drifted across runs");
    }

    /// Empty negatives: when the caller supplies a zero-row negatives buffer
    /// (the engine's normal treatment of `None`), the kernel must not
    /// dereference the negative pointers and must leave all `neg_covered`
    /// slots at zero.
    #[test]
    fn ilp_exact_score_handles_empty_negatives() {
        let provider = match make_provider() {
            Some(p) => p,
            None => {
                eprintln!("Skipping test: no CUDA device available");
                return;
            }
        };

        let p_b = pair_buffer(&provider, &[1, 2], &[2, 3]);
        let p_c = pair_buffer(&provider, &[2, 3, 4], &[4, 5, 6]);
        let positives = pair_buffer(&provider, &[1, 2], &[4, 5]);
        let negatives = pair_buffer(&provider, &[], &[]);

        let (pos, neg) = provider
            .ilp_exact_score(&[&p_b, &p_c], &positives, &negatives)
            .unwrap();

        let mut expected_pos = vec![0u32; 16];
        expected_pos[1] = 2;
        assert_eq!(pos, expected_pos);
        assert_eq!(neg, vec![0u32; 16]);
    }

    #[test]
    fn ilp_exact_score_accepts_u32_pair_buffers() {
        let provider = match make_provider() {
            Some(p) => p,
            None => {
                eprintln!("Skipping test: no CUDA device available");
                return;
            }
        };

        let p_b = pair_buffer_u32(&provider, &[1, 2], &[2, 3], ScalarType::U32);
        let p_c = pair_buffer_u32(&provider, &[2, 3, 4], &[4, 5, 6], ScalarType::U32);
        let positives = pair_buffer_u32(&provider, &[1, 2], &[4, 5], ScalarType::U32);
        let negatives = pair_buffer_u32(&provider, &[7], &[8], ScalarType::U32);

        let (pos, neg) = provider
            .ilp_exact_score(&[&p_b, &p_c], &positives, &negatives)
            .expect("U32 ilp_exact_score launch");

        let mut expected_pos = vec![0u32; 16];
        expected_pos[1] = 2;
        assert_eq!(pos, expected_pos);
        assert_eq!(neg, vec![0u32; 16]);
    }

    #[test]
    fn ilp_exact_score_accepts_symbol_pair_buffers() {
        let provider = match make_provider() {
            Some(p) => p,
            None => {
                eprintln!("Skipping test: no CUDA device available");
                return;
            }
        };

        let p_b = pair_buffer_u32(&provider, &[1, 2], &[2, 3], ScalarType::Symbol);
        let p_c = pair_buffer_u32(&provider, &[2, 3, 4], &[4, 5, 6], ScalarType::Symbol);
        let positives = pair_buffer_u32(&provider, &[1, 2], &[4, 5], ScalarType::Symbol);
        let negatives = pair_buffer_u32(&provider, &[7], &[8], ScalarType::Symbol);

        let (pos, neg) = provider
            .ilp_exact_score(&[&p_b, &p_c], &positives, &negatives)
            .expect("Symbol ilp_exact_score launch");

        let mut expected_pos = vec![0u32; 16];
        expected_pos[1] = 2;
        assert_eq!(pos, expected_pos);
        assert_eq!(neg, vec![0u32; 16]);
    }

    #[test]
    fn ilp_exact_score_rejects_mixed_pair_types() {
        let provider = match make_provider() {
            Some(p) => p,
            None => {
                eprintln!("Skipping test: no CUDA device available");
                return;
            }
        };

        let p_b = pair_buffer_u32(&provider, &[1, 2], &[2, 3], ScalarType::U32);
        let positives = pair_buffer(&provider, &[1, 2], &[4, 5]);
        let negatives = pair_buffer(&provider, &[7], &[8]);

        let err = provider
            .ilp_exact_score(&[&p_b], &positives, &negatives)
            .expect_err("mixed U64/U32 buffers must be rejected");
        assert!(
            err.to_string().contains("expected U64") || err.to_string().contains("type mismatch"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn ilp_exact_score_rejects_unsupported_pair_types() {
        let provider = match make_provider() {
            Some(p) => p,
            None => {
                eprintln!("Skipping test: no CUDA device available");
                return;
            }
        };

        let p_b = pair_buffer_i32(&provider, &[1, 2], &[2, 3]);
        let positives = pair_buffer_i32(&provider, &[1, 2], &[4, 5]);
        let negatives = pair_buffer_i32(&provider, &[7], &[8]);

        let err = provider
            .ilp_exact_score(&[&p_b], &positives, &negatives)
            .expect_err("I32 pair buffers must be rejected");
        assert!(
            err.to_string().contains("expected U64, U32, or Symbol"),
            "unexpected error: {err}"
        );
    }
}
