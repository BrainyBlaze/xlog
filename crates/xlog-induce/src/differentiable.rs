//! Differentiable neurosymbolic structure learning (Soft-ILP).
//!
//! Extends bounded 2-body rule induction (`Chain`, `Star`, `Fanout`, `Fanin`)
//! from binary 0/1 coverage counting to continuous probabilistic relations
//! `(arg0, arg1, prob ∈ [0, 1])`:
//!
//! - [`score_soft_candidate_rules`]: scores all `4 * C * C` candidate rules on
//!   CPU using factorized existential + conjunction semantics, returning
//!   expected positive/negative coverage, soft precision/recall/F1, and mean
//!   smoothed binary cross-entropy loss.
//! - [`induce_soft_gpu`]: executes the same batched `4 * C * C` soft candidate
//!   scoring on GPU via `CudaKernelProvider::ilp_soft_score_f64` and applies
//!   the identical deterministic per-topology ranking.
//! - [`evaluate_ensemble_and_grads`]: evaluates a weighted Noisy-OR ensemble of
//!   candidate rules and computes exact reverse-mode gradients with respect to
//!   both rule parameters (`∂L/∂θ`, `∂L/∂logit`) and input fact probabilities
//!   (`∂L/∂p_fact`).
//! - [`fit_soft_rule_ensemble`]: learns sparse rule weights end-to-end with
//!   Adam optimization over the smoothed BCE + L1 objective.

use std::cmp::Ordering;

use xlog_core::{RelId, Result, XlogError};
#[cfg(feature = "cuda")]
use xlog_core::{ScalarType, Schema};
#[cfg(feature = "cuda")]
use xlog_cuda::memory::TrackedCudaSlice;
#[cfg(feature = "cuda")]
use xlog_cuda::{
    CudaBuffer, CudaKernelProvider, IlpSoftEnsembleFitDevice, IlpSoftEnsembleFitRequest,
    IlpSoftEnsembleVjpDevice, IlpSoftEnsembleVjpRequest, IlpSoftSemantics,
};

use crate::types::Topology;

/// Affine smoothing constant for binary cross-entropy:
/// `p_eff = (1 - 2*eps) * p + eps`, matching `ILP_SOFT_BCE_EPS` in `ilp_exact.cu`.
pub const SOFT_BCE_EPS: f64 = 1e-12;

/// Differentiable semantics combining continuous fact probabilities across
/// body conjunctions and existential witness disjunctions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SoftLogicSemantics {
    /// Product conjunction (`a * b`) and Noisy-OR disjunction (`1 - prod(1 - s_k)`).
    ProbabilisticNoisyOr,
    /// Gödel t-norm conjunction (`min(a, b)`) and max disjunction (`max_k s_k`),
    /// using symmetric Clarke subgradients (`1/k`) at exact ties.
    GodelMaxMin,
    /// Product conjunction (`a * b`) and bounded Boltzmann weighted-average
    /// disjunction (`sum(s_k * exp(beta * (s_k - m))) / sum(exp(beta * (s_k - m)))`).
    SmoothMaxProduct {
        /// Strictly positive finite inverse temperature.
        beta: f64,
    },
}

impl SoftLogicSemantics {
    /// Validate semantics hyperparameters.
    pub fn validate(self) -> Result<()> {
        if let Self::SmoothMaxProduct { beta } = self {
            if !beta.is_finite() || beta <= 0.0 {
                return Err(XlogError::Execution(format!(
                    "soft_ilp: SmoothMaxProduct beta must be finite and > 0, got {}",
                    beta
                )));
            }
        }
        Ok(())
    }

    /// Convert into the CUDA provider semantics descriptor.
    #[cfg(feature = "cuda")]
    pub fn to_cuda(self) -> Result<IlpSoftSemantics> {
        self.validate()?;
        Ok(match self {
            Self::ProbabilisticNoisyOr => IlpSoftSemantics::ProbabilisticNoisyOr,
            Self::GodelMaxMin => IlpSoftSemantics::GodelMaxMin,
            Self::SmoothMaxProduct { beta } => IlpSoftSemantics::SmoothMaxProduct { beta },
        })
    }
}

/// One ground binary fact with a continuous probability in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightedPairFact {
    /// First argument entity identifier.
    pub arg0: u64,
    /// Second argument entity identifier.
    pub arg1: u64,
    /// Fact truth probability in `[0.0, 1.0]`.
    pub prob: f64,
}

impl WeightedPairFact {
    /// Construct a weighted binary fact.
    pub const fn new(arg0: u64, arg1: u64, prob: f64) -> Self {
        Self { arg0, arg1, prob }
    }
}

/// A binary relation populated with continuous-probability ground facts.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedPairRelation {
    /// Relation identifier propagated to scored candidates and rule structures.
    pub rel_id: RelId,
    /// Ground facts with probabilities in `[0.0, 1.0]`.
    pub facts: Vec<WeightedPairFact>,
}

/// A labeled binary query fact for supervised soft-ILP training.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabeledPairQuery {
    /// First argument entity identifier.
    pub arg0: u64,
    /// Second argument entity identifier.
    pub arg1: u64,
    /// Target truth label in `[0.0, 1.0]` (`1.0` for positive, `0.0` for negative).
    pub label: f64,
}

impl LabeledPairQuery {
    /// Construct a labeled binary query.
    pub const fn new(arg0: u64, arg1: u64, label: f64) -> Self {
        Self { arg0, arg1, label }
    }
}

/// Configuration for batched soft candidate rule scoring.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftScoringConfig {
    /// Differentiable semantics used for conjunction and witness disjunction.
    pub semantics: SoftLogicSemantics,
    /// Maximum number of top-ranked candidates retained per topology.
    pub k_per_topology: u32,
}

/// One scored 2-body candidate rule over continuous probabilistic relations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftScoredCandidate {
    /// Rule topology (`Chain`, `Star`, `Fanout`, `Fanin`).
    pub topology: Topology,
    /// Target head relation identifier.
    pub head_rel_idx: RelId,
    /// Left body relation identifier.
    pub left_rel_idx: RelId,
    /// Right body relation identifier.
    pub right_rel_idx: RelId,
    /// Sum of rule activation probabilities across positive examples.
    pub expected_positives: f64,
    /// Sum of rule activation probabilities across negative examples.
    pub expected_negatives: f64,
    /// Expected precision `expected_positives / (expected_positives + expected_negatives)`.
    pub soft_precision: f64,
    /// Expected recall `expected_positives / positive_count`.
    pub soft_recall: f64,
    /// Harmonic mean of `soft_precision` and `soft_recall`.
    pub soft_f1: f64,
    /// Mean smoothed binary cross-entropy loss across positive and negative examples.
    pub mean_bce: f64,
    /// 0-indexed rank within its topology.
    pub local_rank: u32,
}

/// Combined result from one soft candidate scoring call (CPU or GPU).
#[derive(Debug, Default, Clone, PartialEq)]
pub struct SoftScoringResult {
    /// Up to `k_per_topology * 4` candidates, grouped by topology then rank.
    pub candidates: Vec<SoftScoredCandidate>,
    /// Total number of `(topology, left, right)` triples scored (`4 * C * C`).
    pub total_scored: u32,
    /// Number of candidate body relations considered.
    pub candidate_count: u32,
    /// Number of positive query examples.
    pub positive_count: u32,
    /// Number of negative query examples.
    pub negative_count: u32,
}

/// GPU request for [`induce_soft_gpu`].
///
/// Each candidate buffer must have schema `(U64, U64, F64)` (`arg0`, `arg1`, `prob`),
/// while `positives` and `negatives` have schema `(U64, U64)`.
#[cfg(feature = "cuda")]
pub struct InduceSoftGpuRequest<'a> {
    /// Target head relation identifier.
    pub head_rel_idx: RelId,
    /// Candidate weighted binary relations as `(RelId, &CudaBuffer)` pairs.
    pub candidates: &'a [(RelId, &'a CudaBuffer)],
    /// Positive query pairs `(U64, U64)`.
    pub positives: &'a CudaBuffer,
    /// Optional negative query pairs `(U64, U64)`.
    pub negatives: Option<&'a CudaBuffer>,
    /// Soft scoring configuration.
    pub config: SoftScoringConfig,
}

/// Rule topologies supported by differentiable soft-rule ensembles.
///
/// Covers the four 2-body binary [`Topology`] forms plus [`Self::DiagProj`],
/// the 1-body existential projection onto the diagonal `H(X, X) :- L(X, Y)`.
/// Kept separate from [`Topology`] so exact binary/n-ary APIs such as
/// [`crate::canonical_binary_pattern`] remain strictly 2-body, head-arity-2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SoftRuleTopology {
    /// `H(X,Y) :- L(X,Z), R(Z,Y)` — join on intermediate `Z`.
    Chain,
    /// `H(X,Y) :- L(X,Y), R(X,Y)` — shared `X,Y`.
    Star,
    /// `H(X,Y) :- L(X,Z), R(X,Y)` — left introduces `Z`.
    Fanout,
    /// `H(X,Y) :- L(X,Y), R(Z,Y)` — right introduces `Z`.
    Fanin,
    /// `H(X,X) :- L(X,Y)` — 1-body existential projection onto the diagonal `arg0 == arg1`.
    DiagProj,
}

impl SoftRuleTopology {
    /// Stable string form exposed to pyxlog / Python.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chain => "chain",
            Self::Star => "star",
            Self::Fanout => "fanout",
            Self::Fanin => "fanin",
            Self::DiagProj => "diag_proj",
        }
    }

    /// Kernel topology tag matching `ILP_EXACT_TOPO_*` in `ilp_exact.cu`.
    pub const fn kernel_tag(self) -> u32 {
        match self {
            Self::Chain => 0,
            Self::Star => 1,
            Self::Fanout => 2,
            Self::Fanin => 3,
            Self::DiagProj => 4,
        }
    }

    /// Convert to the 2-body exact [`Topology`] if applicable (`None` for [`Self::DiagProj`]).
    pub const fn as_binary_topology(self) -> Option<Topology> {
        match self {
            Self::Chain => Some(Topology::Chain),
            Self::Star => Some(Topology::Star),
            Self::Fanout => Some(Topology::Fanout),
            Self::Fanin => Some(Topology::Fanin),
            Self::DiagProj => None,
        }
    }
}

impl From<Topology> for SoftRuleTopology {
    fn from(value: Topology) -> Self {
        match value {
            Topology::Chain => Self::Chain,
            Topology::Star => Self::Star,
            Topology::Fanout => Self::Fanout,
            Topology::Fanin => Self::Fanin,
        }
    }
}

/// A candidate rule referencing indices into a `&[WeightedPairRelation]` slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SoftCandidateRule {
    /// Soft ensemble rule topology (`Chain`, `Star`, `Fanout`, `Fanin`, or `DiagProj`).
    pub topology: SoftRuleTopology,
    /// Target head relation identifier.
    pub head_rel_idx: RelId,
    /// Index of the left body relation in the relations slice.
    pub left_idx: usize,
    /// Index of the right body relation in the relations slice (unused for [`SoftRuleTopology::DiagProj`]).
    pub right_idx: usize,
    /// Left body relation identifier.
    pub left_rel_idx: RelId,
    /// Right body relation identifier.
    pub right_rel_idx: RelId,
}

impl SoftCandidateRule {
    /// Construct a diagonal existential projection rule `H(X, X) :- L(X, Y)`.
    pub const fn diag_proj(head_rel_idx: RelId, left_idx: usize, left_rel_idx: RelId) -> Self {
        Self {
            topology: SoftRuleTopology::DiagProj,
            head_rel_idx,
            left_idx,
            right_idx: left_idx,
            left_rel_idx,
            right_rel_idx: left_rel_idx,
        }
    }
}

/// Enumerate all `4 * C * C` canonical 2-body candidate rules over `relations`.
pub fn enumerate_soft_candidate_rules(
    head_rel_idx: RelId,
    relations: &[WeightedPairRelation],
) -> Vec<SoftCandidateRule> {
    let c = relations.len();
    let mut rules = Vec::with_capacity(4 * c * c);
    for topology in Topology::ALL {
        let soft_topology = SoftRuleTopology::from(topology);
        for (left_idx, left_rel) in relations.iter().enumerate() {
            for (right_idx, right_rel) in relations.iter().enumerate() {
                rules.push(SoftCandidateRule {
                    topology: soft_topology,
                    head_rel_idx,
                    left_idx,
                    right_idx,
                    left_rel_idx: left_rel.rel_id,
                    right_rel_idx: right_rel.rel_id,
                });
            }
        }
    }
    rules
}

/// Enumerate all `4 * C * C` binary 2-body rules plus `C` diagonal existential
/// projection rules (`H(X, X) :- L(X, Y)`), yielding `4 * C * C + C` candidates.
pub fn enumerate_soft_candidate_rules_with_diag_proj(
    head_rel_idx: RelId,
    relations: &[WeightedPairRelation],
) -> Vec<SoftCandidateRule> {
    let mut rules = enumerate_soft_candidate_rules(head_rel_idx, relations);
    rules.reserve(relations.len());
    for (left_idx, left_rel) in relations.iter().enumerate() {
        rules.push(SoftCandidateRule::diag_proj(
            head_rel_idx,
            left_idx,
            left_rel.rel_id,
        ));
    }
    rules
}

/// Weighted Noisy-OR ensemble of candidate rules parameterized by unconstrained logits.
///
/// Each rule weight is `theta_r = sigmoid(rule_logits[r]) ∈ (0, 1)`.
#[derive(Debug, Clone, PartialEq)]
pub struct SoftRuleEnsemble {
    /// Candidate rules included in the ensemble.
    pub rules: Vec<SoftCandidateRule>,
    /// Unconstrained logits (one per rule); mapped to `(0, 1)` via logistic sigmoid.
    pub rule_logits: Vec<f64>,
    /// Non-negative L1 sparsity penalty applied to `sum_r theta_r`.
    pub l1_penalty: f64,
}

/// Forward values and exact reverse-mode gradients for a [`SoftRuleEnsemble`]
/// with respect to an arbitrary upstream cotangent `∂L / ∂pred[q]`.
#[derive(Debug, Clone, PartialEq)]
pub struct SoftEnsembleVjp {
    /// Predicted Noisy-OR probability for each query in `[0.0, 1.0]`.
    pub predictions: Vec<f64>,
    /// Activated rule weights `theta_r = sigmoid(rule_logits[r])`.
    pub rule_weights: Vec<f64>,
    /// Exact partial derivatives `∂L / ∂theta_r` (including `l1_penalty` if non-zero).
    pub grad_rule_weights: Vec<f64>,
    /// Exact partial derivatives `∂L / ∂rule_logits[r]`.
    pub grad_rule_logits: Vec<f64>,
    /// Exact partial derivatives `∂L / ∂relations[rel].facts[row].prob`.
    pub grad_fact_probs: Vec<Vec<f64>>,
}

/// Forward values and exact reverse-mode gradients for a [`SoftRuleEnsemble`].
#[derive(Debug, Clone, PartialEq)]
pub struct SoftEnsembleGradients {
    /// Total scalar objective `bce_loss + l1_loss`.
    pub loss: f64,
    /// Mean smoothed binary cross-entropy loss across queries.
    pub bce_loss: f64,
    /// L1 sparsity regularization term `l1_penalty * sum_r theta_r`.
    pub l1_loss: f64,
    /// Predicted Noisy-OR probability for each query in `[0.0, 1.0]`.
    pub predictions: Vec<f64>,
    /// Activated rule weights `theta_r = sigmoid(rule_logits[r])`.
    pub rule_weights: Vec<f64>,
    /// Exact partial derivatives `∂L / ∂theta_r`.
    pub grad_rule_weights: Vec<f64>,
    /// Exact partial derivatives `∂L / ∂rule_logits[r]`.
    pub grad_rule_logits: Vec<f64>,
    /// Exact partial derivatives `∂L / ∂relations[rel].facts[row].prob`.
    pub grad_fact_probs: Vec<Vec<f64>>,
}

/// Hyperparameters for end-to-end soft rule ensemble training via [`fit_soft_rule_ensemble`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftEnsembleTrainConfig {
    /// Differentiable semantics for body conjunctions and witness disjunctions.
    pub semantics: SoftLogicSemantics,
    /// Adam optimizer step size (must be finite and `> 0.0`).
    pub learning_rate: f64,
    /// Number of Adam optimization steps.
    pub steps: usize,
    /// Non-negative L1 sparsity penalty on rule weights `theta_r`.
    pub l1_penalty: f64,
}

/// Output of [`fit_soft_rule_ensemble`].
#[derive(Debug, Clone, PartialEq)]
pub struct SoftEnsembleFitResult {
    /// Trained rule ensemble with learned logits.
    pub ensemble: SoftRuleEnsemble,
    /// Objective value before optimization.
    pub initial_loss: f64,
    /// Objective value after optimization.
    pub final_loss: f64,
    /// Final rule weights `theta_r = sigmoid(ensemble.rule_logits[r])`.
    pub rule_weights: Vec<f64>,
}

/// Score all `4 * C * C` candidate `(topology, L, R)` rules over continuous
/// probabilistic relations on CPU.
pub fn score_soft_candidate_rules(
    head_rel_idx: RelId,
    relations: &[WeightedPairRelation],
    positives: &[(u64, u64)],
    negatives: &[(u64, u64)],
    config: SoftScoringConfig,
) -> Result<SoftScoringResult> {
    config.semantics.validate()?;
    validate_relations(relations)?;

    let c = relations.len();
    let candidate_count = u32::try_from(c)
        .map_err(|_| XlogError::Execution("soft_ilp: candidate_count exceeds u32::MAX".into()))?;
    let positive_count = u32::try_from(positives.len())
        .map_err(|_| XlogError::Execution("soft_ilp: positive_count exceeds u32::MAX".into()))?;
    let negative_count = u32::try_from(negatives.len())
        .map_err(|_| XlogError::Execution("soft_ilp: negative_count exceeds u32::MAX".into()))?;

    if c == 0 || config.k_per_topology == 0 || (positives.is_empty() && negatives.is_empty()) {
        return Ok(SoftScoringResult {
            candidates: Vec::new(),
            total_scored: 0,
            candidate_count,
            positive_count,
            negative_count,
        });
    }

    let n_slots = 4usize
        .checked_mul(c)
        .and_then(|v| v.checked_mul(c))
        .ok_or_else(|| XlogError::Execution("soft_ilp: total_scored overflow".into()))?;
    let total_scored = u32::try_from(n_slots)
        .map_err(|_| XlogError::Execution("soft_ilp: total_scored exceeds u32::MAX".into()))?;

    let mut pos_soft = vec![0.0f64; n_slots];
    let mut neg_soft = vec![0.0f64; n_slots];
    let mut mean_bce = vec![0.0f64; n_slots];
    let total_queries = (positives.len() + negatives.len()) as f64;

    for (topo_idx, topology) in Topology::ALL.iter().copied().enumerate() {
        for (l_idx, left_rel) in relations.iter().enumerate() {
            for (r_idx, right_rel) in relations.iter().enumerate() {
                let mut sum_pos = 0.0f64;
                let mut sum_neg = 0.0f64;
                let mut sum_bce = 0.0f64;

                for &(qx, qy) in positives {
                    let p = eval_rule_query_forward(
                        topology.into(),
                        &left_rel.facts,
                        &right_rel.facts,
                        qx,
                        qy,
                        config.semantics,
                    );
                    sum_pos += p;
                    sum_bce += smoothed_bce_loss(p, 1.0);
                }
                for &(qx, qy) in negatives {
                    let p = eval_rule_query_forward(
                        topology.into(),
                        &left_rel.facts,
                        &right_rel.facts,
                        qx,
                        qy,
                        config.semantics,
                    );
                    sum_neg += p;
                    sum_bce += smoothed_bce_loss(p, 0.0);
                }

                let slot = topo_idx * (c * c) + l_idx * c + r_idx;
                pos_soft[slot] = sum_pos;
                neg_soft[slot] = sum_neg;
                mean_bce[slot] = if total_queries > 0.0 {
                    sum_bce / total_queries
                } else {
                    0.0
                };
            }
        }
    }

    let rel_ids: Vec<RelId> = relations.iter().map(|r| r.rel_id).collect();
    let candidates = rank_soft_candidates_per_topology(
        head_rel_idx,
        &rel_ids,
        &pos_soft,
        &neg_soft,
        &mean_bce,
        positive_count,
        config.k_per_topology,
    );

    Ok(SoftScoringResult {
        candidates,
        total_scored,
        candidate_count,
        positive_count,
        negative_count,
    })
}

/// Score all `4 * C * C` candidate rules on GPU using `ilp_soft_score_f64` and
/// apply the identical deterministic per-topology ranking as [`score_soft_candidate_rules`].
#[cfg(feature = "cuda")]
pub fn induce_soft_gpu(
    provider: &CudaKernelProvider,
    request: &InduceSoftGpuRequest<'_>,
) -> Result<SoftScoringResult> {
    let cuda_semantics = request.config.semantics.to_cuda()?;
    let c = request.candidates.len();
    let candidate_count = u32::try_from(c).map_err(|_| {
        XlogError::Execution("induce_soft_gpu: candidate_count exceeds u32::MAX".into())
    })?;
    if c == 0 {
        return Ok(SoftScoringResult::default());
    }

    let pos_count = request.positives.cached_row_count().ok_or_else(|| {
        XlogError::Execution("induce_soft_gpu: positives buffer missing cached row count".into())
    })?;
    let neg_count = match request.negatives {
        Some(neg) => neg.cached_row_count().ok_or_else(|| {
            XlogError::Execution(
                "induce_soft_gpu: negatives buffer missing cached row count".into(),
            )
        })?,
        None => 0,
    };

    if request.config.k_per_topology == 0 || (pos_count == 0 && neg_count == 0) {
        return Ok(SoftScoringResult {
            candidates: Vec::new(),
            total_scored: 0,
            candidate_count,
            positive_count: pos_count,
            negative_count: neg_count,
        });
    }

    let empty_neg_holder: Option<CudaBuffer> = if request.negatives.is_none() {
        let pair_schema = Schema::new(vec![
            ("arg0".to_string(), ScalarType::U64),
            ("arg1".to_string(), ScalarType::U64),
        ]);
        Some(provider.create_empty_buffer(pair_schema)?)
    } else {
        None
    };
    let negatives: &CudaBuffer = match request.negatives {
        Some(buf) => buf,
        None => empty_neg_holder
            .as_ref()
            .expect("empty_neg_holder populated when negatives is None"),
    };

    let candidate_buffers: Vec<&CudaBuffer> = request.candidates.iter().map(|(_, b)| *b).collect();
    let scores = provider.ilp_soft_score_f64(
        &candidate_buffers,
        request.positives,
        negatives,
        cuda_semantics,
    )?;

    let total_scored = 4u32
        .checked_mul(candidate_count)
        .and_then(|v| v.checked_mul(candidate_count))
        .ok_or_else(|| XlogError::Execution("induce_soft_gpu: total_scored overflow".into()))?;
    let rel_ids: Vec<RelId> = request.candidates.iter().map(|(rid, _)| *rid).collect();
    let candidates = rank_soft_candidates_per_topology(
        request.head_rel_idx,
        &rel_ids,
        &scores.pos_soft_covered,
        &scores.neg_soft_covered,
        &scores.mean_bce,
        pos_count,
        request.config.k_per_topology,
    );

    Ok(SoftScoringResult {
        candidates,
        total_scored,
        candidate_count,
        positive_count: pos_count,
        negative_count: neg_count,
    })
}

/// GPU-resident request for [`evaluate_ensemble_vjp_device_gpu`].
#[cfg(feature = "cuda")]
pub struct EvaluateEnsembleVjpGpuRequest<'a> {
    /// Candidate binary relations with schema `(U64, U64, F64)` (`arg0, arg1, prob`).
    pub candidate_buffers: &'a [&'a CudaBuffer],
    /// Query pairs with schema `(U64, U64)` (`arg0, arg1`) and populated `cached_row_count()`.
    pub queries: &'a CudaBuffer,
    /// Upstream loss cotangents `∂L / ∂pred[q]` on GPU (`len == num_queries`).
    pub upstream_grad_pred: &'a TrackedCudaSlice<f64>,
    /// Candidate rules defining the ensemble.
    pub rules: &'a [SoftCandidateRule],
    /// Rule logits on GPU (`len == rules.len()`).
    pub rule_logits: &'a TrackedCudaSlice<f64>,
    /// Differentiable conjunction/disjunction semantics.
    pub semantics: SoftLogicSemantics,
    /// Non-negative L1 penalty added to `grad_rule_weights` before the sigmoid Jacobian.
    pub l1_penalty: f64,
}

#[cfg(feature = "cuda")]
fn encode_soft_rules(rules: &[SoftCandidateRule]) -> Result<(Vec<u32>, Vec<u32>, Vec<u32>)> {
    let mut rule_topologies = Vec::with_capacity(rules.len());
    let mut rule_left_idx = Vec::with_capacity(rules.len());
    let mut rule_right_idx = Vec::with_capacity(rules.len());
    for (r_idx, rule) in rules.iter().enumerate() {
        let left = u32::try_from(rule.left_idx).map_err(|_| {
            XlogError::Execution(format!(
                "soft_ilp: rule[{r_idx}] left_idx {} exceeds u32::MAX",
                rule.left_idx
            ))
        })?;
        let right = u32::try_from(rule.right_idx).map_err(|_| {
            XlogError::Execution(format!(
                "soft_ilp: rule[{r_idx}] right_idx {} exceeds u32::MAX",
                rule.right_idx
            ))
        })?;
        rule_topologies.push(rule.topology.kernel_tag());
        rule_left_idx.push(left);
        rule_right_idx.push(right);
    }
    Ok((rule_topologies, rule_left_idx, rule_right_idx))
}

#[cfg(feature = "cuda")]
fn upload_soft_relations_and_pairs(
    provider: &CudaKernelProvider,
    relations: &[WeightedPairRelation],
    query_pairs: &[(u64, u64)],
) -> Result<(Vec<CudaBuffer>, CudaBuffer)> {
    let fact_schema = Schema::new(vec![
        ("arg0".to_string(), ScalarType::U64),
        ("arg1".to_string(), ScalarType::U64),
        ("prob".to_string(), ScalarType::F64),
    ]);
    let mut owned_rels = Vec::with_capacity(relations.len());
    for rel in relations {
        if rel.facts.is_empty() {
            owned_rels.push(provider.create_empty_buffer(fact_schema.clone())?);
            continue;
        }
        let mut col0 = Vec::with_capacity(rel.facts.len() * 8);
        let mut col1 = Vec::with_capacity(rel.facts.len() * 8);
        let mut col2 = Vec::with_capacity(rel.facts.len() * 8);
        for fact in &rel.facts {
            col0.extend_from_slice(&fact.arg0.to_le_bytes());
            col1.extend_from_slice(&fact.arg1.to_le_bytes());
            col2.extend_from_slice(&fact.prob.to_le_bytes());
        }
        owned_rels
            .push(provider.create_buffer_from_slices(&[&col0, &col1, &col2], fact_schema.clone())?);
    }

    let query_schema = Schema::new(vec![
        ("arg0".to_string(), ScalarType::U64),
        ("arg1".to_string(), ScalarType::U64),
    ]);
    let queries_buf = if query_pairs.is_empty() {
        provider.create_empty_buffer(query_schema)?
    } else {
        let mut q0 = Vec::with_capacity(query_pairs.len() * 8);
        let mut q1 = Vec::with_capacity(query_pairs.len() * 8);
        for &(a0, a1) in query_pairs {
            q0.extend_from_slice(&a0.to_le_bytes());
            q1.extend_from_slice(&a1.to_le_bytes());
        }
        provider.create_buffer_from_slices(&[&q0, &q1], query_schema)?
    };

    Ok((owned_rels, queries_buf))
}

/// Evaluate a [`SoftRuleEnsemble`] and compute exact reverse-mode VJP gradients
/// entirely on GPU with zero device-to-host transfers.
#[cfg(feature = "cuda")]
pub fn evaluate_ensemble_vjp_device_gpu(
    provider: &CudaKernelProvider,
    request: &EvaluateEnsembleVjpGpuRequest<'_>,
) -> Result<IlpSoftEnsembleVjpDevice> {
    let cuda_semantics = request.semantics.to_cuda()?;
    let (rule_topologies, rule_left_idx, rule_right_idx) = encode_soft_rules(request.rules)?;
    provider.ilp_soft_ensemble_vjp_device_f64(&IlpSoftEnsembleVjpRequest {
        candidate_buffers: request.candidate_buffers,
        queries: request.queries,
        upstream_grad_pred: request.upstream_grad_pred,
        rule_topologies: &rule_topologies,
        rule_left_idx: &rule_left_idx,
        rule_right_idx: &rule_right_idx,
        rule_logits: request.rule_logits,
        semantics: cuda_semantics,
        l1_penalty: request.l1_penalty,
    })
}

/// GPU-resident request for [`fit_soft_rule_ensemble_device_gpu`].
#[cfg(feature = "cuda")]
pub struct FitSoftEnsembleGpuRequest<'a> {
    /// Candidate binary relations with schema `(U64, U64, F64)` (`arg0, arg1, prob`).
    pub candidate_buffers: &'a [&'a CudaBuffer],
    /// Query pairs with schema `(U64, U64)` (`arg0, arg1`) and populated `cached_row_count()`.
    pub queries: &'a CudaBuffer,
    /// Query truth labels in `[0.0, 1.0]` on GPU (`len == num_queries`).
    pub query_labels: &'a TrackedCudaSlice<f64>,
    /// Candidate rules defining the ensemble.
    pub rules: &'a [SoftCandidateRule],
    /// Initial rule logits on GPU (`len == rules.len()`); never mutated in place.
    pub initial_rule_logits: &'a TrackedCudaSlice<f64>,
    /// Adam optimization and semantics configuration.
    pub config: SoftEnsembleTrainConfig,
}

/// Optimize rule logits of a [`SoftRuleEnsemble`] end-to-end on GPU with zero
/// device-to-host transfers across all Adam steps.
#[cfg(feature = "cuda")]
pub fn fit_soft_rule_ensemble_device_gpu(
    provider: &CudaKernelProvider,
    request: &FitSoftEnsembleGpuRequest<'_>,
) -> Result<IlpSoftEnsembleFitDevice> {
    let cuda_semantics = request.config.semantics.to_cuda()?;
    let (rule_topologies, rule_left_idx, rule_right_idx) = encode_soft_rules(request.rules)?;
    provider.ilp_soft_ensemble_fit_device_f64(&IlpSoftEnsembleFitRequest {
        candidate_buffers: request.candidate_buffers,
        queries: request.queries,
        query_labels: request.query_labels,
        rule_topologies: &rule_topologies,
        rule_left_idx: &rule_left_idx,
        rule_right_idx: &rule_right_idx,
        initial_rule_logits: request.initial_rule_logits,
        semantics: cuda_semantics,
        learning_rate: request.config.learning_rate,
        steps: request.config.steps,
        l1_penalty: request.config.l1_penalty,
    })
}

/// GPU-accelerated equivalent of [`fit_soft_rule_ensemble`] for host-slice inputs.
///
/// Uploads relations, labeled queries, and initial logits once, runs all Adam
/// steps on GPU with zero intermediate D2H transfers via
/// [`fit_soft_rule_ensemble_device_gpu`], and downloads the final logits,
/// weights, and scalar losses.
#[cfg(feature = "cuda")]
pub fn fit_soft_rule_ensemble_gpu(
    provider: &CudaKernelProvider,
    relations: &[WeightedPairRelation],
    queries: &[LabeledPairQuery],
    candidate_rules: Vec<SoftCandidateRule>,
    initial_logits: Option<Vec<f64>>,
    config: SoftEnsembleTrainConfig,
) -> Result<SoftEnsembleFitResult> {
    config.semantics.validate()?;
    validate_relations(relations)?;
    validate_queries(queries)?;
    if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        return Err(XlogError::Execution(format!(
            "soft_ilp: learning_rate must be finite and > 0, got {}",
            config.learning_rate
        )));
    }
    if !config.l1_penalty.is_finite() || config.l1_penalty < 0.0 {
        return Err(XlogError::Execution(format!(
            "soft_ilp: l1_penalty must be finite and >= 0, got {}",
            config.l1_penalty
        )));
    }
    let m = candidate_rules.len();
    let rule_logits = match initial_logits {
        Some(logits) => {
            if logits.len() != m {
                return Err(XlogError::Execution(format!(
                    "soft_ilp: initial_logits length {} != candidate_rules length {}",
                    logits.len(),
                    m
                )));
            }
            logits
        }
        None => vec![-1.0f64; m],
    };
    let mut ensemble = SoftRuleEnsemble {
        rules: candidate_rules,
        rule_logits,
        l1_penalty: config.l1_penalty,
    };
    validate_ensemble(&ensemble, relations.len())?;

    let query_pairs: Vec<(u64, u64)> = queries.iter().map(|q| (q.arg0, q.arg1)).collect();
    let labels_host: Vec<f64> = queries.iter().map(|q| q.label).collect();
    let (owned_rels, queries_buf) =
        upload_soft_relations_and_pairs(provider, relations, &query_pairs)?;

    let device = provider.device().inner();
    let mut d_labels = provider.memory().alloc::<f64>(labels_host.len())?;
    if !labels_host.is_empty() {
        device
            .htod_sync_copy_into(&labels_host, &mut d_labels)
            .map_err(|e| XlogError::Kernel(format!("soft_ilp: h2d query_labels: {e}")))?;
    }
    let mut d_init_logits = provider.memory().alloc::<f64>(m)?;
    if m > 0 {
        device
            .htod_sync_copy_into(&ensemble.rule_logits, &mut d_init_logits)
            .map_err(|e| XlogError::Kernel(format!("soft_ilp: h2d initial_rule_logits: {e}")))?;
    }

    let rel_refs: Vec<&CudaBuffer> = owned_rels.iter().collect();
    let dev_out = fit_soft_rule_ensemble_device_gpu(
        provider,
        &FitSoftEnsembleGpuRequest {
            candidate_buffers: &rel_refs,
            queries: &queries_buf,
            query_labels: &d_labels,
            rules: &ensemble.rules,
            initial_rule_logits: &d_init_logits,
            config,
        },
    )?;

    provider.device().synchronize()?;
    let mut final_logits = vec![0.0f64; m];
    let mut rule_weights = vec![0.0f64; m];
    if m > 0 {
        device
            .dtoh_sync_copy_into(&dev_out.rule_logits, &mut final_logits)
            .map_err(|e| XlogError::Kernel(format!("soft_ilp: d2h rule_logits: {e}")))?;
        device
            .dtoh_sync_copy_into(&dev_out.rule_weights, &mut rule_weights)
            .map_err(|e| XlogError::Kernel(format!("soft_ilp: d2h rule_weights: {e}")))?;
    }
    let mut init_loss_host = [0.0f64; 1];
    let mut final_loss_host = [0.0f64; 1];
    device
        .dtoh_sync_copy_into(&dev_out.initial_loss, &mut init_loss_host)
        .map_err(|e| XlogError::Kernel(format!("soft_ilp: d2h initial_loss: {e}")))?;
    device
        .dtoh_sync_copy_into(&dev_out.final_loss, &mut final_loss_host)
        .map_err(|e| XlogError::Kernel(format!("soft_ilp: d2h final_loss: {e}")))?;

    ensemble.rule_logits = final_logits;
    Ok(SoftEnsembleFitResult {
        ensemble,
        initial_loss: init_loss_host[0],
        final_loss: final_loss_host[0],
        rule_weights,
    })
}

/// GPU-accelerated equivalent of [`evaluate_ensemble_vjp`] for host-slice inputs.
///
/// Uploads relation facts, queries, logits, and upstream cotangents to GPU,
/// executes the batched CUDA VJP kernels via [`evaluate_ensemble_vjp_device_gpu`],
/// and downloads the resulting predictions and gradients.
#[cfg(feature = "cuda")]
pub fn evaluate_ensemble_vjp_gpu(
    provider: &CudaKernelProvider,
    relations: &[WeightedPairRelation],
    query_pairs: &[(u64, u64)],
    ensemble: &SoftRuleEnsemble,
    semantics: SoftLogicSemantics,
    upstream_grad_pred: &[f64],
) -> Result<SoftEnsembleVjp> {
    semantics.validate()?;
    validate_relations(relations)?;
    validate_ensemble(ensemble, relations.len())?;
    if upstream_grad_pred.len() != query_pairs.len() {
        return Err(XlogError::Execution(format!(
            "soft_ilp: upstream_grad_pred length {} != query_pairs length {}",
            upstream_grad_pred.len(),
            query_pairs.len()
        )));
    }
    for (q_idx, &g) in upstream_grad_pred.iter().enumerate() {
        if !g.is_finite() {
            return Err(XlogError::Execution(format!(
                "soft_ilp: upstream_grad_pred[{q_idx}] must be finite, got {g}"
            )));
        }
    }

    let (owned_rels, queries_buf) =
        upload_soft_relations_and_pairs(provider, relations, query_pairs)?;

    let device = provider.device().inner();
    let mut d_upstream = provider.memory().alloc::<f64>(upstream_grad_pred.len())?;
    if !upstream_grad_pred.is_empty() {
        device
            .htod_sync_copy_into(upstream_grad_pred, &mut d_upstream)
            .map_err(|e| XlogError::Kernel(format!("soft_ilp: h2d upstream_grad_pred: {e}")))?;
    }
    let mut d_logits = provider.memory().alloc::<f64>(ensemble.rule_logits.len())?;
    if !ensemble.rule_logits.is_empty() {
        device
            .htod_sync_copy_into(&ensemble.rule_logits, &mut d_logits)
            .map_err(|e| XlogError::Kernel(format!("soft_ilp: h2d rule_logits: {e}")))?;
    }

    let rel_refs: Vec<&CudaBuffer> = owned_rels.iter().collect();
    let dev_out = evaluate_ensemble_vjp_device_gpu(
        provider,
        &EvaluateEnsembleVjpGpuRequest {
            candidate_buffers: &rel_refs,
            queries: &queries_buf,
            upstream_grad_pred: &d_upstream,
            rules: &ensemble.rules,
            rule_logits: &d_logits,
            semantics,
            l1_penalty: ensemble.l1_penalty,
        },
    )?;

    provider.device().synchronize()?;
    let mut predictions = vec![0.0f64; query_pairs.len()];
    if !predictions.is_empty() {
        device
            .dtoh_sync_copy_into(&dev_out.predictions, &mut predictions)
            .map_err(|e| XlogError::Kernel(format!("soft_ilp: d2h predictions: {e}")))?;
    }
    let m = ensemble.rules.len();
    let mut rule_weights = vec![0.0f64; m];
    let mut grad_rule_weights = vec![0.0f64; m];
    let mut grad_rule_logits = vec![0.0f64; m];
    if m > 0 {
        device
            .dtoh_sync_copy_into(&dev_out.rule_weights, &mut rule_weights)
            .map_err(|e| XlogError::Kernel(format!("soft_ilp: d2h rule_weights: {e}")))?;
        device
            .dtoh_sync_copy_into(&dev_out.grad_rule_weights, &mut grad_rule_weights)
            .map_err(|e| XlogError::Kernel(format!("soft_ilp: d2h grad_rule_weights: {e}")))?;
        device
            .dtoh_sync_copy_into(&dev_out.grad_rule_logits, &mut grad_rule_logits)
            .map_err(|e| XlogError::Kernel(format!("soft_ilp: d2h grad_rule_logits: {e}")))?;
    }
    let total_facts = dev_out.grad_fact_probs.len();
    let mut flat_fact_grads = vec![0.0f64; total_facts];
    if total_facts > 0 {
        device
            .dtoh_sync_copy_into(&dev_out.grad_fact_probs, &mut flat_fact_grads)
            .map_err(|e| XlogError::Kernel(format!("soft_ilp: d2h grad_fact_probs: {e}")))?;
    }
    let mut grad_fact_probs = Vec::with_capacity(relations.len());
    for r_idx in 0..relations.len() {
        let start = dev_out.relation_offsets[r_idx] as usize;
        let end = dev_out.relation_offsets[r_idx + 1] as usize;
        grad_fact_probs.push(flat_fact_grads[start..end].to_vec());
    }

    Ok(SoftEnsembleVjp {
        predictions,
        rule_weights,
        grad_rule_weights,
        grad_rule_logits,
        grad_fact_probs,
    })
}

/// Evaluate a [`SoftRuleEnsemble`] across `(arg0, arg1)` query pairs and propagate
/// an arbitrary upstream cotangent `upstream_grad_pred[q] = ∂L / ∂pred[q]` backward
/// into rule weights, rule logits, and every input fact probability `∂L / ∂p_fact`.
///
/// If `ensemble.l1_penalty > 0.0`, the L1 penalty derivative is added to
/// `grad_rule_weights` before applying the sigmoid Jacobian; set `l1_penalty = 0.0`
/// for pure downstream VJP composition.
pub fn evaluate_ensemble_vjp(
    relations: &[WeightedPairRelation],
    query_pairs: &[(u64, u64)],
    ensemble: &SoftRuleEnsemble,
    semantics: SoftLogicSemantics,
    upstream_grad_pred: &[f64],
) -> Result<SoftEnsembleVjp> {
    semantics.validate()?;
    validate_relations(relations)?;
    validate_ensemble(ensemble, relations.len())?;
    if upstream_grad_pred.len() != query_pairs.len() {
        return Err(XlogError::Execution(format!(
            "soft_ilp: upstream_grad_pred length {} != query_pairs length {}",
            upstream_grad_pred.len(),
            query_pairs.len()
        )));
    }
    for (q_idx, &g) in upstream_grad_pred.iter().enumerate() {
        if !g.is_finite() {
            return Err(XlogError::Execution(format!(
                "soft_ilp: upstream_grad_pred[{q_idx}] must be finite, got {g}"
            )));
        }
    }

    let m = ensemble.rules.len();
    let rule_weights: Vec<f64> = ensemble.rule_logits.iter().map(|&z| sigmoid(z)).collect();
    let mut grad_rule_weights = vec![0.0f64; m];
    let mut grad_fact_probs: Vec<Vec<f64>> = relations
        .iter()
        .map(|rel| vec![0.0f64; rel.facts.len()])
        .collect();

    let mut predictions = Vec::with_capacity(query_pairs.len());
    let mut activations = vec![0.0f64; m];
    let mut contributions = vec![0.0f64; m];

    for (&(arg0, arg1), &grad_pred) in query_pairs.iter().zip(upstream_grad_pred.iter()) {
        for (r_idx, rule) in ensemble.rules.iter().enumerate() {
            let a = eval_rule_query_forward(
                rule.topology,
                &relations[rule.left_idx].facts,
                &relations[rule.right_idx].facts,
                arg0,
                arg1,
                semantics,
            );
            activations[r_idx] = a;
            contributions[r_idx] = rule_weights[r_idx] * a;
        }

        let pred = noisy_or_forward(&contributions);
        predictions.push(pred);

        if grad_pred != 0.0 {
            let grad_contrib = noisy_or_backward(&contributions, grad_pred);
            for (r_idx, rule) in ensemble.rules.iter().enumerate() {
                let g_c = grad_contrib[r_idx];
                grad_rule_weights[r_idx] += g_c * activations[r_idx];
                let grad_a = g_c * rule_weights[r_idx];
                if grad_a != 0.0 {
                    backprop_rule_query(
                        rule.topology,
                        rule.left_idx,
                        rule.right_idx,
                        relations,
                        arg0,
                        arg1,
                        semantics,
                        grad_a,
                        &mut grad_fact_probs,
                    );
                }
            }
        }
    }

    let mut grad_rule_logits = Vec::with_capacity(m);
    for r_idx in 0..m {
        grad_rule_weights[r_idx] += ensemble.l1_penalty;
        let w = rule_weights[r_idx];
        grad_rule_logits.push(grad_rule_weights[r_idx] * w * (1.0 - w));
    }

    Ok(SoftEnsembleVjp {
        predictions,
        rule_weights,
        grad_rule_weights,
        grad_rule_logits,
        grad_fact_probs,
    })
}

/// Evaluate a [`SoftRuleEnsemble`] across labeled queries and compute exact
/// reverse-mode gradients with respect to rule weights, rule logits, and every
/// input fact probability.
pub fn evaluate_ensemble_and_grads(
    relations: &[WeightedPairRelation],
    queries: &[LabeledPairQuery],
    ensemble: &SoftRuleEnsemble,
    semantics: SoftLogicSemantics,
) -> Result<SoftEnsembleGradients> {
    semantics.validate()?;
    validate_relations(relations)?;
    validate_queries(queries)?;
    validate_ensemble(ensemble, relations.len())?;

    let m = ensemble.rules.len();
    let rule_weights: Vec<f64> = ensemble.rule_logits.iter().map(|&z| sigmoid(z)).collect();
    let mut grad_rule_weights = vec![0.0f64; m];
    let mut grad_fact_probs: Vec<Vec<f64>> = relations
        .iter()
        .map(|rel| vec![0.0f64; rel.facts.len()])
        .collect();

    let mut predictions = Vec::with_capacity(queries.len());
    let mut sum_bce = 0.0f64;
    let inv_n = if queries.is_empty() {
        0.0
    } else {
        1.0 / (queries.len() as f64)
    };

    let mut activations = vec![0.0f64; m];
    let mut contributions = vec![0.0f64; m];

    for query in queries {
        for (r_idx, rule) in ensemble.rules.iter().enumerate() {
            let a = eval_rule_query_forward(
                rule.topology,
                &relations[rule.left_idx].facts,
                &relations[rule.right_idx].facts,
                query.arg0,
                query.arg1,
                semantics,
            );
            activations[r_idx] = a;
            contributions[r_idx] = rule_weights[r_idx] * a;
        }

        let pred = noisy_or_forward(&contributions);
        predictions.push(pred);
        sum_bce += smoothed_bce_loss(pred, query.label);

        let grad_pred = inv_n * smoothed_bce_grad(pred, query.label);
        let grad_contrib = noisy_or_backward(&contributions, grad_pred);

        for (r_idx, rule) in ensemble.rules.iter().enumerate() {
            let g_c = grad_contrib[r_idx];
            grad_rule_weights[r_idx] += g_c * activations[r_idx];
            let grad_a = g_c * rule_weights[r_idx];
            if grad_a != 0.0 {
                backprop_rule_query(
                    rule.topology,
                    rule.left_idx,
                    rule.right_idx,
                    relations,
                    query.arg0,
                    query.arg1,
                    semantics,
                    grad_a,
                    &mut grad_fact_probs,
                );
            }
        }
    }

    let bce_loss = if queries.is_empty() {
        0.0
    } else {
        sum_bce * inv_n
    };
    let l1_loss = ensemble.l1_penalty * rule_weights.iter().sum::<f64>();
    let loss = bce_loss + l1_loss;

    let mut grad_rule_logits = Vec::with_capacity(m);
    for r_idx in 0..m {
        grad_rule_weights[r_idx] += ensemble.l1_penalty;
        let w = rule_weights[r_idx];
        grad_rule_logits.push(grad_rule_weights[r_idx] * w * (1.0 - w));
    }

    Ok(SoftEnsembleGradients {
        loss,
        bce_loss,
        l1_loss,
        predictions,
        rule_weights,
        grad_rule_weights,
        grad_rule_logits,
        grad_fact_probs,
    })
}

/// Optimize rule logits of a [`SoftRuleEnsemble`] using Adam over the
/// differentiable smoothed BCE + L1 objective.
pub fn fit_soft_rule_ensemble(
    relations: &[WeightedPairRelation],
    queries: &[LabeledPairQuery],
    candidate_rules: Vec<SoftCandidateRule>,
    initial_logits: Option<Vec<f64>>,
    config: SoftEnsembleTrainConfig,
) -> Result<SoftEnsembleFitResult> {
    config.semantics.validate()?;
    if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        return Err(XlogError::Execution(format!(
            "soft_ilp: learning_rate must be finite and > 0, got {}",
            config.learning_rate
        )));
    }
    if !config.l1_penalty.is_finite() || config.l1_penalty < 0.0 {
        return Err(XlogError::Execution(format!(
            "soft_ilp: l1_penalty must be finite and >= 0, got {}",
            config.l1_penalty
        )));
    }

    let m = candidate_rules.len();
    let rule_logits = match initial_logits {
        Some(logits) => {
            if logits.len() != m {
                return Err(XlogError::Execution(format!(
                    "soft_ilp: initial_logits length {} != candidate_rules length {}",
                    logits.len(),
                    m
                )));
            }
            logits
        }
        None => vec![-1.0f64; m],
    };

    let mut ensemble = SoftRuleEnsemble {
        rules: candidate_rules,
        rule_logits,
        l1_penalty: config.l1_penalty,
    };

    let first_eval = evaluate_ensemble_and_grads(relations, queries, &ensemble, config.semantics)?;
    let initial_loss = first_eval.loss;
    let mut last_grad = first_eval.grad_rule_logits;

    let mut m_vec = vec![0.0f64; m];
    let mut v_vec = vec![0.0f64; m];
    let beta1 = 0.9f64;
    let beta2 = 0.999f64;
    let adam_eps = 1e-8f64;

    for step in 1..=config.steps {
        let b1_corr = 1.0 - beta1.powi(step as i32);
        let b2_corr = 1.0 - beta2.powi(step as i32);
        for i in 0..m {
            let g = last_grad[i];
            m_vec[i] = beta1 * m_vec[i] + (1.0 - beta1) * g;
            v_vec[i] = beta2 * v_vec[i] + (1.0 - beta2) * g * g;
            let m_hat = m_vec[i] / b1_corr;
            let v_hat = v_vec[i] / b2_corr;
            ensemble.rule_logits[i] -= config.learning_rate * m_hat / (v_hat.sqrt() + adam_eps);
        }
        let next_eval =
            evaluate_ensemble_and_grads(relations, queries, &ensemble, config.semantics)?;
        last_grad = next_eval.grad_rule_logits;
    }

    let final_eval = evaluate_ensemble_and_grads(relations, queries, &ensemble, config.semantics)?;
    Ok(SoftEnsembleFitResult {
        ensemble,
        initial_loss,
        final_loss: final_eval.loss,
        rule_weights: final_eval.rule_weights,
    })
}

fn validate_relations(relations: &[WeightedPairRelation]) -> Result<()> {
    for (r_idx, rel) in relations.iter().enumerate() {
        for (f_idx, fact) in rel.facts.iter().enumerate() {
            if !fact.prob.is_finite() || !(0.0..=1.0).contains(&fact.prob) {
                return Err(XlogError::Execution(format!(
                    "soft_ilp: relation[{}].facts[{}] probability must be finite in [0, 1], got {}",
                    r_idx, f_idx, fact.prob
                )));
            }
        }
    }
    Ok(())
}

fn validate_queries(queries: &[LabeledPairQuery]) -> Result<()> {
    for (q_idx, q) in queries.iter().enumerate() {
        if !q.label.is_finite() || !(0.0..=1.0).contains(&q.label) {
            return Err(XlogError::Execution(format!(
                "soft_ilp: query[{}] label must be finite in [0, 1], got {}",
                q_idx, q.label
            )));
        }
    }
    Ok(())
}

fn validate_ensemble(ensemble: &SoftRuleEnsemble, relation_count: usize) -> Result<()> {
    if ensemble.rules.len() != ensemble.rule_logits.len() {
        return Err(XlogError::Execution(format!(
            "soft_ilp: ensemble rules length {} != rule_logits length {}",
            ensemble.rules.len(),
            ensemble.rule_logits.len()
        )));
    }
    if !ensemble.l1_penalty.is_finite() || ensemble.l1_penalty < 0.0 {
        return Err(XlogError::Execution(format!(
            "soft_ilp: l1_penalty must be finite and >= 0, got {}",
            ensemble.l1_penalty
        )));
    }
    for (i, &logit) in ensemble.rule_logits.iter().enumerate() {
        if !logit.is_finite() {
            return Err(XlogError::Execution(format!(
                "soft_ilp: rule_logits[{}] must be finite, got {}",
                i, logit
            )));
        }
    }
    for (i, rule) in ensemble.rules.iter().enumerate() {
        if rule.left_idx >= relation_count || rule.right_idx >= relation_count {
            return Err(XlogError::Execution(format!(
                "soft_ilp: rule[{}] references relation indices ({}, {}) out of bounds for {} relations",
                i, rule.left_idx, rule.right_idx, relation_count
            )));
        }
    }
    Ok(())
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

fn smoothed_bce_loss(pred: f64, label: f64) -> f64 {
    let p = pred.clamp(0.0, 1.0);
    let p_eff = (1.0 - 2.0 * SOFT_BCE_EPS) * p + SOFT_BCE_EPS;
    -(label * p_eff.ln() + (1.0 - label) * (1.0 - p_eff).ln())
}

fn smoothed_bce_grad(pred: f64, label: f64) -> f64 {
    let p = pred.clamp(0.0, 1.0);
    let scale = 1.0 - 2.0 * SOFT_BCE_EPS;
    let p_eff = scale * p + SOFT_BCE_EPS;
    scale * ((1.0 - label) / (1.0 - p_eff) - label / p_eff)
}

fn conj_forward(a: f64, b: f64, semantics: SoftLogicSemantics) -> f64 {
    match semantics {
        SoftLogicSemantics::GodelMaxMin => a.min(b),
        SoftLogicSemantics::ProbabilisticNoisyOr | SoftLogicSemantics::SmoothMaxProduct { .. } => {
            a * b
        }
    }
}

fn conj_backward(a: f64, b: f64, grad_out: f64, semantics: SoftLogicSemantics) -> (f64, f64) {
    match semantics {
        SoftLogicSemantics::GodelMaxMin => {
            if a < b {
                (grad_out, 0.0)
            } else if b < a {
                (0.0, grad_out)
            } else {
                (0.5 * grad_out, 0.5 * grad_out)
            }
        }
        SoftLogicSemantics::ProbabilisticNoisyOr | SoftLogicSemantics::SmoothMaxProduct { .. } => {
            (grad_out * b, grad_out * a)
        }
    }
}

fn noisy_or_forward(vals: &[f64]) -> f64 {
    let mut prod_not = 1.0f64;
    for &v in vals {
        prod_not *= 1.0 - v;
    }
    1.0 - prod_not
}

fn noisy_or_backward(vals: &[f64], grad_out: f64) -> Vec<f64> {
    let n = vals.len();
    if n == 0 {
        return Vec::new();
    }
    let mut prefix = vec![1.0f64; n];
    for i in 1..n {
        prefix[i] = prefix[i - 1] * (1.0 - vals[i - 1]);
    }
    let mut grads = vec![0.0f64; n];
    let mut suffix = 1.0f64;
    for i in (0..n).rev() {
        grads[i] = grad_out * prefix[i] * suffix;
        suffix *= 1.0 - vals[i];
    }
    grads
}

fn disj_forward(vals: &[f64], semantics: SoftLogicSemantics) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    match semantics {
        SoftLogicSemantics::ProbabilisticNoisyOr => noisy_or_forward(vals),
        SoftLogicSemantics::GodelMaxMin => vals.iter().copied().fold(0.0f64, f64::max),
        SoftLogicSemantics::SmoothMaxProduct { beta } => {
            let max_s = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut z = 0.0f64;
            let mut num = 0.0f64;
            for &s in vals {
                let w = (beta * (s - max_s)).exp();
                z += w;
                num += w * s;
            }
            if z > 0.0 {
                num / z
            } else {
                0.0
            }
        }
    }
}

fn disj_backward(vals: &[f64], grad_out: f64, semantics: SoftLogicSemantics) -> Vec<f64> {
    if vals.is_empty() {
        return Vec::new();
    }
    match semantics {
        SoftLogicSemantics::ProbabilisticNoisyOr => noisy_or_backward(vals, grad_out),
        SoftLogicSemantics::GodelMaxMin => {
            let max_s = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let tie_count = vals.iter().filter(|&&s| s == max_s).count();
            let share = if tie_count > 0 {
                grad_out / (tie_count as f64)
            } else {
                0.0
            };
            vals.iter()
                .map(|&s| if s == max_s { share } else { 0.0 })
                .collect()
        }
        SoftLogicSemantics::SmoothMaxProduct { beta } => {
            let max_s = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut weights = Vec::with_capacity(vals.len());
            let mut z = 0.0f64;
            for &s in vals {
                let u = (beta * (s - max_s)).exp();
                weights.push(u);
                z += u;
            }
            if z <= 0.0 || !z.is_finite() {
                return vec![0.0; vals.len()];
            }
            let mut mean = 0.0f64;
            for (w, &s) in weights.iter_mut().zip(vals.iter()) {
                *w /= z;
                mean += *w * s;
            }
            weights
                .into_iter()
                .zip(vals.iter())
                .map(|(w, &s)| {
                    if w == 0.0 {
                        0.0
                    } else {
                        grad_out * w * (1.0 + beta * (s - mean))
                    }
                })
                .collect()
        }
    }
}

fn eval_rule_query_forward(
    topology: SoftRuleTopology,
    left_facts: &[WeightedPairFact],
    right_facts: &[WeightedPairFact],
    qx: u64,
    qy: u64,
    semantics: SoftLogicSemantics,
) -> f64 {
    match topology {
        SoftRuleTopology::Chain => {
            let mut witnesses = Vec::new();
            for lf in left_facts {
                if lf.arg0 != qx {
                    continue;
                }
                let z = lf.arg1;
                for rf in right_facts {
                    if rf.arg0 == z && rf.arg1 == qy {
                        witnesses.push(conj_forward(lf.prob, rf.prob, semantics));
                    }
                }
            }
            disj_forward(&witnesses, semantics)
        }
        SoftRuleTopology::Star => {
            let l_vals: Vec<f64> = left_facts
                .iter()
                .filter(|f| f.arg0 == qx && f.arg1 == qy)
                .map(|f| f.prob)
                .collect();
            let r_vals: Vec<f64> = right_facts
                .iter()
                .filter(|f| f.arg0 == qx && f.arg1 == qy)
                .map(|f| f.prob)
                .collect();
            conj_forward(
                disj_forward(&l_vals, semantics),
                disj_forward(&r_vals, semantics),
                semantics,
            )
        }
        SoftRuleTopology::Fanout => {
            let l_vals: Vec<f64> = left_facts
                .iter()
                .filter(|f| f.arg0 == qx)
                .map(|f| f.prob)
                .collect();
            let r_vals: Vec<f64> = right_facts
                .iter()
                .filter(|f| f.arg0 == qx && f.arg1 == qy)
                .map(|f| f.prob)
                .collect();
            conj_forward(
                disj_forward(&l_vals, semantics),
                disj_forward(&r_vals, semantics),
                semantics,
            )
        }
        SoftRuleTopology::Fanin => {
            let l_vals: Vec<f64> = left_facts
                .iter()
                .filter(|f| f.arg0 == qx && f.arg1 == qy)
                .map(|f| f.prob)
                .collect();
            let r_vals: Vec<f64> = right_facts
                .iter()
                .filter(|f| f.arg1 == qy)
                .map(|f| f.prob)
                .collect();
            conj_forward(
                disj_forward(&l_vals, semantics),
                disj_forward(&r_vals, semantics),
                semantics,
            )
        }
        SoftRuleTopology::DiagProj => {
            if qx != qy {
                return 0.0;
            }
            let l_vals: Vec<f64> = left_facts
                .iter()
                .filter(|f| f.arg0 == qx)
                .map(|f| f.prob)
                .collect();
            disj_forward(&l_vals, semantics)
        }
    }
}

fn backprop_diag_proj_query(
    left_facts: &[WeightedPairFact],
    qx: u64,
    qy: u64,
    semantics: SoftLogicSemantics,
    grad_out: f64,
    grad_left: &mut [f64],
) {
    if qx != qy || grad_out == 0.0 {
        return;
    }
    let (l_rows, l_vals): (Vec<usize>, Vec<f64>) = left_facts
        .iter()
        .enumerate()
        .filter(|(_, f)| f.arg0 == qx)
        .map(|(i, f)| (i, f.prob))
        .unzip();
    if l_rows.is_empty() {
        return;
    }
    let l_grads = disj_backward(&l_vals, grad_out, semantics);
    for (row, g) in l_rows.into_iter().zip(l_grads) {
        grad_left[row] += g;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal backprop helper passes query coordinates and gradient accumulators directly"
)]
fn backprop_rule_query(
    topology: SoftRuleTopology,
    left_idx: usize,
    right_idx: usize,
    relations: &[WeightedPairRelation],
    qx: u64,
    qy: u64,
    semantics: SoftLogicSemantics,
    grad_out: f64,
    grad_fact_probs: &mut [Vec<f64>],
) {
    let left_facts = &relations[left_idx].facts;
    let right_facts = &relations[right_idx].facts;

    match topology {
        SoftRuleTopology::Chain => {
            let mut witness_pairs: Vec<(usize, usize)> = Vec::new();
            let mut witness_vals: Vec<f64> = Vec::new();
            for (li, lf) in left_facts.iter().enumerate() {
                if lf.arg0 != qx {
                    continue;
                }
                let z = lf.arg1;
                for (ri, rf) in right_facts.iter().enumerate() {
                    if rf.arg0 == z && rf.arg1 == qy {
                        witness_pairs.push((li, ri));
                        witness_vals.push(conj_forward(lf.prob, rf.prob, semantics));
                    }
                }
            }
            if witness_vals.is_empty() {
                return;
            }
            let witness_grads = disj_backward(&witness_vals, grad_out, semantics);
            for (&(li, ri), g_s) in witness_pairs.iter().zip(witness_grads) {
                let (d_l, d_r) =
                    conj_backward(left_facts[li].prob, right_facts[ri].prob, g_s, semantics);
                grad_fact_probs[left_idx][li] += d_l;
                grad_fact_probs[right_idx][ri] += d_r;
            }
        }
        SoftRuleTopology::DiagProj => backprop_diag_proj_query(
            left_facts,
            qx,
            qy,
            semantics,
            grad_out,
            &mut grad_fact_probs[left_idx],
        ),
        SoftRuleTopology::Star | SoftRuleTopology::Fanout | SoftRuleTopology::Fanin => {
            let (l_rows, l_vals): (Vec<usize>, Vec<f64>) = left_facts
                .iter()
                .enumerate()
                .filter(|(_, f)| match topology {
                    SoftRuleTopology::Fanout => f.arg0 == qx,
                    SoftRuleTopology::Star | SoftRuleTopology::Fanin => {
                        f.arg0 == qx && f.arg1 == qy
                    }
                    SoftRuleTopology::Chain | SoftRuleTopology::DiagProj => unreachable!(),
                })
                .map(|(i, f)| (i, f.prob))
                .unzip();
            let (r_rows, r_vals): (Vec<usize>, Vec<f64>) = right_facts
                .iter()
                .enumerate()
                .filter(|(_, f)| match topology {
                    SoftRuleTopology::Fanin => f.arg1 == qy,
                    SoftRuleTopology::Star | SoftRuleTopology::Fanout => {
                        f.arg0 == qx && f.arg1 == qy
                    }
                    SoftRuleTopology::Chain | SoftRuleTopology::DiagProj => unreachable!(),
                })
                .map(|(i, f)| (i, f.prob))
                .unzip();

            let p_l = disj_forward(&l_vals, semantics);
            let p_r = disj_forward(&r_vals, semantics);
            let (g_l, g_r) = conj_backward(p_l, p_r, grad_out, semantics);

            if !l_rows.is_empty() && g_l != 0.0 {
                let l_grads = disj_backward(&l_vals, g_l, semantics);
                for (row, g) in l_rows.into_iter().zip(l_grads) {
                    grad_fact_probs[left_idx][row] += g;
                }
            }
            if !r_rows.is_empty() && g_r != 0.0 {
                let r_grads = disj_backward(&r_vals, g_r, semantics);
                for (row, g) in r_rows.into_iter().zip(r_grads) {
                    grad_fact_probs[right_idx][row] += g;
                }
            }
        }
    }
}

fn rank_soft_candidates_per_topology(
    head_rel_idx: RelId,
    rel_ids: &[RelId],
    pos_soft: &[f64],
    neg_soft: &[f64],
    mean_bce: &[f64],
    positive_count: u32,
    k_per_topology: u32,
) -> Vec<SoftScoredCandidate> {
    let c = rel_ids.len();
    let k = (k_per_topology as usize).min(c * c);
    let mut out = Vec::with_capacity(4 * k);

    for (topo_idx, topology) in Topology::ALL.iter().copied().enumerate() {
        let mut entries: Vec<(usize, usize, f64, f64, f64)> = Vec::with_capacity(c * c);
        for l_idx in 0..c {
            for r_idx in 0..c {
                let slot = topo_idx * (c * c) + l_idx * c + r_idx;
                entries.push((l_idx, r_idx, pos_soft[slot], neg_soft[slot], mean_bce[slot]));
            }
        }
        entries.sort_by(|a, b| {
            a.4.total_cmp(&b.4)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.3.total_cmp(&b.3))
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });

        for (rank, &(l_idx, r_idx, exp_pos, exp_neg, bce)) in entries.iter().take(k).enumerate() {
            let denom = exp_pos + exp_neg;
            let soft_precision = if denom > 0.0 { exp_pos / denom } else { 0.0 };
            let soft_recall = if positive_count > 0 {
                exp_pos / (positive_count as f64)
            } else {
                0.0
            };
            let pr_sum = soft_precision + soft_recall;
            let soft_f1 = if pr_sum > 0.0 {
                2.0 * soft_precision * soft_recall / pr_sum
            } else {
                0.0
            };
            out.push(SoftScoredCandidate {
                topology,
                head_rel_idx,
                left_rel_idx: rel_ids[l_idx],
                right_rel_idx: rel_ids[r_idx],
                expected_positives: exp_pos,
                expected_negatives: exp_neg,
                soft_precision,
                soft_recall,
                soft_f1,
                mean_bce: bce,
                local_rank: rank as u32,
            });
        }
    }

    // Ensure stable ordering across topologies if caller iterates directly.
    debug_assert!(out.windows(2).all(|w| w[0].topology != w[1].topology
        || w[0].mean_bce.total_cmp(&w[1].mean_bce) != Ordering::Greater));

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(id: u32, facts: &[(u64, u64, f64)]) -> WeightedPairRelation {
        WeightedPairRelation {
            rel_id: RelId(id),
            facts: facts
                .iter()
                .map(|&(a, b, p)| WeightedPairFact::new(a, b, p))
                .collect(),
        }
    }

    #[test]
    fn crisp_relations_match_exact_induction_across_all_topologies_and_semantics() {
        // Two crisp relations:
        // R0 = {(1, 2), (2, 3)}
        // R1 = {(2, 4), (3, 5), (1, 4)}
        // Positives: {(1, 4), (2, 5)}
        // Negatives: {(7, 8)}
        // Ground-truth crisp counts:
        //   Chain(R0, R1): (1,2)+(2,4)->(1,4), (2,3)+(3,5)->(2,5) => pos=2, neg=0
        //   Star(R1, R1):  (1,4) in R1 => pos=1, neg=0
        //   Fanout(R0, R1): 1 in R0.arg0 && (1,4) in R1 => pos=1, neg=0
        //   Fanin(R1, R0):  no match because R0.arg1={2,3} and pos.arg1={4,5} => pos=0
        //   Fanin(R1, R1):  (1,4) in R1 && 4 in R1.arg1 => pos=1, neg=0
        let relations = vec![
            rel(0, &[(1, 2, 1.0), (2, 3, 1.0)]),
            rel(1, &[(2, 4, 1.0), (3, 5, 1.0), (1, 4, 1.0)]),
        ];
        let positives = vec![(1, 4), (2, 5)];
        let negatives = vec![(7, 8)];

        for semantics in [
            SoftLogicSemantics::ProbabilisticNoisyOr,
            SoftLogicSemantics::GodelMaxMin,
            SoftLogicSemantics::SmoothMaxProduct { beta: 10.0 },
        ] {
            let res = score_soft_candidate_rules(
                RelId(99),
                &relations,
                &positives,
                &negatives,
                SoftScoringConfig {
                    semantics,
                    k_per_topology: 4,
                },
            )
            .expect("crisp soft scoring");

            assert_eq!(res.total_scored, 16);
            let find = |topo: Topology, l: u32, r: u32| -> SoftScoredCandidate {
                *res.candidates
                    .iter()
                    .find(|c| {
                        c.topology == topo
                            && c.left_rel_idx == RelId(l)
                            && c.right_rel_idx == RelId(r)
                    })
                    .expect("candidate present")
            };

            let chain = find(Topology::Chain, 0, 1);
            assert!((chain.expected_positives - 2.0).abs() < 1e-12);
            assert!(chain.expected_negatives.abs() < 1e-12);
            assert!((chain.soft_f1 - 1.0).abs() < 1e-12);

            let star = find(Topology::Star, 1, 1);
            assert!((star.expected_positives - 1.0).abs() < 1e-12);
            assert!(star.expected_negatives.abs() < 1e-12);

            let fanout = find(Topology::Fanout, 0, 1);
            assert!((fanout.expected_positives - 1.0).abs() < 1e-12);
            assert!(fanout.expected_negatives.abs() < 1e-12);

            let fanin = find(Topology::Fanin, 1, 1);
            assert!((fanin.expected_positives - 1.0).abs() < 1e-12);
            assert!(fanin.expected_negatives.abs() < 1e-12);
        }
    }

    #[test]
    fn fanout_and_fanin_avoid_double_counting_shared_atom() {
        // L has two witnesses for X=1 with prob 1.0; R has (1, 2) with prob 0.5.
        // Factorized Fanout P((∃z. L(1,z)) ∧ R(1,2)) must be 1.0 * 0.5 = 0.5 (not 0.75).
        let relations = vec![
            rel(0, &[(1, 10, 1.0), (1, 11, 1.0)]),
            rel(1, &[(1, 2, 0.5), (99, 2, 1.0), (98, 2, 1.0)]),
        ];
        let p_fanout = eval_rule_query_forward(
            SoftRuleTopology::Fanout,
            &relations[0].facts,
            &relations[1].facts,
            1,
            2,
            SoftLogicSemantics::ProbabilisticNoisyOr,
        );
        assert!((p_fanout - 0.5).abs() < 1e-12);

        // Symmetric check for Fanin: L=(1,2,0.5), R has two witnesses for Y=2 with prob 1.0.
        let p_fanin = eval_rule_query_forward(
            SoftRuleTopology::Fanin,
            &relations[1].facts,
            &relations[1].facts,
            1,
            2,
            SoftLogicSemantics::ProbabilisticNoisyOr,
        );
        // L(1,2) = 0.5, R(_, 2) has three rows (0.5, 1.0, 1.0) -> Noisy-OR = 1.0 => 0.5 * 1.0 = 0.5.
        assert!((p_fanin - 0.5).abs() < 1e-12);
    }

    fn verify_finite_differences(semantics: SoftLogicSemantics) {
        let base_relations = vec![
            rel(
                0,
                &[
                    (1, 2, 0.73),
                    (1, 3, 0.41),
                    (2, 4, 0.62),
                    (1, 4, 0.35),
                    (1, 5, 0.88),
                ],
            ),
            rel(
                1,
                &[
                    (2, 4, 0.81),
                    (3, 4, 0.54),
                    (1, 4, 0.67),
                    (2, 5, 0.29),
                    (7, 4, 0.46),
                ],
            ),
        ];
        let queries = vec![
            LabeledPairQuery::new(1, 4, 1.0),
            LabeledPairQuery::new(1, 5, 0.0),
            LabeledPairQuery::new(2, 5, 0.8),
        ];
        let rules = vec![
            SoftCandidateRule {
                topology: SoftRuleTopology::Chain,
                head_rel_idx: RelId(10),
                left_idx: 0,
                right_idx: 1,
                left_rel_idx: RelId(0),
                right_rel_idx: RelId(1),
            },
            SoftCandidateRule {
                topology: SoftRuleTopology::Chain,
                head_rel_idx: RelId(10),
                left_idx: 0,
                right_idx: 0,
                left_rel_idx: RelId(0),
                right_rel_idx: RelId(0),
            },
            SoftCandidateRule {
                topology: SoftRuleTopology::Star,
                head_rel_idx: RelId(10),
                left_idx: 0,
                right_idx: 1,
                left_rel_idx: RelId(0),
                right_rel_idx: RelId(1),
            },
            SoftCandidateRule {
                topology: SoftRuleTopology::Fanout,
                head_rel_idx: RelId(10),
                left_idx: 0,
                right_idx: 1,
                left_rel_idx: RelId(0),
                right_rel_idx: RelId(1),
            },
            SoftCandidateRule {
                topology: SoftRuleTopology::Fanin,
                head_rel_idx: RelId(10),
                left_idx: 0,
                right_idx: 1,
                left_rel_idx: RelId(0),
                right_rel_idx: RelId(1),
            },
        ];
        let ensemble = SoftRuleEnsemble {
            rules,
            rule_logits: vec![0.4, -0.3, 0.15, -0.7, 0.25],
            l1_penalty: 0.05,
        };

        let analytic = evaluate_ensemble_and_grads(&base_relations, &queries, &ensemble, semantics)
            .expect("analytic grads");

        let h = 1e-6;
        // Check ∂L / ∂rule_logits[i]
        for i in 0..ensemble.rule_logits.len() {
            let mut plus = ensemble.clone();
            let mut minus = ensemble.clone();
            plus.rule_logits[i] += h;
            minus.rule_logits[i] -= h;
            let l_plus = evaluate_ensemble_and_grads(&base_relations, &queries, &plus, semantics)
                .expect("plus")
                .loss;
            let l_minus = evaluate_ensemble_and_grads(&base_relations, &queries, &minus, semantics)
                .expect("minus")
                .loss;
            let fd = (l_plus - l_minus) / (2.0 * h);
            let err = (analytic.grad_rule_logits[i] - fd).abs();
            assert!(
                err < 1e-6,
                "logit grad[{}] mismatch for {:?}: analytic={}, fd={}, err={}",
                i,
                semantics,
                analytic.grad_rule_logits[i],
                fd,
                err
            );
        }

        // Check ∂L / ∂fact_prob[rel][row]
        for r_idx in 0..base_relations.len() {
            for f_idx in 0..base_relations[r_idx].facts.len() {
                let mut rel_plus = base_relations.clone();
                let mut rel_minus = base_relations.clone();
                rel_plus[r_idx].facts[f_idx].prob += h;
                rel_minus[r_idx].facts[f_idx].prob -= h;
                let l_plus = evaluate_ensemble_and_grads(&rel_plus, &queries, &ensemble, semantics)
                    .expect("plus")
                    .loss;
                let l_minus =
                    evaluate_ensemble_and_grads(&rel_minus, &queries, &ensemble, semantics)
                        .expect("minus")
                        .loss;
                let fd = (l_plus - l_minus) / (2.0 * h);
                let err = (analytic.grad_fact_probs[r_idx][f_idx] - fd).abs();
                assert!(
                    err < 1e-6,
                    "fact grad[{}][{}] mismatch for {:?}: analytic={}, fd={}, err={}",
                    r_idx,
                    f_idx,
                    semantics,
                    analytic.grad_fact_probs[r_idx][f_idx],
                    fd,
                    err
                );
            }
        }
    }

    #[test]
    fn ensemble_gradients_match_central_finite_differences_noisy_or() {
        verify_finite_differences(SoftLogicSemantics::ProbabilisticNoisyOr);
    }

    #[test]
    fn ensemble_gradients_match_central_finite_differences_smooth_max() {
        verify_finite_differences(SoftLogicSemantics::SmoothMaxProduct { beta: 4.5 });
    }

    #[test]
    fn noisy_or_and_smooth_max_handle_saturated_boundaries_without_nan() {
        // One witness saturated at 1.0 alongside a second witness at 0.4 must
        // produce exact finite gradients (no division by zero in 1 - p).
        let relations = vec![
            rel(0, &[(1, 2, 1.0), (1, 3, 0.4)]),
            rel(1, &[(2, 4, 1.0), (3, 4, 0.5)]),
        ];
        let queries = vec![LabeledPairQuery::new(1, 4, 1.0)];
        let ensemble = SoftRuleEnsemble {
            rules: vec![SoftCandidateRule {
                topology: SoftRuleTopology::Chain,
                head_rel_idx: RelId(9),
                left_idx: 0,
                right_idx: 1,
                left_rel_idx: RelId(0),
                right_rel_idx: RelId(1),
            }],
            rule_logits: vec![0.0],
            l1_penalty: 0.0,
        };

        for semantics in [
            SoftLogicSemantics::ProbabilisticNoisyOr,
            SoftLogicSemantics::SmoothMaxProduct { beta: 1e18 },
        ] {
            let out = evaluate_ensemble_and_grads(&relations, &queries, &ensemble, semantics)
                .expect("saturated boundary eval");
            assert!(out.loss.is_finite());
            assert!(out.grad_rule_logits.iter().all(|g| g.is_finite()));
            for rel_grads in &out.grad_fact_probs {
                assert!(rel_grads.iter().all(|g| g.is_finite()));
            }
        }
    }

    #[test]
    fn godel_max_min_symmetric_tie_subgradient_is_balanced() {
        // Two tied chain witnesses with identical values:
        // (1,2,0.7) & (2,4,0.7) -> min = 0.7; (1,3,0.7) & (3,4,0.7) -> min = 0.7.
        // Symmetric subgradient must give equal gradient to all 4 facts.
        let relations = vec![
            rel(0, &[(1, 2, 0.7), (1, 3, 0.7)]),
            rel(1, &[(2, 4, 0.7), (3, 4, 0.7)]),
        ];
        let queries = vec![LabeledPairQuery::new(1, 4, 1.0)];
        let ensemble = SoftRuleEnsemble {
            rules: vec![SoftCandidateRule {
                topology: SoftRuleTopology::Chain,
                head_rel_idx: RelId(9),
                left_idx: 0,
                right_idx: 1,
                left_rel_idx: RelId(0),
                right_rel_idx: RelId(1),
            }],
            rule_logits: vec![0.0],
            l1_penalty: 0.0,
        };
        let out = evaluate_ensemble_and_grads(
            &relations,
            &queries,
            &ensemble,
            SoftLogicSemantics::GodelMaxMin,
        )
        .expect("godel eval");
        let g00 = out.grad_fact_probs[0][0];
        let g01 = out.grad_fact_probs[0][1];
        let g10 = out.grad_fact_probs[1][0];
        let g11 = out.grad_fact_probs[1][1];
        assert!(
            g00 < 0.0,
            "increasing true witness prob must reduce positive BCE loss"
        );
        assert!((g00 - g01).abs() < 1e-12);
        assert!((g00 - g10).abs() < 1e-12);
        assert!((g00 - g11).abs() < 1e-12);
    }

    #[test]
    fn gradient_descent_recovers_grandparent_chain_rule_from_noisy_relations() {
        // Probabilistic family graph with 3 candidate relations:
        //   0 = parent (true edges p in [0.85, 0.94] + weak noisy edges p in [0.05, 0.08])
        //   1 = sibling (orthogonal distractor relation)
        //   2 = coworker (noisy distractor relation)
        // Target head: grandparent(X, Y) :- parent(X, Z), parent(Z, Y).
        let parent = rel(
            0,
            &[
                (1, 2, 0.92),
                (2, 3, 0.90),
                (4, 5, 0.89),
                (5, 6, 0.93),
                (7, 8, 0.91),
                (8, 9, 0.88),
                (10, 11, 0.94),
                (11, 12, 0.87),
                // Weak false-positive neural noise edges
                (1, 6, 0.06),
                (4, 9, 0.05),
                (7, 12, 0.07),
            ],
        );
        let sibling = rel(
            1,
            &[
                (1, 4, 0.88),
                (2, 5, 0.85),
                (3, 6, 0.90),
                (7, 10, 0.86),
                (1, 3, 0.08),
                (4, 12, 0.82),
            ],
        );
        let coworker = rel(
            2,
            &[
                (1, 7, 0.75),
                (7, 3, 0.12),
                (4, 10, 0.80),
                (10, 6, 0.10),
                (2, 8, 0.78),
                (8, 12, 0.81),
            ],
        );
        let relations = vec![parent, sibling, coworker];

        let queries = vec![
            // True grandparent pairs
            LabeledPairQuery::new(1, 3, 1.0),
            LabeledPairQuery::new(4, 6, 1.0),
            LabeledPairQuery::new(7, 9, 1.0),
            LabeledPairQuery::new(10, 12, 1.0),
            // Negative non-grandparent pairs (including direct parent/sibling/coworker distractors)
            LabeledPairQuery::new(1, 2, 0.0),
            LabeledPairQuery::new(2, 3, 0.0),
            LabeledPairQuery::new(1, 4, 0.0),
            LabeledPairQuery::new(4, 12, 0.0),
            LabeledPairQuery::new(2, 12, 0.0),
            LabeledPairQuery::new(1, 6, 0.0),
            LabeledPairQuery::new(7, 12, 0.0),
            LabeledPairQuery::new(3, 1, 0.0),
        ];

        let candidate_rules = enumerate_soft_candidate_rules(RelId(100), &relations);
        assert_eq!(candidate_rules.len(), 36);

        let fit = fit_soft_rule_ensemble(
            &relations,
            &queries,
            candidate_rules,
            None,
            SoftEnsembleTrainConfig {
                semantics: SoftLogicSemantics::ProbabilisticNoisyOr,
                learning_rate: 0.15,
                steps: 250,
                l1_penalty: 0.02,
            },
        )
        .expect("soft ensemble training");

        assert!(
            fit.final_loss < fit.initial_loss * 0.5,
            "expected substantial loss reduction: initial={}, final={}",
            fit.initial_loss,
            fit.final_loss
        );

        let true_idx = fit
            .ensemble
            .rules
            .iter()
            .position(|r| {
                r.topology == SoftRuleTopology::Chain
                    && r.left_rel_idx == RelId(0)
                    && r.right_rel_idx == RelId(0)
            })
            .expect("chain(parent, parent) rule must be present");

        let true_weight = fit.rule_weights[true_idx];
        assert!(
            true_weight > 0.90,
            "expected true chain(parent, parent) weight > 0.90, got {}",
            true_weight
        );
        for (i, &w) in fit.rule_weights.iter().enumerate() {
            if i != true_idx {
                assert!(
                    w < 0.10,
                    "expected spurious rule {:?} weight < 0.10, got {}",
                    fit.ensemble.rules[i],
                    w
                );
            }
        }
    }

    #[test]
    fn rejects_invalid_probabilities_labels_and_hyperparameters() {
        let bad_rel = vec![rel(0, &[(1, 2, 1.2)])];
        assert!(score_soft_candidate_rules(
            RelId(1),
            &bad_rel,
            &[(1, 2)],
            &[],
            SoftScoringConfig {
                semantics: SoftLogicSemantics::ProbabilisticNoisyOr,
                k_per_topology: 1,
            },
        )
        .is_err());

        let good_rel = vec![rel(0, &[(1, 2, 0.5)])];
        assert!(score_soft_candidate_rules(
            RelId(1),
            &good_rel,
            &[(1, 2)],
            &[],
            SoftScoringConfig {
                semantics: SoftLogicSemantics::SmoothMaxProduct { beta: 0.0 },
                k_per_topology: 1,
            },
        )
        .is_err());

        let bad_queries = vec![LabeledPairQuery::new(1, 2, -0.1)];
        let ensemble = SoftRuleEnsemble {
            rules: vec![],
            rule_logits: vec![],
            l1_penalty: 0.0,
        };
        assert!(evaluate_ensemble_and_grads(
            &good_rel,
            &bad_queries,
            &ensemble,
            SoftLogicSemantics::ProbabilisticNoisyOr,
        )
        .is_err());

        let mismatched = SoftRuleEnsemble {
            rules: enumerate_soft_candidate_rules(RelId(1), &good_rel),
            rule_logits: vec![0.0],
            l1_penalty: 0.0,
        };
        assert!(evaluate_ensemble_and_grads(
            &good_rel,
            &[LabeledPairQuery::new(1, 2, 1.0)],
            &mismatched,
            SoftLogicSemantics::ProbabilisticNoisyOr,
        )
        .is_err());

        // VJP rejects length mismatch and non-finite upstream gradients.
        assert!(evaluate_ensemble_vjp(
            &good_rel,
            &[(1, 2)],
            &ensemble,
            SoftLogicSemantics::ProbabilisticNoisyOr,
            &[],
        )
        .is_err());
        assert!(evaluate_ensemble_vjp(
            &good_rel,
            &[(1, 2)],
            &ensemble,
            SoftLogicSemantics::ProbabilisticNoisyOr,
            &[f64::NAN],
        )
        .is_err());
        assert!(evaluate_ensemble_vjp(
            &good_rel,
            &[(1, 2)],
            &ensemble,
            SoftLogicSemantics::ProbabilisticNoisyOr,
            &[f64::INFINITY],
        )
        .is_err());
    }

    #[test]
    fn evaluate_ensemble_vjp_matches_bce_grads_and_finite_differences() {
        let relations = vec![
            rel(0, &[(1, 2, 0.72), (2, 3, 0.65), (1, 4, 0.41), (4, 3, 0.83)]),
            rel(1, &[(1, 2, 0.58), (3, 2, 0.37), (4, 3, 0.77)]),
        ];
        let rules = vec![
            SoftCandidateRule {
                topology: SoftRuleTopology::Chain,
                head_rel_idx: RelId(2),
                left_idx: 0,
                right_idx: 0,
                left_rel_idx: RelId(0),
                right_rel_idx: RelId(0),
            },
            SoftCandidateRule {
                topology: SoftRuleTopology::Fanout,
                head_rel_idx: RelId(2),
                left_idx: 0,
                right_idx: 1,
                left_rel_idx: RelId(0),
                right_rel_idx: RelId(1),
            },
            SoftCandidateRule {
                topology: SoftRuleTopology::Star,
                head_rel_idx: RelId(2),
                left_idx: 0,
                right_idx: 1,
                left_rel_idx: RelId(0),
                right_rel_idx: RelId(1),
            },
        ];
        let ensemble = SoftRuleEnsemble {
            rules,
            rule_logits: vec![0.45, -0.3, 0.15],
            l1_penalty: 0.03,
        };
        let labeled_queries = vec![
            LabeledPairQuery::new(1, 3, 1.0),
            LabeledPairQuery::new(2, 3, 0.0),
            LabeledPairQuery::new(1, 2, 0.8),
        ];
        let query_pairs: Vec<(u64, u64)> =
            labeled_queries.iter().map(|q| (q.arg0, q.arg1)).collect();

        // 1. Exact parity with evaluate_ensemble_and_grads across all 3 semantics.
        for semantics in [
            SoftLogicSemantics::ProbabilisticNoisyOr,
            SoftLogicSemantics::GodelMaxMin,
            SoftLogicSemantics::SmoothMaxProduct { beta: 8.0 },
        ] {
            let full =
                evaluate_ensemble_and_grads(&relations, &labeled_queries, &ensemble, semantics)
                    .expect("full eval");
            let inv_n = 1.0 / (labeled_queries.len() as f64);
            let upstream: Vec<f64> = full
                .predictions
                .iter()
                .zip(labeled_queries.iter())
                .map(|(&p, q)| inv_n * smoothed_bce_grad(p, q.label))
                .collect();
            let vjp =
                evaluate_ensemble_vjp(&relations, &query_pairs, &ensemble, semantics, &upstream)
                    .expect("vjp eval");
            assert_eq!(vjp.predictions, full.predictions);
            assert_eq!(vjp.rule_weights, full.rule_weights);
            for (a, b) in vjp.grad_rule_weights.iter().zip(&full.grad_rule_weights) {
                assert!(
                    (a - b).abs() < 1e-13,
                    "grad_rule_weights mismatch: {a} vs {b}"
                );
            }
            for (a, b) in vjp.grad_rule_logits.iter().zip(&full.grad_rule_logits) {
                assert!(
                    (a - b).abs() < 1e-13,
                    "grad_rule_logits mismatch: {a} vs {b}"
                );
            }
            for (r_a, r_b) in vjp.grad_fact_probs.iter().zip(&full.grad_fact_probs) {
                for (a, b) in r_a.iter().zip(r_b) {
                    assert!(
                        (a - b).abs() < 1e-13,
                        "grad_fact_probs mismatch: {a} vs {b}"
                    );
                }
            }
        }

        // 2. Finite-difference verification with a non-BCE weighted quadratic downstream loss.
        let targets = [0.9, 0.1, 0.5];
        let weights = [1.7, 0.6, 2.3];
        let pure_ensemble = SoftRuleEnsemble {
            rules: ensemble.rules.clone(),
            rule_logits: ensemble.rule_logits.clone(),
            l1_penalty: 0.0,
        };
        let eval_quad = |rels: &[WeightedPairRelation], logits: &[f64], sem: SoftLogicSemantics| {
            let ens = SoftRuleEnsemble {
                rules: pure_ensemble.rules.clone(),
                rule_logits: logits.to_vec(),
                l1_penalty: 0.0,
            };
            let zero_up = vec![0.0; query_pairs.len()];
            let out = evaluate_ensemble_vjp(rels, &query_pairs, &ens, sem, &zero_up).unwrap();
            let loss: f64 = out
                .predictions
                .iter()
                .enumerate()
                .map(|(i, &p)| 0.5 * weights[i] * (p - targets[i]).powi(2))
                .sum();
            (loss, out.predictions)
        };
        let eps = 1e-6;
        for sem in [
            SoftLogicSemantics::ProbabilisticNoisyOr,
            SoftLogicSemantics::SmoothMaxProduct { beta: 8.0 },
        ] {
            let (_, preds) = eval_quad(&relations, &pure_ensemble.rule_logits, sem);
            let upstream: Vec<f64> = preds
                .iter()
                .enumerate()
                .map(|(i, &p)| weights[i] * (p - targets[i]))
                .collect();
            let vjp =
                evaluate_ensemble_vjp(&relations, &query_pairs, &pure_ensemble, sem, &upstream)
                    .unwrap();
            for r_idx in 0..pure_ensemble.rule_logits.len() {
                let mut plus = pure_ensemble.rule_logits.clone();
                let mut minus = pure_ensemble.rule_logits.clone();
                plus[r_idx] += eps;
                minus[r_idx] -= eps;
                let fd = (eval_quad(&relations, &plus, sem).0
                    - eval_quad(&relations, &minus, sem).0)
                    / (2.0 * eps);
                assert!(
                    (vjp.grad_rule_logits[r_idx] - fd).abs() < 1e-5,
                    "logit[{r_idx}] analytic={} fd={fd}",
                    vjp.grad_rule_logits[r_idx]
                );
            }
            for rel_idx in 0..relations.len() {
                for f_idx in 0..relations[rel_idx].facts.len() {
                    let mut plus = relations.clone();
                    let mut minus = relations.clone();
                    plus[rel_idx].facts[f_idx].prob += eps;
                    minus[rel_idx].facts[f_idx].prob -= eps;
                    let fd = (eval_quad(&plus, &pure_ensemble.rule_logits, sem).0
                        - eval_quad(&minus, &pure_ensemble.rule_logits, sem).0)
                        / (2.0 * eps);
                    assert!(
                        (vjp.grad_fact_probs[rel_idx][f_idx] - fd).abs() < 1e-5,
                        "fact[{rel_idx}][{f_idx}] analytic={} fd={fd}",
                        vjp.grad_fact_probs[rel_idx][f_idx]
                    );
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn evaluate_ensemble_vjp_gpu_matches_cpu_across_topologies_and_semantics() {
        let provider = match xlog_cuda::CudaProviderBuilder::new(
            0,
            xlog_core::MemoryBudget::with_limit(256 * 1024 * 1024),
        )
        .build()
        {
            Ok(p) => p,
            Err(err) if std::env::var("XLOG_REQUIRE_CUDA").as_deref() == Ok("1") => {
                panic!("XLOG_REQUIRE_CUDA=1 but CUDA provider construction failed: {err}")
            }
            Err(_) => return,
        };
        let relations = vec![
            WeightedPairRelation {
                rel_id: RelId(1),
                facts: vec![
                    WeightedPairFact {
                        arg0: 1,
                        arg1: 2,
                        prob: 0.85,
                    },
                    WeightedPairFact {
                        arg0: 1,
                        arg1: 3,
                        prob: 1.0,
                    },
                    WeightedPairFact {
                        arg0: 1,
                        arg1: 4,
                        prob: 0.45,
                    },
                    WeightedPairFact {
                        arg0: 2,
                        arg1: 5,
                        prob: 0.0,
                    },
                ],
            },
            WeightedPairRelation {
                rel_id: RelId(2),
                facts: vec![
                    WeightedPairFact {
                        arg0: 2,
                        arg1: 4,
                        prob: 0.9,
                    },
                    WeightedPairFact {
                        arg0: 3,
                        arg1: 4,
                        prob: 1.0,
                    },
                    WeightedPairFact {
                        arg0: 1,
                        arg1: 4,
                        prob: 0.7,
                    },
                    WeightedPairFact {
                        arg0: 5,
                        arg1: 4,
                        prob: 0.6,
                    },
                ],
            },
            WeightedPairRelation {
                rel_id: RelId(3),
                facts: Vec::new(),
            },
        ];
        let rules = vec![
            SoftCandidateRule {
                topology: SoftRuleTopology::Chain,
                head_rel_idx: RelId(99),
                left_idx: 0,
                right_idx: 1,
                left_rel_idx: RelId(1),
                right_rel_idx: RelId(2),
            },
            SoftCandidateRule {
                topology: SoftRuleTopology::Star,
                head_rel_idx: RelId(99),
                left_idx: 0,
                right_idx: 1,
                left_rel_idx: RelId(1),
                right_rel_idx: RelId(2),
            },
            SoftCandidateRule {
                topology: SoftRuleTopology::Fanout,
                head_rel_idx: RelId(99),
                left_idx: 0,
                right_idx: 1,
                left_rel_idx: RelId(1),
                right_rel_idx: RelId(2),
            },
            SoftCandidateRule {
                topology: SoftRuleTopology::Fanin,
                head_rel_idx: RelId(99),
                left_idx: 0,
                right_idx: 1,
                left_rel_idx: RelId(1),
                right_rel_idx: RelId(2),
            },
            SoftCandidateRule {
                topology: SoftRuleTopology::Chain,
                head_rel_idx: RelId(99),
                left_idx: 0,
                right_idx: 2,
                left_rel_idx: RelId(1),
                right_rel_idx: RelId(3),
            },
            // Diagonal projection with empty right_idx=2 to verify DiagProj ignores R.
            SoftCandidateRule {
                topology: SoftRuleTopology::DiagProj,
                head_rel_idx: RelId(99),
                left_idx: 0,
                right_idx: 2,
                left_rel_idx: RelId(1),
                right_rel_idx: RelId(3),
            },
        ];
        let ensemble = SoftRuleEnsemble {
            rules,
            rule_logits: vec![0.4, -0.7, 1.2, -0.1, 0.0, 0.6],
            l1_penalty: 0.03,
        };
        let query_pairs = vec![(1, 4), (2, 4), (1, 1), (9, 9)];
        let upstream = vec![0.8, -0.6, 0.9, 0.5];

        for sem in [
            SoftLogicSemantics::ProbabilisticNoisyOr,
            SoftLogicSemantics::GodelMaxMin,
            SoftLogicSemantics::SmoothMaxProduct { beta: 4.5 },
        ] {
            let cpu =
                evaluate_ensemble_vjp(&relations, &query_pairs, &ensemble, sem, &upstream).unwrap();
            let gpu = evaluate_ensemble_vjp_gpu(
                &provider,
                &relations,
                &query_pairs,
                &ensemble,
                sem,
                &upstream,
            )
            .unwrap();
            for (i, (&c, &g)) in cpu
                .predictions
                .iter()
                .zip(gpu.predictions.iter())
                .enumerate()
            {
                assert!((c - g).abs() < 1e-11, "{sem:?} pred[{i}] cpu={c} gpu={g}");
            }
            for (i, (&c, &g)) in cpu
                .rule_weights
                .iter()
                .zip(gpu.rule_weights.iter())
                .enumerate()
            {
                assert!((c - g).abs() < 1e-11, "{sem:?} w[{i}] cpu={c} gpu={g}");
            }
            for (i, (&c, &g)) in cpu
                .grad_rule_weights
                .iter()
                .zip(gpu.grad_rule_weights.iter())
                .enumerate()
            {
                assert!((c - g).abs() < 1e-11, "{sem:?} gw[{i}] cpu={c} gpu={g}");
            }
            for (i, (&c, &g)) in cpu
                .grad_rule_logits
                .iter()
                .zip(gpu.grad_rule_logits.iter())
                .enumerate()
            {
                assert!((c - g).abs() < 1e-11, "{sem:?} gz[{i}] cpu={c} gpu={g}");
            }
            assert_eq!(cpu.grad_fact_probs.len(), gpu.grad_fact_probs.len());
            for (r, (cv, gv)) in cpu
                .grad_fact_probs
                .iter()
                .zip(gpu.grad_fact_probs.iter())
                .enumerate()
            {
                assert_eq!(cv.len(), gv.len());
                for (f, (&c, &g)) in cv.iter().zip(gv.iter()).enumerate() {
                    assert!(
                        (c - g).abs() < 1e-11,
                        "{sem:?} grad_fact[{r}][{f}] cpu={c} gpu={g}"
                    );
                }
            }

            // Also verify CPU vs GPU parity for end-to-end Adam ensemble fitting
            // across all 5 topologies (including DiagProj) and all 3 semantics.
            let fit_queries = vec![
                LabeledPairQuery::new(1, 4, 1.0),
                LabeledPairQuery::new(1, 1, 1.0),
                LabeledPairQuery::new(2, 4, 0.0),
                LabeledPairQuery::new(9, 9, 0.0),
            ];
            let fit_cfg = SoftEnsembleTrainConfig {
                semantics: sem,
                learning_rate: 0.15,
                steps: 25,
                l1_penalty: 0.02,
            };
            let cpu_fit = fit_soft_rule_ensemble(
                &relations,
                &fit_queries,
                ensemble.rules.clone(),
                Some(ensemble.rule_logits.clone()),
                fit_cfg,
            )
            .unwrap();
            let gpu_fit = fit_soft_rule_ensemble_gpu(
                &provider,
                &relations,
                &fit_queries,
                ensemble.rules.clone(),
                Some(ensemble.rule_logits.clone()),
                fit_cfg,
            )
            .unwrap();
            assert!(
                (cpu_fit.initial_loss - gpu_fit.initial_loss).abs() < 1e-10,
                "{sem:?} initial_loss cpu={} gpu={}",
                cpu_fit.initial_loss,
                gpu_fit.initial_loss
            );
            assert!(
                (cpu_fit.final_loss - gpu_fit.final_loss).abs() < 1e-10,
                "{sem:?} final_loss cpu={} gpu={}",
                cpu_fit.final_loss,
                gpu_fit.final_loss
            );
            assert!(gpu_fit.final_loss < gpu_fit.initial_loss);
            for (i, (&c, &g)) in cpu_fit
                .ensemble
                .rule_logits
                .iter()
                .zip(gpu_fit.ensemble.rule_logits.iter())
                .enumerate()
            {
                assert!(
                    (c - g).abs() < 1e-9,
                    "{sem:?} fit logit[{i}] cpu={c} gpu={g}"
                );
            }
            for (i, (&c, &g)) in cpu_fit
                .rule_weights
                .iter()
                .zip(gpu_fit.rule_weights.iter())
                .enumerate()
            {
                assert!(
                    (c - g).abs() < 1e-9,
                    "{sem:?} fit weight[{i}] cpu={c} gpu={g}"
                );
            }
        }
    }

    #[test]
    fn diag_proj_vjp_matches_finite_differences_and_fits_unary_diagonal_rule() {
        let relations = vec![
            WeightedPairRelation {
                rel_id: RelId(1),
                facts: vec![
                    WeightedPairFact::new(10, 100, 0.7),
                    WeightedPairFact::new(10, 101, 0.4),
                    WeightedPairFact::new(20, 200, 0.85),
                ],
            },
            WeightedPairRelation {
                rel_id: RelId(2),
                facts: vec![], // intentionally empty to confirm DiagProj ignores right_idx
            },
        ];
        let rules = vec![SoftCandidateRule {
            topology: SoftRuleTopology::DiagProj,
            head_rel_idx: RelId(99),
            left_idx: 0,
            right_idx: 1,
            left_rel_idx: RelId(1),
            right_rel_idx: RelId(2),
        }];
        let ensemble = SoftRuleEnsemble {
            rules: rules.clone(),
            rule_logits: vec![0.35],
            l1_penalty: 0.01,
        };
        // Diagonal (10,10) has 2 witnesses; non-diagonal (10,20) must evaluate to 0.0 with 0 grad.
        let query_pairs = vec![(10, 10), (10, 20), (20, 20), (30, 30)];
        let upstream = vec![0.9, 1.5, -0.4, 0.7];
        let eps = 1e-6;

        for sem in [
            SoftLogicSemantics::ProbabilisticNoisyOr,
            SoftLogicSemantics::GodelMaxMin,
            SoftLogicSemantics::SmoothMaxProduct { beta: 3.0 },
        ] {
            let vjp =
                evaluate_ensemble_vjp(&relations, &query_pairs, &ensemble, sem, &upstream).unwrap();
            assert!(vjp.predictions[0] > 0.0);
            assert_eq!(vjp.predictions[1], 0.0);
            assert!(vjp.predictions[2] > 0.0);
            assert_eq!(vjp.predictions[3], 0.0);

            for f_idx in 0..relations[0].facts.len() {
                let mut rel_plus = relations.clone();
                rel_plus[0].facts[f_idx].prob += eps;
                let mut rel_minus = relations.clone();
                rel_minus[0].facts[f_idx].prob -= eps;
                let p_plus =
                    evaluate_ensemble_vjp(&rel_plus, &query_pairs, &ensemble, sem, &upstream)
                        .unwrap()
                        .predictions;
                let p_minus =
                    evaluate_ensemble_vjp(&rel_minus, &query_pairs, &ensemble, sem, &upstream)
                        .unwrap()
                        .predictions;
                let fd: f64 = upstream
                    .iter()
                    .enumerate()
                    .map(|(q, &u)| u * (p_plus[q] - p_minus[q]) / (2.0 * eps))
                    .sum();
                let analytic = vjp.grad_fact_probs[0][f_idx];
                assert!(
                    (analytic - fd).abs() < 1e-5,
                    "{sem:?} DiagProj fact[{f_idx}] analytic={analytic} fd={fd}"
                );
            }
        }

        // Fit ensemble over enumerate_soft_candidate_rules_with_diag_proj and confirm
        // DiagProj(rel 0) dominates weights for a diagonal target predicate.
        let all_rules = enumerate_soft_candidate_rules_with_diag_proj(RelId(99), &relations);
        assert_eq!(all_rules.len(), 4 * 2 * 2 + 2);
        let fit = fit_soft_rule_ensemble(
            &relations,
            &[
                LabeledPairQuery::new(10, 10, 1.0),
                LabeledPairQuery::new(20, 20, 1.0),
                LabeledPairQuery::new(10, 20, 0.0),
                LabeledPairQuery::new(30, 30, 0.0),
            ],
            all_rules,
            None,
            SoftEnsembleTrainConfig {
                semantics: SoftLogicSemantics::ProbabilisticNoisyOr,
                learning_rate: 0.25,
                steps: 60,
                l1_penalty: 0.02,
            },
        )
        .unwrap();
        assert!(fit.final_loss < fit.initial_loss);
        let diag_idx = fit
            .ensemble
            .rules
            .iter()
            .position(|r| r.topology == SoftRuleTopology::DiagProj && r.left_idx == 0)
            .expect("DiagProj(0) rule present");
        let diag_w = fit.rule_weights[diag_idx];
        assert!(
            diag_w > 0.85,
            "expected learned DiagProj(0) weight > 0.85, got {diag_w}"
        );
        for (i, &w) in fit.rule_weights.iter().enumerate() {
            if i != diag_idx {
                assert!(
                    w < 0.25,
                    "expected distractor rule[{i}] ({:?}) weight < 0.25, got {w}",
                    fit.ensemble.rules[i].topology
                );
            }
        }
    }
}
