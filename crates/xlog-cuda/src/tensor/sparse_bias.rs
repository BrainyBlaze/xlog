//! Sparse CSR structural attention bias with per-pass, per-head weights `w_{head,r}^{(t)}`
//! and exact deterministic reverse-mode gradients.

use super::*;

/// Maximum sequence length supported by the 48 KiB FP32 shared-memory softmax bias buffer.
pub const MAX_SPARSE_BIAS_SEQUENCE: usize = 12_288;

/// One sparse COO attention-bias edge `(rule_slot, q_row, k_col, edge_val)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseAttentionEdge {
    /// Zero-based rule slot indexing `rule_weights`.
    pub rule_slot: u32,
    /// Query token row in `0..sequence`.
    pub q_row: u32,
    /// Key token column in `0..sequence`.
    pub k_col: u32,
    /// Finite FP32 edge strength multiplied by `w_{head, rule_slot}^{(t)}`.
    pub edge_val: f32,
}

/// Host-side CSR-packed sparse structural attention bias with deterministic ordering.
///
/// `rule_weights` has row-major shape `[pass_count, heads, num_rules]`, where:
/// - `pass_count == 1` ties weights across all refinement passes, and
/// - `pass_count == DEPTHS` assigns distinct per-pass per-head weights `w_{head,r}^{(t)}`.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseAttentionBiasHost {
    pub sequence: usize,
    pub pass_count: usize,
    pub heads: usize,
    pub num_rules: usize,
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u32>,
    pub rule_slot: Vec<u32>,
    pub edge_val: Vec<f32>,
    pub orig_edge_idx: Vec<u32>,
    pub rule_weights: Vec<f32>,
}

impl SparseAttentionBiasHost {
    /// Validate and deterministically pack COO edges into CSR with explicit per-pass, per-head
    /// weights `pass_head_rule_weights` of length `pass_count * heads * num_rules`.
    pub fn from_coo_per_pass(
        sequence: usize,
        pass_count: usize,
        heads: usize,
        num_rules: usize,
        edges: &[SparseAttentionEdge],
        pass_head_rule_weights: &[f32],
    ) -> Result<Self> {
        if sequence == 0 || sequence > MAX_SPARSE_BIAS_SEQUENCE {
            return Err(failure(format!(
                "sparse attention bias sequence {sequence} out of range 1..={MAX_SPARSE_BIAS_SEQUENCE}"
            )));
        }
        if pass_count == 0 || heads == 0 {
            return Err(failure(
                "sparse attention bias requires positive pass_count and heads",
            ));
        }
        let expected_weights = pass_count
            .checked_mul(heads)
            .and_then(|v| v.checked_mul(num_rules))
            .ok_or_else(|| failure("sparse attention bias weight count overflow"))?;
        if pass_head_rule_weights.len() != expected_weights {
            return Err(failure(format!(
                "sparse attention bias weight length {} differs from pass_count({pass_count}) * heads({heads}) * num_rules({num_rules}) = {expected_weights}",
                pass_head_rule_weights.len()
            )));
        }
        if num_rules > u32::MAX as usize || heads > u32::MAX as usize {
            return Err(failure(
                "sparse attention bias rule or head count exceeds u32",
            ));
        }
        if edges.len() > u32::MAX as usize {
            return Err(failure("sparse attention bias edge count exceeds u32"));
        }
        for (idx, &w) in pass_head_rule_weights.iter().enumerate() {
            if !w.is_finite() {
                return Err(failure(format!(
                    "sparse attention bias rule_weights[{idx}] must be finite"
                )));
            }
        }
        let seq_u32 = sequence as u32;
        let num_rules_u32 = num_rules as u32;

        let mut indexed: Vec<(u32, u32, u32, u32, f32)> = Vec::with_capacity(edges.len());
        for (orig_idx, edge) in edges.iter().enumerate() {
            if edge.q_row >= seq_u32 || edge.k_col >= seq_u32 {
                return Err(failure(format!(
                    "sparse attention bias edge {orig_idx} coordinate ({}, {}) out of range 0..{sequence}",
                    edge.q_row, edge.k_col
                )));
            }
            if edge.rule_slot >= num_rules_u32 {
                return Err(failure(format!(
                    "sparse attention bias edge {orig_idx} rule_slot {} out of range 0..{num_rules}",
                    edge.rule_slot
                )));
            }
            if !edge.edge_val.is_finite() {
                return Err(failure(format!(
                    "sparse attention bias edge {orig_idx} edge_val must be finite"
                )));
            }
            indexed.push((
                edge.q_row,
                edge.k_col,
                edge.rule_slot,
                orig_idx as u32,
                edge.edge_val,
            ));
        }

        // Total order guarantees identical floating-point accumulation order across runs.
        indexed.sort_unstable_by_key(|&(q, k, r, orig, _)| (q, k, r, orig));

        let mut row_ptr = vec![0u32; sequence + 1];
        let mut col_idx = Vec::with_capacity(indexed.len());
        let mut rule_slot = Vec::with_capacity(indexed.len());
        let mut edge_val = Vec::with_capacity(indexed.len());
        let mut orig_edge_idx = Vec::with_capacity(indexed.len());

        for (q, k, r, orig, val) in indexed {
            row_ptr[q as usize + 1] += 1;
            col_idx.push(k);
            rule_slot.push(r);
            edge_val.push(val);
            orig_edge_idx.push(orig);
        }
        for row in 0..sequence {
            row_ptr[row + 1] += row_ptr[row];
        }

        Ok(Self {
            sequence,
            pass_count,
            heads,
            num_rules,
            row_ptr,
            col_idx,
            rule_slot,
            edge_val,
            orig_edge_idx,
            rule_weights: pass_head_rule_weights.to_vec(),
        })
    }

    /// Broadcast 1D rule weights `[num_rules]` uniformly across `pass_count` passes and `heads`.
    pub fn from_coo(
        sequence: usize,
        pass_count: usize,
        heads: usize,
        edges: &[SparseAttentionEdge],
        shared_rule_weights: &[f32],
    ) -> Result<Self> {
        let num_rules = shared_rule_weights.len();
        let total = pass_count
            .checked_mul(heads)
            .and_then(|v| v.checked_mul(num_rules))
            .ok_or_else(|| failure("sparse attention bias weight count overflow"))?;
        let mut expanded = Vec::with_capacity(total);
        for _ in 0..(pass_count * heads) {
            expanded.extend_from_slice(shared_rule_weights);
        }
        Self::from_coo_per_pass(sequence, pass_count, heads, num_rules, edges, &expanded)
    }

    /// True when no active bias edges or rule weights are present.
    pub fn is_empty(&self) -> bool {
        self.col_idx.is_empty() || self.num_rules == 0
    }

    /// Number of sparse COO edges packed in this CSR structure.
    pub fn num_edges(&self) -> usize {
        self.col_idx.len()
    }
}

/// Device-resident CSR sparse structural attention bias ready for GPU softmax kernels.
#[derive(Clone)]
pub struct SparseAttentionBias {
    pub(super) device: usize,
    pub(super) sequence: usize,
    pub(super) pass_count: usize,
    pub(super) heads: usize,
    pub(super) num_rules: usize,
    pub(super) num_edges: usize,
    pub(super) row_ptr: Arc<TrackedCudaSlice<u32>>,
    pub(super) col_idx: Arc<TrackedCudaSlice<u32>>,
    pub(super) rule_slot: Arc<TrackedCudaSlice<u32>>,
    pub(super) edge_val: Arc<TrackedCudaSlice<f32>>,
    pub(super) orig_edge_idx: Arc<TrackedCudaSlice<u32>>,
    pub(super) rule_weights: Arc<TrackedCudaSlice<f32>>,
}

impl SparseAttentionBias {
    /// Number of sequence tokens covered by `row_ptr`.
    pub fn sequence(&self) -> usize {
        self.sequence
    }

    /// Number of distinct pass slices (`1` = tied, `DEPTHS` = per-pass).
    pub fn pass_count(&self) -> usize {
        self.pass_count
    }

    /// Number of attention heads per pass slice.
    pub fn heads(&self) -> usize {
        self.heads
    }

    /// Number of rule weight slots per head.
    pub fn num_rules(&self) -> usize {
        self.num_rules
    }

    /// Number of sparse edges.
    pub fn num_edges(&self) -> usize {
        self.num_edges
    }

    pub(super) fn pass_slot(&self, pass_idx: usize) -> usize {
        if self.pass_count == 1 {
            0
        } else {
            pass_idx % self.pass_count
        }
    }

    pub(super) fn pass_weights_ptr(&self, pass_idx: usize) -> u64 {
        let slot = self.pass_slot(pass_idx);
        let offset_elems = slot * self.heads * self.num_rules;
        self.rule_weights.device_ptr_value() + (offset_elems * size_of::<f32>()) as u64
    }
}

/// Exact reverse-mode FP32 gradients accumulated across all relational-bias attention layers.
#[derive(Clone)]
pub struct SparseAttentionBiasGrads {
    /// Number of pass slices (`1` = tied, `DEPTHS` = per-pass).
    pub pass_count: usize,
    /// Number of attention heads per pass slice.
    pub heads: usize,
    /// Number of rule slots per head.
    pub num_rules: usize,
    /// `[pass_count * heads, num_rules]` FP32 gradient `∂L/∂w_{head,r}^{(t)}`.
    pub grad_rule_weights: NativeTensor,
    /// `[1, num_edges]` FP32 gradient `∂L/∂edge_val[e]` restored to caller COO edge order.
    pub grad_edge_val: NativeTensor,
}

impl SparseAttentionBiasGrads {
    pub(super) fn pass_grad_weights_ptr(&self, pass_idx: usize) -> u64 {
        let slot = if self.pass_count == 1 {
            0
        } else {
            pass_idx % self.pass_count
        };
        let offset_elems = slot * self.heads * self.num_rules;
        self.grad_rule_weights.pointer() + (offset_elems * size_of::<f32>()) as u64
    }
}

/// Output of a non-mutating single-example reverse pass (`evaluate_vjp_only`).
pub struct TensorVjpOutput {
    /// Exact scalar forward loss for this example.
    pub loss: f32,
    /// Optional FP32 cotangent `dL/d(arg)` for the requested input argument (e.g. factorized prior).
    pub input_cotangent: Option<NativeTensor>,
    /// Optional FP32 attention-bias gradients accumulated across relational-bias attention layers.
    pub sparse_bias_grads: Option<SparseAttentionBiasGrads>,
}

impl TensorExecutor {
    /// Upload a validated CSR sparse attention bias structure to the executor's CUDA device.
    /// Returns `Ok(None)` when `host.is_empty()` so callers execute the zero-overhead fast path.
    pub fn upload_sparse_attention_bias(
        &self,
        host: &SparseAttentionBiasHost,
    ) -> Result<Option<SparseAttentionBias>> {
        if host.is_empty() {
            return Ok(None);
        }
        let mut row_ptr = self.workspace_buffer::<u32>(host.row_ptr.len())?;
        self.provider
            .htod_sync_copy_into_tracked(&host.row_ptr, &mut row_ptr)?;
        let mut col_idx = self.workspace_buffer::<u32>(host.col_idx.len())?;
        self.provider
            .htod_sync_copy_into_tracked(&host.col_idx, &mut col_idx)?;
        let mut rule_slot = self.workspace_buffer::<u32>(host.rule_slot.len())?;
        self.provider
            .htod_sync_copy_into_tracked(&host.rule_slot, &mut rule_slot)?;
        let mut edge_val = self.workspace_buffer::<f32>(host.edge_val.len())?;
        self.provider
            .htod_sync_copy_into_tracked(&host.edge_val, &mut edge_val)?;
        let mut orig_edge_idx = self.workspace_buffer::<u32>(host.orig_edge_idx.len())?;
        self.provider
            .htod_sync_copy_into_tracked(&host.orig_edge_idx, &mut orig_edge_idx)?;
        let mut rule_weights = self.workspace_buffer::<f32>(host.rule_weights.len())?;
        self.provider
            .htod_sync_copy_into_tracked(&host.rule_weights, &mut rule_weights)?;

        Ok(Some(SparseAttentionBias {
            device: self.provider.device().ordinal(),
            sequence: host.sequence,
            pass_count: host.pass_count,
            heads: host.heads,
            num_rules: host.num_rules,
            num_edges: host.col_idx.len(),
            row_ptr: Arc::new(row_ptr),
            col_idx: Arc::new(col_idx),
            rule_slot: Arc::new(rule_slot),
            edge_val: Arc::new(edge_val),
            orig_edge_idx: Arc::new(orig_edge_idx),
            rule_weights: Arc::new(rule_weights),
        }))
    }
}
