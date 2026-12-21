//! XLOG GPU Circuit Format (XGCF) - host-side representation and CPU evaluator.

use std::collections::HashMap;

use xlog_core::{Result, XlogError};

use crate::circuit_numeric::{
    circuit_logsumexp, validate_circuit_gradient_values, validate_circuit_log_weight_pair,
    validate_circuit_value,
};

/// Batched semiring evaluation output: `(root_values, grad_log_true, grad_log_false)`.
pub type BatchedSemiringGrads = (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
/// Node opcode in the structure-of-arrays XLOG GPU Circuit Format.
pub enum XgcfNodeType {
    /// Boolean false constant.
    Const0 = 0,
    /// Boolean true constant.
    Const1 = 1,
    /// Signed literal whose variable is stored in [`Xgcf::lit`].
    Lit = 2,
    /// Conjunction over the node's child range.
    And = 3,
    /// Deterministic disjunction over the node's child range.
    Or = 4,
    /// Binary decision with explicit false and true children.
    Decision = 5,
}

/// Differentiable additive-space semiring used to evaluate and differentiate XGCF circuits.
///
/// All variants represent conjunction (`And`) as addition (`+`) with multiplicative identity
/// `0.0` (`Const1`), and parameterize disjunction (`Or` / `Decision`) plus the additive zero
/// element (`Const0`):
///
/// - [`SemiringKind::LogProb`]: exact log-probability `(logsumexp, +, -∞, 0)` with softmax adjoints.
/// - [`SemiringKind::TropicalMaxPlus`]: MPE / Viterbi `(max, +, -∞, 0)` with symmetric `1/k`
///   subgradient splitting across tied maximum branches.
/// - [`SemiringKind::TropicalMinPlus`]: minimum-cost proof `(min, +, +∞, 0)` with symmetric `1/k`
///   subgradient splitting across tied minimum branches.
/// - [`SemiringKind::SmoothMax`]: temperature-annealed smooth tropical max
///   `((1/β) log ∑ exp(β x_i), +, -∞, 0)` with exact `softmax(β x)` gradients (`β = 1` equals
///   `LogProb`; `β → +∞` converges monotonically to `TropicalMaxPlus`).
/// - [`SemiringKind::SmoothMin`]: temperature-annealed smooth tropical min
///   `(-(1/β) log ∑ exp(-β x_i), +, +∞, 0)` with exact `softmin(β x)` gradients (`β → +∞`
///   converges monotonically to `TropicalMinPlus`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SemiringKind {
    /// Exact log-probability semiring `(logsumexp, +, -∞, 0)`.
    LogProb,
    /// Max-plus tropical (Viterbi / MPE) semiring `(max, +, -∞, 0)`.
    TropicalMaxPlus,
    /// Min-plus tropical (shortest-path / min-cost proof) semiring `(min, +, +∞, 0)`.
    TropicalMinPlus,
    /// Smooth max-plus relaxation with strictly positive finite inverse temperature `beta`.
    SmoothMax {
        /// Strictly positive finite inverse temperature (`beta > 0.0`).
        beta: f64,
    },
    /// Smooth min-plus relaxation with strictly positive finite inverse temperature `beta`.
    SmoothMin {
        /// Strictly positive finite inverse temperature (`beta > 0.0`).
        beta: f64,
    },
}

impl SemiringKind {
    /// Kernel ABI opcode for `LogProb`.
    pub const MODE_LOG_PROB: u32 = 0;
    /// Kernel ABI opcode for `TropicalMaxPlus`.
    pub const MODE_TROPICAL_MAX_PLUS: u32 = 1;
    /// Kernel ABI opcode for `TropicalMinPlus`.
    pub const MODE_TROPICAL_MIN_PLUS: u32 = 2;
    /// Kernel ABI opcode for `SmoothMax`.
    pub const MODE_SMOOTH_MAX: u32 = 3;
    /// Kernel ABI opcode for `SmoothMin`.
    pub const MODE_SMOOTH_MIN: u32 = 4;

    /// Validate semiring hyperparameters (`beta > 0` and finite for smooth variants).
    pub fn validate(self) -> Result<()> {
        match self {
            Self::SmoothMax { beta } | Self::SmoothMin { beta } => {
                if !beta.is_finite() || beta <= 0.0 {
                    return Err(XlogError::Compilation(format!(
                        "semiring inverse temperature beta must be finite and > 0, got {beta}"
                    )));
                }
                Ok(())
            }
            Self::LogProb | Self::TropicalMaxPlus | Self::TropicalMinPlus => Ok(()),
        }
    }

    /// Return the stable CUDA kernel ABI opcode matching `semantic_measure.cuh`.
    pub fn kernel_mode(self) -> u32 {
        match self {
            Self::LogProb => Self::MODE_LOG_PROB,
            Self::TropicalMaxPlus => Self::MODE_TROPICAL_MAX_PLUS,
            Self::TropicalMinPlus => Self::MODE_TROPICAL_MIN_PLUS,
            Self::SmoothMax { .. } => Self::MODE_SMOOTH_MAX,
            Self::SmoothMin { .. } => Self::MODE_SMOOTH_MIN,
        }
    }

    /// Return the inverse temperature parameter passed to CUDA kernels (`1.0` when unused).
    pub fn kernel_beta(self) -> f64 {
        match self {
            Self::SmoothMax { beta } | Self::SmoothMin { beta } => beta,
            Self::LogProb | Self::TropicalMaxPlus | Self::TropicalMinPlus => 1.0,
        }
    }

    /// Additive zero element (`Const0`) of this semiring.
    pub fn zero(self) -> f64 {
        match self {
            Self::LogProb | Self::TropicalMaxPlus | Self::SmoothMax { .. } => f64::NEG_INFINITY,
            Self::TropicalMinPlus | Self::SmoothMin { .. } => f64::INFINITY,
        }
    }

    /// Multiplicative identity element (`Const1`) of this semiring.
    pub fn one(self) -> f64 {
        0.0
    }

    /// Returns `true` when `value` equals the absorbing additive zero of this semiring.
    pub fn is_zero(self, value: f64) -> bool {
        match self {
            Self::LogProb | Self::TropicalMaxPlus | Self::SmoothMax { .. } => {
                value.is_infinite() && value.is_sign_negative()
            }
            Self::TropicalMinPlus | Self::SmoothMin { .. } => {
                value.is_infinite() && value.is_sign_positive()
            }
        }
    }

    /// Disjunctive addition (`⊕`) over a slice of branch values.
    pub fn add_slice(self, values: &[f64]) -> Result<f64> {
        self.validate()?;
        for &v in values {
            if v.is_nan() {
                return Err(XlogError::Compilation(
                    "semiring disjunction encountered NaN".to_string(),
                ));
            }
        }
        if values.is_empty() {
            return Ok(self.zero());
        }
        match self {
            Self::LogProb => circuit_logsumexp(values),
            Self::TropicalMaxPlus => {
                let mut best = f64::NEG_INFINITY;
                for &v in values {
                    if v > best {
                        best = v;
                    }
                }
                Ok(best)
            }
            Self::TropicalMinPlus => {
                let mut best = f64::INFINITY;
                for &v in values {
                    if v < best {
                        best = v;
                    }
                }
                Ok(best)
            }
            Self::SmoothMax { beta } => {
                let mut best = f64::NEG_INFINITY;
                for &v in values {
                    if v > best {
                        best = v;
                    }
                }
                if best.is_infinite() {
                    return Ok(best);
                }
                let mut sum = 0.0;
                for &v in values {
                    if !self.is_zero(v) {
                        sum += (beta * (v - best)).exp();
                    }
                }
                Ok(best + sum.ln() / beta)
            }
            Self::SmoothMin { beta } => {
                let mut best = f64::INFINITY;
                for &v in values {
                    if v < best {
                        best = v;
                    }
                }
                if best.is_infinite() {
                    return Ok(best);
                }
                let mut sum = 0.0;
                for &v in values {
                    if !self.is_zero(v) {
                        sum += (-beta * (v - best)).exp();
                    }
                }
                Ok(best - sum.ln() / beta)
            }
        }
    }

    /// Binary disjunctive addition (`a ⊕ b`).
    pub fn add2(self, a: f64, b: f64) -> Result<f64> {
        self.add_slice(&[a, b])
    }

    /// Normalized reverse-mode derivative (or symmetric Clarke subgradient) weights
    /// `∂(⊕_i x_i) / ∂x_i` for a slice of branch values.
    pub fn branch_weights(self, values: &[f64]) -> Result<Vec<f64>> {
        self.validate()?;
        for &v in values {
            if v.is_nan() {
                return Err(XlogError::Compilation(
                    "semiring backward branch weights encountered NaN".to_string(),
                ));
            }
        }
        let mut out = vec![0.0; values.len()];
        if values.is_empty() {
            return Ok(out);
        }

        match self {
            Self::LogProb | Self::SmoothMax { .. } => {
                let beta = self.kernel_beta();
                let mut best = f64::NEG_INFINITY;
                for &v in values {
                    if v > best {
                        best = v;
                    }
                }
                if self.is_zero(best) {
                    return Ok(out);
                }
                if best.is_infinite() && best.is_sign_positive() {
                    let count = values
                        .iter()
                        .filter(|&&v| v.is_infinite() && v.is_sign_positive())
                        .count();
                    let share = 1.0 / (count as f64);
                    for (slot, &v) in out.iter_mut().zip(values.iter()) {
                        if v.is_infinite() && v.is_sign_positive() {
                            *slot = share;
                        }
                    }
                    return Ok(out);
                }
                let mut sum = 0.0;
                for (slot, &v) in out.iter_mut().zip(values.iter()) {
                    if !self.is_zero(v) {
                        let w = (beta * (v - best)).exp();
                        *slot = w;
                        sum += w;
                    }
                }
                if sum > 0.0 {
                    for slot in &mut out {
                        *slot /= sum;
                    }
                }
                Ok(out)
            }
            Self::SmoothMin { beta } => {
                let mut best = f64::INFINITY;
                for &v in values {
                    if v < best {
                        best = v;
                    }
                }
                if self.is_zero(best) {
                    return Ok(out);
                }
                if best.is_infinite() && best.is_sign_negative() {
                    let count = values
                        .iter()
                        .filter(|&&v| v.is_infinite() && v.is_sign_negative())
                        .count();
                    let share = 1.0 / (count as f64);
                    for (slot, &v) in out.iter_mut().zip(values.iter()) {
                        if v.is_infinite() && v.is_sign_negative() {
                            *slot = share;
                        }
                    }
                    return Ok(out);
                }
                let mut sum = 0.0;
                for (slot, &v) in out.iter_mut().zip(values.iter()) {
                    if !self.is_zero(v) {
                        let w = (-beta * (v - best)).exp();
                        *slot = w;
                        sum += w;
                    }
                }
                if sum > 0.0 {
                    for slot in &mut out {
                        *slot /= sum;
                    }
                }
                Ok(out)
            }
            Self::TropicalMaxPlus => {
                let mut best = f64::NEG_INFINITY;
                for &v in values {
                    if v > best {
                        best = v;
                    }
                }
                if self.is_zero(best) {
                    return Ok(out);
                }
                let count = values.iter().filter(|&&v| v == best).count();
                let share = 1.0 / (count as f64);
                for (slot, &v) in out.iter_mut().zip(values.iter()) {
                    if v == best {
                        *slot = share;
                    }
                }
                Ok(out)
            }
            Self::TropicalMinPlus => {
                let mut best = f64::INFINITY;
                for &v in values {
                    if v < best {
                        best = v;
                    }
                }
                if self.is_zero(best) {
                    return Ok(out);
                }
                let count = values.iter().filter(|&&v| v == best).count();
                let share = 1.0 / (count as f64);
                for (slot, &v) in out.iter_mut().zip(values.iter()) {
                    if v == best {
                        *slot = share;
                    }
                }
                Ok(out)
            }
        }
    }

    /// Binary specialization of [`Self::branch_weights`] avoiding heap allocation.
    pub fn branch_weights2(self, a: f64, b: f64) -> Result<(f64, f64)> {
        self.validate()?;
        if a.is_nan() || b.is_nan() {
            return Err(XlogError::Compilation(
                "semiring backward branch weights encountered NaN".to_string(),
            ));
        }
        let a_zero = self.is_zero(a);
        let b_zero = self.is_zero(b);
        if a_zero && b_zero {
            return Ok((0.0, 0.0));
        }
        if a_zero {
            return Ok((0.0, 1.0));
        }
        if b_zero {
            return Ok((1.0, 0.0));
        }
        match self {
            Self::LogProb | Self::SmoothMax { .. } => {
                let beta = self.kernel_beta();
                let best = if a > b { a } else { b };
                if best.is_infinite() && best.is_sign_positive() {
                    return match (a.is_infinite(), b.is_infinite()) {
                        (true, true) => Ok((0.5, 0.5)),
                        (true, false) => Ok((1.0, 0.0)),
                        (false, true) => Ok((0.0, 1.0)),
                        (false, false) => Ok((0.0, 0.0)),
                    };
                }
                let wa = (beta * (a - best)).exp();
                let wb = (beta * (b - best)).exp();
                let sum = wa + wb;
                if sum > 0.0 {
                    Ok((wa / sum, wb / sum))
                } else {
                    Ok((0.0, 0.0))
                }
            }
            Self::SmoothMin { beta } => {
                let best = if a < b { a } else { b };
                if best.is_infinite() && best.is_sign_negative() {
                    return match (a.is_infinite(), b.is_infinite()) {
                        (true, true) => Ok((0.5, 0.5)),
                        (true, false) => Ok((1.0, 0.0)),
                        (false, true) => Ok((0.0, 1.0)),
                        (false, false) => Ok((0.0, 0.0)),
                    };
                }
                let wa = (-beta * (a - best)).exp();
                let wb = (-beta * (b - best)).exp();
                let sum = wa + wb;
                if sum > 0.0 {
                    Ok((wa / sum, wb / sum))
                } else {
                    Ok((0.0, 0.0))
                }
            }
            Self::TropicalMaxPlus => {
                if a > b {
                    Ok((1.0, 0.0))
                } else if b > a {
                    Ok((0.0, 1.0))
                } else {
                    Ok((0.5, 0.5))
                }
            }
            Self::TropicalMinPlus => {
                if a < b {
                    Ok((1.0, 0.0))
                } else if b < a {
                    Ok((0.0, 1.0))
                } else {
                    Ok((0.5, 0.5))
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
/// Host-side structure-of-arrays representation of a compiled probabilistic circuit.
pub struct Xgcf {
    /// Opcode for every node.
    pub node_type: Vec<XgcfNodeType>,
    /// CSR offsets into [`Self::child_indices`] for each node.
    pub child_offsets: Vec<u32>,
    /// Flattened children of conjunction and disjunction nodes.
    pub child_indices: Vec<u32>,
    /// Signed DIMACS literal for each literal node, or zero otherwise.
    pub lit: Vec<i32>,
    /// Decision variable for each decision node, or zero otherwise.
    pub decision_var: Vec<u32>,
    /// False-branch child for each decision node.
    pub decision_child_false: Vec<u32>,
    /// True-branch child for each decision node.
    pub decision_child_true: Vec<u32>,
    /// Circuit root node indices.
    pub roots: Vec<u32>,
    /// CSR offsets into [`Self::level_nodes`] for bottom-up evaluation levels.
    pub level_offsets: Vec<u32>,
    /// Node indices ordered by bottom-up evaluation level.
    pub level_nodes: Vec<u32>,
}

impl Xgcf {
    /// Return a semantically equivalent circuit that is **smooth** with respect to
    /// the subset of variables marked as random in `is_random_var`.
    ///
    /// Smoothness guarantees that, for any OR/DECISION node, all branches mention
    /// the same set of random variables. This makes WMC evaluation and gradients
    /// correct even when evidence/queries force random variables in non-smooth
    /// Decision-DNNF outputs.
    pub fn smooth_random_vars(&self, is_random_var: &[bool]) -> Result<Self> {
        XgcfSmoother::new(self, is_random_var)?.smooth()
    }

    /// Evaluates the circuit's weighted model count in log space on the CPU.
    pub fn eval_log_wmc<F>(&self, var_log_weights: F) -> Result<f64>
    where
        F: Fn(u32) -> (f64, f64),
    {
        if self.roots.len() != 1 {
            return Err(XlogError::Compilation(format!(
                "XGCF eval expects exactly 1 root, got {}",
                self.roots.len()
            )));
        }

        let n = self.node_type.len();
        if self.child_offsets.len() != n + 1 {
            return Err(XlogError::Compilation(format!(
                "XGCF invariant violation: child_offsets len {} != num_nodes+1 ({})",
                self.child_offsets.len(),
                n + 1
            )));
        }
        if self.lit.len() != n
            || self.decision_var.len() != n
            || self.decision_child_false.len() != n
            || self.decision_child_true.len() != n
        {
            return Err(XlogError::Compilation(
                "XGCF invariant violation: per-node arrays length mismatch".to_string(),
            ));
        }
        if self.level_offsets.is_empty() || *self.level_offsets.first().unwrap() != 0 {
            return Err(XlogError::Compilation(
                "XGCF invariant violation: level_offsets must start at 0".to_string(),
            ));
        }
        if *self.level_offsets.last().unwrap() != self.level_nodes.len() as u32 {
            return Err(XlogError::Compilation(
                "XGCF invariant violation: level_offsets last != level_nodes.len".to_string(),
            ));
        }

        let mut values: Vec<f64> = vec![0.0; n];

        let num_levels = self.level_offsets.len() - 1;
        for level in 0..num_levels {
            let start = self.level_offsets[level] as usize;
            let end = self.level_offsets[level + 1] as usize;
            for &node_u32 in &self.level_nodes[start..end] {
                let idx = node_u32 as usize;
                let v = match self.node_type[idx] {
                    XgcfNodeType::Const0 => f64::NEG_INFINITY,
                    XgcfNodeType::Const1 => 0.0,
                    XgcfNodeType::Lit => {
                        let lit = self.lit[idx];
                        if lit == 0 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF invariant violation: LIT node {} has lit=0",
                                idx
                            )));
                        }
                        let var = lit.unsigned_abs();
                        let (t, f) = validate_circuit_log_weight_pair(var_log_weights(var))?;
                        if lit > 0 {
                            t
                        } else {
                            f
                        }
                    }
                    XgcfNodeType::And => {
                        let c0 = self.child_offsets[idx] as usize;
                        let c1 = self.child_offsets[idx + 1] as usize;
                        if c0 == c1 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF eval error: AND node {} has no children",
                                idx
                            )));
                        }
                        let mut acc = 0.0;
                        for &child in &self.child_indices[c0..c1] {
                            acc += values[child as usize];
                        }
                        acc
                    }
                    XgcfNodeType::Or => {
                        let c0 = self.child_offsets[idx] as usize;
                        let c1 = self.child_offsets[idx + 1] as usize;
                        if c0 == c1 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF eval error: OR node {} has no children",
                                idx
                            )));
                        }
                        let mut branch_vals: Vec<f64> = Vec::with_capacity(c1 - c0);
                        for &child in &self.child_indices[c0..c1] {
                            branch_vals.push(values[child as usize]);
                        }
                        circuit_logsumexp(&branch_vals)?
                    }
                    XgcfNodeType::Decision => {
                        let var = self.decision_var[idx];
                        if var == 0 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF invariant violation: DECISION node {} has var=0",
                                idx
                            )));
                        }
                        let child_false = self.decision_child_false[idx] as usize;
                        let child_true = self.decision_child_true[idx] as usize;
                        let (t, f) = validate_circuit_log_weight_pair(var_log_weights(var))?;
                        circuit_logsumexp(&[f + values[child_false], t + values[child_true]])?
                    }
                };
                values[idx] = validate_circuit_value(v)?;
            }
        }

        Ok(values[self.roots[0] as usize])
    }

    /// Evaluates log weighted model count and literal log-weight gradients on the CPU.
    pub fn eval_log_wmc_and_grads(
        &self,
        var_log_weights: &[(f64, f64)],
    ) -> Result<(f64, Vec<f64>, Vec<f64>)> {
        if self.roots.len() != 1 {
            return Err(XlogError::Compilation(format!(
                "XGCF eval expects exactly 1 root, got {}",
                self.roots.len()
            )));
        }

        let n = self.node_type.len();
        if self.child_offsets.len() != n + 1 {
            return Err(XlogError::Compilation(format!(
                "XGCF invariant violation: child_offsets len {} != num_nodes+1 ({})",
                self.child_offsets.len(),
                n + 1
            )));
        }
        if self.lit.len() != n
            || self.decision_var.len() != n
            || self.decision_child_false.len() != n
            || self.decision_child_true.len() != n
        {
            return Err(XlogError::Compilation(
                "XGCF invariant violation: per-node arrays length mismatch".to_string(),
            ));
        }
        if self.level_offsets.is_empty() || *self.level_offsets.first().unwrap() != 0 {
            return Err(XlogError::Compilation(
                "XGCF invariant violation: level_offsets must start at 0".to_string(),
            ));
        }
        if *self.level_offsets.last().unwrap() != self.level_nodes.len() as u32 {
            return Err(XlogError::Compilation(
                "XGCF invariant violation: level_offsets last != level_nodes.len".to_string(),
            ));
        }

        let mut max_var: u32 = 0;
        for (&ty, &lit) in self.node_type.iter().zip(self.lit.iter()) {
            if ty == XgcfNodeType::Lit && lit != 0 {
                max_var = max_var.max(lit.unsigned_abs());
            }
        }
        for &var in &self.decision_var {
            max_var = max_var.max(var);
        }

        let weights_len = (max_var as usize) + 1;
        if var_log_weights.len() < weights_len {
            return Err(XlogError::Compilation(format!(
                "XGCF eval expects weight table len >= {}, got {}",
                weights_len,
                var_log_weights.len()
            )));
        }
        let mut values: Vec<f64> = vec![0.0; n];

        let num_levels = self.level_offsets.len() - 1;
        for level in 0..num_levels {
            let start = self.level_offsets[level] as usize;
            let end = self.level_offsets[level + 1] as usize;
            for &node_u32 in &self.level_nodes[start..end] {
                let idx = node_u32 as usize;
                let v = match self.node_type[idx] {
                    XgcfNodeType::Const0 => f64::NEG_INFINITY,
                    XgcfNodeType::Const1 => 0.0,
                    XgcfNodeType::Lit => {
                        let lit = self.lit[idx];
                        if lit == 0 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF invariant violation: LIT node {} has lit=0",
                                idx
                            )));
                        }
                        let var = lit.unsigned_abs();
                        let (t, f) =
                            validate_circuit_log_weight_pair(var_log_weights[var as usize])?;
                        if lit > 0 {
                            t
                        } else {
                            f
                        }
                    }
                    XgcfNodeType::And => {
                        let c0 = self.child_offsets[idx] as usize;
                        let c1 = self.child_offsets[idx + 1] as usize;
                        if c0 == c1 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF eval error: AND node {} has no children",
                                idx
                            )));
                        }
                        let mut acc = 0.0;
                        for &child in &self.child_indices[c0..c1] {
                            acc += values[child as usize];
                        }
                        acc
                    }
                    XgcfNodeType::Or => {
                        let c0 = self.child_offsets[idx] as usize;
                        let c1 = self.child_offsets[idx + 1] as usize;
                        if c0 == c1 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF eval error: OR node {} has no children",
                                idx
                            )));
                        }
                        let mut branch_vals: Vec<f64> = Vec::with_capacity(c1 - c0);
                        for &child in &self.child_indices[c0..c1] {
                            branch_vals.push(values[child as usize]);
                        }
                        circuit_logsumexp(&branch_vals)?
                    }
                    XgcfNodeType::Decision => {
                        let var = self.decision_var[idx];
                        if var == 0 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF invariant violation: DECISION node {} has var=0",
                                idx
                            )));
                        }
                        let child_false = self.decision_child_false[idx] as usize;
                        let child_true = self.decision_child_true[idx] as usize;
                        let (t, f) =
                            validate_circuit_log_weight_pair(var_log_weights[var as usize])?;
                        circuit_logsumexp(&[f + values[child_false], t + values[child_true]])?
                    }
                };
                values[idx] = validate_circuit_value(v)?;
            }
        }

        let root_idx = self.roots[0] as usize;
        let log_z = values[root_idx];

        let mut adj: Vec<f64> = vec![0.0; n];
        adj[root_idx] = 1.0;

        let mut grad_true: Vec<f64> = vec![0.0; weights_len];
        let mut grad_false: Vec<f64> = vec![0.0; weights_len];

        for level in (0..num_levels).rev() {
            let start = self.level_offsets[level] as usize;
            let end = self.level_offsets[level + 1] as usize;
            for &node_u32 in &self.level_nodes[start..end] {
                let idx = node_u32 as usize;
                let a = adj[idx];
                if a == 0.0 {
                    continue;
                }

                match self.node_type[idx] {
                    XgcfNodeType::Const0 | XgcfNodeType::Const1 => {}
                    XgcfNodeType::Lit => {
                        let lit = self.lit[idx];
                        if lit == 0 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF invariant violation: LIT node {} has lit=0",
                                idx
                            )));
                        }
                        let var = lit.unsigned_abs() as usize;
                        if lit > 0 {
                            grad_true[var] += a;
                        } else {
                            grad_false[var] += a;
                        }
                    }
                    XgcfNodeType::And => {
                        let c0 = self.child_offsets[idx] as usize;
                        let c1 = self.child_offsets[idx + 1] as usize;
                        for &child in &self.child_indices[c0..c1] {
                            adj[child as usize] += a;
                        }
                    }
                    XgcfNodeType::Or => {
                        let parent_v = values[idx];
                        if parent_v.is_infinite() && parent_v.is_sign_negative() {
                            continue;
                        }
                        let c0 = self.child_offsets[idx] as usize;
                        let c1 = self.child_offsets[idx + 1] as usize;
                        for &child in &self.child_indices[c0..c1] {
                            let child_idx = child as usize;
                            let child_v = values[child_idx];
                            if child_v.is_infinite() && child_v.is_sign_negative() {
                                continue;
                            }
                            let ratio = (child_v - parent_v).exp();
                            if ratio != 0.0 {
                                adj[child_idx] += a * ratio;
                            }
                        }
                    }
                    XgcfNodeType::Decision => {
                        let var = self.decision_var[idx] as usize;
                        if var == 0 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF invariant violation: DECISION node {} has var=0",
                                idx
                            )));
                        }

                        let parent_v = values[idx];
                        if parent_v.is_infinite() && parent_v.is_sign_negative() {
                            continue;
                        }

                        let child_false = self.decision_child_false[idx] as usize;
                        let child_true = self.decision_child_true[idx] as usize;
                        let (t, f) = var_log_weights[var];

                        let vf = values[child_false];
                        let vt = values[child_true];

                        let mut p_false = 0.0;
                        let mut p_true = 0.0;
                        if !(vf.is_infinite() && vf.is_sign_negative()) {
                            p_false = (f + vf - parent_v).exp();
                        }
                        if !(vt.is_infinite() && vt.is_sign_negative()) {
                            p_true = (t + vt - parent_v).exp();
                        }

                        if p_false != 0.0 {
                            adj[child_false] += a * p_false;
                            grad_false[var] += a * p_false;
                        }
                        if p_true != 0.0 {
                            adj[child_true] += a * p_true;
                            grad_true[var] += a * p_true;
                        }
                    }
                }
            }
        }

        validate_circuit_gradient_values(&grad_true, &grad_false)?;
        Ok((log_z, grad_true, grad_false))
    }

    /// Evaluates the circuit under an arbitrary differentiable additive-space [`SemiringKind`].
    ///
    /// - For [`SemiringKind::LogProb`], this matches [`Self::eval_log_wmc`] on all valid circuits.
    /// - For [`SemiringKind::TropicalMaxPlus`] and [`SemiringKind::SmoothMax`], weights represent
    ///   additive log-scores (higher is better; `Const0 = -∞`).
    /// - For [`SemiringKind::TropicalMinPlus`] and [`SemiringKind::SmoothMin`], weights represent
    ///   additive proof costs (lower is better; `Const0 = +∞`).
    pub fn eval_semiring<F>(&self, semiring: SemiringKind, var_weights: F) -> Result<f64>
    where
        F: Fn(u32) -> (f64, f64),
    {
        semiring.validate()?;
        self.validate_structure()?;

        let n = self.node_type.len();
        let mut values: Vec<f64> = vec![0.0; n];
        let mut branch_buf: Vec<f64> = Vec::new();

        let num_levels = self.level_offsets.len() - 1;
        for level in 0..num_levels {
            let start = self.level_offsets[level] as usize;
            let end = self.level_offsets[level + 1] as usize;
            for &node_u32 in &self.level_nodes[start..end] {
                let idx = node_u32 as usize;
                let v = match self.node_type[idx] {
                    XgcfNodeType::Const0 => semiring.zero(),
                    XgcfNodeType::Const1 => semiring.one(),
                    XgcfNodeType::Lit => {
                        let lit = self.lit[idx];
                        if lit == 0 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF invariant violation: LIT node {} has lit=0",
                                idx
                            )));
                        }
                        let var = lit.unsigned_abs();
                        let (t, f) = validate_circuit_log_weight_pair(var_weights(var))?;
                        if lit > 0 {
                            t
                        } else {
                            f
                        }
                    }
                    XgcfNodeType::And => {
                        let c0 = self.child_offsets[idx] as usize;
                        let c1 = self.child_offsets[idx + 1] as usize;
                        if c0 == c1 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF eval error: AND node {} has no children",
                                idx
                            )));
                        }
                        semiring_mul_children(semiring, &self.child_indices[c0..c1], &values)?
                    }
                    XgcfNodeType::Or => {
                        let c0 = self.child_offsets[idx] as usize;
                        let c1 = self.child_offsets[idx + 1] as usize;
                        if c0 == c1 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF eval error: OR node {} has no children",
                                idx
                            )));
                        }
                        branch_buf.clear();
                        for &child in &self.child_indices[c0..c1] {
                            branch_buf.push(values[child as usize]);
                        }
                        semiring.add_slice(&branch_buf)?
                    }
                    XgcfNodeType::Decision => {
                        let var = self.decision_var[idx];
                        if var == 0 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF invariant violation: DECISION node {} has var=0",
                                idx
                            )));
                        }
                        let child_false = self.decision_child_false[idx] as usize;
                        let child_true = self.decision_child_true[idx] as usize;
                        let (t, f) = validate_circuit_log_weight_pair(var_weights(var))?;
                        let false_branch = semiring_mul2(semiring, f, values[child_false])?;
                        let true_branch = semiring_mul2(semiring, t, values[child_true])?;
                        semiring.add2(false_branch, true_branch)?
                    }
                };
                values[idx] = validate_circuit_value(v)?;
            }
        }

        Ok(values[self.roots[0] as usize])
    }

    /// Evaluates the circuit under [`SemiringKind`] and computes reverse-mode gradients
    /// (or symmetric Clarke subgradients for tropical semirings) with respect to each
    /// variable's `(true, false)` additive weight pair.
    pub fn eval_semiring_and_grads(
        &self,
        semiring: SemiringKind,
        var_weights: &[(f64, f64)],
    ) -> Result<(f64, Vec<f64>, Vec<f64>)> {
        semiring.validate()?;
        self.validate_structure()?;

        let max_var = max_var_in_circuit(self)?;
        let weights_len = (max_var as usize) + 1;
        if var_weights.len() < weights_len {
            return Err(XlogError::Compilation(format!(
                "XGCF eval expects weight table len >= {}, got {}",
                weights_len,
                var_weights.len()
            )));
        }

        let n = self.node_type.len();
        let mut values: Vec<f64> = vec![0.0; n];
        let mut branch_buf: Vec<f64> = Vec::new();

        let num_levels = self.level_offsets.len() - 1;
        for level in 0..num_levels {
            let start = self.level_offsets[level] as usize;
            let end = self.level_offsets[level + 1] as usize;
            for &node_u32 in &self.level_nodes[start..end] {
                let idx = node_u32 as usize;
                let v = match self.node_type[idx] {
                    XgcfNodeType::Const0 => semiring.zero(),
                    XgcfNodeType::Const1 => semiring.one(),
                    XgcfNodeType::Lit => {
                        let lit = self.lit[idx];
                        let var = lit.unsigned_abs();
                        let (t, f) = validate_circuit_log_weight_pair(var_weights[var as usize])?;
                        if lit > 0 {
                            t
                        } else {
                            f
                        }
                    }
                    XgcfNodeType::And => {
                        let c0 = self.child_offsets[idx] as usize;
                        let c1 = self.child_offsets[idx + 1] as usize;
                        if c0 == c1 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF eval error: AND node {} has no children",
                                idx
                            )));
                        }
                        semiring_mul_children(semiring, &self.child_indices[c0..c1], &values)?
                    }
                    XgcfNodeType::Or => {
                        let c0 = self.child_offsets[idx] as usize;
                        let c1 = self.child_offsets[idx + 1] as usize;
                        if c0 == c1 {
                            return Err(XlogError::Compilation(format!(
                                "XGCF eval error: OR node {} has no children",
                                idx
                            )));
                        }
                        branch_buf.clear();
                        for &child in &self.child_indices[c0..c1] {
                            branch_buf.push(values[child as usize]);
                        }
                        semiring.add_slice(&branch_buf)?
                    }
                    XgcfNodeType::Decision => {
                        let var = self.decision_var[idx];
                        let child_false = self.decision_child_false[idx] as usize;
                        let child_true = self.decision_child_true[idx] as usize;
                        let (t, f) = validate_circuit_log_weight_pair(var_weights[var as usize])?;
                        let false_branch = semiring_mul2(semiring, f, values[child_false])?;
                        let true_branch = semiring_mul2(semiring, t, values[child_true])?;
                        semiring.add2(false_branch, true_branch)?
                    }
                };
                values[idx] = validate_circuit_value(v)?;
            }
        }

        let root_idx = self.roots[0] as usize;
        let root_value = values[root_idx];

        let mut adj: Vec<f64> = vec![0.0; n];
        adj[root_idx] = 1.0;

        let mut grad_true: Vec<f64> = vec![0.0; weights_len];
        let mut grad_false: Vec<f64> = vec![0.0; weights_len];

        for level in (0..num_levels).rev() {
            let start = self.level_offsets[level] as usize;
            let end = self.level_offsets[level + 1] as usize;
            for &node_u32 in &self.level_nodes[start..end] {
                let idx = node_u32 as usize;
                let a = adj[idx];
                if a == 0.0 || semiring.is_zero(values[idx]) {
                    continue;
                }

                match self.node_type[idx] {
                    XgcfNodeType::Const0 | XgcfNodeType::Const1 => {}
                    XgcfNodeType::Lit => {
                        let lit = self.lit[idx];
                        let var = lit.unsigned_abs() as usize;
                        if lit > 0 {
                            grad_true[var] += a;
                        } else {
                            grad_false[var] += a;
                        }
                    }
                    XgcfNodeType::And => {
                        let c0 = self.child_offsets[idx] as usize;
                        let c1 = self.child_offsets[idx + 1] as usize;
                        for &child in &self.child_indices[c0..c1] {
                            adj[child as usize] += a;
                        }
                    }
                    XgcfNodeType::Or => {
                        let c0 = self.child_offsets[idx] as usize;
                        let c1 = self.child_offsets[idx + 1] as usize;
                        branch_buf.clear();
                        for &child in &self.child_indices[c0..c1] {
                            branch_buf.push(values[child as usize]);
                        }
                        let weights = semiring.branch_weights(&branch_buf)?;
                        for (&child, w) in self.child_indices[c0..c1].iter().zip(weights) {
                            if w != 0.0 {
                                adj[child as usize] += a * w;
                            }
                        }
                    }
                    XgcfNodeType::Decision => {
                        let var = self.decision_var[idx] as usize;
                        let child_false = self.decision_child_false[idx] as usize;
                        let child_true = self.decision_child_true[idx] as usize;
                        let (t, f) = var_weights[var];
                        let false_branch = semiring_mul2(semiring, f, values[child_false])?;
                        let true_branch = semiring_mul2(semiring, t, values[child_true])?;
                        let (w_false, w_true) =
                            semiring.branch_weights2(false_branch, true_branch)?;
                        if w_false != 0.0 {
                            adj[child_false] += a * w_false;
                            grad_false[var] += a * w_false;
                        }
                        if w_true != 0.0 {
                            adj[child_true] += a * w_true;
                            grad_true[var] += a * w_true;
                        }
                    }
                }
            }
        }

        validate_circuit_gradient_values(&grad_true, &grad_false)?;
        Ok((root_value, grad_true, grad_false))
    }

    /// Evaluates a batch of independent variable-weight assignments over the same
    /// circuit under [`SemiringKind`].
    pub fn eval_semiring_batched(
        &self,
        semiring: SemiringKind,
        var_weights_batch: &[&[(f64, f64)]],
    ) -> Result<Vec<f64>> {
        semiring.validate()?;
        let mut out = Vec::with_capacity(var_weights_batch.len());
        for weights in var_weights_batch {
            let max_var = max_var_in_circuit(self)?;
            let needed = (max_var as usize) + 1;
            if weights.len() < needed {
                return Err(XlogError::Compilation(format!(
                    "XGCF batched eval expects weight table len >= {}, got {}",
                    needed,
                    weights.len()
                )));
            }
            out.push(self.eval_semiring(semiring, |var| weights[var as usize])?);
        }
        Ok(out)
    }

    /// Evaluates a batch of independent variable-weight assignments and returns
    /// root values plus reverse-mode vector-Jacobian products scaled by optional
    /// per-world upstream cotangents `grad_out` (default `1.0` per world).
    pub fn eval_semiring_and_grads_batched(
        &self,
        semiring: SemiringKind,
        var_weights_batch: &[&[(f64, f64)]],
        grad_out: Option<&[f64]>,
    ) -> Result<BatchedSemiringGrads> {
        semiring.validate()?;
        if let Some(cotangents) = grad_out {
            if cotangents.len() != var_weights_batch.len() {
                return Err(XlogError::Compilation(format!(
                    "XGCF batched grad_out len {} != batch_size {}",
                    cotangents.len(),
                    var_weights_batch.len()
                )));
            }
            for (idx, &g) in cotangents.iter().enumerate() {
                if !g.is_finite() {
                    return Err(XlogError::Compilation(format!(
                        "XGCF batched grad_out[{idx}] must be finite"
                    )));
                }
            }
        }
        let batch_size = var_weights_batch.len();
        let mut values = Vec::with_capacity(batch_size);
        let mut grads_true = Vec::with_capacity(batch_size);
        let mut grads_false = Vec::with_capacity(batch_size);

        for (q, weights) in var_weights_batch.iter().enumerate() {
            let (v, mut gt, mut gf) = self.eval_semiring_and_grads(semiring, weights)?;
            let scale = grad_out.map(|g| g[q]).unwrap_or(1.0);
            if scale != 1.0 {
                for g in &mut gt {
                    *g *= scale;
                }
                for g in &mut gf {
                    *g *= scale;
                }
                validate_circuit_gradient_values(&gt, &gf)?;
            }
            values.push(v);
            grads_true.push(gt);
            grads_false.push(gf);
        }
        Ok((values, grads_true, grads_false))
    }

    fn validate_structure(&self) -> Result<()> {
        if self.roots.len() != 1 {
            return Err(XlogError::Compilation(format!(
                "XGCF eval expects exactly 1 root, got {}",
                self.roots.len()
            )));
        }
        let n = self.node_type.len();
        if self.child_offsets.len() != n + 1 {
            return Err(XlogError::Compilation(format!(
                "XGCF invariant violation: child_offsets len {} != num_nodes+1 ({})",
                self.child_offsets.len(),
                n + 1
            )));
        }
        if self.lit.len() != n
            || self.decision_var.len() != n
            || self.decision_child_false.len() != n
            || self.decision_child_true.len() != n
        {
            return Err(XlogError::Compilation(
                "XGCF invariant violation: per-node arrays length mismatch".to_string(),
            ));
        }
        if self.level_offsets.is_empty() || *self.level_offsets.first().unwrap() != 0 {
            return Err(XlogError::Compilation(
                "XGCF invariant violation: level_offsets must start at 0".to_string(),
            ));
        }
        if *self.level_offsets.last().unwrap() != self.level_nodes.len() as u32 {
            return Err(XlogError::Compilation(
                "XGCF invariant violation: level_offsets last != level_nodes.len".to_string(),
            ));
        }
        Ok(())
    }
}

fn semiring_mul2(semiring: SemiringKind, a: f64, b: f64) -> Result<f64> {
    if a.is_nan() || b.is_nan() {
        return Err(XlogError::Compilation(
            "semiring conjunction encountered NaN".to_string(),
        ));
    }
    if semiring.is_zero(a) || semiring.is_zero(b) {
        return Ok(semiring.zero());
    }
    Ok(a + b)
}

fn semiring_mul_children(semiring: SemiringKind, children: &[u32], values: &[f64]) -> Result<f64> {
    let mut has_zero = false;
    let mut acc = semiring.one();
    for &child in children {
        let v = values[child as usize];
        if v.is_nan() {
            return Err(XlogError::Compilation(
                "semiring conjunction encountered NaN".to_string(),
            ));
        }
        if semiring.is_zero(v) {
            has_zero = true;
        } else {
            acc += v;
        }
    }
    if has_zero {
        Ok(semiring.zero())
    } else {
        Ok(acc)
    }
}

fn max_var_in_circuit(circuit: &Xgcf) -> Result<u32> {
    let mut max_var: u32 = 0;
    for (&ty, &lit) in circuit.node_type.iter().zip(circuit.lit.iter()) {
        if ty == XgcfNodeType::Lit {
            if lit == 0 {
                return Err(XlogError::Compilation(
                    "XGCF invariant violation: LIT node has lit=0".to_string(),
                ));
            }
            max_var = max_var.max(lit.unsigned_abs());
        }
    }
    for (&ty, &var) in circuit.node_type.iter().zip(circuit.decision_var.iter()) {
        if ty == XgcfNodeType::Decision {
            if var == 0 {
                return Err(XlogError::Compilation(
                    "XGCF invariant violation: DECISION node has var=0".to_string(),
                ));
            }
            max_var = max_var.max(var);
        }
    }
    Ok(max_var)
}

fn merge_union_sorted(a: &[u32], b: &[u32], out: &mut Vec<u32>) {
    out.clear();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < a.len() && j < b.len() {
        let va = a[i];
        let vb = b[j];
        if va == vb {
            out.push(va);
            i += 1;
            j += 1;
        } else if va < vb {
            out.push(va);
            i += 1;
        } else {
            out.push(vb);
            j += 1;
        }
    }
    if i < a.len() {
        out.extend_from_slice(&a[i..]);
    }
    if j < b.len() {
        out.extend_from_slice(&b[j..]);
    }
}

fn sorted_difference(a: &[u32], b: &[u32], out: &mut Vec<u32>) {
    out.clear();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < a.len() {
        let va = a[i];
        while j < b.len() && b[j] < va {
            j += 1;
        }
        if j < b.len() && b[j] == va {
            i += 1;
            j += 1;
            continue;
        }
        out.push(va);
        i += 1;
    }
}

fn insert_sorted_unique(sorted: &mut Vec<u32>, var: u32) {
    match sorted.binary_search(&var) {
        Ok(_) => {}
        Err(pos) => sorted.insert(pos, var),
    }
}

fn compute_random_support(circuit: &Xgcf, is_random_var: &[bool]) -> Result<Vec<Vec<u32>>> {
    let n = circuit.node_type.len();
    let mut support: Vec<Vec<u32>> = vec![Vec::new(); n];

    let num_levels = circuit.level_offsets.len().saturating_sub(1);
    for level in 0..num_levels {
        let start = circuit.level_offsets[level] as usize;
        let end = circuit.level_offsets[level + 1] as usize;
        for &node_u32 in &circuit.level_nodes[start..end] {
            let idx = node_u32 as usize;
            match circuit.node_type[idx] {
                XgcfNodeType::Const0 | XgcfNodeType::Const1 => {}
                XgcfNodeType::Lit => {
                    let lit = circuit.lit[idx];
                    if lit == 0 {
                        return Err(XlogError::Compilation(format!(
                            "XGCF invariant violation: LIT node {} has lit=0",
                            idx
                        )));
                    }
                    let var = lit.unsigned_abs() as usize;
                    if var < is_random_var.len() && is_random_var[var] {
                        support[idx].push(var as u32);
                    }
                }
                XgcfNodeType::And | XgcfNodeType::Or => {
                    let c0 = circuit.child_offsets[idx] as usize;
                    let c1 = circuit.child_offsets[idx + 1] as usize;
                    let mut acc: Vec<u32> = Vec::new();
                    let mut tmp: Vec<u32> = Vec::new();
                    for &child in &circuit.child_indices[c0..c1] {
                        let child_idx = child as usize;
                        merge_union_sorted(&acc, &support[child_idx], &mut tmp);
                        std::mem::swap(&mut acc, &mut tmp);
                    }
                    support[idx] = acc;
                }
                XgcfNodeType::Decision => {
                    let var = circuit.decision_var[idx];
                    if var == 0 {
                        return Err(XlogError::Compilation(format!(
                            "XGCF invariant violation: DECISION node {} has var=0",
                            idx
                        )));
                    }
                    let child_false = circuit.decision_child_false[idx] as usize;
                    let child_true = circuit.decision_child_true[idx] as usize;

                    let mut acc: Vec<u32> = Vec::new();
                    merge_union_sorted(&support[child_false], &support[child_true], &mut acc);

                    let var_usize = var as usize;
                    if var_usize < is_random_var.len() && is_random_var[var_usize] {
                        insert_sorted_unique(&mut acc, var);
                    }
                    support[idx] = acc;
                }
            }
        }
    }

    Ok(support)
}

struct XgcfSmoother<'a> {
    input: &'a Xgcf,
    is_random_var: &'a [bool],
    support: Vec<Vec<u32>>,
}

impl<'a> XgcfSmoother<'a> {
    fn new(input: &'a Xgcf, is_random_var: &'a [bool]) -> Result<Self> {
        let n = input.node_type.len();
        if input.child_offsets.len() != n + 1 {
            return Err(XlogError::Compilation(format!(
                "XGCF invariant violation: child_offsets len {} != num_nodes+1 ({})",
                input.child_offsets.len(),
                n + 1
            )));
        }
        if input.lit.len() != n
            || input.decision_var.len() != n
            || input.decision_child_false.len() != n
            || input.decision_child_true.len() != n
        {
            return Err(XlogError::Compilation(
                "XGCF invariant violation: per-node arrays length mismatch".to_string(),
            ));
        }

        let max_var = max_var_in_circuit(input)?;
        if is_random_var.len() <= (max_var as usize) {
            return Err(XlogError::Compilation(format!(
                "XGCF smoothing expects is_random_var len >= {}, got {}",
                (max_var as usize) + 1,
                is_random_var.len()
            )));
        }

        let support = compute_random_support(input, is_random_var)?;
        Ok(Self {
            input,
            is_random_var,
            support,
        })
    }

    fn smooth(&self) -> Result<Xgcf> {
        XgcfSmoothBuilder::new(self.input).smooth(self.is_random_var, &self.support)
    }
}

struct XgcfSmoothBuilder<'a> {
    input: &'a Xgcf,
    node_type: Vec<XgcfNodeType>,
    child_offsets: Vec<u32>,
    child_indices: Vec<u32>,
    lit: Vec<i32>,
    decision_var: Vec<u32>,
    decision_child_false: Vec<u32>,
    decision_child_true: Vec<u32>,
    old_to_new: Vec<Option<u32>>,
    lit_cache: HashMap<i32, u32>,
    tautology_cache: HashMap<u32, u32>,
    const0: u32,
    const1: u32,
}

impl<'a> XgcfSmoothBuilder<'a> {
    fn new(input: &'a Xgcf) -> Self {
        let mut b = Self {
            input,
            node_type: Vec::new(),
            child_offsets: Vec::new(),
            child_indices: Vec::new(),
            lit: Vec::new(),
            decision_var: Vec::new(),
            decision_child_false: Vec::new(),
            decision_child_true: Vec::new(),
            old_to_new: Vec::new(),
            lit_cache: HashMap::new(),
            tautology_cache: HashMap::new(),
            const0: 0,
            const1: 0,
        };

        b.const0 = b.push_const(false);
        b.const1 = b.push_const(true);
        b
    }

    fn push_base_node(&mut self, ty: XgcfNodeType) -> u32 {
        let idx = u32::try_from(self.node_type.len()).expect("XGCF node index overflow");
        self.node_type.push(ty);
        self.child_offsets.push(self.child_indices.len() as u32);
        self.lit.push(0);
        self.decision_var.push(0);
        self.decision_child_false.push(0);
        self.decision_child_true.push(0);
        idx
    }

    fn push_const(&mut self, value: bool) -> u32 {
        self.push_base_node(if value {
            XgcfNodeType::Const1
        } else {
            XgcfNodeType::Const0
        })
    }

    fn get_lit_node(&mut self, lit: i32) -> Result<u32> {
        if lit == 0 {
            return Err(XlogError::Compilation(
                "Cannot create XGCF LIT for 0 literal".to_string(),
            ));
        }
        if let Some(&idx) = self.lit_cache.get(&lit) {
            return Ok(idx);
        }
        let idx = self.push_base_node(XgcfNodeType::Lit);
        self.lit[idx as usize] = lit;
        self.lit_cache.insert(lit, idx);
        Ok(idx)
    }

    fn push_and(&mut self, mut children: Vec<u32>) -> Result<u32> {
        if children.contains(&self.const0) {
            return Ok(self.const0);
        }
        children.retain(|&c| c != self.const1);
        children.sort();
        children.dedup();
        match children.as_slice() {
            [] => Ok(self.const1),
            [only] => Ok(*only),
            _ => {
                let idx = self.push_base_node(XgcfNodeType::And);
                self.child_indices.extend_from_slice(&children);
                Ok(idx)
            }
        }
    }

    fn push_or(&mut self, mut children: Vec<u32>) -> Result<u32> {
        children.retain(|&c| c != self.const0);
        children.sort();
        children.dedup();
        match children.as_slice() {
            [] => Ok(self.const0),
            [only] => Ok(*only),
            _ => {
                let idx = self.push_base_node(XgcfNodeType::Or);
                self.child_indices.extend_from_slice(&children);
                Ok(idx)
            }
        }
    }

    fn push_decision(&mut self, var: u32, child_false: u32, child_true: u32) -> Result<u32> {
        if var == 0 {
            return Err(XlogError::Compilation(
                "Cannot create XGCF DECISION with var=0".to_string(),
            ));
        }
        let idx = self.push_base_node(XgcfNodeType::Decision);
        self.decision_var[idx as usize] = var;
        self.decision_child_false[idx as usize] = child_false;
        self.decision_child_true[idx as usize] = child_true;
        Ok(idx)
    }

    fn tautology_decision(&mut self, var: u32) -> Result<u32> {
        if let Some(&idx) = self.tautology_cache.get(&var) {
            return Ok(idx);
        }
        let idx = self.push_decision(var, self.const1, self.const1)?;
        self.tautology_cache.insert(var, idx);
        Ok(idx)
    }

    fn smooth(mut self, is_random_var: &[bool], support: &[Vec<u32>]) -> Result<Xgcf> {
        let n = self.input.node_type.len();
        self.old_to_new = vec![None; n];

        let num_levels = self.input.level_offsets.len().saturating_sub(1);
        for level in 0..num_levels {
            let start = self.input.level_offsets[level] as usize;
            let end = self.input.level_offsets[level + 1] as usize;
            for &node_u32 in &self.input.level_nodes[start..end] {
                let idx = node_u32 as usize;

                let new_idx = match self.input.node_type[idx] {
                    XgcfNodeType::Const0 => self.const0,
                    XgcfNodeType::Const1 => self.const1,
                    XgcfNodeType::Lit => {
                        let lit = self.input.lit[idx];
                        self.get_lit_node(lit)?
                    }
                    XgcfNodeType::And => {
                        let c0 = self.input.child_offsets[idx] as usize;
                        let c1 = self.input.child_offsets[idx + 1] as usize;
                        let mut children: Vec<u32> = Vec::with_capacity(c1 - c0);
                        for &child in &self.input.child_indices[c0..c1] {
                            let child_idx = child as usize;
                            let mapped = self.old_to_new[child_idx].ok_or_else(|| {
                                XlogError::Compilation(format!(
                                    "XGCF smoothing error: missing mapped child {} for AND node {}",
                                    child_idx, idx
                                ))
                            })?;
                            children.push(mapped);
                        }
                        self.push_and(children)?
                    }
                    XgcfNodeType::Or => {
                        let parent_support = &support[idx];
                        let c0 = self.input.child_offsets[idx] as usize;
                        let c1 = self.input.child_offsets[idx + 1] as usize;
                        let mut wrapped_children: Vec<u32> = Vec::with_capacity(c1 - c0);
                        let mut missing: Vec<u32> = Vec::new();
                        for &child in &self.input.child_indices[c0..c1] {
                            let child_idx = child as usize;
                            let child_new = self.old_to_new[child_idx].ok_or_else(|| {
                                XlogError::Compilation(format!(
                                    "XGCF smoothing error: missing mapped child {} for OR node {}",
                                    child_idx, idx
                                ))
                            })?;

                            let child_support = &support[child_idx];
                            sorted_difference(parent_support, child_support, &mut missing);

                            if missing.is_empty() {
                                wrapped_children.push(child_new);
                            } else {
                                let mut and_children: Vec<u32> =
                                    Vec::with_capacity(1 + missing.len());
                                and_children.push(child_new);
                                for &var in &missing {
                                    let var_usize = var as usize;
                                    if var_usize < is_random_var.len() && is_random_var[var_usize] {
                                        and_children.push(self.tautology_decision(var)?);
                                    }
                                }
                                wrapped_children.push(self.push_and(and_children)?);
                            }
                        }
                        self.push_or(wrapped_children)?
                    }
                    XgcfNodeType::Decision => {
                        let var = self.input.decision_var[idx];
                        let child_false_old = self.input.decision_child_false[idx] as usize;
                        let child_true_old = self.input.decision_child_true[idx] as usize;

                        let child_false_new = self.old_to_new[child_false_old].ok_or_else(|| {
                            XlogError::Compilation(format!(
                                "XGCF smoothing error: missing mapped decision false child {} for node {}",
                                child_false_old, idx
                            ))
                        })?;
                        let child_true_new = self.old_to_new[child_true_old].ok_or_else(|| {
                            XlogError::Compilation(format!(
                                "XGCF smoothing error: missing mapped decision true child {} for node {}",
                                child_true_old, idx
                            ))
                        })?;

                        let mut union_children: Vec<u32> = Vec::new();
                        merge_union_sorted(
                            &support[child_false_old],
                            &support[child_true_old],
                            &mut union_children,
                        );

                        if union_children.binary_search(&var).is_ok() {
                            return Err(XlogError::Compilation(format!(
                                "XGCF smoothing error: decision var {} appears in child support at node {}",
                                var, idx
                            )));
                        }

                        let mut missing: Vec<u32> = Vec::new();

                        sorted_difference(&union_children, &support[child_false_old], &mut missing);
                        let new_false = if missing.is_empty() {
                            child_false_new
                        } else {
                            let mut and_children: Vec<u32> = Vec::with_capacity(1 + missing.len());
                            and_children.push(child_false_new);
                            for &v in &missing {
                                let v_usize = v as usize;
                                if v_usize < is_random_var.len() && is_random_var[v_usize] {
                                    and_children.push(self.tautology_decision(v)?);
                                }
                            }
                            self.push_and(and_children)?
                        };

                        sorted_difference(&union_children, &support[child_true_old], &mut missing);
                        let new_true = if missing.is_empty() {
                            child_true_new
                        } else {
                            let mut and_children: Vec<u32> = Vec::with_capacity(1 + missing.len());
                            and_children.push(child_true_new);
                            for &v in &missing {
                                let v_usize = v as usize;
                                if v_usize < is_random_var.len() && is_random_var[v_usize] {
                                    and_children.push(self.tautology_decision(v)?);
                                }
                            }
                            self.push_and(and_children)?
                        };

                        self.push_decision(var, new_false, new_true)?
                    }
                };

                self.old_to_new[idx] = Some(new_idx);
            }
        }

        // Finalize offsets (sentinel).
        self.child_offsets.push(self.child_indices.len() as u32);

        let mut roots: Vec<u32> = Vec::with_capacity(self.input.roots.len());
        for &root in &self.input.roots {
            let idx = root as usize;
            let mapped = self.old_to_new[idx].ok_or_else(|| {
                XlogError::Compilation(format!(
                    "XGCF smoothing error: missing mapped root node {}",
                    idx
                ))
            })?;
            roots.push(mapped);
        }

        let (level_offsets, level_nodes) = levelize_xgcf(
            &self.node_type,
            &self.child_offsets,
            &self.child_indices,
            &self.decision_child_false,
            &self.decision_child_true,
            &roots,
        )?;

        Ok(Xgcf {
            node_type: self.node_type,
            child_offsets: self.child_offsets,
            child_indices: self.child_indices,
            lit: self.lit,
            decision_var: self.decision_var,
            decision_child_false: self.decision_child_false,
            decision_child_true: self.decision_child_true,
            roots,
            level_offsets,
            level_nodes,
        })
    }
}

/// Builds bottom-up levels for the reachable nodes of a validated XGCF circuit.
pub fn levelize_xgcf(
    node_type: &[XgcfNodeType],
    child_offsets: &[u32],
    child_indices: &[u32],
    decision_child_false: &[u32],
    decision_child_true: &[u32],
    roots: &[u32],
) -> Result<(Vec<u32>, Vec<u32>)> {
    let n = node_type.len();
    let mut levels: Vec<Option<u32>> = vec![None; n];
    let mut visiting: Vec<bool> = vec![false; n];

    #[expect(
        clippy::too_many_arguments,
        reason = "recursive levelization keeps the immutable circuit tables and its two mutable traversal-state tables explicit"
    )]
    fn level_of(
        idx: usize,
        node_type: &[XgcfNodeType],
        child_offsets: &[u32],
        child_indices: &[u32],
        decision_child_false: &[u32],
        decision_child_true: &[u32],
        levels: &mut [Option<u32>],
        visiting: &mut [bool],
    ) -> Result<u32> {
        if let Some(lvl) = levels[idx] {
            return Ok(lvl);
        }
        if visiting[idx] {
            return Err(XlogError::Compilation(format!(
                "XGCF levelize error: cycle detected at node {}",
                idx
            )));
        }
        visiting[idx] = true;

        let lvl = match node_type[idx] {
            XgcfNodeType::Const0 | XgcfNodeType::Const1 | XgcfNodeType::Lit => 0,
            XgcfNodeType::And | XgcfNodeType::Or => {
                let c0 = child_offsets[idx] as usize;
                let c1 = child_offsets[idx + 1] as usize;
                let mut max_child = 0u32;
                for &child in &child_indices[c0..c1] {
                    max_child = max_child.max(level_of(
                        child as usize,
                        node_type,
                        child_offsets,
                        child_indices,
                        decision_child_false,
                        decision_child_true,
                        levels,
                        visiting,
                    )?);
                }
                max_child + 1
            }
            XgcfNodeType::Decision => {
                let lf = level_of(
                    decision_child_false[idx] as usize,
                    node_type,
                    child_offsets,
                    child_indices,
                    decision_child_false,
                    decision_child_true,
                    levels,
                    visiting,
                )?;
                let lt = level_of(
                    decision_child_true[idx] as usize,
                    node_type,
                    child_offsets,
                    child_indices,
                    decision_child_false,
                    decision_child_true,
                    levels,
                    visiting,
                )?;
                lf.max(lt) + 1
            }
        };

        visiting[idx] = false;
        levels[idx] = Some(lvl);
        Ok(lvl)
    }

    for &root in roots {
        level_of(
            root as usize,
            node_type,
            child_offsets,
            child_indices,
            decision_child_false,
            decision_child_true,
            &mut levels,
            &mut visiting,
        )?;
    }

    let max_level = levels.iter().flatten().copied().max().unwrap_or(0);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); (max_level as usize) + 1];
    for (i, lvl) in levels.iter().enumerate().take(n) {
        let Some(lvl) = lvl else {
            continue;
        };
        buckets[*lvl as usize].push(i as u32);
    }

    let mut level_offsets: Vec<u32> = Vec::with_capacity(buckets.len() + 1);
    let mut level_nodes: Vec<u32> = Vec::new();
    level_offsets.push(0);
    for bucket in buckets {
        level_nodes.extend(bucket);
        level_offsets.push(level_nodes.len() as u32);
    }
    Ok((level_offsets, level_nodes))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a rich multi-level XGCF circuit exercising Const0, Const1, Lit, And, Or, and Decision:
    ///   branch_a = x1 ∧ (x2 ∨ ¬x3)
    ///   branch_b = Decision(x2, false: x3, true: Const1) ∧ x1
    ///   branch_c = Const0
    ///   root = Or(branch_a, branch_b, branch_c)
    fn build_test_circuit() -> Xgcf {
        // Nodes:
        // 0: Const0
        // 1: Const1
        // 2: Lit(+1)
        // 3: Lit(+2)
        // 4: Lit(-3)
        // 5: Lit(+3)
        // 6: Or(3, 4)                  -- x2 ∨ ¬x3
        // 7: And(2, 6)                 -- branch_a
        // 8: Decision(var=2, f=5, t=1) -- (¬x2 ∧ x3) ∨ (x2 ∧ 1)
        // 9: And(8, 2)                 -- branch_b
        // 10: Or(7, 9, 0)              -- root
        let node_type = vec![
            XgcfNodeType::Const0,
            XgcfNodeType::Const1,
            XgcfNodeType::Lit,
            XgcfNodeType::Lit,
            XgcfNodeType::Lit,
            XgcfNodeType::Lit,
            XgcfNodeType::Or,
            XgcfNodeType::And,
            XgcfNodeType::Decision,
            XgcfNodeType::And,
            XgcfNodeType::Or,
        ];
        let mut child_indices = Vec::new();
        let mut child_offsets = Vec::with_capacity(node_type.len() + 1);
        for (idx, ty) in node_type.iter().enumerate() {
            child_offsets.push(child_indices.len() as u32);
            match (idx, ty) {
                (6, XgcfNodeType::Or) => child_indices.extend_from_slice(&[3, 4]),
                (7, XgcfNodeType::And) => child_indices.extend_from_slice(&[2, 6]),
                (9, XgcfNodeType::And) => child_indices.extend_from_slice(&[8, 2]),
                (10, XgcfNodeType::Or) => child_indices.extend_from_slice(&[7, 9, 0]),
                _ => {}
            }
        }
        child_offsets.push(child_indices.len() as u32);

        let lit = vec![0, 0, 1, 2, -3, 3, 0, 0, 0, 0, 0];
        let decision_var = vec![0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0];
        let decision_child_false = vec![0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0];
        let decision_child_true = vec![0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0];
        let roots = vec![10];
        let (level_offsets, level_nodes) = levelize_xgcf(
            &node_type,
            &child_offsets,
            &child_indices,
            &decision_child_false,
            &decision_child_true,
            &roots,
        )
        .expect("levelize test circuit");

        Xgcf {
            node_type,
            child_offsets,
            child_indices,
            lit,
            decision_var,
            decision_child_false,
            decision_child_true,
            roots,
            level_offsets,
            level_nodes,
        }
    }

    #[test]
    fn log_prob_semiring_matches_canonical_eval_log_wmc_and_smooth_max_beta_one() {
        let circuit = build_test_circuit();
        let weights = vec![
            (0.0, 0.0),
            ((-0.35_f64), (-1.21_f64)),
            ((-0.80_f64), (-0.59_f64)),
            ((-0.22_f64), (-1.62_f64)),
        ];

        let expected_v = circuit
            .eval_log_wmc(|var| weights[var as usize])
            .expect("eval_log_wmc");
        let (expected_v2, expected_gt, expected_gf) = circuit
            .eval_log_wmc_and_grads(&weights)
            .expect("eval_log_wmc_and_grads");
        assert!((expected_v - expected_v2).abs() < 1e-12);

        for semiring in [SemiringKind::LogProb, SemiringKind::SmoothMax { beta: 1.0 }] {
            let v = circuit
                .eval_semiring(semiring, |var| weights[var as usize])
                .expect("eval_semiring");
            let (v2, gt, gf) = circuit
                .eval_semiring_and_grads(semiring, &weights)
                .expect("eval_semiring_and_grads");
            assert!(
                (v - expected_v).abs() < 1e-12,
                "{semiring:?}: {v} vs {expected_v}"
            );
            assert!((v2 - expected_v).abs() < 1e-12);
            for var in 1..weights.len() {
                assert!(
                    (gt[var] - expected_gt[var]).abs() < 1e-12,
                    "{semiring:?} grad_true[{var}]: {} vs {}",
                    gt[var],
                    expected_gt[var]
                );
                assert!(
                    (gf[var] - expected_gf[var]).abs() < 1e-12,
                    "{semiring:?} grad_false[{var}]: {} vs {}",
                    gf[var],
                    expected_gf[var]
                );
            }
        }
    }

    #[test]
    fn smooth_semiring_gradients_match_central_finite_differences() {
        let circuit = build_test_circuit();
        let base_weights = vec![(0.0, 0.0), (-0.45, -1.10), (-0.92, -0.51), (-0.31, -1.38)];
        let eps = 1e-6;

        for semiring in [
            SemiringKind::LogProb,
            SemiringKind::SmoothMax { beta: 0.5 },
            SemiringKind::SmoothMax { beta: 4.5 },
            SemiringKind::SmoothMin { beta: 0.5 },
            SemiringKind::SmoothMin { beta: 4.5 },
        ] {
            let (v, gt, gf) = circuit
                .eval_semiring_and_grads(semiring, &base_weights)
                .expect("eval_semiring_and_grads");
            assert!(v.is_finite());

            for var in 1..base_weights.len() {
                let mut plus = base_weights.clone();
                let mut minus = base_weights.clone();
                plus[var].0 += eps;
                minus[var].0 -= eps;
                let fd_t = (circuit
                    .eval_semiring(semiring, |k| plus[k as usize])
                    .unwrap()
                    - circuit
                        .eval_semiring(semiring, |k| minus[k as usize])
                        .unwrap())
                    / (2.0 * eps);
                assert!(
                    (gt[var] - fd_t).abs() < 1e-6,
                    "{semiring:?} true[{var}]: analytic={} fd={fd_t}",
                    gt[var]
                );

                let mut plus = base_weights.clone();
                let mut minus = base_weights.clone();
                plus[var].1 += eps;
                minus[var].1 -= eps;
                let fd_f = (circuit
                    .eval_semiring(semiring, |k| plus[k as usize])
                    .unwrap()
                    - circuit
                        .eval_semiring(semiring, |k| minus[k as usize])
                        .unwrap())
                    / (2.0 * eps);
                assert!(
                    (gf[var] - fd_f).abs() < 1e-6,
                    "{semiring:?} false[{var}]: analytic={} fd={fd_f}",
                    gf[var]
                );
            }
        }
    }

    #[test]
    fn tropical_max_min_exact_values_ties_and_smooth_annealing_convergence() {
        // Simple 2-way OR of Lit(+1) and Lit(+2), plus Const0 dead branch.
        let node_type = vec![
            XgcfNodeType::Const0,
            XgcfNodeType::Lit,
            XgcfNodeType::Lit,
            XgcfNodeType::Or,
        ];
        let child_offsets = vec![0, 0, 0, 0, 3];
        let child_indices = vec![0, 1, 2];
        let lit = vec![0, 1, 2, 0];
        let decision_var = vec![0; 4];
        let decision_child_false = vec![0; 4];
        let decision_child_true = vec![0; 4];
        let roots = vec![3];
        let (level_offsets, level_nodes) = levelize_xgcf(
            &node_type,
            &child_offsets,
            &child_indices,
            &decision_child_false,
            &decision_child_true,
            &roots,
        )
        .unwrap();
        let circuit = Xgcf {
            node_type,
            child_offsets,
            child_indices,
            lit,
            decision_var,
            decision_child_false,
            decision_child_true,
            roots,
            level_offsets,
            level_nodes,
        };

        // Strict winner: x1 = -0.2, x2 = -1.5 (for max, x1 wins; for min, x2 wins).
        let weights = vec![(0.0, 0.0), (-0.2, -2.0), (-1.5, -0.3)];
        let (vmax, gt_max, _) = circuit
            .eval_semiring_and_grads(SemiringKind::TropicalMaxPlus, &weights)
            .unwrap();
        assert!((vmax - (-0.2)).abs() < 1e-12);
        assert_eq!(gt_max, vec![0.0, 1.0, 0.0]);

        let (vmin, gt_min, _) = circuit
            .eval_semiring_and_grads(SemiringKind::TropicalMinPlus, &weights)
            .unwrap();
        assert!((vmin - (-1.5)).abs() < 1e-12);
        assert_eq!(gt_min, vec![0.0, 0.0, 1.0]);

        // Exact tie: x1 = -0.7, x2 = -0.7 -> symmetric 0.5 / 0.5 subgradient AND
        // huge-beta SmoothMax/SmoothMin must stay normalized to 0.5 / 0.5 (never 1.0 / 1.0).
        let tied = vec![(0.0, 0.0), (-0.7, -1.0), (-0.7, -1.0)];
        for semiring in [
            SemiringKind::TropicalMaxPlus,
            SemiringKind::TropicalMinPlus,
            SemiringKind::SmoothMax { beta: 1e18 },
            SemiringKind::SmoothMin { beta: 1e18 },
        ] {
            let (v, gt, _) = circuit.eval_semiring_and_grads(semiring, &tied).unwrap();
            assert!((v - (-0.7)).abs() < 1e-12, "{semiring:?}: v={v}");
            assert!((gt[1] - 0.5).abs() < 1e-12, "{semiring:?}: gt={gt:?}");
            assert!((gt[2] - 0.5).abs() < 1e-12, "{semiring:?}: gt={gt:?}");
        }

        // Annealing convergence: SmoothMax(beta) -> TropicalMaxPlus monotonically from above,
        // SmoothMin(beta) -> TropicalMinPlus monotonically from below.
        let mut prev_smax = f64::INFINITY;
        let mut prev_smin = f64::NEG_INFINITY;
        for beta in [1.0, 5.0, 25.0, 200.0] {
            let smax = circuit
                .eval_semiring(SemiringKind::SmoothMax { beta }, |k| weights[k as usize])
                .unwrap();
            assert!(smax >= vmax - 1e-12 && smax <= prev_smax + 1e-12);
            prev_smax = smax;

            let smin = circuit
                .eval_semiring(SemiringKind::SmoothMin { beta }, |k| weights[k as usize])
                .unwrap();
            assert!(smin <= vmin + 1e-12 && smin >= prev_smin - 1e-12);
            prev_smin = smin;
        }
        assert!((prev_smax - vmax).abs() < 1e-6);
        assert!((prev_smin - vmin).abs() < 1e-6);
    }

    #[test]
    fn semiring_rejects_invalid_beta_and_nan() {
        let circuit = build_test_circuit();
        let weights = vec![(0.0, 0.0), (-0.5, -0.5), (-0.5, -0.5), (-0.5, -0.5)];
        for bad_beta in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(circuit
                .eval_semiring(SemiringKind::SmoothMax { beta: bad_beta }, |k| {
                    weights[k as usize]
                })
                .is_err());
            assert!(circuit
                .eval_semiring_and_grads(SemiringKind::SmoothMin { beta: bad_beta }, &weights)
                .is_err());
        }
        let nan_weights = vec![(0.0, 0.0), (f64::NAN, 0.0), (0.0, 0.0), (0.0, 0.0)];
        assert!(circuit
            .eval_semiring_and_grads(SemiringKind::TropicalMaxPlus, &nan_weights)
            .is_err());
    }

    #[test]
    fn batched_semiring_vjp_matches_finite_differences_across_worlds() {
        let circuit = build_test_circuit();
        let w0 = vec![(0.0, 0.0), (-0.45, -1.10), (-0.92, -0.51), (-0.31, -1.38)];
        let w1 = vec![(0.0, 0.0), (-1.20, -0.35), (-0.25, -1.45), (-0.88, -0.54)];
        let w2 = vec![(0.0, 0.0), (-0.65, -0.75), (-0.65, -0.75), (-0.50, -0.95)];
        let batch: [&[(f64, f64)]; 3] = [&w0, &w1, &w2];
        let cotangents = [1.5, -0.75, 2.25];

        for semiring in [
            SemiringKind::LogProb,
            SemiringKind::SmoothMax { beta: 3.0 },
            SemiringKind::SmoothMin { beta: 2.5 },
            SemiringKind::TropicalMaxPlus,
            SemiringKind::TropicalMinPlus,
        ] {
            let v_only = circuit
                .eval_semiring_batched(semiring, &batch)
                .expect("eval_semiring_batched");
            let (vals, gts, gfs) = circuit
                .eval_semiring_and_grads_batched(semiring, &batch, Some(&cotangents))
                .expect("eval_semiring_and_grads_batched");
            assert_eq!(v_only.len(), 3);
            for q in 0..3 {
                assert!((v_only[q] - vals[q]).abs() < 1e-12);
                let (sv, sgt, sgf) = circuit
                    .eval_semiring_and_grads(semiring, batch[q])
                    .expect("single reference");
                assert!((vals[q] - sv).abs() < 1e-12);
                for var in 1..4 {
                    assert!((gts[q][var] - cotangents[q] * sgt[var]).abs() < 1e-12);
                    assert!((gfs[q][var] - cotangents[q] * sgf[var]).abs() < 1e-12);
                }
            }
        }
    }
}
