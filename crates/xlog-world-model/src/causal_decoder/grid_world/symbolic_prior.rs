//! Universal smooth differentiable relational prior (`P_sym`) and CSR attention-bias builder.
//!
//! Maps sparse COO state-routing edges `A_r(dst, src)` and discrete value assignments
//! `V_r(dst, c)` — produced either by GPU Datalog (`relational_route` / `relational_value`)
//! or supplied directly via tensors — into:
//! 1. Calibrated per-cell distributions `P_sym(c | dst)` smoothly mixed with the model's
//!    baseline transition prior `P_base(c | cur[dst])` (`S == 0` is bit-identical to `P_base`).
//! 2. Exact analytic reverse-mode gradients `∂L/∂w_r`, `∂L/∂edge_val`, `∂L/∂val_weight`
//!    through the factorized prior readout, continuously differentiable up to `w_r = 0`.
//! 3. Deterministic CSR patch-token edges for GPU shared-memory structural attention bias.

use xlog_core::Result;
use xlog_cuda::tensor::{
    SparseAttentionBiasHost, SparseAttentionEdge, GRID_CELLS, GRID_COLORS, GRID_READOUT,
    GRID_TOKENS,
};

use super::encoding::patch_coordinate;
use super::relational::{
    DerivedRelationalEffect, RelationalDefinition, GRID_PATCHES, MAX_CONFIDENCE_BP,
};
use super::{invalid, GridWorldFrame};

const MIN_SYMBOLIC_PROB: f64 = 0.0;
const MAX_SYMBOLIC_PROB: f64 = 0.98;
const BP_DENOM: f64 = 10_000.0;
const ZERO_MASS_EPS: f64 = 1.0e-12;

/// One sparse COO cell-routing edge `(rule_slot, dst_cell, src_cell, edge_val)` on `0..4096`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelationalRouteEdge {
    /// Zero-based rule slot indexing `rule_weights`.
    pub rule_slot: usize,
    /// Destination grid cell index in `0..4096`.
    pub dst_cell: u32,
    /// Source grid cell index in `0..4096` whose current state is routed to `dst_cell`.
    pub src_cell: u32,
    /// Finite nonnegative edge strength (typically in `[0.0, 1.0]`).
    pub edge_val: f32,
}

/// One sparse COO discrete value assignment `(rule_slot, dst_cell, value, edge_val)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelationalValueEdge {
    /// Zero-based rule slot indexing `rule_weights`.
    pub rule_slot: usize,
    /// Destination grid cell index in `0..4096`.
    pub dst_cell: u32,
    /// Target discrete palette value in `0..16`.
    pub value: u8,
    /// Finite nonnegative assignment strength (typically in `[0.0, 1.0]`).
    pub edge_val: f32,
}

/// Caller-supplied direct COO relational inputs (alternative or complement to Datalog rules).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DirectRelationalInputs {
    pub route_edges: Vec<RelationalRouteEdge>,
    pub value_edges: Vec<RelationalValueEdge>,
    pub rule_weights: Option<Vec<f32>>,
    pub attention_rule_weights: Option<Vec<f32>>,
}

/// Analytic reverse-mode gradients of the dense grid loss with respect to relational inputs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RelationalPriorGrads {
    /// `∂L/∂w_r` for each rule slot `0..R`.
    pub grad_rule_weights: Vec<f32>,
    /// `∂L/∂edge_val[e]` for each routing edge `0..E` in caller order.
    pub grad_edge_weights: Vec<f32>,
    /// `∂L/∂edge_val[v]` for each value assignment `0..V` in caller order.
    pub grad_value_weights: Vec<f32>,
}

/// Resolved smooth relational prior synthesis for one board frame.
#[derive(Clone, Debug)]
pub(super) struct RelationalPriorSynthesis {
    /// Deterministic symbolic argmax next board frame (pad cells `16` are never altered).
    pub next_frame: GridWorldFrame,
    /// `[GRID_TOKENS, GRID_READOUT]` factorized prior rows compatible with `NativeGridWorldModel`.
    pub prior_readout_rows: Vec<f32>,
    /// Per-cell normalized probabilities (`[0.0; 16]` on pad cells).
    pub cell_probs: Vec<[f64; GRID_COLORS]>,
    /// Number of visible cells receiving positive symbolic routing/value mass.
    pub applied_cells: usize,
    /// Number of visible cells whose symbolic argmax differs from `current_frame`.
    pub changed_cells: usize,
    /// Length-1024 patch mask marking 2-by-2 patches containing at least one applied cell.
    pub applied_patch_mask: Vec<bool>,
}

/// Clamped symbolic mixture weight `clamp(confidence_bp / 10000, 0.0, 0.98)`.
pub fn confidence_bp_to_probability(confidence_bp: u32) -> f64 {
    (f64::from(confidence_bp) / BP_DENOM).clamp(MIN_SYMBOLIC_PROB, MAX_SYMBOLIC_PROB)
}

/// Validate a sparse COO relational input bundle against `0..4096` cells, `0..16` values, and finite floats.
pub(super) fn validate_relational_coo(
    route_edges: &[RelationalRouteEdge],
    value_edges: &[RelationalValueEdge],
    rule_weights: &[f32],
) -> Result<()> {
    for (idx, &w) in rule_weights.iter().enumerate() {
        if !w.is_finite() {
            return Err(invalid(format!(
                "rule_weights[{idx}] must be finite, got {w}"
            )));
        }
    }
    let num_rules = rule_weights.len();
    for (idx, edge) in route_edges.iter().enumerate() {
        if edge.dst_cell as usize >= GRID_CELLS || edge.src_cell as usize >= GRID_CELLS {
            return Err(invalid(format!(
                "relational_edges[{idx}] cell indices ({}, {}) out of range 0..{GRID_CELLS}",
                edge.dst_cell, edge.src_cell
            )));
        }
        if edge.rule_slot >= num_rules {
            return Err(invalid(format!(
                "relational_edges[{idx}] rule_slot {} out of range 0..{num_rules}",
                edge.rule_slot
            )));
        }
        if !edge.edge_val.is_finite() {
            return Err(invalid(format!(
                "relational_edges[{idx}] edge_val must be finite, got {}",
                edge.edge_val
            )));
        }
    }
    for (idx, edge) in value_edges.iter().enumerate() {
        if edge.dst_cell as usize >= GRID_CELLS {
            return Err(invalid(format!(
                "relational_values[{idx}] dst_cell {} out of range 0..{GRID_CELLS}",
                edge.dst_cell
            )));
        }
        if usize::from(edge.value) >= GRID_COLORS {
            return Err(invalid(format!(
                "relational_values[{idx}] value {} out of range 0..{GRID_COLORS}",
                edge.value
            )));
        }
        if edge.rule_slot >= num_rules {
            return Err(invalid(format!(
                "relational_values[{idx}] rule_slot {} out of range 0..{num_rules}",
                edge.rule_slot
            )));
        }
        if !edge.edge_val.is_finite() {
            return Err(invalid(format!(
                "relational_values[{idx}] edge_val must be finite, got {}",
                edge.edge_val
            )));
        }
    }
    Ok(())
}

/// Convert derived GPU Datalog `Effect` tuples into sparse COO edges + per-definition weights.
pub(super) fn coo_from_derived_effects(
    definitions: &[RelationalDefinition],
    effects: &[(usize, DerivedRelationalEffect)],
) -> Result<(Vec<RelationalRouteEdge>, Vec<RelationalValueEdge>, Vec<f32>)> {
    let rule_weights: Vec<f32> = definitions
        .iter()
        .map(|d| (f64::from(d.confidence_bp) / BP_DENOM) as f32)
        .collect();
    let mut route_edges = Vec::new();
    let mut value_edges = Vec::new();
    for &(rule_idx, ref effect) in effects {
        if rule_idx >= definitions.len() {
            return Err(invalid(format!(
                "derived effect rule index {rule_idx} out of range 0..{}",
                definitions.len()
            )));
        }
        match *effect {
            DerivedRelationalEffect::RelationalRoute {
                dst_cell,
                src_cell,
                weight_bp,
                ..
            } => {
                if dst_cell >= GRID_CELLS as u64 || src_cell >= GRID_CELLS as u64 {
                    return Err(invalid(format!(
                        "relational_route cell indices ({dst_cell}, {src_cell}) out of range 0..{GRID_CELLS}"
                    )));
                }
                if weight_bp > u64::from(MAX_CONFIDENCE_BP) {
                    return Err(invalid(format!(
                        "relational_route weight_bp {weight_bp} exceeds {MAX_CONFIDENCE_BP}"
                    )));
                }
                route_edges.push(RelationalRouteEdge {
                    rule_slot: rule_idx,
                    dst_cell: dst_cell as u32,
                    src_cell: src_cell as u32,
                    edge_val: (weight_bp as f64 / BP_DENOM) as f32,
                });
            }
            DerivedRelationalEffect::RelationalValue {
                dst_cell,
                value,
                weight_bp,
                ..
            } => {
                if dst_cell >= GRID_CELLS as u64 {
                    return Err(invalid(format!(
                        "relational_value dst_cell {dst_cell} out of range 0..{GRID_CELLS}"
                    )));
                }
                if value >= GRID_COLORS as u64 {
                    return Err(invalid(format!(
                        "relational_value value {value} out of range 0..{GRID_COLORS}"
                    )));
                }
                if weight_bp > u64::from(MAX_CONFIDENCE_BP) {
                    return Err(invalid(format!(
                        "relational_value weight_bp {weight_bp} exceeds {MAX_CONFIDENCE_BP}"
                    )));
                }
                value_edges.push(RelationalValueEdge {
                    rule_slot: rule_idx,
                    dst_cell: dst_cell as u32,
                    value: value as u8,
                    edge_val: (weight_bp as f64 / BP_DENOM) as f32,
                });
            }
        }
    }
    Ok((route_edges, value_edges, rule_weights))
}

/// Resolve the active COO routing edges, value edges, and rule weights for a single step,
/// supporting either direct caller-supplied COO inputs, GPU Datalog derived effects, or both.
pub(super) fn resolve_step_relational_coo(
    definitions: &[RelationalDefinition],
    derived_effects: Option<&[(usize, DerivedRelationalEffect)]>,
    direct_edges: Option<&[RelationalRouteEdge]>,
    direct_values: Option<&[RelationalValueEdge]>,
    direct_weights: Option<&[f32]>,
) -> Result<(Vec<RelationalRouteEdge>, Vec<RelationalValueEdge>, Vec<f32>)> {
    let has_direct = direct_edges.is_some() || direct_values.is_some() || direct_weights.is_some();
    if has_direct {
        let mut routes = direct_edges.map(<[_]>::to_vec).unwrap_or_default();
        let mut values = direct_values.map(<[_]>::to_vec).unwrap_or_default();
        let mut weights = if let Some(w) = direct_weights {
            w.to_vec()
        } else {
            let max_slot = routes
                .iter()
                .map(|e| e.rule_slot + 1)
                .chain(values.iter().map(|e| e.rule_slot + 1))
                .max()
                .unwrap_or(0);
            vec![1.0f32; max_slot]
        };
        if let Some(effects) = derived_effects.filter(|e| !e.is_empty()) {
            let base_slot = weights.len();
            let (d_routes, d_values, d_weights) = coo_from_derived_effects(definitions, effects)?;
            weights.extend(d_weights);
            routes.extend(d_routes.into_iter().map(|mut e| {
                e.rule_slot += base_slot;
                e
            }));
            values.extend(d_values.into_iter().map(|mut e| {
                e.rule_slot += base_slot;
                e
            }));
        }
        validate_relational_coo(&routes, &values, &weights)?;
        return Ok((routes, values, weights));
    }

    if let Some(effects) = derived_effects.filter(|e| !e.is_empty()) {
        let (routes, values, weights) = coo_from_derived_effects(definitions, effects)?;
        validate_relational_coo(&routes, &values, &weights)?;
        return Ok((routes, values, weights));
    }

    Ok((Vec::new(), Vec::new(), Vec::new()))
}

fn factorized_prior_to_log_probs_f64(
    factorized: &[f32; GRID_COLORS + 1],
    before: usize,
) -> [f64; GRID_COLORS] {
    let r0 = f64::from(factorized[0]);
    // Stable log_keep = -softplus(r0) = -ln(1 + exp(r0)); log_change = r0 + log_keep.
    let log_keep = if r0 > 0.0 {
        -(r0 + (-r0).exp().ln_1p())
    } else {
        -(r0.exp().ln_1p())
    };
    let log_change = r0 + log_keep;

    let mut max_alt = f64::NEG_INFINITY;
    for (c, &val) in factorized[1..].iter().enumerate() {
        if c != before {
            max_alt = max_alt.max(f64::from(val));
        }
    }
    let alt_lse = max_alt
        + factorized[1..]
            .iter()
            .enumerate()
            .filter(|&(c, _)| c != before)
            .map(|(_, &val)| (f64::from(val) - max_alt).exp())
            .sum::<f64>()
            .ln();

    std::array::from_fn(|c| {
        if c == before {
            log_keep
        } else {
            log_change + f64::from(factorized[1 + c]) - alt_lse
        }
    })
}

/// Exact inverse of `encoding::factorized_prior`: recover 16 normalized log probabilities
/// from one calibrated `[change_logit, alt_log_prob_0..15]` baseline prior row.
#[cfg(test)]
pub(super) fn factorized_prior_to_log_probs(
    factorized: &[f32; GRID_COLORS + 1],
    before: usize,
) -> [f32; GRID_COLORS] {
    factorized_prior_to_log_probs_f64(factorized, before).map(|v| v as f32)
}

fn probs_to_factorized_row(probs: &[f64; GRID_COLORS], before: usize) -> [f32; GRID_COLORS + 1] {
    let p_keep = probs[before].max(1.0e-38);
    let mut p_change = 0.0f64;
    for (c, &p) in probs.iter().enumerate() {
        if c != before {
            p_change += p;
        }
    }
    let p_change = p_change.max(1.0e-38);
    let log_change = p_change.ln();
    let log_keep = p_keep.ln();
    let mut row = [0.0f32; GRID_COLORS + 1];
    row[0] = (log_change - log_keep) as f32;
    for (c, &p) in probs.iter().enumerate() {
        row[1 + c] = (p.max(1.0e-38).ln() - log_change) as f32;
    }
    row
}

#[derive(Clone, Copy)]
enum CellContribSource {
    Route(usize),
    Value(usize),
}

#[derive(Clone, Copy)]
struct CellContrib {
    source: CellContribSource,
    rule_slot: usize,
    color: usize,
    edge_val: f64,
    rule_weight: f64,
    raw: f64,
    mass: f64,
}

fn collect_cell_contribs(
    current_frame: &GridWorldFrame,
    route_edges: &[RelationalRouteEdge],
    value_edges: &[RelationalValueEdge],
    rule_weights: &[f32],
) -> Vec<Vec<CellContrib>> {
    let mut by_dst: Vec<Vec<CellContrib>> = vec![Vec::new(); GRID_CELLS];
    for (idx, edge) in route_edges.iter().enumerate() {
        let dst = edge.dst_cell as usize;
        let src = edge.src_cell as usize;
        let src_color = usize::from(current_frame[src]);
        if usize::from(current_frame[dst]) >= GRID_COLORS || src_color >= GRID_COLORS {
            continue;
        }
        let w = f64::from(rule_weights[edge.rule_slot]);
        let v = f64::from(edge.edge_val);
        let raw = w * v;
        let mass = raw.clamp(0.0, 1.0);
        by_dst[dst].push(CellContrib {
            source: CellContribSource::Route(idx),
            rule_slot: edge.rule_slot,
            color: src_color,
            edge_val: v,
            rule_weight: w,
            raw,
            mass,
        });
    }
    for (idx, edge) in value_edges.iter().enumerate() {
        let dst = edge.dst_cell as usize;
        let color = usize::from(edge.value);
        if usize::from(current_frame[dst]) >= GRID_COLORS || color >= GRID_COLORS {
            continue;
        }
        let w = f64::from(rule_weights[edge.rule_slot]);
        let v = f64::from(edge.edge_val);
        let raw = w * v;
        let mass = raw.clamp(0.0, 1.0);
        by_dst[dst].push(CellContrib {
            source: CellContribSource::Value(idx),
            rule_slot: edge.rule_slot,
            color,
            edge_val: v,
            rule_weight: w,
            raw,
            mass,
        });
    }
    by_dst
}

/// Evaluate smooth calibrated `P_sym(c | dst)` from sparse COO routing & value edges:
///
/// - `m_e = clamp(w_r * edge_val, 0.0, 1.0)`
/// - `s(dst, c) = sum_{e -> (dst, c)} m_e`, `S(dst) = sum_c s(dst, c)`
/// - If `S(dst) == 0.0`: `P_sym = P_base` bit-for-bit.
/// - Otherwise: `alpha = 0.98 * (1 - prod_e (1 - m_e))` and
///   `P_sym(c | dst) = alpha * (s(dst, c) / S(dst)) + (1 - alpha) * P_base(c | cur[dst])`.
pub(super) fn synthesize_relational_prior(
    base_prior: &[[f32; GRID_COLORS + 1]; GRID_COLORS],
    current_frame: &GridWorldFrame,
    route_edges: &[RelationalRouteEdge],
    value_edges: &[RelationalValueEdge],
    rule_weights: &[f32],
) -> Result<RelationalPriorSynthesis> {
    synthesize_relational_prior_with_options(
        base_prior,
        current_frame,
        route_edges,
        value_edges,
        rule_weights,
        true,
    )
}

pub(super) fn synthesize_relational_prior_with_options(
    base_prior: &[[f32; GRID_COLORS + 1]; GRID_COLORS],
    current_frame: &GridWorldFrame,
    route_edges: &[RelationalRouteEdge],
    value_edges: &[RelationalValueEdge],
    rule_weights: &[f32],
    need_full_prior: bool,
) -> Result<RelationalPriorSynthesis> {
    validate_relational_coo(route_edges, value_edges, rule_weights)?;

    if !need_full_prior && route_edges.is_empty() && value_edges.is_empty() {
        return Ok(RelationalPriorSynthesis {
            next_frame: *current_frame,
            prior_readout_rows: Vec::new(),
            cell_probs: Vec::new(),
            applied_cells: 0,
            changed_cells: 0,
            applied_patch_mask: vec![false; GRID_PATCHES],
        });
    }

    let base_probs_table: [[f64; GRID_COLORS]; GRID_COLORS] = std::array::from_fn(|before| {
        let logs = factorized_prior_to_log_probs_f64(&base_prior[before], before);
        let mut probs = logs.map(f64::exp);
        let sum: f64 = probs.iter().sum();
        if sum > 0.0 {
            for p in &mut probs {
                *p /= sum;
            }
        }
        probs
    });

    let by_dst = collect_cell_contribs(current_frame, route_edges, value_edges, rule_weights);

    let mut next_frame = *current_frame;
    let mut prior_readout_rows = if need_full_prior {
        vec![0.0f32; GRID_TOKENS * GRID_READOUT]
    } else {
        Vec::new()
    };
    let mut cell_probs = if need_full_prior {
        vec![[0.0f64; GRID_COLORS]; GRID_CELLS]
    } else {
        Vec::new()
    };
    let mut applied_cells = 0usize;
    let mut changed_cells = 0usize;
    let mut applied_patch_mask = vec![false; GRID_PATCHES];

    for (cell, &colour) in current_frame.iter().enumerate() {
        let before = usize::from(colour);
        if before >= GRID_COLORS {
            continue;
        }
        let contribs = &by_dst[cell];
        if !need_full_prior && contribs.is_empty() {
            continue;
        }
        let (patch, sub) = patch_coordinate(cell);

        let mut s = [0.0f64; GRID_COLORS];
        let mut total_mass = 0.0f64;
        let mut complement_prod = 1.0f64;
        for c in contribs {
            s[c.color] += c.mass;
            total_mass += c.mass;
            complement_prod *= 1.0 - c.mass;
        }

        if total_mass == 0.0 {
            if need_full_prior {
                let start = patch * GRID_READOUT + sub * (GRID_COLORS + 1);
                prior_readout_rows[start..start + GRID_COLORS + 1]
                    .copy_from_slice(&base_prior[before]);
                cell_probs[cell] = base_probs_table[before];
            }
            continue;
        }

        let alpha = MAX_SYMBOLIC_PROB * (1.0 - complement_prod);
        let one_minus_alpha = 1.0 - alpha;
        let base_p = &base_probs_table[before];
        let mut probs = [0.0f64; GRID_COLORS];
        let mut prob_sum = 0.0f64;
        for c in 0..GRID_COLORS {
            let p = alpha * (s[c] / total_mass) + one_minus_alpha * base_p[c];
            probs[c] = p;
            prob_sum += p;
        }
        if prob_sum > 0.0 {
            for p in &mut probs {
                *p /= prob_sum;
            }
        }
        if need_full_prior {
            cell_probs[cell] = probs;
            let start = patch * GRID_READOUT + sub * (GRID_COLORS + 1);
            let factorized = probs_to_factorized_row(&probs, before);
            prior_readout_rows[start..start + GRID_COLORS + 1].copy_from_slice(&factorized);
        }

        let mut best_color = 0usize;
        let mut best_prob = f64::NEG_INFINITY;
        for (c, &p) in probs.iter().enumerate() {
            if p > best_prob {
                best_prob = p;
                best_color = c;
            }
        }
        next_frame[cell] = best_color as u8;
        applied_cells += 1;
        if best_color != before {
            changed_cells += 1;
        }
        applied_patch_mask[patch - 1] = true;
    }

    Ok(RelationalPriorSynthesis {
        next_frame,
        prior_readout_rows,
        cell_probs,
        applied_cells,
        changed_cells,
        applied_patch_mask,
    })
}

/// Exact analytic VJP of the factorized prior readout `[GRID_TOKENS, GRID_READOUT]`
/// with respect to `rule_weights`, `route_edges[e].edge_val`, and `value_edges[v].edge_val`.
///
/// Uses the exact analytic limit at `S -> 0+` so gradients wrt `rule_weights` are smooth
/// and nonzero even at step 0 when `rule_weights == 0.0`.
pub(super) fn relational_prior_vjp(
    base_prior: &[[f32; GRID_COLORS + 1]; GRID_COLORS],
    current_frame: &GridWorldFrame,
    route_edges: &[RelationalRouteEdge],
    value_edges: &[RelationalValueEdge],
    rule_weights: &[f32],
    d_prior_readout: &[f32],
) -> Result<RelationalPriorGrads> {
    validate_relational_coo(route_edges, value_edges, rule_weights)?;
    let expected_len = GRID_TOKENS * GRID_READOUT;
    if d_prior_readout.len() != expected_len {
        return Err(invalid(format!(
            "prior cotangent length {} differs from expected {expected_len}",
            d_prior_readout.len()
        )));
    }

    let mut grad_rule_weights = vec![0.0f64; rule_weights.len()];
    let mut grad_edge_weights = vec![0.0f64; route_edges.len()];
    let mut grad_value_weights = vec![0.0f64; value_edges.len()];

    if route_edges.is_empty() && value_edges.is_empty() {
        return Ok(RelationalPriorGrads {
            grad_rule_weights: vec![0.0f32; rule_weights.len()],
            grad_edge_weights: Vec::new(),
            grad_value_weights: Vec::new(),
        });
    }

    let base_probs_table: [[f64; GRID_COLORS]; GRID_COLORS] = std::array::from_fn(|before| {
        let logs = factorized_prior_to_log_probs_f64(&base_prior[before], before);
        let mut probs = logs.map(f64::exp);
        let sum: f64 = probs.iter().sum();
        if sum > 0.0 {
            for p in &mut probs {
                *p /= sum;
            }
        }
        probs
    });

    let by_dst = collect_cell_contribs(current_frame, route_edges, value_edges, rule_weights);

    for (cell, contribs) in by_dst.iter().enumerate() {
        if contribs.is_empty() {
            continue;
        }
        let before = usize::from(current_frame[cell]);
        if before >= GRID_COLORS {
            continue;
        }

        let (patch, sub) = patch_coordinate(cell);
        let start = patch * GRID_READOUT + sub * (GRID_COLORS + 1);
        let g = &d_prior_readout[start..start + GRID_COLORS + 1];
        if g.iter().all(|&v| v == 0.0) {
            continue;
        }

        let base_p = &base_probs_table[before];
        let mut s = [0.0f64; GRID_COLORS];
        let mut total_mass = 0.0f64;
        let mut complement_prod = 1.0f64;
        for c in contribs {
            s[c.color] += c.mass;
            total_mass += c.mass;
            complement_prod *= 1.0 - c.mass;
        }

        let alpha = MAX_SYMBOLIC_PROB * (1.0 - complement_prod);
        let probs: [f64; GRID_COLORS] = if total_mass < ZERO_MASS_EPS {
            *base_p
        } else {
            let one_minus_alpha = 1.0 - alpha;
            std::array::from_fn(|c| alpha * (s[c] / total_mass) + one_minus_alpha * base_p[c])
        };

        // Exact VJP from factorized prior [change_logit, alt_log_prob_0..15] to P_sym[0..16].
        let p_keep = probs[before].max(1.0e-38);
        let mut p_change = 0.0f64;
        let mut g_alt_sum = 0.0f64;
        for c in 0..GRID_COLORS {
            if c != before {
                p_change += probs[c];
            }
            g_alt_sum += f64::from(g[1 + c]);
        }
        let p_change = p_change.max(1.0e-38);
        let g0 = f64::from(g[0]);
        let mut dp = [0.0f64; GRID_COLORS];
        for c in 0..GRID_COLORS {
            if c == before {
                dp[c] = (f64::from(g[1 + c]) - g0) / p_keep;
            } else {
                dp[c] = f64::from(g[1 + c]) / probs[c].max(1.0e-38) + (g0 - g_alt_sum) / p_change;
            }
        }

        let b_dot: f64 = (0..GRID_COLORS).map(|c| dp[c] * base_p[c]).sum();

        if total_mass < ZERO_MASS_EPS {
            // Exact C^1 limit at S -> 0+: dP_sym(c)/dm_e = MAX_SYMBOLIC_PROB * (I[c == c_e] - P_base(c)).
            for c in contribs {
                if c.raw < 0.0 || c.raw > 1.0 {
                    continue;
                }
                let dm = MAX_SYMBOLIC_PROB * (dp[c.color] - b_dot);
                grad_rule_weights[c.rule_slot] += dm * c.edge_val;
                match c.source {
                    CellContribSource::Route(idx) => {
                        grad_edge_weights[idx] += dm * c.rule_weight;
                    }
                    CellContribSource::Value(idx) => {
                        grad_value_weights[idx] += dm * c.rule_weight;
                    }
                }
            }
        } else {
            // Stable prefix/suffix products avoid 0/0 when any m_j == 1.0.
            let n = contribs.len();
            let mut prefix = vec![1.0f64; n];
            let mut suffix = vec![1.0f64; n];
            for i in 1..n {
                prefix[i] = prefix[i - 1] * (1.0 - contribs[i - 1].mass);
            }
            for i in (0..n.saturating_sub(1)).rev() {
                suffix[i] = suffix[i + 1] * (1.0 - contribs[i + 1].mass);
            }
            let p_norm_dot: f64 = (0..GRID_COLORS).map(|c| dp[c] * (s[c] / total_mass)).sum();
            let d_alpha = p_norm_dot - b_dot;
            let alpha_over_s = alpha / total_mass;

            for (i, c) in contribs.iter().enumerate() {
                if c.raw < 0.0 || c.raw > 1.0 {
                    continue;
                }
                let d_alpha_dm = MAX_SYMBOLIC_PROB * prefix[i] * suffix[i];
                let dm = d_alpha * d_alpha_dm + alpha_over_s * (dp[c.color] - p_norm_dot);
                grad_rule_weights[c.rule_slot] += dm * c.edge_val;
                match c.source {
                    CellContribSource::Route(idx) => {
                        grad_edge_weights[idx] += dm * c.rule_weight;
                    }
                    CellContribSource::Value(idx) => {
                        grad_value_weights[idx] += dm * c.rule_weight;
                    }
                }
            }
        }
    }

    Ok(RelationalPriorGrads {
        grad_rule_weights: grad_rule_weights.into_iter().map(|v| v as f32).collect(),
        grad_edge_weights: grad_edge_weights.into_iter().map(|v| v as f32).collect(),
        grad_value_weights: grad_value_weights.into_iter().map(|v| v as f32).collect(),
    })
}

/// Build `[4096, 16]` little-endian FP32 normalized log-probability bytes from a synthesis.
pub(super) fn build_prior_log_probs_bytes(
    current_frame: &GridWorldFrame,
    synthesis: &RelationalPriorSynthesis,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(GRID_CELLS * GRID_COLORS * size_of::<f32>());
    for (cell, &colour) in current_frame.iter().enumerate() {
        if usize::from(colour) < GRID_COLORS {
            for &p in &synthesis.cell_probs[cell] {
                let lp = p.max(1.0e-38).ln() as f32;
                out.extend_from_slice(&lp.to_le_bytes());
            }
        } else {
            for _ in 0..GRID_COLORS {
                out.extend_from_slice(&0.0f32.to_le_bytes());
            }
        }
    }
    out
}

/// Patch diff mask comparing two relational prior syntheses (true on patches where any cell
/// factorized prior differs).
pub(super) fn synthesis_patch_diff_mask(
    lhs: &RelationalPriorSynthesis,
    rhs: &RelationalPriorSynthesis,
) -> Vec<bool> {
    let mut mask = vec![false; GRID_PATCHES];
    for patch in 0..GRID_PATCHES {
        let start = (patch + 1) * GRID_READOUT;
        let end = start + GRID_READOUT;
        if lhs.prior_readout_rows[start..end] != rhs.prior_readout_rows[start..end] {
            mask[patch] = true;
        }
    }
    mask
}

/// Pack cell-level COO routing edges (`0..4096`) into deterministic patch-level CSR
/// (`1..=1024`, `sequence = 1025`) with per-pass, per-head weights `w_{head,r}^{(t)}`.
///
/// When `attention_rule_weights` is `Some`:
/// - length `pass_count * heads * R` supplies distinct per-pass per-head weights `[pass_count, heads, R]`,
/// - length `heads * R` supplies tied per-head weights `[1, heads, R]`,
/// - length `R` broadcasts uniformly across `[pass_count, heads, R]`.
/// When `attention_rule_weights` is `None`, `rule_weights` (`[R]`) is broadcast across `[pass_count, heads, R]`.
pub(super) fn build_patch_csr_from_route_edges(
    route_edges: &[RelationalRouteEdge],
    rule_weights: &[f32],
    attention_rule_weights: Option<&[f32]>,
    pass_count: usize,
    heads: usize,
) -> Result<SparseAttentionBiasHost> {
    validate_relational_coo(route_edges, &[], rule_weights)?;
    let num_rules = rule_weights.len();
    let mut patch_edges = Vec::with_capacity(route_edges.len());
    for edge in route_edges {
        let (q_tok, _) = patch_coordinate(edge.dst_cell as usize);
        let (k_tok, _) = patch_coordinate(edge.src_cell as usize);
        patch_edges.push(SparseAttentionEdge {
            rule_slot: u32::try_from(edge.rule_slot)
                .map_err(|_| invalid("rule_slot exceeds u32"))?,
            q_row: q_tok as u32,
            k_col: k_tok as u32,
            edge_val: edge.edge_val,
        });
    }
    if let Some(attn_w) = attention_rule_weights {
        let per_pass_len = pass_count
            .checked_mul(heads)
            .and_then(|v| v.checked_mul(num_rules))
            .ok_or_else(|| invalid("attention_rule_weights extent overflow"))?;
        let tied_len = heads
            .checked_mul(num_rules)
            .ok_or_else(|| invalid("attention_rule_weights extent overflow"))?;
        if attn_w.len() == per_pass_len {
            return SparseAttentionBiasHost::from_coo_per_pass(
                GRID_TOKENS,
                pass_count,
                heads,
                num_rules,
                &patch_edges,
                attn_w,
            );
        }
        if attn_w.len() == tied_len {
            return SparseAttentionBiasHost::from_coo_per_pass(
                GRID_TOKENS,
                1,
                heads,
                num_rules,
                &patch_edges,
                attn_w,
            );
        }
        if attn_w.len() == num_rules {
            return SparseAttentionBiasHost::from_coo(
                GRID_TOKENS,
                pass_count,
                heads,
                &patch_edges,
                attn_w,
            );
        }
        return Err(invalid(format!(
            "attention_rule_weights length {} must be pass_count*heads*R ({per_pass_len}), heads*R ({tied_len}), or R ({num_rules})",
            attn_w.len()
        )));
    }
    SparseAttentionBiasHost::from_coo(GRID_TOKENS, pass_count, heads, &patch_edges, rule_weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlog_cuda::tensor::GRID_SIDE;

    fn default_base_prior() -> [[f32; GRID_COLORS + 1]; GRID_COLORS] {
        std::array::from_fn(|before| {
            let counts = std::array::from_fn::<_, GRID_COLORS, _>(|after| {
                if before == after {
                    1485.0
                } else {
                    1.0
                }
            });
            let alternatives: f64 = counts
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != before)
                .map(|(_, n)| *n)
                .sum();
            std::array::from_fn(|i| {
                if i == 0 {
                    (alternatives.ln() - counts[before].ln()) as f32
                } else {
                    (counts[i - 1].ln() - alternatives.ln()) as f32
                }
            })
        })
    }

    /// Smooth scalar loss on a factorized prior readout for exact finite-difference verification.
    fn eval_factorized_nll_loss(
        base_prior: &[[f32; GRID_COLORS + 1]; GRID_COLORS],
        current: &GridWorldFrame,
        target: &GridWorldFrame,
        routes: &[RelationalRouteEdge],
        values: &[RelationalValueEdge],
        weights: &[f32],
    ) -> (f64, Vec<f32>) {
        let syn =
            synthesize_relational_prior(base_prior, current, routes, values, weights).unwrap();
        let mut loss = 0.0f64;
        let mut d_prior = vec![0.0f32; GRID_TOKENS * GRID_READOUT];
        for cell in 0..GRID_CELLS {
            let before = usize::from(current[cell]);
            let after = usize::from(target[cell]);
            if before >= GRID_COLORS || after >= GRID_COLORS {
                continue;
            }
            let (patch, sub) = patch_coordinate(cell);
            let start = patch * GRID_READOUT + sub * (GRID_COLORS + 1);
            let row = &syn.prior_readout_rows[start..start + GRID_COLORS + 1];
            let r0 = f64::from(row[0]);
            let p_change = 1.0 / (1.0 + (-r0).exp());
            let log_keep = if r0 > 0.0 {
                -(r0 + (-r0).exp().ln_1p())
            } else {
                -(r0.exp().ln_1p())
            };
            let log_change = r0 + log_keep;

            if after == before {
                loss += -log_keep;
                d_prior[start] = p_change as f32;
            } else {
                let mut max_alt = f64::NEG_INFINITY;
                for c in 0..GRID_COLORS {
                    if c != before {
                        max_alt = max_alt.max(f64::from(row[1 + c]));
                    }
                }
                let mut exp_alt = [0.0f64; GRID_COLORS];
                let mut sum_alt = 0.0f64;
                for c in 0..GRID_COLORS {
                    if c != before {
                        exp_alt[c] = (f64::from(row[1 + c]) - max_alt).exp();
                        sum_alt += exp_alt[c];
                    }
                }
                let log_alt = f64::from(row[1 + after]) - (max_alt + sum_alt.ln());
                loss += -(log_change + log_alt);
                d_prior[start] = (p_change - 1.0) as f32;
                for c in 0..GRID_COLORS {
                    if c != before {
                        let q_c = exp_alt[c] / sum_alt;
                        d_prior[start + 1 + c] = (q_c - if c == after { 1.0 } else { 0.0 }) as f32;
                    }
                }
            }
        }
        (loss, d_prior)
    }

    #[test]
    fn zero_weight_and_empty_edges_are_bit_identical_to_base_prior() {
        let base = default_base_prior();
        let mut frame = [0u8; GRID_CELLS];
        frame[10] = 4;
        frame[11] = 7;
        frame[63] = 16; // pad

        let empty = synthesize_relational_prior(&base, &frame, &[], &[], &[]).unwrap();
        assert_eq!(empty.applied_cells, 0);
        assert_eq!(empty.changed_cells, 0);
        assert_eq!(empty.next_frame, frame);

        let routes = vec![RelationalRouteEdge {
            rule_slot: 0,
            dst_cell: 11,
            src_cell: 10,
            edge_val: 1.0,
        }];
        let values = vec![RelationalValueEdge {
            rule_slot: 1,
            dst_cell: 10,
            value: 2,
            edge_val: 1.0,
        }];
        let zero_w =
            synthesize_relational_prior(&base, &frame, &routes, &values, &[0.0, 0.0]).unwrap();
        assert_eq!(zero_w.applied_cells, 0);
        assert_eq!(
            zero_w.prior_readout_rows, empty.prior_readout_rows,
            "w_r == 0 must be bit-identical to base prior"
        );
    }

    #[test]
    fn relational_route_and_value_synthesize_arbitrary_coordinate_transform() {
        let base = default_base_prior();
        let mut frame = [0u8; GRID_CELLS];
        // Rotate a 2-cell pattern 90 degrees around (10, 10) via pure COO routing + value clear.
        let src_a = 10 * GRID_SIDE + 12; // (12, 10) -> (10, 12)
        let dst_a = 12 * GRID_SIDE + 10;
        let src_b = 10 * GRID_SIDE + 13; // (13, 10) -> (10, 13)
        let dst_b = 13 * GRID_SIDE + 10;
        frame[src_a] = 5;
        frame[src_b] = 9;

        let routes = vec![
            RelationalRouteEdge {
                rule_slot: 0,
                dst_cell: dst_a as u32,
                src_cell: src_a as u32,
                edge_val: 1.0,
            },
            RelationalRouteEdge {
                rule_slot: 0,
                dst_cell: dst_b as u32,
                src_cell: src_b as u32,
                edge_val: 1.0,
            },
        ];
        let values = vec![
            RelationalValueEdge {
                rule_slot: 1,
                dst_cell: src_a as u32,
                value: 0,
                edge_val: 1.0,
            },
            RelationalValueEdge {
                rule_slot: 1,
                dst_cell: src_b as u32,
                value: 0,
                edge_val: 1.0,
            },
        ];
        let syn =
            synthesize_relational_prior(&base, &frame, &routes, &values, &[0.9, 0.9]).unwrap();
        assert_eq!(syn.next_frame[dst_a], 5);
        assert_eq!(syn.next_frame[dst_b], 9);
        assert_eq!(syn.next_frame[src_a], 0);
        assert_eq!(syn.next_frame[src_b], 0);
        assert_eq!(syn.applied_cells, 4);
        assert_eq!(syn.changed_cells, 4);
    }

    #[test]
    fn relational_prior_vjp_matches_finite_differences_interior_competing_and_zero_boundary() {
        let base = default_base_prior();
        let mut current = [0u8; GRID_CELLS];
        let mut target = [0u8; GRID_CELLS];
        current[5] = 3;
        current[6] = 7;
        current[7] = 1;
        // Cell 7 receives two competing routes (from cell 5 color 3, and from cell 6 color 7)
        // plus one value assignment (color 11); target is color 3.
        target[7] = 3;
        // Cell 8 receives a single value assignment (color 4); target is color 4.
        current[8] = 0;
        target[8] = 4;

        let routes = vec![
            RelationalRouteEdge {
                rule_slot: 0,
                dst_cell: 7,
                src_cell: 5,
                edge_val: 0.7,
            },
            RelationalRouteEdge {
                rule_slot: 1,
                dst_cell: 7,
                src_cell: 6,
                edge_val: 0.4,
            },
        ];
        let values = vec![
            RelationalValueEdge {
                rule_slot: 2,
                dst_cell: 7,
                value: 11,
                edge_val: 0.5,
            },
            RelationalValueEdge {
                rule_slot: 0,
                dst_cell: 8,
                value: 4,
                edge_val: 0.85,
            },
        ];
        let weights = vec![0.6f32, 0.35f32, 0.25f32];

        let (_loss, d_prior) =
            eval_factorized_nll_loss(&base, &current, &target, &routes, &values, &weights);
        let grads =
            relational_prior_vjp(&base, &current, &routes, &values, &weights, &d_prior).unwrap();

        let eps = 1e-4f32;
        for r in 0..weights.len() {
            let mut w_p = weights.clone();
            let mut w_m = weights.clone();
            w_p[r] += eps;
            w_m[r] -= eps;
            let (lp, _) =
                eval_factorized_nll_loss(&base, &current, &target, &routes, &values, &w_p);
            let (lm, _) =
                eval_factorized_nll_loss(&base, &current, &target, &routes, &values, &w_m);
            let fd = (lp - lm) / (2.0 * f64::from(eps));
            assert!(
                (f64::from(grads.grad_rule_weights[r]) - fd).abs() < 5e-3,
                "rule weight {r} grad mismatch: analytic={} fd={fd}",
                grads.grad_rule_weights[r]
            );
        }
        for e in 0..routes.len() {
            let mut r_p = routes.clone();
            let mut r_m = routes.clone();
            r_p[e].edge_val += eps;
            r_m[e].edge_val -= eps;
            let (lp, _) =
                eval_factorized_nll_loss(&base, &current, &target, &r_p, &values, &weights);
            let (lm, _) =
                eval_factorized_nll_loss(&base, &current, &target, &r_m, &values, &weights);
            let fd = (lp - lm) / (2.0 * f64::from(eps));
            assert!(
                (f64::from(grads.grad_edge_weights[e]) - fd).abs() < 5e-3,
                "route edge {e} grad mismatch: analytic={} fd={fd}",
                grads.grad_edge_weights[e]
            );
        }
        for v in 0..values.len() {
            let mut v_p = values.clone();
            let mut v_m = values.clone();
            v_p[v].edge_val += eps;
            v_m[v].edge_val -= eps;
            let (lp, _) =
                eval_factorized_nll_loss(&base, &current, &target, &routes, &v_p, &weights);
            let (lm, _) =
                eval_factorized_nll_loss(&base, &current, &target, &routes, &v_m, &weights);
            let fd = (lp - lm) / (2.0 * f64::from(eps));
            assert!(
                (f64::from(grads.grad_value_weights[v]) - fd).abs() < 5e-3,
                "value edge {v} grad mismatch: analytic={} fd={fd}",
                grads.grad_value_weights[v]
            );
        }

        // Step-0 boundary test: w_r = 0.0 must still yield exact nonzero one-sided derivative!
        let zero_weights = vec![0.0f32; 3];
        let (_, d_prior0) =
            eval_factorized_nll_loss(&base, &current, &target, &routes, &values, &zero_weights);
        let grads0 =
            relational_prior_vjp(&base, &current, &routes, &values, &zero_weights, &d_prior0)
                .unwrap();
        assert!(
            grads0.grad_rule_weights[0] < -1.0,
            "correct rule must receive strong negative loss gradient even at w_r = 0, got {}",
            grads0.grad_rule_weights[0]
        );
        // Evaluate exact f64 NLL directly from cell_probs to avoid f32 readout quantization at eps=1e-6.
        let eval_exact_nll_f64 = |w: &[f32]| -> f64 {
            let syn = synthesize_relational_prior(&base, &current, &routes, &values, w).unwrap();
            let mut nll = 0.0f64;
            for cell in 0..GRID_CELLS {
                let before = usize::from(current[cell]);
                let after = usize::from(target[cell]);
                if before < GRID_COLORS && after < GRID_COLORS {
                    nll -= syn.cell_probs[cell][after].ln();
                }
            }
            nll
        };
        let l0_exact = eval_exact_nll_f64(&zero_weights);
        let eps0 = 1e-6f32;
        for r in 0..zero_weights.len() {
            let mut w_p = zero_weights.clone();
            w_p[r] = eps0;
            let lp = eval_exact_nll_f64(&w_p);
            let fd = (lp - l0_exact) / f64::from(eps0);
            let rel_err = (f64::from(grads0.grad_rule_weights[r]) - fd).abs() / fd.abs().max(1.0);
            assert!(
                rel_err < 1e-3,
                "step-0 boundary rule {r} grad mismatch: analytic={} fd={fd} rel_err={rel_err}",
                grads0.grad_rule_weights[r]
            );
        }
    }

    #[test]
    fn patch_csr_maps_cells_to_patch_tokens_deterministically_per_pass_and_tied() {
        let routes = vec![
            RelationalRouteEdge {
                rule_slot: 0,
                dst_cell: (2 * GRID_SIDE + 4) as u32, // patch (2, 1) -> token 1 + 32 + 2 = 35
                src_cell: (0 * GRID_SIDE + 2) as u32, // patch (1, 0) -> token 1 + 1 = 2
                edge_val: 0.8,
            },
            RelationalRouteEdge {
                rule_slot: 1,
                dst_cell: (0 * GRID_SIDE + 1) as u32, // patch (0, 0) -> token 1
                src_cell: (63 * GRID_SIDE + 63) as u32, // patch (31, 31) -> token 1024
                edge_val: 0.5,
            },
        ];
        // Per-pass untied weights [DEPTHS=4, heads=2, R=2] -> 16 weights.
        let per_pass_w: Vec<f32> = (0..16).map(|i| 0.1 * (i as f32 + 1.0)).collect();
        let csr = build_patch_csr_from_route_edges(&routes, &[0.6, 0.9], Some(&per_pass_w), 4, 2)
            .unwrap();
        assert_eq!(csr.sequence, GRID_TOKENS);
        assert_eq!(csr.pass_count, 4);
        assert_eq!(csr.heads, 2);
        assert_eq!(csr.num_rules, 2);
        assert_eq!(csr.num_edges(), 2);
        assert_eq!(csr.rule_weights, per_pass_w);
        // Row 1 has edge orig=1 (k=1024); Row 35 has edge orig=0 (k=2).
        assert_eq!(csr.row_ptr[1], 0);
        assert_eq!(csr.row_ptr[2], 1);
        assert_eq!(csr.row_ptr[35], 1);
        assert_eq!(csr.row_ptr[36], 2);
        assert_eq!(csr.col_idx, vec![1024, 2]);
        assert_eq!(csr.orig_edge_idx, vec![1, 0]);

        // Tied ablation weights [heads=2, R=2] -> pass_count=1.
        let tied_w = vec![0.2, 0.4, 0.6, 0.8];
        let csr_tied =
            build_patch_csr_from_route_edges(&routes, &[0.6, 0.9], Some(&tied_w), 4, 2).unwrap();
        assert_eq!(csr_tied.pass_count, 1);
        assert_eq!(csr_tied.heads, 2);
        assert_eq!(csr_tied.rule_weights, tied_w);

        // Broadcast from 1D rule_weights when attention_rule_weights is None.
        let csr_bcast = build_patch_csr_from_route_edges(&routes, &[0.6, 0.9], None, 4, 2).unwrap();
        assert_eq!(csr_bcast.pass_count, 4);
        assert_eq!(csr_bcast.rule_weights.len(), 16);
        assert_eq!(&csr_bcast.rule_weights[0..2], &[0.6, 0.9]);
        assert_eq!(&csr_bcast.rule_weights[14..16], &[0.6, 0.9]);
    }

    #[test]
    fn frame_only_synthesis_matches_full_prior_next_frame_and_masks_bit_for_bit() {
        let base_prior = [[0.0f32; GRID_COLORS + 1]; GRID_COLORS];
        let mut frame = [0u8; GRID_CELLS];
        frame[5] = 10;
        frame[10] = 3;
        let routes = vec![RelationalRouteEdge {
            rule_slot: 0,
            dst_cell: 6,
            src_cell: 5,
            edge_val: 1.0,
        }];
        let values = vec![RelationalValueEdge {
            rule_slot: 0,
            dst_cell: 5,
            value: 0,
            edge_val: 1.0,
        }];
        let weights = [0.8f32];

        let full = synthesize_relational_prior_with_options(
            &base_prior,
            &frame,
            &routes,
            &values,
            &weights,
            true,
        )
        .unwrap();
        let frame_only = synthesize_relational_prior_with_options(
            &base_prior,
            &frame,
            &routes,
            &values,
            &weights,
            false,
        )
        .unwrap();

        assert_eq!(frame_only.next_frame, full.next_frame);
        assert_eq!(frame_only.applied_cells, full.applied_cells);
        assert_eq!(frame_only.changed_cells, full.changed_cells);
        assert_eq!(frame_only.applied_patch_mask, full.applied_patch_mask);
        assert!(frame_only.prior_readout_rows.is_empty());
        assert!(frame_only.cell_probs.is_empty());

        let empty_fast = synthesize_relational_prior_with_options(
            &base_prior,
            &frame,
            &[],
            &[],
            &weights,
            false,
        )
        .unwrap();
        assert_eq!(empty_fast.next_frame, frame);
        assert_eq!(empty_fast.applied_cells, 0);
        assert_eq!(empty_fast.changed_cells, 0);
        assert!(empty_fast.applied_patch_mask.iter().all(|&m| !m));
    }
}
