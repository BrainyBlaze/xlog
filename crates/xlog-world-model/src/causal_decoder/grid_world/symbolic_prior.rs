//! Deterministic two-stage symbolic transition synthesizer and calibrated `P_sym` prior builder.
//!
//! Converts derived [`DerivedRelationalEffect`] tuples + per-cell object IDs (`4096 x u16` LE)
//! into a deterministic next board frame and per-cell calibrated log-probability prior compatible
//! with `NativeGridWorldModel`'s additive `calibrated = add(residual, prior)` readout path.

use std::collections::BTreeMap;

use xlog_core::Result;
use xlog_cuda::tensor::{GRID_CELLS, GRID_COLORS, GRID_READOUT, GRID_SIDE, GRID_TOKENS};

use super::encoding::{self, patch_coordinate};
use super::relational::{decode_encoded_offset, DerivedRelationalEffect, GRID_PATCHES};
use super::{invalid, GridWorldFrame};

/// Sentinel `u16` in `cell_object_ids` indicating a background cell with no object.
pub const NO_OBJECT_ID: u16 = u16::MAX;
/// Exact byte length of one `cell_object_ids` buffer (`4096 x u16` little-endian).
pub const CELL_OBJECT_IDS_BYTES: usize = GRID_CELLS * size_of::<u16>();

const MIN_SYMBOLIC_PROB: f64 = 0.0;
const MAX_SYMBOLIC_PROB: f64 = 0.98;
const BP_DENOM: f64 = 10_000.0;

/// Deterministic priority key: higher `priority_bp * confidence_bp` wins, breaking ties by
/// higher `confidence_bp` and then later-registered `rule_idx`.
type EffectScore = (u128, u32, usize);

#[derive(Clone, Copy, Debug)]
enum ObjectMotion {
    Translate {
        dx: i64,
        dy: i64,
        confidence_bp: u32,
    },
    Despawn {
        bg_color: u64,
        confidence_bp: u32,
    },
}

/// Output of applying derived `Effect` tuples to one current board frame.
#[derive(Clone, Debug)]
pub(super) struct SymbolicTransitionSynthesis {
    /// Deterministic symbolic next board frame (pad cells `16` are never altered).
    pub next_frame: GridWorldFrame,
    /// Per-cell `(target_color, confidence_bp)` override when touched by at least one `Effect`.
    pub cell_overrides: Vec<Option<(u8, u32)>>,
    /// Number of visible cells touched by active `Effect` rules (including stationary locks).
    pub applied_cells: usize,
    /// Number of visible cells whose symbolic next color differs from `current_frame`.
    pub changed_cells: usize,
    /// Length-1024 patch mask marking 2-by-2 patches containing at least one applied cell.
    pub applied_patch_mask: Vec<bool>,
}

/// Clamped symbolic mixture weight `clamp(confidence_bp / 10000, 0.0, 0.98)`.
pub fn confidence_bp_to_probability(confidence_bp: u32) -> f64 {
    (f64::from(confidence_bp) / BP_DENOM).clamp(MIN_SYMBOLIC_PROB, MAX_SYMBOLIC_PROB)
}

/// Validate a raw `cell_object_ids` byte buffer (`4096 x u16` little-endian).
pub(super) fn parse_cell_object_ids(bytes: &[u8]) -> Result<Vec<u16>> {
    if bytes.len() != CELL_OBJECT_IDS_BYTES {
        return Err(invalid(format!(
            "cell_object_ids requires {GRID_CELLS} little-endian u16 values ({CELL_OBJECT_IDS_BYTES} bytes), got {}",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
        .collect())
}

/// Validate an optional explicit background fill color (`0..16`).
pub(super) fn validate_bg_color(bg_color: Option<u8>) -> Result<()> {
    if let Some(color) = bg_color {
        if usize::from(color) >= GRID_COLORS {
            return Err(invalid(format!(
                "bg_color must be in 0..{GRID_COLORS}, got {color}"
            )));
        }
    }
    Ok(())
}

fn mode_visible_color(colors: impl Iterator<Item = u8>) -> Option<u8> {
    let mut counts = [0u32; GRID_COLORS];
    let mut total = 0u32;
    for c in colors {
        if usize::from(c) < GRID_COLORS {
            counts[usize::from(c)] += 1;
            total += 1;
        }
    }
    if total == 0 {
        return None;
    }
    let mut best_color = 0u8;
    let mut best_count = 0u32;
    for (color, &count) in counts.iter().enumerate() {
        if count > best_count {
            best_count = count;
            best_color = color as u8;
        }
    }
    Some(best_color)
}

fn resolve_bg_color(
    frame: &GridWorldFrame,
    obj_ids: &[u16],
    explicit_bg: Option<u8>,
) -> Result<u8> {
    validate_bg_color(explicit_bg)?;
    if let Some(color) = explicit_bg {
        return Ok(color);
    }
    // Prefer mode over visible non-object cells (id == 65535), falling back to all visible cells.
    if let Some(bg) = mode_visible_color(
        frame
            .iter()
            .zip(obj_ids.iter())
            .filter_map(|(&c, &id)| (id == NO_OBJECT_ID).then_some(c)),
    ) {
        return Ok(bg);
    }
    Ok(mode_visible_color(frame.iter().copied()).unwrap_or(0))
}

fn effect_score(priority_bp: u64, confidence_bp: u32, rule_idx: usize) -> EffectScore {
    (
        u128::from(priority_bp) * u128::from(confidence_bp),
        confidence_bp,
        rule_idx,
    )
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

/// Exact inverse of [`encoding::factorized_prior`]: recover 16 normalized log probabilities
/// from one calibrated `[change_logit, alt_log_prob_0..15]` baseline prior row.
pub(super) fn factorized_prior_to_log_probs(
    factorized: &[f32; GRID_COLORS + 1],
    before: usize,
) -> [f32; GRID_COLORS] {
    factorized_prior_to_log_probs_f64(factorized, before).map(|v| v as f32)
}

/// Calibrated 16-color log-probability vector for one symbolically predicted cell using a
/// convex mixture with the model's calibrated baseline prior:
/// `P_sym(c | cell) = p * I[c == target_color] + (1 - p) * P_base_prior(c | before)`
/// with `p = clamp(confidence_bp / 10000, 0.0, 0.98)`.
pub(super) fn calibrated_cell_log_probs(
    base_prior_row: &[f32; GRID_COLORS + 1],
    before: usize,
    target_color: u8,
    confidence_bp: u32,
) -> [f32; GRID_COLORS] {
    let base_logs = factorized_prior_to_log_probs_f64(base_prior_row, before);
    let p = confidence_bp_to_probability(confidence_bp);
    if p == 0.0 {
        return base_logs.map(|v| v as f32);
    }
    let one_minus_p = 1.0 - p;
    let target = usize::from(target_color);
    let mut probs = [0.0f64; GRID_COLORS];
    let mut sum = 0.0f64;
    for c in 0..GRID_COLORS {
        let mix = one_minus_p * base_logs[c].exp() + if c == target { p } else { 0.0 };
        probs[c] = mix;
        sum += mix;
    }
    let log_sum = sum.ln();
    std::array::from_fn(|c| (probs[c].ln() - log_sum) as f32)
}

/// Synthesize a deterministic next frame and per-cell symbolic prior overrides from derived effects.
///
/// Uses a two-stage resolution order:
/// 1. **Per-object**: pick the single highest-scoring `translate` or `despawn` per object (so
///    higher-priority blocking or despawn exceptions cleanly suppress lower-priority moves without
///    phantom copies), and independently pick the highest-scoring `recolor_from`/`recolor_color`
///    per object so motion and recoloring compose cleanly at destination cells.
/// 2. **Per-cell**: foreground writes (`translate` destination, `recolor_*`, `spawn_copy`) take
///    precedence over vacates (`translate` vacated source, `despawn`), breaking ties by
///    `(priority_bp * confidence_bp, confidence_bp, rule_idx)`. Out-of-bounds targets and pad
///    cells (`16`) are clipped cleanly without error.
pub(super) fn synthesize_symbolic_transition(
    current_frame: &GridWorldFrame,
    cell_object_ids_bytes: &[u8],
    bg_color: Option<u8>,
    effects: &[(usize, DerivedRelationalEffect)],
) -> Result<SymbolicTransitionSynthesis> {
    let obj_ids = parse_cell_object_ids(cell_object_ids_bytes)?;
    let resolved_bg = resolve_bg_color(current_frame, &obj_ids, bg_color)?;

    if effects.is_empty() {
        return Ok(SymbolicTransitionSynthesis {
            next_frame: *current_frame,
            cell_overrides: vec![None; GRID_CELLS],
            applied_cells: 0,
            changed_cells: 0,
            applied_patch_mask: vec![false; GRID_PATCHES],
        });
    }

    let mut object_cells: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (cell, (&color, &obj_id)) in current_frame.iter().zip(obj_ids.iter()).enumerate() {
        if usize::from(color) < GRID_COLORS && obj_id != NO_OBJECT_ID {
            object_cells
                .entry(u64::from(obj_id))
                .or_default()
                .push(cell);
        }
    }

    // Stage 1: per-object motion/despawn and recolor winner selection.
    let mut motion_winners: BTreeMap<u64, (EffectScore, ObjectMotion)> = BTreeMap::new();
    let mut recolor_winners: BTreeMap<u64, (EffectScore, u8, u32)> = BTreeMap::new();
    let mut spawn_copies: Vec<(EffectScore, u64, i64, i64, u32)> = Vec::new();

    for &(rule_idx, ref effect) in effects {
        match effect {
            DerivedRelationalEffect::Translate {
                object_id,
                dx_enc,
                dy_enc,
                priority_bp,
                confidence_bp,
                ..
            } => {
                let dx = decode_encoded_offset(*dx_enc)?;
                let dy = decode_encoded_offset(*dy_enc)?;
                let score = effect_score(*priority_bp, *confidence_bp, rule_idx);
                let replace = motion_winners
                    .get(object_id)
                    .is_none_or(|(prev, _)| score > *prev);
                if replace {
                    motion_winners.insert(
                        *object_id,
                        (
                            score,
                            ObjectMotion::Translate {
                                dx,
                                dy,
                                confidence_bp: *confidence_bp,
                            },
                        ),
                    );
                }
            }
            DerivedRelationalEffect::Despawn {
                object_id,
                bg_color: despawn_bg,
                priority_bp,
                confidence_bp,
                ..
            } => {
                let score = effect_score(*priority_bp, *confidence_bp, rule_idx);
                let replace = motion_winners
                    .get(object_id)
                    .is_none_or(|(prev, _)| score > *prev);
                if replace {
                    motion_winners.insert(
                        *object_id,
                        (
                            score,
                            ObjectMotion::Despawn {
                                bg_color: *despawn_bg,
                                confidence_bp: *confidence_bp,
                            },
                        ),
                    );
                }
            }
            DerivedRelationalEffect::RecolorFrom {
                object_id,
                source_object_id,
                priority_bp,
                confidence_bp,
                ..
            } => {
                let Some(src_cells) = object_cells.get(source_object_id) else {
                    continue;
                };
                let Some(src_color) =
                    mode_visible_color(src_cells.iter().map(|&c| current_frame[c]))
                else {
                    continue;
                };
                let score = effect_score(*priority_bp, *confidence_bp, rule_idx);
                let replace = recolor_winners
                    .get(object_id)
                    .is_none_or(|(prev, _, _)| score > *prev);
                if replace {
                    recolor_winners.insert(*object_id, (score, src_color, *confidence_bp));
                }
            }
            DerivedRelationalEffect::RecolorColor {
                object_id,
                target_color,
                priority_bp,
                confidence_bp,
                ..
            } => {
                if *target_color >= GRID_COLORS as u64 {
                    continue;
                }
                let score = effect_score(*priority_bp, *confidence_bp, rule_idx);
                let replace = recolor_winners
                    .get(object_id)
                    .is_none_or(|(prev, _, _)| score > *prev);
                if replace {
                    recolor_winners
                        .insert(*object_id, (score, *target_color as u8, *confidence_bp));
                }
            }
            DerivedRelationalEffect::SpawnCopy {
                source_object_id,
                dx_enc,
                dy_enc,
                priority_bp,
                confidence_bp,
                ..
            } => {
                let dx = decode_encoded_offset(*dx_enc)?;
                let dy = decode_encoded_offset(*dy_enc)?;
                let score = effect_score(*priority_bp, *confidence_bp, rule_idx);
                spawn_copies.push((score, *source_object_id, dx, dy, *confidence_bp));
            }
        }
    }

    // Stage 2: per-cell layered resolution (foreground writes beat vacates).
    let mut writes: Vec<Option<(EffectScore, u8, u32)>> = vec![None; GRID_CELLS];
    let mut vacates: Vec<Option<(EffectScore, u8, u32)>> = vec![None; GRID_CELLS];

    let record = |layer: &mut [Option<(EffectScore, u8, u32)>],
                  cell: usize,
                  score: EffectScore,
                  color: u8,
                  conf: u32| {
        if layer[cell].is_none_or(|(prev, _, _)| score > prev) {
            layer[cell] = Some((score, color, conf));
        }
    };

    // Collect every object targeted by motion and/or recolor in deterministic sorted order.
    let mut touched_objects: Vec<u64> = motion_winners
        .keys()
        .chain(recolor_winners.keys())
        .copied()
        .collect();
    touched_objects.sort_unstable();
    touched_objects.dedup();

    for obj_id in touched_objects {
        let Some(cells) = object_cells.get(&obj_id) else {
            continue;
        };
        let motion = motion_winners.get(&obj_id).copied();
        let recolor = recolor_winners.get(&obj_id).copied();
        match motion {
            Some((
                m_score,
                ObjectMotion::Translate {
                    dx,
                    dy,
                    confidence_bp: m_conf,
                },
            )) => {
                if dx != 0 || dy != 0 {
                    for &cell in cells {
                        record(&mut vacates, cell, m_score, resolved_bg, m_conf);
                    }
                }
                let (eff_score, eff_conf, override_color) = match recolor {
                    Some((r_score, r_color, r_conf)) => {
                        (m_score.max(r_score), m_conf.min(r_conf), Some(r_color))
                    }
                    None => (m_score, m_conf, None),
                };
                for &cell in cells {
                    let x = (cell % GRID_SIDE) as i64;
                    let y = (cell / GRID_SIDE) as i64;
                    let Some(nx) = x.checked_add(dx) else {
                        continue;
                    };
                    let Some(ny) = y.checked_add(dy) else {
                        continue;
                    };
                    if !(0..GRID_SIDE as i64).contains(&nx) || !(0..GRID_SIDE as i64).contains(&ny)
                    {
                        continue;
                    }
                    let dst = (ny as usize) * GRID_SIDE + (nx as usize);
                    if usize::from(current_frame[dst]) >= GRID_COLORS {
                        continue;
                    }
                    let dst_color = override_color.unwrap_or(current_frame[cell]);
                    record(&mut writes, dst, eff_score, dst_color, eff_conf);
                }
            }
            Some((
                m_score,
                ObjectMotion::Despawn {
                    bg_color: despawn_bg,
                    confidence_bp: m_conf,
                },
            )) => {
                let fill = if despawn_bg < GRID_COLORS as u64 {
                    despawn_bg as u8
                } else {
                    resolved_bg
                };
                for &cell in cells {
                    record(&mut vacates, cell, m_score, fill, m_conf);
                }
            }
            None => {
                if let Some((r_score, r_color, r_conf)) = recolor {
                    for &cell in cells {
                        record(&mut writes, cell, r_score, r_color, r_conf);
                    }
                }
            }
        }
    }

    for (s_score, src_obj, dx, dy, s_conf) in spawn_copies {
        let Some(cells) = object_cells.get(&src_obj) else {
            continue;
        };
        for &cell in cells {
            let x = (cell % GRID_SIDE) as i64;
            let y = (cell / GRID_SIDE) as i64;
            let Some(nx) = x.checked_add(dx) else {
                continue;
            };
            let Some(ny) = y.checked_add(dy) else {
                continue;
            };
            if !(0..GRID_SIDE as i64).contains(&nx) || !(0..GRID_SIDE as i64).contains(&ny) {
                continue;
            }
            let dst = (ny as usize) * GRID_SIDE + (nx as usize);
            if usize::from(current_frame[dst]) >= GRID_COLORS {
                continue;
            }
            record(&mut writes, dst, s_score, current_frame[cell], s_conf);
        }
    }

    // Stage 3: merge foreground writes over vacates, preserving untouched cells & pad cells.
    let mut next_frame = *current_frame;
    let mut cell_overrides = vec![None; GRID_CELLS];
    let mut applied_cells = 0usize;
    let mut changed_cells = 0usize;
    let mut applied_patch_mask = vec![false; GRID_PATCHES];

    for cell in 0..GRID_CELLS {
        if usize::from(current_frame[cell]) >= GRID_COLORS {
            continue;
        }
        if let Some((_, color, conf)) = writes[cell].or(vacates[cell]) {
            next_frame[cell] = color;
            cell_overrides[cell] = Some((color, conf));
            applied_cells += 1;
            if color != current_frame[cell] {
                changed_cells += 1;
            }
            let (patch_token, _) = patch_coordinate(cell);
            applied_patch_mask[patch_token - 1] = true;
        }
    }

    Ok(SymbolicTransitionSynthesis {
        next_frame,
        cell_overrides,
        applied_cells,
        changed_cells,
        applied_patch_mask,
    })
}

/// Build `[GRID_TOKENS, GRID_READOUT]` factorized prior rows combining baseline `base_prior`
/// on untouched cells with calibrated symbolic log-probabilities on affected cells.
pub(super) fn build_prior_readout_rows(
    base_prior: &[[f32; GRID_COLORS + 1]; GRID_COLORS],
    current_frame: &GridWorldFrame,
    synthesis: &SymbolicTransitionSynthesis,
) -> Result<Vec<f32>> {
    let mut rows = vec![0.0f32; GRID_TOKENS * GRID_READOUT];
    for (cell, &colour) in current_frame.iter().enumerate() {
        let Some(prior_row) = base_prior.get(usize::from(colour)) else {
            continue;
        };
        let (patch, sub) = patch_coordinate(cell);
        let start = patch * GRID_READOUT + sub * (GRID_COLORS + 1);
        let dst = &mut rows[start..start + prior_row.len()];
        if let Some((target_color, confidence_bp)) = synthesis.cell_overrides[cell] {
            if confidence_bp == 0 {
                dst.copy_from_slice(prior_row);
            } else {
                let logs = calibrated_cell_log_probs(
                    prior_row,
                    usize::from(colour),
                    target_color,
                    confidence_bp,
                );
                let mut bytes = [0u8; GRID_COLORS * size_of::<f32>()];
                for (i, &lp) in logs.iter().enumerate() {
                    bytes[i * 4..(i + 1) * 4].copy_from_slice(&lp.to_le_bytes());
                }
                dst.copy_from_slice(&encoding::factorized_prior(&bytes, usize::from(colour))?);
            }
        } else {
            dst.copy_from_slice(prior_row);
        }
    }
    Ok(rows)
}

/// Build `[4096, 16]` little-endian FP32 normalized log-probability bytes matching
/// [`build_prior_readout_rows`] bit-equivalently on every visible cell (zeros on pad cells).
pub(super) fn build_prior_log_probs_bytes(
    base_prior: &[[f32; GRID_COLORS + 1]; GRID_COLORS],
    current_frame: &GridWorldFrame,
    synthesis: &SymbolicTransitionSynthesis,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(GRID_CELLS * GRID_COLORS * size_of::<f32>());
    for (cell, &colour) in current_frame.iter().enumerate() {
        let logs = if let Some(prior_row) = base_prior.get(usize::from(colour)) {
            if let Some((target_color, confidence_bp)) = synthesis.cell_overrides[cell] {
                calibrated_cell_log_probs(
                    prior_row,
                    usize::from(colour),
                    target_color,
                    confidence_bp,
                )
            } else {
                factorized_prior_to_log_probs(prior_row, usize::from(colour))
            }
        } else {
            [0.0f32; GRID_COLORS]
        };
        for lp in logs {
            out.extend_from_slice(&lp.to_le_bytes());
        }
    }
    out
}

/// Patch diff mask comparing two symbolic syntheses (true on patches where next color or
/// applied confidence override differs).
pub(super) fn synthesis_patch_diff_mask(
    lhs: &SymbolicTransitionSynthesis,
    rhs: &SymbolicTransitionSynthesis,
) -> Vec<bool> {
    let mut mask = vec![false; GRID_PATCHES];
    for cell in 0..GRID_CELLS {
        if lhs.cell_overrides[cell] != rhs.cell_overrides[cell] {
            let (patch_token, _) = patch_coordinate(cell);
            mask[patch_token - 1] = true;
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_obj_ids(ids: &[u16; GRID_CELLS]) -> Vec<u8> {
        let mut out = Vec::with_capacity(CELL_OBJECT_IDS_BYTES);
        for &id in ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out
    }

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

    #[test]
    fn default_move_overridden_by_wall_block_produces_no_phantom_and_counts_applied() {
        let mut frame = [0u8; GRID_CELLS];
        let mut ids = [NO_OBJECT_ID; GRID_CELLS];
        let c = 5 * GRID_SIDE + 5;
        frame[c] = 3;
        ids[c] = 10;
        let id_bytes = pack_obj_ids(&ids);

        let effects = vec![
            (
                0,
                DerivedRelationalEffect::Translate {
                    rule_id: "move_right".into(),
                    object_id: 10,
                    dx_enc: 65,
                    dy_enc: 64,
                    priority_bp: 5000,
                    confidence_bp: 8000,
                },
            ),
            (
                1,
                DerivedRelationalEffect::Translate {
                    rule_id: "wall_block".into(),
                    object_id: 10,
                    dx_enc: 64,
                    dy_enc: 64,
                    priority_bp: 9000,
                    confidence_bp: 9500,
                },
            ),
        ];

        let syn = synthesize_symbolic_transition(&frame, &id_bytes, Some(0), &effects).unwrap();
        assert_eq!(syn.next_frame[c], 3);
        assert_eq!(syn.next_frame[c + 1], 0, "no phantom copy at destination");
        assert_eq!(
            syn.applied_cells, 1,
            "stationary block must count in applied_cells"
        );
        assert_eq!(syn.changed_cells, 0);
        assert_eq!(syn.cell_overrides[c], Some((3, 9500)));
        assert_eq!(syn.cell_overrides[c + 1], None);
    }

    #[test]
    fn sokoban_push_and_recolor_compose_cleanly_with_writes_over_vacates() {
        let mut frame = [0u8; GRID_CELLS];
        let mut ids = [NO_OBJECT_ID; GRID_CELLS];
        let p_cell = 4 * GRID_SIDE + 4;
        let b_cell = 4 * GRID_SIDE + 5;
        let paint_cell = 2 * GRID_SIDE + 2;
        frame[p_cell] = 2;
        ids[p_cell] = 1;
        frame[b_cell] = 4;
        ids[b_cell] = 2;
        frame[paint_cell] = 7;
        ids[paint_cell] = 3;
        let id_bytes = pack_obj_ids(&ids);

        // Player (1) moves into Box (2)'s old cell while Box (2) moves right AND recolors from Paint (3).
        let effects = vec![
            (
                0,
                DerivedRelationalEffect::Translate {
                    rule_id: "move_player".into(),
                    object_id: 1,
                    dx_enc: 65,
                    dy_enc: 64,
                    priority_bp: 5000,
                    confidence_bp: 8000,
                },
            ),
            (
                1,
                DerivedRelationalEffect::Translate {
                    rule_id: "push_box".into(),
                    object_id: 2,
                    dx_enc: 65,
                    dy_enc: 64,
                    priority_bp: 9000,
                    confidence_bp: 9000,
                },
            ),
            (
                2,
                DerivedRelationalEffect::RecolorFrom {
                    rule_id: "paint_box".into(),
                    object_id: 2,
                    source_object_id: 3,
                    priority_bp: 8000,
                    confidence_bp: 8500,
                },
            ),
        ];

        let syn = synthesize_symbolic_transition(&frame, &id_bytes, None, &effects).unwrap();
        // Player's old cell vacated to mode bg color 0.
        assert_eq!(syn.next_frame[p_cell], 0);
        // Box's old cell overwritten by Player (foreground write beats Box's higher-prio vacate!).
        assert_eq!(syn.next_frame[b_cell], 2);
        // Box arrives at (6, 4) with Paint's color (7) and composed min confidence (8500).
        assert_eq!(syn.next_frame[b_cell + 1], 7);
        assert_eq!(syn.cell_overrides[b_cell + 1], Some((7, 8500)));
        assert_eq!(syn.applied_cells, 3);
        assert_eq!(syn.changed_cells, 3);
    }

    #[test]
    fn despawn_spawn_copy_and_oob_pad_clipping_behave_deterministically() {
        let mut frame = [0u8; GRID_CELLS];
        let mut ids = [NO_OBJECT_ID; GRID_CELLS];
        // Pad cell at (63, 0).
        frame[63] = 16;
        // Object 1 at (62, 0) translates +1 onto pad cell -> clipped, source vacated.
        frame[62] = 5;
        ids[62] = 1;
        // Object 2 at (10, 10) spawns copy at (12, 10) and stays in place.
        let s = 10 * GRID_SIDE + 10;
        frame[s] = 9;
        ids[s] = 2;
        // Object 3 at (20, 20) despawns with explicit bg color 1.
        let d = 20 * GRID_SIDE + 20;
        frame[d] = 6;
        ids[d] = 3;
        let id_bytes = pack_obj_ids(&ids);

        let effects = vec![
            (
                0,
                DerivedRelationalEffect::Translate {
                    rule_id: "clip_pad".into(),
                    object_id: 1,
                    dx_enc: 65,
                    dy_enc: 64,
                    priority_bp: 8000,
                    confidence_bp: 9000,
                },
            ),
            (
                1,
                DerivedRelationalEffect::SpawnCopy {
                    rule_id: "clone_obj".into(),
                    source_object_id: 2,
                    dx_enc: 66,
                    dy_enc: 64,
                    priority_bp: 8000,
                    confidence_bp: 8000,
                },
            ),
            (
                2,
                DerivedRelationalEffect::Despawn {
                    rule_id: "erase_obj".into(),
                    object_id: 3,
                    bg_color: 1,
                    priority_bp: 7000,
                    confidence_bp: 9000,
                },
            ),
        ];

        let syn = synthesize_symbolic_transition(&frame, &id_bytes, Some(0), &effects).unwrap();
        assert_eq!(syn.next_frame[63], 16, "pad cell must remain unchanged");
        assert_eq!(
            syn.next_frame[62], 0,
            "clipped translate still vacates source"
        );
        assert_eq!(syn.next_frame[s], 9, "spawn_copy does not vacate source");
        assert_eq!(syn.next_frame[s + 2], 9, "spawn_copy writes copy at offset");
        assert_eq!(syn.next_frame[d], 1, "despawn fills explicit bg_color");
        assert_eq!(syn.applied_cells, 3);
    }

    #[test]
    fn prior_log_probs_round_trip_matches_readout_rows_and_preserves_untouched_baseline() {
        let base_prior = default_base_prior();
        let mut frame = [0u8; GRID_CELLS];
        let mut ids = [NO_OBJECT_ID; GRID_CELLS];
        frame[0] = 3;
        ids[0] = 1;
        frame[1] = 5;
        let id_bytes = pack_obj_ids(&ids);

        let effects = vec![(
            0,
            DerivedRelationalEffect::RecolorColor {
                rule_id: "recolor_one".into(),
                object_id: 1,
                target_color: 7,
                priority_bp: 8000,
                confidence_bp: 9200,
            },
        )];
        let syn = synthesize_symbolic_transition(&frame, &id_bytes, Some(0), &effects).unwrap();
        let direct_rows = build_prior_readout_rows(&base_prior, &frame, &syn).unwrap();
        let log_bytes = build_prior_log_probs_bytes(&base_prior, &frame, &syn);
        assert_eq!(log_bytes.len(), GRID_CELLS * GRID_COLORS * 4);

        // Verify feeding log_bytes through encoding::factorized_prior matches direct_rows on all cells.
        for cell in [0usize, 1, 100, 4095] {
            let offset = cell * GRID_COLORS * 4;
            let rebuilt = encoding::factorized_prior(
                &log_bytes[offset..offset + GRID_COLORS * 4],
                usize::from(frame[cell]),
            )
            .expect("synthesized log_probs must pass strict factorized_prior normalization");
            let (patch, sub) = patch_coordinate(cell);
            let start = patch * GRID_READOUT + sub * (GRID_COLORS + 1);
            let expected = &direct_rows[start..start + GRID_COLORS + 1];
            for (k, (&a, &b)) in rebuilt.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4,
                    "cell {cell} col {k} mismatch: rebuilt={a} expected={b}"
                );
            }
        }
        // Empty effects must yield bit-exact base_prior on every cell.
        let empty_syn = synthesize_symbolic_transition(&frame, &id_bytes, Some(0), &[]).unwrap();
        let empty_rows = build_prior_readout_rows(&base_prior, &frame, &empty_syn).unwrap();
        for cell in [0usize, 1, 100] {
            let (patch, sub) = patch_coordinate(cell);
            let start = patch * GRID_READOUT + sub * (GRID_COLORS + 1);
            assert_eq!(
                &empty_rows[start..start + GRID_COLORS + 1],
                &base_prior[usize::from(frame[cell])]
            );
        }

        // Convex mixture properties:
        // (1) confidence_bp = 0 converges bit-for-bit to base_prior.
        let zero_conf = vec![(
            0,
            DerivedRelationalEffect::RecolorColor {
                rule_id: "zero_conf".into(),
                object_id: 1,
                target_color: 7,
                priority_bp: 8000,
                confidence_bp: 0,
            },
        )];
        let zero_syn =
            synthesize_symbolic_transition(&frame, &id_bytes, Some(0), &zero_conf).unwrap();
        let zero_rows = build_prior_readout_rows(&base_prior, &frame, &zero_syn).unwrap();
        let (p0, s0) = patch_coordinate(0);
        let st0 = p0 * GRID_READOUT + s0 * (GRID_COLORS + 1);
        assert_eq!(
            &zero_rows[st0..st0 + GRID_COLORS + 1],
            &base_prior[usize::from(frame[0])],
            "confidence_bp=0 must match self.prior bit-for-bit"
        );

        // (2) False-positive rule (c_sym=7 != c_cur=3) retains strong residual mass on c_cur=3.
        let mix_logs = calibrated_cell_log_probs(&base_prior[3], 3, 7, 8000);
        let p_cur = f64::from(mix_logs[3]).exp();
        let p_sym = f64::from(mix_logs[7]).exp();
        let p_other = f64::from(mix_logs[1]).exp();
        assert!(
            (p_sym - 0.80).abs() < 0.01,
            "expected ~0.80 on c_sym, got {p_sym}"
        );
        assert!(
            p_cur > 0.19 && p_cur < 0.21,
            "convex mixture must retain ~0.20*0.99 mass on c_cur, got {p_cur}"
        );
        assert!(p_other > 0.0, "no zero probability on any color");
    }

    #[test]
    fn rejects_invalid_cell_object_ids_bg_color_and_out_of_range_encoded_offsets() {
        let frame = [0u8; GRID_CELLS];
        assert!(synthesize_symbolic_transition(&frame, &[0u8; 10], None, &[]).is_err());
        let valid_ids = vec![0xFFu8; CELL_OBJECT_IDS_BYTES];
        assert!(synthesize_symbolic_transition(&frame, &valid_ids, Some(16), &[]).is_err());

        // Encoded offset > 128 must fail closed.
        let bad_translate = vec![(
            0,
            DerivedRelationalEffect::Translate {
                rule_id: "bad_dx".into(),
                object_id: 1,
                dx_enc: 129,
                dy_enc: 64,
                priority_bp: 5000,
                confidence_bp: 8000,
            },
        )];
        assert!(
            synthesize_symbolic_transition(&frame, &valid_ids, Some(0), &bad_translate).is_err()
        );
        let bad_spawn = vec![(
            0,
            DerivedRelationalEffect::SpawnCopy {
                rule_id: "bad_dy".into(),
                source_object_id: 1,
                dx_enc: 64,
                dy_enc: 200,
                priority_bp: 5000,
                confidence_bp: 8000,
            },
        )];
        assert!(synthesize_symbolic_transition(&frame, &valid_ids, Some(0), &bad_spawn).is_err());
    }
}
