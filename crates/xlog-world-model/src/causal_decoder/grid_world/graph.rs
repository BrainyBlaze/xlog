//! Registry definitions shared by full-transition training and menu inference.

use super::super::grid::append;
use super::encoding::{
    cell_features, invariant_cell_features, neighbor_color_columns, patch_changed_columns,
    patch_same_prev2_columns, ACTION_MENU_WIDTH, CELL_FEATURES, INVARIANT_FEATURES,
    LOCAL_CLICK_WIDTH, NEIGHBORS, PATCH_CELLS,
};
use super::*;
use xlog_ir::tensor::{TensorOperation as Op, TensorParameter};

pub(super) const ENCODE: &str = "encode_grid_history";
pub(super) const REFINE: &str = "predict_grid_transition";
pub(super) const WORLD: &str = "grid_world";
pub(super) const ACTION_ROLE_WEIGHT: &str = "grid.action_role.weight";
pub(super) const EPISODE_IN_WEIGHT: &str = "grid.episode_in.weight";
pub(super) const EPISODE_SLOT_MIX_WEIGHT: &str = "grid.episode_slot_mix.weight";
pub(super) const EPISODE_GATE_BIAS: &str = "grid.episode_gate.bias";
pub(super) const EPISODE_GATE_BIAS_INIT: f32 = -4.0;
pub(super) const EPISODE_FRAME_WEIGHT: &str = "grid.episode_frame.weight";
pub(super) const EPISODE_WRITE_SALIENCE_WEIGHT: &str = "grid.episode_write_salience.weight";
pub(super) const EPISODE_WRITE_SALIENCE_INIT: f32 = 4.0;
pub(super) const EPISODE_GATE_SALIENCE_WEIGHT: &str = "grid.episode_gate_salience.weight";
pub(super) const EPISODE_GATE_SALIENCE_INIT: f32 = 1.5;
pub(super) const STATE_VALUE_WEIGHT: &str = "grid.state_value.outcome.weight";
pub(super) const ACTION_Q_WEIGHT: &str = "grid.action_q.outcome.weight";
const HEAD: &str = "grid.outcome.weight";
pub(super) const DEPTHS: usize = 4;
pub(super) const MAX_EPISODE_STATE_SLOTS: usize = 8;
const HEAD_DIM: usize = 64;
const LOCAL_WIDTH: usize = 64;
const PATCH_GRID_SIDE: usize = GRID_SIDE / 2;
const SPATIAL_ROPE_THETA: f32 = 100.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GridGraphOptions {
    pub symbolic_attention_modulation: bool,
    pub relational_attention_bias: bool,
    pub insertion_depth: usize,
    pub spatial_rope_2d: bool,
    pub episode_state_slots: usize,
    pub spatial_episode_state: bool,
    pub gated_episode_memory: bool,
    pub signed_value_head: bool,
}

impl Default for GridGraphOptions {
    fn default() -> Self {
        Self {
            symbolic_attention_modulation: false,
            relational_attention_bias: false,
            insertion_depth: DEPTHS,
            spatial_rope_2d: false,
            episode_state_slots: 0,
            spatial_episode_state: false,
            gated_episode_memory: false,
            signed_value_head: false,
        }
    }
}

struct GatedLocalFrameWeights {
    frame_state_w: usize,
    write_salience_w: usize,
    gate_salience_w: usize,
}

struct GatedEpisodeWeights {
    dec_in: usize,
    dec_read_route: usize,
    dec_out: usize,
    state_w: usize,
    write_route_w: usize,
    local_frame: Option<GatedLocalFrameWeights>,
    slot_mix_w: usize,
    gate_in_w: usize,
    gate_prev_w: usize,
    gate_action_w: usize,
    gate_bias: usize,
    cand_in_w: usize,
    cand_prev_w: usize,
    cand_action_w: usize,
    cand_bias: usize,
}

enum EpisodeUpdateWeights {
    Legacy {
        state_w: usize,
        prev_w: usize,
        write_route_w: Option<usize>,
    },
    Gated(GatedEpisodeWeights),
}

fn unpack_episode_slots(
    body: &mut TensorProgram,
    episode_input: usize,
    slots: usize,
    width: usize,
) -> usize {
    let ep_row = append(
        body,
        Op::Row {
            input: episode_input,
            row: 0,
        },
    );
    let slot_rows: Vec<usize> = (0..slots)
        .map(|slot| gather(body, ep_row, (slot * width..(slot + 1) * width).collect()))
        .collect();
    append(body, Op::Stack { inputs: slot_rows })
}

fn flatten_and_broadcast_slots(body: &mut TensorProgram, slots_mat: usize, slots: usize) -> usize {
    let flat_slots: Vec<usize> = (0..slots)
        .map(|slot| {
            append(
                body,
                Op::Row {
                    input: slots_mat,
                    row: slot,
                },
            )
        })
        .collect();
    let flat_row = append(body, Op::ConcatColumns { inputs: flat_slots });
    append(body, Op::Broadcast { input: flat_row })
}

fn allocate_episode_weights(
    decoder: &mut TensorProgram,
    options: GridGraphOptions,
    encoding: GridEncoding,
    width: usize,
    episode_width: usize,
) -> Option<EpisodeUpdateWeights> {
    if episode_width == 0 {
        return None;
    }
    if options.gated_episode_memory {
        let slots = options.episode_state_slots;
        let local_frame = encoding
            .has_local_readout()
            .then(|| GatedLocalFrameWeights {
                frame_state_w: weight(
                    decoder,
                    EPISODE_FRAME_WEIGHT.into(),
                    width,
                    encoding.frame_width(),
                ),
                write_salience_w: weight(
                    decoder,
                    EPISODE_WRITE_SALIENCE_WEIGHT.into(),
                    slots,
                    PATCH_CELLS,
                ),
                gate_salience_w: weight(
                    decoder,
                    EPISODE_GATE_SALIENCE_WEIGHT.into(),
                    width,
                    PATCH_CELLS,
                ),
            });
        return Some(EpisodeUpdateWeights::Gated(GatedEpisodeWeights {
            dec_in: weight(decoder, "grid.episode_dec_in.weight".into(), width, width),
            dec_read_route: weight(
                decoder,
                "grid.episode_dec_read_route.weight".into(),
                slots,
                width,
            ),
            dec_out: weight(
                decoder,
                "grid.episode_dec.outcome.weight".into(),
                GRID_READOUT,
                width,
            ),
            state_w: weight(decoder, "grid.episode_state.weight".into(), width, width),
            write_route_w: weight(
                decoder,
                "grid.episode_write_route.weight".into(),
                slots,
                width,
            ),
            local_frame,
            slot_mix_w: weight(decoder, EPISODE_SLOT_MIX_WEIGHT.into(), slots, slots),
            gate_in_w: weight(decoder, "grid.episode_gate_in.weight".into(), width, width),
            gate_prev_w: weight(
                decoder,
                "grid.episode_gate_prev.weight".into(),
                width,
                width,
            ),
            gate_action_w: weight(
                decoder,
                "grid.episode_gate_action.weight".into(),
                width,
                width,
            ),
            gate_bias: weight(decoder, EPISODE_GATE_BIAS.into(), slots, width),
            cand_in_w: weight(decoder, "grid.episode_cand_in.weight".into(), width, width),
            cand_prev_w: weight(
                decoder,
                "grid.episode_cand_prev.weight".into(),
                width,
                width,
            ),
            cand_action_w: weight(
                decoder,
                "grid.episode_cand_action.weight".into(),
                width,
                width,
            ),
            cand_bias: weight(decoder, "grid.episode_cand.bias".into(), slots, width),
        }));
    }
    if options.spatial_episode_state {
        let slots = options.episode_state_slots;
        return Some(EpisodeUpdateWeights::Legacy {
            state_w: weight(decoder, "grid.episode_state.weight".into(), width, width),
            prev_w: weight(decoder, "grid.episode_prev.weight".into(), width, width),
            write_route_w: Some(weight(
                decoder,
                "grid.episode_write_route.weight".into(),
                slots,
                width,
            )),
        });
    }
    Some(EpisodeUpdateWeights::Legacy {
        state_w: weight(
            decoder,
            "grid.episode_state.weight".into(),
            episode_width,
            width,
        ),
        prev_w: weight(
            decoder,
            "grid.episode_prev.weight".into(),
            episode_width,
            episode_width,
        ),
        write_route_w: None,
    })
}

fn build_gated_write_pool(
    decoder: &mut TensorProgram,
    state: usize,
    gated: &GatedEpisodeWeights,
) -> (usize, Option<usize>) {
    let state_norm = layer_norm(decoder, state);
    let mut write_route = linear(decoder, state_norm, gated.write_route_w);
    let mut write_val = linear(decoder, state_norm, gated.state_w);
    let mut novel_info = None;
    if let Some(lf) = &gated.local_frame {
        let changed = gather(decoder, 3, patch_changed_columns());
        let same_prev2 = gather(decoder, 3, patch_same_prev2_columns());
        let reverted = append(
            decoder,
            Op::Multiply {
                left: changed,
                right: same_prev2,
            },
        );
        let novel = append(
            decoder,
            Op::Subtract {
                left: changed,
                right: reverted,
            },
        );
        let salience = linear(decoder, novel, lf.write_salience_w);
        write_route = add(decoder, write_route, salience);
        let frame_val = linear(decoder, 3, lf.frame_state_w);
        write_val = add(decoder, write_val, frame_val);
        novel_info = Some((novel, lf.gate_salience_w));
    }
    let zero_col = append(decoder, Op::Zeros { columns: 1 });
    let uniform_logits = append(decoder, Op::Broadcast { input: zero_col });
    let uniform_attn = append(
        decoder,
        Op::SoftmaxCols {
            input: uniform_logits,
        },
    );
    let mean_val = append(
        decoder,
        Op::MatMul {
            left: uniform_attn,
            right: write_val,
            transpose_left: true,
        },
    );
    let mean_bcast = append(decoder, Op::Broadcast { input: mean_val });
    let centered_val = append(
        decoder,
        Op::Subtract {
            left: write_val,
            right: mean_bcast,
        },
    );
    let write_attn = append(decoder, Op::SoftmaxCols { input: write_route });
    let pooled = append(
        decoder,
        Op::MatMul {
            left: write_attn,
            right: centered_val,
            transpose_left: true,
        },
    );
    let gate_salience = novel_info.map(|(novel, gate_sal_w)| {
        let pooled_novel = append(
            decoder,
            Op::MatMul {
                left: write_attn,
                right: novel,
                transpose_left: true,
            },
        );
        linear(decoder, pooled_novel, gate_sal_w)
    });
    (pooled, gate_salience)
}

fn build_gated_episode_update(
    decoder: &mut TensorProgram,
    state: usize,
    cls: usize,
    prev_slots: usize,
    slots: usize,
    gated: &GatedEpisodeWeights,
) -> usize {
    let (pooled, gate_salience) = build_gated_write_pool(decoder, state, gated);
    let slot_mix = append(
        decoder,
        Op::Parameter {
            weight: gated.slot_mix_w,
        },
    );
    let mixed_prev = append(
        decoder,
        Op::MatMul {
            left: slot_mix,
            right: prev_slots,
            transpose_left: false,
        },
    );
    let gate_in = linear(decoder, pooled, gated.gate_in_w);
    let gate_prev = linear(decoder, mixed_prev, gated.gate_prev_w);
    let gate_act_row = linear(decoder, cls, gated.gate_action_w);
    let gate_act = append(
        decoder,
        Op::Stack {
            inputs: vec![gate_act_row; slots],
        },
    );
    let mut gate_sum = add(decoder, gate_in, gate_prev);
    gate_sum = add(decoder, gate_sum, gate_act);
    if let Some(gate_sal) = gate_salience {
        gate_sum = add(decoder, gate_sum, gate_sal);
    }
    let gate_bias = append(
        decoder,
        Op::Parameter {
            weight: gated.gate_bias,
        },
    );
    let gate_pre = add(decoder, gate_sum, gate_bias);
    let z = append(decoder, Op::Sigmoid { input: gate_pre });
    let cand_in = linear(decoder, pooled, gated.cand_in_w);
    let cand_prev = linear(decoder, mixed_prev, gated.cand_prev_w);
    let cand_act_row = linear(decoder, cls, gated.cand_action_w);
    let cand_act = append(
        decoder,
        Op::Stack {
            inputs: vec![cand_act_row; slots],
        },
    );
    let cand_base = add(decoder, cand_in, cand_prev);
    let cand_sum = add(decoder, cand_base, cand_act);
    let cand_bias = append(
        decoder,
        Op::Parameter {
            weight: gated.cand_bias,
        },
    );
    let cand_pre = add(decoder, cand_sum, cand_bias);
    let cand = append(decoder, Op::Tanh { input: cand_pre });
    // Algebraically (1 - z) * prev_slots + z * cand with full FP32 retention precision near z = 0.
    let diff = append(
        decoder,
        Op::Subtract {
            left: cand,
            right: prev_slots,
        },
    );
    let step = append(
        decoder,
        Op::Multiply {
            left: z,
            right: diff,
        },
    );
    let updated = add(decoder, prev_slots, step);
    flatten_and_broadcast_slots(decoder, updated, slots)
}

fn spatial(widths: &[usize], width: usize) -> TensorProgram {
    TensorProgram {
        signature: TensorSignature::Spatial {
            input_widths: widths.to_vec(),
            output_width: width,
        },
        parameters: Vec::new(),
        operations: (0..widths.len())
            .map(|argument| Op::Argument { argument })
            .collect(),
        output: 0,
        vocabulary: GRID_COLORS,
        max_context: GRID_TOKENS,
    }
}

fn weight(body: &mut TensorProgram, name: String, rows: usize, columns: usize) -> usize {
    let id = body.parameters.len();
    body.parameters.push(TensorParameter {
        name,
        shape: vec![rows, columns],
        float32: true,
    });
    id
}

fn linear(body: &mut TensorProgram, input: usize, weight: usize) -> usize {
    append(body, Op::Linear { input, weight })
}

fn add(body: &mut TensorProgram, left: usize, right: usize) -> usize {
    append(body, Op::Add { left, right })
}

fn gather(body: &mut TensorProgram, input: usize, indices: Vec<usize>) -> usize {
    append(body, Op::GatherColumns { input, indices })
}

fn layer_norm(body: &mut TensorProgram, input: usize) -> usize {
    append(
        body,
        Op::LayerNorm {
            input,
            epsilon: 1.0e-5,
        },
    )
}

/// Shared across cells and refinement depths. Both hidden transformations have biases in the two-layer readout.
struct CellReadout {
    cell_weight: usize,
    click_weight: usize,
    action_context: usize,
    hidden: Option<(usize, usize)>,
    output_weight: usize,
}

impl CellReadout {
    fn new(
        body: &mut TensorProgram,
        name: &str,
        menu: usize,
        features: usize,
        outputs: usize,
        deep: bool,
    ) -> Self {
        let mut projection =
            |part, inputs| weight(body, format!("{name}.{part}.weight"), LOCAL_WIDTH, inputs);
        let cell_weight = projection("cell", features);
        let action_weight = projection("action", ACTION_MENU_WIDTH);
        let click_weight = projection("click", LOCAL_CLICK_WIDTH);
        let output_weight = weight(body, format!("{name}.outcome.weight"), outputs, LOCAL_WIDTH);
        let mut context = linear(body, menu, action_weight);
        let hidden = deep.then(|| {
            let bias = |body: &mut TensorProgram, layer| {
                let weight = weight(body, format!("{name}.{layer}.bias"), 1, LOCAL_WIDTH);
                append(body, Op::Parameter { weight })
            };
            let input_bias = bias(body, "input");
            context = add(body, context, input_bias);
            let matrix = weight(
                body,
                format!("{name}.hidden.weight"),
                LOCAL_WIDTH,
                LOCAL_WIDTH,
            );
            let row = bias(body, "hidden");
            (matrix, append(body, Op::Broadcast { input: row }))
        });
        let action_context = append(body, Op::Broadcast { input: context });
        Self {
            cell_weight,
            click_weight,
            action_context,
            hidden,
            output_weight,
        }
    }

    fn outcome(&self, body: &mut TensorProgram, cell: usize, flags: usize) -> usize {
        let click = linear(body, flags, self.click_weight);
        let conditioned = add(body, cell, self.action_context);
        let input = add(body, conditioned, click);
        let mut hidden = append(body, Op::Tanh { input });
        if let Some((matrix, bias)) = self.hidden {
            let projected = linear(body, hidden, matrix);
            let input = add(body, projected, bias);
            hidden = append(body, Op::Tanh { input });
        }
        linear(body, hidden, self.output_weight)
    }
}

/// Keep the invariant change logit and route each directional vote to its neighbour's observed colour.
fn neighbor_logits(body: &mut TensorProgram, frame: usize, sub: usize, outcome: usize) -> usize {
    let change = gather(body, outcome, vec![0]);
    let gates = gather(
        body,
        outcome,
        (1..=NEIGHBORS)
            .flat_map(|i| std::iter::repeat_n(i, GRID_COLORS))
            .collect(),
    );
    let colors = gather(body, frame, neighbor_color_columns(sub));
    let mut scores = append(
        body,
        Op::Multiply {
            left: gates,
            right: colors,
        },
    );
    // Sum the eight directional votes in pairs, preserving their colour coordinates.
    let mut width = NEIGHBORS * GRID_COLORS;
    while width > GRID_COLORS {
        let half = width / 2;
        let left = gather(body, scores, (0..half).collect());
        let right = gather(body, scores, (half..width).collect());
        scores = add(body, left, right);
        width = half;
    }
    append(
        body,
        Op::ConcatColumns {
            inputs: vec![change, scores],
        },
    )
}

struct CellInputs {
    window: usize,
    click: usize,
}

fn local_cell_readout(
    body: &mut TensorProgram,
    frame: usize,
    action: usize,
    encoding: GridEncoding,
    clicked_component: Option<usize>,
) -> (usize, [CellInputs; PATCH_CELLS]) {
    let neighbor_copy = encoding != GridEncoding::LocalCellReadout;
    let action_row = append(
        body,
        Op::Row {
            input: action,
            row: 0,
        },
    );
    let menu = gather(body, action_row, (0..ACTION_MENU_WIDTH).collect());
    let direct = CellReadout::new(
        body,
        "grid.local",
        menu,
        CELL_FEATURES,
        GRID_COLORS + 1,
        neighbor_copy,
    );
    let neighbor = neighbor_copy.then(|| {
        CellReadout::new(
            body,
            "grid.neighbor",
            menu,
            INVARIANT_FEATURES,
            NEIGHBORS + 1,
            true,
        )
    });

    let local_component = clicked_component.map(|component| {
        let [_, _, within_two, _] = encoding.cell_click_features(0);
        let radius = gather(body, action, vec![within_two; PATCH_CELLS]);
        append(
            body,
            Op::Multiply {
                left: component,
                right: radius,
            },
        )
    });
    let mut columns = Vec::with_capacity(PATCH_CELLS + 1);
    let cells = std::array::from_fn(|sub| {
        let window = gather(body, frame, cell_features(sub));
        let cell = linear(body, window, direct.cell_weight);
        let indices = encoding.cell_click_features(sub);
        let click = if let Some(component) = local_component {
            let [clicked, within_one, within_two, _] = indices;
            let geometry = gather(body, action, vec![clicked, within_one, within_two]);
            let nearby_match = gather(body, component, vec![sub]);
            append(
                body,
                Op::ConcatColumns {
                    inputs: vec![geometry, nearby_match],
                },
            )
        } else {
            gather(body, action, indices.into())
        };
        let mut outcome = direct.outcome(body, cell, click);
        if let Some(layer) = &neighbor {
            let invariant = gather(body, frame, invariant_cell_features(sub));
            let cell = linear(body, invariant, layer.cell_weight);
            let votes = layer.outcome(body, cell, click);
            let copy = neighbor_logits(body, frame, sub, votes);
            outcome = add(body, outcome, copy);
        }
        columns.push(outcome);
        CellInputs { window, click }
    });
    // Progress is predicted by the global readout.
    let zero = append(body, Op::Zeros { columns: 1 });
    columns.push(append(body, Op::Broadcast { input: zero }));
    (append(body, Op::ConcatColumns { inputs: columns }), cells)
}

struct CellContext {
    local: usize,
    gate: usize,
}

/// Local context and slot gates are reused at every refinement.
struct SharedCellHead {
    contexts: [CellContext; PATCH_CELLS],
    slot_width: usize,
    patch_weight: usize,
    progress_weight: usize,
}

impl SharedCellHead {
    fn new(
        body: &mut TensorProgram,
        cells: [CellInputs; PATCH_CELLS],
        encoding: GridEncoding,
    ) -> Self {
        let (slot_width, _) = encoding.projection_shape();
        let width = encoding.width();
        let context_width = width - 2 * slot_width;
        let mut projection = |part, inputs| {
            weight(
                body,
                format!("grid.global_cell.{part}.weight"),
                context_width,
                inputs,
            )
        };
        let cell_weight = projection("cell", CELL_FEATURES);
        let click_weight = projection("click", LOCAL_CLICK_WIDTH);
        let patch_weight = projection("patch", width);
        let bias = weight(body, "grid.global_cell.bias".into(), 1, context_width);
        let progress_weight = weight(body, "grid.progress.outcome.weight".into(), 1, width);
        let bias = append(body, Op::Parameter { weight: bias });
        let bias = append(body, Op::Broadcast { input: bias });
        let contexts = cells.map(|cell| {
            let window = linear(body, cell.window, cell_weight);
            let click = linear(body, cell.click, click_weight);
            let context = add(body, window, click);
            let local = add(body, context, bias);
            let activated = append(body, Op::Tanh { input: local });
            let gate = gather(body, activated, (0..slot_width).collect());
            CellContext { local, gate }
        });
        Self {
            contexts,
            slot_width,
            patch_weight,
            progress_weight,
        }
    }

    fn residual(&self, body: &mut TensorProgram, state: usize, outcome_weight: usize) -> usize {
        let norm = layer_norm(body, state);
        let patch = linear(body, norm, self.patch_weight);
        let mut columns = Vec::with_capacity(PATCH_CELLS + 1);
        for (sub, context) in self.contexts.iter().enumerate() {
            let start = sub * self.slot_width;
            let slot = gather(body, norm, (start..start + self.slot_width).collect());
            let gated = append(
                body,
                Op::Multiply {
                    left: slot,
                    right: context.gate,
                },
            );
            let input = add(body, patch, context.local);
            let mixed = append(body, Op::Tanh { input });
            let features = append(
                body,
                Op::ConcatColumns {
                    inputs: vec![slot, gated, mixed],
                },
            );
            columns.push(linear(body, features, outcome_weight));
        }
        columns.push(linear(body, norm, self.progress_weight));
        append(body, Op::ConcatColumns { inputs: columns })
    }
}

struct SymbolicModulationWeights {
    scale: usize,
    shift: usize,
    query: usize,
    key: usize,
}

/// A physical parameter ID is reused on every invocation of a tied block.
struct Block {
    heads: usize,
    query: usize,
    key: usize,
    value: usize,
    projection: usize,
    expand: usize,
    contract: usize,
    symbolic: Option<SymbolicModulationWeights>,
}

impl Block {
    fn new(
        body: &mut TensorProgram,
        name: &str,
        width: usize,
        symbolic_role_width: Option<usize>,
    ) -> Self {
        let mut matrix =
            |part, rows, columns| weight(body, format!("{name}.{part}.weight"), rows, columns);
        let query = matrix("query", width, width);
        let key = matrix("key", width, width);
        let value = matrix("value", width, width);
        let projection = matrix("attention", width, width);
        let expand = matrix("expand", 4 * width, width);
        let contract = matrix("contract", width, 4 * width);
        let symbolic = symbolic_role_width.map(|role_width| SymbolicModulationWeights {
            scale: matrix("sym_scale", width, role_width),
            shift: matrix("sym_shift", width, role_width),
            query: matrix("sym_query", width, role_width),
            key: matrix("sym_key", width, role_width),
        });
        Self {
            heads: width / HEAD_DIM,
            query,
            key,
            value,
            projection,
            expand,
            contract,
            symbolic,
        }
    }

    fn apply(
        &self,
        body: &mut TensorProgram,
        state: usize,
        condition: Option<(usize, usize)>,
        role_input: Option<usize>,
        spatial_rope_2d: bool,
        relational_bias: bool,
    ) -> usize {
        let effective_condition = match (&self.symbolic, role_input) {
            (Some(sym), Some(roles)) => {
                let sym_scale = linear(body, roles, sym.scale);
                let sym_shift = linear(body, roles, sym.shift);
                match condition {
                    Some((scale_delta, shift)) => Some((
                        add(body, scale_delta, sym_scale),
                        add(body, shift, sym_shift),
                    )),
                    None => Some((sym_scale, sym_shift)),
                }
            }
            _ => condition,
        };
        let normalize = |body: &mut TensorProgram, input| {
            let norm = layer_norm(body, input);
            if let Some((scale_delta, shift)) = effective_condition {
                let delta = append(
                    body,
                    Op::Multiply {
                        left: norm,
                        right: scale_delta,
                    },
                );
                let scaled = add(body, norm, delta);
                add(body, scaled, shift)
            } else {
                norm
            }
        };
        let norm = normalize(body, state);
        let mut q_fp32 = linear(body, norm, self.query);
        let mut k_fp32 = linear(body, norm, self.key);
        let v_fp32 = linear(body, norm, self.value);
        if let (Some(sym), Some(roles)) = (&self.symbolic, role_input) {
            let q_delta = linear(body, roles, sym.query);
            let k_delta = linear(body, roles, sym.key);
            q_fp32 = add(body, q_fp32, q_delta);
            k_fp32 = add(body, k_fp32, k_delta);
        }
        let mut query = append(body, Op::Bfloat16 { input: q_fp32 });
        let mut key = append(body, Op::Bfloat16 { input: k_fp32 });
        let value = append(body, Op::Bfloat16 { input: v_fp32 });
        if spatial_rope_2d {
            query = append(
                body,
                Op::Rotary {
                    input: query,
                    heads: self.heads,
                    head_dim: HEAD_DIM,
                    theta: SPATIAL_ROPE_THETA,
                    spatial_grid_side: Some(PATCH_GRID_SIDE),
                },
            );
            key = append(
                body,
                Op::Rotary {
                    input: key,
                    heads: self.heads,
                    head_dim: HEAD_DIM,
                    theta: SPATIAL_ROPE_THETA,
                    spatial_grid_side: Some(PATCH_GRID_SIDE),
                },
            );
        }
        let attended = append(
            body,
            Op::Attention {
                query,
                key,
                value,
                bidirectional: true,
                relational_bias,
                heads: self.heads,
                kv_heads: self.heads,
                head_dim: HEAD_DIM,
            },
        );
        let attended = append(body, Op::Float32 { input: attended });
        let attended = linear(body, attended, self.projection);
        let state = add(body, state, attended);
        let norm = normalize(body, state);
        let expanded = linear(body, norm, self.expand);
        let nonlinear = append(body, Op::Tanh { input: expanded });
        let correction = linear(body, nonlinear, self.contract);
        add(body, state, correction)
    }
}

pub(super) fn definitions(
    loops: usize,
    encoding: GridEncoding,
    role_width: Option<usize>,
) -> Result<FunctionRegistry> {
    definitions_with_options(
        loops,
        encoding,
        role_width,
        &[],
        &[],
        GridGraphOptions::default(),
    )
}

pub(super) fn definitions_with_options(
    loops: usize,
    encoding: GridEncoding,
    role_width: Option<usize>,
    insertions: &[super::edits::SpatialInsertion],
    extra_parameters: &[TensorParameter],
    options: GridGraphOptions,
) -> Result<FunctionRegistry> {
    if !matches!(loops, 1 | DEPTHS) {
        return Err(invalid("grid refinement loops must be one or four"));
    }
    if !(1..=DEPTHS).contains(&options.insertion_depth) {
        return Err(invalid(format!(
            "insertion_depth must be between 1 and {DEPTHS}"
        )));
    }
    if options.symbolic_attention_modulation && role_width.is_none() {
        return Err(invalid(
            "symbolic_attention_modulation requires positive action_role_width",
        ));
    }
    if options.episode_state_slots > MAX_EPISODE_STATE_SLOTS {
        return Err(invalid(format!(
            "episode_state_slots must be at most {MAX_EPISODE_STATE_SLOTS}"
        )));
    }
    if options.spatial_episode_state && options.episode_state_slots == 0 {
        return Err(invalid(
            "spatial_episode_state requires episode_state_slots > 0",
        ));
    }
    if options.gated_episode_memory
        && (options.episode_state_slots == 0 || !options.spatial_episode_state)
    {
        return Err(invalid(
            "gated_episode_memory requires episode_state_slots > 0 and spatial_episode_state=true",
        ));
    }
    if role_width.is_some_and(|width| {
        width == 0
            || u32::try_from(width).is_err()
            || width > isize::MAX as usize / (GRID_TOKENS * size_of::<f32>())
    }) {
        return Err(invalid(
            "action role width exceeds the native observation dimensions",
        ));
    }
    let width = encoding.width();
    let action_width = encoding.action_width();
    let episode_width = options.episode_state_slots * width;
    let value_width = if options.signed_value_head { 2 } else { 0 };
    let frames = [
        encoding.frame_width(),
        encoding.frame_width(),
        encoding.frame_width(),
        width,
    ];
    let mut encoder_widths = frames.to_vec();
    let encoder_episode_input = encoder_widths.len();
    if episode_width > 0 {
        encoder_widths.push(episode_width);
    }
    let mut encoder = spatial(&encoder_widths, width);
    let (outputs, inputs) = encoding.projection_shape();
    let name = match encoding {
        GridEncoding::PackedCells => "grid.patch.weight",
        _ => "grid.cell.weight",
    };
    let projection = weight(&mut encoder, name.into(), outputs, inputs);
    let recurrent = weight(&mut encoder, "grid.history.weight".into(), width, width);
    let project_frame = |body: &mut TensorProgram, frame| match encoding {
        GridEncoding::PackedCells => linear(body, frame, projection),
        _ => {
            let cells = (0..PATCH_CELLS)
                .map(|sub| {
                    let input = gather(body, frame, cell_features(sub));
                    linear(body, input, projection)
                })
                .collect();
            append(body, Op::ConcatColumns { inputs: cells })
        }
    };
    let first = project_frame(&mut encoder, 0);
    let mut state = append(&mut encoder, Op::Tanh { input: first });
    for frame in 1..3 {
        let previous = linear(&mut encoder, state, recurrent);
        let current = project_frame(&mut encoder, frame);
        let joined = add(&mut encoder, previous, current);
        state = append(&mut encoder, Op::Tanh { input: joined });
    }
    state = add(&mut encoder, state, 3);
    if episode_width > 0 {
        let ep_row = append(
            &mut encoder,
            Op::Row {
                input: encoder_episode_input,
                row: 0,
            },
        );
        if options.spatial_episode_state {
            let slots = options.episode_state_slots;
            let slot_rows: Vec<usize> = (0..slots)
                .map(|slot| {
                    gather(
                        &mut encoder,
                        ep_row,
                        (slot * width..(slot + 1) * width).collect(),
                    )
                })
                .collect();
            let slots_mat = append(&mut encoder, Op::Stack { inputs: slot_rows });
            let ep_in = weight(&mut encoder, EPISODE_IN_WEIGHT.into(), width, width);
            let route_w = weight(
                &mut encoder,
                "grid.episode_read_route.weight".into(),
                slots,
                width,
            );
            let state_norm = layer_norm(&mut encoder, state);
            let patch_route = linear(&mut encoder, state_norm, route_w);
            let patch_weights = append(&mut encoder, Op::Tanh { input: patch_route });
            let slot_vals = linear(&mut encoder, slots_mat, ep_in);
            let spatial_mem = append(
                &mut encoder,
                Op::MatMul {
                    left: patch_weights,
                    right: slot_vals,
                    transpose_left: false,
                },
            );
            state = add(&mut encoder, state, spatial_mem);
        } else {
            let ep_in = weight(&mut encoder, EPISODE_IN_WEIGHT.into(), width, episode_width);
            let ep_projected = linear(&mut encoder, ep_row, ep_in);
            let ep_broadcast = append(
                &mut encoder,
                Op::Broadcast {
                    input: ep_projected,
                },
            );
            state = add(&mut encoder, state, ep_broadcast);
        }
    }
    for layer in 0..encoding.history_blocks() {
        let block = Block::new(&mut encoder, &format!("grid.encoder.{layer}"), width, None);
        state = block.apply(
            &mut encoder,
            state,
            None,
            None,
            options.spatial_rope_2d,
            false,
        );
    }
    encoder.output = state;

    let decoder_inputs = [
        width,
        action_width,
        GRID_READOUT,
        encoding.frame_width(),
        PATCH_CELLS,
    ];
    let shared_cell = encoding == GridEncoding::SharedCellHead;
    let supervised_local = shared_cell || encoding == GridEncoding::LocalSupervisedNeighborReadout;
    let stages = DEPTHS + usize::from(supervised_local);
    let mut decoder_widths = encoding.refinement_inputs(&decoder_inputs).to_vec();
    let role_input = decoder_widths.len();
    decoder_widths.extend(role_width);
    let decoder_episode_input = decoder_widths.len();
    if episode_width > 0 {
        decoder_widths.push(episode_width);
    }
    let decoder_output_width = stages * GRID_READOUT + value_width + episode_width;
    let mut decoder = spatial(&decoder_widths, decoder_output_width);
    let action = weight(
        &mut decoder,
        "grid.action.weight".into(),
        width,
        action_width,
    );
    let embedding = linear(&mut decoder, 1, action);
    let mut state = add(&mut decoder, 0, embedding);
    let cls = append(
        &mut decoder,
        Op::Row {
            input: embedding,
            row: 0,
        },
    );
    let mut modulation = |name| {
        let matrix = weight(
            &mut decoder,
            format!("grid.condition.{name}.weight"),
            width,
            width,
        );
        let row = linear(&mut decoder, cls, matrix);
        append(&mut decoder, Op::Broadcast { input: row })
    };
    let condition = Some((modulation("scale"), modulation("shift")));
    let outputs = if shared_cell {
        GRID_COLORS + 1
    } else {
        GRID_READOUT
    };
    let head = weight(&mut decoder, HEAD.into(), outputs, width);
    let symbolic_role_width = options
        .symbolic_attention_modulation
        .then_some(role_width)
        .flatten();
    let blocks: Vec<_> = (0..DEPTHS / loops)
        .map(|layer| {
            Block::new(
                &mut decoder,
                &format!("grid.refinement.{layer}"),
                width,
                symbolic_role_width,
            )
        })
        .collect();
    // The local weights follow the refinement blocks in existing snapshots.
    let (prior, shared_head) = if encoding.has_local_readout() {
        let (local, cells) =
            local_cell_readout(&mut decoder, 3, 1, encoding, shared_cell.then_some(4));
        let prior = add(&mut decoder, 2, local);
        let shared_head = shared_cell.then(|| SharedCellHead::new(&mut decoder, cells, encoding));
        (prior, shared_head)
    } else {
        (2, None)
    };
    let mut context = embedding;
    if let Some(columns) = role_width {
        let projection = weight(&mut decoder, ACTION_ROLE_WEIGHT.into(), width, columns);
        let roles = linear(&mut decoder, role_input, projection);
        state = add(&mut decoder, state, roles);
        if !insertions.is_empty() {
            context = add(&mut decoder, embedding, roles);
        }
    }
    let episode_weights =
        allocate_episode_weights(&mut decoder, options, encoding, width, episode_width);
    let signed_value_weights = options.signed_value_head.then(|| {
        let v_weight = weight(&mut decoder, STATE_VALUE_WEIGHT.into(), 1, width);
        let q_weight = weight(&mut decoder, ACTION_Q_WEIGHT.into(), 1, width);
        (v_weight, q_weight)
    });
    decoder.parameters.extend_from_slice(extra_parameters);
    let enc_param_len = encoder.parameters.len();
    let mut outputs = Vec::with_capacity(stages + value_width + usize::from(episode_width > 0));
    if supervised_local {
        outputs.push(prior);
    }
    let gated_prev_slots = match &episode_weights {
        Some(EpisodeUpdateWeights::Gated(gated)) => {
            let prev_slots = unpack_episode_slots(
                &mut decoder,
                decoder_episode_input,
                options.episode_state_slots,
                width,
            );
            let dec_slot_vals = linear(&mut decoder, prev_slots, gated.dec_in);
            Some((
                prev_slots,
                dec_slot_vals,
                gated.dec_read_route,
                gated.dec_out,
            ))
        }
        _ => None,
    };
    let mut step_idx = 0usize;
    for block in blocks {
        for _ in 0..loops {
            state = block.apply(
                &mut decoder,
                state,
                condition,
                role_width.map(|_| role_input),
                options.spatial_rope_2d,
                options.relational_attention_bias,
            );
            step_idx += 1;
            if step_idx == options.insertion_depth && !insertions.is_empty() {
                let base_state = state;
                for insertion in insertions {
                    let proj_local = insertion
                        .projection_param
                        .checked_sub(enc_param_len)
                        .ok_or_else(|| {
                            invalid("spatial insertion projection precedes decoder parameters")
                        })?;
                    if decoder.parameters.get(proj_local).map(|p| p.name.as_str())
                        != Some(insertion.projection_name.as_str())
                    {
                        return Err(invalid(
                            "spatial insertion projection differs from parameter layout",
                        ));
                    }
                    let feature = append(
                        &mut decoder,
                        Op::Call {
                            function: insertion.function.clone(),
                            arguments: vec![base_state, context],
                        },
                    );
                    let delta = linear(&mut decoder, feature, proj_local);
                    state = add(&mut decoder, state, delta);
                }
            }
            let (readout_state, direct_mem_logits) =
                if let Some((_, dec_slot_vals, dec_read_route, dec_out)) = gated_prev_slots {
                    let state_norm = layer_norm(&mut decoder, state);
                    let dec_route = linear(&mut decoder, state_norm, dec_read_route);
                    let dec_weights = append(&mut decoder, Op::Tanh { input: dec_route });
                    let dec_mem = append(
                        &mut decoder,
                        Op::MatMul {
                            left: dec_weights,
                            right: dec_slot_vals,
                            transpose_left: false,
                        },
                    );
                    let mem_out = linear(&mut decoder, dec_mem, dec_out);
                    (add(&mut decoder, state, dec_mem), Some(mem_out))
                } else {
                    (state, None)
                };
            let mut residual = match &shared_head {
                Some(shared) => shared.residual(&mut decoder, readout_state, head),
                None => linear(&mut decoder, readout_state, head),
            };
            if let Some(mem_out) = direct_mem_logits {
                residual = add(&mut decoder, residual, mem_out);
            }
            let calibrated = add(&mut decoder, residual, prior);
            outputs.push(append(
                &mut decoder,
                Op::SoftplusColumn {
                    input: calibrated,
                    column: GRID_READOUT - 1,
                },
            ));
        }
    }
    if let Some((v_weight, q_weight)) = signed_value_weights {
        // State value V(s): read purely from encoded state (argument 0, before action conditioning).
        let state_cls = append(&mut decoder, Op::Row { input: 0, row: 0 });
        let state_norm = layer_norm(&mut decoder, state_cls);
        let state_val = linear(&mut decoder, state_norm, v_weight);
        outputs.push(append(&mut decoder, Op::Broadcast { input: state_val }));

        // Action value Q(s, a): read from the final action-conditioned refinement state.
        let q_cls = append(
            &mut decoder,
            Op::Row {
                input: state,
                row: 0,
            },
        );
        let q_norm = layer_norm(&mut decoder, q_cls);
        let q_val = linear(&mut decoder, q_norm, q_weight);
        outputs.push(append(&mut decoder, Op::Broadcast { input: q_val }));
    }
    if let Some(ep_weights) = episode_weights {
        match ep_weights {
            EpisodeUpdateWeights::Gated(gated) => {
                let (prev_slots, _, _, _) =
                    gated_prev_slots.expect("gated episode slots unpacked before refinement");
                outputs.push(build_gated_episode_update(
                    &mut decoder,
                    state,
                    cls,
                    prev_slots,
                    options.episode_state_slots,
                    &gated,
                ));
            }
            EpisodeUpdateWeights::Legacy {
                state_w,
                prev_w,
                write_route_w: Some(route_w),
            } => {
                let slots = options.episode_state_slots;
                let prev_slots =
                    unpack_episode_slots(&mut decoder, decoder_episode_input, slots, width);
                let state_norm = layer_norm(&mut decoder, state);
                let write_route = linear(&mut decoder, state_norm, route_w);
                let write_weights = append(&mut decoder, Op::Tanh { input: write_route });
                let write_val = linear(&mut decoder, state_norm, state_w);
                let pooled = append(
                    &mut decoder,
                    Op::MatMul {
                        left: write_weights,
                        right: write_val,
                        transpose_left: true,
                    },
                );
                let from_patches = layer_norm(&mut decoder, pooled);
                let from_prev = linear(&mut decoder, prev_slots, prev_w);
                let joined = add(&mut decoder, from_patches, from_prev);
                let delta = append(&mut decoder, Op::Tanh { input: joined });
                let updated = add(&mut decoder, prev_slots, delta);
                let normalized = layer_norm(&mut decoder, updated);
                outputs.push(flatten_and_broadcast_slots(&mut decoder, normalized, slots));
            }
            EpisodeUpdateWeights::Legacy {
                state_w,
                prev_w,
                write_route_w: None,
            } => {
                let ep_prev = append(
                    &mut decoder,
                    Op::Row {
                        input: decoder_episode_input,
                        row: 0,
                    },
                );
                let cls_out = append(
                    &mut decoder,
                    Op::Row {
                        input: state,
                        row: 0,
                    },
                );
                let from_cls = linear(&mut decoder, cls_out, state_w);
                let from_prev = linear(&mut decoder, ep_prev, prev_w);
                let joined = add(&mut decoder, from_cls, from_prev);
                let delta = append(&mut decoder, Op::Tanh { input: joined });
                let updated = add(&mut decoder, ep_prev, delta);
                let normalized = layer_norm(&mut decoder, updated);
                outputs.push(append(&mut decoder, Op::Broadcast { input: normalized }));
            }
        }
    }
    decoder.output = append(&mut decoder, Op::ConcatColumns { inputs: outputs });

    let mut widths = frames.to_vec();
    widths.extend([action_width, GRID_READOUT]);
    if shared_cell {
        widths.push(PATCH_CELLS);
    }
    let full_role_input = widths.len();
    widths.extend(role_width);
    let full_episode_input = widths.len();
    if episode_width > 0 {
        widths.push(episode_width);
    }
    let mut full = spatial(&widths, decoder_output_width);
    full.parameters.extend_from_slice(&encoder.parameters);
    full.parameters.extend_from_slice(&decoder.parameters);
    let mut enc_args = vec![0, 1, 2, 3];
    if episode_width > 0 {
        enc_args.push(full_episode_input);
    }
    let encoded = append(
        &mut full,
        Op::Call {
            function: ENCODE.into(),
            arguments: enc_args,
        },
    );
    let mut arguments = encoding.refinement_inputs(&[encoded, 4, 5, 2, 6]).to_vec();
    if role_width.is_some() {
        arguments.push(full_role_input);
    }
    if episode_width > 0 {
        arguments.push(full_episode_input);
    }
    full.output = append(
        &mut full,
        Op::Call {
            function: REFINE.into(),
            arguments,
        },
    );
    let mut functions = FunctionRegistry::new();
    register(&mut functions, ENCODE, encoder)?;
    register(&mut functions, REFINE, decoder)?;
    register(&mut functions, WORLD, full)?;
    Ok(functions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::causal_decoder::grid_world::edits::{SpatialInsertion, SPATIAL_EDIT_WIDTH};

    #[test]
    fn default_options_match_legacy_definitions_bit_for_bit() {
        let legacy = definitions(1, GridEncoding::SharedCellHead, Some(16)).unwrap();
        let explicit = definitions_with_options(
            1,
            GridEncoding::SharedCellHead,
            Some(16),
            &[],
            &[],
            GridGraphOptions::default(),
        )
        .unwrap();
        for name in [ENCODE, REFINE, WORLD] {
            assert_eq!(
                serde_json::to_vec(legacy.numerical(name).unwrap()).unwrap(),
                serde_json::to_vec(explicit.numerical(name).unwrap()).unwrap()
            );
        }
    }

    #[test]
    fn symbolic_attention_modulation_wires_role_projections_and_requires_role_width() {
        let missing_roles = definitions_with_options(
            1,
            GridEncoding::SharedCellHead,
            None,
            &[],
            &[],
            GridGraphOptions {
                symbolic_attention_modulation: true,
                ..Default::default()
            },
        );
        assert!(missing_roles.is_err());

        for loops in [1usize, DEPTHS] {
            let registry = definitions_with_options(
                loops,
                GridEncoding::SharedCellHead,
                Some(16),
                &[],
                &[],
                GridGraphOptions {
                    symbolic_attention_modulation: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let world = registry.numerical(WORLD).unwrap();
            let sym_params: Vec<_> = world
                .parameters
                .iter()
                .filter(|p| p.name.contains(".sym_"))
                .collect();
            let expected_blocks = DEPTHS / loops;
            assert_eq!(sym_params.len(), expected_blocks * 4);
            for p in sym_params {
                assert_eq!(p.shape, vec![GridEncoding::SharedCellHead.width(), 16]);
            }
            for name in [ENCODE, REFINE, WORLD] {
                registry
                    .compile_numerical(name, GRID_TOKENS, 0, None)
                    .unwrap();
            }
        }
    }

    #[test]
    fn insertion_depth_places_spatial_call_at_requested_refinement_depth() {
        let base = definitions(1, GridEncoding::SharedCellHead, Some(16)).unwrap();
        let base_param_count = base.numerical(WORLD).unwrap().parameters.len();
        let width = GridEncoding::SharedCellHead.width();
        let extra = vec![TensorParameter {
            name: "grid.spatial.feature_0.proj.weight".into(),
            shape: vec![width, SPATIAL_EDIT_WIDTH],
            float32: true,
        }];
        let insertions = vec![SpatialInsertion {
            function: "grid::spatial_feature_0".into(),
            readout_param: base_param_count,
            projection_param: base_param_count,
            readout_name: extra[0].name.clone(),
            projection_name: extra[0].name.clone(),
            is_control: false,
        }];
        // Reject out-of-range depths fail-closed.
        for bad_depth in [0usize, DEPTHS + 1] {
            assert!(definitions_with_options(
                1,
                GridEncoding::SharedCellHead,
                Some(16),
                &insertions,
                &extra,
                GridGraphOptions {
                    insertion_depth: bad_depth,
                    ..Default::default()
                },
            )
            .is_err());
        }

        let reg_mid = definitions_with_options(
            1,
            GridEncoding::SharedCellHead,
            Some(16),
            &insertions,
            &extra,
            GridGraphOptions {
                insertion_depth: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let decoder = reg_mid.numerical(REFINE).unwrap();
        let attn_indices: Vec<usize> = decoder
            .operations
            .iter()
            .enumerate()
            .filter_map(|(i, op)| matches!(op, Op::Attention { .. }).then_some(i))
            .collect();
        let call_index = decoder
            .operations
            .iter()
            .position(|op| matches!(op, Op::Call { function, .. } if function == "grid::spatial_feature_0"))
            .expect("spatial insertion call must exist");
        assert_eq!(attn_indices.len(), DEPTHS);
        assert!(call_index > attn_indices[1]);
        assert!(call_index < attn_indices[2]);
    }

    #[test]
    fn spatial_rope_2d_and_episode_state_compose_with_insertions_and_compile() {
        let encoding = GridEncoding::SharedCellHead;
        let width = encoding.width();
        let options = GridGraphOptions {
            symbolic_attention_modulation: true,
            relational_attention_bias: false,
            insertion_depth: 2,
            spatial_rope_2d: true,
            episode_state_slots: 1,
            spatial_episode_state: false,
            gated_episode_memory: false,
            signed_value_head: false,
        };
        // Reject slots > MAX_EPISODE_STATE_SLOTS.
        assert!(definitions_with_options(
            1,
            encoding,
            Some(16),
            &[],
            &[],
            GridGraphOptions {
                episode_state_slots: MAX_EPISODE_STATE_SLOTS + 1,
                ..options
            },
        )
        .is_err());

        let base = definitions_with_options(1, encoding, Some(16), &[], &[], options).unwrap();
        let base_param_count = base.numerical(WORLD).unwrap().parameters.len();
        let extra = vec![TensorParameter {
            name: "grid.spatial.feature_0.proj.weight".into(),
            shape: vec![width, SPATIAL_EDIT_WIDTH],
            float32: true,
        }];
        let insertions = vec![SpatialInsertion {
            function: "grid::spatial_feature_0".into(),
            readout_param: base_param_count,
            projection_param: base_param_count,
            readout_name: extra[0].name.clone(),
            projection_name: extra[0].name.clone(),
            is_control: false,
        }];
        let mut reg =
            definitions_with_options(1, encoding, Some(16), &insertions, &extra, options).unwrap();

        // Register a minimal pure spatial feature matching the insertion signature.
        let feature_body = TensorProgram {
            signature: TensorSignature::Spatial {
                input_widths: vec![width, width],
                output_width: SPATIAL_EDIT_WIDTH,
            },
            parameters: Vec::new(),
            operations: vec![
                Op::Argument { argument: 0 },
                Op::Argument { argument: 1 },
                Op::GatherColumns {
                    input: 0,
                    indices: (0..SPATIAL_EDIT_WIDTH).collect(),
                },
            ],
            output: 2,
            vocabulary: GRID_COLORS,
            max_context: GRID_TOKENS,
        };
        register(&mut reg, "grid::spatial_feature_0", feature_body).unwrap();

        let enc = reg.compile_numerical(ENCODE, GRID_TOKENS, 0, None).unwrap();
        let dec = reg.compile_numerical(REFINE, GRID_TOKENS, 0, None).unwrap();
        let world = reg.compile_numerical(WORLD, GRID_TOKENS, 0, None).unwrap();
        // Match snapshot tensor-roster validation probe (`tokens = 1`).
        reg.compile_numerical(WORLD, 1, 0, Some((0, 1))).unwrap();

        // Encoder has 5 inputs (3 frames, positions, episode state) and 2D RoPE on every block.
        assert_eq!(enc.signature.arguments(GRID_TOKENS).unwrap().len(), 5);
        assert!(enc
            .parameters
            .iter()
            .any(|p| p.name == EPISODE_IN_WEIGHT && p.shape == vec![width, width]));
        let enc_rotaries = enc
            .operations
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    Op::Rotary {
                        spatial_grid_side: Some(PATCH_GRID_SIDE),
                        head_dim: HEAD_DIM,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(enc_rotaries, encoding.history_blocks() * 2);

        // Refinement has 2D RoPE on all 4 attention blocks (Q + K = 8 ops) and appends episode state width.
        let dec_rotaries = dec
            .operations
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    Op::Rotary {
                        spatial_grid_side: Some(PATCH_GRID_SIDE),
                        head_dim: HEAD_DIM,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(dec_rotaries, DEPTHS * 2);
        let expected_out_width = (DEPTHS + 1) * GRID_READOUT + width;
        assert_eq!(
            dec.signature
                .output(GRID_TOKENS, GRID_COLORS)
                .unwrap()
                .columns,
            expected_out_width
        );
        assert_eq!(
            world
                .signature
                .output(GRID_TOKENS, GRID_COLORS)
                .unwrap()
                .columns,
            expected_out_width
        );

        // Verify causal intervention compilation works with all options active.
        let (_, disabled_calls) = reg
            .compile_numerical_with_intervention(
                REFINE,
                GRID_TOKENS,
                0,
                None,
                Some("grid::spatial_feature_0"),
            )
            .unwrap();
        assert_eq!(disabled_calls, 1);

        // Verify exact parameter counts across tied/untied loops for SharedCellHead + role_width=16.
        for (loops, expected_base, expected_ext) in [(1usize, 74usize, 93usize), (DEPTHS, 56, 63)] {
            let baseline = definitions(loops, encoding, Some(16)).unwrap();
            let extended =
                definitions_with_options(loops, encoding, Some(16), &[], &[], options).unwrap();
            let base_n = baseline.numerical(WORLD).unwrap().parameters.len();
            let ext_n = extended.numerical(WORLD).unwrap().parameters.len();
            assert_eq!(base_n, expected_base);
            assert_eq!(ext_n, expected_ext);
        }
    }

    #[test]
    fn eight_episode_state_slots_spatial_memory_and_signed_value_heads_compile() {
        let encoding = GridEncoding::SharedCellHead;
        let width = encoding.width();
        let options = GridGraphOptions {
            symbolic_attention_modulation: true,
            relational_attention_bias: false,
            insertion_depth: 2,
            spatial_rope_2d: true,
            episode_state_slots: MAX_EPISODE_STATE_SLOTS,
            spatial_episode_state: true,
            gated_episode_memory: false,
            signed_value_head: true,
        };
        assert_eq!(MAX_EPISODE_STATE_SLOTS, 8);
        assert!(definitions_with_options(
            1,
            encoding,
            Some(16),
            &[],
            &[],
            GridGraphOptions {
                episode_state_slots: MAX_EPISODE_STATE_SLOTS + 1,
                ..options
            },
        )
        .is_err());
        assert!(definitions_with_options(
            1,
            encoding,
            Some(16),
            &[],
            &[],
            GridGraphOptions {
                episode_state_slots: 0,
                spatial_episode_state: true,
                ..Default::default()
            },
        )
        .is_err());

        let without_value = definitions_with_options(
            1,
            encoding,
            Some(16),
            &[],
            &[],
            GridGraphOptions {
                signed_value_head: false,
                ..options
            },
        )
        .unwrap();
        let with_value =
            definitions_with_options(1, encoding, Some(16), &[], &[], options).unwrap();

        let base_world = without_value.numerical(WORLD).unwrap();
        let val_world = with_value.numerical(WORLD).unwrap();
        assert_eq!(val_world.parameters.len(), base_world.parameters.len() + 2);
        assert!(val_world
            .parameters
            .iter()
            .any(|p| p.name == STATE_VALUE_WEIGHT && p.shape == vec![1, width]));
        assert!(val_world
            .parameters
            .iter()
            .any(|p| p.name == ACTION_Q_WEIGHT && p.shape == vec![1, width]));

        let enc = with_value
            .compile_numerical(ENCODE, GRID_TOKENS, 0, None)
            .unwrap();
        let dec = with_value
            .compile_numerical(REFINE, GRID_TOKENS, 0, None)
            .unwrap();
        let world = with_value
            .compile_numerical(WORLD, GRID_TOKENS, 0, None)
            .unwrap();
        // Snapshot validation probe (`tokens = 1`) must pass with spatial slot cross-projection.
        with_value
            .compile_numerical(WORLD, 1, 0, Some((0, 1)))
            .unwrap();

        // Spatial episode memory must NOT globally broadcast row 0 across all 1024 patches in encoder.
        assert!(!enc
            .operations
            .iter()
            .any(|op| matches!(op, Op::Broadcast { .. })));
        assert!(enc.operations.iter().any(|op| matches!(
            op,
            Op::MatMul {
                transpose_left: false,
                ..
            }
        )));
        assert!(dec.operations.iter().any(|op| matches!(
            op,
            Op::MatMul {
                transpose_left: true,
                ..
            }
        )));
        assert_eq!(
            enc.parameters
                .iter()
                .find(|p| p.name == EPISODE_IN_WEIGHT)
                .unwrap()
                .shape,
            vec![width, width]
        );
        assert_eq!(
            enc.parameters
                .iter()
                .find(|p| p.name == "grid.episode_read_route.weight")
                .unwrap()
                .shape,
            vec![MAX_EPISODE_STATE_SLOTS, width]
        );

        let expected_ep_width = 8 * width;
        let expected_out_width = (DEPTHS + 1) * GRID_READOUT + 2 + expected_ep_width;
        assert_eq!(
            dec.signature
                .output(GRID_TOKENS, GRID_COLORS)
                .unwrap()
                .columns,
            expected_out_width
        );
        assert_eq!(
            world
                .signature
                .output(GRID_TOKENS, GRID_COLORS)
                .unwrap()
                .columns,
            expected_out_width
        );

        // Legacy broadcast episode mode with 8 slots still preserves [width, 8*width] projection.
        let legacy_8 = definitions_with_options(
            1,
            encoding,
            Some(16),
            &[],
            &[],
            GridGraphOptions {
                spatial_episode_state: false,
                ..options
            },
        )
        .unwrap();
        let legacy_enc = legacy_8
            .compile_numerical(ENCODE, GRID_TOKENS, 0, None)
            .unwrap();
        assert_eq!(
            legacy_enc
                .parameters
                .iter()
                .find(|p| p.name == EPISODE_IN_WEIGHT)
                .unwrap()
                .shape,
            vec![width, expected_ep_width]
        );

        // Signed value head without episode state slots compiles cleanly with +2 output columns.
        let value_only = definitions_with_options(
            1,
            encoding,
            Some(16),
            &[],
            &[],
            GridGraphOptions {
                signed_value_head: true,
                ..Default::default()
            },
        )
        .unwrap();
        let vo_world = value_only
            .compile_numerical(WORLD, GRID_TOKENS, 0, None)
            .unwrap();
        assert_eq!(
            vo_world
                .signature
                .output(GRID_TOKENS, GRID_COLORS)
                .unwrap()
                .columns,
            (DEPTHS + 1) * GRID_READOUT + 2
        );
    }

    #[test]
    fn relational_attention_bias_targets_only_decoder_attention_layers_and_preserves_legacy_json() {
        let legacy = definitions_with_options(
            1,
            GridEncoding::SharedCellHead,
            None,
            &[],
            &[],
            GridGraphOptions::default(),
        )
        .unwrap();
        let legacy_json = serde_json::to_string(legacy.numerical(REFINE).unwrap()).unwrap();
        assert!(
            !legacy_json.contains("relational_bias"),
            "default graph JSON must omit relational_bias for snapshot compatibility"
        );

        let enabled = definitions_with_options(
            1,
            GridEncoding::SharedCellHead,
            None,
            &[],
            &[],
            GridGraphOptions {
                relational_attention_bias: true,
                ..Default::default()
            },
        )
        .unwrap();
        let enc = enabled
            .compile_numerical(ENCODE, GRID_TOKENS, 0, None)
            .unwrap();
        let dec = enabled
            .compile_numerical(REFINE, GRID_TOKENS, 0, None)
            .unwrap();
        let world = enabled
            .compile_numerical(WORLD, GRID_TOKENS, 0, None)
            .unwrap();

        let enc_flags: Vec<bool> = enc
            .operations
            .iter()
            .filter_map(|op| match *op {
                Op::Attention {
                    relational_bias, ..
                } => Some(relational_bias),
                _ => None,
            })
            .collect();
        let dec_flags: Vec<bool> = dec
            .operations
            .iter()
            .filter_map(|op| match *op {
                Op::Attention {
                    relational_bias, ..
                } => Some(relational_bias),
                _ => None,
            })
            .collect();
        let world_flags: Vec<bool> = world
            .operations
            .iter()
            .filter_map(|op| match *op {
                Op::Attention {
                    relational_bias, ..
                } => Some(relational_bias),
                _ => None,
            })
            .collect();

        assert!(!enc_flags.is_empty());
        assert!(enc_flags.iter().all(|&b| !b));
        assert_eq!(dec_flags, vec![true; DEPTHS]);
        let mut expected_world = enc_flags;
        expected_world.extend(dec_flags);
        assert_eq!(world_flags, expected_world);
    }

    #[test]
    fn gated_episode_memory_compiles_validates_and_preserves_legacy_program_id() {
        let encoding = GridEncoding::SharedCellHead;
        let width = encoding.width();
        let legacy_opts = GridGraphOptions {
            episode_state_slots: 4,
            spatial_episode_state: true,
            ..Default::default()
        };
        let legacy = definitions_with_options(1, encoding, None, &[], &[], legacy_opts).unwrap();
        let legacy_json = serde_json::to_string(legacy.numerical(WORLD).unwrap()).unwrap();
        assert!(!legacy_json.contains("softmax_cols"));
        assert!(!legacy_json.contains("sigmoid"));

        // Reject gated_episode_memory without spatial_episode_state or slots.
        for bad in [
            GridGraphOptions {
                gated_episode_memory: true,
                episode_state_slots: 0,
                spatial_episode_state: false,
                ..Default::default()
            },
            GridGraphOptions {
                gated_episode_memory: true,
                episode_state_slots: 4,
                spatial_episode_state: false,
                ..Default::default()
            },
        ] {
            assert!(definitions_with_options(1, encoding, None, &[], &[], bad).is_err());
        }

        let gated_opts = GridGraphOptions {
            episode_state_slots: 4,
            spatial_episode_state: true,
            gated_episode_memory: true,
            ..Default::default()
        };
        let gated = definitions_with_options(1, encoding, None, &[], &[], gated_opts).unwrap();
        let dec = gated
            .compile_numerical(REFINE, GRID_TOKENS, 0, None)
            .unwrap();
        let world = gated
            .compile_numerical(WORLD, GRID_TOKENS, 0, None)
            .unwrap();
        gated.compile_numerical(WORLD, 1, 0, Some((0, 1))).unwrap();

        assert_eq!(
            world
                .signature
                .output(GRID_TOKENS, GRID_COLORS)
                .unwrap()
                .columns,
            (DEPTHS + 1) * GRID_READOUT + 4 * width
        );
        assert!(dec
            .operations
            .iter()
            .any(|op| matches!(op, Op::SoftmaxCols { .. })));
        assert!(dec
            .operations
            .iter()
            .any(|op| matches!(op, Op::Sigmoid { .. })));
        assert!(dec
            .parameters
            .iter()
            .any(|p| p.name == EPISODE_SLOT_MIX_WEIGHT && p.shape == vec![4, 4]));
        assert!(dec
            .parameters
            .iter()
            .any(|p| p.name == EPISODE_GATE_BIAS && p.shape == vec![4, width]));
        assert!(dec
            .parameters
            .iter()
            .any(|p| p.name == "grid.episode_dec_in.weight" && p.shape == vec![width, width]));
        assert!(dec
            .parameters
            .iter()
            .any(|p| p.name == "grid.episode_dec_read_route.weight" && p.shape == vec![4, width]));
    }
}
