//! Registry definitions shared by full-transition training and menu inference.

use super::super::grid::append;
use super::encoding::{
    cell_features, invariant_cell_features, neighbor_color_columns, ACTION_MENU_WIDTH,
    CELL_FEATURES, INVARIANT_FEATURES, LOCAL_CLICK_WIDTH, NEIGHBORS, PATCH_CELLS,
};
use super::*;
use xlog_ir::tensor::{TensorOperation as Op, TensorParameter};

pub(super) const ENCODE: &str = "encode_grid_history";
pub(super) const REFINE: &str = "predict_grid_transition";
pub(super) const WORLD: &str = "grid_world";
pub(super) const ACTION_ROLE_WEIGHT: &str = "grid.action_role.weight";
const HEAD: &str = "grid.outcome.weight";
pub(super) const DEPTHS: usize = 4;
const HEAD_DIM: usize = 64;
const LOCAL_WIDTH: usize = 64;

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

/// A physical parameter ID is reused on every invocation of a tied block.
struct Block {
    heads: usize,
    query: usize,
    key: usize,
    value: usize,
    projection: usize,
    expand: usize,
    contract: usize,
}

impl Block {
    fn new(body: &mut TensorProgram, name: &str, width: usize) -> Self {
        let mut matrix =
            |part, rows, columns| weight(body, format!("{name}.{part}.weight"), rows, columns);
        Self {
            heads: width / HEAD_DIM,
            query: matrix("query", width, width),
            key: matrix("key", width, width),
            value: matrix("value", width, width),
            projection: matrix("attention", width, width),
            expand: matrix("expand", 4 * width, width),
            contract: matrix("contract", width, 4 * width),
        }
    }

    fn apply(
        &self,
        body: &mut TensorProgram,
        state: usize,
        condition: Option<(usize, usize)>,
    ) -> usize {
        let normalize = |body: &mut TensorProgram, input| {
            let norm = layer_norm(body, input);
            if let Some((scale_delta, shift)) = condition {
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
        let mut project = |weight| {
            let input = linear(body, norm, weight);
            append(body, Op::Bfloat16 { input })
        };
        let (query, key, value) = (project(self.query), project(self.key), project(self.value));
        let attended = append(
            body,
            Op::Attention {
                query,
                key,
                value,
                bidirectional: true,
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
    definitions_with_insertions(loops, encoding, role_width, &[], &[])
}

pub(super) fn definitions_with_insertions(
    loops: usize,
    encoding: GridEncoding,
    role_width: Option<usize>,
    insertions: &[super::edits::SpatialInsertion],
    extra_parameters: &[TensorParameter],
) -> Result<FunctionRegistry> {
    if !matches!(loops, 1 | DEPTHS) {
        return Err(invalid("grid refinement loops must be one or four"));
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
    let frames = [
        encoding.frame_width(),
        encoding.frame_width(),
        encoding.frame_width(),
        width,
    ];
    let mut encoder = spatial(&frames, width);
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
    for layer in 0..encoding.history_blocks() {
        let block = Block::new(&mut encoder, &format!("grid.encoder.{layer}"), width);
        state = block.apply(&mut encoder, state, None);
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
    let mut decoder = spatial(&decoder_widths, stages * GRID_READOUT);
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
    let blocks: Vec<_> = (0..DEPTHS / loops)
        .map(|layer| Block::new(&mut decoder, &format!("grid.refinement.{layer}"), width))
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
    decoder.parameters.extend_from_slice(extra_parameters);
    let enc_param_len = encoder.parameters.len();
    let mut outputs = Vec::with_capacity(stages);
    if supervised_local {
        outputs.push(prior);
    }
    let mut step_idx = 0usize;
    for block in blocks {
        for _ in 0..loops {
            state = block.apply(&mut decoder, state, condition);
            step_idx += 1;
            if step_idx == DEPTHS && !insertions.is_empty() {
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
            let residual = match &shared_head {
                Some(shared) => shared.residual(&mut decoder, state, head),
                None => linear(&mut decoder, state, head),
            };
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
    decoder.output = append(&mut decoder, Op::ConcatColumns { inputs: outputs });

    let mut widths = frames.to_vec();
    widths.extend([action_width, GRID_READOUT]);
    if shared_cell {
        widths.push(PATCH_CELLS);
    }
    let full_role_input = widths.len();
    widths.extend(role_width);
    let mut full = spatial(&widths, stages * GRID_READOUT);
    full.parameters.extend_from_slice(&encoder.parameters);
    full.parameters.extend_from_slice(&decoder.parameters);
    let encoded = append(
        &mut full,
        Op::Call {
            function: ENCODE.into(),
            arguments: vec![0, 1, 2, 3],
        },
    );
    let mut arguments = encoding.refinement_inputs(&[encoded, 4, 5, 2, 6]).to_vec();
    if role_width.is_some() {
        arguments.push(full_role_input);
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
