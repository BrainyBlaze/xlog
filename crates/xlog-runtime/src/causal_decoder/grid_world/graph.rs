//! Registry definitions shared by full-transition training and menu inference.

use super::super::grid::append;
use super::encoding::{cell_features, PATCH_CELLS};
use super::*;
use xlog_ir::tensor::{TensorOperation as Op, TensorParameter};

pub(super) const ENCODE: &str = "encode_grid_history";
pub(super) const REFINE: &str = "predict_grid_transition";
pub(super) const WORLD: &str = "grid_world";
pub(super) const HEAD: &str = "grid.outcome.weight";
pub(super) const DEPTHS: usize = 4;
const HEAD_DIM: usize = 64;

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
            let norm = append(
                body,
                Op::LayerNorm {
                    input,
                    epsilon: 1.0e-5,
                },
            );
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

pub(super) fn definitions(loops: usize, encoding: GridEncoding) -> Result<FunctionRegistry> {
    if !matches!(loops, 1 | DEPTHS) {
        return Err(invalid("grid refinement loops must be one or four"));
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
        GridEncoding::CellNeighborhoods => "grid.cell.weight",
    };
    let projection = weight(&mut encoder, name.into(), outputs, inputs);
    let recurrent = weight(&mut encoder, "grid.history.weight".into(), width, width);
    let project_frame = |body: &mut TensorProgram, frame| match encoding {
        GridEncoding::PackedCells => linear(body, frame, projection),
        GridEncoding::CellNeighborhoods => {
            let cells = (0..PATCH_CELLS)
                .map(|sub| {
                    let input = append(
                        body,
                        Op::GatherColumns {
                            input: frame,
                            indices: cell_features(sub),
                        },
                    );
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

    let mut decoder = spatial(&[width, action_width, GRID_READOUT], DEPTHS * GRID_READOUT);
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
    let head = weight(&mut decoder, HEAD.into(), GRID_READOUT, width);
    let mut outputs = Vec::with_capacity(DEPTHS);
    for layer in 0..DEPTHS / loops {
        let block = Block::new(&mut decoder, &format!("grid.refinement.{layer}"), width);
        for _ in 0..loops {
            state = block.apply(&mut decoder, state, condition);
            let residual = linear(&mut decoder, state, head);
            let calibrated = add(&mut decoder, residual, 2);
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
    let mut full = spatial(&widths, DEPTHS * GRID_READOUT);
    full.parameters.extend_from_slice(&encoder.parameters);
    full.parameters.extend_from_slice(&decoder.parameters);
    let encoded = append(
        &mut full,
        Op::Call {
            function: ENCODE.into(),
            arguments: vec![0, 1, 2, 3],
        },
    );
    full.output = append(
        &mut full,
        Op::Call {
            function: REFINE.into(),
            arguments: vec![encoded, 4, 5],
        },
    );
    let mut functions = FunctionRegistry::new();
    register(&mut functions, ENCODE, encoder)?;
    register(&mut functions, REFINE, decoder)?;
    register(&mut functions, WORLD, full)?;
    Ok(functions)
}
