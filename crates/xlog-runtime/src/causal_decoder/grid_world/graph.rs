//! Registry definitions shared by full-transition training and menu inference.

use super::super::grid::append;
use super::*;
use xlog_ir::tensor::{TensorOperation as Op, TensorParameter};

pub(super) const ENCODE: &str = "encode_grid_history";
pub(super) const REFINE: &str = "predict_grid_transition";
pub(super) const WORLD: &str = "grid_world";
pub(super) const HEAD: &str = "grid.outcome.weight";
pub(super) const WIDTH: usize = 512;
pub(super) const DEPTHS: usize = 4;
pub(super) const PATCH_FEATURES: usize = 4 * (GRID_COLORS + 1);
const HEADS: usize = 8;
const FEED_FORWARD: usize = 4 * WIDTH;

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
    query: usize,
    key: usize,
    value: usize,
    projection: usize,
    expand: usize,
    contract: usize,
}

impl Block {
    fn new(body: &mut TensorProgram, name: &str) -> Self {
        let mut matrix =
            |part, rows, columns| weight(body, format!("{name}.{part}.weight"), rows, columns);
        Self {
            query: matrix("query", WIDTH, WIDTH),
            key: matrix("key", WIDTH, WIDTH),
            value: matrix("value", WIDTH, WIDTH),
            projection: matrix("attention", WIDTH, WIDTH),
            expand: matrix("expand", FEED_FORWARD, WIDTH),
            contract: matrix("contract", WIDTH, FEED_FORWARD),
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
                heads: HEADS,
                kv_heads: HEADS,
                head_dim: WIDTH / HEADS,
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

pub(super) fn definitions(loops: usize) -> Result<FunctionRegistry> {
    if !matches!(loops, 1 | DEPTHS) {
        return Err(invalid("grid refinement loops must be one or four"));
    }
    let frames = [PATCH_FEATURES, PATCH_FEATURES, PATCH_FEATURES, WIDTH];
    let mut encoder = spatial(&frames, WIDTH);
    let patch = weight(
        &mut encoder,
        "grid.patch.weight".into(),
        WIDTH,
        PATCH_FEATURES,
    );
    let recurrent = weight(&mut encoder, "grid.history.weight".into(), WIDTH, WIDTH);
    let first = linear(&mut encoder, 0, patch);
    let mut state = append(&mut encoder, Op::Tanh { input: first });
    for frame in 1..3 {
        let previous = linear(&mut encoder, state, recurrent);
        let current = linear(&mut encoder, frame, patch);
        let joined = add(&mut encoder, previous, current);
        state = append(&mut encoder, Op::Tanh { input: joined });
    }
    state = add(&mut encoder, state, 3);
    for layer in 0..6 {
        let block = Block::new(&mut encoder, &format!("grid.encoder.{layer}"));
        state = block.apply(&mut encoder, state, None);
    }
    encoder.output = state;

    let mut decoder = spatial(&[WIDTH, ACTION_WIDTH, GRID_READOUT], DEPTHS * GRID_READOUT);
    let action = weight(
        &mut decoder,
        "grid.action.weight".into(),
        WIDTH,
        ACTION_WIDTH,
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
            WIDTH,
            WIDTH,
        );
        let row = linear(&mut decoder, cls, matrix);
        append(&mut decoder, Op::Broadcast { input: row })
    };
    let condition = Some((modulation("scale"), modulation("shift")));
    let head = weight(&mut decoder, HEAD.into(), GRID_READOUT, WIDTH);
    let mut outputs = Vec::with_capacity(DEPTHS);
    for layer in 0..DEPTHS / loops {
        let block = Block::new(&mut decoder, &format!("grid.refinement.{layer}"));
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
    widths.extend([ACTION_WIDTH, GRID_READOUT]);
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
