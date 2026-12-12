//! GPU qualification tests for calibrated `color_loss_scale`, non-zero `EPISODE_IN_WEIGHT`
//! initialization, `Op::Sigmoid` / `Op::SoftmaxCols` VJP accuracy, and `gated_episode_memory`.
//!
//! Marked `#[ignore]` so pure-CPU CI skips them; run explicitly on an NVIDIA GPU host:
//! `cargo test -p xlog-world-model --test gated_episode_memory_gpu -- --ignored --nocapture`

use xlog_core::MemoryBudget;
use xlog_cuda::tensor::{TensorInputs, TensorLoss, GRID_CELLS, GRID_COLORS, GRID_SIDE};
use xlog_cuda::CudaProviderBuilder;
use xlog_ir::tensor::{TensorOperation as Op, TensorParameter, TensorProgram, TensorSignature};
use xlog_world_model::causal_decoder::grid::GridAction;
use xlog_world_model::causal_decoder::grid_world::{
    GridPriorCounts, GridWorldActionInputs, GridWorldCellLoss, GridWorldExample, GridWorldFrame,
    GridWorldPrior, GridWorldReadout,
};
use xlog_world_model::NativeGridWorldModel;

fn make_frame(block_color: u8) -> Box<GridWorldFrame> {
    let mut frame = Box::new([0u8; GRID_CELLS]);
    for y in 28..30 {
        for x in 28..30 {
            frame[y * GRID_SIDE + x] = block_color;
        }
    }
    frame
}

fn phase_probe_examples(
    total_steps: usize,
    quiet_ticks: usize,
) -> (Vec<GridWorldExample>, Vec<bool>, Vec<u8>) {
    let period = quiet_ticks + 1;
    let phase_colors: [u8; 3] = [3, 5, 9];
    let mut history: [Box<GridWorldFrame>; 3] = [make_frame(1), make_frame(1), make_frame(1)];
    let mut phase = 0usize;
    let mut examples = Vec::with_capacity(total_steps);
    let mut is_probe = Vec::with_capacity(total_steps);
    let mut expected_color = Vec::with_capacity(total_steps);
    for t in 0..total_steps {
        let probe = t % period == quiet_ticks;
        let (action_id, next_color) = if probe {
            let color = phase_colors[phase];
            phase = (phase + 1) % phase_colors.len();
            (1usize, color)
        } else {
            (2usize, 1u8)
        };
        let next_frame = make_frame(next_color);
        examples.push(GridWorldExample {
            frames: [history[0].clone(), history[1].clone(), history[2].clone()],
            available_actions: vec![1, 2, 3, 4],
            action: GridAction {
                id: action_id,
                click: None,
            },
            next_frame: next_frame.clone(),
            progress: Some(0.0),
            value_target: None,
            q_target: None,
            role_features: None,
            action_inputs: GridWorldActionInputs::default(),
        });
        is_probe.push(probe);
        expected_color.push(next_color);
        history = [history[1].clone(), history[2].clone(), next_frame];
    }
    (examples, is_probe, expected_color)
}

fn empirical_prior(examples: &[GridWorldExample]) -> GridPriorCounts {
    let mut counts: GridPriorCounts = [[0; GRID_COLORS]; GRID_COLORS];
    for ex in examples {
        for (&before, &after) in ex.frames[2].iter().zip(ex.next_frame.iter()) {
            if (before as usize) < GRID_COLORS && (after as usize) < GRID_COLORS {
                counts[before as usize][after as usize] += 1;
            }
        }
    }
    counts
}

fn block_predicted_color(color_log_probs: &[[f32; GRID_COLORS]]) -> u8 {
    let probe_cells = [
        28 * GRID_SIDE + 28,
        28 * GRID_SIDE + 29,
        29 * GRID_SIDE + 28,
        29 * GRID_SIDE + 29,
    ];
    let mut votes = [0usize; GRID_COLORS];
    for &cell in &probe_cells {
        let mut best_c = 0usize;
        let mut best_lp = f32::NEG_INFINITY;
        for (c, &lp) in color_log_probs[cell].iter().enumerate() {
            if lp > best_lp {
                best_lp = lp;
                best_c = c;
            }
        }
        votes[best_c] += 1;
    }
    votes
        .iter()
        .enumerate()
        .max_by_key(|&(_, count)| count)
        .map(|(c, _)| c as u8)
        .unwrap_or(0)
}

fn eval_probe_accuracy(
    model: &NativeGridWorldModel,
    examples: &[GridWorldExample],
    is_probe: &[bool],
    expected_color: &[u8],
    use_memory: bool,
) -> (f64, f64) {
    let mut state: Option<Vec<u8>> = None;
    let mut correct = 0usize;
    let mut total = 0usize;
    let mut probe_nll_sum = 0.0f64;
    let probe_cells = [
        28 * GRID_SIDE + 28,
        28 * GRID_SIDE + 29,
        29 * GRID_SIDE + 28,
        29 * GRID_SIDE + 29,
    ];
    for ((ex, &probe), &target) in examples.iter().zip(is_probe).zip(expected_color) {
        let pred = model
            .predict_conditioned_batch_with_relational(
                ex.frames.each_ref().map(Box::as_ref),
                &ex.available_actions,
                &[ex.action],
                None,
                None,
                None,
                if use_memory { state.as_deref() } else { None },
                None,
                xlog_world_model::DisabledScope::All,
            )
            .expect("predict");
        let p = &pred[0];
        if use_memory {
            state = p.episode_state.clone();
        }
        if probe {
            total += 1;
            if block_predicted_color(&p.color_log_probs) == target {
                correct += 1;
            }
            let target_lp: f64 = probe_cells
                .iter()
                .map(|&cell| f64::from(p.color_log_probs[cell][target as usize]))
                .sum::<f64>()
                / probe_cells.len() as f64;
            probe_nll_sum += -target_lp;
        }
    }
    (correct as f64 / total as f64, probe_nll_sum / total as f64)
}

#[test]
#[ignore = "requires CUDA GPU"]
fn sigmoid_and_softmax_cols_vjp_matches_finite_differences() {
    let exec = CudaProviderBuilder::new(0, MemoryBudget::with_limit(2 * 1024 * 1024 * 1024))
        .build_tensor_executor()
        .expect("tensor executor");

    // Program: y = Linear(Row_2(Sigmoid(SoftmaxCols(x) * W_scale)), W_head)
    // evaluated through evaluate_vjp_only against central finite differences on input x.
    let rows = 4usize;
    let hidden = 4usize;
    let vocab = 4usize;
    let program = TensorProgram {
        signature: TensorSignature::Observations {
            input_widths: vec![hidden],
            output_rows: 1,
            output_width: vocab,
        },
        parameters: vec![
            TensorParameter {
                name: "w_head".into(),
                shape: vec![vocab, hidden],
                float32: true,
            },
            TensorParameter {
                name: "w_scale".into(),
                shape: vec![rows, hidden],
                float32: true,
            },
        ],
        operations: vec![
            Op::Argument { argument: 0 },
            Op::SoftmaxCols { input: 0 },
            Op::Parameter { weight: 1 },
            Op::Multiply { left: 1, right: 2 },
            Op::Sigmoid { input: 3 },
            Op::Row { input: 4, row: 2 },
            Op::Linear {
                input: 5,
                weight: 0,
            },
        ],
        output: 6,
        vocabulary: vocab,
        max_context: rows,
    };

    let mut w_head_bytes = Vec::with_capacity(vocab * hidden * 4);
    for i in 0..(vocab * hidden) {
        let v = ((i as f32 * 0.73 + 0.4).sin()) * 4.0;
        w_head_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut w_scale_bytes = Vec::with_capacity(rows * hidden * 4);
    for i in 0..(rows * hidden) {
        let v = 2.0 + ((i as f32 * 0.53).cos()) * 1.2;
        w_scale_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut w_head = exec
        .allocate_tensor(xlog_ir::tensor::TensorValueShape {
            rows: vocab,
            columns: hidden,
            float32: true,
        })
        .unwrap();
    exec.write_tensor(&mut w_head, 0, &w_head_bytes).unwrap();
    let mut w_scale = exec
        .allocate_tensor(xlog_ir::tensor::TensorValueShape {
            rows,
            columns: hidden,
            float32: true,
        })
        .unwrap();
    exec.write_tensor(&mut w_scale, 0, &w_scale_bytes).unwrap();
    let params = vec![w_head, w_scale];

    let mut x_host: Vec<f32> = (0..(rows * hidden))
        .map(|i| ((i as f32 * 0.29 - 1.3).sin()) * 1.1)
        .collect();
    let upload_x = |vals: &[f32]| {
        let mut t = exec
            .allocate_tensor(xlog_ir::tensor::TensorValueShape {
                rows,
                columns: hidden,
                float32: true,
            })
            .unwrap();
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        exec.write_tensor(&mut t, 0, &bytes).unwrap();
        t
    };

    let x_tensor = upload_x(&x_host);
    let analytic = exec
        .evaluate_vjp_only(
            &program,
            &params,
            TensorInputs::Observations(&[x_tensor]),
            0,
            None,
            TensorLoss::Token { target: 2 },
            0,
            Some(0),
            None,
            false,
        )
        .expect("vjp");
    let grad = exec
        .read_f32_vec(analytic.input_cotangent.as_ref().expect("input grad"))
        .unwrap();

    let eval_token_nll_f64 = |vals: &[f32]| -> f64 {
        let (out, _) = exec
            .execute_inputs(
                &program,
                &params,
                TensorInputs::Observations(&[upload_x(vals)]),
                0,
                None,
                None,
            )
            .unwrap();
        let logits = exec.read_f32_vec(&out).unwrap();
        let max_l = logits
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
        let sum_exp: f64 = logits.iter().map(|&l| (f64::from(l) - max_l).exp()).sum();
        max_l - f64::from(logits[2]) + sum_exp.ln()
    };
    let forward_nll = eval_token_nll_f64(&x_host);
    assert!(
        (f64::from(analytic.loss) - forward_nll).abs() < 1.0e-5,
        "forward/VJP loss mismatch: {} vs {forward_nll}",
        analytic.loss
    );

    let w_head_f64: Vec<f64> = (0..(vocab * hidden))
        .map(|i| f64::from(((i as f32 * 0.73 + 0.4).sin()) * 4.0))
        .collect();
    let w_scale_f64: Vec<f64> = (0..(rows * hidden))
        .map(|i| f64::from(2.0 + ((i as f32 * 0.53).cos()) * 1.2))
        .collect();
    let cpu_nll_f64 = |x: &[f64]| -> f64 {
        let mut sm = vec![0.0f64; rows * hidden];
        for col in 0..hidden {
            let max_v = (0..rows)
                .map(|r| x[r * hidden + col])
                .fold(f64::NEG_INFINITY, f64::max);
            let denom: f64 = (0..rows).map(|r| (x[r * hidden + col] - max_v).exp()).sum();
            for r in 0..rows {
                sm[r * hidden + col] = (x[r * hidden + col] - max_v).exp() / denom;
            }
        }
        let mut sig_row = [0.0f64; 4];
        for col in 0..hidden {
            let z = sm[2 * hidden + col] * w_scale_f64[2 * hidden + col];
            sig_row[col] = 1.0 / (1.0 + (-z).exp());
        }
        let mut logits = [0.0f64; 4];
        for v in 0..vocab {
            logits[v] = (0..hidden)
                .map(|c| sig_row[c] * w_head_f64[v * hidden + c])
                .sum();
        }
        let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = logits.iter().map(|&l| (l - max_l).exp()).sum();
        max_l - logits[2] + sum_exp.ln()
    };

    let mut x_f64: Vec<f64> = x_host.iter().map(|&v| f64::from(v)).collect();
    let eps_f64 = 1.0e-6f64;
    let mut max_rel_err_f64 = 0.0f64;
    for i in 0..x_f64.len() {
        let orig = x_f64[i];
        x_f64[i] = orig + eps_f64;
        let plus = cpu_nll_f64(&x_f64);
        x_f64[i] = orig - eps_f64;
        let minus = cpu_nll_f64(&x_f64);
        x_f64[i] = orig;
        let fd = (plus - minus) / (2.0 * eps_f64);
        let g = f64::from(grad[i]);
        let denom = fd.abs().max(g.abs()).max(1.0e-6);
        max_rel_err_f64 = max_rel_err_f64.max((fd - g).abs() / denom);
    }

    let eps = 5.0e-3f32;
    let max_g = grad
        .iter()
        .map(|v| f64::from(v.abs()))
        .fold(1.0e-4f64, f64::max);
    let mut max_gpu_fd_err = 0.0f64;
    for i in 0..x_host.len() {
        let orig = x_host[i];
        x_host[i] = orig + eps;
        let plus = eval_token_nll_f64(&x_host);
        x_host[i] = orig - eps;
        let minus = eval_token_nll_f64(&x_host);
        x_host[i] = orig;
        let fd = (plus - minus) / (2.0 * f64::from(eps));
        let g = f64::from(grad[i]);
        max_gpu_fd_err = max_gpu_fd_err.max((fd - g).abs() / max_g);
    }
    println!(
        "sigmoid_and_softmax_cols max_rel_err_f64 = {max_rel_err_f64:.6e}, max_gpu_fd_err = {max_gpu_fd_err:.6e}"
    );
    assert!(
        max_rel_err_f64 < 1.0e-5 && max_gpu_fd_err < 1.0e-3,
        "expected f64 rel err < 1e-5 and GPU FD err < 1e-3, got ({max_rel_err_f64}, {max_gpu_fd_err})"
    );
}

#[test]
#[ignore = "requires CUDA GPU"]
fn color_loss_scale_is_bayes_calibrated_and_gated_memory_solves_hidden_phase_tasks() {
    // 1. Stationary calibration check for color_loss_scale = 64.0 on stochastic 75%/25% colour target.
    let frame_a = make_frame(1);
    let next_c3 = make_frame(3);
    let next_c5 = make_frame(5);
    let mut cal_examples = Vec::new();
    for i in 0..4 {
        cal_examples.push(GridWorldExample {
            frames: [frame_a.clone(), frame_a.clone(), frame_a.clone()],
            available_actions: vec![1, 2],
            action: GridAction { id: 1, click: None },
            next_frame: if i < 3 {
                next_c3.clone()
            } else {
                next_c5.clone()
            },
            progress: None,
            value_target: None,
            q_target: None,
            role_features: None,
            action_inputs: GridWorldActionInputs::default(),
        });
    }
    let cal_prior = empirical_prior(&cal_examples);
    let mut cal_model = NativeGridWorldModel::create_with_local_supervision(
        0,
        4 * 1024 * 1024 * 1024,
        17,
        1,
        GridWorldPrior {
            counts: Some(cal_prior),
            symmetric: false,
        },
        GridWorldReadout {
            local_residual: true,
            neighbor_copy: true,
            shared_cell_head: true,
            zero_init_residual_head: true,
            ..GridWorldReadout::from(true)
        },
        true,
    )
    .expect("cal model");

    for _ in 0..40 {
        cal_model
            .fit_batch_with_scope(
                &cal_examples,
                3.0e-3,
                GridWorldCellLoss {
                    changed_weight: None,
                    change_loss_scale: 1.0,
                    color_loss_scale: 64.0,
                    value_loss_scale: 1.0,
                },
                0.0,
                false,
            )
            .expect("cal fit");
    }
    let cal_pred = cal_model
        .predict_conditioned_batch_with_relational(
            cal_examples[0].frames.each_ref().map(Box::as_ref),
            &[1, 2],
            &[GridAction { id: 1, click: None }],
            None,
            None,
            None,
            None,
            None,
            xlog_world_model::DisabledScope::All,
        )
        .expect("cal predict");
    let probe_cell = 28 * GRID_SIDE + 28;
    let p_change = cal_pred[0].p_changed[probe_cell];
    let p_c3 = cal_pred[0].color_log_probs[probe_cell][3].exp() / p_change.max(1e-6);
    let p_c5 = cal_pred[0].color_log_probs[probe_cell][5].exp() / p_change.max(1e-6);
    let mae = ((p_c3 - 0.75).abs() + (p_c5 - 0.25).abs()) * 0.5;
    println!("color_loss_scale=64 calibration: p_change={p_change:.4}, p_c3={p_c3:.4}, p_c5={p_c5:.4}, mae={mae:.4}");
    assert!(mae < 0.02, "expected calibration MAE < 0.02, got {mae}");

    // 2. Hidden-phase cyclic counter benchmarks: 3 quiet ticks and 6 quiet ticks between probes.
    for (label, seed, quiet_ticks, total_steps, fit_steps, chunk_len, epochs) in [
        (
            "3-quiet-tick",
            104823u64,
            3usize,
            72usize,
            48usize,
            12usize,
            100usize,
        ),
        (
            "6-quiet-tick",
            104828u64,
            6usize,
            126usize,
            84usize,
            7usize,
            60usize,
        ),
    ] {
        let (examples, is_probe, expected_color) = phase_probe_examples(total_steps, quiet_ticks);
        let fit_examples = &examples[..fit_steps];
        let prior = empirical_prior(fit_examples);
        let mut model = NativeGridWorldModel::create_with_local_supervision(
            0,
            6 * 1024 * 1024 * 1024,
            seed,
            4,
            GridWorldPrior {
                counts: Some(prior),
                symmetric: false,
            },
            GridWorldReadout {
                local_residual: true,
                neighbor_copy: true,
                shared_cell_head: true,
                action_role_width: 4,
                symbolic_attention_modulation: true,
                relational_attention_bias: true,
                zero_init_residual_head: true,
                spatial_rope_2d: true,
                episode_state_slots: 4,
                spatial_episode_state: true,
                gated_episode_memory: true,
                signed_value_head: true,
                ..GridWorldReadout::from(true)
            },
            true,
        )
        .expect("gated episode model");

        let mut last_changed_nll = f64::INFINITY;
        for _epoch in 0..epochs {
            let mut carried: Option<Vec<u8>> = None;
            for chunk in fit_examples.chunks(chunk_len) {
                let init_slice = [carried.as_deref()];
                let out = model
                    .fit_sequence_with_options(
                        &[chunk],
                        2.0e-3,
                        GridWorldCellLoss {
                            changed_weight: None,
                            change_loss_scale: 64.0,
                            color_loss_scale: 64.0,
                            value_loss_scale: 1.0,
                        },
                        0.01,
                        false,
                        Some(&init_slice),
                        true,
                        None,
                    )
                    .expect("fit_sequence");
                if let Some(nll) = out.fit.changed_nll {
                    last_changed_nll = nll;
                }
                carried = out.final_episode_states.into_iter().next().flatten();
            }
        }
        let (fit_acc, fit_nll) = eval_probe_accuracy(
            &model,
            &examples[..fit_steps],
            &is_probe[..fit_steps],
            &expected_color[..fit_steps],
            true,
        );
        // Evaluate full sequence carrying episode state from step 0 through val probes.
        let mut state: Option<Vec<u8>> = None;
        let mut val_correct = 0usize;
        let mut val_total = 0usize;
        for ((idx, ex), (&probe, &target)) in examples
            .iter()
            .enumerate()
            .zip(is_probe.iter().zip(expected_color.iter()))
        {
            let pred = model
                .predict_conditioned_batch_with_relational(
                    ex.frames.each_ref().map(Box::as_ref),
                    &ex.available_actions,
                    &[ex.action],
                    None,
                    None,
                    None,
                    state.as_deref(),
                    None,
                    xlog_world_model::DisabledScope::All,
                )
                .expect("eval predict");
            state = pred[0].episode_state.clone();
            if idx >= fit_steps && probe {
                val_total += 1;
                if block_predicted_color(&pred[0].color_log_probs) == target {
                    val_correct += 1;
                }
            }
        }
        let val_acc = val_correct as f64 / val_total as f64;
        let (nomem_acc, _) = eval_probe_accuracy(
            &model,
            &examples[fit_steps..],
            &is_probe[fit_steps..],
            &expected_color[fit_steps..],
            false,
        );
        println!(
            "[{label}] fit_acc={fit_acc:.4} fit_probe_nll={fit_nll:.4} val_acc={val_acc:.4} nomem_val_acc={nomem_acc:.4} last_changed_nll={last_changed_nll:.4}"
        );
        assert!(
            fit_acc >= 0.95,
            "[{label}] expected fit_acc >= 0.95, got {fit_acc}"
        );
        assert!(
            val_acc >= 0.95,
            "[{label}] expected val_acc >= 0.95, got {val_acc}"
        );
        assert!(
            nomem_acc <= 0.42,
            "[{label}] expected nomem_acc <= 0.42, got {nomem_acc}"
        );
        assert!(
            last_changed_nll < 0.05,
            "[{label}] expected last_changed_nll < 0.05, got {last_changed_nll}"
        );
    }
}
