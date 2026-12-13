# World models & direct sessions API

Complete Python API reference for NativeCausalModel (Qwen3 & Sparse MoE Qwen4), NativeGridWorldModel, NativeAcquisitionMask, and DirectSemanticSession.

This page is the technical API reference for XLOG's `world-model` and `semantic-policy` Python surfaces in `pyxlog`. For conceptual guidance and quickstart examples, see [Native GPU world models](/neural/world-models). For core Datalog, probabilistic, epistemic, MaxSAT, and ILP APIs, see [Python API (pyxlog)](/reference/python).

## NativeCausalModel (`world-model` feature)

`NativeCausalModel` imports local SafeTensors checkpoints for dense **Qwen3** (`model_type="qwen3"`) or hybrid **Sparse MoE Qwen4** (`model_type="qwen4_moe"` or `"qwen4_moe_text"`, with optional `"qwen4_moe_vision"` vision tower) and runs them through XLOG's CUDA provider (`tensor.cu`, `qwen4_moe.cu`, cuBLAS).

### Loading and inspection

```python
model = pyxlog.NativeCausalModel.from_checkpoint(
    checkpoint_directory,
    device=0,
    memory_budget_bytes=16 * 1024**3,
    max_context=2048,
    ple_storage="host_pinned",  # Qwen4 MoE only: "host_pinned" (default) or "device"
)
```

- Directory must contain `config.json` and either `model.safetensors` or `model.safetensors.index.json` with named shards; unsupported architectures fail closed.
- Read-only properties: `model_type`, `checkpoint_identity` (SHA-256 of imported config and canonical parameter bytes), `max_context`, `vocabulary_size`, `has_vision`, `image_token_id`, `function_definitions`, `adaptation_manifest` (`xlog.native-adaptation.v1`), and `optimizer_steps`.
- Import registers `model::forward` in XLOG's shared `FunctionRegistry` as a `FuncDef` with a numerical body.

### Forward pass, KV cache, and multimodal vision

```python
cache = model.new_cache(max_seq_len=None)  # Qwen4 MoE incremental NativeCausalCache
logits = model.forward(
    token_ids,
    prediction_position=len(token_ids) - 1,
    include_acquired=True,
    disabled_definition=None,
    history_span=None,          # required when acquired insertions are active
    cache=cache,                # optional NativeCausalCache
    pixel_values=None,          # optional BF16/FP32 CUDA DLPack or host buffer
    grid_thw=None,              # optional [(t, h, w), ...] for vision inputs
    image_token_spans=None,     # optional [(start, end), ...] token spans
)
```

- **Caching (`NativeCausalCache`):** Stores `(layer_idx, loop_pass)`-indexed full-attention KV caches and Gated DeltaNet recurrent/convolution states on GPU; exposes `seq_len`, `max_seq_len`, `populated_slots`, and `rope_delta`. Single-token decode dispatches zero-sync GPU-resident Sparse MoE kernels (`qwen4_moe_decode_*_bf16`) with load-time fused projections.
- **Vision (Qwen4 MoE):** Runs the 27-layer BF16 ViT encoder (bilinear `pos_embed` interpolation, 2D axial RoPE, bidirectional attention, `PatchMerger`) and 3D M-RoPE when `pixel_values`, `grid_thw`, and `image_token_spans` are passed.
- **Interventions:** `include_acquired=False` runs the base `model::forward` prefix without acquired residuals; `disabled_definition=name` replaces calls to `name` with FP32 zeros of its declared shape and counts them in `logits.disabled_calls` (cannot be combined with `include_acquired=False`).
- **Precision:** Matrix products accumulate in FP32 and return BF16; normalization and softmax reduce in FP32; final logits export as FP32 `(1, vocabulary_size)`. Non-finite logits fail closed.

### Reading logits, hidden states, and token selection

`NativeLogits` exposes `entrypoint`, `disabled_definition`, `disabled_calls`, zero-copy legacy `__dlpack__`, and `last_hidden_state` (optional `NativeHiddenState` carrying `[1, hidden_size]` FP32 post-norm hidden state with `shape`, `hidden_size`, `read()`, and CUDA `__dlpack__`).

- `logits.read(token_ids)` — returns Python floats in requested order (`host-io` required; tracked DtoH transfer).
- `logits.select_greedy(allowed_mask=None, compute_digest=True)` — reduces the vocabulary row on CUDA, returning `{raw_argmax, raw_score, selected, selected_score, logits_sha256}`. Ties break by smallest token ID; non-finite logits anywhere in the row fail closed via a fused device non-finite flag. Pass `compute_digest=False` in tight decode loops to skip full-vocabulary DtoH copying (`logits_sha256` becomes `None`).
- `logits.select_categorical(allowed_mask=None, *, seed, sequence, position, compute_digest=True)` — temperature-1 Gumbel-max categorical draw on CUDA using Philox4x32-10 (`seed`/`sequence` `u64`, `position` `u32`). Shares the same bitset mask (`ceil(vocab/8)` bytes, trailing pad bits zero), non-finite guard, and `compute_digest` behavior.

### Top-block fine-tuning and snapshots

```python
candidate = model.fork_trainable(down_projection_layer=17)
mean_loss, grad_norm, step = candidate.fit_binary(
    training_prefixes,
    prediction_positions=training_positions,
    outcomes=observed_bits,
    negative_token_id=15,
    positive_token_id=16,
)
mean_loss, grad_norm, step = candidate.fit_tokens(
    training_prefixes,
    prediction_positions=training_positions,
    target_ids=target_token_ids,
    train_acquired=False,
)
```

- Frozen layers share device allocations; the candidate owns FP32 master weights and clipped AdamW moments (`betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=0`, global grad-norm clip `1.0`, `lr=1e-5` for down-projection, `lr=1e-3` for acquired constants/projection). Reverse pass runs in FP32 with TF32 disabled.
- `fit_binary` raises `pyxlog.NativeFunctionResultNonFiniteError` (a `RuntimeError` subclass) before committing if a causal function produces non-finite FP32 values, leaving parameters and optimizer state unchanged.
- On Qwen4 MoE, `fork_trainable(num_hidden_layers - 1)` tunes `layers.{L-1}.mlp.shared_expert.down_proj.weight` with zero router drift via FP32 VJP kernels in `qwen4_moe.cu`.
- **Snapshots (`save_snapshot` / `from_snapshot`):**
  ```python
  digest = candidate.save_snapshot(snapshot_path, application_state=payload_bytes)
  restored, state = pyxlog.NativeCausalModel.from_snapshot(
      snapshot_path,
      snapshot_identity=digest,
      device=0,
      memory_budget_bytes=32 * 1024**3,
      base_checkpoint_dir=checkpoint_directory,  # required for Qwen4 MoE delta snapshots
  )
  ```
  Writes atomically to a new SafeTensors file (`xlog.native-causal-snapshot.v3` for full Qwen3 snapshots, `xlog.qwen4_moe.delta_snapshot.v1` for compact Qwen4 MoE deltas) and verifies the exact 64-hex SHA-256 identity on restore.

### Acquired causal functions & `NativeAcquisitionMask`

`model.fork_acquired(definition_json, parameter_values, insertion_layer=17, train_down_projection=True, source_encoding="funcdef-json-v1", require_output_dependencies=False)` inserts model-authored numerical `FuncDef` blocks into the causal stream (up to 64 operations and 65,536 new FP32 scalars across definitions, bounded by the wheel's bundled JSON Schema resource `pyxlog/acquired_funcdef_wire_v1.schema.json`, `$id: https://xlog.md/schemas/acquired-funcdef-wire/v1`). Active insertions require `history_span=(start, end)` on `forward` and `history_spans` on `fit_*`.

For constrained-decoding acquisition policies, `model.acquisition_language(insertion_layer=17, language_version=..., raw_token_ids=...)` produces a contextual language packet, and `NativeAcquisitionMask(language_json, token_bytes)` intersects a grammar mask on each decoding step:

- `mask.filter(prefix_bytes, allowed_mask, remaining_tokens=...)` — filters candidate token bitsets in ascending token ID order under cumulative scalar, operation, source-byte (1 MiB), shape, causal, and dependency bounds.
- `mask.filter_with_rejections(prefix_bytes, allowed_mask, remaining_tokens=...)` — (v40+) returns `(mask_bytes, rejection_json_or_none)` capturing up to 4 candidate rejection samples (`token_id`, `phase`, `error`, `error_truncated`) when the intersection is empty.
- `mask.completion_state(prefix_bytes)` — (v4–v49) returns a 7-field JSON snapshot (`version`, `definition_index`, `required_output`, `last_value`, `compatible_outputs`, `unread_constants`, `entry_completed`).
- `mask.decode_definition(source_bytes)` — elaborates compact row/expression encodings back to canonical `FuncDef` JSON for deterministic initialization and `fork_acquired(..., source_encoding=...)`.

| Language versions | Source encoding | Contract milestone |
|---|---|---|
| `v1`–`v6` | `funcdef-json-v1` | Canonical JSON `FuncDef`; raw alphabet (`v2`), operand prerequisites (`v3`), callee-first typed shape checks at lengths 1 and `max_context` (`v4`), explicit output slot (`v5`), zero-slot feasibility (`v6`). |
| `v7`–`v18` | `numerical-rows-v1` .. `v4` | Compact array operation rows (`v7`), `helpers`/`entry` split (`v8`–`v9`), descriptive `intent` string (`v10`), output-reaching dependency & frontier bounds (`v11`–`v13`), memoized typed completion (`v14`), entry physical-alias obligations (`v15`–`v16`), prefix `operation_count` domain (`v17`), structured arithmetic `Gather` descriptors (`v18`). |
| `v19`–`v24` | `numerical-rows-v5` .. `v7` | Positional/retained symbol namespaces (`v19`–`v20`), `ordered-structural-subsequence-v1` remaining-token bounds (`v21`), implicit last-row output & alias shorthand (`v22`–`v23`), named `{weights, ops}` bodies (`v24`). |
| `v25`–`v43` | `numerical-expressions-v1` .. `v6` | Postorder expression trees `{weights, return}` (`v25`–`v29`), explicit closed-node integer references (`v30`), value-aware `Zero`/`Argument` identity & `{−0,+0,NaN}` proofs (`v31`–`v34`), `possible-finite-nonzero-v1` entry contract (`v35`), explicit `operation_count` & `Linear` matrix domains (`v36`–`v39`), `filter_with_rejections` capture (`v40`+). |
| `v44`–`v49` | `numerical-rows-v8` .. `v13` | Flat named `{weights, ops}` rows with `context3`/`dependency-v3` and `possible-finite-nonzero-v1` (`v44`), `ordered-structural-subsequence-v6` (`v45`), `matmul` op + `canonical_schema_sha256` (`v46`), implicit formal argument prelude (`v47`), implicit parameter value prelude (`v48`), and compact 32-node budget (`v49`). |

Historical packets and encodings retain their literal replay semantics without migration.

### Causal grid forks (`fork_grid*`)

`NativeCausalModel` also supports adapting a causal checkpoint onto 64×64 colour grids via `fork_grid(seed=..., insertion_layer=17)`, `fork_grid_priors(counts, progress_prior=...)`, `observe_grid(frame, memory=None, turn_start=True)` (returning immutable `NativeGridMemory`), `predict_grid_actions`, `predict_grid_progress`, `fit_grid_batch`, `fork_grid_function_comparison`, and `fork_grid_editor` (`enumerate_edits`, `score_edits`, `apply_edit`, `apply_edit_control`, `fit_edit_preference`). For standalone high-throughput relational grid world models, prefer `NativeGridWorldModel` below.

---

## NativeGridWorldModel (`world-model` feature)

`NativeGridWorldModel` is a native spatial transformer (width 256, 4 attention heads, FFN 1024, 4 history blocks, 4 refinement steps) operating on 3-frame histories of 64×64 colour grids (`4,096` bytes per frame, colours `0..=15`, padding `16`).

### Creation, forking, and persistence

```python
model = pyxlog.NativeGridWorldModel.create(
    device=0,
    seed=seed,
    loops=4,                              # 4 shared refinement blocks (36 tensors) or 1 (54 tensors)
    prior_counts=None,                    # optional 16x16 transition pseudocount table
    symmetric_prior=False,
    local_residual=False,                 # direct 3x3 cell window residual (+4 tensors)
    neighbor_copy=False,                  # equivariant neighbour-copy branch (+10 tensors)
    supervised_local=False,               # supervise local branch alongside refinements
    shared_cell_head=False,               # shared per-cell global readout (256 features/cell)
    action_role_width=0,                  # width of per-action patch role features
    symbolic_attention_modulation=False,  # role-conditioned refinement attention modulation
    relational_attention_bias=False,      # CSR sparse patch-pair attention bias [DEPTHS, heads, R]
    tie_relational_attention_weights=False,
    zero_init_residual_head=False,        # zero-init neural residual around P_sym
    insertion_depth=None,
    spatial_rope_2d=False,                # 2D spatial rotary embeddings
    episode_state_slots=0,                # 0..=8 recurrent episode-state tokens
    spatial_episode_state=False,          # per-patch slot-routed episode read/write
    gated_episode_memory=False,           # attentive write + forget-biased (-2.0) GRU updates
    signed_value_head=False,              # signed V(s) expected_value and Q(s, a) action_q heads
    memory_budget_bytes=8_589_934_592,
)
```

- `fork(reset_optimizer=False)` clones an independent handle on the same device (sharing frozen state, resetting AdamW moments when `reset_optimizer=True`).
- `save(path)` returns the SHA-256 digest of registered definitions, weights, optimizer state, priors, relational rules, language version, and acquisition rules; `NativeGridWorldModel.restore(path, snapshot_identity=digest, device=0, memory_budget_bytes=budget)` verifies the digest fail-closed.
- `parameter_norms()` returns `{param_name: l2_norm}` for every physical tensor on device.

### Prediction and training

- `predict_batch(frames, available_actions, actions, *, role_features=None, prior_log_probs=None, action_role_features=None, enable_role_features=True, scene_facts=None, relational_edges=None, relational_values=None, rule_weights=None, attention_rule_weights=None, episode_state=None, disabled_definition=None, disabled_scope="all")` — encodes the 3-frame history once and returns per-action dicts containing `p_changed[4096]`, `color_log_probs[4096][16]`, `expected_progress`, optional `expected_value` / `action_q` (when `signed_value_head=True`), optional updated `episode_state`, `fired_rule_ids`, `fired_patch_mask[1024]`, `rule_provenance`, `derived_effects`, `derived_hazards`, `derived_subgoals`, `symbolic_prior_applied_cells`, and `disabled_calls`.
- `predict_symbolic_batch(frames, available_actions, actions, *, scene_facts=None, relational_edges=None, relational_values=None, rule_weights=None, disabled_definition=None, return_log_probs=False, collect_provenance=False)` — evaluates GPU Datalog/DRed rules and smooth `P_sym` synthesis across a full action menu in one batched pass without running the neural transformer.
- `fit_batch(examples, *, learning_rate, changed_weight=None, change_loss_scale=1.0, color_loss_scale=1.0, value_loss_scale=1.0, weight_decay=0.01, enable_role_features=True, trainable_only=False, return_relational_grads=False, return_dlpack_grads=False)` — runs one AdamW update over example dicts (`frames`, `available_actions`, `action`, `next_frame`, `progress`, optional `value_target`/`q_target`, optional role/relational fields). `color_loss_scale` (`>= 0.0`, default `1.0`) independently scales conditional 15-way colour cross-entropy on changed cells without shifting logits or reported changed/kept NLL.
- `fit_sequence(chunks, *, learning_rate, initial_episode_states=None, changed_weight=None, change_loss_scale=1.0, color_loss_scale=1.0, value_loss_scale=1.0, weight_decay=0.01, enable_role_features=True, trainable_only=False, return_final_states=False)` — exact checkpointed truncated-BPTT across `1..=32`-step trajectory chunks (`MAX_SEQUENCE_CHUNK_LEN = 32`), supporting detached chunk state handoff.
- `fit_rollout(sequences, *, learning_rate, rollout_horizon=4, scheduled_sampling_prob=1.0, seed=0, initial_episode_states=None, ...)` — multi-step open-loop or scheduled-sampling training directly over the model's predicted frames.
- `attention_kl(frames, available_actions, action, *, fired_patch_mask=None, target_patch_mask=None, role_features=None, prior_log_probs=None, action_role_features=None, baseline_action_role_features=None, scene_facts=None, episode_state=None, disabled_definition=None, disabled_scope="all")` — measures per-layer refinement attention KL divergence (`attn_kl_fired`, `attn_kl_other`, `per_layer_fired`, `per_layer_other`).

### GPU Datalog/DRed relational rules, universal sparse COO priors, and VJP

- `add_relational_definition(rule_id, source, role_slot=None, parent_rule_ids=None, *, kind="role", confidence_bp=8000)` — forks the model and registers a stratified GPU Datalog definition under one of five typed kinds:
  - `"role"` — object-local patch role projection bound to `role_slot` in `0..action_role_width` (supports direct `Role(U)` projection or `obj_patch`).
  - `"predicate"` — reusable helper relation (arity `1..=4`, `role_slot=None`).
  - `"effect"` — universal sparse COO transition rule deriving 3-arity `relational_route(Dst, Src, WeightBp)` (cell-to-cell copy/routing) and/or `relational_value(Dst, Val, WeightBp)` (discrete colour assignment), blended smoothly in log-odds space into `P_sym`.
  - `"hazard"` — action-hazard rule deriving `hazard_flag(Act, RiskBp)`.
  - `"subgoal"` — subgoal-satisfaction rule deriving `subgoal_satisfied(GoalId, ScoreBp)`.
- `set_relational_definition_weight(rule_id, confidence_bp)` updates `confidence_bp` (`0..=10000`) in place.
- `set_relational_definition_active(rule_id, active)` toggles a rule and its transitive `parent_rule_ids` descendants in place via GPU-native Delete-and-Rederive (DRed) without recompiling the neural model.
- `relational_vjp(...)` computes non-mutating exact analytic gradients into rule weights (`dL/dw_r`), per-depth/head CSR attention rule weights (`grad_attention_rule_weights`, `attention_rule_weights_shape`), and sparse edge/value weights (exported as CUDA DLPack tensors when `return_dlpack_grads=True`).
- `disabled_definition` + `disabled_scope` (`"all" | "memory" | "readout"`) ablate either spatial or relational definitions cleanly across `predict`, `predict_batch`, and `attention_kl`.
- **Spatial self-modification & meta-Datalog constraints:** `install_spatial_editor`, `enumerate_spatial_edits`, `apply_spatial_edit`, `apply_spatial_edit_control`, `summarize_history`, `score_spatial_edits`, `fit_spatial_edit_preference`; `revise_language({"kind": "datalog_constraint", "constraint_id": ..., "source": ...})` enforces stratified Datalog admissibility constraints (`reject_edit(1)`) on GPU over canonical candidate AST facts (`NativeGridWorldModel.ast_predicate_hash(name)`); `add_relational_acquisition_rule` / `evaluate_relational_acquisition_rule` / `relational_acquisition_rules` manage versioned Datalog candidate-ranking rules (`A0 -> A' -> A''`).

---

## DirectSemanticSession (`semantic-policy` feature)

When `pyxlog` is built with `--features semantic-policy` (and verified `XLOG_SEMANTIC_POLICY_HEADER` / `XLOG_SEMANTIC_POLICY_SHA256` / `XLOG_SEMANTIC_POLICY_NAMESPACE`), `DirectSemanticSession` provides a two-slab GPU semantic-transition runtime with resident CUDA graph segment capture, standalone FP32 `mode == 0` policy backward, monotonic dual-anchor retention barriers, shared frozen-member descriptors, and multi-generation checkpoint recovery.

### Construction and lifecycle

```python
session = pyxlog.DirectSemanticSession(
    device=0,
    memory_bytes=44 * 1024**3,
    capacities=(16, 256, 512, 512),
    admission_limits=(256, 4096, 4096, 65536),
    predicates=predicates,
    records=records,
    supports=supports,
    program_image=None,
    context_source=None,
    share_provider_from=None,
    frozen_context_from=None,
    frozen_member_index=None,
)
```

| Area | Key methods |
|---|---|
| **Slabs & layout** | `close()`, `stream_ptr()`, `device_ordinal()`, `slab_bytes()`, `active_slab_index()`, `candidate_slab_index()`, `ensure_candidate_slab()`, `slab_dlpack(slab_index)`, `policy_layout()`, `policy_layout_tuple()`, `policy_support_layout_tuple()`, `feedback_schema()`, `feedback_schema_tuple()`, `structural_cost_descriptor()`, `task_content()`, `published_state()` |
| **Rules & interventions** | `observe_cold_task_content(...)`, `set_feedback_intervention(mode, seed=0, counterfactual_features=None, counterfactual_validity=None)`, `encode_rule_insertion(head_pred, head_vars, body0_pred, body0_vars, body1_pred, body1_vars, block_ordinal=0)` |
| **Multi-context & handoff** | `DirectSemanticSession.freeze_model_contexts(sessions)`, `bind_task(...)`, `bind_parent_slab(...)`, `handoff_model_context(target, ...)`, `bind_training_arena(...)`, `materialize_training_arena(...)` |
| **Retention anchor & checkpoints** | `configure_retention_anchor(anchor_lower_bound=None)`, `retention_anchor_state()`, `save_checkpoint(path)`, `DirectSemanticSession.restore_checkpoint(path, ...)` (`DIRECT_CKPT_VERSION = 2` with backward-compatible `v1` restore, Merkle `v3` 6-tuple `model_contract_layout`, refusal reason `10` on cumulative anchor floor violation) |
| **Graph segments & policy backward** | `capture_segment(step_kinds, step_callback, ...)`, `launch_segment(...)`, `observe_segment(segment_id)`, `release_segment(segment_id)`, `bind_step_policy`, `prepare_step_continuation`, `copy_model_bank_to_candidate`, `prepare_forward_stream` / `record_forward_stream`, `prepare_canary_stream` / `record_canary_stream`, `evaluate_update_canaries`, `reduce_group_critic`, `compute_policy_vjp(...)`, `export_segment_proposal_diagnostics(segment_id)`, `clear_retained_policies()`, `stage_standalone_policy_rows(rows)`, `record_standalone_policy_backward(...)`, `observe_standalone_policy_rows()`, `release_standalone_policy_work()`, `pending_output_intents()`, `acknowledge_delivery(...)`, `acknowledge_replay_delivery(...)`, `transition_learning_phase(target_phase, assignments, copy_reset_record=None)` |

Supporting classes exported by `pyxlog._native`:

- **Declarations & custody:** `SemanticProgramImage`, `SemanticWorldDeclaration`, `SemanticWorldOwner`, `SemanticContextSource`, `prepare_material_source`, `SemanticMaterialSource`, `SemanticMaterialBytes`, `SemanticMaterialWriter`, `SemanticMaterialReadWorkspace`, `SemanticLearningPhaseRecipe`, `register_process_resource_observer`, `resource_observer_device_certificate`.
- **Immutable completed-proposal projections:** `SemanticCompletedActionProjection`, `SemanticCompletedMaterial`, `SemanticCompletedActionComponent`, `SemanticCompletedTextAction`, `SemanticCompletedDecodedEdit`, `SemanticCompletedActionLane`, `SemanticCompletedTheoryDelta`, `SemanticCompletedTaskFacts`, `SemanticCompletedLaneOutcome`, `SemanticCompletedTaskGround`, `SemanticCompletedEditSolution`.
