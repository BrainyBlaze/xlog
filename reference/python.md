# Python API (pyxlog)

Reference for the pyxlog Python bindings: deterministic and probabilistic program APIs, DLPack interop, neural-symbolic training, and ILP rule learning.

`pyxlog` lets you compile and run XLOG programs from Python and exchange CUDA
tensors with PyTorch, CuPy, JAX, and TensorFlow through DLPack. Transient inputs
and query-result handoffs share device allocations; persistent relation imports
and stored-relation exports make device-to-device ownership copies so session
state cannot be mutated through an external tensor.

<Note>
Always `import pyxlog`, never `pyxlog._native`. The package has two layers: a native
PyO3 extension (`pyxlog._native`) and a pure-Python wrapper that re-exports it and adds
convenience methods. Some documented methods — including `evaluate_async`,
`evaluate_stream`, `progress_stats`, temporal provenance, and the `nn/4` lineage
helpers — live only on the wrapped classes. Importing from `pyxlog._native` directly
will make those methods appear missing.
</Note>

## Overview

The `pyxlog` Python module provides:

- Deterministic (ordinary, non-probabilistic) Datalog execution via `LogicProgram`, with GPU-native Delete-and-Rederive (DRed) incremental maintenance and fail-closed multi-tenant execution quotas
- Probabilistic and dynamic-weight differentiable semiring inference via `Program` and `SemiringCircuitLayer`, plus conditioned epistemic evaluation with DLPack inputs and exact gradients
- Standalone GPU Boolean SAT and weighted partial MaxSAT solving (`solve_wcnf`, `solve_maxsat`) via `xlog-solve`
- Term embedding registration and lookup via `register_embedding` / `forward_embedding`
- Differentiable inductive logic programming (dILP), bounded exact binary and n-ary induction (`induce_exact`, `induce_exact_nary`), and soft-ILP reverse-mode VJP (`induce_soft_native`, `evaluate_soft_ensemble_vjp`, `fit_soft_rule_ensemble`) via `pyxlog.ilp`
- Native GPU world models (`NativeCausalModel` for dense Qwen3 and Sparse MoE Qwen4 with `NativeCausalCache` / `NativeHiddenState`, plus `NativeGridWorldModel`) and `DirectSemanticSession`
- Reusable diagnostics for downstream applications ("external consumers"):
  learned-rule inventories, audits of the tight GPU inner loop ("hot loop"), and
  grouped transfer metrics
- DLPack GPU tensor exchange, with zero-copy transient inputs and query-result
  handoffs plus owned persistent relation storage
- Optional, experimental Apache Arrow C Device interop (enabled by a build feature)
- Runtime introspection surfaces ("living-world diagnostics"): rule provenance,
  proof traces, incremental relation-change ("delta") debugging, temporal relation
  metadata, native whole-fact relation evidence, and neural hot-loop audits

Convenience outputs that must be read on the host CPU (probabilities, gradients,
confidence intervals) are behind a `host-io` Cargo build feature. Keeping them
optional lets device-result code keep result buffers out of host memory. Individual
routes can still observe bounded status or terminal-summary data; their documented
transfer measurements, not the final tensor's device field alone, establish residency.
For the full map of runtime introspection surfaces, see
[Living-World Diagnostics](/guides/diagnostics).

## Installation

To install a published wheel:

```bash
pip install pyxlog
```

On import, `pyxlog` checks for bundled CUDA kernel artifacts under
`pyxlog/kernels/` and, when present, exports that directory to
`XLOG_CUBIN_DIR` automatically. Any pilot script, probe harness, or artifact
replay that runs outside the packaged wheel layout should set
`XLOG_CUBIN_DIR` explicitly before importing `pyxlog`, for example:

```bash
export XLOG_CUBIN_DIR=/path/to/xlog/crates/pyxlog/python/pyxlog/kernels
python your_probe.py
```

This matters most for cold-start execution on saved inputs: without
`XLOG_CUBIN_DIR`, startup can fail if the active install does not contain
`pyxlog/kernels/`.

For local development or an API present in this checkout but absent from the
selected wheel:

```bash
python scripts/install_pyxlog_for_python.py --python /usr/local/bin/python --user
```

Use the Python executable from the downstream project, not necessarily the
Python from the xlog checkout. The helper stages generated CUDA artifacts,
builds a wheel for that interpreter with `maturin build -i`, installs the wheel
with the same interpreter's `pip`, and verifies that the installed package has
`pyxlog/kernels/`. Generated `.ptx` and `.cubin` files remain build artifacts
and are not tracked in git.

### Build Features

Build features are compile-time flags that turn optional API surfaces on:

- `host-io` *(default)*: enable host-read convenience APIs (e.g. `CompiledProgram.evaluate(...)`, `evaluate_semiring(...)`)
- `world-model` *(default)*: enable `xlog-world-model` bindings (`NativeCausalModel`, `NativeCausalCache`, `NativeHiddenState`, `NativeGridWorldModel`, `NativeGridMemory`, `NativeAcquisitionMask`, `NativeLogits`)
- `extension-module`: build as a Python extension module via `pyo3/extension-module`
- `arrow-device-import`: enable experimental Arrow C Device export/import helpers
- `semantic-policy`: enable `DirectSemanticSession` and supplied numerical-policy kernels (requires `XLOG_SEMANTIC_POLICY_HEADER`, `XLOG_SEMANTIC_POLICY_SHA256`, and `XLOG_SEMANTIC_POLICY_NAMESPACE`)

Example:

```bash
python scripts/install_pyxlog_for_python.py --python /usr/local/bin/python
python scripts/install_pyxlog_for_python.py --python /usr/local/bin/python \
  --features extension-module,host-io,world-model,arrow-device-import
```

### Native whole-frame grid model

`NativeGridWorldModel.create(device=0, seed=seed, loops=4, prior_counts=counts, symmetric_prior=False, local_residual=False, neighbor_copy=False, supervised_local=False, shared_cell_head=False, action_role_width=0, symbolic_attention_modulation=False, relational_attention_bias=False, tie_relational_attention_weights=False, zero_init_residual_head=False, insertion_depth=None, spatial_rope_2d=False, episode_state_slots=0, spatial_episode_state=False, gated_episode_memory=False, signed_value_head=False, memory_budget_bytes=8_589_934_592)`
initializes a native spatial transformer. Each input frame is 4,096 bytes in row-major
order. Supply three frames from oldest to newest, using colour 16 for padding or
missing history. Colours 0 through 15 are observable. The optional `prior_counts`
is a 16-by-16 table of played colour transitions with one pseudocount per entry.
By default the initial distribution uses the row for the observed colour.
Pass `symmetric_prior=True` to pool the diagonal and off-diagonal counts. The
initial probability of change is then the total off-diagonal mass divided by the
total mass. Each alternative colour receives one fifteenth of this probability.
Omitting the table gives every observed cell a copy probability of 0.99 and
distributes the remaining probability equally across the other fifteen colours.

The encoder applies the same learned projection to a 3-by-3 window around every
cell in each frame. Its 163 inputs include nine one-hot colours, eight
neighbour-to-centre equality indicators, a change indicator relative to the
preceding frame and an equality indicator relative to two frames earlier. A
comparison requires both cells to be visible. The window uses padding at the
board edge. Four projected cells form each 2-by-2 patch. The three frames share
the projection and feed a recurrent update followed by global attention.

Pass `local_residual=True` at creation to give each cell a direct path from its
current 3-by-3 window to the change and colour logits. All cells share a
64-unit tanh layer. It combines the 163
window features with the action type, legal menu and four click indicators.
These indicate whether the cell was clicked, whether its patch is within one
or two patches of the click, and whether its colour matches the clicked cell.
The same local correction contributes to all four refinement steps. Its output
weights start at zero, so a newly initialized model predicts the configured
colour prior. The global readout supplies the progress prediction.

Set both `local_residual=True` and `neighbor_copy=True` to use two local
branches, each with two 64-unit tanh layers and learned biases. The direct
branch sees the full window. The neighbour branch uses eight centre-to-neighbour
equality bits, nine padding indicators, two history comparisons, the legal menu,
action type and four click indicators. It produces a change logit and one score
for each of the eight surrounding positions. Each observed neighbour adds its
score to its own colour logit. Padding contributes zero. Permuting the palette
therefore permutes the neighbour branch's colour scores and preserves its change
logit. Both output matrices start at zero.

With both branches enabled, pass `supervised_local=True` to apply the next-frame
loss directly to the fixed colour prior plus both learned corrections. Training
weights this local prediction and the four global refinements equally. The local
stage contributes a fixed zero progress estimate. Only the four refinements learn
progress. Prediction and reported cell NLL use the final refinement.

With local supervision enabled, pass `shared_cell_head=True` to share the
global change and colour readout across the four cells of each patch. Each
refinement reads 256 features per cell. These include the cell's 64 features
from the normalized patch state, the same 64 features scaled by learned local
gates, and 128 features combining the full patch state with the cell's 3-by-3
window and click indicators. All four refinements reuse each cell's local
context and gates. A separate projection of the normalized global action token
predicts progress. Both output projections start at zero.

The local readouts use the clicked-cell flag, the two patch radius indicators,
and membership in the clicked cell's four-connected region of the same colour.
The model follows horizontal and vertical neighbours across the visible board,
then supplies the membership flag only within two patches of the click. The
global action token contains the action, legal menu and clicked colour. The
patch inputs carry relative click geometry and per-cell colour matches across
the board. Saving the model records the readout and its action encoding for
restoration.

The CUDA executor reuses activation, attention and gradient buffers across calls.
The history frames share the device copy of each distinct column-index vector
during prediction and backpropagation. Both kinds of storage count toward
`memory_budget_bytes`. The executor can release idle entries when it needs space.

`predict_batch(frames, available_actions, actions, *, role_features=None, prior_log_probs=None, action_role_features=None, enable_role_features=True)` encodes the history once.
Each action is a dictionary with a legal `id`. Action 6 also requires integer
`x` and `y` coordinates in the observed board. The global action token includes
the clicked colour. Each patch receives its signed horizontal and vertical
offsets from the clicked patch divided by 31, indicators for Chebyshev radii one and
two, inverse distance `1/(1+|dx|+|dy|)` in patch units, and a colour-match flag
for each of its four cells. The clicked cell is marked within its patch. Each
result contains
`p_changed[4096]`, `color_log_probs[4096][16]` and `expected_progress`.
The original colour receives the probability of keeping the cell. The other
colours share its change probability. Padded output positions carry zero change
probability and a uniform colour distribution and are excluded from scoring.
Optional `role_features` supply one vector per 2-by-2 patch, in raster order.
The model adds these values to the first coordinates of its spatial embedding,
up to the model width. Optional per-action `prior_log_probs` override the fixed
colour prior for that action with 4,096 rows of 16 normalized little-endian
float32 log probabilities; `None` falls back to the creation prior. Models
created with positive `action_role_width` add a zero-initialized projection
(`grid.action_role.weight`) from per-action `action_role_features` (1,024 patch
rows of `action_role_width` finite little-endian float32 values) into the
refinement state before global attention. Passing `enable_role_features=False`
substitutes zeros for `action_role_features` during prediction or training for
exact causal ablation.

`fit_batch(examples, learning_rate=rate, changed_weight=None, change_loss_scale=1.0, color_loss_scale=1.0, value_loss_scale=1.0, weight_decay=0.01, enable_role_features=True, trainable_only=False, return_relational_grads=False, return_dlpack_grads=False)`
takes dictionaries containing `frames`, `available_actions`, the played `action`,
`next_frame`, observed nonnegative `progress`, optional `value_target` and `q_target`,
optional `role_features`, optional `prior_log_probs` and `action_role_features`, and
optional `scene_facts` or direct sparse relational inputs (`relational_edges`,
`relational_values`, `rule_weights`, `attention_rule_weights`).
Use `progress=None` when its horizon is censored. Only observed progress targets
contribute to the mean squared-error term. One call makes one AdamW update.
By default the loss averages NLL equally across all cells visible in both frames
of each transition in the minibatch. An explicit `changed_weight` from 0 to 1
weights the changed-cell mean by that fraction and the kept-cell mean by its
complement, renormalizing over the observed groups with positive weight.
Passing `0.5` gives both groups equal weight. `fit` uses the same convention.
With per-cell weighting, a finite positive `change_loss_scale` multiplies the
binary loss on changed cells and adds its natural logarithm to the change logit
for training on every visible cell, while `color_loss_scale` (`>= 0.0`, default `1.0`)
independently scales the conditional 15-way colour cross-entropy term and its backward
gradient on changed cells without shifting logits or reported changed/kept NLL. The
denominator remains the number of visible cells. Predictions and reported changed/kept
NLL use the unshifted logit. An explicit `changed_weight` requires `change_loss_scale=1.0`.
Conditional colour loss is incurred only on changed cells. Training supervises all four refinement
steps, including their progress predictions, and differentiates through all three
history frames. The result is a tuple of total loss, final-depth changed and
kept NLL, the joint gradient norm and the update count. An absent cell group has
NLL `None`. `last_gradient_norms` exposes the mean data gradient by physical
parameter before clipping or weight decay.

Both choices of `loops` use four history blocks and four action-conditioned
refinement steps at width 256 with four attention heads and a feed-forward width
of 1,024. A value of 1 gives four independent refinement blocks with 54
trainable tensors. A value of 4 shares one block at all four steps and uses 36.
The optional local readout adds four tensors (12,672 parameters) in either case,
bringing the totals to 58 and 40, respectively.
The neighbour-copy readout uses 14 local tensors (24,064 parameters), bringing
the totals to 68 and 50. A positive `action_role_width` adds one projection
tensor (`grid.action_role.weight`), bringing the supervised neighbour-copy
totals to 69 and 51.
Use `episode = model.fork()` to continue from the same resident weights, AdamW
moments and step on the same device. Use `model.fork(reset_optimizer=True)` to
keep the weights and start with zero moments and update count. The first update
on that fork returns step 1. Fitting either model publishes new weights and
moments only to that model. `save(path)` returns the SHA-256 digest of the registered definitions,
weights, optimizer state and prior in a new snapshot file. Pass that digest to
`NativeGridWorldModel.restore(path, snapshot_identity=digest, device=0,
memory_budget_bytes=budget)` to continue training or prediction. Snapshots from the original width-512 model restore their six history blocks, packed-cell input
and original prior. Width-256 snapshots restore the global, single-layer local
or neighbour-copy readout selected at creation together with its optimizer state,
choice of local supervision, acquired spatial definitions, language version and
acquisition rules.

`NativeGridWorldModel` supports typed spatial self-modification, language revision,
and versioned acquisition rules through the same `FunctionRegistry` and snapshot path:
- `install_spatial_editor(seed=...)` installs `grid::edit_features`, `grid::edit_score`,
  and the zero-valued initial acquisition rule `grid::initial_rule`.
- `enumerate_spatial_edits(target=None, limit=16, seed=..., shared_seed=False)` samples
  typed `SpatialEdit` dictionaries for new spatial residual definitions (`target=None`),
  extensions of retained definitions (`target=def_name`), or versioned acquisition rules
  (`target=rule_name`) while enforcing the active `language_version`.
- `apply_spatial_edit(edit, seed=...)` inserts an executable `FuncDef` (`feature::...`
  with a zero-initialized residual projection, or `rule::...` with a zero-initialized
  rule delta) on an isolated fork, preserving all predecessors. `apply_spatial_edit_control`
  builds a capacity-matched seeded linear feature control with identical parameter budget.
- `fit_batch(..., trainable_only=True)` updates only the active newly inserted spatial
  definition while keeping base weights and predecessors frozen; `predict_batch(...,
  disabled_definition=name)` replaces every call to `name` (including nested calls inside
  composing definitions) with typed zeros and reports `disabled_calls`.
- `revise_language(constraint)` forks an immutable language version (`L1::...`) with an
  executable usage constraint (`require_state_context_coupling`,
  `require_definition_reference`, or `forbid_uncoupled_state_band`) while keeping older
  programs executable; `check_spatial_edit_admissible(edit)` tests admissibility under the
  active version.
- `summarize_history(frames)`, `score_spatial_edits(summary, edits, rule=...)`, and
  `fit_spatial_edit_preference(summary, left, right, left_loss, right_loss, rule=...)`
  score and train versioned acquisition rules (`A0 -> A1 -> A2`) on GPU.
- **Symbolic attention modulation, 2D RoPE, recurrent episode state, and diagnostics:**
  - `symbolic_attention_modulation=True` and optional `insertion_depth` inject
    action-role-conditioned symbolic modulation into refinement attention at the
    selected depth.
  - `spatial_rope_2d=True` enables 2D spatial rotary positional embeddings
    (`tensor_rotary_2d_bf16` / `tensor_rotary_2d_vjp_f32`) across patch grids.
  - `episode_state_slots` (`0..=8`) adds persistent recurrent episode-state tokens carried
    across steps via `episode_state` bytes in `predict` / `predict_batch`, and trained
    over `1..=32`-step trajectory chunks (`MAX_SEQUENCE_CHUNK_LEN = 32`) using exact
    checkpointed truncated-BPTT via
    `fit_sequence(chunks, *, learning_rate, initial_episode_states=None, changed_weight=None, change_loss_scale=1.0, color_loss_scale=1.0, value_loss_scale=1.0, weight_decay=0.01, enable_role_features=True, trainable_only=False, return_final_states=False)`.
    Passing `initial_episode_states` seeds each chunk with a detached carried state, and
    `return_final_states=True` returns `(metrics, final_episode_states)` for multi-chunk
    long-episode TBPTT without extra forward passes. Setting `spatial_episode_state=True`
    replaces the global row-0 broadcast with per-patch slot-routed cross-projection for
    both encoder reads and decoder updates (`grid.episode_read_route.weight`,
    `grid.episode_write_route.weight`, zero-initialized `grid.episode_in.weight`). Setting
    `gated_episode_memory=True` replaces the unconditional state overwrite with an
    input-conditioned per-slot reset/update gate `h_ep' = (1 - g) * h_ep + g * c`
    (`bias = -2.0` so initial retain weight `1 - g ≈ 0.88`, preserving multi-step
    gradient flow while allowing fast event-driven resets).
  - `signed_value_head=True` adds two zero-initialized signed linear scalar heads
    persisted in SafeTensors snapshots and `program_id`: `expected_value` (`V(s)`,
    `grid.state_value.outcome.weight`, pre-action from encoded state) and `action_q`
    (`Q(s, a)`, `grid.action_q.outcome.weight`, post-refinement with action). Both are
    exposed in `predict` / `predict_batch` without Softplus clipping and supervised via
    optional signed `value_target` and `q_target` using smooth Huber loss scaled by
    `value_loss_scale` in `fit`, `fit_batch`, `fit_sequence`, and `fit_rollout`.
  - `fit_rollout(sequences, *, learning_rate, rollout_horizon=4, scheduled_sampling_prob=1.0, seed=0, initial_episode_states=None, changed_weight=None, change_loss_scale=1.0, value_loss_scale=1.0, weight_decay=0.01, enable_role_features=True, trainable_only=False, return_final_states=False)`
    trains directly on the model's own predicted frames (`argmax(color_log_probs)` with
    padding preserved) across multi-step open-loop or scheduled-sampling horizons while
    carrying `episode_state` and supporting `scene_facts`, `value_target`, and `q_target`.
  - `parameter_norms()` returns `{param_name: l2_norm}` for every physical parameter
    tensor on device.
  - `attention_kl(frames, available_actions, action, *, fired_patch_mask=None, target_patch_mask=None, role_features=None, prior_log_probs=None, action_role_features=None, baseline_action_role_features=None, scene_facts=None, episode_state=None, disabled_definition=None, disabled_scope="all")`
    measures per-layer refinement attention KL divergence between enabled action role
    features (or native GPU Datalog/DRed `scene_facts`) and disabled roles, an explicit
    baseline buffer, or a retracted relational `disabled_definition`, aggregated over
    `target_patch_mask`, `fired_patch_mask`, or the automatically derived relational patch
    mask, returning `attn_kl_fired`, `attn_kl_other`, `per_layer_fired`, and
    `per_layer_other`.
- **Native GPU Datalog/DRed relational definitions, universal sparse COO prior, CSR attention bias VJP, and scoped ablation:**
  - `add_relational_definition(rule_id, source, role_slot=None, parent_rule_ids=None, *, kind="role", confidence_bp=8000)`
    forks the model and registers a validated stratified Datalog definition under one of
    five typed kinds: `"role"` (bound to `role_slot` in `0..action_role_width`),
    `"predicate"` (reusable helper relation with `role_slot=None`), `"effect"`
    (`next_cell`, `clear_cell`, `shift_obj`, `paint_obj`, `swap_cells`, `copy_cell`),
    `"hazard"` (`hazard_action` / `forbid_action`), or `"subgoal"` (`subgoal_bonus`).
    `set_relational_definition_weight(rule_id, confidence_bp)` updates `confidence_bp`
    (`0..=10000`) in place so learned rule credibility blends smoothly in log-odds space
    with the creation colour prior (`zero_init_residual_head=True` starts neural residual
    corrections at zero around `P_sym`).
  - `predict_symbolic_batch(frames, available_actions, actions, *, scene_facts=None, relational_edges=None, relational_values=None, rule_weights=None, disabled_definition=None, return_log_probs=False, collect_provenance=False)`
    evaluates GPU Datalog/DRed and smooth relational prior synthesis across an entire
    candidate action menu in one batched multi-action pass without running the neural
    transformer, returning `symbolic_next_frame`, optional `symbolic_prior_log_probs`,
    `derived_effects`, `derived_hazards`, `derived_subgoals`, `fired_rule_ids`,
    `fired_patch_mask`, `symbolic_prior_applied_cells`, and `symbolic_changed_cells`.
  - Universal sparse COO relational routing (`relational_route(RuleIdx, DstCell, SrcCell, WeightBp)`
    or direct `relational_edges`) and value-anchor rules (`relational_value(RuleIdx, DstCell, ColorOrVal, WeightBp)`
    or direct `relational_values`), optionally paired with `relational_attention_bias=True`
    (`tensor_attention_softmax_coo_bf16` CSR patch-pair attention bias with optional
    `tie_relational_attention_weights=True`), differentiate end-to-end on GPU: call
    `relational_vjp(...)` for non-mutating exact reverse-mode gradients (`dL/dw_r`,
    `dL/dw_{head,r}^{(t)}`, `dL/dedge_val`, `dL/dval_weight`, optionally exported as CUDA
    DLPack tensors via `return_dlpack_grads=True`), or pass `return_relational_grads=True`
    to `fit` / `fit_batch`.
  - `set_relational_definition_active(rule_id, active)` toggles rule activity in place via
    GPU-native Delete-and-Rederive (DRed) without recompiling the neural model, cascading
    inactivation to transitive `parent_rule_ids` descendants and returning DRed telemetry.
  - `relational_definitions` exposes the registered definition dicts (`rule_id`,
    `source`, `role_slot`, `kind`, `confidence_bp`, `parent_rule_ids`, `active`, `digest`).
  - Passing optional `scene_facts` (mapping EDB predicate names such as `obj_patch` to
    row tuples or CUDA DLPack column tensors) to `predict`, `predict_batch`, `attention_kl`,
    `fit`, or per-example dicts in `fit_batch` / `fit_sequence` executes active relational
    definitions on GPU and writes `1.0` strictly into derived `(Obj, Patch)` slots
    `1 + Patch` (keeping CLS row `0` zero, with no global broadcast).
  - Predictions expose `fired_rule_ids`, `fired_patch_mask` (length `1024`),
    `rule_provenance` (`rule_id`, `digest`, `role_slot`, `object_ids`, `proof_count`,
    grounded `proof_traces`), `derived_effects`, `derived_hazards`, `derived_subgoals`,
    `symbolic_prior_applied_cells`, and unified `disabled_calls`.
  - `predict`, `predict_batch`, and `attention_kl` accept `disabled_scope`
    (`"all" | "memory" | "readout"`, default `"all"`) alongside unified
    `disabled_definition` (supporting both spatial and relational definitions) so ablation
    can target both paths, episode-state (`h_ep`) updates only, or current-step readout only.
- **Executable meta-Datalog language constraints and versioned acquisition rules:**
  - `revise_language({"kind": "datalog_constraint", "constraint_id": ..., "source": ...})`
    compiles stratified Datalog constraints deriving `reject_edit(1)` over canonical
    candidate AST EDB facts (`edit_id`, `edit_kind`, `body_atom_count`, `rule_count`,
    `role_slot`, `parent_count`, `uses_pred_hash`, `uses_join_var`, `uses_negation`),
    enforced on GPU during `check_relational_edit_admissible`, `add_relational_definition`,
    `add_relational_acquisition_rule`, `check_spatial_edit_admissible`, and
    `apply_spatial_edit`. `NativeGridWorldModel.ast_predicate_hash(name)` returns the
    deterministic 64-bit hash used in `uses_pred_hash`.
  - `add_relational_acquisition_rule(rule_id, source, parent_rule_ids=None, abstain_margin=0.0)`
    forks the model with an immutable versioned Datalog acquisition rule (`A0 -> A' -> A''`)
    persisted in SafeTensors snapshots and exposed via `relational_acquisition_rules`.
  - `evaluate_relational_acquisition_rule(rule_id, candidate_facts, history_facts=None, *, editor_scores=None, disabled_definition=None)`
    evaluates `"A0"` (built-in zero delta) or a registered rule on GPU with additive ranking
    `editor_score(e) + (rule_bonus_bp - rule_penalty_bp) / 10000`, explicit
    `accept_cand`/`reject_cand`/`abstain`, `abstain_margin`, and unified
    `disabled_definition` ablation (returning `rule_invoked`,
    `invoked_acquisition_rule_id`, `digest`, `selected_candidate_id`, `abstained`,
    `accepted_ids`, `rejected_ids`, `candidate_scores`, `disabled_calls`, and `provenance`).

### Native causal decoder

`NativeCausalModel` imports a local dense Qwen3 or hybrid Sparse MoE Qwen4
(`qwen3_5_moe` / `qwen4_moe` / `Qwen3_5MoeForConditionalGeneration`) checkpoint
and executes its numerical program through XLOG's CUDA provider. The directory
must contain `config.json` and either `model.safetensors` or
`model.safetensors.index.json` with its named shards. Dense Qwen3 checkpoints use
BF16 weights, tied word embeddings, SiLU, full causal grouped-query attention,
and unscaled RoPE (embedding and output projection share the same allocation).
Qwen4 MoE checkpoints use native BF16 hybrid blocks (Gated DeltaNet linear
attention + full causal GQA with 3D M-RoPE + 256-expert top-8 Sparse MoE +
shared expert + optional Per-Layer Embeddings controlled by
`ple_storage="host_pinned" | "device"` and optional multimodal ViT vision tower
exposed via `model.has_vision` and `model.image_token_id`). Other configurations
are rejected fail-closed. The checkpoint headers determine tensor shapes and byte
extents; the index's descriptive `metadata.total_size` is not authoritative.

For incremental Qwen4 MoE generation and multimodal inputs:

- `cache = model.new_cache(max_seq_len=None)` allocates a mutable GPU-resident
  `NativeCausalCache` (`seq_len`, `max_seq_len`, `populated_slots`, `rope_delta`)
  holding full-attention KV caches and Gated DeltaNet recurrent/conv states across
  prefill and single-token decode steps (`model.forward(..., cache=cache)`), using
  zero-host-sync GPU-resident Sparse MoE decode kernels (`qwen4_moe_decode_*_bf16`)
  and fused input projections.
- `model.forward(token_ids, *, prediction_position, cache=None, pixel_values=None, grid_thw=None, image_token_spans=None)`
  runs the native BF16 ViT vision encoder + spatial merger + 3D `(temporal, height, width)`
  M-RoPE when `pixel_values` (BF16/FP32 CUDA DLPack tensor or host buffer),
  `grid_thw`, and `image_token_spans` are supplied.
- `logits.last_hidden_state` returns an optional `NativeHiddenState` (`shape`,
  `hidden_size`, `read()`, and zero-copy CUDA `__dlpack__`) exposing the post-norm
  FP32 hidden vector `[1, hidden_size]` at `prediction_position`.
- `logits.select_greedy(allowed_mask=None, compute_digest=False)` and
  `logits.select_categorical(allowed_mask=None, *, seed, sequence, position, compute_digest=False)`
  skip full-vocabulary DtoH copying and host SHA-256 hashing (`logits_sha256=None`)
  during tight autoregressive decode loops while keeping `compute_digest=True` as
  the default for audited runs.
- `model.fork_trainable(down_projection_layer=...)` supports top-block shared
  `down_proj` fine-tuning (`fit_binary`, `fit_tokens`) on Qwen4 MoE and writes
  compact delta snapshots (`xlog.qwen4_moe.delta_snapshot.v1`) restored via
  `NativeCausalModel.from_snapshot(path, snapshot_identity=..., device=..., memory_budget_bytes=..., base_checkpoint_dir=...)`.

Import registers `model::forward` in XLOG's common `FunctionRegistry` as a
`FuncDef` with a numerical body. Its signature accepts the bounded sequence of
original `u32` token IDs and a prediction position, and returns an FP32
`[1, vocabulary]` tensor. Forward and reverse execution resolve this same
definition; forks retain the immutable registry and shared parameter identities.
Scalar functions continue to use scalar invocation; a tensor-valued definition
cannot be expanded as a scalar arithmetic expression.

```python
import pyxlog

model = pyxlog.NativeCausalModel.from_checkpoint(
    checkpoint_directory,
    device=0,
    memory_budget_bytes=16 * 1024**3,
    max_context=2048,
)
logits = model.forward(token_ids, prediction_position=len(token_ids) - 1)
selected_logits = logits.read(requested_token_ids)
```

`token_ids` contains the original integer vocabulary IDs; XLOG does not
retokenize text or truncate history. `prediction_position` is a zero-based
position within that input. Its output is the next-token vocabulary row at that
position, with shape `(1, model.vocabulary_size)`. Each forward recomputes the
supplied prefix with a causal mask. A position cannot attend to later tokens.
The explicit byte budget covers parameters, intermediate allocations and the
cuBLAS workspace. Execution requires compute capability 8.0 or newer and cuBLAS.

`forward(..., include_acquired=True)` executes the model's active decoder,
including all acquired residuals. Python defaults to `True`; Rust callers supply
`include_acquired` as the fourth argument. Explicit `include_acquired=False`
executes the retained `model::forward` definition with the corresponding prefix
of the current trained tensors. It excludes every acquired residual without
reloading checkpoint weights or changing parameters, optimizer state, update counters, definitions,
snapshots or subsequent training. The same executor, memory budget, original token
IDs and history-span checks apply; an acquired model still requires an explicit
`history_span`. A missing original decoder or a mismatch in its signature,
vocabulary, context limit or parameter prefix raises an exception.

`forward(..., disabled_definition=name)` runs the active decoder and replaces
calls to that numerical definition with FP32 zeros of its declared result shape.
This applies to nested calls and each executed step of a scan. Other definitions
and all trained parameters retain their current values, including parameters
referenced directly by another definition. The name must resolve to a numerical
callee in the registry. Combining this option with `include_acquired=False`
raises an exception.

The returned `NativeLogits` exposes the executed decoder `entrypoint`, the
selected `disabled_definition` and the number of replaced calls in
`disabled_calls`. A registered definition can have zero calls on a given prefix.
Record these fields with the snapshot identity for comparisons. Each forward
call selects its own intervention, including after snapshot restoration.

Matrix products accumulate in FP32 and return BF16. Normalization and softmax
use FP32 reductions, with BF16 operation boundaries. The final BF16 output
projection is converted to FP32 for observation. Invalid token IDs, context
lengths, checkpoint shapes or nonfinite final logits raise an exception. Numerical
agreement and performance must be qualified on the actual checkpoint and GPU;
successful source compilation is not execution evidence.

`NativeLogits.read(ids)` returns Python floats in the requested order, including
repeated IDs. It requires the default `host-io` feature and performs a tracked
device-to-host transfer. `NativeLogits` also implements the legacy DLPack
protocol for the complete native FP32 allocation. Export synchronizes recorded
producer writes and retains the storage; it is valid after the model object is
released. `model.checkpoint_identity` is the SHA256 digest of the configuration
and canonical parameter bytes actually imported, not a substitute for checking
the publisher's file hashes. `model.max_context` and `model.vocabulary_size`
expose the admitted dimensions.

For public colour grids, call `model.fork_grid(seed=seed, insertion_layer=17)`.
The fork shares the checkpoint's causal layers and installs numerical input and
output projections. It splits rectangular grids of up to 64 by 64 cells into
4 by 4 patches. A distinct padding channel bounds each partial patch. The largest
grid requires a context of 258 positions including memory and query.

Each fresh grid query includes a 4 by 4 window from the most recent public
frame. The target is at row 1, column 1 of the window. Positions outside the
frame use the padding channel. The initial colour distribution is uniform and
the expected level gain is 1/32 for every proposed action.

Use `model.fork_grid_priors(counts, progress_prior=mean_gain)` after collecting
fitting data. Supply 16 rows of transition counts indexed by the colour before
the action, with columns indexed by the observed next colour. The fork freezes
the add-one-smoothed distribution for each previous colour. Its output starts
with a zero correction to the log frequencies and fresh output-layer Adam
moments. The progress coordinate uses softplus and starts at the supplied
positive mean, in levels. The sensor, decoder and editor retain their weights.
Both priors and the query encoding survive cold restoration. Earlier snapshots
replay the query encoding and progress head saved in their numerical program.

Call `observe_grid(frame, memory=None, turn_start=True)` for the first frame.
Subsequent turn starts take the previous memory and `executed_action`. Intermediate
frames take the previous memory and `turn_start=False`. Each call returns a new
immutable state. A query for `predict_grid_actions(memory, queries)` supplies
`available_actions`, `action`, `target=(y,x)` and `attention_patch=(patch_y,patch_x)`.
Only action 6 takes `x` and `y` coordinates. Each prediction contains sixteen
natural-log colour probabilities, expected level gain and mean attention probability
at the selected patch in the first attention layer after insertion. The optional
`disabled_definition` applies during observation or readout, including nested calls. `memory.disabled_calls` counts the substitutions through
every frame in that memory's history. Each prediction's `disabled_calls` counts
substitutions in that single query. `memory.sequence_rows` gives the number of
numerical positions per query for accounting.

On a fresh grid, `predict_grid_progress(memory, available_actions, actions)`
returns one `expected_progress` in levels and a `disabled_calls` count per
proposed action. It consumes one causal position per action. The position
contains retained episode state, the available actions, the proposal and its
click coordinates. The joint grid predictor reads its progress correction
from this same position before the board patches and the target-cell window.
The optional `disabled_definition` also applies to an action-only read.

`fit_grid_batch(examples)` takes (memory, query, observed colour, level gain)
tuples for moves actually played. Each term differentiates the current query on
its retained recurrent state. A missing level gain omits that scalar's loss.
When several cells share a move, supply its observed gain only for the primary
prediction. Use `shared_only=True` to fit a parent control on the same common
weights as a candidate while keeping its earlier acquired functions frozen.
With `color_weights`, the loss sums weighted colour NLL and the half-squared
errors for supplied level gains, then divides by total colour weight. For
several cells per move, weights summing to one per move give a mean over moves.
Use `definition_only=True` to train the latest feature's own parameters and
its residual projection. The sensor, shared output, decoder and previous
definitions retain their weights and optimizer state. At another fork of the
same parent, `apply_edit_control(edit, seed=seed)` fits a linear control on
seeded hidden coordinates. Use the same seed as `apply_edit`. The two forks
receive identical initial feature weights and zero residual connections.
Their trainable dimensions match, and either can acquire another definition.
An update produces a new weight version. Replay the public frames to build memory
for that version. Snapshots store the projections, their optimizer and acquired
definitions. A restored process starts a new episode at its first public frame.

To compare an installed feature with a fixed recurrence, call
`acquired, fixed = model.fork_grid_function_comparison(definition_id, seed=seed)`.
Both branches start from the selected grid model. The acquired branch calls the
original feature at its residual insertion. At that same site the fixed branch
computes `h[t] = tanh(Wx x[t] + Wh h[t-1])` on the ordered hidden rows,
starting each sequence from zero. The seed sets the two frozen recurrence
matrices. Both branches reset the selected feature's output projection and its
Adam state to zero. Only this projection can train. Replay the same recorded
frames and moves on each branch, and call `fit_grid_batch` with the same
examples in the same order. Both the actual callee (`comparison_function`) and
the fitted connection survive `save_snapshot` and `from_snapshot`.

A fresh grid fork also registers a numerical editor and its zero-valued
`initial_rule_id`. To install the editor on a saved grid that predates it, use
`fork_grid_editor(seed=seed)`. `enumerate_edits(target=..., limit=..., seed=...)`
names a program, a residual or function output, an operation and its ordered
operands. Coordinates read the actual hidden state or edit description. A
function operand invokes a retained definition with matching argument and result
shapes. A null target creates a new observation feature. A named target extends
that version's output with a learned residual.
Pass `shared_seed=True` to draw the same operations and operands across sites
with the same available choices. Every edit is bound to its own parent program.
On creation, a new acquisition rule adds a zero-initialized projection to its
parent's score. `fit_edit_preference` for the new rule updates this projection
from measured alternatives while preserving the parent's rule and ordinary editor.

On a calibrated grid, edits to an acquisition rule propose a new term that
can change relative edit scores across histories. Products and conditional
selection can couple history with the edit description. A call can carry an
interaction from an existing definition. The editor follows each callee's
returned expression when proposing and applying edits. A term that only adds
a history-dependent offset to every score is excluded. The actual ranking
depends on learned weights and on the histories and edit descriptions supplied.

`score_edits(memory, edits, rule_id=...)` executes the ordinary editor and the
specified rule in one numerical graph. Each row contains their separate scores
and the program, edit and rule identities. The editor reads the current
recurrent state and numerical features of the program site, operator and operand
positions. `apply_edit(edit, seed=...)` returns a fork and the new callable
definition's name. Existing callers retain the names they originally referenced.

`fit_edit_preference(memory, left_edit, right_edit, left_loss=..., right_loss=...,
rule_id=...)` trains on two measured development losses from the same target.
The pairwise logistic loss favors the lower loss and is weighted by the
absolute loss difference. The initial rule trains the ordinary editor.
Selecting a revised rule trains its new readout and preserves the common
ordinary editor. A tie returns `None`. Restoring a snapshot retains both
versions and their optimizer state. The caller selects the rule by name.

For greedy generation, `NativeLogits.select_greedy(allowed_mask=None)` reduces
the actual vocabulary row on CUDA. An optional mask contains exactly
`ceil(vocabulary_size / 8)` bytes: token `i` uses bit `i % 8` of byte `i // 8`.
Unused bits in the last byte must be zero and at least one token must be allowed.
Omitting the mask admits the entire vocabulary. Nonfinite logits anywhere in the
row are errors even when their tokens are masked. Equal scores select the smallest
token ID, including equal positive and negative zeros.

The returned dictionary contains `raw_argmax`, `raw_score`, `selected`,
`selected_score`, and `logits_sha256`. The digest covers the original contiguous
little-endian FP32 row in vocabulary order, before masking. Selection does not
perform another forward, change the model, or consume tokens. The caller owns the
grammar, mask, per-token forward budget, and output provenance. This method requires
`host-io`: it uploads only the supplied bitset and reads a small reduction result
plus the full row for native SHA256 hashing. It creates no Python vocabulary list
or identity-index gather, but it is not a device-resident or ZERO TRANSFER call.

`NativeLogits.select_categorical(allowed_mask=None, *, seed, sequence, position)`
samples from the same allowed vocabulary on CUDA at fixed temperature one. It
uses the same mask and full-row finiteness requirements and returns the same five
dictionary fields. `raw_argmax` remains the unmasked maximum; `selected_score`
is the chosen token's original FP32 logit, never a perturbed score. The full-row
digest and tracked host transfers have the same meaning as for greedy selection.
The greedy method retains its original selection law.

Categorical selection uses Philox4x32-10 with key
`[seed.low32, seed.high32]` and counter
`[token_id, position, sequence.low32, sequence.high32]`. The first two output
words define the unsigned 52-bit integer `b = (u64(r0) << 20) | (r1 >> 12)`.
CUDA computes `u = (f64(b) + 0.5) * 2^-52`, strictly between zero and one, then
selects the greatest
`(f64(logit) - f64(allowed_max)) - log(-log(u))` among allowed tokens, breaking
ties by minimum token ID. Centering on the allowed maximum preserves the noise
when equal original logits have large magnitude. This is a finite-precision
Gumbel-max categorical draw; bitwise equivalence across GPU architectures or
changed model logits is not asserted.

`seed` and `sequence` must fit unsigned 64-bit integers, and `position` must fit
an unsigned 32-bit integer; out-of-range arguments raise rather than wrap.
The caller assigns and retains these addresses, including positions whose masks
contain one token. `position` is the caller's draw index, independently of the
logits' `prediction_position`. There is no hidden device RNG state, extra forward,
temperature option, top-k truncation or top-p truncation. Persist the address
before its associated forward, including failed paid calls, to resume without
reusing draws. Restoring addresses and admissibility does not reconstruct a
selection from a logits digest alone.

`fork_trainable(down_projection_layer=17)` returns an independent candidate with
that zero-based decoder layer's MLP down projection trainable. Frozen parameters
share the original allocations. The candidate owns FP32 master weights and Adam
first/second moments; its BF16 forward view changes only after a complete update.
Forking an already trainable model preserves its optimizer version and selected
layer. Source models, other forks and retained logits keep their original bytes.

```python
candidate = model.fork_trainable(down_projection_layer=17)
mean_loss, gradient_norm, step = candidate.fit_binary(
    training_prefixes,
    prediction_positions=training_positions,
    outcomes=observed_bits,  # Python bool values, one per prefix
    negative_token_id=15,
    positive_token_id=16,
)
updated_logits = candidate.forward(token_ids, prediction_position=len(token_ids) - 1)
```

`fit_binary` minimizes the mean Bernoulli NLL of
`sigmoid(logit[positive_token_id] - logit[negative_token_id])`. `fit_tokens` takes
the same prefixes and `prediction_positions`, with `target_ids` replacing the
binary arguments, and minimizes cross entropy over the entire vocabulary. Both
return pre-update mean loss, the norm of the mean gradient before clipping, and
the completed minibatch-update count on this model lineage (`completed_updates`).
Individual Adam counters are reported separately by `optimizer_steps`. Prefixes are recomputed against the
same pre-update weights; input lists must have equal nonzero length. The caller
owns minibatch selection, replay, attempt limits and the overall compute budget.

`fit_tokens(..., train_acquired=False)` defaults to updating only the permitted
down projection. Explicit `train_acquired=True` selects exactly the candidate's
`adaptation_manifest.adaptation.trainable` IDs: the current acquired constants,
their projection, and down when enabled. Earlier insertions remain frozen. The
full-vocabulary loss, backward path, learning rates and common gradient clipping
are unchanged, and existing Adam moments and counters continue without reset.
Each selected parameter's `optimizer_steps` counter and the lineage's
`completed_updates` advance once after a successful minibatch; other counters stay
unchanged. An empty selected set raises an error. Rust callers supply the explicit
`train_acquired` argument after `history_spans`. This is a per-call choice;
applications must retain and supply it again when resuming token training.

`fit_binary` raises `pyxlog.NativeFunctionResultNonFiniteError`, a subclass of
`RuntimeError`, when the existing native finite check successfully observes
nonfinite FP32 values in a causal function's result. The original message remains
`Kernel error: native numerical execution: numerical execution produced nonfinite FP32 values in function result`.
This happens before an update commits: parameters, optimizer state and completed
update counters stay unchanged. The error identifies the function-result boundary;
it does not identify a function name, coordinate or arithmetic operation that
caused the value. It adds no numerical pass or repair. Allocation, launch, copy,
cleanup and other numerical failures retain their ordinary error types. Other
methods, including `forward` and `fit_tokens`, retain their ordinary error mapping.
The caller owns any rejection, retry and accounting for an attempted update.

Reverse execution follows the forward graph through frozen upper layers, including
causal attention and grouped key/value accumulation. Cotangents and matrix
products in the reverse pass are FP32, with TF32 disabled. BF16 casts and residual
addition use an explicit straight-through surrogate; this is not the mathematical
derivative of quantization. Softmax uses probabilities before their BF16 cast in
its VJP. Token IDs and discrete choices have no derivative.

The down projection uses learning rate `1e-5`; new acquired constants and their
projection use `1e-3`. All selected parameters share one gradient norm and clipping
factor. The update uses AdamW betas `(0.9, 0.999)`, epsilon `1e-8`,
zero weight decay and global gradient norm clipping at one. New moments start at
zero. Each successful update replaces the weight and optimizer version together;
an exception leaves both unchanged. Training uses the same memory budget as
forward, including retained activations, FP32 reverse temporaries and optimizer
state. The executor releases unconsumed intermediate results after their
producing operation. Training retains the inputs to operations on paths from
trainable parameters to the loss, including frozen operands needed for the
derivatives. It also reads loss/norm scalars to the host.
`checkpoint_identity` continues to identify the imported checkpoint, not the
subsequently trained parameter bytes.
The Python `fit_binary` and `fit_tokens` methods require the default `host-io` feature.
`fork_acquired(definition_json, parameter_values, insertion_layer=17,
train_down_projection=True, source_encoding="funcdef-json-v1",
require_output_dependencies=False)` constructs an independent acquired candidate. The default JSON
object has exactly `entrypoint` (a new registry name) and `definitions` (canonical
`FuncDef` records). Each definition includes its actual `params`, `return_type`,
`body: {"Numerical": ...}`, and `is_private`. Numerical bodies carry `signature`,
`parameters`, `operations`, `output`, `vocabulary`, and `max_context`.
`function_definitions` exposes the exact retained registry JSON for subsequent
proposals. Definitions cannot replace old names; calls resolve the original
bodies and parameter identities from that registry.

By default, every new definition must be reachable from the entrypoint, and every new
constant must be read by an operation in a reachable body. A refusal lists the
unreachable definition names and unused constant names in sorted order so a
subsequent proposal can address the actual omissions. It does not select a graph
or replace the constructor's remaining shape and causal checks.

With `require_output_dependencies=True`, the same constructor instead requires
every new definition and physical constant to reach the returned entry value.
The entry value must also possibly depend on raw tokens or current hidden.
This explicit opt-in accompanies acquisition language versions12 and13 below; it is
independent of source encoding. Earlier callers retain the default admission.

The wheel and source distribution include the canonical JSON Schema resource
`pyxlog/acquired_funcdef_wire_v1.schema.json`. On Python 3.9 or later, read its
original bytes with `importlib.resources`:

```python
from hashlib import sha256
from importlib.resources import files
import json

schema_bytes = files("pyxlog").joinpath("acquired_funcdef_wire_v1.schema.json").read_bytes()
schema_digest = sha256(schema_bytes).hexdigest()
schema = json.loads(schema_bytes)
```

The schema uses JSON Schema draft 2020-12 and the language identifier
`https://xlog.md/schemas/acquired-funcdef-wire/v1` in `$id`. All references are
internal; reading the resource requires no network access. It describes the
canonical `FuncDef`, function types and dimensions, `Numerical` body, both `causal`
and `pure` signatures, parameter declarations, and the 16 authored acquisition
operations. Contextual languages1–45 and their original-source readers retain
their previous 15-operation domain; `matmul` requires language46/47/48 and
`numerical-rows-v10/v11/v12`. It contains no generated definition, selected graph,
parameter values, or default program. Fields with Rust `Option` types retain their optional/null
wire form; numerical admission still requires their exact concrete types. Integer
indices and extents describe the native 64-bit unsigned representation; token IDs
use unsigned 32-bit integers.

A constrained decoder must preserve schema property order and pin these exact
bytes and their digest with the producing source and wheel identities. Whitespace,
tokenizer, stop-token handling and selection rules belong to the caller's explicit
decoder policy. Schema conformance establishes structure only: `fork_acquired`
still checks types, dimensions, causal access, preceding references, the call DAG,
parameter aliases, name ownership, and aggregate node/constant limits. Callers
must pass the original generated JSON to that constructor and retain its outcome;
the schema is not a compiler, an admission result, or permission to repair output.

For a new contextual decoding policy, `model.acquisition_language(insertion_layer=17)`
returns exact JSON containing `id: "xlog-contextual-acquisition-v1"`, `context`,
and `schema`. The context comes from the actual native registry and insertion:
fresh entry/helper/constant namespaces, causal formal types and return type,
hidden width, vocabulary, maximum context, retained callable signatures and exact
FP32 parameter declarations. The schema specializes the existing wire resource;
it requires the entry definition first and leaves operation selection and
connections to the proposer. It bounds declarations and indices, but does not
establish helper ABI equality, preceding references, shape algebra or causality.

New chains may explicitly request `language_version=2, raw_token_ids=[...]`.
Supply the full public alphabet of the caller's raw-history codec, including
valid actions not yet observed; the list must be nonempty, unique, and inside
the native vocabulary. Native code owns no application-specific token IDs.
The packet retains this alphabet in `context.raw_token_ids`; its schema restricts
`token_indicators.token_ids` to members with a finite maximum length equal to
the alphabet size. The native prefix mask owns distinctness; the schema omits
`uniqueItems`, which the pinned strict grammar engine does not support. The packet is
`xlog-contextual-acquisition-v2`; its registry context still has version1. This
schema preserves each canonical `required` list's order in `properties`:
`signature`, `parameters`, then `operations`, with the `operation` tag before
its operands. Compile this schema without sorting its property maps. The entry's
numeric argument range comes from its actual `TensorSignature` (only argument0
for the causal hidden input; the token parameter is not a numeric argument).
The default remains version1, including its original sorted contextual schema.

`NativeAcquisitionMask(language_json, token_bytes)` complements that schema with
cumulative resource admission. Supply one exact byte spelling per vocabulary
token from the policy's pinned byte tokenizer; EOS spellings are empty because
the grammar owns EOS eligibility. Before each token selection, intersect the
grammar mask using `mask.filter(original_prefix_bytes, allowed_mask)`. The mask
uses little-endian bits with whole-u32 padding. The native filter visits the
set bits in ascending token ID order and stops at the end of the vocabulary.
It counts new unique scalar storage across definitions as shape digits arrive,
excludes retained aliases, and caps total new operations and source bytes at
the limits used by `fork_acquired`. Preserve the schema's field order
(parameter name precedes shape).
An empty intersection is a decoding failure, not EOS or permission to repair a
prefix. These restrictions do not guarantee a completable or semantically valid
program; final admission still belongs to `fork_acquired`.

For version2 packets the same prefix mask also reads the completed signature and
parameter declarations before operations. It bounds numeric arguments by that
signature, `weight` by the local parameter table, value operands and
`call.arguments` by preceding operations, and `output` by the completed body.
These are per-function bounds, separate from the cumulative node allowance.
The mask also enforces the declared raw alphabet and uniqueness as indicator
IDs arrive, independently of JSON Schema engines' `uniqueItems` support.
The signature uses the canonical numeric ABI, including pure functions' declared
argument count. Version1 packets retain their previous resource-only filtering.

New chains may request `language_version=3` with the same explicit raw alphabet.
The packet is `xlog-contextual-acquisition-v3`; its registry context remains
version1. It retains version2's field order and reference bounds, and excludes
operation names whose mandatory numeric operands have no available references.
For example, `linear` cannot be the first operation because no preceding input
exists; it also requires a declared parameter. `argument` requires an actual
numeric argument and `parameter` requires a local parameter declaration.
The required fields come from the canonical wire schema. Checks apply to partial
byte-token spellings of the operation name, including JSON Unicode escapes,
so an impossible name cannot become a dead end just before its closing quote.
Zero-input operations remain choices of the proposer. A first `call` remains
possible with `arguments: []`; the final compiler must resolve a callable with
no numeric arguments and a permitted causal boundary. This filter does not
establish full shape, helper-signature, reachability or causal validity.
Version1/2 packets retain their original masks for historical continuation.
These filters do not invent a graph, repair output, infer a callee's missing
signature, or substitute prefix admission for final type/shape/causal checks.

New chains may select `language_version=4` and the same explicit raw alphabet.
The packet is `xlog-contextual-acquisition-v4`, with registry context version1.
Definitions precede their callers and the fixed entry is last. Calls and scans
choose only retained or fully serialized callees with known signatures, including
pure functions with no arguments. This ordering preserves acyclic graphs without
guessing a future callee's type. The producer orders each definition's numerical
body before its formal parameters and result. The native mask requires the exact
canonical formal serialization from `FuncDef::numerical_types`; the entry retains
its supplied context ABI.

Version4 shares `TensorProgram::operation_shape_with` with final compilation.
Before choosing a tag or operand, it requires a compatible completion of that
operation at causal lengths1 and `max_context`. Partial decimal references must
extend to compatible IDs; array references must fit the known callee slots or
gather width. For example, a vector cannot be selected as a linear weight, and an
input is unavailable if no declared matrix can consume it. Known callee-name
prefixes are filtered before the closing quote. Every completed operation uses
the same acquired-body causal rules as the compiler.

An operations array can close only with a result matching the actual signature.
The entry must also reach every new helper and read every new constant before
closing its body, using the constructor's shared declaration-usage traversal.
Repeated parameter aliases retain their original shapes. These restrictions
neither supply operations nor reorder or repair generated output. They do not
guarantee termination within a caller's token budget, scientific usefulness or
hardware admission. Versions1–3 retain their original packets and masks; existing
chains must not be migrated to this policy during restoration.

New chains may select `language_version=5`, producing
`xlog-contextual-acquisition-v5` with the same version1 registry context and
explicit raw alphabet. It uses the same canonical JSON definition and constructor;
there is no intermediate representation, lowering or output repair. Within each
numerical body the field order is `signature`, `parameters`, `output`,
`operations`, `vocabulary`, `max_context`. The model chooses output index `p`
from zero through the remaining shared node allowance minus one. That body must
contain exactly `p+1` operations: the array cannot close early, and no operation
or separating comma may follow slot `p`.

Slots before `p` retain version4's typed choices. At slot `p`, the same canonical
inference must produce the signature's output at lengths1 and `max_context`.
Prospective choices account for output width: `zeros.columns` admits decimal
prefixes of the required width, gather arrays can continue to that width, and
token indicators require enough distinct IDs in the raw alphabet. These internal
shape witnesses never supply emitted operations or operands. Every actual value,
array element and token ID remains a model choice; closed arrays must already
have the required length.

The chosen index is never extended or replaced to rescue an unreachable output
slot. An empty intersection remains a decoding failure. Callee-first ordering,
entry-last ordering, causal checks and whole-bundle helper/constant usage remain
unchanged; a helper need not independently read constants owned by another body.
Output-last is a restriction of the search language, not equivalence to every
older wire graph, and it does not guarantee termination within a token budget.
Versions1–4 retain their exact packets and masking behavior for restoration.

New chains may select `language_version=6`, producing
`xlog-contextual-acquisition-v6` with the same context version1. Before the model
chooses `output`, the native mask checks whether the empty body has any compatible
final operation using its declared parameters, known callee signatures and raw
alphabet. It reuses the same prospective operation predicate and canonical
inference at lengths1 and `max_context`. If none exists, index zero is excluded
from the output domain. Actual one-operation cases, such as a pure zero result or
a compatible argument, parameter, indicator or argument-free call, retain zero.
Positive output indices and all subsequent choices keep version5's rules.
The prospective body is never emitted, and no operand or graph is supplied to the
model. This check removes an impossible one-operation plan; it does not establish
reachability for longer plans, whole-bundle admission or completion within the
token budget. Versions1–5 retain their exact packets and masks for restoration.

New chains may select `language_version=7`, producing
`xlog-contextual-acquisition-v7` with context version1 and source encoding
`numerical-rows-v1`. The top-level JSON still has exactly `entrypoint` and
`definitions`. Every definition has, in order, `name`, `signature`, `parameters`,
`output` and `operations`. Names, signatures and parameter declarations retain
their canonical forms. Each operation is an array containing its tag followed by
the operands in the canonical wire schema's `required` order, excluding the
`operation` field itself. Arity is exact; the operation set and operand order are
derived from that schema. Definitions omit the `Numerical` wrapper, context-owned
`vocabulary`/`max_context`, and formal types supplied by `FuncDef::numerical`.

The native codec elaborates this syntax for the same resource/type prefix owner.
Unfinished operand strings, decimals and arrays retain their bytes and delimiter
semantics. Callee-first/entry-last order, output-first plans, version6's zero-slot
feasibility, both context-length shape checks, causal/usage checks and shared
node/scalar budgets remain in that owner. The 1 MiB bound counts original compact
UTF-8 bytes. Versions1–6 keep their packets and source interpretation.

`mask.decode_definition(original_source_bytes)` returns canonical JSON for a
complete version7 source, using the mask's captured native context. Callers may
use that definition for deterministic parameter initialization while retaining the
original compact bytes and generated token IDs. Pass the original compact string
to `fork_acquired(..., source_encoding="numerical-rows-v1")`: the binding uses the
same codec with the actual model context and passes canonical definitions to the
shared registration/allocation/optimizer path. Unknown encodings fail explicitly.
The codec neither chooses operations nor repairs a graph; it establishes no
token-fit, training-benefit or performance claim. Restoration must select the
saved language/context and compare the same elaboration before mask replay.

Version8 (`xlog-contextual-acquisition-v8`, `numerical-rows-v2`) keeps the same
operation rows and native admission. Its root fields are `helpers`, then `entry`.
Each helper contains `name`, `signature`, `parameters`, `operation_count`,
`operations` in that order. Entry contains only `parameters`, `operation_count`,
`operations`: its name and signature come from the captured native context.
Helpers may be empty; the codec appends the required entry after them. Every
helper, constant, operation and operand remains explicitly selected in source.

A positive count `n` requires exactly `n` rows and maps mechanically to canonical
output index `n-1`; the last row returns the function result. The codec waits for
the count's delimiter before projecting that index, so an unfinished `1` remains
a possible prefix of `10` through `19`. The existing planned-output owner still
enforces remaining node allowance, one-operation feasibility and the final
result's shape at both context lengths. ABI construction, causality, usage and
source/scalar budgets are unchanged. Complete decoding also checks the row count.
Use `decode_definition` with the version8 packet and pass the original source to
`fork_acquired(..., source_encoding="numerical-rows-v2")`; both use this codec,
with captured or actual model context respectively. Versions1–7 retain their
literal packets, source interpretation and prefix behavior. Version8 establishes
no termination or training-benefit guarantee.

Version9 (`xlog-contextual-acquisition-v9`) retains `numerical-rows-v2` and its
source syntax. It fixes entry closure in the native prefix mask: formal types
emitted by the codec are compared with `FuncDef::numerical_types` serialized as
Rust structs, just like helper types. Versions7–8 instead compare entry types
with a context JSON value whose object keys are sorted; those bytes differ even
when the ABI is identical, rejecting the closing entry token. Their historical
packets/masks remain literal for saved-attempt replay. The repair begins with
version9. It changes no ABI, operation, source elaboration, actual fork or
optimizer behavior; successful compilation alone does not prove runtime closure.

Version10 (`xlog-contextual-acquisition-v10`, `numerical-rows-v3`) starts the
source object with `intent`, followed by the same `helpers` and `entry` as v9.
The intent is a model-authored JSON string containing 1–256 Unicode scalar values.
It describes the algorithm before the model commits to helpers and operations.
The syntax grammar and native reader enforce that string domain. Prefix masking,
`decode_definition`, and `fork_acquired(..., source_encoding="numerical-rows-v3")`
use the same codec, which omits only this descriptive field from canonical
definitions. Original UTF-8 source retains it and counts it against the existing
source-byte limit; token accounting, feedback and training remain caller-owned.
Intent does not supply an operation, prove a data dependency or establish
agreement with the executable graph. All v9 numerical and resource contracts
remain, and earlier packets/codecs retain their literal behavior.

Version11 (`xlog-contextual-acquisition-v11`) retains `numerical-rows-v3` and
adds a necessary lower bound on the entry's remaining operations. In the
callee-first helper DAG, each new root helper needs an entry call. New physical
constants unread by every helper need direct entry reads; aliases count once.
Every still-required call or read needs its own row. When none can return the
entry's required shape, a separate result row must also remain. Parameter,
linear and scan possibilities use canonical shape inference at both context
lengths, allowing hypothetical operands for this lower bound.

The same calculation restricts `operation_count` and prospective operation tags
and operands. It excludes prefixes that have already spent the rows needed for
their declared obligations, without emitting a graph or choosing a constant,
call or operand. It does not prove that all needed operands can be constructed,
that generation will terminate, or that the result depends usefully on history.
Actual shape, causal and terminal usage admission remain unchanged. Earlier
packets keep their literal prefix behavior; restoration selects the saved version.

Version12 (`xlog-contextual-acquisition-v12`) retains `numerical-rows-v3` and
uses one canonical numerical IR analysis for prefix choices and the opt-in
constructor. It counts only definitions and physical constants reached from
the returned entry value, including at least one possible raw-token or
current-hidden dependency. Each value carries its possible input, definition
and physical parameter dependencies. `Call` substitutes only numeric arguments
actually used by the callee output. `Scan` always carries its initial state's
dependencies because it returns that state before or outside the raw span;
item dependencies propagate only when the pure cell uses numeric argument1.
Physical aliases count by name, across entry and helper tables.

The native context has `version: 2`,
`dependency_contract: "output-dependencies-v1"`, and exact
`output_dependencies` for every retained callee. Those records contain
`arguments` (numeric `TensorSignature` argument indices), `tokens` (raw-token
dependence), `definitions` (registry identities) and `parameters` (physical
identities). Causal hidden is numeric argument0; raw tokens are separate from
that list. Native registry bodies produce the facts; callers preserve the
packet without reconstructing or guessing those dependencies.

The prefix owner uses the same analysis in plan, operation, operand and output
choices. Its necessary row bound counts missing output-reaching root calls,
direct physical reads and an input producer when no missing call supplies raw
tokens. Incomplete call arguments use an optimistic union of shape-compatible
values until the model chooses them; completed operands and output admission
use their exact facts. These bounds do not guarantee constructibility or token
termination. Possible structural dependence does not prove semantic
nonconstancy: cancellation or equal select branches can still return a
constant. Usefulness, independent selection and scientific acceptance remain
separate. This version does not remove unrelated dead operations. Packets1–11,
their usage rules and saved snapshots keep their existing semantics; snapshot
restoration does not apply a new admission rule.

Version13 (`xlog-contextual-acquisition-v13`) keeps the same context2 facts,
constructor predicate and `numerical-rows-v3` source. It adds a necessary reserve
for connecting separate groups of required dependencies in the current value
frontier. Facts occurring together in an existing value or a callee's intrinsic
output are grouped by physical identity. Transitive overlap is optimistic;
numeric callee formals join groups only through their actual output-used
arguments. The bound accounts for the connection capacity of mandatory calls
and parameter reads, then reserves additional joining rows. In particular,
several unrelated reads or constant-returning helper calls cannot exhaust all
but the final row while still needing multiple operations to join their results.
No graph, operand or constant is supplied. Shapes and causal rules remain with
the canonical compiler; this lower bound does not guarantee a constructible
completion, token termination or useful dependence on history. Packets1–12
retain their literal mask semantics and saved replay behavior.

Version14 (`xlog-contextual-acquisition-v14`) keeps the context2 dependency
records, constructor predicate and `numerical-rows-v3` source. Entry plans and
prospective choices search for a joint typed structural completion within the
remaining operation rows. Each frontier value retains its canonical shape at
lengths1 and `max_context`, output-reaching dependencies and numeric-argument
reads. Every search transition uses the same typed program insertion, acquired
causal check and dependency propagation as an actual model-authored operation.
Shape conversions and joins therefore consume rows together; separate values
do not contribute a free union of their dependencies.

The private search keeps the complete frontier for memoization, output checks
and dominance pruning, including matrix values. Only future operation operands
and successor retention exclude values with more than one row at length1. All
function outputs and callable inputs have one row at that length; search
transitions preserve rows or require a one-row input and do not include internal
row extraction or stacking. Such values cannot contribute to a future output.
Their actual source rows, node/token costs and physical dependency obligations
remain; matrix parameters stay available as `Linear` weights by their original
indices. This does not restrict actual operand choices or remove dead source rows.
The frontier keeps only nondominated values with identical shape pairs, preserving
the distinction between raw-token and numeric-argument reads needed by causal
scans. Equivalent frontiers are memoized within one mask call. Candidate widths
come from all actual values, parameter dimensions and declared input/output
ABIs; column selection values do not change structural dependency coverage.
Partial operations enumerate one representative for each equal value key while
an operand is unselected. Equality retains shapes at both lengths, element type,
all output dependencies and the numeric-argument-read flag. Explicit operand
indices and unfinished decimal choices retain their original identities.
Empty entry-plan and external typed-prefix answers are retained across tokens
for one exact environment, including the ABI, parameter declarations, raw-token
alphabet, callee signatures and dependency facts, required definitions and
physical parameters, and width bound. Typed-prefix keys are the complete existing
search-state keys after canonical producer scheduling: remaining rows and sorted
frontier shape pairs, dependency facts and numeric-read flags. Reparsing a completed
operation count, operation or operand prefix can reuse its exact proof.
Changing the environment discards those answers. Empty plans retain at most one
answer per output slot. Serialized typed-prefix keys share a 1 MiB allowance,
matching the native source-byte bound; exceeding it evicts prefix answers for
recomputation and does not evict empty plans or reject a program. Intermediate
search frontiers are still reset for each mask. The native mask instance owns
this cache; saved model state and decoder audits do not depend on cache residency.
The same mask also retains one parsed operation-prefix checkpoint from the actual
input, never from a hypothetical next spelling. Exact canonical bytes and the
definition position bind the checkpoint to the mask's captured context. Only
completed operations with a visible following comma are reused through the same
resource visitor and typed program; their syntax is consumed without repeating
operand inference or completion search. The remaining tail still undergoes all
original checks, including commas after the output slot, unfinished decimals and
open operand or raw-token arrays. Prefix bytes, serialized program metadata and
fixed checkpoint storage share a separate 1 MiB allowance; this is not a total RSS
limit. A mismatch or an oversized checkpoint recomputes through the same visitors
and never rejects a permitted program. Earlier packets do not use checkpoints.
Mandatory direct vector reads and calls that ignore all numeric formals can be
scheduled first inside the search when doing so preserves the causal boundary;
scan-capable cells remain choices. This removes equivalent scheduling orders
without changing the model's source order.
Binary joins share the structural transition of a `Select` with one repeated
operand. A shape-preserving `Tanh` can fill spare rows after a complete result
becomes available. These are search representatives, never emitted source or
operations substituted for model choices. Incomplete calls enumerate actual
shape-valid operand vectors instead of unioning mutually exclusive choices.
Successor trials reuse one typed prefix and restore its operation, shape and
dependency stacks after every insertion, including failed insertions. Equal
successful value keys retain only an operation representative; a full successor
is constructed through the same insertion predicate when the search visits it.
Raw-token arrays also apply that predicate to unfinished decimal IDs and
commas, so an open array cannot bypass the remaining typed completion bound.
Unfinished column widths use the same native width domain and consider decimal
extensions before committing a dimension, preserving split-token widths.

This establishes structural completion under the typed operation-row bound,
not completion within source-byte or token budgets, numerical nonconstancy,
usefulness or scientific acceptance. Earlier packets1–13 retain their literal
mask and saved restoration behavior; callers explicitly select the new packet.

Version15 (`xlog-contextual-acquisition-v15`) adds a necessary coverage check
before the entry's parameter array closes. A new physical parameter must either
reach a required callee's returned value or appear in the entry's parameter table
for a direct read. The same dependency owner computes these direct-read
obligations for operation-count plans. Reading a parameter in a discarded helper
operation does not cover it: if that helper returns `Zeros`, an entry alias is
still required. Shared aliases keep the original shape and consume no additional
physical scalar allowance.

The mask rejects premature array closure while the model can still declare the
missing aliases. It supplies no names, declarations, operations or operands and
does not change the final output-dependency predicate. This check does not prove
that the available shapes can be joined in the remaining rows or that generation
fits the token budget; operation-count and prospective-operation admission still
own those structural checks. Count projection still waits for its visible
delimiter. Earlier packets1–14 retain their literal prefix and replay behavior;
callers explicitly select `language_version=15` for a new decoding policy.

Version16 (`xlog-contextual-acquisition-v16`) makes those missing physical aliases
the name domain while the entry parameter table is still open. The native owner
computes the required direct reads before parsing the array. Until they are all
declared, an unfinished `name` must match the canonical JSON spelling of one of
the outstanding aliases. Completed declarations remove their own physical
identity from that domain; the model may choose any order among the missing
aliases. The existing owner checks every alias's original shape, unique table
identity and physical scalar accounting.

Only after covering those aliases may the model declare optional new entry
parameters. Helpers retain their original declaration choices. The codec does
not insert aliases, infer operations or rewrite the selected source: every
name, shape and `float32` token still comes from the model's masked selection.
Operation planning, final output dependencies, source syntax and constructor
admission remain unchanged. This declaration-order restriction does not guarantee
shape-valid completion, termination within a token budget or useful behavior.
Callers explicitly select `language_version=16` for a new policy; packets1–15
retain their literal masks and saved replay behavior.

Version17 (`xlog-contextual-acquisition-v17`) checks unfinished source
`operation_count` decimals before their delimiter is visible. The rows codec
retains the original count bytes separately from the canonical output prefix.
For helpers and entry alike, the native owner considers positive counts within
the remaining shared node allowance and applies the same planned-output
predicate to `count - 1`, including the existing single-operation check for
count1. A decimal prefix is available only if at least one admitted count starts
with that spelling. Thus an unfinished `1` can still select10 even when count1
is impossible; projecting the prefix to0 would lose that continuation.

At a number delimiter, the exact count must be admitted. Canonical output
projection still waits for the comma, and the codec never selects or inserts a
count, operation or operand. Reused parsed operations do not bypass this check:
each actual or hypothetical source prefix retains its own count bytes and is
checked against its definition's current typed state and shared node budget.
Physical aliases, output dependencies, shape inference at both context lengths
and final constructor admission keep their existing owners. This establishes a
structural count domain, not completion within a source-byte or token budget,
numerical nonconstancy or useful behavior. Callers explicitly select
`language_version=17`; packets1–16 retain their literal masks and replay behavior.

Version18 (`xlog-contextual-acquisition-v18`, `numerical-rows-v4`) additionally
allows a Gather row's `indices` operand to be either the existing literal array
or an object with exactly `count`, `modulus`, `start`, `step`, in that order.
For `0 <= j < count`, it elaborates to
`indices[j] = (start + j * step) % modulus`. All four numbers are model-selected.
Positive `count` uses the existing schema `Width` domain, intersected with typed
Gather completion and the projected source-byte allowance. It is not limited to
the acquired function's terminal output width. `modulus` is between 1 and the
input's column count; `start` and `step` are nonnegative and below `modulus`.

The codec checks arithmetic and exact array byte extent before writing the
expanded indices, without allocating an intermediate index vector. Both the
original source and the cumulative canonical elaboration must fit 1048576 bytes.
The pending descriptor retains its original decimal spans for prefix admission.
At the end of the source, an unfinished `modulus`, `start`, or `step` admits
only values in its domain with the same leading digits. For example, with
`modulus = 5012`, a `step` prefix of `121` can select `121` or `1210` through
`1219`. A delimiter selects the exact value. The codec never publishes a
prospective row as a parsed operation.
Source-only bounds are rechecked even when an equivalent canonical prefix is
reused. `decode_definition` and
`fork_acquired(..., source_encoding="numerical-rows-v4")` share this elaborator.

The resulting program uses ordinary `GatherColumns` and its existing shape,
dependency, execution and gradient rules. Expanded indices add no graph nodes or
physical parameter scalars; the shared 64-node and 65536-scalar allowances remain.
Keep original compact source and selected token IDs for replay; canonical
definitions and snapshots contain the expanded Gather vector. This encoding does
not guarantee completion within a token budget or useful generated behavior.
Callers explicitly select `language_version=18`; packets 1–17 and rows encodings 1–3
retain their literal masks and replay behavior.

Version19 (`xlog-contextual-acquisition-v19`, `numerical-rows-v5`) keeps the
ordered root fields `intent`, `helpers`, `entry` and the version18 Gather
operands, with positional metadata:

- A helper is `[local_name, signature, parameters, operation_count, operations]`.
- The entry is `[parameters, operation_count, operations]`; its name, signature
  and formal types still come from the actual native context.
- A signature is `["pure", [input_widths...], output_width]` or
  `["causal", input_width, output_width]`, with the existing numeric domains.
- Each parameter is `[reference, [shape...]]`. Its fixed FP32 storage metadata
  is derived as `float32=true`; its name and complete shape are source-selected.

A local symbol is an ASCII identifier matching
`[a-zA-Z_][a-zA-Z0-9_]{0,63}`. Helper declarations and local Call/Scan references
use `context.function_prefix + symbol`; parameter declarations use
`context.parameter_prefix + symbol`. Repeating a local parameter symbol in
different bodies names one physical parameter, with the existing alias-shape,
uniqueness and scalar accounting. Helper declarations accept local names only.
Call/Scan callees and parameter declarations may instead use
`["retained", full_canonical_name]`, restricted to the captured `callees` or
`parameters` respectively. This discriminator does not declare a new symbol or
rename a retained physical allocation. Parameter operations still reference a
declaration index.

The shared reader projects a local string's namespace and original unfinished
string tail before canonical prefix admission. Retained wrappers project their
original full-name string, and their actual closing delimiters remain required.
The existing canonical owner checks partial aliases/callees and completed rows;
no tuple or hypothetical token advances its parsed-operation checkpoint.
Original and projected canonical source each remain bounded by 1048576 bytes,
including metadata and namespace expansion. Prefix masking, `decode_definition`
and `fork_acquired(..., source_encoding="numerical-rows-v5")` use this same codec.

Version20 (`xlog-contextual-acquisition-v20`) retains the `numerical-rows-v5`
source format and adds a distinct prefix rule: as soon as a retained wrapper
starts, its remaining captured-name domain must intersect canonical alias/callee
admission, including before its tag is complete. Hypothetical reference checks
reuse those visitors without selecting a name or publishing a prospective
operation. The version19 packet and masks remain literal for saved token-audit
replay; the new restriction requires an explicit version20 packet.
Operations, operands, declarations, shapes and counts remain source-selected;
the constructor, typed/dependency checks, execution and VJP paths are unchanged.
No remaining-token API or token-budget completion guarantee is added. Callers
explicitly select version19 for the original metadata admission or version20
for the retained-reference prefix rule. Packets1–19 and rows encodings1–4 retain
their literal interpretation and replay behavior.

Version21 (`xlog-contextual-acquisition-v21`) inherits version20 and adds the
top-level packet discriminator
`token_cost_contract="ordered-structural-subsequence-v1"`. Its call is
`mask.filter(prefix, grammar_mask, remaining_tokens=remaining)`, where the caller
provides the positive number of actual original token IDs left, including the
next selection and a separately paid EOS. Earlier versions omit this argument;
their packets and mask routes are unchanged. The native owner subtracts one for
each hypothetical spelling. An empty spelling requires complete source; a
nonempty completion must still leave an ID for EOS. Source bytes never determine
how many IDs have already been charged.

The same rows reader retains ordered unfinished syntax, pending rows and count
choices, later entry metadata and closing delimiters. Once helpers close, the
canonical dependency owner supplies required direct physical declarations and
producer-row lower bounds. An active declaration may satisfy one outstanding
alias; future aliases use conservative minima over all outstanding names and
shapes, preserving source-selected order. Before helpers close, additional helpers
can cover those dependencies, so direct entry declarations are not assumed.
Unfinished count decimals intersect the same typed domain with this cost bound.
Common suffix obligations are checked before enumerating count or retained-reference
continuations.

The lexical relaxation projects each supplied spelling onto JSON punctuation,
ASCII letters/underscores and digits. It checks whether the minimum original-ID
cover of the ordered structural subsequence fits after reserving EOS, allowing a
token to cross any number of syntax units. Coverage stops at that allowance rather
than computing an unusable larger cost. The bounded cache retains coverage so a
larger remaining allowance can resume the same calculation. Variable contents,
operands, optional whitespace and exact escaping remain relaxed. No bytes-per-token
estimate, task-specific graph or chosen
operation is supplied. This is a necessary lower bound, not a guarantee of valid
construction, completion within512 IDs or usefulness. Actual complete acquisition,
paid EOS, native admission and subsequent qualification remain required.

Version22 (`xlog-contextual-acquisition-v22`) selects `numerical-rows-v6`.
Helpers use `[local_name, signature, parameters, operations]` and entry uses
`[parameters, operations]`. Each operation list is nonempty. Its last actual row
is the output; the model chooses closure without an earlier operation count.
The same typed owner checks unfinished tags and operands against a prospective
cumulative row allowance, including the last available row. That allowance is
not written into the canonical output or treated as a selected source count.
Closing the list checks the actual last row at both context lengths, causal
reads and required output dependencies. All operator, operand, signature, local
and retained symbol, and Gather index domains remain source-selected.

`[symbol, shape]` still declares or checks named FP32 storage. `[symbol]` reuses an
already existing physical declaration, including its shape. The shared declaration
resolver owns both elaboration and resource admission. A tuple's closing delimiter
selects shorthand: an undeclared name followed by an unfinished tuple may still
continue with `, shape`; an undeclared completed `[symbol]` is rejected. Local
parameter tables retain their order, uniqueness checks and numeric reference
indices. No alias, allocation, shape or operation is inserted as a default.
`decode_definition` and `fork_acquired(..., source_encoding="numerical-rows-v6")`
use the same reader and closed-body admission.

The packet still has exactly `id`, `context`, `schema` and `token_cost_contract`,
with the unchanged `ordered-structural-subsequence-v1` cost contract and the same
positive `remaining_tokens` API. The collector retains known work before helpers
close: each new physical constant not yet read anywhere needs a later Parameter
or Linear, and each new definition not yet called needs a later Call or Scan.
An input producer is also reserved when none has appeared. These operation
obligations are checked over the whole remaining source, independently of the
ordered syntax bound, so they may be placed in the current body, a future helper
or entry. At most one partly emitted row is credited; projected tokens may cross
units, and EOS still costs a separate original ID. The bounds are combined as
necessary conditions, without adding overlapping token costs.

This global floor deliberately credits reads and calls even when their values
may not reach a later output. Unknown future helper placement, additional joins,
declaration spellings and operands remain optimistic. Once helpers close, the
existing dependency owner supplies the actual entry obligations. Typed structural
completion and this lexical lower bound are not a whole-grammar source witness or
a guarantee of completion within512 IDs. Actual paid EOS, native admission and
subsequent qualification remain required. Packets1–21 and their source encodings
retain their prior interpretation.

Version23 (`xlog-contextual-acquisition-v23`) keeps `numerical-rows-v6` and connects
the original-ID suffix bound to typed continuation. For the active body's row
frame, the same ordered suffix projection determines the largest total row count
still covered by the remaining supplied spellings and paid EOS. Its intersection
with cumulative node capacity becomes the prospective typed row allowance before
any unfinished operation tag, number or operand is admitted. Known physical
declaration obligations come from the same resource owner as the forward suffix
check. Already emitted bytes are not charged again: a partly emitted row's
remaining syntax is already in the reader's unfinished units.

Parsed-prefix reuse restores operation facts with the current hypothetical
allowance. It cannot restore an older, larger row limit. If the limit leaves no
new row, the saved last row must already satisfy both output shapes and required
dependencies. Retained-reference domain checks carry the same actual source
state and remainder; checking a possible name spends no additional original IDs.
With no active row frame there is no inferred count; closing a
body still chooses only its actual last row. Complete source decoding, original
source construction, physical storage and gradients retain the same owners.

This inverse bound remains optimistic about variable source contents, operands
and future placement. It supplies no graph, count or token-fit witness and does
not guarantee completion within512 IDs or useful behavior. The packet still has
four fields, the same `ordered-structural-subsequence-v1` cost contract and the
same positive `remaining_tokens` API. Packets1–22 keep their literal masks and
source interpretation.

Version24 (`xlog-contextual-acquisition-v24`) selects `numerical-rows-v7` to
distinguish physical storage from computation by named body fields. Root order
remains `intent`, `helpers`, `entry`. Entry is an object with exactly the ordered
keys `weights`, `ops`. Each helper is `[local_name, signature, body]`, where
`body` has those same two keys. `weights` is the previous physical FP32 storage
table and may be empty; `ops` is the previous nonempty operation-row table. Its
last actual row is the result, with no selected count or output field.

Operations are built in and need no registration. Storage names are opaque:
an alias equal to an operation tag remains legal and does not acquire that
operation's behavior. Weight declarations do not supply input values; numeric
inputs still come from the signature through `argument`. Signature tuples,
local and retained references, physical shapes and shared aliases, operation
tags and operands, and Gather index descriptors retain their existing domains.
No graph, alias, operand or initializer is selected by this representation.

The same rows reader elaborates original bytes for prefix admission,
`decode_definition`, and
`fork_acquired(..., source_encoding="numerical-rows-v7")`. There is no graph
reconstruction in Python. Canonical definitions, physical initialization,
execution and VJP retain their owners. Closing a body still checks its actual
last row at both context lengths and preserves causal and output-dependency
admission. The packet retains exactly `id`, `context`, `schema` and
`token_cost_contract`, with the same context ABI and
`ordered-structural-subsequence-v1` contract.

Named keys, brackets and braces participate in the same ordered suffix bound,
including the future entry and helper wrapper. An unfinished literal key reserves
only its unconsumed suffix; escaped partial strings retain the conservative
delimiter projection. The actual remaining original-ID allowance, paid EOS,
prospective row capacity, parsed-prefix restoration and typed completion use the
same owners as version23. This necessary relaxation does not establish whole
grammar completion, fit within512 IDs, semantic nonconstancy or usefulness.
Version24 requires named bodies; packets1–23 and rows encodings1–6 retain their
literal schema, interpretation, costs and saved replay behavior. A named body is
not accepted as a positional body by those earlier versions. The representation
and its effect on generated quality still require real production execution.

Version25 (`xlog-contextual-acquisition-v25`) selects
`numerical-expressions-v1`. Root order remains `intent`, `helpers`, `entry`.
Entry has exactly the ordered keys `weights`, `return`; each helper is
`[local_name, signature, body]`, with the same body structure. The physical FP32
weight table, signature and symbol syntax, shared aliases and initialization
retain their existing owners.

`return` is one model-authored operation tuple from the existing canonical
catalogue. Its tag and operand positions are unchanged. Value operands
(`input`, `initial`, `left`, `right`, `condition`, `positive`, `negative`) contain
child expressions; `call.arguments` contains an array of expressions. Argument
and weight indices, widths, callee references, token ID arrays, Gather literal
indices or descriptors and `max_steps` retain their scalar domains. Source
contains no operation count, operation table, output index or value bindings.

The shared bounded reader lowers the tree in deterministic left-to-right
postorder. Each source occurrence produces exactly one canonical operation;
duplicates count separately and are not combined. Native assigns the internal
value indices, and the root becomes the last canonical value. Completed children
and selected parents without child holes use the existing canonical prefix
owner. A parent with unfinished children stays incomplete; no operand or node
is supplied to fill its holes. Shape, causality, physical output dependencies,
initializer, registration, execution and VJP use the same canonical numerical
definitions. The combined helpers and entry retain the limit of 64 actual nodes
and 65,536 new scalars; opened ancestors count toward the node/depth limit.
Original and projected source bytes remain independently bounded.

`decode_definition` and
`fork_acquired(..., source_encoding="numerical-expressions-v1")` use this same
native reader on the original UTF8 source. The schema uses bare local recursive
references to the existing operation definitions. The pinned grammar engine's
[schema converter](https://github.com/guidance-ai/llguidance/blob/856b6067c94d9540084f07ae2c9df168888ec12d/parser/src/json/schema.rs)
and
[compiler](https://github.com/guidance-ai/llguidance/blob/856b6067c94d9540084f07ae2c9df168888ec12d/parser/src/json/compiler.rs)
resolve local recursive references; this source mechanism does not qualify a
particular compiled grammar or generated acquisition.

The packet has exactly `id`, `context`, `schema`, `token_cost_contract`, retaining
context version2 and `output-dependencies-v1`. Version25 requires
`token_cost_contract="ordered-structural-subsequence-v2"`. The positive
`remaining_tokens` API still counts actual ORIGINAL IDs, including the next
choice and paid EOS. V2 projects mandatory unconsumed keys, selected operands,
active ancestor closings and future entry syntax through the same alphabet and
suffix bound. Consumed bytes are not charged again. Unknown tree structure is
relaxed optimistically; the flat row projection and inverse token-derived row
capacity are not applied to expressions. Cumulative canonical node capacity
still applies. Parsed-prefix and structural-completion reuse cannot replace the
fresh suffix check with its actual remainder and pending source state.

These are necessary bounds, not a whole-grammar witness, a 512-ID fit guarantee
or evidence of semantic nonconstancy or usefulness. Actual paid EOS, native
admission and production qualification remain required. Packets1–24 and row
encodings1–7 retain their literal schemas, masks, costs and interpretation;
earlier encodings do not accept the new expression body.

Version26 (`xlog-contextual-acquisition-v26`) keeps `numerical-expressions-v1`,
the four-field packet, context2 / `output-dependencies-v1` and the V2 cost contract.
It checks expression parents against already known resource prerequisites before
each hypothetical spelling is committed, including unfinished operation tags.
The same canonical tag-prefix matcher intersects the existing required-field
catalogue with completed helper and retained signatures, formal argument domains,
the closed physical parameter table and the captured raw-token alphabet. A parent
requiring a function cannot be selected when its callee domain is empty. Selected
local or retained function-symbol prefixes must intersect that same domain.

Child-value operands and Call arguments remain future expressions. They are not
rejected because their postorder values have not yet been emitted. This check uses
known domains only; full signature, shape, causality, dependency and scalar
admission remains with the existing canonical owner after children and scalar
tails are selected. It neither inserts operands nor infers shapes for child holes.
The reader carries current pending parents separately from canonical operation
checkpoints, so prefix reuse still checks those facts in the current definition
scope together with the fresh actual-ID suffix bound. All tree/node/byte/scalar
limits, postorder lowering, initialization and execution remain unchanged.

Version26 adds this early prerequisite mode; version27 inherits it. Packets through version25
retain their literal schema, masks, prefix completion, costs and restoration,
including failed-attempt prefixes. Complete source decoding and
`fork_acquired(..., source_encoding="numerical-expressions-v1")` retain the same
canonical admission and semantics for legal complete definitions. Nonempty known
domains do not prove a complete tree, original-ID fit, semantic nonconstancy or
usefulness; actual production qualification remains required.

Version27 (`xlog-contextual-acquisition-v27`) additionally checks prospective child
operations against source-selected ancestors before committing partial or escaped
tags and scalar/index decimal prefixes. The same bounded reader carries each
selected tag, scalar, closed child operand and exact active child slot. Canonical
prospective operation admission and push/rollback infer shapes at one and maximum
context length. The chain proceeds only while every other child of an ancestor
and its required scalar/array fields are known. At an unknown field it stops
optimistically; no preceding value,
default operand or invented shape fills that hole. If the known chain reaches the
root, the current helper or entry definition's existing output shape, usage and
dependency contract applies.

Ancestor checks run freshly before generic completion-cache answers, including
after parsed-prefix reuse and within retained-symbol and structured-index domains.
They neither emit operations nor charge already-open parents as additional source
nodes. Version27 keeps the exact four-field packet, context2, expression encoding
and V2 actual-ID suffix bound. Packets through version26 retain their literal
schemas, masks, prefix completion, costs and restore behavior. Complete decoding,
initialization, execution and gradients are unchanged. These local constraints do
not prove whole-tree completion, original-ID fit, nonconstancy or usefulness.

Version28 (`xlog-contextual-acquisition-v28`) also propagates necessary partial
shape constraints through ancestors with unknown siblings and scalar tails.
The canonical IR relation is shared with concrete shape inference: elementwise
operations and Select equate their input and output extents and storage types;
Tanh and Finite preserve their FP32 type; Broadcast requires a one-row input;
Gather preserves rows while unknown indices leave its output columns free.
Known source operands and the current definition's output contract constrain
these relations at both one and maximum context length. A future sibling remains
an unknown slot, so an equal-extent operation can already reject incompatible
known input types without choosing its missing operand.

This check runs before partial-tag, scalar and index commitment, including
NumberChoice extensions, structured Gather, retained-reference domains and parsed
prefix reuse. Its facts apply to the current candidate before generic cached
completion, and are not inherited by arbitrary completion-search successors or
stored as partial-conditioned answers in legacy caches. Unrepresented relations
leave future slots free; known-parent prerequisites and concrete typed admission
still apply. No preceding SSA value, tensor, default scalar, source operation or
whole-tree completion is supplied for a missing slot. Unknown output usage is
not invented; the existing current-definition dependency owner remains required.

Version28 introduces this partial mode; versions29–30 inherit it. Packets through
version27 retain their literal schema, masks, prefix completion, suffix costs and
restore semantics.
The exact four-field packet, context2, expression encoding, fresh V2 actual-ID
suffix bound, node/depth/scalar/byte limits, initialization, numerical execution
and gradients are unchanged. Contradictory known facts can rule out a prefix;
consistent partial constraints do not establish a completed or useful expression.

Version29 (`xlog-contextual-acquisition-v29`) also reserves mandatory unopened
source expression occurrences before committing partial or escaped tags, scalar
tails and callee prefixes. The shared reader counts every actually opened source
node globally, including completed helpers and pending ancestors. The canonical
catalogue supplies value-child fields; compatible real callee signatures supply
Call argument arity. Closed children and an active child with an already opened
stack frame have no remaining occurrence charge. A required child before its
opening `[` still needs a node. Each occurrence counts separately, including
duplicate expressions and physical aliases, with no CSE discount.

The reader reserves the required future entry root once and a started helper's
unopened body root once. It assigns no optional future helpers. Each remaining
hole needs at least one node. When the existing canonical candidate enumerator
proves that no zero-child operation can satisfy its partial shape at both context
lengths, that hole needs at least two. This proof uses real formal arguments,
closed physical weights, the raw-token alphabet, scalar extension domains and
zero-arity callees through canonical push/rollback. Unresolved facts keep the
one-node bound. Call prefixes use the same numerical ABI owner as concrete
inference, including known argument types and causal boundaries.

Admission requires actual opened nodes plus these necessary future nodes to fit
the unchanged shared limit of 64. For example, 64 opened tags followed by a
Broadcast still awaiting its child cannot complete within that limit. This check
runs freshly after parsed-prefix reuse and inside retained-symbol domains; its
query-local leaf facts do not enter generic completion caches or trigger generic
successor searches. It emits no operations, operands, default scalars or graph.
The exact four-field packet, context2, expression encoding, V2 actual-ID suffix
bound, source/depth/scalar/byte limits, complete decoding, initialization, numerical
execution and gradients remain unchanged. Packets through version28 retain their
literal schema, masks, completion, costs and restoration. Necessary node bounds
do not establish whole-tree completion, original-ID fit, nonconstancy or usefulness.

Version30 (`xlog-contextual-acquisition-v30`) selects `numerical-expressions-v2`.
The ordered body remains `weights`, `return`; each helper and entry `return`
must be an operation tuple. Only value child operands and individual
`Call.arguments` elements may instead be a nonnegative JSON integer naming a
fully closed canonical operation of the current body. The native reader assigns
IDs only to emitted operations, in the same left-to-right postorder. IDs reset
for each body. Future IDs, open ancestors, references across definitions and
integer roots are invalid. Formal argument/weight indices, widths, token arrays,
Gather descriptors and callee references retain their original meanings.

A reference uses exactly the model-selected existing value; it emits no new
operation or ID. There is no automatic reuse, CSE, supplied graph or default
operand. Every operation tuple and integer-reference occurrence, including
duplicates and unfinished occurrences, consumes one of the same 64 source nodes.
Depth, the separate 64 lowered-operation limit, scalar and source/projected byte
limits remain unchanged. Canonical inference, causal/output dependencies,
physical aliases and gradient accumulation own the reused operand's semantics.

Unfinished decimals pass through the same `NumberChoice` domain and canonical
partial/known ancestor continuation at both context lengths. A prefix such as
`1` remains an unfinished decimal while a longer compatible ID is possible; it
does not prematurely select that short ID in a parent. Pending scalar references
count as already opened children even without a separate operation frame.
Future reference-capable holes conservatively reserve one source occurrence:
an earlier unfinished sibling may later supply their referenced value, so the
absence of a matching closed value now cannot justify a two-node lower bound.
The required body root remains an operation, with its own existing leaf proof.

`ordered-structural-subsequence-v3` preserves the actual remaining original IDs,
selected syntax, ancestor closures, required future entry and paid EOS. An unknown
child may start with a digit or an operation tuple; it does not inherit the old
mandatory tuple delimiters. Once its form is committed, the shared reader owns
that form's suffix. Compatible decimal extensions reserve their unconsumed digits
through the same alphabet bound. This remains a necessary relaxation, not exact
grammar-coupled completion or proof of original-ID fit or usefulness.

`mask.decode_definition(original_bytes)` and
`fork_acquired(..., source_encoding="numerical-expressions-v2")` use the same
reader and canonical admission. Seeded initialization uses those same decoded
definitions. The v30 packet has exactly `id`, `context`, `schema` and
`token_cost_contract`; context2 and numerical execution/gradients are unchanged.
Packets through version29 retain their literal schemas, masks, completion,
source encodings, suffix costs and restoration. Shorter source and useful acquired
behavior require qualification through the actual production path.

Version31 (`xlog-contextual-acquisition-v31`) selects `numerical-expressions-v3`.
Its authored syntax, postorder IDs, explicit child references, source counting
and `ordered-structural-subsequence-v3` bound are identical to version30.
The change is explicit value-aware output admission through the existing
canonical numerical dependency owner. The packet still has exactly `id`,
`context`, `schema` and `token_cost_contract`. Versions31 through33 accept context
`version: 3` with `dependency_contract: "output-dependencies-v2"`.

Each retained callee's `output_dependencies` record has exactly `arguments`,
`tokens`, `definitions`, `parameters` and `value_identity`. The last field is
`"Unknown"`, `"Zero"` or `{"Argument": n}`. `Zero` proves that every element is
the positive FP32 zero from an explicit `Zeros` operation or a proven copying
path. `Argument` proves the unchanged numeric formal at index `n`; its argument
dependencies must be exactly that formal. Both proofs exclude token and physical
parameter dependencies. Native summaries never publish a body-local operation
ID. Internally an actual operation identity distinguishes unrelated unknown
values, while multiple references to the same value retain that identity.
`Unknown` is not a constant and two unknown values are not assumed equal.

Positive zero propagates through Broadcast, GatherColumns, Row, Stack of proven
zeros and successful Finite. Finite preserves its successfully checked finite
input's identity, including signed zero. Calls substitute a returned formal's
actual operand identity or preserve a proven zero; opaque callee results acquire
their own caller-local identity. Parameter values, names and storage trainability
do not establish constants. Tanh and other arithmetic stay conservative: there
is no multiplication-by-zero, subtraction-of-equal-values or division identity,
and no assumption that unknown values are finite or that signed zero is positive.

When Select branches have the same actual SSA identity or the same proven value,
their dependencies survive and its condition contributes none. Two distinct
explicit positive-zero branches therefore cannot create an input dependency via
their condition. A proven positive-zero condition selects only the negative
branch, matching the executable `condition > 0` predicate. The graph, operation
count, execution, gradients and physical aliases are unchanged; this analysis
does not rewrite or remove operations.

Actual and prospective operations, helper summaries, partial/known ancestors and
reference `NumberChoice` checks use these same facts at both context lengths.
Unchosen Call operands retain an optimistic union, with identity only when every
eligible value proves the same identity. Their prospective ancestor checks use
that union rather than treating one representative as the chosen operand.
Operand grouping, frontier dominance, Call argument grouping and completion keys
retain identity and the dependency mode. The new completion search includes
canonical binary joins and distinct Select condition placements; structural
equivalence of those transitions alone no longer establishes equal value facts.

`mask.decode_definition(original_bytes)` applies the captured semantic admission
before returning the canonical definitions used by seeded initialization.
`fork_acquired(..., source_encoding="numerical-expressions-v3")` independently
requires the same semantic contract before allocation, through the existing
registry and constructor. This explicit encoding requires that admission even
if the older `require_output_dependencies` keyword is false. No new Python
semantic parser or keyword selects the mode. Versions through30, their context2
records without `value_identity`, source encodings, default constructor behavior,
masks and restoration retain their original structural contract. The new facts
exclude some provably input-independent outputs; unknown arithmetic can still
hide constant results. General nonconstancy, completed generation, token fit,
numerical parity and useful acquired behavior require separate qualification.

Version32 (`xlog-contextual-acquisition-v32`) retains context3, dependency-v2,
`numerical-expressions-v3`, the authored reference grammar and the exact four
packet fields. Its token cost contract is `ordered-structural-subsequence-v4`.
It strengthens the same Reader/typed/State/Alphabet/Bound path for selected
literal numeric arrays. The canonical partial shape relations at one and maximum
context length supply the minimum index or raw-token coordinate count. Unknown
widths retain the existing positive-extent minimum. No width, index value, graph
or operand is supplied to the authored program.

The numeric visitor reports already present coordinates, a committed following
comma and the shortest admitted unfinished decimal tail. Missing coordinates and
their separators precede the same mandatory ancestor closures, future entry and
paid EOS in one ordered pattern. A committed comma requires another coordinate;
an already present coordinate or separator is never charged twice. Query-local
collection facts are cleared when that array completes. The Reader's original
literal-array form distinguishes these facts from a descriptor's expanded
canonical indices. Unselected literal/descriptor alternatives, descriptors and
Call argument arrays retain their prior bounds and actual ABI checks, including
valid zero-arity Calls. Unsupported cardinality facts stay optimistic.

This is a necessary ordered subsequence bound, not exact grammar-coupled
completion, token fit or useful generation. Versions through31 retain their
original costs, selectors, masks and restoration. The new mode changes no
numerical operation, dependency fact, gradient or source cap. Complete decoding,
seeded initialization and original-source fork keep the version31 semantic owner
and encoding; no new Python parser or keyword selects this reservation.

Version33 (`xlog-contextual-acquisition-v33`) selects
`ordered-structural-subsequence-v5` with the same four packet fields, context3,
dependency-v2 and `numerical-expressions-v3`. The shared Reader additionally keeps
the current and remaining fields of each open expression parent. The existing
tag-prefix and resource-domain matcher can establish a unique tag before its
closing quote. Its mandatory future fields then enter the suffix bound before a
separator or child value is committed; ambiguous tag domains keep their prior
optimistic relaxation.

For future numeric collections, the same canonical partial shape owner uses that
parent's selected fields and its own ancestor continuation at both context lengths.
Indices retain a union of a literal with the proven minimum cardinality and the
existing ordered count/modulus/start/step descriptor; raw-token arrays retain
their literal form. The projection supplies no index, operand, graph or new type
fact. Unknown widths retain the positive-extent minimum. Descriptor alternatives
reserve their original source, not the expanded literal. Once a source form is
selected, its future unit disappears and the existing literal cursor or descriptor
reader owns the remainder, including committed commas and decimal tails.

Alternative sections are covered together with the entire subsequent pattern
using the same supplied original byte-token alphabet. Each branch retains its
farthest reachable prefix until any branch reaches the common suffix; later
sections dominate earlier ones. This preserves original IDs crossing section,
field and ancestor boundaries, without adding independently rounded costs or
enumerating Cartesian source combinations. Linear patterns use the existing
coverage path. Both coverage caches share the existing source-byte allowance;
query-local field/shape facts never enter parsed-operation checkpoints. Unopened
literal patterns are not allocated when even their mandatory atom count exceeds
the remaining alphabet capacity; descriptor alternatives remain available.

Versions through32 retain their literal selectors, costs, masks and restoration.
Numeric kernels, dependencies, canonical construction, initialization, gradients,
Call argument arity, source/node/scalar limits and paid EOS remain unchanged.
This is necessary structural subsequence coverage, not exact grammar-coupled
completion, token fit, nonconstancy or useful generation.

Version34 (`xlog-contextual-acquisition-v34`) explicitly selects
`numerical-expressions-v4` and context3/`output-dependencies-v3`. Authored tuples,
body-local references and cost-v5 keep the version33 owners. A separate local
proof tracks elements in `{−0,+0,NaN}`: proven zeros enter it; multiplication
preserves it when either operand has the proof, addition when both do, and Tanh,
Broadcast, Gather and Row preserve it. Stack needs the proof for every input.
Undetermined values stay unknown. This proof never equates two values, makes
`0*x` a positive-zero identity, or removes its arithmetic input dependencies.

When a Select condition has this proof, the executable strict `condition>0`
predicate is always false, including NaN, so only its negative operand contributes
output facts. Unknown conditions retain the existing identity rules. The canonical
IR transfer serves prefix trials, explicit references, complete decoding and the
original UTF-8 `fork_acquired(source_encoding="numerical-expressions-v4")` path.
Private facts survive trial restoration and participate in completion keys and
operand grouping; a prospective union retains a proof only for all alternatives.
The context still has exactly five fields per callee dependency record. A Call
can reuse a proven Zero or returned formal's actual proof; an opaque callee
exports no private predicate fact. Scan retains its original initial/empty-span
semantics. Kernels, gradients, graph execution and initialization are unchanged.
Historical contexts, `expressions-v3` and versions through33 keep their original
semantics. This necessary analysis does not establish general nonconstancy,
completion, useful generation or scientific acceptance.

Version35 (`xlog-contextual-acquisition-v35`) explicitly selects
`numerical-expressions-v5` and adds the context marker
`entry_output_contract=possible-finite-nonzero-v1`. Context3,
`output-dependencies-v3`, the exact four packet fields, five-field callee records,
cost-v5 and the existing source syntax and budgets remain unchanged. Only the
returned ENTRY must additionally lack a proof that every element is in
`{−0,+0,NaN}`. Unknown values remain optimistic; zero children and helpers stay
legal. The same canonical proof-only transfer follows all selected expression
parents, including those with unknown siblings or unfinished scalar/index
fields. Typed trials, references, completion terminal and Tanh shortcuts,
complete decoding and the original UTF-8
`fork_acquired(source_encoding="numerical-expressions-v5")` path share this
entry rule and its separately scoped completion environment.

The rule concerns a new function with a fresh projection and Adam moments
initialized to zero. The existing finite feature guard excludes NaN before the
projection; finite signed-zero features cannot produce a successful nonzero
projection update. Down-projection training remains separate. Internal nonfinite
primals and parameter-gradient guards still apply, and a residual addition can
change a signed-zero bit. This admission rule changes no graph, numeric kernel,
VJP, initialization, optimizer state or charged work, and claims neither bitwise
model equivalence nor sufficient usefulness. Historical versions through34 and
source encodings through `numerical-expressions-v4` retain their behavior.

Version36 (`xlog-contextual-acquisition-v36`) explicitly selects
`numerical-expressions-v6`. Each helper/entry body has ordered keys
`weights,operation_count,return`. The model selects an exact positive count N of
emitted canonical operations before its expression tree; the root is output
N−1. A child reference emits no operation and still costs one source occurrence.
Shared source64/lowered64, depth, scalar and byte limits remain independent.

The existing count reader retains an unfinished decimal until its delimiter is
visible: an EOF `1` can still become `10` and cannot yet project output0. The
canonical output precedes operations in this mode. Closed plus open operations
cannot exceed N, and source-local continuation with a known root must finish
exactly at N. Unknown siblings retain only proven count bounds. Local
leaf/reference/ancestor trials keep their canonical shape/feature checks and
rollback without running generic successor search for every parent. Count and
parent conditions are rechecked after parsed-prefix reuse; generic completion
memoization keeps its existing context, remaining-count and frontier keys.

Count syntax, delimiters, future entry and paid EOS use the same original-ID
subsequence owner. An unknown count contributes a required digit abstraction,
not a native-selected source value. A nested count never becomes N flat row
tuples. Complete decode checks the emitted count and root before the same
initializer and original UTF-8 feature fork. Context3/dependency-v3, the explicit
entry feature contract, four packet fields, five-field callees and cost-v5
remain. Historical modes through35 and encodings through expressions-v5 keep
their original paths. This necessary count/type condition changes no graph,
kernel, VJP, initialization, optimizer or charged work and guarantees neither
whole-grammar completion nor usefulness.

Version37 (`xlog-contextual-acquisition-v37`) retains expressions-v6 and the
model-authored exact count. A source-selected `Linear` must have a compatible
physical matrix in the closed parameter table before its children are written.
The canonical Linear relation connects input columns to the matrix inner width,
output columns to its outer width, both precisions to the parameter and input/
output rows to each other. Full inference and partial admission share this IR
owner. Rank is checked before concrete input lookup; valid numerical behavior,
execution and gradients are unchanged. A vector still follows the existing
`Parameter` rule and cannot serve as a Linear weight.

The typed source owner checks the same actual parameter index at context1 and
max_context. A selected index narrows the domain to that value; unknown indices
keep only facts shared by admitted alternatives. No first matrix, representative
activation, future SSA, index or source expression is supplied. The same partial
path follows selected parents into tags, scalar decimals and closed-value
references, preserving local trial rollback and the model-bound parsed prefix.
Source-conditioned answers do not enter generic completion memoization.
Historical partial masks through36 use their previous flags. Complete source
decode and the original UTF-8 fork retain canonical matrix admission; no new
encoding, context marker, byte budget or cost contract is introduced. This
necessary domain condition does not establish whole-tree or original-ID fit,
completion or usefulness.

Version38 (`xlog-contextual-acquisition-v38`) retains expressions-v6, exact
counts, the canonical Linear domain and every existing resource budget. The
source reader now carries the actual definition index with its pending root.
The early count/source reservation applies only when the canonical resource
parser is reading that definition's output. After closing a helper, rereading
its output cannot reserve the pending entry root against the helper's count.
The entry still faces its own bound with cumulative source usage and other
pending roots; no usage is reset or refunded. The owner is independent of the
optional original-ID bound, so filter, prefix facts and complete decoding share
the same rule. Historical masks through37 retain their original behavior.
Neither this correction nor a closed helper proves whole-entry admission,
original-ID fit, usefulness or scientific benefit.

Version39 (`xlog-contextual-acquisition-v39`) keeps expressions-v6 and all38
source, scalar-resource, parent, reference, count and token-budget guards.
Future continuation uses the existing necessary producer, dependency-frontier,
row and shape bounds, including the no-spare-row result-shape check, without
constructing hypothetical future graphs. The parsed-prefix owner and caches
remain available to source/domain checks; this mode does not disable their
guards or cache a necessary answer as a proved completion. Actual selected
operations still undergo canonical inference at both context lengths. With no
remaining operation, actual output dependencies and feature eligibility are
checked directly. Historical prefix modes through38 retain their search path.

Complete source already provides a canonical graph. Its shared reader uses
necessary continuation bounds while reading it, then retains actual operation,
chosen-last-output, global alias/helper/input reachability and finite-feature
admission before the initializer and original UTF-8 fork. It does not synthesize
a second graph as a prerequisite to validating the supplied one. Encoding,
kernel behavior, VJP, initialization, optimizer and charges are unchanged.
Legacy packet decoding also runs its captured prefix mode, which retains its
search path; the entire version39 decode uses necessary continuation bounds.
Necessary prefix admission may reach a dead end; it guarantees neither
whole-tree completion nor original-ID fit or usefulness.

Version40 (`xlog-contextual-acquisition-v40`) keeps version39's schema, context,
encoding, token-cost contract and admission predicates. Its
`mask.filter_with_rejections(prefix, allowed_mask, remaining_tokens=n)` returns
`(mask_bytes, rejection_json_or_none)`. It runs the same filter once. If the
result has no allowed token, it retains errors actually returned by canonical
source projection or resource admission during that call. A nonempty result
returns `None`. The ordinary `filter` API and historical packet behavior remain
unchanged; `filter_with_rejections` supports versions40–45 and rejects earlier
packets.

The JSON record has exactly the following fields:

| Field | Meaning |
| --- | --- |
| `version` | Record version `1`. |
| `language_sha256` | SHA-256 of the exact UTF-8 language JSON given to the constructor. |
| `prefix_sha256` | SHA-256 of the supplied original prefix bytes. |
| `grammar_mask_sha256` | SHA-256 of the supplied packed grammar mask. |
| `remaining_tokens` | Supplied positive original-ID allowance, including the next choice and paid EOS. |
| `grammar_candidates` | Number of input grammar-mask bits. |
| `rejected_candidates` | Number of those candidates rejected; equal to `grammar_candidates` for this empty result. |
| `samples` | First at most four rejected candidates, in ascending original token-ID order. |
| `omitted_candidates` | `rejected_candidates - len(samples)`. |

Each sample has exactly `token_id`, `phase`, `error`, and `error_truncated`.
The phase is `canonical_prefix` or `resources`, identifying the owner that
returned the error. Text preserves its first 256 Unicode scalars; the flag says
whether any remaining scalars were omitted. Samples are actual candidate
failures, not distinct or exhaustive root causes. A zero input grammar mask
has zero candidates and no samples. Hashes bind this captured observation to
its inputs; they do not independently prove that the admission rules are right.

A consumer can retain the report with the original failed attempt and supply
its bounded samples and counts to a subsequent model retry. Restoration can
check those bindings against the saved prefix, packet and original grammar
without replaying native filtering. No future expression, corrected operand,
model forward, token refund, or hidden second admission pass is produced.
Invalid API arguments still raise errors instead of manufacturing a report.
Completion, feature usefulness and successful model correction remain separate
runtime outcomes.

Version44 (`xlog-contextual-acquisition-v44`) selects` numerical-rows-v8`.
It reuses the existing named-body reader: root fields are `intent,helpers,entry`,
helpers are `[name,signature,body]`, and each body has` weights,ops`. The model
writes a nonempty flat list of canonical operation tuples. Value operands refer
only to earlier completed rows of that body; its actual last row is the result.
Weights, aliases, signatures, operation fields, Gather descriptors and numerical
execution retain their existing owners. There is no preselected operation count,
nested value expression, automatic CSE, supplied operand or generated graph.

This mode binds context3, `output-dependencies-v3`, canonical numeric identities
and predicate proofs, and the entry's `possible-finite-nonzero-v1` requirement.
Both context lengths, physical/callee dependencies, numeric argument use, raw or
hidden input flow and causality remain required. Open bodies use the existing
necessary producer, dependency-frontier, row and shape bounds, with original-ID
row capacity; they do not invoke hypothetical continuation graph search.
Expression-only ancestor and child-reference obligations do not apply to rows.

For a flat `gather_columns` row, the typed reader determines once per index
list whether the first coordinate admits a completion. It checks subsequent
coordinates against the input width and the list length against the FP32
extent at both context lengths and any required output width. A structured
descriptor uses the same bound for its `count` before expanding the indices.
The count and modulus bound the total bytes needed for the bracketed array.
If the minimum fits but the maximum exceeds the remaining byte budget, the
reader counts the actual digits before writing the array.
At the output row, the count must equal the required output width. When a
literal list or descriptor closes, the typed reader admits the complete ordered
list, including repeated coordinates, through canonical Gather inference.
It reuses that admitted list when constructing the operation.

The token contract is `ordered-structural-subsequence-v5`. The same row reader
retains already selected fields for future `indices`/`token_ids` costs; the
shared typed array minimum and literal-or-Gather-descriptor alternatives join
the complete mandatory suffix with one separately paid EOS. An unopened selected
field remains owed, while a started literal or descriptor retains its existing
cursor owner. Unknown shape facts remain optimistic. These necessary bounds can
admit a prefix that later fails; they do not promise token fit or usefulness.

The four-field packet, completion API and captured rejection report are shared.
`decode_definition` and
`fork_acquired(source_encoding="numerical-rows-v8")` use the same original-source
reader and canonical dependency/feature admission before initialization and
execution. The source encoding enforces these requirements even if the legacy
`require_output_dependencies` keyword is false. Historical languages1–43,
encodings, masks, original IDs and paid checkpoints retain their literal
contracts; kernels, gradients and optimizer behavior are unchanged.

Version45 (`xlog-contextual-acquisition-v45`, `numerical-rows-v9`) extends the
same flat reader with `ordered-structural-subsequence-v6`. Before a row's tag
closes, the reader retains the unconsumed name and every mandatory field of
each compatible canonical operation. The shared tag-prefix matcher handles
partial byte spellings and JSON Unicode escapes. Current typed admission and
the entire suffix cost refer to the same operation alternative; the bound
cannot combine one operation's cheap fields with another operation's types.
Gather keeps both literal and descriptor forms through the existing typed
array minimum. Outer closures and one paid EOS remain in the same coverage.

The local domain uses the current body's already available values. It does
not exclude a distant future operation because an intermediate value has yet
to be created, and it performs no multi-operation completion search. The
independent monotone row-capacity upper bound retains its former projection;
the new typed suffix check runs after current facts have been parsed/restored.
No cached allowance is enlarged. Full decoding and original-source admission
reuse the same canonical flat path. V1–V44 contracts remain unchanged. This
stronger necessary bound can still admit a dead end and does not establish
token fit, useful acquisition, numerical improvement or successful training.

Version46 (`xlog-contextual-acquisition-v46`, `numerical-rows-v10`) adds
`["matmul", left, right]` to the same named flat-body codec. Both operands are
preceding FP32 values: `A[M,K]` and `B[K,N]` produce `A * B` with shape `[M,N]`.
There is no implicit transposition or broadcasting. A parameter must first be
read with `Parameter`; `Linear` continues to read physical weights in its
existing `[out,in]` layout. Shape inference at lengths1 and `max_context` keeps
fixed column widths and prevents contracting the causal history dimension.
Both operand dependencies reach the result. A factor proven zero-or-NaN keeps
the product zero-or-NaN for the existing finite-feature admission rule.

Forward execution and both reverse contributions use the existing FP32 GEMM
owner: `dA = dC * B^T` and `dB = A^T * dC`. The ordinary SSA, call/Scan lowering,
parameter-gradient accumulation and snapshot restoration paths carry the new
operation. This source capability does not establish hardware qualification,
numerical improvement or successful training.

The descriptor retains `id`, `context`, `schema`, and `token_cost_contract`,
and adds `canonical_schema_sha256`, the SHA256 of the wheel's original
`acquired_funcdef_wire_v1.schema.json` bytes. The native mask requires this
identity. A consumer must pin both that resource and the exact contextual
descriptor with the producing source and wheel; mismatched historical material
must be refused rather than reinterpreted. Languages1–45 retain their packet
fields and operation catalogues, and `funcdef-json-v1` rejects `matmul` before
registration. The complete `numerical-rows-v10` reader supplies canonical typed
definitions to the existing registry and allocator.

Version46 retains the necessary-continuations path and
`ordered-structural-subsequence-v6`, including both mandatory operand fields in
the open-row suffix. It does not enter the historical exact-completion search.
The context3/dependency-v3 and possible-finite-nonzero entry contracts, source,
node and scalar caps, and original-ID/EOS accounting remain unchanged. Prefix
admission still does not guarantee a completed or useful graph.

Version47 (`xlog-contextual-acquisition-v47`, `numerical-rows-v11`) makes the
supplied numerical formals available before the first authored row. For each
body, let `a = TensorSignature::arguments(1).len()`. A causal body has one such
input, `H[T,input_width]`; the raw-token boundary is separate and does not add a
numerical formal. A pure body has one `[1,width]` input per `input_widths` entry.
Values `0..a-1` name these inputs, and authored row `i` produces value `a+i`.
Operands can reference the formals or earlier authored rows. A body with `R`
authored rows returns `a+R-1`; `R` must be positive.

The shared source reader emits one canonical `Argument` binding per formal
before the authored rows. These bindings pass through the existing typed visitor
once, including cached prefix restoration, structured Gather operands and full
original-source construction. Explicit authored `Argument` rows remain ordinary
paid rows. The codec supplies no weights, projection or graph. Existing Call
lowering maps each binding to the supplied value; allocation, gradients and cold
restoration use the canonical program unchanged.

Across all new definitions, `sum(R) <= 64` and `sum(a+R) <= 64`. Every formal
binding counts toward the canonical node limit even when unused. A helper leaves
room for the later entry's one binding and at least one authored row. The token
suffix owner counts authored rows, and the typed owner translates that allowance
to canonical nodes. Original IDs and paid EOS charge only actual source bytes;
they do not charge the serialized prelude. Original and projected source still
each fit 1MiB, and new physical scalars total at most 65536. These acquired-body
limits are separate from the existing expanded decoder operation limit.

Output dependency rules remain unchanged: every new helper and physical constant
must reach the entry output, which must possibly depend on raw tokens **or** a
numerical input. Merely binding an input does not prove output use. Calls
substitute only output-used formals; the conservative restriction on Scan through
hidden-dependent values remains. Shape inference at both context lengths and the
finite-feature entry rule still govern completed admission.

Version47 keeps the same five packet keys, canonical IR schema bytes,
`ordered-structural-subsequence-v6`, context3/dependency-v3 and captured rejection
contract. Its descriptor explicitly describes the formal namespace and both
counts. Historical languages1–46, source encodings and saved programs retain
their original meanings without migration. This representation change is not
evidence of runtime success or useful acquisition.

Version48 (`xlog-contextual-acquisition-v48`, `numerical-rows-v12`) additionally
binds each body's declared parameters as ordinary tensor values. Let `p` be the
actual length of that body's canonical parameter table. Values `0..a-1` remain
the numerical formals; values `a..a+p-1` read weights `0..p-1` in table order.
A declared vector `[n]` has value shape `[1,n]`; a matrix `[m,n]` keeps that shape.
Authored row `i` produces `a+p+i`, and the nonempty body returns `a+p+R-1`.

The same reader appends canonical `Parameter` bindings after its `Argument`
bindings, before authored rows. Explicit `Argument` and `Parameter` rows remain
valid paid source rows. The model still chooses every declaration, shape,
orientation and operation. The codec supplies no storage or projection. These
ordinary nodes use the existing typed visitor, registry, physical allocator,
gradient path and snapshot restoration.

Across new definitions, `sum(R) <= 64` and `sum(a+p+R) <= 64`. Unused bindings
count too. An alias occupies a binding node in every body that references it;
physical scalar storage remains deduplicated. Before the entry table is known,
helpers reserve `a_entry+1` nodes, a necessary lower bound that does not guess
future declarations. Once a table closes, its actual `a+p` bindings must leave
room for a source row. The token suffix owner receives canonical capacity minus
`a+p`, and its authored-row allowance becomes `a+p+R` for typed admission.
Cached canonical prefixes preserve that current allowance without inserting or
charging the bindings again. Original and projected source retain their separate
1MiB limits, and new physical scalars retain the 65536 limit.

Original-ID/EOS accounting still charges actual source bytes. Bound parameters
need no additional authored read row; required physical aliases, source
declarations and calls retain their obligations. Every new constant and helper
must still reach the entry output, alongside raw-token or numerical-input use
and the existing finite-feature rule. A bound weight does not establish that
dependency. Call substitution and the hidden-independent Scan boundary are
unchanged. The packet retains five keys, the same canonical schema resource,
cost6/context3/dependency3/feature1/capture1 contracts and completion-v1 fields.
Historical languages1–47, original source and saved programs remain literal.
This makes declared storage available as values; it does not guarantee completed
or useful acquisition.

Version49 (`xlog-contextual-acquisition-v49`, `numerical-rows-v13`) keeps the
same flat rows, formal and parameter bindings, and original-ID costs with a
fixed `context.limits.nodes = 32` for newly acquired definitions. Across those
bodies, `sum(R) <= 32` and `sum(a+p+R) <= 32`, including unused bindings and each
body's parameter aliases. A causal entry without parameters can therefore author
at most 31 rows. Helpers still reserve the later entry's `a_entry+1` nodes until
its actual parameter table is known. The model chooses the program within this
bound; no operation, projection or repair is inserted.

The producer uses this same bound in its source schema, cumulative resource
counter, typed final-slot constraints, token-derived row allowance, source reader
and complete `decode_definition` admission. Explicit
`source_encoding="numerical-rows-v13"` selects it again when `fork_acquired`
reads the full original source, before native allocation or compilation. A
prompt-only limit or a modified packet cannot substitute for that source
contract. The canonical IR schema and runtime's outer 64-node limit remain
unchanged. Retained functions do not consume this new-definition budget, and
historical languages, codecs and saved programs keep their existing semantics.
The five packet keys and cost6/context3/dependency3/feature1/capture1/completion1
contracts remain. A smaller search space does not prove completion or usefulness.

For a version4 through version49 packet,
`mask.completion_state(original_prefix_bytes)` returns a JSON string describing
the completed parts of that exact prefix. It uses the
same native resource parser and canonical shape inference as `filter`, without
computing another mask, invoking a grammar engine, or executing a model. Other
packet versions, native prefix errors and source-budget overflow raise
`ValueError`; an unfinished prefix follows the same EOF rules as `filter`.
The record has exactly these fields:

| Field | Meaning |
| --- | --- |
| `version` | Record version, always `1`. |
| `definition_index` | Zero-based index of the current or last definition; `null` before the first definition object begins. |
| `required_output` | FP32 `[[rows, columns], [rows, columns]]` at lengths1 and `max_context`, from the current definition's completed signature; otherwise `null`. |
| `last_value` | The same shape pair for its last fully completed operation; `null` before such an operation. Partial operations do not contribute. |
| `compatible_outputs` | Number of completed values matching the declared output at both lengths; versions12–17 entry values must also satisfy their output dependencies. Zero before the signature. This does not predict future completion. |
| `unread_constants` | Unique new physical parameter names fully declared but not read by any completed operation in the current or fully serialized bodies. Retained parameters are excluded; aliases count once. |
| `entry_completed` | Whether the complete entry definition has been serialized, including its formal types (derived by the codec for versions7–17). |

When a new definition starts, its shape facts remain `null` until its own
signature and operations complete. `unread_constants` describes all prefix
reads; it makes no reachability claim about an unfinished entry. This record
does not replace final constructor admission or propose a next operation.
For versions25–30, `last_value` can describe a completed child while its parent
expression remains unfinished; it becomes the root only after that node closes.
In version30, referencing an existing value does not add a completed operation or
change `last_value` by itself.
In version47, the record still has version 1 and these same seven fields.
`last_value` and `compatible_outputs` include the available canonical formal
bindings; neither field proves a nonempty authored body or output use of an
input. `entry_completed` requires authored rows, closure and complete admission,
and cannot become true from a prelude alone.
Version48 includes bound parameter values in those same facts. In particular,
`unread_constants` can become zero after implicit reads even when those values
do not reach the entry output; it is not an admission or usefulness result.
Callers can retain it after a token-limit failure while preserving the original
bytes, chosen IDs and error, then compare it with a fresh getter result from the
exact saved packet and prefix during restoration. Getter errors must remain
explicit, without replacing the original failure with invented facts.

Retain the exact language packet, its digest, compiled grammar, tokenizer and
producing native version with each attempt and its original chosen token IDs.
Reconstruct both masks from that retained packet for continuation; do not derive
historical masks from a newer registry. The original static wire resource remains
unchanged for policies pinned to it. Every selected token, including forced syntax
and EOS, still requires the caller's real model selection and work accounting.

The entry signature is `{"kind":"causal","input_width":hidden_width,
"output_width":16}`. A scan cell uses `{"kind":"pure","input_widths":[state_width,
input_width],"output_width":state_width}` and has only numeric arguments. Every
parameter declaration contains `name`, `shape`, and `float32: true`.
`parameter_values` supplies the actual finite FP32 arrays for new identities;
references to existing identities retain their bytes. The combined new bodies
admit at most 64 operations and 65,536 new scalar constants. The caller owns the
proposal token limit and provenance; this constructor does not generate or label
successful proposals.

Operations use a snake-case `operation` tag. `argument` reads the indexed numeric
argument; `parameter` reads a shared parameter; `linear` multiplies by a named
parameter's indexed matrix; `add`, `subtract`, `multiply`, `divide`, and `tanh` provide FP32 arithmetic.
Division uses the ordinary quotient and derivative, with no epsilon or clipping.
Both numeric branches of `select` are computed before selection; it does not guard
an invalid division. Zero inputs therefore require a numerically defined graph,
including during differentiation. Existing finiteness failures identify the
function result, program output, parameter gradient or Adam state that failed.
An unsuccessful minibatch publishes no parameter or optimizer changes.
`zeros` creates a fixed single row, including a nontrainable zero scan state.
`gather_columns` retains its explicit index order and accumulates repeated-index
gradients. `select` chooses its positive or negative numeric input according to
`condition > 0`, with no derivative of that discrete condition. `token_indicators`
reads declared original token IDs, `broadcast` repeats a single constant row,
`call` supplies numeric `arguments` to an existing definition, and `scan` supplies
`input`, `initial`, `function`, and `max_steps`. Value indices address preceding
operations; weight indices address the definition's parameter references.

A scan cell receives `(previous_state, current_raw_input)` and returns one state
row. It processes the entire available raw history, rejects a history longer than
`max_steps`, and preserves input/parameter VJPs through every step. Prefix scans
operate on raw-token features independently of hidden states; the feature body
can combine their states with the current hidden row afterward. Pure cells cannot
read tokens. Compiler row/stack operations are not accepted as authored acquisition
operations, so a function cannot gather future hidden rows.

The inserted call computes `z[j]` from the raw prefix available at position `j`
and that position's hidden row. A new zero FP32 projection `[hidden_width,16]`
produces a delta, which is rounded to BF16 and added to the layer residual.
`forward(..., history_span=(start,end))` is mandatory with active insertions;
`fit_binary` and `fit_tokens` require corresponding `history_spans` per example.
The available raw prefix at position `j` is exactly
`token_ids[start:min(end,j+1)]`. Framing, proposed probes, and teacher-forced AST
outside that span are excluded. Scans return their initial state before `start`
and retain their final state after `end`; no last-position feature is broadcast
backward to earlier positions.

`fit_binary` updates new constants/P and the explicitly enabled down projection.
By default, `fit_tokens` updates only that down projection, preserving input VJPs
through fixed acquired functions/P. With `train_acquired=True`, it updates the
same current trainable set as `fit_binary`. Setting `train_down_projection=False`
keeps the control's down projection frozen in either mode: a default down-only
token fit then raises an error, while acquired token training updates only the
current constants/P.
`fork_candidate()` is exact continuation of the current trainable set, definitions,
aliases, and every master/moment/counter. It does not recreate P or enable a frozen
down projection. A later `fork_acquired` retains all old definitions and optimizer
states, freezes old constants/P, and creates zero-step states for new identities.

`adaptation_manifest` is read-only JSON with schema `xlog.native-adaptation.v1`.
It includes the numerical entrypoint, physical parameter IDs/names/shapes/dtypes/
roles/counters, and `adaptation`: retained insertions, active `trainable` IDs,
optional `down_projection`, and lineage `completed_updates`. Applications should
use these actual roles and per-parameter counters for continuation and selection,
including when a trained candidate becomes a frozen evaluation base.

`save_snapshot(path, application_state=payload_bytes)` saves a complete cold model
version in one self-contained SafeTensors file and returns its SHA256 identity.
It includes the canonical function definitions and signatures, the named numerical
entry point, shared parameter indices and all actual BF16/FP32
parameter bytes, insertion metadata and active trainable IDs. Trainable candidates also include their FP32 master weights, Adam
moments and completed step count. The application payload is covered by the same
digest; XLOG preserves these bytes without interpreting the application's history,
random generator states, data cursors or budgets. The application owner must
serialize and validate that state at a consistent boundary between operations.

```python
snapshot_identity = candidate.save_snapshot(
    snapshot_path, application_state=serialized_application_state
)
restored, restored_application_state = pyxlog.NativeCausalModel.from_snapshot(
    snapshot_path,
    snapshot_identity=snapshot_identity,
    device=0,
    memory_budget_bytes=32 * 1024**3,
)
```

The destination must be a new file. Saving streams tracked device reads in bounded
chunks, syncs the completed temporary file, and publishes it atomically without
replacing an existing destination. Temporary files created by a failed save are
removed; cleanup or directory-sync failures report the affected path and whether
publication occurred. Snapshot methods require the default `host-io` feature and
perform cold host transfers.

The native description uses `xlog.native-causal-snapshot.v3`. Restore reconstructs
and validates the common function registry and resolves the saved entry point;
it does not maintain an independent executable graph beside those definitions.
Earlier snapshot schemas require their producing version for restore; they are
not silently reinterpreted as acquired-state snapshots.

Restore requires the expected 64-digit SHA256 and verifies the actual streamed
header and payload before returning the model or application bytes. It checks the
graph, tensor roster and layouts, and the optimizer's finite values, nonnegative
second moments and forward/master agreement in the actual storage type. Original checkpoint shards are not
needed. Parameter aliases, context bound and optimizer step are retained. The next
`forward` or `fit_*` recomputes the supplied causal prefix; no KV cache or unfinished
gradient accumulation is serialized. Each restore uses a fresh native provider
with the explicitly supplied memory budget. Hardware equivalence and continuation
must be qualified on the actual GPU, separately from source compilation.

Applications comparing a base model with a candidate must retain both model
snapshots or a durable identity-checked reference to the immutable base. Publish
the application's joint manifest only after all required snapshots succeed;
a candidate file alone does not preserve the paired base model. The returned
snapshot identity describes the saved complete bytes, while `checkpoint_identity`
continues to describe the original import even after training or restoration.
The read-only `optimizer_steps` property returns a copy of the mapping from each
canonical optimizer-owned parameter name to its completed native optimizer step.
An unadapted import returns an empty mapping; a trained model retains counters
even when used as a frozen base. Newly created parameter states have step zero.
Use these native values to check application metadata after restore, rather than
treating an application's candidate identifier as optimizer evidence.

### Direct semantic sessions (`semantic-policy` feature)

When built with `--features semantic-policy`, `pyxlog` exposes
`DirectSemanticSession` — a two-slab GPU semantic-transition runtime with CUDA
graph segment capture, standalone FP32 `mode == 0` policy backward, cold task
diagnostics, rule-insertion encoding, shared frozen-member descriptors, and
multi-generation checkpoint recovery.

The legacy yield-loop and custody controller bindings
(`SemanticTransitionController`, `SemanticTransitionSession`,
`SemanticPublishedParent`, `SemanticTransitionTaskUse`, `SemanticPreparedStep`,
`SemanticModelEvaluation`, `SemanticModelEvaluationPending`,
`SemanticCompletedModelEvaluation`, `SemanticCompletedExecutionObservation`,
`SemanticCancelledModelEvaluation`) were removed in v0.12.0.

#### Constructing and inspecting a session

```python
session = pyxlog.DirectSemanticSession(
    device=0,
    memory_bytes=44 * 1024 * 1024 * 1024,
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

Key lifecycle, slab, and inspection methods:

- `close()`, `stream_ptr()`, `device_ordinal()`, `slab_bytes()`,
  `active_slab_index()`, `candidate_slab_index()`, `ensure_candidate_slab()`,
  `slab_dlpack(slab_index)` — manage the two device slabs and export DLPack views.
- `policy_layout()`, `policy_layout_tuple()`, `policy_support_layout_tuple()`,
  `feedback_schema()`, `feedback_schema_tuple()`, `structural_cost_descriptor()`,
  `task_content()`, `published_state()` — read layout geometry, schema metadata,
  and the current published state (`instance`, `logical_digest`,
  `model_generation`, `authority_generation`, `prefix_extent`, `terminal`,
  `fuel`, `proposal`, `active_bank`, `active_slab_slot`, `candidate_slab_slot`,
  `slab_bytes`).
- `observe_cold_task_content(statements, supports, source, ...)` and
  `set_feedback_intervention(mode, seed=0, counterfactual_features=None, counterfactual_validity=None)`
  — inspect cold task state and configure feedback interventions (with scratch
  pre-allocated outside CUDA stream capture).
- `encode_rule_insertion(head_pred, head_vars, body0_pred, body0_vars, body1_pred, body1_vars, block_ordinal=0) -> list[int]`
  — encode a two-body binary rule insertion against the session's compiled rule library.

#### Multi-context freezing, task binding, and checkpoints

- `DirectSemanticSession.freeze_model_contexts(sessions) -> (slab_bytes, metadata_bytes, hex_digest)` —
  freeze shared model-context metadata and rule descriptors (`RulePredicate`,
  `RuleVariable`, `RuleCell`) across two or more sessions sharing one model.
  Secondary sessions can then attach via `frozen_context_from=` and
  `frozen_member_index=` in `__init__` or `restore_checkpoint`.
- `bind_task(...)`, `bind_parent_slab(...)`, `handoff_model_context(target, *, metadata, source, prefix, records, non_model_tensors, model_views, allocate_candidate_slab=True)`,
  `bind_training_arena(*, rows, objective=None, canary_source_session=None, replay_capacity=None)`,
  and `materialize_training_arena(*, rows, objective)` — bind tasks, transfer
  frozen contexts across sessions, and materialize training arenas.
- `save_checkpoint(path)` and
  `DirectSemanticSession.restore_checkpoint(path, *, device=0, memory_bytes=..., capacities=(16, 256, 512, 512), statements, supports, source, queries, scoring, truth_masks, actor_eligible, task_ground, priority_levels, semantic_context, training_domain=None, initial_program_source=None, program_image=None, rule_library=None, allocate_candidate_slab=True, frozen_context_from=None, frozen_member_index=None, evaluation_intervention=None)`
  — persist and restore multi-generation session checkpoints (`DIRECT_CKPT_VERSION = 2`,
  carrying the Merkle `v3` 6-tuple `model_contract_layout` and retention-anchor state).
- `configure_retention_anchor(anchor_lower_bound=None) -> dict` and
  `retention_anchor_state() -> dict` — configure and inspect the monotonic dual-anchor
  retention barrier (`configured`, `anchor_lower_bound`, `anchor_lower_bound_bits`)
  alongside the immediate predecessor canary floor. `evaluate_update_canaries` refuses
  publication with `canary_refusal_reason == 10` when the candidate's lower bound drops
  below `anchor_lower_bound`, and `handoff_model_context` rebinds the anchor across
  generations. Observer-program evaluations run on an isolated `CudaKernelProvider` so
  cold task checks do not perturb session stream or pool state.

#### CUDA graph segment capture and policy backward

- `capture_segment(step_kinds, step_callback, authority_decisions=None, forward_stream_spec=None, phased_update=False) -> int`,
  `launch_segment(segment_id, authority_decisions=None, observe_resources=True, operation_ordinal=0)`,
  `observe_segment(segment_id) -> list[dict]`, `release_segment(segment_id)` —
  record, launch, observe, and retire multi-step CUDA graph segments (`"proposal"`,
  `"recompute"`, `"drain"`, `"update"`, `"control"`). Inside `step_callback`,
  call `bind_step_policy`, `prepare_step_continuation`,
  `copy_model_bank_to_candidate`, `prepare_forward_stream` / `record_forward_stream`,
  `prepare_canary_stream` / `record_canary_stream`, `evaluate_update_canaries`,
  and `reduce_group_critic`.
- `compute_policy_vjp(...)`, `export_segment_proposal_diagnostics(segment_id)`,
  and `clear_retained_policies()` — compute policy VJPs and export proposal diagnostics.
- `stage_standalone_policy_rows(rows)`, `record_standalone_policy_backward(...)`,
  `observe_standalone_policy_rows()`, and `release_standalone_policy_work()` —
  execute standalone FP32 `mode == 0` policy backward outside active graph capture
  (with fail-closed FP32 guards in `semantic_transition_policy.cu`).
- `pending_output_intents()`, `acknowledge_delivery(...)`,
  `acknowledge_replay_delivery(...)`, and
  `transition_learning_phase(target_phase, assignments, copy_reset_record=None)`
  — acknowledge output deliveries and apply learning-phase transitions.

### Retained semantic declarations, materials, and completed outputs

The following supporting classes and functions remain part of `pyxlog._native`:

- **World & program declarations:** `SemanticProgramImage`,
  `SemanticWorldDeclaration` (`from_material`, `capacity_requirements`,
  `feedback_schema`), `SemanticWorldOwner` (`context_source`), and
  `SemanticContextSource`.
- **Bounded material custody:** `prepare_material_source`,
  `SemanticMaterialSource` (`extend`, `prepare_checkpoint_writer`,
  `resolve_stored`, `reserve_read_workspace`), `SemanticMaterialBytes`
  (`slice`, `range_equals`, `reserve_read_workspace`), `SemanticMaterialWriter`
  (`declare_spans`, `write`, `seal`), and `SemanticMaterialReadWorkspace`.
- **Learning-phase recipes & resource observer:** `SemanticLearningPhaseRecipe`,
  `register_process_resource_observer`, and `resource_observer_device_certificate`.
- **Owned compiler diagnostics:** `_OwnedCompilerError` and
  `_OwnedCompilerDiagnostic` (`text_utf8_bytes`, `format_workspace_bytes`,
  `reserve_projection_workspace`).
- **Immutable completed-proposal projections:** `SemanticCompletedActionProjection`
  and its typed nested value classes (`SemanticCompletedMaterial`,
  `SemanticCompletedActionComponent`, `SemanticCompletedTextAction`,
  `SemanticCompletedDecodedEdit`, `SemanticCompletedActionLane`,
  `SemanticCompletedTheoryDelta`, `SemanticCompletedTaskFacts`,
  `SemanticCompletedLaneOutcome`, `SemanticCompletedTaskGround`,
  `SemanticCompletedEditSolution`).

## Package Details

| Attribute | Value |
|-----------|-------|
| Package name | `pyxlog` |
| Build system | PyO3 + maturin |
| Platform | Linux x86_64 + CUDA only |
| Interop | DLPack capsules (framework-agnostic) |

## API Reference

### LogicProgram (Deterministic)

Compiles and runs an ordinary (non-probabilistic) Datalog program on the GPU and
returns each query's answer as DLPack columns (one tensor per column).

```python
import pyxlog
import torch

# Compile a deterministic program
program = pyxlog.LogicProgram.compile("""
    pred edge(u32, u32).
    pred reach(u32, u32).

    edge(1, 2). edge(2, 3). edge(3, 4).

    reach(X, Y) :- edge(X, Y).
    reach(X, Z) :- reach(X, Y), edge(Y, Z).

    ?- reach(1, N).
""")

# Execute and get results
result = program.evaluate()

# Results are a list of query outputs (relations) with per-column DLPack tensors
for q in result.queries:
    print(q.relation_name, q.columns, q.num_rows, q.is_true)
    cols = [torch.from_dlpack(t) for t in q.tensors]
    print(cols)
```

#### Supplying Input Relations (DLPack)

`CompiledLogicProgram.evaluate(dlpack_inputs=..., memory_mb=None, max_iterations=None, max_tuples_per_relation=None, max_total_tuples=None, max_eval_ms=None)`
accepts a dict mapping relation name to a sequence of DLPack columns, plus optional
fail-closed multi-tenant execution quotas (also accepted by
`LogicRelationSession.evaluate(memory_mb=None, max_iterations=None, max_tuples_per_relation=None, max_total_tuples=None, max_eval_ms=None)`).
Exceeding a tuple cap raises `RuntimeError` (`CapacityExceeded`), exceeding `max_eval_ms`
at a host operator/stratum/fixpoint boundary raises `RuntimeError` (`Timeout`), and
exceeding `max_iterations` aborts fixpoint evaluation before partial outputs are returned.

```python
import pyxlog
import torch

program = pyxlog.LogicProgram.compile("""
    pred edge(u32, u32).
    pred reach(u32, u32).
    reach(X, Y) :- edge(X, Y).
    ?- reach(1, N).
""")

# Two 1D columns, not a 2D tensor.
edge_a = torch.tensor([1, 2, 3], device="cuda", dtype=torch.int32)
edge_b = torch.tensor([2, 3, 4], device="cuda", dtype=torch.int32)

result = program.evaluate(dlpack_inputs={"edge": [edge_a, edge_b]})
```

#### Persistent Named Relations (DLPack)

For repeated evaluation with long-lived GPU relations, create a persistent session instead of
re-supplying `dlpack_inputs` on every call.

```python
import pyxlog
import torch

program = pyxlog.LogicProgram.compile("""
    pred edge(i32, i32).
    pred reach(i32, i32).
    reach(X, Y) :- edge(X, Y).
    ?- reach(X, Y).
""")

session = program.session()

edge_a = torch.tensor([1, 2, 3], device="cuda", dtype=torch.int32)
edge_b = torch.tensor([2, 3, 4], device="cuda", dtype=torch.int32)

session.put_relation("edge", [edge_a, edge_b])   # register or replace
result = session.evaluate()                      # reuse stored relations
exported = session.export_relation("edge")       # DLPack columns

session.remove_relation("edge")
session.clear_relations()
```

The persistent session path is additive:

- `evaluate(dlpack_inputs=...)` remains the stateless one-shot API
- `session()` exposes a mutable named relation store with schema-checked DLPack import/export

#### Persistent Relation Deltas

A delta is an incremental change to a relation — rows to add or remove — applied
without recomputing the whole program. Persistent sessions accept DLPack-backed
deltas so a caller can update its data in a loop.

`insert_relation(...)`, `delete_relation(...)`, and `apply_relation_delta(...)`
update the session's stored relations through the runtime's incremental-recompute
path (`RelationDelta` / `apply_deltas_and_recompute`). Updates that only insert
rows into a mutually-recursive relation group (a strongly connected component, or
SCC) reuse previously computed output where the plan allows. Updates that delete
rows clear and recompute the affected groups so results stay correct.

```python
session.put_relation("edge", [row_id, parent_id])
session.evaluate()

delta = session.insert_relation("edge", [new_row_id, new_parent_id])
result = session.evaluate()          # returns the delta-updated cached store
print(session.delta_stats(), delta)

session.apply_relation_delta(
    "edge",
    insert_columns=[added_row_id, added_parent_id],
    delete_columns=[removed_row_id, removed_parent_id],
)

session.apply_relation_delta_batch([
    {"name": "edge", "insert_columns": [row_a, parent_a]},
    {"name": "edge", "delete_columns": [row_b, parent_b]},
])

debug = session.apply_relation_delta_debug(
    [{"name": "edge", "insert_columns": [row_c, parent_c]}],
    check_equivalence=True,
)
```

The delta stats dictionary contains `changed_relations`, `insert_rows`,
`delete_rows`, `affected_sccs`, `recomputed_sccs`, `incremental_sccs`,
`input_delta_count`, `coalesced_insert_rows`, `coalesced_delete_rows`, and
`canceled_rows`. Delta debug output also includes
`changed_relation_names`, `equivalent_to_full_recompute`, `debug_trace`, and
nested `planner_telemetry`. Planner telemetry reports `cache_reused`,
`fallback_decision`, affected/recomputed/incremental SCC counts,
`estimated_delta_speedup`, `measured_delta_speedup`, and `planner_advice`.
`equivalent_to_full_recompute` is `None` unless the caller opts into
`check_equivalence=True`.

Batch updates merge repeated changes to the same relation before the runtime
recomputes, using device-resident set operations. Update dictionaries reject
unknown keys before any relation is changed. A batch whose inserts and deletes
cancel completely is a semantic no-op: `changed_relations` is `0`, no runtime
version or callback generation advances, and no callback fires for the canceled
relation. Callback and diagnostic code must not copy relation rows down to the
host.

If a delta operation fails before commit but after preparation takes ownership
of cached derived state, the authoritative relation rows and evidence remain
unchanged, but XLOG discards the derived cache and retained runtime. The next
`evaluate()` rebuilds them. This makes failure recovery safe at the cost of
losing cache-hit and incremental-planner continuity for that attempt.

Calling `put_relation`, `remove_relation`, or `clear_relations` directly
invalidates the cached runtime store. The next `evaluate()` then does a full plan
run before later deltas can reuse it.

Persistent sessions keep their runtime executor across `evaluate()` and
delta recompute calls, so persistent hash indexes can be reused through public
pyxlog mutation loops. `session.join_index_cache_stats()` returns the retained
executor's `lookups`, `hits`, `misses`, `builds`, invalidation counters,
background-build counters, `entries`, and `total_bytes`.

`session.wcoj_dispatch_stats()` separates successful specialized dispatches
from actual fallbacks. Its `wcoj_fallback` object reports `total` and the
`chain`, `dedicated_multiway`, `free_join`, `planned_hash`, `factorized_delta`,
and `groupby_fusion` routes. `wcoj_error_decline_count` is narrower: it counts
pipeline errors that declined to a fallback, not ordinary eligibility or cost
decisions.

#### Relation Change Callbacks

Persistent sessions expose opt-in metadata callbacks for relation delta
commits:

```python
def register_relation_callback(callback) -> int: ...
def unregister_relation_callback(callback_id: int) -> bool: ...

events = []
callback_id = session.register_relation_callback(events.append)
session.apply_relation_delta_batch([
    {"name": "edge", "insert_columns": [row_a, parent_a]},
])
session.unregister_relation_callback(callback_id)
```

Callbacks fire only after a delta commit succeeds. A failed or rolled-back
delta does not invoke registered callbacks. The callback payload is a
metadata-only dictionary with `relation`, `generation`, `input_delta_count`,
`insert_rows`, `delete_rows`, `has_deletes`, `coalesced_insert_rows`,
`coalesced_delete_rows`, `canceled_rows`, `affected_sccs`,
`recomputed_sccs`, `incremental_sccs`, and nested `telemetry`.

Callbacks are invoked synchronously while the pyxlog method holds the Python
GIL. Registration order is callback order, and relation events are emitted in
the caller's update order after duplicate relation names are coalesced. This
ordering is deterministic: a regression fixture confirms that 100 repeated runs
produce identical callback sequences. Relations whose net batch update cancels
completely are omitted from mixed-batch callback sequences and do not consume a
generation number. Building a callback payload does not export DLPack tensors or
download relation data rows; use explicit `evaluate()` or `export_relation()`
when you actually need the rows materialized.

#### Rule, proof, temporal, and relation provenance

Compiled logic/probabilistic programs and sessions can report where their results
came from (provenance):

```python
def rule_provenance() -> list[dict]: ...
def proof_traces() -> list[dict]: ...
```

`rule_provenance()` returns stable `rule_id`, `source_kind`,
`generation_trace_hash`, `support_relation_ids`, and
`counterexample_relation_ids` fields. `proof_traces()` returns each query's
answer relation, deriving rule ids, source facts, and rejected alternatives.

Temporal stream loads can keep provenance metadata next to the relation:

```python
session.put_temporal_relation(
    "stream_row",
    columns,
    timestamp_column="event_ts",
    dataset_id="hf-live",
    row_hashes=row_hashes,
    field_hashes=field_hashes,
    uncertainty=uncertainty,
    stream_id="camera-a",
    order_column="seq",
    source="hf://dataset/split",
    process_boundary="observation_process",
    temporal_order=["seq"],
)
session.temporal_provenance("stream_row")

pyxlog.put_temporal_relation(
    session,
    "stream_row_copy",
    columns,
    timestamp_column="event_ts",
    dataset_id="hf-live",
    row_hashes=row_hashes,
    field_hashes=field_hashes,
    uncertainty=uncertainty,
    stream_id="camera-a",
    order_column="seq",
    source="hf://dataset/split",
    process_boundary="observation_process",
    temporal_order=["seq"],
)
pyxlog.temporal_provenance(session, "stream_row_copy")
```

The temporal metadata shape preserves `timestamp_column`, `dataset_id`,
`row_hashes`, `field_hashes`, `uncertainty`, `stream_id`, `source`,
`order_column`, `process_boundary`, and `temporal_order`. Temporal metadata is a
Python helper facility; it is separate from the native whole-fact evidence API
below.

Native relation evidence binds ordered semantic roles and provenance records to
complete facts of any positive arity. The role order must match the compiled
predicate argument order, and each fact is identified by all of its cells:

<Warning>
**Breaking in 0.12.0.** Five relation APIs changed shape, so code written against
0.11.0 needs edits:

- `put_relation_with_provenance` is now native and requires keyword-only `roles=`
  and `facts=`. The old `source_path`, `source_hash`, `row_hashes`,
  `accepted_count`, and `decision_counts` keyword arguments are gone, and the
  call returns a native snapshot instead of that flat sidecar dictionary.
- `evidence()` returns `{program_hash, relations}` and raises `KeyError` for a
  name it does not hold, instead of returning `{}`.
- `relation(name)` returns a frozen native `RelationEvidence` and raises
  `KeyError` for an unstored relation, instead of a wrapper whose `provenance()`
  returned `{}`.
- `RelationEvidence` is an immutable native class. The old
  `RelationEvidence(session, name)` constructor no longer exists.
- `apply_relation_delta_batch` and `apply_relation_delta_debug` reject unknown
  keys in an update dictionary that they previously ignored. Both route through
  the same parser, so both raise `ValueError` where 0.11.0 silently dropped the
  extra key.

See [Migrating from Python-side relation evidence](#migrating-from-python-side-relation-evidence)
for the field-by-field mapping.
</Warning>

```python
program = pyxlog.LogicProgram.compile("""
    domain party: u32.
    domain asset: u32.
    pred transfer(giver: party, receiver: party, asset: asset, event_time: i64).
""")
session = program.session()

snapshot = session.put_relation_with_provenance(
    "transfer",
    [giver, receiver, asset, event_time],
    roles=[
        {"name": "giver", "sort": "party", "type": "u32"},
        {"name": "receiver", "sort": "party", "type": "u32"},
        {"name": "asset", "sort": "asset", "type": "u32"},
        {"name": "event_time", "type": "i64"},
    ],
    facts=[{
        "tuple": [10, 20, 7, 1_700_000_000],
        "provenance": [
            {
                "source": "extractor-output",
                "document": "document-42",
                "span": {"start": 18, "end": 41},
                "content_hash": "sha256:...",
                "kind": "assertion",
                "polarity": "positive",
            },
            {"source": "manual-review", "kind": "confirmation"},
        ],
    }],
)
same_snapshot = session.relation("transfer").provenance()
all_evidence = session.evidence()
```

Each role input requires `name`; optional `sort` and `type` fields, when present,
must match the compiled schema. Returned snapshots resolve all three fields.
Source-named predicate arguments require their compiled names. Positional
arguments accept application-defined role names on the first metadata-bearing
load, then enforce that role contract on later metadata-bearing replacements and
manifest imports. A plain `put_relation`, a manifest import with
`metadata_present=False`, `remove_relation`, or `clear_relations` removes that
positional role contract. A later metadata-bearing load may then register new
positional names. Source-named arguments always remain bound to their compiled
names.

A fact supplies exactly one of `tuple` or `cells`. `tuple` is the convenient
Python representation. `cells` is a sequence of exact
`{"type": ..., "hex": ...}` values for bit-preserving values such as NaNs and
signed zero. Provenance records may contain `source`, `document`, `span`,
`content_hash`, `kind`, and `polarity`; at least one field must be non-null. Two
different records for the same complete tuple remain distinct. Replacement rows
retain their stored multiplicity, so `row_count` includes duplicate rows. Evidence
is keyed by the distinct complete typed tuple rather than by row offset: duplicate
stored rows share one fact entry, repeated fact entries merge their records, exact
duplicate records collapse, and facts and records are returned in deterministic
canonical order.

Floating-point fact identity preserves exact typed bits: positive and negative
zero are distinct, as are distinct NaN encodings. XLOG relational comparisons
use the same total ordering of typed bit patterns. Ordinary Python floating-point
equality is not an appropriate substitute for this identity rule.

Evidence follows the native relation lifecycle atomically:

- `put_relation_with_provenance` replaces both rows and evidence;
- plain `put_relation` replaces the rows and clears old evidence and any
  positional role contract;
- `insert_relation(..., facts=...)` and
  `apply_relation_delta(..., insert_facts=...)` add evidence for inserted facts;
- batch and debug updates accept `insert_facts` in each update dictionary;
- deleting a complete fact deletes its evidence, and coalesced or canceled batch
  updates cannot leave stale evidence; and
- metadata-free manifest replacement, `remove_relation`, and `clear_relations`
  remove the matching evidence and positional role contract.

Insert evidence has stricter preconditions than a metadata-free insert. `facts`
or `insert_facts` requires insert columns for the same update, a positive-arity
relation, and a role contract previously registered by a metadata-bearing
replacement or manifest import. Every annotated fact must occur in that specific
insert buffer; being present only in the session's existing rows is not enough.
Passing an empty `facts=[]` or `insert_facts=[]` still opts into these contract
checks, although it performs no membership-mask transfer. Duplicate or already
stored inserted rows may add distinct provenance records when the annotated fact
is present in the insert buffer.

All role, type, arity, evidence-tuple membership, and batch validation completes
before mutation. A validation or pre-commit preparation failure leaves relation
rows, evidence, delta statistics, callback generations, and callbacks unchanged.
Nullary relations support plain `put_relation`, metadata-free inserts, deletes,
deltas, evaluation, `relation`, and `evidence`. They reject
`put_relation_with_provenance`, every `put_relation_from_manifest` and
`export_relation_with_provenance` call, and any insert, combined delta, batch, or
debug update that supplies `facts` or `insert_facts` (including an empty list).

Persistent replacement methods take a device-to-device snapshot of imported
DLPack columns before committing them. Mutating a retained producer tensor after
`put_relation`, `put_relation_with_provenance`, or
`put_relation_from_manifest` therefore cannot change stored rows behind the
session's versions, callbacks, or evidence. This is an owned GPU snapshot, not a
zero-copy persistent import. Transient `evaluate(dlpack_inputs=...)` inputs and
the handoff of query-result buffers to a DLPack consumer remain zero-copy.

For each tensor-like input, XLOG calls `__dlpack_device__()` exactly once. Only
CUDA device memory (`kDLCUDA`) is accepted; another device raises `BufferError`
before XLOG requests or consumes a capsule. XLOG then calls
`__dlpack__(stream=1)` exactly once so the CUDA producer orders pending work
before consumption on the legacy default stream. If the producer rejects that
stream argument, the exception propagates; XLOG does not retry without a stream.
Raw capsules bypass both protocol calls. The caller must create each capsule for
stream `1` or synchronize its producer first, and must pass it to only one
consumer. The native importer still validates the capsule's device header.

**Breaking in 0.12.0.** This device gate is new, and it applies to every pyxlog
entry point that accepts a `__dlpack__` object. A CPU tensor that previously
travelled some distance into XLOG before failing now raises `BufferError`
immediately, at import.

Membership is checked as complete tuples on the GPU. For a non-empty evidence
set, the runtime downloads one boolean membership mask in a single transfer—one
byte per distinct fact—not the relation rows. Role-only metadata and
metadata-free manifests need no membership transfer. Use
`set_strict_deterministic_d2h(True)` to reject even this deterministic mask
transfer; `deterministic_d2h_violation_count()` reports rejected attempts, and a
rejection is atomic.

`relation(name)` returns a frozen native `RelationEvidence` captured at that
call. Later session changes do not alter it, and each `provenance()` call returns
fresh Python dictionaries and lists whose mutation cannot change the captured
snapshot. `evidence(name=None)` returns a deterministic `program_hash` and a
`relations` mapping of packed snapshot dictionaries. With `evidence(name)`, XLOG
still computes `program_hash` over every stored relation in the session and only
then filters the returned `relations` mapping to `name`; named and unfiltered
reads therefore share the same hash at the same session state. These are native
session snapshots, not Python package sidecar records.

Invalid role, whole-fact provenance, insert-evidence, or manifest input raises
`pyxlog.RelationMetadataError`, a `ValueError` subclass. Looking up an unstored
relation with `relation(name)` or `evidence(name)` raises `KeyError`. Without
`pyxlog._native`, the package-level `RelationMetadataError` and
`RelationEvidence` names remain importable. The fallback metadata error still
subclasses `ValueError`; constructing the fallback `RelationEvidence` raises
`RuntimeError` because it has no native snapshot. Native evidence instances and
all session operations require the extension. Source builds that compile the
extension expose this API; for a packaged build, determine availability from that
release's notes.

#### Provenance manifest round trips

Use the paired DLPack-and-manifest API to reconstruct rows and native evidence in
another compatible session:

```python
exported = session.export_relation_with_provenance("transfer")

fresh = program.session()
restored = fresh.put_relation_from_manifest(
    "transfer",
    exported["columns"],
    exported["manifest"],
)
```

The manifest is the exact `xlog.relation-provenance` version `1` shape. Its
required top-level fields are `format`, `version`, `predicate`, `row_count`,
`metadata_present`, `roles`, and `facts`. `predicate` contains `name`, `arity`,
and the compiled `schema_sha256`. Manifest facts contain `identity`, exact
`cells`, and fixed-shape `provenance` records; they intentionally omit the
friendly `tuple`. Every dictionary level rejects missing or unknown fields.
`version`, `arity`, and `row_count` must be non-negative Python integers, not
booleans, and `metadata_present` must be an actual Python `bool`. If it is false,
both `roles` and `facts` must be empty and importing the manifest resets any
registered positional role contract.

Each exact cell contains only `type` and `hex`. Its type must match the compiled
column, and its lowercase hexadecimal value must encode exactly that scalar
type's little-endian byte width; a boolean cell is exactly `00` or `01`. Manifest
provenance records contain all six fields (`source`, `document`, `span`,
`content_hash`, `kind`, and `polarity`), using `None` for absent values. A
non-null span contains exactly `start` and `end`; both are non-negative Python
integers rather than booleans, both must be representable as `u64`, and
`start <= end`.

The schema fingerprint includes the predicate name and arity plus every compiled
column's name, scalar type, and optional source-domain sort. A fact identity
includes the predicate name and arity plus each cell's type code, byte length,
and exact bytes; it does not include provenance records. Both hashes use
domain-separated SHA-256 inputs. Fact identity is independent of row position
and role labels, and import recomputes both hashes instead of trusting the
supplied strings.

Import validates static manifest structure, compiled schema identity, and column
count before consuming a DLPack capsule. Once column import starts, all supplied
capsules are consumed before dtype, equal-column-length, manifest row-count, and
whole-fact membership validation completes. A failure at any of those stages
still leaves the target relation and evidence unchanged, but the spent source
capsules cannot be reused. Successful import consumes every column once.
Fact and record order and exact duplicates are normalized deterministically.
The DLPack columns are process-local, single-consumer ownership objects; the
manifest may be serialized as data, but it does not contain the relation columns
and is not a cross-process persistence format. Keep the exported columns alive
until import consumes them. For portable storage, use a host-serialized relation
format and treat native manifest reconstruction as a separate in-process
operation.

#### Migrating from Python-side relation evidence

The native API replaces the earlier Python helper contract. The old
`relation_schema`, `source_path`, `source_hash`, `row_hashes`, `field_hashes`,
`accepted_count`, `rejected_count`, `output_path`, `output_hash`, and
`decision_counts` keyword arguments are not accepted by
`put_relation_with_provenance`. Pass ordered `roles` and complete `facts`
instead. A per-fact source location can map to a record's `source` or `document`,
and a per-fact source digest can map to `content_hash`; XLOG derives exact fact
identities from the typed cells. Row/field hash collections, output locations and
hashes, and aggregate acceptance, rejection, and decision counters remain
application-level data rather than native whole-fact evidence. The returned
snapshot and `evidence()` payload contain native roles and facts, and unknown
named reads raise `KeyError` instead of returning an empty sidecar record.

#### Runtime controls and diagnostics

Long-running callers can submit logic or probabilistic evaluations to a
background Python worker with `evaluate_async(...)`. The returned
`AsyncEvaluation` is awaitable and also exposes `done()`, `cancel()`,
`exception()`, and `result(timeout=None)` for synchronous orchestration.

```python
handle = session.evaluate_async(memory_mb=512)
result = handle.result(timeout=30)
```

Logic outputs can be consumed as DLPack-compatible CUDA tensor chunks:

```python
for chunk in session.evaluate_stream(memory_mb=512, chunk_rows=1024):
    cols = chunk.tensors  # torch CUDA tensor views, DLPack-compatible
    print(chunk.relation_name, chunk.offset, chunk.num_rows, cols)
```

`evaluate_stream` completes the ordinary evaluation before yielding slices of
its materialized CUDA columns. It does not bound query execution memory or
produce rows before evaluation finishes. Tensor chunking requires PyTorch.

The same chunking is available from an already materialized result:

```python
result = session.evaluate()
for chunk in result.iter_query_chunks(chunk_rows=1024):
    ...
```

Per-call `memory_mb` is accepted by `CompiledLogicProgram.evaluate`,
`LogicRelationSession.evaluate`, `CompiledProgram.evaluate`, and
`CompiledProgram.evaluate_device`. A zero limit raises `ValueError`; a limit
below the provider's current tracked allocation raises `MemoryError` before the
evaluation starts. The provider-level compile-time budget remains the hard GPU
allocator budget.

Runtime progress and diagnostics are exposed as stable dictionaries:

```python
session.progress_stats()
session.memory_stats()
session.host_transfer_stats()
session.cuda_graph_stats()

program.progress_stats()
program.memory_stats()
program.host_transfer_stats()
program.cuda_graph_stats()
def neural_hot_loop_diagnostics() -> dict: ...
program.neural_hot_loop_diagnostics()
```

`memory_stats()` reports `allocated_bytes`, `memory_limit_bytes`,
`peak_memory_bytes`, and `status`. `peak_memory_bytes` is the high-water mark of
successful reservations recorded by the shared provider's memory manager. It
spans the provider lifetime (or the window after an explicit quiescent reset),
so it is not reset between evaluations or executors that reuse that provider.
It is not physical/NVML usage, and direct CUDA allocations that bypass the
manager are not included. CUDA Graph stats report
`csm_cuda_graph_captures`, `csm_cuda_graph_launches`,
`csm_cuda_graph_fallbacks`, and `csm_cuda_graph_cache_hits`. If an environment
cannot supply a given diagnostic, it reports an explicit unavailable status or
error rather than a fabricated zero.

`neural_hot_loop_diagnostics()` is the single audit surface for the neural inner
loop. (`nn/4` is a neural predicate declared with four arguments — the
classification form, which carries a list of output labels.) It reports
`post_load_dtoh_bytes`, `post_load_htod_bytes`,
`control_plane_bytes_per_iteration`, `scalar_sync_checks`, nested
`cuda_graph`, and nested `circuit_cache` diagnostics from the same runtime API.
When this runtime cannot yet provide a separate control-plane or scalar-sync
counter, the corresponding value is `None` and a `*_status` field explains why.
The top-level `pyxlog` wrapper also carries `nn/4` training lineage:

```python
program.register_network(
    "mnist_net",
    net,
    optimizer,
    checkpoint_hash="sha256:...",
    split_hashes={"train": "sha256:...", "validation": "sha256:..."},
    calibration_metrics={"ece": 0.03},
    cuda_device=0,
    influence_audit={"calibration_set": "heldout-a"},
)
program.record_nn4_influence(
    "mnist_net",
    query="addition(0, 1, 1)",
    changed_acceptance=True,
    before=False,
    after=True,
)
program.nn4_lineage()
program.neural_hot_loop_diagnostics()["nn4_lineage"]
```

The lineage payload contains `checkpoint_hash`, `split_hashes`,
`calibration_metrics`, and `cuda_device`. Its `influence_audit` object keeps
registration metadata under `registration` and copied event snapshots under
`records`; each event includes the `changed_acceptance` evidence recorded through
`record_nn4_influence(...)`. Reading named lineage or recording an event for an
unregistered network is an error.

`register_network` also accepts three keyword-only arguments that record and
check the network's typed signature. All three are available since 0.11.0:

```python
program.register_network(
    "mnist_net",
    net,
    optimizer,
    arity=2,
    arg_sorts=[3, 9],
    artifact_hash="sha256:...",
)
```

- `arity=` is the declared argument count. XLOG validates it against every `nn/4`
  declaration bound to that network name in the program rather than trusting it;
  a disagreement raises `ValueError`.
- `arg_sorts=` is a sequence of integer sort ids, one per argument. It requires
  `arity` and must have exactly that length. A `bool` element is rejected
  outright — Python's `bool` is an `int` subclass, so `True` would otherwise be
  read as sort id `1`.
- `artifact_hash=` records the checkpoint identity.

`program.network_metadata("mnist_net")` reads that back, together with what the
program itself declares:

```python
program.network_metadata("mnist_net")
# {"arity": ..., "arg_sorts": [...], "artifact_hash": ...,
#  "declared": [{"predicate": ..., "predicate_arity": ..., "input_arity": ..., "labels": [...]}]}
```

It covers classification networks only. A name declared as an embedding is
refused, because embeddings carry no registration metadata. Available since
0.11.0.

#### Epistemic evidence -> exact probability

`CompiledLogicProgram.evaluate_conditioned(prob_source, dlpack_inputs=None, memory_mb=None)`
runs a compiled epistemic program (`know` / `possible`) on the GPU and conditions an
exact probabilistic query on its accepted world view. Optional `dlpack_inputs` supplies
caller-side CUDA input relations in the same `{relation_name: [col_tensor, ...]}` format
as `evaluate(dlpack_inputs=...)`, changing the accepted world view without recompiling
the epistemic logic program. When `dlpack_inputs=None`, only facts declared in the
epistemic program's own source feed that world view.

If no world view is accepted, `evaluate_conditioned` **raises `RuntimeError`** fail-closed:

```
RuntimeError: Unsupported epistemic construct: accepted GPU world-view evidence
(probabilistic evidence requires non-empty accepted GPU final output)
```

It does **not** fall back to the unconditioned prior. This is fail-closed by
design: a conditioned query that silently became unconditioned would return a
plausible number with nothing in the result marking it as unconditioned, which is
exactly the failure the trace counters exist to prevent. To probe for the state
without catching an exception, call `epistemic_evidence()` first -- it reports
`accepted_world_views == 0` and does not raise.

```python
import pyxlog

known = pyxlog.LogicProgram.compile("""
pred fact().
pred accepted().

fact().

accepted() :- know fact().
""")

result = known.evaluate_conditioned("0.6::fact().\nquery(fact()).\n")
result.log_z_e                                       # ln(0.6) ~= -0.5108256, log P(evidence)
result.trace["gpu_conditioned_evidence_facts"]        # >= 1 when evidence conditioned the circuit
result.trace["gpu_conditioned_know_evidence_facts"]   # the `know` share of that total
result.trace["accepted_gpu_production_path_events"]   # positive observed GPU work
result.trace["gpu_exact_query_evaluations"]            # positive GPU exact execution evidence
```

When the circuit structure stays fixed and only independent fact priors change,
prepare it once and reuse the returned handle:

```python
prepared = known.prepare_conditioned(
    "0.5::target().\n0.6::fact().\nquery(target()).\nquery(fact()).\n"
)
target_var = next(
    var for var, info in enumerate(prepared.prob_var_map())
    if info.get("atom") == "target()"
)

for prior in (0.5, 0.9, 0.1):
    prepared.set_fact_probabilities({target_var: prior})
    result = prepared.evaluate()
    assert result.trace["gpu_exact_source_compiles"] == 0
    assert result.trace["gpu_exact_program_compiles"] == 0
    assert result.trace["gpu_conditioned_circuit_reuses"] == 1
    assert result.trace["gpu_conditioned_circuit_materializations"] == 1
    assert (
        result.trace["gpu_conditioned_circuit_preparation_compiles"]
        + result.trace["gpu_conditioned_circuit_disk_cache_restores"]
        + result.trace["gpu_conditioned_circuit_gpu_cache_hits"]
    ) == 1
```

`gpu_conditioned_circuit_preparation_compiles` counts actual GPU circuit
compiler invocations owned by that prepared handle: it is `1` after a fresh
compile and `0` after a verified disk-cache restoration or GPU-cache hit. The
three origin counters above are mutually exclusive for the handle's single
materialization. Every later evaluation reports zero source/program compile
deltas.

For an independent lifetime-reuse check, compare the
`gpu_conditioned_circuit_generation` and `gpu_conditioned_circuit_cache_slot`
trace pair across evaluations. It is derived from the retained exact state and
cache handle and must remain unchanged as priors are updated. The generation is
opaque and process-local; do not persist it or compare it between processes.
These reuse keys are present on every `EpistemicEvalResult`. Results returned
directly by `evaluate_conditioned()` carry zeroes for the reuse fields;
`gpu_conditioned_circuit_generation == 0` is the sentinel that no prepared
circuit identity is attached. A prepared evaluation always reports a positive
generation.

`set_fact_probabilities()` validates the complete mapping before one serialized
state change. Each variable id is its `prob_var_map()` list index. Index `0` is
unused padding with `kind == "other"`, not a mutable variable id, and only
entries with `kind == "fact"` are mutable. Annotated-disjunction choices,
compiler-introduced entries, Monte Carlo and count-lift programs, non-finite
probabilities, and values outside `[0, 1]` are rejected without a partial update.
When a mutable fact is itself fixed by accepted evidence, changing its prior keeps
the evidence assignment fixed and changes the evidence likelihood (`log_z_e`),
matching a fresh conditioned compilation at the new prior.
Evaluations and setters on the same prepared handle serialize. Coordinate access
at a higher level when an application needs an update and its following evaluation
to behave as one larger transaction.

Waiting for the prepared handle's shared native state, including in
`prob_var_map()`, releases the Python GIL. The Python dictionaries are constructed
only after the native metadata snapshot completes. A failed device write is rolled
back before `set_fact_probabilities()` returns. If that rollback also fails, the
prepared circuit is permanently invalidated: every later evaluation, gradient,
metadata read, or setter through that handle or any clone fails closed rather than
using potentially partial device weights.

On a CUDA device, conditioning `0.6::fact(). query(fact()).` on `know fact()` raises
`P(fact())` from the unconditioned `0.6` to the exact `1.0`: the epistemic layer
already accepted `fact()` into its world view before the probabilistic query ran, so
`result.log_z_e` is `ln(0.6)`, not `0.0`.

`result.log_z_e` is log P(evidence): the exact log-probability of the conditioned
evidence under the probabilistic program's distribution, computed by weighted model
counting over the compiled circuit, not the log-evidence of the whole query program.
Query probabilities are `exp(log_z_eq - log_z_e)`. When the conditioned atoms are
independent root facts it coincides with the log of the product of their priors --
measured on GPU, one known atom at prior 0.6 gives `log_z_e == ln(0.6)` and two known
atoms each at prior 0.5 give `log_z_e == ln(0.25)` -- but that is the independent-root
special case, not the definition. Evidence on a derived atom (`0.6::a(). b() :- a().`
with `know b()` gives `ln(0.6)` though `b` has no prior), on atoms sharing an ancestor,
or negated evidence all depart from the product form.

**Trace invariant.** Conditioning reached the GPU exact path when
`gpu_conditioned_evidence_facts` -- the total the engine itself validates -- is
non-zero. A direct result also requires the GPU exact, PIR/CNF, and
knowledge-compilation event counters to be positive; a prepared result instead requires
the prepared-circuit reuse counter to be positive, reports one materialization, and
identifies exactly one compile/cache origin. The four evidence classes
(`gpu_conditioned_know_evidence_facts`, `gpu_conditioned_possible_evidence_facts`,
`gpu_conditioned_not_known_evidence_facts`,
`gpu_conditioned_not_possible_evidence_facts`) decompose that total; a `possible`-only
or negated-evidence program conditions correctly with the `know` class at `0`, so
check the total rather than the `know` class alone.

`EpistemicEvalResult` carries `atoms`, `prob` and `log_prob` (DLPack capsules, like
`EvalResult`), `log_z_e`, `trace`, and optional `num_vars`, `grad_true`, and `grad_false`
DLPack capsules when `CompiledConditionedProgram.evaluate(return_grads=True)` is called.
`CompiledLogicProgram.epistemic_evidence(dlpack_inputs=None)` runs the same epistemic
program (with optional caller-supplied CUDA input relations) and returns an
`EpistemicEvidence` with the accepted-world-view counters alone (`epistemic_mode`,
`know_operator_count`, `possible_operator_count`, `accepted_candidates`,
`rejected_candidates`, `accepted_world_views`, `final_output_rows`), without touching the
probabilistic tier. When no world view is accepted, `epistemic_evidence` reports
`accepted_world_views == 0` (with `accepted_candidates` and `final_output_rows` at `0`)
rather than raising. `know_operator_count` and `possible_operator_count` are plan-level
censuses and stay non-zero even then, so the state to check is the accepted/consumed
family, not "every counter".

**Which plans are accepted.** Only single-component epistemic plans are supported;
split, stratified and WFS plans raise instead of being silently reduced. Both
epistemic modes reach this surface: FAEEL programs and non-recursive
`#pragma epistemic_mode = g91` programs both lower to a single-component epistemic
plan and condition normally. `epistemic_evidence().epistemic_mode` names the mode, and
the trace's `accepted_faeel_world_view_evidence_consumed` /
`accepted_g91_world_view_evidence_consumed` pair says which one supplied the evidence.
Only the *recursive* G91 shapes -- positive `possible` cycles that need tuple-level
compatibility -- compile to a dedicated G91-compatibility plan and are rejected at
planning.

Rejection also covers one case that reads like a false negative: an admissible
recursive modal program such as `reach(X, Z) :- reach(X, Y), know link(Y, Z).` is
reduced to ordinary recursion at compile time (the `ordinary_recursive_modal_reduction`
provenance class). The reduction erases the world-view machinery, so there is no
accepted world view left to condition on and the program is rejected as "ordinary"
despite being full of `know`. That is deliberate, not a compiler bug. A real CUDA
device is required.

### Program (Probabilistic)

Compiles and runs a probabilistic Datalog program — facts and rules annotated
with probabilities, such as `0.3::rain` — and computes query probabilities. The
`prob_engine` argument selects the inference method: `"exact_ddnnf"` compiles the
program to a Boolean circuit (a deterministic, decomposable negation normal form,
or d-DNNF) that makes exact probability and gradient computation tractable, while
`"mc"` estimates probabilities by Monte Carlo sampling.

```python
import pyxlog

# Compile with exact inference
program = pyxlog.Program.compile("""
    0.3::rain.
    0.7::sprinkler.

    wet :- rain.
    wet :- sprinkler.

    evidence(sprinkler, false).
    query(wet).
""", prob_engine="exact_ddnnf")

```

#### Host Outputs (Requires `host-io`)

When built with `--features host-io`, you can call `CompiledProgram.evaluate(...)` to get host-derived
probability outputs as device tensors (DLPack):

```python
result = program.evaluate()
import torch
prob = torch.from_dlpack(result.prob)       # f64 CUDA tensor, shape [num_queries]
log_prob = torch.from_dlpack(result.log_prob)
print(list(zip(result.atoms, prob.tolist())))  # host read for printing

# If you need a single host scalar (e.g., for logging), read it explicitly:
p0 = float(prob[0].item())  # host read
print(f"P(wet | not sprinkler) = {p0}")

# With gradients (exact engine only; per-query grad vectors are DLPack too)
result = program.evaluate(return_grads=True)
grad_true0 = torch.from_dlpack(result.grad_true[0])   # f64 CUDA tensor, shape [num_vars]
grad_false0 = torch.from_dlpack(result.grad_false[0]) # f64 CUDA tensor, shape [num_vars]
```

#### Differentiable Semirings and PyTorch Autograd (`exact_ddnnf` + `host-io`)

Exact programs also expose `CompiledProgram.evaluate_semiring(semiring="log_prob", beta=1.0, return_grads=False, memory_mb=None) -> SemiringEvalResult`
and `CompiledProgram.evaluate_semiring_with_weights(log_weights_true, log_weights_false, semiring="log_prob", beta=1.0, return_grads=False, memory_mb=None) -> SemiringEvalResult`
plus pure-Python PyTorch autograd wrappers re-exported from `pyxlog` (`pyxlog.autograd`):

- `semiring` accepts `"log_prob"` (`"logprob"`, `"wmc"`), `"max_plus"` (`"tropical_max_plus"`, `"mpe"`, `"viterbi"`), `"min_plus"` (`"tropical_min_plus"`), `"smooth_max"` (`"smoothmax"`), and `"smooth_min"` (`"smoothmin"`). Smooth variants require finite `beta > 0.0`.
- `evaluate_semiring_with_weights` takes 1D FP64 CUDA DLPack tensors or float sequences of length `max_var + 1` (matching `len(prob_var_map())`, indexing `1..=max_var` with unused slot `0`) and atomically restores static circuit weights on completion or error.
- `pyxlog.parse_semiring_spec(semiring, beta=1.0) -> (canonical_name, beta)` validates and canonicalizes a semiring specification.
- `pyxlog.SemiringAnnealingSchedule(beta_start=1.0, beta_end=16.0, total_steps=1000, mode="exponential")` computes `beta_at(step)` (`"exponential"` or `"linear"`).
- `pyxlog.SemiringCircuitLayer(program, *, semiring="log_prob", beta=1.0, query_index=0, schedule=None)` wraps `evaluate_semiring_with_weights(..., return_grads=True)` in a DLPack `torch.autograd.Function` forwarding caller-supplied `log_weights_true`/`log_weights_false` tensors with `set_semiring(...)` and `step_annealing(step)`.

```python
from pyxlog import SemiringAnnealingSchedule, SemiringCircuitLayer

sr = program.evaluate_semiring(semiring="smooth_max", beta=4.0, return_grads=True)
cond = torch.from_dlpack(sr.conditional_values)      # f64 CUDA tensor, shape [num_queries]
grad_t0 = torch.from_dlpack(sr.grad_true[0])         # f64 CUDA tensor, shape [num_vars]

layer = SemiringCircuitLayer(
    program,
    semiring="smooth_max",
    query_index=0,
    schedule=SemiringAnnealingSchedule(beta_start=1.0, beta_end=32.0, total_steps=500),
)
```

Calling `evaluate_semiring` on a Monte Carlo (`prob_engine="mc"`) program raises `ValueError`.

#### Monte Carlo Inference (Device-Only)

For device-result workflows, prefer `CompiledProgram.evaluate_device(...)`: result
buffers stay on the GPU, while the runtime may still observe its bounded terminal
status and convergence summary.
The optional `samples`, `seed`, `confidence`, `sampling_method`, and
`max_nonmonotone_iterations` arguments override the corresponding source pragmas only
when supplied. When an argument is omitted, Python uses `#pragma prob_samples`,
`prob_seed`, `prob_confidence`, `prob_method`, or
`prob_max_nonmonotone_iterations`; if neither layer supplies a value, the documented
language default applies. This is the same source-then-explicit-override precedence as
the CLI. Supplying any of these Monte Carlo options, or `allow_cpu_oracle=True`, to an
exact-engine `evaluate(...)` call is an error; the binding does not silently ignore them.

```python
program = pyxlog.Program.compile(source, prob_engine="mc")

device_result = program.evaluate_device(
    samples=10000,
    seed=42,
    confidence=0.95,
)

import torch
query_counts = torch.from_dlpack(device_result.query_counts)       # int32 CUDA tensor, shape [num_queries]
evidence_count = torch.from_dlpack(device_result.evidence_count)   # int32 CUDA tensor, shape [1]
print(device_result.total_samples, device_result.seed, device_result.confidence)
```

#### Monte Carlo Inference (Host Outputs, Requires `host-io`)

When built with `--features host-io`, `CompiledProgram.evaluate(...)` computes probabilities and
confidence intervals and uploads them as device tensors (DLPack):

```python
program = pyxlog.Program.compile(source, prob_engine="mc")

result = program.evaluate(
    samples=10000,
    seed=42,
    confidence=0.95
)

import torch
prob = torch.from_dlpack(result.prob)
stderr = torch.from_dlpack(result.stderr)
ci_low = torch.from_dlpack(result.ci_low)
ci_high = torch.from_dlpack(result.ci_high)
print(f"P(query) = {float(prob[0].item())} ± {float(stderr[0].item())}")  # host reads
print(f"95% CI: [{float(ci_low[0].item())}, {float(ci_high[0].item())}]") # host reads
```

### Experimental Arrow C Device Interop (Feature `arrow-device-import`)

These helpers bridge XLOG's DLPack columns to Apache Arrow's C Device interface —
a standard for sharing columnar data that already lives on a device (GPU) —
without host copies. When built with `--features arrow-device-import`, `pyxlog`
exposes:

- `pyxlog.export_arrow_device(...) -> PyCapsule` (name `arrow_device_array`)
- `pyxlog.import_arrow_device(...) -> (dlpack_tensors, names, num_rows)`

This is experimental and currently rejects nulls; import does not yet support bit-packed
`Bool`.

### JointConstraintCarrier (joint constraint solving)

`pyxlog.JointConstraintCarrier` picks one label per entity subject to pairwise
constraints using GPU kernels. Its result buffers are handed back as DLPack
capsules so the caller can consume them on CUDA. This output handoff alone does
not establish ZERO TRANSFER for the solve. Available since 0.11.0.

```python
import pyxlog

carrier = pyxlog.JointConstraintCarrier(
    device=0,
    entities=1024,
    domain_lanes=4,
    candidates=16,
    labels=8,
    fuel_limit=1_000_000,
)
carrier.register_schema(catalog_sha, pyxlog.SOLVER_ABI_IDENTITY)
carrier.bind_signatures(head_masks, tail_masks)

carrier.solve_label_feasibility(abstain_label=7)
carrier.solve_label_map_top2()
carrier.solve_components_exact(comp_offsets, comp_indices)

buffer = carrier.export_buffer("map_results") # zero-copy DLPack capsule
print(carrier.fuel_spent)                     # property, not a call
```

- `register_schema(catalog_sha, solver_identity)` must be given
  `pyxlog.SOLVER_ABI_IDENTITY` — a module-level string naming the solver ABI this
  build speaks — so a carrier cannot be driven by a mismatched client.
- `bind_signatures(head_masks, tail_masks)` must run before any solve.
- `note_producer_stream(...)` and `note_consumer_stream(...)` perform the CUDA
  stream handoff when the buffers cross into or out of another library's stream.
- `fuel_spent` is a read-only property reporting how much of `fuel_limit` the
  solves consumed.

Every precondition is enforced, not assumed: a violated one raises
`pyxlog.CarrierRefused`, and running out of `fuel_limit` raises
`pyxlog.SolverResourceExhausted`. See [Error Handling](#error-handling).

### Standalone GPU MaxSAT (`solve_wcnf` and `solve_maxsat`)

`pyxlog.solve_wcnf(source, *, device=0, memory_mb=1024, timeout_ms=None, max_conflicts=0, max_learned_clauses=65536, max_learned_lits=524288, max_proof_u32=2097152)`
and `pyxlog.solve_maxsat(instance, *, ...)` expose `xlog-solve`'s standalone GPU
weighted partial MaxSAT solver (`GpuMaxSatSolver`), combining Wallace-tree binary-adder
pseudo-Boolean encoding with stratified core-guided OLL/RC2 search and GPU
`sat_cdcl_solve_assumptions` UNSAT-core extraction.

```python
import pyxlog

res = pyxlog.solve_maxsat(
    {
        "hard": [[1, 2]],
        "soft": [{"weight": 5, "lits": [-1]}, {"weight": 2, "lits": [-2]}],
    },
    device=0,
)
assert res["status"] == "optimal"
assert res["cost"] == 2
assert res["assignment"] == [False, True]
```

Both functions return a dictionary with keys `status` (`"optimal"`, `"feasible"`,
`"unsat"`, or `"unknown"`), `cost`, `lower_bound`, `upper_bound`, `num_vars`,
`assignment` (`list[bool] | None`), `conflicts`, `sat_calls`, and `elapsed_ms`.

## Term Embeddings

The `register_embedding` / `forward_embedding` API enables explicit PyTorch-side embedding training
through the logic program. Embedding predicates use the label-free `nn/3`
declaration form (a neural predicate declared with three arguments and no output
label list).

### Embedding Registration

```python
program = pyxlog.Program.compile("""
    nn(entity_embed, [X], E) :: embed(X, E).
""")

# Trainable nn.Embedding — autograd graph preserved
embedding = torch.nn.Embedding(100, 64).cuda()
program.register_embedding("entity_embed", embedding, trainable=True)

# Frozen torch.Tensor — detached at registration, no gradient flow
weights = torch.randn(100, 64).cuda()
program.register_embedding("entity_embed", weights, trainable=False)
```

### Forward Lookup

```python
# Returns [n, dim] tensor on same device as embedding
vectors = program.forward_embedding("entity_embed", [0, 5, 42])

# For trainable nn.Embedding: vectors.requires_grad == True
# For frozen torch.Tensor: vectors.requires_grad == False
```

### Cross-Registration Validation

- Embedding declarations (`nn/3`, no labels) reject `register_network()` — error directs to `register_embedding()`
- Classification declarations (`nn/4`, with labels) reject `register_embedding()` — error directs to `register_network()`
- Same network name as both embedding and classification → compile-time error

### Constraints

- `trainable=True` requires `nn.Embedding`; raw `torch.Tensor` with `trainable=True` raises `ValueError`
- Raw tensors with `requires_grad=True` are detached at registration (frozen contract enforced)
- Integer IDs only (symbol/string lookup keys deferred)
- Optimizer ownership is user-managed; classification-network optimizer helpers
  do not cover embeddings
- Inference through rules (dot/cosine evaluation, grounded query API) is
  deferred to future embedding-rule integration

---

## Training Loop API (Neural-Symbolic)

For neural-symbolic training with neural predicates (`nn/k` — a predicate backed
by a neural network), `Program` exposes loss computation, optimizer stepping,
gradient clipping, learning-rate control, and batched training loops, in addition
to the single-query `forward_backward*` helpers.

### Loss computation

The `nll_loss*` helpers compute a negative log-likelihood (NLL) loss — the
standard training objective that penalizes low predicted probability for the
target answer.

```python
loss = program.nll_loss("addition(0, 1, 7)")
loss = program.nll_loss_batch(queries)
loss = program.nll_loss_mean(queries)

loss_t = program.nll_loss_tensor("addition(0, 1, 7)")
batch_t = program.nll_loss_batch_tensor(queries)
avg_loss = program.evaluate_loss(queries)
```

### External Consumer Bridge Helpers

These helpers keep a four-valued evidence model (Belnap logic) in the Python/ML
layer: each candidate carries separate `pro` (evidence for), `contra` (evidence
against), and `quarantine` (held-out) scores. The GPU structural kernels never see
those channels. The helper surfaces operate on PyTorch tensors and preserve
autograd unless the caller explicitly detaches inputs.

```python
top = program.deterministic_topk(scores, k=4)
stats = program.neural_cache_stats()

terms = program.belnap_loss(
    pro=pro_scores,
    contra=contra_scores,
    quarantine=quarantine_scores,
    pro_reward=1.0,
    contra_penalty=2.0,
    quarantine_penalty=0.5,
)

semantic = program.semantic_loss_tensor(violations, weight=1.5)
mse = program.mse_loss_tensor(pred, target)
info = program.infoloss_tensor(prob)
```

`deterministic_topk(...)` resolves ties by lower input index. `neural_cache_stats()`
reports circuit-cache size, hit/miss counters, template compile count,
query-signature cache size, and registered-network cache/top-k/deterministic
configuration. `belnap_loss(...)` returns a dictionary containing `loss`,
`pro_reward`, `contra_penalty`, `quarantine_penalty`, `cfr_regret_proxy`, and
the formula string.

Registered-network output modes reuse the existing `register_network(..., k=N,
det=True)` configuration. `forward_backward_tensor(...)`,
`forward_backward(...)`, and batched neural-query training apply the configured
stable top-k or deterministic top-1 mode before NLL loss and cached circuit
probability import. Deterministic mode picks a single hard top-1 value on the
forward pass, then routes gradients straight through the selected probability on
the backward pass (a straight-through estimator, so the discrete choice still
trains).

### Optimizer and scheduler control

```python
program.zero_grad()
program.optimizer_step()
program.clip_grad_norms(max_norm=1.0)

program.scheduler_step()
program.scheduler_step(network_name="mnist_net")

lr = program.get_lr("mnist_net")
program.set_lr("mnist_net", 1e-4)
```

### Batched training epoch

```python
stats = program.train_epoch(queries, batch_size=32, max_grad_norm=1.0)
stats = program.train_epoch_tensor(queries, batch_size=32, max_grad_norm=1.0)
```

### Profiling

```python
profile = program.warmup_breakdown()
```

---

## ILP Training (dILP Beta)

The `pyxlog.ilp` subpackage provides differentiable ILP (Inductive Logic
Programming): it learns Datalog rules from labeled positive and negative examples
by gradient descent, treating rule choice as something that can be optimized like
neural weights. This surface is beta.

### Training API

```python
from pyxlog.ilp import train_only, train_and_promote, TrainConfig, LearnedArtifact

# Define a learnable program
source = """
    edge(1, 2). edge(2, 3). edge(3, 4). edge(4, 5).
    learnable(W) :: reach(X, Y) :- bL(X, Z), bR(Z, Y).
"""
pos = [("reach", [1, 3]), ("reach", [2, 4])]
neg = [("reach", [1, 1])]

# Configure training
config = TrainConfig(
    step_budget_per_attempt=150,   # steps per attempt
    max_attempts=5,                # multi-start attempts
    tau_start=2.0,                 # initial temperature
    tau_floor=0.05,                # minimum temperature
    seed=42,                       # reproducibility
)

# Train only; strict_gpu_native=True is the default.
strict_result = train_only(source, "W", pos, neg, config)

# Explicit host summary, outside any measured resident interval.
result = strict_result.export_compat_result()
print(result.converged, result.discovered_rule)

# Promotion uses host-side validation and requires this explicit mode.
config = TrainConfig(
    strict_gpu_native=False, check_ambiguity=True, max_novel_rate=0.05
)
promotion = train_and_promote(source, "W", pos, neg, config)
print(promotion.status)  # inspect the actual gate outcome
```

This promotion example supplies no held-out sets. Even if training converges and
the ordinary gates pass, that call returns `MANUAL_REVIEW_REQUIRED`, not
`PROMOTED`; provide separate held-out examples for automatic promotion.

Default training returns `StrictTrainResult`, with device-owned learned state.
Host convergence, precision/recall and JSON persistence require explicit export.
`train_and_promote` rejects `strict_gpu_native=True`; its host validation gates
are not part of a strict resident training interval. A finite training budget
does not guarantee convergence or promotion.

### Artifact Persistence

```python
# Materialize a persistable host artifact after strict training.
artifact = strict_result.artifact.export_compat_artifact()
artifact.save("artifact.json")

# Load with hash verification
loaded = LearnedArtifact.load("artifact.json", verify_hash=True)
print(loaded.discovered_rule)
print(loaded.logits)
```

### TrainConfig Fields

| Field | Default | Description |
|-------|---------|-------------|
| `global_step_limit` | 1000 | Total gradient-step limit across attempts |
| `step_budget_per_attempt` | 150 | Max gradient steps per attempt |
| `max_attempts` | 5 | Multi-start attempts |
| `tau_start` | 2.0 | Initial Gumbel-softmax temperature |
| `tau_floor` | 0.05 | Minimum temperature |
| `plateau_window` | 10 | Window for temperature plateau detection |
| `plateau_threshold` | 0.01 | Progress threshold for a plateau |
| `warmup_increment` | 0.3 | Temperature increase during warmup |
| `trap_disc_threshold` | 0.85 | Discreteness threshold for trap detection |
| `trap_progress_window` | 15 | Window for trap-progress tracking |
| `entropy_weight_start` | 0.1 | Initial entropy regularization coefficient |
| `entropy_weight_end` | 0.0 | Final entropy regularization coefficient |
| `random_reserve_fraction` | 0.2 | Retained configuration field; not consumed by the trainer |
| `narrowing_top_fraction` | 0.5 | Retained configuration field; not consumed by the trainer |
| `max_mined_negatives` | 0 | Maximum additional mined negative examples |
| `max_active_rules` | 32 | Sparse active-rule limit |
| `allow_recursive_candidates` | False | Enable body-references-head candidates |
| `check_ambiguity` | False | Run ambiguity scan on convergence |
| `exhaustive_ambiguity` | False | Request exhaustive ambiguity checking |
| `max_novel_rate` | 0.0 | Max fraction of novel (non-example) derivations |
| `protected_relations` | `()` | Relations protected during promotion |
| `holdout_strategy` | `"kfold"` | Holdout-validation strategy |
| `holdout_threshold` | 0.95 | Required holdout score |
| `holdout_folds` | 5 | Number of holdout folds |
| `typed_schema_required` | False | Require typed predicate schemas |
| `waiver_untyped` | False | Explicit untyped-schema waiver |
| `debug_dense_mask` | False | Force dense mask backend (for parity testing) |
| `seed` | None | Random seed for reproducibility |
| `deterministic` | False | Request deterministic training configuration |
| `strict_gpu_native` | True | Require the native backend's strict GPU path |
| `device` | 0 | CUDA device index |
| `memory_mb` | 512 | GPU memory limit |
| `telemetry_level` | 0 | Telemetry verbosity |
| `max_telemetry_steps` | 1000 | Retained configuration field; not consumed by the trainer |
| `telemetry_sink` | None | Retained path metadata; does not create a telemetry writer |
| `persist_telemetry` | False | Include telemetry when persisting an artifact |
| `telemetry_persist_limit` | 100 | Maximum persisted telemetry entries |
| `max_numeric_failures` | 3 | Numerical-failure limit |

Strict mode rejects CUDA-unavailable execution, host negative mining
(`max_mined_negatives > 0`), telemetry collection (`telemetry_level > 0`), dense
masks and recursive candidates. `strict_gpu_native` enforces the provider's
device-to-host restrictions; it is not a measurement of every transfer by Python,
PyTorch or an external model.

The temperature fields (`tau_start`, `tau_floor`) control a Gumbel-softmax
relaxation — a technique that makes discrete rule choices differentiable so they
can be trained by gradient descent. Training starts hot (`tau_start`, soft and
exploratory) and anneals toward `tau_floor` (sharp, near-discrete). Strict mode
uses a fixed linear schedule over the original attempt budget. Plateau and trap
controls belong to the compatibility trainer's adaptive schedule.

### Result Types

```python
# Default strict result
strict_result.attempt_count        # int
strict_result.total_steps          # int
strict_result.single_attempt       # bool
strict_result.winner_candidate_id  # int | None
strict_result.discovered_rule      # str | None
strict_result.artifact             # StrictLearnedArtifact
strict_result.strict_gpu_native    # True
strict_result.compat_materialized  # False

# Explicitly exported TrainResult, or training with strict_gpu_native=False
result = strict_result.export_compat_result()
result.converged          # bool
result.discovered_rule    # str | None
result.attempt_count      # int
result.total_steps        # int
result.precision          # float
result.recall             # float
result.holdout_f1         # float | None
result.artifact           # LearnedArtifact

# PromotionResult
promotion.status          # PromotionStatus (PROMOTED, GATE_FAILED, etc.)
promotion.gates           # list[GateResult]
promotion.novel_count     # int | None
promotion.novel_rate      # float | None
promotion.committed_source # str | None
promotion.rule_inventory  # RuleInventory | None
```

### External Consumer Diagnostics

These helpers package the ILP audit surface for downstream applications ("external
consumers") as reusable pyxlog utilities:

`CudaExecutionAudit` observes selected Python/Torch calls and explicitly recorded
events. It does not measure native CUDA transfers; a caller's
`device_resident=True` assertion is not residency evidence. The numerical
`compute_transfer_diagnostics` helper reports prediction metrics across domains,
not host/device transfer counts. Neither utility certifies native ZERO TRANSFER
or replaces a complete measured GPU run.

```python
from pyxlog.ilp.neurosymbolic import (
    NeuroSymbolicTrainingConfig,
    train_neurosymbolic_program,
)
from pyxlog.runtime_audit import CudaExecutionAudit
from pyxlog.transfer_diagnostics import PredictionRecord, compute_transfer_diagnostics

trained = train_neurosymbolic_program(
    source,
    networks={"ranker": model},
    examples=rows,
    config=NeuroSymbolicTrainingConfig(steps=16),
)
inventory = trained.learned_rule_inventory

with CudaExecutionAudit(forbid_host_materialization=True) as audit:
    scores = model(batch)
    audit.record_nn4_scores("ranker", scores, device_resident=True)

diagnostics = compute_transfer_diagnostics(
    [PredictionRecord(domain="d0", variant="clean", y_true=1, y_pred=1)],
    required_domains=("d0",),
    required_variants=("clean",),
)
assert diagnostics.passed
```

A `NeuralBodySpec` carries an opt-in `train_phi_gradient` flag, default `False`.
Left at the default, the entity features φ(x) are detached on the training
upload, and the uploaded values are byte-identical to earlier releases. Set it to
`True` to leave φ(x) attached, so gradients flow back into whatever produced the
features (backbone coupling). Only the autograd linkage changes — never the
values that are uploaded. Available since 0.12.0.

`train_and_promote(...)` accepts transfer-audit metadata through
`training_fold`, `held_out_domains`, `base_kernel_checksum_before`, and
`base_kernel_checksum_after`. The returned `PromotionResult.rule_inventory`
records those values with selected and rejected clauses, scores, and gate
outcomes.

### Device Query APIs

For GPU-native ILP workflows, `CompiledIlpProgram` exposes device-resident query
helpers (results stay on the GPU) alongside the existing host-returning helpers:

```python
import torch

prog = pyxlog.IlpProgramFactory.compile(source, device=0, memory_mb=512)

# Device membership: bool CUDA tensor, one row per queried fact.
mask = torch.from_dlpack(
    prog.batch_fact_membership_device("edge", [[1, 2], [9, 9], [2, 3]])
)
assert mask.device.type == "cuda"
assert mask.dtype == torch.bool

# Device tagged credit: CSR-style CUDA outputs.
credit = prog.batch_tagged_credit_device("reach", [[1, 3], [2, 4]])
row_offsets = torch.from_dlpack(credit.fact_row_offsets)   # int32 CUDA tensor
entry_indices = torch.from_dlpack(credit.entry_indices)    # int32 CUDA tensor
entry_i = torch.from_dlpack(credit.entry_i)                # int32 CUDA tensor
entry_j = torch.from_dlpack(credit.entry_j)                # int32 CUDA tensor
entry_k = torch.from_dlpack(credit.entry_k)                # int32 CUDA tensor
```

Contract notes (CSR here means compressed sparse row — a compact layout that
stores per-row offsets plus a flat list of entries):

- `batch_fact_membership()` and `batch_tagged_credit()` remain available for host-materialized Python outputs
- `batch_fact_membership_device()` returns a DLPack bool tensor on CUDA
- `batch_tagged_credit_device()` returns CSR-style device outputs:
  `fact_row_offsets`, `entry_indices`, `entry_i`, `entry_j`, `entry_k`
- The device query path avoids semantic-loop device-to-host transfers; inspect
  `host_transfer_stats()` / `reset_host_transfer_stats()` when enforcing that contract in tests
- Unsigned metadata/count tensors are exported as DLPack `int32` for broad framework compatibility

### Bounded Exact Induction API

Bounded exact induction searches a bounded space of candidate rules and scores
each one exactly on the GPU, rather than optimizing rule choice by gradient
descent. `pyxlog.ilp.induce_exact(..., backend="native")` is the GPU-native
scorer. The public entry point returns an `ExactInductionResult` containing
`ScoredCandidate` rows grouped by join shape (topology): `chain`, `star`,
`fanout`, then `fanin`.

```python
from pyxlog.ilp import induce_exact

result = induce_exact(
    prog,
    head_relation="p_A",
    candidate_relations=["p_B", "p_C", "p_D"],
    positive_arg0=pos_a0,
    positive_arg1=pos_a1,
    negative_arg0=neg_a0,
    negative_arg1=neg_a1,
    k_per_topology=2,
    deterministic=True,
    backend="native",
)
```

The native backend scores each topology independently in one batched CUDA
pass, selects top-K on device, and downloads one compact selected-row allocation
for a nontrivial call. Empty candidates, zero positives or zero K skip that export.
The complete call therefore is not a ZERO TRANSFER operation. The Python reference
requires `XLOG_ALLOW_PYTHON_ILP_REFERENCE=1` and can be used for parity checks with
`backend="python", strict_per_topology=True`; leaving `strict_per_topology`
at its default preserves legacy prototype behavior and is not semantically
equivalent to native scoring.

Exact induction accepts pair relations whose two columns share one of these
scalar types: `u64`, `u32`, or `symbol`. For the `chain` topology, `ilp_exact.cu`
accelerates large relations with a per-block 16,384-bit Bloom filter, a 4-tier
lock-free 1,024-slot shared hash join, and ascending `R`-match caching
(`XLOG_ILP_EXACT_CHAIN_SMEM`, `XLOG_ILP_EXACT_CHAIN_SMEM_MIN_ROWS`). Generated
`ilp_exact.portable.ptx` and `.cubin` files are packaged build artifacts, not
checked-in source files.

#### Bounded Exact N-ary Induction (`induce_exact_nary_native` / `pyxlog.ilp.induce_exact_nary`)

`CompiledIlpProgram.induce_exact_nary_native(head_relation, candidate_relations, positives, negatives=None, max_body_atoms=2, max_join_vars=1, max_patterns=10_000, max_traversal_nodes=1_000_000, k=10) -> dict`
(and the convenience wrapper `pyxlog.ilp.induce_exact_nary(prog, ...)`) exposes the native
GPU bounded exact n-ary rule induction engine (`xlog_induce::induce_exact_nary`) for head
arities `1..=8`, multi-atom bodies, and canonical existential join variables.
`candidate_relations` accepts either relation names loaded in the program store or inline
`(name, columns)` pairs, and `positives` / `negatives` accept CUDA DLPack `u64` column
tensor(s) or host integer row tuples. Returns a deterministic dictionary with
`candidates` (each reporting `head_relation`, `head_rel_idx`, `body_rel_idxs`,
`body_relations`, `pattern`, `rule_text`, `positives_covered`, `negatives_covered`,
`local_rank`, `next_positives_covered`, `next_negatives_covered`, and `tie_class_size`)
plus `total_scored`, `candidate_count`, `positive_count`, and `negative_count`.

#### Differentiable Soft-ILP (`induce_soft_native`, `evaluate_soft_ensemble_vjp`, `fit_soft_rule_ensemble`)

`CompiledIlpProgram.induce_soft_native(head_relation, candidate_relations, positive_arg0, positive_arg1, negative_arg0=None, negative_arg1=None, semantics="noisy_or", beta=1.0, k_per_topology=2) -> dict`
scores all `4 * C * C` candidate two-body rules on GPU (`ilp_soft_score_f64`) over
continuous probabilistic binary relations `(name, arg0_u64, arg1_u64, prob_f64)`.
Supported `semantics` are `"noisy_or"`, `"godel"`, and `"smooth_max"` (finite
`beta > 0.0`). Each ranked entry in `result["candidates"]` reports `topology`,
`head_relation`, `left_relation`, `right_relation`, `expected_positives`,
`expected_negatives`, `soft_precision`, `soft_recall`, `soft_f1`, `mean_bce`, and
`local_rank`.

For end-to-end differentiable rule-ensemble training and neural perception VJP
backpropagation, both `CompiledIlpProgram` and top-level `pyxlog` expose:

- `evaluate_soft_ensemble_and_grads(relations, queries, rules, rule_logits, *, semantics="noisy_or", beta=10.0, l1_penalty=0.0, return_dlpack_grads=False)` —
  evaluates a weighted Noisy-OR ensemble of soft two-body rules and returns exact
  reverse-mode gradients with respect to rule weights, rule logits, and input fact
  probabilities (`grad_fact_probs`, exported as CUDA DLPack tensors when
  `return_dlpack_grads=True`).
- `evaluate_soft_ensemble_vjp(relations, query_pairs, rules, rule_logits, upstream_grad_pred, *, semantics="noisy_or", beta=10.0, l1_penalty=0.0, return_dlpack_grads=False)` —
  propagates an arbitrary upstream cotangent `dL/dpred[q]` into rule and input-fact
  gradients without requiring BCE supervision labels.
- `fit_soft_rule_ensemble(relations, queries, rules, *, initial_logits=None, semantics="noisy_or", beta=10.0, learning_rate=0.05, steps=100, l1_penalty=0.0)` —
  optimizes ensemble rule logits with Adam over smoothed BCE + L1 penalty.

See [Bounded exact induction and soft-ILP](/neural/exact-induction) for full runnable
examples.

### Sparse Mask APIs

A rule mask selects which candidate rules are active during training. Sparse mask
setters let you pass only the selected candidates instead of a full dense vector.
`CompiledIlpProgram` exposes two:

- `set_rule_mask_sparse(name, candidate_ids, soft_probs, budget, allow_recursive=False)`
  is the legacy compatibility path. Rust receives the full candidate soft-probability vector and
  ranks it internally.
- `set_rule_mask_sparse_selected(name, selected_candidate_ids, selected_soft_probs, allow_recursive=False)`
  is the preferred inner-loop path. Python/Torch performs ranking on CUDA, then Rust consumes only
  the selected subset and preserves that order as the sparse active-rule list.

Prefer the selected-candidate path when you need zero device-to-host transfer on
the provider side during mask setup.

### GPU-Native Contract

For Python consumers that need an auditable GPU-native ILP inner loop, the intended contract is:

- Zero provider-tracked device-to-host transfer inside the semantic loop:
  `set_rule_mask_sparse_selected(...)`,
  `batch_fact_membership_device(...)`,
  `batch_tagged_credit_device(...)`,
  and `compute_ilp_loss_grad_gpu(...)`
- Metadata/control-plane reads may still occur behind public runtime/provider helpers such as
  cached row-count access; these are not relation-column materializations
- Compatibility paths that are not suitable for a strict GPU-native inner loop:
  `set_rule_mask_sparse(...)`,
  `batch_fact_membership(...)`,
  `batch_tagged_credit(...)`,
  and any host-output API gated behind `host-io`
- Use `host_transfer_stats()` / `reset_host_transfer_stats()` to audit the provider-tracked
  transfer behavior of the chosen path

These guarantees concern the named provider's device-to-host counters. They do
not establish end-to-end ZERO TRANSFER: Python-list query inputs still need
uploading, and transfers by an external model or library require their own
measurement over the same interval.

---

## DLPack integration

XLOG accepts CUDA-backed DLPack producer objects and returns single-consumer
capsules. Transient input imports and framework wrapping of query-result capsules
are zero-copy. Persistent relation replacement takes an owned device-to-device
snapshot, and stored-relation export leaves a device-to-device clone in the
session before transferring the exported allocation. Compatible CUDA-backed
producers include:

- PyTorch
- CuPy
- JAX
- TensorFlow
- Any CUDA-backed DLPack-compatible library

### Input via DLPack

Your producer's `__dlpack_device__()` must return an exact two-item tuple
`(device_type, device_id)`. The device type accepts an integer enum such as
PyTorch's CUDA tag, or another `int` instance with value `2`; `bool` is rejected.
The device id must be an exact Python `int` in `0..=2147483647` and match the
selected native device. XLOG reads the integer payload without calling custom
`__int__` or `__index__` methods. This device-specific reader does not relax
general metadata validation or replace validation of the actual DLPack capsule.

```python
import torch
import pyxlog

# Create GPU columns
edge_a = torch.tensor([1, 2, 3], device="cuda", dtype=torch.int32)
edge_b = torch.tensor([2, 3, 4], device="cuda", dtype=torch.int32)

# Pass as input (relation name -> sequence of columns)
program = pyxlog.LogicProgram.compile(source)
result = program.evaluate(dlpack_inputs={"edge": [edge_a, edge_b]})
```

### Output via DLPack

```python
result = program.evaluate()

# Convert to PyTorch
import torch
for q in result.queries:
    cols = [torch.from_dlpack(t) for t in q.tensors]

# Convert to CuPy
import cupy
for q in result.queries:
    cols = [cupy.from_dlpack(t) for t in q.tensors]
```

### dlpack_roundtrip helper

`dlpack_roundtrip` sends a CUDA tensor into XLOG and returns it as a fresh DLPack
capsule — a quick way to verify zero-copy interop end to end. All three arguments are
required:

```python
import torch
from pyxlog import dlpack_roundtrip

tensor = torch.arange(8, dtype=torch.int32, device="cuda")
capsule = dlpack_roundtrip(tensor, device=0, memory_mb=1024)
restored = torch.from_dlpack(capsule)
assert torch.equal(tensor, restored)
```

## Compile Options

### LogicProgram.compile()

```python
program = pyxlog.LogicProgram.compile(
    source,                    # str: Datalog source code
    device=0,                  # int: CUDA device index
    memory_mb=32768,          # int: GPU memory limit in megabytes
)
```

### Program.compile() (Probabilistic)

```python
program = pyxlog.Program.compile(
    source,                    # str: Probabilistic Datalog source
    prob_engine=None,          # Optional[str]: explicit "exact_ddnnf"/"mc" override;
                               # otherwise use #pragma prob_engine, then exact_ddnnf
    device=0,                  # int: CUDA device index
    memory_mb=32768,          # int: GPU memory limit in megabytes
)
```

## Result Objects

### Deterministic Results

```python
result = program.evaluate()

result.queries             # list[LogicQueryResult]
result.queries[0].tensors  # list[PyCapsule] (DLPack), one per column
result.queries[0].columns  # list[str]
result.queries[0].num_rows # int
result.queries[0].is_true  # bool
```

### Probabilistic Results

```python
result = program.evaluate()  # requires host-io
result.atoms         # list[str]: query atoms (stringified)
result.prob          # PyCapsule: DLPack f64 vector of probabilities (len = num_queries)
result.log_prob      # PyCapsule: DLPack f64 vector of log-probabilities (len = num_queries)
result.num_vars      # int: number of CNF variables in the compiled program
result.log_z_e       # Optional[float]: exact log-evidence log Z_E (None for Monte Carlo)

# Exact-only, independent of return_grads: what each CNF variable stands for.
# Length equals result.num_vars, i.e. the encoder's variable capacity, so entry i lines up
# with grad_true/grad_false position i when return_grads=True. Index 0 and every slot that
# holds no assigned variable are padding ("other"); the length is NOT a count of random vars.
# "choice" entries carry both "probs" (the disjunction's declared, marginal probabilities —
# display context only) and "prob" (the conditional Bernoulli parameter actually assigned to
# this variable's weight; use prob*(1-prob), not probs[choice_index]*(1-probs[choice_index]),
# as the grad_true/grad_false Jacobian). Raises ValueError for MC programs and for exact
# programs compiled through the GPU count-lift fast path (no CNF encoding is built there).
program.prob_var_map() # list[dict]: {"kind": "fact"|"choice"|"other", ...} per CNF variable

# Exact-only (when return_grads=True):
result.grad_true     # Optional[list[PyCapsule]]: per-query DLPack f64 vector (len = num_vars)
result.grad_false    # Optional[list[PyCapsule]]: per-query DLPack f64 vector (len = num_vars)

# Monte Carlo only:
result.stderr        # Optional[PyCapsule]: DLPack f64 vector (len = num_queries)
result.ci_low        # Optional[PyCapsule]: DLPack f64 vector (len = num_queries)
result.ci_high       # Optional[PyCapsule]: DLPack f64 vector (len = num_queries)
result.samples       # Optional[int]
result.evidence_samples # Optional[int]
result.seed          # Optional[int]
result.confidence    # Optional[float]

# Differentiable semiring evaluation (exact_ddnnf + host-io):
sr = program.evaluate_semiring(semiring="smooth_max", beta=4.0, return_grads=True)
sr.semiring            # str: canonical semiring name
sr.beta                # float: inverse temperature (1.0 when unused)
sr.atoms               # list[str]: query atoms
sr.evidence_value      # float: semiring evidence value
sr.joint_values        # PyCapsule: DLPack f64 vector (len = num_queries)
sr.conditional_values  # PyCapsule: DLPack f64 vector (len = num_queries)
sr.num_vars            # int: number of CNF variables
sr.grad_true           # Optional[list[PyCapsule]]: per-query DLPack f64 vector (when return_grads=True)
sr.grad_false          # Optional[list[PyCapsule]]: per-query DLPack f64 vector (when return_grads=True)
```

### Device-Only MC Results

```python
device_result = program.evaluate_device(...)
device_result.query_counts    # PyCapsule: DLPack int32 vector (len = num_queries)
device_result.evidence_count  # PyCapsule: DLPack int32 vector (len = 1)
device_result.total_samples   # int
device_result.seed            # int
device_result.confidence      # float
```

## Error Handling

Python exceptions are raised for errors:

```python
try:
    session.put_relation_with_provenance(
        "transfer", columns, roles=roles, facts=facts
    )
except pyxlog.RelationMetadataError as e:
    print(f"Relation metadata rejected: {e}")
except KeyError as e:
    print(f"Stored relation not found: {e}")
except ValueError as e:
    print(f"Invalid input: {e}")
except RuntimeError as e:
    print(f"XLOG error: {e}")
```

`relation(name)` and `evidence(name)` use `KeyError` for an unstored relation.
`export_relation_with_provenance(name)` uses `ValueError` for the same condition.

The joint-constraint carrier raises two exceptions of its own, both
`RuntimeError` subclasses, available since 0.11.0:

- `pyxlog.CarrierRefused` — every typed refusal: a schema or ABI mismatch, a
  zero-capacity dimension, use before `register_schema`, rebinding already-bound
  signature masks, a signature-mask shape mismatch, solving before
  `bind_signatures`, running the top-two stage before feasibility has solved, a
  malformed component plan, an out-of-range abstain label index, or an
  unavailable joint-solve kernel.
- `pyxlog.SolverResourceExhausted` — a solve used up its `fuel_limit`, with the
  message `solver fuel exhausted: spent {fuel_spent} of {fuel_limit} node
  expansions`. The fuel meter lives in the carrier session, so a retry reproduces
  the identical refusal instead of making partial progress; build a new carrier
  with a larger `fuel_limit`.

## Memory Management

- An unconsumed output capsule owns its exported GPU buffer and releases it when
  garbage collected.
- A framework conversion such as `torch.from_dlpack(capsule)` consumes that
  capsule exactly once and takes over its managed-tensor ownership.
- Passing a CUDA tensor object lets XLOG request a fresh capsule through the
  producer protocol. Do not manufacture or reuse raw input capsules unless you
  also satisfy the stream-ordering and single-consumer contract.
- Persistent relation replacement and stored-relation export use owned
  device-to-device copies rather than mutable views of session storage.

## Thread Safety

- `compile()` is thread-safe
- `evaluate()` is NOT thread-safe on the same program instance
- Use separate program instances for concurrent execution

## Examples

### Integration with PyTorch

```python
import torch
import pyxlog

# Neural-symbolic training loop:
# - neural predicate outputs (CUDA tensors) are imported via DLPack
# - XLOG computes NLL gradients on GPU and calls output.backward(grad) internally

source = """
nn(mnist_net, [X], Y, [0,1,2,3,4,5,6,7,8,9]) :: digit(X, Y).
addition(X, Y, Z) :- digit(X, LeftDigit), digit(Y, RightDigit), Z is LeftDigit + RightDigit.
"""
program = pyxlog.Program.compile(source, prob_engine="exact_ddnnf")

net = torch.nn.Sequential(
    torch.nn.Flatten(),
    torch.nn.Linear(28 * 28, 10),
    torch.nn.Softmax(dim=-1),
).cuda()
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
program.register_network("mnist_net", net, optimizer)

images = torch.randn(128, 1, 28, 28, device="cuda")
program.add_tensor_source("train", images)

program.zero_grad()
loss = program.forward_backward_tensor("addition(0, 1, 7)")  # CUDA scalar tensor (no host reads required)
program.optimizer_step()

# Optional host read for logging:
print(float(loss.item()))
```

### Batch Processing

```python
# Process multiple inputs
for batch in data_loader:
    edge_rows = batch["edges"].to(device="cuda")
    edge_src = edge_rows[:, 0].contiguous()
    edge_dst = edge_rows[:, 1].contiguous()
    results = program.evaluate(dlpack_inputs={
        "edge": [edge_src, edge_dst],
    })
    # Process results...
```

## Limitations

- Linux x86_64 + CUDA only
- Source builds that compile the PyO3 extension expose the documented native
  API. For prebuilt packages, use the release notes for that package version to
  determine which surfaces it contains.
- Pure-Python helper modules can import without `pyxlog._native`, but
  native-backed compile, evaluate, and session APIs still require the extension.
  `RelationEvidence` and `RelationMetadataError` remain importable for annotations
  and exception handling in source-only mode. The fallback
  `RelationMetadataError` is a `ValueError` subclass, while constructing fallback
  `RelationEvidence` raises `RuntimeError` because its state is native-owned.

## See Also

- [Living-World Diagnostics](/guides/diagnostics) — Rule
  provenance, proof traces, delta debug, temporal metadata, and nn/4 hot-loop
  audit surface
- [dILP Training Architecture](/neural/rule-learning) — System design, mask backends, promotion pipeline
- [Data Interoperability](/guides/interop) — DLPack and Arrow details
- [Probabilistic Tier](/probabilistic/engines) — Inference engine details
- [CLI Reference](/reference/cli) — Command-line alternative
