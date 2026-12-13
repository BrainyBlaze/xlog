# Native GPU world models

Run and adapt GPU-native causal language/vision models (Qwen3, Sparse MoE Qwen4) and neurosymbolic relational grid world models directly on XLOG's CUDA runtime.

XLOG ships a modular `xlog-world-model` crate (enabled by default in `pyxlog` via the `world-model` feature) that runs neural world models directly on the same CUDA provider, memory budget, and Datalog runtime as symbolic reasoning. Instead of bridging two separate runtimes, you get native BF16 inference, zero-copy DLPack hidden states, GPU-native Datalog/DRed relational priors, and SHA-256-verified SafeTensors snapshots in one engine.

Two model families are included:

- **`NativeCausalModel`** — native BF16 causal decoder for dense **Qwen3** (`model_type="qwen3"`) and hybrid **Sparse MoE Qwen4** (`model_type="qwen4_moe"` / `"qwen4_moe_text"`), with Gated DeltaNet linear attention, grouped-query attention (GQA) with 3D M-RoPE, 256-expert Sparse MoE, Per-Layer Embeddings (PLE), a 27-layer ViT vision tower, incremental GPU KV/recurrent caching (`NativeCausalCache`), top-block training (`fork_trainable`), and compact delta snapshots.
- **`NativeGridWorldModel`** — native spatial transformer for 64×64 colour-grid environments that fuses learned neural dynamics with GPU Datalog/DRed relational rules (`relational_route`, `relational_value`, `hazard_flag`, `subgoal_satisfied`), differentiable CSR structural attention bias (`relational_vjp`), recurrent gated episode memory (`gated_episode_memory`), signed value/Q heads (`signed_value_head`), and meta-Datalog language constraints.

<Frame caption="NativeCausalModel and NativeGridWorldModel execute over XLOG's shared CUDA kernel substrate (tensor.cu, qwen4_moe.cu, cuBLAS), Datalog/DRed engine, stream-ordered CUmemoryPool, and SHA-256 SafeTensors snapshots.">
  <img className="block dark:hidden" src="/assets/diagrams/world-models-stack-light.svg" alt="Native GPU world models stack: NativeCausalModel (Qwen3 and Qwen4 MoE with hybrid BF16 inference, ViT vision, NativeCausalCache, top-block fitting) and NativeGridWorldModel (GPU Datalog/DRed relational_route and relational_value rules, CSR attention bias VJP, gated episode memory, rollouts) built over shared CUDA runtime, tensor.cu/qwen4_moe.cu/cuBLAS, xlog-runtime DRed, and SafeTensors SHA-256." />
  <img className="hidden dark:block" src="/assets/diagrams/world-models-stack-dark.svg" alt="Native GPU world models stack: NativeCausalModel (Qwen3 and Qwen4 MoE with hybrid BF16 inference, ViT vision, NativeCausalCache, top-block fitting) and NativeGridWorldModel (GPU Datalog/DRed relational_route and relational_value rules, CSR attention bias VJP, gated episode memory, rollouts) built over shared CUDA runtime, tensor.cu/qwen4_moe.cu/cuBLAS, xlog-runtime DRed, and SafeTensors SHA-256." />
</Frame>

## When to use this

- Choose **`NativeCausalModel`** when you want deterministic BF16 Qwen3 or Sparse MoE Qwen4 text/multimodal inference and top-block adaptation under an explicit XLOG CUDA memory budget, with direct `NativeHiddenState` DLPack handoff and SHA-256-verified snapshots.
- Choose **`NativeGridWorldModel`** when you are training an interactive spatial world model that combines neural patch refinement with explicit, editable GPU Datalog rules (with differentiable rule weights, structural attention bias, and live DRed ablation).

## Quickstart: causal inference with `NativeCausalModel`

Load a local SafeTensors checkpoint directory (`config.json` + `model.safetensors` or `model.safetensors.index.json`), prefill once into a `NativeCausalCache`, and decode token by token on GPU:

```python
import pyxlog
import torch

model = pyxlog.NativeCausalModel.from_checkpoint(
    "/path/to/qwen4_moe_checkpoint",
    device=0,
    memory_budget_bytes=24 * 1024**3,
    max_context=4096,
    ple_storage="host_pinned",  # keeps ~41 GiB of PLE shards in pinned host memory
)

cache = model.new_cache(max_seq_len=4096)

# Prefill prompt tokens into the GPU-resident KV + DeltaNet cache
logits = model.forward(
    prompt_ids,
    prediction_position=len(prompt_ids) - 1,
    cache=cache,
)

# Zero-copy FP32 hidden state [1, hidden_size] on CUDA
hidden = torch.from_dlpack(logits.last_hidden_state)

# Fast decode selection (compute_digest=False skips full-vocab D2H SHA-256)
pick = logits.select_greedy(compute_digest=False)
next_token = pick["selected"]

# Single-token incremental decode step on GPU-resident Sparse MoE kernels
logits = model.forward([next_token], prediction_position=0, cache=cache)
```

**Confirm it worked.** `model.model_type` reports `"qwen3"`, `"qwen4_moe"`, or `"qwen4_moe_text"`, `cache.seq_len` advances with each step, `hidden.device.type == "cuda"`, and `pick["selected"]` returns an integer vocabulary token ID. Set `compute_digest=True` (the default) whenever you need a reproducible SHA-256 digest (`logits_sha256`) of the pre-mask FP32 logits row.

### Multimodal vision & top-block training

- **Multimodal ViT + 3D M-RoPE:** When `model.has_vision` is `True`, pass `pixel_values` (BF16/FP32 CUDA DLPack tensor or host sequence), `grid_thw`, and `image_token_spans` to `model.forward(...)`. The 27-layer BF16 ViT encoder and spatial `PatchMerger` fuse visual tokens directly into the causal stream.
- **Zero-router-drift top-block fitting & delta snapshots:** Fork an independent trainable candidate with `candidate = model.fork_trainable(down_projection_layer=...)`, optimize with `fit_tokens(...)` or `fit_binary(...)` (FP32 master weights + clipped AdamW), and persist only the trained delta with `digest = candidate.save_snapshot(path)`. Restore cold via `NativeCausalModel.from_snapshot(path, snapshot_identity=digest, base_checkpoint_dir=checkpoint_dir, ...)`.

## Quickstart: relational grid world models with `NativeGridWorldModel`

Create a spatial world model, attach an executable GPU Datalog rule deriving universal sparse COO transition routes (`relational_route`) or discrete colour assignments (`relational_value`), and evaluate or differentiate it on GPU:

```python
import pyxlog

model = pyxlog.NativeGridWorldModel.create(
    device=0,
    seed=7,
    loops=4,
    local_residual=True,
    neighbor_copy=True,
    supervised_local=True,
    shared_cell_head=True,
    action_role_width=8,
    relational_attention_bias=True,
    zero_init_residual_head=True,
    spatial_rope_2d=True,
    episode_state_slots=4,
    gated_episode_memory=True,
    signed_value_head=True,
)

# Register an executable GPU Datalog rule deriving universal sparse COO routes
model = model.add_relational_definition(
    rule_id="shift_right_rule",
    kind="effect",
    confidence_bp=8000,
    source="""
        pred cell_tag(u64, u64).
        pred relational_route(u64, u64, u64).
        relational_route(Dst, Src, 8000) :- cell_tag(Src, 1), Dst is Src + 1.
    """,
)

# Fast transformer-free batched symbolic menu evaluation on GPU
sym = model.predict_symbolic_batch(
    frames,
    available_actions=[1, 2, 3, 4],
    actions=[{"id": 1}, {"id": 2}],
    scene_facts={"cell_tag": [(10, 1)]},
)

# Exact reverse-mode gradients into rule weights and CSR attention rule weights
vjp = model.relational_vjp(example, return_dlpack_grads=True)
```

**Confirm it worked.** `model.relational_definitions` lists `"shift_right_rule"` with `active: True` and its content `digest`; `sym` returns `symbolic_next_frame`, `derived_effects`, `fired_rule_ids`, and `symbolic_changed_cells`; and `vjp` returns finite gradients (`grad_rule_weights`, `grad_attention_rule_weights`) directly on CUDA.

### Key capabilities of `NativeGridWorldModel`

| Capability | Purpose |
|---|---|
| **Universal sparse COO relational prior** | Datalog `effect` rules derive 3-arity `relational_route(Dst, Src, WeightBp)` and `relational_value(Dst, Val, WeightBp)`, blending smoothly in log-odds space with the base prior (`zero_init_residual_head=True` starts neural corrections at zero). |
| **Typed rule kinds & live GPU DRed** | Five kinds: `"role"`, `"predicate"`, `"effect"`, `"hazard"` (`hazard_flag(Act, RiskBp)`), and `"subgoal"` (`subgoal_satisfied(GoalId, ScoreBp)`). `set_relational_definition_active(rule_id, False)` toggles rules in place via GPU Delete-and-Rederive. |
| **CSR structural attention bias & VJP** | `relational_attention_bias=True` adds per-depth, per-head structural bias (`[DEPTHS, heads, R]`) over sparse patch-pair edges with exact reverse-mode `relational_vjp(...)` and `fit_batch(..., return_relational_grads=True)`. |
| **Gated recurrent episode memory** | Up to `8` recurrent slots (`episode_state_slots=1..8`) with `spatial_episode_state=True` and `gated_episode_memory=True` (attentive write pooling + forget-biased `-2.0` GRU updates), trained over 1–32-step chunks with `fit_sequence(...)` and multi-step `fit_rollout(...)`. |
| **Calibrated losses & value heads** | `color_loss_scale` scales conditional 15-way colour cross-entropy independently of change logits; `signed_value_head=True` adds zero-initialized `expected_value` (`V(s)`) and `action_q` (`Q(s, a)`) heads trained with GPU Huber loss (`value_loss_scale`). |
| **Meta-Datalog constraints & acquisition rules** | `revise_language({"kind": "datalog_constraint", ...})` enforces stratified Datalog admissibility rules over candidate ASTs on GPU; `add_relational_acquisition_rule(...)` versions candidate-ranking rules inside snapshots. |

## Limits

- **Hardware:** Compute capability `sm_80` or newer (Ampere, Ada, Hopper, Blackwell) with cuBLAS and `host-io` enabled for host readout/snapshot methods.
- **Explicit byte budgets:** Both `NativeCausalModel` and `NativeGridWorldModel` enforce their configured `memory_budget_bytes` fail-closed across parameters, KV/activation caches, cuBLAS workspaces, and Datalog stores. For large Qwen4 MoE checkpoints, use `ple_storage="host_pinned"` (default) to keep Per-Layer Embeddings in pinned host memory unless GPU VRAM comfortably holds all shards (`ple_storage="device"`).
- **Checkpoints & snapshots:** `NativeCausalModel` rejects unsupported `model_type` configurations fail-closed; snapshot restoration verifies exact SHA-256 digests and rejects mismatched files or tampered headers.

## See also

<CardGroup cols={2}>
  <Card title="World models & direct sessions API reference" icon="book" href="/reference/world-models">
    Complete method signatures, options, snapshot formats, acquisition masks, and `DirectSemanticSession` reference.
  </Card>
  <Card title="CUDA kernel reference" icon="microchip" href="/reference/cuda">
    `tensor.cu`, `qwen4_moe.cu`, and the relational CUDA modules backing `xlog-world-model`.
  </Card>
</CardGroup>
