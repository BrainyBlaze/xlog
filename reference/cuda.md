# CUDA Kernel Reference

Overview of the CUDA kernel modules that implement xlog's GPU runtime, with the kernels each module provides.

xlog runs parts of a query on the GPU. Each GPU operation is implemented as a
CUDA kernel (a small function that runs in parallel on the GPU), and the kernels
are grouped into modules by the job they do — joins, sorting, filtering, and so
on. This page lists those modules so you can find which source file implements a
given operation.

CUDA kernel translation units live in `crates/xlog-cuda/kernels/` (**40 `.cu`
modules**, **576 manifest kernel entries** in `kernel_manifest_data.rs`); Rust
launchers and owners live in `crates/xlog-cuda/src/`. All modules load lazily on
first kernel lookup (or via `ensure_modules_loaded` before CUDA graph capture)
unless `XLOG_EAGER_CUDA_MODULES=1` is set; consumers that do not use semantic
transitions can skip the 8 `semantic_*` modules at build time with
`XLOG_SKIP_SEMANTIC_KERNELS=1`. The manual documentation build uses Doxygen for
the detailed function reference. The table below maps every kernel source module
to representative entry points and its purpose. Generated PTX and cubin files
are build artifacts, not additional source implementations.

## Kernel Modules

Each row is one `.cu` source file. "Entry points" gives representative exported
kernels (`*` marks a family specialized per data type); it is not a complete
function inventory. "Purpose" says what the module computes.

| File | Entry points | Purpose |
|------|---------|---------|
| `arith.cu` | `arith_binary_*`, `arith_abs_*`, `arith_pow_f64`, `arith_select_*`, `arith_cast` | Arithmetic, conditional selection and casts for numeric expressions |
| `cache.cu` | `cache_cnf_hash`, `cache_lookup_or_insert`, `cache_evict_lru`, `cache_store_*` | Device cache lookup, storage and eviction |
| `join.cu` | `hash_join_bucket_count_v2`, `hash_join_scatter_v2`, `hash_join_probe_v2`, `hash_join_semi`, `hash_join_anti`, `compute_composite_hash`, `sort_merge_join_inner_u32_1key_pairs` | Hash joins (including warp-cooperative bucketed `v2` and count-scan-materialize kernels), sort-merge / nested-loop inner joins, and composite multi-column hashing |
| `pack.cu` | `pack_keys`, `pack_and_hash_keys`, `hash_packed_keys`, `gather_packed_rows`, `compare_packed_keys` | Key packing (encoding a multi-column key into one contiguous byte string), hashing of packed keys, and utilities that operate on the packed rows |
| `dedup.cu` | `mark_unique_columnar`, `mark_unique_and_scan_columnar`, `mark_unique_full_row_bytewise`, `compact_rows`, `mark_diff_full_row_typed_sorted`, `small_sort_full_row_indices_typed` | Duplicate removal (including warp-cooperative unique marking and single-block 4,096-row shared-memory bitonic sort for small full-row dedup/difference) and typed row-set difference |
| `filter.cu` | `filter_compare_*`, `filter_compare_*_scan_phase1`, `compact_*_by_mask`, `mask_{and,or,not}` | Filtering rows against a condition (with warp-cooperative scan phases) and stream compaction (dropping the rows a boolean mask rejects and closing the gaps) |
| `sort.cu` | `radix_histogram`, `compute_digit_prefix_sums`, `compute_digit_prefix_sums_and_block_offsets`, `compute_ranks`, `radix_scatter_stable`, `radix_scatter`, `init_indices`, `apply_permutation_*`, `gather_keys_*`, `check_ascending_sorted_u32` | Host-sync-free GPU radix sorting (with single-launch digit prefix sums and block offsets) and row permutation; typed floating-point keys preserve deterministic IEEE 754 total ordering |
| `groupby.cu` | `detect_group_boundaries`, `extract_group_keys`, `groupby_*`, `groupby_logsumexp_*` | Aggregation over sorted rows; the `logsumexp` variant is the numerically stable way to sum values held in log space |
| `scan.cu` | `exclusive_scan_mask`, `count_mask`, `multiblock_scan_*` | Prefix-sum operations (each output element is the running total of the inputs before it), used to compute output positions |
| `set_ops.cu` | `concat_{u32,bytes}`, `sorted_diff_mark` | Set union and difference over sorted row sets |
| `circuit.cu` | `xgcf_forward_level`, `xgcf_backward_level_*`, `xgcf_semiring_forward_level`, `xgcf_semiring_backward_level_*`, `xgcf_semiring_eval_all_levels_batched`, `xgcf_semiring_backward_all_levels_batched` | Evaluating and differentiating compiled `XGCF` arithmetic circuits across `LogProb`, tropical (`max_plus` / `min_plus`), and smooth-tropical (`smooth_max` / `smooth_min`) semirings, including single-world cached and batched multi-world fused passes |
| `sat.cu` | `sat_cdcl_solve`, `sat_cdcl_solve_assumptions`, `sat_analyze_final`, `sat_check_model`, `sat_proof_check`, `sat_assert_*`, `sat_xgcf_cnf_*`, `sat_emit_not_phi` | GPU CDCL Boolean-satisfiability solver and equivalence verifier, including incremental assumption-based solving and `analyzeFinal` UNSAT-core extraction for core-guided OLL/RC2 MaxSAT |
| `cnf.cu` | `cnf_reachability_*`, `cnf_count_clauses` | Constructing a Boolean formula in conjunctive normal form (CNF) from provenance |
| `d4.cu` | `d4_validate_cnf`, `d4_frontier_expand`, `d4_compile_count`, `d4_compile_emit` | Compiling Boolean formulas into circuits used for exact probability counting |
| `epistemic.cu` | `epistemic_generate_candidate_assumptions_u8`, `epistemic_validate_candidate_bits_u8` | Candidate assumptions and model membership for reasoning about knowledge |
| `ilp.cu` | `extract_nonzero_indices`, `ilp_coo_fill_from_mask`, `ilp_validate_selected_ids_*` | Sparse rule-mask preparation and selected-rule validation |
| `ilp_credit.cu` | `ilp_credit_forward_*`, `ilp_credit_backward_*` | Differentiable rule-credit computation |
| `ilp_exact.cu` | `ilp_exact_score`, `ilp_exact_score_u32`, `ilp_exact_score_chain_smem*`, `ilp_exact_select_topk`, `ilp_soft_score_f64` | Exact scoring of four binary rule templates (with per-block 16,384-bit Bloom filter + 4-tier lock-free 1,024-slot shared hash join for `CHAIN`), device top-K selection, and differentiable soft-ILP scoring over continuous probabilistic relations |
| `ilp_exact_nary.cu` | `ilp_exact_nary_score` | Exact candidate scoring for typed relations with more general arity |
| `joint_solve.cu` | `joint_component_plan_init`, `joint_component_union`, `joint_label_top2`, `joint_label_feasibility` | Component planning and constrained label selection |
| `mc_eval.cu` | `mc_eval_mask_var`, `mc_eval_query_evidence_truth`, `mc_accumulate_counts` | Monte Carlo query/evidence evaluation and count accumulation |
| `mc_resident.cu` | `mc_resident_engine` | Resident Monte Carlo execution, keeping sample work on device |
| `mc_sample.cu` | `mc_sample_bernoulli` | Drawing Bernoulli (biased-coin) samples for Monte Carlo inference, which estimates probabilities by averaging over many random samples |
| `neural.cu` | `neural_fill_ad_chain_f32`, `neural_scatter_ad_chain_grads_f32` | Mapping neural probabilities and gradients to annotated choices |
| `pir.cu` | `pir_pack_keys`, `pir_mark_unique`, `pir_gather_children` | Building provenance records, the support relationships used to explain or weight answers |
| `qwen4_moe.cu` | `qwen4_rms_norm_*_bf16`, `qwen4_ple_{gather,gate}_bf16`, `qwen4_deltanet_recurrent_bf16`, `qwen4_partial_mrope_bf16`, `qwen4_qsa_attention_bf16`, `qwen4_moe_topk_router_f32`, `qwen4_moe_decode_{gate_up_swiglu,down,reduce_shared_add}_bf16`, `qwen4_vision_*_bf16`, `qwen4_*_vjp_f32` | Native BF16 Qwen4 Sparse MoE hybrid causal/multimodal kernels: Gated DeltaNet linear attention, GQA + 3D M-RoPE, Per-Layer Embeddings, zero-sync single-token Sparse MoE routing and expert decode, ViT vision encoder, and top-block VJP backward passes |
| `resident_filter_project.cu` | `resident_filter_mask_scan`, `resident_filter_compact`, `resident_project_materialize` | Device-side filtering, compaction and projection |
| `resident_relational.cu` | `resident_set_insert`, `resident_join_build`, `resident_join_probe_inner`, `resident_scc_begin` | Resident set, join and recursive-component operations |
| `resident_schedule.cu` | `resident_schedule_execute` | Executing a prepared relational schedule on device |
| `semantic_hypergraph.cu` | `semantic_hypergraph_execute` | Semantic graph updates and their supporting receipts |
| `semantic_training_view.cu` | `semantic_training_view_select`, `semantic_training_view_gather` | Selecting and gathering admitted training views |
| `semantic_transition.cu` | `semantic_transition_execute`, `semantic_transition_bind_*`, `semantic_transition_task_*` | Core resident semantic transition orchestration, task evaluation, and state updates |
| `semantic_transition_feedback.cu` | `semantic_feedback_project`, `semantic_feedback_encode` | Projecting and encoding raw semantic transition feedback features on device |
| `semantic_transition_model.cu` | `semantic_model_invocation`, `semantic_model_work_reset`, `semantic_model_evaluation_result`, `semantic_model_forward_stream_*`, `semantic_model_canary_stream_*` | Resident model invocation, streamed forward/canary block execution, and completion accounting |
| `semantic_transition_policy.cu` | `semantic_numerical_block_snapshot`, `semantic_transition_policy_backward`, `semantic_group_critic_reduce`, `semantic_policy_uniform_domains`, `semantic_policy_uniform_domains_text`, `semantic_policy_uniform_admissible_text` | Numerical policy backward passes (including standalone FP32 `mode == 0` guard), group critic reduction, and uniform domain/text envelopes |
| `semantic_transition_publication.cu` | `semantic_transition_publication_command`, `semantic_publication_continue_model_context`, `semantic_publication_prepare_*`, `semantic_publication_replace_model_storage`, `semantic_publication_step_*` | Cooperative 256-thread vectorized publication copies (with strictly convergent same-PC `__syncthreads()`), bank admission, gating, and step release |
| `semantic_transition_training.cu` | `semantic_prepared_replay_parent`, `semantic_learning_fold` | Prepared replay parent binding and native learning-fold updates |
| `tensor.cu` | `tensor_embedding_bf16`, `tensor_rms_norm_bf16`, `tensor_rotary_bf16`, `tensor_rotary_2d_bf16`, `tensor_attention_softmax_bf16`, `tensor_attention_softmax_coo_bf16`, `tensor_attention_row_kl_f32`, `tensor_dense_grid_loss_f32`, `tensor_scalar_huber_loss_f32`, `tensor_adam_f32`, `tensor_*_vjp_f32` | Dense BF16/FP32 transformer, 2D spatial RoPE, CSR/COO relational attention bias, attention KL, grid and Huber losses, VJP backward, and AdamW kernels backing `xlog-world-model` (`NativeCausalModel`, `NativeGridWorldModel`) |
| `wcoj.cu` | `wcoj_build_metadata_*`, `wcoj_triangle_build_hg_work_plan_u32` | Metadata and multiway joins that avoid large binary-join intermediates |
| `weights.cu` | `weights_fill_leaf`, `weights_fill_choice`, `weights_apply_evidence` | Probability weights and evidence conditioning |

The neighboring `.cuh` headers supply shared definitions for typed ordering,
semantic programs, task goals, policy arithmetic, feedback and streamed model
execution. Kernel availability does not establish that a query dispatched it or
that a complete runtime path has measured ZERO TRANSFER.

See the [architecture overview](/architecture/overview) for how the runtime
decides which of these kernels to run, and [GPU Execution](/architecture/gpu-execution)
for the execution model.
