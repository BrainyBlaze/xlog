# Roadmap

XLOG's implemented capability architecture, standing engineering commitments, and forward priorities.

<Note>
For contributors — how XLOG's implemented architecture and forward engineering priorities
are organized. For per-release history and packaged artifact availability, read
`CHANGELOG.md` and the GitHub Releases page.
</Note>

## Implemented capability architecture

Every capability below is implemented on `main` across XLOG's 16-crate workspace (10
crates.io packages plus `pyxlog`, `xlog-neural`, `xlog-induce`, `xlog-world-model`,
`xlog-cuda-tests`, and `xlog-integration` — see
[Release Process](/architecture/release-process)):

| Subsystem | Implemented capabilities |
|---|---|
| **Deterministic Datalog & incremental views** | Typed Datalog (`RIR`), semi-naive fixpoint recursion, stratified negation and aggregation, automatic certified resident conditional-graph execution, GPU-native Delete-and-Rederive (DRed) incremental deletion maintenance (`XLOG_DISABLE_DRED_IVM`), fail-closed multi-tenant `ExecutionQuotas` (`max_iterations`, `max_tuples_per_relation`, `max_total_tuples`, `max_eval_ms`), native whole-fact relation provenance manifests, ground-guard lifting, `Semi+Diff -> Anti` join fusion, canonical col-0 ordering propagation, and bounded in-process LRU compile caching. |
| **Multiway & factorized joins** | Triangle, 4-cycle, and `K5`–`K8` clique WCOJ kernels, aggregate-fused WCOJ, generalized GPU Free Join (with count-by-root), dense/sparse factorized recursive deltas, persistent build-side hash indexes, and CSE `JoinIndexV2` caching preserved across partial EDB reloads. |
| **Probabilistic & differentiable semirings** | Exact GPU Decision-DNNF compilation (`PIR` → `XGCF`) with GPU CDCL verification, dynamic-weight differentiable semirings (`log_prob`, `max_plus`/`mpe`, `min_plus`, `smooth_max`, `smooth_min`) and PyTorch DLPack autograd (`SemiringCircuitLayer`, `SemiringAnnealingSchedule`), batched multi-world circuits, exact `log_z_e` + `prob_var_map`, and GPU-resident Monte Carlo megakernel. |
| **Epistemic reasoning** | Modal `know` / `possible` literals through explicit `EIR`, founded `faeel` default and `g91` tuple-compatibility fixpoints, GPU-backed well-founded alternating fixpoint for cycles through negation, memoized invariance DAG analysis, caller-side `dlpack_inputs`, and conditioned exact probabilistic gradients (`evaluate_conditioned` / `prepare_conditioned`). |
| **GPU SAT, MaxSAT & joint constraints** | Standalone GPU weighted partial MaxSAT (`GpuMaxSatSolver`, `xlog solve`, `pyxlog.solve_wcnf`, `pyxlog.solve_maxsat`) combining Wallace-tree binary-adder PB search with stratified core-guided OLL/RC2 and GPU `sat_cdcl_solve_assumptions` / `sat_analyze_final` UNSAT cores, plus GPU-resident `JointConstraintCarrier` label assignment and exact component solving. |
| **Neural-symbolic & rule induction** | Neural predicates (`nn/4`, `nn/3` embeddings), differentiable ILP (`pyxlog.ilp`) with sparse CUDA masking and promotion gates, bounded exact binary induction (with 16,384-bit Bloom + 4-tier shared hash join `CHAIN` acceleration), bounded exact n-ary induction (`head_arity` `1..=8`), and differentiable soft-ILP reverse-mode VJP (`induce_soft_native`, `evaluate_soft_ensemble_vjp`, `fit_soft_rule_ensemble`). |
| **Native GPU world models (`xlog-world-model`)** | `NativeCausalModel` (dense Qwen3 and native BF16 Sparse MoE `Qwen4MoeEngine` with hybrid DeltaNet/GQA, 256-expert zero-sync MoE decode, 27L ViT + 3D M-RoPE, `NativeCausalCache`, `NativeHiddenState`, top-block training, delta snapshots) and `NativeGridWorldModel` (universal sparse COO `relational_route` / `relational_value` priors, CSR attention bias VJP, `color_loss_scale`, 2D RoPE, 32-step `fit_sequence`, `fit_rollout`, `gated_episode_memory`, `signed_value_head`, meta-Datalog constraints, versioned acquisition rules). |
| **CUDA substrate & direct sessions** | Lazy 40-module (576-kernel) CUDA loader with multi-arch cubins (`sm_80,sm_89,sm_90[,sm_100,sm_120]`) and CUDA 12.x/13.x compatibility, stream-ordered `CUmemoryPool`, 64-bucket `BlockUseRegistry`, lazy stream frontiers, 64 KiB + 2 MiB pinned host staging pools, warp-cooperative relational kernels, host-sync-free radix sort + 4,096-row shared-memory bitonic sort, and `DirectSemanticSession` (CUDA graph segments, dual-anchor retention barriers, Merkle `v3` contracts). |

## Standing architecture commitments

- **One frontend** for deterministic, probabilistic, epistemic, and neural-symbolic programs.
- **Explicit host/device boundary** between host-side planning/orchestration and GPU-resident data planes.
- **Inspectable IR contracts** (`RIR`, `PIR`, `EIR`) plus the shared `GpuCnf` / CDCL solver service.
- **Fail-closed safety** — unsupported shapes, violated budgets, exceeded quotas, and unverified proofs stop with typed diagnostics rather than silently falling back.
- **Observable dispatch and transfer telemetry** — route counters and transfer accounting verify which specialized path actually executed.

## Forward engineering priorities

- **Expanded GPU benchmarking & regression coverage:** Publish reproducible hardware-qualified suites covering DRed incremental deletions, OLL/RC2 MaxSAT, differentiable semirings, soft-ILP VJP, and Qwen4 MoE decode alongside WCOJ and neural-symbolic ablations.
- **Broader factorized & multi-GPU execution:** Extend factorized routes to wider rule families and design distributed multi-GPU hash partitioning over the existing `MultiGpuMemoryManager` substrate.
- **Richer embedding & neurosymbolic inference:** Complete rule-level `nn/3` embedding inference (similarity/dot-product joins) and unified differentiable pipelines connecting `xlog-induce`, `XGCF` semirings, and `xlog-world-model`.
- **Sharper user-facing diagnostics:** Continue tightening route telemetry, quota reporting, and compile-time remediation messages across CLI and Python surfaces.
