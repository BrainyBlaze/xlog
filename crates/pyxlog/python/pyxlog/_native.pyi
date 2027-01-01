"""Type stubs for pyxlog._native (Rust/PyO3 bindings).

Some tensor attributes return single-use DLPack capsules (typed as ``Any``).
``DeviceColumn`` implements the producer protocol and can issue a fresh
capsule on each call. Both work with ``torch.from_dlpack(x)``.
"""

from __future__ import annotations

import sys
from os import PathLike
from typing import Any, Callable, ClassVar, Iterable, Literal, NoReturn, Optional, Sequence, TypedDict, Union

if sys.version_info >= (3, 11):
    from typing import Unpack
else:
    from typing_extensions import Unpack

_SealedReplayMaterialSource = tuple[
    tuple[int, int], tuple[tuple[str, int], ...],
    Callable[[str, int, SemanticMaterialWriter], SemanticMaterialBytes],
]
_ReplayMaterialSource = SemanticMaterialSource

# ---------------------------------------------------------------------------
# Module-level constant
# ---------------------------------------------------------------------------

__version__: str
__git_sha__: str | None
__features__: list[str]
__cuda_arch__: str | None

class _ResourceDeviceCertificate(TypedDict):
    format: Literal["xlog.device-capacity/1"]
    observer_identity: str
    device_uuid: str
    total_physical_bytes: int
    process_id: int
    driver_version: str
    source: Literal["nvml-memory-v2"]
    whole_device: Literal[True]

def register_process_resource_observer(capsule: Any) -> None:
    """Pin the original ABI3 collector before native GPU allocation.

    The same capsule is idempotent; replacement, late attachment and an old ABI
    are errors. Native root lifetime evidence enters this one collector.
    """
    ...

def resource_observer_device_certificate(device_ordinal: int) -> _ResourceDeviceCertificate:
    """Project the original immutable whole-device NVML capacity certificate.

    The registered collector must precede CUDA. This cold actual-UUID lookup
    allocates no native GPU storage and is not an observation or admission flag.
    Compare U against every original operation/cleanup ceiling before model
    allocation. Signed native restore repeats that check without changing old
    certificates or expense.
    """
    ...

_Path = Union[str, PathLike[str]]

class NativeFunctionResultNonFiniteError(RuntimeError):
    """Observed nonfinite causal-function result in fit_binary before update commit."""

class NativeGridMemory:
    """Immutable episode state after one public grid observation."""
    @property
    def sequence_rows(self) -> int: ...
    @property
    def disabled_calls(self) -> int: ...

class _GridQuery(TypedDict):
    available_actions: Sequence[int]
    action: dict[str, int]
    target: tuple[int, int]
    attention_patch: tuple[int, int]

class _GridProgress(TypedDict):
    expected_progress: float
    disabled_calls: int

class _GridPrediction(_GridProgress):
    color_log_probs: list[float]
    attention_mass: float

class _GridWorldExampleRequired(TypedDict):
    frames: Sequence[bytes]
    available_actions: Sequence[int]
    action: dict[str, int]
    next_frame: bytes
    progress: Optional[float]

_SceneFacts = dict[str, Any]
_DisabledScope = Literal["all", "memory", "readout"]

class _RelationalProofTrace(TypedDict):
    object_id: int
    patches: list[int]
    supporting_facts: list[str]

class _RelationalRuleProvenance(TypedDict):
    rule_id: str
    digest: str
    role_slot: int
    object_ids: list[int]
    proof_count: int
    proof_traces: list[_RelationalProofTrace]

class _RelationalDefinition(TypedDict, total=False):
    rule_id: str
    source: str
    role_slot: Optional[int]
    kind: str
    confidence_bp: int
    parent_rule_ids: list[str]
    active: bool
    digest: str

class _RelationalActivationReport(TypedDict):
    rule_id: str
    active: bool
    effective_active_rules: list[str]
    dred_applied: bool
    affected_sccs: int
    incremental_sccs: int
    recomputed_sccs: int

class _RelationalAcquisitionRule(TypedDict):
    rule_id: str
    source: str
    parent_rule_ids: list[str]
    abstain_margin: float
    active: bool
    digest: str

class _RelationalAcquisitionEvaluation(TypedDict):
    rule_invoked: str
    invoked_acquisition_rule_id: str
    digest: str
    selected_candidate_id: Optional[int]
    abstained: bool
    accepted_ids: list[int]
    rejected_ids: list[int]
    candidate_scores: dict[int, float]
    disabled_calls: int
    provenance: list[_RelationalRuleProvenance]

class _GridWorldExample(_GridWorldExampleRequired, total=False):
    value_target: Optional[float]
    q_target: Optional[float]
    role_features: Optional[Sequence[Sequence[float]]]
    prior_log_probs: Optional[bytes]
    action_role_features: Optional[bytes]
    scene_facts: Optional[_SceneFacts]
    relational_edges: Optional[Any]
    relational_values: Optional[Any]
    rule_weights: Optional[Any]
    attention_rule_weights: Optional[Any]

class _GridWorldPrediction(TypedDict, total=False):
    p_changed: list[float]
    color_log_probs: list[list[float]]
    expected_progress: float
    expected_value: float
    action_q: float
    disabled_calls: int
    fired_rule_ids: list[str]
    fired_patch_mask: list[bool]
    rule_provenance: list[_RelationalRuleProvenance]
    derived_effects: list[dict[str, Any]]
    derived_hazards: list[dict[str, Any]]
    derived_subgoals: list[dict[str, Any]]
    symbolic_prior_applied_cells: int
    episode_state: bytes

class _SymbolicGridPrediction(TypedDict, total=False):
    symbolic_next_frame: bytes
    symbolic_prior_log_probs: bytes
    derived_effects: list[dict[str, Any]]
    derived_hazards: list[dict[str, Any]]
    derived_subgoals: list[dict[str, Any]]
    fired_rule_ids: list[str]
    fired_patch_mask: list[bool]
    rule_provenance: list[_RelationalRuleProvenance]
    symbolic_prior_applied_cells: int
    symbolic_changed_cells: int
    disabled_calls: int

class _GridWorldAttentionKl(TypedDict):
    attn_kl_fired: float
    attn_kl_other: float
    per_layer_fired: list[float]
    per_layer_other: list[float]

_GridWorldFit = tuple[float, Optional[float], Optional[float], float, int]

class _GridWorldCreateRequired(TypedDict):
    device: int
    seed: int
    loops: Literal[1, 4]

class _GridWorldCreateKwargs(_GridWorldCreateRequired, total=False):
    prior_counts: Optional[Sequence[Sequence[int]]]
    symmetric_prior: bool
    local_residual: bool
    neighbor_copy: bool
    supervised_local: bool
    shared_cell_head: bool
    action_role_width: int
    symbolic_attention_modulation: bool
    relational_attention_bias: bool
    tie_relational_attention_weights: bool
    zero_init_residual_head: bool
    insertion_depth: Optional[int]
    spatial_rope_2d: bool
    episode_state_slots: int
    spatial_episode_state: bool
    gated_episode_memory: bool
    signed_value_head: bool
    memory_budget_bytes: int

class _GridWorldPredictBatchKwargs(TypedDict, total=False):
    role_features: Optional[Sequence[Sequence[float]]]
    prior_log_probs: Optional[Sequence[Optional[bytes]]]
    action_role_features: Optional[Sequence[Optional[bytes]]]
    scene_facts: Optional[Union[_SceneFacts, Sequence[Optional[_SceneFacts]]]]
    relational_edges: Optional[Any]
    relational_values: Optional[Any]
    rule_weights: Optional[Any]
    attention_rule_weights: Optional[Any]
    enable_role_features: bool
    episode_state: Optional[bytes]
    disabled_definition: Optional[str]
    disabled_scope: _DisabledScope

class _GridWorldPredictKwargs(TypedDict, total=False):
    role_features: Optional[Sequence[Sequence[float]]]
    prior_log_probs: Optional[bytes]
    action_role_features: Optional[bytes]
    scene_facts: Optional[_SceneFacts]
    relational_edges: Optional[Any]
    relational_values: Optional[Any]
    rule_weights: Optional[Any]
    attention_rule_weights: Optional[Any]
    enable_role_features: bool
    episode_state: Optional[bytes]
    disabled_definition: Optional[str]
    disabled_scope: _DisabledScope

class _GridWorldSymbolicBatchKwargs(TypedDict, total=False):
    scene_facts: Optional[Union[_SceneFacts, Sequence[Optional[_SceneFacts]]]]
    relational_edges: Optional[Any]
    relational_values: Optional[Any]
    rule_weights: Optional[Any]
    disabled_definition: Optional[str]
    return_log_probs: bool
    collect_provenance: bool

class _GridWorldRelationalVjpKwargs(TypedDict, total=False):
    value_target: Optional[float]
    q_target: Optional[float]
    role_features: Optional[Sequence[Sequence[float]]]
    changed_weight: Optional[float]
    change_loss_scale: float
    color_loss_scale: float
    value_loss_scale: float
    prior_log_probs: Optional[bytes]
    action_role_features: Optional[bytes]
    scene_facts: Optional[_SceneFacts]
    relational_edges: Optional[Any]
    relational_values: Optional[Any]
    rule_weights: Optional[Any]
    attention_rule_weights: Optional[Any]
    enable_role_features: bool
    episode_state: Optional[bytes]
    return_dlpack_grads: bool

class _GridWorldFitLossKwargs(TypedDict, total=False):
    changed_weight: Optional[float]
    change_loss_scale: float
    color_loss_scale: float
    value_loss_scale: float
    weight_decay: float
    enable_role_features: bool
    trainable_only: bool
    return_relational_grads: bool
    return_dlpack_grads: bool

class _GridWorldFitBatchRequired(TypedDict):
    learning_rate: float

class _GridWorldFitBatchKwargs(_GridWorldFitBatchRequired, _GridWorldFitLossKwargs):
    pass

class _GridWorldFitKwargs(_GridWorldFitBatchKwargs, total=False):
    value_target: Optional[float]
    q_target: Optional[float]
    role_features: Optional[Sequence[Sequence[float]]]
    prior_log_probs: Optional[bytes]
    action_role_features: Optional[bytes]
    scene_facts: Optional[_SceneFacts]
    relational_edges: Optional[Any]
    relational_values: Optional[Any]
    rule_weights: Optional[Any]
    attention_rule_weights: Optional[Any]

class _GridWorldAttentionKlKwargs(TypedDict, total=False):
    fired_patch_mask: Optional[Sequence[bool]]
    target_patch_mask: Optional[Sequence[bool]]
    role_features: Optional[Sequence[Sequence[float]]]
    prior_log_probs: Optional[bytes]
    action_role_features: Optional[bytes]
    baseline_action_role_features: Optional[bytes]
    scene_facts: Optional[_SceneFacts]
    relational_edges: Optional[Any]
    relational_values: Optional[Any]
    rule_weights: Optional[Any]
    attention_rule_weights: Optional[Any]
    episode_state: Optional[bytes]
    disabled_definition: Optional[str]
    disabled_scope: _DisabledScope

class NativeGridWorldModel:
    @staticmethod
    def create(**kwargs: Unpack[_GridWorldCreateKwargs]) -> NativeGridWorldModel: ...
    @property
    def attention_heads(self) -> int: ...
    @property
    def refinement_depths(self) -> int: ...
    def predict_batch(
        self,
        frames: Sequence[bytes],
        available_actions: Sequence[int],
        actions: Sequence[dict[str, int]],
        **kwargs: Unpack[_GridWorldPredictBatchKwargs],
    ) -> list[_GridWorldPrediction]: ...
    def predict(
        self,
        frames: Sequence[bytes],
        available_actions: Sequence[int],
        action: dict[str, int],
        **kwargs: Unpack[_GridWorldPredictKwargs],
    ) -> _GridWorldPrediction: ...
    def predict_symbolic_batch(
        self,
        frames: Sequence[bytes],
        available_actions: Sequence[int],
        actions: Sequence[dict[str, int]],
        **kwargs: Unpack[_GridWorldSymbolicBatchKwargs],
    ) -> list[_SymbolicGridPrediction]: ...
    def relational_vjp(
        self,
        frames: Sequence[bytes],
        available_actions: Sequence[int],
        action: dict[str, int],
        next_frame: bytes,
        progress: Optional[float] = None,
        **kwargs: Unpack[_GridWorldRelationalVjpKwargs],
    ) -> dict[str, Any]: ...
    def fit_batch(
        self,
        examples: Sequence[_GridWorldExample],
        **kwargs: Unpack[_GridWorldFitBatchKwargs],
    ) -> Union[_GridWorldFit, tuple[_GridWorldFit, dict[str, Any]]]: ...
    def fit_sequence(
        self, chunks: Sequence[Sequence[_GridWorldExample]], *, learning_rate: float,
        initial_episode_states: Optional[Sequence[Optional[bytes]]] = None,
        changed_weight: Optional[float] = None, change_loss_scale: float = 1.0,
        color_loss_scale: float = 1.0, value_loss_scale: float = 1.0, weight_decay: float = 0.01,
        enable_role_features: bool = True, trainable_only: bool = False,
        return_final_states: bool = False,
    ) -> Union[_GridWorldFit, tuple[_GridWorldFit, list[Optional[bytes]]]]: ...
    def fit_rollout(
        self, sequences: Sequence[Sequence[_GridWorldExample]], *, learning_rate: float,
        rollout_horizon: int = 4, scheduled_sampling_prob: float = 1.0, seed: int = 0,
        initial_episode_states: Optional[Sequence[Optional[bytes]]] = None,
        changed_weight: Optional[float] = None, change_loss_scale: float = 1.0,
        color_loss_scale: float = 1.0, value_loss_scale: float = 1.0, weight_decay: float = 0.01,
        enable_role_features: bool = True, trainable_only: bool = False,
        return_final_states: bool = False,
    ) -> Union[_GridWorldFit, tuple[_GridWorldFit, list[Optional[bytes]]]]: ...
    def fit(
        self,
        frames: Sequence[bytes],
        available_actions: Sequence[int],
        action: dict[str, int],
        next_frame: bytes,
        progress: Optional[float],
        **kwargs: Unpack[_GridWorldFitKwargs],
    ) -> Union[_GridWorldFit, tuple[_GridWorldFit, dict[str, Any]]]: ...
    @property
    def program_id(self) -> str: ...
    @property
    def language_version(self) -> dict[str, Any]: ...
    @property
    def spatial_definitions(self) -> list[str]: ...
    @property
    def acquisition_rules(self) -> list[str]: ...
    @staticmethod
    def ast_predicate_hash(name: str) -> int: ...
    @property
    def relational_definitions(self) -> list[_RelationalDefinition]: ...
    @property
    def relational_acquisition_rules(self) -> list[_RelationalAcquisitionRule]: ...
    def check_relational_edit_admissible(
        self, rule_id: str, source: str, role_slot: Optional[int] = None,
        parent_rule_ids: Optional[Sequence[str]] = None,
        *, kind: str = "role", confidence_bp: int = 8000,
    ) -> tuple[bool, Optional[str]]: ...
    def add_relational_definition(
        self, rule_id: str, source: str, role_slot: Optional[int] = None,
        parent_rule_ids: Optional[Sequence[str]] = None,
        *, kind: str = "role", confidence_bp: int = 8000,
    ) -> NativeGridWorldModel: ...
    def set_relational_definition_weight(
        self, rule_id: str, confidence_bp: int,
    ) -> dict[str, Any]: ...
    def add_relational_acquisition_rule(
        self, rule_id: str, source: str, parent_rule_ids: Optional[Sequence[str]] = None,
        abstain_margin: float = 0.0,
    ) -> NativeGridWorldModel: ...
    def evaluate_relational_acquisition_rule(
        self, rule_id: str, candidate_facts: _SceneFacts,
        history_facts: Optional[_SceneFacts] = None, *,
        editor_scores: Optional[dict[int, float]] = None,
        disabled_definition: Optional[str] = None,
    ) -> _RelationalAcquisitionEvaluation: ...
    def set_relational_definition_active(self, rule_id: str, active: bool) -> _RelationalActivationReport: ...
    @property
    def initial_rule_id(self) -> str: ...
    def install_spatial_editor(self, *, seed: int) -> NativeGridWorldModel: ...
    def revise_language(self, constraint: dict[str, Any]) -> NativeGridWorldModel: ...
    def check_spatial_edit_admissible(self, edit: dict[str, Any]) -> tuple[bool, Optional[str]]: ...
    def enumerate_spatial_edits(
        self, *, target: Optional[str] = None, limit: int = 16, seed: int, shared_seed: bool = False,
    ) -> list[dict[str, Any]]: ...
    def apply_spatial_edit(self, edit: dict[str, Any], *, seed: int) -> tuple[NativeGridWorldModel, str]: ...
    def apply_spatial_edit_control(self, edit: dict[str, Any], *, seed: int) -> tuple[NativeGridWorldModel, str]: ...
    def summarize_history(
        self, frames: Sequence[bytes], *, role_features: Optional[Sequence[Sequence[float]]] = None,
    ) -> bytes: ...
    def score_spatial_edits(
        self, history_summary: bytes, edits: Sequence[dict[str, Any]], *, rule: str,
    ) -> list[dict[str, Any]]: ...
    def fit_spatial_edit_preference(
        self, history_summary: bytes, left: dict[str, Any], right: dict[str, Any],
        left_loss: float, right_loss: float, *, rule: str, learning_rate: float = 1.0e-3,
    ) -> Optional[dict[str, Any]]: ...
    @property
    def last_gradient_norms(self) -> dict[str, float]: ...
    def parameter_norms(self) -> dict[str, float]: ...
    def attention_kl(
        self,
        frames: Sequence[bytes],
        available_actions: Sequence[int],
        action: dict[str, int],
        **kwargs: Unpack[_GridWorldAttentionKlKwargs],
    ) -> _GridWorldAttentionKl: ...
    def fork(self, *, reset_optimizer: bool = False) -> NativeGridWorldModel: ...
    def save(self, path: Union[str, PathLike[str]]) -> str: ...
    @staticmethod
    def restore(
        path: Union[str, PathLike[str]], *, snapshot_identity: str, device: int, memory_budget_bytes: int,
    ) -> NativeGridWorldModel: ...

class NativeCausalCache:
    """Mutable GPU-resident KV cache for incremental causal decoding (Qwen4 MoE)."""

    @property
    def seq_len(self) -> int: ...
    @property
    def max_seq_len(self) -> int: ...
    @property
    def populated_slots(self) -> int: ...
    @property
    def rope_delta(self) -> int: ...

class NativeHiddenState:
    """One FP32 post-norm last-token hidden vector ``[1, hidden_size]`` retaining its native allocation."""

    @property
    def shape(self) -> tuple[int, int]: ...
    @property
    def hidden_size(self) -> int: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __dlpack__(self, stream: Optional[int] = None) -> Any: ...
    def read(self) -> list[float]: ...

class _CausalForwardRequired(TypedDict):
    prediction_position: int

class _CausalForwardKwargs(_CausalForwardRequired, total=False):
    history_span: Optional[tuple[int, int]]
    include_acquired: bool
    disabled_definition: Optional[str]
    cache: Optional[NativeCausalCache]
    pixel_values: Optional[Any]
    grid_thw: Optional[Sequence[tuple[int, int, int]]]
    image_token_spans: Optional[Sequence[tuple[int, int]]]

class NativeCausalModel:
    """Native decoder with canonical acquired definitions and atomic candidate training."""

    @staticmethod
    def from_checkpoint(
        directory: _Path, *, device: int, memory_budget_bytes: int, max_context: int,
        ple_storage: Literal["host_pinned", "device"] = "host_pinned",
    ) -> NativeCausalModel: ...
    def save_snapshot(self, path: _Path, *, application_state: bytes) -> str: ...
    @staticmethod
    def from_snapshot(
        path: _Path, *, snapshot_identity: str, device: int, memory_budget_bytes: int,
        base_checkpoint_dir: Optional[_Path] = None,
    ) -> tuple[NativeCausalModel, bytes]: ...
    def new_cache(self, max_seq_len: Optional[int] = None) -> NativeCausalCache: ...
    def forward(
        self,
        token_ids: Sequence[int],
        **kwargs: Unpack[_CausalForwardKwargs],
    ) -> NativeLogits:
        """Run the active decoder, disable one named callee, or select the original decoder."""
        ...
    def fork_grid(self, *, seed: int, insertion_layer: int = 17) -> NativeCausalModel: ...
    def fork_grid_priors(
        self, counts: Sequence[Sequence[int]], *, progress_prior: float,
    ) -> NativeCausalModel: ...
    def observe_grid(
        self, frame: Sequence[Sequence[int]], *, memory: Optional[NativeGridMemory], turn_start: bool,
        executed_action: Optional[dict[str, int]] = None, disabled_definition: Optional[str] = None,
    ) -> NativeGridMemory: ...
    def predict_grid_actions(
        self, memory: NativeGridMemory, queries: Sequence[_GridQuery], *, disabled_definition: Optional[str] = None,
    ) -> list[_GridPrediction]: ...
    def predict_grid_progress(
        self, memory: NativeGridMemory, available_actions: Sequence[int], actions: Sequence[dict[str, int]],
        *, disabled_definition: Optional[str] = None,
    ) -> list[_GridProgress]: ...
    def fit_grid_batch(
        self, examples: Sequence[tuple[NativeGridMemory, _GridQuery, int, Optional[float]]],
        *, shared_only: bool = False, definition_only: bool = False, color_weights: Optional[Sequence[float]] = None,
    ) -> tuple[float, float, int]: ...
    def fork_grid_function_comparison(
        self, definition_id: str, *, seed: int,
    ) -> tuple[NativeCausalModel, NativeCausalModel]:
        """Return acquired and fixed-recurrent versions with independent zero-initialized connections."""
        ...
    @property
    def comparison_function(self) -> Optional[str]: ...
    def fork_grid_editor(self, *, seed: int) -> NativeCausalModel: ...
    @property
    def program_id(self) -> str: ...
    @property
    def initial_rule_id(self) -> str: ...
    def enumerate_edits(
        self, *, target: Optional[str], limit: int, seed: int, shared_seed: bool = False,
    ) -> list[dict[str, Any]]: ...
    def score_edits(
        self, memory: NativeGridMemory, edits: Sequence[dict[str, Any]], *, rule_id: str,
    ) -> list[dict[str, Any]]: ...
    def apply_edit(self, edit: dict[str, Any], *, seed: int) -> tuple[NativeCausalModel, str]: ...
    def apply_edit_control(self, edit: dict[str, Any], *, seed: int) -> tuple[NativeCausalModel, str]: ...
    def fit_edit_preference(
        self, memory: NativeGridMemory, left_edit: dict[str, Any], right_edit: dict[str, Any],
        *, left_loss: float, right_loss: float, rule_id: str,
    ) -> Optional[tuple[float, float, int]]: ...
    def fork_trainable(self, *, down_projection_layer: int) -> NativeCausalModel: ...
    def fork_candidate(self) -> NativeCausalModel: ...
    def acquisition_language(
        self, *, insertion_layer: int = 17, language_version: int = 1,
        raw_token_ids: Optional[Sequence[int]] = None,
    ) -> str:
        """Exact native context/schema.

        V20 adds retained-reference prefix admission to v19's compact metadata.
        V21 adds the explicit original-ID suffix cost contract, preserving rows-v5.
        V22 selects rows-v6: self-delimited bodies and existing-physical-alias references.
        V23 also bounds prospective rows by remaining original-ID suffix capacity.
        V24 selects rows-v7: ordered named bodies with weights and ops tables.
        V25 selects numerical-expressions-v1: weights and one return expression,
        lowered left-to-right in postorder; its suffix cost contract is v2.
        V26 also checks known parent prerequisites before committing partial tags,
        while child expressions retain their unknown future value domains.
        V27 checks prospective child types through source-selected ancestors with
        known siblings, reaching the current definition's output contract at the root.
        V28 propagates canonical partial shape constraints through unknown siblings
        and scalar tails, sharing the concrete IR type owner.
        V29 also reserves mandatory unopened expression occurrences and roots against
        the global node cap; canonical leaf infeasibility can strengthen a hole to two.
        V30 selects numerical-expressions-v2: child slots may explicitly reference
        closed body-local operation IDs; each source occurrence still counts once.
        Its original-ID suffix contract is v3; root values remain operation tuples.
        V31 selects numerical-expressions-v3 with identical authored syntax and
        context3/output-dependencies-v2. Canonical SSA/formal identities and exact
        positive zeros remove proven irrelevant Select conditions. The same facts
        govern prefix/reference choices, complete decoding and original-source fork.
        Unknown values remain unknown; this does not prove general nonconstancy.
        V32 keeps that syntax/context and selects original-ID cost v4: selected
        literal numeric arrays reserve canonically required missing coordinates,
        separators and unfinished decimal tails before the same suffix and EOS.
        V33 uses cost v5: future literal/descriptor collection alternatives share
        the complete suffix, including uniquely known partial tags, separators,
        remaining fields and paid EOS. Each parent keeps its own typed minimum.
        V34 selects numerical-expressions-v4/context3/output-dependencies-v3.
        A separate local signed-zero-or-NaN proof makes a Select condition >0
        provably false without replacing arithmetic or equating its values.
        Prefix trials, memo keys, complete decoding and original-source fork
        use the same transfer; callee JSON remains the existing five fields.
        V35 selects numerical-expressions-v5 and the explicit context marker
        entry_output_contract=possible-finite-nonzero-v1. Only the returned new
        entry rejects a proved entirely signed-zero-or-NaN result; unknown
        proofs and zero children/helpers remain allowed. The canonical proof
        follows all selected parents through unknown sibling/scalar/index
        fields, including completion shortcuts and original-source admission.
        Historical modes, graph/VJP, initialization and charged work are retained.
        V36 selects numerical-expressions-v6. Each ordered body contains weights,
        operation_count,return; the model's delimited count is exactly its emitted
        canonical operations, with root N-1. References cost source nodes but
        emit no operation. Counted prefix/root/decode/fork share the same owner;
        nested counts do not project flat row syntax or guarantee completion.
        V37 retains expressions-v6 and the exact count. Canonical Linear matrix
        domains constrain unknown source children from the closed parameter
        table. One index must work at both lengths; alternatives retain only
        shared facts. Vectors remain valid Parameter values. No index, shape
        or source expression is supplied, and completion is not guaranteed.
        V38 binds the pending source root to its actual definition before
        applying the early count/source reservation. Rereading a closed helper
        does not reserve the next entry's root against that helper's count.
        Global source usage, other roots, exact N and original-ID/EOS bounds
        remain; historical masks through V37 retain their original behavior.
        V39 keeps these source/typed guards and uses necessary producer,
        dependency-frontier, row and shape bounds instead of searching for
        hypothetical future graphs. Prefixes can still reach dead ends; the
        actual completed graph must pass canonical output/dependency admission.
        V40 retains V39 admission and exposes observed empty-mask rejections
        through filter_with_rejections, without another filtering traversal.
        V41 keeps rejection feedback and necessary continuation bounds while
        using weights/return bodies without a preselected operation_count.
        Actual postorder determines the output through numerical-expressions-v5;
        scalar-resource, dependency and finite-feature admission remain enabled.
        Source/lowered caps and paid original-ID/EOS bounds still apply.
        V42 additionally intersects Scan parent/callee prefixes with actual
        available pure state/item-to-state signatures through the same ABI owner
        as concrete Scan inference. It supplies no cell, operands or graph.
        The prompt/codec and all final admission rules remain unchanged.
        V43 also carries possible required helper/physical-parameter identities
        through all source-selected parents, including unfinished scalar tails.
        It joins closed value facts, canonical callee summaries and declared
        physical domains. Unknown numerical children and used Call arguments
        remain unrestricted. This necessary bound supplies no graph, does not
        guarantee completion or usefulness, and preserves V1–V42 behavior.
        V44 uses numerical-rows-v8: the existing named weights/ops flat codec
        with preceding-row value operands and actual-last-row output. It keeps
        context3/dependency-v3, predicate/value proofs, entry finite-feature
        eligibility, current necessary continuation and collection cost-v5,
        original-ID row capacity and captured empty-mask rejections. It adds no
        nested source expressions, supplied graph or new numerical operation.
        Historical languages1–43 remain unchanged; useful acquisition requires
        actual completion, native admission, training and qualification.
        V45/numerical-rows-v9 reserves unfinished flat tags and their whole
        mandatory field tails through ordered-structural-subsequence-v6.
        Each current typed operation alternative owns its own suffix cost,
        including collection choices, outer closures and paid EOS. Generic
        monotone row capacity and historical V1–V44 behavior are unchanged.
        No future graph is searched or supplied; completion is not guaranteed.
        V46/numerical-rows-v10 adds FP32 matmul(left,right): A[M,K] * B[K,N]
        produces [M,N] without transposition or broadcasting. Parameter reads
        remain explicit and Linear keeps its physical [out,in] weights.
        The descriptor adds canonical_schema_sha256 for the wheel resource;
        its identity is required by the native mask. Historical packets and
        readers retain their original operation domain. Necessary continuations,
        cost-v6 and completed dependency/feature admission remain authoritative.
        V47/numerical-rows-v11 binds supplied numerical formals as values 0..a-1,
        where a is TensorSignature::arguments(1).len(), excluding raw tokens.
        Causal has H[T,width]; Pure has one [1,width] input per input_widths entry.
        Authored row i yields value a+i; nonempty R rows return a+R-1. The reader
        emits each canonical Argument binding once. Unused bindings count nodes:
        across new bodies sum(R)<=64 and sum(a+R)<=64. Original-ID/EOS costs
        charge actual source only. Explicit Argument remains a paid source row.
        Output must depend on raw tokens OR a numerical input, with every new
        helper/constant reaching it and the same finite-feature admission.
        No weight, projection or graph is supplied. The five packet fields,
        canonical schema resource, cost-v6 and historical languages are unchanged.
        V48/numerical-rows-v12 also binds the body's p declared parameters:
        values a..a+p-1 read weights 0..p-1; authored row i produces a+p+i,
        and nonempty R returns a+p+R-1. The same reader emits ordinary Parameter
        nodes after its Argument nodes, counting sum(a+p+R)<=64, including unused
        bindings and each body's aliases. Explicit Parameter remains a paid row.
        Shapes and declarations stay model-authored; physical aliases deduplicate
        scalars, not binding nodes. Required source declarations and output use
        remain mandatory. Available parameter values do not prove output use.
        V49/numerical-rows-v13 retains that grammar and binding semantics with
        limits.nodes=32 for new definitions: sum(R)<=32 and sum(a+p+R)<=32.
        The same bound governs schema, prefix masks and full original-source
        admission. Unused bindings and aliases count; retained functions and
        historical languages keep their original node limits.
        """
        ...
    def fork_acquired(
        self, definition_json: str, parameter_values: dict[str, Sequence[float]], *,
        insertion_layer: int = 17, train_down_projection: bool = True,
        source_encoding: str = "funcdef-json-v1",
        require_output_dependencies: bool = False,
    ) -> NativeCausalModel:
        """Original-source admission and allocation through the native owner.

        numerical-expressions-v3 requires value-aware dependency admission even
        when the legacy require_output_dependencies keyword is false. Older
        source encodings retain that keyword's original semantics.
        numerical-rows-v8/v9/v10/v11/v12 use the named flat codec with predicate-aware v3
        dependency and finite-feature entry admission regardless of that keyword.
        It forwards the original source through the shared native constructor.
        numerical-rows-v10/v11/v12 admit FP32 matmul between available values.
        Older encodings, including funcdef-json-v1, reject the operation.
        numerical-rows-v11 uses the same formal-value elaboration as packet 47,
        retaining nonempty authored bodies and counting every canonical binding.
        numerical-rows-v12 adds ordinary Parameter bindings for the actual table
        after the formals, through the same reader as packet 48.
        numerical-rows-v13 selects the same reader with the 32-node contract of
        packet 49 before native allocation or compilation. Canonical IR and
        previously saved functions retain their existing limits and semantics.
        """
        ...
    @property
    def adaptation_manifest(self) -> str: ...
    @property
    def function_definitions(self) -> str: ...
    def fit_binary(
        self, token_ids: Sequence[Sequence[int]], *, prediction_positions: Sequence[int],
        outcomes: Sequence[bool], negative_token_id: int, positive_token_id: int,
        history_spans: Optional[Sequence[tuple[int, int]]] = None,
    ) -> tuple[float, float, int]:
        """Raise NativeFunctionResultNonFiniteError for an observed nonfinite function result.

        Parameters, optimizer state and completed updates remain unchanged.
        Other numerical or infrastructure failures remain ordinary errors.
        """
        ...
    def fit_tokens(
        self, token_ids: Sequence[Sequence[int]], *, prediction_positions: Sequence[int],
        target_ids: Sequence[int],
        history_spans: Optional[Sequence[tuple[int, int]]] = None,
        train_acquired: bool = False,
    ) -> tuple[float, float, int]:
        """Full-vocabulary CE on down only, or the current trainable set when opted in."""
        ...
    @property
    def checkpoint_identity(self) -> str: ...
    @property
    def optimizer_steps(self) -> dict[str, int]: ...
    @property
    def max_context(self) -> int: ...
    @property
    def vocabulary_size(self) -> int: ...
    @property
    def model_type(self) -> str: ...
    @property
    def hidden_size(self) -> Optional[int]: ...
    @property
    def ple_storage(self) -> Optional[str]: ...
    @property
    def has_vision(self) -> bool: ...
    @property
    def image_token_id(self) -> Optional[int]: ...

class NativeAcquisitionMask:
    """Intersect byte-token masks with the selected native acquisition contract."""

    def __init__(self, language_json: str, token_bytes: Sequence[bytes]) -> None: ...
    def filter(
        self, prefix: bytes, allowed_mask: bytes, *, remaining_tokens: Optional[int] = None,
    ) -> bytes:
        """V21–45 require positive remaining original IDs including this choice and paid EOS.

        Earlier languages omit the argument. The ordered structural lower bound
        is necessary; completed acquisition and native admission remain required.
        V21–24 use ordered-structural-subsequence-v1; V25–29 require v2;
        V30–31 require v3 for integer-or-tuple child values and decimal extensions.
        V32 requires v4 with typed literal-array obligations; other array forms
        and unknown cardinalities retain their conservative existing bounds.
        V33 requires v5 for future collection unions through the same full suffix;
        V34 retains v5 and adds explicit predicate-aware dependency admission.
        V35 retains v5 and adds its explicit fresh-entry feature eligibility.
        V36 retains v5 and adds the model-authored exact lowered count before
        the tree, through the existing count/typed/source-ancestor owners.
        V37 retains v5/expressions-v6 and adds the canonical closed Linear
        matrix domain before source children and through partial ancestors.
        V38 scopes the pending source root's early count reservation to its
        actual definition, preserving cumulative usage and all other bounds.
        V39 uses necessary continuation bounds without synthesizing future
        graphs; cache-backed source/domain guards and exact counts remain.
        selected arrays and descriptors retain their existing cursor owners.
        Expression bounds do not infer flat row capacity or prove completion.
        V44 applies the existing flat original-ID row capacity with collection
        cost-v5, necessary typed continuation and finite-feature entry admission.
        Preceding value operands and last-row output stay model-authored.
        V45 retains each unfinished flat tag's mandatory suffix before its
        closing quote, with the same current typed domain and cost-v6 coverage.
        This check does not replace the monotone row-capacity upper bound.
        """
        ...
    def filter_with_rejections(
        self, prefix: bytes, allowed_mask: bytes, *, remaining_tokens: int,
    ) -> tuple[bytes, Optional[str]]:
        """V40–V45: the same mask, with captured JSON facts only when it is empty.

        One traversal retains up to four observed rejected token/error samples
        in original token-ID order. Error text is bounded to 256 Unicode scalars,
        with explicit truncation and omitted-candidate counts. The report binds
        the exact language, prefix, grammar mask and remaining original IDs.
        It neither retries admission nor selects or repairs a graph. An empty
        input mask has zero candidates and samples. A nonempty result has None.
        """
        ...
    def completion_state(self, prefix: bytes) -> str:
        """Version4–48 prefix facts as JSON; no token selection or final admission.

        The seven fields and record version 1 are unchanged. In V47, last_value
        and compatible_outputs include bound canonical formals. They prove
        neither a nonempty authored body nor input use; entry_completed still
        requires authored rows and the complete admitted entry definition.
        V48 includes bound Parameter values too. Its unread_constants counts
        implicit reads but still makes no output reachability claim.
        """
    def decode_definition(self, source_bytes: bytes) -> str:
        """Elaborate complete v7–48 source with its captured context; v31–33 also apply
        the same value-aware admission before returning canonical initializer input.
        V34 explicitly uses predicate-aware v3 admission instead.
        numerical-expressions-v5 additionally enforces the explicit V35 entry
        feature contract through the same canonical original-source fork.
        numerical-expressions-v6 also checks the model's exact per-body count
        before the same initializer and feature fork, retaining original UTF-8.
        The shared complete-source reader validates the actual canonical graph
        without another hypothetical graph. V39 uses necessary bounds through
        the entire packet decode; legacy packets also run their captured prefix
        mode, which retains its search. Final output/dependency checks remain.
        V44 elaborates numerical-rows-v8 through the same flat reader and
        validates its completed graph with the captured context3/dependency-v3
        and finite-feature entry contract before seeded initialization.
        V45 uses that same completed flat-source path for numerical-rows-v9.
        V46 admits two-value FP32 matmul through numerical-rows-v10, the same
        canonical typed definitions, registry and physical parameter allocator.
        Historical source encodings, including funcdef-json-v1, reject matmul.
        V47/numerical-rows-v11 emits canonical Argument bindings for supplied
        numerical formals once, then the authored rows with unchanged references.
        Empty authored ops is invalid even when formals exist. Both source and
        canonical node accounting use the same reader as prefix filtering and
        original-source construction; registry/allocation/restoration are shared.
        V48/numerical-rows-v12 emits the declared table's Parameter bindings
        after the formals, then authored rows. All canonical nodes count toward
        the shared cap; declarations and output-reaching dependencies stay checked.
        V49/numerical-rows-v13 applies its context's 32-node limit to both source
        rows and canonical bindings across new bodies, through this same reader
        and resource visitor. Existing functions are not charged to that bound.
        """

class _LogitSelection(TypedDict):
    raw_argmax: int
    raw_score: float
    selected: int
    selected_score: float
    logits_sha256: Optional[str]

class NativeLogits:
    """One complete FP32 vocabulary row retaining its native allocation."""

    @property
    def disabled_definition(self) -> Optional[str]:
        """Definition selected for this invocation."""
        ...
    @property
    def disabled_calls(self) -> int:
        """Number of calls replaced in the graph for this prefix."""
        ...
    @property
    def entrypoint(self) -> str:
        """Numerical entrypoint actually executed to produce this row."""
        ...
    def read(self, token_ids: Sequence[int]) -> list[float]:
        """Copy requested logits in caller order; requires host-io."""
        ...
    def select_greedy(
        self, allowed_mask: Optional[bytes] = None, compute_digest: bool = True
    ) -> _LogitSelection:
        """CUDA maxima with minimum-ID ties and optional full-row SHA256; requires host-io."""
        ...
    def select_categorical(
        self,
        allowed_mask: Optional[bytes] = None,
        *,
        seed: int,
        sequence: int,
        position: int,
        compute_digest: bool = True,
    ) -> _LogitSelection:
        """CUDA categorical draw at temperature one with a retained Philox address."""
        ...
    @property
    def prediction_position(self) -> int: ...
    @property
    def shape(self) -> tuple[int, int]: ...
    @property
    def last_hidden_state(self) -> Optional[NativeHiddenState]: ...
    @property
    def hidden_size(self) -> Optional[int]: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __dlpack__(self, stream: Optional[int] = None) -> Any: ...

_PublishedIdentity = tuple[bytes, int, bytes]
_NativeIdentityWords = tuple[int, int, int, int]
_MeasurementAvailability = Literal["not_executed", "incomplete", "obtained"]

class _UpdateCanaryMeasurement(TypedDict):
    evaluator_abi: int
    kind: int
    row_ordinal: int
    availability: _MeasurementAvailability
    reason: int
    measurement_bits: Optional[int]
    lower_bound_bits: int
    upper_bound_bits: int
    memory_used: int
    memory_limit: int
    work_used: int
    work_limit: int
    obligation_positions: tuple[int, ...]
    protected_member_offset: int
    protected_member_count: int
    protected_positions: tuple[int, ...]
    row_identity: _NativeIdentityWords
    row_content_identity: _NativeIdentityWords
    task_identity: _NativeIdentityWords
    identity: _NativeIdentityWords

class _UpdateForwardReceiptMaterial(TypedDict):
    role: int
    generation: int
    work_sequence: int
    scalar_type: int
    dimensions: tuple[int, int, int]
    strides_bytes: tuple[int, int, int]
    model_geometry_digest: bytes
    logits_digest: bytes
    identity: bytes
    canonical_bytes: bytes

class _UpdateForwardReceipt(TypedDict):
    role: int
    availability: _MeasurementAvailability
    material: Optional[_UpdateForwardReceiptMaterial]

class _UpdateMeasurements(TypedDict):
    schema: Literal[1]
    predecessor: _PublishedIdentity
    successor: Optional[_PublishedIdentity]
    bank: int
    model_generation: int
    model_geometry_digest: bytes
    transition_status: int
    selection: dict[str, Any]
    canaries: tuple[_UpdateCanaryMeasurement, ...]
    forward_receipts: tuple[_UpdateForwardReceipt, _UpdateForwardReceipt]
    canary_refusal: Optional[dict[str, Any]]

class SemanticCompletedMaterial:
    """Native-owned original material; construction is not public."""

    @property
    def identity(self) -> bytes: ...
    @property
    def bytes(self) -> bytes: ...
    @property
    def bytes_sha256(self) -> bytes: ...

class SemanticCompletedActionComponent:
    """Immutable cold projection of one completed action component."""

    @property
    def ordinal(self) -> int: ...
    @property
    def null(self) -> bool: ...
    @property
    def selected_index(self) -> int: ...
    @property
    def legal_count(self) -> int: ...
    @property
    def active_count(self) -> int: ...
    @property
    def pi_numerator(self) -> Any: ...
    @property
    def pi_denominator(self) -> Any: ...
    @property
    def importance_denominator(self) -> Any: ...
    @property
    def cumulative_mass_below(self) -> Any: ...
    @property
    def cdf_lower(self) -> int: ...
    @property
    def cdf_upper(self) -> int: ...
    @property
    def behavior_mass(self) -> int: ...
    @property
    def selected_rank(self) -> int: ...
    @property
    def draw(self) -> int: ...
    @property
    def proposal_ordinal(self) -> int: ...
    @property
    def stream_serial(self) -> int: ...
    @property
    def family_id(self) -> int: ...
    @property
    def action_law_generation(self) -> int: ...
    @property
    def model_generation_serial(self) -> int: ...
    @property
    def philox_key(self) -> tuple[int, int]: ...
    @property
    def philox_counter(self) -> tuple[int, int, int, int]: ...
    @property
    def final_mask(self) -> SemanticCompletedMaterial: ...
    @property
    def pwl_cell(self) -> SemanticCompletedMaterial: ...
    @property
    def active_set(self) -> SemanticCompletedMaterial: ...
    @property
    def vjp(self) -> SemanticCompletedMaterial: ...
    @property
    def receipt(self) -> SemanticCompletedMaterial: ...
    @property
    def decode_receipt(self) -> Optional[SemanticCompletedMaterial]: ...

class SemanticCompletedTextAction:
    """Immutable decoded text token action from a completed lane."""

    @property
    def source_slot(self) -> int: ...
    @property
    def token_id(self) -> int: ...

class SemanticCompletedDecodedEdit:
    """Immutable decoded structural edit from a completed lane."""

    @property
    def action_class(self) -> str: ...
    @property
    def opcode(self) -> Optional[int]: ...
    @property
    def target_handle(self) -> Optional[int]: ...
    @property
    def operands(self) -> list[Optional[int]]: ...
    @property
    def bindings(self) -> list[Optional[int]]: ...
    @property
    def qualifier_bundle(self) -> Optional[int]: ...
    @property
    def guard_descriptor(self) -> Optional[int]: ...
    @property
    def edges(self) -> list[Optional[int]]: ...
    @property
    def leaf_payload(self) -> Optional[int]: ...
    @property
    def decode_receipt(self) -> SemanticCompletedMaterial: ...

class SemanticCompletedActionLane:
    """Immutable cold projection of one candidate action lane."""

    @property
    def slot(self) -> int: ...
    @property
    def decoded_text_actions(self) -> tuple[SemanticCompletedTextAction, ...]: ...
    @property
    def decoded_edit_actions(self) -> tuple[SemanticCompletedDecodedEdit, ...]: ...
    @property
    def admitted(self) -> bool: ...
    @property
    def refusal_scope(self) -> Optional[tuple[str, int]]: ...
    @property
    def refusal_reason(self) -> Optional[str]: ...
    @property
    def admission(self) -> SemanticCompletedMaterial: ...
    @property
    def hard_decode_receipts(
        self,
    ) -> tuple[SemanticCompletedMaterial, SemanticCompletedMaterial]: ...

class SemanticCompletedTheoryDelta:
    """Immutable theory delta recorded by a completed proposal."""

    @property
    def kind(self) -> str: ...
    @property
    def delta(self) -> SemanticCompletedMaterial: ...
    @property
    def theory_generation(self) -> bytes: ...
    @property
    def verdict(self) -> str: ...
    @property
    def evidence(self) -> SemanticCompletedMaterial: ...
    @property
    def lane(self) -> int: ...
    @property
    def slot(self) -> int: ...

class SemanticCompletedTaskFacts:
    """Immutable evaluated task facts for one candidate lane."""

    @property
    def slot(self) -> int: ...
    @property
    def truth_codes(self) -> Optional[tuple[int, ...]]: ...
    @property
    def truth_kinds(self) -> Optional[tuple[str, ...]]: ...
    @property
    def correct(self) -> Optional[tuple[bool, ...]]: ...
    @property
    def attained(self) -> Optional[tuple[bool, ...]]: ...
    @property
    def correct_count(self) -> Optional[int]: ...
    @property
    def solves_expected_truths(self) -> Optional[bool]: ...
    @property
    def attained_count(self) -> Optional[int]: ...
    @property
    def all_goals_attained(self) -> Optional[bool]: ...
    @property
    def measured_work(self) -> int: ...
    @property
    def expected_g_bits(self) -> int: ...
    @property
    def expected_p_bits(self) -> int: ...
    @property
    def value_bits(self) -> int: ...
    @property
    def query_kinds(self) -> Optional[tuple[str, ...]]: ...
    @property
    def query_masses_bits(self) -> Optional[tuple[int, ...]]: ...
    @property
    def attainment_mass_bits(self) -> Optional[tuple[int, ...]]: ...
    @property
    def eligible(self) -> bool: ...

class SemanticCompletedLaneOutcome:
    """Immutable lane-level evaluation verdict."""

    @property
    def slot(self) -> int: ...
    @property
    def kind(self) -> str: ...
    @property
    def truth_codes(self) -> Optional[tuple[int, ...]]: ...
    @property
    def truth_kinds(self) -> Optional[tuple[str, ...]]: ...
    @property
    def refusal_kind(self) -> Optional[str]: ...

class SemanticCompletedTaskGround:
    """Immutable task-ground evaluation bundle for a completed proposal."""

    @property
    def identity(self) -> bytes: ...
    @property
    def witness(self) -> SemanticCompletedMaterial: ...
    @property
    def task_ground(self) -> tuple[Any, ...]: ...
    @property
    def scoring_law(self) -> SemanticCompletedMaterial: ...
    @property
    def scoring_weights(self) -> list[int]: ...
    @property
    def priority_levels(self) -> tuple[Any, ...]: ...
    @property
    def return_bound(self) -> int: ...
    @property
    def structural_cost_descriptor(self) -> tuple[Any, ...]: ...
    @property
    def task_identity(self) -> bytes: ...
    @property
    def query_identity(self) -> bytes: ...
    @property
    def theory_program_identity(self) -> bytes: ...
    @property
    def expected_result_identity(self) -> Optional[bytes]: ...
    @property
    def initial_result_identity(self) -> bytes: ...
    @property
    def base(self) -> tuple[Any, ...]: ...
    @property
    def expected_truth_codes(self) -> Optional[tuple[int, ...]]: ...
    @property
    def expected_truth_kinds(self) -> Optional[tuple[str, ...]]: ...
    @property
    def base_truth_codes(self) -> tuple[int, ...]: ...
    @property
    def base_truth_kinds(self) -> tuple[str, ...]: ...
    @property
    def semantic_goal_root(self) -> bytes: ...
    @property
    def authority_root(self) -> bytes: ...
    @property
    def mandatory_links_root(self) -> bytes: ...
    @property
    def constraints_root(self) -> bytes: ...
    @property
    def mandatory_link_count(self) -> int: ...
    @property
    def constraint_count(self) -> int: ...
    @property
    def facts(self) -> tuple[SemanticCompletedTaskFacts, ...]: ...
    @property
    def lane_outcomes(self) -> tuple[SemanticCompletedLaneOutcome, ...]: ...

class SemanticCompletedEditSolution:
    """Immutable winning edit solution from a completed proposal."""

    @property
    def identity(self) -> bytes: ...
    @property
    def witness(self) -> SemanticCompletedMaterial: ...
    @property
    def selected_lane(self) -> int: ...
    @property
    def component_begin(self) -> int: ...
    @property
    def component_end(self) -> int: ...
    @property
    def edit_commands(self) -> int: ...
    @property
    def added_supports(self) -> int: ...
    @property
    def defined_truth_changes(self) -> int: ...
    @property
    def resulting_state_receipt(self) -> SemanticCompletedMaterial: ...

class SemanticCompletedActionProjection:
    """Immutable cold projection of one completed original Proposal."""

    @property
    def owner(self) -> SemanticCompletedMaterial: ...
    @property
    def initial_prefill(self) -> Optional[SemanticCompletedMaterial]: ...
    @property
    def pre_action_checkpoint(self) -> Optional[SemanticCompletedMaterial]: ...
    @property
    def world_root(self) -> Optional[SemanticCompletedMaterial]: ...
    @property
    def schema_generation(self) -> SemanticCompletedMaterial: ...
    @property
    def engine_generation(self) -> SemanticCompletedMaterial: ...
    @property
    def action_law(self) -> SemanticCompletedMaterial: ...
    @property
    def edit_codebook(self) -> SemanticCompletedMaterial: ...
    @property
    def roster(self) -> SemanticCompletedMaterial: ...
    @property
    def estimator_bound(self) -> Optional[SemanticCompletedMaterial]: ...
    @property
    def predecessor_semantic_root_digest(self) -> bytes: ...
    @property
    def theory_deltas(self) -> tuple[SemanticCompletedTheoryDelta, ...]: ...
    @property
    def predecessor(self) -> tuple[Any, ...]: ...
    @property
    def successor(self) -> tuple[Any, ...]: ...
    @property
    def result_identity(self) -> bytes: ...
    @property
    def result_material(self) -> SemanticCompletedMaterial: ...
    @property
    def observation(self) -> SemanticCompletedMaterial: ...
    @property
    def base_logical_digest(self) -> bytes: ...
    @property
    def successor_logical_digest(self) -> bytes: ...
    @property
    def proposal_ordinal(self) -> int: ...
    @property
    def stream_serial(self) -> int: ...
    @property
    def family_id(self) -> int: ...
    @property
    def action_law_generation(self) -> int: ...
    @property
    def model_generation_serial(self) -> int: ...
    @property
    def winner(self) -> int: ...
    @property
    def actor_eligible(self) -> bool: ...
    @property
    def total_return_bits(self) -> int: ...
    @property
    def total_return(self) -> float: ...
    @property
    def batch_root(self) -> bytes: ...
    @property
    def batch_receipt(self) -> SemanticCompletedMaterial: ...
    @property
    def action_rng_base(self) -> SemanticCompletedMaterial: ...
    @property
    def action_rng_successor(self) -> SemanticCompletedMaterial: ...
    @property
    def base_logical_state(self) -> SemanticCompletedMaterial: ...
    @property
    def successor_logical_state(self) -> SemanticCompletedMaterial: ...
    @property
    def slot_zero_admission(self) -> SemanticCompletedMaterial: ...
    @property
    def slot_zero_admitted(self) -> bool: ...
    @property
    def lanes(self) -> tuple[SemanticCompletedActionLane, ...]: ...
    @property
    def components(self) -> tuple[SemanticCompletedActionComponent, ...]: ...
    @property
    def task_ground(self) -> SemanticCompletedTaskGround: ...
    @property
    def edit_solution(self) -> Optional[SemanticCompletedEditSolution]: ...
    @property
    def attempt_receipt(self) -> SemanticCompletedMaterial: ...

class SemanticProgramImage:
    """Immutable authored native forest; selected generations remain Session-owned."""
    def __init__(
        self, *, roots: tuple[int, ...], nodes: tuple[Any, ...],
        rule_blocks: tuple[Any, ...], mutation_capacity: int,
    ) -> None: ...
    @property
    def material(self) -> bytes:
        """Canonical declaration bytes, including the original mutation capacity."""
        ...
    @property
    def mutation_capacity(self) -> int: ...

class SemanticWorldDeclaration:
    """Complete immutable common-world declaration; identities stay in native metadata.

    Each contexts row is (source6, context_view, signed_program, rule_cells,
    query_views). The native parser owns exact nested tags, arities and bounds.
    The source6 image owner is retained, never reconstructed by a dependent caller.

    A signed rule row is (ordinal, head, body, gate_event), with an optional
    fifth field, bernoulli_variable. The initial probability of that variable
    must equal (cell_code - 1) / 32768. One original rule cell controls each
    linked variable across the declaration. All groundings at a fractional
    weight share its event. Measure uses the code in the acquired bank, with
    private edits applied only to their candidate.
    """
    def __init__(
        self, *, contexts: tuple[tuple[Any, ...], ...],
        event_nodes: tuple[tuple[Any, ...], ...],
        measure_factors: tuple[tuple[Any, ...], ...],
        numeric_law: tuple[str, str, str, str, str],
        capacities: tuple[int, int, int, int, int, int, int, int],
    ) -> None: ...
    @staticmethod
    def from_material(material: bytes) -> SemanticWorldDeclaration: ...
    @staticmethod
    def capacity_requirements(
        *, contexts: tuple[tuple[Any, ...], ...],
        event_nodes: tuple[tuple[Any, ...], ...],
        measure_factors: tuple[tuple[Any, ...], ...],
        numeric_law: tuple[str, str, str, str, str],
    ) -> tuple[int, int, int, int, int, int, int, int]:
        """Native full-source workspace geometry; no CUDA allocation or evaluation."""
        ...
    @property
    def material(self) -> bytes: ...
    @property
    def identity(self) -> bytes: ...
    @property
    def context_local_identities(self) -> tuple[bytes, ...]: ...
    @property
    def context_count(self) -> int: ...
    def feedback_schema(self, statement_bytes: int) -> tuple[Any, ...]:
        """Structural tuple11; task answers and world identities do not seed it."""
        ...

class SemanticWorldOwner:
    """Common allocation lifetime and namespace; publication remains Session-owned."""
    def __init__(
        self, *, declaration: SemanticWorldDeclaration, seed_material: bytes,
    ) -> None:
        """Canonical unsigned minimal big-endian original seed; zero is one zero byte."""
        ...
    def context_source(self, context_index: int) -> SemanticContextSource: ...

class SemanticContextSource:
    """Original context/source binding, constructed only by its common world owner."""
    @property
    def original_source(
        self,
    ) -> tuple[str, str, Optional[str], tuple[tuple[str, int], ...],
               tuple[int, ...], SemanticProgramImage]: ...
    @property
    def world_declaration(self) -> SemanticWorldDeclaration: ...
    @property
    def material(self) -> bytes: ...
    @property
    def world_identity(self) -> bytes: ...
    @property
    def context_identity(self) -> bytes: ...
    @property
    def context_index(self) -> int: ...

class _OwnedCompilerDiagnostic:
    """Immutable original compiler payload; no public constructor.

    These exact native types are exported for authenticated error recognition.
    Acquire the projection workspace before str/encode/JSON and retain it with
    every derived object. Scalar extent getters share pre-acquired metadata:
    retain this payload while using those scalars. The returned workspace also
    retains the authentic payload, not only the original capacity pool.
    """
    def __str__(self) -> str: ...
    def text_utf8_bytes(self) -> int: ...
    def format_workspace_bytes(self) -> int: ...
    def reserve_projection_workspace(
        self, material_source: SemanticMaterialSource, allocation_bytes: int,
    ) -> SemanticMaterialReadWorkspace: ...

class _OwnedCompilerError(RuntimeError):
    """Original args[0] is _OwnedCompilerDiagnostic, not a copied string.

    Native custody survives reassignment of args. Standard traceback, cause,
    context and notes remain mutable; none grant early allocation retirement.
    """

class SemanticMaterialBytes:
    """Immutable byte-buffer view retaining the original bounded native allocation.

    No public constructor. Slices and read-only memoryviews share that owner;
    converting to a separate bytes object is not a bounded checkpoint handoff.
    """
    def __len__(self) -> int: ...
    def slice(self, begin: int, end: int) -> SemanticMaterialBytes: ...
    def range_equals(self, begin: int, end: int, source: Any) -> bool: ...
    def reserve_read_workspace(self, allocation_bytes: int) -> SemanticMaterialReadWorkspace: ...

class SemanticMaterialReadWorkspace:
    """Original-pool auxiliary lease; no public constructor or early release.

    Reserve a finite parser/container bound before creating those objects.
    Retain this issuer with every derived object until its last use. The issuer
    retains the same immutable material, including its original slice range.
    """
    ...

class SemanticMaterialSource:
    """Original process/store owner; no public constructor."""
    @property
    def store_identity(self) -> tuple[int, int]: ...
    def extend(self, material_source: _SealedReplayMaterialSource) -> None: ...
    def prepare_checkpoint_writer(self, capacity: int, working_bytes: int) -> SemanticMaterialWriter: ...
    def resolve_stored(self, sha256_hex: str, size: int) -> SemanticMaterialBytes: ...
    def reserve_read_workspace(self, allocation_bytes: int) -> SemanticMaterialReadWorkspace: ...

def prepare_material_source(
    material_source: _SealedReplayMaterialSource, max_material_bytes: int,
    max_material_store_bytes: int, max_resolved_material_bytes: int,
) -> SemanticMaterialSource: ...

class SemanticMaterialWriter:
    """Original pre-reserved producer output; no public constructor.

    Freeze a complete non-overlapping span partition before writing. Each span
    advances in order, while distinct spans may be produced in any order.
    Seal succeeds only once every byte in the declared extent is initialized.
    """
    def declare_spans(self, extent: int, spans: tuple[tuple[int, int], ...]) -> None: ...
    def write(self, offset: int, source: Any) -> None: ...
    def seal(self) -> SemanticMaterialBytes: ...

_LearningPhase = Literal["alignment", "fast", "consolidation"]
_LearningPhaseView = tuple[
    int, int, Literal["preserve", "zero", "master-from-effective", "phase"], int, int
]

class SemanticLearningPhaseRecipe:
    def __init__(
        self, *, source: _LearningPhase, target: _LearningPhase,
        phase_index: int, completed_updates_index: int,
        views: Sequence[_LearningPhaseView],
    ) -> None: ...
    @property
    def recipe_digest(self) -> bytes: ...
    @property
    def source(self) -> _LearningPhase: ...
    @property
    def target(self) -> _LearningPhase: ...
    @property
    def phase_index(self) -> int: ...
    @property
    def completed_updates_index(self) -> int: ...
    @property
    def views(self) -> tuple[_LearningPhaseView, ...]: ...


class DirectSemanticSession:
    """Direct 2-slab GPU semantic transition session with CUDA graph capture."""
    def __init__(
        self,
        *,
        device: int = 0,
        memory_bytes: int = ...,
        capacities: tuple[int, int, int, int] = (16, 256, 512, 512),
        admission_limits: tuple[int, int, int, int] = (256, 4096, 4096, 65536),
        predicates: Sequence[Any],
        records: Sequence[Any],
        supports: Sequence[Any],
        program_image: Optional[Any] = None,
        context_source: Optional[SemanticContextSource] = None,
        share_provider_from: Optional[DirectSemanticSession] = None,
        frozen_context_from: Optional[DirectSemanticSession] = None,
        frozen_member_index: Optional[int] = None,
    ) -> None: ...
    def close(self) -> None: ...
    def stream_ptr(self) -> int: ...
    def device_ordinal(self) -> int: ...
    def slab_bytes(self) -> int: ...
    def active_slab_index(self) -> int: ...
    def candidate_slab_index(self) -> Optional[int]: ...
    def ensure_candidate_slab(self) -> int: ...
    def slab_dlpack(self, slab_index: int) -> Any: ...
    def published_state(self) -> dict[str, Any]: ...
    def encode_rule_insertion(
        self,
        head_pred: int,
        head_vars: Sequence[int],
        body0_pred: int,
        body0_vars: Sequence[int],
        body1_pred: int,
        body1_vars: Sequence[int],
        block_ordinal: int = 0,
    ) -> list[int]: ...
    @staticmethod
    def freeze_model_contexts(
        sessions: Sequence[DirectSemanticSession],
    ) -> tuple[int, bytes, str]: ...
    def handoff_model_context(
        self,
        target: DirectSemanticSession,
        *,
        metadata: Any,
        source: Any,
        prefix: Any,
        records: Any,
        non_model_tensors: Any,
        model_views: Any,
        allocate_candidate_slab: bool = True,
    ) -> dict[str, Any]: ...
    def capture_segment(
        self,
        step_kinds: Sequence[str],
        step_callback: Any,
        authority_decisions: Optional[Any] = None,
        forward_stream_spec: Optional[Any] = None,
        phased_update: bool = False,
    ) -> int: ...
    def launch_segment(
        self,
        segment_id: int,
        authority_decisions: Optional[Any] = None,
        observe_resources: bool = True,
        operation_ordinal: int = 0,
    ) -> None: ...
    def observe_segment(self, segment_id: int) -> list[dict[str, Any]]: ...
    def release_segment(self, segment_id: int) -> None: ...
    def configure_retention_anchor(
        self, anchor_lower_bound: Optional[float] = None
    ) -> dict[str, Any]: ...
    def retention_anchor_state(self) -> dict[str, Any]: ...
    def save_checkpoint(self, path: str) -> dict[str, Any]: ...
    @staticmethod
    def restore_checkpoint(
        path: str,
        *,
        device: int = 0,
        memory_bytes: int = ...,
        capacities: tuple[int, int, int, int] = (16, 256, 512, 512),
        statements: Any,
        supports: Any,
        source: Any,
        queries: Any,
        scoring: Any,
        truth_masks: Any,
        actor_eligible: Any,
        task_ground: Any,
        priority_levels: Any,
        semantic_context: Any,
        training_domain: Optional[Any] = None,
        initial_program_source: Optional[str] = None,
        program_image: Optional[Any] = None,
        rule_library: Optional[Any] = None,
        allocate_candidate_slab: bool = True,
        frozen_context_from: Optional[DirectSemanticSession] = None,
        frozen_member_index: Optional[int] = None,
        evaluation_intervention: Optional[str] = None,
    ) -> DirectSemanticSession: ...
    def __getattr__(self, name: str) -> Any: ...
# ---------------------------------------------------------------------------
# Native relation provenance
# ---------------------------------------------------------------------------

_RelationScalarType = Literal[
    "u32", "u64", "i32", "i64", "f32", "f64", "bool", "symbol"
]
_RelationScalarValue = Union[int, float, bool]

class _RelationRole(TypedDict):
    name: str
    sort: Optional[str]
    type: _RelationScalarType

class _OptionalRelationRoleFields(TypedDict, total=False):
    sort: Optional[str]
    type: _RelationScalarType

class _RelationRoleInput(_OptionalRelationRoleFields):
    name: str

class _RelationProvenanceSpan(TypedDict):
    start: int
    end: int

class _RelationProvenanceRecord(TypedDict):
    source: Optional[str]
    document: Optional[str]
    span: Optional[_RelationProvenanceSpan]
    content_hash: Optional[str]
    kind: Optional[str]
    polarity: Optional[str]

class _RelationProvenanceRecordInput(TypedDict, total=False):
    source: Optional[str]
    document: Optional[str]
    span: Optional[_RelationProvenanceSpan]
    content_hash: Optional[str]
    kind: Optional[str]
    polarity: Optional[str]

class _RelationExactCell(TypedDict):
    type: _RelationScalarType
    hex: str

class _RelationTupleFactInput(TypedDict):
    tuple: Sequence[_RelationScalarValue]
    provenance: Sequence[_RelationProvenanceRecordInput]

class _RelationExactFactInput(TypedDict):
    cells: Sequence[_RelationExactCell]
    provenance: Sequence[_RelationProvenanceRecordInput]

_RelationFactInput = Union[_RelationTupleFactInput, _RelationExactFactInput]

class _RelationFact(TypedDict):
    identity: str
    tuple: list[_RelationScalarValue]
    cells: list[_RelationExactCell]
    provenance: list[_RelationProvenanceRecord]

class _RelationSnapshot(TypedDict):
    relation: str
    metadata_present: bool
    row_count: int
    roles: list[_RelationRole]
    facts: list[_RelationFact]

class _RelationSessionEvidence(TypedDict):
    program_hash: str
    relations: dict[str, _RelationSnapshot]

class _RelationManifestPredicate(TypedDict):
    name: str
    arity: int
    schema_sha256: str

class _RelationManifestFact(TypedDict):
    identity: str
    cells: list[_RelationExactCell]
    provenance: list[_RelationProvenanceRecord]

class _RelationProvenanceManifest(TypedDict):
    format: Literal["xlog.relation-provenance"]
    version: Literal[1]
    predicate: _RelationManifestPredicate
    row_count: int
    metadata_present: bool
    roles: list[_RelationRole]
    facts: list[_RelationManifestFact]

class _RelationProvenanceExport(TypedDict):
    columns: list[Any]
    manifest: _RelationProvenanceManifest

class _OptionalRelationDeltaFields(TypedDict, total=False):
    insert_columns: Any
    delete_columns: Any
    insert_facts: Sequence[_RelationFactInput]

class _RelationDeltaUpdate(_OptionalRelationDeltaFields):
    name: str

# ---------------------------------------------------------------------------
# Joint constraint carrier
# ---------------------------------------------------------------------------

SOLVER_ABI_IDENTITY: str

class CarrierRefused(RuntimeError): ...

class SolverResourceExhausted(RuntimeError): ...

class RelationMetadataError(ValueError):
    """A relation role or fact provenance value violates the compiled schema."""
    ...

DEFAULT_MAX_DERIVATIONS_PER_ATOM: int
_TruthLiteral = Literal["true", "undefined", "false"]
_PremiseKindLiteral = Literal[
    "positive",
    "negated",
    "know",
    "not_know",
    "possible",
    "not_possible",
    "comparison",
    "assignment",
]
_LogicScalar = Union[bool, int, float, str]
_LogicRow = tuple[_LogicScalar, ...]

class ProvenanceAtom:
    @property
    def predicate(self) -> str: ...
    @property
    def tuple(self) -> _LogicRow: ...
    @property
    def truth(self) -> _TruthLiteral: ...
    def format_atom(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...

class PremiseRef:
    @property
    def kind(self) -> _PremiseKindLiteral: ...
    @property
    def text(self) -> str: ...
    @property
    def atom(self) -> Optional[ProvenanceAtom]: ...
    @property
    def node_id(self) -> Optional[int]: ...
    def to_dict(self) -> dict[str, Any]: ...

class DerivationStep:
    @property
    def rule_index(self) -> int: ...
    @property
    def rule_text(self) -> str: ...
    @property
    def premises(self) -> list[PremiseRef]: ...
    def to_dict(self) -> dict[str, Any]: ...

class ProvenanceNode:
    @property
    def id(self) -> int: ...
    @property
    def atom(self) -> ProvenanceAtom: ...
    @property
    def is_edb(self) -> bool: ...
    @property
    def truncated_by_depth(self) -> bool: ...
    @property
    def truncated_by_cycle(self) -> bool: ...
    @property
    def truncated_by_derivations(self) -> bool: ...
    @property
    def truncated_by_node_limit(self) -> bool: ...
    @property
    def derivations(self) -> list[DerivationStep]: ...
    def to_dict(self) -> dict[str, Any]: ...

class WhyProvenanceDag:
    @property
    def target(self) -> ProvenanceAtom: ...
    @property
    def root_id(self) -> int: ...
    @property
    def nodes(self) -> list[ProvenanceNode]: ...
    @property
    def truncated_by_node_limit(self) -> bool: ...
    def root(self) -> ProvenanceNode: ...
    def node(self, node_id: int) -> Optional[ProvenanceNode]: ...
    def is_explained(self) -> bool: ...
    def is_truncated(self) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...

class DeviceColumn:
    """One CUDA allocation viewed through the unversioned DLPack protocol."""

    @property
    def scalar_type(self) -> str: ...
    @property
    def shape(self) -> tuple[int]: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __dlpack__(
        self,
        *,
        stream: Optional[int] = None,
        max_version: Optional[tuple[int, int]] = None,
        dl_device: Optional[tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ) -> Any: ...

class DeviceRelation:
    """Fixed-capacity CUDA columns with a device-resident u32 row count.

    Only rows below the logical count are valid. Repeated imports of one
    column share its storage. The exported storage is isolated from the session.
    Pass the table directly to logic inputs in the same GpuContext to preserve
    the count, including for a zero-column relation. Native column sequences
    use the live prefix. Plain DLPack tensors use their full declared shape.
    """

    @property
    def capacity(self) -> int: ...
    @property
    def columns(self) -> tuple[DeviceColumn, ...]: ...
    @property
    def row_count(self) -> DeviceColumn: ...

class DeviceBounds:
    """Lower (true) and upper (possible) relations on the session's CUDA device.

    In a two-valued plan both fields return the same table. In a well-founded
    plan they may have different row counts and orders. Match rows by value.
    """

    @property
    def lower(self) -> DeviceRelation: ...
    @property
    def upper(self) -> DeviceRelation: ...

class ConstraintKeys:
    """Distinct keys from all violations matching a witness variable or index.

    Host values and scalar types are parallel tuples. A device projection
    has a single homogeneous column, or no table if no constraint matched.
    """

    @property
    def values(self) -> Optional[tuple[_LogicScalar, ...]]: ...
    @property
    def scalar_types(self) -> Optional[tuple[str, ...]]: ...
    @property
    def device(self) -> Optional[DeviceRelation]: ...
    @property
    def unmatched_constraint_indices(self) -> tuple[int, ...]: ...

class ConstraintViolation:
    """Immutable snapshot of one violated constraint before rollback.

    The count and sample describe projected rows of this constraint only.
    A truncated sample can be empty under strict device transfer controls.
    """

    @property
    def index(self) -> int: ...
    @property
    def relation_name(self) -> str: ...
    @property
    def body(self) -> Optional[str]: ...
    @property
    def witness_columns(self) -> tuple[str, ...]: ...
    @property
    def witnesses(self) -> tuple[_LogicRow, ...]: ...
    @property
    def witness_count(self) -> int: ...
    @property
    def truncated(self) -> bool: ...
    @property
    def device(self) -> Optional[DeviceRelation]: ...

class ConstraintViolationError(RuntimeError):
    """The staged change was rejected or the evaluated store violated a constraint."""

    violation: ConstraintViolation
    violations: Optional[tuple[ConstraintViolation, ...]]
    constraint_keys: Optional[ConstraintKeys]

class JointConstraintCarrier:
    def __init__(
        self,
        device: int,
        entities: int,
        domain_lanes: int,
        candidates: int,
        labels: int,
        fuel_limit: int,
    ) -> None: ...
    def register_schema(self, catalog_sha: str, solver_identity: str) -> None: ...
    def bind_signatures(
        self, head_masks: list[int], tail_masks: list[int]
    ) -> None: ...
    def export_buffer(self, name: str) -> Any: ...
    def solve_label_feasibility(self, abstain_label: int) -> None: ...
    def solve_label_map_top2(self) -> None: ...
    def solve_components_exact(
        self, comp_offsets: list[int], comp_indices: list[int]
    ) -> None: ...
    def note_producer_stream(self, external_stream: int) -> None: ...
    def note_consumer_stream(self, external_stream: int) -> None: ...
    @property
    def fuel_spent(self) -> int: ...

# ---------------------------------------------------------------------------
# Logic (pure Datalog, no probabilities)
# ---------------------------------------------------------------------------

class GpuContext:
    """One CUDA provider with a shared allocation budget and transfer settings."""

    def __init__(self, device: int = 0, memory_mb: int = 32768) -> None: ...
    def compile_logic(self, source: str) -> CompiledLogicProgram: ...
    def compile_logic_file(
        self, entrypoint: _Path, module_paths: Sequence[_Path] = ()
    ) -> CompiledLogicProgram: ...
    def sat_session(
        self, clauses: Sequence[Sequence[int]], *, num_vars: Optional[int] = None
    ) -> GpuSatSession: ...
    def host_transfer_stats(self) -> dict[str, int]:
        """Shared payload, metadata, kernel launch and observation counters."""
        ...
    def memory_stats(self) -> dict[str, Any]: ...

class LogicProgram:
    """Factory for compiling pure Datalog programs (no probabilistic facts)."""

    @staticmethod
    def compile(
        source: str,
        device: int = 0,
        memory_mb: int = 32768,
    ) -> CompiledLogicProgram: ...

    @staticmethod
    def compile_file(
        entrypoint: _Path,
        module_paths: Sequence[_Path] = (),
        device: int = 0,
        memory_mb: int = 32768,
    ) -> CompiledLogicProgram:
        """Compile an entry file and its complete transitive module closure."""
        ...

class CompiledLogicProgram:
    """A compiled GPU-resident Datalog program ready to evaluate."""

    def evaluate(
        self,
        dlpack_inputs: Optional[dict[str, Any]] = None,
        memory_mb: Optional[int] = None,
        max_iterations: Optional[int] = None,
        max_tuples_per_relation: Optional[int] = None,
        max_total_tuples: Optional[int] = None,
        max_eval_ms: Optional[int] = None,
    ) -> LogicEvalResult:
        """Evaluate the program, optionally supplying DLPack input relations and
        fail-closed execution quotas.

        *dlpack_inputs* maps each relation name to a DeviceRelation from the
        same GpuContext or to a sequence of CUDA columns. Native tables and
        columns validate their current device count before evaluation.
        Optional execution quotas enforce per-call memory, fixpoint iteration,
        per-relation tuple, total live-store tuple, and host-boundary wall-clock
        time limits. Returns a :class:`LogicEvalResult` containing one
        :class:`LogicQueryResult` per query atom in the program.
        """
        ...

    def memory_stats(self) -> dict[str, Any]:
        """Return memory-limit, current-allocation, and peak-memory diagnostics."""
        ...

    def rule_provenance(self) -> list[dict[str, Any]]:
        """Return rule ids, source kinds, trace hashes, and support relation ids."""
        ...

    def proof_traces(self) -> list[dict[str, Any]]:
        """Return direct query proof traces naming source facts and rule ids."""
        ...

    def session(self) -> LogicRelationSession:
        """Create a stateful session for incremental relation updates."""
        ...

    def evaluate_conditioned(
        self,
        prob_source: str,
        dlpack_inputs: Optional[dict[str, Union[DeviceRelation, Sequence[Any]]]] = None,
        memory_mb: Optional[int] = None,
    ) -> EpistemicEvalResult:
        """Run this epistemic program and condition an exact query on what it knows.

        Optional ``dlpack_inputs`` supplies caller-side CUDA input relations to the
        epistemic program before computing the accepted world view, using the same
        table or column sequence format as :meth:`evaluate`. When
        omitted, only facts declared in this program's own source feed the world view.
        If no world view is accepted, this method raises ``RuntimeError`` fail-closed
        rather than falling back to the unconditioned prior. Call
        :meth:`epistemic_evidence` first to inspect acceptance without raising.
        """
        ...

    def prepare_conditioned(
        self,
        prob_source: str,
        dlpack_inputs: Optional[dict[str, Union[DeviceRelation, Sequence[Any]]]] = None,
        memory_mb: Optional[int] = None,
    ) -> CompiledConditionedProgram:
        """Compile accepted evidence and an exact probabilistic circuit once.

        Optional ``dlpack_inputs`` supplies caller-side CUDA input relations to the
        epistemic program before conditioning. The returned handle can be evaluated
        repeatedly (with optional ``return_grads=True``) and supports atomic updates
        to independent probabilistic fact priors.
        """
        ...

    def epistemic_evidence(
        self, dlpack_inputs: Optional[dict[str, Union[DeviceRelation, Sequence[Any]]]] = None
    ) -> EpistemicEvidence:
        """Run this epistemic program and report what its world view accepted.

        Optional ``dlpack_inputs`` supplies caller-side CUDA input relations using
        the same format as :meth:`evaluate`.
        """
        ...

class CompiledConditionedProgram:
    """A reusable exact circuit conditioned on one accepted epistemic world view.

    Evaluations and weight updates on the same prepared circuit do not overlap.
    Only independent probabilistic fact entries may be changed.
    If a failed device update cannot be rolled back, this circuit and every clone
    become permanently invalid and all later operations raise ``RuntimeError``.
    """

    def evaluate(self, return_grads: bool = False) -> EpistemicEvalResult:
        """Evaluate the current priors without recompiling source or structure.

        When ``return_grads=True``, also computes exact literal log-weight gradients
        on GPU and populates ``num_vars``, ``grad_true``, and ``grad_false``.
        """
        ...

    def set_fact_probabilities(self, mapping: dict[int, float]) -> None:
        """Atomically update independent fact priors by CNF variable id.

        The entire mapping is validated before device mutation. Invalid ids,
        non-finite or out-of-range probabilities, annotated-disjunction choices,
        and compiler-introduced variables reject the complete batch.
        Each id is its :meth:`prob_var_map` list index. Index ``0`` is padding,
        never a mutable variable id.
        Updating a fact fixed by evidence preserves that assignment while changing
        its prior and the resulting evidence likelihood.
        A device-write failure is rolled back. If rollback also fails, the shared
        circuit is permanently invalidated and every later operation raises.
        """
        ...

    def prob_var_map(self) -> list[dict[str, Any]]:
        """Return the current CNF-variable map, including updated fact priors.

        The returned list is indexed by CNF variable id; index ``0`` is unused
        padding and has ``kind == "other"``. Waiting for the native shared state
        does not hold the Python GIL; the returned Python dictionaries are built
        after the native snapshot completes.
        """
        ...

class LogicRelationSession:
    """Persistent relation session for Datalog and well-founded semantics (WFS).

    Failed delta preparation leaves base rows and evidence unchanged. Ordinary
    plans can discard a consumed cache and rebuild it on the next evaluate().
    WFS deltas recompute both bounds before replacing the previous snapshot.
    Column arguments accept a DeviceRelation from the same GpuContext or a
    sequence of CUDA columns. Finish external writes before use. Validating
    a native table reads its scalar count. Replacements and native inserts
    detach stored rows from the caller's writable allocations.
    """

    def fork_cow(self) -> LogicRelationSession:
        """Fork inputs, evidence, generations and any evaluated snapshot.

        The program, provider, memory budget and transfer controls are shared.
        Callbacks, the last delta report and the mutable executor stay local.
        """
        ...

    def put_relation(self, name: str, dlpack_columns: Any) -> None:
        """Snapshot a native table or sequence of CUDA columns into the session."""
        ...

    def put_relation_rows(self, name: str, rows: Sequence[Sequence[str]]) -> None:
        """Parse typed lexical rows and upload them into a persistent relation."""
        ...

    def put_relation_with_provenance(
        self,
        name: str,
        dlpack_columns: Any,
        *,
        roles: Sequence[_RelationRoleInput],
        facts: Sequence[_RelationFactInput],
    ) -> _RelationSnapshot:
        """Snapshot a relation and atomically bind roles and whole-fact evidence."""
        ...

    def put_relation_from_manifest(
        self,
        name: str,
        dlpack_columns: Any,
        manifest: _RelationProvenanceManifest,
    ) -> _RelationSnapshot:
        """Snapshot from a version-1 manifest, consuming imported DLPack capsules."""
        ...

    def relation(self, name: str) -> RelationEvidence:
        """Return a stable evidence snapshot; raise KeyError when not stored."""
        ...

    def evidence(self, name: Optional[str] = None) -> _RelationSessionEvidence:
        """Return deterministic evidence; a missing named relation raises KeyError."""
        ...

    def evaluate(
        self,
        memory_mb: Optional[int] = None,
        max_iterations: Optional[int] = None,
        max_tuples_per_relation: Optional[int] = None,
        max_total_tuples: Optional[int] = None,
        max_eval_ms: Optional[int] = None,
    ) -> LogicEvalResult:
        """Evaluate the program against all currently stored relations,
        optionally enforcing per-call memory, fixpoint iteration, tuple
        cardinality, and host-boundary wall-clock timeout quotas."""
        ...

    def take_device_bounds(
        self, predicates: Sequence[str], *, copy_shared: bool = False
    ) -> dict[str, DeviceBounds]:
        """Consume the evaluated snapshot and return the selected CUDA tables.

        Pass one or more distinct public predicate names. A shared buffer
        raises BufferError unless copy_shared=True permits a device copy.
        Errors leave the snapshot available. Success retains the base and
        invalidates the whole evaluated snapshot, including unselected bounds.
        Call evaluate() or apply a new delta before asking for derived data.
        """
        ...

    def undefined_buffer(self, predicate: str) -> DeviceRelation:
        """Compute the upper bound minus the lower bound on CUDA without consuming the snapshot.

        Only the prefix selected by row_count is valid. The result owns its
        storage independently of the session. The difference keeps counts
        on CUDA for certified sorted sets. Sorting other inputs can read
        scalar counts. Exporting the columns leaves row_count on CUDA.
        """
        ...

    def undefined_tuples(self, predicate: str) -> list[_LogicRow]:
        """Download the current upper bound minus the lower bound in sorted order.

        An evaluated snapshot is required. Two-valued predicates return an empty list.
        """
        ...

    def explain(
        self,
        predicate: str,
        tuple: Sequence[_LogicScalar],
        max_depth: int = 16,
        max_derivations_per_atom: int = DEFAULT_MAX_DERIVATIONS_PER_ATOM,
        max_nodes: Optional[int] = None,
    ) -> WhyProvenanceDag:
        """Explain one typed target from the current evaluated snapshot."""
        ...

    def explain_many(
        self,
        targets: Iterable[tuple[str, Sequence[_LogicScalar]]],
        max_depth: int = 16,
        max_derivations_per_atom: int = DEFAULT_MAX_DERIVATIONS_PER_ATOM,
        max_nodes: Optional[int] = None,
    ) -> list[WhyProvenanceDag]:
        """Share relation downloads across targets and return graphs in input order."""
        ...

    def insert_relation(
        self,
        name: str,
        dlpack_columns: Any,
        *,
        facts: Optional[Sequence[_RelationFactInput]] = None,
    ) -> dict[str, Any]:
        """Insert DLPack rows into a stored relation through the delta path."""
        ...

    def delete_relation(self, name: str, dlpack_columns: Any) -> dict[str, Any]:
        """Delete DLPack rows from a stored relation through the delta path."""
        ...

    def apply_relation_delta(
        self,
        name: str,
        insert_columns: Optional[Any] = None,
        delete_columns: Optional[Any] = None,
        *,
        insert_facts: Optional[Sequence[_RelationFactInput]] = None,
    ) -> dict[str, Any]:
        """Apply insert and/or delete rows to a stored relation."""
        ...

    def apply_relation_delta_batch(
        self,
        updates: Sequence[_RelationDeltaUpdate],
        *,
        constraint_key: Optional[Union[str, int]] = None,
        constraint_tensors: bool = False,
    ) -> dict[str, Any]:
        """Apply a batch of relation deltas with device-side coalescing.

        Each update dictionary contains ``name`` plus optional
        ``insert_columns`` and ``delete_columns`` tables or column sequences. The
        dictionaries reject unknown keys. A fully canceled batch is a no-op and
        emits no callback or generation increment. Returned stats include ``input_delta_count``,
        ``coalesced_insert_rows``, ``coalesced_delete_rows``, and
        ``canceled_rows``.

        A staged rejection reports all violated ordinary constraints. Select
        a witness variable or zero-based column for complete distinct keys.
        With ``constraint_tensors=True``, keep those keys on CUDA or, without
        a key, expose the full witness tables. Device keys must have one type.
        """
        ...

    def apply_relation_delta_debug(
        self,
        updates: Sequence[_RelationDeltaUpdate],
        check_equivalence: bool = False,
    ) -> dict[str, Any]:
        """Apply a delta batch and return changed_relation_names, debug_trace, and optional equivalent_to_full_recompute."""
        ...

    def delta_stats(self) -> dict[str, Any]:
        """Return statistics from the most recent relation delta update."""
        ...

    def rule_provenance(self) -> list[dict[str, Any]]:
        """Return rule ids, source kinds, trace hashes, and support relation ids."""
        ...

    def proof_traces(self) -> list[dict[str, Any]]:
        """Return direct query proof traces naming source facts and rule ids."""
        ...

    def register_relation_callback(self, callback: Any) -> int:
        """Register a session-level relation mutation callback.

        The callable receives one metadata-only payload dictionary after each
        successful relation delta commit. Returns a callback id for
        ``unregister_relation_callback``.
        """
        ...

    def unregister_relation_callback(self, callback_id: int) -> bool:
        """Unregister a relation callback by id. Returns True when removed."""
        ...

    def host_transfer_stats(self) -> dict[str, int]:
        """Return tracked transfers for the shared provider. Metadata reads are separate."""
        ...

    def untracked_metadata_dtoh_count(self) -> int:
        """Count provider scalar and small metadata reads outside the payload counters.

        This cumulative counter is shared across sessions of one compiled program.
        Take the difference between two readings in an isolated run. It excludes
        copies performed directly through CUDA and survives reset_host_transfer_stats().
        """
        ...

    def join_index_cache_stats(self) -> dict[str, int]:
        """Return persistent hash-index cache telemetry for this session."""
        ...

    def wcoj_dispatch_stats(self) -> dict[str, Any]:
        """Multiway/Free-Join dispatch telemetry for this session.

        Keys: ``free_join_dispatch_count``,
        ``factorized_delta_dispatch_count``,
        ``wcoj_groupby_fusion_dispatch_count``, ``wcoj_error_decline_count``,
        and nested ``wcoj_fallback`` route counts plus ``total``.
        Counters accumulate across evaluates within this session.
        """
        ...

    def reset_host_transfer_stats(self) -> None:
        """Reset tracked payload statistics for this provider."""
        ...

    def set_strict_deterministic_d2h(self, enabled: bool) -> None:
        """Reject deterministic device-to-host transfers while enabled."""
        ...

    def strict_deterministic_d2h_enabled(self) -> bool:
        """Return whether the deterministic transfer gate is enabled."""
        ...

    def deterministic_d2h_violation_count(self) -> int:
        """Return the number of transfers rejected by the deterministic gate."""
        ...

    def reset_deterministic_d2h_violations(self) -> None:
        """Reset the deterministic transfer-gate violation counter."""
        ...

    def cuda_graph_stats(self) -> dict[str, int]:
        """Return CUDA Graph capture, launch, fallback, and cache-hit counters."""
        ...

    def memory_stats(self) -> dict[str, Any]:
        """Return memory-limit, current-allocation, and peak-memory diagnostics."""
        ...

    def export_relation(self, name: str) -> list[Any]:
        """Export a writable copy of the input as DLPack column capsules."""
        ...

    def export_relation_rows(self, name: str) -> list[list[str]]:
        """Download one stored or materialized relation as typed lexical rows."""
        ...

    def export_relation_with_provenance(
        self, name: str
    ) -> _RelationProvenanceExport:
        """Export writable column copies and the exact version-1 provenance manifest."""
        ...

    def remove_relation(self, name: str) -> bool:
        """Remove the named relation.  Returns True if it existed."""
        ...

    def clear_relations(self) -> None:
        """Remove all stored relations from the session."""
        ...

class RelationEvidence:
    """Immutable native evidence snapshot for one relation."""

    def provenance(self) -> _RelationSnapshot:
        """Return the relation snapshot captured when this object was created."""
        ...

class LogicQueryResult:
    """Result for one query atom from a Datalog evaluation."""

    relation_name: str
    """Name of the queried relation."""
    columns: list[str]
    """Column names; empty for 0-arity (boolean) queries."""
    sort_labels: list[str]
    """Per-column sort labels; follows query output variable names."""
    tensors: list[Any]
    """DLPack column capsules; empty when *columns* is empty."""
    num_rows: int
    """Number of result rows (0 for false boolean queries)."""
    is_true: bool
    """True iff this is a 0-arity query with at least one result row."""

class LogicEvalResult:
    """Aggregated result from one :meth:`CompiledLogicProgram.evaluate` call."""

    queries: list[LogicQueryResult]

class EpistemicEvalResult:
    """Exact probabilities conditioned on an accepted epistemic world view.

    Result of :meth:`CompiledLogicProgram.evaluate_conditioned`. ``prob`` and
    ``log_prob`` are DLPack capsules over device memory, like
    :class:`EvalResult`. ``trace`` carries the production-path counters of the
    epistemic-to-probability adapter: they are the evidence that conditioning
    actually happened on the GPU.
    """

    atoms: list[str]
    """Query atom strings in evaluation order."""
    prob: Any
    """DLPack f64 tensor of per-query probabilities."""
    log_prob: Any
    """DLPack f64 tensor of per-query log-probabilities."""
    log_z_e: float
    """Exact log Z_E (natural log): log P(evidence), the log-probability of the
    conditioned evidence under the probabilistic program's distribution, computed
    by weighted model counting over the compiled circuit. Query probabilities are
    ``exp(log_z_eq - log_z_e)``. For independent root facts this coincides with
    the log of the product of their priors -- measured on GPU, ``ln(0.6)`` for one
    known atom at prior 0.6 and ``ln(0.25)`` for two known atoms each at prior 0.5
    -- but that is the independent-root special case, not the definition."""
    trace: dict[str, int]
    """Production-path counters, including ``gpu_conditioned_evidence_facts``
    (the validated total), its per-class breakdown
    (``gpu_conditioned_know_evidence_facts``,
    ``gpu_conditioned_possible_evidence_facts``,
    ``gpu_conditioned_not_known_evidence_facts``,
    ``gpu_conditioned_not_possible_evidence_facts``),
    ``accepted_faeel_world_view_evidence_consumed`` /
    ``accepted_g91_world_view_evidence_consumed``, and
    ``gpu_exact_gradient_evaluations``."""
    num_vars: Optional[int]
    """Number of CNF variables when evaluated with ``return_grads=True``, else ``None``."""
    grad_true: Optional[list[Any]]
    """Per-query DLPack f64 gradients w.r.t. true literal log-weights (``return_grads=True``)."""
    grad_false: Optional[list[Any]]
    """Per-query DLPack f64 gradients w.r.t. false literal log-weights (``return_grads=True``)."""

class EpistemicEvidence:
    """Counters of one accepted epistemic GPU execution.

    Result of :meth:`CompiledLogicProgram.epistemic_evidence`.
    ``accepted_world_views == 0`` means the program ran but nothing was
    accepted; :meth:`CompiledLogicProgram.evaluate_conditioned` on that same
    program raises ``RuntimeError`` rather than returning an unconditioned
    result, so this class is the non-raising way to detect the state.
    ``know_operator_count`` and ``possible_operator_count`` are plan-level
    censuses and stay non-zero even when nothing is accepted.
    """

    epistemic_mode: str
    know_operator_count: int
    possible_operator_count: int
    accepted_candidates: int
    rejected_candidates: int
    accepted_world_views: int
    final_output_rows: int

# ---------------------------------------------------------------------------
# Program (probabilistic / neural-symbolic)
# ---------------------------------------------------------------------------

class Program:
    """Factory for compiling probabilistic / neural-symbolic programs."""

    @staticmethod
    def compile(
        source: str,
        device: int = 0,
        memory_mb: int = 32768,
        prob_engine: Optional[str] = None,
    ) -> CompiledProgram:
        """Compile a ProbLog/DeepProbLog source string.

        Parameters
        ----------
        source:
            Full program source text.
        device:
            CUDA device ordinal (default 0).
        memory_mb:
            GPU memory budget in MiB (default 32768).
        prob_engine:
            Override the inference engine: ``"exact_ddnnf"`` / ``"exact"`` /
            ``"ddnnf"`` for exact d-DNNF inference, ``"mc"`` for Monte Carlo.
            When *None* the engine is inferred from the program source.
        """
        ...

class CompiledProgram:
    """A compiled probabilistic / neural-symbolic program.

    After compilation, register any neural networks with
    :meth:`register_network` / :meth:`register_embedding` before calling
    :meth:`evaluate` or :meth:`forward_backward`.
    """

    # ------------------------------------------------------------------
    # Probabilistic evaluation
    # ------------------------------------------------------------------

    def evaluate_semiring(
        self,
        semiring: str = "log_prob",
        beta: float = 1.0,
        return_grads: bool = False,
        memory_mb: Optional[int] = None,
    ) -> SemiringEvalResult:
        """Evaluate exact compiled queries under a differentiable semiring.

        Supported *semiring* values: ``"log_prob"``, ``"max_plus"`` (aliases
        ``"tropical_max_plus"`` / ``"mpe"`` / ``"viterbi"``), and
        ``"smooth_max"`` (with strictly positive finite *beta*).
        """
        ...

    def evaluate_semiring_with_weights(
        self,
        log_weights_true: Any,
        log_weights_false: Any,
        semiring: str = "log_prob",
        beta: float = 1.0,
        return_grads: bool = False,
        memory_mb: Optional[int] = None,
    ) -> SemiringEvalResult:
        """Evaluate exact compiled queries under a differentiable semiring using
        caller-supplied literal log-weight tables without mutating static circuit weights.

        *log_weights_true* and *log_weights_false* accept 1D FP64 CUDA DLPack tensors
        or sequences of floats of length ``max_var + 1`` (matching ``len(prob_var_map())``
        and ``result.num_vars``, indexing ``1..=max_var`` with slot ``0`` unused).
        Finite values and ``-inf`` are valid; ``NaN`` and ``+inf`` are rejected fail-closed.
        """
        ...

    def evaluate(
        self,
        return_grads: bool = False,
        samples: int | None = None,
        seed: int | None = None,
        confidence: float | None = None,
        max_nonmonotone_iterations: int | None = None,
        sampling_method: str | None = None,
        memory_mb: int | None = None,
        allow_cpu_oracle: bool = False,
    ) -> EvalResult:
        """Evaluate the program and return probability columns as CUDA DLPack capsules.

        For exact programs: *samples* / *seed* are not supported and must be
        ``None``.  Set *return_grads=True* to also compute marginal gradients.

        For MC programs: *return_grads* must be ``False``.  *sampling_method*
        is ``"rejection"`` or ``"evidence_clamping"``.  Programs rejected by
        the GPU-resident MC engine (negation, aggregates, ...) fail closed
        unless *allow_cpu_oracle=True*, in which case the labeled CPU oracle
        runs and ``EvalResult.mc_engine`` is ``"cpu-oracle"``.
        """
        ...

    def prob_var_map(self) -> list[dict]:
        """Which probabilistic fact each CNF variable stands for.

        The returned list's length is the CNF encoder's variable *capacity*,
        not the number of CNF variables in use and not the number of random
        variables in the program — a real fraction of entries are
        ``{"kind": "other"}`` padding (do not use ``len()`` of the result as a
        variable count). Entry ``i`` describes CNF variable ``i`` — the same
        position ``i`` that the ``grad_true`` / ``grad_false`` vectors of
        ``evaluate(return_grads=True)`` use (index ``0`` is unused padding,
        since CNF variables are 1-indexed). Each entry is one of:

        - ``{"kind": "fact", "atom": str, "prob": float}`` for a plain
          probabilistic fact. ``prob`` is the Bernoulli weight actually
          assigned to this CNF variable, so ``prob * (1 - prob)`` is the
          correct Jacobian to convert ``grad_true`` / ``grad_false`` at this
          position into a derivative with respect to ``prob``.
        - ``{"kind": "choice", "atoms": list[str], "probs": list[float],
          "choice_index": int, "prob": float}`` for one Bernoulli decision of
          an annotated disjunction's chain. ``atoms`` / ``probs`` are the
          disjunction's *declared, marginal* probabilities (display context
          only). ``prob`` is the *conditional* Bernoulli parameter actually
          assigned to this CNF variable's weight; use
          ``prob * (1 - prob)`` — not
          ``probs[choice_index] * (1 - probs[choice_index])`` — as the
          Jacobian for ``grad_true`` / ``grad_false`` at this position.
        - ``{"kind": "other"}`` for a variable introduced by compilation that
          is not a source of randomness (this also covers unused capacity
          padding slots — see above; the two are indistinguishable here).

        Only available for the exact engine; raises ``ValueError`` for
        Monte Carlo programs, and also for exact programs compiled through
        the GPU count-lift fast path (count aggregates without evidence or
        disjunctions), since that path never builds a CNF encoding and has
        no variable map to report — this does not mean the program has no
        probabilistic facts.
        """
        ...

    def evaluate_device(
        self,
        samples: Optional[int] = None,
        seed: Optional[int] = None,
        confidence: float = 0.95,
        max_nonmonotone_iterations: int = 1024,
        sampling_method: Optional[str] = None,
        memory_mb: Optional[int] = None,
    ) -> McDeviceEvalResult:
        """GPU-native MC evaluation — result counts stay on the device.

        Only valid for programs compiled with ``prob_engine="mc"``.
        """
        ...

    def rule_provenance(self) -> list[dict[str, Any]]:
        """Return rule ids, source kinds, trace hashes, and support relation ids."""
        ...

    def proof_traces(self) -> list[dict[str, Any]]:
        """Return direct query proof traces naming source facts and rule ids."""
        ...

    def host_transfer_stats(self) -> dict[str, int]:
        """Return ``{dtoh_bytes: int, ...}`` transfer statistics."""
        ...

    def reset_host_transfer_stats(self) -> None:
        """Reset all host-transfer statistics."""
        ...

    def cuda_graph_stats(self) -> dict[str, int]:
        """Return CUDA Graph capture, launch, fallback, and cache-hit counters."""
        ...

    def memory_stats(self) -> dict[str, Any]:
        """Return memory-limit, current-allocation, and peak-memory diagnostics."""
        ...

    def neural_hot_loop_diagnostics(self) -> dict[str, Any]:
        """Return transfer counters, CUDA Graph statistics and circuit cache metrics.

        Unavailable control-plane and scalar synchronization counters are
        ``None`` with a corresponding status message.
        """
        ...

    # ------------------------------------------------------------------
    # NLL loss helpers (host-side scalars)
    # ------------------------------------------------------------------

    def nll_loss(self, query: str) -> float:
        """Compute NLL loss ``-log P(query)`` for a single query."""
        ...

    def nll_loss_batch(self, queries: list[str]) -> float:
        """Sum of NLL losses for a list of queries."""
        ...

    def nll_loss_mean(self, queries: list[str]) -> float:
        """Mean NLL loss for a non-empty list of queries."""
        ...

    def nll_loss_tensor(self, query: str) -> Any:
        """NLL loss as a PyTorch scalar tensor (supports autograd)."""
        ...

    def nll_loss_batch_tensor(self, queries: list[str]) -> Any:
        """Batch NLL loss sum as a PyTorch scalar tensor."""
        ...

    def evaluate_loss(self, queries: list[str]) -> float:
        """Mean NLL loss over *queries* without updating parameters."""
        ...

    # ------------------------------------------------------------------
    # Neural network registration
    # ------------------------------------------------------------------

    def register_network(
        self,
        name: str,
        module: Any,
        optimizer: Any,
        scheduler: Optional[Any] = None,
        batching: bool = True,
        k: Optional[int] = None,
        det: bool = False,
        cache: bool = True,
        cache_size: int = 10000,
        *,
        arity: Optional[int] = None,
        arg_sorts: Optional[Sequence[int]] = None,
        artifact_hash: Optional[str] = None,
    ) -> None:
        """Register a PyTorch classification network declared via ``nn()``.

        Parameters
        ----------
        name:
            Must match an ``nn()`` declaration in the program source.
        module:
            A ``torch.nn.Module`` instance.
        optimizer:
            A PyTorch optimizer (e.g. ``torch.optim.Adam``).
        scheduler:
            Optional learning-rate scheduler.
        batching:
            Batch inputs for GPU efficiency (default ``True``).
        k:
            Top-*k* sampling: only consider the top *k* class outputs.
        det:
            Deterministic mode: use argmax instead of sampling.
        cache:
            Cache network outputs (default ``True``).
        cache_size:
            Maximum number of cache entries (default 10000).
        arity:
            Predicate arity, checked against every declaration for the network.
        arg_sorts:
            One catalog sort identifier per argument. Requires ``arity``.
        artifact_hash:
            Caller-supplied artifact identity returned by ``network_metadata``.
        """
        ...

    def register_embedding(
        self,
        name: str,
        module_or_tensor: Any,
        trainable: bool = True,
    ) -> None:
        """Register an embedding for an embedding-form ``nn()`` declaration.

        *module_or_tensor* may be a ``torch.nn.Embedding`` (trainable) or a
        2-D ``torch.Tensor`` (frozen; *trainable* must be ``False``).
        """
        ...

    # ------------------------------------------------------------------
    # Neural network / tensor-source accessors
    # ------------------------------------------------------------------

    def network_names(self) -> list[str]:
        """Names of all registered neural networks."""
        ...

    def declared_network_names(self) -> list[str]:
        """Names of all networks declared via ``nn()`` in the program."""
        ...

    def has_neural_predicate(self, name: str) -> bool:
        """Return ``True`` if *name* is declared via ``nn()``."""
        ...

    def neural_predicate_info(self, predicate: str) -> dict[str, Any]:
        """Return metadata dict ``{network: str, labels: list[str] | None}``."""
        ...

    def network_metadata(self, name: str) -> dict[str, Any]:
        """Registered metadata plus the actual declarations for a network.

        Returns ``{arity, arg_sorts, artifact_hash, declared: [{predicate,
        predicate_arity, input_arity, labels}]}``. Classification networks
        only; embedding-declared names are refused (they carry no registration
        metadata by design).
        """
        ...

    def label_to_index(self, predicate: str, label: str) -> int:
        """Resolve a class label to its index in the declared label list."""
        ...

    def forward_embedding(self, name: str, ids: list[int]) -> Any:
        """Look up embedding vectors for a list of integer IDs.

        Returns a PyTorch tensor with shape ``[len(ids), dim]``.
        """
        ...

    def template_cache_size(self) -> int:
        """Number of cached circuit templates."""
        ...

    def template_compile_count(self) -> int:
        """Number of times template compilation has been executed."""
        ...

    def neural_cache_stats(self) -> dict[str, Any]:
        """Return circuit-cache and registered-network cache telemetry."""
        ...

    def deterministic_topk(self, values: Any, k: int) -> dict[str, Any]:
        """Stable top-k over a 1-D tensor, resolving ties by lower index."""
        ...

    def set_batch_queries(self, enabled: bool = True) -> None:
        """Enable or disable multi-query batching for training."""
        ...

    # ------------------------------------------------------------------
    # Tensor source management
    # ------------------------------------------------------------------

    def add_tensor_source(self, name: str, tensor: Any) -> None:
        """Add a named tensor source (e.g. training images).

        *tensor* must be a PyTorch tensor; the first dimension is treated as
        the sample count.
        """
        ...

    def set_active_tensor_source(self, name: str) -> None:
        """Set the active tensor source by name."""
        ...

    def active_tensor_source(self) -> Optional[str]:
        """Name of the currently active tensor source, or ``None``."""
        ...

    def active_tensor_source_size(self) -> int:
        """Number of samples in the active tensor source."""
        ...

    def tensor_source_names(self) -> list[str]:
        """Names of all registered tensor sources."""
        ...

    def has_tensor_source(self, name: str) -> bool:
        """Return ``True`` if the named tensor source exists."""
        ...

    # ------------------------------------------------------------------
    # Training controls
    # ------------------------------------------------------------------

    def set_train_mode(self, train: bool) -> None:
        """Switch all registered networks between train / eval mode."""
        ...

    def zero_grad(self) -> None:
        """Zero gradients for all registered optimizers."""
        ...

    def optimizer_step(self) -> None:
        """Call ``step()`` on all registered optimizers."""
        ...

    def clip_grad_norms(self, max_norm: float) -> None:
        """Clip gradient norms via ``torch.nn.utils.clip_grad_norm_``."""
        ...

    def scheduler_step(self, network_name: Optional[str] = None) -> None:
        """Step learning-rate scheduler(s).

        If *network_name* is given, only that network's scheduler is stepped;
        otherwise all schedulers are stepped.
        """
        ...

    def get_lr(self, network_name: str) -> float:
        """Return the current learning rate for a registered network."""
        ...

    def set_lr(self, network_name: str, lr: float) -> None:
        """Set the learning rate for all parameter groups of a network."""
        ...

    # ------------------------------------------------------------------
    # Forward-backward
    # ------------------------------------------------------------------

    def forward_backward(self, query: str, expected: bool = True) -> float:
        """Forward + backward pass; returns the scalar NLL loss.

        Calls ``zero_grad()`` before invoking this, ``optimizer_step()`` after.
        """
        ...

    def forward_backward_tensor(self, query: str, expected: bool = True) -> Any:
        """Forward + backward pass; returns the NLL loss as a CUDA tensor."""
        ...

    def belnap_loss(
        self,
        pro: Any,
        contra: Any,
        quarantine: Any,
        pro_reward: float = 1.0,
        contra_penalty: float = 1.0,
        quarantine_penalty: float = 1.0,
        reduction: str = "mean",
    ) -> dict[str, Any]:
        """Belnap/CFR-oriented loss terms for pro, contra, and quarantine channels."""
        ...

    def semantic_loss_tensor(
        self,
        violations: Any,
        weight: float = 1.0,
        reduction: str = "mean",
    ) -> Any:
        """Non-negative semantic violation loss."""
        ...

    def mse_loss_tensor(
        self,
        pred: Any,
        target: Any,
        weight: float = 1.0,
        reduction: str = "mean",
    ) -> Any:
        """Weighted MSE tensor loss."""
        ...

    def infoloss_tensor(
        self,
        prob: Any,
        weight: float = 1.0,
        eps: float = ...,
        reduction: str = "mean",
    ) -> Any:
        """Weighted information loss ``-log(prob)`` with clamping."""
        ...

    # ------------------------------------------------------------------
    # Training loop helpers
    # ------------------------------------------------------------------

    def train_epoch(
        self,
        queries: list[str],
        batch_size: int = 32,
        max_grad_norm: Optional[float] = None,
    ) -> EpochStats:
        """Run one training epoch over *queries* and return statistics."""
        ...

    def train_epoch_tensor(
        self,
        queries: list[str],
        batch_size: int = 32,
        max_grad_norm: Optional[float] = None,
    ) -> EpochStats:
        """GPU-native training epoch (no per-query ``.item()`` sync)."""
        ...

# ---------------------------------------------------------------------------
# Probabilistic evaluation result types
# ---------------------------------------------------------------------------

class SemiringEvalResult:
    """Result from :meth:`CompiledProgram.evaluate_semiring`."""

    semiring: str
    beta: float
    atoms: list[str]
    evidence_value: float
    joint_values: Any
    conditional_values: Any
    num_vars: int
    grad_true: Optional[list[Any]]
    grad_false: Optional[list[Any]]

class EvalResult:
    """Result from :meth:`CompiledProgram.evaluate` (host-side tensors)."""

    atoms: list[str]
    """Query atom strings in evaluation order."""
    prob: Any
    """DLPack f64 tensor of per-query probabilities."""
    log_prob: Any
    """DLPack f64 tensor of per-query log-probabilities."""
    num_vars: int
    """Number of probabilistic variables in the compiled circuit."""
    log_z_e: Optional[float]
    """Exact log-evidence log Z_E (natural log). None for Monte Carlo results."""
    grad_true: Optional[list[Any]]
    """Per-query gradients for the true label (exact engine, return_grads=True)."""
    grad_false: Optional[list[Any]]
    """Per-query gradients for the false label (exact engine, return_grads=True)."""
    approx: bool
    """True when MC inference was used."""
    stderr: Optional[Any]
    """DLPack f64 tensor of per-query standard errors (MC only)."""
    ci_low: Optional[Any]
    """DLPack f64 tensor of lower confidence-interval bounds (MC only)."""
    ci_high: Optional[Any]
    """DLPack f64 tensor of upper confidence-interval bounds (MC only)."""
    samples: Optional[int]
    """Total MC samples drawn (MC only)."""
    evidence_samples: Optional[int]
    """MC samples satisfying the evidence (MC only)."""
    seed: Optional[int]
    """RNG seed used (MC only)."""
    confidence: Optional[float]
    """Confidence level for the CI (MC only)."""
    nonmonotone_semantics: Optional[str]
    """Semantics used for non-monotone cycles (MC only)."""
    nonmonotone_sccs: Optional[int]
    nonmonotone_cycles: Optional[int]
    nonmonotone_iteration_limit_hits: Optional[int]
    sampling_method: Optional[str]
    mc_engine: Optional[str]
    """MC only: ``"gpu-resident"`` (production megakernel engine) or
    ``"cpu-oracle"`` (explicit opt-in via *allow_cpu_oracle*)."""

class McDeviceEvalResult:
    """Device-resident MC result from :meth:`CompiledProgram.evaluate_device`."""

    query_counts: Any
    """DLPack i32 tensor of per-query satisfying-sample counts (CUDA)."""
    evidence_count: Any
    """DLPack i32 tensor with shape [1] — evidence satisfying count (CUDA)."""
    total_samples: int
    seed: int
    confidence: float
    nonmonotone_semantics: str
    nonmonotone_sccs: int
    nonmonotone_cycles: int
    nonmonotone_iteration_limit_hits: int
    sampling_method: str
    resident_no_host_certified: bool
    resident_no_host_policy_result: str
    resident_no_host_tracked_dtoh_calls: int
    resident_no_host_tracked_htod_calls: int
    resident_no_host_host_loop_iterations: int
    resident_no_host_per_sample_host_launches: int
    resident_no_host_untracked_metadata_reads: int
    resident_no_host_engine_launches: int
    resident_no_host_host_fixpoint_iterations: int
    resident_no_host_per_operator_host_allocations: int

class DifferentiableProofTraceMap:
    """XLOG differentiable proof traces keyed by stable proof ids."""

    def insert(
        self,
        answer_key: str,
        clause_id: str,
        support_atoms: list[str],
        initial_weight: float,
    ) -> int:
        """Insert one differentiable proof trace and return its stable proof id."""
        ...

    def trace(self, proof_id: int) -> Optional[dict[str, Any]]:
        """Return one exported proof trace or ``None``."""
        ...

    def traces(self) -> list[dict[str, Any]]:
        """Return all exported proof traces with weights and gradients."""
        ...

    def accumulate_binary_logistic_gradients(
        self,
        targets: list[tuple[str, float]],
    ) -> float:
        """Accumulate binary-logistic gradients grouped by answer key."""
        ...

    def apply_gradients(self, learning_rate: float) -> None:
        """Apply accumulated proof-trace gradients to symbolic weights."""
        ...

# ---------------------------------------------------------------------------
# Training infrastructure
# ---------------------------------------------------------------------------

class EpochStats:
    """Statistics for a single training epoch."""

    avg_loss: float
    """Average loss across all batches."""
    num_batches: int
    """Number of batches processed."""
    total_queries: int
    """Total number of queries processed."""

class TrainingHistory:
    """Loss history accumulated across epochs and batches."""

    epoch_losses: list[float]
    """Loss at the end of each epoch."""
    epoch_times: list[float]
    """Wall-clock time (seconds) for each epoch."""
    batch_losses: list[float]
    """Loss for each batch across all epochs."""
    stopped_early: bool
    """True if early stopping triggered due to validation loss plateau."""

def train_model(
    program: CompiledProgram,
    queries: list[str],
    epochs: int = 10,
    batch_size: int = 32,
    log_iter: int = 100,
    shuffle: bool = True,
    max_grad_norm: Optional[float] = None,
    val_queries: Optional[list[str]] = None,
    patience: Optional[int] = None,
) -> TrainingHistory:
    """Run the full training loop for *epochs* epochs.

    Supports early stopping when *val_queries* and *patience* are both provided.
    """
    ...

def train_model_tensor(
    program: CompiledProgram,
    queries: list[str],
    epochs: int = 10,
    batch_size: int = 32,
    log_iter: int = 100,
    shuffle: bool = True,
    max_grad_norm: Optional[float] = None,
    val_queries: Optional[list[str]] = None,
    patience: Optional[int] = None,
) -> TrainingHistory:
    """GPU-native training loop — loss stays on the device; single ``.item()`` per batch."""
    ...

# ---------------------------------------------------------------------------
# ILP (Inductive Logic Programming)
# ---------------------------------------------------------------------------

class _SoftEnsembleKwargs(TypedDict, total=False):
    semantics: str
    beta: float
    l1_penalty: float
    return_dlpack_grads: bool

class _SoftEnsembleDeviceKwargs(_SoftEnsembleKwargs, total=False):
    device: int

class _SoftEnsembleVjpKwargs(_SoftEnsembleKwargs, total=False):
    return_dlpack_outputs: bool
    backend: Literal["auto", "gpu", "cpu"]

class _SoftEnsembleVjpDeviceKwargs(_SoftEnsembleVjpKwargs, total=False):
    device: int

class _FitSoftEnsembleKwargs(TypedDict, total=False):
    initial_logits: Any | None
    semantics: str
    beta: float
    learning_rate: float
    steps: int
    l1_penalty: float
    return_dlpack_outputs: bool
    backend: Literal["auto", "gpu", "cpu"]

class _FitSoftEnsembleDeviceKwargs(_FitSoftEnsembleKwargs, total=False):
    device: int

class IlpProgramFactory:
    """Factory for compiling ILP programs."""

    @staticmethod
    def replace_learnable_rule(source: str, mask_name: str, rule: str) -> str:
        """Substitute one named learnable declaration, preserving surrounding text.

        Raises ValueError for invalid source syntax or a missing or ambiguous mask.
        """
        ...

    @staticmethod
    def compile(
        source: str,
        device: int = 0,
        memory_mb: int = 512,
        max_active_rules: Optional[int] = None,
    ) -> CompiledIlpProgram:
        """Compile an ILP program source string."""
        ...

class CompiledIlpProgram:
    """A compiled GPU-resident ILP program."""

    # ------------------------------------------------------------------
    # Variants / diagnostics
    # ------------------------------------------------------------------

    def compile_variant(self, source: str) -> CompiledIlpProgram:
        """Compile ``source`` on this program's CUDA provider instead of a new one.

        The result is a separate program with its own relation store, in the
        state ``IlpProgramFactory.compile(source, ...)`` would produce; only
        the per-compile CUDA provider setup is skipped.

        Because the provider is shared, so are its device-memory budget, its
        streams and its host-transfer counters (a variant's ``fact_exists``
        bumps the counter this program's ``d2h_transfer_count`` reads).
        Relation overrides uploaded with ``put_relation`` are NOT carried over.
        The variant uses this program's ``max_active_rules``.
        """
        ...

    def compile_timing_ms(self) -> dict[str, float]:
        """Wall-clock breakdown of the compile that produced this program.

        Keys: ``provider`` (absent for variants), ``frontend``, ``facts``,
        ``execute``; values in milliseconds. Diagnostic only — the set of
        phase names may change.
        """
        ...

    # ------------------------------------------------------------------
    # Candidate management
    # ------------------------------------------------------------------

    def set_candidate_map(self, candidates: list[tuple[int, int, int]]) -> None:
        """Assign candidate IDs in list order once per attempt.

        A repeated ``(i, j, k)`` raises ``ValueError`` and leaves the previous
        mapping and selection order intact.
        """
        ...

    def candidate_map_len(self) -> int:
        """Return the number of entries in the current candidate map (0 if not set)."""
        ...

    # ------------------------------------------------------------------
    # Rule mask APIs
    # ------------------------------------------------------------------

    def set_rule_mask(
        self,
        name: str,
        mask_hard_flat: Any,
        mask_soft_flat: Any,
        schema_size: int,
    ) -> None:
        """Install flat F32 or F64 hard and soft masks with N³ entries each.

        Hard values above 0.5 select rules. Priorities use descending IEEE
        total order, then ascending flat index. Evaluation downloads selected
        rule indices, so strict_zero_dtoh requires sparse device masks for training.
        """
        ...

    def set_rule_mask_sparse(
        self,
        name: str,
        candidate_ids: list[int],
        soft_probs_dlpack: Any,
        budget: int,
        allow_recursive: bool = False,
    ) -> None:
        """Set a sparse rule mask via top-k selection from a DLPack soft-probability tensor."""
        ...

    def set_rule_mask_sparse_selected(
        self,
        name: str,
        selected_candidate_ids: list[int],
        selected_soft_probs_dlpack: Any,
        allow_recursive: bool = False,
    ) -> None:
        """Set a sparse mask from pre-selected candidate IDs and DLPack soft probabilities."""
        ...

    def set_rule_mask_sparse_selected_device(
        self,
        name: str,
        selected_candidate_ids_dlpack: Any,
        selected_soft_probs_dlpack: Any,
        allow_recursive: bool = False,
    ) -> None:
        """Device-resident variant of :meth:`set_rule_mask_sparse_selected`.

        Candidate IDs stay on the GPU. All IDs must be unique and in range
        for :meth:`set_candidate_map`. Only the first ``max_active_rules``
        IDs in the request can contribute, regardless of catalog order.
        """
        ...

    def debug_ilp_mask_kind(self, name: str) -> Optional[str]:
        """Return a human-readable string describing the current mask kind."""
        ...

    # ------------------------------------------------------------------
    # Relation upload
    # ------------------------------------------------------------------

    def put_relation(self, name: str, dlpack_columns: Any) -> None:
        """Upload a relation as a sequence of DLPack column capsules (zero-copy)."""
        ...

    # ------------------------------------------------------------------
    # COO / memory configuration
    # ------------------------------------------------------------------

    def set_coo_chunk_budget(self, bytes: int) -> None:
        """Set the per-chunk temp allocation budget in bytes (default 16 MiB)."""
        ...

    def set_coo_memory_cap(self, bytes: int) -> None:
        """Deprecated alias for :meth:`set_coo_chunk_budget`."""
        ...

    def set_strict_zero_dtoh(self, strict: bool) -> None:
        """Raise instead of falling back to the chunked COO path when ``True``."""
        ...

    # ------------------------------------------------------------------
    # Loss / gradient computation
    # ------------------------------------------------------------------

    def compute_ilp_loss_grad_gpu(
        self,
        positives: list[tuple[str, list[int]]],
        negatives: list[tuple[str, list[int]]],
        cand_probs_obj: Any,
    ) -> tuple[Any, Any]:
        """Compute ILP loss and gradient on the GPU.

        Use ``(relation, [])`` for a single example with zero columns.
        Returns a ``(loss_capsule, grad_capsule)`` pair of DLPack tensors.
        """
        ...

    def compute_ilp_loss_grad_gpu_relations(
        self,
        positives_by_relation: Any,
        negatives_by_relation: Any,
        cand_probs_obj: Any,
    ) -> tuple[Any, Any]:
        """Relation-keyed variant of :meth:`compute_ilp_loss_grad_gpu`.

        *positives_by_relation* / *negatives_by_relation* are dicts mapping
        relation name → sequence of DLPack column capsules.
        An empty column sequence has zero rows. Use
        :meth:`compute_ilp_loss_grad_gpu` for explicit zero-column examples.
        """
        ...

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self) -> None:
        """Run the ILP fixpoint evaluation for the current rule masks."""
        ...

    def reset_runtime(self) -> None:
        """Reset all mutable runtime state (ILP registry, store, caches)."""
        ...

    # ------------------------------------------------------------------
    # Result extraction
    # ------------------------------------------------------------------

    def get_tagged_results(self) -> list[tuple[int, int, int, int]]:
        """Return ``(i, j, k, count)`` for all heads in the last successful evaluation.

        A single template counts its projected rows. When several active
        templates contribute the same candidate, its count is the size of
        their union. An overlapping fact earns credit for that candidate once.
        """
        ...

    def fact_exists(self, relation: str, values: list[int]) -> bool:
        """Return ``True`` if the specified fact tuple exists in *relation*."""
        ...

    def relation_facts(self, rel_name: str) -> list[list[int]]:
        """Return all facts in *rel_name* as a list of int-lists."""
        ...

    def sample_false_positives(
        self,
        head_rel: str,
        exclude: list[tuple[str, list[int]]],
        max_n: int,
    ) -> list[list[int]]:
        """Sample up to *max_n* false-positive tuples from the head relation."""
        ...

    def tagged_entries_containing_fact(
        self,
        relation: str,
        values: list[int],
    ) -> list[tuple[int, int, int]]:
        """Return triples whose saved projection from the last evaluation contains the fact.

        A new body upload takes effect for credit queries on the next evaluation.
        A fact with a different width from the projected head has no matches.
        """
        ...

    def batch_fact_membership(
        self,
        relation: str,
        facts: list[list[int]],
    ) -> list[bool]:
        """Return one boolean per fact, including each zero-column row in ``[[], []]``."""
        ...

    def batch_fact_membership_device(
        self,
        relation: str,
        facts: list[list[int]],
    ) -> Any:
        """Device-resident membership test — returns a DLPack boolean tensor."""
        ...

    def batch_tagged_credit(
        self,
        relation: str,
        facts: list[list[int]],
    ) -> list[list[tuple[int, int, int]]]:
        """Return tagged ``(i, j, k)`` entries crediting each fact in *facts*."""
        ...

    def batch_tagged_credit_device(
        self,
        relation: str,
        facts: list[list[int]],
    ) -> IlpTaggedCreditDeviceResult:
        """Device-resident tagged-credit query — all result buffers stay on GPU."""
        ...

    # ------------------------------------------------------------------
    # Schema / metadata
    # ------------------------------------------------------------------

    def ilp_schema_size(self) -> int:
        """Number of relations in the ILP schema."""
        ...

    def ilp_relation_names(self) -> list[str]:
        """Names of all relations in the ILP schema."""
        ...

    def relation_type_annotations(self) -> list[tuple[str, list[str]]]:
        """Return ``[(name, [type_str, ...])]`` for all predicates."""
        ...

    def valid_candidates(
        self,
        mask_name: str,
        allow_recursive: bool = False,
    ) -> list[dict[str, Any]]:
        """Return valid candidate dicts for *mask_name*.

        Relations with a known schema are eligible only in positions whose
        template arity they match. IDs follow catalog order after pruning.
        Each dict has keys ``{id, i, j, k, left_name, right_name, head_name}``.
        """
        ...

    def commit_induced_rule(self, rule_source: str) -> None:
        """Remove templates, append the rule and evaluate on the existing provider.

        On success, uploaded relations persist and candidate IDs, masks and
        tags are reset. On failure, the previous program remains usable.
        """
        ...

    def induce_exact_native(
        self,
        head_relation: str,
        candidate_relations: Sequence[str],
        positive_arg0: Any,
        positive_arg1: Any,
        negative_arg0: Any | None = None,
        negative_arg1: Any | None = None,
        k_per_topology: int = 2,
        deterministic: bool = True,
    ) -> dict[str, Any]:
        """Score binary 2-body candidate rules across the four canonical topologies on GPU."""
        ...

    def induce_exact_nary_native(
        self,
        head_relation: str,
        candidate_relations: Sequence[Union[str, tuple[str, Any]]],
        positives: Any,
        negatives: Any | None = None,
        max_body_atoms: int = 2,
        max_join_vars: int = 1,
        max_patterns: int = 10_000,
        max_traversal_nodes: int = 1_000_000,
        k: int = 10,
    ) -> dict[str, Any]:
        """Score bounded exact n-ary candidate rules (`head_arity` in 1..=8, multi-atom bodies) on GPU.

        *candidate_relations* may be a sequence of relation names loaded in the program
        store or a sequence of ``(name, columns)`` pairs supplying all-``u64`` DLPack
        column tensor(s) or host integer row tuples. Returns a deterministic dict with
        ``candidates`` (``head_relation``, ``head_rel_idx``, ``body_rel_idxs``,
        ``body_relations``, ``pattern``, ``rule_text``, ``positives_covered``,
        ``negatives_covered``, ``local_rank``, ``next_positives_covered``,
        ``next_negatives_covered``, ``tie_class_size``) and aggregate counts.
        """
        ...

    def induce_soft_native(
        self,
        head_relation: str,
        candidate_relations: Sequence[tuple[str, Any, Any, Any]],
        positive_arg0: Any,
        positive_arg1: Any,
        negative_arg0: Any | None = None,
        negative_arg1: Any | None = None,
        semantics: str = "noisy_or",
        beta: float = 1.0,
        k_per_topology: int = 2,
    ) -> dict[str, Any]:
        """Score 2-body candidate rules over continuous probabilistic GPU relations.

        Each entry in *candidate_relations* is ``(name, arg0_u64, arg1_u64, prob_f64)``
        supplied as DLPack tensors. *semantics* must be one of ``"noisy_or"``,
        ``"godel"``, or ``"smooth_max"`` (with strictly positive *beta*).
        """
        ...

    def evaluate_soft_ensemble_and_grads(
        self,
        relations: Any,
        queries: Any,
        rules: Any,
        rule_logits: Any,
        **kwargs: Unpack[_SoftEnsembleKwargs],
    ) -> dict[str, Any]:
        """Evaluate a weighted Noisy-OR ensemble of soft 2-body rules over probabilistic
        binary relations and return exact reverse-mode gradients."""
        ...

    def evaluate_soft_ensemble_vjp(
        self,
        relations: Any,
        query_pairs: Any,
        rules: Any,
        rule_logits: Any,
        upstream_grad_pred: Any,
        **kwargs: Unpack[_SoftEnsembleVjpKwargs],
    ) -> dict[str, Any]:
        """Evaluate a weighted Noisy-OR ensemble across ``(arg0, arg1)`` query pairs and
        propagate an upstream cotangent ``dL/dpred[q]`` into rule and fact gradients.

        ``backend="auto"`` selects GPU when any input is DLPack or ``return_dlpack_outputs=True``;
        GPU strictly requires ``uint64`` entity IDs and ``float64`` floats (use ``backend="cpu"``
        for host widening of ``i64/i32/u32`` or ``f32`` DLPack tensors). ``return_dlpack_outputs=True``
        returns stream-ordered DLPack views and retains imported inputs until outputs drop.
        """
        ...

    def fit_soft_rule_ensemble(
        self,
        relations: Any,
        queries: Any,
        rules: Any,
        **kwargs: Unpack[_FitSoftEnsembleKwargs],
    ) -> dict[str, Any]:
        """Optimize rule logits of a soft rule ensemble (including ``"diag_proj"``) with Adam
        over smoothed BCE + L1.

        ``backend="auto"`` selects GPU when any input is DLPack or ``return_dlpack_outputs=True``;
        GPU strictly requires ``uint64`` entity IDs and ``float64`` floats (use ``backend="cpu"``
        for host widening of ``i64/i32/u32`` or ``f32`` DLPack tensors). ``return_dlpack_outputs=True``
        returns stream-ordered DLPack views and retains imported inputs until outputs drop.
        """
        ...

    # ------------------------------------------------------------------
    # Transfer statistics
    # ------------------------------------------------------------------

    def d2h_transfer_count(self) -> int:
        """Number of device-to-host transfers since last reset."""
        ...

    def reset_d2h_transfer_count(self) -> None:
        """Reset the D2H transfer counter to zero."""
        ...

    def host_transfer_stats(self) -> dict[str, int]:
        """Return ``{dtoh_bytes: int, ...}`` transfer statistics."""
        ...

    def reset_host_transfer_stats(self) -> None:
        """Reset all host-transfer statistics."""
        ...

class IlpTaggedCreditDeviceResult:
    """Device-resident tagged-credit result from :meth:`CompiledIlpProgram.batch_tagged_credit_device`."""

    fact_row_offsets: Any
    """DLPack tensor: start offset in the flat entry arrays for each fact."""
    entry_indices: Any
    """DLPack tensor: flat entry indices."""
    entry_i: Any
    """DLPack tensor: ``i`` component of each tagged entry."""
    entry_j: Any
    """DLPack tensor: ``j`` component of each tagged entry."""
    entry_k: Any
    """DLPack tensor: ``k`` component of each tagged entry."""

def evaluate_soft_ensemble_and_grads(
    relations: Any,
    queries: Any,
    rules: Any,
    rule_logits: Any,
    **kwargs: Unpack[_SoftEnsembleDeviceKwargs],
) -> dict[str, Any]:
    """Standalone soft-ILP ensemble forward + reverse-mode gradients."""
    ...

def evaluate_soft_ensemble_vjp(
    relations: Any,
    query_pairs: Any,
    rules: Any,
    rule_logits: Any,
    upstream_grad_pred: Any,
    **kwargs: Unpack[_SoftEnsembleVjpDeviceKwargs],
) -> dict[str, Any]:
    """Standalone soft-ILP ensemble reverse-mode VJP propagating upstream ``dL/dpred[q]``.

    ``backend="auto"`` selects GPU when any input is DLPack or ``return_dlpack_outputs=True``;
    GPU strictly requires ``uint64`` entity IDs and ``float64`` floats (use ``backend="cpu"``
    for host widening of ``i64/i32/u32`` or ``f32`` DLPack tensors). ``return_dlpack_outputs=True``
    returns stream-ordered DLPack views and retains imported inputs until outputs drop.
    """
    ...

def fit_soft_rule_ensemble(
    relations: Any,
    queries: Any,
    rules: Any,
    **kwargs: Unpack[_FitSoftEnsembleDeviceKwargs],
) -> dict[str, Any]:
    """Standalone Adam training of a soft rule ensemble (including ``"diag_proj"``) over smoothed BCE + L1.

    ``backend="auto"`` selects GPU when any input is DLPack or ``return_dlpack_outputs=True``;
    GPU strictly requires ``uint64`` entity IDs and ``float64`` floats (use ``backend="cpu"``
    for host widening of ``i64/i32/u32`` or ``f32`` DLPack tensors). ``return_dlpack_outputs=True``
    returns stream-ordered DLPack views and retains imported inputs until outputs drop.
    """
    ...

# ---------------------------------------------------------------------------
# DLPack / Arrow utilities
# ---------------------------------------------------------------------------

def dlpack_roundtrip(
    tensor: Any,
    device: int,
    memory_mb: int,
) -> Any:
    """Import a DLPack tensor, copy through CUDA, and re-export as DLPack.

    Primarily used for testing the DLPack import/export pipeline.
    """
    ...

def dlpack_is_cuda(tensor: Any) -> bool:
    """Return True when a DLPack capsule is backed by CUDA memory."""
    ...

def intern_symbols(symbols: list[str]) -> list[int]:
    """Intern strings in XLOG's canonical registry and return their IDs."""
    ...

def resolve_symbols(symbol_ids: list[int]) -> list[str]:
    """Resolve canonical symbol IDs, rejecting any unknown identifier."""
    ...

# ---------------------------------------------------------------------------
# GPU SAT and MaxSAT solvers
# ---------------------------------------------------------------------------

class _AssumptionResult(TypedDict):
    status: Literal["sat", "unsat", "budget_exhausted", "minimal", "trimmed_within_budget"]
    assignment: Optional[list[bool]]
    core: Optional[list[int]]
    conflicts: int

class DeviceMusResult:
    """One owned query result. Only the device prefix of core is valid."""

    ERROR: ClassVar[int]
    MINIMAL: ClassVar[int]
    SAT: ClassVar[int]
    BUDGET_EXHAUSTED: ClassVar[int]
    TRIMMED_WITHIN_BUDGET: ClassVar[int]
    INVALID_INPUT: ClassVar[int]
    LEARNED_CLAUSES_OVERFLOW: ClassVar[int]
    LEARNED_LITS_OVERFLOW: ClassVar[int]
    WATCH_OVERFLOW: ClassVar[int]

    @property
    def status(self) -> DeviceColumn: ...
    @property
    def error(self) -> DeviceColumn: ...
    @property
    def conflicts(self) -> DeviceColumn: ...
    @property
    def core(self) -> DeviceColumn: ...
    @property
    def core_len(self) -> DeviceColumn: ...

class GpuSatSession:
    """Upload a CNF once and reuse its GPU workspace for successive assumption sets.

    Literals are signed, one-based DIMACS integers without zero terminators.
    Variables absent from the clauses must be declared through num_vars.
    Each call replaces the previous assumptions. A zero conflict limit is unlimited.
    """

    def __init__(
        self,
        clauses: Sequence[Sequence[int]],
        *,
        num_vars: Optional[int] = None,
        device: int = 0,
        memory_mb: int = 1024,
    ) -> None: ...
    def solve_assumptions(
        self, assumptions: Sequence[int], *, max_conflicts: int = 0
    ) -> _AssumptionResult:
        """Return sat with an assignment, unsat with a core, or budget_exhausted."""
        ...
    def extract_mus(
        self, assumptions: Sequence[int], *, max_conflicts: int = 0
    ) -> _AssumptionResult:
        """Return sat, minimal, trimmed_within_budget, or budget_exhausted.

        A minimal core is minimal by inclusion. A trimmed core is unsatisfiable
        with minimality undecided. An empty core proves an unsatisfiable base.
        The conflict count includes the initial solve and all deletion checks.
        """
        ...
    def extract_mus_device(
        self, assumptions: Any, *, max_conflicts: int = 0
    ) -> DeviceMusResult:
        """Use a same-provider int32 DeviceColumn prefix or a full 1D int32 CUDA DLPack vector."""
        ...
    def host_transfer_stats(self) -> dict[str, int]:
        """Cumulative provider counts including launch metadata and final observations."""
        ...

def solve_wcnf(
    source: str,
    *,
    device: int = 0,
    memory_mb: int = 1024,
    timeout_ms: Optional[int] = None,
    max_conflicts: int = 0,
    max_learned_clauses: int = 65536,
    max_learned_lits: int = 524288,
    max_proof_u32: int = 2097152,
) -> dict[str, Any]:
    """Parse and solve a DIMACS WCNF or CNF string on GPU using ``xlog-solve``.

    Returns a dictionary with keys ``status`` (``"optimal"``, ``"feasible"``,
    ``"unsat"``, or ``"unknown"``), ``cost``, ``lower_bound``, ``upper_bound``,
    ``num_vars``, ``assignment``, ``conflicts``, ``sat_calls``, and ``elapsed_ms``.
    """
    ...

def solve_maxsat(
    instance: dict[str, Any],
    *,
    device: int = 0,
    memory_mb: int = 1024,
    timeout_ms: Optional[int] = None,
    max_conflicts: int = 0,
    max_learned_clauses: int = 65536,
    max_learned_lits: int = 524288,
    max_proof_u32: int = 2097152,
) -> dict[str, Any]:
    """Solve a structured weighted partial MaxSAT dictionary on GPU using ``xlog-solve``.

    *instance* expects ``{"hard": [[int, ...], ...], "soft": [{"weight": int, "lits": [int, ...]}, ...]}``
    with optional ``"num_vars": int`` (soft entries also accept ``(weight, lits)`` tuples).
    Returns a dictionary with keys ``status``, ``cost``, ``lower_bound``,
    ``upper_bound``, ``num_vars``, ``assignment``, ``conflicts``, ``sat_calls``,
    and ``elapsed_ms``.
    """
    ...

# The following two functions are only present when pyxlog is compiled with
# ``--features arrow-device-import``.  They are included here unconditionally
# so that type checkers can reference them; at runtime they may be absent.

def export_arrow_device(
    dlpack_columns: Any,
    device: int = 0,
    memory_mb: int = 32768,
) -> Any:
    """Export DLPack columns as an Arrow C Device Array capsule (zero-copy).

    Requires the ``arrow-device-import`` feature.
    """
    ...

def import_arrow_device(
    device_array: Any,
    device: int = 0,
    memory_mb: int = 32768,
) -> tuple[list[Any], list[str], int]:
    """Import an Arrow C Device Array capsule as DLPack columns (zero-copy).

    Returns ``(column_capsules, column_names, num_rows)``.
    Requires the ``arrow-device-import`` feature.
    """
    ...
