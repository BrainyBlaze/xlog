"""Type stubs for the top-level ``pyxlog`` package.

Installed wheels re-export everything from :mod:`pyxlog._native`; this file
describes that complete native-backed surface. Source-only imports retain the
``RelationEvidence`` and ``RelationMetadataError`` names for annotations and
exception handling, while native evidence values and operations still require
the extension.
"""

from __future__ import annotations

from typing import Any, Iterator, Optional

# Re-export the full public surface of the native module.
from pyxlog._native import (
    # Native build identity
    __version__ as __version__,
    __git_sha__ as __git_sha__,
    __features__ as __features__,
    __cuda_arch__ as __cuda_arch__,
    register_process_resource_observer as register_process_resource_observer,
    resource_observer_device_certificate as resource_observer_device_certificate,
    NativeCausalModel as NativeCausalModel,
    NativeCausalCache as NativeCausalCache,
    NativeHiddenState as NativeHiddenState,
    NativeGridWorldModel as NativeGridWorldModel,
    NativeFunctionResultNonFiniteError as NativeFunctionResultNonFiniteError,
    NativeAcquisitionMask as NativeAcquisitionMask,
    NativeGridMemory as NativeGridMemory,
    NativeLogits as NativeLogits,
    DirectSemanticSession as DirectSemanticSession,
    SemanticProgramImage as SemanticProgramImage,
    SemanticWorldDeclaration as SemanticWorldDeclaration,
    SemanticWorldOwner as SemanticWorldOwner,
    SemanticContextSource as SemanticContextSource,
    SemanticMaterialSource as SemanticMaterialSource,
    SemanticMaterialBytes as SemanticMaterialBytes,
    SemanticMaterialWriter as SemanticMaterialWriter,
    SemanticMaterialReadWorkspace as SemanticMaterialReadWorkspace,
    prepare_material_source as prepare_material_source,
    SemanticLearningPhaseRecipe as SemanticLearningPhaseRecipe,
    SemanticCompletedMaterial as SemanticCompletedMaterial,
    SemanticCompletedActionComponent as SemanticCompletedActionComponent,
    SemanticCompletedTextAction as SemanticCompletedTextAction,
    SemanticCompletedDecodedEdit as SemanticCompletedDecodedEdit,
    SemanticCompletedActionLane as SemanticCompletedActionLane,
    SemanticCompletedTheoryDelta as SemanticCompletedTheoryDelta,
    SemanticCompletedTaskFacts as SemanticCompletedTaskFacts,
    SemanticCompletedLaneOutcome as SemanticCompletedLaneOutcome,
    SemanticCompletedTaskGround as SemanticCompletedTaskGround,
    SemanticCompletedEditSolution as SemanticCompletedEditSolution,
    SemanticCompletedActionProjection as SemanticCompletedActionProjection,
    SOLVER_ABI_IDENTITY as SOLVER_ABI_IDENTITY,
    CarrierRefused as CarrierRefused,
    SolverResourceExhausted as SolverResourceExhausted,
    RelationMetadataError as RelationMetadataError,
    JointConstraintCarrier as JointConstraintCarrier,
    # Logic (pure Datalog)
    LogicProgram as LogicProgram,
    CompiledLogicProgram as CompiledLogicProgram,
    CompiledConditionedProgram as CompiledConditionedProgram,
    LogicRelationSession as LogicRelationSession,
    LogicQueryResult as LogicQueryResult,
    LogicEvalResult as LogicEvalResult,
    RelationEvidence as RelationEvidence,
    EpistemicEvalResult as EpistemicEvalResult,
    EpistemicEvidence as EpistemicEvidence,
    # Probabilistic / neural-symbolic
    Program as Program,
    CompiledProgram as CompiledProgram,
    EvalResult as EvalResult,
    SemiringEvalResult as SemiringEvalResult,
    McDeviceEvalResult as McDeviceEvalResult,
    DifferentiableProofTraceMap as DifferentiableProofTraceMap,
    # Training
    EpochStats as EpochStats,
    TrainingHistory as TrainingHistory,
    train_model as train_model,
    train_model_tensor as train_model_tensor,
    # ILP
    IlpProgramFactory as IlpProgramFactory,
    CompiledIlpProgram as CompiledIlpProgram,
    IlpTaggedCreditDeviceResult as IlpTaggedCreditDeviceResult,
    evaluate_soft_ensemble_and_grads as evaluate_soft_ensemble_and_grads,
    evaluate_soft_ensemble_vjp as evaluate_soft_ensemble_vjp,
    fit_soft_rule_ensemble as fit_soft_rule_ensemble,
    # DLPack / Arrow utilities
    dlpack_roundtrip as dlpack_roundtrip,
    dlpack_is_cuda as dlpack_is_cuda,
    intern_symbols as intern_symbols,
    resolve_symbols as resolve_symbols,
    # Standalone GPU MaxSAT
    solve_wcnf as solve_wcnf,
    solve_maxsat as solve_maxsat,
)
from pyxlog.autograd import (
    SemiringAnnealingSchedule as SemiringAnnealingSchedule,
    SemiringCircuitLayer as SemiringCircuitLayer,
    parse_semiring_spec as parse_semiring_spec,
)

# Arrow imports are feature-gated; expose them for type checkers but they may
# be absent at runtime when pyxlog is built without ``arrow-device-import``.
try:
    from pyxlog._native import (
        export_arrow_device as export_arrow_device,
        import_arrow_device as import_arrow_device,
    )
except ImportError:
    pass


class AsyncEvaluation:
    def done(self) -> bool: ...
    def cancel(self) -> bool: ...
    def cancelled(self) -> bool: ...
    def exception(self, timeout: Optional[float] = None) -> BaseException | None: ...
    def result(self, timeout: Optional[float] = None) -> Any: ...
    def __await__(self) -> Any: ...


class LogicQueryChunk:
    relation_name: str
    columns: list[str]
    sort_labels: list[str]
    tensors: list[Any]
    offset: int
    num_rows: int
    is_true: bool


class _RuntimeSessionApiMixin:
    def evaluate_async(self, *args: Any, **kwargs: Any) -> AsyncEvaluation: ...
    def progress_stats(self) -> dict[str, Any]: ...
    def put_temporal_relation(
        self,
        name: str,
        dlpack_columns: Any,
        *,
        timestamp_column: str,
        dataset_id: Optional[str] = None,
        row_hashes: Optional[list[str]] = None,
        field_hashes: Optional[dict[str, list[str]]] = None,
        uncertainty: Any = None,
        stream_id: Optional[str] = None,
        order_column: Optional[str] = None,
        source: Optional[str] = None,
        process_boundary: Optional[str] = None,
        temporal_order: Any = None,
    ) -> dict[str, Any]: ...
    def temporal_provenance(self, name: Optional[str] = None) -> dict[str, Any]: ...


def put_temporal_relation(
    session: Any,
    name: str,
    dlpack_columns: Any,
    *,
    timestamp_column: str,
    dataset_id: Optional[str] = None,
    row_hashes: Any = None,
    field_hashes: Any = None,
    uncertainty: Any = None,
    stream_id: Optional[str] = None,
    order_column: Optional[str] = None,
    source: Optional[str] = None,
    process_boundary: Optional[str] = None,
    temporal_order: Any = None,
) -> dict[str, Any]: ...


def temporal_provenance(session: Any, name: str) -> dict[str, Any]: ...


class _StreamingResultMixin:
    def iter_chunks(self, chunk_rows: int = 1024) -> Iterator[LogicQueryChunk]: ...
    def iter_query_chunks(self, chunk_rows: int = 1024) -> Iterator[LogicQueryChunk]: ...


# Package runtime extensions installed on the imported native classes:
# def evaluate_async(self, *args: Any, **kwargs: Any) -> AsyncEvaluation: ...
# def progress_stats(self) -> dict[str, Any]: ...
# def put_temporal_relation(self, name: str, dlpack_columns: Any, *, timestamp_column: str, dataset_id: Optional[str] = None, row_hashes: Optional[list[str]] = None, field_hashes: Optional[dict[str, list[str]]] = None, uncertainty: Any = None, stream_id: Optional[str] = None, order_column: Optional[str] = None, source: Optional[str] = None, process_boundary: Optional[str] = None, temporal_order: Any = None) -> dict[str, Any]: ...
# def temporal_provenance(self, name: Optional[str] = None) -> dict[str, Any]: ...
# def iter_chunks(self, chunk_rows: int = 1024) -> Iterator[LogicQueryChunk]: ...
# def iter_query_chunks(self, chunk_rows: int = 1024) -> Iterator[LogicQueryChunk]: ...
# memory_mb: Optional[int] = None


# Neural lineage package extensions:
# def nn4_lineage(self, name: Optional[str] = None) -> dict[str, Any]: ...
# def record_nn4_influence(self, name: str, *, query: str, changed_acceptance: bool, before: Any = None, after: Any = None, evidence: Optional[dict[str, Any]] = None) -> dict[str, Any]: ...
# nn/4 lineage keys: checkpoint_hash, split_hashes, calibration_metrics,
# cuda_device, influence_audit {registration, records}
