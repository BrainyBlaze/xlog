"""Type stubs for the top-level ``pyxlog`` package.

Installed wheels re-export everything from :mod:`pyxlog._native`; this file
describes that complete native-backed surface. Source-only imports retain the
``RelationEvidence`` and ``RelationMetadataError`` names for annotations and
exception handling, while native evidence values and operations still require
the extension.
"""

from __future__ import annotations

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
    GpuContext as GpuContext,
    LogicProgram as LogicProgram,
    CompiledLogicProgram as CompiledLogicProgram,
    CompiledConditionedProgram as CompiledConditionedProgram,
    LogicRelationSession as LogicRelationSession,
    ProvenanceAtom as ProvenanceAtom,
    PremiseRef as PremiseRef,
    DerivationStep as DerivationStep,
    ProvenanceNode as ProvenanceNode,
    WhyProvenanceDag as WhyProvenanceDag,
    DEFAULT_MAX_DERIVATIONS_PER_ATOM as DEFAULT_MAX_DERIVATIONS_PER_ATOM,
    DeviceColumn as DeviceColumn,
    DeviceBounds as DeviceBounds,
    DeviceRelation as DeviceRelation,
    ConstraintKeys as ConstraintKeys,
    ConstraintViolation as ConstraintViolation,
    ConstraintViolationError as ConstraintViolationError,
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
    # GPU SAT and MaxSAT
    DeviceMusResult as DeviceMusResult,
    GpuMusBatch as GpuMusBatch,
    GpuSatSession as GpuSatSession,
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
