//! Checkpoint-backed causal decoder, SafeTensors snapshots, and native grid world model.

pub mod causal_decoder;
pub mod causal_snapshot;
pub mod checkpoint;
pub mod qwen4_moe;
mod tensor_archive;

pub use causal_decoder::grid_world::{
    ast_predicate_hash, confidence_bp_to_probability, DerivedRelationalEffect,
    DerivedRelationalHazard, DerivedRelationalSubgoal, DirectRelationalInputs, DisabledScope,
    GridWorldRollout, GridWorldSequenceFit, NativeGridWorldModel, RelationalAcquisitionEvaluation,
    RelationalAcquisitionRule, RelationalActivationReport, RelationalDefinition,
    RelationalDefinitionKind, RelationalPriorGrads, RelationalProofTrace, RelationalRouteEdge,
    RelationalRuleProvenance, RelationalValueEdge, RelationalVjpResult, RelationalWeightReport,
    SceneFacts, SceneRelationData, SymbolicGridPrediction, BUILTIN_INITIAL_ACQUISITION_RULE,
    DEFAULT_CONFIDENCE_BP, MAX_CONFIDENCE_BP,
};
pub use causal_decoder::{NativeCausalModel, NativeHiddenState, NativeLogits};
pub use checkpoint::CausalDecoderCheckpoint;
pub use qwen4_moe::{
    PleStorageMode, Qwen4ForwardOutput, Qwen4HybridCache, Qwen4LayerKind, Qwen4LoopSchedule,
    Qwen4MoeEngine, Qwen4PixelValues, Qwen4TextConfig, Qwen4VisionConfig,
};
