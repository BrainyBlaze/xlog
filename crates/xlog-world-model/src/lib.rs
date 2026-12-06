//! Checkpoint-backed causal decoder, SafeTensors snapshots, and native grid world model.

pub mod causal_decoder;
pub mod causal_snapshot;
pub mod checkpoint;
mod tensor_archive;

pub use causal_decoder::grid_world::{
    ast_predicate_hash, confidence_bp_to_probability, decode_encoded_offset, encode_signed_offset,
    DerivedRelationalEffect, DerivedRelationalHazard, DerivedRelationalSubgoal, DisabledScope,
    GridWorldRollout, GridWorldSequenceFit, NativeGridWorldModel, RelationalAcquisitionEvaluation,
    RelationalAcquisitionRule, RelationalActivationReport, RelationalDefinition,
    RelationalDefinitionKind, RelationalProofTrace, RelationalRuleProvenance,
    RelationalWeightReport, SceneFacts, SceneRelationData, SymbolicGridPrediction,
    BUILTIN_INITIAL_ACQUISITION_RULE, CELL_OBJECT_IDS_BYTES, DEFAULT_CONFIDENCE_BP,
    MAX_CONFIDENCE_BP, MAX_ENCODED_OFFSET, NO_OBJECT_ID, OFFSET_ENCODING_BIAS,
};
pub use causal_decoder::{NativeCausalModel, NativeLogits};
pub use checkpoint::CausalDecoderCheckpoint;
