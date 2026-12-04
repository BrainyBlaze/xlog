//! Checkpoint-backed causal decoder, SafeTensors snapshots, and native grid world model.

pub mod causal_decoder;
pub mod causal_snapshot;
pub mod checkpoint;
mod tensor_archive;

pub use causal_decoder::grid_world::{
    ast_predicate_hash, DisabledScope, GridWorldRollout, GridWorldSequenceFit,
    NativeGridWorldModel, RelationalAcquisitionEvaluation, RelationalAcquisitionRule,
    RelationalActivationReport, RelationalDefinition, RelationalProofTrace,
    RelationalRuleProvenance, SceneFacts, SceneRelationData, BUILTIN_INITIAL_ACQUISITION_RULE,
};
pub use causal_decoder::{NativeCausalModel, NativeLogits};
pub use checkpoint::CausalDecoderCheckpoint;
