//! Checkpoint-backed causal decoder, SafeTensors snapshots, and native grid world model.

pub mod causal_decoder;
pub mod causal_snapshot;
pub mod checkpoint;
mod tensor_archive;

pub use causal_decoder::grid_world::{
    DisabledScope, NativeGridWorldModel, RelationalActivationReport, RelationalDefinition,
    RelationalProofTrace, RelationalRuleProvenance, SceneFacts, SceneRelationData,
};
pub use causal_decoder::{NativeCausalModel, NativeLogits};
pub use checkpoint::CausalDecoderCheckpoint;
