//! Backend-independent typed values, scalar expressions, and demand-driven
//! Why-Provenance DAG engine for XLOG.
//!
//! This leaf crate carries zero Arrow, zero CUDA, and zero execution-engine
//! dependencies so both pure-CPU (`xlog-cpu`) and GPU (`xlog-gpu`) backends can
//! share the exact same provenance engine, typed tuples, and canonical symbol
//! ordering without coupling `xlog-gpu` to `xlog-cpu`.

#![warn(missing_docs)]

pub mod expr;
pub mod index;
pub mod provenance;
pub mod value;

pub use index::{format_rule_text, index_provenance_rules, ProvenanceHead, ProvenanceRule};
pub use provenance::{
    explain_with_index_ref, explain_with_source, explain_with_source_and_limits, DerivationStep,
    ExplainLimits, PremiseKind, PremiseRef, ProvenanceAtom, ProvenanceIndexRef, ProvenanceNode,
    ProvenanceProgram, ProvenanceRelationSource, WhyProvenanceDag,
    DEFAULT_MAX_DERIVATIONS_PER_ATOM,
};
pub use value::{extract_join_key, CpuRelation, JoinKey, ScalarValue, TruthValue, Tuple};
