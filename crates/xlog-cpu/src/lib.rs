//! Pure-CPU execution engine for XLOG programs with zero Arrow and zero CUDA dependencies.
//!
//! `xlog-cpu` is an explicit opt-in CPU execution crate designed for embedded
//! single-binary Rust deployments that require:
//! - Stratified Datalog (joins, filters, projections, arithmetic, comparisons,
//!   aggregates, recursion, queries, and integrity constraints) executed directly
//!   from canonical [`xlog_ir::ExecutionPlan`] strata produced by `xlog-logic`.
//! - Three-valued Well-Founded Semantics (WFS) over cycles through negation via
//!   Van Gelder alternating fixpoint `(L, U)`.
//! - Single-agent founded FAEEL (`#pragma epistemic_mode = faeel`, `know`,
//!   `possible`, `not know`, `not possible`).
//! - Incremental 3-phase DRed (Delete-and-Rederive) view maintenance over
//!   positive monotone strata, with exact WFS updates on affected non-monotone
//!   strata and atomic rollback on quota or constraint failure.
//! - On-demand targeted Why-Provenance DAG generation (`CpuSession::explain`)
//!   with zero cost on the hot DRed update path.
//! - Native typed [`xlog_core::ScalarType`] EDB values (`ScalarValue` / `Tuple`
//!   / `EdbDelta`) without source-string interpolation.
//! - Fail-closed resource quotas (`CpuConfig`: iteration, per-relation tuple,
//!   total tuple, memory, and wall-clock limits).

#![warn(missing_docs)]

mod compiler;
mod config;
mod executor;
mod expr;
mod provenance;
mod value;

pub use compiler::CpuProgram;
pub use config::CpuConfig;
pub use executor::{
    ConstraintViolation, CpuSession, EdbDelta, EvalStats, RelationDelta, TruthValue,
};
pub use provenance::{
    explain_with_source, explain_with_source_and_limits, DerivationStep, ExplainLimits,
    PremiseKind, PremiseRef, ProvenanceAtom, ProvenanceNode, ProvenanceProgram,
    ProvenanceRelationSource, WhyProvenanceDag, DEFAULT_MAX_DERIVATIONS_PER_ATOM,
};
pub use value::{CpuRelation, ScalarValue, Tuple};
