//! Error types for XLOG

use thiserror::Error;

mod diagnostic_owner;

pub use diagnostic_owner::OwnedDiagnostic;

/// Typed scalar value captured inside a constraint violation witness tuple.
#[derive(Debug, Clone, PartialEq)]
pub enum ConstraintWitnessValue {
    /// Boolean scalar.
    Bool(bool),
    /// Unsigned 32-bit integer.
    U32(u32),
    /// Unsigned 64-bit integer.
    U64(u64),
    /// Signed 32-bit integer.
    I32(i32),
    /// Signed 64-bit integer.
    I64(i64),
    /// 32-bit IEEE 754 float.
    F32(f32),
    /// 64-bit IEEE 754 float.
    F64(f64),
    /// Resolved symbol text.
    Symbol(String),
}

impl std::fmt::Display for ConstraintWitnessValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bool(v) => write!(f, "{v}"),
            Self::U32(v) => write!(f, "{v}"),
            Self::U64(v) => write!(f, "{v}"),
            Self::I32(v) => write!(f, "{v}"),
            Self::I64(v) => write!(f, "{v}"),
            Self::F32(v) => write!(f, "{v}"),
            Self::F64(v) => write!(f, "{v}"),
            Self::Symbol(v) => write!(f, "{v:?}"),
        }
    }
}

/// Structured witness sample captured from the first violated integrity
/// constraint before rollback.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstraintViolationDetails {
    /// Human-readable constraint body when available.
    pub body: Option<String>,
    /// Projected variable names corresponding to each witness column (empty for
    /// 0-variable ground constraints; capped at the compiler projection limit).
    pub witness_columns: Vec<String>,
    /// Bounded sample of violating witness tuples captured from this constraint
    /// before rollback. When `truncated` is `true`, only a leading prefix of the
    /// relation was downloaded (or payload download was suppressed under strict
    /// deterministic D2H), and later constraints may also have been violated.
    pub sample_rows: Vec<Vec<ConstraintWitnessValue>>,
    /// `true` when additional violating rows exist for this constraint beyond
    /// `sample_rows` (or when payload download was suppressed).
    pub truncated: bool,
}

/// A capacity-owner refusal whose representation allocates no diagnostic text.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum AllocationRefusal {
    /// The exact request would exceed the original owner's capacity.
    #[error("requested {requested} bytes with {used} live bytes and capacity {capacity} bytes")]
    Capacity {
        /// Bytes requested from the original capacity owner.
        requested: u64,
        /// Bytes held by live reservations at the refusal boundary.
        used: u64,
        /// The original owner's unchanged byte limit.
        capacity: u64,
    },
    /// An allocation extent cannot be represented on this host.
    #[error("allocation extent overflow")]
    ExtentOverflow,
    /// The original allocation owner's state cannot be read safely.
    #[error("allocation owner is poisoned")]
    Poisoned,
}

/// Count the original formatter's UTF-8 bytes without constructing a string.
pub fn formatted_text_extent(arguments: std::fmt::Arguments<'_>) -> crate::Result<u64> {
    struct Extent(u64);
    impl std::fmt::Write for Extent {
        fn write_str(&mut self, text: &str) -> std::fmt::Result {
            self.0 = self
                .0
                .checked_add(u64::try_from(text.len()).map_err(|_| std::fmt::Error)?)
                .ok_or(std::fmt::Error)?;
            Ok(())
        }
    }
    let mut extent = Extent(0);
    std::fmt::write(&mut extent, arguments)
        .map_err(|_| XlogError::allocation_extent_overflow("formatted text"))?;
    Ok(extent.0)
}

/// Bound the canonical growable formatter, including an overlapping old buffer.
pub fn formatted_text_allocation_bytes(arguments: std::fmt::Arguments<'_>) -> crate::Result<u64> {
    // Initial literal estimation and geometric growth need at most twice the
    // final extent; old and replacement byte buffers may coexist during growth.
    formatted_text_extent(arguments)?
        .checked_mul(2)
        .and_then(|n| n.checked_add(8))
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| XlogError::allocation_extent_overflow("formatted text"))
}

/// Primary error type for XLOG operations
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum XlogError {
    /// An original diagnostic with inseparable allocation custody.
    ///
    /// Its displayed message and underlying classification are unchanged.
    #[error(transparent)]
    OwnedDiagnostic(std::sync::Arc<OwnedDiagnostic>),

    /// A refusal before diagnostic storage has been acquired. The operation
    /// name and structured reason are inline; rendering belongs to its owner.
    #[error("Allocation refused: {operation}: {reason}")]
    AllocationRefused {
        /// Static name of the operation that requested storage.
        operation: &'static str,
        /// Original structured refusal, without formatted diagnostic storage.
        reason: AllocationRefusal,
    },

    /// Parse error from the Datalog frontend.
    #[error("Parse error: {0}")]
    Parse(String),

    /// Stratification failed due to a cycle through negation.
    #[error("Stratification failed: cycle through negation involving {0:?}")]
    StratificationCycle(Vec<String>),

    /// A variable is not bound in any positive body literal (domain safety violation).
    #[error("Domain safety: variable {0} not bound in positive literal")]
    UnsafeVariable(String),

    /// A runtime configuration value was present but malformed.
    #[error("Invalid configuration {name}={value:?}; expected {expected}")]
    Configuration {
        /// Configuration key or environment variable name.
        name: String,
        /// Rejected value, or a diagnostic placeholder when it is not Unicode.
        value: String,
        /// Human-readable description of the accepted value domain.
        expected: &'static str,
    },

    /// GPU memory budget exceeded.
    #[error("Resource exhausted: {context}, estimated {estimated_bytes} bytes, budget {budget_bytes} bytes")]
    ResourceExhausted {
        /// Description of the operation that exceeded the budget.
        context: String,
        /// Estimated memory required in bytes.
        estimated_bytes: u64,
        /// Available memory budget in bytes.
        budget_bytes: u64,
    },

    /// A non-memory cardinality, dimension, or fixed-capacity limit was exceeded.
    #[error("Capacity exceeded: {context}, required {required} {unit}, limit {limit} {unit}")]
    CapacityExceeded {
        /// Operation or data structure whose capacity was exceeded.
        context: String,
        /// Minimum observed or requested capacity.
        required: u64,
        /// Configured or representable capacity.
        limit: u64,
        /// Human-readable unit shared by `required` and `limit`.
        unit: String,
    },

    /// Execution exceeded its configured wall-clock time budget.
    #[error("Execution timed out: {context}, elapsed {elapsed_ms} ms, limit {limit_ms} ms")]
    Timeout {
        /// Execution stage or operation where the timeout tripped.
        context: String,
        /// Elapsed wall-clock time in milliseconds.
        elapsed_ms: u64,
        /// Configured wall-clock time limit in milliseconds.
        limit_ms: u64,
    },

    /// A bounded iterative computation failed to reach its required fixpoint.
    #[error(
        "Convergence failed: {context}, {unconverged_worlds} of {total_worlds} worlds did not converge within {iteration_limit} iterations"
    )]
    ConvergenceFailure {
        /// Iterative computation that did not converge.
        context: String,
        /// Number of worlds that remained unconverged.
        unconverged_worlds: u64,
        /// Total number of evaluated worlds.
        total_worlds: u64,
        /// Maximum iterations executed per world.
        iteration_limit: u64,
    },

    /// The D4 **compile** phase declined a CNF too large to compile safely
    /// (the knowledge-compilation emit buffers are fixed-capacity; a larger
    /// instance would overrun them and fail with a context-poisoning CUDA
    /// launch error). A typed, catchable decline distinct from the verify-phase
    /// signal — "too big to compile", not "verify gave up". The caller can skip
    /// the query or fall back to an approximate engine.
    #[error("D4 compile declined: {context}: {detail}")]
    CompileCapacityExceeded {
        /// Description of the compile operation that was declined.
        context: String,
        /// Which capacity tripped and its measured/configured values.
        detail: String,
    },

    /// The GPU CDCL equivalence **verifier** declined rather than risk a
    /// CUDA launch failure that poisons the primary context: a per-verify
    /// conflict budget ran out before the search reached a definite answer
    /// (INDETERMINATE — declined fail-closed, never trusted as a proof).
    /// Distinct from [`CompileCapacityExceeded`] so the two phases stay
    /// diagnosably separate. The caller can skip the query or fall back to an
    /// approximate engine.
    #[error("D4 equivalence verify declined: {context}: {detail}")]
    VerifyBudgetExceeded {
        /// Description of the verify operation that was declined.
        context: String,
        /// Which budget tripped and its measured/configured values.
        detail: String,
    },

    /// GPU kernel launch or execution error.
    #[error("Kernel error: {0}")]
    Kernel(String),

    /// A causal function's result contains nonfinite FP32 values, as observed
    /// by a successfully completed native finite check and flag read.
    #[error(
        "Kernel error: native numerical execution: numerical execution produced nonfinite FP32 values in function result"
    )]
    FunctionResultNonFinite,

    /// Type checking or inference error.
    #[error("Type error: {0}")]
    Type(String),

    /// Compilation pipeline error.
    #[error("Compilation error: {0}")]
    Compilation(String),

    /// Epistemic construct is known to the frontend but unsupported in this context.
    #[error("Unsupported epistemic construct: {construct} ({context})")]
    UnsupportedEpistemicConstruct {
        /// Construct that was rejected.
        construct: String,
        /// Context where the construct was rejected.
        context: String,
    },

    /// A compiler-generated integrity-constraint relation contains witness rows.
    #[error(
        "Constraint {constraint_index} violated: {relation_name} produced {witness_rows} witness row(s)"
    )]
    ConstraintViolation {
        /// Source-order constraint index encoded by the compiler-generated relation.
        constraint_index: usize,
        /// Compiler-generated relation that contains the violation witnesses.
        relation_name: String,
        /// Number of materialized violation witnesses.
        witness_rows: usize,
        /// Optional structured witness columns and bounded sample captured before rollback.
        details: Option<Box<ConstraintViolationDetails>>,
    },

    /// Runtime execution error.
    #[error("Execution error: {0}")]
    Execution(String),
}

impl XlogError {
    /// Report allocation geometry overflow without first allocating its text.
    pub fn allocation_extent_overflow(operation: &'static str) -> Self {
        Self::AllocationRefused {
            operation,
            reason: AllocationRefusal::ExtentOverflow,
        }
    }

    /// Return the original classified error without discarding its owner.
    pub fn unowned(&self) -> &Self {
        match self {
            Self::OwnedDiagnostic(diagnostic) => diagnostic.error().unowned(),
            error => error,
        }
    }

    /// Return structured constraint witness details when this error is a
    /// [`Self::ConstraintViolation`] carrying a captured witness sample.
    pub fn constraint_violation_details(&self) -> Option<&ConstraintViolationDetails> {
        match self.unowned() {
            Self::ConstraintViolation { details, .. } => details.as_deref(),
            _ => None,
        }
    }

    /// Attach allocation receipts whose carrier metadata was acquired before
    /// the compilation attempt. This transfers custody; it does not acquire or
    /// reconstruct the diagnostic's payload allocation.
    pub fn with_diagnostic_owner(
        self,
        allocations: std::sync::Arc<dyn Send + Sync>,
        metadata: std::sync::Arc<dyn Send + Sync>,
    ) -> Self {
        Self::OwnedDiagnostic(std::sync::Arc::new(OwnedDiagnostic::new(
            self,
            allocations,
            metadata,
        )))
    }

    /// Create a Kernel error with structured context: "op: detail: source".
    pub fn kernel_ctx(op: &str, detail: &str, source: &impl std::fmt::Display) -> Self {
        XlogError::Kernel(format!("{op}: {detail}: {source}"))
    }

    /// Create an Execution error with structured context.
    pub fn execution_ctx(op: &str, detail: &str, source: &impl std::fmt::Display) -> Self {
        XlogError::Execution(format!("{op}: {detail}: {source}"))
    }

    /// Create a Compilation error with structured context.
    pub fn compilation_ctx(op: &str, detail: &str, source: &impl std::fmt::Display) -> Self {
        XlogError::Compilation(format!("{op}: {detail}: {source}"))
    }
}

/// Result alias using XlogError
pub type Result<T> = std::result::Result<T, XlogError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_error_display() {
        let err = XlogError::Parse("unexpected token".to_string());
        assert_eq!(err.to_string(), "Parse error: unexpected token");
    }

    #[test]
    fn test_stratification_cycle_display() {
        let err = XlogError::StratificationCycle(vec!["foo".to_string(), "bar".to_string()]);
        assert!(err.to_string().contains("foo"));
        assert!(err.to_string().contains("bar"));
    }

    #[test]
    fn test_resource_exhausted_display() {
        let err = XlogError::ResourceExhausted {
            context: "join operation".to_string(),
            estimated_bytes: 1024,
            budget_bytes: 512,
        };
        assert!(err.to_string().contains("1024"));
        assert!(err.to_string().contains("512"));
    }

    #[test]
    fn test_capacity_exceeded_display_preserves_non_byte_units() {
        let err = XlogError::CapacityExceeded {
            context: "resident sparse rows".to_string(),
            required: 65,
            limit: 64,
            unit: "rows per world".to_string(),
        };
        assert_eq!(
            err.to_string(),
            "Capacity exceeded: resident sparse rows, required 65 rows per world, limit 64 rows per world"
        );
    }

    #[test]
    fn test_timeout_display() {
        let err = XlogError::Timeout {
            context: "recursive fixpoint iteration 4".to_string(),
            elapsed_ms: 251,
            limit_ms: 250,
        };
        assert_eq!(
            err.to_string(),
            "Execution timed out: recursive fixpoint iteration 4, elapsed 251 ms, limit 250 ms"
        );
    }

    #[test]
    fn test_convergence_failure_display_reports_affected_worlds_and_limit() {
        let err = XlogError::ConvergenceFailure {
            context: "resident Monte Carlo fixpoint".to_string(),
            unconverged_worlds: 3,
            total_worlds: 128,
            iteration_limit: 7,
        };
        assert_eq!(
            err.to_string(),
            "Convergence failed: resident Monte Carlo fixpoint, 3 of 128 worlds did not converge within 7 iterations"
        );
    }

    #[test]
    fn test_constraint_violation_display() {
        let err = XlogError::ConstraintViolation {
            constraint_index: 3,
            relation_name: "__xlog_constraint_3".to_string(),
            witness_rows: 2,
            details: None,
        };
        assert_eq!(
            err.to_string(),
            "Constraint 3 violated: __xlog_constraint_3 produced 2 witness row(s)"
        );
        assert!(err.constraint_violation_details().is_none());
    }

    #[test]
    fn test_kernel_ctx() {
        let err = XlogError::kernel_ctx("download_column", "dtoh copy failed", &"device error 42");
        assert_eq!(
            err.to_string(),
            "Kernel error: download_column: dtoh copy failed: device error 42"
        );
    }

    #[test]
    fn test_execution_ctx() {
        let err = XlogError::execution_ctx("execute_node", "filter failed", &"type mismatch");
        assert_eq!(
            err.to_string(),
            "Execution error: execute_node: filter failed: type mismatch"
        );
    }

    #[test]
    fn test_compilation_ctx() {
        let err = XlogError::compilation_ctx("compile_d4", "frontier overflow", &"limit 1024");
        assert_eq!(
            err.to_string(),
            "Compilation error: compile_d4: frontier overflow: limit 1024"
        );
    }
}
