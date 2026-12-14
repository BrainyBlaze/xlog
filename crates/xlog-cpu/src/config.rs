//! Execution configuration and fail-closed resource quota tracker for `xlog-cpu`.

use std::time::Instant;

use xlog_core::{Result, RuntimeConfig, XlogError};

/// Configuration for pure-CPU XLOG execution, DRed IVM, and WFS/FAEEL evaluation.
///
/// Wraps [`xlog_core::RuntimeConfig`] for shared tuple, iteration, and wall-clock
/// quotas and adds an explicit host-RAM cap (`max_memory_bytes`) so embedded
/// CPU deployments can enforce deterministic fail-closed DoS limits.
#[derive(Debug, Clone)]
pub struct CpuConfig {
    /// Shared XLOG runtime quotas (`max_iterations`, `max_tuples_per_relation`,
    /// `max_total_tuples`, `max_eval_ms`).
    pub runtime: RuntimeConfig,
    /// Optional fail-closed host-memory budget in bytes across live and
    /// intermediate CPU relations (`None` = unlimited).
    pub max_memory_bytes: Option<u64>,
    /// When `true` (default), authored integrity constraints (`:- body.`) fail
    /// closed with [`XlogError::ConstraintViolation`] if any body matches.
    pub enforce_constraints: bool,
}

impl Default for CpuConfig {
    fn default() -> Self {
        Self {
            runtime: RuntimeConfig::default(),
            max_memory_bytes: None,
            enforce_constraints: true,
        }
    }
}

impl CpuConfig {
    /// Wrap an existing [`RuntimeConfig`].
    pub fn from_runtime_config(runtime: RuntimeConfig) -> Self {
        Self {
            runtime,
            ..Self::default()
        }
    }

    /// Set the maximum fixpoint / WFS iteration count (must be `>= 1`).
    pub fn with_max_iterations(mut self, max_iterations: u32) -> Self {
        self.runtime = self.runtime.with_max_iterations(max_iterations);
        self
    }

    /// Set the maximum tuples allowed in any single relation or intermediate output.
    pub fn with_max_tuples_per_relation(mut self, limit: Option<u64>) -> Self {
        self.runtime = self.runtime.with_max_tuples_per_relation(limit);
        self
    }

    /// Set the maximum total live tuples across all relations in a session.
    pub fn with_max_total_tuples(mut self, limit: Option<u64>) -> Self {
        self.runtime = self.runtime.with_max_total_tuples(limit);
        self
    }

    /// Set the fail-closed wall-clock evaluation deadline in milliseconds.
    pub fn with_max_eval_ms(mut self, limit_ms: Option<u64>) -> Self {
        self.runtime = self.runtime.with_max_eval_ms(limit_ms);
        self
    }

    /// Set the fail-closed host memory budget in bytes.
    pub fn with_max_memory_bytes(mut self, limit_bytes: Option<u64>) -> Self {
        self.max_memory_bytes = limit_bytes;
        self
    }

    /// Control whether authored integrity constraints fail evaluation (`true` by default)
    /// or are only recorded for inspection via `CpuSession::constraint_violations`.
    pub fn with_enforce_constraints(mut self, enforce: bool) -> Self {
        self.enforce_constraints = enforce;
        self
    }

    /// Validate all quota settings fail-closed before execution starts.
    pub fn validate(&self) -> Result<()> {
        self.runtime.validate_execution_quotas()?;
        if let Some(0) = self.max_memory_bytes {
            return Err(XlogError::CapacityExceeded {
                context: "CPU executor memory quota validation".to_string(),
                required: 1,
                limit: 0,
                unit: "bytes".to_string(),
            });
        }
        Ok(())
    }
}

/// Active quota enforcement context for a single evaluation or delta update.
#[derive(Debug, Clone)]
pub(crate) struct QuotaTracker<'a> {
    config: &'a CpuConfig,
    started_at: Instant,
}

impl<'a> QuotaTracker<'a> {
    pub(crate) fn start(config: &'a CpuConfig) -> Result<Self> {
        config.validate()?;
        let tracker = Self {
            config,
            started_at: Instant::now(),
        };
        tracker.check_timeout("evaluation start")?;
        Ok(tracker)
    }

    pub(crate) fn max_iterations(&self) -> usize {
        self.config.runtime.max_iterations as usize
    }

    pub(crate) fn check_timeout(&self, context: &str) -> Result<()> {
        self.config
            .runtime
            .check_eval_timeout(self.started_at, context)
    }

    pub(crate) fn check_relation_tuples(&self, count: usize, context: &str) -> Result<()> {
        self.config
            .runtime
            .check_per_relation_tuples(context, count as u64)
    }

    pub(crate) fn check_total_tuples(&self, total: usize, context: &str) -> Result<()> {
        self.config
            .runtime
            .check_total_tuples(total as u64, context)
    }

    pub(crate) fn check_memory_bytes(&self, bytes: u64, context: &str) -> Result<()> {
        if let Some(limit) = self.config.max_memory_bytes {
            if bytes > limit {
                return Err(XlogError::CapacityExceeded {
                    context: context.to_string(),
                    required: bytes,
                    limit,
                    unit: "bytes".to_string(),
                });
            }
        }
        Ok(())
    }
}
