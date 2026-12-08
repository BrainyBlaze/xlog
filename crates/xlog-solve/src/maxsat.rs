//! Standalone GPU-accelerated weighted partial MaxSAT solver over `GpuCdclSolver`.
//!
//! Supports standard DIMACS WCNF (both legacy `p wcnf <vars> <clauses> <top>` and
//! modern MSE-2022+ headerless `h ...` / `<weight> ... 0`), plain DIMACS CNF
//! (`p cnf <vars> <clauses>`), and structured hard/soft clause instances.
//!
//! # Algorithm
//!
//! 1. Normalize and deduplicate clauses, extract irreducible empty-soft base cost,
//!    and normalize soft weights by their greatest common divisor.
//! 2. Obtain an initial hard-feasible incumbent (or prove `Unsat`) using the GPU CDCL
//!    solver on the hard clauses alone, giving an immediate anytime upper bound `UB`.
//! 3. Encode the soft-clause cost sum once via a weight-grouped, exact bidirectional
//!    Wallace binary-adder network (`O(m)` adders per weight group plus `O(G log W)`
//!    group accumulation) so every auxiliary relaxation and adder variable is uniquely
//!    determined by unit propagation from the original problem variables (`decision_base_limit
//!    = num_vars`), and tighten `[LB, UB]` with deterministic binary search, reusable
//!    zero-auxiliary-variable lexicographic bound clauses, and soft-clause hardening (`w_i > mid`).
//! 4. Return a deterministic [`GpuMaxSatResult`] (`Optimal`, `Feasible`, `Unsat`, or
//!    `Unknown`) with exact verified incumbent cost and bounds.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use xlog_core::{Result, XlogError};
use xlog_cuda::CudaKernelProvider;

use crate::gpu_cdcl::{GpuCdclConfig, GpuCdclOutcome, GpuCdclSolver, GpuCdclWorkspace};
use crate::gpu_cnf::GpuCnf;
use crate::instance::{Clause, Literal, SolveInstance};

/// A weighted soft clause in a partial MaxSAT instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightedSoftClause {
    /// Positive penalty incurred when every literal in `literals` is falsified.
    pub weight: u64,
    /// Disjunction of literals (0-indexed variables).
    pub literals: Vec<Literal>,
}

impl WeightedSoftClause {
    /// Construct a weighted soft clause with a strictly positive weight.
    pub fn new(weight: u64, literals: Vec<Literal>) -> Result<Self> {
        if weight == 0 {
            return Err(XlogError::Parse(
                "soft clause weight must be strictly positive (> 0)".to_string(),
            ));
        }
        Ok(Self { weight, literals })
    }
}

/// A standalone weighted partial MaxSAT (WCNF) instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WcnfInstance {
    /// Number of propositional variables (0-indexed `0..num_vars`).
    pub num_vars: u32,
    /// Hard clauses that every feasible assignment must satisfy.
    pub hard_clauses: Vec<Clause>,
    /// Weighted soft clauses whose falsification penalties are minimized.
    pub soft_clauses: Vec<WeightedSoftClause>,
}

impl WcnfInstance {
    /// Construct a [`WcnfInstance`] from DIMACS 1-based signed integer clauses.
    ///
    /// When `num_vars` is `None`, the variable count is inferred from the largest
    /// literal variable index present across `hard` and `soft`.
    pub fn from_dimacs_clauses(
        num_vars: Option<u32>,
        hard: Vec<Vec<i32>>,
        soft: Vec<(u64, Vec<i32>)>,
    ) -> Result<Self> {
        let mut max_var = 0u32;
        let mut hard_clauses = Vec::with_capacity(hard.len());
        for (idx, raw_lits) in hard.into_iter().enumerate() {
            let lits = parse_dimacs_int_clause(&raw_lits, num_vars, &mut max_var)
                .map_err(|e| XlogError::Parse(format!("hard clause {idx}: {e}")))?;
            hard_clauses.push(Clause::new(lits));
        }

        let mut soft_clauses = Vec::with_capacity(soft.len());
        for (idx, (weight, raw_lits)) in soft.into_iter().enumerate() {
            if weight == 0 {
                return Err(XlogError::Parse(format!(
                    "soft clause {idx}: weight must be > 0"
                )));
            }
            let lits = parse_dimacs_int_clause(&raw_lits, num_vars, &mut max_var)
                .map_err(|e| XlogError::Parse(format!("soft clause {idx}: {e}")))?;
            soft_clauses.push(WeightedSoftClause {
                weight,
                literals: lits,
            });
        }

        Ok(Self {
            num_vars: num_vars.unwrap_or(max_var),
            hard_clauses,
            soft_clauses,
        })
    }

    /// Parse a DIMACS WCNF or CNF text payload.
    ///
    /// Accepts:
    /// - Legacy WCNF: `p wcnf <vars> <clauses> [<top>]` with weighted clauses (`w >= top` hard).
    /// - MSE-2022+ headerless WCNF: `h <lits...> 0` (hard) and `<weight> <lits...> 0` (soft).
    /// - Plain DIMACS CNF: `p cnf <vars> <clauses>` (all clauses hard).
    pub fn from_dimacs_wcnf(input: &str) -> Result<Self> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Mode {
            Auto,
            Cnf { expected_vars: u32 },
            LegacyWcnf { expected_vars: u32, top: u64 },
            ModernWcnf,
        }

        let mut mode = Mode::Auto;
        let mut tokens: Vec<(usize, &str)> = Vec::new();

        for (line_idx, raw_line) in input.lines().enumerate() {
            let line_no = line_idx + 1;
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "c"
                || trimmed.starts_with("c ")
                || trimmed.starts_with("c\t")
                || trimmed.starts_with("c\r")
            {
                continue;
            }
            if trimmed.starts_with("p ") || trimmed.starts_with("p\t") {
                if mode != Mode::Auto || !tokens.is_empty() {
                    return Err(XlogError::Parse(format!(
                        "line {line_no}: unexpected duplicate or late DIMACS header `{trimmed}`"
                    )));
                }
                let parts: Vec<&str> = trimmed.split_whitespace().collect();
                match parts.as_slice() {
                    ["p", "cnf", vars_s, clauses_s] => {
                        let expected_vars = parse_u32_header(vars_s, line_no, "num_vars")?;
                        let _expected_clauses =
                            parse_u64_header(clauses_s, line_no, "num_clauses")?;
                        mode = Mode::Cnf { expected_vars };
                    }
                    ["p", "wcnf", vars_s, clauses_s] => {
                        let expected_vars = parse_u32_header(vars_s, line_no, "num_vars")?;
                        let _expected_clauses =
                            parse_u64_header(clauses_s, line_no, "num_clauses")?;
                        mode = Mode::LegacyWcnf {
                            expected_vars,
                            top: u64::MAX,
                        };
                    }
                    ["p", "wcnf", vars_s, clauses_s, top_s] => {
                        let expected_vars = parse_u32_header(vars_s, line_no, "num_vars")?;
                        let _expected_clauses =
                            parse_u64_header(clauses_s, line_no, "num_clauses")?;
                        let top = parse_u64_header(top_s, line_no, "top weight")?;
                        if top == 0 {
                            return Err(XlogError::Parse(format!(
                                "line {line_no}: WCNF top weight must be > 0"
                            )));
                        }
                        mode = Mode::LegacyWcnf { expected_vars, top };
                    }
                    _ => {
                        return Err(XlogError::Parse(format!(
                            "line {line_no}: invalid DIMACS header `{trimmed}`"
                        )));
                    }
                }
                continue;
            }

            if mode == Mode::Auto {
                mode = Mode::ModernWcnf;
            }
            for tok in trimmed.split_whitespace() {
                tokens.push((line_no, tok));
            }
        }

        let declared_vars = match mode {
            Mode::Cnf { expected_vars } | Mode::LegacyWcnf { expected_vars, .. } => {
                Some(expected_vars)
            }
            Mode::Auto | Mode::ModernWcnf => None,
        };

        let mut hard_clauses = Vec::new();
        let mut soft_clauses = Vec::new();
        let mut max_var = 0u32;
        let mut idx = 0usize;

        while idx < tokens.len() {
            let (start_line, first_tok) = tokens[idx];
            if first_tok == "%" {
                break;
            }
            let soft_weight: Option<u64> = match mode {
                Mode::Cnf { .. } => None,
                Mode::ModernWcnf | Mode::Auto => {
                    idx += 1;
                    if first_tok == "h" {
                        None
                    } else {
                        let w = first_tok.parse::<u64>().map_err(|_| {
                            XlogError::Parse(format!(
                                "line {start_line}: expected `h` or positive integer clause weight, got `{first_tok}`"
                            ))
                        })?;
                        if w == 0 {
                            return Err(XlogError::Parse(format!(
                                "line {start_line}: soft clause weight must be > 0"
                            )));
                        }
                        Some(w)
                    }
                }
                Mode::LegacyWcnf { top, .. } => {
                    idx += 1;
                    if first_tok == "h" {
                        None
                    } else {
                        let w = first_tok.parse::<u64>().map_err(|_| {
                            XlogError::Parse(format!(
                                "line {start_line}: expected integer clause weight, got `{first_tok}`"
                            ))
                        })?;
                        if w == 0 {
                            return Err(XlogError::Parse(format!(
                                "line {start_line}: clause weight must be > 0"
                            )));
                        }
                        if w >= top {
                            None
                        } else {
                            Some(w)
                        }
                    }
                }
            };

            let mut lits = Vec::new();
            let mut terminated = false;
            while idx < tokens.len() {
                let (tok_line, tok) = tokens[idx];
                idx += 1;
                let dimacs = tok.parse::<i32>().map_err(|_| {
                    XlogError::Parse(format!("line {tok_line}: invalid DIMACS literal `{tok}`"))
                })?;
                if dimacs == 0 {
                    terminated = true;
                    break;
                }
                let lit = dimacs_int_to_literal(dimacs, declared_vars, &mut max_var)
                    .map_err(|e| XlogError::Parse(format!("line {tok_line}: {e}")))?;
                lits.push(lit);
            }
            if !terminated {
                return Err(XlogError::Parse(format!(
                    "line {start_line}: unterminated clause (missing trailing `0`)"
                )));
            }

            match soft_weight {
                None => hard_clauses.push(Clause::new(lits)),
                Some(weight) => soft_clauses.push(WeightedSoftClause {
                    weight,
                    literals: lits,
                }),
            }
        }

        Ok(Self {
            num_vars: declared_vars.unwrap_or(max_var),
            hard_clauses,
            soft_clauses,
        })
    }

    /// Evaluate a 0-indexed boolean assignment against this WCNF instance.
    ///
    /// Returns `None` if `assignment.len() < self.num_vars` or any hard clause is
    /// falsified; otherwise returns `Some(cost)` equal to the exact sum of weights
    /// of falsified soft clauses.
    pub fn evaluate_assignment(&self, assignment: &[bool]) -> Option<u64> {
        if assignment.len() < self.num_vars as usize {
            return None;
        }
        for clause in &self.hard_clauses {
            if !clause.literals.iter().any(|lit| lit.eval(assignment)) {
                return None;
            }
        }
        let mut cost = 0u64;
        for soft in &self.soft_clauses {
            let satisfied = soft.literals.iter().any(|lit| lit.eval(assignment));
            if !satisfied {
                cost = cost.checked_add(soft.weight)?;
            }
        }
        Some(cost)
    }
}

/// Terminal status of a standalone GPU MaxSAT solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaxSatStatus {
    /// Certified globally optimal assignment (`lower_bound == upper_bound == cost`).
    Optimal,
    /// Certified hard-feasible incumbent found, stopped by timeout or budget before proving optimality.
    Feasible,
    /// Hard clauses are proven unsatisfiable.
    Unsat,
    /// Timeout or budget exhausted before finding any hard-feasible assignment.
    Unknown,
}

impl MaxSatStatus {
    /// Stable lowercase wire label used by CLI JSON and Python bindings.
    pub const fn as_str(self) -> &'static str {
        match self {
            MaxSatStatus::Optimal => "optimal",
            MaxSatStatus::Feasible => "feasible",
            MaxSatStatus::Unsat => "unsat",
            MaxSatStatus::Unknown => "unknown",
        }
    }
}

/// Configuration for [`GpuMaxSatSolver`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct GpuMaxSatConfig {
    /// Optional host wall-clock budget in milliseconds checked between GPU CDCL steps.
    ///
    /// Pair with `max_conflicts` to bound individual GPU CDCL kernel launches as well.
    pub timeout_ms: Option<u64>,
    /// Total conflict budget across all GPU CDCL calls (`0` = unlimited).
    pub max_conflicts: u32,
    /// Underlying GPU CDCL arena and restart configuration.
    pub cdcl: GpuCdclConfig,
}

impl Default for GpuMaxSatConfig {
    fn default() -> Self {
        let mut cdcl = GpuCdclConfig::default();
        cdcl.max_learned_clauses = 65_536;
        cdcl.max_learned_lits = 524_288;
        cdcl.max_proof_u32 = 2_097_152;
        Self {
            timeout_ms: None,
            max_conflicts: 0,
            cdcl,
        }
    }
}

impl GpuMaxSatConfig {
    /// Set the optional wall-clock timeout in milliseconds.
    pub fn with_timeout_ms(mut self, timeout_ms: Option<u64>) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    /// Set the total conflict budget across all GPU CDCL calls (`0` = unlimited).
    pub fn with_max_conflicts(mut self, max_conflicts: u32) -> Self {
        self.max_conflicts = max_conflicts;
        self
    }

    /// Override the underlying [`GpuCdclConfig`].
    pub fn with_cdcl(mut self, cdcl: GpuCdclConfig) -> Self {
        self.cdcl = cdcl;
        self
    }

    /// Validate solver configuration parameters before allocating GPU resources.
    pub fn validate(&self) -> Result<()> {
        if self.cdcl.max_learned_clauses == 0 {
            return Err(XlogError::Configuration {
                name: "max_learned_clauses".to_string(),
                value: "0".to_string(),
                expected: "an integer >= 1",
            });
        }
        if self.cdcl.max_learned_lits == 0 {
            return Err(XlogError::Configuration {
                name: "max_learned_lits".to_string(),
                value: "0".to_string(),
                expected: "an integer >= 1",
            });
        }
        if self.cdcl.max_proof_u32 < 2 {
            return Err(XlogError::Configuration {
                name: "max_proof_u32".to_string(),
                value: self.cdcl.max_proof_u32.to_string(),
                expected: "an integer >= 2",
            });
        }
        Ok(())
    }
}

/// Structured output returned by [`GpuMaxSatSolver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuMaxSatResult {
    /// Optimization status (`Optimal`, `Feasible`, `Unsat`, or `Unknown`).
    pub status: MaxSatStatus,
    /// Exact falsified soft-clause weight of `assignment` when `Optimal` or `Feasible`.
    pub cost: Option<u64>,
    /// Certified lower bound on the optimal cost (`Some` whenever hard clauses are not `Unsat`).
    pub lower_bound: Option<u64>,
    /// Certified upper bound on the optimal cost (equals `cost` when an incumbent exists).
    pub upper_bound: Option<u64>,
    /// Number of problem variables in the input instance.
    pub num_vars: u32,
    /// Best verified 0-indexed boolean assignment (`len == num_vars`) when `Optimal` or `Feasible`.
    pub assignment: Option<Vec<bool>>,
    /// Total GPU CDCL conflicts (learned clauses) accumulated across all SAT calls.
    pub conflicts: u64,
    /// Number of GPU CDCL SAT calls dispatched.
    pub sat_calls: u32,
    /// Wall-clock duration of the solve in milliseconds.
    pub elapsed_ms: u64,
}

/// Standalone GPU-backed weighted partial MaxSAT solver using [`GpuCdclSolver`].
pub struct GpuMaxSatSolver {
    provider: Arc<CudaKernelProvider>,
    config: GpuMaxSatConfig,
}

impl GpuMaxSatSolver {
    /// Create a new standalone GPU MaxSAT solver backed by `provider`.
    pub fn new(provider: Arc<CudaKernelProvider>, config: GpuMaxSatConfig) -> Self {
        Self { provider, config }
    }

    /// Borrow the active MaxSAT configuration.
    pub fn config(&self) -> &GpuMaxSatConfig {
        &self.config
    }

    /// Parse and solve a DIMACS WCNF / CNF string on GPU.
    pub fn solve_wcnf(&self, dimacs_wcnf: &str) -> Result<GpuMaxSatResult> {
        self.config.validate()?;
        let instance = WcnfInstance::from_dimacs_wcnf(dimacs_wcnf)?;
        self.solve(&instance)
    }

    /// Solve a structured [`WcnfInstance`] on GPU using anytime model-guided binary search.
    pub fn solve(&self, instance: &WcnfInstance) -> Result<GpuMaxSatResult> {
        self.config.validate()?;
        let mut oracle = GpuCdclSatOracle::new(Arc::clone(&self.provider), self.config.cdcl);
        solve_wcnf_with_oracle(instance, &self.config, &mut oracle)
    }
}

// =============================================================================
// Normalization + Weight-Grouped 1-Sided Monotone Binary Adder PB->CNF Encoder
// =============================================================================

#[derive(Debug, Clone)]
struct NormalizedSoftClause {
    literals: Vec<Literal>,
    reduced_weight: u64,
}

#[derive(Debug, Clone)]
struct NormalizedWcnf {
    num_vars: u32,
    hard_unsat: bool,
    hard_clauses: Vec<Clause>,
    soft_clauses: Vec<NormalizedSoftClause>,
    base_cost: u64,
    weight_gcd: u64,
    max_reduced_cost: u64,
}

impl NormalizedWcnf {
    fn from_instance(instance: &WcnfInstance) -> Result<Self> {
        let mut hard_unsat = false;
        let mut hard_set: BTreeSet<Vec<Literal>> = BTreeSet::new();

        for clause in &instance.hard_clauses {
            match canonicalize_clause_literals(&clause.literals) {
                CanonicalClause::Tautology => {}
                CanonicalClause::Empty => {
                    hard_unsat = true;
                }
                CanonicalClause::NonEmpty(lits) => {
                    hard_set.insert(lits);
                }
            }
        }

        let hard_clauses: Vec<Clause> = hard_set.into_iter().map(Clause::new).collect();

        let mut base_cost = 0u64;
        let mut soft_map: BTreeMap<Vec<Literal>, u64> = BTreeMap::new();
        for soft in &instance.soft_clauses {
            if soft.weight == 0 {
                return Err(XlogError::Parse(
                    "soft clause weight must be > 0".to_string(),
                ));
            }
            match canonicalize_clause_literals(&soft.literals) {
                CanonicalClause::Tautology => {}
                CanonicalClause::Empty => {
                    base_cost = base_cost.checked_add(soft.weight).ok_or_else(|| {
                        XlogError::CapacityExceeded {
                            context: "WCNF irreducible base cost overflowed u64".to_string(),
                            required: u64::MAX,
                            limit: u64::MAX,
                            unit: "weight".to_string(),
                        }
                    })?;
                }
                CanonicalClause::NonEmpty(lits) => {
                    let entry = soft_map.entry(lits).or_insert(0);
                    *entry = entry.checked_add(soft.weight).ok_or_else(|| {
                        XlogError::CapacityExceeded {
                            context: "merged duplicate soft-clause weight overflowed u64"
                                .to_string(),
                            required: u64::MAX,
                            limit: u64::MAX,
                            unit: "weight".to_string(),
                        }
                    })?;
                }
            }
        }

        let mut total_soft_weight = 0u64;
        let mut weight_gcd = 0u64;
        for &w in soft_map.values() {
            total_soft_weight =
                total_soft_weight
                    .checked_add(w)
                    .ok_or_else(|| XlogError::CapacityExceeded {
                        context: "sum of WCNF soft clause weights overflowed u64".to_string(),
                        required: u64::MAX,
                        limit: u64::MAX,
                        unit: "weight".to_string(),
                    })?;
            weight_gcd = gcd_u64(weight_gcd, w);
        }
        base_cost
            .checked_add(total_soft_weight)
            .ok_or_else(|| XlogError::CapacityExceeded {
                context: "total WCNF cost (base + soft) overflowed u64".to_string(),
                required: u64::MAX,
                limit: u64::MAX,
                unit: "weight".to_string(),
            })?;

        let weight_gcd = if weight_gcd == 0 { 1 } else { weight_gcd };
        let soft_clauses: Vec<NormalizedSoftClause> = soft_map
            .into_iter()
            .map(|(literals, weight)| NormalizedSoftClause {
                literals,
                reduced_weight: weight / weight_gcd,
            })
            .collect();

        Ok(Self {
            num_vars: instance.num_vars,
            hard_unsat,
            hard_clauses,
            soft_clauses,
            base_cost,
            weight_gcd,
            max_reduced_cost: total_soft_weight / weight_gcd,
        })
    }
}

#[derive(Debug, Clone)]
struct SoftIndicator {
    indicator: Literal,
    reduced_weight: u64,
}

/// Reusable weight-grouped, exact bidirectional binary-adder network encoding
/// `sum_i reduced_weight_i * indicator_i <= K` with zero auxiliary variables per `K`.
///
/// Because every relaxation variable (`b_i <=> !C_i`) and every full/half adder
/// output (`s = a ^ b (^ c)`, `cout = maj(a, b, c)`) is bidirectionally constrained,
/// every auxiliary variable is uniquely determined by unit propagation once the
/// original problem variables `0..num_vars` are assigned, allowing GPU CDCL to
/// restrict branching strictly to `1..=num_vars`.
#[derive(Debug, Clone)]
struct PbUpperBoundNetwork {
    total_vars: u32,
    base_clauses: Vec<Clause>,
    indicators: Vec<SoftIndicator>,
    out_bits: Vec<Option<Literal>>,
}

impl PbUpperBoundNetwork {
    fn build(normalized: &NormalizedWcnf) -> Result<Self> {
        let mut next_var = normalized.num_vars;
        let mut base_clauses = normalized.hard_clauses.clone();
        let mut indicators = Vec::with_capacity(normalized.soft_clauses.len());
        let mut weight_groups: BTreeMap<u64, Vec<Literal>> = BTreeMap::new();

        for soft in &normalized.soft_clauses {
            let indicator = if soft.literals.len() == 1 {
                // Unit soft clause `[l]` is falsified iff `!l`: zero extra var/clause.
                soft.literals[0].negate()
            } else {
                let relax_var = alloc_aux_var(&mut next_var)?;
                let relax_lit = Literal::positive(relax_var);
                // Exact bidirectional relaxation: `relax_lit <=> every lit in soft is false`.
                let mut relaxed = Vec::with_capacity(soft.literals.len() + 1);
                relaxed.extend_from_slice(&soft.literals);
                relaxed.push(relax_lit);
                base_clauses.push(Clause::new(relaxed));
                let neg_relax = relax_lit.negate();
                for &lit in &soft.literals {
                    base_clauses.push(Clause::new(vec![lit.negate(), neg_relax]));
                }
                relax_lit
            };
            indicators.push(SoftIndicator {
                indicator,
                reduced_weight: soft.reduced_weight,
            });
            weight_groups
                .entry(soft.reduced_weight)
                .or_default()
                .push(indicator);
        }

        // Step A: compress each distinct weight group into its binary cardinality counter.
        // Step B: accumulate weighted group counters into global power-of-two bit buckets.
        let mut global_buckets: Vec<VecDeque<Literal>> = Vec::new();
        for (reduced_weight, group_lits) in weight_groups {
            let mut group_buckets = vec![VecDeque::from(group_lits)];
            let group_bits =
                compress_bit_buckets(&mut group_buckets, &mut next_var, &mut base_clauses)?;
            for bit_pos in 0..64usize {
                if ((reduced_weight >> bit_pos) & 1) == 0 {
                    continue;
                }
                for (q, bit_opt) in group_bits.iter().enumerate() {
                    if let Some(lit) = *bit_opt {
                        let dst = bit_pos + q;
                        if global_buckets.len() <= dst {
                            global_buckets.resize_with(dst + 1, VecDeque::new);
                        }
                        global_buckets[dst].push_back(lit);
                    }
                }
            }
        }

        let out_bits = compress_bit_buckets(&mut global_buckets, &mut next_var, &mut base_clauses)?;

        Ok(Self {
            total_vars: next_var,
            base_clauses,
            indicators,
            out_bits,
        })
    }

    fn max_clauses(&self) -> usize {
        self.base_clauses.len() + self.indicators.len() + self.out_bits.len()
    }

    /// Build the SAT instance enforcing `hard_clauses ∧ sum(w'_i * b_i) <= bound`.
    fn build_bounded_instance(&self, bound: u64) -> SolveInstance {
        let mut clauses = Vec::with_capacity(self.max_clauses());
        clauses.extend(self.base_clauses.iter().cloned());

        // Sound soft-clause hardening: any soft clause whose reduced weight strictly
        // exceeds `bound` cannot be violated in any feasible solution with cost <= bound.
        for item in &self.indicators {
            if item.reduced_weight > bound {
                clauses.push(Clause::new(vec![item.indicator.negate()]));
            }
        }

        // Zero-auxiliary-variable lexicographic comparator `out_bits <= bound`.
        let mut high_prefix: Vec<Literal> = Vec::new();
        for k in (0..self.out_bits.len()).rev() {
            let bound_bit = k < 64 && ((bound >> k) & 1) == 1;
            if bound_bit {
                match self.out_bits[k] {
                    Some(lit) => high_prefix.push(lit.negate()),
                    // Structural 0 at a 1-bit of `bound` guarantees `out < bound`
                    // whenever all higher bits match `bound`, regardless of lower bits.
                    None => break,
                }
            } else if let Some(lit) = self.out_bits[k] {
                let mut clause = Vec::with_capacity(high_prefix.len() + 1);
                clause.extend_from_slice(&high_prefix);
                clause.push(lit.negate());
                clauses.push(Clause::new(clause));
            }
        }

        SolveInstance::new(self.total_vars, clauses)
    }
}

fn alloc_aux_var(next_var: &mut u32) -> Result<u32> {
    if *next_var >= i32::MAX as u32 {
        return Err(XlogError::CapacityExceeded {
            context: "PB-to-CNF encoder exceeded DIMACS i32 variable limit".to_string(),
            required: u64::from(*next_var).saturating_add(1),
            limit: i32::MAX as u64,
            unit: "variables".to_string(),
        });
    }
    let v = *next_var;
    *next_var += 1;
    Ok(v)
}

/// Compress power-of-two literal buckets using a FIFO Wallace tree of exact
/// bidirectional full adders (14 clauses) and half adders (7 clauses) so every
/// sum and carry bit is uniquely determined by unit propagation from its inputs.
fn compress_bit_buckets(
    buckets: &mut Vec<VecDeque<Literal>>,
    next_var: &mut u32,
    clauses: &mut Vec<Clause>,
) -> Result<Vec<Option<Literal>>> {
    let mut col = 0usize;
    while col < buckets.len() {
        while buckets[col].len() >= 2 {
            if buckets.len() <= col + 1 {
                buckets.push(VecDeque::new());
            }
            if buckets[col].len() >= 3 {
                let a = buckets[col].pop_front().expect("len >= 3");
                let b = buckets[col].pop_front().expect("len >= 2");
                let c = buckets[col].pop_front().expect("len >= 1");
                let s = Literal::positive(alloc_aux_var(next_var)?);
                let cout = Literal::positive(alloc_aux_var(next_var)?);
                emit_bidirectional_full_adder(a, b, c, s, cout, clauses);
                buckets[col].push_back(s);
                buckets[col + 1].push_back(cout);
            } else {
                let a = buckets[col].pop_front().expect("len == 2");
                let b = buckets[col].pop_front().expect("len == 1");
                let s = Literal::positive(alloc_aux_var(next_var)?);
                let cout = Literal::positive(alloc_aux_var(next_var)?);
                emit_bidirectional_half_adder(a, b, s, cout, clauses);
                buckets[col].push_back(s);
                buckets[col + 1].push_back(cout);
            }
        }
        col += 1;
    }

    let mut out = Vec::with_capacity(buckets.len());
    for bucket in buckets.iter_mut() {
        out.push(bucket.pop_front());
    }
    while out.last().is_some_and(Option::is_none) {
        out.pop();
    }
    Ok(out)
}

#[inline]
fn emit_bidirectional_full_adder(
    a: Literal,
    b: Literal,
    c: Literal,
    s: Literal,
    cout: Literal,
    clauses: &mut Vec<Clause>,
) {
    let na = a.negate();
    let nb = b.negate();
    let nc = c.negate();
    let ns = s.negate();
    let ncout = cout.negate();
    // Exact sum: s <=> a ^ b ^ c (8 clauses).
    clauses.push(Clause::new(vec![a, b, c, ns]));
    clauses.push(Clause::new(vec![a, b, nc, s]));
    clauses.push(Clause::new(vec![a, nb, c, s]));
    clauses.push(Clause::new(vec![a, nb, nc, ns]));
    clauses.push(Clause::new(vec![na, b, c, s]));
    clauses.push(Clause::new(vec![na, b, nc, ns]));
    clauses.push(Clause::new(vec![na, nb, c, ns]));
    clauses.push(Clause::new(vec![na, nb, nc, s]));
    // Exact carry: cout <=> majority(a, b, c) (6 clauses).
    clauses.push(Clause::new(vec![na, nb, cout]));
    clauses.push(Clause::new(vec![na, nc, cout]));
    clauses.push(Clause::new(vec![nb, nc, cout]));
    clauses.push(Clause::new(vec![a, b, ncout]));
    clauses.push(Clause::new(vec![a, c, ncout]));
    clauses.push(Clause::new(vec![b, c, ncout]));
}

#[inline]
fn emit_bidirectional_half_adder(
    a: Literal,
    b: Literal,
    s: Literal,
    cout: Literal,
    clauses: &mut Vec<Clause>,
) {
    let na = a.negate();
    let nb = b.negate();
    let ns = s.negate();
    let ncout = cout.negate();
    // Exact sum: s <=> a ^ b (4 clauses).
    clauses.push(Clause::new(vec![a, b, ns]));
    clauses.push(Clause::new(vec![a, nb, s]));
    clauses.push(Clause::new(vec![na, b, s]));
    clauses.push(Clause::new(vec![na, nb, ns]));
    // Exact carry: cout <=> a & b (3 clauses).
    clauses.push(Clause::new(vec![na, nb, cout]));
    clauses.push(Clause::new(vec![a, ncout]));
    clauses.push(Clause::new(vec![b, ncout]));
}

// =============================================================================
// Anytime Model-Guided Binary Search Engine (Generic over SatOracle)
// =============================================================================

trait SatOracle {
    fn prepare_workspace(&mut self, max_vars: u32, max_clauses: u32) -> Result<()>;
    fn solve(
        &mut self,
        instance: &SolveInstance,
        decision_var_limit: u32,
        max_conflicts: u32,
    ) -> Result<GpuCdclOutcome>;
}

struct GpuCdclSatOracle {
    provider: Arc<CudaKernelProvider>,
    solver: GpuCdclSolver,
    workspace: Option<GpuCdclWorkspace>,
}

impl GpuCdclSatOracle {
    fn new(provider: Arc<CudaKernelProvider>, cdcl_config: GpuCdclConfig) -> Self {
        let solver = GpuCdclSolver::new(Arc::clone(&provider), cdcl_config);
        Self {
            provider,
            solver,
            workspace: None,
        }
    }
}

impl SatOracle for GpuCdclSatOracle {
    fn prepare_workspace(&mut self, max_vars: u32, max_clauses: u32) -> Result<()> {
        let var_cap = max_vars.max(1);
        let clause_cap = max_clauses.max(1);
        let needs_alloc = match &self.workspace {
            Some(ws) => {
                (var_cap as usize) > ws.var_cap
                    || (clause_cap as usize)
                        .saturating_add(self.solver.config().max_learned_clauses as usize)
                        > ws.clause_total_cap
            }
            None => true,
        };
        if needs_alloc {
            self.workspace = Some(self.solver.new_workspace(var_cap, clause_cap)?);
        }
        Ok(())
    }

    fn solve(
        &mut self,
        instance: &SolveInstance,
        decision_var_limit: u32,
        max_conflicts: u32,
    ) -> Result<GpuCdclOutcome> {
        let clause_cap =
            u32::try_from(instance.clauses.len()).map_err(|_| XlogError::CapacityExceeded {
                context: "MaxSAT CNF clause count exceeded u32".to_string(),
                required: instance.clauses.len() as u64,
                limit: u64::from(u32::MAX),
                unit: "clauses".to_string(),
            })?;
        self.prepare_workspace(instance.num_vars, clause_cap)?;
        let cnf = GpuCnf::from_host(instance, &self.provider)?;
        let ws = self
            .workspace
            .as_mut()
            .expect("workspace prepared immediately above");
        self.solver.solve_cnf_ws(
            ws,
            &cnf,
            instance.num_vars,
            decision_var_limit,
            max_conflicts,
        )
    }
}

fn elapsed_ms_since(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn timeout_reached(started: Instant, timeout_ms: Option<u64>) -> bool {
    timeout_ms.is_some_and(|limit| started.elapsed() >= Duration::from_millis(limit))
}

fn remaining_conflict_budget(max_conflicts: u32, used_conflicts: u64) -> Option<u32> {
    if max_conflicts == 0 {
        return Some(0);
    }
    let limit = u64::from(max_conflicts);
    if used_conflicts >= limit {
        None
    } else {
        Some((limit - used_conflicts) as u32)
    }
}

fn greedy_unconstrained_assignment(normalized: &NormalizedWcnf) -> Vec<bool> {
    let n = normalized.num_vars as usize;
    let mut pos_w = vec![0u128; n];
    let mut neg_w = vec![0u128; n];
    for soft in &normalized.soft_clauses {
        if soft.literals.len() == 1 {
            let lit = soft.literals[0];
            let v = lit.var as usize;
            if v < n {
                if lit.negated {
                    neg_w[v] = neg_w[v].saturating_add(u128::from(soft.reduced_weight));
                } else {
                    pos_w[v] = pos_w[v].saturating_add(u128::from(soft.reduced_weight));
                }
            }
        }
    }
    (0..n).map(|v| pos_w[v] > neg_w[v]).collect()
}

fn solve_wcnf_with_oracle<O: SatOracle>(
    instance: &WcnfInstance,
    config: &GpuMaxSatConfig,
    oracle: &mut O,
) -> Result<GpuMaxSatResult> {
    let started = Instant::now();
    let normalized = NormalizedWcnf::from_instance(instance)?;

    if normalized.hard_unsat {
        return Ok(GpuMaxSatResult {
            status: MaxSatStatus::Unsat,
            cost: None,
            lower_bound: None,
            upper_bound: None,
            num_vars: instance.num_vars,
            assignment: None,
            conflicts: 0,
            sat_calls: 0,
            elapsed_ms: elapsed_ms_since(started),
        });
    }

    if instance.num_vars == 0 {
        return Ok(GpuMaxSatResult {
            status: MaxSatStatus::Optimal,
            cost: Some(normalized.base_cost),
            lower_bound: Some(normalized.base_cost),
            upper_bound: Some(normalized.base_cost),
            num_vars: 0,
            assignment: Some(Vec::new()),
            conflicts: 0,
            sat_calls: 0,
            elapsed_ms: elapsed_ms_since(started),
        });
    }

    let mut total_conflicts = 0u64;
    let mut sat_calls = 0u32;

    // Step 0: obtain an initial hard-feasible incumbent (or prove UNSAT) before
    // constructing any PB adder network.
    let mut best_assignment: Vec<bool> = if normalized.hard_clauses.is_empty() {
        greedy_unconstrained_assignment(&normalized)
    } else {
        if timeout_reached(started, config.timeout_ms) {
            return Ok(GpuMaxSatResult {
                status: MaxSatStatus::Unknown,
                cost: None,
                lower_bound: Some(normalized.base_cost),
                upper_bound: None,
                num_vars: instance.num_vars,
                assignment: None,
                conflicts: 0,
                sat_calls: 0,
                elapsed_ms: elapsed_ms_since(started),
            });
        }
        let hard_instance = SolveInstance::new(instance.num_vars, normalized.hard_clauses.clone());
        let step_budget = match remaining_conflict_budget(config.max_conflicts, total_conflicts) {
            Some(b) => b,
            None => {
                return Ok(GpuMaxSatResult {
                    status: MaxSatStatus::Unknown,
                    cost: None,
                    lower_bound: Some(normalized.base_cost),
                    upper_bound: None,
                    num_vars: instance.num_vars,
                    assignment: None,
                    conflicts: 0,
                    sat_calls: 0,
                    elapsed_ms: elapsed_ms_since(started),
                });
            }
        };
        sat_calls = sat_calls.saturating_add(1);
        match oracle.solve(&hard_instance, instance.num_vars, step_budget)? {
            GpuCdclOutcome::Unsat { learned_clauses } => {
                total_conflicts = total_conflicts.saturating_add(u64::from(learned_clauses));
                return Ok(GpuMaxSatResult {
                    status: MaxSatStatus::Unsat,
                    cost: None,
                    lower_bound: None,
                    upper_bound: None,
                    num_vars: instance.num_vars,
                    assignment: None,
                    conflicts: total_conflicts,
                    sat_calls,
                    elapsed_ms: elapsed_ms_since(started),
                });
            }
            GpuCdclOutcome::BudgetExhausted { learned_clauses } => {
                total_conflicts = total_conflicts.saturating_add(u64::from(learned_clauses));
                return Ok(GpuMaxSatResult {
                    status: MaxSatStatus::Unknown,
                    cost: None,
                    lower_bound: Some(normalized.base_cost),
                    upper_bound: None,
                    num_vars: instance.num_vars,
                    assignment: None,
                    conflicts: total_conflicts,
                    sat_calls,
                    elapsed_ms: elapsed_ms_since(started),
                });
            }
            GpuCdclOutcome::Sat {
                assignment,
                learned_clauses,
            } => {
                total_conflicts = total_conflicts.saturating_add(u64::from(learned_clauses));
                assignment
            }
        }
    };

    let mut upper_bound = instance
        .evaluate_assignment(&best_assignment)
        .ok_or_else(|| {
            XlogError::Kernel(
                "GPU CDCL returned an assignment that failed hard-clause verification".to_string(),
            )
        })?;
    let mut lower_bound = normalized.base_cost;

    if upper_bound == lower_bound || normalized.soft_clauses.is_empty() {
        return Ok(GpuMaxSatResult {
            status: MaxSatStatus::Optimal,
            cost: Some(upper_bound),
            lower_bound: Some(upper_bound),
            upper_bound: Some(upper_bound),
            num_vars: instance.num_vars,
            assignment: Some(best_assignment),
            conflicts: total_conflicts,
            sat_calls,
            elapsed_ms: elapsed_ms_since(started),
        });
    }

    // Step 1: build the reusable weight-grouped PB adder network once and tighten
    // `[lb_reduced, ub_reduced]` via deterministic binary search.
    let network = PbUpperBoundNetwork::build(&normalized)?;
    let max_clauses_u32 =
        u32::try_from(network.max_clauses()).map_err(|_| XlogError::CapacityExceeded {
            context: "MaxSAT PB-encoded CNF clause count exceeded u32".to_string(),
            required: network.max_clauses() as u64,
            limit: u64::from(u32::MAX),
            unit: "clauses".to_string(),
        })?;
    oracle.prepare_workspace(network.total_vars, max_clauses_u32)?;

    let mut lb_reduced = 0u64;
    let mut ub_reduced = (upper_bound - normalized.base_cost) / normalized.weight_gcd;
    debug_assert!(ub_reduced <= normalized.max_reduced_cost);

    while lb_reduced < ub_reduced {
        if timeout_reached(started, config.timeout_ms) {
            return Ok(GpuMaxSatResult {
                status: MaxSatStatus::Feasible,
                cost: Some(upper_bound),
                lower_bound: Some(lower_bound),
                upper_bound: Some(upper_bound),
                num_vars: instance.num_vars,
                assignment: Some(best_assignment),
                conflicts: total_conflicts,
                sat_calls,
                elapsed_ms: elapsed_ms_since(started),
            });
        }
        let Some(step_budget) = remaining_conflict_budget(config.max_conflicts, total_conflicts)
        else {
            return Ok(GpuMaxSatResult {
                status: MaxSatStatus::Feasible,
                cost: Some(upper_bound),
                lower_bound: Some(lower_bound),
                upper_bound: Some(upper_bound),
                num_vars: instance.num_vars,
                assignment: Some(best_assignment),
                conflicts: total_conflicts,
                sat_calls,
                elapsed_ms: elapsed_ms_since(started),
            });
        };

        let mid_reduced = lb_reduced + (ub_reduced - lb_reduced) / 2;
        let bounded = network.build_bounded_instance(mid_reduced);
        sat_calls = sat_calls.saturating_add(1);

        let outcome = match oracle.solve(&bounded, instance.num_vars, step_budget) {
            Ok(outcome) => outcome,
            Err(XlogError::CapacityExceeded { .. }) => {
                // Solver learned/proof arena saturated while tightening; preserve our
                // certified feasible incumbent and proven lower bound fail-closed.
                return Ok(GpuMaxSatResult {
                    status: MaxSatStatus::Feasible,
                    cost: Some(upper_bound),
                    lower_bound: Some(lower_bound),
                    upper_bound: Some(upper_bound),
                    num_vars: instance.num_vars,
                    assignment: Some(best_assignment),
                    conflicts: total_conflicts,
                    sat_calls,
                    elapsed_ms: elapsed_ms_since(started),
                });
            }
            Err(err) => return Err(err),
        };

        match outcome {
            GpuCdclOutcome::Sat {
                assignment,
                learned_clauses,
            } => {
                total_conflicts = total_conflicts.saturating_add(u64::from(learned_clauses));
                let problem_assignment = assignment[..instance.num_vars as usize].to_vec();
                let actual_cost = instance
                    .evaluate_assignment(&problem_assignment)
                    .ok_or_else(|| {
                        XlogError::Kernel(
                            "MaxSAT bound probe returned an assignment violating hard clauses"
                                .to_string(),
                        )
                    })?;
                let expected_max_cost = normalized
                    .base_cost
                    .saturating_add(mid_reduced.saturating_mul(normalized.weight_gcd));
                if actual_cost > expected_max_cost {
                    return Err(XlogError::Kernel(format!(
                        "MaxSAT PB bound soundness violation: assignment cost {actual_cost} > bound {expected_max_cost}"
                    )));
                }
                if actual_cost < upper_bound {
                    upper_bound = actual_cost;
                    best_assignment = problem_assignment;
                }
                ub_reduced = (upper_bound - normalized.base_cost) / normalized.weight_gcd;
            }
            GpuCdclOutcome::Unsat { learned_clauses } => {
                total_conflicts = total_conflicts.saturating_add(u64::from(learned_clauses));
                lb_reduced = mid_reduced.saturating_add(1);
                lower_bound = normalized
                    .base_cost
                    .saturating_add(lb_reduced.saturating_mul(normalized.weight_gcd));
            }
            GpuCdclOutcome::BudgetExhausted { learned_clauses } => {
                total_conflicts = total_conflicts.saturating_add(u64::from(learned_clauses));
                return Ok(GpuMaxSatResult {
                    status: MaxSatStatus::Feasible,
                    cost: Some(upper_bound),
                    lower_bound: Some(lower_bound),
                    upper_bound: Some(upper_bound),
                    num_vars: instance.num_vars,
                    assignment: Some(best_assignment),
                    conflicts: total_conflicts,
                    sat_calls,
                    elapsed_ms: elapsed_ms_since(started),
                });
            }
        }
    }

    Ok(GpuMaxSatResult {
        status: MaxSatStatus::Optimal,
        cost: Some(upper_bound),
        lower_bound: Some(upper_bound),
        upper_bound: Some(upper_bound),
        num_vars: instance.num_vars,
        assignment: Some(best_assignment),
        conflicts: total_conflicts,
        sat_calls,
        elapsed_ms: elapsed_ms_since(started),
    })
}

// =============================================================================
// Internal Parsing & Canonicalization Helpers
// =============================================================================

enum CanonicalClause {
    Tautology,
    Empty,
    NonEmpty(Vec<Literal>),
}

fn canonicalize_clause_literals(lits: &[Literal]) -> CanonicalClause {
    if lits.is_empty() {
        return CanonicalClause::Empty;
    }
    let mut sorted = lits.to_vec();
    sorted.sort_unstable_by_key(|lit| (lit.var, lit.negated));
    sorted.dedup();
    for pair in sorted.windows(2) {
        if pair[0].var == pair[1].var && pair[0].negated != pair[1].negated {
            return CanonicalClause::Tautology;
        }
    }
    CanonicalClause::NonEmpty(sorted)
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn parse_u32_header(token: &str, line_no: usize, field: &str) -> Result<u32> {
    token.parse::<u32>().map_err(|_| {
        XlogError::Parse(format!(
            "line {line_no}: invalid DIMACS header {field} `{token}`"
        ))
    })
}

fn parse_u64_header(token: &str, line_no: usize, field: &str) -> Result<u64> {
    token.parse::<u64>().map_err(|_| {
        XlogError::Parse(format!(
            "line {line_no}: invalid DIMACS header {field} `{token}`"
        ))
    })
}

fn dimacs_int_to_literal(
    dimacs: i32,
    declared_vars: Option<u32>,
    max_var: &mut u32,
) -> std::result::Result<Literal, String> {
    if dimacs == 0 {
        return Err("literal cannot be 0".to_string());
    }
    if dimacs == i32::MIN {
        return Err("literal i32::MIN overflows DIMACS variable range".to_string());
    }
    let var_1based = dimacs.unsigned_abs();
    if let Some(limit) = declared_vars {
        if var_1based > limit {
            return Err(format!(
                "variable {var_1based} exceeds declared num_vars {limit}"
            ));
        }
    }
    if var_1based > *max_var {
        *max_var = var_1based;
    }
    Ok(Literal::new(var_1based - 1, dimacs < 0))
}

fn parse_dimacs_int_clause(
    raw_lits: &[i32],
    declared_vars: Option<u32>,
    max_var: &mut u32,
) -> std::result::Result<Vec<Literal>, String> {
    let mut out = Vec::with_capacity(raw_lits.len());
    for &dimacs in raw_lits {
        out.push(dimacs_int_to_literal(dimacs, declared_vars, max_var)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact pure-CPU DPLL SAT oracle used exclusively in unit tests to verify
    /// the PB-to-CNF encoder and anytime MaxSAT binary-search state machine.
    struct TestDpllOracle {
        conflict_limit_override: Option<u32>,
        fail_after_calls: Option<u32>,
        calls: u32,
    }

    impl TestDpllOracle {
        fn exact() -> Self {
            Self {
                conflict_limit_override: None,
                fail_after_calls: None,
                calls: 0,
            }
        }

        fn with_budget_after_calls(calls: u32) -> Self {
            Self {
                conflict_limit_override: None,
                fail_after_calls: Some(calls),
                calls: 0,
            }
        }

        fn dpll(
            clauses: &[Vec<Literal>],
            assign: &mut [Option<bool>],
            decision_limit: usize,
            conflicts: &mut u32,
            max_conflicts: u32,
        ) -> Option<bool> {
            // Unit propagation loop.
            let mut trail: Vec<usize> = Vec::new();
            loop {
                let mut propagated = false;
                for clause in clauses {
                    let mut sat = false;
                    let mut unassigned_lit = None;
                    let mut unassigned_count = 0usize;
                    for &lit in clause {
                        match assign[lit.var as usize] {
                            Some(val) => {
                                if val != lit.negated {
                                    sat = true;
                                    break;
                                }
                            }
                            None => {
                                unassigned_count += 1;
                                unassigned_lit = Some(lit);
                            }
                        }
                    }
                    if sat {
                        continue;
                    }
                    if unassigned_count == 0 {
                        *conflicts = conflicts.saturating_add(1);
                        for v in trail {
                            assign[v] = None;
                        }
                        if max_conflicts > 0 && *conflicts >= max_conflicts {
                            return None;
                        }
                        return Some(false);
                    }
                    if unassigned_count == 1 {
                        let lit = unassigned_lit.expect("count == 1");
                        assign[lit.var as usize] = Some(!lit.negated);
                        trail.push(lit.var as usize);
                        propagated = true;
                    }
                }
                if !propagated {
                    break;
                }
            }

            // Restrict decisions strictly to `0..decision_limit`, matching `sat_cdcl_solve`'s
            // `decision_base_limit` contract: every auxiliary variable >= decision_limit must
            // already have been forced by unit propagation!
            let Some(next_var) = assign[..decision_limit].iter().position(Option::is_none) else {
                assert!(
                    assign.iter().all(Option::is_some),
                    "decision_base_limit invariant violated: auxiliary variable remained unassigned after deciding all problem variables"
                );
                return Some(true);
            };

            for val in [false, true] {
                assign[next_var] = Some(val);
                match Self::dpll(clauses, assign, decision_limit, conflicts, max_conflicts) {
                    Some(true) => return Some(true),
                    Some(false) => {}
                    None => {
                        assign[next_var] = None;
                        for v in trail {
                            assign[v] = None;
                        }
                        return None;
                    }
                }
            }
            assign[next_var] = None;
            for v in trail {
                assign[v] = None;
            }
            Some(false)
        }
    }

    impl SatOracle for TestDpllOracle {
        fn prepare_workspace(&mut self, _max_vars: u32, _max_clauses: u32) -> Result<()> {
            Ok(())
        }

        fn solve(
            &mut self,
            instance: &SolveInstance,
            decision_var_limit: u32,
            max_conflicts: u32,
        ) -> Result<GpuCdclOutcome> {
            self.calls += 1;
            if let Some(cap) = self.fail_after_calls {
                if self.calls > cap {
                    return Ok(GpuCdclOutcome::BudgetExhausted { learned_clauses: 1 });
                }
            }
            let effective_cap = self.conflict_limit_override.unwrap_or(max_conflicts);
            let clauses: Vec<Vec<Literal>> = instance
                .clauses
                .iter()
                .map(|c| c.literals.clone())
                .collect();
            let mut assign = vec![None; instance.num_vars as usize];
            let mut conflicts = 0u32;
            let decision_limit = (decision_var_limit.min(instance.num_vars)) as usize;
            match Self::dpll(
                &clauses,
                &mut assign,
                decision_limit,
                &mut conflicts,
                effective_cap,
            ) {
                Some(true) => Ok(GpuCdclOutcome::Sat {
                    assignment: assign.into_iter().map(|v| v.unwrap_or(false)).collect(),
                    learned_clauses: conflicts,
                }),
                Some(false) => Ok(GpuCdclOutcome::Unsat {
                    learned_clauses: conflicts,
                }),
                None => Ok(GpuCdclOutcome::BudgetExhausted {
                    learned_clauses: conflicts,
                }),
            }
        }
    }

    fn brute_force_optimum(instance: &WcnfInstance) -> Option<u64> {
        assert!(instance.num_vars <= 14);
        let mut best: Option<u64> = None;
        let total = 1usize << instance.num_vars;
        let mut assign = vec![false; instance.num_vars as usize];
        for mask in 0..total {
            for (v, slot) in assign.iter_mut().enumerate() {
                *slot = ((mask >> v) & 1) == 1;
            }
            if let Some(cost) = instance.evaluate_assignment(&assign) {
                best = Some(best.map_or(cost, |b| b.min(cost)));
            }
        }
        best
    }

    #[test]
    fn parse_legacy_modern_and_cnf_dimacs_formats() {
        let legacy = "\
c legacy weighted partial MaxSAT
p wcnf 3 5 100
100 1 2 0
100 -1 -2 0
15 1 0
40 2 0
25 -3 0
";
        let inst = WcnfInstance::from_dimacs_wcnf(legacy).expect("parse legacy WCNF");
        assert_eq!(inst.num_vars, 3);
        assert_eq!(inst.hard_clauses.len(), 2);
        assert_eq!(inst.soft_clauses.len(), 3);
        assert_eq!(inst.soft_clauses[0].weight, 15);
        assert_eq!(inst.soft_clauses[1].weight, 40);
        assert_eq!(inst.soft_clauses[2].weight, 25);

        let modern = "\
c MSE-2022+ headerless format with multiline clause
h 1 2
  0
h -1 -2 0
15 1 0
40 2 0
25 -3 0
";
        let inst_modern = WcnfInstance::from_dimacs_wcnf(modern).expect("parse modern WCNF");
        assert_eq!(inst_modern, inst);

        let cnf = "\
c plain CNF
p cnf 2 2
1 2 0
-1 2 0
";
        let inst_cnf = WcnfInstance::from_dimacs_wcnf(cnf).expect("parse plain CNF");
        assert_eq!(inst_cnf.num_vars, 2);
        assert_eq!(inst_cnf.hard_clauses.len(), 2);
        assert!(inst_cnf.soft_clauses.is_empty());
    }

    #[test]
    fn parse_wcnf_rejects_malformed_inputs() {
        assert!(WcnfInstance::from_dimacs_wcnf("p wcnf 2 1 10\n0 1 0\n").is_err());
        assert!(WcnfInstance::from_dimacs_wcnf("p wcnf 2 1 10\n5 3 0\n").is_err());
        assert!(WcnfInstance::from_dimacs_wcnf("h 1 2\n").is_err());
        assert!(WcnfInstance::from_dimacs_clauses(Some(2), vec![vec![0]], vec![]).is_err());
        assert!(WcnfInstance::from_dimacs_clauses(Some(2), vec![], vec![(0, vec![1])]).is_err());
    }

    #[test]
    fn pb_upper_bound_network_is_sound_and_complete_exhaustively() {
        // 5 variables, distinct weights 1..500, mix of unit, 2-lit, 3-lit, duplicate softs.
        let instance = WcnfInstance::from_dimacs_clauses(
            Some(5),
            vec![vec![1, 2, 3]],
            vec![
                (17, vec![1]),
                (17, vec![-2]),
                (34, vec![2, 3]),
                (51, vec![-1, -3, 4]),
                (17, vec![1]), // duplicate merges to 34
                (85, vec![-4, -5]),
                (170, vec![5]),
            ],
        )
        .expect("construct instance");

        let norm = NormalizedWcnf::from_instance(&instance).expect("normalize");
        assert_eq!(norm.weight_gcd, 17);
        let net = PbUpperBoundNetwork::build(&norm).expect("build network");

        let mut oracle = TestDpllOracle::exact();
        let exact_opt = brute_force_optimum(&instance).expect("feasible");
        let exact_opt_reduced = (exact_opt - norm.base_cost) / norm.weight_gcd;

        // Every bound < exact_opt_reduced must be UNSAT; every bound >= exact_opt_reduced must be SAT
        // with verified cost <= bound * gcd.
        for bound in 0..=norm.max_reduced_cost {
            let sat_inst = net.build_bounded_instance(bound);
            match oracle
                .solve(&sat_inst, instance.num_vars, 0)
                .expect("dpll solve")
            {
                GpuCdclOutcome::Sat { assignment, .. } => {
                    assert!(
                        bound >= exact_opt_reduced,
                        "soundness violation: SAT at bound={bound} < exact_opt_reduced={exact_opt_reduced}"
                    );
                    let cost = instance
                        .evaluate_assignment(&assignment[..instance.num_vars as usize])
                        .expect("hard clauses satisfied");
                    assert!(
                        cost <= norm.base_cost + bound * norm.weight_gcd,
                        "cost {cost} exceeded bound {}",
                        norm.base_cost + bound * norm.weight_gcd
                    );
                }
                GpuCdclOutcome::Unsat { .. } => {
                    assert!(
                        bound < exact_opt_reduced,
                        "completeness violation: UNSAT at bound={bound} >= exact_opt_reduced={exact_opt_reduced}"
                    );
                }
                GpuCdclOutcome::BudgetExhausted { .. } => unreachable!(),
            }
        }
    }

    #[test]
    fn maxsat_search_matches_bruteforce_on_random_weighted_hubo_cluster_fixtures() {
        // Deterministic LCG generating 32 dense weighted partial MaxSAT instances
        // mimicking 30-50% hard (2..4-lit) + 50-70% soft (1..3-lit) with weights 1..1000.
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let mut feasible_tested = 0usize;
        let mut unsat_tested = 0usize;

        for trial in 0..32u32 {
            let num_vars = 5 + (trial % 4); // 5..8 vars
            let num_hard = 3 + ((next_u64() % 5) as usize);
            let num_soft = 8 + ((next_u64() % 12) as usize);

            let mut hard = Vec::with_capacity(num_hard);
            for _ in 0..num_hard {
                let len = 2 + ((next_u64() % 3) as usize);
                let mut lits = Vec::with_capacity(len);
                for _ in 0..len {
                    let v = 1 + ((next_u64() % u64::from(num_vars)) as i32);
                    let sign = if (next_u64() & 1) == 0 { 1 } else { -1 };
                    lits.push(v * sign);
                }
                hard.push(lits);
            }

            let mut soft = Vec::with_capacity(num_soft);
            for _ in 0..num_soft {
                let len = 1 + ((next_u64() % 3) as usize);
                let mut lits = Vec::with_capacity(len);
                for _ in 0..len {
                    let v = 1 + ((next_u64() % u64::from(num_vars)) as i32);
                    let sign = if (next_u64() & 1) == 0 { 1 } else { -1 };
                    lits.push(v * sign);
                }
                // Mix of repeated weight levels in 1..=1000.
                let weight = 1 + ((next_u64() % 16) * 63);
                soft.push((weight, lits));
            }

            // Include an empty soft clause on one trial to exercise base_cost.
            if trial == 3 {
                soft.push((77, vec![]));
            }

            let inst = WcnfInstance::from_dimacs_clauses(Some(num_vars), hard, soft)
                .expect("build random WCNF");
            let expected = brute_force_optimum(&inst);

            let mut oracle = TestDpllOracle::exact();
            let res = solve_wcnf_with_oracle(&inst, &GpuMaxSatConfig::default(), &mut oracle)
                .expect("solve random WCNF");

            match expected {
                None => {
                    unsat_tested += 1;
                    assert_eq!(res.status, MaxSatStatus::Unsat, "trial {trial}");
                    assert_eq!(res.cost, None);
                    assert_eq!(res.assignment, None);
                }
                Some(opt_cost) => {
                    feasible_tested += 1;
                    assert_eq!(res.status, MaxSatStatus::Optimal, "trial {trial}");
                    assert_eq!(res.cost, Some(opt_cost), "trial {trial}");
                    assert_eq!(res.lower_bound, Some(opt_cost), "trial {trial}");
                    assert_eq!(res.upper_bound, Some(opt_cost), "trial {trial}");
                    let model = res.assignment.as_ref().expect("assignment present");
                    assert_eq!(inst.evaluate_assignment(model), Some(opt_cost));
                }
            }
        }

        assert!(feasible_tested >= 20, "expected mostly feasible trials");
        let _ = unsat_tested;
    }

    #[test]
    fn maxsat_returns_certified_feasible_incumbent_on_budget_or_timeout() {
        let wcnf = "\
h 1 2 0
10 -1 0
20 -2 0
50 1 2 0
100 -1 -2 0
";
        let inst = WcnfInstance::from_dimacs_wcnf(wcnf).expect("parse WCNF");

        // Stop right after initial hard-feasible SAT call (call 1).
        let mut oracle = TestDpllOracle::with_budget_after_calls(1);
        let res = solve_wcnf_with_oracle(&inst, &GpuMaxSatConfig::default(), &mut oracle)
            .expect("solve with budget");
        assert!(
            matches!(res.status, MaxSatStatus::Feasible | MaxSatStatus::Optimal),
            "expected Feasible or Optimal incumbent, got {:?}",
            res.status
        );
        let model = res.assignment.as_ref().expect("incumbent present");
        let cost = inst
            .evaluate_assignment(model)
            .expect("incumbent satisfies hard clauses");
        assert_eq!(res.cost, Some(cost));
        assert_eq!(res.upper_bound, Some(cost));
        assert!(res.lower_bound.expect("lower bound") <= cost);

        // Immediate timeout (0 ms) with hard clauses -> Unknown before first SAT call.
        let mut oracle_to = TestDpllOracle::exact();
        let cfg = GpuMaxSatConfig::default().with_timeout_ms(Some(0));
        let res_to = solve_wcnf_with_oracle(&inst, &cfg, &mut oracle_to).expect("timeout solve");
        assert_eq!(res_to.status, MaxSatStatus::Unknown);
        assert_eq!(res_to.sat_calls, 0);
    }

    #[test]
    fn pb_encoder_scales_cleanly_to_2000_vars_20000_clauses() {
        // Synthetic dense 2,000-var / 20,000-clause WCNF (40% hard 2..6-lit, 60% soft 1..3-lit,
        // 48 distinct weights in 1..=1000) validating weight-grouped adder compactness on CPU.
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let num_vars = 2_000u32;
        let mut hard = Vec::with_capacity(8_000);
        for _ in 0..8_000 {
            let len = 2 + ((next_u64() % 5) as usize);
            let mut lits = Vec::with_capacity(len);
            for _ in 0..len {
                let v = 1 + ((next_u64() % u64::from(num_vars)) as i32);
                let sign = if (next_u64() & 1) == 0 { 1 } else { -1 };
                lits.push(v * sign);
            }
            hard.push(lits);
        }

        let mut soft = Vec::with_capacity(12_000);
        for _ in 0..12_000 {
            let len = 1 + ((next_u64() % 3) as usize);
            let mut lits = Vec::with_capacity(len);
            for _ in 0..len {
                let v = 1 + ((next_u64() % u64::from(num_vars)) as i32);
                let sign = if (next_u64() & 1) == 0 { 1 } else { -1 };
                lits.push(v * sign);
            }
            let weight = 1 + ((next_u64() % 48) * 20);
            soft.push((weight, lits));
        }

        let inst = WcnfInstance::from_dimacs_clauses(Some(num_vars), hard, soft)
            .expect("build 2k-var/20k-clause WCNF");
        let norm = NormalizedWcnf::from_instance(&inst).expect("normalize 20k WCNF");
        let net = PbUpperBoundNetwork::build(&norm).expect("encode 20k WCNF");

        // Weight-grouped bidirectional Wallace tree stays O(m) rather than O(m * log W):
        // ~12k soft -> <= 35k total vars (only 2k decision vars!) and <= 220k base clauses.
        assert!(
            net.total_vars < 40_000,
            "unexpectedly large variable count: {}",
            net.total_vars
        );
        assert!(
            net.base_clauses.len() < 230_000,
            "unexpectedly large clause count: {}",
            net.base_clauses.len()
        );
        assert!(
            net.out_bits.len() <= 26,
            "unexpected output bit-width: {}",
            net.out_bits.len()
        );
    }
}
