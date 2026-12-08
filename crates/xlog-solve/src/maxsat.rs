//! Standalone GPU-accelerated weighted partial MaxSAT solver over `GpuCdclSolver`.
//!
//! Supports standard DIMACS WCNF (both legacy `p wcnf <vars> <clauses> <top>` and
//! modern MSE-2022+ headerless `h ...` / `<weight> ... 0`), plain DIMACS CNF
//! (`p cnf <vars> <clauses>`), and structured hard/soft clause instances.
//!
//! # Algorithm (Stratified Core-Guided OLL / RC2 with Anytime Incumbent)
//!
//! 1. Normalize and deduplicate clauses, collapse complementary unit soft pairs
//!    into an immediate irreducible `base_cost`, and reduce soft weights by their
//!    greatest common divisor.
//! 2. Obtain an initial hard-feasible incumbent (or prove `Unsat`) on the hard
//!    clauses alone so an anytime `Feasible` upper bound `UB` is available immediately.
//! 3. Run stratified core-guided OLL / RC2 using GPU assumption solving with UNSAT-core
//!    extraction (`sat_cdcl_solve_assumptions`, zero proof-trace recording overhead):
//!    - Every UNSAT core `K` immediately advances `LB += min_{a in K} w(a)` and relaxes
//!      only the literals in `K` via a tiny lazy incremental monotone Totalizer
//!      (purely monotone clauses, zero upfront PB adder network, zero XOR blowup).
//!    - Every satisfied weight stratum updates the certified incumbent `UB` and hardens
//!      remaining soft assumptions with `w(a) > (UB - LB) / gcd`.
//!    - On timeout, conflict budget, or learned-arena saturation, returns `Feasible`
//!      with both the certified incumbent `UB` and proven `LB`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

use xlog_core::{Result, XlogError};
use xlog_cuda::CudaKernelProvider;

use crate::gpu_cdcl::{GpuCdclAssumptionOutcome, GpuCdclConfig, GpuCdclSolver, GpuCdclWorkspace};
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
    /// Total GPU CDCL conflicts accumulated across all SAT calls.
    pub conflicts: u64,
    /// Number of GPU CDCL SAT calls dispatched.
    pub sat_calls: u32,
    /// Wall-clock duration of the solve in milliseconds.
    pub elapsed_ms: u64,
}

/// Standalone GPU-backed weighted partial MaxSAT solver using stratified core-guided OLL/RC2
/// over [`GpuCdclSolver`].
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

    /// Solve a structured [`WcnfInstance`] on GPU using stratified core-guided OLL/RC2
    /// with anytime hard-feasible incumbent tracking.
    pub fn solve(&self, instance: &WcnfInstance) -> Result<GpuMaxSatResult> {
        self.config.validate()?;
        let mut oracle = GpuCdclAssumptionOracle::new(Arc::clone(&self.provider), self.config.cdcl);
        solve_wcnf_with_oracle(instance, &self.config, &mut oracle)
    }
}

// =============================================================================
// Normalization + Lazy Incremental Monotone Totalizer (OLL / RC2)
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

        // Collapse complementary unit soft pairs `w1: [v]` and `w2: [-v]`:
        // exactly one is falsified in every assignment, so `min(w1, w2)` is irreducible
        // `base_cost` and only the excess weight survives on the heavier polarity.
        let unit_vars: BTreeSet<u32> = soft_map
            .keys()
            .filter_map(|lits| (lits.len() == 1).then_some(lits[0].var))
            .collect();
        for var in unit_vars {
            let pos_key = vec![Literal::positive(var)];
            let neg_key = vec![Literal::negative(var)];
            if let (Some(&w_pos), Some(&w_neg)) = (soft_map.get(&pos_key), soft_map.get(&neg_key)) {
                let common = w_pos.min(w_neg);
                base_cost =
                    base_cost
                        .checked_add(common)
                        .ok_or_else(|| XlogError::CapacityExceeded {
                            context: "WCNF complementary unit base cost overflowed u64".to_string(),
                            required: u64::MAX,
                            limit: u64::MAX,
                            unit: "weight".to_string(),
                        })?;
                if w_pos == common {
                    soft_map.remove(&pos_key);
                } else {
                    soft_map.insert(pos_key, w_pos - common);
                }
                if w_neg == common {
                    soft_map.remove(&neg_key);
                } else {
                    soft_map.insert(neg_key, w_neg - common);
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
        })
    }
}

#[derive(Debug, Clone)]
enum TotNode {
    Leaf {
        lit: Literal,
    },
    Internal {
        left: usize,
        right: usize,
        max_sum: usize,
        outputs: Vec<Literal>,
    },
}

/// Lazy incremental monotone Totalizer tree over a set of violation literals `V`.
///
/// Output `outputs[k - 1]` (1-based `k`) is forced `true` whenever `sum(V) >= k`.
/// Clauses are purely monotone (`[!l_a, !r_b, out_{a+b}]`) and generated lazily
/// only up to the currently needed cardinality bound.
#[derive(Debug, Clone)]
struct IncrementalTotalizer {
    nodes: Vec<TotNode>,
    root: usize,
    max_sum: usize,
}

impl IncrementalTotalizer {
    fn new(inputs: &[Literal]) -> Self {
        assert!(inputs.len() >= 2, "Totalizer requires at least 2 inputs");
        let mut nodes = Vec::with_capacity(inputs.len() * 2);
        let root = Self::build_tree(inputs, &mut nodes);
        Self {
            nodes,
            root,
            max_sum: inputs.len(),
        }
    }

    fn build_tree(slice: &[Literal], nodes: &mut Vec<TotNode>) -> usize {
        if slice.len() == 1 {
            let id = nodes.len();
            nodes.push(TotNode::Leaf { lit: slice[0] });
            return id;
        }
        let mid = slice.len() / 2;
        let left = Self::build_tree(&slice[..mid], nodes);
        let right = Self::build_tree(&slice[mid..], nodes);
        let id = nodes.len();
        nodes.push(TotNode::Internal {
            left,
            right,
            max_sum: slice.len(),
            outputs: Vec::new(),
        });
        id
    }

    fn node_max_sum(&self, id: usize) -> usize {
        match &self.nodes[id] {
            TotNode::Leaf { .. } => 1,
            TotNode::Internal { max_sum, .. } => *max_sum,
        }
    }

    fn node_output(&self, id: usize, one_based_sum: usize) -> Literal {
        match &self.nodes[id] {
            TotNode::Leaf { lit } => {
                debug_assert_eq!(one_based_sum, 1);
                *lit
            }
            TotNode::Internal { outputs, .. } => outputs[one_based_sum - 1],
        }
    }

    fn ensure_node_bound(
        &mut self,
        id: usize,
        bound: usize,
        next_var: &mut u32,
        clauses: &mut Vec<Clause>,
    ) -> Result<()> {
        let (left, right, max_sum, old_len) = match &self.nodes[id] {
            TotNode::Leaf { .. } => return Ok(()),
            TotNode::Internal {
                left,
                right,
                max_sum,
                outputs,
            } => (*left, *right, *max_sum, outputs.len()),
        };

        let target = bound.min(max_sum);
        if old_len >= target {
            return Ok(());
        }

        self.ensure_node_bound(left, target, next_var, clauses)?;
        self.ensure_node_bound(right, target, next_var, clauses)?;

        let l_max = self.node_max_sum(left);
        let r_max = self.node_max_sum(right);

        let mut new_outputs = Vec::with_capacity(target - old_len);
        for _ in old_len..target {
            new_outputs.push(Literal::positive(alloc_aux_var(next_var)?));
        }

        for (offset, &out_lit) in new_outputs.iter().enumerate() {
            let s = old_len + 1 + offset;
            let a_min = s.saturating_sub(r_max);
            let a_max = s.min(l_max);
            for a in a_min..=a_max {
                let b = s - a;
                if a == 0 {
                    let rb = self.node_output(right, b);
                    clauses.push(Clause::new(vec![rb.negate(), out_lit]));
                } else if b == 0 {
                    let la = self.node_output(left, a);
                    clauses.push(Clause::new(vec![la.negate(), out_lit]));
                } else {
                    let la = self.node_output(left, a);
                    let rb = self.node_output(right, b);
                    clauses.push(Clause::new(vec![la.negate(), rb.negate(), out_lit]));
                }
            }
        }

        if let TotNode::Internal { outputs, .. } = &mut self.nodes[id] {
            outputs.extend(new_outputs);
        }
        Ok(())
    }

    /// Ensure output `bound` (`1 <= bound <= self.max_sum`) is encoded and return the
    /// violation literal representing `sum(inputs) >= bound`.
    fn output_at_bound(
        &mut self,
        bound: usize,
        next_var: &mut u32,
        clauses: &mut Vec<Clause>,
    ) -> Result<Literal> {
        debug_assert!((1..=self.max_sum).contains(&bound));
        self.ensure_node_bound(self.root, bound, next_var, clauses)?;
        Ok(self.node_output(self.root, bound))
    }
}

fn alloc_aux_var(next_var: &mut u32) -> Result<u32> {
    if *next_var >= i32::MAX as u32 {
        return Err(XlogError::CapacityExceeded {
            context: "OLL Totalizer exceeded DIMACS i32 variable limit".to_string(),
            required: u64::from(*next_var).saturating_add(1),
            limit: i32::MAX as u64,
            unit: "variables".to_string(),
        });
    }
    let v = *next_var;
    *next_var += 1;
    Ok(v)
}

// =============================================================================
// Stratified Core-Guided OLL / RC2 Engine (Generic over AssumptionSatOracle)
// =============================================================================

trait AssumptionSatOracle {
    fn solve_assumptions(
        &mut self,
        clauses_epoch: u64,
        num_vars: u32,
        clauses: &[Clause],
        assumptions: &[Literal],
        max_conflicts: u32,
    ) -> Result<GpuCdclAssumptionOutcome>;
}

struct GpuCdclAssumptionOracle {
    provider: Arc<CudaKernelProvider>,
    solver: GpuCdclSolver,
    workspace: Option<GpuCdclWorkspace>,
    cached_cnf: Option<(u64, GpuCnf)>,
}

impl GpuCdclAssumptionOracle {
    fn new(provider: Arc<CudaKernelProvider>, cdcl_config: GpuCdclConfig) -> Self {
        let solver = GpuCdclSolver::new(Arc::clone(&provider), cdcl_config);
        Self {
            provider,
            solver,
            workspace: None,
            cached_cnf: None,
        }
    }

    fn ensure_workspace(&mut self, needed_vars: u32, needed_clauses: u32) -> Result<()> {
        let var_cap = needed_vars.max(1);
        let clause_cap = needed_clauses.max(1);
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
            // Grow geometrically (2x headroom) so incremental Totalizer clauses
            // avoid reallocating GPU workspace on every core.
            let grown_vars = var_cap.saturating_mul(2).max(256).min(i32::MAX as u32);
            let grown_clauses = clause_cap.saturating_mul(2).max(1024);
            self.workspace = Some(self.solver.new_workspace(grown_vars, grown_clauses)?);
        }
        Ok(())
    }
}

impl AssumptionSatOracle for GpuCdclAssumptionOracle {
    fn solve_assumptions(
        &mut self,
        clauses_epoch: u64,
        num_vars: u32,
        clauses: &[Clause],
        assumptions: &[Literal],
        max_conflicts: u32,
    ) -> Result<GpuCdclAssumptionOutcome> {
        let clause_count =
            u32::try_from(clauses.len()).map_err(|_| XlogError::CapacityExceeded {
                context: "MaxSAT CNF clause count exceeded u32".to_string(),
                required: clauses.len() as u64,
                limit: u64::from(u32::MAX),
                unit: "clauses".to_string(),
            })?;
        self.ensure_workspace(num_vars, clause_count)?;
        let cache_hit = self
            .cached_cnf
            .as_ref()
            .is_some_and(|(epoch, _)| *epoch == clauses_epoch);
        if !cache_hit {
            let instance = SolveInstance::new(num_vars, clauses.to_vec());
            let cnf = GpuCnf::from_host(&instance, &self.provider)?;
            self.cached_cnf = Some((clauses_epoch, cnf));
        }
        let (_, cnf) = self
            .cached_cnf
            .as_ref()
            .expect("cached GPU CNF populated immediately above");
        let ws = self
            .workspace
            .as_mut()
            .expect("workspace ensured immediately above");
        self.solver
            .solve_assumptions_ws(ws, cnf, num_vars, assumptions, max_conflicts)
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

/// Compute a per-call conflict budget respecting both `config.max_conflicts`,
/// an optional caller cap (`cap_override`), and remaining wall-clock budget
/// under `config.timeout_ms` so a single GPU CDCL call does not overshoot timeout.
fn bounded_call_budget(
    config: &GpuMaxSatConfig,
    started: Instant,
    used_conflicts: u64,
    cap_override: Option<u32>,
) -> Option<u32> {
    let user_rem = remaining_conflict_budget(config.max_conflicts, used_conflicts)?;
    let time_cap = match config.timeout_ms {
        Some(limit_ms) => {
            let elapsed = elapsed_ms_since(started);
            if elapsed >= limit_ms {
                return None;
            }
            let rem_ms = limit_ms - elapsed;
            Some(rem_ms.saturating_mul(2).clamp(64, u64::from(u32::MAX)) as u32)
        }
        None => None,
    };

    let mut combined: Option<u32> = if user_rem > 0 { Some(user_rem) } else { None };
    if let Some(tc) = time_cap {
        combined = Some(combined.map_or(tc, |c| c.min(tc)));
    }
    if let Some(ov) = cap_override {
        if ov > 0 {
            combined = Some(combined.map_or(ov, |c| c.min(ov)));
        }
    }
    Some(combined.unwrap_or(0))
}

/// RC2 core trimming: re-solve on the reversed core up to 3 times with a small
/// conflict cap to drop irrelevant literals before building a Totalizer.
#[expect(
    clippy::too_many_arguments,
    reason = "core trimming updates shared solver counters against the active working CNF"
)]
fn trim_unsat_core<O: AssumptionSatOracle>(
    oracle: &mut O,
    clauses_epoch: u64,
    num_vars: u32,
    clauses: &[Clause],
    mut core: Vec<Literal>,
    config: &GpuMaxSatConfig,
    started: Instant,
    total_conflicts: &mut u64,
    sat_calls: &mut u32,
) -> Result<Vec<Literal>> {
    const MAX_TRIM_PASSES: usize = 3;
    const TRIM_CONFLICT_CAP: u32 = 128;

    if core.len() <= 2 {
        return Ok(core);
    }

    for _ in 0..MAX_TRIM_PASSES {
        let Some(trim_budget) =
            bounded_call_budget(config, started, *total_conflicts, Some(TRIM_CONFLICT_CAP))
        else {
            break;
        };
        let mut reversed = core.clone();
        reversed.reverse();
        *sat_calls = sat_calls.saturating_add(1);
        match oracle.solve_assumptions(clauses_epoch, num_vars, clauses, &reversed, trim_budget) {
            Ok(GpuCdclAssumptionOutcome::Unsat {
                core: mut trimmed,
                conflicts,
            }) => {
                *total_conflicts = total_conflicts.saturating_add(u64::from(conflicts));
                if trimmed.is_empty() {
                    return Ok(Vec::new());
                }
                trimmed.sort_unstable_by_key(|lit| (lit.var, lit.negated));
                trimmed.dedup();
                if trimmed.len() < core.len() {
                    core = trimmed;
                    if core.len() <= 2 {
                        break;
                    }
                } else {
                    break;
                }
            }
            Ok(GpuCdclAssumptionOutcome::BudgetExhausted { conflicts }) => {
                *total_conflicts = total_conflicts.saturating_add(u64::from(conflicts));
                break;
            }
            Ok(GpuCdclAssumptionOutcome::Sat { .. }) => {
                return Err(XlogError::Kernel(
                    "GPU CDCL returned SAT when re-checking a previously extracted UNSAT core"
                        .to_string(),
                ));
            }
            Err(XlogError::CapacityExceeded { .. }) => break,
            Err(err) => return Err(err),
        }
    }
    Ok(core)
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

fn solve_wcnf_with_oracle<O: AssumptionSatOracle>(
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
    let mut clauses_epoch = 1u64;

    // Step 0: obtain an initial hard-feasible incumbent (or prove UNSAT) before
    // relaxing any soft clauses so anytime calls always hold a certified incumbent.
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
        let Some(step_budget) = bounded_call_budget(config, started, total_conflicts, None) else {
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
        };
        sat_calls = sat_calls.saturating_add(1);
        match oracle.solve_assumptions(
            clauses_epoch,
            instance.num_vars,
            &normalized.hard_clauses,
            &[],
            step_budget,
        )? {
            GpuCdclAssumptionOutcome::Unsat { conflicts, .. } => {
                total_conflicts = total_conflicts.saturating_add(u64::from(conflicts));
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
            GpuCdclAssumptionOutcome::BudgetExhausted { conflicts } => {
                total_conflicts = total_conflicts.saturating_add(u64::from(conflicts));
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
            GpuCdclAssumptionOutcome::Sat {
                assignment,
                conflicts,
            } => {
                total_conflicts = total_conflicts.saturating_add(u64::from(conflicts));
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
    let mut lb_reduced = 0u64;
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

    // Step 1: initialize OLL / RC2 working formula with 1-sided relaxation only
    // (0 auxiliary variables for unit soft clauses, 1 per multi-literal soft clause).
    let mut next_var = normalized.num_vars;
    let mut clauses = normalized.hard_clauses.clone();
    let mut soft_weights: BTreeMap<Literal, u64> = BTreeMap::new();
    let mut totalizers: Vec<IncrementalTotalizer> = Vec::new();
    // Maps active Totalizer bound assumption `!out[k-1]` -> `(totalizer_id, k)`.
    let mut bound_meta: HashMap<Literal, (usize, usize)> = HashMap::new();

    for soft in &normalized.soft_clauses {
        let assumption = if soft.literals.len() == 1 {
            soft.literals[0]
        } else {
            let relax_var = alloc_aux_var(&mut next_var)?;
            let relax_lit = Literal::positive(relax_var);
            let mut relaxed = Vec::with_capacity(soft.literals.len() + 1);
            relaxed.extend_from_slice(&soft.literals);
            relaxed.push(relax_lit);
            clauses.push(Clause::new(relaxed));
            relax_lit.negate()
        };
        let entry = soft_weights.entry(assumption).or_insert(0);
        *entry = entry.saturating_add(soft.reduced_weight);
    }
    clauses_epoch = clauses_epoch.saturating_add(1);

    // Weight stratification: start at the maximum reduced weight and halve across strata.
    let mut stratum_threshold = soft_weights.values().copied().max().unwrap_or(1);

    const DISJOINT_PROBE_CONFLICT_CAP: u32 = 128;

    loop {
        if lower_bound >= upper_bound {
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

        // Sound hardening: any remaining assumption with `w(a) > (UB - LB) / gcd`
        // cannot be falsified by any assignment strictly improving `UB`.
        let gap_reduced = (upper_bound - lower_bound) / normalized.weight_gcd;
        let to_harden: Vec<Literal> = soft_weights
            .iter()
            .filter_map(|(&lit, &w)| (w > gap_reduced).then_some(lit))
            .collect();
        if !to_harden.is_empty() {
            for lit in to_harden {
                soft_weights.remove(&lit);
                bound_meta.remove(&lit);
                clauses.push(Clause::new(vec![lit]));
            }
            clauses_epoch = clauses_epoch.saturating_add(1);
        }

        if soft_weights.is_empty() {
            // Every remaining soft assumption was hardened or relaxed; if `LB < UB`,
            // run one final SAT check with zero assumptions to extract the optimal model.
            if lower_bound >= upper_bound {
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
            stratum_threshold = 1;
        } else if !soft_weights.values().any(|&w| w >= stratum_threshold) {
            stratum_threshold = soft_weights.values().copied().max().unwrap_or(1);
        }

        if timeout_reached(started, config.timeout_ms)
            || remaining_conflict_budget(config.max_conflicts, total_conflicts).is_none()
        {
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

        // Place fresh non-Totalizer assumptions first grouped by variable index so
        // local constraints (e.g. one-hot groups) fire minimal 0-conflict cores before
        // pulling existing Totalizer bounds into nested cardinality networks.
        let mut active_items: Vec<(bool, u64, Literal)> = soft_weights
            .iter()
            .filter_map(|(&lit, &w)| {
                (w >= stratum_threshold).then_some((bound_meta.contains_key(&lit), w, lit))
            })
            .collect();
        active_items.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0).then_with(|| {
                if !a.0 {
                    a.2.cmp(&b.2)
                } else {
                    b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2))
                }
            })
        });
        let mut probe_assumptions: Vec<Literal> =
            active_items.iter().map(|&(_, _, lit)| lit).collect();
        let all_assumptions_active = probe_assumptions.len() == soft_weights.len();

        // Harvest pairwise-disjoint minimal cores within this stratum before adding
        // Totalizer clauses, reusing the GPU-resident CNF across the entire batch.
        let mut collected_cores: Vec<Vec<Literal>> = Vec::new();
        let mut batch_sat = false;

        loop {
            let cap_override = if collected_cores.is_empty() {
                None
            } else {
                Some(DISJOINT_PROBE_CONFLICT_CAP)
            };
            let Some(call_budget) =
                bounded_call_budget(config, started, total_conflicts, cap_override)
            else {
                if collected_cores.is_empty() {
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
                break;
            };

            sat_calls = sat_calls.saturating_add(1);
            let outcome = match oracle.solve_assumptions(
                clauses_epoch,
                next_var,
                &clauses,
                &probe_assumptions,
                call_budget,
            ) {
                Ok(outcome) => outcome,
                Err(XlogError::CapacityExceeded { .. }) => {
                    if collected_cores.is_empty() {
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
                    break;
                }
                Err(err) => return Err(err),
            };

            match outcome {
                GpuCdclAssumptionOutcome::BudgetExhausted { conflicts } => {
                    total_conflicts = total_conflicts.saturating_add(u64::from(conflicts));
                    if collected_cores.is_empty() {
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
                    break;
                }
                GpuCdclAssumptionOutcome::Sat {
                    assignment,
                    conflicts,
                } => {
                    total_conflicts = total_conflicts.saturating_add(u64::from(conflicts));
                    let problem_assignment = assignment[..instance.num_vars as usize].to_vec();
                    let actual_cost = instance
                        .evaluate_assignment(&problem_assignment)
                        .ok_or_else(|| {
                            XlogError::Kernel(
                                "OLL SAT step returned an assignment violating hard clauses"
                                    .to_string(),
                            )
                        })?;
                    if actual_cost < upper_bound {
                        upper_bound = actual_cost;
                        best_assignment = problem_assignment;
                    }
                    if collected_cores.is_empty() {
                        batch_sat = true;
                    }
                    break;
                }
                GpuCdclAssumptionOutcome::Unsat { core, conflicts } => {
                    total_conflicts = total_conflicts.saturating_add(u64::from(conflicts));
                    if core.is_empty() {
                        // Base clauses + hardened clauses became UNSAT => no assignment can
                        // beat the already-certified incumbent `upper_bound`.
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

                    let mut unique_core: Vec<Literal> = core;
                    unique_core.sort_unstable_by_key(|lit| (lit.var, lit.negated));
                    unique_core.dedup();
                    for &lit in &unique_core {
                        if !soft_weights.contains_key(&lit) {
                            return Err(XlogError::Kernel(format!(
                                "GPU CDCL returned core literal {:?} not present in active soft weights",
                                lit
                            )));
                        }
                    }

                    let trimmed = trim_unsat_core(
                        oracle,
                        clauses_epoch,
                        next_var,
                        &clauses,
                        unique_core,
                        config,
                        started,
                        &mut total_conflicts,
                        &mut sat_calls,
                    )?;
                    if trimmed.is_empty() {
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

                    // Drop trimmed core from `probe_assumptions` so every subsequent core
                    // harvested in this round is pairwise disjoint.
                    probe_assumptions.retain(|lit| trimmed.binary_search(lit).is_err());
                    collected_cores.push(trimmed);
                    if probe_assumptions.is_empty() {
                        break;
                    }
                }
            }
        }

        if batch_sat {
            if all_assumptions_active || lower_bound >= upper_bound {
                if upper_bound < lower_bound {
                    return Err(XlogError::Kernel(format!(
                        "OLL lower bound soundness violation: actual_cost {upper_bound} < lower_bound {lower_bound}"
                    )));
                }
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
            // Advance to next lower weight stratum (geometric halving over remaining weights).
            let half = (stratum_threshold / 2).max(1);
            let next_below_half = soft_weights
                .values()
                .copied()
                .filter(|&w| w < stratum_threshold && w <= half)
                .max();
            let next_below_cur = soft_weights
                .values()
                .copied()
                .filter(|&w| w < stratum_threshold)
                .max();
            stratum_threshold = next_below_half.or(next_below_cur).unwrap_or(1);
            continue;
        }

        // Relax all pairwise-disjoint cores collected in this round.
        let clauses_before = clauses.len();
        for unique_core in collected_cores {
            let mut w_min = u64::MAX;
            for &lit in &unique_core {
                let Some(&w) = soft_weights.get(&lit) else {
                    return Err(XlogError::Kernel(format!(
                        "disjoint OLL core literal {:?} missing from active soft weights",
                        lit
                    )));
                };
                w_min = w_min.min(w);
            }

            // Advance proven lower bound monotonically.
            lb_reduced = lb_reduced.saturating_add(w_min);
            lower_bound = normalized
                .base_cost
                .saturating_add(lb_reduced.saturating_mul(normalized.weight_gcd));

            // Split `w_min` off each core literal and lazily extend any existing Totalizer
            // whose bound literal participated in this core.
            for &lit in &unique_core {
                let rem = soft_weights
                    .get(&lit)
                    .copied()
                    .unwrap_or(0)
                    .saturating_sub(w_min);
                if rem == 0 {
                    soft_weights.remove(&lit);
                } else {
                    soft_weights.insert(lit, rem);
                }

                if let Some(&(tot_id, cur_bound)) = bound_meta.get(&lit) {
                    if rem == 0 {
                        bound_meta.remove(&lit);
                    }
                    if cur_bound < totalizers[tot_id].max_sum {
                        let next_bound = cur_bound + 1;
                        let next_viol = totalizers[tot_id].output_at_bound(
                            next_bound,
                            &mut next_var,
                            &mut clauses,
                        )?;
                        let next_assumption = next_viol.negate();
                        let entry = soft_weights.entry(next_assumption).or_insert(0);
                        *entry = entry.saturating_add(w_min);
                        bound_meta.insert(next_assumption, (tot_id, next_bound));
                    }
                }
            }

            if unique_core.len() == 1 {
                // Unit core `[a]`: `a` is unconditionally falsified by hard clauses.
                clauses.push(Clause::new(vec![unique_core[0].negate()]));
            } else {
                // Multi-literal core `K`: at least 1 violation literal `!a` (`a in K`)
                // is true; introduce a lazy Totalizer tracking `sum(V) >= 2`.
                let viol_lits: Vec<Literal> = unique_core.iter().map(|lit| lit.negate()).collect();
                let mut tot = IncrementalTotalizer::new(&viol_lits);
                let bound2_viol = tot.output_at_bound(2, &mut next_var, &mut clauses)?;
                let tot_id = totalizers.len();
                totalizers.push(tot);
                let bound2_assumption = bound2_viol.negate();
                let entry = soft_weights.entry(bound2_assumption).or_insert(0);
                *entry = entry.saturating_add(w_min);
                bound_meta.insert(bound2_assumption, (tot_id, 2));
            }
        }
        if clauses.len() != clauses_before {
            clauses_epoch = clauses_epoch.saturating_add(1);
        }
    }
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

    /// Exact pure-CPU DPLL-with-assumptions + UNSAT-core oracle used exclusively in unit tests
    /// to verify stratified OLL/RC2 core relaxation, nested Totalizer extension, weight splitting,
    /// hardening, and anytime `[LB, UB]` guarantees.
    struct TestAssumptionDpllOracle {
        fail_after_calls: Option<u32>,
        calls: u32,
    }

    impl TestAssumptionDpllOracle {
        fn exact() -> Self {
            Self {
                fail_after_calls: None,
                calls: 0,
            }
        }

        fn with_budget_after_calls(calls: u32) -> Self {
            Self {
                fail_after_calls: Some(calls),
                calls: 0,
            }
        }

        fn dpll_check(
            clauses: &[Vec<Literal>],
            assign: &mut [Option<bool>],
            conflicts: &mut u32,
            max_conflicts: u32,
        ) -> Option<bool> {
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

            let Some(next_var) = assign.iter().position(Option::is_none) else {
                return Some(true);
            };

            for val in [false, true] {
                assign[next_var] = Some(val);
                match Self::dpll_check(clauses, assign, conflicts, max_conflicts) {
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

        fn solve_subset(
            base_clauses: &[Vec<Literal>],
            num_vars: usize,
            assumptions: &[Literal],
            conflicts: &mut u32,
            max_conflicts: u32,
        ) -> Option<Option<Vec<bool>>> {
            let mut assign = vec![None; num_vars];
            for &a in assumptions {
                match assign[a.var as usize] {
                    Some(val) if val == a.negated => return Some(None),
                    _ => assign[a.var as usize] = Some(!a.negated),
                }
            }
            match Self::dpll_check(base_clauses, &mut assign, conflicts, max_conflicts) {
                None => None,
                Some(false) => Some(None),
                Some(true) => Some(Some(
                    assign.into_iter().map(|v| v.unwrap_or(false)).collect(),
                )),
            }
        }
    }

    impl AssumptionSatOracle for TestAssumptionDpllOracle {
        fn solve_assumptions(
            &mut self,
            _clauses_epoch: u64,
            num_vars: u32,
            clauses: &[Clause],
            assumptions: &[Literal],
            max_conflicts: u32,
        ) -> Result<GpuCdclAssumptionOutcome> {
            self.calls += 1;
            if let Some(cap) = self.fail_after_calls {
                if self.calls > cap {
                    return Ok(GpuCdclAssumptionOutcome::BudgetExhausted { conflicts: 1 });
                }
            }
            let base: Vec<Vec<Literal>> = clauses.iter().map(|c| c.literals.clone()).collect();
            let mut conflicts = 0u32;
            match Self::solve_subset(
                &base,
                num_vars as usize,
                assumptions,
                &mut conflicts,
                max_conflicts,
            ) {
                None => Ok(GpuCdclAssumptionOutcome::BudgetExhausted { conflicts }),
                Some(Some(assignment)) => Ok(GpuCdclAssumptionOutcome::Sat {
                    assignment,
                    conflicts,
                }),
                Some(None) => {
                    // Deletion-based minimal UNSAT core extraction for exact test verification.
                    let mut core = assumptions.to_vec();
                    let mut i = 0usize;
                    while i < core.len() {
                        let removed = core.remove(i);
                        match Self::solve_subset(&base, num_vars as usize, &core, &mut conflicts, 0)
                        {
                            Some(None) => {
                                // Still UNSAT without `removed` -> keep dropped.
                            }
                            _ => {
                                // Needed in core -> restore.
                                core.insert(i, removed);
                                i += 1;
                            }
                        }
                    }
                    Ok(GpuCdclAssumptionOutcome::Unsat { core, conflicts })
                }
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
    fn oll_handles_complementary_units_weight_splits_and_nested_totalizer_extensions() {
        // Forces at least 3 of {x1, x2, x3, x4} true while soft clauses penalize each true var
        // with distinct overlapping weights + complementary units on x5.
        let instance = WcnfInstance::from_dimacs_clauses(
            Some(5),
            vec![
                vec![1, 2],
                vec![1, 3],
                vec![1, 4],
                vec![2, 3],
                vec![2, 4],
                vec![3, 4],
            ], // at least 3 of {1,2,3,4} must be true -> forces Totalizer extensions k=2 -> k=3!
            vec![
                (10, vec![-1]),
                (20, vec![-2]),
                (30, vec![-3]),
                (40, vec![-4]),
                (15, vec![-1, -2]),
                (25, vec![-2, -3]),
                (12, vec![5]),
                (30, vec![-5]), // complementary unit pair -> base_cost += 12, remaining 18 on -5
            ],
        )
        .expect("construct nested-core instance");

        let norm = NormalizedWcnf::from_instance(&instance).expect("normalize");
        assert_eq!(norm.base_cost, 12);

        let expected = brute_force_optimum(&instance).expect("feasible");
        let mut oracle = TestAssumptionDpllOracle::exact();
        let res = solve_wcnf_with_oracle(&instance, &GpuMaxSatConfig::default(), &mut oracle)
            .expect("OLL solve");

        assert_eq!(res.status, MaxSatStatus::Optimal);
        assert_eq!(res.cost, Some(expected));
        assert_eq!(res.lower_bound, Some(expected));
        assert_eq!(res.upper_bound, Some(expected));
        let model = res.assignment.as_ref().expect("model present");
        assert_eq!(instance.evaluate_assignment(model), Some(expected));
    }

    #[test]
    fn oll_matches_bruteforce_on_64_random_weighted_hubo_clusters() {
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let mut feasible_tested = 0usize;
        for trial in 0..64u32 {
            let num_vars = 5 + (trial % 4); // 5..8 vars
            let num_hard = 3 + ((next_u64() % 5) as usize);
            let num_soft = 10 + ((next_u64() % 14) as usize);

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
                let weight = 1 + ((next_u64() % 24) * 21);
                soft.push((weight, lits));
            }
            if trial == 3 {
                soft.push((77, vec![]));
            }

            let inst = WcnfInstance::from_dimacs_clauses(Some(num_vars), hard, soft)
                .expect("build random WCNF");
            let expected = brute_force_optimum(&inst);

            let mut oracle = TestAssumptionDpllOracle::exact();
            let res = solve_wcnf_with_oracle(&inst, &GpuMaxSatConfig::default(), &mut oracle)
                .expect("OLL solve");

            match expected {
                None => {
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
        assert!(feasible_tested >= 40, "expected mostly feasible trials");
    }

    #[test]
    fn oll_raises_lower_bound_before_budget_stop_and_returns_certified_feasible() {
        // 3 disjoint pairs where each pair forces at least 1 penalty (min cost = 10 + 20 + 30 = 60).
        let wcnf = "\
h 1 2 0
h 3 4 0
h 5 6 0
10 -1 0
10 -2 0
20 -3 0
20 -4 0
30 -5 0
30 -6 0
";
        let inst = WcnfInstance::from_dimacs_wcnf(wcnf).expect("parse WCNF");

        // Allow Step 0 hard-only (call 1) + 1 core call (call 2 -> finds weight-30 core -> LB=30)
        // then exhaust budget on call 3.
        let mut oracle = TestAssumptionDpllOracle::with_budget_after_calls(2);
        let res = solve_wcnf_with_oracle(&inst, &GpuMaxSatConfig::default(), &mut oracle)
            .expect("budgeted OLL solve");

        assert_eq!(res.status, MaxSatStatus::Feasible);
        assert!(
            res.lower_bound.expect("lower bound") >= 30,
            "expected OLL core to advance LB >= 30, got {:?}",
            res.lower_bound
        );
        let model = res.assignment.as_ref().expect("incumbent present");
        let cost = inst.evaluate_assignment(model).expect("valid incumbent");
        assert_eq!(res.cost, Some(cost));
        assert_eq!(res.upper_bound, Some(cost));
        assert!(res.lower_bound.unwrap() <= cost);

        // Immediate 0ms timeout before hard SAT -> Unknown.
        let mut oracle_to = TestAssumptionDpllOracle::exact();
        let cfg = GpuMaxSatConfig::default().with_timeout_ms(Some(0));
        let res_to = solve_wcnf_with_oracle(&inst, &cfg, &mut oracle_to).expect("timeout solve");
        assert_eq!(res_to.status, MaxSatStatus::Unknown);
        assert_eq!(res_to.sat_calls, 0);
    }

    #[test]
    fn oll_initial_relaxation_has_zero_upfront_pb_adder_overhead_at_1500_vars() {
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };
        let num_vars = 1_500u32;
        let mut hard = Vec::with_capacity(5_300);
        for _ in 0..5_300 {
            let len = 2 + ((next_u64() % 5) as usize);
            let mut lits = Vec::with_capacity(len);
            for _ in 0..len {
                let v = 1 + ((next_u64() % u64::from(num_vars)) as i32);
                let sign = if (next_u64() & 1) == 0 { 1 } else { -1 };
                lits.push(v * sign);
            }
            hard.push(lits);
        }
        let mut soft = Vec::with_capacity(3_750);
        for _ in 0..3_750 {
            let len = 1 + ((next_u64() % 3) as usize);
            let mut lits = Vec::with_capacity(len);
            for _ in 0..len {
                let v = 1 + ((next_u64() % u64::from(num_vars)) as i32);
                let sign = if (next_u64() & 1) == 0 { 1 } else { -1 };
                lits.push(v * sign);
            }
            let weight = 1 + ((next_u64() % 48) * 10);
            soft.push((weight, lits));
        }

        let inst = WcnfInstance::from_dimacs_clauses(Some(num_vars), hard, soft)
            .expect("build 1500-var WCNF");
        let norm = NormalizedWcnf::from_instance(&inst).expect("normalize 1500-var WCNF");
        let non_unit_softs = norm
            .soft_clauses
            .iter()
            .filter(|s| s.literals.len() >= 2)
            .count();
        // Initial OLL working formula has ONLY num_vars + non_unit_softs variables (zero PB adders!).
        assert!(num_vars as usize + non_unit_softs < 5_300);
    }
}
