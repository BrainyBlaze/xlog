//! Abstract Syntax Tree for XLOG programs

use serde::{Deserialize, Serialize};
use xlog_core::{Result, ScalarType, XlogError};
use xlog_ir::tensor::TensorProgram;

type AuthoredIdentityAllocationOwner<'a> =
    Option<&'a mut dyn FnMut(u64) -> Result<std::sync::Arc<dyn Send + Sync>>>;

fn authored_identity_error(
    context: std::fmt::Arguments<'_>,
    reserve: &mut AuthoredIdentityAllocationOwner<'_>,
) -> Result<XlogError> {
    let owners = match reserve.as_deref_mut() {
        Some(reserve) => {
            let allocations = reserve(xlog_core::error::formatted_text_allocation_bytes(context)?)?;
            let metadata = reserve(
                u64::try_from(xlog_core::error::OwnedDiagnostic::allocation_bytes()).map_err(
                    |_| XlogError::allocation_extent_overflow("authored identity diagnostic"),
                )?,
            )?;
            Some((allocations, metadata))
        }
        None => None,
    };
    let error = XlogError::Compilation(format!("{context}"));
    Ok(match owners {
        Some((allocations, metadata)) => error.with_diagnostic_owner(allocations, metadata),
        None => error,
    })
}

/// Parse the shared signed/unsigned 64-bit source literal range.
pub(crate) fn parse_integer_literal(source: &str) -> Option<i128> {
    let value = source.parse::<i128>().ok()?;
    (i128::from(i64::MIN)..=i128::from(u64::MAX))
        .contains(&value)
        .then_some(value)
}

/// Default arithmetic type; a declared schema may instead select a narrower type.
pub(crate) fn integer_literal_type(value: i128) -> ScalarType {
    if value > i128::from(i64::MAX) {
        ScalarType::U64
    } else {
        ScalarType::I64
    }
}

/// A term in an atom
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Term {
    /// Named logic variable (e.g. `X`).
    Variable(String),
    /// Anonymous wildcard `_` -- each occurrence is a fresh unnamed variable.
    Anonymous,
    /// Integer literal in the inclusive range `i64::MIN..=u64::MAX`.
    /// The wider source payload does not introduce a 128-bit runtime scalar.
    Integer(i128),
    /// Floating-point literal.
    Float(f64),
    /// Quoted string literal.
    String(String),
    /// Interned symbol ID -- use `xlog_core::symbol::resolve(id)` to get the string.
    Symbol(u32),
    /// Finite list literal.
    List(Vec<Term>),
    /// Finite cons pattern `[Head | Tail]`.
    Cons {
        /// Head term.
        head: Box<Term>,
        /// Tail term.
        tail: Box<Term>,
    },
    /// Finite compound term.
    Compound {
        /// Functor name.
        functor: String,
        /// Compound arguments.
        args: Vec<Term>,
    },
    /// Static predicate reference.
    PredRef(String),
    /// Aggregate expression (e.g. `count(X)`).
    Aggregate(AggExpr),
}

impl Term {
    /// Returns true if this is a named variable.
    pub fn is_variable(&self) -> bool {
        matches!(self, Term::Variable(_))
    }

    /// Returns true if this is an anonymous wildcard `_`
    pub fn is_anonymous(&self) -> bool {
        matches!(self, Term::Anonymous)
    }

    /// Returns true if this is any kind of variable (named or anonymous)
    pub fn is_any_variable(&self) -> bool {
        matches!(self, Term::Variable(_) | Term::Anonymous)
    }

    /// Returns true if this is a ground (non-variable, non-aggregate) term.
    pub fn is_constant(&self) -> bool {
        !self.is_any_variable()
            && !matches!(
                self,
                Term::Aggregate(_)
                    | Term::List(_)
                    | Term::Cons { .. }
                    | Term::Compound { .. }
                    | Term::PredRef(_)
            )
    }

    /// Returns the variable name, or None for anonymous/constants
    pub fn variable_name(&self) -> Option<&str> {
        match self {
            Term::Variable(name) => Some(name),
            _ => None,
        }
    }

    /// Infer the scalar storage type used when no predicate declaration
    /// supplies a schema for this term.
    pub fn inferred_scalar_type(&self) -> ScalarType {
        match self {
            Term::Variable(_) | Term::Anonymous => ScalarType::U64,
            Term::Integer(value) => {
                if *value >= 0 && *value <= u32::MAX as i128 {
                    ScalarType::U32
                } else {
                    integer_literal_type(*value)
                }
            }
            Term::Float(_) => ScalarType::F64,
            Term::String(_) | Term::Symbol(_) => ScalarType::Symbol,
            Term::List(_) | Term::Cons { .. } | Term::Compound { .. } | Term::PredRef(_) => {
                ScalarType::U64
            }
            Term::Aggregate(aggregate) => aggregate.default_result_type(),
        }
    }

    /// Return all named variables referenced by this term.
    pub fn variables(&self) -> Vec<&str> {
        let mut variables = Vec::new();
        self.visit_variables(&mut |name| variables.push(name));
        variables
    }

    /// Visit the original variable references in source order without an owned
    /// collection. Compilation uses this same traversal before allocating it.
    pub fn visit_variables<'a>(&'a self, visitor: &mut dyn FnMut(&'a str)) {
        match self {
            Term::Variable(name) => visitor(name),
            Term::List(items) => {
                for item in items {
                    item.visit_variables(visitor);
                }
            }
            Term::Cons { head, tail } => {
                head.visit_variables(visitor);
                tail.visit_variables(visitor);
            }
            Term::Compound { args, .. } => {
                for argument in args {
                    argument.visit_variables(visitor);
                }
            }
            Term::Anonymous
            | Term::Integer(_)
            | Term::Float(_)
            | Term::String(_)
            | Term::Symbol(_)
            | Term::PredRef(_)
            | Term::Aggregate(_) => {}
        }
    }
}

/// Aggregate expression
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AggExpr {
    /// The aggregation operator.
    pub op: AggOp,
    /// The variable being aggregated.
    pub variable: String,
}

impl AggExpr {
    /// Return the runtime result type for a known aggregate input type.
    ///
    /// `None` means the execution provider does not support that operator for the
    /// supplied input type.
    pub(crate) fn result_type_for_input(&self, input: ScalarType) -> Option<ScalarType> {
        match self.op {
            AggOp::Count => Some(ScalarType::U64),
            AggOp::Sum if matches!(input, ScalarType::U32 | ScalarType::U64) => {
                Some(ScalarType::U64)
            }
            AggOp::Min | AggOp::Max if matches!(input, ScalarType::U32 | ScalarType::U64) => {
                Some(input)
            }
            AggOp::LogSumExp if input == ScalarType::F64 => Some(ScalarType::F64),
            AggOp::Sum | AggOp::Min | AggOp::Max | AggOp::LogSumExp => None,
        }
    }

    /// Return a result type that is independent of a not-yet-known input.
    pub(crate) fn input_independent_result_type(&self) -> Option<ScalarType> {
        match self.op {
            AggOp::Count | AggOp::Sum => Some(ScalarType::U64),
            AggOp::LogSumExp => Some(ScalarType::F64),
            AggOp::Min | AggOp::Max => None,
        }
    }

    fn default_result_type(&self) -> ScalarType {
        self.input_independent_result_type()
            .unwrap_or(ScalarType::U64)
    }
}

/// Aggregation operator
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum AggOp {
    /// Count aggregation.
    Count,
    /// Sum aggregation.
    Sum,
    /// Minimum aggregation.
    Min,
    /// Maximum aggregation.
    Max,
    /// Log-sum-exp aggregation.
    LogSumExp,
}

/// Arithmetic expression tree
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ArithExpr {
    /// Variable reference.
    Variable(String),
    /// Integer literal in the inclusive range `i64::MIN..=u64::MAX`.
    /// The wider source payload does not introduce a 128-bit runtime scalar.
    Integer(i128),
    /// Float literal.
    Float(f64),

    /// Addition.
    Add(Box<ArithExpr>, Box<ArithExpr>),
    /// Subtraction.
    Sub(Box<ArithExpr>, Box<ArithExpr>),
    /// Multiplication.
    Mul(Box<ArithExpr>, Box<ArithExpr>),
    /// Division.
    Div(Box<ArithExpr>, Box<ArithExpr>),
    /// Modulo.
    Mod(Box<ArithExpr>, Box<ArithExpr>),

    /// Absolute value.
    Abs(Box<ArithExpr>),
    /// Minimum of two values.
    Min(Box<ArithExpr>, Box<ArithExpr>),
    /// Maximum of two values.
    Max(Box<ArithExpr>, Box<ArithExpr>),
    /// Power (base, exponent).
    Pow(Box<ArithExpr>, Box<ArithExpr>),

    /// Type cast to the given scalar type.
    Cast(Box<ArithExpr>, ScalarType),

    /// User-defined function call
    FuncCall {
        /// Function name being invoked.
        name: String,
        /// Positional arguments supplied to the function.
        args: Vec<ArithExpr>,
    },

    /// Conditional expression (for expanded function bodies)
    Conditional {
        /// Left operand of the condition.
        cond_left: Box<ArithExpr>,
        /// Comparison operator used in the condition.
        cond_op: CompOp,
        /// Right operand of the condition.
        cond_right: Box<ArithExpr>,
        /// Expression evaluated when the condition is true.
        then_expr: Box<ArithExpr>,
        /// Expression evaluated when the condition is false.
        else_expr: Box<ArithExpr>,
    },
}

impl ArithExpr {
    /// Get all variable names used in this expression
    pub fn variables(&self) -> Vec<&str> {
        let mut variables = Vec::new();
        self.visit_variables(&mut |name| variables.push(name));
        variables
    }

    /// Visit original expression variables in order without allocating.
    pub fn visit_variables<'a>(&'a self, visitor: &mut dyn FnMut(&'a str)) {
        match self {
            ArithExpr::Variable(name) => visitor(name),
            ArithExpr::Integer(_) | ArithExpr::Float(_) => {}
            ArithExpr::Add(l, r)
            | ArithExpr::Sub(l, r)
            | ArithExpr::Mul(l, r)
            | ArithExpr::Div(l, r)
            | ArithExpr::Mod(l, r)
            | ArithExpr::Min(l, r)
            | ArithExpr::Max(l, r)
            | ArithExpr::Pow(l, r) => {
                l.visit_variables(visitor);
                r.visit_variables(visitor);
            }
            ArithExpr::Abs(e) | ArithExpr::Cast(e, _) => e.visit_variables(visitor),
            ArithExpr::FuncCall { args, .. } => {
                for argument in args {
                    argument.visit_variables(visitor);
                }
            }
            ArithExpr::Conditional {
                cond_left,
                cond_right,
                then_expr,
                else_expr,
                ..
            } => {
                cond_left.visit_variables(visitor);
                cond_right.visit_variables(visitor);
                then_expr.visit_variables(visitor);
                else_expr.visit_variables(visitor);
            }
        }
    }
}

/// Is-expression for variable binding: Z is X + Y
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IsExpr {
    /// Target variable (must be a fresh, unbound variable).
    pub target: String,
    /// Arithmetic expression to evaluate.
    pub expr: ArithExpr,
}

/// An atom (predicate applied to terms)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Atom {
    /// Predicate name.
    pub predicate: String,
    /// Argument terms.
    pub terms: Vec<Term>,
}

impl Atom {
    /// Number of arguments.
    pub fn arity(&self) -> usize {
        self.terms.len()
    }

    /// Collect all named variables in this atom.
    pub fn variables(&self) -> Vec<&str> {
        let mut variables = Vec::new();
        self.visit_variables(&mut |name| variables.push(name));
        variables
    }

    /// Visit original atom variables in order without allocating.
    pub fn visit_variables<'a>(&'a self, visitor: &mut dyn FnMut(&'a str)) {
        for term in &self.terms {
            term.visit_variables(visitor);
        }
    }
}

/// Epistemic operator on an atom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum EpistemicOp {
    /// Known/believed true in the selected epistemic mode.
    Know,
    /// Possible/consistent in the selected epistemic mode.
    Possible,
}

/// Epistemic atom literal in a rule body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EpistemicLiteral {
    /// Epistemic operator.
    pub op: EpistemicOp,
    /// Whether this epistemic literal is explicitly negated.
    pub negated: bool,
    /// Atom under the epistemic operator.
    pub atom: Atom,
}

/// Comparison operator
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum CompOp {
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Less than.
    Lt,
    /// Less than or equal.
    Le,
    /// Greater than.
    Gt,
    /// Greater than or equal.
    Ge,
}

/// A comparison expression
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comparison {
    /// Left operand.
    pub left: Term,
    /// Comparison operator.
    pub op: CompOp,
    /// Right operand.
    pub right: Term,
}

/// A finite univ expression (`Term =.. Parts`) in a rule body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Univ {
    /// Term side of the univ relation.
    pub term: Term,
    /// Parts-list side of the univ relation.
    pub parts: Term,
}

/// A literal in the body of a rule
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum BodyLiteral {
    /// Positive atom.
    Positive(Atom),
    /// Negated atom (`not p(...)`).
    Negated(Atom),
    /// Epistemic atom (`know p(...)`, `possible p(...)`, or negated form).
    Epistemic(EpistemicLiteral),
    /// Arithmetic comparison (e.g. `X < Y`).
    Comparison(Comparison),
    /// Is-expression binding (e.g. `Z is X + Y`).
    IsExpr(IsExpr),
    /// Finite univ relation (`Term =.. Parts`).
    Univ(Univ),
}

impl BodyLiteral {
    /// Returns true if this is a positive literal.
    pub fn is_positive(&self) -> bool {
        matches!(self, BodyLiteral::Positive(_))
    }

    /// Returns true if this is a negated literal.
    pub fn is_negated(&self) -> bool {
        matches!(self, BodyLiteral::Negated(_))
    }

    /// Returns the atom if this is a positive or negated literal.
    pub fn atom(&self) -> Option<&Atom> {
        match self {
            BodyLiteral::Positive(a) | BodyLiteral::Negated(a) => Some(a),
            BodyLiteral::Epistemic(lit) => Some(&lit.atom),
            BodyLiteral::Comparison(_) | BodyLiteral::IsExpr(_) | BodyLiteral::Univ(_) => None,
        }
    }

    /// Collect all named variables referenced by this literal.
    pub fn variables(&self) -> Vec<&str> {
        let mut variables = Vec::new();
        self.visit_variables(&mut |name| variables.push(name));
        variables
    }

    /// Visit original literal variables in order without allocating.
    pub fn visit_variables<'a>(&'a self, visitor: &mut dyn FnMut(&'a str)) {
        match self {
            BodyLiteral::Positive(a) | BodyLiteral::Negated(a) => a.visit_variables(visitor),
            BodyLiteral::Epistemic(lit) => lit.atom.visit_variables(visitor),
            BodyLiteral::Comparison(c) => {
                c.left.visit_variables(visitor);
                c.right.visit_variables(visitor);
            }
            BodyLiteral::IsExpr(is_expr) => {
                is_expr.expr.visit_variables(visitor);
                visitor(&is_expr.target);
            }
            BodyLiteral::Univ(univ) => {
                univ.term.visit_variables(visitor);
                univ.parts.visit_variables(visitor);
            }
        }
    }
}

/// A rule (head :- body)
#[derive(Debug, Clone, PartialEq)]
pub struct Rule {
    /// Head atom of the rule.
    pub head: Atom,
    /// Body literals (empty for facts).
    pub body: Vec<BodyLiteral>,
}

impl Rule {
    /// Returns true if this rule is a ground fact (empty body).
    pub fn is_fact(&self) -> bool {
        self.body.is_empty()
    }

    /// Returns true if any body literal is negated.
    pub fn has_negation(&self) -> bool {
        self.body.iter().any(|l| l.is_negated())
    }

    /// Returns true if the head contains an aggregate term.
    pub fn has_aggregation(&self) -> bool {
        self.head
            .terms
            .iter()
            .any(|t| matches!(t, Term::Aggregate(_)))
    }

    /// Collect predicate names from the body.
    pub fn body_predicates(&self) -> Vec<&str> {
        self.body
            .iter()
            .filter_map(|l| l.atom().map(|a| a.predicate.as_str()))
            .collect()
    }

    /// Collect named variables from the head.
    pub fn head_variables(&self) -> Vec<&str> {
        self.head.variables()
    }

    /// Collect all named variables from the body.
    pub fn body_variables(&self) -> Vec<&str> {
        self.body.iter().flat_map(|l| l.variables()).collect()
    }

    /// Infer a head variable's type from ordinary body atoms in source order.
    ///
    /// The caller supplies a column lookup so each compilation context can use
    /// its own predicate identity and decide whether negated atoms provide type
    /// evidence. The first known type from an accepted body occurrence is
    /// returned; other literal kinds are not considered here.
    pub(crate) fn inferred_head_variable_type<F>(
        &self,
        variable: &str,
        mut column_type: F,
    ) -> Option<ScalarType>
    where
        F: FnMut(&Atom, usize, bool) -> Option<ScalarType>,
    {
        for literal in &self.body {
            let (atom, negated) = match literal {
                BodyLiteral::Positive(atom) => (atom, false),
                BodyLiteral::Negated(atom) => (atom, true),
                BodyLiteral::Epistemic(_)
                | BodyLiteral::Comparison(_)
                | BodyLiteral::IsExpr(_)
                | BodyLiteral::Univ(_) => continue,
            };
            for (index, term) in atom.terms.iter().enumerate() {
                if matches!(term, Term::Variable(name) if name == variable) {
                    if let Some(typ) = column_type(atom, index, negated) {
                        return Some(typ);
                    }
                }
            }
        }
        None
    }
}

impl Constraint {
    /// Checked original constraint-body clone geometry.
    pub fn owned_allocation_bytes(&self) -> Result<u64> {
        let mut size = AstAllocationSize::new(0);
        size.body(&self.body)?;
        u64::try_from(size.0).map_err(|_| AstAllocationSize::overflow())
    }
}

impl PredDecl {
    /// Checked original declaration clone geometry, preserving both authored
    /// type and named-column rosters.
    pub fn owned_allocation_bytes(&self) -> Result<u64> {
        let mut size = AstAllocationSize::new(0);
        size.predicate(self)?;
        u64::try_from(size.0).map_err(|_| AstAllocationSize::overflow())
    }
}

/// A constraint (:- body)
#[derive(Debug, Clone, PartialEq)]
pub struct Constraint {
    /// Stable index of this constraint in the complete authored program.
    pub authored_index: Option<usize>,
    /// Body literals whose conjunction must never be satisfiable.
    pub body: Vec<BodyLiteral>,
}

impl Constraint {
    /// Return the authored identity required by prepared compilation paths.
    pub fn require_authored_index(&self) -> Result<usize> {
        self.require_authored_index_core(&mut None)
    }

    /// Require the same original identity with diagnostic allocation custody.
    pub fn require_authored_index_with_allocation_owner(
        &self,
        reserve: &mut dyn FnMut(u64) -> Result<std::sync::Arc<dyn Send + Sync>>,
    ) -> Result<usize> {
        self.require_authored_index_core(&mut Some(reserve))
    }

    fn require_authored_index_core(
        &self,
        reserve: &mut AuthoredIdentityAllocationOwner<'_>,
    ) -> Result<usize> {
        match self.authored_index {
            Some(index) => Ok(index),
            None => Err(authored_identity_error(
                format_args!("prepared constraint compilation requires authored identities"),
                reserve,
            )?),
        }
    }
}

/// A query (`?- atom.`)
#[derive(Debug, Clone, PartialEq)]
pub struct Query {
    /// Query atom.
    pub atom: Atom,
}

/// Probabilistic engine selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbEngine {
    /// Exact inference via d-DNNF compilation.
    ExactDdnnf,
    /// Approximate inference via Monte Carlo sampling.
    Mc,
}

/// Probabilistic compilation caching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbCache {
    /// Enable circuit caching.
    On,
    /// Disable circuit caching.
    Off,
}

/// Epistemic semantics mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpistemicMode {
    /// Gelfond-1991-style compatibility semantics, selected by `g91`.
    G91,
    /// Founded Autoepistemic Equilibrium Logic.
    Faeel,
}

/// Monte Carlo sampling method selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbMethod {
    /// Rejection sampling.
    Rejection,
    /// Forceable evidence clamping.
    EvidenceClamping,
}

/// Magic-set rewrite mode for bound recursive deterministic queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagicSetsMode {
    /// Apply the rewrite when the compiler can prove the supported safe subset.
    Auto,
    /// Require the rewrite and fail with a typed diagnostic if it is unsafe.
    On,
    /// Disable magic-set rewriting.
    Off,
}

/// Compilation/evaluation directives (e.g., `#pragma ...`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Directives {
    /// Override for the probabilistic inference engine.
    pub prob_engine: Option<ProbEngine>,
    /// Override for circuit caching.
    pub prob_cache: Option<ProbCache>,
    /// Monte Carlo sample count.
    pub prob_samples: Option<usize>,
    /// Monte Carlo deterministic RNG seed.
    pub prob_seed: Option<u64>,
    /// Monte Carlo confidence level.
    pub prob_confidence: Option<f64>,
    /// Monte Carlo sampling method.
    pub prob_method: Option<ProbMethod>,
    /// Maximum nonmonotone MC iterations.
    pub prob_max_nonmonotone_iterations: Option<usize>,
    /// Maximum UDF recursion depth.
    pub max_recursion_depth: Option<u32>,
    /// Override for epistemic semantics.
    pub epistemic_mode: Option<EpistemicMode>,
    /// Magic-set rewrite mode.
    pub magic_sets: Option<MagicSetsMode>,
}

impl Directives {
    /// Names of the pragmas explicitly set on this program, using the
    /// source spelling (`#pragma <name> = ...`), in declaration-struct
    /// order.
    pub fn set_pragma_names(&self) -> Vec<&'static str> {
        // Destructure so adding a `Directives` field without extending this
        // list is a compile error, not a pragma that silently vanishes from
        // the ignored-import warnings.
        let Directives {
            prob_engine,
            prob_cache,
            prob_samples,
            prob_seed,
            prob_confidence,
            prob_method,
            prob_max_nonmonotone_iterations,
            max_recursion_depth,
            epistemic_mode,
            magic_sets,
        } = self;
        let mut names = Vec::new();
        if prob_engine.is_some() {
            names.push("prob_engine");
        }
        if prob_cache.is_some() {
            names.push("prob_cache");
        }
        if prob_samples.is_some() {
            names.push("prob_samples");
        }
        if prob_seed.is_some() {
            names.push("prob_seed");
        }
        if prob_confidence.is_some() {
            names.push("prob_confidence");
        }
        if prob_method.is_some() {
            names.push("prob_method");
        }
        if prob_max_nonmonotone_iterations.is_some() {
            names.push("prob_max_nonmonotone_iterations");
        }
        if max_recursion_depth.is_some() {
            names.push("max_recursion_depth");
        }
        if epistemic_mode.is_some() {
            names.push("epistemic_mode");
        }
        if magic_sets.is_some() {
            names.push("magic_sets");
        }
        names
    }

    /// Return the configured prob engine, defaulting to ExactDdnnf.
    pub fn prob_engine_or_default(&self) -> ProbEngine {
        self.prob_engine.unwrap_or(ProbEngine::ExactDdnnf)
    }

    /// Return the configured max recursion depth, defaulting to 1000.
    pub fn max_recursion_depth_or_default(&self) -> u32 {
        self.max_recursion_depth.unwrap_or(1000)
    }

    /// Return the configured epistemic mode, defaulting to FAEEL.
    pub fn epistemic_mode_or_default(&self) -> EpistemicMode {
        self.epistemic_mode.unwrap_or(EpistemicMode::Faeel)
    }

    /// Return the configured MC sample count, defaulting to 10000.
    pub fn prob_samples_or_default(&self) -> usize {
        self.prob_samples.unwrap_or(10000)
    }

    /// Return the configured MC seed, defaulting to 0.
    pub fn prob_seed_or_default(&self) -> u64 {
        self.prob_seed.unwrap_or(0)
    }

    /// Return the configured MC confidence, defaulting to 0.95.
    pub fn prob_confidence_or_default(&self) -> f64 {
        self.prob_confidence.unwrap_or(0.95)
    }

    /// Return the configured nonmonotone MC iteration cap, defaulting to 1024.
    pub fn prob_max_nonmonotone_iterations_or_default(&self) -> usize {
        self.prob_max_nonmonotone_iterations.unwrap_or(1024)
    }
}

/// A probabilistic fact (`p::atom.`)
#[derive(Debug, Clone, PartialEq)]
pub struct ProbFact {
    /// Probability weight.
    pub prob: f64,
    /// Ground atom.
    pub atom: Atom,
}

/// Neural predicate declaration
///
/// Neural predicates connect neural networks to probabilistic logic.
/// Syntax: `nn(network, [inputs], output, [labels]) :: pred(args).`
///
/// The neural network produces probability distributions over labels,
/// which become probabilistic facts in the logic program.
///
/// # Examples
/// ```text
/// nn(mnist_net, [X], Y, [0,1,2,3,4,5,6,7,8,9]) :: digit(X, Y).
/// nn(encoder, [Text], Embedding) :: encode(Text, Embedding).
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct NeuralPredDecl {
    /// Name of the registered neural network
    pub network: String,
    /// Input variable names (bind to tensor sources)
    pub inputs: Vec<String>,
    /// Output variable name
    pub output: String,
    /// Optional classification labels (for classification networks)
    /// If None, the network produces embeddings
    pub labels: Option<Vec<NeuralLabel>>,
    /// The predicate this neural network defines
    pub predicate: Atom,
}

/// A label in a neural predicate classification
///
/// Labels can be integers or symbols (identifiers).
#[derive(Debug, Clone, PartialEq)]
pub enum NeuralLabel {
    /// Integer label value.
    Integer(i64),
    /// Symbolic (string) label value.
    Symbol(String),
}

/// A learnable rule template parameterized by a named tensor mask.
/// Used for differentiable ILP — the mask selects which (body1, body2, head)
/// combinations are active during execution.
#[derive(Debug, Clone)]
pub struct LearnableRule {
    /// Name of the tensor mask controlling rule activation.
    pub mask_name: String,
    /// Head atom of the rule template.
    pub head: Atom,
    /// Body literals of the rule template.
    pub body: Vec<BodyLiteral>,
}

/// Annotated disjunction (`p1::a1; p2::a2.`)
#[derive(Debug, Clone, PartialEq)]
pub struct AnnotatedDisjunction {
    /// Disjunctive choices with their probability weights.
    pub choices: Vec<ProbFact>,
}

/// Evidence statement (`evidence(atom, true|false).`)
#[derive(Debug, Clone, PartialEq)]
pub struct Evidence {
    /// The observed atom.
    pub atom: Atom,
    /// Whether the atom is observed true or false.
    pub value: bool,
}

/// Probabilistic query statement (`query(atom).`)
#[derive(Debug, Clone, PartialEq)]
pub struct ProbQuery {
    /// The atom whose probability is being queried.
    pub atom: Atom,
}

/// Import statement: use module. or use module::{pred1, pred2}.
#[derive(Debug, Clone, PartialEq)]
pub struct UseDecl {
    /// Module path segments, e.g., ["utils", "math"]
    pub module_path: Vec<String>,
    /// Specific imports (None = import all public)
    pub imports: Option<Vec<String>>,
}

/// Domain declaration
#[derive(Debug, Clone, PartialEq)]
pub struct DomainDecl {
    /// Domain name.
    pub name: String,
    /// Scalar type for the domain.
    pub typ: ScalarType,
}

/// A type reference in source declarations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeRef {
    /// Built-in scalar type.
    Scalar(ScalarType),
    /// Domain alias resolved during semantic analysis.
    Domain(String),
    /// Finite homogeneous list type.
    List(Box<TypeRef>),
    /// Finite term type.
    Term,
    /// Finite compound term type.
    Compound,
    /// Static predicate reference type.
    PredRef,
}

/// Predicate declaration column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredColumn {
    /// Optional source-level column name.
    pub name: Option<String>,
    /// Column type reference.
    pub typ: TypeRef,
}

/// Predicate declaration
#[derive(Debug, Clone, PartialEq)]
pub struct PredDecl {
    /// Predicate name.
    pub name: String,
    /// Column types.
    pub types: Vec<TypeRef>,
    /// Declared columns, including optional names.
    pub columns: Vec<PredColumn>,
    /// Whether this predicate is module-private.
    pub is_private: bool,
}

impl PredDecl {
    /// Return the effective declared columns, including optional source names.
    ///
    /// Parsed declarations populate `columns`; callers constructing the AST
    /// directly may supply the equivalent unnamed schema through `types`.
    pub fn schema_columns(&self) -> Vec<PredColumn> {
        if self.columns.is_empty() {
            self.types
                .iter()
                .cloned()
                .map(|typ| PredColumn { name: None, typ })
                .collect()
        } else {
            self.columns.clone()
        }
    }

    /// Return the arity of the effective declared schema.
    pub fn arity(&self) -> usize {
        if self.columns.is_empty() {
            self.types.len()
        } else {
            self.columns.len()
        }
    }
}

/// An extent in a numerical function's public tensor signature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FunctionDimension {
    /// Exact positive extent.
    Fixed {
        /// Number of elements along this axis.
        size: usize,
    },
    /// Positions in an observed field with bidirectional visibility.
    SpatialPositions {
        /// Maximum admitted number of positions including global tokens.
        maximum: usize,
    },
    /// The complete causal sequence, with no implicit truncation.
    CausalSequence {
        /// Maximum admitted number of original tokens.
        maximum: usize,
    },
}

/// Element representation at a numerical function boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FunctionElement {
    /// Original vocabulary identifiers.
    U32,
    /// Brain floating point storage.
    Bf16,
    /// IEEE 754 binary32 values.
    F32,
}

/// Function argument/result type, shared by scalar and numerical definitions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FunctionType {
    /// An ordinary scalar value.
    Scalar {
        /// Scalar representation.
        scalar_type: ScalarType,
    },
    /// A dense tensor with an explicit element and extent contract.
    Tensor {
        /// Representation of each stored element.
        element: FunctionElement,
        /// Ordered dimensions, including any causal sequence axis.
        dimensions: Vec<FunctionDimension>,
    },
}

impl From<ScalarType> for FunctionType {
    fn from(scalar_type: ScalarType) -> Self {
        Self::Scalar { scalar_type }
    }
}

/// Function parameter with optional type annotation
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FuncParam {
    /// Parameter name.
    pub name: String,
    /// Optional type annotation.
    pub typ: Option<FunctionType>,
}

/// Conditional expression: if X < 0 then A else B
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CondExpr {
    /// Left side of condition
    pub cond_left: ArithExpr,
    /// Comparison operator
    pub cond_op: CompOp,
    /// Right side of condition
    pub cond_right: ArithExpr,
    /// Value if condition is true
    pub then_branch: Box<FuncBody>,
    /// Value if condition is false
    pub else_branch: Box<FuncBody>,
}

/// Function body in the common scalar, relational and numerical namespace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum FuncBody {
    /// Typed numerical operations and their shared physical parameter identities.
    Numerical(TensorProgram),
    /// Pure arithmetic expression: X * X
    Arithmetic(ArithExpr),
    /// Conditional expression: if X < 0 then ...
    Conditional(CondExpr),
    /// Predicate-based: P :- parent(X, P)
    Predicate {
        /// Result variable
        result: String,
        /// Body literals
        body: Vec<BodyLiteral>,
    },
}

/// User-defined function
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FuncDef {
    /// Function name
    pub name: String,
    /// Parameters
    pub params: Vec<FuncParam>,
    /// Optional return type annotation
    pub return_type: Option<FunctionType>,
    /// Function body
    pub body: FuncBody,
    /// Is this function private?
    pub is_private: bool,
}

/// A complete XLOG program
#[derive(Debug, Clone, Default)]
pub struct Program {
    /// Import declarations (`use ...`).
    pub imports: Vec<UseDecl>,
    /// User-defined function definitions.
    pub functions: Vec<FuncDef>,
    /// Domain declarations.
    pub domains: Vec<DomainDecl>,
    /// Predicate type declarations.
    pub predicates: Vec<PredDecl>,
    /// Rules and facts.
    pub rules: Vec<Rule>,
    /// Integrity constraints (`:- ...`).
    pub constraints: Vec<Constraint>,
    /// Number of integrity constraints in the authored source program.
    ///
    /// This is carried through transforms so sparse constraint subsets can
    /// validate their authored identities without being locally re-enumerated.
    pub authored_constraint_source_bound: Option<usize>,
    /// Queries (`?- ...`).
    pub queries: Vec<Query>,
    /// Probabilistic facts (`p::atom.`).
    pub prob_facts: Vec<ProbFact>,
    /// Annotated disjunctions.
    pub annotated_disjunctions: Vec<AnnotatedDisjunction>,
    /// Evidence statements.
    pub evidence: Vec<Evidence>,
    /// Probabilistic queries (`query(atom).`).
    pub prob_queries: Vec<ProbQuery>,
    /// Neural predicate declarations.
    pub neural_predicates: Vec<NeuralPredDecl>,
    /// Learnable rule templates (ILP).
    pub learnable_rules: Vec<LearnableRule>,
    /// Compilation directives.
    pub directives: Directives,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ProgramMergeReport {
    pub domains: Vec<ProgramMergeDisposition>,
    pub predicates: Vec<ProgramMergeDisposition>,
    pub functions: Vec<ProgramMergeDisposition>,
    pub rules: Vec<ProgramMergeDisposition>,
}

/// One outcome per source vector element, in source order. Target indices refer
/// to the destination vector after merging; coalescing never appends an object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ProgramMergeDisposition {
    Admitted {
        target_index: usize,
    },
    Coalesced {
        target_index: usize,
        ast_equal: bool,
    },
    Private,
    Unselected,
}

// Borrowed shape accounting for the same owned AST types. Inline enum/record
// fields are already included by their outer carrier; only heap children are
// added here. A Vec/String clone allocates its logical extent, not the source
// allocation's unused capacity.
pub(crate) trait AstHeapUnitSink {
    fn heap_unit(&mut self, bytes: usize) -> Result<()>;
}

pub(crate) struct AstAllocationSize<'a>(usize, Option<&'a mut dyn AstHeapUnitSink>);

impl<'a> AstAllocationSize<'a> {
    fn new(inline_bytes: usize) -> Self {
        Self(inline_bytes, None)
    }

    pub(crate) fn with_sink(sink: &'a mut dyn AstHeapUnitSink) -> Self {
        Self(0, Some(sink))
    }

    pub(crate) fn overflow() -> XlogError {
        XlogError::allocation_extent_overflow("AST")
    }

    fn add(&mut self, bytes: usize) -> Result<()> {
        self.0 = self.0.checked_add(bytes).ok_or_else(Self::overflow)?;
        Ok(())
    }

    fn heap(&mut self, bytes: usize) -> Result<()> {
        self.add(bytes)?;
        if bytes != 0 {
            if let Some(sink) = self.1.as_deref_mut() {
                sink.heap_unit(bytes)?;
            }
        }
        Ok(())
    }

    fn boxes<T>(&mut self, count: usize) -> Result<()> {
        for _ in 0..count {
            self.heap(std::mem::size_of::<T>())?;
        }
        Ok(())
    }

    fn vector<T>(&mut self, items: &[T]) -> Result<()> {
        self.heap(
            items
                .len()
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(Self::overflow)?,
        )
    }

    pub(crate) fn text(&mut self, text: &str) -> Result<()> {
        self.heap(text.len())
    }

    fn strings(&mut self, items: &[String]) -> Result<()> {
        self.vector(items)?;
        for item in items {
            self.text(item)?;
        }
        Ok(())
    }

    pub(crate) fn type_ref(&mut self, typ: &TypeRef) -> Result<()> {
        let mut current = typ;
        loop {
            match current {
                TypeRef::Domain(name) => return self.text(name),
                TypeRef::List(inner) => {
                    self.boxes::<TypeRef>(1)?;
                    current = inner;
                }
                TypeRef::Scalar(_) | TypeRef::Term | TypeRef::Compound | TypeRef::PredRef => {
                    return Ok(());
                }
            }
        }
    }

    pub(crate) fn term(&mut self, term: &Term) -> Result<()> {
        let mut stack = vec![term];
        while let Some(current) = stack.pop() {
            match current {
                Term::Variable(name) | Term::String(name) | Term::PredRef(name) => {
                    self.text(name)?;
                }
                Term::List(items) => {
                    self.vector(items)?;
                    for item in items.iter().rev() {
                        stack.push(item);
                    }
                }
                Term::Cons { head, tail } => {
                    self.boxes::<Term>(2)?;
                    stack.push(tail);
                    stack.push(head);
                }
                Term::Compound { functor, args } => {
                    self.text(functor)?;
                    self.vector(args)?;
                    for arg in args.iter().rev() {
                        stack.push(arg);
                    }
                }
                Term::Aggregate(aggregate) => self.text(&aggregate.variable)?,
                Term::Anonymous | Term::Integer(_) | Term::Float(_) | Term::Symbol(_) => {}
            }
        }
        Ok(())
    }

    pub(crate) fn atom(&mut self, atom: &Atom) -> Result<()> {
        self.text(&atom.predicate)?;
        self.vector(&atom.terms)?;
        for term in &atom.terms {
            self.term(term)?;
        }
        Ok(())
    }

    fn expression(&mut self, expression: &ArithExpr) -> Result<()> {
        let mut stack = vec![expression];
        while let Some(current) = stack.pop() {
            match current {
                ArithExpr::Variable(name) => self.text(name)?,
                ArithExpr::Integer(_) | ArithExpr::Float(_) => {}
                ArithExpr::Add(left, right)
                | ArithExpr::Sub(left, right)
                | ArithExpr::Mul(left, right)
                | ArithExpr::Div(left, right)
                | ArithExpr::Mod(left, right)
                | ArithExpr::Min(left, right)
                | ArithExpr::Max(left, right)
                | ArithExpr::Pow(left, right) => {
                    self.boxes::<ArithExpr>(2)?;
                    stack.push(right);
                    stack.push(left);
                }
                ArithExpr::Abs(inner) | ArithExpr::Cast(inner, _) => {
                    self.boxes::<ArithExpr>(1)?;
                    stack.push(inner);
                }
                ArithExpr::FuncCall { name, args } => {
                    self.text(name)?;
                    self.vector(args)?;
                    for arg in args.iter().rev() {
                        stack.push(arg);
                    }
                }
                ArithExpr::Conditional {
                    cond_left,
                    cond_right,
                    then_expr,
                    else_expr,
                    ..
                } => {
                    self.boxes::<ArithExpr>(4)?;
                    stack.push(else_expr);
                    stack.push(then_expr);
                    stack.push(cond_right);
                    stack.push(cond_left);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn body(&mut self, body: &[BodyLiteral]) -> Result<()> {
        self.vector(body)?;
        for literal in body {
            self.body_literal(literal)?;
        }
        Ok(())
    }

    pub(crate) fn body_literal(&mut self, literal: &BodyLiteral) -> Result<()> {
        match literal {
            BodyLiteral::Positive(atom) | BodyLiteral::Negated(atom) => self.atom(atom),
            BodyLiteral::Epistemic(literal) => self.atom(&literal.atom),
            BodyLiteral::Comparison(comparison) => {
                self.term(&comparison.left)?;
                self.term(&comparison.right)
            }
            BodyLiteral::IsExpr(expression) => {
                self.text(&expression.target)?;
                self.expression(&expression.expr)
            }
            BodyLiteral::Univ(univ) => {
                self.term(&univ.term)?;
                self.term(&univ.parts)
            }
        }
    }

    fn function_body(&mut self, body: &FuncBody) -> Result<()> {
        match body {
            FuncBody::Numerical(program) => {
                self.vector(&program.parameters)?;
                for parameter in &program.parameters {
                    self.text(&parameter.name)?;
                    self.vector(&parameter.shape)?;
                }
                self.vector(&program.operations)?;
                if let xlog_ir::tensor::TensorSignature::Pure { input_widths, .. } =
                    &program.signature
                {
                    self.vector(input_widths)?;
                }
                for operation in &program.operations {
                    use xlog_ir::tensor::TensorOperation as Op;
                    match operation {
                        Op::TokenIndicators { token_ids } => self.vector(token_ids)?,
                        Op::GatherColumns { indices, .. } | Op::Stack { inputs: indices } => {
                            self.vector(indices)?
                        }
                        Op::Call {
                            function,
                            arguments,
                        } => {
                            self.text(function)?;
                            self.vector(arguments)?;
                        }
                        Op::Scan { function, .. } => self.text(function)?,
                        _ => {}
                    }
                }
                Ok(())
            }
            FuncBody::Arithmetic(expression) => self.expression(expression),
            FuncBody::Conditional(condition) => {
                self.expression(&condition.cond_left)?;
                self.expression(&condition.cond_right)?;
                self.boxes::<FuncBody>(2)?;
                self.function_body(&condition.then_branch)?;
                self.function_body(&condition.else_branch)
            }
            FuncBody::Predicate { result, body } => {
                self.text(result)?;
                self.body(body)
            }
        }
    }

    pub(crate) fn import(&mut self, import: &UseDecl) -> Result<()> {
        self.strings(&import.module_path)?;
        if let Some(imports) = &import.imports {
            self.strings(imports)?;
        }
        Ok(())
    }

    pub(crate) fn function(&mut self, function: &FuncDef) -> Result<()> {
        self.text(&function.name)?;
        self.vector(&function.params)?;
        for parameter in &function.params {
            self.text(&parameter.name)?;
            if let Some(FunctionType::Tensor { dimensions, .. }) = &parameter.typ {
                self.vector(dimensions)?;
            }
        }
        if let Some(FunctionType::Tensor { dimensions, .. }) = &function.return_type {
            self.vector(dimensions)?;
        }
        self.function_body(&function.body)
    }

    fn predicate(&mut self, predicate: &PredDecl) -> Result<()> {
        self.text(&predicate.name)?;
        self.vector(&predicate.types)?;
        for typ in &predicate.types {
            self.type_ref(typ)?;
        }
        self.vector(&predicate.columns)?;
        for column in &predicate.columns {
            if let Some(name) = &column.name {
                self.text(name)?;
            }
            self.type_ref(&column.typ)?;
        }
        Ok(())
    }

    pub(crate) fn rule(&mut self, rule: &Rule) -> Result<()> {
        self.atom(&rule.head)?;
        self.body(&rule.body)
    }

    pub(crate) fn neural_metadata(&mut self, neural: &NeuralPredDecl) -> Result<()> {
        self.text(&neural.network)?;
        self.strings(&neural.inputs)?;
        self.text(&neural.output)?;
        if let Some(labels) = &neural.labels {
            self.vector(labels)?;
            for label in labels {
                if let NeuralLabel::Symbol(text) = label {
                    self.text(text)?;
                }
            }
        }
        Ok(())
    }
}

impl Term {
    /// Owned term geometry for a reservation before the original clone.
    pub fn owned_allocation_bytes(&self) -> Result<u64> {
        let mut size = AstAllocationSize::new(std::mem::size_of::<Self>());
        size.term(self)?;
        u64::try_from(size.0).map_err(|_| AstAllocationSize::overflow())
    }
}

impl Atom {
    /// Owned atom geometry for a reservation before the original clone.
    pub fn owned_allocation_bytes(&self) -> Result<u64> {
        let mut size = AstAllocationSize::new(std::mem::size_of::<Self>());
        size.atom(self)?;
        u64::try_from(size.0).map_err(|_| AstAllocationSize::overflow())
    }
}

impl ArithExpr {
    /// Owned expression geometry for a reservation before the original clone.
    pub fn owned_allocation_bytes(&self) -> Result<u64> {
        let mut size = AstAllocationSize::new(std::mem::size_of::<Self>());
        size.expression(self)?;
        u64::try_from(size.0).map_err(|_| AstAllocationSize::overflow())
    }
}

impl TypeRef {
    /// Owned type geometry for a reservation before the original clone.
    pub fn owned_allocation_bytes(&self) -> Result<u64> {
        let mut size = AstAllocationSize::new(std::mem::size_of::<Self>());
        size.type_ref(self)?;
        u64::try_from(size.0).map_err(|_| AstAllocationSize::overflow())
    }
}

impl BodyLiteral {
    /// Owned literal geometry for a reservation before the original clone.
    pub fn owned_allocation_bytes(&self) -> Result<u64> {
        let mut size = AstAllocationSize::new(0);
        size.body(std::slice::from_ref(self))?;
        u64::try_from(size.0).map_err(|_| AstAllocationSize::overflow())
    }
}

impl FuncBody {
    /// Owned function-body geometry for an original expansion task.
    pub fn owned_allocation_bytes(&self) -> Result<u64> {
        let mut size = AstAllocationSize::new(std::mem::size_of::<Self>());
        size.function_body(self)?;
        u64::try_from(size.0).map_err(|_| AstAllocationSize::overflow())
    }
}

impl FuncDef {
    /// Construct the typed public entry point of a causal numerical program.
    /// The body is retained here, rather than copied into a separate registry.
    pub fn numerical(name: String, program: TensorProgram) -> Result<Self> {
        let (params, result) =
            Self::numerical_types(&program.signature, program.vocabulary, program.max_context)?;
        let definition = Self {
            name,
            params,
            return_type: Some(result),
            body: FuncBody::Numerical(program),
            is_private: false,
        };
        definition.validate_numerical()?;
        Ok(definition)
    }

    /// Canonical formal inputs and result for a numerical signature, before a
    /// body is authored. Acquisition uses the same ABI as registration.
    pub fn numerical_types(
        signature: &xlog_ir::tensor::TensorSignature,
        vocabulary: usize,
        max_context: usize,
    ) -> Result<(Vec<FuncParam>, FunctionType)> {
        use xlog_ir::tensor::TensorSignature;
        let tensor = |rows, width| FunctionType::Tensor {
            element: FunctionElement::F32,
            dimensions: vec![rows, FunctionDimension::Fixed { size: width }],
        };
        let sequence = if matches!(signature, TensorSignature::Spatial { .. }) {
            FunctionDimension::SpatialPositions {
                maximum: max_context,
            }
        } else {
            FunctionDimension::CausalSequence {
                maximum: max_context,
            }
        };
        let one = FunctionDimension::Fixed { size: 1 };
        let mut params = Vec::new();
        if matches!(
            signature,
            TensorSignature::Decoder | TensorSignature::Causal { .. }
        ) {
            params.push(FuncParam {
                name: "tokens".into(),
                typ: Some(FunctionType::Tensor {
                    element: FunctionElement::U32,
                    dimensions: vec![sequence.clone()],
                }),
            });
        }
        let result = match signature {
            TensorSignature::Observations {
                input_widths,
                output_width,
                ..
            }
            | TensorSignature::Spatial {
                input_widths,
                output_width,
            } => {
                for (id, &width) in input_widths.iter().enumerate() {
                    params.push(FuncParam {
                        name: format!("observation_{id}"),
                        typ: Some(tensor(sequence.clone(), width)),
                    });
                }
                if let TensorSignature::Observations { output_rows, .. } = signature {
                    params.push(FuncParam {
                        name: "prediction_position".into(),
                        typ: Some(ScalarType::U32.into()),
                    });
                    tensor(
                        FunctionDimension::Fixed { size: *output_rows },
                        *output_width,
                    )
                } else {
                    tensor(sequence, *output_width)
                }
            }
            TensorSignature::Decoder => {
                params.push(FuncParam {
                    name: "prediction_position".into(),
                    typ: Some(ScalarType::U32.into()),
                });
                tensor(one, vocabulary)
            }
            TensorSignature::Causal {
                input_width,
                output_width,
            }
            | TensorSignature::Recurrent {
                input_width,
                output_width,
            } => {
                params.push(FuncParam {
                    name: "hidden".into(),
                    typ: Some(tensor(sequence.clone(), *input_width)),
                });
                tensor(sequence, *output_width)
            }
            TensorSignature::Pure {
                input_widths,
                output_width,
            } => {
                for (id, &width) in input_widths.iter().enumerate() {
                    params.push(FuncParam {
                        name: format!("argument_{id}"),
                        typ: Some(tensor(one.clone(), width)),
                    });
                }
                tensor(one, *output_width)
            }
        };
        signature.arguments(1)?;
        signature.output(1, vocabulary)?;
        Ok((params, result))
    }

    pub(crate) fn validate_numerical(&self) -> Result<()> {
        let FuncBody::Numerical(program) = &self.body else {
            return Ok(());
        };
        let (params, result) =
            Self::numerical_types(&program.signature, program.vocabulary, program.max_context)?;
        let mut names = std::collections::HashSet::new();
        if self.name.is_empty()
            || self.params.len() != params.len()
            || self.params.iter().zip(params).any(|(actual, expected)| {
                actual.name.is_empty() || !names.insert(&actual.name) || actual.typ != expected.typ
            })
            || self.return_type.as_ref() != Some(&result)
            || program.operations.is_empty()
            || program.output >= program.operations.len()
            || program.max_context == 0
            || program.vocabulary == 0
        {
            return Err(XlogError::Compilation(format!(
                "numerical function {} has an inconsistent signature or body",
                self.name
            )));
        }
        Ok(())
    }

    /// Original function clone geometry, including parameter names and body.
    pub fn owned_allocation_bytes(&self) -> Result<u64> {
        let mut size = AstAllocationSize::new(std::mem::size_of::<Self>());
        size.function(self)?;
        u64::try_from(size.0).map_err(|_| AstAllocationSize::overflow())
    }
}

impl Rule {
    /// Original rule clone geometry for stage-owned compilation.
    pub fn owned_allocation_bytes(&self) -> Result<u64> {
        let mut size = AstAllocationSize::new(std::mem::size_of::<Self>());
        size.rule(self)?;
        u64::try_from(size.0).map_err(|_| AstAllocationSize::overflow())
    }
}

impl Program {
    /// Acquire each physical clone allocation under the original authority,
    /// then perform the original clone once. The inline Program header is not
    /// a heap allocation, and caller-owned receipts are not replaced here.
    pub(crate) fn clone_with_allocation_custody(
        &self,
        scope: &mut xlog_core::CompilationAllocationScope<'_>,
    ) -> Result<crate::program_custody::RetainedProgram> {
        let custody = crate::program_custody::ProgramAllocationCustody::for_clone(self, scope)?;
        Ok(crate::program_custody::RetainedProgram {
            value: self.clone(),
            custody,
        })
    }

    /// Actual owned geometry of this AST, for reservation before an original
    /// clone. This does not validate, normalize, or admit the program.
    pub fn owned_allocation_bytes(&self) -> Result<u64> {
        let mut size = AstAllocationSize::new(std::mem::size_of::<Self>());
        size.vector(&self.imports)?;
        for import in &self.imports {
            size.import(import)?;
        }
        size.vector(&self.functions)?;
        for function in &self.functions {
            size.function(function)?;
        }
        size.vector(&self.domains)?;
        for domain in &self.domains {
            size.text(&domain.name)?;
        }
        size.vector(&self.predicates)?;
        for predicate in &self.predicates {
            size.predicate(predicate)?;
        }
        size.vector(&self.rules)?;
        for rule in &self.rules {
            size.rule(rule)?;
        }
        size.vector(&self.constraints)?;
        for constraint in &self.constraints {
            size.body(&constraint.body)?;
        }
        size.vector(&self.queries)?;
        for query in &self.queries {
            size.atom(&query.atom)?;
        }
        size.vector(&self.prob_facts)?;
        for fact in &self.prob_facts {
            size.atom(&fact.atom)?;
        }
        size.vector(&self.annotated_disjunctions)?;
        for disjunction in &self.annotated_disjunctions {
            size.vector(&disjunction.choices)?;
            for fact in &disjunction.choices {
                size.atom(&fact.atom)?;
            }
        }
        size.vector(&self.evidence)?;
        for evidence in &self.evidence {
            size.atom(&evidence.atom)?;
        }
        size.vector(&self.prob_queries)?;
        for query in &self.prob_queries {
            size.atom(&query.atom)?;
        }
        size.vector(&self.neural_predicates)?;
        for neural in &self.neural_predicates {
            size.neural_metadata(neural)?;
            size.atom(&neural.predicate)?;
        }
        size.vector(&self.learnable_rules)?;
        for rule in &self.learnable_rules {
            size.text(&rule.mask_name)?;
            size.atom(&rule.head)?;
            size.body(&rule.body)?;
        }
        u64::try_from(size.0).map_err(|_| AstAllocationSize::overflow())
    }

    /// Create an empty program.
    pub fn new() -> Self {
        Self::default()
    }

    /// All declared and atom-referenced relation signatures in the native AST.
    /// This traversal establishes the shared extraction and dependency-graph
    /// universe. Repeated signatures are retained for arity validation.
    pub(crate) fn relation_signatures(&self) -> impl Iterator<Item = (&str, usize)> {
        let atoms = self
            .rules
            .iter()
            .flat_map(|rule| {
                std::iter::once(&rule.head).chain(rule.body.iter().filter_map(BodyLiteral::atom))
            })
            .chain(
                self.constraints
                    .iter()
                    .flat_map(|constraint| constraint.body.iter().filter_map(BodyLiteral::atom)),
            )
            .chain(self.queries.iter().map(|query| &query.atom))
            .chain(self.prob_facts.iter().map(|fact| &fact.atom))
            .chain(
                self.annotated_disjunctions
                    .iter()
                    .flat_map(|disjunction| disjunction.choices.iter().map(|choice| &choice.atom)),
            )
            .chain(self.evidence.iter().map(|evidence| &evidence.atom))
            .chain(self.prob_queries.iter().map(|query| &query.atom))
            .chain(
                self.neural_predicates
                    .iter()
                    .map(|declaration| &declaration.predicate),
            )
            .chain(self.learnable_rules.iter().flat_map(|rule| {
                std::iter::once(&rule.head).chain(rule.body.iter().filter_map(BodyLiteral::atom))
            }));
        self.predicates
            .iter()
            .map(|declaration| (declaration.name.as_str(), declaration.arity()))
            .chain(atoms.map(|atom| (atom.predicate.as_str(), atom.terms.len())))
    }

    /// Assign or validate stable authored identities before any program transforms.
    pub fn prepare_authored_constraint_identity(
        &mut self,
        authored_source_constraint_count: usize,
    ) -> Result<()> {
        self.prepare_authored_constraint_identity_core(authored_source_constraint_count, &mut None)
    }

    fn prepare_authored_constraint_identity_core(
        &mut self,
        authored_source_constraint_count: usize,
        reserve: &mut AuthoredIdentityAllocationOwner<'_>,
    ) -> Result<()> {
        if let Some(existing_bound) = self.authored_constraint_source_bound {
            if existing_bound != authored_source_constraint_count {
                return Err(authored_identity_error(
                    format_args!("authored constraint source bound {existing_bound} does not match requested bound {authored_source_constraint_count}"),
                    reserve,
                )?);
            }
        }

        let assigned = self
            .constraints
            .iter()
            .filter(|constraint| constraint.authored_index.is_some())
            .count();

        if assigned == 0 {
            if self.constraints.len() != authored_source_constraint_count {
                return Err(authored_identity_error(
                    format_args!(
                        "unassigned constraint count {} does not match authored source bound {}",
                        self.constraints.len(),
                        authored_source_constraint_count
                    ),
                    reserve,
                )?);
            }
            for (authored_index, constraint) in self.constraints.iter_mut().enumerate() {
                constraint.authored_index = Some(authored_index);
            }
            self.authored_constraint_source_bound = Some(authored_source_constraint_count);
            return Ok(());
        }

        if assigned != self.constraints.len() {
            return Err(authored_identity_error(
                format_args!("mixed assigned and unassigned authored constraint identities"),
                reserve,
            )?);
        }

        let _seen_receipt = match reserve.as_deref_mut() {
            Some(reserve) if !self.constraints.is_empty() => Some(reserve(
                crate::compile::hash_allocation_bytes::<usize, ()>(self.constraints.len())?,
            )?),
            _ => None,
        };
        let mut seen = std::collections::HashSet::with_capacity(self.constraints.len());
        for constraint in &self.constraints {
            let authored_index = constraint
                .authored_index
                .expect("all constraint identities were checked as assigned");
            if authored_index >= authored_source_constraint_count {
                return Err(authored_identity_error(
                    format_args!("authored constraint index {authored_index} is outside source bound {authored_source_constraint_count}"),
                    reserve,
                )?);
            }
            if !seen.insert(authored_index) {
                return Err(authored_identity_error(
                    format_args!("duplicate authored constraint index {authored_index}"),
                    reserve,
                )?);
            }
        }
        self.authored_constraint_source_bound = Some(authored_source_constraint_count);
        Ok(())
    }

    /// Assign dense authored identities at the outer full-program boundary.
    pub fn prepare_authored_constraint_identity_at_root(&mut self) -> Result<()> {
        let authored_source_constraint_count = self.constraints.len();
        self.prepare_authored_constraint_identity(authored_source_constraint_count)
    }

    /// Prepare the same root identities with original temporary allocation custody.
    pub fn prepare_authored_constraint_identity_at_root_with_allocation_owner(
        &mut self,
        reserve: &mut dyn FnMut(u64) -> Result<std::sync::Arc<dyn Send + Sync>>,
    ) -> Result<()> {
        let authored_source_constraint_count = self.constraints.len();
        self.prepare_authored_constraint_identity_core(
            authored_source_constraint_count,
            &mut Some(reserve),
        )
    }

    /// Validate identities on a program already prepared at the outer boundary.
    pub fn validate_prepared_authored_constraint_identity(&self) -> Result<()> {
        self.validate_prepared_authored_constraint_identity_core(&mut None)
    }

    /// Validate the same original identities with temporary allocation custody.
    pub fn validate_prepared_authored_constraint_identity_with_allocation_owner(
        &self,
        reserve: &mut dyn FnMut(u64) -> Result<std::sync::Arc<dyn Send + Sync>>,
    ) -> Result<()> {
        self.validate_prepared_authored_constraint_identity_core(&mut Some(reserve))
    }

    fn validate_prepared_authored_constraint_identity_core(
        &self,
        reserve: &mut AuthoredIdentityAllocationOwner<'_>,
    ) -> Result<()> {
        if self.constraints.is_empty() && self.authored_constraint_source_bound.is_none() {
            return Ok(());
        }
        let authored_source_constraint_count = match self.authored_constraint_source_bound {
            Some(count) => count,
            None => return Err(authored_identity_error(
                format_args!("prepared constraint compilation requires authored identities and a source bound"),
                reserve,
            )?),
        };
        if self
            .constraints
            .iter()
            .any(|constraint| constraint.authored_index.is_none())
        {
            return Err(authored_identity_error(
                format_args!("prepared constraint compilation requires authored identities"),
                reserve,
            )?);
        }

        let _seen_receipt = match reserve.as_deref_mut() {
            Some(reserve) if !self.constraints.is_empty() => Some(reserve(
                crate::compile::hash_allocation_bytes::<usize, ()>(self.constraints.len())?,
            )?),
            _ => None,
        };
        let mut seen = std::collections::HashSet::with_capacity(self.constraints.len());
        for constraint in &self.constraints {
            let authored_index = constraint
                .authored_index
                .expect("all prepared constraint identities were checked as assigned");
            if authored_index >= authored_source_constraint_count {
                return Err(authored_identity_error(
                    format_args!("authored constraint index {authored_index} is outside source bound {authored_source_constraint_count}"),
                    reserve,
                )?);
            }
            if !seen.insert(authored_index) {
                return Err(authored_identity_error(
                    format_args!("duplicate authored constraint index {authored_index}"),
                    reserve,
                )?);
            }
        }
        Ok(())
    }

    /// Iterate over ground facts (rules with empty bodies).
    pub fn facts(&self) -> impl Iterator<Item = &Rule> {
        self.rules.iter().filter(|r| r.is_fact())
    }

    /// Iterate over proper rules (non-fact rules with bodies).
    pub fn proper_rules(&self) -> impl Iterator<Item = &Rule> {
        self.rules.iter().filter(|r| !r.is_fact())
    }

    /// Collect the set of predicate names defined (appearing as rule heads).
    pub fn defined_predicates(&self) -> Vec<&str> {
        self.rules
            .iter()
            .map(|r| r.head.predicate.as_str())
            .collect::<std::collections::HashSet<_>>()
            .into_iter()
            .collect()
    }

    /// Returns true if this program uses probabilistic features.
    pub fn is_probabilistic_profile(&self) -> bool {
        !self.prob_facts.is_empty()
            || !self.annotated_disjunctions.is_empty()
            || !self.evidence.is_empty()
            || !self.prob_queries.is_empty()
            || self.directives.prob_engine.is_some()
            || self.directives.prob_cache.is_some()
            || self.directives.prob_samples.is_some()
            || self.directives.prob_seed.is_some()
            || self.directives.prob_confidence.is_some()
            || self.directives.prob_method.is_some()
            || self.directives.prob_max_nonmonotone_iterations.is_some()
    }

    /// Return the probabilistic engine (from directives, or the default).
    pub fn prob_engine(&self) -> ProbEngine {
        self.directives.prob_engine_or_default()
    }

    /// Merge another program's exports into this program.
    /// Used for importing modules - adds predicates, functions, rules from the imported module.
    /// Only merges public items (private items are not exported).
    ///
    /// # Arguments
    /// * `other` - The program to merge from
    /// * `imported_items` - Optional set of specific items to import. If None, imports all public items.
    pub fn merge_from(
        &mut self,
        other: &Program,
        imported_items: Option<&std::collections::HashSet<String>>,
    ) {
        self.merge_from_with_report(other, imported_items);
    }

    pub(crate) fn merge_from_with_report(
        &mut self,
        other: &Program,
        imported_items: Option<&std::collections::HashSet<String>>,
    ) -> ProgramMergeReport {
        use std::collections::HashSet;

        let mut report = ProgramMergeReport::default();

        // Track which predicates are private in the source
        let private_preds: HashSet<&str> = other
            .predicates
            .iter()
            .filter(|p| p.is_private)
            .map(|p| p.name.as_str())
            .collect();

        // Merge predicate declarations (only public ones)
        for pred in &other.predicates {
            if pred.is_private {
                report.predicates.push(ProgramMergeDisposition::Private);
                continue;
            }
            // Check if this is in the import list (if specified)
            if let Some(items) = imported_items {
                if !items.contains(&pred.name) {
                    report.predicates.push(ProgramMergeDisposition::Unselected);
                    continue;
                }
            }
            // Avoid duplicate declarations
            if let Some(target_index) = self.predicates.iter().position(|p| p.name == pred.name) {
                report.predicates.push(ProgramMergeDisposition::Coalesced {
                    target_index,
                    ast_equal: self.predicates[target_index] == *pred,
                });
            } else {
                report.predicates.push(ProgramMergeDisposition::Admitted {
                    target_index: self.predicates.len(),
                });
                self.predicates.push(pred.clone());
            }
        }

        // Merge functions (only public ones)
        for func in &other.functions {
            if func.is_private {
                report.functions.push(ProgramMergeDisposition::Private);
                continue;
            }
            if let Some(items) = imported_items {
                if !items.contains(&func.name) {
                    report.functions.push(ProgramMergeDisposition::Unselected);
                    continue;
                }
            }
            // Avoid duplicate functions
            if let Some(target_index) = self.functions.iter().position(|f| f.name == func.name) {
                report.functions.push(ProgramMergeDisposition::Coalesced {
                    target_index,
                    ast_equal: self.functions[target_index] == *func,
                });
            } else {
                report.functions.push(ProgramMergeDisposition::Admitted {
                    target_index: self.functions.len(),
                });
                self.functions.push(func.clone());
            }
        }

        // Merge rules (facts and rules for public predicates)
        for rule in &other.rules {
            // Skip if the head predicate is private
            if private_preds.contains(rule.head.predicate.as_str()) {
                report.rules.push(ProgramMergeDisposition::Private);
                continue;
            }
            // Check import list for facts/rules
            if let Some(items) = imported_items {
                if !items.contains(&rule.head.predicate) {
                    report.rules.push(ProgramMergeDisposition::Unselected);
                    continue;
                }
            }
            if let Some(target_index) = self.rules.iter().position(|existing| existing == rule) {
                report.rules.push(ProgramMergeDisposition::Coalesced {
                    target_index,
                    ast_equal: true,
                });
            } else {
                report.rules.push(ProgramMergeDisposition::Admitted {
                    target_index: self.rules.len(),
                });
                self.rules.push(rule.clone());
            }
        }

        // Merge domains
        for domain in &other.domains {
            if let Some(target_index) = self.domains.iter().position(|d| d.name == domain.name) {
                report.domains.push(ProgramMergeDisposition::Coalesced {
                    target_index,
                    ast_equal: self.domains[target_index] == *domain,
                });
            } else {
                report.domains.push(ProgramMergeDisposition::Admitted {
                    target_index: self.domains.len(),
                });
                self.domains.push(domain.clone());
            }
        }

        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_directives_set_pragma_names() {
        let mut directives = Directives::default();
        assert!(directives.set_pragma_names().is_empty());

        directives.prob_seed = Some(7);
        directives.magic_sets = Some(MagicSetsMode::Auto);
        assert_eq!(
            directives.set_pragma_names(),
            vec!["prob_seed", "magic_sets"]
        );
    }

    #[test]
    fn test_directives_set_pragma_names_covers_all_ten_pragmas() {
        let directives = Directives {
            prob_engine: Some(ProbEngine::Mc),
            prob_cache: Some(ProbCache::On),
            prob_samples: Some(20000),
            prob_seed: Some(7),
            prob_confidence: Some(0.9),
            prob_method: Some(ProbMethod::Rejection),
            prob_max_nonmonotone_iterations: Some(64),
            max_recursion_depth: Some(100),
            epistemic_mode: Some(EpistemicMode::G91),
            magic_sets: Some(MagicSetsMode::Auto),
        };
        assert_eq!(
            directives.set_pragma_names(),
            vec![
                "prob_engine",
                "prob_cache",
                "prob_samples",
                "prob_seed",
                "prob_confidence",
                "prob_method",
                "prob_max_nonmonotone_iterations",
                "max_recursion_depth",
                "epistemic_mode",
                "magic_sets",
            ]
        );
    }

    #[test]
    fn test_term_variable() {
        let term = Term::Variable("X".to_string());
        assert!(term.is_variable());
        assert!(!term.is_constant());
    }

    #[test]
    fn test_term_constant() {
        let term = Term::Integer(42);
        assert!(!term.is_variable());
        assert!(term.is_constant());
    }

    #[test]
    fn test_atom_arity() {
        let atom = Atom {
            predicate: "edge".to_string(),
            terms: vec![Term::Integer(1), Term::Integer(2)],
        };
        assert_eq!(atom.arity(), 2);
    }

    #[test]
    fn test_atom_variables() {
        let atom = Atom {
            predicate: "edge".to_string(),
            terms: vec![Term::Variable("X".to_string()), Term::Integer(2)],
        };
        let vars = atom.variables();
        assert_eq!(vars, vec!["X"]);
    }

    #[test]
    fn predicate_declaration_uses_its_effective_schema_representation() {
        let types_only = PredDecl {
            name: "types_only".to_string(),
            types: vec![TypeRef::Scalar(ScalarType::U64)],
            columns: vec![],
            is_private: false,
        };
        assert_eq!(types_only.arity(), 1);
        assert_eq!(
            types_only.schema_columns(),
            vec![PredColumn {
                name: None,
                typ: TypeRef::Scalar(ScalarType::U64),
            }]
        );

        let columns_only = PredDecl {
            name: "columns_only".to_string(),
            types: vec![],
            columns: vec![PredColumn {
                name: Some("value".to_string()),
                typ: TypeRef::Scalar(ScalarType::Symbol),
            }],
            is_private: false,
        };
        assert_eq!(columns_only.arity(), 1);
        assert_eq!(
            columns_only.schema_columns(),
            vec![PredColumn {
                name: Some("value".to_string()),
                typ: TypeRef::Scalar(ScalarType::Symbol),
            }]
        );
    }

    #[test]
    fn test_rule_is_fact() {
        let fact = Rule {
            head: Atom {
                predicate: "edge".to_string(),
                terms: vec![Term::Integer(1), Term::Integer(2)],
            },
            body: vec![],
        };
        assert!(fact.is_fact());
    }

    #[test]
    fn test_rule_has_negation() {
        let rule = Rule {
            head: Atom {
                predicate: "isolated".to_string(),
                terms: vec![Term::Variable("X".to_string())],
            },
            body: vec![
                BodyLiteral::Positive(Atom {
                    predicate: "node".to_string(),
                    terms: vec![Term::Variable("X".to_string())],
                }),
                BodyLiteral::Negated(Atom {
                    predicate: "edge".to_string(),
                    terms: vec![
                        Term::Variable("X".to_string()),
                        Term::Variable("Y".to_string()),
                    ],
                }),
            ],
        };
        assert!(rule.has_negation());
    }

    #[test]
    fn test_program_facts() {
        let mut program = Program::new();
        program.rules.push(Rule {
            head: Atom {
                predicate: "edge".to_string(),
                terms: vec![Term::Integer(1), Term::Integer(2)],
            },
            body: vec![],
        });
        program.rules.push(Rule {
            head: Atom {
                predicate: "reach".to_string(),
                terms: vec![
                    Term::Variable("X".to_string()),
                    Term::Variable("Y".to_string()),
                ],
            },
            body: vec![BodyLiteral::Positive(Atom {
                predicate: "edge".to_string(),
                terms: vec![
                    Term::Variable("X".to_string()),
                    Term::Variable("Y".to_string()),
                ],
            })],
        });
        assert_eq!(program.facts().count(), 1);
        assert_eq!(program.proper_rules().count(), 1);
    }

    #[test]
    fn test_arith_expr_structure() {
        let expr = ArithExpr::Add(
            Box::new(ArithExpr::Variable("X".to_string())),
            Box::new(ArithExpr::Integer(1)),
        );
        assert!(matches!(expr, ArithExpr::Add(_, _)));
    }

    #[test]
    fn test_is_expr_structure() {
        let is_expr = IsExpr {
            target: "Z".to_string(),
            expr: ArithExpr::Variable("Y".to_string()),
        };
        assert_eq!(is_expr.target, "Z");
    }
}
