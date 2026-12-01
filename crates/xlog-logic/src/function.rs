//! Function registry and validation for user-defined functions.

use crate::ast::{ArithExpr, BodyLiteral, CompOp, CondExpr, FuncBody, FuncDef, Program};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use xlog_ir::tensor::TensorProgram;

mod numerical;

/// Errors related to functions
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum FunctionError {
    /// A numerical body's declared signature disagrees with its actual program.
    InvalidNumericalDefinition {
        /// Original validation failure.
        cause: Arc<xlog_core::XlogError>,
    },
    /// Tensor-valued functions require numerical invocation, not scalar expansion.
    NumericalBodyRequiresTensorInvocation {
        /// Function called in a scalar expression.
        name: String,
    },
    /// The original compiler allocation owner refused a reached allocation.
    AllocationRejected {
        /// Underlying allocation refusal error.
        cause: Arc<xlog_core::XlogError>,
    },
    /// Duplicate function definition
    DuplicateDefinition {
        /// Function name that was defined more than once.
        name: String,
    },
    /// Recursive function without base case
    RecursionWithoutBaseCase {
        /// Recursive function missing a terminating branch.
        name: String,
    },
    /// Undefined function called
    UndefinedFunction {
        /// Function name that could not be resolved.
        name: String,
    },
    /// Maximum recursion depth exceeded
    MaxRecursionDepth {
        /// Function name whose expansion exceeded the recursion limit.
        name: String,
        /// Maximum recursion depth that was reached.
        depth: u32,
    },
    /// Function name conflicts with predicate
    NameConflict {
        /// Name reused by both a function and a predicate.
        name: String,
    },
    /// Function call supplied the wrong number of arguments.
    ArityMismatch {
        /// Function being called.
        name: String,
        /// Declared parameter count.
        expected: usize,
        /// Supplied argument count.
        received: usize,
    },
    /// A predicate body was expanded without an ordinary rule or constraint body.
    PredicateBodyRequiresRuleContext {
        /// Predicate-bodied function being called.
        name: String,
    },
    /// A non-term arithmetic argument cannot occupy a predicate-body term position.
    UnsupportedPredicateTermArgument {
        /// Predicate-bodied function being called.
        name: String,
        /// Parameter used in a term position.
        parameter: String,
    },
    /// A predicate-bodied call appeared in a conditional result branch.
    PredicateCallInConditionalBranch {
        /// Predicate-bodied function being called.
        name: String,
    },
    /// A non-variable argument was substituted into an `is` target.
    InvalidPredicateBindingTarget {
        /// Predicate-bodied function being called.
        name: String,
        /// Parameter used as the binding target.
        parameter: String,
    },
}

impl std::fmt::Display for FunctionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FunctionError::InvalidNumericalDefinition { cause } => std::fmt::Display::fmt(cause.as_ref(), f),
            FunctionError::NumericalBodyRequiresTensorInvocation { name } => write!(f, "numerical function `{name}` requires tensor arguments and a numerical execution entry point"),
            FunctionError::AllocationRejected { cause } => std::fmt::Display::fmt(cause.as_ref(),f),
            FunctionError::DuplicateDefinition { name } => {
                write!(f, "error[E0501]: duplicate function definition `{}`", name)
            }
            FunctionError::RecursionWithoutBaseCase { name } => {
                writeln!(
                    f,
                    "error[E0502]: recursive function `{}` without base case",
                    name
                )?;
                write!(
                    f,
                    "  = help: use conditional form: `if <condition> then <base> else <recursive>`"
                )
            }
            FunctionError::UndefinedFunction { name } => {
                write!(f, "error[E0503]: undefined function `{}`", name)
            }
            FunctionError::MaxRecursionDepth { name, depth } => {
                write!(
                    f,
                    "error[E0504]: maximum recursion depth ({}) exceeded in function `{}`",
                    depth, name
                )
            }
            FunctionError::NameConflict { name } => {
                write!(
                    f,
                    "error[E0505]: `{}` is already defined as a predicate",
                    name
                )
            }
            FunctionError::ArityMismatch {
                name,
                expected,
                received,
            } => {
                let argument = if *expected == 1 { "argument" } else { "arguments" };
                write!(
                    f,
                    "error[E0508]: function `{name}` expects {expected} {argument} but received {received}"
                )
            }
            FunctionError::PredicateBodyRequiresRuleContext { name } => write!(
                f,
                "error[E0509]: predicate-bodied function `{name}` requires a surrounding rule or constraint body"
            ),
            FunctionError::UnsupportedPredicateTermArgument { name, parameter } => write!(
                f,
                "error[E0510]: predicate-bodied function `{name}` cannot use an arithmetic expression argument for parameter `{parameter}` in a term position"
            ),
            FunctionError::PredicateCallInConditionalBranch { name } => write!(
                f,
                "error[E0511]: predicate-bodied function `{name}` cannot be expanded inside a conditional branch"
            ),
            FunctionError::InvalidPredicateBindingTarget { name, parameter } => write!(
                f,
                "error[E0512]: predicate-bodied function `{name}` cannot substitute a non-variable argument for binding target `{parameter}`"
            ),
        }
    }
}

impl std::error::Error for FunctionError {}

impl From<FunctionError> for xlog_core::XlogError {
    fn from(e: FunctionError) -> Self {
        xlog_core::XlogError::Compilation(e.to_string())
    }
}

/// Warning for potentially infinite recursion
#[derive(Debug, Clone)]
pub struct RecursionWarning {
    /// Name of the function with potential infinite recursion.
    pub func_name: String,
    /// Descriptive warning message.
    pub message: String,
}

impl std::fmt::Display for RecursionWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "warning[W0502]: potentially infinite recursion in `{}`",
            self.func_name
        )?;
        writeln!(f, "  {}", self.message)?;
        write!(
            f,
            "  = note: base case may be unreachable with given recursive call"
        )
    }
}

/// Registry of user-defined functions
#[derive(Debug, Default, Clone)]
pub struct FunctionRegistry {
    functions: HashMap<String, FuncDef>,
    call_graph: HashMap<String, Vec<String>>,
    registration_order: Vec<String>,
}

// Persist authored definitions in their original order. Dependency edges are
// reconstructed and validated from those bodies, never trusted as a second copy.
impl Serialize for FunctionRegistry {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut sequence = serializer.serialize_seq(Some(self.registration_order.len()))?;
        for name in &self.registration_order {
            sequence.serialize_element(&self.functions[name])?;
        }
        sequence.end()
    }
}

impl<'de> Deserialize<'de> for FunctionRegistry {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let definitions = Vec::<FuncDef>::deserialize(deserializer)?;
        let mut registry = Self::new();
        for definition in definitions {
            registry
                .register(definition)
                .map_err(serde::de::Error::custom)?;
        }
        registry.validate().map_err(serde::de::Error::custom)?;
        Ok(registry)
    }
}

impl FunctionRegistry {
    /// Create an empty function registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a function
    pub fn register(&mut self, func: FuncDef) -> Result<(), FunctionError> {
        self.register_owned(func, None)
    }

    pub(crate) fn register_owned(
        &mut self,
        func: FuncDef,
        mut allocate: Option<&mut dyn FnMut(u64) -> xlog_core::Result<Arc<dyn Send + Sync>>>,
    ) -> Result<(), FunctionError> {
        if self.functions.contains_key(&func.name) {
            return Err(FunctionError::DuplicateDefinition {
                name: func.name.clone(),
            });
        }

        if let Some(allocate) = allocate.as_deref_mut() {
            let bytes = (|| -> xlog_core::Result<u64> {
                let overflow = || {
                    xlog_core::XlogError::Compilation(
                        "function registry allocation extent overflow".into(),
                    )
                };
                let mut bytes = func
                    .owned_allocation_bytes()?
                    .checked_mul(2)
                    .ok_or_else(overflow)?;
                // Each original call name and String carrier is contained in
                // the actual function body; geometric push growth can retain
                // an old and a replacement call vector.
                bytes = bytes.checked_mul(3).ok_or_else(overflow)?;
                bytes = bytes
                    .checked_add(
                        (func.name.len() as u64)
                            .checked_mul(4)
                            .ok_or_else(overflow)?,
                    )
                    .ok_or_else(overflow)?;
                for (length, capacity, width) in [
                    (
                        self.functions.len(),
                        self.functions.capacity(),
                        std::mem::size_of::<(String, FuncDef)>(),
                    ),
                    (
                        self.call_graph.len(),
                        self.call_graph.capacity(),
                        std::mem::size_of::<(String, Vec<String>)>(),
                    ),
                ] {
                    if length == capacity {
                        let buckets = (length + 1)
                            .checked_mul(8)
                            .and_then(|n| n.checked_add(6))
                            .map(|n| n / 7)
                            .and_then(|n| n.max(8).checked_next_power_of_two())
                            .ok_or_else(overflow)?;
                        let table = buckets
                            .checked_mul(width + 1)
                            .and_then(|n| n.checked_add(16))
                            .and_then(|n| n.checked_mul(2))
                            .and_then(|n| u64::try_from(n).ok())
                            .ok_or_else(overflow)?;
                        bytes = bytes.checked_add(table).ok_or_else(overflow)?;
                    }
                }
                if self.registration_order.len() == self.registration_order.capacity() {
                    bytes = bytes
                        .checked_add(crate::compile::push_vector_allocation_bytes::<String>(
                            self.registration_order.len() + 1,
                        )?)
                        .ok_or_else(overflow)?;
                }
                Ok(bytes)
            })()
            .map_err(|cause| FunctionError::AllocationRejected {
                cause: Arc::new(cause),
            })?;
            allocate(bytes).map_err(|cause| FunctionError::AllocationRejected {
                cause: Arc::new(cause),
            })?;
        }

        func.validate_numerical()
            .map_err(|cause| FunctionError::InvalidNumericalDefinition {
                cause: Arc::new(cause),
            })?;

        // Build call graph
        let name = func.name.clone();
        let calls = Self::extract_calls(&func.body);
        self.call_graph.insert(name.clone(), calls);
        self.functions.insert(name.clone(), func);
        self.registration_order.push(name);

        Ok(())
    }

    /// Get a function by name
    pub fn get(&self, name: &str) -> Option<&FuncDef> {
        self.functions.get(name)
    }

    /// Resolve the actual numerical body in the common function namespace.
    pub fn numerical(&self, name: &str) -> xlog_core::Result<&TensorProgram> {
        match self.get(name) {
            Some(FuncDef {
                body: FuncBody::Numerical(program),
                ..
            }) => Ok(program),
            Some(_) => Err(xlog_core::XlogError::Compilation(format!(
                "function `{name}` is not a numerical entry point"
            ))),
            None => Err(FunctionError::UndefinedFunction { name: name.into() }.into()),
        }
    }

    /// Check if a function exists
    pub fn contains(&self, name: &str) -> bool {
        self.functions.contains_key(name)
    }

    /// Extract function calls from a body
    fn extract_calls(body: &FuncBody) -> Vec<String> {
        let mut calls = Vec::new();
        Self::extract_calls_from_body(body, &mut calls);
        calls
    }

    fn extract_calls_from_body(body: &FuncBody, calls: &mut Vec<String>) {
        match body {
            FuncBody::Numerical(program) => {
                calls.extend(
                    program
                        .operations
                        .iter()
                        .filter_map(|operation| operation.callee().map(str::to_owned)),
                );
            }
            FuncBody::Arithmetic(expr) => Self::extract_calls_from_expr(expr, calls),
            FuncBody::Conditional(cond) => {
                Self::extract_calls_from_expr(&cond.cond_left, calls);
                Self::extract_calls_from_expr(&cond.cond_right, calls);
                Self::extract_calls_from_body(&cond.then_branch, calls);
                Self::extract_calls_from_body(&cond.else_branch, calls);
            }
            FuncBody::Predicate { body, .. } => {
                for literal in body {
                    if let BodyLiteral::IsExpr(binding) = literal {
                        Self::extract_calls_from_expr(&binding.expr, calls);
                    }
                }
            }
        }
    }

    fn extract_calls_from_expr(expr: &ArithExpr, calls: &mut Vec<String>) {
        match expr {
            ArithExpr::FuncCall { name, args } => {
                if !calls.contains(name) {
                    calls.push(name.clone());
                }
                for arg in args {
                    Self::extract_calls_from_expr(arg, calls);
                }
            }
            ArithExpr::Add(l, r)
            | ArithExpr::Sub(l, r)
            | ArithExpr::Mul(l, r)
            | ArithExpr::Div(l, r)
            | ArithExpr::Mod(l, r)
            | ArithExpr::Min(l, r)
            | ArithExpr::Max(l, r)
            | ArithExpr::Pow(l, r) => {
                Self::extract_calls_from_expr(l, calls);
                Self::extract_calls_from_expr(r, calls);
            }
            ArithExpr::Abs(e) | ArithExpr::Cast(e, _) => {
                Self::extract_calls_from_expr(e, calls);
            }
            ArithExpr::Variable(_) | ArithExpr::Integer(_) | ArithExpr::Float(_) => {}
            ArithExpr::Conditional {
                cond_left,
                cond_right,
                then_expr,
                else_expr,
                ..
            } => {
                Self::extract_calls_from_expr(cond_left, calls);
                Self::extract_calls_from_expr(cond_right, calls);
                Self::extract_calls_from_expr(then_expr, calls);
                Self::extract_calls_from_expr(else_expr, calls);
            }
        }
    }

    /// Check if a function is recursive (calls itself directly or indirectly)
    pub fn is_recursive(&self, name: &str) -> bool {
        self.reaches(name, name)
    }

    fn reaches(&self, from: &str, target: &str) -> bool {
        let mut pending = vec![from];
        let mut visited = HashSet::new();
        while let Some(current) = pending.pop() {
            if !visited.insert(current) {
                continue;
            }
            let Some(calls) = self.call_graph.get(current) else {
                continue;
            };
            for call in calls {
                if call == target {
                    return true;
                }
                if self.functions.contains_key(call) {
                    pending.push(call);
                }
            }
        }
        false
    }

    fn recursive_component_has_base_case(&self, name: &str) -> bool {
        self.registration_order.iter().any(|candidate| {
            self.functions
                .get(candidate)
                .is_some_and(|func| Self::has_base_case(&func.body))
                && self.reaches(name, candidate)
                && self.reaches(candidate, name)
        })
    }

    /// Validate all functions
    pub fn validate(&self) -> Result<(), FunctionError> {
        for name in &self.registration_order {
            if let FuncBody::Numerical(program) = &self.functions[name].body {
                self.validate_numerical_program(program).map_err(|cause| {
                    FunctionError::InvalidNumericalDefinition {
                        cause: Arc::new(cause),
                    }
                })?;
            }
            // Check that all called functions exist
            if let Some(calls) = self.call_graph.get(name) {
                for call in calls {
                    if !self.functions.contains_key(call) && !is_builtin(call) {
                        return Err(FunctionError::UndefinedFunction { name: call.clone() });
                    }
                }
            }

            // Check recursive functions have base case
            if self.is_recursive(name) && !self.recursive_component_has_base_case(name) {
                return Err(FunctionError::RecursionWithoutBaseCase { name: name.clone() });
            }
        }
        Ok(())
    }

    fn has_base_case(body: &FuncBody) -> bool {
        matches!(body, FuncBody::Conditional(_))
    }

    /// Build registry from a program
    pub fn from_program(program: &Program) -> Result<Self, FunctionError> {
        let mut registry = Self::new();

        // Check for name conflicts with predicates
        let pred_names: HashSet<_> = program.predicates.iter().map(|p| p.name.clone()).collect();

        for func in &program.functions {
            if pred_names.contains(&func.name) {
                return Err(FunctionError::NameConflict {
                    name: func.name.clone(),
                });
            }
            registry.register(func.clone())?;
        }

        registry.validate()?;
        Ok(registry)
    }

    /// Get all registered functions
    pub fn functions(&self) -> impl Iterator<Item = &FuncDef> {
        self.registration_order
            .iter()
            .filter_map(|name| self.functions.get(name))
    }

    /// Analyze recursive function for potential infinite recursion
    pub fn analyze_recursion(&self, func: &FuncDef) -> Option<RecursionWarning> {
        if !self.is_recursive(&func.name) {
            return None;
        }

        match &func.body {
            FuncBody::Conditional(cond) => self.check_convergence(func, cond),
            _ => None,
        }
    }

    fn check_convergence(&self, func: &FuncDef, cond: &CondExpr) -> Option<RecursionWarning> {
        // Find recursive calls in else branch
        let recursive_calls = Self::find_recursive_calls_in_body(&func.name, &cond.else_branch);

        for call_args in recursive_calls {
            if call_args.is_empty() {
                continue;
            }

            // Simple pattern check: if condition is var <= k and recursive uses var + n
            // This is a warning sign (moving away from base case)
            if let (ArithExpr::Variable(var), CompOp::Le | CompOp::Lt) =
                (&cond.cond_left, cond.cond_op)
            {
                if let ArithExpr::Add(left, right) = &call_args[0] {
                    if let (ArithExpr::Variable(arg_var), ArithExpr::Integer(n)) =
                        (left.as_ref(), right.as_ref())
                    {
                        if arg_var == var && *n > 0 {
                            return Some(RecursionWarning {
                                func_name: func.name.clone(),
                                message: format!(
                                    "recursive call increases `{}`, but base case requires it to decrease",
                                    var
                                ),
                            });
                        }
                    }
                }
            }
        }

        None
    }

    fn find_recursive_calls_in_body(name: &str, body: &FuncBody) -> Vec<Vec<ArithExpr>> {
        let mut calls = Vec::new();
        match body {
            FuncBody::Numerical(_) => {}
            FuncBody::Arithmetic(expr) => {
                Self::find_recursive_calls_in_expr(name, expr, &mut calls);
            }
            FuncBody::Conditional(cond) => {
                Self::find_recursive_calls_in_expr(name, &cond.cond_left, &mut calls);
                Self::find_recursive_calls_in_expr(name, &cond.cond_right, &mut calls);
                calls.extend(Self::find_recursive_calls_in_body(name, &cond.then_branch));
                calls.extend(Self::find_recursive_calls_in_body(name, &cond.else_branch));
            }
            FuncBody::Predicate { body, .. } => {
                for literal in body {
                    if let BodyLiteral::IsExpr(binding) = literal {
                        Self::find_recursive_calls_in_expr(name, &binding.expr, &mut calls);
                    }
                }
            }
        }
        calls
    }

    fn find_recursive_calls_in_expr(name: &str, expr: &ArithExpr, calls: &mut Vec<Vec<ArithExpr>>) {
        match expr {
            ArithExpr::FuncCall {
                name: fn_name,
                args,
            } if fn_name == name => {
                calls.push(args.clone());
            }
            ArithExpr::Add(l, r)
            | ArithExpr::Sub(l, r)
            | ArithExpr::Mul(l, r)
            | ArithExpr::Div(l, r)
            | ArithExpr::Mod(l, r)
            | ArithExpr::Min(l, r)
            | ArithExpr::Max(l, r)
            | ArithExpr::Pow(l, r) => {
                Self::find_recursive_calls_in_expr(name, l, calls);
                Self::find_recursive_calls_in_expr(name, r, calls);
            }
            ArithExpr::Abs(e) | ArithExpr::Cast(e, _) => {
                Self::find_recursive_calls_in_expr(name, e, calls);
            }
            ArithExpr::FuncCall { args, .. } => {
                for arg in args {
                    Self::find_recursive_calls_in_expr(name, arg, calls);
                }
            }
            ArithExpr::Conditional {
                cond_left,
                cond_right,
                then_expr,
                else_expr,
                ..
            } => {
                Self::find_recursive_calls_in_expr(name, cond_left, calls);
                Self::find_recursive_calls_in_expr(name, cond_right, calls);
                Self::find_recursive_calls_in_expr(name, then_expr, calls);
                Self::find_recursive_calls_in_expr(name, else_expr, calls);
            }
            _ => {}
        }
    }

    /// Validate all functions, collecting warnings
    pub fn validate_with_warnings(&self) -> (Result<(), FunctionError>, Vec<RecursionWarning>) {
        let mut warnings = Vec::new();

        for func in self.functions() {
            if let Some(warning) = self.analyze_recursion(func) {
                warnings.push(warning);
            }
        }

        (self.validate(), warnings)
    }
}

/// Check if a name is a built-in function
pub(crate) fn is_builtin(name: &str) -> bool {
    matches!(name, "abs" | "min" | "max" | "pow" | "cast")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::FuncParam;
    use xlog_core::XlogError;

    #[test]
    fn test_function_error_into_xlog() {
        let err = FunctionError::UndefinedFunction {
            name: "foo".to_string(),
        };
        let xlog_err: XlogError = err.into();
        let msg = xlog_err.to_string();
        assert!(msg.contains("foo"), "Expected 'foo' in: {msg}");
    }

    fn make_arith_func(name: &str, body: ArithExpr) -> FuncDef {
        FuncDef {
            name: name.to_string(),
            params: vec![FuncParam {
                name: "X".to_string(),
                typ: None,
            }],
            return_type: None,
            body: FuncBody::Arithmetic(body),
            is_private: false,
        }
    }

    #[test]
    fn test_register_function() {
        let mut reg = FunctionRegistry::new();
        let func = make_arith_func("square", ArithExpr::Variable("X".to_string()));
        assert!(reg.register(func).is_ok());
    }

    #[test]
    fn test_duplicate_error() {
        let mut reg = FunctionRegistry::new();
        let func = make_arith_func("f", ArithExpr::Variable("X".to_string()));
        reg.register(func.clone()).unwrap();
        let result = reg.register(func);
        assert!(matches!(
            result,
            Err(FunctionError::DuplicateDefinition { .. })
        ));
    }

    #[test]
    fn test_recursive_detection() {
        let mut reg = FunctionRegistry::new();

        // f calls itself
        let f = FuncDef {
            name: "f".to_string(),
            params: vec![],
            return_type: None,
            body: FuncBody::Arithmetic(ArithExpr::FuncCall {
                name: "f".to_string(),
                args: vec![],
            }),
            is_private: false,
        };
        reg.register(f).unwrap();

        assert!(reg.is_recursive("f"));
    }

    #[test]
    fn test_get_function() {
        let mut reg = FunctionRegistry::new();
        let func = make_arith_func("square", ArithExpr::Variable("X".to_string()));
        reg.register(func).unwrap();

        assert!(reg.get("square").is_some());
        assert!(reg.get("nonexistent").is_none());
    }

    #[test]
    fn test_contains_function() {
        let mut reg = FunctionRegistry::new();
        let func = make_arith_func("square", ArithExpr::Variable("X".to_string()));
        reg.register(func).unwrap();

        assert!(reg.contains("square"));
        assert!(!reg.contains("nonexistent"));
    }

    #[test]
    fn test_undefined_function_error() {
        let mut reg = FunctionRegistry::new();

        // Function that calls an undefined function
        let f = FuncDef {
            name: "f".to_string(),
            params: vec![],
            return_type: None,
            body: FuncBody::Arithmetic(ArithExpr::FuncCall {
                name: "undefined_func".to_string(),
                args: vec![],
            }),
            is_private: false,
        };
        reg.register(f).unwrap();

        let result = reg.validate();
        assert!(matches!(
            result,
            Err(FunctionError::UndefinedFunction { .. })
        ));
    }

    #[test]
    fn test_builtin_function_allowed() {
        let mut reg = FunctionRegistry::new();

        // Function that calls built-in functions
        let f = FuncDef {
            name: "f".to_string(),
            params: vec![FuncParam {
                name: "X".to_string(),
                typ: None,
            }],
            return_type: None,
            body: FuncBody::Arithmetic(ArithExpr::FuncCall {
                name: "abs".to_string(),
                args: vec![ArithExpr::Variable("X".to_string())],
            }),
            is_private: false,
        };
        reg.register(f).unwrap();

        // Should not error because abs is a built-in
        assert!(reg.validate().is_ok());
    }

    #[test]
    fn test_indirect_recursion() {
        let mut reg = FunctionRegistry::new();

        // f calls g
        let f = FuncDef {
            name: "f".to_string(),
            params: vec![],
            return_type: None,
            body: FuncBody::Arithmetic(ArithExpr::FuncCall {
                name: "g".to_string(),
                args: vec![],
            }),
            is_private: false,
        };

        // g calls f (indirect recursion)
        let g = FuncDef {
            name: "g".to_string(),
            params: vec![],
            return_type: None,
            body: FuncBody::Arithmetic(ArithExpr::FuncCall {
                name: "f".to_string(),
                args: vec![],
            }),
            is_private: false,
        };

        reg.register(f).unwrap();
        reg.register(g).unwrap();

        assert!(reg.is_recursive("f"));
        assert!(reg.is_recursive("g"));
    }

    #[test]
    fn test_functions_iterator() {
        let mut reg = FunctionRegistry::new();
        let f1 = make_arith_func("f1", ArithExpr::Variable("X".to_string()));
        let f2 = make_arith_func("f2", ArithExpr::Variable("X".to_string()));
        reg.register(f1).unwrap();
        reg.register(f2).unwrap();

        let names: HashSet<_> = reg.functions().map(|f| f.name.as_str()).collect();
        assert!(names.contains("f1"));
        assert!(names.contains("f2"));
        assert_eq!(names.len(), 2);
    }

    #[test]
    fn test_recursion_warning_display() {
        let warning = RecursionWarning {
            func_name: "fib".to_string(),
            message: "recursive call increases `N`".to_string(),
        };
        let msg = warning.to_string();
        assert!(msg.contains("W0502"));
        assert!(msg.contains("infinite recursion"));
        assert!(msg.contains("fib"));
    }

    #[test]
    fn test_analyze_non_recursive() {
        let mut reg = FunctionRegistry::new();
        let func = make_arith_func("square", ArithExpr::Variable("X".to_string()));
        reg.register(func.clone()).unwrap();

        // Non-recursive functions shouldn't trigger warnings
        assert!(reg.analyze_recursion(&func).is_none());
    }

    #[test]
    fn test_analyze_recursive_with_proper_convergence() {
        use crate::ast::CondExpr;

        let mut reg = FunctionRegistry::new();

        // Proper factorial: if N <= 1 then 1 else N * fact(N - 1)
        let factorial = FuncDef {
            name: "fact".to_string(),
            params: vec![FuncParam {
                name: "N".to_string(),
                typ: None,
            }],
            return_type: None,
            body: FuncBody::Conditional(CondExpr {
                cond_left: ArithExpr::Variable("N".to_string()),
                cond_op: CompOp::Le,
                cond_right: ArithExpr::Integer(1),
                then_branch: Box::new(FuncBody::Arithmetic(ArithExpr::Integer(1))),
                else_branch: Box::new(FuncBody::Arithmetic(ArithExpr::Mul(
                    Box::new(ArithExpr::Variable("N".to_string())),
                    Box::new(ArithExpr::FuncCall {
                        name: "fact".to_string(),
                        args: vec![ArithExpr::Sub(
                            Box::new(ArithExpr::Variable("N".to_string())),
                            Box::new(ArithExpr::Integer(1)),
                        )],
                    }),
                ))),
            }),
            is_private: false,
        };

        reg.register(factorial.clone()).unwrap();

        // Proper convergence (N - 1) shouldn't trigger warning
        assert!(reg.analyze_recursion(&factorial).is_none());
    }

    #[test]
    fn test_analyze_recursive_with_divergence() {
        use crate::ast::CondExpr;

        let mut reg = FunctionRegistry::new();

        // Bad function: if N <= 1 then 1 else f(N + 1)
        // This increases N, which diverges from the base case
        let bad_func = FuncDef {
            name: "badfunc".to_string(),
            params: vec![FuncParam {
                name: "N".to_string(),
                typ: None,
            }],
            return_type: None,
            body: FuncBody::Conditional(CondExpr {
                cond_left: ArithExpr::Variable("N".to_string()),
                cond_op: CompOp::Le,
                cond_right: ArithExpr::Integer(1),
                then_branch: Box::new(FuncBody::Arithmetic(ArithExpr::Integer(1))),
                else_branch: Box::new(FuncBody::Arithmetic(ArithExpr::FuncCall {
                    name: "badfunc".to_string(),
                    args: vec![ArithExpr::Add(
                        Box::new(ArithExpr::Variable("N".to_string())),
                        Box::new(ArithExpr::Integer(1)),
                    )],
                })),
            }),
            is_private: false,
        };

        reg.register(bad_func.clone()).unwrap();

        // Should trigger a warning about potential infinite recursion
        let warning = reg.analyze_recursion(&bad_func);
        assert!(warning.is_some());
        assert!(warning.unwrap().message.contains("increases"));
    }

    #[test]
    fn test_validate_with_warnings() {
        use crate::ast::CondExpr;

        let mut reg = FunctionRegistry::new();

        // Bad function that will generate a warning
        let bad_func = FuncDef {
            name: "diverging".to_string(),
            params: vec![FuncParam {
                name: "X".to_string(),
                typ: None,
            }],
            return_type: None,
            body: FuncBody::Conditional(CondExpr {
                cond_left: ArithExpr::Variable("X".to_string()),
                cond_op: CompOp::Lt,
                cond_right: ArithExpr::Integer(0),
                then_branch: Box::new(FuncBody::Arithmetic(ArithExpr::Integer(0))),
                else_branch: Box::new(FuncBody::Arithmetic(ArithExpr::FuncCall {
                    name: "diverging".to_string(),
                    args: vec![ArithExpr::Add(
                        Box::new(ArithExpr::Variable("X".to_string())),
                        Box::new(ArithExpr::Integer(1)),
                    )],
                })),
            }),
            is_private: false,
        };

        reg.register(bad_func).unwrap();

        let (result, warnings) = reg.validate_with_warnings();
        assert!(result.is_ok());
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].func_name == "diverging");
    }
}
