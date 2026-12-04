//! Typed spatial residual edits, versioned language constraints (T3) and
//! self-revising acquisition rules (T4) on `NativeGridWorldModel`.

use super::super::acquired::ACQUIRED_WIDTH;
use super::super::grid::append;
use super::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use xlog_ir::tensor::{TensorOperation as Op, TensorParameter, TensorProgram, TensorSignature};
use xlog_logic::ast::FuncDef;
use xlog_logic::function::FunctionRegistry;

pub(super) const SPATIAL_EDIT_WIDTH: usize = ACQUIRED_WIDTH;
pub(super) const SPATIAL_DESCRIPTOR: usize = 96;
pub(super) const SPATIAL_EDITOR_FEATURES: &str = "grid::edit_features";
pub(super) const SPATIAL_EDITOR_BASE: &str = "grid::edit_score";
pub(super) const SPATIAL_INITIAL_RULE: &str = "grid::initial_rule";

/// One installed spatial residual definition inside `predict_grid_transition`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpatialInsertion {
    /// Immutable registry name of the spatial feature definition.
    pub function: String,
    /// Global physical parameter index of the definition's `[16, 16]` readout.
    pub readout_param: usize,
    /// Global physical parameter index of the zero-initialized `[width, 16]` residual projection.
    pub projection_param: usize,
    /// Parameter name of the definition's readout tensor.
    pub readout_name: String,
    /// Parameter name of the residual projection tensor.
    pub projection_name: String,
    /// Whether this insertion is a capacity-matched control rather than an acquired edit.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_control: bool,
}

/// Parameter ownership of the spatial editor and its versioned acquisition rules.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpatialEditorConfig {
    /// Global physical parameter indices for `grid::editor::{history,edit,readout}`.
    pub base_parameters: [usize; 3],
    /// Registered rule names and their newly owned parameter indices.
    pub rules: BTreeMap<String, Vec<usize>>,
}

/// Executable usage constraint acquired by a T3 language revision.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LanguageConstraint {
    /// Require new spatial feature definitions to nonlinearly couple hidden board `State`
    /// with action/symbolic-role `Context` (directly or transitively through a `Definition`).
    RequireStateContextCoupling,
    /// Require new spatial feature definitions to compose with a specific promoted definition.
    RequireDefinitionReference {
        /// Registry identity of the required callee definition.
        definition: String,
    },
    /// Forbid uncoupled reads of `State` coordinates in `[start, end)` unless combined with
    /// `Context` or a retained `Definition`.
    ForbidUncoupledStateBand {
        /// Inclusive start coordinate.
        start: usize,
        /// Exclusive end coordinate.
        end: usize,
    },
    /// Executable stratified Datalog meta-constraint over candidate AST EDB facts deriving
    /// `reject_edit(1)` to refuse inadmissible edits.
    DatalogConstraint {
        /// Unique identifier of this meta-Datalog constraint.
        constraint_id: String,
        /// Stratified Datalog source deriving unary `reject_edit(u64)`.
        source: String,
    },
}

/// Immutable version of the spatial edit language stored in model snapshots.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LanguageVersion {
    /// Canonical version identifier (`L0`, then `L{k}::<sha256[:12]>`).
    pub version_id: String,
    /// Ordered acquired usage constraints enforced at proposal and admission time.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<LanguageConstraint>,
}

impl Default for LanguageVersion {
    fn default() -> Self {
        Self {
            version_id: "L0".into(),
            constraints: Vec::new(),
        }
    }
}

impl LanguageVersion {
    /// True when the language is the default unconstrained `L0`.
    pub fn is_default(&self) -> bool {
        self.version_id == "L0" && self.constraints.is_empty()
    }

    /// Derive the next immutable language version by appending one validated constraint.
    pub fn extended(&self, constraint: LanguageConstraint) -> Result<Self> {
        if self.constraints.contains(&constraint) {
            return Err(invalid("language constraint is already active"));
        }
        let mut constraints = self.constraints.clone();
        constraints.push(constraint);
        let hash = spatial_digest(&constraints)?;
        let version_id = format!("L{}::{}", constraints.len(), &hash[..12]);
        Ok(Self {
            version_id,
            constraints,
        })
    }
}

/// Typed operand of a spatial feature or acquisition rule edit.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum SpatialEditOperand {
    /// Read columns of the refined spatial board state (or CLS history for a rule edit).
    State {
        /// Selected column coordinates.
        coordinates: [usize; SPATIAL_EDIT_WIDTH],
    },
    /// Read columns of the action + symbolic role context (spatial feature edits only).
    Context {
        /// Selected column coordinates.
        coordinates: [usize; SPATIAL_EDIT_WIDTH],
    },
    /// Read columns of the 96-d numerical edit descriptor (acquisition rule edits only).
    Descriptor {
        /// Selected column coordinates.
        coordinates: [usize; SPATIAL_EDIT_WIDTH],
    },
    /// Call a retained spatial feature or acquisition rule definition.
    Definition {
        /// Immutable registry identity.
        name: String,
    },
}

/// Elementwise typed operations on spatial features or rule scores.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpatialEditOperation {
    /// Identity read.
    Read,
    /// Hyperbolic tangent.
    Tanh,
    /// Pointwise sum.
    Add,
    /// Pointwise difference.
    Subtract,
    /// Pointwise product.
    Multiply,
    /// Sign-gated conditional choice.
    Select,
}

impl SpatialEditOperation {
    pub(super) const ALL: [Self; 6] = [
        Self::Read,
        Self::Tanh,
        Self::Add,
        Self::Subtract,
        Self::Multiply,
        Self::Select,
    ];

    pub(super) fn arity(self) -> usize {
        match self {
            Self::Read | Self::Tanh => 1,
            Self::Add | Self::Subtract | Self::Multiply => 2,
            Self::Select => 3,
        }
    }

    pub(super) fn emit(self, body: &mut TensorProgram, args: &[usize]) -> usize {
        let op = match self {
            Self::Read => return args[0],
            Self::Tanh => Op::Tanh { input: args[0] },
            Self::Add => Op::Add {
                left: args[0],
                right: args[1],
            },
            Self::Subtract => Op::Subtract {
                left: args[0],
                right: args[1],
            },
            Self::Multiply => Op::Multiply {
                left: args[0],
                right: args[1],
            },
            Self::Select => Op::Select {
                condition: args[0],
                positive: args[1],
                negative: args[2],
            },
        };
        append(body, op)
    }
}

/// One complete typed edit bound to a parent spatial program, site, operation and operands.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpatialEdit {
    /// Structural identity of the parent program and language version.
    pub parent_id: String,
    /// Structural identity of this exact edit in that parent.
    pub edit_id: String,
    /// `None` inserts a new spatial feature; `Some(name)` extends a retained feature or rule.
    pub target: Option<String>,
    /// Output anchor index in the target program or residual anchor index in `REFINE`.
    pub site: usize,
    /// Typed operation applied at the selected site.
    pub operation: SpatialEditOperation,
    /// Concrete ordered operands.
    pub arguments: Vec<SpatialEditOperand>,
}

impl SpatialEdit {
    /// Compute canonical SHA-256 identity of this edit independent of `edit_id`.
    pub fn compute_identity(&self) -> Result<String> {
        spatial_digest(&(
            &self.parent_id,
            &self.target,
            self.site,
            self.operation,
            &self.arguments,
        ))
    }
}

/// Output of scoring one candidate spatial edit with the ordinary editor and active rule.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpatialEditScore {
    /// Parent program identity.
    pub parent_id: String,
    /// Candidate edit identity.
    pub edit_id: String,
    /// Ordinary editor score (`grid::edit_score`).
    pub base_score: f32,
    /// Selected acquisition rule delta (`rule_id`).
    pub rule_delta: f32,
    /// Immutable registry name of the rule that executed.
    pub rule_id: String,
}

/// Output of one preference update on a measured pair of candidate edits.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpatialPreferenceFit {
    /// Weighted binary loss before step.
    pub loss: f32,
    /// Global gradient norm.
    pub grad_norm: f32,
    /// Updated lineage step.
    pub step: u64,
    /// Rule name whose parameters were updated.
    pub rule_id: String,
}

pub(super) fn spatial_digest(value: &impl Serialize) -> Result<String> {
    let bytes = serde_json::to_vec(value).map_err(invalid)?;
    Ok(Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// Dataflow tracker for two-argument coupling (`arg 0` vs `arg 1`), mirroring `edits::interaction`.
#[derive(Clone, Copy, Default, Eq, Ord, PartialEq, PartialOrd)]
struct CouplingSources {
    left: bool,
    right: bool,
    interaction: bool,
}

impl CouplingSources {
    const LEFT: Self = Self {
        left: true,
        right: false,
        interaction: false,
    };
    const RIGHT: Self = Self {
        left: false,
        right: true,
        interaction: false,
    };

    fn sum(self, other: Self) -> Self {
        Self {
            left: self.left || other.left,
            right: self.right || other.right,
            interaction: self.interaction || other.interaction,
        }
    }

    fn product(self, other: Self) -> Self {
        let mut out = self.sum(other);
        out.interaction |= (self.left && other.right) || (self.right && other.left);
        out
    }

    fn nonlinear(mut self) -> Self {
        self.interaction |= self.left && self.right;
        self
    }

    fn select(self, positive: Self, negative: Self) -> Self {
        self.nonlinear().product(positive.sum(negative))
    }
}

type CouplingCache = BTreeMap<(String, Vec<CouplingSources>), CouplingSources>;

fn analyze_call_sources(
    functions: &FunctionRegistry,
    name: &str,
    arguments: Vec<CouplingSources>,
    cache: &mut CouplingCache,
) -> Result<CouplingSources> {
    let key = (name.to_owned(), arguments);
    if let Some(&cached) = cache.get(&key) {
        return Ok(cached);
    }
    let body = functions.numerical(name)?;
    let mut values = Vec::with_capacity(body.operations.len());
    for op in &body.operations {
        let out = match op {
            Op::Argument { argument } => key.1[*argument],
            Op::Call {
                function,
                arguments,
            } => {
                let supplied = arguments.iter().map(|&id| values[id]).collect();
                analyze_call_sources(functions, function, supplied, cache)?
            }
            Op::Tanh { input } => values[*input].nonlinear(),
            Op::Multiply { left, right } | Op::MatMul { left, right, .. } => {
                values[*left].product(values[*right])
            }
            Op::Divide { left, right } => values[*left].product(values[*right].nonlinear()),
            Op::Subtract { left, right } if left == right => CouplingSources::default(),
            Op::Select {
                condition,
                positive,
                negative,
            } => {
                if positive == negative {
                    values[*positive]
                } else {
                    values[*condition].select(values[*positive], values[*negative])
                }
            }
            _ => op
                .inputs()
                .into_iter()
                .fold(CouplingSources::default(), |acc, id| acc.sum(values[id])),
        };
        values.push(out);
    }
    let out = values[body.output];
    cache.insert(key, out);
    Ok(out)
}

fn callee_sources(
    functions: &FunctionRegistry,
    callees: &[(String, usize)],
) -> Result<BTreeMap<String, CouplingSources>> {
    let mut cache = CouplingCache::new();
    callees
        .iter()
        .map(|(name, _)| {
            let sources = analyze_call_sources(
                functions,
                name,
                vec![CouplingSources::LEFT, CouplingSources::RIGHT],
                &mut cache,
            )?;
            Ok((name.clone(), sources))
        })
        .collect()
}

fn edit_coupling(
    edit: &SpatialEdit,
    callees: &BTreeMap<String, CouplingSources>,
) -> CouplingSources {
    let operand_source = |op: &SpatialEditOperand| match op {
        SpatialEditOperand::State { .. } => CouplingSources::LEFT,
        SpatialEditOperand::Context { .. } | SpatialEditOperand::Descriptor { .. } => {
            CouplingSources::RIGHT
        }
        SpatialEditOperand::Definition { name } => callees.get(name).copied().unwrap_or_default(),
    };
    let args: Vec<_> = edit.arguments.iter().map(operand_source).collect();
    match edit.operation {
        SpatialEditOperation::Read => args[0],
        SpatialEditOperation::Tanh => args[0].nonlinear(),
        SpatialEditOperation::Add => args[0].sum(args[1]),
        SpatialEditOperation::Subtract => {
            if edit.arguments[0] == edit.arguments[1] {
                CouplingSources::default()
            } else {
                args[0].sum(args[1])
            }
        }
        SpatialEditOperation::Multiply => args[0].product(args[1]),
        SpatialEditOperation::Select => {
            if edit.arguments[1] == edit.arguments[2] {
                args[1]
            } else {
                args[0].select(args[1], args[2])
            }
        }
    }
}

fn edit_references_definition(
    functions: &FunctionRegistry,
    edit: &SpatialEdit,
    required: &str,
) -> bool {
    if edit.target.as_deref() == Some(required) {
        return true;
    }
    let mut stack: Vec<String> = edit
        .arguments
        .iter()
        .filter_map(|arg| match arg {
            SpatialEditOperand::Definition { name } => Some(name.clone()),
            _ => None,
        })
        .collect();
    let mut seen = BTreeSet::new();
    while let Some(name) = stack.pop() {
        if name == required {
            return true;
        }
        if !seen.insert(name.clone()) {
            continue;
        }
        if let Ok(body) = functions.numerical(&name) {
            for op in &body.operations {
                if let Op::Call { function, .. } = op {
                    stack.push(function.clone());
                }
            }
        }
    }
    false
}

struct SpatialEditSite {
    rule: bool,
    index: usize,
    width: usize,
    callees: Vec<(String, usize)>,
    callee_coupling: BTreeMap<String, CouplingSources>,
}

fn rebuild_spatial_registry(
    loops: usize,
    encoding: GridEncoding,
    action_role_width: Option<usize>,
    spatial_insertions: &[SpatialInsertion],
    extra_parameters: &[TensorParameter],
    existing: &FunctionRegistry,
) -> Result<FunctionRegistry> {
    rebuild_spatial_registry_with_options(
        loops,
        encoding,
        action_role_width,
        spatial_insertions,
        extra_parameters,
        graph::GridGraphOptions::default(),
        existing,
    )
}

fn rebuild_spatial_registry_with_options(
    loops: usize,
    encoding: GridEncoding,
    action_role_width: Option<usize>,
    spatial_insertions: &[SpatialInsertion],
    extra_parameters: &[TensorParameter],
    options: graph::GridGraphOptions,
    existing: &FunctionRegistry,
) -> Result<FunctionRegistry> {
    let mut rebuilt = graph::definitions_with_options(
        loops,
        encoding,
        action_role_width,
        spatial_insertions,
        extra_parameters,
        options,
    )?;
    for func in existing.functions() {
        if !matches!(func.name.as_str(), ENCODE | REFINE | WORLD) {
            rebuilt.register(func.clone())?;
        }
    }
    Ok(rebuilt)
}

impl NativeGridWorldModel {
    fn spatial_editor(&self) -> Result<&SpatialEditorConfig> {
        self.config
            .spatial_editor
            .as_ref()
            .ok_or_else(|| invalid("install the spatial editor before selecting edits"))
    }

    fn spatial_score_abi(&self, output_width: usize) -> TensorSignature {
        TensorSignature::Pure {
            input_widths: vec![self.config.encoding.width(), SPATIAL_DESCRIPTOR],
            output_width,
        }
    }

    fn spatial_feature_abi(&self) -> TensorSignature {
        let width = self.config.encoding.width();
        TensorSignature::Spatial {
            input_widths: vec![width, width],
            output_width: SPATIAL_EDIT_WIDTH,
        }
    }

    fn spatial_body(&self, signature: TensorSignature) -> TensorProgram {
        TensorProgram {
            signature,
            parameters: Vec::new(),
            operations: Vec::new(),
            output: 0,
            vocabulary: GRID_COLORS,
            max_context: GRID_TOKENS,
        }
    }

    /// Structural SHA-256 identity of the active function registry, language version,
    /// registered relational definitions, and versioned relational acquisition rules.
    pub fn program_id(&self) -> Result<String> {
        if self.config.relational_definitions.is_empty()
            && self.config.relational_acquisition_rules.is_empty()
        {
            spatial_digest(&(
                &self.model.entrypoint,
                self.model.functions.as_ref(),
                &self.config.language_version,
            ))
        } else if self.config.relational_acquisition_rules.is_empty() {
            spatial_digest(&(
                &self.model.entrypoint,
                self.model.functions.as_ref(),
                &self.config.language_version,
                &self.config.relational_definitions,
            ))
        } else {
            spatial_digest(&(
                &self.model.entrypoint,
                self.model.functions.as_ref(),
                &self.config.language_version,
                &self.config.relational_definitions,
                &self.config.relational_acquisition_rules,
            ))
        }
    }

    /// Active immutable language version (`L0`, `L1::...`, ...).
    pub fn language_version(&self) -> &LanguageVersion {
        &self.config.language_version
    }

    /// Names of all installed acquired spatial residual definitions in execution order.
    pub fn spatial_definitions(&self) -> Vec<String> {
        self.config
            .spatial_insertions
            .iter()
            .map(|ins| ins.function.clone())
            .collect()
    }

    /// Names of all registered acquisition rules (empty before installing the spatial editor).
    pub fn acquisition_rules(&self) -> Vec<String> {
        self.config
            .spatial_editor
            .as_ref()
            .map(|ed| ed.rules.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// Registry identity of the zero-valued initial acquisition rule.
    pub fn initial_rule_id(&self) -> Result<&'static str> {
        self.spatial_editor()?;
        Ok(SPATIAL_INITIAL_RULE)
    }

    /// Fork and append an acquired T3 language constraint, preserving all existing programs.
    pub fn revise_language(&self, constraint: LanguageConstraint) -> Result<Self> {
        if let LanguageConstraint::RequireDefinitionReference { definition } = &constraint {
            if !self
                .config
                .spatial_insertions
                .iter()
                .any(|ins| ins.function == *definition)
            {
                return Err(invalid(
                    "language constraint references an unknown spatial definition",
                ));
            }
        }
        if let LanguageConstraint::ForbidUncoupledStateBand { start, end } = &constraint {
            let width = self.config.encoding.width();
            if start >= end || *end > width {
                return Err(invalid("forbidden coordinate band is outside state width"));
            }
        }
        if let LanguageConstraint::DatalogConstraint {
            constraint_id,
            source,
        } = &constraint
        {
            let duplicate_id = self.config.language_version.constraints.iter().any(|c| {
                matches!(
                    c,
                    LanguageConstraint::DatalogConstraint {
                        constraint_id: existing_id,
                        ..
                    } if existing_id == constraint_id
                )
            });
            if duplicate_id {
                return Err(invalid(format!(
                    "datalog language constraint {constraint_id:?} is already active"
                )));
            }
            let _ = meta_datalog::compile_datalog_constraint(constraint_id, source)?;
        }
        let mut child = self.fork();
        child.config.language_version = self.config.language_version.extended(constraint)?;
        child.model.checkpoint_identity =
            Sha256::digest(serde_json::to_vec(&child.config).map_err(invalid)?).into();
        child.model.version = Arc::new(());
        Ok(child)
    }

    fn append_extra_parameter(
        &mut self,
        parameter: TensorParameter,
        seed: Option<&mut NumericalSeed>,
    ) -> Result<usize> {
        let id = self.model.parameters.len();
        let tensor = initialize_matrix(&self.model.executor, &parameter, seed)?;
        let opt = self.model.executor.optimizer(id, &tensor)?;
        self.model.parameters.push(tensor);
        self.model.optimizers.insert(id, opt);
        self.model.adaptation.trainable.push(id);
        self.config.extra_parameters.push(parameter);
        Ok(id)
    }

    fn rebuild_compiled_graphs(&mut self, registry: FunctionRegistry) -> Result<()> {
        let rebuilt = rebuild_spatial_registry_with_options(
            self.config.loops,
            self.config.encoding,
            self.config.action_role_width,
            &self.config.spatial_insertions,
            &self.config.extra_parameters,
            self.config.graph_options(),
            &registry,
        )?;
        let encoder = rebuilt.compile_numerical(ENCODE, GRID_TOKENS, 0, None)?;
        let decoder = rebuilt.compile_numerical(REFINE, GRID_TOKENS, 0, None)?;
        let training = rebuilt.compile_numerical(WORLD, GRID_TOKENS, 0, None)?;
        if training.parameters.len() != self.model.parameters.len() {
            return Err(invalid(
                "rebuilt spatial graph parameter count differs from resident tensors",
            ));
        }
        self.model.functions = Arc::new(rebuilt);
        self.model.version = Arc::new(());
        self.encoder = Arc::new(encoder);
        self.decoder = Arc::new(decoder);
        self.training = Arc::new(training);
        Ok(())
    }

    /// Fork and install the spatial edit scorer (`grid::edit_score`) and zero rule (`grid::initial_rule`).
    pub fn install_spatial_editor(&self, seed: u64) -> Result<Self> {
        if self.config.spatial_editor.is_some() {
            return Err(invalid("spatial editor already installed"));
        }
        let width = self.config.encoding.width();
        let mut child = self.fork();
        let mut rng = NumericalSeed(seed);
        let h_param = TensorParameter {
            name: "grid::editor::history".into(),
            shape: vec![SPATIAL_EDIT_WIDTH, width],
            float32: true,
        };
        let e_param = TensorParameter {
            name: "grid::editor::edit".into(),
            shape: vec![SPATIAL_EDIT_WIDTH, SPATIAL_DESCRIPTOR],
            float32: true,
        };
        let out_param = TensorParameter {
            name: "grid::editor::readout".into(),
            shape: vec![1, SPATIAL_EDIT_WIDTH],
            float32: true,
        };
        let h = child.append_extra_parameter(h_param.clone(), Some(&mut rng))?;
        let e = child.append_extra_parameter(e_param.clone(), Some(&mut rng))?;
        let out = child.append_extra_parameter(out_param.clone(), Some(&mut rng))?;

        let mut registry = (*child.model.functions).clone();
        let mut features = child.spatial_body(child.spatial_score_abi(SPATIAL_EDIT_WIDTH));
        features.parameters = vec![h_param, e_param];
        features.operations = vec![
            Op::Argument { argument: 0 },
            Op::Argument { argument: 1 },
            Op::Linear {
                input: 0,
                weight: 0,
            },
            Op::Linear {
                input: 1,
                weight: 1,
            },
            Op::Add { left: 2, right: 3 },
            Op::Tanh { input: 4 },
        ];
        features.output = 5;
        register(&mut registry, SPATIAL_EDITOR_FEATURES, features)?;

        let mut base = child.spatial_body(child.spatial_score_abi(1));
        base.parameters.push(out_param);
        base.operations = vec![
            Op::Argument { argument: 0 },
            Op::Argument { argument: 1 },
            Op::Call {
                function: SPATIAL_EDITOR_FEATURES.into(),
                arguments: vec![0, 1],
            },
            Op::Linear {
                input: 2,
                weight: 0,
            },
        ];
        base.output = 3;
        register(&mut registry, SPATIAL_EDITOR_BASE, base)?;

        let mut initial = child.spatial_body(child.spatial_score_abi(1));
        initial.operations.push(Op::Zeros { columns: 1 });
        register(&mut registry, SPATIAL_INITIAL_RULE, initial)?;

        child.config.spatial_editor = Some(SpatialEditorConfig {
            base_parameters: [h, e, out],
            rules: BTreeMap::from([(SPATIAL_INITIAL_RULE.into(), Vec::new())]),
        });
        child.rebuild_compiled_graphs(registry)?;
        Ok(child)
    }

    fn resolve_edit_site(&self, target: Option<&str>) -> Result<SpatialEditSite> {
        let width = self.config.encoding.width();
        let rule = target.is_some_and(|name| {
            self.config
                .spatial_editor
                .as_ref()
                .is_some_and(|ed| ed.rules.contains_key(name))
        });
        if rule {
            self.spatial_editor()?;
        }
        let feature_abi = self.spatial_feature_abi();
        let index = if let Some(name) = target {
            let body = self.model.functions.numerical(name)?;
            if !rule
                && (body.signature != feature_abi
                    || !self
                        .config
                        .spatial_insertions
                        .iter()
                        .any(|ins| ins.function == name))
            {
                return Err(invalid(
                    "edit target is not a retained spatial definition or acquisition rule",
                ));
            }
            body.output
        } else {
            self.config.spatial_insertions.len()
        };
        let mut callees = Vec::new();
        if rule {
            let editor = self.spatial_editor()?;
            callees.push((SPATIAL_EDITOR_FEATURES.into(), SPATIAL_EDIT_WIDTH));
            callees.extend(
                editor
                    .rules
                    .keys()
                    .filter(|name| name.as_str() != SPATIAL_INITIAL_RULE)
                    .map(|name| (name.clone(), 1)),
            );
        } else {
            callees.extend(
                self.config
                    .spatial_insertions
                    .iter()
                    .filter(|ins| {
                        self.model
                            .functions
                            .numerical(&ins.function)
                            .is_ok_and(|p| p.signature == feature_abi)
                    })
                    .map(|ins| (ins.function.clone(), SPATIAL_EDIT_WIDTH)),
            );
        }
        callees.sort();
        callees.dedup();
        let callee_coupling = callee_sources(&self.model.functions, &callees)?;
        Ok(SpatialEditSite {
            rule,
            index,
            width,
            callees,
            callee_coupling,
        })
    }

    fn check_language_constraints(&self, edit: &SpatialEdit, site: &SpatialEditSite) -> Result<()> {
        if site.rule {
            let sources = edit_coupling(edit, &site.callee_coupling);
            if !sources.interaction {
                return Err(invalid(
                    "acquisition rule term must nonlinearly couple board history with edit descriptor",
                ));
            }
            let ast_facts = meta_datalog::extract_spatial_edit_ast_facts(edit, true);
            meta_datalog::evaluate_datalog_constraints_on_gpu(
                self.model.device,
                self.memory_budget_bytes,
                &self.config.language_version.constraints,
                &ast_facts,
            )?;
            return Ok(());
        }
        for constraint in &self.config.language_version.constraints {
            match constraint {
                LanguageConstraint::RequireStateContextCoupling => {
                    let sources = edit_coupling(edit, &site.callee_coupling);
                    if !sources.interaction {
                        return Err(invalid(
                            "language constraint violated: require_state_context_coupling",
                        ));
                    }
                }
                LanguageConstraint::RequireDefinitionReference { definition } => {
                    if !edit_references_definition(&self.model.functions, edit, definition) {
                        return Err(invalid(format!(
                            "language constraint violated: require_definition_reference({definition})"
                        )));
                    }
                }
                LanguageConstraint::ForbidUncoupledStateBand { start, end } => {
                    let sources = edit_coupling(edit, &site.callee_coupling);
                    let touches_band = edit.arguments.iter().any(|arg| match arg {
                        SpatialEditOperand::State { coordinates } => {
                            coordinates.iter().any(|&c| c >= *start && c < *end)
                        }
                        _ => false,
                    });
                    if touches_band && !sources.right {
                        return Err(invalid(format!(
                            "language constraint violated: forbid_uncoupled_state_band({start}..{end})"
                        )));
                    }
                }
                LanguageConstraint::DatalogConstraint { .. } => {}
            }
        }
        let ast_facts = meta_datalog::extract_spatial_edit_ast_facts(edit, false);
        meta_datalog::evaluate_datalog_constraints_on_gpu(
            self.model.device,
            self.memory_budget_bytes,
            &self.config.language_version.constraints,
            &ast_facts,
        )?;
        Ok(())
    }

    fn check_spatial_edit_internal(
        &self,
        edit: &SpatialEdit,
        expected_parent: &str,
        enforce_parent: bool,
    ) -> Result<SpatialEditSite> {
        let site = self.resolve_edit_site(edit.target.as_deref())?;
        if enforce_parent
            && (edit.parent_id != expected_parent || edit.edit_id != edit.compute_identity()?)
        {
            return Err(invalid(
                "spatial edit parent_id or edit_id differs from active program",
            ));
        }
        if edit.site != site.index || edit.arguments.len() != edit.operation.arity() {
            return Err(invalid(
                "spatial edit site or operation arity differs from target site",
            ));
        }
        for argument in &edit.arguments {
            let valid = match argument {
                SpatialEditOperand::State { coordinates } => {
                    coordinates.iter().all(|&c| c < site.width)
                }
                SpatialEditOperand::Context { coordinates } => {
                    !site.rule && coordinates.iter().all(|&c| c < site.width)
                }
                SpatialEditOperand::Descriptor { coordinates } => {
                    site.rule && coordinates.iter().all(|&c| c < SPATIAL_DESCRIPTOR)
                }
                SpatialEditOperand::Definition { name } => {
                    site.callees.iter().any(|(callee, _)| callee == name)
                }
            };
            if !valid {
                return Err(invalid(
                    "spatial edit operand is invalid at this typed site",
                ));
            }
        }
        self.check_language_constraints(edit, &site)?;
        Ok(site)
    }

    /// Check whether an edit (even authored against an earlier language version with the same
    /// callable library) is admissible under the model's current language version.
    /// Returns `Ok(())` if admissible or `Err(reason)` explaining the refusal.
    pub fn check_spatial_edit_admissible(&self, edit: &SpatialEdit) -> Result<()> {
        let parent = self.program_id()?;
        self.check_spatial_edit_internal(edit, &parent, false)
            .map(|_| ())
    }

    /// Enumerate typed, shape-admissible spatial feature or acquisition rule edits
    /// satisfying the model's active language version (`L0`, `L1`, ...).
    pub fn enumerate_spatial_edits(
        &self,
        target: Option<&str>,
        limit: usize,
        seed: u64,
        shared_seed: bool,
    ) -> Result<Vec<SpatialEdit>> {
        let site = self.resolve_edit_site(target)?;
        let parent = self.program_id()?;
        let mut rng = NumericalSeed(if shared_seed {
            seed
        } else {
            seed ^ u64::from_str_radix(&parent[..16], 16).map_err(invalid)?
        });
        let mut seen = BTreeSet::new();
        let mut edits = Vec::new();
        for _ in 0..limit.saturating_mul(64) {
            if edits.len() == limit {
                break;
            }
            let operation = SpatialEditOperation::ALL[rng.index(SpatialEditOperation::ALL.len())];
            let arguments = (0..operation.arity())
                .map(|_| {
                    let choice = rng.index(2 + site.callees.len());
                    if choice >= 2 {
                        SpatialEditOperand::Definition {
                            name: site.callees[choice - 2].0.clone(),
                        }
                    } else if choice == 0 {
                        SpatialEditOperand::State {
                            coordinates: std::array::from_fn(|_| rng.index(site.width)),
                        }
                    } else if site.rule {
                        SpatialEditOperand::Descriptor {
                            coordinates: std::array::from_fn(|_| rng.index(SPATIAL_DESCRIPTOR)),
                        }
                    } else {
                        SpatialEditOperand::Context {
                            coordinates: std::array::from_fn(|_| rng.index(site.width)),
                        }
                    }
                })
                .collect();
            let mut edit = SpatialEdit {
                parent_id: parent.clone(),
                edit_id: String::new(),
                target: target.map(str::to_string),
                site: site.index,
                operation,
                arguments,
            };
            if self.check_language_constraints(&edit, &site).is_err() {
                continue;
            }
            edit.edit_id = edit.compute_identity()?;
            if seen.insert(edit.edit_id.clone()) {
                edits.push(edit);
            }
        }
        Ok(edits)
    }

    fn emit_edit_expression(
        body: &mut TensorProgram,
        edit: &SpatialEdit,
        site: &SpatialEditSite,
    ) -> usize {
        let mut values = Vec::with_capacity(edit.arguments.len());
        for operand in &edit.arguments {
            let op = match operand {
                SpatialEditOperand::State { coordinates } => Op::GatherColumns {
                    input: 0,
                    indices: coordinates.to_vec(),
                },
                SpatialEditOperand::Context { coordinates }
                | SpatialEditOperand::Descriptor { coordinates } => Op::GatherColumns {
                    input: 1,
                    indices: coordinates.to_vec(),
                },
                SpatialEditOperand::Definition { name } => Op::Call {
                    function: name.clone(),
                    arguments: vec![0, 1],
                },
            };
            let mut value = append(body, op);
            if matches!(operand, SpatialEditOperand::Definition { name } if site.callees.iter().any(|(n, w)| n == name && *w == 1))
            {
                value = append(
                    body,
                    Op::GatherColumns {
                        input: value,
                        indices: vec![0; SPATIAL_EDIT_WIDTH],
                    },
                );
            }
            values.push(value);
        }
        edit.operation.emit(body, &values)
    }

    /// Apply one typed spatial feature or acquisition rule edit on an isolated fork.
    pub fn apply_spatial_edit(&self, edit: &SpatialEdit, seed: u64) -> Result<(Self, String)> {
        self.apply_spatial_edit_impl(edit, seed, false)
    }

    /// Fork a capacity-matched seeded linear feature control with identical parameter budget.
    pub fn apply_spatial_edit_control(
        &self,
        edit: &SpatialEdit,
        seed: u64,
    ) -> Result<(Self, String)> {
        self.apply_spatial_edit_impl(edit, seed, true)
    }

    fn apply_spatial_edit_impl(
        &self,
        edit: &SpatialEdit,
        seed: u64,
        linear_control: bool,
    ) -> Result<(Self, String)> {
        let parent = self.program_id()?;
        let site = self.check_spatial_edit_internal(edit, &parent, true)?;
        if linear_control && site.rule {
            return Err(invalid("a linear feature control requires a feature edit"));
        }
        let name = if linear_control {
            format!("spatial_control::{}::{seed:016x}", edit.edit_id)
        } else {
            format!(
                "{}::{}",
                if site.rule { "rule" } else { "feature" },
                edit.edit_id
            )
        };
        if self.model.functions.numerical(&name).is_ok() {
            return Err(invalid("spatial edit definition already exists"));
        }
        let signature = if site.rule {
            self.spatial_score_abi(1)
        } else {
            self.spatial_feature_abi()
        };
        let mut body = self.spatial_body(signature);
        append(&mut body, Op::Argument { argument: 0 });
        append(&mut body, Op::Argument { argument: 1 });
        let mut rng = NumericalSeed(seed);
        let expression = if linear_control {
            let mut coords: Vec<_> = (0..site.width).collect();
            for i in 0..SPATIAL_EDIT_WIDTH.min(site.width) {
                let j = i + rng.index(site.width - i);
                coords.swap(i, j);
            }
            append(
                &mut body,
                Op::GatherColumns {
                    input: 0,
                    indices: coords
                        .into_iter()
                        .cycle()
                        .take(SPATIAL_EDIT_WIDTH)
                        .collect(),
                },
            )
        } else {
            Self::emit_edit_expression(&mut body, edit, &site)
        };
        let rows = if site.rule { 1 } else { SPATIAL_EDIT_WIDTH };
        let readout_name = format!("{name}::readout");
        let readout_param_spec = TensorParameter {
            name: readout_name.clone(),
            shape: vec![rows, SPATIAL_EDIT_WIDTH],
            float32: true,
        };
        body.parameters.push(readout_param_spec.clone());
        let projected = append(
            &mut body,
            Op::Linear {
                input: expression,
                weight: 0,
            },
        );
        body.output = if let Some(target) = &edit.target {
            let prev = append(
                &mut body,
                Op::Call {
                    function: target.clone(),
                    arguments: vec![0, 1],
                },
            );
            append(
                &mut body,
                Op::Add {
                    left: prev,
                    right: projected,
                },
            )
        } else {
            projected
        };

        let mut child = self.fork();
        let mut registry = (*child.model.functions).clone();
        if site.rule {
            // Zero-init rule delta so newly proposed A' starts bit-identical to target A!
            let readout_id = child.append_extra_parameter(readout_param_spec, None)?;
            register(&mut registry, &name, body)?;
            child
                .config
                .spatial_editor
                .as_mut()
                .expect("checked above")
                .rules
                .insert(name.clone(), vec![readout_id]);
            child.rebuild_compiled_graphs(registry)?;
            Ok((child, name))
        } else {
            // Random-init feature readout [16, 16], ZERO-init residual projection [width, 16]!
            let readout_id = child.append_extra_parameter(readout_param_spec, Some(&mut rng))?;
            let projection_name = format!("{name}::projection");
            let projection_spec = TensorParameter {
                name: projection_name.clone(),
                shape: vec![site.width, SPATIAL_EDIT_WIDTH],
                float32: true,
            };
            let projection_id = child.append_extra_parameter(projection_spec, None)?;
            registry.register(FuncDef::numerical(name.clone(), body)?)?;
            child.config.spatial_insertions.push(SpatialInsertion {
                function: name.clone(),
                readout_param: readout_id,
                projection_param: projection_id,
                readout_name,
                projection_name,
                is_control: linear_control,
            });
            child.config.active_trainable = Some(vec![readout_id, projection_id]);
            child.rebuild_compiled_graphs(registry)?;
            Ok((child, name))
        }
    }

    /// Encode three public frames and return the global CLS summary row `[width]` as LE FP32 bytes.
    pub fn summarize_history(
        &self,
        frames: [&GridWorldFrame; 3],
        roles: Option<&[Vec<f32>]>,
    ) -> Result<Vec<u8>> {
        let mut history = self.history_inputs(frames, roles)?;
        if let Some(ep) = self.episode_state_input(None)? {
            history.push(ep);
        }
        let enc_weights = &self.model.parameters[..self.encoder.parameters.len()];
        let (encoded, _) = self.model.executor.execute_inputs(
            &self.encoder,
            enc_weights,
            TensorInputs::Observations(&history),
            0,
            None,
            None,
        )?;
        let width = self.config.encoding.width();
        let mut bytes = vec![0u8; width * size_of::<f32>()];
        self.model.executor.read_tensor(&encoded, 0, &mut bytes)?;
        if bytes
            .chunks_exact(4)
            .any(|word| !encoding::read_f32(word).is_finite())
        {
            return Err(invalid("nonfinite spatial history summary"));
        }
        Ok(bytes)
    }

    fn spatial_edit_descriptor(
        &self,
        edit: &SpatialEdit,
        site: &SpatialEditSite,
    ) -> Result<[f32; SPATIAL_DESCRIPTOR]> {
        let mut values = [0.0f32; SPATIAL_DESCRIPTOR];
        let op_idx = SpatialEditOperation::ALL
            .iter()
            .position(|&op| op == edit.operation)
            .expect("complete spatial edit ops");
        values[op_idx] = 1.0;
        values[6] = f32::from(site.rule);
        values[7] = f32::from(edit.target.is_some());
        values[8] = edit.site as f32 / (1.0 + edit.site as f32);
        values[9] = (self.config.spatial_insertions.len() as f32).ln_1p();
        values[10] = (self
            .config
            .spatial_editor
            .as_ref()
            .map_or(0, |ed| ed.rules.len()) as f32)
            .ln_1p();
        values[11] = (self.config.language_version.constraints.len() as f32).ln_1p();

        let target_body = if let Some(name) = &edit.target {
            self.model.functions.numerical(name)?
        } else {
            self.model.functions.numerical(REFINE)?
        };
        let profile = |body: &TensorProgram, dst: &mut [f32]| {
            let denom = body.operations.len().max(1) as f32;
            for operation in &body.operations {
                let slot = match operation {
                    Op::Argument { .. } => 0,
                    Op::Zeros { .. } | Op::Parameter { .. } => 1,
                    Op::GatherColumns { .. } => 2,
                    Op::Linear { .. } | Op::MatMul { .. } => 3,
                    Op::Tanh { .. } | Op::SiluGate { .. } => 4,
                    Op::Add { .. } => 5,
                    Op::Subtract { .. } => 6,
                    Op::Multiply { .. } | Op::Divide { .. } => 7,
                    Op::Call { .. } => 8,
                    Op::Select { .. } => 9,
                    Op::Attention { .. } => 10,
                    _ => 11,
                };
                dst[slot] += 1.0 / denom;
            }
        };
        profile(target_body, &mut values[12..24]);
        for (i, operand) in edit.arguments.iter().enumerate() {
            let slot = 24 + 8 * i;
            let begin = 48 + SPATIAL_EDIT_WIDTH * i;
            match operand {
                SpatialEditOperand::State { coordinates } => {
                    values[slot] = 1.0;
                    for (j, &c) in coordinates.iter().enumerate() {
                        values[begin + j] =
                            (2.0 * c as f32 / (site.width.saturating_sub(1).max(1) as f32)) - 1.0;
                    }
                }
                SpatialEditOperand::Context { coordinates } => {
                    values[slot + 1] = 1.0;
                    for (j, &c) in coordinates.iter().enumerate() {
                        values[begin + j] =
                            (2.0 * c as f32 / (site.width.saturating_sub(1).max(1) as f32)) - 1.0;
                    }
                }
                SpatialEditOperand::Descriptor { coordinates } => {
                    values[slot + 2] = 1.0;
                    for (j, &c) in coordinates.iter().enumerate() {
                        values[begin + j] = (2.0 * c as f32
                            / (SPATIAL_DESCRIPTOR.saturating_sub(1).max(1) as f32))
                            - 1.0;
                    }
                }
                SpatialEditOperand::Definition { name } => {
                    values[slot + 3] = 1.0;
                    let body = self.model.functions.numerical(name)?;
                    profile(body, &mut values[begin..begin + 12]);
                    let digest = Sha256::digest(name.as_bytes());
                    for (j, &byte) in digest[..4].iter().enumerate() {
                        values[begin + 12 + j] = (byte as f32) / 127.5 - 1.0;
                    }
                    values[slot + 4] = (body.operations.len() as f32).ln_1p();
                    values[slot + 5] = (body.parameters.len() as f32).ln_1p();
                }
            }
        }
        Ok(values)
    }

    fn spatial_score_program(
        &self,
        history_summary: &[u8],
        edits: &[SpatialEdit],
        rule: &str,
        combined: bool,
    ) -> Result<(TensorProgram, Vec<NativeTensor>)> {
        let editor = self.spatial_editor()?;
        if !editor.rules.contains_key(rule) {
            return Err(invalid(
                "requested spatial acquisition rule is not registered",
            ));
        }
        let width = self.config.encoding.width();
        if history_summary.len() != width * size_of::<f32>()
            || history_summary
                .chunks_exact(4)
                .any(|w| !encoding::read_f32(w).is_finite())
        {
            return Err(invalid(format!(
                "history_summary requires {width} finite little-endian float32 values"
            )));
        }
        let parent = self.program_id()?;
        let mut widths = vec![width];
        widths.resize(1 + edits.len(), SPATIAL_DESCRIPTOR);
        let output_rows = edits
            .len()
            .checked_mul(if combined { 1 } else { 2 })
            .ok_or_else(|| invalid("too many spatial edit outputs"))?;
        let mut body = self.spatial_body(TensorSignature::Observations {
            input_widths: widths,
            output_rows,
            output_width: 1,
        });
        body.parameters = self.model.program().parameters.clone();
        let history_arg = append(&mut body, Op::Argument { argument: 0 });
        let history_row = append(
            &mut body,
            Op::Row {
                input: history_arg,
                row: 0,
            },
        );
        let mut hist_tensor = self.model.executor.allocate_tensor(TensorValueShape {
            rows: 1,
            columns: width,
            float32: true,
        })?;
        self.model
            .executor
            .write_tensor(&mut hist_tensor, 0, history_summary)?;
        let mut tensors = vec![hist_tensor];
        let mut outputs = Vec::with_capacity(output_rows);

        for (i, edit) in edits.iter().enumerate() {
            let site = self.check_spatial_edit_internal(edit, &parent, true)?;
            let features = self.spatial_edit_descriptor(edit, &site)?;
            let bytes = features
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>();
            let mut tensor = self.model.executor.allocate_tensor(TensorValueShape {
                rows: 1,
                columns: SPATIAL_DESCRIPTOR,
                float32: true,
            })?;
            self.model.executor.write_tensor(&mut tensor, 0, &bytes)?;
            tensors.push(tensor);
            let arg = append(&mut body, Op::Argument { argument: i + 1 });
            let desc_row = append(&mut body, Op::Row { input: arg, row: 0 });
            let args = vec![history_row, desc_row];
            let base = append(
                &mut body,
                Op::Call {
                    function: SPATIAL_EDITOR_BASE.into(),
                    arguments: args.clone(),
                },
            );
            let delta = append(
                &mut body,
                Op::Call {
                    function: rule.into(),
                    arguments: args,
                },
            );
            if combined {
                outputs.push(append(
                    &mut body,
                    Op::Add {
                        left: base,
                        right: delta,
                    },
                ));
            } else {
                outputs.extend([base, delta]);
            }
        }
        body.output = append(&mut body, Op::Stack { inputs: outputs });
        let query_name = "grid::query_edit_scores";
        let mut functions = (*self.model.functions).clone();
        register(&mut functions, query_name, body)?;
        let compiled = functions.compile_numerical(query_name, 1, 0, None)?;
        Ok((compiled, tensors))
    }

    /// Score all proposed edits using the ordinary spatial editor and selected immutable rule.
    pub fn score_spatial_edits(
        &self,
        history_summary: &[u8],
        edits: &[SpatialEdit],
        rule: &str,
    ) -> Result<Vec<SpatialEditScore>> {
        if edits.is_empty() {
            return Ok(Vec::new());
        }
        let (program, inputs) = self.spatial_score_program(history_summary, edits, rule, false)?;
        let (tensor, _) = self.model.executor.execute_inputs(
            &program,
            &self.model.parameters,
            TensorInputs::Observations(&inputs),
            0,
            None,
            None,
        )?;
        let mut bytes = vec![0u8; edits.len() * 2 * size_of::<f32>()];
        self.model.executor.read_tensor(&tensor, 0, &mut bytes)?;
        edits
            .iter()
            .zip(bytes.chunks_exact(8))
            .map(|(edit, row)| {
                let base_score = encoding::read_f32(&row[..4]);
                let rule_delta = encoding::read_f32(&row[4..]);
                if !base_score.is_finite() || !rule_delta.is_finite() {
                    return Err(invalid("nonfinite spatial edit score"));
                }
                Ok(SpatialEditScore {
                    parent_id: edit.parent_id.clone(),
                    edit_id: edit.edit_id.clone(),
                    base_score,
                    rule_delta,
                    rule_id: rule.into(),
                })
            })
            .collect()
    }

    /// Update only the selected rule's parameters on one observed preference pair.
    pub fn fit_spatial_edit_preference(
        &mut self,
        history_summary: &[u8],
        left: &SpatialEdit,
        right: &SpatialEdit,
        left_loss: f64,
        right_loss: f64,
        rule: &str,
        learning_rate: f32,
    ) -> Result<Option<SpatialPreferenceFit>> {
        if !left_loss.is_finite()
            || !right_loss.is_finite()
            || left_loss < 0.0
            || right_loss < 0.0
            || !learning_rate.is_finite()
            || learning_rate <= 0.0
        {
            return Err(invalid(
                "preference fit requires finite nonnegative losses and positive learning rate",
            ));
        }
        if left.edit_id == right.edit_id || left.target != right.target {
            return Err(invalid(
                "preference fit requires two distinct edits for the same target",
            ));
        }
        if left_loss == right_loss {
            let editor = self.spatial_editor()?;
            if !editor.rules.contains_key(rule) {
                return Err(invalid(
                    "requested spatial acquisition rule is not registered",
                ));
            }
            let parent = self.program_id()?;
            self.check_spatial_edit_internal(left, &parent, true)?;
            self.check_spatial_edit_internal(right, &parent, true)?;
            return Ok(None);
        }
        let (program, inputs) = self.spatial_score_program(
            history_summary,
            &[left.clone(), right.clone()],
            rule,
            true,
        )?;
        let editor = self.spatial_editor()?;
        let ids: Vec<usize> = if rule == SPATIAL_INITIAL_RULE {
            editor.base_parameters.to_vec()
        } else {
            editor.rules[rule].clone()
        };
        let states = ids
            .iter()
            .map(|id| {
                self.model
                    .optimizers
                    .get(id)
                    .map(|state| (state, learning_rate))
                    .ok_or_else(|| invalid("missing optimizer state for spatial rule parameter"))
            })
            .collect::<Result<Vec<_>>>()?;
        let loss = TensorLoss::WeightedBinary {
            negative: 1,
            positive: 0,
            outcome: left_loss < right_loss,
            weight: (left_loss - right_loss).abs() as f32,
        };
        let next = self
            .model
            .adaptation
            .completed_updates
            .checked_add(1)
            .ok_or_else(|| invalid("training step overflow"))?;
        let (updates, result) = self.model.executor.train_inputs(
            &self.model.parameters,
            &states,
            &[(&program, TensorInputs::Observations(&inputs), 0, None, loss)],
        )?;
        let result = self.model.publish_update(updates, result, next);
        Ok(Some(SpatialPreferenceFit {
            loss: result.mean_loss,
            grad_norm: result.gradient_norm,
            step: result.step,
            rule_id: rule.into(),
        }))
    }

    pub(super) fn editor_parameter_ids(&self) -> BTreeSet<usize> {
        let mut ids = BTreeSet::new();
        if let Some(ed) = &self.config.spatial_editor {
            ids.extend(ed.base_parameters);
            for rule_ids in ed.rules.values() {
                ids.extend(rule_ids);
            }
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_version_extension_is_deterministic_and_rejects_duplicates() {
        let l0 = LanguageVersion::default();
        assert!(l0.is_default());
        let l1 = l0
            .extended(LanguageConstraint::RequireStateContextCoupling)
            .unwrap();
        assert!(l1.version_id.starts_with("L1::"));
        assert!(!l1.is_default());
        assert!(l1
            .extended(LanguageConstraint::RequireStateContextCoupling)
            .is_err());
        let l1_again = l0
            .extended(LanguageConstraint::RequireStateContextCoupling)
            .unwrap();
        assert_eq!(l1, l1_again);
    }

    #[test]
    fn coupling_distinguishes_blind_state_read_from_state_context_product() {
        let empty = BTreeMap::new();
        let blind = SpatialEdit {
            parent_id: "p".into(),
            edit_id: "e1".into(),
            target: None,
            site: 0,
            operation: SpatialEditOperation::Tanh,
            arguments: vec![SpatialEditOperand::State {
                coordinates: [0; SPATIAL_EDIT_WIDTH],
            }],
        };
        let coupled = SpatialEdit {
            parent_id: "p".into(),
            edit_id: "e2".into(),
            target: None,
            site: 0,
            operation: SpatialEditOperation::Multiply,
            arguments: vec![
                SpatialEditOperand::State {
                    coordinates: [0; SPATIAL_EDIT_WIDTH],
                },
                SpatialEditOperand::Context {
                    coordinates: [1; SPATIAL_EDIT_WIDTH],
                },
            ],
        };
        assert!(!edit_coupling(&blind, &empty).interaction);
        assert!(edit_coupling(&coupled, &empty).interaction);
    }

    #[test]
    fn rebuild_registry_ablation_query_and_snapshot_contract() {
        use crate::causal_snapshot::{
            CausalSnapshotDescription, NativeAdaptation, OptimizerSnapshot,
        };

        let encoding = GridEncoding::SharedCellHead;
        let width = encoding.width();
        let role_width = Some(28usize);
        let loops = 1usize;

        let mut registry = graph::definitions(loops, encoding, role_width).unwrap();
        let base_params = registry.numerical(WORLD).unwrap().parameters.len();
        let mut extra_params: Vec<TensorParameter> = Vec::new();
        let mut insertions: Vec<SpatialInsertion> = Vec::new();
        fn push_param(
            extra_params: &mut Vec<TensorParameter>,
            base_params: usize,
            p: TensorParameter,
        ) -> usize {
            let id = base_params + extra_params.len();
            extra_params.push(p);
            id
        }

        let make_body = |signature: TensorSignature| TensorProgram {
            signature,
            parameters: Vec::new(),
            operations: Vec::new(),
            output: 0,
            vocabulary: GRID_COLORS,
            max_context: GRID_TOKENS,
        };
        let score_abi = |out: usize| TensorSignature::Pure {
            input_widths: vec![width, SPATIAL_DESCRIPTOR],
            output_width: out,
        };
        let feat_abi = TensorSignature::Spatial {
            input_widths: vec![width, width],
            output_width: SPATIAL_EDIT_WIDTH,
        };

        // 1. Install spatial editor (A0).
        let h_p = TensorParameter {
            name: "grid::editor::history".into(),
            shape: vec![SPATIAL_EDIT_WIDTH, width],
            float32: true,
        };
        let e_p = TensorParameter {
            name: "grid::editor::edit".into(),
            shape: vec![SPATIAL_EDIT_WIDTH, SPATIAL_DESCRIPTOR],
            float32: true,
        };
        let o_p = TensorParameter {
            name: "grid::editor::readout".into(),
            shape: vec![1, SPATIAL_EDIT_WIDTH],
            float32: true,
        };
        push_param(&mut extra_params, base_params, h_p.clone());
        push_param(&mut extra_params, base_params, e_p.clone());
        push_param(&mut extra_params, base_params, o_p.clone());

        let mut features = make_body(score_abi(SPATIAL_EDIT_WIDTH));
        features.parameters = vec![h_p, e_p];
        features.operations = vec![
            Op::Argument { argument: 0 },
            Op::Argument { argument: 1 },
            Op::Linear {
                input: 0,
                weight: 0,
            },
            Op::Linear {
                input: 1,
                weight: 1,
            },
            Op::Add { left: 2, right: 3 },
            Op::Tanh { input: 4 },
        ];
        features.output = 5;
        register(&mut registry, SPATIAL_EDITOR_FEATURES, features).unwrap();

        let mut base = make_body(score_abi(1));
        base.parameters.push(o_p);
        base.operations = vec![
            Op::Argument { argument: 0 },
            Op::Argument { argument: 1 },
            Op::Call {
                function: SPATIAL_EDITOR_FEATURES.into(),
                arguments: vec![0, 1],
            },
            Op::Linear {
                input: 2,
                weight: 0,
            },
        ];
        base.output = 3;
        register(&mut registry, SPATIAL_EDITOR_BASE, base).unwrap();

        let mut initial = make_body(score_abi(1));
        initial.operations.push(Op::Zeros { columns: 1 });
        register(&mut registry, SPATIAL_INITIAL_RULE, initial).unwrap();

        registry = rebuild_spatial_registry(
            loops,
            encoding,
            role_width,
            &insertions,
            &extra_params,
            &registry,
        )
        .unwrap();
        assert_eq!(
            registry
                .compile_numerical(WORLD, GRID_TOKENS, 0, None)
                .unwrap()
                .parameters
                .len(),
            base_params + extra_params.len()
        );

        // 2. Install F1.
        let f1_name = "feature::test_f1".to_string();
        let f1_ro_spec = TensorParameter {
            name: format!("{f1_name}::readout"),
            shape: vec![SPATIAL_EDIT_WIDTH, SPATIAL_EDIT_WIDTH],
            float32: true,
        };
        let f1_pr_spec = TensorParameter {
            name: format!("{f1_name}::projection"),
            shape: vec![width, SPATIAL_EDIT_WIDTH],
            float32: true,
        };
        let f1_ro = push_param(&mut extra_params, base_params, f1_ro_spec.clone());
        let f1_pr = push_param(&mut extra_params, base_params, f1_pr_spec.clone());
        let mut f1_body = make_body(feat_abi.clone());
        f1_body.parameters.push(f1_ro_spec);
        f1_body.operations = vec![
            Op::Argument { argument: 0 },
            Op::Argument { argument: 1 },
            Op::GatherColumns {
                input: 0,
                indices: (0..SPATIAL_EDIT_WIDTH).collect(),
            },
            Op::GatherColumns {
                input: 1,
                indices: (0..SPATIAL_EDIT_WIDTH).collect(),
            },
            Op::Multiply { left: 2, right: 3 },
            Op::Linear {
                input: 4,
                weight: 0,
            },
        ];
        f1_body.output = 5;
        registry
            .register(FuncDef::numerical(f1_name.clone(), f1_body).unwrap())
            .unwrap();
        insertions.push(SpatialInsertion {
            function: f1_name.clone(),
            readout_param: f1_ro,
            projection_param: f1_pr,
            readout_name: format!("{f1_name}::readout"),
            projection_name: format!("{f1_name}::projection"),
            is_control: false,
        });
        registry = rebuild_spatial_registry(
            loops,
            encoding,
            role_width,
            &insertions,
            &extra_params,
            &registry,
        )
        .unwrap();
        let (_, dc1) = registry
            .compile_numerical_with_intervention(REFINE, GRID_TOKENS, 0, None, Some(&f1_name))
            .unwrap();
        assert_eq!(dc1, 1);

        // 3. Install F2 composing F1.
        let f2_name = "feature::test_f2".to_string();
        let f2_ro_spec = TensorParameter {
            name: format!("{f2_name}::readout"),
            shape: vec![SPATIAL_EDIT_WIDTH, SPATIAL_EDIT_WIDTH],
            float32: true,
        };
        let f2_pr_spec = TensorParameter {
            name: format!("{f2_name}::projection"),
            shape: vec![width, SPATIAL_EDIT_WIDTH],
            float32: true,
        };
        let f2_ro = push_param(&mut extra_params, base_params, f2_ro_spec.clone());
        let f2_pr = push_param(&mut extra_params, base_params, f2_pr_spec.clone());
        let mut f2_body = make_body(feat_abi);
        f2_body.parameters.push(f2_ro_spec);
        f2_body.operations = vec![
            Op::Argument { argument: 0 },
            Op::Argument { argument: 1 },
            Op::Call {
                function: f1_name.clone(),
                arguments: vec![0, 1],
            },
            Op::GatherColumns {
                input: 1,
                indices: (0..SPATIAL_EDIT_WIDTH).collect(),
            },
            Op::Multiply { left: 2, right: 3 },
            Op::Linear {
                input: 4,
                weight: 0,
            },
        ];
        f2_body.output = 5;
        registry
            .register(FuncDef::numerical(f2_name.clone(), f2_body).unwrap())
            .unwrap();
        insertions.push(SpatialInsertion {
            function: f2_name.clone(),
            readout_param: f2_ro,
            projection_param: f2_pr,
            readout_name: format!("{f2_name}::readout"),
            projection_name: format!("{f2_name}::projection"),
            is_control: false,
        });
        registry = rebuild_spatial_registry(
            loops,
            encoding,
            role_width,
            &insertions,
            &extra_params,
            &registry,
        )
        .unwrap();
        let (_, dc_f1) = registry
            .compile_numerical_with_intervention(REFINE, GRID_TOKENS, 0, None, Some(&f1_name))
            .unwrap();
        let (_, dc_f2) = registry
            .compile_numerical_with_intervention(REFINE, GRID_TOKENS, 0, None, Some(&f2_name))
            .unwrap();
        assert_eq!(dc_f1, 2);
        assert_eq!(dc_f2, 1);

        // 4. Install A1 and A2(A1) rules + compile query_edit_scores (combined=false & true).
        let a1_name = "rule::test_a1".to_string();
        let a1_ro_spec = TensorParameter {
            name: format!("{a1_name}::readout"),
            shape: vec![1, SPATIAL_EDIT_WIDTH],
            float32: true,
        };
        push_param(&mut extra_params, base_params, a1_ro_spec.clone());
        let mut a1_body = make_body(score_abi(1));
        a1_body.parameters.push(a1_ro_spec);
        a1_body.operations = vec![
            Op::Argument { argument: 0 },
            Op::Argument { argument: 1 },
            Op::Call {
                function: SPATIAL_EDITOR_FEATURES.into(),
                arguments: vec![0, 1],
            },
            Op::GatherColumns {
                input: 1,
                indices: (0..SPATIAL_EDIT_WIDTH).collect(),
            },
            Op::Multiply { left: 2, right: 3 },
            Op::Linear {
                input: 4,
                weight: 0,
            },
            Op::Call {
                function: SPATIAL_INITIAL_RULE.into(),
                arguments: vec![0, 1],
            },
            Op::Add { left: 6, right: 5 },
        ];
        a1_body.output = 7;
        register(&mut registry, &a1_name, a1_body).unwrap();

        let a2_name = "rule::test_a2".to_string();
        let a2_ro_spec = TensorParameter {
            name: format!("{a2_name}::readout"),
            shape: vec![1, SPATIAL_EDIT_WIDTH],
            float32: true,
        };
        push_param(&mut extra_params, base_params, a2_ro_spec.clone());
        let mut a2_body = make_body(score_abi(1));
        a2_body.parameters.push(a2_ro_spec);
        a2_body.operations = vec![
            Op::Argument { argument: 0 },
            Op::Argument { argument: 1 },
            Op::Call {
                function: a1_name.clone(),
                arguments: vec![0, 1],
            },
            Op::GatherColumns {
                input: 2,
                indices: vec![0; SPATIAL_EDIT_WIDTH],
            },
            Op::GatherColumns {
                input: 1,
                indices: (0..SPATIAL_EDIT_WIDTH).collect(),
            },
            Op::Multiply { left: 3, right: 4 },
            Op::Linear {
                input: 5,
                weight: 0,
            },
            Op::Call {
                function: a1_name.clone(),
                arguments: vec![0, 1],
            },
            Op::Add { left: 7, right: 6 },
        ];
        a2_body.output = 8;
        register(&mut registry, &a2_name, a2_body).unwrap();
        registry = rebuild_spatial_registry(
            loops,
            encoding,
            role_width,
            &insertions,
            &extra_params,
            &registry,
        )
        .unwrap();

        for combined in [false, true] {
            let mut qreg = registry.clone();
            let mut q = make_body(TensorSignature::Observations {
                input_widths: vec![width, SPATIAL_DESCRIPTOR, SPATIAL_DESCRIPTOR],
                output_rows: if combined { 2 } else { 4 },
                output_width: 1,
            });
            q.parameters = registry.numerical(WORLD).unwrap().parameters.clone();
            let h = append(&mut q, Op::Argument { argument: 0 });
            let hr = append(&mut q, Op::Row { input: h, row: 0 });
            let mut outs = Vec::new();
            for i in 0..2 {
                let d = append(&mut q, Op::Argument { argument: i + 1 });
                let dr = append(&mut q, Op::Row { input: d, row: 0 });
                let b = append(
                    &mut q,
                    Op::Call {
                        function: SPATIAL_EDITOR_BASE.into(),
                        arguments: vec![hr, dr],
                    },
                );
                let r = append(
                    &mut q,
                    Op::Call {
                        function: a2_name.clone(),
                        arguments: vec![hr, dr],
                    },
                );
                if combined {
                    outs.push(append(&mut q, Op::Add { left: b, right: r }));
                } else {
                    outs.extend([b, r]);
                }
            }
            q.output = append(&mut q, Op::Stack { inputs: outs });
            register(&mut qreg, "grid::query_edit_scores", q).unwrap();
            let compiled = qreg
                .compile_numerical("grid::query_edit_scores", 1, 0, None)
                .unwrap();
            assert_eq!(compiled.parameters.len(), base_params + extra_params.len());
        }

        // 5. Verify CausalSnapshotDescription::tensors() passes with all extra parameters in trainable + optimizers.
        let total = base_params + extra_params.len();
        let optimizers = (0..total)
            .map(|parameter| OptimizerSnapshot { parameter, step: 0 })
            .collect();
        let adaptation = NativeAdaptation {
            trainable: (0..total).collect(),
            ..Default::default()
        };
        let desc = CausalSnapshotDescription::new(
            Arc::new(registry),
            WORLD.into(),
            [0u8; 32],
            optimizers,
            adaptation,
            Vec::new(),
        );
        let tensors = desc.tensors().unwrap();
        assert_eq!(tensors.len(), total * 4);
    }
}
