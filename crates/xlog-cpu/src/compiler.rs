//! Unified pure-CPU compilation of ordinary Datalog, 3-valued WFS, and single-agent
//! founded FAEEL programs onto canonical [`xlog_ir::ExecutionPlan`] strata.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use xlog_core::{RelId, Result, Schema, XlogError};
use xlog_ir::{ExecutionPlan, JoinType, RirNode};
use xlog_logic::ast::{
    Atom, BodyLiteral, CompOp, Comparison, Constraint, EpistemicLiteral, EpistemicMode,
    EpistemicOp, PredColumn, PredDecl, Program, Rule, Term, TypeRef,
};
use xlog_logic::{normalize_program_for_execution, parse_program, Compiler};

use crate::value::{ScalarValue, Tuple};

/// Internal prefix for the lower-bound (`know` / definitely true) extension of a WFS predicate.
pub(crate) const LOWER_PREFIX: &str = "__xlog_cpu_lower_";
/// Internal prefix for the upper-bound (`possible` / not-false) extension of a WFS predicate.
pub(crate) const UPPER_PREFIX: &str = "__xlog_cpu_upper_";
/// Internal prefix for frozen upper-bound snapshots passed into the WFS `lower` pass.
pub(crate) const WFS_UPPER_SNAP_PREFIX: &str = "__xlog_cpu_wfs_upper_";
/// Internal prefix for frozen lower-bound snapshots passed into the WFS `upper` pass.
pub(crate) const WFS_LOWER_SNAP_PREFIX: &str = "__xlog_cpu_wfs_lower_";
/// Internal prefix for compiled constraint violation relations.
pub(crate) const CONSTRAINT_PREFIX: &str = "__xlog_cpu_constraint_";
/// Internal prefix for compiled query result relations.
pub(crate) const QUERY_PREFIX: &str = "__xlog_cpu_query_";

/// One compiled ordinary pass backed by a canonical [`ExecutionPlan`].
#[derive(Debug, Clone)]
pub(crate) struct CompiledOrdinaryPass {
    /// Canonical XLOG execution plan emitted by [`xlog_logic::Compiler`].
    pub(crate) plan: ExecutionPlan,
    /// RelId -> relation name inverse mapping for this pass.
    pub(crate) id_to_name: HashMap<RelId, String>,
    /// Schemas inferred by [`xlog_logic::Compiler`] for this pass.
    pub(crate) schemas: HashMap<String, Schema>,
    /// Whether every rule body in this pass is strictly positive monotone (DRed-eligible).
    pub(crate) is_positive_monotone: bool,
    /// Whether the SCC contains recursion.
    pub(crate) is_recursive: bool,
}

/// Three-pass Van Gelder alternating-fixpoint plan for a non-monotone / WFS / FAEEL SCC.
#[derive(Debug, Clone)]
pub(crate) struct CompiledWfsPass {
    /// Over-approximation pass (internal negations dropped) producing `U_0`.
    pub(crate) overapprox: CompiledOrdinaryPass,
    /// Lower-bound pass (internal `not q` reads frozen `U_k`, `know q` reads `L_k`, `possible q` reads `U_k`).
    pub(crate) lower: CompiledOrdinaryPass,
    /// Upper-bound pass (internal `not q` reads frozen `L_{k+1}`, `know q` reads `L_{k+1}`, `possible q` reads `U_k`).
    pub(crate) upper: CompiledOrdinaryPass,
    /// Predicates computed in this SCC.
    pub(crate) head_predicates: Vec<String>,
    /// `(source_predicate, snapshot_predicate)` pairs copied from `U` into `lower`.
    pub(crate) upper_snapshots: Vec<(String, String)>,
    /// `(source_predicate, snapshot_predicate)` pairs copied from `L` into `upper`/`lower`.
    pub(crate) lower_snapshots: Vec<(String, String)>,
    /// Maximum alternating-fixpoint iterations allowed by program directives.
    pub(crate) directive_max_iterations: usize,
    /// `true` when this SCC contains cyclic negation or internal epistemic modals requiring
    /// Van Gelder alternating-fixpoint iteration; `false` when it only propagates 3-valued `(L, U)`
    /// bounds from strictly lower WFS strata in a single pass.
    pub(crate) is_cyclic_negation: bool,
}

/// Execution kind for one topologically ordered stratum (SCC) in [`CpuProgram`].
#[derive(Debug, Clone)]
pub(crate) enum CompiledStratumKind {
    /// Ordinary monotone or stratified SCC evaluated once (or via 3-phase DRed IVM).
    Ordinary(Box<CompiledOrdinaryPass>),
    /// Non-monotone WFS / single-agent FAEEL SCC evaluated via alternating fixpoint `(L, U)`.
    Wfs(Box<CompiledWfsPass>),
}

/// One topologically ordered stratum in a [`CpuProgram`].
#[derive(Debug, Clone)]
pub(crate) struct CompiledStratum {
    /// Head predicates owned by this stratum.
    pub(crate) head_predicates: Vec<String>,
    /// External predicate dependencies (including `__xlog_cpu_lower_*` / `__xlog_cpu_upper_*`)
    /// read by rules in this stratum.
    pub(crate) dependencies: BTreeSet<String>,
    /// Compiled execution plan for this stratum.
    pub(crate) kind: CompiledStratumKind,
}

/// Source rule retained for on-demand targeted Why-Provenance explanation.
#[derive(Debug, Clone)]
pub(crate) struct ProvenanceRule {
    /// Zero-based rule index in the normalized program.
    pub(crate) index: usize,
    /// Original normalized AST rule.
    pub(crate) rule: Rule,
    /// Formatted rule string for human/machine explanation.
    pub(crate) rule_text: String,
}

/// Rules with a common head share its strongly connected component (SCC).
#[derive(Debug, Clone, Default)]
pub(crate) struct ProvenanceHead {
    pub(crate) rules: Vec<ProvenanceRule>,
    pub(crate) component: Option<usize>,
}

pub(crate) fn index_provenance_rules<'a>(
    rules: impl Iterator<Item = &'a Rule>,
    components: &[Vec<String>],
) -> HashMap<String, ProvenanceHead> {
    let mut heads: HashMap<String, ProvenanceHead> = HashMap::new();
    for (index, rule) in rules.enumerate() {
        heads
            .entry(rule.head.predicate.clone())
            .or_default()
            .rules
            .push(ProvenanceRule {
                index,
                rule: rule.clone(),
                rule_text: format_rule_text(rule),
            });
    }
    for (id, members) in components.iter().enumerate() {
        for name in members {
            if let Some(head) = heads.get_mut(name) {
                head.component = Some(id);
            }
        }
    }
    heads
}

/// Compiled constraint check descriptor.
#[derive(Debug, Clone)]
pub(crate) struct CompiledConstraint {
    /// Zero-based authored constraint index.
    pub(crate) index: usize,
    /// Materialized relation name holding violating bindings (non-empty iff violated).
    pub(crate) relation_name: String,
    /// Human-readable constraint text.
    pub(crate) description: String,
    /// Ordered distinct variable names projected into each witness tuple.
    pub(crate) witness_columns: Vec<String>,
}

/// Compiled query descriptor.
#[derive(Debug, Clone)]
pub(crate) struct CompiledQuery {
    /// Materialized relation name holding query outputs.
    pub(crate) relation_name: String,
}

/// A compiled pure-CPU XLOG program ready to instantiate one or more [`crate::CpuSession`]s.
///
/// Compiles the authored `.xlog` program once using `xlog-logic`'s parser,
/// normalizer, and RIR compiler (`xlog_logic::Compiler`), separating static rules
/// from dynamic typed EDB facts so callers never interpolate user data into source text.
#[derive(Debug, Clone)]
pub struct CpuProgram {
    /// Canonical schemas for all declared and derived predicates.
    pub(crate) schemas: HashMap<String, Schema>,
    /// Predicates evaluated in a 3-valued WFS/FAEEL SCC (have distinct `L` and `U` extensions).
    pub(crate) wfs_predicates: HashSet<String>,
    /// Static ground EDB facts authored directly inside the `.xlog` source.
    pub(crate) static_facts: HashMap<String, Vec<Tuple>>,
    /// Topologically ordered executable strata (bottom-up).
    pub(crate) strata: Vec<CompiledStratum>,
    /// Authored integrity constraints compiled into final check relations.
    pub(crate) constraints: Vec<CompiledConstraint>,
    /// Authored queries compiled into final query relations.
    pub(crate) queries: Vec<CompiledQuery>,
    /// Normalized derivation rules indexed by head predicate for on-demand Why-Provenance.
    pub(crate) rules_by_head: HashMap<String, ProvenanceHead>,
    /// Whether the program explicitly declares `#pragma epistemic_mode = faeel` or modal literals.
    pub(crate) has_epistemic_modals: bool,
}

impl CpuProgram {
    /// Parse, normalize, and compile an `.xlog` source program for pure-CPU execution.
    pub fn compile(source: &str) -> Result<Self> {
        let parsed = parse_program(source)?;
        Self::from_program(parsed)
    }

    /// Normalize and compile an already-parsed [`Program`] for pure-CPU execution.
    pub fn from_program(program: Program) -> Result<Self> {
        let normalized = normalize_program_for_execution(program)?;
        compile_normalized_program(normalized)
    }

    /// Return the schema map for all declared and inferred user predicates.
    pub fn schemas(&self) -> &HashMap<String, Schema> {
        &self.schemas
    }

    /// Look up the [`Schema`] of a user predicate by name.
    pub fn schema(&self, predicate: &str) -> Option<&Schema> {
        self.schemas.get(predicate)
    }

    /// Return `true` if `predicate` is computed by a 3-valued WFS/FAEEL stratum.
    pub fn is_three_valued(&self, predicate: &str) -> bool {
        self.wfs_predicates.contains(predicate)
    }

    /// Return `true` if the compiled program contains epistemic modal operators (`know`/`possible`).
    pub fn has_epistemic_modals(&self) -> bool {
        self.has_epistemic_modals
    }

    /// Return the number of compiled topological strata (SCCs).
    pub fn stratum_count(&self) -> usize {
        self.strata.len()
    }

    /// Return the number of authored queries compiled in this program.
    pub fn query_count(&self) -> usize {
        self.queries.len()
    }

    /// Return the number of authored integrity constraints compiled in this program.
    pub fn constraint_count(&self) -> usize {
        self.constraints.len()
    }
}

fn compile_normalized_program(program: Program) -> Result<CpuProgram> {
    if !program.prob_facts.is_empty() || !program.annotated_disjunctions.is_empty() {
        return Err(XlogError::Compilation(
            "xlog-cpu executes deterministic Datalog/WFS/FAEEL programs; probabilistic facts \
             belong to xlog-prob"
                .to_string(),
        ));
    }
    if program.directives.epistemic_mode == Some(EpistemicMode::G91) {
        return Err(XlogError::UnsupportedEpistemicConstruct {
            construct: "#pragma epistemic_mode = g91".to_string(),
            context: "xlog-cpu implements single-agent founded FAEEL semantics".to_string(),
        });
    }

    let has_epistemic_modals = program_has_epistemic(&program);

    // Step 1: Infer authoritative schemas across all predicates via a monotone
    // shadow copy compiled by `xlog_logic::Compiler` (same technique as `xlog-gpu`).
    let mut schemas = infer_global_schemas(&program)?;

    // Step 2: Partition static facts (`body.is_empty()`) from derivation rules.
    let mut static_facts: HashMap<String, Vec<Tuple>> = HashMap::new();
    let mut derivation_rules: Vec<Rule> = Vec::new();
    for rule in &program.rules {
        if rule.body.is_empty() {
            let pred = &rule.head.predicate;
            let schema = schemas.get(pred).ok_or_else(|| {
                XlogError::Compilation(format!("Missing schema for static fact predicate '{pred}'"))
            })?;
            if rule.head.terms.len() != schema.arity() {
                return Err(XlogError::Type(format!(
                    "Static fact '{pred}' arity mismatch: expected {}, got {}",
                    schema.arity(),
                    rule.head.terms.len()
                )));
            }
            let mut row = Vec::with_capacity(schema.arity());
            for (col_idx, term) in rule.head.terms.iter().enumerate() {
                let ty = schema.column_type(col_idx).ok_or_else(|| {
                    XlogError::Type(format!("Schema missing column {col_idx} for '{pred}'"))
                })?;
                row.push(ScalarValue::from_ground_term(term, ty)?);
            }
            static_facts
                .entry(pred.clone())
                .or_default()
                .push(Tuple::new(row));
        } else {
            derivation_rules.push(rule.clone());
        }
    }

    // Step 3: Tarjan SCC decomposition over all derived predicates (treating
    // positive, negated, and epistemic dependencies uniformly).
    let head_preds: BTreeSet<String> = derivation_rules
        .iter()
        .map(|r| r.head.predicate.clone())
        .collect();
    let sccs = compute_topological_sccs(&head_preds, &derivation_rules);

    // Step 4: Retain the same component membership for on-demand explanations.
    let rules_by_head = index_provenance_rules(derivation_rules.iter(), &sccs);

    // Step 5: Compile each SCC in bottom-up topological order.
    let mut strata: Vec<CompiledStratum> = Vec::with_capacity(sccs.len());
    let mut wfs_predicates: HashSet<String> = HashSet::new();
    let directive_max_iterations =
        (program.directives.max_recursion_depth_or_default() as usize).max(1);

    for scc_preds in sccs {
        let scc_set: HashSet<&str> = scc_preds.iter().map(String::as_str).collect();
        let scc_rules: Vec<Rule> = derivation_rules
            .iter()
            .filter(|r| scc_set.contains(r.head.predicate.as_str()))
            .cloned()
            .collect();

        // Determine if this SCC has any internal negation/modal cycle or depends non-modally
        // on a strictly lower 3-valued WFS predicate (which propagates 3-valued truth).
        let mut has_internal_negation_or_modal = false;
        let mut has_internal_positive_edge = false;
        let mut depends_non_modally_on_lower_wfs = false;
        for rule in &scc_rules {
            for lit in &rule.body {
                match lit {
                    BodyLiteral::Positive(atom) if scc_set.contains(atom.predicate.as_str()) => {
                        has_internal_positive_edge = true;
                    }
                    BodyLiteral::Negated(atom) if scc_set.contains(atom.predicate.as_str()) => {
                        has_internal_negation_or_modal = true;
                    }
                    BodyLiteral::Epistemic(epi)
                        if scc_set.contains(epi.atom.predicate.as_str()) =>
                    {
                        has_internal_negation_or_modal = true;
                    }
                    BodyLiteral::Positive(atom) | BodyLiteral::Negated(atom)
                        if wfs_predicates.contains(&atom.predicate) =>
                    {
                        depends_non_modally_on_lower_wfs = true;
                    }
                    _ => {}
                }
            }
        }

        if has_internal_negation_or_modal || depends_non_modally_on_lower_wfs {
            // Compile as 3-valued WFS / single-agent founded FAEEL stratum.
            let wfs_pass = compile_wfs_scc(
                &scc_preds,
                &scc_rules,
                &schemas,
                &wfs_predicates,
                &program,
                directive_max_iterations,
                has_internal_negation_or_modal,
            )?;
            let dependencies = collect_external_dependencies(&scc_rules, &scc_set, &wfs_predicates);
            for pred in &scc_preds {
                wfs_predicates.insert(pred.clone());
                if let Some(schema) = schemas.get(pred).cloned() {
                    schemas.insert(lower_rel_name(pred), schema.clone());
                    schemas.insert(upper_rel_name(pred), schema);
                }
            }
            strata.push(CompiledStratum {
                head_predicates: scc_preds,
                dependencies,
                kind: CompiledStratumKind::Wfs(Box::new(wfs_pass)),
            });
        } else {
            // Stratified / monotone SCC: rewrite strictly-lower epistemic literals
            // to their materialized `L`/`U` (or ordinary) relations and compile via `Compiler`.
            let rewritten_rules: Vec<Rule> = scc_rules
                .iter()
                .map(|r| rewrite_lower_modals_in_rule(r, &wfs_predicates))
                .collect();
            let dependencies = collect_external_dependencies(&scc_rules, &scc_set, &wfs_predicates);
            let mut pass = compile_ordinary_scc(&rewritten_rules, &schemas, &program)?;
            pass.is_recursive = has_internal_positive_edge;
            strata.push(CompiledStratum {
                head_predicates: scc_preds,
                dependencies,
                kind: CompiledStratumKind::Ordinary(Box::new(pass)),
            });
        }
    }

    // Step 6: Compile authored integrity constraints and queries as final check strata
    // so they share the exact same `ExecutionPlan` evaluator and modal `(L, U)` bindings.
    let mut constraints = Vec::with_capacity(program.constraints.len());
    for (idx, constraint) in program.constraints.iter().enumerate() {
        let rel_name = format!("{CONSTRAINT_PREFIX}{idx}");
        let rewritten_body = rewrite_lower_modals_in_body(&constraint.body, &wfs_predicates);
        let (head_terms, witness_columns) = build_constraint_witness_projection(&rewritten_body);
        let check_rule = Rule {
            head: Atom {
                predicate: rel_name.clone(),
                terms: head_terms,
            },
            body: rewritten_body,
        };
        let empty_set: HashSet<&str> = HashSet::new();
        let dependencies = collect_external_dependencies(
            std::slice::from_ref(&Rule {
                head: check_rule.head.clone(),
                body: constraint.body.clone(),
            }),
            &empty_set,
            &wfs_predicates,
        );
        if witness_columns.is_empty() {
            schemas.insert(rel_name.clone(), Schema::new(Vec::new()));
        }
        let pass = compile_ordinary_scc(std::slice::from_ref(&check_rule), &schemas, &program)?;
        let witness_schema = pass
            .schemas
            .get(&rel_name)
            .cloned()
            .unwrap_or_else(|| Schema::new(Vec::new()));
        schemas.insert(rel_name.clone(), witness_schema);
        strata.push(CompiledStratum {
            head_predicates: vec![rel_name.clone()],
            dependencies,
            kind: CompiledStratumKind::Ordinary(Box::new(pass)),
        });
        constraints.push(CompiledConstraint {
            index: constraint.authored_index.unwrap_or(idx),
            relation_name: rel_name,
            description: format_constraint_text(constraint),
            witness_columns,
        });
    }

    let mut queries = Vec::with_capacity(program.queries.len());
    for (idx, query) in program.queries.iter().enumerate() {
        let rel_name = format!("{QUERY_PREFIX}{idx}");
        let (head_terms, query_schema) = build_query_projection(&query.atom, &schemas)?;
        let query_rule = Rule {
            head: Atom {
                predicate: rel_name.clone(),
                terms: head_terms,
            },
            body: vec![BodyLiteral::Positive(query.atom.clone())],
        };
        let mut dependencies = BTreeSet::new();
        dependencies.insert(query.atom.predicate.clone());
        schemas.insert(rel_name.clone(), query_schema);
        let pass = compile_ordinary_scc(std::slice::from_ref(&query_rule), &schemas, &program)?;
        strata.push(CompiledStratum {
            head_predicates: vec![rel_name.clone()],
            dependencies,
            kind: CompiledStratumKind::Ordinary(Box::new(pass)),
        });
        queries.push(CompiledQuery {
            relation_name: rel_name,
        });
    }

    // Remove synthetic internal snapshot schemas from public `schemas`, keeping user predicates.
    let user_schemas = schemas
        .into_iter()
        .filter(|(k, _)| {
            !k.starts_with(WFS_UPPER_SNAP_PREFIX)
                && !k.starts_with(WFS_LOWER_SNAP_PREFIX)
                && !k.starts_with("__xlog_query_")
        })
        .collect();

    Ok(CpuProgram {
        schemas: user_schemas,
        wfs_predicates,
        static_facts,
        strata,
        constraints,
        queries,
        rules_by_head,
        has_epistemic_modals,
    })
}

pub(crate) fn lower_rel_name(pred: &str) -> String {
    format!("{LOWER_PREFIX}{pred}")
}

pub(crate) fn upper_rel_name(pred: &str) -> String {
    format!("{UPPER_PREFIX}{pred}")
}

fn program_has_epistemic(program: &Program) -> bool {
    program.rules.iter().any(|r| {
        r.body
            .iter()
            .any(|l| matches!(l, BodyLiteral::Epistemic(_)))
    }) || program.constraints.iter().any(|c| {
        c.body
            .iter()
            .any(|l| matches!(l, BodyLiteral::Epistemic(_)))
    })
}

fn infer_global_schemas(program: &Program) -> Result<HashMap<String, Schema>> {
    // Convert every negated and epistemic body literal into a positive atom in a
    // temporary monotone shadow copy so `xlog_logic::Compiler` infers authoritative
    // schemas for every declared and derived predicate (even across WFS cycles).
    let mut shadow = program.clone();
    shadow.constraints.clear();
    shadow.queries.clear();
    shadow.authored_constraint_source_bound = Some(0);
    for rule in &mut shadow.rules {
        for lit in &mut rule.body {
            match lit {
                BodyLiteral::Negated(atom) => {
                    *lit = BodyLiteral::Positive(atom.clone());
                }
                BodyLiteral::Epistemic(epi) => {
                    *lit = BodyLiteral::Positive(epi.atom.clone());
                }
                _ => {}
            }
        }
    }
    let mut compiler = Compiler::new();
    compiler.infer_schemas_prepared(&shadow)?;
    let mut schemas = compiler.schemas().clone();

    // Ensure every explicitly declared predicate has a schema even if unused in rules.
    for decl in &program.predicates {
        schemas
            .entry(decl.name.clone())
            .or_insert_with(|| schema_from_pred_decl(decl));
    }
    Ok(schemas)
}

fn schema_from_pred_decl(decl: &PredDecl) -> Schema {
    let cols = if !decl.columns.is_empty() {
        decl.columns
            .iter()
            .enumerate()
            .map(|(i, col)| {
                let name = col.name.clone().unwrap_or_else(|| format!("col_{i}"));
                let ty = match col.typ {
                    TypeRef::Scalar(st) => st,
                    _ => xlog_core::ScalarType::Symbol,
                };
                (name, ty)
            })
            .collect()
    } else {
        decl.types
            .iter()
            .enumerate()
            .map(|(i, typ)| {
                let ty = match typ {
                    TypeRef::Scalar(st) => *st,
                    _ => xlog_core::ScalarType::Symbol,
                };
                (format!("col_{i}"), ty)
            })
            .collect()
    };
    Schema::new(cols)
}

fn pred_decl_from_schema(name: &str, schema: &Schema) -> PredDecl {
    let mut types = Vec::with_capacity(schema.arity());
    let mut columns = Vec::with_capacity(schema.arity());
    for i in 0..schema.arity() {
        let ty = schema
            .column_type(i)
            .unwrap_or(xlog_core::ScalarType::Symbol);
        let col_name = schema
            .columns
            .get(i)
            .map(|(n, _)| n.clone())
            .unwrap_or_else(|| format!("col_{i}"));
        types.push(TypeRef::Scalar(ty));
        columns.push(PredColumn {
            name: Some(col_name),
            typ: TypeRef::Scalar(ty),
        });
    }
    PredDecl {
        name: name.to_string(),
        types,
        columns,
        is_private: false,
    }
}

fn build_subprogram(
    rules: &[Rule],
    schemas: &HashMap<String, Schema>,
    base_program: &Program,
    extra_preds: &[(String, Schema)],
) -> Program {
    let mut sub = Program::new();
    sub.domains = base_program.domains.clone();
    sub.directives = base_program.directives.clone();
    sub.authored_constraint_source_bound = Some(0);

    // Collect all predicate names referenced by `rules` (heads + bodies).
    let mut referenced: BTreeSet<String> = BTreeSet::new();
    for rule in rules {
        referenced.insert(rule.head.predicate.clone());
        for lit in &rule.body {
            match lit {
                BodyLiteral::Positive(a) | BodyLiteral::Negated(a) => {
                    referenced.insert(a.predicate.clone());
                }
                BodyLiteral::Epistemic(e) => {
                    referenced.insert(e.atom.predicate.clone());
                }
                _ => {}
            }
        }
    }

    let extra_map: HashMap<&str, &Schema> = extra_preds
        .iter()
        .map(|(name, schema)| (name.as_str(), schema))
        .collect();

    for name in referenced {
        if let Some(schema) = extra_map
            .get(name.as_str())
            .copied()
            .or_else(|| schemas.get(&name))
        {
            sub.predicates.push(pred_decl_from_schema(&name, schema));
        }
    }

    sub.rules = rules.to_vec();
    sub
}

fn compile_ordinary_scc(
    rules: &[Rule],
    schemas: &HashMap<String, Schema>,
    base_program: &Program,
) -> Result<CompiledOrdinaryPass> {
    compile_ordinary_scc_with_extras(rules, schemas, base_program, &[])
}

fn compile_ordinary_scc_with_extras(
    rules: &[Rule],
    schemas: &HashMap<String, Schema>,
    base_program: &Program,
    extra_preds: &[(String, Schema)],
) -> Result<CompiledOrdinaryPass> {
    let sub = build_subprogram(rules, schemas, base_program, extra_preds);
    let mut compiler = Compiler::new();
    let plan = compiler.compile_prepared_program(&sub)?;
    let id_to_name: HashMap<RelId, String> = compiler
        .rel_ids()
        .iter()
        .map(|(name, &id)| (id, name.clone()))
        .collect();
    let compiled_schemas = compiler.schemas().clone();
    let is_positive_monotone = plan
        .rules_by_scc
        .iter()
        .flatten()
        .all(|r| !rir_contains_non_monotonic_ops(&r.body));
    let is_recursive = plan.sccs.iter().any(|scc| scc.is_recursive);
    Ok(CompiledOrdinaryPass {
        plan,
        id_to_name,
        schemas: compiled_schemas,
        is_positive_monotone,
        is_recursive,
    })
}

fn compile_wfs_scc(
    scc_preds: &[String],
    scc_rules: &[Rule],
    schemas: &HashMap<String, Schema>,
    lower_wfs_preds: &HashSet<String>,
    base_program: &Program,
    directive_max_iterations: usize,
    is_cyclic_negation: bool,
) -> Result<CompiledWfsPass> {
    let scc_set: HashSet<&str> = scc_preds.iter().map(String::as_str).collect();

    let mut upper_snapshots: Vec<(String, String)> = Vec::new();
    let mut lower_snapshots: Vec<(String, String)> = Vec::new();
    let mut extra_preds: Vec<(String, Schema)> = Vec::new();

    for pred in scc_preds {
        let schema = schemas.get(pred).cloned().ok_or_else(|| {
            XlogError::Compilation(format!("Missing schema for WFS predicate '{pred}'"))
        })?;
        let upper_snap = format!("{WFS_UPPER_SNAP_PREFIX}{pred}");
        let lower_snap = format!("{WFS_LOWER_SNAP_PREFIX}{pred}");
        upper_snapshots.push((pred.clone(), upper_snap.clone()));
        lower_snapshots.push((pred.clone(), lower_snap.clone()));
        extra_preds.push((upper_snap, schema.clone()));
        extra_preds.push((lower_snap, schema));
    }

    let upper_map: HashMap<&str, &str> = upper_snapshots
        .iter()
        .map(|(src, snap)| (src.as_str(), snap.as_str()))
        .collect();
    let lower_map: HashMap<&str, &str> = lower_snapshots
        .iter()
        .map(|(src, snap)| (src.as_str(), snap.as_str()))
        .collect();

    // 1. Overapprox pass: drop internal negations / negated modals, collapse positive internal modals.
    let overapprox_rules: Vec<Rule> = scc_rules
        .iter()
        .map(|rule| {
            rewrite_wfs_rule(
                rule,
                &scc_set,
                lower_wfs_preds,
                WfsPassMode::Overapprox,
                &upper_map,
                &lower_map,
            )
        })
        .collect();

    // 2. Lower pass: internal `not q` -> `not __wfs_upper_q`; `know q` -> `__wfs_lower_q`; `possible q` -> `__wfs_upper_q`.
    let lower_rules: Vec<Rule> = scc_rules
        .iter()
        .map(|rule| {
            rewrite_wfs_rule(
                rule,
                &scc_set,
                lower_wfs_preds,
                WfsPassMode::Lower,
                &upper_map,
                &lower_map,
            )
        })
        .collect();

    // 3. Upper pass: internal `not q` -> `not __wfs_lower_q`; `know q` -> `__wfs_lower_q`; `possible q` -> `__wfs_upper_q`.
    let upper_rules: Vec<Rule> = scc_rules
        .iter()
        .map(|rule| {
            rewrite_wfs_rule(
                rule,
                &scc_set,
                lower_wfs_preds,
                WfsPassMode::Upper,
                &upper_map,
                &lower_map,
            )
        })
        .collect();

    let overapprox =
        compile_ordinary_scc_with_extras(&overapprox_rules, schemas, base_program, &extra_preds)?;
    let lower =
        compile_ordinary_scc_with_extras(&lower_rules, schemas, base_program, &extra_preds)?;
    let upper =
        compile_ordinary_scc_with_extras(&upper_rules, schemas, base_program, &extra_preds)?;

    Ok(CompiledWfsPass {
        overapprox,
        lower,
        upper,
        head_predicates: scc_preds.to_vec(),
        upper_snapshots,
        lower_snapshots,
        directive_max_iterations,
        is_cyclic_negation,
    })
}

#[derive(Clone, Copy)]
enum WfsPassMode {
    Overapprox,
    Lower,
    Upper,
}

fn rewrite_wfs_rule(
    rule: &Rule,
    scc_set: &HashSet<&str>,
    lower_wfs_preds: &HashSet<String>,
    mode: WfsPassMode,
    upper_map: &HashMap<&str, &str>,
    lower_map: &HashMap<&str, &str>,
) -> Rule {
    let mut body = Vec::with_capacity(rule.body.len());
    for lit in &rule.body {
        match lit {
            BodyLiteral::Negated(atom) if scc_set.contains(atom.predicate.as_str()) => match mode {
                WfsPassMode::Overapprox => {
                    // Drop internal negation for initial over-approximation U_0.
                }
                WfsPassMode::Lower => {
                    let mut renamed = atom.clone();
                    renamed.predicate = upper_map[atom.predicate.as_str()].to_string();
                    body.push(BodyLiteral::Negated(renamed));
                }
                WfsPassMode::Upper => {
                    let mut renamed = atom.clone();
                    renamed.predicate = lower_map[atom.predicate.as_str()].to_string();
                    body.push(BodyLiteral::Negated(renamed));
                }
            },
            BodyLiteral::Epistemic(epi) if scc_set.contains(epi.atom.predicate.as_str()) => {
                // Inside a single WFS SCC, Van Gelder's alternating fixpoint requires
                // `Lower` to be monotone in `L` and antitone in `U`, and `Upper` to be
                // monotone in `U` and antitone in `L`. Positive intra-SCC modals stay
                // positive in the active pass (founded least fixpoint), while negated
                // intra-SCC modals read the opposite frozen bound — matching GPU WFS
                // lowering and guaranteeing `L_0 <= L_1 <= ... <= U_1 <= U_0`.
                if !epi.negated {
                    body.push(BodyLiteral::Positive(epi.atom.clone()));
                } else {
                    match mode {
                        WfsPassMode::Overapprox => {}
                        WfsPassMode::Lower => {
                            let mut renamed = epi.atom.clone();
                            renamed.predicate = upper_map[epi.atom.predicate.as_str()].to_string();
                            body.push(BodyLiteral::Negated(renamed));
                        }
                        WfsPassMode::Upper => {
                            let mut renamed = epi.atom.clone();
                            renamed.predicate = lower_map[epi.atom.predicate.as_str()].to_string();
                            body.push(BodyLiteral::Negated(renamed));
                        }
                    }
                }
            }
            BodyLiteral::Epistemic(epi) => {
                body.push(rewrite_lower_modal_literal(epi, lower_wfs_preds));
            }
            BodyLiteral::Positive(atom) if lower_wfs_preds.contains(&atom.predicate) => {
                let mut renamed = atom.clone();
                renamed.predicate = match mode {
                    WfsPassMode::Lower => lower_rel_name(&atom.predicate),
                    WfsPassMode::Overapprox | WfsPassMode::Upper => upper_rel_name(&atom.predicate),
                };
                body.push(BodyLiteral::Positive(renamed));
            }
            BodyLiteral::Negated(atom) if lower_wfs_preds.contains(&atom.predicate) => {
                let mut renamed = atom.clone();
                renamed.predicate = match mode {
                    WfsPassMode::Lower => upper_rel_name(&atom.predicate),
                    WfsPassMode::Overapprox | WfsPassMode::Upper => lower_rel_name(&atom.predicate),
                };
                body.push(BodyLiteral::Negated(renamed));
            }
            other => body.push(other.clone()),
        }
    }

    if body.is_empty() {
        // Keep a unit-derived rule non-empty so `Compiler` does not classify it as an EDB fact.
        body.push(BodyLiteral::Comparison(Comparison {
            left: Term::Integer(1),
            op: CompOp::Eq,
            right: Term::Integer(1),
        }));
    }

    Rule {
        head: rule.head.clone(),
        body,
    }
}

fn rewrite_lower_modals_in_rule(rule: &Rule, wfs_preds: &HashSet<String>) -> Rule {
    Rule {
        head: rule.head.clone(),
        body: rewrite_lower_modals_in_body(&rule.body, wfs_preds),
    }
}

fn rewrite_lower_modals_in_body(
    body: &[BodyLiteral],
    wfs_preds: &HashSet<String>,
) -> Vec<BodyLiteral> {
    body.iter()
        .map(|lit| match lit {
            BodyLiteral::Epistemic(epi) => rewrite_lower_modal_literal(epi, wfs_preds),
            other => other.clone(),
        })
        .collect()
}

fn rewrite_lower_modal_literal(epi: &EpistemicLiteral, wfs_preds: &HashSet<String>) -> BodyLiteral {
    let mut atom = epi.atom.clone();
    if wfs_preds.contains(&atom.predicate) {
        atom.predicate = match epi.op {
            EpistemicOp::Know => lower_rel_name(&atom.predicate),
            EpistemicOp::Possible => upper_rel_name(&atom.predicate),
        };
    }
    if epi.negated {
        BodyLiteral::Negated(atom)
    } else {
        BodyLiteral::Positive(atom)
    }
}

fn collect_external_dependencies(
    rules: &[Rule],
    scc_set: &HashSet<&str>,
    wfs_preds: &HashSet<String>,
) -> BTreeSet<String> {
    let mut deps = BTreeSet::new();
    for rule in rules {
        for lit in &rule.body {
            match lit {
                BodyLiteral::Positive(a) | BodyLiteral::Negated(a)
                    if !scc_set.contains(a.predicate.as_str()) =>
                {
                    deps.insert(a.predicate.clone());
                    if wfs_preds.contains(&a.predicate) {
                        deps.insert(lower_rel_name(&a.predicate));
                        deps.insert(upper_rel_name(&a.predicate));
                    }
                }
                BodyLiteral::Epistemic(epi) if !scc_set.contains(epi.atom.predicate.as_str()) => {
                    if wfs_preds.contains(&epi.atom.predicate) {
                        match epi.op {
                            EpistemicOp::Know => {
                                deps.insert(lower_rel_name(&epi.atom.predicate));
                            }
                            EpistemicOp::Possible => {
                                deps.insert(upper_rel_name(&epi.atom.predicate));
                            }
                        }
                    } else {
                        deps.insert(epi.atom.predicate.clone());
                    }
                }
                _ => {}
            }
        }
    }
    deps
}

fn build_constraint_witness_projection(body: &[BodyLiteral]) -> (Vec<Term>, Vec<String>) {
    let mut seen = HashSet::new();
    let mut head_terms = Vec::new();
    let mut witness_columns = Vec::new();
    for lit in body {
        match lit {
            BodyLiteral::Positive(atom) => {
                for term in &atom.terms {
                    if let Term::Variable(var) = term {
                        if seen.insert(var.clone()) {
                            head_terms.push(Term::Variable(var.clone()));
                            witness_columns.push(var.clone());
                        }
                    }
                }
            }
            BodyLiteral::Epistemic(epi) if !epi.negated => {
                for term in &epi.atom.terms {
                    if let Term::Variable(var) = term {
                        if seen.insert(var.clone()) {
                            head_terms.push(Term::Variable(var.clone()));
                            witness_columns.push(var.clone());
                        }
                    }
                }
            }
            BodyLiteral::IsExpr(is_expr) if seen.insert(is_expr.target.clone()) => {
                head_terms.push(Term::Variable(is_expr.target.clone()));
                witness_columns.push(is_expr.target.clone());
            }
            _ => {}
        }
    }
    (head_terms, witness_columns)
}

fn build_query_projection(
    atom: &Atom,
    schemas: &HashMap<String, Schema>,
) -> Result<(Vec<Term>, Schema)> {
    let pred_schema = schemas.get(&atom.predicate).ok_or_else(|| {
        XlogError::Compilation(format!(
            "Query references unknown predicate '{}'",
            atom.predicate
        ))
    })?;
    if atom.terms.len() != pred_schema.arity() {
        return Err(XlogError::Type(format!(
            "Query '{}' arity mismatch: expected {}, got {}",
            atom.predicate,
            pred_schema.arity(),
            atom.terms.len()
        )));
    }
    let mut seen = HashSet::new();
    let mut head_terms = Vec::new();
    let mut cols = Vec::new();
    for (i, term) in atom.terms.iter().enumerate() {
        if let Term::Variable(var) = term {
            if seen.insert(var.clone()) {
                let ty = pred_schema
                    .column_type(i)
                    .unwrap_or(xlog_core::ScalarType::Symbol);
                head_terms.push(Term::Variable(var.clone()));
                cols.push((var.clone(), ty));
            }
        }
    }
    Ok((head_terms, Schema::new(cols)))
}

/// Returns `true` when `node` contains a non-monotonic relational operator that
/// disqualifies the enclosing SCC from monotone 3-phase DRed maintenance.
pub(crate) fn rir_contains_non_monotonic_ops(node: &RirNode) -> bool {
    match node {
        RirNode::Unit | RirNode::Scan { .. } => false,
        RirNode::Filter { input, .. }
        | RirNode::Project { input, .. }
        | RirNode::Distinct { input, .. } => rir_contains_non_monotonic_ops(input),
        RirNode::Union { inputs } => inputs.iter().any(rir_contains_non_monotonic_ops),
        RirNode::GroupBy { .. } | RirNode::Diff { .. } => true,
        RirNode::Join {
            left,
            right,
            join_type,
            ..
        } => {
            matches!(join_type, JoinType::Anti | JoinType::LeftOuter)
                || rir_contains_non_monotonic_ops(left)
                || rir_contains_non_monotonic_ops(right)
        }
        RirNode::Fixpoint {
            base, recursive, ..
        } => rir_contains_non_monotonic_ops(base) || rir_contains_non_monotonic_ops(recursive),
        RirNode::MultiWayJoin { fallback, .. } | RirNode::ChainJoin { fallback, .. } => {
            rir_contains_non_monotonic_ops(fallback)
        }
        RirNode::TensorMaskedJoin { .. } => true,
    }
}

/// Deterministic Tarjan SCC decomposition returning SCCs in bottom-up topological
/// order (dependencies before dependents).
fn compute_topological_sccs(head_preds: &BTreeSet<String>, rules: &[Rule]) -> Vec<Vec<String>> {
    let mut adj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for pred in head_preds {
        adj.entry(pred.clone()).or_default();
    }
    for rule in rules {
        let entry = adj.entry(rule.head.predicate.clone()).or_default();
        for lit in &rule.body {
            let dep = match lit {
                BodyLiteral::Positive(a) | BodyLiteral::Negated(a) => Some(&a.predicate),
                BodyLiteral::Epistemic(e) => Some(&e.atom.predicate),
                _ => None,
            };
            if let Some(dep_name) = dep {
                if head_preds.contains(dep_name) {
                    entry.insert(dep_name.clone());
                }
            }
        }
    }

    struct Tarjan<'a> {
        adj: &'a BTreeMap<String, BTreeSet<String>>,
        index: usize,
        indices: HashMap<String, usize>,
        lowlink: HashMap<String, usize>,
        stack: Vec<String>,
        on_stack: HashSet<String>,
        sccs: Vec<Vec<String>>,
    }

    impl<'a> Tarjan<'a> {
        fn strongconnect(&mut self, v: &str) {
            let idx = self.index;
            self.index += 1;
            self.indices.insert(v.to_string(), idx);
            self.lowlink.insert(v.to_string(), idx);
            self.stack.push(v.to_string());
            self.on_stack.insert(v.to_string());

            if let Some(neighbors) = self.adj.get(v) {
                for w in neighbors {
                    if !self.indices.contains_key(w) {
                        self.strongconnect(w);
                        let lw = self.lowlink[w];
                        let lv = self.lowlink[v];
                        if lw < lv {
                            self.lowlink.insert(v.to_string(), lw);
                        }
                    } else if self.on_stack.contains(w) {
                        let iw = self.indices[w];
                        let lv = self.lowlink[v];
                        if iw < lv {
                            self.lowlink.insert(v.to_string(), iw);
                        }
                    }
                }
            }

            if self.lowlink[v] == self.indices[v] {
                let mut component = Vec::new();
                while let Some(w) = self.stack.pop() {
                    self.on_stack.remove(&w);
                    let done = w == v;
                    component.push(w);
                    if done {
                        break;
                    }
                }
                component.sort();
                // Tarjan emits reverse topological order over `head -> dep`, which IS
                // dependency-first order (`dep` before `head`)!
                self.sccs.push(component);
            }
        }
    }

    let mut tarjan = Tarjan {
        adj: &adj,
        index: 0,
        indices: HashMap::new(),
        lowlink: HashMap::new(),
        stack: Vec::new(),
        on_stack: HashSet::new(),
        sccs: Vec::new(),
    };
    for pred in head_preds {
        if !tarjan.indices.contains_key(pred) {
            tarjan.strongconnect(pred);
        }
    }
    tarjan.sccs
}

pub(crate) fn format_rule_text(rule: &Rule) -> String {
    let head = xlog_logic::format_atom(&rule.head);
    if rule.body.is_empty() {
        format!("{head}.")
    } else {
        // `format_constraint_body` already emits the leading `:- ` and trailing `.`.
        format!("{head} {}", xlog_logic::format_constraint_body(&rule.body))
    }
}

fn format_constraint_text(constraint: &Constraint) -> String {
    xlog_logic::format_constraint_body(&constraint.body)
}
