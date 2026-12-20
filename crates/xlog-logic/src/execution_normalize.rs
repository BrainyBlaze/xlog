//! Shared source normalization used by execution and static extraction.

use crate::{Atom, BodyLiteral, EpistemicLiteral, EpistemicOp, Program, Rule, Term};
use std::collections::BTreeSet;
use xlog_core::{Result, XlogError};

/// Normalize a parsed program through the pre-compilation passes used by execution.
///
/// This helper does not resolve imports; import-aware callers merge them first. It
/// expands user-defined functions with the entry program's recursion limit, normalizes
/// meta and list builtins, and desugars shared-variable epistemic constraints.
pub fn normalize_program_for_execution(mut program: Program) -> Result<Program> {
    if program.authored_constraint_source_bound.is_some() {
        program.validate_prepared_authored_constraint_identity()?;
    } else {
        program.prepare_authored_constraint_identity_at_root()?;
    }
    let max_recursion = program.directives.max_recursion_depth_or_default();
    let expanded = crate::expand_program_functions_owned(program, max_recursion)
        .map_err(|e| XlogError::Compilation(e.to_string()))?;
    let normalized = crate::normalize_meta_builtins_owned(expanded)?;
    let listed = crate::normalize_list_builtins_owned(normalized)?;
    Ok(desugar_shared_variable_epistemic_constraints(listed))
}

/// Desugar a shared-variable epistemic constraint — a constraint with at least one
/// epistemic literal and a variable appearing in more than one term position across the body
/// (the join `:- know p(X), possible q(X).`, the diagonal `:- know p(X, X).`, or the
/// negated-difference `:- q(X), not know p(X).`) — into an ordinary extraction rule plus a
/// single-occurrence modal over it:
///
/// ```text
///   :- BodyLit1, BodyLit2, ..., BodyLitN.
///        ==> __epi_join_N(Vars) :- ord(BodyLit1), ..., ord(BodyLitN).
///            :- know __epi_join_N(Vars).
/// ```
///
/// where `ord` ordinary-izes each modal literal (`know/possible r(..)` -> `r(..)`,
/// `not know/possible r(..)` -> `not r(..)`) and keeps non-modal literals unchanged. For a
/// base/EDB or purely-ordinary-derived modal target `know r == possible r == r`, so the
/// ordinary join `__epi_join_N` is exactly the set of variable bindings the constraint
/// forbids; the single-occurrence `:- know __epi_join_N(Vars)` then routes through the
/// existing variable-keyed world-view constraint path, which prunes the world view to empty —
/// with NO new kernel. Applied at the normalization choke point so BOTH the reduced ordinary
/// materialization and the epistemic planner observe the helper relation (an EIR-only rewrite
/// is accepted at planning but the helper is never materialized).
///
/// Guarded to crisp targets (base/EDB or strictly stratified ordinary predicates where
/// `know == possible == ordinary` holds); a constraint referencing any modal-derived or
/// WFS/negation-cycle-derived (potentially 3-valued, `L != U`) predicate is left unchanged
/// so founded WFS/FAEEL evaluators handle its exact `(L, U)` semantics directly and G91
/// falls through to the core compiler's existing shared-variable rejection. Single-occurrence
/// variable-keyed modal, distinct-variable multi-literal, and ground constraints have no
/// repeated variable and are likewise untouched.
fn desugar_shared_variable_epistemic_constraints(mut program: Program) -> Program {
    let has_candidate = program.constraints.iter().any(|constraint| {
        constraint
            .body
            .iter()
            .any(|lit| matches!(lit, BodyLiteral::Epistemic(_)))
            && constraint_has_shared_variable(&constraint.body)
    });
    if !has_candidate {
        return program;
    }
    // Any predicate that is modal-derived, participates in a non-monotone cycle
    // (negative/aggregate SCC where WFS `L != U`), or transitively depends on one
    // may violate `know p == possible p == p`. Ordinaryizing constraints touching
    // such predicates would be UNSOUND (for example collapsing `possible wfs_pred(X)`
    // onto `L` instead of `U`).
    let non_crisp = non_crisp_epistemic_predicates(&program);
    let mut extraction_rules: Vec<Rule> = Vec::new();
    let mut counter = 0usize;
    for constraint in &mut program.constraints {
        let has_epistemic = constraint
            .body
            .iter()
            .any(|lit| matches!(lit, BodyLiteral::Epistemic(_)));
        if !has_epistemic || !constraint_has_shared_variable(&constraint.body) {
            continue;
        }
        // Sound only when EVERY referenced predicate in the constraint is crisp
        // (`know p == possible p == p`).
        let references_non_crisp = constraint.body.iter().any(|lit| {
            lit.atom()
                .is_some_and(|atom| non_crisp.contains(&atom.predicate))
        });
        if references_non_crisp {
            continue;
        }
        let distinct = distinct_body_variables(&constraint.body);
        let helper = format!("__epi_join_{counter}");
        counter += 1;
        let helper_terms: Vec<Term> = distinct.iter().map(|v| Term::Variable(v.clone())).collect();
        let helper_body: Vec<BodyLiteral> = constraint
            .body
            .iter()
            .map(ordinaryize_modal_literal)
            .collect();
        extraction_rules.push(Rule {
            head: Atom {
                predicate: helper.clone(),
                terms: helper_terms.clone(),
            },
            body: helper_body,
        });
        // Replace the whole constraint with a single-occurrence modal over the join helper.
        constraint.body = vec![BodyLiteral::Epistemic(EpistemicLiteral {
            op: EpistemicOp::Know,
            negated: false,
            atom: Atom {
                predicate: helper,
                terms: helper_terms,
            },
        })];
    }
    program.rules.extend(extraction_rules);
    program
}

/// Return predicates whose epistemic modals (`know p` / `possible p`) may differ from
/// the ordinary predicate `p` (modal-derived predicates, predicates in a cyclic
/// negation/aggregation SCC where WFS `L != U`, and any predicate transitively
/// depending on them).
pub fn non_crisp_epistemic_predicates(program: &Program) -> BTreeSet<String> {
    let graph = crate::stratify::build_dependency_graph(program);
    let sccs = crate::stratify::find_sccs_for_lowering(&graph);

    let mut non_crisp: BTreeSet<String> = program
        .rules
        .iter()
        .filter(|rule| {
            rule.body
                .iter()
                .any(|lit| matches!(lit, BodyLiteral::Epistemic(_)))
        })
        .map(|rule| rule.head.predicate.clone())
        .collect();

    // `find_sccs_for_lowering` emits SCCs in dependency-first topological order,
    // so one forward pass marks non-monotone cycles and propagates non-crispness
    // transitively to every dependent stratum.
    for scc in &sccs {
        let scc_set: BTreeSet<&str> = scc.iter().map(String::as_str).collect();
        let mut scc_is_non_crisp = scc.iter().any(|p| non_crisp.contains(p));
        if !scc_is_non_crisp {
            'scan: for pred in scc {
                for edge in graph.outgoing(pred) {
                    let is_internal_non_positive = edge.dep_type
                        != crate::stratify::DepType::Positive
                        && scc_set.contains(edge.to.as_str());
                    if is_internal_non_positive || non_crisp.contains(&edge.to) {
                        scc_is_non_crisp = true;
                        break 'scan;
                    }
                }
            }
        }
        if scc_is_non_crisp {
            for pred in scc {
                non_crisp.insert(pred.clone());
            }
        }
    }

    non_crisp
}

/// Replace a modal literal with its ordinary counterpart (`know/possible r` -> `r`,
/// `not know/possible r` -> `not r`); non-modal literals are returned unchanged. Sound for
/// the shared-variable constraint desugaring when the modal target is non-modal-derived,
/// where `know r == possible r == r`.
fn ordinaryize_modal_literal(lit: &BodyLiteral) -> BodyLiteral {
    match lit {
        BodyLiteral::Epistemic(e) if e.negated => BodyLiteral::Negated(e.atom.clone()),
        BodyLiteral::Epistemic(e) => BodyLiteral::Positive(e.atom.clone()),
        other => other.clone(),
    }
}

/// True if some variable occurs in more than one atom term position across the constraint
/// body — the signature of a join / diagonal / negated-difference the core compiler rejects.
fn constraint_has_shared_variable(body: &[BodyLiteral]) -> bool {
    let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for lit in body {
        if let Some(atom) = lit.atom() {
            for term in &atom.terms {
                if let Term::Variable(name) = term {
                    *counts.entry(name.clone()).or_insert(0) += 1;
                }
            }
        }
    }
    counts.values().any(|&count| count > 1)
}

/// Ordered DISTINCT variable names appearing in atom positions across the constraint body
/// (first-appearance order), used as the extracted helper relation's columns.
fn distinct_body_variables(body: &[BodyLiteral]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut order = Vec::new();
    for lit in body {
        if let Some(atom) = lit.atom() {
            for term in &atom.terms {
                if let Term::Variable(name) = term {
                    if seen.insert(name.clone()) {
                        order.push(name.clone());
                    }
                }
            }
        }
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_program;

    #[test]
    fn non_crisp_skips_desugar_for_wfs_cycle_and_dependents() {
        let src = r#"
            #pragma epistemic_mode = faeel
            pred node(symbol).
            pred active(symbol).
            pred cyc(symbol).
            pred downstream(symbol).
            cyc(X) :- node(X), not cyc(X).
            downstream(X) :- cyc(X).
            :- possible cyc(X), active(X).
            :- possible downstream(X), active(X).
        "#;
        let parsed = parse_program(src).unwrap();
        let non_crisp = non_crisp_epistemic_predicates(&parsed);
        assert!(non_crisp.contains("cyc"));
        assert!(non_crisp.contains("downstream"));
        assert!(!non_crisp.contains("node"));
        assert!(!non_crisp.contains("active"));

        let normalized = normalize_program_for_execution(parsed).unwrap();
        assert!(
            !normalized
                .rules
                .iter()
                .any(|r| r.head.predicate.starts_with("__epi_join_")),
            "WFS-cyclic epistemic constraints must NOT be desugared into ordinary joins"
        );
        assert_eq!(normalized.constraints.len(), 2);
        assert_eq!(normalized.constraints[0].body.len(), 2);
        assert_eq!(normalized.constraints[1].body.len(), 2);
    }

    #[test]
    fn non_crisp_tracks_transitive_modal_derived_but_preserves_stratified_crisp() {
        let src = r#"
            #pragma epistemic_mode = g91
            pred a(symbol).
            pred b(symbol).
            pred crisp(symbol).
            pred modal_base(symbol).
            pred modal_dep(symbol).
            crisp(X) :- a(X), not b(X).
            modal_base(X) :- a(X), not know b(X).
            modal_dep(X) :- modal_base(X).
            :- crisp(X), know crisp(X).
            :- modal_dep(X), possible modal_dep(X).
        "#;
        let parsed = parse_program(src).unwrap();
        let non_crisp = non_crisp_epistemic_predicates(&parsed);
        assert!(!non_crisp.contains("crisp"));
        assert!(non_crisp.contains("modal_base"));
        assert!(non_crisp.contains("modal_dep"));

        let normalized = normalize_program_for_execution(parsed).unwrap();
        // Constraint 0 (`crisp`) still desugars to `__epi_join_0`.
        assert!(normalized
            .rules
            .iter()
            .any(|r| r.head.predicate == "__epi_join_0"));
        assert_eq!(normalized.constraints[0].body.len(), 1);
        // Constraint 1 (`modal_dep`, transitively modal-derived) is left untouched.
        assert_eq!(normalized.constraints[1].body.len(), 2);
    }
}
