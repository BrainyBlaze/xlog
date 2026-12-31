//! [`CpuSession`] adapter for on-demand targeted Why-Provenance DAG generation.

use xlog_core::Result;
use xlog_provenance::{
    explain_with_index_ref, CpuRelation, ExplainLimits, ProvenanceIndexRef,
    ProvenanceRelationSource, ScalarValue, Tuple, WhyProvenanceDag,
    DEFAULT_MAX_DERIVATIONS_PER_ATOM,
};

use crate::executor::CpuSession;

struct CpuSessionSource<'a>(&'a CpuSession);

impl ProvenanceRelationSource for CpuSessionSource<'_> {
    fn edb_contains(&mut self, predicate: &str, tuple: &Tuple) -> Result<bool> {
        Ok(self
            .0
            .edb_relation(predicate)
            .is_some_and(|rel| rel.contains_tuple(tuple)))
    }

    fn lower_relation(&mut self, predicate: &str) -> Result<Option<&CpuRelation>> {
        Ok(self.0.relation(predicate))
    }

    fn upper_relation(&mut self, predicate: &str) -> Result<Option<&CpuRelation>> {
        Ok(self.0.possible_relation(predicate))
    }
}

impl CpuSession {
    /// Compute an on-demand targeted Why-Provenance DAG explaining why
    /// `predicate(tuple)` holds in the current materialized state.
    ///
    /// Executes strictly on demand with zero overhead during [`Self::evaluate`] or
    /// [`Self::apply_delta`]. Uses [`DEFAULT_MAX_DERIVATIONS_PER_ATOM`] as the
    /// per-atom derivation fan-out cap.
    pub fn explain(
        &self,
        predicate: &str,
        tuple: &[ScalarValue],
        max_depth: usize,
    ) -> Result<WhyProvenanceDag> {
        self.explain_with_limits(
            predicate,
            tuple,
            max_depth,
            DEFAULT_MAX_DERIVATIONS_PER_ATOM,
        )
    }

    /// Compute an on-demand targeted Why-Provenance DAG with explicit depth and
    /// per-atom derivation caps (unbounded node count).
    pub fn explain_with_limits(
        &self,
        predicate: &str,
        tuple: &[ScalarValue],
        max_depth: usize,
        max_derivations_per_atom: usize,
    ) -> Result<WhyProvenanceDag> {
        self.explain_with_node_limit(
            predicate,
            tuple,
            max_depth,
            max_derivations_per_atom,
            usize::MAX,
        )
    }

    /// Compute an on-demand targeted Why-Provenance DAG with explicit depth,
    /// per-atom derivation fan-out, and total node budget caps.
    ///
    /// When `max_nodes` is reached, existing nodes are still reused by ID, while
    /// unexpanded child atoms receive `node_id = None` and both the parent node's
    /// and DAG's `truncated_by_node_limit` flags are set to `true`.
    pub fn explain_with_node_limit(
        &self,
        predicate: &str,
        tuple: &[ScalarValue],
        max_depth: usize,
        max_derivations_per_atom: usize,
        max_nodes: usize,
    ) -> Result<WhyProvenanceDag> {
        let program = self.program();
        let mut source = CpuSessionSource(self);
        explain_with_index_ref(
            ProvenanceIndexRef::new(
                &program.schemas,
                &program.wfs_predicates,
                &program.rules_by_head,
            ),
            &mut source,
            predicate,
            tuple,
            ExplainLimits {
                max_depth,
                max_derivations_per_atom,
                max_nodes,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use xlog_provenance::{explain_with_source, PremiseKind, ProvenanceProgram, TruthValue};

    use super::*;
    use crate::CpuProgram;

    #[test]
    fn recursive_modal_proofs_match_between_session_and_external_source() -> Result<()> {
        let parsed = xlog_logic::parse_program(
            r#"
            #pragma epistemic_mode = faeel
            pred seed(u32).
            pred p(u32).
            pred q(u32).
            seed(1).
            p(X) :- seed(X), not possible q(X).
            q(X) :- seed(X), know p(X).
        "#,
        )?;
        let program = CpuProgram::from_program(parsed.clone())?;
        let index = ProvenanceProgram::from_normalized_program(
            &xlog_logic::normalize_program_for_execution(parsed)?,
            program.schemas().clone(),
            program.wfs_predicates.clone(),
        );
        let mut session = CpuSession::new(program)?;
        session.evaluate()?;
        let tuple = [ScalarValue::U32(1)];
        for (predicate, kind) in [("q", PremiseKind::Know), ("p", PremiseKind::NotPossible)] {
            let dag = session.explain(predicate, &tuple, 4)?;
            assert_eq!(dag.target.truth, TruthValue::Undefined);
            assert!(dag.is_explained(), "missing proof for {predicate}");
            assert!(dag.root().derivations[0]
                .premises
                .iter()
                .any(|p| p.kind == kind));
            let external = explain_with_source(
                &index,
                &mut CpuSessionSource(&session),
                predicate,
                &tuple,
                4,
            )?;
            assert_eq!(external, dag);
        }
        Ok(())
    }
}
