//! Demand-driven host Why-Provenance over GPU-materialized `(L, U)` relation stores.
//!
//! Reuses the canonical [`xlog_provenance::explain_with_source_and_limits`] backward-chaining
//! engine through a lazy [`xlog_provenance::ProvenanceRelationSource`] adapter so predicates
//! outside the queried target atom's proof cone are never downloaded from GPU memory.
//!
//! Use [`LogicProgram::provenance_session`] for multiple targets on one snapshot.

use std::collections::{BTreeSet, HashMap};

use xlog_core::{symbol, Result, ScalarType, XlogError};
use xlog_cuda::{CudaBuffer, CudaKernelProvider};
use xlog_provenance::{
    explain_with_source_and_limits, CpuRelation, ProvenanceRelationSource, Tuple,
};
use xlog_runtime::RelationStore;

pub use xlog_provenance::{
    DerivationStep, ExplainLimits, PremiseKind, PremiseRef, ProvenanceAtom, ProvenanceNode,
    ProvenanceProgram, ScalarValue, TruthValue, WhyProvenanceDag, DEFAULT_MAX_DERIVATIONS_PER_ATOM,
};

use crate::logic::{LogicMaterializedStore, LogicProgram, LogicScalarValue};

/// Convert a host [`LogicScalarValue`] into a typed [`ScalarValue`].
///
/// For symbol values, interns into [`xlog_core::symbol`] if not already registered.
pub fn logic_scalar_to_cpu(value: &LogicScalarValue) -> ScalarValue {
    match value {
        LogicScalarValue::U32(v) => ScalarValue::U32(*v),
        LogicScalarValue::U64(v) => ScalarValue::U64(*v),
        LogicScalarValue::I32(v) => ScalarValue::I32(*v),
        LogicScalarValue::I64(v) => ScalarValue::I64(*v),
        LogicScalarValue::F32(v) => ScalarValue::F32(*v),
        LogicScalarValue::F64(v) => ScalarValue::F64(*v),
        LogicScalarValue::Bool(v) => ScalarValue::Bool(*v),
        LogicScalarValue::Symbol(s) => ScalarValue::symbol(s),
    }
}

/// Convert a downloaded [`LogicScalarValue`] row into typed [`ScalarValue`]s.
pub fn logic_row_to_cpu_values(row: &[LogicScalarValue]) -> Vec<ScalarValue> {
    row.iter().map(logic_scalar_to_cpu).collect()
}

enum DownloadedCpuColumn {
    Bool(Vec<bool>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Symbol(Vec<u32>),
}

impl DownloadedCpuColumn {
    fn value(&self, row: usize) -> ScalarValue {
        match self {
            Self::Bool(v) => ScalarValue::Bool(v[row]),
            Self::U32(v) => ScalarValue::U32(v[row]),
            Self::I32(v) => ScalarValue::I32(v[row]),
            Self::U64(v) => ScalarValue::U64(v[row]),
            Self::I64(v) => ScalarValue::I64(v[row]),
            Self::F32(v) => ScalarValue::F32(v[row]),
            Self::F64(v) => ScalarValue::F64(v[row]),
            Self::Symbol(v) => ScalarValue::Symbol(v[row]),
        }
    }
}

fn download_typed_cpu_column(
    provider: &CudaKernelProvider,
    buffer: &CudaBuffer,
    column_index: usize,
    row_count: usize,
    scalar_type: ScalarType,
) -> Result<DownloadedCpuColumn> {
    match scalar_type {
        ScalarType::Bool => Ok(DownloadedCpuColumn::Bool(
            provider.download_column(buffer, column_index)?,
        )),
        ScalarType::U32 => Ok(DownloadedCpuColumn::U32(
            provider.download_column(buffer, column_index)?,
        )),
        ScalarType::I32 => Ok(DownloadedCpuColumn::I32(
            provider.download_column(buffer, column_index)?,
        )),
        ScalarType::U64 => Ok(DownloadedCpuColumn::U64(
            provider.download_column(buffer, column_index)?,
        )),
        ScalarType::I64 => Ok(DownloadedCpuColumn::I64(
            provider.download_column(buffer, column_index)?,
        )),
        ScalarType::F32 => Ok(DownloadedCpuColumn::F32(
            provider.download_column(buffer, column_index)?,
        )),
        ScalarType::F64 => Ok(DownloadedCpuColumn::F64(
            provider.download_column(buffer, column_index)?,
        )),
        ScalarType::Symbol => {
            let ids: Vec<u32> = provider.download_column(buffer, column_index)?;
            for &id in &ids[..row_count] {
                if symbol::resolve_checked(id).is_none() {
                    return Err(XlogError::Execution(format!(
                        "relation column {column_index} contains unknown symbol ID {id}"
                    )));
                }
            }
            Ok(DownloadedCpuColumn::Symbol(ids))
        }
    }
}

/// Download a GPU [`CudaBuffer`] into a host [`CpuRelation`] using validated logical
/// row counts and direct symbol IDs (read-only on [`xlog_core::symbol`]).
pub fn download_buffer_to_cpu_relation(
    provider: &CudaKernelProvider,
    buffer: &CudaBuffer,
) -> Result<CpuRelation> {
    let row_count = provider.validated_logical_row_count(buffer)?;
    let schema = buffer.schema();
    if schema.arity() == 0 {
        return Ok(if row_count > 0 {
            CpuRelation::unit()
        } else {
            CpuRelation::empty_unit()
        });
    }

    let mut columns = Vec::with_capacity(schema.arity());
    for column_index in 0..schema.arity() {
        let scalar_type = schema.column_type(column_index).ok_or_else(|| {
            XlogError::Execution(format!(
                "relation schema is missing scalar type for column {column_index}"
            ))
        })?;
        columns.push(download_typed_cpu_column(
            provider,
            buffer,
            column_index,
            row_count,
            scalar_type,
        )?);
    }

    let mut relation = CpuRelation::new(schema.clone());
    for row in 0..row_count {
        let values = columns.iter().map(|col| col.value(row)).collect();
        relation.insert_checked(Tuple::new(values))?;
    }
    Ok(relation)
}

#[derive(Default)]
struct RelationDownloads {
    predicates: BTreeSet<String>,
    count: usize,
}

impl RelationDownloads {
    fn get<'a>(
        &mut self,
        provider: &CudaKernelProvider,
        store: &RelationStore,
        cache: &'a mut HashMap<String, Option<CpuRelation>>,
        predicate: &str,
    ) -> Result<Option<&'a CpuRelation>> {
        if !cache.contains_key(predicate) {
            let relation = store
                .get(predicate)
                .map(|buffer| download_buffer_to_cpu_relation(provider, buffer))
                .transpose()?;
            if relation.is_some() {
                self.predicates.insert(predicate.to_owned());
                self.count += 1;
            }
            cache.insert(predicate.to_owned(), relation);
        }
        Ok(cache.get(predicate).and_then(Option::as_ref))
    }
}

/// Lazy demand-driven [`ProvenanceRelationSource`] backed by GPU [`RelationStore`]s.
///
/// Downloads each EDB, lower (`L`), or upper (`U`) relation on first access and caches
/// it for the lifetime of the source. Predicates outside the queried target's
/// backward-chaining cone are never transferred from GPU memory.
pub struct GpuProvenanceSource<'a> {
    provider: &'a CudaKernelProvider,
    edb_store: &'a RelationStore,
    lower_store: &'a RelationStore,
    upper_store: Option<&'a RelationStore>,
    edb_cache: HashMap<String, Option<CpuRelation>>,
    lower_cache: HashMap<String, Option<CpuRelation>>,
    upper_cache: HashMap<String, Option<CpuRelation>>,
    downloads: RelationDownloads,
}

impl<'a> GpuProvenanceSource<'a> {
    /// Construct a lazy provenance source over an authoritative EDB store and a
    /// materialized GPU state produced by the same [`LogicProgram`].
    pub fn new(
        provider: &'a CudaKernelProvider,
        edb_store: &'a RelationStore,
        materialized: &'a LogicMaterializedStore,
    ) -> Self {
        let upper_store = if materialized.is_three_valued() {
            Some(materialized.upper_relation_store())
        } else {
            None
        };
        Self {
            provider,
            edb_store,
            lower_store: materialized.as_relation_store(),
            upper_store,
            edb_cache: HashMap::new(),
            lower_cache: HashMap::new(),
            upper_cache: HashMap::new(),
            downloads: RelationDownloads::default(),
        }
    }

    /// Predicate names whose buffers were successfully downloaded.
    pub fn downloaded_predicates(&self) -> &BTreeSet<String> {
        &self.downloads.predicates
    }

    /// Successful relation loads, counting EDB, lower and distinct upper buffers separately.
    pub fn download_count(&self) -> usize {
        self.downloads.count
    }
}

impl ProvenanceRelationSource for GpuProvenanceSource<'_> {
    fn edb_contains(&mut self, predicate: &str, tuple: &Tuple) -> Result<bool> {
        Ok(self
            .downloads
            .get(
                self.provider,
                self.edb_store,
                &mut self.edb_cache,
                predicate,
            )?
            .is_some_and(|rel| rel.contains_tuple(tuple)))
    }

    fn lower_relation(&mut self, predicate: &str) -> Result<Option<&CpuRelation>> {
        self.downloads.get(
            self.provider,
            self.lower_store,
            &mut self.lower_cache,
            predicate,
        )
    }

    fn upper_relation(&mut self, predicate: &str) -> Result<Option<&CpuRelation>> {
        let Some(upper_store) = self.upper_store else {
            return self.lower_relation(predicate);
        };
        self.downloads
            .get(self.provider, upper_store, &mut self.upper_cache, predicate)
    }
}

/// Reusable Why-Provenance for one immutable GPU snapshot.
///
/// Construct with [`LogicProgram::provenance_session`]. The rule index and
/// downloaded relations are shared across targets. Each call builds its own DAG
/// with its own limits. Dropping the session releases the host cache.
pub struct GpuProvenanceSession<'a> {
    program: ProvenanceProgram,
    source: GpuProvenanceSource<'a>,
}

impl GpuProvenanceSession<'_> {
    /// Look up the schema of a user-visible explanation target without reading device data.
    pub fn schema(&self, predicate: &str) -> Option<&xlog_core::Schema> {
        self.program.schema(predicate)
    }

    /// Explain one ground atom using the default derivation and node limits.
    pub fn explain(
        &mut self,
        predicate: &str,
        tuple: &[ScalarValue],
        max_depth: usize,
    ) -> Result<WhyProvenanceDag> {
        self.explain_with_limits(predicate, tuple, ExplainLimits::with_max_depth(max_depth))
    }

    /// Explain one ground atom with explicit expansion limits for this call.
    pub fn explain_with_limits(
        &mut self,
        predicate: &str,
        tuple: &[ScalarValue],
        limits: ExplainLimits,
    ) -> Result<WhyProvenanceDag> {
        explain_with_source_and_limits(&self.program, &mut self.source, predicate, tuple, limits)
    }

    /// Predicate names downloaded across all targets in this session.
    pub fn downloaded_predicates(&self) -> &BTreeSet<String> {
        self.source.downloaded_predicates()
    }

    /// Number of successful relation downloads across all targets.
    ///
    /// EDB, lower and distinct upper buffers for one predicate count separately.
    /// This measures relation loads, which may involve multiple column transfers
    /// or only a logical count for an empty or zero-column relation.
    pub fn download_count(&self) -> usize {
        self.source.download_count()
    }
}

impl LogicProgram {
    /// Build a reusable [`ProvenanceProgram`] index for demand-driven Why-Provenance
    /// over GPU-materialized relation stores produced by this program.
    pub fn provenance_program(&self) -> ProvenanceProgram {
        ProvenanceProgram::from_normalized_program(
            self.provenance_ast(),
            self.user_schemas(),
            self.wfs_predicates(),
        )
    }

    /// Index the rules once and cache downloaded relations across explanations.
    ///
    /// The materialized store must belong to this compiled program. Pass the
    /// same provider and unchanged EDB store used to produce it. The raw EDB
    /// store carries no identity tying it to a particular evaluation.
    pub fn provenance_session<'a>(
        &self,
        provider: &'a CudaKernelProvider,
        edb_store: &'a RelationStore,
        materialized: &'a LogicMaterializedStore,
    ) -> Result<GpuProvenanceSession<'a>> {
        self.validate_materialized_store_identity(materialized)?;
        Ok(GpuProvenanceSession {
            program: self.provenance_program(),
            source: GpuProvenanceSource::new(provider, edb_store, materialized),
        })
    }

    /// Compute an on-demand targeted [`WhyProvenanceDag`] for `predicate(tuple)` over
    /// a GPU-materialized `(L, U)` store without downloading untouched relations.
    pub fn explain_materialized(
        &self,
        provider: &CudaKernelProvider,
        edb_store: &RelationStore,
        materialized: &LogicMaterializedStore,
        predicate: &str,
        tuple: &[ScalarValue],
        max_depth: usize,
    ) -> Result<WhyProvenanceDag> {
        self.explain_materialized_with_limits(
            provider,
            edb_store,
            materialized,
            predicate,
            tuple,
            ExplainLimits::with_max_depth(max_depth),
        )
    }

    /// Compute an on-demand targeted [`WhyProvenanceDag`] for `predicate(tuple)` with
    /// explicit [`ExplainLimits`] over a GPU-materialized `(L, U)` store.
    pub fn explain_materialized_with_limits(
        &self,
        provider: &CudaKernelProvider,
        edb_store: &RelationStore,
        materialized: &LogicMaterializedStore,
        predicate: &str,
        tuple: &[ScalarValue],
        limits: ExplainLimits,
    ) -> Result<WhyProvenanceDag> {
        self.provenance_session(provider, edb_store, materialized)?
            .explain_with_limits(predicate, tuple, limits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logic_scalar_to_cpu_roundtrips_all_scalar_variants() {
        let row = vec![
            LogicScalarValue::Bool(true),
            LogicScalarValue::U32(7),
            LogicScalarValue::I32(-3),
            LogicScalarValue::U64(99),
            LogicScalarValue::I64(-42),
            LogicScalarValue::F32(1.5),
            LogicScalarValue::F64(-2.25),
            LogicScalarValue::Symbol("provenance_probe_sym".to_string()),
        ];
        let converted = logic_row_to_cpu_values(&row);
        assert_eq!(converted.len(), 8);
        assert_eq!(converted[0], ScalarValue::Bool(true));
        assert_eq!(converted[1], ScalarValue::U32(7));
        assert_eq!(converted[2], ScalarValue::I32(-3));
        assert_eq!(converted[3], ScalarValue::U64(99));
        assert_eq!(converted[4], ScalarValue::I64(-42));
        assert_eq!(converted[5], ScalarValue::F32(1.5));
        assert_eq!(converted[6], ScalarValue::F64(-2.25));
        assert_eq!(
            converted[7].as_symbol_str().as_deref(),
            Some("provenance_probe_sym")
        );
    }

    const SNAPSHOT_PROGRAM: &str = r#"
        #pragma epistemic_mode = faeel
        pred edge(u32, u32).
        pred blocked(u32).
        pred active(u32).
        pred unused(u32).
        pred observed(u32).
        edge(1, 2).
        edge(2, 1).
        unused(99).
        active(X) :- edge(X, Y), not active(Y).
        blocked(X) :- edge(X, Y).
        observed(X) :- edge(X, Y), possible active(X).
        ?- active(X).
    "#;

    fn snapshot_provider() -> Result<Option<std::sync::Arc<CudaKernelProvider>>> {
        use xlog_core::MemoryBudget;

        match xlog_cuda::CudaProviderBuilder::new(0, MemoryBudget::with_limit(256 * 1024 * 1024))
            .build()
        {
            Ok(provider) => Ok(Some(std::sync::Arc::new(provider))),
            Err(error) if std::env::var("XLOG_REQUIRE_CUDA").as_deref() != Ok("1") => {
                eprintln!("Skipping GPU provenance session test: {error}");
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    #[test]
    fn snapshot_proofs_link_the_exact_fact_arity_and_original_modal_kind() -> Result<()> {
        let Some(provider) = snapshot_provider()? else {
            return Ok(());
        };
        let ordinary = "pred item(u32). pred item(u32,u32). pred result(u32).
             item(5). item(5,9). result(X) :- item(X), item(X,Y). ?- result(X).";
        let recursive = "#pragma epistemic_mode = faeel\n\
             pred item(u32). pred item(u32,u32). pred result(u32).
             item(5). item(5,9). result(X) :- item(X), item(X,Y), not know result(Y). ?- result(X).";
        for (source, wfs) in [(ordinary, false), (recursive, true)] {
            let program = LogicProgram::compile(source)?;
            assert_eq!(program.is_wfs_plan(), wfs);
            let edb = program.create_relation_store(provider.clone())?;
            let (_, snapshot) =
                program.evaluate_with_relation_store_and_cache(provider.clone(), &edb, false)?;
            let mut session = program.provenance_session(&provider, &edb, &snapshot)?;
            assert!(session.schema("item").is_none());
            let dag = session.explain("result", &[ScalarValue::U32(5)], 3)?;
            assert_eq!(dag.target.truth, TruthValue::True);
            assert!(dag.is_explained());
            for predicate in ["item/1", "item/2"] {
                assert!(dag
                    .nodes
                    .iter()
                    .any(|n| n.is_edb && n.atom.predicate == predicate));
            }
            if wfs {
                assert!(dag.root().derivations[0]
                    .premises
                    .iter()
                    .any(|p| p.kind == xlog_provenance::PremiseKind::NotKnow));
            }
        }
        Ok(())
    }

    #[test]
    fn snapshot_explanations_share_downloads_but_keep_per_target_limits() -> Result<()> {
        let program = LogicProgram::compile(SNAPSHOT_PROGRAM)?;
        let Some(provider) = snapshot_provider()? else {
            return Ok(());
        };
        let edb = program.create_relation_store(provider.clone())?;
        let (_, snapshot) =
            program.evaluate_with_relation_store_and_cache(provider.clone(), &edb, false)?;
        let other = LogicProgram::compile(SNAPSHOT_PROGRAM)?;
        assert!(other
            .provenance_session(&provider, &edb, &snapshot)
            .is_err());

        let mut session = program.provenance_session(&provider, &edb, &snapshot)?;
        assert!(session.schema("missing").is_none());
        assert_eq!(session.schema("active"), program.schema("active"));
        assert!(session.explain("missing", &[], 2).is_err());
        assert!(session.explain("active", &[], 2).is_err());
        assert_eq!(session.download_count(), 0);

        for id in [1, 2, 1] {
            let dag = session.explain("active", &[ScalarValue::U32(id)], 0)?;
            assert_eq!(dag.target.truth, TruthValue::Undefined);
            assert!(dag.root().truncated_by_depth);
            // Both bounds plus the EDB relation, even though the name is shared.
            assert_eq!(session.download_count(), 3);
            assert_eq!(session.downloaded_predicates().len(), 1);
        }

        let target = [ScalarValue::U32(1)];
        let shallow = session.explain("blocked", &target, 0)?;
        assert!(shallow.root().truncated_by_depth);
        let full =
            session.explain_with_limits("blocked", &target, ExplainLimits::with_max_depth(4))?;
        assert!(full.is_explained());
        assert!(!full.root().derivations.is_empty());
        assert_eq!(
            full,
            program.explain_materialized(&provider, &edb, &snapshot, "blocked", &target, 4)?
        );
        let downloads = session.download_count();
        assert!(session.downloaded_predicates().contains("edge"));
        assert!(!session.downloaded_predicates().contains("unused"));
        assert!(session
            .explain("blocked", &[ScalarValue::U32(2)], 4)?
            .is_explained());
        assert_eq!(session.download_count(), downloads);
        Ok(())
    }

    #[test]
    fn provenance_program_indexes_ordinary_and_wfs_gpu_programs() -> Result<()> {
        let ord = LogicProgram::compile(
            r#"
                pred base(u32).
                pred blocked(u32, u32).
                pred allowed(u32).
                base(1).
                allowed(X) :- base(X), not blocked(X, _).
                ?- allowed(X).
            "#,
        )?;
        assert!(!ord.is_wfs_plan());
        let ord_prov = ord.provenance_program();
        assert!(ord_prov.schema("allowed").is_some());
        assert!(ord_prov.has_rules("allowed"));
        assert!(!ord_prov.is_three_valued("allowed"));

        let wfs = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred node(u32).
                pred edge(u32, u32).
                pred cyc(u32).
                node(1). node(2).
                edge(1, 2). edge(2, 1).
                cyc(X) :- edge(X, Y), not know cyc(Y).
                ?- cyc(X).
            "#,
        )?;
        assert!(wfs.is_wfs_plan());
        let wfs_prov = wfs.provenance_program();
        assert!(wfs_prov.schema("cyc").is_some());
        assert!(wfs_prov.has_rules("cyc"));
        assert!(wfs_prov.is_three_valued("cyc"));

        let snapshot = LogicProgram::compile(SNAPSHOT_PROGRAM)?;
        assert!(snapshot.is_wfs_plan());
        let index = snapshot.provenance_program();
        assert!(index.is_three_valued("active"));
        assert!(index.has_rules("blocked"));

        // Verify WFS modal rules preserve `not_know` rather than lowering to ordinary `negated`.
        struct HostBoundsSource {
            edb: HashMap<String, CpuRelation>,
            lower: HashMap<String, CpuRelation>,
            upper: HashMap<String, CpuRelation>,
        }
        impl ProvenanceRelationSource for HostBoundsSource {
            fn edb_contains(&mut self, predicate: &str, tuple: &Tuple) -> Result<bool> {
                Ok(self
                    .edb
                    .get(predicate)
                    .is_some_and(|rel| rel.contains_tuple(tuple)))
            }
            fn lower_relation(&mut self, predicate: &str) -> Result<Option<&CpuRelation>> {
                Ok(self.lower.get(predicate))
            }
            fn upper_relation(&mut self, predicate: &str) -> Result<Option<&CpuRelation>> {
                Ok(self.upper.get(predicate))
            }
        }

        let mut edge_rel = CpuRelation::new(wfs_prov.schema("edge").unwrap().clone());
        edge_rel.insert_unchecked(Tuple::new(vec![ScalarValue::U32(1), ScalarValue::U32(2)]));
        edge_rel.insert_unchecked(Tuple::new(vec![ScalarValue::U32(2), ScalarValue::U32(1)]));
        let cyc_lower = CpuRelation::new(wfs_prov.schema("cyc").unwrap().clone());
        let mut cyc_upper = CpuRelation::new(wfs_prov.schema("cyc").unwrap().clone());
        cyc_upper.insert_unchecked(Tuple::new(vec![ScalarValue::U32(1)]));
        cyc_upper.insert_unchecked(Tuple::new(vec![ScalarValue::U32(2)]));

        let mut source = HostBoundsSource {
            edb: HashMap::from([("edge".to_string(), edge_rel.clone())]),
            lower: HashMap::from([
                ("edge".to_string(), edge_rel.clone()),
                ("cyc".to_string(), cyc_lower),
            ]),
            upper: HashMap::from([
                ("edge".to_string(), edge_rel),
                ("cyc".to_string(), cyc_upper),
            ]),
        };
        let dag = explain_with_source_and_limits(
            &wfs_prov,
            &mut source,
            "cyc",
            &[ScalarValue::U32(1)],
            ExplainLimits::with_max_depth(8),
        )?;
        assert_eq!(dag.target.truth, TruthValue::Undefined);
        let root = dag.root();
        assert!(!root.derivations.is_empty());
        let kinds: Vec<PremiseKind> = root.derivations[0]
            .premises
            .iter()
            .map(|p| p.kind)
            .collect();
        assert_eq!(kinds, vec![PremiseKind::Positive, PremiseKind::NotKnow]);

        // Verify ordinary recursive modal reduction also preserves `know` instead of erasing it.
        let rec_modal = LogicProgram::compile(
            r#"
                #pragma epistemic_mode = faeel
                pred edge(u32, u32).
                pred cyc(u32).
                edge(1, 2). edge(2, 1).
                cyc(1).
                cyc(X) :- edge(X, Y), know cyc(Y).
                ?- cyc(X).
            "#,
        )?;
        assert!(!rec_modal.is_wfs_plan());
        let rec_prov = rec_modal.provenance_program();
        let mut rec_edge = CpuRelation::new(rec_prov.schema("edge").unwrap().clone());
        rec_edge.insert_unchecked(Tuple::new(vec![ScalarValue::U32(1), ScalarValue::U32(2)]));
        rec_edge.insert_unchecked(Tuple::new(vec![ScalarValue::U32(2), ScalarValue::U32(1)]));
        let mut rec_cyc_edb = CpuRelation::new(rec_prov.schema("cyc").unwrap().clone());
        rec_cyc_edb.insert_unchecked(Tuple::new(vec![ScalarValue::U32(1)]));
        let mut rec_cyc = CpuRelation::new(rec_prov.schema("cyc").unwrap().clone());
        rec_cyc.insert_unchecked(Tuple::new(vec![ScalarValue::U32(1)]));
        rec_cyc.insert_unchecked(Tuple::new(vec![ScalarValue::U32(2)]));
        let mut rec_source = HostBoundsSource {
            edb: HashMap::from([
                ("edge".to_string(), rec_edge.clone()),
                ("cyc".to_string(), rec_cyc_edb),
            ]),
            lower: HashMap::from([
                ("edge".to_string(), rec_edge.clone()),
                ("cyc".to_string(), rec_cyc.clone()),
            ]),
            upper: HashMap::from([("edge".to_string(), rec_edge), ("cyc".to_string(), rec_cyc)]),
        };
        let rec_dag = explain_with_source_and_limits(
            &rec_prov,
            &mut rec_source,
            "cyc",
            &[ScalarValue::U32(2)],
            ExplainLimits::with_max_depth(8),
        )?;
        assert_eq!(rec_dag.target.truth, TruthValue::True);
        let rec_root = rec_dag.root();
        assert!(!rec_root.derivations.is_empty());
        let rec_kinds: Vec<PremiseKind> = rec_root.derivations[0]
            .premises
            .iter()
            .map(|p| p.kind)
            .collect();
        assert_eq!(rec_kinds, vec![PremiseKind::Positive, PremiseKind::Know]);
        Ok(())
    }
}
