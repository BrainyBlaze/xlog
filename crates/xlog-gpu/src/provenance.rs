//! Demand-driven host Why-Provenance over GPU-materialized `(L, U)` relation stores.
//!
//! Reuses the canonical [`xlog_cpu::explain_with_source_and_limits`] backward-chaining
//! engine through a lazy [`xlog_cpu::ProvenanceRelationSource`] adapter so predicates
//! outside the queried target atom's proof cone are never downloaded from GPU memory.

use std::collections::{BTreeSet, HashMap};

use xlog_core::{symbol, Result, ScalarType, XlogError};
use xlog_cpu::{explain_with_source_and_limits, CpuRelation, ProvenanceRelationSource, Tuple};
use xlog_cuda::{CudaBuffer, CudaKernelProvider};
use xlog_runtime::RelationStore;

pub use xlog_cpu::{ExplainLimits, ProvenanceProgram, ScalarValue, WhyProvenanceDag};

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

/// Lazy demand-driven [`ProvenanceRelationSource`] backed by GPU [`RelationStore`]s.
///
/// Downloads each EDB, lower (`L`), or upper (`U`) relation on first access and caches
/// it for the remainder of the explanation call. Predicates outside the queried target's
/// backward-chaining cone are never transferred from GPU memory.
pub struct GpuProvenanceSource<'a> {
    provider: &'a CudaKernelProvider,
    edb_store: &'a RelationStore,
    lower_store: &'a RelationStore,
    upper_store: Option<&'a RelationStore>,
    edb_cache: HashMap<String, Option<CpuRelation>>,
    lower_cache: HashMap<String, Option<CpuRelation>>,
    upper_cache: HashMap<String, Option<CpuRelation>>,
    downloaded_predicates: BTreeSet<String>,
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
            downloaded_predicates: BTreeSet::new(),
        }
    }

    /// Return the set of predicate names whose GPU buffers were actually downloaded
    /// during explanation (useful for demand-driven D2H verification).
    pub fn downloaded_predicates(&self) -> &BTreeSet<String> {
        &self.downloaded_predicates
    }

    fn ensure_cached(
        provider: &CudaKernelProvider,
        store: &RelationStore,
        cache: &mut HashMap<String, Option<CpuRelation>>,
        downloaded: &mut BTreeSet<String>,
        predicate: &str,
    ) -> Result<()> {
        if cache.contains_key(predicate) {
            return Ok(());
        }
        let relation = match store.get(predicate) {
            Some(buffer) => {
                downloaded.insert(predicate.to_string());
                Some(download_buffer_to_cpu_relation(provider, buffer)?)
            }
            None => None,
        };
        cache.insert(predicate.to_string(), relation);
        Ok(())
    }
}

impl ProvenanceRelationSource for GpuProvenanceSource<'_> {
    fn edb_contains(&mut self, predicate: &str, tuple: &Tuple) -> Result<bool> {
        Self::ensure_cached(
            self.provider,
            self.edb_store,
            &mut self.edb_cache,
            &mut self.downloaded_predicates,
            predicate,
        )?;
        Ok(self
            .edb_cache
            .get(predicate)
            .and_then(Option::as_ref)
            .is_some_and(|rel| rel.contains_tuple(tuple)))
    }

    fn lower_relation(&mut self, predicate: &str) -> Result<Option<&CpuRelation>> {
        Self::ensure_cached(
            self.provider,
            self.lower_store,
            &mut self.lower_cache,
            &mut self.downloaded_predicates,
            predicate,
        )?;
        Ok(self.lower_cache.get(predicate).and_then(Option::as_ref))
    }

    fn upper_relation(&mut self, predicate: &str) -> Result<Option<&CpuRelation>> {
        let Some(upper_store) = self.upper_store else {
            return self.lower_relation(predicate);
        };
        Self::ensure_cached(
            self.provider,
            upper_store,
            &mut self.upper_cache,
            &mut self.downloaded_predicates,
            predicate,
        )?;
        Ok(self.upper_cache.get(predicate).and_then(Option::as_ref))
    }
}

impl LogicProgram {
    /// Build a reusable [`ProvenanceProgram`] index for demand-driven Why-Provenance
    /// over GPU-materialized relation stores produced by this program.
    pub fn provenance_program(&self) -> ProvenanceProgram {
        ProvenanceProgram::from_normalized_program(
            self.normalized_program(),
            self.user_schemas(),
            self.wfs_predicates(),
        )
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
        self.validate_materialized_store_identity(materialized)?;
        let prov_program = self.provenance_program();
        let mut source = GpuProvenanceSource::new(provider, edb_store, materialized);
        explain_with_source_and_limits(&prov_program, &mut source, predicate, tuple, limits)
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
        Ok(())
    }
}
