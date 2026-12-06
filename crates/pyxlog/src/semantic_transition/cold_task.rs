//! Canonical cold admission and editable program source helpers.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyInt, PyString, PyTuple};
use sha2::{Digest, Sha256};
use xlog_core::{RelId, ScalarType, Schema};
use xlog_cuda::{
    SemanticAdmissionRecords, SemanticArgument, SemanticPredicateRecord, SemanticRecordRole,
    SemanticTypedRecord,
};

use super::{invalid, xlog_err};

pub(super) struct EditableTaskSource {
    pub program: Arc<xlog_cuda::SemanticProgramAdmission>,
    pub image_declaration: Arc<super::program_image::ProgramImageDeclaration>,
    pub initial_source: String,
    pub initial_theory: String,
    pub input_facts: String,
    pub statements: Vec<(String, u8)>,
    pub query_records: Vec<u32>,
    pub observer_record_offset: u32,
    allocations: Option<Arc<EditableTaskAllocations>>,
}

struct EditableTaskAllocations {
    _vectors: xlog_cuda::SemanticReplayMaterialReservation,
    _text: xlog_cuda::SemanticReplayMaterialReservation,
    _program: xlog_gpu::logic::PositiveTaskAllocations,
    _image: Option<xlog_cuda::SemanticReplayMaterialReservation>,
    _image_declaration: Option<xlog_cuda::SemanticReplayMaterialReservation>,
    _context: Option<(
        Arc<EditableTaskAllocations>,
        xlog_cuda::SemanticReplayMaterialReservation,
    )>,
}

pub(super) struct EditableProgramOwner {
    pub(super) program: Arc<xlog_cuda::SemanticProgramAdmission>,
    pub(super) observer_record_offset: u32,
    pub(super) rule_library: Option<Arc<xlog_cuda::SemanticEvaluationRuleLibrary>>,
    pub(super) _library_metadata: Option<Arc<xlog_cuda::SemanticReplayMaterialReservation>>,
    _allocations: Option<Arc<EditableTaskAllocations>>,
}

impl EditableProgramOwner {
    pub(super) fn from_program(program: Arc<xlog_cuda::SemanticProgramAdmission>) -> Arc<Self> {
        Arc::new(Self {
            program,
            observer_record_offset: 0,
            rule_library: None,
            _library_metadata: None,
            _allocations: None,
        })
    }

    pub(super) fn with_rule_library(
        &self,
        library: Arc<xlog_cuda::SemanticEvaluationRuleLibrary>,
        metadata: Arc<xlog_cuda::SemanticReplayMaterialReservation>,
    ) -> Arc<Self> {
        Arc::new(Self {
            program: Arc::clone(&self.program),
            observer_record_offset: self.observer_record_offset,
            rule_library: Some(library),
            _library_metadata: Some(metadata),
            _allocations: self._allocations.clone(),
        })
    }
}

impl EditableTaskSource {
    pub(super) fn program_owner(&self) -> Arc<EditableProgramOwner> {
        self.program_owner_with_library(None)
    }

    pub(super) fn program_owner_with_library(
        &self,
        rule_library: Option<Arc<xlog_cuda::SemanticEvaluationRuleLibrary>>,
    ) -> Arc<EditableProgramOwner> {
        Arc::new(EditableProgramOwner {
            program: Arc::clone(&self.program),
            observer_record_offset: self.observer_record_offset,
            rule_library,
            _library_metadata: None,
            _allocations: self.allocations.as_ref().map(Arc::clone),
        })
    }
}

/// Recover executable source only from the canonical typed cold admission.
/// This same path is used for fresh construction and checkpoint restoration;
/// serialized rule words are never accepted as an alternative source.
pub(super) fn editable_source_from_admission(
    admission: &SemanticAdmissionRecords,
) -> PyResult<Option<EditableTaskSource>> {
    editable_source_from_admission_owned(admission, None)
}

fn evaluation_scope_record(
    admission: &SemanticAdmissionRecords,
    budget: Option<&xlog_cuda::SemanticReplayMaterialBudget>,
) -> PyResult<Option<usize>> {
    if admission.predicates.len() != 3 {
        return Ok(None);
    }
    let Some(scope) = admission.records.last() else {
        return Ok(None);
    };
    if scope.predicate != RelId(2)
        || !matches!(
            scope.arguments.first(),
            Some(SemanticArgument::U32(u32::MAX))
        )
    {
        return Ok(None);
    }
    let [SemanticArgument::U32(u32::MAX), SemanticArgument::Symbol(symbol)] =
        scope.arguments.as_slice()
    else {
        return Err(invalid(
            "evaluation context changed its original typed scope",
        ));
    };
    if !scope.qualifiers.is_empty() {
        return Err(invalid(
            "evaluation context changed its original typed scope",
        ));
    }
    let (symbols, _owner) = if let Some(budget) = budget {
        let (symbols, owner) = xlog_core::symbol::snapshot_checked_with_allocation_owner(
            &[*symbol],
            1,
            64,
            &mut |count, utf8| {
                let bytes = count
                    .checked_mul(std::mem::size_of::<(u32, Box<str>)>())
                    .and_then(|bytes| bytes.checked_mul(2))
                    .and_then(|bytes| utf8.checked_mul(2).and_then(|text| bytes.checked_add(text)))
                    .ok_or_else(
                        || xlog_core::symbol::SymbolSnapshotError::AllocationRejected {
                            detail: "evaluation scope allocation extent overflow".into(),
                        },
                    )?;
                let owner = budget.reserve_auxiliary(bytes as u64).map_err(|error| {
                    xlog_core::symbol::SymbolSnapshotError::AllocationRejected {
                        detail: error.to_string(),
                    }
                })?;
                Ok(Arc::new(owner) as Arc<dyn Send + Sync>)
            },
        )
        .map_err(|error| invalid(&error.to_string()))?;
        (symbols, Some(owner))
    } else {
        (
            xlog_core::symbol::snapshot_checked(&[*symbol], 1, 64)
                .map_err(|error| invalid(&error.to_string()))?,
            None,
        )
    };
    let scope = symbols
        .entries()
        .first()
        .map(|(_, text)| text.as_ref())
        .ok_or_else(|| invalid("evaluation context scope symbol is unavailable"))?;
    if scope.len() != 64
        || !scope
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(invalid(
            "evaluation context scope is not its canonical lowercase digest",
        ));
    }
    Ok(Some(admission.records.len() - 1))
}

fn editable_source_from_admission_owned(
    admission: &SemanticAdmissionRecords,
    budget: Option<&xlog_cuda::SemanticReplayMaterialBudget>,
) -> PyResult<Option<EditableTaskSource>> {
    if admission.predicates.len() != 3
        || admission.predicates[0].predicate != RelId(1)
        || admission.predicates[0].role != SemanticRecordRole::Statement
        || admission.predicates[1].predicate != RelId(2)
        || admission.predicates[1].role != SemanticRecordRole::Qualifier
        || admission.predicates[2].predicate != RelId(3)
        || admission.predicates[2].role != SemanticRecordRole::Qualifier
        || admission.predicates[0].schema.sort_labels()
            != [
                "task-statement-ordinal",
                "task-statement-text",
                "truth4-admissibility-mask",
            ]
        || admission.predicates[1].schema.sort_labels() != ["task-input-kind", "task-input-text"]
        || admission.predicates[2].schema.sort_labels()
            != ["task-query-ordinal", "task-statement-record"]
        || admission.predicates[0].schema.key_columns != [0]
        || admission.predicates[1].schema.key_columns != [0]
        || admission.predicates[2].schema.key_columns != [0]
        || !admission.predicates[0]
            .schema
            .columns
            .iter()
            .map(|(name, scalar)| (name.as_str(), *scalar))
            .eq([
                ("ordinal", ScalarType::U32),
                ("statement", ScalarType::Symbol),
                ("truth_mask", ScalarType::U32),
            ])
        || !admission.predicates[1]
            .schema
            .columns
            .iter()
            .map(|(name, scalar)| (name.as_str(), *scalar))
            .eq([("kind", ScalarType::U32), ("content", ScalarType::Symbol)])
        || !admission.predicates[2]
            .schema
            .columns
            .iter()
            .map(|(name, scalar)| (name.as_str(), *scalar))
            .eq([
                ("ordinal", ScalarType::U32),
                ("statement_record", ScalarType::U32),
            ])
    {
        return Ok(None);
    }
    let scope_record = evaluation_scope_record(admission, budget)?;
    let record_end = scope_record.unwrap_or(admission.records.len());
    let mut begin = 0;
    let mut segments = 0;
    let mut source: Option<EditableTaskSource> = None;
    while begin < record_end {
        let statement_end = begin
            + admission.records[begin..record_end]
                .iter()
                .take_while(|record| record.predicate == RelId(1))
                .count();
        let input_end = statement_end
            + admission.records[statement_end..record_end]
                .iter()
                .take_while(|record| record.predicate == RelId(2))
                .count();
        let end = input_end
            + admission.records[input_end..record_end]
                .iter()
                .take_while(|record| record.predicate == RelId(3))
                .count();
        if end == begin {
            return editable_source_segment(admission, begin, record_end, scope_record, budget);
        }
        segments += 1;
        if segments > 2 || (segments > 1 && scope_record.is_none()) {
            return Err(invalid(
                "editable task admission changed its original context segments",
            ));
        }
        let Some(mut target) =
            editable_source_segment(admission, begin, end, scope_record, budget)?
        else {
            return Ok(None);
        };
        if let Some(prefix) = source {
            let reservation = budget
                .map(|budget| {
                    let bytes =
                        xlog_cuda::SemanticProgramAdmission::evaluation_context_allocation_bytes(
                            &prefix.program,
                            &target.program,
                        )
                        .map_err(invalid)?;
                    budget.reserve_auxiliary(bytes as u64).map_err(xlog_err)
                })
                .transpose()?;
            target.program = Arc::new(
                xlog_cuda::SemanticProgramAdmission::evaluation_context(
                    &prefix.program,
                    &target.program,
                    u32::try_from(begin)
                        .map_err(|_| invalid("evaluation context record offset overflow"))?,
                )
                .map_err(invalid)?,
            );
            if let Some(reservation) = reservation {
                let allocations = target
                    .allocations
                    .as_mut()
                    .and_then(Arc::get_mut)
                    .ok_or_else(|| {
                        invalid("evaluation context lost its original compile allocation owner")
                    })?;
                allocations._context = Some((
                    prefix.allocations.ok_or_else(|| {
                        invalid("evaluation prefix lost its original compile allocation owner")
                    })?,
                    reservation,
                ));
            }
        }
        for record in &mut target.query_records {
            *record = record
                .checked_add(
                    u32::try_from(begin)
                        .map_err(|_| invalid("evaluation context record offset overflow"))?,
                )
                .ok_or_else(|| invalid("evaluation query record offset overflow"))?;
        }
        target.observer_record_offset = u32::try_from(begin)
            .map_err(|_| invalid("evaluation observer record offset overflow"))?;
        source = Some(target);
        begin = end;
    }
    if scope_record.is_some() && segments != 2 {
        return Err(invalid(
            "evaluation scope requires its original donor and target segments",
        ));
    }
    if source.is_none() {
        return editable_source_segment(admission, 0, 0, scope_record, budget);
    }
    Ok(source)
}

fn editable_source_segment(
    admission: &SemanticAdmissionRecords,
    record_begin: usize,
    record_end: usize,
    scope_record: Option<usize>,
    budget: Option<&xlog_cuda::SemanticReplayMaterialBudget>,
) -> PyResult<Option<EditableTaskSource>> {
    let records = &admission.records[record_begin..record_end];
    let statement_count = records
        .iter()
        .take_while(|record| record.predicate == RelId(1))
        .count();
    let source_count = records[statement_count..]
        .iter()
        .take_while(|record| record.predicate == RelId(2))
        .count();
    let selector_begin = statement_count
        .checked_add(source_count)
        .ok_or_else(|| invalid("editable task record geometry overflow"))?;
    let query_count = records.len().saturating_sub(selector_begin);
    if statement_count == 0
        || statement_count > u32::MAX as usize - 3
        || source_count != 3
        || query_count == 0
        || admission.records.len() > u32::MAX as usize
        || !admission.supports.is_empty()
    {
        return Err(invalid(
            "editable task admission requires exactly three visible source records",
        ));
    }
    let overflow = || invalid("editable source allocation extent overflow");
    let add = |a: usize, b: usize| a.checked_add(b).ok_or_else(overflow);
    let mul = |a: usize, b: usize| a.checked_mul(b).ok_or_else(overflow);
    let symbol_count = records
        .iter()
        .flat_map(|record| &record.arguments)
        .filter(|argument| matches!(argument, SemanticArgument::Symbol(_)))
        .count();
    let vector_bytes = add(
        mul(
            statement_count,
            std::mem::size_of::<String>()
                + std::mem::size_of::<u8>()
                + std::mem::size_of::<(String, u8)>()
                + std::mem::size_of::<&str>(),
        )?,
        add(
            mul(
                source_count,
                std::mem::size_of::<String>() + std::mem::size_of::<u32>(),
            )?,
            add(
                mul(
                    query_count,
                    std::mem::size_of::<u32>() + std::mem::size_of::<&str>(),
                )?,
                add(
                    mul(symbol_count, std::mem::size_of::<u32>())?,
                    std::mem::size_of::<EditableTaskAllocations>()
                        + std::mem::size_of::<EditableProgramOwner>()
                        + 4 * std::mem::size_of::<usize>(),
                )?,
            )?,
        )?,
    )?;
    let vectors = budget
        .map(|budget| {
            budget
                .reserve_auxiliary(add(
                    vector_bytes,
                    usize::from(record_begin != 0) * std::mem::size_of::<u32>(),
                )? as u64)
                .map_err(xlog_err)
        })
        .transpose()?;
    let symbol_ids = budget.map(|_| {
        records
            .iter()
            .flat_map(|record| &record.arguments)
            .filter_map(|argument| match argument {
                SemanticArgument::Symbol(id) => Some(*id),
                _ => None,
            })
            .collect::<Vec<_>>()
    });
    let snapshot = match (budget, symbol_ids.as_ref()) {
        (Some(budget), Some(ids)) => Some(
            xlog_core::symbol::snapshot_checked_with_allocation_owner(
                ids,
                ids.len(),
                usize::MAX,
                &mut |count, utf8| {
                    let bytes = count
                        .checked_mul(std::mem::size_of::<(u32, Box<str>)>())
                        .and_then(|n| n.checked_mul(2))
                        .and_then(|n| utf8.checked_mul(2).and_then(|text| n.checked_add(text)))
                        .ok_or_else(|| {
                            xlog_core::symbol::SymbolSnapshotError::AllocationRejected {
                                detail: "editable symbol allocation extent overflow".into(),
                            }
                        })?;
                    let owner = budget.reserve_auxiliary(bytes as u64).map_err(|error| {
                        xlog_core::symbol::SymbolSnapshotError::AllocationRejected {
                            detail: error.to_string(),
                        }
                    })?;
                    Ok(Arc::new(owner) as Arc<dyn Send + Sync>)
                },
            )
            .map_err(|error| invalid(&error.to_string()))?,
        ),
        _ => None,
    };
    let symbol_text = |argument: &SemanticArgument| -> PyResult<&str> {
        let SemanticArgument::Symbol(id) = argument else {
            return Err(invalid("editable task source must be an admitted symbol"));
        };
        snapshot
            .as_ref()
            .and_then(|(snapshot, _)| {
                snapshot
                    .entries()
                    .iter()
                    .find(|(original, _)| original == id)
            })
            .map(|(_, text)| text.as_ref())
            .ok_or_else(|| invalid("editable task source symbol is unavailable"))
    };
    let text_owner = if let Some(budget) = budget {
        let mut text = 0usize;
        for record in &records[..selector_begin] {
            let argument = record
                .arguments
                .get(1)
                .ok_or_else(|| invalid("editable task source has invalid typed arguments"))?;
            text = add(text, symbol_text(argument)?.len())?;
        }
        let source_text = |index: usize| {
            records[statement_count + index]
                .arguments
                .get(1)
                .ok_or_else(|| invalid("editable task input has invalid typed arguments"))
                .and_then(symbol_text)
        };
        // The source carrier and its actual Session/actor projections can own
        // three copies of each original text. The selected initial source has
        // its real ordered selector multiplicity, not all-history bytes.
        let mut initial = add(add(source_text(0)?.len(), source_text(1)?.len())?, 2)?;
        for record in &records[selector_begin..] {
            let Some(SemanticArgument::U32(statement)) = record.arguments.get(1) else {
                return Err(invalid(
                    "editable task query selector has invalid typed arguments",
                ));
            };
            let statement = (*statement as usize)
                .checked_sub(record_begin)
                .filter(|&statement| statement < statement_count)
                .and_then(|statement| records.get(statement))
                .and_then(|record| record.arguments.get(1))
                .ok_or_else(|| {
                    invalid("editable task query selection differs from its admission")
                })?;
            initial = add(initial, add(symbol_text(statement)?.len(), 5)?)?;
        }
        Some(
            budget
                .reserve_auxiliary(mul(add(text, initial)?, 3)? as u64)
                .map_err(xlog_err)?,
        )
    } else {
        None
    };
    let symbol = |argument: &SemanticArgument| -> PyResult<String> {
        let SemanticArgument::Symbol(id) = argument else {
            return Err(invalid("editable task source must be an admitted symbol"));
        };
        if snapshot.is_some() {
            return symbol_text(argument).map(str::to_owned);
        }
        xlog_core::symbol::resolve_checked(*id)
            .ok_or_else(|| invalid("editable task source symbol is unavailable"))
    };
    let scope_index = if record_begin != 0 {
        let scope = scope_record
            .ok_or_else(|| invalid("evaluation context has no original typed scope"))?;
        Some(u32::try_from(scope).map_err(|_| invalid("evaluation scope record offset overflow"))?)
    } else {
        None
    };
    let qualifiers = (record_begin + statement_count..record_begin + selector_begin)
        .map(|index| index as u32)
        .chain(scope_index)
        .collect::<Vec<_>>();
    let mut statements = Vec::with_capacity(statement_count);
    let mut masks = Vec::with_capacity(statement_count);
    for (index, record) in records[..statement_count].iter().enumerate() {
        let [SemanticArgument::U32(ordinal), content, SemanticArgument::U32(mask)] =
            record.arguments.as_slice()
        else {
            return Err(invalid(
                "editable task statement has invalid typed arguments",
            ));
        };
        if record.predicate != RelId(1)
            || *ordinal != index as u32
            || record.qualifiers != qualifiers
            || !(1..=15).contains(mask)
        {
            return Err(invalid(
                "editable task statement order or source links differ",
            ));
        }
        statements.push(symbol(content)?);
        masks.push(*mask as u8);
    }
    let mut sources = Vec::with_capacity(source_count);
    for (index, record) in records[statement_count..selector_begin].iter().enumerate() {
        let [SemanticArgument::U32(kind), content] = record.arguments.as_slice() else {
            return Err(invalid("editable task input has invalid typed arguments"));
        };
        if record.predicate != RelId(2) || *kind != index as u32 || !record.qualifiers.is_empty() {
            return Err(invalid(
                "editable task input order differs from its admission",
            ));
        }
        sources.push(symbol(content)?);
    }
    let mut query_records = Vec::with_capacity(query_count);
    for (index, record) in records[selector_begin..].iter().enumerate() {
        let [SemanticArgument::U32(ordinal), SemanticArgument::U32(statement)] =
            record.arguments.as_slice()
        else {
            return Err(invalid(
                "editable task query selector has invalid typed arguments",
            ));
        };
        if record.predicate != RelId(3)
            || *ordinal != index as u32
            || (*statement as usize)
                .checked_sub(record_begin)
                .is_none_or(|statement| statement >= statement_count)
            || !record.qualifiers.is_empty()
        {
            return Err(invalid(
                "editable task query selection differs from its admission",
            ));
        }
        query_records.push((*statement as usize - record_begin) as u32);
    }
    let statement_texts = statements.iter().map(String::as_str).collect::<Vec<_>>();
    let (mut program, mut allocations) = match budget {
        Some(budget) => {
            let (program, native) = xlog_gpu::logic::compile_positive_task_with_allocation_owner(
                &sources[0],
                &sources[1],
                &statement_texts,
                &query_records,
                &mut |bytes| {
                    budget
                        .reserve_auxiliary(bytes)
                        .map(|owner| Arc::new(owner) as Arc<dyn Send + Sync>)
                        .map_err(|error| xlog_core::XlogError::Compilation(error.to_string()))
                },
            )
            .map_err(xlog_err)?;
            (
                program,
                Some(Arc::new(EditableTaskAllocations {
                    _vectors: vectors.expect("original source vector allocation owner"),
                    _text: text_owner.expect("original source text allocation owner"),
                    _program: native,
                    _image: None,
                    _image_declaration: None,
                    _context: None,
                })),
            )
        }
        None => (
            xlog_gpu::logic::compile_positive_task(
                &sources[0],
                &sources[1],
                &statement_texts,
                &query_records,
            )
            .map_err(xlog_err)?,
            None,
        ),
    };
    let (image_declaration, declaration_owner) =
        super::program_image::ProgramImageDeclaration::from_source(&sources[2], budget)?;
    let image_owner = budget
        .map(|budget| {
            budget
                .reserve_auxiliary(image_declaration.allocation_bound(&program)?)
                .map_err(xlog_err)
        })
        .transpose()?;
    program.image = image_declaration.lower(&program)?;
    if let Some(allocations) = allocations.as_mut() {
        let allocations = Arc::get_mut(allocations)
            .ok_or_else(|| invalid("new image allocation has a shared owner"))?;
        allocations._image = image_owner;
        allocations._image_declaration = declaration_owner;
    }
    Ok(Some(EditableTaskSource {
        program: Arc::new(program),
        image_declaration,
        initial_source: xlog_gpu::logic::positive_task_source(
            &sources[0],
            &sources[1],
            &query_records
                .iter()
                .map(|record| statement_texts[*record as usize])
                .collect::<Vec<_>>(),
        ),
        initial_theory: sources[0].clone(),
        input_facts: sources[1].clone(),
        statements: statements.into_iter().zip(masks).collect(),
        query_records,
        observer_record_offset: 0,
        allocations,
    }))
}

pub(super) struct AuthoredTaskSource {
    program_image: Arc<super::program_image::ProgramImageDeclaration>,
    initial_theory: String,
    input_facts: String,
    observer_program: Option<String>,
    statements: Vec<(String, u8)>,
    statement_records: Vec<u32>,
}

impl AuthoredTaskSource {
    fn read(
        initial_theory: &Bound<'_, PyAny>,
        input_facts: &Bound<'_, PyAny>,
        observer_program: &Bound<'_, PyAny>,
        statements: &Bound<'_, PyAny>,
        query_records: &Bound<'_, PyAny>,
        program_image: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let initial_theory = exact_text(initial_theory, "initial_theory")?;
        let input_facts = exact_text(input_facts, "input_facts")?;
        let observer_program = if observer_program.is_none() {
            None
        } else {
            Some(exact_text(observer_program, "observer_program")?)
        };
        let statements = exact_statements(statements)?;
        let statement_records = exact_unsigned_tuple(query_records, "query_records")?
            .into_iter()
            .map(|record| {
                u32::try_from(record)
                    .map_err(|_| invalid("query record exceeds its native index domain"))
            })
            .collect::<PyResult<Vec<_>>>()?;
        if statement_records.is_empty()
            || statement_records.len() > u32::MAX as usize
            || statement_records
                .iter()
                .any(|record| *record as usize >= statements.len())
        {
            return Err(invalid(
                "query_records requires a finite nonempty selection of original Statements",
            ));
        }
        Ok(Self {
            program_image: super::program_image::declaration(program_image)?,
            initial_theory,
            input_facts,
            observer_program,
            statements,
            statement_records,
        })
    }

    pub(super) fn from_tuple(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if !value.is_exact_instance_of::<PyTuple>() {
            return Err(invalid("cold source requires an exact builtin six-tuple"));
        }
        let fields = value.cast::<PyTuple>()?;
        if fields.len() != 6 {
            return Err(invalid(
                "cold source requires its five original fields and native program image",
            ));
        }
        Self::read(
            &fields.get_item(0)?,
            &fields.get_item(1)?,
            &fields.get_item(2)?,
            &fields.get_item(3)?,
            &fields.get_item(4)?,
            &fields.get_item(5)?,
        )
    }

    fn update_digest(&self, digest: &mut Sha256) {
        let text = |digest: &mut Sha256, value: &str| {
            digest.update((value.len() as u64).to_le_bytes());
            digest.update(value.as_bytes());
        };
        text(digest, &self.initial_theory);
        text(digest, &self.input_facts);
        text(digest, self.program_image.source());
        if let Some(observer) = &self.observer_program {
            digest.update([1]);
            text(digest, observer);
        } else {
            digest.update([0]);
        }
        digest.update((self.statements.len() as u64).to_le_bytes());
        for (statement, mask) in &self.statements {
            text(digest, statement);
            digest.update([*mask]);
        }
        digest.update((self.statement_records.len() as u64).to_le_bytes());
        for record in &self.statement_records {
            digest.update(record.to_le_bytes());
        }
    }

    pub(super) fn admission(&self) -> PyResult<SemanticAdmissionRecords> {
        task_admission(
            &self.initial_theory,
            &self.input_facts,
            &self.statements,
            &self.statement_records,
            self.program_image.source(),
        )
    }
}

fn exact_text(value: &Bound<'_, PyAny>, name: &str) -> PyResult<String> {
    if !value.is_exact_instance_of::<PyString>() {
        return Err(invalid(&format!("{name} requires an exact builtin str")));
    }
    Ok(value.cast::<PyString>()?.to_str()?.to_owned())
}

fn exact_unsigned_tuple(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u64>> {
    if !value.is_exact_instance_of::<PyTuple>() {
        return Err(invalid(&format!("{name} requires an exact builtin tuple")));
    }
    value
        .cast::<PyTuple>()?
        .iter()
        .map(|item| {
            if !item.is_exact_instance_of::<PyInt>() {
                return Err(invalid(&format!(
                    "{name} entries require exact builtin ints"
                )));
            }
            item.extract::<u64>()
        })
        .collect()
}

fn exact_statements(value: &Bound<'_, PyAny>) -> PyResult<Vec<(String, u8)>> {
    if !value.is_exact_instance_of::<PyTuple>() {
        return Err(invalid("statements requires an exact builtin tuple"));
    }
    let value = value.cast::<PyTuple>()?;
    if value.is_empty() || value.len() > u32::MAX as usize - 3 {
        return Err(invalid(
            "cold semantic task requires a finite nonempty ordered statement roster",
        ));
    }
    value
        .iter()
        .map(|row| {
            if !row.is_exact_instance_of::<PyTuple>() {
                return Err(invalid(
                    "each statement requires an exact (text, truth_mask) tuple",
                ));
            }
            let row = row.cast::<PyTuple>()?;
            if row.len() != 2 {
                return Err(invalid("each statement requires text and truth_mask"));
            }
            let text = exact_text(&row.get_item(0)?, "statement text")?;
            if text.is_empty() || !row.get_item(1)?.is_exact_instance_of::<PyInt>() {
                return Err(invalid(
                    "statement text must be nonempty and truth_mask an exact int",
                ));
            }
            let mask = row.get_item(1)?.extract::<u8>()?;
            if !(1..=15).contains(&mask) {
                return Err(invalid(
                    "statement truth_mask must be a nonempty Truth4 mask",
                ));
            }
            Ok((text, mask))
        })
        .collect()
}

fn schema(columns: Vec<(&str, ScalarType, &str)>, key_columns: Vec<usize>) -> PyResult<Schema> {
    let labels = columns
        .iter()
        .map(|(_, _, label)| (*label).to_owned())
        .collect();
    let mut schema = Schema::new(
        columns
            .into_iter()
            .map(|(name, scalar, _)| (name.to_owned(), scalar))
            .collect(),
    )
    .with_sort_labels(labels)
    .map_err(super::val_err)?;
    schema.key_columns = key_columns;
    Ok(schema)
}

fn task_admission(
    initial_theory: &str,
    input_facts: &str,
    statements: &[(String, u8)],
    query_records: &[u32],
    image_source: &str,
) -> PyResult<SemanticAdmissionRecords> {
    let statement_schema = schema(
        vec![
            ("ordinal", ScalarType::U32, "task-statement-ordinal"),
            ("statement", ScalarType::Symbol, "task-statement-text"),
            ("truth_mask", ScalarType::U32, "truth4-admissibility-mask"),
        ],
        vec![0],
    )?;
    let input_schema = schema(
        vec![
            ("kind", ScalarType::U32, "task-input-kind"),
            ("content", ScalarType::Symbol, "task-input-text"),
        ],
        vec![0],
    )?;
    let query_schema = schema(
        vec![
            ("ordinal", ScalarType::U32, "task-query-ordinal"),
            ("statement_record", ScalarType::U32, "task-statement-record"),
        ],
        vec![0],
    )?;
    // Never admit the hidden observer program into SemanticAdmissionRecords;
    // admitted input records enter both statement feedback qualifiers and
    // device operand codebooks visible to the proposal policy.
    let sources = [initial_theory, input_facts, image_source];
    if statements
        .len()
        .checked_add(sources.len())
        .and_then(|count| count.checked_add(query_records.len()))
        .is_none_or(|count| count > u32::MAX as usize)
    {
        return Err(invalid(
            "task admission record geometry exceeds its original index domain",
        ));
    }
    let qualifiers = (statements.len()..statements.len() + sources.len())
        .map(|index| index as u32)
        .collect::<Vec<_>>();
    let mut records = statements
        .iter()
        .enumerate()
        .map(|(ordinal, (statement, mask))| SemanticTypedRecord {
            predicate: RelId(1),
            arguments: vec![
                SemanticArgument::U32(ordinal as u32),
                SemanticArgument::Symbol(xlog_core::symbol::intern(statement)),
                SemanticArgument::U32(u32::from(*mask)),
            ],
            qualifiers: qualifiers.clone(),
        })
        .collect::<Vec<_>>();
    records.extend(
        sources
            .into_iter()
            .enumerate()
            .map(|(kind, content)| SemanticTypedRecord {
                predicate: RelId(2),
                arguments: vec![
                    SemanticArgument::U32(kind as u32),
                    SemanticArgument::Symbol(xlog_core::symbol::intern(content)),
                ],
                qualifiers: Vec::new(),
            }),
    );
    records.extend(
        query_records
            .iter()
            .enumerate()
            .map(|(ordinal, statement)| SemanticTypedRecord {
                predicate: RelId(3),
                arguments: vec![
                    SemanticArgument::U32(ordinal as u32),
                    SemanticArgument::U32(*statement),
                ],
                qualifiers: Vec::new(),
            }),
    );
    Ok(SemanticAdmissionRecords {
        predicates: vec![
            SemanticPredicateRecord {
                predicate: RelId(1),
                role: SemanticRecordRole::Statement,
                schema: statement_schema,
            },
            SemanticPredicateRecord {
                predicate: RelId(2),
                role: SemanticRecordRole::Qualifier,
                schema: input_schema,
            },
            SemanticPredicateRecord {
                predicate: RelId(3),
                role: SemanticRecordRole::Qualifier,
                schema: query_schema,
            },
        ],
        records,
        supports: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_admission_emits_only_three_visible_sources() {
        let initial_theory = "pred edge(Symbol, Symbol).";
        let input_facts = "edge(a, b).";
        let image_source = "image:test-hex";
        let statements = vec![("edge(a, b)".to_owned(), 3u8)];
        let admission =
            task_admission(initial_theory, input_facts, &statements, &[0], image_source)
                .expect("three-source task admission");

        let source_records: Vec<_> = admission
            .records
            .iter()
            .filter(|record| record.predicate == RelId(2))
            .collect();
        assert_eq!(source_records.len(), 3);
        assert_eq!(admission.records[0].predicate, RelId(1));
        assert_eq!(admission.records[0].qualifiers, vec![1, 2, 3]);

        let expected = [initial_theory, input_facts, image_source];
        for (idx, (record, expected_text)) in source_records.iter().zip(expected).enumerate() {
            assert_eq!(record.arguments[0], SemanticArgument::U32(idx as u32));
            let SemanticArgument::Symbol(sym) = record.arguments[1] else {
                panic!("expected symbol source content");
            };
            let resolved = xlog_core::symbol::resolve(sym);
            assert_eq!(resolved, expected_text);
        }
    }

    #[test]
    fn editable_source_rejects_four_source_admission_with_observer() {
        Python::initialize();
        let mut admission = task_admission(
            "pred edge(Symbol, Symbol).",
            "edge(a, b).",
            &[("edge(a, b)".to_owned(), 3u8)],
            &[0],
            "image:test-hex",
        )
        .expect("base three-source admission");

        // Inject a legacy fourth RelId(2) source representing a leaked observer program.
        let observer_record = SemanticTypedRecord {
            predicate: RelId(2),
            arguments: vec![
                SemanticArgument::U32(2),
                SemanticArgument::Symbol(xlog_core::symbol::intern(
                    "pred edge(Symbol, Symbol).\nedge(a, b).\n?- edge(a, b).\n",
                )),
            ],
            qualifiers: Vec::new(),
        };
        admission.records[3].arguments[0] = SemanticArgument::U32(3);
        admission.records.insert(3, observer_record);
        admission.records[0].qualifiers = vec![1, 2, 3, 4];

        let err = editable_source_from_admission(&admission)
            .err()
            .expect("four-source admission must fail closed");
        assert!(
            err.to_string()
                .contains("requires exactly three visible source records"),
            "unexpected error: {err}"
        );
    }
}
