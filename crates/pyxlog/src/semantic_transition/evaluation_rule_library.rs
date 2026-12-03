//! Compile a fixed rule library through the canonical positive task compiler
//! for `DirectSemanticSession`.

use super::*;

/// Validate and compile a 32-rule authored library tuple `(records, digest_hex)`
/// against the context's original compiled task source.
pub(super) fn compile_direct_rule_library(
    value: Option<&Bound<'_, PyAny>>,
    ctx_data: &world::ContextSourceData,
) -> PyResult<Option<xlog_cuda::DirectRuleLibraryInput>> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_none() {
        return Ok(None);
    }
    if !value.is_exact_instance_of::<PyTuple>() {
        return Err(invalid(
            "rule library requires its original records and digest tuple",
        ));
    }
    let fields = value.cast::<PyTuple>()?;
    if fields.len() != 2 {
        return Err(invalid("rule library requires exactly records and digest"));
    }
    let records = fields.get_item(0)?;
    let digest = fields.get_item(1)?;
    if !records.is_exact_instance_of::<PyTuple>() {
        return Err(invalid(
            "rule library records require an exact immutable tuple",
        ));
    }
    let records = records.cast::<PyTuple>()?;
    if records.len() != 32 {
        return Err(invalid(
            "rule library requires its complete ordered thirty-two rules",
        ));
    }
    if !digest.is_exact_instance_of::<PyString>() {
        return Err(invalid("rule library digest requires exact text"));
    }
    let expected_digest = replay_digest_identity(digest.cast::<PyString>()?.to_str()?)?;
    let mut validated_records = Vec::with_capacity(32);
    let mut total_len = 0usize;
    for record in records.iter() {
        if !record.is_exact_instance_of::<PyBytes>() {
            return Err(invalid(
                "rule library records require exact immutable bytes",
            ));
        }
        let bytes = record.cast::<PyBytes>()?.as_bytes();
        let text =
            std::str::from_utf8(bytes).map_err(|_| invalid("rule library record is not UTF-8"))?;
        if text.is_empty() || text.contains(['\n', '\r']) {
            return Err(invalid(
                "rule library record must contain one unframed rule",
            ));
        }
        xlog_gpu::logic::validate_positive_rule_library_record_with_allocation_owner(
            text,
            &mut |_bytes| Ok(Arc::new(()) as Arc<dyn Send + Sync>),
        )
        .map_err(xlog_err)?;
        total_len = total_len
            .checked_add(bytes.len())
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| invalid("rule library declaration length overflow"))?;
        validated_records.push(bytes.to_vec());
    }
    let mut declaration_bytes = Vec::with_capacity(total_len);
    for bytes in validated_records {
        declaration_bytes.extend_from_slice(&bytes);
        declaration_bytes.push(b'\n');
    }
    if <[u8; 32]>::from(Sha256::digest(&declaration_bytes)) != *expected_digest.as_bytes() {
        return Err(invalid(
            "rule library bytes differ from their original ordered digest",
        ));
    }
    let editable = ctx_data
        .owner
        .declaration
        .editable_sources
        .get(ctx_data.index as usize)
        .ok_or_else(|| invalid("rule library requires the original positive task program"))?;
    let declaration_text = std::str::from_utf8(&declaration_bytes)
        .map_err(|_| invalid("rule library declaration changed its UTF-8 encoding"))?;
    let mut source =
        String::with_capacity(editable.initial_theory.len() + 1 + declaration_text.len());
    source.push_str(&editable.initial_theory);
    source.push('\n');
    source.push_str(declaration_text);
    let texts = editable
        .statements
        .iter()
        .map(|(text, _)| text.as_str())
        .collect::<Vec<_>>();
    let (mut compiled, _compiler_owner) =
        xlog_gpu::logic::compile_positive_task_with_allocation_owner(
            &source,
            &editable.input_facts,
            &texts,
            &editable.query_records,
            &mut |_bytes| Ok(Arc::new(()) as Arc<dyn Send + Sync>),
        )
        .map_err(xlog_err)?;
    let program = editable.program.as_ref();
    if compiled.predicate_count != program.predicate_count
        || compiled.predicate_arities != program.predicate_arities
        || compiled.initial_facts != program.initial_facts
        || compiled.queries != program.queries
        || compiled.query_records != program.query_records
        || compiled.observation_facts != program.observation_facts
        || compiled.initial_rules.len() != program.initial_rules.len() + 32
        || !compiled.initial_rules.starts_with(&program.initial_rules)
    {
        return Err(invalid(
            "rule library changed the original vocabulary, facts, queries or program",
        ));
    }
    let rules = compiled
        .initial_rules
        .split_off(program.initial_rules.len());
    Ok(Some(xlog_cuda::DirectRuleLibraryInput {
        declaration_bytes,
        digest: expected_digest,
        rules,
    }))
}
