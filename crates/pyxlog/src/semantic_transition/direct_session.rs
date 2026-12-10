//! Thin trusted-process PyO3 wrapper (`DirectSemanticSession`) over
//! `xlog_cuda::DirectSemanticSession` and the 17.3K-LOC scientific CUDA kernels.

use super::*;
use std::path::PathBuf;
use xlog_cuda::{
    DirectFeedbackIntervention, DirectFoldAssignment, DirectPolicyInputs,
    DirectProposalStepDiagnostics, DirectPublishedState, DirectRetentionAnchorState,
    DirectSemanticSession, DirectStandalonePolicyRow, DirectStandalonePolicyRowOutcome,
    DirectStepContinuationInput, DirectStepInputViews, DirectStepOutcome,
    SemanticCleanConditioningLaw, SemanticEvaluationIntervention, SemanticMaskWeightingLaw,
    SemanticTaskPriorityGoal, SemanticTaskPriorityLevel, SemanticTrainingViewOrigin,
};

fn parse_evaluation_intervention(
    raw: Option<&str>,
) -> PyResult<Option<SemanticEvaluationIntervention>> {
    match raw {
        None | Some("") | Some("v3") | Some("v3_insert_rule") | Some("structural") => Ok(None),
        Some("v1") | Some("v1_fixed_library") | Some("fixed_rule_activation") => {
            Ok(Some(SemanticEvaluationIntervention::FixedRuleActivation))
        }
        Some("v0") | Some("v0_no_edit") | Some("no_edit") => {
            Ok(Some(SemanticEvaluationIntervention::NoEdit))
        }
        Some(other) => Err(PyValueError::new_err(format!(
            "invalid evaluation_intervention {other:?}; expected v0_no_edit, v1_fixed_library, or v3_insert_rule"
        ))),
    }
}

fn proposal_diag_to_py(
    py: Python<'_>,
    diag: &DirectProposalStepDiagnostics,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("step_index", diag.step_index)?;
    d.set_item("executed_bank", diag.executed_bank)?;
    d.set_item("advanced", diag.advanced)?;
    d.set_item("status", diag.status)?;
    d.set_item("winner_lane", diag.winner_lane)?;
    d.set_item("return_value", diag.return_value)?;
    d.set_item("importance_weight", diag.importance_weight)?;
    d.set_item("actor_eligible", diag.actor_eligible)?;
    d.set_item("cost_cap", diag.cost_cap)?;
    d.set_item("lane_refusal", diag.lane_refusal.to_vec())?;
    d.set_item(
        "edit_work",
        diag.edit_work
            .iter()
            .map(|&(ec, asup, dtc)| (ec, asup, dtc))
            .collect::<Vec<_>>(),
    )?;
    d.set_item("facts", diag.facts.to_vec())?;
    d.set_item(
        "edit_tuples",
        diag.edit_tuples
            .iter()
            .map(|t| t.to_vec())
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "query_truths",
        diag.query_truths
            .iter()
            .map(|v| v.clone())
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "query_attainments",
        diag.query_attainments
            .iter()
            .map(|v| v.clone())
            .collect::<Vec<_>>(),
    )?;
    d.set_item("choices", &diag.choices)?;
    d.set_item("legal_counts", &diag.legal_counts)?;
    d.set_item("active_counts", &diag.active_counts)?;
    d.set_item("selected_active", &diag.selected_active)?;
    d.set_item("selected_ranks", &diag.selected_ranks)?;
    d.set_item("log_probs", &diag.log_probs)?;
    d.set_item("component_baselines", &diag.component_baselines)?;
    d.set_item("text_margins", &diag.text_margins)?;
    d.set_item("edit_margins", &diag.edit_margins)?;
    let details = PyList::empty(py);
    for det in &diag.edit_details {
        let ed = PyDict::new(py);
        ed.set_item("ordinal", det.ordinal)?;
        ed.set_item("lane", det.lane)?;
        ed.set_item("slot", det.slot)?;
        ed.set_item("field", det.field)?;
        ed.set_item("choice", det.choice)?;
        ed.set_item("legal_count", det.legal_count)?;
        ed.set_item("active_count", det.active_count)?;
        ed.set_item("selected_active", det.selected_active)?;
        ed.set_item("selected_rank", det.selected_rank)?;
        ed.set_item("log_prob", det.log_prob)?;
        ed.set_item("top2_margin", det.top2_margin)?;
        ed.set_item("max_score", det.max_score)?;
        ed.set_item("selected_score", det.selected_score)?;
        details.append(ed)?;
    }
    d.set_item("edit_details", details)?;
    d.set_item("pre_source_u64", &diag.pre_source_u64)?;
    d.set_item("pre_prefix_u64", &diag.pre_prefix_u64)?;
    d.set_item("pre_prefix_extent", diag.pre_prefix_extent)?;
    d.set_item("pre_terminal", diag.pre_terminal)?;
    d.set_item("pre_feedback_features", &diag.pre_feedback_features)?;
    d.set_item("pre_feedback_validity", &diag.pre_feedback_validity)?;
    d.set_item("pre_feedback_slots", diag.pre_feedback_slots)?;
    d.set_item("pre_feedback_width", diag.pre_feedback_width)?;
    d.set_item(
        "pre_task_ground_bytes",
        PyBytes::new(py, &diag.pre_task_ground_bytes),
    )?;
    d.set_item(
        "pre_world_source_bytes",
        PyBytes::new(py, &diag.pre_world_source_bytes),
    )?;
    d.set_item(
        "pre_world_state_bytes",
        PyBytes::new(py, &diag.pre_world_state_bytes),
    )?;
    d.set_item(
        "pre_product_support",
        PyBytes::new(py, &diag.pre_product_support),
    )?;
    d.set_item("pre_text_rows_u64", &diag.pre_text_rows_u64)?;
    d.set_item("pre_text_count", diag.pre_text_count)?;
    d.set_item("pre_text_selected", &diag.pre_text_selected)?;
    Ok(d.unbind())
}

fn standalone_outcome_to_py(
    py: Python<'_>,
    o: &DirectStandalonePolicyRowOutcome,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("row_index", o.row_index)?;
    d.set_item("forward_status", o.forward_status)?;
    d.set_item("backward_status", o.backward_status)?;
    d.set_item("legal_counts", &o.legal_counts)?;
    d.set_item("active_counts", &o.active_counts)?;
    d.set_item("selected_active", &o.selected_active)?;
    d.set_item("log_probs", &o.log_probs)?;
    Ok(d.unbind())
}

fn parse_kind(kind: &str) -> PyResult<SemanticTransitionKind> {
    match kind {
        "proposal" => Ok(SemanticTransitionKind::Proposal),
        "recompute" => Ok(SemanticTransitionKind::Recompute),
        "drain" => Ok(SemanticTransitionKind::Drain),
        "update" => Ok(SemanticTransitionKind::Update),
        "control" => Ok(SemanticTransitionKind::Control),
        _ => Err(PyValueError::new_err(format!(
            "invalid transition kind {kind:?}"
        ))),
    }
}

fn identity_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Identity256> {
    let bytes: Vec<u8> = if let Ok(s) = obj.extract::<String>() {
        if s.len() != 64 {
            return Err(invalid("hex identity must be 64 characters"));
        }
        let mut out = Vec::with_capacity(32);
        for chunk in s.as_bytes().chunks_exact(2) {
            let pair = std::str::from_utf8(chunk).map_err(|_| invalid("invalid hex"))?;
            let b = u8::from_str_radix(pair, 16).map_err(|_| invalid("invalid hex byte"))?;
            out.push(b);
        }
        out
    } else {
        obj.extract::<Vec<u8>>()?
    };
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|_| invalid("identity must be 32 bytes"))?;
    Ok(Identity256::from_bytes(arr))
}

fn id_hex(id: Identity256) -> String {
    id.as_bytes().iter().map(|b| format!("{b:02x}")).collect()
}

fn published_state_to_py(py: Python<'_>, st: &DirectPublishedState) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("instance", PyBytes::new(py, st.instance.as_bytes()))?;
    d.set_item("instance_hex", id_hex(st.instance))?;
    d.set_item(
        "original_instance",
        PyBytes::new(py, st.original_instance.as_bytes()),
    )?;
    d.set_item("original_instance_hex", id_hex(st.original_instance))?;
    d.set_item(
        "recovered_instance",
        PyBytes::new(py, st.recovered_instance.as_bytes()),
    )?;
    d.set_item("word", st.word)?;
    d.set_item(
        "logical_digest",
        PyBytes::new(py, st.logical_digest.as_bytes()),
    )?;
    d.set_item("logical_digest_hex", id_hex(st.logical_digest))?;
    d.set_item(
        "model_geometry_digest",
        PyBytes::new(py, st.model_geometry_digest.as_bytes()),
    )?;
    d.set_item("model_generation", st.model_generation)?;
    d.set_item("authority_generation", st.authority_generation)?;
    d.set_item("prefix_extent", st.prefix_extent)?;
    d.set_item("ring_head", st.ring_head)?;
    d.set_item("terminal", st.terminal)?;
    d.set_item("terminal_position", st.terminal_position)?;
    d.set_item("fuel", st.fuel)?;
    d.set_item("proposal", st.proposal)?;
    d.set_item("stream_serial", st.stream_serial)?;
    d.set_item("family_id", st.family_id)?;
    d.set_item("training_cursor", st.training_cursor)?;
    d.set_item("training_rng", st.training_rng.to_vec())?;
    d.set_item("active_bank", st.active_bank)?;
    d.set_item("active_slab_slot", st.active_slab_slot)?;
    d.set_item("candidate_slab_slot", st.candidate_slab_slot)?;
    d.set_item("slab_bytes", st.slab_bytes)?;
    Ok(d.unbind())
}

fn retention_anchor_state_to_py(
    py: Python<'_>,
    st: &DirectRetentionAnchorState,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("enabled", st.enabled)?;
    d.set_item("sealed", st.sealed)?;
    d.set_item("anchor_correct", st.anchor_correct)?;
    d.set_item("anchor_denominator", st.anchor_denominator)?;
    d.set_item("anchor_model_generation", st.anchor_model_generation)?;
    d.set_item("phase_start_generation", st.phase_start_generation)?;
    d.set_item("anchor_lower_bound", st.anchor_lower_bound)?;
    d.set_item("row_content_identity", st.row_content_identity.to_vec())?;
    d.set_item("phase_instance", st.phase_instance.to_vec())?;
    Ok(d.unbind())
}

fn step_outcome_to_py(py: Python<'_>, o: &DirectStepOutcome) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("step_index", o.step_index)?;
    d.set_item("requested_kind", o.requested_kind.code())?;
    d.set_item("executed_kind", o.executed_kind)?;
    d.set_item("status", o.status)?;
    d.set_item("refusal", o.refusal)?;
    d.set_item("advanced", o.advanced)?;
    d.set_item("base_word", o.base_word)?;
    d.set_item("published_word", o.published_word)?;
    d.set_item(
        "logical_digest",
        PyBytes::new(py, o.logical_digest.as_bytes()),
    )?;
    d.set_item("logical_digest_hex", id_hex(o.logical_digest))?;
    d.set_item("model_generation", o.model_generation)?;
    d.set_item("prefix_extent", o.prefix_extent)?;
    d.set_item("terminal", o.terminal)?;
    d.set_item("fuel", o.fuel)?;
    d.set_item("proposal", o.proposal)?;
    d.set_item("winner_lane", o.winner_lane)?;
    d.set_item("return_value", o.return_value)?;
    d.set_item("importance_weight", o.importance_weight)?;
    d.set_item("actor_eligible", o.actor_eligible)?;
    d.set_item(
        "attempt_receipt_digest",
        PyBytes::new(py, o.attempt_receipt_digest.as_bytes()),
    )?;
    d.set_item("action_receipt_words", &o.action_receipt_words)?;
    d.set_item("state_bytes", PyBytes::new(py, &o.state_bytes))?;
    if let Some(canaries) = &o.canary_results {
        let list = PyList::empty(py);
        for c in canaries {
            let cd = PyDict::new(py);
            cd.set_item("abi", c.abi)?;
            cd.set_item("kind", c.kind)?;
            cd.set_item("row_ordinal", c.row_ordinal)?;
            cd.set_item("availability", c.availability)?;
            cd.set_item("reason", c.reason)?;
            cd.set_item("measurement_bits", c.measurement_bits)?;
            cd.set_item("memory_used", c.memory_used)?;
            cd.set_item("work_used", c.work_used)?;
            list.append(cd)?;
        }
        d.set_item("canary_results", list)?;
    } else {
        d.set_item("canary_results", py.None())?;
    }
    if let Some(rf) = &o.canary_refusal {
        let rd = PyDict::new(py);
        rd.set_item("abi", rf.abi)?;
        rd.set_item("reason", rf.reason)?;
        rd.set_item("kind", rf.kind)?;
        rd.set_item("row_ordinal", rf.row_ordinal)?;
        rd.set_item("measurement_bits", rf.measurement_bits)?;
        rd.set_item("lower_bound_bits", rf.lower_bound_bits)?;
        rd.set_item("upper_bound_bits", rf.upper_bound_bits)?;
        rd.set_item("memory_used", rf.memory_used)?;
        rd.set_item("memory_limit", rf.memory_limit)?;
        rd.set_item("work_used", rf.work_used)?;
        rd.set_item("work_limit", rf.work_limit)?;
        d.set_item("canary_refusal", rd)?;
    } else {
        d.set_item("canary_refusal", py.None())?;
    }
    Ok(d.unbind())
}

fn step_input_views_to_py(py: Python<'_>, v: DirectStepInputViews) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("step_index", v.step_index)?;
    d.set_item("bank", v.bank)?;
    d.set_item("model_slab_index", v.model_slab_index)?;
    d.set_item("candidate_slab_index", v.candidate_slab_index)?;
    d.set_item("source", crate::dlpack_capsule_from_tensor(py, v.source)?)?;
    d.set_item(
        "prefix_extent",
        crate::dlpack_capsule_from_tensor(py, v.prefix_extent)?,
    )?;
    d.set_item(
        "ring_head",
        crate::dlpack_capsule_from_tensor(py, v.ring_head)?,
    )?;
    d.set_item(
        "terminal",
        crate::dlpack_capsule_from_tensor(py, v.terminal)?,
    )?;
    d.set_item("prefix", crate::dlpack_capsule_from_tensor(py, v.prefix)?)?;
    d.set_item(
        "feedback_features",
        crate::dlpack_capsule_from_tensor(py, v.feedback_features)?,
    )?;
    d.set_item(
        "feedback_validity",
        crate::dlpack_capsule_from_tensor(py, v.feedback_validity)?,
    )?;
    d.set_item(
        "feedback_receipts",
        crate::dlpack_capsule_from_tensor(py, v.feedback_receipts)?,
    )?;
    d.set_item(
        "feedback_originals",
        crate::dlpack_capsule_from_tensor(py, v.feedback_originals)?,
    )?;
    d.set_item(
        "feedback_support_offsets",
        crate::dlpack_capsule_from_tensor(py, v.feedback_support_offsets)?,
    )?;
    d.set_item(
        "feedback_supports",
        crate::dlpack_capsule_from_tensor(py, v.feedback_supports)?,
    )?;
    let caches = PyDict::new(py);
    for (role, index, tensor) in v.cache_views {
        caches.set_item(
            (role, index),
            crate::dlpack_capsule_from_tensor(py, tensor)?,
        )?;
    }
    d.set_item("caches", caches)?;
    if let Some(tvs) = v.training_views {
        let tv_dict = PyDict::new(py);
        let mut tv_tuple_items: Vec<Py<PyAny>> = Vec::with_capacity(17);
        for (idx, (name, tensor)) in tvs.into_iter().enumerate() {
            let cap = crate::dlpack_capsule_from_tensor(py, tensor)?;
            if idx < 17 {
                tv_tuple_items.push(cap.clone_ref(py));
            }
            tv_dict.set_item(name, cap)?;
        }
        d.set_item("training_views", tv_dict)?;
        d.set_item("training_view_tuple", PyTuple::new(py, tv_tuple_items)?)?;
    } else {
        d.set_item("training_views", py.None())?;
        d.set_item("training_view_tuple", py.None())?;
    }
    if let Some(rows) = v.canary_rows {
        d.set_item("canary_rows", rows.to_vec())?;
    } else {
        d.set_item("canary_rows", py.None())?;
    }
    Ok(d.unbind())
}

fn parse_direct_layout(obj: &Bound<'_, PyAny>) -> PyResult<SemanticTensorLayout> {
    let mut budget = 1024 * 1024;
    let cv = ColdValue::read(obj, &mut budget, 0)?;
    parse_tensor_layout(&cv)
}

fn parse_direct_state_records(
    value: &Bound<'_, PyAny>,
    budget: &mut usize,
) -> PyResult<Vec<SemanticStateRecord>> {
    object_sequence(value, budget)?
        .iter()
        .map(|row| {
            let fields = object_sequence(row, budget)?;
            if fields.len() != 4 {
                return Err(invalid(
                    "direct state record needs (role, index, capacity, bytes)",
                ));
            }
            let role = SemanticStateRole::from_code(
                ColdValue::read(&fields[0], budget, 0)?.unsigned()?,
            )
            .ok_or_else(|| invalid("unknown native state role"))?;
            if matches!(
                role,
                SemanticStateRole::RuntimeContract
                    | SemanticStateRole::PrefixIdentity
                    | SemanticStateRole::IntentEntries
                    | SemanticStateRole::IntentPayload
                    | SemanticStateRole::Acknowledgements
            ) {
                return Err(invalid(
                    "native-generated runtime contract, prefix identity, intent, or acknowledgement record cannot be supplied by caller",
                ));
            }
            let index = ColdValue::read(&fields[1], budget, 0)?.unsigned()?;
            let capacity_bytes =
                usize::try_from(ColdValue::read(&fields[2], budget, 0)?.unsigned()?)
                    .map_err(|_| invalid("state-record capacity overflows"))?;
            if !fields[3].is_exact_instance_of::<PyBytes>() {
                return Err(invalid("state payload requires exact builtin bytes"));
            }
            let bytes = fields[3].cast::<PyBytes>()?.as_bytes();
            *budget = budget
                .checked_sub(bytes.len())
                .ok_or_else(|| invalid("direct state records exceed input bound"))?;
            if bytes.len() > capacity_bytes {
                return Err(invalid("state payload exceeds declared capacity"));
            }
            Ok(SemanticStateRecord {
                role,
                index,
                bytes: bytes.to_vec(),
                capacity_bytes,
            })
        })
        .collect()
}

fn parse_direct_parent(
    metadata: &Bound<'_, PyAny>,
    source: &Bound<'_, PyAny>,
    prefix: &Bound<'_, PyAny>,
    records: &Bound<'_, PyAny>,
    non_model_tensors: &Bound<'_, PyAny>,
    model_slab: Option<&Bound<'_, PyAny>>,
    slab_bytes: u64,
    model_views: &Bound<'_, PyAny>,
    authority_generation: u64,
    stream: i64,
) -> PyResult<SemanticParentBinding> {
    let mut budget = 64 * 1024 * 1024;
    let md = metadata.cast::<PyDict>()?;
    let get_cv = |key: &str, budget: &mut usize| -> PyResult<ColdValue> {
        let item = md
            .get_item(key)?
            .ok_or_else(|| invalid(&format!("missing parent metadata key {key:?}")))?;
        ColdValue::read(&item, budget, 0)
    };
    let get_u64 = |key: &str| -> PyResult<u64> {
        let item = md
            .get_item(key)?
            .ok_or_else(|| invalid(&format!("missing parent metadata key {key:?}")))?;
        item.extract::<u64>()
    };

    let source_cv = ColdValue::read(source, &mut budget, 0)?;
    let source_slots_vec = parse_text_slots(&source_cv)?;
    if source_slots_vec.len() != 32 {
        return Err(invalid("source must have exactly 32 text slots"));
    }
    let mut source_arr = [SemanticTextSlot::default(); 32];
    source_arr.copy_from_slice(&source_slots_vec);

    let prefix_cv = ColdValue::read(prefix, &mut budget, 0)?;
    let prefix_slots = parse_text_slots(&prefix_cv)?;

    let state_records = parse_direct_state_records(records, &mut budget)?;

    let rng_vals: Vec<u64> = md
        .get_item("rng")?
        .ok_or_else(|| invalid("missing rng"))?
        .extract()?;
    if rng_vals.len() != 4 {
        return Err(invalid(
            "rng must have 4 entries (model_gen, serial, family, proposal)",
        ));
    }
    let rng = SemanticRngBinding {
        model_generation: u32::try_from(rng_vals[0])
            .map_err(|_| invalid("rng model_generation exceeds u32"))?,
        stream_serial: rng_vals[1],
        family_id: u8::try_from(rng_vals[2]).map_err(|_| invalid("rng family_id exceeds u8"))?,
        proposal: u32::try_from(rng_vals[3]).map_err(|_| invalid("rng proposal exceeds u32"))?,
    };

    let terminal_tokens: Vec<u64> = md
        .get_item("terminal_tokens")?
        .ok_or_else(|| invalid("missing terminal_tokens"))?
        .extract()?;
    let active_layouts_cv = get_cv("active_layouts", &mut budget)?;
    let active_layouts = active_layouts_cv
        .sequence()?
        .iter()
        .map(parse_tensor_layout)
        .collect::<PyResult<Vec<_>>>()?;
    let model_numerical_mode = get_cv("model_numerical_mode", &mut budget)?.canonical_bytes();
    let model_contract_layout =
        parse_model_contract_layout(&get_cv("model_contract_layout", &mut budget)?)?;

    let nonterminal_intent = match md.get_item("nonterminal_intent")? {
        Some(v) if !v.is_none() => Some(read_nonterminal_intent(&v, &mut budget)?),
        _ => None,
    };
    let replay_append = match md.get_item("replay_append")? {
        Some(v) if !v.is_none() => {
            let cv = ColdValue::read(&v, &mut budget, 0)?;
            read_replay_capacity(&cv)?
        }
        _ => None,
    };

    let eff_item = md
        .get_item("intent_effect")?
        .ok_or_else(|| invalid("missing intent_effect"))?;
    let intent_effect: Vec<u8> = if let Ok(b) = eff_item.extract::<Vec<u8>>() {
        b
    } else {
        let s: String = eff_item.extract()?;
        let mut out = Vec::with_capacity(s.len() / 2);
        for c in s.as_bytes().chunks_exact(2) {
            let hex = std::str::from_utf8(c).map_err(|_| invalid("invalid effect hex"))?;
            out.push(u8::from_str_radix(hex, 16).map_err(|_| invalid("invalid hex"))?);
        }
        out
    };

    let training_rng_vec: Vec<u64> = md
        .get_item("training_rng")?
        .ok_or_else(|| invalid("missing training_rng"))?
        .extract()?;
    let training_rng: [u64; 4] = training_rng_vec
        .try_into()
        .map_err(|_| invalid("training_rng must have 4 u64 words"))?;

    let role_counts_vec: Vec<u64> = md
        .get_item("role_counts")?
        .ok_or_else(|| invalid("missing role_counts"))?
        .extract()?;
    let role_counts: [u64; 55] = role_counts_vec
        .try_into()
        .map_err(|_| invalid("role_counts must have 55 entries"))?;

    let topo_id = identity_from_py(&metadata.get_item("topology_identity")?)?;
    let table_id = identity_from_py(&metadata.get_item("table_identity")?)?;

    // Parse non-model tensors: list of (layout_tuple, logical_begin, logical_end, tensor_dlpack)
    let mut tensors: Vec<SemanticTensorInput> = Vec::new();
    for item in non_model_tensors.try_iter()? {
        let item = item?;
        let tup = item.cast::<PyTuple>()?;
        if tup.len() != 4 {
            return Err(invalid(
                "non_model_tensor entry must be (layout, logical_begin, logical_end, tensor)",
            ));
        }
        let layout = parse_direct_layout(&tup.get_item(0)?)?;
        let logical_begin: u64 = tup.get_item(1)?.extract()?;
        let logical_end: u64 = tup.get_item(2)?.extract()?;
        let dlpack = crate::dlpack_from_py_for_stream(&tup.get_item(3)?, stream)?;
        tensors.push(SemanticTensorInput {
            layout,
            logical_begin,
            logical_end,
            tensor: dlpack,
            native_allocation: None,
        });
    }

    // Parse model_views: list of (layout_tuple, byte_offset, logical_begin, logical_end, view_tensor)
    let mut views_vec: Vec<SemanticModelView> = Vec::new();
    for item in model_views.try_iter()? {
        let item = item?;
        let tup = item.cast::<PyTuple>()?;
        if tup.len() != 5 {
            return Err(invalid(
                "model_view entry must be (layout, byte_offset, logical_begin, logical_end, view_tensor)",
            ));
        }
        let layout = parse_direct_layout(&tup.get_item(0)?)?;
        let byte_offset: u64 = tup.get_item(1)?.extract()?;
        let logical_begin: u64 = tup.get_item(2)?.extract()?;
        let logical_end: u64 = tup.get_item(3)?.extract()?;
        let dlpack = crate::dlpack_from_py_for_stream(&tup.get_item(4)?, stream)?;
        views_vec.push(SemanticModelView {
            role: layout.role,
            index: layout.index,
            storage: 0,
            byte_offset,
        });
        tensors.push(SemanticTensorInput {
            layout,
            logical_begin,
            logical_end,
            tensor: dlpack,
            native_allocation: None,
        });
    }

    let mut allocs = Vec::new();
    if let Some(slab_obj) = model_slab {
        let dlpack = crate::dlpack_from_py_for_stream(slab_obj, stream)?;
        let slab_layout = SemanticTensorLayout {
            role: 0,
            index: 0,
            scalar_type: 1,
            element_bytes: 1,
            rank: 1,
            dimensions: [slab_bytes, 0, 0, 0],
            logical_axis: u64::MAX,
            strides_bytes: [1, 0, 0, 0],
        };
        allocs.push(SemanticTensorInput {
            layout: slab_layout,
            logical_begin: 0,
            logical_end: 0,
            tensor: dlpack,
            native_allocation: None,
        });
    }

    let model_memory = SemanticModelMemory {
        allocations: allocs,
        storages: vec![SemanticModelStorage {
            allocation: 0,
            byte_offset: 0,
            span_bytes: slab_bytes,
        }],
        views: views_vec,
    };

    Ok(SemanticParentBinding {
        recovered_instance: None,
        source: source_arr,
        prefix: prefix_slots,
        ring_head: get_u64("ring_head")?,
        provenance_records: match md.get_item("provenance_records")? {
            Some(v) if !v.is_none() => v.extract::<u64>()?,
            _ => 0,
        },
        prefix_capacity: get_u64("prefix_capacity")?,
        feedback_capacity: get_u64("feedback_capacity")?,
        max_position: get_u64("max_position")?,
        pad_token: get_u64("pad_token")?,
        terminal_tokens,
        final_intent_payload_bytes: get_u64("final_intent_payload_bytes")?,
        nonterminal_intent,
        replay_append,
        intent_effect,
        intent_entry_capacity: get_u64("intent_entry_capacity")?,
        intent_payload_capacity_bytes: usize::try_from(get_u64("intent_payload_capacity_bytes")?)
            .map_err(|_| {
            invalid("intent_payload_capacity_bytes overflow")
        })?,
        acknowledgement_payload_capacity_bytes: usize::try_from(get_u64(
            "acknowledgement_payload_capacity_bytes",
        )?)
        .map_err(|_| invalid("acknowledgement_payload_capacity_bytes overflow"))?,
        model_generation: get_u64("model_generation")?,
        model_numerical_mode,
        model_contract_layout,
        policy_generation: get_u64("policy_generation")?,
        neural_generation: get_u64("neural_generation")?,
        cache_generation: get_u64("cache_generation")?,
        authority_generation,
        training_cursor: get_u64("training_cursor")?,
        training_rng,
        fuel: get_u64("fuel")?,
        rng,
        topology_identity: topo_id,
        table_identity: table_id,
        role_counts,
        active_layouts,
        tensors,
        model_memory,
        records: state_records,
    })
}

fn parse_priority_levels_py(obj: &Bound<'_, PyAny>) -> PyResult<Vec<SemanticTaskPriorityLevel>> {
    let mut levels = Vec::new();
    for lvl in obj.try_iter()? {
        let lvl = lvl?;
        let mut goals = Vec::new();
        for g in lvl.try_iter()? {
            let g = g?;
            let (query, truth, weight): (u32, u8, u32) = g.extract()?;
            if truth > 3 {
                return Err(invalid("priority goal truth must be 0..=3"));
            }
            goals.push(SemanticTaskPriorityGoal {
                query,
                target_truth: truth,
                weight,
            });
        }
        levels.push(SemanticTaskPriorityLevel { goals });
    }
    Ok(levels)
}

fn parse_direct_training_rows(obj: &Bound<'_, PyAny>) -> PyResult<Vec<SemanticTrainingViewRow>> {
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let item = item?;
        let d = item.cast::<PyDict>()?;
        let basis_str: String = d
            .get_item("basis")?
            .ok_or_else(|| invalid("training row missing basis"))?
            .extract()?;
        let basis = match basis_str.as_str() {
            "episode" => SemanticTrainingViewBasis::Episode,
            "corpus-language-anchor" => SemanticTrainingViewBasis::CorpusLanguageAnchor,
            "corpus-symbolic-anchor" => SemanticTrainingViewBasis::CorpusSymbolicAnchor,
            _ => return Err(invalid(&format!("invalid training basis {basis_str:?}"))),
        };
        let identity = identity_from_py(
            &d.get_item("identity")?
                .ok_or_else(|| invalid("training row missing identity"))?,
        )?;
        let bytes_identity = identity_from_py(
            &d.get_item("bytes_identity")?
                .ok_or_else(|| invalid("training row missing bytes_identity"))?,
        )?;
        let content_identity = identity_from_py(
            &d.get_item("content_identity")?
                .ok_or_else(|| invalid("training row missing content_identity"))?,
        )?;
        let data_manifest = identity_from_py(
            &d.get_item("data_manifest")?
                .ok_or_else(|| invalid("training row missing data_manifest"))?,
        )?;
        let mask_policy = identity_from_py(
            &d.get_item("mask_policy")?
                .ok_or_else(|| invalid("training row missing mask_policy"))?,
        )?;
        let training_seed: String = d
            .get_item("training_seed")?
            .ok_or_else(|| invalid("training row missing training_seed"))?
            .extract()?;
        let mw_str: String = d
            .get_item("mask_weighting")?
            .ok_or_else(|| invalid("training row missing mask_weighting"))?
            .extract()?;
        let mask_weighting = SemanticMaskWeightingLaw::from_wire_name(&mw_str).map_err(invalid)?;
        let cc_str: String = d
            .get_item("clean_conditioning")?
            .ok_or_else(|| invalid("training row missing clean_conditioning"))?
            .extract()?;
        let clean_conditioning =
            SemanticCleanConditioningLaw::from_wire_name(&cc_str).map_err(invalid)?;
        let bytes: Vec<u8> = d
            .get_item("bytes")?
            .ok_or_else(|| invalid("training row missing bytes"))?
            .extract()?;
        let task_content = if let Some(tc) = d.get_item("task_content")? {
            if tc.is_none() {
                None
            } else {
                let td = tc.cast::<PyDict>()?;
                Some(SemanticTaskContentIdentity {
                    query: identity_from_py(
                        &td.get_item("query")?
                            .ok_or_else(|| invalid("missing query"))?,
                    )?,
                    theory_program: identity_from_py(
                        &td.get_item("theory_program")?
                            .ok_or_else(|| invalid("missing theory_program"))?,
                    )?,
                    result: identity_from_py(
                        &td.get_item("result")?
                            .ok_or_else(|| invalid("missing result"))?,
                    )?,
                })
            }
        } else {
            None
        };
        let origin = if let Some(orig) = d.get_item("origin")? {
            if orig.is_none() {
                None
            } else {
                let od = orig.cast::<PyDict>()?;
                let kind_str: String = od
                    .get_item("transition")?
                    .ok_or_else(|| invalid("missing origin transition"))?
                    .extract()?;
                let parse_pub =
                    |obj: &Bound<'_, PyAny>| -> PyResult<xlog_cuda::SemanticPublishedIdentity> {
                        let pd = obj.cast::<PyDict>()?;
                        Ok(xlog_cuda::SemanticPublishedIdentity {
                            instance: identity_from_py(
                                &pd.get_item("instance")?
                                    .ok_or_else(|| invalid("missing instance"))?,
                            )?,
                            word: pd
                                .get_item("word")?
                                .ok_or_else(|| invalid("missing word"))?
                                .extract()?,
                            logical_digest: identity_from_py(
                                &pd.get_item("logical_digest")?
                                    .ok_or_else(|| invalid("missing logical_digest"))?,
                            )?,
                        })
                    };
                Some(SemanticTrainingViewOrigin {
                    transition: parse_kind(&kind_str)?,
                    predecessor: parse_pub(
                        &od.get_item("predecessor")?
                            .ok_or_else(|| invalid("missing predecessor"))?,
                    )?,
                    successor: parse_pub(
                        &od.get_item("successor")?
                            .ok_or_else(|| invalid("missing successor"))?,
                    )?,
                    invocation: SemanticRngBinding {
                        model_generation: od
                            .get_item("model_generation")?
                            .ok_or_else(|| invalid("missing model_generation"))?
                            .extract()?,
                        family_id: od
                            .get_item("family_id")?
                            .ok_or_else(|| invalid("missing family_id"))?
                            .extract()?,
                        stream_serial: od
                            .get_item("stream_serial")?
                            .ok_or_else(|| invalid("missing stream_serial"))?
                            .extract()?,
                        proposal: od
                            .get_item("proposal")?
                            .ok_or_else(|| invalid("missing proposal"))?
                            .extract()?,
                    },
                    model_geometry_digest: identity_from_py(
                        &od.get_item("model_geometry_digest")?
                            .ok_or_else(|| invalid("missing model_geometry_digest"))?,
                    )?,
                })
            }
        } else {
            None
        };
        out.push(SemanticTrainingViewRow::new_direct(
            basis,
            identity,
            bytes_identity,
            content_identity,
            data_manifest,
            mask_policy,
            training_seed,
            mask_weighting,
            clean_conditioning,
            task_content,
            origin,
            bytes,
        ));
    }
    Ok(out)
}

#[pyclass(name = "DirectSemanticSession")]
pub(crate) struct PyDirectSemanticSession {
    inner: Mutex<Option<DirectSemanticSession>>,
    task_epoch: AtomicU64,
}

impl PyDirectSemanticSession {
    fn lock_inner(&self) -> PyResult<MutexGuard<'_, Option<DirectSemanticSession>>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("DirectSemanticSession mutex poisoned"))
    }

    fn with_session<F, R>(&self, f: F) -> PyResult<R>
    where
        F: FnOnce(&mut DirectSemanticSession) -> PyResult<R>,
    {
        let mut guard = self.lock_inner()?;
        let session = guard
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("DirectSemanticSession is closed"))?;
        f(session)
    }
}

#[pymethods]
impl PyDirectSemanticSession {
    #[new]
    #[pyo3(signature = (
        *,
        device = 0,
        memory_bytes = 44 * 1024 * 1024 * 1024,
        capacities = (16, 256, 512, 512),
        admission_limits = (256, 4096, 4096, 65536),
        predicates,
        records,
        supports,
        program_image = None,
        context_source = None,
        share_provider_from = None,
        frozen_context_from = None,
        frozen_member_index = None,
    ))]
    #[expect(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        device: usize,
        memory_bytes: u64,
        capacities: (u32, u32, u32, u32),
        admission_limits: (u32, u32, u32, usize),
        predicates: Vec<PredicateInput>,
        records: Vec<RecordInput>,
        supports: Vec<SupportInput>,
        program_image: Option<&Bound<'_, PyAny>>,
        context_source: Option<&Bound<'_, PyAny>>,
        share_provider_from: Option<&PyDirectSemanticSession>,
        frozen_context_from: Option<&PyDirectSemanticSession>,
        frozen_member_index: Option<usize>,
    ) -> PyResult<Self> {
        let admission_records = parse_admission(py, predicates, records, supports)?;
        let caps = SemanticHypergraphCapacities::try_new(
            capacities.0,
            capacities.1,
            capacities.2,
            capacities.3,
        )
        .map_err(xlog_err)?;
        let limits = SemanticAdmissionLimits {
            max_records: admission_limits.0,
            max_terms: admission_limits.1,
            max_references: admission_limits.2,
            max_utf8_bytes: admission_limits.3,
        };
        let _ = program_image;
        let ctx_data = context_source.map(world::context_source).transpose()?;
        let native_ctx = ctx_data.as_ref().map(|c| c.native_context()).transpose()?;
        let prog_admission = ctx_data
            .as_ref()
            .and_then(|c| c.owner.declaration.programs.get(c.index as usize))
            .map(Arc::clone);

        if frozen_context_from.is_none() && frozen_member_index.is_some() {
            return Err(invalid("frozen_member_index requires frozen_context_from"));
        }
        let resolve_frozen = |base: Option<xlog_cuda::SemanticFrozenModelContext>| -> PyResult<_> {
            let ctx = base.ok_or_else(|| {
                invalid("frozen_context_from session has no frozen model context")
            })?;
            match frozen_member_index {
                Some(member) => ctx.for_member(member).map_err(xlog_err),
                None => Ok(ctx),
            }
        };
        let session = match (share_provider_from, frozen_context_from) {
            (Some(owner), Some(frozen_owner)) if std::ptr::eq(owner, frozen_owner) => owner
                .with_session(|owner_s| {
                    let frozen_ctx =
                        resolve_frozen(owner_s.frozen_model_context().map_err(xlog_err)?)?;
                    DirectSemanticSession::open_fresh_sharing(
                        owner_s,
                        caps,
                        admission_records,
                        limits,
                        prog_admission.as_deref(),
                        Some(&frozen_ctx),
                        native_ctx.as_ref(),
                    )
                    .map_err(xlog_err)
                })?,
            (Some(owner), frozen_opt) => {
                let frozen_ctx = match frozen_opt {
                    Some(frozen_owner) => {
                        Some(resolve_frozen(frozen_owner.with_session(|s| {
                            s.frozen_model_context().map_err(xlog_err)
                        })?)?)
                    }
                    None => None,
                };
                owner.with_session(|owner_s| {
                    DirectSemanticSession::open_fresh_sharing(
                        owner_s,
                        caps,
                        admission_records,
                        limits,
                        prog_admission.as_deref(),
                        frozen_ctx.as_ref(),
                        native_ctx.as_ref(),
                    )
                    .map_err(xlog_err)
                })?
            }
            (None, frozen_opt) => {
                let frozen_ctx = match frozen_opt {
                    Some(frozen_owner) => {
                        Some(resolve_frozen(frozen_owner.with_session(|s| {
                            s.frozen_model_context().map_err(xlog_err)
                        })?)?)
                    }
                    None => None,
                };
                DirectSemanticSession::open_fresh(
                    device,
                    memory_bytes,
                    caps,
                    admission_records,
                    limits,
                    prog_admission.as_deref(),
                    frozen_ctx.as_ref(),
                    native_ctx.as_ref(),
                )
                .map_err(xlog_err)?
            }
        };
        Ok(Self {
            inner: Mutex::new(Some(session)),
            task_epoch: AtomicU64::new(0),
        })
    }

    fn close(&self) -> PyResult<()> {
        let mut guard = self.lock_inner()?;
        if let Some(session) = guard.take() {
            let _ = session.stream().synchronize();
        }
        Ok(())
    }

    fn stream_ptr(&self) -> PyResult<u64> {
        self.with_session(|s| Ok(s.stream_ptr()))
    }

    fn device_ordinal(&self) -> PyResult<usize> {
        self.with_session(|s| Ok(s.device_ordinal()))
    }

    fn slab_bytes(&self) -> PyResult<usize> {
        self.with_session(|s| Ok(s.slab_bytes()))
    }

    fn active_slab_index(&self) -> PyResult<usize> {
        self.with_session(|s| Ok(s.active_slab_index()))
    }

    fn candidate_slab_index(&self) -> PyResult<Option<usize>> {
        self.with_session(|s| Ok(s.candidate_slab_index()))
    }

    fn ensure_candidate_slab(&self) -> PyResult<usize> {
        self.with_session(|s| s.ensure_candidate_slab().map_err(xlog_err))
    }

    fn slab_dlpack(&self, py: Python<'_>, slab_index: usize) -> PyResult<Py<PyAny>> {
        self.with_session(|s| {
            let t = s.export_slab_dlpack(slab_index).map_err(xlog_err)?;
            crate::dlpack_capsule_from_tensor(py, t)
        })
    }

    fn policy_layout(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        self.with_session(|s| {
            let layout = s.policy_layout().map_err(xlog_err)?;
            let d = PyDict::new(py);
            d.set_item("parameter_cells", layout.parameter_cells)?;
            d.set_item("z", (layout.z.start, layout.z.end))?;
            d.set_item(
                "recurrence",
                (layout.recurrence.start, layout.recurrence.end),
            )?;
            d.set_item("positions", (layout.positions.start, layout.positions.end))?;
            let fields = PyList::empty(py);
            for f in &layout.fields {
                let fd = PyDict::new(py);
                fd.set_item("cardinality", f.cardinality)?;
                fd.set_item("null_category", f.null_category)?;
                fd.set_item("embeddings", (f.embeddings.start, f.embeddings.end))?;
                fd.set_item("biases", (f.biases.start, f.biases.end))?;
                fields.append(fd)?;
            }
            d.set_item("fields", fields)?;
            Ok(d.unbind())
        })
    }

    fn policy_layout_tuple(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        self.with_session(|s| {
            let layout = s.policy_layout().map_err(xlog_err)?;
            let binding = s.model_catalogue_binding();
            policy_layout_object(py, &layout, binding)
        })
    }

    fn feedback_schema_tuple(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        self.with_session(|s| {
            let schema = s.feedback_schema().map_err(xlog_err)?;
            feedback_schema_object(py, &schema)
        })
    }

    fn policy_support_layout_tuple(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        self.with_session(|s| {
            let binding = s.binding();
            let (spans, cells) = s.policy_support_layout().map_err(xlog_err)?;
            policy_support_layout_object(py, binding, spans.into_iter(), cells)
        })
    }

    fn feedback_schema(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        self.with_session(|s| {
            let schema = s.feedback_schema().map_err(xlog_err)?;
            let d = PyDict::new(py);
            d.set_item("identity", PyBytes::new(py, &schema.identity))?;
            d.set_item("statement_bytes", schema.statement_bytes)?;
            d.set_item("feature_width", schema.feature_width)?;
            Ok(d.unbind())
        })
    }

    fn task_content(&self, py: Python<'_>) -> PyResult<TaskContentRead> {
        let obs = self.with_session(|s| s.task_content().map_err(xlog_err))?;
        task_content_read(py, obs)
    }

    fn structural_cost_descriptor(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let desc = self.with_session(|s| s.structural_cost_descriptor().map_err(xlog_err))?;
        Ok((PyBytes::new(py, desc.unit.as_bytes()), desc.cap)
            .into_pyobject(py)?
            .unbind())
    }

    fn published_state(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        self.with_session(|s| {
            let st = s.published_state().map_err(xlog_err)?;
            published_state_to_py(py, &st)
        })
    }

    #[pyo3(signature = (mode, seed = 0, counterfactual_features = None, counterfactual_validity = None))]
    fn set_feedback_intervention(
        &self,
        mode: &str,
        seed: u64,
        counterfactual_features: Option<Vec<f32>>,
        counterfactual_validity: Option<Vec<u8>>,
    ) -> PyResult<()> {
        let intervention =
            match mode {
                "real" => DirectFeedbackIntervention::Real,
                "detached_zero" => DirectFeedbackIntervention::DetachedZero,
                "shuffled" => DirectFeedbackIntervention::Shuffled { seed },
                "counterfactual" => DirectFeedbackIntervention::Counterfactual {
                    features: counterfactual_features
                        .ok_or_else(|| invalid("counterfactual mode requires features"))?,
                    validity: counterfactual_validity
                        .ok_or_else(|| invalid("counterfactual mode requires validity"))?,
                },
                _ => return Err(invalid(
                    "feedback intervention mode must be real|detached_zero|shuffled|counterfactual",
                )),
            };
        self.with_session(|s| s.set_feedback_intervention(intervention).map_err(xlog_err))
    }

    #[pyo3(signature = (
        *,
        statements,
        supports,
        source,
        queries,
        scoring,
        truth_masks,
        actor_eligible,
        task_ground,
        priority_levels,
        semantic_context,
        training_domain = None,
        initial_program_source = None,
        rule_library = None,
        evaluation_intervention = None,
    ))]
    #[expect(clippy::too_many_arguments)]
    fn observe_cold_task_content(
        &self,
        py: Python<'_>,
        statements: &Bound<'_, PyAny>,
        supports: &Bound<'_, PyAny>,
        source: &Bound<'_, PyAny>,
        queries: &Bound<'_, PyAny>,
        scoring: &Bound<'_, PyAny>,
        truth_masks: &Bound<'_, PyAny>,
        actor_eligible: &Bound<'_, PyAny>,
        task_ground: &Bound<'_, PyAny>,
        priority_levels: &Bound<'_, PyAny>,
        semantic_context: &Bound<'_, PyAny>,
        training_domain: Option<&Bound<'_, PyAny>>,
        initial_program_source: Option<String>,
        rule_library: Option<&Bound<'_, PyAny>>,
        evaluation_intervention: Option<String>,
    ) -> PyResult<TaskContentRead> {
        let mut budget = 64 * 1024 * 1024;
        let values = read_task_evaluation_values(
            statements,
            supports,
            source,
            queries,
            scoring,
            truth_masks,
            actor_eligible,
            task_ground,
            &mut budget,
        )?;
        let priorities = parse_priority_levels_py(priority_levels)?;
        let td = match training_domain {
            Some(v) if !v.is_none() => ColdValue::read(v, &mut budget, 0)?,
            _ => ColdValue::None,
        };
        let ctx_data = world::context_source(semantic_context)?;
        let native_ctx = ctx_data.native_context()?;
        let editable_owner = ctx_data
            .owner
            .declaration
            .programs
            .get(ctx_data.index as usize)
            .map(|prog| cold_task::EditableProgramOwner::from_program(Arc::clone(prog)));
        let effective_initial = ctx_data
            .owner
            .declaration
            .initial_sources
            .get(ctx_data.index as usize)
            .map(String::as_str)
            .or(initial_program_source.as_deref());
        let content =
            task_evaluation_spec(&values, priorities, editable_owner, &td, effective_initial)?;
        let mut spec = content.bind(native_ctx);
        spec.evaluation_intervention =
            parse_evaluation_intervention(evaluation_intervention.as_deref())?;
        let native_rule_lib =
            super::evaluation_rule_library::compile_direct_rule_library(rule_library, &ctx_data)?;
        let obs = self.with_session(|s| {
            s.observe_cold_task_content(&spec, native_rule_lib)
                .map_err(xlog_err)
        })?;
        task_content_read(py, obs)
    }

    #[pyo3(signature = (head_pred, head_vars, body0_pred, body0_vars, body1_pred, body1_vars, block_ordinal = 0))]
    #[expect(clippy::too_many_arguments)]
    fn encode_rule_insertion(
        &self,
        head_pred: u32,
        head_vars: Vec<u32>,
        body0_pred: u32,
        body0_vars: Vec<u32>,
        body1_pred: u32,
        body1_vars: Vec<u32>,
        block_ordinal: u32,
    ) -> PyResult<Vec<u64>> {
        let choices = self.with_session(|s| {
            s.encode_rule_insertion(
                head_pred,
                &head_vars,
                body0_pred,
                &body0_vars,
                body1_pred,
                &body1_vars,
                block_ordinal,
            )
            .map_err(xlog_err)
        })?;
        Ok(choices.to_vec())
    }

    #[staticmethod]
    fn freeze_model_contexts(
        py: Python<'_>,
        sessions: Vec<Py<PyDirectSemanticSession>>,
    ) -> PyResult<(u64, Py<PyBytes>, String)> {
        if sessions.len() < 2 {
            return Err(invalid(
                "freeze_model_contexts requires at least [source, target] sessions",
            ));
        }
        let borrowed: Vec<PyRef<'_, PyDirectSemanticSession>> =
            sessions.iter().map(|s| s.borrow(py)).collect();
        let mut guards = Vec::with_capacity(borrowed.len());
        for b in &borrowed {
            guards.push(b.lock_inner()?);
        }
        let mut refs: Vec<&mut DirectSemanticSession> = Vec::with_capacity(guards.len());
        for g in &mut guards {
            let s = g
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("DirectSemanticSession is closed"))?;
            refs.push(s);
        }
        let binding = DirectSemanticSession::freeze_model_contexts(&mut refs).map_err(xlog_err)?;
        Ok((
            binding.generation,
            PyBytes::new(py, binding.digest.as_bytes()).unbind(),
            id_hex(binding.digest),
        ))
    }

    #[pyo3(signature = (
        *,
        statements,
        supports,
        source,
        queries,
        scoring,
        truth_masks,
        actor_eligible,
        task_ground,
        priority_levels,
        semantic_context,
        training_domain = None,
        initial_program_source = None,
        rule_library = None,
        evaluation_intervention = None,
    ))]
    #[expect(clippy::too_many_arguments)]
    fn bind_task(
        &self,
        py: Python<'_>,
        statements: &Bound<'_, PyAny>,
        supports: &Bound<'_, PyAny>,
        source: &Bound<'_, PyAny>,
        queries: &Bound<'_, PyAny>,
        scoring: &Bound<'_, PyAny>,
        truth_masks: &Bound<'_, PyAny>,
        actor_eligible: &Bound<'_, PyAny>,
        task_ground: &Bound<'_, PyAny>,
        priority_levels: &Bound<'_, PyAny>,
        semantic_context: &Bound<'_, PyAny>,
        training_domain: Option<&Bound<'_, PyAny>>,
        initial_program_source: Option<String>,
        rule_library: Option<&Bound<'_, PyAny>>,
        evaluation_intervention: Option<String>,
    ) -> PyResult<Py<PyBytes>> {
        let mut budget = 64 * 1024 * 1024;
        let values = read_task_evaluation_values(
            statements,
            supports,
            source,
            queries,
            scoring,
            truth_masks,
            actor_eligible,
            task_ground,
            &mut budget,
        )?;
        let priorities = parse_priority_levels_py(priority_levels)?;
        let td = match training_domain {
            Some(v) if !v.is_none() => ColdValue::read(v, &mut budget, 0)?,
            _ => ColdValue::None,
        };
        let ctx_data = world::context_source(semantic_context)?;
        let native_ctx = ctx_data.native_context()?;
        let editable_owner = ctx_data
            .owner
            .declaration
            .programs
            .get(ctx_data.index as usize)
            .map(|prog| cold_task::EditableProgramOwner::from_program(Arc::clone(prog)));
        let effective_initial = ctx_data
            .owner
            .declaration
            .initial_sources
            .get(ctx_data.index as usize)
            .map(String::as_str)
            .or(initial_program_source.as_deref());
        let content =
            task_evaluation_spec(&values, priorities, editable_owner, &td, effective_initial)?;
        let mut spec = content.bind(native_ctx);
        spec.evaluation_intervention =
            parse_evaluation_intervention(evaluation_intervention.as_deref())?;
        let native_rule_lib =
            super::evaluation_rule_library::compile_direct_rule_library(rule_library, &ctx_data)?;
        let (id, epoch) = self.with_session(|s| {
            let id = s.bind_task(spec, native_rule_lib).map_err(xlog_err)?;
            Ok((id, s.task_epoch()))
        })?;
        self.task_epoch.store(epoch, Ordering::Release);
        Ok(PyBytes::new(py, id.as_bytes()).unbind())
    }

    #[pyo3(signature = (*, rows, objective = None, canary_source_session = None, replay_capacity = None))]
    fn bind_training_arena(
        &self,
        rows: &Bound<'_, PyAny>,
        objective: Option<&Bound<'_, PyAny>>,
        canary_source_session: Option<&PyDirectSemanticSession>,
        replay_capacity: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let parsed_rows = parse_direct_training_rows(rows)?;
        let mut budget = 16 * 1024 * 1024;
        let parsed_obj = match objective {
            Some(v) if !v.is_none() => {
                let cv = ColdValue::read(v, &mut budget, 0)?;
                read_training_objective(&cv)?
            }
            _ => None,
        };
        let parsed_rc = match replay_capacity {
            Some(v) if !v.is_none() => {
                let cv = ColdValue::read(v, &mut budget, 0)?;
                read_replay_capacity(&cv)?
            }
            _ => None,
        };
        let canary_src = if let Some(other) = canary_source_session {
            other.with_session(|s| s.training_canary_source().map_err(xlog_err))?
        } else {
            self.with_session(|s| s.training_canary_source().map_err(xlog_err))?
        };
        self.with_session(|s| {
            s.bind_training_arena(parsed_rows, parsed_obj, canary_src, parsed_rc)
                .map_err(xlog_err)
        })
    }

    #[pyo3(signature = (*, rows, objective))]
    fn materialize_training_arena(
        &self,
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        objective: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyDict>> {
        let parsed_rows = parse_direct_training_rows(rows)?;
        let mut budget = 16 * 1024 * 1024;
        let cv = ColdValue::read(objective, &mut budget, 0)?;
        let parsed_obj = read_training_objective(&cv)?.ok_or_else(|| {
            PyValueError::new_err("materialize_training_arena requires a non-null objective")
        })?;
        let state = self.with_session(|s| {
            s.materialize_training_arena(parsed_rows, parsed_obj)
                .map_err(xlog_err)
        })?;
        published_state_to_py(py, &state)
    }

    #[pyo3(signature = (
        *,
        metadata,
        source,
        prefix,
        records,
        non_model_tensors,
        model_slab,
        slab_bytes,
        model_views,
        allocate_candidate_slab = true,
    ))]
    #[expect(clippy::too_many_arguments)]
    fn bind_parent_slab(
        &self,
        py: Python<'_>,
        metadata: &Bound<'_, PyAny>,
        source: &Bound<'_, PyAny>,
        prefix: &Bound<'_, PyAny>,
        records: &Bound<'_, PyAny>,
        non_model_tensors: &Bound<'_, PyAny>,
        model_slab: &Bound<'_, PyAny>,
        slab_bytes: u64,
        model_views: &Bound<'_, PyAny>,
        allocate_candidate_slab: bool,
    ) -> PyResult<Py<PyDict>> {
        let stream = self.with_session(|s| Ok(s.stream_ptr() as i64))?;
        let epoch = self.task_epoch.load(Ordering::Acquire);
        let parent = parse_direct_parent(
            metadata,
            source,
            prefix,
            records,
            non_model_tensors,
            Some(model_slab),
            slab_bytes,
            model_views,
            epoch,
            stream,
        )?;
        self.with_session(|s| {
            let st = s
                .bind_parent_slab(parent, allocate_candidate_slab)
                .map_err(xlog_err)?;
            published_state_to_py(py, &st)
        })
    }

    #[pyo3(signature = (
        target,
        *,
        metadata,
        source,
        prefix,
        records,
        non_model_tensors,
        model_views,
        allocate_candidate_slab = true,
    ))]
    #[expect(clippy::too_many_arguments)]
    fn handoff_model_context(
        &self,
        py: Python<'_>,
        target: &PyDirectSemanticSession,
        metadata: &Bound<'_, PyAny>,
        source: &Bound<'_, PyAny>,
        prefix: &Bound<'_, PyAny>,
        records: &Bound<'_, PyAny>,
        non_model_tensors: &Bound<'_, PyAny>,
        model_views: &Bound<'_, PyAny>,
        allocate_candidate_slab: bool,
    ) -> PyResult<Py<PyDict>> {
        let (slab_bytes, slab_cap) = self.with_session(|s| {
            let sb = s.slab_bytes() as u64;
            let cap = crate::dlpack_capsule_from_tensor(
                py,
                s.export_slab_dlpack(s.active_slab_index())
                    .map_err(xlog_err)?,
            )?;
            Ok((sb, cap))
        })?;
        let target_stream = target.with_session(|s| Ok(s.stream_ptr() as i64))?;
        let target_epoch = target.task_epoch.load(Ordering::Acquire);
        let target_parent = parse_direct_parent(
            metadata,
            source,
            prefix,
            records,
            non_model_tensors,
            Some(slab_cap.bind(py)),
            slab_bytes,
            model_views,
            target_epoch,
            target_stream,
        )?;
        let src_guard = self.lock_inner()?;
        let src = src_guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("source session closed"))?;
        let mut dst_guard = target.lock_inner()?;
        let dst = dst_guard
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("target session closed"))?;
        let st = src
            .handoff_model_context(dst, target_parent, allocate_candidate_slab)
            .map_err(xlog_err)?;
        published_state_to_py(py, &st)
    }

    /// Capture a multi-step resident CUDA graph (`ConditionalCudaGraphSequenceBuilder`).
    /// Invokes `step_callback(step_idx, bank, bank_inputs)` while the CUDA stream is actively capturing.
    #[pyo3(signature = (step_kinds, step_callback, authority_decisions = None, forward_stream_spec = None, phased_update = false))]
    fn capture_segment(
        &self,
        py: Python<'_>,
        step_kinds: Vec<String>,
        step_callback: Bound<'_, PyAny>,
        authority_decisions: Option<Vec<u8>>,
        forward_stream_spec: Option<(u64, u64, u64)>,
        phased_update: bool,
    ) -> PyResult<u64> {
        let kinds: Vec<SemanticTransitionKind> = step_kinds
            .iter()
            .map(|k| parse_kind(k))
            .collect::<PyResult<_>>()?;
        let stream = self.with_session(|s| Ok(Arc::clone(s.stream())))?;
        let (_seg_id, mut builder) = self.with_session(|s| {
            s.begin_capture_segment(&kinds, authority_decisions.as_deref(), forward_stream_spec)
                .map_err(xlog_err)
        })?;
        let required_initial_bank = self.with_session(|s| Ok(s.active_capture_initial_bank()))?;

        let capture_res: PyResult<()> = (|| {
            for step_idx in 0..kinds.len() {
                // 1. Admission IF
                let err_cell = std::cell::RefCell::new(None);
                let res = builder.add_conditional_if(
                    &stream,
                    |handle| -> PyResult<()> {
                        let r = self.with_session(|s| {
                            s.record_step_admission(step_idx, handle).map_err(xlog_err)
                        });
                        if let Err(e) = &r {
                            *err_cell.borrow_mut() = Some(e.clone_ref(py));
                        }
                        r
                    },
                    |body| {
                        body.capture_on_stream(&stream, || -> PyResult<()> {
                            let r = self
                                .with_session(|s| s.record_step_inputs(step_idx).map_err(xlog_err));
                            if let Err(e) = &r {
                                *err_cell.borrow_mut() = Some(e.clone_ref(py));
                            }
                            r
                        })
                    },
                );
                if let Err(ge) = res {
                    return Err(err_cell.into_inner().unwrap_or_else(|| xlog_err(ge)));
                }

                // 2. Bank 0 and Bank 1 requested transition branches
                for bank in 0..2 {
                    let skip_dead_branch =
                        step_idx == 0 && required_initial_bank.is_some_and(|b| b != bank);
                    if phased_update
                        && matches!(
                            kinds[step_idx],
                            SemanticTransitionKind::Update | SemanticTransitionKind::Control
                        )
                        && !skip_dead_branch
                    {
                        // Phased Update: split into sequential conditional IF bodies (each <=28K nodes)
                        // within the SAME single resident CUDA graph, all gated by the same bank gate.
                        let views = self.with_session(|s| {
                            s.step_bank_input_views(step_idx, bank).map_err(xlog_err)
                        })?;
                        let py_views = step_input_views_to_py(py, views)?;
                        let phase_obj = step_callback.call1((step_idx, bank, py_views))?;
                        let phase_fns: Vec<Bound<'_, PyAny>> =
                            phase_obj.try_iter()?.collect::<PyResult<Vec<_>>>()?;
                        if phase_fns.is_empty() {
                            return Err(invalid(
                                "phased Update callback returned empty phase list",
                            ));
                        }
                        let total_phases = phase_fns.len();
                        for (p_idx, phase_fn) in phase_fns.into_iter().enumerate() {
                            let is_last = p_idx + 1 == total_phases;
                            let b_err = std::cell::RefCell::new(None);
                            let b_res = builder.add_conditional_if(
                                &stream,
                                |handle| -> PyResult<()> {
                                    let r = self.with_session(|s| {
                                        s.record_step_bank_gate(step_idx, bank, handle)
                                            .map_err(xlog_err)
                                    });
                                    if let Err(e) = &r {
                                        *b_err.borrow_mut() = Some(e.clone_ref(py));
                                    }
                                    r
                                },
                                |body| {
                                    body.capture_on_stream(&stream, || -> PyResult<()> {
                                        let r = (|| -> PyResult<()> {
                                            phase_fn.call0()?;
                                            if is_last {
                                                self.with_session(|s| {
                                                    s.record_step_transition(step_idx, bank)
                                                        .map_err(xlog_err)
                                                })?;
                                            }
                                            Ok(())
                                        })();
                                        if let Err(e) = &r {
                                            *b_err.borrow_mut() = Some(e.clone_ref(py));
                                        }
                                        r
                                    })
                                },
                            );
                            if let Err(ge) = b_res {
                                return Err(b_err.into_inner().unwrap_or_else(|| xlog_err(ge)));
                            }
                        }
                        continue;
                    }
                    let b_err = std::cell::RefCell::new(None);
                    let b_res = builder.add_conditional_if(
                        &stream,
                        |handle| -> PyResult<()> {
                            let r = self.with_session(|s| {
                                s.record_step_bank_gate(step_idx, bank, handle)
                                    .map_err(xlog_err)
                            });
                            if let Err(e) = &r {
                                *b_err.borrow_mut() = Some(e.clone_ref(py));
                            }
                            r
                        },
                        |body| {
                            body.capture_on_stream(&stream, || -> PyResult<()> {
                                if skip_dead_branch {
                                    return Ok(());
                                }
                                let r = (|| -> PyResult<()> {
                                    let views = self.with_session(|s| {
                                        s.step_bank_input_views(step_idx, bank).map_err(xlog_err)
                                    })?;
                                    let py_views = step_input_views_to_py(py, views)?;
                                    step_callback.call1((step_idx, bank, py_views))?;
                                    self.with_session(|s| {
                                        s.record_step_transition(step_idx, bank).map_err(xlog_err)
                                    })
                                })();
                                if let Err(e) = &r {
                                    *b_err.borrow_mut() = Some(e.clone_ref(py));
                                }
                                r
                            })
                        },
                    );
                    if let Err(ge) = b_res {
                        return Err(b_err.into_inner().unwrap_or_else(|| xlog_err(ge)));
                    }
                }

                // 3. Drain IF
                let d_err = std::cell::RefCell::new(None);
                let d_res = builder.add_conditional_if(
                    &stream,
                    |handle| -> PyResult<()> {
                        let r = self.with_session(|s| {
                            s.record_step_drain_gate(step_idx, handle).map_err(xlog_err)
                        });
                        if let Err(e) = &r {
                            *d_err.borrow_mut() = Some(e.clone_ref(py));
                        }
                        r
                    },
                    |body| {
                        body.capture_on_stream(&stream, || -> PyResult<()> {
                            let r = self
                                .with_session(|s| s.record_step_drain(step_idx).map_err(xlog_err));
                            if let Err(e) = &r {
                                *d_err.borrow_mut() = Some(e.clone_ref(py));
                            }
                            r
                        })
                    },
                );
                if let Err(ge) = d_res {
                    return Err(d_err.into_inner().unwrap_or_else(|| xlog_err(ge)));
                }

                // 4. Active Release IF
                let r_err = std::cell::RefCell::new(None);
                let r_res = builder.add_conditional_if(
                    &stream,
                    |handle| -> PyResult<()> {
                        let r = self.with_session(|s| {
                            s.record_step_active_gate(step_idx, handle)
                                .map_err(xlog_err)
                        });
                        if let Err(e) = &r {
                            *r_err.borrow_mut() = Some(e.clone_ref(py));
                        }
                        r
                    },
                    |body| {
                        body.capture_on_stream(&stream, || -> PyResult<()> {
                            let r = self.with_session(|s| {
                                s.record_step_release(step_idx).map_err(xlog_err)
                            });
                            if let Err(e) = &r {
                                *r_err.borrow_mut() = Some(e.clone_ref(py));
                            }
                            r
                        })
                    },
                );
                if let Err(ge) = r_res {
                    return Err(r_err.into_inner().unwrap_or_else(|| xlog_err(ge)));
                }
            }
            Ok(())
        })();

        if let Err(err) = capture_res {
            let _ = self.with_session(|s| {
                s.abort_capture_segment();
                Ok(())
            });
            return Err(err);
        }

        self.with_session(|s| s.finish_capture_segment(builder).map_err(xlog_err))
    }

    #[expect(clippy::too_many_arguments)]
    fn bind_step_policy(
        &self,
        step_idx: usize,
        bank: usize,
        text_logits: &Bound<'_, PyAny>,
        product_support: &Bound<'_, PyAny>,
        parameters: &Bound<'_, PyAny>,
        component_baselines: &Bound<'_, PyAny>,
        parameter_errors: &Bound<'_, PyAny>,
        baseline_errors: &Bound<'_, PyAny>,
        parameter_domains: &Bound<'_, PyAny>,
        text_domains: &Bound<'_, PyAny>,
        baseline_domains: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let stream = self.with_session(|s| Ok(s.stream_ptr() as i64))?;
        let inputs = DirectPolicyInputs {
            text_logits: crate::dlpack_from_py_for_stream(text_logits, stream)?,
            product_support: crate::dlpack_from_py_for_stream(product_support, stream)?,
            parameters: crate::dlpack_from_py_for_stream(parameters, stream)?,
            component_baselines: crate::dlpack_from_py_for_stream(component_baselines, stream)?,
            parameter_errors: crate::dlpack_from_py_for_stream(parameter_errors, stream)?,
            baseline_errors: crate::dlpack_from_py_for_stream(baseline_errors, stream)?,
            parameter_domains: crate::dlpack_from_py_for_stream(parameter_domains, stream)?,
            text_domains: crate::dlpack_from_py_for_stream(text_domains, stream)?,
            baseline_domains: crate::dlpack_from_py_for_stream(baseline_domains, stream)?,
        };
        self.with_session(|s| s.bind_step_policy(step_idx, bank, inputs).map_err(xlog_err))
    }

    #[expect(clippy::too_many_arguments)]
    fn prepare_step_continuation(
        &self,
        step_idx: usize,
        bank: usize,
        kind: &str,
        text_rows: &Bound<'_, PyAny>,
        text_count: &Bound<'_, PyAny>,
        text_selected: &Bound<'_, PyAny>,
        active_rows: &Bound<'_, PyAny>,
        active_row_count: &Bound<'_, PyAny>,
        numerical_admissibility: &Bound<'_, PyAny>,
        tensors: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let stream = self.with_session(|s| Ok(s.stream_ptr() as i64))?;
        let parsed_kind = parse_kind(kind)?;
        let mut tensor_list = Vec::new();
        for item in tensors.try_iter()? {
            let item = item?;
            let tup = item.cast::<PyTuple>()?;
            if tup.len() != 3 {
                return Err(invalid(
                    "continuation tensor entry must be (role, index, tensor)",
                ));
            }
            let role: u64 = tup.get_item(0)?.extract()?;
            let index: u64 = tup.get_item(1)?.extract()?;
            let dl = crate::dlpack_from_py_for_stream(&tup.get_item(2)?, stream)?;
            tensor_list.push((role, index, dl));
        }
        let inputs = DirectStepContinuationInput {
            kind: parsed_kind,
            text_rows: crate::dlpack_from_py_for_stream(text_rows, stream)?,
            text_count: crate::dlpack_from_py_for_stream(text_count, stream)?,
            text_selected: crate::dlpack_from_py_for_stream(text_selected, stream)?,
            active_rows: crate::dlpack_from_py_for_stream(active_rows, stream)?,
            active_row_count: crate::dlpack_from_py_for_stream(active_row_count, stream)?,
            numerical_admissibility: crate::dlpack_from_py_for_stream(
                numerical_admissibility,
                stream,
            )?,
            tensors: tensor_list,
        };
        self.with_session(|s| {
            s.prepare_step_continuation(step_idx, bank, inputs)
                .map_err(xlog_err)
        })
    }

    fn copy_model_bank_to_candidate(&self, step_idx: usize, bank: usize) -> PyResult<()> {
        self.with_session(|s| {
            s.copy_model_bank_to_candidate(step_idx, bank)
                .map_err(xlog_err)
        })
    }

    fn prepare_forward_stream(
        &self,
        step_idx: usize,
        bank: usize,
        role: usize,
        vocabulary: u64,
        scalar_type: u64,
        block_positions: u64,
    ) -> PyResult<()> {
        self.with_session(|s| {
            s.prepare_forward_stream(
                step_idx,
                bank,
                role,
                vocabulary,
                scalar_type,
                block_positions,
            )
            .map_err(xlog_err)
        })
    }

    #[pyo3(signature = (step_idx, bank, role, phase, row = 0, position_begin = 0, count = 0, logits = None))]
    #[expect(clippy::too_many_arguments)]
    fn record_forward_stream(
        &self,
        step_idx: usize,
        bank: usize,
        role: usize,
        phase: u8,
        row: u64,
        position_begin: u64,
        count: u64,
        logits: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let stream = self.with_session(|s| Ok(s.stream_ptr() as i64))?;
        let dl = logits
            .filter(|v| !v.is_none())
            .map(|v| crate::dlpack_from_py_for_stream(v, stream))
            .transpose()?;
        self.with_session(|s| {
            s.record_forward_stream(step_idx, bank, role, phase, row, position_begin, count, dl)
                .map_err(xlog_err)
        })
    }

    fn prepare_canary_stream(&self, step_idx: usize, bank: usize) -> PyResult<Vec<u64>> {
        self.with_session(|s| {
            let rows = s.prepare_canary_stream(step_idx, bank).map_err(xlog_err)?;
            Ok(rows.to_vec())
        })
    }

    #[pyo3(signature = (step_idx, bank, phase, canary_index = 0, position_begin = 0, count = 0, baseline_logits = None, candidate_logits = None))]
    #[expect(clippy::too_many_arguments)]
    fn record_canary_stream(
        &self,
        step_idx: usize,
        bank: usize,
        phase: u8,
        canary_index: u64,
        position_begin: u64,
        count: u64,
        baseline_logits: Option<&Bound<'_, PyAny>>,
        candidate_logits: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let stream = self.with_session(|s| Ok(s.stream_ptr() as i64))?;
        let b_dl = baseline_logits
            .filter(|v| !v.is_none())
            .map(|v| crate::dlpack_from_py_for_stream(v, stream))
            .transpose()?;
        let c_dl = candidate_logits
            .filter(|v| !v.is_none())
            .map(|v| crate::dlpack_from_py_for_stream(v, stream))
            .transpose()?;
        self.with_session(|s| {
            s.record_canary_stream(
                step_idx,
                bank,
                phase,
                canary_index,
                position_begin,
                count,
                b_dl,
                c_dl,
            )
            .map_err(xlog_err)
        })
    }

    #[pyo3(signature = (step_idx, bank, numerical_admissibility, accounted_external_bytes = 0))]
    fn evaluate_update_canaries(
        &self,
        step_idx: usize,
        bank: usize,
        numerical_admissibility: &Bound<'_, PyAny>,
        accounted_external_bytes: u64,
    ) -> PyResult<()> {
        let stream = self.with_session(|s| Ok(s.stream_ptr() as i64))?;
        let adm = crate::dlpack_from_py_for_stream(numerical_admissibility, stream)?;
        self.with_session(|s| {
            s.evaluate_update_canaries(step_idx, bank, adm, accounted_external_bytes)
                .map_err(xlog_err)
        })
    }

    fn reduce_group_critic(&self, step_idx: usize, count: u64) -> PyResult<()> {
        self.with_session(|s| s.reduce_group_critic(step_idx, count).map_err(xlog_err))
    }

    fn compute_policy_vjp(
        &self,
        py: Python<'_>,
        segment_id: u64,
        step_idx: usize,
        bank: usize,
        score_cotangents: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyDict>> {
        let stream = self.with_session(|s| Ok(s.stream_ptr() as i64))?;
        let cot = crate::dlpack_from_py_for_stream(score_cotangents, stream)?;
        let grads = self.with_session(|s| {
            s.compute_policy_vjp(segment_id, step_idx, bank, cot)
                .map_err(xlog_err)
        })?;
        let d = PyDict::new(py);
        d.set_item(
            "parameter_grads",
            crate::dlpack_capsule_from_tensor(py, grads.parameter_grads)?,
        )?;
        d.set_item(
            "text_logit_grads",
            crate::dlpack_capsule_from_tensor(py, grads.text_logit_grads)?,
        )?;
        d.set_item(
            "baseline_grads",
            crate::dlpack_capsule_from_tensor(py, grads.baseline_grads)?,
        )?;
        d.set_item(
            "recurrent_grads",
            crate::dlpack_capsule_from_tensor(py, grads.recurrent_grads)?,
        )?;
        d.set_item(
            "score_grads",
            crate::dlpack_capsule_from_tensor(py, grads.score_grads)?,
        )?;
        d.set_item(
            "status",
            crate::dlpack_capsule_from_tensor(py, grads.status)?,
        )?;
        Ok(d.unbind())
    }

    fn export_segment_proposal_diagnostics(
        &self,
        py: Python<'_>,
        segment_id: u64,
    ) -> PyResult<Vec<Py<PyDict>>> {
        let diags = self.with_session(|s| {
            s.export_segment_proposal_diagnostics(segment_id)
                .map_err(xlog_err)
        })?;
        diags.iter().map(|d| proposal_diag_to_py(py, d)).collect()
    }

    fn stage_standalone_policy_rows(&self, rows: &Bound<'_, PyAny>) -> PyResult<usize> {
        let mut parsed = Vec::new();
        for item in rows.try_iter()? {
            let item = item?;
            let d = item.cast::<PyDict>()?;
            let choices_vec: Vec<u64> = d
                .get_item("demonstrated_choices")?
                .ok_or_else(|| invalid("standalone row missing demonstrated_choices"))?
                .extract()?;
            let demonstrated_choices: [u64; 136] = choices_vec
                .try_into()
                .map_err(|_| invalid("demonstrated_choices must have 136 entries"))?;
            let product_support: Vec<u8> = d
                .get_item("product_support")?
                .ok_or_else(|| invalid("standalone row missing product_support"))?
                .extract()?;
            let task_ground_bytes: Vec<u8> = match d.get_item("task_ground_bytes")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => Vec::new(),
            };
            let world_source_bytes: Vec<u8> = match d.get_item("world_source_bytes")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => Vec::new(),
            };
            let world_state_bytes: Vec<u8> = match d.get_item("world_state_bytes")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => Vec::new(),
            };
            let text_rows_u64: Vec<u64> = d
                .get_item("text_rows_u64")?
                .ok_or_else(|| invalid("standalone row missing text_rows_u64"))?
                .extract()?;
            let text_count: u64 = d
                .get_item("text_count")?
                .ok_or_else(|| invalid("standalone row missing text_count"))?
                .extract()?;
            let text_selected: Vec<u8> = d
                .get_item("text_selected")?
                .ok_or_else(|| invalid("standalone row missing text_selected"))?
                .extract()?;
            parsed.push(DirectStandalonePolicyRow {
                demonstrated_choices,
                product_support,
                task_ground_bytes,
                world_source_bytes,
                world_state_bytes,
                text_rows_u64,
                text_count,
                text_selected,
            });
        }
        self.with_session(|s| s.stage_standalone_policy_rows(parsed).map_err(xlog_err))
    }

    fn release_standalone_policy_work(&self) -> PyResult<()> {
        self.with_session(|s| s.release_standalone_policy_work().map_err(xlog_err))
    }

    #[expect(clippy::too_many_arguments)]
    fn record_standalone_policy_backward(
        &self,
        row_idx: usize,
        text_logits: &Bound<'_, PyAny>,
        product_support: &Bound<'_, PyAny>,
        parameters: &Bound<'_, PyAny>,
        component_baselines: &Bound<'_, PyAny>,
        parameter_errors: &Bound<'_, PyAny>,
        baseline_errors: &Bound<'_, PyAny>,
        parameter_domains: &Bound<'_, PyAny>,
        text_domains: &Bound<'_, PyAny>,
        baseline_domains: &Bound<'_, PyAny>,
        score_cotangents: &Bound<'_, PyAny>,
        d_params_out: &Bound<'_, PyAny>,
        d_text_out: &Bound<'_, PyAny>,
        status_out: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let stream = self.with_session(|s| Ok(s.stream_ptr() as i64))?;
        let inputs = DirectPolicyInputs {
            text_logits: crate::dlpack_from_py_for_stream(text_logits, stream)?,
            product_support: crate::dlpack_from_py_for_stream(product_support, stream)?,
            parameters: crate::dlpack_from_py_for_stream(parameters, stream)?,
            component_baselines: crate::dlpack_from_py_for_stream(component_baselines, stream)?,
            parameter_errors: crate::dlpack_from_py_for_stream(parameter_errors, stream)?,
            baseline_errors: crate::dlpack_from_py_for_stream(baseline_errors, stream)?,
            parameter_domains: crate::dlpack_from_py_for_stream(parameter_domains, stream)?,
            text_domains: crate::dlpack_from_py_for_stream(text_domains, stream)?,
            baseline_domains: crate::dlpack_from_py_for_stream(baseline_domains, stream)?,
        };
        let cot = crate::dlpack_from_py_for_stream(score_cotangents, stream)?;
        let dp = crate::dlpack_from_py_for_stream(d_params_out, stream)?;
        let dt = crate::dlpack_from_py_for_stream(d_text_out, stream)?;
        let st = crate::dlpack_from_py_for_stream(status_out, stream)?;
        self.with_session(|s| {
            s.record_standalone_policy_backward(row_idx, inputs, cot, dp, dt, st)
                .map_err(xlog_err)
        })
    }

    fn observe_standalone_policy_rows(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        let outcomes =
            self.with_session(|s| s.observe_standalone_policy_rows().map_err(xlog_err))?;
        outcomes
            .iter()
            .map(|o| standalone_outcome_to_py(py, o))
            .collect()
    }

    /// Launch a captured CUDA graph bracketed by CUPTI 12.9 `ResourceObserver`
    /// and XLOG internal host-I/O counters! Returns both `host_io` and `cupti_interval`.
    #[pyo3(signature = (segment_id, authority_decisions = None, observe_resources = true, operation_ordinal = 0))]
    fn launch_segment(
        &self,
        py: Python<'_>,
        segment_id: u64,
        authority_decisions: Option<Vec<u8>>,
        observe_resources: bool,
        operation_ordinal: u64,
    ) -> PyResult<Py<PyDict>> {
        let observer = if observe_resources {
            let dev_id = self.with_session(|s| s.resource_device_identity().map_err(xlog_err))?;
            Some(learning_phase::ResourceObserver::capture_registered(
                py, dev_id,
            )?)
        } else {
            None
        };
        // Cold authority ingress and initial-bank verification run strictly before the CUPTI ZERO TRANSFER interval.
        self.with_session(|s| {
            s.verify_segment_initial_bank(segment_id)
                .map_err(xlog_err)?;
            s.upload_segment_authority(segment_id, authority_decisions.as_deref())
                .map_err(xlog_err)
        })?;
        if let Some(obs) = &observer {
            obs.begin(py, operation_ordinal)?;
        }
        let launch_res = self.with_session(|s| s.launch_segment(segment_id).map_err(xlog_err));
        let mut cupti_json: Option<String> = None;
        let mut obs_err: Option<PyErr> = None;
        if let Some(obs) = &observer {
            if let Err(e) = obs.finish(py) {
                obs_err = Some(e);
            } else if let Err(e) = obs.backing_peak(py) {
                obs_err = Some(e);
            } else {
                match obs.original_interval_projection() {
                    Ok(proj) => {
                        cupti_json = Some(
                            serde_json::to_string(&proj)
                                .map_err(|e| PyValueError::new_err(e.to_string()))?,
                        );
                    }
                    Err(e) => obs_err = Some(e),
                }
            }
            if let Err(e) = obs.release(py) {
                if obs_err.is_none() {
                    obs_err = Some(e);
                }
            }
        }
        let delta = launch_res?;
        if let Some(e) = obs_err {
            return Err(e);
        }
        let out = PyDict::new(py);
        let io = PyDict::new(py);
        io.set_item("htod_bytes", delta.htod_bytes)?;
        io.set_item("dtoh_bytes", delta.dtoh_bytes)?;
        io.set_item("htod_calls", delta.htod_calls)?;
        io.set_item("dtoh_calls", delta.dtoh_calls)?;
        io.set_item("observation_bytes", delta.observation_bytes)?;
        io.set_item("observation_calls", delta.observation_calls)?;
        out.set_item("host_io", io)?;
        if let Some(js) = cupti_json {
            let parsed = py.import("json")?.call_method1("loads", (js,))?;
            out.set_item("cupti_interval", parsed)?;
        } else {
            out.set_item("cupti_interval", py.None())?;
        }
        Ok(out.unbind())
    }

    fn observe_segment(&self, py: Python<'_>, segment_id: u64) -> PyResult<Py<PyList>> {
        let outcomes = self.with_session(|s| s.observe_segment(segment_id).map_err(xlog_err))?;
        let list = PyList::empty(py);
        for o in &outcomes {
            list.append(step_outcome_to_py(py, o)?)?;
        }
        Ok(list.unbind())
    }

    fn release_segment(&self, segment_id: u64) -> PyResult<()> {
        self.with_session(|s| s.release_segment(segment_id).map_err(xlog_err))
    }

    fn clear_retained_policies(&self) -> PyResult<()> {
        self.with_session(|s| {
            s.clear_retained_policies();
            Ok(())
        })
    }

    fn pending_output_intents(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
        let intents = self.with_session(|s| s.pending_output_intents().map_err(xlog_err))?;
        let list = PyList::empty(py);
        for intent in &intents {
            let d = PyDict::new(py);
            d.set_item(
                "stable_identity",
                PyBytes::new(py, intent.stable_identity.as_bytes()),
            )?;
            d.set_item("stable_identity_hex", id_hex(intent.stable_identity))?;
            d.set_item(
                "checkpoint_lineage",
                PyBytes::new(py, intent.checkpoint_lineage.as_bytes()),
            )?;
            d.set_item(
                "base_logical",
                PyBytes::new(py, intent.base_logical.as_bytes()),
            )?;
            d.set_item(
                "effective_delta",
                PyBytes::new(py, intent.effective_delta.as_bytes()),
            )?;
            d.set_item(
                "result_logical",
                PyBytes::new(py, intent.result_logical.as_bytes()),
            )?;
            d.set_item(
                "effect_digest",
                PyBytes::new(py, intent.effect_digest.as_bytes()),
            )?;
            d.set_item(
                "payload_digest",
                PyBytes::new(py, intent.payload_digest.as_bytes()),
            )?;
            d.set_item("effect_bytes", PyBytes::new(py, &intent.effect_bytes))?;
            d.set_item("payload_bytes", PyBytes::new(py, &intent.payload_bytes))?;
            list.append(d)?;
        }
        Ok(list.unbind())
    }

    fn acknowledge_delivery(
        &self,
        py: Python<'_>,
        receipt: &[u8],
        recipient_id: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyDict>> {
        let rid = identity_from_py(recipient_id)?;
        let st = self.with_session(|s| s.acknowledge_delivery(receipt, rid).map_err(xlog_err))?;
        published_state_to_py(py, &st)
    }

    fn acknowledge_replay_delivery(
        &self,
        py: Python<'_>,
        receipt: &[u8],
        recipient_id: &Bound<'_, PyAny>,
        receiver_outcome: &[u8],
        receiver_disposition: u64,
    ) -> PyResult<Py<PyDict>> {
        let rid = identity_from_py(recipient_id)?;
        let st = self.with_session(|s| {
            s.acknowledge_replay_delivery(receipt, rid, receiver_outcome, receiver_disposition)
                .map_err(xlog_err)
        })?;
        published_state_to_py(py, &st)
    }

    #[pyo3(signature = (target_phase, assignments, copy_reset_record = None))]
    fn transition_learning_phase(
        &self,
        py: Python<'_>,
        target_phase: u64,
        assignments: &Bound<'_, PyAny>,
        copy_reset_record: Option<Vec<u8>>,
    ) -> PyResult<Py<PyDict>> {
        let mut parsed = Vec::new();
        for item in assignments.try_iter()? {
            let item = item?;
            let d = item.cast::<PyDict>()?;
            parsed.push(DirectFoldAssignment {
                target_role: d
                    .get_item("target_role")?
                    .ok_or_else(|| invalid("missing target_role"))?
                    .extract()?,
                target_index: d
                    .get_item("target_index")?
                    .ok_or_else(|| invalid("missing target_index"))?
                    .extract()?,
                source_role: d
                    .get_item("source_role")?
                    .ok_or_else(|| invalid("missing source_role"))?
                    .extract()?,
                source_index: d
                    .get_item("source_index")?
                    .ok_or_else(|| invalid("missing source_index"))?
                    .extract()?,
                up_role: d.get_item("up_role")?.and_then(|v| v.extract().ok()),
                down_role: d.get_item("down_role")?.and_then(|v| v.extract().ok()),
                mode: d
                    .get_item("mode")?
                    .ok_or_else(|| invalid("missing mode"))?
                    .extract()?,
                scale_bits: d
                    .get_item("scale_bits")?
                    .and_then(|v| v.extract().ok())
                    .unwrap_or(0),
                target_phase: d
                    .get_item("target_phase")?
                    .and_then(|v| v.extract().ok())
                    .unwrap_or(target_phase),
            });
        }
        let st = self.with_session(|s| {
            s.transition_learning_phase(
                target_phase,
                &parsed,
                copy_reset_record.as_deref().unwrap_or(&[]),
            )
            .map_err(xlog_err)
        })?;
        published_state_to_py(py, &st)
    }

    #[pyo3(signature = (anchor_lower_bound = None))]
    fn configure_retention_anchor(
        &self,
        py: Python<'_>,
        anchor_lower_bound: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let st = self.with_session(|s| {
            s.configure_retention_anchor(anchor_lower_bound)
                .map_err(xlog_err)
        })?;
        retention_anchor_state_to_py(py, &st)
    }

    fn retention_anchor_state(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let st = self.with_session(|s| s.retention_anchor_state().map_err(xlog_err))?;
        retention_anchor_state_to_py(py, &st)
    }

    fn save_checkpoint(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyDict>> {
        let pb = PathBuf::from(path);
        let summary = self.with_session(|s| s.save_checkpoint(&pb).map_err(xlog_err))?;
        let d = PyDict::new(py);
        d.set_item("path", summary.path)?;
        d.set_item("total_bytes", summary.total_bytes)?;
        d.set_item("slab_bytes", summary.slab_bytes)?;
        d.set_item("sha256", PyBytes::new(py, &summary.sha256))?;
        d.set_item(
            "sha256_hex",
            summary
                .sha256
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
        )?;
        d.set_item("state", published_state_to_py(py, &summary.state)?)?;
        Ok(d.unbind())
    }

    #[staticmethod]
    #[pyo3(signature = (
        path,
        *,
        device = 0,
        memory_bytes = 44 * 1024 * 1024 * 1024,
        capacities = (16, 256, 512, 512),
        statements,
        supports,
        source,
        queries,
        scoring,
        truth_masks,
        actor_eligible,
        task_ground,
        priority_levels,
        semantic_context,
        training_domain = None,
        initial_program_source = None,
        program_image = None,
        rule_library = None,
        allocate_candidate_slab = true,
        frozen_context_from = None,
        frozen_member_index = None,
        evaluation_intervention = None,
    ))]
    #[expect(clippy::too_many_arguments)]
    fn restore_checkpoint(
        path: &str,
        device: usize,
        memory_bytes: u64,
        capacities: (u32, u32, u32, u32),
        statements: &Bound<'_, PyAny>,
        supports: &Bound<'_, PyAny>,
        source: &Bound<'_, PyAny>,
        queries: &Bound<'_, PyAny>,
        scoring: &Bound<'_, PyAny>,
        truth_masks: &Bound<'_, PyAny>,
        actor_eligible: &Bound<'_, PyAny>,
        task_ground: &Bound<'_, PyAny>,
        priority_levels: &Bound<'_, PyAny>,
        semantic_context: &Bound<'_, PyAny>,
        training_domain: Option<&Bound<'_, PyAny>>,
        initial_program_source: Option<String>,
        program_image: Option<&Bound<'_, PyAny>>,
        rule_library: Option<&Bound<'_, PyAny>>,
        allocate_candidate_slab: bool,
        frozen_context_from: Option<&PyDirectSemanticSession>,
        frozen_member_index: Option<usize>,
        evaluation_intervention: Option<String>,
    ) -> PyResult<Self> {
        let mut budget = 64 * 1024 * 1024;
        let values = read_task_evaluation_values(
            statements,
            supports,
            source,
            queries,
            scoring,
            truth_masks,
            actor_eligible,
            task_ground,
            &mut budget,
        )?;
        let priorities = parse_priority_levels_py(priority_levels)?;
        let td = match training_domain {
            Some(v) if !v.is_none() => ColdValue::read(v, &mut budget, 0)?,
            _ => ColdValue::None,
        };
        let ctx_data = world::context_source(semantic_context)?;
        let native_ctx = ctx_data.native_context()?;
        let editable_owner = ctx_data
            .owner
            .declaration
            .programs
            .get(ctx_data.index as usize)
            .map(|prog| cold_task::EditableProgramOwner::from_program(Arc::clone(prog)));
        let effective_initial = ctx_data
            .owner
            .declaration
            .initial_sources
            .get(ctx_data.index as usize)
            .map(String::as_str)
            .or(initial_program_source.as_deref());
        let content =
            task_evaluation_spec(&values, priorities, editable_owner, &td, effective_initial)?;
        let mut spec = content.bind(native_ctx.clone());
        spec.evaluation_intervention =
            parse_evaluation_intervention(evaluation_intervention.as_deref())?;
        let _ = program_image;
        let prog_admission = ctx_data
            .owner
            .declaration
            .programs
            .get(ctx_data.index as usize)
            .map(Arc::clone);
        let native_rule_lib =
            super::evaluation_rule_library::compile_direct_rule_library(rule_library, &ctx_data)?;
        let caps = SemanticHypergraphCapacities::try_new(
            capacities.0,
            capacities.1,
            capacities.2,
            capacities.3,
        )
        .map_err(xlog_err)?;
        let session = if let Some(frozen_owner) = frozen_context_from {
            frozen_owner.with_session(|src_s| {
                DirectSemanticSession::restore_checkpoint(
                    &PathBuf::from(path),
                    device,
                    memory_bytes,
                    caps,
                    spec,
                    prog_admission.as_deref(),
                    Some(src_s),
                    frozen_member_index,
                    Some(&native_ctx),
                    native_rule_lib,
                    allocate_candidate_slab,
                )
                .map_err(xlog_err)
            })?
        } else {
            DirectSemanticSession::restore_checkpoint(
                &PathBuf::from(path),
                device,
                memory_bytes,
                caps,
                spec,
                prog_admission.as_deref(),
                None,
                frozen_member_index,
                Some(&native_ctx),
                native_rule_lib,
                allocate_candidate_slab,
            )
            .map_err(xlog_err)?
        };
        let restored_epoch = session.task_epoch();
        Ok(Self {
            inner: Mutex::new(Some(session)),
            task_epoch: AtomicU64::new(restored_epoch),
        })
    }
}
