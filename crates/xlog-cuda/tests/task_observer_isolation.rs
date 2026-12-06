use xlog_core::{RelId, ScalarType, Schema};
use xlog_cuda::{
    observe_cold_task_statement_bytes_for_test, Identity256, SemanticAdmissionLimits,
    SemanticAdmissionRecords, SemanticArgument, SemanticPredicateRecord, SemanticRecordRole,
    SemanticTaskAttainmentRequirement, SemanticTaskGround, SemanticTaskMeasurementBinding,
    SemanticTaskObservation, SemanticTaskReceiptFamily, SemanticTaskVerificationBinding,
    SemanticTransitionError, SemanticTruth, SemanticTypedRecord,
};

const INITIAL_THEORY: &str =
    "pred edge(Symbol, Symbol).\npred reach(Symbol, Symbol).\nreach(X, Y) :- edge(X, Y).";
const INPUT_FACTS: &str = "edge(a, b).\nedge(b, c).";
const IMAGE_SOURCE: &str = "image:placeholder-canonical-hex";
const HIDDEN_OBSERVER: &str = "pred edge(Symbol, Symbol).\npred reach(Symbol, Symbol).\nreach(X, Y) :- edge(X, Y).\nreach(X, Z) :- reach(X, Y), edge(Y, Z).\nedge(a, b).\nedge(b, c).\n?- reach(a, c).\n";

fn schema(columns: &[(&str, ScalarType, &str)]) -> Schema {
    let mut s = Schema::new(
        columns
            .iter()
            .map(|(name, scalar, _)| ((*name).to_owned(), *scalar))
            .collect(),
    )
    .with_sort_labels(
        columns
            .iter()
            .map(|(_, _, label)| (*label).to_owned())
            .collect(),
    )
    .expect("valid sort labels");
    s.key_columns = vec![0];
    s
}

fn build_admission(
    statements: &[&str],
    sources: &[&str],
    attach_qualifiers: bool,
) -> SemanticAdmissionRecords {
    let qualifiers = if attach_qualifiers {
        (statements.len()..statements.len() + sources.len())
            .map(|idx| idx as u32)
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let mut records = statements
        .iter()
        .enumerate()
        .map(|(ordinal, text)| SemanticTypedRecord {
            predicate: RelId(1),
            arguments: vec![
                SemanticArgument::U32(ordinal as u32),
                SemanticArgument::Symbol(xlog_core::symbol::intern(text)),
                SemanticArgument::U32(3),
            ],
            qualifiers: qualifiers.clone(),
        })
        .collect::<Vec<_>>();
    records.extend(
        sources
            .iter()
            .enumerate()
            .map(|(kind, text)| SemanticTypedRecord {
                predicate: RelId(2),
                arguments: vec![
                    SemanticArgument::U32(kind as u32),
                    SemanticArgument::Symbol(xlog_core::symbol::intern(text)),
                ],
                qualifiers: Vec::new(),
            }),
    );
    SemanticAdmissionRecords {
        predicates: vec![
            SemanticPredicateRecord {
                predicate: RelId(1),
                role: SemanticRecordRole::Statement,
                schema: schema(&[
                    ("ordinal", ScalarType::U32, "task-statement-ordinal"),
                    ("statement", ScalarType::Symbol, "task-statement-text"),
                    ("truth_mask", ScalarType::U32, "truth4-admissibility-mask"),
                ]),
            },
            SemanticPredicateRecord {
                predicate: RelId(2),
                role: SemanticRecordRole::Qualifier,
                schema: schema(&[
                    ("kind", ScalarType::U32, "task-input-kind"),
                    ("content", ScalarType::Symbol, "task-input-text"),
                ]),
            },
        ],
        records,
        supports: Vec::new(),
    }
}

fn limits() -> SemanticAdmissionLimits {
    SemanticAdmissionLimits {
        max_records: 64,
        max_terms: 256,
        max_references: 64,
        max_utf8_bytes: 16 * 1024,
    }
}

fn observation(source: &[u8]) -> SemanticTaskObservation {
    SemanticTaskObservation {
        program_source: source.to_vec(),
        input_bytes: vec![1, 2, 3, 4],
        result_bytes: vec![1],
        actual_truths: vec![SemanticTruth::True],
    }
}

fn assert_leak_rejected(
    result: Result<(xlog_cuda::SemanticTaskContentIdentity, Vec<Vec<u8>>), SemanticTransitionError>,
) {
    match result {
        Err(SemanticTransitionError::InvalidInput { detail }) => {
            assert!(
                detail.contains("hidden observer program source"),
                "unexpected InvalidInput detail: {detail}"
            );
        }
        other => panic!("expected fail-closed observer leak rejection, got: {other:?}"),
    }
}

fn id(tag: u8) -> Identity256 {
    Identity256::from_bytes([tag; 32])
}

#[test]
fn logical_rejects_observer_program_in_attached_qualifier() {
    let records = build_admission(
        &["reach(a, c)"],
        &[INITIAL_THEORY, INPUT_FACTS, HIDDEN_OBSERVER, IMAGE_SOURCE],
        true,
    );
    let result = observe_cold_task_statement_bytes_for_test(
        records,
        limits(),
        &[0],
        &[],
        observation(HIDDEN_OBSERVER.as_bytes()),
        &SemanticTaskGround::Logical,
    );
    assert_leak_rejected(result);
}

#[test]
fn logical_rejects_trimmed_and_wrapped_observer_program() {
    let trimmed = HIDDEN_OBSERVER.trim_end();
    let wrapped = format!("% leaked reference\n{trimmed}\n% end");

    for leaked_text in [trimmed, wrapped.as_str()] {
        let records = build_admission(
            &["reach(a, c)"],
            &[INITIAL_THEORY, INPUT_FACTS, leaked_text, IMAGE_SOURCE],
            true,
        );
        let result = observe_cold_task_statement_bytes_for_test(
            records,
            limits(),
            &[0],
            &[],
            observation(HIDDEN_OBSERVER.as_bytes()),
            &SemanticTaskGround::Logical,
        );
        assert_leak_rejected(result);
    }
}

#[test]
fn logical_rejects_observer_program_in_unattached_record() {
    // Even with zero qualifiers attached to RelId(1), admitted records still
    // populate device operand codebooks visible to the proposal policy.
    let records = build_admission(
        &["reach(a, c)"],
        &[INITIAL_THEORY, INPUT_FACTS, HIDDEN_OBSERVER, IMAGE_SOURCE],
        false,
    );
    let result = observe_cold_task_statement_bytes_for_test(
        records,
        limits(),
        &[0],
        &[],
        observation(HIDDEN_OBSERVER.as_bytes()),
        &SemanticTaskGround::Logical,
    );
    assert_leak_rejected(result);
}

#[test]
fn logical_accepts_three_visible_qualifiers_and_zero_hidden_rule_observer() {
    let records = build_admission(
        &["reach(a, c)"],
        &[INITIAL_THEORY, INPUT_FACTS, IMAGE_SOURCE],
        true,
    );
    let (_, payloads) = observe_cold_task_statement_bytes_for_test(
        records.clone(),
        limits(),
        &[0],
        &[],
        observation(HIDDEN_OBSERVER.as_bytes()),
        &SemanticTaskGround::Logical,
    )
    .expect("three visible qualifiers without observer should pass");
    assert_eq!(payloads.len(), 1);
    assert!(
        !payloads[0]
            .windows(HIDDEN_OBSERVER.trim().len())
            .any(|w| w == HIDDEN_OBSERVER.trim().as_bytes()),
        "statement payload must not contain observer program bytes"
    );

    // A logical task with zero hidden rules (observer combines visible theory,
    // facts, and query directives) must not falsely trip the leak guard.
    let no_hidden_rules_observer = format!("{INITIAL_THEORY}\n{INPUT_FACTS}\n?- reach(a, c).\n");
    observe_cold_task_statement_bytes_for_test(
        records,
        limits(),
        &[0],
        &[],
        observation(no_hidden_rules_observer.as_bytes()),
        &SemanticTaskGround::Logical,
    )
    .expect("zero-hidden-rule observer combining theory, facts, and queries should pass");
}

#[test]
fn logical_accepts_atom_only_zero_qualifier_admission() {
    let records = build_admission(
        &["reach(a, c)"],
        &[INITIAL_THEORY, INPUT_FACTS, IMAGE_SOURCE],
        false,
    );
    let (_, payloads) = observe_cold_task_statement_bytes_for_test(
        records,
        limits(),
        &[0],
        &[],
        observation(HIDDEN_OBSERVER.as_bytes()),
        &SemanticTaskGround::Logical,
    )
    .expect("atom-only zero-qualifier admission without observer should pass");
    assert_eq!(payloads.len(), 1);
    let atom_len = u64::from_le_bytes(payloads[0][..8].try_into().expect("atom len")) as usize;
    let qualifier_count = u32::from_le_bytes(
        payloads[0][8 + atom_len..12 + atom_len]
            .try_into()
            .expect("qualifier count"),
    );
    assert_eq!(qualifier_count, 0);
}

#[test]
fn coding_ground_allows_admitted_initial_program_source() {
    let initial_program = format!("{INITIAL_THEORY}\n{INPUT_FACTS}\n?- reach(a, c).\n");
    let records = build_admission(
        &["reach(a, c)"],
        &[initial_program.as_str(), INPUT_FACTS, IMAGE_SOURCE],
        true,
    );
    let families = [
        SemanticTaskReceiptFamily::Build,
        SemanticTaskReceiptFamily::Test,
        SemanticTaskReceiptFamily::Proof,
        SemanticTaskReceiptFamily::Measurement,
        SemanticTaskReceiptFamily::Environment,
    ];
    let bindings = families
        .into_iter()
        .enumerate()
        .map(|(idx, receipt_family)| SemanticTaskVerificationBinding {
            query: 0,
            observation_record: 0,
            obligation_identity: id((idx + 1) as u8),
            requirement_identity: id((idx + 11) as u8),
            verifier_plan_identity: id((idx + 21) as u8),
            acceptance_condition_identity: id((idx + 31) as u8),
            receipt_family,
            measurement: (receipt_family == SemanticTaskReceiptFamily::Measurement).then(|| {
                SemanticTaskMeasurementBinding {
                    metric_identity: id(41),
                    comparator_identity: id(42),
                    tolerance_identity: id(43),
                    environment_identity: id(44),
                }
            }),
        })
        .collect();
    let coding_ground = SemanticTaskGround::Coding {
        bindings,
        requirements: vec![SemanticTaskAttainmentRequirement {
            query: 0,
            required_goal_ordinals: vec![],
            required_binding_ordinals: vec![0],
        }],
    };
    observe_cold_task_statement_bytes_for_test(
        records,
        limits(),
        &[0],
        &[],
        observation(initial_program.as_bytes()),
        &coding_ground,
    )
    .expect("coding ground uses admitted initial program rather than a hidden observer");
}

#[test]
fn empty_observer_source_preserves_custody_error() {
    let records = build_admission(
        &["reach(a, c)"],
        &[INITIAL_THEORY, INPUT_FACTS, IMAGE_SOURCE],
        true,
    );
    let result = observe_cold_task_statement_bytes_for_test(
        records,
        limits(),
        &[0],
        &[],
        observation(b""),
        &SemanticTaskGround::Logical,
    );
    match result {
        Err(SemanticTransitionError::InvalidInput { detail }) => {
            assert!(
                detail.contains("omitted source or result custody"),
                "unexpected error detail for empty observer source: {detail}"
            );
        }
        other => panic!("expected custody error for empty observer source, got: {other:?}"),
    }
}
