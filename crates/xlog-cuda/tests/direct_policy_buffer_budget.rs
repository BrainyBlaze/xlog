#![cfg(feature = "semantic-policy")]

use xlog_cuda::{SemanticPolicyFieldLayout, SemanticPolicyLayout};

fn synthetic_layout(field_cardinalities: [usize; 18]) -> SemanticPolicyLayout {
    let z = 0..4 * 128;
    let recurrence = z.end..z.end + 128 * 128;
    let positions = recurrence.end..recurrence.end + 18 * 128;
    let mut cursor = positions.end;
    let mut fields = Vec::with_capacity(18);
    for (field, cardinality) in field_cardinalities.into_iter().enumerate() {
        let null_category = (field != 0).then_some(0);
        let embedding_cells = (cardinality - usize::from(null_category.is_some())) * 128;
        let embeddings = cursor..cursor + embedding_cells;
        cursor = embeddings.end;
        let bias_cells = if null_category.is_some() && cardinality == 1 {
            0
        } else {
            cardinality
        };
        let biases = cursor..cursor + bias_cells;
        cursor = biases.end;
        fields.push(SemanticPolicyFieldLayout {
            embeddings,
            biases,
            cardinality,
            null_category,
        });
    }
    SemanticPolicyLayout {
        z,
        recurrence,
        positions,
        fields,
        parameter_cells: cursor,
    }
}

#[test]
fn direct_policy_buffer_budgets_omit_unused_adjoints_and_fp64_adjoint_envelopes() {
    // Representative zero-unit editable program cardinalities.
    let zero_unit = synthetic_layout([
        2, 7, 32, 42, 42, 42, 42, 42, 42, 42, 42, 2, 42, 42, 42, 42, 42, 8,
    ]);
    let mask_cells = 1_100_000;
    let full = zero_unit.certified_buffer_bytes(mask_cells, false).unwrap();
    let direct_proposal = zero_unit.direct_proposal_buffer_bytes(mask_cells).unwrap();
    let direct_standalone = zero_unit
        .direct_standalone_backward_buffer_bytes(mask_cells)
        .unwrap();
    let fp32_adjoint = zero_unit.direct_fp32_adjoint_bytes().unwrap();

    assert_eq!(direct_standalone - direct_proposal, fp32_adjoint);
    assert!(
        direct_proposal * 2 < full,
        "direct proposal buffer ({direct_proposal}) must be less than half of certified buffer ({full})"
    );
    assert!(
        fp32_adjoint * 20 < full - direct_proposal,
        "single FP32-only adjoint ({fp32_adjoint}) must be >20x smaller than two full FP64-envelope adjoint banks ({})",
        full - direct_proposal
    );

    // Representative linked-rule Bernoulli cardinalities before weight-field narrowing.
    let shared_bernoulli_wide = synthetic_layout([
        2, 7, 32, 32_809, 32_809, 32_809, 32_809, 32_809, 32_809, 32_809, 32_809, 2, 32_809,
        32_809, 32_809, 32_809, 32_809, 8,
    ]);
    let wide_full = shared_bernoulli_wide
        .certified_buffer_bytes(mask_cells, false)
        .unwrap();
    let wide_proposal = shared_bernoulli_wide
        .direct_proposal_buffer_bytes(mask_cells)
        .unwrap();
    let wide_standalone = shared_bernoulli_wide
        .direct_standalone_backward_buffer_bytes(mask_cells)
        .unwrap();
    let wide_fp32_adj = shared_bernoulli_wide.direct_fp32_adjoint_bytes().unwrap();

    assert_eq!(wide_standalone - wide_proposal, wide_fp32_adj);
    // Dropping 2x full adjoint banks cuts ~16.4 GiB off the 28.6 GiB wide layout.
    let saved_gib = (wide_full - wide_proposal) as f64 / (1024.0 * 1024.0 * 1024.0);
    assert!(
        saved_gib > 15.0,
        "expected >15 GiB reduction on wide Bernoulli layout, got {saved_gib:.2} GiB"
    );

    // Representative linked-rule Bernoulli cardinalities after narrowing non-weight fields.
    let shared_bernoulli_narrow = synthetic_layout([
        2, 7, 32, 32_809, 40, 40, 40, 40, 40, 40, 40, 2, 40, 40, 40, 40, 40, 8,
    ]);
    let narrow_proposal = shared_bernoulli_narrow
        .direct_proposal_buffer_bytes(mask_cells)
        .unwrap();
    let narrow_standalone = shared_bernoulli_narrow
        .direct_standalone_backward_buffer_bytes(mask_cells)
        .unwrap();
    let narrow_proposal_gib = narrow_proposal as f64 / (1024.0 * 1024.0 * 1024.0);
    let narrow_standalone_gib = narrow_standalone as f64 / (1024.0 * 1024.0 * 1024.0);
    assert!(
        narrow_proposal_gib < 1.70,
        "narrow direct proposal buffer should fit under 1.70 GiB, got {narrow_proposal_gib:.3} GiB"
    );
    assert!(
        narrow_standalone_gib < 1.75,
        "narrow direct standalone backward buffer should fit under 1.75 GiB, got {narrow_standalone_gib:.3} GiB"
    );
}
