#![cfg(feature = "semantic-policy")]

//! Pure-CPU regression tests for retaining authored rule library declarations
//! inside `SemanticReplayMaterialBudget` when `Vec` capacity exceeds length.

use xlog_cuda::{
    DirectRuleLibraryInput, Identity256, SemanticReplayMaterialBudget, SemanticTransitionError,
};

fn build_oversized_declaration() -> Vec<u8> {
    let mut declaration = Vec::new();
    for index in 0..32u32 {
        let line = format!("p{index}(X, Y) :- q0(X, Z), q1(Z, Y).");
        declaration.extend_from_slice(line.as_bytes());
        declaration.push(b'\n');
    }
    assert!(
        declaration.capacity() > declaration.len(),
        "incremental Vec growth must leave capacity > len to reproduce the original bug"
    );
    declaration
}

#[test]
fn len_only_reservation_rejects_excess_vec_capacity() {
    let budget = SemanticReplayMaterialBudget::new(1024 * 1024).expect("budget");
    let declaration = build_oversized_declaration();
    let len = declaration.len() as u64;
    let reservation = budget.reserve(len).expect("reserve len");
    let metadata = budget
        .reserve_owned_payload_metadata()
        .expect("reserve metadata");
    let err = match reservation.retain_owned_payload_with_metadata(declaration, metadata) {
        Ok(_) => panic!("len-only reservation must fail when capacity > len"),
        Err(err) => err,
    };
    match err {
        SemanticTransitionError::InvalidInput { detail } => {
            assert!(
                detail.contains("owned material exceeds its original reserved allocation"),
                "unexpected detail: {detail}"
            );
        }
        other => panic!("unexpected error variant: {other:?}"),
    }
}

#[test]
fn direct_rule_library_retains_oversized_declaration_and_releases_budget() {
    let declaration = build_oversized_declaration();
    let expected = declaration.clone();
    let digest = Identity256::from_bytes([0x5a; 32]);
    let input = DirectRuleLibraryInput {
        declaration_bytes: declaration,
        digest,
        rules: Vec::new(),
    };

    let budget = SemanticReplayMaterialBudget::new(1024 * 1024).expect("budget");
    let (material, retained_digest, retained_rules) = input
        .into_retained_declaration(&budget)
        .expect("into_retained_declaration must succeed even when Vec capacity > len");
    assert_eq!(material.as_ref(), expected.as_slice());
    assert_eq!(retained_digest, digest);
    assert!(retained_rules.is_empty());

    // Explicitly oversized pre-allocated buffer must also succeed cleanly.
    let mut wide = Vec::with_capacity(expected.len() + 4096);
    wide.extend_from_slice(&expected);
    assert!(wide.capacity() >= expected.len() + 4096);
    let wide_input = DirectRuleLibraryInput {
        declaration_bytes: wide,
        digest,
        rules: Vec::new(),
    };
    let (wide_material, _, _) = wide_input
        .into_retained_declaration(&budget)
        .expect("into_retained_declaration must handle arbitrary excess capacity");
    assert_eq!(wide_material.as_ref(), expected.as_slice());

    drop(material);
    drop(wide_material);
    // After dropping both retained materials, the entire budget is available again.
    let full = budget
        .reserve_auxiliary(1024 * 1024)
        .expect("full budget must be reclaimed after dropping retained declarations");
    drop(full);
}
