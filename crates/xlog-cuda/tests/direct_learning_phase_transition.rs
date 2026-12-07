#![cfg(feature = "semantic-policy")]

use std::collections::BTreeSet;
use xlog_cuda::{DirectFoldAssignment, DirectSemanticSession};

const ROLE_COUNT: u64 = 60;

fn is_rust_mutable_role(role: u64) -> bool {
    matches!(role, 3..=15 | 18..=25 | 30 | 32 | 33 | 39 | 44 | 51..=58 | 60)
}

fn is_cuda_mutable_role(role: u64) -> bool {
    matches!(
        role,
        1 | 2 | 3..=15 | 18..=25 | 30 | 31 | 32 | 33 | 39 | 44 | 51..=58 | 60
    )
}

/// Exact mirror of `publication_validate_destinations` in
/// `crates/xlog-cuda/kernels/semantic_transition_device.cuh`.
fn cuda_validate_destinations(base: &[[u64; 8]], next: &[[u64; 8]], storage_count: usize) -> bool {
    if base.len() != next.len() {
        return false;
    }
    for (b, n) in base.iter().zip(next.iter()) {
        // role, index match; roles 1, 2, 31 share identical slot and offset.
        if b[0] != n[0] || b[1] != n[1] {
            return false;
        }
        if matches!(b[0], 1 | 2 | 31) && (b[2] != n[2] || b[4] != n[4]) {
            return false;
        }
        if (b[2] as usize) >= storage_count || (n[2] as usize) >= storage_count {
            return false;
        }
        if b[3] == 0 || n[3] == 0 {
            return false;
        }
    }
    let mut slot_flags = vec![0u8; storage_count];
    for b in base {
        slot_flags[b[2] as usize] |= 1;
    }
    for n in next {
        let role = n[0];
        if !is_cuda_mutable_role(role) {
            continue;
        }
        let ns = n[2] as usize;
        let is_model = (18..=25).contains(&role);
        if !is_model && !matches!(role, 1 | 2 | 31) && (slot_flags[ns] & 1) != 0 {
            return false;
        }
        if is_model {
            if (slot_flags[ns] & 4) != 0 {
                return false;
            }
            slot_flags[ns] |= 2;
        } else {
            if (slot_flags[ns] & (2 | 4)) != 0 {
                return false;
            }
            slot_flags[ns] |= 4;
        }
    }
    true
}

/// Build realistic 60-role bank templates mirroring `publication_storage_geometry`,
/// plus a candidate model slab slot at the end (matching `ensure_candidate_slab`).
fn build_realistic_templates() -> ([Vec<[u64; 8]>; 2], Vec<u64>, u64, u64) {
    let src_model_slot = 0u64;
    let mut next_slot = 1u64;
    let mut tpl0 = Vec::new();
    let mut tpl1 = Vec::new();
    let mut model_offset = 0u64;
    for role in 1..=ROLE_COUNT {
        let length = match role {
            1 => 64 * 8,      // PrefixSource
            2 => 256,         // TokenProvenanceRecords
            3 => 32,          // PrefixIdentity
            14 => 256,        // CompletionCoverage
            15 => 1024,       // RawFeedback
            32 => 4096,       // Acknowledgements
            33 => 512,        // AttemptReceipt
            44 => 65536,      // ModelContract
            50 => 128,        // LearningCopyReset
            55 => 8192,       // TensorLayouts
            56 => 2048,       // ReplayAppendEntries (post op=9 materialize_training_arena)
            57 => 0,          // ReplayAppendPayload (empty prior to op=8 append)
            58 => 4096,       // TaskGround
            60 => 1024,       // SemanticWorldState
            18..=25 => 16384, // Model & learning views inside contiguous slab
            _ => 512,
        };
        let logical_end = match role {
            1 => 8,
            15 => 3,
            51..=54 => 5, // active_row_count = 5
            56 => 1,
            _ => 0,
        };
        if (18..=25).contains(&role) {
            let r = [role, 0, src_model_slot, 1, model_offset, length, 0, 0];
            model_offset += length;
            tpl0.push(r);
            tpl1.push(r);
        } else if is_rust_mutable_role(role) {
            let s0 = next_slot;
            let s1 = next_slot + 1;
            next_slot += 2;
            tpl0.push([role, 0, s0, 1, 0, length, 0, logical_end]);
            tpl1.push([role, 0, s1, 1, 0, length, 0, logical_end]);
        } else {
            let s = next_slot;
            next_slot += 1;
            let r = [role, 0, s, 1, 0, length, 0, logical_end];
            tpl0.push(r);
            tpl1.push(r);
        }
    }
    let dst_model_slot = next_slot;
    next_slot += 1;
    let slot_generations = vec![1u64; next_slot as usize];
    (
        [tpl0, tpl1],
        slot_generations,
        src_model_slot,
        dst_model_slot,
    )
}

#[test]
fn phase_transition_directory_plan_preserves_bank_disjointness_from_bank0_and_bank1() {
    let (templates, slot_generations, _src_model_slot, dst_model_slot) =
        build_realistic_templates();
    let storage_count = slot_generations.len();

    // Verify the exact prior bug: writing identical ranges into both directories[0] and [1]
    // fails CUDA `publication_validate_destinations` (`status = 1`).
    assert!(
        !cuda_validate_destinations(&templates[0], &templates[0], storage_count),
        "identical bank directories must be rejected by publication_validate_destinations"
    );

    // Case 1: transition starting from live bank 0 (e.g. after even number of commits).
    let (dir0, dir1, copies, copy_reset) =
        DirectSemanticSession::learning_phase_transition_plan_for_test(
            &templates[0],
            &templates,
            &slot_generations,
            dst_model_slot,
            Some(256),
        )
        .expect("bank 0 phase transition plan");
    assert!(
        cuda_validate_destinations(&dir0, &dir1, storage_count),
        "planned (dir0, dir1) from bank 0 must pass publication_validate_destinations"
    );
    // Only role 55 (TensorLayouts) needs mirroring bank 0 -> bank 1 so
    // `publication_validate_directory` succeeds on bank 1 too.
    assert_eq!(copies.len(), 1);
    assert_eq!(copies[0][0], 55);
    assert_eq!(copies[0][2], templates[0][54][2]); // src = tpl0 role 55
    assert_eq!(copies[0][3], templates[1][54][2]); // dst = tpl1 role 55
    assert_eq!(copies[0][5], 8192);
    // Model roles 18..=25 point to dst_model_slot in both banks.
    for role in 18..=25usize {
        assert_eq!(dir0[role - 1][2], dst_model_slot);
        assert_eq!(dir1[role - 1][2], dst_model_slot);
    }
    // LearningCopyReset (role 50) length updated in BOTH directories.
    assert_eq!(dir0[49][5], 256);
    assert_eq!(dir1[49][5], 256);
    assert_eq!(copy_reset, Some((templates[0][49][2] as usize, 0, 49)));

    // Case 2: transition starting from live bank 1 (e.g. after op=9 materialize_training_arena
    // + 2x Update gen 1 -> 2 -> 3, with populated role 56/32/33/55/14/15/44/58/60 and non-empty role 57).
    let mut live_bank1 = templates[1].clone();
    live_bank1[55][5] = 4096; // role 56 ReplayAppendEntries grew after op=9 + op=8
    live_bank1[56][5] = 1536; // role 57 ReplayAppendPayload non-empty after op=8
    live_bank1[31][5] = 8192; // role 32 Acknowledgements grew after op=6/8
    let (dir0_b1, dir1_b1, copies_b1, copy_reset_b1) =
        DirectSemanticSession::learning_phase_transition_plan_for_test(
            &live_bank1,
            &templates,
            &slot_generations,
            dst_model_slot,
            None,
        )
        .expect("bank 1 phase transition plan");
    assert!(
        cuda_validate_destinations(&dir0_b1, &dir1_b1, storage_count),
        "planned (dir0, dir1) from bank 1 must pass publication_validate_destinations"
    );
    assert!(copy_reset_b1.is_none());
    // Every mutable non-model role must anchor dir0 -> tpl0 and dir1 -> tpl1, preserving
    // live updated lengths (roles 56, 57, 32, 33, 44, 55, 14, 15, 58, 60).
    let copied_roles: BTreeSet<u64> = copies_b1.iter().map(|c| c[0]).collect();
    for role in [3u64, 4, 5, 14, 15, 30, 32, 33, 39, 44, 55, 56, 57, 58, 60] {
        let idx = (role - 1) as usize;
        assert_eq!(
            dir0_b1[idx][2], templates[0][idx][2],
            "role {role} dir0 slot"
        );
        assert_eq!(
            dir1_b1[idx][2], templates[1][idx][2],
            "role {role} dir1 slot"
        );
        assert_ne!(dir0_b1[idx][2], dir1_b1[idx][2], "role {role} disjoint");
        assert_eq!(dir0_b1[idx][5], live_bank1[idx][5], "role {role} length");
        assert!(
            copied_roles.contains(&role),
            "role {role} must be D2D-relocated from bank 1 -> bank 0"
        );
    }
    // Role 55 must be copied once (tpl1 -> tpl0), NOT redundantly tpl1 -> tpl1.
    assert_eq!(
        copies_b1.iter().filter(|c| c[0] == 55).count(),
        1,
        "role 55 already lives in bank 1 so only bank 1 -> bank 0 copy is needed"
    );
    // Role 56/57/32/33 updated lengths preserved into dir0 & dir1.
    assert_eq!(dir0_b1[55][5], 4096);
    assert_eq!(dir0_b1[56][5], 1536);
    assert_eq!(dir0_b1[31][5], 8192);
    assert_eq!(dir0_b1[32][5], 512);

    // Fail-closed: corrupt template where a mutable role shares bank 0 & bank 1 slot.
    let mut bad_templates = templates.clone();
    bad_templates[1][55][2] = bad_templates[0][55][2]; // role 56 slot collision
    assert!(
        DirectSemanticSession::learning_phase_transition_plan_for_test(
            &templates[0],
            &bad_templates,
            &slot_generations,
            dst_model_slot,
            None,
        )
        .is_err()
    );
    // Fail-closed: invalid candidate slab slot.
    assert!(
        DirectSemanticSession::learning_phase_transition_plan_for_test(
            &templates[0],
            &templates,
            &slot_generations,
            storage_count as u64,
            None,
        )
        .is_err()
    );
}

#[test]
fn phase_transition_op_and_generation_semantics_and_stage1_source_routing() {
    let mk = |target_role, target_index, source_role, source_index, mode| DirectFoldAssignment {
        target_role,
        target_index,
        source_role,
        source_index,
        up_role: None,
        down_role: None,
        mode,
        scale_bits: 0,
        target_phase: 1,
    };

    // Phase 0 Alignment -> Phase 1 Fast (no forward weight changes: phase scalar + optimizer zero + weight preserve).
    let phase0_to_1 = vec![
        mk(18, 0, 18, 0, 0), // Preserve SlowWeights
        mk(21, 0, 21, 0, 1), // Zero OptimizerState
        mk(23, 0, 23, 0, 3), // Set TrainingSchedule phase = 1
        mk(24, 0, 24, 0, 1), // Zero Gradients
    ];
    let (op, next_gen, next_neural) =
        DirectSemanticSession::learning_phase_op_and_generations_for_test(&phase0_to_1, 3, 2, 1)
            .expect("Phase 0 -> Phase 1 op=5");
    assert_eq!(op, 5, "non-absorbing phase transition must use op=5");
    assert_eq!(
        next_gen, 3,
        "model_generation preserved when weights unchanged"
    );
    assert_eq!(
        next_neural, 2,
        "neural_generation preserved when weights unchanged"
    );

    // Empty assignments also use op=5 without bumping model_generation.
    assert_eq!(
        DirectSemanticSession::learning_phase_op_and_generations_for_test(&[], 3, 2, 1)
            .expect("empty assignments op=5"),
        (5, 3, 2)
    );

    // Phase 1 Fast -> Phase 2 Consolidation (mode=4 LoRA absorption into role 18 + mode=2 FP32 master sync on role 21).
    let mut absorb = mk(18, 0, 18, 0, 4);
    absorb.up_role = Some((19, 0));
    absorb.down_role = Some((19, 1));
    absorb.scale_bits = 1.0f32.to_bits();
    absorb.target_phase = 2;
    let master_sync = mk(21, 0, 18, 0, 2); // sync master from absorbed (18, 0)
    let master_untouched = mk(21, 1, 18, 1, 2); // sync master from unabsorbed (18, 1)
    let phase1_to_2 = vec![
        absorb,
        mk(18, 1, 18, 1, 0),
        mk(19, 0, 19, 0, 1),
        master_sync,
        master_untouched,
        mk(23, 0, 23, 0, 3),
    ];
    let (op_fold, gen_fold, neural_fold) =
        DirectSemanticSession::learning_phase_op_and_generations_for_test(&phase1_to_2, 3, 2, 1)
            .expect("Phase 1 -> Phase 2 op=7");
    assert_eq!(op_fold, 7, "LoRA absorption / weight rewrite must use op=7");
    assert_eq!(gen_fold, 4, "model_generation increments on op=7");
    assert_eq!(neural_fold, 3, "neural_generation increments on op=7");

    // Stage 1 (mode=2) must read from dst_base when its source was written in stage 0,
    // and from src_base when its source was preserved (mode=0).
    assert!(
        DirectSemanticSession::learning_phase_source_uses_dst_for_test(&phase1_to_2, 2, 18, 0,)
    );
    assert!(
        !DirectSemanticSession::learning_phase_source_uses_dst_for_test(&phase1_to_2, 2, 18, 1,)
    );
    assert!(
        !DirectSemanticSession::learning_phase_source_uses_dst_for_test(&phase1_to_2, 4, 18, 0,)
    );

    // Direct zeroing of FastAdapters (role 19, mode=1) alters effective forward pass -> op=7.
    assert_eq!(
        DirectSemanticSession::learning_phase_op_and_generations_for_test(
            &[mk(19, 0, 19, 0, 1)],
            3,
            2,
            1,
        )
        .expect("adapter reset op=7"),
        (7, 4, 3)
    );

    // Fail-closed generation bounds.
    assert!(
        DirectSemanticSession::learning_phase_op_and_generations_for_test(&[], 3, 2, 0).is_err()
    );
    assert!(
        DirectSemanticSession::learning_phase_op_and_generations_for_test(&[], 1, 1, 2).is_err()
    );
    assert!(
        DirectSemanticSession::learning_phase_op_and_generations_for_test(
            &phase1_to_2,
            u64::from(u32::MAX),
            2,
            1,
        )
        .is_err()
    );
}
