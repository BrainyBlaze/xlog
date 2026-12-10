use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};
use xlog_cuda::{
    SemanticRetentionAnchorRecord, SemanticTrainingCanaryRefusalReason,
    SemanticTrainingCanaryRefusalRecord,
};

#[test]
fn retention_anchor_record_abi_seal_and_refusal_reason_roundtrip() {
    assert_eq!(std::mem::size_of::<SemanticRetentionAnchorRecord>(), 144);
    assert_eq!(
        SemanticTrainingCanaryRefusalReason::RetainedAnchorBelowFloor as u64,
        10
    );

    let mut rec = SemanticRetentionAnchorRecord {
        abi: 1,
        anchor_correct: 1500,
        anchor_denominator: 1941,
        anchor_model_generation: 7,
        phase_start_generation: 7,
        reserved: 0,
        row_content_identity: [11, 22, 33, 44],
        phase_instance: [55, 66, 77, 88],
        seal: [0; 4],
    };
    rec.seal = rec.expected_seal();
    assert!(rec.verify_sealed([55, 66, 77, 88]));
    assert!(!rec.verify_sealed([55, 66, 77, 89]));

    let mut tampered = rec;
    tampered.anchor_correct = 1499;
    assert!(!tampered.verify_sealed([55, 66, 77, 88]));

    let mut wrong_phase_gen = rec;
    wrong_phase_gen.phase_start_generation = 6;
    wrong_phase_gen.seal = wrong_phase_gen.expected_seal();
    assert!(!wrong_phase_gen.verify_sealed([55, 66, 77, 88]));

    let mut refusal = SemanticTrainingCanaryRefusalRecord {
        abi: 1,
        reason: SemanticTrainingCanaryRefusalReason::RetainedAnchorBelowFloor as u64,
        kind: 2,
        row_ordinal: 1,
        measurement_bits: (-1.0_f64 / 1941.0_f64).to_bits(),
        lower_bound_bits: (-0.002_f64).to_bits(),
        upper_bound_bits: 1.0_f64.to_bits(),
        memory_used: 0,
        memory_limit: 1,
        work_used: 0,
        work_limit: 1,
        identity: [0; 4],
        selection_identity: [0; 4],
    };
    assert_eq!(
        refusal.reason(),
        Some(SemanticTrainingCanaryRefusalReason::RetainedAnchorBelowFloor)
    );
    refusal.reason = 11;
    assert_eq!(refusal.reason(), None);
}

#[test]
fn native_gpu_kernel_dual_retention_anchor_barrier_suite() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "xlog-retention-anchor-{}-{nonce}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir for C++ retention anchor harness");
    let exe = dir.join("semantic_retention_anchor");
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/semantic_retention_anchor.cpp");
    let mut compiler = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    compiler.args([
        "-std=c++20",
        "-O0",
        "-g",
        "-Wall",
        "-Wextra",
        "-I",
        env!("OUT_DIR"),
    ]);
    let compile = compiler
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("invoke C++ compiler for semantic_retention_anchor.cpp");
    assert!(
        compile.status.success(),
        "failed to compile semantic_retention_anchor.cpp:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&compile.stdout),
        String::from_utf8_lossy(&compile.stderr),
    );
    let run = Command::new(&exe)
        .output()
        .expect("run semantic_retention_anchor");
    let _ = std::fs::remove_file(&exe);
    let _ = std::fs::remove_dir(&dir);
    assert!(
        run.status.success(),
        "semantic_retention_anchor failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr),
    );
}

#[cfg(feature = "semantic-policy")]
#[test]
fn checkpoint_v1_and_v2_retention_anchor_trailer_codec_and_fail_closed() {
    use xlog_cuda::DirectSemanticSession;

    let orig = [0x10, 0x20, 0x30, 0x40];

    // v1 checkpoint at phase start (model_generation == contract_model_generation): allows phase_start=Some(0).
    let (lower, start, rec) =
        DirectSemanticSession::decode_retention_anchor_checkpoint_trailer_for_test(
            1,
            &[],
            orig,
            0,
            0,
        )
        .expect("v1 fresh phase checkpoint");
    assert_eq!(lower, None);
    assert_eq!(start, Some(0));
    assert!(rec.is_none());

    // v1 checkpoint mid-phase (model_generation > contract_model_generation): phase_start=None (forces fail-closed if enabled).
    let (lower, start, rec) =
        DirectSemanticSession::decode_retention_anchor_checkpoint_trailer_for_test(
            1,
            &[],
            orig,
            12,
            0,
        )
        .expect("v1 mid-phase checkpoint");
    assert_eq!(lower, None);
    assert_eq!(start, None);
    assert!(rec.is_none());

    // v2 checkpoint with sealed anchor roundtrips cleanly.
    let mut sealed = SemanticRetentionAnchorRecord {
        abi: 1,
        anchor_correct: 1500,
        anchor_denominator: 1941,
        anchor_model_generation: 5,
        phase_start_generation: 5,
        reserved: 0,
        row_content_identity: [1, 2, 3, 4],
        phase_instance: orig,
        seal: [0; 4],
    };
    sealed.seal = sealed.expected_seal();
    let trailer = DirectSemanticSession::encode_retention_anchor_checkpoint_trailer_for_test(
        Some(-0.005),
        Some(5),
        Some(&sealed),
    );
    let (lower, start, rec) =
        DirectSemanticSession::decode_retention_anchor_checkpoint_trailer_for_test(
            2, &trailer, orig, 18, 0,
        )
        .expect("v2 sealed checkpoint roundtrip");
    assert_eq!(lower, Some(-0.005));
    assert_eq!(start, Some(5));
    assert_eq!(rec, Some(sealed));

    // v2 checkpoint with disabled enforcement but preserved sealed anchor roundtrips cleanly.
    let trailer_disabled_sealed =
        DirectSemanticSession::encode_retention_anchor_checkpoint_trailer_for_test(
            None,
            Some(5),
            Some(&sealed),
        );
    let (lower, start, rec) =
        DirectSemanticSession::decode_retention_anchor_checkpoint_trailer_for_test(
            2,
            &trailer_disabled_sealed,
            orig,
            18,
            0,
        )
        .expect("v2 disabled with preserved sealed anchor");
    assert_eq!(lower, None);
    assert_eq!(start, Some(5));
    assert_eq!(rec, Some(sealed));

    // v2 checkpoint with unsealed anchor at phase start roundtrips cleanly.
    let unsealed = SemanticRetentionAnchorRecord {
        abi: 0,
        anchor_correct: 0,
        anchor_denominator: 0,
        anchor_model_generation: 0,
        phase_start_generation: 5,
        reserved: 0,
        row_content_identity: [0; 4],
        phase_instance: orig,
        seal: [0; 4],
    };
    let trailer_unsealed =
        DirectSemanticSession::encode_retention_anchor_checkpoint_trailer_for_test(
            Some(0.0),
            Some(5),
            Some(&unsealed),
        );
    let (lower, start, rec) =
        DirectSemanticSession::decode_retention_anchor_checkpoint_trailer_for_test(
            2,
            &trailer_unsealed,
            orig,
            5,
            0,
        )
        .expect("v2 unsealed at phase start");
    assert_eq!(lower, Some(0.0));
    assert_eq!(start, Some(5));
    assert_eq!(rec, Some(unsealed));

    // Fail-closed: wrong original_instance rejected.
    assert!(
        DirectSemanticSession::decode_retention_anchor_checkpoint_trailer_for_test(
            2,
            &trailer,
            [0x10, 0x20, 0x30, 0x41],
            18,
            0,
        )
        .is_err()
    );

    // Fail-closed: tampered seal byte in v2 trailer rejected.
    let mut bad_seal = trailer.clone();
    let last = bad_seal.len() - 1;
    bad_seal[last] ^= 1;
    assert!(
        DirectSemanticSession::decode_retention_anchor_checkpoint_trailer_for_test(
            2, &bad_seal, orig, 18, 0,
        )
        .is_err()
    );

    // Fail-closed: anchor_model_generation > bank_model_generation rejected.
    assert!(
        DirectSemanticSession::decode_retention_anchor_checkpoint_trailer_for_test(
            2, &trailer, orig, 4, 0,
        )
        .is_err()
    );

    // Fail-closed: enabled without record payload rejected.
    let bad_missing = DirectSemanticSession::encode_retention_anchor_checkpoint_trailer_for_test(
        Some(0.0),
        Some(5),
        None,
    );
    assert!(
        DirectSemanticSession::decode_retention_anchor_checkpoint_trailer_for_test(
            2,
            &bad_missing,
            orig,
            5,
            0,
        )
        .is_err()
    );

    // Fail-closed: non-finite lower bound rejected.
    let bad_nan = DirectSemanticSession::encode_retention_anchor_checkpoint_trailer_for_test(
        Some(f64::NAN),
        Some(5),
        Some(&sealed),
    );
    assert!(
        DirectSemanticSession::decode_retention_anchor_checkpoint_trailer_for_test(
            2, &bad_nan, orig, 18, 0,
        )
        .is_err()
    );

    // Fail-closed: trailing bytes rejected.
    let mut trailing = trailer.clone();
    trailing.push(0);
    assert!(
        DirectSemanticSession::decode_retention_anchor_checkpoint_trailer_for_test(
            2, &trailing, orig, 18, 0,
        )
        .is_err()
    );
}
