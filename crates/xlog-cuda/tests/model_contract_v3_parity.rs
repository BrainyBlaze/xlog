use sha2::{Digest, Sha256};
use xlog_cuda::{Identity256, SemanticModelContractLayout};

fn deterministic_schema(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i.wrapping_mul(131).wrapping_add(17)) & 0xff) as u8)
        .collect()
}

fn hex(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[test]
fn model_contract_v3_matches_cuda_reference_vectors() {
    // Vectors independently computed by the CUDA C++ sha256_model_schema_v3_convergent
    // implementation in semantic_hypergraph.cuh.
    let cases = [
        (
            1usize,
            "6813330cf8cd7055a490eab5391d5372a02c1e7cedce279ea8d01b5e58125c6c",
        ),
        (
            64usize,
            "cba9113a4b7f962a5f6604a2886efb3b646934d64f3cf1e6d191a689ff45c561",
        ),
        (
            32768usize,
            "02325eca42fb33fb9c4274788d72fe33119a656ff9cf7abeb67c60f691035f2d",
        ),
        (
            32769usize,
            "d5840379c5cc4fc3444096e640f60c54b0cfe3f428fb9cfe94f541f34cf558f3",
        ),
        (
            100000usize,
            "010969a8c40a313c92ac62f7802a90bb2e2a19e9ffde4039a8f157a7fa5b08e4",
        ),
    ];

    let layout_v3 = SemanticModelContractLayout {
        schema_begin: 104,
        schema_bytes: 1,
        schema_digest_offset: 0,
        generation_offset: 32,
        identity_offset: 72,
        schema_digest_mode: 1,
    };
    let layout_v2 = SemanticModelContractLayout {
        schema_digest_mode: 0,
        ..layout_v3
    };
    let origin = Identity256::from_bytes([0x5au8; 32]);

    for (len, expected_hex) in cases {
        let schema = deterministic_schema(len);
        let d3 = layout_v3.schema_digest(&schema).expect("v3 schema digest");
        assert_eq!(hex(&d3), expected_hex, "v3 mismatch for len={len}");

        let d2 = layout_v2.schema_digest(&schema).expect("v2 schema digest");
        let sha2_ref: [u8; 32] = Sha256::digest(&schema).into();
        assert_eq!(d2, sha2_ref, "v2 must match linear SHA-256");
        assert_ne!(d2, d3, "v2 and v3 schema digests must be domain-separated");

        let id2 = layout_v2
            .model_identity(d2, 7, origin)
            .expect("v2 identity");
        let id3 = layout_v3
            .model_identity(d3, 7, origin)
            .expect("v3 identity");
        assert_ne!(id2, id3, "v2 and v3 identities must be domain-separated");
    }

    let invalid = SemanticModelContractLayout {
        schema_digest_mode: 2,
        ..layout_v3
    };
    assert!(invalid.schema_digest(&[1u8]).is_err());
    assert!(invalid.model_identity([0u8; 32], 1, origin).is_err());
    assert!(layout_v3.schema_digest(&[]).is_err());
}
