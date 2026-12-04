#![cfg(feature = "semantic-policy")]

use xlog_cuda::{DirectSemanticSession, SemanticTensorLayout, SemanticTransitionReceipt};

fn bf16_kv_layout(
    role: u64,
    index: u64,
    heads: u64,
    seq_len: u64,
    head_dim: u64,
) -> SemanticTensorLayout {
    let elem = 2u64;
    let s3 = elem;
    let s2 = s3 * head_dim;
    let s1 = s2 * seq_len;
    let s0 = s1 * heads;
    SemanticTensorLayout {
        role,
        index,
        scalar_type: 5, // BF16
        element_bytes: elem,
        rank: 4,
        logical_axis: 2,
        dimensions: [1, heads, seq_len, head_dim],
        strides_bytes: [s0, s1, s2, s3],
    }
}

fn shifted_u192(n: u64, bits: u32) -> [u64; 3] {
    let mut out = [0u64; 3];
    let word = (bits / 64) as usize;
    let shift = bits % 64;
    if word < 3 {
        out[word] = n << shift;
    }
    if shift != 0 && word + 1 < 3 {
        out[word + 1] = n >> (64 - shift);
    }
    out
}

#[test]
fn prefix_kv_publication_copy_plan_splits_heads_and_zeroes_padding() {
    let heads = 2u64;
    let prefix_len = 459u64;
    let prefix_capacity = 768u64;
    let head_dim = 256u64;
    let row_bytes = (head_dim * 2) as usize;
    let head_src_bytes = (prefix_len as usize) * row_bytes;
    let head_dst_bytes = (prefix_capacity as usize) * row_bytes;
    let src_bytes = (heads as usize) * head_src_bytes;
    let dst_bytes = (heads as usize) * head_dst_bytes;
    assert_eq!(src_bytes, 470_016);
    assert_eq!(dst_bytes, 786_432);

    for role in [4u64, 5u64] {
        let src_layout = bf16_kv_layout(role, 0, heads, prefix_len, head_dim);
        let dst_layout =
            DirectSemanticSession::prefix_capacity_layout_for_test(src_layout, prefix_capacity)
                .expect("prefix capacity layout");

        let (needs_zero, chunks) = DirectSemanticSession::publication_tensor_copy_plan_for_test(
            &src_layout,
            Some(&dst_layout),
            src_bytes,
            dst_bytes,
        )
        .expect("copy plan");
        assert!(needs_zero);
        assert_eq!(
            chunks,
            vec![
                (0, 0, head_src_bytes),
                (head_src_bytes as u64, head_dst_bytes as u64, head_src_bytes),
            ]
        );

        // Simulate dirty/NaN-filled reused GPU memory (`0xFF` = BF16 NaN) and apply the plan.
        let src_buf: Vec<u8> = (0..src_bytes)
            .map(|i| ((i * 31 + 7) & 0x7f) as u8)
            .collect();
        let mut dst_buf = vec![0xffu8; dst_bytes];
        if needs_zero {
            dst_buf.fill(0);
        }
        for (src_off, dst_off, len) in chunks {
            let s = src_off as usize;
            let d = dst_off as usize;
            dst_buf[d..d + len].copy_from_slice(&src_buf[s..s + len]);
        }

        // Head 0 valid [0..459) and Head 1 valid [0..459) must match source bit-for-bit.
        assert_eq!(&dst_buf[0..head_src_bytes], &src_buf[0..head_src_bytes]);
        assert_eq!(
            &dst_buf[head_dst_bytes..head_dst_bytes + head_src_bytes],
            &src_buf[head_src_bytes..2 * head_src_bytes]
        );
        // Unused capacity padding [459..768) in both heads must be deterministic zeros.
        assert!(dst_buf[head_src_bytes..head_dst_bytes]
            .iter()
            .all(|&b| b == 0));
        assert!(dst_buf[head_dst_bytes + head_src_bytes..2 * head_dst_bytes]
            .iter()
            .all(|&b| b == 0));

        // Bounds overflow must fail closed.
        assert!(
            DirectSemanticSession::publication_tensor_copy_plan_for_test(
                &src_layout,
                Some(&dst_layout),
                src_bytes - 1,
                dst_bytes,
            )
            .is_err()
        );
        assert!(
            DirectSemanticSession::publication_tensor_copy_plan_for_test(
                &src_layout,
                Some(&dst_layout),
                src_bytes,
                dst_bytes - 1,
            )
            .is_err()
        );
    }

    // Empty prefix (`prefix_len == 0`) still zeroes destination capacity with zero copies.
    let empty_src = bf16_kv_layout(4, 0, heads, 0, head_dim);
    let empty_dst =
        DirectSemanticSession::prefix_capacity_layout_for_test(empty_src, prefix_capacity)
            .expect("empty dst");
    let (needs_zero, chunks) = DirectSemanticSession::publication_tensor_copy_plan_for_test(
        &empty_src,
        Some(&empty_dst),
        0,
        dst_bytes,
    )
    .expect("empty prefix plan");
    assert!(needs_zero);
    assert!(chunks.is_empty());

    // Model backing slab (`role == 0`) has no `storage.layouts` entry and uses one flat copy.
    let slab_layout = SemanticTensorLayout {
        role: 0,
        index: 0,
        scalar_type: 1,
        element_bytes: 1,
        rank: 1,
        logical_axis: u64::MAX,
        dimensions: [4096, 0, 0, 0],
        strides_bytes: [1, 0, 0, 0],
    };
    let (slab_zero, slab_chunks) = DirectSemanticSession::publication_tensor_copy_plan_for_test(
        &slab_layout,
        None,
        4096,
        4096,
    )
    .expect("slab plan");
    assert!(!slab_zero);
    assert_eq!(slab_chunks, vec![(0, 0, 4096)]);

    // Non-model roles without a destination layout must fail closed.
    let missing_layout = bf16_kv_layout(4, 0, heads, prefix_len, head_dim);
    assert!(
        DirectSemanticSession::publication_tensor_copy_plan_for_test(
            &missing_layout,
            None,
            src_bytes,
            dst_bytes,
        )
        .is_err()
    );
}

#[test]
fn receipt_selected_active_distinguishes_sparsemax_floor_from_active_and_singleton() {
    let make_receipt =
        |legal_count: u32, active_count: u32, p: [u64; 3], q: [u64; 3]| SemanticTransitionReceipt {
            legal_count,
            active_count,
            p,
            q,
            ..SemanticTransitionReceipt::default()
        };

    // Exact 2^-31 floor (`p == shifted(active_count, 118)`): inactive for both active_count == 1 and > 1.
    for active_count in [1u32, 3, 1024, 2048] {
        let floor = shifted_u192(u64::from(active_count), 118);
        let denom = shifted_u192(u64::from(active_count), 149);
        let on_floor = make_receipt(16, active_count, floor, denom);
        assert!(
            !DirectSemanticSession::receipt_selected_active_for_test(&on_floor),
            "floor receipt (active_count={active_count}) must report selected_active=false"
        );

        // Strictly above the floor by 1 ULP in word 0 -> active.
        let mut above_floor = floor;
        above_floor[0] = 1;
        let active_receipt = make_receipt(16, active_count, above_floor, denom);
        assert!(
            DirectSemanticSession::receipt_selected_active_for_test(&active_receipt),
            "strictly above-floor receipt (active_count={active_count}) must report selected_active=true"
        );
    }

    // Word-carry verification across the 64-bit boundary: 1024 << 118 == 1 << 128 -> w[2] == 1.
    assert_eq!(shifted_u192(1024, 118), [0, 0, 1]);
    assert_eq!(shifted_u192(1, 118), [0, 1u64 << 54, 0]);

    // Singleton legal category (`legal_count <= 1`) is always active.
    let singleton = make_receipt(1, 1, [1, 0, 0], [1, 0, 0]);
    assert!(DirectSemanticSession::receipt_selected_active_for_test(
        &singleton
    ));
    let empty = make_receipt(0, 0, [0, 0, 0], [0, 0, 0]);
    assert!(DirectSemanticSession::receipt_selected_active_for_test(
        &empty
    ));
}
