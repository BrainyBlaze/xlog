mod common;
use common::setup_provider;

use xlog_core::{ScalarType, Schema};
use xlog_cuda::{
    device_runtime::StreamId, memory::TrackedCudaSlice, type_seam::GpuScalar, CompareOp,
    CudaBuffer, CudaKernelProvider, JoinType,
};

fn id_buffer(provider: &CudaKernelProvider, rows: &[u32], live: u32) -> CudaBuffer {
    let schema = Schema::new(vec![("id".into(), ScalarType::U32)]);
    let mut buffer = provider.create_buffer_from_slice(rows, schema).unwrap();
    if live as usize != rows.len() {
        provider
            .device()
            .inner()
            .htod_sync_copy_into(&[live], buffer.num_rows_device_mut())
            .unwrap();
    }
    buffer
}

fn upload_mask(provider: &CudaKernelProvider, mask: &[u8]) -> TrackedCudaSlice<u8> {
    let mut device_mask = provider.memory().alloc::<u8>(mask.len()).unwrap();
    provider
        .htod_sync_copy_into_tracked(mask, &mut device_mask)
        .unwrap();
    device_mask
}

fn check_compacted(provider: &CudaKernelProvider, result: &CudaBuffer, expected: &[u32]) {
    let mut count = [0u32];
    provider
        .device()
        .inner()
        .dtoh_sync_copy_into(result.num_rows_device(), &mut count)
        .unwrap();
    assert_eq!(count[0] as usize, expected.len());
    assert_eq!(
        provider.download_column::<u32>(result, 0).unwrap(),
        expected
    );
}

fn assert_mask(provider: &CudaKernelProvider, mask: &TrackedCudaSlice<u8>, expected: &[u8]) {
    assert_eq!(mask.len(), expected.len());
    let mut actual = vec![0u8; expected.len()];
    provider
        .device()
        .inner()
        .dtoh_sync_copy_into(mask, &mut actual)
        .unwrap();
    assert_eq!(actual, expected);
}

fn check_scalar_comparison<T: GpuScalar>(
    provider: &CudaKernelProvider,
    stream: StreamId,
    ty: ScalarType,
    value: T,
    other: T,
) {
    // The padding equals the constant, so a capacity-only comparison
    // returns a false positive even if the device data was initialized.
    let mut input = provider
        .create_buffer_from_slice(
            &[value, other, value],
            Schema::new(vec![("value".into(), ty)]),
        )
        .unwrap();
    provider
        .htod_sync_copy_into_tracked(&[2u32], input.num_rows_device_mut())
        .unwrap();
    let mut bytes = vec![0; T::BYTE_WIDTH];
    value.to_le_bytes_into(&mut bytes);
    let before = provider.untracked_metadata_dtoh_count();
    let scalar = provider
        .compare_column_const_mask(&input, 0, CompareOp::Eq as u8, &bytes)
        .unwrap();
    let pair = provider
        .compare_column_buffers_mask(&input, &input, CompareOp::Eq as u8)
        .unwrap();
    let recorded_scalar = provider
        .compare_const_mask_recorded(&input, 0, value, CompareOp::Eq, stream)
        .unwrap();
    let recorded_pair = provider
        .compare_columns_mask_recorded::<T>(&input, 0, 0, CompareOp::Eq, stream)
        .unwrap();
    assert_eq!(provider.untracked_metadata_dtoh_count(), before);
    drop(input);
    provider
        .memory()
        .runtime()
        .unwrap()
        .stream_pool()
        .resolve(stream)
        .unwrap()
        .synchronize()
        .unwrap();
    for mask in [&scalar, &recorded_scalar] {
        assert_mask(provider, mask, &[1, 0, 0]);
    }
    for mask in [&pair, &recorded_pair] {
        assert_mask(provider, mask, &[1, 1, 0]);
    }
}

#[test]
fn scalar_comparisons_ignore_padding_on_default_and_independent_streams() {
    let Some(provider) = setup_provider() else {
        return;
    };
    let stream = provider
        .memory()
        .runtime()
        .unwrap()
        .stream_pool()
        .acquire()
        .unwrap();
    assert_ne!(stream, StreamId::DEFAULT);
    check_scalar_comparison(&provider, stream, ScalarType::Bool, true, false);
    check_scalar_comparison(&provider, stream, ScalarType::Symbol, 1u32, 2);
    check_scalar_comparison(&provider, stream, ScalarType::U32, u32::MAX, 0);
    check_scalar_comparison(&provider, stream, ScalarType::U64, u64::MAX, 0);
    check_scalar_comparison(&provider, stream, ScalarType::I32, i32::MIN, 0);
    check_scalar_comparison(&provider, stream, ScalarType::I64, i64::MIN, 0);
    check_scalar_comparison(&provider, stream, ScalarType::F32, -0.0f32, 0.0);
    check_scalar_comparison(&provider, stream, ScalarType::F64, f64::NAN, -f64::NAN);
}

fn check_fused_filter<T: GpuScalar + std::fmt::Debug + PartialEq>(
    provider: &CudaKernelProvider,
    ty: ScalarType,
    encode: impl Fn(u32) -> T,
) {
    // The final physical block has both valid rows and excluded padding.
    let values: Vec<_> = (0..777).map(|i| encode(i % 41)).collect();
    let mut input = provider
        .create_buffer_from_slice(&values, Schema::new(vec![("value".into(), ty)]))
        .unwrap();
    for live in [0u32, 31, 32, 255, 256, 257, 771, 777] {
        provider
            .htod_sync_copy_into_tracked(&[live], input.num_rows_device_mut())
            .unwrap();
        let actual = provider
            .filter(&input, 0, encode(19), CompareOp::Ge)
            .unwrap();
        let expected: Vec<_> = (0..live)
            .map(|i| i % 41)
            .filter(|v| *v >= 19)
            .map(&encode)
            .collect();
        assert_eq!(provider.download_column::<T>(&actual, 0).unwrap(), expected);
    }
}

#[test]
fn fused_comparisons_keep_prefix_offsets_across_warps_and_blocks() {
    let Some(provider) = setup_provider() else {
        return;
    };
    check_fused_filter(&provider, ScalarType::U32, |v| v);
    check_fused_filter(&provider, ScalarType::F32, |v| v as f32);
    check_fused_filter(&provider, ScalarType::F64, f64::from);
}

#[test]
fn comparison_masks_respect_both_compacted_prefixes() {
    let Some(provider) = setup_provider() else {
        return;
    };
    let empty = provider
        .create_empty_buffer(Schema::new(vec![("id".into(), ScalarType::U32)]))
        .unwrap();
    let eq = CompareOp::Eq as u8;
    assert_eq!(
        provider
            .compare_column_buffers_mask(&empty, &empty, eq)
            .unwrap()
            .len(),
        0
    );
    assert_eq!(
        provider
            .compare_column_const_mask(&empty, 0, eq, &0u32.to_le_bytes())
            .unwrap()
            .len(),
        0
    );
    for (capacity, live) in [
        (3usize, 0usize),
        (255, 1),
        (256, 255),
        (257, 256),
        (257, 257),
    ] {
        let full = id_buffer(&provider, &vec![7; capacity], capacity as u32);
        let mut expected = vec![0; capacity];
        expected[..live].fill(1);
        let keep = upload_mask(&provider, &expected);
        // Compaction writes only the selected rows. Compute Sanitizer can
        // detect reads after this prefix even when the mask is later zeroed.
        let partial = provider
            .compact_buffer_by_device_mask_counted(&full, &keep)
            .unwrap();
        assert_eq!(partial.num_rows(), capacity as u64);
        let before = provider.untracked_metadata_dtoh_count();
        let scalar = provider
            .compare_column_const_mask(&partial, 0, eq, &7u32.to_le_bytes())
            .unwrap();
        let left = provider
            .compare_column_buffers_mask(&partial, &full, eq)
            .unwrap();
        let right = provider
            .compare_column_buffers_mask(&full, &partial, eq)
            .unwrap();
        let same = provider
            .compare_columns::<u32>(&partial, 0, 0, CompareOp::Eq)
            .unwrap();
        assert_eq!(provider.untracked_metadata_dtoh_count(), before);
        for mask in [&scalar, &left, &right, &same] {
            assert_mask(&provider, mask, &expected);
        }
    }
}

#[test]
fn test_compact_device_mask_sets_device_count() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };
    let input = id_buffer(&provider, &[1, 2, 3, 4, 5], 5);
    let mask = upload_mask(&provider, &[1, 0, 1, 0, 1]);
    let result = provider
        .compact_buffer_by_device_mask_counted(&input, &mask)
        .unwrap();
    assert_eq!(result.num_rows(), 5);
    check_compacted(&provider, &result, &[1, 3, 5]);
}

#[test]
fn counted_mask_excludes_padding_at_and_beyond_the_block_boundary() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };
    for (capacity, live) in [(3usize, 2u32), (256, 255), (257, 256), (257, 0)] {
        let mut ids = vec![99u32; capacity];
        ids[0] = 10;
        ids[1] = 20;
        let input = id_buffer(&provider, &ids, live);
        let mut mask = vec![0u8; capacity];
        mask[0] = u8::from(live > 0);
        mask[capacity - 1] = 1;
        let device_mask = upload_mask(&provider, &mask);
        let before = provider.untracked_metadata_dtoh_count();
        let output = provider
            .compact_buffer_by_device_mask_counted(&input, &device_mask)
            .unwrap();
        // Full masks only need the output count, even with a cold input count.
        assert_eq!(provider.untracked_metadata_dtoh_count() - before, 1);
        assert_eq!(output.num_rows(), capacity as u64);
        check_compacted(&provider, &output, if live == 0 { &[] } else { &[10] });
    }
}

#[test]
fn device_masks_cover_live_rows_and_ignore_excess_bytes() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };
    let input = id_buffer(&provider, &[10, 20, 99], 2);
    let short = upload_mask(&provider, &[1]);
    let live = upload_mask(&provider, &[0, 1]);
    let extra = upload_mask(&provider, &[1, 0, 1, 1]);
    assert!(matches!(
        provider.filter_by_device_mask(&input, &short),
        Err(xlog_core::XlogError::Kernel(_))
    ));
    assert!(matches!(
        provider.compact_buffer_by_device_mask_counted(&input, &live),
        Err(xlog_core::XlogError::Kernel(_))
    ));
    let result = provider.filter_by_device_mask(&input, &live).unwrap();
    check_compacted(&provider, &result, &[20]);

    let full = id_buffer(&provider, &[10, 20, 30], 3);
    assert_eq!(provider.device_row_count(&full).unwrap(), 3);
    for (buffer, expected) in [(&input, &[10u32][..]), (&full, &[10, 30][..])] {
        let filtered = provider.filter_by_device_mask(buffer, &extra).unwrap();
        let counted = provider
            .compact_buffer_by_device_mask_counted(buffer, &extra)
            .unwrap();
        check_compacted(&provider, &filtered, expected);
        check_compacted(&provider, &counted, expected);
    }
}

#[test]
fn semi_and_anti_joins_accept_live_length_masks_on_padded_inputs() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };
    let left = id_buffer(&provider, &[10, 20, 99], 2);
    let right = id_buffer(&provider, &[20, 99], 2);
    let index = provider.build_join_index_v2(&right, &[0]).unwrap();
    for (kind, expected) in [(JoinType::Semi, [20]), (JoinType::Anti, [10])] {
        let direct = provider
            .hash_join_v2(&left, &right, &[0], &[0], kind)
            .unwrap();
        let indexed = provider
            .hash_join_v2_with_index(&left, &right, &[0], &[0], kind, &index, None)
            .unwrap();
        check_compacted(&provider, &direct, &expected);
        check_compacted(&provider, &indexed, &expected);
    }
}

#[test]
fn mask_scan_preserves_nonzero_counts_across_recursive_block_offsets() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    // 256 rows fill one mask block. More than 256 such blocks require a
    // further reduction of their sums before propagating the offsets.
    for n in [
        1u32, 31, 32, 33, 255, 256, 257, 65_535, 65_536, 65_537, 131_073,
    ] {
        let ids = (0..n).collect::<Vec<_>>();
        let input = id_buffer(&provider, &ids, n);
        for tail in [0u8, 255] {
            let mut mask = ids
                .iter()
                .map(|&id| [0, 2, 128, 0, 1][id as usize % 5])
                .collect::<Vec<u8>>();
            mask[n as usize - 1] = tail;
            let expected = ids
                .iter()
                .zip(&mask)
                .filter_map(|(&id, &mark)| (mark != 0).then_some(id))
                .collect::<Vec<_>>();
            let device_mask = upload_mask(&provider, &mask);
            let before = provider.untracked_metadata_dtoh_count();
            let filtered = provider
                .filter_by_device_mask(&input, &device_mask)
                .unwrap();
            assert_eq!(provider.untracked_metadata_dtoh_count() - before, 1);
            check_compacted(&provider, &filtered, &expected);
        }
    }
}
