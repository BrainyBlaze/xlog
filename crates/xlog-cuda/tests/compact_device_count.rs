mod common;
use common::setup_provider;

use xlog_core::{ScalarType, Schema};
use xlog_cuda::{memory::TrackedCudaSlice, CudaBuffer, CudaKernelProvider, JoinType};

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
