mod common;
use common::setup_provider;
use xlog_core::{ScalarType, Schema};
use xlog_cuda::JoinType;

#[test]
fn test_pack_keys_gpu_wide_keys_no_host_transfers() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    let schema = Schema::new(vec![
        ("a".to_string(), ScalarType::U32),
        ("b".to_string(), ScalarType::U32),
        ("c".to_string(), ScalarType::U32),
        ("d".to_string(), ScalarType::U32),
        ("e".to_string(), ScalarType::U32),
    ]);

    let a = vec![1u32, 2, 3];
    let b = vec![4u32, 5, 6];
    let c = vec![7u32, 8, 9];
    let d = vec![10u32, 11, 12];
    let e = vec![13u32, 14, 15];

    let buffer = provider
        .create_buffer_from_u32_columns(&[&a, &b, &c, &d, &e], schema)
        .unwrap();

    provider.reset_host_transfer_stats();

    let index = provider
        .build_join_index_v2(&buffer, &[0, 1, 2, 3, 4])
        .unwrap();
    assert!(index.estimated_bytes() > 0);

    let stats = provider.host_transfer_stats();
    assert_eq!(
        stats.dtoh_bytes, 0,
        "unexpected device-to-host transfers during GPU key packing: {} bytes",
        stats.dtoh_bytes
    );
    assert_eq!(
        stats.htod_bytes, 0,
        "unexpected key packing upload: {stats:?}"
    );
    assert_eq!(stats.htod_calls, 0);
    assert_eq!(stats.dtoh_calls, 0);
}

#[test]
fn test_pack_keys_gpu_common_path_no_host_transfers() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    let schema = Schema::new(vec![
        ("a".to_string(), ScalarType::U32),
        ("b".to_string(), ScalarType::U32),
    ]);

    let a = vec![1u32, 2, 3, 4];
    let b = vec![10u32, 20, 30, 40];
    let buffer = provider
        .create_buffer_from_u32_columns(&[&a, &b], schema)
        .unwrap();

    provider.reset_host_transfer_stats();

    let index = provider.build_join_index_v2(&buffer, &[0, 1]).unwrap();
    assert!(index.estimated_bytes() > 0);

    let stats = provider.host_transfer_stats();
    assert_eq!(
        stats.dtoh_bytes, 0,
        "unexpected device-to-host transfer during common GPU key packing: {:?}",
        stats
    );
    assert_eq!(
        stats.htod_bytes, 0,
        "unexpected host-to-device transfer during common GPU key packing: {:?}",
        stats
    );
}

#[test]
fn wide_mixed_type_keys_preserve_tail_columns_without_transfers() {
    let Some(provider) = setup_provider() else {
        return;
    };
    for key_count in [1usize, 4, 5, 8, 9, 17] {
        let make_columns = |tail: [u64; 3], payload: [u32; 3]| {
            let mut columns = Vec::new();
            let mut schema = Vec::new();
            for column in 0..key_count {
                let wide = column % 2 == 1;
                schema.push((
                    format!("key_{column}"),
                    if wide {
                        ScalarType::U64
                    } else {
                        ScalarType::U32
                    },
                ));
                let values = if column + 1 == key_count {
                    tail
                } else {
                    [column as u64 + 13; 3]
                };
                columns.push(if wide {
                    values
                        .into_iter()
                        .flat_map(|v| (v << 40).to_le_bytes())
                        .collect::<Vec<_>>()
                } else {
                    values
                        .into_iter()
                        .flat_map(|v| (v as u32).to_le_bytes())
                        .collect::<Vec<_>>()
                });
            }
            schema.push(("payload".into(), ScalarType::U32));
            columns.push(payload.into_iter().flat_map(u32::to_le_bytes).collect());
            (columns, Schema::new(schema))
        };
        let (left_columns, left_schema) = make_columns([0, 1, 2], [10, 20, 30]);
        let (right_columns, right_schema) = make_columns([2, 0, 3], [100, 200, 300]);
        let left = provider
            .create_buffer_from_slices(
                &left_columns.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                left_schema,
            )
            .unwrap();
        let right = provider
            .create_buffer_from_slices(
                &right_columns.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                right_schema,
            )
            .unwrap();
        let keys = (0..key_count).collect::<Vec<_>>();
        provider.reset_host_transfer_stats();
        let result = provider
            .hash_join_v2(&left, &right, &keys, &keys, JoinType::Inner)
            .unwrap();
        let stats = provider.host_transfer_stats();
        assert_eq!(
            (stats.htod_bytes, stats.htod_calls),
            (0, 0),
            "{key_count} keys: {stats:?}"
        );
        assert_eq!(
            (stats.dtoh_bytes, stats.dtoh_calls),
            (0, 0),
            "{key_count} keys: {stats:?}"
        );

        // Export happens after the measured join, and checks the paired payloads.
        let left_values = provider.download_column::<u32>(&result, key_count).unwrap();
        let right_values = provider
            .download_column::<u32>(&result, 2 * key_count + 1)
            .unwrap();
        let mut pairs = left_values
            .into_iter()
            .zip(right_values)
            .collect::<Vec<_>>();
        pairs.sort_unstable();
        assert_eq!(pairs, [(10, 200), (30, 100)], "{key_count} keys");
    }
}

#[test]
fn pack_csr_on_stream_covers_unsorted_canonical_padded_empty_and_oob_without_d2h() {
    use xlog_cuda::device_runtime::StreamId;
    use xlog_cuda::{CudaBuffer, DeviceCsrMatrix};

    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };
    let runtime = provider
        .memory()
        .runtime()
        .expect("canonical provider must have a device runtime");
    let stream_id = runtime
        .stream_pool()
        .acquire()
        .expect("acquire non-default pooled stream");
    assert_ne!(stream_id, StreamId::DEFAULT);

    let sync_and_read_u32 = |slice: &xlog_cuda::memory::TrackedCudaSlice<u32>| -> Vec<u32> {
        runtime
            .stream_pool()
            .resolve(stream_id)
            .expect("resolve stream")
            .synchronize()
            .expect("sync stream");
        let mut host = vec![0u32; slice.len()];
        if !host.is_empty() {
            provider
                .device()
                .inner()
                .dtoh_sync_copy_into(slice, &mut host)
                .expect("dtoh u32");
        }
        host
    };
    let sync_and_read_f32 = |slice: &xlog_cuda::memory::TrackedCudaSlice<f32>| -> Vec<f32> {
        runtime
            .stream_pool()
            .resolve(stream_id)
            .expect("resolve stream")
            .synchronize()
            .expect("sync stream");
        let mut host = vec![0.0f32; slice.len()];
        if !host.is_empty() {
            provider
                .device()
                .inner()
                .dtoh_sync_copy_into(slice, &mut host)
                .expect("dtoh f32");
        }
        host
    };

    let run_zero_d2h = |buf: &CudaBuffer,
                        num_rows: u32,
                        row_col: usize,
                        col_col: usize,
                        weight_col: Option<usize>|
     -> DeviceCsrMatrix {
        provider.reset_host_transfer_stats();
        provider.reset_untracked_metadata_dtoh_count();
        provider.reset_deterministic_d2h_violations();
        provider.enable_strict_deterministic_d2h();
        let res =
            provider.pack_csr_on_stream(buf, num_rows, row_col, col_col, weight_col, stream_id);
        provider.disable_strict_deterministic_d2h();
        let csr = res.expect("pack_csr_on_stream should succeed");
        let stats = provider.host_transfer_stats();
        assert_eq!((stats.dtoh_calls, stats.dtoh_bytes), (0, 0), "{stats:?}");
        assert_eq!((stats.htod_calls, stats.htod_bytes), (0, 0), "{stats:?}");
        assert_eq!(provider.untracked_metadata_dtoh_count(), 0);
        assert_eq!(provider.deterministic_d2h_violation_count(), 0);
        csr
    };

    // 1. Unsorted weighted edges with empty leading/middle/trailing rows and multi-edge rows.
    let weighted_schema = Schema::new(vec![
        ("row".to_string(), ScalarType::U32),
        ("col".to_string(), ScalarType::U32),
        ("weight".to_string(), ScalarType::F32),
    ]);
    let rows_1: Vec<u8> = [3u32, 1, 3, 1, 1]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let cols_1: Vec<u8> = [4u32, 9, 0, 2, 5]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let weights_1: Vec<u8> = [0.75f32, 3.5, 0.25, 1.5, 2.5]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let unsorted_buf = provider
        .create_buffer_from_slices(&[&rows_1, &cols_1, &weights_1], weighted_schema.clone())
        .expect("upload unsorted weighted edges");
    let csr_1 = run_zero_d2h(&unsorted_buf, 6, 0, 1, Some(2));
    assert_eq!(sync_and_read_u32(&csr_1.d_num_edges), vec![5]);
    assert_eq!(sync_and_read_u32(&csr_1.d_row_out_of_bounds), vec![0]);
    assert_eq!(
        sync_and_read_u32(&csr_1.row_offsets),
        vec![0, 0, 3, 3, 5, 5, 5]
    );
    assert_eq!(sync_and_read_u32(&csr_1.col_indices), vec![2, 5, 9, 0, 4]);
    assert_eq!(
        sync_and_read_f32(csr_1.weights.as_ref().expect("weights")),
        vec![1.5, 2.5, 3.5, 0.25, 0.75]
    );

    // 2. Canonically certified buffer takes the zero-copy fast path (no sort, no column copy).
    let sorted_rows: Vec<u8> = [0u32, 1, 1, 3]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let sorted_cols: Vec<u8> = [2u32, 1, 5, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let sorted_weights: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut canonical_buf = provider
        .create_buffer_from_slices(
            &[&sorted_rows, &sorted_cols, &sorted_weights],
            weighted_schema,
        )
        .expect("upload canonical weighted edges");
    canonical_buf.certify_canonical_full_row_set();
    let csr_2 = run_zero_d2h(&canonical_buf, 4, 0, 1, Some(2));
    assert_eq!(
        csr_2.col_indices.device_ptr_value(),
        *canonical_buf.column(1).expect("col 1").device_ptr(),
        "canonical fast path must shallow-retain col_indices without D2D copy"
    );
    assert_eq!(
        csr_2.weights.as_ref().expect("weights").device_ptr_value(),
        *canonical_buf.column(2).expect("col 2").device_ptr(),
        "canonical fast path must shallow-retain weights without D2D copy"
    );
    assert_eq!(sync_and_read_u32(&csr_2.row_offsets), vec![0, 1, 3, 3, 4]);
    assert_eq!(sync_and_read_u32(&csr_2.d_row_out_of_bounds), vec![0]);

    // 3. Over-allocated padded buffer: row_cap=8, d_num_rows=3, garbage OOB rows in tail [3..8).
    let pair_schema = Schema::new(vec![
        ("row".to_string(), ScalarType::U32),
        ("col".to_string(), ScalarType::U32),
    ]);
    let pad_rows: Vec<u8> = [1u32, 0, 1, 999, 999, 999, 999, 999]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let pad_cols: Vec<u8> = [4u32, 7, 1, 888, 888, 888, 888, 888]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let mut col0 = provider.memory().alloc::<u8>(pad_rows.len()).unwrap();
    let mut col1 = provider.memory().alloc::<u8>(pad_cols.len()).unwrap();
    let mut d_num_rows = provider.memory().alloc::<u32>(1).unwrap();
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&pad_rows, &mut col0)
        .unwrap();
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&pad_cols, &mut col1)
        .unwrap();
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&[3u32], &mut d_num_rows)
        .unwrap();
    let padded_buf = CudaBuffer::from_columns(
        vec![col0.into(), col1.into()],
        8,
        d_num_rows,
        pair_schema.clone(),
    );
    let csr_3 = run_zero_d2h(&padded_buf, 3, 0, 1, None);
    assert_eq!(sync_and_read_u32(&csr_3.d_num_edges), vec![3]);
    assert_eq!(sync_and_read_u32(&csr_3.d_row_out_of_bounds), vec![0]);
    assert_eq!(sync_and_read_u32(&csr_3.row_offsets), vec![0, 1, 3, 3]);
    assert_eq!(&sync_and_read_u32(&csr_3.col_indices)[..3], &[7, 1, 4]);

    // 4. Empty buffer (zero capacity) produces all-zero row_offsets without error or D2H.
    let empty_buf = provider
        .create_empty_buffer(pair_schema.clone())
        .expect("empty buffer");
    let csr_4 = run_zero_d2h(&empty_buf, 4, 0, 1, None);
    assert_eq!(sync_and_read_u32(&csr_4.d_num_edges), vec![0]);
    assert_eq!(sync_and_read_u32(&csr_4.d_row_out_of_bounds), vec![0]);
    assert_eq!(sync_and_read_u32(&csr_4.row_offsets), vec![0, 0, 0, 0, 0]);

    // 5. Out-of-range row sets fail-closed FLAG_ROW_OUT_OF_BOUNDS while keeping valid prefix.
    let oob_buf = provider
        .create_buffer_from_u32_columns(&[&[1u32, 7, 2], &[10u32, 20, 30]], pair_schema.clone())
        .expect("oob buffer");
    let csr_5 = run_zero_d2h(&oob_buf, 5, 0, 1, None);
    assert_eq!(sync_and_read_u32(&csr_5.d_num_edges), vec![3]);
    assert_eq!(
        sync_and_read_u32(&csr_5.d_row_out_of_bounds),
        vec![DeviceCsrMatrix::FLAG_ROW_OUT_OF_BOUNDS]
    );
    assert_eq!(
        sync_and_read_u32(&csr_5.row_offsets),
        vec![0, 0, 1, 2, 2, 2]
    );

    // 6. Malformed zero-capacity buffer with nonzero device count (row_cap=0, d_num_rows=[1])
    //    must clamp output d_num_edges to 0, set FLAG_COUNT_EXCEEDS_CAPACITY, and leave input untouched.
    let mut bad_zero_cnt = provider.memory().alloc::<u32>(1).unwrap();
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&[1u32], &mut bad_zero_cnt)
        .unwrap();
    let bad_zero_buf = CudaBuffer::from_columns(
        vec![
            provider.memory().alloc::<u8>(0).unwrap().into(),
            provider.memory().alloc::<u8>(0).unwrap().into(),
        ],
        0,
        bad_zero_cnt,
        pair_schema.clone(),
    );
    let csr_6 = run_zero_d2h(&bad_zero_buf, 4, 0, 1, None);
    assert_eq!(sync_and_read_u32(&csr_6.d_num_edges), vec![0]);
    assert_eq!(
        sync_and_read_u32(&csr_6.d_row_out_of_bounds),
        vec![DeviceCsrMatrix::FLAG_COUNT_EXCEEDS_CAPACITY]
    );
    assert_eq!(sync_and_read_u32(&csr_6.row_offsets), vec![0, 0, 0, 0, 0]);
    assert_eq!(sync_and_read_u32(bad_zero_buf.num_rows_device()), vec![1]);

    // 7. Malformed positive-capacity overflow (row_cap=2, d_num_rows=[5]) must clamp output
    //    d_num_edges to 2, set FLAG_COUNT_EXCEEDS_CAPACITY, and leave input count untouched.
    let pos_rows: Vec<u8> = [2u32, 0].into_iter().flat_map(u32::to_le_bytes).collect();
    let pos_cols: Vec<u8> = [9u32, 3].into_iter().flat_map(u32::to_le_bytes).collect();
    let mut pos_c0 = provider.memory().alloc::<u8>(pos_rows.len()).unwrap();
    let mut pos_c1 = provider.memory().alloc::<u8>(pos_cols.len()).unwrap();
    let mut pos_cnt = provider.memory().alloc::<u32>(1).unwrap();
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&pos_rows, &mut pos_c0)
        .unwrap();
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&pos_cols, &mut pos_c1)
        .unwrap();
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&[5u32], &mut pos_cnt)
        .unwrap();
    let bad_pos_buf = CudaBuffer::from_columns(
        vec![pos_c0.into(), pos_c1.into()],
        2,
        pos_cnt,
        pair_schema.clone(),
    );
    let csr_7 = run_zero_d2h(&bad_pos_buf, 4, 0, 1, None);
    assert_eq!(sync_and_read_u32(&csr_7.d_num_edges), vec![2]);
    assert_eq!(
        sync_and_read_u32(&csr_7.d_row_out_of_bounds),
        vec![DeviceCsrMatrix::FLAG_COUNT_EXCEEDS_CAPACITY]
    );
    assert_eq!(sync_and_read_u32(&csr_7.row_offsets), vec![0, 1, 1, 2, 2]);
    assert_eq!(sync_and_read_u32(&csr_7.col_indices), vec![3, 9]);
    assert_eq!(sync_and_read_u32(bad_pos_buf.num_rows_device()), vec![5]);

    // 8. Host fail-closed validation rejects wrong num_rows_device len and short column bytes.
    let bad_len_cnt = provider.memory().alloc::<u32>(2).unwrap();
    let bad_len_buf = CudaBuffer::from_columns(
        vec![
            provider.memory().alloc::<u8>(0).unwrap().into(),
            provider.memory().alloc::<u8>(0).unwrap().into(),
        ],
        0,
        bad_len_cnt,
        pair_schema.clone(),
    );
    assert!(provider
        .pack_csr_on_stream(&bad_len_buf, 4, 0, 1, None, stream_id)
        .is_err());

    let short_col_cnt = provider.memory().alloc::<u32>(1).unwrap();
    let short_col_buf = CudaBuffer::from_columns(
        vec![
            provider.memory().alloc::<u8>(4).unwrap().into(),
            provider.memory().alloc::<u8>(8).unwrap().into(),
        ],
        2,
        short_col_cnt,
        pair_schema,
    );
    assert!(provider
        .pack_csr_on_stream(&short_col_buf, 4, 0, 1, None, stream_id)
        .is_err());
}
