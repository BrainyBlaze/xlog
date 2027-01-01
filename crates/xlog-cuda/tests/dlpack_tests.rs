//! Tests for DLPack export (zero-copy interop)

mod common;
use common::setup_provider;

use xlog_core::{ScalarType, Schema};
use xlog_cuda::{dlpack, CudaBuffer, CudaKernelProvider};

fn device_row_count(
    provider: &CudaKernelProvider,
    rows: u32,
) -> xlog_cuda::memory::TrackedCudaSlice<u32> {
    let mut d_num_rows = provider.memory().alloc::<u32>(1).expect("alloc");
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&[rows], &mut d_num_rows)
        .expect("htod row count");
    d_num_rows
}

fn buffer_with_row_cap(
    provider: &CudaKernelProvider,
    data: &[u32],
    row_cap: u64,
    logical_rows: u32,
    schema: Schema,
) -> CudaBuffer {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &value in data {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    let mut col = provider.memory().alloc::<u8>(bytes.len()).expect("alloc");
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&bytes, &mut col)
        .expect("htod data");

    CudaBuffer::from_columns(
        vec![col.into()],
        row_cap,
        device_row_count(provider, logical_rows),
        schema,
    )
}

#[test]
fn native_projection_shares_the_live_count_and_selected_columns() {
    let Some(provider) = setup_provider() else {
        return;
    };
    let schema = Schema::new(vec![
        ("a".into(), ScalarType::U32),
        ("b".into(), ScalarType::U32),
    ]);
    let mut source = provider
        .create_buffer_from_u32_columns(&[&[7, 9, 0], &[11, 12, 0]], schema)
        .unwrap();
    let pointers = [0, 1].map(|i| *source.column(i).unwrap().device_ptr());
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&[2_u32], source.num_rows_device_mut())
        .unwrap();
    let count_ptr = *source.num_rows_device().device_ptr();
    assert_eq!(provider.validated_logical_row_count(&source).unwrap(), 2);
    let table = provider.to_dlpack_table(source);
    let projected = Schema::new(vec![
        ("right".into(), ScalarType::I32),
        ("left".into(), ScalarType::U32),
        ("again".into(), ScalarType::Symbol),
    ]);
    let before = provider.untracked_metadata_dtoh_count();
    let bytes = provider.memory().allocated_bytes();
    let view = provider
        .from_dlpack_table_with_schema(projected.clone(), &table, &[1, 0, 1])
        .unwrap();
    let unary = table.retain_owned_column(0).unwrap();
    assert_eq!(provider.untracked_metadata_dtoh_count(), before);
    assert_eq!(provider.memory().allocated_bytes(), bytes);
    drop(table);
    assert_eq!(view.schema(), &projected);
    assert_eq!(view.num_rows(), 3);
    for (i, index) in [1, 0, 1].into_iter().enumerate() {
        assert_eq!(*view.column(i).unwrap().device_ptr(), pointers[index]);
    }
    for buffer in [&view, &unary] {
        assert_eq!(*buffer.num_rows_device().device_ptr(), count_ptr);
        assert_eq!(buffer.cached_row_count(), None);
        assert!(!buffer.canonical_full_row_set_certified());
        assert_eq!(provider.validated_logical_row_count(buffer).unwrap(), 2);
    }
    assert_eq!(provider.download_column::<u32>(&view, 1).unwrap(), [7, 9]);
}

#[test]
fn native_nullary_input_retains_truth_and_rejects_foreign_counts() {
    let Some(provider) = setup_provider() else {
        return;
    };
    let Some(other) = setup_provider() else {
        return;
    };
    let schema = Schema::new(vec![]);
    for rows in [0, 1] {
        let input =
            CudaBuffer::from_columns(vec![], 1, device_row_count(&provider, rows), schema.clone());
        let table = provider.to_dlpack_table(input);
        let before = provider.untracked_metadata_dtoh_count();
        let view = provider
            .from_dlpack_table_with_schema(schema.clone(), &table, &[])
            .unwrap();
        assert_eq!(provider.untracked_metadata_dtoh_count(), before);
        assert_eq!(view.arity(), 0);
        assert_eq!(
            provider.validated_logical_row_count(&view).unwrap(),
            rows as usize
        );
        assert!(other
            .from_dlpack_table_with_schema(schema.clone(), &table, &[])
            .is_err());
        let relabeled = other.to_dlpack_table(view);
        assert!(other
            .from_dlpack_table_with_schema(schema.clone(), &relabeled, &[])
            .is_err());
    }
}

#[test]
fn native_projection_rejects_invalid_layouts_and_external_storage() {
    let Some(provider) = setup_provider() else {
        return;
    };
    let schema = Schema::new(vec![("id".into(), ScalarType::U32)]);
    let table =
        provider.to_dlpack_table(buffer_with_row_cap(&provider, &[7], 1, 1, schema.clone()));
    let import =
        |table, cols: &[usize]| provider.from_dlpack_table_with_schema(schema.clone(), table, cols);
    assert!(import(&table, &[]).is_err());
    assert!(import(&table, &[1]).is_err());
    let wrong = Schema::new(vec![("id".into(), ScalarType::F32)]);
    assert!(provider
        .from_dlpack_table_with_schema(wrong, &table, &[0])
        .is_err());
    let short =
        provider.to_dlpack_table(buffer_with_row_cap(&provider, &[7], 2, 1, schema.clone()));
    assert!(import(&short, &[0]).is_err());
    let external = provider
        .from_dlpack_tensors(vec![table.column(0).unwrap()])
        .unwrap();
    let external = provider.to_dlpack_table(external);
    assert!(import(&external, &[0]).is_err());
}

#[test]
fn test_export_u32_column_to_dlpack() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    let schema = Schema::new(vec![("id".to_string(), ScalarType::U32)]);
    let ids: Vec<u32> = vec![1, 2, 3, 4, 5];

    let buffer = provider
        .create_buffer_from_slices(&[bytemuck::cast_slice(&ids)], schema)
        .unwrap();

    let table = provider.to_dlpack_table(buffer);
    let tensor = table.column(0).unwrap();

    let ptr = tensor.as_ptr();
    assert!(!ptr.is_null());

    // SAFETY: ptr is owned by DlpackManagedTensor for the duration of this test.
    let managed = unsafe { &*ptr };
    assert_eq!(managed.dl_tensor.device.device_type, dlpack::K_DLCUDA);
    assert_eq!(managed.dl_tensor.device.device_id, 0);
    assert_eq!(managed.dl_tensor.ndim, 1);
    assert!(!managed.dl_tensor.shape.is_null());

    // SAFETY: shape points to a 1-element array allocated in DlpackCtx.
    let shape0 = unsafe { *managed.dl_tensor.shape };
    assert_eq!(shape0, 5);

    assert_eq!(managed.dl_tensor.dtype.code, dlpack::K_DLUINT);
    assert_eq!(managed.dl_tensor.dtype.bits, 32);
    assert_eq!(managed.dl_tensor.dtype.lanes, 1);
    assert_eq!(managed.dl_tensor.byte_offset, 0);
    assert!(!managed.dl_tensor.data.is_null());
}

#[test]
fn test_roundtrip_import_u32_column_from_dlpack_zero_copy() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    let schema = Schema::new(vec![("id".to_string(), ScalarType::U32)]);
    let ids: Vec<u32> = vec![10, 20, 30, 40, 50];

    let buffer = provider
        .create_buffer_from_slices(&[bytemuck::cast_slice(&ids)], schema.clone())
        .unwrap();

    let table = provider.to_dlpack_table(buffer);
    let tensor = table.column(0).unwrap();

    let raw_ptr = tensor.as_ptr();
    assert!(!raw_ptr.is_null());

    // Import takes ownership of the tensor (no device↔host copy).
    let imported = provider
        .from_dlpack_tensors_with_schema(schema, vec![tensor])
        .unwrap();

    assert_eq!(imported.num_rows(), ids.len() as u64);

    // The imported column should point to the same device pointer as the DLPack tensor.
    // SAFETY: memory layout is guaranteed by the DLPack specification; pointer is valid for the tensor lifetime
    let dl_data_ptr = unsafe {
        let managed = &*raw_ptr;
        let base = managed.dl_tensor.data as usize;
        base + managed.dl_tensor.byte_offset as usize
    } as u64;
    let imported_ptr = *imported.column(0).unwrap().device_ptr();
    assert_eq!(imported_ptr as u64, dl_data_ptr);

    // Verify contents.
    let got = provider.download_column::<u32>(&imported, 0).unwrap();
    assert_eq!(got, ids);
}

#[test]
fn test_export_dlpack_shape_uses_logical_device_row_count() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    let schema = Schema::new(vec![("id".to_string(), ScalarType::U32)]);
    let buffer = buffer_with_row_cap(&provider, &[10, 20, 99, 100], 4, 2, schema);

    let table = provider.to_dlpack_table(buffer);
    let tensor = table.column(0).unwrap();

    // SAFETY: tensor.as_ptr() is non-null; dl_tensor.shape points to valid C array per DLPack specification
    let shape0 = unsafe { *(*tensor.as_ptr()).dl_tensor.shape };
    assert_eq!(shape0, 2);
}

#[test]
fn test_export_dlpack_rejects_logical_rows_above_row_cap() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    let schema = Schema::new(vec![("id".to_string(), ScalarType::U32)]);
    let buffer = buffer_with_row_cap(&provider, &[10, 20, 30, 40], 2, 4, schema);

    let table = provider.to_dlpack_table(buffer);
    let err = match table.column(0) {
        Ok(_) => panic!("logical rows above row_cap must fail"),
        Err(err) => err,
    };
    assert!(
        format!("{err}").contains("Logical row count 4 exceeds row capacity 2"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_export_dlpack_cold_row_count_increments_untracked_metadata_counter() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    let schema = Schema::new(vec![("id".to_string(), ScalarType::U32)]);
    let buffer = buffer_with_row_cap(&provider, &[10, 20, 99, 100], 4, 2, schema);

    provider.reset_untracked_metadata_dtoh_count();
    let table = provider.to_dlpack_table(buffer);

    let first = table.column(0).unwrap();
    // SAFETY: first.as_ptr() is non-null and shape points to a valid 1-element array.
    let shape0 = unsafe { *(*first.as_ptr()).dl_tensor.shape };
    assert_eq!(shape0, 2);
    assert_eq!(provider.untracked_metadata_dtoh_count(), 1);

    // Subsequent export uses the cached row count without another metadata D2H.
    let second = table.column(0).unwrap();
    // SAFETY: second.as_ptr() is non-null and shape points to a valid 1-element array.
    let shape1 = unsafe { *(*second.as_ptr()).dl_tensor.shape };
    assert_eq!(shape1, 2);
    assert_eq!(provider.untracked_metadata_dtoh_count(), 1);
}

#[test]
fn test_export_dlpack_capacity_and_device_count_for_stream_zero_metadata_dtoh() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    let schema = Schema::new(vec![("id".to_string(), ScalarType::U32)]);
    let buffer = buffer_with_row_cap(&provider, &[10, 20, 99, 100], 4, 2, schema);
    let expected_col_ptr = *buffer.column(0).unwrap().device_ptr();
    let expected_count_ptr = *buffer.num_rows_device().device_ptr();
    let same_stream = provider.device().inner().stream().cu_stream() as u64;

    provider.reset_untracked_metadata_dtoh_count();
    provider.reset_deterministic_d2h_violations();
    provider.enable_strict_deterministic_d2h();

    let table = provider.to_dlpack_table(buffer);
    let col_same = table.column_capacity_for_stream(0, same_stream).unwrap();
    let count_same = table
        .logical_row_count_tensor_for_stream(same_stream)
        .unwrap();
    // Legacy default stream handle (0) exercises cross-stream CUDA event handoff.
    let col_default = table.column_capacity_for_stream(0, 0).unwrap();
    let count_default = table.logical_row_count_tensor_for_stream(0).unwrap();

    provider.disable_strict_deterministic_d2h();
    assert_eq!(provider.untracked_metadata_dtoh_count(), 0);
    assert_eq!(provider.deterministic_d2h_violation_count(), 0);

    for tensor in [&col_same, &col_default] {
        // SAFETY: tensor.as_ptr() is owned for the duration of this test.
        let managed = unsafe { &*tensor.as_ptr() };
        let shape0 = unsafe { *managed.dl_tensor.shape };
        assert_eq!(shape0, 4);
        assert_eq!(managed.dl_tensor.data as u64, expected_col_ptr);
    }

    for tensor in [&count_same, &count_default] {
        // SAFETY: tensor.as_ptr() is owned for the duration of this test.
        let managed = unsafe { &*tensor.as_ptr() };
        let shape0 = unsafe { *managed.dl_tensor.shape };
        assert_eq!(shape0, 1);
        assert_eq!(managed.dl_tensor.dtype.code, dlpack::K_DLUINT);
        assert_eq!(managed.dl_tensor.dtype.bits, 32);
        assert_eq!(managed.dl_tensor.data as u64, expected_count_ptr);
    }

    // Verify the exported device-count tensor actually holds logical row count 2.
    let count_schema = Schema::new(vec![("n".to_string(), ScalarType::U32)]);
    let imported_count = provider
        .from_dlpack_tensors_with_schema(count_schema, vec![count_default])
        .unwrap();
    let host_count = provider.download_column::<u32>(&imported_count, 0).unwrap();
    assert_eq!(host_count, vec![2]);
}

#[test]
fn test_export_dlpack_column_for_stream_preserves_zero_dtoh_when_cached() {
    let Some(provider) = setup_provider() else {
        eprintln!("Skipping: no CUDA device");
        return;
    };

    let schema = Schema::new(vec![("id".to_string(), ScalarType::U32)]);
    let ids: Vec<u32> = vec![11, 22, 33, 44, 55];
    let buffer = provider
        .create_buffer_from_slices(&[bytemuck::cast_slice(&ids)], schema.clone())
        .unwrap();

    provider.reset_untracked_metadata_dtoh_count();
    let table = provider.to_dlpack_table(buffer);
    let tensor = table.column_for_stream(0, 0).unwrap();
    assert_eq!(provider.untracked_metadata_dtoh_count(), 0);

    // SAFETY: tensor.as_ptr() is owned for the duration of this test.
    let shape0 = unsafe { *(*tensor.as_ptr()).dl_tensor.shape };
    assert_eq!(shape0, 5);

    let imported = provider
        .from_dlpack_tensors_with_schema(schema, vec![tensor])
        .unwrap();
    let got = provider.download_column::<u32>(&imported, 0).unwrap();
    assert_eq!(got, ids);
}
