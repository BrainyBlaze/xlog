//! Probe both sorted set-difference searches across the signed-index limit.
//! The right column occupies 8 GiB plus four bytes, all generated on device.
use xlog_core::{MemoryBudget, ScalarType, Schema};
use xlog_cuda::{CudaBuffer, CudaProviderBuilder};

#[test]
fn difference_probes_both_sides_of_the_signed_index_limit() {
    const ROWS: u32 = (1 << 31) + 1;
    let required = std::env::var("XLOG_REQUIRE_CUDA").as_deref() == Ok("1");
    let provider = match CudaProviderBuilder::new(0, MemoryBudget::with_limit(16 << 30)).build() {
        Ok(provider) => provider,
        Err(error) if !required => {
            eprintln!("CUDA unavailable, skipping large difference test ({error})");
            return;
        }
        Err(error) => panic!("CUDA required for large difference test ({error})"),
    };
    let mut keys = match provider.memory().alloc::<u32>(ROWS as usize) {
        Ok(keys) => keys,
        Err(error) if !required => {
            eprintln!("Insufficient memory for the right column ({error})");
            return;
        }
        Err(error) => panic!("Required right column allocation failed ({error})"),
    };
    provider.init_indices(&mut keys, ROWS).unwrap();
    let mut count = provider.memory().alloc::<u32>(1).unwrap();
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&[ROWS], &mut count)
        .unwrap();
    let schema = |ty| Schema::new(vec![("key".into(), ty)]);
    let mut right = CudaBuffer::from_columns(
        vec![keys.into_bytes().into()],
        u64::from(ROWS),
        count,
        schema(ScalarType::Symbol),
    );
    let probes = [0u32, 1, ROWS - 1, ROWS, u32::MAX - 1];
    // Symbol uses the typed comparator over exactly the same ordered u32 bits.
    for ty in [ScalarType::Symbol, ScalarType::U32] {
        right.set_schema(schema(ty));
        right.certify_canonical_col0_strictly_ascending();
        let mut left = provider
            .create_buffer_from_u32_columns(&[&probes], schema(ty))
            .unwrap();
        left.certify_canonical_col0_strictly_ascending();
        let reads = provider.untracked_metadata_dtoh_count();
        let result = provider.diff_full_row(&left, &right).unwrap();
        assert_eq!(provider.untracked_metadata_dtoh_count(), reads);
        assert!(result.canonical_col0_strictly_ascending());
        assert_eq!(
            provider.download_column::<u32>(&result, 0).unwrap(),
            &probes[3..]
        );
    }
}
