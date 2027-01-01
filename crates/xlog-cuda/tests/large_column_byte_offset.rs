//! Regression: byte offsets in the compaction and permutation kernels are
//! computed in 64 bits.
//!
//! `compact_bytes_by_mask` (filter.cu) and `apply_permutation_bytes` (sort.cu)
//! address their input and output as `row_index * elem_size + byte`. That product
//! is a BYTE count, and it passes 2^32 as soon as one column reaches 4 GiB --
//! 2^30 rows for a 4-byte column, 2^29 rows for an 8-byte one. Computed in
//! `uint32_t` it wrapped, and the kernels then read and wrote at the wrapped
//! address. The engine returned a plausible but incomplete relation with exit
//! status 0, and a different wrong answer on every launch; nothing on stderr
//! distinguished a correct run from a broken one.
//!
//! The mask and bounded join select rows past the boundary. Distinct low
//! rows turn a wrapped read into a deterministic mismatch. The join uses a
//! 4 GiB key and an 8 GiB payload on the device with two host probes. The
//! mask case uses a 4 GiB payload plus mask and prefix storage. Set
//! `XLOG_REQUIRE_CUDA=1` to fail on unavailable hardware or allocation skips.

use xlog_core::{MemoryBudget, ScalarType, Schema};
use xlog_cuda::{CudaBuffer, CudaKernelProvider, CudaProviderBuilder};

/// 2^29 rows of `u64` is exactly 4 GiB. Every row above this index addresses
/// past the 2^32-byte mark, which is the whole point of the fixture.
const BOUNDARY_ROWS: usize = 1 << 29;
/// The rows that survive the mask. Small: the assertion is about which bytes
/// they were read from, not about volume.
const SURVIVORS: usize = 64;

fn large_budget_provider() -> Option<CudaKernelProvider> {
    CudaProviderBuilder::new(0, MemoryBudget::with_limit(16u64 * 1024 * 1024 * 1024))
        .build()
        .ok()
}

#[test]
fn compaction_reads_past_four_gibibytes() {
    let require = std::env::var("XLOG_REQUIRE_CUDA").as_deref() == Ok("1");

    let Some(provider) = large_budget_provider() else {
        assert!(
            !require,
            "XLOG_REQUIRE_CUDA=1 but no CUDA provider was available"
        );
        eprintln!("Skipping: no CUDA device");
        return;
    };

    let rows = BOUNDARY_ROWS + SURVIVORS;
    let schema = Schema::new(vec![("v".to_string(), ScalarType::U64)]);

    // value == row index, so a wrongly-sourced row names the row it came from.
    let values: Vec<u64> = (0..rows as u64).collect();
    let buffer = match provider.create_buffer_from_slice::<u64>(&values, schema) {
        Ok(buffer) => buffer,
        Err(error) => {
            assert!(
                !require,
                "XLOG_REQUIRE_CUDA=1 but the 4 GiB column would not allocate: {error}"
            );
            eprintln!("Skipping: device cannot hold a 4 GiB column: {error}");
            return;
        }
    };
    drop(values);

    let mut mask = vec![0u8; rows];
    for slot in mask[BOUNDARY_ROWS..].iter_mut() {
        *slot = 1;
    }

    let filtered = match provider.filter_by_mask(&buffer, &mask) {
        Ok(filtered) => filtered,
        Err(error) => {
            assert!(
                !require,
                "XLOG_REQUIRE_CUDA=1 but the 4 GiB compaction failed: {error}"
            );
            eprintln!("Skipping: 4 GiB compaction could not run: {error}");
            return;
        }
    };
    drop(mask);

    let got = provider
        .download_column::<u64>(&filtered, 0)
        .expect("download the compacted column");
    let expected: Vec<u64> = (BOUNDARY_ROWS as u64..rows as u64).collect();

    assert_eq!(
        got.len(),
        SURVIVORS,
        "the mask selects {SURVIVORS} rows; compaction returned {}",
        got.len()
    );
    assert_eq!(
        got, expected,
        "compaction read through a wrapped 32-bit byte offset: the surviving rows \
         were taken from the start of the column instead of from past the 4 GiB mark"
    );
}

#[test]
fn join_gathers_both_word_widths_past_four_gibibytes() {
    let require = std::env::var("XLOG_REQUIRE_CUDA").as_deref() == Ok("1");
    let Some(provider) = large_budget_provider() else {
        assert!(
            !require,
            "XLOG_REQUIRE_CUDA=1 but no CUDA provider was available"
        );
        eprintln!("Skipping: no CUDA device");
        return;
    };

    // The right side occupies just over 12 GiB on the device. Only two
    // sorted probes and their matches need to cross the host boundary.
    const HIGH: usize = 2 * BOUNDARY_ROWS;
    const ROWS: usize = HIGH + 2;
    let (Ok(mut keys), Ok(mut values)) = (
        provider.memory().alloc::<u32>(ROWS),
        provider.memory().alloc::<u64>(ROWS),
    ) else {
        assert!(
            !require,
            "XLOG_REQUIRE_CUDA=1 but the join columns would not allocate"
        );
        eprintln!("Skipping: device cannot hold the 12 GiB join input");
        return;
    };
    provider.init_indices(&mut keys, ROWS as u32).unwrap();
    // A wrapped byte offset for either payload lands on row 1.
    provider
        .device()
        .inner()
        .memset_zeros_async(&mut values)
        .unwrap();
    let probes = [(BOUNDARY_ROWS + 1) as u32, (HIGH + 1) as u32];
    let payloads = [1u64 << 63, u64::MAX];
    for (&row, &value) in probes.iter().zip(&payloads) {
        let start = row as usize;
        provider
            .htod_sync_copy_into_tracked(&[value], &mut values.slice_mut(start..start + 1))
            .unwrap();
    }

    let mut count = provider.memory().alloc::<u32>(1).unwrap();
    provider
        .htod_sync_copy_into_tracked(&[ROWS as u32], &mut count)
        .unwrap();
    let right = CudaBuffer::from_columns(
        vec![keys.into_bytes().into(), values.into_bytes().into()],
        ROWS as u64,
        count,
        Schema::new(vec![
            ("key".into(), ScalarType::U32),
            ("value".into(), ScalarType::U64),
        ]),
    );
    let left = provider
        .create_buffer_from_slice::<u32>(
            &probes,
            Schema::new(vec![("probe".into(), ScalarType::U32)]),
        )
        .unwrap();
    let joined = provider
        .sort_merge_join_v2_inner_u32_1key_bounded(&left, &right, 0, 0, probes.len())
        .unwrap();
    let left_keys = provider.download_column::<u32>(&joined, 0).unwrap();
    let right_keys = provider.download_column::<u32>(&joined, 1).unwrap();
    let values = provider.download_column::<u64>(&joined, 2).unwrap();
    assert_eq!(left_keys, right_keys);
    let mut pairs: Vec<_> = right_keys.into_iter().zip(values).collect();
    pairs.sort_unstable();
    assert_eq!(pairs, [(probes[0], payloads[0]), (probes[1], payloads[1])]);
}
