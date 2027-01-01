// XLOG GPU Key Packing Kernels
// GPU-side key packing for multi-column joins
// Eliminates host roundtrips by performing all key packing on device

#include <cstdint>

// FNV-1a hash constants (same as join.cu for consistency)
#define FNV_OFFSET 0xcbf29ce484222325ULL
#define FNV_PRIME  0x100000001b3ULL

/**
 * Pack multiple columns into row-major byte array.
 *
 * This kernel takes up to 4 separate column buffers and packs them into
 * a contiguous row-major output buffer. Each thread processes one row.
 * Column data is assumed to be stored contiguously (element N of column C
 * is at offset N * col_sizes[C]).
 *
 * @param col0 First column data buffer (or nullptr if num_cols < 1)
 * @param col1 Second column data buffer (or nullptr if num_cols < 2)
 * @param col2 Third column data buffer (or nullptr if num_cols < 3)
 * @param col3 Fourth column data buffer (or nullptr if num_cols < 4)
 * @param col_sizes Size in bytes of each column element (array of num_cols entries)
 * @param num_cols Number of columns to pack (1-4)
 * @param num_rows Number of rows to process
 * @param row_size Total size of packed row in bytes (sum of col_sizes)
 * @param packed_output Output buffer for packed rows (row_size * num_rows bytes)
 *
 * @note Precondition: All column pointers from col0 to col(num_cols-1) MUST be non-null.
 *       Passing nullptr for an in-range column results in undefined behavior.
 */
extern "C" __global__ void pack_keys(
    const uint8_t* __restrict__ col0,
    const uint8_t* __restrict__ col1,
    const uint8_t* __restrict__ col2,
    const uint8_t* __restrict__ col3,
    const uint32_t* __restrict__ col_sizes,
    uint32_t num_cols,
    uint32_t num_rows,
    uint32_t row_size,
    uint8_t* __restrict__ packed_output
) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    uint8_t* out_row = packed_output + (uint64_t)row * row_size;
    uint32_t offset = 0;

    // Unrolled for up to 4 key columns (common case for multi-column joins)
    // Loop unrolling provides better instruction-level parallelism
    if (num_cols >= 1 && col0 != nullptr) {
        uint32_t sz = col_sizes[0];
        const uint8_t* col_data = col0 + (uint64_t)row * sz;
        for (uint32_t i = 0; i < sz; i++) {
            out_row[offset + i] = col_data[i];
        }
        offset += sz;
    }
    if (num_cols >= 2 && col1 != nullptr) {
        uint32_t sz = col_sizes[1];
        const uint8_t* col_data = col1 + (uint64_t)row * sz;
        for (uint32_t i = 0; i < sz; i++) {
            out_row[offset + i] = col_data[i];
        }
        offset += sz;
    }
    if (num_cols >= 3 && col2 != nullptr) {
        uint32_t sz = col_sizes[2];
        const uint8_t* col_data = col2 + (uint64_t)row * sz;
        for (uint32_t i = 0; i < sz; i++) {
            out_row[offset + i] = col_data[i];
        }
        offset += sz;
    }
    if (num_cols >= 4 && col3 != nullptr) {
        uint32_t sz = col_sizes[3];
        const uint8_t* col_data = col3 + (uint64_t)row * sz;
        for (uint32_t i = 0; i < sz; i++) {
            out_row[offset + i] = col_data[i];
        }
        offset += sz;
    }
}

/**
 * Compute FNV-1a hash from packed keys.
 *
 * This kernel hashes already-packed key data. Each thread processes one row.
 * Useful when packed keys are reused (e.g., stored for later comparison).
 *
 * @param packed_keys Input packed key data (row_size * num_rows bytes)
 * @param row_size Size of each packed row in bytes
 * @param num_rows Number of rows to hash
 * @param hashes Output hash values (one uint64_t per row)
 */
extern "C" __global__ void hash_packed_keys(
    const uint8_t* __restrict__ packed_keys,
    uint32_t row_size,
    uint32_t num_rows,
    uint64_t* __restrict__ hashes
) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    const uint8_t* key = packed_keys + (uint64_t)row * row_size;
    uint64_t hash = FNV_OFFSET;

    for (uint32_t i = 0; i < row_size; i++) {
        hash ^= key[i];
        hash *= FNV_PRIME;
    }

    hashes[row] = hash;
}

/**
 * Fused pack + hash in single pass (better cache utilization).
 *
 * This kernel combines packing and hashing into a single pass over the data.
 * Benefits:
 * - Reduced memory traffic (each byte is read once, not stored then re-read)
 * - Better L1/L2 cache utilization
 * - Single kernel launch instead of two
 *
 * Use this kernel when you need both packed output and hashes.
 * If you only need hashes without packed output, consider using
 * compute_composite_hash from join.cu instead.
 *
 * @param col0 First column data buffer (or nullptr if num_cols < 1)
 * @param col1 Second column data buffer (or nullptr if num_cols < 2)
 * @param col2 Third column data buffer (or nullptr if num_cols < 3)
 * @param col3 Fourth column data buffer (or nullptr if num_cols < 4)
 * @param packed_col_sizes Four 16-bit element sizes packed little-endian
 *        into one 64-bit scalar. This avoids a hot-path H2D metadata upload.
 * @param num_cols Number of columns to pack (1-4)
 * @param num_rows Number of rows to process
 * @param row_size Total size of packed row in bytes
 * @param row_offset Byte offset for this chunk within each row. Zero initializes
 *        the hash; later chunks continue it. Launch chunks in column order on
 *        the same stream, with offsets that cover each row exactly once.
 * @param packed_output Output buffer for packed rows
 * @param hashes Output hash values (one uint64_t per row)
 *
 * @note Precondition: All column pointers from col0 to col(num_cols-1) MUST be non-null.
 *       Passing nullptr for an in-range column results in undefined behavior.
 */
extern "C" __global__ void pack_and_hash_keys(
    const uint8_t* __restrict__ col0,
    const uint8_t* __restrict__ col1,
    const uint8_t* __restrict__ col2,
    const uint8_t* __restrict__ col3,
    uint64_t packed_col_sizes,
    uint32_t num_cols,
    uint32_t num_rows,
    uint32_t row_size,
    uint32_t row_offset,
    uint8_t* __restrict__ packed_output,
    uint64_t* __restrict__ hashes
) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    uint8_t* out_row = packed_output + (uint64_t)row * row_size;
    uint64_t hash = row_offset == 0 ? FNV_OFFSET : hashes[row];
    uint32_t offset = row_offset;
    uint32_t col0_size = (uint32_t)(packed_col_sizes & 0xffffULL);
    uint32_t col1_size = (uint32_t)((packed_col_sizes >> 16) & 0xffffULL);
    uint32_t col2_size = (uint32_t)((packed_col_sizes >> 32) & 0xffffULL);
    uint32_t col3_size = (uint32_t)((packed_col_sizes >> 48) & 0xffffULL);

    // Pack and hash simultaneously - each byte is processed exactly once
    if (num_cols >= 1 && col0 != nullptr) {
        uint32_t sz = col0_size;
        const uint8_t* col_data = col0 + (uint64_t)row * sz;
        for (uint32_t i = 0; i < sz; i++) {
            uint8_t b = col_data[i];
            out_row[offset + i] = b;
            hash ^= b;
            hash *= FNV_PRIME;
        }
        offset += sz;
    }
    if (num_cols >= 2 && col1 != nullptr) {
        uint32_t sz = col1_size;
        const uint8_t* col_data = col1 + (uint64_t)row * sz;
        for (uint32_t i = 0; i < sz; i++) {
            uint8_t b = col_data[i];
            out_row[offset + i] = b;
            hash ^= b;
            hash *= FNV_PRIME;
        }
        offset += sz;
    }
    if (num_cols >= 3 && col2 != nullptr) {
        uint32_t sz = col2_size;
        const uint8_t* col_data = col2 + (uint64_t)row * sz;
        for (uint32_t i = 0; i < sz; i++) {
            uint8_t b = col_data[i];
            out_row[offset + i] = b;
            hash ^= b;
            hash *= FNV_PRIME;
        }
        offset += sz;
    }
    if (num_cols >= 4 && col3 != nullptr) {
        uint32_t sz = col3_size;
        const uint8_t* col_data = col3 + (uint64_t)row * sz;
        for (uint32_t i = 0; i < sz; i++) {
            uint8_t b = col_data[i];
            out_row[offset + i] = b;
            hash ^= b;
            hash *= FNV_PRIME;
        }
        offset += sz;
    }

    hashes[row] = hash;
}

// Pack u8 bools (0/1) into Arrow-compatible bitmap (LSB-first).
extern "C" __global__ void pack_bools_to_bitmap(
    const uint8_t* __restrict__ input,
    uint32_t num_rows,
    uint8_t* __restrict__ out_bitmap
) {
    uint32_t byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t num_bytes = (num_rows + 7u) >> 3;
    if (byte_idx >= num_bytes) {
        return;
    }

    uint32_t base = byte_idx << 3;
    uint8_t byte = 0;
    #pragma unroll
    for (uint32_t b = 0; b < 8; b++) {
        uint32_t idx = base + b;
        if (idx < num_rows) {
            uint8_t v = input[idx] != 0 ? 1u : 0u;
            byte |= (uint8_t)(v << b);
        }
    }
    out_bitmap[byte_idx] = byte;
}

/**
 * Vectorized pack for 8-byte aligned columns (optimized path).
 *
 * When all column sizes are multiples of 8 bytes and properly aligned,
 * this kernel uses 64-bit loads/stores for significantly higher throughput.
 * Falls back to byte-by-byte copy for any partial (non-8-byte) portions.
 *
 * @param col0 First column data buffer (8-byte aligned, or nullptr)
 * @param col1 Second column data buffer (8-byte aligned, or nullptr)
 * @param col2 Third column data buffer (8-byte aligned, or nullptr)
 * @param col3 Fourth column data buffer (8-byte aligned, or nullptr)
 * @param col_sizes Size in bytes of each column element (all should be multiple of 8)
 * @param num_cols Number of columns to pack (1-4)
 * @param num_rows Number of rows to process
 * @param row_size Total size of packed row in bytes (should be multiple of 8)
 * @param packed_output Output buffer for packed rows (8-byte aligned)
 *
 * @note ALIGNMENT REQUIREMENTS: All column data buffers (col0-col3) MUST be 8-byte aligned.
 *       The packed_output buffer MUST also be 8-byte aligned. Caller is responsible for
 *       ensuring alignment. Misaligned pointers result in undefined behavior on GPU.
 * @note Precondition: All column pointers from col0 to col(num_cols-1) MUST be non-null.
 *       Passing nullptr for an in-range column results in undefined behavior.
 */
extern "C" __global__ void pack_keys_aligned(
    const uint8_t* __restrict__ col0,
    const uint8_t* __restrict__ col1,
    const uint8_t* __restrict__ col2,
    const uint8_t* __restrict__ col3,
    const uint32_t* __restrict__ col_sizes,
    uint32_t num_cols,
    uint32_t num_rows,
    uint32_t row_size,
    uint8_t* __restrict__ packed_output
) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    uint8_t* out_row = packed_output + (uint64_t)row * row_size;
    uint32_t offset = 0;

    // Process each column with vectorized loads where possible
    if (num_cols >= 1 && col0 != nullptr) {
        uint32_t sz = col_sizes[0];
        const uint8_t* col_data = col0 + (uint64_t)row * sz;

        // Copy 8 bytes at a time
        uint32_t i = 0;
        for (; i + 8 <= sz; i += 8) {
            *((uint64_t*)(out_row + offset + i)) = *((const uint64_t*)(col_data + i));
        }
        // Handle remainder
        for (; i < sz; i++) {
            out_row[offset + i] = col_data[i];
        }
        offset += sz;
    }
    if (num_cols >= 2 && col1 != nullptr) {
        uint32_t sz = col_sizes[1];
        const uint8_t* col_data = col1 + (uint64_t)row * sz;

        uint32_t i = 0;
        for (; i + 8 <= sz; i += 8) {
            *((uint64_t*)(out_row + offset + i)) = *((const uint64_t*)(col_data + i));
        }
        for (; i < sz; i++) {
            out_row[offset + i] = col_data[i];
        }
        offset += sz;
    }
    if (num_cols >= 3 && col2 != nullptr) {
        uint32_t sz = col_sizes[2];
        const uint8_t* col_data = col2 + (uint64_t)row * sz;

        uint32_t i = 0;
        for (; i + 8 <= sz; i += 8) {
            *((uint64_t*)(out_row + offset + i)) = *((const uint64_t*)(col_data + i));
        }
        for (; i < sz; i++) {
            out_row[offset + i] = col_data[i];
        }
        offset += sz;
    }
    if (num_cols >= 4 && col3 != nullptr) {
        uint32_t sz = col_sizes[3];
        const uint8_t* col_data = col3 + (uint64_t)row * sz;

        uint32_t i = 0;
        for (; i + 8 <= sz; i += 8) {
            *((uint64_t*)(out_row + offset + i)) = *((const uint64_t*)(col_data + i));
        }
        for (; i < sz; i++) {
            out_row[offset + i] = col_data[i];
        }
        offset += sz;
    }
}

/**
 * Unpack single column from packed row data.
 *
 * Extracts one column's data from row-major packed storage back into
 * column-major format. Useful for projection after joins.
 *
 * @param packed_input Input packed row data
 * @param row_size Total size of each packed row in bytes
 * @param col_offset Byte offset of target column within packed row
 * @param col_size Size of target column in bytes
 * @param num_rows Number of rows to process
 * @param col_output Output buffer for extracted column data
 */
extern "C" __global__ void unpack_column(
    const uint8_t* __restrict__ packed_input,
    uint32_t row_size,
    uint32_t col_offset,
    uint32_t col_size,
    uint32_t num_rows,
    uint8_t* __restrict__ col_output
) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    const uint8_t* src = packed_input + (uint64_t)row * row_size + col_offset;
    uint8_t* dst = col_output + (uint64_t)row * col_size;

    for (uint32_t i = 0; i < col_size; i++) {
        dst[i] = src[i];
    }
}

/**
 * Unpack single column with device-resident row count.
 *
 * Uses capacity_rows for grid bounds and a device-resident row count to
 * avoid host-side sizing.
 */
extern "C" __global__ void unpack_column_counted(
    const uint8_t* __restrict__ packed_input,
    uint32_t row_size,
    uint32_t col_offset,
    uint32_t col_size,
    const uint32_t* __restrict__ num_rows,
    uint32_t capacity_rows,
    uint8_t* __restrict__ col_output
) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= capacity_rows) return;
    if (row >= num_rows[0]) return;

    const uint8_t* src = packed_input + (uint64_t)row * row_size + col_offset;
    uint8_t* dst = col_output + (uint64_t)row * col_size;

    for (uint32_t i = 0; i < col_size; i++) {
        dst[i] = src[i];
    }
}

// Packed rows may start at any byte alignment, even when the allocation is
// aligned. Only use word copies when both row addresses satisfy that alignment.
__device__ __forceinline__ void copy_packed_row(
    const uint8_t* src,
    uint8_t* dst,
    uint32_t row_size
) {
    const uintptr_t addresses = reinterpret_cast<uintptr_t>(src)
        | reinterpret_cast<uintptr_t>(dst);
    uint32_t i = 0;
    if ((addresses & 7) == 0) {
        for (; row_size - i >= 8; i += 8) {
            *reinterpret_cast<uint64_t*>(dst + i) =
                *reinterpret_cast<const uint64_t*>(src + i);
        }
    }
    if ((addresses & 3) == 0) {
        for (; row_size - i >= 4; i += 4) {
            *reinterpret_cast<uint32_t*>(dst + i) =
                *reinterpret_cast<const uint32_t*>(src + i);
        }
    }
    for (; i < row_size; i++) {
        dst[i] = src[i];
    }
}

/**
 * Gather rows from packed data based on index array.
 *
 * Given an array of row indices, copies those rows from source packed
 * data to destination. Useful for materializing join results.
 *
 * @param src_packed Source packed row data
 * @param row_size Size of each packed row in bytes
 * @param indices Array of row indices to gather
 * @param num_indices Number of indices (output row count)
 * @param dst_packed Output buffer for gathered rows
 */
extern "C" __global__ void gather_packed_rows(
    const uint8_t* __restrict__ src_packed,
    uint32_t row_size,
    const uint32_t* __restrict__ indices,
    uint32_t num_indices,
    uint8_t* __restrict__ dst_packed
) {
    uint32_t out_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_row >= num_indices) return;

    uint32_t src_row = indices[out_row];
    const uint8_t* src = src_packed + (uint64_t)src_row * row_size;
    uint8_t* dst = dst_packed + (uint64_t)out_row * row_size;

    copy_packed_row(src, dst, row_size);
}

/**
 * Gather rows with device-resident row count.
 *
 * Uses capacity_rows for grid bounds and a device-resident row count to
 * avoid host-side sizing.
 */
extern "C" __global__ void gather_packed_rows_counted(
    const uint8_t* __restrict__ src_packed,
    uint32_t row_size,
    const uint32_t* __restrict__ indices,
    const uint32_t* __restrict__ num_rows,
    uint32_t capacity_rows,
    uint8_t* __restrict__ dst_packed
) {
    uint32_t out_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_row >= capacity_rows) return;
    if (out_row >= num_rows[0]) return;

    uint32_t src_row = indices[out_row];
    const uint8_t* src = src_packed + (uint64_t)src_row * row_size;
    uint8_t* dst = dst_packed + (uint64_t)out_row * row_size;

    copy_packed_row(src, dst, row_size);
}

/**
 * Scatter write: distribute packed rows to non-contiguous output positions.
 *
 * Inverse of gather - writes source rows to specified output positions.
 * Useful for join output where left/right side rows interleave.
 *
 * @param src_packed Source packed row data
 * @param row_size Size of each packed row in bytes
 * @param output_indices Array specifying output position for each input row
 * @param num_rows Number of rows to scatter
 * @param max_output_rows Maximum valid output row index + 1 (bounds check limit)
 * @param dst_packed Output buffer (must be pre-allocated to hold max_output_rows rows)
 */
extern "C" __global__ void scatter_packed_rows(
    const uint8_t* __restrict__ src_packed,
    uint32_t row_size,
    const uint32_t* __restrict__ output_indices,
    uint32_t num_rows,
    uint32_t max_output_rows,
    uint8_t* __restrict__ dst_packed
) {
    uint32_t src_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (src_row >= num_rows) return;

    uint32_t dst_row = output_indices[src_row];
    if (dst_row >= max_output_rows) return;  // Bounds check to prevent buffer overflow

    const uint8_t* src = src_packed + (uint64_t)src_row * row_size;
    uint8_t* dst = dst_packed + (uint64_t)dst_row * row_size;

    copy_packed_row(src, dst, row_size);
}

/**
 * Compare packed keys for equality (used in merge joins, sorting validation).
 *
 * Compares two packed key arrays element-by-element and outputs comparison result.
 * Result is -1 if a < b, 0 if a == b, 1 if a > b (lexicographic comparison).
 *
 * @param packed_a First packed key array
 * @param packed_b Second packed key array
 * @param row_size Size of each packed row in bytes
 * @param num_rows Number of rows to compare
 * @param results Output comparison results (-1, 0, or 1 per row)
 */
extern "C" __global__ void compare_packed_keys(
    const uint8_t* __restrict__ packed_a,
    const uint8_t* __restrict__ packed_b,
    uint32_t row_size,
    uint32_t num_rows,
    int8_t* __restrict__ results
) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    const uint8_t* a = packed_a + (uint64_t)row * row_size;
    const uint8_t* b = packed_b + (uint64_t)row * row_size;

    for (uint32_t i = 0; i < row_size; i++) {
        if (a[i] < b[i]) {
            results[row] = -1;
            return;
        }
        if (a[i] > b[i]) {
            results[row] = 1;
            return;
        }
    }
    results[row] = 0;
}

/**
 * Build CSR row_offsets[0..=num_rows] from ascending-sorted u32 row indices
 * using the device-resident logical edge count num_rows_device[0].
 *
 * Zero D2H transfers, zero host synchronization, zero atomics, zero shared
 * memory. Each thread computes lower_bound(sorted_rows[0..actual], r) where
 * actual = min(num_rows_device[0], row_cap).
 *
 * Thread r == num_rows writes:
 *   - out_num_edges[0] = actual (always <= row_cap; input count is never mutated)
 *   - out_of_bounds_flag[0] bitmask:
 *       0 = valid (raw_count <= row_cap and all logical rows < num_rows)
 *       bit 0 (1u) = at least one logical row index >= num_rows
 *       bit 1 (2u) = raw device count num_rows_device[0] > row_cap
 */
extern "C" __global__ void pack_csr_row_offsets_u32(
    const uint32_t* __restrict__ sorted_rows,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t num_rows,
    uint32_t* __restrict__ row_offsets,
    uint32_t* __restrict__ out_num_edges,
    uint32_t* __restrict__ out_of_bounds_flag
) {
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r > num_rows) return;

    uint32_t raw_count = num_rows_device[0];
    bool count_overflow = (raw_count > row_cap);
    uint32_t actual = count_overflow ? row_cap : raw_count;

    if (r == num_rows) {
        if (out_num_edges != nullptr) {
            out_num_edges[0] = actual;
        }
        if (out_of_bounds_flag != nullptr) {
            uint32_t flags = 0u;
            if (actual > 0u && sorted_rows[actual - 1u] >= num_rows) {
                flags |= 1u;
            }
            if (count_overflow) {
                flags |= 2u;
            }
            out_of_bounds_flag[0] = flags;
        }
    }

    uint32_t lo = 0u;
    uint32_t hi = actual;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (sorted_rows[mid] < r) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    row_offsets[r] = lo;
}

__device__ __forceinline__ uint32_t lower_bound_batched_u32(
    const uint32_t* __restrict__ sorted_batches,
    const uint32_t* __restrict__ sorted_rows,
    uint32_t actual,
    uint32_t target_batch,
    uint32_t target_row
) {
    uint32_t lo = 0u;
    uint32_t hi = actual;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t b = sorted_batches[mid];
        if (b < target_batch || (b == target_batch && sorted_rows[mid] < target_row)) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ void record_batched_csr_terminal_flags(
    const uint32_t* __restrict__ sorted_batches,
    uint32_t actual,
    uint32_t num_batches,
    bool count_overflow,
    uint32_t* __restrict__ out_num_edges,
    uint32_t* __restrict__ out_of_bounds_flag
) {
    if (out_num_edges != nullptr) {
        out_num_edges[0] = actual;
    }
    if (out_of_bounds_flag == nullptr) return;
    uint32_t flags = 0u;
    if (actual > 0u && (num_batches == 0u || sorted_batches[actual - 1u] >= num_batches)) {
        flags |= 1u;
    }
    if (count_overflow) {
        flags |= 2u;
    }
    if (flags != 0u) {
        atomicOr(out_of_bounds_flag, flags);
    }
}

/**
 * Build row-grouped batched CSR row_offsets[0..=num_batches * rows_per_batch]
 * from lexicographically ascending (sorted_batches, sorted_rows) pairs using the
 * device-resident logical edge count num_rows_device[0]. Column indices are
 * left unshifted by the caller.
 *
 * `packed_dims` encodes `(uint64_t)num_batches | ((uint64_t)rows_per_batch << 32)`.
 * Caller must zero-initialize `out_of_bounds_flag[0]` on the launch stream before
 * invoking this kernel.
 *
 * out_of_bounds_flag[0] bitmask:
 *   0       = valid (raw_count <= row_cap, all batch < num_batches, all row < rows_per_batch)
 *   bit 0   = at least one logical edge has batch >= num_batches or row >= rows_per_batch
 *   bit 1   = raw device count num_rows_device[0] > row_cap
 */
extern "C" __global__ void pack_batched_csr_row_offsets_u32(
    const uint32_t* __restrict__ sorted_batches,
    const uint32_t* __restrict__ sorted_rows,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint64_t packed_dims,
    uint32_t* __restrict__ row_offsets,
    uint32_t* __restrict__ out_num_edges,
    uint32_t* __restrict__ out_of_bounds_flag
) {
    uint32_t num_batches = (uint32_t)(packed_dims & 0xffffffffULL);
    uint32_t rows_per_batch = (uint32_t)(packed_dims >> 32);
    uint32_t total_rows = num_batches * rows_per_batch;
    uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g > total_rows) return;

    uint32_t raw_count = num_rows_device[0];
    bool count_overflow = (raw_count > row_cap);
    uint32_t actual = count_overflow ? row_cap : raw_count;

    if (total_rows == 0u) {
        row_offsets[0] = 0u;
        record_batched_csr_terminal_flags(
            sorted_batches, actual, 0u, count_overflow, out_num_edges, out_of_bounds_flag
        );
        return;
    }

    uint32_t target_batch = g / rows_per_batch;
    uint32_t target_row = g % rows_per_batch;
    uint32_t pos = lower_bound_batched_u32(
        sorted_batches, sorted_rows, actual, target_batch, target_row
    );
    row_offsets[g] = pos;

    if (g > 0u && target_row == 0u && actual > 0u && out_of_bounds_flag != nullptr) {
        uint32_t valid_end = lower_bound_batched_u32(
            sorted_batches, sorted_rows, actual, target_batch - 1u, rows_per_batch
        );
        if (valid_end < pos) {
            atomicOr(out_of_bounds_flag, 1u);
        }
    }

    if (g == total_rows) {
        record_batched_csr_terminal_flags(
            sorted_batches, actual, num_batches, count_overflow, out_num_edges, out_of_bounds_flag
        );
    }
}

/**
 * Scatter reverse-mode gradients from packed CSR edge order back to original
 * input edge order using the permutation recorded during CSR packing.
 *
 * For logical edge k < actual = min(num_edges_device[0], edge_capacity):
 *   dst = has_permutation ? orig_edge_indices[k] : k
 *   if (dst < actual) grad_input_weights[dst] = grad_csr_weights[k]
 * For unused padded positions k in [actual, edge_capacity):
 *   grad_input_weights[k] = 0.0f
 */
extern "C" __global__ void scatter_csr_weights_vjp_f32(
    const float* __restrict__ grad_csr_weights,
    const uint32_t* __restrict__ orig_edge_indices,
    const uint32_t* __restrict__ num_edges_device,
    uint32_t edge_capacity,
    uint32_t has_permutation,
    float* __restrict__ grad_input_weights
) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= edge_capacity) return;

    uint32_t actual = num_edges_device[0];
    if (actual > edge_capacity) {
        actual = edge_capacity;
    }

    if (k >= actual) {
        grad_input_weights[k] = 0.0f;
        return;
    }

    uint32_t dst = has_permutation ? orig_edge_indices[k] : k;
    if (dst < actual) {
        grad_input_weights[dst] = grad_csr_weights[k];
    }
}
