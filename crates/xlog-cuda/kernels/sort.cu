// kernels/sort.cu
#include <cstdint>
#include "totalorder.cuh"
#include "warp_primitives.cuh"

/**
 * GPU Radix Sort Kernels
 *
 * Implements a 4-bit radix sort for uint32 keys with associated indices.
 *
 * Algorithm Overview:
 * - Uses 8 passes (32 bits / 4 bits per pass = 8 passes)
 * - Each pass: warp-aggregated histogram -> parallel digit prefix sum ->
 *   warp-cooperative O(1) stable rank computation -> scatter
 *
 * IMPORTANT: This is a STABLE sort. Elements with the same digit retain
 * their relative input order. This is required for radix sort correctness.
 */

#define BLOCK_SIZE 256
#define RADIX_BITS 4
#define RADIX_SIZE (1 << RADIX_BITS)  // 16 buckets

/**
 * Compute histogram of radix digits for current pass using warp-private
 * shared histograms (__match_any_sync) with zero shared-memory atomics.
 *
 * Output layout is digit-major for efficient per-digit prefix scans:
 *   histograms[digit * grid_size + block] = count
 */
extern "C" __global__ void radix_histogram(
    const uint32_t* __restrict__ keys,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t* __restrict__ histograms,  // [RADIX_SIZE * grid_size] (digit-major)
    uint32_t shift
) {
    __shared__ uint32_t warp_hist[32][RADIX_SIZE];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_id = tid >> 5;
    const uint32_t num_warps = (blockDim.x + 31u) >> 5;
    const uint32_t active = __activemask();

    if (lane < RADIX_SIZE) {
        warp_hist[warp_id][lane] = 0u;
    }
    __syncwarp(active);

    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    bool valid = (gid < actual);
    uint32_t digit = valid ? ((keys[gid] >> shift) & (RADIX_SIZE - 1u)) : 0u;

    uint32_t valid_mask = __ballot_sync(active, valid);
    uint32_t peers = __match_any_sync(active, valid ? digit : 0xffffffffu) & valid_mask;
    uint32_t leader = valid ? (uint32_t)(__ffs((int)peers) - 1) : 32u;
    if (valid && lane == leader) {
        warp_hist[warp_id][digit] = (uint32_t)__popc(peers);
    }
    __syncthreads();

    if (tid < RADIX_SIZE) {
        uint32_t total = 0u;
        for (uint32_t w = 0u; w < num_warps; w++) {
            total += warp_hist[w][tid];
        }
        histograms[tid * gridDim.x + blockIdx.x] = total;
    }
}

/**
 * Compute global digit prefix sums (exclusive) for the current pass.
 *
 * prefix_sums[d] = sum_{k<d} total_count[k]
 *
 * Parallelizes the reduction across 16 coalesced threads per digit when
 * launched with >= 256 threads (falls back to 1 thread per digit otherwise).
 */
extern "C" __global__ void compute_digit_prefix_sums(
    const uint32_t* __restrict__ histograms,  // [RADIX_SIZE * grid_size] (digit-major)
    uint32_t grid_size,
    uint32_t* __restrict__ prefix_sums        // [RADIX_SIZE]
) {
    __shared__ uint32_t totals[RADIX_SIZE];
    const uint32_t tid = threadIdx.x;

    if (blockDim.x >= 256u) {
        if (tid < 256u) {
            const uint32_t digit = tid >> 4;   // 0..15
            const uint32_t sub = tid & 15u;    // 0..15
            const uint32_t base = digit * grid_size;
            uint32_t sum = 0u;
            for (uint32_t b = sub; b < grid_size; b += 16u) {
                sum += histograms[base + b];
            }
            // Reduce within each 16-lane half-warp (lanes 0..15 and 16..31).
#pragma unroll
            for (uint32_t offset = 8u; offset > 0u; offset >>= 1) {
                sum += __shfl_down_sync(0xffffffffu, sum, offset, 16);
            }
            if (sub == 0u) {
                totals[digit] = sum;
            }
        }
    } else if (tid < RADIX_SIZE) {
        uint32_t sum = 0u;
        const uint32_t base = tid * grid_size;
        for (uint32_t b = 0u; b < grid_size; b++) {
            sum += histograms[base + b];
        }
        totals[tid] = sum;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t running = 0u;
        for (uint32_t d = 0u; d < RADIX_SIZE; d++) {
            uint32_t t = totals[d];
            prefix_sums[d] = running;
            running += t;
        }
    }
}

/**
 * Fused global digit prefix sums AND in-place per-digit exclusive block offset
 * scan for grids up to 256 blocks (<= 65,536 rows). Replaces 1 prefix launch +
 * 16 per-digit scan launches with one single-block kernel launch per pass.
 */
extern "C" __global__ void compute_digit_prefix_sums_and_block_offsets(
    uint32_t* __restrict__ histograms,  // [RADIX_SIZE * grid_size] (digit-major, scanned in-place)
    uint32_t grid_size,
    uint32_t* __restrict__ prefix_sums  // [RADIX_SIZE]
) {
    __shared__ uint32_t totals[RADIX_SIZE];
    const uint32_t tid = threadIdx.x;

    if (tid < RADIX_SIZE) {
        const uint32_t base = tid * grid_size;
        uint32_t running = 0u;
        for (uint32_t b = 0u; b < grid_size; b++) {
            uint32_t count = histograms[base + b];
            histograms[base + b] = running;
            running += count;
        }
        totals[tid] = running;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t running = 0u;
        for (uint32_t d = 0u; d < RADIX_SIZE; d++) {
            uint32_t t = totals[d];
            prefix_sums[d] = running;
            running += t;
        }
    }
}

/**
 * Compute per-element stable ranks within each digit group using
 * __match_any_sync intra-warp popcount + exclusive prefix across warp
 * histograms (O(1) per thread instead of O(BLOCK_SIZE)).
 */
extern "C" __global__ void compute_ranks(
    const uint32_t* __restrict__ keys,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t* __restrict__ ranks,
    uint32_t shift
) {
    __shared__ uint32_t warp_hist[32][RADIX_SIZE];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_id = tid >> 5;
    const uint32_t num_warps = (blockDim.x + 31u) >> 5;
    const uint32_t active = __activemask();

    if (lane < RADIX_SIZE) {
        warp_hist[warp_id][lane] = 0u;
    }
    __syncwarp(active);

    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    bool valid = (gid < actual);
    uint32_t my_digit = valid ? ((keys[gid] >> shift) & (RADIX_SIZE - 1u)) : 0u;

    uint32_t valid_mask = __ballot_sync(active, valid);
    uint32_t peers = __match_any_sync(active, valid ? my_digit : 0xffffffffu) & valid_mask;
    uint32_t in_warp_rank = valid ? (uint32_t)__popc(peers & ((1u << lane) - 1u)) : 0u;
    if (valid && in_warp_rank == 0u) {
        warp_hist[warp_id][my_digit] = (uint32_t)__popc(peers);
    }
    __syncthreads();

    if (tid < RADIX_SIZE) {
        uint32_t running = 0u;
        for (uint32_t w = 0u; w < num_warps; w++) {
            uint32_t c = warp_hist[w][tid];
            warp_hist[w][tid] = running;
            running += c;
        }
    }
    __syncthreads();

    if (valid) {
        ranks[gid] = warp_hist[warp_id][my_digit] + in_warp_rank;
    }
}

/**
 * Stable scatter using pre-computed ranks.
 * Each element's output position = global_prefix[digit] + block_offset[digit] + rank
 */
extern "C" __global__ void radix_scatter_stable(
    const uint32_t* __restrict__ keys_in,
    const uint32_t* __restrict__ indices_in,
    const uint32_t* __restrict__ ranks,
    uint32_t* __restrict__ keys_out,
    uint32_t* __restrict__ indices_out,
    const uint32_t* __restrict__ prefix_sums,     // [RADIX_SIZE] global prefix sums
    const uint32_t* __restrict__ block_offsets,   // [RADIX_SIZE * grid_size] digit-major, exclusive offsets
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t shift
) {
    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= actual) return;

    uint32_t key = keys_in[gid];
    uint32_t digit = (key >> shift) & (RADIX_SIZE - 1);
    uint32_t rank = ranks[gid];

    // Precomputed exclusive offset of this block within the digit group.
    uint32_t grid_size = gridDim.x;
    uint32_t block_offset = block_offsets[digit * grid_size + blockIdx.x];

    // Final position = global prefix + block offset + rank within block
    uint32_t pos = prefix_sums[digit] + block_offset + rank;

    keys_out[pos] = key;
    indices_out[pos] = indices_in[gid];
}

/**
 * Legacy scatter using atomics (unstable, kept for reference).
 * WARNING: This kernel is NOT stable and should not be used.
 */
extern "C" __global__ void radix_scatter(
    const uint32_t* __restrict__ keys_in,
    const uint32_t* __restrict__ indices_in,
    uint32_t* __restrict__ keys_out,
    uint32_t* __restrict__ indices_out,
    const uint32_t* __restrict__ prefix_sums,
    uint32_t* __restrict__ local_offsets,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t shift
) {
    __shared__ uint32_t local_prefix[RADIX_SIZE];

    if (threadIdx.x < RADIX_SIZE) {
        local_prefix[threadIdx.x] = prefix_sums[threadIdx.x];
        for (uint32_t b = 0; b < blockIdx.x; b++) {
            local_prefix[threadIdx.x] += local_offsets[b * RADIX_SIZE + threadIdx.x];
        }
    }
    __syncthreads();

    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < actual) {
        uint32_t key = keys_in[gid];
        uint32_t digit = (key >> shift) & (RADIX_SIZE - 1);
        uint32_t pos = atomicAdd(&local_prefix[digit], 1);
        keys_out[pos] = key;
        indices_out[pos] = indices_in[gid];
    }
}

/** Initialize identity permutation: indices[i] = i */
extern "C" __global__ void init_indices(
    uint32_t* __restrict__ indices,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    if (gid < actual) {
        indices[gid] = gid;
    }
}

/** Apply permutation to reorder a uint32 column: output[i] = input[perm[i]] */
extern "C" __global__ void apply_permutation_u32(
    const uint32_t* __restrict__ input,
    uint32_t* __restrict__ output,
    const uint32_t* __restrict__ permutation,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    if (gid < actual) {
        output[gid] = input[permutation[gid]];
    }
}

/** Apply permutation to reorder byte arrays of any element size */
extern "C" __global__ void apply_permutation_bytes(
    const uint8_t* __restrict__ input,
    uint8_t* __restrict__ output,
    const uint32_t* __restrict__ permutation,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t elem_size
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    if (gid < actual) {
        uint32_t src_idx = permutation[gid];
        // 64-bit byte offsets to avoid 32-bit wrap past 4 GiB columns.
        if (elem_size == 8u && (((uintptr_t)input | (uintptr_t)output) & 7u) == 0u) {
            ((uint64_t*)output)[gid] = ((const uint64_t*)input)[src_idx];
        } else if (elem_size == 4u && (((uintptr_t)input | (uintptr_t)output) & 3u) == 0u) {
            ((uint32_t*)output)[gid] = ((const uint32_t*)input)[src_idx];
        } else {
            const uint64_t dst = (uint64_t)gid * elem_size;
            const uint64_t src = (uint64_t)src_idx * elem_size;
            for (uint32_t b = 0; b < elem_size; b++) {
                output[dst + b] = input[src + b];
            }
        }
    }
}

// ============== Key Transform + Gather Kernels ==============
//
// IEEE totalOrder mapping for f32 / f64 lives in `totalorder.cuh`
// (`xlog_f32_to_ordered_u32`, `xlog_f64_to_ordered_u64`). The sort
// codepath and the dedup/diff codepaths share that single source of
// truth so the deterministic-Datalog set algebra cannot drift between
// "sort by one ordering, probe by another".

extern "C" __global__ void gather_keys_i32_ordered_u32(
    const uint32_t* __restrict__ i32_bits,     // raw bits of i32 values
    const uint32_t* __restrict__ permutation,  // output row -> input row
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t* __restrict__ out_keys
) {
    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= actual) return;
    uint32_t src = permutation[gid];
    // Flip sign bit to make signed order match unsigned compare.
    out_keys[gid] = i32_bits[src] ^ 0x80000000u;
}

extern "C" __global__ void gather_keys_f32_ordered_u32(
    const uint32_t* __restrict__ f32_bits,     // raw bits of f32 values
    const uint32_t* __restrict__ permutation,  // output row -> input row
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t* __restrict__ out_keys
) {
    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= actual) return;
    uint32_t src = permutation[gid];
    out_keys[gid] = xlog_f32_to_ordered_u32(f32_bits[src]);
}

extern "C" __global__ void gather_keys_bool_ordered_u32(
    const uint8_t* __restrict__ bools,         // 0/1 bytes
    const uint32_t* __restrict__ permutation,  // output row -> input row
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t* __restrict__ out_keys
) {
    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= actual) return;
    uint32_t src = permutation[gid];
    out_keys[gid] = bools[src] ? 1u : 0u;
}

extern "C" __global__ void gather_keys_u64_lo_u32(
    const uint64_t* __restrict__ vals,
    const uint32_t* __restrict__ permutation,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t* __restrict__ out_keys
) {
    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= actual) return;
    uint64_t v = vals[permutation[gid]];
    out_keys[gid] = (uint32_t)(v & 0xFFFFFFFFull);
}

extern "C" __global__ void gather_keys_u64_hi_u32(
    const uint64_t* __restrict__ vals,
    const uint32_t* __restrict__ permutation,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t* __restrict__ out_keys
) {
    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= actual) return;
    uint64_t v = vals[permutation[gid]];
    out_keys[gid] = (uint32_t)(v >> 32);
}

extern "C" __global__ void gather_keys_i64_lo_u32(
    const uint64_t* __restrict__ i64_bits,
    const uint32_t* __restrict__ permutation,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t* __restrict__ out_keys
) {
    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= actual) return;
    uint64_t bits = i64_bits[permutation[gid]] ^ 0x8000000000000000ull;
    out_keys[gid] = (uint32_t)(bits & 0xFFFFFFFFull);
}

extern "C" __global__ void gather_keys_i64_hi_u32(
    const uint64_t* __restrict__ i64_bits,
    const uint32_t* __restrict__ permutation,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t* __restrict__ out_keys
) {
    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= actual) return;
    uint64_t bits = i64_bits[permutation[gid]] ^ 0x8000000000000000ull;
    out_keys[gid] = (uint32_t)(bits >> 32);
}

extern "C" __global__ void gather_keys_f64_lo_u32(
    const uint64_t* __restrict__ f64_bits,
    const uint32_t* __restrict__ permutation,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t* __restrict__ out_keys
) {
    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= actual) return;
    uint64_t ord = xlog_f64_to_ordered_u64(f64_bits[permutation[gid]]);
    out_keys[gid] = (uint32_t)(ord & 0xFFFFFFFFull);
}

extern "C" __global__ void gather_keys_f64_hi_u32(
    const uint64_t* __restrict__ f64_bits,
    const uint32_t* __restrict__ permutation,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t* __restrict__ out_keys
) {
    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= actual) return;
    uint64_t ord = xlog_f64_to_ordered_u64(f64_bits[permutation[gid]]);
    out_keys[gid] = (uint32_t)(ord >> 32);
}

// ===============================================================
// Detect ascending-sorted U32 key column for the sort-merge operator.
//
// Each thread checks one adjacent pair `(keys[tid], keys[tid+1])`.
// On `keys[tid] > keys[tid+1]` (a violation), atomically writes
// 0 to the single-element `result` flag. Caller initializes
// `result[0] = 1` before launch; reads the result post-launch.
//
// Properties:
//   * Write-rare on sorted inputs (no atomic contention).
//   * Idempotent on violations (multiple threads writing 0 to
//     the same flag don't conflict semantically).
//   * Returns "sorted ascending" semantics: keys[i] <= keys[i+1]
//     for all i in [0, num_rows-1). Duplicates are admitted —
//     sort-merge handles run-length matching downstream.
//   * Caller MUST short-circuit `num_rows < 2` BEFORE launch:
//     the provider fast path returns sorted for empty or single-row
//     inputs because the kernel grid
//     `(num_rows + 255) / 256` is undefined for num_rows == 0,
//     and a single-row sequence is trivially sorted (no
//     adjacent pair to check). The provider fn
//     `is_sorted_ascending_u32` enforces this fast path.
// ===============================================================
extern "C" __global__ void check_ascending_sorted_u32(
    const uint32_t* __restrict__ keys,
    uint32_t num_rows,
    uint32_t* __restrict__ result
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    // Each thread checks the pair (tid, tid+1). The last
    // thread (tid == num_rows - 1) has no successor, so skip.
    if (tid + 1 >= num_rows) return;
    if (keys[tid] > keys[tid + 1]) {
        atomicExch(result, 0u);
    }
}
