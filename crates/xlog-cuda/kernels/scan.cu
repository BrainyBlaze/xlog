// kernels/scan.cu
#include <cstdint>
#include "warp_primitives.cuh"

#define BLOCK_SIZE 256

// Warp-cooperative block-level inclusive scan (2 __syncthreads() barriers).
extern "C" __global__ void block_inclusive_scan(
    const uint32_t* __restrict__ input,
    uint32_t* __restrict__ output,
    uint32_t* __restrict__ block_sums,
    uint32_t n
) {
    uint32_t tid = threadIdx.x;
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    uint32_t val = (gid < n) ? input[gid] : 0u;

    uint32_t exclusive = 0u;
    uint32_t inclusive = 0u;
    uint32_t block_total = 0u;
    xlog_block_scan_u32(val, exclusive, inclusive, block_total);

    if (tid == blockDim.x - 1u && block_sums != nullptr) {
        block_sums[blockIdx.x] = block_total;
    }
    if (gid < n) {
        output[gid] = inclusive;
    }
}

// Add block offsets to convert block-local scans to global scan
extern "C" __global__ void add_block_offsets(
    uint32_t* __restrict__ data,
    const uint32_t* __restrict__ block_offsets,
    uint32_t n
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n && blockIdx.x > 0) {
        data[gid] += block_offsets[blockIdx.x - 1];
    }
}

// Exclusive prefix sum of u8 mask (for stream compaction) using __ballot_sync.
extern "C" __global__ void exclusive_scan_mask(
    const uint8_t* __restrict__ mask,
    uint32_t* __restrict__ prefix_sum,
    uint32_t n
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    bool pred = (gid < n) && (mask[gid] != 0u);

    uint32_t exclusive = 0u;
    uint32_t inclusive = 0u;
    uint32_t block_total = 0u;
    xlog_block_scan_bit(pred, exclusive, inclusive, block_total);

    if (gid < n) {
        prefix_sum[gid] = exclusive;
    }
}

// Count total non-zero entries in mask using warp ballot popcount (zero shared atomics).
extern "C" __global__ void count_mask(
    const uint8_t* __restrict__ mask,
    uint32_t n,
    uint32_t* __restrict__ count
) {
    __shared__ uint32_t warp_counts[32];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_id = tid >> 5;
    const uint32_t num_warps = (blockDim.x + 31u) >> 5;
    const uint32_t active = __activemask();
    const uint32_t gid = blockIdx.x * blockDim.x + tid;

    bool pred = (gid < n) && (mask[gid] != 0u);
    uint32_t warp_sum = (uint32_t)__popc(__ballot_sync(active, pred));
    if (lane == 0u) {
        warp_counts[warp_id] = warp_sum;
    }
    __syncthreads();

    if (warp_id == 0u) {
        uint32_t val = (lane < num_warps) ? warp_counts[lane] : 0u;
#pragma unroll
        for (uint32_t offset = 16u; offset > 0u; offset >>= 1) {
            val += __shfl_down_sync(active, val, offset);
        }
        if (lane == 0u && val != 0u) {
            atomicAdd(count, val);
        }
    }
}

// ============== Multi-Block Scan Kernels ==============
// Three-phase algorithm for arbitrary-length prefix sums:
// Phase 1: Each block computes local exclusive scan, outputs block total
// Phase 2: Scan the block totals array
// Phase 3: Add block offsets to each element

// Phase 1: Block-level exclusive scan of u8 mask, output block totals.
extern "C" __global__ void multiblock_scan_phase1(
    const uint8_t* __restrict__ mask,
    uint32_t* __restrict__ prefix_sum,
    uint32_t* __restrict__ block_sums,
    uint32_t n
) {
    uint32_t tid = threadIdx.x;
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    bool pred = (gid < n) && (mask[gid] != 0u);

    uint32_t exclusive = 0u;
    uint32_t inclusive = 0u;
    uint32_t block_total = 0u;
    xlog_block_scan_bit(pred, exclusive, inclusive, block_total);

    if (gid < n) {
        prefix_sum[gid] = exclusive;
    }
    if (tid == blockDim.x - 1u) {
        block_sums[blockIdx.x] = block_total;
    }
}

// Phase 1 variant for scanning u32 arrays (exclusive scan), used to recursively scan block sums.
extern "C" __global__ void multiblock_scan_u32_phase1(
    uint32_t* __restrict__ data,
    uint32_t* __restrict__ block_sums,
    uint32_t n
) {
    uint32_t tid = threadIdx.x;
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    uint32_t val = (gid < n) ? data[gid] : 0u;

    uint32_t exclusive = 0u;
    uint32_t inclusive = 0u;
    uint32_t block_total = 0u;
    xlog_block_scan_u32(val, exclusive, inclusive, block_total);

    if (gid < n) {
        data[gid] = exclusive;
    }
    if (tid == blockDim.x - 1u) {
        block_sums[blockIdx.x] = block_total;
    }
}

// Phase 2: Single-block exclusive scan of up to blockDim.x block sums.
extern "C" __global__ void multiblock_scan_phase2(
    uint32_t* __restrict__ block_sums,
    uint32_t num_blocks
) {
    uint32_t tid = threadIdx.x;
    uint32_t val = (tid < num_blocks) ? block_sums[tid] : 0u;

    uint32_t exclusive = 0u;
    uint32_t inclusive = 0u;
    uint32_t block_total = 0u;
    xlog_block_scan_u32(val, exclusive, inclusive, block_total);

    if (tid < num_blocks) {
        block_sums[tid] = exclusive;
    }
}

// Phase 3: Add block offsets to get global exclusive prefix sum
// Skip block 0 since it has no offset
extern "C" __global__ void multiblock_scan_phase3(
    uint32_t* __restrict__ prefix_sum,
    const uint32_t* __restrict__ block_offsets,
    uint32_t n
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Block 0 doesn't need offset (offset is 0)
    if (gid < n && blockIdx.x > 0) {
        prefix_sum[gid] += block_offsets[blockIdx.x];
    }
}
