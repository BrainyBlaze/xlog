// kernels/warp_primitives.cuh
//
// Warp-cooperative CUDA primitives shared across XLOG relational kernels.
// Targets sm_75+ (Volta/Turing/Ampere/Ada/Hopper/Blackwell), where
// __activemask, __ballot_sync, __match_any_sync, and __shfl_*_sync are native.

#ifndef XLOG_WARP_PRIMITIVES_CUH
#define XLOG_WARP_PRIMITIVES_CUH

#include <cstdint>

__device__ __forceinline__ uint32_t xlog_warp_inclusive_scan_u32(
    uint32_t mask,
    uint32_t val,
    uint32_t lane
) {
#pragma unroll
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1) {
        uint32_t neighbor = __shfl_up_sync(mask, val, offset);
        if (lane >= offset) {
            val += neighbor;
        }
    }
    return val;
}

// Block-level exclusive & inclusive scan over u32 values (up to 1024 threads).
// Uses warp-shuffle prefix sums with only 2 __syncthreads() barriers.
__device__ __forceinline__ void xlog_block_scan_u32(
    uint32_t val,
    uint32_t& out_exclusive,
    uint32_t& out_inclusive,
    uint32_t& out_block_total
) {
    __shared__ uint32_t warp_totals[32];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_id = tid >> 5;
    const uint32_t num_warps = (blockDim.x + 31u) >> 5;
    const uint32_t active = __activemask();

    uint32_t warp_inc = xlog_warp_inclusive_scan_u32(active, val, lane);
    if (lane == 31u || tid == blockDim.x - 1u) {
        warp_totals[warp_id] = warp_inc;
    }
    __syncthreads();

    if (warp_id == 0u) {
        uint32_t wt = (lane < num_warps) ? warp_totals[lane] : 0u;
        uint32_t wt_inc = xlog_warp_inclusive_scan_u32(active, wt, lane);
        if (lane < num_warps) {
            warp_totals[lane] = wt_inc;
        }
    }
    __syncthreads();

    uint32_t warp_offset = (warp_id == 0u) ? 0u : warp_totals[warp_id - 1u];
    out_inclusive = warp_offset + warp_inc;
    out_exclusive = out_inclusive - val;
    out_block_total = warp_totals[num_warps - 1u];
}

// Block-level exclusive & inclusive scan over 0/1 predicates (up to 1024 threads).
// Uses __ballot_sync + __popc inside each warp and 2 __syncthreads() barriers.
__device__ __forceinline__ void xlog_block_scan_bit(
    bool pred,
    uint32_t& out_exclusive,
    uint32_t& out_inclusive,
    uint32_t& out_block_total
) {
    __shared__ uint32_t warp_totals[32];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_id = tid >> 5;
    const uint32_t num_warps = (blockDim.x + 31u) >> 5;
    const uint32_t active = __activemask();

    uint32_t ballot = __ballot_sync(active, pred);
    uint32_t lane_mask_lt = (1u << lane) - 1u;
    uint32_t warp_exc = (uint32_t)__popc(ballot & lane_mask_lt);
    if (lane == 0u) {
        warp_totals[warp_id] = (uint32_t)__popc(ballot);
    }
    __syncthreads();

    if (warp_id == 0u) {
        uint32_t wt = (lane < num_warps) ? warp_totals[lane] : 0u;
        uint32_t wt_inc = xlog_warp_inclusive_scan_u32(active, wt, lane);
        if (lane < num_warps) {
            warp_totals[lane] = wt_inc;
        }
    }
    __syncthreads();

    uint32_t warp_offset = (warp_id == 0u) ? 0u : warp_totals[warp_id - 1u];
    out_exclusive = warp_offset + warp_exc;
    out_inclusive = out_exclusive + (pred ? 1u : 0u);
    out_block_total = warp_totals[num_warps - 1u];
}

// Identify contiguous equal-key runs among active lanes in the current warp.
// Every active lane receives:
// - out_is_head: true iff this lane starts a contiguous run of `key`
// - out_run_end: exclusive upper lane bound (<= 32) of this lane's run.
// Safe under any partial-warp active mask (deadlock-free, no shared memory).
__device__ __forceinline__ void xlog_warp_run_bounds(
    uint32_t active,
    uint32_t key,
    bool& out_is_head,
    uint32_t& out_run_end
) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t prev_key = __shfl_up_sync(active, key, 1u);
    bool prev_active = (lane > 0u) && (((active >> (lane - 1u)) & 1u) != 0u);
    out_is_head = (!prev_active) || (prev_key != key);
    uint32_t head_mask = __ballot_sync(active, out_is_head);
    uint32_t stop_mask = head_mask | (~active);
    uint32_t stops_after = (lane == 31u) ? 0u : (stop_mask & (~0u << (lane + 1u)));
    out_run_end = (stops_after == 0u) ? 32u : (uint32_t)(__ffs((int)stops_after) - 1);
}

// Warp-aggregated increment on a single shared global counter across all
// currently active lanes in the warp (1 atomicAdd per warp instead of up to 32).
__device__ __forceinline__ uint32_t xlog_warp_agg_inc_counter(uint32_t* counter) {
    uint32_t active = __activemask();
    uint32_t lane = threadIdx.x & 31u;
    uint32_t leader = (uint32_t)(__ffs((int)active) - 1);
    uint32_t count = (uint32_t)__popc(active);
    uint32_t rank = (uint32_t)__popc(active & ((1u << lane) - 1u));
    uint32_t base = 0u;
    if (lane == leader) {
        base = atomicAdd(counter, count);
    }
    base = __shfl_sync(active, base, leader);
    return base + rank;
}

// Warp-aggregated atomicAdd(+1) into `counters[bucket]` keyed by `bucket`.
// Returns each lane's unique assigned slot within its bucket.
__device__ __forceinline__ uint32_t xlog_warp_agg_bucket_add(
    uint32_t* counters,
    uint32_t bucket
) {
    uint32_t active = __activemask();
    uint32_t peers = __match_any_sync(active, bucket);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t leader = (uint32_t)(__ffs((int)peers) - 1);
    uint32_t count = (uint32_t)__popc(peers);
    uint32_t rank = (uint32_t)__popc(peers & ((1u << lane) - 1u));
    uint32_t base = 0u;
    if (lane == leader) {
        base = atomicAdd(&counters[bucket], count);
    }
    base = __shfl_sync(peers, base, leader);
    return base + rank;
}

#endif  // XLOG_WARP_PRIMITIVES_CUH
