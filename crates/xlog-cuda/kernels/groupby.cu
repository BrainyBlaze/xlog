// XLOG GPU GroupBy Kernels
// Sorted-input group aggregation

#include <cstdint>
#include <cfloat>
#include "warp_primitives.cuh"

// Detect group boundaries in sorted data
extern "C" __global__ void detect_group_boundaries(
    const uint32_t* __restrict__ sorted_keys,
    uint32_t num_rows,
    uint32_t num_key_cols,
    uint32_t row_stride,
    uint8_t* __restrict__ is_boundary
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;

    if (tid == 0) {
        is_boundary[0] = 1;
        return;
    }

    bool boundary = false;
    for (uint32_t k = 0; k < num_key_cols; k++) {
        uint32_t curr = sorted_keys[tid * row_stride + k];
        uint32_t prev = sorted_keys[(tid - 1) * row_stride + k];
        if (curr != prev) {
            boundary = true;
            break;
        }
    }

    is_boundary[tid] = boundary ? 1 : 0;
}

// Build per-row group ids from boundary flags and exclusive prefix sum.
extern "C" __global__ void group_ids_from_boundaries(
    const uint8_t* __restrict__ boundaries,
    const uint32_t* __restrict__ boundary_pos,
    uint32_t num_rows,
    uint32_t* __restrict__ group_ids
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_rows) return;

    uint32_t prefix = boundary_pos[gid];
    uint32_t is_boundary = boundaries[gid] ? 1 : 0;
    group_ids[gid] = prefix + is_boundary - 1;
}

// Record the first row index for each group from boundary flags.
extern "C" __global__ void group_start_indices(
    const uint8_t* __restrict__ boundaries,
    const uint32_t* __restrict__ boundary_pos,
    uint32_t num_rows,
    uint32_t* __restrict__ group_first_idx
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_rows) return;
    if (boundaries[gid]) {
        uint32_t group = boundary_pos[gid];
        group_first_idx[group] = gid;
    }
}

// Capture total number of groups from boundary prefix sum and flags.
extern "C" __global__ void capture_num_groups(
    const uint32_t* __restrict__ boundary_pos,
    const uint8_t* __restrict__ boundaries,
    uint32_t num_rows,
    uint32_t* __restrict__ out_groups
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (num_rows == 0) {
            out_groups[0] = 0;
            return;
        }
        uint32_t last = num_rows - 1;
        out_groups[0] = boundary_pos[last] + (boundaries[last] ? 1u : 0u);
    }
}

// Count aggregation per group (outputs u64 to match predicate declarations).
// Warp-aggregated via __match_any_sync: 1 global atomic per distinct group per warp.
extern "C" __global__ void groupby_count(
    const uint8_t* __restrict__ is_boundary,
    const uint32_t* __restrict__ group_ids,
    uint32_t num_rows,
    unsigned long long* __restrict__ counts
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;

    uint32_t group = group_ids[tid];
    uint32_t active = __activemask();
    uint32_t peers = __match_any_sync(active, group);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t leader = (uint32_t)(__ffs((int)peers) - 1);
    if (lane == leader) {
        atomicAdd(&counts[group], (unsigned long long)__popc(peers));
    }
}

// Sum aggregation per group (segmented warp reduction: 1 atomic per contiguous run).
extern "C" __global__ void groupby_sum(
    const uint32_t* __restrict__ values,
    const uint32_t* __restrict__ group_ids,
    uint32_t num_rows,
    uint64_t* __restrict__ sums
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;

    uint32_t group = group_ids[tid];
    unsigned long long v = (unsigned long long)values[tid];
    uint32_t active = __activemask();
    uint32_t lane = threadIdx.x & 31u;
    bool is_head = false;
    uint32_t run_end = 32u;
    xlog_warp_run_bounds(active, group, is_head, run_end);

#pragma unroll
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1) {
        unsigned long long other = __shfl_down_sync(active, v, offset);
        if (lane + offset < run_end) {
            v += other;
        }
    }
    if (is_head) {
        atomicAdd((unsigned long long*)&sums[group], v);
    }
}

// Sum aggregation per group over u64 values, consumed by the aggregate-fused
// WCOJ root-sum path whose per-row partial sums are already u64.
extern "C" __global__ void groupby_sum_u64(
    const uint64_t* __restrict__ values,
    const uint32_t* __restrict__ group_ids,
    uint32_t num_rows,
    uint64_t* __restrict__ sums
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;

    uint32_t group = group_ids[tid];
    unsigned long long v = (unsigned long long)values[tid];
    uint32_t active = __activemask();
    uint32_t lane = threadIdx.x & 31u;
    bool is_head = false;
    uint32_t run_end = 32u;
    xlog_warp_run_bounds(active, group, is_head, run_end);

#pragma unroll
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1) {
        unsigned long long other = __shfl_down_sync(active, v, offset);
        if (lane + offset < run_end) {
            v += other;
        }
    }
    if (is_head) {
        atomicAdd((unsigned long long*)&sums[group], v);
    }
}

// Min aggregation per group (segmented warp reduction).
extern "C" __global__ void groupby_min(
    const uint32_t* __restrict__ values,
    const uint32_t* __restrict__ group_ids,
    uint32_t num_rows,
    uint32_t* __restrict__ mins
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;

    uint32_t group = group_ids[tid];
    uint32_t v = values[tid];
    uint32_t active = __activemask();
    uint32_t lane = threadIdx.x & 31u;
    bool is_head = false;
    uint32_t run_end = 32u;
    xlog_warp_run_bounds(active, group, is_head, run_end);

#pragma unroll
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1) {
        uint32_t other = __shfl_down_sync(active, v, offset);
        if (lane + offset < run_end && other < v) {
            v = other;
        }
    }
    if (is_head) {
        atomicMin(&mins[group], v);
    }
}

// Max aggregation per group (segmented warp reduction).
extern "C" __global__ void groupby_max(
    const uint32_t* __restrict__ values,
    const uint32_t* __restrict__ group_ids,
    uint32_t num_rows,
    uint32_t* __restrict__ maxs
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;

    uint32_t group = group_ids[tid];
    uint32_t v = values[tid];
    uint32_t active = __activemask();
    uint32_t lane = threadIdx.x & 31u;
    bool is_head = false;
    uint32_t run_end = 32u;
    xlog_warp_run_bounds(active, group, is_head, run_end);

#pragma unroll
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1) {
        uint32_t other = __shfl_down_sync(active, v, offset);
        if (lane + offset < run_end && other > v) {
            v = other;
        }
    }
    if (is_head) {
        atomicMax(&maxs[group], v);
    }
}

// Min aggregation per group over u64 values. Host pre-fills `mins` with u64::MAX.
extern "C" __global__ void groupby_min_u64(
    const uint64_t* __restrict__ values,
    const uint32_t* __restrict__ group_ids,
    uint32_t num_rows,
    unsigned long long* __restrict__ mins
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;

    uint32_t group = group_ids[tid];
    unsigned long long v = (unsigned long long)values[tid];
    uint32_t active = __activemask();
    uint32_t lane = threadIdx.x & 31u;
    bool is_head = false;
    uint32_t run_end = 32u;
    xlog_warp_run_bounds(active, group, is_head, run_end);

#pragma unroll
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1) {
        unsigned long long other = __shfl_down_sync(active, v, offset);
        if (lane + offset < run_end && other < v) {
            v = other;
        }
    }
    if (is_head) {
        atomicMin(&mins[group], v);
    }
}

// Max aggregation per group over u64 values. Host zeroes `maxs`.
extern "C" __global__ void groupby_max_u64(
    const uint64_t* __restrict__ values,
    const uint32_t* __restrict__ group_ids,
    uint32_t num_rows,
    unsigned long long* __restrict__ maxs
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;

    uint32_t group = group_ids[tid];
    unsigned long long v = (unsigned long long)values[tid];
    uint32_t active = __activemask();
    uint32_t lane = threadIdx.x & 31u;
    bool is_head = false;
    uint32_t run_end = 32u;
    xlog_warp_run_bounds(active, group, is_head, run_end);

#pragma unroll
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1) {
        unsigned long long other = __shfl_down_sync(active, v, offset);
        if (lane + offset < run_end && other > v) {
            v = other;
        }
    }
    if (is_head) {
        atomicMax(&maxs[group], v);
    }
}

// Detect group boundaries in sorted data (single-column version)
// More efficient for single-key groupby operations
extern "C" __global__ void detect_boundaries(
    const uint32_t* __restrict__ keys,
    uint32_t num_rows,
    uint8_t* __restrict__ boundaries  // 1 if keys[i] != keys[i-1]
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_rows) return;

    if (gid == 0) {
        boundaries[gid] = 1;  // First element is always a boundary
    } else {
        boundaries[gid] = (keys[gid] != keys[gid - 1]) ? 1 : 0;
    }
}

// Extract unique group keys (first element of each group)
extern "C" __global__ void extract_group_keys(
    const uint32_t* __restrict__ keys,
    const uint8_t* __restrict__ boundaries,
    const uint32_t* __restrict__ boundary_positions,  // prefix sum of boundaries
    uint32_t num_rows,
    uint32_t* __restrict__ group_keys
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_rows) return;

    if (boundaries[gid] == 1) {
        uint32_t group_idx = boundary_positions[gid];
        group_keys[group_idx] = keys[gid];
    }
}

// LogSumExp Pass 1: Find max value per group (segmented warp reduction).
extern "C" __global__ void groupby_logsumexp_max(
    const double* __restrict__ values,
    const uint32_t* __restrict__ group_ids,
    uint32_t num_rows,
    double* __restrict__ maxs  // Initialize to -INFINITY
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;

    uint32_t group = group_ids[tid];
    double val = values[tid];
    uint32_t active = __activemask();
    uint32_t lane = threadIdx.x & 31u;
    bool is_head = false;
    uint32_t run_end = 32u;
    xlog_warp_run_bounds(active, group, is_head, run_end);

#pragma unroll
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1) {
        double other = __shfl_down_sync(active, val, offset);
        if (lane + offset < run_end && other > val) {
            val = other;
        }
    }

    if (is_head) {
        // Atomic max for doubles using CAS
        unsigned long long* addr = (unsigned long long*)&maxs[group];
        unsigned long long old = *addr;
        unsigned long long assumed;
        do {
            assumed = old;
            double old_val = __longlong_as_double(assumed);
            if (val <= old_val) break;
            old = atomicCAS(addr, assumed, __double_as_longlong(val));
        } while (assumed != old);
    }
}

// LogSumExp Pass 2: Compute sum of exp(x - max) per group (segmented warp reduction
// + native sm_60+ double atomicAdd).
extern "C" __global__ void groupby_logsumexp_sumexp(
    const double* __restrict__ values,
    const uint32_t* __restrict__ group_ids,
    const double* __restrict__ maxs,
    uint32_t num_rows,
    double* __restrict__ sumexps  // Initialize to 0
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;

    uint32_t group = group_ids[tid];
    double val = values[tid];
    double max_val = maxs[group];
    double exp_val = exp(val - max_val);

    uint32_t active = __activemask();
    uint32_t lane = threadIdx.x & 31u;
    bool is_head = false;
    uint32_t run_end = 32u;
    xlog_warp_run_bounds(active, group, is_head, run_end);

#pragma unroll
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1) {
        double other = __shfl_down_sync(active, exp_val, offset);
        if (lane + offset < run_end) {
            exp_val += other;
        }
    }

    if (is_head) {
        atomicAdd(&sumexps[group], exp_val);
    }
}

// LogSumExp Pass 3: Compute final result = max + log(sumexp)
// Special case: If max is +INFINITY, result is +INFINITY regardless of sumexp
// (since exp(val - inf) would produce NaN for finite or +inf values)
extern "C" __global__ void groupby_logsumexp_final(
    const double* __restrict__ maxs,
    const double* __restrict__ sumexps,
    const uint32_t* __restrict__ num_groups,
    uint32_t capacity_groups,
    double* __restrict__ results
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= capacity_groups) return;

    uint32_t groups = num_groups[0];
    if (gid >= groups) return;

    double max_val = maxs[gid];
    // If max is +INFINITY, result is +INFINITY regardless of sumexp
    if (isinf(max_val) && max_val > 0) {
        results[gid] = max_val;
    } else {
        results[gid] = max_val + log(sumexps[gid]);
    }
}
