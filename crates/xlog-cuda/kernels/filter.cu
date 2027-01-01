// kernels/filter.cu
#include <cstdint>
#include "column_copy.cuh"
#include "totalorder.cuh"
#include "warp_primitives.cuh"

/**
 * GPU Filter Kernels
 *
 * Provides comparison operations and stream compaction for filtering.
 * Works with prefix_sum from scan.cu for compaction indices.
 *
 * Comparison operations (OP values):
 * - 0 = Eq (equal)
 * - 1 = Ne (not equal)
 * - 2 = Lt (less than)
 * - 3 = Le (less than or equal)
 * - 4 = Gt (greater than)
 * - 5 = Ge (greater than or equal)
 */

static constexpr uint32_t FILTER_INVALID_BIT = 0xFFFFFFFFu;

__device__ __forceinline__ void filter_trap() {
    asm("trap;");
}

template <typename T>
__device__ __forceinline__ bool filter_matches(T left, T right, uint8_t op) {
    return xlog_total_order_compare_keys(left, right, op);
}

__device__ __forceinline__ bool filter_matches(float left, float right, uint8_t op) {
    return xlog_f32_total_order_compare(left, right, op);
}

__device__ __forceinline__ bool filter_matches(double left, double right, uint8_t op) {
    return xlog_f64_total_order_compare(left, right, op);
}

// The mask spans the allocation so Boolean mask operators can read every byte.
// Input columns only define values in their logical prefixes.
template <typename T>
__device__ __forceinline__ uint8_t filter_constant_at(
    const T* column, T constant, uint32_t row, const uint32_t* live, uint8_t op
) {
    return row < live[0] && filter_matches(column[row], constant, op);
}

template <typename T>
__device__ __forceinline__ void filter_constant_mask(
    const T* column, T constant, uint32_t capacity, const uint32_t* live,
    uint8_t op, uint8_t* mask
) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < capacity) mask[row] = filter_constant_at(column, constant, row, live, op);
}

template <typename T>
__device__ __forceinline__ void filter_columns_mask(
    const T* left, const T* right, uint32_t capacity,
    const uint32_t* left_live, const uint32_t* right_live,
    uint8_t op, uint8_t* mask
) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= capacity) return;
    mask[row] = row < left_live[0] && row < right_live[0] &&
                filter_matches(left[row], right[row], op);
}

extern "C" __global__ void filter_compare_i64(
    const int64_t* column, int64_t constant, uint32_t capacity, const uint32_t* live,
    uint8_t op, uint8_t* __restrict__ mask
) {
    filter_constant_mask(column, constant, capacity, live, op, mask);
}

extern "C" __global__ void filter_compare_u32(
    const uint32_t* column, uint32_t constant, uint32_t capacity, const uint32_t* live,
    uint8_t op, uint8_t* __restrict__ mask
) {
    filter_constant_mask(column, constant, capacity, live, op, mask);
}

extern "C" __global__ void filter_compare_f64(
    const double* column, double constant, uint32_t capacity, const uint32_t* live,
    uint8_t op, uint8_t* __restrict__ mask
) {
    filter_constant_mask(column, constant, capacity, live, op, mask);
}

extern "C" __global__ void filter_compare_i32(
    const int32_t* column, int32_t constant, uint32_t capacity, const uint32_t* live,
    uint8_t op, uint8_t* __restrict__ mask
) {
    filter_constant_mask(column, constant, capacity, live, op, mask);
}

extern "C" __global__ void filter_compare_u64(
    const uint64_t* column, uint64_t constant, uint32_t capacity, const uint32_t* live,
    uint8_t op, uint8_t* __restrict__ mask
) {
    filter_constant_mask(column, constant, capacity, live, op, mask);
}

extern "C" __global__ void filter_compare_f32(
    const float* column, float constant, uint32_t capacity, const uint32_t* live,
    uint8_t op, uint8_t* __restrict__ mask
) {
    filter_constant_mask(column, constant, capacity, live, op, mask);
}

extern "C" __global__ void filter_compare_u8(
    const uint8_t* column, uint8_t constant, uint32_t capacity, const uint32_t* live,
    uint8_t op, uint8_t* __restrict__ mask
) {
    filter_constant_mask(column, constant, capacity, live, op, mask);
}

extern "C" __global__ void filter_compare_u32_col(
    const uint32_t* left, const uint32_t* right, uint32_t capacity,
    const uint32_t* left_live, const uint32_t* right_live,
    uint8_t op, uint8_t* __restrict__ mask
) {
    filter_columns_mask(left, right, capacity, left_live, right_live, op, mask);
}

extern "C" __global__ void filter_compare_i32_col(
    const int32_t* left, const int32_t* right, uint32_t capacity,
    const uint32_t* left_live, const uint32_t* right_live,
    uint8_t op, uint8_t* __restrict__ mask
) {
    filter_columns_mask(left, right, capacity, left_live, right_live, op, mask);
}

extern "C" __global__ void filter_compare_i64_col(
    const int64_t* left, const int64_t* right, uint32_t capacity,
    const uint32_t* left_live, const uint32_t* right_live,
    uint8_t op, uint8_t* __restrict__ mask
) {
    filter_columns_mask(left, right, capacity, left_live, right_live, op, mask);
}

extern "C" __global__ void filter_compare_u64_col(
    const uint64_t* left, const uint64_t* right, uint32_t capacity,
    const uint32_t* left_live, const uint32_t* right_live,
    uint8_t op, uint8_t* __restrict__ mask
) {
    filter_columns_mask(left, right, capacity, left_live, right_live, op, mask);
}

extern "C" __global__ void filter_compare_f32_col(
    const float* left, const float* right, uint32_t capacity,
    const uint32_t* left_live, const uint32_t* right_live,
    uint8_t op, uint8_t* __restrict__ mask
) {
    filter_columns_mask(left, right, capacity, left_live, right_live, op, mask);
}

extern "C" __global__ void filter_compare_f64_col(
    const double* left, const double* right, uint32_t capacity,
    const uint32_t* left_live, const uint32_t* right_live,
    uint8_t op, uint8_t* __restrict__ mask
) {
    filter_columns_mask(left, right, capacity, left_live, right_live, op, mask);
}

extern "C" __global__ void filter_compare_u8_col(
    const uint8_t* left, const uint8_t* right, uint32_t capacity,
    const uint32_t* left_live, const uint32_t* right_live,
    uint8_t op, uint8_t* __restrict__ mask
) {
    filter_columns_mask(left, right, capacity, left_live, right_live, op, mask);
}

struct FilterScanOutputs {
    uint8_t* mask;
    uint32_t* prefix_sum;
    uint32_t* block_sums;
};

// Only live rows contribute. All lanes participate in the block scan,
// including lanes beyond the allocation in a partial final block.
template <typename T>
__device__ __forceinline__ void filter_scan_block(
    const T* column, T constant, uint32_t capacity, const uint32_t* live,
    uint8_t op, FilterScanOutputs out
) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    const bool selected = row < capacity && filter_constant_at(column, constant, row, live, op);
    uint32_t exclusive, inclusive, total;
    // The scan samples the active mask. Rejoin the full warp after the guarded load.
    __syncwarp();
    xlog_block_scan_bit(selected, exclusive, inclusive, total);
    if (row < capacity) {
        out.mask[row] = static_cast<uint8_t>(selected);
        out.prefix_sum[row] = exclusive;
    }
    if (threadIdx.x == blockDim.x - 1u) {
        out.block_sums[blockIdx.x] = total;
    }
}

extern "C" __global__ void filter_compare_u32_scan_phase1(
    const uint32_t* __restrict__ column,
    uint32_t constant,
    uint32_t num_rows,
    const uint32_t* __restrict__ num_rows_device,
    uint8_t op,
    uint8_t* __restrict__ mask,
    uint32_t* __restrict__ prefix_sum,
    uint32_t* __restrict__ block_sums
) {
    filter_scan_block(column, constant, num_rows, num_rows_device, op,
                      {mask, prefix_sum, block_sums});
}

extern "C" __global__ void filter_compare_f64_scan_phase1(
    const double* __restrict__ column,
    double constant,
    uint32_t num_rows,
    const uint32_t* __restrict__ num_rows_device,
    uint8_t op,
    uint8_t* __restrict__ mask,
    uint32_t* __restrict__ prefix_sum,
    uint32_t* __restrict__ block_sums
) {
    filter_scan_block(column, constant, num_rows, num_rows_device, op,
                      {mask, prefix_sum, block_sums});
}

extern "C" __global__ void filter_compare_f32_scan_phase1(
    const float* __restrict__ column,
    float constant,
    uint32_t num_rows,
    const uint32_t* __restrict__ num_rows_device,
    uint8_t op,
    uint8_t* __restrict__ mask,
    uint32_t* __restrict__ prefix_sum,
    uint32_t* __restrict__ block_sums
) {
    filter_scan_block(column, constant, num_rows, num_rows_device, op,
                      {mask, prefix_sum, block_sums});
}

/** Clamp a mask to the device row count (rows >= actual count become 0). */
extern "C" __global__ void mask_clamp_rows(
    const uint8_t* __restrict__ in_mask,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint8_t* __restrict__ out_mask
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= row_cap) return;
    uint32_t actual = num_rows_device[0];
    if (actual > row_cap) {
        actual = row_cap;
    }
    out_mask[gid] = (gid < actual) ? in_mask[gid] : 0;
}

/** Combine two masks with AND */
extern "C" __global__ void mask_and(
    const uint8_t* __restrict__ a,
    const uint8_t* __restrict__ b,
    uint8_t* __restrict__ out,
    uint32_t n
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        out[gid] = (a[gid] && b[gid]) ? 1 : 0;
    }
}

/** Combine two masks with OR */
extern "C" __global__ void mask_or(
    const uint8_t* __restrict__ a,
    const uint8_t* __restrict__ b,
    uint8_t* __restrict__ out,
    uint32_t n
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        out[gid] = (a[gid] || b[gid]) ? 1 : 0;
    }
}

/** Negate a mask */
extern "C" __global__ void mask_not(
    const uint8_t* __restrict__ a,
    uint8_t* __restrict__ out,
    uint32_t n
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        out[gid] = a[gid] ? 0 : 1;
    }
}

/**
 * Fill output with a contiguous iota sequence.
 * @param out Output array
 * @param n Number of elements
 * @param base Starting value
 */
extern "C" __global__ void fill_u32_iota(
    uint32_t* __restrict__ out,
    uint32_t n,
    uint32_t base
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    uint64_t val = static_cast<uint64_t>(base) + static_cast<uint64_t>(gid);
    if (val > 0xFFFFFFFFu) {
        filter_trap();
    }
    out[gid] = static_cast<uint32_t>(val);
}

/**
 * Fill output with a constant value.
 * @param out Output array
 * @param n Number of elements
 * @param value Constant value
 */
extern "C" __global__ void fill_u32_const(
    uint32_t* __restrict__ out,
    uint32_t n,
    uint32_t value
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    out[gid] = value;
}

/**
 * Mark random variables in a mask based on leaf/choice var tables.
 * @param leaf_var Leaf var table
 * @param choice_var Choice var table
 * @param leaf_len Length of leaf_var
 * @param choice_len Length of choice_var
 * @param out_mask Output mask (len >= mask_len)
 * @param mask_len Mask length (max_var + 1)
 */
extern "C" __global__ void mark_random_vars(
    const uint32_t* __restrict__ leaf_var,
    const uint32_t* __restrict__ choice_var,
    uint32_t leaf_len,
    uint32_t choice_len,
    uint8_t* __restrict__ out_mask,
    uint32_t mask_len
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < leaf_len) {
        uint32_t v = leaf_var[gid];
        if (v >= mask_len) {
            filter_trap();
        }
        if (v != 0u) {
            out_mask[v] = 1u;
        }
    }
    if (gid < choice_len) {
        uint32_t v = choice_var[gid];
        if (v >= mask_len) {
            filter_trap();
        }
        if (v != 0u) {
            out_mask[v] = 1u;
        }
    }
}

/**
 * Build random_var_to_bit map from random_var_list.
 * @param random_var_list Device list of random vars
 * @param random_var_count Number of random vars
 * @param map_len Length of random_var_to_bit (max_var + 1)
 * @param random_var_to_bit Output mapping (initialized to FILTER_INVALID_BIT)
 */
extern "C" __global__ void random_var_to_bit_from_list(
    const uint32_t* __restrict__ random_var_list,
    uint32_t random_var_count,
    uint32_t map_len,
    uint32_t* __restrict__ random_var_to_bit
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= random_var_count) {
        return;
    }
    uint32_t v = random_var_list[gid];
    if (v == 0u || v >= map_len) {
        filter_trap();
    }
    unsigned int* slot = reinterpret_cast<unsigned int*>(&random_var_to_bit[v]);
    unsigned int prev = atomicCAS(slot, FILTER_INVALID_BIT, gid);
    if (prev != FILTER_INVALID_BIT) {
        filter_trap();
    }
}

/**
 * Check device random-var count against expected host count.
 */
extern "C" __global__ void check_random_var_count(
    const uint32_t* __restrict__ device_count,
    uint32_t expected
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (device_count[0] != expected) {
            filter_trap();
        }
    }
}

/**
 * Compact u32 column by mask using prefix sum indices.
 * @param input Input column
 * @param mask Filter mask (1 = keep, 0 = discard)
 * @param prefix_sum Exclusive prefix sum of mask (from scan.cu)
 * @param num_rows Input size
 * @param output Output column (compacted)
 */
extern "C" __global__ void compact_u32_by_mask(
    const uint32_t* __restrict__ input,
    const uint8_t* __restrict__ mask,
    const uint32_t* __restrict__ prefix_sum,
    uint32_t num_rows,
    uint32_t* __restrict__ output
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_rows) return;

    if (mask[gid]) {
        uint32_t out_idx = prefix_sum[gid];
        output[out_idx] = input[gid];
    }
}

/**
 * Compact i64 column by mask using prefix sum indices.
 * @param input Input column (int64_t)
 * @param mask Filter mask (1 = keep, 0 = discard)
 * @param prefix_sum Exclusive prefix sum of mask
 * @param num_rows Input size
 * @param output Output column (compacted)
 */
extern "C" __global__ void compact_i64_by_mask(
    const int64_t* __restrict__ input,
    const uint8_t* __restrict__ mask,
    const uint32_t* __restrict__ prefix_sum,
    uint32_t num_rows,
    int64_t* __restrict__ output
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_rows) return;

    if (mask[gid]) {
        uint32_t out_idx = prefix_sum[gid];
        output[out_idx] = input[gid];
    }
}

/**
 * Compact f64 column by mask using prefix sum indices.
 * @param input Input column (double)
 * @param mask Filter mask (1 = keep, 0 = discard)
 * @param prefix_sum Exclusive prefix sum of mask
 * @param num_rows Input size
 * @param output Output column (compacted)
 */
extern "C" __global__ void compact_f64_by_mask(
    const double* __restrict__ input,
    const uint8_t* __restrict__ mask,
    const uint32_t* __restrict__ prefix_sum,
    uint32_t num_rows,
    double* __restrict__ output
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_rows) return;

    if (mask[gid]) {
        uint32_t out_idx = prefix_sum[gid];
        output[out_idx] = input[gid];
    }
}

/** Compact a group of columns with a common mask and exclusive prefix sum. */
extern "C" __global__ void compact_bytes_by_mask(
    const __grid_constant__ ColumnCopies columns,
    const uint8_t* __restrict__ mask,
    const uint32_t* __restrict__ prefix_sum,
    uint32_t num_rows
) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < num_rows && mask[gid]) {
        columns.copy(static_cast<uint64_t>(gid), static_cast<uint64_t>(prefix_sum[gid]));
    }
}

/**
 * Capture compacted row count from prefix sum + mask on device.
 * @param prefix_sum Exclusive prefix sum of mask
 * @param mask Filter mask
 * @param num_rows Number of rows
 * @param out_count Output: compacted row count
 */
extern "C" __global__ void capture_compact_count(
    const uint32_t* __restrict__ prefix_sum,
    const uint8_t* __restrict__ mask,
    uint32_t num_rows,
    uint32_t* __restrict__ out_count
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (num_rows == 0) {
            out_count[0] = 0;
            return;
        }
        uint32_t last = num_rows - 1;
        out_count[0] = prefix_sum[last] + (mask[last] ? 1u : 0u);
    }
}
