// XLOG GPU Deduplication Kernels
// Sort-based deduplication with prefix sum compaction

#include <cstddef>
#include <cstdint>
#include <cstring>
#include "totalorder.cuh"
#include "warp_primitives.cuh"

#define BLOCK_SIZE 256

// ScalarType encoding (must match host-side mapping in provider.rs)
#define XLOG_TY_U32    0
#define XLOG_TY_U64    1
#define XLOG_TY_I32    2
#define XLOG_TY_I64    3
#define XLOG_TY_F32    4
#define XLOG_TY_F64    5
#define XLOG_TY_BOOL   6
#define XLOG_TY_SYMBOL 7

__device__ __forceinline__ bool xlog_f32_equal(uint32_t a_bits, uint32_t b_bits) {
    float a = __uint_as_float(a_bits);
    float b = __uint_as_float(b_bits);
    // Treat -0.0 and +0.0 as equal; treat NaN==NaN only when bit-identical.
    return (a == b) || (a_bits == b_bits);
}

__device__ __forceinline__ bool xlog_f64_equal(uint64_t a_bits, uint64_t b_bits) {
    double a = __longlong_as_double((long long)a_bits);
    double b = __longlong_as_double((long long)b_bits);
    return (a == b) || (a_bits == b_bits);
}

// Mark unique rows by comparing adjacent rows across key columns stored column-major.
//
// Each key column is provided as a device pointer (address) in `col_ptrs`.
// The kernel compares row i and row i-1 for each key column; if all keys are equal,
// unique_mask[i]=0, else unique_mask[i]=1. Row 0 is always unique.
extern "C" __global__ void mark_unique_columnar(
    const uint64_t* __restrict__ col_ptrs,
    const uint32_t* __restrict__ col_sizes,
    const uint8_t* __restrict__ col_types,
    uint32_t num_key_cols,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint8_t* __restrict__ unique_mask
) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= row_cap) return;

    uint32_t num_rows = *num_rows_device;
    if (num_rows > row_cap) {
        num_rows = row_cap;
    }
    if (row >= num_rows) {
        unique_mask[row] = 0;
        return;
    }

    if (row == 0) {
        unique_mask[0] = 1;
        return;
    }

    bool is_dup = true;
    for (uint32_t c = 0; c < num_key_cols; c++) {
        uint8_t ty = col_types[c];
        uint64_t base = col_ptrs[c];

        if (ty == XLOG_TY_F64) {
            const uint64_t* col = (const uint64_t*)(uintptr_t)base;
            uint64_t a = col[row - 1];
            uint64_t b = col[row];
            if (!xlog_f64_equal(a, b)) {
                is_dup = false;
                break;
            }
        } else if (ty == XLOG_TY_F32) {
            const uint32_t* col = (const uint32_t*)(uintptr_t)base;
            uint32_t a = col[row - 1];
            uint32_t b = col[row];
            if (!xlog_f32_equal(a, b)) {
                is_dup = false;
                break;
            }
        } else if (ty == XLOG_TY_U64 || ty == XLOG_TY_I64) {
            const uint64_t* col = (const uint64_t*)(uintptr_t)base;
            if (col[row - 1] != col[row]) {
                is_dup = false;
                break;
            }
        } else if (ty == XLOG_TY_U32 || ty == XLOG_TY_I32 || ty == XLOG_TY_SYMBOL) {
            const uint32_t* col = (const uint32_t*)(uintptr_t)base;
            if (col[row - 1] != col[row]) {
                is_dup = false;
                break;
            }
        } else if (ty == XLOG_TY_BOOL) {
            const uint8_t* col = (const uint8_t*)(uintptr_t)base;
            if (col[row - 1] != col[row]) {
                is_dup = false;
                break;
            }
        } else {
            // Fallback: byte compare using col_sizes[c]
            const uint8_t* col = (const uint8_t*)(uintptr_t)base;
            uint32_t sz = col_sizes[c];
            const uint8_t* a = col + (uint64_t)(row - 1) * sz;
            const uint8_t* b = col + (uint64_t)row * sz;
            for (uint32_t i = 0; i < sz; i++) {
                if (a[i] != b[i]) {
                    is_dup = false;
                    break;
                }
            }
            if (!is_dup) break;
        }
    }

    unique_mask[row] = is_dup ? 0 : 1;
}

// Fused kernel: mark_unique_columnar + multiblock_scan_phase1 (exclusive) for the unique mask.
//
// Produces:
// - unique_mask[row] (u8, 0/1)
// - prefix_sum[row] (exclusive scan of unique_mask within the block)
// - block_sums[blockIdx] (total uniques in the block)
extern "C" __global__ void mark_unique_and_scan_columnar(
    const uint64_t* __restrict__ col_ptrs,
    const uint32_t* __restrict__ col_sizes,
    const uint8_t* __restrict__ col_types,
    uint32_t num_key_cols,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint8_t* __restrict__ unique_mask,
    uint32_t* __restrict__ prefix_sum,
    uint32_t* __restrict__ block_sums
) {
    uint32_t tid = threadIdx.x;
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;

    uint32_t val = 0;
    if (row < row_cap) {
        uint32_t num_rows = *num_rows_device;
        if (num_rows > row_cap) {
            num_rows = row_cap;
        }
        if (row < num_rows) {
            uint8_t unique = 0;
            if (row == 0) {
                unique = 1;
            } else {
                bool is_dup = true;
                for (uint32_t c = 0; c < num_key_cols; c++) {
                    uint8_t ty = col_types[c];
                    uint64_t base = col_ptrs[c];

                    if (ty == XLOG_TY_F64) {
                        const uint64_t* col = (const uint64_t*)(uintptr_t)base;
                        uint64_t a = col[row - 1];
                        uint64_t b = col[row];
                        if (!xlog_f64_equal(a, b)) {
                            is_dup = false;
                            break;
                        }
                    } else if (ty == XLOG_TY_F32) {
                        const uint32_t* col = (const uint32_t*)(uintptr_t)base;
                        uint32_t a = col[row - 1];
                        uint32_t b = col[row];
                        if (!xlog_f32_equal(a, b)) {
                            is_dup = false;
                            break;
                        }
                    } else if (ty == XLOG_TY_U64 || ty == XLOG_TY_I64) {
                        const uint64_t* col = (const uint64_t*)(uintptr_t)base;
                        if (col[row - 1] != col[row]) {
                            is_dup = false;
                            break;
                        }
                    } else if (ty == XLOG_TY_U32 || ty == XLOG_TY_I32 || ty == XLOG_TY_SYMBOL) {
                        const uint32_t* col = (const uint32_t*)(uintptr_t)base;
                        if (col[row - 1] != col[row]) {
                            is_dup = false;
                            break;
                        }
                    } else if (ty == XLOG_TY_BOOL) {
                        const uint8_t* col = (const uint8_t*)(uintptr_t)base;
                        if (col[row - 1] != col[row]) {
                            is_dup = false;
                            break;
                        }
                    } else {
                        const uint8_t* col = (const uint8_t*)(uintptr_t)base;
                        uint32_t sz = col_sizes[c];
                        const uint8_t* a = col + (uint64_t)(row - 1) * sz;
                        const uint8_t* b = col + (uint64_t)row * sz;
                        for (uint32_t i = 0; i < sz; i++) {
                            if (a[i] != b[i]) {
                                is_dup = false;
                                break;
                            }
                        }
                        if (!is_dup) break;
                    }
                }
                unique = is_dup ? 0 : 1;
            }

            unique_mask[row] = unique;
            val = (uint32_t)unique;
        } else {
            unique_mask[row] = 0;
            val = 0;
        }
    }

    uint32_t exclusive = 0u;
    uint32_t inclusive = 0u;
    uint32_t block_total = 0u;
    xlog_block_scan_bit(val != 0u, exclusive, inclusive, block_total);

    if (row < row_cap) {
        prefix_sum[row] = exclusive;
    }

    if (tid == blockDim.x - 1u) {
        block_sums[blockIdx.x] = block_total;
    }
}

// Mark duplicates in a sorted array
extern "C" __global__ void mark_duplicates(
    const uint32_t* __restrict__ sorted_keys,
    uint32_t num_rows,
    uint32_t num_key_cols,
    uint32_t row_stride,
    uint8_t* __restrict__ unique_mask
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;

    if (tid == 0) {
        unique_mask[0] = 1;
        return;
    }

    bool is_duplicate = true;
    for (uint32_t k = 0; k < num_key_cols && is_duplicate; k++) {
        uint32_t curr = sorted_keys[tid * row_stride + k];
        uint32_t prev = sorted_keys[(tid - 1) * row_stride + k];
        if (curr != prev) {
            is_duplicate = false;
        }
    }

    unique_mask[tid] = is_duplicate ? 0 : 1;
}

// Compact rows based on unique mask using prefix sum offsets
extern "C" __global__ void compact_rows(
    const uint32_t* __restrict__ input,
    const uint8_t* __restrict__ unique_mask,
    const uint32_t* __restrict__ prefix_sum,
    uint32_t num_rows,
    uint32_t row_stride,
    uint32_t* __restrict__ output
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;

    if (unique_mask[tid]) {
        uint32_t out_idx = prefix_sum[tid];
        for (uint32_t c = 0; c < row_stride; c++) {
            output[out_idx * row_stride + c] = input[tid * row_stride + c];
        }
    }
}

constexpr uint32_t SORT_COLUMNS_PER_GROUP = 16;
struct SortColumns {
    const uint8_t* data[SORT_COLUMNS_PER_GROUP];
    uint8_t widths[SORT_COLUMNS_PER_GROUP];
    uint8_t types[SORT_COLUMNS_PER_GROUP];
};
static_assert(sizeof(SortColumns) == 160 && alignof(SortColumns) == 8,
              "SortColumns must match the Rust launch layout");
static_assert(offsetof(SortColumns, widths) == 128 && offsetof(SortColumns, types) == 144,
              "SortColumns field offsets must match Rust");

// Mark a boundary if any column differs from the preceding sorted row.
// Compare raw bytes so distinct NaN payloads and signed zeros survive.
extern "C" __global__ void mark_unique_full_row_bytewise(
    const __grid_constant__ SortColumns columns,
    uint32_t num_cols,
    uint32_t extend,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint8_t* __restrict__ unique_mask
) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= row_cap) return;
    if (row >= *num_rows_device) {
        unique_mask[row] = 0;
        return;
    }
    if (row == 0) {
        unique_mask[0] = 1;
        return;
    }
    // A previous launch on this stream already compared the prefix.
    if (extend && unique_mask[row]) return;
    for (uint32_t c = 0; c < num_cols; ++c) {
        uint32_t width = columns.widths[c];
        const uint8_t* curr = columns.data[c] + (uint64_t)row * width;
        const uint8_t* prev = curr - width;
        for (uint32_t i = 0; i < width; ++i) {
            if (prev[i] != curr[i]) {
                unique_mask[row] = 1;
                return;
            }
        }
    }
    unique_mask[row] = 0;
}

// Per-column typed compare matching the order convention of the project's
// multi-column sort (kernels/sort.cu). For each column, returns -1 / 0 / 1
// based on TYPED order:
//
//   * U32, U64, BOOL, SYMBOL: unsigned compare on raw bits.
//   * I32, I64: sign-flipped unsigned compare (matches `^ 0x80...`).
//   * F32, F64: totalOrder key compare via the shared
//     `xlog_f{32,64}_to_ordered_u{32,64}` helpers in `totalorder.cuh`,
//     so the binary search converges with the sort's ordering.
//
// Equality is the same as bytewise equality across all the typed branches,
// so the dedup mask kernel above and this comparator agree on equality.
__device__ __forceinline__ int32_t xlog_typed_cmp_cell(
    const uint8_t* a_cell,
    const uint8_t* b_cell,
    uint8_t ty
) {
    if (ty == XLOG_TY_F64) {
        uint64_t a, b;
        memcpy(&a, a_cell, 8);
        memcpy(&b, b_cell, 8);
        uint64_t ka = xlog_f64_to_ordered_u64(a);
        uint64_t kb = xlog_f64_to_ordered_u64(b);
        if (ka < kb) return -1;
        if (ka > kb) return 1;
        return 0;
    } else if (ty == XLOG_TY_F32) {
        uint32_t a, b;
        memcpy(&a, a_cell, 4);
        memcpy(&b, b_cell, 4);
        uint32_t ka = xlog_f32_to_ordered_u32(a);
        uint32_t kb = xlog_f32_to_ordered_u32(b);
        if (ka < kb) return -1;
        if (ka > kb) return 1;
        return 0;
    } else if (ty == XLOG_TY_U64) {
        uint64_t a, b;
        memcpy(&a, a_cell, 8);
        memcpy(&b, b_cell, 8);
        if (a < b) return -1;
        if (a > b) return 1;
        return 0;
    } else if (ty == XLOG_TY_I64) {
        uint64_t a, b;
        memcpy(&a, a_cell, 8);
        memcpy(&b, b_cell, 8);
        a ^= 0x8000000000000000ull;
        b ^= 0x8000000000000000ull;
        if (a < b) return -1;
        if (a > b) return 1;
        return 0;
    } else if (ty == XLOG_TY_U32 || ty == XLOG_TY_SYMBOL) {
        uint32_t a, b;
        memcpy(&a, a_cell, 4);
        memcpy(&b, b_cell, 4);
        if (a < b) return -1;
        if (a > b) return 1;
        return 0;
    } else if (ty == XLOG_TY_I32) {
        uint32_t a, b;
        memcpy(&a, a_cell, 4);
        memcpy(&b, b_cell, 4);
        a ^= 0x80000000u;
        b ^= 0x80000000u;
        if (a < b) return -1;
        if (a > b) return 1;
        return 0;
    } else if (ty == XLOG_TY_BOOL) {
        if (a_cell[0] < b_cell[0]) return -1;
        if (a_cell[0] > b_cell[0]) return 1;
        return 0;
    }
    return 0;
}

// Positions refer to the order from the preceding (less significant)
// group. Break ties by position, never by the original row of a later pass.
__device__ __forceinline__ int32_t xlog_small_sort_cmp_index(
    uint32_t lhs,
    uint32_t rhs,
    const SortColumns& columns,
    uint32_t num_cols,
    const uint32_t* previous
) {
    const uint32_t sentinel = 0xffffffffu;
    if (lhs == rhs) return 0;
    if (lhs == sentinel) return 1;
    if (rhs == sentinel) return -1;

    const uint32_t left = previous ? previous[lhs] : lhs;
    const uint32_t right = previous ? previous[rhs] : rhs;
    for (uint32_t c = 0; c < num_cols; ++c) {
        const uint8_t* col = columns.data[c];
        uint32_t width = columns.widths[c];
        int32_t cmp = xlog_typed_cmp_cell(col + (uint64_t)left * width,
                                          col + (uint64_t)right * width, columns.types[c]);
        if (cmp != 0) return cmp;
    }
    return lhs < rhs ? -1 : 1;
}

// Every thread executes every stage. Pairs are disjoint within a stage.
__device__ __forceinline__ void xlog_bitonic_sort_positions(
    uint32_t* indices, uint32_t n_pad, const SortColumns& columns,
    uint32_t num_cols, const uint32_t* previous
) {
    uint32_t half_pad = n_pad >> 1;
    for (uint32_t k = 2u; k <= n_pad; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            uint32_t low_mask = j - 1u;
            for (uint32_t pair_idx = threadIdx.x; pair_idx < half_pad; pair_idx += blockDim.x) {
                uint32_t a = ((pair_idx & ~low_mask) << 1) | (pair_idx & low_mask);
                uint32_t b = a | j;
                bool ascending = ((a & k) == 0u);
                uint32_t lhs = indices[a];
                uint32_t rhs = indices[b];
                int32_t cmp = xlog_small_sort_cmp_index(
                    lhs, rhs, columns, num_cols, previous);
                bool swap = ascending ? (cmp > 0) : (cmp < 0);
                if (swap) {
                    indices[a] = rhs;
                    indices[b] = lhs;
                }
            }
            __syncthreads();
        }
    }
}

// One block sorts the positions in each group using 16 KiB of shared memory.
extern "C" __global__ __launch_bounds__(1024, 1) void small_sort_full_row_indices_typed(
    const __grid_constant__ SortColumns columns,
    uint32_t num_cols,
    uint32_t extend,
    const uint32_t* __restrict__ num_rows_device,
    uint32_t row_cap,
    uint32_t* __restrict__ out_indices
) {
    __shared__ uint32_t indices[4096];
    const uint32_t sentinel = 0xffffffffu;
    uint32_t tid = threadIdx.x;
    uint32_t bdim = blockDim.x;
    uint32_t n = *num_rows_device;
    if (n > row_cap) n = row_cap;
    if (n > 4096u) n = 4096u;

    uint32_t n_pad = 2u;
    while (n_pad < n) {
        n_pad <<= 1;
    }

    for (uint32_t idx = tid; idx < n_pad; idx += bdim) {
        indices[idx] = (idx < n) ? idx : sentinel;
    }
    __syncthreads();

    xlog_bitonic_sort_positions(indices, n_pad, columns, num_cols,
                                extend ? out_indices : nullptr);

    if (extend) {
        // The launch flag is uniform. Resolve every position before any
        // thread overwrites the preceding permutation in global memory.
        for (uint32_t idx = tid; idx < n; idx += bdim) {
            indices[idx] = out_indices[indices[idx]];
        }
        __syncthreads();
    }
    for (uint32_t idx = tid; idx < n; idx += bdim) {
        out_indices[idx] = indices[idx];
    }
}

// Pass addresses as launch parameters. Each group refines the interval of
// right rows equal on every preceding column in the canonical sort order.
constexpr uint32_t DIFF_COLUMNS_PER_GROUP = 16;
struct DiffColumns {
    const uint8_t* left[DIFF_COLUMNS_PER_GROUP];
    const uint8_t* right[DIFF_COLUMNS_PER_GROUP];
    uint8_t widths[DIFF_COLUMNS_PER_GROUP];
    uint8_t types[DIFF_COLUMNS_PER_GROUP];
};
static_assert(sizeof(DiffColumns) == 288 && alignof(DiffColumns) == 8,
              "DiffColumns must match the Rust launch layout");

__device__ __forceinline__ int32_t compare_diff_group(
    const DiffColumns& columns, uint32_t count, uint32_t row, uint32_t probe
) {
    for (uint32_t c = 0; c < count; ++c) {
        const uint32_t width = columns.widths[c];
        const int32_t cmp = xlog_typed_cmp_cell(
            columns.left[c] + (uint64_t)row * width,
            columns.right[c] + (uint64_t)probe * width,
            columns.types[c]);
        if (cmp != 0) return cmp;
    }
    return 0;
}

// A final group only needs an equality test. Earlier groups keep all ties
// for the next launch, since the remaining columns can still differ.
__device__ __forceinline__ bool narrow_diff_range(
    const DiffColumns& columns, uint32_t count, uint32_t row, bool last,
    uint32_t& lo, uint32_t& hi
) {
    const uint32_t end = hi;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        const int32_t cmp = compare_diff_group(columns, count, row, mid);
        if (cmp == 0 && last) return true;
        if (cmp > 0) lo = mid + 1;
        else hi = mid;
    }
    if (last) return false;

    uint32_t upper = lo;
    hi = end;
    while (upper < hi) {
        const uint32_t mid = upper + ((hi - upper) >> 1);
        if (compare_diff_group(columns, count, row, mid) < 0) hi = mid;
        else upper = mid + 1;
    }
    return false;
}

// Set keep_mask[row] iff this row of the left set has no match in the right.
// Both counts are logical device lengths. Unused capacity must never match.
extern "C" __global__ void mark_diff_full_row_typed_sorted(
    const __grid_constant__ DiffColumns columns,
    uint32_t first_column,
    uint32_t arity,
    const uint32_t* num_a_device,
    uint32_t a_cap,
    const uint32_t* num_b_device,
    uint32_t b_cap,
    uint64_t* __restrict__ ranges,
    uint8_t* __restrict__ keep_mask
) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= a_cap) return;
    if (row >= *num_a_device) {
        keep_mask[row] = 0;
        return;
    }

    const uint32_t remaining = arity - first_column;
    const bool last = remaining <= DIFF_COLUMNS_PER_GROUP;
    const uint32_t count = last ? remaining : DIFF_COLUMNS_PER_GROUP;
    uint32_t lo = 0;
    uint32_t hi = *num_b_device;
    if (hi > b_cap) hi = b_cap;
    if (first_column != 0) {
        const uint64_t range = ranges[row];
        lo = (uint32_t)range;
        hi = (uint32_t)(range >> 32);
    }
    const bool found = narrow_diff_range(columns, count, row, last, lo, hi);
    if (last) {
        keep_mask[row] = !found;
    } else {
        ranges[row] = ((uint64_t)hi << 32) | lo;
    }
}
