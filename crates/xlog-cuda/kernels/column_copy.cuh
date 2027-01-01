#pragma once

#include <cstddef>
#include <cstdint>

// Passed by value. Each block row selects one source and destination pair.
struct ColumnCopies {
    const uint8_t* src[16];
    uint8_t* dst[16];
    uint8_t widths[16];

    __device__ __forceinline__ void copy(uint64_t src_row, uint64_t dst_row) const {
        const uint32_t col = blockIdx.y;
        const uint8_t* input = src[col];
        uint8_t* output = dst[col];
        const uint32_t width = widths[col];
        const uintptr_t addresses = reinterpret_cast<uintptr_t>(input) |
                                    reinterpret_cast<uintptr_t>(output);

        // Both row indices are already 64-bit before scaling, including for
        // typed loads and stores whose byte offsets can exceed 4 GiB.
        if (width == 8u && (addresses & 7u) == 0u) {
            reinterpret_cast<uint64_t*>(output)[dst_row] =
                reinterpret_cast<const uint64_t*>(input)[src_row];
        } else if (width == 4u && (addresses & 3u) == 0u) {
            reinterpret_cast<uint32_t*>(output)[dst_row] =
                reinterpret_cast<const uint32_t*>(input)[src_row];
        } else {
            const uint64_t from = src_row * width;
            const uint64_t to = dst_row * width;
            for (uint32_t byte = 0; byte < width; ++byte) {
                output[to + byte] = input[from + byte];
            }
        }
    }
};

static_assert(sizeof(ColumnCopies) == 272 && alignof(ColumnCopies) == 8,
              "ColumnCopies size and alignment must match Rust");
static_assert(offsetof(ColumnCopies, src) == 0 &&
              offsetof(ColumnCopies, dst) == 128 &&
              offsetof(ColumnCopies, widths) == 256,
              "ColumnCopies offsets must match Rust");
