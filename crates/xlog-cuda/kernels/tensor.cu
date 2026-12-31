// Dense numerical operations. Matrix products are dispatched through cuBLAS.
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include "philox.cuh"

static __device__ __forceinline__ float from_bf16(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

static __device__ __forceinline__ uint16_t to_bf16(float value) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return static_cast<uint16_t>((bits >> 16) | 0x40U);
    return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

static __device__ float block_sum(float value) {
    __shared__ float warps[8];
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
    for (unsigned offset = 16; offset; offset >>= 1) value += __shfl_down_sync(0xffffffffU, value, offset);
    if (lane == 0) warps[warp] = value;
    __syncthreads();
    value = threadIdx.x < 8 ? warps[lane] : 0.0f;
    if (warp == 0) {
        for (unsigned offset = 16; offset; offset >>= 1) value += __shfl_down_sync(0xffffffffU, value, offset);
        if (lane == 0) warps[0] = value;
    }
    __syncthreads();
    const float result = warps[0];
    __syncthreads();
    return result;
}

static __device__ float block_max(float value) {
    __shared__ float warps[8];
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
    for (unsigned offset = 16; offset; offset >>= 1) value = fmaxf(value, __shfl_down_sync(0xffffffffU, value, offset));
    if (lane == 0) warps[warp] = value;
    __syncthreads();
    value = threadIdx.x < 8 ? warps[lane] : -INFINITY;
    if (warp == 0) {
        for (unsigned offset = 16; offset; offset >>= 1) value = fmaxf(value, __shfl_down_sync(0xffffffffU, value, offset));
        if (lane == 0) warps[0] = value;
    }
    __syncthreads();
    const float result = warps[0];
    __syncthreads();
    return result;
}

extern "C" __global__ void tensor_attention_mass_f32(
    const uint16_t* probabilities, float* output, uint32_t sequence,
    uint32_t heads, uint32_t query, uint32_t key
) {
    float sum = 0.0f;
    for (uint32_t head = threadIdx.x; head < heads; head += blockDim.x) {
        const uint64_t row = static_cast<uint64_t>(head) * sequence + query;
        sum += from_bf16(probabilities[row * sequence + key]);
    }
    sum = block_sum(sum);
    if (threadIdx.x == 0) output[0] = sum / static_cast<float>(heads);
}

extern "C" __global__ void tensor_attention_row_kl_f32(
    const uint16_t* p_on, const uint16_t* p_off, float* output,
    uint32_t sequence, uint32_t heads
) {
    const uint32_t query = blockIdx.x;
    if (query >= sequence) return;
    float total_kl = 0.0f;
    for (uint32_t head = 0; head < heads; ++head) {
        const uint64_t start = (static_cast<uint64_t>(head) * sequence + query) * sequence;
        float head_kl = 0.0f;
        for (uint32_t key = threadIdx.x; key < sequence; key += blockDim.x) {
            const float p = from_bf16(p_on[start + key]);
            const float q = from_bf16(p_off[start + key]);
            if (!(p <= 0.0f) || !isfinite(q)) {
                head_kl += p * logf((p + 1.0e-8f) / (q + 1.0e-8f));
            }
        }
        head_kl = block_sum(head_kl);
        if (threadIdx.x == 0) {
            total_kl += head_kl < 0.0f ? 0.0f : head_kl;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        output[query] = total_kl / static_cast<float>(heads);
    }
}

extern "C" __global__ void tensor_embedding_bf16(
    const uint32_t* tokens, const uint16_t* weight, uint16_t* output,
    uint64_t elements, uint32_t width
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = weight[static_cast<uint64_t>(tokens[i / width]) * width + i % width];
}

// Each block owns a complete row. The same centered variance defines the
// forward normalization and its adjoint, including when a row is constant.
template <bool backward>
static __device__ void layer_norm_row(const float* x, const float* dy, float* out,
                                      uint32_t width, float epsilon) {
    const uint64_t base = static_cast<uint64_t>(blockIdx.x) * width;
    float sum = 0.0f;
    for (uint32_t j = threadIdx.x; j < width; j += blockDim.x) sum += x[base + j];
    const float mean = block_sum(sum) / width;
    __syncthreads();
    float variance = 0.0f;
    for (uint32_t j = threadIdx.x; j < width; j += blockDim.x) {
        const float centered = x[base + j] - mean;
        variance += centered * centered;
    }
    const float inverse = rsqrtf(block_sum(variance) / width + epsilon);
    float dy_mean = 0.0f, product_mean = 0.0f;
    if (backward) {
        __syncthreads();
        float total = 0.0f, product = 0.0f;
        for (uint32_t j = threadIdx.x; j < width; j += blockDim.x) {
            total += dy[base + j];
            product += dy[base + j] * (x[base + j] - mean) * inverse;
        }
        dy_mean = block_sum(total) / width;
        __syncthreads();
        product_mean = block_sum(product) / width;
    }
    for (uint32_t j = threadIdx.x; j < width; j += blockDim.x) {
        const float normalized = (x[base + j] - mean) * inverse;
        out[base + j] = backward ? inverse * (dy[base + j] - dy_mean - normalized * product_mean) : normalized;
    }
}

extern "C" __global__ void tensor_layer_norm_f32(
    const float* x, float* output, uint32_t width, float epsilon
) {
    layer_norm_row<false>(x, nullptr, output, width, epsilon);
}

extern "C" __global__ void tensor_layer_norm_vjp_f32(
    const float* x, const float* dy, float* output, uint32_t width, float epsilon
) {
    layer_norm_row<true>(x, dy, output, width, epsilon);
}

// Copy a contiguous set of columns between aligned row-major matrices.
extern "C" __global__ void tensor_copy_columns_f32(
    const float* input, float* output, uint64_t elements, uint32_t width,
    uint32_t input_stride, uint32_t output_stride, uint32_t input_offset, uint32_t output_offset
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) {
        const uint64_t row = i / width;
        output[row * output_stride + output_offset + i % width] =
            input[row * input_stride + input_offset + i % width];
    }
}

extern "C" __global__ void tensor_rms_norm_bf16(
    const uint16_t* input, const uint16_t* weight, uint16_t* output,
    uint32_t width, float epsilon
) {
    const uint64_t start = static_cast<uint64_t>(blockIdx.x) * width;
    float sum = 0.0f;
    for (uint32_t column = threadIdx.x; column < width; column += blockDim.x) {
        const float x = from_bf16(input[start + column]);
        sum += x * x;
    }
    const float inverse = rsqrtf(block_sum(sum) / static_cast<float>(width) + epsilon);
    for (uint32_t column = threadIdx.x; column < width; column += blockDim.x) {
        // The reference casts the normalized activation before multiplying its BF16 scale.
        const uint16_t normalized = to_bf16(from_bf16(input[start + column]) * inverse);
        output[start + column] = to_bf16(from_bf16(normalized) * from_bf16(weight[column]));
    }
}

extern "C" __global__ void tensor_rotary_bf16(
    const uint16_t* input, uint16_t* output, uint64_t elements,
    uint32_t heads, uint32_t head_dim, float theta
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const uint32_t column = i % head_dim;
    const uint32_t half = head_dim / 2;
    const uint64_t position = i / (static_cast<uint64_t>(heads) * head_dim);
    const float inverse = 1.0f / powf(theta, static_cast<float>(2 * (column % half)) / head_dim);
    const float angle = static_cast<float>(position) * inverse;
    const float cosine = from_bf16(to_bf16(cosf(angle)));
    const float sine = from_bf16(to_bf16(sinf(angle)));
    const uint64_t partner = column < half ? i + half : i - half;
    const float rotated = (column < half ? -1.0f : 1.0f) * from_bf16(input[partner]);
    const float left = from_bf16(to_bf16(from_bf16(input[i]) * cosine));
    const float right = from_bf16(to_bf16(rotated * sine));
    output[i] = to_bf16(left + right);
}

extern "C" __global__ void tensor_rotary_2d_bf16(
    const uint16_t* input, uint16_t* output, uint64_t elements,
    uint32_t heads, uint32_t head_dim, uint32_t grid_side, float theta
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const uint64_t position = i / (static_cast<uint64_t>(heads) * head_dim);
    if (position == 0) {
        output[i] = input[i];
        return;
    }
    const uint32_t column = i % head_dim;
    const uint32_t axis_dim = head_dim / 2;
    const uint32_t quarter = head_dim / 4;
    const bool is_col = column >= axis_dim;
    const uint32_t local = is_col ? (column - axis_dim) : column;
    const uint64_t patch = position - 1;
    const uint64_t coord = is_col ? (patch % grid_side) : (patch / grid_side);
    const float inverse = 1.0f / powf(theta, static_cast<float>(2 * (local % quarter)) / static_cast<float>(axis_dim));
    const float angle = static_cast<float>(coord) * inverse;
    const float cosine = from_bf16(to_bf16(cosf(angle)));
    const float sine = from_bf16(to_bf16(sinf(angle)));
    const bool first_half = local < quarter;
    const uint64_t partner = first_half ? (i + quarter) : (i - quarter);
    const float rotated = (first_half ? -1.0f : 1.0f) * from_bf16(input[partner]);
    const float left = from_bf16(to_bf16(from_bf16(input[i]) * cosine));
    const float right = from_bf16(to_bf16(rotated * sine));
    output[i] = to_bf16(left + right);
}

extern "C" __global__ void tensor_add_bf16(
    const uint16_t* left, const uint16_t* right, uint16_t* output, uint64_t elements
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = to_bf16(from_bf16(left[i]) + from_bf16(right[i]));
}

extern "C" __global__ void tensor_silu_gate_bf16(
    const uint16_t* gate, const uint16_t* value, uint16_t* output, uint64_t elements
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) {
        const float x = from_bf16(gate[i]);
        const float activated = from_bf16(to_bf16(x / (1.0f + expf(-x))));
        output[i] = to_bf16(activated * from_bf16(value[i]));
    }
}

extern "C" __global__ void tensor_attention_pack_bf16(
    const uint16_t* input, uint16_t* output, uint64_t elements,
    uint32_t sequence, uint32_t heads, uint32_t source_heads, uint32_t head_dim
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const uint32_t column = i % head_dim;
    const uint64_t row = i / head_dim;
    const uint32_t position = row % sequence;
    const uint32_t head = row / sequence;
    const uint32_t source_head = head / (heads / source_heads);
    output[i] = input[(static_cast<uint64_t>(position) * source_heads + source_head) * head_dim + column];
}

extern "C" __global__ void tensor_attention_unpack_bf16(
    const uint16_t* input, uint16_t* output, uint64_t elements,
    uint32_t sequence, uint32_t heads, uint32_t head_dim
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const uint32_t column = i % head_dim;
    const uint64_t row = i / head_dim;
    const uint32_t head = row % heads;
    const uint32_t position = row / heads;
    output[i] = input[(static_cast<uint64_t>(head) * sequence + position) * head_dim + column];
}

extern "C" __global__ void tensor_attention_softmax_bf16(
    const uint16_t* scores, uint16_t* probabilities, uint32_t sequence, float scale, uint32_t bidirectional
) {
    const uint32_t visible = bidirectional ? sequence : blockIdx.x % sequence + 1;
    const uint64_t start = static_cast<uint64_t>(blockIdx.x) * sequence;
    float maximum = -INFINITY;
    for (uint32_t key = threadIdx.x; key < visible; key += blockDim.x) {
        const float score = from_bf16(to_bf16(from_bf16(scores[start + key]) * scale));
        maximum = fmaxf(maximum, score);
    }
    maximum = block_max(maximum);
    float denominator = 0.0f;
    for (uint32_t key = threadIdx.x; key < visible; key += blockDim.x) {
        const float score = from_bf16(to_bf16(from_bf16(scores[start + key]) * scale));
        denominator += expf(score - maximum);
    }
    denominator = block_sum(denominator);
    for (uint32_t key = threadIdx.x; key < sequence; key += blockDim.x) {
        float probability = 0.0f;
        if (key < visible) {
            const float score = from_bf16(to_bf16(from_bf16(scores[start + key]) * scale));
            probability = expf(score - maximum) / denominator;
        }
        probabilities[start + key] = to_bf16(probability);
    }
}

extern "C" __global__ void tensor_attention_softmax_coo_bf16(
    const uint16_t* scores,
    uint16_t* probabilities,
    const uint32_t* csr_row_ptr,
    const uint32_t* csr_col_idx,
    const uint32_t* csr_rule_slot,
    const float* csr_edge_val,
    const float* head_rule_weights,
    uint32_t sequence,
    uint32_t num_rules,
    float scale,
    uint32_t bidirectional
) {
    extern __shared__ float smem_bias[];
    const uint32_t head = blockIdx.x / sequence;
    const uint32_t q_row = blockIdx.x % sequence;
    const uint32_t visible = bidirectional ? sequence : q_row + 1;
    const uint64_t start = static_cast<uint64_t>(blockIdx.x) * sequence;

    for (uint32_t key = threadIdx.x; key < sequence; key += blockDim.x) {
        smem_bias[key] = 0.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint32_t e_begin = csr_row_ptr[q_row];
        const uint32_t e_end = csr_row_ptr[q_row + 1];
        const float* w_head = head_rule_weights + static_cast<uint64_t>(head) * num_rules;
        for (uint32_t e = e_begin; e < e_end; ++e) {
            const uint32_t k_col = csr_col_idx[e];
            const uint32_t r = csr_rule_slot[e];
            if (k_col < sequence && r < num_rules) {
                smem_bias[k_col] += w_head[r] * csr_edge_val[e];
            }
        }
    }
    __syncthreads();

    float maximum = -INFINITY;
    for (uint32_t key = threadIdx.x; key < visible; key += blockDim.x) {
        const float score = from_bf16(to_bf16(from_bf16(scores[start + key]) * scale)) + smem_bias[key];
        maximum = fmaxf(maximum, score);
    }
    maximum = block_max(maximum);
    float denominator = 0.0f;
    for (uint32_t key = threadIdx.x; key < visible; key += blockDim.x) {
        const float score = from_bf16(to_bf16(from_bf16(scores[start + key]) * scale)) + smem_bias[key];
        denominator += expf(score - maximum);
    }
    denominator = block_sum(denominator);
    for (uint32_t key = threadIdx.x; key < sequence; key += blockDim.x) {
        float probability = 0.0f;
        if (key < visible) {
            const float score = from_bf16(to_bf16(from_bf16(scores[start + key]) * scale)) + smem_bias[key];
            probability = expf(score - maximum) / denominator;
        }
        probabilities[start + key] = to_bf16(probability);
    }
}

extern "C" __global__ void tensor_prediction_row_bf16(
    const uint16_t* input, uint16_t* output, uint32_t width, uint32_t position
) {
    const uint32_t column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column < width) output[column] = input[static_cast<uint64_t>(position) * width + column];
}

extern "C" __global__ void tensor_bf16_to_f32(
    const uint16_t* input, float* output, uint64_t elements
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = from_bf16(input[i]);
}

extern "C" __global__ void tensor_bf16_to_f32_flag_nonfinite(
    const uint16_t* input, float* output, uint32_t* nonfinite_flag, uint64_t elements
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const float value = from_bf16(input[i]);
    output[i] = value;
    if (!isfinite(value)) nonfinite_flag[0] = 1U;
}

extern "C" __global__ void tensor_select_f32(
    const float* input, const uint32_t* indices, float* output, uint32_t count
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = input[indices[i]];
}

struct LogitMaximum {
    float score;
    uint32_t token;
};

static __device__ LogitMaximum logit_maximum(LogitMaximum a, LogitMaximum b) {
    return b.score > a.score || (b.score == a.score && b.token < a.token) ? b : a;
}

// Both launches use exactly 256 threads. Five u32 words retain the original FP32
// score bits, both token IDs and a flag covering every nonfinite input, even masked.
static __device__ void block_logit_selection(
    LogitMaximum raw, LogitMaximum selected, uint32_t invalid, uint32_t* output
) {
    __shared__ uint32_t warps[8][5];
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
    for (unsigned offset = 16; offset; offset >>= 1) {
        raw = logit_maximum(raw, {__shfl_down_sync(0xffffffffU, raw.score, offset),
                                 __shfl_down_sync(0xffffffffU, raw.token, offset)});
        selected = logit_maximum(selected, {__shfl_down_sync(0xffffffffU, selected.score, offset),
                                           __shfl_down_sync(0xffffffffU, selected.token, offset)});
        invalid |= __shfl_down_sync(0xffffffffU, invalid, offset);
    }
    if (lane == 0) {
        warps[warp][0] = raw.token;
        warps[warp][1] = __float_as_uint(raw.score);
        warps[warp][2] = selected.token;
        warps[warp][3] = __float_as_uint(selected.score);
        warps[warp][4] = invalid;
    }
    __syncthreads();
    if (warp == 0) {
        raw = lane < 8 ? LogitMaximum{__uint_as_float(warps[lane][1]), warps[lane][0]}
                       : LogitMaximum{-INFINITY, UINT32_MAX};
        selected = lane < 8 ? LogitMaximum{__uint_as_float(warps[lane][3]), warps[lane][2]}
                            : LogitMaximum{-INFINITY, UINT32_MAX};
        invalid = lane < 8 ? warps[lane][4] : 0;
        for (unsigned offset = 16; offset; offset >>= 1) {
            raw = logit_maximum(raw, {__shfl_down_sync(0xffffffffU, raw.score, offset),
                                     __shfl_down_sync(0xffffffffU, raw.token, offset)});
            selected = logit_maximum(selected, {__shfl_down_sync(0xffffffffU, selected.score, offset),
                                               __shfl_down_sync(0xffffffffU, selected.token, offset)});
            invalid |= __shfl_down_sync(0xffffffffU, invalid, offset);
        }
        if (lane == 0) {
            output[0] = raw.token;
            output[1] = __float_as_uint(raw.score);
            output[2] = selected.token;
            output[3] = __float_as_uint(selected.score);
            output[4] = invalid;
        }
    }
}

extern "C" __global__ void tensor_greedy_partial_f32(
    const float* logits, const uint8_t* mask, uint32_t* partials, uint32_t vocabulary
) {
    LogitMaximum raw{-INFINITY, UINT32_MAX}, selected{-INFINITY, UINT32_MAX};
    uint32_t invalid = 0;
    for (uint32_t token = blockIdx.x * blockDim.x + threadIdx.x;
         token < vocabulary; token += gridDim.x * blockDim.x) {
        const float score = logits[token];
        if (!isfinite(score)) { invalid = 1; continue; }
        raw = logit_maximum(raw, {score, token});
        if (!mask || (mask[token / 8] & (1U << (token % 8))))
            selected = logit_maximum(selected, {score, token});
    }
    block_logit_selection(raw, selected, invalid, partials + blockIdx.x * 5);
}

extern "C" __global__ void tensor_greedy_reduce_f32(
    const uint32_t* partials, const uint32_t* extra_nonfinite, uint32_t* output, uint32_t count
) {
    LogitMaximum raw{-INFINITY, UINT32_MAX}, selected{-INFINITY, UINT32_MAX};
    uint32_t invalid = (extra_nonfinite && extra_nonfinite[0] != 0U) ? 1U : 0U;
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        const uint32_t* row = partials + i * 5;
        raw = logit_maximum(raw, {__uint_as_float(row[1]), row[0]});
        selected = logit_maximum(selected, {__uint_as_float(row[3]), row[2]});
        invalid |= row[4];
    }
    block_logit_selection(raw, selected, invalid, output);
}

struct LogitSample {
    double rank;
    uint32_t token;
};

static __device__ LogitSample logit_sample_maximum(LogitSample a, LogitSample b) {
    return b.rank > a.rank || (b.rank == a.rank && b.token < a.token) ? b : a;
}

// The returned winner is consumed only by thread zero of a 256-thread block.
static __device__ LogitSample block_logit_sample(LogitSample selected) {
    __shared__ LogitSample warps[8];
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
    for (unsigned offset = 16; offset; offset >>= 1) {
        selected = logit_sample_maximum(selected,
            {__shfl_down_sync(0xffffffffU, selected.rank, offset),
             __shfl_down_sync(0xffffffffU, selected.token, offset)});
    }
    if (lane == 0) warps[warp] = selected;
    __syncthreads();
    if (warp == 0) {
        selected = lane < 8 ? warps[lane] : LogitSample{-INFINITY, UINT32_MAX};
        for (unsigned offset = 16; offset; offset >>= 1) {
            selected = logit_sample_maximum(selected,
                {__shfl_down_sync(0xffffffffU, selected.rank, offset),
                 __shfl_down_sync(0xffffffffU, selected.token, offset)});
        }
    }
    return selected;
}

extern "C" __global__ void tensor_categorical_partial_f32(
    const float* logits, const uint8_t* mask, const uint32_t* maxima,
    uint64_t* partials, uint32_t vocabulary, uint64_t seed, uint64_t sequence,
    uint32_t position
) {
    LogitSample selected{-INFINITY, UINT32_MAX};
    // Maxima cover the entire row's finiteness, including disallowed tokens.
    if (maxima[4] == 0 && maxima[2] < vocabulary) {
        const double anchor = double(__uint_as_float(maxima[3]));
        const uint32_t key[2] = {uint32_t(seed), uint32_t(seed >> 32)};
        for (uint32_t token = blockIdx.x * blockDim.x + threadIdx.x;
             token < vocabulary; token += gridDim.x * blockDim.x) {
            if (mask && !(mask[token / 8] & (1U << (token % 8)))) continue;
            const uint32_t counter[4] = {
                token, position, uint32_t(sequence), uint32_t(sequence >> 32)
            };
            uint32_t random[4];
            philox4x32_10(random, counter, key);
            const uint64_t bits = (uint64_t(random[0]) << 20) | (random[1] >> 12);
            const double u = (double(bits) + 0.5) * 0x1p-52;
            // Center before adding noise so equal large logits retain the draw.
            const double rank = (double(logits[token]) - anchor) - log(-log(u));
            selected = logit_sample_maximum(selected, {rank, token});
        }
    }
    selected = block_logit_sample(selected);
    if (threadIdx.x == 0) {
        partials[blockIdx.x * 2] = uint64_t(__double_as_longlong(selected.rank));
        partials[blockIdx.x * 2 + 1] = selected.token;
    }
}

extern "C" __global__ void tensor_categorical_reduce_f32(
    const float* logits, const uint32_t* maxima, const uint64_t* partials,
    uint32_t* output, uint32_t count
) {
    LogitSample selected{-INFINITY, UINT32_MAX};
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        selected = logit_sample_maximum(selected,
            {__longlong_as_double(static_cast<long long>(partials[i * 2])),
             uint32_t(partials[i * 2 + 1])});
    }
    selected = block_logit_sample(selected);
    if (threadIdx.x == 0) {
        output[0] = maxima[0];
        output[1] = maxima[1];
        output[2] = selected.token;
        output[3] = selected.token == UINT32_MAX ? 0 : __float_as_uint(logits[selected.token]);
        output[4] = maxima[4];
    }
}

extern "C" __global__ void tensor_check_finite_f32(
    const float* input, float* invalid, uint64_t elements
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements && !isfinite(input[i])) atomicExch(invalid, 1.0f);
}

// Cotangents and optimizer state stay FP32. Casts in the BF16 forward use the
// declared straight-through surrogate; no derivative is assigned to token IDs.
extern "C" __global__ void tensor_fill_f32(float* output, uint64_t elements) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = 0.0f;
}

extern "C" __global__ void tensor_accumulate_f32(
    const float* left, const float* right, float* output, uint64_t elements
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = left[i] + right[i];
}

extern "C" __global__ void tensor_scale_f32(
    const float* input, float* output, uint64_t elements, float scale
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = input[i] * scale;
}

extern "C" __global__ void tensor_rms_norm_vjp_f32(
    const uint16_t* input, const uint16_t* weight, const float* cotangent,
    float* output, uint32_t width, float epsilon
) {
    const uint64_t start = static_cast<uint64_t>(blockIdx.x) * width;
    float square = 0.0f, product = 0.0f;
    for (uint32_t column = threadIdx.x; column < width; column += blockDim.x) {
        const float x = from_bf16(input[start + column]);
        square += x * x;
        product += x * from_bf16(weight[column]) * cotangent[start + column];
    }
    const float inverse = rsqrtf(block_sum(square) / static_cast<float>(width) + epsilon);
    __syncthreads();
    const float correction = block_sum(product) * inverse * inverse * inverse / static_cast<float>(width);
    for (uint32_t column = threadIdx.x; column < width; column += blockDim.x) {
        output[start + column] = inverse * from_bf16(weight[column]) * cotangent[start + column]
            - from_bf16(input[start + column]) * correction;
    }
}

extern "C" __global__ void tensor_rotary_vjp_f32(
    const float* cotangent, float* output, uint64_t elements,
    uint32_t heads, uint32_t head_dim, float theta
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const uint32_t column = i % head_dim, half = head_dim / 2;
    const uint64_t position = i / (static_cast<uint64_t>(heads) * head_dim);
    const float inverse = 1.0f / powf(theta, static_cast<float>(2 * (column % half)) / head_dim);
    const float angle = static_cast<float>(position) * inverse;
    const float cosine = from_bf16(to_bf16(cosf(angle)));
    const float sine = from_bf16(to_bf16(sinf(angle)));
    const uint64_t partner = column < half ? i + half : i - half;
    output[i] = cosine * cotangent[i] + (column < half ? sine : -sine) * cotangent[partner];
}

extern "C" __global__ void tensor_rotary_2d_vjp_f32(
    const float* cotangent, float* output, uint64_t elements,
    uint32_t heads, uint32_t head_dim, uint32_t grid_side, float theta
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const uint64_t position = i / (static_cast<uint64_t>(heads) * head_dim);
    if (position == 0) {
        output[i] = cotangent[i];
        return;
    }
    const uint32_t column = i % head_dim;
    const uint32_t axis_dim = head_dim / 2;
    const uint32_t quarter = head_dim / 4;
    const bool is_col = column >= axis_dim;
    const uint32_t local = is_col ? (column - axis_dim) : column;
    const uint64_t patch = position - 1;
    const uint64_t coord = is_col ? (patch % grid_side) : (patch / grid_side);
    const float inverse = 1.0f / powf(theta, static_cast<float>(2 * (local % quarter)) / static_cast<float>(axis_dim));
    const float angle = static_cast<float>(coord) * inverse;
    const float cosine = from_bf16(to_bf16(cosf(angle)));
    const float sine = from_bf16(to_bf16(sinf(angle)));
    const bool first_half = local < quarter;
    const uint64_t partner = first_half ? (i + quarter) : (i - quarter);
    output[i] = cosine * cotangent[i] + (first_half ? sine : -sine) * cotangent[partner];
}

extern "C" __global__ void tensor_silu_gate_vjp_f32(
    const uint16_t* gate, const uint16_t* value, const float* cotangent,
    float* gate_gradient, float* value_gradient, uint64_t elements
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const float x = from_bf16(gate[i]);
    const float sigmoid = 1.0f / (1.0f + expf(-x));
    gate_gradient[i] = cotangent[i] * from_bf16(value[i]) * sigmoid * (1.0f + x * (1.0f - sigmoid));
    value_gradient[i] = cotangent[i] * from_bf16(to_bf16(x / (1.0f + expf(-x))));
}

extern "C" __global__ void tensor_prediction_row_vjp_f32(
    const float* cotangent, float* output, uint64_t elements, uint32_t width, uint32_t position
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = i / width == position ? cotangent[i % width] : 0.0f;
}

extern "C" __global__ void tensor_attention_pack_f32(
    const float* input, float* output, uint64_t elements,
    uint32_t sequence, uint32_t heads, uint32_t source_heads, uint32_t head_dim
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const uint32_t column = i % head_dim;
    const uint64_t row = i / head_dim;
    const uint32_t position = row % sequence, head = row / sequence;
    const uint32_t source_head = head / (heads / source_heads);
    output[i] = input[(static_cast<uint64_t>(position) * source_heads + source_head) * head_dim + column];
}

extern "C" __global__ void tensor_attention_reduce_f32(
    const float* input, float* output, uint64_t elements,
    uint32_t sequence, uint32_t heads, uint32_t source_heads, uint32_t head_dim
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const uint32_t column = i % head_dim;
    const uint64_t row = i / head_dim;
    const uint32_t source_head = row % source_heads, position = row / source_heads;
    const uint32_t group = heads / source_heads;
    float sum = 0.0f;
    for (uint32_t offset = 0; offset < group; ++offset) {
        const uint32_t head = source_head * group + offset;
        sum += input[(static_cast<uint64_t>(head) * sequence + position) * head_dim + column];
    }
    output[i] = sum;
}

extern "C" __global__ void tensor_attention_softmax_vjp_f32(
    const uint16_t* scores, const float* cotangent, float* output, uint32_t sequence, float scale, uint32_t bidirectional
) {
    const uint32_t visible = bidirectional ? sequence : blockIdx.x % sequence + 1;
    const uint64_t start = static_cast<uint64_t>(blockIdx.x) * sequence;
    float maximum = -INFINITY;
    for (uint32_t key = threadIdx.x; key < visible; key += blockDim.x) {
        maximum = fmaxf(maximum, from_bf16(to_bf16(from_bf16(scores[start + key]) * scale)));
    }
    maximum = block_max(maximum);
    float denominator = 0.0f;
    for (uint32_t key = threadIdx.x; key < visible; key += blockDim.x) {
        denominator += expf(from_bf16(to_bf16(from_bf16(scores[start + key]) * scale)) - maximum);
    }
    denominator = block_sum(denominator);
    __syncthreads();
    float product = 0.0f;
    for (uint32_t key = threadIdx.x; key < visible; key += blockDim.x) {
        const float p = expf(from_bf16(to_bf16(from_bf16(scores[start + key]) * scale)) - maximum) / denominator;
        product += p * cotangent[start + key];
    }
    product = block_sum(product);
    for (uint32_t key = threadIdx.x; key < sequence; key += blockDim.x) {
        // Recompute the probability before its BF16 cast, rather than treating
        // the rounded probabilities as an exactly normalized distribution.
        const float p = key < visible
            ? expf(from_bf16(to_bf16(from_bf16(scores[start + key]) * scale)) - maximum) / denominator
            : 0.0f;
        output[start + key] = key < visible ? scale * p * (cotangent[start + key] - product) : 0.0f;
    }
}

extern "C" __global__ void tensor_attention_softmax_coo_vjp_f32(
    const uint16_t* scores,
    const float* cotangent,
    float* output,
    const uint32_t* csr_row_ptr,
    const uint32_t* csr_col_idx,
    const uint32_t* csr_rule_slot,
    const float* csr_edge_val,
    const float* head_rule_weights,
    float* edge_d_bias,
    uint32_t sequence,
    uint32_t num_rules,
    uint32_t num_edges,
    float scale,
    uint32_t bidirectional
) {
    extern __shared__ float smem_bias[];
    const uint32_t head = blockIdx.x / sequence;
    const uint32_t q_row = blockIdx.x % sequence;
    const uint32_t visible = bidirectional ? sequence : q_row + 1;
    const uint64_t start = static_cast<uint64_t>(blockIdx.x) * sequence;

    for (uint32_t key = threadIdx.x; key < sequence; key += blockDim.x) {
        smem_bias[key] = 0.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint32_t e_begin = csr_row_ptr[q_row];
        const uint32_t e_end = csr_row_ptr[q_row + 1];
        const float* w_head = head_rule_weights + static_cast<uint64_t>(head) * num_rules;
        for (uint32_t e = e_begin; e < e_end; ++e) {
            const uint32_t k_col = csr_col_idx[e];
            const uint32_t r = csr_rule_slot[e];
            if (k_col < sequence && r < num_rules) {
                smem_bias[k_col] += w_head[r] * csr_edge_val[e];
            }
        }
    }
    __syncthreads();

    float maximum = -INFINITY;
    for (uint32_t key = threadIdx.x; key < visible; key += blockDim.x) {
        const float score = from_bf16(to_bf16(from_bf16(scores[start + key]) * scale)) + smem_bias[key];
        maximum = fmaxf(maximum, score);
    }
    maximum = block_max(maximum);
    float denominator = 0.0f;
    for (uint32_t key = threadIdx.x; key < visible; key += blockDim.x) {
        const float score = from_bf16(to_bf16(from_bf16(scores[start + key]) * scale)) + smem_bias[key];
        denominator += expf(score - maximum);
    }
    denominator = block_sum(denominator);
    __syncthreads();
    float product = 0.0f;
    for (uint32_t key = threadIdx.x; key < visible; key += blockDim.x) {
        const float score = from_bf16(to_bf16(from_bf16(scores[start + key]) * scale)) + smem_bias[key];
        const float p = expf(score - maximum) / denominator;
        product += p * cotangent[start + key];
    }
    product = block_sum(product);
    for (uint32_t key = threadIdx.x; key < sequence; key += blockDim.x) {
        float grad_s = 0.0f;
        if (key < visible) {
            const float score = from_bf16(to_bf16(from_bf16(scores[start + key]) * scale)) + smem_bias[key];
            const float p = expf(score - maximum) / denominator;
            grad_s = scale * p * (cotangent[start + key] - product);
        }
        output[start + key] = grad_s;
    }

    // Record exact unscaled dL/d(bias) for each CSR edge in this (head, q_row) with zero races.
    if (edge_d_bias != nullptr && threadIdx.x == 0) {
        const uint32_t e_begin = csr_row_ptr[q_row];
        const uint32_t e_end = csr_row_ptr[q_row + 1];
        const uint64_t head_base = static_cast<uint64_t>(head) * num_edges;
        for (uint32_t e = e_begin; e < e_end; ++e) {
            const uint32_t k_col = csr_col_idx[e];
            float db = 0.0f;
            if (k_col < visible) {
                const float score = from_bf16(to_bf16(from_bf16(scores[start + k_col]) * scale)) + smem_bias[k_col];
                const float p = expf(score - maximum) / denominator;
                db = p * (cotangent[start + k_col] - product);
            }
            edge_d_bias[head_base + e] = db;
        }
    }
}

extern "C" __global__ void tensor_attention_coo_reduce_edge_grads_f32(
    const float* edge_d_bias,
    const uint32_t* csr_rule_slot,
    const uint32_t* orig_edge_idx,
    const float* head_rule_weights,
    float* grad_edge_val,
    uint32_t heads,
    uint32_t num_rules,
    uint32_t num_edges
) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_edges) return;
    const uint32_t r = csr_rule_slot[e];
    if (r >= num_rules) return;
    float sum = 0.0f;
    for (uint32_t h = 0; h < heads; ++h) {
        const float w = head_rule_weights[static_cast<uint64_t>(h) * num_rules + r];
        sum += edge_d_bias[static_cast<uint64_t>(h) * num_edges + e] * w;
    }
    const uint32_t dst = orig_edge_idx[e];
    if (dst < num_edges) {
        grad_edge_val[dst] += sum;
    }
}

extern "C" __global__ void tensor_attention_coo_reduce_rule_grads_f32(
    const float* edge_d_bias,
    const uint32_t* csr_rule_slot,
    const float* csr_edge_val,
    float* grad_head_rule_weights,
    uint32_t heads,
    uint32_t num_rules,
    uint32_t num_edges
) {
    const uint32_t idx = blockIdx.x;
    const uint32_t total = heads * num_rules;
    if (idx >= total) return;
    const uint32_t h = idx / num_rules;
    const uint32_t r = idx % num_rules;
    const uint64_t head_base = static_cast<uint64_t>(h) * num_edges;
    float acc = 0.0f;
    for (uint32_t e = threadIdx.x; e < num_edges; e += blockDim.x) {
        if (csr_rule_slot[e] == r) {
            acc += edge_d_bias[head_base + e] * csr_edge_val[e];
        }
    }
    acc = block_sum(acc);
    if (threadIdx.x == 0) {
        grad_head_rule_weights[idx] += acc;
    }
}

// A token predicts four adjacent cells. Each cell has one change logit and
// sixteen alternative-colour scores; the last token coordinate is progress.
static constexpr uint32_t grid_colours = 16;
static constexpr uint32_t cell_width = grid_colours + 1;
static constexpr uint32_t patch_width = 4 * cell_width + 1;

static __device__ uint64_t grid_cell_offset(uint32_t cell, uint32_t side, uint32_t stages) {
    const uint32_t y = cell / side, x = cell % side;
    const uint32_t token = 1 + (y / 2) * (side / 2) + x / 2;
    return static_cast<uint64_t>(token) * stages * patch_width + ((y % 2) * 2 + x % 2) * cell_width;
}

struct GridChange {
    float log_change;
    float log_keep;
};

static __device__ GridChange grid_change(float logit) {
    const float tail = log1pf(expf(-fabsf(logit)));
    return {-fmaxf(-logit, 0.0f) - tail, -fmaxf(logit, 0.0f) - tail};
}

struct GridDistribution {
    GridChange event;
    float alternative_max;
    float log_alternative_sum;
};

static __device__ GridDistribution grid_distribution(const float* logits, uint32_t before) {
    float maximum = -INFINITY;
    for (uint32_t c = 0; c < grid_colours; ++c) {
        if (c != before) maximum = fmaxf(maximum, logits[1 + c]);
    }
    float sum = 0.0f;
    for (uint32_t c = 0; c < grid_colours; ++c) {
        if (c != before) sum += expf(logits[1 + c] - maximum);
    }
    return {grid_change(logits[0]), maximum, logf(sum)};
}

extern "C" __global__ void tensor_grid_distribution_f32(
    const float* logits, const uint8_t* current, float* output, uint32_t side, uint32_t stages
) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t cells = side * side;
    if (cell == cells) output[cells * cell_width] = logits[stages * patch_width - 1];
    if (cell >= cells) return;
    const uint32_t before = current[cell];
    float* dest = output + cell * cell_width;
    if (before == grid_colours) {
        dest[0] = 0.0f;
        for (uint32_t c = 0; c < grid_colours; ++c) dest[1 + c] = -logf(float(grid_colours));
        return;
    }
    const float* row = logits + grid_cell_offset(cell, side, stages) + (stages - 1) * patch_width;
    const auto p = grid_distribution(row, before);
    dest[0] = expf(p.event.log_change);
    for (uint32_t c = 0; c < grid_colours; ++c) {
        dest[1 + c] = c == before ? p.event.log_keep :
            p.event.log_change + ((row[1 + c] - p.alternative_max) - p.log_alternative_sum);
    }
}

// One owner per cell writes disjoint adjoints for every depth. Entries unused
// by the readout (including padded cells) were initialized to zero by the caller.
extern "C" __global__ void tensor_dense_grid_loss_f32(
    const float* logits, const uint8_t* current, const uint8_t* next, float* gradient,
    float* partials, uint32_t side, uint32_t stages, float changed_color_weight, float kept_weight,
    float changed_event_weight, float log_change_scale, float progress, float progress_weight
) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t cells = side * side;
    if (cell > cells) return;
    float loss = 0.0f, changed_nll = 0.0f, kept_nll = 0.0f;
    if (cell == cells) {
        for (uint32_t stage = 0; stage < stages; ++stage) {
            const uint32_t i = (stage + 1) * patch_width - 1;
            if (progress_weight > 0.0f) {
                const float error = logits[i] - progress;
                gradient[i] = progress_weight * error / stages;
                loss += progress_weight * 0.5f * error * error / stages;
            }
        }
    } else if (current[cell] != grid_colours && next[cell] != grid_colours) {
        const uint32_t before = current[cell], after = next[cell];
        const bool changed = before != after;
        const float event_weight = (changed ? changed_event_weight : kept_weight) / stages;
        const float color_weight = changed_color_weight / stages;
        for (uint32_t stage = 0; stage < stages; ++stage) {
            const uint64_t offset = grid_cell_offset(cell, side, stages) + stage * patch_width;
            const float* row = logits + offset;
            const auto p = grid_distribution(row, before);
            const auto event = log_change_scale == 0.0f ? p.event : grid_change(row[0] + log_change_scale);
            gradient[offset] = event_weight * (changed ? -expf(event.log_keep) : expf(event.log_change));
            float nll = -p.event.log_keep;
            if (changed) {
                const float gap = p.alternative_max - row[1 + after];
                nll = -p.event.log_change + gap + p.log_alternative_sum;
                loss += (log_change_scale == 0.0f && event_weight == color_weight) ? color_weight * nll :
                    -event_weight * event.log_change + color_weight * (gap + p.log_alternative_sum);
                for (uint32_t c = 0; c < grid_colours; ++c) {
                    if (c != before) {
                        const float logp = (row[1 + c] - p.alternative_max) - p.log_alternative_sum;
                        gradient[offset + 1 + c] = color_weight * (c == after ? expm1f(logp) : expf(logp));
                    }
                }
            } else {
                loss += event_weight * -event.log_keep;
            }
            if (stage + 1 == stages) {
                if (changed) changed_nll = nll;
                else kept_nll = nll;
            }
        }
    }
    partials[cell] = loss;
    partials[cells + 1 + cell] = changed_nll;
    partials[2 * (cells + 1) + cell] = kept_nll;
}

extern "C" __global__ void tensor_grid_loss_totals_f32(const float* partials, float* totals, uint32_t count) {
    const uint32_t group = blockIdx.x;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) sum += partials[group * count + i];
    const float total = block_sum(sum);
    if (threadIdx.x == 0) totals[group] = total;
}

extern "C" __global__ void tensor_scalar_huber_loss_f32(
    const float* pred, float* grad, float* total_loss,
    uint32_t pred_offset, uint32_t grad_offset,
    float target, float weight, float huber_delta
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (weight <= 0.0f) return;
    const float err = pred[pred_offset] - target;
    const float abs_err = fabsf(err);
    float loss = 0.0f;
    float d_err = 0.0f;
    if (huber_delta > 0.0f && abs_err > huber_delta) {
        loss = huber_delta * (abs_err - 0.5f * huber_delta);
        d_err = err > 0.0f ? huber_delta : -huber_delta;
    } else {
        loss = 0.5f * err * err;
        d_err = err;
    }
    grad[grad_offset] = weight * d_err;
    total_loss[0] += weight * loss;
}

// Full categorical row, binary margin, or a categorical row followed by a regression coordinate.
extern "C" __global__ void tensor_loss_f32(
    const float* logits, float* cotangent, float* loss,
    uint32_t vocabulary, uint32_t kind, uint32_t target, uint32_t negative, uint32_t positive,
    float regression, float class_weight
) {
    if (kind == 1 || kind == 4) {
        const float weight = kind == 4 ? regression : 1.0f;
        const float a = logits[positive] - logits[negative];
        const float e = expf(-fabsf(a));
        // Evaluate the target residual directly: computing p - 1 first would
        // erase a small positive-target gradient when FP32 rounds p to one.
        const float small = e / (1.0f + e);
        const float large = 1.0f / (1.0f + e);
        const float derivative = target == 1 ? (a >= 0.0f ? -small : -large)
                                             : (a >= 0.0f ? large : small);
        for (uint32_t i = threadIdx.x; i < vocabulary; i += blockDim.x) {
            cotangent[i] = weight * (i == positive ? derivative : (i == negative ? -derivative : 0.0f));
        }
        const float signed_margin = target == 1 ? -a : a;
        if (threadIdx.x == 0) loss[0] = weight * (fmaxf(signed_margin, 0.0f) + log1pf(e));
    } else {
        const uint32_t classes = kind >= 2 ? vocabulary - 1 : vocabulary;
        float maximum = -INFINITY;
        for (uint32_t i = threadIdx.x; i < classes; i += blockDim.x) maximum = fmaxf(maximum, logits[i]);
        maximum = block_max(maximum);
        float denominator = 0.0f;
        for (uint32_t i = threadIdx.x; i < classes; i += blockDim.x) denominator += expf(logits[i] - maximum);
        denominator = block_sum(denominator);
        for (uint32_t i = threadIdx.x; i < classes; i += blockDim.x) {
            cotangent[i] = class_weight * (expf(logits[i] - maximum) / denominator - (i == target ? 1.0f : 0.0f));
        }
        if (threadIdx.x == 0) {
            float nll = class_weight * (maximum - logits[target] + logf(denominator));
            if (kind >= 2) {
                const float error = kind == 3 ? logits[classes] - regression : 0.0f;
                cotangent[classes] = error;
                nll += 0.5f * error * error;
            }
            loss[0] = nll;
        }
    }
}

extern "C" __global__ void tensor_sum_squares_f32(
    const float* input, float* partials, uint64_t elements
) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    float local_sum = 0.0f;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements;
         i += stride) {
        const float value = input[i];
        local_sum += value * value;
    }
    const float sum = block_sum(local_sum);
    if (threadIdx.x == 0) partials[blockIdx.x] = sum;
}

extern "C" __global__ void tensor_sum_f32(const float* partials, float* output, uint64_t elements) {
    float sum = 0.0f;
    for (uint64_t i = threadIdx.x; i < elements; i += blockDim.x) sum += partials[i];
    sum = block_sum(sum);
    if (threadIdx.x == 0) output[0] = sum;
}

extern "C" __global__ void tensor_adam_f32(
    const float* master, const float* first, const float* second, const float* gradient,
    float* next_master, float* next_first, float* next_second,
    uint64_t elements, float rate, float clip, float first_correction, float second_correction, float weight_decay
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const float g = gradient[i] * clip;
    const float m = 0.9f * first[i] + (1.0f - 0.9f) * g;
    const float v = 0.999f * second[i] + (1.0f - 0.999f) * g * g;
    const float value = (1.0f - rate * weight_decay) * master[i] - rate * (m / first_correction) / (sqrtf(v / second_correction) + 1.0e-8f);
    next_master[i] = value;
    next_first[i] = m;
    next_second[i] = v;
}

extern "C" __global__ void tensor_check_adam_state_f32(
    const void* forward, const float* master, const float* first, const float* second,
    uint32_t* invalid, uint64_t elements, uint64_t step, uint32_t float32, uint32_t slot
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const float weight = master[i], first_moment = first[i], second_moment = second[i];
    uint32_t field;
    if (!isfinite(weight)) field = 0;
    else if (!isfinite(first_moment) || (step == 0 && first_moment != 0.0f)) field = 1;
    else if (!isfinite(second_moment) || second_moment < 0.0f || (step == 0 && second_moment != 0.0f)) field = 2;
    else {
        if (float32 && forward == master) return;
        const float view = float32 ? static_cast<const float*>(forward)[i]
            : from_bf16(static_cast<const uint16_t*>(forward)[i]);
        const bool same = (float32 || step == 0) ? __float_as_uint(weight) == __float_as_uint(view)
            : to_bf16(weight) == static_cast<const uint16_t*>(forward)[i];
        if (isfinite(view) && same) return;
        field = 3;
    }
    // Keep the first parameter and field in roster order, regardless of block completion order.
    atomicMin(invalid, slot * 4 + field);
}

extern "C" __global__ void tensor_token_indicators_f32(
    const uint32_t* tokens, const uint32_t* ids, float* output, uint64_t elements, uint32_t columns, uint32_t start, uint32_t end
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = i / columns >= start && i / columns < end && tokens[i / columns] == ids[i % columns] ? 1.0f : 0.0f;
}

extern "C" __global__ void tensor_broadcast_f32(const float* input, float* output, uint64_t elements, uint32_t columns) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = input[i % columns];
}

extern "C" __global__ void tensor_broadcast_vjp_f32(const float* dy, float* dx, uint32_t rows, uint32_t columns) {
    const uint64_t column = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (uint32_t row = 0; row < rows; ++row) sum += dy[static_cast<uint64_t>(row) * columns + column];
    dx[column] = sum;
}

extern "C" __global__ void tensor_tanh_f32(const float* input, float* output, uint64_t elements) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = tanhf(input[i]);
}

extern "C" __global__ void tensor_softplus_column_f32(const float* input, float* output,
        uint64_t elements, uint32_t width, uint32_t column) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const float x = input[i];
    output[i] = i % width == column ? fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x))) : x;
}

extern "C" __global__ void tensor_softplus_column_vjp_f32(const float* input, const float* dy,
        float* dx, uint64_t elements, uint32_t width, uint32_t column) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    float gradient = dy[i];
    if (i % width == column) {
        const float x = input[i];
        const float e = expf(-fabsf(x));
        gradient *= (x >= 0.0f ? 1.0f : e) / (1.0f + e);
    }
    dx[i] = gradient;
}

extern "C" __global__ void tensor_tanh_vjp_f32(const float* input, const float* dy, float* dx, uint64_t elements) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) { const float t = tanhf(input[i]); dx[i] = dy[i] * (1.0f - t * t); }
}

extern "C" __global__ void tensor_sigmoid_f32(const float* input, float* output, uint64_t elements) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const float x = input[i];
    const float e = expf(-fabsf(x));
    output[i] = (x >= 0.0f ? 1.0f : e) / (1.0f + e);
}

extern "C" __global__ void tensor_sigmoid_vjp_f32(const float* input, const float* dy, float* dx, uint64_t elements) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const float x = input[i];
    const float e = expf(-fabsf(x));
    const float s = (x >= 0.0f ? 1.0f : e) / (1.0f + e);
    dx[i] = dy[i] * s * (1.0f - s);
}

extern "C" __global__ void tensor_softmax_cols_f32(
    const float* input, float* output, uint32_t rows, uint32_t columns
) {
    const uint32_t col = blockIdx.x;
    if (col >= columns) return;
    float maximum = -INFINITY;
    for (uint32_t row = threadIdx.x; row < rows; row += blockDim.x) {
        maximum = fmaxf(maximum, input[static_cast<uint64_t>(row) * columns + col]);
    }
    maximum = block_max(maximum);
    float denom = 0.0f;
    for (uint32_t row = threadIdx.x; row < rows; row += blockDim.x) {
        const uint64_t idx = static_cast<uint64_t>(row) * columns + col;
        const float e = expf(input[idx] - maximum);
        output[idx] = e;
        denom += e;
    }
    denom = block_sum(denom);
    const float inv = 1.0f / denom;
    for (uint32_t row = threadIdx.x; row < rows; row += blockDim.x) {
        const uint64_t idx = static_cast<uint64_t>(row) * columns + col;
        output[idx] *= inv;
    }
}

extern "C" __global__ void tensor_softmax_cols_vjp_f32(
    const float* input, const float* dy, float* dx, uint32_t rows, uint32_t columns
) {
    const uint32_t col = blockIdx.x;
    if (col >= columns) return;
    float maximum = -INFINITY;
    for (uint32_t row = threadIdx.x; row < rows; row += blockDim.x) {
        maximum = fmaxf(maximum, input[static_cast<uint64_t>(row) * columns + col]);
    }
    maximum = block_max(maximum);
    float denom = 0.0f;
    float weighted_dy = 0.0f;
    for (uint32_t row = threadIdx.x; row < rows; row += blockDim.x) {
        const uint64_t idx = static_cast<uint64_t>(row) * columns + col;
        const float e = expf(input[idx] - maximum);
        denom += e;
        weighted_dy += e * dy[idx];
    }
    denom = block_sum(denom);
    weighted_dy = block_sum(weighted_dy);
    const float inv = 1.0f / denom;
    const float dot = weighted_dy * inv;
    for (uint32_t row = threadIdx.x; row < rows; row += blockDim.x) {
        const uint64_t idx = static_cast<uint64_t>(row) * columns + col;
        const float prob = expf(input[idx] - maximum) * inv;
        dx[idx] = prob * (dy[idx] - dot);
    }
}

extern "C" __global__ void tensor_f32_to_bf16(const float* input, uint16_t* output, uint64_t elements) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = to_bf16(input[i]);
}

extern "C" __global__ void tensor_binary_f32(const float* left, const float* right, float* output, uint64_t elements, uint32_t kind) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = kind == 0 ? left[i] * right[i] : (kind == 1 ? left[i] - right[i] : left[i] / right[i]);
}

extern "C" __global__ void tensor_mask_f32(const float* condition, const float* positive, const float* negative, float* output, uint64_t elements) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = condition[i] > 0.0f ? positive[i] : negative[i];
}

extern "C" __global__ void tensor_mask_vjp_f32(const float* condition, const float* dy, float* dx, uint64_t elements, uint32_t positive) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) dx[i] = (condition[i] > 0.0f) == (positive != 0) ? dy[i] : 0.0f;
}

extern "C" __global__ void tensor_gather_columns_f32(const float* input, const uint32_t* indices, float* output,
    uint64_t elements, uint32_t input_columns, uint32_t output_columns) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = input[(i / output_columns) * input_columns + indices[i % output_columns]];
}

extern "C" __global__ void tensor_gather_columns_vjp_f32(const float* dy, const uint32_t* indices, float* dx,
    uint64_t elements, uint32_t input_columns, uint32_t output_columns) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) atomicAdd(&dx[(i / output_columns) * input_columns + indices[i % output_columns]], dy[i]);
}

extern "C" __global__ void tensor_copy_row_f32(const float* input, float* output, uint32_t columns, uint32_t source, uint32_t destination) {
    const uint64_t column = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (column < columns) output[static_cast<uint64_t>(destination) * columns + column] = input[static_cast<uint64_t>(source) * columns + column];
}

extern "C" __global__ void tensor_binary_vjp_f32(const float* left, const float* right, const float* dy,
    float* dx, float* dz, uint64_t elements, uint32_t kind) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    dx[i] = kind == 0 ? dy[i] * right[i] : (kind == 1 ? dy[i] : dy[i] / right[i]);
    dz[i] = kind == 0 ? dy[i] * left[i] : (kind == 1 ? -dy[i] : -dy[i] * left[i] / (right[i] * right[i]));
}
