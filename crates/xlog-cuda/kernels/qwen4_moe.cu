// Native BF16/FP32 CUDA kernels for Qwen4 hybrid DeltaNet + QSA + Sparse MoE + PLE models.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float q4_from_bf16(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

static __device__ __forceinline__ uint16_t q4_to_bf16(float value) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return static_cast<uint16_t>((bits >> 16) | 0x40U);
    return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

static __device__ __forceinline__ float q4_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float q4_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Block reductions assume blockDim.x == 256 (8 warps) or 128 (4 warps).
// Each helper finishes with a trailing __syncthreads() after loading warps[0] into a
// register so back-to-back or looped calls cannot create a shared-memory WAR race.
static __device__ float q4_block_sum_256(float value) {
    __shared__ float warps[8];
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = threadIdx.x >> 5;
    for (unsigned offset = 16; offset; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffU, value, offset);
    }
    if (lane == 0) warps[warp] = value;
    __syncthreads();
    value = threadIdx.x < 8 ? warps[lane] : 0.0f;
    if (warp == 0) {
        for (unsigned offset = 16; offset; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffU, value, offset);
        }
        if (lane == 0) warps[0] = value;
    }
    __syncthreads();
    const float result = warps[0];
    __syncthreads();
    return result;
}

static __device__ float q4_block_max_256(float value) {
    __shared__ float warps[8];
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = threadIdx.x >> 5;
    for (unsigned offset = 16; offset; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xffffffffU, value, offset));
    }
    if (lane == 0) warps[warp] = value;
    __syncthreads();
    value = threadIdx.x < 8 ? warps[lane] : -INFINITY;
    if (warp == 0) {
        for (unsigned offset = 16; offset; offset >>= 1) {
            value = fmaxf(value, __shfl_down_sync(0xffffffffU, value, offset));
        }
        if (lane == 0) warps[0] = value;
    }
    __syncthreads();
    const float result = warps[0];
    __syncthreads();
    return result;
}

static __device__ float q4_block_sum_128(float value) {
    __shared__ float warps[4];
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = threadIdx.x >> 5;
    for (unsigned offset = 16; offset; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffU, value, offset);
    }
    if (lane == 0) warps[warp] = value;
    __syncthreads();
    value = threadIdx.x < 4 ? warps[lane] : 0.0f;
    if (warp == 0) {
        for (unsigned offset = 16; offset; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffU, value, offset);
        }
        if (lane == 0) warps[0] = value;
    }
    __syncthreads();
    const float result = warps[0];
    __syncthreads();
    return result;
}

// Qwen4MoeTextRMSNorm: optional per-group normalization with (1.0 + weight) scaling.
// Launch with grid = rows * (width / group_size), block = 256.
extern "C" __global__ void qwen4_rms_norm_one_plus_bf16(
    const uint16_t* input,
    const uint16_t* weight,
    uint16_t* output,
    uint32_t width,
    uint32_t group_size,
    float epsilon
) {
    const uint32_t gsize = (group_size == 0 || group_size > width) ? width : group_size;
    const uint32_t num_groups = width / gsize;
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) / num_groups;
    const uint32_t group = blockIdx.x % num_groups;
    const uint32_t col_base = group * gsize;
    const uint64_t row_base = row * width + col_base;

    float sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < gsize; c += blockDim.x) {
        const float x = q4_from_bf16(input[row_base + c]);
        sq += x * x;
    }
    const float inv_rms = rsqrtf(q4_block_sum_256(sq) / static_cast<float>(gsize) + epsilon);
    for (uint32_t c = threadIdx.x; c < gsize; c += blockDim.x) {
        const float x = q4_from_bf16(input[row_base + c]);
        const float w = 1.0f + q4_from_bf16(weight[col_base + c]);
        output[row_base + c] = q4_to_bf16((x * inv_rms) * w);
    }
}

// Qwen4MoeTextRMSNormGated: weight * rms_norm(x).to(bf16) * act(gate_f32).
// gate_mode: 0 = sigmoid, 1 = silu. Launch with grid = rows, block = 256.
extern "C" __global__ void qwen4_rms_norm_gated_bf16(
    const uint16_t* input,
    const uint16_t* gate,
    const uint16_t* weight,
    uint16_t* output,
    uint32_t width,
    float epsilon,
    uint32_t gate_mode
) {
    const uint64_t start = static_cast<uint64_t>(blockIdx.x) * width;
    float sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float x = q4_from_bf16(input[start + c]);
        sq += x * x;
    }
    const float inv_rms = rsqrtf(q4_block_sum_256(sq) / static_cast<float>(width) + epsilon);
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float normed = q4_from_bf16(q4_to_bf16(q4_from_bf16(input[start + c]) * inv_rms));
        const float scaled = q4_from_bf16(weight[c]) * normed;
        const float g = q4_from_bf16(gate[start + c]);
        const float act = (gate_mode == 0U) ? q4_sigmoid(g) : q4_silu(g);
        output[start + c] = q4_to_bf16(scaled * act);
    }
}

// Broadcast [seq_len, hidden_size] into [seq_len, hc_count * hidden_size].
extern "C" __global__ void qwen4_repeat_streams_bf16(
    const uint16_t* input,
    uint16_t* output,
    uint32_t seq_len,
    uint32_t hidden_size,
    uint32_t hc_count
) {
    const uint64_t total = static_cast<uint64_t>(seq_len) * hc_count * hidden_size;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t c = static_cast<uint32_t>(i % hidden_size);
    const uint64_t row = i / (static_cast<uint64_t>(hc_count) * hidden_size);
    output[i] = input[row * hidden_size + c];
}

// Elementwise silu(x * inv_hc_count) for hyper-connection down projection.
extern "C" __global__ void qwen4_hc_silu_scale_bf16(
    const uint16_t* input,
    uint16_t* output,
    uint64_t elements,
    float inv_hc_count
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const float y = q4_from_bf16(input[i]) * inv_hc_count;
    output[i] = q4_to_bf16(q4_silu(y));
}

// Hyper-connection stream mixer: mean_s(sigmoid(mix_logits[t,s,c]) * normed[t,s,c]).
extern "C" __global__ void qwen4_hc_mix_streams_bf16(
    const uint16_t* normed,
    const uint16_t* mix_logits,
    uint16_t* output,
    uint32_t seq_len,
    uint32_t hidden_size,
    uint32_t hc_count
) {
    const uint64_t total = static_cast<uint64_t>(seq_len) * hidden_size;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint64_t t = i / hidden_size;
    const uint32_t c = static_cast<uint32_t>(i % hidden_size);
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc_count; ++s) {
        const uint64_t idx = (t * hc_count + s) * hidden_size + c;
        const float w = q4_from_bf16(q4_to_bf16(q4_sigmoid(q4_from_bf16(mix_logits[idx]))));
        acc += w * q4_from_bf16(normed[idx]);
    }
    output[i] = q4_to_bf16(acc / static_cast<float>(hc_count));
}

// Hyper-connection residual injection:
// out[t,s,c] = hyper_input[t,s,c] + block_out[t,c] * (2 * sigmoid(inject_logits[t,s] / hc_count)).
extern "C" __global__ void qwen4_hc_inject_add_bf16(
    const uint16_t* hyper_input,
    const uint16_t* block_out,
    const uint16_t* inject_logits,
    uint16_t* output,
    uint32_t seq_len,
    uint32_t hidden_size,
    uint32_t hc_count
) {
    const uint64_t total = static_cast<uint64_t>(seq_len) * hc_count * hidden_size;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t c = static_cast<uint32_t>(i % hidden_size);
    const uint64_t ts = i / hidden_size;
    const uint64_t t = ts / hc_count;
    const float raw_inj = q4_from_bf16(inject_logits[ts]) / static_cast<float>(hc_count);
    const float inj = q4_from_bf16(q4_to_bf16(2.0f * q4_sigmoid(raw_inj)));
    const float val = q4_from_bf16(hyper_input[i]) + q4_from_bf16(block_out[t * hidden_size + c]) * inj;
    output[i] = q4_to_bf16(val);
}

// Gather device-resident sharded PLE n-gram rows into [seq_len, ngram_heads * head_dim] BF16.
extern "C" __global__ void qwen4_ple_gather_bf16(
    const uint64_t* row_ids,
    const uint64_t* shard_ptrs,
    uint16_t* output,
    uint32_t seq_len,
    uint32_t ngram_heads,
    uint32_t head_dim,
    uint64_t shard_rows,
    uint32_t num_shards
) {
    const uint64_t total = static_cast<uint64_t>(seq_len) * ngram_heads * head_dim;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t d = static_cast<uint32_t>(i % head_dim);
    const uint64_t slot = i / head_dim;
    const uint64_t global_row = row_ids[slot];
    const uint64_t shard = global_row / shard_rows;
    const uint64_t local_row = global_row % shard_rows;
    if (shard >= num_shards) {
        output[i] = 0;
        return;
    }
    const uint16_t* table = reinterpret_cast<const uint16_t*>(shard_ptrs[shard]);
    output[i] = table[local_row * head_dim + d];
}

// PLE signed-sqrt stream gate:
// dot = (key_normed[t,s] . query_normed[t,s]) / sqrt(H)
// gate = sqrt(max(|dot|, 1e-6)) * sign(dot)
// out[t,s,c] = sigmoid(gate) * value[t,c]
// Launch with grid = seq_len * hc_count, block = 256.
extern "C" __global__ void qwen4_ple_gate_bf16(
    const uint16_t* key_normed,
    const uint16_t* query_normed,
    const uint16_t* value,
    uint16_t* output,
    uint32_t seq_len,
    uint32_t hidden_size,
    uint32_t hc_count
) {
    const uint64_t ts = static_cast<uint64_t>(blockIdx.x);
    if (ts >= static_cast<uint64_t>(seq_len) * hc_count) return;
    const uint64_t t = ts / hc_count;
    const uint64_t base = ts * hidden_size;
    float dot = 0.0f;
    for (uint32_t c = threadIdx.x; c < hidden_size; c += blockDim.x) {
        dot += q4_from_bf16(key_normed[base + c]) * q4_from_bf16(query_normed[base + c]);
    }
    dot = q4_block_sum_256(dot) * rsqrtf(static_cast<float>(hidden_size));
    const float sign = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
    const float gate = sqrtf(fmaxf(fabsf(dot), 1.0e-6f)) * sign;
    const float sig = q4_sigmoid(gate);
    const uint64_t val_base = t * hidden_size;
    for (uint32_t c = threadIdx.x; c < hidden_size; c += blockDim.x) {
        output[base + c] = q4_to_bf16(sig * q4_from_bf16(value[val_base + c]));
    }
}

// Causal depthwise conv1d + SiLU on row-major [seq_len, channels] with optional dilation & state.
// weight layout: [channels, kernel_size] BF16.
extern "C" __global__ void qwen4_causal_conv1d_silu_bf16(
    const uint16_t* input,
    const uint16_t* conv_state_in,
    const uint16_t* weight,
    uint16_t* output,
    uint32_t seq_len,
    uint32_t channels,
    uint32_t kernel_size,
    uint32_t dilation,
    uint32_t state_len
) {
    const uint64_t total = static_cast<uint64_t>(seq_len) * channels;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t c = static_cast<uint32_t>(i % channels);
    const int64_t t = static_cast<int64_t>(i / channels);
    float acc = 0.0f;
    for (uint32_t k = 0; k < kernel_size; ++k) {
        const int64_t offset = static_cast<int64_t>((kernel_size - 1U - k) * dilation);
        const int64_t src_t = t - offset;
        float x = 0.0f;
        if (src_t >= 0) {
            x = q4_from_bf16(input[static_cast<uint64_t>(src_t) * channels + c]);
        } else if (conv_state_in != nullptr) {
            const int64_t st = static_cast<int64_t>(state_len) + src_t;
            if (st >= 0 && st < static_cast<int64_t>(state_len)) {
                x = q4_from_bf16(conv_state_in[static_cast<uint64_t>(st) * channels + c]);
            }
        }
        acc += x * q4_from_bf16(weight[static_cast<uint64_t>(c) * kernel_size + k]);
    }
    const float bf = q4_from_bf16(q4_to_bf16(acc));
    output[i] = q4_to_bf16(q4_silu(bf));
}

// Build updated [state_len, channels] conv history from optional prior state + incoming [seq_len, channels].
extern "C" __global__ void qwen4_update_conv_state_bf16(
    const uint16_t* conv_state_in,
    const uint16_t* input,
    uint16_t* conv_state_out,
    uint32_t seq_len,
    uint32_t channels,
    uint32_t state_len
) {
    const uint64_t total = static_cast<uint64_t>(state_len) * channels;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t c = static_cast<uint32_t>(i % channels);
    const int64_t slot = static_cast<int64_t>(i / channels);
    // Combined stream has length state_len + seq_len; we want its last state_len rows.
    const int64_t src_in = slot + static_cast<int64_t>(seq_len) - static_cast<int64_t>(state_len);
    uint16_t val = 0;
    if (src_in >= 0) {
        val = input[static_cast<uint64_t>(src_in) * channels + c];
    } else if (conv_state_in != nullptr) {
        const int64_t old_slot = static_cast<int64_t>(state_len) + src_in;
        if (old_slot >= 0 && old_slot < static_cast<int64_t>(state_len)) {
            val = conv_state_in[static_cast<uint64_t>(old_slot) * channels + c];
        }
    }
    conv_state_out[i] = val;
}

// Prepare FP32 decay g and learning rate beta for Gated DeltaNet:
// beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias).
extern "C" __global__ void qwen4_deltanet_prep_decay_beta_f32(
    const uint16_t* a_in,
    const uint16_t* b_in,
    const uint16_t* a_log,
    const uint16_t* dt_bias,
    float* g_out,
    float* beta_out,
    uint32_t seq_len,
    uint32_t num_v_heads
) {
    const uint64_t total = static_cast<uint64_t>(seq_len) * num_v_heads;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t h = static_cast<uint32_t>(i % num_v_heads);
    const float b_val = q4_from_bf16(b_in[i]);
    beta_out[i] = q4_sigmoid(b_val);
    const float x = q4_from_bf16(a_in[i]) + q4_from_bf16(dt_bias[h]);
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    g_out[i] = -expf(q4_from_bf16(a_log[h])) * sp;
}

// Exact FP32 recurrent Gated DeltaNet scan with register-resident state tiles.
// mixed_qkv: [seq_len, 2*key_dim + value_dim] BF16 (post conv1d+silu).
// state_inout: [num_v_heads, head_k_dim, head_v_dim] FP32 (updated in-place).
// output: [seq_len, num_v_heads * head_v_dim] BF16.
// Requires head_k_dim <= 128. Launch with block = 128, grid = num_v_heads * ceil(head_v_dim / 16).
extern "C" __global__ void qwen4_deltanet_recurrent_bf16(
    const uint16_t* mixed_qkv,
    const float* g_decay,
    const float* beta,
    float* state_inout,
    uint16_t* output,
    uint32_t seq_len,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t head_k_dim,
    uint32_t head_v_dim
) {
    constexpr uint32_t TILE_V = 16;
    const uint32_t tiles_per_head = (head_v_dim + TILE_V - 1U) / TILE_V;
    const uint32_t v_head = blockIdx.x / tiles_per_head;
    const uint32_t tile = blockIdx.x % tiles_per_head;
    if (v_head >= num_v_heads) return;

    const uint32_t col0 = tile * TILE_V;
    const uint32_t col_count = (col0 + TILE_V <= head_v_dim) ? TILE_V : (head_v_dim - col0);
    const uint32_t k_head = v_head / (num_v_heads / num_k_heads);
    const uint32_t key_dim = num_k_heads * head_k_dim;
    const uint32_t value_dim = num_v_heads * head_v_dim;
    const uint32_t qkv_stride = 2U * key_dim + value_dim;
    const uint32_t tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5;

    __shared__ float sh_v[TILE_V];
    __shared__ float sh_delta[TILE_V];
    __shared__ float sh_reduce[4][TILE_V];

    const uint64_t state_head_base = static_cast<uint64_t>(v_head) * head_k_dim * head_v_dim;
    float s_reg[TILE_V];
    #pragma unroll
    for (uint32_t c = 0; c < TILE_V; ++c) {
        if (tid < head_k_dim && c < col_count) {
            s_reg[c] = state_inout[state_head_base + static_cast<uint64_t>(tid) * head_v_dim + col0 + c];
        } else {
            s_reg[c] = 0.0f;
        }
    }

    const float q_scale = rsqrtf(static_cast<float>(head_k_dim));

    for (uint32_t t = 0; t < seq_len; ++t) {
        const uint64_t qkv_row = static_cast<uint64_t>(t) * qkv_stride;
        float q_i = 0.0f;
        float k_i = 0.0f;
        if (tid < head_k_dim) {
            q_i = q4_from_bf16(mixed_qkv[qkv_row + static_cast<uint64_t>(k_head) * head_k_dim + tid]);
            k_i = q4_from_bf16(mixed_qkv[qkv_row + key_dim + static_cast<uint64_t>(k_head) * head_k_dim + tid]);
        }
        const float q_inv = rsqrtf(q4_block_sum_128(q_i * q_i) + 1.0e-6f) * q_scale;
        const float k_inv = rsqrtf(q4_block_sum_128(k_i * k_i) + 1.0e-6f);
        q_i *= q_inv;
        k_i *= k_inv;

        if (tid < col_count) {
            sh_v[tid] = q4_from_bf16(
                mixed_qkv[qkv_row + 2ULL * key_dim + static_cast<uint64_t>(v_head) * head_v_dim + col0 + tid]
            );
        }
        __syncthreads();

        const uint64_t th = static_cast<uint64_t>(t) * num_v_heads + v_head;
        const float decay = expf(g_decay[th]);
        const float beta_t = beta[th];

        #pragma unroll
        for (uint32_t c = 0; c < TILE_V; ++c) {
            s_reg[c] *= decay;
            float prod = s_reg[c] * k_i;
            for (unsigned offset = 16; offset; offset >>= 1) {
                prod += __shfl_down_sync(0xffffffffU, prod, offset);
            }
            if (lane == 0) sh_reduce[warp][c] = prod;
        }
        __syncthreads();

        if (tid < col_count) {
            const float kv_mem = sh_reduce[0][tid] + sh_reduce[1][tid] + sh_reduce[2][tid] + sh_reduce[3][tid];
            sh_delta[tid] = (sh_v[tid] - kv_mem) * beta_t;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t c = 0; c < TILE_V; ++c) {
            if (tid < head_k_dim && c < col_count) {
                s_reg[c] += k_i * sh_delta[c];
            }
            float out_prod = s_reg[c] * q_i;
            for (unsigned offset = 16; offset; offset >>= 1) {
                out_prod += __shfl_down_sync(0xffffffffU, out_prod, offset);
            }
            if (lane == 0) sh_reduce[warp][c] = out_prod;
        }
        __syncthreads();

        if (tid < col_count) {
            const float out_val = sh_reduce[0][tid] + sh_reduce[1][tid] + sh_reduce[2][tid] + sh_reduce[3][tid];
            output[static_cast<uint64_t>(t) * value_dim + static_cast<uint64_t>(v_head) * head_v_dim + col0 + tid] =
                q4_to_bf16(out_val);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t c = 0; c < TILE_V; ++c) {
        if (tid < head_k_dim && c < col_count) {
            state_inout[state_head_base + static_cast<uint64_t>(tid) * head_v_dim + col0 + c] = s_reg[c];
        }
    }
}

// Split q_proj output [seq_len, heads, 2 * head_dim] into q and gate [seq_len, heads * head_dim].
extern "C" __global__ void qwen4_split_q_gate_bf16(
    const uint16_t* q_gate,
    uint16_t* q_out,
    uint16_t* gate_out,
    uint32_t seq_len,
    uint32_t heads,
    uint32_t head_dim
) {
    const uint64_t total = static_cast<uint64_t>(seq_len) * heads * head_dim;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t d = static_cast<uint32_t>(i % head_dim);
    const uint64_t th = i / head_dim;
    const uint64_t src_base = th * (2ULL * head_dim);
    q_out[i] = q_gate[src_base + d];
    gate_out[i] = q_gate[src_base + head_dim + d];
}

// Partial interleaved 3D M-RoPE on [seq_len, heads * head_dim] BF16.
// pos_ids_3xs: [3, seq_len] int32 (rows: T, H, W).
extern "C" __global__ void qwen4_partial_mrope_bf16(
    const uint16_t* input,
    const int32_t* pos_ids_3xs,
    uint16_t* output,
    uint32_t seq_len,
    uint32_t heads,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t sec_h,
    uint32_t sec_w,
    float theta
) {
    const uint64_t total = static_cast<uint64_t>(seq_len) * heads * head_dim;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t col = static_cast<uint32_t>(i % head_dim);
    if (col >= rotary_dim) {
        output[i] = input[i];
        return;
    }
    const uint32_t half = rotary_dim / 2U;
    const uint32_t pair = (col < half) ? col : (col - half);
    uint32_t axis = 0U;
    if ((pair % 3U) == 1U && pair < sec_h * 3U) {
        axis = 1U;
    } else if ((pair % 3U) == 2U && pair < sec_w * 3U) {
        axis = 2U;
    }
    const uint64_t t = i / (static_cast<uint64_t>(heads) * head_dim);
    const float pos = static_cast<float>(pos_ids_3xs[static_cast<uint64_t>(axis) * seq_len + t]);
    const float inv_freq = 1.0f / powf(theta, static_cast<float>(2U * pair) / static_cast<float>(rotary_dim));
    const float angle = pos * inv_freq;
    const float cos_v = q4_from_bf16(q4_to_bf16(cosf(angle)));
    const float sin_v = q4_from_bf16(q4_to_bf16(sinf(angle)));
    const uint64_t partner = (col < half) ? (i + half) : (i - half);
    const float x = q4_from_bf16(input[i]);
    const float p = q4_from_bf16(input[partner]);
    const float rotated = (col < half) ? (x * cos_v - p * sin_v) : (x * cos_v + p * sin_v);
    output[i] = q4_to_bf16(rotated);
}

// Append [seq_len, width] BF16 rows into a preallocated KV cache at row offset past_len.
extern "C" __global__ void qwen4_append_kv_cache_bf16(
    const uint16_t* src,
    uint16_t* dst_cache,
    uint32_t past_len,
    uint32_t seq_len,
    uint32_t width
) {
    const uint64_t total = static_cast<uint64_t>(seq_len) * width;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint64_t t = i / width;
    const uint32_t c = static_cast<uint32_t>(i % width);
    dst_cache[(static_cast<uint64_t>(past_len) + t) * width + c] = src[i];
}

// Mean-pool QSA indexer keys into complete groups of size compress_ratio, carrying tail state.
// k_in: [seq_len, head_dim], tail_k_in: [compress_ratio, head_dim] (may be null when tail_len == 0).
// compressed_k_out: [num_new_groups, head_dim], group_pos_out: [3, num_new_groups].
// new_tail_k_out: [compress_ratio, head_dim], new_tail_pos_out: [3, compress_ratio].
extern "C" __global__ void qwen4_qsa_compress_groups_bf16(
    const uint16_t* k_in,
    const int32_t* pos_ids_3xs,
    const uint16_t* tail_k_in,
    const int32_t* tail_pos_3xr,
    uint16_t* compressed_k_out,
    int32_t* group_pos_3xg_out,
    uint16_t* new_tail_k_out,
    int32_t* new_tail_pos_3xr_out,
    uint32_t tail_len,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t compress_ratio
) {
    const uint32_t total_tokens = tail_len + seq_len;
    const uint32_t num_groups = total_tokens / compress_ratio;
    const uint32_t new_tail_len = total_tokens % compress_ratio;
    const uint64_t work_groups = static_cast<uint64_t>(num_groups) * head_dim;
    const uint64_t work_tail = static_cast<uint64_t>(compress_ratio) * head_dim;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (idx < work_groups) {
        const uint32_t g = static_cast<uint32_t>(idx / head_dim);
        const uint32_t d = static_cast<uint32_t>(idx % head_dim);
        float sum = 0.0f;
        for (uint32_t off = 0; off < compress_ratio; ++off) {
            const uint32_t combined = g * compress_ratio + off;
            uint16_t v = 0;
            if (combined < tail_len) {
                v = tail_k_in[static_cast<uint64_t>(combined) * head_dim + d];
            } else {
                v = k_in[static_cast<uint64_t>(combined - tail_len) * head_dim + d];
            }
            sum += q4_from_bf16(v);
        }
        compressed_k_out[idx] = q4_to_bf16(sum / static_cast<float>(compress_ratio));
        if (d == 0U) {
            const uint32_t first_tok = g * compress_ratio;
            for (uint32_t axis = 0; axis < 3U; ++axis) {
                int32_t p = 0;
                if (first_tok < tail_len) {
                    p = tail_pos_3xr[static_cast<uint64_t>(axis) * compress_ratio + first_tok];
                } else {
                    p = pos_ids_3xs[static_cast<uint64_t>(axis) * seq_len + (first_tok - tail_len)];
                }
                group_pos_3xg_out[static_cast<uint64_t>(axis) * num_groups + g] = p;
            }
        }
    } else if (idx < work_groups + work_tail) {
        const uint64_t t_idx = idx - work_groups;
        const uint32_t slot = static_cast<uint32_t>(t_idx / head_dim);
        const uint32_t d = static_cast<uint32_t>(t_idx % head_dim);
        if (slot < new_tail_len) {
            const uint32_t combined = num_groups * compress_ratio + slot;
            if (combined < tail_len) {
                new_tail_k_out[t_idx] = tail_k_in[static_cast<uint64_t>(combined) * head_dim + d];
            } else {
                new_tail_k_out[t_idx] = k_in[static_cast<uint64_t>(combined - tail_len) * head_dim + d];
            }
            if (d == 0U) {
                for (uint32_t axis = 0; axis < 3U; ++axis) {
                    int32_t p = (combined < tail_len)
                        ? tail_pos_3xr[static_cast<uint64_t>(axis) * compress_ratio + combined]
                        : pos_ids_3xs[static_cast<uint64_t>(axis) * seq_len + (combined - tail_len)];
                    new_tail_pos_3xr_out[static_cast<uint64_t>(axis) * compress_ratio + slot] = p;
                }
            }
        } else {
            new_tail_k_out[t_idx] = 0;
            if (d == 0U) {
                for (uint32_t axis = 0; axis < 3U; ++axis) {
                    new_tail_pos_3xr_out[static_cast<uint64_t>(axis) * compress_ratio + slot] = 0;
                }
            }
        }
    }
}

// Score compressed key groups for QSA top-k selection when past_len + seq_len > token_budget.
// scores_out: [seq_len, max_groups] FP32. Launch with grid = seq_len * max_groups, block = 256.
extern "C" __global__ void qwen4_qsa_score_groups_f32(
    const uint16_t* index_q,
    const uint16_t* compressed_k_cache,
    float* scores_out,
    uint32_t seq_len,
    uint32_t past_len,
    uint32_t max_groups,
    uint32_t index_n_heads,
    uint32_t index_head_dim,
    uint32_t compress_ratio
) {
    const uint64_t qg = static_cast<uint64_t>(blockIdx.x);
    const uint32_t q_idx = static_cast<uint32_t>(qg / max_groups);
    const uint32_t g = static_cast<uint32_t>(qg % max_groups);
    if (q_idx >= seq_len) return;
    const uint32_t abs_q = past_len + q_idx;
    const uint32_t complete_groups = (abs_q + 1U) / compress_ratio;
    if (g >= complete_groups) {
        if (threadIdx.x == 0U) scores_out[qg] = -INFINITY;
        return;
    }
    float total_score = 0.0f;
    const uint64_t k_base = static_cast<uint64_t>(g) * index_head_dim;
    for (uint32_t h = 0; h < index_n_heads; ++h) {
        const uint64_t q_base = (static_cast<uint64_t>(q_idx) * index_n_heads + h) * index_head_dim;
        float dot = 0.0f;
        for (uint32_t d = threadIdx.x; d < index_head_dim; d += blockDim.x) {
            dot += q4_from_bf16(index_q[q_base + d]) * q4_from_bf16(compressed_k_cache[k_base + d]);
        }
        dot = q4_block_sum_256(dot);
        if (dot > 0.0f) total_score += dot;
    }
    if (threadIdx.x == 0U) {
        scores_out[qg] = total_score * rsqrtf(static_cast<float>(index_head_dim));
    }
}

// Deterministically select top group_budget groups per query + append unfinished tail indices.
// scores_inout: [seq_len, max_groups] FP32 (mutated in-place to mark selected groups -INF).
// topk_kv_out: [seq_len, max_selected] int32 where max_selected = token_budget + (compress_ratio - 1).
// Launch with grid = seq_len, block = 256.
extern "C" __global__ void qwen4_qsa_select_topk_i32(
    float* scores_inout,
    int32_t* topk_kv_out,
    uint32_t seq_len,
    uint32_t past_len,
    uint32_t max_groups,
    uint32_t token_budget,
    uint32_t compress_ratio
) {
    const uint32_t q_idx = blockIdx.x;
    if (q_idx >= seq_len) return;
    const uint32_t abs_q = past_len + q_idx;
    const uint32_t complete_groups = (abs_q + 1U) / compress_ratio;
    const uint32_t group_budget = token_budget / compress_ratio;
    const uint32_t max_selected = token_budget + (compress_ratio - 1U);
    int32_t* row_out = topk_kv_out + static_cast<uint64_t>(q_idx) * max_selected;

    for (uint32_t slot = threadIdx.x; slot < max_selected; slot += blockDim.x) {
        row_out[slot] = -1;
    }
    __syncthreads();

    if (complete_groups <= group_budget) {
        const uint32_t visible = abs_q + 1U;
        for (uint32_t pos = threadIdx.x; pos < visible && pos < max_selected; pos += blockDim.x) {
            row_out[pos] = static_cast<int32_t>(pos);
        }
        return;
    }

    float* row_scores = scores_inout + static_cast<uint64_t>(q_idx) * max_groups;
    __shared__ float warp_vals[8];
    __shared__ uint32_t warp_idxs[8];
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = threadIdx.x >> 5;

    for (uint32_t k = 0; k < group_budget; ++k) {
        float best_val = -INFINITY;
        uint32_t best_idx = UINT32_MAX;
        for (uint32_t g = threadIdx.x; g < complete_groups; g += blockDim.x) {
            const float s = row_scores[g];
            if (s > best_val || (s == best_val && g < best_idx)) {
                best_val = s;
                best_idx = g;
            }
        }
        for (unsigned offset = 16; offset; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffU, best_val, offset);
            const uint32_t oi = __shfl_down_sync(0xffffffffU, best_idx, offset);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0) {
            warp_vals[warp] = best_val;
            warp_idxs[warp] = best_idx;
        }
        __syncthreads();
        if (warp == 0) {
            float bv = lane < 8 ? warp_vals[lane] : -INFINITY;
            uint32_t bi = lane < 8 ? warp_idxs[lane] : UINT32_MAX;
            for (unsigned offset = 16; offset; offset >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffU, bv, offset);
                const uint32_t oi = __shfl_down_sync(0xffffffffU, bi, offset);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                warp_vals[0] = bv;
                warp_idxs[0] = bi;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0U && warp_idxs[0] != UINT32_MAX && isfinite(warp_vals[0])) {
            const uint32_t chosen = warp_idxs[0];
            row_scores[chosen] = -INFINITY;
            for (uint32_t off = 0; off < compress_ratio; ++off) {
                row_out[k * compress_ratio + off] = static_cast<int32_t>(chosen * compress_ratio + off);
            }
        }
        __syncthreads();
    }

    // Append unfinished tail outside the token_budget.
    if (threadIdx.x == 0U) {
        const uint32_t tail_start = complete_groups * compress_ratio;
        for (uint32_t off = 0; off + 1U < compress_ratio; ++off) {
            const uint32_t pos = tail_start + off;
            if (pos <= abs_q) {
                row_out[token_budget + off] = static_cast<int32_t>(pos);
            }
        }
    }
}

// Numerically stable O(1)-memory online softmax GQA attention with optional QSA topk_kv_indices
// and fused output sigmoid gating (attn_out * sigmoid(gate)).
// Supports head_dim <= 256. Launch with grid = seq_len * heads, block = 256.
extern "C" __global__ void qwen4_qsa_attention_bf16(
    const uint16_t* query,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    const uint16_t* gate,
    const int32_t* topk_kv_indices,
    uint16_t* output,
    uint32_t seq_len,
    uint32_t past_len,
    uint32_t heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    float scale,
    uint32_t max_selected
) {
    const uint64_t qh = static_cast<uint64_t>(blockIdx.x);
    const uint32_t q_idx = static_cast<uint32_t>(qh / heads);
    const uint32_t head = static_cast<uint32_t>(qh % heads);
    if (q_idx >= seq_len) return;
    const uint32_t kv_head = head / (heads / kv_heads);
    const uint32_t d = threadIdx.x;
    const uint32_t abs_q = past_len + q_idx;
    const uint32_t kv_width = kv_heads * head_dim;

    const uint64_t q_offset = qh * head_dim + d;
    const float q_val = (d < head_dim) ? (q4_from_bf16(query[q_offset]) * scale) : 0.0f;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc = 0.0f;

    const uint32_t steps = (topk_kv_indices == nullptr) ? (abs_q + 1U) : max_selected;
    const int32_t* sel_row = (topk_kv_indices == nullptr)
        ? nullptr
        : (topk_kv_indices + static_cast<uint64_t>(q_idx) * max_selected);

    for (uint32_t step = 0; step < steps; ++step) {
        const int32_t k_pos = (sel_row == nullptr) ? static_cast<int32_t>(step) : sel_row[step];
        if (k_pos < 0 || static_cast<uint32_t>(k_pos) > abs_q) continue;
        const uint64_t kv_offset =
            static_cast<uint64_t>(k_pos) * kv_width + static_cast<uint64_t>(kv_head) * head_dim + d;
        const float k_val = (d < head_dim) ? q4_from_bf16(k_cache[kv_offset]) : 0.0f;
        const float score = q4_block_sum_256(q_val * k_val);
        const float m_new = fmaxf(m_i, score);
        const float alpha = isinf(m_i) ? 0.0f : expf(m_i - m_new);
        const float p = expf(score - m_new);
        const float v_val = (d < head_dim) ? q4_from_bf16(v_cache[kv_offset]) : 0.0f;
        acc = acc * alpha + p * v_val;
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if (d < head_dim) {
        const float attn_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
        const float attn_bf16 = q4_from_bf16(q4_to_bf16(attn_val));
        const float g_val = q4_from_bf16(gate[q_offset]);
        output[q_offset] = q4_to_bf16(attn_bf16 * q4_sigmoid(g_val));
    }
}

// Sparse MoE top-k router in FP32 with optional top-k probability normalization and BF16 rounding.
// Supports num_experts <= 1024. Launch with grid = seq_len, block = 256.
extern "C" __global__ void qwen4_moe_topk_router_f32(
    const uint16_t* router_logits,
    uint32_t* topk_indices,
    float* topk_weights,
    uint32_t seq_len,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t norm_topk_prob
) {
    const uint32_t t = blockIdx.x;
    if (t >= seq_len) return;
    __shared__ float sh_probs[1024];
    __shared__ float warp_vals[8];
    __shared__ uint32_t warp_idxs[8];
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = threadIdx.x >> 5;
    const uint64_t row_base = static_cast<uint64_t>(t) * num_experts;

    float local_max = -INFINITY;
    for (uint32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
        local_max = fmaxf(local_max, q4_from_bf16(router_logits[row_base + e]));
    }
    const float max_val = q4_block_max_256(local_max);

    float local_sum = 0.0f;
    for (uint32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
        const float ex = expf(q4_from_bf16(router_logits[row_base + e]) - max_val);
        sh_probs[e] = ex;
        local_sum += ex;
    }
    const float denom = q4_block_sum_256(local_sum);
    for (uint32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
        sh_probs[e] /= denom;
    }
    __syncthreads();

    const uint64_t out_base = static_cast<uint64_t>(t) * top_k;
    float weight_sum = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
        float bv = -INFINITY;
        uint32_t bi = UINT32_MAX;
        for (uint32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
            const float p = sh_probs[e];
            if (p > bv || (p == bv && e < bi)) {
                bv = p;
                bi = e;
            }
        }
        for (unsigned offset = 16; offset; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffU, bv, offset);
            const uint32_t oi = __shfl_down_sync(0xffffffffU, bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            warp_vals[warp] = bv;
            warp_idxs[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float mv = lane < 8 ? warp_vals[lane] : -INFINITY;
            uint32_t mi = lane < 8 ? warp_idxs[lane] : UINT32_MAX;
            for (unsigned offset = 16; offset; offset >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffU, mv, offset);
                const uint32_t oi = __shfl_down_sync(0xffffffffU, mi, offset);
                if (ov > mv || (ov == mv && oi < mi)) {
                    mv = ov;
                    mi = oi;
                }
            }
            if (lane == 0) {
                warp_vals[0] = mv;
                warp_idxs[0] = mi;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0U) {
            const uint32_t chosen = warp_idxs[0];
            const float prob = warp_vals[0];
            if (chosen < num_experts) {
                sh_probs[chosen] = -INFINITY;
            }
            topk_indices[out_base + k] = chosen;
            topk_weights[out_base + k] = prob;
            weight_sum += prob;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0U) {
        for (uint32_t k = 0; k < top_k; ++k) {
            float w = topk_weights[out_base + k];
            if (norm_topk_prob != 0U && weight_sum > 0.0f) {
                w /= weight_sum;
            }
            topk_weights[out_base + k] = q4_from_bf16(q4_to_bf16(w));
        }
    }
}

// Gather rows from [seq_len, width] BF16 according to token_indices [count].
extern "C" __global__ void qwen4_gather_rows_bf16(
    const uint16_t* input,
    const uint32_t* token_indices,
    uint16_t* output,
    uint32_t count,
    uint32_t width
) {
    const uint64_t total = static_cast<uint64_t>(count) * width;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t row = static_cast<uint32_t>(i / width);
    const uint32_t col = static_cast<uint32_t>(i % width);
    const uint32_t src_row = token_indices[row];
    output[i] = input[static_cast<uint64_t>(src_row) * width + col];
}

// SwiGLU split on packed [rows, 2 * intermediate_dim] BF16 -> [rows, intermediate_dim] BF16.
extern "C" __global__ void qwen4_swiglu_split_bf16(
    const uint16_t* gate_up,
    uint16_t* output,
    uint32_t rows,
    uint32_t intermediate_dim
) {
    const uint64_t total = static_cast<uint64_t>(rows) * intermediate_dim;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint64_t row = i / intermediate_dim;
    const uint32_t col = static_cast<uint32_t>(i % intermediate_dim);
    const uint64_t src_base = row * (2ULL * intermediate_dim);
    const float g = q4_from_bf16(gate_up[src_base + col]);
    const float u = q4_from_bf16(gate_up[src_base + intermediate_dim + col]);
    const float act = q4_from_bf16(q4_to_bf16(q4_silu(g)));
    output[i] = q4_to_bf16(act * u);
}

// Scatter weighted expert outputs into BF16 accumulator (unique token_indices per expert -> race-free).
extern "C" __global__ void qwen4_scatter_weighted_add_bf16(
    const uint16_t* expert_out,
    const uint32_t* token_indices,
    const float* weights,
    uint16_t* accum_bf16,
    uint32_t count,
    uint32_t width
) {
    const uint64_t total = static_cast<uint64_t>(count) * width;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t row = static_cast<uint32_t>(i / width);
    const uint32_t col = static_cast<uint32_t>(i % width);
    const uint32_t dst_row = token_indices[row];
    const uint64_t dst_idx = static_cast<uint64_t>(dst_row) * width + col;
    const float scaled = q4_from_bf16(q4_to_bf16(q4_from_bf16(expert_out[i]) * weights[row]));
    accum_bf16[dst_idx] = q4_to_bf16(q4_from_bf16(accum_bf16[dst_idx]) + scaled);
}

// Combine sparse expert sum with sigmoid-gated shared expert output.
extern "C" __global__ void qwen4_shared_expert_gate_add_bf16(
    const uint16_t* moe_out,
    const uint16_t* shared_out,
    const uint16_t* shared_gate_logit,
    uint16_t* output,
    uint32_t seq_len,
    uint32_t hidden_size
) {
    const uint64_t total = static_cast<uint64_t>(seq_len) * hidden_size;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint64_t t = i / hidden_size;
    const float g = q4_from_bf16(q4_to_bf16(q4_sigmoid(q4_from_bf16(shared_gate_logit[t]))));
    output[i] = q4_to_bf16(q4_from_bf16(moe_out[i]) + g * q4_from_bf16(shared_out[i]));
}

#define Q4_MOE_SHMEM_MAX_ELEMS 4096U

static __device__ __forceinline__ float q4_dot_bf16_warp(
    const uint16_t* row,
    const uint16_t* x,
    uint32_t dim,
    unsigned lane
) {
    float acc = 0.0f;
    const bool aligned_vec = ((dim & 7U) == 0U)
        && ((reinterpret_cast<uintptr_t>(row) & 15U) == 0U)
        && ((reinterpret_cast<uintptr_t>(x) & 15U) == 0U);
    if (aligned_vec) {
        const uint4* row4 = reinterpret_cast<const uint4*>(row);
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        const uint32_t vec_dim = dim >> 3;
        for (uint32_t i = lane; i < vec_dim; i += 32U) {
            const uint4 wv = row4[i];
            const uint4 xv = x4[i];
            acc = fmaf(q4_from_bf16(static_cast<uint16_t>(wv.x & 0xffffU)),
                       q4_from_bf16(static_cast<uint16_t>(xv.x & 0xffffU)), acc);
            acc = fmaf(q4_from_bf16(static_cast<uint16_t>(wv.x >> 16)),
                       q4_from_bf16(static_cast<uint16_t>(xv.x >> 16)), acc);
            acc = fmaf(q4_from_bf16(static_cast<uint16_t>(wv.y & 0xffffU)),
                       q4_from_bf16(static_cast<uint16_t>(xv.y & 0xffffU)), acc);
            acc = fmaf(q4_from_bf16(static_cast<uint16_t>(wv.y >> 16)),
                       q4_from_bf16(static_cast<uint16_t>(xv.y >> 16)), acc);
            acc = fmaf(q4_from_bf16(static_cast<uint16_t>(wv.z & 0xffffU)),
                       q4_from_bf16(static_cast<uint16_t>(xv.z & 0xffffU)), acc);
            acc = fmaf(q4_from_bf16(static_cast<uint16_t>(wv.z >> 16)),
                       q4_from_bf16(static_cast<uint16_t>(xv.z >> 16)), acc);
            acc = fmaf(q4_from_bf16(static_cast<uint16_t>(wv.w & 0xffffU)),
                       q4_from_bf16(static_cast<uint16_t>(xv.w & 0xffffU)), acc);
            acc = fmaf(q4_from_bf16(static_cast<uint16_t>(wv.w >> 16)),
                       q4_from_bf16(static_cast<uint16_t>(xv.w >> 16)), acc);
        }
    } else {
        for (uint32_t d = lane; d < dim; d += 32U) {
            acc = fmaf(q4_from_bf16(row[d]), q4_from_bf16(x[d]), acc);
        }
    }
    for (unsigned offset = 16; offset; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffU, acc, offset);
    }
    return acc;
}

// GPU-resident single-token (seq_len == 1) Sparse MoE fused Gate+Up GEMV + SwiGLU.
// Launch with grid = (ceil(intermediate_size / 4), top_k, 1), block = (128, 1, 1).
extern "C" __global__ void qwen4_moe_decode_gate_up_swiglu_bf16(
    const uint16_t* x,
    const uint16_t* experts_gate_up,
    const uint32_t* topk_indices,
    uint16_t* out_mid,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    uint32_t num_experts,
    uint32_t top_k
) {
    __shared__ __align__(16) uint16_t sh_x[Q4_MOE_SHMEM_MAX_ELEMS];
    const uint16_t* x_src = x;
    if (hidden_size <= Q4_MOE_SHMEM_MAX_ELEMS) {
        for (uint32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            sh_x[i] = x[i];
        }
        __syncthreads();
        x_src = sh_x;
    }

    const uint32_t k = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const uint32_t j = blockIdx.x * 4U + warp;
    if (k >= top_k || j >= intermediate_size) return;

    const uint32_t expert_idx = topk_indices[k];
    if (expert_idx >= num_experts) {
        if (lane == 0U) {
            out_mid[static_cast<uint64_t>(k) * intermediate_size + j] = 0;
        }
        return;
    }

    const uint64_t expert_base = static_cast<uint64_t>(expert_idx) * (2ULL * intermediate_size);
    const uint16_t* gate_row = experts_gate_up + (expert_base + j) * hidden_size;
    const uint16_t* up_row = experts_gate_up + (expert_base + intermediate_size + j) * hidden_size;
    const float gate_dot = q4_dot_bf16_warp(gate_row, x_src, hidden_size, lane);
    const float up_dot = q4_dot_bf16_warp(up_row, x_src, hidden_size, lane);
    if (lane == 0U) {
        const float g = q4_from_bf16(q4_to_bf16(gate_dot));
        const float u = q4_from_bf16(q4_to_bf16(up_dot));
        const float act = q4_from_bf16(q4_to_bf16(q4_silu(g)));
        out_mid[static_cast<uint64_t>(k) * intermediate_size + j] = q4_to_bf16(act * u);
    }
}

// GPU-resident single-token (seq_len == 1) Sparse MoE Down GEMV across active experts.
// Launch with grid = (ceil(hidden_size / 4), top_k, 1), block = (128, 1, 1).
extern "C" __global__ void qwen4_moe_decode_down_bf16(
    const uint16_t* mid,
    const uint16_t* experts_down,
    const uint32_t* topk_indices,
    uint16_t* expert_outs,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    uint32_t num_experts,
    uint32_t top_k
) {
    __shared__ __align__(16) uint16_t sh_mid[Q4_MOE_SHMEM_MAX_ELEMS];
    const uint32_t k = blockIdx.y;
    if (k >= top_k) return;
    const uint16_t* mid_k = mid + static_cast<uint64_t>(k) * intermediate_size;
    const uint16_t* mid_src = mid_k;
    if (intermediate_size <= Q4_MOE_SHMEM_MAX_ELEMS) {
        for (uint32_t i = threadIdx.x; i < intermediate_size; i += blockDim.x) {
            sh_mid[i] = mid_k[i];
        }
        __syncthreads();
        mid_src = sh_mid;
    }

    const uint32_t warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const uint32_t d = blockIdx.x * 4U + warp;
    if (d >= hidden_size) return;

    const uint32_t expert_idx = topk_indices[k];
    if (expert_idx >= num_experts) {
        if (lane == 0U) {
            expert_outs[static_cast<uint64_t>(k) * hidden_size + d] = 0;
        }
        return;
    }

    const uint64_t row_idx = static_cast<uint64_t>(expert_idx) * hidden_size + d;
    const uint16_t* down_row = experts_down + row_idx * intermediate_size;
    const float dot = q4_dot_bf16_warp(down_row, mid_src, intermediate_size, lane);
    if (lane == 0U) {
        expert_outs[static_cast<uint64_t>(k) * hidden_size + d] = q4_to_bf16(dot);
    }
}

// Deterministic ascending-expert_idx BF16 weighted reduction fused with shared-expert sigmoid add.
// Supports top_k <= 64. Launch with grid = ceil(hidden_size / 256), block = 256.
extern "C" __global__ void qwen4_moe_decode_reduce_shared_add_bf16(
    const uint16_t* expert_outs,
    const uint32_t* topk_indices,
    const float* topk_weights,
    const uint16_t* shared_out,
    const uint16_t* shared_gate_logit,
    uint16_t* output,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k
) {
    __shared__ uint32_t sh_slots[64];
    __shared__ uint32_t sh_experts[64];
    __shared__ float sh_weights[64];
    __shared__ uint32_t sh_count;
    __shared__ float sh_shared_gate;

    if (threadIdx.x == 0U) {
        uint32_t count = 0U;
        const uint32_t capped = top_k < 64U ? top_k : 64U;
        for (uint32_t k = 0U; k < capped; ++k) {
            const uint32_t e = topk_indices[k];
            if (e < num_experts) {
                sh_slots[count] = k;
                sh_experts[count] = e;
                sh_weights[count] = topk_weights[k];
                ++count;
            }
        }
        // Sort active slots by ascending expert_idx to match the canonical 0..num_experts loop order.
        for (uint32_t i = 1U; i < count; ++i) {
            const uint32_t slot = sh_slots[i];
            const uint32_t exp_id = sh_experts[i];
            const float w = sh_weights[i];
            uint32_t j = i;
            while (j > 0U && sh_experts[j - 1U] > exp_id) {
                sh_slots[j] = sh_slots[j - 1U];
                sh_experts[j] = sh_experts[j - 1U];
                sh_weights[j] = sh_weights[j - 1U];
                --j;
            }
            sh_slots[j] = slot;
            sh_experts[j] = exp_id;
            sh_weights[j] = w;
        }
        sh_count = count;
        sh_shared_gate = q4_from_bf16(q4_to_bf16(q4_sigmoid(q4_from_bf16(shared_gate_logit[0]))));
    }
    __syncthreads();

    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden_size) return;
    float acc = 0.0f;
    const uint32_t count = sh_count;
    for (uint32_t s = 0U; s < count; ++s) {
        const uint32_t k = sh_slots[s];
        const float val = q4_from_bf16(expert_outs[static_cast<uint64_t>(k) * hidden_size + d]);
        const float scaled = q4_from_bf16(q4_to_bf16(val * sh_weights[s]));
        acc = q4_from_bf16(q4_to_bf16(acc + scaled));
    }
    output[d] = q4_to_bf16(acc + sh_shared_gate * q4_from_bf16(shared_out[d]));
}

// Split concatenated [seq_len, q_width + k_width] BF16 into contiguous q_out and k_out.
extern "C" __global__ void qwen4_split_last_dim_bf16(
    const uint16_t* input,
    uint16_t* first_out,
    uint16_t* second_out,
    uint32_t seq_len,
    uint32_t first_width,
    uint32_t second_width
) {
    const uint32_t total_width = first_width + second_width;
    const uint64_t total = static_cast<uint64_t>(seq_len) * total_width;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint64_t row = i / total_width;
    const uint32_t col = static_cast<uint32_t>(i % total_width);
    if (col < first_width) {
        first_out[row * first_width + col] = input[i];
    } else {
        second_out[row * second_width + (col - first_width)] = input[i];
    }
}

// Split concatenated [seq_len, w0 + w1 + w2 + w3] BF16 into four contiguous outputs.
extern "C" __global__ void qwen4_split4_last_dim_bf16(
    const uint16_t* input,
    uint16_t* out0,
    uint16_t* out1,
    uint16_t* out2,
    uint16_t* out3,
    uint32_t seq_len,
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t w3
) {
    const uint32_t total_width = w0 + w1 + w2 + w3;
    const uint64_t total = static_cast<uint64_t>(seq_len) * total_width;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint64_t row = i / total_width;
    const uint32_t col = static_cast<uint32_t>(i % total_width);
    if (col < w0) {
        out0[row * w0 + col] = input[i];
    } else if (col < w0 + w1) {
        out1[row * w1 + (col - w0)] = input[i];
    } else if (col < w0 + w1 + w2) {
        out2[row * w2 + (col - w0 - w1)] = input[i];
    } else {
        out3[row * w3 + (col - w0 - w1 - w2)] = input[i];
    }
}

// Zero-fill a BF16 buffer.
extern "C" __global__ void qwen4_zero_bf16(uint16_t* output, uint64_t elements) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = 0;
}

// Copy BF16 buffer device-to-device.
extern "C" __global__ void qwen4_copy_bf16(
    const uint16_t* src,
    uint16_t* dst,
    uint64_t elements
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) dst[i] = src[i];
}

// Cast FP32 buffer to BF16.
extern "C" __global__ void qwen4_f32_to_bf16(
    const float* src,
    uint16_t* dst,
    uint64_t elements
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) dst[i] = q4_to_bf16(src[i]);
}

// Add 1D BF16 bias [width] to every row of [rows, width] BF16.
extern "C" __global__ void qwen4_add_bias_bf16(
    const uint16_t* input,
    const uint16_t* bias,
    uint16_t* output,
    uint32_t rows,
    uint32_t width
) {
    const uint64_t total = static_cast<uint64_t>(rows) * width;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t c = static_cast<uint32_t>(i % width);
    output[i] = q4_to_bf16(q4_from_bf16(input[i]) + q4_from_bf16(bias[c]));
}

// Standard affine LayerNorm(width, eps) in FP32 -> BF16. Launch with grid = rows, block = 256.
extern "C" __global__ void qwen4_layer_norm_bf16(
    const uint16_t* input,
    const uint16_t* weight,
    const uint16_t* bias,
    uint16_t* output,
    uint32_t width,
    float epsilon
) {
    const uint64_t start = static_cast<uint64_t>(blockIdx.x) * width;
    float sum = 0.0f;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        sum += q4_from_bf16(input[start + c]);
    }
    const float mean = q4_block_sum_256(sum) / static_cast<float>(width);
    float var = 0.0f;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float d = q4_from_bf16(input[start + c]) - mean;
        var += d * d;
    }
    const float inv_std = rsqrtf(q4_block_sum_256(var) / static_cast<float>(width) + epsilon);
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float norm = (q4_from_bf16(input[start + c]) - mean) * inv_std;
        const float val = norm * q4_from_bf16(weight[c]) + q4_from_bf16(bias[c]);
        output[start + c] = q4_to_bf16(val);
    }
}

// Elementwise GELU on BF16: approx_tanh != 0 -> gelu_pytorch_tanh; 0 -> exact erf GELU.
extern "C" __global__ void qwen4_gelu_bf16(
    const uint16_t* input,
    uint16_t* output,
    uint64_t elements,
    uint32_t approx_tanh
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const float x = q4_from_bf16(input[i]);
    float y;
    if (approx_tanh != 0U) {
        const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        y = 0.5f * x * (1.0f + tanhf(inner));
    } else {
        y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    }
    output[i] = q4_to_bf16(y);
}

// Add bilinear-interpolated 4-tap learned position embeddings to vision patch embeddings.
extern "C" __global__ void qwen4_vision_pos_embed_add_bf16(
    const uint16_t* hidden,
    const uint16_t* pos_table,
    const uint32_t* interp_indices,
    const float* interp_weights,
    uint16_t* output,
    uint32_t num_patches,
    uint32_t hidden_size
) {
    const uint64_t total = static_cast<uint64_t>(num_patches) * hidden_size;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint64_t p = i / hidden_size;
    const uint32_t c = static_cast<uint32_t>(i % hidden_size);
    const uint64_t tap_base = p * 4ULL;
    float pos_sum = 0.0f;
    for (uint32_t k = 0; k < 4U; ++k) {
        const uint64_t tbl_row = interp_indices[tap_base + k];
        pos_sum += q4_from_bf16(pos_table[tbl_row * hidden_size + c]) * interp_weights[tap_base + k];
    }
    const float pos_bf16 = q4_from_bf16(q4_to_bf16(pos_sum));
    output[i] = q4_to_bf16(q4_from_bf16(hidden[i]) + pos_bf16);
}

// Split vision qkv [seq_len, 3, num_heads, head_dim] into q, k, v [seq_len, num_heads * head_dim]
// and apply 2D axial rotary embeddings in FP32 -> BF16 to q and k.
extern "C" __global__ void qwen4_vision_qkv_rope_bf16(
    const uint16_t* qkv,
    const int32_t* pos_ids_2d,
    uint16_t* q_out,
    uint16_t* k_out,
    uint16_t* v_out,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t head_dim,
    float theta
) {
    const uint32_t width = num_heads * head_dim;
    const uint64_t total = static_cast<uint64_t>(seq_len) * width;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint64_t t = i / width;
    const uint32_t hd = static_cast<uint32_t>(i % width);
    const uint32_t h = hd / head_dim;
    const uint32_t d = hd % head_dim;

    const uint64_t row_base = t * (3ULL * width);
    const uint64_t q_base = row_base + static_cast<uint64_t>(h) * head_dim;
    const uint64_t k_base = row_base + width + static_cast<uint64_t>(h) * head_dim;
    const uint64_t v_base = row_base + 2ULL * width + static_cast<uint64_t>(h) * head_dim;
    v_out[i] = qkv[v_base + d];

    const uint32_t half = head_dim / 2U;
    const uint32_t quarter = head_dim / 4U;
    const uint32_t local = (d < half) ? d : (d - half);
    const uint32_t axis = (local < quarter) ? 0U : 1U;
    const uint32_t freq_idx = (local < quarter) ? local : (local - quarter);
    const float inv_freq = 1.0f / powf(theta, static_cast<float>(2U * freq_idx) / static_cast<float>(half));
    const float pos = static_cast<float>(pos_ids_2d[t * 2ULL + axis]);
    const float angle = pos * inv_freq;
    const float cos_v = cosf(angle);
    const float sin_v = sinf(angle);
    const uint32_t partner_d = (d < half) ? (d + half) : (d - half);

    const float q0 = q4_from_bf16(qkv[q_base + d]);
    const float qp = q4_from_bf16(qkv[q_base + partner_d]);
    q_out[i] = q4_to_bf16((d < half) ? (q0 * cos_v - qp * sin_v) : (q0 * cos_v + qp * sin_v));

    const float k0 = q4_from_bf16(qkv[k_base + d]);
    const float kp = q4_from_bf16(qkv[k_base + partner_d]);
    k_out[i] = q4_to_bf16((d < half) ? (k0 * cos_v - kp * sin_v) : (k0 * cos_v + kp * sin_v));
}

// Packed variable-length bidirectional vision attention using O(1)-memory online softmax.
// seg_bounds: [seq_len * 2] int32 storing (seg_start, seg_end) for each query patch.
// Supports head_dim <= 128. Launch with grid = seq_len * num_heads, block = 128.
extern "C" __global__ void qwen4_vision_attention_bf16(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const int32_t* seg_bounds,
    uint16_t* output,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t head_dim,
    float scale
) {
    const uint64_t qh = static_cast<uint64_t>(blockIdx.x);
    const uint32_t q_idx = static_cast<uint32_t>(qh / num_heads);
    const uint32_t head = static_cast<uint32_t>(qh % num_heads);
    if (q_idx >= seq_len) return;
    const uint32_t d = threadIdx.x;
    const uint32_t width = num_heads * head_dim;
    const uint64_t q_off = qh * head_dim + d;
    const float q_val = (d < head_dim) ? (q4_from_bf16(q[q_off]) * scale) : 0.0f;

    const int32_t seg_start = seg_bounds[q_idx * 2ULL];
    const int32_t seg_end = seg_bounds[q_idx * 2ULL + 1ULL];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (int32_t k_pos = seg_start; k_pos < seg_end; ++k_pos) {
        const uint64_t kv_off =
            static_cast<uint64_t>(k_pos) * width + static_cast<uint64_t>(head) * head_dim + d;
        const float k_val = (d < head_dim) ? q4_from_bf16(k[kv_off]) : 0.0f;
        const float score = q4_block_sum_128(q_val * k_val);
        const float m_new = fmaxf(m_i, score);
        const float alpha = isinf(m_i) ? 0.0f : expf(m_i - m_new);
        const float p = expf(score - m_new);
        const float v_val = (d < head_dim) ? q4_from_bf16(v[kv_off]) : 0.0f;
        acc = acc * alpha + p * v_val;
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if (d < head_dim) {
        output[q_off] = q4_to_bf16((l_i > 0.0f) ? (acc / l_i) : 0.0f);
    }
}

// Scatter merged vision token embeddings [num_vision_tokens, hidden_size] into text_embeds
// at unique positions dst_positions[0..num_vision_tokens].
extern "C" __global__ void qwen4_scatter_vision_embeds_bf16(
    const uint16_t* vision_embeds,
    const uint32_t* dst_positions,
    uint16_t* text_embeds_inout,
    uint32_t num_vision_tokens,
    uint32_t hidden_size
) {
    const uint64_t total = static_cast<uint64_t>(num_vision_tokens) * hidden_size;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t row = static_cast<uint32_t>(i / hidden_size);
    const uint32_t col = static_cast<uint32_t>(i % hidden_size);
    const uint32_t dst_pos = dst_positions[row];
    text_embeds_inout[static_cast<uint64_t>(dst_pos) * hidden_size + col] = vision_embeds[i];
}

// Single-row transposed BF16-weight matrix-vector product in FP32:
// d_in[c] = sum_{r=0..out_rows-1} d_out[r] * from_bf16(weight[r, c]).
// Launch with grid = in_cols, block = 256.
extern "C" __global__ void qwen4_matvec_t_bf16_f32(
    const float* d_out,
    const uint16_t* weight_bf16,
    float* d_in,
    uint32_t out_rows,
    uint32_t in_cols
) {
    const uint32_t col = blockIdx.x;
    if (col >= in_cols) return;
    float sum = 0.0f;
    for (uint32_t r = threadIdx.x; r < out_rows; r += blockDim.x) {
        sum += d_out[r] * q4_from_bf16(weight_bf16[static_cast<uint64_t>(r) * in_cols + col]);
    }
    sum = q4_block_sum_256(sum);
    if (threadIdx.x == 0U) {
        d_in[col] = sum;
    }
}

// Reverse-mode VJP through single-row hyper-connection stream mixing:
// mixed[c] = mean_s(sigmoid(mix_logits[s, c]) * normed[s, c]).
extern "C" __global__ void qwen4_hc_mix_streams_vjp_f32(
    const uint16_t* normed_bf16,
    const uint16_t* mix_logits_bf16,
    const float* d_mixed,
    float* d_normed_out,
    float* d_mix_logits_out,
    uint32_t hidden_size,
    uint32_t hc_count
) {
    const uint64_t total = static_cast<uint64_t>(hc_count) * hidden_size;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t c = static_cast<uint32_t>(i % hidden_size);
    const float g = d_mixed[c] / static_cast<float>(hc_count);
    const float w = q4_sigmoid(q4_from_bf16(mix_logits_bf16[i]));
    d_normed_out[i] = g * w;
    d_mix_logits_out[i] = g * q4_from_bf16(normed_bf16[i]) * w * (1.0f - w);
}

// Reverse-mode VJP through silu(down * inv_hc_count).
extern "C" __global__ void qwen4_hc_silu_scale_vjp_f32(
    const uint16_t* down_bf16,
    const float* d_act,
    float* d_down_out,
    uint64_t elements,
    float inv_hc_count
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const float y = q4_from_bf16(down_bf16[i]) * inv_hc_count;
    const float s = q4_sigmoid(y);
    d_down_out[i] = d_act[i] * inv_hc_count * s * (1.0f + y * (1.0f - s));
}

// Reverse-mode VJP through single-row grouped (1 + weight) RMSNorm in FP32.
// Launch with grid = width / group_size, block = 256.
extern "C" __global__ void qwen4_rms_norm_one_plus_vjp_f32(
    const uint16_t* input_bf16,
    const uint16_t* weight_bf16,
    const float* d_out,
    float* d_input_out,
    uint32_t width,
    uint32_t group_size,
    float epsilon
) {
    const uint32_t gsize = (group_size == 0U || group_size > width) ? width : group_size;
    const uint32_t num_groups = width / gsize;
    const uint32_t group = blockIdx.x;
    if (group >= num_groups) return;
    const uint32_t base = group * gsize;

    float sq = 0.0f;
    float prod = 0.0f;
    for (uint32_t c = threadIdx.x; c < gsize; c += blockDim.x) {
        const float x = q4_from_bf16(input_bf16[base + c]);
        const float w = 1.0f + q4_from_bf16(weight_bf16[base + c]);
        sq += x * x;
        prod += x * w * d_out[base + c];
    }
    const float inv_rms = rsqrtf(q4_block_sum_256(sq) / static_cast<float>(gsize) + epsilon);
    const float corr =
        q4_block_sum_256(prod) * inv_rms * inv_rms * inv_rms / static_cast<float>(gsize);
    for (uint32_t c = threadIdx.x; c < gsize; c += blockDim.x) {
        const float x = q4_from_bf16(input_bf16[base + c]);
        const float w = 1.0f + q4_from_bf16(weight_bf16[base + c]);
        d_input_out[base + c] = w * d_out[base + c] * inv_rms - x * corr;
    }
}

// Fused top-layer gradient accumulation for `layers.{L-1}.mlp.shared_expert.down_proj.weight`
// through `mlp_hc.inject_add` and `shared_expert_gate_add` (0.0 MoE router drift across all layers).
extern "C" __global__ void qwen4_top_shared_down_grad_f32(
    const float* d_h_out,
    const uint16_t* mlp_inject_logits_bf16,
    const uint16_t* shared_gate_logit_bf16,
    const uint16_t* shared_mid_bf16,
    float* grad_down_accum,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    uint32_t hc_count,
    float scale
) {
    const uint64_t total = static_cast<uint64_t>(hidden_size) * intermediate_size;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t h = static_cast<uint32_t>(idx / intermediate_size);
    const uint32_t col = static_cast<uint32_t>(idx % intermediate_size);

    float d_mlp = 0.0f;
    for (uint32_t s = 0; s < hc_count; ++s) {
        const float raw = q4_from_bf16(mlp_inject_logits_bf16[s]) / static_cast<float>(hc_count);
        const float inj = 2.0f * q4_sigmoid(raw);
        d_mlp += d_h_out[static_cast<uint64_t>(s) * hidden_size + h] * inj;
    }
    const float sh_gate = q4_sigmoid(q4_from_bf16(shared_gate_logit_bf16[0]));
    const float mid = q4_from_bf16(shared_mid_bf16[col]);
    grad_down_accum[idx] += scale * (d_mlp * sh_gate) * mid;
}
