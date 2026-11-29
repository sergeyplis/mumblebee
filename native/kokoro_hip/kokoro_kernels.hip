#include "kokoro_kernels.h"

#include <cmath>
#include <hip/hip_runtime.h>

namespace kokoro_hip {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kRsqrt2 = 0.70710678118654752440f;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset, 32);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down(v, offset, 32));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0) {
        total = (lane < nwarps) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float total = -1e30f;
    if (wid == 0) {
        total = (lane < nwarps) ? smem[lane] : -1e30f;
        total = warp_reduce_max(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

// ============================================================================
// PL-BERT / Transformer kernels
// ============================================================================

__global__ void k_albert_embed_ln(
    const int32_t* __restrict__ input_ids,
    const float* __restrict__ word_emb,
    const float* __restrict__ pos_emb,
    const float* __restrict__ tok_type_emb0,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ out,
    int B, int L, float eps) {
    // 1 block per (b, t), blockDim.x = 128
    int row = blockIdx.x;
    if (row >= B * L) return;
    int t = row % L;
    int d = threadIdx.x;
    int id = input_ids[row];

    float val = word_emb[id * 128 + d] + pos_emb[t * 128 + d] + tok_type_emb0[d];
    __shared__ float smem[32];
    float mean = block_reduce_sum(val, smem) / 128.0f;
    float diff = val - mean;
    float var = block_reduce_sum(diff * diff, smem) / 128.0f;
    float inv_std = rsqrtf(var + eps);
    out[row * 128 + d] = diff * inv_std * ln_w[d] + ln_b[d];
}

__global__ void k_add_bias(float* __restrict__ x, const float* __restrict__ bias, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        x[idx] += bias[idx % cols];
    }
}

__global__ void k_fill_bias(float* __restrict__ x, const float* __restrict__ bias, int rows, int cols) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * cols;
    if (idx < total) {
        x[idx] = bias ? bias[idx % cols] : 0.0f;
    }
}

__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__global__ void k_fill_philox_noise(
    float* __restrict__ rand_ini,
    float* __restrict__ sine_noise,
    int L_high, uint64_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint32_t s0 = static_cast<uint32_t>(seed);
    uint32_t s1 = static_cast<uint32_t>(seed >> 32);
    if (idx < 9) {
        if (idx == 0) {
            rand_ini[0] = 0.0f;
        } else {
            uint32_t h = hash_u32(static_cast<uint32_t>(idx) ^ s0 ^ (s1 * 2654435761u));
            rand_ini[idx] = (static_cast<float>(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
        }
    }
    size_t total = static_cast<size_t>(L_high) * 9;
    size_t pair_idx = idx;
    if (pair_idx * 2 < total) {
        uint32_t h1 = hash_u32(static_cast<uint32_t>(pair_idx * 2 + 17) ^ s0 ^ (s1 * 1597334677u));
        uint32_t h2 = hash_u32(static_cast<uint32_t>(pair_idx * 2 + 18) ^ s1 ^ (s0 * 3812015801u));
        float u1 = fmaxf((static_cast<float>(h1 >> 8) + 0.5f) * (1.0f / 16777216.0f), 1e-7f);
        float u2 = (static_cast<float>(h2 >> 8) + 0.5f) * (1.0f / 16777216.0f);
        float r = sqrtf(-2.0f * logf(u1));
        float theta = kTwoPi * u2;
        sine_noise[pair_idx * 2] = r * cosf(theta);
        if (pair_idx * 2 + 1 < total) {
            sine_noise[pair_idx * 2 + 1] = r * sinf(theta);
        }
    }
}

__global__ void k_add_bias_gelu_new(float* __restrict__ x, const float* __restrict__ bias, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        float u = x[idx] + bias[idx % cols];
        float inner = 0.7978845608028654f * (u + 0.044715f * u * u * u);
        x[idx] = 0.5f * u * (1.0f + tanhf(inner));
    }
}

__global__ void k_add_bias_residual_ln(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ out,
    int rows, int cols, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    __shared__ float smem[32];

    const float* xr = x + static_cast<size_t>(row) * cols;
    const float* rr = residual + static_cast<size_t>(row) * cols;
    float* yr = out + static_cast<size_t>(row) * cols;

    float sum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float v = xr[c] + rr[c] + (bias ? bias[c] : 0.0f);
        yr[c] = v;
        sum += v;
    }
    float mean = block_reduce_sum(sum, smem) / static_cast<float>(cols);

    float sq = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float d = yr[c] - mean;
        sq += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(sq, smem) / static_cast<float>(cols) + eps);

    for (int c = tid; c < cols; c += blockDim.x) {
        yr[c] = (yr[c] - mean) * inv_std * ln_w[c] + ln_b[c];
    }
}

__global__ void k_layer_norm_rows(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int rows, int cols, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    __shared__ float smem[32];
    const float* xr = x + static_cast<size_t>(row) * cols;
    float* yr = out + static_cast<size_t>(row) * cols;

    float sum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) sum += xr[c];
    float mean = block_reduce_sum(sum, smem) / static_cast<float>(cols);

    float sq = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float d = xr[c] - mean;
        sq += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(sq, smem) / static_cast<float>(cols) + eps);
    for (int c = tid; c < cols; c += blockDim.x) {
        float g = gamma ? gamma[c] : 1.0f;
        float b = beta ? beta[c] : 0.0f;
        yr[c] = (xr[c] - mean) * inv_std * g + b;
    }
}

__global__ void k_qkv_split_heads(
    const float* __restrict__ in,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int B, int L, int n_heads, int head_dim) {
    int total = B * L * n_heads * head_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int D = n_heads * head_dim;
    int rem = idx;
    int d = rem % head_dim; rem /= head_dim;
    int h = rem % n_heads; rem /= n_heads;
    int l = rem % L;
    int b = rem / L;
    int in_col = h * head_dim + d;
    float v = in[(b * L + l) * D + in_col] + (bias ? bias[in_col] : 0.0f);
    out[((b * n_heads + h) * L + l) * head_dim + d] = v;
}

__global__ void k_attn_scale_mask_softmax(
    float* __restrict__ scores,
    const int32_t* __restrict__ lengths,
    int B, int n_heads, int L, float scale) {
    // 1 block per (b, h, q_pos)
    int row = blockIdx.x;
    if (row >= B * n_heads * L) return;
    int b = row / (n_heads * L);
    int valid_len = lengths ? lengths[b] : L;
    int tid = threadIdx.x;
    __shared__ float smem[32];

    float* s = scores + static_cast<size_t>(row) * L;
    float local_max = -1e30f;
    for (int k = tid; k < L; k += blockDim.x) {
        float v = (k < valid_len) ? (s[k] * scale) : -1e30f;
        s[k] = v;
        local_max = fmaxf(local_max, v);
    }
    float row_max = block_reduce_max(local_max, smem);

    float local_sum = 0.0f;
    for (int k = tid; k < L; k += blockDim.x) {
        float e = (k < valid_len) ? expf(s[k] - row_max) : 0.0f;
        s[k] = e;
        local_sum += e;
    }
    float inv_sum = 1.0f / fmaxf(block_reduce_sum(local_sum, smem), 1e-30f);
    for (int k = tid; k < L; k += blockDim.x) {
        s[k] *= inv_sum;
    }
}

__global__ void k_attn_merge_heads(
    const float* __restrict__ in,
    float* __restrict__ out,
    int B, int L, int n_heads, int head_dim) {
    int total = B * L * n_heads * head_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int D = n_heads * head_dim;
    int rem = idx;
    int d = rem % head_dim; rem /= head_dim;
    int h = rem % n_heads; rem /= n_heads;
    int l = rem % L;
    int b = rem / L;
    out[(b * L + l) * D + h * head_dim + d] = in[((b * n_heads + h) * L + l) * head_dim + d];
}

// ============================================================================
// TextEncoder & Masking
// ============================================================================

__global__ void k_embed_masked(
    const int32_t* __restrict__ input_ids,
    const int32_t* __restrict__ lengths,
    const float* __restrict__ emb_w,
    float* __restrict__ out,
    int B, int L, int C) {
    int total = B * L * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C;
    int row = idx / C;
    int l = row % L;
    int b = row / L;
    int valid_len = lengths ? lengths[b] : L;
    if (l >= valid_len) {
        out[idx] = 0.0f;
    } else {
        int id = input_ids[row];
        out[idx] = emb_w[id * C + c];
    }
}

__global__ void k_ln_leaky_mask(
    float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const int32_t* __restrict__ lengths,
    int B, int L, int C, float eps, float neg_slope) {
    int row = blockIdx.x;
    if (row >= B * L) return;
    int l = row % L;
    int b = row / L;
    int valid_len = lengths ? lengths[b] : L;
    int tid = threadIdx.x;
    float* xr = x + static_cast<size_t>(row) * C;
    if (l >= valid_len) {
        for (int c = tid; c < C; c += blockDim.x) xr[c] = 0.0f;
        return;
    }
    __shared__ float smem[32];
    float sum = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) sum += xr[c];
    float mean = block_reduce_sum(sum, smem) / static_cast<float>(C);
    float sq = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        float d = xr[c] - mean;
        sq += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(sq, smem) / static_cast<float>(C) + eps);
    for (int c = tid; c < C; c += blockDim.x) {
        float v = (xr[c] - mean) * inv_std * gamma[c] + beta[c];
        xr[c] = (v >= 0.0f) ? v : v * neg_slope;
    }
}

__global__ void k_zero_mask_btc(
    float* __restrict__ x, const int32_t* __restrict__ lengths, int B, int L, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * L * C;
    if (idx >= total) return;
    int row = idx / C;
    int l = row % L;
    int b = row / L;
    if (l >= lengths[b]) x[idx] = 0.0f;
}

// ============================================================================
// Style & AdaLayerNorm
// ============================================================================

__global__ void k_concat_style_masked(
    const float* __restrict__ x,
    const float* __restrict__ style,
    const int32_t* __restrict__ lengths,
    float* __restrict__ out,
    int B, int L, int C, int S) {
    int CS = C + S;
    int total = B * L * CS;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int col = idx % CS;
    int row = idx / CS;
    int l = row % L;
    int b = row / L;
    int valid_len = lengths ? lengths[b] : L;
    if (l >= valid_len) {
        out[idx] = 0.0f;
    } else if (col < C) {
        out[idx] = x[static_cast<size_t>(row) * C + col];
    } else {
        out[idx] = style[b * S + (col - C)];
    }
}

__global__ void k_adaln_concat_style_masked(
    const float* __restrict__ x,
    const float* __restrict__ style,
    const float* __restrict__ gb,
    const int32_t* __restrict__ lengths,
    float* __restrict__ out,
    int B, int L, int C, int S, float eps) {
    int row = blockIdx.x;
    if (row >= B * L) return;
    int l = row % L;
    int b = row / L;
    int valid_len = lengths ? lengths[b] : L;
    int tid = threadIdx.x;
    int CS = C + S;
    float* yr = out + static_cast<size_t>(row) * CS;
    if (l >= valid_len) {
        for (int c = tid; c < CS; c += blockDim.x) yr[c] = 0.0f;
        return;
    }
    const float* xr = x + static_cast<size_t>(row) * C;
    const float* gamma = gb + static_cast<size_t>(b) * (2 * C);
    const float* beta = gamma + C;
    __shared__ float smem[32];
    float sum = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) sum += xr[c];
    float mean = block_reduce_sum(sum, smem) / static_cast<float>(C);
    float sq = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        float d = xr[c] - mean;
        sq += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(sq, smem) / static_cast<float>(C) + eps);
    for (int c = tid; c < C; c += blockDim.x) {
        float normed = (xr[c] - mean) * inv_std;
        yr[c] = (1.0f + gamma[c]) * normed + beta[c];
    }
    const float* sb = style + static_cast<size_t>(b) * S;
    for (int s = tid; s < S; s += blockDim.x) {
        yr[C + s] = sb[s];
    }
}

// ============================================================================
// BiLSTM fused gate step
// ============================================================================

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void k_lstm_gate_step(
    const float* __restrict__ proj_x,
    const float* __restrict__ proj_h,
    const float* __restrict__ bias,
    const float* __restrict__ c_prev,
    float* __restrict__ c_next,
    float* __restrict__ h_next,
    float* __restrict__ y_out,
    const int32_t* __restrict__ lengths,
    int B, int L, int H, int step, bool reverse) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    int h_i = idx % H;
    int b = idx / H;
    int valid_len = lengths ? lengths[b] : L;
    if (step >= valid_len) {
        c_next[idx] = 0.0f;
        h_next[idx] = 0.0f;
        return;
    }
    int t_cur = reverse ? (valid_len - 1 - step) : step;
    int H4 = 4 * H;
    const float* px = proj_x + static_cast<size_t>(b * L + t_cur) * H4;
    const float* ph = proj_h ? (proj_h + static_cast<size_t>(b) * H4) : nullptr;

    float gi = px[h_i] + bias[h_i] + (ph ? ph[h_i] : 0.0f);
    float gf = px[H + h_i] + bias[H + h_i] + (ph ? ph[H + h_i] : 0.0f);
    float gg = px[2 * H + h_i] + bias[2 * H + h_i] + (ph ? ph[2 * H + h_i] : 0.0f);
    float go = px[3 * H + h_i] + bias[3 * H + h_i] + (ph ? ph[3 * H + h_i] : 0.0f);

    float i_gate = sigmoidf_fast(gi);
    float f_gate = sigmoidf_fast(gf);
    float g_gate = tanhf(gg);
    float o_gate = sigmoidf_fast(go);

    float cp = c_prev ? c_prev[idx] : 0.0f;
    float cn = f_gate * cp + i_gate * g_gate;
    float hn = o_gate * tanhf(cn);

    c_next[idx] = cn;
    h_next[idx] = hn;
    y_out[static_cast<size_t>(b * L + t_cur) * (2 * H) + (reverse ? H : 0) + h_i] = hn;
}

// ============================================================================
// Duration sum & alignment gather
// ============================================================================

__global__ void k_duration_sum(
    const float* __restrict__ logits,
    const int32_t* __restrict__ lengths,
    float* __restrict__ dur_sum,
    int B, int L, int max_dur, float speed) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= B * L) return;
    int l = row % L;
    int b = row / L;
    int valid_len = lengths ? lengths[b] : L;
    if (l >= valid_len) {
        dur_sum[row] = 0.0f;
        return;
    }
    const float* lr = logits + static_cast<size_t>(row) * max_dur;
    float s = 0.0f;
    for (int k = 0; k < max_dur; ++k) {
        s += sigmoidf_fast(lr[k]);
    }
    dur_sum[row] = s / speed;
}

__global__ void k_align_gather(
    const float* __restrict__ src,
    const int32_t* __restrict__ indices,
    float* __restrict__ dst,
    int T_frames, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T_frames * C;
    if (idx >= total) return;
    int c = idx % C;
    int t = idx / C;
    int src_row = indices[t];
    dst[idx] = src[static_cast<size_t>(src_row) * C + c];
}

// ============================================================================
// AdaIN1d (fused FP64-moment stats + optional LeakyReLU(0.2) or Snake1d)
// ============================================================================

__global__ void k_adain1d_stats(
    const float* __restrict__ x,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_sq,
    int T, int C, int grid_t) {
    // 2D grid: blockIdx.x covers C in chunks of 64, blockIdx.y covers T stripes
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int gt = blockIdx.y;
    if (c >= C) return;

    int t_per = (T + grid_t - 1) / grid_t;
    int t0 = gt * t_per;
    int t1 = min(T, t0 + t_per);

    float s1 = 0.0f;
    float s2 = 0.0f;
    for (int t = t0; t < t1; ++t) {
        float v = x[static_cast<size_t>(t) * C + c];
        s1 += v;
        s2 += v * v;
    }
    partial_sum[gt * C + c] = s1;
    partial_sq[gt * C + c] = s2;
}

__global__ void k_adain1d_reduce_params(
    const float* __restrict__ partial_sum,
    const float* __restrict__ partial_sq,
    const float* __restrict__ gb,
    float* __restrict__ scale_out,
    float* __restrict__ shift_out,
    int T, int C, int grid_t, float eps) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    double s1 = 0.0, s2 = 0.0;
    for (int gt = 0; gt < grid_t; ++gt) {
        s1 += static_cast<double>(partial_sum[gt * C + c]);
        s2 += static_cast<double>(partial_sq[gt * C + c]);
    }
    double inv_t = 1.0 / static_cast<double>(T);
    double mean = s1 * inv_t;
    double var = s2 * inv_t - mean * mean;
    if (var < 0.0) var = 0.0;
    double inv_std = 1.0 / sqrt(var + static_cast<double>(eps));
    double sc = (1.0 + static_cast<double>(gb[c])) * inv_std;
    double sh = static_cast<double>(gb[C + c]) - mean * sc;
    scale_out[c] = static_cast<float>(sc);
    shift_out[c] = static_cast<float>(sh);
}

__global__ void k_adain1d_apply_act(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    const float* __restrict__ shift,
    const float* __restrict__ snake_a,
    float* __restrict__ out,
    int T, int C, int act_mode) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    float u = x[idx] * scale[c] + shift[c];
    if (act_mode == 1) {
        u = (u >= 0.0f) ? u : 0.2f * u;
    } else if (act_mode == 2) {
        float a = snake_a[c];
        float s = sinf(a * u);
        u = u + (s * s) / a;
    }
    out[idx] = u;
}

// ============================================================================
// Depthwise ConvTranspose1d (k=3, s=2, p=1, op=1), Upsample2x, Elementwise
// ============================================================================

__global__ void k_depthwise_convt1d_2x_k3(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int T, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    int t = static_cast<int>(idx / C);

    float xt = x[idx];
    float xt1 = (t + 1 < T) ? x[idx + C] : 0.0f;
    float w0 = w[c * 3 + 0];
    float w1 = w[c * 3 + 1];
    float w2 = w[c * 3 + 2];
    float bv = b ? b[c] : 0.0f;

    out[static_cast<size_t>(2 * t) * C + c] = w1 * xt + bv;
    out[static_cast<size_t>(2 * t + 1) * C + c] = w2 * xt + w0 * xt1 + bv;
}

__global__ void k_upsample_nearest_2x(
    const float* __restrict__ x, float* __restrict__ out, int T, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(2 * T) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    int t2 = static_cast<int>(idx / C);
    out[idx] = x[static_cast<size_t>(t2 >> 1) * C + c];
}

__global__ void k_add_rsqrt2(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = (a[idx] + b[idx]) * kRsqrt2;
}

__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) dst[idx] += src[idx];
}

__global__ void k_scale_inplace(float* __restrict__ dst, float s, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) dst[idx] *= s;
}

__global__ void k_leaky_relu_inplace(float* __restrict__ x, int N, float neg_slope) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float v = x[idx];
        if (v < 0.0f) x[idx] = v * neg_slope;
    }
}

__global__ void k_concat_channels_3(
    const float* __restrict__ a, int Ca,
    const float* __restrict__ b, int Cb,
    const float* __restrict__ c, int Cc,
    float* __restrict__ out, int T) {
    int Ctot = Ca + Cb + Cc;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(T) * Ctot) return;
    int col = static_cast<int>(idx % Ctot);
    int t = static_cast<int>(idx / Ctot);
    if (col < Ca) out[idx] = a[static_cast<size_t>(t) * Ca + col];
    else if (col < Ca + Cb) out[idx] = b[static_cast<size_t>(t) * Cb + (col - Ca)];
    else out[idx] = c[static_cast<size_t>(t) * Cc + (col - Ca - Cb)];
}

__global__ void k_concat_channels_4(
    const float* __restrict__ a, int Ca,
    const float* __restrict__ b, int Cb,
    const float* __restrict__ c, int Cc,
    const float* __restrict__ d, int Cd,
    float* __restrict__ out, int T) {
    int Ctot = Ca + Cb + Cc + Cd;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(T) * Ctot) return;
    int col = static_cast<int>(idx % Ctot);
    int t = static_cast<int>(idx / Ctot);
    if (col < Ca) out[idx] = a[static_cast<size_t>(t) * Ca + col];
    else if (col < Ca + Cb) out[idx] = b[static_cast<size_t>(t) * Cb + (col - Ca)];
    else if (col < Ca + Cb + Cc) out[idx] = c[static_cast<size_t>(t) * Cc + (col - Ca - Cb)];
    else out[idx] = d[static_cast<size_t>(t) * Cd + (col - Ca - Cb - Cc)];
}

__global__ void k_reflect_pad_left1(
    const float* __restrict__ x, float* __restrict__ out, int T, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T + 1) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    int t = static_cast<int>(idx / C);
    int src_t = (t == 0) ? min(1, T - 1) : (t - 1);
    out[idx] = x[static_cast<size_t>(src_t) * C + c];
}

// ============================================================================
// SineGen + m_source + STFT(20, 5) + iSTFT(20, 5)
// ============================================================================

__global__ void k_sinegen_rad_low(
    const float* __restrict__ f0_curve,
    const float* __restrict__ rand_ini,
    float* __restrict__ rad_low,
    int L_low, int upsample_scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L_low * 9) return;
    int k = idx % 9;
    int j = idx / 9;
    int L_high = L_low * upsample_scale;
    float src = (static_cast<float>(j) + 0.5f) * static_cast<float>(upsample_scale) - 0.5f;
    src = fmaxf(0.0f, fminf(static_cast<float>(L_high - 1), src));
    int i0 = static_cast<int>(floorf(src));
    int i1 = min(i0 + 1, L_high - 1);
    float frac = src - static_cast<float>(i0);

    auto rad_at = [&](int t) -> float {
        float f0 = f0_curve[t / upsample_scale];
        float v = (f0 * static_cast<float>(k + 1)) / 24000.0f;
        float r = v - floorf(v);
        if (t == 0) r += rand_ini[k];
        return r;
    };
    rad_low[idx] = rad_at(i0) * (1.0f - frac) + rad_at(i1) * frac;
}

__global__ void k_sinegen_cumsum(
    const float* __restrict__ rad_low,
    float* __restrict__ phase_low,
    int L_low) {
    // 9 threads, 1 per harmonic k (FP64 cumsum avoids drift on long chunks)
    int k = threadIdx.x;
    if (k >= 9) return;
    double acc = 0.0;
    for (int j = 0; j < L_low; ++j) {
        acc += static_cast<double>(rad_low[j * 9 + k]);
        phase_low[j * 9 + k] = static_cast<float>(acc * static_cast<double>(kTwoPi));
    }
}

__global__ void k_sinegen_msource_high(
    const float* __restrict__ f0_curve,
    const float* __restrict__ phase_low,
    const float* __restrict__ sine_noise,
    const float* __restrict__ l_linear_w,
    const float* __restrict__ l_linear_b,
    float* __restrict__ har_source,
    int L_low, int upsample_scale) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int L_high = L_low * upsample_scale;
    if (t >= L_high) return;

    float f0 = f0_curve[t / upsample_scale];
    float uv = (f0 > 10.0f) ? 1.0f : 0.0f;
    float noise_amp = uv * 0.003f + (1.0f - uv) * (0.1f / 3.0f);

    float src = (static_cast<float>(t) + 0.5f) / static_cast<float>(upsample_scale) - 0.5f;
    src = fmaxf(0.0f, fminf(static_cast<float>(L_low - 1), src));
    int i0 = static_cast<int>(floorf(src));
    int i1 = min(i0 + 1, L_low - 1);
    float frac = src - static_cast<float>(i0);

    float acc = l_linear_b[0];
    const float* sn = sine_noise + static_cast<size_t>(t) * 9;
    for (int k = 0; k < 9; ++k) {
        float p0 = phase_low[i0 * 9 + k] * static_cast<float>(upsample_scale);
        float p1 = phase_low[i1 * 9 + k] * static_cast<float>(upsample_scale);
        float ph = p0 * (1.0f - frac) + p1 * frac;
        float s = sinf(ph) * 0.1f;
        float sw = s * uv + noise_amp * sn[k];
        acc += sw * l_linear_w[k];
    }
    har_source[t] = tanhf(acc);
}

__global__ void k_stft20_hop5(
    const float* __restrict__ har_source,
    float* __restrict__ har_out,
    int L_high, int T_har) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= T_har) return;
    constexpr int N = 20;
    constexpr int HOP = 5;
    constexpr int PAD = 10;

    float xw[N];
    int base = m * HOP - PAD;
    for (int n = 0; n < N; ++n) {
        int idx = base + n;
        if (idx < 0) idx = -idx;
        else if (idx >= L_high) idx = 2 * L_high - 2 - idx;
        if (idx < 0) idx = 0;
        if (idx >= L_high) idx = L_high - 1;
        float hann = 0.5f - 0.5f * cosf(kTwoPi * static_cast<float>(n) / static_cast<float>(N));
        xw[n] = har_source[idx] * hann;
    }

    float* out = har_out + static_cast<size_t>(m) * 22;
    for (int k = 0; k < 11; ++k) {
        float re = 0.0f;
        float im = 0.0f;
        if (k == 0) {
            for (int n = 0; n < N; ++n) re += xw[n];
        } else if (k == 10) {
            for (int n = 0; n < N; ++n) re += (n & 1) ? -xw[n] : xw[n];
        } else {
            for (int n = 0; n < N; ++n) {
                float ang = -kTwoPi * static_cast<float>(k * n) / static_cast<float>(N);
                re += xw[n] * cosf(ang);
                im += xw[n] * sinf(ang);
            }
        }
        out[k] = hypotf(re, im);
        out[11 + k] = atan2f(im, re);
    }
}

__global__ void k_istft20_hop5(
    const float* __restrict__ conv_post,
    float* __restrict__ audio_out,
    int T_har) {
    int L_audio = (T_har - 1) * 5;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L_audio) return;
    constexpr int N = 20;
    constexpr int HOP = 5;
    constexpr int PAD = 10;
    int tp = t + PAD;

    // Frames m such that 0 <= tp - 5*m < 20 -> (tp - 19)/5 <= m <= tp/5
    int m_min = max(0, (tp - (N - 1) + HOP - 1) / HOP);
    int m_max = min(T_har - 1, tp / HOP);

    float y_acc = 0.0f;
    float w_acc = 0.0f;
    for (int m = m_min; m <= m_max; ++m) {
        int n = tp - m * HOP;
        const float* cp = conv_post + static_cast<size_t>(m) * 22;
        float mag0 = expf(cp[0]);
        float ph0 = sinf(cp[11]);
        // PyTorch: X[0] = mag0 * exp(j*ph0), real part is mag0 * cos(ph0)
        float acc = mag0 * cosf(ph0);

        float mag10 = expf(cp[10]);
        float ph10 = sinf(cp[21]);
        float x10 = mag10 * cosf(ph10);
        acc += (n & 1) ? -x10 : x10;

        for (int k = 1; k < 10; ++k) {
            float r = expf(cp[k]);
            float ph = sinf(cp[11 + k]);
            float ang = kTwoPi * static_cast<float>(k * n) / static_cast<float>(N);
            // Re(r * exp(j*ph) * exp(j*ang)) = r * cos(ph + ang)
            acc += 2.0f * r * cosf(ph + ang);
        }
        float hann = 0.5f - 0.5f * cosf(kTwoPi * static_cast<float>(n) / static_cast<float>(N));
        y_acc += (acc * (1.0f / static_cast<float>(N))) * hann;
        w_acc += hann * hann;
    }
    audio_out[t] = (w_acc > 1e-11f) ? (y_acc / w_acc) : 0.0f;
}

// ============================================================================
// ConvTranspose1d col2im from GEMM output [T_in, K * Cout] -> [T_out, Cout]
// ============================================================================

__global__ void k_convt1d_col2im_tc(
    const float* __restrict__ gemm_out,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int T_in, int T_out, int K, int stride, int pad, int Cout) {
    // 1 thread per (t_out, c_out) — ZERO atomics!
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T_out) * Cout;
    if (idx >= total) return;
    int c = static_cast<int>(idx % Cout);
    int t_out = static_cast<int>(idx / Cout);

    int tp = t_out + pad;
    // t_in * stride + k = tp, with 0 <= k < K and 0 <= t_in < T_in
    int k_start = tp % stride;
    float acc = bias ? bias[c] : 0.0f;
    for (int k = k_start; k < K; k += stride) {
        int t_in = (tp - k) / stride;
        if (t_in >= 0 && t_in < T_in) {
            acc += gemm_out[(static_cast<size_t>(t_in) * K + k) * Cout + c];
        }
    }
    out[idx] = acc;
}

}  // namespace

// ============================================================================
// Host launch wrappers
// ============================================================================

void launch_albert_embed_ln(
    const int32_t* input_ids, const float* word_emb, const float* pos_emb,
    const float* tok_type_emb0, const float* ln_w, const float* ln_b,
    float* out, int B, int L, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(k_albert_embed_ln, dim3(B * L), dim3(128), 0, stream,
                       input_ids, word_emb, pos_emb, tok_type_emb0, ln_w, ln_b, out, B, L, eps);
}

void launch_add_bias(float* x, const float* bias, int rows, int cols, hipStream_t stream) {
    int total = rows * cols;
    hipLaunchKernelGGL(k_add_bias, dim3((total + 255) / 256), dim3(256), 0, stream, x, bias, rows, cols);
}

void launch_fill_bias(float* x, const float* bias, int rows, int cols, hipStream_t stream) {
    size_t total = static_cast<size_t>(rows) * cols;
    hipLaunchKernelGGL(k_fill_bias, dim3((total + 255) / 256), dim3(256), 0, stream, x, bias, rows, cols);
}

void launch_fill_philox_noise(float* rand_ini, float* sine_noise, int L_high, uint64_t seed, hipStream_t stream) {
    size_t pairs = (static_cast<size_t>(L_high) * 9 + 1) / 2;
    size_t threads = pairs > 9 ? pairs : 9;
    hipLaunchKernelGGL(k_fill_philox_noise, dim3((threads + 255) / 256), dim3(256), 0, stream,
                       rand_ini, sine_noise, L_high, seed);
}

void launch_add_bias_gelu_new(float* x, const float* bias, int rows, int cols, hipStream_t stream) {
    int total = rows * cols;
    hipLaunchKernelGGL(k_add_bias_gelu_new, dim3((total + 255) / 256), dim3(256), 0, stream, x, bias, rows, cols);
}

void launch_add_bias_residual_ln(
    const float* x, const float* residual, const float* bias,
    const float* ln_w, const float* ln_b,
    float* out, int rows, int cols, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(k_add_bias_residual_ln, dim3(rows), dim3(256), 0, stream,
                       x, residual, bias, ln_w, ln_b, out, rows, cols, eps);
}

void launch_layer_norm_rows(
    const float* x, const float* gamma, const float* beta,
    float* out, int rows, int cols, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(k_layer_norm_rows, dim3(rows), dim3(256), 0, stream,
                       x, gamma, beta, out, rows, cols, eps);
}

void launch_qkv_split_heads(
    const float* in, const float* bias, float* out,
    int B, int L, int n_heads, int head_dim, hipStream_t stream) {
    int total = B * L * n_heads * head_dim;
    hipLaunchKernelGGL(k_qkv_split_heads, dim3((total + 255) / 256), dim3(256), 0, stream,
                       in, bias, out, B, L, n_heads, head_dim);
}

void launch_attn_scale_mask_softmax(
    float* scores, const int32_t* lengths, int B, int n_heads, int L, float scale, hipStream_t stream) {
    hipLaunchKernelGGL(k_attn_scale_mask_softmax, dim3(B * n_heads * L), dim3(256), 0, stream,
                       scores, lengths, B, n_heads, L, scale);
}

void launch_attn_merge_heads(
    const float* in, float* out, int B, int L, int n_heads, int head_dim, hipStream_t stream) {
    int total = B * L * n_heads * head_dim;
    hipLaunchKernelGGL(k_attn_merge_heads, dim3((total + 255) / 256), dim3(256), 0, stream,
                       in, out, B, L, n_heads, head_dim);
}

void launch_embed_masked(
    const int32_t* input_ids, const int32_t* lengths,
    const float* emb_w, float* out, int B, int L, int C, hipStream_t stream) {
    int total = B * L * C;
    hipLaunchKernelGGL(k_embed_masked, dim3((total + 255) / 256), dim3(256), 0, stream,
                       input_ids, lengths, emb_w, out, B, L, C);
}

void launch_ln_leaky_mask(
    float* x, const float* gamma, const float* beta,
    const int32_t* lengths, int B, int L, int C,
    float eps, float neg_slope, hipStream_t stream) {
    hipLaunchKernelGGL(k_ln_leaky_mask, dim3(B * L), dim3(256), 0, stream,
                       x, gamma, beta, lengths, B, L, C, eps, neg_slope);
}

void launch_zero_mask_btc(
    float* x, const int32_t* lengths, int B, int L, int C, hipStream_t stream) {
    int total = B * L * C;
    hipLaunchKernelGGL(k_zero_mask_btc, dim3((total + 255) / 256), dim3(256), 0, stream,
                       x, lengths, B, L, C);
}

void launch_concat_style_masked(
    const float* x, const float* style, const int32_t* lengths,
    float* out, int B, int L, int C, int S, hipStream_t stream) {
    int total = B * L * (C + S);
    hipLaunchKernelGGL(k_concat_style_masked, dim3((total + 255) / 256), dim3(256), 0, stream,
                       x, style, lengths, out, B, L, C, S);
}

void launch_adaln_concat_style_masked(
    const float* x, const float* style, const float* gb, const int32_t* lengths,
    float* out, int B, int L, int C, int S, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(k_adaln_concat_style_masked, dim3(B * L), dim3(256), 0, stream,
                       x, style, gb, lengths, out, B, L, C, S, eps);
}

void launch_lstm_gate_step(
    const float* proj_x, const float* proj_h, const float* bias,
    const float* c_prev, float* c_next, float* h_next, float* y_out,
    const int32_t* lengths, int B, int L, int H, int t, bool reverse, hipStream_t stream) {
    int total = B * H;
    hipLaunchKernelGGL(k_lstm_gate_step, dim3((total + 255) / 256), dim3(256), 0, stream,
                       proj_x, proj_h, bias, c_prev, c_next, h_next, y_out, lengths, B, L, H, t, reverse);
}

void launch_duration_sum(
    const float* logits, const int32_t* lengths, float* dur_sum,
    int B, int L, int max_dur, float speed, hipStream_t stream) {
    int total = B * L;
    hipLaunchKernelGGL(k_duration_sum, dim3((total + 255) / 256), dim3(256), 0, stream,
                       logits, lengths, dur_sum, B, L, max_dur, speed);
}

void launch_align_gather(
    const float* src, const int32_t* indices, float* dst,
    int T_frames, int C, hipStream_t stream) {
    int total = T_frames * C;
    hipLaunchKernelGGL(k_align_gather, dim3((total + 255) / 256), dim3(256), 0, stream,
                       src, indices, dst, T_frames, C);
}

void launch_adain1d_stats(
    const float* x, float* partial_sum, float* partial_sq,
    int T, int C, int grid_t, hipStream_t stream) {
    dim3 grid((C + 63) / 64, grid_t);
    hipLaunchKernelGGL(k_adain1d_stats, grid, dim3(64), 0, stream,
                       x, partial_sum, partial_sq, T, C, grid_t);
}

void launch_adain1d_finalize_apply(
    const float* x, const float* partial_sum, const float* partial_sq,
    const float* gb, const float* snake_a, float* out,
    int T, int C, int grid_t, float eps, int act_mode, hipStream_t stream) {
    // Reuse partial_sum[0..C-1] and partial_sq[0..C-1] as scale/shift output?
    // Wait: keep it safe by reading partial_sum/partial_sq into scale/shift placed right after grid_t*C!
    float* scale_buf = const_cast<float*>(partial_sum) + static_cast<size_t>(grid_t) * C;
    float* shift_buf = const_cast<float*>(partial_sq) + static_cast<size_t>(grid_t) * C;
    hipLaunchKernelGGL(k_adain1d_reduce_params, dim3((C + 63) / 64), dim3(64), 0, stream,
                       partial_sum, partial_sq, gb, scale_buf, shift_buf, T, C, grid_t, eps);
    size_t total = static_cast<size_t>(T) * C;
    hipLaunchKernelGGL(k_adain1d_apply_act, dim3((total + 255) / 256), dim3(256), 0, stream,
                       x, scale_buf, shift_buf, snake_a, out, T, C, act_mode);
}

void launch_depthwise_convt1d_2x_k3(
    const float* x, const float* w, const float* b, float* out,
    int T, int C, hipStream_t stream) {
    size_t total = static_cast<size_t>(T) * C;
    hipLaunchKernelGGL(k_depthwise_convt1d_2x_k3, dim3((total + 255) / 256), dim3(256), 0, stream,
                       x, w, b, out, T, C);
}

void launch_upsample_nearest_2x(const float* x, float* out, int T, int C, hipStream_t stream) {
    size_t total = static_cast<size_t>(2 * T) * C;
    hipLaunchKernelGGL(k_upsample_nearest_2x, dim3((total + 255) / 256), dim3(256), 0, stream, x, out, T, C);
}

void launch_add_rsqrt2(const float* a, const float* b, float* out, int N, hipStream_t stream) {
    hipLaunchKernelGGL(k_add_rsqrt2, dim3((N + 255) / 256), dim3(256), 0, stream, a, b, out, N);
}

void launch_add_inplace(float* dst, const float* src, int N, hipStream_t stream) {
    hipLaunchKernelGGL(k_add_inplace, dim3((N + 255) / 256), dim3(256), 0, stream, dst, src, N);
}

void launch_scale_inplace(float* dst, float s, int N, hipStream_t stream) {
    hipLaunchKernelGGL(k_scale_inplace, dim3((N + 255) / 256), dim3(256), 0, stream, dst, s, N);
}

void launch_leaky_relu_inplace(float* x, int N, float neg_slope, hipStream_t stream) {
    hipLaunchKernelGGL(k_leaky_relu_inplace, dim3((N + 255) / 256), dim3(256), 0, stream, x, N, neg_slope);
}

void launch_concat_channels_3(
    const float* a, int Ca, const float* b, int Cb, const float* c, int Cc,
    float* out, int T, hipStream_t stream) {
    size_t total = static_cast<size_t>(T) * (Ca + Cb + Cc);
    hipLaunchKernelGGL(k_concat_channels_3, dim3((total + 255) / 256), dim3(256), 0, stream,
                       a, Ca, b, Cb, c, Cc, out, T);
}

void launch_concat_channels_4(
    const float* a, int Ca, const float* b, int Cb, const float* c, int Cc, const float* d, int Cd,
    float* out, int T, hipStream_t stream) {
    size_t total = static_cast<size_t>(T) * (Ca + Cb + Cc + Cd);
    hipLaunchKernelGGL(k_concat_channels_4, dim3((total + 255) / 256), dim3(256), 0, stream,
                       a, Ca, b, Cb, c, Cc, d, Cd, out, T);
}

void launch_reflect_pad_left1(const float* x, float* out, int T, int C, hipStream_t stream) {
    size_t total = static_cast<size_t>(T + 1) * C;
    hipLaunchKernelGGL(k_reflect_pad_left1, dim3((total + 255) / 256), dim3(256), 0, stream, x, out, T, C);
}

void launch_sinegen_msource(
    const float* f0_curve, const float* rand_ini, const float* sine_noise,
    const float* l_linear_w, const float* l_linear_b,
    float* rad_low, float* phase_low, float* har_source,
    int L_low, int upsample_scale, hipStream_t stream) {
    int n_low = L_low * 9;
    hipLaunchKernelGGL(k_sinegen_rad_low, dim3((n_low + 255) / 256), dim3(256), 0, stream,
                       f0_curve, rand_ini, rad_low, L_low, upsample_scale);
    hipLaunchKernelGGL(k_sinegen_cumsum, dim3(1), dim3(32), 0, stream,
                       rad_low, phase_low, L_low);
    int L_high = L_low * upsample_scale;
    hipLaunchKernelGGL(k_sinegen_msource_high, dim3((L_high + 255) / 256), dim3(256), 0, stream,
                       f0_curve, phase_low, sine_noise, l_linear_w, l_linear_b, har_source, L_low, upsample_scale);
}

void launch_stft20_hop5(const float* har_source, float* har_out, int L_high, int T_har, hipStream_t stream) {
    hipLaunchKernelGGL(k_stft20_hop5, dim3((T_har + 255) / 256), dim3(256), 0, stream,
                       har_source, har_out, L_high, T_har);
}

void launch_istft20_hop5(const float* conv_post, float* audio_out, int T_har, hipStream_t stream) {
    int L_audio = (T_har - 1) * 5;
    hipLaunchKernelGGL(k_istft20_hop5, dim3((L_audio + 255) / 256), dim3(256), 0, stream,
                       conv_post, audio_out, T_har);
}

void launch_convt1d_col2im_tc(
    const float* gemm_out, const float* bias, float* out,
    int T_in, int T_out, int K, int stride, int pad, int Cout, hipStream_t stream) {
    size_t total = static_cast<size_t>(T_out) * Cout;
    hipLaunchKernelGGL(k_convt1d_col2im_tc, dim3((total + 255) / 256), dim3(256), 0, stream,
                       gemm_out, bias, out, T_in, T_out, K, stride, pad, Cout);
}

// ============================================================================
// Optimized FP16 WMMA Conv1d, Fused AdaIN+Snake+FP16, and FP16 Helpers
// ============================================================================

using half16_vec = _Float16 __attribute__((ext_vector_type(16)));
using float8_vec = float __attribute__((ext_vector_type(8)));

template <bool OUT_F16, bool ADD_RES_F16, bool EMIT_STATS>
__global__ __launch_bounds__(256)
void k_conv1d_wmma_64x128_bk64(
    const _Float16* __restrict__ X,
    const _Float16* __restrict__ W,
    const float* __restrict__ bias,
    void* __restrict__ Y_void,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_sq,
    int T, int Cin, int Cout, int K, int dil, int pad) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int WM = 2;
    constexpr int WN = 4;
    constexpr int TM = BM / (WM * 16);  // 2
    constexpr int TN = BN / (WN * 16);  // 2
    constexpr int NTHREADS = WM * WN * 32;  // 256
    constexpr int SA_STRIDE = BK + 8;  // 72 halves (144 bytes)
    constexpr int SB_STRIDE = BK + 8;

    __align__(16) __shared__ _Float16 sA[BM * SA_STRIDE];
    __align__(16) __shared__ _Float16 sB[BN * SB_STRIDE];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm_id = wid / WN;
    const int wn_id = wid % WN;

    const int t_block = blockIdx.x * BM;
    const int c_block = blockIdx.y * BN;

    float8_vec acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int VEC = 8;
    constexpr int A_VECS = (BM * BK) / VEC;  // 512 -> 2 loads/thread
    constexpr int B_VECS = (BN * BK) / VEC;  // 1024 -> 4 loads/thread
    constexpr int K_VECS = BK / VEC;         // 8
    const int l15 = lane & 15;

    for (int k = 0; k < K; ++k) {
        const int t_base = t_block + k * dil - pad;
        const _Float16* Wk = W + static_cast<size_t>(k) * Cout * Cin;
        const bool all_in_bounds = (t_base >= 0) && (t_base + BM <= T);

        for (int ic0 = 0; ic0 < Cin; ic0 += BK) {
            if (all_in_bounds) {
                #pragma unroll
                for (int v = tid; v < A_VECS; v += NTHREADS) {
                    int m = v / K_VECS;
                    int cv = (v % K_VECS) * VEC;
                    *reinterpret_cast<uint4*>(sA + m * SA_STRIDE + cv) =
                        *reinterpret_cast<const uint4*>(X + static_cast<size_t>(t_base + m) * Cin + ic0 + cv);
                }
            } else {
                #pragma unroll
                for (int v = tid; v < A_VECS; v += NTHREADS) {
                    int m = v / K_VECS;
                    int cv = (v % K_VECS) * VEC;
                    int ti = t_base + m;
                    uint4 val = {0, 0, 0, 0};
                    if (static_cast<unsigned>(ti) < static_cast<unsigned>(T)) {
                        val = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(ti) * Cin + ic0 + cv);
                    }
                    *reinterpret_cast<uint4*>(sA + m * SA_STRIDE + cv) = val;
                }
            }
            #pragma unroll
            for (int v = tid; v < B_VECS; v += NTHREADS) {
                int n = v / K_VECS;
                int cv = (v % K_VECS) * VEC;
                int co = c_block + n;
                uint4 val = {0, 0, 0, 0};
                if (co < Cout) {
                    val = *reinterpret_cast<const uint4*>(Wk + static_cast<size_t>(co) * Cin + ic0 + cv);
                }
                *reinterpret_cast<uint4*>(sB + n * SB_STRIDE + cv) = val;
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                half16_vec va[TM];
                half16_vec vb[TN];
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    int m = (wm_id * TM + i) * 16 + l15;
                    const uint4* p = reinterpret_cast<const uint4*>(sA + m * SA_STRIDE + kk);
                    union { uint4 u[2]; half16_vec h; } cvt;
                    cvt.u[0] = p[0];
                    cvt.u[1] = p[1];
                    va[i] = cvt.h;
                }
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    int n = (wn_id * TN + j) * 16 + l15;
                    const uint4* p = reinterpret_cast<const uint4*>(sB + n * SB_STRIDE + kk);
                    union { uint4 u[2]; half16_vec h; } cvt;
                    cvt.u[0] = p[0];
                    cvt.u[1] = p[1];
                    vb[j] = cvt.h;
                }
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va[i], vb[j], acc[i][j]);
                    }
                }
            }
            __syncthreads();
        }
    }

    float s1_arr[TN];
    float s2_arr[TN];
    const int row_off = lane >> 4;
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        int co_local = (wn_id * TN + j) * 16 + l15;
        int co = c_block + co_local;
        float bval = (bias && co < Cout) ? bias[co] : 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        if (co < Cout) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                int t_base_tile = t_block + (wm_id * TM + i) * 16 + row_off;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int ti = t_base_tile + r * 2;
                    if (ti < T) {
                        float val = acc[i][j][r] + bval;
                        if constexpr (OUT_F16) {
                            _Float16* yp = reinterpret_cast<_Float16*>(Y_void) + static_cast<size_t>(ti) * Cout + co;
                            if constexpr (ADD_RES_F16) {
                                val += static_cast<float>(*yp);
                            }
                            _Float16 hv = static_cast<_Float16>(val);
                            *yp = hv;
                            if constexpr (EMIT_STATS) {
                                float fv = static_cast<float>(hv);
                                s1 += fv;
                                s2 += fv * fv;
                            }
                        } else {
                            reinterpret_cast<float*>(Y_void)[static_cast<size_t>(ti) * Cout + co] = val;
                        }
                    }
                }
            }
        }
        if constexpr (EMIT_STATS) {
            s1 += __shfl_xor(s1, 16);
            s2 += __shfl_xor(s2, 16);
            s1_arr[j] = s1;
            s2_arr[j] = s2;
        }
    }

    if constexpr (EMIT_STATS) {
        __syncthreads();
        float* sStats = reinterpret_cast<float*>(sA);
        if (lane < 16) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int co_local = (wn_id * TN + j) * 16 + l15;
                sStats[(wm_id * 2 + 0) * 128 + co_local] = s1_arr[j];
                sStats[(wm_id * 2 + 1) * 128 + co_local] = s2_arr[j];
            }
        }
        __syncthreads();
        if (tid < 128 && c_block + tid < Cout) {
            size_t out_idx = static_cast<size_t>(blockIdx.x) * Cout + (c_block + tid);
            partial_sum[out_idx] = sStats[0 * 128 + tid] + sStats[2 * 128 + tid];
            partial_sq[out_idx] = sStats[1 * 128 + tid] + sStats[3 * 128 + tid];
        }
    }
}

__global__ void k_style_fc_bias(
    const float* __restrict__ W,
    const float* __restrict__ style,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int out_dim, int in_dim) {
    // 8 warps (256 threads) per block, 1 warp per output element
    __shared__ float s_style[256];
    for (int i = threadIdx.x; i < in_dim; i += blockDim.x) {
        s_style[i] = style[i];
    }
    __syncthreads();
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int o = blockIdx.x * 8 + wid;
    if (o >= out_dim) return;
    const float* wrow = W + static_cast<size_t>(o) * in_dim;
    float sum = 0.0f;
    for (int k = lane; k < in_dim; k += 32) {
        sum += wrow[k] * s_style[k];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        out[o] = sum + (bias ? bias[o] : 0.0f);
    }
}

__global__ void k_adain1d_stats_f16(
    const _Float16* __restrict__ x,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_sq,
    int T, int C, int grid_t) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int gt = blockIdx.y;
    if (c >= C) return;
    int t_per = (T + grid_t - 1) / grid_t;
    int t0 = gt * t_per;
    int t1 = min(T, t0 + t_per);
    float s1 = 0.0f;
    float s2 = 0.0f;
    for (int t = t0; t < t1; ++t) {
        float v = static_cast<float>(x[static_cast<size_t>(t) * C + c]);
        s1 += v;
        s2 += v * v;
    }
    partial_sum[static_cast<size_t>(gt) * C + c] = s1;
    partial_sq[static_cast<size_t>(gt) * C + c] = s2;
}

__global__ void k_adain1d_reduce_params_warp(
    const float* __restrict__ partial_sum,
    const float* __restrict__ partial_sq,
    const float* __restrict__ gb,
    float* __restrict__ scale_out,
    float* __restrict__ shift_out,
    int T, int C, int grid_t, float eps) {
    // 1 warp (32 threads) per channel c = blockIdx.x
    int c = blockIdx.x;
    if (c >= C) return;
    int lane = threadIdx.x;
    double s1 = 0.0;
    double s2 = 0.0;
    for (int gt = lane; gt < grid_t; gt += 32) {
        s1 += static_cast<double>(partial_sum[static_cast<size_t>(gt) * C + c]);
        s2 += static_cast<double>(partial_sq[static_cast<size_t>(gt) * C + c]);
    }
    __shared__ double sm1[32];
    __shared__ double sm2[32];
    sm1[lane] = s1;
    sm2[lane] = s2;
    __syncthreads();
    if (lane < 16) { sm1[lane] += sm1[lane + 16]; sm2[lane] += sm2[lane + 16]; }
    __syncthreads();
    if (lane < 8) { sm1[lane] += sm1[lane + 8]; sm2[lane] += sm2[lane + 8]; }
    __syncthreads();
    if (lane < 4) { sm1[lane] += sm1[lane + 4]; sm2[lane] += sm2[lane + 4]; }
    __syncthreads();
    if (lane < 2) { sm1[lane] += sm1[lane + 2]; sm2[lane] += sm2[lane + 2]; }
    __syncthreads();
    if (lane == 0) {
        double tot1 = sm1[0] + sm1[1];
        double tot2 = sm2[0] + sm2[1];
        double inv_t = 1.0 / static_cast<double>(T);
        double mean = tot1 * inv_t;
        double var = tot2 * inv_t - mean * mean;
        if (var < 0.0) var = 0.0;
        double inv_std = 1.0 / sqrt(var + static_cast<double>(eps));
        double sc = (1.0 + static_cast<double>(gb[c])) * inv_std;
        double sh = static_cast<double>(gb[C + c]) - mean * sc;
        scale_out[c] = static_cast<float>(sc);
        shift_out[c] = static_cast<float>(sh);
    }
}

template <typename InT>
__global__ void k_adain1d_apply_to_f16(
    const InT* __restrict__ x,
    const float* __restrict__ scale,
    const float* __restrict__ shift,
    const float* __restrict__ snake_a,
    _Float16* __restrict__ out,
    int T, int C, int C_pad, int act_mode) {
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= C_pad) return;
    if (c >= C) {
        for (int t = blockIdx.x; t < T; t += gridDim.x) {
            out[static_cast<size_t>(t) * C_pad + c] = static_cast<_Float16>(0.0f);
        }
        return;
    }
    float sc = scale[c];
    float sh = shift[c];
    if (act_mode == 2) {
        float a = snake_a[c];
        float inv_a = 1.0f / a;
        int t = blockIdx.x;
        const int step = gridDim.x;
        for (; t + 3 * step < T; t += 4 * step) {
            float u0 = static_cast<float>(x[static_cast<size_t>(t) * C + c]) * sc + sh;
            float u1 = static_cast<float>(x[static_cast<size_t>(t + step) * C + c]) * sc + sh;
            float u2 = static_cast<float>(x[static_cast<size_t>(t + 2 * step) * C + c]) * sc + sh;
            float u3 = static_cast<float>(x[static_cast<size_t>(t + 3 * step) * C + c]) * sc + sh;
            float s0 = __sinf(a * u0);
            float s1 = __sinf(a * u1);
            float s2 = __sinf(a * u2);
            float s3 = __sinf(a * u3);
            out[static_cast<size_t>(t) * C_pad + c] = static_cast<_Float16>(fmaf(s0 * s0, inv_a, u0));
            out[static_cast<size_t>(t + step) * C_pad + c] = static_cast<_Float16>(fmaf(s1 * s1, inv_a, u1));
            out[static_cast<size_t>(t + 2 * step) * C_pad + c] = static_cast<_Float16>(fmaf(s2 * s2, inv_a, u2));
            out[static_cast<size_t>(t + 3 * step) * C_pad + c] = static_cast<_Float16>(fmaf(s3 * s3, inv_a, u3));
        }
        for (; t < T; t += step) {
            float u = static_cast<float>(x[static_cast<size_t>(t) * C + c]) * sc + sh;
            float s = __sinf(a * u);
            out[static_cast<size_t>(t) * C_pad + c] = static_cast<_Float16>(fmaf(s * s, inv_a, u));
        }
    } else if (act_mode == 1) {
        for (int t = blockIdx.x; t < T; t += gridDim.x) {
            float u = static_cast<float>(x[static_cast<size_t>(t) * C + c]) * sc + sh;
            u = (u >= 0.0f) ? u : 0.2f * u;
            out[static_cast<size_t>(t) * C_pad + c] = static_cast<_Float16>(u);
        }
    } else {
        for (int t = blockIdx.x; t < T; t += gridDim.x) {
            float u = static_cast<float>(x[static_cast<size_t>(t) * C + c]) * sc + sh;
            out[static_cast<size_t>(t) * C_pad + c] = static_cast<_Float16>(u);
        }
    }
}

__global__ void k_depthwise_convt1d_2x_k3_to_f16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    _Float16* __restrict__ out,
    int T, int C, int C_pad) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * C_pad;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C_pad);
    int t = static_cast<int>(idx / C_pad);
    if (c >= C) {
        out[static_cast<size_t>(2 * t) * C_pad + c] = static_cast<_Float16>(0.0f);
        out[static_cast<size_t>(2 * t + 1) * C_pad + c] = static_cast<_Float16>(0.0f);
        return;
    }
    float xt = x[static_cast<size_t>(t) * C + c];
    float xt1 = (t + 1 < T) ? x[static_cast<size_t>(t + 1) * C + c] : 0.0f;
    float w0 = w[c * 3 + 0];
    float w1 = w[c * 3 + 1];
    float w2 = w[c * 3 + 2];
    float bc = b[c];
    out[static_cast<size_t>(2 * t) * C_pad + c] = static_cast<_Float16>(xt * w1 + bc);
    out[static_cast<size_t>(2 * t + 1) * C_pad + c] = static_cast<_Float16>(xt * w2 + xt1 * w0 + bc);
}

__global__ void k_convt1d_col2im_tc_f16(
    const _Float16* __restrict__ gemm_out,
    const float* __restrict__ bias,
    _Float16* __restrict__ out,
    int T_in, int T_out, int K, int stride, int pad, int Cout) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T_out) * Cout;
    if (idx >= total) return;
    int c = static_cast<int>(idx % Cout);
    int to = static_cast<int>(idx / Cout);
    int p = to + pad;
    int k_start = p % stride;
    float sum = bias ? bias[c] : 0.0f;
    for (int k = k_start; k < K; k += stride) {
        int ti = (p - k) / stride;
        if (ti >= 0 && ti < T_in) {
            sum += static_cast<float>(gemm_out[static_cast<size_t>(ti) * (K * Cout) + k * Cout + c]);
        }
    }
    out[idx] = static_cast<_Float16>(sum);
}

__global__ void k_f32_to_f16(const float* __restrict__ src, _Float16* __restrict__ dst, size_t N) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = static_cast<_Float16>(src[i]);
}

__global__ void k_f16_to_f32(const _Float16* __restrict__ src, float* __restrict__ dst, size_t N) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = static_cast<float>(src[i]);
}

__global__ void k_add_f16_inplace(_Float16* __restrict__ dst, const _Float16* __restrict__ src, size_t N) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = static_cast<_Float16>(static_cast<float>(dst[i]) + static_cast<float>(src[i]));
}

__global__ void k_add_f16_3way_scale(
    _Float16* __restrict__ dst, const _Float16* __restrict__ b, const _Float16* __restrict__ c,
    float scale, size_t N) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = (static_cast<float>(dst[i]) + static_cast<float>(b[i]) + static_cast<float>(c[i])) * scale;
        dst[i] = static_cast<_Float16>(v);
    }
}

__global__ void k_scale_f16_inplace(_Float16* __restrict__ dst, float s, size_t N) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = static_cast<_Float16>(static_cast<float>(dst[i]) * s);
}

__global__ void k_leaky_relu_f16_inplace(_Float16* __restrict__ x, size_t N, float neg_slope) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = static_cast<float>(x[i]);
        if (v < 0.0f) x[i] = static_cast<_Float16>(v * neg_slope);
    }
}

__global__ void k_leaky_relu_f32_to_f16(
    const float* __restrict__ src, _Float16* __restrict__ dst, size_t N, float neg_slope) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = src[i];
        dst[i] = static_cast<_Float16>((v >= 0.0f) ? v : v * neg_slope);
    }
}

__global__ void k_reflect_pad_left1_f16(const _Float16* __restrict__ x, _Float16* __restrict__ out, int T, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T + 1) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    int t_out = static_cast<int>(idx / C);
    int t_in = (t_out == 0) ? 1 : (t_out - 1);
    out[idx] = x[static_cast<size_t>(t_in) * C + c];
}

void launch_convt1d_col2im_tc_f16(
    const uint16_t* gemm_out, const float* bias, uint16_t* out,
    int T_in, int T_out, int K, int stride, int pad, int Cout, hipStream_t stream) {
    size_t total = static_cast<size_t>(T_out) * Cout;
    hipLaunchKernelGGL(k_convt1d_col2im_tc_f16, dim3((total + 255) / 256), dim3(256), 0, stream,
                       reinterpret_cast<const _Float16*>(gemm_out), bias, reinterpret_cast<_Float16*>(out),
                       T_in, T_out, K, stride, pad, Cout);
}

void launch_conv1d_wmma_f16_to_f16(
    const uint16_t* X, const uint16_t* W, const float* bias, uint16_t* Y,
    float* partial_sum, float* partial_sq,
    int T, int Cin_pad, int Cout, int K, int dil, int pad,
    bool add_residual, hipStream_t stream) {
    dim3 grid((T + 63) / 64, (Cout + 127) / 128);
    dim3 block(256);
    const _Float16* xf = reinterpret_cast<const _Float16*>(X);
    const _Float16* wf = reinterpret_cast<const _Float16*>(W);
    bool emit = (partial_sum != nullptr && partial_sq != nullptr);
    if (!add_residual && emit) {
        hipLaunchKernelGGL((k_conv1d_wmma_64x128_bk64<true, false, true>), grid, block, 0, stream,
                           xf, wf, bias, Y, partial_sum, partial_sq, T, Cin_pad, Cout, K, dil, pad);
    } else if (!add_residual && !emit) {
        hipLaunchKernelGGL((k_conv1d_wmma_64x128_bk64<true, false, false>), grid, block, 0, stream,
                           xf, wf, bias, Y, partial_sum, partial_sq, T, Cin_pad, Cout, K, dil, pad);
    } else if (add_residual && emit) {
        hipLaunchKernelGGL((k_conv1d_wmma_64x128_bk64<true, true, true>), grid, block, 0, stream,
                           xf, wf, bias, Y, partial_sum, partial_sq, T, Cin_pad, Cout, K, dil, pad);
    } else {
        hipLaunchKernelGGL((k_conv1d_wmma_64x128_bk64<true, true, false>), grid, block, 0, stream,
                           xf, wf, bias, Y, partial_sum, partial_sq, T, Cin_pad, Cout, K, dil, pad);
    }
}

void launch_conv1d_wmma_f16_to_f32(
    const uint16_t* X, const uint16_t* W, const float* bias, float* Y,
    int T, int Cin_pad, int Cout, int K, int dil, int pad, hipStream_t stream) {
    dim3 grid((T + 63) / 64, (Cout + 127) / 128);
    dim3 block(256);
    hipLaunchKernelGGL((k_conv1d_wmma_64x128_bk64<false, false, false>), grid, block, 0, stream,
                       reinterpret_cast<const _Float16*>(X), reinterpret_cast<const _Float16*>(W),
                       bias, Y, nullptr, nullptr, T, Cin_pad, Cout, K, dil, pad);
}

void launch_style_fc_bias(
    const float* W, const float* style, const float* bias, float* out,
    int out_dim, int in_dim, hipStream_t stream) {
    hipLaunchKernelGGL(k_style_fc_bias, dim3((out_dim + 7) / 8), dim3(256), 0, stream,
                       W, style, bias, out, out_dim, in_dim);
}

void launch_adain1d_stats_f16(
    const uint16_t* x, float* partial_sum, float* partial_sq,
    int T, int C, int grid_t, hipStream_t stream) {
    dim3 grid((C + 63) / 64, grid_t);
    hipLaunchKernelGGL(k_adain1d_stats_f16, grid, dim3(64), 0, stream,
                       reinterpret_cast<const _Float16*>(x), partial_sum, partial_sq, T, C, grid_t);
}

void launch_adain1d_finalize_apply_f16_to_f16(
    const uint16_t* x, const float* partial_sum, const float* partial_sq,
    const float* gb, const float* snake_a, uint16_t* out,
    int T, int C, int C_pad, int grid_t, float eps, int act_mode, hipStream_t stream) {
    float* scale_buf = const_cast<float*>(partial_sum) + static_cast<size_t>(grid_t) * C;
    float* shift_buf = const_cast<float*>(partial_sq) + static_cast<size_t>(grid_t) * C;
    hipLaunchKernelGGL(k_adain1d_reduce_params_warp, dim3(C), dim3(32), 0, stream,
                       partial_sum, partial_sq, gb, scale_buf, shift_buf, T, C, grid_t, eps);
    int grid_t_apply = (T < 1024) ? T : 1024;
    dim3 grid(grid_t_apply, (C_pad + 127) / 128);
    hipLaunchKernelGGL((k_adain1d_apply_to_f16<_Float16>), grid, dim3(128), 0, stream,
                       reinterpret_cast<const _Float16*>(x), scale_buf, shift_buf, snake_a,
                       reinterpret_cast<_Float16*>(out), T, C, C_pad, act_mode);
}

void launch_adain1d_finalize_apply_f32_to_f16(
    const float* x, const float* partial_sum, const float* partial_sq,
    const float* gb, const float* snake_a, uint16_t* out,
    int T, int C, int C_pad, int grid_t, float eps, int act_mode, hipStream_t stream) {
    float* scale_buf = const_cast<float*>(partial_sum) + static_cast<size_t>(grid_t) * C;
    float* shift_buf = const_cast<float*>(partial_sq) + static_cast<size_t>(grid_t) * C;
    hipLaunchKernelGGL(k_adain1d_reduce_params_warp, dim3(C), dim3(32), 0, stream,
                       partial_sum, partial_sq, gb, scale_buf, shift_buf, T, C, grid_t, eps);
    int grid_t_apply = (T < 1024) ? T : 1024;
    dim3 grid(grid_t_apply, (C_pad + 127) / 128);
    hipLaunchKernelGGL((k_adain1d_apply_to_f16<float>), grid, dim3(128), 0, stream,
                       x, scale_buf, shift_buf, snake_a,
                       reinterpret_cast<_Float16*>(out), T, C, C_pad, act_mode);
}

void launch_depthwise_convt1d_2x_k3_to_f16(
    const float* x, const float* w, const float* b, uint16_t* out,
    int T, int C, int C_pad, hipStream_t stream) {
    size_t total = static_cast<size_t>(T) * C_pad;
    hipLaunchKernelGGL(k_depthwise_convt1d_2x_k3_to_f16, dim3((total + 255) / 256), dim3(256), 0, stream,
                       x, w, b, reinterpret_cast<_Float16*>(out), T, C, C_pad);
}

void launch_f32_to_f16(const float* src, uint16_t* dst, size_t N, hipStream_t stream) {
    hipLaunchKernelGGL(k_f32_to_f16, dim3((N + 255) / 256), dim3(256), 0, stream,
                       src, reinterpret_cast<_Float16*>(dst), N);
}

void launch_f16_to_f32(const uint16_t* src, float* dst, size_t N, hipStream_t stream) {
    hipLaunchKernelGGL(k_f16_to_f32, dim3((N + 255) / 256), dim3(256), 0, stream,
                       reinterpret_cast<const _Float16*>(src), dst, N);
}

void launch_add_f16_inplace(uint16_t* dst, const uint16_t* src, size_t N, hipStream_t stream) {
    hipLaunchKernelGGL(k_add_f16_inplace, dim3((N + 255) / 256), dim3(256), 0, stream,
                       reinterpret_cast<_Float16*>(dst), reinterpret_cast<const _Float16*>(src), N);
}

void launch_add_f16_3way_scale(
    uint16_t* dst, const uint16_t* b, const uint16_t* c, float scale, size_t N, hipStream_t stream) {
    hipLaunchKernelGGL(k_add_f16_3way_scale, dim3((N + 255) / 256), dim3(256), 0, stream,
                       reinterpret_cast<_Float16*>(dst), reinterpret_cast<const _Float16*>(b),
                       reinterpret_cast<const _Float16*>(c), scale, N);
}

void launch_scale_f16_inplace(uint16_t* dst, float s, size_t N, hipStream_t stream) {
    hipLaunchKernelGGL(k_scale_f16_inplace, dim3((N + 255) / 256), dim3(256), 0, stream,
                       reinterpret_cast<_Float16*>(dst), s, N);
}

void launch_leaky_relu_f16_inplace(uint16_t* x, size_t N, float neg_slope, hipStream_t stream) {
    hipLaunchKernelGGL(k_leaky_relu_f16_inplace, dim3((N + 255) / 256), dim3(256), 0, stream,
                       reinterpret_cast<_Float16*>(x), N, neg_slope);
}

void launch_leaky_relu_f32_to_f16(const float* src, uint16_t* dst, size_t N, float neg_slope, hipStream_t stream) {
    hipLaunchKernelGGL(k_leaky_relu_f32_to_f16, dim3((N + 255) / 256), dim3(256), 0, stream,
                       src, reinterpret_cast<_Float16*>(dst), N, neg_slope);
}

void launch_reflect_pad_left1_f16(const uint16_t* x, uint16_t* out, int T, int C, hipStream_t stream) {
    size_t total = static_cast<size_t>(T + 1) * C;
    hipLaunchKernelGGL(k_reflect_pad_left1_f16, dim3((total + 255) / 256), dim3(256), 0, stream,
                       reinterpret_cast<const _Float16*>(x), reinterpret_cast<_Float16*>(out), T, C);
}

// ============================================================================
// Single-launch Persistent FP32 BiLSTM (H=256) & Fused WMMA conv_post (128->22)
// ============================================================================

template <int BT>
__global__ __launch_bounds__(256)
void k_bilstm_persistent_h256(
    const float* __restrict__ proj_x_f,
    const float* __restrict__ proj_x_r,
    const float* __restrict__ W_hh_T_f,
    const float* __restrict__ W_hh_T_r,
    const float* __restrict__ bias_f,
    const float* __restrict__ bias_r,
    float* __restrict__ y_out,
    const int32_t* __restrict__ lengths,
    int B, int L) {
    constexpr int H = 256;
    constexpr int H4 = 1024;
    const int h_i = threadIdx.x;  // 0..255
    const int b0 = blockIdx.x * BT;
    const int dir = blockIdx.y;   // 0=fwd, 1=rev

    const float* px_base = (dir == 0) ? proj_x_f : proj_x_r;
    const float* W_T = (dir == 0) ? W_hh_T_f : W_hh_T_r;
    const float* bvec = (dir == 0) ? bias_f : bias_r;

    const float bi = bvec[0 * H + h_i];
    const float bf = bvec[1 * H + h_i];
    const float bg = bvec[2 * H + h_i];
    const float bo = bvec[3 * H + h_i];

    int vlen[BT];
    int max_len = 0;
    #pragma unroll
    for (int u = 0; u < BT; ++u) {
        int b = b0 + u;
        vlen[u] = (b < B) ? (lengths ? lengths[b] : L) : 0;
        if (vlen[u] > max_len) max_len = vlen[u];
    }

    __shared__ float sh[BT][H];
    float c_state[BT];
    #pragma unroll
    for (int u = 0; u < BT; ++u) c_state[u] = 0.0f;

    for (int step = 0; step < max_len; ++step) {
        float gi[BT], gf[BT], gg[BT], go[BT];
        #pragma unroll
        for (int u = 0; u < BT; ++u) {
            if (step < vlen[u]) {
                int b = b0 + u;
                int t_cur = (dir == 0) ? step : (vlen[u] - 1 - step);
                const float* px = px_base + static_cast<size_t>(b * L + t_cur) * H4;
                gi[u] = px[0 * H + h_i] + bi;
                gf[u] = px[1 * H + h_i] + bf;
                gg[u] = px[2 * H + h_i] + bg;
                go[u] = px[3 * H + h_i] + bo;
            } else {
                gi[u] = gf[u] = gg[u] = go[u] = 0.0f;
            }
        }

        if (step > 0) {
            for (int k = 0; k < H; ++k) {
                const float* wk = W_T + static_cast<size_t>(k) * H4;
                float wi = wk[0 * H + h_i];
                float wf = wk[1 * H + h_i];
                float wg = wk[2 * H + h_i];
                float wo = wk[3 * H + h_i];
                #pragma unroll
                for (int u = 0; u < BT; ++u) {
                    float hk = sh[u][k];
                    gi[u] = fmaf(wi, hk, gi[u]);
                    gf[u] = fmaf(wf, hk, gf[u]);
                    gg[u] = fmaf(wg, hk, gg[u]);
                    go[u] = fmaf(wo, hk, go[u]);
                }
            }
        }

        __syncthreads();
        #pragma unroll
        for (int u = 0; u < BT; ++u) {
            if (step < vlen[u]) {
                float cn = sigmoidf_fast(gf[u]) * c_state[u] + sigmoidf_fast(gi[u]) * tanhf(gg[u]);
                float hn = sigmoidf_fast(go[u]) * tanhf(cn);
                c_state[u] = cn;
                sh[u][h_i] = hn;
                int b = b0 + u;
                int t_cur = (dir == 0) ? step : (vlen[u] - 1 - step);
                y_out[static_cast<size_t>(b * L + t_cur) * (2 * H) + dir * H + h_i] = hn;
            } else {
                sh[u][h_i] = 0.0f;
            }
        }
        __syncthreads();
    }

    // Zero padded tail [vlen[u] .. L-1] so no separate hipMemset is required
    #pragma unroll
    for (int u = 0; u < BT; ++u) {
        int b = b0 + u;
        if (b < B) {
            for (int t = vlen[u]; t < L; ++t) {
                y_out[static_cast<size_t>(b * L + t) * (2 * H) + dir * H + h_i] = 0.0f;
            }
        }
    }
}

void launch_bilstm_persistent_h256(
    const float* proj_x_f, const float* proj_x_r,
    const float* W_hh_T_f, const float* W_hh_T_r,
    const float* bias_f, const float* bias_r,
    float* y_out, const int32_t* lengths, int B, int L, hipStream_t stream) {
    if (B >= 56) {
        constexpr int BT = 4;
        hipLaunchKernelGGL((k_bilstm_persistent_h256<BT>), dim3((B + BT - 1) / BT, 2), dim3(256), 0, stream,
                           proj_x_f, proj_x_r, W_hh_T_f, W_hh_T_r, bias_f, bias_r, y_out, lengths, B, L);
    } else if (B >= 24) {
        constexpr int BT = 2;
        hipLaunchKernelGGL((k_bilstm_persistent_h256<BT>), dim3((B + BT - 1) / BT, 2), dim3(256), 0, stream,
                           proj_x_f, proj_x_r, W_hh_T_f, W_hh_T_r, bias_f, bias_r, y_out, lengths, B, L);
    } else {
        constexpr int BT = 1;
        hipLaunchKernelGGL((k_bilstm_persistent_h256<BT>), dim3(B, 2), dim3(256), 0, stream,
                           proj_x_f, proj_x_r, W_hh_T_f, W_hh_T_r, bias_f, bias_r, y_out, lengths, B, L);
    }
}

// Fused LeakyReLU(slope) + Conv1d(Cin=128 -> Cout=22 padded to 32, K=7) via WMMA
// BM=64, BN=32, BK=64, WM=2, WN=2 (4 waves = 128 threads, TM=2, TN=1)
__global__ __launch_bounds__(128)
void k_conv1d_wmma_post_f16_to_f32(
    const _Float16* __restrict__ X,
    const _Float16* __restrict__ W,   // [K, 32, 128]
    const float* __restrict__ bias,   // [22]
    float* __restrict__ Y,            // [T, 22]
    int T, int K, int pad, float pre_leaky_slope) {
    constexpr int BM = 64;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int Cin = 128;
    constexpr int Cout = 22;
    constexpr int WM = 2;
    constexpr int WN = 2;
    constexpr int TM = 2;
    constexpr int TN = 1;
    constexpr int NTHREADS = 128;
    constexpr int SA_STRIDE = BK + 8;
    constexpr int SB_STRIDE = BK + 8;

    __align__(16) __shared__ _Float16 sA[BM * SA_STRIDE];
    __align__(16) __shared__ _Float16 sB[BN * SB_STRIDE];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm_id = wid / WN;
    const int wn_id = wid % WN;
    const int l15 = lane & 15;
    const int t_block = blockIdx.x * BM;

    float8_vec acc[TM];
    #pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = {0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int VEC = 8;
    constexpr int A_VECS = (BM * BK) / VEC;  // 512 -> 4 loads/thread
    constexpr int B_VECS = (BN * BK) / VEC;  // 256 -> 2 loads/thread
    constexpr int K_VECS = BK / VEC;         // 8

    for (int k = 0; k < K; ++k) {
        const int t_base = t_block + k - pad;
        const _Float16* Wk = W + static_cast<size_t>(k) * BN * Cin;
        for (int ic0 = 0; ic0 < Cin; ic0 += BK) {
            #pragma unroll
            for (int v = tid; v < A_VECS; v += NTHREADS) {
                int m = v / K_VECS;
                int cv = (v % K_VECS) * VEC;
                int ti = t_base + m;
                union { uint4 u; _Float16 h[8]; } val;
                if (static_cast<unsigned>(ti) < static_cast<unsigned>(T)) {
                    val.u = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(ti) * Cin + ic0 + cv);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        float fv = static_cast<float>(val.h[e]);
                        if (fv < 0.0f) val.h[e] = static_cast<_Float16>(fv * pre_leaky_slope);
                    }
                } else {
                    val.u = {0, 0, 0, 0};
                }
                *reinterpret_cast<uint4*>(sA + m * SA_STRIDE + cv) = val.u;
            }
            #pragma unroll
            for (int v = tid; v < B_VECS; v += NTHREADS) {
                int n = v / K_VECS;
                int cv = (v % K_VECS) * VEC;
                *reinterpret_cast<uint4*>(sB + n * SB_STRIDE + cv) =
                    *reinterpret_cast<const uint4*>(Wk + static_cast<size_t>(n) * Cin + ic0 + cv);
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                half16_vec va[TM];
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    int m = (wm_id * TM + i) * 16 + l15;
                    const uint4* p = reinterpret_cast<const uint4*>(sA + m * SA_STRIDE + kk);
                    union { uint4 u[2]; half16_vec h; } cvt;
                    cvt.u[0] = p[0]; cvt.u[1] = p[1];
                    va[i] = cvt.h;
                }
                int n = wn_id * 16 + l15;
                const uint4* pb = reinterpret_cast<const uint4*>(sB + n * SB_STRIDE + kk);
                union { uint4 u[2]; half16_vec h; } cvtb;
                cvtb.u[0] = pb[0]; cvtb.u[1] = pb[1];
                half16_vec vb = cvtb.h;
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va[i], vb, acc[i]);
                }
            }
            __syncthreads();
        }
    }

    const int row_off = lane >> 4;
    const int co = wn_id * 16 + l15;
    if (co < Cout) {
        float bval = bias ? bias[co] : 0.0f;
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            int t_base_tile = t_block + (wm_id * TM + i) * 16 + row_off;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int ti = t_base_tile + r * 2;
                if (ti < T) {
                    Y[static_cast<size_t>(ti) * Cout + co] = acc[i][r] + bval;
                }
            }
        }
    }
}

void launch_conv1d_wmma_post_f16_to_f32(
    const uint16_t* X, const uint16_t* W, const float* bias, float* Y,
    int T, int K, int pad, float pre_leaky_slope, hipStream_t stream) {
    dim3 grid((T + 63) / 64);
    hipLaunchKernelGGL(k_conv1d_wmma_post_f16_to_f32, grid, dim3(128), 0, stream,
                       reinterpret_cast<const _Float16*>(X), reinterpret_cast<const _Float16*>(W),
                       bias, Y, T, K, pad, pre_leaky_slope);
}

__global__ void k_qkv_split_heads_fused(
    const float* __restrict__ qkv,
    const float* __restrict__ bias,
    float* __restrict__ Q, float* __restrict__ K, float* __restrict__ V,
    int B, int L, int n_heads, int head_dim) {
    const int D = n_heads * head_dim;
    const int total = B * L * D;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = idx % D;
    const int bl = idx / D;
    const int l = bl % L;
    const int b = bl / L;
    const int h = d / head_dim;
    const int hd = d % head_dim;
    const size_t out_idx = ((static_cast<size_t>(b) * n_heads + h) * L + l) * head_dim + hd;
    const float* src = qkv + static_cast<size_t>(bl) * (3 * D);
    Q[out_idx] = src[d] + bias[d];
    K[out_idx] = src[D + d] + bias[D + d];
    V[out_idx] = src[2 * D + d] + bias[2 * D + d];
}

void launch_qkv_split_heads_fused(
    const float* qkv, const float* bias, float* Q, float* K, float* V,
    int B, int L, int n_heads, int head_dim, hipStream_t stream) {
    int total = B * L * n_heads * head_dim;
    hipLaunchKernelGGL(k_qkv_split_heads_fused, dim3((total + 255) / 256), dim3(256), 0, stream,
                       qkv, bias, Q, K, V, B, L, n_heads, head_dim);
}

__global__ void k_f32_to_f16_pad(const float* __restrict__ src, _Float16* __restrict__ dst, int T, int C, int C_pad) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * C_pad;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C_pad);
    int t = static_cast<int>(idx / C_pad);
    dst[idx] = (c < C) ? static_cast<_Float16>(src[static_cast<size_t>(t) * C + c]) : static_cast<_Float16>(0.0f);
}

void launch_f32_to_f16_pad(const float* src, uint16_t* dst, int T, int C, int C_pad, hipStream_t stream) {
    size_t total = static_cast<size_t>(T) * C_pad;
    hipLaunchKernelGGL(k_f32_to_f16_pad, dim3((total + 255) / 256), dim3(256), 0, stream,
                       src, reinterpret_cast<_Float16*>(dst), T, C, C_pad);
}

// Fast single-launch Conv1d for small Cin (e.g. har Cin=22 -> Cout=128/256, K=1/12, stride=1/6)
// W_kio layout: [K, Cin, Cout] (Cout contiguous for 100% coalesced weight loads!)
// Each block handles BT_OUT=8 output time steps and blockDim.x=Cout channels.
template <int BT_OUT>
__global__ void k_conv1d_small_cin_f32_to_f16(
    const float* __restrict__ X,
    const float* __restrict__ W_kio,
    const float* __restrict__ bias,
    _Float16* __restrict__ Y_f16,
    int T_in, int T_out, int Cin, int Cout, int K, int stride, int pad) {
    // Max input span: (BT_OUT - 1) * stride + K <= 7 * 6 + 12 = 54 rows, Cin <= 32 -> 54*32*4 = 6.9 KB LDS
    __shared__ float sX[64 * 32];
    const int co = threadIdx.x;
    const int t0 = blockIdx.x * BT_OUT;
    const int in_start = t0 * stride - pad;
    const int n_in_rows = (BT_OUT - 1) * stride + K;
    const int total_in = n_in_rows * Cin;

    for (int i = co; i < total_in; i += blockDim.x) {
        int r = i / Cin;
        int ci = i % Cin;
        int ti = in_start + r;
        sX[r * 32 + ci] = (static_cast<unsigned>(ti) < static_cast<unsigned>(T_in))
                              ? X[static_cast<size_t>(ti) * Cin + ci]
                              : 0.0f;
    }
    __syncthreads();

    if (co >= Cout) return;
    float acc[BT_OUT];
    float bval = bias ? bias[co] : 0.0f;
    #pragma unroll
    for (int m = 0; m < BT_OUT; ++m) acc[m] = bval;

    for (int ki = 0; ki < K; ++ki) {
        for (int ci = 0; ci < Cin; ++ci) {
            float w = W_kio[(static_cast<size_t>(ki) * Cin + ci) * Cout + co];
            #pragma unroll
            for (int m = 0; m < BT_OUT; ++m) {
                acc[m] = fmaf(sX[(m * stride + ki) * 32 + ci], w, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BT_OUT; ++m) {
        int to = t0 + m;
        if (to < T_out) {
            Y_f16[static_cast<size_t>(to) * Cout + co] = static_cast<_Float16>(acc[m]);
        }
    }
}

void launch_conv1d_small_cin_f32_to_f16(
    const float* X, const float* W_kio, const float* bias, uint16_t* Y_f16,
    int T_in, int T_out, int Cin, int Cout, int K, int stride, int pad, hipStream_t stream) {
    constexpr int BT_OUT = 8;
    dim3 grid((T_out + BT_OUT - 1) / BT_OUT);
    dim3 block(Cout);  // 128 or 256
    hipLaunchKernelGGL((k_conv1d_small_cin_f32_to_f16<BT_OUT>), grid, block, 0, stream,
                       X, W_kio, bias, reinterpret_cast<_Float16*>(Y_f16),
                       T_in, T_out, Cin, Cout, K, stride, pad);
}

}  // namespace kokoro_hip
