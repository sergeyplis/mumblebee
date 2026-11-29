#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace kokoro_hip {

// --- PL-BERT / Transformer kernels (FP32) ---

void launch_albert_embed_ln(
    const int32_t* input_ids,   // [B, L]
    const float* word_emb,      // [178, 128]
    const float* pos_emb,       // [512, 128]
    const float* tok_type_emb0, // [128]
    const float* ln_w,          // [128]
    const float* ln_b,          // [128]
    float* out,                 // [B, L, 128]
    int B, int L, float eps, hipStream_t stream);

void launch_add_bias(
    float* x, const float* bias, int rows, int cols, hipStream_t stream);

void launch_fill_bias(
    float* x, const float* bias, int rows, int cols, hipStream_t stream);

void launch_fill_philox_noise(
    float* rand_ini, float* sine_noise, int L_high, uint64_t seed, hipStream_t stream);

void launch_add_bias_gelu_new(
    float* x, const float* bias, int rows, int cols, hipStream_t stream);

void launch_add_bias_residual_ln(
    const float* x, const float* residual, const float* bias,
    const float* ln_w, const float* ln_b,
    float* out, int rows, int cols, float eps, hipStream_t stream);

void launch_layer_norm_rows(
    const float* x, const float* gamma, const float* beta,
    float* out, int rows, int cols, float eps, hipStream_t stream);

void launch_qkv_split_heads(
    const float* in, const float* bias, float* out,
    int B, int L, int n_heads, int head_dim, hipStream_t stream);

void launch_qkv_split_heads_fused(
    const float* qkv,        // [B, L, 3*D]
    const float* bias,       // [3*D]
    float* Q, float* K, float* V, // each [B, n_heads, L, head_dim]
    int B, int L, int n_heads, int head_dim, hipStream_t stream);

void launch_attn_scale_mask_softmax(
    float* scores,           // [B, n_heads, L, L]
    const int32_t* lengths,  // [B]
    int B, int n_heads, int L, float scale, hipStream_t stream);

void launch_attn_merge_heads(
    const float* in, float* out,
    int B, int L, int n_heads, int head_dim, hipStream_t stream);

// --- TextEncoder & Masking ---

void launch_embed_masked(
    const int32_t* input_ids, const int32_t* lengths,
    const float* emb_w, float* out,
    int B, int L, int C, hipStream_t stream);

void launch_ln_leaky_mask(
    float* x, const float* gamma, const float* beta,
    const int32_t* lengths, int B, int L, int C,
    float eps, float neg_slope, hipStream_t stream);

void launch_zero_mask_btc(
    float* x, const int32_t* lengths, int B, int L, int C, hipStream_t stream);

// --- Style & AdaLayerNorm ---

void launch_concat_style_masked(
    const float* x,          // [B, L, C]
    const float* style,      // [B, S]
    const int32_t* lengths,  // [B]
    float* out,              // [B, L, C+S]
    int B, int L, int C, int S, hipStream_t stream);

void launch_adaln_concat_style_masked(
    const float* x,          // [B, L, C]
    const float* style,      // [B, S]
    const float* gb,         // [B, 2*C] (gamma, beta)
    const int32_t* lengths,  // [B]
    float* out,              // [B, L, C+S]
    int B, int L, int C, int S, float eps, hipStream_t stream);

// --- BiLSTM fused step ---

void launch_lstm_gate_step(
    const float* proj_x,     // [B, L, 4*H]
    const float* proj_h,     // [B, 4*H] (nullptr at first step)
    const float* bias,       // [4*H] (b_ih + b_hh)
    const float* c_prev,     // [B, H] (nullptr at first step)
    float* c_next,           // [B, H]
    float* h_next,           // [B, H]
    float* y_out,            // [B, L, 2*H]
    const int32_t* lengths,  // [B]
    int B, int L, int H, int t, bool reverse, hipStream_t stream);

void launch_bilstm_persistent_h256(
    const float* proj_x_f,   // [B, L, 1024]
    const float* proj_x_r,   // [B, L, 1024]
    const float* W_hh_T_f,   // [256, 1024]
    const float* W_hh_T_r,   // [256, 1024]
    const float* bias_f,     // [1024]
    const float* bias_r,     // [1024]
    float* y_out,            // [B, L, 512]
    const int32_t* lengths,  // [B]
    int B, int L, hipStream_t stream);

void launch_conv1d_wmma_post_f16_to_f32(
    const uint16_t* X,       // [T, 128] fp16 (pre-LeakyReLU or raw)
    const uint16_t* W,       // [K, 32, 128] fp16 (Cout=22 padded to 32)
    const float* bias,       // [22] fp32
    float* Y,                // [T, 22] fp32
    int T, int K, int pad, float pre_leaky_slope, hipStream_t stream);

// --- Duration & Alignment ---

void launch_duration_sum(
    const float* logits,     // [B, L, 50]
    const int32_t* lengths,  // [B]
    float* dur_sum,          // [B, L]
    int B, int L, int max_dur, float speed, hipStream_t stream);

void launch_align_gather(
    const float* src,        // [L, C]
    const int32_t* indices,  // [T_frames]
    float* dst,              // [T_frames, C]
    int T_frames, int C, hipStream_t stream);

// --- AdaIN1d, Snake1d, ResBlk, Upsample, ReflectionPad ---

void launch_adain1d_stats(
    const float* x,          // [T, C]
    float* partial_sum,      // [grid_t, C]
    float* partial_sq,       // [grid_t, C]
    int T, int C, int grid_t, hipStream_t stream);

void launch_adain1d_finalize_apply(
    const float* x,          // [T, C]
    const float* partial_sum,// [grid_t, C]
    const float* partial_sq, // [grid_t, C]
    const float* gb,         // [2*C] (gamma, beta)
    const float* snake_a,    // [C] or nullptr
    float* out,              // [T, C]
    int T, int C, int grid_t, float eps,
    int act_mode,            // 0=none, 1=leaky_relu(0.2), 2=snake1d
    hipStream_t stream);

void launch_depthwise_convt1d_2x_k3(
    const float* x,          // [T, C]
    const float* w,          // [C, 3]
    const float* b,          // [C]
    float* out,              // [2*T, C]
    int T, int C, hipStream_t stream);

void launch_upsample_nearest_2x(
    const float* x,          // [T, C]
    float* out,              // [2*T, C]
    int T, int C, hipStream_t stream);

void launch_add_rsqrt2(
    const float* a, const float* b, float* out, int N, hipStream_t stream);

void launch_add_inplace(float* dst, const float* src, int N, hipStream_t stream);
void launch_scale_inplace(float* dst, float s, int N, hipStream_t stream);
void launch_leaky_relu_inplace(float* x, int N, float neg_slope, hipStream_t stream);

void launch_concat_channels_3(
    const float* a, int Ca,
    const float* b, int Cb,
    const float* c, int Cc,
    float* out, int T, hipStream_t stream);

void launch_concat_channels_4(
    const float* a, int Ca,
    const float* b, int Cb,
    const float* c, int Cc,
    const float* d, int Cd,
    float* out, int T, hipStream_t stream);

void launch_reflect_pad_left1(
    const float* x, float* out, int T, int C, hipStream_t stream);

// --- SineGen + m_source + 20-pt STFT + 20-pt iSTFT (on-GPU!) ---

void launch_sinegen_msource(
    const float* f0_curve,   // [L_low] (2*T_frames)
    const float* rand_ini,   // [9] (rand_ini[0]=0)
    const float* sine_noise, // [L_high, 9] standard normal
    const float* l_linear_w, // [9]
    const float* l_linear_b, // [1]
    float* rad_low,          // [L_low, 9] scratch
    float* phase_low,        // [L_low, 9] scratch
    float* har_source,       // [L_high] output
    int L_low, int upsample_scale, hipStream_t stream);

void launch_stft20_hop5(
    const float* har_source, // [L_high]
    float* har_out,          // [T_har, 22] (time-major: [mag(11), phase(11)])
    int L_high, int T_har, hipStream_t stream);

void launch_istft20_hop5(
    const float* conv_post,  // [T_har, 22] (raw logits: exp(mag), sin(phase))
    float* audio_out,        // [(T_har - 1) * 5]
    int T_har, hipStream_t stream);

// --- ConvTranspose1d helper (scatter-add or gather from GEMM) ---

void launch_convt1d_col2im_tc(
    const float* gemm_out,   // [T_in, K * Cout]
    const float* bias,       // [Cout]
    float* out,              // [T_out, Cout]
    int T_in, int T_out, int K, int stride, int pad, int Cout, hipStream_t stream);

void launch_convt1d_col2im_tc_f16(
    const uint16_t* gemm_out,// [T_in, K * Cout] fp16
    const float* bias,       // [Cout]
    uint16_t* out,           // [T_out, Cout] fp16
    int T_in, int T_out, int K, int stride, int pad, int Cout, hipStream_t stream);

// --- Optimized FP16 WMMA Conv1d, Fused AdaIN+Snake+FP16, and FP16 helpers ---

void launch_conv1d_wmma_f16_to_f16(
    const uint16_t* X,       // [T, Cin_pad] fp16 (Cin_pad % 64 == 0)
    const uint16_t* W,       // [K, Cout, Cin_pad] fp16 (Cout % 128 == 0)
    const float* bias,       // [Cout] fp32 or nullptr
    uint16_t* Y,             // [T, Cout] fp16 (in/out if add_residual)
    float* partial_sum,      // [(T+63)/64, Cout] fp32 or nullptr
    float* partial_sq,       // [(T+63)/64, Cout] fp32 or nullptr
    int T, int Cin_pad, int Cout, int K, int dil, int pad,
    bool add_residual, hipStream_t stream);

void launch_conv1d_wmma_f16_to_f32(
    const uint16_t* X,       // [T, Cin_pad] fp16 (Cin_pad % 64 == 0)
    const uint16_t* W,       // [K, Cout, Cin_pad] fp16 (Cout % 128 == 0)
    const float* bias,       // [Cout] fp32 or nullptr
    float* Y,                // [T, Cout] fp32
    int T, int Cin_pad, int Cout, int K, int dil, int pad, hipStream_t stream);

void launch_style_fc_bias(
    const float* W,          // [out_dim, in_dim]
    const float* style,      // [in_dim]
    const float* bias,       // [out_dim]
    float* out,              // [out_dim]
    int out_dim, int in_dim, hipStream_t stream);

void launch_adain1d_stats_f16(
    const uint16_t* x,       // [T, C] fp16
    float* partial_sum,      // [grid_t, C]
    float* partial_sq,       // [grid_t, C]
    int T, int C, int grid_t, hipStream_t stream);

void launch_adain1d_finalize_apply_f16_to_f16(
    const uint16_t* x,       // [T, C] fp16
    const float* partial_sum,// [grid_t + 1, C]
    const float* partial_sq, // [grid_t + 1, C]
    const float* gb,         // [2*C]
    const float* snake_a,    // [C] or nullptr
    uint16_t* out,           // [T, C_pad] fp16
    int T, int C, int C_pad, int grid_t, float eps, int act_mode, hipStream_t stream);

void launch_adain1d_finalize_apply_f32_to_f16(
    const float* x,          // [T, C] fp32
    const float* partial_sum,// [grid_t + 1, C]
    const float* partial_sq, // [grid_t + 1, C]
    const float* gb,         // [2*C]
    const float* snake_a,    // [C] or nullptr
    uint16_t* out,           // [T, C_pad] fp16
    int T, int C, int C_pad, int grid_t, float eps, int act_mode, hipStream_t stream);

void launch_depthwise_convt1d_2x_k3_to_f16(
    const float* x,          // [T, C] fp32
    const float* w,          // [C, 3]
    const float* b,          // [C]
    uint16_t* out,           // [2*T, C_pad] fp16
    int T, int C, int C_pad, hipStream_t stream);

void launch_f32_to_f16(const float* src, uint16_t* dst, size_t N, hipStream_t stream);
void launch_f32_to_f16_pad(const float* src, uint16_t* dst, int T, int C, int C_pad, hipStream_t stream);
void launch_conv1d_small_cin_f32_to_f16(
    const float* X,          // [T_in, Cin] fp32 (Cin <= 32)
    const float* W_kio,      // [K, Cin, Cout] fp32 (Cout contiguous!)
    const float* bias,       // [Cout] fp32
    uint16_t* Y_f16,         // [T_out, Cout] fp16
    int T_in, int T_out, int Cin, int Cout, int K, int stride, int pad, hipStream_t stream);
void launch_f16_to_f32(const uint16_t* src, float* dst, size_t N, hipStream_t stream);
void launch_add_f16_inplace(uint16_t* dst, const uint16_t* src, size_t N, hipStream_t stream);
void launch_add_f16_3way_scale(
    uint16_t* dst, const uint16_t* b, const uint16_t* c, float scale, size_t N, hipStream_t stream);
void launch_scale_f16_inplace(uint16_t* dst, float s, size_t N, hipStream_t stream);
void launch_leaky_relu_f16_inplace(uint16_t* x, size_t N, float neg_slope, hipStream_t stream);
void launch_leaky_relu_f32_to_f16(const float* src, uint16_t* dst, size_t N, float neg_slope, hipStream_t stream);
void launch_reflect_pad_left1_f16(const uint16_t* x, uint16_t* out, int T, int C, hipStream_t stream);

}  // namespace kokoro_hip
