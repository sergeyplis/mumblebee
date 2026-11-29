#pragma once

#include "khip_loader.h"

#include <cstdint>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <string>
#include <vector>

namespace kokoro_hip {

struct LinearW {
    const float* w = nullptr;        // [out_dim, in_dim]
    const uint16_t* w_f16 = nullptr; // optional FP16 copy for WMMA GEMM
    const float* b = nullptr;        // [out_dim] or nullptr
    int in_dim = 0;
    int out_dim = 0;
};

struct Conv1dW {
    const float* w = nullptr;      // Pre-transposed [K, Cout, Cin] (FP32 path)
    const uint16_t* w_f16 = nullptr; // Pre-transposed [K, Cout, Cin_pad] (WMMA FP16 path)
    const float* b = nullptr;      // [Cout] or nullptr
    int cin = 0;
    int cin_pad = 0;
    int cout = 0;
    int k = 0;
    int stride = 1;
    int pad = 0;
    int dil = 1;
};

struct ConvT1dW {
    const float* w = nullptr;      // Pre-transposed [K * Cout, Cin] (FP32)
    const uint16_t* w_f16 = nullptr; // Pre-transposed [K * Cout, Cin] (FP16)
    const float* b = nullptr;      // [Cout]
    int cin = 0;
    int cout = 0;
    int k = 0;
    int stride = 1;
    int pad = 0;
};

struct BiLstmW {
    const float* w_ih_f = nullptr;    // [4*H, in_dim]
    const float* w_hh_T_f = nullptr;  // Transposed [H, 4*H] for coalesced persistent BiLSTM
    const float* b_f = nullptr;       // [4*H] = b_ih_f + b_hh_f
    const float* w_ih_r = nullptr;
    const float* w_hh_T_r = nullptr;  // Transposed [H, 4*H]
    const float* b_r = nullptr;
    int in_dim = 0;
    int hidden = 0;
};

struct AdainResBlkW {
    LinearW norm1_fc;
    LinearW norm2_fc;
    Conv1dW conv1;
    Conv1dW conv2;
    Conv1dW conv1x1;        // valid if learned_sc
    const float* pool_w = nullptr;  // [dim_in, 3] if upsample
    const float* pool_b = nullptr;  // [dim_in]
    int dim_in = 0;
    int dim_out = 0;
    bool upsample = false;
    bool learned_sc = false;
};

struct AdaINResBlock1W {
    int channels = 0;
    int k = 0;
    int dil[3] = {1, 3, 5};
    LinearW adain1[3];
    LinearW adain2[3];
    const float* alpha1[3] = {};
    const float* alpha2[3] = {};
    Conv1dW convs1[3];
    Conv1dW convs2[3];
};

struct DebugCapture {
    // Optional deterministic noise injection for exact PyTorch parity tests
    const float* inject_rand_ini = nullptr;     // [9] host ptr
    const float* inject_sine_noise = nullptr;   // [L_high * 9] host ptr
    int inject_L_high = 0;

    // Captured intermediates (all converted to PyTorch layout for comparison)
    std::vector<float> bert_dur;    // [L, 768]
    std::vector<float> d_en;        // [512, L]
    std::vector<float> d;           // [L, 640]
    std::vector<float> dur_logits;  // [L, 50]
    std::vector<int32_t> pred_dur;  // [L]
    std::vector<float> en;          // [640, T_frames]
    std::vector<float> shared_out;  // [T_frames, 512]
    std::vector<float> F0_pred;     // [2*T_frames]
    std::vector<float> N_pred;      // [2*T_frames]
    std::vector<float> t_en;        // [512, L]
    std::vector<float> asr;         // [512, T_frames]
    std::vector<float> dec_encode;  // [1024, T_frames]
    std::vector<float> dec_decode3; // [512, 2*T_frames]
    std::vector<float> har_source;  // [L_high]
    std::vector<float> har;         // [22, T_har]
    std::vector<float> gen_stage0;  // [256, 20*T_frames]
    std::vector<float> gen_stage1;  // [128, T_har]
    std::vector<float> gen_post;    // [22, T_har]
    std::vector<float> audio;       // [600*T_frames]
};

struct StageProfile {
    double bert_ms = 0;
    double dur_enc_ms = 0;
    double dur_lstm_ms = 0;
    double shared_lstm_ms = 0;
    double f0n_ms = 0;
    double text_enc_ms = 0;
    double dec_body_ms = 0;
    double har_stft_ms = 0;
    double gen_s0_ms = 0;
    double gen_s1_ms = 0;
    double post_istft_ms = 0;
    int calls = 0;
    void print() const;
};

struct SynthRequest {
    std::vector<int32_t> input_ids;  // already padded with [0, ..., 0]
    const float* style256 = nullptr; // float[256]
    float speed = 1.0f;
    uint64_t seed = 12345;
};

class KokoroHipEngine {
public:
    KokoroHipEngine() = default;
    ~KokoroHipEngine();

    KokoroHipEngine(const KokoroHipEngine&) = delete;
    KokoroHipEngine& operator=(const KokoroHipEngine&) = delete;

    void load(const std::string& khip_path, size_t arena_mb = 384);

    // Synthesize single utterance (token IDs already padded with [0, ..., 0], style float[256]).
    std::vector<float> synthesize_one(
        const std::vector<int32_t>& input_ids,
        const float* style256,
        float speed = 1.0f,
        uint64_t seed = 12345,
        DebugCapture* dbg = nullptr,
        StageProfile* prof = nullptr);

    // Synthesize a batch of utterances (internally length-sorted & batched in FP32 frontend,
    // outputs returned in the exact original request order).
    std::vector<std::vector<float>> synthesize_batch(
        const std::vector<SynthRequest>& requests,
        int max_batch = 32,
        StageProfile* prof = nullptr);

    size_t weights_bytes() const { return weights_bytes_; }
    size_t arena_bytes() const { return arena_bytes_; }

private:
    struct Arena {
        uint8_t* base = nullptr;
        size_t capacity = 0;
        size_t offset = 0;
        float* alloc_f32(size_t count);
        uint16_t* alloc_f16(size_t count);
        int32_t* alloc_i32(size_t count);
    };

    struct ArenaScope {
        Arena& arena;
        size_t saved;
        explicit ArenaScope(Arena& a) : arena(a), saved(a.offset) {}
        ~ArenaScope() { arena.offset = saved; }
    };

    void sgemm_tn(const float* W, const float* X, float* Y, int M, int N, int K, float beta = 0.0f);
    void hgemm_tn_f16out(const uint16_t* W, const uint16_t* X, uint16_t* Y, int M, int N, int K);
    void linear_forward(const LinearW& lin, const float* X, float* Y, int M);
    void conv1d_forward(const Conv1dW& c, const float* X, float* Y, int T_in, int T_out);
    void conv1d_forward_batched(const Conv1dW& c, const float* X, float* Y, int B, int T_in, int T_out);
    void convt1d_forward(const ConvT1dW& c, const float* X, float* Y, int T_in, int T_out);
    void convt1d_forward_f16(const ConvT1dW& c, const uint16_t* X_f16, uint16_t* Y_f16, int T_in, int T_out);
    void bilstm_forward(const BiLstmW& lstm, const float* X, float* Y, const int32_t* d_lengths, int B, int L);
    void adain_resblk_forward(const AdainResBlkW& blk, const float* X, const float* style, float* out, int T);
    void adain_resblock1_forward_f16(
        const AdaINResBlock1W& blk, const uint16_t* X_f16, const float* style, uint16_t* out_f16, int T,
        const float* init_psum = nullptr, const float* init_psq = nullptr, int init_grid_t = 0);

    // Sub-models
    void run_bert(const int32_t* d_ids, const int32_t* d_lens, float* d_out, int B, int L);
    void run_text_encoder(const int32_t* d_ids, const int32_t* d_lens, float* d_out, int B, int L);
    std::vector<float> run_vocoder_one(
        const float* shared_out,   // [T_frames, 512]
        const float* t_en,         // [L, 512]
        const int32_t* d_align,    // [T_frames]
        const float* s_dec,        // [128]
        const float* s_pred,       // [128]
        int T_frames,
        uint64_t seed,
        DebugCapture* dbg,
        StageProfile* prof);

    hipStream_t stream_ = nullptr;
    rocblas_handle blas_ = nullptr;

    uint8_t* weights_slab_ = nullptr;
    size_t weights_bytes_ = 0;
    Arena arena_;
    size_t arena_bytes_ = 0;

    // --- Model weights ---
    // PL-BERT (ALBERT)
    const float* bert_word_emb_ = nullptr;
    const float* bert_pos_emb_ = nullptr;
    const float* bert_tok_type_emb0_ = nullptr;
    const float* bert_emb_ln_w_ = nullptr;
    const float* bert_emb_ln_b_ = nullptr;
    LinearW bert_map_in_;
    LinearW bert_qkv_, bert_attn_dense_;
    const float* bert_attn_ln_w_ = nullptr;
    const float* bert_attn_ln_b_ = nullptr;
    LinearW bert_ffn_, bert_ffn_out_;
    const float* bert_full_ln_w_ = nullptr;
    const float* bert_full_ln_b_ = nullptr;
    LinearW bert_encoder_proj_;  // 768 -> 512

    // TextEncoder
    const float* te_emb_ = nullptr;
    Conv1dW te_cnn_[3];
    const float* te_ln_g_[3] = {};
    const float* te_ln_b_[3] = {};
    BiLstmW te_lstm_;

    // Predictor
    BiLstmW pred_dur_lstm_[3];
    LinearW pred_dur_adaln_[3];
    BiLstmW pred_lstm_;
    LinearW pred_dur_proj_;
    BiLstmW pred_shared_;
    AdainResBlkW pred_f0_[3];
    AdainResBlkW pred_n_[3];
    Conv1dW pred_f0_proj_;
    Conv1dW pred_n_proj_;

    // Decoder
    Conv1dW dec_f0_conv_;
    Conv1dW dec_n_conv_;
    Conv1dW dec_asr_res_;
    AdainResBlkW dec_encode_;
    AdainResBlkW dec_decode_[4];

    // Generator
    const float* gen_msource_w_ = nullptr;  // [9]
    const float* gen_msource_b_ = nullptr;  // [1]
    Conv1dW gen_noise_convs_[2];
    AdaINResBlock1W gen_noise_res_[2];
    ConvT1dW gen_ups_[2];
    AdaINResBlock1W gen_resblocks_[6];
    Conv1dW gen_conv_post_;
};

}  // namespace kokoro_hip
