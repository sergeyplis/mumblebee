#include "kokoro_engine.h"
#include "kokoro_kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace kokoro_hip {

void StageProfile::print() const {
    double tot = bert_ms + dur_enc_ms + dur_lstm_ms + shared_lstm_ms + f0n_ms +
                 text_enc_ms + dec_body_ms + har_stft_ms + gen_s0_ms + gen_s1_ms + post_istft_ms;
    auto row = [&](const char* name, double ms) {
        std::printf("  %-16s: %8.2f ms (%5.1f%%, avg %6.2f ms)\n",
                    name, ms, tot > 0 ? 100.0 * ms / tot : 0.0, calls > 0 ? ms / calls : 0.0);
    };
    std::printf("=== Stage Profile (%d calls, sum=%.2f ms) ===\n", calls, tot);
    row("bert", bert_ms);
    row("dur_enc", dur_enc_ms);
    row("dur_lstm", dur_lstm_ms);
    row("shared_lstm", shared_lstm_ms);
    row("f0_n", f0n_ms);
    row("text_enc", text_enc_ms);
    row("dec_body", dec_body_ms);
    row("har_stft", har_stft_ms);
    row("gen_stage0", gen_s0_ms);
    row("gen_stage1", gen_s1_ms);
    row("post_istft", post_istft_ms);
}

namespace {

#define HIP_CHECK(expr)                                                                     \
    do {                                                                                    \
        hipError_t _err = (expr);                                                           \
        if (_err != hipSuccess) {                                                           \
            throw std::runtime_error(std::string("HIP error in ") + #expr + ": " +          \
                                     hipGetErrorString(_err));                              \
        }                                                                                   \
    } while (0)

#define BLAS_CHECK(expr)                                                                    \
    do {                                                                                    \
        rocblas_status _st = (expr);                                                        \
        if (_st != rocblas_status_success) {                                                \
            throw std::runtime_error(std::string("rocBLAS error in ") + #expr + ": " +      \
                                     std::to_string(static_cast<int>(_st)));                \
        }                                                                                   \
    } while (0)

inline size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

inline uint16_t f32_to_f16_bits(float v) {
    uint32_t f;
    std::memcpy(&f, &v, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000u;
    uint32_t exp = (f >> 23) & 0xFFu;
    uint32_t mant = f & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int new_exp = static_cast<int>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half_bit = 1u << (shift - 1u);
        if (rem > half_bit || (rem == half_bit && (half_mant & 1u))) half_mant++;
        return static_cast<uint16_t>(sign | half_mant);
    }
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        half_mant++;
        if (half_mant == 0x400u) {
            half_mant = 0;
            new_exp++;
            if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | half_mant);
}

inline float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// Host helper to transpose [Cout, Cin, K] -> [K, Cout, Cin]
std::vector<float> transpose_conv1d_w(const float* src, int cout, int cin, int k) {
    std::vector<float> dst(static_cast<size_t>(k) * cout * cin);
    for (int oc = 0; oc < cout; ++oc) {
        for (int ic = 0; ic < cin; ++ic) {
            for (int ki = 0; ki < k; ++ki) {
                dst[(static_cast<size_t>(ki) * cout + oc) * cin + ic] =
                    src[(static_cast<size_t>(oc) * cin + ic) * k + ki];
            }
        }
    }
    return dst;
}

// Host helper to transpose [Cout, Cin, K] -> [K, Cout_pad, Cin_pad] in FP16
std::vector<uint16_t> transpose_conv1d_w_f16_pad(
    const float* src, int cout, int cout_pad, int cin, int cin_pad, int k) {
    std::vector<uint16_t> dst(static_cast<size_t>(k) * cout_pad * cin_pad, 0);
    for (int oc = 0; oc < cout; ++oc) {
        for (int ic = 0; ic < cin; ++ic) {
            for (int ki = 0; ki < k; ++ki) {
                float v = src[(static_cast<size_t>(oc) * cin + ic) * k + ki];
                dst[(static_cast<size_t>(ki) * cout_pad + oc) * cin_pad + ic] = f32_to_f16_bits(v);
            }
        }
    }
    return dst;
}

// Host helper to transpose [Cout, Cin, K] -> [K, Cin, Cout] (Cout contiguous)
std::vector<float> transpose_conv1d_w_kio(const float* src, int cout, int cin, int k) {
    std::vector<float> dst(static_cast<size_t>(k) * cin * cout);
    for (int oc = 0; oc < cout; ++oc) {
        for (int ic = 0; ic < cin; ++ic) {
            for (int ki = 0; ki < k; ++ki) {
                dst[(static_cast<size_t>(ki) * cin + ic) * cout + oc] =
                    src[(static_cast<size_t>(oc) * cin + ic) * k + ki];
            }
        }
    }
    return dst;
}

// Host helper to transpose 2D [R, C] -> [C, R]
std::vector<float> transpose_2d_f32(const float* src, int R, int C) {
    std::vector<float> dst(static_cast<size_t>(R) * C);
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            dst[static_cast<size_t>(c) * R + r] = src[static_cast<size_t>(r) * C + c];
        }
    }
    return dst;
}

// Host helper to transpose ConvTranspose1d [Cin, Cout, K] -> [K * Cout, Cin] in FP16
std::vector<uint16_t> transpose_convt1d_w_f16(const float* src, int cin, int cout, int k) {
    std::vector<uint16_t> dst(static_cast<size_t>(k) * cout * cin);
    for (int ic = 0; ic < cin; ++ic) {
        for (int oc = 0; oc < cout; ++oc) {
            for (int ki = 0; ki < k; ++ki) {
                float v = src[(static_cast<size_t>(ic) * cout + oc) * k + ki];
                dst[(static_cast<size_t>(ki) * cout + oc) * cin + ic] = f32_to_f16_bits(v);
            }
        }
    }
    return dst;
}

// Copy device fp16 [T, C] -> host fp32 [C, T] (PyTorch layout) for debug capture
std::vector<float> download_tc_f16_as_ct(const uint16_t* d_ptr, int T, int C, hipStream_t stream) {
    std::vector<uint16_t> tmp(static_cast<size_t>(T) * C);
    HIP_CHECK(hipMemcpyAsync(tmp.data(), d_ptr, tmp.size() * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<float> out(static_cast<size_t>(T) * C);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            out[static_cast<size_t>(c) * T + t] = f16_bits_to_f32(tmp[static_cast<size_t>(t) * C + c]);
        }
    }
    return out;
}

// Host helper to transpose ConvTranspose1d [Cin, Cout, K] -> [K * Cout, Cin]
std::vector<float> transpose_convt1d_w(const float* src, int cin, int cout, int k) {
    std::vector<float> dst(static_cast<size_t>(k) * cout * cin);
    for (int ic = 0; ic < cin; ++ic) {
        for (int oc = 0; oc < cout; ++oc) {
            for (int ki = 0; ki < k; ++ki) {
                dst[(static_cast<size_t>(ki) * cout + oc) * cin + ic] =
                    src[(static_cast<size_t>(ic) * cout + oc) * k + ki];
            }
        }
    }
    return dst;
}

// Copy device [T, C] -> host [C, T] (PyTorch layout) for debug capture
std::vector<float> download_tc_as_ct(const float* d_ptr, int T, int C, hipStream_t stream) {
    std::vector<float> tmp(static_cast<size_t>(T) * C);
    HIP_CHECK(hipMemcpyAsync(tmp.data(), d_ptr, tmp.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<float> out(static_cast<size_t>(T) * C);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            out[static_cast<size_t>(c) * T + t] = tmp[static_cast<size_t>(t) * C + c];
        }
    }
    return out;
}

std::vector<float> download_flat(const float* d_ptr, size_t n, hipStream_t stream) {
    std::vector<float> out(n);
    HIP_CHECK(hipMemcpyAsync(out.data(), d_ptr, n * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    return out;
}

}  // namespace

float* KokoroHipEngine::Arena::alloc_f32(size_t count) {
    size_t bytes = align256(count * sizeof(float));
    if (offset + bytes > capacity) {
        throw std::runtime_error("KokoroHipEngine arena OOM: need " +
                                 std::to_string((offset + bytes) / (1024 * 1024)) + " MiB, cap " +
                                 std::to_string(capacity / (1024 * 1024)) + " MiB");
    }
    float* ptr = reinterpret_cast<float*>(base + offset);
    offset += bytes;
    return ptr;
}

uint16_t* KokoroHipEngine::Arena::alloc_f16(size_t count) {
    size_t bytes = align256(count * sizeof(uint16_t));
    if (offset + bytes > capacity) {
        throw std::runtime_error("KokoroHipEngine arena OOM (f16): need " +
                                 std::to_string((offset + bytes) / (1024 * 1024)) + " MiB, cap " +
                                 std::to_string(capacity / (1024 * 1024)) + " MiB");
    }
    uint16_t* ptr = reinterpret_cast<uint16_t*>(base + offset);
    offset += bytes;
    return ptr;
}

int32_t* KokoroHipEngine::Arena::alloc_i32(size_t count) {
    size_t bytes = align256(count * sizeof(int32_t));
    if (offset + bytes > capacity) {
        throw std::runtime_error("KokoroHipEngine arena OOM (i32)");
    }
    int32_t* ptr = reinterpret_cast<int32_t*>(base + offset);
    offset += bytes;
    return ptr;
}

KokoroHipEngine::~KokoroHipEngine() {
    if (arena_.base) {
        (void)hipFree(arena_.base);
        arena_.base = nullptr;
    }
    if (weights_slab_) {
        (void)hipFree(weights_slab_);
        weights_slab_ = nullptr;
    }
    if (blas_) {
        (void)rocblas_destroy_handle(blas_);
        blas_ = nullptr;
    }
    if (stream_) {
        (void)hipStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void KokoroHipEngine::load(const std::string& khip_path, size_t arena_mb) {
    KhipFile kf;
    kf.open(khip_path);

    HIP_CHECK(hipStreamCreate(&stream_));
    BLAS_CHECK(rocblas_create_handle(&blas_));
    BLAS_CHECK(rocblas_set_stream(blas_, stream_));

    // Stage all uploaded blobs into one host vector, then copy once into a single GPU slab
    std::vector<uint8_t> host_slab;
    host_slab.reserve(340ull * 1024ull * 1024ull);

    auto stage_bytes = [&](const void* data, size_t nbytes) -> size_t {
        size_t off = align256(host_slab.size());
        host_slab.resize(off + nbytes);
        std::memcpy(host_slab.data() + off, data, nbytes);
        return off;
    };

    auto stage_raw = [&](const std::string& name) -> size_t {
        const auto& m = kf.meta(name);
        return stage_bytes(kf.f32_ptr(name), m.nbytes);
    };

    auto stage_sum_bias = [&](const std::string& n1, const std::string& n2) -> size_t {
        const auto& m1 = kf.meta(n1);
        const auto& m2 = kf.meta(n2);
        if (m1.numel() != m2.numel()) throw std::runtime_error("Bias length mismatch: " + n1);
        size_t n = m1.numel();
        const float* p1 = kf.f32_ptr(n1);
        const float* p2 = kf.f32_ptr(n2);
        std::vector<float> sum(n);
        for (size_t i = 0; i < n; ++i) sum[i] = static_cast<float>(static_cast<double>(p1[i]) + static_cast<double>(p2[i]));
        return stage_bytes(sum.data(), n * sizeof(float));
    };

    auto stage_conv1d_w = [&](const std::string& name, int& cout, int& cin, int& k) -> size_t {
        const auto& m = kf.meta(name);
        cout = static_cast<int>(m.shape[0]);
        cin = static_cast<int>(m.shape[1]);
        k = static_cast<int>(m.shape[2]);
        auto t = transpose_conv1d_w(kf.f32_ptr(name), cout, cin, k);
        return stage_bytes(t.data(), t.size() * sizeof(float));
    };

    auto stage_conv1d_w_f16 = [&](const std::string& name, int& cout, int& cin, int& cin_pad, int& k, int cout_pad = 0) -> size_t {
        const auto& m = kf.meta(name);
        cout = static_cast<int>(m.shape[0]);
        cin = static_cast<int>(m.shape[1]);
        k = static_cast<int>(m.shape[2]);
        cin_pad = (cin + 63) & ~63;
        int cp = (cout_pad > 0) ? cout_pad : cout;
        auto t = transpose_conv1d_w_f16_pad(kf.f32_ptr(name), cout, cp, cin, cin_pad, k);
        return stage_bytes(t.data(), t.size() * sizeof(uint16_t));
    };

    auto stage_transpose_2d = [&](const std::string& name) -> size_t {
        const auto& m = kf.meta(name);
        int R = static_cast<int>(m.shape[0]);
        int C = static_cast<int>(m.shape[1]);
        auto t = transpose_2d_f32(kf.f32_ptr(name), R, C);
        return stage_bytes(t.data(), t.size() * sizeof(float));
    };

    auto stage_convt1d_w_f16 = [&](const std::string& name, int& cin, int& cout, int& k) -> size_t {
        const auto& m = kf.meta(name);
        cin = static_cast<int>(m.shape[0]);
        cout = static_cast<int>(m.shape[1]);
        k = static_cast<int>(m.shape[2]);
        auto t = transpose_convt1d_w_f16(kf.f32_ptr(name), cin, cout, k);
        return stage_bytes(t.data(), t.size() * sizeof(uint16_t));
    };

    // Record offsets, resolve to GPU pointers after single hipMalloc
    struct PendingPtr {
        const void** dst;
        size_t off;
    };
    std::vector<PendingPtr> fixups;
    auto bind = [&](const float*& dst, size_t off) {
        fixups.push_back({reinterpret_cast<const void**>(&dst), off});
    };
    auto bind_f16 = [&](const uint16_t*& dst, size_t off) {
        fixups.push_back({reinterpret_cast<const void**>(&dst), off});
    };

    auto stage_raw_f16 = [&](const std::string& name) -> size_t {
        const auto& m = kf.meta(name);
        size_t n = m.numel();
        const float* src = kf.f32_ptr(name);
        std::vector<uint16_t> dst(n);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_f16_bits(src[i]);
        return stage_bytes(dst.data(), n * sizeof(uint16_t));
    };

    auto load_linear = [&](LinearW& lin, const std::string& prefix, bool has_bias = true) {
        const auto& wm = kf.meta(prefix + ".weight");
        lin.out_dim = static_cast<int>(wm.shape[0]);
        lin.in_dim = static_cast<int>(wm.shape[1]);
        bind(lin.w, stage_raw(prefix + ".weight"));
        if (has_bias) bind(lin.b, stage_raw(prefix + ".bias"));
    };

    auto load_linear_wmma = [&](LinearW& lin, const std::string& prefix, bool has_bias = true) {
        const auto& wm = kf.meta(prefix + ".weight");
        lin.out_dim = static_cast<int>(wm.shape[0]);
        lin.in_dim = static_cast<int>(wm.shape[1]);
        bind_f16(lin.w_f16, stage_raw_f16(prefix + ".weight"));
        if (has_bias) bind(lin.b, stage_raw(prefix + ".bias"));
    };

    auto load_conv1d = [&](Conv1dW& c, const std::string& prefix, int stride, int pad, int dil, bool has_bias = true) {
        bind(c.w, stage_conv1d_w(prefix + ".weight", c.cout, c.cin, c.k));
        c.cin_pad = c.cin;
        if (has_bias) bind(c.b, stage_raw(prefix + ".bias"));
        c.stride = stride;
        c.pad = pad;
        c.dil = dil;
    };

    auto load_conv1d_wmma = [&](Conv1dW& c, const std::string& prefix, int stride, int pad, int dil, bool has_bias = true) {
        bind_f16(c.w_f16, stage_conv1d_w_f16(prefix + ".weight", c.cout, c.cin, c.cin_pad, c.k));
        if (has_bias) bind(c.b, stage_raw(prefix + ".bias"));
        c.stride = stride;
        c.pad = pad;
        c.dil = dil;
    };

    auto load_conv1d_kio = [&](Conv1dW& c, const std::string& prefix, int stride, int pad, int dil, bool has_bias = true) {
        const auto& m = kf.meta(prefix + ".weight");
        c.cout = static_cast<int>(m.shape[0]);
        c.cin = static_cast<int>(m.shape[1]);
        c.k = static_cast<int>(m.shape[2]);
        c.cin_pad = c.cin;
        auto t = transpose_conv1d_w_kio(kf.f32_ptr(prefix + ".weight"), c.cout, c.cin, c.k);
        bind(c.w, stage_bytes(t.data(), t.size() * sizeof(float)));
        if (has_bias) bind(c.b, stage_raw(prefix + ".bias"));
        c.stride = stride;
        c.pad = pad;
        c.dil = dil;
    };

    auto load_bilstm = [&](BiLstmW& lstm, const std::string& prefix) {
        const auto& wm = kf.meta(prefix + ".weight_ih_l0");
        lstm.hidden = static_cast<int>(wm.shape[0]) / 4;
        lstm.in_dim = static_cast<int>(wm.shape[1]);
        bind(lstm.w_ih_f, stage_raw(prefix + ".weight_ih_l0"));
        bind(lstm.w_hh_T_f, stage_transpose_2d(prefix + ".weight_hh_l0"));
        bind(lstm.b_f, stage_sum_bias(prefix + ".bias_ih_l0", prefix + ".bias_hh_l0"));
        bind(lstm.w_ih_r, stage_raw(prefix + ".weight_ih_l0_reverse"));
        bind(lstm.w_hh_T_r, stage_transpose_2d(prefix + ".weight_hh_l0_reverse"));
        bind(lstm.b_r, stage_sum_bias(prefix + ".bias_ih_l0_reverse", prefix + ".bias_hh_l0_reverse"));
    };

    auto load_adain_resblk = [&](AdainResBlkW& blk, const std::string& prefix, bool upsample) {
        blk.upsample = upsample;
        load_linear(blk.norm1_fc, prefix + ".norm1.fc");
        load_linear(blk.norm2_fc, prefix + ".norm2.fc");
        load_conv1d_wmma(blk.conv1, prefix + ".conv1", 1, 1, 1);
        load_conv1d_wmma(blk.conv2, prefix + ".conv2", 1, 1, 1);
        blk.dim_in = blk.conv1.cin;
        blk.dim_out = blk.conv1.cout;
        blk.learned_sc = (blk.dim_in != blk.dim_out);
        if (blk.learned_sc) {
            load_conv1d_wmma(blk.conv1x1, prefix + ".conv1x1", 1, 0, 1, false);
        }
        if (upsample) {
            // pool.weight is [dim_in, 1, 3] -> contiguous [dim_in, 3]
            bind(blk.pool_w, stage_raw(prefix + ".pool.weight"));
            bind(blk.pool_b, stage_raw(prefix + ".pool.bias"));
        }
    };

    auto load_resblock1 = [&](AdaINResBlock1W& blk, const std::string& prefix, int k) {
        blk.k = k;
        int dils[3] = {1, 3, 5};
        for (int j = 0; j < 3; ++j) {
            blk.dil[j] = dils[j];
            std::string js = std::to_string(j);
            load_linear(blk.adain1[j], prefix + ".adain1." + js + ".fc");
            load_linear(blk.adain2[j], prefix + ".adain2." + js + ".fc");
            bind(blk.alpha1[j], stage_raw(prefix + ".alpha1." + js));
            bind(blk.alpha2[j], stage_raw(prefix + ".alpha2." + js));
            int pad1 = (k * dils[j] - dils[j]) / 2;
            int pad2 = (k - 1) / 2;
            load_conv1d_wmma(blk.convs1[j], prefix + ".convs1." + js, 1, pad1, dils[j]);
            load_conv1d_wmma(blk.convs2[j], prefix + ".convs2." + js, 1, pad2, 1);
            blk.channels = blk.convs1[j].cin;
        }
    };

    // 1. PL-BERT (ALBERT)
    bind(bert_word_emb_, stage_raw("bert.embeddings.word_embeddings.weight"));
    bind(bert_pos_emb_, stage_raw("bert.embeddings.position_embeddings.weight"));
    // Only row 0 of token_type_embeddings ([2, 128]) is used
    bind(bert_tok_type_emb0_, stage_bytes(kf.f32_ptr("bert.embeddings.token_type_embeddings.weight"), 128 * sizeof(float)));
    bind(bert_emb_ln_w_, stage_raw("bert.embeddings.LayerNorm.weight"));
    bind(bert_emb_ln_b_, stage_raw("bert.embeddings.LayerNorm.bias"));
    load_linear(bert_map_in_, "bert.encoder.embedding_hidden_mapping_in");
    const std::string ap = "bert.encoder.albert_layer_groups.0.albert_layers.0";
    // Fuse Q, K, V weights into [3*768, 768] FP16 + [3*768] FP32 bias
    {
        const int D = 768;
        std::vector<uint16_t> qkv_w(static_cast<size_t>(3 * D) * D);
        std::vector<float> qkv_b(3 * D);
        const char* names[3] = {".attention.query", ".attention.key", ".attention.value"};
        for (int q = 0; q < 3; ++q) {
            const float* wp = kf.f32_ptr(ap + names[q] + ".weight");
            const float* bp = kf.f32_ptr(ap + names[q] + ".bias");
            for (size_t i = 0; i < static_cast<size_t>(D) * D; ++i) {
                qkv_w[static_cast<size_t>(q) * D * D + i] = f32_to_f16_bits(wp[i]);
            }
            std::memcpy(qkv_b.data() + q * D, bp, D * sizeof(float));
        }
        bert_qkv_.in_dim = D;
        bert_qkv_.out_dim = 3 * D;
        bind_f16(bert_qkv_.w_f16, stage_bytes(qkv_w.data(), qkv_w.size() * sizeof(uint16_t)));
        bind(bert_qkv_.b, stage_bytes(qkv_b.data(), qkv_b.size() * sizeof(float)));
    }
    load_linear_wmma(bert_attn_dense_, ap + ".attention.dense");
    bind(bert_attn_ln_w_, stage_raw(ap + ".attention.LayerNorm.weight"));
    bind(bert_attn_ln_b_, stage_raw(ap + ".attention.LayerNorm.bias"));
    load_linear_wmma(bert_ffn_, ap + ".ffn");
    load_linear_wmma(bert_ffn_out_, ap + ".ffn_output");
    bind(bert_full_ln_w_, stage_raw(ap + ".full_layer_layer_norm.weight"));
    bind(bert_full_ln_b_, stage_raw(ap + ".full_layer_layer_norm.bias"));
    load_linear(bert_encoder_proj_, "bert_encoder");

    // 2. TextEncoder
    bind(te_emb_, stage_raw("text_encoder.embedding.weight"));
    for (int i = 0; i < 3; ++i) {
        std::string p = "text_encoder.cnn." + std::to_string(i);
        load_conv1d(te_cnn_[i], p + ".0", 1, 2, 1);
        bind(te_ln_g_[i], stage_raw(p + ".1.gamma"));
        bind(te_ln_b_[i], stage_raw(p + ".1.beta"));
    }
    load_bilstm(te_lstm_, "text_encoder.lstm");

    // 3. Predictor
    for (int i = 0; i < 3; ++i) {
        load_bilstm(pred_dur_lstm_[i], "predictor.text_encoder.lstms." + std::to_string(2 * i));
        load_linear(pred_dur_adaln_[i], "predictor.text_encoder.lstms." + std::to_string(2 * i + 1) + ".fc");
    }
    load_bilstm(pred_lstm_, "predictor.lstm");
    load_linear(pred_dur_proj_, "predictor.duration_proj.linear_layer");
    load_bilstm(pred_shared_, "predictor.shared");
    load_adain_resblk(pred_f0_[0], "predictor.F0.0", false);
    load_adain_resblk(pred_f0_[1], "predictor.F0.1", true);
    load_adain_resblk(pred_f0_[2], "predictor.F0.2", false);
    load_adain_resblk(pred_n_[0], "predictor.N.0", false);
    load_adain_resblk(pred_n_[1], "predictor.N.1", true);
    load_adain_resblk(pred_n_[2], "predictor.N.2", false);
    load_conv1d(pred_f0_proj_, "predictor.F0_proj", 1, 0, 1);
    load_conv1d(pred_n_proj_, "predictor.N_proj", 1, 0, 1);

    // 4. Decoder
    load_conv1d(dec_f0_conv_, "decoder.F0_conv", 2, 1, 1);
    load_conv1d(dec_n_conv_, "decoder.N_conv", 2, 1, 1);
    load_conv1d(dec_asr_res_, "decoder.asr_res.0", 1, 0, 1);
    load_adain_resblk(dec_encode_, "decoder.encode", false);
    load_adain_resblk(dec_decode_[0], "decoder.decode.0", false);
    load_adain_resblk(dec_decode_[1], "decoder.decode.1", false);
    load_adain_resblk(dec_decode_[2], "decoder.decode.2", false);
    load_adain_resblk(dec_decode_[3], "decoder.decode.3", true);

    // 5. Generator
    bind(gen_msource_w_, stage_raw("decoder.generator.m_source.l_linear.weight"));
    bind(gen_msource_b_, stage_raw("decoder.generator.m_source.l_linear.bias"));
    load_conv1d_kio(gen_noise_convs_[0], "decoder.generator.noise_convs.0", 6, 3, 1);
    load_conv1d_kio(gen_noise_convs_[1], "decoder.generator.noise_convs.1", 1, 0, 1);
    load_resblock1(gen_noise_res_[0], "decoder.generator.noise_res.0", 7);
    load_resblock1(gen_noise_res_[1], "decoder.generator.noise_res.1", 11);

    bind_f16(gen_ups_[0].w_f16, stage_convt1d_w_f16("decoder.generator.ups.0.weight", gen_ups_[0].cin, gen_ups_[0].cout, gen_ups_[0].k));
    bind(gen_ups_[0].b, stage_raw("decoder.generator.ups.0.bias"));
    gen_ups_[0].stride = 10;
    gen_ups_[0].pad = 5;

    bind_f16(gen_ups_[1].w_f16, stage_convt1d_w_f16("decoder.generator.ups.1.weight", gen_ups_[1].cin, gen_ups_[1].cout, gen_ups_[1].k));
    bind(gen_ups_[1].b, stage_raw("decoder.generator.ups.1.bias"));
    gen_ups_[1].stride = 6;
    gen_ups_[1].pad = 3;

    const int rb_ks[6] = {3, 7, 11, 3, 7, 11};
    for (int i = 0; i < 6; ++i) {
        load_resblock1(gen_resblocks_[i], "decoder.generator.resblocks." + std::to_string(i), rb_ks[i]);
    }
    bind_f16(gen_conv_post_.w_f16,
             stage_conv1d_w_f16("decoder.generator.conv_post.weight",
                                gen_conv_post_.cout, gen_conv_post_.cin, gen_conv_post_.cin_pad, gen_conv_post_.k, 32));
    bind(gen_conv_post_.b, stage_raw("decoder.generator.conv_post.bias"));
    gen_conv_post_.stride = 1;
    gen_conv_post_.pad = 3;
    gen_conv_post_.dil = 1;

    // Allocate single GPU weights slab & upload
    weights_bytes_ = align256(host_slab.size());
    HIP_CHECK(hipMalloc(&weights_slab_, weights_bytes_));
    HIP_CHECK(hipMemcpy(weights_slab_, host_slab.data(), host_slab.size(), hipMemcpyHostToDevice));
    for (const auto& f : fixups) {
        *f.dst = weights_slab_ + f.off;
    }

    // Allocate single static scratch arena
    arena_bytes_ = arena_mb * 1024ull * 1024ull;
    HIP_CHECK(hipMalloc(&arena_.base, arena_bytes_));
    arena_.capacity = arena_bytes_;
    arena_.offset = 0;
}

void KokoroHipEngine::sgemm_tn(const float* W, const float* X, float* Y, int M, int N, int K, float beta) {
    // Row-major: Y [M, N] = X [M, K] @ W^T [K, N]  (W is row-major [N, K])
    const float alpha = 1.0f;
    BLAS_CHECK(rocblas_sgemm(
        blas_, rocblas_operation_transpose, rocblas_operation_none,
        N, M, K, &alpha, W, K, X, K, &beta, Y, N));
}

void KokoroHipEngine::hgemm_tn_f16out(const uint16_t* W, const uint16_t* X, uint16_t* Y, int M, int N, int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    BLAS_CHECK(rocblas_gemm_ex(
        blas_, rocblas_operation_transpose, rocblas_operation_none,
        N, M, K, &alpha,
        W, rocblas_datatype_f16_r, K,
        X, rocblas_datatype_f16_r, K,
        &beta,
        Y, rocblas_datatype_f16_r, N,
        Y, rocblas_datatype_f16_r, N,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
}

void KokoroHipEngine::linear_forward(const LinearW& lin, const float* X, float* Y, int M) {
    sgemm_tn(lin.w, X, Y, M, lin.out_dim, lin.in_dim, 0.0f);
    if (lin.b) {
        launch_add_bias(Y, lin.b, M, lin.out_dim, stream_);
    }
}

void KokoroHipEngine::conv1d_forward(const Conv1dW& c, const float* X, float* Y, int T_in, int T_out) {
    launch_fill_bias(Y, c.b, T_out, c.cout, stream_);
    const float alpha = 1.0f;
    const float beta = 1.0f;
    for (int ki = 0; ki < c.k; ++ki) {
        int offset = ki * c.dil - c.pad;
        int t_out_min = (offset >= 0) ? 0 : ((-offset + c.stride - 1) / c.stride);
        int max_num = T_in - 1 - offset;
        if (max_num < 0) continue;
        int t_out_max = std::min(T_out - 1, max_num / c.stride);
        int n_valid = t_out_max - t_out_min + 1;
        if (n_valid <= 0) continue;
        int t_in_start = t_out_min * c.stride + offset;
        const float* Wk = c.w + static_cast<size_t>(ki) * c.cout * c.cin;
        const float* Xk = X + static_cast<size_t>(t_in_start) * c.cin;
        float* Yk = Y + static_cast<size_t>(t_out_min) * c.cout;
        BLAS_CHECK(rocblas_sgemm(
            blas_, rocblas_operation_transpose, rocblas_operation_none,
            c.cout, n_valid, c.cin,
            &alpha,
            Wk, c.cin,
            Xk, c.cin * c.stride,
            &beta,
            Yk, c.cout));
    }
}

void KokoroHipEngine::conv1d_forward_batched(
    const Conv1dW& c, const float* X, float* Y, int B, int T_in, int T_out) {
    if (B == 1) {
        conv1d_forward(c, X, Y, T_in, T_out);
        return;
    }
    launch_fill_bias(Y, c.b, B * T_out, c.cout, stream_);
    const float alpha = 1.0f;
    const float beta = 1.0f;
    const rocblas_stride strideX = static_cast<rocblas_stride>(T_in) * c.cin;
    const rocblas_stride strideY = static_cast<rocblas_stride>(T_out) * c.cout;
    for (int ki = 0; ki < c.k; ++ki) {
        int offset = ki * c.dil - c.pad;
        int t_out_min = (offset >= 0) ? 0 : ((-offset + c.stride - 1) / c.stride);
        int max_num = T_in - 1 - offset;
        if (max_num < 0) continue;
        int t_out_max = std::min(T_out - 1, max_num / c.stride);
        int n_valid = t_out_max - t_out_min + 1;
        if (n_valid <= 0) continue;
        int t_in_start = t_out_min * c.stride + offset;
        const float* Wk = c.w + static_cast<size_t>(ki) * c.cout * c.cin;
        const float* Xk = X + static_cast<size_t>(t_in_start) * c.cin;
        float* Yk = Y + static_cast<size_t>(t_out_min) * c.cout;
        BLAS_CHECK(rocblas_sgemm_strided_batched(
            blas_, rocblas_operation_transpose, rocblas_operation_none,
            c.cout, n_valid, c.cin,
            &alpha,
            Wk, c.cin, 0,
            Xk, c.cin * c.stride, strideX,
            &beta,
            Yk, c.cout, strideY,
            B));
    }
}

void KokoroHipEngine::convt1d_forward(const ConvT1dW& c, const float* X, float* Y, int T_in, int T_out) {
    ArenaScope scope(arena_);
    float* gemm_out = arena_.alloc_f32(static_cast<size_t>(T_in) * c.k * c.cout);
    sgemm_tn(c.w, X, gemm_out, T_in, c.k * c.cout, c.cin, 0.0f);
    launch_convt1d_col2im_tc(gemm_out, c.b, Y, T_in, T_out, c.k, c.stride, c.pad, c.cout, stream_);
}

void KokoroHipEngine::convt1d_forward_f16(
    const ConvT1dW& c, const uint16_t* X_f16, uint16_t* Y_f16, int T_in, int T_out) {
    ArenaScope scope(arena_);
    const int N_out = c.k * c.cout;
    uint16_t* gemm_out = arena_.alloc_f16(static_cast<size_t>(T_in) * N_out);
    if ((c.cin % 64) == 0 && (N_out % 128) == 0) {
        launch_conv1d_wmma_f16_to_f16(
            X_f16, c.w_f16, nullptr, gemm_out, nullptr, nullptr,
            T_in, c.cin, N_out, 1, 1, 0, false, stream_);
    } else {
        hgemm_tn_f16out(c.w_f16, X_f16, gemm_out, T_in, N_out, c.cin);
    }
    launch_convt1d_col2im_tc_f16(gemm_out, c.b, Y_f16, T_in, T_out, c.k, c.stride, c.pad, c.cout, stream_);
}

void KokoroHipEngine::bilstm_forward(
    const BiLstmW& lstm, const float* X, float* Y, const int32_t* d_lengths, int B, int L) {
    ArenaScope scope(arena_);
    const int H = lstm.hidden;
    const int H4 = 4 * H;
    float* proj_x_f = arena_.alloc_f32(static_cast<size_t>(B) * L * H4);
    float* proj_x_r = arena_.alloc_f32(static_cast<size_t>(B) * L * H4);
    sgemm_tn(lstm.w_ih_f, X, proj_x_f, B * L, H4, lstm.in_dim, 0.0f);
    sgemm_tn(lstm.w_ih_r, X, proj_x_r, B * L, H4, lstm.in_dim, 0.0f);
    launch_bilstm_persistent_h256(
        proj_x_f, proj_x_r, lstm.w_hh_T_f, lstm.w_hh_T_r,
        lstm.b_f, lstm.b_r, Y, d_lengths, B, L, stream_);
}

void KokoroHipEngine::adain_resblk_forward(
    const AdainResBlkW& blk, const float* X, const float* style, float* out, int T) {
    ArenaScope scope(arena_);
    const int T_out = blk.upsample ? (2 * T) : T;
    const int gt1 = std::min(64, std::max(1, (T + 127) / 128));
    const int gt_wmma = (T_out + 63) / 64;
    const int max_c = std::max(blk.dim_in, blk.dim_out);
    float* psum1 = arena_.alloc_f32(static_cast<size_t>(gt1 + 1) * blk.dim_in);
    float* psq1 = arena_.alloc_f32(static_cast<size_t>(gt1 + 1) * blk.dim_in);
    float* psum2 = arena_.alloc_f32(static_cast<size_t>(gt_wmma + 1) * blk.dim_out);
    float* psq2 = arena_.alloc_f32(static_cast<size_t>(gt_wmma + 1) * blk.dim_out);
    float* gb = arena_.alloc_f32(static_cast<size_t>(2) * max_c);

    // 1. norm1 + LeakyReLU(0.2) (+ optional depthwise pool 2x) -> FP16 padded [T_out, conv1.cin_pad]
    launch_style_fc_bias(blk.norm1_fc.w, style, blk.norm1_fc.b, gb, blk.norm1_fc.out_dim, blk.norm1_fc.in_dim, stream_);
    launch_adain1d_stats(X, psum1, psq1, T, blk.dim_in, gt1, stream_);
    uint16_t* t_c1_in = arena_.alloc_f16(static_cast<size_t>(T_out) * blk.conv1.cin_pad);
    if (!blk.upsample) {
        launch_adain1d_finalize_apply_f32_to_f16(
            X, psum1, psq1, gb, nullptr, t_c1_in, T, blk.dim_in, blk.conv1.cin_pad, gt1, 1e-5f, 1, stream_);
    } else {
        ArenaScope pool_scope(arena_);
        float* t1 = arena_.alloc_f32(static_cast<size_t>(T) * blk.dim_in);
        launch_adain1d_finalize_apply(X, psum1, psq1, gb, nullptr, t1, T, blk.dim_in, gt1, 1e-5f, 1, stream_);
        launch_depthwise_convt1d_2x_k3_to_f16(
            t1, blk.pool_w, blk.pool_b, t_c1_in, T, blk.dim_in, blk.conv1.cin_pad, stream_);
    }

    // 2. conv1 (WMMA FP16 -> FP16 + epilogue stats for norm2)
    uint16_t* t_c1 = arena_.alloc_f16(static_cast<size_t>(T_out) * blk.dim_out);
    launch_conv1d_wmma_f16_to_f16(
        t_c1_in, blk.conv1.w_f16, blk.conv1.b, t_c1, psum2, psq2,
        T_out, blk.conv1.cin_pad, blk.dim_out, blk.conv1.k, blk.conv1.dil, blk.conv1.pad, false, stream_);

    // 3. norm2 + LeakyReLU(0.2) -> FP16 [T_out, conv2.cin_pad]
    launch_style_fc_bias(blk.norm2_fc.w, style, blk.norm2_fc.b, gb, blk.norm2_fc.out_dim, blk.norm2_fc.in_dim, stream_);
    uint16_t* t_n2 = arena_.alloc_f16(static_cast<size_t>(T_out) * blk.conv2.cin_pad);
    launch_adain1d_finalize_apply_f16_to_f16(
        t_c1, psum2, psq2, gb, nullptr, t_n2, T_out, blk.dim_out, blk.conv2.cin_pad, gt_wmma, 1e-5f, 1, stream_);

    // 4. conv2 (WMMA FP16 -> FP32) -> res
    float* res = arena_.alloc_f32(static_cast<size_t>(T_out) * blk.dim_out);
    launch_conv1d_wmma_f16_to_f32(
        t_n2, blk.conv2.w_f16, blk.conv2.b, res,
        T_out, blk.conv2.cin_pad, blk.dim_out, blk.conv2.k, blk.conv2.dil, blk.conv2.pad, stream_);

    // 5. shortcut (FP32)
    const float* sc = X;
    if (blk.upsample) {
        float* x_up = arena_.alloc_f32(static_cast<size_t>(T_out) * blk.dim_in);
        launch_upsample_nearest_2x(X, x_up, T, blk.dim_in, stream_);
        sc = x_up;
    }
    if (blk.learned_sc) {
        ArenaScope sc_scope(arena_);
        uint16_t* sc_f16 = arena_.alloc_f16(static_cast<size_t>(T_out) * blk.conv1x1.cin_pad);
        launch_f32_to_f16_pad(sc, sc_f16, T_out, blk.dim_in, blk.conv1x1.cin_pad, stream_);
        float* sc_proj = arena_.alloc_f32(static_cast<size_t>(T_out) * blk.dim_out);
        launch_conv1d_wmma_f16_to_f32(
            sc_f16, blk.conv1x1.w_f16, nullptr, sc_proj,
            T_out, blk.conv1x1.cin_pad, blk.dim_out, 1, 1, 0, stream_);
        launch_add_rsqrt2(res, sc_proj, out, T_out * blk.dim_out, stream_);
    } else {
        launch_add_rsqrt2(res, sc, out, T_out * blk.dim_out, stream_);
    }
}

void KokoroHipEngine::adain_resblock1_forward_f16(
    const AdaINResBlock1W& blk, const uint16_t* X_f16, const float* style, uint16_t* out_f16, int T,
    const float* init_psum, const float* init_psq, int init_grid_t) {
    ArenaScope scope(arena_);
    const int C = blk.channels;
    const size_t N = static_cast<size_t>(T) * C;
    HIP_CHECK(hipMemcpyAsync(out_f16, X_f16, N * sizeof(uint16_t), hipMemcpyDeviceToDevice, stream_));

    const int gt_wmma = (T + 63) / 64;
    float* psum = arena_.alloc_f32(static_cast<size_t>(gt_wmma + 1) * C);
    float* psq = arena_.alloc_f32(static_cast<size_t>(gt_wmma + 1) * C);
    float* gb = arena_.alloc_f32(static_cast<size_t>(2) * C);
    uint16_t* xt1 = arena_.alloc_f16(N);
    uint16_t* xt2 = arena_.alloc_f16(N);

    const float* cur_psum = init_psum;
    const float* cur_psq = init_psq;
    int cur_gt = init_grid_t;
    if (!cur_psum || !cur_psq) {
        cur_gt = std::min(64, std::max(1, (T + 511) / 512));
        launch_adain1d_stats_f16(out_f16, psum, psq, T, C, cur_gt, stream_);
        cur_psum = psum;
        cur_psq = psq;
    }

    for (int j = 0; j < 3; ++j) {
        // adain1 + snake1 -> xt1 (FP16)
        launch_style_fc_bias(blk.adain1[j].w, style, blk.adain1[j].b, gb, blk.adain1[j].out_dim, blk.adain1[j].in_dim, stream_);
        launch_adain1d_finalize_apply_f16_to_f16(
            out_f16, cur_psum, cur_psq, gb, blk.alpha1[j], xt1, T, C, C, cur_gt, 1e-5f, 2, stream_);

        // convs1[j] (WMMA FP16 -> xt2 FP16 + epilogue stats in psum/psq)
        launch_conv1d_wmma_f16_to_f16(
            xt1, blk.convs1[j].w_f16, blk.convs1[j].b, xt2, psum, psq,
            T, C, C, blk.convs1[j].k, blk.convs1[j].dil, blk.convs1[j].pad, false, stream_);

        // adain2 + snake2 -> xt1 (FP16)
        launch_style_fc_bias(blk.adain2[j].w, style, blk.adain2[j].b, gb, blk.adain2[j].out_dim, blk.adain2[j].in_dim, stream_);
        launch_adain1d_finalize_apply_f16_to_f16(
            xt2, psum, psq, gb, blk.alpha2[j], xt1, T, C, C, gt_wmma, 1e-5f, 2, stream_);

        // convs2[j] (WMMA FP16 + fused residual add onto out_f16 + epilogue stats for next j)
        const bool need_next_stats = (j < 2);
        launch_conv1d_wmma_f16_to_f16(
            xt1, blk.convs2[j].w_f16, blk.convs2[j].b, out_f16,
            need_next_stats ? psum : nullptr, need_next_stats ? psq : nullptr,
            T, C, C, blk.convs2[j].k, blk.convs2[j].dil, blk.convs2[j].pad, true, stream_);
        cur_psum = psum;
        cur_psq = psq;
        cur_gt = gt_wmma;
    }
}

void KokoroHipEngine::run_bert(const int32_t* d_ids, const int32_t* d_lens, float* d_out, int B, int L) {
    ArenaScope scope(arena_);
    constexpr int D_emb = 128;
    constexpr int D = 768;
    constexpr int H = 12;
    constexpr int Dh = 64;
    constexpr int Dff = 2048;
    constexpr float kEps = 1e-12f;

    float* emb = arena_.alloc_f32(static_cast<size_t>(B) * L * D_emb);
    launch_albert_embed_ln(d_ids, bert_word_emb_, bert_pos_emb_, bert_tok_type_emb0_,
                           bert_emb_ln_w_, bert_emb_ln_b_, emb, B, L, kEps, stream_);
    linear_forward(bert_map_in_, emb, d_out, B * L);

    float* qkv_lin = arena_.alloc_f32(static_cast<size_t>(B) * L * (3 * D));
    float* Q = arena_.alloc_f32(static_cast<size_t>(B) * H * L * Dh);
    float* K = arena_.alloc_f32(static_cast<size_t>(B) * H * L * Dh);
    float* V = arena_.alloc_f32(static_cast<size_t>(B) * H * L * Dh);
    float* scores = arena_.alloc_f32(static_cast<size_t>(B) * H * L * L);
    float* ctx_h = arena_.alloc_f32(static_cast<size_t>(B) * H * L * Dh);
    float* ctx = arena_.alloc_f32(static_cast<size_t>(B) * L * D);
    float* attn_out = arena_.alloc_f32(static_cast<size_t>(B) * L * D);
    float* h_mid = arena_.alloc_f32(static_cast<size_t>(B) * L * D);
    float* ffn_mid = arena_.alloc_f32(static_cast<size_t>(B) * L * Dff);
    float* ffn_out = arena_.alloc_f32(static_cast<size_t>(B) * L * D);
    uint16_t* x_f16 = arena_.alloc_f16(static_cast<size_t>(B) * L * Dff);

    const float alpha = 1.0f, beta = 0.0f;
    const int batch_heads = B * H;
    const int BL = B * L;

    for (int layer = 0; layer < 12; ++layer) {
        launch_f32_to_f16(d_out, x_f16, static_cast<size_t>(BL) * D, stream_);
        launch_conv1d_wmma_f16_to_f32(x_f16, bert_qkv_.w_f16, nullptr, qkv_lin, BL, D, 3 * D, 1, 1, 0, stream_);
        launch_qkv_split_heads_fused(qkv_lin, bert_qkv_.b, Q, K, V, B, L, H, Dh, stream_);

        // scores[bh, L, L] = Q[bh, L, Dh] @ K[bh, L, Dh]^T
        BLAS_CHECK(rocblas_sgemm_strided_batched(
            blas_, rocblas_operation_transpose, rocblas_operation_none,
            L, L, Dh, &alpha,
            K, Dh, static_cast<rocblas_stride>(L * Dh),
            Q, Dh, static_cast<rocblas_stride>(L * Dh),
            &beta,
            scores, L, static_cast<rocblas_stride>(L * L),
            batch_heads));

        launch_attn_scale_mask_softmax(scores, d_lens, B, H, L, 1.0f / 8.0f, stream_);

        // ctx_h[bh, L, Dh] = scores[bh, L, L] @ V[bh, L, Dh]
        BLAS_CHECK(rocblas_sgemm_strided_batched(
            blas_, rocblas_operation_none, rocblas_operation_none,
            Dh, L, L, &alpha,
            V, Dh, static_cast<rocblas_stride>(L * Dh),
            scores, L, static_cast<rocblas_stride>(L * L),
            &beta,
            ctx_h, Dh, static_cast<rocblas_stride>(L * Dh),
            batch_heads));

        launch_attn_merge_heads(ctx_h, ctx, B, L, H, Dh, stream_);
        launch_f32_to_f16(ctx, x_f16, static_cast<size_t>(BL) * D, stream_);
        launch_conv1d_wmma_f16_to_f32(x_f16, bert_attn_dense_.w_f16, nullptr, attn_out, BL, D, D, 1, 1, 0, stream_);
        launch_add_bias_residual_ln(
            attn_out, d_out, bert_attn_dense_.b, bert_attn_ln_w_, bert_attn_ln_b_,
            h_mid, BL, D, kEps, stream_);

        launch_f32_to_f16(h_mid, x_f16, static_cast<size_t>(BL) * D, stream_);
        launch_conv1d_wmma_f16_to_f32(x_f16, bert_ffn_.w_f16, nullptr, ffn_mid, BL, D, Dff, 1, 1, 0, stream_);
        launch_add_bias_gelu_new(ffn_mid, bert_ffn_.b, BL, Dff, stream_);

        launch_f32_to_f16(ffn_mid, x_f16, static_cast<size_t>(BL) * Dff, stream_);
        launch_conv1d_wmma_f16_to_f32(x_f16, bert_ffn_out_.w_f16, nullptr, ffn_out, BL, Dff, D, 1, 1, 0, stream_);
        launch_add_bias_residual_ln(
            ffn_out, h_mid, bert_ffn_out_.b, bert_full_ln_w_, bert_full_ln_b_,
            d_out, BL, D, kEps, stream_);
    }
}

void KokoroHipEngine::run_text_encoder(const int32_t* d_ids, const int32_t* d_lens, float* d_out, int B, int L) {
    ArenaScope scope(arena_);
    constexpr int C = 512;
    float* buf_a = arena_.alloc_f32(static_cast<size_t>(B) * L * C);
    float* buf_b = arena_.alloc_f32(static_cast<size_t>(B) * L * C);
    launch_embed_masked(d_ids, d_lens, te_emb_, buf_a, B, L, C, stream_);

    for (int i = 0; i < 3; ++i) {
        conv1d_forward_batched(te_cnn_[i], buf_a, buf_b, B, L, L);
        launch_ln_leaky_mask(buf_b, te_ln_g_[i], te_ln_b_[i], d_lens, B, L, C, 1e-5f, 0.2f, stream_);
        std::swap(buf_a, buf_b);
    }

    bilstm_forward(te_lstm_, buf_a, d_out, d_lens, B, L);
    if (d_lens) {
        launch_zero_mask_btc(d_out, d_lens, B, L, C, stream_);
    }
}

std::vector<float> KokoroHipEngine::synthesize_one(
    const std::vector<int32_t>& input_ids,
    const float* style256,
    float speed,
    uint64_t seed,
    DebugCapture* dbg,
    StageProfile* prof) {
    ArenaScope scope(arena_);
    const int B = 1;
    const int L = static_cast<int>(input_ids.size());
    if (L <= 0 || L > 512) {
        throw std::runtime_error("input_ids length out of range [1..512]: " + std::to_string(L));
    }
    auto t_mark = [&]() -> std::chrono::steady_clock::time_point {
        if (prof) HIP_CHECK(hipStreamSynchronize(stream_));
        return std::chrono::steady_clock::now();
    };
    auto t_add = [&](double& dst, std::chrono::steady_clock::time_point& prev) {
        if (!prof) return;
        HIP_CHECK(hipStreamSynchronize(stream_));
        auto now = std::chrono::steady_clock::now();
        dst += std::chrono::duration<double, std::milli>(now - prev).count();
        prev = now;
    };
    if (prof) ++prof->calls;

    // Upload inputs
    int32_t* d_ids = arena_.alloc_i32(L);
    int32_t* d_lens = arena_.alloc_i32(1);
    float* d_style = arena_.alloc_f32(256);
    HIP_CHECK(hipMemcpyAsync(d_ids, input_ids.data(), L * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_lens, &L, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_style, style256, 256 * sizeof(float), hipMemcpyHostToDevice, stream_));
    const float* s_dec = d_style;
    const float* s_pred = d_style + 128;

    auto tp = t_mark();

    // 1. PL-BERT + bert_encoder
    float* bert_dur = arena_.alloc_f32(static_cast<size_t>(L) * 768);
    run_bert(d_ids, d_lens, bert_dur, B, L);
    if (dbg) dbg->bert_dur = download_flat(bert_dur, static_cast<size_t>(L) * 768, stream_);

    float* d_en = arena_.alloc_f32(static_cast<size_t>(L) * 512);  // [L, 512]
    linear_forward(bert_encoder_proj_, bert_dur, d_en, L);
    if (dbg) dbg->d_en = download_tc_as_ct(d_en, L, 512, stream_);
    if (prof) t_add(prof->bert_ms, tp);

    // 2. DurationEncoder: 3x (BiLSTM(640->512) -> AdaLayerNorm(512) + concat(style))
    float* d_cur = arena_.alloc_f32(static_cast<size_t>(L) * 640);
    float* d_lstm_out = arena_.alloc_f32(static_cast<size_t>(L) * 512);
    float* gb_adaln = arena_.alloc_f32(1024);
    launch_concat_style_masked(d_en, s_pred, d_lens, d_cur, B, L, 512, 128, stream_);
    for (int i = 0; i < 3; ++i) {
        bilstm_forward(pred_dur_lstm_[i], d_cur, d_lstm_out, d_lens, B, L);
        linear_forward(pred_dur_adaln_[i], s_pred, gb_adaln, 1);
        launch_adaln_concat_style_masked(d_lstm_out, s_pred, gb_adaln, d_lens, d_cur, B, L, 512, 128, 1e-5f, stream_);
    }
    if (dbg) dbg->d = download_flat(d_cur, static_cast<size_t>(L) * 640, stream_);
    if (prof) t_add(prof->dur_enc_ms, tp);

    // 3. predictor.lstm + duration_proj -> pred_dur
    float* dur_h = arena_.alloc_f32(static_cast<size_t>(L) * 512);
    float* dur_logits = arena_.alloc_f32(static_cast<size_t>(L) * 50);
    float* dur_sum_d = arena_.alloc_f32(L);
    bilstm_forward(pred_lstm_, d_cur, dur_h, d_lens, B, L);
    linear_forward(pred_dur_proj_, dur_h, dur_logits, L);
    launch_duration_sum(dur_logits, d_lens, dur_sum_d, B, L, 50, speed, stream_);
    if (dbg) dbg->dur_logits = download_flat(dur_logits, static_cast<size_t>(L) * 50, stream_);

    std::vector<float> dur_sum_h(L);
    HIP_CHECK(hipMemcpyAsync(dur_sum_h.data(), dur_sum_d, L * sizeof(float), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    if (prof) t_add(prof->dur_lstm_ms, tp);

    // PyTorch torch.round uses round-half-to-even (std::nearbyintf with FE_TONEAREST)
    std::vector<int32_t> pred_dur(L);
    std::vector<int32_t> align_indices;
    align_indices.reserve(L * 4);
    for (int i = 0; i < L; ++i) {
        int32_t dval = static_cast<int32_t>(std::nearbyintf(dur_sum_h[i]));
        if (dval < 1) dval = 1;
        pred_dur[i] = dval;
        for (int k = 0; k < dval; ++k) align_indices.push_back(i);
    }
    if (dbg) dbg->pred_dur = pred_dur;
    const int T_frames = static_cast<int>(align_indices.size());

    int32_t* d_align = arena_.alloc_i32(T_frames);
    HIP_CHECK(hipMemcpyAsync(d_align, align_indices.data(), T_frames * sizeof(int32_t), hipMemcpyHostToDevice, stream_));

    // 4. Align d -> en [T_frames, 640], run shared BiLSTM + F0 & N stacks
    float* en = arena_.alloc_f32(static_cast<size_t>(T_frames) * 640);
    launch_align_gather(d_cur, d_align, en, T_frames, 640, stream_);
    if (dbg) dbg->en = download_tc_as_ct(en, T_frames, 640, stream_);

    float* shared_out = arena_.alloc_f32(static_cast<size_t>(T_frames) * 512);
    int32_t* d_tframes = arena_.alloc_i32(1);
    HIP_CHECK(hipMemcpyAsync(d_tframes, &T_frames, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
    bilstm_forward(pred_shared_, en, shared_out, d_tframes, 1, T_frames);
    if (dbg) dbg->shared_out = download_flat(shared_out, static_cast<size_t>(T_frames) * 512, stream_);
    if (prof) t_add(prof->shared_lstm_ms, tp);

    // 5. TextEncoder -> t_en [L, 512]
    float* t_en = arena_.alloc_f32(static_cast<size_t>(L) * 512);
    run_text_encoder(d_ids, d_lens, t_en, B, L);
    if (dbg) dbg->t_en = download_tc_as_ct(t_en, L, 512, stream_);
    if (prof) t_add(prof->text_enc_ms, tp);

    return run_vocoder_one(shared_out, t_en, d_align, s_dec, s_pred, T_frames, seed, dbg, prof);
}

std::vector<float> KokoroHipEngine::run_vocoder_one(
    const float* shared_out,
    const float* t_en,
    const int32_t* d_align,
    const float* s_dec,
    const float* s_pred,
    int T_frames,
    uint64_t seed,
    DebugCapture* dbg,
    StageProfile* prof) {
    ArenaScope scope(arena_);
    auto t_mark = [&]() -> std::chrono::steady_clock::time_point {
        if (prof) HIP_CHECK(hipStreamSynchronize(stream_));
        return std::chrono::steady_clock::now();
    };
    auto t_add = [&](double& dst, std::chrono::steady_clock::time_point& prev) {
        if (!prof) return;
        HIP_CHECK(hipStreamSynchronize(stream_));
        auto now = std::chrono::steady_clock::now();
        dst += std::chrono::duration<double, std::milli>(now - prev).count();
        prev = now;
    };
    auto tp = t_mark();

    const int T2 = 2 * T_frames;
    float* f0_pred = arena_.alloc_f32(T2);
    float* n_pred = arena_.alloc_f32(T2);
    {
        ArenaScope f0n_scope(arena_);
        float* b0 = arena_.alloc_f32(static_cast<size_t>(T_frames) * 512);
        float* b1 = arena_.alloc_f32(static_cast<size_t>(T2) * 256);
        float* b2 = arena_.alloc_f32(static_cast<size_t>(T2) * 256);

        adain_resblk_forward(pred_f0_[0], shared_out, s_pred, b0, T_frames);
        adain_resblk_forward(pred_f0_[1], b0, s_pred, b1, T_frames);
        adain_resblk_forward(pred_f0_[2], b1, s_pred, b2, T2);
        conv1d_forward(pred_f0_proj_, b2, f0_pred, T2, T2);

        adain_resblk_forward(pred_n_[0], shared_out, s_pred, b0, T_frames);
        adain_resblk_forward(pred_n_[1], b0, s_pred, b1, T_frames);
        adain_resblk_forward(pred_n_[2], b1, s_pred, b2, T2);
        conv1d_forward(pred_n_proj_, b2, n_pred, T2, T2);
    }
    if (dbg) {
        dbg->F0_pred = download_flat(f0_pred, T2, stream_);
        dbg->N_pred = download_flat(n_pred, T2, stream_);
    }
    if (prof) t_add(prof->f0n_ms, tp);

    // 6. Decoder body (align t_en -> asr, F0_conv, N_conv, encode, asr_res, decode[0..3])
    float* dec_out = arena_.alloc_f32(static_cast<size_t>(T2) * 512);
    {
        ArenaScope dec_scope(arena_);
        float* asr = arena_.alloc_f32(static_cast<size_t>(T_frames) * 512);
        launch_align_gather(t_en, d_align, asr, T_frames, 512, stream_);
        if (dbg) dbg->asr = download_tc_as_ct(asr, T_frames, 512, stream_);

        float* f0_c = arena_.alloc_f32(T_frames);
        float* n_c = arena_.alloc_f32(T_frames);
        conv1d_forward(dec_f0_conv_, f0_pred, f0_c, T2, T_frames);
        conv1d_forward(dec_n_conv_, n_pred, n_c, T2, T_frames);

        float* enc_in = arena_.alloc_f32(static_cast<size_t>(T_frames) * 514);
        launch_concat_channels_3(asr, 512, f0_c, 1, n_c, 1, enc_in, T_frames, stream_);

        float* x = arena_.alloc_f32(static_cast<size_t>(T_frames) * 1024);
        adain_resblk_forward(dec_encode_, enc_in, s_dec, x, T_frames);
        if (dbg) dbg->dec_encode = download_tc_as_ct(x, T_frames, 1024, stream_);

        float* asr_res = arena_.alloc_f32(static_cast<size_t>(T_frames) * 64);
        conv1d_forward(dec_asr_res_, asr, asr_res, T_frames, T_frames);

        float* dec_cat = arena_.alloc_f32(static_cast<size_t>(T_frames) * 1090);
        float* x_next = arena_.alloc_f32(static_cast<size_t>(T_frames) * 1024);
        for (int i = 0; i < 3; ++i) {
            launch_concat_channels_4(x, 1024, asr_res, 64, f0_c, 1, n_c, 1, dec_cat, T_frames, stream_);
            adain_resblk_forward(dec_decode_[i], dec_cat, s_dec, x_next, T_frames);
            std::swap(x, x_next);
        }
        launch_concat_channels_4(x, 1024, asr_res, 64, f0_c, 1, n_c, 1, dec_cat, T_frames, stream_);
        adain_resblk_forward(dec_decode_[3], dec_cat, s_dec, dec_out, T_frames);
    }
    if (dbg) dbg->dec_decode3 = download_tc_as_ct(dec_out, T2, 512, stream_);
    if (prof) t_add(prof->dec_body_ms, tp);

    // 7. Generator: SineGen + m_source + STFT(20, 5)
    const int L_high = T2 * 300;
    const int T_har = L_high / 5 + 1;
    float* har = arena_.alloc_f32(static_cast<size_t>(T_har) * 22);
    {
        ArenaScope har_scope(arena_);
        float* rand_ini = arena_.alloc_f32(9);
        float* sine_noise = arena_.alloc_f32(static_cast<size_t>(L_high) * 9);
        if (dbg && dbg->inject_rand_ini && dbg->inject_sine_noise && dbg->inject_L_high == L_high) {
            HIP_CHECK(hipMemcpyAsync(rand_ini, dbg->inject_rand_ini, 9 * sizeof(float), hipMemcpyHostToDevice, stream_));
            HIP_CHECK(hipMemcpyAsync(sine_noise, dbg->inject_sine_noise, static_cast<size_t>(L_high) * 9 * sizeof(float), hipMemcpyHostToDevice, stream_));
        } else {
            launch_fill_philox_noise(rand_ini, sine_noise, L_high, seed, stream_);
        }
        float* rad_low = arena_.alloc_f32(static_cast<size_t>(T2) * 9);
        float* phase_low = arena_.alloc_f32(static_cast<size_t>(T2) * 9);
        float* har_source = arena_.alloc_f32(L_high);
        launch_sinegen_msource(f0_pred, rand_ini, sine_noise, gen_msource_w_, gen_msource_b_,
                               rad_low, phase_low, har_source, T2, 300, stream_);
        if (dbg) dbg->har_source = download_flat(har_source, L_high, stream_);
        launch_stft20_hop5(har_source, har, L_high, T_har, stream_);
    }
    if (dbg) dbg->har = download_tc_as_ct(har, T_har, 22, stream_);
    if (prof) t_add(prof->har_stft_ms, tp);

    // 8. Generator Stage 0 (512 -> 256, T2 -> 10*T2 = 20*T_frames) in FP16 + WMMA
    const int T_s0 = T2 * 10;
    uint16_t* x_s0 = arena_.alloc_f16(static_cast<size_t>(T_s0) * 256);
    {
        ArenaScope s0_scope(arena_);
        uint16_t* dec_out_f16 = arena_.alloc_f16(static_cast<size_t>(T2) * 512);
        launch_leaky_relu_f32_to_f16(dec_out, dec_out_f16, static_cast<size_t>(T2) * 512, 0.1f, stream_);
        uint16_t* x_up = arena_.alloc_f16(static_cast<size_t>(T_s0) * 256);
        convt1d_forward_f16(gen_ups_[0], dec_out_f16, x_up, T2, T_s0);

        {
            ArenaScope ns_scope(arena_);
            uint16_t* ns0 = arena_.alloc_f16(static_cast<size_t>(T_s0) * 256);
            launch_conv1d_small_cin_f32_to_f16(
                har, gen_noise_convs_[0].w, gen_noise_convs_[0].b, ns0,
                T_har, T_s0, 22, 256, gen_noise_convs_[0].k, gen_noise_convs_[0].stride, gen_noise_convs_[0].pad, stream_);
            uint16_t* ns0_res = arena_.alloc_f16(static_cast<size_t>(T_s0) * 256);
            adain_resblock1_forward_f16(gen_noise_res_[0], ns0, s_dec, ns0_res, T_s0);
            launch_add_f16_inplace(x_up, ns0_res, static_cast<size_t>(T_s0) * 256, stream_);
        }

        const int gt_s0 = std::min(64, std::max(1, (T_s0 + 511) / 512));
        float* s0_psum = arena_.alloc_f32(static_cast<size_t>(gt_s0 + 1) * 256);
        float* s0_psq = arena_.alloc_f32(static_cast<size_t>(gt_s0 + 1) * 256);
        launch_adain1d_stats_f16(x_up, s0_psum, s0_psq, T_s0, 256, gt_s0, stream_);

        uint16_t* rb_tmp = arena_.alloc_f16(static_cast<size_t>(T_s0) * 256);
        adain_resblock1_forward_f16(gen_resblocks_[0], x_up, s_dec, x_s0, T_s0, s0_psum, s0_psq, gt_s0);
        adain_resblock1_forward_f16(gen_resblocks_[1], x_up, s_dec, rb_tmp, T_s0, s0_psum, s0_psq, gt_s0);
        launch_add_f16_inplace(x_s0, rb_tmp, static_cast<size_t>(T_s0) * 256, stream_);
        adain_resblock1_forward_f16(gen_resblocks_[2], x_up, s_dec, rb_tmp, T_s0, s0_psum, s0_psq, gt_s0);
        launch_add_f16_inplace(x_s0, rb_tmp, static_cast<size_t>(T_s0) * 256, stream_);
        launch_scale_f16_inplace(x_s0, 1.0f / 3.0f, static_cast<size_t>(T_s0) * 256, stream_);
    }
    if (dbg) dbg->gen_stage0 = download_tc_f16_as_ct(x_s0, T_s0, 256, stream_);
    if (prof) t_add(prof->gen_s0_ms, tp);

    // 9. Generator Stage 1 (256 -> 128, T_s0 -> 6*T_s0 + 1 = T_har) in FP16 + WMMA
    const int T_s1_raw = T_s0 * 6;
    uint16_t* x_s1_f16 = arena_.alloc_f16(static_cast<size_t>(T_har) * 128);
    {
        ArenaScope s1_scope(arena_);
        launch_leaky_relu_f16_inplace(x_s0, static_cast<size_t>(T_s0) * 256, 0.1f, stream_);
        uint16_t* x_up = arena_.alloc_f16(static_cast<size_t>(T_har) * 128);
        {
            ArenaScope up_scope(arena_);
            uint16_t* x_up_raw = arena_.alloc_f16(static_cast<size_t>(T_s1_raw) * 128);
            convt1d_forward_f16(gen_ups_[1], x_s0, x_up_raw, T_s0, T_s1_raw);
            launch_reflect_pad_left1_f16(x_up_raw, x_up, T_s1_raw, 128, stream_);
        }

        {
            ArenaScope ns_scope(arena_);
            uint16_t* ns1 = arena_.alloc_f16(static_cast<size_t>(T_har) * 128);
            launch_conv1d_small_cin_f32_to_f16(
                har, gen_noise_convs_[1].w, gen_noise_convs_[1].b, ns1,
                T_har, T_har, 22, 128, gen_noise_convs_[1].k, gen_noise_convs_[1].stride, gen_noise_convs_[1].pad, stream_);
            uint16_t* ns1_res = arena_.alloc_f16(static_cast<size_t>(T_har) * 128);
            adain_resblock1_forward_f16(gen_noise_res_[1], ns1, s_dec, ns1_res, T_har);
            launch_add_f16_inplace(x_up, ns1_res, static_cast<size_t>(T_har) * 128, stream_);
        }

        const int gt_s1 = std::min(64, std::max(1, (T_har + 511) / 512));
        float* s1_psum = arena_.alloc_f32(static_cast<size_t>(gt_s1 + 1) * 128);
        float* s1_psq = arena_.alloc_f32(static_cast<size_t>(gt_s1 + 1) * 128);
        launch_adain1d_stats_f16(x_up, s1_psum, s1_psq, T_har, 128, gt_s1, stream_);

        uint16_t* rb_tmp = arena_.alloc_f16(static_cast<size_t>(T_har) * 128);
        adain_resblock1_forward_f16(gen_resblocks_[3], x_up, s_dec, x_s1_f16, T_har, s1_psum, s1_psq, gt_s1);
        adain_resblock1_forward_f16(gen_resblocks_[4], x_up, s_dec, rb_tmp, T_har, s1_psum, s1_psq, gt_s1);
        launch_add_f16_inplace(x_s1_f16, rb_tmp, static_cast<size_t>(T_har) * 128, stream_);
        adain_resblock1_forward_f16(gen_resblocks_[5], x_up, s_dec, rb_tmp, T_har, s1_psum, s1_psq, gt_s1);
        launch_add_f16_inplace(x_s1_f16, rb_tmp, static_cast<size_t>(T_har) * 128, stream_);
        launch_scale_f16_inplace(x_s1_f16, 1.0f / 3.0f, static_cast<size_t>(T_har) * 128, stream_);
    }
    if (dbg) dbg->gen_stage1 = download_tc_f16_as_ct(x_s1_f16, T_har, 128, stream_);
    if (prof) t_add(prof->gen_s1_ms, tp);

    // 10. Fused LeakyReLU(0.01) + WMMA conv_post (128->22, K=7) + on-GPU iSTFT(20, 5)
    float* gen_post = arena_.alloc_f32(static_cast<size_t>(T_har) * 22);
    launch_conv1d_wmma_post_f16_to_f32(
        x_s1_f16, gen_conv_post_.w_f16, gen_conv_post_.b, gen_post, T_har, gen_conv_post_.k, gen_conv_post_.pad, 0.01f, stream_);
    if (dbg) dbg->gen_post = download_tc_as_ct(gen_post, T_har, 22, stream_);

    const int L_audio = (T_har - 1) * 5;
    float* audio_d = arena_.alloc_f32(L_audio);
    launch_istft20_hop5(gen_post, audio_d, T_har, stream_);

    std::vector<float> audio = download_flat(audio_d, L_audio, stream_);
    if (dbg) dbg->audio = audio;
    if (prof) t_add(prof->post_istft_ms, tp);
    return audio;
}

std::vector<std::vector<float>> KokoroHipEngine::synthesize_batch(
    const std::vector<SynthRequest>& requests,
    int max_batch,
    StageProfile* prof) {
    const size_t N = requests.size();
    std::vector<std::vector<float>> outputs(N);
    if (N == 0) return outputs;
    if (max_batch <= 1 || N == 1) {
        for (size_t i = 0; i < N; ++i) {
            outputs[i] = synthesize_one(
                requests[i].input_ids, requests[i].style256, requests[i].speed, requests[i].seed, nullptr, prof);
        }
        return outputs;
    }

    // Sort request indices by input_ids length so batches have minimal padding waste
    std::vector<size_t> order(N);
    for (size_t i = 0; i < N; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return requests[a].input_ids.size() < requests[b].input_ids.size();
    });

    auto t_mark = [&]() -> std::chrono::steady_clock::time_point {
        if (prof) HIP_CHECK(hipStreamSynchronize(stream_));
        return std::chrono::steady_clock::now();
    };
    auto t_add = [&](double& dst, std::chrono::steady_clock::time_point& prev) {
        if (!prof) return;
        HIP_CHECK(hipStreamSynchronize(stream_));
        auto now = std::chrono::steady_clock::now();
        dst += std::chrono::duration<double, std::milli>(now - prev).count();
        prev = now;
    };

    for (size_t start = 0; start < N; ) {
        // Choose batch size adaptively based on utterance length so arena stays compact
        size_t first_len = requests[order[start]].input_ids.size();
        int eff_batch = max_batch;
        if (first_len > 380) eff_batch = std::min(eff_batch, 12);
        else if (first_len > 280) eff_batch = std::min(eff_batch, 20);
        const int B = static_cast<int>(std::min<size_t>(eff_batch, N - start));
        int L = 0;
        for (int b = 0; b < B; ++b) {
            int len = static_cast<int>(requests[order[start + b]].input_ids.size());
            if (len <= 0 || len > 512) {
                throw std::runtime_error("input_ids length out of range [1..512]: " + std::to_string(len));
            }
            L = std::max(L, len);
        }
        // If batch contains a very long tail item, shrink B cleanly
        if (L > 420 && B > 12) {
            eff_batch = 12;
        }
        const int B_use = static_cast<int>(std::min<size_t>(eff_batch, N - start));
        L = 0;
        for (int b = 0; b < B_use; ++b) {
            L = std::max(L, static_cast<int>(requests[order[start + b]].input_ids.size()));
        }
        const int B_cur = B_use;
        if (prof) prof->calls += B_cur;

        const int B_eff = B_cur;
        // (Use B_eff as B inside batch body)
        {
        const int B = B_eff;
        ArenaScope batch_scope(arena_);

        // Pack padded token IDs, lengths, and split styles [B, 128] each
        std::vector<int32_t> h_ids(static_cast<size_t>(B) * L, 0);
        std::vector<int32_t> h_lens(B, 0);
        std::vector<float> h_s_dec(static_cast<size_t>(B) * 128);
        std::vector<float> h_s_pred(static_cast<size_t>(B) * 128);
        for (int b = 0; b < B; ++b) {
            const auto& req = requests[order[start + b]];
            h_lens[b] = static_cast<int32_t>(req.input_ids.size());
            std::memcpy(h_ids.data() + static_cast<size_t>(b) * L, req.input_ids.data(),
                        req.input_ids.size() * sizeof(int32_t));
            std::memcpy(h_s_dec.data() + static_cast<size_t>(b) * 128, req.style256, 128 * sizeof(float));
            std::memcpy(h_s_pred.data() + static_cast<size_t>(b) * 128, req.style256 + 128, 128 * sizeof(float));
        }

        int32_t* d_ids = arena_.alloc_i32(static_cast<size_t>(B) * L);
        int32_t* d_lens = arena_.alloc_i32(B);
        float* d_s_dec = arena_.alloc_f32(static_cast<size_t>(B) * 128);
        float* d_s_pred = arena_.alloc_f32(static_cast<size_t>(B) * 128);
        HIP_CHECK(hipMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_s_dec, h_s_dec.data(), h_s_dec.size() * sizeof(float), hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_s_pred, h_s_pred.data(), h_s_pred.size() * sizeof(float), hipMemcpyHostToDevice, stream_));

        // Persistent buffers across frontend -> vocoder
        float* t_en = arena_.alloc_f32(static_cast<size_t>(B) * L * 512);
        float* d_cur = arena_.alloc_f32(static_cast<size_t>(B) * L * 640);

        auto tp = t_mark();

        // 1. PL-BERT + bert_encoder -> concat style -> d_cur [B, L, 640]
        {
            ArenaScope bert_scope(arena_);
            float* bert_dur = arena_.alloc_f32(static_cast<size_t>(B) * L * 768);
            // Cap attention scores buffer per micro-batch to ~80 MiB
            size_t score_bytes_per_item = static_cast<size_t>(12) * L * L * sizeof(float);
            int max_b_bert = std::max(1, static_cast<int>((80ull * 1024ull * 1024ull) / std::max<size_t>(1, score_bytes_per_item)));
            max_b_bert = std::min(B, max_b_bert);
            for (int b0 = 0; b0 < B; b0 += max_b_bert) {
                int bb = std::min(max_b_bert, B - b0);
                run_bert(d_ids + static_cast<size_t>(b0) * L, d_lens + b0,
                         bert_dur + static_cast<size_t>(b0) * L * 768, bb, L);
            }
            float* d_en = arena_.alloc_f32(static_cast<size_t>(B) * L * 512);
            linear_forward(bert_encoder_proj_, bert_dur, d_en, B * L);
            launch_concat_style_masked(d_en, d_s_pred, d_lens, d_cur, B, L, 512, 128, stream_);
        }
        if (prof) t_add(prof->bert_ms, tp);

        // 2. DurationEncoder (3x persistent BiLSTM + batched AdaLN)
        {
            ArenaScope dur_enc_scope(arena_);
            float* d_lstm_out = arena_.alloc_f32(static_cast<size_t>(B) * L * 512);
            float* gb_adaln = arena_.alloc_f32(static_cast<size_t>(B) * 1024);
            for (int i = 0; i < 3; ++i) {
                bilstm_forward(pred_dur_lstm_[i], d_cur, d_lstm_out, d_lens, B, L);
                linear_forward(pred_dur_adaln_[i], d_s_pred, gb_adaln, B);
                launch_adaln_concat_style_masked(d_lstm_out, d_s_pred, gb_adaln, d_lens, d_cur, B, L, 512, 128, 1e-5f, stream_);
            }
        }
        if (prof) t_add(prof->dur_enc_ms, tp);

        // 3. predictor.lstm + duration_proj -> dur_sum [B, L] (single D2H sync for whole batch!)
        std::vector<float> dur_sum_h(static_cast<size_t>(B) * L);
        {
            ArenaScope dur_scope(arena_);
            float* dur_h = arena_.alloc_f32(static_cast<size_t>(B) * L * 512);
            float* dur_logits = arena_.alloc_f32(static_cast<size_t>(B) * L * 50);
            float* dur_sum_d = arena_.alloc_f32(static_cast<size_t>(B) * L);
            bilstm_forward(pred_lstm_, d_cur, dur_h, d_lens, B, L);
            linear_forward(pred_dur_proj_, dur_h, dur_logits, B * L);
            launch_duration_sum(dur_logits, d_lens, dur_sum_d, B, L, 50, 1.0f, stream_);
            HIP_CHECK(hipMemcpyAsync(dur_sum_h.data(), dur_sum_d, dur_sum_h.size() * sizeof(float),
                                     hipMemcpyDeviceToHost, stream_));
            HIP_CHECK(hipStreamSynchronize(stream_));
        }
        if (prof) t_add(prof->dur_lstm_ms, tp);

        // 4. Batched TextEncoder -> t_en [B, L, 512]
        run_text_encoder(d_ids, d_lens, t_en, B, L);
        if (prof) t_add(prof->text_enc_ms, tp);

        // Build per-utterance alignment indices on host
        std::vector<int32_t> h_tframes(B, 0);
        std::vector<size_t> align_offsets(B, 0);
        std::vector<int32_t> h_align_flat;
        h_align_flat.reserve(static_cast<size_t>(B) * L * 3);
        int T_max = 0;
        for (int b = 0; b < B; ++b) {
            const auto& req = requests[order[start + b]];
            align_offsets[b] = h_align_flat.size();
            int len = h_lens[b];
            for (int i = 0; i < len; ++i) {
                float s = dur_sum_h[static_cast<size_t>(b) * L + i] / req.speed;
                int32_t dval = static_cast<int32_t>(std::nearbyintf(s));
                if (dval < 1) dval = 1;
                for (int k = 0; k < dval; ++k) h_align_flat.push_back(i);
            }
            int tf = static_cast<int>(h_align_flat.size() - align_offsets[b]);
            h_tframes[b] = tf;
            T_max = std::max(T_max, tf);
        }

        int32_t* d_align_flat = arena_.alloc_i32(h_align_flat.size());
        int32_t* d_tframes = arena_.alloc_i32(B);
        HIP_CHECK(hipMemcpyAsync(d_align_flat, h_align_flat.data(), h_align_flat.size() * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_tframes, h_tframes.data(), h_tframes.size() * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream_));

        // 5. Batched align + shared BiLSTM -> shared_out [B, T_max, 512]
        float* shared_out = arena_.alloc_f32(static_cast<size_t>(B) * T_max * 512);
        {
            ArenaScope sh_scope(arena_);
            float* en = arena_.alloc_f32(static_cast<size_t>(B) * T_max * 640);
            for (int b = 0; b < B; ++b) {
                launch_align_gather(
                    d_cur + static_cast<size_t>(b) * L * 640,
                    d_align_flat + align_offsets[b],
                    en + static_cast<size_t>(b) * T_max * 640,
                    h_tframes[b], 640, stream_);
            }
            // Sub-batch pred_shared_ if B * T_max * 1024 * 8 > ~100 MiB to keep arena under 384 MiB
            size_t proj_bytes_per_item = static_cast<size_t>(T_max) * 1024 * sizeof(float) * 2;
            int max_b_sh = std::max(1, static_cast<int>((100ull * 1024ull * 1024ull) / std::max<size_t>(1, proj_bytes_per_item)));
            max_b_sh = std::min(B, max_b_sh);
            for (int b0 = 0; b0 < B; b0 += max_b_sh) {
                int bb = std::min(max_b_sh, B - b0);
                bilstm_forward(pred_shared_,
                               en + static_cast<size_t>(b0) * T_max * 640,
                               shared_out + static_cast<size_t>(b0) * T_max * 512,
                               d_tframes + b0, bb, T_max);
            }
        }
        if (prof) t_add(prof->shared_lstm_ms, tp);

        // 6. Per-utterance Vocoder (F0/N + Decoder + Generator WMMA + on-GPU iSTFT)
        for (int b = 0; b < B; ++b) {
            size_t orig_idx = order[start + b];
            outputs[orig_idx] = run_vocoder_one(
                shared_out + static_cast<size_t>(b) * T_max * 512,
                t_en + static_cast<size_t>(b) * L * 512,
                d_align_flat + align_offsets[b],
                d_s_dec + static_cast<size_t>(b) * 128,
                d_s_pred + static_cast<size_t>(b) * 128,
                h_tframes[b],
                requests[orig_idx].seed,
                nullptr,
                prof);
        }
        }
        start += static_cast<size_t>(B_cur);
    }

    return outputs;
}

}  // namespace kokoro_hip
