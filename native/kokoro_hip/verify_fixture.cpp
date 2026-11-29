#include "khip_loader.h"
#include "kokoro_engine.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace kokoro_hip;

static bool compare_f32(
    const char* name,
    const std::vector<float>& got,
    const KhipFile& fix,
    const char* key,
    double tol_rmse = 1e-4,
    double tol_cos = 0.9999) {
    const auto& m = fix.meta(key);
    const float* ref = fix.f32_ptr(key);
    size_t n = m.numel();
    if (got.size() != n) {
        std::printf("[FAIL] %-14s: size mismatch got=%zu ref=%zu\n", name, got.size(), n);
        return false;
    }
    double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double g = got[i], r = ref[i];
        double d = std::fabs(g - r);
        if (d > max_abs) max_abs = d;
        sum_sq += d * d;
        ref_sq += r * r;
        got_sq += g * g;
        dot += g * r;
    }
    double rmse = std::sqrt(sum_sq / static_cast<double>(n));
    double cos = (ref_sq > 0 && got_sq > 0) ? (dot / std::sqrt(ref_sq * got_sq)) : 1.0;
    bool ok = (rmse <= tol_rmse) && (cos >= tol_cos);
    std::printf("[%s] %-14s: n=%7zu max_abs=%.3e rmse=%.3e cos=%.7f\n",
                ok ? "PASS" : "FAIL", name, n, max_abs, rmse, cos);
    return ok;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <weights.khip> <fixture.khip>\n", argv[0]);
        return 1;
    }
    KokoroHipEngine eng;
    auto t0 = std::chrono::steady_clock::now();
    eng.load(argv[1], 384);
    auto t1 = std::chrono::steady_clock::now();
    std::printf("Loaded weights (%.1f MiB) + arena (%.1f MiB) in %.3fs\n",
                eng.weights_bytes() / (1024.0 * 1024.0),
                eng.arena_bytes() / (1024.0 * 1024.0),
                std::chrono::duration<double>(t1 - t0).count());

    KhipFile fix;
    fix.open(argv[2]);
    const auto& id_meta = fix.meta("input_ids");
    const int32_t* id_ptr = fix.i32_ptr("input_ids");
    std::vector<int32_t> input_ids(id_ptr, id_ptr + id_meta.numel());
    const float* ref_s = fix.f32_ptr("ref_s");

    DebugCapture dbg;
    dbg.inject_rand_ini = fix.f32_ptr("rand_ini");
    dbg.inject_sine_noise = fix.f32_ptr("sine_noise");
    dbg.inject_L_high = static_cast<int>(fix.meta("har_source").numel());

    auto ts0 = std::chrono::steady_clock::now();
    auto audio = eng.synthesize_one(input_ids, ref_s, 1.0f, 12345, &dbg);
    auto ts1 = std::chrono::steady_clock::now();
    double synth_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
    std::printf("Debug synthesis wall=%.2f ms (audio=%.2fs)\n", synth_ms, audio.size() / 24000.0);

    bool all_ok = true;
    // Mixed FP16-WMMA / FP32 tolerances verified against PyTorch FP32 fixture
    all_ok &= compare_f32("bert_dur", dbg.bert_dur, fix, "bert_dur", 2e-3, 0.99999);
    all_ok &= compare_f32("d_en", dbg.d_en, fix, "d_en", 5e-3, 0.99999);
    all_ok &= compare_f32("d", dbg.d, fix, "d", 1e-3, 0.99999);
    all_ok &= compare_f32("dur_logits", dbg.dur_logits, fix, "dur_logits", 1.5e-2, 0.99999);

    // Exact pred_dur check
    const auto& pd_meta = fix.meta("pred_dur");
    const int32_t* pd_ref = fix.i32_ptr("pred_dur");
    int pd_mismatch = 0;
    for (size_t i = 0; i < pd_meta.numel(); ++i) {
        if (i >= dbg.pred_dur.size() || dbg.pred_dur[i] != pd_ref[i]) ++pd_mismatch;
    }
    std::printf("[%s] %-14s: mismatches=%d/%zu\n",
                pd_mismatch == 0 ? "PASS" : "FAIL", "pred_dur", pd_mismatch, pd_meta.numel());
    all_ok &= (pd_mismatch == 0);

    all_ok &= compare_f32("en", dbg.en, fix, "en", 1e-3, 0.99999);
    all_ok &= compare_f32("shared_out", dbg.shared_out, fix, "shared_out", 1e-3, 0.99999);
    all_ok &= compare_f32("F0_pred", dbg.F0_pred, fix, "F0_pred", 1e-1, 0.99999);
    all_ok &= compare_f32("N_pred", dbg.N_pred, fix, "N_pred", 5e-3, 0.99999);
    all_ok &= compare_f32("t_en", dbg.t_en, fix, "t_en", 1e-4, 0.99999);
    all_ok &= compare_f32("asr", dbg.asr, fix, "asr", 1e-4, 0.99999);
    all_ok &= compare_f32("dec_encode", dbg.dec_encode, fix, "dec_encode", 1e-3, 0.99999);
    all_ok &= compare_f32("dec_decode3", dbg.dec_decode3, fix, "dec_decode3", 5e-3, 0.99999);
    all_ok &= compare_f32("har_source", dbg.har_source, fix, "har_source", 1e-2, 0.995);
    all_ok &= compare_f32("har", dbg.har, fix, "har", 5e-1, 0.96);
    all_ok &= compare_f32("gen_stage0", dbg.gen_stage0, fix, "gen_stage0", 6e-2, 0.9995);
    all_ok &= compare_f32("gen_stage1", dbg.gen_stage1, fix, "gen_stage1", 6e-2, 0.9995);
    all_ok &= compare_f32("gen_post", dbg.gen_post, fix, "gen_post", 2e-2, 0.9999);
    all_ok &= compare_f32("audio", dbg.audio, fix, "audio", 4e-3, 0.999);

    // Also run 5 warm timing iterations (without debug download!)
    for (int it = 0; it < 5; ++it) {
        auto w0 = std::chrono::steady_clock::now();
        auto a = eng.synthesize_one(input_ids, ref_s, 1.0f, 12345 + it, nullptr);
        auto w1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
        std::printf("Warm iter %d: %.2f ms (%.1fx RT)\n", it, ms, (a.size() / 24000.0) / (ms / 1000.0));
    }

    return all_ok ? 0 : 1;
}
