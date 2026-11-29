#include "kokoro_engine.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace kokoro_hip;

// Exact Kokoro-82M vocab (from config.json)
static std::unordered_map<std::string, int32_t> make_kokoro_vocab() {
    return {
        {";", 1}, {":", 2}, {",", 3}, {".", 4}, {"!", 5}, {"?", 6},
        {"\xE2\x80\x94", 9}, {"\xE2\x80\xA6", 10}, {"\"", 11}, {"(", 12}, {")", 13},
        {"\xE2\x80\x9C", 14}, {"\xE2\x80\x9D", 15}, {" ", 16}, {"\xCC\x83", 17},
        {"\xCA\xA3", 18}, {"\xCA\xA5", 19}, {"\xCA\xA6", 20}, {"\xCA\xA8", 21},
        {"\xE1\xB5\x9D", 22}, {"\xEA\xAD\xA7", 23},
        {"A", 24}, {"I", 25}, {"O", 31}, {"Q", 33}, {"S", 35}, {"T", 36},
        {"W", 39}, {"Y", 41}, {"\xE1\xB5\x8A", 42},
        {"a", 43}, {"b", 44}, {"c", 45}, {"d", 46}, {"e", 47}, {"f", 48},
        {"h", 50}, {"i", 51}, {"j", 52}, {"k", 53}, {"l", 54}, {"m", 55},
        {"n", 56}, {"o", 57}, {"p", 58}, {"q", 59}, {"r", 60}, {"s", 61},
        {"t", 62}, {"u", 63}, {"v", 64}, {"w", 65}, {"x", 66}, {"y", 67}, {"z", 68},
        {"\xC9\x91", 69}, {"\xC9\x90", 70}, {"\xC9\x92", 71}, {"\xC3\xA6", 72},
        {"\xCE\xB2", 75}, {"\xC9\x94", 76}, {"\xC9\x95", 77}, {"\xC3\xA7", 78},
        {"\xC9\x96", 80}, {"\xC3\xB0", 81}, {"\xCA\xA4", 82}, {"\xC9\x99", 83},
        {"\xC9\x9A", 85}, {"\xC9\x9B", 86}, {"\xC9\x9C", 87}, {"\xC9\x9F", 90},
        {"\xC9\xA1", 92}, {"\xC9\xA5", 99}, {"\xC9\xA8", 101}, {"\xC9\xAA", 102},
        {"\xCA\x9D", 103}, {"\xC9\xAF", 110}, {"\xC9\xB0", 111}, {"\xC5\x8B", 112},
        {"\xC9\xB3", 113}, {"\xC9\xB2", 114}, {"\xC9\xB4", 115}, {"\xC3\xB8", 116},
        {"\xC9\xB8", 118}, {"\xCE\xB8", 119}, {"\xC5\x93", 120}, {"\xC9\xB9", 123},
        {"\xC9\xBE", 125}, {"\xC9\xBB", 126}, {"\xCA\x81", 128}, {"\xC9\xBD", 129},
        {"\xCA\x82", 130}, {"\xCA\x83", 131}, {"\xCA\x88", 132}, {"\xCA\xA7", 133},
        {"\xCA\x8A", 135}, {"\xCA\x8B", 136}, {"\xCA\x8C", 138}, {"\xC9\xA3", 139},
        {"\xC9\xA4", 140}, {"\xCF\x87", 142}, {"\xCA\x8E", 143}, {"\xCA\x92", 147},
        {"\xCA\x94", 148}, {"\xCB\x88", 156}, {"\xCB\x8C", 157}, {"\xCB\x90", 158},
        {"\xCA\xB0", 162}, {"\xCA\xB2", 164}, {"\xE2\x86\x93", 169},
        {"\xE2\x86\x92", 171}, {"\xE2\x86\x97", 172}, {"\xE2\x86\x98", 173},
        {"\xE1\xB5\xBB", 177},
    };
}

static std::vector<int32_t> tokenize_phonemes(
    const std::string& ps, const std::unordered_map<std::string, int32_t>& vocab, int& n_codepoints) {
    std::vector<int32_t> ids;
    ids.push_back(0);
    n_codepoints = 0;
    for (size_t i = 0; i < ps.size();) {
        unsigned char c = static_cast<unsigned char>(ps[i]);
        size_t w = (c < 0x80) ? 1 : (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
        if (i + w > ps.size()) break;
        ++n_codepoints;
        auto it = vocab.find(ps.substr(i, w));
        if (it != vocab.end()) ids.push_back(it->second);
        i += w;
    }
    ids.push_back(0);
    return ids;
}

static bool write_wav(const char* path, const float* samples, size_t n_samples, int sr = 24000) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    uint32_t data_size = static_cast<uint32_t>(n_samples * 2);
    uint32_t riff_size = 36 + data_size;
    uint16_t fmt = 1, ch = 1, bits = 16, align = 2;
    uint32_t rate = sr, brate = sr * 2, fmtsz = 16;
    std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff_size, 4, 1, f); std::fwrite("WAVE", 1, 4, f);
    std::fwrite("fmt ", 1, 4, f); std::fwrite(&fmtsz, 4, 1, f);
    std::fwrite(&fmt, 2, 1, f); std::fwrite(&ch, 2, 1, f); std::fwrite(&rate, 4, 1, f);
    std::fwrite(&brate, 4, 1, f); std::fwrite(&align, 2, 1, f); std::fwrite(&bits, 2, 1, f);
    std::fwrite("data", 1, 4, f); std::fwrite(&data_size, 4, 1, f);
    std::vector<int16_t> pcm(n_samples);
    for (size_t i = 0; i < n_samples; ++i) {
        float x = samples[i];
        if (x > 1.0f) x = 1.0f;
        if (x < -1.0f) x = -1.0f;
        pcm[i] = static_cast<int16_t>(x * 32767.0f);
    }
    std::fwrite(pcm.data(), 2, n_samples, f);
    std::fclose(f);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <weights.khip> <voice.bin> <phonemes.txt> [out.wav]\n", argv[0]);
        return 1;
    }
    const char* out_wav = (argc >= 5) ? argv[4] : nullptr;

    // Load voice pack [510, 256]
    std::ifstream vf(argv[2], std::ios::binary | std::ios::ate);
    if (!vf) { std::fprintf(stderr, "Failed to open voice: %s\n", argv[2]); return 2; }
    size_t vbytes = static_cast<size_t>(vf.tellg());
    vf.seekg(0);
    std::vector<float> voice(vbytes / sizeof(float));
    vf.read(reinterpret_cast<char*>(voice.data()), vbytes);
    int max_voice_rows = static_cast<int>(voice.size() / 256);

    auto vocab = make_kokoro_vocab();
    std::vector<std::vector<int32_t>> all_ids;
    std::vector<int> style_rows;
    std::ifstream pf(argv[3]);
    std::string line;
    while (std::getline(pf, line)) {
        if (line.empty()) continue;
        int n_cp = 0;
        auto ids = tokenize_phonemes(line, vocab, n_cp);
        all_ids.push_back(std::move(ids));
        int sr = std::max(0, std::min(n_cp - 1, max_voice_rows - 1));
        style_rows.push_back(sr);
    }

    KokoroHipEngine eng;
    auto t0 = std::chrono::steady_clock::now();
    eng.load(argv[1], 448);
    auto t1 = std::chrono::steady_clock::now();

    std::vector<SynthRequest> reqs;
    reqs.reserve(all_ids.size());
    for (size_t i = 0; i < all_ids.size(); ++i) {
        SynthRequest r;
        r.input_ids = all_ids[i];
        r.style256 = &voice[static_cast<size_t>(style_rows[i]) * 256];
        r.speed = 1.0f;
        r.seed = 12345 + i;
        reqs.push_back(std::move(r));
    }

    const char* batch_env = std::getenv("KOKORO_BATCH");
    int max_batch = (batch_env && batch_env[0]) ? std::atoi(batch_env) : 32;
    const char* prof_env = std::getenv("KOKORO_PROFILE");
    bool do_prof = (prof_env && prof_env[0] && prof_env[0] != '0');
    StageProfile prof;

    auto ts0 = std::chrono::steady_clock::now();
    auto chunks_audio = eng.synthesize_batch(reqs, max_batch, do_prof ? &prof : nullptr);
    auto ts1 = std::chrono::steady_clock::now();
    if (do_prof) prof.print();

    std::vector<float> merged;
    size_t total_samples = 0;
    for (const auto& a : chunks_audio) total_samples += a.size();
    merged.reserve(total_samples);
    for (const auto& a : chunks_audio) merged.insert(merged.end(), a.begin(), a.end());

    double init_s = std::chrono::duration<double>(t1 - t0).count();
    double synth_s = std::chrono::duration<double>(ts1 - ts0).count();
    double total_s = std::chrono::duration<double>(ts1 - t0).count();
    double audio_s = static_cast<double>(merged.size()) / 24000.0;
    if (out_wav) write_wav(out_wav, merged.data(), merged.size());
    std::printf("kokoro-hip chunks=%zu batch=%d audio_s=%.3f init_s=%.3f synth_s=%.3f total_s=%.3f synth_xRT=%.2f total_xRT=%.2f\n",
                all_ids.size(), max_batch, audio_s, init_s, synth_s, total_s, audio_s / synth_s, audio_s / total_s);
    return 0;
}
