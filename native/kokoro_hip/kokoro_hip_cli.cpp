#include "kokoro_engine.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace kokoro_hip;

namespace {

constexpr uint32_t kMagicReady = 0x4B484F4Bu;  // "KHOK"
constexpr uint32_t kMagicReq   = 0x4B485251u;  // "KHRQ"
constexpr uint32_t kMagicResp  = 0x4B485250u;  // "KHRP"

bool read_exact(FILE* f, void* dst, size_t nbytes) {
    if (nbytes == 0) return true;
    return std::fread(dst, 1, nbytes, f) == nbytes;
}

bool write_exact(FILE* f, const void* src, size_t nbytes) {
    if (nbytes == 0) return true;
    return std::fwrite(src, 1, nbytes, f) == nbytes;
}

struct ReqHeader {
    uint32_t magic;
    uint32_t num_chunks;
    float speed;
    uint32_t max_batch;
};

struct RespHeader {
    uint32_t magic;
    uint32_t num_chunks;
};

}  // namespace

int main(int argc, char** argv) {
    std::string weights_path;
    size_t arena_mb = 448;
    int default_max_batch = 32;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--weights") == 0 && i + 1 < argc) {
            weights_path = argv[++i];
        } else if (std::strcmp(argv[i], "--arena-mb") == 0 && i + 1 < argc) {
            arena_mb = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--max-batch") == 0 && i + 1 < argc) {
            default_max_batch = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::fprintf(stderr,
                         "Usage: %s --weights <kokoro_v1_fp32.khip> [--arena-mb 448] [--max-batch 32]\n"
                         "Persistent stdin/stdout binary worker for mumblebee --backend hip-native.\n",
                         argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    if (weights_path.empty()) {
        std::fprintf(stderr, "kokoro_hip_cli: --weights <path.khip> is required\n");
        return 2;
    }

    try {
        KokoroHipEngine eng;
        auto t0 = std::chrono::steady_clock::now();
        eng.load(weights_path, arena_mb);
        double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "kokoro_hip_cli: ready (weights=%.1f MiB, arena=%.1f MiB, init=%.2fs)\n",
                     eng.weights_bytes() / (1024.0 * 1024.0),
                     eng.arena_bytes() / (1024.0 * 1024.0),
                     init_s);
        std::fflush(stderr);

        uint32_t ready = kMagicReady;
        if (!write_exact(stdout, &ready, sizeof(ready)) || std::fflush(stdout) != 0) {
            return 1;
        }

        while (true) {
            ReqHeader hdr{};
            size_t got = std::fread(&hdr, 1, sizeof(hdr), stdin);
            if (got == 0) break;  // clean EOF
            if (got != sizeof(hdr) || hdr.magic != kMagicReq) {
                std::fprintf(stderr, "kokoro_hip_cli: invalid request header (got=%zu magic=0x%08x)\n",
                             got, hdr.magic);
                return 3;
            }
            if (hdr.num_chunks == 0) break;  // clean shutdown

            const uint32_t n = hdr.num_chunks;
            const float speed = (hdr.speed > 0.0f) ? hdr.speed : 1.0f;
            const int max_batch = (hdr.max_batch > 0) ? static_cast<int>(hdr.max_batch) : default_max_batch;

            std::vector<std::vector<float>> styles(n, std::vector<float>(256));
            std::vector<SynthRequest> reqs(n);
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t seq_len = 0;
                uint64_t seed = 0;
                if (!read_exact(stdin, &seq_len, sizeof(seq_len)) ||
                    !read_exact(stdin, &seed, sizeof(seed)) ||
                    seq_len < 2 || seq_len > 512) {
                    std::fprintf(stderr, "kokoro_hip_cli: invalid chunk %u metadata (seq_len=%u)\n", i, seq_len);
                    return 4;
                }
                if (!read_exact(stdin, styles[i].data(), 256 * sizeof(float))) {
                    std::fprintf(stderr, "kokoro_hip_cli: truncated style for chunk %u\n", i);
                    return 4;
                }
                reqs[i].input_ids.resize(seq_len);
                if (!read_exact(stdin, reqs[i].input_ids.data(), seq_len * sizeof(int32_t))) {
                    std::fprintf(stderr, "kokoro_hip_cli: truncated tokens for chunk %u\n", i);
                    return 4;
                }
                reqs[i].style256 = styles[i].data();
                reqs[i].speed = speed;
                reqs[i].seed = seed;
            }

            auto waves = eng.synthesize_batch(reqs, max_batch, nullptr);

            RespHeader rhdr{kMagicResp, n};
            if (!write_exact(stdout, &rhdr, sizeof(rhdr))) return 5;
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t n_samples = static_cast<uint32_t>(waves[i].size());
                if (!write_exact(stdout, &n_samples, sizeof(n_samples)) ||
                    !write_exact(stdout, waves[i].data(), n_samples * sizeof(float))) {
                    return 5;
                }
            }
            if (std::fflush(stdout) != 0) return 5;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "kokoro_hip_cli error: %s\n", e.what());
        return 1;
    }

    return 0;
}
