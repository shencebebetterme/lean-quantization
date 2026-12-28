// Run oneDNN's ordinary matmul primitive. The launcher gives each ISA its own
// process, working directory and captured JIT dumps.
#include "kernel.hpp"
#include <oneapi/dnnl/dnnl_debug.h>
#include <cpuid.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using std::int8_t;
using std::int32_t;
using std::uint8_t;
using std::uint32_t;
using std::vector;

struct Residual {
    size_t k, n;
    int32_t value;
};

// oneDNN v3.15, sequential AVX2 GEMM with unpacked row-major arguments.
// See get_k_padd in gemm_driver.cpp and the AVX2 constants in gemm_info.cpp.
// A pair cannot cross a K tile. An odd tile leaves one single product.
static size_t tile_width(size_t k) {
    if (k <= 256) return k;
    return k < 768 ? (k + 1) / 2 : 384;
}

// One signed-byte change per unsafe pair. No dense second matmul is needed.
struct Plan {
    vector<int8_t> primary;
    vector<Residual> residuals;

    Plan(const vector<int8_t> &b, size_t K, size_t N, bool ignore_tiles = false)
        : primary(b) {
        vector<int> positive(N), negative(N);
        const size_t width = ignore_tiles ? K : tile_width(K);
        for (size_t k = 0; k < K; ++k) {
            const bool second = (k % width) % 2 == 1;
            for (size_t n = 0; n < N; ++n) {
                const int right = b[k * N + n];
                // Bound each sign separately. A common U8 zero point keeps
                // both raw and centered dots inside 255 * max(P,N).
                auto &mass = right > 0 ? positive[n] : negative[n];
                mass += std::abs(right);
                if (mass > (1 << 24) / 255)
                    throw std::runtime_error("column outside accumulator profile");
                if (!second) continue;
                const int left = b[(k - 1) * N + n];
                const int s = left + right;
                const int e = s - std::clamp(s, -128, 128);
                if (e) {
                    primary[k * N + n] = static_cast<int8_t>(right - e);
                    residuals.push_back({k, n, e});
                }
            }
        }
    }

    void restore(vector<int32_t> &out, const vector<uint8_t> &a,
            size_t M, size_t K, size_t N, int32_t z) const {
        for (size_t m = 0; m < M; ++m) {
            for (const auto &r : residuals) {
                // oneDNN has already subtracted z times each PRIMARY column
                // sum. Centering the residual here completes the compensation.
                out[m * N + r.n] += (a[m * K + r.k] - z) * r.value;
            }
        }
    }
};

static void describe(const lf_dnnl::Kernel &kernel, size_t rows, size_t unsafe) {
    const auto *v = dnnl_version();
    std::cout << "probe " << v->major << '.' << v->minor << '.' << v->patch
              << ' ' << dnnl_cpu_isa2str(dnnl_get_effective_cpu_isa())
              << ' ' << kernel.implementation(rows) << ' ' << unsafe << '\n';
}

// Identify the actual edges by placing equal extreme weights only at i,i+1
// in each column. A clipped output means those two rows shared a signed word.
// Run both repair plans independently. The launcher checks all K-1 edge bits.
static int layout(size_t M, size_t K, size_t N) {
    if (!M || M > 1024 || K < 2 || K > 4864 || K % 2 || !N || N > 4864)
        throw std::invalid_argument("unsupported edge probe dimensions");
    constexpr int z = 136;
    vector<uint8_t> a(M * K, 255);
    vector<int8_t> b(K * N);
    vector<int32_t> direct(M * N), global(M * N), blocked(M * N);
    std::string edges(K-1, '0'), misses(K-1, '0');
    size_t unsafe = 0;
    for (size_t start = 0; start < K-1; start += N) {
        std::fill(b.begin(), b.end(), 0);
        for (size_t j = 0; j < N && start+j < K-1; ++j) {
            const size_t i = start + j;
            b[i*N+j] = b[(i+1)*N+j] = (i % 4 < 2) ? 127 : -128;
        }
        lf_dnnl::Kernel original(K, N, b.data());
        original.run(M, a.data(), z, direct.data());
        auto repair = [&](bool ignore_tiles, vector<int32_t> &out) {
            Plan plan(b, K, N, ignore_tiles);
            lf_dnnl::Kernel guarded(K, N, plan.primary.data());
            guarded.run(M, a.data(), z, out.data());
            plan.restore(out, a, M, K, N, z);
            return plan.residuals.size();
        };
        repair(true, global);
        unsafe += repair(false, blocked);
        for (size_t m = 0; m < M; ++m) {
            for (size_t j = 0; j < N; ++j) {
                const size_t i = start + j, p = m*N + j;
                const int w = i < K-1 ? b[i*N+j] : 0;
                const int exact = (255-z) * 2*w;
                const int clipped = std::clamp(510*w, -32768, 32767) - z*2*w;
                if (blocked[p] != exact || (direct[p] != exact && direct[p] != clipped)
                        || (global[p] != exact && global[p] != clipped))
                    throw std::runtime_error("unexpected edge probe output");
                if (i >= K-1) continue;
                const char hit = direct[p] == exact ? '0' : '1';
                const char miss = global[p] == exact ? '0' : '1';
                if (m && (edges[i] != hit || misses[i] != miss))
                    throw std::runtime_error("inconsistent layout between rows");
                edges[i] = hit;
                misses[i] = miss;
            }
        }
        if (start + N >= K-1) describe(original, M, unsafe);
    }
    std::cout << "layout " << edges << ' ' << misses << '\n';
    return 0;
}

// K=2. Visit every u8 pair against every s8 pair, keeping only 128 rows
// resident at once. Accumulate counts in 64 bits since there are 2^32 dots.
static int domain() {
    constexpr size_t M = 128, K = 2, N = 65536;
    constexpr int32_t z = 136;
    vector<int8_t> b(K * N);
    for (size_t j = 0; j < N; ++j) {
        b[j] = int(j / 256) - 128;
        b[N + j] = int(j % 256) - 128;
    }
    Plan plan(b, K, N);
    lf_dnnl::Kernel original(K, N, b.data()), guarded(K, N, plan.primary.data());
    describe(original, M, plan.residuals.size());
    const bool avx2 = dnnl_get_effective_cpu_isa() == dnnl_cpu_isa_avx2;
    vector<uint8_t> a(M * K);
    vector<int32_t> direct(M * N), repaired(M * N);
    std::uint64_t low = 0, high = 0, changed = 0, checked = 0;
    for (size_t start = 0; start < 65536; start += M) {
        for (size_t m = 0; m < M; ++m) {
            a[2*m] = (start + m) / 256;
            a[2*m + 1] = (start + m) % 256;
        }
        original.run(M, a.data(), z, direct.data());
        guarded.run(M, a.data(), z, repaired.data());
        plan.restore(repaired, a, M, K, N, z);
        for (size_t m = 0; m < M; ++m) {
            const int x = a[2*m], y = a[2*m + 1];
            for (size_t j = 0; j < N; ++j) {
                const int l = b[j], r = b[N + j], raw = x*l + y*r;
                const int exact = (x-z)*l + (y-z)*r;
                const int saturated = std::clamp(raw, -32768, 32767) - z*(l + r);
                const size_t p = m*N + j;
                if (direct[p] != (avx2 ? saturated : exact) || repaired[p] != exact)
                    throw std::runtime_error("unexpected dot at A pair "
                            + std::to_string(start + m) + ", B pair " + std::to_string(j));
                low += raw < -32768;
                high += raw > 32767;
                changed += direct[p] != exact;
                ++checked;
            }
        }
    }
    std::cout << "domain " << checked << ' ' << low << ' ' << high << ' ' << changed << '\n';
    return 0;
}

int main(int argc, char **argv) try {
    if (argc == 2 && std::string(argv[1]) == "--xsave") {
        // GDB reads this host's standard XSAVE layout for the stopped probe.
        for (unsigned component : {2U, 6U, 7U}) {
            unsigned size, offset, c, d;
            if (__get_cpuid_count(0xd, component, &size, &offset, &c, &d) && size)
                std::cout << component << ' ' << offset << ' ' << size << '\n';
        }
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--domain") return domain();
    if (argc == 5 && std::string(argv[1]) == "--layout")
        return layout(std::stoul(argv[2]), std::stoul(argv[3]), std::stoul(argv[4]));
    if (argc != 1) throw std::invalid_argument("usage: matmul [--domain | --layout M K N | --xsave]");
    std::ifstream input("input.bin", std::ios::binary);
    input.exceptions(std::ios::failbit | std::ios::badbit);
    uint32_t header[4];
    input.read(reinterpret_cast<char *>(header), sizeof header);
    const size_t M = header[0], K = header[1], N = header[2];
    if (!M || !K || !N || K % 2 || header[3] > 255
            || std::max({M * K, K * N, M * N}) > (1 << 24))
        throw std::runtime_error("invalid M,K,N or source zero point");
    const int32_t z = header[3];
    vector<uint8_t> a(M * K);
    vector<int8_t> b(K * N);
    input.read(reinterpret_cast<char *>(a.data()), a.size());
    input.read(reinterpret_cast<char *>(b.data()), b.size());
    if (input.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("trailing input");
    Plan plan(b, K, N);

    lf_dnnl::Kernel original(K, N, b.data());
    lf_dnnl::Kernel protected_kernel(K, N, plan.primary.data());
    describe(original, M, plan.residuals.size());
    auto run = [&](lf_dnnl::Kernel &mm, const vector<uint8_t> &x, uint8_t zero) {
        vector<int32_t> out(M * N);
        mm.run(M, x.data(), zero, out.data());
        return out;
    };
    std::ofstream output("output.bin", std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    auto emit = [&](const vector<int32_t> &values) {
        output.write(reinterpret_cast<const char *>(values.data()),
                sizeof(int32_t) * values.size());
    };

    emit(run(original, a, z));
    emit(run(original, a, 0));  // independent compensation control
    auto protected_dot = run(protected_kernel, a, z);
    emit(protected_dot);
    plan.restore(protected_dot, a, M, K, N, z);
    emit(protected_dot);

    // Independent fallback with unmodified weights. Both inputs fit in u7.
    vector<uint8_t> low(a.size()), high(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        low[i] = a[i] & 127;
        high[i] = a[i] >> 7;
    }
    auto split = run(original, low, z & 127);
    const auto upper = run(original, high, z >> 7);
    for (size_t i = 0; i < split.size(); ++i)
        split[i] += 128 * upper[i];
    emit(split);
    output.close();
    return 0;
} catch (const std::exception &ex) {
    std::cerr << "oneDNN probe failed: " << ex.what() << '\n';
    return 1;
}
