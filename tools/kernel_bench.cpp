// Fixed-scene simulation kernel benchmark executable (pure C++17, zero heavy deps).
//
// Ported from symplect3d (https://github.com/tuzuminami/symplect3d), PR #72 (commit 13f59e6),
// examples/kernel_bench.rs (MIT License, Copyright (c) 2026 tuzumi minami).
//
// Prints one compact JSON object per line (NDJSON) per kernel:
//   {"name":"...","unit":"...","updates":N,"steps":N,"threads":N,
//    "median_ms":...,"min_ms":...,"updates_per_sec":...,"hash":"0123456789abcdef"}
//
// IMMUTABLE SCENE CONVENTION:
//   Never alter existing kernel names, parameters, or initial states once committed.
//   Only append new kernel names to tools/kernel_bench_scenes.hpp.

#include "kernel_bench_scenes.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr const char* kUsage =
    "usage: kernel_bench [--list] [--items NAME,NAME,...] [--steps N] [--samples N] [--threads N] [--help]\n";

bool parsePositiveInt(const char* text, int& out) {
    if (!text || *text == '\0') return false;
    char* end = nullptr;
    const long val = std::strtol(text, &end, 10);
    if (!end || *end != '\0' || val < 1 || val > 100000000) return false;
    out = static_cast<int>(val);
    return true;
}

double computeMedian(std::vector<double>& sorted) {
    const std::size_t n = sorted.size();
    if (n == 0) return 0.0;
    const std::size_t mid = n / 2;
    if (n % 2 == 1) return sorted[mid];
    return 0.5 * (sorted[mid - 1] + sorted[mid]);
}

} // namespace

int main(int argc, char** argv) {
    std::vector<const mphys_bench::KernelDef*> chosen;
    bool hasItemsFlag = false;
    int stepsOverride = 0;
    int samples = 1;
    int threads = 1;

    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            std::fputs(kUsage, stdout);
            return 0;
        }
        if (std::strcmp(arg, "--list") == 0) {
            for (const auto& k : mphys_bench::allKernels()) {
                std::printf("%s\n", k.name);
            }
            return 0;
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "kernel_bench: missing value for %s\n%s", arg, kUsage);
            return 2;
        }
        const char* val = argv[++i];
        if (std::strcmp(arg, "--items") == 0) {
            hasItemsFlag = true;
            chosen.clear();
            const std::string s(val);
            std::size_t start = 0;
            while (start <= s.size()) {
                const std::size_t comma = s.find(',', start);
                const std::string item =
                    (comma == std::string::npos) ? s.substr(start) : s.substr(start, comma - start);
                if (item.empty()) {
                    std::fprintf(stderr, "kernel_bench: empty kernel name in --items\n");
                    return 2;
                }
                const auto* def = mphys_bench::findKernel(item.c_str());
                if (!def) {
                    std::fprintf(stderr, "kernel_bench: unknown kernel '%s'\n", item.c_str());
                    return 2;
                }
                chosen.push_back(def);
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        } else if (std::strcmp(arg, "--steps") == 0) {
            if (!parsePositiveInt(val, stepsOverride)) {
                std::fprintf(stderr, "kernel_bench: --steps must be a positive integer, got '%s'\n", val);
                return 2;
            }
        } else if (std::strcmp(arg, "--samples") == 0) {
            if (!parsePositiveInt(val, samples)) {
                std::fprintf(stderr, "kernel_bench: --samples must be a positive integer, got '%s'\n", val);
                return 2;
            }
        } else if (std::strcmp(arg, "--threads") == 0) {
            if (!parsePositiveInt(val, threads)) {
                std::fprintf(stderr, "kernel_bench: --threads must be a positive integer, got '%s'\n", val);
                return 2;
            }
        } else {
            std::fprintf(stderr, "kernel_bench: unknown option '%s'\n%s", arg, kUsage);
            return 2;
        }
    }

    if (!hasItemsFlag) {
        for (const auto& k : mphys_bench::allKernels()) {
            chosen.push_back(&k);
        }
    }

    for (const auto* kernel : chosen) {
        const int steps = (stepsOverride > 0) ? stepsOverride : kernel->defaultSteps;
        std::vector<double> allTimes;
        allTimes.reserve(static_cast<std::size_t>(steps) * static_cast<std::size_t>(samples));
        std::size_t updates = 0;
        std::uint64_t refHash = 0;

        for (int s = 0; s < samples; ++s) {
            mphys_bench::StepClock clock;
            clock.steps = steps;
            clock.threads = threads;
            const std::uint64_t h = kernel->run(clock);
            if (s == 0) {
                refHash = h;
                updates = clock.updates;
            } else if (h != refHash) {
                std::fprintf(stderr,
                             "kernel_bench: non-deterministic hash for '%s' on sample %d "
                             "(got %016" PRIx64 ", expected %016" PRIx64 ")\n",
                             kernel->name, s + 1, h, refHash);
                return 1;
            }
            allTimes.insert(allTimes.end(), clock.stepTimesMs.begin(), clock.stepTimesMs.end());
        }

        std::sort(allTimes.begin(), allTimes.end());
        const double medianMs = computeMedian(allTimes);
        const double minMs = allTimes.empty() ? 0.0 : allTimes.front();
        const double updatesPerSec =
            (medianMs > 0.0) ? (static_cast<double>(updates) / medianMs * 1000.0) : 0.0;

        std::printf(
            "{\"name\":\"%s\",\"unit\":\"%s\",\"updates\":%zu,\"steps\":%d,"
            "\"threads\":%d,\"median_ms\":%.4f,\"min_ms\":%.4f,"
            "\"updates_per_sec\":%.0f,\"hash\":\"%016" PRIx64 "\"}\n",
            kernel->name,
            kernel->unit,
            updates,
            steps,
            threads,
            medianMs,
            minMs,
            updatesPerSec,
            refHash);
        std::fflush(stdout);
    }

    return 0;
}
