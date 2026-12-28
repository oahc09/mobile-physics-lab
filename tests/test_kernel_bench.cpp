// Regression test for S7 kernel_bench:
//   1. Steady-state stepping performs 0 heap allocations across all 9 kernels.
//   2. Multi-threaded kernels produce bit-identical 64-bit hashes across 1T / 2T / 4T.
//   3. kernel_bench CLI (--list, --items, --steps, --threads) emits valid NDJSON.

#include "../tools/alloc_counter.hpp"
#include "../tools/kernel_bench_scenes.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

int gFail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++gFail;
    }
}

void beginAllocHook(void*) { mphys_alloc::begin(); }
void endAllocHook(void*) { mphys_alloc::end(); }

void testZeroSteadyStateAllocs() {
    for (const auto& k : mphys_bench::allKernels()) {
        mphys_bench::StepClock clock;
        clock.steps = 4;
        clock.threads = 1;
        clock.beforeSteps = &beginAllocHook;
        clock.afterSteps = &endAllocHook;
        const std::uint64_t h = k.run(clock);
        const long long allocs = mphys_alloc::count.load();
        check(h != 0 && h != mphys::kFnv1a64Offset, k.name);
        check(clock.stepTimesMs.size() == 4, "step timing count");
        if (mphys_alloc::kAvailable && allocs != 0) {
            std::cerr << "FAIL: kernel '" << k.name << "' performed " << allocs
                      << " heap allocations during steady-state stepping\n";
            ++gFail;
        }
    }
}

void testThreadDeterminism() {
    const int threadCounts[] = {1, 2, 4};
    for (const auto& k : mphys_bench::allKernels()) {
        if (!k.multiThreaded) continue;
        std::uint64_t ref = 0;
        for (int ti = 0; ti < 3; ++ti) {
            mphys_bench::StepClock clock;
            clock.steps = 6;
            clock.threads = threadCounts[ti];
            const std::uint64_t h = k.run(clock);
            if (ti == 0) {
                ref = h;
            } else if (h != ref) {
                std::cerr << "FAIL: kernel '" << k.name << "' hash diverged at "
                          << threadCounts[ti] << " threads: got " << std::hex << h
                          << " expected " << ref << std::dec << "\n";
                ++gFail;
            }
        }
    }
}

#if defined(MPHYS_KERNEL_BENCH_BIN)
std::string runCommand(const std::string& cmd, int& exitCode) {
    std::string out;
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) {
        exitCode = -1;
        return out;
    }
    char buf[512];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        out += buf;
    }
    exitCode = pclose(pipe);
    return out;
}

std::string extractJsonString(const std::string& line, const std::string& key) {
    const std::string needle = "\"" + key + "\":\"";
    const std::size_t pos = line.find(needle);
    if (pos == std::string::npos) return {};
    const std::size_t start = pos + needle.size();
    const std::size_t end = line.find('"', start);
    if (end == std::string::npos) return {};
    return line.substr(start, end - start);
}

void testCliNdjsonAndThreads() {
    const std::string bin = std::string("\"") + MPHYS_KERNEL_BENCH_BIN + "\"";

    // 1. --list prints all 9 kernels
    int rc = -1;
    const std::string listOut = runCommand(bin + " --list", rc);
    check(rc == 0, "--list exit code 0");
    for (const auto& k : mphys_bench::allKernels()) {
        check(listOut.find(k.name) != std::string::npos, "--list contains kernel");
    }

    // 2. Run all kernels with --steps 3 --threads 1 and validate JSON fields
    const std::string runOut = runCommand(bin + " --steps 3 --threads 1", rc);
    check(rc == 0, "default run exit code 0");
    std::vector<std::string> lines;
    std::size_t start = 0;
    while (start < runOut.size()) {
        const std::size_t nl = runOut.find('\n', start);
        const std::string ln =
            (nl == std::string::npos) ? runOut.substr(start) : runOut.substr(start, nl - start);
        if (!ln.empty()) lines.push_back(ln);
        if (nl == std::string::npos) break;
        start = nl + 1;
    }
    check(lines.size() == mphys_bench::allKernels().size(), "one JSON line per kernel");
    for (const auto& ln : lines) {
        check(ln.front() == '{' && ln.back() == '}', "JSON object framing");
        check(!extractJsonString(ln, "name").empty(), "JSON name");
        check(!extractJsonString(ln, "unit").empty(), "JSON unit");
        check(extractJsonString(ln, "hash").size() == 16, "JSON 16-hex hash");
        check(ln.find("\"updates\":") != std::string::npos, "JSON updates");
        check(ln.find("\"steps\":3") != std::string::npos, "JSON steps");
        check(ln.find("\"threads\":1") != std::string::npos, "JSON threads");
        check(ln.find("\"median_ms\":") != std::string::npos, "JSON median_ms");
        check(ln.find("\"min_ms\":") != std::string::npos, "JSON min_ms");
        check(ln.find("\"updates_per_sec\":") != std::string::npos, "JSON updates_per_sec");
    }

    // 3. Multi-threaded CLI hash invariance (1T vs 2T vs 4T)
    const std::string mtItems = "banded_cloth,banded_strand,falling_leaves,water_caustics,cloth_untangle";
    std::vector<std::string> refHashes;
    for (int t : {1, 2, 4}) {
        const std::string out =
            runCommand(bin + " --items " + mtItems + " --steps 4 --threads " + std::to_string(t), rc);
        check(rc == 0, "multi-thread CLI exit 0");
        std::vector<std::string> hashes;
        std::size_t p = 0;
        while (p < out.size()) {
            const std::size_t nl = out.find('\n', p);
            const std::string ln = (nl == std::string::npos) ? out.substr(p) : out.substr(p, nl - p);
            if (!ln.empty()) hashes.push_back(extractJsonString(ln, "hash"));
            if (nl == std::string::npos) break;
            p = nl + 1;
        }
        check(hashes.size() == 5, "5 multi-threaded kernel lines");
        if (t == 1) {
            refHashes = hashes;
        } else {
            check(hashes == refHashes, "CLI hashes match across 1T/2T/4T");
        }
    }

    // 4. Unknown kernel exits non-zero
    (void)runCommand(bin + " --items nonexistent_kernel 2>/dev/null", rc);
    check(rc != 0, "unknown kernel exits non-zero");
}
#endif

} // namespace

int main() {
    testZeroSteadyStateAllocs();
    testThreadDeterminism();
#if defined(MPHYS_KERNEL_BENCH_BIN)
    testCliNdjsonAndThreads();
#endif
    if (gFail > 0) {
        std::cerr << "test_kernel_bench: " << gFail << " failure(s)\n";
        return 1;
    }
    std::cout << "test_kernel_bench: ALL PASSED\n";
    return 0;
}
