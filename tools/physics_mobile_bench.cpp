// physics_mobile_bench: mobile physics A/B benchmark (PC Linux and Android arm64).
#include "alloc_counter.hpp"

#include "mphys/mobile_perf.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

using namespace mphys;
using Clock = std::chrono::steady_clock;

namespace {

struct Options {
    std::string workload = "all";
    std::string mode = "compare";
    int steps = 300;
    int warmup = 30;
    double durationSec = 0.0;
    int threads = 0;
    int scale = 1;
    std::string json, md;
};

struct Stats { double p50 = 0, p95 = 0, p99 = 0, mean = 0, max = 0; };

Stats summarize(std::vector<double>& v) {
    Stats s;
    if (v.empty()) return s;
    double sum = 0;
    for (double x : v) sum += x;
    std::sort(v.begin(), v.end());
    auto pct = [&](double p) {
        const double idx = p * static_cast<double>(v.size() - 1);
        const size_t lo = static_cast<size_t>(idx);
        const size_t hi = std::min(v.size() - 1, lo + 1);
        return v[lo] + (v[hi] - v[lo]) * (idx - static_cast<double>(lo));
    };
    s.p50 = pct(0.50); s.p95 = pct(0.95); s.p99 = pct(0.99);
    s.mean = sum / static_cast<double>(v.size());
    s.max = v.back();
    return s;
}

struct Mem { long rssKb = -1, hwmKb = -1; };
Mem readMem() {
    Mem m;
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return m;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        long v;
        if (std::sscanf(line, "VmRSS: %ld", &v) == 1) m.rssKb = v;
        else if (std::sscanf(line, "VmHWM: %ld", &v) == 1) m.hwmKb = v;
    }
    std::fclose(f);
    return m;
}

struct Run {
    std::string mode;
    int threads = 1;
    int elements = 0;
    std::string desc;
    Stats t;
    Mem mem;
    long long allocs = 0, allocBytes = 0;
    MobileQuality q;
    bool deterministic = false;
    int sleeping = 0;
    int lod[4] = {0, 0, 0, 0};
};

MobilePerfConfig configFor(const std::string& mode, int threads) {
    return mode == "baseline" ? MobilePerfConfig::baseline() : MobilePerfConfig::optimized(threads);
}

Run runOnce(MobileWorkloadKind k, const std::string& mode, const Options& o) {
    Run r;
    r.mode = mode;
    const MobilePerfConfig cfg = configFor(mode, o.threads);
    const int replaySteps = std::min(o.warmup + o.steps, 60);
    uint64_t replayHash = 0;
    {
#if defined(__GLIBC__)
        malloc_trim(0);
#endif
        // Reset the peak-RSS counter so VmHWM reflects this run.
        if (FILE* f = std::fopen("/proc/self/clear_refs", "w")) { std::fputs("5", f); std::fclose(f); }
        MobileWorkload w(k, cfg, o.scale);
        r.threads = w.threads();
        r.elements = w.elementCount();
        r.desc = w.describe();
        std::vector<double> samples(static_cast<size_t>(o.steps));
        int done = 0;
        for (int i = 0; i < o.warmup; ++i) {
            w.step();
            if (++done == replaySteps) replayHash = w.quality().checksum;
        }
        long long allocs = 0, bytes = 0;
        for (int i = 0; i < o.steps; ++i) {
            mphys_alloc::begin();
            const auto t0 = Clock::now();
            w.step();
            const auto t1 = Clock::now();
            mphys_alloc::end();
            allocs += mphys_alloc::count.load();
            bytes += mphys_alloc::bytes.load();
            samples[static_cast<size_t>(i)] = std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (++done == replaySteps) replayHash = w.quality().checksum;
        }
        r.allocs = allocs; r.allocBytes = bytes;
        r.mem = readMem();
        r.t = summarize(samples);
        r.q = w.quality();
        r.sleeping = w.sleepingCount();
        for (int t = 0; t < 4; ++t) r.lod[t] = w.lodCount(static_cast<PhysicsLOD>(t));
    }
    MobileWorkload again(k, cfg, o.scale);
    for (int i = 0; i < replaySteps; ++i) again.step();
    r.deterministic = again.quality().checksum == replayHash;
    return r;
}

struct Window { int second; Stats t; int steps; double driftPct; };

std::vector<Window> sustained(MobileWorkloadKind k, const std::string& mode, const Options& o) {
    MobileWorkload w(k, configFor(mode, o.threads), o.scale);
    for (int i = 0; i < o.warmup; ++i) w.step();
    std::vector<Window> out;
    std::vector<double> buf;
    buf.reserve(1 << 16);
    const auto start = Clock::now();
    auto winStart = start;
    int sec = 0;
    long long n = 0;
    while (std::chrono::duration<double>(Clock::now() - start).count() < o.durationSec) {
        if (n % 30 == 0) w.perturb();
        const auto t0 = Clock::now();
        w.step();
        const auto t1 = Clock::now();
        ++n;
        buf.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        if (std::chrono::duration<double>(t1 - winStart).count() >= 1.0) {
            Window wd;
            wd.second = ++sec;
            wd.steps = static_cast<int>(buf.size());
            wd.t = summarize(buf);
            const double ref = out.empty() ? wd.t.p50 : out.front().t.p50;
            wd.driftPct = ref > 0 ? 100.0 * (wd.t.p50 - ref) / ref : 0.0;
            out.push_back(wd);
            buf.clear();
            winStart = t1;
        }
    }
    return out;
}

std::string hex(uint64_t v) { char b[20]; std::snprintf(b, sizeof(b), "%016llx", static_cast<unsigned long long>(v)); return b; }
std::string num(double v, int p = 2) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream s; s << std::fixed << std::setprecision(p) << v; return s.str();
}
std::string statsJson(const Stats& s) {
    return "{\"p50\":" + num(s.p50) + ",\"p95\":" + num(s.p95) + ",\"p99\":" + num(s.p99) +
           ",\"mean\":" + num(s.mean) + ",\"max\":" + num(s.max) + "}";
}

struct Result {
    MobileWorkloadKind kind;
    std::vector<Run> runs;
    bool compared = false;
    MobileParity parity;
    MobileParityThresholds th;
    std::vector<std::pair<std::string, std::vector<Window>>> thermal;
};

std::string runJson(const Run& r, int steps) {
    std::ostringstream s;
    s << "{\"mode\":\"" << r.mode << "\",\"threads\":" << r.threads << ",\"elements\":" << r.elements
      << ",\"description\":\"" << r.desc << "\",\"step_us\":" << statsJson(r.t)
      << ",\"vmrss_kb\":" << r.mem.rssKb << ",\"vmhwm_kb\":" << r.mem.hwmKb
      << ",\"allocs_per_step\":" << num(double(r.allocs) / steps, 3)
      << ",\"alloc_bytes_per_step\":" << num(double(r.allocBytes) / steps, 1)
      << ",\"sleeping_bodies\":" << r.sleeping
      << ",\"lod_counts\":[" << r.lod[0] << "," << r.lod[1] << "," << r.lod[2] << "," << r.lod[3] << "]"
      << ",\"quality\":{\"max_penetration\":" << num(r.q.maxPenetration, 6)
      << ",\"cloth_stretch\":" << num(r.q.clothStretch, 6)
      << ",\"resting_energy\":" << num(r.q.restingEnergy, 8)
      << ",\"finite\":" << (r.q.finite ? "true" : "false")
      << ",\"checksum\":\"" << hex(r.q.checksum) << "\""
      << ",\"deterministic\":" << (r.deterministic ? "true" : "false") << "}}";
    return s.str();
}

void usage() {
    std::cout << "usage: physics_mobile_bench [--workload rigid2d_stack|cloth3d_grid|mixed_lod_world|all]\n"
                 "       [--mode baseline|optimized|compare] [--steps N] [--warmup N]\n"
                 "       [--duration-sec S] [--threads K] [--scale N] [--json PATH] [--md PATH]\n";
}

} // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--workload") o.workload = val();
        else if (a == "--mode") o.mode = val();
        else if (a == "--steps") o.steps = std::atoi(val().c_str());
        else if (a == "--warmup") o.warmup = std::atoi(val().c_str());
        else if (a == "--duration-sec") o.durationSec = std::atof(val().c_str());
        else if (a == "--threads") o.threads = std::atoi(val().c_str());
        else if (a == "--scale") o.scale = std::atoi(val().c_str());
        else if (a == "--json") o.json = val();
        else if (a == "--md") o.md = val();
        else if (!a.empty() && a[0] != '-') o.workload = a;
        else { std::cerr << "unknown option " << a << "\n"; usage(); return 2; }
    }
    if (o.mode != "baseline" && o.mode != "optimized" && o.mode != "compare") { usage(); return 2; }
    if (o.steps <= 0 || o.warmup < 0 || o.threads < 0 || o.scale <= 0 || !(o.durationSec >= 0.0)) { usage(); return 2; }
    std::vector<MobileWorkloadKind> kinds;
    if (o.workload == "all") kinds = {MobileWorkloadKind::Rigid2DStack, MobileWorkloadKind::Cloth3DGrid, MobileWorkloadKind::MixedLODWorld};
    else {
        MobileWorkloadKind k;
        if (!parseMobileWorkload(o.workload, k)) { usage(); return 2; }
        kinds.push_back(k);
    }
    const char* backend = kHasArmNeon ? "ARM-NEON" : "scalar-fallback";
    const CpuTopology topo = detectCpuTopology();
    std::vector<std::string> modes = o.mode == "compare" ? std::vector<std::string>{"baseline", "optimized"} : std::vector<std::string>{o.mode};

    std::vector<Result> results;
    bool allPass = true;
    for (auto k : kinds) {
        Result res;
        res.kind = k;
        res.th = defaultMobileThresholds(k);
        for (const auto& m : modes) res.runs.push_back(runOnce(k, m, o));
        if (o.mode == "compare") {
            res.compared = true;
            res.parity = compareMobileQuality(res.runs[0].q, res.runs[1].q, res.th);
            if (!res.parity.pass) allPass = false;
        }
        for (const auto& r : res.runs) if (!r.deterministic || !r.q.finite) allPass = false;
        if (o.durationSec > 0.0)
            for (const auto& m : modes) res.thermal.emplace_back(m, sustained(k, m, o));
        results.push_back(std::move(res));
    }

    std::ostringstream md;
    md << "# physics_mobile_bench\n\n"
       << "- backend: " << backend << "\n"
       << "- cpu: " << topo.logicalCores << " logical, " << topo.performanceCores << " performance, " << topo.efficiencyCores << " efficiency\n"
       << "- steps: " << o.steps << ", warmup: " << o.warmup << ", scale: " << o.scale << "\n\n"
       << "| workload | mode | threads | P50 us | P95 us | P99 us | mean us | max us | VmRSS KB | VmHWM KB | allocs/step | alloc B/step | checksum | deterministic |\n"
       << "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n";
    for (const auto& res : results) for (const auto& r : res.runs) {
        md << "| " << mobileWorkloadName(res.kind) << " | " << r.mode << " | " << r.threads << " | " << num(r.t.p50) << " | " << num(r.t.p95)
           << " | " << num(r.t.p99) << " | " << num(r.t.mean) << " | " << num(r.t.max) << " | " << r.mem.rssKb << " | " << r.mem.hwmKb
           << " | " << num(double(r.allocs) / o.steps, 2) << " | " << num(double(r.allocBytes) / o.steps, 0)
           << " | " << hex(r.q.checksum) << " | " << (r.deterministic ? "yes" : "no") << " |\n";
    }
    if (o.mode == "compare") {
        md << "\n## Same-quality parity\n\n"
           << "| workload | P50 speedup | mean speedup | pos RMS m | LOD pos RMS m | penetration diff m | stretch diff | energy base | energy opt | stable | pass |\n"
           << "|---|---|---|---|---|---|---|---|---|---|---|\n";
        for (const auto& res : results) {
            const auto& b = res.runs[0]; const auto& p = res.runs[1]; const auto& q = res.parity;
            md << "| " << mobileWorkloadName(res.kind) << " | " << num(p.t.p50 > 0 ? b.t.p50 / p.t.p50 : 0) << "x | "
               << num(p.t.mean > 0 ? b.t.mean / p.t.mean : 0) << "x | " << num(q.positionRms, 6) << " | " << num(q.lodPositionRms, 6)
               << " | " << num(q.penetrationDiff, 6) << " | " << num(q.stretchDiff, 6) << " | " << num(q.baselineEnergy, 8)
               << " | " << num(q.optimizedEnergy, 8) << " | " << (q.stable ? "yes" : "no") << " | " << (q.pass ? "PASS" : "FAIL") << " |\n";
        }
    }
    md << "\n## Workload state\n\n";
    for (const auto& res : results) for (const auto& r : res.runs) {
        md << "- " << mobileWorkloadName(res.kind) << " / " << r.mode << ": " << r.desc << ", sleeping=" << r.sleeping
           << ", lod=[" << r.lod[0] << "," << r.lod[1] << "," << r.lod[2] << "," << r.lod[3] << "]"
           << ", max_penetration=" << num(r.q.maxPenetration, 6) << ", cloth_stretch=" << num(r.q.clothStretch, 6)
           << ", energy=" << num(r.q.restingEnergy, 8) << "\n";
    }
    if (o.durationSec > 0.0) {
        md << "\n## Sustained run (1 s windows)\n\n| workload | mode | second | steps | P50 us | P95 us | P99 us | P50 drift % |\n|---|---|---|---|---|---|---|---|\n";
        for (const auto& res : results) for (const auto& th : res.thermal) for (const auto& w : th.second)
            md << "| " << mobileWorkloadName(res.kind) << " | " << th.first << " | " << w.second << " | " << w.steps << " | "
               << num(w.t.p50) << " | " << num(w.t.p95) << " | " << num(w.t.p99) << " | " << num(w.driftPct) << " |\n";
    }

    std::ostringstream js;
    js << "{\"backend\":\"" << backend << "\",\"alloc_counter\":" << (mphys_alloc::kAvailable ? "true" : "false")
       << ",\"cpu\":{\"logical\":" << topo.logicalCores << ",\"performance\":" << topo.performanceCores << ",\"efficiency\":" << topo.efficiencyCores << "}"
       << ",\"mode\":\"" << o.mode << "\",\"steps\":" << o.steps << ",\"warmup\":" << o.warmup << ",\"scale\":" << o.scale
       << ",\"pass\":" << (allPass ? "true" : "false") << ",\"workloads\":[";
    for (size_t i = 0; i < results.size(); ++i) {
        const Result& res = results[i];
        if (i) js << ",";
        js << "{\"name\":\"" << mobileWorkloadName(res.kind) << "\",\"runs\":[";
        for (size_t j = 0; j < res.runs.size(); ++j) js << (j ? "," : "") << runJson(res.runs[j], o.steps);
        js << "]";
        if (res.compared) {
            const auto& q = res.parity; const auto& t = res.th;
            js << ",\"parity\":{\"position_rms\":" << num(q.positionRms, 6) << ",\"lod_position_rms\":" << num(q.lodPositionRms, 6)
               << ",\"penetration_diff\":" << num(q.penetrationDiff, 6) << ",\"stretch_diff\":" << num(q.stretchDiff, 6)
               << ",\"baseline_energy\":" << num(q.baselineEnergy, 8) << ",\"optimized_energy\":" << num(q.optimizedEnergy, 8)
               << ",\"stable\":" << (q.stable ? "true" : "false") << ",\"pass\":" << (q.pass ? "true" : "false")
               << ",\"thresholds\":{\"position_rms\":" << num(t.positionRms, 4) << ",\"lod_position_rms\":" << num(t.lodPositionRms, 4)
               << ",\"penetration_diff\":" << num(t.penetrationDiff, 4) << ",\"stretch_diff\":" << num(t.stretchDiff, 4)
               << ",\"energy_limit\":" << num(t.energyLimit, 4) << "}}";
        }
        js << ",\"sustained\":[";
        for (size_t j = 0; j < res.thermal.size(); ++j) {
            js << (j ? "," : "") << "{\"mode\":\"" << res.thermal[j].first << "\",\"windows\":[";
            const auto& ws = res.thermal[j].second;
            for (size_t k = 0; k < ws.size(); ++k)
                js << (k ? "," : "") << "{\"second\":" << ws[k].second << ",\"steps\":" << ws[k].steps
                   << ",\"step_us\":" << statsJson(ws[k].t) << ",\"p50_drift_pct\":" << num(ws[k].driftPct) << "}";
            js << "]}";
        }
        js << "]}";
    }
    js << "]}\n";

    std::cout << md.str();
    if (!o.json.empty()) { std::ofstream f(o.json); f << js.str(); if (!f) { std::cerr << "cannot write " << o.json << "\n"; return 2; } }
    if (!o.md.empty()) { std::ofstream f(o.md); f << md.str(); if (!f) { std::cerr << "cannot write " << o.md << "\n"; return 2; } }
    return allPass ? 0 : 1;
}
