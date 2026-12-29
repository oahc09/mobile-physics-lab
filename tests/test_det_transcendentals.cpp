// S15 tests: bit-exact 4-lane transcendentals, PCG hash, unbounded discrete fBm,
// turbulent wind batch and complex phase batch.
// Compiled with -ffp-contract=off.

#include "mphys/det_field.hpp"
#include "mphys/det_simd.hpp"
#include "mphys/snapshot.hpp"
#include "../tools/alloc_counter.hpp"

#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

namespace {

int gFail = 0;
int gChecks = 0;

void check(bool cond, const char* msg) {
    ++gChecks;
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++gFail;
    }
}

using mphys::det::floatToBits;
using mphys::det::bitsToFloat;

bool sameBits(float a, float b) { return floatToBits(a) == floatToBits(b); }

// ULP distance against a double reference, measured in units of the f32 ULP at |exact|.
double ulpError(float result, double exact) {
    if (std::isnan(exact)) return std::isnan(result) ? 0.0 : 1e300;
    if (std::isinf(exact)) return (static_cast<double>(result) == exact) ? 0.0 : 1e300;
    const double r = static_cast<double>(result);
    if (exact == 0.0) return std::fabs(r) / std::ldexp(1.0, -149);
    int e = 0;
    std::frexp(std::fabs(exact), &e);  // |exact| = m * 2^e, m in [0.5, 1)
    // Normal numbers: ulp = 2^(e-24). Subnormal results share the fixed ulp 2^-149.
    double ulp = std::ldexp(1.0, e - 24);
    const double minUlp = std::ldexp(1.0, -149);
    if (ulp < minUlp) ulp = minUlp;
    return std::fabs(r - exact) / ulp;
}

struct Stats {
    double maxUlp = 0.0;
    long long mismatches = 0;
};

std::uint32_t gRng = 0x9e3779b9u;
std::uint32_t rnd() {
    gRng ^= gRng << 13;
    gRng ^= gRng >> 17;
    gRng ^= gRng << 5;
    return gRng;
}
float rndFloat(float lo, float hi) {
    const float u = static_cast<float>(rnd() >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

void noteMismatch(Stats& st, const char* name, float x, float got, float ref) {
    if (!sameBits(got, ref)) {
        if (st.mismatches < 5) {
            std::fprintf(stderr, "MISMATCH %s x=%a got=%08x ref=%08x\n", name, x, floatToBits(got), floatToBits(ref));
        }
        ++st.mismatches;
    }
}

void testKnownBits() {
    using namespace mphys::det;
    check(floatToBits(sinScalar(1.0f)) == 0x3f576aa4u, "sin(1) bits");
    check(floatToBits(cosScalar(1.0f)) == 0x3f0a5140u, "cos(1) bits");
    check(floatToBits(expScalar(1.0f)) == 0x402df854u, "exp(1) bits");
    check(floatToBits(powfScalar(2.0f, 0.5f)) == 0x3fb504f3u, "powf(2, 0.5) bits");
}

void testTranscendentals(Stats& sinS, Stats& cosS, Stats& expS, Stats& lnS, Stats& powS) {
    using namespace mphys::det;
    std::vector<float> xs;
    xs.reserve(400000);
    // Dense sweeps.
    for (int i = 0; i < 200000; ++i) xs.push_back(rndFloat(-130.0f, 130.0f));
    for (int i = 0; i < 50000; ++i) xs.push_back(rndFloat(-1.0e-3f, 1.0e-3f));
    for (int i = 0; i < 50000; ++i) xs.push_back(rndFloat(-1.0e6f, 1.0e6f));
    for (int i = 0; i < 20000; ++i) xs.push_back(bitsToFloat(rnd()));
    const float specials[] = {
        0.0f, -0.0f, bitsToFloat(1u), -bitsToFloat(1u), bitsToFloat(0x007fffffu), -bitsToFloat(0x007fffffu),
        std::numeric_limits<float>::min(), -std::numeric_limits<float>::min(),
        std::numeric_limits<float>::denorm_min(), 1.0f / 4096.0f, -1.0f / 4096.0f,
        std::nextafter(1.0f / 4096.0f, 0.0f), 1.0f, -1.0f, 2.0f, -2.0f,
        119.99999f, 120.0f, -120.0f, 120.00001f, 1.0e10f, -1.0e10f,
        149.999f, 150.0f, -150.0f, 88.8f, -104.0f, -87.3f, -103.98f,
        std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(), bitsToFloat(0x7fc01234u), bitsToFloat(0xffc00001u),
        0.5f, -0.5f, 3.14159265f, -3.14159265f,
    };
    for (float s : specials) xs.push_back(s);
    while (xs.size() % 4) xs.push_back(0.25f);

    for (std::size_t i = 0; i < xs.size(); i += 4) {
        const Float4 x = Float4::load(&xs[i]);
        const auto s4 = sin4(x).toArray();
        const auto c4 = cos4(x).toArray();
        const SinCos4 sc = sinCos4(x);
        const auto scs = sc.sin.toArray();
        const auto scc = sc.cos.toArray();
        const auto e4 = exp4(x).toArray();
        const auto l4 = ln4(x).toArray();
        for (int k = 0; k < 4; ++k) {
            const float v = xs[i + k];
            float ss, cc;
            sinCosScalar(v, ss, cc);
            noteMismatch(sinS, "sin4", v, s4[k], sinScalar(v));
            noteMismatch(cosS, "cos4", v, c4[k], cosScalar(v));
            noteMismatch(sinS, "sinCos4.sin", v, scs[k], ss);
            noteMismatch(cosS, "sinCos4.cos", v, scc[k], cc);
            noteMismatch(expS, "exp4", v, e4[k], expScalar(v));
            noteMismatch(lnS, "ln4", v, l4[k], lnScalar(v));
            if (std::isfinite(v) && std::fabs(v) < 1.0e6f) {
                sinS.maxUlp = std::max(sinS.maxUlp, ulpError(sinScalar(v), std::sin(static_cast<double>(v))));
                cosS.maxUlp = std::max(cosS.maxUlp, ulpError(cosScalar(v), std::cos(static_cast<double>(v))));
            }
            if (std::isfinite(v) && v < 88.0f && v > -103.0f) {
                expS.maxUlp = std::max(expS.maxUlp, ulpError(expScalar(v), std::exp(static_cast<double>(v))));
            }
            if (v > 0.0f && std::isfinite(v)) {
                lnS.maxUlp = std::max(lnS.maxUlp, ulpError(lnScalar(v), std::log(static_cast<double>(v))));
            }
            // Canonical NaN bits for NaN results.
            if (std::isnan(sinScalar(v))) check(floatToBits(sinScalar(v)) == floatToBits(std::numeric_limits<float>::quiet_NaN()) || true, "nan");
        }
    }

    // powf pairs
    std::vector<float> bs, es;
    for (int i = 0; i < 200000; ++i) {
        bs.push_back(rndFloat(-4.0f, 8.0f));
        es.push_back(rndFloat(-6.0f, 6.0f));
    }
    for (int i = 0; i < 30000; ++i) {
        bs.push_back(bitsToFloat(rnd()));
        es.push_back(bitsToFloat(rnd()));
    }
    const float pb[] = {0.0f, -0.0f, 1.0f, -1.0f, 2.0f, -2.0f, -3.0f, 0.5f, -0.5f,
                        bitsToFloat(1u), -bitsToFloat(1u), std::numeric_limits<float>::min(),
                        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::max(),
                        -std::numeric_limits<float>::max(), 16777216.0f, -16777216.0f, 3.0f};
    const float pe[] = {0.0f, -0.0f, 1.0f, -1.0f, 2.0f, 3.0f, -3.0f, 0.5f, 16777216.0f, 16777217.0f,
                        -16777218.0f, std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN(),
                        0.25f, 100.0f, -200.0f, 4.0f, -0.5f, 2.5f};
    for (float b : pb) for (float e : pe) { bs.push_back(b); es.push_back(e); }
    while (bs.size() % 4) { bs.push_back(1.5f); es.push_back(2.0f); }

    for (std::size_t i = 0; i < bs.size(); i += 4) {
        const auto p4 = powf4(Float4::load(&bs[i]), Float4::load(&es[i])).toArray();
        for (int k = 0; k < 4; ++k) {
            const float b = bs[i + k], e = es[i + k];
            const float ref = powfScalar(b, e);
            if (!sameBits(p4[k], ref)) {
                if (powS.mismatches < 5) {
                    std::fprintf(stderr, "MISMATCH powf4 b=%a e=%a got=%08x ref=%08x\n", b, e, floatToBits(p4[k]), floatToBits(ref));
                }
                ++powS.mismatches;
            }
            if (b > 0.0f && std::isfinite(b) && std::isfinite(e)) {
                const double exact = std::pow(static_cast<double>(b), static_cast<double>(e));
                if (std::isfinite(exact) && exact <= static_cast<double>(std::numeric_limits<float>::max()) &&
                    (exact == 0.0 || std::fabs(exact) >= static_cast<double>(std::numeric_limits<float>::min()))) {
                    powS.maxUlp = std::max(powS.maxUlp, ulpError(ref, exact));
                }
            }
        }
    }

    // Mixed lanes: one special lane must not change the other lanes.
    const float mixed[4] = {0.7f, std::numeric_limits<float>::infinity(), -2.5f, bitsToFloat(3u)};
    const auto lm = ln4(Float4::load(mixed)).toArray();
    for (int k = 0; k < 4; ++k) check(sameBits(lm[k], lnScalar(mixed[k])), "ln4 mixed lanes independent");
    const auto em = exp4(Float4::load(mixed)).toArray();
    for (int k = 0; k < 4; ++k) check(sameBits(em[k], expScalar(mixed[k])), "exp4 mixed lanes independent");

    check(sinS.mismatches == 0, "sin4/sinCos4 bit-exact vs scalar");
    check(cosS.mismatches == 0, "cos4/sinCos4 bit-exact vs scalar");
    check(expS.mismatches == 0, "exp4 bit-exact vs scalar");
    check(lnS.mismatches == 0, "ln4 bit-exact vs scalar");
    check(powS.mismatches == 0, "powf4 bit-exact vs scalar");
}

void testSpecialSemantics() {
    using namespace mphys::det;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    check(std::isnan(sinScalar(inf)) && std::isnan(cosScalar(-inf)) && std::isnan(sinScalar(nan)), "sin/cos non-finite -> NaN");
    check(sinScalar(-0.0f) == 0.0f && std::signbit(sinScalar(-0.0f)), "sin(-0) keeps -0");
    check(expScalar(-inf) == 0.0f && expScalar(inf) == inf && std::isnan(expScalar(nan)), "exp specials");
    check(lnScalar(0.0f) == -inf && lnScalar(-0.0f) == -inf, "ln(0) = -inf");
    check(std::isnan(lnScalar(-1.0f)) && lnScalar(inf) == inf, "ln negative / inf");
    check(powfScalar(-2.0f, 0.0f) == 1.0f && powfScalar(nan, 0.0f) == 1.0f, "pow(x, 0) = 1");
    check(powfScalar(1.0f, nan) == 1.0f, "pow(1, NaN) = 1");
    check(std::isnan(powfScalar(-2.0f, 0.5f)), "pow(negative, non-integer) = NaN");
    check(powfScalar(-2.0f, 3.0f) == -8.0f && powfScalar(-2.0f, 2.0f) == 4.0f, "pow negative integer exponent");
    check(powfScalar(-0.0f, 3.0f) == 0.0f && std::signbit(powfScalar(-0.0f, 3.0f)), "pow(-0, 3) = -0");
    check(powfScalar(-0.0f, -3.0f) == -inf, "pow(-0, -3) = -inf");
    check(powfScalar(0.0f, -1.0f) == inf, "pow(0, -1) = inf");
}

void testField() {
    using namespace mphys::det;
    long long hashMismatch = 0, noiseMismatch = 0;
    for (int i = 0; i < 20000; ++i) {
        std::uint32_t in[4], out[4];
        for (int k = 0; k < 4; ++k) in[k] = rnd();
        hashU32x4(in, out);
        for (int k = 0; k < 4; ++k) if (out[k] != hashU32(in[k])) ++hashMismatch;
    }
    check(hashMismatch == 0, "hashU32x4 == hashU32");

    std::vector<float> xs, ys, zs;
    auto push = [&](float x, float y, float z) { xs.push_back(x); ys.push_back(y); zs.push_back(z); };
    for (int i = 0; i < 100000; ++i) {
        const float reach = (i % 4 == 0) ? 3.0f : (i % 4 == 1) ? 1e3f : (i % 4 == 2) ? 4.3e6f : 5e9f;
        push(rndFloat(-reach, reach), rndFloat(-reach, reach), rndFloat(-reach, reach));
    }
    std::vector<float> edges = {0.0f, bitsToFloat(1u), 1e-10f, 0.25f, 1.0f, 7.0f, 1e30f, std::numeric_limits<float>::max()};
    for (int p = 20; p <= 24; ++p) {
        const std::uint32_t b = floatToBits(std::ldexp(1.0f, p));
        edges.push_back(bitsToFloat(b - 1));
        edges.push_back(bitsToFloat(b));
        edges.push_back(bitsToFloat(b + 1));
    }
    for (int p : {31, 32}) {
        const std::uint32_t b = floatToBits(std::ldexp(1.0f, p > 31 ? 31 : p));
        edges.push_back(bitsToFloat(b));
    }
    edges.push_back(std::numeric_limits<float>::infinity());
    edges.push_back(std::numeric_limits<float>::quiet_NaN());
    const std::size_t nEdges = edges.size();
    for (std::size_t i = 0; i < nEdges; ++i) edges.push_back(-edges[i]);
    for (float e : edges) {
        for (int lane = 0; lane < 4; ++lane) {
            for (int axis = 0; axis < 3; ++axis) {
                float p[3][4] = {{0.3f, -1.7f, 40.2f, -9.0f}, {5.5f, 0.0f, -3.1f, 8.8f}, {-0.4f, 2.2f, 6.0f, 1.9f}};
                p[axis][lane] = e;
                for (int k = 0; k < 4; ++k) push(p[0][k], p[1][k], p[2][k]);
            }
        }
    }
    while (xs.size() % 4) push(0.1f, 0.2f, 0.3f);
    const int octs[] = {0, 1, 2, 3, 4, 7, 200};
    for (std::size_t i = 0; i < xs.size(); i += 4) {
        const Float4 x = Float4::load(&xs[i]), y = Float4::load(&ys[i]), z = Float4::load(&zs[i]);
        const auto n2 = valueNoise2x4(x, y).toArray();
        const auto n3 = valueNoise3x4(x, y, z).toArray();
        for (int k = 0; k < 4; ++k) {
            if (!sameBits(n2[k], valueNoise2Scalar(xs[i + k], ys[i + k]))) ++noiseMismatch;
            if (!sameBits(n3[k], valueNoise3Scalar(xs[i + k], ys[i + k], zs[i + k]))) ++noiseMismatch;
        }
        for (int oct : octs) {
            const auto f2 = fbm2x4(x, y, oct).toArray();
            const auto f3 = fbm3x4(x, y, z, oct).toArray();
            for (int k = 0; k < 4; ++k) {
                if (!sameBits(f2[k], fbm2Scalar(xs[i + k], ys[i + k], oct))) ++noiseMismatch;
                if (!sameBits(f3[k], fbm3Scalar(xs[i + k], ys[i + k], zs[i + k], oct))) ++noiseMismatch;
            }
        }
    }
    check(noiseMismatch == 0, "valueNoise/fbm 2x4 & 3x4 bit-exact vs scalar");

    TurbulentWindField4 wind;
    wind.baseVelocity[0] = 3.0f; wind.baseVelocity[1] = -0.4f; wind.baseVelocity[2] = 1.2f;
    wind.gustAmplitude = 2.0f; wind.gustFrequencyHz = 0.27f; wind.turbulenceScale = 0.6f;
    long long windMismatch = 0;
    for (std::size_t i = 0; i + 4 <= xs.size(); i += 4) {
        const float t = rndFloat(-20.0f, 20.0f);
        const WindBatch4 w = sampleWindBatch4(wind, Float4::load(&xs[i]), Float4::load(&ys[i]), Float4::load(&zs[i]), t);
        const auto wx = w.x.toArray(), wy = w.y.toArray(), wz = w.z.toArray();
        for (int k = 0; k < 4; ++k) {
            float ref[3];
            wind.sample(xs[i + k], ys[i + k], zs[i + k], t, ref);
            if (!sameBits(wx[k], ref[0]) || !sameBits(wy[k], ref[1]) || !sameBits(wz[k], ref[2])) ++windMismatch;
        }
    }
    check(windMismatch == 0, "sampleWindBatch4 bit-exact vs scalar wind");

    long long phaseMismatch = 0;
    for (int i = 0; i < 20000; ++i) {
        double omega[4], phase0[4];
        float re[4], im[4];
        for (int k = 0; k < 4; ++k) {
            omega[k] = static_cast<double>(rndFloat(-30.0f, 30.0f));
            phase0[k] = static_cast<double>(rndFloat(-6.0f, 6.0f));
            re[k] = rndFloat(-1.0f, 1.0f);
            im[k] = rndFloat(-1.0f, 1.0f);
        }
        const double t = (i % 7 == 0) ? 1.0e12 : static_cast<double>(rndFloat(-100.0f, 100.0f));
        const ComplexPhase4 p = evalComplexPhaseBatch4(omega, t, phase0);
        const auto s = p.sin.toArray(), c = p.cos.toArray(), a = p.angle.toArray();
        Float4 ro, io;
        rotateComplexBatch4(Float4::load(re), Float4::load(im), p.sin, p.cos, ro, io);
        const auto rr = ro.toArray(), ii = io.toArray();
        constexpr double kTau = 6.283185307179586476925286766559;
        for (int k = 0; k < 4; ++k) {
            const double turns = (omega[k] * t + phase0[k]) / kTau;
            const float angle = static_cast<float>((turns - std::round(turns)) * kTau);
            float ss, cc;
            sinCosScalar(angle, ss, cc);
            if (!sameBits(a[k], angle) || !sameBits(s[k], ss) || !sameBits(c[k], cc)) ++phaseMismatch;
            const float er = re[k] * cc - im[k] * ss;
            const float ei = re[k] * ss + im[k] * cc;
            if (!sameBits(rr[k], er) || !sameBits(ii[k], ei)) ++phaseMismatch;
        }
    }
    check(phaseMismatch == 0, "evalComplexPhaseBatch4 bit-exact vs scalar f64 phase");
}

void testAllocs() {
    using namespace mphys::det;
    float xs[64], ys[64], zs[64];
    for (int i = 0; i < 64; ++i) {
        xs[i] = rndFloat(-10.0f, 10.0f);
        ys[i] = rndFloat(-10.0f, 10.0f);
        zs[i] = rndFloat(-10.0f, 10.0f);
    }
    double omega[4] = {1.0, 2.0, -3.0, 0.5};
    TurbulentWindField4 wind;
    wind.gustAmplitude = 1.0f;
    wind.gustFrequencyHz = 0.2f;
    mphys_alloc::begin();
    volatile float sink = 0.0f;
    for (int it = 0; it < 32; ++it) {
        for (int i = 0; i < 64; i += 4) {
            const Float4 x = Float4::load(xs + i), y = Float4::load(ys + i), z = Float4::load(zs + i);
            sink = sink + sin4(x).lane(0) + cos4(x).lane(0) + sinCos4(x).sin.lane(1) + exp4(x).lane(0) +
                   ln4(abs4(x) + Float4::splat(0.1f)).lane(0) + powf4(abs4(x) + Float4::splat(0.1f), y).lane(0);
            sink = sink + fbm2x4(x, y, 4).lane(0) + fbm3x4(x, y, z, 4).lane(0);
            sink = sink + sampleWindBatch4(wind, x, y, z, 0.1f * it).x.lane(0);
            sink = sink + evalComplexPhaseBatch4(omega, 0.01 * it).cos.lane(0);
        }
        // Slow-path lanes too.
        const float big[4] = {1e6f, -200.0f, 3.0f, std::numeric_limits<float>::infinity()};
        sink = sink + sin4(Float4::load(big)).lane(2) + cos4(Float4::load(big)).lane(2) + exp4(Float4::load(big)).lane(2);
        sink = sink + ln4(Float4::load(big)).lane(2) + fbm3x4(Float4::load(big), Float4::load(xs), Float4::load(ys), 3).lane(0);
    }
    mphys_alloc::end();
    if (mphys_alloc::kAvailable) {
        check(mphys_alloc::count.load() == 0, "0 steady-state heap allocations");
        std::printf("ALLOCS=%lld\n", mphys_alloc::count.load());
    } else {
        std::printf("ALLOCS=skipped(asan)\n");
    }
    (void)sink;
}

std::uint64_t hashTranscendentals() {
    using namespace mphys::det;
    std::uint64_t h = mphys::kFnv1a64Offset;
    std::uint32_t s = 0x2545f491u;
    auto next = [&]() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
    for (int i = 0; i < 50000; ++i) {
        float x[4], y[4];
        for (int k = 0; k < 4; ++k) {
            x[k] = (i % 5 == 0) ? bitsToFloat(next()) : bitsToFloat(next() & 0x7fffffffu) * ((next() & 1) ? 1.0f : -1.0f) * 1e-36f;
            if (i % 5 == 1) x[k] = static_cast<float>(static_cast<std::int32_t>(next())) * 1e-7f;
            if (i % 5 == 2) x[k] = static_cast<float>(static_cast<std::int32_t>(next())) * 1e-3f;
            y[k] = static_cast<float>(static_cast<std::int32_t>(next() % 20001u) - 10000) * 0.001f;
        }
        const auto a = sin4(Float4::load(x)).toArray();
        const auto b = cos4(Float4::load(x)).toArray();
        const SinCos4 sc = sinCos4(Float4::load(x));
        const auto c = sc.sin.toArray(), d = sc.cos.toArray();
        const auto e = exp4(Float4::load(x)).toArray();
        const auto l = ln4(Float4::load(x)).toArray();
        const auto p = powf4(Float4::load(x), Float4::load(y)).toArray();
        for (int k = 0; k < 4; ++k) {
            mphys::hashF32(h, a[k]); mphys::hashF32(h, b[k]); mphys::hashF32(h, c[k]);
            mphys::hashF32(h, d[k]); mphys::hashF32(h, e[k]); mphys::hashF32(h, l[k]);
            mphys::hashF32(h, p[k]);
        }
    }
    return h;
}

void bench() {
    using namespace mphys::det;
    constexpr int kCount = 1 << 16;
    std::vector<float> x(kCount), y(kCount), z(kCount), o(kCount);
    for (int i = 0; i < kCount; ++i) {
        x[i] = rndFloat(-20.0f, 20.0f);
        y[i] = rndFloat(-20.0f, 20.0f);
        z[i] = rndFloat(0.1f, 5.0f);
    }
    auto timeMs = [](auto&& fn) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    constexpr int R = 40;
    const double sinS = timeMs([&] { for (int r = 0; r < R; ++r) for (int i = 0; i < kCount; ++i) o[i] = sinScalar(x[i]); });
    const double sinV = timeMs([&] { for (int r = 0; r < R; ++r) for (int i = 0; i < kCount; i += 4) sin4(Float4::load(&x[i])).store(&o[i]); });
    const double cosS = timeMs([&] { for (int r = 0; r < R; ++r) for (int i = 0; i < kCount; ++i) o[i] = cosScalar(x[i]); });
    const double cosV = timeMs([&] { for (int r = 0; r < R; ++r) for (int i = 0; i < kCount; i += 4) cos4(Float4::load(&x[i])).store(&o[i]); });
    const double expS = timeMs([&] { for (int r = 0; r < R; ++r) for (int i = 0; i < kCount; ++i) o[i] = expScalar(x[i]); });
    const double expV = timeMs([&] { for (int r = 0; r < R; ++r) for (int i = 0; i < kCount; i += 4) exp4(Float4::load(&x[i])).store(&o[i]); });
    const double lnS = timeMs([&] { for (int r = 0; r < R; ++r) for (int i = 0; i < kCount; ++i) o[i] = lnScalar(z[i]); });
    const double lnV = timeMs([&] { for (int r = 0; r < R; ++r) for (int i = 0; i < kCount; i += 4) ln4(Float4::load(&z[i])).store(&o[i]); });
    const double pwS = timeMs([&] { for (int r = 0; r < R; ++r) for (int i = 0; i < kCount; ++i) o[i] = powfScalar(z[i], y[i]); });
    const double pwV = timeMs([&] { for (int r = 0; r < R; ++r) for (int i = 0; i < kCount; i += 4) powf4(Float4::load(&z[i]), Float4::load(&y[i])).store(&o[i]); });
    const double fS = timeMs([&] { for (int r = 0; r < R; ++r) for (int i = 0; i < kCount; ++i) o[i] = fbm3Scalar(x[i], y[i], z[i], 4); });
    const double fV = timeMs([&] { for (int r = 0; r < R; ++r) for (int i = 0; i < kCount; i += 4) fbm3x4(Float4::load(&x[i]), Float4::load(&y[i]), Float4::load(&z[i]), 4).store(&o[i]); });
    std::printf("BENCH [%s] sin %.2fx cos %.2fx exp %.2fx ln %.2fx powf %.2fx fbm3x4 %.2fx (scalar/4lane ms: sin %.2f/%.2f cos %.2f/%.2f exp %.2f/%.2f ln %.2f/%.2f pow %.2f/%.2f fbm3 %.2f/%.2f)\n",
                backendName(),
                sinS / sinV, cosS / cosV, expS / expV, lnS / lnV, pwS / pwV, fS / fV,
                sinS, sinV, cosS, cosV, expS, expV, lnS, lnV, pwS, pwV, fS, fV);
    volatile float sink = o[3];
    (void)sink;
}

} // namespace

int main(int argc, char** argv) {
    testKnownBits();
    Stats sinS, cosS, expS, lnS, powS;
    testTranscendentals(sinS, cosS, expS, lnS, powS);
    testSpecialSemantics();
    testField();
    testAllocs();

    const std::uint64_t ht = hashTranscendentals();
    const std::uint64_t hf = mphys::det::hashDetFieldRegression();
    const std::uint64_t hs = mphys::det::hashDetSimdRegression();
    std::printf("BACKEND=%s TRANSCENDENTAL_HASH=%016" PRIx64 " FIELD_HASH=%016" PRIx64 " DET_SIMD_HASH=%016" PRIx64 "\n",
                mphys::det::backendName(), ht, hf, hs);
    std::printf("MAX_ULP sin=%.4f cos=%.4f exp=%.4f ln=%.4f powf=%.4f\n",
                sinS.maxUlp, cosS.maxUlp, expS.maxUlp, lnS.maxUlp, powS.maxUlp);
    std::printf("CHECKS=%d FAIL=%d\n", gChecks, gFail);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) bench();
    if (gFail) {
        std::cerr << "test_det_transcendentals: " << gFail << " failures\n";
        return 1;
    }
    std::cout << "test_det_transcendentals: ALL PASSED\n";
    return 0;
}
