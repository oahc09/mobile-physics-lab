// Tessendorf spectrum, dual-real packed FFT, bicubic Hermite sampling and wave mesh.
// Ported from symplect3d PR #125 (087ccbc), src/sea.rs and src/mesh.rs. MIT License,
// Copyright (c) 2026 tuzumi minami; see include/mphys/tessendorf_sea.hpp.

#include "mphys/tessendorf_sea.hpp"

#include "mphys/det_simd.hpp"
#include "mphys/snapshot.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace mphys {
namespace {

constexpr double kGravity = 9.81;
constexpr double kCapillary = 7.2e-5;
constexpr double kTau = 6.283185307179586476925286766559;
constexpr float kMaxCoordinate = 1e18f;

inline float psin(float x) { return det::sinScalar(x); }
inline float pcos(float x) { return det::sinScalar(x + 1.57079632679489661923f); }

// Angular frequency in rad/s of the wavenumber k over the depth d.
double angularFrequency(double k, double depth) {
    const double x = 2.0 * k * depth;
    // tanh(kd), which is 1 to the precision of f64 long before the exponential overflows.
    double tanh;
    if (x < 44.0) {
        const double e = std::expm1(x);
        tanh = e / (e + 2.0);
    } else {
        tanh = 1.0;
    }
    return std::sqrt((kGravity * k + kCapillary * k * k * k) * tanh);
}

// Wave number index of the FFT along one axis; false for the Nyquist index.
bool signedIndex(int index, int n, int& out) {
    if (index < n / 2) { out = index; return true; }
    if (index == n / 2) return false;
    out = index - n;
    return true;
}

// Two numbers in [0, 1) that belong to one wave of one tile.
void randomPair(std::uint32_t seed, std::size_t tile, std::int32_t m, std::int32_t n, double& a,
                double& b) {
    const std::uint32_t wave =
        det::hashU32(det::hashU32(det::hashU32(seed) ^ static_cast<std::uint32_t>(tile)) ^
                          static_cast<std::uint32_t>(m)) ^
        static_cast<std::uint32_t>(n);
    auto unit = [&](std::uint32_t stream) {
        return static_cast<double>(det::hashU32(det::hashU32(wave) ^ stream)) / 4294967296.0;
    };
    a = unit(0x9e3779b9u);
    b = unit(0x7f4a7c15u);
}

bool isPow2(int v) { return v > 0 && (v & (v - 1)) == 0; }

struct Cx { float re, im; };
inline Cx cmul(Cx a, Cx b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
inline Cx cadd(Cx a, Cx b) { return {a.re + b.re, a.im + b.im}; }
inline Cx csub(Cx a, Cx b) { return {a.re - b.re, a.im - b.im}; }

inline Cx load(const std::vector<float>& v, std::size_t i) { return {v[2 * i], v[2 * i + 1]}; }
inline void store(std::vector<float>& v, std::size_t i, Cx c) { v[2 * i] = c.re; v[2 * i + 1] = c.im; }

// x[j] = sum x[k] exp(2 pi i j k / n), in place (Stockham, radix 2).
void fft(const std::vector<float>& twiddle, std::vector<float>& x, std::vector<float>& y, int n) {
    int groups = n / 2, width = 1;
    bool inX = true;
    while (groups >= 1) {
        std::vector<float>& from = inX ? x : y;
        std::vector<float>& to = inX ? y : x;
        const int half = n / 2;
        for (int j = 0; j < groups; ++j) {
            const Cx w = load(twiddle, static_cast<std::size_t>(j * width));
            for (int k = 0; k < width; ++k) {
                const Cx a = load(from, static_cast<std::size_t>(j * width + k));
                const Cx b = load(from, static_cast<std::size_t>(half + j * width + k));
                store(to, static_cast<std::size_t>(2 * j * width + k), cadd(a, b));
                store(to, static_cast<std::size_t>((2 * j + 1) * width + k), cmul(w, csub(a, b)));
            }
        }
        inX = !inX;
        groups /= 2;
        width *= 2;
    }
    if (!inX) std::copy(y.begin(), y.begin() + 2 * n, x.begin());
}

void fft2(const std::vector<float>& twiddle, std::vector<float>& data, std::vector<float>& scratch,
          std::vector<float>& line, std::vector<float>& ping, int n) {
    auto rows = [&](std::vector<float>& d) {
        for (int r = 0; r < n; ++r) {
            // Copy the row into a contiguous buffer of length n.
            std::copy(d.begin() + 2 * r * n, d.begin() + 2 * (r + 1) * n, line.begin());
            // fft needs the row as its own vector; use a view by swapping into a temp.
            fft(twiddle, line, ping, n);
            std::copy(line.begin(), line.begin() + 2 * n, d.begin() + 2 * r * n);
        }
    };
    auto transpose = [&](const std::vector<float>& from, std::vector<float>& to) {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) store(to, static_cast<std::size_t>(j * n + i),
                                              load(from, static_cast<std::size_t>(i * n + j)));
    };
    rows(data);
    transpose(data, scratch);
    rows(scratch);
    transpose(scratch, data);
}

// Weights of the values and derivatives at both ends of a cubic Hermite curve, and their
// derivatives.
inline void hermite(float t, float value[4], float change[4]) {
    const float u = 1.0f - t;
    value[0] = (1.0f + 2.0f * t) * u * u;
    value[1] = t * u * u;
    value[2] = t * t * (1.0f + 2.0f * u);
    value[3] = -t * t * u;
    change[0] = -6.0f * t * u;
    change[1] = u * (1.0f - 3.0f * t);
    change[2] = 6.0f * t * u;
    change[3] = t * (3.0f * t - 2.0f);
}

// Value and slopes of a node field at a finite point.
void sampleNodes(const float* nodes, int n, double step, float x, float z, float& value, float& dx,
                 float& dz) {
    const int mask = n - 1;
    auto axis = [&](float c, int idx[2], float& f) {
        const double u = static_cast<double>(c) / step;
        const double cell = std::floor(u);
        const int i = static_cast<int>(static_cast<std::int64_t>(cell)) & mask;
        idx[0] = i;
        idx[1] = (i + 1) & mask;
        f = static_cast<float>(u - cell);
    };
    int ix[2], iz[2];
    float fx, fz;
    axis(x, ix, fx);
    axis(z, iz, fz);
    float vx[4], cx[4], vz[4], cz[4];
    hermite(fx, vx, cx);
    hermite(fz, vz, cz);
    const float h = static_cast<float>(step);
    value = dx = dz = 0.0f;
    for (int b = 0; b < 2; ++b) {
        for (int a = 0; a < 2; ++a) {
            const float* nd = nodes + 4 * (static_cast<std::size_t>(iz[b]) * n + ix[a]);
            const float v = vx[2 * a], d = vx[2 * a + 1], cv = cx[2 * a], cd = cx[2 * a + 1];
            float level = v * nd[0] + d * h * nd[1];
            float tilt = v * nd[2] + d * h * nd[3];
            value += vz[2 * b] * level + vz[2 * b + 1] * h * tilt;
            dz += cz[2 * b] * level + cz[2 * b + 1] * h * tilt;
            level = cv * nd[0] + cd * h * nd[1];
            tilt = cv * nd[2] + cd * h * nd[3];
            dx += vz[2 * b] * level + vz[2 * b + 1] * h * tilt;
        }
    }
    dx /= h;
    dz /= h;
}

}  // namespace

bool TessendorfSea::init(const SeaTileDesc* tiles, std::size_t tileCount, const SeaWaveBand* bands,
                         std::size_t bandCount, float depth, std::uint32_t seed) {
    tiles_.clear();
    hasFrame_ = hasChoppy_ = false;
    if (!tiles || !bands || tileCount == 0 || bandCount == 0) return false;
    std::size_t texels = 0;
    for (std::size_t i = 0; i < tileCount; ++i) {
        const SeaTileDesc& t = tiles[i];
        if (!isPow2(t.texels) || t.texels < 4) return false;
        const std::size_t nn = static_cast<std::size_t>(t.texels) * static_cast<std::size_t>(t.texels);
        if (nn > kSeaMaxTexels - std::min(texels, kSeaMaxTexels)) return false;
        texels += nn;
        if (!(t.edge >= 1e-3f && t.edge <= 1e6f)) return false;
        if (i > 0 && t.edge >= tiles[i - 1].edge) return false;
    }
    if (std::isnan(depth) || depth <= 0.0f) return false;
    const SeaTileDesc first = tiles[0], last = tiles[tileCount - 1];
    auto positive = [](float v) { return std::isfinite(v) && v > 0.0f; };
    auto notNegative = [](float v) { return std::isfinite(v) && v >= 0.0f; };
    for (std::size_t b = 0; b < bandCount; ++b) {
        const SeaWaveBand& band = bands[b];
        if (!positive(band.wavelength) || !positive(band.width) || !notNegative(band.spread) ||
            !notNegative(band.rms) || band.rms > 1e5f || !std::isfinite(band.directionX) ||
            !std::isfinite(band.directionZ) || (band.directionX == 0.0f && band.directionZ == 0.0f))
            return false;
        if (band.wavelength > first.edge ||
            static_cast<double>(band.wavelength) < 2.0 * static_cast<double>(last.edge) / last.texels)
            return false;
    }

    // Wavenumber ranges of the tiles.
    std::vector<std::pair<double, double>> ranges(tileCount);
    {
        double lower = 0.0;
        for (std::size_t i = 0; i < tileCount; ++i) {
            double upper = std::numeric_limits<double>::infinity();
            if (i + 1 < tileCount) {
                const double samples = 6.0 * static_cast<double>(tiles[i].edge) / tiles[i].texels;
                const double shortest = std::max(samples, static_cast<double>(tiles[i + 1].edge) / 8.0);
                upper = std::max(kTau / shortest, lower);
            }
            ranges[i] = {lower, upper};
            lower = upper;
        }
    }

    struct Wave {
        std::size_t tile;
        std::size_t at;
        double k;
        double ux, uz;
        double chance;
        double phase;
        double area;
    };
    std::vector<Wave> waves;
    for (std::size_t i = 0; i < tileCount; ++i) {
        const int n = tiles[i].texels;
        const double spacing = kTau / static_cast<double>(tiles[i].edge);
        for (int at = 0; at < n * n; ++at) {
            int x, z;
            if (!signedIndex(at % n, n, x) || !signedIndex(at / n, n, z)) continue;
            const double kx = x * spacing, kz = z * spacing;
            const double k = std::sqrt(kx * kx + kz * kz);
            if (k == 0.0 || k < ranges[i].first || k >= ranges[i].second) continue;
            double a, b;
            randomPair(seed, i, x, z, a, b);
            waves.push_back({i, static_cast<std::size_t>(at), k, kx / k, kz / k, -std::log(1.0 - a), b,
                             spacing * spacing});
        }
    }

    std::vector<double> energy(waves.size(), 0.0), share(waves.size(), 0.0);
    for (std::size_t bi = 0; bi < bandCount; ++bi) {
        const SeaWaveBand& band = bands[bi];
        const double peak = kTau / static_cast<double>(band.wavelength);
        double dx = band.directionX, dz = band.directionZ;
        const double len = std::sqrt(dx * dx + dz * dz);
        dx /= len;
        dz /= len;
        const double width = band.width, spread = band.spread;
        double total = 0.0;
        for (std::size_t w = 0; w < waves.size(); ++w) {
            const Wave& wave = waves[w];
            const double off = std::log(wave.k / peak) / width;
            const double half = 0.5 + 0.5 * (wave.ux * dx + wave.uz * dz);
            double fan;
            if (spread == 0.0) fan = 1.0;
            else if (half > 1e-12) fan = std::exp(spread * std::log(half));
            else fan = 0.0;
            share[w] = std::exp(-0.5 * off * off) * fan * wave.area / (wave.k * wave.k) * wave.chance;
            total += share[w];
        }
        if (!(total > 1e-290 && std::isfinite(total))) return false;
        const double rms = band.rms;
        const double scale = rms * rms / total;
        for (std::size_t w = 0; w < waves.size(); ++w) energy[w] += share[w] * scale;
    }

    std::vector<Tile> built(tileCount);
    int maxN = 0;
    for (std::size_t i = 0; i < tileCount; ++i) {
        Tile& t = built[i];
        t.n = tiles[i].texels;
        t.edge = tiles[i].edge;
        t.step = static_cast<double>(t.edge) / t.n;
        const std::size_t nn = static_cast<std::size_t>(t.n) * t.n;
        std::vector<float> start(2 * nn, 0.0f);
        for (std::size_t w = 0; w < waves.size(); ++w) {
            if (waves[w].tile != i) continue;
            const float amplitude = static_cast<float>(std::sqrt(0.5 * energy[w]));
            const float phase = static_cast<float>(kTau * waves[w].phase);
            start[2 * waves[w].at] = pcos(phase) * amplitude;
            start[2 * waves[w].at + 1] = psin(phase) * amplitude;
        }
        t.start.assign(4 * nn, 0.0f);
        t.omega.assign(nn, 0.0);
        const double spacing = kTau / static_cast<double>(t.edge);
        for (int at = 0; at < t.n * t.n; ++at) {
            const int n = t.n;
            const std::size_t mirror =
                static_cast<std::size_t>(((n - at / n) % n) * n + (n - at % n) % n);
            const std::size_t a = static_cast<std::size_t>(at);
            t.start[4 * a] = start[2 * a];
            t.start[4 * a + 1] = start[2 * a + 1];
            t.start[4 * a + 2] = start[2 * mirror];
            t.start[4 * a + 3] = -start[2 * mirror + 1];
            auto kk = [&](int idx) {
                int s;
                return signedIndex(idx, n, s) ? static_cast<double>(s) * spacing : 0.0;
            };
            const double kx = kk(at % n), kz = kk(at / n);
            t.omega[a] = angularFrequency(std::sqrt(kx * kx + kz * kz), static_cast<double>(depth));
        }
        for (auto& nodes : t.nodes) nodes.assign(4 * nn, 0.0f);
        t.twiddle.resize(static_cast<std::size_t>(t.n));
        for (int j = 0; j < t.n / 2; ++j) {
            const float angle = static_cast<float>(kTau * j / t.n);
            t.twiddle[2 * j] = pcos(angle);
            t.twiddle[2 * j + 1] = psin(angle);
        }
        t.across.resize(static_cast<std::size_t>(t.n));
        for (int x = 0; x < t.n; ++x) {
            int s;
            const float kx = signedIndex(x, t.n, s) ? static_cast<float>(s * spacing) : 0.0f;
            t.across[static_cast<std::size_t>(x)] = 1.0f - kx;
        }
        maxN = std::max(maxN, t.n);
    }
    tiles_.swap(built);
    const std::size_t maxNN = static_cast<std::size_t>(maxN) * maxN;
    for (auto* v : {&scratchA_, &scratchB_, &fftScratch_, &lineScratch_, &fftPing_, &shiftBuf_[0], &shiftBuf_[1],
                    &shiftBuf_[2], &shiftBuf_[3]})
        v->assign(2 * maxNN, 0.0f);
    return true;
}

int TessendorfSea::tileTexels(int tile) const {
    if (tile < 0 || tile >= static_cast<int>(tiles_.size())) return 0;
    return tiles_[static_cast<std::size_t>(tile)].n;
}

const float* TessendorfSea::tileNodes(int tile, int field) const {
    if (tile < 0 || tile >= static_cast<int>(tiles_.size()) || field < 0 || field > 2) return nullptr;
    return tiles_[static_cast<std::size_t>(tile)].nodes[field].data();
}

void TessendorfSea::spectrum(Tile& tile, double t, std::vector<float>& height,
                             std::vector<float>& steep) const {
    const int n = tile.n;
    const double spacing = kTau / static_cast<double>(tile.edge);
    std::fill(height.begin(), height.begin() + 2 * n * n, 0.0f);
    std::fill(steep.begin(), steep.begin() + 2 * n * n, 0.0f);
    for (int z = 0; z < n; ++z) {
        int sz;
        const float kz = signedIndex(z, n, sz) ? static_cast<float>(sz * spacing) : 0.0f;
        for (int x = 0; x < n; ++x) {
            const std::size_t at = static_cast<std::size_t>(z * n + x);
            const float* s = &tile.start[4 * at];
            const bool still = s[0] == 0.0f && s[1] == 0.0f && s[2] == 0.0f && s[3] == 0.0f;
            if (still) continue;
            const double turns = tile.omega[at] * t / kTau;
            const float phase = static_cast<float>((turns - std::nearbyint(turns)) * kTau);
            const float sn = psin(phase), cs = pcos(phase);
            // along * exp(-i w t) + against * exp(+i w t)
            const Cx a = cmul({s[0], s[1]}, {cs, -sn});
            const Cx b = cmul({s[2], s[3]}, {cs, sn});
            const Cx hh = cadd(a, b);
            const float across = tile.across[static_cast<std::size_t>(x)];
            store(height, at, {hh.re * across, hh.im * across});
            store(steep, at, {-hh.im * (kz * across), hh.re * (kz * across)});
        }
    }
}

void TessendorfSea::shiftSpectrum(const Tile& tile, const std::vector<float>& height,
                                  std::vector<float> out[4]) const {
    const int n = tile.n;
    const double spacing = kTau / static_cast<double>(tile.edge);
    auto wavenumber = [&](int i) {
        int s;
        return signedIndex(i, n, s) ? static_cast<float>(s * spacing) : 0.0f;
    };
    for (int i = 0; i < 4; ++i) std::fill(out[i].begin(), out[i].begin() + 2 * n * n, 0.0f);
    for (int z = 0; z < n; ++z) {
        const float kz = wavenumber(z);
        for (int x = 0; x < n; ++x) {
            const float kx = wavenumber(x);
            const float k = std::sqrt(kx * kx + kz * kz);
            if (k == 0.0f) continue;
            const std::size_t at = static_cast<std::size_t>(z * n + x);
            const Cx g = load(height, at);
            const Cx turned{-g.im, g.re};
            const float ux = kx / k, uz = kz / k;
            store(out[0], at, {turned.re * ux, turned.im * ux});
            store(out[1], at, {g.re * (-ux * kz), g.im * (-ux * kz)});
            store(out[2], at, {turned.re * uz, turned.im * uz});
            store(out[3], at, {g.re * (-uz * kz), g.im * (-uz * kz)});
        }
    }
}

void TessendorfSea::toTile(Tile& tile, std::vector<float>& first, std::vector<float>& second,
                           std::vector<float>& nodes) {
    const int n = tile.n;
    fft2(tile.twiddle, first, fftScratch_, lineScratch_, fftPing_, n);
    fft2(tile.twiddle, second, fftScratch_, lineScratch_, fftPing_, n);
    for (int i = 0; i < n * n; ++i) {
        const std::size_t a = static_cast<std::size_t>(i);
        nodes[4 * a] = first[2 * a];
        nodes[4 * a + 1] = first[2 * a + 1];
        nodes[4 * a + 2] = second[2 * a];
        nodes[4 * a + 3] = second[2 * a + 1];
    }
}

float TessendorfSea::tileBound(const Tile& tile) const {
    const float third = static_cast<float>(tile.step) / 3.0f;
    float bound = 0.0f;
    const std::size_t nn = static_cast<std::size_t>(tile.n) * tile.n;
    for (std::size_t i = 0; i < nn; ++i) {
        const float* nd = &tile.nodes[0][4 * i];
        const float x = nd[1] * third, z = nd[2] * third, xz = nd[3] * third * third;
        for (int a = -1; a <= 1; ++a)
            for (int b = -1; b <= 1; ++b) {
                const float v = std::fabs(nd[0] + a * x + b * z + a * b * xz);
                bound = v > bound ? v : bound;
            }
    }
    return bound;
}

bool TessendorfSea::evaluate(float t) { return evaluateImpl(t, false); }
bool TessendorfSea::evaluateChoppy(float t) { return evaluateImpl(t, true); }

bool TessendorfSea::evaluateImpl(float t, bool choppy) {
    if (tiles_.empty() || !std::isfinite(t)) return false;
    float maxHeight = 0.0f;
    for (Tile& tile : tiles_) {
        spectrum(tile, static_cast<double>(t), scratchA_, scratchB_);
        if (choppy) shiftSpectrum(tile, scratchA_, shiftBuf_);
        toTile(tile, scratchA_, scratchB_, tile.nodes[0]);
        if (choppy) {
            toTile(tile, shiftBuf_[0], shiftBuf_[1], tile.nodes[1]);
            toTile(tile, shiftBuf_[2], shiftBuf_[3], tile.nodes[2]);
        }
        maxHeight += tileBound(tile);
    }
    maxHeight_ = maxHeight * 1.0001f;
    time_ = t;
    hasFrame_ = true;
    hasChoppy_ = choppy;
    return true;
}

float TessendorfSea::height(float x, float z) const {
    if (!std::isfinite(x) || !std::isfinite(z)) return std::numeric_limits<float>::quiet_NaN();
    float sum = 0.0f;
    for (const Tile& tile : tiles_) {
        float v, dx, dz;
        sampleNodes(tile.nodes[0].data(), tile.n, tile.step, x, z, v, dx, dz);
        sum += v;
    }
    return sum;
}

void TessendorfSea::slope(float x, float z, float& dx, float& dz) const {
    dx = dz = 0.0f;
    if (!std::isfinite(x) || !std::isfinite(z)) return;
    for (const Tile& tile : tiles_) {
        float v, sx, sz;
        sampleNodes(tile.nodes[0].data(), tile.n, tile.step, x, z, v, sx, sz);
        dx += sx;
        dz += sz;
    }
}

ChoppySeaSample TessendorfSea::sampleChoppy(float x, float z) const {
    ChoppySeaSample s;
    if (!std::isfinite(x) || !std::isfinite(z)) {
        s.height = std::numeric_limits<float>::quiet_NaN();
        return s;
    }
    s.height = height(x, z);
    slope(x, z, s.slopeX, s.slopeZ);
    if (!hasChoppy_) return s;
    for (const Tile& tile : tiles_) {
        float xv, xdx, xdz, zv, zdx, zdz;
        sampleNodes(tile.nodes[1].data(), tile.n, tile.step, x, z, xv, xdx, xdz);
        sampleNodes(tile.nodes[2].data(), tile.n, tile.step, x, z, zv, zdx, zdz);
        s.shiftX += xv;
        s.shiftZ += zv;
        s.shiftDxX += xdx;
        s.shiftDxZ += zdx;
        s.shiftDzX += zdx;
        s.shiftDzZ += zdz;
    }
    return s;
}

std::uint64_t TessendorfSea::stateHash() const {
    std::uint64_t h = kFnv1a64Offset;
    hashU32(h, hasFrame_ ? 1u : 0u);
    hashU32(h, hasChoppy_ ? 1u : 0u);
    hashF32(h, time_);
    hashF32(h, maxHeight_);
    hashU64(h, tiles_.size());
    for (const Tile& tile : tiles_) {
        hashU32(h, static_cast<std::uint32_t>(tile.n));
        const int fields = hasChoppy_ ? 3 : 1;
        for (int f = 0; f < fields; ++f)
            hashBytes(h, tile.nodes[f].data(), tile.nodes[f].size() * sizeof(float));
    }
    return h;
}


bool buildWaveMesh(const TessendorfSea& sea, const WaveGrid& grid, WaveMesh& out) {
    if (!sea.hasChoppy()) return false;
    const int nx = grid.cellsX, nz = grid.cellsZ;
    if (nx <= 0 || nz <= 0) return false;
    if (static_cast<std::size_t>(nx) * static_cast<std::size_t>(nz) > kMaxWaveCells) return false;
    auto inRange = [](float v) { return std::isfinite(v) && std::fabs(v) <= 1e6f; };
    if (!inRange(grid.originX) || !inRange(grid.originZ) || !inRange(grid.sizeX) ||
        !inRange(grid.sizeZ) || grid.sizeX <= 0.0f || grid.sizeZ <= 0.0f)
        return false;
    if (!(grid.choppiness >= 0.0f && grid.choppiness <= 4.0f) || !std::isfinite(grid.foldJacobian))
        return false;
    if (grid.maxSpray > kMaxSpray) return false;

    const std::size_t cols = static_cast<std::size_t>(nx) + 1;
    const std::size_t count = cols * (static_cast<std::size_t>(nz) + 1);
    // Validation pass first, so a failure leaves 'out' unchanged.
    for (int row = 0; row <= nz; ++row) {
        const float fv = static_cast<float>(row) / static_cast<float>(nz);
        for (int col = 0; col <= nx; ++col) {
            const float fu = static_cast<float>(col) / static_cast<float>(nx);
            const float rx = grid.originX + grid.sizeX * fu;
            const float rz = grid.originZ + grid.sizeZ * fv;
            const ChoppySeaSample smp = sea.sampleChoppy(rx, rz);
            const float px = rx + grid.choppiness * smp.shiftX;
            const float pz = rz + grid.choppiness * smp.shiftZ;
            if (!std::isfinite(px) || !std::isfinite(smp.height) || !std::isfinite(pz) ||
                std::fabs(px) > kMaxCoordinate || std::fabs(smp.height) > kMaxCoordinate ||
                std::fabs(pz) > kMaxCoordinate)
                return false;
        }
    }

    for (auto* v : {&out.px, &out.py, &out.pz, &out.nx, &out.ny, &out.nz, &out.tx, &out.ty, &out.tz,
                    &out.u, &out.v})
        v->resize(count);
    out.jacobians.resize(count);
    out.columns = nx + 1;
    out.rows = nz + 1;

    const float c = grid.choppiness;
    for (int row = 0; row <= nz; ++row) {
        const float fv = static_cast<float>(row) / static_cast<float>(nz);
        for (int col = 0; col <= nx; ++col) {
            const float fu = static_cast<float>(col) / static_cast<float>(nx);
            const float rx = grid.originX + grid.sizeX * fu;
            const float rz = grid.originZ + grid.sizeZ * fv;
            const ChoppySeaSample smp = sea.sampleChoppy(rx, rz);
            const std::size_t i = static_cast<std::size_t>(row) * cols + static_cast<std::size_t>(col);
            out.px[i] = rx + c * smp.shiftX;
            out.py[i] = smp.height;
            out.pz[i] = rz + c * smp.shiftZ;
            // Tangents along x and z of the displaced surface.
            const float axx = 1.0f + c * smp.shiftDxX, axy = smp.slopeX, axz = c * smp.shiftDxZ;
            const float azx = c * smp.shiftDzX, azy = smp.slopeZ, azz = 1.0f + c * smp.shiftDzZ;
            // normal = along_z cross along_x; its height is the Jacobian.
            const float crx = azy * axz - azz * axy;
            const float cry = azz * axx - azx * axz;
            const float crz = azx * axy - azy * axx;
            out.jacobians[i] = cry;
            const float nl = std::sqrt(crx * crx + cry * cry + crz * crz);
            if (nl > 0.0f && std::isfinite(nl)) {
                out.nx[i] = crx / nl;
                out.ny[i] = cry / nl;
                out.nz[i] = crz / nl;
            } else {
                out.nx[i] = 0.0f;
                out.ny[i] = 1.0f;
                out.nz[i] = 0.0f;
            }
            const float tl = std::sqrt(axx * axx + axy * axy + axz * axz);
            if (tl > 0.0f && std::isfinite(tl)) {
                out.tx[i] = axx / tl;
                out.ty[i] = axy / tl;
                out.tz[i] = axz / tl;
            } else {
                out.tx[i] = 1.0f;
                out.ty[i] = 0.0f;
                out.tz[i] = 0.0f;
            }
            out.u[i] = fu;
            out.v[i] = fv;
        }
    }

    out.triangles.clear();
    out.culledTriangles = 0;
    out.triangles.reserve(6 * static_cast<std::size_t>(nx) * static_cast<std::size_t>(nz));
    out.foldScratch.reserve(count);
    out.spray.reserve(std::min(grid.maxSpray, count));
    const std::uint32_t columns = static_cast<std::uint32_t>(nx) + 1;
    auto hasArea = [&](std::uint32_t a, std::uint32_t b, std::uint32_t cc) {
        const double ax = out.px[a], ay = out.py[a], az = out.pz[a];
        const double abx = out.px[b] - ax, aby = out.py[b] - ay, abz = out.pz[b] - az;
        const double acx = out.px[cc] - ax, acy = out.py[cc] - ay, acz = out.pz[cc] - az;
        const double cx = aby * acz - abz * acy;
        const double cy = abz * acx - abx * acz;
        const double cz = abx * acy - aby * acx;
        const double area2 = cx * cx + cy * cy + cz * cz;
        return area2 > 1e-14 * (abx * abx + aby * aby + abz * abz) * (acx * acx + acy * acy + acz * acz);
    };
    for (std::uint32_t row = 1; row <= static_cast<std::uint32_t>(nz); ++row) {
        for (std::uint32_t col = 1; col < columns; ++col) {
            const std::uint32_t d = row * columns + col;
            const std::uint32_t a = d - columns - 1, b = d - columns, cc = d - 1;
            const std::uint32_t tris[2][3] = {{a, cc, b}, {b, cc, d}};
            for (const auto& tri : tris) {
                if (hasArea(tri[0], tri[1], tri[2])) {
                    out.triangles.push_back(tri[0]);
                    out.triangles.push_back(tri[1]);
                    out.triangles.push_back(tri[2]);
                } else {
                    ++out.culledTriangles;
                }
            }
        }
    }

    out.foldScratch.clear();
    for (std::size_t i = 0; i < count; ++i)
        if (out.jacobians[i] < grid.foldJacobian) out.foldScratch.push_back(static_cast<std::uint32_t>(i));
    out.folding = out.foldScratch.size();
    std::sort(out.foldScratch.begin(), out.foldScratch.end(), [&](std::uint32_t a, std::uint32_t b) {
        const float ja = out.jacobians[a], jb = out.jacobians[b];
        if (ja < jb) return true;
        if (jb < ja) return false;
        return a < b;
    });
    const std::size_t take = std::min(grid.maxSpray, out.foldScratch.size());
    out.spray.resize(take);
    for (std::size_t k = 0; k < take; ++k) {
        const std::uint32_t i = out.foldScratch[k];
        SprayPoint& p = out.spray[k];
        p.px = out.px[i];
        p.py = out.py[i];
        p.pz = out.pz[i];
        p.nx = out.nx[i];
        p.ny = out.ny[i];
        p.nz = out.nz[i];
        p.jacobian = out.jacobians[i];
        p.vertex = i;
    }
    return true;
}

std::uint64_t WaveMesh::stateHash() const {
    std::uint64_t h = kFnv1a64Offset;
    hashU32(h, static_cast<std::uint32_t>(columns));
    hashU32(h, static_cast<std::uint32_t>(rows));
    for (const auto* v : {&px, &py, &pz, &nx, &ny, &nz, &tx, &ty, &tz, &u, &v, &jacobians})
        hashBytes(h, v->data(), v->size() * sizeof(float));
    hashBytes(h, triangles.data(), triangles.size() * sizeof(std::uint32_t));
    hashU64(h, spray.size());
    for (const SprayPoint& s : spray) {
        for (float f : {s.px, s.py, s.pz, s.nx, s.ny, s.nz, s.jacobian}) hashF32(h, f);
        hashU32(h, s.vertex);
    }
    hashU64(h, folding);
    hashU64(h, culledTriangles);
    return h;
}

}  // namespace mphys
