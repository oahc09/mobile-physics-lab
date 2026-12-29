// F1: Dual-resolution 3D Eulerian fire / smoke aerodynamic solver.
// Ported from lejrimostfa/force-field-vfx-threejs, src/gas/*.js.
//
// MIT License
//
// Copyright (c) 2026 lejrimostfa
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "mphys/dual_res_gas.hpp"

#include "mphys/det_simd.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace mphys {

namespace {

inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float minf(float a, float b) { return a < b ? a : b; }
inline float maxf(float a, float b) { return a > b ? a : b; }
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }

inline float smoothstepf(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float len3(float x, float y, float z) { return std::sqrt(x * x + y * y + z * z); }
inline bool finitef(float v) { return std::isfinite(v); }
// Keeps floor()->int conversion defined for NaN / huge backtrace coordinates.
inline float safeCoord(float c) {
    if (!(c > -1.0e6f)) return c == c ? -1.0e6f : 0.0f;
    if (c > 1.0e6f) return 1.0e6f;
    return c;
}

// JavaScript Math.round: halves go toward +infinity.
inline float jsRound(float x) { return std::floor(x + 0.5f); }

inline float sane(float v, float fallback) { return finitef(v) ? v : fallback; }

}  // namespace

template <class F>
void DualResGasSolver::forCells(int count, WorkerPool* pool, F&& fn) const {
    if (pool && pool->threadCount() > 1 && count >= 64) {
        pool->parallelFor(count, [&](int b, int e) {
            for (int i = b; i < e; ++i) fn(i);
        });
    } else {
        for (int i = 0; i < count; ++i) fn(i);
    }
}

bool DualResGasSolver::init(const DualResGasDesc& desc, const DualResGasParams& params) {
    nx_ = 0;
    if (desc.nx <= 0 || desc.ny <= 0 || desc.nz <= 0) return false;
    if (desc.nx % 4 || desc.ny % 4 || desc.nz % 4) return false;
    if (desc.nx > 1024 || desc.ny > 1024 || desc.nz > 1024) return false;
    if (!(desc.worldSize.x > 0.0f) || !(desc.worldSize.y > 0.0f) || !(desc.worldSize.z > 0.0f)) return false;
    if (desc.flowSize < 4 || desc.flowSize > 128 || desc.flowModes < 0 || desc.flowModes > 4096) return false;

    desc_ = desc;
    params_ = params;
    nx_ = desc.nx;
    ny_ = desc.ny;
    nz_ = desc.nz;
    hnx_ = nx_ / 2;
    hny_ = ny_ / 2;
    hnz_ = nz_ / 2;
    hGas_ = desc.worldSize.x / static_cast<float>(nx_);
    hVel_ = desc.worldSize.x / static_cast<float>(hnx_);
    flowSize_ = desc.flowSize;

    const std::size_t gasCells = static_cast<std::size_t>(nx_) * ny_ * nz_;
    const std::size_t velCells = static_cast<std::size_t>(hnx_) * hny_ * hnz_;
    gas_[0].assign(gasCells * 4, 0.0f);
    gas_[1].assign(gasCells * 4, 0.0f);
    gasTmp_.assign(gasCells * 4, 0.0f);
    vel_[0].assign(velCells * 4, 0.0f);
    vel_[1].assign(velCells * 4, 0.0f);
    prs_[0].assign(velCells * 4, 0.0f);
    prs_[1].assign(velCells * 4, 0.0f);
    curl_.assign(velCells * 4, 0.0f);
    fullPrs_[0].clear();
    fullPrs_[1].clear();
    fullVel_.clear();
    bakeFlow(desc.flowModes);
    bakeNoise();
    time_ = 0.0f;
    steps_ = 0;
    lastDiv_ = {};
    return true;
}

void DualResGasSolver::reset() {
    if (!initialized()) return;
    for (auto* f : {&gas_[0], &gas_[1], &gasTmp_, &vel_[0], &vel_[1], &prs_[0], &prs_[1], &curl_}) {
        std::fill(f->begin(), f->end(), 0.0f);
    }
    time_ = 0.0f;
    steps_ = 0;
    lastDiv_ = {};
}

int DualResGasSolver::effectiveJacobiIterations() const {
    int n = params_.jacobiIterations < 0 ? 0 : params_.jacobiIterations;
    if (n > 4096) n = 4096;
    return n + (n & 1);
}

void DualResGasSolver::bakeFlow(int modes) {
    const int size = flowSize_;
    const std::size_t cells = static_cast<std::size_t>(size) * size * size;
    struct Wave { int k[3]; float a[3]; float phase; };
    std::vector<Wave> waves;
    std::uint32_t seed = 777;
    auto rnd = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<float>(seed >> 8) / 16777216.0f;
    };
    while (static_cast<int>(waves.size()) < modes) {
        Wave wv{};
        wv.k[0] = static_cast<int>(jsRound(rnd() * 20.0f - 10.0f));
        wv.k[1] = static_cast<int>(jsRound(rnd() * 20.0f - 10.0f));
        wv.k[2] = static_cast<int>(jsRound(rnd() * 20.0f - 10.0f));
        const float len = len3(static_cast<float>(wv.k[0]), static_cast<float>(wv.k[1]), static_cast<float>(wv.k[2]));
        if (len < 2.0f || len > 10.0f) continue;
        const float r[3] = {rnd() - 0.5f, rnd() - 0.5f, rnd() - 0.5f};
        const float kx = static_cast<float>(wv.k[0]), ky = static_cast<float>(wv.k[1]), kz = static_cast<float>(wv.k[2]);
        float a[3] = {ky * r[2] - kz * r[1], kz * r[0] - kx * r[2], kx * r[1] - ky * r[0]};
        float norm = len3(a[0], a[1], a[2]);
        if (norm == 0.0f) norm = 1.0f;
        const float gain = det::powfScalar(len, -5.0f / 6.0f) / norm;
        for (int c = 0; c < 3; ++c) wv.a[c] = a[c] * gain;
        wv.phase = rnd() * 3.14159265358979323846f * 2.0f;
        waves.push_back(wv);
    }
    std::vector<float> field(cells * 3, 0.0f);
    float peak = 0.0f;
    const float twoPi = 6.28318530717958647692f;
    for (int z = 0; z < size; ++z) {
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                float v[3] = {0.0f, 0.0f, 0.0f};
                for (const Wave& wv : waves) {
                    const float arg = (static_cast<float>(wv.k[0] * x + wv.k[1] * y + wv.k[2] * z) /
                                       static_cast<float>(size)) * twoPi + wv.phase;
                    const float c = det::cosScalar(arg);
                    v[0] += wv.a[0] * c;
                    v[1] += wv.a[1] * c;
                    v[2] += wv.a[2] * c;
                }
                const std::size_t o = (static_cast<std::size_t>(z) * size + y) * size + x;
                for (int c = 0; c < 3; ++c) {
                    field[o * 3 + c] = v[c];
                    peak = maxf(peak, std::fabs(v[c]));
                }
            }
        }
    }
    flowTex_.assign(cells * 4, 255);
    if (!(peak > 0.0f)) peak = 1.0f;
    for (std::size_t i = 0; i < cells; ++i) {
        for (int c = 0; c < 3; ++c) {
            const float q = (field[i * 3 + c] / peak) * 127.5f + 127.5f;
            flowTex_[i * 4 + c] = static_cast<std::uint8_t>(clampf(std::floor(q), 0.0f, 255.0f));
        }
    }
    flowDecoded_.assign(cells * 3, 0.0f);
    for (std::size_t i = 0; i < cells; ++i) {
        for (int c = 0; c < 3; ++c) {
            flowDecoded_[i * 3 + c] = static_cast<float>(flowTex_[i * 4 + c]) / 255.0f * 2.0f - 1.0f;
        }
    }
}

void DualResGasSolver::bakeNoise() {
    const int size = 32;
    noiseTex_.assign(static_cast<std::size_t>(size) * size * size * 4, 0);
    std::uint32_t seed = 12345;
    for (std::size_t i = 0; i < noiseTex_.size(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        noiseTex_[i] = static_cast<std::uint8_t>(seed >> 24);
    }
}

// ---------------------------------------------------------------- sampling

void DualResGasSolver::sampleGasGrid(const float* f, int nx, int ny, int nz, float u, float v, float w,
                                     float out[4]) const {
    const float cx = safeCoord(u * static_cast<float>(nx) - 0.5f);
    const float cy = safeCoord(v * static_cast<float>(ny) - 0.5f);
    const float cz = safeCoord(w * static_cast<float>(nz) - 0.5f);
    const float fx0 = std::floor(cx), fy0 = std::floor(cy), fz0 = std::floor(cz);
    const float tx = cx - fx0, ty = cy - fy0, tz = cz - fz0;
    const int ix = static_cast<int>(fx0), iy = static_cast<int>(fy0), iz = static_cast<int>(fz0);
    const int x0 = clampi(ix, nx - 1), x1 = clampi(ix + 1, nx - 1);
    const int y0 = clampi(iy, ny - 1), y1 = clampi(iy + 1, ny - 1);
    const int z0 = clampi(iz, nz - 1), z1 = clampi(iz + 1, nz - 1);
    auto idx = [&](int x, int y, int z) { return ((static_cast<std::size_t>(z) * ny + y) * nx + x) * 4; };
    for (int c = 0; c < 4; ++c) {
        const float c00 = lerpf(f[idx(x0, y0, z0) + c], f[idx(x1, y0, z0) + c], tx);
        const float c10 = lerpf(f[idx(x0, y1, z0) + c], f[idx(x1, y1, z0) + c], tx);
        const float c01 = lerpf(f[idx(x0, y0, z1) + c], f[idx(x1, y0, z1) + c], tx);
        const float c11 = lerpf(f[idx(x0, y1, z1) + c], f[idx(x1, y1, z1) + c], tx);
        out[c] = lerpf(lerpf(c00, c10, ty), lerpf(c01, c11, ty), tz);
    }
}

namespace {
inline int wrapi(int v, int n) {
    v %= n;
    return v < 0 ? v + n : v;
}
}  // namespace

void DualResGasSolver::sampleFlow(float wx, float wy, float wz, float period, float sx, float sy, float sz,
                                  float out[3]) const {
    const int n = flowSize_;
    const float u = wx / period + sx, v = wy / period + sy, w = wz / period + sz;
    const float cx = u * static_cast<float>(n) - 0.5f;
    const float cy = v * static_cast<float>(n) - 0.5f;
    const float cz = w * static_cast<float>(n) - 0.5f;
    const float fx = std::floor(cx), fy = std::floor(cy), fz = std::floor(cz);
    const float tx = cx - fx, ty = cy - fy, tz = cz - fz;
    // Guard against huge coordinates overflowing the int conversion.
    const float wx0 = fx - std::floor(fx / static_cast<float>(n)) * static_cast<float>(n);
    const float wy0 = fy - std::floor(fy / static_cast<float>(n)) * static_cast<float>(n);
    const float wz0 = fz - std::floor(fz / static_cast<float>(n)) * static_cast<float>(n);
    const int ix = wrapi(static_cast<int>(wx0), n), iy = wrapi(static_cast<int>(wy0), n), iz = wrapi(static_cast<int>(wz0), n);
    const int x1 = wrapi(ix + 1, n), y1 = wrapi(iy + 1, n), z1 = wrapi(iz + 1, n);
    auto at = [&](int x, int y, int z, int c) {
        return static_cast<float>(flowTex_[((static_cast<std::size_t>(z) * n + y) * n + x) * 4 + c]) / 255.0f;
    };
    for (int c = 0; c < 3; ++c) {
        const float c00 = lerpf(at(ix, iy, iz, c), at(x1, iy, iz, c), tx);
        const float c10 = lerpf(at(ix, y1, iz, c), at(x1, y1, iz, c), tx);
        const float c01 = lerpf(at(ix, iy, z1, c), at(x1, iy, z1, c), tx);
        const float c11 = lerpf(at(ix, y1, z1, c), at(x1, y1, z1, c), tx);
        out[c] = lerpf(lerpf(c00, c10, ty), lerpf(c01, c11, ty), tz) * 2.0f - 1.0f;
    }
}

float DualResGasSolver::sampleNoise(float u, float v, float w, int channel) const {
    const int n = 32;
    const float cx = u * n - 0.5f, cy = v * n - 0.5f, cz = w * n - 0.5f;
    const float fx = std::floor(cx), fy = std::floor(cy), fz = std::floor(cz);
    const float tx = cx - fx, ty = cy - fy, tz = cz - fz;
    auto wr = [&](float f) {
        float r = f - std::floor(f / static_cast<float>(n)) * static_cast<float>(n);
        return wrapi(static_cast<int>(r), n);
    };
    const int ix = wr(fx), iy = wr(fy), iz = wr(fz);
    const int x1 = wrapi(ix + 1, n), y1 = wrapi(iy + 1, n), z1 = wrapi(iz + 1, n);
    auto at = [&](int x, int y, int z) {
        return static_cast<float>(noiseTex_[((static_cast<std::size_t>(z) * n + y) * n + x) * 4 + channel]) / 255.0f;
    };
    const float c00 = lerpf(at(ix, iy, iz), at(x1, iy, iz), tx);
    const float c10 = lerpf(at(ix, y1, iz), at(x1, y1, iz), tx);
    const float c01 = lerpf(at(ix, iy, z1), at(x1, iy, z1), tx);
    const float c11 = lerpf(at(ix, y1, z1), at(x1, y1, z1), tx);
    return lerpf(lerpf(c00, c10, ty), lerpf(c01, c11, ty), tz);
}

// ---------------------------------------------------------------- sources helpers

void DualResGasSolver::beamAt(float wx, float wy, float wz, float& core, float& pulse, float& t, GasVec3& dir) const {
    const DualResGasParams& p = params_;
    const float abx = p.target.x - p.nozzle.x, aby = p.target.y - p.nozzle.y, abz = p.target.z - p.nozzle.z;
    const float ab2 = abx * abx + aby * aby + abz * abz;
    const float dx = wx - p.nozzle.x, dy = wy - p.nozzle.y, dz = wz - p.nozzle.z;
    t = ab2 > 0.0f ? clampf((dx * abx + dy * aby + dz * abz) / ab2, 0.0f, 1.0f) : 0.0f;
    const float wobN0 = sampleNoise(t * 0.12f, time_ * 0.05f, 0.3f, 0) - 0.5f;
    const float wobN1 = sampleNoise(t * 0.12f, time_ * 0.05f, 0.3f, 1) - 0.5f;
    const float wobN2 = sampleNoise(t * 0.12f, time_ * 0.05f, 0.3f, 2) - 0.5f;
    const float ax = p.nozzle.x + abx * t + wobN0 * t * 1.3f;
    const float ay = p.nozzle.y + aby * t + wobN1 * t * 1.3f;
    const float az = p.nozzle.z + abz * t + wobN2 * t * 1.3f;
    const float licks = sampleNoise(t * 0.6f - time_ * 0.55f, time_ * 0.12f, 0.5f, 0) * 1.3f + 0.35f;
    const float radius = lerpf(p.beamR0, p.beamR1, t) * licks;
    const float dist = len3(wx - ax, wy - ay, wz - az);
    core = (1.0f - smoothstepf(radius * 0.3f, radius, dist)) * p.beamOn;
    pulse = sampleNoise(t * 0.4f - time_ * 0.4f, 0.2f, 0.7f, 0) * 1.6f;
    const float abl = std::sqrt(ab2);
    if (abl > 0.0f) dir = {abx / abl, aby / abl, abz / abl};
    else dir = {1.0f, 0.0f, 0.0f};
}

void DualResGasSolver::windAt(GasVec3& wind, GasVec3& ahead) const {
    const float fx = (params_.target.x - params_.nozzle.x);
    const float fz = (params_.target.z - params_.nozzle.z);
    const float l = std::sqrt(fx * fx + fz * fz);
    if (l > 0.0f) ahead = {fx / l, 0.0f, fz / l};
    else ahead = {1.0f, 0.0f, 0.0f};
    wind = {ahead.x * params_.wind, 0.0f, ahead.z * params_.wind};
}

float DualResGasSolver::spongeAt(float u, float v, float w) const {
    const float edge = minf(minf(u, 1.0f - u), minf(w, minf((1.0f - w) * 0.45f, 1.0f - v)));
    return smoothstepf(0.0f, 0.09f, edge);
}

bool DualResGasSolver::solidAt(float wx, float wy, float wz) const {
    const float dx = wx - params_.shieldC.x, dy = wy - params_.shieldC.y, dz = wz - params_.shieldC.z;
    return len3(dx, dy, dz) < params_.shieldR;
}

GasVec3 DualResGasSolver::gasCellWorld(int x, int y, int z) const {
    return {desc_.worldMin.x + (static_cast<float>(x) + 0.5f) / static_cast<float>(nx_) * desc_.worldSize.x,
            desc_.worldMin.y + (static_cast<float>(y) + 0.5f) / static_cast<float>(ny_) * desc_.worldSize.y,
            desc_.worldMin.z + (static_cast<float>(z) + 0.5f) / static_cast<float>(nz_) * desc_.worldSize.z};
}

GasVec3 DualResGasSolver::velCellWorld(int x, int y, int z) const {
    return {desc_.worldMin.x + (static_cast<float>(x) + 0.5f) / static_cast<float>(hnx_) * desc_.worldSize.x,
            desc_.worldMin.y + (static_cast<float>(y) + 0.5f) / static_cast<float>(hny_) * desc_.worldSize.y,
            desc_.worldMin.z + (static_cast<float>(z) + 0.5f) / static_cast<float>(hnz_) * desc_.worldSize.z};
}

// ---------------------------------------------------------------- advection

void DualResGasSolver::backtrace(const float* vel, float u, float v, float w, float sizeX, float sizeY, float sizeZ,
                                 float dt, float out[3]) const {
    const float sx = dt / sizeX, sy = dt / sizeY, sz = dt / sizeZ;
    float v1[4];
    sampleGasGrid(vel, hnx_, hny_, hnz_, u, v, w, v1);
    float v2[4];
    sampleGasGrid(vel, hnx_, hny_, hnz_, u - v1[0] * sx * 0.5f, v - v1[1] * sy * 0.5f, w - v1[2] * sz * 0.5f, v2);
    out[0] = u - v2[0] * sx;
    out[1] = v - v2[1] * sy;
    out[2] = w - v2[2] * sz;
}

void DualResGasSolver::gasBacktrace(float u, float v, float w, float out[3]) const {
    const GasVec3& S = desc_.worldSize;
    const float wx = u * S.x, wy = v * S.y, wz = w * S.z;
    const float t = time_;
    float f1[3], f2[3], vel[4];
    sampleFlow(wx, wy, wz, 4.5f, t * 0.09f, t * 0.09f, t * 0.09f, f1);
    sampleFlow(wz, wx, wy, 2.3f, t * -0.13f, t * -0.13f, t * -0.13f, f2);
    sampleGasGrid(vel_[0].data(), hnx_, hny_, hnz_, u, v, w, vel);
    const float amp = (len3(vel[0], vel[1], vel[2]) * 0.06f + 0.15f) * params_.subgrid;
    backtrace(vel_[0].data(), u, v, w, S.x, S.y, S.z, params_.dt, out);
    out[0] -= (f1[0] + f2[0] * 0.7f) * amp * (params_.dt / S.x);
    out[1] -= (f1[1] + f2[1] * 0.7f) * amp * (params_.dt / S.y);
    out[2] -= (f1[2] + f2[2] * 0.7f) * amp * (params_.dt / S.z);
}

void DualResGasSolver::advectGasForward(WorkerPool* pool) {
    const float* src = gas_[0].data();
    float* dst = gasTmp_.data();
    forCells(nz_, pool, [&](int z) {
        for (int y = 0; y < ny_; ++y) {
            for (int x = 0; x < nx_; ++x) {
                const float u = (x + 0.5f) / nx_, v = (y + 0.5f) / ny_, w = (z + 0.5f) / nz_;
                float b[3];
                gasBacktrace(u, v, w, b);
                float s[4];
                sampleGasGrid(src, nx_, ny_, nz_, b[0], b[1], b[2], s);
                float* o = dst + gi(x, y, z);
                for (int c = 0; c < 4; ++c) o[c] = s[c];
            }
        }
    });
}

void DualResGasSolver::advectGasCorrect(WorkerPool* pool) {
    const float* src = gas_[0].data();
    const float* tmp = gasTmp_.data();
    float* dst = gas_[1].data();
    const bool mc = params_.macCormack;
    forCells(nz_, pool, [&](int z) {
        for (int y = 0; y < ny_; ++y) {
            for (int x = 0; x < nx_; ++x) {
                float* o = dst + gi(x, y, z);
                const float* hat = tmp + gi(x, y, z);
                if (!mc) {
                    for (int c = 0; c < 4; ++c) o[c] = hat[c];
                    continue;
                }
                const float u = (x + 0.5f) / nx_, v = (y + 0.5f) / ny_, w = (z + 0.5f) / nz_;
                float from[3];
                gasBacktrace(u, v, w, from);
                float bar[4];
                sampleGasGrid(tmp, nx_, ny_, nz_, u * 2.0f - from[0], v * 2.0f - from[1], w * 2.0f - from[2], bar);
                const int bx = static_cast<int>(std::floor(safeCoord(from[0] * nx_ - 0.5f)));
                const int by = static_cast<int>(std::floor(safeCoord(from[1] * ny_ - 0.5f)));
                const int bz = static_cast<int>(std::floor(safeCoord(from[2] * nz_ - 0.5f)));
                const float* me = src + gi(x, y, z);
                for (int c = 0; c < 4; ++c) {
                    const float fixed = hat[c] + (me[c] - bar[c]) * 0.5f;
                    float lo = 0.0f, hi = 0.0f;
                    bool first = true;
                    for (int dz = 0; dz < 2; ++dz) {
                        for (int dy = 0; dy < 2; ++dy) {
                            for (int dx = 0; dx < 2; ++dx) {
                                const float val = src[gi(clampi(bx + dx, nx_ - 1), clampi(by + dy, ny_ - 1),
                                                         clampi(bz + dz, nz_ - 1)) + c];
                                if (first) { lo = hi = val; first = false; }
                                else { lo = minf(lo, val); hi = maxf(hi, val); }
                            }
                        }
                    }
                    o[c] = maxf(minf(fixed, hi), lo);
                }
            }
        }
    });
}

void DualResGasSolver::gasSources(WorkerPool* pool) {
    const DualResGasParams& p = params_;
    const float dt = p.dt;
    const float* in = gas_[1].data();
    float* out = gas_[0].data();
    const bool enabled = p.sourcesEnabled;
    forCells(nz_, pool, [&](int z) {
        for (int y = 0; y < ny_; ++y) {
            for (int x = 0; x < nx_; ++x) {
                const int o = gi(x, y, z);
                if (!enabled) {
                    for (int c = 0; c < 4; ++c) out[o + c] = in[o + c];
                    continue;
                }
                const GasVec3 wp = gasCellWorld(x, y, z);
                const float u = (x + 0.5f) / nx_, v = (y + 0.5f) / ny_, w = (z + 0.5f) / nz_;
                float T = in[o], soot = in[o + 1], dust = in[o + 2], fuel = in[o + 3];

                float core, pulse, t;
                GasVec3 dir;
                beamAt(wp.x, wp.y, wp.z, core, pulse, t, dir);
                fuel = maxf(fuel, core * pulse * smoothstepf(0.55f, 0.9f, t));
                T = maxf(T, core * 0.8f + smoothstepf(0.65f, 1.0f, core) * pulse * 1.25f);

                // Impact: the jet feeds a fire on the shield skin.
                float cx = p.nozzle.x - p.shieldC.x, cy = p.nozzle.y - p.shieldC.y, cz = p.nozzle.z - p.shieldC.z;
                const float cl = len3(cx, cy, cz);
                if (cl > 0.0f) { cx /= cl; cy /= cl; cz /= cl; }
                const float kx = p.shieldC.x + cx * (p.shieldR + 0.35f);
                const float ky = p.shieldC.y + cy * (p.shieldR + 0.35f);
                const float kz = p.shieldC.z + cz * (p.shieldR + 0.35f);
                const float ox = wp.x - kx, oy = wp.y - ky, oz = wp.z - kz;
                const float gust = sampleNoise(wp.x * 0.05f + time_ * 0.25f, wp.y * 0.05f + 0.6f, wp.z * 0.05f + 0.1f, 0) * 1.4f;
                const float flare = det::expScalar((ox * ox + oy * oy + oz * oz) * -0.9f) * p.beamOn * gust;
                fuel = maxf(fuel, flare);
                T = maxf(T, flare * 1.9f);

                const float burn = minf(fuel, p.burnRate * dt * smoothstepf(0.1f, 0.28f, T));
                fuel -= burn;
                T += burn * p.heat;

                // Speed relative to the wind: slow gas cools faster and turns into soot.
                float vel[4];
                sampleGasGrid(vel_[0].data(), hnx_, hny_, hnz_, u, v, w, vel);
                GasVec3 wind, ahead;
                windAt(wind, ahead);
                const float slow = 1.0f - smoothstepf(5.0f, 16.0f, len3(vel[0] - wind.x, vel[1] - wind.y, vel[2] - wind.z));
                const float before = T;
                T = maxf(T * det::expScalar(-p.cool * (slow * 1.2f + 1.0f) * dt) - T * T * T * T * dt * 0.4f, 0.0f);
                soot += (before - T) * p.sootYield * slow * (1.0f - smoothstepf(0.35f, 0.95f, T));
                soot *= det::expScalar(-p.sootFade * dt);
                const float clearing = smoothstepf(0.15f, 0.9f, wp.y) * 7.0f;
                dust *= det::expScalar(-(p.dustFade + clearing) * dt);
                const float lift = maxf(len3(vel[0], 0.0f, vel[2]) - 2.5f, 0.0f) * det::expScalar(-wp.y * 3.2f);
                dust += lift * sampleNoise(wp.x * 0.045f, wp.y * 0.1f, wp.z * 0.045f, 0) * dt * 0.6f;

                const float d = len3(wp.x - p.shieldC.x, wp.y - p.shieldC.y, wp.z - p.shieldC.z);
                const float outside = smoothstepf(p.shieldR - 0.12f, p.shieldR + 0.12f, d);
                const float keep = outside * spongeAt(u, v, w);
                out[o] = minf(T * keep, 4.0f);
                out[o + 1] = minf(soot * keep, 4.0f);
                out[o + 2] = minf(dust * keep, 4.0f);
                out[o + 3] = minf(fuel * keep, 1.0f);
            }
        }
    });
}

void DualResGasSolver::advectVel(WorkerPool* pool) {
    const float* src = vel_[0].data();
    float* dst = vel_[1].data();
    const GasVec3& S = desc_.worldSize;
    const float dt = params_.dt;
    forCells(hnz_, pool, [&](int z) {
        for (int y = 0; y < hny_; ++y) {
            for (int x = 0; x < hnx_; ++x) {
                const float u = (x + 0.5f) / hnx_, v = (y + 0.5f) / hny_, w = (z + 0.5f) / hnz_;
                float b[3], s[4];
                backtrace(src, u, v, w, S.x, S.y, S.z, dt, b);
                sampleGasGrid(src, hnx_, hny_, hnz_, b[0], b[1], b[2], s);
                float* o = dst + vi(x, y, z);
                o[0] = s[0];
                o[1] = s[1];
                o[2] = s[2];
                o[3] = 0.0f;
            }
        }
    });
}

void DualResGasSolver::velSources(WorkerPool* pool) {
    const DualResGasParams& p = params_;
    const float dt = p.dt;
    const float* in = vel_[1].data();
    const float* gasNow = gas_[0].data();
    float* out = vel_[0].data();
    const bool enabled = p.sourcesEnabled;
    forCells(hnz_, pool, [&](int z) {
        for (int y = 0; y < hny_; ++y) {
            for (int x = 0; x < hnx_; ++x) {
                const int o = vi(x, y, z);
                if (!enabled) {
                    out[o] = in[o];
                    out[o + 1] = in[o + 1];
                    out[o + 2] = in[o + 2];
                    out[o + 3] = in[o + 3];
                    continue;
                }
                const GasVec3 wp = velCellWorld(x, y, z);
                const float u = (x + 0.5f) / hnx_, v = (y + 0.5f) / hny_, w = (z + 0.5f) / hnz_;
                float ux = in[o], uy = in[o + 1], uz = in[o + 2];
                float gs[4];
                sampleGasGrid(gasNow, nx_, ny_, nz_, u, v, w, gs);

                float core, pulse, t;
                GasVec3 dir;
                beamAt(wp.x, wp.y, wp.z, core, pulse, t, dir);
                const float m = core * 0.92f;
                ux = lerpf(ux, dir.x * p.beamSpeed, m);
                uy = lerpf(uy, dir.y * p.beamSpeed, m);
                uz = lerpf(uz, dir.z * p.beamSpeed, m);

                uy += (p.buoyancy * gs[0] - p.weight * gs[1]) * dt;
                GasVec3 wind, ahead;
                windAt(wind, ahead);
                const float relax = det::expScalar(-p.drag * dt);
                ux = lerpf(wind.x, ux, relax);
                uy = lerpf(wind.y, uy, relax);
                uz = lerpf(wind.z, uz, relax);
                const float lag = maxf(p.wind - (ux * ahead.x + uy * ahead.y + uz * ahead.z), 0.0f);
                const float pushAmt = lag * (1.0f - det::expScalar(-p.push * dt));
                ux += ahead.x * pushAmt;
                uy += ahead.y * pushAmt;
                uz += ahead.z * pushAmt;

                const float tx = wp.x - p.shieldC.x, ty = wp.y - p.shieldC.y, tz = wp.z - p.shieldC.z;
                const float d = len3(tx, ty, tz);
                const float dl = maxf(d, 0.001f);
                const float nx = tx / dl, ny = ty / dl, nz = tz / dl;
                const float skin = 1.0f - smoothstepf(p.shieldR, p.shieldR + 0.5f, d);
                const float inward = minf(ux * nx + uy * ny + uz * nz, 0.0f) * skin;
                ux -= nx * inward;
                uy -= ny * inward;
                uz -= nz * inward;
                ux -= nx * skin * p.wrap * dt;
                uy -= ny * skin * p.wrap * dt;
                uz -= nz * skin * p.wrap * dt;
                const float open = spongeAt(u, v, w) * 0.15f + 0.85f;
                ux = lerpf(wind.x, ux, open);
                uy = lerpf(wind.y, uy, open);
                uz = lerpf(wind.z, uz, open);
                const float keep = smoothstepf(p.shieldR - 0.12f, p.shieldR + 0.12f, d);

                const float burn = minf(dt > 0.0f ? gs[3] / dt : 0.0f, p.burnRate * smoothstepf(0.1f, 0.28f, gs[0]));
                const float vmax = (hVel_ / 2.0f) * 6.0f * 60.0f;
                const float speed = maxf(len3(ux, uy, uz), 0.001f);
                const float scale = minf(speed, vmax) / speed * keep;
                out[o] = ux * scale;
                out[o + 1] = uy * scale;
                out[o + 2] = uz * scale;
                out[o + 3] = burn * p.expansion * keep;
            }
        }
    });
}

// ---------------------------------------------------------------- forces

void DualResGasSolver::curlPass(WorkerPool* pool) {
    const float* v = vel_[0].data();
    const float inv2h = 1.0f / (2.0f * hVel_);
    forCells(hnz_, pool, [&](int z) {
        for (int y = 0; y < hny_; ++y) {
            for (int x = 0; x < hnx_; ++x) {
                auto at = [&](int dx, int dy, int dz, int c) {
                    return v[vi(clampi(x + dx, hnx_ - 1), clampi(y + dy, hny_ - 1), clampi(z + dz, hnz_ - 1)) + c];
                };
                const float wx = ((at(0, 1, 0, 2) - at(0, -1, 0, 2)) - (at(0, 0, 1, 1) - at(0, 0, -1, 1))) * inv2h;
                const float wy = ((at(0, 0, 1, 0) - at(0, 0, -1, 0)) - (at(1, 0, 0, 2) - at(-1, 0, 0, 2))) * inv2h;
                const float wz = ((at(1, 0, 0, 1) - at(-1, 0, 0, 1)) - (at(0, 1, 0, 0) - at(0, -1, 0, 0))) * inv2h;
                float* o = curl_.data() + vi(x, y, z);
                o[0] = wx;
                o[1] = wy;
                o[2] = wz;
                o[3] = len3(wx, wy, wz);
            }
        }
    });
}

void DualResGasSolver::confinePass(WorkerPool* pool) {
    const DualResGasParams& p = params_;
    const float* vin = vel_[0].data();
    const float* cw = curl_.data();
    float* dst = vel_[1].data();
    forCells(hnz_, pool, [&](int z) {
        for (int y = 0; y < hny_; ++y) {
            for (int x = 0; x < hnx_; ++x) {
                auto cat = [&](int dx, int dy, int dz, int c) {
                    return cw[vi(clampi(x + dx, hnx_ - 1), clampi(y + dy, hny_ - 1), clampi(z + dz, hnz_ - 1)) + c];
                };
                auto vat = [&](int dx, int dy, int dz, int c) {
                    return vin[vi(clampi(x + dx, hnx_ - 1), clampi(y + dy, hny_ - 1), clampi(z + dz, hnz_ - 1)) + c];
                };
                const float gx = cat(1, 0, 0, 3) - cat(-1, 0, 0, 3);
                const float gy = cat(0, 1, 0, 3) - cat(0, -1, 0, 3);
                const float gz = cat(0, 0, 1, 3) - cat(0, 0, -1, 3);
                const float gl = maxf(len3(gx, gy, gz), 0.0001f);
                const float Nx = gx / gl, Ny = gy / gl, Nz = gz / gl;
                const float wx = cat(0, 0, 0, 0), wy = cat(0, 0, 0, 1), wz = cat(0, 0, 0, 2);
                const float k = p.confine * hVel_;
                const float fx = (Ny * wz - Nz * wy) * k;
                const float fy = (Nz * wx - Nx * wz) * k;
                const float fz = (Nx * wy - Ny * wx) * k;

                const float u = (x + 0.5f) / hnx_, v = (y + 0.5f) / hny_, w = (z + 0.5f) / hnz_;
                float gs[4];
                sampleGasGrid(gas_[0].data(), nx_, ny_, nz_, u, v, w, gs);
                const int o = vi(x, y, z);
                const float vx = vin[o], vy = vin[o + 1], vz = vin[o + 2];

                float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                if (p.sourcesEnabled) {
                    const GasVec3 wp = velCellWorld(x, y, z);
                    const float t = time_;
                    float e1[3], e2[3];
                    sampleFlow(wp.x, wp.y, wp.z, 16.0f, 0.0f, t * -0.05f, t * 0.03f, e1);
                    sampleFlow(wp.y, wp.z, wp.x, 9.0f, t * 0.07f, 0.0f, t * -0.04f, e2);
                    const float stir = gs[0] + gs[1] * 0.3f + len3(vx, vy, vz) * 0.04f;
                    sx = (e1[0] + e2[0] * 0.7f) * stir * p.turbulence;
                    sy = (e1[1] + e2[1] * 0.7f) * stir * p.turbulence;
                    sz = (e1[2] + e2[2] * 0.7f) * stir * p.turbulence;
                }
                float avg[3];
                for (int c = 0; c < 3; ++c) {
                    avg[c] = (vat(1, 0, 0, c) + vat(-1, 0, 0, c) + vat(0, 1, 0, c) + vat(0, -1, 0, c) +
                              vat(0, 0, 1, c) + vat(0, 0, -1, c)) / 6.0f;
                }
                const float nu = p.viscosity * (gs[0] * 2.0f + 1.0f);
                const float blend = clampf(nu * p.dt * 6.0f / (hVel_ * hVel_), 0.0f, 0.8f);
                dst[o] = lerpf(vx, avg[0], blend) + (fx + sx) * p.dt;
                dst[o + 1] = lerpf(vy, avg[1], blend) + (fy + sy) * p.dt;
                dst[o + 2] = lerpf(vz, avg[2], blend) + (fz + sz) * p.dt;
                dst[o + 3] = vin[o + 3];
            }
        }
    });
}

// ---------------------------------------------------------------- projection

void DualResGasSolver::divergencePass(float warm, WorkerPool* pool) {
    const float* v = vel_[1].data();
    const float* prev = prs_[0].data();
    float* out = prs_[1].data();
    const float h = hVel_;
    forCells(hnz_, pool, [&](int z) {
        for (int y = 0; y < hny_; ++y) {
            for (int x = 0; x < hnx_; ++x) {
                const GasVec3 wp = velCellWorld(x, y, z);
                auto flux = [&](int dx, int dy, int dz, int axis) {
                    const int qx = clampi(x + dx, hnx_ - 1), qy = clampi(y + dy, hny_ - 1), qz = clampi(z + dz, hnz_ - 1);
                    const GasVec3 q = velCellWorld(qx, qy, qz);
                    if (solidAt(q.x, q.y, q.z)) return 0.0f;
                    return v[vi(qx, qy, qz) + axis];
                };
                const float floorV = (y == 0) ? 0.0f : flux(0, -1, 0, 1);
                const int o = vi(x, y, z);
                const float div = (flux(1, 0, 0, 0) - flux(-1, 0, 0, 0) + flux(0, 1, 0, 1) - floorV +
                                   flux(0, 0, 1, 2) - flux(0, 0, -1, 2)) / (2.0f * h) - v[o + 3];
                out[o] = prev[o] * warm;
                out[o + 1] = div;
                out[o + 2] = solidAt(wp.x, wp.y, wp.z) ? 1.0f : 0.0f;
                out[o + 3] = 0.0f;
            }
        }
    });
}

void DualResGasSolver::jacobiPass(const float* src, float* dst, int nx, int ny, int nz, float h, WorkerPool* pool) {
    const float h2 = h * h;
    forCells(nz, pool, [&](int z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                const int o = ((z * ny + y) * nx + x) * 4;
                const float me = src[o];
                auto open = [&](int dx, int dy, int dz, bool border) {
                    if (border) return 0.0f;
                    const int q = ((clampi(z + dz, nz - 1) * ny + clampi(y + dy, ny - 1)) * nx + clampi(x + dx, nx - 1)) * 4;
                    return src[q + 2] > 0.5f ? me : src[q];
                };
                const float xLo = open(-1, 0, 0, x == 0);
                const float xHi = open(1, 0, 0, x == nx - 1);
                const float yLo = (y == 0) ? me : open(0, -1, 0, false);
                const float yHi = open(0, 1, 0, y == ny - 1);
                const float zLo = open(0, 0, -1, z == 0);
                const float zHi = open(0, 0, 1, z == nz - 1);
                dst[o] = (xLo + xHi + yLo + yHi + zLo + zHi - src[o + 1] * h2) / 6.0f;
                dst[o + 1] = src[o + 1];
                dst[o + 2] = src[o + 2];
                dst[o + 3] = 0.0f;
            }
        }
    });
}

void DualResGasSolver::projectPass(WorkerPool* pool) {
    const float* v = vel_[1].data();
    const float* prs = prs_[0].data();
    float* dst = vel_[0].data();
    const float inv2h = 1.0f / (2.0f * hVel_);
    forCells(hnz_, pool, [&](int z) {
        for (int y = 0; y < hny_; ++y) {
            for (int x = 0; x < hnx_; ++x) {
                const int o = vi(x, y, z);
                const float me = prs[o];
                auto at = [&](int dx, int dy, int dz, int c) {
                    return prs[vi(clampi(x + dx, hnx_ - 1), clampi(y + dy, hny_ - 1), clampi(z + dz, hnz_ - 1)) + c];
                };
                auto grad = [&](int dx, int dy, int dz, bool keepFloor) {
                    const float pa = at(dx, dy, dz, 2) > 0.5f ? me : at(dx, dy, dz, 0);
                    const float pb = (at(-dx, -dy, -dz, 2) > 0.5f || keepFloor) ? me : at(-dx, -dy, -dz, 0);
                    return pa - pb;
                };
                const float gx = grad(1, 0, 0, false) * inv2h;
                const float gy = grad(0, 1, 0, y == 0) * inv2h;
                const float gz = grad(0, 0, 1, false) * inv2h;
                const float fluid = 1.0f - prs[o + 2];
                const float ox = (v[o] - gx) * fluid;
                float oy = (v[o + 1] - gy) * fluid;
                const float oz = (v[o + 2] - gz) * fluid;
                if (y == 0) oy = maxf(oy, 0.0f);
                dst[o] = ox;
                dst[o + 1] = oy;
                dst[o + 2] = oz;
                dst[o + 3] = 0.0f;
            }
        }
    });
}

void DualResGasSolver::solvePressure(float warm, int jacobi, WorkerPool* pool) {
    divergencePass(warm, pool);
    int n = jacobi < 0 ? 0 : jacobi;
    if (n > 4096) n = 4096;
    n += (n & 1);
    for (int i = 0; i < n; i += 2) {
        jacobiPass(prs_[1].data(), prs_[0].data(), hnx_, hny_, hnz_, hVel_, pool);
        jacobiPass(prs_[0].data(), prs_[1].data(), hnx_, hny_, hnz_, hVel_, pool);
    }
    // Newest pressure is in prs[1]; one more odd sweep brings it to prs[0].
    jacobiPass(prs_[1].data(), prs_[0].data(), hnx_, hny_, hnz_, hVel_, pool);
    projectPass(pool);
}

double DualResGasSolver::divergenceRmsOf(const float* v) const {
    if (!initialized()) return 0.0;
    const float h = hVel_;
    double sum = 0.0;
    long long count = 0;
    for (int z = 0; z < hnz_; ++z) {
        for (int y = 0; y < hny_; ++y) {
            for (int x = 0; x < hnx_; ++x) {
                const GasVec3 wp = velCellWorld(x, y, z);
                if (solidAt(wp.x, wp.y, wp.z)) continue;
                auto flux = [&](int dx, int dy, int dz, int axis) {
                    const int qx = clampi(x + dx, hnx_ - 1), qy = clampi(y + dy, hny_ - 1), qz = clampi(z + dz, hnz_ - 1);
                    const GasVec3 q = velCellWorld(qx, qy, qz);
                    if (solidAt(q.x, q.y, q.z)) return 0.0f;
                    return v[vi(qx, qy, qz) + axis];
                };
                const float floorV = (y == 0) ? 0.0f : flux(0, -1, 0, 1);
                const int o = vi(x, y, z);
                const double div = (flux(1, 0, 0, 0) - flux(-1, 0, 0, 0) + flux(0, 1, 0, 1) - floorV +
                                    flux(0, 0, 1, 2) - flux(0, 0, -1, 2)) / (2.0 * h) - v[o + 3];
                sum += div * div;
                ++count;
            }
        }
    }
    return count ? std::sqrt(sum / static_cast<double>(count)) : 0.0;
}

double DualResGasSolver::divergenceRms() const { return initialized() ? divergenceRmsOf(vel_[0].data()) : 0.0; }

double DualResGasSolver::projectOnly(float warmStart, int jacobiIterations, WorkerPool* pool) {
    if (!initialized()) return 0.0;
    vel_[1] = vel_[0];
    solvePressure(sane(warmStart, 0.0f), jacobiIterations < 0 ? params_.jacobiIterations : jacobiIterations, pool);
    return divergenceRmsOf(vel_[0].data());
}

// ---------------------------------------------------------------- step

void DualResGasSolver::step(WorkerPool* pool) {
    if (!initialized()) return;
    const float savedDt = params_.dt;
    if (!finitef(params_.dt) || params_.dt < 0.0f) params_.dt = 0.0f;
    if (params_.dt > 1.0f) params_.dt = 1.0f;

    // gas: gas[0] -> gasTmp -> gas[1] -> gas[0]
    advectGasForward(pool);
    advectGasCorrect(pool);
    gasSources(pool);

    // vel: vel[0] -> vel[1] -> vel[0] -> vel[1] -> (project) vel[0]
    advectVel(pool);
    velSources(pool);
    curlPass(pool);
    confinePass(pool);

    if (collectDiv_) lastDiv_.beforeProjection = divergenceRmsOf(vel_[1].data());
    solvePressure(sane(params_.warmStart, 0.0f), params_.jacobiIterations, pool);
    if (collectDiv_) lastDiv_.afterProjection = divergenceRmsOf(vel_[0].data());

    time_ += params_.dt;
    ++steps_;
    params_.dt = savedDt;
}

// ---------------------------------------------------------------- state

std::uint64_t DualResGasSolver::stateHash() const {
    std::uint64_t h = kFnv1a64Offset;
    hashU32(h, static_cast<std::uint32_t>(nx_));
    hashU32(h, static_cast<std::uint32_t>(ny_));
    hashU32(h, static_cast<std::uint32_t>(nz_));
    hashU64(h, steps_);
    hashF32(h, time_);
    for (const Field* f : {&gas_[0], &vel_[0], &prs_[0]}) {
        hashU64(h, f->size());
        for (float v : *f) hashF32(h, v);
    }
    return h;
}

void DualResGasSolver::setGas(int x, int y, int z, float temperature, float soot, float dust, float fuel) {
    if (!initialized() || x < 0 || y < 0 || z < 0 || x >= nx_ || y >= ny_ || z >= nz_) return;
    float* o = gas_[0].data() + gi(x, y, z);
    o[0] = temperature; o[1] = soot; o[2] = dust; o[3] = fuel;
}

void DualResGasSolver::setVelocity(int x, int y, int z, float vx, float vy, float vz) {
    if (!initialized() || x < 0 || y < 0 || z < 0 || x >= hnx_ || y >= hny_ || z >= hnz_) return;
    float* o = vel_[0].data() + vi(x, y, z);
    o[0] = vx; o[1] = vy; o[2] = vz;
}

void DualResGasSolver::setPressure(int x, int y, int z, float p) {
    if (!initialized() || x < 0 || y < 0 || z < 0 || x >= hnx_ || y >= hny_ || z >= hnz_) return;
    prs_[0][vi(x, y, z)] = p;
}

void DualResGasSolver::benchmarkPressure(int iters, int repeats, double& halfMs, double& fullMs) {
    halfMs = fullMs = 0.0;
    if (!initialized() || iters <= 0 || repeats <= 0) return;
    const std::size_t gasCells = static_cast<std::size_t>(nx_) * ny_ * nz_;
    fullPrs_[0].assign(gasCells * 4, 0.0f);
    fullPrs_[1].assign(gasCells * 4, 0.0f);
    // Divergence pattern and solid flags on both grids.
    auto fill = [&](Field& f, int nx, int ny, int nz, bool half) {
        for (int z = 0; z < nz; ++z) for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) {
            const int o = ((z * ny + y) * nx + x) * 4;
            GasVec3 wp = half ? velCellWorld(x, y, z) : gasCellWorld(x, y, z);
            f[o + 1] = det::sinScalar(0.3f * x) * det::cosScalar(0.2f * y) * det::sinScalar(0.1f * z);
            f[o + 2] = solidAt(wp.x, wp.y, wp.z) ? 1.0f : 0.0f;
        }
    };
    fill(prs_[0], hnx_, hny_, hnz_, true);
    fill(prs_[1], hnx_, hny_, hnz_, true);
    fill(fullPrs_[0], nx_, ny_, nz_, false);
    fill(fullPrs_[1], nx_, ny_, nz_, false);
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    for (int r = 0; r < repeats; ++r)
        for (int i = 0; i < iters; ++i)
            jacobiPass(prs_[i & 1].data(), prs_[(i & 1) ^ 1].data(), hnx_, hny_, hnz_, hVel_, nullptr);
    auto t1 = Clock::now();
    for (int r = 0; r < repeats; ++r)
        for (int i = 0; i < iters; ++i)
            jacobiPass(fullPrs_[i & 1].data(), fullPrs_[(i & 1) ^ 1].data(), nx_, ny_, nz_, hGas_, nullptr);
    auto t2 = Clock::now();
    const double denom = static_cast<double>(iters) * repeats;
    halfMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / denom;
    fullMs = std::chrono::duration<double, std::milli>(t2 - t1).count() / denom;
}

}  // namespace mphys
