// S6 zero-copy water export views and CPU caustics operator.
// Caustics ported from symplect3d src/caustics.rs (PR #56, MIT, Copyright (c) 2026 tuzumi minami);
// see include/mphys/water_caustics.hpp for the full notice.

#include "mphys/water_caustics.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>

namespace mphys {

// =======================================================================================
// Views
// =======================================================================================
HeightfieldReadView heightfieldReadView(const HeightfieldCCD& field) {
    HeightfieldReadView v;
    if (field.empty()) return v;
    v.data = field.heights().data();
    v.width = field.nx();
    v.depth = field.nz();
    v.stride = field.nx();
    v.cellSize = static_cast<float>(field.cellSize());
    v.originX = field.originX();
    v.originZ = field.originZ();
    return v;
}

namespace {

constexpr int kProbes = 65;
constexpr double kSunAngularRadius = 0.004652;
constexpr double kDisc[4][2] = {
    {0.2236068, 0.6708204}, {-0.6708204, 0.2236068}, {-0.2236068, -0.6708204}, {0.6708204, -0.2236068}};
constexpr double kStarts[4][2] = {{-0.25, -0.25}, {0.25, -0.25}, {-0.25, 0.25}, {0.25, 0.25}};
constexpr std::size_t kMaxCells = std::size_t(1) << 24;

bool finite3(const Vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

// Bilinear fetch on a view; outside the sampled rectangle the edge is repeated.
double fetch(const float* data, int stride, int w, int d, double originX, double originZ, double cell,
             double x, double z, double* gx, double* gz) {
    double u = (x - originX) / cell;
    double v = (z - originZ) / cell;
    if (!std::isfinite(u)) u = 0.0;
    if (!std::isfinite(v)) v = 0.0;
    u = std::clamp(u, 0.0, double(w - 1));
    v = std::clamp(v, 0.0, double(d - 1));
    const int i = std::min(static_cast<int>(u), w - 2);
    const int j = std::min(static_cast<int>(v), d - 2);
    const double fx = u - i, fz = v - j;
    const std::size_t k = static_cast<std::size_t>(j) * stride + i;
    const double a = data[k], b = data[k + 1];
    const double c = data[k + stride], e = data[k + stride + 1];
    if (gx) *gx = ((b - a) + (e - b - c + a) * fz) / cell;
    if (gz) *gz = ((c - a) + (e - b - c + a) * fx) / cell;
    const double near = a + (b - a) * fx;
    const double far = c + (e - c) * fx;
    return near + (far - near) * fz;
}

} // namespace

// =======================================================================================
// WaterSurfaceExport
// =======================================================================================
bool WaterSurfaceExport::configure(double originX, double originZ, double cellSize, int width, int depth) {
    if (width < 2 || depth < 2) return false;
    const std::size_t n = static_cast<std::size_t>(width) * static_cast<std::size_t>(depth);
    if (n > kMaxCells) return false;
    if (!(cellSize > 0.0) || !std::isfinite(cellSize) || !std::isfinite(originX) || !std::isfinite(originZ))
        return false;
    originX_ = originX;
    originZ_ = originZ;
    cell_ = cellSize;
    width_ = width;
    depth_ = depth;
    field_ = nullptr;
    shallow_ = nullptr;
    surfaceCopy_.assign(n, 0.0f);
    gx_.assign(n, 0.0f);
    gz_.assign(n, 0.0f);
    nx_.assign(n, 0.0f);
    ny_.assign(n, 1.0f);
    nz_.assign(n, 0.0f);
    bed_ = nullptr;
    bedStride_ = 0;
    constantBed_ = 0.0f;
    return true;
}

bool WaterSurfaceExport::bindHeightfield(const HeightfieldCCD& field) {
    if (field.empty()) return false;
    if (!configure(field.originX(), field.originZ(), field.cellSize(), field.nx(), field.nz())) return false;
    field_ = &field;
    return refresh();
}

bool WaterSurfaceExport::bindShallowWater(const ShallowWater2D& water) {
    const double dx = water.config().dx;
    if (water.nx() < 2 || water.ny() < 2) return false;
    if (!configure(0.5 * dx, 0.5 * dx, dx, water.nx(), water.ny())) return false;
    shallow_ = &water;
    return refresh();
}

bool WaterSurfaceExport::setBed(const float* bed, int stride) {
    if (!bed || width_ == 0) return false;
    if (stride == 0) stride = width_;
    if (stride < width_) return false;
    bed_ = bed;
    bedStride_ = stride;
    return true;
}

bool WaterSurfaceExport::setBed(const HeightfieldCCD& bed) {
    if (bed.empty() || bed.nx() != width_ || bed.nz() != depth_) return false;
    return setBed(bed.heights().data(), bed.nx());
}

void WaterSurfaceExport::setConstantBed(float height) {
    bed_ = nullptr;
    bedStride_ = 0;
    constantBed_ = std::isfinite(height) ? height : 0.0f;
}

const float* WaterSurfaceExport::surfaceData(int& stride) const {
    stride = width_;
    if (field_) {
        if (field_->empty() || field_->nx() != width_ || field_->nz() != depth_) return nullptr;
        return field_->heights().data();
    }
    return surfaceCopy_.data();
}

bool WaterSurfaceExport::refresh() {
    if (width_ == 0) return false;
    if (shallow_) {
        const std::vector<double>& h = shallow_->height();
        const std::size_t n = static_cast<std::size_t>(width_) * depth_;
        if (shallow_->nx() != width_ || shallow_->ny() != depth_ || h.size() != n) return false;
        for (std::size_t k = 0; k < n; ++k) {
            if (!std::isfinite(h[k])) return false;
        }
        for (std::size_t k = 0; k < n; ++k) surfaceCopy_[k] = static_cast<float>(h[k]);
    }
    int stride = 0;
    const float* h = surfaceData(stride);
    if (!h) return false;
    return refreshFrom(h, stride);
}

bool WaterSurfaceExport::refreshFrom(const float* h, int stride) {
    const int w = width_, d = depth_;
    for (int j = 0; j < d; ++j)
        for (int i = 0; i < w; ++i)
            if (!std::isfinite(h[static_cast<std::size_t>(j) * stride + i])) return false;
    auto at = [&](int i, int j) { return double(h[static_cast<std::size_t>(j) * stride + i]); };
    for (int j = 0; j < d; ++j) {
        const int js = std::max(j - 1, 0), jn = std::min(j + 1, d - 1);
        for (int i = 0; i < w; ++i) {
            const int iw = std::max(i - 1, 0), ie = std::min(i + 1, w - 1);
            const double gx = (at(ie, j) - at(iw, j)) / ((ie - iw) * cell_);
            const double gz = (at(i, jn) - at(i, js)) / ((jn - js) * cell_);
            const double inv = 1.0 / std::sqrt(gx * gx + 1.0 + gz * gz);
            const std::size_t k = static_cast<std::size_t>(j) * w + i;
            gx_[k] = static_cast<float>(gx);
            gz_[k] = static_cast<float>(gz);
            nx_[k] = static_cast<float>(-gx * inv);
            ny_[k] = static_cast<float>(inv);
            nz_[k] = static_cast<float>(-gz * inv);
        }
    }
    return true;
}

WaterSurfaceReadView WaterSurfaceExport::view() const {
    WaterSurfaceReadView v;
    if (width_ == 0) return v;
    int stride = 0;
    const float* h = surfaceData(stride);
    v.surfaceHeights.data = h;
    v.surfaceHeights.width = width_;
    v.surfaceHeights.depth = depth_;
    v.surfaceHeights.stride = stride;
    v.surfaceHeights.cellSize = static_cast<float>(cell_);
    v.surfaceHeights.originX = originX_;
    v.surfaceHeights.originZ = originZ_;
    v.gradientX = gx_.data();
    v.gradientZ = gz_.data();
    v.normalX = nx_.data();
    v.normalY = ny_.data();
    v.normalZ = nz_.data();
    if (bed_) {
        v.bedHeights.data = bed_;
        v.bedHeights.width = width_;
        v.bedHeights.depth = depth_;
        v.bedHeights.stride = bedStride_;
        v.bedHeights.cellSize = static_cast<float>(cell_);
        v.bedHeights.originX = originX_;
        v.bedHeights.originZ = originZ_;
    }
    v.constantBed = constantBed_;
    return v;
}

std::size_t WaterSurfaceExport::bufferBytes() const {
    return (surfaceCopy_.capacity() + gx_.capacity() + gz_.capacity() + nx_.capacity() + ny_.capacity() +
            nz_.capacity()) *
           sizeof(float);
}

// =======================================================================================
// CausticsFieldCPU
// =======================================================================================
namespace {

// Snell refraction of a ray travelling along -toward (toward = unit direction to the sun)
// through a surface with slope (dh/dx, dh/dz). Returns false if the surface faces away or
// the refracted ray does not go down. run = horizontal travel per metre of descent.
bool refractSun(double ior, const Vec3& toward, double sx, double sz, double& runX, double& runZ,
                double& flux) {
    // Outward (upward) normal, not normalized: (-sx, 1, -sz).
    const double nl = std::sqrt(sx * sx + 1.0 + sz * sz);
    const double mx = -sx / nl, my = 1.0 / nl, mz = -sz / nl;
    const double facing = toward.x * (-sx) + toward.y - toward.z * sz;
    if (!(facing > 0.0)) return false;
    // Incident direction d = -toward. entering: d . n <= 0, which holds since facing > 0.
    const double dx = -toward.x, dy = -toward.y, dz = -toward.z;
    const double cosIn = -(dx * mx + dy * my + dz * mz); // |d . m|
    double ox = dx, oy = dy, oz = dz;
    double reflectance = 0.0;
    if (ior != 1.0) {
        const double eta = 1.0 / ior;
        const double tx = dx + mx * cosIn, ty = dy + my * cosIn, tz = dz + mz * cosIn;
        const double sin2 = tx * tx + ty * ty + tz * tz;
        const double k = 1.0 - eta * eta * sin2;
        if (k <= 0.0) return false; // cannot happen entering from air
        const double cosOut = std::sqrt(k);
        const double s = (eta * cosIn - cosOut) / (eta * cosIn + cosOut);
        const double p = (cosIn - eta * cosOut) / (cosIn + eta * cosOut);
        reflectance = std::min(1.0, 0.5 * (s * s + p * p));
        ox = dx * eta + mx * (eta * cosIn - cosOut);
        oy = dy * eta + my * (eta * cosIn - cosOut);
        oz = dz * eta + mz * (eta * cosIn - cosOut);
        const double ol = std::sqrt(ox * ox + oy * oy + oz * oz);
        if (!(ol > 0.0)) return false;
        ox /= ol;
        oy /= ol;
        oz /= ol;
    }
    if (!(oy < 0.0)) return false;
    runX = ox / -oy;
    runZ = oz / -oy;
    flux = facing * (1.0 - reflectance);
    return std::isfinite(runX) && std::isfinite(runZ) && std::isfinite(flux);
}

void spline(double f, double w[3]) {
    w[0] = 0.5 * (0.5 - f) * (0.5 - f);
    w[1] = 0.75 - f * f;
    w[2] = 0.5 * (0.5 + f) * (0.5 + f);
}

} // namespace

// Sampling of the exported water view. Surface gradients come from the precomputed
// gradient buffers when present (bilinearly interpolated), otherwise from the bilinear
// patch itself.
struct CausticsFieldCPU::Sampler {
    WaterSurfaceReadView v;
    double cell = 1.0;

    double bed(double x, double z) const {
        if (v.hasBedGrid()) {
            const HeightfieldReadView& b = v.bedHeights;
            return fetch(b.data, b.stride, b.width, b.depth, b.originX, b.originZ, b.cellSize, x, z, nullptr,
                         nullptr);
        }
        return v.constantBed;
    }
    // Returns false for non-finite results.
    bool surface(double x, double z, double& h, double& gx, double& gz) const {
        const HeightfieldReadView& s = v.surfaceHeights;
        double bx = 0.0, bz = 0.0;
        h = fetch(s.data, s.stride, s.width, s.depth, s.originX, s.originZ, s.cellSize, x, z, &bx, &bz);
        if (v.gradientX && v.gradientZ) {
            gx = fetch(v.gradientX, s.stride, s.width, s.depth, s.originX, s.originZ, s.cellSize, x, z, nullptr,
                       nullptr);
            gz = fetch(v.gradientZ, s.stride, s.width, s.depth, s.originX, s.originZ, s.cellSize, x, z, nullptr,
                       nullptr);
        } else {
            gx = bx;
            gz = bz;
        }
        return std::isfinite(h) && std::isfinite(gx) && std::isfinite(gz);
    }
};

CausticsFieldCPU::~CausticsFieldCPU() { stopPool(); }

void CausticsFieldCPU::stopPool() {
    if (workers_.empty()) return;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        ++generation_;
    }
    workCv_.notify_all();
    for (std::thread& t : workers_)
        if (t.joinable()) t.join();
    workers_.clear();
    stop_ = false;
}

bool CausticsFieldCPU::buildSuns() {
    const Vec3& sd = cfg_.sunDirection;
    if (!finite3(sd)) return false;
    const double len = std::sqrt(sd.x * sd.x + sd.y * sd.y + sd.z * sd.z);
    if (!(len > 0.0) || !std::isfinite(len)) return false;
    const Vec3 sun{sd.x / len, sd.y / len, sd.z / len};
    if (!(sun.y > kSunAngularRadius)) return false;
    // Basis across the sun direction.
    Vec3 side{-sun.z, 0.0, sun.x}; // sun x Y = (-sun.z, 0, sun.x)
    const double sl = std::sqrt(side.x * side.x + side.z * side.z);
    if (sl > 1e-12) {
        side.x /= sl;
        side.z /= sl;
    } else {
        side = Vec3{1.0, 0.0, 0.0};
    }
    const Vec3 up{side.y * sun.z - side.z * sun.y, side.z * sun.x - side.x * sun.z,
                  side.x * sun.y - side.y * sun.x};
    for (int k = 0; k < 4; ++k) {
        Vec3 t{sun.x + (side.x * kDisc[k][0] + up.x * kDisc[k][1]) * kSunAngularRadius,
               sun.y + (side.y * kDisc[k][0] + up.y * kDisc[k][1]) * kSunAngularRadius,
               sun.z + (side.z * kDisc[k][0] + up.z * kDisc[k][1]) * kSunAngularRadius};
        const double tl = std::sqrt(t.x * t.x + t.y * t.y + t.z * t.z);
        t = Vec3{t.x / tl, t.y / tl, t.z / tl};
        double rx, rz, flux;
        if (!refractSun(cfg_.ior, t, 0.0, 0.0, rx, rz, flux)) return false;
        suns_[k].toward = t;
        suns_[k].flatFlux = static_cast<float>(flux);
        suns_[k].flatRunX = rx;
        suns_[k].flatRunZ = rz;
    }
    dark_ = static_cast<float>(0.01 * 4.0 * suns_[0].flatFlux);
    calmDirty_ = true;
    return true;
}

bool CausticsFieldCPU::configure(const CausticsConfig& cfg) {
    stopPool();
    cfg_ = CausticsConfig{};
    intensity_.clear();
    if (cfg.width < 2 || cfg.depth < 2) return false;
    const std::size_t n = static_cast<std::size_t>(cfg.width) * static_cast<std::size_t>(cfg.depth);
    if (n > kMaxCells) return false;
    if (!(cfg.cellSize > 0.0) || !std::isfinite(cfg.cellSize)) return false;
    if (!std::isfinite(cfg.originX) || !std::isfinite(cfg.originZ)) return false;
    if (!(cfg.ior >= 1.0f) || !std::isfinite(cfg.ior)) return false;
    if (cfg.threads < 1 || cfg.maxBands < 1 || cfg.maxLatticeCells == 0) return false;
    cfg_ = cfg;
    cfg_.maxBands = std::min(cfg.maxBands, 256);
    if (!buildSuns()) {
        cfg_ = CausticsConfig{};
        return false;
    }
    intensity_.assign(n, 1.0f);
    wavy_.assign(n, 0.0f);
    calm_.assign(n, 0.0f);
    stripCalm_.assign(static_cast<std::size_t>(cfg_.maxBands) * n, 0.0f);
    stripWavy_.assign(static_cast<std::size_t>(cfg_.maxBands) * n, 0.0f);
    stripFirst_.assign(static_cast<std::size_t>(cfg_.maxBands), 0);
    stripLast_.assign(static_cast<std::size_t>(cfg_.maxBands), 0);
    stripOk_.assign(static_cast<std::size_t>(cfg_.maxBands), 1);
    static_assert(sizeof(Sampler) <= sizeof(samplerStorage_), "sampler storage");
    sampler_ = new (samplerStorage_) Sampler();
    const int extra = std::min(cfg_.threads, 64) - 1;
    for (int i = 0; i < extra; ++i) workers_.emplace_back([this, i] { workerLoop(i); });
    calmDirty_ = true;
    return true;
}

bool CausticsFieldCPU::setSunDirection(const Vec3& towardSun) {
    if (!configured()) return false;
    const Vec3 old = cfg_.sunDirection;
    cfg_.sunDirection = towardSun;
    if (!buildSuns()) {
        cfg_.sunDirection = old;
        buildSuns();
        return false;
    }
    return true;
}

bool CausticsFieldCPU::setIor(float ior) {
    if (!configured() || !(ior >= 1.0f) || !std::isfinite(ior)) return false;
    const float old = cfg_.ior;
    cfg_.ior = ior;
    if (!buildSuns()) {
        cfg_.ior = old;
        buildSuns();
        return false;
    }
    return true;
}


void CausticsFieldCPU::fillOnes() {
    std::fill(intensity_.begin(), intensity_.end(), 1.0f);
    minVal_ = maxVal_ = 1.0f;
}

namespace {
// Where a beam from start at height level, moving horizontally by run per metre of
// descent, meets the bed. Secant method, exact for a plane bed.
template <class Bed>
bool land(const Bed& bed, double sx, double sz, double level, double rx, double rz, double& hx, double& hz) {
    auto above = [&](double t) { return level - t - bed(sx + rx * t, sz + rz * t); };
    double t0 = 0.0, g0 = above(0.0);
    if (!std::isfinite(g0)) return false;
    if (g0 <= 0.0) {
        hx = sx;
        hz = sz;
        return true;
    }
    double t1 = g0;
    for (int it = 0; it < 2; ++it) {
        const double g1 = above(t1);
        if (!std::isfinite(g1)) return false;
        if (g1 == g0) break;
        const double next = std::max(0.0, t1 - g1 * (t1 - t0) / (g1 - g0));
        t0 = t1;
        g0 = g1;
        t1 = next;
    }
    hx = sx + rx * t1;
    hz = sz + rz * t1;
    return std::isfinite(hx) && std::isfinite(hz);
}

std::uint64_t hashView(const HeightfieldReadView& b) {
    std::uint64_t h = 1469598103934665603ULL;
    if (!b.valid()) return h;
    for (int j = 0; j < b.depth; ++j) {
        for (int i = 0; i < b.width; ++i) {
            std::uint32_t bits;
            const float v = b.at(i, j);
            std::memcpy(&bits, &v, sizeof(bits));
            h = (h ^ bits) * 1099511628211ULL;
        }
    }
    return h;
}
} // namespace

bool CausticsFieldCPU::evaluate(const WaterSurfaceReadView& water, int threadsOverride) {
    if (!configured()) return false;
    const HeightfieldReadView& s = water.surfaceHeights;
    if (!s.valid() || s.width < 2 || s.depth < 2 || s.stride < s.width || !(s.cellSize > 0.0f)) {
        fillOnes();
        return false;
    }
    if (water.hasBedGrid()) {
        const HeightfieldReadView& b = water.bedHeights;
        if (b.width < 2 || b.depth < 2 || b.stride < b.width || !(b.cellSize > 0.0f)) {
            fillOnes();
            return false;
        }
    }
    const std::uint64_t bedHash = hashView(water.bedHeights);
    if (bedHash != bedHash_ || water.bedHeights.data != water_.bedHeights.data ||
        water.constantBed != water_.constantBed) {
        calmDirty_ = true;
        bedHash_ = bedHash;
    }
    water_ = water;
    *sampler_ = Sampler{water_, double(s.cellSize)};

    int threads = threadsOverride > 0 ? threadsOverride : cfg_.threads;
    threads = std::clamp(threads, 1, workerThreads());

    const int nx = cfg_.width, nz = cfg_.depth;
    const double cell = cfg_.cellSize;
    const double ox = cfg_.originX, oz = cfg_.originZ;
    const double ex = ox + nx * cell, ez = oz + nz * cell;
    Sampler& smp = *sampler_;
    auto bed = [&](double x, double z) { return smp.bed(x, z); };

    // Mean surface level over a 65x65 probe lattice (flat-water level).
    double total = 0.0;
    bool ok = true;
    for (int jz = 0; jz < kProbes && ok; ++jz) {
        for (int ix = 0; ix < kProbes; ++ix) {
            const double px = ox + (ex - ox) * ix / (kProbes - 1);
            const double pz = oz + (ez - oz) * jz / (kProbes - 1);
            double h, gx, gz;
            if (!smp.surface(px, pz, h, gx, gz)) {
                ok = false;
                break;
            }
            total += h;
        }
    }
    if (!ok) {
        fillOnes();
        return false;
    }
    const float level = static_cast<float>(total / (kProbes * kProbes));
    if (level != level_) {
        level_ = level;
        calmDirty_ = true;
    }

    // Lateral reach of the light: probes over the map, then over the area they found.
    double lx = 0, lz = 0, mx = 0, mz = 0;
    auto drift = [&](double x0, double z0, double x1, double z1) {
        for (int jz = 0; jz < kProbes && ok; ++jz) {
            for (int ix = 0; ix < kProbes; ++ix) {
                const double px = x0 + (x1 - x0) * ix / (kProbes - 1);
                const double pz = z0 + (z1 - z0) * jz / (kProbes - 1);
                double h, gx, gz;
                if (!smp.surface(px, pz, h, gx, gz)) {
                    ok = false;
                    return;
                }
                for (int k = 0; k < 4; ++k) {
                    double rx = 0, rz = 0, flux = 0;
                    const bool refr = refractSun(cfg_.ior, suns_[k].toward, gx, gz, rx, rz, flux);
                    for (int pass = 0; pass < 2; ++pass) {
                        if (pass == 0 && !refr) continue;
                        const double lv = pass == 0 ? h : level_;
                        const double rrx = pass == 0 ? rx : suns_[k].flatRunX;
                        const double rrz = pass == 0 ? rz : suns_[k].flatRunZ;
                        double hx, hz;
                        if (!land(bed, px, pz, lv, rrx, rrz, hx, hz)) {
                            ok = false;
                            return;
                        }
                        lx = std::min(lx, hx - px);
                        lz = std::min(lz, hz - pz);
                        mx = std::max(mx, hx - px);
                        mz = std::max(mz, hz - pz);
                    }
                }
            }
        }
    };
    drift(ox, oz, ex, ez);
    if (ok) {
        const double a0 = lx, b0 = lz, a1 = mx, b1 = mz;
        drift(ox - a1, oz - b1, ex - a0, ez - b0);
    }
    if (!ok) {
        fillOnes();
        return false;
    }
    const double spareX = (mx - lx) * 0.25 + 4.0 * cell;
    const double spareZ = (mz - lz) * 0.25 + 4.0 * cell;
    auto cells = [&](double way) -> long long {
        const double c = std::ceil(way / cell);
        if (!(c > 0.0)) return 0LL;
        return static_cast<long long>(std::min(c, 67108864.0));
    };
    reach_.back = cells(spareZ - lz);
    reach_.forward = cells(spareZ + mz);
    reach_.x0 = -cells(spareX + mx);
    reach_.x1 = nx + cells(spareX - lx);
    reach_.z0 = -reach_.forward;
    reach_.z1 = nz + reach_.back;
    const double lattice = double(reach_.x1 - reach_.x0) * double(reach_.z1 - reach_.z0);
    if (!(lattice <= double(cfg_.maxLatticeCells))) {
        fillOnes();
        return false;
    }

    const long long rows = reach_.z1 - reach_.z0;
    long long bands = rows / (reach_.back + reach_.forward + 4);
    bands = std::clamp(bands, 8LL, static_cast<long long>(cfg_.maxBands));
    bands_ = static_cast<int>(bands);

    calmPass_ = calmDirty_;
    if (calmPass_) ++calmUpdates_;
    runBands(threads);
    bool allOk = true;
    for (int b = 0; b < bands_; ++b) allOk = allOk && stripOk_[static_cast<std::size_t>(b)] != 0;
    if (!allOk) {
        fillOnes();
        calmDirty_ = true;
        return false;
    }
    mergeAndNormalize(threads);
    calmDirty_ = false;
    lastOk_ = true;
    return true;
}

// One strip: beams of lattice rows [r0, r1) accumulate into this strip's own copy of the
// receiver rows they can reach. No two strips share memory, so no atomics are needed.
void CausticsFieldCPU::bandJob(int band) {
    const int nx = cfg_.width, nz = cfg_.depth;
    const std::size_t n = static_cast<std::size_t>(nx) * nz;
    const double cell = cfg_.cellSize;
    const double ox = cfg_.originX, oz = cfg_.originZ;
    const long long rows = reach_.z1 - reach_.z0;
    const long long r0 = reach_.z0 + rows * band / bands_;
    const long long r1 = reach_.z0 + rows * (band + 1) / bands_;
    const int first = static_cast<int>(std::clamp(r0 - reach_.back - 2, 0LL, static_cast<long long>(nz)));
    const int last = static_cast<int>(std::clamp(r1 + reach_.forward + 2, 0LL, static_cast<long long>(nz)));
    stripFirst_[static_cast<std::size_t>(band)] = first;
    stripLast_[static_cast<std::size_t>(band)] = last;
    const std::size_t base = static_cast<std::size_t>(band) * n;
    float* wavy = stripWavy_.data() + base;
    float* calm = stripCalm_.data() + base;
    const std::size_t from = static_cast<std::size_t>(first) * nx;
    const std::size_t span = static_cast<std::size_t>(std::max(0, last - first)) * nx;
    std::fill(wavy + from, wavy + from + span, 0.0f);
    if (calmPass_) std::fill(calm + from, calm + from + span, 0.0f);
    Sampler& smp = *sampler_;
    auto bed = [&](double x, double z) { return smp.bed(x, z); };
    bool ok = true;
    auto add = [&](float* dst, double hx, double hz, double flux) {
        if (!(flux > 0.0) || !std::isfinite(flux)) return;
        const double px = (hx - ox) / cell, pz = (hz - oz) / cell;
        if (!std::isfinite(px) || !std::isfinite(pz)) return;
        if (px < -4.0 || pz < -4.0 || px > nx + 4.0 || pz > nz + 4.0) return;
        const double mx = std::floor(px), mz = std::floor(pz);
        double wx[3], wz[3];
        spline(px - mx - 0.5, wx);
        spline(pz - mz - 0.5, wz);
        const long long cx = static_cast<long long>(mx), cz = static_cast<long long>(mz);
        for (int dz = -1; dz <= 1; ++dz) {
            const long long row = cz + dz;
            if (row < first || row >= last) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                const long long col = cx + dx;
                if (col < 0 || col >= nx) continue;
                dst[static_cast<std::size_t>(row) * nx + static_cast<std::size_t>(col)] +=
                    static_cast<float>(flux * wx[dx + 1] * wz[dz + 1]);
            }
        }
    };
    for (long long iz = r0; iz < r1; ++iz) {
        for (long long ix = reach_.x0; ix < reach_.x1; ++ix) {
            const double cx = double(ix) + 0.5, cz = double(iz) + 0.5;
            for (int k = 0; k < 4; ++k) {
                const double sx = ox + (cx + kStarts[k][0]) * cell;
                const double sz = oz + (cz + kStarts[k][1]) * cell;
                double h, gx, gz;
                if (!smp.surface(sx, sz, h, gx, gz)) {
                    ok = false;
                    continue;
                }
                if (calmPass_) {
                    double fx, fz;
                    if (!land(bed, sx, sz, level_, suns_[k].flatRunX, suns_[k].flatRunZ, fx, fz)) {
                        ok = false;
                    } else {
                        add(calm, fx, fz, suns_[k].flatFlux);
                    }
                }
                const double b = bed(sx, sz);
                if (!std::isfinite(b)) {
                    ok = false;
                    continue;
                }
                if (b >= h) {
                    // Dry ground takes the sun as it is.
                    add(wavy, sx, sz, suns_[k].flatFlux);
                    continue;
                }
                double rx = 0, rz = 0, flux = 0;
                if (!refractSun(cfg_.ior, suns_[k].toward, gx, gz, rx, rz, flux)) continue;
                double hx, hz;
                if (!land(bed, sx, sz, h, rx, rz, hx, hz)) {
                    ok = false;
                    continue;
                }
                add(wavy, hx, hz, flux);
            }
        }
    }
    stripOk_[static_cast<std::size_t>(band)] = ok ? 1 : 0;
}

// Merge strips in fixed band order (row by row) and form the wavy / calm ratio.
void CausticsFieldCPU::mergeRows(int firstThread, int threads) {
    const int nx = cfg_.width, nz = cfg_.depth;
    const std::size_t n = static_cast<std::size_t>(nx) * nz;
    for (int iz = firstThread; iz < nz; iz += threads) {
        for (int ix = 0; ix < nx; ++ix) {
            const std::size_t k = static_cast<std::size_t>(iz) * nx + ix;
            float w = 0.0f, c = calm_[k];
            for (int b = 0; b < bands_; ++b) {
                if (iz < stripFirst_[static_cast<std::size_t>(b)] || iz >= stripLast_[static_cast<std::size_t>(b)])
                    continue;
                const std::size_t off = static_cast<std::size_t>(b) * n + k;
                w += stripWavy_[off];
                if (calmPass_) c += stripCalm_[off];
            }
            wavy_[k] = w;
            if (calmPass_) calm_[k] = c;
            float v = c > dark_ ? w / c : 1.0f;
            if (!std::isfinite(v) || v < 0.0f) v = std::isfinite(v) && v < 0.0f ? 0.0f : 1.0f;
            intensity_[k] = v;
        }
    }
}

void CausticsFieldCPU::workerLoop(int index) {
    std::uint64_t seen = 0;
    for (;;) {
        std::unique_lock<std::mutex> lock(mutex_);
        workCv_.wait(lock, [&] { return stop_ || generation_ != seen; });
        if (stop_) return;
        seen = generation_;
        const bool active = index < activeWorkers_;
        const int kind = jobKind_;
        const int threads = activeWorkers_ + 1;
        lock.unlock();
        if (!active) continue;
        if (kind == 0) {
            for (int b = index + 1; b < bands_; b += threads) bandJob(b);
        } else {
            mergeRows(index + 1, threads);
        }
        lock.lock();
        if (--pending_ == 0) doneCv_.notify_one();
    }
}

void CausticsFieldCPU::dispatch(int threads, int kind) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        jobKind_ = kind;
        activeWorkers_ = threads - 1;
        pending_ = threads - 1;
        ++generation_;
    }
    workCv_.notify_all();
}

void CausticsFieldCPU::joinWorkers() {
    std::unique_lock<std::mutex> lock(mutex_);
    doneCv_.wait(lock, [&] { return pending_ == 0; });
}

void CausticsFieldCPU::runBands(int threads) {
    if (threads > 1) dispatch(threads, 0);
    for (int b = 0; b < bands_; b += threads) bandJob(b);
    if (threads > 1) joinWorkers();
}

void CausticsFieldCPU::mergeAndNormalize(int threads) {
    if (calmPass_) std::fill(calm_.begin(), calm_.end(), 0.0f);
    if (threads > 1) dispatch(threads, 1);
    mergeRows(0, threads);
    if (threads > 1) joinWorkers();
    float lo = std::numeric_limits<float>::infinity(), hi = -std::numeric_limits<float>::infinity();
    for (float v : intensity_) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    minVal_ = lo;
    maxVal_ = hi;
}

CausticsReadView CausticsFieldCPU::view() const {
    CausticsReadView v;
    if (!configured()) return v;
    v.intensity = intensity_.data();
    v.width = cfg_.width;
    v.depth = cfg_.depth;
    v.cellSize = static_cast<float>(cfg_.cellSize);
    v.originX = cfg_.originX;
    v.originZ = cfg_.originZ;
    v.minVal = minVal_;
    v.maxVal = maxVal_;
    return v;
}

std::size_t CausticsFieldCPU::bufferBytes() const {
    return (intensity_.capacity() + wavy_.capacity() + calm_.capacity() + stripCalm_.capacity() +
            stripWavy_.capacity()) *
               sizeof(float) +
           (stripFirst_.capacity() + stripLast_.capacity()) * sizeof(int) + stripOk_.capacity();
}

} // namespace mphys
