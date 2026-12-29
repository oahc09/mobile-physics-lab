// Water-filled closed Neo-Hookean + TFT membrane with progressive 4-way rupture
// and PB-MPM water handoff. See include/mphys/water_balloon.hpp for MIT attribution.

#include "mphys/water_balloon.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <utility>

namespace mphys {
namespace {

struct DVec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    constexpr DVec3() = default;
    constexpr DVec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    explicit constexpr DVec3(const BalloonVec3& v)
        : x(static_cast<double>(v.x)), y(static_cast<double>(v.y)), z(static_cast<double>(v.z)) {}

    DVec3 operator+(const DVec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    DVec3 operator-(const DVec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    DVec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    DVec3 operator/(double s) const { return {x / s, y / s, z / s}; }
    DVec3& operator+=(const DVec3& o) { x += o.x; y += o.y; z += o.z; return *this; }

    double dot(const DVec3& o) const { return x * o.x + y * o.y + z * o.z; }
    DVec3 cross(const DVec3& o) const {
        return {
            y * o.z - z * o.y,
            z * o.x - x * o.z,
            x * o.y - y * o.x
        };
    }
    BalloonVec3 toFloat() const {
        return {static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)};
    }
};

// IEEE-754 total ordering helper (matches Rust f32::total_cmp / f64::total_cmp).
inline std::int32_t f32TotalKey(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    std::int32_t s = static_cast<std::int32_t>(bits);
    return s ^ static_cast<std::int32_t>(static_cast<std::uint32_t>(s >> 31) >> 1);
}

inline std::int64_t f64TotalKey(double v) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    std::int64_t s = static_cast<std::int64_t>(bits);
    return s ^ static_cast<std::int64_t>(static_cast<std::uint64_t>(s >> 63) >> 1);
}

inline BalloonVec3 normalizeOrZero(const BalloonVec3& v) {
    const float len = v.length();
    return (len > 0.0f && std::isfinite(len)) ? (v / len) : BalloonVec3{0.0f, 0.0f, 0.0f};
}

inline BalloonVec3 normalizeOr(const BalloonVec3& v, const BalloonVec3& fallback) {
    const float len = v.length();
    return (len > 0.0f && std::isfinite(len)) ? (v / len) : fallback;
}

// Duff et al. (2017), matching glam::Vec3::any_orthonormal_vector().
inline BalloonVec3 anyOrthonormalVector(const BalloonVec3& v) {
    const float sign = std::copysign(1.0f, v.z);
    const float a = -1.0f / (sign + v.z);
    const float b = v.x * v.y * a;
    return {1.0f + sign * v.x * v.x * a, sign * b, -sign * v.x};
}

// Tetrahedral central-difference SDF normal (matches symplect3d::sdf::checked_normal).
inline bool checkedNormal(const BalloonVec3& p,
                          float eps,
                          BalloonSdfFn collider,
                          void* ctx,
                          BalloonVec3& outNormal) {
    static constexpr BalloonVec3 kTet[4] = {
        { 1.0f, -1.0f, -1.0f},
        {-1.0f, -1.0f,  1.0f},
        {-1.0f,  1.0f, -1.0f},
        { 1.0f,  1.0f,  1.0f},
    };
    const float d0 = collider(p + kTet[0] * eps, ctx);
    const float d1 = collider(p + kTet[1] * eps, ctx);
    const float d2 = collider(p + kTet[2] * eps, ctx);
    const float d3 = collider(p + kTet[3] * eps, ctx);
    const BalloonVec3 n = kTet[0] * d0 + kTet[1] * d1 + kTet[2] * d2 + kTet[3] * d3;
    const float len = n.length();
    if (!std::isfinite(len)) {
        return false;
    }
    if (len > 1e-8f) {
        outNormal = n / len;
    } else {
        outNormal = {0.0f, 1.0f, 0.0f};
    }
    return true;
}

// Unit eigenvector of the larger eigenvalue of F^T F, and that eigenvalue.
inline void principalEigen(const BalloonVec3& f1,
                           const BalloonVec3& f2,
                           float& outDirX,
                           float& outDirY,
                           float& outVal) {
    const float a = f1.dot(f1);
    const float b = f1.dot(f2);
    const float d = f2.dot(f2);
    const float half = 0.5f * (a - d);
    const float value = 0.5f * (a + d) + std::sqrt(half * half + b * b);
    const float px = b;
    const float py = value - a;
    const float qx = value - d;
    const float qy = b;
    float vx = 0.0f, vy = 0.0f;
    if (px * px + py * py > qx * qx + qy * qy) {
        vx = px;
        vy = py;
    } else {
        vx = qx;
        vy = qy;
    }
    const float len = std::sqrt(vx * vx + vy * vy);
    if (len > 0.0f) {
        outDirX = vx / len;
        outDirY = vy / len;
    } else {
        outDirX = 1.0f;
        outDirY = 0.0f;
    }
    outVal = value;
}

inline void deformationColumns(float inv00,
                               float inv01,
                               float inv11,
                               const BalloonVec3 x[3],
                               BalloonVec3& f1,
                               BalloonVec3& f2) {
    const BalloonVec3 d1 = x[1] - x[0];
    const BalloonVec3 d2 = x[2] - x[0];
    f1 = d1 * inv00;
    f2 = d1 * inv01 + d2 * inv11;
}

// Deterministic subdivided icosahedron matching symplect3d::balloon::icosphere.
void buildIcosphere(std::uint32_t subdivisions,
                    std::vector<BalloonVec3>& positions,
                    std::vector<std::array<std::uint32_t, 3>>& triangles) {
    const float g = (1.0f + std::sqrt(5.0f)) * 0.5f;
    const BalloonVec3 raw[12] = {
        {-1.0f,  g,     0.0f},
        { 1.0f,  g,     0.0f},
        {-1.0f, -g,     0.0f},
        { 1.0f, -g,     0.0f},
        { 0.0f, -1.0f,  g   },
        { 0.0f,  1.0f,  g   },
        { 0.0f, -1.0f, -g   },
        { 0.0f,  1.0f, -g   },
        { g,     0.0f, -1.0f},
        { g,     0.0f,  1.0f},
        {-g,     0.0f, -1.0f},
        {-g,     0.0f,  1.0f},
    };
    positions.clear();
    positions.reserve(12);
    for (int i = 0; i < 12; ++i) {
        positions.push_back(raw[i] / raw[i].length());
    }
    triangles = {
        {0, 11, 5}, {0, 5, 1},  {0, 1, 7},  {0, 7, 10}, {0, 10, 11},
        {1, 5, 9},  {5, 11, 4}, {11, 10, 2},{10, 7, 6}, {7, 1, 8},
        {3, 9, 4},  {3, 4, 2},  {3, 2, 6},  {3, 6, 8},  {3, 8, 9},
        {4, 9, 5},  {2, 4, 11}, {6, 2, 10}, {8, 6, 7},  {9, 8, 1},
    };
    for (std::uint32_t s = 0; s < subdivisions; ++s) {
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> middles;
        std::vector<std::array<std::uint32_t, 3>> finer;
        finer.reserve(triangles.size() * 4);
        auto middle = [&](std::uint32_t p, std::uint32_t q) -> std::uint32_t {
            const auto key = std::make_pair(std::min(p, q), std::max(p, q));
            auto it = middles.find(key);
            if (it != middles.end()) {
                return it->second;
            }
            const BalloonVec3 m = positions[p] + positions[q];
            const std::uint32_t idx = static_cast<std::uint32_t>(positions.size());
            positions.push_back(m / m.length());
            middles.emplace(key, idx);
            return idx;
        };
        for (const auto& t : triangles) {
            const std::uint32_t a = t[0], b = t[1], c = t[2];
            const std::uint32_t ab = middle(a, b);
            const std::uint32_t bc = middle(b, c);
            const std::uint32_t ca = middle(c, a);
            finer.push_back({a, ab, ca});
            finer.push_back({b, bc, ab});
            finer.push_back({c, ca, bc});
            finer.push_back({ab, bc, ca});
        }
        triangles.swap(finer);
    }
}

float openSpaceSdf(const BalloonVec3&, void*) {
    return std::numeric_limits<float>::infinity();
}

} // namespace

bool BalloonMembrane::isValid() const {
    const float pos[5] = {radius, thickness, shearModulus, density, breakStretch};
    for (float v : pos) {
        if (!std::isfinite(v) || v <= 0.0f) return false;
    }
    if (!std::isfinite(damping) || damping < 0.0f) return false;
    if (!std::isfinite(friction) || friction < 0.0f) return false;
    return true;
}

const char* balloonErrorName(BalloonError err) {
    switch (err) {
        case BalloonError::Ok: return "Ok";
        case BalloonError::InvalidMembrane: return "InvalidMembrane";
        case BalloonError::InvalidSubdivisions: return "InvalidSubdivisions";
        case BalloonError::InvalidPlacement: return "InvalidPlacement";
        case BalloonError::InvalidTriangles: return "InvalidTriangles";
        case BalloonError::InvalidMasses: return "InvalidMasses";
        case BalloonError::InvalidStep: return "InvalidStep";
        case BalloonError::InvalidState: return "InvalidState";
        case BalloonError::TooManySubsteps: return "TooManySubsteps";
        case BalloonError::NonFiniteUpdate: return "NonFiniteUpdate";
        case BalloonError::NonFiniteContact: return "NonFiniteContact";
        case BalloonError::InvalidWaterSpacing: return "InvalidWaterSpacing";
        case BalloonError::WaterSpacingTooFine: return "WaterSpacingTooFine";
        case BalloonError::WaterSpacingTooCoarse: return "WaterSpacingTooCoarse";
        case BalloonError::WaterVolumeOutOfRange: return "WaterVolumeOutOfRange";
        case BalloonError::WaterVelocityOutOfRange: return "WaterVelocityOutOfRange";
    }
    return "Unknown";
}

BalloonError WaterBalloon::init(const BalloonMembrane& membrane,
                                std::uint32_t subdivisions,
                                const BalloonVec3& centre,
                                float stretch) {
    if (!membrane.isValid()) {
        return BalloonError::InvalidMembrane;
    }
    if (subdivisions > kMaxSubdivisions) {
        return BalloonError::InvalidSubdivisions;
    }
    if (!centre.isFinite() || !std::isfinite(stretch) || stretch <= 0.0f) {
        return BalloonError::InvalidPlacement;
    }

    std::vector<BalloonVec3> unit;
    std::vector<std::array<std::uint32_t, 3>> triangles;
    buildIcosphere(subdivisions, unit, triangles);

    const std::size_t v0 = unit.size();
    const std::size_t t0 = triangles.size();
    const std::size_t maxVerts = 2 * v0 + 16;

    std::vector<Rest> rest;
    rest.reserve(t0);
    std::vector<float> areaShare(v0, 0.0f);
    for (const auto& t : triangles) {
        const BalloonVec3 a = unit[t[0]] * membrane.radius;
        const BalloonVec3 b = unit[t[1]] * membrane.radius;
        const BalloonVec3 c = unit[t[2]] * membrane.radius;
        const BalloonVec3 e1 = b - a;
        const BalloonVec3 e2 = c - a;
        const float x1 = e1.length();
        const float x2 = e2.dot(e1) / x1;
        const float y2 = e1.cross(e2).length() / x1;
        const float area = 0.5f * x1 * y2;
        const float inv00 = 1.0f / x1;
        const float inv01 = -x2 / (x1 * y2);
        const float inv11 = 1.0f / y2;
        if (!(area > 0.0f && std::isfinite(area) &&
              std::isfinite(inv00) && std::isfinite(inv01) && std::isfinite(inv11))) {
            return BalloonError::InvalidTriangles;
        }
        rest.push_back(Rest{inv00, inv01, inv11, area});
        for (int k = 0; k < 3; ++k) {
            areaShare[t[k]] += area / 3.0f;
        }
    }

    std::vector<float> px, py, pz, vx, vy, vz, skinMass;
    px.reserve(maxVerts); py.reserve(maxVerts); pz.reserve(maxVerts);
    vx.reserve(maxVerts); vy.reserve(maxVerts); vz.reserve(maxVerts);
    skinMass.reserve(maxVerts);
    for (std::size_t i = 0; i < v0; ++i) {
        const BalloonVec3 p = centre + unit[i] * (membrane.radius * stretch);
        if (!p.isFinite()) {
            return BalloonError::InvalidPlacement;
        }
        px.push_back(p.x); py.push_back(p.y); pz.push_back(p.z);
        vx.push_back(0.0f); vy.push_back(0.0f); vz.push_back(0.0f);
        skinMass.push_back(membrane.density * membrane.thickness * areaShare[i]);
    }

    // Compute enclosed water volume & area-lumped water mass.
    double six = 0.0;
    const DVec3 origin(px[0], py[0], pz[0]);
    for (const auto& t : triangles) {
        const DVec3 a = DVec3(px[t[0]], py[t[0]], pz[t[0]]) - origin;
        const DVec3 b = DVec3(px[t[1]], py[t[1]], pz[t[1]]) - origin;
        const DVec3 c = DVec3(px[t[2]], py[t[2]], pz[t[2]]) - origin;
        six += a.dot(b.cross(c));
    }
    const double waterVol = six / 6.0;
    const double waterTotalMass = static_cast<double>(kWaterDensity) * waterVol;
    double totalArea = 0.0;
    for (float a : areaShare) {
        totalArea += static_cast<double>(a);
    }
    std::vector<float> waterMass;
    waterMass.reserve(maxVerts);
    for (std::size_t i = 0; i < v0; ++i) {
        waterMass.push_back(static_cast<float>(waterTotalMass * static_cast<double>(areaShare[i]) / totalArea));
    }

    auto usableMass = [](float m) {
        return m > 0.0f && std::isfinite(m) && std::isfinite(1.0f / m);
    };
    if (!(waterVol > 0.0 && std::isfinite(waterVol))) {
        return BalloonError::InvalidMasses;
    }
    for (std::size_t i = 0; i < v0; ++i) {
        if (!usableMass(skinMass[i]) || !usableMass(waterMass[i])) {
            return BalloonError::InvalidMasses;
        }
    }

    // Commit state with full pre-allocated capacities.
    membrane_ = membrane;
    unit_.clear(); unit_.reserve(maxVerts); unit_.assign(unit.begin(), unit.end());
    posX_.swap(px); posY_.swap(py); posZ_.swap(pz);
    velX_.swap(vx); velY_.swap(vy); velZ_.swap(vz);
    triangles_.swap(triangles);
    rest_.swap(rest);
    skinMass_.swap(skinMass);
    waterMass_.swap(waterMass);

    pinned_.clear(); pinned_.reserve(maxVerts); pinned_.assign(v0, 0);
    cut_.assign(t0, std::array<std::uint8_t, 3>{0, 0, 0});

    waterVolume_ = waterVol;
    pressure_ = 0.0f;
    contactForce_ = {};
    hasAcceleration_ = false;
    acceleration_ = {};

    ruptured_ = false;
    cutNext_ = 0;
    tearAge_ = 0.0f;
    cuts_.clear();
    cuts_.reserve(4 * v0 + 16);

    // Pre-allocate released snapshot buffers for intact mesh size.
    released_.positions.resize(v0);
    released_.velocities.resize(v0);
    released_.waterMass.resize(v0);
    released_.triangles.resize(t0);

    // Build intact-mesh CSR adjacency & sorted edge table for 0-alloc planCracks().
    nbrOffsets_.assign(v0 + 1, 0);
    for (const auto& t : triangles_) {
        for (int c = 0; c < 3; ++c) {
            const std::uint32_t a = t[(c + 1) % 3];
            nbrOffsets_[a + 1] += 1;
        }
    }
    for (std::size_t i = 0; i < v0; ++i) {
        nbrOffsets_[i + 1] += nbrOffsets_[i];
    }
    nbrTargets_.assign(nbrOffsets_[v0], 0);
    std::vector<std::uint32_t> writeCursor(nbrOffsets_.begin(), nbrOffsets_.begin() + static_cast<std::ptrdiff_t>(v0));
    edgeTable_.clear();
    edgeTable_.reserve(3 * t0);
    for (std::uint32_t ti = 0; ti < static_cast<std::uint32_t>(t0); ++ti) {
        const auto& t = triangles_[ti];
        for (std::uint8_t c = 0; c < 3; ++c) {
            const std::uint32_t a = t[(c + 1) % 3];
            const std::uint32_t b = t[(c + 2) % 3];
            nbrTargets_[writeCursor[a]++] = b;
            edgeTable_.push_back(EdgeEntry{std::min(a, b), std::max(a, b), ti, c});
        }
    }
    std::sort(edgeTable_.begin(), edgeTable_.end(), [](const EdgeEntry& lhs, const EdgeEntry& rhs) {
        if (lhs.u != rhs.u) return lhs.u < rhs.u;
        if (lhs.v != rhs.v) return lhs.v < rhs.v;
        if (lhs.tri != rhs.tri) return lhs.tri < rhs.tri;
        return lhs.edge < rhs.edge;
    });

    // Pre-allocate all per-substep & rupture scratch buffers.
    scratchElements_.assign(t0, Element{});
    scratchSpring_.reserve(maxVerts);
    scratchDashpot_.reserve(maxVerts);
    scratchIncident_.reserve(maxVerts);
    scratchShare_.reserve(maxVerts);
    scratchForce_.reserve(maxVerts);
    scratchGrad_.reserve(maxVerts);
    scratchMass_.reserve(maxVerts);
    scratchInvMass_.reserve(maxVerts);
    scratchOldPos_.reserve(maxVerts);
    scratchBeforeVel_.reserve(maxVerts);
    scratchPos_.reserve(maxVerts);
    scratchVel_.reserve(maxVerts);
    scratchTaken_.assign(v0, 0);
    scratchTouched_.reserve(maxVerts * 2);
    scratchAround_.reserve(64);
    scratchFan_.reserve(64);
    scratchStack_.reserve(64);
    scratchShares_.reserve(64);

    // Pre-allocate atomic rollback buffer.
    backup_.posX.reserve(maxVerts); backup_.posY.reserve(maxVerts); backup_.posZ.reserve(maxVerts);
    backup_.velX.reserve(maxVerts); backup_.velY.reserve(maxVerts); backup_.velZ.reserve(maxVerts);
    backup_.triangles.reserve(t0);
    backup_.skinMass.reserve(maxVerts);
    backup_.waterMass.reserve(maxVerts);
    backup_.pinned.reserve(maxVerts);
    backup_.unit.reserve(maxVerts);
    backup_.cut.reserve(t0);

    return BalloonError::Ok;
}

void WaterBalloon::saveBackup() {
    backup_.posX.assign(posX_.begin(), posX_.end());
    backup_.posY.assign(posY_.begin(), posY_.end());
    backup_.posZ.assign(posZ_.begin(), posZ_.end());
    backup_.velX.assign(velX_.begin(), velX_.end());
    backup_.velY.assign(velY_.begin(), velY_.end());
    backup_.velZ.assign(velZ_.begin(), velZ_.end());
    backup_.triangles.assign(triangles_.begin(), triangles_.end());
    backup_.skinMass.assign(skinMass_.begin(), skinMass_.end());
    backup_.waterMass.assign(waterMass_.begin(), waterMass_.end());
    backup_.pinned.assign(pinned_.begin(), pinned_.end());
    backup_.unit.assign(unit_.begin(), unit_.end());
    backup_.cut.assign(cut_.begin(), cut_.end());
    backup_.pressure = pressure_;
    backup_.contactForce = contactForce_;
    backup_.hasAcceleration = hasAcceleration_;
    backup_.acceleration = acceleration_;
    backup_.ruptured = ruptured_;
    backup_.cutCount = cuts_.size();
    backup_.cutNext = cutNext_;
    backup_.tearAge = tearAge_;
}

void WaterBalloon::restoreBackup() {
    posX_.assign(backup_.posX.begin(), backup_.posX.end());
    posY_.assign(backup_.posY.begin(), backup_.posY.end());
    posZ_.assign(backup_.posZ.begin(), backup_.posZ.end());
    velX_.assign(backup_.velX.begin(), backup_.velX.end());
    velY_.assign(backup_.velY.begin(), backup_.velY.end());
    velZ_.assign(backup_.velZ.begin(), backup_.velZ.end());
    triangles_.assign(backup_.triangles.begin(), backup_.triangles.end());
    skinMass_.assign(backup_.skinMass.begin(), backup_.skinMass.end());
    waterMass_.assign(backup_.waterMass.begin(), backup_.waterMass.end());
    pinned_.assign(backup_.pinned.begin(), backup_.pinned.end());
    unit_.assign(backup_.unit.begin(), backup_.unit.end());
    cut_.assign(backup_.cut.begin(), backup_.cut.end());
    pressure_ = backup_.pressure;
    contactForce_ = backup_.contactForce;
    hasAcceleration_ = backup_.hasAcceleration;
    acceleration_ = backup_.acceleration;
    ruptured_ = backup_.ruptured;
    cuts_.resize(backup_.cutCount);
    cutNext_ = backup_.cutNext;
    tearAge_ = backup_.tearAge;
}

BalloonError WaterBalloon::checkState() const {
    const std::size_t n = unit_.size();
    if (n == 0 || triangles_.empty()) {
        return BalloonError::InvalidState;
    }
    if (posX_.size() != n || posY_.size() != n || posZ_.size() != n ||
        velX_.size() != n || velY_.size() != n || velZ_.size() != n) {
        return BalloonError::InvalidState;
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(posX_[i]) || !std::isfinite(posY_[i]) || !std::isfinite(posZ_[i]) ||
            !std::isfinite(velX_[i]) || !std::isfinite(velY_[i]) || !std::isfinite(velZ_[i])) {
            return BalloonError::InvalidState;
        }
    }
    return BalloonError::Ok;
}

BalloonError WaterBalloon::stepFree(const BalloonStep& step, WorkerPool* pool) {
    return stepWith(step, &openSpaceSdf, nullptr, pool);
}

BalloonError WaterBalloon::stepWith(const BalloonStep& step,
                                    BalloonSdfFn collider,
                                    void* colliderCtx,
                                    WorkerPool* pool) {
    if (!std::isfinite(step.dt) || step.dt < 0.0f || step.substeps == 0) {
        return BalloonError::InvalidStep;
    }
    if (!step.gravity.isFinite() || !std::isfinite(step.crackSpeed) || step.crackSpeed <= 0.0f) {
        return BalloonError::InvalidStep;
    }
    if (!collider) {
        collider = &openSpaceSdf;
    }
    const BalloonError st = checkState();
    if (st != BalloonError::Ok) {
        return st;
    }
    if (step.dt == 0.0f) {
        return BalloonError::Ok;
    }

    saveBackup();
    const BalloonError err = advance(step, collider, colliderCtx, pool);
    if (err != BalloonError::Ok) {
        restoreBackup();
        return err;
    }
    return BalloonError::Ok;
}

float WaterBalloon::stableSubstep() {
    const std::size_t n = unit_.size();
    const float stiffness = membrane_.shearModulus * membrane_.thickness;
    scratchSpring_.assign(n, 0.0f);
    scratchDashpot_.assign(n, 0.0f);

    const std::size_t tCount = triangles_.size();
    for (std::size_t ti = 0; ti < tCount; ++ti) {
        const auto& t = triangles_[ti];
        const Rest& r = rest_[ti];
        const BalloonVec3 a = unit_[t[0]] * membrane_.radius;
        const BalloonVec3 b = unit_[t[1]] * membrane_.radius;
        const BalloonVec3 c = unit_[t[2]] * membrane_.radius;
        const BalloonVec3 opp[3] = {b - c, c - a, a - b};
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t v = t[k];
            scratchSpring_[v] += stiffness * opp[k].lengthSquared() / r.area;
            scratchDashpot_[v] += 2.0f * stiffness * membrane_.damping;
        }
    }

    float h = std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        if (pinned_[i]) {
            continue;
        }
        const float mass = vertexMass(i);
        if (scratchSpring_[i] > 0.0f) {
            h = std::min(h, 0.7f * std::sqrt(mass / scratchSpring_[i]));
        }
        // After rupture the skin alone is so light that damping is capped per substep in evaluate().
        if (!ruptured_ && scratchDashpot_[i] > 0.0f) {
            h = std::min(h, 0.5f * mass / scratchDashpot_[i]);
        }
    }
    return h;
}

BalloonError WaterBalloon::advance(const BalloonStep& step,
                                   BalloonSdfFn collider,
                                   void* colliderCtx,
                                   WorkerPool* pool) {
    auto countSubsteps = [](float time, float longest, std::uint64_t& outCount) -> BalloonError {
        const double n = static_cast<double>(time) / static_cast<double>(longest);
        if (std::isfinite(n) && n <= static_cast<double>(kMaxSubsteps)) {
            const std::uint64_t c = static_cast<std::uint64_t>(std::ceil(n));
            outCount = c > 1 ? c : 1;
            return BalloonError::Ok;
        }
        return BalloonError::TooManySubsteps;
    };

    float limit = stableSubstep();
    std::uint64_t left = 0;
    BalloonError err = countSubsteps(step.dt, limit, left);
    if (err != BalloonError::Ok) return err;
    if (left < static_cast<std::uint64_t>(step.substeps)) {
        left = static_cast<std::uint64_t>(step.substeps);
    }
    if (left > kMaxSubsteps) {
        return BalloonError::TooManySubsteps;
    }

    float h = step.dt / static_cast<float>(left);
    float time = 0.0f;
    BalloonVec3 acceleration = hasAcceleration_ ? acceleration_ : step.gravity;
    double pressureImpulse = 0.0;
    double contactImpulse[3] = {0.0, 0.0, 0.0};

    while (left > 0) {
        const BalloonVec3 gradientField = ruptured_ ? BalloonVec3{0.0f, 0.0f, 0.0f}
                                                    : (step.gravity - acceleration);
        evaluate(gradientField, h, pool);

        if (!ruptured_) {
            bool found = false;
            const std::size_t seed = mostStretched(scratchElements_, membrane_.breakStretch, found);
            if (found) {
                rupture(seed, step.crackSpeed);
                const float timeLeft = h * static_cast<float>(left);
                limit = stableSubstep();
                err = countSubsteps(timeLeft, limit, left);
                if (err != BalloonError::Ok) return err;
                h = timeLeft / static_cast<float>(left);
                continue;
            }
        }

        if (ruptured_ && openCracks(h)) {
            const float timeLeft = h * static_cast<float>(left);
            limit = std::min(limit, stableSubstep());
            err = countSubsteps(timeLeft, limit, left);
            if (err != BalloonError::Ok) return err;
            h = timeLeft / static_cast<float>(left);
            evaluate(BalloonVec3{0.0f, 0.0f, 0.0f}, h, pool);
        }

        BalloonVec3 momentumDelta{};
        double lambda = 0.0;
        double normalImpulse[3] = {0.0, 0.0, 0.0};
        err = substep(h, step.gravity, gradientField, collider, colliderCtx,
                      momentumDelta, lambda, normalImpulse);
        if (err != BalloonError::Ok) return err;

        pressureImpulse += lambda;
        contactImpulse[0] += normalImpulse[0];
        contactImpulse[1] += normalImpulse[1];
        contactImpulse[2] += normalImpulse[2];

        const float blend = std::min(h / kAccelerationTime, 1.0f);
        acceleration += (momentumDelta / h - acceleration) * blend;
        time += h;
        left -= 1;
    }

    hasAcceleration_ = true;
    acceleration_ = acceleration;
    pressure_ = ruptured_ ? 0.0f : static_cast<float>(pressureImpulse / static_cast<double>(time));
    contactForce_ = {
        static_cast<float>(contactImpulse[0] / static_cast<double>(time)),
        static_cast<float>(contactImpulse[1] / static_cast<double>(time)),
        static_cast<float>(contactImpulse[2] / static_cast<double>(time)),
    };
    if (!acceleration_.isFinite() || !std::isfinite(pressure_) || !contactForce_.isFinite()) {
        return BalloonError::NonFiniteUpdate;
    }
    return checkState();
}

WaterBalloon::Element WaterBalloon::membraneElement(const Rest& rest,
                                                    const BalloonVec3 x[3],
                                                    float sheet) {
    BalloonVec3 f1, f2;
    deformationColumns(rest.inv00, rest.inv01, rest.inv11, x, f1, f2);
    const BalloonVec3 cross = (x[1] - x[0]).cross(x[2] - x[0]);
    const float a = f1.dot(f1);
    const float b = f1.dot(f2);
    const float d = f2.dot(f2);
    float dirX = 1.0f, dirY = 0.0f, large = 0.0f;
    principalEigen(f1, f2, dirX, dirY, large);
    const float area2 = f1.cross(f2).lengthSquared();

    Element elem;
    elem.cross = cross;
    elem.stretch2 = large;

    // Slack triangle: zero tension.
    if (large <= 1.0f && area2 <= 1.0f) {
        return elem;
    }

    const float small = area2 / large;
    const float root = std::sqrt(large);
    BalloonVec3 p1, p2;
    if (small * root < 1.0f) {
        if (large <= 1.0f) {
            return elem;
        }
        // Wrinkled (Tension Field Theory): uniaxial tension along the larger principal stretch.
        const BalloonVec3 n = f1 * dirX + f2 * dirY;
        const float tension = 1.0f - 1.0f / (large * root);
        p1 = n * (tension * dirX);
        p2 = n * (tension * dirY);
    } else {
        // Taut biaxial incompressible Neo-Hookean sheet.
        const float s = 1.0f / (area2 * area2);
        p1 = f1 - (f1 * d - f2 * b) * s;
        p2 = f2 - (f2 * a - f1 * b) * s;
    }

    const float scale = -sheet * rest.area;
    const BalloonVec3 fb = (p1 * rest.inv00 + p2 * rest.inv01) * scale;
    const BalloonVec3 fc = p2 * (rest.inv11 * scale);
    elem.force[0] = -(fb + fc);
    elem.force[1] = fb;
    elem.force[2] = fc;
    return elem;
}

std::size_t WaterBalloon::mostStretched(const std::vector<Element>& elements,
                                        float limit,
                                        bool& found) {
    float best = limit * limit;
    std::size_t bestIdx = 0;
    found = false;
    for (std::size_t i = 0; i < elements.size(); ++i) {
        if (elements[i].stretch2 > best) {
            best = elements[i].stretch2;
            bestIdx = i;
            found = true;
        }
    }
    return bestIdx;
}

void WaterBalloon::evaluate(const BalloonVec3& gradientField, float h, WorkerPool* pool) {
    const std::size_t n = unit_.size();
    BalloonVec3 centre{0.0f, 0.0f, 0.0f};
    for (std::size_t i = 0; i < n; ++i) {
        centre.x += posX_[i];
        centre.y += posY_[i];
        centre.z += posZ_[i];
    }
    centre /= static_cast<float>(n);

    const bool hasGrad = (gradientField.x != 0.0f || gradientField.y != 0.0f || gradientField.z != 0.0f);
    const float density = hasGrad
        ? kWaterDensity * static_cast<float>(waterVolume_ / signedVolume())
        : 0.0f;
    const BalloonVec3 perMetre = gradientField * density;
    const float sheet = membrane_.shearModulus * membrane_.thickness;

    scratchIncident_.assign(n, 0.0f);
    const std::size_t tCount = triangles_.size();
    for (std::size_t ti = 0; ti < tCount; ++ti) {
        const auto& t = triangles_[ti];
        for (int k = 0; k < 3; ++k) {
            scratchIncident_[t[k]] += 2.0f * sheet * membrane_.damping;
        }
    }

    scratchShare_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float denom = scratchIncident_[i] * h;
        if (denom > 0.0f) {
            const float ratio = 0.5f * vertexMass(i) / denom;
            scratchShare_[i] = ratio < 1.0f ? ratio : 1.0f;
        } else {
            scratchShare_[i] = 1.0f;
        }
    }

    auto evalRange = [&](int begin, int end) {
        static constexpr int kEdgeA[3] = {0, 1, 2};
        static constexpr int kEdgeB[3] = {1, 2, 0};
        for (int ti = begin; ti < end; ++ti) {
            const std::size_t idx = static_cast<std::size_t>(ti);
            const auto& t = triangles_[idx];
            const BalloonVec3 x[3] = {
                {posX_[t[0]], posY_[t[0]], posZ_[t[0]]},
                {posX_[t[1]], posY_[t[1]], posZ_[t[1]]},
                {posX_[t[2]], posY_[t[2]], posZ_[t[2]]},
            };
            const BalloonVec3 v[3] = {
                {velX_[t[0]], velY_[t[0]], velZ_[t[0]]},
                {velX_[t[1]], velY_[t[1]], velZ_[t[1]]},
                {velX_[t[2]], velY_[t[2]], velZ_[t[2]]},
            };
            Element elem = membraneElement(rest_[idx], x, sheet);
            for (int e = 0; e < 3; ++e) {
                const int a = kEdgeA[e];
                const int b = kEdgeB[e];
                const BalloonVec3 d = x[b] - x[a];
                const float len2 = d.lengthSquared();
                if (len2 > 0.0f) {
                    const float damp = membrane_.damping * std::min(scratchShare_[t[a]], scratchShare_[t[b]]);
                    const BalloonVec3 pull = d * (sheet * damp * (v[b] - v[a]).dot(d) / len2);
                    elem.force[a] += pull * 0.5f;
                    elem.force[b] -= pull * 0.5f;
                }
            }
            const float p0 = perMetre.dot(x[0] - centre);
            const float p1 = perMetre.dot(x[1] - centre);
            const float p2 = perMetre.dot(x[2] - centre);
            const float sum = p0 + p1 + p2;
            elem.force[0] += elem.cross * ((sum + p0) / 24.0f);
            elem.force[1] += elem.cross * ((sum + p1) / 24.0f);
            elem.force[2] += elem.cross * ((sum + p2) / 24.0f);
            scratchElements_[idx] = elem;
        }
    };

    if (pool && tCount >= kParallelTriangles) {
        ParallelForOptions opt;
        opt.grain = static_cast<int>(kBlockSize);
        pool->parallelFor(static_cast<int>(tCount), evalRange, opt);
    } else {
        evalRange(0, static_cast<int>(tCount));
    }
}

BalloonError WaterBalloon::substep(float h,
                                   const BalloonVec3& gravity,
                                   const BalloonVec3& gradientField,
                                   BalloonSdfFn collider,
                                   void* colliderCtx,
                                   BalloonVec3& outMomentumDelta,
                                   double& outMultiplier,
                                   double outNormalImpulse[3]) {
    const std::size_t n = unit_.size();
    const bool intact = !ruptured_;

    scratchForce_.assign(n, BalloonVec3{0.0f, 0.0f, 0.0f});
    scratchGrad_.assign(n, BalloonVec3{0.0f, 0.0f, 0.0f});
    const std::size_t tCount = triangles_.size();
    for (std::size_t ti = 0; ti < tCount; ++ti) {
        const auto& t = triangles_[ti];
        const Element& e = scratchElements_[ti];
        for (int c = 0; c < 3; ++c) {
            const std::uint32_t v = t[c];
            scratchForce_[v] += e.force[c];
            scratchGrad_[v] += e.cross / 6.0f;
        }
    }

    scratchMass_.resize(n);
    scratchInvMass_.resize(n);
    scratchOldPos_.resize(n);
    scratchBeforeVel_.resize(n);
    scratchPos_.resize(n);
    scratchVel_.resize(n);

    for (std::size_t i = 0; i < n; ++i) {
        const float m = vertexMass(i);
        const float inv = pinned_[i] ? 0.0f : (1.0f / m);
        scratchMass_[i] = m;
        scratchInvMass_[i] = inv;
        const BalloonVec3 p{posX_[i], posY_[i], posZ_[i]};
        const BalloonVec3 v{velX_[i], velY_[i], velZ_[i]};
        scratchOldPos_[i] = p;
        scratchBeforeVel_[i] = v;
        BalloonVec3 vel = v;
        if (inv > 0.0f) {
            BalloonVec3 a = gravity + scratchForce_[i] * inv;
            if (intact) {
                a -= gradientField * (waterMass_[i] * inv);
            }
            vel += a * h;
        }
        scratchVel_[i] = vel;
        scratchPos_[i] = p + vel * h;
    }

    double denominator = 0.0;
    if (intact) {
        for (std::size_t i = 0; i < n; ++i) {
            denominator += static_cast<double>(scratchInvMass_[i] * scratchGrad_[i].lengthSquared());
        }
    }

    double multiplier = 0.0;
    DVec3 normalImpulse{0.0, 0.0, 0.0};
    const float clearance = 0.5f * membrane_.thickness;
    const float normalEps = 0.5f * std::max(clearance, 1e-5f);

    for (int iter = 0; iter < 2; ++iter) {
        if (denominator > 0.0) {
            const double error = volumeOfScratchPos() - waterVolume_;
            const double lambda = -error / denominator;
            multiplier += lambda / static_cast<double>(h);
            const float lamF = static_cast<float>(lambda);
            for (std::size_t i = 0; i < n; ++i) {
                const BalloonVec3 shift = scratchGrad_[i] * (lamF * scratchInvMass_[i]);
                scratchPos_[i] += shift;
                scratchVel_[i] += shift / h;
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (scratchInvMass_[i] == 0.0f) {
                continue;
            }
            if (!scratchPos_[i].isFinite()) {
                return BalloonError::NonFiniteUpdate;
            }
            const float distance = collider(scratchPos_[i], colliderCtx);
            // Positive infinity is open space. NaN fails (distance >= clearance) and is caught below.
            if (distance >= clearance) {
                continue;
            }
            if (!std::isfinite(distance)) {
                return BalloonError::NonFiniteContact;
            }
            BalloonVec3 outN;
            if (!checkedNormal(scratchPos_[i], normalEps, collider, colliderCtx, outN)) {
                return BalloonError::NonFiniteContact;
            }
            const float depth = clearance - distance;
            BalloonVec3 shift = outN * depth;
            if (!shift.isFinite()) {
                return BalloonError::NonFiniteContact;
            }
            normalImpulse += DVec3(shift * (scratchMass_[i] / h));
            const BalloonVec3 moved = scratchPos_[i] + shift - scratchOldPos_[i];
            const BalloonVec3 along = moved - outN * moved.dot(outN);
            const float len = along.length();
            if (len > 0.0f) {
                shift -= along * std::min(membrane_.friction * depth / len, 1.0f);
            }
            scratchPos_[i] += shift;
            scratchVel_[i] += shift / h;
        }
    }

    DVec3 change{0.0, 0.0, 0.0};
    double totalMass = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!scratchPos_[i].isFinite() || !scratchVel_[i].isFinite()) {
            return BalloonError::NonFiniteUpdate;
        }
        posX_[i] = scratchPos_[i].x;
        posY_[i] = scratchPos_[i].y;
        posZ_[i] = scratchPos_[i].z;
        velX_[i] = scratchVel_[i].x;
        velY_[i] = scratchVel_[i].y;
        velZ_[i] = scratchVel_[i].z;
        change += DVec3((scratchVel_[i] - scratchBeforeVel_[i]) * scratchMass_[i]);
        totalMass += static_cast<double>(scratchMass_[i]);
    }

    outMomentumDelta = (change / totalMass).toFloat();
    outMultiplier = multiplier;
    outNormalImpulse[0] = normalImpulse.x;
    outNormalImpulse[1] = normalImpulse.y;
    outNormalImpulse[2] = normalImpulse.z;
    return BalloonError::Ok;
}

double WaterBalloon::signedVolume() const {
    const DVec3 origin(posX_[0], posY_[0], posZ_[0]);
    double six = 0.0;
    for (const auto& t : triangles_) {
        const DVec3 a = DVec3(posX_[t[0]], posY_[t[0]], posZ_[t[0]]) - origin;
        const DVec3 b = DVec3(posX_[t[1]], posY_[t[1]], posZ_[t[1]]) - origin;
        const DVec3 c = DVec3(posX_[t[2]], posY_[t[2]], posZ_[t[2]]) - origin;
        six += a.dot(b.cross(c));
    }
    return six / 6.0;
}

double WaterBalloon::volumeOfScratchPos() const {
    const DVec3 origin(scratchPos_[0]);
    double six = 0.0;
    for (const auto& t : triangles_) {
        const DVec3 a = DVec3(scratchPos_[t[0]]) - origin;
        const DVec3 b = DVec3(scratchPos_[t[1]]) - origin;
        const DVec3 c = DVec3(scratchPos_[t[2]]) - origin;
        six += a.dot(b.cross(c));
    }
    return six / 6.0;
}

void WaterBalloon::captureReleasedSnapshot() {
    const std::size_t n = unit_.size();
    released_.positions.resize(n);
    released_.velocities.resize(n);
    released_.waterMass.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        released_.positions[i] = {posX_[i], posY_[i], posZ_[i]};
        released_.velocities[i] = {velX_[i], velY_[i], velZ_[i]};
        released_.waterMass[i] = waterMass_[i];
    }
    released_.triangles.assign(triangles_.begin(), triangles_.end());
}

void WaterBalloon::rupture(std::size_t seed, float crackSpeed) {
    captureReleasedSnapshot();
    planCracks(seed, crackSpeed);
    ruptured_ = true;
    cutNext_ = 0;
    tearAge_ = 0.0f;
}

void WaterBalloon::planCracks(std::size_t seed, float speed) {
    const auto& tri = triangles_[seed];
    const BalloonVec3 x[3] = {
        {posX_[tri[0]], posY_[tri[0]], posZ_[tri[0]]},
        {posX_[tri[1]], posY_[tri[1]], posZ_[tri[1]]},
        {posX_[tri[2]], posY_[tri[2]], posZ_[tri[2]]},
    };
    BalloonVec3 f1, f2;
    deformationColumns(rest_[seed].inv00, rest_[seed].inv01, rest_[seed].inv11, x, f1, f2);
    float ex = 1.0f, ey = 0.0f, k = 0.0f;
    principalEigen(f1, f2, ex, ey, k);
    const BalloonVec3 stretched = f1 * ex + f2 * ey;
    const BalloonVec3 face = (x[1] - x[0]).cross(x[2] - x[0]);
    BalloonVec3 along = normalizeOrZero(face.cross(stretched));
    if (k <= 0.0f || (along.x == 0.0f && along.y == 0.0f && along.z == 0.0f)) {
        along = normalizeOr(x[1] - x[0], BalloonVec3{1.0f, 0.0f, 0.0f});
    }

    const std::uint32_t start = tri[0];
    const BalloonVec3 centre = unit_[start];
    const BalloonVec3 d1 = x[1] - x[0];
    const BalloonVec3 d2 = x[2] - x[0];
    const float g11 = d1.dot(d1);
    const float g12 = d1.dot(d2);
    const float g22 = d2.dot(d2);
    const float det = g11 * g22 - g12 * g12;
    const float p1 = along.dot(d1);
    const float p2 = along.dot(d2);
    const BalloonVec3 material =
        (unit_[tri[1]] - centre) * ((g22 * p1 - g12 * p2) / det) +
        (unit_[tri[2]] - centre) * ((g11 * p2 - g12 * p1) / det);
    const BalloonVec3 first = normalizeOr(material - centre * material.dot(centre),
                                          anyOrthonormalVector(centre));
    const BalloonVec3 second = centre.cross(first);

    cuts_.clear();
    scratchTaken_.assign(unit_.size(), 0);
    scratchTaken_[start] = 1;

    const BalloonVec3 headings[4] = {first, -first, second, -second};
    for (int hIdx = 0; hIdx < 4; ++hIdx) {
        const BalloonVec3 plane = normalizeOrZero(centre.cross(headings[hIdx]));
        std::uint32_t at = start;
        float time = 0.0f;
        for (;;) {
            const BalloonVec3 ahead = plane.cross(unit_[at]);
            bool hasNext = false;
            std::uint32_t bestJ = 0;
            float bestScore = 0.0f;
            const std::uint32_t nbBegin = nbrOffsets_[at];
            const std::uint32_t nbEnd = nbrOffsets_[at + 1];
            for (std::uint32_t ni = nbBegin; ni < nbEnd; ++ni) {
                const std::uint32_t j = nbrTargets_[ni];
                if (scratchTaken_[j]) continue;
                const BalloonVec3 diff = unit_[j] - unit_[at];
                if (diff.dot(ahead) <= 0.0f) continue;
                const BalloonVec3 stepDir = normalizeOrZero(diff);
                const float score = stepDir.dot(ahead) - 4.0f * std::fabs(unit_[j].dot(plane));
                if (!hasNext) {
                    hasNext = true;
                    bestJ = j;
                    bestScore = score;
                } else {
                    const std::int32_t ks = f32TotalKey(score);
                    const std::int32_t kb = f32TotalKey(bestScore);
                    // Matches Rust max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
                    if (ks > kb || (ks == kb && j < bestJ)) {
                        bestJ = j;
                        bestScore = score;
                    }
                }
            }
            if (!hasNext) break;
            if (unit_[bestJ].dot(centre) < kArmEnd) break;

            const BalloonVec3 pAt{posX_[at], posY_[at], posZ_[at]};
            const BalloonVec3 pNext{posX_[bestJ], posY_[bestJ], posZ_[bestJ]};
            time += (pNext - pAt).length() / speed;

            const std::uint32_t eu = std::min(at, bestJ);
            const std::uint32_t ev = std::max(at, bestJ);
            EdgeEntry probe{eu, ev, 0, 0};
            auto it = std::lower_bound(edgeTable_.begin(), edgeTable_.end(), probe,
                [](const EdgeEntry& lhs, const EdgeEntry& rhs) {
                    if (lhs.u != rhs.u) return lhs.u < rhs.u;
                    return lhs.v < rhs.v;
                });
            while (it != edgeTable_.end() && it->u == eu && it->v == ev) {
                cuts_.push_back(CutEvent{it->tri, it->edge, time});
                ++it;
            }
            scratchTaken_[bestJ] = 1;
            at = bestJ;
        }
    }

    std::sort(cuts_.begin(), cuts_.end(), [](const CutEvent& a, const CutEvent& b) {
        const std::int32_t ka = f32TotalKey(a.time);
        const std::int32_t kb = f32TotalKey(b.time);
        if (ka != kb) return ka < kb;
        if (a.triangle != b.triangle) return a.triangle < b.triangle;
        return a.edge < b.edge;
    });
}

bool WaterBalloon::openCracks(float h) {
    if (!ruptured_) return false;
    tearAge_ += h;
    scratchTouched_.clear();
    while (cutNext_ < cuts_.size()) {
        const CutEvent& ev = cuts_[cutNext_];
        if (ev.time > tearAge_) break;
        ++cutNext_;
        cut_[ev.triangle][ev.edge] = 1;
        const auto& t = triangles_[ev.triangle];
        scratchTouched_.push_back(t[(ev.edge + 1) % 3]);
        scratchTouched_.push_back(t[(ev.edge + 2) % 3]);
    }
    if (scratchTouched_.empty()) return false;

    std::sort(scratchTouched_.begin(), scratchTouched_.end());
    scratchTouched_.erase(std::unique(scratchTouched_.begin(), scratchTouched_.end()),
                          scratchTouched_.end());

    const std::size_t before = unit_.size();
    for (std::uint32_t v : scratchTouched_) {
        splitVertex(v);
    }
    return unit_.size() > before;
}

void WaterBalloon::splitVertex(std::uint32_t vertex) {
    scratchAround_.clear();
    const std::uint32_t tCount = static_cast<std::uint32_t>(triangles_.size());
    for (std::uint32_t ti = 0; ti < tCount; ++ti) {
        const auto& t = triangles_[ti];
        if (t[0] == vertex || t[1] == vertex || t[2] == vertex) {
            scratchAround_.push_back(ti);
        }
    }
    const std::size_t m = scratchAround_.size();
    if (m < 2) return;

    auto contains = [](const std::array<std::uint32_t, 3>& t, std::uint32_t v) {
        return t[0] == v || t[1] == v || t[2] == v;
    };
    auto joined = [&](std::uint32_t triA, std::uint32_t triB) {
        const auto& ta = triangles_[triA];
        const auto& tb = triangles_[triB];
        for (int c = 0; c < 3; ++c) {
            if (cut_[triA][c]) continue;
            const std::uint32_t p = ta[(c + 1) % 3];
            const std::uint32_t q = ta[(c + 2) % 3];
            if ((p == vertex || q == vertex) && contains(tb, p) && contains(tb, q)) {
                return true;
            }
        }
        return false;
    };

    constexpr std::uint32_t kUnassigned = std::numeric_limits<std::uint32_t>::max();
    scratchFan_.assign(m, kUnassigned);
    std::uint32_t fans = 0;
    for (std::size_t first = 0; first < m; ++first) {
        if (scratchFan_[first] != kUnassigned) continue;
        scratchFan_[first] = fans;
        scratchStack_.clear();
        scratchStack_.push_back(static_cast<std::uint32_t>(first));
        while (!scratchStack_.empty()) {
            const std::size_t a = scratchStack_.back();
            scratchStack_.pop_back();
            for (std::size_t b = 0; b < m; ++b) {
                if (scratchFan_[b] == kUnassigned && joined(scratchAround_[a], scratchAround_[b])) {
                    scratchFan_[b] = fans;
                    scratchStack_.push_back(static_cast<std::uint32_t>(b));
                }
            }
        }
        ++fans;
    }
    if (fans < 2) return;

    float totalArea = 0.0f;
    for (std::size_t i = 0; i < m; ++i) {
        totalArea += rest_[scratchAround_[i]].area;
    }
    scratchShares_.assign(fans, 0.0f);
    for (std::size_t i = 0; i < m; ++i) {
        scratchShares_[scratchFan_[i]] += rest_[scratchAround_[i]].area / totalArea;
    }

    const std::size_t v = static_cast<std::size_t>(vertex);
    const float skin = skinMass_[v];
    const float water = waterMass_[v];
    for (std::uint32_t f = 1; f < fans; ++f) {
        const std::uint32_t newV = static_cast<std::uint32_t>(unit_.size());
        unit_.push_back(unit_[v]);
        posX_.push_back(posX_[v]);
        posY_.push_back(posY_[v]);
        posZ_.push_back(posZ_[v]);
        velX_.push_back(velX_[v]);
        velY_.push_back(velY_[v]);
        velZ_.push_back(velZ_[v]);
        pinned_.push_back(pinned_[v]);
        skinMass_.push_back(skin * scratchShares_[f]);
        waterMass_.push_back(water * scratchShares_[f]);
        for (std::size_t i = 0; i < m; ++i) {
            if (scratchFan_[i] == f) {
                auto& t = triangles_[scratchAround_[i]];
                for (int c = 0; c < 3; ++c) {
                    if (t[c] == vertex) {
                        t[c] = newV;
                    }
                }
            }
        }
    }
    skinMass_[v] = skin * scratchShares_[0];
    waterMass_[v] = water * scratchShares_[0];
}

std::uint64_t WaterBalloon::stateHash() const {
    std::uint64_t h = kFnv1a64Offset;
    for (float v : posX_) hashF32(h, v);
    for (float v : posY_) hashF32(h, v);
    for (float v : posZ_) hashF32(h, v);
    for (float v : velX_) hashF32(h, v);
    for (float v : velY_) hashF32(h, v);
    for (float v : velZ_) hashF32(h, v);
    return h;
}

BalloonError WaterBalloon::waterPoints(float spacing, std::vector<WaterPoint>& out) const {
    out.clear();
    if (!std::isfinite(spacing) || spacing <= 0.0f) {
        return BalloonError::InvalidWaterSpacing;
    }

    ReleasedSnapshot present;
    const ReleasedSnapshot* state = nullptr;
    if (ruptured_) {
        state = &released_;
    } else {
        const BalloonError st = checkState();
        if (st != BalloonError::Ok) return st;
        const std::size_t n = unit_.size();
        present.positions.resize(n);
        present.velocities.resize(n);
        present.waterMass = waterMass_;
        present.triangles = triangles_;
        for (std::size_t i = 0; i < n; ++i) {
            present.positions[i] = {posX_[i], posY_[i], posZ_[i]};
            present.velocities[i] = {velX_[i], velY_[i], velZ_[i]};
        }
        state = &present;
    }

    BalloonVec3 low{
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity()
    };
    BalloonVec3 high{
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity()
    };
    for (const BalloonVec3& p : state->positions) {
        low.x = std::min(low.x, p.x);
        low.y = std::min(low.y, p.y);
        low.z = std::min(low.z, p.z);
        high.x = std::max(high.x, p.x);
        high.y = std::max(high.y, p.y);
        high.z = std::max(high.z, p.z);
    }

    const float cx = std::ceil((high.x - low.x) / spacing);
    const float cy = std::ceil((high.y - low.y) / spacing);
    const float cz = std::ceil((high.z - low.z) / spacing);
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(cz) ||
        std::max({cx, cy, cz}) > 1e6f) {
        return BalloonError::WaterSpacingTooFine;
    }

    const std::uint64_t nx = std::max<std::uint64_t>(1, static_cast<std::uint64_t>(cx));
    const std::uint64_t ny = std::max<std::uint64_t>(1, static_cast<std::uint64_t>(cy));
    const std::uint64_t nz = std::max<std::uint64_t>(1, static_cast<std::uint64_t>(cz));
    if (nx > kMaxWaterPoints / ny || (nx * ny) > kMaxWaterPoints / nz) {
        return BalloonError::WaterSpacingTooFine;
    }

    struct Crossing {
        double y;
        int winding;
        DVec3 vel;
    };
    std::vector<std::vector<Crossing>> crossings(static_cast<std::size_t>(nx * nz));

    const double sp = static_cast<double>(spacing);
    auto atCoord = [sp](float start, std::uint64_t idx, double shift) {
        return static_cast<double>(start) + (static_cast<double>(idx) + shift) * sp;
    };

    auto rangeAxis = [sp](double a, double b, double c, float start, std::uint64_t nLim,
                          std::uint64_t& firstOut, std::uint64_t& lastOut) {
        const double lo = (std::min({a, b, c}) - static_cast<double>(start)) / sp;
        const double hi = (std::max({a, b, c}) - static_cast<double>(start)) / sp;
        const double f = std::max(0.0, std::floor(lo - 1.0));
        const double l = std::max(0.0, std::ceil(hi + 1.0));
        firstOut = static_cast<std::uint64_t>(f);
        lastOut = std::min<std::uint64_t>(static_cast<std::uint64_t>(l), nLim);
    };

    for (const auto& t : state->triangles) {
        const DVec3 p[3] = {
            DVec3(state->positions[t[0]]),
            DVec3(state->positions[t[1]]),
            DVec3(state->positions[t[2]]),
        };
        const double area = (p[1].z - p[0].z) * (p[2].x - p[0].x) -
                            (p[1].x - p[0].x) * (p[2].z - p[0].z);
        if (area == 0.0) continue;

        std::uint64_t k0 = 0, k1 = 0, i0 = 0, i1 = 0;
        rangeAxis(p[0].z, p[1].z, p[2].z, low.z, nz, k0, k1);
        rangeAxis(p[0].x, p[1].x, p[2].x, low.x, nx, i0, i1);

        const double areaSign = area > 0.0 ? 1.0 : -1.0;
        const int winding = area > 0.0 ? 1 : -1;

        for (std::uint64_t k = k0; k < k1; ++k) {
            const double z = atCoord(low.z, k, 0.497);
            for (std::uint64_t i = i0; i < i1; ++i) {
                const double x = atCoord(low.x, i, 0.503);
                double weight[3] = {0.0, 0.0, 0.0};
                bool inside = true;
                for (int c = 0; c < 3; ++c) {
                    const std::uint32_t aIdx = t[(c + 1) % 3];
                    const std::uint32_t bIdx = t[(c + 2) % 3];
                    const std::uint32_t first = std::min(aIdx, bIdx);
                    const std::uint32_t second = std::max(aIdx, bIdx);
                    const DVec3 u(state->positions[first]);
                    const DVec3 v(state->positions[second]);
                    const double e = (v.z - u.z) * (x - u.x) - (v.x - u.x) * (z - u.z);
                    weight[c] = (aIdx == first) ? e : -e;
                    const double side = weight[c] * areaSign;
                    const bool ok = (side > 0.0) || (side == 0.0 && ((aIdx == first) == (area > 0.0)));
                    inside = inside && ok;
                }
                if (!inside) continue;

                const double sum = weight[0] + weight[1] + weight[2];
                double y = 0.0;
                DVec3 vel{0.0, 0.0, 0.0};
                for (int c = 0; c < 3; ++c) {
                    const double w = weight[c] / sum;
                    y += p[c].y * w;
                    vel += DVec3(state->velocities[t[c]]) * w;
                }
                crossings[static_cast<std::size_t>(k * nx + i)].push_back(Crossing{y, winding, vel});
            }
        }
    }

    struct RawPoint {
        BalloonVec3 pos;
        DVec3 vel;
    };
    std::vector<RawPoint> rawPoints;
    for (std::uint64_t col = 0; col < nx * nz; ++col) {
        auto& hits = crossings[static_cast<std::size_t>(col)];
        if (hits.size() < 2) continue;
        std::sort(hits.begin(), hits.end(), [](const Crossing& a, const Crossing& b) {
            return f64TotalKey(a.y) < f64TotalKey(b.y);
        });
        const double x = atCoord(low.x, col % nx, 0.503);
        const double z = atCoord(low.z, col / nx, 0.497);
        int winding = 0;
        for (std::size_t hIdx = 0; hIdx + 1 < hits.size(); ++hIdx) {
            winding += hits[hIdx].winding;
            if (winding == 0) continue;
            const double bottom = hits[hIdx].y;
            const double top = hits[hIdx + 1].y;
            const double first = (bottom - static_cast<double>(low.y)) / sp - 0.5;
            std::uint64_t j = static_cast<std::uint64_t>(std::max(0.0, std::ceil(first)));
            while (j < ny && atCoord(low.y, j, 0.5) < top) {
                const double y = atCoord(low.y, j, 0.5);
                const double s = (top > bottom) ? ((y - bottom) / (top - bottom)) : 0.5;
                const DVec3 v = hits[hIdx].vel + (hits[hIdx + 1].vel - hits[hIdx].vel) * s;
                rawPoints.push_back(RawPoint{
                    BalloonVec3{static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)},
                    v
                });
                ++j;
            }
        }
    }

    if (rawPoints.empty()) {
        return BalloonError::WaterSpacingTooCoarse;
    }

    const float share = static_cast<float>(waterVolume_ / static_cast<double>(rawPoints.size()));
    if (!(share > 0.0f && std::isfinite(share))) {
        return BalloonError::WaterVolumeOutOfRange;
    }

    DVec3 momentum{0.0, 0.0, 0.0};
    double totalMass = 0.0;
    for (std::size_t i = 0; i < state->velocities.size(); ++i) {
        const double m = static_cast<double>(state->waterMass[i]);
        momentum += DVec3(state->velocities[i]) * m;
        totalMass += m;
    }
    DVec3 meanVel{0.0, 0.0, 0.0};
    for (const auto& rp : rawPoints) {
        meanVel += rp.vel;
    }
    meanVel = meanVel / static_cast<double>(rawPoints.size());
    const DVec3 shift = momentum / totalMass - meanVel;

    out.reserve(rawPoints.size());
    for (const auto& rp : rawPoints) {
        const BalloonVec3 vel = (rp.vel + shift).toFloat();
        if (!vel.isFinite()) {
            out.clear();
            return BalloonError::WaterVelocityOutOfRange;
        }
        out.push_back(WaterPoint{rp.pos, vel, share});
    }
    return BalloonError::Ok;
}

PbMpm2DHandoffResult handoffToPbMpm2D(const std::vector<WaterPoint>& points,
                                      PbMpm2D& mpm,
                                      const PbMpm2DHandoffConfig& cfg) {
    PbMpm2DHandoffResult res;
    double sumVol = 0.0;
    double sumVx = 0.0;
    double sumVy = 0.0;
    const float velScale = cfg.cellsPerMeter * cfg.subDt;

    for (const WaterPoint& pt : points) {
        if (cfg.zSliceHalfWidth > 0.0f &&
            std::fabs(pt.position.z - cfg.zCenter) > cfg.zSliceHalfWidth) {
            continue;
        }
        const float gx = cfg.gridOffsetX + (pt.position.x - cfg.originX) * cfg.cellsPerMeter;
        const float gy = cfg.gridOffsetY + (pt.position.y - cfg.originY) * cfg.cellsPerMeter;
        const int idx = mpm.addParticle(gx, gy, PbMpmMaterial::Liquid, cfg.particleMass);
        if (idx < 0) {
            break;
        }
        mpm.setParticleDisplacement(idx, pt.velocity.x * velScale, pt.velocity.y * velScale);
        ++res.injectedCount;
        sumVol += static_cast<double>(pt.volume);
        sumVx += static_cast<double>(pt.velocity.x);
        sumVy += static_cast<double>(pt.velocity.y);
    }

    res.totalWorldVolume = static_cast<float>(sumVol);
    res.totalWorldMass = static_cast<float>(sumVol * static_cast<double>(WaterBalloon::kWaterDensity));
    if (res.injectedCount > 0) {
        res.meanVelX = static_cast<float>(sumVx / static_cast<double>(res.injectedCount));
        res.meanVelY = static_cast<float>(sumVy / static_cast<double>(res.injectedCount));
    }
    return res;
}

} // namespace mphys
