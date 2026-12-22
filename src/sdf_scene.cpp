#include "mphys/sdf_scene.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {
namespace {

Vec3 rotateInv(const Quat& q, const Vec3& v) {
    Quat qc = q.conjugate();
    Quat p{0.0, v.x, v.y, v.z};
    Quat r = qc * p * q;
    return {r.x, r.y, r.z};
}

Vec3 rotateFwd(const Quat& q, const Vec3& v) {
    Quat p{0.0, v.x, v.y, v.z};
    Quat r = q * p * q.conjugate();
    return {r.x, r.y, r.z};
}

constexpr int kMaxSdfDepth = 64; // guards against cyclic operator graphs

// Fast path matches the original scale handling; only degenerate scales take the slow branch.
inline double safeScaleSigned(double s) {
    if (s > 1e-12 || s < -1e-12) return s;
    if (!std::isfinite(s)) return 1.0;
    return (s < 0.0) ? -1.0 : 1.0;
}
inline double safeScaleAbs(double s) {
    const double a = std::abs(s);
    if (a > 1e-12) return a;
    return 1.0; // zero, tiny, or non-finite scale falls back to unit scale
}

SdfAabb emptyAabb() { return {}; }

void expandPoint(SdfAabb& b, const Vec3& p) {
    if (!b.valid) { b.mn = b.mx = p; b.valid = true; return; }
    b.mn.x = std::min(b.mn.x, p.x); b.mn.y = std::min(b.mn.y, p.y); b.mn.z = std::min(b.mn.z, p.z);
    b.mx.x = std::max(b.mx.x, p.x); b.mx.y = std::max(b.mx.y, p.y); b.mx.z = std::max(b.mx.z, p.z);
}

SdfAabb unionAabb(SdfAabb a, const SdfAabb& b) {
    if (!b.valid) return a;
    if (!a.valid) return b;
    a.mn.x = std::min(a.mn.x, b.mn.x); a.mn.y = std::min(a.mn.y, b.mn.y); a.mn.z = std::min(a.mn.z, b.mn.z);
    a.mx.x = std::max(a.mx.x, b.mx.x); a.mx.y = std::max(a.mx.y, b.mx.y); a.mx.z = std::max(a.mx.z, b.mx.z);
    return a;
}

void grow(SdfAabb& b, double e) {
    if (!b.valid) return;
    b.mn = b.mn - Vec3{e, e, e};
    b.mx = b.mx + Vec3{e, e, e};
}

} // namespace

double sdfSmoothMin(double a, double b, double k) {
    if (k <= 1e-9) return std::min(a, b);
    const double h = std::clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return b * (1.0 - h) + a * h - k * h * (1.0 - h);
}

static double sdfSmoothMax(double a, double b, double k) {
    return -sdfSmoothMin(-a, -b, k);
}

SdfNode makeSdfSphere(const Vec3& c, double radius) {
    SdfNode n; n.type = SdfNodeType::Sphere; n.translation = c; n.radius = radius; return n;
}
SdfNode makeSdfBox(const Vec3& c, const Vec3& halfExtents, double rounding) {
    SdfNode n; n.type = SdfNodeType::Box; n.translation = c; n.halfExtents = halfExtents; n.rounding = rounding; return n;
}
SdfNode makeSdfCapsule(const Vec3& a, const Vec3& b, double radius) {
    SdfNode n; n.type = SdfNodeType::Capsule; n.capsuleA = a; n.capsuleB = b; n.radius = radius; return n;
}
SdfNode makeSdfTorus(const Vec3& c, double majorR, double minorR) {
    SdfNode n; n.type = SdfNodeType::Torus; n.translation = c; n.torusMajor = majorR; n.torusMinor = minorR; return n;
}
SdfNode makeSdfPlane(const Vec3& normal, double offset) {
    SdfNode n; n.type = SdfNodeType::Plane; n.planeNormal = normal; n.planeOffset = offset; return n;
}
SdfNode makeSdfOp(SdfNodeType op, int left, int right, double k) {
    SdfNode n; n.type = op; n.left = left; n.right = right; n.smoothK = k; return n;
}

int SdfScene::addNode(const SdfNode& node) {
    nodes_.push_back(node);
    lastAabb_.push_back(emptyAabb());
    const int id = static_cast<int>(nodes_.size()) - 1;
    if (root_ < 0) root_ = id;
    lastAabb_[static_cast<size_t>(id)] = worldAabb(id);
    return id;
}

Vec3 SdfScene::toLocal(const SdfNode& n, const Vec3& p) const {
    // Signed scale keeps mirrored (negative scale) nodes consistent with the |scale| distance factor.
    return rotateInv(n.rotation, p - n.translation) / safeScaleSigned(n.scale);
}

// Iterative post-order evaluation with fixed stack buffers: no recursion, so a cyclic
// operator graph cannot overflow the call stack, and the primitive path pays nothing
// for a depth argument. Graphs deeper than kMaxSdfDepth evaluate to the far value.
double SdfScene::evalNode(int id, const Vec3& p) const {
    constexpr int kCap = kMaxSdfDepth + 1;
    int ids[kCap];
    unsigned char state[kCap];
    double leftVal[kCap];
    int sp = 0;
    double result = 1e6;
    ids[0] = id;
    state[0] = 0;
    for (;;) {
        const int cur = ids[sp];
        if (cur < 0 || cur >= static_cast<int>(nodes_.size())) {
            result = 1e6;
        } else {
            const SdfNode& n = nodes_[static_cast<size_t>(cur)];
            const bool isOp = n.type == SdfNodeType::Union || n.type == SdfNodeType::Subtract ||
                              n.type == SdfNodeType::Intersect || n.type == SdfNodeType::SmoothUnion ||
                              n.type == SdfNodeType::SmoothSubtract;
            if (isOp) {
                if (state[sp] == 0) {
                    if (sp + 1 >= kCap) return 1e6;
                    state[sp] = 1;
                    ++sp;
                    ids[sp] = n.left;
                    state[sp] = 0;
                    continue;
                }
                if (state[sp] == 1) {
                    leftVal[sp] = result;
                    state[sp] = 2;
                    ++sp;
                    ids[sp] = n.right;
                    state[sp] = 0;
                    continue;
                }
                const double a = leftVal[sp];
                const double b = result;
                switch (n.type) {
                    case SdfNodeType::Union: result = std::min(a, b); break;
                    case SdfNodeType::Subtract: result = std::max(a, -b); break;
                    case SdfNodeType::Intersect: result = std::max(a, b); break;
                    case SdfNodeType::SmoothUnion: result = sdfSmoothMin(a, b, n.smoothK); break;
                    default: result = sdfSmoothMax(a, -b, n.smoothK); break;
                }
            } else {
                const double s = safeScaleAbs(n.scale);
                switch (n.type) {
                    case SdfNodeType::Sphere: {
                        const Vec3 lp = toLocal(n, p);
                        result = (lp.len() - n.radius) * s;
                        break;
                    }
                    case SdfNodeType::Box: {
                        const Vec3 lp = toLocal(n, p);
                        const Vec3 b = n.halfExtents;
                        const double r = std::max(0.0, n.rounding);
                        Vec3 q{std::abs(lp.x) - b.x + r, std::abs(lp.y) - b.y + r, std::abs(lp.z) - b.z + r};
                        Vec3 qpos{std::max(q.x, 0.0), std::max(q.y, 0.0), std::max(q.z, 0.0)};
                        const double outside = qpos.len();
                        const double inside = std::min(std::max(q.x, std::max(q.y, q.z)), 0.0);
                        result = (outside + inside - r) * s;
                        break;
                    }
                    case SdfNodeType::Capsule: {
                        const Vec3 lp = toLocal(n, p);
                        const Vec3 ba = n.capsuleB - n.capsuleA;
                        const Vec3 pa = lp - n.capsuleA;
                        const double denom = ba.lenSq();
                        const double t = (denom > 1e-18) ? std::clamp(pa.dot(ba) / denom, 0.0, 1.0) : 0.0;
                        result = ((pa - ba * t).len() - n.radius) * s;
                        break;
                    }
                    case SdfNodeType::Torus: {
                        const Vec3 lp = toLocal(n, p);
                        const double qx = std::sqrt(lp.x * lp.x + lp.z * lp.z) - n.torusMajor;
                        result = (std::sqrt(qx * qx + lp.y * lp.y) - n.torusMinor) * s;
                        break;
                    }
                    case SdfNodeType::Plane: {
                        Vec3 nn = n.planeNormal;
                        const double l = nn.len();
                        nn = (l > 1e-12) ? nn / l : Vec3{0, 1, 0};
                        const Vec3 wn = rotateFwd(n.rotation, nn);
                        result = wn.dot(p - n.translation) - n.planeOffset * s;
                        break;
                    }
                    default:
                        result = 1e6;
                        break;
                }
            }
        }
        if (sp == 0) return result;
        --sp;
    }
}

double SdfScene::eval(const Vec3& p) const { return evalNode(root_, p); }

Vec3 SdfScene::evalNormal(const Vec3& p, double eps) const {
    if (!(eps > 0.0)) eps = 1e-4;
    const double dx = eval({p.x + eps, p.y, p.z}) - eval({p.x - eps, p.y, p.z});
    const double dy = eval({p.x, p.y + eps, p.z}) - eval({p.x, p.y - eps, p.z});
    const double dz = eval({p.x, p.y, p.z + eps}) - eval({p.x, p.y, p.z - eps});
    Vec3 n{dx, dy, dz};
    const double l = n.len();
    if (!(l > 1e-12) || !std::isfinite(l)) return {0.0, 1.0, 0.0};
    return n / l;
}

SdfAabb SdfScene::worldAabb(int id) const { return worldAabbDepth(id, 0); }

SdfAabb SdfScene::worldAabbDepth(int id, int depth) const {
    SdfAabb out;
    if (id < 0 || id >= static_cast<int>(nodes_.size()) || depth > kMaxSdfDepth) return out;
    const SdfNode& n = nodes_[static_cast<size_t>(id)];
    const double s = safeScaleAbs(n.scale);
    auto worldOfLocal = [&](const Vec3& lp) {
        return n.translation + rotateFwd(n.rotation, lp * s);
    };
    switch (n.type) {
        case SdfNodeType::Sphere: {
            const double r = n.radius * s;
            out.mn = n.translation - Vec3{r, r, r};
            out.mx = n.translation + Vec3{r, r, r};
            out.valid = true;
            return out;
        }
        case SdfNodeType::Box: {
            const Vec3 h = n.halfExtents * s;
            for (int i = 0; i < 8; ++i) {
                Vec3 lp{(i & 1) ? n.halfExtents.x : -n.halfExtents.x,
                        (i & 2) ? n.halfExtents.y : -n.halfExtents.y,
                        (i & 4) ? n.halfExtents.z : -n.halfExtents.z};
                expandPoint(out, worldOfLocal(lp));
            }
            (void)h;
            return out;
        }
        case SdfNodeType::Capsule: {
            const double r = n.radius * s;
            expandPoint(out, worldOfLocal(n.capsuleA));
            expandPoint(out, worldOfLocal(n.capsuleB));
            grow(out, r);
            return out;
        }
        case SdfNodeType::Torus: {
            const double r = (n.torusMajor + n.torusMinor) * s;
            const double hy = n.torusMinor * s;
            // conservative axis-aligned bound of rotated torus
            for (int i = 0; i < 8; ++i) {
                Vec3 lp{(i & 1) ? r / s : -r / s, (i & 2) ? hy / s : -hy / s, (i & 4) ? r / s : -r / s};
                expandPoint(out, worldOfLocal(lp));
            }
            return out;
        }
        case SdfNodeType::Plane: {
            // unbounded: cover the configured grid if present, else a large box
            if (!field_.values.empty()) {
                out.mn = field_.origin;
                out.mx = field_.gridToWorld(field_.nx - 1, field_.ny - 1, field_.nz - 1);
            } else {
                out.mn = {-1e3, -1e3, -1e3};
                out.mx = {1e3, 1e3, 1e3};
            }
            out.valid = true;
            return out;
        }
        default: {
            out = unionAabb(worldAabbDepth(n.left, depth + 1), worldAabbDepth(n.right, depth + 1));
            if (n.type == SdfNodeType::SmoothUnion || n.type == SdfNodeType::SmoothSubtract) grow(out, n.smoothK);
            return out;
        }
    }
}

double SdfScene::influenceExpand(int id) const {
    double k = 0.0;
    // Any smooth operator anywhere can blend across k; use the max smooth radius in the scene.
    (void)id;
    for (const auto& n : nodes_) {
        if (n.type == SdfNodeType::SmoothUnion || n.type == SdfNodeType::SmoothSubtract) k = std::max(k, n.smoothK);
    }
    return k;
}

void SdfScene::configureGrid(int nx, int ny, int nz, const Vec3& origin, double dx) {
    // Marching cubes needs at least 2 samples per axis; reject degenerate spacing.
    nx = std::max(2, nx); ny = std::max(2, ny); nz = std::max(2, nz);
    if (!std::isfinite(dx) || dx <= 0.0) dx = 0.1;
    field_ = ScalarField3D(nx, ny, nz, origin, dx);
    pending_.clear();
    pendingHead_ = 0;
    queued_.assign(field_.values.size(), 0);
    lastUpdatedCells_ = 0;
}

namespace {
// Narrow band: the stored grid keeps exact distances only within a few cells of
// the surface. Farther samples saturate, so a moved node cannot change them and
// the dirty AABB stays local while the stored field still equals a full rebuild.
float storeValue(double v, double dx) {
    const double band = 4.0 * dx;
    return static_cast<float>(std::clamp(v, -band, band));
}
} // namespace

void SdfScene::rebuildFull() {
    if (field_.values.empty()) return;
    for (int z = 0; z < field_.nz; ++z) {
        for (int y = 0; y < field_.ny; ++y) {
            for (int x = 0; x < field_.nx; ++x) {
                field_.values[field_.idx(x, y, z)] = storeValue(eval(field_.gridToWorld(x, y, z)), field_.dx);
            }
        }
    }
    lastUpdatedCells_ = static_cast<long long>(field_.values.size());
    pending_.clear();
    pendingHead_ = 0;
    std::fill(queued_.begin(), queued_.end(), 0);
    for (int i = 0; i < static_cast<int>(nodes_.size()); ++i) lastAabb_[static_cast<size_t>(i)] = worldAabb(i);
}

void SdfScene::markDirtyAabb(const SdfAabb& a, const SdfAabb& b, double expand) {
    SdfAabb u = unionAabb(a, b);
    if (!u.valid || field_.values.empty()) return;
    grow(u, expand + 5.0 * field_.dx); // narrow-band width (4 cells) + one cell halo so MC neighbourhood stays consistent
    const double dx = field_.dx;
    auto toIdx = [&](double w, double o, int n, bool upper) {
        const double t = (w - o) / dx;
        int i = upper ? static_cast<int>(std::ceil(t)) : static_cast<int>(std::floor(t));
        return std::clamp(i, 0, n - 1);
    };
    const int x0 = toIdx(u.mn.x, field_.origin.x, field_.nx, false);
    const int y0 = toIdx(u.mn.y, field_.origin.y, field_.ny, false);
    const int z0 = toIdx(u.mn.z, field_.origin.z, field_.nz, false);
    const int x1 = toIdx(u.mx.x, field_.origin.x, field_.nx, true);
    const int y1 = toIdx(u.mx.y, field_.origin.y, field_.ny, true);
    const int z1 = toIdx(u.mx.z, field_.origin.z, field_.nz, true);
    // If dirty box is completely outside, clamp collapses; still ok.
    if (u.mx.x < field_.origin.x || u.mn.x > field_.origin.x + dx * (field_.nx - 1)) return;
    if (u.mx.y < field_.origin.y || u.mn.y > field_.origin.y + dx * (field_.ny - 1)) return;
    if (u.mx.z < field_.origin.z || u.mn.z > field_.origin.z + dx * (field_.nz - 1)) return;

    for (int z = z0; z <= z1; ++z) {
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const size_t id = field_.idx(x, y, z);
                if (!queued_[id]) {
                    queued_[id] = 1;
                    pending_.push_back(static_cast<int>(id));
                }
            }
        }
    }
}

void SdfScene::setTransform(int id, const Vec3& translation, const Quat& rotation, double scale) {
    if (id < 0 || id >= static_cast<int>(nodes_.size())) return;
    const SdfAabb oldBox = worldAabb(id);
    nodes_[static_cast<size_t>(id)].translation = translation;
    nodes_[static_cast<size_t>(id)].rotation = rotation.normalized();
    nodes_[static_cast<size_t>(id)].scale = scale;
    const SdfAabb newBox = worldAabb(id);
    lastAabb_[static_cast<size_t>(id)] = newBox;
    markDirtyAabb(oldBox, newBox, influenceExpand(id));
}

bool SdfScene::updateDirtyRegion(int maxCellsPerUpdate) {
    lastUpdatedCells_ = 0;
    if (field_.values.empty()) return true;
    const int nx = field_.nx, ny = field_.ny;
    int budget = (maxCellsPerUpdate <= 0) ? static_cast<int>(pending_.size() - pendingHead_) : maxCellsPerUpdate;
    while (pendingHead_ < pending_.size() && budget > 0) {
        const int id = pending_[pendingHead_++];
        const int x = id % nx;
        const int y = (id / nx) % ny;
        const int z = id / (nx * ny);
        field_.values[static_cast<size_t>(id)] = storeValue(eval(field_.gridToWorld(x, y, z)), field_.dx);
        queued_[static_cast<size_t>(id)] = 0;
        --budget;
        ++lastUpdatedCells_;
    }
    if (pendingHead_ >= pending_.size()) {
        pending_.clear();
        pendingHead_ = 0;
        return true;
    }
    return false;
}

IsoMesh SdfScene::extractMesh() const {
    return extractMarchingCubes(field_, 0.0f, false);
}

} // namespace mphys
