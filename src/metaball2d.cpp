#include "mphys/metaball2d.hpp"

#include <algorithm>
#include <cmath>
#include <new>

namespace mphys {

namespace {

inline bool finiteD(double v) { return std::isfinite(v); }

inline double clampD(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

inline double smoothstepD(double e0, double e1, double x) {
    if (e1 <= e0) return x >= e1 ? 1.0 : 0.0;
    const double t = clampD((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// d/dx smoothstep
inline double smoothstepDerivD(double e0, double e1, double x) {
    if (e1 <= e0) return 0.0;
    if (x <= e0 || x >= e1) return 0.0;
    const double t = (x - e0) / (e1 - e0);
    return 6.0 * t * (1.0 - t) / (e1 - e0);
}

// Polynomial smooth max (IQ): C1, adds at most k/4 where a == b.
inline double smoothMaxD(double a, double b, double k, double& wa, double& wb) {
    if (k <= 0.0) {
        wa = a >= b ? 1.0 : 0.0;
        wb = 1.0 - wa;
        return std::max(a, b);
    }
    // smin(x, y) = mix(y, x, h) - k h (1 - h), h = clamp(0.5 + 0.5 (y - x)/k)
    const double x = -a, y = -b;
    const double hRaw = 0.5 + 0.5 * (y - x) / k;
    const double h = clampD(hRaw, 0.0, 1.0);
    const double smin = y + (x - y) * h - k * h * (1.0 - h);
    if (hRaw <= 0.0 || hRaw >= 1.0) {
        // clamped: smin equals min(x, y)
        wa = x <= y ? 1.0 : 0.0;
        wb = 1.0 - wa;
    } else {
        // dsmin/dx = h + (x - y) dh/dx - k (1 - 2h) dh/dx, dh/dx = -0.5/k
        const double dhdx = -0.5 / k;
        const double dhdy = 0.5 / k;
        const double dsdx = h + (x - y) * dhdx - k * (1.0 - 2.0 * h) * dhdx;
        const double dsdy = (1.0 - h) + (x - y) * dhdy - k * (1.0 - 2.0 * h) * dhdy;
        // smax(a,b) = -smin(-a,-b); d/da = dsdx, d/db = dsdy
        wa = dsdx;
        wb = dsdy;
    }
    return -smin;
}

inline uint8_t toByte(double v01) {
    const double v = clampD(v01, 0.0, 1.0) * 255.0 + 0.5;
    return static_cast<uint8_t>(v);
}

} // namespace

double metaballKernel(double q) {
    if (!(q < 1.0)) return 0.0;
    if (q <= 0.0) return 1.0;
    const double u = 1.0 - q * q;
    return u * u * u;
}

double metaballKernelDeriv(double q) {
    if (!(q < 1.0) || q <= 0.0) return 0.0;
    const double u = 1.0 - q * q;
    return -6.0 * q * u * u;
}

bool MetaballField2D::configure(const Metaball2DConfig& in) {
    Metaball2DConfig c = in;
    bool ok = true;
    auto fixInt = [&](int& v, int def) {
        if (v < 1) { v = def; ok = false; }
        if (v > 4096) { v = 4096; ok = false; }
    };
    fixInt(c.gridWidth, in.gridWidth < 1 ? 1 : in.gridWidth);
    fixInt(c.gridHeight, in.gridHeight < 1 ? 1 : in.gridHeight);
    auto fixPos = [&](double& v, double def) {
        if (!finiteD(v) || v <= 0.0) { v = def; ok = false; }
    };
    fixPos(c.worldWidth, 1.0);
    fixPos(c.worldHeight, 1.0);
    if (!finiteD(c.originX)) { c.originX = 0.0; ok = false; }
    if (!finiteD(c.originY)) { c.originY = 0.0; ok = false; }
    fixPos(c.supportScale, 1.6);
    if (c.supportScale < 1.0) { c.supportScale = 1.0; ok = false; }
    if (c.supportScale > 8.0) { c.supportScale = 8.0; ok = false; }
    if (!finiteD(c.isoThreshold)) { c.isoThreshold = 0.5; ok = false; }
    if (!finiteD(c.edgeSoftness) || c.edgeSoftness < 0.0) { c.edgeSoftness = 0.08; ok = false; }
    fixPos(c.domeWidth, 0.35);
    if (!finiteD(c.smoothUnionK) || c.smoothUnionK < 0.0) { c.smoothUnionK = 0.25; ok = false; }
    if (!finiteD(c.normalStrength) || c.normalStrength < 0.0) { c.normalStrength = 1.0; ok = false; }
    if (!finiteD(c.refractionStrength)) { c.refractionStrength = 0.0; ok = false; }
    fixPos(c.maxEncodedOffset, 0.1);
    if (c.fusion != MetaballFusionMode::Additive && c.fusion != MetaballFusionMode::SmoothUnion) {
        c.fusion = MetaballFusionMode::Additive;
        ok = false;
    }
    cfg_ = c;
    const size_t n = static_cast<size_t>(cfg_.gridWidth) * static_cast<size_t>(cfg_.gridHeight);
    field_.assign(n, 0.0f);
    gx_.assign(n, 0.0f);
    gy_.assign(n, 0.0f);
    alpha_.assign(n, 0.0f);
    nx_.assign(n, 0.0f);
    ny_.assign(n, 0.0f);
    nz_.assign(n, 1.0f);
    ox_.assign(n, 0.0f);
    oy_.assign(n, 0.0f);
    stats_ = Metaball2DStats{};
    return ok;
}

void MetaballField2D::reserve(int maxBlobs) {
    if (maxBlobs > 0) blobs_.reserve(static_cast<size_t>(maxBlobs));
}

int MetaballField2D::setBlobs(const MetaballBlob2D* blobs, int count) {
    blobs_.clear();
    stats_.inputBlobs = count > 0 ? count : 0;
    stats_.rejectedBlobs = 0;
    if (!blobs || count <= 0) {
        stats_.activeBlobs = 0;
        return 0;
    }
    for (int i = 0; i < count; ++i) {
        const MetaballBlob2D& b = blobs[i];
        const bool valid = finiteD(b.x) && finiteD(b.y) && finiteD(b.radius) && finiteD(b.weight) &&
                           b.radius > 0.0 && b.weight > 0.0;
        if (!valid) {
            ++stats_.rejectedBlobs;
            continue;
        }
        blobs_.push_back(b);
    }
    stats_.activeBlobs = static_cast<int>(blobs_.size());
    return stats_.activeBlobs;
}

void MetaballField2D::cellCenter(int col, int row, double& x, double& y) const {
    const double cw = cfg_.worldWidth / cfg_.gridWidth;
    const double ch = cfg_.worldHeight / cfg_.gridHeight;
    x = cfg_.originX + (col + 0.5) * cw;
    const int r = cfg_.topRowFirst ? (cfg_.gridHeight - 1 - row) : row;
    y = cfg_.originY + (r + 0.5) * ch;
}

void MetaballField2D::update() {
    const int W = cfg_.gridWidth;
    const int H = cfg_.gridHeight;
    const size_t n = field_.size();
    if (n == 0) return;
    std::fill(field_.begin(), field_.end(), 0.0f);
    std::fill(gx_.begin(), gx_.end(), 0.0f);
    std::fill(gy_.begin(), gy_.end(), 0.0f);

    const double cw = cfg_.worldWidth / W;
    const double ch = cfg_.worldHeight / H;
    const bool smooth = cfg_.fusion == MetaballFusionMode::SmoothUnion;
    const double k = cfg_.smoothUnionK;
    long long visits = 0;

    // touched mask for smooth union is implicit: a cell is "untouched" while field==0 and grad==0
    // and no blob has written it. Use alpha buffer temporarily as a touched flag (0/1).
    if (smooth) std::fill(alpha_.begin(), alpha_.end(), 0.0f);

    for (const MetaballBlob2D& b : blobs_) {
        const double R = b.radius * cfg_.supportScale;
        if (!(R > 0.0) || !finiteD(R)) continue;
        // Bounding box of cell centres within R of the blob (local update only).
        const double x0 = b.x - R, x1 = b.x + R;
        const double y0 = b.y - R, y1 = b.y + R;
        auto toIdx = [](double v, bool up) -> double {
            if (!finiteD(v)) return (std::isnan(v) || v > 0.0) ? 1e9 : -1e9;
            const double rr = up ? std::ceil(v) : std::floor(v);
            return clampD(rr, -1e9, 1e9);
        };
        int c0 = static_cast<int>(toIdx((x0 - cfg_.originX) / cw - 0.5, true));
        int c1 = static_cast<int>(toIdx((x1 - cfg_.originX) / cw - 0.5, false));
        // rows: world y of row depends on orientation
        int r0, r1;
        if (!cfg_.topRowFirst) {
            r0 = static_cast<int>(toIdx((y0 - cfg_.originY) / ch - 0.5, true));
            r1 = static_cast<int>(toIdx((y1 - cfg_.originY) / ch - 0.5, false));
        } else {
            // row = H - 1 - rWorld; larger y -> smaller row
            const double top = cfg_.originY + cfg_.worldHeight;
            r0 = static_cast<int>(toIdx((top - y1) / ch - 0.5, true));
            r1 = static_cast<int>(toIdx((top - y0) / ch - 0.5, false));
        }
        // widen by one to absorb rounding, then clamp; the distance test rejects extras
        c0 = std::max(0, c0 - 1);
        c1 = std::min(W - 1, c1 + 1);
        r0 = std::max(0, r0 - 1);
        r1 = std::min(H - 1, r1 + 1);
        if (c0 > c1 || r0 > r1) continue;
        const double invR = 1.0 / R;
        const double invR2 = invR * invR;
        for (int row = r0; row <= r1; ++row) {
            double cx, cy;
            cellCenter(0, row, cx, cy);
            const double dy = cy - b.y;
            const double dy2 = dy * dy;
            if (dy2 >= R * R) continue;
            float* fRow = field_.data() + static_cast<size_t>(row) * W;
            float* gxRow = gx_.data() + static_cast<size_t>(row) * W;
            float* gyRow = gy_.data() + static_cast<size_t>(row) * W;
            float* tRow = alpha_.data() + static_cast<size_t>(row) * W;
            for (int col = c0; col <= c1; ++col) {
                const double px = cfg_.originX + (col + 0.5) * cw;
                const double dx = px - b.x;
                const double d2 = dx * dx + dy2;
                ++visits;
                if (d2 >= R * R) continue;
                const double q2 = d2 * invR2;
                const double u = 1.0 - q2;
                const double kval = u * u * u;
                const double contrib = b.weight * kval;
                // d(contrib)/dp = w * dk/dq * dq/dp, dq/dp = (p - c) / (d R); dk/dq = -6 q u^2
                // => factor = w * (-6 u^2) / R^2
                const double gfac = b.weight * (-6.0 * u * u) * invR2;
                const double cgx = gfac * dx;
                const double cgy = gfac * dy;
                if (!smooth) {
                    fRow[col] = static_cast<float>(fRow[col] + contrib);
                    gxRow[col] = static_cast<float>(gxRow[col] + cgx);
                    gyRow[col] = static_cast<float>(gyRow[col] + cgy);
                } else if (tRow[col] == 0.0f) {
                    tRow[col] = 1.0f;
                    fRow[col] = static_cast<float>(contrib);
                    gxRow[col] = static_cast<float>(cgx);
                    gyRow[col] = static_cast<float>(cgy);
                } else {
                    double wa, wb;
                    const double s = smoothMaxD(fRow[col], contrib, k, wa, wb);
                    const double ngx = wa * gxRow[col] + wb * cgx;
                    const double ngy = wa * gyRow[col] + wb * cgy;
                    fRow[col] = static_cast<float>(s);
                    gxRow[col] = static_cast<float>(ngx);
                    gyRow[col] = static_cast<float>(ngy);
                }
            }
        }
    }

    // Derived maps
    const double iso = cfg_.isoThreshold;
    const double aa = cfg_.edgeSoftness;
    const double domeTop = iso + cfg_.domeWidth;
    const double domeBase = iso - aa; // dome starts where alpha starts, so offset is 0 outside the mask
    // slope of dome height: use world units. Height profile h = smoothstep(domeBase, domeTop, f).
    // Normal of height surface z = h * heightScale. Choose heightScale so that a unit blob
    // has a pleasant slope: scale by support radius of... use domain-independent: slope = dh/dx * domeHeightWorld.
    const double domeHeightWorld = 0.5 * std::min(cfg_.worldWidth, cfg_.worldHeight) * 0.25;
    const double strength = cfg_.refractionStrength;
    const bool pixels = cfg_.offsetSpace == MetaballOffsetSpace::Pixels;
    double maxF = 0.0, maxOff = 0.0;
    int covered = 0;
    for (int row = 0; row < H; ++row) {
        for (int col = 0; col < W; ++col) {
            const size_t i = static_cast<size_t>(row) * W + col;
            const double f = field_[i];
            if (f > maxF) maxF = f;
            const double a = smoothstepD(iso - aa, iso + aa, f);
            alpha_[i] = static_cast<float>(a);
            if (a > 0.5) ++covered;

            const double dhdf = smoothstepDerivD(domeBase, domeTop, f);
            // world-space gradient of dome height
            double hx = dhdf * gx_[i] * domeHeightWorld * cfg_.normalStrength;
            double hy = dhdf * gy_[i] * domeHeightWorld * cfg_.normalStrength;
            if (!finiteD(hx)) hx = 0.0;
            if (!finiteD(hy)) hy = 0.0;
            // surface normal of z = h: (-dh/dx, -dh/dy, 1)
            double nnx = -hx, nny = -hy, nnz = 1.0;
            const double len = std::sqrt(nnx * nnx + nny * nny + 1.0);
            nnx /= len; nny /= len; nnz /= len;
            // image-space y: rows increase downward when topRowFirst
            if (cfg_.topRowFirst) nny = -nny;
            nx_[i] = static_cast<float>(nnx);
            ny_[i] = static_cast<float>(nny);
            nz_[i] = static_cast<float>(nnz);

            // Refraction offset: lens-like, proportional to dome slope, zero outside and
            // fading at the very rim is NOT desired; smoothstep derivative is zero at domeBase
            // so the offset starts at 0 exactly where the mask starts and returns to ~0 on the flat top.
            double oxw = 0.0, oyw = 0.0;
            if (a > 0.0 && dhdf > 0.0) {
                // inward direction = +grad h (towards higher field)
                const double sx = dhdf * gx_[i];
                const double sy = dhdf * gy_[i];
                // normalize slope magnitude softly: use direction * profile
                const double mag = std::sqrt(sx * sx + sy * sy);
                if (mag > 0.0 && finiteD(mag)) {
                    // profile in [0,1]: dhdf max is 1.5 / range
                    const double range = domeTop - domeBase;
                    double profile = dhdf * range / 1.5;
                    profile = clampD(profile, 0.0, 1.0);
                    // also fade with alpha so partially covered edge pixels stay smooth
                    profile *= a;
                    oxw = sx / mag * profile * strength;          // UV (fraction of width)
                    // keep offsets isotropic in world space: UV y scaled by aspect
                    oyw = sy / mag * profile * strength * (cfg_.worldWidth / cfg_.worldHeight);
                }
            }
            if (pixels) {
                oxw *= W;
                oyw *= H;
            }
            if (cfg_.topRowFirst) oyw = -oyw;
            if (!finiteD(oxw)) oxw = 0.0;
            if (!finiteD(oyw)) oyw = 0.0;
            ox_[i] = static_cast<float>(oxw);
            oy_[i] = static_cast<float>(oyw);
            const double ol = std::sqrt(oxw * oxw + oyw * oyw);
            if (ol > maxOff) maxOff = ol;
        }
    }
    stats_.cellsUpdated = visits;
    stats_.maxField = maxF;
    stats_.maxOffset = maxOff;
    stats_.coveredCells = covered;
}

bool MetaballField2D::packAlphaR8(uint8_t* dst, size_t dstSize) const {
    if (!dst || dstSize < alpha_.size()) return false;
    for (size_t i = 0; i < alpha_.size(); ++i) dst[i] = toByte(alpha_[i]);
    return true;
}

bool MetaballField2D::packNormalRGBA8(uint8_t* dst, size_t dstSize) const {
    if (!dst || dstSize < nx_.size() * 4) return false;
    for (size_t i = 0; i < nx_.size(); ++i) {
        dst[4 * i + 0] = toByte(nx_[i] * 0.5 + 0.5);
        dst[4 * i + 1] = toByte(ny_[i] * 0.5 + 0.5);
        dst[4 * i + 2] = toByte(nz_[i] * 0.5 + 0.5);
        dst[4 * i + 3] = toByte(alpha_[i]);
    }
    return true;
}

bool MetaballField2D::packOffsetRG8(uint8_t* dst, size_t dstSize) const {
    if (!dst || dstSize < ox_.size() * 2) return false;
    const double inv = 0.5 / cfg_.maxEncodedOffset;
    for (size_t i = 0; i < ox_.size(); ++i) {
        dst[2 * i + 0] = toByte(ox_[i] * inv + 0.5);
        dst[2 * i + 1] = toByte(oy_[i] * inv + 0.5);
    }
    return true;
}

bool MetaballField2D::packOffsetAlphaRGBA8(uint8_t* dst, size_t dstSize) const {
    if (!dst || dstSize < ox_.size() * 4) return false;
    const double inv = 0.5 / cfg_.maxEncodedOffset;
    for (size_t i = 0; i < ox_.size(); ++i) {
        dst[4 * i + 0] = toByte(ox_[i] * inv + 0.5);
        dst[4 * i + 1] = toByte(oy_[i] * inv + 0.5);
        dst[4 * i + 2] = 0;
        dst[4 * i + 3] = toByte(alpha_[i]);
    }
    return true;
}

double MetaballField2D::evaluateFieldGradient(double x, double y, double& dfdx, double& dfdy) const {
    dfdx = 0.0;
    dfdy = 0.0;
    if (!finiteD(x) || !finiteD(y)) return 0.0;
    const bool smooth = cfg_.fusion == MetaballFusionMode::SmoothUnion;
    double f = 0.0;
    bool touched = false;
    for (const MetaballBlob2D& b : blobs_) {
        const double R = b.radius * cfg_.supportScale;
        const double dx = x - b.x, dy = y - b.y;
        const double d2 = dx * dx + dy * dy;
        if (!(d2 < R * R)) continue;
        const double invR2 = 1.0 / (R * R);
        const double u = 1.0 - d2 * invR2;
        const double contrib = b.weight * u * u * u;
        const double gfac = b.weight * (-6.0 * u * u) * invR2;
        if (!smooth) {
            f += contrib;
            dfdx += gfac * dx;
            dfdy += gfac * dy;
        } else if (!touched) {
            touched = true;
            f = contrib;
            dfdx = gfac * dx;
            dfdy = gfac * dy;
        } else {
            double wa, wb;
            f = smoothMaxD(f, contrib, cfg_.smoothUnionK, wa, wb);
            dfdx = wa * dfdx + wb * gfac * dx;
            dfdy = wa * dfdy + wb * gfac * dy;
        }
    }
    return f;
}

double MetaballField2D::evaluateField(double x, double y) const {
    double a, b;
    return evaluateFieldGradient(x, y, a, b);
}

} // namespace mphys

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------
struct MphysMetaball2D {
    mphys::MetaballField2D field;
    std::vector<mphys::MetaballBlob2D> scratch;
};

extern "C" {

MphysMetaball2D* mphys_metaball2d_create(int grid_w, int grid_h,
                                        double origin_x, double origin_y,
                                        double world_w, double world_h) {
    try {
        mphys::Metaball2DConfig cfg;
        if (grid_w > 0) cfg.gridWidth = grid_w;
        if (grid_h > 0) cfg.gridHeight = grid_h;
        cfg.originX = origin_x;
        cfg.originY = origin_y;
        cfg.worldWidth = world_w;
        cfg.worldHeight = world_h;
        MphysMetaball2D* m = new MphysMetaball2D();
        m->field.configure(cfg);
        return m;
    } catch (...) {
        return nullptr;
    }
}

void mphys_metaball2d_destroy(MphysMetaball2D* m) { delete m; }

int mphys_metaball2d_set_params(MphysMetaball2D* m, double iso, double edge_softness,
                                double support_scale, double refraction_strength,
                                int fusion_mode, double smooth_union_k) {
    if (!m) return -1;
    try {
        mphys::Metaball2DConfig c = m->field.config();
        c.isoThreshold = iso;
        c.edgeSoftness = edge_softness;
        c.supportScale = support_scale;
        c.refractionStrength = refraction_strength;
        c.fusion = fusion_mode == 1 ? mphys::MetaballFusionMode::SmoothUnion : mphys::MetaballFusionMode::Additive;
        c.smoothUnionK = smooth_union_k;
        m->field.configure(c);
        return 0;
    } catch (...) {
        return -1;
    }
}

void mphys_metaball2d_reserve(MphysMetaball2D* m, int max_blobs) {
    if (!m) return;
    try {
        m->field.reserve(max_blobs);
        if (max_blobs > 0) m->scratch.reserve(static_cast<size_t>(max_blobs));
    } catch (...) {
    }
}

int mphys_metaball2d_set_blobs(MphysMetaball2D* m, const double* blobs_xyrw, int count) {
    if (!m) return -1;
    if (count > 0 && !blobs_xyrw) return -1;
    try {
        m->scratch.clear();
        for (int i = 0; i < count; ++i) {
            mphys::MetaballBlob2D b;
            b.x = blobs_xyrw[4 * i + 0];
            b.y = blobs_xyrw[4 * i + 1];
            b.radius = blobs_xyrw[4 * i + 2];
            b.weight = blobs_xyrw[4 * i + 3];
            m->scratch.push_back(b);
        }
        return m->field.setBlobs(m->scratch.data(), static_cast<int>(m->scratch.size()));
    } catch (...) {
        return -1;
    }
}

int mphys_metaball2d_update(MphysMetaball2D* m) {
    if (!m) return -1;
    m->field.update();
    return 0;
}

int mphys_metaball2d_width(const MphysMetaball2D* m) { return m ? m->field.width() : 0; }
int mphys_metaball2d_height(const MphysMetaball2D* m) { return m ? m->field.height() : 0; }

int mphys_metaball2d_pack_alpha_r8(const MphysMetaball2D* m, uint8_t* dst, int dst_size) {
    if (!m || dst_size < 0) return -1;
    return m->field.packAlphaR8(dst, static_cast<size_t>(dst_size)) ? 0 : -1;
}
int mphys_metaball2d_pack_normal_rgba8(const MphysMetaball2D* m, uint8_t* dst, int dst_size) {
    if (!m || dst_size < 0) return -1;
    return m->field.packNormalRGBA8(dst, static_cast<size_t>(dst_size)) ? 0 : -1;
}
int mphys_metaball2d_pack_offset_rgba8(const MphysMetaball2D* m, uint8_t* dst, int dst_size) {
    if (!m || dst_size < 0) return -1;
    return m->field.packOffsetAlphaRGBA8(dst, static_cast<size_t>(dst_size)) ? 0 : -1;
}
const float* mphys_metaball2d_field(const MphysMetaball2D* m) { return m ? m->field.field().data() : nullptr; }
const float* mphys_metaball2d_alpha(const MphysMetaball2D* m) { return m ? m->field.alpha().data() : nullptr; }

} // extern "C"
