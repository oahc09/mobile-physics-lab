// 2D unified multi-material PB-MPM solver. See include/mphys/pbmpm2d.hpp for the
// EA SEED BSD-3-Clause attribution and the algorithm outline.

#include "mphys/pbmpm2d.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {
namespace {

struct M2 {
    float a, b, c, d; // rows: [a b; c d]
};

inline M2 mul(const M2& x, const M2& y) {
    return {x.a * y.a + x.b * y.c, x.a * y.b + x.b * y.d, x.c * y.a + x.d * y.c, x.c * y.b + x.d * y.d};
}
inline float det(const M2& m) { return m.a * m.d - m.b * m.c; }
inline float tr(const M2& m) { return m.a + m.d; }
inline M2 transpose(const M2& m) { return {m.a, m.c, m.b, m.d}; }
inline M2 diag(float x, float y) { return {x, 0.0f, 0.0f, y}; }
inline M2 ident() { return {1.0f, 0.0f, 0.0f, 1.0f}; }
inline M2 scale(const M2& m, float s) { return {m.a * s, m.b * s, m.c * s, m.d * s}; }
inline M2 add(const M2& x, const M2& y) { return {x.a + y.a, x.b + y.b, x.c + y.c, x.d + y.d}; }
inline M2 inverse(const M2& m) {
    const float id = 1.0f / det(m);
    return {m.d * id, -m.b * id, -m.c * id, m.a * id};
}
inline M2 rot(float t) {
    const float ct = std::cos(t), st = std::sin(t);
    return {ct, -st, st, ct};
}

struct Svd2 { M2 U; float sx, sy; M2 Vt; };

// Pedro Gimeno's robust 2x2 SVD (as used by the EA reference). Singular values are
// returned non-negative; a reflection (det < 0) is carried by V.
Svd2 svd2(const M2& m) {
    const float E = (m.a + m.d) * 0.5f;
    const float F = (m.a - m.d) * 0.5f;
    const float G = (m.b + m.c) * 0.5f;
    const float H = (m.c - m.b) * 0.5f;
    const float Q = std::sqrt(E * E + H * H);
    const float R = std::sqrt(F * F + G * G);
    const float a1 = std::atan2(G, F);
    const float a2 = std::atan2(H, E);
    const float theta = (a2 - a1) * 0.5f;
    const float phi = (a2 + a1) * 0.5f;
    Svd2 r;
    r.sx = Q + R;
    r.sy = Q - R;
    r.U = rot(phi);
    r.Vt = rot(theta);
    return r;
}

struct Weights {
    float wx[3], wy[3];
    int cx, cy;
};

inline void quadWeights(float p, float* w, int& c) {
    const float fl = std::floor(p);
    const float o = (p - fl) - 0.5f;
    const float l = 0.5f - o, r = 0.5f + o;
    w[0] = 0.5f * l * l;
    w[1] = 0.75f - o * o;
    w[2] = 0.5f * r * r;
    c = static_cast<int>(fl) - 1;
}

inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

} // namespace

bool PbMpm2D::initialize(const PbMpm2DParams& params) {
    params_ = params;
    if (params_.gridX < 8) params_.gridX = 8;
    if (params_.gridY < 8) params_.gridY = 8;
    if (params_.maxParticles < 1) params_.maxParticles = 1;
    if (params_.maxColliders < 0) params_.maxColliders = 0;
    if (params_.iterations < 1) params_.iterations = 1;
    if (params_.substeps < 1) params_.substeps = 1;
    nodesX_ = params_.gridX + 1;
    nodesY_ = params_.gridY + 1;
    const std::size_t mp = static_cast<std::size_t>(params_.maxParticles);
    px_.assign(mp, 0.0f); py_.assign(mp, 0.0f); dx_.assign(mp, 0.0f); dy_.assign(mp, 0.0f);
    f00_.assign(mp, 1.0f); f01_.assign(mp, 0.0f); f10_.assign(mp, 0.0f); f11_.assign(mp, 1.0f);
    d00_.assign(mp, 0.0f); d01_.assign(mp, 0.0f); d10_.assign(mp, 0.0f); d11_.assign(mp, 0.0f);
    density_.assign(mp, 1.0f); mass_.assign(mp, 1.0f); volume_.assign(mp, 0.25f); logJp_.assign(mp, 0.0f);
    mat_.assign(mp, PbMpmMaterial::Liquid);
    const std::size_t nodes = static_cast<std::size_t>(nodesX_) * static_cast<std::size_t>(nodesY_) * 4u;
    grid_[0].assign(nodes, 0.0f);
    grid_[1].assign(nodes, 0.0f);
    colliders_.clear();
    colliders_.reserve(static_cast<std::size_t>(params_.maxColliders));
    count_ = 0;
    current_ = 0;
    pointerTool_ = PbMpmPointerTool::None;
    gravityX_ = 0.0f;
    gravityY_ = -1.0f;
    return true;
}

void PbMpm2D::clear() {
    count_ = 0;
    std::fill(grid_[0].begin(), grid_[0].end(), 0.0f);
    std::fill(grid_[1].begin(), grid_[1].end(), 0.0f);
    current_ = 0;
}

int PbMpm2D::addParticle(float x, float y, PbMpmMaterial material, float mass, float volume) {
    if (count_ >= params_.maxParticles) return -1;
    const std::size_t i = static_cast<std::size_t>(count_);
    const float g = params_.guardianSize;
    px_[i] = clampf(x, g, static_cast<float>(params_.gridX) - g - 1.0f);
    py_[i] = clampf(y, g, static_cast<float>(params_.gridY) - g - 1.0f);
    dx_[i] = dy_[i] = 0.0f;
    f00_[i] = 1.0f; f01_[i] = 0.0f; f10_[i] = 0.0f; f11_[i] = 1.0f;
    d00_[i] = d01_[i] = d10_[i] = d11_[i] = 0.0f;
    density_[i] = 1.0f;
    mass_[i] = mass;
    const float ppc = params_.particlesPerCellAxis > 0.0f ? params_.particlesPerCellAxis : 2.0f;
    volume_[i] = volume > 0.0f ? volume : 1.0f / (ppc * ppc);
    logJp_[i] = 0.0f;
    mat_[i] = material;
    return count_++;
}

int PbMpm2D::addBlock(float x0, float y0, float x1, float y1, PbMpmMaterial material, float spacing) {
    if (spacing <= 0.0f) spacing = 0.5f;
    int added = 0;
    const float vol = spacing * spacing;
    for (float y = y0 + 0.5f * spacing; y < y1; y += spacing) {
        for (float x = x0 + 0.5f * spacing; x < x1; x += spacing) {
            if (addParticle(x, y, material, 1.0f, vol) < 0) return added;
            ++added;
        }
    }
    return added;
}

int PbMpm2D::addCollider(const PbMpmCollider2D& c) {
    if (static_cast<int>(colliders_.size()) >= params_.maxColliders) return -1;
    colliders_.push_back(c);
    return static_cast<int>(colliders_.size()) - 1;
}

void PbMpm2D::clearColliders() { colliders_.clear(); }

void PbMpm2D::setPointerTool(PbMpmPointerTool tool, float x, float y, float vx, float vy, float radius, float strength) {
    pointerTool_ = tool;
    ptrX_ = x; ptrY_ = y; ptrVX_ = vx; ptrVY_ = vy; ptrRadius_ = radius; ptrStrength_ = strength;
}

bool PbMpm2D::queryCollider(const PbMpmCollider2D& c, float x, float y, float& nx, float& ny, float& pen,
                            float& qx, float& qy) const {
    if (c.shape == PbMpmShape::Circle || c.shape == PbMpmShape::Capsule) {
        float ox, oy;
        if (c.shape == PbMpmShape::Circle) {
            ox = c.cx - x;
            oy = c.cy - y;
        } else {
            const float ex = c.bx - c.ax, ey = c.by - c.ay;
            const float len2 = ex * ex + ey * ey;
            float t = len2 > 1e-12f ? ((x - c.ax) * ex + (y - c.ay) * ey) / len2 : 0.0f;
            t = clampf(t, 0.0f, 1.0f);
            ox = c.ax + t * ex - x;
            oy = c.ay + t * ey - y;
        }
        const float len = std::sqrt(ox * ox + oy * oy);
        if (len > c.radius) return false;
        if (len > 1e-8f) { nx = ox / len; ny = oy / len; }
        else { nx = 0.0f; ny = 1.0f; }
        pen = c.radius - len;
        // Outward direction from the centre is -normal (normal points to the centre).
        qx = x + ox - nx * c.radius;
        qy = y + oy - ny * c.radius;
        return true;
    }
    // Box
    const float ct = std::cos(c.rotation), st = std::sin(c.rotation);
    const float ox = x - c.cx, oy = y - c.cy;
    const float rx = ct * ox + st * oy;
    const float ry = -st * ox + ct * oy;
    const float penx = c.hx - std::fabs(rx);
    const float peny = c.hy - std::fabs(ry);
    if (penx <= 0.0f || peny <= 0.0f) return false;
    const float sx = rx < 0.0f ? -1.0f : 1.0f;
    const float sy = ry < 0.0f ? -1.0f : 1.0f;
    float lnx = 0.0f, lny = 0.0f, lqx, lqy;
    if (peny < penx) {
        lny = sy; pen = peny;
        lqx = clampf(rx, -c.hx, c.hx); lqy = sy * c.hy;
    } else {
        lnx = sx; pen = penx;
        lqx = sx * c.hx; lqy = clampf(ry, -c.hy, c.hy);
    }
    // outward normal in world space; EA stores the inward normal (-outward)
    const float outx = ct * lnx - st * lny;
    const float outy = st * lnx + ct * lny;
    nx = -outx;
    ny = -outy;
    qx = c.cx + ct * lqx - st * lqy;
    qy = c.cy + st * lqx + ct * lqy;
    return true;
}

void PbMpm2D::collideGridNode(float gx, float gy, float& ddx, float& ddy) const {
    for (const PbMpmCollider2D& s : colliders_) {
        const float dpx = gx + ddx, dpy = gy + ddy;
        float nx, ny, pen, qx, qy;
        if (!queryCollider(s, dpx, dpy, nx, ny, pen, qx, qy)) continue;
        const float gap = std::min(0.0f, nx * (qx - gx) + ny * (qy - gy));
        const float penetration = nx * ddx + ny * ddy - gap;
        const float radial = std::max(penetration, 0.0f);
        ddx -= radial * nx;
        ddy -= radial * ny;
    }
}

void PbMpm2D::gridUpdate(int src) {
    std::vector<float>& g = grid_[src];
    const float guard = params_.guardianSize + 1.0f;
    const float minX = guard, minY = guard;
    const float maxX = static_cast<float>(params_.gridX) - guard - 1.0f;
    const float maxY = static_cast<float>(params_.gridY) - guard - 1.0f;
    for (int j = 0; j < nodesY_; ++j) {
        for (int i = 0; i < nodesX_; ++i) {
            const std::size_t k = (static_cast<std::size_t>(j) * static_cast<std::size_t>(nodesX_) + static_cast<std::size_t>(i)) * 4u;
            float w = g[k + 2];
            float ddx, ddy;
            if (w < 1e-5f) {
                ddx = 0.0f;
                ddy = 0.0f;
            } else {
                ddx = g[k] / w;
                ddy = g[k + 1] / w;
            }
            if (!colliders_.empty()) collideGridNode(static_cast<float>(i), static_cast<float>(j), ddx, ddy);
            const float pxp = static_cast<float>(i) + ddx;
            const float pyp = static_cast<float>(j) + ddy;
            const float cx = clampf(pxp, minX, maxX);
            const float cy = clampf(pyp, minY, maxY);
            if (cx != pxp) {
                ddx = 0.0f;
                ddy = ddy + (0.0f - ddy) * params_.borderFriction;
            }
            if (cy != pyp) {
                ddy = 0.0f;
                ddx = ddx + (0.0f - ddx) * params_.borderFriction;
            }
            g[k] = ddx;
            g[k + 1] = ddy;
        }
    }
}

void PbMpm2D::particlePass(int iter, int iters, int src, int dst, float dt) {
    const std::vector<float>& gs = grid_[src];
    std::vector<float>& gd = grid_[dst];
    const std::size_t nx = static_cast<std::size_t>(nodesX_);
    const bool last = iter == iters - 1;
    const float gx = static_cast<float>(params_.gridX);
    const float gy = static_cast<float>(params_.gridY);
    const float sinPhi = std::sin(params_.frictionAngleDeg / 180.0f * 3.14159265358979f);
    const float dpAlpha = std::sqrt(2.0f / 3.0f) * 2.0f * sinPhi / (3.0f - sinPhi);
    const float yieldSurface = std::exp(1.0f - params_.plasticity);
    const float guard = params_.guardianSize;

    for (int pi = 0; pi < count_; ++pi) {
        const std::size_t p = static_cast<std::size_t>(pi);
        float x = px_[p], y = py_[p];
        // Stencil origin: P2G always uses the position the weights were built from,
        // even on the last iteration where the particle is advected before scattering.
        const float x0 = x, y0 = y;
        Weights w;
        quadWeights(x, w.wx, w.cx);
        quadWeights(y, w.wy, w.cy);
        // Keep the 3x3 stencil inside the node array even for unusual guardian settings.
        w.cx = std::max(0, std::min(w.cx, nodesX_ - 3));
        w.cy = std::max(0, std::min(w.cy, nodesY_ - 3));

        M2 D{d00_[p], d01_[p], d10_[p], d11_[p]};
        float dispX = dx_[p], dispY = dy_[p];
        M2 F{f00_[p], f01_[p], f10_[p], f11_[p]};
        float rho = density_[p];
        float logJp = logJp_[p];
        const PbMpmMaterial material = mat_[p];

        if (iter != 0) {
            M2 B{0, 0, 0, 0};
            float ddx = 0.0f, ddy = 0.0f, vol = 0.0f;
            for (int j = 0; j < 3; ++j) {
                for (int i = 0; i < 3; ++i) {
                    const float wt = w.wx[i] * w.wy[j];
                    const std::size_t k = (static_cast<std::size_t>(w.cy + j) * nx + static_cast<std::size_t>(w.cx + i)) * 4u;
                    const float ux = wt * gs[k];
                    const float uy = wt * gs[k + 1];
                    const float ox = static_cast<float>(w.cx + i) - x + 0.5f;
                    const float oy = static_cast<float>(w.cy + j) - y + 0.5f;
                    B.a += ux * ox; B.b += ux * oy;
                    B.c += uy * ox; B.d += uy * oy;
                    ddx += ux;
                    ddy += uy;
                    if (params_.useGridVolumeForLiquid) vol += wt * gs[k + 3];
                }
            }
            if (params_.useGridVolumeForLiquid && material == PbMpmMaterial::Liquid && vol > 1e-8f) {
                const float gv = 1.0f / vol;
                if (gv < 1.0f) rho = rho + (gv - rho) * 0.1f;
            }
            D = scale(B, 4.0f);
            dispX = ddx;
            dispY = ddy;

            if (last) {
                if (material == PbMpmMaterial::Liquid) {
                    rho *= (tr(D) + 1.0f);
                    rho = std::max(rho, 0.05f);
                } else {
                    F = mul(add(ident(), D), F);
                    Svd2 s = svd2(F);
                    s.sx = clampf(s.sx, 0.1f, 10000.0f);
                    s.sy = clampf(s.sy, 0.1f, 10000.0f);
                    if (material == PbMpmMaterial::Sand) {
                        const float beta = 0.5f;
                        const float ex = std::log(std::max(std::fabs(s.sx), 1e-6f));
                        const float ey = std::log(std::max(std::fabs(s.sy), 1e-6f));
                        const float trace = ex + ey + logJp;
                        const float hx = ex - trace * 0.5f;
                        const float hy = ey - trace * 0.5f;
                        const float frob = std::sqrt(hx * hx + hy * hy);
                        if (trace >= 0.0f) {
                            s.sx = 1.0f;
                            s.sy = 1.0f;
                            logJp = beta * trace;
                        } else {
                            logJp = 0.0f;
                            const float deltaGamma = frob + (params_.elasticityRatio + 1.0f) * trace * dpAlpha;
                            if (deltaGamma > 0.0f && frob > 1e-8f) {
                                const float qx = ex - deltaGamma / frob * (ex - trace * 0.5f);
                                const float qy = ey - deltaGamma / frob * (ey - trace * 0.5f);
                                s.sx = std::exp(qx);
                                s.sy = std::exp(qy);
                            }
                        }
                    } else if (material == PbMpmMaterial::Visco) {
                        const float J = s.sx * s.sy;
                        s.sx = clampf(s.sx, 1.0f / yieldSurface, yieldSurface);
                        s.sy = clampf(s.sy, 1.0f / yieldSurface, yieldSurface);
                        const float newJ = s.sx * s.sy;
                        const float rs = std::sqrt(J / std::max(newJ, 1e-12f));
                        s.sx *= rs;
                        s.sy *= rs;
                    }
                    F = mul(mul(s.U, diag(s.sx, s.sy)), s.Vt);
                }

                x += dispX;
                y += dispY;

                if (pointerTool_ != PbMpmPointerTool::None) {
                    const float ox = x - ptrX_, oy = y - ptrY_;
                    const float len = std::max(std::sqrt(ox * ox + oy * oy), 1e-4f);
                    if (len < ptrRadius_) {
                        if (pointerTool_ == PbMpmPointerTool::Push) {
                            dispX += ox / len * ptrStrength_;
                            dispY += oy / len * ptrStrength_;
                        } else if (pointerTool_ == PbMpmPointerTool::Grab) {
                            dispX = ptrVX_ * dt;
                            dispY = ptrVY_ * dt;
                        }
                    }
                }

                // Gravity vector (gravityX_, gravityY_), default (0, -1); EA applies the y term only.
                dispX += gx * params_.gravityStrength * dt * dt * gravityX_;
                dispY += gy * params_.gravityStrength * dt * dt * gravityY_;

                for (const PbMpmCollider2D& s : colliders_) {
                    float nx, ny, pen, qx, qy;
                    if (!queryCollider(s, x, y, nx, ny, pen, qx, qy)) continue;
                    dispX -= pen * nx;
                    dispY -= pen * ny;
                    // Extra particle-level projection so a particle never rests inside a solid.
                    x -= pen * nx;
                    y -= pen * ny;
                }

                x = clampf(x, guard, gx - guard - 1.0f);
                y = clampf(y, guard, gy - guard - 1.0f);
            }
        }

        // Constitutive projection (every iteration).
        if (material == PbMpmMaterial::Liquid) {
            const M2 dev = scale(add(D, transpose(D)), -1.0f);
            D = add(D, scale(dev, params_.liquidViscosity * 0.5f));
            const float alpha = 0.5f * (1.0f / rho - tr(D) - 1.0f);
            D = add(D, scale(ident(), params_.liquidRelaxation * alpha));
        } else if (material == PbMpmMaterial::Elastic || material == PbMpmMaterial::Visco) {
            const M2 Ft = mul(add(ident(), D), F);
            const Svd2 s = svd2(Ft);
            const float df = det(Ft);
            const float cdf = clampf(std::fabs(df), 0.1f, 1000.0f);
            const M2 Q = scale(Ft, 1.0f / ((df < 0.0f ? -1.0f : 1.0f) * std::sqrt(cdf)));
            const M2 R = mul(s.U, s.Vt);
            const float a = params_.elasticityRatio;
            const M2 tgt = add(scale(R, a), scale(Q, 1.0f - a));
            const M2 diff = add(add(mul(tgt, inverse(F)), scale(ident(), -1.0f)), scale(D, -1.0f));
            D = add(D, scale(diff, params_.elasticRelaxation));
        } else { // Sand
            const M2 Ft = mul(add(ident(), D), F);
            Svd2 s = svd2(Ft);
            if (logJp == 0.0f) {
                s.sx = clampf(s.sx, 1.0f, 1000.0f);
                s.sy = clampf(s.sy, 1.0f, 1000.0f);
            }
            const float df = det(Ft);
            const float cdf = clampf(std::fabs(df), 0.1f, 1.0f);
            const M2 Q = scale(Ft, 1.0f / ((df < 0.0f ? -1.0f : 1.0f) * std::sqrt(cdf)));
            const M2 S = mul(mul(s.U, diag(s.sx, s.sy)), s.Vt);
            const float a = params_.elasticityRatio;
            const M2 tgt = add(scale(S, a), scale(Q, 1.0f - a));
            const M2 diff = add(add(mul(tgt, inverse(F)), scale(ident(), -1.0f)), scale(D, -1.0f));
            D = add(D, scale(diff, params_.elasticRelaxation));
            const M2 dev = scale(add(D, transpose(D)), -1.0f);
            D = add(D, scale(dev, params_.liquidViscosity * 0.5f));
        }

        // P2G
        const float mass = mass_[p];
        const float pvol = volume_[p];
        for (int j = 0; j < 3; ++j) {
            for (int i = 0; i < 3; ++i) {
                const float wt = w.wx[i] * w.wy[j];
                const std::size_t k = (static_cast<std::size_t>(w.cy + j) * nx + static_cast<std::size_t>(w.cx + i)) * 4u;
                const float ox = static_cast<float>(w.cx + i) - x0 + 0.5f;
                const float oy = static_cast<float>(w.cy + j) - y0 + 0.5f;
                const float wm = wt * mass;
                gd[k] += wm * (dispX + D.a * ox + D.b * oy);
                gd[k + 1] += wm * (dispY + D.c * ox + D.d * oy);
                gd[k + 2] += wm;
                if (params_.useGridVolumeForLiquid) gd[k + 3] += pvol * wt;
            }
        }

        px_[p] = x; py_[p] = y;
        dx_[p] = dispX; dy_[p] = dispY;
        d00_[p] = D.a; d01_[p] = D.b; d10_[p] = D.c; d11_[p] = D.d;
        f00_[p] = F.a; f01_[p] = F.b; f10_[p] = F.c; f11_[p] = F.d;
        density_[p] = rho;
        logJp_[p] = logJp;
    }
}

void PbMpm2D::step(float dt) {
    if (count_ == 0 || dt <= 0.0f) return;
    const float sdt = dt / static_cast<float>(params_.substeps);
    for (int sub = 0; sub < params_.substeps; ++sub) {
        for (int iter = 0; iter < params_.iterations; ++iter) {
            const int src = current_;
            const int dst = 1 - current_;
            if (iter != 0) gridUpdate(src);
            std::fill(grid_[dst].begin(), grid_[dst].end(), 0.0f);
            particlePass(iter, params_.iterations, src, dst, sdt);
            current_ = dst;
        }
    }
}

float PbMpm2D::volumeRatio(int i) const {
    const std::size_t p = static_cast<std::size_t>(i);
    if (mat_[p] == PbMpmMaterial::Liquid) return density_[p];
    return f00_[p] * f11_[p] - f01_[p] * f10_[p];
}

void PbMpm2D::deformationGradient(int i, float out[4]) const {
    const std::size_t p = static_cast<std::size_t>(i);
    out[0] = f00_[p]; out[1] = f01_[p]; out[2] = f10_[p]; out[3] = f11_[p];
}

PbMpm2DStats PbMpm2D::stats(float dt) const {
    PbMpm2DStats s;
    s.particles = count_;
    double ke = 0.0;
    float maxSp = 0.0f;
    double sumRho = 0.0;
    int nLiq = 0;
    float minRho = 1e30f, maxRho = -1e30f;
    const float invDt = dt > 0.0f ? 1.0f / dt : 0.0f;
    for (int i = 0; i < count_; ++i) {
        const std::size_t p = static_cast<std::size_t>(i);
        const float vx = dx_[p] * invDt, vy = dy_[p] * invDt;
        if (!std::isfinite(px_[p]) || !std::isfinite(py_[p]) || !std::isfinite(vx) || !std::isfinite(vy) ||
            !std::isfinite(density_[p]) || !std::isfinite(f00_[p]) || !std::isfinite(f11_[p])) {
            ++s.finiteFailures;
            continue;
        }
        if (px_[p] < 0.0f || py_[p] < 0.0f || px_[p] > static_cast<float>(params_.gridX) ||
            py_[p] > static_cast<float>(params_.gridY))
            ++s.escaped;
        const float sp2 = vx * vx + vy * vy;
        ke += 0.5 * static_cast<double>(mass_[p]) * static_cast<double>(sp2);
        maxSp = std::max(maxSp, std::sqrt(sp2));
        if (mat_[p] == PbMpmMaterial::Liquid) {
            sumRho += density_[p];
            minRho = std::min(minRho, density_[p]);
            maxRho = std::max(maxRho, density_[p]);
            ++nLiq;
        }
    }
    s.kineticEnergy = static_cast<float>(ke);
    s.maxSpeed = maxSp;
    if (nLiq > 0) {
        s.meanLiquidDensity = static_cast<float>(sumRho / nLiq);
        s.minLiquidDensity = minRho;
        s.maxLiquidDensity = maxRho;
    }
    return s;
}

std::size_t PbMpm2D::reservedBytes() const {
    std::size_t b = 0;
    const std::vector<float>* vs[] = {&px_, &py_, &dx_, &dy_, &f00_, &f01_, &f10_, &f11_, &d00_, &d01_, &d10_, &d11_,
                                      &density_, &mass_, &volume_, &logJp_, &grid_[0], &grid_[1]};
    for (const auto* v : vs) b += v->capacity() * sizeof(float);
    b += mat_.capacity() * sizeof(PbMpmMaterial);
    b += colliders_.capacity() * sizeof(PbMpmCollider2D);
    return b;
}

} // namespace mphys
