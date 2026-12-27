#include "mphys/cloth3d.hpp"
#include "mphys/math.hpp"

#include <cmath>
#include <limits>
#include <queue>
#include <utility>

// P1 cloth upgrade inspired by physika's deformable solver (algorithm ideas only):
//   * tensionOnly XPBD distance constraints (skip / clamp on the compressive side),
//   * node-level long-range attachments to the nearest (and optionally farthest) pin,
//   * air entrainment (relative wind uses wind - entrainment * v) and implicit linear /
//     quadratic aerodynamic drag relative to the ambient wind.
// Everything here is opt-in. When the features are disabled none of these functions run,
// and the legacy / B2 extended paths are bit-identical.

namespace mphys {

namespace {

struct W3 {
    float x = 0, y = 0, z = 0;
};
inline float dot3(W3 a, W3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float len3(W3 a) { return std::sqrt(dot3(a, a)); }

inline float finiteOr(float v, float fallback) { return std::isfinite(v) ? v : fallback; }

} // namespace

// ---------------------------------------------------------------------------
// Feature toggles
// ---------------------------------------------------------------------------
void Cloth3DSim::setTensionOnly(bool on, bool includeBend) {
    tensionOnly_ = on;
    tensionOnlyBend_ = on && includeBend;
    if (on) extended_ = true;
}

void Cloth3DSim::enableNodeLRA(const ClothNodeLRAParams& params) {
    nodeLRA_ = params;
    if (!params.enabled) {
        disableNodeLRA();
        return;
    }
    extended_ = true;
    nodeLRA_.slack = std::max(0.0f, finiteOr(nodeLRA_.slack, 0.0f));
    nodeLRA_.compliance = std::max(0.0f, finiteOr(nodeLRA_.compliance, 0.0f));
    rebuildNodeLRA();
}

void Cloth3DSim::disableNodeLRA() {
    nodeLRA_.enabled = false;
    tethers_.clear();
}

void Cloth3DSim::setAirCoupling(const ClothAirCoupling& air) {
    air_ = air;
    air_.entrainment = std::max(0.0f, finiteOr(air_.entrainment, 1.0f));
    air_.couplingRate = std::max(0.0f, finiteOr(air_.couplingRate, 0.0f));
    air_.linearDrag = std::max(0.0f, finiteOr(air_.linearDrag, 0.0f));
    air_.quadraticDrag = std::max(0.0f, finiteOr(air_.quadraticDrag, 0.0f));
    air_.maxAeroDeltaVRatio = std::max(0.0f, finiteOr(air_.maxAeroDeltaVRatio, 1.0f));
    air_.ambientX = finiteOr(air_.ambientX, 0.0f);
    air_.ambientY = finiteOr(air_.ambientY, 0.0f);
    air_.ambientZ = finiteOr(air_.ambientZ, 0.0f);
    // A coupling with zero rates and the default entrainment of 1 is a no-op:
    // keep the legacy step path so trajectories stay bit-identical.
    const bool noop = air_.couplingRate == 0.0f && air_.linearDrag == 0.0f &&
                      air_.quadraticDrag == 0.0f && air_.entrainment == 1.0f;
    airOn_ = !noop;
    if (!noop) extended_ = true;
    const size_t n = static_cast<size_t>(p_.count);
    velBeforeX_.resize(n);
    velBeforeY_.resize(n);
    velBeforeZ_.resize(n);
}

void Cloth3DSim::clearAirCoupling() { airOn_ = false; }

int Cloth3DSim::nodeLRAAnchor(int v) const {
    for (const auto& t : tethers_) if (t.particle == v) return t.anchor;
    return -1;
}

float Cloth3DSim::nodeLRASpan(int v) const {
    for (const auto& t : tethers_) if (t.particle == v) return t.span;
    return 0.0f;
}

// ---------------------------------------------------------------------------
// tensionOnly distance solve (scalar; graph-coloured batches stay independent)
// ---------------------------------------------------------------------------
void Cloth3DSim::solveDistanceTension(DistBatchSoA& b, float invH2) {
    for (int k = 0; k < b.count; ++k) {
        const size_t kk = static_cast<size_t>(k);
        const int i = b.idxI[kk];
        const int j = b.idxJ[kk];
        const float w1 = p_.invM[i];
        const float w2 = p_.invM[j];
        const float wSum = w1 + w2;
        if (wSum <= 0.0f) continue;

        const float dx = p_.px[i] - p_.px[j];
        const float dy = p_.py[i] - p_.py[j];
        const float dz = p_.pz[i] - p_.pz[j];
        const float lenSq = dx * dx + dy * dy + dz * dz;
        if (lenSq < 1e-12f) continue;

        // Compressed edge with no tensile multiplier left from this substep: inactive, skip the sqrt.
        if (b.lambda[kk] == 0.0f && lenSq <= b.restLen[kk] * b.restLen[kk]) continue;

        const float invLen = 1.0f / std::sqrt(lenSq);
        const float len = lenSq * invLen;
        const float C = len - b.restLen[kk];
        const float alphaTilde = b.compliance[kk] * invH2;
        float dLam = (-C - alphaTilde * b.lambda[kk]) / (wSum + alphaTilde);
        float newLam = b.lambda[kk] + dLam;
        // Tensile multipliers are negative (they pull the endpoints together). Clamp to <= 0 so a
        // compressed edge can at most undo tension accumulated earlier in this substep.
        if (newLam > 0.0f) newLam = 0.0f;
        dLam = newLam - b.lambda[kk];
        if (dLam == 0.0f) continue;
        b.lambda[kk] = newLam;

        const float s = dLam * invLen;
        const float cx = dx * s;
        const float cy = dy * s;
        const float cz = dz * s;
        p_.px[i] += cx * w1;
        p_.py[i] += cy * w1;
        p_.pz[i] += cz * w1;
        p_.px[j] -= cx * w2;
        p_.py[j] -= cy * w2;
        p_.pz[j] -= cz * w2;
    }
}

// ---------------------------------------------------------------------------
// Node-level LRA
// ---------------------------------------------------------------------------
void Cloth3DSim::rebuildNodeLRA() {
    tethers_.clear();
    if (!nodeLRA_.enabled) return;
    const int n = p_.count;
    if (n <= 0) return;
    const size_t ns = static_cast<size_t>(n);
    restX_.assign(p_.px.begin(), p_.px.begin() + n);
    restY_.assign(p_.py.begin(), p_.py.begin() + n);
    restZ_.assign(p_.pz.begin(), p_.pz.begin() + n);

    auto pinned = [&](int v) { return isPinned(v); };
    auto restDist = [&](int a, int b) {
        const size_t ka = static_cast<size_t>(a), kb = static_cast<size_t>(b);
        const float dx = restX_[ka] - restX_[kb];
        const float dy = restY_[ka] - restY_[kb];
        const float dz = restZ_[ka] - restZ_[kb];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    // Structural adjacency of the regular grid (horizontal + vertical edges; shear diagonals and
    // bend edges are not material yarn paths).
    std::vector<int> adjOff(ns + 1, 0), adj;
    adj.reserve(ns * 4);
    for (int v = 0; v < n; ++v) {
        const int r = v / cfg_.cols, c = v % cfg_.cols;
        if (c > 0) adj.push_back(v - 1);
        if (c + 1 < cfg_.cols) adj.push_back(v + 1);
        if (r > 0) adj.push_back(v - cfg_.cols);
        if (r + 1 < cfg_.rows) adj.push_back(v + cfg_.cols);
        adjOff[static_cast<size_t>(v) + 1] = static_cast<int>(adj.size());
    }

    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> nearD(ns, inf), farD(ns, -1.0f);
    std::vector<int> nearPin(ns, -1), farPin(ns, -1);
    std::vector<int> pins;
    for (int v = 0; v < n; ++v) if (pinned(v)) pins.push_back(v);
    if (pins.empty()) return;

    if (nodeLRA_.geodesic) {
        // Multi-source Dijkstra from all pins: nearest pin and geodesic span.
        using QN = std::pair<float, int>;
        std::priority_queue<QN, std::vector<QN>, std::greater<QN>> pq;
        for (int pIdx : pins) {
            nearD[static_cast<size_t>(pIdx)] = 0.0f;
            nearPin[static_cast<size_t>(pIdx)] = pIdx;
            pq.emplace(0.0f, pIdx);
        }
        while (!pq.empty()) {
            const auto [d, v] = pq.top();
            pq.pop();
            if (d != nearD[static_cast<size_t>(v)]) continue;
            for (int e = adjOff[static_cast<size_t>(v)]; e < adjOff[static_cast<size_t>(v) + 1]; ++e) {
                const int u = adj[static_cast<size_t>(e)];
                if (pinned(u)) continue; // paths do not pass through other pins
                const float nd = d + restDist(v, u);
                if (nd < nearD[static_cast<size_t>(u)]) {
                    nearD[static_cast<size_t>(u)] = nd;
                    nearPin[static_cast<size_t>(u)] = nearPin[static_cast<size_t>(v)];
                    pq.emplace(nd, u);
                }
            }
        }
        if (nodeLRA_.attachFarthestPin) {
            // One Dijkstra per pin to find the farthest reachable pin of every particle.
            for (int pIdx : pins) {
                std::vector<float> dist(ns, inf);
                dist[static_cast<size_t>(pIdx)] = 0.0f;
                pq.emplace(0.0f, pIdx);
                while (!pq.empty()) {
                    const auto [d, v] = pq.top();
                    pq.pop();
                    if (d != dist[static_cast<size_t>(v)]) continue;
                    for (int e = adjOff[static_cast<size_t>(v)]; e < adjOff[static_cast<size_t>(v) + 1]; ++e) {
                        const int u = adj[static_cast<size_t>(e)];
                        if (pinned(u)) continue;
                        const float nd = d + restDist(v, u);
                        if (nd < dist[static_cast<size_t>(u)]) {
                            dist[static_cast<size_t>(u)] = nd;
                            pq.emplace(nd, u);
                        }
                    }
                }
                for (int v = 0; v < n; ++v) {
                    const size_t k = static_cast<size_t>(v);
                    if (pinned(v) || !std::isfinite(dist[k])) continue;
                    if (dist[k] > farD[k]) { farD[k] = dist[k]; farPin[k] = pIdx; }
                }
            }
        }
    } else {
        for (int v = 0; v < n; ++v) {
            if (pinned(v)) continue;
            const size_t k = static_cast<size_t>(v);
            for (int pIdx : pins) {
                const float d = restDist(v, pIdx);
                if (d < nearD[k]) { nearD[k] = d; nearPin[k] = pIdx; }
                if (d > farD[k]) { farD[k] = d; farPin[k] = pIdx; }
            }
        }
    }

    const float spacing = std::max(cfg_.spacing, 1e-6f);
    for (int v = 0; v < n; ++v) {
        const size_t k = static_cast<size_t>(v);
        if (pinned(v) || nearPin[k] < 0 || !(nearD[k] > 0.0f) || !std::isfinite(nearD[k])) continue;
        Tether t;
        t.particle = v;
        t.anchor = nearPin[k];
        t.span = nearD[k];
        t.pathScale = std::max(1.0f, nearD[k] / spacing);
        if (nodeLRA_.attachFarthestPin && farPin[k] >= 0 && farPin[k] != nearPin[k] && farD[k] > 0.0f) {
            t.farAnchor = farPin[k];
            t.farSpan = farD[k];
        }
        tethers_.push_back(t);
    }
}

void Cloth3DSim::solveNodeLRA(float invH2) {
    const float slack = 1.0f + nodeLRA_.slack;
    const float compliance = nodeLRA_.compliance;
    const float spacing = std::max(cfg_.spacing, 1e-6f);
    const float* __restrict px = p_.px.data();
    const float* __restrict py = p_.py.data();
    const float* __restrict pz = p_.pz.data();
    float* __restrict wx = p_.px.data();
    float* __restrict wy = p_.py.data();
    float* __restrict wz = p_.pz.data();
    const float* __restrict invM = p_.invM.data();
    auto solveOne = [&](int v, int anchor, float maxD, float pathScale) {
        const size_t kv = static_cast<size_t>(v), ka = static_cast<size_t>(anchor);
        const float w = invM[kv];
        if (w <= 0.0f) return;
        const float dx = px[kv] - px[ka];
        const float dy = py[kv] - py[ka];
        const float dz = pz[kv] - pz[ka];
        const float dSq = dx * dx + dy * dy + dz * dz;
        if (!(dSq > maxD * maxD) || dSq < 1e-12f) return;
        const float l = std::sqrt(dSq);
        float frac = 1.0f;
        if (compliance > 0.0f) {
            // XPBD: alphaTilde = compliance / h^2, denominator w + alphaTilde (anchor is pinned).
            frac = w / (w + compliance * pathScale * invH2);
        }
        const float scale = ((l - maxD) / l) * frac;
        wx[kv] -= dx * scale;
        wy[kv] -= dy * scale;
        wz[kv] -= dz * scale;
    };
    for (const auto& t : tethers_) {
        solveOne(t.particle, t.anchor, t.span * slack, t.pathScale);
        if (t.farAnchor >= 0) solveOne(t.particle, t.farAnchor, t.farSpan * slack, std::max(1.0f, t.farSpan / spacing));
    }
}

// ---------------------------------------------------------------------------
// Air entrainment & drag
// ---------------------------------------------------------------------------
void Cloth3DSim::sampleAmbientWind(float x, float y, float z, float t, float& wx, float& wy, float& wz) const {
    if (windField_) {
        wx = wy = wz = 0.0f;
        windField_(x, y, z, t, wx, wy, wz);
        wx = finiteOr(wx, 0.0f);
        wy = finiteOr(wy, 0.0f);
        wz = finiteOr(wz, 0.0f);
    } else {
        wx = air_.ambientX;
        wy = air_.ambientY;
        wz = air_.ambientZ;
    }
}

// Caps the explicit aerodynamic velocity change of this substep so the cloth cannot be
// accelerated past the local flow (physika bounds the explicit impulse the same way).
void Cloth3DSim::limitAeroDeltaV(float h, float tMid) {
    if (air_.maxAeroDeltaVRatio <= 0.0f) return;
    for (int i = 0; i < p_.count; ++i) {
        const size_t k = static_cast<size_t>(i);
        if (p_.invM[k] <= 0.0f) continue;
        W3 dv{aeroAx_[k] * h, aeroAy_[k] * h, aeroAz_[k] * h};
        float wx, wy, wz;
        sampleAmbientWind(p_.px[k], p_.py[k], p_.pz[k], tMid, wx, wy, wz);
        const W3 rel{wx - air_.entrainment * velBeforeX_[k], wy - air_.entrainment * velBeforeY_[k],
                     wz - air_.entrainment * velBeforeZ_[k]};
        const float cap = air_.maxAeroDeltaVRatio * len3(rel);
        const float m = len3(dv);
        if (!std::isfinite(m)) {
            aeroAx_[k] = aeroAy_[k] = aeroAz_[k] = 0.0f;
            continue;
        }
        if (m > cap) {
            const float s = (m > 0.0f) ? cap / m : 0.0f;
            aeroAx_[k] *= s;
            aeroAy_[k] *= s;
            aeroAz_[k] *= s;
        }
    }
}

void Cloth3DSim::applyAirCoupling(float h, float tMid) {
    const bool couple = air_.couplingRate > 0.0f;
    const bool drag = air_.linearDrag > 0.0f || air_.quadraticDrag > 0.0f;
    if (!couple && !drag) return;
    const float a = air_.couplingRate * h;
    const float invA = 1.0f / (1.0f + a);
    const bool field = static_cast<bool>(windField_);
    for (int i = 0; i < p_.count; ++i) {
        const size_t k = static_cast<size_t>(i);
        if (p_.invM[k] <= 0.0f) continue;
        // Velocity produced by prediction (includes aero, gravity, damping).
        float vx = p_.vx[k], vy = p_.vy[k], vz = p_.vz[k];
        float wx, wy, wz;
        if (field) sampleAmbientWind(p_.px[k], p_.py[k], p_.pz[k], tMid, wx, wy, wz);
        else { wx = air_.ambientX; wy = air_.ambientY; wz = air_.ambientZ; }

        // Entrainment: implicit relaxation toward the ambient wind, v <- (v + a*wind) / (1 + a).
        if (couple) {
            vx = (vx + a * wx) * invA;
            vy = (vy + a * wy) * invA;
            vz = (vz + a * wz) * invA;
        }
        // Implicit linear + quadratic drag relative to the ambient wind.
        if (drag) {
            const float rx = vx - wx, ry = vy - wy, rz = vz - wz;
            const float rl = air_.quadraticDrag > 0.0f ? std::sqrt(rx * rx + ry * ry + rz * rz) : 0.0f;
            const float inv = 1.0f / (1.0f + h * (air_.linearDrag + air_.quadraticDrag * rl));
            vx = wx + rx * inv;
            vy = wy + ry * inv;
            vz = wz + rz * inv;
        }
        if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) continue;
        p_.vx[k] = vx;
        p_.vy[k] = vy;
        p_.vz[k] = vz;
        p_.px[k] = p_.prevX[k] + vx * h;
        p_.py[k] = p_.prevY[k] + vy * h;
        p_.pz[k] = p_.prevZ[k] + vz * h;
    }
}

} // namespace mphys
