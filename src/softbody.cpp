#include "mphys/softbody.hpp"

#include <algorithm>
#include <limits>
#include <cmath>
#include <map>
#include <utility>

namespace mphys {

// ============================================================================
// 5.2 Projective Dynamics
// ============================================================================
ProjectiveDynamicsSim::ProjectiveDynamicsSim(const std::vector<Vec3>& initPos,
                                             const std::vector<double>& invMass,
                                             const std::vector<PDSpring>& springs,
                                             double dt,
                                             double floorY)
    : n_(static_cast<int>(initPos.size())),
      dt_(std::max(dt, 1e-5)),
      floorY_(floorY),
      pos_(initPos),
      vel_(initPos.size(), Vec3{0.0, 0.0, 0.0}),
      invMass_(invMass),
      mass_(initPos.size(), 0.0),
      springs_(springs) {
    for (int i = 0; i < n_; ++i) {
        mass_[i] = (invMass_[i] > 0.0) ? (1.0 / invMass_[i]) : 1e6; // huge penalty mass for pinned
    }
    factorizeCholesky();
}

bool ProjectiveDynamicsSim::factorizeCholesky() {
    std::vector<double> A(static_cast<size_t>(n_) * n_, 0.0);
    const double invH2 = 1.0 / (dt_ * dt_);
    for (int i = 0; i < n_; ++i) {
        A[i * n_ + i] += mass_[i] * invH2;
    }
    for (const auto& sp : springs_) {
        A[sp.a * n_ + sp.a] += sp.weight;
        A[sp.b * n_ + sp.b] += sp.weight;
        A[sp.a * n_ + sp.b] -= sp.weight;
        A[sp.b * n_ + sp.a] -= sp.weight;
    }

    L_.assign(static_cast<size_t>(n_) * n_, 0.0);
    for (int i = 0; i < n_; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * n_ + j];
            for (int k = 0; k < j; ++k) {
                sum -= L_[i * n_ + k] * L_[j * n_ + k];
            }
            if (i == j) {
                if (sum <= 1e-14) sum = 1e-14;
                L_[i * n_ + j] = std::sqrt(sum);
            } else {
                L_[i * n_ + j] = sum / L_[j * n_ + j];
            }
        }
    }
    return true;
}

void ProjectiveDynamicsSim::solveCholesky(const std::vector<double>& rhs, std::vector<double>& x) const {
    std::vector<double> y(static_cast<size_t>(n_), 0.0);
    for (int i = 0; i < n_; ++i) {
        double sum = rhs[i];
        for (int k = 0; k < i; ++k) sum -= L_[i * n_ + k] * y[k];
        y[i] = sum / L_[i * n_ + i];
    }
    x.resize(static_cast<size_t>(n_));
    for (int i = n_ - 1; i >= 0; --i) {
        double sum = y[i];
        for (int k = i + 1; k < n_; ++k) sum -= L_[k * n_ + i] * x[k];
        x[i] = sum / L_[i * n_ + i];
    }
}

void ProjectiveDynamicsSim::step(int localGlobalIters, double gravityY) {
    const double invH2 = 1.0 / (dt_ * dt_);
    std::vector<Vec3> prevPos = pos_;
    std::vector<Vec3> s(static_cast<size_t>(n_));

    for (int i = 0; i < n_; ++i) {
        if (invMass_[i] > 0.0) {
            Vec3 g{0.0, gravityY, 0.0};
            s[i] = pos_[i] + vel_[i] * dt_ + g * (dt_ * dt_);
            pos_[i] = s[i];
        } else {
            s[i] = pos_[i];
        }
    }

    std::vector<double> rhsX(n_), rhsY(n_), rhsZ(n_);
    std::vector<double> solX(n_), solY(n_), solZ(n_);

    for (int iter = 0; iter < localGlobalIters; ++iter) {
        for (int i = 0; i < n_; ++i) {
            double mh2 = mass_[i] * invH2;
            rhsX[i] = mh2 * s[i].x;
            rhsY[i] = mh2 * s[i].y;
            rhsZ[i] = mh2 * s[i].z;
        }

        // Local projection onto rest-length sphere for each spring
        for (const auto& sp : springs_) {
            Vec3 d = pos_[sp.a] - pos_[sp.b];
            double len = d.len();
            Vec3 p = (len > 1e-12) ? (d * (sp.restLen / len)) : Vec3{sp.restLen, 0.0, 0.0};
            rhsX[sp.a] += sp.weight * p.x;
            rhsY[sp.a] += sp.weight * p.y;
            rhsZ[sp.a] += sp.weight * p.z;
            rhsX[sp.b] -= sp.weight * p.x;
            rhsY[sp.b] -= sp.weight * p.y;
            rhsZ[sp.b] -= sp.weight * p.z;
        }

        // Global exact Cholesky solve (separable across x, y, z)
        solveCholesky(rhsX, solX);
        solveCholesky(rhsY, solY);
        solveCholesky(rhsZ, solZ);

        for (int i = 0; i < n_; ++i) {
            if (invMass_[i] > 0.0) {
                pos_[i] = {solX[i], solY[i], solZ[i]};
            }
        }
    }

    for (int i = 0; i < n_; ++i) {
        if (invMass_[i] <= 0.0) {
            pos_[i] = prevPos[i];
            vel_[i] = {0.0, 0.0, 0.0};
            continue;
        }
        if (pos_[i].y < floorY_) {
            pos_[i].y = floorY_;
        }
        vel_[i] = (pos_[i] - prevPos[i]) * (1.0 / dt_);
        vel_[i] = vel_[i] * 0.995;
    }
}

double ProjectiveDynamicsSim::maxSpringStrain() const {
    double maxErr = 0.0;
    for (const auto& sp : springs_) {
        if (sp.restLen < 1e-9) continue;
        double d = (pos_[sp.a] - pos_[sp.b]).len();
        maxErr = std::max(maxErr, std::abs(d - sp.restLen) / sp.restLen);
    }
    return maxErr;
}

bool ProjectiveDynamicsSim::hasNaN() const {
    for (const auto& p : pos_) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return true;
    }
    return false;
}

// ============================================================================
// 5.3 Tetrahedral Mesh Builder
// ============================================================================
double signedTetVolume(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3) {
    return cross3(p1 - p0, p2 - p0).dot(p3 - p0) / 6.0;
}

TetMesh3D makeTetCubeMesh(int nx, int ny, int nz, double size, const Vec3& origin, double totalMass) {
    TetMesh3D mesh;
    const int vx = nx + 1, vy = ny + 1, vz = nz + 1;
    const double dx = size / nx;
    const double dy = size / ny;
    const double dz = size / nz;

    auto vid = [&](int ix, int iy, int iz) {
        return (ix * vy + iy) * vz + iz;
    };

    mesh.restPos.resize(static_cast<size_t>(vx * vy * vz));
    for (int ix = 0; ix < vx; ++ix) {
        for (int iy = 0; iy < vy; ++iy) {
            for (int iz = 0; iz < vz; ++iz) {
                mesh.restPos[vid(ix, iy, iz)] = {
                    origin.x + ix * dx - 0.5 * size,
                    origin.y + iy * dy,
                    origin.z + iz * dz - 0.5 * size
                };
            }
        }
    }

    double mPerV = totalMass / static_cast<double>(mesh.restPos.size());
    mesh.invMass.assign(mesh.restPos.size(), 1.0 / mPerV);

    auto addTet = [&](int a, int b, int c, int d) {
        double vol = signedTetVolume(mesh.restPos[a], mesh.restPos[b], mesh.restPos[c], mesh.restPos[d]);
        if (vol < 0.0) {
            std::swap(b, c);
            vol = -vol;
        }
        mesh.tets.push_back({{a, b, c, d}, vol});
    };

    // 5-tetrahedra subdivision with checkerboard parity so diagonals conform
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int iz = 0; iz < nz; ++iz) {
                int p000 = vid(ix,     iy,     iz);
                int p100 = vid(ix + 1, iy,     iz);
                int p010 = vid(ix,     iy + 1, iz);
                int p110 = vid(ix + 1, iy + 1, iz);
                int p001 = vid(ix,     iy,     iz + 1);
                int p101 = vid(ix + 1, iy,     iz + 1);
                int p011 = vid(ix,     iy + 1, iz + 1);
                int p111 = vid(ix + 1, iy + 1, iz + 1);

                if (((ix + iy + iz) & 1) == 0) {
                    addTet(p000, p100, p110, p101);
                    addTet(p000, p110, p010, p011);
                    addTet(p000, p011, p001, p101);
                    addTet(p111, p110, p101, p011);
                    addTet(p000, p110, p101, p011);
                } else {
                    addTet(p100, p110, p010, p111);
                    addTet(p000, p100, p010, p001);
                    addTet(p100, p101, p001, p111);
                    addTet(p010, p011, p001, p111);
                    addTet(p100, p010, p001, p111);
                }
            }
        }
    }

    // Deduplicate all unique tet edges
    std::map<std::pair<int, int>, double> edgeMap;
    for (const auto& t : mesh.tets) {
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                int a = std::min(t.v[i], t.v[j]);
                int b = std::max(t.v[i], t.v[j]);
                if (edgeMap.find({a, b}) == edgeMap.end()) {
                    edgeMap[{a, b}] = (mesh.restPos[a] - mesh.restPos[b]).len();
                }
            }
        }
    }
    for (const auto& kv : edgeMap) {
        mesh.edges.push_back({kv.first.first, kv.first.second, kv.second});
    }

    // Extract exterior boundary faces (surface triangles) for visualization
    auto addQuad = [&](int a, int b, int c, int d) {
        mesh.surfaceTriangles.push_back(a); mesh.surfaceTriangles.push_back(b); mesh.surfaceTriangles.push_back(c);
        mesh.surfaceTriangles.push_back(a); mesh.surfaceTriangles.push_back(c); mesh.surfaceTriangles.push_back(d);
    };
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            addQuad(vid(ix, iy, 0), vid(ix, iy + 1, 0), vid(ix + 1, iy + 1, 0), vid(ix + 1, iy, 0));
            addQuad(vid(ix, iy, nz), vid(ix + 1, iy, nz), vid(ix + 1, iy + 1, nz), vid(ix, iy + 1, nz));
        }
    }
    for (int ix = 0; ix < nx; ++ix) {
        for (int iz = 0; iz < nz; ++iz) {
            addQuad(vid(ix, 0, iz), vid(ix + 1, 0, iz), vid(ix + 1, 0, iz + 1), vid(ix, 0, iz + 1));
            addQuad(vid(ix, ny, iz), vid(ix, ny, iz + 1), vid(ix + 1, ny, iz + 1), vid(ix + 1, ny, iz));
        }
    }
    for (int iy = 0; iy < ny; ++iy) {
        for (int iz = 0; iz < nz; ++iz) {
            addQuad(vid(0, iy, iz), vid(0, iy, iz + 1), vid(0, iy + 1, iz + 1), vid(0, iy + 1, iz));
            addQuad(vid(nx, iy, iz), vid(nx, iy + 1, iz), vid(nx, iy + 1, iz + 1), vid(nx, iy, iz + 1));
        }
    }

    return mesh;
}

// ============================================================================
// XPBDTetSoftBody
// ============================================================================
XPBDTetSoftBody::XPBDTetSoftBody(const TetMesh3D& mesh,
                                 double edgeCompliance,
                                 double volCompliance,
                                 double floorY)
    : mesh_(mesh),
      pos_(mesh.restPos),
      vel_(mesh.restPos.size(), Vec3{0.0, 0.0, 0.0}),
      edgeCompliance_(edgeCompliance),
      volCompliance_(volCompliance),
      floorY_(floorY) {}

void XPBDTetSoftBody::step(double dt, int substeps, int iterations, double gravityY) {
    const double h = dt / static_cast<double>(std::max(1, substeps));
    const double alphaE = edgeCompliance_ / (h * h);
    const double alphaV = volCompliance_ / (h * h);
    const size_t n = pos_.size();
    // Plasticity path reuses a preallocated scratch so steady-state stepping does not allocate.
    std::vector<Vec3> prevLocal;
    if (plasticityEnabled_) {
        if (prevScratch_.size() != n) prevScratch_.resize(n);
        plasticStats_ = SoftBodyPlasticityStats{};
    } else {
        prevLocal.resize(n);
    }
    std::vector<Vec3>& prev = plasticityEnabled_ ? prevScratch_ : prevLocal;

    for (int sub = 0; sub < substeps; ++sub) {
        for (size_t i = 0; i < n; ++i) {
            prev[i] = pos_[i];
            if (mesh_.invMass[i] > 0.0) {
                vel_[i].y += gravityY * h;
                pos_[i] += vel_[i] * h;
            }
        }

        for (int it = 0; it < iterations; ++it) {
            // 1. Edge distance constraints
            for (size_t ei = 0; ei < mesh_.edges.size(); ++ei) {
                const auto& e = mesh_.edges[ei];
                double wA = mesh_.invMass[e.a];
                double wB = mesh_.invMass[e.b];
                double wSum = wA + wB;
                if (wSum <= 0.0) continue;
                Vec3 diff = pos_[e.a] - pos_[e.b];
                double len = diff.len();
                if (len < 1e-12) continue;
                const double restLen = plasticityEnabled_ ? plasticEdgeRest_[ei] : e.restLen;
                double C = len - restLen;
                double dLam = -C / (wSum + alphaE);
                Vec3 corr = diff * (dLam / len);
                pos_[e.a] += corr * wA;
                pos_[e.b] -= corr * wB;
            }

            // 2. Signed tetrahedral volume constraints
            for (const auto& t : mesh_.tets) {
                int i0 = t.v[0], i1 = t.v[1], i2 = t.v[2], i3 = t.v[3];
                const Vec3& p0 = pos_[i0];
                const Vec3& p1 = pos_[i1];
                const Vec3& p2 = pos_[i2];
                const Vec3& p3 = pos_[i3];

                Vec3 g0 = cross3(p3 - p1, p2 - p1) * (1.0 / 6.0);
                Vec3 g1 = cross3(p2 - p0, p3 - p0) * (1.0 / 6.0);
                Vec3 g2 = cross3(p3 - p0, p1 - p0) * (1.0 / 6.0);
                Vec3 g3 = cross3(p1 - p0, p2 - p0) * (1.0 / 6.0);

                double wSum = mesh_.invMass[i0] * g0.lenSq() +
                              mesh_.invMass[i1] * g1.lenSq() +
                              mesh_.invMass[i2] * g2.lenSq() +
                              mesh_.invMass[i3] * g3.lenSq();
                if (wSum < 1e-16) continue;

                double vol = signedTetVolume(p0, p1, p2, p3);
                double C = vol - t.restVol;
                double dLam = -C / (wSum + alphaV);

                pos_[i0] += g0 * (dLam * mesh_.invMass[i0]);
                pos_[i1] += g1 * (dLam * mesh_.invMass[i1]);
                pos_[i2] += g2 * (dLam * mesh_.invMass[i2]);
                pos_[i3] += g3 * (dLam * mesh_.invMass[i3]);
            }

            // 3. Floor boundary projection
            for (size_t i = 0; i < n; ++i) {
                if (pos_[i].y < floorY_) {
                    pos_[i].y = floorY_;
                }
            }
            if (iterHook_ && it + 1 < iterations) iterHook_(pos_, prev, h);
        }

        if (coupling_) coupling_(pos_, prev, h);

        if (plasticityEnabled_) applyPlasticFlow();

        for (size_t i = 0; i < n; ++i) {
            if (mesh_.invMass[i] > 0.0) {
                vel_[i] = (pos_[i] - prev[i]) * (1.0 / h);
                vel_[i] = vel_[i] * retention_;
            }
        }
    }
}

namespace {
Mat3 tetEdgeMatrix(const std::vector<Vec3>& p, const Tet4& t) {
    Mat3 d;
    for (int k = 0; k < 3; ++k) {
        const Vec3 e = p[static_cast<size_t>(t.v[k + 1])] - p[static_cast<size_t>(t.v[0])];
        d.m[0][k] = e.x;
        d.m[1][k] = e.y;
        d.m[2][k] = e.z;
    }
    return d;
}
constexpr int kTetEdgePairs[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
} // namespace

void XPBDTetSoftBody::enablePlasticity(const SoftBodyPlasticityParams& params) {
    plasticParams_ = params;
    const size_t nt = mesh_.tets.size();
    bindInv_.assign(nt, Mat3::identity());
    plasticInv_.assign(nt, Mat3::identity());
    plasticHistory_.assign(nt, 0.0);
    tetEdges_.assign(nt * 6, -1);
    plasticEdgeRest_.resize(mesh_.edges.size());
    edgeAccum_.assign(mesh_.edges.size(), 0.0);
    edgeCount_.assign(mesh_.edges.size(), 0);
    prevScratch_.assign(pos_.size(), Vec3{0.0, 0.0, 0.0});
    for (size_t t = 0; t < nt; ++t) {
        const Tet4& tet = mesh_.tets[t];
        Mat3 dm = tetEdgeMatrix(mesh_.restPos, tet);
        Mat3 inv;
        if (invert3(dm, inv)) bindInv_[t] = inv;
        plasticInv_[t] = bindInv_[t];
        for (int q = 0; q < 6; ++q) {
            int a = tet.v[kTetEdgePairs[q][0]], b = tet.v[kTetEdgePairs[q][1]];
            if (a > b) std::swap(a, b);
            for (size_t ei = 0; ei < mesh_.edges.size(); ++ei) {
                if (mesh_.edges[ei].a == a && mesh_.edges[ei].b == b) {
                    tetEdges_[t * 6 + static_cast<size_t>(q)] = static_cast<int>(ei);
                    break;
                }
            }
        }
    }
    plasticityEnabled_ = true;
    plasticStats_ = SoftBodyPlasticityStats{};
    // Bind state: keep the authored rest lengths exactly (bit-identical elastic behaviour).
    for (size_t ei = 0; ei < mesh_.edges.size(); ++ei) plasticEdgeRest_[ei] = mesh_.edges[ei].restLen;
}

void XPBDTetSoftBody::disablePlasticity() {
    plasticityEnabled_ = false;
    plasticStats_ = SoftBodyPlasticityStats{};
}

void XPBDTetSoftBody::resetPlasticState() {
    if (!plasticityEnabled_) return;
    plasticInv_ = bindInv_;
    std::fill(plasticHistory_.begin(), plasticHistory_.end(), 0.0);
    for (size_t ei = 0; ei < mesh_.edges.size(); ++ei) plasticEdgeRest_[ei] = mesh_.edges[ei].restLen;
}

void XPBDTetSoftBody::rebuildPlasticEdgeRest() {
    const size_t ne = mesh_.edges.size();
    std::fill(edgeAccum_.begin(), edgeAccum_.end(), 0.0);
    std::fill(edgeCount_.begin(), edgeCount_.end(), 0);
    for (size_t t = 0; t < mesh_.tets.size(); ++t) {
        Mat3 mInv;
        if (!invert3(plasticInv_[t], mInv)) continue;
        // Plastic rest map: X -> M^-1 Dm^-1 X (identity at bind).
        // M = Dm^-1 F_p^-1, so F_p = M^-1 Dm^-1 = M^-1 bindInv (identity at bind).
        const Mat3 map = mInv * bindInv_[t];
        const Tet4& tet = mesh_.tets[t];
        for (int q = 0; q < 6; ++q) {
            const int ei = tetEdges_[t * 6 + static_cast<size_t>(q)];
            if (ei < 0) continue;
            const Vec3 dx = mesh_.restPos[static_cast<size_t>(tet.v[kTetEdgePairs[q][1]])] -
                            mesh_.restPos[static_cast<size_t>(tet.v[kTetEdgePairs[q][0]])];
            const double len = (map * dx).len();
            if (!std::isfinite(len) || !(len > 0.0)) continue;
            edgeAccum_[static_cast<size_t>(ei)] += len;
            edgeCount_[static_cast<size_t>(ei)] += 1;
        }
    }
    for (size_t ei = 0; ei < ne; ++ei) {
        plasticEdgeRest_[ei] = edgeCount_[ei] > 0 ? edgeAccum_[ei] / edgeCount_[ei] : mesh_.edges[ei].restLen;
    }
}

void XPBDTetSoftBody::applyPlasticFlow() {
    bool anyYield = false;
    for (size_t t = 0; t < mesh_.tets.size(); ++t) {
        const Mat3 ds = tetEdgeMatrix(pos_, mesh_.tets[t]);
        const PlasticFlowResult r =
            plasticFlowMetric(plasticInv_[t], ds, plasticHistory_[t], plasticParams_);
        switch (r) {
            case PlasticFlowResult::Screened:
                ++plasticStats_.fastScreenSkippedCount;
                break;
            case PlasticFlowResult::Elastic:
                ++plasticStats_.eigendecompCount;
                break;
            case PlasticFlowResult::Yielded:
                ++plasticStats_.eigendecompCount;
                ++plasticStats_.yieldedCount;
                anyYield = true;
                break;
            case PlasticFlowResult::Degenerate:
                ++plasticStats_.degenerateSkippedCount;
                break;
        }
    }
    if (anyYield) rebuildPlasticEdgeRest();
}

double XPBDTetSoftBody::maxPlasticDetError() const {
    if (!plasticityEnabled_) return 0.0;
    double m = 0.0;
    for (size_t t = 0; t < mesh_.tets.size(); ++t) {
        const double d0 = det3(bindInv_[t]);
        const double d1 = det3(plasticInv_[t]);
        if (d1 == 0.0 || !std::isfinite(d1)) return std::numeric_limits<double>::infinity();
        // M = F_p^-1 Dm^-1  =>  det F_p = det(Dm^-1) / det(M)
        m = std::max(m, std::abs(d0 / d1 - 1.0));
    }
    return m;
}

double XPBDTetSoftBody::plasticRestVolumeRatio() const {
    if (!plasticityEnabled_) return 1.0;
    double vp = 0.0, v0 = 0.0;
    for (size_t t = 0; t < mesh_.tets.size(); ++t) {
        Mat3 mInv;
        const double rest = std::abs(mesh_.tets[t].restVol);
        v0 += rest;
        if (!invert3(plasticInv_[t], mInv)) {
            vp += rest;
            continue;
        }
        vp += std::abs(det3(mInv)) / 6.0;
    }
    return v0 > 1e-300 ? vp / v0 : 1.0;
}

double XPBDTetSoftBody::maxAccumulatedPlasticStrain() const {
    double m = 0.0;
    for (double h : plasticHistory_) m = std::max(m, h);
    return m;
}

double XPBDTetSoftBody::maxEdgeRestChange() const {
    if (!plasticityEnabled_) return 0.0;
    double m = 0.0;
    for (size_t ei = 0; ei < mesh_.edges.size(); ++ei) {
        const double r = mesh_.edges[ei].restLen;
        if (r > 1e-300) m = std::max(m, std::abs(plasticEdgeRest_[ei] / r - 1.0));
    }
    return m;
}

double XPBDTetSoftBody::minTetDetF() const {
    double m = 1e9;
    for (const auto& t : mesh_.tets) {
        double v = signedTetVolume(pos_[t.v[0]], pos_[t.v[1]], pos_[t.v[2]], pos_[t.v[3]]);
        m = std::min(m, v / std::max(t.restVol, 1e-12));
    }
    return m;
}

double XPBDTetSoftBody::totalVolumeRatio() const {
    double cur = 0.0, rest = 0.0;
    for (const auto& t : mesh_.tets) {
        cur += signedTetVolume(pos_[t.v[0]], pos_[t.v[1]], pos_[t.v[2]], pos_[t.v[3]]);
        rest += t.restVol;
    }
    return (rest > 1e-12) ? (cur / rest) : 1.0;
}

double XPBDTetSoftBody::centerOfMassY() const {
    double sy = 0.0;
    for (const auto& p : pos_) sy += p.y;
    return pos_.empty() ? 0.0 : (sy / static_cast<double>(pos_.size()));
}

// ============================================================================
// VBDTetSoftBody (Vertex Block Descent — 3x3 Local Newton + Graph Coloring)
// ============================================================================
VBDTetSoftBody::VBDTetSoftBody(const TetMesh3D& mesh,
                               double edgeStiffness,
                               double volStiffness,
                               double floorY)
    : mesh_(mesh),
      pos_(mesh.restPos),
      vel_(mesh.restPos.size(), Vec3{0.0, 0.0, 0.0}),
      mass_(mesh.restPos.size(), 1.0),
      edgeStiffness_(edgeStiffness),
      volStiffness_(volStiffness),
      floorY_(floorY) {
    for (size_t i = 0; i < mesh_.invMass.size(); ++i) {
        mass_[i] = (mesh_.invMass[i] > 0.0) ? (1.0 / mesh_.invMass[i]) : 0.0;
    }
    buildAdjacencyAndColors();
}

void VBDTetSoftBody::buildAdjacencyAndColors() {
    const size_t n = pos_.size();
    vertEdges_.assign(n, {});
    vertTets_.assign(n, {});
    std::vector<std::vector<int>> adj(n);

    for (int eIdx = 0; eIdx < static_cast<int>(mesh_.edges.size()); ++eIdx) {
        int a = mesh_.edges[eIdx].a;
        int b = mesh_.edges[eIdx].b;
        vertEdges_[a].push_back(eIdx);
        vertEdges_[b].push_back(eIdx);
    }
    for (int tIdx = 0; tIdx < static_cast<int>(mesh_.tets.size()); ++tIdx) {
        const auto& t = mesh_.tets[tIdx];
        for (int k = 0; k < 4; ++k) {
            vertTets_[t.v[k]].push_back(tIdx);
            for (int m = 0; m < 4; ++m) {
                if (k != m) adj[t.v[k]].push_back(t.v[m]);
            }
        }
    }

    // Greedy graph coloring over tet-adjacent vertices
    std::vector<int> color(n, -1);
    int maxColor = 0;
    std::vector<bool> used;
    for (size_t i = 0; i < n; ++i) {
        used.assign(static_cast<size_t>(maxColor + 2), false);
        for (int nb : adj[i]) {
            if (color[nb] >= 0 && color[nb] < static_cast<int>(used.size())) {
                used[color[nb]] = true;
            }
        }
        int c = 0;
        while (c < static_cast<int>(used.size()) && used[c]) ++c;
        color[i] = c;
        maxColor = std::max(maxColor, c + 1);
    }

    colorGroups_.assign(static_cast<size_t>(maxColor), {});
    for (size_t i = 0; i < n; ++i) {
        colorGroups_[color[i]].push_back(static_cast<int>(i));
    }
}

void VBDTetSoftBody::step(double dt, int substeps, int iterations, double gravityY) {
    const double h = dt / static_cast<double>(std::max(1, substeps));
    const double invH2 = 1.0 / (h * h);
    const size_t n = pos_.size();
    std::vector<Vec3> prev(n);
    std::vector<Vec3> y(n);

    for (int sub = 0; sub < substeps; ++sub) {
        for (size_t i = 0; i < n; ++i) {
            prev[i] = pos_[i];
            if (mesh_.invMass[i] > 0.0) {
                Vec3 g{0.0, gravityY, 0.0};
                y[i] = pos_[i] + vel_[i] * h + g * (h * h);
                pos_[i] = y[i]; // warm-start at inertial prediction
            } else {
                y[i] = pos_[i];
            }
        }

        // VBD Gauss-Seidel iterations over graph-colored vertex batches
        for (int it = 0; it < iterations; ++it) {
            for (const auto& group : colorGroups_) {
                for (int i : group) {
                    if (mesh_.invMass[i] <= 0.0) continue;

                    // Assemble 3x1 gradient f and 3x3 SPD Hessian H for vertex i
                    double mh2 = mass_[i] * invH2;
                    Vec3 grad = (pos_[i] - y[i]) * mh2;
                    double H[3][3] = {
                        {mh2, 0.0, 0.0},
                        {0.0, mh2, 0.0},
                        {0.0, 0.0, mh2}
                    };

                    // Incident spring edge energy: 0.5 * k_e * (||xi - xj|| - L)^2
                    for (int eIdx : vertEdges_[i]) {
                        const auto& e = mesh_.edges[eIdx];
                        int j = (e.a == i) ? e.b : e.a;
                        Vec3 d = pos_[i] - pos_[j];
                        double len = d.len();
                        if (len < 1e-12) continue;
                        Vec3 nDir = d / len;
                        double C = len - e.restLen;
                        grad += nDir * (edgeStiffness_ * C);

                        // SPD Hessian: k_e * (n n^T + max(0, C/len) * (I - n n^T))
                        double iso = std::max(0.0, C / len);
                        double nv[3] = {nDir.x, nDir.y, nDir.z};
                        for (int r = 0; r < 3; ++r) {
                            for (int c = 0; c < 3; ++c) {
                                double term = nv[r] * nv[c] * (1.0 - iso) + ((r == c) ? iso : 0.0);
                                H[r][c] += edgeStiffness_ * term;
                            }
                        }
                    }

                    // Incident tet volume energy: 0.5 * k_V * (V - V0)^2
                    for (int tIdx : vertTets_[i]) {
                        const auto& t = mesh_.tets[tIdx];
                        const Vec3& p0 = pos_[t.v[0]];
                        const Vec3& p1 = pos_[t.v[1]];
                        const Vec3& p2 = pos_[t.v[2]];
                        const Vec3& p3 = pos_[t.v[3]];

                        Vec3 gV;
                        if (t.v[0] == i)      gV = cross3(p3 - p1, p2 - p1) * (1.0 / 6.0);
                        else if (t.v[1] == i) gV = cross3(p2 - p0, p3 - p0) * (1.0 / 6.0);
                        else if (t.v[2] == i) gV = cross3(p3 - p0, p1 - p0) * (1.0 / 6.0);
                        else                  gV = cross3(p1 - p0, p2 - p0) * (1.0 / 6.0);

                        double C = signedTetVolume(p0, p1, p2, p3) - t.restVol;
                        grad += gV * (volStiffness_ * C);

                        double gv[3] = {gV.x, gV.y, gV.z};
                        for (int r = 0; r < 3; ++r) {
                            for (int c = 0; c < 3; ++c) {
                                H[r][c] += volStiffness_ * gv[r] * gv[c];
                            }
                        }
                    }

                    // Floor contact barrier penalty if below floorY_
                    if (pos_[i].y < floorY_) {
                        const double kFloor = 25000.0;
                        grad.y += kFloor * (pos_[i].y - floorY_);
                        H[1][1] += kFloor;
                    }

                    // Solve 3x3 Newton step: H * dx = -grad
                    double rhs[3] = {-grad.x, -grad.y, -grad.z};
                    double dx[3] = {0.0, 0.0, 0.0};
                    if (solveNxN<3>(H, rhs, dx)) {
                        pos_[i].x += dx[0];
                        pos_[i].y += dx[1];
                        pos_[i].z += dx[2];
                    }
                    if (pos_[i].y < floorY_) {
                        pos_[i].y = floorY_;
                    }
                }
            }
        }

        for (size_t i = 0; i < n; ++i) {
            if (mesh_.invMass[i] > 0.0) {
                vel_[i] = (pos_[i] - prev[i]) * (1.0 / h);
                vel_[i] = vel_[i] * 0.9985;
            }
        }
    }
}

double VBDTetSoftBody::minTetDetF() const {
    double m = 1e9;
    for (const auto& t : mesh_.tets) {
        double v = signedTetVolume(pos_[t.v[0]], pos_[t.v[1]], pos_[t.v[2]], pos_[t.v[3]]);
        m = std::min(m, v / std::max(t.restVol, 1e-12));
    }
    return m;
}

double VBDTetSoftBody::totalVolumeRatio() const {
    double cur = 0.0, rest = 0.0;
    for (const auto& t : mesh_.tets) {
        cur += signedTetVolume(pos_[t.v[0]], pos_[t.v[1]], pos_[t.v[2]], pos_[t.v[3]]);
        rest += t.restVol;
    }
    return (rest > 1e-12) ? (cur / rest) : 1.0;
}

double VBDTetSoftBody::centerOfMassY() const {
    double sy = 0.0;
    for (const auto& p : pos_) sy += p.y;
    return pos_.empty() ? 0.0 : (sy / static_cast<double>(pos_.size()));
}

} // namespace mphys
