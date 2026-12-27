#include "mphys/fracture.hpp"
#include <algorithm>
#include <cmath>

namespace mphys {

namespace {

struct PolyVertex {
    Vec3 p;
    double u = 0.0;
    double v = 0.0;
};

struct ConvexFace {
    std::vector<PolyVertex> verts;
    Vec3 normal{0.0, 1.0, 0.0};
    int materialId = 0;
};

struct ConvexPoly {
    std::vector<ConvexFace> faces;
};

void computeBasis(const Vec3& n, Vec3& t1, Vec3& t2) {
    const Vec3 up = (std::abs(n.y) < 0.9) ? Vec3{0.0, 1.0, 0.0} : Vec3{1.0, 0.0, 0.0};
    t1 = cross3(up, n).normalized();
    t2 = cross3(n, t1).normalized();
}

ConvexPoly makeBoxPoly(const Vec3& h) {
    ConvexPoly poly;
    struct FaceDef { Vec3 n; Vec3 v[4]; };
    const FaceDef defs[6] = {
        {{ 1, 0, 0}, {{ h.x,-h.y,-h.z},{ h.x, h.y,-h.z},{ h.x, h.y, h.z},{ h.x,-h.y, h.z}}},
        {{-1, 0, 0}, {{-h.x,-h.y, h.z},{-h.x, h.y, h.z},{-h.x, h.y,-h.z},{-h.x,-h.y,-h.z}}},
        {{ 0, 1, 0}, {{-h.x, h.y,-h.z},{-h.x, h.y, h.z},{ h.x, h.y, h.z},{ h.x, h.y,-h.z}}},
        {{ 0,-1, 0}, {{-h.x,-h.y, h.z},{-h.x,-h.y,-h.z},{ h.x,-h.y,-h.z},{ h.x,-h.y, h.z}}},
        {{ 0, 0, 1}, {{-h.x,-h.y, h.z},{ h.x,-h.y, h.z},{ h.x, h.y, h.z},{-h.x, h.y, h.z}}},
        {{ 0, 0,-1}, {{ h.x,-h.y,-h.z},{-h.x,-h.y,-h.z},{-h.x, h.y,-h.z},{ h.x, h.y,-h.z}}},
    };
    const double uvs[4][2] = {{0.0,0.0},{1.0,0.0},{1.0,1.0},{0.0,1.0}};
    for (const auto& fd : defs) {
        ConvexFace f;
        f.normal = fd.n;
        f.materialId = 0;
        for (int k = 0; k < 4; ++k) f.verts.push_back({fd.v[k], uvs[k][0], uvs[k][1]});
        poly.faces.push_back(std::move(f));
    }
    return poly;
}

// Keep half-space dot(planeN, x) <= planeD, cap the cut with materialId = 1
ConvexPoly clipPolyByPlane(const ConvexPoly& in, const Vec3& planeN, double planeD) {
    constexpr double kEps = 1e-8;
    ConvexPoly out;
    std::vector<Vec3> cutPoints;

    for (const auto& f : in.faces) {
        const size_t n = f.verts.size();
        if (n < 3) continue;
        std::vector<PolyVertex> clipped;
        for (size_t i = 0; i < n; ++i) {
            const auto& a = f.verts[i];
            const auto& b = f.verts[(i + 1) % n];
            const double da = a.p.dot(planeN) - planeD;
            const double db = b.p.dot(planeN) - planeD;
            const bool inA = (da <= kEps);
            const bool inB = (db <= kEps);

            if (inA) clipped.push_back(a);
            if (inA != inB) {
                const double t = std::clamp(da / (da - db), 0.0, 1.0);
                PolyVertex mid;
                mid.p = a.p + (b.p - a.p) * t;
                mid.u = a.u + (b.u - a.u) * t;
                mid.v = a.v + (b.v - a.v) * t;
                clipped.push_back(mid);
                cutPoints.push_back(mid.p);
            }
        }
        // Remove near-duplicate consecutive vertices
        std::vector<PolyVertex> clean;
        for (const auto& v : clipped) {
            if (clean.empty() || (v.p - clean.back().p).lenSq() > 1e-12) clean.push_back(v);
        }
        if (clean.size() >= 2 && (clean.front().p - clean.back().p).lenSq() <= 1e-12) clean.pop_back();
        if (clean.size() >= 3) {
            ConvexFace nf;
            nf.verts = std::move(clean);
            nf.normal = f.normal;
            nf.materialId = f.materialId;
            out.faces.push_back(std::move(nf));
        }
    }

    // Deduplicate & order cutPoints CCW around planeN to create interior cap (materialId = 1)
    std::vector<Vec3> uniq;
    for (const auto& p : cutPoints) {
        bool dup = false;
        for (const auto& q : uniq) {
            if ((p - q).lenSq() < 1e-10) { dup = true; break; }
        }
        if (!dup) uniq.push_back(p);
    }
    if (uniq.size() >= 3) {
        Vec3 c{0.0, 0.0, 0.0};
        for (const auto& p : uniq) c += p;
        c = c / static_cast<double>(uniq.size());
        Vec3 t1, t2;
        computeBasis(planeN, t1, t2);
        std::sort(uniq.begin(), uniq.end(), [&](const Vec3& a, const Vec3& b) {
            const double aa = std::atan2((a - c).dot(t2), (a - c).dot(t1));
            const double ab = std::atan2((b - c).dot(t2), (b - c).dot(t1));
            return aa < ab;
        });

        double minU = 1e9, maxU = -1e9, minV = 1e9, maxV = -1e9;
        for (const auto& p : uniq) {
            const double u = (p - c).dot(t1);
            const double v = (p - c).dot(t2);
            minU = std::min(minU, u); maxU = std::max(maxU, u);
            minV = std::min(minV, v); maxV = std::max(maxV, v);
        }
        const double invU = 1.0 / std::max(1e-6, maxU - minU);
        const double invV = 1.0 / std::max(1e-6, maxV - minV);

        ConvexFace cap;
        cap.normal = planeN;
        cap.materialId = 1; // interior fracture face
        for (const auto& p : uniq) {
            const double u = ((p - c).dot(t1) - minU) * invU;
            const double v = ((p - c).dot(t2) - minV) * invV;
            cap.verts.push_back({p, u, v});
        }
        out.faces.push_back(std::move(cap));
    }
    return out;
}

void computePolyVolumeAndCentroid(const ConvexPoly& poly, double& outVol, Vec3& outCentroid) {
    // Reference point = average of all vertices
    Vec3 ref{0.0, 0.0, 0.0};
    int cnt = 0;
    for (const auto& f : poly.faces) {
        for (const auto& v : f.verts) { ref += v.p; cnt++; }
    }
    if (cnt == 0) { outVol = 0.0; outCentroid = {0,0,0}; return; }
    ref = ref / static_cast<double>(cnt);

    double volSum = 0.0;
    Vec3 cSum{0.0, 0.0, 0.0};
    for (const auto& f : poly.faces) {
        if (f.verts.size() < 3) continue;
        const Vec3 a = f.verts[0].p - ref;
        for (size_t i = 1; i + 1 < f.verts.size(); ++i) {
            const Vec3 b = f.verts[i].p - ref;
            const Vec3 c = f.verts[i + 1].p - ref;
            // Ensure outward winding matches f.normal
            Vec3 cr = cross3(b - a, c - a);
            double sv = a.dot(cross3(b, c)) / 6.0;
            if (cr.dot(f.normal) < 0.0) sv = -sv;
            sv = std::abs(sv);
            volSum += sv;
            cSum += (ref + (a + b + c) * 0.25) * sv;
        }
    }
    outVol = volSum;
    outCentroid = (volSum > 1e-12) ? (cSum / volSum) : ref;
}

uint32_t lcgNext(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

double randUnit(uint32_t& s) {
    return static_cast<double>(lcgNext(s) & 0x00FFFFFFu) / static_cast<double>(0x01000000u);
}

} // namespace

ConvexHullProxy buildConvexHullProxy(const std::vector<FractureTriangle>& tris) {
    ConvexHullProxy proxy;
    if (tris.empty()) return proxy;

    proxy.aabbMin = { 1e9,  1e9,  1e9};
    proxy.aabbMax = {-1e9, -1e9, -1e9};
    double maxR2 = 0.0;

    auto addVert = [&](const Vec3& p) {
        proxy.aabbMin.x = std::min(proxy.aabbMin.x, p.x);
        proxy.aabbMin.y = std::min(proxy.aabbMin.y, p.y);
        proxy.aabbMin.z = std::min(proxy.aabbMin.z, p.z);
        proxy.aabbMax.x = std::max(proxy.aabbMax.x, p.x);
        proxy.aabbMax.y = std::max(proxy.aabbMax.y, p.y);
        proxy.aabbMax.z = std::max(proxy.aabbMax.z, p.z);
        maxR2 = std::max(maxR2, p.lenSq());
        for (const auto& q : proxy.vertices) {
            if ((p - q).lenSq() < 1e-6) return;
        }
        proxy.vertices.push_back(p);
    };

    for (const auto& t : tris) {
        addVert(t.v0); addVert(t.v1); addVert(t.v2);
        const Vec3 n = t.normal.normalized();
        const double d = n.dot(t.v0);
        bool dupPlane = false;
        for (size_t i = 0; i < proxy.faceNormals.size(); ++i) {
            if (proxy.faceNormals[i].dot(n) > 0.999 && std::abs(proxy.faceD[i] - d) < 1e-4) {
                dupPlane = true;
                break;
            }
        }
        if (!dupPlane) {
            proxy.faceNormals.push_back(n);
            proxy.faceD.push_back(d);
        }
    }
    proxy.boundingRadius = std::max(0.05, std::sqrt(maxR2));
    return proxy;
}

std::vector<FractureShard> generatePreFracturedBox(
    const Vec3& halfExtents,
    double density,
    int subClusterCount,
    int shardsPerSubCluster,
    uint32_t seed)
{
    subClusterCount = std::max(2, subClusterCount);
    shardsPerSubCluster = std::max(2, shardsPerSubCluster);

    // Stage 1: Split root box along slightly tilted horizontal planes into subClusterCount chunks
    std::vector<ConvexPoly> subPolys;
    ConvexPoly rem = makeBoxPoly(halfExtents);
    uint32_t rng = seed;
    for (int s = 0; s < subClusterCount - 1; ++s) {
        const double frac = -1.0 + 2.0 * (static_cast<double>(s + 1) / static_cast<double>(subClusterCount));
        const double cutY = frac * halfExtents.y;
        Vec3 n = Vec3{(randUnit(rng) - 0.5) * 0.35, 1.0, (randUnit(rng) - 0.5) * 0.35}.normalized();
        const double d = n.dot(Vec3{0.0, cutY, 0.0});
        subPolys.push_back(clipPolyByPlane(rem, n, d));
        rem = clipPolyByPlane(rem, n * (-1.0), -d);
    }
    subPolys.push_back(std::move(rem));

    // Stage 2: Recursively split each Sub-Cluster into shardsPerSubCluster leaf shards
    std::vector<FractureShard> result;
    int shardId = 0;
    for (int sc = 0; sc < static_cast<int>(subPolys.size()); ++sc) {
        std::vector<ConvexPoly> pieces{subPolys[static_cast<size_t>(sc)]};
        while (static_cast<int>(pieces.size()) < shardsPerSubCluster) {
            // Pick largest piece to split
            size_t bestIdx = 0;
            double bestVol = -1.0;
            Vec3 bestC{0,0,0};
            for (size_t i = 0; i < pieces.size(); ++i) {
                double v = 0.0; Vec3 c;
                computePolyVolumeAndCentroid(pieces[i], v, c);
                if (v > bestVol) { bestVol = v; bestIdx = i; bestC = c; }
            }
            ConvexPoly target = std::move(pieces[bestIdx]);
            pieces.erase(pieces.begin() + static_cast<ptrdiff_t>(bestIdx));

            // Random tilted vertical/oblique cutting plane passing near centroid
            Vec3 n{
                (randUnit(rng) - 0.5) * 2.0,
                (randUnit(rng) - 0.5) * 0.6,
                (randUnit(rng) - 0.5) * 2.0
            };
            if (n.lenSq() < 1e-4) n = {1.0, 0.2, 0.4};
            n = n.normalized();
            const double jitter = (randUnit(rng) - 0.5) * 0.08;
            const double d = n.dot(bestC) + jitter;

            ConvexPoly a = clipPolyByPlane(target, n, d);
            ConvexPoly b = clipPolyByPlane(target, n * (-1.0), -d);
            double va = 0.0, vb = 0.0; Vec3 ca, cb;
            computePolyVolumeAndCentroid(a, va, ca);
            computePolyVolumeAndCentroid(b, vb, cb);
            if (va > 1e-5 && vb > 1e-5) {
                pieces.push_back(std::move(a));
                pieces.push_back(std::move(b));
            } else {
                pieces.push_back(std::move(target));
                break;
            }
        }

        for (const auto& poly : pieces) {
            double vol = 0.0;
            Vec3 centroid{0,0,0};
            computePolyVolumeAndCentroid(poly, vol, centroid);
            if (vol < 1e-6) continue;

            FractureShard sh;
            sh.id = shardId++;
            sh.subClusterId = sc;
            sh.restCentroid = centroid;
            sh.volume = vol;
            sh.mass = std::max(0.05, vol * density);

            for (const auto& f : poly.faces) {
                if (f.verts.size() < 3) continue;
                for (size_t i = 1; i + 1 < f.verts.size(); ++i) {
                    FractureTriangle tri;
                    tri.v0 = f.verts[0].p - centroid;
                    tri.v1 = f.verts[i].p - centroid;
                    tri.v2 = f.verts[i + 1].p - centroid;
                    tri.uv0[0] = f.verts[0].u;     tri.uv0[1] = f.verts[0].v;
                    tri.uv1[0] = f.verts[i].u;     tri.uv1[1] = f.verts[i].v;
                    tri.uv2[0] = f.verts[i + 1].u; tri.uv2[1] = f.verts[i + 1].v;
                    Vec3 gn = cross3(tri.v1 - tri.v0, tri.v2 - tri.v0);
                    if (gn.dot(f.normal) < 0.0) {
                        std::swap(tri.v1, tri.v2);
                        std::swap(tri.uv1[0], tri.uv2[0]);
                        std::swap(tri.uv1[1], tri.uv2[1]);
                    }
                    tri.normal = f.normal.normalized();
                    tri.materialId = f.materialId;
                    sh.triangles.push_back(tri);
                }
            }
            sh.proxy = buildConvexHullProxy(sh.triangles);
            const Vec3 ext = sh.proxy.aabbMax - sh.proxy.aabbMin;
            sh.inertiaDiag = {
                std::max(1e-3, sh.mass * (ext.y * ext.y + ext.z * ext.z) / 12.0),
                std::max(1e-3, sh.mass * (ext.x * ext.x + ext.z * ext.z) / 12.0),
                std::max(1e-3, sh.mass * (ext.x * ext.x + ext.y * ext.y) / 12.0)
            };
            result.push_back(std::move(sh));
        }
    }
    return result;
}

NestedFractureWorld::NestedFractureWorld(const NestedFractureConfig& cfg) : cfg_(cfg) {
    reset();
}

void NestedFractureWorld::setBreakThresholds(double rootTh, double subTh) {
    cfg_.rootBreakImpulse = rootTh;
    cfg_.subBreakImpulse = subTh;
    for (auto& b : bodies_) {
        if (b.level == 0) b.breakImpulseThreshold = rootTh;
        else if (b.level == 1) b.breakImpulseThreshold = subTh;
    }
}

void NestedFractureWorld::reset() {
    maxGroundPen_ = 0.0;
    stepCount_ = 0;
    projectile_ = {};
    shards_ = generatePreFracturedBox(
        cfg_.boxHalfExtents, cfg_.density,
        cfg_.subClusterCount, cfg_.shardsPerSubCluster, cfg_.seed);

    bodies_.clear();
    // Helper to build a body from a list of shard indices
    auto makeClusterBody = [&](int nodeId, int level, double breakTh, const std::vector<int>& idxs) {
        FractureBody b;
        b.nodeId = nodeId;
        b.level = level;
        b.active = (level == 0);
        b.breakImpulseThreshold = breakTh;
        b.shardIndices = idxs;

        double mSum = 0.0;
        Vec3 com{0,0,0};
        for (int idx : idxs) {
            const auto& sh = shards_[static_cast<size_t>(idx)];
            mSum += sh.mass;
            com += sh.restCentroid * sh.mass;
        }
        com = (mSum > 1e-8) ? (com / mSum) : Vec3{0,0,0};
        b.mass = std::max(0.05, mSum);
        b.pos = cfg_.boxCenter + com;

        Vec3 inertia{0,0,0};
        std::vector<FractureTriangle> mergedTris;
        for (int idx : idxs) {
            const auto& sh = shards_[static_cast<size_t>(idx)];
            const Vec3 off = sh.restCentroid - com;
            b.shardLocalOffsets.push_back(off);
            // Parallel-axis theorem diagonal approximation
            inertia.x += sh.inertiaDiag.x + sh.mass * (off.y * off.y + off.z * off.z);
            inertia.y += sh.inertiaDiag.y + sh.mass * (off.x * off.x + off.z * off.z);
            inertia.z += sh.inertiaDiag.z + sh.mass * (off.x * off.x + off.y * off.y);
            for (auto t : sh.triangles) {
                t.v0 += off; t.v1 += off; t.v2 += off;
                mergedTris.push_back(t);
            }
        }
        b.inertiaDiag = {
            std::max(1e-3, inertia.x),
            std::max(1e-3, inertia.y),
            std::max(1e-3, inertia.z)
        };
        b.proxy = buildConvexHullProxy(mergedTris);
        return b;
    };

    // Node 0: Root Cluster
    std::vector<int> allIdx;
    for (int i = 0; i < static_cast<int>(shards_.size()); ++i) allIdx.push_back(i);
    bodies_.push_back(makeClusterBody(0, 0, cfg_.rootBreakImpulse, allIdx));

    // Sub-Cluster nodes (level 1)
    for (int sc = 0; sc < cfg_.subClusterCount; ++sc) {
        std::vector<int> scIdx;
        for (int i = 0; i < static_cast<int>(shards_.size()); ++i) {
            if (shards_[static_cast<size_t>(i)].subClusterId == sc) scIdx.push_back(i);
        }
        if (scIdx.empty()) continue;
        const int scNodeId = static_cast<int>(bodies_.size());
        bodies_[0].childNodeIds.push_back(scNodeId);
        bodies_.push_back(makeClusterBody(scNodeId, 1, cfg_.subBreakImpulse, scIdx));

        // Leaf Shard nodes (level 2)
        for (int shIdx : scIdx) {
            const int leafNodeId = static_cast<int>(bodies_.size());
            bodies_[static_cast<size_t>(scNodeId)].childNodeIds.push_back(leafNodeId);
            bodies_.push_back(makeClusterBody(leafNodeId, 2, 1e9, {shIdx}));
        }
    }
}

void NestedFractureWorld::launchProjectile(const Vec3& startPos, const Vec3& vel, double radius, double mass) {
    projectile_.pos = startPos;
    projectile_.vel = vel;
    projectile_.radius = radius;
    projectile_.mass = mass;
    projectile_.active = true;
}

void NestedFractureWorld::unbindBody(int bodyIdx, const Vec3& impactPoint, const Vec3& impulse) {
    auto& parent = bodies_[static_cast<size_t>(bodyIdx)];
    if (!parent.active || parent.childNodeIds.empty()) return;

    if (events_) emitFractureEvent(bodyIdx, parent.level, impactPoint, impulse);
    parent.active = false;
    const Vec3 pPos = parent.pos;
    const Vec3 pVel = parent.vel;
    const Quat pRot = parent.rot;
    const Vec3 pOmg = parent.omega;
    const std::vector<int> children = parent.childNodeIds;

    // Compute parent COM in rest space to recover child relative rest offset
    Vec3 parentRestCom{0,0,0};
    double pm = 0.0;
    for (int s : parent.shardIndices) {
        parentRestCom += shards_[static_cast<size_t>(s)].restCentroid * shards_[static_cast<size_t>(s)].mass;
        pm += shards_[static_cast<size_t>(s)].mass;
    }
    if (pm > 1e-8) parentRestCom = parentRestCom / pm;

    const double impMag = impulse.len();
    for (int cid : children) {
        auto& ch = bodies_[static_cast<size_t>(cid)];
        Vec3 childRestCom{0,0,0};
        double cm = 0.0;
        for (int s : ch.shardIndices) {
            childRestCom += shards_[static_cast<size_t>(s)].restCentroid * shards_[static_cast<size_t>(s)].mass;
            cm += shards_[static_cast<size_t>(s)].mass;
        }
        if (cm > 1e-8) childRestCom = childRestCom / cm;

        const Vec3 relWorld = pRot.rotate(childRestCom - parentRestCom);
        ch.pos = pPos + relWorld;
        ch.rot = pRot;
        ch.vel = pVel + cross3(pOmg, relWorld);
        ch.omega = pOmg;
        ch.active = true;
        ch.sleeping = false;
        ch.sleepCounter = 0;

        // Distribute blast/impact impulse outward from impactPoint
        Vec3 radial = ch.pos - impactPoint;
        const double dist = std::max(0.18, radial.len());
        radial = radial / dist;
        const double weight = std::clamp(0.45 / (0.35 + dist), 0.12, 0.85);
        const Vec3 chImpulse = impulse * (weight * 0.55) + radial * (impMag * 0.22 * weight);
        ch.vel += chImpulse / std::max(0.05, ch.mass);
        ch.omega += cross3(radial * 0.25, chImpulse) / std::max(0.05, ch.inertiaDiag.y);

        // Cascade second-level break if residual impulse still exceeds Sub-Cluster threshold
        if (ch.level == 1 && !ch.childNodeIds.empty() && (impMag * weight) > ch.breakImpulseThreshold) {
            unbindBody(cid, impactPoint, chImpulse);
        }
    }
    enforceDebrisBudget();
}

// Persistent ids: incident_a = broken cluster nodeId (stable across body reordering),
// incident_b = the projectile that delivered the impulse.
void NestedFractureWorld::emitFractureEvent(int bodyIdx, int level, const Vec3& impactPoint, const Vec3& impulse) {
    const auto& b = bodies_[static_cast<size_t>(bodyIdx)];
    const double pos[3] = {impactPoint.x, impactPoint.y, impactPoint.z};
    const double mag = impulse.len();
    Vec3 dir = mag > 1e-12 ? impulse / mag : Vec3{0.0, 1.0, 0.0};
    const double nrm[3] = {dir.x, dir.y, dir.z};
    events_->setStepId(stepCount_);
    events_->setTime(static_cast<double>(stepCount_));
    events_->emitFracture(static_cast<uint64_t>(std::max(0, b.nodeId)), kFractureProjectileIncident, level,
                          pos, nrm, mag, -1.0, 0.0, 0.5 * b.proxy.boundingRadius);
}

void NestedFractureWorld::enforceDebrisBudget() {
    std::vector<int> leaves;
    for (int i = 0; i < static_cast<int>(bodies_.size()); ++i) {
        if (bodies_[static_cast<size_t>(i)].active && bodies_[static_cast<size_t>(i)].level == 2) {
            leaves.push_back(i);
        }
    }
    while (static_cast<int>(leaves.size()) > cfg_.debrisBudget) {
        // Deactivate smallest/slowest leaf shard
        int dropIdx = leaves.front();
        double minScore = 1e18;
        for (int idx : leaves) {
            const auto& b = bodies_[static_cast<size_t>(idx)];
            const double sc = b.mass * (0.2 + b.vel.lenSq());
            if (sc < minScore) { minScore = sc; dropIdx = idx; }
        }
        bodies_[static_cast<size_t>(dropIdx)].active = false;
        leaves.erase(std::remove(leaves.begin(), leaves.end(), dropIdx), leaves.end());
    }
}

void NestedFractureWorld::applyImpactImpulse(int bodyIdx, const Vec3& worldPoint, const Vec3& impulse) {
    if (bodyIdx < 0 || bodyIdx >= static_cast<int>(bodies_.size())) return;
    auto& b = bodies_[static_cast<size_t>(bodyIdx)];
    if (!b.active) return;

    b.sleeping = false;
    b.sleepCounter = 0;
    const double impMag = impulse.len();
    if (!b.childNodeIds.empty() && impMag >= b.breakImpulseThreshold) {
        unbindBody(bodyIdx, worldPoint, impulse);
    } else {
        b.vel += impulse / std::max(0.05, b.mass);
        const Vec3 r = worldPoint - b.pos;
        const Vec3 dTau = cross3(r, impulse);
        b.omega.x += dTau.x / std::max(1e-3, b.inertiaDiag.x);
        b.omega.y += dTau.y / std::max(1e-3, b.inertiaDiag.y);
        b.omega.z += dTau.z / std::max(1e-3, b.inertiaDiag.z);
    }
}

void NestedFractureWorld::step(double dt) {
    ++stepCount_;
    // 1. Advance projectile & test impact against active bodies' convex hull proxies
    if (projectile_.active) {
        projectile_.vel.y -= cfg_.gravity * 0.25 * dt; // fast flat-trajectory cannonball
        projectile_.pos += projectile_.vel * dt;
        if (projectile_.pos.y < projectile_.radius) {
            projectile_.pos.y = projectile_.radius;
            projectile_.vel.y = -0.35 * projectile_.vel.y;
            projectile_.vel.x *= 0.85;
            projectile_.vel.z *= 0.85;
        }

        const int bodyCount = static_cast<int>(bodies_.size());
        for (int i = 0; i < bodyCount; ++i) {
            auto& b = bodies_[static_cast<size_t>(i)];
            if (!b.active) continue;
            const Vec3 d = projectile_.pos - b.pos;
            const double sumR = projectile_.radius + b.proxy.boundingRadius;
            if (d.lenSq() < sumR * sumR) {
                const Vec3 relV = projectile_.vel - b.vel;
                Vec3 n = (d.lenSq() > 1e-8) ? d.normalized() : Vec3{-1.0, 0.0, 0.0};
                const double vn = relV.dot(n);
                if (vn < 0.0) {
                    const double j = -(1.25 * vn) / (1.0 / projectile_.mass + 1.0 / b.mass);
                    const Vec3 impulse = n * (-j); // impulse onto fracture body
                    const Vec3 contactPt = b.pos + n * b.proxy.boundingRadius;
                    projectile_.vel += n * (j / projectile_.mass);
                    applyImpactImpulse(i, contactPt, impulse);
                    break;
                }
            }
        }
    }

    // 2. Integrate active bodies, ground contact via convex hull proxy vertices, and sleeping
    for (auto& b : bodies_) {
        if (!b.active || b.sleeping) continue;

        b.vel.y -= cfg_.gravity * dt;
        b.pos += b.vel * dt;

        const Quat wq{0.0, b.omega.x, b.omega.y, b.omega.z};
        const Quat dq = wq * b.rot;
        b.rot.w += 0.5 * dt * dq.w;
        b.rot.x += 0.5 * dt * dq.x;
        b.rot.y += 0.5 * dt * dq.y;
        b.rot.z += 0.5 * dt * dq.z;
        b.rot = b.rot.normalized();

        // Ground collision using convex hull proxy vertices
        double lowestY = 1e9;
        Vec3 lowestPt = b.pos;
        for (const auto& lv : b.proxy.vertices) {
            const Vec3 wv = b.pos + b.rot.rotate(lv);
            if (wv.y < lowestY) { lowestY = wv.y; lowestPt = wv; }
        }
        if (lowestY < 0.0) {
            const double pen = -lowestY;
            b.pos.y += pen; // position projection eliminates ground penetration
            if (b.vel.y < 0.0) b.vel.y = -0.22 * b.vel.y;
            if (std::abs(b.vel.y) < 0.15) b.vel.y = 0.0;
            // Ground friction & rotational damping
            b.vel.x *= 0.86;
            b.vel.z *= 0.86;
            const Vec3 r = lowestPt - b.pos;
            b.omega += cross3(r, Vec3{-b.vel.x * 0.12, 0.0, -b.vel.z * 0.12});
            b.omega = b.omega * 0.84;
        }

        // Verify post-projection penetration
        double postMinY = 1e9;
        for (const auto& lv : b.proxy.vertices) {
            postMinY = std::min(postMinY, (b.pos + b.rot.rotate(lv)).y);
        }
        if (postMinY < 0.0) maxGroundPen_ = std::max(maxGroundPen_, -postMinY);

        // Air damping & low-speed rapid sleeping
        b.vel = b.vel * 0.996;
        b.omega = b.omega * 0.985;
        if (b.vel.len() < cfg_.sleepSpeedThreshold && b.omega.len() < cfg_.sleepSpeedThreshold * 1.5 && lowestY <= 0.02) {
            b.sleepCounter++;
            if (b.sleepCounter >= 25) {
                b.sleeping = true;
                b.vel = {0.0, 0.0, 0.0};
                b.omega = {0.0, 0.0, 0.0};
            }
        } else {
            b.sleepCounter = 0;
        }
    }

    // 3. Lightweight sphere-proxy separation between active bodies
    const size_t nb = bodies_.size();
    for (size_t i = 0; i < nb; ++i) {
        if (!bodies_[i].active) continue;
        for (size_t j = i + 1; j < nb; ++j) {
            if (!bodies_[j].active) continue;
            if (bodies_[i].sleeping && bodies_[j].sleeping) continue;
            const Vec3 d = bodies_[j].pos - bodies_[i].pos;
            const double minD = 0.72 * (bodies_[i].proxy.boundingRadius + bodies_[j].proxy.boundingRadius);
            const double d2 = d.lenSq();
            if (d2 > 1e-8 && d2 < minD * minD) {
                const double dist = std::sqrt(d2);
                const Vec3 n = d / dist;
                const double corr = 0.35 * (minD - dist);
                bodies_[i].pos -= n * corr;
                bodies_[j].pos += n * corr;
                const double vn = (bodies_[j].vel - bodies_[i].vel).dot(n);
                if (vn < 0.0) {
                    const double jImp = -0.55 * vn / (1.0 / bodies_[i].mass + 1.0 / bodies_[j].mass);
                    bodies_[i].vel -= n * (jImp / bodies_[i].mass);
                    bodies_[j].vel += n * (jImp / bodies_[j].mass);
                }
            }
        }
    }
}

int NestedFractureWorld::activeBodyCount() const {
    int c = 0;
    for (const auto& b : bodies_) if (b.active) c++;
    return c;
}

int NestedFractureWorld::activeLeafCount() const {
    int c = 0;
    for (const auto& b : bodies_) if (b.active && b.level == 2) c++;
    return c;
}

int NestedFractureWorld::sleepingBodyCount() const {
    int c = 0;
    for (const auto& b : bodies_) if (b.active && b.sleeping) c++;
    return c;
}

double NestedFractureWorld::totalShardVolume() const {
    double v = 0.0;
    for (const auto& s : shards_) v += s.volume;
    return v;
}

bool NestedFractureWorld::isFinite() const {
    for (const auto& b : bodies_) {
        if (!b.active) continue;
        if (!std::isfinite(b.pos.x) || !std::isfinite(b.pos.y) || !std::isfinite(b.pos.z) ||
            !std::isfinite(b.vel.x) || !std::isfinite(b.vel.y) || !std::isfinite(b.vel.z)) {
            return false;
        }
    }
    return true;
}

} // namespace mphys
