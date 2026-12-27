#include "mphys/bond_fracture.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mphys {

// ============================================================================
// 1. Cross-Section Force + Torque Combined Yield Criteria
// ============================================================================

CrossSectionStress2D evaluateCrossSection2D(const CrossSectionWrench2D& wrenchWorld,
                                            const Vec2& bondNormal,
                                            const CrossSectionStrength2D& strength) {
    CrossSectionStress2D out{};
    Vec2 n = bondNormal.normalized();
    if (n.lenSq() < 1e-12) n = {1.0, 0.0};
    Vec2 t = n.perp();

    Vec2 F{wrenchWorld.fx, wrenchWorld.fy};
    const double fn = F.dot(n);
    const double ft = F.dot(t);
    const double tau = wrenchWorld.tau;

    out.axialForce    = fn;
    out.shearForce    = ft;
    out.bendingMoment = tau;

    const double Nt = std::max(1e-12, strength.tensileLimit);
    const double Nc = strength.compressiveLimit;
    const double Vs = std::max(1e-12, strength.shearLimit);
    const double Mb = std::max(1e-12, strength.effectiveBendingLimit());

    const double rShear = std::abs(ft) / Vs;
    const double rBend  = std::abs(tau) / Mb;
    const double rAxialSigned = (fn >= 0.0) ? (fn / Nt) : (Nc > 0.0 ? (fn / Nc) : 0.0);

    out.axialRatio   = rAxialSigned;
    out.shearRatio   = rShear;
    out.bendingRatio = rBend;

    if (strength.independentLimits) {
        const double rAxialAbs = (fn >= 0.0) ? (fn / Nt) : (Nc > 0.0 ? (-fn / Nc) : 0.0);
        out.yieldRatio = std::max({rAxialAbs, rShear, rBend});
    } else {
        // Extreme tensile fiber combines axial tension (+fn/Nt) and bending (+|tau|/Mb);
        // axial compression (-fn) relieves tensile fiber stress (matches physika's max(0, bend - compression)).
        const double rTensileFiber = std::max(0.0, fn / Nt + rBend);
        // Extreme compressive fiber (when crushing limit Nc > 0 is configured).
        const double rCompFiber = (Nc > 0.0) ? std::max(0.0, (-fn / Nc)) : 0.0;
        const double rNormal = std::max(rTensileFiber, rCompFiber);
        out.yieldRatio = std::sqrt(rNormal * rNormal + rShear * rShear);
    }

    out.exceeded = (out.yieldRatio >= 1.0);
    return out;
}

CrossSectionFrame3D CrossSectionFrame3D::fromNormal(const Vec3& n) {
    CrossSectionFrame3D f;
    f.normal = n.normalized();
    if (f.normal.lenSq() < 1e-12) {
        f.normal = {1.0, 0.0, 0.0};
    }
    Vec3 ref = (std::abs(f.normal.x) < 0.9) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
    f.tangentY = cross3(f.normal, ref).normalized();
    f.tangentZ = cross3(f.normal, f.tangentY).normalized();
    return f;
}

CrossSectionStress3D evaluateCrossSection3D(const CrossSectionWrench3D& wrenchWorld,
                                            const CrossSectionFrame3D& frame,
                                            const CrossSectionStrength3D& strength) {
    CrossSectionStress3D out{};
    const Vec3 n  = frame.normal.normalized();
    const Vec3 ty = frame.tangentY.normalized();
    const Vec3 tz = frame.tangentZ.normalized();

    const double fn = wrenchWorld.force.dot(n);
    const double fy = wrenchWorld.force.dot(ty);
    const double fz = wrenchWorld.force.dot(tz);
    const double tn = wrenchWorld.torque.dot(n);
    const double my = wrenchWorld.torque.dot(ty);
    const double mz = wrenchWorld.torque.dot(tz);

    out.axialForce    = fn;
    out.shearY        = fy;
    out.shearZ        = fz;
    out.torsionMoment = tn;
    out.bendingY      = my;
    out.bendingZ      = mz;

    const double Nt  = std::max(1e-12, strength.tensileLimit);
    const double Nc  = strength.compressiveLimit;
    const double Vy  = std::max(1e-12, strength.shearLimitY);
    const double Vz  = std::max(1e-12, strength.shearLimitZ > 0.0 ? strength.shearLimitZ : Vy);
    const double Tx  = std::max(1e-12, strength.torsionLimit);
    const double Mby = std::max(1e-12, strength.bendingLimitY);
    const double Mbz = std::max(1e-12, strength.bendingLimitZ > 0.0 ? strength.bendingLimitZ : Mby);

    const double rSy = std::abs(fy) / Vy;
    const double rSz = std::abs(fz) / Vz;
    const double rTx = std::abs(tn) / Tx;
    const double rMy = std::abs(my) / Mby;
    const double rMz = std::abs(mz) / Mbz;

    const double rShearCombined = std::sqrt(rSy * rSy + rSz * rSz + rTx * rTx);
    const double rBendCombined  = std::sqrt(rMy * rMy + rMz * rMz);
    const double rAxialSigned   = (fn >= 0.0) ? (fn / Nt) : (Nc > 0.0 ? (fn / Nc) : 0.0);

    out.axialRatio   = rAxialSigned;
    out.shearRatio   = rShearCombined;
    out.bendingRatio = rBendCombined;

    if (strength.independentLimits) {
        const double rAxialAbs = (fn >= 0.0) ? (fn / Nt) : (Nc > 0.0 ? (-fn / Nc) : 0.0);
        out.yieldRatio = std::max({rAxialAbs, rSy, rSz, rTx, rMy, rMz});
    } else {
        const double rTensileFiber = std::max(0.0, fn / Nt + rBendCombined);
        const double rCompFiber    = (Nc > 0.0) ? std::max(0.0, (-fn / Nc)) : 0.0;
        const double rNormal       = std::max(rTensileFiber, rCompFiber);
        out.yieldRatio = std::sqrt(rNormal * rNormal + rShearCombined * rShearCombined);
    }

    out.exceeded = (out.yieldRatio >= 1.0);
    return out;
}

// ============================================================================
// 2. Small-Displacement Equilibrium Matrix Blocks (3-DoF 2D & 6-DoF 3D)
// ============================================================================

EquilibriumBlock3 EquilibriumBlock3::arm(const Vec2& r) {
    EquilibriumBlock3 b;
    b.m[0][0] = 1.0; b.m[0][1] = 0.0; b.m[0][2] = -r.y;
    b.m[1][0] = 0.0; b.m[1][1] = 1.0; b.m[1][2] =  r.x;
    b.m[2][0] = 0.0; b.m[2][1] = 0.0; b.m[2][2] =  1.0;
    return b;
}

EquilibriumBlock3 EquilibriumBlock3::transposed() const {
    EquilibriumBlock3 t;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            t.m[i][j] = m[j][i];
    return t;
}

void EquilibriumBlock3::addProduct(const EquilibriumBlock3& a, const EquilibriumBlock3& b, double sign) {
    for (int i = 0; i < 3; ++i) {
        double row0 = m[i][0];
        double row1 = m[i][1];
        double row2 = m[i][2];
        for (int k = 0; k < 3; ++k) {
            const double s = sign * a.m[i][k];
            row0 += s * b.m[k][0];
            row1 += s * b.m[k][1];
            row2 += s * b.m[k][2];
        }
        m[i][0] = row0;
        m[i][1] = row1;
        m[i][2] = row2;
    }
}

std::array<double, 3> EquilibriumBlock3::apply(const std::array<double, 3>& x) const {
    return {
        m[0][0] * x[0] + m[0][1] * x[1] + m[0][2] * x[2],
        m[1][0] * x[0] + m[1][1] * x[1] + m[1][2] * x[2],
        m[2][0] * x[0] + m[2][1] * x[1] + m[2][2] * x[2]
    };
}

EquilibriumBlock3 EquilibriumBlock3::inverse(double regEps) const {
    EquilibriumBlock3 a = *this;
    EquilibriumBlock3 inv;
    for (int i = 0; i < 3; ++i) inv.m[i][i] = 1.0;

    for (int k = 0; k < 3; ++k) {
        // Project out absent rotational row (coincident anchors with zero rotational stiffness).
        if (k == 2 && std::abs(m[2][2]) <= 0.0) {
            bool absent = true;
            for (int j = 0; j < 3; ++j)
                absent = absent && (m[2][j] == 0.0) && (m[j][2] == 0.0);
            if (absent) {
                inv.m[2][2] = 0.0;
                continue;
            }
        }
        double piv = a.m[k][k];
        if (std::abs(piv) < regEps) {
            piv = (piv >= 0.0) ? regEps : -regEps;
            a.m[k][k] = piv;
        }
        const double scale = 1.0 / piv;
        for (int j = 0; j < 3; ++j) {
            a.m[k][j] *= scale;
            inv.m[k][j] *= scale;
        }
        for (int i = 0; i < 3; ++i) {
            if (i == k) continue;
            const double v = a.m[i][k];
            for (int j = 0; j < 3; ++j) {
                a.m[i][j] -= v * a.m[k][j];
                inv.m[i][j] -= v * inv.m[k][j];
            }
        }
    }
    return inv;
}

EquilibriumBlock6 EquilibriumBlock6::arm(const Vec3& r) {
    EquilibriumBlock6 b;
    for (int i = 0; i < 6; ++i) b.m[i][i] = 1.0;
    const double rv[3] = {r.x, r.y, r.z};
    for (int i = 0; i < 3; ++i) {
        b.m[i][3 + (i + 1) % 3] =  rv[(i + 2) % 3];
        b.m[i][3 + (i + 2) % 3] = -rv[(i + 1) % 3];
    }
    return b;
}

EquilibriumBlock6 EquilibriumBlock6::transposed() const {
    EquilibriumBlock6 t;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            t.m[i][j] = m[j][i];
    return t;
}

void EquilibriumBlock6::addProduct(const EquilibriumBlock6& a, const EquilibriumBlock6& b, double sign) {
    for (int i = 0; i < 6; ++i) {
        double row[6];
        for (int j = 0; j < 6; ++j) row[j] = m[i][j];
        for (int k = 0; k < 6; ++k) {
            const double s = sign * a.m[i][k];
            for (int j = 0; j < 6; ++j) row[j] += s * b.m[k][j];
        }
        for (int j = 0; j < 6; ++j) m[i][j] = row[j];
    }
}

std::array<double, 6> EquilibriumBlock6::apply(const std::array<double, 6>& x) const {
    std::array<double, 6> y{};
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            y[i] += m[i][j] * x[j];
    return y;
}

EquilibriumBlock6 EquilibriumBlock6::inverse(double regEps) const {
    EquilibriumBlock6 a = *this;
    EquilibriumBlock6 inv;
    for (int i = 0; i < 6; ++i) inv.m[i][i] = 1.0;

    for (int k = 0; k < 6; ++k) {
        if (k >= 3 && m[k][k] == 0.0) {
            bool absent = true;
            for (int j = 0; j < 6; ++j)
                absent = absent && (m[k][j] == 0.0) && (m[j][k] == 0.0);
            if (absent) {
                inv.m[k][k] = 0.0;
                continue;
            }
        }
        double piv = a.m[k][k];
        if (std::abs(piv) < regEps) {
            piv = (piv >= 0.0) ? regEps : -regEps;
            a.m[k][k] = piv;
        }
        const double scale = 1.0 / piv;
        for (int j = 0; j < 6; ++j) {
            a.m[k][j] *= scale;
            inv.m[k][j] *= scale;
        }
        for (int i = 0; i < 6; ++i) {
            if (i == k) continue;
            const double v = a.m[i][k];
            for (int j = 0; j < 6; ++j) {
                a.m[i][j] -= v * a.m[k][j];
                inv.m[i][j] -= v * inv.m[k][j];
            }
        }
    }
    return inv;
}

// ============================================================================
// 3. Connected-Graph Local Small-Displacement Equilibrium & Bond Fracture (2D)
// ============================================================================

BondClusterSolver2D::BondClusterSolver2D(const BondFractureConfig& cfg) : cfg_(cfg) {}

void BondClusterSolver2D::reserve(int maxBodies, int maxBonds) {
    const size_t n = static_cast<size_t>(std::max(1, maxBodies));
    const size_t m = static_cast<size_t>(std::max(1, maxBonds));

    nodes_.reserve(n);
    bonds_.reserve(m);

    extForce_.reserve(n);
    extTorque_.reserve(n);
    extImpulse_.reserve(n);
    extAngImpulse_.reserve(n);
    transientWork_.reserve(n);

    adjHead_.reserve(n);
    adjNext_.reserve(2 * m);
    adjBond_.reserve(2 * m);
    compId_.reserve(n);
    bfsQueue_.reserve(n);

    components_.reserve(n);
    compNodes_.reserve(n);
    localIndex_.reserve(n);
    refPos_.reserve(n);
    factoredPos_.reserve(n);
    factoredAngle_.reserve(n);
    tips_.reserve(n);
    coreEdges_.reserve(m);
    factorRows_.reserve(n);
    factorLinks_.reserve(n * std::min<size_t>(n, 32));

    degree_.reserve(n + 1);
    xorEdge_.reserve(n + 1);
    leafQueue_.reserve(n + 1);
    coreMap_.reserve(n + 1);
    coreInvMap_.reserve(n + 1);
    elimFlag_.reserve(n + 1);
    activeDeg_.reserve(n + 1);
    starCols_.reserve(n + 1);

    const size_t denseSide = std::min<size_t>(n, 128);
    nzMask_.reserve(denseSide * denseSide);
    denseA_.reserve(denseSide * denseSide);

    rhs_.reserve(n + 1);
    bondWorldAnchor_.reserve(m);
    bondWorldNormal_.reserve(m);
    bondEffRadius2_.reserve(m);
    events_.reserve(m);
}

void BondClusterSolver2D::clear() {
    nodes_.clear();
    bonds_.clear();
    extForce_.clear();
    extTorque_.clear();
    extImpulse_.clear();
    extAngImpulse_.clear();
    transientWork_.clear();
    events_.clear();
    components_.clear();
    stats_ = {};
    topologyDirty_ = true;
}

void BondClusterSolver2D::ensureNodeCapacity(size_t n) {
    extForce_.resize(n, Vec2{0.0, 0.0});
    extTorque_.resize(n, 0.0);
    extImpulse_.resize(n, Vec2{0.0, 0.0});
    extAngImpulse_.resize(n, 0.0);
    transientWork_.resize(n, 0.0);
    adjHead_.resize(n, -1);
    compId_.resize(n, -1);
    localIndex_.resize(n, -1);
    refPos_.resize(n, Vec2{0.0, 0.0});
    factoredPos_.resize(n, Vec2{0.0, 0.0});
    factoredAngle_.resize(n, 0.0);
}

void BondClusterSolver2D::ensureBondCapacity(size_t m) {
    bondWorldAnchor_.resize(m, Vec2{0.0, 0.0});
    bondWorldNormal_.resize(m, Vec2{1.0, 0.0});
    bondEffRadius2_.resize(m, 0.1);
}

int BondClusterSolver2D::addNode(const BondNode2D& node) {
    const int idx = static_cast<int>(nodes_.size());
    nodes_.push_back(node);
    ensureNodeCapacity(nodes_.size());
    topologyDirty_ = true;
    return idx;
}

void BondClusterSolver2D::setNodesFromRigidBodies(const std::vector<RigidBody2D>& bodies) {
    nodes_.resize(bodies.size());
    for (size_t i = 0; i < bodies.size(); ++i) {
        const auto& b = bodies[i];
        nodes_[i].pos      = {b.x, b.y};
        nodes_[i].angle    = b.th;
        nodes_[i].mass     = b.isStatic ? 0.0 : b.m;
        nodes_[i].inertia  = b.isStatic ? 0.0 : b.I;
        nodes_[i].isStatic = b.isStatic;
    }
    ensureNodeCapacity(nodes_.size());
    topologyDirty_ = true;
}

void BondClusterSolver2D::syncNodesFromRigidBodies(const std::vector<RigidBody2D>& bodies) {
    if (bodies.size() != nodes_.size()) {
        setNodesFromRigidBodies(bodies);
        return;
    }
    bool staticChanged = false;
    for (size_t i = 0; i < bodies.size(); ++i) {
        const auto& b = bodies[i];
        if (nodes_[i].isStatic != b.isStatic) staticChanged = true;
        nodes_[i].pos      = {b.x, b.y};
        nodes_[i].angle    = b.th;
        nodes_[i].mass     = b.isStatic ? 0.0 : b.m;
        nodes_[i].inertia  = b.isStatic ? 0.0 : b.I;
        nodes_[i].isStatic = b.isStatic;
    }
    if (staticChanged) topologyDirty_ = true;
    // Cached block LDL^T factors and refPos_ depend on the bond anchor geometry.
    // Any node pose change beyond tolerance invalidates them; stationary clusters
    // keep hitting the cached path.
    if (!topologyDirty_ && geometryChangedSinceFactorization()) topologyDirty_ = true;
}

int BondClusterSolver2D::addBond(const RigidBond2D& bond) {
    const int idx = static_cast<int>(bonds_.size());
    bonds_.push_back(bond);
    ensureBondCapacity(bonds_.size());
    topologyDirty_ = true;
    return idx;
}

void BondClusterSolver2D::breakBondManual(int bondIdx) {
    if (bondIdx < 0 || bondIdx >= static_cast<int>(bonds_.size())) return;
    if (bonds_[static_cast<size_t>(bondIdx)].live) {
        bonds_[static_cast<size_t>(bondIdx)].live = false;
        topologyDirty_ = true;
    }
}

void BondClusterSolver2D::clearExternalLoads() {
    std::fill(extForce_.begin(), extForce_.end(), Vec2{0.0, 0.0});
    std::fill(extTorque_.begin(), extTorque_.end(), 0.0);
    std::fill(extImpulse_.begin(), extImpulse_.end(), Vec2{0.0, 0.0});
    std::fill(extAngImpulse_.begin(), extAngImpulse_.end(), 0.0);
    std::fill(transientWork_.begin(), transientWork_.end(), 0.0);
}

void BondClusterSolver2D::addGravity(const Vec2& gravity) {
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (nodes_[i].isStatic) continue;
        extForce_[i] += gravity * nodes_[i].mass;
    }
}

void BondClusterSolver2D::addBodyForce(int bodyIdx, const Vec2& force, double torque) {
    if (bodyIdx < 0 || bodyIdx >= static_cast<int>(nodes_.size())) return;
    extForce_[static_cast<size_t>(bodyIdx)] += force;
    extTorque_[static_cast<size_t>(bodyIdx)] += torque;
}

void BondClusterSolver2D::addBodyImpulse(int bodyIdx, const Vec2& impulse, double angularImpulse) {
    if (bodyIdx < 0 || bodyIdx >= static_cast<int>(nodes_.size())) return;
    const size_t idx = static_cast<size_t>(bodyIdx);
    extImpulse_[idx] += impulse;
    extAngImpulse_[idx] += angularImpulse;
    if (!nodes_[idx].isStatic) {
        const double m = std::max(1e-12, nodes_[idx].mass);
        const double I = std::max(1e-12, nodes_[idx].inertia);
        transientWork_[idx] += 0.5 * (impulse.lenSq() / m + (angularImpulse * angularImpulse) / I);
    }
}

int BondClusterSolver2D::liveBondCount() const {
    int count = 0;
    for (const auto& b : bonds_) {
        if (b.live) ++count;
    }
    return count;
}

int BondClusterSolver2D::componentOf(int bodyIdx) const {
    if (bodyIdx < 0 || bodyIdx >= static_cast<int>(compId_.size())) return -1;
    return compId_[static_cast<size_t>(bodyIdx)];
}

void BondClusterSolver2D::applyBreaksToJoints(std::vector<RevoluteJoint2D>& joints) const {
    for (const auto& b : bonds_) {
        if (!b.live && b.jointIndex >= 0 && b.jointIndex < static_cast<int>(joints.size())) {
            joints[static_cast<size_t>(b.jointIndex)].broken = true;
        }
    }
}

void BondClusterSolver2D::computeBondWorldGeometry() {
    const size_t m = bonds_.size();
    for (size_t e = 0; e < m; ++e) {
        const auto& b = bonds_[e];
        Vec2 pA = b.rA;
        Vec2 nWorld = b.localNormalA;
        if (b.bodyA >= 0 && b.bodyA < static_cast<int>(nodes_.size())) {
            const auto& na = nodes_[static_cast<size_t>(b.bodyA)];
            pA = na.pos + rotate2D(na.angle, b.rA);
            nWorld = rotate2D(na.angle, b.localNormalA);
        }
        Vec2 pB = b.rB;
        if (b.bodyB >= 0 && b.bodyB < static_cast<int>(nodes_.size())) {
            const auto& nb = nodes_[static_cast<size_t>(b.bodyB)];
            pB = nb.pos + rotate2D(nb.angle, b.rB);
        }
        bondWorldAnchor_[e] = (pA + pB) * 0.5;
        if (nWorld.lenSq() < 1e-12) {
            Vec2 d = pB - pA;
            nWorld = d.lenSq() > 1e-12 ? d.normalized() : Vec2{1.0, 0.0};
        } else {
            nWorld = nWorld.normalized();
        }
        bondWorldNormal_[e] = nWorld;

        if (b.radius2 > 0.0) {
            bondEffRadius2_[e] = b.radius2;
        } else {
            double r2 = std::numeric_limits<double>::max();
            if (b.bodyA >= 0 && !nodes_[static_cast<size_t>(b.bodyA)].isStatic) {
                const auto& na = nodes_[static_cast<size_t>(b.bodyA)];
                r2 = std::min(r2, na.inertia / std::max(1e-12, na.mass));
            }
            if (b.bodyB >= 0 && !nodes_[static_cast<size_t>(b.bodyB)].isStatic) {
                const auto& nb = nodes_[static_cast<size_t>(b.bodyB)];
                r2 = std::min(r2, nb.inertia / std::max(1e-12, nb.mass));
            }
            if (r2 == std::numeric_limits<double>::max()) r2 = 0.1;
            bondEffRadius2_[e] = std::max(1e-6, r2);
        }
    }
}

void BondClusterSolver2D::rebuildTopologyAndFactors() {
    const int n = static_cast<int>(nodes_.size());
    const int m = static_cast<int>(bonds_.size());

    computeBondWorldGeometry();

    // 1. Build live adjacency lists over dynamic nodes
    adjHead_.assign(static_cast<size_t>(n), -1);
    adjNext_.clear();
    adjBond_.clear();

    auto isDynamic = [&](int idx) -> bool {
        return idx >= 0 && idx < n && !nodes_[static_cast<size_t>(idx)].isStatic;
    };

    for (int e = 0; e < m; ++e) {
        const auto& b = bonds_[static_cast<size_t>(e)];
        if (!b.live) continue;
        if (isDynamic(b.bodyA)) {
            adjNext_.push_back(adjHead_[static_cast<size_t>(b.bodyA)]);
            adjBond_.push_back(e);
            adjHead_[static_cast<size_t>(b.bodyA)] = static_cast<int>(adjBond_.size()) - 1;
        }
        if (isDynamic(b.bodyB) && b.bodyB != b.bodyA) {
            adjNext_.push_back(adjHead_[static_cast<size_t>(b.bodyB)]);
            adjBond_.push_back(e);
            adjHead_[static_cast<size_t>(b.bodyB)] = static_cast<int>(adjBond_.size()) - 1;
        }
    }

    // 2. Partition dynamic nodes into connected components via BFS
    compId_.assign(static_cast<size_t>(n), -1);
    localIndex_.assign(static_cast<size_t>(n), -1);
    components_.clear();
    compNodes_.clear();
    tips_.clear();
    coreEdges_.clear();
    factorRows_.clear();
    factorLinks_.clear();

    int totalPeeled = 0;
    int totalCoreNodes = 0;
    int pinnedCount = 0;
    int freeCount = 0;
    int factorCount = 0;

    for (int start = 0; start < n; ++start) {
        if (!isDynamic(start) || compId_[static_cast<size_t>(start)] != -1) continue;

        const int cid = static_cast<int>(components_.size());
        ComponentCache cc{};
        cc.nodeBegin = static_cast<int>(compNodes_.size());

        bfsQueue_.clear();
        bfsQueue_.push_back(start);
        compId_[static_cast<size_t>(start)] = cid;

        bool pinned = false;
        for (size_t q = 0; q < bfsQueue_.size(); ++q) {
            const int u = bfsQueue_[q];
            const int loc = static_cast<int>(compNodes_.size()) - cc.nodeBegin;
            localIndex_[static_cast<size_t>(u)] = loc;
            compNodes_.push_back(u);

            for (int it = adjHead_[static_cast<size_t>(u)]; it != -1; it = adjNext_[static_cast<size_t>(it)]) {
                const auto& b = bonds_[static_cast<size_t>(adjBond_[static_cast<size_t>(it)])];
                const int other = (b.bodyA == u) ? b.bodyB : b.bodyA;
                if (!isDynamic(other)) {
                    pinned = true;
                } else if (compId_[static_cast<size_t>(other)] == -1) {
                    compId_[static_cast<size_t>(other)] = cid;
                    bfsQueue_.push_back(other);
                }
            }
        }

        cc.nodeEnd = static_cast<int>(compNodes_.size());
        const int compSize = cc.nodeEnd - cc.nodeBegin;
        cc.pinned = pinned;
        // For a free component, fix the last local node as ground reference (D'Alembert removes null modes).
        cc.groundLocal = pinned ? compSize : (compSize - 1);

        if (pinned) ++pinnedCount;
        else ++freeCount;

        auto nodeToLocal = [&](int bodyIdx) -> int {
            if (!isDynamic(bodyIdx)) return cc.groundLocal;
            return localIndex_[static_cast<size_t>(bodyIdx)];
        };

        // 3. Static condensation of degree-1 tree leaves (exact O(n) peeling, no matrix cancellation)
        const int ground = cc.groundLocal;
        degree_.assign(static_cast<size_t>(ground + 1), 0);
        xorEdge_.assign(static_cast<size_t>(ground + 1), 0);
        leafQueue_.clear();

        // Count degrees over unique live bonds touching this component
        for (int idx = cc.nodeBegin; idx < cc.nodeEnd; ++idx) {
            const int u = compNodes_[static_cast<size_t>(idx)];
            for (int it = adjHead_[static_cast<size_t>(u)]; it != -1; it = adjNext_[static_cast<size_t>(it)]) {
                const int e = adjBond_[static_cast<size_t>(it)];
                const auto& b = bonds_[static_cast<size_t>(e)];
                // Process each bond once: when u == bodyA, or bodyA is non-dynamic (so u == bodyB).
                if (b.bodyA != u && isDynamic(b.bodyA)) continue;
                const int la = nodeToLocal(b.bodyA);
                const int lb = nodeToLocal(b.bodyB);
                if (la == lb) continue;
                ++degree_[static_cast<size_t>(la)];
                xorEdge_[static_cast<size_t>(la)] ^= e;
                ++degree_[static_cast<size_t>(lb)];
                xorEdge_[static_cast<size_t>(lb)] ^= e;
            }
        }

        for (int k = 0; k < ground; ++k) {
            if (degree_[static_cast<size_t>(k)] == 1) {
                leafQueue_.push_back(k);
            }
        }

        cc.tipBegin = static_cast<int>(tips_.size());
        for (size_t q = 0; q < leafQueue_.size(); ++q) {
            const int k = leafQueue_[q];
            if (degree_[static_cast<size_t>(k)] != 1) continue;
            const int e = xorEdge_[static_cast<size_t>(k)];
            const int u = compNodes_[static_cast<size_t>(cc.nodeBegin + k)];
            tips_.push_back({u, e});
            degree_[static_cast<size_t>(k)] = 0;
            ++totalPeeled;

            const auto& b = bonds_[static_cast<size_t>(e)];
            const int other = (b.bodyA == u) ? b.bodyB : b.bodyA;
            const int lj = nodeToLocal(other);
            xorEdge_[static_cast<size_t>(lj)] ^= e;
            if (--degree_[static_cast<size_t>(lj)] == 1 && lj != ground) {
                leafQueue_.push_back(lj);
            }
        }
        cc.tipEnd = static_cast<int>(tips_.size());

        // 4. Identify remaining cyclic 2-core nodes & compute stiffness-weighted reference centroids
        coreMap_.assign(static_cast<size_t>(ground + 1), -1);
        coreInvMap_.clear();
        for (int k = 0; k < ground; ++k) {
            const int u = compNodes_[static_cast<size_t>(cc.nodeBegin + k)];
            refPos_[static_cast<size_t>(u)] = nodes_[static_cast<size_t>(u)].pos;
            if (degree_[static_cast<size_t>(k)] == 0) continue;

            coreMap_[static_cast<size_t>(k)] = static_cast<int>(coreInvMap_.size());
            coreInvMap_.push_back(k);

            Vec2 weightedAnchor{0.0, 0.0};
            double weightSum = 0.0;
            for (int it = adjHead_[static_cast<size_t>(u)]; it != -1; it = adjNext_[static_cast<size_t>(it)]) {
                const int e = adjBond_[static_cast<size_t>(it)];
                const auto& b = bonds_[static_cast<size_t>(e)];
                const int other = (b.bodyA == u) ? b.bodyB : b.bodyA;
                const int lj = nodeToLocal(other);
                if (lj != ground && degree_[static_cast<size_t>(lj)] == 0) continue;
                const double w = b.effectiveStiffness();
                weightedAnchor += bondWorldAnchor_[static_cast<size_t>(e)] * w;
                weightSum += w;
            }
            if (weightSum > 0.0) {
                refPos_[static_cast<size_t>(u)] = weightedAnchor / weightSum;
            }
        }

        // Also set refPos for the grounded reference node of a free component if it participates in core
        if (!pinned && compSize > 0) {
            const int gNode = compNodes_[static_cast<size_t>(cc.nodeBegin + ground)];
            refPos_[static_cast<size_t>(gNode)] = nodes_[static_cast<size_t>(gNode)].pos;
        }

        // Collect core edges
        cc.coreEdgeBegin = static_cast<int>(coreEdges_.size());
        for (int idx = cc.nodeBegin; idx < cc.nodeEnd; ++idx) {
            const int u = compNodes_[static_cast<size_t>(idx)];
            for (int it = adjHead_[static_cast<size_t>(u)]; it != -1; it = adjNext_[static_cast<size_t>(it)]) {
                const int e = adjBond_[static_cast<size_t>(it)];
                const auto& b = bonds_[static_cast<size_t>(e)];
                if (b.bodyA != u && isDynamic(b.bodyA)) continue;
                const int la = nodeToLocal(b.bodyA);
                const int lb = nodeToLocal(b.bodyB);
                if (la == lb) continue;
                if ((la != ground && degree_[static_cast<size_t>(la)] == 0) ||
                    (lb != ground && degree_[static_cast<size_t>(lb)] == 0)) {
                    continue;
                }
                coreEdges_.push_back(e);
            }
        }
        cc.coreEdgeEnd = static_cast<int>(coreEdges_.size());

        // 5. Assemble & factor symmetric block stiffness matrix on the cyclic core (zero-alloc flat workspace)
        const int coreN = static_cast<int>(coreInvMap_.size());
        totalCoreNodes += coreN;
        cc.rowBegin = static_cast<int>(factorRows_.size());

        if (coreN > 0) {
            ++factorCount;
            const size_t cN = static_cast<size_t>(coreN);
            nzMask_.assign(cN * cN, 0);
            denseA_.assign(cN * cN, EquilibriumBlock3{});

            auto blockAt = [&](int r, int c) -> EquilibriumBlock3& {
                return denseA_[static_cast<size_t>(r) * cN + static_cast<size_t>(c)];
            };
            auto markNz = [&](int r, int c) {
                nzMask_[static_cast<size_t>(r) * cN + static_cast<size_t>(c)] = 1;
            };

            for (int ei = cc.coreEdgeBegin; ei < cc.coreEdgeEnd; ++ei) {
                const int e = coreEdges_[static_cast<size_t>(ei)];
                const auto& b = bonds_[static_cast<size_t>(e)];
                const int la = nodeToLocal(b.bodyA);
                const int lb = nodeToLocal(b.bodyB);
                const int ca = (la < ground) ? coreMap_[static_cast<size_t>(la)] : -1;
                const int cb = (lb < ground) ? coreMap_[static_cast<size_t>(lb)] : -1;

                const Vec2 anchor = bondWorldAnchor_[static_cast<size_t>(e)];
                const Vec2 ra = (b.bodyA >= 0 && isDynamic(b.bodyA))
                                    ? (anchor - refPos_[static_cast<size_t>(b.bodyA)])
                                    : Vec2{0.0, 0.0};
                const Vec2 rb = (b.bodyB >= 0 && isDynamic(b.bodyB))
                                    ? (anchor - refPos_[static_cast<size_t>(b.bodyB)])
                                    : Vec2{0.0, 0.0};

                const double k = b.effectiveStiffness();
                const double r2 = bondEffRadius2_[static_cast<size_t>(e)];
                const EquilibriumBlock3 Ba = EquilibriumBlock3::arm(ra);
                const EquilibriumBlock3 Bb = EquilibriumBlock3::arm(rb);

                auto addSide = [&](int ci, int cj, const EquilibriumBlock3& P, const EquilibriumBlock3& Q) {
                    if (ci < 0) return;
                    EquilibriumBlock3 PtK = P.transposed();
                    for (int r = 0; r < 3; ++r) {
                        PtK.m[r][0] *= k;
                        PtK.m[r][1] *= k;
                        PtK.m[r][2] *= k * r2;
                    }
                    blockAt(ci, ci).addProduct(PtK, P, 1.0);
                    markNz(ci, ci);
                    if (cj >= 0) {
                        blockAt(ci, cj).addProduct(PtK, Q, -1.0);
                        markNz(ci, cj);
                    }
                };
                addSide(ca, cb, Ba, Bb);
                addSide(cb, ca, Bb, Ba);
            }

            // Minimum-degree static condensation (block LDL^T)
            elimFlag_.assign(cN, 0);
            activeDeg_.assign(cN, 0);
            for (int i = 0; i < coreN; ++i) {
                int deg = 0;
                for (int j = 0; j < coreN; ++j) {
                    if (j != i && nzMask_[static_cast<size_t>(i) * cN + static_cast<size_t>(j)]) {
                        ++deg;
                    }
                }
                activeDeg_[static_cast<size_t>(i)] = deg;
            }

            for (int stepIdx = 0; stepIdx < coreN; ++stepIdx) {
                // Select uneliminated node with smallest active degree
                int piv = -1;
                int bestDeg = std::numeric_limits<int>::max();
                for (int i = 0; i < coreN; ++i) {
                    if (!elimFlag_[static_cast<size_t>(i)] && activeDeg_[static_cast<size_t>(i)] < bestDeg) {
                        bestDeg = activeDeg_[static_cast<size_t>(i)];
                        piv = i;
                    }
                }
                if (piv < 0) break;
                elimFlag_[static_cast<size_t>(piv)] = 1;

                // Gather active off-diagonal neighbors of piv
                starCols_.clear();
                for (int j = 0; j < coreN; ++j) {
                    if (!elimFlag_[static_cast<size_t>(j)] &&
                        nzMask_[static_cast<size_t>(piv) * cN + static_cast<size_t>(j)]) {
                        starCols_.push_back(j);
                    }
                }

                const EquilibriumBlock3 invDiag = blockAt(piv, piv).inverse();
                const int linkBegin = static_cast<int>(factorLinks_.size());
                const int linkEnd = linkBegin + static_cast<int>(starCols_.size());
                factorRows_.push_back({coreInvMap_[static_cast<size_t>(piv)], invDiag, linkBegin, linkEnd});

                // Compute weights W_j = -invDiag * A_{piv, j} and Schur-complement update
                for (int j : starCols_) {
                    EquilibriumBlock3 w;
                    w.addProduct(invDiag, blockAt(piv, j), -1.0);
                    factorLinks_.push_back({coreInvMap_[static_cast<size_t>(j)], w});
                    nzMask_[static_cast<size_t>(j) * cN + static_cast<size_t>(piv)] = 0;
                    --activeDeg_[static_cast<size_t>(j)];
                }

                for (size_t sj = 0; sj < starCols_.size(); ++sj) {
                    const int j = starCols_[sj];
                    const EquilibriumBlock3 wt = factorLinks_[static_cast<size_t>(linkBegin) + sj].weight.transposed();
                    for (int l : starCols_) {
                        blockAt(j, l).addProduct(wt, blockAt(piv, l), 1.0);
                        if (j != l && !nzMask_[static_cast<size_t>(j) * cN + static_cast<size_t>(l)]) {
                            nzMask_[static_cast<size_t>(j) * cN + static_cast<size_t>(l)] = 1;
                            ++activeDeg_[static_cast<size_t>(j)];
                        }
                    }
                }
            }
        }

        cc.rowEnd = static_cast<int>(factorRows_.size());
        components_.push_back(cc);
    }

    stats_.componentCount     = static_cast<int>(components_.size());
    stats_.pinnedComponents   = pinnedCount;
    stats_.freeComponents     = freeCount;
    stats_.liveBondCount      = liveBondCount();
    stats_.peeledLeafCount    = totalPeeled;
    stats_.cyclicCoreNodes    = totalCoreNodes;
    stats_.factorizationsDone = factorCount;
    topologyDirty_            = false;
    snapshotFactoredGeometry();
}

void BondClusterSolver2D::snapshotFactoredGeometry() {
    const size_t n = nodes_.size();
    if (factoredPos_.size() < n) factoredPos_.resize(n, Vec2{0.0, 0.0});
    if (factoredAngle_.size() < n) factoredAngle_.resize(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        factoredPos_[i] = nodes_[i].pos;
        factoredAngle_[i] = nodes_[i].angle;
    }
}

bool BondClusterSolver2D::geometryChangedSinceFactorization() const {
    constexpr double kPosTol = 1e-5;
    constexpr double kAngTol = 1e-5;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const size_t n = nodes_.size();
    if (factoredPos_.size() < n || factoredAngle_.size() < n) return true;
    for (size_t i = 0; i < n; ++i) {
        const double dx = nodes_[i].pos.x - factoredPos_[i].x;
        const double dy = nodes_[i].pos.y - factoredPos_[i].y;
        if (dx * dx + dy * dy > kPosTol * kPosTol) return true;
        double d = std::fabs(nodes_[i].angle - factoredAngle_[i]);
        d = std::fmod(d, kTwoPi);
        if (d > 0.5 * kTwoPi) d = kTwoPi - d;
        if (d > kAngTol) return true;
    }
    return false;
}

void BondClusterSolver2D::solveEquilibriumPass(double dt) {
    const double invDt = (dt > 1e-12) ? (1.0 / dt) : 0.0;
    const int n = static_cast<int>(nodes_.size());

    auto isDynamic = [&](int idx) -> bool {
        return idx >= 0 && idx < n && !nodes_[static_cast<size_t>(idx)].isStatic;
    };

    // Reset wrenches on broken bonds
    for (auto& b : bonds_) {
        if (!b.live) {
            b.lastWrench = {};
            b.lastStress = {};
        }
    }

    for (const auto& cc : components_) {
        const int compSize = cc.nodeEnd - cc.nodeBegin;
        const int ground = cc.groundLocal;
        rhs_.assign(static_cast<size_t>(ground + 1), Vec3Arr{0.0, 0.0, 0.0});

        // 1. Assemble per-node external loads (forces + impulses / dt)
        // For free (unpinned) components, apply D'Alembert inertial relief so uniform
        // gravity and rigid accelerations produce zero spurious internal stress.
        Vec2 aCm{0.0, 0.0};
        double alphaCm = 0.0;
        Vec2 pCm{0.0, 0.0};

        if (!cc.pinned && cfg_.enableInertialRelief && compSize > 0) {
            double totalMass = 0.0;
            for (int idx = cc.nodeBegin; idx < cc.nodeEnd; ++idx) {
                const int u = compNodes_[static_cast<size_t>(idx)];
                totalMass += nodes_[static_cast<size_t>(u)].mass;
                pCm += nodes_[static_cast<size_t>(u)].pos * nodes_[static_cast<size_t>(u)].mass;
            }
            if (totalMass > 1e-12) {
                pCm = pCm / totalMass;
                double totalInertia = 0.0;
                Vec2 totalForce{0.0, 0.0};
                double totalTorque = 0.0;
                for (int idx = cc.nodeBegin; idx < cc.nodeEnd; ++idx) {
                    const int u = compNodes_[static_cast<size_t>(idx)];
                    const auto& nd = nodes_[static_cast<size_t>(u)];
                    const Vec2 r = nd.pos - pCm;
                    totalInertia += nd.inertia + nd.mass * r.lenSq();
                    const Vec2 f = extForce_[static_cast<size_t>(u)] + extImpulse_[static_cast<size_t>(u)] * invDt;
                    const double tau = extTorque_[static_cast<size_t>(u)] + extAngImpulse_[static_cast<size_t>(u)] * invDt;
                    totalForce += f;
                    totalTorque += tau + r.cross(f);
                }
                aCm = totalForce / totalMass;
                alphaCm = (totalInertia > 1e-12) ? (totalTorque / totalInertia) : 0.0;
            }
        }

        for (int idx = cc.nodeBegin; idx < cc.nodeEnd; ++idx) {
            const int u = compNodes_[static_cast<size_t>(idx)];
            const int loc = localIndex_[static_cast<size_t>(u)];
            const auto& nd = nodes_[static_cast<size_t>(u)];
            Vec2 f = extForce_[static_cast<size_t>(u)] + extImpulse_[static_cast<size_t>(u)] * invDt;
            double tau = extTorque_[static_cast<size_t>(u)] + extAngImpulse_[static_cast<size_t>(u)] * invDt;
            if (!cc.pinned && cfg_.enableInertialRelief) {
                const Vec2 r = nd.pos - pCm;
                const Vec2 aNode = aCm + Vec2{-alphaCm * r.y, alphaCm * r.x};
                f -= aNode * nd.mass;
                tau -= nd.inertia * alphaCm;
            }
            rhs_[static_cast<size_t>(loc)] = {f.x, f.y, tau};
        }

        auto nodeToLocal = [&](int bodyIdx) -> int {
            if (!isDynamic(bodyIdx)) return ground;
            return localIndex_[static_cast<size_t>(bodyIdx)];
        };

        // 2. Forward sweep through peeled tree leaves (exact closed-form equilibrium)
        for (int ti = cc.tipBegin; ti < cc.tipEnd; ++ti) {
            const int u = tips_[static_cast<size_t>(ti)].nodeIdx;
            const int e = tips_[static_cast<size_t>(ti)].bondIdx;
            auto& b = bonds_[static_cast<size_t>(e)];
            const int lu = localIndex_[static_cast<size_t>(u)];
            const Vec3Arr& v = rhs_[static_cast<size_t>(lu)];
            const Vec2 f{v[0], v[1]};
            const double tauCom = v[2];
            const Vec2 anchor = bondWorldAnchor_[static_cast<size_t>(e)];
            const double tauAnchor = tauCom + (nodes_[static_cast<size_t>(u)].pos - anchor).cross(f);

            // Sign convention: wrench exerted by body B onto body A at anchor.
            const double sign = (u == b.bodyB) ? 1.0 : -1.0;
            b.lastWrench = {sign * f.x, sign * f.y, sign * tauAnchor};
            b.lastStress = evaluateCrossSection2D(b.lastWrench, bondWorldNormal_[static_cast<size_t>(e)], b.strength);

            const int other = (b.bodyA == u) ? b.bodyB : b.bodyA;
            const int lj = nodeToLocal(other);
            if (lj != ground && isDynamic(other)) {
                const double tauOther = tauCom + (nodes_[static_cast<size_t>(u)].pos - nodes_[static_cast<size_t>(other)].pos).cross(f);
                rhs_[static_cast<size_t>(lj)][0] += f.x;
                rhs_[static_cast<size_t>(lj)][1] += f.y;
                rhs_[static_cast<size_t>(lj)][2] += tauOther;
            }
        }

        // 3. Shift remaining core loads from each node's COM to its stiffness reference centroid
        for (int k = 0; k < ground; ++k) {
            const int u = compNodes_[static_cast<size_t>(cc.nodeBegin + k)];
            auto& v = rhs_[static_cast<size_t>(k)];
            const Vec2 shiftArm = nodes_[static_cast<size_t>(u)].pos - refPos_[static_cast<size_t>(u)];
            v[2] += shiftArm.cross(Vec2{v[0], v[1]});
        }

        // 4. Solve cyclic 2-core using cached block LDL^T factors
        if (cc.rowEnd > cc.rowBegin) {
            for (int r = cc.rowBegin; r < cc.rowEnd; ++r) {
                const auto& row = factorRows_[static_cast<size_t>(r)];
                Vec3Arr& v = rhs_[static_cast<size_t>(row.node)];
                for (int k = row.linkBegin; k < row.linkEnd; ++k) {
                    const auto& l = factorLinks_[static_cast<size_t>(k)];
                    Vec3Arr& y = rhs_[static_cast<size_t>(l.col)];
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j)
                            y[static_cast<size_t>(j)] += v[static_cast<size_t>(i)] * l.weight.m[i][j];
                }
                v = row.invDiag.apply(v);
            }
            rhs_[static_cast<size_t>(ground)] = {0.0, 0.0, 0.0};
            for (int r = cc.rowEnd - 1; r >= cc.rowBegin; --r) {
                const auto& row = factorRows_[static_cast<size_t>(r)];
                for (int k = row.linkBegin; k < row.linkEnd; ++k) {
                    const auto& l = factorLinks_[static_cast<size_t>(k)];
                    const Vec3Arr y = l.weight.apply(rhs_[static_cast<size_t>(l.col)]);
                    for (int j = 0; j < 3; ++j)
                        rhs_[static_cast<size_t>(row.node)][static_cast<size_t>(j)] += y[static_cast<size_t>(j)];
                }
            }
        }

        // 5. Recover exact internal wrenches & cross-section stresses on cyclic core bonds
        for (int ei = cc.coreEdgeBegin; ei < cc.coreEdgeEnd; ++ei) {
            const int e = coreEdges_[static_cast<size_t>(ei)];
            auto& b = bonds_[static_cast<size_t>(e)];
            const Vec2 anchor = bondWorldAnchor_[static_cast<size_t>(e)];

            auto anchorDisp = [&](int bodyIdx) -> Vec3Arr {
                if (!isDynamic(bodyIdx)) return {0.0, 0.0, 0.0};
                const int loc = localIndex_[static_cast<size_t>(bodyIdx)];
                if (loc == ground) return {0.0, 0.0, 0.0};
                const Vec2 r = anchor - refPos_[static_cast<size_t>(bodyIdx)];
                return EquilibriumBlock3::arm(r).apply(rhs_[static_cast<size_t>(loc)]);
            };

            const Vec3Arr ua = anchorDisp(b.bodyA);
            const Vec3Arr ub = anchorDisp(b.bodyB);
            const double k  = b.effectiveStiffness();
            const double r2 = bondEffRadius2_[static_cast<size_t>(e)];

            // Wrench exerted by B onto A: K_e * (B_b u_b - B_a u_a)
            b.lastWrench = {
                k * (ub[0] - ua[0]),
                k * (ub[1] - ua[1]),
                k * r2 * (ub[2] - ua[2])
            };
            b.lastStress = evaluateCrossSection2D(b.lastWrench, bondWorldNormal_[static_cast<size_t>(e)], b.strength);
        }
    }
}

int BondClusterSolver2D::step(double dt) {
    events_.clear();
    stats_.breaksThisStep = 0;
    stats_.factorizationsDone = 0;

    if (nodes_.empty() || bonds_.empty()) {
        stats_.liveBondCount = liveBondCount();
        return 0;
    }

    // Direct writes through node() bypass syncNodesFromRigidBodies, so re-check
    // the factorization snapshot here as well.
    if (!topologyDirty_ && geometryChangedSinceFactorization()) topologyDirty_ = true;

    if (topologyDirty_) {
        rebuildTopologyAndFactors();
    } else {
        computeBondWorldGeometry();
    }

    const int maxBreaks = std::max(1, cfg_.maxBreaksPerStep);
    const int minSteps  = std::max(1, cfg_.minOverloadSteps);
    const double alpha  = clampVal(cfg_.stressSmoothingAlpha, 0.0, 1.0);

    // Track whether each bond's overload counter has already been incremented this step
    // so iterative re-solves within the same step don't double-count consecutive steps.
    bool firstPass = true;

    for (int iter = 0; iter < maxBreaks; ++iter) {
        solveEquilibriumPass(dt);

        int worstBond = -1;
        double worstRatio = 0.0;
        bool worstInstant = false;

        for (size_t e = 0; e < bonds_.size(); ++e) {
            auto& b = bonds_[e];
            if (!b.live) continue;

            const double y = b.lastStress.yieldRatio;
            if (firstPass) {
                b.smoothedYield = (alpha >= 1.0) ? y : (alpha * y + (1.0 - alpha) * b.smoothedYield);
                if (b.lastStress.exceeded) {
                    ++b.overloadSteps;
                } else {
                    b.overloadSteps = 0;
                }
            }

            bool canBreak = false;
            bool isInstant = false;
            if (b.lastStress.exceeded) {
                if (b.overloadSteps >= minSteps || minSteps <= 1) {
                    canBreak = true;
                } else if (cfg_.instantBreakMultiplier > 0.0 && y >= cfg_.instantBreakMultiplier) {
                    double work = 0.0;
                    if (b.bodyA >= 0 && b.bodyA < static_cast<int>(transientWork_.size()))
                        work += transientWork_[static_cast<size_t>(b.bodyA)];
                    if (b.bodyB >= 0 && b.bodyB < static_cast<int>(transientWork_.size()))
                        work += transientWork_[static_cast<size_t>(b.bodyB)];
                    if (cfg_.minFractureWork <= 0.0 || work >= cfg_.minFractureWork) {
                        canBreak = true;
                        isInstant = true;
                    }
                }
            }

            if (canBreak && y > worstRatio) {
                worstRatio = y;
                worstBond = static_cast<int>(e);
                worstInstant = isInstant;
            }
        }

        firstPass = false;

        if (worstBond < 0) break;

        // Break the single highest-stress bond first, then immediately re-partition & re-solve
        // so load redistribution / unloading protects neighboring bonds.
        auto& broken = bonds_[static_cast<size_t>(worstBond)];
        broken.live = false;
        events_.push_back({
            worstBond,
            broken.bodyA,
            broken.bodyB,
            bondWorldAnchor_[static_cast<size_t>(worstBond)],
            bondWorldNormal_[static_cast<size_t>(worstBond)],
            broken.lastWrench,
            broken.lastStress,
            worstInstant
        });
        ++stats_.breaksThisStep;

        const int prevFactors = stats_.factorizationsDone;
        rebuildTopologyAndFactors();
        stats_.factorizationsDone += prevFactors;
    }

    stats_.liveBondCount = liveBondCount();
    return stats_.breaksThisStep;
}

} // namespace mphys
