#pragma once

#include "mphys/math.hpp"
#include "mphys/math3d.hpp"
#include "mphys/rigid_body.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace mphys {

// ============================================================================
// 1. Cross-Section Force + Torque Combined Yield Criteria (2D 3-DoF & 3D 6-DoF)
// ============================================================================

struct CrossSectionStrength2D {
    double tensileLimit     = 100.0; // Axial tension limit N_t (N), > 0
    double compressiveLimit = 500.0; // Axial compression limit N_c (N); <= 0 disables crushing
    double shearLimit       = 80.0;  // In-plane transverse shear limit V_s (N), > 0
    double bendingLimit     = 20.0;  // In-plane bending moment limit M_b (N*m); <= 0 infers from sectionDepth
    double sectionDepth     = 0.0;   // Optional rectangular depth h (m): if bendingLimit <= 0, M_b = N_t * h / 6
    bool   independentLimits = false; // false = coupled ellipsoidal section-stress surface; true = max(ratios)

    double effectiveBendingLimit() const {
        if (bendingLimit > 0.0) return bendingLimit;
        if (sectionDepth > 0.0 && tensileLimit > 0.0) return tensileLimit * sectionDepth / 6.0;
        return tensileLimit;
    }
};

// Wrench acting across a 2D bond cross-section at the bond anchor (world coordinates).
// Convention: wrench exerted by body B onto body A; bondNormal points from A to B.
// Positive axialForce = tension (pulling A and B apart); negative = compression.
struct CrossSectionWrench2D {
    double fx  = 0.0; // N
    double fy  = 0.0; // N
    double tau = 0.0; // N*m (in-plane bending moment about bond anchor)
};

struct CrossSectionStress2D {
    double axialForce    = 0.0; // F_n = F . n (+ tension, - compression)
    double shearForce    = 0.0; // F_t = F . perp(n)
    double bendingMoment = 0.0; // tau
    double axialRatio    = 0.0; // signed: +F_n/N_t or F_n/N_c
    double shearRatio    = 0.0; // |F_t| / V_s
    double bendingRatio  = 0.0; // |tau| / M_b
    double yieldRatio    = 0.0; // >= 1.0 => fracture criterion exceeded
    bool   exceeded      = false;
};

CrossSectionStress2D evaluateCrossSection2D(const CrossSectionWrench2D& wrenchWorld,
                                            const Vec2& bondNormal,
                                            const CrossSectionStrength2D& strength);

// 3D 6-DoF cross-section strength & wrench (ready for 3D rigid bond clusters)
struct CrossSectionStrength3D {
    double tensileLimit      = 100.0; // Axial tension N_t (N)
    double compressiveLimit  = 500.0; // Axial compression N_c (N); <= 0 disables crushing
    double shearLimitY       = 80.0;  // Transverse shear along tangentY (N)
    double shearLimitZ       = 0.0;   // Transverse shear along tangentZ (N); <= 0 => isotropic (= shearLimitY)
    double torsionLimit      = 25.0;  // Axial twisting torque T_x (N*m)
    double bendingLimitY     = 20.0;  // Bending moment about tangentY (N*m)
    double bendingLimitZ     = 0.0;   // Bending moment about tangentZ (N*m); <= 0 => isotropic (= bendingLimitY)
    bool   independentLimits = false;
};

struct CrossSectionWrench3D {
    Vec3 force{0.0, 0.0, 0.0};  // (Fx, Fy, Fz) in world space (N)
    Vec3 torque{0.0, 0.0, 0.0}; // (Tx, Ty, Tz) in world space (N*m)
};

struct CrossSectionFrame3D {
    Vec3 normal{1.0, 0.0, 0.0};   // Bond axial direction (A -> B)
    Vec3 tangentY{0.0, 1.0, 0.0}; // First orthogonal cross-section axis
    Vec3 tangentZ{0.0, 0.0, 1.0}; // Second orthogonal cross-section axis

    static CrossSectionFrame3D fromNormal(const Vec3& n);
};

struct CrossSectionStress3D {
    double axialForce     = 0.0; // F_n (+ tension, - compression)
    double shearY         = 0.0; // F_sy
    double shearZ         = 0.0; // F_sz
    double torsionMoment  = 0.0; // T_n (twisting about normal)
    double bendingY       = 0.0; // M_y
    double bendingZ       = 0.0; // M_z
    double axialRatio     = 0.0;
    double shearRatio     = 0.0; // combined transverse shear + torsion ratio
    double bendingRatio   = 0.0; // combined bending ratio
    double yieldRatio     = 0.0; // >= 1.0 => fracture criterion exceeded
    bool   exceeded       = false;
};

CrossSectionStress3D evaluateCrossSection3D(const CrossSectionWrench3D& wrenchWorld,
                                            const CrossSectionFrame3D& frame,
                                            const CrossSectionStrength3D& strength);

// ============================================================================
// 2. Small-Displacement Equilibrium Matrix Blocks (3-DoF 2D & 6-DoF 3D)
// ============================================================================

struct EquilibriumBlock3 {
    double m[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};

    static EquilibriumBlock3 arm(const Vec2& r);
    EquilibriumBlock3 transposed() const;
    void addProduct(const EquilibriumBlock3& a, const EquilibriumBlock3& b, double sign);
    std::array<double, 3> apply(const std::array<double, 3>& x) const;
    EquilibriumBlock3 inverse(double regEps = 1e-12) const;
};

struct EquilibriumBlock6 {
    double m[6][6] = {};

    static EquilibriumBlock6 arm(const Vec3& r);
    EquilibriumBlock6 transposed() const;
    void addProduct(const EquilibriumBlock6& a, const EquilibriumBlock6& b, double sign);
    std::array<double, 6> apply(const std::array<double, 6>& x) const;
    EquilibriumBlock6 inverse(double regEps = 1e-12) const;
};

// ============================================================================
// 3. Connected-Graph Local Small-Displacement Equilibrium & Bond Fracture (2D)
// ============================================================================

struct BondNode2D {
    Vec2   pos{0.0, 0.0};
    double angle    = 0.0;
    double mass     = 1.0;
    double inertia  = 0.16666666666666666;
    bool   isStatic = false;
};

struct RigidBond2D {
    int    bodyA = -1; // -1 => world static anchor
    int    bodyB = -1; // -1 => world static anchor
    Vec2   rA{0.0, 0.0}; // Local anchor on bodyA (or world pos if bodyA == -1)
    Vec2   rB{0.0, 0.0}; // Local anchor on bodyB (or world pos if bodyB == -1)
    Vec2   localNormalA{1.0, 0.0}; // Unit normal in bodyA's local frame (or world if bodyA == -1)
    CrossSectionStrength2D strength{};

    double stiffness = 0.0; // <= 0 => auto from strength.tensileLimit
    double radius2   = 0.0; // <= 0 => auto from min(I_a/m_a, I_b/m_b)
    int    jointIndex = -1; // Optional link to RevoluteJoint2D index

    // Runtime state
    bool   live           = true;
    int    overloadSteps  = 0;
    double smoothedYield  = 0.0;
    CrossSectionWrench2D lastWrench{};
    CrossSectionStress2D lastStress{};

    double effectiveStiffness() const {
        return stiffness > 0.0 ? stiffness : std::max(1.0, strength.tensileLimit);
    }
};

struct BondFractureConfig {
    // Sustained-load spike immunity: a bond with 1.0 <= yieldRatio < instantBreakMultiplier
    // must remain overloaded for at least minOverloadSteps consecutive steps before snapping.
    int    minOverloadSteps       = 3;

    // Catastrophic impact override: if yieldRatio >= instantBreakMultiplier AND
    // (minFractureWork <= 0 || transientWork >= minFractureWork), break immediately.
    // Set <= 0 to disable instant override (require minOverloadSteps always).
    double instantBreakMultiplier = 4.0;

    // Minimum transient impact work (Joules) required for a single-frame impulse spike
    // to trigger catastrophic instant break. 0 disables work check.
    double minFractureWork        = 0.0;

    // Exponential smoothing factor for stress telemetry (0..1; 1 = no smoothing).
    double stressSmoothingAlpha   = 1.0;

    // Maximum bonds allowed to fracture per step (iterative weakest-bond-first).
    // After each bond breaks, components re-partition & re-solve immediately so
    // unloading protects neighboring bonds from spurious cascade.
    int    maxBreaksPerStep       = 4;

    // Enable D'Alembert inertial relief on free (unpinned) connected components.
    bool   enableInertialRelief   = true;
};

struct BondFractureEvent2D {
    int    bondIndex     = -1;
    int    bodyA         = -1;
    int    bodyB         = -1;
    Vec2   worldAnchor{0.0, 0.0};
    Vec2   worldNormal{1.0, 0.0};
    CrossSectionWrench2D wrench{};
    CrossSectionStress2D stress{};
    bool   instantImpact = false;
};

struct BondClusterStats2D {
    int componentCount     = 0;
    int pinnedComponents   = 0;
    int freeComponents     = 0;
    int liveBondCount      = 0;
    int peeledLeafCount    = 0;
    int cyclicCoreNodes    = 0;
    int factorizationsDone = 0;
    int breaksThisStep     = 0;
};

// Lightweight, zero-heap-allocation-per-step connected-graph equilibrium & fracture solver.
// Call reserve(maxBodies, maxBonds) once before simulation to guarantee zero allocations
// during step().
class BondClusterSolver2D {
public:
    explicit BondClusterSolver2D(const BondFractureConfig& cfg = {});

    // Pre-allocate all internal working buffers (nodes, bonds, adjacency, leaf peeling,
    // sparse/block LDL^T factors, and event queue) for zero hot-path heap allocations.
    void reserve(int maxBodies, int maxBonds);

    void clear();

    void setConfig(const BondFractureConfig& cfg) { cfg_ = cfg; }
    const BondFractureConfig& config() const { return cfg_; }

    // Node management
    int addNode(const BondNode2D& node);
    void setNodesFromRigidBodies(const std::vector<RigidBody2D>& bodies);
    void syncNodesFromRigidBodies(const std::vector<RigidBody2D>& bodies);

    // Bond management
    int addBond(const RigidBond2D& bond);
    void breakBondManual(int bondIdx);
    void invalidateTopology() { topologyDirty_ = true; }

    // Per-step external loads (cleared each step via clearExternalLoads())
    void clearExternalLoads();
    void addGravity(const Vec2& gravity);
    void addBodyForce(int bodyIdx, const Vec2& force, double torque = 0.0);
    void addBodyImpulse(int bodyIdx, const Vec2& impulse, double angularImpulse = 0.0);

    // Run equilibrium solve + cross-section yield check + spike-gated weakest-bond fracture.
    // Returns number of bonds broken during this step.
    int step(double dt);

    // Propagate broken bonds to paired RevoluteJoint2D array (using RigidBond2D::jointIndex).
    void applyBreaksToJoints(std::vector<RevoluteJoint2D>& joints) const;

    // Accessors
    int nodeCount() const { return static_cast<int>(nodes_.size()); }
    int bondCount() const { return static_cast<int>(bonds_.size()); }
    int liveBondCount() const;
    int componentCount() const { return stats_.componentCount; }
    int componentOf(int bodyIdx) const;

    const BondNode2D& node(int i) const { return nodes_[static_cast<size_t>(i)]; }
    BondNode2D& node(int i) { return nodes_[static_cast<size_t>(i)]; }
    const RigidBond2D& bond(int i) const { return bonds_[static_cast<size_t>(i)]; }
    RigidBond2D& bond(int i) { return bonds_[static_cast<size_t>(i)]; }

    const std::vector<BondFractureEvent2D>& lastEvents() const { return events_; }
    const BondClusterStats2D& lastStats() const { return stats_; }

private:
    using Vec3Arr = std::array<double, 3>;

    struct FactorLink {
        int col = 0;
        EquilibriumBlock3 weight{};
    };

    struct FactorRow {
        int node = 0;
        EquilibriumBlock3 invDiag{};
        int linkBegin = 0;
        int linkEnd   = 0;
    };

    struct TipEntry {
        int nodeIdx = -1;
        int bondIdx = -1;
    };

    struct ComponentCache {
        int nodeBegin = 0;
        int nodeEnd   = 0;
        int tipBegin  = 0;
        int tipEnd    = 0;
        int coreEdgeBegin = 0;
        int coreEdgeEnd   = 0;
        int rowBegin  = 0;
        int rowEnd    = 0;
        int groundLocal = 0;
        bool pinned = false;
    };

    BondFractureConfig cfg_{};
    std::vector<BondNode2D> nodes_;
    std::vector<RigidBond2D> bonds_;

    // Per-step external loads (in world coordinates about each body's COM)
    std::vector<Vec2>   extForce_;
    std::vector<double> extTorque_;
    std::vector<Vec2>   extImpulse_;
    std::vector<double> extAngImpulse_;
    std::vector<double> transientWork_;

    // Pre-allocated topology & adjacency buffers (CSR format)
    bool topologyDirty_ = true;
    std::vector<int> adjHead_;
    std::vector<int> adjNext_;
    std::vector<int> adjBond_;
    std::vector<int> compId_;
    std::vector<int> bfsQueue_;

    // Cached component decomposition & block LDL^T factors
    std::vector<ComponentCache> components_;
    std::vector<int> compNodes_;
    std::vector<int> localIndex_;
    std::vector<Vec2> refPos_;
    // Node poses captured when the cached factors were built. Relative body motion
    // changes lever arms, so a pose drift beyond tolerance forces a refactorization.
    std::vector<Vec2> factoredPos_;
    std::vector<double> factoredAngle_;
    std::vector<TipEntry> tips_;
    std::vector<int> coreEdges_;
    std::vector<FactorRow> factorRows_;
    std::vector<FactorLink> factorLinks_;

    // Scratch buffers for leaf peeling & minimum-degree block LDL^T factorization
    std::vector<int> degree_;
    std::vector<int> xorEdge_;
    std::vector<int> leafQueue_;
    std::vector<int> coreMap_;      // localIdx -> compact core index [0..m-1]
    std::vector<int> coreInvMap_;   // compact core index -> localIdx
    std::vector<int> elimFlag_;
    std::vector<int> activeDeg_;
    std::vector<uint8_t> nzMask_;   // m x m sparsity mask
    std::vector<EquilibriumBlock3> denseA_; // m x m pre-allocated block matrix
    std::vector<int> starCols_;

    // Per-step solve RHS / solution scratch
    std::vector<Vec3Arr> rhs_;
    std::vector<Vec2> bondWorldAnchor_;
    std::vector<Vec2> bondWorldNormal_;
    std::vector<double> bondEffRadius2_;

    // Output
    std::vector<BondFractureEvent2D> events_;
    BondClusterStats2D stats_{};

    // Internal helpers
    void ensureNodeCapacity(size_t n);
    void ensureBondCapacity(size_t m);
    void rebuildTopologyAndFactors();
    void snapshotFactoredGeometry();
    bool geometryChangedSinceFactorization() const;
    void solveEquilibriumPass(double dt);
    void computeBondWorldGeometry();
};

} // namespace mphys
