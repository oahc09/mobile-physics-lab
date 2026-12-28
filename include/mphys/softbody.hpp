#pragma once

#include "mphys/math3d.hpp"
#include "mphys/softbody_plasticity.hpp"
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace mphys {

// ============================================================================
// 5.2 Projective Dynamics (Local-Global Solver with Cholesky Prefactorization)
// ============================================================================
struct PDSpring {
    int a = 0;
    int b = 0;
    double restLen = 0.0;
    double weight = 100.0;
};

class ProjectiveDynamicsSim {
public:
    ProjectiveDynamicsSim(const std::vector<Vec3>& initPos,
                          const std::vector<double>& invMass,
                          const std::vector<PDSpring>& springs,
                          double dt,
                          double floorY = 0.0);

    // Run one frame of Local-Global Projective Dynamics
    void step(int localGlobalIters = 10, double gravityY = -9.81);

    const std::vector<Vec3>& positions() const { return pos_; }
    const std::vector<Vec3>& velocities() const { return vel_; }
    double maxSpringStrain() const;
    bool hasNaN() const;

private:
    bool factorizeCholesky();
    void solveCholesky(const std::vector<double>& rhs, std::vector<double>& x) const;

    int n_ = 0;
    double dt_ = 1.0 / 60.0;
    double floorY_ = 0.0;
    std::vector<Vec3> pos_;
    std::vector<Vec3> vel_;
    std::vector<double> invMass_;
    std::vector<double> mass_;
    std::vector<PDSpring> springs_;

    // Dense lower-triangular Cholesky factor L (n_ x n_) of A = M/h^2 + sum w_e S_e^T S_e
    std::vector<double> L_;
};

// ============================================================================
// 5.3 3D Tetrahedral Mesh & Soft Body Solvers (XPBD & VBD)
// ============================================================================
struct Tet4 {
    int v[4] = {0, 0, 0, 0};
    double restVol = 0.0;
};

struct TetEdge {
    int a = 0;
    int b = 0;
    double restLen = 0.0;
};

struct TetMesh3D {
    std::vector<Vec3> restPos;
    std::vector<double> invMass;
    std::vector<Tet4> tets;
    std::vector<TetEdge> edges;
    std::vector<int> surfaceTriangles; // triplets of vertex indices for visualization
};

// Subdivide an (nx x ny x nz) voxel grid into 5-tet-per-cube conforming mesh
TetMesh3D makeTetCubeMesh(int nx, int ny, int nz, double size, const Vec3& origin, double totalMass);

double signedTetVolume(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3);

// --- XPBD 3D Tetrahedral Soft Body (Edge Distance + Signed Volume Constraints) ---
class XPBDTetSoftBody {
public:
    explicit XPBDTetSoftBody(const TetMesh3D& mesh,
                             double edgeCompliance = 1e-4,
                             double volCompliance = 1e-5,
                             double floorY = 0.0);

    void step(double dt, int substeps = 4, int iterations = 4, double gravityY = -9.81);

    const std::vector<Vec3>& positions() const { return pos_; }
    const std::vector<Vec3>& velocities() const { return vel_; }
    // Scripted-scene state access (Physics Gym events). Keep the vertex count unchanged.
    std::vector<Vec3>& mutablePositions() { return pos_; }
    std::vector<Vec3>& mutableVelocities() { return vel_; }
    const TetMesh3D& mesh() const { return mesh_; }
    double minTetDetF() const;
    double totalVolumeRatio() const;
    double centerOfMassY() const;

    // ---- Opt-in coupling hooks. Untouched, step() follows the legacy path exactly. ----
    // Called once per substep after the elastic constraints and before velocities are
    // reconstructed, so position corrections made here become velocity changes.
    using CouplingFn = std::function<void(std::vector<Vec3>& pos, const std::vector<Vec3>& prev, double h)>;
    void setCouplingHook(CouplingFn fn) { coupling_ = std::move(fn); }
    // Optional hook run after every solver iteration except the last, interleaving
    // contact with the elastic constraints.
    void setIterationHook(CouplingFn fn) { iterHook_ = std::move(fn); }
    void setVelocityRetention(double r) { retention_ = r; }
    void setInvMass(int i, double w) { mesh_.invMass[static_cast<size_t>(i)] = w; }

    // ---- Opt-in volume-preserving plasticity (Physika P5). Disabled by default: step() is unchanged. ----
    // Allocates per-tet plastic state once. Edge rest lengths follow the plastic rest shape
    // (averaged over incident tets); tet rest volumes stay at the bind volume (det F_p = 1).
    void enablePlasticity(const SoftBodyPlasticityParams& params = {});
    void disablePlasticity();
    bool plasticityEnabled() const { return plasticityEnabled_; }
    void setPlasticityParams(const SoftBodyPlasticityParams& params) { plasticParams_ = params; }
    const SoftBodyPlasticityParams& plasticityParams() const { return plasticParams_; }
    // Counters of the most recent step().
    const SoftBodyPlasticityStats& plasticityStats() const { return plasticStats_; }
    // Reset plastic rest shape and history to the bind state (keeps allocations).
    void resetPlasticState();
    double maxPlasticDetError() const;      // max |det(F_p) - 1| over tets
    double plasticRestVolumeRatio() const;  // sum of plastic rest volumes / bind volume
    double maxAccumulatedPlasticStrain() const;
    double maxEdgeRestChange() const;

private:
    void applyPlasticFlow();
    void rebuildPlasticEdgeRest();

    TetMesh3D mesh_;
    std::vector<Vec3> pos_;
    std::vector<Vec3> vel_;
    double edgeCompliance_ = 1e-4;
    double volCompliance_ = 1e-5;
    double floorY_ = 0.0;
    double retention_ = 0.9985;
    CouplingFn coupling_;
    CouplingFn iterHook_;

    bool plasticityEnabled_ = false;
    SoftBodyPlasticityParams plasticParams_;
    SoftBodyPlasticityStats plasticStats_;
    std::vector<Vec3> prevScratch_;
    std::vector<Mat3> bindInv_;        // Dm^-1 at bind
    std::vector<Mat3> plasticInv_;     // M = F_p^-1 Dm^-1
    std::vector<double> plasticHistory_;
    std::vector<int> tetEdges_;        // 6 global edge indices per tet: (0,1)(0,2)(0,3)(1,2)(1,3)(2,3)
    std::vector<double> plasticEdgeRest_;
    std::vector<double> edgeAccum_;
    std::vector<int> edgeCount_;
};

// --- VBD 3D Tetrahedral Soft Body (Vertex Block Descent: 3x3 Local Newton + Graph Coloring) ---
class VBDTetSoftBody {
public:
    explicit VBDTetSoftBody(const TetMesh3D& mesh,
                            double edgeStiffness = 1200.0,
                            double volStiffness = 18000.0,
                            double floorY = 0.0);

    void step(double dt, int substeps = 4, int iterations = 6, double gravityY = -9.81);

    const std::vector<Vec3>& positions() const { return pos_; }
    const std::vector<Vec3>& velocities() const { return vel_; }
    // Scripted-scene state access (Physics Gym events). Keep the vertex count unchanged.
    std::vector<Vec3>& mutablePositions() { return pos_; }
    std::vector<Vec3>& mutableVelocities() { return vel_; }
    const TetMesh3D& mesh() const { return mesh_; }
    int colorCount() const { return static_cast<int>(colorGroups_.size()); }
    double minTetDetF() const;
    double totalVolumeRatio() const;
    double centerOfMassY() const;

private:
    void buildAdjacencyAndColors();

    TetMesh3D mesh_;
    std::vector<Vec3> pos_;
    std::vector<Vec3> vel_;
    std::vector<double> mass_;
    double edgeStiffness_ = 1200.0;
    double volStiffness_ = 18000.0;
    double floorY_ = 0.0;

    // Vertex -> incident edges and incident tets
    std::vector<std::vector<int>> vertEdges_;
    std::vector<std::vector<int>> vertTets_;
    std::vector<std::vector<int>> colorGroups_;
};

} // namespace mphys
