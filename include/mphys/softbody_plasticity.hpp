#pragma once

// Physika P5: eigen-free invariant fast screen + volume-preserving deviatoric
// logarithmic plastic return mapping for tetrahedral soft bodies.
//
// Ported to C++17 from Physika v0.4.0 (commit 35bc9d1),
// engine/solvers/deformable/solid_plastic.h and engine/solvers/deformable/plastic.h
// (https://github.com/voyager-so/physika). The Physika engine is dual-licensed under
// the MIT License or the Apache License, Version 2.0, at your option.
//
// Math summary (see solid_plastic.h):
//   F_e = Ds * M,  M = plastic inverse rest basis (M = Dm^-1 at bind).
//   C = F_e^T F_e, eigenvalues a, b, c = squared principal stretches.
//   18 * eps_eq^2 = sum_{pairs} log(a_i/a_j)^2 <= tr(C) tr(adj C) / det(C) - 9 =: I_dev,
//   because |x| <= |sinh x|. Hence I_dev < 18 * limit^2 certifies eps_eq < limit and the
//   element is elastic: the SVD is skipped entirely.
//   Otherwise a one-sided Jacobi SVD gives the Hencky strains; the deviatoric part is
//   returned radially by the scalar law (yield + h * accumulated), and
//   M <- P M with P = V diag(exp(-delta_k)) V^T, prod exp(-delta_k) = 1, so det(F_p) = 1.

#include "mphys/math3d.hpp"
#include <cstdint>

namespace mphys {

// Dimensionless first yield in equivalent (von Mises) Hencky strain. Physika default.
constexpr double kSoftBodyDefaultYield = 0.05;

struct SoftBodyPlasticityParams {
    // Equivalent deviatoric Hencky strain at first yield.
    double yieldThreshold = kSoftBodyDefaultYield;
    // Hardening modulus / elastic modulus (h >= 0). Added to the ratio-derived hardening.
    double hardening = 0.0;
    // Physika "plastic" parameter in (0, 1]: fraction-like plasticity. The hardening
    // contribution is (1 / plasticityRatio - 1); 1 = perfectly plastic (no extra hardening).
    double plasticityRatio = 1.0;
    // Optional cap on the accumulated equivalent plastic strain per element (<= 0: no cap).
    double maxPlasticStrain = 0.0;
};

struct SoftBodyPlasticityStats {
    std::uint64_t fastScreenSkippedCount = 0; // certified elastic by the invariant bound
    std::uint64_t eigendecompCount = 0;       // SVD actually executed
    std::uint64_t yieldedCount = 0;           // elements that received a plastic increment
    std::uint64_t degenerateSkippedCount = 0; // non-finite / inverted / near-singular elements left untouched
};

// Result of one element update.
enum class PlasticFlowResult { Screened, Elastic, Yielded, Degenerate };

// Per-element return mapping on the plastic inverse rest basis M (3x3, row-major m[row][col]).
// edges: current edge matrix, edges.col(k) = x[k+1] - x[0].
// history: accumulated equivalent plastic strain of the element (updated in place).
// evaluatedEquivalent (optional) receives the equivalent deviatoric Hencky strain when the SVD ran.
PlasticFlowResult plasticFlowMetric(Mat3& inverseRest, const Mat3& edges, double& history,
                                    const SoftBodyPlasticityParams& params,
                                    double* evaluatedEquivalent = nullptr);

// Invariant I_dev = tr(C) tr(adj C) / det(C) - 9 of C = F^T F. Returns +inf for degenerate input.
double deviatoricInvariantBound(const Mat3& fe);

// Equivalent deviatoric Hencky strain sqrt(2/3 |dev log U|^2), via SVD (reference evaluation).
double equivalentDeviatoricHencky(const Mat3& fe);

double det3(const Mat3& a);
bool invert3(const Mat3& a, Mat3& out);

} // namespace mphys
