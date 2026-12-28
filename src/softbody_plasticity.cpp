// Ported from Physika v0.4.0 (35bc9d1) engine/solvers/deformable/solid_plastic.h and plastic.h.
// Physika engine: MIT OR Apache-2.0.
#include "mphys/softbody_plasticity.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mphys {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

bool finite3(const Mat3& a) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            if (!std::isfinite(a.m[i][j])) return false;
    return true;
}

double effectiveHardening(const SoftBodyPlasticityParams& p) {
    double h = (std::isfinite(p.hardening) && p.hardening > 0.0) ? p.hardening : 0.0;
    const double r = p.plasticityRatio;
    if (std::isfinite(r) && r > 0.0 && r < 1.0) h += 1.0 / r - 1.0;
    else if (!(r > 0.0)) h = kInf; // zero plasticity ratio: no plastic flow
    return h;
}

// One-sided Jacobi SVD of F: rotates columns of F and accumulates V (F = U S V^T).
void jacobiSvd(Mat3& f, Mat3& v) {
    v = Mat3::identity();
    auto dotCol = [&](int i, int j) {
        double s = 0.0;
        for (int k = 0; k < 3; ++k) s += f.m[k][i] * f.m[k][j];
        return s;
    };
    for (int sweep = 0; sweep < 16; ++sweep) {
        bool done = true;
        for (int i = 0; i < 2; ++i) {
            for (int j = i + 1; j < 3; ++j) {
                const double a = dotCol(i, i), b = dotCol(j, j), c = dotCol(i, j);
                if (std::abs(c) <= 1e-15 * std::sqrt(a * b)) continue;
                done = false;
                const double tau = (b - a) / (2.0 * c);
                const double t = std::copysign(1.0, tau) / (std::abs(tau) + std::hypot(1.0, tau));
                const double cs = 1.0 / std::sqrt(1.0 + t * t), sn = t * cs;
                for (Mat3* m : {&f, &v}) {
                    for (int k = 0; k < 3; ++k) {
                        const double x = m->m[k][i], y = m->m[k][j];
                        m->m[k][i] = cs * x - sn * y;
                        m->m[k][j] = sn * x + cs * y;
                    }
                }
            }
        }
        if (done) break;
    }
}

void henckyDeviatoric(const Mat3& rotated, double e[3], double& equivalent) {
    double mean = 0.0;
    for (int i = 0; i < 3; ++i) {
        double s2 = 0.0;
        for (int k = 0; k < 3; ++k) s2 += rotated.m[k][i] * rotated.m[k][i];
        e[i] = 0.5 * std::log(s2);
        mean += e[i] / 3.0;
    }
    double norm = 0.0;
    for (int i = 0; i < 3; ++i) {
        e[i] -= mean;
        norm += e[i] * e[i];
    }
    equivalent = std::sqrt(2.0 * norm / 3.0);
}

} // namespace

double det3(const Mat3& a) {
    return a.m[0][0] * (a.m[1][1] * a.m[2][2] - a.m[1][2] * a.m[2][1]) -
           a.m[0][1] * (a.m[1][0] * a.m[2][2] - a.m[1][2] * a.m[2][0]) +
           a.m[0][2] * (a.m[1][0] * a.m[2][1] - a.m[1][1] * a.m[2][0]);
}

bool invert3(const Mat3& a, Mat3& out) {
    const double d = det3(a);
    if (!std::isfinite(d) || d == 0.0) return false;
    const double inv = 1.0 / d;
    Mat3 r;
    r.m[0][0] = (a.m[1][1] * a.m[2][2] - a.m[1][2] * a.m[2][1]) * inv;
    r.m[0][1] = (a.m[0][2] * a.m[2][1] - a.m[0][1] * a.m[2][2]) * inv;
    r.m[0][2] = (a.m[0][1] * a.m[1][2] - a.m[0][2] * a.m[1][1]) * inv;
    r.m[1][0] = (a.m[1][2] * a.m[2][0] - a.m[1][0] * a.m[2][2]) * inv;
    r.m[1][1] = (a.m[0][0] * a.m[2][2] - a.m[0][2] * a.m[2][0]) * inv;
    r.m[1][2] = (a.m[0][2] * a.m[1][0] - a.m[0][0] * a.m[1][2]) * inv;
    r.m[2][0] = (a.m[1][0] * a.m[2][1] - a.m[1][1] * a.m[2][0]) * inv;
    r.m[2][1] = (a.m[0][1] * a.m[2][0] - a.m[0][0] * a.m[2][1]) * inv;
    r.m[2][2] = (a.m[0][0] * a.m[1][1] - a.m[0][1] * a.m[1][0]) * inv;
    if (!finite3(r)) return false;
    out = r;
    return true;
}

double deviatoricInvariantBound(const Mat3& fe) {
    if (!finite3(fe)) return kInf;
    const Mat3 c = fe.transposed() * fe;
    const double a = c.m[0][0], b = c.m[1][1], cc = c.m[2][2];
    const double x = c.m[0][1], y = c.m[0][2], z = c.m[1][2];
    const double trace = a + b + cc;
    const double adj = a * b + b * cc + cc * a - x * x - y * y - z * z;
    const double det = det3(c);
    if (!(det > 0.0) || !(trace > 0.0)) return kInf;
    const double bound = trace * adj / det - 9.0;
    return std::isfinite(bound) ? std::max(bound, 0.0) : kInf;
}

double equivalentDeviatoricHencky(const Mat3& fe) {
    if (!finite3(fe)) return kInf;
    Mat3 f = fe, v;
    jacobiSvd(f, v);
    double e[3], eq = 0.0;
    henckyDeviatoric(f, e, eq);
    return eq;
}

PlasticFlowResult plasticFlowMetric(Mat3& inverseRest, const Mat3& edges, double& history,
                                    const SoftBodyPlasticityParams& params,
                                    double* evaluatedEquivalent) {
    if (!finite3(inverseRest) || !finite3(edges) || !std::isfinite(history))
        return PlasticFlowResult::Degenerate;

    const Mat3 fe = edges * inverseRest;
    if (!finite3(fe)) return PlasticFlowResult::Degenerate;
    const double detF = det3(fe);
    // Inverted or collapsed elastic map: leave the plastic state untouched.
    if (!(detF > 1e-6)) return PlasticFlowResult::Degenerate;

    const Mat3 c = fe.transposed() * fe;
    const double a = c.m[0][0], b = c.m[1][1], cc = c.m[2][2];
    const double x = c.m[0][1], y = c.m[0][2], z = c.m[1][2];
    const double trace = a + b + cc;
    const double adj = a * b + b * cc + cc * a - x * x - y * y - z * z;
    const double determinant = a * (b * cc - z * z) + x * (2.0 * y * z - cc * x) - b * y * y;

    const double h = effectiveHardening(params);
    const double yield = (std::isfinite(params.yieldThreshold) && params.yieldThreshold > 0.0)
                             ? params.yieldThreshold : 0.0;
    const double hist = std::max(history, 0.0);
    const bool capped = params.maxPlasticStrain > 0.0 && hist >= params.maxPlasticStrain;
    const bool noFlow = capped || std::isinf(h);
    const double limit = noFlow ? kInf : yield + h * hist;

    // Fast screen: certify an elastic step before computing principal directions.
    // The 1e-10 roundoff margin only applies when the yield surface is above zero.
    const double margin = limit > 0.0 ? 1e-10 : 0.0;
    if (noFlow) {
        if (determinant > 0.01 * trace * trace * trace) return PlasticFlowResult::Screened;
    } else if (determinant > 0.01 * trace * trace * trace &&
               trace * adj < (9.0 + 18.0 * limit * limit - margin) * determinant) {
        return PlasticFlowResult::Screened;
    }
    // Near-singular C that is not inverted: still evaluate, but guard logs below.

    Mat3 f = fe, v;
    jacobiSvd(f, v);
    double e[3], equivalent = 0.0;
    henckyDeviatoric(f, e, equivalent);
    if (evaluatedEquivalent) *evaluatedEquivalent = equivalent;
    if (!std::isfinite(equivalent)) return PlasticFlowResult::Degenerate;
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(e[i])) return PlasticFlowResult::Degenerate;

    // Scalar rate-independent return mapping (Physika PlasticState::advance), set = 0 per call.
    const double trial = equivalent;
    double increment = 0.0;
    if (std::isfinite(limit)) {
        const double excess = std::abs(trial) - limit;
        if (excess > 0.0) {
            increment = std::isinf(h) ? 0.0 : excess / (1.0 + h);
            if (params.maxPlasticStrain > 0.0)
                increment = std::min(increment, std::max(0.0, params.maxPlasticStrain - hist));
        }
    }
    if (!(increment > 0.0) || !(equivalent > 0.0)) return PlasticFlowResult::Elastic;

    // P = V diag(exp(-delta_k)) V^T, delta_k = increment * e_k / equivalent; sum e_k = 0 => det P = 1.
    double scale[3];
    for (int k = 0; k < 3; ++k) {
        scale[k] = std::exp(-increment * e[k] / equivalent);
        if (!std::isfinite(scale[k]) || !(scale[k] > 0.0)) return PlasticFlowResult::Degenerate;
    }
    // Remove roundoff drift of the determinant (cube-root renormalisation keeps prod = 1).
    const double prod = scale[0] * scale[1] * scale[2];
    if (std::isfinite(prod) && prod > 0.0) {
        const double g = std::cbrt(prod);
        for (int k = 0; k < 3; ++k) scale[k] /= g;
    }
    Mat3 p = Mat3::identity();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += v.m[i][k] * v.m[j][k] * scale[k];
            p.m[i][j] = s;
        }
    // Right-multiply: F_e = Ds * M, so M <- M P gives F_e <- F_e P (P acts in the elastic material frame V).
    const Mat3 next = inverseRest * p;
    if (!finite3(next)) return PlasticFlowResult::Degenerate;
    const double dNext = det3(next);
    if (!std::isfinite(dNext) || dNext == 0.0) return PlasticFlowResult::Degenerate;

    inverseRest = next;
    history = hist + increment;
    return PlasticFlowResult::Yielded;
}

} // namespace mphys
