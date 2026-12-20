#include "mphys/integrators.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

double oscillatorEnergy(const OscillatorState& s, const OscillatorParams& p) {
    return 0.5 * p.mass * s.v * s.v + 0.5 * p.stiffness * s.x * s.x;
}

double oscillatorExactX(double x0, double v0, const OscillatorParams& p, double t) {
    double omega = std::sqrt(p.stiffness / p.mass);
    return x0 * std::cos(omega * t) + (v0 / omega) * std::sin(omega * t);
}

OscillatorState stepOscillator(IntegratorType type,
                               const OscillatorState& s,
                               const OscillatorParams& p,
                               double dt) {
    OscillatorState next = s;
    const double invM = 1.0 / p.mass;

    switch (type) {
        case IntegratorType::ExplicitEuler: {
            // x_{n+1} = x_n + h * v_n
            // v_{n+1} = v_n + h * (-k*x_n - c*v_n) / m
            double a = (-p.stiffness * s.x - p.damping * s.v) * invM;
            next.x = s.x + dt * s.v;
            next.v = s.v + dt * a;
            break;
        }
        case IntegratorType::SymplecticEuler: {
            // Semi-implicit Euler: update velocity first, then position with new velocity.
            // Preserves a modified Hamiltonian (symplectic 2-form) when omega * h < 2.
            double a = (-p.stiffness * s.x - p.damping * s.v) * invM;
            next.v = s.v + dt * a;
            next.x = s.x + dt * next.v;
            break;
        }
        case IntegratorType::ImplicitBackwardEuler: {
            // Solve:
            //   x_{n+1} - h * v_{n+1} = x_n
            //   (h*k/m)*x_{n+1} + (1 + h*c/m)*v_{n+1} = v_n
            // Closed-form exact 2x2 linear solve for linear spring-damper:
            //   v_{n+1} = (m * v_n - h * k * x_n) / (m + h * c + h^2 * k)
            //   x_{n+1} = x_n + h * v_{n+1}
            double denom = p.mass + dt * p.damping + dt * dt * p.stiffness;
            next.v = (p.mass * s.v - dt * p.stiffness * s.x) / denom;
            next.x = s.x + dt * next.v;
            break;
        }
    }
    return next;
}

IntegratorTrajectory simulateOscillator(IntegratorType type,
                                        OscillatorState init,
                                        const OscillatorParams& p,
                                        double dt,
                                        int steps) {
    IntegratorTrajectory traj;
    OscillatorState cur = init;
    double e0 = oscillatorEnergy(cur, p);
    traj.initialEnergy = e0;
    traj.minEnergy = e0;
    traj.maxEnergy = e0;
    double prevE = e0;

    for (int i = 1; i <= steps; ++i) {
        cur = stepOscillator(type, cur, p, dt);
        if (!std::isfinite(cur.x) || !std::isfinite(cur.v)) {
            traj.finite = false;
            break;
        }
        double e = oscillatorEnergy(cur, p);
        traj.minEnergy = std::min(traj.minEnergy, e);
        traj.maxEnergy = std::max(traj.maxEnergy, e);
        if (e < prevE - 1e-12) traj.monotonicIncrease = false;
        if (e > prevE + 1e-12) traj.monotonicDecrease = false;
        prevE = e;

        double exact = oscillatorExactX(init.x, init.v, p, dt * static_cast<double>(i));
        traj.maxPosErrorVsExact = std::max(traj.maxPosErrorVsExact, std::abs(cur.x - exact));
    }
    traj.finalEnergy = prevE;
    return traj;
}

} // namespace mphys
