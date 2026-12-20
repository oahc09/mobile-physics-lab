#pragma once

#include <vector>

namespace mphys {

enum class IntegratorType {
    ExplicitEuler,
    SymplecticEuler,
    ImplicitBackwardEuler
};

struct OscillatorState {
    double x = 1.0;
    double v = 0.0;
};

struct OscillatorParams {
    double mass = 1.0;
    double stiffness = 100.0; // omega = sqrt(k / m)
    double damping = 0.0;
};

struct IntegratorTrajectory {
    double initialEnergy = 0.0;
    double finalEnergy = 0.0;
    double minEnergy = 0.0;
    double maxEnergy = 0.0;
    bool monotonicIncrease = true;
    bool monotonicDecrease = true;
    bool finite = true;
    double maxPosErrorVsExact = 0.0;
};

double oscillatorEnergy(const OscillatorState& s, const OscillatorParams& p);
double oscillatorExactX(double x0, double v0, const OscillatorParams& p, double t);

OscillatorState stepOscillator(IntegratorType type,
                               const OscillatorState& s,
                               const OscillatorParams& p,
                               double dt);

IntegratorTrajectory simulateOscillator(IntegratorType type,
                                        OscillatorState init,
                                        const OscillatorParams& p,
                                        double dt,
                                        int steps);

} // namespace mphys
