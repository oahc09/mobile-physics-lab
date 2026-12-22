#include "mphys/vehicle_suspension.hpp"
#include <algorithm>
#include <cmath>

namespace mphys {

VehicleSuspensionSim::VehicleSuspensionSim(const VehicleConfig& cfg) : cfg_(cfg) {
    reset();
}

void VehicleSuspensionSim::reset(const Vec3& pos, const Vec3& vel, const Quat& rot) {
    pos_ = pos;
    vel_ = vel;
    rot_ = rot.normalized();
    omega_ = {0.0, 0.0, 0.0};
    wheels_ = {};
    maxPenetration_ = 0.0;
    maxAbsVertAccel_ = 0.0;
}

double VehicleSuspensionSim::roadHeightAt(double x, double z) const {
    (void)z;
    if (cfg_.roadProfile == RoadProfile::Flat) return 0.0;
    double h = 0.0;
    // Three smooth raised speed bumps along +X
    const double centers[3] = {5.0, 12.0, 19.0};
    for (double c : centers) {
        const double d = std::abs(x - c);
        if (d < 1.15) {
            const double t = 0.5 * (1.0 + std::cos(kPi * d / 1.15));
            h = std::max(h, 0.16 * t);
        }
    }
    if (cfg_.roadProfile == RoadProfile::RampAndBumps) {
        if (x > 23.0 && x < 31.0) {
            const double t = (x - 23.0) / 8.0;
            h = std::max(h, 0.65 * std::sin(kPi * t));
        }
    }
    return h;
}

double VehicleSuspensionSim::rollAngleRad() const {
    const Vec3 right = rot_.rotate({0.0, 0.0, 1.0});
    return std::asin(std::clamp(right.y, -1.0, 1.0));
}

double VehicleSuspensionSim::pitchAngleRad() const {
    const Vec3 fwd = rot_.rotate({1.0, 0.0, 0.0});
    return std::asin(std::clamp(fwd.y, -1.0, 1.0));
}

bool VehicleSuspensionSim::isFinite() const {
    return std::isfinite(pos_.x) && std::isfinite(pos_.y) && std::isfinite(pos_.z) &&
           std::isfinite(vel_.x) && std::isfinite(vel_.y) && std::isfinite(vel_.z) &&
           std::isfinite(omega_.x) && std::isfinite(omega_.y) && std::isfinite(omega_.z) &&
           std::abs(pos_.y) < 1e4 && vel_.lenSq() < 1e8;
}

void VehicleSuspensionSim::step(double dt) {
    const int steps = std::max(1, cfg_.substeps);
    const double h = dt / static_cast<double>(steps);
    const double invMass = 1.0 / std::max(1e-6, cfg_.mass);
    const Vec3 invI{
        1.0 / std::max(1e-6, cfg_.inertiaDiag.x),
        1.0 / std::max(1e-6, cfg_.inertiaDiag.y),
        1.0 / std::max(1e-6, cfg_.inertiaDiag.z)
    };

    for (int s = 0; s < steps; ++s) {
        if (!isFinite()) return;

        Vec3 totalForce{0.0, -cfg_.mass * cfg_.gravity, 0.0};
        Vec3 totalTorque{0.0, 0.0, 0.0};

        const Vec3 chassisUp    = rot_.rotate({0.0, 1.0, 0.0}).normalized();
        const Vec3 chassisFwd   = rot_.rotate({1.0, 0.0, 0.0}).normalized();
        const Vec3 chassisRight = rot_.rotate({0.0, 0.0, 1.0}).normalized();

        // 1. Evaluate 4 independent raycast/heightfield suspension struts
        std::array<double, 4> suspForces{0.0, 0.0, 0.0, 0.0};
        for (int i = 0; i < 4; ++i) {
            auto& w = wheels_[static_cast<size_t>(i)];
            const Vec3 rMount = rot_.rotate(cfg_.wheelLocalPos[static_cast<size_t>(i)]);
            w.mountWorld = pos_ + rMount;

            const double groundY = roadHeightAt(w.mountWorld.x, w.mountWorld.z);
            const double maxRay = cfg_.restLength + cfg_.wheelRadius;
            const double distToGround = w.mountWorld.y - groundY;

            if (distToGround < maxRay) {
                w.grounded = true;
                const double rawComp = maxRay - distToGround;
                const double comp = std::min(rawComp, cfg_.maxTravel);
                const Vec3 vMount = vel_ + cross3(omega_, rMount);
                const double compVel = -vMount.y;
                const double damp = (compVel >= 0.0) ? cfg_.bumpDamping : cfg_.reboundDamping;
                double fNormal = cfg_.springStiffness * comp + damp * compVel;
                if (rawComp > cfg_.maxTravel) {
                    // Bump stop progressive stiffness
                    fNormal += 3.0 * cfg_.springStiffness * (rawComp - cfg_.maxTravel);
                }
                fNormal = std::max(0.0, fNormal);
                w.prevCompression = comp;
                w.compression = comp;
                w.suspensionForce = fNormal;
                w.contactWorld = {w.mountWorld.x, groundY, w.mountWorld.z};
                w.wheelCenterWorld = {w.mountWorld.x, groundY + cfg_.wheelRadius, w.mountWorld.z};
                suspForces[static_cast<size_t>(i)] = fNormal;
            } else {
                w.grounded = false;
                w.prevCompression = 0.0;
                w.compression = 0.0;
                w.suspensionForce = 0.0;
                w.contactWorld = w.mountWorld - chassisUp * maxRay;
                w.wheelCenterWorld = w.mountWorld - chassisUp * cfg_.restLength;
            }
        }

        // 2. Anti-Roll Bar lateral load transfer (front axle 0-1, rear axle 2-3)
        if (cfg_.enableAntiRoll) {
            const int axles[2][2] = {{0, 1}, {2, 3}};
            for (const auto& ax : axles) {
                const int L = ax[0], R = ax[1];
                const double diff = wheels_[static_cast<size_t>(L)].compression -
                                    wheels_[static_cast<size_t>(R)].compression;
                const double arbForce = cfg_.antiRollStiffness * diff;
                if (wheels_[static_cast<size_t>(L)].grounded)
                    suspForces[static_cast<size_t>(L)] = std::max(0.0, suspForces[static_cast<size_t>(L)] + arbForce);
                if (wheels_[static_cast<size_t>(R)].grounded)
                    suspForces[static_cast<size_t>(R)] = std::max(0.0, suspForces[static_cast<size_t>(R)] - arbForce);
            }
        }

        // 3. Apply suspension normal forces + simplified Pacejka/Coulomb tire friction
        for (int i = 0; i < 4; ++i) {
            auto& w = wheels_[static_cast<size_t>(i)];
            if (!w.grounded) continue;
            const double fn = suspForces[static_cast<size_t>(i)];
            w.suspensionForce = fn;

            const Vec3 rContact = w.contactWorld - pos_;
            const Vec3 vContact = vel_ + cross3(omega_, rContact);

            // Wheel heading (front wheels 0,1 steer)
            const double steer = (i < 2) ? cfg_.steerAngleRad : 0.0;
            const double cs = std::cos(steer), sn = std::sin(steer);
            Vec3 wheelFwd   = (chassisFwd * cs + chassisRight * sn);
            wheelFwd.y = 0.0;
            wheelFwd = (wheelFwd.lenSq() > 1e-8) ? wheelFwd.normalized() : Vec3{1.0, 0.0, 0.0};
            Vec3 wheelRight = cross3(wheelFwd, Vec3{0.0, 1.0, 0.0}).normalized();

            const double vLong = vContact.dot(wheelFwd);
            const double vLat  = vContact.dot(wheelRight);

            // Simplified Pacejka lateral saturation: Fy = -mu * Fn * tanh(C * slip)
            const double slipDenom = std::max(2.0, std::abs(vLong));
            const double slipAngle = std::atan2(vLat, slipDenom);
            double fLat = -cfg_.tireMu * fn * std::tanh(cfg_.lateralStiffness * slipAngle);

            // Simple cruise speed drive/brake force on all wheels (clamped by Coulomb circle)
            double fLong = 0.0;
            if (cfg_.targetSpeed > 1e-4) {
                fLong = 420.0 * (cfg_.targetSpeed - vLong);
            } else {
                fLong = -180.0 * vLong;
            }
            const double maxFriction = cfg_.tireMu * fn;
            const double fHorizSq = fLong * fLong + fLat * fLat;
            if (fHorizSq > maxFriction * maxFriction && fHorizSq > 1e-12) {
                const double scale = maxFriction / std::sqrt(fHorizSq);
                fLong *= scale;
                fLat *= scale;
            }

            const Vec3 fWheel = Vec3{0.0, fn, 0.0} + wheelFwd * fLong + wheelRight * fLat;
            totalForce  += fWheel;
            totalTorque += cross3(rContact, fWheel);
        }

        // Track vertical acceleration & chassis ground clearance
        const double ay = totalForce.y * invMass;
        maxAbsVertAccel_ = std::max(maxAbsVertAccel_, std::abs(ay));

        // Semi-implicit integration
        vel_ += totalForce * (invMass * h);
        pos_ += vel_ * h;

        const Quat qConj = rot_.conjugate();
        Vec3 omegaBody = qConj.rotate(omega_);
        Vec3 tauBody   = qConj.rotate(totalTorque);
        tauBody.x -= 45.0 * omegaBody.x;
        tauBody.y -= 60.0 * omegaBody.y;
        tauBody.z -= 45.0 * omegaBody.z;

        const Vec3 Iomega{
            cfg_.inertiaDiag.x * omegaBody.x,
            cfg_.inertiaDiag.y * omegaBody.y,
            cfg_.inertiaDiag.z * omegaBody.z
        };
        const Vec3 gyro = cross3(omegaBody, Iomega);
        omegaBody.x += (tauBody.x - gyro.x) * invI.x * h;
        omegaBody.y += (tauBody.y - gyro.y) * invI.y * h;
        omegaBody.z += (tauBody.z - gyro.z) * invI.z * h;
        omega_ = rot_.rotate(omegaBody);

        const Quat wq{0.0, omega_.x, omega_.y, omega_.z};
        const Quat dq = wq * rot_;
        rot_.w += 0.5 * h * dq.w;
        rot_.x += 0.5 * h * dq.x;
        rot_.y += 0.5 * h * dq.y;
        rot_.z += 0.5 * h * dq.z;
        rot_ = rot_.normalized();

        const double chassisBottom = pos_.y - 0.30;
        const double groundCenter  = roadHeightAt(pos_.x, pos_.z);
        if (chassisBottom < groundCenter) {
            maxPenetration_ = std::max(maxPenetration_, groundCenter - chassisBottom);
        }
    }
}

} // namespace mphys
