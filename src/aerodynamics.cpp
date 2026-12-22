#include "mphys/aerodynamics.hpp"
#include "mphys/isosurface.hpp"
#include <algorithm>
#include <cmath>

namespace mphys {

namespace {
double evalCl(double alpha, double stallRad) {
    // Thin-airfoil linear regime (~2*pi*alpha) smoothly blended into post-stall sin(2*alpha)
    const double clLin = 5.4 * alpha;
    const double clPost = 1.15 * std::sin(2.0 * alpha);
    const double absA = std::abs(alpha);
    if (absA <= stallRad) return clLin;
    const double t = std::clamp((absA - stallRad) / 0.22, 0.0, 1.0);
    const double s = t * t * (3.0 - 2.0 * t);
    return clLin * (1.0 - s) + clPost * s;
}

double evalCd(double alpha, double cl, double cd0, double aspectRatio, double oswaldE, double stallRad) {
    const double induced = (cl * cl) / std::max(0.5, kPi * oswaldE * aspectRatio);
    const double cdAttach = cd0 + induced;
    const double absA = std::abs(alpha);
    if (absA <= stallRad) return cdAttach;
    const double t = std::clamp((absA - stallRad) / 0.30, 0.0, 1.0);
    const double s = t * t * (3.0 - 2.0 * t);
    const double cdPlate = cd0 + 1.45 * std::sin(alpha) * std::sin(alpha);
    return cdAttach * (1.0 - s) + cdPlate * s;
}
} // namespace

GliderAeroSim::GliderAeroSim(const GliderAeroConfig& cfg) : cfg_(cfg) {
    // Body frame: +X forward (nose), +Y up, +Z right wing
    // 1. Left main wing (slight dihedral & aft of CG for mild stability)
    AeroSurface leftWing;
    leftWing.localPos     = {-0.04, 0.04, -0.78};
    leftWing.localForward = {1.0, 0.0, 0.0};
    leftWing.localNormal  = Vec3{0.0, 0.996, 0.087}.normalized();
    leftWing.area         = 0.44;
    leftWing.aspectRatio  = 11.0;
    leftWing.oswaldE      = 0.88;
    leftWing.cd0          = 0.016;
    leftWing.zeroLiftAoA  = 0.055;
    leftWing.stallAngleRad = 0.27;

    // 2. Right main wing
    AeroSurface rightWing = leftWing;
    rightWing.localPos    = {-0.04, 0.04, 0.78};
    rightWing.localNormal = Vec3{0.0, 0.996, -0.087}.normalized();

    // 3. Aft horizontal stabilizer (negative decalage provides restoring pitch torque)
    AeroSurface hTail;
    hTail.localPos      = {-1.15, 0.08, 0.0};
    hTail.localForward  = {1.0, 0.0, 0.0};
    hTail.localNormal   = {0.0, 1.0, 0.0};
    hTail.area          = 0.16;
    hTail.aspectRatio   = 5.5;
    hTail.oswaldE       = 0.82;
    hTail.cd0           = 0.018;
    hTail.zeroLiftAoA   = -0.025;
    hTail.stallAngleRad = 0.28;
    hTail.isElevator    = true;

    // 4. Vertical tail fin (directional weathercock yaw stability)
    AeroSurface vTail;
    vTail.localPos      = {-1.18, 0.20, 0.0};
    vTail.localForward  = {1.0, 0.0, 0.0};
    vTail.localNormal   = {0.0, 0.0, 1.0};
    vTail.area          = 0.11;
    vTail.aspectRatio   = 3.5;
    vTail.oswaldE       = 0.80;
    vTail.cd0           = 0.018;
    vTail.zeroLiftAoA   = 0.0;
    vTail.stallAngleRad = 0.30;

    surfaces_ = {leftWing, rightWing, hTail, vTail};
    reset();
}

void GliderAeroSim::reset(const Vec3& pos, const Vec3& vel, const Quat& rot) {
    pos_ = pos;
    vel_ = vel;
    rot_ = rot.normalized();
    omega_ = {0.0, 0.0, 0.0};
    time_ = 0.0;
    lastLift_ = 0.0;
    lastDrag_ = 0.0;
    lastAoA_ = 0.0;
    trail_.clear();
    trail_.push_back(pos_);
}

Vec3 GliderAeroSim::windAt(const Vec3& worldPos, double timeSec) const {
    Vec3 w = cfg_.windVel;
    if (std::abs(cfg_.thermalStrength) > 1e-6 && cfg_.thermalRadius > 1e-4) {
        const double dx = worldPos.x - cfg_.thermalCenter.x;
        const double dz = worldPos.z - cfg_.thermalCenter.z;
        const double r2 = (dx * dx + dz * dz) / (cfg_.thermalRadius * cfg_.thermalRadius);
        const double gauss = std::exp(-r2);
        w.y += cfg_.thermalStrength * gauss;
    }
    if (cfg_.curlTurbulence > 1e-6) {
        w += curlNoise3D(worldPos * 0.12, timeSec * 0.35, 1.0) * cfg_.curlTurbulence;
    }
    return w;
}

double GliderAeroSim::pitchAngleRad() const {
    const Vec3 fwd = rot_.rotate({1.0, 0.0, 0.0});
    return std::asin(std::clamp(fwd.y, -1.0, 1.0));
}

void GliderAeroSim::step(double dt) {
    const int steps = std::max(1, cfg_.substeps);
    const double h = dt / static_cast<double>(steps);
    const double invMass = 1.0 / std::max(1e-6, cfg_.mass);
    const Vec3 invI{
        1.0 / std::max(1e-6, cfg_.inertiaDiag.x),
        1.0 / std::max(1e-6, cfg_.inertiaDiag.y),
        1.0 / std::max(1e-6, cfg_.inertiaDiag.z)
    };
    const double trimRad = cfg_.pitchTrimDeg * (kPi / 180.0);

    for (int s = 0; s < steps; ++s) {
        Vec3 totalForce{0.0, -cfg_.mass * cfg_.gravity, 0.0};
        Vec3 totalTorque{0.0, 0.0, 0.0};
        double stepLift = 0.0;
        double stepDrag = 0.0;
        double mainAoA = 0.0;
        int mainCount = 0;

        for (const auto& surf : surfaces_) {
            const Vec3 rWorld = rot_.rotate(surf.localPos);
            const Vec3 pWorld = pos_ + rWorld;
            const Vec3 vPoint = vel_ + cross3(omega_, rWorld);
            const Vec3 vWind  = windAt(pWorld, time_);
            const Vec3 vRel   = vPoint - vWind; // velocity of wing relative to air

            const double speedSq = vRel.lenSq();
            if (speedSq < 1e-8) continue;
            const double speed = std::sqrt(speedSq);
            const Vec3 vDir = vRel / speed;

            const Vec3 fwdW = rot_.rotate(surf.localForward).normalized();
            const Vec3 nrmW = rot_.rotate(surf.localNormal).normalized();

            // Flow relative to airfoil: air arrives along -vRel
            const double vc = vRel.dot(fwdW);
            const double vn = vRel.dot(nrmW);
            const double extraTrim = surf.isElevator ? trimRad : 0.0;
            const double alpha = std::atan2(-vn, std::max(0.05, std::abs(vc))) + surf.zeroLiftAoA + extraTrim;

            const double cl = evalCl(alpha, surf.stallAngleRad);
            const double cd = evalCd(alpha, cl, surf.cd0, surf.aspectRatio, surf.oswaldE, surf.stallAngleRad);

            const double qDyn = 0.5 * cfg_.airDensity * speedSq * surf.area;
            const double liftMag = qDyn * cl;
            const double dragMag = qDyn * cd;

            // Lift direction lies in plane spanned by (vDir, nrmW), perpendicular to vDir
            Vec3 liftDir = nrmW - vDir * nrmW.dot(vDir);
            if (liftDir.lenSq() > 1e-10) {
                liftDir = liftDir.normalized();
            } else {
                liftDir = nrmW;
            }
            const Vec3 dragDir = vDir * (-1.0);
            const Vec3 fSurf = liftDir * liftMag + dragDir * dragMag;

            totalForce  += fSurf;
            totalTorque += cross3(rWorld, fSurf);

            if (!surf.isElevator && surf.localNormal.y > 0.5) {
                stepLift += fSurf.dot(Vec3{0.0, 1.0, 0.0});
                stepDrag += std::abs(dragMag);
                mainAoA  += alpha;
                mainCount++;
            } else {
                stepDrag += std::abs(dragMag);
            }
        }

        // Mild aerodynamic rotational damping in body frame
        const Quat qConj = rot_.conjugate();
        Vec3 omegaBody = qConj.rotate(omega_);
        Vec3 tauBody   = qConj.rotate(totalTorque);
        tauBody.x -= 0.14 * omegaBody.x;
        tauBody.y -= 0.18 * omegaBody.y;
        tauBody.z -= 0.22 * omegaBody.z;

        // Semi-implicit integration
        vel_ += totalForce * (invMass * h);
        pos_ += vel_ * h;

        // Euler rigid rotational equation in body frame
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

        // Quaternion kinematic derivative: dq/dt = 0.5 * (0, omega_world) * q
        const Quat wq{0.0, omega_.x, omega_.y, omega_.z};
        const Quat dq = wq * rot_;
        rot_.w += 0.5 * h * dq.w;
        rot_.x += 0.5 * h * dq.x;
        rot_.y += 0.5 * h * dq.y;
        rot_.z += 0.5 * h * dq.z;
        rot_ = rot_.normalized();

        // Simple ground floor clamp
        if (pos_.y < 0.25) {
            pos_.y = 0.25;
            if (vel_.y < 0.0) vel_.y = 0.0;
            vel_.x *= 0.96;
            vel_.z *= 0.96;
        }

        time_ += h;
        lastLift_ = stepLift;
        lastDrag_ = stepDrag;
        if (mainCount > 0) lastAoA_ = mainAoA / static_cast<double>(mainCount);
    }

    if (trail_.empty() || (pos_ - trail_.back()).lenSq() > 0.04) {
        trail_.push_back(pos_);
        if (trail_.size() > 600) trail_.erase(trail_.begin());
    }
}

} // namespace mphys
