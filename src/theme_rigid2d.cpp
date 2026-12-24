#include "mphys/theme_rigid2d.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

ThemeRigid2DWorld::ThemeRigid2DWorld(const ThemeRigid2DConfig& cfg)
    : cfg_(cfg),
      solver_(cfg.substeps, cfg.solverIters, cfg.softHertz, cfg.softZeta, false),
      filteredGravity_(cfg.initialGravity),
      appliedGravity_(cfg.initialGravity) {
    cfg_.width = std::max(0.5, cfg_.width);
    cfg_.height = std::max(0.5, cfg_.height);
    cfg_.wallThickness = std::max(0.2, cfg_.wallThickness);
    solver_.setGravity(appliedGravity_);
    solver_.setSleepConfig(cfg_.sleep);
    solver_.setUseBroadphase(true);

    bodies_.resize(4);
    scratchContacts_.reserve(8);
    rebuildWalls();
}

void ThemeRigid2DWorld::reserve(size_t maxDynamicBodies, size_t maxAvoidanceRegions) {
    const size_t totalBodies = 4 + maxDynamicBodies + maxAvoidanceRegions;
    bodies_.reserve(totalBodies);
    dynamicIndices_.reserve(maxDynamicBodies);
    dynamicTags_.reserve(maxDynamicBodies);
    avoidanceIndices_.reserve(maxAvoidanceRegions);
    avoidanceRegions_.reserve(maxAvoidanceRegions);
    solver_.reserve(totalBodies, std::max<size_t>(256, totalBodies * 10));
}

void ThemeRigid2DWorld::rebuildWalls() {
    const double w = cfg_.width;
    const double h = cfg_.height;
    const double t = cfg_.wallThickness;
    const double halfT = 0.5 * t;

    // 0: bottom, 1: top, 2: left, 3: right
    bodies_[0] = RigidBody2D::makeBox(w + 2.0 * t, t, 0.0, 0.5 * w, -halfT, 0.0);
    bodies_[1] = RigidBody2D::makeBox(w + 2.0 * t, t, 0.0, 0.5 * w, h + halfT, 0.0);
    bodies_[2] = RigidBody2D::makeBox(t, h + 2.0 * t, 0.0, -halfT, 0.5 * h, 0.0);
    bodies_[3] = RigidBody2D::makeBox(t, h + 2.0 * t, 0.0, w + halfT, 0.5 * h, 0.0);
    for (int i = 0; i < 4; ++i) {
        bodies_[static_cast<size_t>(i)].friction = cfg_.defaultFriction;
        bodies_[static_cast<size_t>(i)].restitution = cfg_.defaultRestitution;
    }
}

int ThemeRigid2DWorld::dynamicToBodyIndex(int dynamicId) const {
    if (dynamicId < 0 || dynamicId >= static_cast<int>(dynamicIndices_.size())) return -1;
    return dynamicIndices_[static_cast<size_t>(dynamicId)];
}

int ThemeRigid2DWorld::addBody(const ThemeBodyDesc& desc) {
    RigidBody2D b;
    const double density = std::max(1e-3, desc.density);
    if (desc.shape == ShapeType2D::Circle) {
        b = RigidBody2D::makeCircle(std::max(0.02, desc.radius), density, desc.x, desc.y, desc.th);
    } else if (desc.shape == ShapeType2D::RoundedRect) {
        b = RigidBody2D::makeRoundedRect(std::max(0.04, desc.width),
                                         std::max(0.04, desc.height),
                                         std::max(0.0, desc.radius),
                                         density, desc.x, desc.y, desc.th);
    } else {
        b = RigidBody2D::makeBox(std::max(0.04, desc.width),
                                 std::max(0.04, desc.height),
                                 density, desc.x, desc.y, desc.th);
    }

    b.friction = (desc.friction >= 0.0) ? desc.friction : cfg_.defaultFriction;
    b.restitution = (desc.restitution >= 0.0) ? desc.restitution : cfg_.defaultRestitution;
    b.linearDamping = cfg_.defaultLinearDamping;
    b.angularDamping = cfg_.defaultAngularDamping;
    b.allowSleep = true;
    b.sleeping = false;
    b.sleepTimer = 0.0;

    const int bodyIdx = static_cast<int>(bodies_.size());
    bodies_.push_back(b);
    const int dynId = static_cast<int>(dynamicIndices_.size());
    dynamicIndices_.push_back(bodyIdx);
    dynamicTags_.push_back(desc.tag);

    notifyWakeIfNeeded();
    return dynId;
}

bool ThemeRigid2DWorld::getBodyTransform(int dynamicId, ThemeBodyTransform& out) const {
    const int idx = dynamicToBodyIndex(dynamicId);
    if (idx < 0) return false;
    const auto& b = bodies_[static_cast<size_t>(idx)];
    out.id = dynamicId;
    out.shape = b.shape;
    out.x = b.x;
    out.y = b.y;
    out.th = b.th;
    out.hx = b.hx;
    out.hy = b.hy;
    out.radius = b.radius;
    out.tag = dynamicTags_[static_cast<size_t>(dynamicId)];
    out.sleeping = b.sleeping;
    return true;
}

int ThemeRigid2DWorld::copyTransforms(ThemeBodyTransform* outBuf, int maxCount) const {
    if (!outBuf || maxCount <= 0) return 0;
    const int count = std::min(maxCount, static_cast<int>(dynamicIndices_.size()));
    for (int i = 0; i < count; ++i) {
        getBodyTransform(i, outBuf[i]);
    }
    return count;
}

void ThemeRigid2DWorld::setBounds(double width, double height) {
    if (!std::isfinite(width) || !std::isfinite(height)) return;
    cfg_.width = std::max(0.5, width);
    cfg_.height = std::max(0.5, height);
    rebuildWalls();
    wakeAll();
    enforceBoundsSafety();
}

int ThemeRigid2DWorld::addAvoidanceRegion(const ThemeAvoidanceRegion& region) {
    ThemeAvoidanceRegion r = region;
    r.halfW = std::max(0.02, r.halfW);
    r.halfH = std::max(0.02, r.halfH);
    r.cornerRadius = clampVal(r.cornerRadius, 0.0, std::min(r.halfW, r.halfH));

    RigidBody2D sb = (r.cornerRadius > 1e-4)
        ? RigidBody2D::makeRoundedRect(2.0 * r.halfW, 2.0 * r.halfH, r.cornerRadius, 0.0, r.cx, r.cy, 0.0)
        : RigidBody2D::makeBox(2.0 * r.halfW, 2.0 * r.halfH, 0.0, r.cx, r.cy, 0.0);
    sb.friction = cfg_.defaultFriction;
    sb.restitution = 0.0;
    if (!r.enabled) {
        sb.x = -1e4;
        sb.y = -1e4;
    }

    const int bodyIdx = static_cast<int>(bodies_.size());
    bodies_.push_back(sb);
    const int regId = static_cast<int>(avoidanceIndices_.size());
    avoidanceIndices_.push_back(bodyIdx);
    avoidanceRegions_.push_back(r);

    if (r.enabled) {
        resolveAvoidanceOverlaps();
        wakeAll();
    }
    return regId;
}

bool ThemeRigid2DWorld::updateAvoidanceRegion(int regionId, double cx, double cy,
                                              double halfW, double halfH, double cornerRadius) {
    if (regionId < 0 || regionId >= static_cast<int>(avoidanceIndices_.size())) return false;
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(halfW) || !std::isfinite(halfH)) {
        return false;
    }
    auto& r = avoidanceRegions_[static_cast<size_t>(regionId)];
    const bool changed = (std::abs(r.cx - cx) > 1e-6 || std::abs(r.cy - cy) > 1e-6 ||
                          std::abs(r.halfW - halfW) > 1e-6 || std::abs(r.halfH - halfH) > 1e-6);
    r.cx = cx;
    r.cy = cy;
    r.halfW = std::max(0.02, halfW);
    r.halfH = std::max(0.02, halfH);
    r.cornerRadius = clampVal(cornerRadius, 0.0, std::min(r.halfW, r.halfH));

    auto& sb = bodies_[static_cast<size_t>(avoidanceIndices_[static_cast<size_t>(regionId)])];
    sb = (r.cornerRadius > 1e-4)
        ? RigidBody2D::makeRoundedRect(2.0 * r.halfW, 2.0 * r.halfH, r.cornerRadius, 0.0, r.cx, r.cy, 0.0)
        : RigidBody2D::makeBox(2.0 * r.halfW, 2.0 * r.halfH, 0.0, r.cx, r.cy, 0.0);
    sb.friction = cfg_.defaultFriction;
    sb.restitution = 0.0;
    if (!r.enabled) {
        sb.x = -1e4;
        sb.y = -1e4;
    }

    if (changed && r.enabled) {
        resolveAvoidanceOverlaps();
        wakeAll();
    }
    return true;
}

bool ThemeRigid2DWorld::setAvoidanceEnabled(int regionId, bool enabled) {
    if (regionId < 0 || regionId >= static_cast<int>(avoidanceIndices_.size())) return false;
    auto& r = avoidanceRegions_[static_cast<size_t>(regionId)];
    if (r.enabled == enabled) return true;
    r.enabled = enabled;
    auto& sb = bodies_[static_cast<size_t>(avoidanceIndices_[static_cast<size_t>(regionId)])];
    if (enabled) {
        sb.x = r.cx;
        sb.y = r.cy;
        resolveAvoidanceOverlaps();
    } else {
        sb.x = -1e4;
        sb.y = -1e4;
    }
    wakeAll();
    return true;
}

bool ThemeRigid2DWorld::getAvoidanceRegion(int regionId, ThemeAvoidanceRegion& out) const {
    if (regionId < 0 || regionId >= static_cast<int>(avoidanceRegions_.size())) return false;
    out = avoidanceRegions_[static_cast<size_t>(regionId)];
    return true;
}

void ThemeRigid2DWorld::setTiltInput(double gx, double gy) {
    if (!std::isfinite(gx) || !std::isfinite(gy)) return;
    const double alpha = clampVal(cfg_.tiltFilterAlpha, 0.01, 1.0);
    filteredGravity_.x += alpha * (gx - filteredGravity_.x);
    filteredGravity_.y += alpha * (gy - filteredGravity_.y);

    const Vec2 delta = filteredGravity_ - appliedGravity_;
    if (delta.len() >= cfg_.tiltDeadZone) {
        appliedGravity_ = filteredGravity_;
        solver_.setGravity(appliedGravity_);
        wakeAll();
    }
}

bool ThemeRigid2DWorld::feedShakeAccel(double ax, double ay) {
    if (!std::isfinite(ax) || !std::isfinite(ay)) return false;
    const double mag = std::hypot(ax, ay);
    if (mag < cfg_.shakeThreshold || shakeCooldown_ > 0.0) return false;
    return triggerShake(ax / mag, ay / mag, mag);
}

bool ThemeRigid2DWorld::triggerShake(double dirX, double dirY, double magnitude) {
    if (!std::isfinite(dirX) || !std::isfinite(dirY) || !std::isfinite(magnitude)) return false;
    if (magnitude < cfg_.shakeThreshold || shakeCooldown_ > 0.0) return false;

    const double len = std::hypot(dirX, dirY);
    const Vec2 baseDir = (len > 1e-9) ? Vec2{dirX / len, dirY / len} : Vec2{0.0, 1.0};
    const double baseSpeed = std::min(cfg_.maxShakeSpeed, magnitude * cfg_.shakeImpulseScale);

    wakeAll();
    ++shakeCounter_;

    for (size_t i = 0; i < dynamicIndices_.size(); ++i) {
        auto& b = bodies_[static_cast<size_t>(dynamicIndices_[i])];
        // Deterministic per-body spread so stacked bodies scatter naturally
        const uint32_t h = static_cast<uint32_t>((i + 1) * 2654435761u ^ (shakeCounter_ * 2246822519u));
        const double angleJitter = (static_cast<double>(h & 0xFFFFu) / 65535.0 - 0.5) * 0.9;
        const double magJitter = 0.75 + 0.5 * (static_cast<double>((h >> 16) & 0xFFFFu) / 65535.0);
        const Vec2 dir = rotate2D(angleJitter, baseDir);
        const double dv = std::min(cfg_.maxShakeSpeed, baseSpeed * magJitter);
        b.vx += dir.x * dv;
        b.vy += dir.y * dv;
        b.w += angleJitter * 2.5;
    }

    shakeCooldown_ = cfg_.shakeCooldownSec;
    return true;
}

int ThemeRigid2DWorld::beginDrag(double worldX, double worldY) {
    if (!std::isfinite(worldX) || !std::isfinite(worldY)) return -1;
    endDrag();

    int bestDyn = -1;
    double bestDistSq = 1e18;
    const Vec2 pt{worldX, worldY};

    for (int i = 0; i < static_cast<int>(dynamicIndices_.size()); ++i) {
        const auto& b = bodies_[static_cast<size_t>(dynamicIndices_[static_cast<size_t>(i)])];
        const Vec2 d = pt - Vec2{b.x, b.y};
        const double pickR = b.boundingRadius() + cfg_.dragPickRadius;
        const double d2 = d.lenSq();
        if (d2 <= pickR * pickR && d2 < bestDistSq) {
            bestDistSq = d2;
            bestDyn = i;
        }
    }

    if (bestDyn < 0) return -1;

    dragDynamicId_ = bestDyn;
    const int bodyIdx = dynamicIndices_[static_cast<size_t>(bestDyn)];
    auto& b = bodies_[static_cast<size_t>(bodyIdx)];
    b.allowSleep = false;
    solver_.wakeBody(bodies_, bodyIdx);
    dragLocalAnchor_ = rotate2D(-b.th, pt - Vec2{b.x, b.y});
    // Clamp local anchor inside body radius so drag torque stays well-behaved
    const double maxR = b.boundingRadius() * 0.7;
    if (dragLocalAnchor_.len() > maxR && maxR > 1e-6) {
        dragLocalAnchor_ = dragLocalAnchor_.normalized() * maxR;
    }
    dragTarget_ = pt;
    dragVel_ = {0.0, 0.0};
    notifyWakeIfNeeded();
    return bestDyn;
}

void ThemeRigid2DWorld::moveDrag(double worldX, double worldY, double dt) {
    if (dragDynamicId_ < 0 || !std::isfinite(worldX) || !std::isfinite(worldY)) return;
    const Vec2 next{clampVal(worldX, 0.05, cfg_.width - 0.05),
                    clampVal(worldY, 0.05, cfg_.height - 0.05)};
    if (dt > 1e-5) {
        const Vec2 instVel = (next - dragTarget_) / dt;
        dragVel_ = dragVel_ * 0.5 + instVel * 0.5;
    }
    dragTarget_ = next;
}

void ThemeRigid2DWorld::endDrag() {
    if (dragDynamicId_ < 0) return;
    const int bodyIdx = dynamicToBodyIndex(dragDynamicId_);
    if (bodyIdx >= 0) {
        auto& b = bodies_[static_cast<size_t>(bodyIdx)];
        b.allowSleep = true;
        // Apply clamped fling velocity
        Vec2 fling = dragVel_;
        const double speed = fling.len();
        if (speed > cfg_.maxFlingSpeed && speed > 1e-9) {
            fling = fling * (cfg_.maxFlingSpeed / speed);
        }
        if (speed > 0.25) {
            b.vx = fling.x;
            b.vy = fling.y;
        }
        solver_.wakeBody(bodies_, bodyIdx);
    }
    dragDynamicId_ = -1;
    dragVel_ = {0.0, 0.0};
}

void ThemeRigid2DWorld::applyImpulse(int dynamicId, double ix, double iy) {
    const int idx = dynamicToBodyIndex(dynamicId);
    if (idx < 0 || !std::isfinite(ix) || !std::isfinite(iy)) return;
    auto& b = bodies_[static_cast<size_t>(idx)];
    solver_.wakeBody(bodies_, idx);
    b.vx += b.im * ix;
    b.vy += b.im * iy;
    const double spd = std::hypot(b.vx, b.vy);
    if (spd > cfg_.maxBodySpeed) {
        const double s = cfg_.maxBodySpeed / spd;
        b.vx *= s;
        b.vy *= s;
    }
    notifyWakeIfNeeded();
}

void ThemeRigid2DWorld::setCallbacks(ThemeEventCallback onAllAsleep,
                                     ThemeEventCallback onWake,
                                     void* userData) {
    onAllAsleep_ = onAllAsleep;
    onWake_ = onWake;
    callbackUserData_ = userData;
}

void ThemeRigid2DWorld::wakeAll() {
    solver_.wakeAll(bodies_);
    notifyWakeIfNeeded();
}

void ThemeRigid2DWorld::notifyWakeIfNeeded() {
    if (isAllAsleep_) {
        isAllAsleep_ = false;
        if (onWake_) onWake_(callbackUserData_);
    }
}

void ThemeRigid2DWorld::notifySleepIfNeeded() {
    const bool nowAsleep = TGSSolver::allAsleep(bodies_);
    if (nowAsleep && !isAllAsleep_) {
        isAllAsleep_ = true;
        if (onAllAsleep_) onAllAsleep_(callbackUserData_);
    } else if (!nowAsleep && isAllAsleep_) {
        isAllAsleep_ = false;
        if (onWake_) onWake_(callbackUserData_);
    }
}

void ThemeRigid2DWorld::resolveAvoidanceOverlaps() {
    for (size_t ri = 0; ri < avoidanceRegions_.size(); ++ri) {
        const auto& reg = avoidanceRegions_[ri];
        if (!reg.enabled) continue;
        const int regBodyIdx = avoidanceIndices_[ri];
        const auto& sb = bodies_[static_cast<size_t>(regBodyIdx)];
        const Bounds2D regBox = sb.computeAABB(0.0);

        for (int dynIdx : dynamicIndices_) {
            auto& b = bodies_[static_cast<size_t>(dynIdx)];
            const Bounds2D bb = b.computeAABB(0.0);
            if (!bb.overlaps(regBox)) continue;

            // Compute minimum translation vector out of avoidance AABB
            const double penLeft  = bb.maxX - regBox.minX;
            const double penRight = regBox.maxX - bb.minX;
            const double penDown  = bb.maxY - regBox.minY;
            const double penUp    = regBox.maxY - bb.minY;

            // Pick smallest valid push-out that stays inside screen bounds when possible
            struct Candidate { double pen; double dx; double dy; bool fits; };
            const double bHalfW = 0.5 * (bb.maxX - bb.minX);
            const double bHalfH = 0.5 * (bb.maxY - bb.minY);
            // Check actual shape penetration first (zero-alloc via scratchContacts_)
            scratchContacts_.clear();
            collideBodiesInto(dynIdx, b, regBodyIdx, sb, scratchContacts_);
            double deepest = 0.0;
            Vec2 pushN{0.0, 1.0};
            for (const auto& cc : scratchContacts_) {
                const double pen = -contactSeparation(bodies_, cc);
                if (pen > deepest) {
                    deepest = pen;
                    pushN = cc.n; // points from avoidance(B) to body(A)
                }
            }
            if (deepest <= 0.002) continue;

            Candidate cands[4];
            int best = 0;
            if (regBox.minY < 4.5 * bHalfH && pushN.y < -0.5) {
                // Near floor: push out laterally or upward so bodies aren't crushed against the floor.
                cands[0] = {penLeft,  -penLeft  - 0.004, 0.0, (b.x - penLeft  - bHalfW >= 0.02)};
                cands[1] = {penRight,  penRight + 0.004, 0.0, (b.x + penRight + bHalfW <= cfg_.width - 0.02)};
                cands[2] = {penUp,    0.0,  penUp   + 0.004,  (b.y + penUp    + bHalfH <= cfg_.height - 0.02)};
                cands[3] = {penDown,  0.0, -penDown - 0.004,  false};
                double bestScore = 1e18;
                for (int k = 0; k < 4; ++k) {
                    const double score = cands[k].pen + (cands[k].fits ? 0.0 : 100.0);
                    if (score < bestScore) { bestScore = score; best = k; }
                }
            } else {
                // Normal case: minimal depenetration along exact contact normal (no large teleports).
                cands[0] = {deepest, pushN.x * (deepest + 0.002), pushN.y * (deepest + 0.002), true};
                best = 0;
            }
            if (best >= 0 && cands[best].pen > 1e-5) {
                b.x += cands[best].dx;
                b.y += cands[best].dy;
                // Smooth bounded velocity nudge, no velocity blow-up
                const double pushSpd = std::min(cfg_.maxPushOutSpeed, cands[best].pen * 4.0);
                const double nLen = std::hypot(cands[best].dx, cands[best].dy);
                if (nLen > 1e-9) {
                    const double nx = cands[best].dx / nLen;
                    const double ny = cands[best].dy / nLen;
                    const double vn = b.vx * nx + b.vy * ny;
                    if (vn < pushSpd) {
                        b.vx += nx * (pushSpd - vn) * 0.35;
                        b.vy += ny * (pushSpd - vn) * 0.35;
                    }
                }
                const double spd = std::hypot(b.vx, b.vy);
                if (spd > cfg_.maxPushOutSpeed) {
                    const double sc = cfg_.maxPushOutSpeed / spd;
                    b.vx *= sc;
                    b.vy *= sc;
                }
                solver_.wakeBody(bodies_, dynIdx);
            }
        }
    }
}

void ThemeRigid2DWorld::enforceBoundsSafety() {
    for (int idx : dynamicIndices_) {
        auto& b = bodies_[static_cast<size_t>(idx)];
        const Bounds2D bb = b.computeAABB(0.0);
        const double halfW = 0.5 * (bb.maxX - bb.minX);
        const double halfH = 0.5 * (bb.maxY - bb.minY);
        const double minX = std::min(halfW, 0.5 * cfg_.width);
        const double maxX = std::max(cfg_.width - halfW, 0.5 * cfg_.width);
        const double minY = std::min(halfH, 0.5 * cfg_.height);
        const double maxY = std::max(cfg_.height - halfH, 0.5 * cfg_.height);

        if (b.x < minX) { b.x = minX; if (b.vx < 0.0) b.vx = -b.vx * b.restitution; }
        if (b.x > maxX) { b.x = maxX; if (b.vx > 0.0) b.vx = -b.vx * b.restitution; }
        if (b.y < minY) { b.y = minY; if (b.vy < 0.0) b.vy = -b.vy * b.restitution; }
        if (b.y > maxY) { b.y = maxY; if (b.vy > 0.0) b.vy = -b.vy * b.restitution; }

        const double spd = std::hypot(b.vx, b.vy);
        if (spd > cfg_.maxBodySpeed) {
            const double s = cfg_.maxBodySpeed / spd;
            b.vx *= s;
            b.vy *= s;
        }
        b.w = clampVal(b.w, -25.0, 25.0);
    }
}

void ThemeRigid2DWorld::step(double dt) {
    if (!std::isfinite(dt) || dt <= 0.0) return;
    dt = std::min(dt, 1.0 / 20.0);

    if (shakeCooldown_ > 0.0) {
        shakeCooldown_ = std::max(0.0, shakeCooldown_ - dt);
    }

    // Apply soft-spring drag force with force cap
    if (dragDynamicId_ >= 0) {
        const int idx = dynamicToBodyIndex(dragDynamicId_);
        if (idx >= 0) {
            auto& b = bodies_[static_cast<size_t>(idx)];
            b.sleeping = false;
            b.sleepTimer = 0.0;
            const Vec2 r = rotate2D(b.th, dragLocalAnchor_);
            const Vec2 anchorWorld{b.x + r.x, b.y + r.y};
            const Vec2 anchorVel{b.vx - b.w * r.y, b.vy + b.w * r.x};
            Vec2 F = (dragTarget_ - anchorWorld) * (cfg_.dragStiffness * b.m)
                   - anchorVel * (cfg_.dragDamping * b.m);
            const double fMag = F.len();
            if (fMag > cfg_.maxDragForce && fMag > 1e-9) {
                F = F * (cfg_.maxDragForce / fMag);
            }
            b.vx += b.im * F.x * dt;
            b.vy += b.im * F.y * dt;
            b.w  += b.iI * r.cross(F) * dt;
        }
    }

    // If all asleep, skip solver cleanly (0 work, 0 allocations)
    if (!isAllAsleep_ || !TGSSolver::allAsleep(bodies_)) {
        resolveAvoidanceOverlaps();
        solver_.step(bodies_, emptyJoints_, emptyIgnore_, dt);
        enforceBoundsSafety();
    }

    notifySleepIfNeeded();
}

ThemeStepStats ThemeRigid2DWorld::computeStats() const {
    ThemeStepStats st;
    st.dynamicCount = static_cast<int>(dynamicIndices_.size());
    st.allAsleep = isAllAsleep_;

    for (int idx : dynamicIndices_) {
        const auto& b = bodies_[static_cast<size_t>(idx)];
        if (!b.sleeping) ++st.awakeCount;
        const Bounds2D bb = b.computeAABB(0.0);
        constexpr double eps = 0.02;
        if (bb.minX < -eps || bb.maxX > cfg_.width + eps ||
            bb.minY < -eps || bb.maxY > cfg_.height + eps) {
            ++st.outOfBoundsCount;
        }
        for (size_t ri = 0; ri < avoidanceRegions_.size(); ++ri) {
            if (!avoidanceRegions_[ri].enabled) continue;
            const int regIdx = avoidanceIndices_[ri];
            const auto& sb = bodies_[static_cast<size_t>(regIdx)];
            const Bounds2D rb = sb.computeAABB(0.0);
            if (!bb.overlaps(rb)) continue;
            auto cs = collideBodies(idx, b, regIdx, sb);
            bool hit = false;
            for (const auto& cc : cs) {
                if (-contactSeparation(bodies_, cc) > 0.015) { hit = true; break; }
            }
            if (hit) {
                ++st.avoidanceOverlapCount;
                break;
            }
        }
    }

    st.maxPenetration = maxPenetration(bodies_, emptyIgnore_);
    return st;
}

} // namespace mphys
