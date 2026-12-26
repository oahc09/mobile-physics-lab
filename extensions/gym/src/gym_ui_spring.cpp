#include "gym_capture_bridge.hpp"

#include "mphys/ui_spring.hpp"
#include "mphys_ext/gym/json_lite.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace mphys_gym {

// Parameter access implemented by the scene file (throws on invalid values).
double uiSpringGymNum(const void* params, const char* name, double def, double lo, double hi);
int uiSpringGymInt(const void* params, const char* name, int def, int lo, int hi);
std::string uiSpringGymStr(const void* params, const char* name, const std::string& def, const std::vector<std::string>& choices);

namespace {

std::string fmt(double v, int prec = 4) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, std::isfinite(v) ? v : 0.0);
    return buf;
}

struct Sample {
    int frame;
    double t;
    double dt;
    double pos;
    double vel;
    double target;
    int settled;
    int interrupt;   // 1 = retarget this frame, 2 = fling (retarget + velocity), 3 = release after tracking
    int tracking;
};

}  // namespace

// ============================ ui_spring_interrupt ============================
// A UI element driven by mphys::UiSpring that is interrupted repeatedly:
//   retargets at random times, flings with a gesture velocity, and a drag phase
//   where the finger tracks the element (with rubber-band resistance) then releases.
Json runUiSpringInterrupt(const void* p, bool& passed) {
    const double response = uiSpringGymNum(p, "response_s", 0.4, 0.05, 5.0);
    const double zeta = uiSpringGymNum(p, "damping_ratio", 0.7, 0.0, 5.0);
    const int interrupts = uiSpringGymInt(p, "interruptions", 10, 1, 40);
    const int seed = uiSpringGymInt(p, "seed", 7, 0, 1000000);
    const std::string cadence = uiSpringGymStr(p, "cadence", "60hz", {"30hz", "60hz", "120hz", "vrr"});
    const double dur = uiSpringGymNum(p, "duration_s", 6.0, 0.5, 60.0);

    mphys::UiSpringParams sp = mphys::UiSpringParams::fromResponse(response, zeta);
    mphys::UiSpring s(sp);
    s.settle.positionTolerance = 0.25;   // px
    s.settle.velocityTolerance = 2.0;    // px/s
    s.snapTo(0.0);

    auto dtFor = [&](int f) {
        if (cadence == "30hz") return 1.0 / 30.0;
        if (cadence == "120hz") return 1.0 / 120.0;
        if (cadence == "vrr") {
            const double hz[] = {120.0, 90.0, 60.0, 48.0, 80.0, 40.0, 96.0, 72.0};
            return 1.0 / hz[f % 8];
        }
        return 1.0 / 60.0;
    };

    std::mt19937 rng(static_cast<unsigned>(seed));
    std::uniform_real_distribution<double> tgtDist(-300.0, 300.0);
    std::uniform_real_distribution<double> velDist(-1800.0, 1800.0);
    std::uniform_real_distribution<double> gapDist(0.12, 0.45);

    // Schedule interruptions at random times in [0.3, 0.72 * dur]; the last 28% lets it settle.
    std::vector<double> eventTimes;
    {
        double t = 0.3;
        for (int k = 0; k < interrupts; ++k) {
            eventTimes.push_back(t);
            t += gapDist(rng);
        }
        const double last = eventTimes.back();
        const double limit = 0.72 * dur;
        if (last > limit) {
            const double scale = (limit - 0.3) / std::max(1e-9, last - 0.3);
            for (auto& e : eventTimes) e = 0.3 + (e - 0.3) * scale;
        }
    }
    // One drag phase in the middle of the interruption window.
    const double dragStart = 0.5 * (eventTimes.front() + eventTimes.back());
    const double dragEnd = dragStart + 0.35;
    bool dragActive = false, dragDone = false;

    std::vector<Sample> samples;
    double t = 0.0;
    size_t nextEvent = 0;
    double maxJumpPos = 0.0, maxJumpVelRetarget = 0.0;
    int interruptsDone = 0, flings = 0, releases = 0;
    int settleEvents = 0;
    bool wasSettled = true;
    bool finite = true;
    double settleTimeAfterLast = -1.0;
    const double tLastEvent = std::max(eventTimes.back(), dragEnd);

    // The contact sheet preserves aspect ratio; time (s) is scaled so the 6 s x 840 px plot fills the tile.
    const double kx = 150.0;
    gymcap::bounds(-0.04 * dur * kx, dur * 1.02 * kx, -420.0, 420.0);
    gymcap::csvHeader("frame,time_s,dt_s,position_px,velocity_px_s,target_px,settled,interrupt,tracking");

    int f = 0;
    while (t < dur - 1e-12 && f < 20000) {
        const double dt = dtFor(f);
        int interrupt = 0;

        // Drag phase: finger moves the element directly.
        if (!dragDone && t >= dragStart && t < dragEnd) {
            if (!dragActive) { s.beginTracking(); dragActive = true; }
            const double phase = (t - dragStart) / (dragEnd - dragStart);
            const double finger = 380.0 * std::sin(phase * 3.14159265358979323846);  // goes beyond the +/-300 bound
            const double resisted = std::fabs(finger) > 300.0
                ? std::copysign(300.0 + mphys::uiSpringRubberBand(std::fabs(finger) - 300.0, 300.0, 0.55), finger)
                : finger;
            s.track(resisted, dt);
        } else if (dragActive) {
            const double p0 = s.position;
            s.endTracking(0.0);  // release: keeps the tracked velocity
            maxJumpPos = std::max(maxJumpPos, std::fabs(s.position - p0));
            dragActive = false;
            dragDone = true;
            interrupt = 3;
            ++releases;
        }

        if (!dragActive && nextEvent < eventTimes.size() && t >= eventTimes[nextEvent]) {
            const double p0 = s.position, v0 = s.velocity;
            const double nt = tgtDist(rng);
            if (nextEvent % 3 == 2) {
                s.retarget(nt, velDist(rng));  // fling: new target + gesture velocity
                interrupt = 2;
                ++flings;
            } else {
                s.setTarget(nt);               // pure retarget: velocity must be unchanged
                maxJumpVelRetarget = std::max(maxJumpVelRetarget, std::fabs(s.velocity - v0));
                interrupt = 1;
            }
            maxJumpPos = std::max(maxJumpPos, std::fabs(s.position - p0));
            ++nextEvent;
            ++interruptsDone;
        }

        s.update(dt);
        t += dt;
        ++f;

        if (!std::isfinite(s.position) || !std::isfinite(s.velocity)) finite = false;
        const bool settled = s.isSettled();
        if (!wasSettled && settled) ++settleEvents;
        wasSettled = settled;
        if (t > tLastEvent && settleTimeAfterLast < 0.0 && settled) settleTimeAfterLast = t - tLastEvent;

        samples.push_back({f, t, dt, s.position, s.velocity, s.target, settled ? 1 : 0, interrupt, s.isTracking() ? 1 : 0});

        char row[256];
        std::snprintf(row, sizeof(row), "%d,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%d,%d", f, t, dt, s.position, s.velocity,
                      s.target, settled ? 1 : 0, interrupt, s.isTracking() ? 1 : 0);
        gymcap::csvRow(row);

        if (gymcap::wantSnap(f)) {

            std::vector<gymcap::CapPrim> prims;
            // axes
            prims.push_back(gymcap::line(0.0, 0.0, dur * kx, 0.0, {70, 80, 100}));
            // target steps
            double prevT = samples.front().t, prevTarget = 0.0;
            for (const auto& sm : samples) {
                prims.push_back(gymcap::line(prevT * kx, prevTarget, sm.t * kx, prevTarget, {120, 120, 140}));
                if (sm.target != prevTarget) prims.push_back(gymcap::line(sm.t * kx, prevTarget, sm.t * kx, sm.target, {120, 120, 140}));
                prevT = sm.t;
                prevTarget = sm.target;
            }
            // position curve + interruption markers
            for (size_t i = 1; i < samples.size(); ++i) {
                const auto& a = samples[i - 1];
                const auto& b = samples[i];
                RGB col = a.tracking ? RGB{255, 200, 90} : RGB{120, 220, 160};
                prims.push_back(gymcap::line(a.t * kx, a.pos, b.t * kx, b.pos, col));
            }
            for (const auto& sm : samples) {
                if (sm.interrupt) prims.push_back(gymcap::circle(sm.t * kx, sm.pos, 4.0, sm.interrupt == 1 ? RGB{255, 110, 110} : RGB{120, 190, 255}, true));
                if (sm.settled) prims.push_back(gymcap::circle(sm.t * kx, sm.pos, 1.2, {200, 200, 220}));
            }
            const Sample& last = samples.back();
            std::vector<std::string> lines;
            lines.push_back("T=" + fmt(last.t, 2) + " POS=" + fmt(last.pos, 1) + " VEL=" + fmt(last.vel, 1));
            lines.push_back("INTERRUPTS=" + std::to_string(interruptsDone) + " SETTLED=" + std::to_string(last.settled));
            gymcap::pushSnap(f, std::move(prims), std::move(lines));
        }
    }

    // Velocity continuity across frames away from interruptions: max |dv| between consecutive
    // non-event frames relative to the analytic expectation is not needed; report max frame jump.
    double maxFrameJump = 0.0;
    for (size_t i = 1; i < samples.size(); ++i) {
        if (samples[i].tracking || samples[i - 1].tracking) continue;
        maxFrameJump = std::max(maxFrameJump, std::fabs(samples[i].pos - samples[i - 1].pos));
    }

    const bool finalSettled = !samples.empty() && samples.back().settled == 1;
    const bool continuous = maxJumpPos < 1e-9 && maxJumpVelRetarget < 1e-9;
    passed = finite && continuous && finalSettled && interruptsDone == interrupts;

    Json m = Json::makeObject();
    m.set("interruptions", Json::makeNumber(interruptsDone));
    m.set("flings", Json::makeNumber(flings));
    m.set("drag_releases", Json::makeNumber(releases));
    m.set("max_interrupt_position_jump_px", Json::makeNumber(maxJumpPos));
    m.set("max_retarget_velocity_jump_px_s", Json::makeNumber(maxJumpVelRetarget));
    m.set("max_frame_position_step_px", Json::makeNumber(std::round(maxFrameJump * 1e4) / 1e4));
    m.set("settle_events", Json::makeNumber(settleEvents));
    m.set("settle_time_after_last_event_s", Json::makeNumber(std::round(settleTimeAfterLast * 1e4) / 1e4));
    m.set("final_settled", Json::makeBool(finalSettled));
    m.set("frames", Json::makeNumber(f));
    m.set("stable", Json::makeBool(finite));
    m.set("score", Json::makeNumber(passed ? 1.0 : 0.0));
    return m;
}

}  // namespace mphys_gym
