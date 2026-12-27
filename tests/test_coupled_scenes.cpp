#include "mphys/coupled_scenes.hpp"
#include "mphys/test_framework.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>

using namespace mphys;

namespace {

std::string f(double v, int p = 4) { return fmtDouble(v, p); }
bool le(double v, double tol) { return std::isfinite(v) && v <= tol; }
bool ge(double v, double lo) { return std::isfinite(v) && v >= lo; }

void run(CoupledScene& s, int n) { for (int i = 0; i < n; ++i) s.step(); }

CoupledInteraction act(CoupledInteractionKind k, Vec3 pos = {}, Vec3 vec = {}, int target = -1) {
    CoupledInteraction in;
    in.kind = k; in.position = pos; in.vector = vec; in.target = target;
    return in;
}

void testRigidSoft(TestSuite& t) {
    // Two-way momentum exchange in free space.
    RigidSoftConfig fc;
    fc.gravityY = 0; fc.floor = false; fc.damping = false; fc.includeBox = false;
    fc.dropHeight = 0.05; fc.initialSpeed = 2.0;
    RigidSoftScene free(fc);
    const Vec3 p0 = free.totalMomentum();
    double drift = 0;
    for (int i = 0; i < 60; ++i) {
        free.step();
        drift = std::max(drift, (free.totalMomentum() - p0).len());
    }
    const double softP = free.coupler().softMomentum().y;
    const double rigidV = free.coupler().rigids[0].body.vel.y;
    t.check("rigid-soft: momentum is conserved across the coupling", le(drift, 1e-6 * p0.len()),
            "p0=" + f(p0.y, 5) + " maxDrift=" + f(drift, 9));
    t.check("rigid-soft: impulse is transferred into the softbody", softP < 0.5 * p0.y && rigidV > -0.5,
            "softMomentum=" + f(softP) + " rigidVy=" + f(rigidV));

    RigidSoftScene s;
    const double e0 = s.metrics().kineticEnergy + s.metrics().potentialEnergy;
    double eMax = e0, impact = 0;
    for (int i = 0; i < 300; ++i) {
        s.step();
        const auto& m = s.metrics();
        eMax = std::max(eMax, m.kineticEnergy + m.potentialEnergy);
        impact = std::min(impact, s.coupler().rigids[0].body.vel.y);
    }
    const auto& m = s.metrics();
    const auto& sphere = s.coupler().rigids[0].body;
    t.check("rigid-soft: rigid body indents the cushion", ge(m.peakSoftCompression, 0.1),
            "peakIndentation=" + f(m.peakSoftCompression));
    t.check("rigid-soft: cushion reaction rebounds the rigid body", ge(m.rigidRebound, 0.1) && ge(m.rigidReboundSpeed, 0.5),
            "impactVy=" + f(impact) + " reboundVy=" + f(m.rigidReboundSpeed) + " reboundHeight=" + f(m.rigidRebound));
    t.check("rigid-soft: rigid body settles on the cushion", le(sphere.vel.len(), 0.2) && sphere.pos.y > 0.5,
            "y=" + f(sphere.pos.y) + " speed=" + f(sphere.vel.len()));
    t.check("rigid-soft: no penetration and bounded energy", m.finite && le(m.maxPenetration, 0.005) && eMax <= e0 * 1.02 && m.worstMinDetF > 0,
            "maxPen=" + f(m.maxPenetration, 6) + " E0=" + f(e0) + " Emax=" + f(eMax) + " minDet=" + f(m.worstMinDetF));
    t.check("rigid-soft: contact events are emitted", m.eventCount > 0 && m.couplingImpulse > 0,
            "events=" + std::to_string(m.eventCount) + " impulse=" + f(m.couplingImpulse));

    RigidSoftConfig hc;
    hc.includeBox = false; hc.dropHeight = 0.3; hc.initialSpeed = 7.0;
    RigidSoftScene fast(hc);
    run(fast, 120);
    const auto& fm = fast.metrics();
    t.check("rigid-soft: high-speed impact does not tunnel", fm.finite && le(fm.maxPenetration, 0.005) && fast.coupler().rigids[0].body.pos.y > 0.2 && fm.worstMinDetF > 0,
            "maxPen=" + f(fm.maxPenetration, 6) + " minDet=" + f(fm.worstMinDetF) + " y=" + f(fast.coupler().rigids[0].body.pos.y));
}

void testFluidSolid(TestSuite& t) {
    FluidSolidConfig calm;
    calm.swellAmplitude = 0;
    FluidSolidScene s(calm);
    const double v0 = s.surface().shallowWater().totalVolume();
    run(s, 420);
    const auto& m = s.metrics();
    for (int i = 0; i < 2; ++i) {
        const auto& b = s.world().body(i);
        const double exp = s.solids()[i].expectedDraft() * 2 * b.halfExtents.y;
        const double d = s.draft(i);
        t.check("fluid-solid: " + s.solids()[i].name + " floats at Archimedes draft", le(std::abs(d - exp), 0.02),
                "draft=" + f(d) + " expected=" + f(exp));
    }
    const auto& stone = s.world().body(2);
    t.check("fluid-solid: dense stone sinks to the tank floor",
            stone.lastSubmergedFraction > 0.999 && le(std::abs(stone.position.y - (-calm.tankDepth + stone.halfExtents.y)), 0.01),
            "y=" + f(stone.position.y) + " submerged=" + f(stone.lastSubmergedFraction));
    const double dv = s.surface().shallowWater().totalVolume() - v0;
    t.check("fluid-solid: displaced volume is conserved in the fluid", le(std::abs(dv - m.displacedVolume), 1e-6) && m.displacedVolume > 0.05,
            "displaced=" + f(m.displacedVolume, 5) + " fluidGain=" + f(dv, 5));
    t.check("fluid-solid: entry generates waves, flow and splash", ge(m.peakWaveAmplitude, 0.01) && ge(m.peakFluidSpeed, 0.02) && m.splashCount > 0 && m.finite,
            "peakWave=" + f(m.peakWaveAmplitude) + " peakFlow=" + f(m.peakFluidSpeed) + " splash=" + std::to_string(m.splashCount));

    FluidSolidConfig one = calm;
    one.onlyCork = true;
    FluidSolidScene c(one);
    run(c, 300);
    c.interact(act(CoupledInteractionKind::Impulse, {}, {2, 0, 0}));
    double flow = 0;
    for (int i = 0; i < 60; ++i) { c.step(); flow = std::max(flow, c.metrics().fluidMaxSpeed); }
    const double vx = c.world().body(0).linearVelocity.x;
    t.check("fluid-solid: hydrodynamic drag damps motion and drives flow", le(vx, 0.4) && ge(flow, 0.01),
            "vxAfter1s=" + f(vx) + " peakFlow=" + f(flow));

    FluidSolidScene wavy;
    run(wavy, 240);
    double lo = 1e9, hi = -1e9;
    for (int i = 0; i < 180; ++i) {
        wavy.step();
        lo = std::min(lo, wavy.world().body(0).position.y);
        hi = std::max(hi, wavy.world().body(0).position.y);
    }
    t.check("fluid-solid: floating body rides the swell", wavy.metrics().finite && ge(hi - lo, 0.03) && lo > -0.3,
            "heave=" + f(hi - lo));
}

void testCloth(TestSuite& t) {
    ClothContactScene s;
    run(s, 240);
    const auto& m = s.metrics();
    t.check("cloth: drapes over obstacles without penetration", m.finite && le(m.maxPenetration, 0.005) && m.activeContacts > 10,
            "maxPen=" + f(m.maxPenetration, 6) + " contacts=" + std::to_string(m.activeContacts));
    t.check("cloth: stretch stays bounded while the obstacle moves", le(m.peakClothStretch, 0.2) && s.mover().vel.len() > 0,
            "peakStretch=" + f(m.peakClothStretch) + " moverSpeed=" + f(s.mover().vel.len()));
    s.setMoving(false);
    run(s, 150);
    t.check("cloth: settles once obstacles stop", le(s.metrics().clothMeanSpeed, 0.05) && s.metrics().finite,
            "meanSpeed=" + f(s.metrics().clothMeanSpeed));

    auto slide = [](ClothContactLayout l, double mu, int n) {
        ClothContactConfig c;
        c.layout = l; c.friction = mu; c.resolution = 10;
        ClothContactScene sc(c);
        sc.step();
        const Vec3 a = sc.metrics().clothCentroid;
        run(sc, n);
        return (sc.metrics().clothCentroid - a).len();
    };
    const double r0 = slide(ClothContactLayout::Ramp, 0.0, 90), r1 = slide(ClothContactLayout::Ramp, 0.8, 90);
    t.check("cloth: Coulomb friction holds cloth on a ramp", r0 > 0.5 && le(r1, 0.02), "slide(mu=0)=" + f(r0) + " slide(mu=0.8)=" + f(r1));
    const double c0 = slide(ClothContactLayout::Conveyor, 0.0, 90), c1 = slide(ClothContactLayout::Conveyor, 0.8, 90);
    t.check("cloth: moving platform carries cloth through friction", le(c0, 0.05) && ge(c1, 0.7), "travel(mu=0)=" + f(c0) + " travel(mu=0.8)=" + f(c1));

    // SDF obstacle contact: count vertices resting on the SDF.
    const auto& p = s.cloth().particles();
    double sdfMin = 1e9;
    for (int i = 0; i < p.count; ++i) sdfMin = std::min(sdfMin, s.sdf().eval({p.px[i], p.py[i], p.pz[i]}) - s.config().thickness);
    t.check("cloth: SDF obstacle is touched without penetration", sdfMin > -0.005 && sdfMin < 0.02, "sdfClearance=" + f(sdfMin, 6));
}

void testRecovery(TestSuite& t) {
    SoftRecoveryScene s;
    double minVol = 1, minShape = 1;
    for (int i = 0; i < 240; ++i) {
        s.step();
        minVol = std::min(minVol, s.metrics().volumeRatio);
        minShape = std::min(minShape, s.metrics().shapeRecovery);
    }
    const auto& m = s.metrics();
    t.check("recovery: press exceeds 40% strain", ge(m.peakStrain, 0.4), "peakStrain=" + f(m.peakStrain) + " minShape=" + f(minShape));
    t.check("recovery: no inverted elements", m.invertedElements == 0 && m.worstMinDetF > 0.05,
            "worstMinDetF=" + f(m.worstMinDetF) + " minVolumeRatio=" + f(minVol));
    t.check("recovery: shape and volume recover", ge(m.shapeRecovery, 0.95) && ge(m.volumeRecovery, 0.95) && le(m.strain, 0.03),
            "shape=" + f(m.shapeRecovery) + " volume=" + f(m.volumeRecovery) + " residualStrain=" + f(m.strain));
    t.check("recovery: settles smoothly", m.finite && le(m.kineticEnergy, 1e-3) && s.phase() == RecoveryPhase::Recovering,
            "kineticEnergy=" + f(m.kineticEnergy, 6) + " peak=" + f(m.peakKineticEnergy));

    // User pinch-stretch.
    const Vec3 top = s.coupler().softCenter() + Vec3{0, 0.4, 0};
    const bool grabbed = s.interact(act(CoupledInteractionKind::DragBegin, top));
    const Vec3 a = s.dragTarget();
    for (int i = 0; i < 40; ++i) {
        s.interact(act(CoupledInteractionKind::DragMove, a + Vec3{0.3, 0.35, 0} * ((i + 1) / 40.0)));
        s.step();
    }
    const double stretched = s.metrics().shapeRecovery;
    s.interact(act(CoupledInteractionKind::DragEnd));
    run(s, 180);
    t.check("recovery: pinch-stretch deforms and recovers", grabbed && stretched < 0.95 && ge(s.metrics().shapeRecovery, 0.95) && s.metrics().invertedElements == 0,
            "stretched=" + f(stretched) + " recovered=" + f(s.metrics().shapeRecovery));

    s.interact(act(CoupledInteractionKind::Drop));
    run(s, 200);
    t.check("recovery: fast impact press recovers", s.metrics().finite && ge(s.metrics().shapeRecovery, 0.95) && s.metrics().invertedElements == 0,
            "shape=" + f(s.metrics().shapeRecovery) + " worstMinDetF=" + f(s.metrics().worstMinDetF));
}

void script(CoupledSceneRunner& r) {
    r.stepFrames(30);
    r.impulse({0.5, 1.0, 0.2});
    r.stepFrames(10);
    r.setWind({2.0, 0, 0.5});
    r.stepFrames(20);
    r.setWind({0, 0, 0});
    if (r.beginDrag({0, 0.6, 0})) {
        const Vec3 a = r.scene().dragTarget();
        for (int i = 0; i < 15; ++i) { r.moveDrag(a + Vec3{0.01 * i, 0.01 * i, 0}); r.step(); }
        r.endDrag();
    }
    r.drop({0.1, 1.0, 0.0});
    r.stepFrames(60);
}

void testInteraction(TestSuite& t) {
    const CoupledSceneKind kinds[] = {CoupledSceneKind::RigidSoft, CoupledSceneKind::FluidSolid,
                                      CoupledSceneKind::ClothContact, CoupledSceneKind::SoftRecovery};
    for (auto k : kinds) {
        CoupledSceneRunner a(k), b(k), idle(k);
        script(a);
        script(b);
        idle.stepFrames(a.metrics().frame);
        const auto& m = a.metrics();
        const std::string name = coupledSceneName(k);
        t.check(name + ": interactions perturb the scene and stay finite",
                m.finite && m.interactionCount >= 20 && a.stateHash() != idle.stateHash() && le(m.maxPenetration, 0.01),
                "interactions=" + std::to_string(m.interactionCount) + " maxPen=" + f(m.maxPenetration, 6));
        t.check(name + ": replay is bit-deterministic", a.stateHash() == b.stateHash());

        // Replay the recorded log.
        const auto log = a.log();
        const int frames = m.frame;
        const uint64_t h = a.stateHash();
        a.reset();
        size_t li = 0;
        for (int fr = 0; fr <= frames; ++fr) {
            while (li < log.size() && log[li].frame == fr) a.interact(log[li++].in);
            if (fr < frames) a.step();
        }
        t.check(name + ": recorded interaction log replays exactly", a.stateHash() == h);
    }
    CoupledSceneRunner r;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    t.check("runner rejects non-finite input", !r.impulse({nan, 0, 0}) && !r.endDrag() && !r.moveDrag({0, 0, 0}));
    r.step(nan);
    t.check("runner ignores invalid dt", r.metrics().frame == 0);
    r.select(CoupledSceneKind::FluidSolid);
    t.check("runner switches scenes", r.fluidSolid() != nullptr && r.rigidSoft() == nullptr);
}

} // namespace

int main() {
    TestSuite suite("coupled_scenes");
    testRigidSoft(suite);
    testFluidSolid(suite);
    testCloth(suite);
    testRecovery(suite);
    testInteraction(suite);
    std::cout << "coupled_scenes: " << suite.passedCount() << "/" << suite.totalCount() << "\n";
    return suite.allPassed() ? 0 : 1;
}
