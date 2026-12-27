#include "mphys/business_cases.hpp"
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

void run(BusinessCase& c, int n) { for (int i = 0; i < n; ++i) c.step(); }
void tilt(BusinessCase& c, double deg) {
    const double a = deg * kPi / 180.0;
    c.setTiltGravity(9.81 * std::sin(a), -9.81 * std::cos(a));
}

void testAcrylic(TestSuite& t) {
    AcrylicQuicksandLiquidCase c;
    const auto& m = c.metrics();
    run(c, 360);
    const double restKe = m.kineticEnergy, restSand = m.sandCenter.y, restSettled = m.sandSettledFraction;
    const double lx0 = m.liquidCenter.x, sx0 = m.sandCenter.x;
    t.check("acrylic: sand settles on the container floor", ge(restSettled, 0.8) && le(restSand, 0.1),
            "settled=" + f(restSettled, 3) + " sandY=" + f(restSand));
    t.check("acrylic: metaball field covers the liquid", m.liquidCoverage > 100, "cells=" + std::to_string(m.liquidCoverage));

    c.shake(10, 20, 0);
    run(c, 20);
    const double shakeKe = m.kineticEnergy, shakeSand = m.sandCenter.y;
    t.check("acrylic: shake resuspends sand and excites the liquid",
            ge(shakeSand - restSand, 0.1) && le(m.sandSettledFraction, 0.3) && ge(shakeKe, 10 * restKe),
            "sandY=" + f(shakeSand) + " ke=" + f(shakeKe, 5));
    run(c, 100);
    const double midKe = m.kineticEnergy;
    run(c, 320);
    t.check("acrylic: kinetic energy decays after the shake", midKe < shakeKe && le(m.kineticEnergy, 0.1 * shakeKe),
            "ke " + f(shakeKe, 5) + " -> " + f(midKe, 5) + " -> " + f(m.kineticEnergy, 5));
    t.check("acrylic: sand resettles", ge(m.sandSettledFraction, 0.8) && le(m.sandCenter.y, 0.1),
            "settled=" + f(m.sandSettledFraction, 3) + " sandY=" + f(m.sandCenter.y));

    tilt(c, 40);
    run(c, 300);
    t.check("acrylic: right tilt shifts liquid and sand right", ge(m.liquidCenter.x - lx0, 0.08) && ge(m.sandCenter.x - sx0, 0.1),
            "liquidX=" + f(m.liquidCenter.x) + " sandX=" + f(m.sandCenter.x));
    tilt(c, -40);
    run(c, 360);
    t.check("acrylic: left tilt shifts liquid and sand left", ge(lx0 - m.liquidCenter.x, 0.08) && ge(sx0 - m.sandCenter.x, 0.1),
            "liquidX=" + f(m.liquidCenter.x) + " sandX=" + f(m.sandCenter.x));

    tilt(c, 0);
    run(c, 120);
    const double k0 = m.kineticEnergy;
    c.poke(m.liquidCenter.x, m.liquidCenter.y);
    run(c, 10);
    t.check("acrylic: tap creates a local swirl", ge(m.kineticEnergy, 3 * k0), "ke=" + f(m.kineticEnergy, 5));
    const bool down = c.touchDown(0.3, m.liquidCenter.y);
    for (int i = 0; i < 30; ++i) { c.touchMove(0.3 + 0.01 * i, m.liquidCenter.y); c.step(); }
    t.check("acrylic: finger stir is accepted", down && c.touchUp());
    c.pinch(0.3, 0.2, 0.7, 0.2);
    c.windGust(3, 0, 0);
    c.shake(-30, 30, 10);
    run(c, 120);
    t.check("acrylic: no particle escapes the container", m.outOfBounds == 0, "escaped=" + std::to_string(m.outOfBounds));
    t.check("acrylic: state stays finite", m.finite);
}

void testSquishy(TestSuite& t) {
    SquishyPetGummyCase c;
    const auto& m = c.metrics();
    run(c, 30);
    c.poke(0, 0.8);
    run(c, 90);
    t.check("squishy: poke squishes the body beyond 35%", ge(m.peakSquish, 0.35), "peakSquish=" + f(m.peakSquish));
    t.check("squishy: no inverted tets", m.invertedElements == 0 && ge(m.worstMinDetF, 1e-3), "worstMinDetF=" + f(m.worstMinDetF));
    t.check("squishy: secondary springs overshoot", ge(m.peakSpringOffset, 0.02) && m.springOvershoots >= 2,
            "peakOffset=" + f(m.peakSpringOffset) + " crossings=" + std::to_string(m.springOvershoots));
    run(c, 300);
    t.check("squishy: shape and volume recover after release", ge(m.shapeRecovery, 0.95) && ge(m.volumeRecovery, 0.95),
            "shape=" + f(m.shapeRecovery) + " volume=" + f(m.volumeRecovery));
    t.check("squishy: secondary springs settle", m.springsSettled && le(m.springOffset, 5e-3), "offset=" + f(m.springOffset, 5));

    c.touchDown(m.bodyCenter.x, m.bodyCenter.y);
    run(c, 3);
    c.touchUp();
    run(c, 120);
    t.check("squishy: tap makes the pet hop", ge(m.hopHeight, 0.15), "hopHeight=" + f(m.hopHeight));

    c.pinch(-0.25, 0.4, 0.25, 0.4);
    double knead = 0;
    for (int i = 0; i < 70; ++i) { c.step(); knead = std::max(knead, m.squish); }
    t.check("squishy: pinch kneads the body", ge(knead, 0.1) && !c.deforming(), "knead=" + f(knead));

    const Vec3 b = m.bodyCenter;
    c.touchDown(b.x, b.y + 0.2);
    for (int i = 0; i < 30; ++i) { c.touchMove(b.x + 0.01 * i, b.y + 0.2 + 0.008 * i); c.step(); }
    const double dragged = m.shapeRecovery;
    c.touchUp();
    t.check("squishy: drag deforms the body", le(dragged, 0.99), "shapeDuringDrag=" + f(dragged));
    run(c, 200);
    t.check("squishy: recovers after kneading", ge(m.shapeRecovery, 0.95) && ge(m.volumeRecovery, 0.95), "shape=" + f(m.shapeRecovery));

    c.touchDown(m.bodyCenter.x, m.bodyCenter.y);
    run(c, 60);
    const double held = m.squish;
    c.touchUp();
    t.check("squishy: holding a touch squishes", ge(held, 0.35), "heldSquish=" + f(held));
    run(c, 120);

    const double x0 = m.bodyCenter.x;
    tilt(c, 30);
    run(c, 90);
    const double ear = c.appendages()[0].spring.x();
    t.check("squishy: tilt leans the body and appendages", ge(m.bodyCenter.x - x0, 0.01) && ge(ear, 0.02),
            "dx=" + f(m.bodyCenter.x - x0) + " earX=" + f(ear));
    tilt(c, 0);
    c.shake(15, 15, 5);
    c.windGust(3, 0, 0);
    run(c, 150);
    t.check("squishy: remains valid after shake and wind", m.finite && m.invertedElements == 0 && ge(m.worstMinDetF, 1e-3),
            "worstMinDetF=" + f(m.worstMinDetF));
}

void testRibbon(TestSuite& t) {
    ClothRibbonCharmCase c;
    const auto& m = c.metrics();
    t.check("ribbon: tensionOnly, node LRA and air coupling are enabled",
            c.ribbon().tensionOnly() && c.ribbon().nodeLRAEnabled() && c.ribbon().airCouplingEnabled() && c.ribbon().hasWindField());
    run(c, 120);
    t.check("ribbon: charm hangs straight down at rest", le(std::abs(m.charmAngle), 0.02), "angle=" + f(m.charmAngle));

    const double rx0 = m.ribbonCentroid.x;
    tilt(c, 25);
    run(c, 300);
    t.check("ribbon: charm equilibrium follows the tilt", le(std::abs(m.charmAngle - m.expectedCharmAngle), 0.03),
            "angle=" + f(m.charmAngle) + " expected=" + f(m.expectedCharmAngle));
    t.check("ribbon: tilt drapes the ribbon sideways", ge(m.ribbonCentroid.x - rx0, 0.03), "dx=" + f(m.ribbonCentroid.x - rx0));
    tilt(c, -25);
    int contacts = 0;
    for (int i = 0; i < 300; ++i) { c.step(); contacts = std::max(contacts, m.obstacleContacts); }
    t.check("ribbon: opposite tilt mirrors the charm angle", le(std::abs(m.charmAngle - m.expectedCharmAngle), 0.03),
            "angle=" + f(m.charmAngle) + " expected=" + f(m.expectedCharmAngle));
    t.check("ribbon: obstacle contact occurs without tunneling", contacts > 0 && le(m.maxPenetration, 0.005),
            "contacts=" + std::to_string(contacts) + " maxPen=" + f(m.maxPenetration, 6));
    tilt(c, 0);
    run(c, 150);

    const Vec3 c0 = m.ribbonCentroid;
    c.windGust(0, 0, 6);
    run(c, 30);
    t.check("ribbon: wind gust billows the ribbon", ge(m.ribbonCentroid.z - c0.z, 0.1), "dz=" + f(m.ribbonCentroid.z - c0.z));
    run(c, 150);

    const Vec3 tip0 = c.charmTip();
    c.touchDown(tip0.x, tip0.y);
    const bool grabbedCharm = c.draggingCharm();
    for (int i = 0; i < 30; ++i) { c.touchMove(tip0.x + 0.01 * i, tip0.y + 0.006 * i); c.step(); }
    const double moved = (c.charmTip() - tip0).len();
    c.touchUp();
    t.check("ribbon: finger drags the charm", grabbedCharm && ge(moved, 0.15), "moved=" + f(moved));

    const Vec3 k0 = c.ribbonCorner();
    c.touchDown(k0.x, k0.y);
    const bool grabbedRibbon = c.draggingRibbon();
    for (int i = 0; i < 30; ++i) { c.touchMove(k0.x + 0.008 * i, k0.y + 0.01 * i); c.step(); }
    const double kmoved = (c.ribbonCorner() - k0).len();
    c.touchUp();
    t.check("ribbon: finger drags the ribbon corner", grabbedRibbon && ge(kmoved, 0.1), "moved=" + f(kmoved));

    c.touchDown(0.8, 0.3);
    for (int i = 0; i < 10; ++i) { c.touchMove(0.8 - 0.05 * i, 0.3); c.step(); }
    c.touchUp();
    run(c, 5);
    t.check("ribbon: swipe blows the ribbon", ge(m.ribbonMeanSpeed, 0.05), "meanSpeed=" + f(m.ribbonMeanSpeed));

    c.shake(20, 5, 5);
    c.step();
    t.check("ribbon: shake excites the charm", ge(m.charmSpeed, 0.5), "charmSpeed=" + f(m.charmSpeed));
    c.poke(0.3, 1.0);
    run(c, 20);
    c.pinch(-0.1, 0.8, 0.0, 0.9);
    run(c, 60);
    t.check("ribbon: pinch pull releases", !c.draggingRibbon());
    run(c, 360);
    t.check("ribbon: stretch stays bounded", le(m.peakRibbonStretch, 0.1), "peakStretch=" + f(m.peakRibbonStretch));
    t.check("ribbon: no obstacle tunneling", le(m.maxPenetration, 0.005), "maxPen=" + f(m.maxPenetration, 6));
    t.check("ribbon: damped rest when idle", le(m.ribbonMeanSpeed, 0.02) && le(m.charmSpeed, 0.05),
            "ribbon=" + f(m.ribbonMeanSpeed, 5) + " charm=" + f(m.charmSpeed, 5));
    t.check("ribbon: state stays finite", m.finite);
}

void testRigid(TestSuite& t) {
    MultiRigidStackFlingCase c;
    const auto& m = c.metrics();
    run(c, 300);
    t.check("rigid: stack settles into sleep with near-zero jitter", m.allAsleep && le(m.jitter, 1e-6) && le(m.maxSpeed, 1e-6),
            "awake=" + std::to_string(m.awakeCount) + " jitter=" + f(m.jitter, 8));
    t.check("rigid: collisions emit impulse events", m.collisionEvents > 0 && ge(m.peakCollisionImpulse, 1e-3) && ge(m.peakClosingSpeed, 0.2),
            "events=" + std::to_string(m.collisionEvents) + " impulse=" + f(m.peakCollisionImpulse) + " closing=" + f(m.peakClosingSpeed));

    const int id = m.bodyCount - 1;
    const double x = c.body(id).x, y = c.body(id).y;
    const uint64_t ev0 = m.collisionEvents;
    c.touchDown(x, y);
    const bool grabbed = c.draggedBody() == id;
    for (int i = 1; i <= 15; ++i) { c.touchMove(x + 0.06 * i, y + 0.08 * i); c.step(); }
    c.touchUp();
    const Vec2 want{0.06 * 60, 0.08 * 60};
    const Vec2 got{c.body(id).vx, c.body(id).vy};
    t.check("rigid: grab-and-fling transfers pointer velocity", grabbed && le((got - want).len(), 0.05 * want.len()),
            "fling=(" + f(got.x, 3) + ", " + f(got.y, 3) + ")");
    run(c, 300);
    t.check("rigid: fling triggers new collision events", m.collisionEvents > ev0,
            "events " + std::to_string(ev0) + " -> " + std::to_string(m.collisionEvents));
    t.check("rigid: bodies sleep again after the fling", m.allAsleep, "awake=" + std::to_string(m.awakeCount));

    int top = 0;
    for (int i = 1; i < m.bodyCount; ++i) if (c.body(i).y > c.body(top).y) top = i;
    c.poke(c.body(top).x - 0.1, c.body(top).y);
    c.step();
    t.check("rigid: tap nudges a body awake", !m.allAsleep && ge(m.maxSpeed, 1.0), "maxSpeed=" + f(m.maxSpeed));
    run(c, 200);
    c.shake(15, 20, 0);
    c.step();
    t.check("rigid: shake scatters the stack", m.awakeCount == m.bodyCount && ge(m.maxSpeed, 2.0), "maxSpeed=" + f(m.maxSpeed));
    run(c, 240);

    double cx0 = 0, cx1 = 0;
    for (int i = 0; i < m.bodyCount; ++i) cx0 += c.body(i).x;
    tilt(c, 60);
    run(c, 240);
    for (int i = 0; i < m.bodyCount; ++i) cx1 += c.body(i).x;
    t.check("rigid: tilt moves the bodies toward the low side", ge((cx1 - cx0) / m.bodyCount, 0.2), "dx=" + f((cx1 - cx0) / m.bodyCount));
    c.pinch(1.6, 0.8, 2.0, 0.8);
    c.windGust(-4, 2, 0);
    run(c, 150);
    c.touchDown(c.body(id).x, c.body(id).y);
    c.fling(100, 100);
    t.check("rigid: fling speed is clamped", le(m.flingVelocity.len(), c.config().maxFlingSpeed + 1e-9), "speed=" + f(m.flingVelocity.len()));
    run(c, 120);
    t.check("rigid: no wall tunneling", m.outOfBounds == 0 && c.world().computeStats().outOfBoundsCount == 0);
    t.check("rigid: event ring stays bounded", c.events().size() <= c.events().capacity() && c.events().overflowCount() == 0,
            "size=" + std::to_string(c.events().size()));
    t.check("rigid: state stays finite", m.finite);
}

void testWater(TestSuite& t) {
    WaterDropletWaveTouchCase c;
    const auto& m = c.metrics();
    run(c, 60);
    t.check("water: calm pool starts flat", le(m.waveHeight, 1e-6), "wave=" + f(m.waveHeight, 8));
    const Vec2 d0 = m.dropletCenter;
    t.check("water: droplets rest on the glass at neutral tilt", m.dropletClusters == c.config().droplets,
            "clusters=" + std::to_string(m.dropletClusters));

    const double h0 = m.floatHeave;
    const Vec3 toy = c.toy().position;
    const double far0 = c.surfaceHeight(toy.x, toy.z);
    c.touchDown(toy.x - 0.7, toy.z);
    c.touchUp();
    double heave = 0, far = 0;
    for (int i = 0; i < 120; ++i) {
        c.step();
        heave = std::max(heave, std::abs(m.floatHeave - h0));
        far = std::max(far, std::abs(c.surfaceHeight(toy.x, toy.z) - far0));
    }
    t.check("water: touch spawns a wave crest", ge(m.peakWaveHeight, 0.02), "peakWave=" + f(m.peakWaveHeight));
    t.check("water: the crest propagates to the toy", ge(far, 0.005), "crestAtToy=" + f(far));
    t.check("water: the toy rides the ripple", ge(heave, 0.004) && ge(m.peakFloatTilt, 0.5),
            "heave=" + f(heave) + " tiltDeg=" + f(m.peakFloatTilt, 3));
    t.check("water: ripple conserves pool volume", le(std::abs(m.waterVolumeDrift), 1e-9), "drift=" + f(m.waterVolumeDrift, 12));

    c.dropToy(0, 0, 0.8);
    run(c, 360);
    t.check("water: dropped toy settles at the Archimedes draft", le(std::abs(m.floatDraft - m.expectedDraft), 0.01),
            "draft=" + f(m.floatDraft) + " expected=" + f(m.expectedDraft));
    t.check("water: toy splash emits an event", m.eventCount > 0, "events=" + std::to_string(m.eventCount));

    c.touchDown(-1.0, -0.6);
    for (int i = 0; i < 40; ++i) { c.touchMove(-1.0 + 0.04 * i, -0.6); c.step(); }
    c.touchUp();
    t.check("water: drag leaves a wake", ge(m.waveHeight, 0.01), "wave=" + f(m.waveHeight));
    t.check("water: droplets stay put without tilt", le((m.dropletCenter - d0).len(), 0.02), "drift=" + f((m.dropletCenter - d0).len()));

    tilt(c, 30);
    run(c, 180);
    const Vec2 dd = m.dropletCenter - d0;
    const Vec2 g = c.gravity().normalized();
    t.check("water: tilt slides droplets along the tilt", ge(dd.dot(g), 0.2), "shift=" + f(dd.dot(g)));
    t.check("water: tilt biases the pool surface", ge(m.waterBias, 0.01), "bias=" + f(m.waterBias));
    t.check("water: droplets coalesce as they gather", m.dropletClusters < c.config().droplets, "clusters=" + std::to_string(m.dropletClusters));
    tilt(c, -30);
    c.shake(10, 20, 0);
    c.poke(0.5, -0.5);
    c.pinch(-0.2, 0.2, 0.2, 0.2);
    c.windGust(3, 0, 0);
    run(c, 180);
    t.check("water: droplets remain inside the glass", m.outOfBounds == 0);
    t.check("water: state stays finite", m.finite);
}

void script(BusinessCaseRunner& r) {
    for (int i = 0; i < 90; ++i) {
        if (i == 10) r.setTiltGravity(3.0, -9.3);
        if (i == 20) r.shake(10, 15, 2);
        if (i == 30) r.poke(0.4, 0.5);
        if (i == 40) r.windGust(2, 0, 2);
        if (i == 50) r.pinch(0.2, 0.4, 0.6, 0.4);
        if (i == 60) r.touchDown(0.4, 0.5);
        if (i > 60 && i < 75) r.touchMove(0.4 + 0.01 * (i - 60), 0.5);
        if (i == 75) r.touchUp();
        r.step();
    }
}

void testRunner(TestSuite& t) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (int k = 0; k < kBusinessCaseCount; ++k) {
        const auto kind = static_cast<BusinessCaseKind>(k);
        const std::string name = businessCaseName(kind);
        BusinessCaseRunner a(kind), b(kind);
        const uint64_t h0 = a.stateHash();
        script(a);
        script(b);
        t.check(name + ": deterministic replay", a.stateHash() == b.stateHash() && a.stateHash() != h0 && a.metrics().finite);
        a.reset();
        t.check(name + ": reset restores the initial state", a.stateHash() == h0);

        const bool rejected = !a.setTiltGravity(nan, 0) && !a.shake(inf, 0, 0) && !a.touchDown(nan, 0) &&
                              !a.poke(0, 0, nan) && !a.pinch(0, 0, inf, 0) && !a.windGust(nan, 0, 0) && !a.touchMove(0, 0);
        a.step(nan);
        a.step(-1);
        t.check(name + ": non-finite inputs are rejected", rejected && a.stateHash() == h0 && a.metrics().frame == 0);

        BusinessCaseSnapshot s;
        a.snapshot(s);
        const bool has = !s.particles.empty() || !s.bodies.empty() || !s.meshes.empty();
        t.check(name + ": snapshot exposes geometry", has && s.kind == kind);
    }
    BusinessCaseRunner r;
    r.select(BusinessCaseKind::WaterDropletWaveTouch);
    t.check("runner switches cases", r.water() != nullptr && r.acrylic() == nullptr && r.kind() == BusinessCaseKind::WaterDropletWaveTouch);
}

} // namespace

int main() {
    TestSuite suite("business_cases");
    testAcrylic(suite);
    testSquishy(suite);
    testRibbon(suite);
    testRigid(suite);
    testWater(suite);
    testRunner(suite);
    std::cout << "business_cases: " << suite.passedCount() << "/" << suite.totalCount() << "\n";
    return suite.allPassed() ? 0 : 1;
}
