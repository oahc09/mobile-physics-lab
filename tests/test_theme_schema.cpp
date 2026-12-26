#include "mphys_ext/theme_schema/mphys_theme_schema.hpp"
#include "mphys/test_framework.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <string>

#ifndef MPHYS_THEME_SAMPLE_DIR
#define MPHYS_THEME_SAMPLE_DIR "samples/themes"
#endif

using namespace mphys_theme;

namespace {

bool hasDiag(const std::vector<ThemeDiagnostic>& ds, const std::string& needle) {
    for (const auto& d : ds) {
        if (d.str().find(needle) != std::string::npos) return true;
    }
    return false;
}

std::string samplePath(const char* name) { return std::string(MPHYS_THEME_SAMPLE_DIR) + "/" + name; }

bool near(double a, double b, double eps = 1e-9) { return std::fabs(a - b) <= eps; }

bool sameConfig(const ThemeConfig& a, const ThemeConfig& b) {
    if (a.schemaVersion != b.schemaVersion || a.name != b.name) return false;
    const auto& wa = a.world; const auto& wb = b.world;
    if (!near(wa.width, wb.width) || !near(wa.height, wb.height) || !near(wa.wallThickness, wb.wallThickness) ||
        !near(wa.restitution, wb.restitution) || !near(wa.friction, wb.friction) ||
        !near(wa.gravityX, wb.gravityX) || !near(wa.gravityY, wb.gravityY) ||
        wa.substeps != wb.substeps || wa.solverIters != wb.solverIters ||
        wa.sleep.enabled != wb.sleep.enabled || !near(wa.sleep.linearThreshold, wb.sleep.linearThreshold) ||
        !near(wa.sleep.angularThreshold, wb.sleep.angularThreshold) || !near(wa.sleep.timeToSleep, wb.sleep.timeToSleep) ||
        !near(wa.sleep.wakeGravityDelta, wb.sleep.wakeGravityDelta)) return false;
    const auto& sa = a.sensor; const auto& sb = b.sensor;
    if (!near(sa.tiltFilterAlpha, sb.tiltFilterAlpha) || !near(sa.tiltDeadZone, sb.tiltDeadZone) ||
        !near(sa.gravityScale, sb.gravityScale) || !near(sa.shakeThreshold, sb.shakeThreshold) ||
        !near(sa.shakeCooldown, sb.shakeCooldown) || !near(sa.shakeImpulse, sb.shakeImpulse) ||
        !near(sa.maxShakeSpeed, sb.maxShakeSpeed)) return false;
    if (a.bodies.size() != b.bodies.size() || a.avoidance.size() != b.avoidance.size() ||
        a.springs.size() != b.springs.size()) return false;
    for (size_t i = 0; i < a.bodies.size(); ++i) {
        const auto& x = a.bodies[i]; const auto& y = b.bodies[i];
        if (x.id != y.id || x.shape != y.shape || !near(x.x, y.x) || !near(x.y, y.y) || !near(x.angle, y.angle) ||
            !near(x.width, y.width) || !near(x.height, y.height) || !near(x.radius, y.radius) ||
            !near(x.cornerRadius, y.cornerRadius) || x.hasMass != y.hasMass || !near(x.mass, y.mass) ||
            !near(x.density, y.density) || !near(x.restitution, y.restitution) || !near(x.friction, y.friction) ||
            x.motion != y.motion || x.tag != y.tag) return false;
    }
    for (size_t i = 0; i < a.avoidance.size(); ++i) {
        const auto& x = a.avoidance[i]; const auto& y = b.avoidance[i];
        if (x.id != y.id || !near(x.cx, y.cx) || !near(x.cy, y.cy) || !near(x.halfW, y.halfW) ||
            !near(x.halfH, y.halfH) || !near(x.cornerRadius, y.cornerRadius) || x.enabled != y.enabled) return false;
    }
    for (size_t i = 0; i < a.springs.size(); ++i) {
        const auto& x = a.springs[i]; const auto& y = b.springs[i];
        if (x.id != y.id || !near(x.response, y.response) || !near(x.dampingRatio, y.dampingRatio) ||
            !near(x.mass, y.mass) || x.dims != y.dims || x.rubberBandEnabled != y.rubberBandEnabled ||
            !near(x.rubberBandDimension, y.rubberBandDimension) || !near(x.rubberBandCoefficient, y.rubberBandCoefficient)) return false;
        for (int k = 0; k < 4; ++k) {
            if (!near(x.initialPos[k], y.initialPos[k]) || !near(x.targetPos[k], y.targetPos[k])) return false;
        }
    }
    return true;
}

// Steps 120 frames; returns false if any state is non-finite or a body escaped the screen.
bool simulate120(ThemeInstance& inst, std::string& detail) {
    const double dt = 1.0 / 60.0;
    int maxOob = 0;
    for (int f = 0; f < 120; ++f) {
        // Gentle tilt sweep plus one shake, to exercise sensor paths.
        const double tilt = 3.0 * std::sin(0.05 * f);
        inst.applyTilt(tilt, -9.8);
        if (f == 40) inst.world->feedShakeAccel(18.0, 6.0);
        inst.step(dt);
        const auto st = inst.world->computeStats();
        maxOob = std::max(maxOob, st.outOfBoundsCount);
        for (const auto& b : inst.world->rawBodies()) {
            if (!std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.th) ||
                !std::isfinite(b.vx) || !std::isfinite(b.vy) || !std::isfinite(b.w)) {
                detail = "non-finite body state at frame " + std::to_string(f);
                return false;
            }
        }
        for (const auto& s : inst.springs) {
            if (s.dims <= 1) {
                if (!std::isfinite(s.spring1d.position) || !std::isfinite(s.spring1d.velocity)) {
                    detail = "non-finite spring at frame " + std::to_string(f);
                    return false;
                }
            } else {
                double p[4] = {0, 0, 0, 0};
                s.springNd.position(p);
                for (int k = 0; k < s.dims; ++k) {
                    if (!std::isfinite(p[k])) { detail = "non-finite ND spring"; return false; }
                }
            }
        }
    }
    const auto st = inst.world->computeStats();
    detail = "bodies=" + std::to_string(st.dynamicCount) + " springs=" + std::to_string(inst.springs.size()) +
             " maxOutOfBounds=" + std::to_string(maxOob) + " asleep=" + (st.allAsleep ? "yes" : "no");
    return maxOob == 0;
}

}  // namespace

int main() {
    mphys::TestSuite suite("theme_schema");
    std::cout << "=== theme_schema (C2) ===\n";

    // ---- valid samples ----
    for (const char* name : {"lockscreen_badges.json", "liquid_bubbles.json", "spring_cards.json"}) {
        ThemeLoadResult r = loadThemeConfigFromFile(samplePath(name));
        suite.check(std::string("sample ") + name + " loads with 0 errors",
                    r.ok && r.errorCount() == 0, r.ok ? ("warnings=" + std::to_string(r.warningCount())) : r.summary());
        if (!r.ok) continue;
        ThemeInstance inst = buildThemeInstance(r.config);
        size_t dynExpected = 0, staticExpected = 0;
        for (const auto& b : r.config.bodies) (b.motion == ThemeMotion::Static ? staticExpected : dynExpected)++;
        const bool counts = inst.ok && inst.world &&
                            inst.world->dynamicBodyCount() == static_cast<int>(dynExpected) &&
                            inst.world->avoidanceRegionCount() == static_cast<int>(r.config.avoidance.size() + staticExpected) &&
                            inst.springs.size() == r.config.springs.size();
        suite.check(std::string("sample ") + name + " instantiates world + springs", counts,
                    inst.world ? ("dynamic=" + std::to_string(inst.world->dynamicBodyCount()) +
                                  " avoidance=" + std::to_string(inst.world->avoidanceRegionCount()) +
                                  " springs=" + std::to_string(inst.springs.size())) : "no world");
        if (!counts) continue;
        std::string detail;
        const bool ok = simulate120(inst, detail);
        suite.check(std::string("sample ") + name + " steps 120 frames finite, 0 out-of-bounds", ok, detail);

        // Round trip through serialization.
        const std::string text = writeThemeConfigToString(r.config);
        ThemeLoadResult r2 = loadThemeConfigFromString(text);
        suite.check(std::string("sample ") + name + " round-trips through write/load",
                    r2.ok && r2.errorCount() == 0 && sameConfig(r.config, r2.config), r2.summary());
    }

    // ---- defaults ----
    {
        ThemeLoadResult r = loadThemeConfigFromString("{\"schemaVersion\": 1}");
        ThemeConfig def;
        suite.check("minimal config fills documented defaults", r.ok && sameConfig(r.config, def), r.summary());
        const mphys::ThemeRigid2DConfig wc = makeThemeWorldConfig(r.config);
        const mphys::ThemeRigid2DConfig ref;
        suite.check("defaults map onto ThemeRigid2DConfig defaults",
                    near(wc.width, ref.width) && near(wc.height, ref.height) &&
                    near(wc.initialGravity.y, ref.initialGravity.y) && near(wc.tiltFilterAlpha, ref.tiltFilterAlpha) &&
                    near(wc.tiltDeadZone, ref.tiltDeadZone) && near(wc.shakeThreshold, ref.shakeThreshold) &&
                    near(wc.shakeCooldownSec, ref.shakeCooldownSec) && near(wc.shakeImpulseScale, ref.shakeImpulseScale) &&
                    near(wc.defaultRestitution, ref.defaultRestitution) && near(wc.defaultFriction, ref.defaultFriction) &&
                    wc.sleep.enabled == ref.sleep.enabled && near(wc.sleep.timeToSleep, ref.sleep.timeToSleep));
        ThemeInstance inst = buildThemeInstance(r.config);
        std::string detail;
        suite.check("empty default theme builds and steps", inst.ok && simulate120(inst, detail), detail);
    }

    // ---- field mapping ----
    {
        ThemeLoadResult r = loadThemeConfigFromString(R"({
          "schemaVersion": 1,
          "world": {"gravity": [0, -10], "restitution": 0.3, "friction": 0.2},
          "sensor": {"gravityScale": 0.5, "shakeCooldown": 0.9, "shakeImpulse": 0.7},
          "bodies": [
            {"shape": "circle", "x": 1.0, "y": 1.0, "radius": 0.25, "mass": 0.5},
            {"shape": "RoundedRect", "position": [2.0, 1.0], "width": 0.6, "height": 0.4, "radius": 0.1, "restitution": 0.9}
          ],
          "springs": [{"response": 0.4, "dampingRatio": 0.5, "initialPos": 2.0, "targetPos": 5.0}]
        })");
        suite.check("alternate spellings (x/y, width/height, radius as cornerRadius, case) accepted", r.ok, r.summary());
        if (r.ok) {
            ThemeInstance inst = buildThemeInstance(r.config);
            const auto& c = inst.world->config();
            suite.check("world/sensor fields reach ThemeRigid2DConfig (gravity scaled)",
                        near(c.initialGravity.y, -5.0) && near(c.defaultRestitution, 0.3) &&
                        near(c.defaultFriction, 0.2) && near(c.shakeCooldownSec, 0.9) && near(c.shakeImpulseScale, 0.7));
            mphys::ThemeBodyTransform t0, t1;
            inst.world->getBodyTransform(0, t0);
            inst.world->getBodyTransform(1, t1);
            suite.check("body shapes and sizes instantiated",
                        t0.shape == mphys::ShapeType2D::Circle && near(t0.radius, 0.25) &&
                        t1.shape == mphys::ShapeType2D::RoundedRect && near(t1.hx, 0.3) && near(t1.hy, 0.2) && near(t1.radius, 0.1));
            const auto& raw = inst.world->rawBodies();
            // dynamic bodies follow the 4 walls
            const double area = themeBodyArea(r.config.bodies[0]);
            suite.check("mass converted to density", near(raw[4].m, 0.5, 1e-9), "mass=" + mphys::fmtDouble(raw[4].m, 6) + " area=" + mphys::fmtDouble(area, 6));
            suite.check("per-body restitution overrides world default", near(raw[5].restitution, 0.9) && near(raw[4].restitution, 0.3));
            const auto& s = inst.springs[0].spring1d;
            suite.check("spring starts at initialPos heading to targetPos",
                        near(s.position, 2.0) && near(s.target, 5.0) && near(s.params.response(), 0.4, 1e-9) &&
                        near(s.params.dampingRatio(), 0.5, 1e-9));
            for (int i = 0; i < 240; ++i) inst.step(1.0 / 60.0);
            suite.check("spring converges to target", std::fabs(inst.springs[0].spring1d.position - 5.0) < 1e-3,
                        "pos=" + mphys::fmtDouble(inst.springs[0].spring1d.position, 6));
        }
    }

    // ---- static bodies ----
    {
        ThemeLoadResult r = loadThemeConfigFromFile(samplePath("lockscreen_badges.json"));
        if (r.ok) {
            ThemeInstance inst = buildThemeInstance(r.config);
            int staticIdx = -1;
            for (size_t i = 0; i < r.config.bodies.size(); ++i) if (r.config.bodies[i].motion == ThemeMotion::Static) staticIdx = static_cast<int>(i);
            bool ok = staticIdx >= 0 && inst.bodyDynamicIds[staticIdx] == -1 && inst.bodyAvoidanceIds[staticIdx] >= 0;
            mphys::ThemeAvoidanceRegion reg;
            if (ok) ok = inst.world->getAvoidanceRegion(inst.bodyAvoidanceIds[staticIdx], reg) && near(reg.halfW, 1.6) && near(reg.halfH, 0.1);
            suite.check("static box body maps to a static avoidance region", ok);
        }
    }

    // ---- invalid configs ----
    struct Bad { const char* name; std::string json; const char* needle; };
    const std::string bodyPrefix = "{\"schemaVersion\": 1, \"bodies\": [";
    std::vector<Bad> bad = {
        {"malformed JSON (truncated)", "{\"schemaVersion\": 1, \"bodies\": [", "malformed JSON"},
        {"malformed JSON (trailing comma)", "{\"schemaVersion\": 1,}", "malformed JSON"},
        {"malformed JSON (NaN token)", "{\"schemaVersion\": 1, \"world\": {\"width\": NaN}}", "malformed JSON"},
        {"malformed JSON (Infinity token)", "{\"schemaVersion\": 1, \"world\": {\"width\": Infinity}}", "malformed JSON"},
        {"empty input", "", "malformed JSON"},
        {"root not an object", "[1, 2, 3]", "root must be a JSON object"},
        {"missing schemaVersion", "{\"world\": {}}", "schemaVersion: missing required field"},
        {"unsupported schemaVersion", "{\"schemaVersion\": 2}", "unsupported schemaVersion 2"},
        {"schemaVersion wrong type", "{\"schemaVersion\": \"1\"}", "expected number"},
        {"Inf via overflow literal", "{\"schemaVersion\": 1, \"world\": {\"width\": 1e999}}", "malformed JSON"},
        {"negative radius", bodyPrefix + "{\"shape\": \"circle\", \"position\": [1, 1], \"radius\": -0.2}]}", "bodies[0].radius: radius must be positive"},
        {"negative mass", bodyPrefix + "{\"shape\": \"box\", \"position\": [1, 1], \"size\": [0.3, 0.3], \"mass\": -1}]}", "bodies[0].mass: mass must be positive"},
        {"zero density", bodyPrefix + "{\"shape\": \"box\", \"position\": [1, 1], \"size\": [0.3, 0.3], \"density\": 0}]}", "density must be positive"},
        {"negative box size", bodyPrefix + "{\"shape\": \"box\", \"position\": [1, 1], \"size\": [-0.3, 0.3]}]}", "width must be positive"},
        {"out-of-bounds body", bodyPrefix + "{\"shape\": \"circle\", \"position\": [3.55, 1], \"radius\": 0.2}]}", "out of bounds"},
        {"body above screen", bodyPrefix + "{\"shape\": \"box\", \"position\": [1, 6.5], \"size\": [0.3, 0.3]}]}", "out of bounds"},
        {"unknown shape", bodyPrefix + "{\"shape\": \"triangle\", \"position\": [1, 1]}]}", "unknown shape type 'triangle'"},
        {"missing shape", bodyPrefix + "{\"position\": [1, 1]}]}", "bodies[0].shape: missing required field"},
        {"missing position", bodyPrefix + "{\"shape\": \"circle\", \"radius\": 0.2}]}", "bodies[0].position: missing required field"},
        {"unknown field", "{\"schemaVersion\": 1, \"world\": {\"gravty\": [0, -1]}}", "world.gravty: unknown field"},
        {"wrong type", "{\"schemaVersion\": 1, \"sensor\": {\"tiltFilterAlpha\": \"fast\"}}", "expected number, got string"},
        {"alpha out of range", "{\"schemaVersion\": 1, \"sensor\": {\"tiltFilterAlpha\": 1.5}}", "sensor.tiltFilterAlpha: value 1.5 out of range"},
        {"restitution out of range", "{\"schemaVersion\": 1, \"world\": {\"restitution\": 1.7}}", "world.restitution"},
        {"kinematic unsupported", bodyPrefix + "{\"shape\": \"box\", \"position\": [1, 1], \"size\": [0.3, 0.3], \"kinematic\": true}]}", "kinematic bodies are not supported"},
        {"static circle unsupported", bodyPrefix + "{\"shape\": \"circle\", \"position\": [1, 1], \"radius\": 0.2, \"static\": true}]}", "static circle"},
        {"corner radius too large", bodyPrefix + "{\"shape\": \"roundedRect\", \"position\": [1, 1], \"size\": [0.3, 0.3], \"cornerRadius\": 0.4}]}", "cornerRadius"},
        {"spring bad response", "{\"schemaVersion\": 1, \"springs\": [{\"response\": 0}]}", "springs[0].response: response must be positive"},
        {"spring negative damping", "{\"schemaVersion\": 1, \"springs\": [{\"dampingRatio\": -0.2}]}", "springs[0].dampingRatio"},
        {"spring dimension mismatch", "{\"schemaVersion\": 1, \"springs\": [{\"initialPos\": [0, 0], \"targetPos\": 1}]}", "does not match"},
        {"avoidance missing size", "{\"schemaVersion\": 1, \"avoidance\": [{\"center\": [1, 1]}]}", "avoidance[0].size: missing required field"},
        {"duplicate key", "{\"schemaVersion\": 1, \"schemaVersion\": 1}", "malformed JSON"},
    };
    for (const auto& b : bad) {
        ThemeLoadResult r = loadThemeConfigFromString(b.json);
        const bool rejected = !r.ok && r.errorCount() > 0 && !r.summary().empty();
        const bool mentions = hasDiag(r.diagnostics, b.needle);
        suite.check(std::string("reject ") + b.name, rejected && mentions, r.summary());
    }
    {
        ThemeLoadResult r = loadThemeConfigFromFile(samplePath("does_not_exist.json"));
        suite.check("reject missing file", !r.ok && hasDiag(r.diagnostics, "cannot open theme file"), r.summary());
    }
    {
        // Programmatic configs can carry NaN/Inf that JSON text cannot express.
        ThemeConfig c;
        c.bodies.push_back(ThemeBodyDesc{});
        c.bodies[0].x = std::numeric_limits<double>::quiet_NaN();
        c.bodies[0].radius = std::numeric_limits<double>::infinity();
        c.bodies[0].shape = mphys::ShapeType2D::Circle;
        c.sensor.gravityScale = -std::numeric_limits<double>::infinity();
        auto ds = validateThemeConfig(c);
        ThemeInstance inst = buildThemeInstance(c);
        suite.check("programmatic NaN/Inf rejected by validator and builder",
                    hasDiag(ds, "bodies[0].position[0]: value must be finite") &&
                    hasDiag(ds, "bodies[0].radius: value must be finite") &&
                    hasDiag(ds, "sensor.gravityScale: value must be finite") && !inst.ok && !inst.world,
                    "");
    }
    {
        // Multiple errors are all reported, not just the first.
        ThemeLoadResult r = loadThemeConfigFromString(
            "{\"schemaVersion\": 7, \"bodies\": [{\"shape\": \"circle\", \"position\": [1, 1], \"radius\": -1}, {\"shape\": \"hex\", \"position\": [1, 1]}]}");
        suite.check("validator reports all errors together", !r.ok && r.errorCount() >= 3,
                    "errors=" + std::to_string(r.errorCount()));
    }
    {
        // Fuzz-ish: random truncations / byte flips never crash.
        ThemeLoadResult base = loadThemeConfigFromFile(samplePath("spring_cards.json"));
        const std::string text = writeThemeConfigToString(base.config, false);
        int crashes = 0;
        unsigned seed = 12345u;
        for (int i = 0; i < 2000; ++i) {
            seed = seed * 1664525u + 1013904223u;
            std::string s = text.substr(0, seed % (text.size() + 1));
            if (!s.empty()) {
                seed = seed * 1664525u + 1013904223u;
                s[seed % s.size()] = static_cast<char>((seed >> 8) & 0x7F);
            }
            try {
                ThemeLoadResult r = loadThemeConfigFromString(s);
                if (r.ok) {
                    ThemeInstance inst = buildThemeInstance(r.config);
                    (void)inst;
                }
            } catch (...) {
                ++crashes;
            }
        }
        suite.check("2000 mutated/truncated inputs never throw", crashes == 0, "crashes=" + std::to_string(crashes));
    }

    std::printf("theme_schema: %d / %d PASSED\n", suite.passedCount(), suite.totalCount());
    return suite.allPassed() ? 0 : 1;
}
