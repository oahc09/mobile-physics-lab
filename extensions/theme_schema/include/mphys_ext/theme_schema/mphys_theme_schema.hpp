#pragma once

// ============================================================================
// theme_schema (C2): declarative JSON theme configuration for interactive
// themes. Parses with the repository's zero-dependency json_lite parser,
// validates strictly with human-readable diagnostics, and instantiates a
// ThemeRigid2DWorld plus UiSpring instances from the validated config.
//
// Loading never throws: malformed JSON, wrong types, missing fields and
// out-of-range values are all reported as diagnostics.
// ============================================================================

#include "mphys/theme_rigid2d.hpp"
#include "mphys/ui_spring.hpp"

#include <memory>
#include <string>
#include <vector>

namespace mphys_theme {

constexpr int kThemeSchemaVersion = 1;

enum class ThemeMotion : int { Dynamic = 0, Static = 1, Kinematic = 2 };

struct ThemeSleepDesc {
    bool enabled = true;
    double linearThreshold = 0.14;   // m/s
    double angularThreshold = 0.28;  // rad/s
    double timeToSleep = 0.35;       // s
    double wakeGravityDelta = 0.45;  // m/s^2
};

struct ThemeWorldDesc {
    double width = 3.6;          // m, >= 0.5
    double height = 6.4;         // m, >= 0.5
    double wallThickness = 1.0;  // m, >= 0.2
    double restitution = 0.10;   // [0, 1], default for bodies and walls
    double friction = 0.45;      // [0, 5], default for bodies and walls
    double gravityX = 0.0;       // m/s^2
    double gravityY = -10.0;     // m/s^2
    int substeps = 4;            // [1, 64]
    int solverIters = 2;         // [1, 64]
    ThemeSleepDesc sleep;
};

struct ThemeSensorDesc {
    double tiltFilterAlpha = 0.18;  // (0, 1]
    double tiltDeadZone = 0.45;     // m/s^2, >= 0
    double gravityScale = 1.0;      // multiplier applied to world gravity and tilt input, [0, 10]
    double shakeThreshold = 14.0;   // m/s^2, > 0
    double shakeCooldown = 0.45;    // s, >= 0
    double shakeImpulse = 0.35;     // (m/s) per (m/s^2), >= 0
    double maxShakeSpeed = 7.5;     // m/s, >= 0
};

struct ThemeBodyDesc {
    std::string id;
    mphys::ShapeType2D shape = mphys::ShapeType2D::Box;
    double x = 0.0;
    double y = 0.0;
    double angle = 0.0;         // rad
    double width = 0.45;        // Box / RoundedRect, >= 0.04
    double height = 0.45;       // Box / RoundedRect, >= 0.04
    double radius = 0.22;       // Circle radius (>= 0.02)
    double cornerRadius = 0.0;  // RoundedRect corner radius
    double density = 1.0;       // > 0
    bool hasMass = false;       // true when "mass" was given instead of "density"
    double mass = 0.0;          // kg, > 0 (converted to density at build time)
    double restitution = -1.0;  // < 0: use world.restitution
    double friction = -1.0;     // < 0: use world.friction
    ThemeMotion motion = ThemeMotion::Dynamic;
    unsigned tag = 0;
};

struct ThemeAvoidanceDesc {
    std::string id;
    double cx = 0.0;
    double cy = 0.0;
    double halfW = 0.5;         // >= 0.02
    double halfH = 0.25;        // >= 0.02
    double cornerRadius = 0.08;
    bool enabled = true;
};

struct ThemeSpringDesc {
    std::string id;
    double response = 0.5;       // s, > 0
    double dampingRatio = 1.0;   // >= 0
    double mass = 1.0;           // > 0
    int dims = 1;                // 1..4
    double initialPos[4] = {0.0, 0.0, 0.0, 0.0};
    double targetPos[4] = {0.0, 0.0, 0.0, 0.0};
    bool rubberBandEnabled = false;
    double rubberBandDimension = 1.0;    // > 0
    double rubberBandCoefficient = 0.55; // > 0
};

struct ThemeConfig {
    int schemaVersion = kThemeSchemaVersion;
    std::string name;
    ThemeWorldDesc world;
    ThemeSensorDesc sensor;
    std::vector<ThemeBodyDesc> bodies;
    std::vector<ThemeAvoidanceDesc> avoidance;
    std::vector<ThemeSpringDesc> springs;
};

enum class ThemeSeverity { Error, Warning };

struct ThemeDiagnostic {
    ThemeSeverity severity = ThemeSeverity::Error;
    std::string path;     // JSON path, e.g. "bodies[2].radius"
    std::string message;  // human-readable explanation
    std::string str() const;  // "error: bodies[2].radius: ..."
};

struct ThemeLoadResult {
    bool ok = false;  // true when there is no Error diagnostic
    ThemeConfig config;
    std::vector<ThemeDiagnostic> diagnostics;
    int errorCount() const;
    int warningCount() const;
    // All diagnostics, one per line.
    std::string summary() const;
};

// Parse + validate. Never throws.
ThemeLoadResult loadThemeConfigFromString(const std::string& jsonText);
ThemeLoadResult loadThemeConfigFromFile(const std::string& path);

// Validate an in-memory config (e.g. built programmatically, may contain NaN/Inf).
std::vector<ThemeDiagnostic> validateThemeConfig(const ThemeConfig& cfg);

// Serialize a config to JSON (pretty by default). Round-trips through the loader.
std::string writeThemeConfigToString(const ThemeConfig& cfg, bool pretty = true);

// ---------------- Builders ----------------

// Maps world + sensor settings onto ThemeRigid2DConfig (gravity scaled by sensor.gravityScale).
mphys::ThemeRigid2DConfig makeThemeWorldConfig(const ThemeConfig& cfg);

struct ThemeInstance {
    bool ok = false;
    std::unique_ptr<mphys::ThemeRigid2DWorld> world;
    // One spring per config spring, in config order. dims == 1 uses spring1d,
    // dims >= 2 uses springNd (components beyond dims are unused).
    struct Spring {
        std::string id;
        int dims = 1;
        mphys::UiSpring spring1d;
        mphys::UiSpringND springNd;
        bool rubberBandEnabled = false;
        double rubberBandDimension = 1.0;
        double rubberBandCoefficient = 0.55;
        // Applies the configured rubber band to an offset (identity when disabled).
        double rubberBand(double offset) const;
    };
    std::vector<Spring> springs;
    // Config body index -> dynamic body id, or -1 for static bodies (mapped to avoidance regions).
    std::vector<int> bodyDynamicIds;
    // Config body index -> avoidance region id for static bodies, -1 otherwise.
    std::vector<int> bodyAvoidanceIds;
    // Config avoidance index -> avoidance region id.
    std::vector<int> avoidanceIds;
    double gravityScale = 1.0;
    std::vector<ThemeDiagnostic> diagnostics;

    // Feeds a raw tilt gravity sample, multiplied by gravityScale.
    void applyTilt(double gx, double gy);
    // Advances the world and all springs by dt.
    void step(double dt);
};

// Validates cfg, then builds the world and springs. On validation errors ok == false
// and world == nullptr. Never throws.
ThemeInstance buildThemeInstance(const ThemeConfig& cfg);

// Area (m^2) of a body shape as the engine computes mass.
double themeBodyArea(const ThemeBodyDesc& body);

}  // namespace mphys_theme
