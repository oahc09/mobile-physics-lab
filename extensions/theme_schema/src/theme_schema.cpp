#include "mphys_ext/theme_schema/mphys_theme_schema.hpp"

#include "mphys_ext/gym/json_lite.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>

namespace mphys_theme {

namespace {

using mphys_gym::Json;
constexpr double kPi = 3.14159265358979323846;

std::string num(double v) {
    std::ostringstream os;
    os.precision(10);
    os << v;
    return os.str();
}

struct Diag {
    std::vector<ThemeDiagnostic> list;
    void error(const std::string& path, const std::string& msg) {
        list.push_back({ThemeSeverity::Error, path, msg});
    }
    void warning(const std::string& path, const std::string& msg) {
        list.push_back({ThemeSeverity::Warning, path, msg});
    }
    bool hasErrors() const {
        for (const auto& d : list) if (d.severity == ThemeSeverity::Error) return true;
        return false;
    }
};

std::string joinPath(const std::string& base, const std::string& key) {
    return base.empty() ? key : base + "." + key;
}

std::string indexPath(const std::string& base, size_t i) {
    return base + "[" + std::to_string(i) + "]";
}

const char* typeName(Json::Type t) {
    switch (t) {
        case Json::Type::Null: return "null";
        case Json::Type::Bool: return "bool";
        case Json::Type::Number: return "number";
        case Json::Type::String: return "string";
        case Json::Type::Array: return "array";
        case Json::Type::Object: return "object";
    }
    return "unknown";
}

void checkUnknownKeys(const Json& obj, const std::string& path,
                      const std::vector<std::string>& allowed, Diag& d) {
    for (const auto& kv : obj.members()) {
        if (std::find(allowed.begin(), allowed.end(), kv.first) == allowed.end()) {
            d.error(joinPath(path, kv.first), "unknown field");
        }
    }
}

bool readNumber(const Json& obj, const std::string& key, const std::string& path,
                double& out, Diag& d, bool required = false) {
    const Json* v = obj.find(key);
    const std::string p = joinPath(path, key);
    if (!v) {
        if (required) d.error(p, "missing required field");
        return false;
    }
    if (!v->isNumber()) {
        d.error(p, std::string("expected number, got ") + typeName(v->type()));
        return false;
    }
    if (!std::isfinite(v->asNumber())) {
        d.error(p, "value must be finite (NaN/Inf not allowed)");
        return false;
    }
    out = v->asNumber();
    return true;
}

bool readInt(const Json& obj, const std::string& key, const std::string& path,
             int& out, Diag& d, bool required = false) {
    double v = 0.0;
    if (!readNumber(obj, key, path, v, d, required)) return false;
    if (v != std::floor(v) || std::fabs(v) > 1e9) {
        d.error(joinPath(path, key), "expected integer, got " + num(v));
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool readBool(const Json& obj, const std::string& key, const std::string& path,
              bool& out, Diag& d) {
    const Json* v = obj.find(key);
    if (!v) return false;
    if (!v->isBool()) {
        d.error(joinPath(path, key), std::string("expected bool, got ") + typeName(v->type()));
        return false;
    }
    out = v->asBool();
    return true;
}

bool readString(const Json& obj, const std::string& key, const std::string& path,
                std::string& out, Diag& d) {
    const Json* v = obj.find(key);
    if (!v) return false;
    if (!v->isString()) {
        d.error(joinPath(path, key), std::string("expected string, got ") + typeName(v->type()));
        return false;
    }
    out = v->asString();
    return true;
}

// Reads a vector of 1..maxN finite numbers.
bool readVec(const Json& v, const std::string& p, int minN, int maxN,
             double* out, int& n, Diag& d) {
    if (!v.isArray()) {
        d.error(p, std::string("expected array of numbers, got ") + typeName(v.type()));
        return false;
    }
    const auto& items = v.items();
    if (static_cast<int>(items.size()) < minN || static_cast<int>(items.size()) > maxN) {
        d.error(p, "expected " + (minN == maxN ? std::to_string(minN) : std::to_string(minN) + ".." + std::to_string(maxN)) +
                       " components, got " + std::to_string(items.size()));
        return false;
    }
    bool ok = true;
    for (size_t i = 0; i < items.size(); ++i) {
        if (!items[i].isNumber()) {
            d.error(indexPath(p, i), std::string("expected number, got ") + typeName(items[i].type()));
            ok = false;
        } else if (!std::isfinite(items[i].asNumber())) {
            d.error(indexPath(p, i), "value must be finite (NaN/Inf not allowed)");
            ok = false;
        } else {
            out[i] = items[i].asNumber();
        }
    }
    n = static_cast<int>(items.size());
    return ok;
}

std::string lower(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}

// ---------------- parsing sections ----------------

void parseSleep(const Json& s, const std::string& p, ThemeSleepDesc& out, Diag& d) {
    if (!s.isObject()) { d.error(p, std::string("expected object, got ") + typeName(s.type())); return; }
    checkUnknownKeys(s, p, {"enabled", "linearThreshold", "angularThreshold", "timeToSleep", "wakeGravityDelta"}, d);
    readBool(s, "enabled", p, out.enabled, d);
    readNumber(s, "linearThreshold", p, out.linearThreshold, d);
    readNumber(s, "angularThreshold", p, out.angularThreshold, d);
    readNumber(s, "timeToSleep", p, out.timeToSleep, d);
    readNumber(s, "wakeGravityDelta", p, out.wakeGravityDelta, d);
}

void parseWorld(const Json& w, const std::string& p, ThemeWorldDesc& out, Diag& d) {
    if (!w.isObject()) { d.error(p, std::string("expected object, got ") + typeName(w.type())); return; }
    checkUnknownKeys(w, p, {"width", "height", "wallThickness", "restitution", "friction", "gravity",
                            "substeps", "solverIters", "sleep", "sleepEnabled"}, d);
    readNumber(w, "width", p, out.width, d);
    readNumber(w, "height", p, out.height, d);
    readNumber(w, "wallThickness", p, out.wallThickness, d);
    readNumber(w, "restitution", p, out.restitution, d);
    readNumber(w, "friction", p, out.friction, d);
    readInt(w, "substeps", p, out.substeps, d);
    readInt(w, "solverIters", p, out.solverIters, d);
    if (const Json* g = w.find("gravity")) {
        double v[2] = {0.0, 0.0};
        int n = 0;
        if (readVec(*g, joinPath(p, "gravity"), 2, 2, v, n, d)) {
            out.gravityX = v[0];
            out.gravityY = v[1];
        }
    }
    if (const Json* s = w.find("sleep")) parseSleep(*s, joinPath(p, "sleep"), out.sleep, d);
    if (w.has("sleepEnabled")) {
        if (w.has("sleep")) d.error(joinPath(p, "sleepEnabled"), "conflicts with 'sleep.enabled'; specify only one");
        readBool(w, "sleepEnabled", p, out.sleep.enabled, d);
    }
}

void parseSensor(const Json& s, const std::string& p, ThemeSensorDesc& out, Diag& d) {
    if (!s.isObject()) { d.error(p, std::string("expected object, got ") + typeName(s.type())); return; }
    checkUnknownKeys(s, p, {"tiltFilterAlpha", "tiltDeadZone", "gravityScale", "shakeThreshold",
                            "shakeCooldown", "shakeImpulse", "maxShakeSpeed"}, d);
    readNumber(s, "tiltFilterAlpha", p, out.tiltFilterAlpha, d);
    readNumber(s, "tiltDeadZone", p, out.tiltDeadZone, d);
    readNumber(s, "gravityScale", p, out.gravityScale, d);
    readNumber(s, "shakeThreshold", p, out.shakeThreshold, d);
    readNumber(s, "shakeCooldown", p, out.shakeCooldown, d);
    readNumber(s, "shakeImpulse", p, out.shakeImpulse, d);
    readNumber(s, "maxShakeSpeed", p, out.maxShakeSpeed, d);
}

void parseBody(const Json& b, const std::string& p, ThemeBodyDesc& out, Diag& d) {
    if (!b.isObject()) { d.error(p, std::string("expected object, got ") + typeName(b.type())); return; }
    checkUnknownKeys(b, p, {"id", "shape", "position", "x", "y", "angle", "size", "width", "height",
                            "radius", "cornerRadius", "density", "mass", "restitution", "friction",
                            "static", "kinematic", "motion", "tag"}, d);
    readString(b, "id", p, out.id, d);

    std::string shape;
    if (!b.has("shape")) {
        d.error(joinPath(p, "shape"), "missing required field (one of \"circle\", \"roundedRect\", \"box\")");
    } else if (readString(b, "shape", p, shape, d)) {
        const std::string s = lower(shape);
        if (s == "circle") out.shape = mphys::ShapeType2D::Circle;
        else if (s == "roundedrect" || s == "rounded_rect") out.shape = mphys::ShapeType2D::RoundedRect;
        else if (s == "box") out.shape = mphys::ShapeType2D::Box;
        else d.error(joinPath(p, "shape"), "unknown shape type '" + shape + "' (expected \"circle\", \"roundedRect\" or \"box\")");
    }
    const bool isCircle = out.shape == mphys::ShapeType2D::Circle;

    if (const Json* pos = b.find("position")) {
        if (b.has("x") || b.has("y")) d.error(joinPath(p, "position"), "conflicts with 'x'/'y'; specify only one");
        double v[2] = {0.0, 0.0};
        int n = 0;
        if (readVec(*pos, joinPath(p, "position"), 2, 2, v, n, d)) { out.x = v[0]; out.y = v[1]; }
    } else {
        if (!b.has("x")) d.error(joinPath(p, "position"), "missing required field (or 'x' and 'y')");
        else readNumber(b, "x", p, out.x, d);
        if (!b.has("y") && b.has("x")) d.error(joinPath(p, "y"), "missing required field");
        else readNumber(b, "y", p, out.y, d);
    }
    readNumber(b, "angle", p, out.angle, d);

    if (isCircle) {
        if (!b.has("radius")) d.error(joinPath(p, "radius"), "missing required field for circle");
        readNumber(b, "radius", p, out.radius, d);
        for (const char* k : {"size", "width", "height", "cornerRadius"}) {
            if (b.has(k)) d.error(joinPath(p, k), "field is not applicable to circle (use 'radius')");
        }
    } else {
        if (const Json* sz = b.find("size")) {
            if (b.has("width") || b.has("height")) d.error(joinPath(p, "size"), "conflicts with 'width'/'height'; specify only one");
            double v[2] = {0.0, 0.0};
            int n = 0;
            if (readVec(*sz, joinPath(p, "size"), 2, 2, v, n, d)) { out.width = v[0]; out.height = v[1]; }
        } else {
            if (!b.has("width")) d.error(joinPath(p, "width"), "missing required field (or 'size')");
            else readNumber(b, "width", p, out.width, d);
            if (!b.has("height")) d.error(joinPath(p, "height"), "missing required field (or 'size')");
            else readNumber(b, "height", p, out.height, d);
        }
        if (out.shape == mphys::ShapeType2D::RoundedRect) {
            if (b.has("cornerRadius") && b.has("radius")) d.error(joinPath(p, "cornerRadius"), "conflicts with 'radius'; specify only one");
            if (!readNumber(b, "cornerRadius", p, out.cornerRadius, d)) {
                if (!b.has("cornerRadius")) readNumber(b, "radius", p, out.cornerRadius, d);
            }
        } else {
            if (b.has("cornerRadius")) d.error(joinPath(p, "cornerRadius"), "field is not applicable to box (use shape \"roundedRect\")");
            if (b.has("radius")) d.error(joinPath(p, "radius"), "field is not applicable to box (use shape \"roundedRect\")");
        }
    }

    const bool hasDensity = readNumber(b, "density", p, out.density, d);
    (void)hasDensity;
    double m = 0.0;
    if (b.has("mass")) {
        if (b.has("density")) d.error(joinPath(p, "mass"), "conflicts with 'density'; specify only one");
        if (readNumber(b, "mass", p, m, d)) { out.hasMass = true; out.mass = m; }
    }
    readNumber(b, "restitution", p, out.restitution, d);
    readNumber(b, "friction", p, out.friction, d);

    bool st = false, kin = false;
    const bool hasSt = readBool(b, "static", p, st, d);
    const bool hasKin = readBool(b, "kinematic", p, kin, d);
    if (hasSt && st) out.motion = ThemeMotion::Static;
    if (hasKin && kin) {
        if (out.motion == ThemeMotion::Static) d.error(joinPath(p, "kinematic"), "body cannot be both static and kinematic");
        out.motion = ThemeMotion::Kinematic;
    }
    std::string motion;
    if (b.has("motion")) {
        if (hasSt || hasKin) d.error(joinPath(p, "motion"), "conflicts with 'static'/'kinematic'; specify only one form");
        if (readString(b, "motion", p, motion, d)) {
            const std::string s = lower(motion);
            if (s == "dynamic") out.motion = ThemeMotion::Dynamic;
            else if (s == "static") out.motion = ThemeMotion::Static;
            else if (s == "kinematic") out.motion = ThemeMotion::Kinematic;
            else d.error(joinPath(p, "motion"), "unknown motion '" + motion + "' (expected \"dynamic\", \"static\" or \"kinematic\")");
        }
    }
    int tag = 0;
    if (readInt(b, "tag", p, tag, d)) {
        if (tag < 0) d.error(joinPath(p, "tag"), "must be >= 0");
        else out.tag = static_cast<unsigned>(tag);
    }
}

void parseAvoidance(const Json& a, const std::string& p, ThemeAvoidanceDesc& out, Diag& d) {
    if (!a.isObject()) { d.error(p, std::string("expected object, got ") + typeName(a.type())); return; }
    checkUnknownKeys(a, p, {"id", "center", "x", "y", "size", "width", "height", "halfWidth", "halfHeight",
                            "cornerRadius", "enabled"}, d);
    readString(a, "id", p, out.id, d);
    if (const Json* c = a.find("center")) {
        if (a.has("x") || a.has("y")) d.error(joinPath(p, "center"), "conflicts with 'x'/'y'; specify only one");
        double v[2] = {0.0, 0.0};
        int n = 0;
        if (readVec(*c, joinPath(p, "center"), 2, 2, v, n, d)) { out.cx = v[0]; out.cy = v[1]; }
    } else {
        if (!a.has("x") || !a.has("y")) d.error(joinPath(p, "center"), "missing required field (or 'x' and 'y')");
        readNumber(a, "x", p, out.cx, d);
        readNumber(a, "y", p, out.cy, d);
    }
    if (const Json* sz = a.find("size")) {
        if (a.has("width") || a.has("height") || a.has("halfWidth") || a.has("halfHeight"))
            d.error(joinPath(p, "size"), "conflicts with width/height fields; specify only one form");
        double v[2] = {0.0, 0.0};
        int n = 0;
        if (readVec(*sz, joinPath(p, "size"), 2, 2, v, n, d)) { out.halfW = 0.5 * v[0]; out.halfH = 0.5 * v[1]; }
    } else if (a.has("halfWidth") || a.has("halfHeight")) {
        if (a.has("width") || a.has("height")) d.error(joinPath(p, "halfWidth"), "conflicts with 'width'/'height'; specify only one form");
        if (!a.has("halfWidth") || !a.has("halfHeight")) d.error(joinPath(p, "halfWidth"), "both 'halfWidth' and 'halfHeight' are required");
        readNumber(a, "halfWidth", p, out.halfW, d);
        readNumber(a, "halfHeight", p, out.halfH, d);
    } else {
        if (!a.has("width") || !a.has("height")) d.error(joinPath(p, "size"), "missing required field (or 'width' and 'height')");
        double w = 0.0, h = 0.0;
        if (readNumber(a, "width", p, w, d)) out.halfW = 0.5 * w;
        if (readNumber(a, "height", p, h, d)) out.halfH = 0.5 * h;
    }
    readNumber(a, "cornerRadius", p, out.cornerRadius, d);
    readBool(a, "enabled", p, out.enabled, d);
}

void parseSpring(const Json& s, const std::string& p, ThemeSpringDesc& out, Diag& d) {
    if (!s.isObject()) { d.error(p, std::string("expected object, got ") + typeName(s.type())); return; }
    checkUnknownKeys(s, p, {"id", "response", "dampingRatio", "dampingFraction", "mass",
                            "initialPos", "targetPos", "rubberBand"}, d);
    readString(s, "id", p, out.id, d);
    readNumber(s, "response", p, out.response, d);
    if (s.has("dampingRatio") && s.has("dampingFraction"))
        d.error(joinPath(p, "dampingFraction"), "conflicts with 'dampingRatio' (same quantity); specify only one");
    if (!readNumber(s, "dampingRatio", p, out.dampingRatio, d) && !s.has("dampingRatio"))
        readNumber(s, "dampingFraction", p, out.dampingRatio, d);
    readNumber(s, "mass", p, out.mass, d);

    int dimsInit = -1, dimsTarget = -1;
    auto readPos = [&](const char* key, double* dst, int& dims) {
        const Json* v = s.find(key);
        if (!v) return;
        if (v->isNumber()) {
            if (!std::isfinite(v->asNumber())) d.error(joinPath(p, key), "value must be finite (NaN/Inf not allowed)");
            else dst[0] = v->asNumber();
            dims = 1;
        } else {
            int n = 0;
            if (readVec(*v, joinPath(p, key), 1, 4, dst, n, d)) dims = n;
            else dims = -2;
        }
    };
    readPos("initialPos", out.initialPos, dimsInit);
    readPos("targetPos", out.targetPos, dimsTarget);
    if (dimsInit > 0 && dimsTarget > 0 && dimsInit != dimsTarget) {
        d.error(joinPath(p, "targetPos"), "dimension " + std::to_string(dimsTarget) + " does not match initialPos dimension " + std::to_string(dimsInit));
    }
    out.dims = std::max(1, std::max(dimsInit, dimsTarget));

    if (const Json* rb = s.find("rubberBand")) {
        const std::string rp = joinPath(p, "rubberBand");
        if (rb->isBool()) {
            out.rubberBandEnabled = rb->asBool();
        } else if (rb->isObject()) {
            checkUnknownKeys(*rb, rp, {"enabled", "dimension", "coefficient"}, d);
            out.rubberBandEnabled = true;
            readBool(*rb, "enabled", rp, out.rubberBandEnabled, d);
            readNumber(*rb, "dimension", rp, out.rubberBandDimension, d);
            readNumber(*rb, "coefficient", rp, out.rubberBandCoefficient, d);
        } else {
            d.error(rp, std::string("expected bool or object, got ") + typeName(rb->type()));
        }
    }
}

template <typename T, typename F>
void parseList(const Json& root, const char* key, std::vector<T>& out, F fn, Diag& d, size_t maxCount) {
    const Json* v = root.find(key);
    if (!v) return;
    if (!v->isArray()) { d.error(key, std::string("expected array, got ") + typeName(v->type())); return; }
    if (v->items().size() > maxCount) {
        d.error(key, "too many entries (" + std::to_string(v->items().size()) + " > " + std::to_string(maxCount) + ")");
        return;
    }
    for (size_t i = 0; i < v->items().size(); ++i) {
        T item;
        fn(v->items()[i], indexPath(key, i), item, d);
        out.push_back(item);
    }
}

// ---------------- semantic validation ----------------

void rangeCheck(Diag& d, const std::string& p, double v, double lo, double hi, bool loIncl = true, bool hiIncl = true) {
    if (!std::isfinite(v)) { d.error(p, "value must be finite (NaN/Inf not allowed)"); return; }
    const bool loOk = loIncl ? v >= lo : v > lo;
    const bool hiOk = hiIncl ? v <= hi : v < hi;
    if (!loOk || !hiOk) {
        d.error(p, "value " + num(v) + " out of range " + (loIncl ? "[" : "(") + num(lo) + ", " + num(hi) + (hiIncl ? "]" : "]"));
    }
}

void finiteCheck(Diag& d, const std::string& p, double v) {
    if (!std::isfinite(v)) d.error(p, "value must be finite (NaN/Inf not allowed)");
}

double bodyArea(const ThemeBodyDesc& b) {
    if (b.shape == mphys::ShapeType2D::Circle) return kPi * b.radius * b.radius;
    if (b.shape == mphys::ShapeType2D::RoundedRect) {
        const double r = std::min(std::max(0.0, b.cornerRadius), 0.5 * std::min(b.width, b.height));
        const double a = 0.5 * b.width - r, c = 0.5 * b.height - r;
        return 4.0 * a * c + 4.0 * r * (a + c) + kPi * r * r;
    }
    return b.width * b.height;
}

void bodyExtents(const ThemeBodyDesc& b, double& ex, double& ey) {
    if (b.shape == mphys::ShapeType2D::Circle) { ex = b.radius; ey = b.radius; return; }
    const double c = std::fabs(std::cos(b.angle)), s = std::fabs(std::sin(b.angle));
    const double hx = 0.5 * b.width, hy = 0.5 * b.height;
    ex = c * hx + s * hy;
    ey = s * hx + c * hy;
}

void validate(const ThemeConfig& cfg, Diag& d) {
    if (cfg.schemaVersion != kThemeSchemaVersion) {
        d.error("schemaVersion", "unsupported schemaVersion " + std::to_string(cfg.schemaVersion) +
                                     " (supported: " + std::to_string(kThemeSchemaVersion) + ")");
    }
    const auto& w = cfg.world;
    rangeCheck(d, "world.width", w.width, 0.5, 1000.0);
    rangeCheck(d, "world.height", w.height, 0.5, 1000.0);
    rangeCheck(d, "world.wallThickness", w.wallThickness, 0.2, 100.0);
    rangeCheck(d, "world.restitution", w.restitution, 0.0, 1.0);
    rangeCheck(d, "world.friction", w.friction, 0.0, 5.0);
    rangeCheck(d, "world.gravity[0]", w.gravityX, -1000.0, 1000.0);
    rangeCheck(d, "world.gravity[1]", w.gravityY, -1000.0, 1000.0);
    if (w.substeps < 1 || w.substeps > 64) d.error("world.substeps", "value " + std::to_string(w.substeps) + " out of range [1, 64]");
    if (w.solverIters < 1 || w.solverIters > 64) d.error("world.solverIters", "value " + std::to_string(w.solverIters) + " out of range [1, 64]");
    rangeCheck(d, "world.sleep.linearThreshold", w.sleep.linearThreshold, 0.0, 100.0);
    rangeCheck(d, "world.sleep.angularThreshold", w.sleep.angularThreshold, 0.0, 100.0);
    rangeCheck(d, "world.sleep.timeToSleep", w.sleep.timeToSleep, 0.0, 60.0);
    rangeCheck(d, "world.sleep.wakeGravityDelta", w.sleep.wakeGravityDelta, 0.0, 1000.0);

    const auto& s = cfg.sensor;
    rangeCheck(d, "sensor.tiltFilterAlpha", s.tiltFilterAlpha, 0.0, 1.0, false, true);
    rangeCheck(d, "sensor.tiltDeadZone", s.tiltDeadZone, 0.0, 1000.0);
    rangeCheck(d, "sensor.gravityScale", s.gravityScale, 0.0, 10.0);
    rangeCheck(d, "sensor.shakeThreshold", s.shakeThreshold, 0.0, 10000.0, false, true);
    rangeCheck(d, "sensor.shakeCooldown", s.shakeCooldown, 0.0, 600.0);
    rangeCheck(d, "sensor.shakeImpulse", s.shakeImpulse, 0.0, 100.0);
    rangeCheck(d, "sensor.maxShakeSpeed", s.maxShakeSpeed, 0.0, 1000.0);

    const bool worldOk = std::isfinite(w.width) && std::isfinite(w.height);

    for (size_t i = 0; i < cfg.bodies.size(); ++i) {
        const auto& b = cfg.bodies[i];
        const std::string p = indexPath("bodies", i);
        finiteCheck(d, p + ".position[0]", b.x);
        finiteCheck(d, p + ".position[1]", b.y);
        finiteCheck(d, p + ".angle", b.angle);
        bool sizeOk = true;
        if (b.shape == mphys::ShapeType2D::Circle) {
            if (!std::isfinite(b.radius)) { d.error(p + ".radius", "value must be finite (NaN/Inf not allowed)"); sizeOk = false; }
            else if (b.radius <= 0.0) { d.error(p + ".radius", "radius must be positive, got " + num(b.radius)); sizeOk = false; }
            else if (b.radius < 0.02) { d.error(p + ".radius", "radius " + num(b.radius) + " below engine minimum 0.02"); sizeOk = false; }
            else if (b.radius > 100.0) { d.error(p + ".radius", "radius " + num(b.radius) + " out of range (0.02, 100]"); sizeOk = false; }
        } else {
            for (const auto& wh : {std::make_pair(".width", b.width), std::make_pair(".height", b.height)}) {
                if (!std::isfinite(wh.second)) { d.error(p + wh.first, "value must be finite (NaN/Inf not allowed)"); sizeOk = false; }
                else if (wh.second <= 0.0) { d.error(p + wh.first, std::string(wh.first + 1) + " must be positive, got " + num(wh.second)); sizeOk = false; }
                else if (wh.second < 0.04) { d.error(p + wh.first, std::string(wh.first + 1) + " " + num(wh.second) + " below engine minimum 0.04"); sizeOk = false; }
                else if (wh.second > 200.0) { d.error(p + wh.first, std::string(wh.first + 1) + " " + num(wh.second) + " out of range (0.04, 200]"); sizeOk = false; }
            }
            if (b.shape == mphys::ShapeType2D::RoundedRect) {
                if (!std::isfinite(b.cornerRadius)) { d.error(p + ".cornerRadius", "value must be finite (NaN/Inf not allowed)"); sizeOk = false; }
                else if (b.cornerRadius < 0.0) { d.error(p + ".cornerRadius", "cornerRadius must be >= 0, got " + num(b.cornerRadius)); sizeOk = false; }
                else if (sizeOk && b.cornerRadius > 0.5 * std::min(b.width, b.height) + 1e-12) {
                    d.error(p + ".cornerRadius", "cornerRadius " + num(b.cornerRadius) + " exceeds half the smaller side (" + num(0.5 * std::min(b.width, b.height)) + ")");
                }
            }
        }
        if (b.hasMass) {
            if (!std::isfinite(b.mass)) d.error(p + ".mass", "value must be finite (NaN/Inf not allowed)");
            else if (b.mass <= 0.0) d.error(p + ".mass", "mass must be positive, got " + num(b.mass));
            else if (sizeOk) {
                const double dens = b.mass / bodyArea(b);
                if (dens < 1e-3) d.error(p + ".mass", "mass " + num(b.mass) + " gives density " + num(dens) + " below engine minimum 0.001");
                else if (dens > 1e6) d.error(p + ".mass", "mass " + num(b.mass) + " gives density " + num(dens) + " above 1e6");
            }
        } else {
            if (!std::isfinite(b.density)) d.error(p + ".density", "value must be finite (NaN/Inf not allowed)");
            else if (b.density <= 0.0) d.error(p + ".density", "density must be positive, got " + num(b.density));
            else if (b.density < 1e-3) d.error(p + ".density", "density " + num(b.density) + " below engine minimum 0.001");
            else if (b.density > 1e6) d.error(p + ".density", "density " + num(b.density) + " above 1e6");
        }
        if (b.restitution >= 0.0 || !std::isfinite(b.restitution)) rangeCheck(d, p + ".restitution", b.restitution, 0.0, 1.0);
        if (b.friction >= 0.0 || !std::isfinite(b.friction)) rangeCheck(d, p + ".friction", b.friction, 0.0, 5.0);
        if (b.restitution < 0.0 && b.restitution != -1.0 && std::isfinite(b.restitution))
            d.error(p + ".restitution", "negative restitution is reserved for 'use default'; omit the field instead");
        if (b.friction < 0.0 && b.friction != -1.0 && std::isfinite(b.friction))
            d.error(p + ".friction", "negative friction is reserved for 'use default'; omit the field instead");

        if (b.motion == ThemeMotion::Kinematic) {
            d.error(p, "kinematic bodies are not supported by ThemeRigid2DWorld (use dynamic bodies or static Box/RoundedRect)");
        } else if (b.motion == ThemeMotion::Static) {
            if (b.shape == mphys::ShapeType2D::Circle)
                d.error(p, "static circle bodies are not supported (static bodies map to rectangular avoidance regions; use static box/roundedRect)");
            if (std::isfinite(b.angle)) {
                // Axis-aligned when the rotation maps axes onto axes (sin or cos ~ 0).
                const double sn = std::fabs(std::sin(b.angle)), cs = std::fabs(std::cos(b.angle));
                if (sn > 1e-9 && cs > 1e-9)
                    d.error(p + ".angle", "static bodies must be axis-aligned (angle must be a multiple of pi/2)");
            }
        }

        if (sizeOk && worldOk && std::isfinite(b.x) && std::isfinite(b.y) && std::isfinite(b.angle)) {
            double ex = 0, ey = 0;
            bodyExtents(b, ex, ey);
            if (b.motion == ThemeMotion::Static && std::isfinite(b.angle) && std::fabs(std::sin(b.angle)) > 0.5) {
                std::swap(ex, ey);
            }
            constexpr double eps = 1e-9;
            if (b.x - ex < -eps || b.x + ex > w.width + eps || b.y - ey < -eps || b.y + ey > w.height + eps) {
                std::ostringstream os;
                os.precision(6);
                os << "body is out of bounds: extent x [" << (b.x - ex) << ", " << (b.x + ex) << "], y ["
                   << (b.y - ey) << ", " << (b.y + ey) << "] exceeds screen [0, " << w.width << "] x [0, " << w.height << "]";
                d.error(p + ".position", os.str());
            }
        }
    }

    for (size_t i = 0; i < cfg.avoidance.size(); ++i) {
        const auto& a = cfg.avoidance[i];
        const std::string p = indexPath("avoidance", i);
        finiteCheck(d, p + ".center[0]", a.cx);
        finiteCheck(d, p + ".center[1]", a.cy);
        bool sizeOk = true;
        for (const auto& hh : {std::make_pair(".halfWidth", a.halfW), std::make_pair(".halfHeight", a.halfH)}) {
            if (!std::isfinite(hh.second)) { d.error(p + hh.first, "value must be finite (NaN/Inf not allowed)"); sizeOk = false; }
            else if (hh.second <= 0.0) { d.error(p + hh.first, "size must be positive, got half-extent " + num(hh.second)); sizeOk = false; }
            else if (hh.second < 0.02) { d.error(p + hh.first, "half-extent " + num(hh.second) + " below engine minimum 0.02"); sizeOk = false; }
        }
        if (!std::isfinite(a.cornerRadius)) d.error(p + ".cornerRadius", "value must be finite (NaN/Inf not allowed)");
        else if (a.cornerRadius < 0.0) d.error(p + ".cornerRadius", "cornerRadius must be >= 0, got " + num(a.cornerRadius));
        else if (sizeOk && a.cornerRadius > std::min(a.halfW, a.halfH) + 1e-12)
            d.error(p + ".cornerRadius", "cornerRadius " + num(a.cornerRadius) + " exceeds the smaller half-extent " + num(std::min(a.halfW, a.halfH)));
        if (sizeOk && worldOk && a.enabled && std::isfinite(a.cx) && std::isfinite(a.cy)) {
            if (a.cx + a.halfW < 0.0 || a.cx - a.halfW > w.width || a.cy + a.halfH < 0.0 || a.cy - a.halfH > w.height) {
                d.warning(p, "avoidance region lies completely outside the screen");
            }
        }
    }

    for (size_t i = 0; i < cfg.springs.size(); ++i) {
        const auto& sp = cfg.springs[i];
        const std::string p = indexPath("springs", i);
        if (!std::isfinite(sp.response)) d.error(p + ".response", "value must be finite (NaN/Inf not allowed)");
        else if (sp.response <= 0.0) d.error(p + ".response", "response must be positive, got " + num(sp.response));
        else if (sp.response < 1e-3 || sp.response > 100.0) d.error(p + ".response", "response " + num(sp.response) + " out of range [0.001, 100]");
        rangeCheck(d, p + ".dampingRatio", sp.dampingRatio, 0.0, 10.0);
        if (!std::isfinite(sp.mass)) d.error(p + ".mass", "value must be finite (NaN/Inf not allowed)");
        else if (sp.mass <= 0.0) d.error(p + ".mass", "mass must be positive, got " + num(sp.mass));
        if (sp.dims < 1 || sp.dims > 4) d.error(p, "spring dimension must be 1..4");
        for (int k = 0; k < 4; ++k) {
            finiteCheck(d, p + ".initialPos[" + std::to_string(k) + "]", sp.initialPos[k]);
            finiteCheck(d, p + ".targetPos[" + std::to_string(k) + "]", sp.targetPos[k]);
        }
        if (sp.rubberBandEnabled) {
            if (!std::isfinite(sp.rubberBandDimension)) d.error(p + ".rubberBand.dimension", "value must be finite (NaN/Inf not allowed)");
            else if (sp.rubberBandDimension <= 0.0) d.error(p + ".rubberBand.dimension", "dimension must be positive, got " + num(sp.rubberBandDimension));
            if (!std::isfinite(sp.rubberBandCoefficient)) d.error(p + ".rubberBand.coefficient", "value must be finite (NaN/Inf not allowed)");
            else if (sp.rubberBandCoefficient <= 0.0) d.error(p + ".rubberBand.coefficient", "coefficient must be positive, got " + num(sp.rubberBandCoefficient));
        }
    }
}

ThemeLoadResult finish(ThemeLoadResult r, Diag& d) {
    r.diagnostics = d.list;
    r.ok = !d.hasErrors();
    return r;
}

}  // namespace

// ---------------- public ----------------

std::string ThemeDiagnostic::str() const {
    std::string s = (severity == ThemeSeverity::Error) ? "error: " : "warning: ";
    if (!path.empty()) s += path + ": ";
    s += message;
    return s;
}

int ThemeLoadResult::errorCount() const {
    int n = 0;
    for (const auto& d : diagnostics) if (d.severity == ThemeSeverity::Error) ++n;
    return n;
}

int ThemeLoadResult::warningCount() const {
    int n = 0;
    for (const auto& d : diagnostics) if (d.severity == ThemeSeverity::Warning) ++n;
    return n;
}

std::string ThemeLoadResult::summary() const {
    std::string s;
    for (const auto& d : diagnostics) { s += d.str(); s += "\n"; }
    return s;
}

ThemeLoadResult loadThemeConfigFromString(const std::string& jsonText) {
    ThemeLoadResult r;
    Diag d;
    try {
        Json root;
        try {
            root = Json::parse(jsonText);
        } catch (const mphys_gym::JsonError& e) {
            d.error("", std::string("malformed JSON: ") + e.what());
            return finish(r, d);
        } catch (const std::exception& e) {
            d.error("", std::string("malformed JSON: ") + e.what());
            return finish(r, d);
        }
        if (!root.isObject()) {
            d.error("", std::string("root must be a JSON object, got ") + typeName(root.type()));
            return finish(r, d);
        }
        checkUnknownKeys(root, "", {"schemaVersion", "name", "world", "sensor", "bodies", "avoidance", "springs"}, d);
        if (!root.has("schemaVersion")) {
            d.error("schemaVersion", "missing required field");
        } else {
            readInt(root, "schemaVersion", "", r.config.schemaVersion, d, true);
        }
        readString(root, "name", "", r.config.name, d);
        if (const Json* w = root.find("world")) parseWorld(*w, "world", r.config.world, d);
        if (const Json* s = root.find("sensor")) parseSensor(*s, "sensor", r.config.sensor, d);
        parseList<ThemeBodyDesc>(root, "bodies", r.config.bodies, parseBody, d, 4096);
        parseList<ThemeAvoidanceDesc>(root, "avoidance", r.config.avoidance, parseAvoidance, d, 256);
        parseList<ThemeSpringDesc>(root, "springs", r.config.springs, parseSpring, d, 4096);
        validate(r.config, d);
    } catch (const std::exception& e) {
        d.error("", std::string("internal error while loading theme config: ") + e.what());
    } catch (...) {
        d.error("", "internal error while loading theme config");
    }
    return finish(r, d);
}

ThemeLoadResult loadThemeConfigFromFile(const std::string& path) {
    ThemeLoadResult r;
    try {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            r.diagnostics.push_back({ThemeSeverity::Error, "", "cannot open theme file '" + path + "'"});
            r.ok = false;
            return r;
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        if (in.bad()) {
            r.diagnostics.push_back({ThemeSeverity::Error, "", "failed to read theme file '" + path + "'"});
            r.ok = false;
            return r;
        }
        std::string text = ss.str();
        if (text.size() > 16u * 1024u * 1024u) {
            r.diagnostics.push_back({ThemeSeverity::Error, "", "theme file '" + path + "' is too large (> 16 MiB)"});
            r.ok = false;
            return r;
        }
        return loadThemeConfigFromString(text);
    } catch (const std::exception& e) {
        r.diagnostics.push_back({ThemeSeverity::Error, "", std::string("failed to read theme file: ") + e.what()});
        r.ok = false;
        return r;
    }
}

std::vector<ThemeDiagnostic> validateThemeConfig(const ThemeConfig& cfg) {
    Diag d;
    try {
        if (cfg.bodies.size() > 4096) d.error("bodies", "too many entries");
        if (cfg.avoidance.size() > 256) d.error("avoidance", "too many entries");
        if (cfg.springs.size() > 4096) d.error("springs", "too many entries");
        validate(cfg, d);
    } catch (const std::exception& e) {
        d.error("", std::string("internal error while validating theme config: ") + e.what());
    }
    return d.list;
}

double themeBodyArea(const ThemeBodyDesc& body) { return bodyArea(body); }

std::string writeThemeConfigToString(const ThemeConfig& cfg, bool pretty) {
    Json root = Json::makeObject();
    root.set("schemaVersion", Json::makeNumber(cfg.schemaVersion));
    if (!cfg.name.empty()) root.set("name", Json::makeString(cfg.name));

    auto vec = [](std::initializer_list<double> xs) {
        Json a = Json::makeArray();
        for (double x : xs) a.push(Json::makeNumber(x));
        return a;
    };

    const auto& w = cfg.world;
    Json jw = Json::makeObject();
    jw.set("width", Json::makeNumber(w.width));
    jw.set("height", Json::makeNumber(w.height));
    jw.set("wallThickness", Json::makeNumber(w.wallThickness));
    jw.set("restitution", Json::makeNumber(w.restitution));
    jw.set("friction", Json::makeNumber(w.friction));
    jw.set("gravity", vec({w.gravityX, w.gravityY}));
    jw.set("substeps", Json::makeNumber(w.substeps));
    jw.set("solverIters", Json::makeNumber(w.solverIters));
    Json js = Json::makeObject();
    js.set("enabled", Json::makeBool(w.sleep.enabled));
    js.set("linearThreshold", Json::makeNumber(w.sleep.linearThreshold));
    js.set("angularThreshold", Json::makeNumber(w.sleep.angularThreshold));
    js.set("timeToSleep", Json::makeNumber(w.sleep.timeToSleep));
    js.set("wakeGravityDelta", Json::makeNumber(w.sleep.wakeGravityDelta));
    jw.set("sleep", std::move(js));
    root.set("world", std::move(jw));

    const auto& s = cfg.sensor;
    Json jsn = Json::makeObject();
    jsn.set("tiltFilterAlpha", Json::makeNumber(s.tiltFilterAlpha));
    jsn.set("tiltDeadZone", Json::makeNumber(s.tiltDeadZone));
    jsn.set("gravityScale", Json::makeNumber(s.gravityScale));
    jsn.set("shakeThreshold", Json::makeNumber(s.shakeThreshold));
    jsn.set("shakeCooldown", Json::makeNumber(s.shakeCooldown));
    jsn.set("shakeImpulse", Json::makeNumber(s.shakeImpulse));
    jsn.set("maxShakeSpeed", Json::makeNumber(s.maxShakeSpeed));
    root.set("sensor", std::move(jsn));

    Json jb = Json::makeArray();
    for (const auto& b : cfg.bodies) {
        Json o = Json::makeObject();
        if (!b.id.empty()) o.set("id", Json::makeString(b.id));
        o.set("shape", Json::makeString(b.shape == mphys::ShapeType2D::Circle ? "circle"
                                       : b.shape == mphys::ShapeType2D::RoundedRect ? "roundedRect" : "box"));
        o.set("position", vec({b.x, b.y}));
        if (b.angle != 0.0) o.set("angle", Json::makeNumber(b.angle));
        if (b.shape == mphys::ShapeType2D::Circle) {
            o.set("radius", Json::makeNumber(b.radius));
        } else {
            o.set("size", vec({b.width, b.height}));
            if (b.shape == mphys::ShapeType2D::RoundedRect) o.set("cornerRadius", Json::makeNumber(b.cornerRadius));
        }
        if (b.hasMass) o.set("mass", Json::makeNumber(b.mass));
        else o.set("density", Json::makeNumber(b.density));
        if (b.restitution >= 0.0) o.set("restitution", Json::makeNumber(b.restitution));
        if (b.friction >= 0.0) o.set("friction", Json::makeNumber(b.friction));
        o.set("motion", Json::makeString(b.motion == ThemeMotion::Static ? "static"
                                        : b.motion == ThemeMotion::Kinematic ? "kinematic" : "dynamic"));
        if (b.tag != 0) o.set("tag", Json::makeNumber(b.tag));
        jb.push(std::move(o));
    }
    root.set("bodies", std::move(jb));

    Json ja = Json::makeArray();
    for (const auto& a : cfg.avoidance) {
        Json o = Json::makeObject();
        if (!a.id.empty()) o.set("id", Json::makeString(a.id));
        o.set("center", vec({a.cx, a.cy}));
        o.set("size", vec({2.0 * a.halfW, 2.0 * a.halfH}));
        o.set("cornerRadius", Json::makeNumber(a.cornerRadius));
        o.set("enabled", Json::makeBool(a.enabled));
        ja.push(std::move(o));
    }
    root.set("avoidance", std::move(ja));

    Json jsp = Json::makeArray();
    for (const auto& sp : cfg.springs) {
        Json o = Json::makeObject();
        if (!sp.id.empty()) o.set("id", Json::makeString(sp.id));
        o.set("response", Json::makeNumber(sp.response));
        o.set("dampingRatio", Json::makeNumber(sp.dampingRatio));
        o.set("mass", Json::makeNumber(sp.mass));
        if (sp.dims <= 1) {
            o.set("initialPos", Json::makeNumber(sp.initialPos[0]));
            o.set("targetPos", Json::makeNumber(sp.targetPos[0]));
        } else {
            Json ip = Json::makeArray(), tp = Json::makeArray();
            for (int k = 0; k < sp.dims && k < 4; ++k) {
                ip.push(Json::makeNumber(sp.initialPos[k]));
                tp.push(Json::makeNumber(sp.targetPos[k]));
            }
            o.set("initialPos", std::move(ip));
            o.set("targetPos", std::move(tp));
        }
        if (sp.rubberBandEnabled) {
            Json rb = Json::makeObject();
            rb.set("enabled", Json::makeBool(true));
            rb.set("dimension", Json::makeNumber(sp.rubberBandDimension));
            rb.set("coefficient", Json::makeNumber(sp.rubberBandCoefficient));
            o.set("rubberBand", std::move(rb));
        } else {
            o.set("rubberBand", Json::makeBool(false));
        }
        jsp.push(std::move(o));
    }
    root.set("springs", std::move(jsp));
    return root.dump(pretty);
}

// ---------------- builders ----------------

mphys::ThemeRigid2DConfig makeThemeWorldConfig(const ThemeConfig& cfg) {
    mphys::ThemeRigid2DConfig c;
    const auto& w = cfg.world;
    c.width = w.width;
    c.height = w.height;
    c.wallThickness = w.wallThickness;
    c.initialGravity = mphys::Vec2{w.gravityX * cfg.sensor.gravityScale, w.gravityY * cfg.sensor.gravityScale};
    c.substeps = w.substeps;
    c.solverIters = w.solverIters;
    c.sleep.enabled = w.sleep.enabled;
    c.sleep.linearVelThreshold = w.sleep.linearThreshold;
    c.sleep.angularVelThreshold = w.sleep.angularThreshold;
    c.sleep.timeToSleep = w.sleep.timeToSleep;
    c.sleep.wakeGravityDelta = w.sleep.wakeGravityDelta;
    c.defaultRestitution = w.restitution;
    c.defaultFriction = w.friction;
    c.tiltFilterAlpha = cfg.sensor.tiltFilterAlpha;
    c.tiltDeadZone = cfg.sensor.tiltDeadZone;
    c.shakeThreshold = cfg.sensor.shakeThreshold;
    c.shakeCooldownSec = cfg.sensor.shakeCooldown;
    c.shakeImpulseScale = cfg.sensor.shakeImpulse;
    c.maxShakeSpeed = cfg.sensor.maxShakeSpeed;
    return c;
}

double ThemeInstance::Spring::rubberBand(double offset) const {
    if (!rubberBandEnabled || !std::isfinite(offset)) return offset;
    return mphys::uiSpringRubberBand(offset, rubberBandDimension, rubberBandCoefficient);
}

void ThemeInstance::applyTilt(double gx, double gy) {
    if (!world) return;
    world->setTiltInput(gx * gravityScale, gy * gravityScale);
}

void ThemeInstance::step(double dt) {
    if (world) world->step(dt);
    for (auto& s : springs) {
        if (s.dims <= 1) s.spring1d.update(dt);
        else s.springNd.update(dt);
    }
}

ThemeInstance buildThemeInstance(const ThemeConfig& cfg) {
    ThemeInstance inst;
    try {
        inst.diagnostics = validateThemeConfig(cfg);
        for (const auto& d : inst.diagnostics) {
            if (d.severity == ThemeSeverity::Error) return inst;
        }
        inst.gravityScale = cfg.sensor.gravityScale;
        inst.world = std::make_unique<mphys::ThemeRigid2DWorld>(makeThemeWorldConfig(cfg));
        size_t dyn = 0, avoid = cfg.avoidance.size();
        for (const auto& b : cfg.bodies) (b.motion == ThemeMotion::Static ? avoid : dyn)++;
        inst.world->reserve(dyn, avoid);

        for (const auto& a : cfg.avoidance) {
            mphys::ThemeAvoidanceRegion r;
            r.cx = a.cx; r.cy = a.cy; r.halfW = a.halfW; r.halfH = a.halfH;
            r.cornerRadius = a.cornerRadius; r.enabled = a.enabled;
            inst.avoidanceIds.push_back(inst.world->addAvoidanceRegion(r));
        }

        for (const auto& b : cfg.bodies) {
            if (b.motion == ThemeMotion::Static) {
                double w = b.width, h = b.height;
                if (std::fabs(std::sin(b.angle)) > 0.5) std::swap(w, h);
                mphys::ThemeAvoidanceRegion r;
                r.cx = b.x; r.cy = b.y; r.halfW = 0.5 * w; r.halfH = 0.5 * h;
                r.cornerRadius = (b.shape == mphys::ShapeType2D::RoundedRect) ? b.cornerRadius : 0.0;
                r.enabled = true;
                inst.bodyAvoidanceIds.push_back(inst.world->addAvoidanceRegion(r));
                inst.bodyDynamicIds.push_back(-1);
                continue;
            }
            mphys::ThemeBodyDesc d;
            d.shape = b.shape;
            d.x = b.x; d.y = b.y; d.th = b.angle;
            d.width = b.width; d.height = b.height;
            d.radius = (b.shape == mphys::ShapeType2D::Circle) ? b.radius : b.cornerRadius;
            d.density = b.hasMass ? b.mass / bodyArea(b) : b.density;
            d.friction = b.friction;
            d.restitution = b.restitution;
            d.tag = b.tag;
            inst.bodyDynamicIds.push_back(inst.world->addBody(d));
            inst.bodyAvoidanceIds.push_back(-1);
        }

        for (const auto& sp : cfg.springs) {
            ThemeInstance::Spring s;
            s.id = sp.id;
            s.dims = sp.dims;
            const mphys::UiSpringParams p = mphys::UiSpringParams::fromResponse(sp.response, sp.dampingRatio, sp.mass);
            if (sp.dims <= 1) {
                s.spring1d.setParams(p);
                s.spring1d.snapTo(sp.initialPos[0]);
                s.spring1d.setTarget(sp.targetPos[0]);
            } else {
                s.springNd = mphys::UiSpringND(sp.dims, p);
                s.springNd.snapTo(sp.initialPos);
                s.springNd.setTarget(sp.targetPos);
            }
            s.rubberBandEnabled = sp.rubberBandEnabled;
            s.rubberBandDimension = sp.rubberBandDimension;
            s.rubberBandCoefficient = sp.rubberBandCoefficient;
            inst.springs.push_back(std::move(s));
        }
        inst.ok = true;
    } catch (const std::exception& e) {
        inst.ok = false;
        inst.world.reset();
        inst.diagnostics.push_back({ThemeSeverity::Error, "", std::string("failed to build theme instance: ") + e.what()});
    }
    return inst;
}

}  // namespace mphys_theme
