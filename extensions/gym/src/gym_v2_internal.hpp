#pragma once
#include "mphys_ext/gym/gym_v2.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>

namespace mphys_gym {
namespace v2 {
namespace detail {

inline Json jn(double v) { return Json::makeNumber(v); }
inline Json js(const std::string& v) { return Json::makeString(v); }
inline Json jb(bool v) { return Json::makeBool(v); }
inline Json jo() { return Json::makeObject(); }
inline Json ja() { return Json::makeArray(); }
inline Json jstrs(const std::vector<std::string>& v) { Json a = ja(); for (auto& s : v) a.push(js(s)); return a; }
inline Json jv3(const V3& v) { Json a = ja(); a.push(jn(v.x)); a.push(jn(v.y)); a.push(jn(v.z)); return a; }
inline double clamp01(double v) { return std::isfinite(v) ? std::max(0.0, std::min(1.0, v)) : 0.0; }
inline std::string fmt(double v) {
    if (!std::isfinite(v)) return "null";
    char b[48];
    std::snprintf(b, sizeof b, "%.6g", v);
    return b;
}
inline double canon(double v) { return Json::parse(Json::makeNumber(v).dump(false)).asNumber(); }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 0x1234567ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uni() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
    double sym() { return uni() * 2.0 - 1.0; }
    int below(int n) { return int(next() % uint64_t(n)); }
};

struct Fnv {
    uint64_t h = 0xCBF29CE484222325ULL;
    void add(uint64_t v) {
        for (int i = 0; i < 8; ++i) { h ^= (v >> (8 * i)) & 0xFF; h *= 0x100000001B3ULL; }
    }
};

// Schema reader that accumulates path-qualified errors.
class Reader {
public:
    Reader(const Json& j, std::string path, std::vector<std::string>& errs) : j_(j), p_(std::move(path)), e_(errs) {
        if (!j.isObject()) err(p_, "expected an object");
    }
    ~Reader() {
        if (!j_.isObject()) return;
        for (auto& kv : j_.members())
            if (!seen_.count(kv.first)) err(key(kv.first), "unknown field");
    }
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    std::string key(const std::string& k) const { return p_ + "." + k; }
    void err(const std::string& path, const std::string& m) { e_.push_back(path + ": " + m); }
    const Json* get(const std::string& k, bool required = false) {
        seen_.insert(k);
        const Json* v = j_.find(k);
        if (!v && required) err(key(k), "missing required field");
        return v;
    }
    bool has(const std::string& k) { return get(k) != nullptr; }
    double num(const std::string& k, double def, double lo, double hi, bool required = false) {
        const Json* v = get(k, required);
        if (!v) return def;
        if (!v->isNumber()) { err(key(k), "expected a number"); return def; }
        double d = v->asNumber();
        if (!(d >= lo && d <= hi)) { err(key(k), "value " + fmt(d) + " out of range [" + fmt(lo) + ", " + fmt(hi) + "]"); return def; }
        return d;
    }
    int integer(const std::string& k, int def, int lo, int hi, bool required = false) {
        double d = num(k, def, lo, hi, required);
        if (std::floor(d) != d) { err(key(k), "expected an integer"); return def; }
        return int(d);
    }
    bool boolean(const std::string& k, bool def) {
        const Json* v = get(k);
        if (!v) return def;
        if (!v->isBool()) { err(key(k), "expected a boolean"); return def; }
        return v->asBool();
    }
    std::string str(const std::string& k, const std::string& def, bool required = false) {
        const Json* v = get(k, required);
        if (!v) return def;
        if (!v->isString()) { err(key(k), "expected a string"); return def; }
        return v->asString();
    }
    std::string choice(const std::string& k, const std::vector<std::string>& opts, bool required = false) {
        std::string s = str(k, opts.front(), required);
        if (std::find(opts.begin(), opts.end(), s) == opts.end()) {
            std::string all;
            for (auto& o : opts) all += (all.empty() ? "" : "|") + o;
            err(key(k), "unsupported value '" + s + "' (expected " + all + ")");
            return opts.front();
        }
        return s;
    }
    V3 vec(const std::string& k, V3 def, bool required = false, double lim = 1e4) {
        const Json* v = get(k, required);
        if (!v) return def;
        if (!v->isArray() || v->items().size() < 2 || v->items().size() > 3) {
            err(key(k), "expected an array of 2 or 3 numbers");
            return def;
        }
        double c[3] = {0, 0, 0};
        for (size_t i = 0; i < v->items().size(); ++i) {
            const Json& x = v->items()[i];
            if (!x.isNumber() || std::abs(x.asNumber()) > lim) { err(key(k), "components must be numbers within +/-" + fmt(lim)); return def; }
            c[i] = x.asNumber();
        }
        return {c[0], c[1], c[2]};
    }
private:
    const Json& j_;
    std::string p_;
    std::vector<std::string>& e_;
    std::set<std::string> seen_;
};

// Entity ids in simulation order (used to validate event targets).
std::vector<std::string> entityIds(const GymSceneDesc& s);
int resolveTarget(const GymSceneDesc& s, const std::string& target);  // -1 all, -2 unknown

Json framesToJson(const std::vector<FrameHash>& f);
std::vector<FrameHash> framesFromJson(const Json& j);
std::map<std::string, double> metricsFromJson(const Json& j);
const Json& runPayload(const Json& doc, const char* what);

}  // namespace detail
}  // namespace v2
}  // namespace mphys_gym
