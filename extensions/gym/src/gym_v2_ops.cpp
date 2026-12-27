#include "gym_v2_internal.hpp"
#include <sstream>

namespace mphys_gym {
namespace v2 {
using namespace detail;

namespace {
const Json& need(const Json& j, const char* k, const char* what) {
    const Json* v = j.find(k);
    if (!v) throw GymV2Error(std::string(what) + ": missing '" + k + "'");
    return *v;
}
std::string kindOf(const Json& j) {
    const Json* k = j.find("kind");
    return k && k->isString() ? k->asString() : "";
}
double summaryDrift(const FrameHash& a, const FrameHash& b) {
    if (a.summary.size() != b.summary.size()) return 1e300;
    double d = 0;
    for (size_t i = 0; i < a.summary.size(); ++i) d = std::max(d, std::abs(a.summary[i] - b.summary[i]));
    return d;
}
Json frameCompare(const std::vector<FrameHash>& a, const std::vector<FrameHash>& b) {
    std::map<int, const FrameHash*> idx;
    for (auto& f : b) idx[f.step] = &f;
    int compared = 0, mism = 0, exactMism = 0, first = -1;
    double drift = 0;
    for (auto& f : a) {
        auto it = idx.find(f.step);
        if (it == idx.end()) continue;
        ++compared;
        const FrameHash& g = *it->second;
        if (f.hash != g.hash) { ++mism; if (first < 0) first = f.step; }
        if (f.exact != g.exact) ++exactMism;
        if (f.exact != g.exact || f.hash != g.hash) drift = std::max(drift, summaryDrift(f, g));
    }
    Json j = jo();
    j.set("compared", jn(compared));
    j.set("mismatched", jn(mism));
    j.set("exact_mismatched", jn(exactMism));
    j.set("first_mismatch_step", jn(first));
    j.set("max_drift", jn(drift));
    j.set("identical", jb(compared > 0 && mism == 0 && a.size() == b.size() && size_t(compared) == a.size()));
    j.set("baseline_final_hash", js(a.empty() ? "" : hex64(a.back().hash)));
    j.set("candidate_final_hash", js(b.empty() ? "" : hex64(b.back().hash)));
    return j;
}
}  // namespace

namespace detail {
const Json& runPayload(const Json& doc, const char* what) {
    if (!doc.isObject()) throw GymV2Error(std::string(what) + ": expected a JSON object");
    const std::string k = kindOf(doc);
    if (k == "mphys.gym.baseline/v1" || k == "mphys.gym.tune/v1") return runPayload(need(doc, "run", what), what);
    if (!doc.find("metrics") || !doc.find("metrics")->isObject()) throw GymV2Error(std::string(what) + ": not a physics_gym run (no 'metrics')");
    return doc;
}
}  // namespace detail

// ------------------------------------------------------------------ replay
Json recordTape(const GymSceneDesc& s, const RunOptions& o) {
    RunResult r = runScene(s, o);
    Json t = jo();
    t.set("kind", js("mphys.gym.tape/v1"));
    t.set("scene", sceneToJson(s));
    t.set("seed", jn(double(s.seed)));
    t.set("dt", jn(s.dt));
    t.set("steps", jn(s.steps));
    Json inputs = ja();
    for (size_t i = 0; i < s.events.size();) {
        int st = s.events[i].step;
        Json evs = ja();
        for (; i < s.events.size() && s.events[i].step == st; ++i) evs.push(eventToJson(s.events[i]));
        Json in = jo();
        in.set("step", jn(st));
        in.set("events", evs);
        inputs.push(in);
    }
    t.set("inputs", inputs);
    Json h = jo();
    h.set("algorithm", js("fnv1a64"));
    h.set("quantum", jn(r.quantum));
    h.set("interval", jn(r.interval));
    t.set("hashing", h);
    t.set("frames", framesToJson(r.frames));
    t.set("final_hash", js(r.frames.empty() ? "" : hex64(r.frames.back().hash)));
    t.set("metrics", metricsToJson(r.metrics));
    t.set("finite", jb(r.finite));
    return t;
}

ReplayResult replayTape(const Json& tape, double tolerance) {
    if (kindOf(tape) != "mphys.gym.tape/v1") throw GymV2Error("tape: expected kind 'mphys.gym.tape/v1'");
    GymSceneDesc s = parseScene(need(tape, "scene", "tape"));
    const Json& seed = need(tape, "seed", "tape");
    const Json& dt = need(tape, "dt", "tape");
    const Json& steps = need(tape, "steps", "tape");
    if (!seed.isNumber() || seed.asNumber() != double(s.seed)) throw GymV2Error("tape.seed: does not match tape.scene.seed");
    if (!dt.isNumber() || dt.asNumber() != s.dt) throw GymV2Error("tape.dt: does not match tape.scene.dt");
    if (!steps.isNumber() || steps.asNumber() != s.steps) throw GymV2Error("tape.steps: does not match tape.scene.steps");
    const Json& inputs = need(tape, "inputs", "tape");
    if (!inputs.isArray()) throw GymV2Error("tape.inputs: expected an array");
    Json flat = ja();
    for (auto& in : inputs.items()) {
        const Json& st = need(in, "step", "tape.inputs");
        const Json& evs = need(in, "events", "tape.inputs");
        if (!evs.isArray()) throw GymV2Error("tape.inputs.events: expected an array");
        for (auto& e : evs.items()) {
            const Json* es = e.find("step");
            if (!es || es->asNumber() != st.asNumber()) throw GymV2Error("tape.inputs: event step does not match its input step");
            flat.push(e);
        }
    }
    std::vector<std::string> errs;
    s.events = parseEvents(flat, s, "tape.inputs", errs);
    if (!errs.empty()) throw GymV2Error(errs);
    const Json& h = need(tape, "hashing", "tape");
    RunOptions o;
    o.quantum = need(h, "quantum", "tape.hashing").asNumber();
    o.interval = int(need(h, "interval", "tape.hashing").asNumber());
    if (!(o.quantum > 0) || o.interval < 1) throw GymV2Error("tape.hashing: invalid quantum or interval");
    auto rec = framesFromJson(need(tape, "frames", "tape"));
    if (rec.empty()) throw GymV2Error("tape.frames: empty");
    auto recM = metricsFromJson(need(tape, "metrics", "tape"));

    ReplayResult rr;
    rr.run = runScene(s, o);
    Json fc = frameCompare(rec, rr.run.frames);
    bool hashes = fc.find("identical")->asBool();
    bool exact = hashes && fc.find("exact_mismatched")->asNumber() == 0;
    double mdrift = 0;
    std::vector<std::string> bad;
    for (auto& kv : recM) {
        if (isTimingMetric(kv.first)) continue;
        auto it = rr.run.metrics.find(kv.first);
        if (it == rr.run.metrics.end()) { bad.push_back(kv.first); continue; }
        double d = std::abs(canon(it->second) - kv.second);
        mdrift = std::max(mdrift, d);
        if (!(d <= tolerance)) bad.push_back(kv.first);
    }
    bool framesOk = hashes;
    if (!hashes && tolerance > 0)
        framesOk = fc.find("compared")->asNumber() == double(rec.size()) && fc.find("max_drift")->asNumber() <= tolerance;
    rr.exact = exact;
    rr.match = framesOk && bad.empty() && rr.run.finite;
    Json j = jo();
    j.set("tool", js("physics_gym"));
    j.set("command", js("replay"));
    j.set("ok", jb(true));
    j.set("name", js(s.name));
    j.set("match", jb(rr.match));
    j.set("bit_exact", jb(exact));
    j.set("tolerance", jn(tolerance));
    j.set("frames", fc);
    j.set("max_metric_drift", jn(mdrift));
    j.set("metric_mismatches", jstrs(bad));
    j.set("recorded_final_hash", js(hex64(rec.back().hash)));
    j.set("replayed_final_hash", js(rr.run.frames.empty() ? "" : hex64(rr.run.frames.back().hash)));
    j.set("metrics", metricsToJson(rr.run.metrics));
    rr.report = j;
    return rr;
}

// ------------------------------------------------------------------ tuning
namespace {
struct Dim {
    std::string name, type;
    double lo = 0, hi = 1;
    bool log = false;
    std::vector<std::string> choices;
    double decode(double u) const {
        u = clamp01(u);
        if (type == "choice") return std::min<double>(double(choices.size() - 1), std::floor(u * double(choices.size())));
        double v = log ? std::exp(std::log(lo) + u * (std::log(hi) - std::log(lo))) : lo + u * (hi - lo);
        if (type == "int") v = std::round(v);
        v = canon(std::clamp(v, lo, hi));
        return std::clamp(v, lo, hi);
    }
    double encode(double v) const {
        if (type == "choice") return (v + 0.5) / double(choices.size());
        if (hi <= lo) return 0;
        v = std::clamp(v, lo, hi);
        return log ? (std::log(v) - std::log(lo)) / (std::log(hi) - std::log(lo)) : (v - lo) / (hi - lo);
    }
};
struct Term { std::string metric; double weight = 1, scale = 1; bool maximize = true; };
struct Trial {
    int id = 0;
    std::string stage;
    std::vector<double> u;
    GymSceneDesc scene;
    std::map<std::string, double> metrics;
    double objective = 0;
    double violation = 0;
    std::vector<std::string> reasons;
    bool feasible() const { return reasons.empty(); }
};
bool better(const Trial& a, const Trial& b) {
    if (a.feasible() != b.feasible()) return a.feasible();
    if (!a.feasible() && a.violation != b.violation) return a.violation < b.violation;
    return a.objective > b.objective;
}
Json paramsOf(const GymSceneDesc& s, const std::vector<Dim>& dims) {
    Json p = jo();
    for (auto& d : dims) p.set(d.name, d.type == "choice" ? js(s.sparam(d.name)) : jn(s.param(d.name)));
    return p;
}
}  // namespace

TuneResult tuneScene(const GymSceneDesc& base, const Json& space, int budget) {
    if (budget < 1 || budget > 10000) throw GymV2Error("budget must be in [1, 10000]");
    std::vector<std::string> errs;
    std::vector<Dim> dims;
    std::vector<Term> terms;
    std::map<std::string, MetricBound> cons;
    bool requireStable = true;
    uint64_t seed = base.seed;
    double exploreFrac = 0.5;
    auto defs = paramDefs(base.type, base.gymScene);
    auto names = metricNames(base.type, base.gymScene);
    auto known = [&](const std::string& m) { return base.type == "gym" || std::find(names.begin(), names.end(), m) != names.end(); };
    {
        Reader r(space, "search_space", errs);
        if (!space.isObject()) throw GymV2Error(errs);
        if (r.has("schema")) r.str("schema", "");
        seed = uint64_t(r.num("seed", double(base.seed), 0, 4294967295.0));
        exploreFrac = r.num("explore_fraction", 0.5, 0.0, 1.0);
        const Json* ps = r.get("params", true);
        if (ps && (!ps->isObject() || ps->members().empty())) r.err(r.key("params"), "expected a non-empty object");
        else if (ps) {
            for (auto& kv : ps->members()) {
                std::string p = r.key("params") + "." + kv.first;
                auto d = std::find_if(defs.begin(), defs.end(), [&](const ParamDef& x) { return x.name == kv.first; });
                if (d == defs.end()) { errs.push_back(p + ": unknown parameter for type '" + base.type + "'"); continue; }
                Reader q(kv.second, p, errs);
                if (!kv.second.isObject()) continue;
                Dim dim;
                dim.name = kv.first;
                dim.type = q.choice("type", {d->type, "float", "int", "choice"});
                if ((dim.type == "choice") != (d->type == "choice") || (d->type == "int" && dim.type == "float"))
                    q.err(q.key("type"), "incompatible with parameter type '" + d->type + "'");
                if (d->type == "choice") {
                    dim.type = "choice";
                    const Json* vs = q.get("values");
                    if (!vs) dim.choices = d->choices;
                    else if (!vs->isArray() || vs->items().empty()) q.err(q.key("values"), "expected a non-empty array");
                    else for (auto& v : vs->items()) {
                        if (!v.isString() || std::find(d->choices.begin(), d->choices.end(), v.asString()) == d->choices.end())
                            q.err(q.key("values"), "unsupported choice");
                        else dim.choices.push_back(v.asString());
                    }
                } else {
                    dim.lo = canon(q.num("min", d->lo, d->lo, d->hi, true));
                    dim.hi = canon(q.num("max", d->hi, d->lo, d->hi, true));
                    dim.log = q.boolean("log", false);
                    if (dim.lo > dim.hi) q.err(p, "min > max");
                    if (dim.log && dim.lo <= 0) q.err(q.key("log"), "log scale requires min > 0");
                }
                dims.push_back(dim);
            }
        }
        if (const Json* ob = r.get("objective")) {
            std::vector<Json> list;
            if (ob->isArray()) list = ob->items(); else list.push_back(*ob);
            for (size_t i = 0; i < list.size(); ++i) {
                Reader q(list[i], r.key("objective") + "[" + std::to_string(i) + "]", errs);
                if (!list[i].isObject()) continue;
                Term t;
                t.metric = q.str("metric", "score", true);
                if (!known(t.metric)) q.err(q.key("metric"), "unknown metric '" + t.metric + "'");
                t.weight = q.num("weight", 1.0, 0.0, 1e9);
                t.scale = q.num("scale", 1.0, 1e-12, 1e12);
                std::string def = metricDirection(t.metric) < 0 ? "minimize" : "maximize";
                t.maximize = q.choice("goal", {def, "maximize", "minimize"}) == "maximize";
                terms.push_back(t);
            }
        }
        if (terms.empty()) terms.push_back(Term{"score", 1.0, 1.0, true});
        cons["max_penetration_m"] = {false, true, 0, 0.25};
        cons["energy_ratio"] = {false, true, 0, 3.0};
        cons["max_speed"] = {false, true, 0, 100.0};
        if (const Json* c = r.get("constraints")) {
            Reader q(*c, r.key("constraints"), errs);
            requireStable = q.boolean("require_stable", true);
            if (c->isObject()) for (auto& kv : c->members()) {
                if (kv.first == "require_stable") continue;
                std::string m = kv.first;
                if (m.rfind("max_", 0) == 0 && !known(m)) m = m.substr(4);
                if (m == "step_time_budget_ms") m = "step_time_ms";
                if (!known(m)) { q.get(kv.first); q.err(q.key(kv.first), "unknown constraint metric"); continue; }
                cons[m] = {false, true, 0, q.num(kv.first, 0, -1e300, 1e300)};
            }
        }
    }
    if (!errs.empty()) throw GymV2Error(errs);

    TuneResult out;
    std::vector<Trial> trials;
    std::map<std::string, int> cache;
    auto apply = [&](const std::vector<double>& u) {
        GymSceneDesc s = base;
        for (size_t i = 0; i < dims.size(); ++i) {
            double v = dims[i].decode(u[i]);
            if (dims[i].type == "choice") s.strParams[dims[i].name] = dims[i].choices[size_t(v)];
            else s.numParams[dims[i].name] = v;
        }
        return s;
    };
    auto evaluate = [&](const std::string& stage, std::vector<double> u, GymSceneDesc s) -> int {
        std::string key = paramsOf(s, dims).dump(false);
        auto c = cache.find(key);
        if (c != cache.end()) return c->second;
        if (int(trials.size()) >= budget) return -1;
        Trial t;
        t.id = int(trials.size());
        t.stage = stage;
        t.u = std::move(u);
        t.scene = std::move(s);
        RunOptions o;
        o.recordFrames = false;
        try {
            RunResult rr = runScene(t.scene, o);
            t.metrics = rr.metrics;
            if (!rr.finite) { t.reasons.push_back("non-finite state"); t.violation += 1e6; }
            if (requireStable && t.metrics["stable"] < 0.5) { t.reasons.push_back("unstable"); t.violation += 1e3; }
            for (auto& kv : cons) {
                auto it = t.metrics.find(kv.first);
                if (it == t.metrics.end()) continue;
                if (!(it->second <= kv.second.max)) {
                    t.reasons.push_back(kv.first + " = " + fmt(it->second) + " > " + fmt(kv.second.max));
                    t.violation += std::isfinite(it->second) ? (it->second - kv.second.max) / std::max(1e-9, std::abs(kv.second.max)) : 1e6;
                }
            }
            for (auto& tm : terms) {
                auto it = t.metrics.find(tm.metric);
                if (it == t.metrics.end()) throw GymV2Error("objective metric '" + tm.metric + "' not reported");
                t.objective += tm.weight * (tm.maximize ? it->second : -it->second) / tm.scale;
            }
            if (!std::isfinite(t.objective)) { t.objective = -1e300; t.reasons.push_back("non-finite objective"); t.violation += 1e6; }
        } catch (const GymV2Error& e) {
            if (base.type != "gym" || t.id == 0) throw;
            t.reasons.push_back(e.what());
            t.violation = 1e9;
            t.objective = -1e300;
        }
        Json line = jo();
        line.set("trial", jn(t.id));
        line.set("stage", js(t.stage));
        line.set("params", paramsOf(t.scene, dims));
        line.set("objective", jn(t.objective));
        line.set("feasible", jb(t.feasible()));
        line.set("violations", jstrs(t.reasons));
        line.set("metrics", metricsToJson(t.metrics));
        out.trace += line.dump(false) + "\n";
        cache[key] = t.id;
        trials.push_back(std::move(t));
        return int(trials.size()) - 1;
    };
    auto bestIdx = [&]() {
        int b = 0;
        for (auto& t : trials) if (better(t, trials[size_t(b)])) b = t.id;
        return b;
    };

    std::vector<double> u0;
    for (auto& d : dims) {
        if (d.type == "choice") {
            auto it = std::find(d.choices.begin(), d.choices.end(), base.sparam(d.name));
            u0.push_back(d.encode(it == d.choices.end() ? 0 : double(it - d.choices.begin())));
        } else u0.push_back(d.encode(base.param(d.name)));
    }
    evaluate("baseline", u0, base);

    Rng rng(seed ^ 0xA5A5A5A5ULL);
    const int rest = budget - 1;
    int nExplore = int(std::round(rest * exploreFrac));
    if (rest > 0 && exploreFrac > 0) nExplore = std::max(1, nExplore);
    std::vector<std::vector<double>> lhs(size_t(nExplore), std::vector<double>(dims.size()));
    for (size_t d = 0; d < dims.size(); ++d) {
        std::vector<int> perm(static_cast<size_t>(nExplore));
        for (int i = 0; i < nExplore; ++i) perm[size_t(i)] = i;
        for (int i = nExplore - 1; i > 0; --i) std::swap(perm[size_t(i)], perm[size_t(rng.below(i + 1))]);
        for (int i = 0; i < nExplore; ++i) lhs[size_t(i)][d] = (perm[size_t(i)] + rng.uni()) / nExplore;
    }
    for (auto& u : lhs) evaluate("explore", u, apply(u));

    // Coordinate pattern search from the incumbent, halving the step on stagnation.
    double stepSz = 0.25;
    int guard = 0;
    while (int(trials.size()) < budget && guard++ < 64) {
        bool improved = false;
        for (size_t d = 0; d < dims.size() && int(trials.size()) < budget; ++d) {
            int b = bestIdx();
            std::vector<double> c = trials[size_t(b)].u;
            std::vector<double> cands;
            if (dims[d].type == "choice") {
                for (size_t k = 0; k < dims[d].choices.size(); ++k) cands.push_back(dims[d].encode(double(k)));
            } else {
                double st = stepSz;
                if (dims[d].type == "int" && dims[d].hi > dims[d].lo) st = std::max(st, 1.0 / (dims[d].hi - dims[d].lo));
                cands = {clamp01(c[d] + st), clamp01(c[d] - st)};
            }
            for (double v : cands) {
                auto u = c;
                u[d] = v;
                int id = evaluate("refine", u, apply(u));
                if (id >= 0 && better(trials[size_t(id)], trials[size_t(b)])) { improved = true; break; }
            }
        }
        if (!improved) {
            stepSz *= 0.5;
            if (stepSz < 1e-3) break;
        }
    }

    const Trial& b0 = trials.front();
    const Trial& bb = trials[size_t(bestIdx())];
    out.feasible = bb.feasible();
    out.before = b0.objective;
    out.after = bb.objective;
    int feas = 0;
    for (auto& t : trials) feas += t.feasible() ? 1 : 0;
    auto side = [&](const Trial& t) {
        Json j = jo();
        j.set("trial", jn(t.id));
        j.set("stage", js(t.stage));
        j.set("objective", jn(t.objective));
        j.set("feasible", jb(t.feasible()));
        j.set("violations", jstrs(t.reasons));
        j.set("params", paramsOf(t.scene, dims));
        j.set("metrics", metricsToJson(t.metrics));
        return j;
    };
    Json delta = jo();
    for (auto& kv : bb.metrics) {
        auto it = b0.metrics.find(kv.first);
        if (it != b0.metrics.end()) delta.set(kv.first, jn(kv.second - it->second));
    }
    Json obj = ja();
    for (auto& t : terms) {
        Json j = jo();
        j.set("metric", js(t.metric)); j.set("weight", jn(t.weight)); j.set("scale", jn(t.scale));
        j.set("goal", js(t.maximize ? "maximize" : "minimize"));
        obj.push(j);
    }
    Json cj = jo();
    for (auto& kv : cons) cj.set(kv.first, jn(kv.second.max));
    cj.set("require_stable", jb(requireStable));
    Json& j = out.report;
    j = jo();
    j.set("tool", js("physics_gym"));
    j.set("command", js("tune"));
    j.set("kind", js("mphys.gym.tune/v1"));
    j.set("ok", jb(true));
    j.set("name", js(base.name));
    j.set("optimizer", js("latin-hypercube + coordinate pattern search"));
    j.set("seed", jn(double(seed)));
    j.set("budget", jn(budget));
    j.set("trials", jn(double(trials.size())));
    j.set("feasible_trials", jn(feas));
    j.set("objective_terms", obj);
    j.set("constraints", cj);
    j.set("best_params", paramsOf(bb.scene, dims));
    j.set("best_scene", sceneToJson(bb.scene));
    j.set("before", side(b0));
    j.set("after", side(bb));
    j.set("objective_delta", jn(bb.objective - b0.objective));
    j.set("metric_delta", delta);
    j.set("improved", jb(bb.id != 0));
    j.set("run", runToJson(runScene(bb.scene)));
    return out;
}

// ------------------------------------------------------------------ baseline / diff
Json saveBaseline(const GymSceneDesc& s, const RunOptions& o) {
    RunResult r = runScene(s, o);
    Json j = jo();
    j.set("kind", js("mphys.gym.baseline/v1"));
    j.set("name", js(s.name));
    j.set("type", js(s.type));
    j.set("scene", sceneToJson(s));
    j.set("run", runToJson(r));
    return j;
}

namespace {
struct Rule {
    int dir = 0;
    double absTol = 0, relTol = 0.1, warnRel = 0.05;
    bool hasMin = false, hasMax = false;
    double min = 0, max = 0;
    bool ignore = false;
};
struct GateCfg {
    std::map<std::string, Rule> rules;
    bool requireFinite = true, requireStable = true, requireReplay = true, requireIdentical = false;
    bool failOnWarn = false, sceneThresholds = true;
    double replayTol = 0;
    Rule rule(const std::string& m) const {
        auto it = rules.find(m);
        return it != rules.end() ? it->second : defaultRule(m);
    }
    static Rule defaultRule(const std::string& m) {
        Rule r;
        r.dir = metricDirection(m);
        r.absTol = 1e-3;
        if (m == "score") { r.absTol = 0.01; r.relTol = 0.05; r.warnRel = 0.02; }
        if (m == "finite" || m == "stable") { r.absTol = 0; r.relTol = 0; r.warnRel = 0; }
        if (m == "max_penetration_m") { r.absTol = 0.005; r.relTol = 0.25; r.warnRel = 0.1; }
        if (m == "jitter") { r.absTol = 0.05; r.relTol = 0.5; r.warnRel = 0.25; }
        if (m == "energy_ratio") { r.absTol = 0.05; r.relTol = 0.1; r.warnRel = 0.05; }
        if (m == "peak_energy" || m == "final_energy" || m == "max_speed" || m == "drift_m") { r.absTol = 0.1; r.relTol = 0.5; r.warnRel = 0.25; }
        if (isTimingMetric(m)) { r.absTol = 10.0; r.relTol = 3.0; r.warnRel = 1.5; }
        return r;
    }
};

GateCfg parseGate(const Json& th) {
    GateCfg g;
    if (th.isNull()) return g;
    std::vector<std::string> errs;
    {
        Reader r(th, "thresholds", errs);
        if (!th.isObject()) throw GymV2Error(errs);
        r.str("schema", "");
        g.requireFinite = r.boolean("require_finite", true);
        g.requireStable = r.boolean("require_stable", true);
        g.requireReplay = r.boolean("require_replay_match", true);
        g.requireIdentical = r.boolean("require_identical_frames", false);
        g.failOnWarn = r.boolean("fail_on_warn", false);
        g.sceneThresholds = r.boolean("enforce_scene_thresholds", true);
        g.replayTol = r.num("replay_tolerance", 0.0, 0.0, 1e9);
        if (const Json* ms = r.get("metrics")) {
            if (!ms->isObject()) r.err(r.key("metrics"), "expected an object");
            else for (auto& kv : ms->members()) {
                Reader q(kv.second, r.key("metrics") + "." + kv.first, errs);
                if (!kv.second.isObject()) continue;
                Rule ru = GateCfg::defaultRule(kv.first);
                std::string d0 = ru.dir > 0 ? "higher" : ru.dir < 0 ? "lower" : "none";
                std::string d = q.choice("direction", {d0, "higher", "lower", "none"});
                ru.dir = d == "higher" ? 1 : d == "lower" ? -1 : 0;
                ru.absTol = q.num("abs_tol", ru.absTol, 0, 1e300);
                ru.relTol = q.num("rel_tol", ru.relTol, 0, 1e300);
                ru.warnRel = q.num("warn_rel", std::min(ru.warnRel, ru.relTol), 0, 1e300);
                ru.ignore = q.boolean("ignore", false);
                if (q.has("min")) { ru.hasMin = true; ru.min = q.num("min", 0, -1e300, 1e300); }
                if (q.has("max")) { ru.hasMax = true; ru.max = q.num("max", 0, -1e300, 1e300); }
                g.rules[kv.first] = ru;
            }
        }
    }
    if (!errs.empty()) throw GymV2Error(errs);
    return g;
}

Json diffImpl(const Json& baseline, const Json& candidate, const GateCfg& g) {
    const Json& B = runPayload(baseline, "baseline");
    const Json& C = runPayload(candidate, "candidate");
    auto bm = metricsFromJson(*B.find("metrics"));
    auto cm = metricsFromJson(*C.find("metrics"));
    Json rows = ja();
    std::map<std::string, int> cnt{{"IMPROVED", 0}, {"UNCHANGED", 0}, {"WARN", 0}, {"REGRESSED", 0}};
    std::set<std::string> all;
    for (auto& kv : bm) all.insert(kv.first);
    for (auto& kv : cm) all.insert(kv.first);
    for (auto& n : all) {
        Rule ru = g.rule(n);
        if (ru.ignore) continue;
        auto bi = bm.find(n), ci = cm.find(n);
        double b = bi == bm.end() ? std::nan("") : bi->second;
        double c = ci == cm.end() ? std::nan("") : ci->second;
        double d = c - b;
        double rel = d / std::max(std::abs(b), 1e-12);
        std::string st = "UNCHANGED", why;
        if (!std::isfinite(b) || !std::isfinite(c)) {
            st = "REGRESSED";
            why = bi == bm.end() || ci == cm.end() ? "metric missing on one side" : "non-finite value";
        } else if (ru.dir != 0) {
            double worse = -ru.dir * d;
            double tol = std::max(ru.absTol, ru.relTol * std::abs(b));
            double warn = std::max(ru.absTol * 0.5, ru.warnRel * std::abs(b));
            if (ru.absTol == 0 && ru.relTol == 0) warn = 0;
            if (worse > tol) st = "REGRESSED";
            else if (worse > warn) st = "WARN";
            else if (-worse > std::max(warn, 1e-12)) st = "IMPROVED";
        }
        if (std::isfinite(c) && ru.hasMax && c > ru.max) { st = "REGRESSED"; why = "above max " + fmt(ru.max); }
        if (std::isfinite(c) && ru.hasMin && c < ru.min) { st = "REGRESSED"; why = "below min " + fmt(ru.min); }
        cnt[st]++;
        Json r = jo();
        r.set("metric", js(n));
        r.set("baseline", jn(b));
        r.set("candidate", jn(c));
        r.set("abs_delta", jn(d));
        r.set("rel_delta", jn(rel));
        r.set("direction", js(ru.dir > 0 ? "higher" : ru.dir < 0 ? "lower" : "none"));
        r.set("status", js(st));
        if (!why.empty()) r.set("reason", js(why));
        rows.push(r);
    }
    std::vector<FrameHash> bf, cf;
    if (auto* f = B.find("frames")) bf = framesFromJson(*f);
    if (auto* f = C.find("frames")) cf = framesFromJson(*f);
    Json j = jo();
    j.set("tool", js("physics_gym"));
    j.set("command", js("diff"));
    j.set("kind", js("mphys.gym.diff/v1"));
    j.set("ok", jb(true));
    std::string verdict = cnt["REGRESSED"] ? "REGRESSED" : cnt["WARN"] ? "WARN" : cnt["IMPROVED"] ? "IMPROVED" : "UNCHANGED";
    j.set("verdict", js(verdict));
    Json cj = jo();
    for (auto& kv : cnt) cj.set(kv.first, jn(kv.second));
    j.set("counts", cj);
    j.set("metrics", rows);
    j.set("frames", frameCompare(bf, cf));
    return j;
}
std::string cell(const Json* v) {
    if (!v || v->isNull()) return "n/a";
    if (v->isNumber()) return fmt(v->asNumber());
    if (v->isBool()) return v->asBool() ? "true" : "false";
    return v->asString();
}
}  // namespace

Json diffRuns(const Json& baseline, const Json& candidate, const Json& thresholds) {
    return diffImpl(baseline, candidate, parseGate(thresholds));
}

std::string diffToMarkdown(const Json& d) {
    std::ostringstream o;
    o << "## Physics Gym diff: " << cell(d.find("verdict")) << "\n\n";
    o << "| Metric | Baseline | Candidate | Delta | Rel | Status |\n|---|---:|---:|---:|---:|---|\n";
    for (auto& r : d.find("metrics")->items()) {
        o << "| " << cell(r.find("metric")) << " | " << cell(r.find("baseline")) << " | " << cell(r.find("candidate"))
          << " | " << cell(r.find("abs_delta")) << " | ";
        const Json* rel = r.find("rel_delta");
        o << (rel->isNumber() && std::isfinite(rel->asNumber()) ? fmt(rel->asNumber() * 100) + "%" : "n/a");
        o << " | " << cell(r.find("status"));
        if (r.has("reason")) o << " (" << cell(r.find("reason")) << ")";
        o << " |\n";
    }
    const Json& f = *d.find("frames");
    o << "\nFrames: " << cell(f.find("compared")) << " compared, " << cell(f.find("mismatched"))
      << " mismatched, first mismatch step " << cell(f.find("first_mismatch_step"))
      << ", max drift " << cell(f.find("max_drift")) << "\n";
    return o.str();
}

// ------------------------------------------------------------------ gate
GateResult runGate(const Json& baseline, const GymSceneDesc& s, const Json* tape, const Json& thresholds) {
    GateCfg g = parseGate(thresholds);
    const Json& B = runPayload(baseline, "baseline");
    if (const Json* t = B.find("type"))
        if (t->isString() && t->asString() != s.type) throw GymV2Error("baseline type '" + t->asString() + "' does not match scene type '" + s.type + "'");
    RunOptions o;
    if (const Json* h = B.find("hashing")) {
        if (auto* q = h->find("quantum")) if (q->asNumber() > 0) o.quantum = q->asNumber();
        if (auto* i = h->find("interval")) if (i->asNumber() >= 1) o.interval = int(i->asNumber());
    }
    RunResult r = runScene(s, o);
    Json cand = canonicalize(runToJson(r));
    Json diff = diffImpl(baseline, cand, g);
    Json checks = ja();
    std::vector<std::string> fails;
    auto check = [&](const std::string& name, bool ok, const std::string& detail) {
        Json c = jo();
        c.set("check", js(name));
        c.set("status", js(ok ? "PASS" : "FAIL"));
        c.set("detail", js(detail));
        checks.push(c);
        if (!ok) fails.push_back(name + ": " + detail);
    };
    bool finite = r.finite;
    for (auto& kv : r.metrics) finite = finite && std::isfinite(kv.second);
    if (g.requireFinite) check("finite", finite, finite ? "no NaN/Inf" : "NaN/Inf detected");
    if (g.requireStable) check("stable", r.metrics["stable"] > 0.5, r.metrics["stable"] > 0.5 ? "stable" : "simulation unstable");
    Json rep;
    if (tape) {
        ReplayResult rr = replayTape(*tape, g.replayTol);
        rep = rr.report;
        if (g.requireReplay)
            check("replay_determinism", rr.match, rr.match ? "replay hashes match (" + cell(rep.find("replayed_final_hash")) + ")"
                                                           : "replay drift: " + cell(rep.find("frames")->find("mismatched")) + " frames mismatched");
    }
    std::vector<std::string> reg, warn;
    for (auto& m : diff.find("metrics")->items()) {
        std::string st = m.find("status")->asString();
        std::string desc = m.find("metric")->asString() + " " + cell(m.find("baseline")) + " -> " + cell(m.find("candidate"));
        if (m.has("reason")) desc += " (" + m.find("reason")->asString() + ")";
        if (st == "REGRESSED") reg.push_back(desc);
        if (st == "WARN") warn.push_back(desc);
    }
    auto join = [](const std::vector<std::string>& v) { std::string s2; for (auto& x : v) s2 += (s2.empty() ? "" : "; ") + x; return s2; };
    check("metric_regression", reg.empty(), reg.empty() ? "all metrics within tolerance" : join(reg));
    for (auto& kv : g.rules)
        if ((kv.second.hasMin || kv.second.hasMax) && !r.metrics.count(kv.first))
            check("limit_" + kv.first, false, "metric not reported");
    if (g.failOnWarn) check("warnings", warn.empty(), warn.empty() ? "none" : join(warn));
    if (g.sceneThresholds) check("scene_thresholds", r.violations.empty(), r.violations.empty() ? "all satisfied" : join(r.violations));
    if (g.requireIdentical) {
        bool id = diff.find("frames")->find("identical")->asBool();
        check("identical_frames", id, id ? "frame hashes identical" : "frame hashes differ from baseline");
    }
    GateResult out;
    out.passed = fails.empty();
    Json& j = out.report;
    j = jo();
    j.set("tool", js("physics_gym"));
    j.set("command", js("gate"));
    j.set("kind", js("mphys.gym.gate/v1"));
    j.set("ok", jb(true));
    j.set("name", js(s.name));
    j.set("status", js(out.passed ? "PASS" : "FAIL"));
    j.set("exit_code", jn(out.passed ? 0 : 2));
    j.set("checks", checks);
    j.set("failures", jstrs(fails));
    j.set("warnings", jstrs(warn));
    j.set("diff", diff);
    if (tape) j.set("replay", rep);
    j.set("candidate_metrics", metricsToJson(r.metrics));
    std::ostringstream md;
    md << "# Physics Gym gate: " << (out.passed ? "PASS" : "FAIL") << " (" << s.name << ")\n\n";
    md << "| Check | Status | Detail |\n|---|---|---|\n";
    for (auto& c : checks.items()) md << "| " << cell(c.find("check")) << " | " << cell(c.find("status")) << " | " << cell(c.find("detail")) << " |\n";
    md << "\n" << diffToMarkdown(diff);
    out.markdown = md.str();
    j.set("summary_markdown", js(out.markdown));
    return out;
}

}  // namespace v2
}  // namespace mphys_gym
