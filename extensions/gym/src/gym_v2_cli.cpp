#include "gym_v2_internal.hpp"
#include "mphys_ext/gym/physics_gym.hpp"

#include <cstdlib>
#include <iostream>
#include <sys/stat.h>

namespace mphys_gym {
namespace v2 {
using namespace detail;

namespace {
bool isFile(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
void makeDirs(const std::string& dir) {
    std::string cur;
    for (size_t i = 0; i <= dir.size(); ++i) {
        if (i == dir.size() || dir[i] == '/') if (!cur.empty()) ::mkdir(cur.c_str(), 0755);
        if (i < dir.size()) cur.push_back(dir[i]);
    }
}
void writeOut(const std::string& path, const std::string& text) {
    size_t s = path.find_last_of('/');
    if (s != std::string::npos && s > 0) makeDirs(path.substr(0, s));
    writeTextFile(path, text);
}

struct Args {
    std::map<std::string, std::string> v;
    bool has(const std::string& k) const { return v.count(k) > 0; }
    std::string get(const std::string& k, const std::string& d = "") const { auto i = v.find(k); return i == v.end() ? d : i->second; }
    std::string req(const std::string& k) const {
        if (!has(k)) throw GymV2Error("missing required flag " + k);
        return v.at(k);
    }
    double num(const std::string& k, double d, double lo, double hi) const {
        if (!has(k)) return d;
        char* e = nullptr;
        const std::string& s = v.at(k);
        double x = std::strtod(s.c_str(), &e);
        if (s.empty() || *e || !(x >= lo && x <= hi)) throw GymV2Error(k + " must be a number in [" + fmt(lo) + ", " + fmt(hi) + "]");
        return x;
    }
    int integer(const std::string& k, int d, int lo, int hi) const {
        double x = num(k, d, lo, hi);
        if (std::floor(x) != x) throw GymV2Error(k + " must be an integer");
        return int(x);
    }
};

Args parseArgs(const std::vector<std::string>& a, size_t start, std::set<std::string> valued, std::set<std::string> flags) {
    Args out;
    for (size_t i = start; i < a.size(); ++i) {
        const std::string& k = a[i];
        if (out.has(k)) throw GymV2Error("duplicate flag " + k);
        if (flags.count(k)) out.v[k] = "1";
        else if (valued.count(k) && i + 1 < a.size()) out.v[k] = a[++i];
        else throw GymV2Error("unknown or incomplete argument '" + k + "'");
    }
    return out;
}

int emit(Json j, int code) {
    j.set("exit_code", jn(code));
    std::cout << j.dump(true) << "\n";
    return code;
}
void save(const std::string& p, const Json& j) { writeOut(p, j.dump(true) + "\n"); }

const std::map<std::string, std::string>& usages() {
    static const std::map<std::string, std::string> u{
        {"validate", "physics_gym validate --scene <scene.json>"},
        {"run", "physics_gym run --scene <scene.json> [--out <run.json>] [--out-dir <dir>] [--strict] [--keyframe-interval N]"},
        {"record", "physics_gym record --scene <scene.json> --tape <tape.json> [--inputs <events.json>] [--keyframe-interval N]"},
        {"replay", "physics_gym replay --tape <tape.json> [--verify] [--tolerance T] [--out <replay.json>]"},
        {"tune", "physics_gym tune --scene <scene.json> --search-space <space.json> --budget <N> --out <best.json> [--trace <trace.jsonl>]"},
        {"baseline", "physics_gym baseline save --scene <scene.json> --out <baseline.json> [--keyframe-interval N]"},
        {"diff", "physics_gym diff --baseline <baseline.json> --candidate <run.json> [--thresholds <gate.json>] [--out <diff.json>] [--md <diff.md>] [--strict]"},
        {"gate", "physics_gym gate --baseline <baseline.json> --scene <scene.json> [--tape <tape.json>] [--thresholds <gate.json>] [--out <gate_report.json>] [--md <gate_report.md>]"},
    };
    return u;
}

RunOptions runOpts(const Args& a) {
    RunOptions o;
    o.interval = a.integer("--keyframe-interval", 0, 1, 20000);
    return o;
}
}  // namespace

std::string v2Usage() {
    std::string s;
    for (const char* k : {"validate", "run", "record", "replay", "tune", "baseline", "diff", "gate"}) s += "  " + usages().at(k) + "\n";
    return s;
}

bool isV2Command(const std::vector<std::string>& args) {
    if (args.empty()) return false;
    const std::string& c = args[0];
    if (c == "run") {
        for (size_t i = 1; i + 1 < args.size(); ++i) {
            if (args[i] != "--scene") continue;
            const std::string& v = args[i + 1];
            for (auto& s : sceneRegistry()) if (s.id == v) return false;
            return (v.size() > 5 && v.compare(v.size() - 5, 5, ".json") == 0) || v.find('/') != std::string::npos || isFile(v);
        }
        return false;
    }
    if (c == "guard") return std::find(args.begin(), args.end(), "--baseline") != args.end();
    return usages().count(c) > 0;
}

int runV2Command(const std::vector<std::string>& args) {
    std::string cmd = args.at(0);
    if (cmd == "guard") cmd = "gate";
    for (auto& a : args) if (a == "--help" || a == "-h") {
        std::cout << "Usage: " << usages().at(cmd) << "\nExit codes: 0 ok, 1 invalid input/usage, 2 check failed\n";
        return 0;
    }
    try {
        if (cmd == "validate") {
            Args a = parseArgs(args, 1, {"--scene"}, {});
            GymSceneDesc s = loadScene(a.req("--scene"));
            Json j = jo();
            j.set("tool", js("physics_gym"));
            j.set("command", js(cmd));
            j.set("ok", jb(true));
            j.set("valid", jb(true));
            j.set("name", js(s.name));
            j.set("type", js(s.type));
            j.set("events", jn(double(s.events.size())));
            if (s.type != "gym") j.set("entities", jn(double(entityIds(s).size())));
            j.set("metrics", jstrs(metricNames(s.type, s.gymScene)));
            Json ps = jo();
            for (auto& d : paramDefs(s.type, s.gymScene)) {
                Json p = jo();
                p.set("type", js(d.type));
                p.set("description", js(d.description));
                if (d.type == "choice") p.set("choices", jstrs(d.choices));
                else if (s.type != "gym") { p.set("min", jn(d.lo)); p.set("max", jn(d.hi)); }
                ps.set(d.name, p);
            }
            j.set("params", ps);
            j.set("scene", sceneToJson(s));
            return emit(j, 0);
        }
        if (cmd == "run") {
            Args a = parseArgs(args, 1, {"--scene", "--out", "--out-dir", "--keyframe-interval"}, {"--strict"});
            RunResult r = runScene(loadScene(a.req("--scene")), runOpts(a));
            Json j = runToJson(r);
            int code = (!r.finite || (a.has("--strict") && !r.passed)) ? 2 : 0;
            j.set("exit_code", jn(code));
            if (a.has("--out")) save(a.get("--out"), j);
            if (a.has("--out-dir")) save(a.get("--out-dir") + "/metrics.json", j);
            return emit(j, code);
        }
        if (cmd == "record") {
            Args a = parseArgs(args, 1, {"--scene", "--tape", "--inputs", "--keyframe-interval"}, {});
            GymSceneDesc s = loadScene(a.req("--scene"));
            std::string tp = a.req("--tape");
            if (a.has("--inputs")) {
                Json in = readJsonFile(a.get("--inputs"));
                const Json* arr = in.isObject() ? in.find("events") : &in;
                if (!arr) throw GymV2Error("inputs: expected an event array or {\"events\": [...]}");
                std::vector<std::string> errs;
                auto extra = parseEvents(canonicalize(*arr), s, "inputs", errs);
                if (!errs.empty()) throw GymV2Error(errs);
                s.events.insert(s.events.end(), extra.begin(), extra.end());
                std::stable_sort(s.events.begin(), s.events.end(), [](const GymEvent& x, const GymEvent& y) { return x.step < y.step; });
            }
            Json t = recordTape(s, runOpts(a));
            save(tp, t);
            Json j = jo();
            j.set("tool", js("physics_gym"));
            j.set("command", js(cmd));
            j.set("ok", jb(true));
            j.set("tape", js(tp));
            j.set("name", js(s.name));
            j.set("seed", jn(double(s.seed)));
            j.set("steps", jn(s.steps));
            j.set("input_steps", jn(double(t.find("inputs")->items().size())));
            j.set("frames", jn(double(t.find("frames")->items().size())));
            j.set("final_hash", *t.find("final_hash"));
            j.set("metrics", *t.find("metrics"));
            return emit(j, t.find("finite")->asBool() ? 0 : 2);
        }
        if (cmd == "replay") {
            Args a = parseArgs(args, 1, {"--tape", "--tolerance", "--out"}, {"--verify"});
            ReplayResult r = replayTape(readJsonFile(a.req("--tape")), a.num("--tolerance", 0, 0, 1e9));
            Json j = r.report;
            j.set("verified", jb(a.has("--verify")));
            int code = (a.has("--verify") && !r.match) || !r.run.finite ? 2 : 0;
            j.set("exit_code", jn(code));
            if (a.has("--out")) save(a.get("--out"), j);
            return emit(j, code);
        }
        if (cmd == "tune") {
            Args a = parseArgs(args, 1, {"--scene", "--search-space", "--budget", "--out", "--trace"}, {});
            GymSceneDesc s = loadScene(a.req("--scene"));
            Json sp = readJsonFile(a.req("--search-space"));
            a.req("--budget");
            std::string op = a.req("--out");
            TuneResult t = tuneScene(s, sp, a.integer("--budget", 0, 1, 10000));
            int code = t.feasible ? 0 : 2;
            t.report.set("exit_code", jn(code));
            if (a.has("--trace")) { writeOut(a.get("--trace"), t.trace); t.report.set("trace", js(a.get("--trace"))); }
            save(op, t.report);
            Json brief = jo();
            for (auto& kv : t.report.members()) if (kv.first != "run" && kv.first != "best_scene") brief.set(kv.first, kv.second);
            brief.set("out", js(op));
            return emit(brief, code);
        }
        if (cmd == "baseline") {
            if (args.size() < 2 || args[1] != "save") throw GymV2Error("usage: " + usages().at("baseline"));
            Args a = parseArgs(args, 2, {"--scene", "--out", "--keyframe-interval"}, {});
            GymSceneDesc s = loadScene(a.req("--scene"));
            std::string op = a.req("--out");
            Json b = saveBaseline(s, runOpts(a));
            save(op, b);
            const Json& r = *b.find("run");
            Json j = jo();
            j.set("tool", js("physics_gym"));
            j.set("command", js("baseline save"));
            j.set("ok", jb(true));
            j.set("out", js(op));
            j.set("name", js(s.name));
            j.set("final_hash", *r.find("final_hash"));
            j.set("metrics", *r.find("metrics"));
            return emit(j, r.find("finite")->asBool() ? 0 : 2);
        }
        if (cmd == "diff") {
            Args a = parseArgs(args, 1, {"--baseline", "--candidate", "--thresholds", "--out", "--md"}, {"--strict"});
            Json th = a.has("--thresholds") ? readJsonFile(a.get("--thresholds")) : Json();
            Json d = diffRuns(readJsonFile(a.req("--baseline")), readJsonFile(a.req("--candidate")), th);
            int code = a.has("--strict") && d.find("verdict")->asString() == "REGRESSED" ? 2 : 0;
            d.set("exit_code", jn(code));
            if (a.has("--out")) save(a.get("--out"), d);
            if (a.has("--md")) writeOut(a.get("--md"), diffToMarkdown(d));
            return emit(d, code);
        }
        if (cmd == "gate") {
            Args a = parseArgs(args, 1, {"--baseline", "--scene", "--tape", "--thresholds", "--out", "--md"}, {});
            Json b = readJsonFile(a.req("--baseline"));
            GymSceneDesc s = loadScene(a.req("--scene"));
            Json th = a.has("--thresholds") ? readJsonFile(a.get("--thresholds")) : Json();
            Json tape;
            if (a.has("--tape")) tape = readJsonFile(a.get("--tape"));
            GateResult g = runGate(b, s, a.has("--tape") ? &tape : nullptr, th);
            std::string md = a.get("--md");
            if (a.has("--out")) {
                std::string op = a.get("--out");
                save(op, g.report);
                if (md.empty()) md = (op.size() > 5 && op.compare(op.size() - 5, 5, ".json") == 0 ? op.substr(0, op.size() - 5) : op) + ".md";
            }
            if (!md.empty()) writeOut(md, g.markdown);
            return emit(g.report, g.passed ? 0 : 2);
        }
        throw GymV2Error("unknown command " + cmd);
    } catch (const GymV2Error& e) {
        Json j = jo();
        j.set("tool", js("physics_gym"));
        j.set("command", js(cmd));
        j.set("ok", jb(false));
        if (cmd == "validate") j.set("valid", jb(false));
        j.set("error", js(e.what()));
        j.set("errors", jstrs(e.errors()));
        return emit(j, 1);
    } catch (const std::exception& e) {
        Json j = errorJson(e.what());
        j.set("command", js(cmd));
        return emit(j, 1);
    }
}

}  // namespace v2
}  // namespace mphys_gym
