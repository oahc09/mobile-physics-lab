// Physics Gym v2: scene description, replay, tuning, baseline diff and gate.
#include "mphys_ext/gym/gym_v2.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace mphys_gym;
using namespace mphys_gym::v2;

namespace {
int gPass = 0, gTotal = 0;
void check(const std::string& name, bool ok, const std::string& detail = "") {
    ++gTotal;
    if (ok) ++gPass;
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << name;
    if (!detail.empty()) std::cout << " | " << detail;
    std::cout << "\n";
}
std::string gTmp;
std::string ex(const std::string& f) { return std::string(MPHYS_GYM_EXAMPLES) + "/" + f; }
std::string tmp(const std::string& f) { return gTmp + "/" + f; }
std::string slurp(const std::string& p) { std::ifstream f(p, std::ios::binary); std::ostringstream s; s << f.rdbuf(); return s.str(); }
struct Res { int code; Json j; std::string out; };
Res cli(const std::string& args) {
    std::string o = tmp("stdout.txt");
    int rc = std::system(("'" + std::string(MPHYS_GYM_BIN) + "' " + args + " > '" + o + "' 2>&1").c_str());
    Res r{WIFEXITED(rc) ? WEXITSTATUS(rc) : -1, Json(), slurp(o)};
    try { r.j = Json::parse(r.out); } catch (...) {}
    return r;
}
double num(const Json& j, const std::string& k) { auto* v = j.find(k); return v ? v->asNumber() : NAN; }
std::string str(const Json& j, const std::string& k) { auto* v = j.find(k); return v ? v->asString() : ""; }
bool yes(const Json& j, const std::string& k) { auto* v = j.find(k); return v && v->isBool() && v->asBool(); }
void put(const std::string& p, const Json& j) { writeTextFile(p, j.dump(true)); }
std::vector<std::string> errorsOf(const std::string& text) {
    try { parseScene(Json::parse(text)); } catch (const GymV2Error& e) { return e.errors(); }
    return {};
}
bool hasErr(const std::vector<std::string>& e, const std::string& s) {
    for (auto& x : e) if (x.find(s) != std::string::npos) return true;
    return false;
}
std::string statusOf(const Json& diff, const std::string& m) {
    for (auto& r : diff.find("metrics")->items()) if (str(r, "metric") == m) return str(r, "status");
    return "";
}
std::string checkOf(const Json& gate, const std::string& c) {
    for (auto& r : gate.find("checks")->items()) if (str(r, "check") == c) return str(r, "status");
    return "";
}
}  // namespace

int main() {
    gTmp = "/tmp/mphys_gym_v2_test_" + std::to_string(::getpid());
    ::mkdir(gTmp.c_str(), 0755);
    const std::string good = ex("scene_rigid_stack.json"), bad = ex("scene_rigid_stack_bad.json");

    // ---------------- 1. scene description
    for (const char* f : {"scene_rigid_stack.json", "scene_rigid_stack_bad.json", "scene_cloth.json", "scene_softbody.json",
                          "scene_fluid.json", "scene_legacy_gym.json"}) {
        Res v = cli("validate --scene " + ex(f));
        check(std::string("validate ") + f, v.code == 0 && yes(v.j, "valid"), str(v.j, "error"));
        Res r = cli("run --scene " + ex(f) + " --out " + tmp("run.json"));
        bool finite = r.code == 0 && yes(r.j, "finite");
        check(std::string("run ") + f, finite && r.j.find("frames") && !r.j.find("frames")->items().empty(), str(r.j, "error"));
        if (std::string(f) != "scene_rigid_stack_bad.json") check(std::string("passes thresholds ") + f, yes(r.j, "passed"));
    }
    {
        GymSceneDesc s = loadScene(good);
        check("scene metadata parsed", s.name == "heavy_stack" && s.type == "rigid2d" && s.steps == 120 && s.seed == 42 && s.gravity.y == -9.81);
        check("scene events and thresholds parsed", s.events.size() == 2 && s.thresholds.size() == 2);
        check("scene round trip is lossless", sceneToJson(parseScene(canonicalize(sceneToJson(s)))).dump(false) == sceneToJson(s).dump(false));
        Json wrapped = Json::makeObject();
        wrapped.set("scene_spec", readJsonFile(good));
        check("scene_spec wrapper accepted", parseScene(wrapped).name == "heavy_stack");
    }
    {
        auto e = errorsOf(R"({"name":"x","type":"rigid2d","dt":-1,"steps":2.5,"params":{"substeps":99,"nope":1},"foo":1,
            "events":[{"type":"impulse","step":500,"target":"ghost","impulse":[1,0]}],"thresholds":{"bogus":{"max":1}}})");
        check("schema error: dt range", hasErr(e, "scene.dt"));
        check("schema error: integer steps", hasErr(e, "scene.steps"));
        check("schema error: param range", hasErr(e, "scene.params.substeps"));
        check("schema error: unknown param", hasErr(e, "scene.params.nope: unknown field"));
        check("schema error: unknown top-level", hasErr(e, "scene.foo: unknown field"));
        check("schema error: event step", hasErr(e, "scene.events[0].step"));
        check("schema error: event target", hasErr(e, "unknown target 'ghost'"));
        check("schema error: unknown metric", hasErr(e, "scene.thresholds.bogus"));
        check("schema error: missing type", hasErr(errorsOf(R"({"name":"x"})"), "scene.type: missing"));
        check("schema error: wrong section", hasErr(errorsOf(R"({"name":"x","type":"cloth","fluid":{}})"), "scene.fluid"));
        check("schema error: bad preset", hasErr(errorsOf(R"({"name":"x","type":"cloth","cloth":{"preset":"zzz"}})"), "scene.cloth.preset"));
        writeTextFile(tmp("badscene.json"), R"({"name":"x","type":"nope"})");
        Res v = cli("validate --scene " + tmp("badscene.json"));
        check("validate CLI rejects invalid scene", v.code == 1 && !yes(v.j, "valid") && v.j.find("errors"));
        writeTextFile(tmp("broken.json"), "{");
        check("validate CLI rejects malformed JSON", cli("validate --scene " + tmp("broken.json")).code == 1);
        check("run --strict fails on violated thresholds", cli("run --strict --scene " + bad).code == 2);
    }
    {
        std::string base = R"({"name":"b","type":"rigid2d","steps":40,"rigid":{"preset":"none"},
          "bodies":[{"id":"crate","shape":"box","position":[0,0.5],"size":[1,1]},{"id":"ball","shape":"circle","position":[3,0.5],"radius":0.5}])";
        GymSceneDesc s0 = parseScene(Json::parse(base + "}"));
        std::string h0 = hex64(runScene(s0).frames.back().hash);
        const char* evs[] = {
            R"({"type":"impulse","step":5,"target":"crate","impulse":[2,0]})",
            R"({"type":"drag","step":5,"duration":10,"target":"crate","to":[1,0.5]})",
            R"({"type":"wind","step":5,"duration":10,"acceleration":[5,0]})",
            R"({"type":"drop","step":5,"target":"ball","position":[3,3]})"};
        for (auto* e : evs) {
            GymSceneDesc s = parseScene(Json::parse(base + ",\"events\":[" + e + "]}"));
            check("event changes state: " + s.events[0].type, hex64(runScene(s).frames.back().hash) != h0);
        }
        GymSceneDesc s1 = s0;
        s1.seed = 99;
        check("seed changes initial state", runScene(s1).frames.front().hash != runScene(s0).frames.front().hash);
    }
    // legacy compatibility
    check("legacy run --scene <name> still works", cli("run --scene rigid_stack_2d --out-dir " + tmp("legacy")).code == 0);
    check("legacy --list still works", cli("--list").code == 0);
    check("legacy scene names are not routed to v2", !isV2Command({"run", "--scene", "rigid_stack_2d"}) && !isV2Command({"run", "--scene", "no_such_scene"}) &&
          isV2Command({"run", "--scene", "a/b.json"}) && !isV2Command({"guard", "--theme", "t.json"}));

    // ---------------- 2. replay
    {
        writeTextFile(tmp("inputs.json"), R"([{"type":"impulse","step":80,"target":"preset2","impulse":[-0.1,0]}])");
        Res rec = cli("record --scene " + good + " --tape " + tmp("tape.json") + " --inputs " + tmp("inputs.json"));
        check("record writes tape", rec.code == 0 && num(rec.j, "input_steps") == 3);
        Json tape = readJsonFile(tmp("tape.json"));
        check("tape carries scene, seed, dt, steps, inputs, frames, metrics",
              tape.has("scene") && num(tape, "seed") == 42 && tape.has("dt") && num(tape, "steps") == 120 && tape.has("inputs") &&
              tape.find("frames")->items().size() == 121 && tape.has("metrics"));
        Res rp = cli("replay --tape " + tmp("tape.json") + " --verify");
        check("replay verifies identical hashes", rp.code == 0 && yes(rp.j, "match") && yes(rp.j, "bit_exact") &&
              str(rp.j, "recorded_final_hash") == str(rp.j, "replayed_final_hash"), str(rp.j, "replayed_final_hash"));
        Json t2 = tape;
        Json frames = *t2.find("frames");
        frames.items()[50].set("hash", Json::makeString("0000000000000000"));
        t2.set("frames", frames);
        put(tmp("tape_bad.json"), t2);
        Res rb = cli("replay --tape " + tmp("tape_bad.json") + " --verify");
        check("replay --verify fails on hash drift", rb.code == 2 && !yes(rb.j, "match") && num(*rb.j.find("frames"), "first_mismatch_step") == 50);
        check("replay without --verify only reports", cli("replay --tape " + tmp("tape_bad.json")).code == 0);
        check("replay tolerance accepts bounded drift", cli("replay --tape " + tmp("tape_bad.json") + " --verify --tolerance 0.001").code == 0);
        Json t3 = tape;
        Json in = *t3.find("inputs");
        Json evs = *in.items()[0].find("events");
        evs.items()[0].set("impulse", Json::parse("[1.5,0,0]"));
        in.items()[0].set("events", evs);
        t3.set("inputs", in);
        check("altered input stream drifts", !replayTape(t3).match);
        Json t4 = tape;
        t4.set("seed", Json::makeNumber(1));
        put(tmp("tape_seed.json"), t4);
        check("inconsistent tape seed rejected", cli("replay --tape " + tmp("tape_seed.json")).code == 1);
        for (const char* f : {"scene_cloth.json", "scene_softbody.json", "scene_fluid.json", "scene_legacy_gym.json"}) {
            RunOptions o; o.interval = 10;
            ReplayResult rr = replayTape(canonicalize(recordTape(loadScene(ex(f)), o)));
            check(std::string("replay matches ") + f, rr.match && rr.exact);
        }
    }

    // ---------------- 3. tuning
    {
        Res t = cli("tune --scene " + bad + " --search-space " + ex("search_space_rigid.json") + " --budget 24 --out " + tmp("best.json") +
                    " --trace " + tmp("trace.jsonl"));
        Json best = readJsonFile(tmp("best.json"));
        const Json& b0 = *best.find("before");
        const Json& b1 = *best.find("after");
        double s0 = num(*b0.find("metrics"), "score"), s1 = num(*b1.find("metrics"), "score");
        check("tune succeeds", t.code == 0 && yes(b1, "feasible"), str(t.j, "error"));
        check("tune improves score", s1 > s0 + 0.5, std::to_string(s0) + " -> " + std::to_string(s1));
        check("tune reduces penetration", num(*best.find("metric_delta"), "max_penetration_m") < 0);
        check("tune respects constraints", num(*b1.find("metrics"), "max_penetration_m") <= 0.1);
        std::istringstream ss(slurp(tmp("trace.jsonl")));
        std::string line; int n = 0; bool explore = false, refine = false, infeasible = false;
        while (std::getline(ss, line)) {
            Json l = Json::parse(line);
            ++n;
            explore |= str(l, "stage") == "explore";
            refine |= str(l, "stage") == "refine";
            infeasible |= !yes(l, "feasible");
        }
        check("trace has one line per trial within budget", n == int(num(best, "trials")) && n <= 24 && n > 10, std::to_string(n));
        check("trace covers explore and refine stages", explore && refine);
        check("trace records constraint violations", infeasible);
        GymSceneDesc bs = parseScene(*best.find("best_scene"));
        check("best scene is runnable and passes", runScene(bs).passed);
        Json sp = readJsonFile(ex("search_space_rigid.json"));
        GymSceneDesc s = loadScene(bad);
        s.steps = 40;
        s.events.clear();
        TuneResult a = tuneScene(s, sp, 8), b = tuneScene(s, sp, 8);
        check("tune is deterministic", a.report.find("best_params")->dump(false) == b.report.find("best_params")->dump(false) && a.after == b.after);
        Json none = Json::parse(R"({"params":{"substeps":{"min":1,"max":2}},"constraints":{"max_step_time_ms":0}})");
        check("impossible step-time budget yields no feasible trial", !tuneScene(s, none, 3).feasible);
        Json choice = Json::parse(R"({"params":{"solver":{"values":["tgs","xpbd","avbd"]}}})");
        check("choice parameters tunable", tuneScene(s, choice, 4).feasible);
        put(tmp("badspace.json"), Json::parse(R"({"params":{"warp":{"min":0,"max":1}}})"));
        check("unknown search parameter rejected", cli("tune --scene " + bad + " --search-space " + tmp("badspace.json") + " --budget 3 --out " + tmp("x.json")).code == 1);
    }

    // ---------------- 4. baseline / diff
    {
        Res bs = cli("baseline save --scene " + good + " --out " + tmp("base.json"));
        check("baseline save", bs.code == 0 && str(readJsonFile(tmp("base.json")), "kind") == "mphys.gym.baseline/v1");
        cli("run --scene " + good + " --out " + tmp("cand.json"));
        Res d = cli("diff --baseline " + tmp("base.json") + " --candidate " + tmp("cand.json") + " --out " + tmp("diff.json") + " --md " + tmp("diff.md"));
        check("identical candidate is UNCHANGED", d.code == 0 && str(d.j, "verdict") == "UNCHANGED" && yes(*d.j.find("frames"), "identical"));
        check("diff writes JSON and Markdown", slurp(tmp("diff.md")).find("| score |") != std::string::npos && readJsonFile(tmp("diff.json")).has("metrics"));
        cli("run --scene " + bad + " --out " + tmp("cand_bad.json"));
        Res d2 = cli("diff --baseline " + tmp("base.json") + " --candidate " + tmp("cand_bad.json"));
        check("bad candidate REGRESSED", str(d2.j, "verdict") == "REGRESSED" && statusOf(d2.j, "score") == "REGRESSED");
        check("frame drift reported", num(*d2.j.find("frames"), "mismatched") > 0 && num(*d2.j.find("frames"), "max_drift") > 0);
        check("diff --strict exits non-zero on regression", cli("diff --strict --baseline " + tmp("base.json") + " --candidate " + tmp("cand_bad.json")).code == 2);
        Res d3 = cli("diff --baseline " + tmp("cand_bad.json") + " --candidate " + tmp("best.json"));
        check("tuned candidate IMPROVED", statusOf(d3.j, "score") == "IMPROVED");
        Json c = readJsonFile(tmp("cand.json"));
        Json m = *c.find("metrics");
        double sc = num(m, "score");
        m.set("score", Json::makeNumber(sc * 0.965));
        c.set("metrics", m);
        Json dw = diffRuns(readJsonFile(tmp("base.json")), c);
        check("small regression is WARN", statusOf(dw, "score") == "WARN");
        for (auto& r : dw.find("metrics")->items())
            if (str(r, "metric") == "score")
                check("absolute and relative deltas", std::abs(num(r, "abs_delta") + sc * 0.035) < 1e-6 && std::abs(num(r, "rel_delta") + 0.035) < 1e-6);
        m.set("jitter", Json::makeNull());
        c.set("metrics", m);
        check("non-finite metric is REGRESSED", statusOf(diffRuns(readJsonFile(tmp("base.json")), c), "jitter") == "REGRESSED");
        check("diff rejects non-run input", cli("diff --baseline " + tmp("base.json") + " --candidate " + good).code == 1);
    }

    // ---------------- 5. gate
    {
        const std::string th = ex("gate_thresholds.json");
        cli("record --scene " + good + " --tape " + tmp("gtape.json"));
        Res g = cli("gate --baseline " + tmp("base.json") + " --scene " + good + " --tape " + tmp("gtape.json") + " --thresholds " + th + " --out " + tmp("gate.json"));
        check("gate PASS on unchanged scene", g.code == 0 && str(g.j, "status") == "PASS" && checkOf(g.j, "replay_determinism") == "PASS", str(g.j, "error"));
        check("gate writes JSON and Markdown reports", str(readJsonFile(tmp("gate.json")), "status") == "PASS" && slurp(tmp("gate.md")).find("gate: PASS") != std::string::npos);
        Res f = cli("gate --baseline " + tmp("base.json") + " --scene " + bad + " --thresholds " + th + " --out " + tmp("gate_bad.json"));
        check("gate FAIL on bad parameters", f.code == 2 && str(f.j, "status") == "FAIL" && checkOf(f.j, "metric_regression") == "FAIL");
        check("gate FAIL Markdown", slurp(tmp("gate_bad.md")).find("gate: FAIL") != std::string::npos);
        Res dflt = cli("gate --baseline " + tmp("base.json") + " --scene " + bad);
        check("default gate thresholds catch regression", dflt.code == 2);
        Res dr = cli("gate --baseline " + tmp("base.json") + " --scene " + good + " --tape " + tmp("tape_bad.json"));
        check("gate FAIL on replay drift", dr.code == 2 && checkOf(dr.j, "replay_determinism") == "FAIL");
        put(tmp("tight.json"), Json::parse(R"({"metrics":{"step_time_ms":{"max":0}}})"));
        check("gate FAIL on CPU step budget", cli("gate --baseline " + tmp("base.json") + " --scene " + good + " --thresholds " + tmp("tight.json")).code == 2);
        put(tmp("badth.json"), Json::parse(R"({"metrics":{"score":{"tolerence":1}}})"));
        check("gate rejects unknown threshold field", cli("gate --baseline " + tmp("base.json") + " --scene " + good + " --thresholds " + tmp("badth.json")).code == 1);
        check("gate rejects mismatched scene type", cli("gate --baseline " + tmp("base.json") + " --scene " + ex("scene_cloth.json")).code == 1);
        check("guard --baseline routes to gate", cli("guard --baseline " + tmp("base.json") + " --scene " + good).code == 0);
        Res ex1 = cli("gate --baseline " + ex("baseline_rigid_stack.json") + " --scene " + good + " --thresholds " + th);
        check("checked-in example baseline passes gate", ex1.code == 0, ex1.code ? slurp(tmp("stdout.txt")).substr(0, 400) : "");
        GymSceneDesc blow = loadScene(good);
        blow.events.clear();
        blow.strParams["solver"] = "xpbd";
        blow.numParams["substeps"] = 2; blow.numParams["iterations"] = 2;
        blow.layout["count"] = 8; blow.layout["top_mass_ratio"] = 50;
        GateResult gb = runGate(readJsonFile(tmp("base.json")), blow, nullptr, Json());
        check("gate FAIL on energy blowup", !gb.passed && checkOf(gb.report, "stable") == "FAIL");
        GymSceneDesc nanS = loadScene(good);
        nanS.events[0].vector.x = std::nan("");
        GateResult gn = runGate(readJsonFile(tmp("base.json")), nanS, nullptr, Json());
        check("gate FAIL on NaN state", !gn.passed && checkOf(gn.report, "finite") == "FAIL");
    }
    check("help for v2 commands", cli("gate --help").code == 0 && cli("--help").out.find("physics_gym tune") != std::string::npos);
    check("missing flag is a usage error", cli("tune --scene " + good).code == 1);

    std::system(("rm -rf '" + gTmp + "'").c_str());
    std::cout << "physics_gym_v2: " << gPass << "/" << gTotal << " passed\n";
    return gPass == gTotal ? 0 : 1;
}
