#include "mphys_ext/gym/physics_gym.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace {
int gPass = 0, gTotal = 0;
void check(const char* name, bool ok, const std::string& detail = "") {
    ++gTotal;
    if (ok) ++gPass;
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << name;
    if (!detail.empty()) std::cout << " | " << detail;
    std::cout << "\n";
}
std::string readFile(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
const mphys_gym::Json* metric(const mphys_gym::Json& report, const char* name) {
    const auto* m = report.find("metrics");
    return m ? m->find(name) : nullptr;
}
} // namespace

int main() {
    using namespace mphys_gym;
    std::cout << "== test_physics_gym ==\n";

    // 1. JSON parse / serialize round trip + boundaries
    {
        const std::string src = R"({"a":[1,-2.5,1e3,true,false,null,"x\ny\u4e2d\ud83d\ude00"],"o":{},"e":[]})";
        bool ok = true;
        std::string detail;
        try {
            Json j = Json::parse(src);
            ok = j.isObject() && j.find("a")->items().size() == 7 &&
                 j.find("a")->items()[2].asNumber() == 1000.0 &&
                 j.find("a")->items()[6].asString() == std::string("x\ny\xe4\xb8\xad\xf0\x9f\x98\x80") &&
                 j.find("o")->isObject() && j.find("e")->isArray();
            Json again = Json::parse(j.dump(true));
            ok = ok && again.dump(false) == j.dump(false);
            Json compact = Json::parse(j.dump(false));
            ok = ok && compact.dump(false) == j.dump(false);
        } catch (const std::exception& e) { ok = false; detail = e.what(); }
        check("json_lite: parse/serialize round trip (unicode, escapes, exponents)", ok, detail);
    }
    {
        const char* bad[] = {"", "{", "[1,]", "{\"a\":1,}", "tru", "{\"a\":1} x", "\"unterminated", "01", "1.", "[1 2]", "{\"a\":1,\"a\":2}", "\"\\q\""};
        int rejected = 0;
        for (const char* b : bad) {
            try { (void)Json::parse(b); } catch (const JsonError&) { ++rejected; }
        }
        check("json_lite: rejects malformed JSON inputs", rejected == 12, "rejected " + std::to_string(rejected) + "/12");
    }

    // 2. --list registry
    {
        Json l = listScenesJson();
        bool ok = l.find("scenes") && l.find("scenes")->items().size() == 6;
        if (ok) {
            for (const auto& s : l.find("scenes")->items()) {
                ok = ok && s.find("id") && s.find("parameters") && !s.find("parameters")->items().empty() &&
                     s.find("metrics") && !s.find("metrics")->items().empty();
            }
        }
        check("gym: --list exposes 6 scenes with parameter schemas and metrics", ok);
    }

    // 3. All 6 scenes roll out with defaults and are deterministic
    {
        const char* scenes[] = {"glider_aero", "grass_field", "vehicle_suspension", "nested_fracture", "cloth_3d", "rigid_stack_2d"};
        int ran = 0, passedDefaults = 0, deterministic = 0;
        std::string detail;
        for (const char* s : scenes) {
            const std::string cfg = std::string("{\"scene\":\"") + s + "\"}";
            auto a = evaluateText(cfg);
            auto b = evaluateText(cfg);
            if (a.exitCode == 0 || a.exitCode == 2) ++ran;
            if (a.exitCode == 0) ++passedDefaults;
            bool same = true;
            const auto* ma = a.report.find("metrics");
            const auto* mb = b.report.find("metrics");
            if (ma && mb) {
                for (const auto& kv : ma->members()) {
                    if (kv.first == "wall_ms") continue;
                    const auto* o = mb->find(kv.first);
                    if (!o || o->dump(false) != kv.second.dump(false)) same = false;
                }
            } else same = false;
            if (same) ++deterministic;
            detail += std::string(s) + "=" + (a.exitCode == 0 ? "pass" : (a.exitCode == 2 ? "fail" : "err")) + " ";
        }
        check("gym: all 6 scenes roll out headless", ran == 6, detail);
        check("gym: default configs of all 6 scenes pass", passedDefaults == 6, detail);
        check("gym: rollouts are deterministic (metrics identical across runs)", deterministic == 6);
    }

    // 4. Batch sweep: vehicle 480Hz passes vs 60Hz fails -> exit code 2
    {
        const std::string path = std::string(MPHYS_GYM_CONFIG_DIR) + "/sweep_vehicle_substeps.json";
        const std::string txt = readFile(path);
        auto r = evaluateText(txt);
        bool ok = !txt.empty() && r.report.find("results") && r.report.find("results")->items().size() == 2;
        std::string detail;
        if (ok) {
            const auto& res = r.report.find("results")->items();
            const bool p0 = res[0].find("passed")->asBool();
            const bool p1 = res[1].find("passed")->asBool();
            ok = p0 && !p1 && r.exitCode == 2;
            detail = "480Hz passed=" + std::string(p0 ? "true" : "false") + ", 60Hz passed=" + std::string(p1 ? "true" : "false") +
                     ", exit=" + std::to_string(r.exitCode) +
                     ", maxY 480=" + std::to_string(metric(res[0], "max_chassis_y_m")->asNumber()) +
                     " vs 60=" + std::to_string(metric(res[1], "max_chassis_y_m")->asNumber());
        }
        check("gym: batch sweep vehicle substeps=8 passed vs substeps=1 failed (exit 2)", ok, detail);

        const std::string single = readFile(std::string(MPHYS_GYM_CONFIG_DIR) + "/single_glider.json");
        auto g = evaluateText(single);
        check("gym: example single_glider.json runs and passes", !single.empty() && g.exitCode == 0 && g.report.find("passed")->asBool());
    }

    // 5. Invalid input handling -> exit 1 + JSON error
    {
        auto bad1 = evaluateText("{bad json");
        auto bad2 = evaluateText("{\"scene\":\"does_not_exist\"}");
        auto bad3 = evaluateText("{\"scene\":\"cloth_3d\",\"params\":{\"unknown\":1}}");
        auto bad4 = evaluateText("[{\"scene\":\"glider_aero\"},{\"scene\":\"nope\"}]");
        auto bad5 = evaluateText("42");
        auto bad6 = evaluateText("{\"scene\":\"vehicle_suspension\",\"params\":{\"substeps\":0}}");
        auto bad7 = evaluateText("{\"scene\":\"rigid_stack_2d\",\"params\":{\"solver\":\"magic\"}}");
        int n = 0;
        for (auto* r : {&bad1, &bad2, &bad3, &bad4, &bad5, &bad6, &bad7}) {
            if (r->exitCode == 1 && r->report.find("error") && r->report.find("ok") && !r->report.find("ok")->asBool()) ++n;
        }
        check("gym: invalid JSON / unknown scene / bad params -> exit 1 with JSON error", n == 7, std::to_string(n) + "/7");
    }

    std::cout << "test_physics_gym: " << gPass << " / " << gTotal << " PASSED\n";
    return (gPass == gTotal) ? 0 : 1;
}
