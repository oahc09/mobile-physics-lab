#include "mphys_ext/gym/physics_gym.hpp"
#include <algorithm>
#include <cstdio>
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
        bool ok = l.find("scenes") && l.find("scenes")->items().size() == 15;
        if (ok) {
            for (const auto& s : l.find("scenes")->items()) {
                ok = ok && s.find("id") && s.find("parameters") && !s.find("parameters")->items().empty() &&
                     s.find("metrics") && !s.find("metrics")->items().empty();
            }
        }
        check("gym: --list exposes 15 scenes with parameter schemas and metrics", ok);
    }

    // 3. All 6 scenes roll out with defaults and are deterministic
    {
        const char* scenes[] = {"glider_aero", "grass_field", "vehicle_suspension", "nested_fracture", "cloth_3d", "rigid_stack_2d",
                                "fluid_sph", "flip_3d", "mpm_2d", "softbody_tet", "cosserat_rod", "rigid_stack_3d",
                                "vrr_budget_cloth", "theme_rigid2d",
                                "ui_spring_interrupt", "cloth_scarf"};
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
        check("gym: all 15 scenes roll out headless", ran == 15, detail);
        check("gym: default configs of all 15 scenes pass", passedDefaults == 15, detail);
        check("gym: rollouts are deterministic (metrics identical across runs)", deterministic == 15);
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


    auto hasWarningContaining = [](const Json& rep, const std::string& needle) {
        const Json* w = rep.find("warnings");
        if (!w || !w->isArray()) return false;
        for (const auto& e : w->items()) if (e.isString() && e.asString().find(needle) != std::string::npos) return true;
        return false;
    };

    // 6. cloth_3d all-time minimum clearance catches mid-rollout penetration that recovers by the final frame
    {
        auto on = evaluateText("{\"scene\":\"cloth_3d\"}");
        auto off = evaluateText("{\"scene\":\"cloth_3d\",\"params\":{\"enable_capsule\":0,\"duration_s\":1.0}}");
        const double onMin = metric(on.report, "min_capsule_clearance_m")->asNumber();
        const double offMin = metric(off.report, "min_capsule_clearance_m")->asNumber();
        const double offFinal = metric(off.report, "final_capsule_clearance_m")->asNumber();
        bool ok = onMin >= -1e-4 && offMin < -0.02 && offFinal >= -1e-4 && !off.report.find("passed")->asBool() &&
                  hasWarningContaining(off.report, "mid-rollout") && metric(off.report, "worst_clearance_frame")->asNumber() > 0;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "on min=%.5f; off min=%.5f final=%.5f worst_frame=%.0f passed=%d", onMin, offMin, offFinal,
                      metric(off.report, "worst_clearance_frame")->asNumber(), off.report.find("passed")->asBool() ? 1 : 0);
        check("gym: cloth_3d all-time min clearance detects mid-rollout penetration recovered at final frame", ok, buf);
    }

    // 7. rigid_stack_2d / rigid_stack_3d temporal penetration + tail jitter metrics, low-score warning
    {
        auto s2 = evaluateText("{\"scene\":\"rigid_stack_2d\"}");
        auto s3 = evaluateText("{\"scene\":\"rigid_stack_3d\"}");
        auto x3 = evaluateText("{\"scene\":\"rigid_stack_3d\",\"params\":{\"solver\":\"xpbd\"}}");
        bool ok = true;
        std::string detail;
        for (auto* r : {&s2, &s3}) {
            ok = ok && metric(r->report, "max_frame_penetration_m") && metric(r->report, "tail_vel_variance") && metric(r->report, "tail_sign_flips");
            ok = ok && r->report.find("low_score_warning") && r->report.find("warnings");
        }
        const bool s2warn = s2.report.find("low_score_warning")->asBool();
        ok = ok && s2.report.find("passed")->asBool() && s2.report.find("score")->asNumber() < 0.5 && s2warn &&
             hasWarningContaining(s2.report, "low_score_warning") && hasWarningContaining(s2.report, "penetration");
        ok = ok && !x3.report.find("passed")->asBool() && metric(x3.report, "max_tilt_deg")->asNumber() > 20.0;
        auto pgs3 = evaluateText("{\"scene\":\"rigid_stack_3d\",\"params\":{\"solver\":\"pgs\"}}");
        ok = ok && pgs3.exitCode == 1;
        detail = "stack2d score=" + std::to_string(s2.report.find("score")->asNumber()) + " low_score_warning=" + (s2warn ? "true" : "false") +
                 " pen=" + std::to_string(metric(s2.report, "max_frame_penetration_m")->asNumber()) +
                 " flips=" + std::to_string(metric(s2.report, "tail_sign_flips")->asNumber()) +
                 "; stack3d avbd score=" + std::to_string(s3.report.find("score")->asNumber()) +
                 " xpbd max_tilt=" + std::to_string(metric(x3.report, "max_tilt_deg")->asNumber());
        check("gym: stack jitter metrics present; passed-but-low-score default rigid_stack_2d raises low_score_warning", ok, detail);
    }

    // 8. Every result carries low_score_warning / warnings, consistent with passed && score < 0.5
    {
        int consistent = 0, total = 0;
        for (const auto& spec : sceneRegistry()) {
            auto r = evaluateText("{\"scene\":\"" + spec.id + "\"}");
            ++total;
            const Json* lw = r.report.find("low_score_warning");
            const Json* ws = r.report.find("warnings");
            if (!lw || !ws || !ws->isArray()) continue;
            const bool expect = r.report.find("passed")->asBool() && r.report.find("score")->asNumber() < 0.5;
            if (lw->asBool() == expect && (!expect || hasWarningContaining(r.report, "low_score_warning"))) ++consistent;
        }
        check("gym: low_score_warning / warnings present and consistent on all 15 scenes", consistent == 15 && total == 15,
              std::to_string(consistent) + "/" + std::to_string(total));
    }

    // 9. --render contact sheets (valid PNG) and --csv trajectories for all 12 scenes
    {
        RunOutputs outs;
        outs.renderDir = "gym_test_render";
        outs.csvDir = "gym_test_csv";
        int pngOk = 0, csvOk = 0, total = 0;
        for (const auto& spec : sceneRegistry()) {
            ++total;
            const std::string cfg = "{\"scene\":\"" + spec.id + "\",\"frames\":[0,10,20]}";
            auto r = evaluateText(cfg, outs);
            const Json* arts = r.report.find("artifacts");
            if (!arts) continue;
            if (const Json* png = arts->find("contact_sheet")) {
                std::ifstream f(png->asString(), std::ios::binary);
                unsigned char hdr[25] = {0};
                f.read(reinterpret_cast<char*>(hdr), 25);
                const unsigned char sig[8] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
                bool good = f.gcount() == 25 && std::equal(hdr, hdr + 8, sig) && hdr[12] == 'I' && hdr[13] == 'H' && hdr[14] == 'D' && hdr[15] == 'R';
                const int w = (hdr[16] << 24) | (hdr[17] << 16) | (hdr[18] << 8) | hdr[19];
                const int h = (hdr[20] << 24) | (hdr[21] << 16) | (hdr[22] << 8) | hdr[23];
                if (good && w > 300 && h > 200 && hdr[24] == 8) ++pngOk;
            }
            if (const Json* csv = arts->find("csv")) {
                std::ifstream f(csv->asString());
                std::string first, line;
                int rows = 0;
                std::getline(f, first);
                while (std::getline(f, line)) if (!line.empty()) ++rows;
                if (first.rfind("frame,time_s", 0) == 0 && rows > 0) ++csvOk;
            }
        }
        check("gym: --render writes valid PNG contact sheets for all 15 scenes", pngOk == 15, std::to_string(pngOk) + "/" + std::to_string(total));
        check("gym: --csv writes per-frame trajectories (frame,time_s,...) for all 15 scenes", csvOk == 15, std::to_string(csvOk) + "/" + std::to_string(total));

        auto badFrames = evaluateText("{\"scene\":\"mpm_2d\",\"frames\":[-1]}");
        auto badFrames2 = evaluateText("{\"scene\":\"mpm_2d\",\"frames\":\"x\"}");
        check("gym: invalid 'frames' rejected with exit 1", badFrames.exitCode == 1 && badFrames2.exitCode == 1);

        // explicit frames honoured: frame 0 tile present
        RunOutputs r2;
        r2.renderDir = "gym_test_render";
        auto e = evaluateText(readFile(std::string(MPHYS_GYM_CONFIG_DIR) + "/render_stack3d_frames.json"), r2);
        const Json* arts = e.report.find("artifacts");
        check("gym: render_stack3d_frames.json sample renders and writes csv_out", arts && arts->find("contact_sheet") && arts->find("csv"));
        auto sw = evaluateText(readFile(std::string(MPHYS_GYM_CONFIG_DIR) + "/sweep_new_scenes.json"));
        check("gym: sweep_new_scenes.json sample evaluates 11 configs", sw.report.find("results") && sw.report.find("results")->items().size() == 11);
    }


    // 11. vrr_budget_cloth
    {
        auto off = evaluateText(R"json({"scene":"vrr_budget_cloth","params":{"profile":"40hz","interpolate":0}})json");
        auto on  = evaluateText(R"json({"scene":"vrr_budget_cloth","params":{"profile":"40hz","interpolate":1}})json");
        const double jOff = off.report.find("metrics")->find("interp_jitter_rms")->asNumber();
        const double jOn  = on.report.find("metrics")->find("interp_jitter_rms")->asNumber();
        check("gym: vrr_budget_cloth 40Hz interpolation jitter is far below no-interpolation",
              off.exitCode == 0 && on.exitCode == 0 && jOn < 0.30 * jOff,
              "noInterp=" + std::to_string(jOff) + " interp=" + std::to_string(jOn));

        RunOutputs ro;
        ro.renderDir = "gym_test_render";
        ro.csvDir = "gym_test_csv";
        auto dr = evaluateText(R"json({"scene":"vrr_budget_cloth","params":{"profile":"frame_drops","budget_ms":2.0}})json", ro);
        const Json* m = dr.report.find("metrics");
        const bool capped = m->find("max_steps_per_frame")->asNumber() <= 4 && m->find("dropped_time_s")->asNumber() > 0.0;
        const Json* arts = dr.report.find("artifacts");
        bool png = false, csv = false;
        if (arts && arts->find("contact_sheet")) {
            std::ifstream f(arts->find("contact_sheet")->asString(), std::ios::binary);
            char hdr[8] = {};
            f.read(hdr, 8);
            const unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
            png = f.gcount() == 8 && std::equal(hdr, hdr + 8, reinterpret_cast<const char*>(sig));
        }
        if (arts && arts->find("csv")) {
            std::ifstream f(arts->find("csv")->asString());
            std::string h; std::getline(f, h);
            csv = h == "frame,time_s,frame_dt_ms,steps,alpha,tier,jitter";
        }
        check("gym: vrr_budget_cloth frame_drops caps steps, drops time, and writes PNG + CSV",
              dr.exitCode == 0 && capped && png && csv);

        auto sw = evaluateText(readFile(std::string(MPHYS_GYM_CONFIG_DIR) + "/sweep_vrr_budget.json"));
        check("gym: sweep_vrr_budget.json sample evaluates 4 configs",
              sw.report.find("results") && sw.report.find("results")->items().size() == 4 && sw.exitCode == 0);
    }

    std::cout << "test_physics_gym: " << gPass << " / " << gTotal << " PASSED\n";
    return (gPass == gTotal) ? 0 : 1;
}
