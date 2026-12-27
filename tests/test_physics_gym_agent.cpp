// Agent surface tests: physics_gym doctor / inspect / run / report / guard.
#include "mphys_ext/gym/json_lite.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <vector>

#ifndef MPHYS_GYM_BIN
#define MPHYS_GYM_BIN "./physics_gym"
#endif
#ifndef MPHYS_REPO_DIR
#define MPHYS_REPO_DIR "."
#endif

namespace {
int gPass = 0, gTotal = 0;
void check(const char* name, bool ok, const std::string& detail = "") {
    ++gTotal;
    if (ok) ++gPass;
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << name;
    if (!detail.empty()) std::cout << " | " << detail;
    std::cout << "\n";
}

std::string gTmp = "/tmp/mphys_gym_agent_test";

std::string readFile(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
bool writeFile(const std::string& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary);
    f << s;
    return static_cast<bool>(f);
}
bool exists(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0;
}
std::string q(const std::string& s) { return "'" + s + "'"; }

struct CmdResult {
    int code = -1;
    std::string out;
};

CmdResult run(const std::string& args) {
    const std::string outPath = gTmp + "/cmd_stdout.txt";
    const std::string cmd = q(MPHYS_GYM_BIN) + " " + args + " > " + q(outPath) + " 2>&1";
    const int rc = std::system(cmd.c_str());
    CmdResult r;
    r.code = (rc == -1) ? -1 : (WIFEXITED(rc) ? WEXITSTATUS(rc) : -1);
    r.out = readFile(outPath);
    return r;
}

bool parseJson(const std::string& text, mphys_gym::Json& out) {
    try {
        out = mphys_gym::Json::parse(text);
        return true;
    } catch (...) {
        return false;
    }
}

std::string repo(const std::string& rel) { return std::string(MPHYS_REPO_DIR) + "/" + rel; }

double numOf(const mphys_gym::Json& o, const char* k, double def = -999) {
    const auto* v = o.find(k);
    if (!v) return def;
    if (v->isNumber()) return v->asNumber();
    if (v->isBool()) return v->asBool() ? 1 : 0;
    return def;
}
std::string strOf(const mphys_gym::Json& o, const char* k) {
    const auto* v = o.find(k);
    return (v && v->isString()) ? v->asString() : std::string();
}
bool boolOf(const mphys_gym::Json& o, const char* k) {
    const auto* v = o.find(k);
    return v && v->isBool() && v->asBool();
}

int countOccurrences(const std::string& hay, const std::string& needle) {
    int n = 0;
    for (size_t p = hay.find(needle); p != std::string::npos; p = hay.find(needle, p + needle.size())) ++n;
    return n;
}

std::string decisionOf(const mphys_gym::Json& history, const std::string& candidateSuffix) {
    if (!history.isArray()) return "";
    for (const auto& e : history.items()) {
        const std::string c = strOf(e, "candidate");
        if (c.size() >= candidateSuffix.size() && c.compare(c.size() - candidateSuffix.size(), candidateSuffix.size(), candidateSuffix) == 0)
            return strOf(e, "decision");
    }
    return "";
}

std::string stripArtifacts(std::string s) {
    const size_t p = s.find("\"artifacts\"");
    if (p != std::string::npos) s = s.substr(0, p);
    return s;
}
}  // namespace

int main() {
    std::system(("rm -rf " + q(gTmp) + " && mkdir -p " + q(gTmp)).c_str());
    const std::string lock = repo("samples/themes/lockscreen_badges.json");

    // ---------------- legacy CLI still works ----------------
    {
        auto r = run("--list --compact");
        check("legacy: --list still works", r.code == 0 && r.out.find("\"cloth_scarf\"") != std::string::npos);
        auto r2 = run("--config " + q(repo("samples/physics_gym/configs/single_glider.json")) + " --compact");
        check("legacy: --config single_glider still passes", r2.code == 0 && r2.out.find("\"passed\":true") != std::string::npos);
    }

    // ---------------- doctor ----------------
    {
        auto r = run("doctor --json --repo " + q(MPHYS_REPO_DIR) + " --out-dir " + q(gTmp + "/doctor_out"));
        mphys_gym::Json j;
        const bool ok = parseJson(r.out, j);
        check("doctor: --json emits status/checks/missing and exits 0", ok && r.code == 0 && strOf(j, "status") == "ok" &&
              j.find("checks") && j.find("checks")->isArray() && j.find("missing") && j.find("missing")->items().empty(),
              "exit " + std::to_string(r.code));
        auto bad = run("doctor --json --themes-dir " + q(gTmp + "/no_such_themes"));
        mphys_gym::Json jb;
        const bool okb = parseJson(bad.out, jb);
        bool listed = false;
        if (okb && jb.find("missing")) for (const auto& m : jb.find("missing")->items()) if (m.isString() && m.asString() == "sample_themes") listed = true;
        check("doctor: missing sample themes fails loudly (non-zero, listed in missing[])", okb && bad.code != 0 &&
              strOf(jb, "status") == "fail" && listed, "exit " + std::to_string(bad.code));
        auto badRepo = run("doctor --json --repo " + q(gTmp + "/missing_repo"));
        check("doctor: invalid --repo fails loudly", badRepo.code != 0, "exit " + std::to_string(badRepo.code));
        writeFile(gTmp + "/not_a_dir", "x");
        auto badOut = run("doctor --json --repo " + q(MPHYS_REPO_DIR) + " --out-dir " + q(gTmp + "/not_a_dir/sub"));
        check("doctor: unwritable --out-dir fails loudly", badOut.code != 0, "exit " + std::to_string(badOut.code));
    }

    // ---------------- inspect ----------------
    {
        for (const char* t : {"lockscreen_badges", "liquid_bubbles", "spring_cards"}) {
            const std::string out = gTmp + "/inspect_" + t + ".json";
            auto r = run("inspect --theme " + q(repo(std::string("samples/themes/") + t + ".json")) + " --out " + q(out));
            mphys_gym::Json j;
            const bool ok = parseJson(readFile(out), j);
            const bool shape = ok && j.find("world") && j.find("world")->find("bounds") && j.find("bodies") &&
                               j.find("avoidance") && j.find("sleep") && j.find("sensor") && j.find("springs") &&
                               j.find("fallback_tier") && j.find("audit");
            const bool bodiesHaveAabb = shape && !j.find("bodies")->items().empty() && j.find("bodies")->items()[0].find("aabb");
            check((std::string("inspect: valid theme ") + t + " exports bounds/bodies/AABB/sleep/sensor/audit").c_str(),
                  r.code == 0 && shape && bodiesHaveAabb && boolOf(*j.find("audit"), "ok"), "exit " + std::to_string(r.code));
        }
        auto rs = run("inspect --scene theme_rigid2d");
        mphys_gym::Json js;
        check("inspect: built-in scene exports parameter schema", rs.code == 0 && parseJson(rs.out, js) && js.find("parameters") &&
              js.find("metrics"), "exit " + std::to_string(rs.code));
        auto rsc = run("inspect --scene glider_aero --config " + q(repo("samples/physics_gym/configs/single_glider.json")));
        check("inspect: built-in scene with --config", rsc.code == 0, "exit " + std::to_string(rsc.code));

        const std::string badTheme = gTmp + "/bad_theme.json";
        writeFile(badTheme, "{\"schemaVersion\": 1, \"world\": {\"width\": -3}, \"bodies\": [{\"id\": \"x\", \"shape\": \"triangle\", \"radius\": -1}]}");
        auto rb = run("inspect --theme " + q(badTheme));
        mphys_gym::Json jb;
        const bool okb = parseJson(rb.out, jb);
        const bool hasDiag = okb && jb.find("audit") && jb.find("audit")->find("schema_diagnostics") &&
                             !jb.find("audit")->find("schema_diagnostics")->items().empty();
        check("inspect: invalid theme JSON exits non-zero with schema diagnostics", rb.code != 0 && hasDiag, "exit " + std::to_string(rb.code));

        const std::string warnTheme = gTmp + "/warn_theme.json";
        writeFile(warnTheme, "{\"schemaVersion\":1,\"name\":\"warn\",\"world\":{\"width\":3.6,\"height\":6.4},"
                             "\"bodies\":[{\"id\":\"a\",\"shape\":\"circle\",\"position\":[1.0,1.0],\"radius\":0.3},"
                             "{\"id\":\"b\",\"shape\":\"circle\",\"position\":[1.2,1.0],\"radius\":0.3},"
                             "{\"id\":\"c\",\"shape\":\"circle\",\"position\":[3.2,2.0],\"radius\":0.3}]}");
        auto rw = run("inspect --theme " + q(warnTheme));
        check("inspect: audit flags overlapping initial bodies as warnings",
              rw.code == 0 && rw.out.find("initial_overlap") != std::string::npos,
              rw.out.substr(0, 200));
        const std::string oobInspect = gTmp + "/oob_inspect.json";
        writeFile(oobInspect, R"({"schemaVersion":1,"bodies":[{"id":"c","shape":"circle","position":[3.6,2.0],"radius":0.3}]})");
        auto rob = run("inspect --theme " + q(oobInspect));
        check("inspect: out-of-bounds initial body is reported in diagnostics", rob.out.find("out of bounds") != std::string::npos || rob.out.find("out_of_bounds") != std::string::npos,
              "exit " + std::to_string(rob.code));
        auto rm = run("inspect --theme " + q(gTmp + "/does_not_exist.json"));
        check("inspect: unreadable theme exits non-zero", rm.code != 0);
    }

    // ---------------- run ----------------
    const std::string runA = gTmp + "/run_lock_a", runB = gTmp + "/run_lock_b";
    {
        auto r = run("run --theme " + q(lock) + " --out-dir " + q(runA));
        const bool files = exists(runA + "/metrics.json") && exists(runA + "/contact_sheet.png") && exists(runA + "/trajectory.csv");
        mphys_gym::Json m;
        const bool ok = parseJson(readFile(runA + "/metrics.json"), m);
        const auto* mm = ok ? m.find("metrics") : nullptr;
        const bool keys = mm && mm->find("max_penetration_m") && mm->find("time_to_sleep_s") && mm->find("wake_frames") &&
                          mm->find("out_of_bounds") && mm->find("avoidance_overlaps") && mm->find("deterministic") && mm->find("stable");
        const double frames = ok && m.find("artifacts") ? numOf(*m.find("artifacts"), "contact_sheet_frames") : -1;
        const std::string png = readFile(runA + "/contact_sheet.png");
        const bool isPng = png.size() > 8 && static_cast<unsigned char>(png[0]) == 0x89 && png[1] == 'P';
        check("run: theme lockscreen_badges writes metrics.json + contact_sheet.png + trajectory.csv", r.code == 0 && files && ok && keys && isPng,
              "exit " + std::to_string(r.code));
        check("run: default contact sheet has 5 frames", frames == 5, "frames " + std::to_string(frames));
        check("run: theme rollout deterministic and finite", mm && numOf(*mm, "deterministic") == 1 && numOf(*mm, "finite") == 1);

        auto r2 = run("run --theme " + q(lock) + " --out-dir " + q(runB));
        check("run: two identical theme runs produce identical metrics and trajectories",
              r2.code == r.code && stripArtifacts(readFile(runA + "/metrics.json")) == stripArtifacts(readFile(runB + "/metrics.json")) &&
              readFile(runA + "/trajectory.csv") == readFile(runB + "/trajectory.csv") &&
              readFile(runA + "/contact_sheet.png") == readFile(runB + "/contact_sheet.png"));

        auto rs = run("run --theme " + q(lock) + " --out-dir " + q(gTmp + "/run_lock_strict") + " --strict");
        check("run: --strict returns non-zero when acceptance metrics fail", rs.code != 0, "exit " + std::to_string(rs.code));

        const std::string oob = gTmp + "/oob_theme.json";
        writeFile(oob, "{\"schemaVersion\":1,\"name\":\"oob\",\"world\":{\"width\":3.6,\"height\":6.4},"
                       "\"bodies\":[{\"id\":\"escape\",\"shape\":\"circle\",\"position\":[9.0,3.0],\"radius\":0.2},"
                       "{\"id\":\"ok\",\"shape\":\"circle\",\"position\":[1.0,3.0],\"radius\":0.2}]}");
        auto ro = run("run --theme " + q(oob) + " --out-dir " + q(gTmp + "/run_oob"));
        check("run: out-of-bounds theme exits non-zero", ro.code != 0, "exit " + std::to_string(ro.code));

        auto ri = run("run --theme " + q(gTmp + "/bad_theme.json") + " --out-dir " + q(gTmp + "/run_bad"));
        check("run: invalid theme exits non-zero", ri.code != 0, "exit " + std::to_string(ri.code));

        auto rg = run("run --scene rigid_stack_2d --out-dir " + q(gTmp + "/run_stack2d"));
        mphys_gym::Json mg;
        const bool okg = parseJson(readFile(gTmp + "/run_stack2d/metrics.json"), mg);
        const double fg = okg && mg.find("artifacts") ? numOf(*mg.find("artifacts"), "contact_sheet_frames") : -1;
        check("run: built-in scene writes unified artifacts with 5-frame sheet", rg.code == 0 && okg && fg == 5 &&
              exists(gTmp + "/run_stack2d/contact_sheet.png") && exists(gTmp + "/run_stack2d/trajectory.csv"),
              "exit " + std::to_string(rg.code) + " frames " + std::to_string(fg));
        auto rc = run("run --config " + q(lock) + " --out-dir " + q(gTmp + "/run_cfg_theme"));
        check("run: --config accepts theme_schema documents too", rc.code == 0 && exists(gTmp + "/run_cfg_theme/metrics.json"));
    }

    // ---------------- candidates ----------------
    const std::string candDir = gTmp + "/cands";
    std::system(("mkdir -p " + q(candDir)).c_str());
    {
        std::string base = readFile(lock);
        auto replaceOnce = [](std::string s, const std::string& a, const std::string& b) {
            const size_t p = s.find(a);
            if (p != std::string::npos) s.replace(p, a.size(), b);
            return s;
        };
        const std::string c1 = replaceOnce(base, "\"restitution\": 0.12", "\"restitution\": 0.0");
        const std::string c2 = replaceOnce(base, "\"shakeImpulse\": 0.35", "\"shakeImpulse\": 0.15");
        check("guard fixture: candidate variants differ from baseline", c1 != base && c2 != base);
        writeFile(candDir + "/01_regress_restitution0.json", c1);
        writeFile(candDir + "/02_good_shake_low.json", c2);
        writeFile(candDir + "/03_never_reached.json", base);
    }

    // ---------------- report ----------------
    const std::string good = gTmp + "/run_good";
    {
        auto rg = run("run --theme " + q(candDir + "/02_good_shake_low.json") + " --out-dir " + q(good));
        const std::string html = gTmp + "/report_improved.html";
        auto rr = run("report --before " + q(runA) + " --after " + q(good) + " --out " + q(html));
        const std::string h = readFile(html);
        check("report: baseline -> tuned theme yields PASS_IMPROVED", rg.code == 0 && rr.code == 0 &&
              rr.out.find("\"verdict\": \"PASS_IMPROVED\"") != std::string::npos && h.find("id=\"verdict\">PASS_IMPROVED") != std::string::npos,
              rr.out.substr(0, 160));
        const bool table = h.find("<table id=\"metrics\">") != std::string::npos && h.find("max_penetration_m") != std::string::npos;
        const bool embedded = countOccurrences(h, "data:image/png;base64,") >= 2;
        const bool external = h.find("src=\"http") != std::string::npos || h.find("href=\"http") != std::string::npos ||
                              h.find("<script") != std::string::npos || h.find("<link") != std::string::npos;
        check("report: self-contained HTML has metrics diff table and embedded base64 Before/After PNGs",
              table && embedded && !external && exists(gTmp + "/before_vs_after.png"));

        const std::string regress = gTmp + "/run_regress";
        run("run --theme " + q(candDir + "/01_regress_restitution0.json") + " --out-dir " + q(regress));
        const std::string html2 = gTmp + "/report_regressed.html";
        auto rr2 = run("report --before " + q(runA) + " --after " + q(regress) + " --out " + q(html2));
        check("report: worse candidate yields REGRESSED", rr2.code == 0 && readFile(html2).find("id=\"verdict\">REGRESSED") != std::string::npos);
        auto rr3 = run("report --before " + q(runA) + " --after " + q(runB) + " --out " + q(gTmp + "/report_same.html"));
        check("report: identical failing runs yield FAILED (not passing)", rr3.code == 0 && readFile(gTmp + "/report_same.html").find("id=\"verdict\">FAILED") != std::string::npos);
        auto rr4 = run("report --before " + q(good) + " --after " + q(good) + " --out " + q(gTmp + "/report_pass_same.html"));
        check("report: identical passing runs yield PASS_UNCHANGED", rr4.code == 0 && readFile(gTmp + "/report_pass_same.html").find("id=\"verdict\">PASS_UNCHANGED") != std::string::npos);
        auto rr5 = run("report --before " + q(gTmp + "/missing") + " --after " + q(good) + " --out " + q(gTmp + "/x.html"));
        check("report: missing input exits non-zero", rr5.code != 0);
    }

    // ---------------- guard ----------------
    {
        const std::string gd = gTmp + "/guard";
        auto r = run("guard --theme " + q(lock) + " --candidates " + q(candDir) + " --out-dir " + q(gd));
        mphys_gym::Json s;
        const bool ok = parseJson(readFile(gd + "/guard_summary.json"), s);
        mphys_gym::Json hist;
        const bool okh = parseJson(readFile(gd + "/history.json"), hist);
        check("guard: regressing candidate is rolled back to previous best", okh &&
              decisionOf(hist, "01_regress_restitution0.json") == "rejected_regression_rollback",
              okh ? decisionOf(hist, "01_regress_restitution0.json") : "no history");
        check("guard: passing candidate accepted and stops early (03 never evaluated)", ok && r.code == 0 &&
              boolOf(s, "final_passed") && strOf(s, "stop_reason") == "early_stop_all_metrics_passed" &&
              numOf(s, "iterations_used") == 2 && decisionOf(hist, "03_never_reached.json").empty() &&
              strOf(s, "final_label") == "02_good_shake_low.json", "exit " + std::to_string(r.code));
        check("guard: writes history.json, runs.jsonl, final/best_config.json and Before-vs-After report.html",
              exists(gd + "/history.json") && exists(gd + "/runs.jsonl") && exists(gd + "/final/best_config.json") &&
              exists(gd + "/report.html") && readFile(gd + "/report.html").find("PASS_IMPROVED") != std::string::npos &&
              readFile(gd + "/final/best_config.json") == readFile(candDir + "/02_good_shake_low.json"));
        check("guard: audit runs before any tuning", okh && !hist.items().empty() && strOf(hist.items()[0], "stage") == "audit");

        const std::string gd2 = gTmp + "/guard_cap";
        auto r2 = run("guard --theme " + q(lock) + " --candidates " + q(candDir) + " --out-dir " + q(gd2) + " --max-iters 1");
        mphys_gym::Json s2;
        const bool ok2 = parseJson(readFile(gd2 + "/guard_summary.json"), s2);
        check("guard: hard max-iteration cap stops after --max-iters 1 and keeps baseline best", ok2 && r2.code == 2 &&
              numOf(s2, "iterations_used") == 1 && strOf(s2, "stop_reason") == "max_iterations_reached" &&
              strOf(s2, "final_label") == "baseline", "exit " + std::to_string(r2.code));

        const std::string gd3 = gTmp + "/guard_pass";
        auto r3 = run("guard --theme " + q(candDir + "/02_good_shake_low.json") + " --candidates " + q(candDir) + " --out-dir " + q(gd3));
        mphys_gym::Json s3;
        parseJson(readFile(gd3 + "/guard_summary.json"), s3);
        check("guard: passing baseline stops immediately without evaluating candidates", r3.code == 0 &&
              numOf(s3, "iterations_used") == 0 && strOf(s3, "stop_reason") == "early_stop_baseline_passed");

        const std::string gd4 = gTmp + "/guard_audit";
        auto r4 = run("guard --theme " + q(gTmp + "/bad_theme.json") + " --candidates " + q(candDir) + " --out-dir " + q(gd4));
        check("guard: audit-first blocks tuning when baseline fails schema validation", r4.code == 3 && !exists(gd4 + "/iter_00_baseline"),
              "exit " + std::to_string(r4.code));
    }


    // ---------------- review regressions: guard acceptance + sleep-time report ----------------
    {
        // Failing baseline with fewer cumulative (transient) avoidance touches than a passing candidate.
        std::string base = readFile(lock);
        auto replaceOnce = [](std::string s, const std::string& a, const std::string& b) {
            const size_t p = s.find(a);
            if (p != std::string::npos) s.replace(p, a.size(), b);
            return s;
        };
        const std::string failBase = replaceOnce(base, "\"restitution\": 0.12", "\"restitution\": 0.3");
        const std::string passCand = replaceOnce(base, "\"shakeImpulse\": 0.35", "\"shakeImpulse\": 0.15");
        const std::string fb = gTmp + "/guard_overlap_base.json";
        const std::string cd = gTmp + "/guard_overlap_cands";
        std::system(("mkdir -p " + q(cd)).c_str());
        writeFile(fb, failBase);
        writeFile(cd + "/01_pass_more_transient_overlaps.json", passCand);
        run("run --theme " + q(fb) + " --out-dir " + q(gTmp + "/overlap_base"));
        run("run --theme " + q(cd + "/01_pass_more_transient_overlaps.json") + " --out-dir " + q(gTmp + "/overlap_cand"));
        mphys_gym::Json mb, mc;
        const bool okm = parseJson(readFile(gTmp + "/overlap_base/metrics.json"), mb) &&
                         parseJson(readFile(gTmp + "/overlap_cand/metrics.json"), mc);
        const double cumB = okm && mb.find("metrics") ? numOf(*mb.find("metrics"), "avoidance_overlaps") : -1;
        const double cumC = okm && mc.find("metrics") ? numOf(*mc.find("metrics"), "avoidance_overlaps") : -1;
        const double finC = okm && mc.find("metrics") ? numOf(*mc.find("metrics"), "avoidance_overlaps_final") : -1;
        check("guard fixture: failing baseline has fewer cumulative avoidance overlaps than passing candidate",
              okm && !boolOf(mb, "passed") && boolOf(mc, "passed") && cumC > cumB && finC == 0,
              "base cum " + std::to_string(cumB) + " cand cum " + std::to_string(cumC) + " cand final " + std::to_string(finC));

        const std::string gd = gTmp + "/guard_overlap";
        auto r = run("guard --theme " + q(fb) + " --candidates " + q(cd) + " --out-dir " + q(gd));
        mphys_gym::Json s, hist;
        const bool ok = parseJson(readFile(gd + "/guard_summary.json"), s);
        const bool okh = parseJson(readFile(gd + "/history.json"), hist);
        const std::string dec = okh ? decisionOf(hist, "01_pass_more_transient_overlaps.json") : "";
        check("guard: passing candidate is accepted even if cumulative avoidance overlaps increased",
              ok && r.code == 0 && boolOf(s, "final_passed") && dec == "accepted_new_best",
              "exit " + std::to_string(r.code) + " decision " + dec);
    }
    {
        auto metrics = [](double tts, bool passed) {
            std::ostringstream o;
            o << "{\"tool\":\"physics_gym\",\"passed\":" << (passed ? "true" : "false")
              << ",\"score\":" << (passed ? 0.8 : 0.4)
              << ",\"metrics\":{\"time_to_sleep_s\":" << tts << ",\"max_penetration_m\":0.01}}";
            return o.str();
        };
        const std::string db = gTmp + "/sleep_before";
        const std::string da = gTmp + "/sleep_after";
        std::system(("mkdir -p " + q(db) + " " + q(da)).c_str());
        writeFile(db + "/metrics.json", metrics(-1, false));
        writeFile(da + "/metrics.json", metrics(0.5, true));
        const std::string html = gTmp + "/report_sleep.html";
        auto rr = run("report --before " + q(db) + " --after " + q(da) + " --out " + q(html));
        const std::string h = readFile(html);
        const bool rowImproved = h.find("<tr class=\"improved\"><td>time_to_sleep_s</td>") != std::string::npos;
        const bool counted = rr.out.find("\"improved_metrics\": 3") != std::string::npos &&
                             rr.out.find("\"regressed_metrics\": 0") != std::string::npos;
        check("report: time_to_sleep_s -1 -> 0.5 counts as improved, not regressed",
              rr.code == 0 && rowImproved && counted, "rowImproved=" + std::to_string(rowImproved));

        writeFile(db + "/metrics.json", metrics(0.5, true));
        writeFile(da + "/metrics.json", metrics(-1, false));
        auto rr2 = run("report --before " + q(db) + " --after " + q(da) + " --out " + q(gTmp + "/report_sleep_rev.html"));
        const std::string h2 = readFile(gTmp + "/report_sleep_rev.html");
        const bool rowRegressed = h2.find("<tr class=\"regressed\"><td>time_to_sleep_s</td>") != std::string::npos;
        check("report: time_to_sleep_s 0.5 -> -1 counts as regressed",
              rr2.code == 0 && rowRegressed, "rowRegressed=" + std::to_string(rowRegressed));
    }

    std::cout << "test_physics_gym_agent: " << gPass << "/" << gTotal << " passed\n";
    std::system(("rm -rf " + q(gTmp)).c_str());
    return gPass == gTotal ? 0 : 1;
}
