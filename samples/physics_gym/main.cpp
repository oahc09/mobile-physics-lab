#include "mphys_ext/gym/physics_gym.hpp"
#include "mphys_ext/gym/gym_agent.hpp"
#include "mphys_ext/gym/gym_v2.hpp"

#include <vector>

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace {
void usage() {
    std::cout << "Usage: physics_gym --list\n"
              << "       physics_gym (--config <path.json> | --stdin) [--out <path.json>] [--compact]\n"
              << "                   [--render <dir>] [--csv <dir>]\n"
              << "  --render <dir>  write a fixed-camera multi-frame PNG contact sheet per config\n"
              << "  --csv <dir>     write a per-frame CSV trajectory (frame,time_s,...) per config\n"
              << "Agent subcommands: physics_gym doctor|inspect|run|report|guard --help\n"
              << "Scene / replay / tuning / gate subcommands:\n" << mphys_gym::v2::v2Usage()
              << "Exit codes: 0 = all passed, 2 = some passed==false, 1 = invalid JSON / unknown scene / usage error\n";
}

bool readFile(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

int emit(const mphys_gym::Json& j, bool compact, const std::string& outPath, int code) {
    const std::string text = j.dump(!compact) + "\n";
    if (!outPath.empty()) {
        std::ofstream f(outPath, std::ios::binary);
        if (!f) {
            std::cout << mphys_gym::errorJson("cannot open output file '" + outPath + "'").dump(!compact) << "\n";
            return 1;
        }
        f << text;
    }
    std::cout << text;
    return code;
}
} // namespace

int main(int argc, char** argv) {
    // Agent subcommands (doctor / inspect / run / report / guard). Legacy flag
    // invocations never start with a bare word, so they are unaffected.
    if (argc >= 2) {
        std::vector<std::string> args(argv + 1, argv + argc);
        if (mphys_gym::v2::isV2Command(args)) return mphys_gym::v2::runV2Command(args);
    }
    if (argc >= 2 && mphys_gym::agent::isAgentCommand(argv[1])) {
        std::vector<std::string> args;
        for (int i = 1; i < argc; ++i) args.push_back(argv[i]);
        return mphys_gym::agent::runAgentCommand(argv[0], args);
    }
    bool list = false, useStdin = false, compact = false;
    std::string configPath, outPath;
    mphys_gym::RunOutputs outs;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--list") list = true;
        else if (a == "--stdin") useStdin = true;
        else if (a == "--compact") compact = true;
        else if (a == "--config" && i + 1 < argc) configPath = argv[++i];
        else if (a == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (a == "--render" && i + 1 < argc) outs.renderDir = argv[++i];
        else if (a == "--csv" && i + 1 < argc) outs.csvDir = argv[++i];
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else {
            std::cout << mphys_gym::errorJson("unknown or incomplete argument '" + a + "'").dump(!compact) << "\n";
            return 1;
        }
    }
    if (list) {
        std::cout << mphys_gym::listScenesJson().dump(!compact) << "\n";
        return 0;
    }
    if (configPath.empty() && !useStdin) {
        std::cout << mphys_gym::errorJson("no input: use --list, --config <path.json> or --stdin").dump(!compact) << "\n";
        return 1;
    }
    std::string text;
    if (!configPath.empty()) {
        if (!readFile(configPath, text)) {
            std::cout << mphys_gym::errorJson("cannot open config file '" + configPath + "'").dump(!compact) << "\n";
            return 1;
        }
    } else {
        std::ostringstream ss;
        ss << std::cin.rdbuf();
        text = ss.str();
    }
    auto res = mphys_gym::evaluateText(text, outs);
    return emit(res.report, compact, outPath, res.exitCode);
}
