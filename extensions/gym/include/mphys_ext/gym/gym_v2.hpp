#pragma once
// Physics Gym v2: declarative scenes, deterministic replay, auto-tuning,
// baseline comparison and an anti-regression gate. Zero third-party deps.
#include "mphys_ext/gym/json_lite.hpp"

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace mphys_gym {
namespace v2 {

// Input / schema error carrying every problem found.
class GymV2Error : public std::runtime_error {
public:
    explicit GymV2Error(std::vector<std::string> errs);
    explicit GymV2Error(const std::string& err) : GymV2Error(std::vector<std::string>{err}) {}
    const std::vector<std::string>& errors() const { return errs_; }
private:
    std::vector<std::string> errs_;
};

struct V3 { double x = 0, y = 0, z = 0; };

struct ParamDef {
    std::string name;
    std::string type;  // "float" | "int" | "choice"
    double def = 0, lo = 0, hi = 0;
    std::vector<std::string> choices;  // choices[0] is the default
    std::string description;
};

struct GymBodyDesc {
    std::string id;
    std::string shape = "box";  // box | circle
    V3 position, velocity;
    double width = 1.0, height = 1.0, radius = 0.5;
    double density = 1.0;
    double angle = 0.0;
    bool isStatic = false;
};

struct GymEvent {
    std::string type;  // impulse | drag | wind | drop
    int step = 0;
    int duration = 1;
    std::string target;  // entity id, index text, or "all"
    V3 vector;           // impulse (m/s), wind (m/s^2), drop velocity (m/s)
    V3 position;         // drag goal / drop position
    double stiffness = 0.2;
    double radius = 0.0; // > 0: affect entities within radius of the target
};

struct MetricBound {
    bool hasMin = false, hasMax = false;
    double min = 0, max = 0;
};

// Declarative scene description (scene_spec).
struct GymSceneDesc {
    std::string name;
    std::string type;  // rigid2d | cloth | softbody | fluid | gym
    std::string description;
    double dt = 1.0 / 60.0;
    int steps = 120;
    uint64_t seed = 1;
    V3 gravity{0, -9.81, 0};
    std::map<std::string, double> numParams;
    std::map<std::string, std::string> strParams;
    std::string preset;
    std::map<std::string, double> layout;  // preset-specific layout fields
    std::string gymScene;
    std::vector<GymBodyDesc> bodies;
    std::vector<GymEvent> events;
    std::map<std::string, MetricBound> thresholds;

    double param(const std::string& k) const;
    int iparam(const std::string& k) const { return static_cast<int>(param(k)); }
    std::string sparam(const std::string& k) const;
    double lay(const std::string& k) const;
};

std::vector<std::string> sceneTypes();
std::vector<ParamDef> paramDefs(const std::string& type, const std::string& gymScene = "");
std::vector<std::string> metricNames(const std::string& type, const std::string& gymScene = "");

// Parse + validate. Throws GymV2Error listing every schema problem.
// The result is canonicalized so a dump/parse round trip is lossless.
GymSceneDesc parseScene(const Json& doc);
Json sceneToJson(const GymSceneDesc& s);
GymSceneDesc loadScene(const std::string& path);

std::vector<GymEvent> parseEvents(const Json& arr, const GymSceneDesc& s, const std::string& path,
                                  std::vector<std::string>& errs);
Json eventToJson(const GymEvent& e);

struct FrameHash {
    int step = 0;
    uint64_t hash = 0;   // FNV-1a over quantized state
    uint64_t exact = 0;  // FNV-1a over raw IEEE bits
    std::vector<double> summary;  // centroid xyz, specific kinetic energy, ...
};

struct RunResult {
    GymSceneDesc scene;
    std::map<std::string, double> metrics;
    std::vector<FrameHash> frames;
    int interval = 1;
    double quantum = 1e-5;
    std::vector<std::string> violations;
    bool finite = true;
    bool passed = false;
    int entities = 0;
};

struct RunOptions {
    int interval = 0;  // 0 = auto
    double quantum = 1e-5;
    bool recordFrames = true;
};

RunResult runScene(const GymSceneDesc& s, const RunOptions& o = RunOptions{});
Json runToJson(const RunResult& r, const std::string& command = "run");
Json metricsToJson(const std::map<std::string, double>& m);
std::string hex64(uint64_t v);
bool isTimingMetric(const std::string& name);
// +1 higher is better, -1 lower is better, 0 informational
int metricDirection(const std::string& name);

// ---- replay
Json recordTape(const GymSceneDesc& s, const RunOptions& o = RunOptions{});
struct ReplayResult {
    RunResult run;
    bool match = false;
    bool exact = false;
    Json report;
};
ReplayResult replayTape(const Json& tape, double tolerance = 0.0);

// ---- tuning
struct TuneResult {
    Json report;
    std::string trace;  // JSONL
    bool feasible = false;
    double before = 0, after = 0;
};
TuneResult tuneScene(const GymSceneDesc& s, const Json& space, int budget);

// ---- baseline / diff / gate
Json saveBaseline(const GymSceneDesc& s, const RunOptions& o = RunOptions{});
Json diffRuns(const Json& baseline, const Json& candidate, const Json& thresholds = Json());
std::string diffToMarkdown(const Json& diff);

struct GateResult {
    Json report;
    std::string markdown;
    bool passed = false;
};
GateResult runGate(const Json& baseline, const GymSceneDesc& s, const Json* tape, const Json& thresholds);

// ---- io
Json readJsonFile(const std::string& path);
void writeTextFile(const std::string& path, const std::string& text);
Json canonicalize(const Json& j);

// ---- CLI
bool isV2Command(const std::vector<std::string>& args);
int runV2Command(const std::vector<std::string>& args);
std::string v2Usage();

}  // namespace v2
}  // namespace mphys_gym
