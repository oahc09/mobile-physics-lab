#pragma once
#include "mphys_ext/gym/json_lite.hpp"
#include <string>
#include <vector>

namespace mphys_gym {

struct ParamSpec {
    std::string name;
    std::string type;        // "number" | "integer" | "string"
    std::string defaultVal;  // textual default (numbers as text)
    std::string description;
    std::vector<std::string> choices; // for string enums
};

struct MetricSpec {
    std::string name;
    std::string description;
};

struct SceneSpec {
    std::string id;
    std::string description;
    std::vector<ParamSpec> params;
    std::vector<MetricSpec> metrics;
};

const std::vector<SceneSpec>& sceneRegistry();

// --list payload
Json listScenesJson();

// Evaluate a single config object {"scene": ..., "params": {...}}.
// Throws std::runtime_error with a human readable message on invalid config.
Json evaluateConfig(const Json& config);
// Same as evaluateConfig, also returning the per-frame CSV trajectory in memory (no files written).
Json evaluateConfigWithTrajectory(const Json& config, std::string& header, std::vector<std::string>& rows);

struct GymRunResult {
    Json report;        // structured JSON report
    int exitCode = 0;   // 0 = all passed, 2 = some passed==false, 1 = invalid input
};

// Optional output directories for contact sheets (--render) and per-frame CSV (--csv).
struct RunOutputs {
    std::string renderDir;
    std::string csvDir;
};

// Evaluate a parsed document (single object or array of objects).
GymRunResult evaluateDocument(const Json& doc);
GymRunResult evaluateDocument(const Json& doc, const RunOutputs& outs);
// Parse + evaluate JSON text.
GymRunResult evaluateText(const std::string& text);
GymRunResult evaluateText(const std::string& text, const RunOutputs& outs);
// Standard JSON error object {"ok":false,"error":...,"exit_code":1}
Json errorJson(const std::string& message);

} // namespace mphys_gym
