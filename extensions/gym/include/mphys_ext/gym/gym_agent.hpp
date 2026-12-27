#pragma once
// Agent-facing coarse-grained CLI surface for physics_gym:
//   doctor | inspect | run | report | guard
// Built on the gym extension + theme_schema extension; zero third-party deps.
#include <string>
#include <vector>

namespace mphys_gym {
namespace agent {

// Dispatches an agent subcommand. argv[0] is the subcommand name.
int runAgentCommand(const std::string& exePath, const std::vector<std::string>& args);

// True when name is one of the agent subcommands.
bool isAgentCommand(const std::string& name);

}  // namespace agent
}  // namespace mphys_gym
