#pragma once

// Internal capture bridge: lets gym scenes implemented in separate .cpp files use the
// contact-sheet / CSV capture hooks that live in physics_gym.cpp. Not a public API.
#include "mphys_ext/gym/soft_raster.hpp"

#include <string>
#include <utility>
#include <vector>

namespace mphys_gym {
namespace gymcap {

struct CapPrim {
    int kind = 0;  // 0 line, 1 filled circle, 2 filled polygon, 3 circle outline
    std::vector<std::pair<double, double>> pts;
    RGB color{255, 255, 255};
    double radius = 2.0;
};

bool enabled();
bool wantSnap(int frame);
void bounds(double xmin, double xmax, double ymin, double ymax);
void csvHeader(const std::string& h);
void csvRow(const std::string& row);
void pushSnap(int frame, std::vector<CapPrim> prims, std::vector<std::string> lines);

CapPrim line(double x0, double y0, double x1, double y1, RGB c);
CapPrim circle(double x, double y, double rpx, RGB c, bool outline = false);

}  // namespace gymcap
}  // namespace mphys_gym
