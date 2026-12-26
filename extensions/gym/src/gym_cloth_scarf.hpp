#pragma once
#include "mphys_ext/gym/json_lite.hpp"
#include "mphys_ext/gym/soft_raster.hpp"
#include <string>
#include <utility>
#include <vector>

namespace mphys_gym {

struct GymDrawPrim {
    int kind = 0; // 0 line, 1 filled circle, 2 filled polygon, 3 circle outline
    std::vector<std::pair<double, double>> pts;
    RGB color{255, 255, 255};
    double radius = 2.0;
};

struct GymDrawSnap {
    int frame = 0;
    std::vector<GymDrawPrim> prims;
    std::vector<std::string> lines;
};

// Snapshot sink implemented by physics_gym.cpp (contact sheet + CSV capture).
struct GymCaptureSink {
    virtual ~GymCaptureSink() = default;
    virtual bool wantsSnapshot(int frame) const = 0;
    virtual void setBounds(double xmin, double xmax, double ymin, double ymax) = 0;
    virtual void setCsvHeader(const std::string& header) = 0;
    virtual void addCsvRow(const std::string& row) = 0;
    virtual void addSnapshot(GymDrawSnap snap) = 0;
};

struct ClothScarfGymParams {
    double durationS = 8.0;
    double wind = 6.0;
    double friction = 0.8;
    bool horns = true;
    bool bar = true;
};

ClothScarfGymParams parseClothScarfParams(const Json* params);
Json runClothScarfGym(const ClothScarfGymParams& p, GymCaptureSink* sink, bool& passed);

} // namespace mphys_gym
