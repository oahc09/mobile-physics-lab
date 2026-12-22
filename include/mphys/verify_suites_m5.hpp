#pragma once
#include "mphys/test_framework.hpp"
#include "mphys/aerodynamics.hpp"
#include "mphys/grass_field.hpp"
#include <cmath>
#include <sstream>
#include <iomanip>

namespace mphys {

inline void runAeroGrassSuite(TestSuite& suite) {
    // 1. Glider horizontal launch: L/D > 4 and dramatically slower descent than ballistic free-fall
    {
        GliderAeroConfig cfg;
        cfg.windVel = {0.0, 0.0, 0.0};
        cfg.thermalStrength = 0.0;
        GliderAeroSim glider(cfg);
        glider.reset({0.0, 12.0, 0.0}, {13.5, 0.0, 0.0}, Quat::identity());

        double sumLD = 0.0;
        int ldSamples = 0;
        bool finiteOk = true;
        const double dt = 1.0 / 60.0;
        for (int f = 0; f < 90; ++f) { // 1.5 s flight
            glider.step(dt);
            if (!std::isfinite(glider.position().y) || !std::isfinite(glider.velocity().x)) finiteOk = false;
            if (f >= 15) {
                sumLD += glider.glideRatio();
                ldSamples++;
            }
        }
        const double avgLD = (ldSamples > 0) ? (sumLD / ldSamples) : 0.0;
        const double ballisticY = 12.0 - 0.5 * 9.81 * 1.5 * 1.5; // ~0.96 m
        const double gliderY = glider.position().y;
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "avg L/D=" << avgLD << ", gliderY=" << gliderY << "m vs ballisticY=" << ballisticY << "m";
        suite.check("GliderAero: horizontal launch L/D > 4 & sustained lift",
                    finiteOk && avgLD > 4.0 && gliderY > ballisticY + 6.0, oss.str());
    }

    // 2. Glider pitch perturbation stability (tailplane restoring torque)
    {
        GliderAeroSim glider;
        const Quat noseUp = Quat::fromAxisAngle({0.0, 0.0, 1.0}, 12.0 * 3.14159265358979323846 / 180.0);
        glider.reset({0.0, 14.0, 0.0}, {13.0, 0.0, 0.0}, noseUp);
        const double initPitch = glider.pitchAngleRad();
        bool finiteOk = true;
        for (int f = 0; f < 120; ++f) {
            glider.step(1.0 / 60.0);
            if (!std::isfinite(glider.pitchAngleRad())) finiteOk = false;
        }
        const double finalPitch = glider.pitchAngleRad();
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << "initPitch=" << initPitch << " rad -> finalPitch=" << finalPitch << " rad";
        suite.check("GliderAero: tailplane restores +12deg pitch perturbation without divergence",
                    finiteOk && std::abs(finalPitch) < std::abs(initPitch) && std::abs(finalPitch) < 0.35, oss.str());
    }

    // 3. Glider thermal updraft climb gain
    {
        GliderAeroConfig baseCfg;
        baseCfg.thermalStrength = 0.0;
        GliderAeroSim gBase(baseCfg);
        gBase.reset({0.0, 8.0, 0.0}, {12.5, 0.0, 0.0}, Quat::identity());

        GliderAeroConfig thermCfg;
        thermCfg.thermalCenter = {10.0, 0.0, 0.0};
        thermCfg.thermalRadius = 8.0;
        thermCfg.thermalStrength = 4.5;
        GliderAeroSim gTherm(thermCfg);
        gTherm.reset({0.0, 8.0, 0.0}, {12.5, 0.0, 0.0}, Quat::identity());

        for (int f = 0; f < 90; ++f) {
            gBase.step(1.0 / 60.0);
            gTherm.step(1.0 / 60.0);
        }
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "baseY=" << gBase.position().y << "m vs thermalY=" << gTherm.position().y << "m";
        suite.check("GliderAero: thermal updraft lifts glider above zero-thermal baseline",
                    gTherm.position().y > gBase.position().y + 1.5, oss.str());
    }

    // 4. GrassField moving collider wake & spring-damped rebound
    {
        GrassFieldConfig gcfg;
        gcfg.windStrength = 0.0; // isolate collider wake & rebound
        GrassFieldSim grass(gcfg);
        const double dt = 1.0 / 60.0;
        // Sweep collider from x=-1.5 to x=0.0 over 30 frames
        for (int f = 0; f < 30; ++f) {
            const double cx = -1.5 + 1.5 * (static_cast<double>(f) / 29.0);
            grass.step(dt, {{cx, 0.0, 3.0, 0.0, 0.90, 68.0}});
        }
        const double insideWake = grass.meanBendInDisk(0.0, 0.0, 0.85);
        const double outsideWake = grass.meanBendOutsideDisk(0.0, 0.0, 1.80);

        // Remove collider and let grass rebound over 120 frames (2 s)
        for (int f = 0; f < 120; ++f) {
            grass.step(dt, {});
        }
        const double afterRebound = grass.maxBend();
        const double energyEnd = grass.totalSpringEnergy();
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "wakeIn=" << insideWake << " vs out=" << outsideWake
            << ", afterReboundMax=" << afterRebound << ", E=" << energyEnd;
        suite.check("GrassField: moving collider creates clear wake & rebounds cleanly",
                    insideWake > 0.35 && insideWake > 20.0 * outsideWake && outsideWake < 0.02 && afterRebound < 0.05 && std::isfinite(energyEnd),
                    oss.str());
    }

    // 5. GrassField travelling wind gust wave stability
    {
        GrassFieldConfig gcfg;
        gcfg.windStrength = 5.5;
        GrassFieldSim grass(gcfg);
        for (int f = 0; f < 90; ++f) grass.step(1.0 / 60.0, {});
        const double maxB = grass.maxBend();
        const double bLeft = grass.bladeBendMag(2, 12);
        const double bRight = grass.bladeBendMag(20, 12);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "maxBend=" << maxB << " rad, left=" << bLeft << ", right=" << bRight;
        suite.check("GrassField: travelling wind gust produces bounded spatial wave",
                    maxB > 0.08 && maxB <= gcfg.maxBendRad + 1e-6 && std::isfinite(maxB) && std::abs(bLeft - bRight) > 1e-3,
                    oss.str());
    }
}

} // namespace mphys
