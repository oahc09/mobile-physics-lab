#include "mphys/verify_suites.hpp"
#include "mphys/verify_suites_ext.hpp"
#include "mphys/verify_suites_m1.hpp"
#include "mphys/verify_suites_m2.hpp"
#include "mphys/verify_suites_m3.hpp"
#include "mphys/verify_suites_m4.hpp"
#include "mphys/verify_suites_m5.hpp"
#include "mphys/verify_suites_m6.hpp"
#include "mphys/verify_suites_m7.hpp"
#include "mphys/verify_suites_m8.hpp"
#include "mphys/verify_suites_m9.hpp"
#include <iostream>

int main() {
    std::cout << "====================================================================\n";
    std::cout << "  Mobile Physics Simulation Theory Verification Suite (C++17)\n";
    std::cout << "====================================================================\n";

    mphys::TestSuite s1("integrators");
    mphys::TestSuite s2("collision");
    mphys::TestSuite s3("solvers");
    mphys::TestSuite s4("cloth");
    mphys::TestSuite s5("simd_neon");
    mphys::TestSuite s6("physics_3d");
    mphys::TestSuite s7("broadphase_scheduling");
    mphys::TestSuite s8("softbody_cosserat");
    mphys::TestSuite s9("fluids_mpm");
    mphys::TestSuite s10("showreel_physics");
    mphys::TestSuite s11("aero_grass");
    mphys::TestSuite s12("vehicle_fracture");
    mphys::TestSuite s13("timestep_budget");

    mphys::runIntegratorsSuite(s1);
    mphys::runCollisionSuite(s2);
    mphys::runSolversSuite(s3);
    mphys::runClothSuite(s4);
    mphys::runNeonSuite(s5);
    mphys::run3DSuite(s6);
    mphys::runBroadphaseSchedulingSuite(s7);
    mphys::runSoftBodyCosseratSuite(s8);
    mphys::runFluidsMPMSuite(s9);
    mphys::runShowreelPhysicsSuite(s10);
    mphys::runAeroGrassSuite(s11);
    mphys::runVehicleFractureSuite(s12);
    mphys::runTimestepBudgetSuite(s13);
    mphys::TestSuite s14("curve_sdf_p1");
    mphys::runCurveSdfSuite(s14);
    mphys::TestSuite s15("ocean_buoyancy_p2");
    mphys::runOceanSuite(s15);

    int passed = s1.passedCount() + s2.passedCount() + s3.passedCount() +
                 s4.passedCount() + s5.passedCount() + s6.passedCount() +
                 s7.passedCount() + s8.passedCount() + s9.passedCount() + s10.passedCount() + s11.passedCount() + s12.passedCount() + s13.passedCount() + s14.passedCount() + s15.passedCount();
    int total  = s1.totalCount()  + s2.totalCount()  + s3.totalCount()  +
                 s4.totalCount()  + s5.totalCount()  + s6.totalCount()  +
                 s7.totalCount()  + s8.totalCount()  + s9.totalCount()  + s10.totalCount()  + s11.totalCount()  + s12.totalCount()  + s13.totalCount() + s14.totalCount() + s15.totalCount();

    std::cout << "\n====================================================================\n";
    std::cout << "  GRAND SUMMARY: " << passed << " / " << total << " PASSED "
              << (passed == total ? "[ALL PASS]" : "[HAS FAILURES]") << "\n";
    std::cout << "    - integrators           : " << s1.passedCount() << " / " << s1.totalCount() << "\n";
    std::cout << "    - collision             : " << s2.passedCount() << " / " << s2.totalCount() << "\n";
    std::cout << "    - solvers               : " << s3.passedCount() << " / " << s3.totalCount() << "\n";
    std::cout << "    - cloth                 : " << s4.passedCount() << " / " << s4.totalCount() << "\n";
    std::cout << "    - simd_neon             : " << s5.passedCount() << " / " << s5.totalCount() << "\n";
    std::cout << "    - physics_3d            : " << s6.passedCount() << " / " << s6.totalCount() << "\n";
    std::cout << "    - broadphase_scheduling : " << s7.passedCount() << " / " << s7.totalCount() << "\n";
    std::cout << "    - softbody_cosserat     : " << s8.passedCount() << " / " << s8.totalCount() << "\n";
    std::cout << "    - fluids_mpm            : " << s9.passedCount() << " / " << s9.totalCount() << "\n";
    std::cout << "    - showreel_physics      : " << s10.passedCount() << " / " << s10.totalCount() << "\n";
    std::cout << "    - aero_grass            : " << s11.passedCount() << " / " << s11.totalCount() << "\n";
    std::cout << "    - vehicle_fracture      : " << s12.passedCount() << " / " << s12.totalCount() << "\n";
    std::cout << "    - timestep_budget       : " << s13.passedCount() << " / " << s13.totalCount() << "\n";
    std::cout << "    - curve_sdf_p1          : " << s14.passedCount() << " / " << s14.totalCount() << "\n";
    std::cout << "    - ocean_buoyancy_p2     : " << s15.passedCount() << " / " << s15.totalCount() << "\n";
    std::cout << "====================================================================\n";

    return (passed == total) ? 0 : 1;
}
