#include "mphys/verify_suites_m6.hpp"
#include <iostream>

int main() {
    mphys::TestSuite suite("vehicle_fracture");
    mphys::runVehicleFractureSuite(suite);
    std::cout << "vehicle_fracture: " << suite.passedCount() << " / " << suite.totalCount() << " PASSED\n";
    return (suite.passedCount() == suite.totalCount()) ? 0 : 1;
}
