#include "mphys/verify_suites_m5.hpp"
#include <iostream>

int main() {
    mphys::TestSuite suite("aero_grass");
    mphys::runAeroGrassSuite(suite);
    std::cout << "aero_grass: " << suite.passedCount() << " / " << suite.totalCount() << " PASSED\n";
    return (suite.passedCount() == suite.totalCount()) ? 0 : 1;
}
