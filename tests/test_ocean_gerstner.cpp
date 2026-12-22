#include "mphys/verify_suites_m9.hpp"
#include <iostream>
int main() {
    mphys::TestSuite suite("ocean_gerstner");
    mphys::runOceanSuite(suite);
    std::cout << "ocean_gerstner: " << suite.passedCount() << " / " << suite.totalCount() << " PASSED\n";
    return suite.allPassed() ? 0 : 1;
}
