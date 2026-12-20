#include "mphys/verify_suites_m3.hpp"
#include <iostream>

int main() {
    mphys::TestSuite suite("fluids_mpm");
    mphys::runFluidsMPMSuite(suite);
    std::cout << "Summary: " << suite.passedCount() << " / " << suite.totalCount() << " passed\n";
    return suite.allPassed() ? 0 : 1;
}
