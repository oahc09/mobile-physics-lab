#include "mphys/verify_suites_m1.hpp"
#include <iostream>

int main() {
    mphys::TestSuite suite("broadphase_scheduling");
    mphys::runBroadphaseSchedulingSuite(suite);
    std::cout << "Summary: " << suite.passedCount() << " / " << suite.totalCount() << " passed\n";
    return suite.allPassed() ? 0 : 1;
}
