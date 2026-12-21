#include "mphys/verify_suites_m4.hpp"
#include <iostream>

int main() {
    mphys::TestSuite suite("showreel_physics");
    mphys::runShowreelPhysicsSuite(suite);
    std::cout << "Summary: " << suite.passedCount() << " / " << suite.totalCount() << " passed\n";
    return suite.allPassed() ? 0 : 1;
}
