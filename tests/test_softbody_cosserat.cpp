#include "mphys/verify_suites_m2.hpp"
#include <iostream>

int main() {
    mphys::TestSuite suite("softbody_cosserat");
    mphys::runSoftBodyCosseratSuite(suite);
    std::cout << "Summary: " << suite.passedCount() << " / " << suite.totalCount() << " passed\n";
    return suite.allPassed() ? 0 : 1;
}
