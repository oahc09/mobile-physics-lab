#include "mphys/verify_suites_m8.hpp"
#include <iostream>
int main() {
    mphys::TestSuite suite("sdf_scene");
    mphys::runCurveSdfSuite(suite);
    std::cout << "sdf_scene: " << suite.passedCount() << " / " << suite.totalCount() << " PASSED\n";
    return suite.passedCount() == suite.totalCount() ? 0 : 1;
}
