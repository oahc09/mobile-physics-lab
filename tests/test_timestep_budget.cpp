#include "mphys/verify_suites_m7.hpp"
#include <iostream>

int main() {
    mphys::TestSuite suite("timestep_budget");
    mphys::runTimestepBudgetSuite(suite);
    std::cout << "timestep_budget: " << suite.passedCount() << " / " << suite.totalCount() << " PASSED\n";
    return (suite.passedCount() == suite.totalCount()) ? 0 : 1;
}
