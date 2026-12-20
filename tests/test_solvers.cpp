#include "mphys/verify_suites.hpp"
int main() {
    mphys::TestSuite s("solvers");
    mphys::runSolversSuite(s);
    return s.allPassed() ? 0 : 1;
}
