#include "mphys/verify_suites.hpp"
int main() {
    mphys::TestSuite s("integrators");
    mphys::runIntegratorsSuite(s);
    return s.allPassed() ? 0 : 1;
}
