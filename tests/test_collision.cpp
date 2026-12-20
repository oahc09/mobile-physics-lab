#include "mphys/verify_suites.hpp"
int main() {
    mphys::TestSuite s("collision");
    mphys::runCollisionSuite(s);
    return s.allPassed() ? 0 : 1;
}
