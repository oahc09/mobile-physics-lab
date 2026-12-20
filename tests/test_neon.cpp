#include "mphys/verify_suites_ext.hpp"
int main() {
    mphys::TestSuite s("simd_neon");
    mphys::runNeonSuite(s);
    return s.allPassed() ? 0 : 1;
}
