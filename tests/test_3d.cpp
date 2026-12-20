#include "mphys/verify_suites_ext.hpp"
int main() {
    mphys::TestSuite s("physics_3d");
    mphys::run3DSuite(s);
    return s.allPassed() ? 0 : 1;
}
