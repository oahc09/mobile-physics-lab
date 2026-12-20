#include "mphys/verify_suites.hpp"
int main() {
    mphys::TestSuite s("cloth");
    mphys::runClothSuite(s);
    return s.allPassed() ? 0 : 1;
}
