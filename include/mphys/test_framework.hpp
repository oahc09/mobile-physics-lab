#pragma once

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace mphys {

struct TestRecord {
    std::string module;
    std::string name;
    bool passed;
    std::string detail;
};

class TestSuite {
public:
    explicit TestSuite(std::string moduleName) : module_(std::move(moduleName)) {}

    bool check(const std::string& name, bool condition, const std::string& detail = "") {
        records_.push_back({module_, name, condition, detail});
        std::cout << "  " << (condition ? "[PASS] " : "[FAIL] ") << name;
        if (!detail.empty()) std::cout << " | " << detail;
        std::cout << "\n";
        return condition;
    }

    int passedCount() const {
        int n = 0;
        for (const auto& r : records_) if (r.passed) ++n;
        return n;
    }

    int totalCount() const { return static_cast<int>(records_.size()); }
    bool allPassed() const { return passedCount() == totalCount(); }
    const std::vector<TestRecord>& records() const { return records_; }

private:
    std::string module_;
    std::vector<TestRecord> records_;
};

inline std::string fmtDouble(double v, int prec = 4) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

} // namespace mphys
