#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace mphys {

constexpr double kPi = 3.14159265358979323846;

struct Vec2 {
    double x = 0.0;
    double y = 0.0;

    constexpr Vec2() = default;
    constexpr Vec2(double x_, double y_) : x(x_), y(y_) {}

    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator-() const { return {-x, -y}; }
    Vec2 operator*(double s) const { return {x * s, y * s}; }
    Vec2 operator/(double s) const { return {x / s, y / s}; }
    Vec2& operator+=(const Vec2& o) { x += o.x; y += o.y; return *this; }
    Vec2& operator-=(const Vec2& o) { x -= o.x; y -= o.y; return *this; }
    Vec2& operator*=(double s) { x *= s; y *= s; return *this; }

    double dot(const Vec2& o) const { return x * o.x + y * o.y; }
    double cross(const Vec2& o) const { return x * o.y - y * o.x; }
    double lenSq() const { return x * x + y * y; }
    double len() const { return std::sqrt(lenSq()); }

    Vec2 normalized() const {
        double l = len();
        return l > 1e-12 ? Vec2{x / l, y / l} : Vec2{0.0, 0.0};
    }
    Vec2 perp() const { return {-y, x}; }
};

inline Vec2 operator*(double s, const Vec2& v) { return {v.x * s, v.y * s}; }

inline Vec2 rotate2D(double angle, const Vec2& v) {
    double c = std::cos(angle);
    double s = std::sin(angle);
    return {c * v.x - s * v.y, s * v.x + c * v.y};
}

inline Vec2 crossSV(double s, const Vec2& v) {
    return {-s * v.y, s * v.x};
}

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    constexpr Vec3() = default;
    constexpr Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }

    double dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    double lenSq() const { return x * x + y * y + z * z; }
    double len() const { return std::sqrt(lenSq()); }
    Vec3 normalized() const {
        double l = len();
        return l > 1e-12 ? Vec3{x / l, y / l, z / l} : Vec3{0.0, 0.0, 0.0};
    }
};

inline Vec3 operator*(double s, const Vec3& v) { return {v.x * s, v.y * s, v.z * s}; }

inline double clampVal(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

// Solve 3x3 linear system A * x = b via Gaussian elimination with partial pivoting.
inline bool solve3x3(const double A_in[3][3], const double b_in[3], double x_out[3]) {
    double a[3][3];
    double b[3];
    for (int i = 0; i < 3; ++i) {
        b[i] = b_in[i];
        for (int j = 0; j < 3; ++j) a[i][j] = A_in[i][j];
    }
    for (int i = 0; i < 3; ++i) {
        int piv = i;
        double maxAbs = std::abs(a[i][i]);
        for (int k = i + 1; k < 3; ++k) {
            if (std::abs(a[k][i]) > maxAbs) {
                maxAbs = std::abs(a[k][i]);
                piv = k;
            }
        }
        if (maxAbs < 1e-20) {
            x_out[0] = x_out[1] = x_out[2] = 0.0;
            return false;
        }
        if (piv != i) {
            for (int j = 0; j < 3; ++j) std::swap(a[i][j], a[piv][j]);
            std::swap(b[i], b[piv]);
        }
        for (int k = i + 1; k < 3; ++k) {
            double f = a[k][i] / a[i][i];
            for (int j = i; j < 3; ++j) a[k][j] -= f * a[i][j];
            b[k] -= f * b[i];
        }
    }
    for (int i = 2; i >= 0; --i) {
        double sum = b[i];
        for (int j = i + 1; j < 3; ++j) sum -= a[i][j] * x_out[j];
        x_out[i] = sum / a[i][i];
    }
    return true;
}

} // namespace mphys
