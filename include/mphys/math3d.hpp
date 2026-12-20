#pragma once

#include "mphys/math.hpp"
#include <algorithm>
#include <cmath>

namespace mphys {

inline Vec3 cross3(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

struct Mat3 {
    double m[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0}
    };

    static Mat3 identity() { return Mat3{}; }

    static Mat3 diagonal(double d0, double d1, double d2) {
        Mat3 r;
        r.m[0][0] = d0; r.m[0][1] = 0.0; r.m[0][2] = 0.0;
        r.m[1][0] = 0.0; r.m[1][1] = d1; r.m[1][2] = 0.0;
        r.m[2][0] = 0.0; r.m[2][1] = 0.0; r.m[2][2] = d2;
        return r;
    }

    Vec3 operator*(const Vec3& v) const {
        return {
            m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
            m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z
        };
    }

    Mat3 operator*(const Mat3& o) const {
        Mat3 r;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                r.m[i][j] = m[i][0] * o.m[0][j] + m[i][1] * o.m[1][j] + m[i][2] * o.m[2][j];
            }
        }
        return r;
    }

    Mat3 transposed() const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[j][i];
        return r;
    }

    Vec3 col(int j) const { return {m[0][j], m[1][j], m[2][j]}; }
};

struct Quat {
    double w = 1.0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    static Quat identity() { return {1.0, 0.0, 0.0, 0.0}; }

    static Quat fromAxisAngle(const Vec3& axis, double angleRad) {
        Vec3 u = axis.normalized();
        double half = 0.5 * angleRad;
        double s = std::sin(half);
        return {std::cos(half), u.x * s, u.y * s, u.z * s};
    }

    double norm() const { return std::sqrt(w * w + x * x + y * y + z * z); }

    Quat normalized() const {
        double n = norm();
        return (n > 1e-12) ? Quat{w / n, x / n, y / n, z / n} : identity();
    }

    Quat conjugate() const { return {w, -x, -y, -z}; }

    Quat operator*(const Quat& o) const {
        return {
            w * o.w - x * o.x - y * o.y - z * o.z,
            w * o.x + x * o.w + y * o.z - z * o.y,
            w * o.y - x * o.z + y * o.w + z * o.x,
            w * o.z + x * o.y - y * o.x + z * o.w
        };
    }

    Vec3 rotate(const Vec3& v) const {
        // v' = v + 2 * cross(q.xyz, cross(q.xyz, v) + q.w * v)
        Vec3 qv{x, y, z};
        Vec3 t = cross3(qv, v) * 2.0;
        return v + t * w + cross3(qv, t);
    }

    Mat3 toMat3() const {
        Mat3 r;
        double xx = x * x, yy = y * y, zz = z * z;
        double xy = x * y, xz = x * z, yz = y * z;
        double wx = w * x, wy = w * y, wz = w * z;

        r.m[0][0] = 1.0 - 2.0 * (yy + zz);
        r.m[0][1] = 2.0 * (xy - wz);
        r.m[0][2] = 2.0 * (xz + wy);

        r.m[1][0] = 2.0 * (xy + wz);
        r.m[1][1] = 1.0 - 2.0 * (xx + zz);
        r.m[1][2] = 2.0 * (yz - wx);

        r.m[2][0] = 2.0 * (xz - wy);
        r.m[2][1] = 2.0 * (yz + wx);
        r.m[2][2] = 1.0 - 2.0 * (xx + yy);
        return r;
    }

    // Integrate dq/dt = 0.5 * (0, omega) * q and re-normalize to unit sphere.
    Quat integrateOmega(const Vec3& omega, double dt) const {
        Quat dq{0.0, omega.x * 0.5 * dt, omega.y * 0.5 * dt, omega.z * 0.5 * dt};
        Quat prod = dq * (*this);
        return Quat{w + prod.w, x + prod.x, y + prod.y, z + prod.z}.normalized();
    }

    // Tilt angle (degrees) of local +Y axis relative to world +Y axis.
    double tiltDeg() const {
        Vec3 up = rotate({0.0, 1.0, 0.0});
        double c = clampVal(up.y, -1.0, 1.0);
        return std::acos(c) * 180.0 / kPi;
    }
};

// World-space inverse inertia tensor: I_w^{-1} = R * diag(invI_body) * R^T
inline Mat3 worldInvInertia(const Quat& q, const Vec3& invInertiaBody) {
    Mat3 R = q.toMat3();
    Mat3 D = Mat3::diagonal(invInertiaBody.x, invInertiaBody.y, invInertiaBody.z);
    return R * D * R.transposed();
}

// General NxN Gaussian elimination with partial pivoting (used for 6x6 3D AVBD primal solve).
template <int N>
inline bool solveNxN(const double A_in[N][N], const double b_in[N], double x_out[N]) {
    double a[N][N];
    double b[N];
    for (int i = 0; i < N; ++i) {
        b[i] = b_in[i];
        for (int j = 0; j < N; ++j) a[i][j] = A_in[i][j];
    }
    for (int i = 0; i < N; ++i) {
        int piv = i;
        double maxAbs = std::abs(a[i][i]);
        for (int k = i + 1; k < N; ++k) {
            if (std::abs(a[k][i]) > maxAbs) {
                maxAbs = std::abs(a[k][i]);
                piv = k;
            }
        }
        if (maxAbs < 1e-18) {
            for (int k = 0; k < N; ++k) x_out[k] = 0.0;
            return false;
        }
        if (piv != i) {
            for (int j = 0; j < N; ++j) std::swap(a[i][j], a[piv][j]);
            std::swap(b[i], b[piv]);
        }
        for (int k = i + 1; k < N; ++k) {
            double f = a[k][i] / a[i][i];
            for (int j = i; j < N; ++j) a[k][j] -= f * a[i][j];
            b[k] -= f * b[i];
        }
    }
    for (int i = N - 1; i >= 0; --i) {
        double sum = b[i];
        for (int j = i + 1; j < N; ++j) sum -= a[i][j] * x_out[j];
        x_out[i] = sum / a[i][i];
    }
    return true;
}

} // namespace mphys
