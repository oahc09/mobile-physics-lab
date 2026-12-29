// Dynamic heightfield exact ray intersection and particle CCD.
// Ported from symplect3d src/heightmap.rs (MIT, Copyright (c) 2026 tuzumi minami);
// see include/mphys/heightfield_ccd.hpp for the full notice.

#include "mphys/heightfield_ccd.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mphys {
namespace {

constexpr std::size_t kMaxSamples = std::size_t(1) << 26;
constexpr int kBlock1 = 4;
constexpr int kBlock2 = 16;
constexpr double kInf = std::numeric_limits<double>::infinity();

inline bool finite3(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

// Cell of a coordinate in grid units, clamped to [0, cells - 1].
inline int cellIndex(double p, int cells) {
    if (!(p > 0.0)) return 0;
    if (p >= static_cast<double>(cells)) return cells - 1;
    return static_cast<int>(p);
}

// Where the ray leaves the cells [first, first + size) along one axis.
inline double leave(double p, double d, int first, int size, int cells) {
    if (d > 0.0) return (static_cast<double>(std::min(first + size, cells)) - p) / d;
    if (d < 0.0) return (static_cast<double>(first) - p) / d;
    return kInf;
}

// The cell at p on the axis that stays inside the block. Never step backwards.
inline int along(double p, double d, int now, int first, int size, int cells) {
    int at;
    if (!(p > 0.0)) at = 0;
    else if (p >= 4.0e18) at = std::numeric_limits<int>::max() / 2;
    else at = static_cast<int>(p);
    if (d > 0.0) return std::clamp(at, now, std::min(first + size, cells) - 1);
    if (d < 0.0) return std::clamp(at, first, now);
    return now;
}

// First s in [0, length] where (a s + b) s + c falls from positive to zero or below.
// "above" tells whether the ray was above just before, which closes the seams that
// rounding leaves between cells, and returns whether it is above at the end.
inline bool firstDescent(double a, double b, double c, double length, bool& above, double& sHit) {
    if (above && c <= 0.0) {
        sHit = 0.0;
        return true;
    }
    above = c > 0.0;
    // The parabola is monotone on either side of its vertex.
    const double vertex = a != 0.0 ? -0.5 * b / a : length;
    const double middle = (vertex > 0.0 && vertex < length) ? vertex : length;
    double from = 0.0;
    const double ends[2] = {middle, length};
    for (int k = 0; k < 2; ++k) {
        const double to = ends[k];
        if (k == 1 && middle == length) break;
        const double value = (a * to + b) * to + c;
        if (above && value <= 0.0) {
            // Stable form of the two roots (Citardauq / Vieta). Only one lies in this piece.
            double found = to;
            if (a == 0.0) {
                if (b != 0.0) {
                    const double s = -c / b;
                    if (s >= from && s <= to) found = s;
                }
            } else {
                const double root = std::sqrt(std::max(0.0, b * b - 4.0 * a * c));
                const double q = -0.5 * (b + (b < 0.0 ? -root : root));
                const double r = q / a;
                const double s = q != 0.0 ? c / q : r;
                const bool inS = s >= from && s <= to;
                const bool inR = r >= from && r <= to;
                if (inS) found = s;
                else if (inR) found = r;
                // otherwise a root that rounding pushed just past an end of the piece: use "to".
            }
            sHit = found;
            return true;
        }
        above = value > 0.0;
        from = to;
    }
    return false;
}

} // namespace

bool HeightfieldCCD::validHeight(float h) {
    return std::isfinite(h) && std::fabs(h) <= 1e6f;
}

bool HeightfieldCCD::validShape(double originX, double originZ, double cell, int nx, int nz) {
    if (nx < 2 || nz < 2) return false;
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(nz);
    if (n > kMaxSamples) return false;
    if (!(cell >= 1e-4 && cell <= 1e4)) return false;
    if (!(std::fabs(originX) <= 1e6 && std::fabs(originZ) <= 1e6)) return false;
    return true;
}

void HeightfieldCCD::clear() {
    heights_.clear();
    level1_.clear();
    level2_.clear();
    coarse_.clear();
    coarseCols_.clear();
    coarseSize_.clear();
    nx_ = nz_ = 0;
    l1Cols_ = l2Cols_ = 0;
    low_ = high_ = maxSlope_ = 0.0f;
}

bool HeightfieldCCD::initialize(double originX, double originZ, double cell, int nx, int nz,
                                const float* heights) {
    if (!heights || !validShape(originX, originZ, cell, nx, nz)) {
        clear();
        return false;
    }
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(nz);
    for (std::size_t k = 0; k < n; ++k) {
        if (!validHeight(heights[k])) {
            clear();
            return false;
        }
    }
    originX_ = originX;
    originZ_ = originZ;
    cell_ = cell;
    nx_ = nx;
    nz_ = nz;
    heights_.assign(heights, heights + n);
    const int cx = nx - 1, cz = nz - 1;
    l1Cols_ = (cx + kBlock1 - 1) / kBlock1;
    l2Cols_ = (cx + kBlock2 - 1) / kBlock2;
    level1_.assign(static_cast<std::size_t>(l1Cols_) * ((cz + kBlock1 - 1) / kBlock1), 0.0f);
    level2_.assign(static_cast<std::size_t>(l2Cols_) * ((cz + kBlock2 - 1) / kBlock2), 0.0f);
    // S17: coarse levels of 32, 64, ... cells, while the block is at most half of the
    // shorter side, at most kMaxCoarse of them. Sized once here.
    coarse_.clear();
    coarseCols_.clear();
    coarseSize_.clear();
    for (int size = 2 * kBlock2; size <= std::min(cx, cz) / 2 && static_cast<int>(coarse_.size()) < kMaxCoarse;
         size *= 2) {
        const int cols = (cx + size - 1) / size;
        const int rows = (cz + size - 1) / size;
        coarse_.emplace_back(static_cast<std::size_t>(cols) * static_cast<std::size_t>(rows), 0.0f);
        coarseCols_.push_back(cols);
        coarseSize_.push_back(size);
    }
    refreshMaxima();
    return true;
}

bool HeightfieldCCD::updateHeights(const float* heights, std::size_t count) {
    if (!heights || heights_.empty() || count != heights_.size()) return false;
    for (std::size_t k = 0; k < count; ++k)
        if (!validHeight(heights[k])) return false;
    std::copy(heights, heights + count, heights_.begin());
    refreshMaxima();
    return true;
}

void HeightfieldCCD::refreshMaxima() {
    if (heights_.empty()) return;
    const int nx = nx_, nz = nz_;
    float low = heights_[0], high = heights_[0];
    for (float h : heights_) {
        low = h < low ? h : low;
        high = h > high ? h : high;
    }
    low_ = low;
    high_ = high;

    auto fill = [&](std::vector<float>& out, int size, int cols) {
        const int rows = static_cast<int>(out.size()) / cols;
        for (int bj = 0; bj < rows; ++bj) {
            for (int bi = 0; bi < cols; ++bi) {
                float top = -std::numeric_limits<float>::max();
                const int j1 = std::min((bj + 1) * size, nz - 1);
                const int i1 = std::min((bi + 1) * size, nx - 1);
                for (int j = bj * size; j <= j1; ++j) {
                    const float* row = &heights_[static_cast<std::size_t>(j) * nx];
                    for (int i = bi * size; i <= i1; ++i) top = row[i] > top ? row[i] : top;
                }
                out[static_cast<std::size_t>(bj) * cols + bi] = top;
            }
        }
    };
    fill(level1_, kBlock1, l1Cols_);
    fill(level2_, kBlock2, l2Cols_);
    // S17: each coarse level is the maximum of 2x2 blocks of the level below.
    for (std::size_t level = 0; level < coarse_.size(); ++level) {
        const std::vector<float>& finer = level == 0 ? level2_ : coarse_[level - 1];
        const int width = level == 0 ? l2Cols_ : coarseCols_[level - 1];
        const int rows = static_cast<int>(finer.size()) / width;
        const int cols = coarseCols_[level];
        std::vector<float>& out = coarse_[level];
        const int outRows = static_cast<int>(out.size()) / cols;
        for (int bj = 0; bj < outRows; ++bj) {
            for (int bi = 0; bi < cols; ++bi) {
                float top = -std::numeric_limits<float>::max();
                for (int y = 2 * bj; y < std::min(2 * bj + 2, rows); ++y) {
                    for (int x = 2 * bi; x < std::min(2 * bi + 2, width); ++x) {
                        const float h = finer[static_cast<std::size_t>(y) * width + x];
                        top = h > top ? h : top;
                    }
                }
                out[static_cast<std::size_t>(bj) * cols + bi] = top;
            }
        }
    }

    // Max gradient of the bilinear patches: the squared gradient is convex in (u, v),
    // so its maximum over a cell is at a corner, i.e. one of the edge slopes.
    double steepest = 0.0;
    for (int j = 0; j < nz - 1; ++j) {
        for (int i = 0; i < nx - 1; ++i) {
            const std::size_t k = static_cast<std::size_t>(j) * nx + i;
            const double h00 = heights_[k], h10 = heights_[k + 1];
            const double h01 = heights_[k + nx], h11 = heights_[k + nx + 1];
            const double gx0 = (h10 - h00) / cell_, gx1 = (h11 - h01) / cell_;
            const double gz0 = (h01 - h00) / cell_, gz1 = (h11 - h10) / cell_;
            steepest = std::max(steepest, gx0 * gx0 + gz0 * gz0);
            steepest = std::max(steepest, gx1 * gx1 + gz0 * gz0);
            steepest = std::max(steepest, gx0 * gx0 + gz1 * gz1);
            steepest = std::max(steepest, gx1 * gx1 + gz1 * gz1);
        }
    }
    maxSlope_ = static_cast<float>(std::sqrt(steepest));
}

void HeightfieldCCD::locate(double x, double z, int& i, int& j, double& fx, double& fz) const {
    auto axis = [&](double v, double origin, int samples, int& idx, double& f) {
        double u = (v - origin) / cell_;
        u = std::clamp(u, 0.0, static_cast<double>(samples - 1));
        idx = std::min(static_cast<int>(u), samples - 2);
        f = u - idx;
    };
    axis(x, originX_, nx_, i, fx);
    axis(z, originZ_, nz_, j, fz);
}

bool HeightfieldCCD::insideXZ(double x, double z) const {
    if (heights_.empty()) return false;
    const double u = (x - originX_) / cell_;
    const double v = (z - originZ_) / cell_;
    return u >= 0.0 && u <= nx_ - 1 && v >= 0.0 && v <= nz_ - 1;
}

float HeightfieldCCD::sampleHeight(double x, double z) const {
    if (heights_.empty()) return std::numeric_limits<float>::quiet_NaN();
    if (!std::isfinite(x) || !std::isfinite(z)) return std::numeric_limits<float>::quiet_NaN();
    int i, j;
    double fx, fz;
    locate(x, z, i, j, fx, fz);
    const std::size_t k = static_cast<std::size_t>(j) * nx_ + i;
    const double a = heights_[k], b = heights_[k + 1];
    const double c = heights_[k + nx_], d = heights_[k + nx_ + 1];
    const double near = a + (b - a) * fx;
    const double far = c + (d - c) * fx;
    return static_cast<float>(near + (far - near) * fz);
}

Vec3 HeightfieldCCD::sampleNormal(double x, double z) const {
    if (heights_.empty() || !std::isfinite(x) || !std::isfinite(z)) return Vec3{0.0, 1.0, 0.0};
    int i, j;
    double fx, fz;
    locate(x, z, i, j, fx, fz);
    auto slope = [&](int si, int sj, double& sx, double& sz) {
        const int west = std::max(si - 1, 0), east = std::min(si + 1, nx_ - 1);
        const int south = std::max(sj - 1, 0), north = std::min(sj + 1, nz_ - 1);
        auto at = [&](int a, int b) { return double(heights_[static_cast<std::size_t>(b) * nx_ + a]); };
        sx = (at(east, sj) - at(west, sj)) / ((east - west) * cell_);
        sz = (at(si, north) - at(si, south)) / ((north - south) * cell_);
    };
    double a0x, a0z, a1x, a1z, b0x, b0z, b1x, b1z;
    slope(i, j, a0x, a0z);
    slope(i + 1, j, a1x, a1z);
    slope(i, j + 1, b0x, b0z);
    slope(i + 1, j + 1, b1x, b1z);
    const double nx0 = a0x + (a1x - a0x) * fx, nz0 = a0z + (a1z - a0z) * fx;
    const double nx1 = b0x + (b1x - b0x) * fx, nz1 = b0z + (b1z - b0z) * fx;
    const double sx = nx0 + (nx1 - nx0) * fz;
    const double sz = nz0 + (nz1 - nz0) * fz;
    return Vec3{-sx, 1.0, -sz}.normalized();
}

Vec3 HeightfieldCCD::sampleBilinearNormal(double x, double z) const {
    if (heights_.empty() || !std::isfinite(x) || !std::isfinite(z)) return Vec3{0.0, 1.0, 0.0};
    int i, j;
    double fx, fz;
    locate(x, z, i, j, fx, fz);
    const std::size_t k = static_cast<std::size_t>(j) * nx_ + i;
    const double h00 = heights_[k], h10 = heights_[k + 1];
    const double h01 = heights_[k + nx_], h11 = heights_[k + nx_ + 1];
    const double b = h10 - h00, c = h01 - h00, d = h11 - h10 - h01 + h00;
    const double gx = (b + d * fz) / cell_;
    const double gz = (c + d * fx) / cell_;
    return Vec3{-gx, 1.0, -gz}.normalized();
}

bool HeightfieldCCD::crossing(const Vec3& origin, const Vec3& dir, double tMin, double tMax,
                              double yShift, double& tHit, int& hitI, int& hitJ,
                              HeightfieldQueryStats* stats) const {
    HeightfieldQueryStats local;
    HeightfieldQueryStats& st = stats ? *stats : local;
    st = HeightfieldQueryStats{};
    if (heights_.empty()) return false;
    if (!finite3(origin) || !finite3(dir) || (dir.x == 0.0 && dir.y == 0.0 && dir.z == 0.0)) return false;
    if (!(std::isfinite(tMin) && tMin >= 0.0 && tMax >= tMin)) return false;

    // Grid units horizontally and metres vertically, in double.
    const double cell = cell_;
    double u0 = (origin.x - originX_) / cell;
    double v0 = (origin.z - originZ_) / cell;
    const double du = dir.x / cell;
    const double dv = dir.z / cell;
    const double y0 = origin.y - yShift, dy = dir.y;

    double start = tMin, end = tMax;
    double* const ps[2] = {&u0, &v0};
    const double ds[2] = {du, dv};
    const int lasts[2] = {nx_ - 1, nz_ - 1};
    const double froms[2] = {originX_, originZ_};
    const double xs[2] = {origin.x, origin.z};
    for (int a = 0; a < 2; ++a) {
        double& p = *ps[a];
        const double d = ds[a], last = lasts[a];
        if (d == 0.0) {
            // S17 (PR #126): the far edge origin + last * cell can lie past the last cell
            // once the grid coordinate is divided in double. A ray straight up or down
            // there is still on the map.
            // The reference stores origin and cell as f32, so its far edge is the f32
            // product, which can lie a little past the double edge. Accept both.
            const float edgeF = static_cast<float>(froms[a]) +
                                static_cast<float>(last) * static_cast<float>(cell);
            if (p > last && (xs[a] <= froms[a] + last * cell || xs[a] == static_cast<double>(edgeF)))
                p = last;
            if (!(p >= 0.0 && p <= last)) return false;
            continue;
        }
        const double ta = -p / d, tb = (last - p) / d;
        const double near = std::min(ta, tb), far = std::max(ta, tb);
        start = std::max(near, start);
        end = std::min(far, end);
    }
    // Past the lowest or highest sample there is nothing left to cross.
    const double low = double(low_), high = double(high_);
    // yShift lifts the surface; comparing against shifted heights is the same as lowering the ray.
    // Keep the stored bounds unshifted and shift the ray instead (done above).
    if (dy != 0.0) {
        const double limit = dy < 0.0 ? low : high;
        const double past = (limit + (dy < 0.0 ? -1.0 : 1.0) - y0) / dy;
        end = std::min(past, end);
    } else if (y0 > high || y0 < low) {
        return false;
    }
    if (!(start <= end && std::isfinite(end))) return false;

    double t = start;
    bool above = false;
    if (dy < 0.0 && y0 + dy * t > high) {
        t = (high - y0) / dy;
        if (t > end) return false;
        above = true;
    }
    const int cellsX = nx_ - 1, cellsZ = nz_ - 1;
    int i = cellIndex(u0 + du * t, cellsX);
    int j = cellIndex(v0 + dv * t, cellsZ);

    // The block of each level that the ray was last found below, and where.
    std::size_t belowId[2] = {std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max()};
    double belowT[2] = {0.0, 0.0};
    // The coarse block of each level that the ray did not pass over.
    std::size_t failed[kMaxCoarse];
    for (int k = 0; k < kMaxCoarse; ++k) failed[k] = std::numeric_limits<std::size_t>::max();
    const bool leapOn = leapEnabled_ && !coarse_.empty();

    // Every iteration advances the cell or the parameter; the cap only guards against
    // pathological rounding so a query always terminates.
    const long long maxSteps = 16LL * (cellsX + cellsZ) + 64;
    for (long long step = 0; step < maxSteps; ++step) {
        ++st.steps;
        int size = 1;
        bool skip = false;
        for (int level = 0; level < 2; ++level) {
            const int block = level == 0 ? kBlock2 : kBlock1;
            const int bi = i / block, bj = j / block;
            const int width = level == 0 ? l2Cols_ : l1Cols_;
            const std::vector<float>& bounds = level == 0 ? level2_ : level1_;
            const std::size_t id = static_cast<std::size_t>(bj) * width + bi;
            // A ray that does not rise stays below a bound that it has reached.
            if (leapOn && belowId[level] == id && t >= belowT[level]) continue;
            const double bound = double(bounds[id]);
            ++st.boundReads;
            const double y = y0 + dy * t;
            if (y <= bound) {
                if (leapOn && dy <= 0.0) {
                    belowId[level] = id;
                    belowT[level] = t;
                }
                continue;
            }
            const double exit = std::min({leave(u0, du, bi * block, block, cellsX),
                                          leave(v0, dv, bj * block, block, cellsZ), end});
            if (y0 + dy * exit > bound) {
                size = block;
                skip = true;
                above = true;
                ++st.blocksSkipped;
                if (level == 0) ++st.superBlocksSkipped;
                break;
            }
            // The ray sinks to the bound inside the block. Look closer from there.
            const double sunk = (bound - y0) / dy;
            if (sunk > t) {
                t = sunk;
                above = true;
                i = along(u0 + du * t, du, i, bi * block, block, cellsX);
                j = along(v0 + dv * t, dv, j, bj * block, block, cellsZ);
            }
        }
        if (leapOn && size == kBlock2) {
            double lt = 0.0;
            int li = 0, lj = 0;
            const int landed = leap(u0, v0, du, dv, y0, dy, end, t, i, j, failed, lt, li, lj, st);
            if (landed == 2) return false;
            if (landed == 1) {
                t = lt;
                i = li;
                j = lj;
                continue;
            }
        }
        const int firstI = i / size * size, firstJ = j / size * size;
        const double exitI = leave(u0, du, firstI, size, cellsX);
        const double exitJ = leave(v0, dv, firstJ, size, cellsZ);
        const double exit = std::max(std::min({exitI, exitJ, end}), t);

        if (!skip) {
            ++st.cellsVisited;
            st.heightReads += 4;
            const std::size_t k = static_cast<std::size_t>(j) * nx_ + i;
            const double h00 = double(heights_[k]);
            const double h10 = double(heights_[k + 1]);
            const double h01 = double(heights_[k + nx_]);
            const double h11 = double(heights_[k + nx_ + 1]);
            const double b = h10 - h00, c = h01 - h00, d = h11 - h10 - h01 + h00;
            const double fu = u0 + du * t - i, fv = v0 + dv * t - j;
            // Height of the ray over the patch at t + s is (qa s + qb) s + qc.
            const double qa = -d * du * dv;
            const double qb = dy - (b * du + c * dv + d * (fu * dv + fv * du));
            const double qc = y0 + dy * t - (h00 + b * fu + c * fv + d * fu * fv);
            double s = 0.0;
            if (firstDescent(qa, qb, qc, exit - t, above, s)) {
                tHit = t + s;
                hitI = i;
                hitJ = j;
                return true;
            }
        }

        if (exit >= end) return false;
        t = exit;
        if (exitI <= exitJ) {
            if (du > 0.0) {
                i = firstI + size;
                if (i >= cellsX) return false;
            } else {
                if (firstI < 1) return false;
                i = firstI - 1;
            }
            j = along(v0 + dv * t, dv, j, firstJ, size, cellsZ);
        } else {
            if (dv > 0.0) {
                j = firstJ + size;
                if (j >= cellsZ) return false;
            } else {
                if (firstJ < 1) return false;
                j = firstJ - 1;
            }
            i = along(u0 + du * t, du, i, firstI, size, cellsX);
        }
    }
    return false;
}


int HeightfieldCCD::leap(double u0, double v0, double du, double dv, double y0, double dy, double end,
                         double t, int i, int j, std::size_t* failed, double& outT, int& outI, int& outJ,
                         HeightfieldQueryStats& st) const {
    const int fine = kBlock2;
    const int columns = nx_ - 1, rows = nz_ - 1;
    int foundSize = 0;
    double exitI = 0.0, exitJ = 0.0, exit = 0.0;
    bool found = false;
    for (std::size_t level = 0; level < coarse_.size(); ++level) {
        const int size = coarseSize_[level];
        const int cols = coarseCols_[level];
        const std::size_t id = static_cast<std::size_t>(j / size) * cols + static_cast<std::size_t>(i / size);
        if (failed[level] == id) break;
        ++st.boundReads;
        const double bound = double(coarse_[level][id]);
        const double eI = leave(u0, du, i / size * size, size, columns);
        const double eJ = leave(v0, dv, j / size * size, size, rows);
        const double e = std::min({eI, eJ, end});
        // The height of the ray is monotone, so it is above the bound all the way.
        if (!(y0 + dy * t > bound && y0 + dy * e > bound)) {
            failed[level] = id;
            break;
        }
        foundSize = size;
        exitI = eI;
        exitJ = eJ;
        exit = e;
        found = true;
    }
    if (!found) return 0;
    // Rounding can put a side of the current block behind t. The walk then differs.
    const double nearI = leave(u0, du, i / fine * fine, fine, columns);
    const double nearJ = leave(v0, dv, j / fine * fine, fine, rows);
    if (!(nearI > t && nearJ > t)) return 0;
    if (exit >= end) return 2;
    if (exitI == exitJ) return 0;
    const int size = foundSize;
    // The first cell past the block, along the axis that leaves it. -1 = outside.
    auto past = [&](int now, double d, int cells) -> int {
        const int first = now / size * size;
        if (d > 0.0) {
            const int next = first + size;
            return next < cells ? next : -1;
        }
        return first - 1;
    };
    // The cell along the other axis, if it is clear of the sides of its blocks. -1 = unknown.
    auto beside = [&](double p, double d, int now, int cells) -> int {
        if (d == 0.0) return now;
        const double q = p + d * exit;
        int at;
        if (!(q > 0.0)) at = 0;
        else if (q >= 4.0e18) at = std::numeric_limits<int>::max() / 2;
        else at = static_cast<int>(q);
        const int first = at / fine * fine;
        const int next = std::min(first + fine, cells);
        int near, far;
        bool onward;
        if (d > 0.0) {
            near = first;
            far = next;
            onward = at >= now && at < cells;
        } else {
            near = next;
            far = first;
            onward = at <= now;
        }
        const bool entered = at / fine == now / fine || (static_cast<double>(near) - p) / d < exit;
        const bool ok = onward && at / size == now / size && entered && (static_cast<double>(far) - p) / d > exit;
        return ok ? at : -1;
    };
    if (exitI < exitJ) {
        const int nj = beside(v0, dv, j, rows);
        if (nj < 0) return 0;
        const int ni = past(i, du, columns);
        if (ni < 0) return 2;
        outT = exit;
        outI = ni;
        outJ = nj;
    } else {
        const int ni = beside(u0, du, i, columns);
        if (ni < 0) return 0;
        const int nj = past(j, dv, rows);
        if (nj < 0) return 2;
        outT = exit;
        outI = ni;
        outJ = nj;
    }
    ++st.coarseLeaps;
    return 1;
}

static void fillHit(const HeightfieldCCD& hf, const Vec3& origin, const Vec3& dir, double t,
                    int i, int j, HeightfieldHit& out) {
    out.t = static_cast<float>(t);
    out.position = origin + dir * t;
    out.ix = i;
    out.iz = j;
    out.surfacePoint = out.position;
    // Analytic bilinear normal in the hit cell.
    const auto& h = hf.heights();
    const int nx = hf.nx();
    const std::size_t k = static_cast<std::size_t>(j) * nx + i;
    const double h00 = h[k], h10 = h[k + 1], h01 = h[k + nx], h11 = h[k + nx + 1];
    const double b = h10 - h00, c = h01 - h00, d = h11 - h10 - h01 + h00;
    const double cell = hf.cellSize();
    double fu = (out.position.x - hf.originX()) / cell - i;
    double fv = (out.position.z - hf.originZ()) / cell - j;
    fu = std::clamp(fu, 0.0, 1.0);
    fv = std::clamp(fv, 0.0, 1.0);
    const double gx = (b + d * fv) / cell;
    const double gz = (c + d * fu) / cell;
    out.normal = Vec3{-gx, 1.0, -gz}.normalized();
}

bool HeightfieldCCD::raycast(const Vec3& origin, const Vec3& dir, float tMin, float tMax,
                             HeightfieldHit& out, HeightfieldQueryStats* stats) const {
    double t = 0.0;
    int i = 0, j = 0;
    HeightfieldQueryStats local;
    if (!crossing(origin, dir, tMin, tMax, 0.0, t, i, j, stats ? stats : &local)) return false;
    t = std::clamp(t, double(tMin), double(tMax));
    const Vec3 p = origin + dir * t;
    // A ray that is slow enough gets past the range of f32.
    if (!finite3(p) || !std::isfinite(float(t))) return false;
    fillHit(*this, origin, dir, t, i, j, out);
    out.distance = static_cast<float>(t * dir.len());
    out.startedOverlapping = false;
    out.stats = stats ? *stats : local;
    return true;
}

double HeightfieldCCD::radiusClearance(float radius) const {
    if (!(radius > 0.0f) || !std::isfinite(radius)) return 0.0;
    const double s = maxSlope_;
    return double(radius) * std::sqrt(1.0 + s * s);
}

bool HeightfieldCCD::segmentCCD(const Vec3& p0, const Vec3& p1, float radius, HeightfieldHit& out,
                                HeightfieldQueryStats* stats) const {
    if (stats) *stats = HeightfieldQueryStats{};
    if (heights_.empty() || !finite3(p0) || !finite3(p1)) return false;
    if (!std::isfinite(radius) || radius < 0.0f) return false;
    const Vec3 d = p1 - p0;
    const double offset = radiusClearance(radius);

    auto overlapAtStart = [&]() {
        if (!insideXZ(p0.x, p0.z)) return false;
        const double h = sampleHeight(p0.x, p0.z);
        if (radius == 0.0f) return p0.y <= h;
        // Sphere overlaps if the vertical gap is within the clearance and the centre is
        // not far below... below the surface counts as overlapping for a particle.
        return p0.y - h <= offset;
    };

    if (overlapAtStart()) {
        int i, j;
        double fx, fz;
        locate(p0.x, p0.z, i, j, fx, fz);
        out = HeightfieldHit{};
        out.t = 0.0f;
        out.distance = 0.0f;
        out.position = p0;
        out.ix = i;
        out.iz = j;
        out.startedOverlapping = true;
        out.normal = sampleBilinearNormal(p0.x, p0.z);
        out.surfacePoint = Vec3{p0.x, double(sampleHeight(p0.x, p0.z)), p0.z};
        if (stats) out.stats = *stats;
        return true;
    }
    if (d.x == 0.0 && d.y == 0.0 && d.z == 0.0) return false;

    double t = 0.0;
    int i = 0, j = 0;
    HeightfieldQueryStats local;
    HeightfieldQueryStats* st = stats ? stats : &local;
    if (!crossing(p0, d, 0.0, 1.0, offset, t, i, j, st)) return false;
    t = std::clamp(t, 0.0, 1.0);
    const Vec3 p = p0 + d * t;
    if (!finite3(p) || !std::isfinite(float(t))) return false;
    fillHit(*this, p0, d, t, i, j, out);
    out.distance = static_cast<float>(t * d.len());
    out.startedOverlapping = false;
    out.surfacePoint = Vec3{p.x, double(sampleHeight(p.x, p.z)), p.z};
    out.stats = *st;
    return true;
}

bool HeightfieldCCD::sphereTrace(const Vec3& origin, const Vec3& dir, float tMin, float tMax,
                                 int maxSteps, float tolerance, HeightfieldHit& out,
                                 HeightfieldQueryStats* stats) const {
    HeightfieldQueryStats local;
    HeightfieldQueryStats& st = stats ? *stats : local;
    st = HeightfieldQueryStats{};
    if (heights_.empty() || !finite3(origin) || !finite3(dir)) return false;
    const double dl = dir.len();
    if (!(dl > 0.0) || !(tMin >= 0.0f) || !(tMax >= tMin) || maxSteps <= 0) return false;
    const Vec3 u = dir / dl;
    // Distances along the unit direction.
    double t = double(tMin) * dl;
    const double tEnd = double(tMax) * dl;
    const double scale = 1.0 / std::sqrt(1.0 + double(maxSlope_) * maxSlope_);
    const double tol = std::max(1e-7, double(tolerance));
    bool wasAbove = false;
    for (int s = 0; s < maxSteps; ++s) {
        const Vec3 p = origin + u * t;
        ++st.steps;
        const bool in = insideXZ(p.x, p.z);
        double hgt = 0.0;
        if (in) {
            hgt = sampleHeight(p.x, p.z);
            ++st.cellsVisited;
            st.heightReads += 4;
        }
        if (in) {
            const double gap = p.y - hgt;
            if (gap > 0.0) {
                wasAbove = true;
            } else if (wasAbove) {
                // crossed: bisect between previous and current
                out = HeightfieldHit{};
                const double tp = t / dl;
                fillHit(*this, origin, dir, tp, 0, 0, out);
                int i, j;
                double fx, fz;
                locate(p.x, p.z, i, j, fx, fz);
                out.ix = i;
                out.iz = j;
                out.normal = sampleBilinearNormal(p.x, p.z);
                out.distance = static_cast<float>(t);
                out.stats = st;
                return true;
            }
            const double step = std::max(gap * scale, tol * 0.5);
            t += step;
        } else {
            wasAbove = false;
            // advance by a cell to re-enter; cheap skip
            t += std::max(cell_, tol);
        }
        if (t > tEnd) break;
    }
    return false;
}


namespace {

// Cold noinline helper for active ray lanes after 4-lane SIMD envelope filtering.
// Explicitly NO __attribute__((cold)) to avoid Clang -Os degradation.
MPHYS_NOINLINE std::uint32_t queryBatch4ActiveLanes(
    const HeightfieldCCD& hf, std::uint32_t activeMask,
    const Vec3 origins[4], const Vec3 dirs[4], float tMin, float tMax,
    HeightfieldHit outHits[4], HeightfieldQueryStats* stats) noexcept {
    std::uint32_t hitMask = 0u;
    for (int lane = 0; lane < 4; ++lane) {
        if (((activeMask >> lane) & 1u) == 0u) continue;
        HeightfieldQueryStats laneStats;
        if (hf.raycast(origins[lane], dirs[lane], tMin, tMax, outHits[lane],
                       stats ? &laneStats : nullptr)) {
            hitMask |= (1u << lane);
        }
        if (stats) {
            stats->cellsVisited += laneStats.cellsVisited;
            stats->blocksSkipped += laneStats.blocksSkipped;
            stats->superBlocksSkipped += laneStats.superBlocksSkipped;
            stats->boundReads += laneStats.boundReads;
            stats->heightReads += laneStats.heightReads;
            stats->steps += laneStats.steps;
        }
    }
    return hitMask;
}

} // namespace

det::Float4 HeightfieldCCD::sampleHeightBatch4(det::Float4 x, det::Float4 z) const noexcept {
    if (heights_.empty()) {
        return det::Float4::splat(std::numeric_limits<float>::quiet_NaN());
    }
    const auto xs = x.toArray();
    const auto zs = z.toArray();
    const det::Uint4 valid = det::finiteMask4(x) & det::finiteMask4(z);
    const std::uint32_t validMask = det::movemask(valid);
    float out[4];
    const double maxU = static_cast<double>(nx_ - 1);
    const double maxV = static_cast<double>(nz_ - 1);
    for (int lane = 0; lane < 4; ++lane) {
        if (((validMask >> lane) & 1u) == 0u) {
            out[lane] = std::numeric_limits<float>::quiet_NaN();
            continue;
        }
        // Exact same double-precision bilinear arithmetic as sampleHeight(double, double).
        double u = (static_cast<double>(xs[lane]) - originX_) / cell_;
        u = std::clamp(u, 0.0, maxU);
        const int i = std::min(static_cast<int>(u), nx_ - 2);
        const double fx = u - i;

        double v = (static_cast<double>(zs[lane]) - originZ_) / cell_;
        v = std::clamp(v, 0.0, maxV);
        const int j = std::min(static_cast<int>(v), nz_ - 2);
        const double fz = v - j;

        const std::size_t k = static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_) +
                              static_cast<std::size_t>(i);
        const double a = heights_[k];
        const double b = heights_[k + 1];
        const double c = heights_[k + static_cast<std::size_t>(nx_)];
        const double d = heights_[k + static_cast<std::size_t>(nx_) + 1];
        const double near = a + (b - a) * fx;
        const double far = c + (d - c) * fx;
        out[lane] = static_cast<float>(near + (far - near) * fz);
    }
    return det::Float4::load(out);
}

void HeightfieldCCD::sampleHeightBatch(const float* xs, const float* zs, std::size_t count,
                                       float* outHeights) const noexcept {
    if (count == 0 || !xs || !zs || !outHeights) return;
    for (std::size_t i = 0; i < count; i += 4) {
        const std::size_t rem = count - i;
        const det::Float4 vx = det::loadPadded4(xs + i, rem);
        const det::Float4 vz = det::loadPadded4(zs + i, rem);
        det::storeMasked4(outHeights + i, rem, sampleHeightBatch4(vx, vz));
    }
}

std::uint32_t HeightfieldCCD::queryBatch4(const Vec3 origins[4], const Vec3 dirs[4],
                                          float tMin, float tMax, HeightfieldHit outHits[4],
                                          HeightfieldQueryStats* stats) const noexcept {
    if (stats) *stats = HeightfieldQueryStats{};
    for (int i = 0; i < 4; ++i) outHits[i] = HeightfieldHit{};
    if (heights_.empty() || !(tMin >= 0.0f) || !(tMax >= tMin) || !std::isfinite(tMin)) {
        return 0u;
    }

    // 4-lane SIMD conservative envelope test:
    // Rejects rays that are non-finite, zero-length, or strictly above maxHeight_ everywhere
    // along [tMin, tMax] (when dir.y >= 0 and origin.y + dir.y * tMin > high_ + eps).
    float oy[4], dy[4], lenSq[4];
    float ox[4], oz[4], dx[4], dz[4];
    for (int i = 0; i < 4; ++i) {
        ox[i] = static_cast<float>(origins[i].x);
        oy[i] = static_cast<float>(origins[i].y);
        oz[i] = static_cast<float>(origins[i].z);
        dx[i] = static_cast<float>(dirs[i].x);
        dy[i] = static_cast<float>(dirs[i].y);
        dz[i] = static_cast<float>(dirs[i].z);
        lenSq[i] = dx[i] * dx[i] + dy[i] * dy[i] + dz[i] * dz[i];
    }
    const det::Float4 vOx = det::Float4::load(ox), vOy = det::Float4::load(oy), vOz = det::Float4::load(oz);
    const det::Float4 vDx = det::Float4::load(dx), vDy = det::Float4::load(dy), vDz = det::Float4::load(dz);
    const det::Uint4 valid = det::finiteMask4(vOx) & det::finiteMask4(vOy) & det::finiteMask4(vOz) &
                             det::finiteMask4(vDx) & det::finiteMask4(vDy) & det::finiteMask4(vDz) &
                             det::cmpgt(det::Float4::load(lenSq), det::Float4::zero());

    // Conservative vertical margin for float32 vs float64 envelope check.
    const float yMargin = std::max(1.0e-3f, std::fabs(high_) * 1.0e-4f);
    const det::Float4 yStart = vOy + vDy * det::Float4::splat(tMin);
    const det::Uint4 alwaysAbove =
        det::cmpge(vDy, det::Float4::zero()) & det::cmpgt(yStart, det::Float4::splat(high_ + yMargin));

    // Conservative XZ static outside check when ray moves away from map bounds.
    const float minX = static_cast<float>(originX_) - yMargin;
    const float maxX = static_cast<float>(originX_ + cell_ * (nx_ - 1)) + yMargin;
    const float minZ = static_cast<float>(originZ_) - yMargin;
    const float maxZ = static_cast<float>(originZ_ + cell_ * (nz_ - 1)) + yMargin;
    const det::Float4 xStart = vOx + vDx * det::Float4::splat(tMin);
    const det::Float4 zStart = vOz + vDz * det::Float4::splat(tMin);
    const det::Uint4 missX =
        (det::cmplt(xStart, det::Float4::splat(minX)) & det::cmple(vDx, det::Float4::zero())) |
        (det::cmpgt(xStart, det::Float4::splat(maxX)) & det::cmpge(vDx, det::Float4::zero()));
    const det::Uint4 missZ =
        (det::cmplt(zStart, det::Float4::splat(minZ)) & det::cmple(vDz, det::Float4::zero())) |
        (det::cmpgt(zStart, det::Float4::splat(maxZ)) & det::cmpge(vDz, det::Float4::zero()));

    const det::Uint4 active = valid & (~alwaysAbove) & (~missX) & (~missZ);
    const std::uint32_t activeMask = det::movemask(active);
    if (activeMask == 0u) return 0u;

    return queryBatch4ActiveLanes(*this, activeMask, origins, dirs, tMin, tMax, outHits, stats);
}

void HeightfieldCCD::queryBatchRays(const Vec3* origins, const Vec3* dirs, std::size_t count,
                                    float tMin, float tMax, HeightfieldHit* outHits,
                                    std::uint8_t* outHitFlags) const noexcept {
    if (count == 0 || !origins || !dirs || !outHits) return;
    for (std::size_t base = 0; base < count; base += 4) {
        const std::size_t validCount = (count - base >= 4) ? 4 : (count - base);
        Vec3 o4[4], d4[4];
        const Vec3& lastO = origins[base + validCount - 1];
        const Vec3& lastD = dirs[base + validCount - 1];
        for (std::size_t l = 0; l < 4; ++l) {
            o4[l] = (l < validCount) ? origins[base + l] : lastO;
            d4[l] = (l < validCount) ? dirs[base + l] : lastD;
        }
        HeightfieldHit h4[4];
        const std::uint32_t mask = queryBatch4(o4, d4, tMin, tMax, h4, nullptr);
        for (std::size_t l = 0; l < validCount; ++l) {
            outHits[base + l] = h4[l];
            if (outHitFlags) outHitFlags[base + l] = static_cast<std::uint8_t>((mask >> l) & 1u);
        }
    }
}

} // namespace mphys
