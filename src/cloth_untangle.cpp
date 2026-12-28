#include "mphys/cloth_untangle.hpp"

// P6 GIA cloth untangling, ported from Physika v0.4.0 (MIT OR Apache-2.0). See header.

#include <algorithm>
#include <cmath>

namespace mphys {
namespace {

struct V3 {
    double x = 0, y = 0, z = 0;
};
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline V3 load(const float* x, const float* y, const float* z, int i) {
    return {double(x[i]), double(y[i]), double(z[i])};
}

// Strict segment-triangle piercing. Returns the segment parameter in (0, 1) measured from p.
// Touching the plane, an edge or a vertex is not a piercing.
bool pierce(V3 p, V3 q, V3 a, V3 b, V3 c, double& tOut) {
    const V3 n = cross(b - a, c - a);
    const double nn = dot(n, n);
    if (!(nn > 0.0) || !std::isfinite(nn)) return false;
    const double dp = dot(n, p - a);
    const double dq = dot(n, q - a);
    if (!std::isfinite(dp) || !std::isfinite(dq)) return false;
    if (dp == 0.0 || dq == 0.0) return false;
    if ((dp > 0.0) == (dq > 0.0)) return false;
    const double t = dp / (dp - dq);
    if (!(t > 0.0 && t < 1.0)) return false;
    const V3 h{p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t, p.z + (q.z - p.z) * t};
    // Inside test with orientation signs relative to the triangle normal; strict.
    const double s0 = dot(n, cross(b - a, h - a));
    const double s1 = dot(n, cross(c - b, h - b));
    const double s2 = dot(n, cross(a - c, h - c));
    // Inclusive boundary: a hit exactly on a triangle edge (common on regular grids)
    // is still a piercing of the surface. Both incident triangles report it; the edge
    // is marked once.
    const bool pos = s0 >= 0.0 && s1 >= 0.0 && s2 >= 0.0;
    const bool neg = s0 <= 0.0 && s1 <= 0.0 && s2 <= 0.0;
    if (!pos && !neg) return false;
    tOut = t;
    return true;
}

inline bool sharesVertex(const int* t, int a, int b) {
    for (int k = 0; k < 3; ++k)
        if (t[k] == a || t[k] == b) return true;
    return false;
}

} // namespace

bool ClothUntangler::finiteVertex(const float* px, const float* py, const float* pz, int v) const {
    return std::isfinite(px[v]) && std::isfinite(py[v]) && std::isfinite(pz[v]);
}

void ClothUntangler::build(int vertexCount, const int* triangles, int indexCount,
                           const float* restX, const float* restY, const float* restZ) {
    vertexCount_ = std::max(0, vertexCount);
    tris_.clear();
    for (int i = 0; i + 2 < indexCount; i += 3) {
        const int a = triangles[i], b = triangles[i + 1], c = triangles[i + 2];
        if (a < 0 || b < 0 || c < 0 || a >= vertexCount_ || b >= vertexCount_ || c >= vertexCount_) continue;
        tris_.push_back(a); tris_.push_back(b); tris_.push_back(c);
    }
    triCount_ = static_cast<int>(tris_.size() / 3);
    const size_t nv = static_cast<size_t>(vertexCount_);
    restX_.assign(restX, restX + nv);
    restY_.assign(restY, restY + nv);
    restZ_.assign(restZ, restZ + nv);

    // Unique undirected edges.
    edgeA_.clear(); edgeB_.clear();
    std::vector<std::pair<uint64_t, int>> keys;
    keys.reserve(static_cast<size_t>(triCount_) * 3);
    for (int t = 0; t < triCount_; ++t)
        for (int k = 0; k < 3; ++k) {
            int a = tris_[3 * t + k], b = tris_[3 * t + (k + 1) % 3];
            if (a > b) std::swap(a, b);
            keys.push_back({(uint64_t(uint32_t(a)) << 32) | uint32_t(b), 3 * t + k});
        }
    std::sort(keys.begin(), keys.end());
    triEdges_.assign(static_cast<size_t>(triCount_) * 3, -1);
    uint64_t prev = ~uint64_t(0);
    for (const auto& kv : keys) {
        if (kv.first != prev) {
            edgeA_.push_back(int(kv.first >> 32));
            edgeB_.push_back(int(kv.first & 0xffffffffu));
            prev = kv.first;
        }
        triEdges_[kv.second] = static_cast<int>(edgeA_.size()) - 1;
    }
    const size_t ne = edgeA_.size();

    vertEdgeOff_.assign(nv + 1, 0);
    for (size_t e = 0; e < ne; ++e) {
        vertEdgeOff_[edgeA_[e] + 1]++;
        vertEdgeOff_[edgeB_[e] + 1]++;
    }
    for (size_t v = 0; v < nv; ++v) vertEdgeOff_[v + 1] += vertEdgeOff_[v];
    vertEdges_.assign(ne * 2, 0);
    std::vector<int> fill(vertEdgeOff_.begin(), vertEdgeOff_.end() - (nv ? 1 : 0));
    for (size_t e = 0; e < ne; ++e) {
        vertEdges_[fill[edgeA_[e]]++] = int(e);
        vertEdges_[fill[edgeB_[e]]++] = int(e);
    }

    restArea_.assign(static_cast<size_t>(triCount_), 0.0);
    double edgeSum = 0.0;
    for (int t = 0; t < triCount_; ++t) {
        const V3 a = load(restX, restY, restZ, tris_[3 * t]);
        const V3 b = load(restX, restY, restZ, tris_[3 * t + 1]);
        const V3 c = load(restX, restY, restZ, tris_[3 * t + 2]);
        const V3 n = cross(b - a, c - a);
        const double s = std::sqrt(dot(n, n));
        restArea_[t] = std::isfinite(s) ? s : 0.0;
    }
    for (size_t e = 0; e < ne; ++e) {
        const V3 a = load(restX, restY, restZ, edgeA_[e]);
        const V3 d = load(restX, restY, restZ, edgeB_[e]) - a;
        const double l = std::sqrt(dot(d, d));
        if (std::isfinite(l)) edgeSum += l;
    }
    meanEdge_ = ne ? edgeSum / double(ne) : 1.0;
    if (!(meanEdge_ > 1e-12)) meanEdge_ = 1.0;

    edgePierced_.assign(ne, 0);
    fracLo_.assign(ne, 1.0f);
    fracHi_.assign(ne, 0.0f);
    parent_.assign(nv, 0);
    compSize_.assign(nv, 0);
    compArea_.assign(nv, 0.0);
    moved_.assign(nv, 0);
    dispX_.assign(nv, 0.0f); dispY_.assign(nv, 0.0f); dispZ_.assign(nv, 0.0f);
    triActive_.assign(static_cast<size_t>(triCount_), 0);
    pulled_.assign(nv, 0.0);
    accum_.assign(nv, 0);
    startX_.assign(nv, 0.0f); startY_.assign(nv, 0.0f); startZ_.assign(nv, 0.0f);
    edgeTri_.assign(ne, -1);
    for (int t = 0; t < triCount_; ++t)
        for (int k = 0; k < 3; ++k) edgeTri_[triEdges_[3 * t + k]] = t;
    tlo_.assign(static_cast<size_t>(triCount_) * 3, 0.0f);
    thi_.assign(static_cast<size_t>(triCount_) * 3, 0.0f);
    stamp_.assign(static_cast<size_t>(triCount_), 0);
    stampId_ = 0;
    // Entry capacity: triangles can span several cells; overflow list covers the rest.
    entryTri_.reserve(static_cast<size_t>(triCount_) * 8 + 8);
    entryNext_.reserve(static_cast<size_t>(triCount_) * 8 + 8);
    overflow_.reserve(static_cast<size_t>(triCount_));
    pierces_.reserve(static_cast<size_t>(triCount_) * 2 + 16);
    cellHead_.assign(4096, -1);
    cellStart_.assign(4097, 0);
    cellFill_.assign(4096, 0);
    entryTri_.reserve(static_cast<size_t>(triCount_) * 8 + 16);
    triPos_.assign(static_cast<size_t>(triCount_) * 9, 0.0f);
    triN_.assign(static_cast<size_t>(triCount_) * 3, 0.0f);
    last_ = ClothUntangleStats{};
}

int ClothUntangler::find(int i) {
    while (parent_[i] != i) {
        parent_[i] = parent_[parent_[i]];
        i = parent_[i];
    }
    return i;
}

void ClothUntangler::buildGrid(const float* px, const float* py, const float* pz) {
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    double extSum = 0.0;
    int active = 0;
    for (int t = 0; t < triCount_; ++t) {
        triActive_[t] = 0;
        bool ok = true;
        for (int k = 0; k < 3; ++k) ok = ok && finiteVertex(px, py, pz, tris_[3 * t + k]);
        if (!ok) continue;
        triActive_[t] = 1;
        ++active;
        for (int k = 0; k < 3; ++k) {
            const int v = tris_[3 * t + k];
            const float p[3] = {px[v], py[v], pz[v]};
            for (int d = 0; d < 3; ++d) {
                if (k == 0) { tlo_[3 * t + d] = p[d]; thi_[3 * t + d] = p[d]; }
                else { tlo_[3 * t + d] = std::min(tlo_[3 * t + d], p[d]); thi_[3 * t + d] = std::max(thi_[3 * t + d], p[d]); }
            }
        }
        for (int d = 0; d < 3; ++d) {
            lo[d] = std::min(lo[d], double(tlo_[3 * t + d]));
            hi[d] = std::max(hi[d], double(thi_[3 * t + d]));
            extSum += double(thi_[3 * t + d]) - double(tlo_[3 * t + d]);
        }
    }
    double cell = active ? extSum / (3.0 * active) * 1.5 : 1.0;
    if (!(cell > 1e-9) || !std::isfinite(cell)) cell = std::max(meanEdge_, 1e-6);
    for (int guard = 0; guard < 64; ++guard) {
        double cells = 1.0;
        for (int d = 0; d < 3; ++d) cells *= std::floor((hi[d] - lo[d]) / cell) + 1.0;
        if (cells <= 4096.0) break;
        cell *= 1.5;
    }
    cell_ = cell;
    int n[3];
    for (int d = 0; d < 3; ++d) {
        gmin_[d] = lo[d];
        n[d] = active ? int(std::floor((hi[d] - lo[d]) / cell)) + 1 : 1;
        n[d] = std::max(1, std::min(n[d], 4096));
    }
    nx_ = n[0]; ny_ = n[1]; nz_ = n[2];
    const size_t cells = size_t(nx_) * ny_ * nz_;
    if (cellHead_.size() < cells) cellHead_.resize(cells);
    std::fill(cellHead_.begin(), cellHead_.begin() + cells, -1);
    overflow_.clear();
    auto coord = [&](double v, int d) {
        int c = int(std::floor((v - gmin_[d]) / cell_));
        const int lim = d == 0 ? nx_ : (d == 1 ? ny_ : nz_);
        return std::max(0, std::min(c, lim - 1));
    };
    const size_t ncells = cells;
    if (cellStart_.size() < ncells + 1) cellStart_.resize(ncells + 1);
    std::fill(cellStart_.begin(), cellStart_.begin() + ncells + 1, 0);
    // Pass 1: count entries per cell (stored in cellStart_[c+1]).
    auto spanOf = [&](int t, int c0[3], int c1[3]) {
        for (int d = 0; d < 3; ++d) { c0[d] = coord(tlo_[3 * t + d], d); c1[d] = coord(thi_[3 * t + d], d); }
        return long(c1[0] - c0[0] + 1) * (c1[1] - c0[1] + 1) * (c1[2] - c0[2] + 1);
    };
    for (int t = 0; t < triCount_; ++t) {
        if (!triActive_[t]) continue;
        int c0[3], c1[3];
        if (spanOf(t, c0, c1) > 8) { overflow_.push_back(t); continue; }
        for (int z = c0[2]; z <= c1[2]; ++z)
            for (int y = c0[1]; y <= c1[1]; ++y)
                for (int x = c0[0]; x <= c1[0]; ++x)
                    ++cellStart_[(z * ny_ + y) * nx_ + x + 1];
    }
    for (size_t c = 0; c < ncells; ++c) cellStart_[c + 1] += cellStart_[c];
    const size_t total = size_t(cellStart_[ncells]);
    if (entryTri_.size() < total) entryTri_.resize(total);
    if (cellFill_.size() < ncells) cellFill_.resize(ncells);
    std::copy(cellStart_.begin(), cellStart_.begin() + ncells, cellFill_.begin());
    for (int t = 0; t < triCount_; ++t) {
        if (!triActive_[t]) continue;
        int c0[3], c1[3];
        if (spanOf(t, c0, c1) > 8) continue;
        for (int z = c0[2]; z <= c1[2]; ++z)
            for (int y = c0[1]; y <= c1[1]; ++y)
                for (int x = c0[0]; x <= c1[0]; ++x) {
                    const int ci = (z * ny_ + y) * nx_ + x;
                    entryTri_[cellFill_[ci]++] = t;
                }
    }

    if (triPos_.size() < size_t(triCount_) * 9) { triPos_.resize(size_t(triCount_) * 9); triN_.resize(size_t(triCount_) * 3); }
    for (int t = 0; t < triCount_; ++t) {
        for (int k = 0; k < 3; ++k) {
            const int v = tris_[3 * t + k];
            triPos_[9 * t + 3 * k] = px[v];
            triPos_[9 * t + 3 * k + 1] = py[v];
            triPos_[9 * t + 3 * k + 2] = pz[v];
        }
        const float* A = &triPos_[9 * t];
        const float e1[3] = {A[3] - A[0], A[4] - A[1], A[5] - A[2]};
        const float e2[3] = {A[6] - A[0], A[7] - A[1], A[8] - A[2]};
        triN_[3 * t] = e1[1] * e2[2] - e1[2] * e2[1];
        triN_[3 * t + 1] = e1[2] * e2[0] - e1[0] * e2[2];
        triN_[3 * t + 2] = e1[0] * e2[1] - e1[1] * e2[0];
    }

}

bool ClothUntangler::detect(const float* px, const float* py, const float* pz) {
    pierces_.clear();
    std::fill(edgePierced_.begin(), edgePierced_.end(), uint8_t(0));
    std::fill(fracLo_.begin(), fracLo_.end(), 1.0f);
    std::fill(fracHi_.begin(), fracHi_.end(), 0.0f);
    if (triCount_ == 0 || vertexCount_ == 0) return false;
    buildGrid(px, py, pz);

    auto testTri = [&](int e, int t) {
        const int a = edgeA_[e], b = edgeB_[e];
        const int* tv = &tris_[3 * t];
        if (sharesVertex(tv, a, b)) return;
        const float* A = &triPos_[9 * t];
        const float* N = &triN_[3 * t];
        const float dp = N[0] * (px[a] - A[0]) + N[1] * (py[a] - A[1]) + N[2] * (pz[a] - A[2]);
        const float dq = N[0] * (px[b] - A[0]) + N[1] * (py[b] - A[1]) + N[2] * (pz[b] - A[2]);
        if (dp == 0.0f || dq == 0.0f) return;
        if ((dp > 0.0f) == (dq > 0.0f)) return;
        double tt = 0.0;
        if (!pierce(load(px, py, pz, a), load(px, py, pz, b), load(px, py, pz, tv[0]),
                    load(px, py, pz, tv[1]), load(px, py, pz, tv[2]), tt))
            return;
        pierces_.push_back({e, t, float(tt)});
        edgePierced_[e] = 1;
    };

    auto coord = [&](double v, int d) {
        int c = int(std::floor((v - gmin_[d]) / cell_));
        const int lim = d == 0 ? nx_ : (d == 1 ? ny_ : nz_);
        return std::max(0, std::min(c, lim - 1));
    };
    const size_t ne = edgeA_.size();
    for (size_t e = 0; e < ne; ++e) {
        const int a = edgeA_[e], b = edgeB_[e];
        if (!finiteVertex(px, py, pz, a) || !finiteVertex(px, py, pz, b)) continue;
        ++stampId_;
        if (stampId_ == 0x7fffffff) { std::fill(stamp_.begin(), stamp_.end(), 0); stampId_ = 1; }
        int c0[3], c1[3];
        const double pa[3] = {px[a], py[a], pz[a]}, pb[3] = {px[b], py[b], pz[b]};
        for (int d = 0; d < 3; ++d) {
            c0[d] = coord(std::min(pa[d], pb[d]), d);
            c1[d] = coord(std::max(pa[d], pb[d]), d);
        }
        const long span = long(c1[0] - c0[0] + 1) * (c1[1] - c0[1] + 1) * (c1[2] - c0[2] + 1);
        if (span > 64) {
            for (int t = 0; t < triCount_; ++t) if (triActive_[t]) testTri(int(e), t);
            continue;
        }
        for (int z = c0[2]; z <= c1[2]; ++z)
            for (int y = c0[1]; y <= c1[1]; ++y)
                for (int x = c0[0]; x <= c1[0]; ++x) {
                    const int ci = (z * ny_ + y) * nx_ + x;
                    for (int it = cellStart_[ci]; it < cellStart_[ci + 1]; ++it) {
                        const int t = entryTri_[it];
                        if (stamp_[t] == stampId_) continue;
                        stamp_[t] = stampId_;
                        testTri(int(e), t);
                    }
                }
        for (int t : overflow_) {
            if (stamp_[t] == stampId_) continue;
            stamp_[t] = stampId_;
            testTri(int(e), t);
        }
    }
    if (pierces_.empty()) return false;

    // Record crossing fractions of the pierced triangles' own edges as well: the cut
    // crosses the edges of both triangles of an intersecting pair.
    const size_t np = pierces_.size();
    for (size_t i = 0; i < np; ++i) {
        const Pierce pc = pierces_[i];
        const int* tv = &tris_[3 * pc.tri];
        const V3 a = load(px, py, pz, tv[0]), b = load(px, py, pz, tv[1]), c = load(px, py, pz, tv[2]);
        const V3 n = cross(b - a, c - a);
        for (int k = 0; k < 3; ++k) {
            const int u = tv[k], v = tv[(k + 1) % 3];
            const int e = triEdges_[3 * pc.tri + k];
            if (e < 0) continue;
            const V3 pu = load(px, py, pz, u), pv = load(px, py, pz, v);
            const double du = dot(n, pu - a), dv = dot(n, pv - a);
            // Does triangle edge (u,v) cross the plane of the edge's triangle? Use the
            // edge's incident triangle plane instead.
            (void)du; (void)dv;
            const int et = edgeTri_[pc.edge];
            if (et < 0) continue;
            const V3 ea = load(px, py, pz, tris_[3 * et]), eb = load(px, py, pz, tris_[3 * et + 1]), ec = load(px, py, pz, tris_[3 * et + 2]);
            const V3 en = cross(eb - ea, ec - ea);
            const double hu = dot(en, pu - ea), hv = dot(en, pv - ea);
            if (hu == 0.0 || hv == 0.0 || (hu > 0.0) == (hv > 0.0)) continue;
            // intersection must lie inside the edge's triangle
            const double s = hu / (hu - hv);
            const V3 h{pu.x + (pv.x - pu.x) * s, pu.y + (pv.y - pu.y) * s, pu.z + (pv.z - pu.z) * s};
            const double q0 = dot(en, cross(eb - ea, h - ea));
            const double q1 = dot(en, cross(ec - eb, h - eb));
            const double q2 = dot(en, cross(ea - ec, h - ec));
            if (!((q0 > 0 && q1 > 0 && q2 > 0) || (q0 < 0 && q1 < 0 && q2 < 0))) continue;
            // also the crossing point must be inside triangle pc.tri
            const double r0 = dot(n, cross(b - a, h - a));
            const double r1 = dot(n, cross(c - b, h - b));
            const double r2 = dot(n, cross(a - c, h - c));
            if (!((r0 >= 0 && r1 >= 0 && r2 >= 0) || (r0 <= 0 && r1 <= 0 && r2 <= 0))) continue;
            const float f = u < v ? float(s) : float(1.0 - s);
            edgePierced_[e] = 1;
            fracLo_[e] = std::min(fracLo_[e], f);
            fracHi_[e] = std::max(fracHi_[e], f);
        }
        // fraction on the pierced edge itself
        const int e = pc.edge;
        fracLo_[e] = std::min(fracLo_[e], pc.frac);
        fracHi_[e] = std::max(fracHi_[e], pc.frac);
    }
    return true;
}

void ClothUntangler::partition() {
    for (int i = 0; i < vertexCount_; ++i) { parent_[i] = i; compSize_[i] = 1; }
    const size_t ne = edgeA_.size();
    for (size_t e = 0; e < ne; ++e) {
        if (edgePierced_[e]) continue;
        int a = find(edgeA_[e]), b = find(edgeB_[e]);
        if (a == b) continue;
        if (compSize_[a] < compSize_[b]) std::swap(a, b);
        parent_[b] = a;
        compSize_[a] += compSize_[b];
    }
}

void ClothUntangler::computeAreas() {
    std::fill(compArea_.begin(), compArea_.end(), 0.0);
    auto fractions = [&](int u, int v, double& nearU, double& farU) {
        // fractions measured from u
        int a = std::min(u, v), b = std::max(u, v);
        // find edge id
        int e = -1;
        for (int q = vertEdgeOff_[u]; q < vertEdgeOff_[u + 1]; ++q) {
            const int ee = vertEdges_[q];
            if ((edgeA_[ee] == a && edgeB_[ee] == b)) { e = ee; break; }
        }
        if (e < 0 || !edgePierced_[e] || fracLo_[e] > fracHi_[e]) { nearU = 1.0; farU = 1.0; return; }
        if (u < v) { nearU = fracLo_[e]; farU = fracHi_[e]; }
        else { nearU = 1.0 - fracHi_[e]; farU = 1.0 - fracLo_[e]; }
    };
    for (int t = 0; t < triCount_; ++t) {
        int i = tris_[3 * t], j = tris_[3 * t + 1], k = tris_[3 * t + 2];
        const double a = restArea_[t];
        const int ri = find(i), rj = find(j), rk = find(k);
        if (ri == rj && ri == rk) { compArea_[ri] += a; continue; }
        if (ri == rj) std::swap(i, k);
        else if (ri == rk) std::swap(i, j);
        if (find(j) == find(k)) {
            double nearJ, farJ, nearK, farK;
            fractions(i, j, nearJ, farJ);
            fractions(i, k, nearK, farK);
            compArea_[find(i)] += nearJ * nearK * a;
            compArea_[find(j)] += (1.0 - farJ * farK) * a;
        } else {
            compArea_[find(i)] += a / 3.0;
            compArea_[find(j)] += a / 3.0;
            compArea_[find(k)] += a / 3.0;
        }
    }
}

int ClothUntangler::project(float* px, float* py, float* pz, const float* invMass) {
    std::fill(dispX_.begin(), dispX_.end(), 0.0f);
    std::fill(dispY_.begin(), dispY_.end(), 0.0f);
    std::fill(dispZ_.begin(), dispZ_.end(), 0.0f);
    std::vector<uint8_t>& acc = moved_; // reused as "has accumulated displacement" within this pass
    std::fill(acc.begin(), acc.end(), uint8_t(0));

    const double gap = std::max(0.0, double(params_.gapRatio)) * meanEdge_;
    const double maxStep = std::max(0.01, double(params_.maxStepRatio)) * meanEdge_;
    double totalArea = 0.0;
    for (int t = 0; t < triCount_; ++t) totalArea += restArea_[t];

    auto addDisp = [&](int v, double dx, double dy, double dz) {
        if (invMass && !(invMass[v] > 0.0f)) return;
        if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz)) return;
        if (!acc[v]) { dispX_[v] = dispY_[v] = dispZ_[v] = 0.0f; acc[v] = 1; }
        // keep the largest correction per axis direction by replacement if larger magnitude
        auto keep = [](float& cur, double nw) { if (std::fabs(nw) > std::fabs(double(cur))) cur = float(nw); };
        keep(dispX_[v], dx); keep(dispY_[v], dy); keep(dispZ_[v], dz);
    };

    // Side of vertex relative to plane of triangle t. Returns signed distance.
    auto planeOf = [&](int t, V3& n, V3& o, bool& ok) {
        o = load(px, py, pz, tris_[3 * t]);
        const V3 b = load(px, py, pz, tris_[3 * t + 1]);
        const V3 c = load(px, py, pz, tris_[3 * t + 2]);
        n = cross(b - o, c - o);
        const double l = std::sqrt(dot(n, n));
        ok = l > 1e-20 && std::isfinite(l);
        if (ok) { n.x /= l; n.y /= l; n.z /= l; }
    };

    // Largest component = the main sheet. Smaller components are candidate pockets.
    int largest = 0;
    for (int w = 1; w < vertexCount_; ++w)
        if (compArea_[find(w)] > compArea_[find(largest)]) largest = w;
    const int largestRoot = vertexCount_ ? find(largest) : 0;
    const double smallLimit = double(params_.pocketAreaRatio) * std::max(totalArea, 1e-30);
    auto isSmall = [&](int root) { return root != largestRoot && compArea_[root] <= smallLimit; };
    auto triRoot = [&](int t) {
        int best = find(tris_[3 * t]);
        for (int k = 1; k < 3; ++k) {
            const int r = find(tris_[3 * t + k]);
            if (isSmall(r) && (!isSmall(best) || compArea_[r] < compArea_[best])) best = r;
        }
        return best;
    };
    std::fill(pulled_.begin(), pulled_.end(), 0.0);
    for (size_t e = 0; e < edgeA_.size(); ++e) {
        if (!edgePierced_[e]) continue;
        const int a = edgeA_[e], b = edgeB_[e];
        const int ra = find(a), rb = find(b);
        if (ra == rb) continue;
        const V3 d = load(px, py, pz, b) - load(px, py, pz, a);
        const double len = std::sqrt(dot(d, d));
        if (!std::isfinite(len)) continue;
        if (isSmall(ra) && rb == largestRoot) pulled_[ra] += len;
        if (isSmall(rb) && ra == largestRoot) pulled_[rb] += len;
    }
    auto movable = [&](int v) { return !invMass || invMass[v] > 0.0f; };

    for (const Pierce& pc : pierces_) {
        const int u = edgeA_[pc.edge], v = edgeB_[pc.edge];
        const int ru = find(u), rv = find(v);
        V3 n, o; bool ok;
        planeOf(pc.tri, n, o, ok);
        if (!ok) continue;
        const double hu = dot(n, load(px, py, pz, u) - o);
        const double hv = dot(n, load(px, py, pz, v) - o);

        if (ru == rv) {
            // The cut does not separate the sheet: shorter correction. Move the endpoint
            // closer to the plane across to the other endpoint's side.
            const int pe = std::fabs(hu) <= std::fabs(hv) ? u : v;
            const int oe = pe == u ? v : u;
            const double hp = pe == u ? hu : hv;
            const double ho = oe == u ? hu : hv;
            if (ho == 0.0 || !movable(pe)) continue;
            const double ts = ho > 0.0 ? 1.0 : -1.0;
            double delta = ts * gap - hp;
            if (std::fabs(delta) > maxStep) delta = std::copysign(maxStep, delta);
            addDisp(pe, n.x * delta, n.y * delta, n.z * delta);
            continue;
        }

        const int smallEnd = compArea_[ru] <= compArea_[rv] ? u : v;
        const int otherEnd = smallEnd == u ? v : u;
        const int edgeRoot = find(smallEnd);
        const int tRoot = triRoot(pc.tri);
        // Two isolated regions can face each other across the intersection contour.
        // Only the smaller of them is the tangled pocket; the plane used for the push
        // must belong to the other layer, i.e. the piercing edge must be on the pocket.
        if (isSmall(edgeRoot) && isSmall(tRoot) && tRoot != edgeRoot) {
            // Areas of the two facing regions can be nearly equal. The tangled pocket is
            // the region pulled away from the sheet it is attached to: compare the length
            // of the pierced edges that join each region to the main sheet.
            if (pulled_[tRoot] > pulled_[edgeRoot] ||
                (pulled_[tRoot] == pulled_[edgeRoot] && compArea_[tRoot] < compArea_[edgeRoot]))
                continue;
        }
        const int pocketRoot = edgeRoot;
        if (!isSmall(pocketRoot)) continue;
        const double ho = otherEnd == u ? hu : hv;
        if (ho == 0.0) continue;
        const double targetSign = ho > 0.0 ? 1.0 : -1.0;

        bool anyMovable = false;
        for (int w = 0; w < vertexCount_ && !anyMovable; ++w)
            if (find(w) == pocketRoot && movable(w)) anyMovable = true;

        if (anyMovable) {
            for (int w = 0; w < vertexCount_; ++w) {
                if (find(w) != pocketRoot || !movable(w)) continue;
                if (!finiteVertex(px, py, pz, w)) continue;
                const double h = dot(n, load(px, py, pz, w) - o);
                if (targetSign > 0.0 ? h >= gap : h <= -gap) continue;
                double delta = targetSign * gap - h;
                if (std::fabs(delta) > maxStep) delta = std::copysign(maxStep, delta);
                addDisp(w, n.x * delta, n.y * delta, n.z * delta);
            }
        } else {
            // Pocket fully pinned: move free vertices of the pierced triangle instead.
            const double hp = smallEnd == u ? hu : hv;
            double sh = hp - targetSign * gap;
            if (std::fabs(sh) > maxStep) sh = std::copysign(maxStep, sh);
            for (int k = 0; k < 3; ++k) {
                const int w = tris_[3 * pc.tri + k];
                addDisp(w, n.x * sh, n.y * sh, n.z * sh);
            }
        }
    }

    int movedCount = 0;
    for (int w = 0; w < vertexCount_; ++w) {
        if (!acc[w]) continue;
        if (invMass && !(invMass[w] > 0.0f)) continue;
        px[w] += dispX_[w];
        py[w] += dispY_[w];
        pz[w] += dispZ_[w];
        ++movedCount;
    }
    return movedCount;
}

void ClothUntangler::relax(float* px, float* py, float* pz, const float* invMass) {
    const int iters = std::max(0, params_.relaxIterations);
    const double strength = std::min(1.0, std::max(0.0, double(params_.relaxStrength)));
    if (iters == 0 || strength == 0.0) return;
    const size_t ne = edgeA_.size();
    for (int it = 0; it < iters; ++it) {
        for (size_t e = 0; e < ne; ++e) {
            const int i = edgeA_[e], j = edgeB_[e];
            // Only relax edges touching a vertex moved by untangling, to avoid changing the rest of the cloth.
            if (!moved_[i] && !moved_[j]) continue;
            const double wi = invMass ? std::max(0.0f, invMass[i]) : 1.0;
            const double wj = invMass ? std::max(0.0f, invMass[j]) : 1.0;
            if (!(wi + wj > 0.0)) continue;
            const V3 d = load(px, py, pz, j) - load(px, py, pz, i);
            const double len = std::sqrt(dot(d, d));
            if (!(len > 1e-12) || !std::isfinite(len)) continue;
            const V3 r = load(restX_.data(), restY_.data(), restZ_.data(), j) - load(restX_.data(), restY_.data(), restZ_.data(), i);
            const double rest = std::sqrt(dot(r, r));
            // Only pull back stretched edges; compression is left to the solver.
            if (!(len > rest) || !(rest > 0.0)) continue;
            const double corr = strength * (len - rest) / (wi + wj);
            const double sx = d.x / len * corr, sy = d.y / len * corr, sz = d.z / len * corr;
            if (wi > 0.0) { px[i] += float(sx * wi); py[i] += float(sy * wi); pz[i] += float(sz * wi); }
            if (wj > 0.0) { px[j] -= float(sx * wj); py[j] -= float(sy * wj); pz[j] -= float(sz * wj); }
        }
    }
}

ClothUntangleStats ClothUntangler::resolve(float* px, float* py, float* pz, const float* invMass,
                                           float* prevX, float* prevY, float* prevZ) {
    ClothUntangleStats st;
    if (!built() || !px || !py || !pz) { last_ = st; return st; }
    const int passes = std::max(1, params_.maxPasses);
    std::fill(moved_.begin(), moved_.end(), uint8_t(0));

    for (int pass = 0; pass < passes; ++pass) {
        if (!detect(px, py, pz)) break;
        if (pass == 0) {
            st.piercingCount = static_cast<int>(pierces_.size());
            st.didTrigger = true;
            std::copy(px, px + vertexCount_, startX_.begin());
            std::copy(py, py + vertexCount_, startY_.begin());
            std::copy(pz, pz + vertexCount_, startZ_.begin());
        }
        partition();
        computeAreas();

        // project() uses moved_ as its per-pass accumulator; remember vertices moved so far.
        accum_.assign(moved_.begin(), moved_.end());
        project(px, py, pz, invMass);
        for (int w = 0; w < vertexCount_; ++w)
            if (moved_[w]) accum_[w] = 1;
        moved_.swap(accum_);
        relax(px, py, pz, invMass);
        ++st.passes;
    }
    if (st.didTrigger) {
        st.remainingPiercings = detect(px, py, pz) ? static_cast<int>(pierces_.size()) : 0;
        int cnt = 0;
        for (int w = 0; w < vertexCount_; ++w) {
            const bool changed = px[w] != startX_[w] || py[w] != startY_[w] || pz[w] != startZ_[w];
            if (!changed) continue;
            ++cnt;
            if (prevX) prevX[w] += px[w] - startX_[w];
            if (prevY) prevY[w] += py[w] - startY_[w];
            if (prevZ) prevZ[w] += pz[w] - startZ_[w];
        }
        st.untangledVertices = cnt;
    }
    last_ = st;
    return st;
}

int ClothUntangler::countPiercings(const float* px, const float* py, const float* pz) {
    if (!built() || !px || !py || !pz) return 0;
    return detect(px, py, pz) ? static_cast<int>(pierces_.size()) : 0;
}

} // namespace mphys
