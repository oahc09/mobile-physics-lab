// Vertex welding, edge topology, closedness / signed volume and thin-shell rim generation.
// Ported from symplect3d PR #125 (087ccbc), src/mesh.rs. MIT License,
// Copyright (c) 2026 tuzumi minami; see include/mphys/thin_shell_mesh.hpp.

#include "mphys/thin_shell_mesh.hpp"

#include "mphys/snapshot.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace mphys {
namespace {

constexpr float kMaxCoordinate = 1e18f;

bool finitePos(float v) { return std::isfinite(v) && std::fabs(v) <= kMaxCoordinate; }

bool validView(const SurfaceMeshView& m) {
    if (m.vertexCount > 0 && (!m.px || !m.py || !m.pz)) return false;
    if (m.triangleCount > 0 && !m.triangles) return false;
    if (m.vertexCount > 0xffffffffull || m.triangleCount > 0x3fffffffull) return false;
    for (std::size_t i = 0; i < m.vertexCount; ++i)
        if (!finitePos(m.px[i]) || !finitePos(m.py[i]) || !finitePos(m.pz[i])) return false;
    for (std::size_t t = 0; t < 3 * m.triangleCount; ++t)
        if (m.triangles[t] >= m.vertexCount) return false;
    return true;
}

bool faceHasArea(const float* px, const float* py, const float* pz, std::uint32_t a, std::uint32_t b,
                 std::uint32_t c) {
    const double ax = px[a], ay = py[a], az = pz[a];
    const double abx = px[b] - ax, aby = py[b] - ay, abz = pz[b] - az;
    const double acx = px[c] - ax, acy = py[c] - ay, acz = pz[c] - az;
    const double cx = aby * acz - abz * acy;
    const double cy = abz * acx - abx * acz;
    const double cz = abx * acy - aby * acx;
    const double area2 = cx * cx + cy * cy + cz * cz;
    return area2 > 1e-14 * (abx * abx + aby * aby + abz * abz) * (acx * acx + acy * acy + acz * acz);
}

struct Key {
    std::uint32_t b[3];
    bool operator==(const Key& o) const { return b[0] == o.b[0] && b[1] == o.b[1] && b[2] == o.b[2]; }
    bool operator<(const Key& o) const {
        for (int i = 0; i < 3; ++i)
            if (b[i] != o.b[i]) return b[i] < o.b[i];
        return false;
    }
};

Key keyOf(const SurfaceMeshView& m, std::uint32_t i) {
    Key k;
    const float p[3] = {m.px[i] + 0.0f, m.py[i] + 0.0f, m.pz[i] + 0.0f};
    std::memcpy(k.b, p, sizeof(p));
    return k;
}

// Sides packed as two uint64 words: (lo << 32 | hi) and (forward << 32 | side number).

void buildSides(const SurfaceMeshView& m, MeshTopologyScratch& s) {
    const std::size_t count = 3 * m.triangleCount;
    s.sides.resize(2 * count);
    for (std::size_t t = 0; t < m.triangleCount; ++t) {
        for (int side = 0; side < 3; ++side) {
            const std::uint32_t a = s.weldIds[m.triangles[3 * t + side]];
            const std::uint32_t b = s.weldIds[m.triangles[3 * t + (side + 1) % 3]];
            const std::size_t k = 3 * t + static_cast<std::size_t>(side);
            s.sides[2 * k] = (static_cast<std::uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
            s.sides[2 * k + 1] = (static_cast<std::uint64_t>(a < b ? 1u : 0u) << 32) |
                                 static_cast<std::uint32_t>(k);
        }
    }
    // Sort pairs.
    struct Pair { std::uint64_t a, b; };
    Pair* p = reinterpret_cast<Pair*>(s.sides.data());
    std::sort(p, p + count, [](const Pair& x, const Pair& y) {
        return x.a != y.a ? x.a < y.a : x.b < y.b;
    });
}

inline std::uint64_t endsAt(const MeshTopologyScratch& s, std::size_t at) { return s.sides[2 * at]; }
inline bool forwardAt(const MeshTopologyScratch& s, std::size_t at) { return (s.sides[2 * at + 1] >> 32) != 0; }
inline std::uint32_t numberAt(const MeshTopologyScratch& s, std::size_t at) {
    return static_cast<std::uint32_t>(s.sides[2 * at + 1]);
}

EdgeReport reportFromSides(const MeshTopologyScratch& s, std::size_t count) {
    EdgeReport r;
    std::size_t at = 0;
    while (at < count) {
        std::size_t end = at + 1;
        while (end < count && endsAt(s, end) == endsAt(s, at)) ++end;
        const std::size_t n = end - at;
        if (n == 1) ++r.boundary;
        else if (n == 2) r.misoriented += forwardAt(s, at) == forwardAt(s, at + 1) ? 1 : 0;
        else ++r.nonManifold;
        at = end;
    }
    return r;
}

}  // namespace

SurfaceMeshView clothSurfaceView(const ClothMesh& mesh, const ClothWeave* weave) {
    SurfaceMeshView v;
    v.vertexCount = mesh.px.size();
    v.px = mesh.px.data();
    v.py = mesh.py.data();
    v.pz = mesh.pz.data();
    v.triangleCount = mesh.triangles.size() / 3;
    v.triangles = mesh.triangles.data();
    if (v.vertexCount > 0 && mesh.nx.size() == v.vertexCount && mesh.ny.size() == v.vertexCount &&
        mesh.nz.size() == v.vertexCount) {
        v.nx = mesh.nx.data();
        v.ny = mesh.ny.data();
        v.nz = mesh.nz.data();
    }
    if (weave && v.vertexCount > 0 && weave->u.size() == v.vertexCount && weave->v.size() == v.vertexCount) {
        v.u = weave->u.data();
        v.v = weave->v.data();
        if (weave->tx.size() == v.vertexCount && weave->ty.size() == v.vertexCount &&
            weave->tz.size() == v.vertexCount) {
            v.tx = weave->tx.data();
            v.ty = weave->ty.data();
            v.tz = weave->tz.data();
        }
    }
    return v;
}

SurfaceMeshView ThinShellMesh::view() const {
    SurfaceMeshView v;
    v.vertexCount = px.size();
    v.px = px.data();
    v.py = py.data();
    v.pz = pz.data();
    v.triangleCount = triangles.size() / 3;
    v.triangles = triangles.data();
    if (!nx.empty()) {
        v.nx = nx.data();
        v.ny = ny.data();
        v.nz = nz.data();
    }
    if (!u.empty()) {
        v.u = u.data();
        v.v = this->v.data();
    }
    if (!tx.empty()) {
        v.tx = tx.data();
        v.ty = ty.data();
        v.tz = tz.data();
    }
    return v;
}

std::uint64_t ThinShellMesh::stateHash() const {
    std::uint64_t h = kFnv1a64Offset;
    for (const auto* v : {&px, &py, &pz, &nx, &ny, &nz, &u, &this->v, &tx, &ty, &tz})
        hashBytes(h, v->data(), v->size() * sizeof(float));
    hashBytes(h, triangles.data(), triangles.size() * sizeof(std::uint32_t));
    hashU64(h, sourceVertexCount);
    hashU64(h, sourceTriangleCount);
    hashU64(h, rimEdges);
    hashF32(h, thickness);
    return h;
}

std::size_t weldVertices(const SurfaceMeshView& mesh, MeshTopologyScratch& scratch) {
    const std::size_t n = mesh.vertexCount;
    scratch.order.resize(n);
    scratch.weldIds.resize(n);
    for (std::size_t i = 0; i < n; ++i) scratch.order[i] = static_cast<std::uint32_t>(i);
    std::sort(scratch.order.begin(), scratch.order.end(), [&](std::uint32_t a, std::uint32_t b) {
        const Key ka = keyOf(mesh, a), kb = keyOf(mesh, b);
        if (ka < kb) return true;
        if (kb < ka) return false;
        return a < b;
    });
    std::size_t count = 0;
    for (std::size_t at = 0; at < n; ++at) {
        const std::uint32_t i = scratch.order[at];
        if (at == 0 || !(keyOf(mesh, scratch.order[at - 1]) == keyOf(mesh, i))) ++count;
        scratch.weldIds[i] = static_cast<std::uint32_t>(count - 1);
    }
    scratch.weldedCount = count;
    return count;
}

EdgeReport analyzeEdges(const SurfaceMeshView& mesh, MeshTopologyScratch& scratch) {
    if (!validView(mesh)) return EdgeReport{};
    weldVertices(mesh, scratch);
    buildSides(mesh, scratch);
    return reportFromSides(scratch, 3 * mesh.triangleCount);
}

double signedVolume(const SurfaceMeshView& mesh) {
    if (!validView(mesh) || mesh.vertexCount == 0) return 0.0;
    const double ox = mesh.px[0], oy = mesh.py[0], oz = mesh.pz[0];
    double six = 0.0;
    for (std::size_t t = 0; t < mesh.triangleCount; ++t) {
        const std::uint32_t ia = mesh.triangles[3 * t], ib = mesh.triangles[3 * t + 1],
                            ic = mesh.triangles[3 * t + 2];
        const double ax = mesh.px[ia] - ox, ay = mesh.py[ia] - oy, az = mesh.pz[ia] - oz;
        const double bx = mesh.px[ib] - ox, by = mesh.py[ib] - oy, bz = mesh.pz[ib] - oz;
        const double cx = mesh.px[ic] - ox, cy = mesh.py[ic] - oy, cz = mesh.pz[ic] - oz;
        const double kx = by * cz - bz * cy;
        const double ky = bz * cx - bx * cz;
        const double kz = bx * cy - by * cx;
        six += ax * kx + ay * ky + az * kz;
    }
    return six / 6.0;
}

ClosedMeshReport validateClosedMesh(const SurfaceMeshView& mesh, MeshTopologyScratch& scratch) {
    ClosedMeshReport r;
    r.finite = validView(mesh);
    if (!r.finite) return r;
    r.edges = analyzeEdges(mesh, scratch);
    r.signedVolume = signedVolume(mesh);
    return r;
}

ThinShellStatus thinShell(const SurfaceMeshView& sheet, float thickness, ThinShellMesh& out,
                          MeshTopologyScratch& scratch) {
    if (!validView(sheet)) return ThinShellStatus::InvalidInput;
    if (!(std::isfinite(thickness) && thickness > 0.0f)) return ThinShellStatus::InvalidThickness;
    const std::size_t n = sheet.vertexCount;
    const std::size_t welded = weldVertices(sheet, scratch);
    buildSides(sheet, scratch);
    const EdgeReport report = reportFromSides(scratch, 3 * sheet.triangleCount);
    if (report.nonManifold > 0 || report.misoriented > 0) return ThinShellStatus::NotOrientedSheet;

    scratch.used.assign(n, 0);
    scratch.sumX.assign(welded, 0.0);
    scratch.sumY.assign(welded, 0.0);
    scratch.sumZ.assign(welded, 0.0);
    for (std::size_t t = 0; t < sheet.triangleCount; ++t) {
        const std::uint32_t ia = sheet.triangles[3 * t], ib = sheet.triangles[3 * t + 1],
                            ic = sheet.triangles[3 * t + 2];
        const double abx = double(sheet.px[ib]) - sheet.px[ia], aby = double(sheet.py[ib]) - sheet.py[ia],
                     abz = double(sheet.pz[ib]) - sheet.pz[ia];
        const double acx = double(sheet.px[ic]) - sheet.px[ia], acy = double(sheet.py[ic]) - sheet.py[ia],
                     acz = double(sheet.pz[ic]) - sheet.pz[ia];
        const double cx = aby * acz - abz * acy;
        const double cy = abz * acx - abx * acz;
        const double cz = abx * acy - aby * acx;
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t i = sheet.triangles[3 * t + k];
            const std::uint32_t w = scratch.weldIds[i];
            scratch.sumX[w] += cx;
            scratch.sumY[w] += cy;
            scratch.sumZ[w] += cz;
            scratch.used[i] = 1;
        }
    }

    // Boundary sides, in side-number order.
    const std::size_t sideCount = 3 * sheet.triangleCount;
    scratch.rim.clear();
    for (std::size_t at = 0; at < sideCount; ++at) {
        const bool prevSame = at > 0 && endsAt(scratch, at - 1) == endsAt(scratch, at);
        const bool nextSame = at + 1 < sideCount && endsAt(scratch, at + 1) == endsAt(scratch, at);
        if (!prevSame && !nextSame) scratch.rim.push_back(numberAt(scratch, at));
    }
    std::sort(scratch.rim.begin(), scratch.rim.end());
    const std::size_t rimCount = scratch.rim.size();

    const std::size_t outVerts = 2 * n + 4 * rimCount;
    if (outVerts > 0xffffffffull) return ThinShellStatus::InvalidInput;

    // Compute into temporaries? Write directly, but failure after writing changes out.
    // Validate cancelling normals before writing.
    std::vector<float> dirX, dirY, dirZ;  // would allocate; store directions in scratch sums normalized
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t w = scratch.weldIds[i];
        const double sx = scratch.sumX[w], sy = scratch.sumY[w], sz = scratch.sumZ[w];
        const double len = std::sqrt(sx * sx + sy * sy + sz * sz);
        if (!(len > 0.0) && scratch.used[i]) return ThinShellStatus::CancellingNormals;
    }
    (void)dirX; (void)dirY; (void)dirZ;

    out.px.resize(outVerts);
    out.py.resize(outVerts);
    out.pz.resize(outVerts);
    auto offset = [&](std::size_t i, double side, float& x, float& y, float& z) {
        const std::uint32_t w = scratch.weldIds[i];
        const double sx = scratch.sumX[w], sy = scratch.sumY[w], sz = scratch.sumZ[w];
        const double len = std::sqrt(sx * sx + sy * sy + sz * sz);
        double wx = 0, wy = 0, wz = 0;
        if (len > 0.0) {
            wx = sx / len;
            wy = sy / len;
            wz = sz / len;
        }
        const float px = sheet.px[i] + 0.0f, py = sheet.py[i] + 0.0f, pz = sheet.pz[i] + 0.0f;
        x = px + static_cast<float>(wx) * static_cast<float>(side * thickness);
        y = py + static_cast<float>(wy) * static_cast<float>(side * thickness);
        z = pz + static_cast<float>(wz) * static_cast<float>(side * thickness);
    };
    for (std::size_t i = 0; i < n; ++i) offset(i, 0.5, out.px[i], out.py[i], out.pz[i]);
    for (std::size_t i = 0; i < n; ++i) offset(i, -0.5, out.px[n + i], out.py[n + i], out.pz[n + i]);

    out.triangles.clear();
    out.triangles.reserve(3 * (2 * sheet.triangleCount + 2 * rimCount));
    for (std::size_t t = 0; t < 3 * sheet.triangleCount; ++t) out.triangles.push_back(sheet.triangles[t]);
    const std::uint32_t inner = static_cast<std::uint32_t>(n);
    for (std::size_t t = 0; t < sheet.triangleCount; ++t) {
        out.triangles.push_back(sheet.triangles[3 * t] + inner);
        out.triangles.push_back(sheet.triangles[3 * t + 2] + inner);
        out.triangles.push_back(sheet.triangles[3 * t + 1] + inner);
    }

    scratch.sources.resize(2 * n);
    for (std::size_t i = 0; i < 2 * n; ++i) scratch.sources[i] = static_cast<std::uint32_t>(i);
    for (std::uint32_t side : scratch.rim) {
        const std::size_t t = side / 3, k = side % 3;
        const std::uint32_t a = sheet.triangles[3 * t + k];
        const std::uint32_t b = sheet.triangles[3 * t + (k + 1) % 3];
        const std::uint32_t first = static_cast<std::uint32_t>(scratch.sources.size());
        const std::uint32_t src[4] = {a, b, a + inner, b + inner};
        for (std::uint32_t s : src) {
            scratch.sources.push_back(s);
            const std::size_t at = scratch.sources.size() - 1;
            out.px[at] = out.px[s];
            out.py[at] = out.py[s];
            out.pz[at] = out.pz[s];
        }
        out.triangles.push_back(first + 1);
        out.triangles.push_back(first + 0);
        out.triangles.push_back(first + 2);
        out.triangles.push_back(first + 1);
        out.triangles.push_back(first + 2);
        out.triangles.push_back(first + 3);
    }

    for (std::size_t t = 0; t < out.triangles.size() / 3; ++t) {
        if (!faceHasArea(out.px.data(), out.py.data(), out.pz.data(), out.triangles[3 * t],
                         out.triangles[3 * t + 1], out.triangles[3 * t + 2]))
            return ThinShellStatus::DegenerateTriangle;
    }

    const bool hasN = sheet.nx && sheet.ny && sheet.nz;
    const bool hasUV = sheet.u && sheet.v;
    const bool hasT = sheet.tx && sheet.ty && sheet.tz;
    auto clearAttr = [](std::vector<float>& a) { a.clear(); };
    if (hasN) {
        out.nx.resize(outVerts);
        out.ny.resize(outVerts);
        out.nz.resize(outVerts);
        for (std::size_t at = 0; at < outVerts; ++at) {
            const std::uint32_t source = scratch.sources[at] % static_cast<std::uint32_t>(n ? n : 1);
            float x = sheet.nx[source], y = sheet.ny[source], z = sheet.nz[source];
            const float len = std::sqrt(x * x + y * y + z * z);
            if (len > 0.0f && std::isfinite(len)) {
                x /= len; y /= len; z /= len;
            } else {
                x = y = z = 0.0f;
            }
            if (at >= 2 * n) {
                x = y = z = 0.0f;
            } else if (at >= n) {
                x = -x; y = -y; z = -z;
            }
            out.nx[at] = x;
            out.ny[at] = y;
            out.nz[at] = z;
        }
    } else {
        clearAttr(out.nx); clearAttr(out.ny); clearAttr(out.nz);
    }
    if (hasUV) {
        out.u.resize(outVerts);
        out.v.resize(outVerts);
        for (std::size_t at = 0; at < outVerts; ++at) {
            const std::uint32_t source = scratch.sources[at] % static_cast<std::uint32_t>(n ? n : 1);
            out.u[at] = sheet.u[source];
            out.v[at] = sheet.v[source];
        }
    } else {
        clearAttr(out.u); clearAttr(out.v);
    }
    if (hasT) {
        out.tx.resize(outVerts);
        out.ty.resize(outVerts);
        out.tz.resize(outVerts);
        for (std::size_t at = 0; at < outVerts; ++at) {
            const std::uint32_t source = scratch.sources[at] % static_cast<std::uint32_t>(n ? n : 1);
            float x = sheet.tx[source], y = sheet.ty[source], z = sheet.tz[source];
            const float len = std::sqrt(x * x + y * y + z * z);
            if (len > 0.0f && std::isfinite(len)) {
                x /= len; y /= len; z /= len;
            } else {
                x = y = z = 0.0f;
            }
            out.tx[at] = x;
            out.ty[at] = y;
            out.tz[at] = z;
        }
    } else {
        clearAttr(out.tx); clearAttr(out.ty); clearAttr(out.tz);
    }

    out.sourceVertexCount = n;
    out.sourceTriangleCount = sheet.triangleCount;
    out.rimEdges = rimCount;
    out.thickness = thickness;
    return ThinShellStatus::Ok;
}

}  // namespace mphys
