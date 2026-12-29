#pragma once

// Triangle meshes of open sheets: deterministic vertex welding, edge topology report
// (boundary, non-manifold and reversed edges), closedness and signed-volume checks, and
// thinShell(): a closed double-sided shell of an open single-layer sheet with a flat rim
// along every boundary edge. Works directly on the S13 ClothMesh + ClothWeave export of
// BandedClothSim, keeping fabric UVs and orthogonal warp tangents on both faces.
//
// Ported from symplect3d (https://github.com/tuzuminami/symplect3d), PR #125
// (merge 087ccbc), src/mesh.rs.
//
// MIT License
//
// Copyright (c) 2026 tuzumi minami
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Design guarantees:
//   - Pure C++17, zero third-party dependencies.
//   - Output and scratch buffers are caller-owned and reused: once they have grown to the
//     size of the mesh, thinShell() and the checks perform 0 heap allocations.
//   - Deterministic ordering: welding sorts by the bits of the position (with -0.0 turned
//     into +0.0), rim edges are emitted in triangle/side order.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "mphys/banded_xpbd.hpp"

namespace mphys {

// Read-only view of a triangle mesh. Attribute arrays are null when absent.
struct SurfaceMeshView {
    std::size_t vertexCount = 0;
    const float* px = nullptr;
    const float* py = nullptr;
    const float* pz = nullptr;
    std::size_t triangleCount = 0;          // number of triangles
    const std::uint32_t* triangles = nullptr;  // 3 indices per triangle
    const float* nx = nullptr;  // optional normals (all three or none)
    const float* ny = nullptr;
    const float* nz = nullptr;
    const float* u = nullptr;   // optional UVs (both or none)
    const float* v = nullptr;
    const float* tx = nullptr;  // optional tangents (all three or none)
    const float* ty = nullptr;
    const float* tz = nullptr;
};

// View of an S13 refined cloth mesh, optionally with its weave (UVs and warp tangents).
SurfaceMeshView clothSurfaceView(const ClothMesh& mesh, const ClothWeave* weave = nullptr);

// How the edges of a mesh join. Vertices at the same position count as one.
struct EdgeReport {
    std::size_t boundary = 0;     // edges of one triangle only
    std::size_t nonManifold = 0;  // edges of more than two triangles
    std::size_t misoriented = 0;  // edges of two triangles that run along them the same way
    bool closed() const { return boundary == 0 && nonManifold == 0 && misoriented == 0; }
};

// Reusable scratch for welding, edge sorting and shell construction.
struct MeshTopologyScratch {
    std::vector<std::uint32_t> order;
    std::vector<std::uint32_t> weldIds;
    std::vector<std::uint64_t> sides;  // packed (min, max, forward, side number)
    std::vector<std::uint32_t> rim;
    std::vector<std::uint32_t> sources;
    std::vector<double> sumX, sumY, sumZ;
    std::vector<std::uint8_t> used;
    std::size_t weldedCount = 0;
};

// Output of thinShell(). Arrays are reused between calls.
struct ThinShellMesh {
    std::vector<float> px, py, pz;
    std::vector<std::uint32_t> triangles;  // 3 indices per triangle
    std::vector<float> nx, ny, nz;         // empty if the input had no normals
    std::vector<float> u, v;               // empty if the input had no UVs
    std::vector<float> tx, ty, tz;         // empty if the input had no tangents
    // Layout: [0, n) outer face, [n, 2n) inner face (reversed winding), then 4 rim
    // vertices per boundary edge in rim order.
    std::size_t sourceVertexCount = 0;
    std::size_t sourceTriangleCount = 0;
    std::size_t rimEdges = 0;
    float thickness = 0.0f;

    std::size_t vertexCount() const { return px.size(); }
    std::size_t triangleCount() const { return triangles.size() / 3; }
    SurfaceMeshView view() const;
    std::uint64_t stateHash() const;
};

enum class ThinShellStatus {
    Ok = 0,
    InvalidInput,        // bad sizes, index out of range, non-finite position
    InvalidThickness,    // thickness not finite and positive
    NotOrientedSheet,    // non-manifold or reversed edge
    CancellingNormals,   // the triangles at a used vertex cancel
    DegenerateTriangle,  // a shell triangle has no area (e.g. thickness too small)
};

// Deterministic welding: weldIds[i] is the same for all vertices at the same position.
// Returns the number of welded vertices.
std::size_t weldVertices(const SurfaceMeshView& mesh, MeshTopologyScratch& scratch);

// Counts edges that keep the mesh from being closed and consistently oriented.
EdgeReport analyzeEdges(const SurfaceMeshView& mesh, MeshTopologyScratch& scratch);

// Volume inside a closed mesh, negative if the triangles face inward (meaningless if open).
double signedVolume(const SurfaceMeshView& mesh);

struct ClosedMeshReport {
    EdgeReport edges;
    double signedVolume = 0.0;
    bool finite = true;
    bool closed() const { return finite && edges.closed(); }
};

// Closedness (0 boundary, 0 non-manifold, 0 reversed edges) and signed volume.
ClosedMeshReport validateClosedMesh(const SurfaceMeshView& mesh, MeshTopologyScratch& scratch);

// Closed double-sided shell of an open sheet, 'thickness' m thick around it. Vertices move
// half the thickness along the mean area-weighted face normal of the triangles at their
// welded position, to both sides. A flat rim joins the two faces along every boundary edge.
// Normals of the inner face are turned around; rim vertices get zero normals. UVs and
// tangents carry over to both faces and the rim.
ThinShellStatus thinShell(const SurfaceMeshView& sheet, float thickness, ThinShellMesh& out,
                          MeshTopologyScratch& scratch);

}  // namespace mphys
