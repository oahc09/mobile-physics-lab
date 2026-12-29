#pragma once

// Tessendorf open-water spectrum summed by an FFT on periodic tiles, with the horizontal
// "choppy" shift that sharpens crests, and the wave mesh whose analytic normals carry the
// Jacobian of the horizontal map (normal.y). Vertices whose Jacobian falls below a fold
// limit are returned as spray / foam seeds, sorted by increasing Jacobian.
//
// Ported from symplect3d (https://github.com/tuzuminami/symplect3d), PR #125
// (merge 087ccbc), src/sea.rs and src/mesh.rs (wave_mesh).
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
//   - init() pre-allocates every spectrum, FFT and mesh buffer. evaluate(),
//     evaluateChoppy() and buildWaveMesh() perform 0 heap allocations.
//   - Two real fields share one complex FFT (dual-real packing): height with slope x,
//     slope z with the mixed derivative; the same for each horizontal shift.
//   - Deterministic: phases use the portable sin of det_simd; results do not depend on
//     evaluation order in time. stateHash() hashes the raw IEEE-754 bits of the frames.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mphys {

// Waves around one wavelength. Their variance is log-normal in the wavenumber.
struct SeaWaveBand {
    float wavelength = 8.0f;  // dominant wavelength in m
    float rms = 0.1f;         // standard deviation of the elevation in m
    float width = 0.3f;       // standard deviation of ln k
    float directionX = 1.0f;  // travel direction over the xz plane, any length but zero
    float directionZ = 0.0f;
    float spread = 6.0f;      // exponent s of cos^2s(angle / 2); 0 spreads to all sides
};

// One periodic square of water.
struct SeaTileDesc {
    int texels = 64;    // samples along an edge, a power of two from 4
    float edge = 61.0f; // edge length and period in m, 1e-3 .. 1e6
};

// Largest number of texels of all tiles together.
constexpr std::size_t kSeaMaxTexels = std::size_t{1} << 22;
// Largest number of grid cells of a wave mesh.
constexpr std::size_t kMaxWaveCells = std::size_t{1} << 22;
// Largest number of spray points a wave mesh returns.
constexpr std::size_t kMaxSpray = std::size_t{1} << 16;

// One point of a choppy frame. The water at rest above (x, z) moves to
// (x, z) + c * shift at the height 'height', where c is the choppiness.
struct ChoppySeaSample {
    float height = 0.0f;
    float slopeX = 0.0f, slopeZ = 0.0f;
    float shiftX = 0.0f, shiftZ = 0.0f;
    // Derivatives of both parts of the shift along x and along z.
    float shiftDxX = 0.0f, shiftDxZ = 0.0f;
    float shiftDzX = 0.0f, shiftDzZ = 0.0f;
};

class TessendorfSea {
public:
    TessendorfSea() = default;

    // Tiles go from the longest edge to the shortest; each carries its own range of
    // wavelengths. depth may be infinite. Returns false (and leaves the sea empty) for
    // invalid input: no tile or band, texels not a power of two from 4, more than 2^22
    // texels, edges out of range or not decreasing, depth <= 0 or NaN, bands out of range
    // or with a wavelength the tiles cannot hold.
    bool init(const SeaTileDesc* tiles, std::size_t tileCount, const SeaWaveBand* bands,
              std::size_t bandCount, float depth, std::uint32_t seed);

    int tileCount() const { return static_cast<int>(tiles_.size()); }
    int tileTexels(int tile) const;

    // Evaluates the height surface t seconds after the start (height, slope x, slope z and
    // mixed derivative at every texel). Returns false for a non-finite t.
    bool evaluate(float t);
    // The same with the horizontal shift and its derivatives. The height has the bits of
    // evaluate().
    bool evaluateChoppy(float t);
    bool hasFrame() const { return hasFrame_; }
    bool hasChoppy() const { return hasChoppy_; }
    float time() const { return time_; }

    // Elevation in m, summed over the tiles. NaN for a coordinate that is not finite.
    float height(float x, float z) const;
    // Derivatives of height() along x and z. Zero for a non-finite coordinate.
    void slope(float x, float z, float& dx, float& dz) const;
    // No point of the surface lies further than this above or below zero.
    float maxHeight() const { return maxHeight_; }
    // Height, shift and derivatives of the water at rest above (x, z). Needs hasChoppy().
    ChoppySeaSample sampleChoppy(float x, float z) const;

    // Raw bits of the evaluated tiles (and the shifts when choppy), time and bounds.
    std::uint64_t stateHash() const;

    // Read-only access to the nodes of a tile: 4 floats per texel (value, d/dx, d/dz,
    // d2/dxdz), rows along x. field 0 = height, 1 = shift x, 2 = shift z.
    const float* tileNodes(int tile, int field) const;

private:
    struct Tile {
        int n = 0;
        float edge = 0.0f;
        double step = 0.0;
        // Per texel: along.re, along.im, against.re, against.im.
        std::vector<float> start;
        std::vector<double> omega;
        // Nodes: height, shift x, shift z; 4 floats each.
        std::vector<float> nodes[3];
        std::vector<float> twiddle;  // 2 * (n / 2)
        std::vector<float> across;   // 1 - kx
    };

    void spectrum(Tile& tile, double t, std::vector<float>& height, std::vector<float>& steep) const;
    void shiftSpectrum(const Tile& tile, const std::vector<float>& height,
                       std::vector<float> out[4]) const;
    void toTile(Tile& tile, std::vector<float>& first, std::vector<float>& second,
                std::vector<float>& nodes);
    float tileBound(const Tile& tile) const;
    bool evaluateImpl(float t, bool choppy);

    std::vector<Tile> tiles_;
    // Scratch, sized to the largest tile.
    std::vector<float> scratchA_, scratchB_, fftScratch_, lineScratch_, fftPing_;
    std::vector<float> shiftBuf_[4];
    bool hasFrame_ = false;
    bool hasChoppy_ = false;
    float time_ = 0.0f;
    float maxHeight_ = 0.0f;
};

// What buildWaveMesh samples.
struct WaveGrid {
    float originX = 0.0f, originZ = 0.0f;  // lowest x and z of the water at rest, m
    float sizeX = 10.0f, sizeZ = 10.0f;    // extent along x and z, m
    int cellsX = 64, cellsZ = 64;          // cells along x and z, at most 2^22 together
    // Scale of the horizontal shift from 0 to 4. 0 is the height field; near 1 the
    // steepest crests of a rough sea fold over.
    float choppiness = 0.8f;
    // Vertices with a Jacobian below this seed spray points. 0 marks only folds.
    float foldJacobian = 0.3f;
    std::size_t maxSpray = 1024;  // at most kMaxSpray
};

// A vertex where the water piles up or folds over, as a seed for spray or foam.
struct SprayPoint {
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    // Unit normal of the surface there.
    float nx = 0.0f, ny = 1.0f, nz = 0.0f;
    float jacobian = 1.0f;
    std::uint32_t vertex = 0;  // index of the grid vertex
};

// The surface of choppy waves on a regular grid. Arrays are reused between builds.
struct WaveMesh {
    int columns = 0, rows = 0;  // vertices per row (cellsX + 1) and rows (cellsZ + 1)
    std::vector<float> px, py, pz;
    std::vector<float> nx, ny, nz;  // unit upward normals (analytic, from the tangents)
    std::vector<float> tx, ty, tz;  // unit tangents along x
    std::vector<float> u, v;        // texture coordinates from 0 to 1
    // Upward triangles, 3 indices each. Triangles that fold to no area are left out.
    std::vector<std::uint32_t> triangles;
    // Jacobian of the horizontal map at every vertex, row by row along x. 1 on flat water,
    // small in crests, negative where the surface folded.
    std::vector<float> jacobians;
    // Points with the smallest Jacobian below the fold limit, smallest first; ties by
    // vertex index.
    std::vector<SprayPoint> spray;
    std::size_t folding = 0;          // vertices below the fold limit
    std::size_t culledTriangles = 0;  // degenerate triangles left out
    std::vector<std::uint32_t> foldScratch;

    std::uint64_t stateHash() const;
};

// Moves a regular grid of water at rest to where the choppy frame puts it. Returns false
// and leaves 'out' unchanged for a sea without a choppy frame, a grid out of range, or a
// non-finite surface. Reuses the capacity of 'out'.
bool buildWaveMesh(const TessendorfSea& sea, const WaveGrid& grid, WaveMesh& out);

}  // namespace mphys
