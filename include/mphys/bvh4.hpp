#pragma once

// 4-wide BVH over boxes (Bvh4) and triangles (TriangleBvh4), a watertight ray/triangle
// test and an exact ray/capsule test.
//
// Bvh4 knows only boxes. A callback tests the primitive inside, so one type serves mesh
// instances, fibres and SDF objects: run rayCapsule() in the callback. TriangleBvh4 holds
// the triangles as well and tests four of them at once.
//
// Queries run on the calling thread and allocate nothing. Trees and hits have the same
// bits for any thread count of the build and on every supported CPU.
//
// Ported from symplect3d (https://github.com/tuzuminami/symplect3d), PR #120
// (commits dced834 / 8b54fc5), src/bvh.rs.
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

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#include "mphys/det_simd.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace mphys {

// Single-precision 3-vector, as in the reference (glam Vec3).
struct BvhVec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr BvhVec3() = default;
    constexpr BvhVec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    static constexpr BvhVec3 splat(float s) { return {s, s, s}; }

    constexpr float operator[](int axis) const { return axis == 0 ? x : (axis == 1 ? y : z); }
    float& operator[](int axis) { return axis == 0 ? x : (axis == 1 ? y : z); }

    constexpr BvhVec3 operator+(const BvhVec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    constexpr BvhVec3 operator-(const BvhVec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    constexpr BvhVec3 operator-() const { return {-x, -y, -z}; }
    constexpr BvhVec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    constexpr bool operator==(const BvhVec3& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct BvhRay {
    BvhVec3 origin;
    BvhVec3 dir;

    constexpr BvhRay() = default;
    constexpr BvhRay(BvhVec3 o, BvhVec3 d) : origin(o), dir(d) {}
    // Use the negative Z axis if the supplied direction cannot be normalized.
    static BvhRay make(BvhVec3 origin, BvhVec3 dir);
    BvhVec3 at(float t) const { return origin + dir * t; }
};

struct BvhAabb {
    BvhVec3 min;
    BvhVec3 max;

    constexpr BvhAabb() = default;
    constexpr BvhAabb(BvhVec3 lo, BvhVec3 hi) : min(lo), max(hi) {}

    // Slab ray-AABB intersection returning the entry and exit distances, or nothing.
    std::optional<std::pair<float, float>> intersect(const BvhRay& ray, float tMin, float tMax) const;
};

// Distance at which the ray enters a box, 0 from inside; nothing if missed or at tMax.
std::optional<float> bvhBoxEntry(const BvhRay& ray, const BvhAabb& box, float tMax);

// Four boxes in lanes, by axis. An unused lane has its minimum at infinity and its maximum
// at minus infinity, which no ray enters. Two cache lines, 64-byte aligned.
struct alignas(64) Bvh4Node {
    float min[3][4];
    float max[3][4];
    // Another node, always a later one, or a leaf if it has the bit 1 << 31.
    std::uint32_t links[4];
    std::uint32_t pad[4];
};
static_assert(sizeof(Bvh4Node) == 128, "a BVH4 node fills two cache lines");

// Four triangles in lanes: corner, axis, lane.
struct Bvh4TriangleBlock {
    float corners[3][3][4];
    std::uint32_t indices[4];
};

struct Bvh4Hit {
    float t = 0.0f;
    std::uint32_t index = 0;
};

template <class T>
struct Bvh4PayloadHit {
    float t = 0.0f;
    std::uint32_t index = 0;
    T payload{};
};

struct Bvh4TriangleHit {
    float t = 0.0f;
    std::uint32_t triangle = 0;
    float u = 0.0f;  // weight of the second corner
    float v = 0.0f;  // weight of the third corner
};

struct Bvh4CapsuleHit {
    float t = 0.0f;
    BvhVec3 normal;
};

// ---------------------------------------------------------------------------
// Bvh4: a tree of boxes with four children per node. It holds box indices, not primitives.
// ---------------------------------------------------------------------------
class Bvh4 {
public:
    static constexpr std::uint32_t kLevels = 21;
    static constexpr std::size_t kStack = 3 * (kLevels - 1) + 4;

    Bvh4() = default;

    // Builds the tree on the calling thread. Boxes must be finite with min <= max, and there
    // may be at most 2^31 of them. Returns false and leaves an empty tree otherwise.
    bool build(const BvhAabb* boxes, std::size_t count) { return build(boxes, count, 1); }
    // Builds the same tree, bit for bit, on 'threads' threads (including the caller).
    bool build(const BvhAabb* boxes, std::size_t count, int threads);
    bool build(const std::vector<BvhAabb>& boxes, int threads = 1) {
        return build(boxes.data(), boxes.size(), threads);
    }

    // Moves the tree to new boxes of the same primitives, in the same order. Allocates
    // nothing. Another number of boxes, or an invalid box, returns false and leaves the
    // tree as it was.
    bool refit(const BvhAabb* boxes, std::size_t count);
    bool refit(const std::vector<BvhAabb>& boxes) { return refit(boxes.data(), boxes.size()); }

    // The nearest hit with 0 <= t < tMax, as distance and box index. Equal distances
    // resolve to the lower index.
    //
    // test(index, limit) returns the distance along the ray to the primitive of that box,
    // or nothing (std::optional<float>). It may skip anything at limit or beyond, and limit
    // still admits a tie with the best hit so far.
    template <class Test>
    std::optional<Bvh4Hit> closest(const BvhRay& ray, float tMax, Test&& test) const {
        std::optional<Bvh4Hit> best;
        float limit = tMax;
        walk(true, ray, tMax, [&](std::uint32_t index) -> std::optional<float> {
            std::optional<float> t = test(index, limit);
            if (t) offer(best, limit, *t, index, tMax);
            return limit;
        });
        return best;
    }

    // closest() for a test that returns more than the distance, such as the weights of
    // rayTriangle() or the normal of rayCapsule(). test returns
    // std::optional<std::pair<float, T>>; the result is std::optional<Bvh4PayloadHit<T>>.
    template <class Test>
    auto closestWith(const BvhRay& ray, float tMax, Test&& test) const
        -> std::optional<Bvh4PayloadHit<typename std::decay_t<decltype(*test(std::uint32_t(0), 0.0f))>::second_type>> {
        using Payload = typename std::decay_t<decltype(*test(std::uint32_t(0), 0.0f))>::second_type;
        std::optional<Bvh4PayloadHit<Payload>> best;
        float limit = tMax;
        walk(true, ray, tMax, [&](std::uint32_t index) -> std::optional<float> {
            auto r = test(index, limit);
            if (r) {
                const float t = r->first;
                const bool better = !best || t < best->t || (t == best->t && index < best->index);
                if (t >= 0.0f && t < tMax && better) {
                    Bvh4PayloadHit<Payload> h;
                    h.t = t;
                    h.index = index;
                    h.payload = r->second;
                    best = h;
                    const float up = nextUpNonNegative(t);
                    limit = up < tMax ? up : tMax;
                }
            }
            return limit;
        });
        return best;
    }

    // True as soon as test(index, tMax) returns true for a box the ray enters before tMax.
    template <class Test>
    bool any(const BvhRay& ray, float tMax, Test&& test) const {
        bool found = false;
        walk(false, ray, tMax, [&](std::uint32_t index) -> std::optional<float> {
            found = test(index, tMax);
            if (found) return std::nullopt;
            return tMax;
        });
        return found;
    }

    std::size_t boxCount() const { return boxes_; }
    std::size_t nodeCount() const { return nodes_.size(); }
    const std::vector<Bvh4Node>& nodes() const { return nodes_; }
    // Levels of nodes on the longest root-to-leaf path (0 for an empty tree).
    std::uint32_t depth() const;
    // FNV-1a over the node bytes and the box count.
    std::uint64_t stateHash() const;

    static float nextUpNonNegative(float t);

    // Visits the leaves the ray enters. visit(leaf) returns the distance up to which boxes
    // still matter, or nothing to stop.
    template <class Visit>
    void walk(bool sort, const BvhRay& ray, float tMax, Visit&& visit) const {
        using V = std::decay_t<Visit>;
        auto trampoline = [](void* ctx, std::uint32_t leaf, float* limit) -> bool {
            std::optional<float> next = (*static_cast<V*>(ctx))(leaf);
            if (!next) return false;
            *limit = *next;
            return true;
        };
        walkRaw(nodes_.data(), nodes_.size(), sort, ray, tMax, static_cast<void*>(&visit), trampoline);
    }

    using VisitFn = bool (*)(void*, std::uint32_t, float*);
    static void walkRaw(const Bvh4Node* nodes, std::size_t count, bool sort, const BvhRay& ray, float tMax,
                        void* ctx, VisitFn visit);

private:
    static void offer(std::optional<Bvh4Hit>& best, float& limit, float t, std::uint32_t index, float tMax);

    std::vector<Bvh4Node> nodes_;
    std::size_t boxes_ = 0;
};

// ---------------------------------------------------------------------------
// TriangleBvh4: a Bvh4 over the triangles of a mesh, with their corners in its leaves.
// ---------------------------------------------------------------------------
class TriangleBvh4 {
public:
    TriangleBvh4() = default;

    // A triangle holds three indices into positions. Out-of-range indices, non-finite
    // corners or more than 2^31 triangles fail and leave an empty tree.
    bool build(const BvhVec3* positions, std::size_t positionCount, const std::uint32_t* triangles,
               std::size_t triangleCount, int threads = 1);
    bool build(const std::vector<BvhVec3>& positions, const std::vector<std::array<std::uint32_t, 3>>& triangles,
               int threads = 1) {
        return build(positions.data(), positions.size(), triangles.empty() ? nullptr : triangles[0].data(),
                     triangles.size(), threads);
    }

    // Moves the tree to new positions of the same triangles. Allocates nothing.
    bool refit(const BvhVec3* positions, std::size_t positionCount, const std::uint32_t* triangles,
               std::size_t triangleCount);
    bool refit(const std::vector<BvhVec3>& positions, const std::vector<std::array<std::uint32_t, 3>>& triangles) {
        return refit(positions.data(), positions.size(), triangles.empty() ? nullptr : triangles[0].data(),
                     triangles.size());
    }

    // Nearest hit with 0 < t < tMax. Equal distances resolve to the lower index.
    std::optional<Bvh4TriangleHit> closest(const BvhRay& ray, float tMax) const;
    // True if the ray hits any triangle with 0 < t < tMax.
    bool any(const BvhRay& ray, float tMax) const;

    std::size_t triangleCount() const { return triangles_.size(); }
    std::size_t nodeCount() const { return nodes_.size(); }
    const std::vector<Bvh4Node>& nodes() const { return nodes_; }
    const std::vector<Bvh4TriangleBlock>& blocks() const { return blocks_; }
    std::uint32_t depth() const;
    std::uint64_t stateHash() const;

private:
    std::vector<Bvh4Node> nodes_;
    std::vector<Bvh4TriangleBlock> blocks_;
    std::vector<std::array<std::uint32_t, 3>> triangles_;
    std::size_t positionCount_ = 0;
};

// Ray and triangle test without gaps at shared edges and vertices (Woop, Benthin and Wald,
// 2013). Returns t and the weights (u, v) of b and c. Both sides are hit, 0 < t < tMax.
std::optional<std::tuple<float, float, float>> rayTriangle(const BvhRay& ray, float tMax, BvhVec3 a, BvhVec3 b,
                                                           BvhVec3 c);

// Where a ray first crosses the surface of the capsule (points within radius of segment ab).
// Computed in double with a cross-product discriminant. Both sides are hit, 0 < t < tMax.
std::optional<Bvh4CapsuleHit> rayCapsule(const BvhRay& ray, float tMax, BvhVec3 a, BvhVec3 b, float radius);

// The box of a capsule, rounded outward.
BvhAabb capsuleBox(BvhVec3 a, BvhVec3 b, float radius);

}  // namespace mphys
