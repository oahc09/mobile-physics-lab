// S14 tests: 4-wide BVH4, deterministic parallel SAH build, zero-alloc refit, watertight
// triangle BVH and exact ray-capsule. Ported from symplect3d tests/bvh.rs (PR #120).
// MIT License, Copyright (c) 2026 tuzumi minami.
#include "../tools/alloc_counter.hpp"

#include "mphys/bvh4.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace mphys;

namespace {
int gPass = 0, gTotal = 0;
void check(const char* name, bool ok, const std::string& detail = "") {
    ++gTotal;
    if (ok) ++gPass;
    std::printf("  [%s] %s", ok ? "PASS" : "FAIL", name);
    if (!detail.empty()) std::printf(" | %s", detail.c_str());
    std::printf("\n");
}
std::string fmt(const char* f, double v) {
    char b[96];
    std::snprintf(b, sizeof(b), f, v);
    return b;
}
constexpr float kInf = std::numeric_limits<float>::infinity();
const float kNaN = std::numeric_limits<float>::quiet_NaN();

struct Random {
    std::uint64_t s;
    float unit() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return float(s >> 40) / float(std::uint64_t(1) << 24);
    }
    BvhVec3 point(float half) {
        BvhVec3 p(unit(), unit(), unit());
        return p * (2.0f * half) - BvhVec3::splat(half);
    }
};

BvhVec3 vmin(BvhVec3 a, BvhVec3 b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
BvhVec3 vmax(BvhVec3 a, BvhVec3 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
BvhVec3 vabs(BvhVec3 a) { return {std::fabs(a.x), std::fabs(a.y), std::fabs(a.z)}; }
float vlen(BvhVec3 a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }
BvhVec3 lerp(BvhVec3 a, BvhVec3 b, float t) { return a + (b - a) * t; }
std::uint32_t bits(float f) {
    std::uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}
bool sameBits(float a, float b) { return bits(a) == bits(b); }

using Hit = std::optional<Bvh4Hit>;
bool sameHit(const Hit& a, const Hit& b) {
    if (a.has_value() != b.has_value()) return false;
    return !a || (sameBits(a->t, b->t) && a->index == b->index);
}

template <class Test>
Hit brute(std::size_t count, float tMax, Test&& test) {
    Hit best;
    for (std::uint32_t i = 0; i < count; ++i) {
        auto t = test(i);
        if (t && *t >= 0.0f && *t < tMax && (!best || *t < best->t)) best = Bvh4Hit{*t, i};
    }
    return best;
}

std::vector<BvhAabb> latticeBoxes(Random& r, std::size_t count) {
    std::vector<BvhAabb> boxes;
    auto snap = [](BvhVec3 v) {
        return BvhVec3(std::round(v.x * 4.0f), std::round(v.y * 4.0f), std::round(v.z * 4.0f)) * 0.25f;
    };
    for (std::size_t i = 0; i < count; ++i) {
        BvhVec3 mn = snap(r.point(8.0f));
        BvhVec3 size = snap(vabs(r.point(0.5f)));
        if (i % 5 == 0) size[int(i % 3)] = 0.0f;
        boxes.push_back({mn, mn + size});
    }
    for (std::size_t i = 3; i < count; i += 3) boxes[i] = boxes[std::size_t(r.unit() * float(i))];
    return boxes;
}

BvhVec3 snapTo(BvhVec3 v) {
    return BvhVec3(std::round(v.x * 4.0f), std::round(v.y * 4.0f), std::round(v.z * 4.0f)) * 0.25f;
}

std::vector<BvhRay> rays(Random& r, const std::vector<BvhAabb>& boxes, std::size_t count) {
    std::vector<BvhRay> out;
    for (std::size_t i = 0; i < count; ++i) {
        const BvhAabb& b = boxes[std::size_t(r.unit() * float(boxes.size()))];
        BvhVec3 inside = lerp(b.min, b.max, r.unit());
        BvhVec3 origin;
        switch (i % 4) {
            case 0: origin = r.point(12.0f); break;
            case 1: origin = inside; break;
            case 2: origin = {b.min.x, inside.y, inside.z}; break;
            default: origin = snapTo(r.point(12.0f)); break;
        }
        BvhVec3 dir = r.point(1.0f);
        if (i % 3 == 0) {
            dir = {};
            dir[int(i % 9 / 3)] = i % 2 == 0 ? 1.0f : -1.0f;
        } else if (i % 7 == 0) {
            dir[int(i % 3)] = i % 2 == 0 ? 0.0f : -0.0f;
        }
        out.push_back(BvhRay::make(origin, dir));
    }
    return out;
}


using Tri = std::array<BvhVec3, 3>;
std::vector<Tri> triangleSoup(Random& r, std::size_t count) {
    std::vector<Tri> out;
    for (std::size_t i = 0; i < count; ++i) {
        BvhVec3 a = r.point(5.0f);
        out.push_back({a, a + r.point(0.6f), a + r.point(0.6f)});
    }
    return out;
}
std::vector<BvhAabb> boxesOf(const std::vector<Tri>& tris) {
    std::vector<BvhAabb> out;
    for (auto& t : tris) out.push_back({vmin(t[0], vmin(t[1], t[2])), vmax(t[0], vmax(t[1], t[2]))});
    return out;
}
void meshOf(const std::vector<Tri>& tris, std::vector<BvhVec3>& pos, std::vector<std::array<std::uint32_t, 3>>& idx) {
    pos.clear();
    idx.clear();
    for (std::uint32_t i = 0; i < tris.size(); ++i) {
        for (int k = 0; k < 3; ++k) pos.push_back(tris[i][k]);
        idx.push_back({3 * i, 3 * i + 1, 3 * i + 2});
    }
}

using TriHit = std::optional<Bvh4TriangleHit>;
bool sameTri(const TriHit& a, const TriHit& b) {
    if (a.has_value() != b.has_value()) return false;
    return !a || (sameBits(a->t, b->t) && a->triangle == b->triangle && sameBits(a->u, b->u) && sameBits(a->v, b->v));
}
TriHit bruteTriangles(const BvhRay& ray, float tMax, const std::vector<Tri>& tris) {
    TriHit best;
    for (std::uint32_t i = 0; i < tris.size(); ++i) {
        auto h = rayTriangle(ray, tMax, tris[i][0], tris[i][1], tris[i][2]);
        if (!h) continue;
        float t = std::get<0>(*h);
        if (t >= 0.0f && t < tMax && (!best || t < best->t)) best = Bvh4TriangleHit{t, i, std::get<1>(*h), std::get<2>(*h)};
    }
    return best;
}

// Structural checks: children after parents, depth, every leaf once.
bool structureOk(const std::vector<Bvh4Node>& nodes, std::size_t leaves, std::uint32_t& depthOut) {
    if (nodes.empty()) {
        depthOut = 0;
        return leaves == 0;
    }
    std::vector<int> seen(leaves, 0);
    bool ok = true;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> stack{{0, 1}};
    std::uint32_t depth = 0;
    while (!stack.empty()) {
        auto [at, d] = stack.back();
        stack.pop_back();
        depth = std::max(depth, d);
        int children = 0;
        for (int l = 0; l < 4; ++l) {
            std::uint32_t link = nodes[at].links[l];
            if (link == 0) continue;
            ++children;
            if (link & 0x80000000u) {
                std::uint32_t leaf = link & 0x7fffffffu;
                if (leaf >= leaves) ok = false;
                else seen[leaf]++;
            } else {
                if (link <= at || link >= nodes.size()) ok = false;
                else stack.push_back({link, d + 1});
            }
        }
        if (children == 0) ok = false;
    }
    for (int s : seen)
        if (s != 1) ok = false;
    depthOut = depth;
    return ok;
}
}  // namespace

namespace {

void testBoxes() {
    std::printf("-- Bvh4 vs brute force over boxes --\n");
    Random random{1};
    for (std::size_t count : {std::size_t(1), std::size_t(4), std::size_t(5), std::size_t(37), std::size_t(600)}) {
        auto boxes = latticeBoxes(random, count);
        Bvh4 tree;
        bool built = tree.build(boxes);
        int mismatch = 0, hits = 0, ties = 0;
        auto rs = rays(random, boxes, 1500);
        for (std::size_t i = 0; i < rs.size(); ++i) {
            const BvhRay& ray = rs[i];
            float tMax = i % 2 == 0 ? 100.0f : 3.0f;
            auto test = [&](std::uint32_t p, float) { return bvhBoxEntry(ray, boxes[p], tMax); };
            Hit expected = brute(count, tMax, [&](std::uint32_t p) { return bvhBoxEntry(ray, boxes[p], tMax); });
            Hit found = tree.closest(ray, tMax, test);
            if (!sameHit(found, expected)) ++mismatch;
            bool shadow = tree.any(ray, tMax, [&](std::uint32_t p, float limit) { return bvhBoxEntry(ray, boxes[p], limit).has_value(); });
            if (shadow != expected.has_value()) ++mismatch;
            hits += expected.has_value();
            if (expected) {
                for (std::uint32_t p = expected->index + 1; p < count; ++p) {
                    auto e = bvhBoxEntry(ray, boxes[p], tMax);
                    if (e && sameBits(*e, expected->t)) { ++ties; break; }
                }
            }
        }
        std::uint32_t depth = 0;
        bool st = structureOk(tree.nodes(), count, depth);
        check(("boxes=" + std::to_string(count) + ": closest/any match brute force").c_str(), built && mismatch == 0 && st,
              "mismatch=" + std::to_string(mismatch) + " hits=" + std::to_string(hits) + " ties=" + std::to_string(ties) +
                  " depth=" + std::to_string(depth));
        if (count == 600) check("boxes=600: enough hits and ties", hits > 500 && ties > 100);
    }
}

void testTrianglesAsBoxes() {
    std::printf("-- Bvh4 with rayTriangle callback --\n");
    Random random{2};
    auto tris = triangleSoup(random, 500);
    for (int i = 0; i < 300; ++i) {
        BvhVec3 a = snapTo(random.point(5.0f));
        BvhVec3 e{}, f{};
        e[i % 3] = 0.5f;
        f[(i + 1) % 3] = 0.5f;
        tris.push_back({a, a + e, a + f});
    }
    auto boxes = boxesOf(tris);
    Bvh4 tree;
    tree.build(boxes);
    int mismatch = 0, hits = 0;
    auto rs = rays(random, boxes, 4000);
    for (std::size_t i = 0; i < rs.size(); ++i) {
        const BvhRay& ray = rs[i];
        auto test = [&](std::uint32_t p, float limit) -> std::optional<float> {
            auto h = rayTriangle(ray, limit, tris[p][0], tris[p][1], tris[p][2]);
            if (!h) return std::nullopt;
            return std::get<0>(*h);
        };
        Hit expected = brute(tris.size(), 50.0f, [&](std::uint32_t p) { return test(p, 50.0f); });
        if (!sameHit(tree.closest(ray, 50.0f, test), expected)) ++mismatch;
        if (tree.any(ray, 50.0f, [&](std::uint32_t p, float t) { return test(p, t).has_value(); }) != expected.has_value()) ++mismatch;
        hits += expected.has_value();
    }
    check("triangle soup + axis-aligned triangles: closest/any match brute force", mismatch == 0 && hits > 500,
          "mismatch=" + std::to_string(mismatch) + " hits=" + std::to_string(hits));
}

void testTiesAndRanges() {
    std::printf("-- ties, ranges, invalid input --\n");
    std::vector<BvhAabb> boxes;
    for (int i = 0; i < 108; ++i) {
        int k = i * 41 % 108;
        BvhVec3 mn(float(k % 3), float(k / 3 % 3), 0.0f);
        boxes.push_back({mn, mn + BvhVec3(1, 1, 0)});
    }
    std::vector<BvhAabb> reversed(boxes.rbegin(), boxes.rend());
    bool ok = true;
    for (auto* bs : {&boxes, &reversed}) {
        Bvh4 tree;
        tree.build(*bs);
        for (BvhVec3 target : {BvhVec3(0.5f, 1.5f, 0), BvhVec3(1, 0.5f, 0), BvhVec3(2, 2, 0)}) {
            BvhRay ray = BvhRay::make(target + BvhVec3(0, 0, 3), {0, 0, -1});
            std::uint32_t lowest = 0;
            for (std::uint32_t i = 0; i < bs->size(); ++i) {
                const auto& b = (*bs)[i];
                if (b.min.x <= target.x && b.min.y <= target.y && b.min.z <= target.z && b.max.x >= target.x &&
                    b.max.y >= target.y && b.max.z >= target.z) {
                    lowest = i;
                    break;
                }
            }
            auto hit = tree.closest(ray, 10.0f, [&](std::uint32_t p, float limit) { return bvhBoxEntry(ray, (*bs)[p], limit); });
            if (!hit || hit->t != 3.0f || hit->index != lowest) ok = false;
        }
    }
    check("equal distances go to the lower index in any input order", ok);

    std::vector<BvhAabb> same(40, BvhAabb(BvhVec3::splat(-1), BvhVec3::splat(1)));
    Bvh4 tree;
    tree.build(same);
    BvhRay rx{{}, {1, 0, 0}};
    ok = true;
    for (float bad : {-1.0f, kNaN, 5.0f, kInf})
        if (tree.closest(rx, 5.0f, [&](std::uint32_t, float) { return std::optional<float>(bad); })) ok = false;
    auto z = tree.closest(rx, 5.0f, [&](std::uint32_t, float) { return std::optional<float>(0.0f); });
    if (!z || z->t != 0.0f || z->index != 0) ok = false;
    auto nz = tree.closest(rx, 5.0f, [&](std::uint32_t i, float) { return std::optional<float>(i == 7 ? -0.0f : 1.0f); });
    if (!nz || !std::signbit(nz->t) || nz->index != 7) ok = false;
    check("closest ignores values outside the range and accepts distance zero", ok);

    BvhAabb good{{}, {1, 1, 1}};
    ok = true;
    for (BvhAabb bad : {BvhAabb({1, 1, 1}, {}), BvhAabb({kNaN, kNaN, kNaN}, {1, 1, 1}), BvhAabb({}, BvhVec3::splat(kInf)),
                        BvhAabb({0, 2, 0}, {1, 1, 1})}) {
        Bvh4 t;
        if (t.build(std::vector<BvhAabb>{good, bad}) || t.nodeCount() != 0) ok = false;
    }
    BvhRay ray{{0.5f, 0.5f, 3}, {0, 0, -1}};
    Bvh4 empty;
    ok = ok && empty.build(std::vector<BvhAabb>{});
    if (empty.closest(ray, 10.0f, [&](std::uint32_t, float) { return std::optional<float>(1.0f); })) ok = false;
    if (empty.any(ray, 10.0f, [&](std::uint32_t, float) { return true; })) ok = false;
    Bvh4 one;
    one.build(std::vector<BvhAabb>{good});
    if (!one.any(ray, 10.0f, [&](std::uint32_t, float) { return true; })) ok = false;
    std::vector<std::pair<BvhRay, float>> badRays = {
        {{{kNaN, kNaN, kNaN}, {1, 0, 0}}, 10.0f}, {{{}, {}}, 10.0f}, {{{}, BvhVec3::splat(kInf)}, 10.0f}, {ray, kNaN}, {ray, -1.0f}};
    for (auto& [r, tm] : badRays)
        if (one.any(r, tm, [&](std::uint32_t, float) { return true; })) ok = false;
    check("invalid boxes rejected; empty trees and invalid rays hit nothing", ok);

    // payload and tie limit
    BvhRay rz{{0, 0, 5}, {0, 0, -1}};
    auto name = [&](std::uint32_t i, float) -> std::optional<std::pair<float, int>> {
        return std::make_pair(i % 10 == 3 ? 4.0f : 4.5f, int(i));
    };
    auto ph = tree.closestWith(rz, 9.0f, name);
    ok = ph && ph->t == 4.0f && ph->index == 3 && ph->payload == 3;
    ok = ok && !tree.closestWith(rz, 4.0f, name);
    check("payload of the nearest hit comes back", ok);

    ok = true;
    for (float t : {0.0f, 1e-45f, 4.0f, 1e30f}) {
        std::vector<float> limits;
        auto hit = tree.closest(rx, kInf, [&](std::uint32_t, float limit) -> std::optional<float> {
            limits.push_back(limit);
            if (t < limit) return t;
            return std::nullopt;
        });
        if (!hit || !sameBits(hit->t, t) || hit->index != 0 || limits.size() != 40 || !std::isinf(limits[0])) ok = false;
        float next = Bvh4::nextUpNonNegative(t);
        for (std::size_t i = 1; i < limits.size(); ++i)
            if (!sameBits(limits[i], next)) ok = false;
    }
    check("a tie still passes the limit (limit = next float above t)", ok);
}

void testRounding() {
    std::printf("-- rounding, tiny directions, far boxes --\n");
    Random random{3};
    int lost = 0, total = 0;
    for (float scale : {1e-3f, 1.0f, 1e3f, 1e20f, 1e37f}) {
        for (int i = 0; i < 3000; ++i) {
            BvhVec3 target = random.point(scale);
            BvhVec3 size = vabs(random.point(scale * 1e-3f));
            size[i % 3] = 0.0f;
            BvhAabb flat{target - size, target + size};
            BvhVec3 origin;
            if (i % 2 == 0) origin = random.point(scale);
            else {
                origin = random.point(scale);
                origin[i % 3] = target[i % 3];
            }
            BvhVec3 d = target - origin;
            float l = vlen(d);
            if (!std::isfinite(l) || l == 0.0f) continue;
            BvhRay ray{origin, d};
            Bvh4 tree;
            tree.build(std::vector<BvhAabb>{flat});
            ++total;
            if (!tree.any(ray, 2.0f, [&](std::uint32_t, float) { return true; })) ++lost;
        }
    }
    check("boxes are not lost to rounding (scales 1e-3 .. 1e37)", lost == 0, "lost=" + std::to_string(lost) + "/" + std::to_string(total));

    BvhAabb start{{1e-39f, 0, 0}, {2e-39f, 0, 0}};
    BvhRay tiny{{}, {1e-39f, 0, 0}};
    Bvh4 tt;
    tt.build(std::vector<BvhAabb>{start});
    bool ok = tt.any(tiny, 10.0f, [&](std::uint32_t, float) { return true; });
    auto h = tt.closest(tiny, 10.0f, [&](std::uint32_t, float limit) { return bvhBoxEntry(tiny, start, limit); });
    ok = ok && h && h->t == 1.0f && h->index == 0;
    check("direction 1e-39 still meets its box", ok);

    Random r2{11};
    int miss = 0, cases = 0;
    for (int exponent = 0; exponent < 150; ++exponent) {
        float length = 1.0f;
        for (int k = 0; k < exponent; ++k) length *= 0.5f;
        for (int i = 0; i < 200; ++i) {
            BvhVec3 dir = r2.point(1.0f) * length;
            if (i % 3 > 0) dir[i % 3] *= r2.unit() * 1e-3f;
            if (i % 5 == 0) dir[i % 3] = 0.0f;
            if (dir == BvhVec3{}) continue;
            BvhVec3 origin = i % 2 == 0 ? BvhVec3{} : r2.point(1.0f) * length;
            BvhRay ray{origin, dir};
            BvhVec3 at = origin + dir;
            BvhVec3 size = vabs(dir) * 0.25f;
            BvhAabb target{at - size, at + size};
            BvhVec3 awayC = origin - dir * 3.0f;
            BvhAabb away{awayC - size, awayC + size};
            Bvh4 tree;
            tree.build(std::vector<BvhAabb>{away, target, away});
            bool seen = false;
            tree.any(ray, 2.0f, [&](std::uint32_t p, float) {
                seen |= p == 1;
                return false;
            });
            auto near = tree.closest(ray, 2.0f, [&](std::uint32_t p, float) -> std::optional<float> {
                if (p == 1) return 1.0f;
                return std::nullopt;
            });
            ++cases;
            if (!seen || !near || near->t != 1.0f || near->index != 1) ++miss;
        }
    }
    check("directions too short for a reciprocal still meet their boxes (2^0 .. 2^-149)", miss == 0,
          "miss=" + std::to_string(miss) + "/" + std::to_string(cases));

    miss = 0;
    for (int exponent = 0; exponent < 130; ++exponent) {
        float dx = 1.0f;
        for (int k = 0; k < exponent; ++k) dx *= 0.5f;
        BvhVec3 dir{dx, 0, 0};
        BvhVec3 size = BvhVec3::splat(dx * 0.25f);
        std::vector<BvhAabb> boxes;
        for (float t : {1.0f, 3.0f, 7.0f}) boxes.push_back({dir * t - size, dir * t + size});
        Bvh4 tree;
        tree.build(boxes);
        std::vector<std::uint32_t> seen;
        const float vals[3] = {5.0f, 3.5f, 7.0f};
        auto hit = tree.closest(BvhRay{{}, dir}, 100.0f, [&](std::uint32_t i, float) -> std::optional<float> {
            seen.push_back(i);
            return vals[i];
        });
        if (!hit || hit->t != 3.5f || hit->index != 1 || seen != std::vector<std::uint32_t>{0, 1}) ++miss;
    }
    check("a hit behind its box does not hide a nearer one (scaled rays)", miss == 0, "miss=" + std::to_string(miss));

    miss = 0;
    for (BvhVec3 axis : {BvhVec3(1, 0, 0), BvhVec3(0, 1, 0), BvhVec3(0, 0, 1)}) {
        for (BvhVec3 side : {axis, -axis}) {
            BvhVec3 far = side * 3e38f;
            Bvh4 tree;
            tree.build(std::vector<BvhAabb>{{far - BvhVec3::splat(1), far + BvhVec3::splat(1)}});
            BvhVec3 yzx(axis.y, axis.z, axis.x);
            for (BvhVec3 across : {BvhVec3{}, yzx, -yzx}) {
                BvhRay ray{-far, side * 1e10f + across};
                if (!tree.any(ray, 1e30f, [&](std::uint32_t, float) { return true; })) ++miss;
            }
        }
    }
    check("a box beyond the range of f32 from the origin is not lost", miss == 0);
}

std::vector<BvhAabb> wave(const std::vector<BvhAabb>& boxes, float height) {
    std::vector<BvhAabb> out;
    for (auto& b : boxes) {
        BvhVec3 shift = BvhVec3(std::sin(b.min.y), std::cos(b.min.z), std::sin(b.min.x)) * height;
        out.push_back({b.min + shift, b.max + shift * 1.25f + BvhVec3::splat(height)});
    }
    return out;
}

void testRefit() {
    std::printf("-- refit --\n");
    Random random{12};
    auto boxes = latticeBoxes(random, 6000);
    Bvh4 tree;
    tree.build(boxes);
    int mismatch = 0;
    for (float height : {0.1f, 5.0f, 0.0f, 1e4f}) {
        auto moved = wave(boxes, height);
        tree.refit(moved);
        Bvh4 fresh;
        fresh.build(moved);
        auto rs = rays(random, moved, 600);
        int hits = 0;
        for (std::size_t i = 0; i < rs.size(); ++i) {
            const BvhRay& ray = rs[i];
            auto test = [&](std::uint32_t p, float limit) { return bvhBoxEntry(ray, moved[p], limit); };
            Hit hit = tree.closest(ray, 1e5f, test);
            if (!sameHit(hit, fresh.closest(ray, 1e5f, test))) ++mismatch;
            if (i % 6 == 0 && !sameHit(hit, brute(moved.size(), 1e5f, [&](std::uint32_t p) { return test(p, 1e5f); }))) ++mismatch;
            hits += hit.has_value();
        }
        if (hits <= 200) ++mismatch;
    }
    check("a refitted tree gives the hits of a new one", mismatch == 0, "mismatch=" + std::to_string(mismatch));

    // same boxes: no bit changes
    std::vector<BvhAabb> zb;
    for (std::uint32_t i = 0; i < 9000; ++i) {
        BvhVec3 p(float(i % 90), float(i / 90), float(i * 7 % 13));
        float zero = i % 2 == 0 ? 0.0f : -0.0f;
        zb.push_back({{zero, p.y, p.z}, p + BvhVec3::splat(1)});
    }
    Bvh4 zt;
    zt.build(zb);
    auto before = zt.stateHash();
    zt.refit(zb);
    check("a refit to the same boxes changes no bit", zt.stateHash() == before);

    Random r3{13};
    auto lb = latticeBoxes(r3, 500);
    Bvh4 ft;
    ft.build(lb);
    auto h0 = ft.stateHash();
    auto moved = wave(lb, 2.0f);
    std::vector<std::vector<BvhAabb>> bad = {{}, std::vector<BvhAabb>(moved.begin() + 1, moved.end())};
    auto extra = moved;
    extra.push_back(moved[0]);
    bad.push_back(extra);
    for (std::size_t at : {std::size_t(0), std::size_t(250), std::size_t(499)}) {
        auto w = moved;
        w[at] = {{kNaN, kNaN, kNaN}, {1, 1, 1}};
        bad.push_back(w);
        w[at] = {{}, {kInf, 0, 0}};
        bad.push_back(w);
        w[at] = {{1, 1, 1}, {}};
        bad.push_back(w);
    }
    bool ok = true;
    for (auto& b : bad)
        if (ft.refit(b) || ft.stateHash() != h0) ok = false;
    ok = ok && ft.refit(moved) && ft.stateHash() != h0;
    Bvh4 e;
    e.build(std::vector<BvhAabb>{});
    ok = ok && e.refit(std::vector<BvhAabb>{});
    check("a failed refit leaves the tree as it was", ok);
}

}  // namespace

namespace {

struct Ball {
    std::vector<BvhVec3> points;
    std::vector<std::array<std::uint32_t, 3>> faces;
};

Ball ball(int levels, BvhVec3 centre, float radius, float rough) {
    const float g = (1.0f + std::sqrt(5.0f)) / 2.0f;
    Ball b;
    auto nrm = [](BvhVec3 p) {
        float l = vlen(p);
        return BvhVec3(p.x / l, p.y / l, p.z / l);
    };
    for (BvhVec3 p : {BvhVec3(-1, g, 0), BvhVec3(1, g, 0), BvhVec3(-1, -g, 0), BvhVec3(1, -g, 0), BvhVec3(0, -1, g),
                      BvhVec3(0, 1, g), BvhVec3(0, -1, -g), BvhVec3(0, 1, -g), BvhVec3(g, 0, -1), BvhVec3(g, 0, 1),
                      BvhVec3(-g, 0, -1), BvhVec3(-g, 0, 1)})
        b.points.push_back(nrm(p));
    b.faces = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7},  {0, 7, 10}, {0, 10, 11}, {1, 5, 9},  {5, 11, 4},
               {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4},  {3, 4, 2},  {3, 2, 6},  {3, 6, 8},
               {3, 8, 9},  {4, 9, 5},  {2, 4, 11}, {6, 2, 10}, {8, 6, 7},  {9, 8, 1}};
    for (int l = 0; l < levels; ++l) {
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> middles;
        auto middle = [&](std::uint32_t a, std::uint32_t c) {
            auto key = std::make_pair(std::min(a, c), std::max(a, c));
            auto it = middles.find(key);
            if (it != middles.end()) return it->second;
            b.points.push_back(nrm(b.points[a] + b.points[c]));
            std::uint32_t id = std::uint32_t(b.points.size() - 1);
            middles[key] = id;
            return id;
        };
        std::vector<std::array<std::uint32_t, 3>> next;
        for (auto f : b.faces) {
            auto ab = middle(f[0], f[1]), bc = middle(f[1], f[2]), ca = middle(f[2], f[0]);
            next.push_back({f[0], ab, ca});
            next.push_back({f[1], bc, ab});
            next.push_back({f[2], ca, bc});
            next.push_back({ab, bc, ca});
        }
        b.faces = next;
    }
    Random random{5};
    for (auto& p : b.points) p = centre + p * (radius * (1.0f + rough * (random.unit() - 0.5f)));
    return b;
}

std::pair<int, int> leaks(int count, int levels) {
    Random random{9};
    int nrays = 0, lost = 0;
    struct Spec { float radius; BvhVec3 centre; float rough; };
    std::vector<Spec> balls = {{1e-3f, {0, 0, 0}, 0.0f},   {0.03f, {0.7f, -0.2f, 0.4f}, 0.5f}, {1.0f, {0, 0, 0}, 0.0f},
                               {2.5f, {13, 4, -9}, 0.6f}, {60.0f, {-500, 20, 300}, 0.3f},   {1000.0f, {100, -50, 20}, 0.4f}};
    for (auto& s : balls) {
        Ball b = ball(levels, s.centre, s.radius, s.rough);
        std::vector<Tri> tris;
        for (auto f : b.faces) tris.push_back({b.points[f[0]], b.points[f[1]], b.points[f[2]]});
        auto boxes = boxesOf(tris);
        Bvh4 tree;
        tree.build(boxes);
        TriangleBvh4 mesh;
        mesh.build(b.points, b.faces);
        for (int i = 0; i < count; ++i) {
            auto face = b.faces[std::size_t(random.unit() * float(b.faces.size()))];
            BvhVec3 a = b.points[face[i % 3]], bb = b.points[face[(i + 1) % 3]];
            BvhVec3 target;
            switch (i % 4) {
                case 0: target = a; break;
                case 1: target = lerp(a, bb, 0.5f); break;
                default: target = lerp(a, bb, random.unit()); break;
            }
            bool fromInside = i % 2 == 0;
            BvhVec3 origin = fromInside ? s.centre + random.point(s.radius * 0.2f)
                                        : s.centre + (target - s.centre) * (2.0f + 6.0f * random.unit());
            BvhVec3 toward = fromInside ? target : s.centre;
            BvhVec3 through = fromInside ? toward - origin : target - origin;
            BvhRay ray = BvhRay::make(origin, through);
            auto hit = tree.closest(ray, kInf, [&](std::uint32_t p, float limit) -> std::optional<float> {
                auto h = rayTriangle(ray, limit, tris[p][0], tris[p][1], tris[p][2]);
                if (!h) return std::nullopt;
                return std::get<0>(*h);
            });
            auto same = mesh.closest(ray, kInf);
            Hit sameAsBox;
            if (same) sameAsBox = Bvh4Hit{same->t, same->triangle};
            if (!sameHit(sameAsBox, hit)) ++lost;
            ++nrays;
            float limit = fromInside ? kInf : vlen(origin - s.centre);
            if (!(hit && hit->t < limit)) ++lost;
        }
    }
    return {nrays, lost};
}

void testWatertight() {
    std::printf("-- watertight ray/triangle --\n");
    auto [n, lost] = leaks(4000, 3);
    check("no ray slips through shared edges or vertices", n == 24000 && lost == 0,
          "rays=" + std::to_string(n) + " lost=" + std::to_string(lost));

    const float up = 1.0f + std::numeric_limits<float>::epsilon();
    const float twice = 1.0f + 2.0f * std::numeric_limits<float>::epsilon();
    BvhVec3 b(-up, -twice, -2), c(1, up, -2);
    BvhRay ray{{}, {0, 0, -1}};
    bool first = rayTriangle(ray, 10, {1, -1, -2}, b, c).has_value();
    bool second = rayTriangle(ray, 10, {-1, 1, -2}, c, b).has_value();
    check("an edge that single precision cannot see still has one side", first != second,
          std::string("sides ") + (first ? "1" : "0") + (second ? "1" : "0"));

    BvhVec3 a(0, 0, 1), b2(4, 0, 1), c2(0, 2, 1);
    bool ok = true;
    for (auto [z, dz] : {std::pair<float, float>{5, -1}, std::pair<float, float>{-3, 1}}) {
        BvhRay r{{1, 0.5f, z}, {0, 0, 2 * dz}};
        auto h = rayTriangle(r, 10, a, b2, c2);
        if (!h || std::get<0>(*h) != 2.0f || std::get<1>(*h) != 0.25f || std::get<2>(*h) != 0.25f) ok = false;
        if (h) {
            float u = std::get<1>(*h), v = std::get<2>(*h);
            BvhVec3 p = a * (1 - u - v) + b2 * u + c2 * v;
            BvhVec3 q = r.at(std::get<0>(*h));
            if (!(p == q)) ok = false;
        }
        if (rayTriangle(r, 2.0f, a, b2, c2)) ok = false;
        if (!rayTriangle(r, 2.1f, c2, b2, a)) ok = false;
    }
    Random random{4};
    int hits = 0, bad = 0;
    for (int i = 0; i < 20000; ++i) {
        BvhVec3 p[3] = {random.point(3), random.point(3), random.point(3)};
        BvhRay r{random.point(6), random.point(1)};
        auto h = rayTriangle(r, 100, p[0], p[1], p[2]);
        if (!h) continue;
        auto d3 = [](BvhVec3 v) { return std::array<double, 3>{v.x, v.y, v.z}; };
        auto A = d3(p[0]), B = d3(p[1]), C = d3(p[2]);
        double e1[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]};
        double e2[3] = {C[0] - A[0], C[1] - A[1], C[2] - A[2]};
        double nrm[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        double nl = std::sqrt(nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]);
        if (nl < 0.5) continue;
        for (double& x : nrm) x /= nl;
        double steep = r.dir.x * nrm[0] + r.dir.y * nrm[1] + r.dir.z * nrm[2];
        if (std::fabs(steep) < 0.1) continue;
        ++hits;
        double exact = ((A[0] - r.origin.x) * nrm[0] + (A[1] - r.origin.y) * nrm[1] + (A[2] - r.origin.z) * nrm[2]) / steep;
        if (std::fabs(double(std::get<0>(*h)) - exact) >= 1e-4) ++bad;
        float u = std::get<1>(*h), v = std::get<2>(*h);
        BvhVec3 at = p[0] * (1 - u - v) + p[1] * u + p[2] * v;
        if (vlen(at - r.at(std::get<0>(*h))) >= 1e-4f) ++bad;
    }
    check("triangle distances, weights and both sides", ok && bad == 0 && hits > 100,
          "hits=" + std::to_string(hits) + " bad=" + std::to_string(bad));

    auto hit = [&](BvhVec3 o, BvhVec3 d, Tri p) { return rayTriangle(BvhRay{o, d}, 10, p[0], p[1], p[2]).has_value(); };
    BvhVec3 za{}, zb{1, 0, 0}, zc{0, 1, 0}, above{0.25f, 0.25f, 1};
    ok = hit(above, {0, 0, -1}, {za, zb, zc});
    ok = ok && !hit(above, {0, 0, 1}, {za, zb, zc});
    ok = ok && !hit({0.25f, 0.25f, 0}, {0, 0, -1}, {za, zb, zc});
    ok = ok && !hit(above, {1, 0, 0}, {za, zb, zc});
    ok = ok && !hit({-1, 0.25f, 0}, {1, 0, 0}, {za, zb, zc});
    Random r6{6};
    for (int i = 0; i < 3000; ++i) {
        BvhVec3 p = r6.point(3), q = r6.point(3);
        BvhVec3 origin = r6.point(5);
        BvhVec3 aim = lerp(p, q, r6.unit()) - origin;
        for (Tri corners : {Tri{p, p, q}, Tri{p, q, p}, Tri{q, p, p}, Tri{p, p, p}})
            if (hit(origin, aim, corners)) ok = false;
    }
    ok = ok && !hit({0.5f, 0, 1}, {0, 0, -1}, {za, zb, {2, 0, 0}});
    for (float badv : {kNaN, kInf}) {
        if (hit(BvhVec3::splat(badv), {0, 0, -1}, {za, zb, zc})) ok = false;
        if (hit(above, BvhVec3::splat(badv), {za, zb, zc})) ok = false;
        if (hit(above, {0, 0, -1}, {za, BvhVec3::splat(badv), zc})) ok = false;
    }
    ok = ok && !hit(above, {}, {za, zb, zc});
    check("degenerate, parallel and surface rays miss", ok);
}

void testMesh() {
    std::printf("-- TriangleBvh4 vs loop --\n");
    Random random{14};
    int mismatch = 0;
    for (std::size_t count : {std::size_t(1), std::size_t(3), std::size_t(4), std::size_t(5), std::size_t(900)}) {
        auto tris = triangleSoup(random, count);
        auto snap = [](BvhVec3 p) { return BvhVec3(std::round(p.x * 2), std::round(p.y * 2), std::round(p.z * 2)) * 0.5f; };
        for (std::size_t i = 0; i < count; ++i) {
            switch (i % 6) {
                case 0: case 1: case 2: tris[i] = {snap(tris[i][0]), snap(tris[i][1]), snap(tris[i][2])}; break;
                case 3: tris[i] = tris[i / 2]; break;
                case 4: tris[i][2] = tris[i][int(i % 2)]; break;
                default: break;
            }
        }
        std::vector<BvhVec3> pos;
        std::vector<std::array<std::uint32_t, 3>> corners;
        meshOf(tris, pos, corners);
        TriangleBvh4 mesh;
        bool built = mesh.build(pos, corners);
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) {
                for (auto& p : pos) p = {p.y, -p.x, p.z * 1.5f};
                for (std::size_t i = 0; i < tris.size(); ++i) tris[i] = {pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]};
                if (!mesh.refit(pos, corners)) ++mismatch;
            }
            auto boxes = boxesOf(tris);
            int hits = 0, zeroEdges = 0;
            auto rs = rays(random, boxes, 1500);
            for (std::size_t i = 0; i < rs.size(); ++i) {
                float tMax = i % 2 == 0 ? 100.0f : 3.0f;
                TriHit expected = bruteTriangles(rs[i], tMax, tris);
                TriHit h = mesh.closest(rs[i], tMax);
                if (!sameTri(h, expected)) ++mismatch;
                if (mesh.any(rs[i], tMax) != expected.has_value()) ++mismatch;
                hits += expected.has_value();
                if (h && h->u * h->v * (1 - h->u - h->v) == 0.0f) ++zeroEdges;
            }
            if (count == 900 && !(hits > 150 && zeroEdges >= 20)) ++mismatch;
        }
        if (!built) ++mismatch;
    }
    TriangleBvh4 empty;
    bool ok = empty.build(std::vector<BvhVec3>{}, std::vector<std::array<std::uint32_t, 3>>{});
    BvhRay rx{{}, {1, 0, 0}};
    ok = ok && !empty.closest(rx, 1) && !empty.any(rx, 1);
    check("a mesh gives the bits of a loop over its triangles (incl. refit)", mismatch == 0 && ok,
          "mismatch=" + std::to_string(mismatch));

    Random r3{13};
    auto soup = triangleSoup(r3, 100);
    std::vector<BvhVec3> pos;
    std::vector<std::array<std::uint32_t, 3>> corners;
    meshOf(soup, pos, corners);
    TriangleBvh4 mesh;
    mesh.build(pos, corners);
    auto before = mesh.stateHash();
    auto nan = pos;
    nan[299].y = kNaN;
    auto outside = corners;
    outside[99][2] = 300;
    ok = !mesh.refit(nan, corners) && mesh.stateHash() == before;
    ok = ok && !mesh.refit(pos, outside) && mesh.stateHash() == before;
    std::vector<std::array<std::uint32_t, 3>> fewer(corners.begin() + 1, corners.end());
    ok = ok && !mesh.refit(pos, fewer) && mesh.stateHash() == before;
    TriangleBvh4 t2;
    ok = ok && !t2.build(nan, corners) && !t2.build(pos, outside);
    check("failed mesh build/refit leaves the tree as it was", ok);
}

void testDeterminism() {
    std::printf("-- deterministic parallel build --\n");
    Random random{7};
    auto tris = triangleSoup(random, 20000);
    for (std::size_t i = 5; i < tris.size(); i += 5) tris[i] = tris[i / 2];
    auto boxes = boxesOf(tris);
    std::vector<BvhVec3> pos;
    std::vector<std::array<std::uint32_t, 3>> corners;
    meshOf(tris, pos, corners);
    auto rs = rays(random, boxes, 4000);

    auto queryHash = [&](const Bvh4& tree, const TriangleBvh4& mesh, int& hits, int& mismatch) {
        std::uint64_t h = 0xcbf29ce484222325ull;
        auto mix = [&](std::uint32_t v) {
            for (int k = 0; k < 4; ++k) {
                h ^= (v >> (8 * k)) & 0xff;
                h *= 0x100000001b3ull;
            }
        };
        for (const BvhRay& ray : rs) {
            auto hit = tree.closestWith(ray, 50.0f, [&](std::uint32_t p, float limit) -> std::optional<std::pair<float, std::pair<float, float>>> {
                auto r = rayTriangle(ray, limit, tris[p][0], tris[p][1], tris[p][2]);
                if (!r) return std::nullopt;
                return std::make_pair(std::get<0>(*r), std::make_pair(std::get<1>(*r), std::get<2>(*r)));
            });
            auto m = mesh.closest(ray, 50.0f);
            TriHit hb;
            if (hit) hb = Bvh4TriangleHit{hit->t, hit->index, hit->payload.first, hit->payload.second};
            if (!sameTri(hb, m)) ++mismatch;
            hits += m.has_value();
            if (m) {
                mix(bits(m->t));
                mix(m->triangle);
                mix(bits(m->u));
                mix(bits(m->v));
            } else {
                mix(0xffffffffu);
            }
        }
        return h;
    };

    Bvh4 base;
    TriangleBvh4 baseMesh;
    base.build(boxes, 1);
    baseMesh.build(pos, corners, 1);
    int hits = 0, mismatch = 0;
    std::uint64_t q0 = queryHash(base, baseMesh, hits, mismatch);
    int bruteMismatch = 0;
    for (std::size_t i = 0; i < 300; ++i) {
        TriHit m = baseMesh.closest(rs[i], 50.0f);
        if (!sameTri(m, bruteTriangles(rs[i], 50.0f, tris))) ++bruteMismatch;
    }
    check("20k triangles: mesh hits equal Bvh4 callback hits and brute force", mismatch == 0 && bruteMismatch == 0 && hits > 300,
          "hits=" + std::to_string(hits) + " mismatch=" + std::to_string(mismatch + bruteMismatch));

    std::printf("    threads  Bvh4 hash           TriangleBvh4 hash   query hash          nodes depth\n");
    bool same = true;
    for (int th : {1, 2, 4, 8}) {
        Bvh4 tree;
        TriangleBvh4 mesh;
        tree.build(boxes, th);
        mesh.build(pos, corners, th);
        int h2 = 0, mm = 0;
        std::uint64_t q = queryHash(tree, mesh, h2, mm);
        std::printf("    %7d  %016llx    %016llx    %016llx    %zu %u\n", th, (unsigned long long)tree.stateHash(),
                    (unsigned long long)mesh.stateHash(), (unsigned long long)q, tree.nodeCount(), tree.depth());
        if (tree.stateHash() != base.stateHash() || mesh.stateHash() != baseMesh.stateHash() || q != q0 || mm) same = false;
        std::uint32_t d1 = 0, d2 = 0;
        if (!structureOk(tree.nodes(), boxes.size(), d1) || d1 > Bvh4::kLevels) same = false;
        if (!structureOk(mesh.nodes(), mesh.blocks().size(), d2) || d2 > Bvh4::kLevels) same = false;
    }
    check("1T == 2T == 4T == 8T bit-identical trees and queries", same);
    check("node is 128 bytes, 64-byte aligned", sizeof(Bvh4Node) == 128 && alignof(Bvh4Node) == 64);

    // hostile distributions stay within LEVELS
    auto cube = [](float x) { return BvhAabb(BvhVec3::splat(x), BvhVec3::splat(x + 1)); };
    std::vector<BvhAabb> equal(10000, cube(0));
    std::vector<BvhAabb> line;
    for (int i = 0; i < 5000; ++i) line.push_back(cube(float(i)));
    std::vector<BvhAabb> powers;
    for (int axis = 0; axis < 3; ++axis)
        for (int e = 1; e < 254; ++e) {
            BvhVec3 p{};
            p[axis] = std::ldexp(1.0f, e - 127);
            powers.push_back({p, p});
        }
    std::vector<BvhAabb> many;
    for (auto& b : powers)
        for (int k = 0; k < 20; ++k) many.push_back(b);
    bool ok = true;
    std::string depths;
    for (auto* bs : {&equal, &line, &powers, &many}) {
        for (int th : {1, 8}) {
            Bvh4 tree;
            tree.build(*bs, th);
            std::uint32_t d = 0;
            if (!structureOk(tree.nodes(), bs->size(), d) || d > Bvh4::kLevels) ok = false;
            std::vector<BvhVec3> p;
            std::vector<std::array<std::uint32_t, 3>> t;
            for (std::uint32_t i = 0; i < bs->size(); ++i) {
                p.push_back((*bs)[i].min);
                t.push_back({i, i, i});
            }
            TriangleBvh4 mesh;
            mesh.build(p, t, th);
            std::uint32_t dm = 0;
            if (!structureOk(mesh.nodes(), mesh.blocks().size(), dm) || dm > Bvh4::kLevels) ok = false;
            std::vector<int> held(bs->size(), 0);
            for (auto& blk : mesh.blocks())
                for (int l = 0; l < 4; ++l) held[blk.indices[l]]++;
            for (int c : held)
                if (c < 1) ok = false;
            if (th == 1) depths += std::to_string(d) + "/" + std::to_string(dm) + " ";
        }
    }
    check("hostile distributions (equal, line, powers of two) stay within LEVELS=21", ok, "depths " + depths);

    // deepest walk fits the stack: every node has 4 children, depth LEVELS
    std::vector<Bvh4Node> nodes(Bvh4::kLevels);
    for (std::uint32_t level = 0; level < Bvh4::kLevels; ++level) {
        Bvh4Node& n = nodes[level];
        std::memset(&n, 0, sizeof n);
        for (int l = 0; l < 4; ++l) {
            for (int a = 0; a < 3; ++a) {
                n.min[a][l] = -1;
                n.max[a][l] = 1;
            }
            n.links[l] = 0x80000000u | (level * 4 + std::uint32_t(l));
        }
        if (level + 1 < Bvh4::kLevels) n.links[0] = level + 1;
    }
    int visits = 0;
    Bvh4::walkRaw(nodes.data(), nodes.size(), true, BvhRay{{}, {1, 0, 0}}, 1.0f, &visits,
                  [](void* ctx, std::uint32_t, float* limit) {
                      ++*static_cast<int*>(ctx);
                      *limit = 1.0f;
                      return true;
                  });
    check("a walk through every box of the deepest tree fits STACK=64", visits == int(3 * Bvh4::kLevels + 1),
          "visits=" + std::to_string(visits));
}

struct D3t { double x, y, z; };
D3t d3t(BvhVec3 v) { return {v.x, v.y, v.z}; }
double capsuleDistanceD(D3t P, BvhVec3 a, BvhVec3 b, float radius) {
    auto A = d3t(a), B = d3t(b);
    double ab[3] = {B.x - A.x, B.y - A.y, B.z - A.z};
    double pa[3] = {P.x - A.x, P.y - A.y, P.z - A.z};
    double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    double along = (pa[0] * ab[0] + pa[1] * ab[1] + pa[2] * ab[2]) / std::max(ab2, std::numeric_limits<double>::min());
    along = std::min(1.0, std::max(0.0, along));
    double dx = P.x - (A.x + ab[0] * along), dy = P.y - (A.y + ab[1] * along), dz = P.z - (A.z + ab[2] * along);
    return std::sqrt(dx * dx + dy * dy + dz * dz) - double(radius);
}

std::pair<std::optional<double>, double> capsuleCrossing(const BvhRay& ray, BvhVec3 a, BvhVec3 b, float radius) {
    auto at = [&](double t) { return D3t{double(ray.origin.x) + double(ray.dir.x) * t, double(ray.origin.y) + double(ray.dir.y) * t, double(ray.origin.z) + double(ray.dir.z) * t}; };
    auto f = [&](double t) { return capsuleDistanceD(at(t), a, b, radius); };
    double low = 0.0, high = 1e3 / double(vlen(ray.dir));
    double end = high;
    for (int i = 0; i < 200; ++i) {
        double third = (high - low) / 3.0;
        if (f(low + third) < f(high - third)) high -= third;
        else low += third;
    }
    double closest = f(low);
    double outside, inside;
    if (f(0.0) < 0.0) {
        outside = end;
        inside = 0.0;
    } else if (closest < 0.0) {
        outside = 0.0;
        inside = low;
    } else {
        return {std::nullopt, closest};
    }
    for (int i = 0; i < 200; ++i) {
        double m = 0.5 * (outside + inside);
        if (f(m) < 0.0) inside = m;
        else outside = m;
    }
    return {outside, closest};
}

void testCapsules() {
    std::printf("-- exact ray/capsule --\n");
    Random random{15};
    int sides = 0, caps = 0, inside = 0, misses = 0, bad = 0, boxMiss = 0;
    double maxRel = 0;
    for (int i = 0; i < 20000; ++i) {
        BvhVec3 a = random.point(3);
        BvhVec3 b = a + random.point(2);
        const float radii[4] = {0.001f, 0.05f, 0.5f, 2.0f};
        float radius = radii[i % 4] * (0.5f + random.unit());
        BvhVec3 target = lerp(a, b, random.unit() * 1.4f - 0.2f) + random.point(1) * radius;
        BvhVec3 origin = random.point(6);
        if (i % 5 == 0) origin = target;
        BvhVec3 dir = (target - origin) * (0.1f + random.unit());
        if (i % 7 == 0) b = a;
        else if (i % 7 == 1) dir = b - a;
        else if (i % 5 == 0) dir = random.point(1);
        if (vlen(dir) < 1e-3f) continue;
        BvhRay ray{origin, dir};
        auto [expected, closest] = capsuleCrossing(ray, a, b, radius);
        double start = capsuleDistanceD(d3t(origin), a, b, radius);
        if (std::fabs(closest) < 1e-7 || std::fabs(start) < 1e-7) continue;
        auto hit = rayCapsule(ray, kInf, a, b, radius);
        if (!hit || !expected) {
            if (hit.has_value() != expected.has_value()) ++bad;
            else ++misses;
            continue;
        }
        double exact = *expected;
        double error = std::fabs(double(hit->t) - exact);
        maxRel = std::max(maxRel, error / std::max(exact, 1e-9));
        if (error > 1e-6 * exact + 1e-9) ++bad;
        if (rayCapsule(ray, hit->t, a, b, radius)) ++bad;
        double pd[3] = {double(ray.origin.x) + double(ray.dir.x) * exact, double(ray.origin.y) + double(ray.dir.y) * exact,
                                    double(ray.origin.z) + double(ray.dir.z) * exact};
        BvhVec3 p{float(pd[0]), float(pd[1]), float(pd[2])};
        float step = 1e-3f * radius;
        BvhVec3 pn{float(pd[0] + double(hit->normal.x) * step), float(pd[1] + double(hit->normal.y) * step), float(pd[2] + double(hit->normal.z) * step)};
        double grown = capsuleDistanceD(D3t{pd[0] + double(hit->normal.x) * step, pd[1] + double(hit->normal.y) * step, pd[2] + double(hit->normal.z) * step}, a, b, radius);
        if (std::fabs(grown - step) >= 1e-3 * step) ++bad;
        if (std::fabs(vlen(hit->normal) - 1) >= 1e-6) ++bad;
        BvhVec3 axis = b - a;
        BvhVec3 pa = p - a;
        double along = double(pa.x) * axis.x + double(pa.y) * axis.y + double(pa.z) * axis.z;
        double al2 = double(axis.x) * axis.x + double(axis.y) * axis.y + double(axis.z) * axis.z;
        if (along > 0 && along < al2) ++sides;
        else ++caps;
        if (start < 0) ++inside;
        BvhAabb bounds = capsuleBox(a, b, radius);
        const float slack = 1e-6f;
        for (int k = 0; k < 3; ++k)
            if (p[k] < bounds.min[k] - slack || p[k] > bounds.max[k] + slack) ++boxMiss;
    }
    check("capsules are hit where their distance is zero (sides, caps, interior)",
          bad == 0 && boxMiss == 0 && sides > 2000 && caps > 2000 && inside > 1000 && misses > 1000,
          "sides=" + std::to_string(sides) + " caps=" + std::to_string(caps) + " inside=" + std::to_string(inside) +
              " misses=" + std::to_string(misses) + " bad=" + std::to_string(bad) + " boxMiss=" + std::to_string(boxMiss) +
              " maxRelErr=" + fmt("%.3g", maxRel));

    BvhVec3 a{}, b{0, 2, 0};
    auto hit = [&](BvhVec3 o, BvhVec3 d) { return rayCapsule(BvhRay{o, d}, 100, a, b, 0.5f); };
    auto eq = [](const std::optional<Bvh4CapsuleHit>& h, float t, BvhVec3 n) {
        return h && h->t == t && h->normal == n;
    };
    bool ok = eq(hit({3, 1, 0}, {-2, 0, 0}), 1.25f, {1, 0, 0});
    ok = ok && eq(hit({0, -3, 0}, {0, 1, 0}), 2.5f, {0, -1, 0});
    ok = ok && eq(hit({0, 5, 0}, {0, -1, 0}), 2.5f, {0, 1, 0});
    ok = ok && eq(hit({0, 1, 0}, {0, 1, 0}), 1.5f, {0, 1, 0});
    ok = ok && eq(hit({0, 1, 0}, {1, 0, 0}), 0.5f, {1, 0, 0});
    ok = ok && !hit({3, 0, 0}, {1, 0, 0});
    ok = ok && !hit({0.6f, -5, 0}, {0, 1, 0});
    ok = ok && !hit({3, 2.6f, 0}, {-1, 0, 0});
    ok = ok && !hit({0.5f, 1, 0}, {1, 0, 0});
    for (float scale : {1e-30f, 1e-10f, 1e10f, 1e30f}) {
        BvhRay ray{BvhVec3(3, 1, 0) * scale, BvhVec3(-1, 0, 0) * scale};
        auto h = rayCapsule(ray, 9, a * scale, b * scale, 0.5f * scale);
        if (!h || std::fabs(h->t - 2.5f) >= 1e-6f || vlen(h->normal - BvhVec3(1, 0, 0)) >= 1e-6f) ok = false;
    }
    BvhRay rx{{3, 0, 0}, {-1, 0, 0}};
    for (float badv : {0.0f, -1.0f, kNaN, kInf})
        if (rayCapsule(rx, 100, a, b, badv)) ok = false;
    for (float badv : {kNaN, kInf}) {
        if (rayCapsule(rx, 100, a * badv, b, 0.5f)) ok = false;
        if (rayCapsule(rx, 100, a, b * badv, 0.5f)) ok = false;
        if (hit(BvhVec3::splat(badv), {1, 0, 0})) ok = false;
        if (hit({3, 0, 0}, BvhVec3::splat(badv))) ok = false;
    }
    ok = ok && !rayCapsule(rx, kNaN, a, b, 0.5f);
    ok = ok && !hit({3, 0, 0}, {});
    check("capsule corner cases (side, caps, inside, behind, scales 1e-30..1e30, invalid)", ok);

    // grazing, thin fibre, containment
    {
        // grazing: ray parallel to x at distance radius - eps from axis y
        BvhVec3 ga{}, gb{0, 0, 10};
        float radius = 0.01f;
        int grazed = 0, grazedMiss = 0;
        for (int k = 1; k <= 20; ++k) {
            float off = radius * (1.0f - std::ldexp(1.0f, -k));
            BvhRay ray{{0, off, -3}, {0, 0, 1}};
            auto h = rayCapsule(ray, 100, ga, gb, radius);
            ++grazed;
            double expect = 3.0 - std::sqrt(double(radius) * radius - double(off) * double(off));
            if (!h || std::fabs(h->t - expect) > 1e-5) ++grazedMiss;
        }
        // thin long fibre: radius 1e-5, length 1000
        BvhVec3 fa{-500, 0, 0}, fb{500, 0, 0};
        BvhRay fr{{0.25f, 3, 0}, {0, -1, 0}};
        auto fh = rayCapsule(fr, 100, fa, fb, 1e-5f);
        bool thin = fh && std::fabs(fh->t - (3.0f - 1e-5f)) < 1e-6f;
        // interior start
        auto ih = rayCapsule(BvhRay{{0, 0, 5}, {0, 0, 1}}, 100, ga, gb, radius);
        bool interior = ih && std::fabs(ih->t - (5.0f + radius)) < 1e-6f;
        // endcap
        auto eh = rayCapsule(BvhRay{{0, 0, 20}, {0, 0, -1}}, 100, ga, gb, radius);
        bool endcap = eh && std::fabs(eh->t - (20.0f - 10.0f - radius)) < 1e-5f && vlen(eh->normal - BvhVec3(0, 0, 1)) < 1e-6f;
        check("capsule grazing / thin fibre / interior / endcap", grazedMiss == 0 && thin && interior && endcap,
              "grazingMiss=" + std::to_string(grazedMiss) + "/" + std::to_string(grazed));

        // capsuleBox containment of sampled surface points
        Random rr{31};
        int out = 0, samples = 0;
        for (int i = 0; i < 2000; ++i) {
            BvhVec3 ca = rr.point(50), cb = ca + rr.point(20);
            float r = 0.001f + rr.unit() * 3.0f;
            BvhAabb box = capsuleBox(ca, cb, r);
            for (int k = 0; k < 20; ++k) {
                BvhVec3 d = rr.point(1);
                float l = vlen(d);
                if (l == 0) continue;
                BvhVec3 c = lerp(ca, cb, rr.unit());
                if (k % 3 == 0) c = k % 2 ? ca : cb;
                BvhVec3 p = c + d * (r / l);
                ++samples;
                for (int q = 0; q < 3; ++q)
                    if (p[q] < box.min[q] || p[q] > box.max[q]) { ++out; break; }
            }
        }
        check("capsuleBox contains the capsule surface", out == 0, "outside=" + std::to_string(out) + "/" + std::to_string(samples));
    }

    Random r6{16};
    struct Thread { BvhVec3 a, b; float r; };
    std::vector<Thread> threads;
    for (int i = 0; i < 2000; ++i) {
        BvhVec3 a2 = r6.point(4);
        threads.push_back({a2, a2 + r6.point(0.7f), 0.002f + 0.05f * r6.unit()});
    }
    std::vector<BvhAabb> boxes;
    for (auto& t : threads) boxes.push_back(capsuleBox(t.a, t.b, t.r));
    Bvh4 tree;
    tree.build(boxes, 4);
    int hits = 0, mismatch = 0;
    for (const BvhRay& ray : rays(r6, boxes, 1500)) {
        auto test = [&](std::uint32_t p, float limit) -> std::optional<std::pair<float, BvhVec3>> {
            auto h = rayCapsule(ray, limit, threads[p].a, threads[p].b, threads[p].r);
            if (!h) return std::nullopt;
            return std::make_pair(h->t, h->normal);
        };
        Hit expected = brute(threads.size(), 50.0f, [&](std::uint32_t p) -> std::optional<float> {
            auto h = test(p, 50.0f);
            if (!h) return std::nullopt;
            return h->first;
        });
        auto h = tree.closestWith(ray, 50.0f, test);
        Hit hb;
        if (h) hb = Bvh4Hit{h->t, h->index};
        if (!sameHit(hb, expected)) ++mismatch;
        if (h) {
            ++hits;
            auto again = test(h->index, 50.0f);
            if (!again || !sameBits(again->first, h->t) || !(again->second == h->payload)) ++mismatch;
        }
    }
    check("a tree of capsules matches a loop", mismatch == 0 && hits > 300,
          "hits=" + std::to_string(hits) + " mismatch=" + std::to_string(mismatch));
}

double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void testAllocAndTiming() {
    std::printf("-- allocations and timing (PC x86_64) --\n");
    Random random{8};
    std::vector<BvhAabb> boxes;
    for (int i = 0; i < 100000; ++i) {
        BvhVec3 mn = random.point(50);
        boxes.push_back({mn, mn + vabs(random.point(0.4f))});
    }
    std::vector<BvhRay> rs;
    for (int i = 0; i < 200000; ++i) {
        BvhVec3 o = random.point(60);
        rs.push_back({o, random.point(30) - o});
    }
    double builds[3];
    Bvh4 tree;
    for (double& b : builds) {
        double t0 = nowMs();
        tree.build(boxes, 1);
        b = nowMs() - t0;
    }
    std::sort(builds, builds + 3);
    double t0 = nowMs();
    Bvh4 tree4;
    tree4.build(boxes, 4);
    double build4 = nowMs() - t0;
    check("4-thread build bit-identical to 1-thread (100k boxes)", tree4.stateHash() == tree.stateHash());

    auto moved = wave(boxes, 0.3f);
    long long refitAllocs = -1;
    double refitMs = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        if (mphys_alloc::kAvailable) mphys_alloc::begin();
        double a = nowMs();
        bool ok = tree.refit(moved);
        double b = nowMs();
        if (mphys_alloc::kAvailable) {
            mphys_alloc::end();
            refitAllocs = mphys_alloc::count.load();
        }
        (void)ok;
        refitMs = std::min(refitMs, b - a);
    }
    Bvh4 fresh;
    fresh.build(moved, 1);
    // refit keeps topology, so hashes differ from rebuild; compare queries instead
    int qmis = 0;
    for (int i = 0; i < 2000; ++i) {
        const BvhRay& ray = rs[i];
        auto test = [&](std::uint32_t p, float limit) { return bvhBoxEntry(ray, moved[p], limit); };
        if (!sameHit(tree.closest(ray, 1000, test), fresh.closest(ray, 1000, test))) ++qmis;
    }
    check("refit matches rebuild queries", qmis == 0);
    if (mphys_alloc::kAvailable)
        check("refit: 0 heap allocations", refitAllocs == 0, "allocations=" + std::to_string(refitAllocs));
    else
        std::printf("  [SKIP] allocation counter unavailable under ASan\n");

    long long queryAllocs = -1;
    std::uint64_t sink = 0;
    if (mphys_alloc::kAvailable) mphys_alloc::begin();
    for (int i = 0; i < 1000; ++i) {
        const BvhRay& ray = rs[i];
        auto h = tree.closest(ray, 1000, [&](std::uint32_t p, float limit) { return bvhBoxEntry(ray, moved[p], limit); });
        sink += h ? h->index : 0;
    }
    if (mphys_alloc::kAvailable) {
        mphys_alloc::end();
        queryAllocs = mphys_alloc::count.load();
        check("queries: 0 heap allocations", queryAllocs == 0, "allocations=" + std::to_string(queryAllocs));
    }

    double a = nowMs();
    int found = 0;
    for (const BvhRay& ray : rs) {
        auto h = tree.closest(ray, 1000, [&](std::uint32_t p, float limit) { return bvhBoxEntry(ray, moved[p], limit); });
        found += h.has_value();
        sink += h ? h->index : 0;
    }
    double fast = rs.size() / ((nowMs() - a) * 1e-3);
    a = nowMs();
    for (int i = 0; i < 1000; ++i) {
        const BvhRay& ray = rs[i];
        brute(moved.size(), 1000, [&](std::uint32_t p) { return bvhBoxEntry(ray, moved[p], 1000); });
    }
    double slow = 1000.0 / ((nowMs() - a) * 1e-3);
    std::printf("  timing: build 1T %.2f ms, build 4T %.2f ms, refit %.3f ms, tree %.3g rays/s, loop %.3g rays/s (%.1fx), %d of %zu hit, sink %llu\n",
                builds[1], build4, refitMs, fast, slow, fast / slow, found, rs.size(), (unsigned long long)sink);

    // triangle mesh refit allocations + timing
    Ball b = ball(6, {}, 1.0f, 0.2f);
    TriangleBvh4 mesh;
    mesh.build(b.points, b.faces, 4);
    auto movedPts = b.points;
    for (auto& p : movedPts) p = p * 1.1f + BvhVec3(0.01f, 0, 0);
    long long meshAllocs = -1;
    double meshRefit = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        if (mphys_alloc::kAvailable) mphys_alloc::begin();
        double s = nowMs();
        mesh.refit(movedPts, b.faces);
        double e = nowMs();
        if (mphys_alloc::kAvailable) {
            mphys_alloc::end();
            meshAllocs = mphys_alloc::count.load();
        }
        meshRefit = std::min(meshRefit, e - s);
    }
    if (mphys_alloc::kAvailable) mphys_alloc::begin();
    int mh = 0;
    for (int i = 0; i < 20000; ++i) {
        BvhVec3 o = random.point(2);
        BvhRay ray{o, random.point(0.5f) - o};
        mh += mesh.closest(ray, 100).has_value() || mesh.any(ray, 100);
    }
    if (mphys_alloc::kAvailable) {
        mphys_alloc::end();
        check("TriangleBvh4 refit + queries: 0 heap allocations", meshAllocs == 0 && mphys_alloc::count.load() == 0,
              "refit=" + std::to_string(meshAllocs) + " queries=" + std::to_string(mphys_alloc::count.load()));
    }
    double s = nowMs();
    for (int i = 0; i < 20000; ++i) {
        BvhVec3 o = random.point(2);
        BvhRay ray{o, random.point(0.5f) - o};
        sink += mesh.closest(ray, 100).has_value();
    }
    double meshQ = 20000.0 / ((nowMs() - s) * 1e-3);
    std::printf("  timing: mesh %zu triangles, refit %.3f ms, closest %.3g rays/s, hits %d, sink %llu\n", b.faces.size(),
                meshRefit, meshQ, mh, (unsigned long long)sink);
}

}  // namespace

int main() {
    std::printf("S14 BVH4 tests\n"); std::setvbuf(stdout, nullptr, _IONBF, 0);
    testBoxes();
    testTrianglesAsBoxes();
    testTiesAndRanges();
    testRounding();
    testRefit();
    testWatertight();
    testMesh();
    testDeterminism();
    testCapsules();
    testAllocAndTiming();
    std::printf("test_bvh4: %d/%d passed\n", gPass, gTotal);
    return gPass == gTotal ? 0 : 1;
}
