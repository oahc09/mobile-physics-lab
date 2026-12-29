// 4-wide BVH4 build, refit, traversal, watertight ray/triangle and exact ray/capsule.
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

#include "mphys/bvh4.hpp"

#include "mphys/snapshot.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

namespace mphys {
using namespace det;

namespace {

constexpr std::size_t kMaxBoxes = std::size_t(1) << 31;
constexpr std::uint32_t kLeaf = 1u << 31;
constexpr std::uint32_t kUnused = 0;
constexpr int kBins = 16;
constexpr std::uint32_t kLevels = Bvh4::kLevels;
constexpr float kPad = 16.0f * std::numeric_limits<float>::epsilon();
// Parts with more boxes than this are divided by all threads together, in runs of this
// length. Smaller ones go to one thread each. The tree does not depend on the threads.
constexpr std::size_t kRun = 4096;

constexpr float kInf = std::numeric_limits<float>::infinity();

inline std::uint32_t bitsOf(float v) {
    std::uint32_t b;
    std::memcpy(&b, &v, 4);
    return b;
}
inline float floatOf(std::uint32_t b) {
    float v;
    std::memcpy(&v, &b, 4);
    return v;
}
inline bool finite3(BvhVec3 p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); }

// Rust f32::total_cmp: a total order with -NaN < -inf < ... < -0 < +0 < ... < +inf < +NaN.
inline bool totalLess(float a, float b) {
    auto key = [](float v) -> std::int64_t {
        std::int32_t s;
        std::uint32_t u = bitsOf(v);
        std::memcpy(&s, &u, 4);
        std::int32_t k = s ^ static_cast<std::int32_t>(static_cast<std::uint32_t>(s >> 31) >> 1);
        return k;
    };
    return key(a) < key(b);
}

// ---------------------------------------------------------------------------
// Threads: runs independent jobs over [0, count) on up to 'threads' threads.
// Every job writes only its own slot, so results never depend on scheduling.
// ---------------------------------------------------------------------------
class BuildThreads {
public:
    explicit BuildThreads(int threads) : threads_(threads < 1 ? 1 : threads) {}
    int threads() const { return threads_; }

    template <class F>
    void run(std::size_t count, F&& fn) const {
        if (count == 0) return;
        const std::size_t workers = std::min<std::size_t>(static_cast<std::size_t>(threads_), count);
        if (workers <= 1) {
            for (std::size_t i = 0; i < count; ++i) fn(i);
            return;
        }
        // Static contiguous split in job order; each worker takes a fixed range.
        std::vector<std::thread> pool;
        pool.reserve(workers - 1);
        const std::size_t per = (count + workers - 1) / workers;
        for (std::size_t w = 1; w < workers; ++w) {
            const std::size_t b = std::min(count, w * per);
            const std::size_t e = std::min(count, b + per);
            pool.emplace_back([&fn, b, e] {
                for (std::size_t i = b; i < e; ++i) fn(i);
            });
        }
        for (std::size_t i = 0; i < std::min(count, per); ++i) fn(i);
        for (auto& t : pool) t.join();
    }

private:
    int threads_;
};

// ---------------------------------------------------------------------------
// Nodes and bounds
// ---------------------------------------------------------------------------
struct Bounds {
    BvhVec3 min;
    BvhVec3 max;
    static Bounds empty() { return {{kInf, kInf, kInf}, {-kInf, -kInf, -kInf}}; }
};


Bvh4Node emptyNode() {
    Bvh4Node n{};
    for (int a = 0; a < 3; ++a)
        for (int l = 0; l < 4; ++l) {
            n.min[a][l] = kInf;
            n.max[a][l] = -kInf;
        }
    return n;
}

void setBox(Bvh4Node& n, int lane, const Bounds& b) {
    for (int a = 0; a < 3; ++a) {
        n.min[a][lane] = b.min[a];
        n.max[a][lane] = b.max[a];
    }
}

float laneMin(const float* v) { return std::min(std::min(v[0], v[1]), std::min(v[2], v[3])); }
float laneMax(const float* v) { return std::max(std::max(v[0], v[1]), std::max(v[2], v[3])); }

Bounds nodeBounds(const Bvh4Node& n) {
    // Boxes have no NaN and no negative zero, so every processor agrees on these.
    Bounds b;
    for (int a = 0; a < 3; ++a) {
        b.min[a] = laneMin(n.min[a]);
        b.max[a] = laneMax(n.max[a]);
    }
    return b;
}

// None unless the box is finite with min <= max.
bool boundsOf(const BvhAabb& b, Bounds& out) {
    const bool valid = finite3(b.min) && finite3(b.max) && b.min.x <= b.max.x && b.min.y <= b.max.y &&
                       b.min.z <= b.max.z;
    if (!valid) return false;
    // Adding zero turns -0.0 into 0.0. Then a minimum has the same bits in any order.
    out.min = {b.min.x + 0.0f, b.min.y + 0.0f, b.min.z + 0.0f};
    out.max = {b.max.x + 0.0f, b.max.y + 0.0f, b.max.z + 0.0f};
    return true;
}

void grow(Bounds& b, const Bounds& o) {
    for (int a = 0; a < 3; ++a) {
        if (o.min[a] < b.min[a]) b.min[a] = o.min[a];
        if (o.max[a] > b.max[a]) b.max[a] = o.max[a];
    }
}

// Half the surface area, or 0 without content.
double area(const Bounds& b) {
    if (b.min.x > b.max.x) return 0.0;
    const double dx = double(b.max.x) - double(b.min.x);
    const double dy = double(b.max.y) - double(b.min.y);
    const double dz = double(b.max.z) - double(b.min.z);
    return dx * dy + dy * dz + dz * dx;
}

struct Item {
    Bounds bounds;
    std::uint32_t index;
    static Item none() { return {Bounds::empty(), 0}; }
    // Twice the centre would overflow for the largest boxes.
    BvhVec3 centre() const { return bounds.min * 0.5f + bounds.max * 0.5f; }
};

struct Part {
    std::size_t start = 0;
    std::size_t end = 0;
    Bounds all = Bounds::empty();
    Bounds centres = Bounds::empty();
    std::size_t len() const { return end - start; }

    void push(const Item& item) {
        const BvhVec3 c = item.centre();
        grow(all, item.bounds);
        grow(centres, {c, c});
        ++end;
    }
    void append(const Part& next) {
        grow(all, next.all);
        grow(centres, next.centres);
        end += next.len();
    }
};

struct Branch {
    std::vector<Bvh4Node> nodes;
    std::vector<std::array<std::uint32_t, 4>> leaves;

    std::uint32_t leaf(const Item* items, std::size_t count, std::size_t most) {
        if (most == 1) return items[0].index | kLeaf;
        // Repeat the last box. A second hit on it changes nothing.
        std::array<std::uint32_t, 4> ids{};
        for (std::size_t i = 0; i < 4; ++i) ids[i] = items[std::min(i, count - 1)].index;
        leaves.push_back(ids);
        return static_cast<std::uint32_t>(leaves.size() - 1) | kLeaf;
    }
};

// Levels of nodes that halving twice per level needs for a number of boxes.
std::uint32_t need(std::size_t boxes, std::size_t most) {
    std::uint32_t levels = 0;
    std::uint64_t room = most;
    while (room < boxes) {
        ++levels;
        room *= 4;
    }
    return levels;
}

inline std::size_t binOf(float c, float low, double scale) {
    const double v = (double(c) - double(low)) * scale;
    const std::size_t bin = v <= 0.0 ? 0 : static_cast<std::size_t>(v);
    return std::min(bin, std::size_t(kBins - 1));
}

using Bin = std::pair<Bounds, std::uint32_t>;
struct Bins {
    Bin b[3][kBins];
    Bins() {
        for (auto& axis : b)
            for (auto& bin : axis) bin = {Bounds::empty(), 0};
    }
};

// ---------------------------------------------------------------------------
// Stable partition that keeps the order in both groups.
// ---------------------------------------------------------------------------
template <class First>
std::pair<Part, Part> partition(const BuildThreads& pool, Item* items, Item* scratch, std::size_t n, First&& first) {
    auto sort = [&](const Item* in, Item* out, std::size_t len) {
        Part low, high;
        for (std::size_t i = 0; i < len; ++i) {
            const Item& item = in[i];
            if (first(item)) {
                out[low.end] = item;
                low.push(item);
            } else {
                out[len - 1 - high.end] = item;
                high.push(item);
            }
        }
        return std::make_pair(low, high);
    };
    auto putBack = [](Item* low, std::size_t lowLen, Item* high, std::size_t highLen, const Item* sorted) {
        std::copy(sorted, sorted + lowLen, low);
        const Item* second = sorted + lowLen;
        for (std::size_t i = 0; i < highLen; ++i) high[i] = second[highLen - 1 - i];
    };
    if (n <= kRun) {
        auto [low, high] = sort(items, scratch, n);
        putBack(items, low.len(), items + low.len(), high.len(), scratch);
        const std::size_t highLen = high.len();
        high.start = low.end;
        high.end = low.end + highLen;
        return {low, high};
    }
    const std::size_t runs = (n + kRun - 1) / kRun;
    std::vector<std::pair<Part, Part>> parts(runs);
    pool.run(runs, [&](std::size_t r) {
        const std::size_t b = r * kRun;
        const std::size_t len = std::min(n, b + kRun) - b;
        parts[r] = sort(items + b, scratch + b, len);
    });
    Part low, high;
    for (std::size_t r = 0; r < runs; ++r) {
        low.append(parts[r].first);
        high.append(parts[r].second);
    }
    const std::size_t highLen = high.len();
    high.start = low.end;
    high.end = low.end + highLen;
    Item* toLow = items;
    Item* toHigh = items + low.len();
    struct Copy {
        Item* low;
        std::size_t lowLen;
        Item* high;
        std::size_t highLen;
        const Item* sorted;
    };
    std::vector<Copy> copies;
    copies.reserve(runs);
    for (std::size_t r = 0; r < runs; ++r) {
        const std::size_t a = parts[r].first.len();
        const std::size_t b = parts[r].second.len();
        copies.push_back({toLow, a, toHigh, b, scratch + r * kRun});
        toLow += a;
        toHigh += b;
    }
    pool.run(runs, [&](std::size_t r) {
        const Copy& c = copies[r];
        putBack(c.low, c.lowLen, c.high, c.highLen, c.sorted);
    });
    return {low, high};
}

// Axis, bin scale and last bin of the left side with the smallest sum of area times leaves.
// The lower axis and bin win a tie. Returns false if all centres coincide.
bool cheapest(const BuildThreads& pool, const Item* items, std::size_t n, const Bounds& centres, std::size_t most,
              std::size_t& axisOut, double& scaleOut, std::size_t& binOut) {
    double extent[3], scale[3];
    bool used[3];
    for (int a = 0; a < 3; ++a) {
        extent[a] = double(centres.max[a]) - double(centres.min[a]);
        scale[a] = double(kBins) / extent[a];
        used[a] = extent[a] > 0.0;
    }
    auto fill = [&](const Item* in, std::size_t len, Bins& bins) {
        for (std::size_t i = 0; i < len; ++i) {
            const BvhVec3 c = in[i].centre();
            for (int a = 0; a < 3; ++a) {
                if (used[a]) {
                    Bin& bin = bins.b[a][binOf(c[a], centres.min[a], scale[a])];
                    grow(bin.first, in[i].bounds);
                    bin.second += 1;
                }
            }
        }
    };
    Bins bins;
    if (n <= kRun) {
        fill(items, n, bins);
    } else {
        const std::size_t runs = (n + kRun - 1) / kRun;
        std::vector<Bins> per(runs);
        pool.run(runs, [&](std::size_t r) {
            const std::size_t b = r * kRun;
            fill(items + b, std::min(n, b + kRun) - b, per[r]);
        });
        bins = per[0];
        for (std::size_t r = 1; r < runs; ++r)
            for (int a = 0; a < 3; ++a)
                for (int k = 0; k < kBins; ++k) {
                    grow(bins.b[a][k].first, per[r].b[a][k].first);
                    bins.b[a][k].second += per[r].b[a][k].second;
                }
    }
    auto leaves = [&](std::uint32_t count) { return double((std::size_t(count) + most - 1) / most); };
    bool have = false;
    double bestCost = 0.0;
    for (int a = 0; a < 3; ++a) {
        if (!used[a]) continue;
        double right[kBins] = {};
        Bounds bounds = Bounds::empty();
        std::uint32_t count = 0;
        for (int i = kBins - 1; i >= 1; --i) {
            grow(bounds, bins.b[a][i].first);
            count += bins.b[a][i].second;
            right[i] = area(bounds) * leaves(count);
        }
        bounds = Bounds::empty();
        count = 0;
        for (int i = 0; i < kBins - 1; ++i) {
            grow(bounds, bins.b[a][i].first);
            count += bins.b[a][i].second;
            if (count == 0 || std::size_t(count) == n) continue;
            const double cost = area(bounds) * leaves(count) + right[i + 1];
            if (!have || cost < bestCost) {
                have = true;
                bestCost = cost;
                axisOut = std::size_t(a);
                scaleOut = scale[a];
                binOut = std::size_t(i);
            }
        }
    }
    return have;
}

// Sorts the items of a part into two parts, neither of them empty.
std::pair<Part, Part> split(const BuildThreads& pool, Item* items, Item* scratch, const Part& part, bool halve,
                            std::size_t most) {
    Item* in = items + part.start;
    Item* sc = scratch + part.start;
    const std::size_t n = part.len();
    std::size_t axis = 0, bin = 0;
    double scale = 0.0;
    const bool cut = !halve && cheapest(pool, in, n, part.centres, most, axis, scale, bin);
    std::pair<Part, Part> result;
    if (cut) {
        const float first = part.centres.min[static_cast<int>(axis)];
        const int ax = static_cast<int>(axis);
        result = partition(pool, in, sc, n, [&](const Item& item) { return binOf(item.centre()[ax], first, scale) <= bin; });
    } else {
        double size[3];
        for (int a = 0; a < 3; ++a) size[a] = double(part.centres.max[a]) - double(part.centres.min[a]);
        const int ax = (size[0] >= size[1] && size[0] >= size[2]) ? 0 : (size[1] >= size[2] ? 1 : 2);
        auto order = [&](float ca, std::uint32_t ia, float cb, std::uint32_t ib) {
            if (totalLess(ca, cb)) return true;
            if (totalLess(cb, ca)) return false;
            return ia < ib;
        };
        std::vector<std::pair<float, std::uint32_t>> keys(n);
        for (std::size_t i = 0; i < n; ++i) keys[i] = {in[i].centre()[ax], in[i].index};
        std::nth_element(keys.begin(), keys.begin() + static_cast<std::ptrdiff_t>(n / 2), keys.end(),
                         [&](const auto& a, const auto& b) { return order(a.first, a.second, b.first, b.second); });
        const auto middle = keys[n / 2];
        result = partition(pool, in, sc, n, [&](const Item& item) {
            return order(item.centre()[ax], item.index, middle.first, middle.second);
        });
    }
    result.first.start += part.start;
    result.first.end += part.start;
    result.second.start += part.start;
    result.second.end += part.start;
    return result;
}

// Sorts the items of a part into the parts of its up to four children.
int divide(const BuildThreads& pool, Item* items, Item* scratch, const Part& part, std::uint32_t levels,
           std::size_t most, Part parts[4]) {
    for (int i = 0; i < 4; ++i) parts[i] = Part{};
    if (most == 1 && part.len() <= 4) {
        for (std::size_t i = 0; i < part.len(); ++i) {
            parts[i].start = part.start + i;
            parts[i].end = part.start + i;
            parts[i].push(items[part.start + i]);
        }
        return static_cast<int>(part.len());
    }
    const bool halve = need(part.len(), most) >= levels;
    parts[0] = part;
    int count = 1;
    while (count < 4) {
        auto size = [&](const Part& p) { return halve ? double(p.len()) : area(p.all); };
        bool have = false;
        double widest = 0.0;
        int at = 0;
        for (int i = 0; i < count; ++i) {
            if (parts[i].len() > most && (!have || size(parts[i]) > widest)) {
                have = true;
                widest = size(parts[i]);
                at = i;
            }
        }
        if (!have) break;
        auto [low, high] = split(pool, items, scratch, parts[at], halve, most);
        for (int i = count - 1; i >= at + 1; --i) parts[i + 1] = parts[i];
        parts[at] = low;
        parts[at + 1] = high;
        ++count;
    }
    return count;
}

// Adds the node of a part and everything below it, each node before its children.
std::uint32_t growBranch(Branch& branch, Item* items, Item* scratch, const Part& part, std::uint32_t levels,
                         std::size_t most) {
    const BuildThreads serial(1);
    const std::size_t at = branch.nodes.size();
    branch.nodes.push_back(emptyNode());
    Part parts[4];
    const int count = divide(serial, items, scratch, part, levels, most, parts);
    for (int lane = 0; lane < count; ++lane) {
        const Part& p = parts[lane];
        setBox(branch.nodes[at], lane, p.all);
        branch.nodes[at].links[lane] = p.len() <= most ? branch.leaf(items + p.start, p.len(), most)
                                                       : growBranch(branch, items, scratch, p, levels - 1, most);
    }
    return static_cast<std::uint32_t>(at);
}

struct SmallJob {
    std::size_t at = 0;
    int lane = 0;
    Part part;
    std::uint32_t levels = 0;
    Item* items = nullptr;
    Item* scratch = nullptr;
    Branch branch;
};

// The nodes of a tree with up to 'most' boxes in a leaf, and the leaves unless most is 1.
void buildTree(const BuildThreads& pool, std::vector<Item>& items, std::size_t most, std::vector<Bvh4Node>& outNodes,
               std::vector<std::array<std::uint32_t, 4>>& outLeaves) {
    outNodes.clear();
    outLeaves.clear();
    if (items.empty()) return;
    std::vector<Item> scratch(items.size(), Item::none());
    const std::size_t runs = (items.size() + kRun - 1) / kRun;
    std::vector<Part> per(runs);
    pool.run(runs, [&](std::size_t r) {
        Part part;
        const std::size_t b = r * kRun;
        part.start = b;
        part.end = b;
        for (std::size_t i = b; i < std::min(items.size(), b + kRun); ++i) part.push(items[i]);
        per[r] = part;
    });
    Part whole;
    for (const Part& p : per) whole.append(p);

    Branch top;
    std::vector<SmallJob> small;
    struct Large {
        std::size_t at;
        Part part;
        std::uint32_t levels;
    };
    std::vector<Large> large;
    if (whole.len() > kRun) {
        top.nodes.push_back(emptyNode());
        large.push_back({0, whole, kLevels});
    } else {
        SmallJob j;
        j.part = whole;
        j.levels = kLevels;
        small.push_back(std::move(j));
    }
    while (!large.empty()) {
        const Large cur = large.back();
        large.pop_back();
        Part parts[4];
        const int count = divide(pool, items.data(), scratch.data(), cur.part, cur.levels, most, parts);
        for (int lane = 0; lane < count; ++lane) {
            const Part& p = parts[lane];
            setBox(top.nodes[cur.at], lane, p.all);
            if (p.len() > kRun) {
                const std::size_t child = top.nodes.size();
                top.nodes[cur.at].links[lane] = static_cast<std::uint32_t>(child);
                top.nodes.push_back(emptyNode());
                large.push_back({child, p, cur.levels - 1});
            } else if (p.len() > most) {
                SmallJob j;
                j.at = cur.at;
                j.lane = lane;
                j.part = p;
                j.levels = cur.levels - 1;
                small.push_back(std::move(j));
            } else {
                top.nodes[cur.at].links[lane] = top.leaf(items.data() + p.start, p.len(), most);
            }
        }
    }

    std::stable_sort(small.begin(), small.end(), [](const SmallJob& a, const SmallJob& b) { return a.part.start < b.part.start; });
    for (SmallJob& j : small) {
        j.items = items.data() + j.part.start;
        j.scratch = scratch.data() + j.part.start;
        j.part.end = j.part.len();
        j.part.start = 0;
    }
    pool.run(small.size(), [&](std::size_t i) {
        SmallJob& j = small[i];
        j.branch.nodes.reserve(j.part.len() / most / 2 + 1);
        growBranch(j.branch, j.items, j.scratch, j.part, j.levels, most);
    });

    std::size_t nodes = 0, leaves = 0;
    for (const SmallJob& j : small) {
        nodes += j.branch.nodes.size();
        leaves += j.branch.leaves.size();
    }
    top.nodes.reserve(top.nodes.size() + nodes);
    top.leaves.reserve(top.leaves.size() + leaves);
    for (const SmallJob& j : small) {
        const std::uint32_t first = static_cast<std::uint32_t>(top.nodes.size());
        const std::uint32_t firstLeaf = static_cast<std::uint32_t>(top.leaves.size());
        if (first > 0) top.nodes[j.at].links[j.lane] = first;
        for (const Bvh4Node& node : j.branch.nodes) {
            Bvh4Node copy = node;
            for (int l = 0; l < 4; ++l) {
                const std::uint32_t link = node.links[l];
                if (link == kUnused) continue;
                if ((link & kLeaf) == 0) copy.links[l] = link + first;
                else if (most == 1) copy.links[l] = link;
                else copy.links[l] = link + firstLeaf;
            }
            top.nodes.push_back(copy);
        }
        top.leaves.insert(top.leaves.end(), j.branch.leaves.begin(), j.branch.leaves.end());
    }
    outNodes = std::move(top.nodes);
    outLeaves = std::move(top.leaves);
}

// Computes all boxes anew from those of the leaves.
template <class Leaf>
void refitNodes(std::vector<Bvh4Node>& nodes, Leaf&& leaf) {
    // Children come after their node, so theirs are done first.
    for (std::size_t i = nodes.size(); i-- > 0;) {
        Bvh4Node node = nodes[i];
        for (int lane = 0; lane < 4; ++lane) {
            const std::uint32_t link = node.links[lane];
            if (link == kUnused) continue;
            if ((link & kLeaf) == 0) {
                const Bounds b = nodeBounds(nodes[link]);
                setBox(node, lane, b);
            } else {
                const Bounds b = leaf(link & ~kLeaf);
                setBox(node, lane, b);
            }
        }
        nodes[i] = node;
    }
}

std::uint32_t depthOf(const std::vector<Bvh4Node>& nodes, std::size_t at) {
    std::uint32_t below = 0;
    for (int l = 0; l < 4; ++l) {
        const std::uint32_t link = nodes[at].links[l];
        if (link == kUnused || (link & kLeaf) != 0) continue;
        below = std::max(below, depthOf(nodes, link));
    }
    return 1 + below;
}

// ---------------------------------------------------------------------------
// Traversal
// ---------------------------------------------------------------------------
struct Slab {
    Float4 origin[3];
    Float4 inverse[3];
    bool back[3];
    float scale;
};

Slab makeSlab(const BvhRay& ray) {
    const float ax = std::fabs(ray.dir.x), ay = std::fabs(ray.dir.y), az = std::fabs(ray.dir.z);
    const float largest = std::max(ax, std::max(ay, az));
    // The reciprocal of a component below about 2^-128 is infinite. Scale a very short
    // direction up by a power of two so the largest component is big enough for the others.
    const float limit = std::ldexp(1.0f, -100);
    Slab s;
    s.scale = largest < limit ? std::ldexp(1.0f, -63) : 1.0f;
    const float inv[3] = {1.0f / (ray.dir.x / s.scale), 1.0f / (ray.dir.y / s.scale), 1.0f / (ray.dir.z / s.scale)};
    for (int a = 0; a < 3; ++a) {
        s.origin[a] = Float4::splat(ray.origin[a]);
        s.inverse[a] = Float4::splat(inv[a]);
        s.back[a] = inv[a] < 0.0f;
    }
    return s;
}

// Scaled distances at which the ray enters the widened boxes, and a bit for each lane
// where it does so before limit, which is scaled as well.
std::uint32_t enter(const Slab& s, const Bvh4Node& node, float limit, float nearOut[4]) {
    Float4 reach = Float4::splat(std::numeric_limits<float>::min());
    Float4 low[3], high[3];
    for (int a = 0; a < 3; ++a) {
        low[a] = Float4::load(node.min[a]) - s.origin[a];
        high[a] = Float4::load(node.max[a]) - s.origin[a];
        // None of these is NaN, so max is the same on every processor.
        reach = max4(reach, max4(-low[a], high[a]));
    }
    const Float4 pad = reach * Float4::splat(kPad);
    Float4 near = Float4::zero();
    Float4 far = Float4::splat(kInf);
    for (int a = 0; a < 3; ++a) {
        const Float4 lo = low[a] - pad;
        const Float4 hi = high[a] + pad;
        const Float4 first = (s.back[a] ? hi : lo) * s.inverse[a];
        const Float4 last = (s.back[a] ? lo : hi) * s.inverse[a];
        // A ray in the plane of a face gives 0 * inf = NaN. Both comparisons then fail and
        // leave the range open. Vector minimums treat NaN differently on each CPU.
        near = select(cmpgt(first, near), first, near);
        far = select(cmplt(last, far), last, far);
    }
    near = near * Float4::splat(1.0f - kPad);
    const Uint4 inside = cmple(near, far * Float4::splat(1.0f + kPad)) & cmple(near, Float4::splat(limit));
    near.store(nearOut);
    return movemask(inside);
}

}  // namespace


float Bvh4::nextUpNonNegative(float t) {
    if (t == 0.0f) return floatOf(1);
    return floatOf(bitsOf(t) + 1);
}

void Bvh4::offer(std::optional<Bvh4Hit>& best, float& limit, float t, std::uint32_t index, float tMax) {
    const bool better = !best || t < best->t || (t == best->t && index < best->index);
    if (t >= 0.0f && t < tMax && better) {
        best = Bvh4Hit{t, index};
        // A tie must still pass a test for less than the limit.
        const float up = nextUpNonNegative(t);
        limit = up < tMax ? up : tMax;
    }
}

void Bvh4::walkRaw(const Bvh4Node* nodes, std::size_t count, bool sort, const BvhRay& ray, float tMax, void* ctx,
                   VisitFn visit) {
    if (count == 0 || !finite3(ray.origin) || !finite3(ray.dir) || ray.dir == BvhVec3{} || std::isnan(tMax)) return;
    const Slab slab = makeSlab(ray);
    float limit = tMax * slab.scale;
    std::pair<std::uint32_t, float> stack[kStack];
    std::size_t depth = 0;
    std::uint32_t link = 0;
    for (;;) {
        if ((link & kLeaf) == 0) {
            float near[4];
            std::uint32_t lanes = enter(slab, nodes[link], limit, near);
            const std::size_t bottom = depth;
            while (lanes != 0) {
                const int lane = __builtin_ctz(lanes) & 3;
                lanes &= lanes - 1;
                // Keep the nearest on top. A tie goes to the lower lane.
                std::size_t at = depth;
                while (sort && at > bottom && stack[at - 1].second <= near[lane]) {
                    stack[at] = stack[at - 1];
                    --at;
                }
                stack[at] = {nodes[link].links[lane], near[lane]};
                ++depth;
            }
        } else {
            float next = 0.0f;
            if (!visit(ctx, link & ~kLeaf, &next)) return;
            limit = next * slab.scale;
        }
        for (;;) {
            if (depth == 0) return;
            --depth;
            if (stack[depth].second <= limit) {
                link = stack[depth].first;
                break;
            }
        }
    }
}

namespace {

// Reads all boxes. Fails on the first bad one.
template <class BoundsFn>
bool makeItems(const BuildThreads& pool, std::size_t count, BoundsFn&& bounds, std::vector<Item>& out) {
    if (count > kMaxBoxes) return false;
    out.assign(count, Item::none());
    const std::size_t runs = (count + kRun - 1) / kRun;
    std::vector<std::size_t> bad(runs, std::numeric_limits<std::size_t>::max());
    pool.run(runs, [&](std::size_t r) {
        const std::size_t b = r * kRun;
        for (std::size_t i = b; i < std::min(count, b + kRun); ++i) {
            Bounds bb;
            if (!bounds(i, bb)) {
                bad[r] = i;
                return;
            }
            out[i] = Item{bb, static_cast<std::uint32_t>(i)};
        }
    });
    for (std::size_t r = 0; r < runs; ++r)
        if (bad[r] != std::numeric_limits<std::size_t>::max()) return false;
    return true;
}

bool cornersOf(const BvhVec3* positions, std::size_t positionCount, const std::uint32_t* tri, BvhVec3 out[3]) {
    for (int k = 0; k < 3; ++k) {
        if (tri[k] >= positionCount) return false;
        out[k] = positions[tri[k]];
        if (!std::isfinite(out[k].x) || !std::isfinite(out[k].y) || !std::isfinite(out[k].z)) return false;
    }
    return true;
}

Bvh4TriangleBlock makeBlock(const std::uint32_t indices[4], const BvhVec3* positions, std::size_t positionCount,
                            const std::array<std::uint32_t, 3>* triangles) {
    Bvh4TriangleBlock block{};
    for (int lane = 0; lane < 4; ++lane) {
        block.indices[lane] = indices[lane];
        BvhVec3 c[3];
        if (!cornersOf(positions, positionCount, triangles[indices[lane]].data(), c)) c[0] = c[1] = c[2] = BvhVec3{};
        for (int corner = 0; corner < 3; ++corner)
            for (int axis = 0; axis < 3; ++axis) block.corners[corner][axis][lane] = c[corner][axis];
    }
    return block;
}

Bounds blockBounds(const Bvh4TriangleBlock& b) {
    Bounds out;
    for (int axis = 0; axis < 3; ++axis) {
        float lo = kInf, hi = -kInf;
        for (int corner = 0; corner < 3; ++corner)
            for (int lane = 0; lane < 4; ++lane) {
                // The corners are finite. Adding zero turns -0.0 into 0.0.
                const float v = b.corners[corner][axis][lane] + 0.0f;
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        out.min[axis] = lo;
        out.max[axis] = hi;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Watertight ray/triangle
// ---------------------------------------------------------------------------
struct Shear {
    BvhVec3 origin;
    int kx = 0, ky = 1, kz = 2;
    float sx = 0, sy = 0, dz = 0;
};

struct Edges {
    float areas[3];
    float x[3];
    float y[3];
};

bool shearNew(const BvhRay& ray, Shear& s) {
    const BvhVec3 d = ray.dir;
    const float size[3] = {std::fabs(d.x), std::fabs(d.y), std::fabs(d.z)};
    const int kz = (size[0] >= size[1] && size[0] >= size[2]) ? 0 : (size[1] >= size[2] ? 1 : 2);
    if (!(d[kz] != 0.0f)) return false;
    s.origin = ray.origin;
    s.kz = kz;
    s.kx = (kz + 1) % 3;
    s.ky = (kz + 2) % 3;
    s.sx = d[s.kx] / d[kz];
    s.sy = d[s.ky] / d[kz];
    s.dz = d[kz];
    return true;
}

std::optional<std::tuple<float, float, float>> shearFinish(const Shear& s, float tMax, const Edges& e,
                                                           const float alongIn[3]) {
    double u = e.areas[0], v = e.areas[1], w = e.areas[2];
    // Rounding keeps the sign of a difference of products but can round it to zero.
    // Products of f32 are exact in f64.
    if (u == 0.0 || v == 0.0 || w == 0.0) {
        auto edge = [](float p, float q, float r, float t) { return double(p) * double(q) - double(r) * double(t); };
        u = edge(e.x[2], e.y[1], e.y[2], e.x[1]);
        v = edge(e.x[0], e.y[2], e.y[0], e.x[2]);
        w = edge(e.x[1], e.y[0], e.y[1], e.x[0]);
    }
    if ((u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0)) return std::nullopt;
    const double det = u + v + w;
    if (det == 0.0) return std::nullopt;
    const double along = u * double(alongIn[0]) + v * double(alongIn[1]) + w * double(alongIn[2]);
    const float t = static_cast<float>(along / (det * double(s.dz)));
    if (t > 0.0f && t < tMax) return std::make_tuple(t, static_cast<float>(v / det), static_cast<float>(w / det));
    return std::nullopt;
}

// Calls accept for the lanes whose edges do not rule out a hit. Returns whether it did.
template <class Accept>
bool shearBlock(const Shear& s, const Bvh4TriangleBlock& block, Accept&& accept) {
    const Float4 ox = Float4::splat(s.origin[s.kx]);
    const Float4 oy = Float4::splat(s.origin[s.ky]);
    const Float4 oz = Float4::splat(s.origin[s.kz]);
    const Float4 sx = Float4::splat(s.sx);
    const Float4 sy = Float4::splat(s.sy);
    Float4 px[3], py[3], pz[3];
    for (int c = 0; c < 3; ++c) {
        const Float4 along = Float4::load(block.corners[c][s.kz]) - oz;
        px[c] = (Float4::load(block.corners[c][s.kx]) - ox) - sx * along;
        py[c] = (Float4::load(block.corners[c][s.ky]) - oy) - sy * along;
        pz[c] = along;
    }
    const Float4 u = px[2] * py[1] - py[2] * px[1];
    const Float4 v = px[0] * py[2] - py[0] * px[2];
    const Float4 w = px[1] * py[0] - py[1] * px[0];
    const Float4 zero = Float4::zero();
    const Uint4 negative = cmplt(u, zero) | cmplt(v, zero) | cmplt(w, zero);
    const Uint4 positive = cmpgt(u, zero) | cmpgt(v, zero) | cmpgt(w, zero);
    // An edge of zero can only turn into the sign of its exact value. It cannot bring a
    // lane back that already has both signs.
    std::uint32_t lanes = (~movemask(negative & positive)) & 15u;
    float ua[4], va[4], wa[4], xa[3][4], ya[3][4], za[3][4];
    u.store(ua);
    v.store(va);
    w.store(wa);
    for (int c = 0; c < 3; ++c) {
        px[c].store(xa[c]);
        py[c].store(ya[c]);
        pz[c].store(za[c]);
    }
    while (lanes != 0) {
        const int lane = __builtin_ctz(lanes) & 3;
        lanes &= lanes - 1;
        Edges e;
        e.areas[0] = ua[lane];
        e.areas[1] = va[lane];
        e.areas[2] = wa[lane];
        for (int c = 0; c < 3; ++c) {
            e.x[c] = xa[c][lane];
            e.y[c] = ya[c][lane];
        }
        const float along[3] = {za[0][lane], za[1][lane], za[2][lane]};
        if (accept(lane, e, along)) return true;
    }
    return false;
}

}  // namespace

// ---------------------------------------------------------------------------
// Bvh4 members
// ---------------------------------------------------------------------------
bool Bvh4::build(const BvhAabb* boxes, std::size_t count, int threads) {
    nodes_.clear();
    boxes_ = 0;
    const BuildThreads pool(threads);
    std::vector<Item> items;
    if (!makeItems(pool, count, [&](std::size_t i, Bounds& b) { return boundsOf(boxes[i], b); }, items)) return false;
    std::vector<std::array<std::uint32_t, 4>> leaves;
    buildTree(pool, items, 1, nodes_, leaves);
    boxes_ = count;
    return true;
}

bool Bvh4::refit(const BvhAabb* boxes, std::size_t count) {
    if (count != boxes_) return false;
    for (std::size_t i = 0; i < count; ++i) {
        Bounds b;
        if (!boundsOf(boxes[i], b)) return false;
    }
    refitNodes(nodes_, [&](std::uint32_t index) {
        Bounds b;
        boundsOf(boxes[index], b);
        return b;
    });
    return true;
}

std::uint32_t Bvh4::depth() const { return nodes_.empty() ? 0 : depthOf(nodes_, 0); }

std::uint64_t Bvh4::stateHash() const {
    std::uint64_t h = kFnv1a64Offset;
    hashU64(h, boxes_);
    hashU64(h, nodes_.size());
    if (!nodes_.empty()) hashBytes(h, nodes_.data(), nodes_.size() * sizeof(Bvh4Node));
    return h;
}

// ---------------------------------------------------------------------------
// TriangleBvh4 members
// ---------------------------------------------------------------------------
bool TriangleBvh4::build(const BvhVec3* positions, std::size_t positionCount, const std::uint32_t* triangles,
                         std::size_t triangleCount, int threads) {
    nodes_.clear();
    blocks_.clear();
    triangles_.clear();
    positionCount_ = 0;
    const BuildThreads pool(threads);
    std::vector<Item> items;
    const bool ok = makeItems(
        pool, triangleCount,
        [&](std::size_t i, Bounds& b) {
            BvhVec3 c[3];
            if (!cornersOf(positions, positionCount, triangles + 3 * i, c)) return false;
            BvhAabb box;
            for (int a = 0; a < 3; ++a) {
                box.min[a] = std::min(c[0][a], std::min(c[1][a], c[2][a]));
                box.max[a] = std::max(c[0][a], std::max(c[1][a], c[2][a]));
            }
            return boundsOf(box, b);
        },
        items);
    if (!ok) return false;
    std::vector<std::array<std::uint32_t, 4>> leaves;
    buildTree(pool, items, 4, nodes_, leaves);
    triangles_.resize(triangleCount);
    for (std::size_t i = 0; i < triangleCount; ++i)
        triangles_[i] = {triangles[3 * i], triangles[3 * i + 1], triangles[3 * i + 2]};
    blocks_.resize(leaves.size());
    const std::size_t runs = (leaves.size() + kRun - 1) / kRun;
    pool.run(runs, [&](std::size_t r) {
        for (std::size_t i = r * kRun; i < std::min(leaves.size(), (r + 1) * kRun); ++i)
            blocks_[i] = makeBlock(leaves[i].data(), positions, positionCount, triangles_.data());
    });
    positionCount_ = positionCount;
    return true;
}

bool TriangleBvh4::refit(const BvhVec3* positions, std::size_t positionCount, const std::uint32_t* triangles,
                         std::size_t triangleCount) {
    if (triangleCount != triangles_.size()) return false;
    for (std::size_t i = 0; i < triangleCount; ++i) {
        BvhVec3 c[3];
        if (!cornersOf(positions, positionCount, triangles + 3 * i, c)) return false;
    }
    for (std::size_t i = 0; i < triangleCount; ++i) {
        const std::array<std::uint32_t, 3> t = {triangles[3 * i], triangles[3 * i + 1], triangles[3 * i + 2]};
        triangles_[i] = t;
    }
    for (Bvh4TriangleBlock& block : blocks_) block = makeBlock(block.indices, positions, positionCount, triangles_.data());
    refitNodes(nodes_, [&](std::uint32_t block) { return blockBounds(blocks_[block]); });
    positionCount_ = positionCount;
    return true;
}

std::optional<Bvh4TriangleHit> TriangleBvh4::closest(const BvhRay& ray, float tMax) const {
    Shear shear;
    if (!shearNew(ray, shear)) return std::nullopt;
    std::optional<Bvh4TriangleHit> best;
    float limit = tMax;
    auto offer = [&](float t, std::uint32_t index, float u, float v) {
        const bool better = !best || t < best->t || (t == best->t && index < best->triangle);
        if (t >= 0.0f && t < tMax && better) {
            best = Bvh4TriangleHit{t, index, u, v};
            const float up = Bvh4::nextUpNonNegative(t);
            limit = up < tMax ? up : tMax;
        }
    };
    struct Ctx {
        const TriangleBvh4* self;
        const Shear* shear;
        decltype(offer)* offerFn;
        float* limit;
    } ctx{this, &shear, &offer, &limit};
    Bvh4::walkRaw(
        nodes_.data(), nodes_.size(), true, ray, tMax, &ctx,
        [](void* p, std::uint32_t block, float* out) {
            Ctx& c = *static_cast<Ctx*>(p);
            const Bvh4TriangleBlock& b = c.self->blocks_[block];
            shearBlock(*c.shear, b, [&](int lane, const Edges& e, const float along[3]) {
                if (auto hit = shearFinish(*c.shear, *c.limit, e, along))
                    (*c.offerFn)(std::get<0>(*hit), b.indices[lane], std::get<1>(*hit), std::get<2>(*hit));
                return false;
            });
            *out = *c.limit;
            return true;
        });
    return best;
}

bool TriangleBvh4::any(const BvhRay& ray, float tMax) const {
    Shear shear;
    if (!shearNew(ray, shear)) return false;
    bool found = false;
    struct Ctx {
        const TriangleBvh4* self;
        const Shear* shear;
        bool* found;
        float tMax;
    } ctx{this, &shear, &found, tMax};
    Bvh4::walkRaw(nodes_.data(), nodes_.size(), false, ray, tMax, &ctx,
                  [](void* p, std::uint32_t block, float* out) {
                      Ctx& c = *static_cast<Ctx*>(p);
                      *c.found = shearBlock(*c.shear, c.self->blocks_[block], [&](int, const Edges& e, const float along[3]) {
                          return shearFinish(*c.shear, c.tMax, e, along).has_value();
                      });
                      *out = c.tMax;
                      return !*c.found;
                  });
    return found;
}

std::uint32_t TriangleBvh4::depth() const { return nodes_.empty() ? 0 : depthOf(nodes_, 0); }

std::uint64_t TriangleBvh4::stateHash() const {
    std::uint64_t h = kFnv1a64Offset;
    hashU64(h, triangles_.size());
    hashU64(h, nodes_.size());
    hashU64(h, blocks_.size());
    if (!nodes_.empty()) hashBytes(h, nodes_.data(), nodes_.size() * sizeof(Bvh4Node));
    if (!blocks_.empty()) hashBytes(h, blocks_.data(), blocks_.size() * sizeof(Bvh4TriangleBlock));
    for (const auto& t : triangles_)
        for (int k = 0; k < 3; ++k) hashU32(h, t[k]);
    return h;
}

// ---------------------------------------------------------------------------
// Scalar geometry
// ---------------------------------------------------------------------------
BvhRay BvhRay::make(BvhVec3 o, BvhVec3 d) {
    const float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    if (std::isfinite(len) && len > 0.0f) return {o, {d.x / len, d.y / len, d.z / len}};
    return {o, {0.0f, 0.0f, -1.0f}};
}

std::optional<std::pair<float, float>> BvhAabb::intersect(const BvhRay& ray, float tMin, float tMax) const {
    auto fin = [](BvhVec3 p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); };
    if (!fin(ray.origin) || !fin(ray.dir) || ray.dir == BvhVec3{} || !fin(min) || !fin(max) ||
        !(min.x <= max.x && min.y <= max.y && min.z <= max.z) || std::isnan(tMin) || std::isnan(tMax) || tMin > tMax)
        return std::nullopt;
    float near = tMin, far = tMax;
    for (int axis = 0; axis < 3; ++axis) {
        const float origin = ray.origin[axis];
        const float direction = ray.dir[axis];
        if (direction == 0.0f) {
            if (origin < min[axis] || origin > max[axis]) return std::nullopt;
            continue;
        }
        const float a = (min[axis] - origin) / direction;
        const float b = (max[axis] - origin) / direction;
        near = std::max(near, std::min(a, b));
        far = std::min(far, std::max(a, b));
        if (far < near) return std::nullopt;
    }
    return std::make_pair(near, far);
}

std::optional<float> bvhBoxEntry(const BvhRay& ray, const BvhAabb& box, float tMax) {
    auto hit = box.intersect(ray, 0.0f, tMax);
    if (!hit || !(hit->first < tMax)) return std::nullopt;
    return hit->first;
}

std::optional<std::tuple<float, float, float>> rayTriangle(const BvhRay& ray, float tMax, BvhVec3 a, BvhVec3 b,
                                                           BvhVec3 c) {
    Shear shear;
    if (!shearNew(ray, shear)) return std::nullopt;
    const BvhVec3 p[3] = {a - ray.origin, b - ray.origin, c - ray.origin};
    Edges e;
    for (int k = 0; k < 3; ++k) {
        const float along = p[k][shear.kz];
        e.x[k] = p[k][shear.kx] - shear.sx * along;
        e.y[k] = p[k][shear.ky] - shear.sy * along;
    }
    e.areas[0] = e.x[2] * e.y[1] - e.y[2] * e.x[1];
    e.areas[1] = e.x[0] * e.y[2] - e.y[0] * e.x[2];
    e.areas[2] = e.x[1] * e.y[0] - e.y[1] * e.x[0];
    const float along[3] = {p[0][shear.kz], p[1][shear.kz], p[2][shear.kz]};
    return shearFinish(shear, tMax, e, along);
}

namespace {
struct D3 {
    double x, y, z;
    D3 operator-(const D3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    D3 operator+(const D3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    D3 operator*(double s) const { return {x * s, y * s, z * s}; }
    D3 operator/(double s) const { return {x / s, y / s, z / s}; }
    double dot(const D3& o) const { return x * o.x + y * o.y + z * o.z; }
    D3 cross(const D3& o) const { return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x}; }
    double lengthSquared() const { return dot(*this); }
    double length() const { return std::sqrt(lengthSquared()); }
};
D3 d3(BvhVec3 p) { return {double(p.x), double(p.y), double(p.z)}; }
}  // namespace

std::optional<Bvh4CapsuleHit> rayCapsule(const BvhRay& ray, float tMax, BvhVec3 a, BvhVec3 b, float radius) {
    auto fin = [](BvhVec3 p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); };
    if (!fin(ray.origin) || !fin(ray.dir) || !fin(a) || !fin(b) || !std::isfinite(radius) || !(radius > 0.0f) ||
        ray.dir == BvhVec3{})
        return std::nullopt;
    const D3 d = d3(ray.dir);
    const D3 fromA = d3(ray.origin) - d3(a);
    const D3 axis = d3(b) - d3(a);
    const double length2 = axis.lengthSquared();
    const double radius2 = double(radius) * double(radius);
    double turn = 0.0, start = 0.0;
    if (length2 > 0.0) {
        turn = d.dot(axis);
        start = fromA.dot(axis);
    }
    auto flat = [&](D3 v, double along) { return length2 > 0.0 ? v - axis * (along / length2) : v; };
    const D3 across = flat(d, turn);
    const D3 aside = flat(fromA, start);
    const double speed2 = across.lengthSquared();
    // The cross product keeps more digits than the usual difference of two products.
    const double under = radius2 * speed2 - across.cross(aside).lengthSquared();
    if (under < 0.0 || (speed2 == 0.0 && aside.lengthSquared() > radius2)) return std::nullopt;
    const double middle = -across.dot(aside);
    const double half = std::sqrt(under);
    auto crossing = [&](double side, double& t, D3& normal) -> bool {
        t = speed2 > 0.0 ? (middle + side * half) / speed2 : side * std::numeric_limits<double>::infinity();
        const double along = length2 > 0.0 ? start + turn * t : -1.0;
        if (along >= 0.0 && along <= length2) {
            normal = fromA + d * t - axis * (along / length2);
            return true;
        }
        const D3 fromEnd = along > length2 ? fromA - axis : fromA;
        const double d2 = d.lengthSquared();
        const double nearest = fromEnd.dot(d) / d2;
        const double u = radius2 - (fromEnd - d * nearest).lengthSquared();
        if (u < 0.0) return false;
        t = side * std::sqrt(u / d2) - nearest;
        normal = fromEnd + d * t;
        return true;
    };
    double t = 0.0;
    D3 normal{};
    if (!crossing(-1.0, t, normal)) return std::nullopt;
    if (static_cast<float>(t) <= 0.0f) {
        if (!crossing(1.0, t, normal)) return std::nullopt;
    }
    const float tf = static_cast<float>(t);
    if (tf > 0.0f && tf < tMax) {
        const D3 n = normal / normal.length();
        return Bvh4CapsuleHit{tf, {static_cast<float>(n.x), static_cast<float>(n.y), static_cast<float>(n.z)}};
    }
    return std::nullopt;
}

BvhAabb capsuleBox(BvhVec3 a, BvhVec3 b, float radius) {
    // One step of f32 away from zero is more than the rounding of a sum or difference.
    auto growOut = [](float v) { return std::fabs(v) * std::numeric_limits<float>::epsilon() + floatOf(1); };
    BvhAabb box;
    for (int i = 0; i < 3; ++i) {
        const float lo = std::min(a[i], b[i]) - radius;
        const float hi = std::max(a[i], b[i]) + radius;
        box.min[i] = lo - growOut(lo);
        box.max[i] = hi + growOut(hi);
    }
    return box;
}

}  // namespace mphys
