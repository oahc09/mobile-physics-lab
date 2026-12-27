#include "mphys/broadphase.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace mphys {

std::vector<BroadphasePair> queryPairsBruteForce(const std::vector<AABB3D>& boxes) {
    std::vector<BroadphasePair> pairs;
    const int n = static_cast<int>(boxes.size());
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (boxes[i].overlaps(boxes[j])) {
                pairs.emplace_back(i, j);
            }
        }
    }
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

// ============================================================================
// DynamicBVH
// ============================================================================
DynamicBVH::DynamicBVH(double fatMargin) : fatMargin_(std::max(0.0, fatMargin)) {}

void DynamicBVH::clear() {
    root_ = -1;
    nodes_.clear();
    freeList_.clear();
    leafNodes_.clear();
}

int DynamicBVH::allocateNode() {
    if (!freeList_.empty()) {
        int id = freeList_.back();
        freeList_.pop_back();
        nodes_[id] = Node{};
        return id;
    }
    int id = static_cast<int>(nodes_.size());
    nodes_.push_back(Node{});
    return id;
}

void DynamicBVH::freeNode(int nodeId) {
    nodes_[nodeId].height = -1;
    nodes_[nodeId].parent = -1;
    nodes_[nodeId].left = -1;
    nodes_[nodeId].right = -1;
    nodes_[nodeId].objectId = -1;
    freeList_.push_back(nodeId);
}

int DynamicBVH::insert(int objectId, const AABB3D& tightBox) {
    int leaf = allocateNode();
    nodes_[leaf].tightBox = tightBox;
    nodes_[leaf].fatBox = tightBox.expanded(fatMargin_);
    nodes_[leaf].objectId = objectId;
    nodes_[leaf].height = 0;
    insertLeaf(leaf);
    leafNodes_.push_back(leaf);
    return leaf;
}

void DynamicBVH::remove(int nodeId) {
    if (nodeId < 0 || nodeId >= static_cast<int>(nodes_.size())) return;
    removeLeaf(nodeId);
    freeNode(nodeId);
    leafNodes_.erase(std::remove(leafNodes_.begin(), leafNodes_.end(), nodeId), leafNodes_.end());
}

bool DynamicBVH::update(int nodeId, const AABB3D& newTightBox) {
    nodes_[nodeId].tightBox = newTightBox;
    if (nodes_[nodeId].fatBox.contains(newTightBox)) {
        return false; // Still inside fat AABB
    }
    removeLeaf(nodeId);
    nodes_[nodeId].fatBox = newTightBox.expanded(fatMargin_);
    insertLeaf(nodeId);
    return true;
}

void DynamicBVH::buildFromBoxes(const std::vector<AABB3D>& boxes) {
    clear();
    nodes_.reserve(boxes.size() * 2 + 1);
    leafNodes_.reserve(boxes.size());
    for (int i = 0; i < static_cast<int>(boxes.size()); ++i) {
        insert(i, boxes[i]);
    }
}

void DynamicBVH::insertLeaf(int leaf) {
    if (root_ == -1) {
        root_ = leaf;
        nodes_[root_].parent = -1;
        return;
    }

    // SAH best sibling search (branch-and-bound priority descent)
    const AABB3D leafBox = nodes_[leaf].fatBox;
    int bestSibling = root_;
    double bestCost = AABB3D::merged(nodes_[root_].fatBox, leafBox).surfaceArea();

    struct Cand { int idx; double inheritedCost; };
    std::vector<Cand> stack;
    stack.reserve(64);
    stack.push_back({root_, 0.0});

    while (!stack.empty()) {
        Cand cur = stack.back();
        stack.pop_back();
        int idx = cur.idx;

        const AABB3D combined = AABB3D::merged(nodes_[idx].fatBox, leafBox);
        double directCost = combined.surfaceArea();
        double totalCost = directCost + cur.inheritedCost;
        if (totalCost < bestCost) {
            bestCost = totalCost;
            bestSibling = idx;
        }

        double deltaInherited = cur.inheritedCost + (directCost - nodes_[idx].fatBox.surfaceArea());
        double lowerBound = leafBox.surfaceArea() + deltaInherited;
        if (lowerBound < bestCost && !nodes_[idx].isLeaf()) {
            stack.push_back({nodes_[idx].left, deltaInherited});
            stack.push_back({nodes_[idx].right, deltaInherited});
        }
    }

    // Create new parent
    int oldParent = nodes_[bestSibling].parent;
    int newParent = allocateNode();
    nodes_[newParent].parent = oldParent;
    nodes_[newParent].fatBox = AABB3D::merged(leafBox, nodes_[bestSibling].fatBox);
    nodes_[newParent].height = nodes_[bestSibling].height + 1;

    if (oldParent != -1) {
        if (nodes_[oldParent].left == bestSibling) {
            nodes_[oldParent].left = newParent;
        } else {
            nodes_[oldParent].right = newParent;
        }
    } else {
        root_ = newParent;
    }

    nodes_[newParent].left = bestSibling;
    nodes_[newParent].right = leaf;
    nodes_[bestSibling].parent = newParent;
    nodes_[leaf].parent = newParent;

    fixUpwards(nodes_[leaf].parent);
}

void DynamicBVH::removeLeaf(int leaf) {
    if (leaf == root_) {
        root_ = -1;
        return;
    }

    int parent = nodes_[leaf].parent;
    int grandParent = nodes_[parent].parent;
    int sibling = (nodes_[parent].left == leaf) ? nodes_[parent].right : nodes_[parent].left;

    if (grandParent != -1) {
        if (nodes_[grandParent].left == parent) {
            nodes_[grandParent].left = sibling;
        } else {
            nodes_[grandParent].right = sibling;
        }
        nodes_[sibling].parent = grandParent;
        freeNode(parent);
        fixUpwards(grandParent);
    } else {
        root_ = sibling;
        nodes_[sibling].parent = -1;
        freeNode(parent);
    }
}

int DynamicBVH::balance(int iA) {
    if (nodes_[iA].isLeaf() || nodes_[iA].height < 2) return iA;

    int iB = nodes_[iA].left;
    int iC = nodes_[iA].right;
    int balanceFactor = nodes_[iC].height - nodes_[iB].height;

    // Rotate C up
    if (balanceFactor > 1) {
        int iF = nodes_[iC].left;
        int iG = nodes_[iC].right;

        nodes_[iC].left = iA;
        nodes_[iC].parent = nodes_[iA].parent;
        nodes_[iA].parent = iC;

        if (nodes_[iC].parent != -1) {
            if (nodes_[nodes_[iC].parent].left == iA) {
                nodes_[nodes_[iC].parent].left = iC;
            } else {
                nodes_[nodes_[iC].parent].right = iC;
            }
        } else {
            root_ = iC;
        }

        if (nodes_[iF].height > nodes_[iG].height) {
            nodes_[iC].right = iF;
            nodes_[iA].right = iG;
            nodes_[iG].parent = iA;
            nodes_[iA].fatBox = AABB3D::merged(nodes_[iB].fatBox, nodes_[iG].fatBox);
            nodes_[iC].fatBox = AABB3D::merged(nodes_[iA].fatBox, nodes_[iF].fatBox);
            nodes_[iA].height = 1 + std::max(nodes_[iB].height, nodes_[iG].height);
            nodes_[iC].height = 1 + std::max(nodes_[iA].height, nodes_[iF].height);
        } else {
            nodes_[iC].right = iG;
            nodes_[iA].right = iF;
            nodes_[iF].parent = iA;
            nodes_[iA].fatBox = AABB3D::merged(nodes_[iB].fatBox, nodes_[iF].fatBox);
            nodes_[iC].fatBox = AABB3D::merged(nodes_[iA].fatBox, nodes_[iG].fatBox);
            nodes_[iA].height = 1 + std::max(nodes_[iB].height, nodes_[iF].height);
            nodes_[iC].height = 1 + std::max(nodes_[iA].height, nodes_[iG].height);
        }
        return iC;
    }

    // Rotate B up
    if (balanceFactor < -1) {
        int iD = nodes_[iB].left;
        int iE = nodes_[iB].right;

        nodes_[iB].left = iA;
        nodes_[iB].parent = nodes_[iA].parent;
        nodes_[iA].parent = iB;

        if (nodes_[iB].parent != -1) {
            if (nodes_[nodes_[iB].parent].left == iA) {
                nodes_[nodes_[iB].parent].left = iB;
            } else {
                nodes_[nodes_[iB].parent].right = iB;
            }
        } else {
            root_ = iB;
        }

        if (nodes_[iD].height > nodes_[iE].height) {
            nodes_[iB].right = iD;
            nodes_[iA].left = iE;
            nodes_[iE].parent = iA;
            nodes_[iA].fatBox = AABB3D::merged(nodes_[iC].fatBox, nodes_[iE].fatBox);
            nodes_[iB].fatBox = AABB3D::merged(nodes_[iA].fatBox, nodes_[iD].fatBox);
            nodes_[iA].height = 1 + std::max(nodes_[iC].height, nodes_[iE].height);
            nodes_[iB].height = 1 + std::max(nodes_[iA].height, nodes_[iD].height);
        } else {
            nodes_[iB].right = iE;
            nodes_[iA].left = iD;
            nodes_[iD].parent = iA;
            nodes_[iA].fatBox = AABB3D::merged(nodes_[iC].fatBox, nodes_[iD].fatBox);
            nodes_[iB].fatBox = AABB3D::merged(nodes_[iA].fatBox, nodes_[iE].fatBox);
            nodes_[iA].height = 1 + std::max(nodes_[iC].height, nodes_[iD].height);
            nodes_[iB].height = 1 + std::max(nodes_[iA].height, nodes_[iE].height);
        }
        return iB;
    }

    return iA;
}

void DynamicBVH::fixUpwards(int index) {
    while (index != -1) {
        index = balance(index);
        int left = nodes_[index].left;
        int right = nodes_[index].right;
        nodes_[index].height = 1 + std::max(nodes_[left].height, nodes_[right].height);
        nodes_[index].fatBox = AABB3D::merged(nodes_[left].fatBox, nodes_[right].fatBox);
        index = nodes_[index].parent;
    }
}

void DynamicBVH::queryAABB(const AABB3D& queryBox, std::vector<int>& outObjectIds) const {
    if (root_ == -1) return;
    std::vector<int> stack;
    stack.reserve(64);
    stack.push_back(root_);
    while (!stack.empty()) {
        int id = stack.back();
        stack.pop_back();
        const Node& n = nodes_[id];
        if (!n.fatBox.overlaps(queryBox)) continue;
        if (n.isLeaf()) {
            if (n.tightBox.overlaps(queryBox)) {
                outObjectIds.push_back(n.objectId);
            }
        } else {
            stack.push_back(n.left);
            stack.push_back(n.right);
        }
    }
}

std::vector<BroadphasePair> DynamicBVH::queryPairs() const {
    std::vector<BroadphasePair> pairs;
    if (root_ == -1) return pairs;

    std::vector<int> stack;
    stack.reserve(64);
    for (int leafId : leafNodes_) {
        const Node& leaf = nodes_[leafId];
        stack.clear();
        stack.push_back(root_);
        while (!stack.empty()) {
            int curId = stack.back();
            stack.pop_back();
            const Node& cur = nodes_[curId];
            if (!cur.fatBox.overlaps(leaf.tightBox)) continue;
            if (cur.isLeaf()) {
                if (cur.objectId > leaf.objectId && cur.tightBox.overlaps(leaf.tightBox)) {
                    pairs.emplace_back(leaf.objectId, cur.objectId);
                }
            } else {
                stack.push_back(cur.left);
                stack.push_back(cur.right);
            }
        }
    }
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

void DynamicBVH::queryPairsInto(std::vector<BroadphasePair>& out, FrameArena& scratch) const {
    out.clear();
    if (root_ == -1) return;
    int* stack = scratch.allocArray<int>(nodes_.size() + 1);
    for (int leafId : leafNodes_) {
        const Node& leaf = nodes_[leafId];
        int top = 0;
        stack[top++] = root_;
        while (top > 0) {
            const Node& cur = nodes_[stack[--top]];
            if (!cur.fatBox.overlaps(leaf.tightBox)) continue;
            if (cur.isLeaf()) {
                if (cur.objectId > leaf.objectId && cur.tightBox.overlaps(leaf.tightBox)) {
                    out.emplace_back(leaf.objectId, cur.objectId);
                }
            } else {
                stack[top++] = cur.left;
                stack[top++] = cur.right;
            }
        }
    }
    std::sort(out.begin(), out.end());
}

// ============================================================================
// SweepAndPrune3D
// ============================================================================
void SweepAndPrune3D::update(const std::vector<AABB3D>& boxes) {
    boxes_ = boxes;
    const int n = static_cast<int>(boxes.size());
    if (n == 0) {
        endpoints_.clear();
        return;
    }

    // Choose axis with highest center variance for optimal pruning
    Vec3 sum{0.0, 0.0, 0.0};
    Vec3 sumSq{0.0, 0.0, 0.0};
    for (const auto& b : boxes) {
        Vec3 c = (b.min + b.max) * 0.5;
        sum += c;
        sumSq.x += c.x * c.x;
        sumSq.y += c.y * c.y;
        sumSq.z += c.z * c.z;
    }
    double invN = 1.0 / static_cast<double>(n);
    double vx = sumSq.x * invN - (sum.x * invN) * (sum.x * invN);
    double vy = sumSq.y * invN - (sum.y * invN) * (sum.y * invN);
    double vz = sumSq.z * invN - (sum.z * invN) * (sum.z * invN);
    axis_ = (vx >= vy && vx >= vz) ? 0 : ((vy >= vz) ? 1 : 2);

    auto getCoord = [](const Vec3& v, int ax) {
        return (ax == 0) ? v.x : ((ax == 1) ? v.y : v.z);
    };

    endpoints_.clear();
    endpoints_.reserve(static_cast<size_t>(n) * 2);
    for (int i = 0; i < n; ++i) {
        endpoints_.push_back({getCoord(boxes[i].min, axis_), i, true});
        endpoints_.push_back({getCoord(boxes[i].max, axis_), i, false});
    }

    // Sort: min before max on equal coordinates so touching boxes overlap
    std::sort(endpoints_.begin(), endpoints_.end(), [](const Endpoint& a, const Endpoint& b) {
        if (a.value != b.value) return a.value < b.value;
        return a.isMin && !b.isMin;
    });
}

std::vector<BroadphasePair> SweepAndPrune3D::queryPairs() const {
    std::vector<BroadphasePair> pairs;
    std::vector<int> active;
    active.reserve(64);

    for (const auto& ep : endpoints_) {
        if (ep.isMin) {
            const AABB3D& boxA = boxes_[ep.objectId];
            for (int other : active) {
                if (boxA.overlaps(boxes_[other])) {
                    pairs.emplace_back(ep.objectId, other);
                }
            }
            active.push_back(ep.objectId);
        } else {
            auto it = std::find(active.begin(), active.end(), ep.objectId);
            if (it != active.end()) {
                *it = active.back();
                active.pop_back();
            }
        }
    }
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

void SweepAndPrune3D::queryPairsInto(std::vector<BroadphasePair>& out, FrameArena& scratch) const {
    out.clear();
    int* active = scratch.allocArray<int>(boxes_.size() + 1);
    int n = 0;
    for (const auto& ep : endpoints_) {
        if (ep.isMin) {
            const AABB3D& boxA = boxes_[ep.objectId];
            for (int i = 0; i < n; ++i) {
                if (boxA.overlaps(boxes_[active[i]])) out.emplace_back(ep.objectId, active[i]);
            }
            active[n++] = ep.objectId;
        } else {
            for (int i = 0; i < n; ++i) {
                if (active[i] == ep.objectId) { active[i] = active[--n]; break; }
            }
        }
    }
    std::sort(out.begin(), out.end());
}

// ============================================================================
// SpatialHash3D
// ============================================================================
SpatialHash3D::SpatialHash3D(double cellSize, int tableSize)
    : cellSize_(std::max(1e-4, cellSize)), tableSize_(std::max(64, tableSize)) {
    buckets_.resize(static_cast<size_t>(tableSize_));
}

size_t SpatialHash3D::hashCell(int ix, int iy, int iz) const {
    uint32_t h = (static_cast<uint32_t>(ix) * 73856093u) ^
                 (static_cast<uint32_t>(iy) * 19349663u) ^
                 (static_cast<uint32_t>(iz) * 83492791u);
    return static_cast<size_t>(h % static_cast<uint32_t>(tableSize_));
}

void SpatialHash3D::update(const std::vector<AABB3D>& boxes) {
    for (int idx : activeBuckets_) buckets_[idx].clear();
    activeBuckets_.clear();
    boxes_ = boxes;

    const double invCell = 1.0 / cellSize_;
    for (int i = 0; i < static_cast<int>(boxes.size()); ++i) {
        int x0 = static_cast<int>(std::floor(boxes[i].min.x * invCell));
        int y0 = static_cast<int>(std::floor(boxes[i].min.y * invCell));
        int z0 = static_cast<int>(std::floor(boxes[i].min.z * invCell));
        int x1 = static_cast<int>(std::floor(boxes[i].max.x * invCell));
        int y1 = static_cast<int>(std::floor(boxes[i].max.y * invCell));
        int z1 = static_cast<int>(std::floor(boxes[i].max.z * invCell));

        for (int ix = x0; ix <= x1; ++ix) {
            for (int iy = y0; iy <= y1; ++iy) {
                for (int iz = z0; iz <= z1; ++iz) {
                    int bIdx = static_cast<int>(hashCell(ix, iy, iz));
                    if (buckets_[bIdx].empty()) activeBuckets_.push_back(bIdx);
                    buckets_[bIdx].push_back(i);
                }
            }
        }
    }
}

std::vector<BroadphasePair> SpatialHash3D::queryPairs() const {
    std::vector<BroadphasePair> pairs;
    for (int bIdx : activeBuckets_) {
        const auto& cell = buckets_[bIdx];
        const int m = static_cast<int>(cell.size());
        for (int i = 0; i < m; ++i) {
            int a = cell[i];
            for (int j = i + 1; j < m; ++j) {
                int b = cell[j];
                if (a != b && boxes_[a].overlaps(boxes_[b])) {
                    pairs.emplace_back(a, b);
                }
            }
        }
    }
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    return pairs;
}

} // namespace mphys
