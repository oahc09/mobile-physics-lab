#include "mphys/mobile_perf.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace mphys {

namespace {

uint64_t hashFloat(uint64_t h, float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    for (int i = 0; i < 4; ++i) {
        h ^= (bits >> (8 * i)) & 0xffu;
        h *= 1099511628211ull;
    }
    return h;
}
constexpr uint64_t kHashSeed = 1469598103934665603ull;

// Scratch source: a reusable FrameArena, or fresh heap blocks freed every step (baseline).
class StepScratch {
public:
    explicit StepScratch(bool arena) : useArena_(arena) {}
    ~StepScratch() { releaseHeap(); }
    void reserve(size_t bytes) { if (useArena_) arena_.reserve(bytes); }
    void begin() {
        if (useArena_) arena_.reset();
        else releaseHeap();
    }
    template <class T>
    T* alloc(size_t n) {
        if (useArena_) return arena_.allocArray<T>(n);
        void* p = ::operator new(sizeof(T) * (n ? n : 1));
        heap_.push_back(p);
        return static_cast<T*>(p);
    }
    template <class T>
    T* filled(size_t n, const T& v) {
        T* p = alloc<T>(n);
        for (size_t i = 0; i < n; ++i) p[i] = v;
        return p;
    }
    FrameArena& arena() { return arena_; }
    const FrameArena& arena() const { return arena_; }
private:
    void releaseHeap() {
        for (void* p : heap_) ::operator delete(p);
        heap_.clear();
    }
    bool useArena_;
    FrameArena arena_;
    std::vector<void*> heap_;
};

int ufRoot(int* parent, int x) {
    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
}
void ufUnion(int* parent, int a, int b) {
    a = ufRoot(parent, a); b = ufRoot(parent, b);
    if (a == b) return;
    if (a < b) parent[b] = a; else parent[a] = b;
}

} // namespace

// ============================================================================
// IslandSleepSystem
// ============================================================================
void IslandSleepSystem::resize(int n) { state_.assign(static_cast<size_t>(std::max(0, n)), SleepState{}); }

void IslandSleepSystem::wake(int i) {
    if (i < 0 || i >= size()) return;
    SleepState& s = state_[static_cast<size_t>(i)];
    if (s.isStatic) return;
    const int isl = s.islandId;
    s.sleeping = 0;
    s.sleepTimer = 0.0f;
    if (isl < 0) return;
    for (auto& o : state_) {
        if (!o.isStatic && o.islandId == isl) { o.sleeping = 0; o.sleepTimer = 0.0f; }
    }
}

void IslandSleepSystem::wakeAll() {
    for (auto& s : state_) { s.sleeping = 0; s.sleepTimer = 0.0f; }
}

void IslandSleepSystem::rebuildIslands(const int* ea, const int* eb, int ec, FrameArena& scratch) {
    const int n = size();
    int* parent = scratch.allocArray<int>(static_cast<size_t>(n));
    uint8_t* awake = scratch.allocFilled<uint8_t>(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) parent[i] = i;
    for (int e = 0; e < ec; ++e) {
        const int a = ea[e], b = eb[e];
        if (a < 0 || b < 0 || a >= n || b >= n) continue;
        if (state_[a].isStatic || state_[b].isStatic) continue;
        ufUnion(parent, a, b);
    }
    for (int i = 0; i < n; ++i) {
        if (state_[i].isStatic) { state_[i].islandId = -1; continue; }
        const int r = ufRoot(parent, i);
        state_[i].islandId = r;
        if (!state_[i].sleeping) awake[r] = 1;
    }
    for (int i = 0; i < n; ++i) {
        SleepState& s = state_[i];
        if (!s.isStatic && s.sleeping && awake[s.islandId]) { s.sleeping = 0; s.sleepTimer = 0.0f; }
    }
}

int IslandSleepSystem::propagateWake(const int* ea, const int* eb, int ec, FrameArena& scratch) {
    const int n = size();
    int* parent = scratch.allocArray<int>(static_cast<size_t>(n));
    uint8_t* awake = scratch.allocFilled<uint8_t>(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) parent[i] = i;
    for (int e = 0; e < ec; ++e) {
        const int a = ea[e], b = eb[e];
        if (a < 0 || b < 0 || a >= n || b >= n || state_[a].isStatic || state_[b].isStatic) continue;
        ufUnion(parent, a, b);
    }
    for (int i = 0; i < n; ++i) if (active(i)) awake[ufRoot(parent, i)] = 1;
    int woken = 0;
    for (int i = 0; i < n; ++i) {
        SleepState& s = state_[i];
        if (!s.isStatic && s.sleeping && awake[ufRoot(parent, i)]) { s.sleeping = 0; s.sleepTimer = 0.0f; ++woken; }
    }
    return woken;
}

int IslandSleepSystem::update(const float* vx, const float* vy, const float* w, float dt, FrameArena& scratch) {
    const int n = size();
    float* minTimer = scratch.allocFilled<float>(static_cast<size_t>(n), std::numeric_limits<float>::infinity());
    uint8_t* allow = scratch.allocFilled<uint8_t>(static_cast<size_t>(n), 1);
    const float lin2 = cfg_.linearVelThreshold * cfg_.linearVelThreshold;
    const float ang2 = cfg_.angularVelThreshold * cfg_.angularVelThreshold;
    for (int i = 0; i < n; ++i) {
        SleepState& s = state_[i];
        if (s.isStatic || s.sleeping) continue;
        if (s.islandId < 0 || s.islandId >= n) s.islandId = i;
        const float v2 = vx[i] * vx[i] + vy[i] * vy[i];
        if (v2 <= lin2 && w[i] * w[i] <= ang2) s.sleepTimer += dt;
        else s.sleepTimer = 0.0f;
        minTimer[s.islandId] = std::min(minTimer[s.islandId], s.sleepTimer);
        if (!s.allowSleep) allow[s.islandId] = 0;
    }
    int fell = 0;
    for (int i = 0; i < n; ++i) {
        SleepState& s = state_[i];
        if (s.isStatic || s.sleeping) continue;
        if (allow[s.islandId] && minTimer[s.islandId] >= cfg_.timeToSleep) { s.sleeping = 1; ++fell; }
    }
    return fell;
}

int IslandSleepSystem::sleepingCount() const {
    int c = 0;
    for (const auto& s : state_) if (!s.isStatic && s.sleeping) ++c;
    return c;
}
int IslandSleepSystem::awakeCount() const {
    int c = 0;
    for (const auto& s : state_) if (!s.isStatic && !s.sleeping) ++c;
    return c;
}

// ============================================================================
// PhysicsLODManager
// ============================================================================
const char* physicsLODName(PhysicsLOD l) {
    switch (l) {
        case PhysicsLOD::LOD0: return "LOD0";
        case PhysicsLOD::LOD1: return "LOD1";
        case PhysicsLOD::LOD2: return "LOD2";
        case PhysicsLOD::LOD3: return "LOD3";
    }
    return "LOD0";
}

void PhysicsLODManager::resize(int n) { entities_.assign(static_cast<size_t>(std::max(0, n)), Entity{}); }

void PhysicsLODManager::beginFrame(float cost) {
    ++frame_;
    if (!std::isfinite(cost) || cfg_.frameBudgetMs <= 0.0f) return;
    const float ratio = cost / cfg_.frameBudgetMs;
    const float h = std::max(0.0f, cfg_.budgetHysteresis);
    // Pressure levels: >1.0 -> +1, >1.5 -> +2, >2.0 -> +3.
    const float up[3] = {1.0f, 1.5f, 2.0f};
    while (budgetBias_ < 3 && ratio > up[budgetBias_]) ++budgetBias_;
    while (budgetBias_ > 0 && ratio < up[budgetBias_ - 1] * (1.0f - h)) --budgetBias_;
}

int PhysicsLODManager::rawTier(const PhysicsLODInput& in, float distScale, float covScale) const {
    const float d = std::isfinite(in.distance) ? std::max(0.0f, in.distance) : 0.0f;
    const float c = std::isfinite(in.screenCoverage) ? std::max(0.0f, in.screenCoverage) : 1.0f;
    int t = 0;
    for (int k = 0; k < 3; ++k) {
        if (d > cfg_.distance[k] * distScale || c < cfg_.coverage[k] * covScale) t = k + 1;
    }
    return t;
}

PhysicsLODDecision PhysicsLODManager::evaluate(int idx, const PhysicsLODInput& in) {
    PhysicsLODDecision out;
    const int baseSub = std::max(1, cfg_.baseSubsteps);
    const int baseIt = std::max(1, cfg_.baseIterations);
    if (idx < 0 || idx >= size()) { out.substeps = baseSub; out.iterations = baseIt; return out; }
    Entity& e = entities_[static_cast<size_t>(idx)];

    const int cur = static_cast<int>(e.tier);
    const float h = std::clamp(cfg_.hysteresis, 0.0f, 0.9f);
    int want = rawTier(in, 1.0f, 1.0f);
    if (e.initialized) {
        // Downgrade only past threshold*(1+h); upgrade only below threshold*(1-h).
        const int down = rawTier(in, 1.0f + h, 1.0f - h);
        const int upT = rawTier(in, 1.0f - h, 1.0f + h);
        if (down > cur) want = down;
        else if (upT < cur) want = upT;
        else want = cur;
    }
    // Budget pressure demotes background entities first; the nearest tier is protected by one level.
    if (budgetBias_ > 0) {
        const int base = rawTier(in, 1.0f, 1.0f);
        const int bias = base == 0 ? std::max(0, budgetBias_ - 1) : budgetBias_;
        want = std::max(want, std::min(3, base + bias));
    }
    if (want == 3 && cfg_.proxyOnlyAtRest && !in.atRest) want = 2;
    if (in.forceFull) want = 0;

    if (!e.initialized) {
        e.tier = static_cast<PhysicsLOD>(want);
        e.initialized = true;
        e.dwell = 0;
    } else if (want != cur) {
        const bool urgent = want > cur || in.forceFull;
        if (urgent || e.dwell >= cfg_.minDwellFrames) {
            e.tier = static_cast<PhysicsLOD>(want);
            e.dwell = 0;
            ++transitions_;
        } else {
            ++e.dwell;
        }
    } else {
        ++e.dwell;
    }

    out.tier = e.tier;
    switch (e.tier) {
        case PhysicsLOD::LOD0: out.substeps = baseSub; out.iterations = baseIt; out.updateStride = 1; break;
        case PhysicsLOD::LOD1: out.substeps = baseSub; out.iterations = std::max(1, (baseIt + 1) / 2); out.updateStride = 1; break;
        case PhysicsLOD::LOD2: out.substeps = baseSub; out.iterations = std::max(1, (baseIt + 1) / 2); out.updateStride = 2; break;
        case PhysicsLOD::LOD3: out.substeps = 0; out.iterations = 0; out.updateStride = 0; out.simulate = false; break;
    }
    if (!out.simulate) {
        e.pending = 0;
        out.shouldUpdate = false;
        out.stepCount = 0;
        out.interpolation = 1.0f;
        return out;
    }
    ++e.pending;
    const long long f = std::max<long long>(0, frame_);
    // Stagger LOD2 entities across the two phases to smooth the load.
    const bool due = out.updateStride == 1 || ((f + idx) % out.updateStride) == 0 || e.pending > out.updateStride;
    if (due) {
        out.shouldUpdate = true;
        out.stepCount = e.pending;
        e.pending = 0;
        out.interpolation = out.updateStride == 1 ? 1.0f : 0.5f;
    } else {
        out.shouldUpdate = false;
        out.stepCount = 0;
        out.interpolation = 1.0f;
    }
    return out;
}

int PhysicsLODManager::countInTier(PhysicsLOD t) const {
    int c = 0;
    for (const auto& e : entities_) if (e.tier == t) ++c;
    return c;
}

// ============================================================================
// MobileRigidWorld2D
// ============================================================================
namespace {

struct BodyAoS {
    float x, y, th, vx, vy, w, invM, invI, hx, hy, cosT, sinT, minX, minY, maxX, maxY, active;
};

// Strided field access shared by the AoS and SoA layouts.
template <int S>
struct Field {
    float* p = nullptr;
    float& operator[](int i) const { return p[static_cast<size_t>(i) * S]; }
};

template <int S>
struct BodyView {
    Field<S> x, y, th, vx, vy, w, invM, invI, hx, hy, cosT, sinT, minX, minY, maxX, maxY, active;
};

constexpr int kAoSStride = static_cast<int>(sizeof(BodyAoS) / sizeof(float));

BodyView<kAoSStride> viewOf(BodyAoS* b) {
    BodyView<kAoSStride> v;
    v.x.p = &b->x; v.y.p = &b->y; v.th.p = &b->th; v.vx.p = &b->vx; v.vy.p = &b->vy; v.w.p = &b->w;
    v.invM.p = &b->invM; v.invI.p = &b->invI; v.hx.p = &b->hx; v.hy.p = &b->hy; v.cosT.p = &b->cosT; v.sinT.p = &b->sinT;
    v.minX.p = &b->minX; v.minY.p = &b->minY; v.maxX.p = &b->maxX; v.maxY.p = &b->maxY; v.active.p = &b->active;
    return v;
}
BodyView<1> viewOf(RigidBodySoA2D& b) {
    BodyView<1> v;
    v.x.p = b.x; v.y.p = b.y; v.th.p = b.th; v.vx.p = b.vx; v.vy.p = b.vy; v.w.p = b.w;
    v.invM.p = b.invM; v.invI.p = b.invI; v.hx.p = b.hx; v.hy.p = b.hy; v.cosT.p = b.cosT; v.sinT.p = b.sinT;
    v.minX.p = b.minX; v.minY.p = b.minY; v.maxX.p = b.maxX; v.maxY.p = b.maxY; v.active.p = b.active;
    return v;
}

struct V2 { float x, y; };
inline V2 operator+(V2 a, V2 b) { return {a.x + b.x, a.y + b.y}; }
inline V2 operator-(V2 a, V2 b) { return {a.x - b.x, a.y - b.y}; }
inline V2 operator*(V2 a, float s) { return {a.x * s, a.y * s}; }
inline float dot(V2 a, V2 b) { return a.x * b.x + a.y * b.y; }
inline float crs(V2 a, V2 b) { return a.x * b.y - a.y * b.x; }
inline V2 rot(float c, float s, V2 v) { return {c * v.x - s * v.y, s * v.x + c * v.y}; }
inline V2 irot(float c, float s, V2 v) { return {c * v.x + s * v.y, -s * v.x + c * v.y}; }

struct Contact {
    int a, b;
    V2 n;          // from A to B
    V2 rA, rB;     // local anchors
    float pn, pt;
    float mn, mt;
    int key;
};

struct Manifold {
    int a, b;
    int count;
    Contact c[2];
};

constexpr float kMargin = 0.01f;

int clipSeg(V2 out[2], const V2 in[2], V2 n, float off) {
    int k = 0;
    const float d0 = dot(n, in[0]) - off, d1 = dot(n, in[1]) - off;
    if (d0 <= 0.0f) out[k++] = in[0];
    if (d1 <= 0.0f) out[k++] = in[1];
    if (d0 * d1 < 0.0f) {
        const float t = d0 / (d0 - d1);
        out[k++] = in[0] + (in[1] - in[0]) * t;
    }
    return k;
}

void incidentEdge(V2 c[2], V2 h, V2 pos, float cs, float sn, V2 normal) {
    const V2 n = irot(cs, sn, normal) * -1.0f;
    if (std::fabs(n.x) > std::fabs(n.y)) {
        if (n.x > 0.0f) { c[0] = {h.x, -h.y}; c[1] = {h.x, h.y}; }
        else { c[0] = {-h.x, h.y}; c[1] = {-h.x, -h.y}; }
    } else {
        if (n.y > 0.0f) { c[0] = {h.x, h.y}; c[1] = {-h.x, h.y}; }
        else { c[0] = {-h.x, -h.y}; c[1] = {h.x, -h.y}; }
    }
    c[0] = pos + rot(cs, sn, c[0]);
    c[1] = pos + rot(cs, sn, c[1]);
}

template <class V>
void collideBoxesF(const V& B, int ia, int ib, Manifold& m) {
    m.a = ia; m.b = ib; m.count = 0;
    const V2 pA{B.x[ia], B.y[ia]}, pB{B.x[ib], B.y[ib]};
    const V2 hA{B.hx[ia], B.hy[ia]}, hB{B.hx[ib], B.hy[ib]};
    const float cA = B.cosT[ia], sA = B.sinT[ia], cB = B.cosT[ib], sB = B.sinT[ib];
    const V2 dp = pB - pA;
    const V2 dA = irot(cA, sA, dp), dB = irot(cB, sB, dp);
    const float cc = std::fabs(cA * cB + sA * sB), ss = std::fabs(cA * sB - sA * cB);
    const float fAx = std::fabs(dA.x) - hA.x - (cc * hB.x + ss * hB.y);
    if (fAx > kMargin) return;
    const float fAy = std::fabs(dA.y) - hA.y - (ss * hB.x + cc * hB.y);
    if (fAy > kMargin) return;
    const float fBx = std::fabs(dB.x) - hB.x - (cc * hA.x + ss * hA.y);
    if (fBx > kMargin) return;
    const float fBy = std::fabs(dB.y) - hB.y - (ss * hA.x + cc * hA.y);
    if (fBy > kMargin) return;
    const V2 nA0{cA, sA}, nA1{-sA, cA}, nB0{cB, sB}, nB1{-sB, cB};
    int axis = 0;
    float sep = fAx;
    V2 normal = dA.x > 0.0f ? nA0 : nA0 * -1.0f;
    if (fAy > 0.95f * sep + 0.01f * hA.y) { axis = 1; sep = fAy; normal = dA.y > 0.0f ? nA1 : nA1 * -1.0f; }
    if (fBx > 0.95f * sep + 0.01f * hB.x) { axis = 2; sep = fBx; normal = dB.x > 0.0f ? nB0 : nB0 * -1.0f; }
    if (fBy > 0.95f * sep + 0.01f * hB.y) { axis = 3; sep = fBy; normal = dB.y > 0.0f ? nB1 : nB1 * -1.0f; }

    V2 frontN, sideN, inc[2];
    float front, sideHalf, side;
    if (axis < 2) {
        frontN = normal;
        front = dot(pA, frontN) + (axis == 0 ? hA.x : hA.y);
        sideN = axis == 0 ? nA1 : nA0;
        sideHalf = axis == 0 ? hA.y : hA.x;
        side = dot(pA, sideN);
        incidentEdge(inc, hB, pB, cB, sB, frontN);
    } else {
        frontN = normal * -1.0f;
        front = dot(pB, frontN) + (axis == 2 ? hB.x : hB.y);
        sideN = axis == 2 ? nB1 : nB0;
        sideHalf = axis == 2 ? hB.y : hB.x;
        side = dot(pB, sideN);
        incidentEdge(inc, hA, pA, cA, sA, frontN);
    }
    V2 c1[2], c2[2];
    if (clipSeg(c1, inc, sideN * -1.0f, -side + sideHalf) < 2) return;
    if (clipSeg(c2, c1, sideN, side + sideHalf) < 2) return;
    for (int k = 0; k < 2; ++k) {
        const float s = dot(frontN, c2[k]) - front;
        if (s > kMargin) continue;
        V2 wA, wB;
        if (axis < 2) { wA = c2[k] - frontN * s; wB = c2[k]; }
        else { wA = c2[k]; wB = c2[k] - frontN * s; }
        Contact& c = m.c[m.count++];
        c.a = ia; c.b = ib; c.n = normal;
        c.rA = irot(cA, sA, wA - pA);
        c.rB = irot(cB, sB, wB - pB);
        c.pn = c.pt = c.mn = c.mt = 0.0f;
        c.key = axis * 2 + k;
    }
}

template <class V>
float separationF(const V& B, const Contact& c) {
    const V2 rA = rot(B.cosT[c.a], B.sinT[c.a], c.rA), rB = rot(B.cosT[c.b], B.sinT[c.b], c.rB);
    const V2 d{B.x[c.b] + rB.x - B.x[c.a] - rA.x, B.y[c.b] + rB.y - B.y[c.a] - rA.y};
    return dot(d, c.n);
}

template <class V>
inline void applyImp(const V& B, int a, int b, V2 rA, V2 rB, V2 P) {
    if (B.invM[a] > 0.0f) {
        B.vx[a] -= P.x * B.invM[a]; B.vy[a] -= P.y * B.invM[a]; B.w[a] -= B.invI[a] * crs(rA, P);
    }
    if (B.invM[b] > 0.0f) {
        B.vx[b] += P.x * B.invM[b]; B.vy[b] += P.y * B.invM[b]; B.w[b] += B.invI[b] * crs(rB, P);
    }
}
template <class V>
inline V2 relV(const V& B, int a, int b, V2 rA, V2 rB) {
    const V2 va{B.vx[a] - B.w[a] * rA.y, B.vy[a] + B.w[a] * rA.x};
    const V2 vb{B.vx[b] - B.w[b] * rB.y, B.vy[b] + B.w[b] * rB.x};
    return vb - va;
}
template <class V>
inline float effM(const V& B, int a, int b, V2 rA, V2 rB, V2 d) {
    const float ca = crs(rA, d), cb = crs(rB, d);
    const float k = B.invM[a] + B.invM[b] + B.invI[a] * ca * ca + B.invI[b] * cb * cb;
    return k > 0.0f ? 1.0f / k : 0.0f;
}

struct Soft { float massScale, impulseScale, biasRate; };
Soft makeSoft(float h) {
    const float omega = 2.0f * 3.14159265f * 30.0f;
    const float a1 = 2.0f * 10.0f + omega * h;
    const float a2 = h * omega * a1;
    const float a3 = 1.0f / (1.0f + a2);
    return {a2 * a3, a3, omega / a1};
}

template <class V>
void solveContactF(const V& B, Contact& c, const Soft& sf, float mu) {
    const int a = c.a, b = c.b;
    const V2 rA = rot(B.cosT[a], B.sinT[a], c.rA), rB = rot(B.cosT[b], B.sinT[b], c.rB);
    const V2 n = c.n, t{-n.y, n.x};
    const float vt = dot(relV(B, a, b, rA, rB), t);
    const float maxF = mu * c.pn;
    const float nt = std::clamp(c.pt - c.mt * vt, -maxF, maxF);
    const float dtI = nt - c.pt;
    c.pt = nt;
    applyImp(B, a, b, rA, rB, t * dtI);
    const float vn = dot(relV(B, a, b, rA, rB), n);
    const float s = dot(V2{B.x[b] + rB.x - B.x[a] - rA.x, B.y[b] + rB.y - B.y[a] - rA.y}, n);
    const float bias = s > 0.0f ? 0.0f : sf.biasRate * s;
    const float dPn = -sf.massScale * c.mn * (vn + bias) - sf.impulseScale * c.pn;
    const float nn = std::max(0.0f, c.pn + dPn);
    const float dn = nn - c.pn;
    c.pn = nn;
    applyImp(B, a, b, rA, rB, n * dn);
}

struct Pair { int a, b; };

} // namespace

struct MobileRigidWorld2D::Impl {
    MobilePerfConfig perf;
    MobileRigidParams prm;
    WorkerPool* pool;
    std::vector<BodyAoS> pending;
    std::vector<BodyAoS> aos;
    RigidBodySoA2D soa;
    int n = 0;
    int cap = 0;
    IslandSleepSystem sleep;
    StepScratch scratch;
    FrameArena sleepScratch;
    std::vector<int> order;              // persistent SAP order
    FixedPool<Manifold> manifoldPool;    // pre-allocated manifold storage
    std::vector<int> prevIds;            // pool handles sorted by (a,b)
    std::vector<int> currIds;
    std::vector<Manifold> heapPrev;      // baseline: heap-backed cache rebuilt every step
    std::vector<Manifold> heapCurr;
    MobileRigidStats st;
    bool ready = false;

    Impl(const MobilePerfConfig& p, const MobileRigidParams& r, WorkerPool* wp)
        : perf(p), prm(r), pool(wp), sleep(r.sleep), scratch(p.useArena) {}

    template <class F>
    void par(int count, F&& f, int grain = 0, int minItems = -1) {
        if (perf.useParallel && pool) {
            ParallelForOptions o; o.grain = grain; o.minItems = minItems;
            pool->parallelFor(count, f, o);
        } else if (count > 0) {
            f(0, count);
        }
    }

    int prevCount() const { return static_cast<int>(perf.useArena ? prevIds.size() : heapPrev.size()); }
    int currCount() const { return static_cast<int>(perf.useArena ? currIds.size() : heapCurr.size()); }
    const Manifold& prevAt(int k) const { return perf.useArena ? manifoldPool[prevIds[k]] : heapPrev[k]; }
    Manifold& currAt(int k) { return perf.useArena ? manifoldPool[currIds[k]] : heapCurr[k]; }
    void pushCurr(const Manifold& m) {
        if (perf.useArena) {
            const int id = manifoldPool.acquire();
            if (id < 0) return;
            manifoldPool[id] = m;
            currIds.push_back(id);
        } else {
            heapCurr.push_back(m);
        }
    }

    // Rare growth path when a dense scene exceeds the pre-sized pair capacity.
    void growCapacity(int newCap) {
        cap = newCap;
        if (!perf.useArena) return;
        std::vector<Manifold> keep;
        for (int id : prevIds) keep.push_back(manifoldPool[id]);
        manifoldPool.reserve(static_cast<size_t>(cap) * 2);
        prevIds.clear(); prevIds.reserve(static_cast<size_t>(cap));
        currIds.clear(); currIds.reserve(static_cast<size_t>(cap));
        for (const auto& m : keep) { const int id = manifoldPool.acquire(); manifoldPool[id] = m; prevIds.push_back(id); }
    }

    void syncActive() {
        for (int i = 0; i < n; ++i) {
            const float a = sleep.active(i) ? 1.0f : 0.0f;
            if (perf.useSoA) soa.active[i] = a; else aos[static_cast<size_t>(i)].active = a;
        }
    }

    template <class V>
    void stepImpl(const V& B, float dt);
};

MobileRigidWorld2D::MobileRigidWorld2D(const MobilePerfConfig& perf, const MobileRigidParams& params, WorkerPool* pool)
    : impl_(std::make_unique<Impl>(perf, params, pool)) {}
MobileRigidWorld2D::~MobileRigidWorld2D() = default;

int MobileRigidWorld2D::addBox(float x, float y, float hx, float hy, float density, float angle) {
    BodyAoS b{};
    b.x = x; b.y = y; b.th = angle; b.hx = hx; b.hy = hy;
    b.cosT = std::cos(angle); b.sinT = std::sin(angle);
    if (density > 0.0f) {
        const float m = 4.0f * hx * hy * density;
        const float I = m * (4.0f * hx * hx + 4.0f * hy * hy) / 12.0f;
        b.invM = 1.0f / m; b.invI = 1.0f / I; b.active = 1.0f;
    }
    impl_->pending.push_back(b);
    return static_cast<int>(impl_->pending.size()) - 1;
}

void MobileRigidWorld2D::finalize() {
    Impl& I = *impl_;
    I.n = static_cast<int>(I.pending.size());
    I.sleep.resize(I.n);
    if (I.perf.useSoA) {
        I.soa.resize(I.n);
        for (int i = 0; i < I.n; ++i) {
            const BodyAoS& b = I.pending[static_cast<size_t>(i)];
            I.soa.x[i] = b.x; I.soa.y[i] = b.y; I.soa.th[i] = b.th;
            I.soa.vx[i] = b.vx; I.soa.vy[i] = b.vy; I.soa.w[i] = b.w;
            I.soa.invM[i] = b.invM; I.soa.invI[i] = b.invI; I.soa.hx[i] = b.hx; I.soa.hy[i] = b.hy;
            I.soa.cosT[i] = b.cosT; I.soa.sinT[i] = b.sinT; I.soa.active[i] = b.active;
        }
    } else {
        I.aos = I.pending;
    }
    for (int i = 0; i < I.n; ++i) I.sleep.setStatic(i, I.pending[static_cast<size_t>(i)].invM <= 0.0f);
    I.pending.clear();
    I.pending.shrink_to_fit();
    I.order.resize(static_cast<size_t>(I.n));
    for (int i = 0; i < I.n; ++i) I.order[static_cast<size_t>(i)] = i;
    const size_t cap = static_cast<size_t>(I.n) * 4 + 16;
    I.cap = static_cast<int>(cap);
    if (I.perf.useArena) {
        I.manifoldPool.reserve(cap * 2);
        I.prevIds.reserve(cap);
        I.currIds.reserve(cap);
    }
    I.scratch.reserve(cap * (sizeof(Manifold) + sizeof(Pair) + 16) + static_cast<size_t>(I.n) * 64 + 4096);
    if (I.perf.useArena) I.sleepScratch.reserve(static_cast<size_t>(I.n) * 32 + 1024);
    I.ready = true;
}

void MobileRigidWorld2D::setSolverBudget(int substeps, int iterations) {
    impl_->prm.substeps = std::max(1, substeps);
    impl_->prm.iterations = std::max(1, iterations);
}

template <class V>
void MobileRigidWorld2D::Impl::stepImpl(const V& B, float dt) {
    scratch.begin();
    if (perf.useArena) sleepScratch.reset();
    else sleepScratch = FrameArena();
    st = MobileRigidStats{};
    const bool soaOn = perf.useSoA;
    const bool neon = perf.useNeon;

    if (perf.useSleeping) {
        // Externally modified velocity on a sleeping body wakes its island.
        for (int i = 0; i < n; ++i) {
            const SleepState& s = sleep.state(i);
            if (!s.isStatic && s.sleeping && (B.vx[i] != 0.0f || B.vy[i] != 0.0f || B.w[i] != 0.0f)) sleep.wake(i);
        }
        if (sleep.awakeCount() == 0) {
            st.sleepingBodies = sleep.sleepingCount();
            st.skippedNarrowphase = prevCount();
            return;
        }
    }
    syncActive();

    // Broadphase: AABB build + sweep and prune on X.
    const int blocks = (n + 63) / 64;
    par(blocks, [&](int b0, int b1) {
        const int s = b0 * 64, e = std::min(n, b1 * 64);
        if (soaOn) {
            rigidBuildAABB(soa, s, e, 0.5f * kMargin, neon);
        } else {
            for (int i = s; i < e; ++i) {
                const float c = std::fabs(B.cosT[i]), sn = std::fabs(B.sinT[i]);
                const float ex = c * B.hx[i] + sn * B.hy[i] + 0.5f * kMargin;
                const float ey = sn * B.hx[i] + c * B.hy[i] + 0.5f * kMargin;
                B.minX[i] = B.x[i] - ex; B.maxX[i] = B.x[i] + ex;
                B.minY[i] = B.y[i] - ey; B.maxY[i] = B.y[i] + ey;
            }
        }
    }, 0, 32);

    int* ord = order.data();
    if (!perf.useArena) {
        ord = scratch.alloc<int>(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) ord[i] = i;
    }
    for (int i = 1; i < n; ++i) {
        const int key = ord[i];
        const float kx = B.minX[key];
        int j = i - 1;
        while (j >= 0 && (B.minX[ord[j]] > kx || (B.minX[ord[j]] == kx && ord[j] > key))) { ord[j + 1] = ord[j]; --j; }
        ord[j + 1] = key;
    }
    ScratchList<Pair> pairs;
    for (;;) {
        pairs.bind(scratch.alloc<Pair>(static_cast<size_t>(cap)), cap);
        bool overflow = false;
        for (int i = 0; i < n && !overflow; ++i) {
            const int a = ord[i];
            for (int j = i + 1; j < n; ++j) {
                const int b = ord[j];
                if (B.minX[b] > B.maxX[a]) break;
                if (B.invM[a] <= 0.0f && B.invM[b] <= 0.0f) continue;
                if (B.minY[a] <= B.maxY[b] && B.maxY[a] >= B.minY[b] && !pairs.push({std::min(a, b), std::max(a, b)})) { overflow = true; break; }
            }
        }
        if (!overflow) break;
        growCapacity(cap * 2);
    }
    std::sort(pairs.data, pairs.data + pairs.size, [](const Pair& p, const Pair& q) { return p.a != q.a ? p.a < q.a : p.b < q.b; });

    // Narrowphase into per-pair slots (deterministic regardless of thread count).
    Manifold* slots = scratch.alloc<Manifold>(static_cast<size_t>(pairs.size));
    uint8_t* done = scratch.filled<uint8_t>(static_cast<size_t>(pairs.size), 0);
    auto narrow = [&](int s, int e) {
        for (int k = s; k < e; ++k) {
            if (done[k]) continue;
            const Pair p = pairs[k];
            if (!sleep.active(p.a) && !sleep.active(p.b)) continue;
            collideBoxesF(B, p.a, p.b, slots[k]);
            done[k] = 1;
        }
    };
    par(pairs.size, narrow, 0, 512);
    if (perf.useSleeping) {
        // Contact-graph wake propagation: an awake body touching a sleeping island wakes it.
        bool woke = true;
        while (woke) {
            woke = false;
            for (int k = 0; k < pairs.size; ++k) {
                if (!done[k] || slots[k].count == 0) continue;
                const Pair p = pairs[k];
                if (sleep.state(p.a).sleeping) { sleep.wake(p.a); woke = true; }
                if (sleep.state(p.b).sleeping) { sleep.wake(p.b); woke = true; }
            }
            if (woke) narrow(0, pairs.size);
        }
        syncActive();
    }

    // Gather manifolds and warm start from the previous step.
    currIds.clear();
    if (!perf.useArena) { std::vector<Manifold>().swap(heapCurr); }
    int cur = 0;
    const int pc = prevCount();
    for (int k = 0; k < pairs.size; ++k) {
        const Pair p = pairs[k];
        while (cur < pc && (prevAt(cur).a < p.a || (prevAt(cur).a == p.a && prevAt(cur).b < p.b))) ++cur;
        const Manifold* prev = (cur < pc && prevAt(cur).a == p.a && prevAt(cur).b == p.b) ? &prevAt(cur) : nullptr;
        if (!done[k]) {
            ++st.skippedNarrowphase;
            if (prev) pushCurr(*prev);  // keep the sleeping contact graph
            continue;
        }
        ++st.narrowphase;
        Manifold& m = slots[k];
        if (m.count == 0) continue;
        if (prev) {
            for (int c = 0; c < m.count; ++c)
                for (int d = 0; d < prev->count; ++d)
                    if (prev->c[d].key == m.c[c].key) { m.c[c].pn = prev->c[d].pn; m.c[c].pt = prev->c[d].pt; break; }
        }
        pushCurr(m);
        st.contacts += m.count;
    }

    // Islands.
    const int mc = currCount();
    int* ea = scratch.alloc<int>(static_cast<size_t>(mc));
    int* eb = scratch.alloc<int>(static_cast<size_t>(mc));
    for (int k = 0; k < mc; ++k) { ea[k] = currAt(k).a; eb[k] = currAt(k).b; }
    sleep.rebuildIslands(ea, eb, mc, sleepScratch);
    syncActive();

    // Group bodies and manifolds per island (counting sort).
    int* islandSlot = scratch.filled<int>(static_cast<size_t>(n), -1);
    int* islandStart = scratch.alloc<int>(static_cast<size_t>(n) + 1);
    int* bodyStart = scratch.alloc<int>(static_cast<size_t>(n) + 1);
    int islands = 0;
    for (int i = 0; i < n; ++i) {
        if (!sleep.active(i)) continue;
        const int r = sleep.state(i).islandId;
        if (islandSlot[r] < 0) { islandSlot[r] = islands; islandStart[islands] = 0; bodyStart[islands] = 0; ++islands; }
        ++bodyStart[islandSlot[r]];
    }
    auto ownerOf = [&](const Manifold& m) { return sleep.active(m.a) ? m.a : (sleep.active(m.b) ? m.b : -1); };
    for (int k = 0; k < mc; ++k) {
        const int o = ownerOf(currAt(k));
        if (o >= 0) ++islandStart[islandSlot[sleep.state(o).islandId]];
    }
    int accB = 0, accM = 0;
    for (int s = 0; s < islands; ++s) {
        const int cb = bodyStart[s], cm = islandStart[s];
        bodyStart[s] = accB; islandStart[s] = accM;
        accB += cb; accM += cm;
    }
    bodyStart[islands] = accB; islandStart[islands] = accM;
    int* bodiesIdx = scratch.alloc<int>(static_cast<size_t>(accB));
    int* manIdx = scratch.alloc<int>(static_cast<size_t>(accM));
    int* fillB = scratch.alloc<int>(static_cast<size_t>(islands));
    int* fillM = scratch.alloc<int>(static_cast<size_t>(islands));
    for (int s = 0; s < islands; ++s) { fillB[s] = bodyStart[s]; fillM[s] = islandStart[s]; }
    for (int i = 0; i < n; ++i) if (sleep.active(i)) bodiesIdx[fillB[islandSlot[sleep.state(i).islandId]]++] = i;
    for (int k = 0; k < mc; ++k) {
        const int o = ownerOf(currAt(k));
        if (o >= 0) manIdx[fillM[islandSlot[sleep.state(o).islandId]]++] = k;
    }
    st.solvedIslands = islands;

    // Substepped soft-contact solve, one island per task.
    const int sub = std::max(1, prm.substeps);
    const float h = dt / static_cast<float>(sub);
    const Soft sf = makeSoft(h);
    const float lk = 1.0f / (1.0f + prm.linearDamping * h);
    const float ak = 1.0f / (1.0f + prm.angularDamping * h);
    const float dgx = prm.gravityX * h, dgy = prm.gravityY * h;

    auto solveContacts = [&](int s) {
        for (int q = islandStart[s]; q < islandStart[s + 1]; ++q) {
            Manifold& m = currAt(manIdx[q]);
            for (int c = 0; c < m.count; ++c) {
                Contact& ct = m.c[c];
                const V2 rA = rot(B.cosT[ct.a], B.sinT[ct.a], ct.rA), rB = rot(B.cosT[ct.b], B.sinT[ct.b], ct.rB);
                const V2 t{-ct.n.y, ct.n.x};
                ct.mn = effM(B, ct.a, ct.b, rA, rB, ct.n);
                ct.mt = effM(B, ct.a, ct.b, rA, rB, t);
                applyImp(B, ct.a, ct.b, rA, rB, ct.n * ct.pn + t * ct.pt);
            }
        }
        for (int it = 0; it < prm.iterations; ++it) {
            const bool rev = (it & 1) != 0;
            const int cnt = islandStart[s + 1] - islandStart[s];
            for (int k = 0; k < cnt; ++k) {
                const int q = rev ? islandStart[s + 1] - 1 - k : islandStart[s] + k;
                Manifold& m = currAt(manIdx[q]);
                for (int c = 0; c < m.count; ++c) solveContactF(B, m.c[rev ? m.count - 1 - c : c], sf, prm.friction);
            }
        }
    };

    // One dispatch per step: every island runs all of its substeps on one worker.
    // SoA kernels are applied to each contiguous run of bodies inside the island.
    auto forRuns = [&](int s, auto&& f) {
        int q = bodyStart[s];
        while (q < bodyStart[s + 1]) {
            const int first = bodiesIdx[q];
            int last = first;
            while (++q < bodyStart[s + 1] && bodiesIdx[q] == last + 1) ++last;
            f(first, last + 1);
        }
    };
    par(islands, [&](int s0, int s1) {
        for (int s = s0; s < s1; ++s) for (int ss = 0; ss < sub; ++ss) {
            if (soaOn) {
                forRuns(s, [&](int a, int b) {
                    rigidIntegrateVelocity(soa, a, b, prm.gravityX, prm.gravityY, h, neon);
                    rigidDampVelocity(soa, a, b, lk, ak, neon);
                });
            } else {
                for (int q = bodyStart[s]; q < bodyStart[s + 1]; ++q) {
                    const int i = bodiesIdx[q];
                    B.vx[i] = (B.vx[i] + dgx) * lk;
                    B.vy[i] = (B.vy[i] + dgy) * lk;
                    B.w[i] *= ak;
                }
            }
            solveContacts(s);
            if (soaOn) forRuns(s, [&](int a, int b) { rigidIntegratePosition(soa, a, b, h, neon); });
            for (int q = bodyStart[s]; q < bodyStart[s + 1]; ++q) {
                const int i = bodiesIdx[q];
                if (!soaOn) {
                    B.x[i] += B.vx[i] * h;
                    B.y[i] += B.vy[i] * h;
                    B.th[i] += B.w[i] * h;
                }
                B.cosT[i] = std::cos(B.th[i]);
                B.sinT[i] = std::sin(B.th[i]);
            }
        }
    }, 0, 4);

    // Store warm-start cache.
    if (perf.useArena) {
        for (int id : prevIds) manifoldPool.release(id);
        prevIds.swap(currIds);
    } else {
        heapPrev.swap(heapCurr);
        std::vector<Manifold>().swap(heapCurr);
    }

    if (perf.useSleeping) {
        float* vx = B.vx.p; float* vy = B.vy.p; float* w = B.w.p;
        if (!soaOn) {
            vx = scratch.alloc<float>(static_cast<size_t>(n));
            vy = scratch.alloc<float>(static_cast<size_t>(n));
            w = scratch.alloc<float>(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) { vx[i] = B.vx[i]; vy[i] = B.vy[i]; w[i] = B.w[i]; }
        }
        sleepScratch.reset();
        if (sleep.update(vx, vy, w, dt, sleepScratch) > 0) {
            for (int i = 0; i < n; ++i) if (sleep.state(i).sleeping) { B.vx[i] = 0.0f; B.vy[i] = 0.0f; B.w[i] = 0.0f; }
            syncActive();
        }
        st.sleepingBodies = sleep.sleepingCount();
    }
}

void MobileRigidWorld2D::step(float dt) {
    Impl& I = *impl_;
    if (!I.ready) finalize();
    if (I.n == 0 || !std::isfinite(dt) || dt <= 0.0f) return;
    if (I.perf.useSoA) I.stepImpl(viewOf(I.soa), dt);
    else I.stepImpl(viewOf(I.aos.data()), dt);
}

namespace {
template <class Impl, class F>
auto withView(Impl& I, F&& f) {
    if (I.perf.useSoA) return f(viewOf(I.soa));
    return f(viewOf(I.aos.data()));
}
} // namespace

void MobileRigidWorld2D::applyImpulse(int i, float ix, float iy, float angular) {
    Impl& I = *impl_;
    if (!I.ready || i < 0 || i >= I.n || I.sleep.state(i).isStatic) return;
    if (!std::isfinite(ix) || !std::isfinite(iy) || !std::isfinite(angular)) return;
    I.sleep.wake(i);
    withView(I, [&](const auto& B) {
        B.vx[i] += ix * B.invM[i];
        B.vy[i] += iy * B.invM[i];
        B.w[i] += angular * B.invI[i];
    });
    I.syncActive();
}

void MobileRigidWorld2D::applyForce(int i, float fx, float fy, float dt, float torque) {
    if (!std::isfinite(dt) || dt <= 0.0f) return;
    applyImpulse(i, fx * dt, fy * dt, torque * dt);
}

void MobileRigidWorld2D::setVelocity(int i, float vx, float vy, float w) {
    Impl& I = *impl_;
    if (!I.ready || i < 0 || i >= I.n || I.sleep.state(i).isStatic) return;
    withView(I, [&](const auto& B) { B.vx[i] = vx; B.vy[i] = vy; B.w[i] = w; });
}

int MobileRigidWorld2D::bodyCount() const { return impl_->n; }
void MobileRigidWorld2D::position(int i, float& x, float& y, float& a) const {
    withView(*impl_, [&](const auto& B) { x = B.x[i]; y = B.y[i]; a = B.th[i]; });
}
void MobileRigidWorld2D::velocity(int i, float& vx, float& vy, float& w) const {
    withView(*impl_, [&](const auto& B) { vx = B.vx[i]; vy = B.vy[i]; w = B.w[i]; });
}
bool MobileRigidWorld2D::isStatic(int i) const { return impl_->sleep.state(i).isStatic != 0; }
bool MobileRigidWorld2D::isSleeping(int i) const { return impl_->sleep.state(i).sleeping != 0; }
float MobileRigidWorld2D::sleepTimer(int i) const { return impl_->sleep.state(i).sleepTimer; }
int MobileRigidWorld2D::islandId(int i) const { return impl_->sleep.state(i).islandId; }
const MobileRigidStats& MobileRigidWorld2D::stats() const { return impl_->st; }
const FrameArena& MobileRigidWorld2D::arena() const { return impl_->scratch.arena(); }

double MobileRigidWorld2D::kineticEnergy() const {
    double e = 0.0;
    withView(*impl_, [&](const auto& B) {
        for (int i = 0; i < impl_->n; ++i) {
            if (B.invM[i] <= 0.0f) continue;
            e += 0.5 * (B.vx[i] * B.vx[i] + B.vy[i] * B.vy[i]) / B.invM[i] + 0.5 * (B.w[i] * B.w[i]) / B.invI[i];
        }
    });
    return e;
}

double MobileRigidWorld2D::maxPenetration() {
    double worst = 0.0;
    withView(*impl_, [&](const auto& B) {
        Manifold m;
        for (int i = 0; i < impl_->n; ++i) {
            for (int j = i + 1; j < impl_->n; ++j) {
                if (B.invM[i] <= 0.0f && B.invM[j] <= 0.0f) continue;
                const float r = B.hx[i] + B.hy[i] + B.hx[j] + B.hy[j];
                if (std::fabs(B.x[i] - B.x[j]) > r || std::fabs(B.y[i] - B.y[j]) > r) continue;
                collideBoxesF(B, i, j, m);
                for (int c = 0; c < m.count; ++c) worst = std::max(worst, static_cast<double>(-separationF(B, m.c[c])));
            }
        }
    });
    return worst;
}

bool MobileRigidWorld2D::finite() const {
    bool ok = true;
    withView(*impl_, [&](const auto& B) {
        for (int i = 0; i < impl_->n && ok; ++i)
            ok = std::isfinite(B.x[i]) && std::isfinite(B.y[i]) && std::isfinite(B.th[i]) &&
                 std::isfinite(B.vx[i]) && std::isfinite(B.vy[i]) && std::isfinite(B.w[i]);
    });
    return ok;
}

uint64_t MobileRigidWorld2D::checksum() const {
    uint64_t h = kHashSeed;
    withView(*impl_, [&](const auto& B) {
        for (int i = 0; i < impl_->n; ++i) {
            h = hashFloat(h, B.x[i]); h = hashFloat(h, B.y[i]); h = hashFloat(h, B.th[i]);
            h = hashFloat(h, B.vx[i]); h = hashFloat(h, B.vy[i]); h = hashFloat(h, B.w[i]);
        }
    });
    return h;
}

// ============================================================================
// MobileCloth3D
// ============================================================================
namespace {
struct ParticleAoS { float px, py, pz, qx, qy, qz, vx, vy, vz, invM; };
struct ConstraintAoS { int i, j; float rest, comp, lambda; };
} // namespace

struct MobileCloth3D::Impl {
    MobilePerfConfig perf;
    MobileClothParams prm;
    WorkerPool* pool;
    ClothParticleSoA soa;
    std::vector<ClothConstraintSoA> colors;
    std::vector<ParticleAoS> aos;
    std::vector<std::vector<ConstraintAoS>> aosColors;
    int n = 0;

    template <class F>
    void par(int count, F&& f, int minBlocks) {
        if (perf.useParallel && pool) {
            ParallelForOptions o; o.minItems = minBlocks;
            pool->parallelFor(count, f, o);
        } else if (count > 0) f(0, count);
    }
};

MobileCloth3D::MobileCloth3D(const MobilePerfConfig& perf, const MobileClothParams& params, WorkerPool* pool)
    : impl_(std::make_unique<Impl>()) {
    Impl& I = *impl_;
    I.perf = perf; I.prm = params; I.pool = pool;
    const int R = std::max(2, params.rows), C = std::max(2, params.cols);
    I.prm.rows = R; I.prm.cols = C;
    I.n = R * C;
    std::vector<ParticleAoS> init(static_cast<size_t>(I.n));
    const float width = (C - 1) * params.spacing;
    for (int r = 0; r < R; ++r) for (int c = 0; c < C; ++c) {
        ParticleAoS& p = init[static_cast<size_t>(r * C + c)];
        p.px = params.originX + c * params.spacing - 0.5f * width;
        p.py = params.originY;
        p.pz = r * params.spacing;
        p.qx = p.px; p.qy = p.py; p.qz = p.pz;
        p.vx = p.vy = p.vz = 0.0f;
        p.invM = r == 0 ? 0.0f : 1.0f / params.mass;
    }
    std::vector<std::vector<ConstraintAoS>> cols(12);
    auto add = [&](int color, int a, int b, float comp) {
        const ParticleAoS& A = init[a]; const ParticleAoS& Bp = init[b];
        const float dx = A.px - Bp.px, dy = A.py - Bp.py, dz = A.pz - Bp.pz;
        cols[color].push_back({a, b, std::sqrt(dx * dx + dy * dy + dz * dz), comp, 0.0f});
    };
    for (int r = 0; r < R; ++r) for (int c = 0; c < C; ++c) {
        const int id = r * C + c;
        if (c + 1 < C) add(c % 2, id, id + 1, params.compliance);
        if (r + 1 < R) add(2 + r % 2, id, id + C, params.compliance);
        if (r + 1 < R && c + 1 < C) {
            add(4 + r % 2, id, id + C + 1, params.compliance);
            add(6 + r % 2, id + 1, id + C, params.compliance);
        }
        if (c + 2 < C) add(8 + (c / 2) % 2, id, id + 2, params.bendCompliance);
        if (r + 2 < R) add(10 + (r / 2) % 2, id, id + 2 * C, params.bendCompliance);
    }
    if (perf.useSoA) {
        I.soa.resize(I.n);
        for (int i = 0; i < I.n; ++i) {
            const ParticleAoS& p = init[i];
            I.soa.px[i] = I.soa.prevX[i] = p.px;
            I.soa.py[i] = I.soa.prevY[i] = p.py;
            I.soa.pz[i] = I.soa.prevZ[i] = p.pz;
            I.soa.invM[i] = p.invM;
        }
        I.colors.resize(cols.size());
        for (size_t k = 0; k < cols.size(); ++k) {
            std::vector<int32_t> a, b; std::vector<float> rest, comp;
            for (const auto& c : cols[k]) { a.push_back(c.i); b.push_back(c.j); rest.push_back(c.rest); comp.push_back(c.comp); }
            I.colors[k].build(a, b, rest, comp, I.soa.paddedCount - 1);
        }
    } else {
        I.aos = std::move(init);
        I.aosColors = std::move(cols);
    }
}
MobileCloth3D::~MobileCloth3D() = default;

void MobileCloth3D::setSolverBudget(int substeps, int iterations) {
    impl_->prm.substeps = std::max(1, substeps);
    impl_->prm.iterations = std::max(1, iterations);
}

void MobileCloth3D::step(float dt) {
    Impl& I = *impl_;
    if (!std::isfinite(dt) || dt <= 0.0f) return;
    const MobileClothParams& P = I.prm;
    const int sub = std::max(1, P.substeps);
    const float h = dt / static_cast<float>(sub);
    const float inv2 = 1.0f / (h * h);
    const int n = I.n;

    if (I.perf.useSoA) {
        const bool neon = I.perf.useNeon;
        constexpr int G = 256;
        const int blocks = (n + G - 1) / G;
        auto each = [&](auto&& f) {
            I.par(blocks, [&](int b0, int b1) { f(b0 * G, std::min(n, b1 * G)); }, 8);
        };
        for (int s = 0; s < sub; ++s) {
            each([&](int a, int b) {
                clothDampVelocity(I.soa, a, b, P.damping, neon);
                clothPredict(I.soa, a, b, P.windX, P.gravityY, P.windZ, h, neon);
            });
            for (auto& c : I.colors) c.resetLambdas();
            for (int it = 0; it < P.iterations; ++it) {
                for (auto& c : I.colors) {
                    const int cb = (c.count + G - 1) / G;
                    I.par(cb, [&](int b0, int b1) {
                        clothSolveDistance(I.soa, c, b0 * G, std::min(c.count, b1 * G), inv2, neon);
                    }, 8);
                }
                if (P.useCapsule) each([&](int a, int b) { clothSolveCapsule(I.soa, a, b, P.capsule, neon); });
            }
            each([&](int a, int b) { clothUpdateVelocity(I.soa, a, b, h, neon); });
        }
        return;
    }

    // Baseline AoS path with identical arithmetic.
    auto& A = I.aos;
    const float gx = P.windX * h, gy = P.gravityY * h, gz = P.windZ * h;
    const Capsule3Df& cap = P.capsule;
    const float abx = cap.bx - cap.ax, aby = cap.by - cap.ay, abz = cap.bz - cap.az;
    const float ab2 = abx * abx + aby * aby + abz * abz;
    const float invAb2 = ab2 > 1e-12f ? 1.0f / ab2 : 0.0f;
    const float r2 = cap.radius * cap.radius;
    float fx = 0.0f, fy = 1.0f, fz = 0.0f;
    if (ab2 > 1e-12f) {
        const float il = 1.0f / std::sqrt(ab2);
        const float ux = abx * il, uy = aby * il, uz = abz * il;
        float cx, cy, cz;
        if (std::fabs(ux) < 0.9f) { cx = 0.0f; cy = uz; cz = -uy; } else { cx = -uz; cy = 0.0f; cz = ux; }
        const float cl = std::sqrt(cx * cx + cy * cy + cz * cz);
        if (cl > 1e-12f) { fx = cx / cl; fy = cy / cl; fz = cz / cl; }
    }
    for (int s = 0; s < sub; ++s) {
        for (auto& p : A) {
            if (p.invM > 0.0f) { p.vx *= P.damping; p.vy *= P.damping; p.vz *= P.damping; }
            p.qx = p.px; p.qy = p.py; p.qz = p.pz;
            if (p.invM <= 0.0f) continue;
            p.vx += gx; p.vy += gy; p.vz += gz;
            p.px += p.vx * h; p.py += p.vy * h; p.pz += p.vz * h;
        }
        for (auto& col : I.aosColors) for (auto& c : col) c.lambda = 0.0f;
        for (int it = 0; it < P.iterations; ++it) {
            for (auto& col : I.aosColors) for (auto& c : col) {
                ParticleAoS& p = A[c.i]; ParticleAoS& q = A[c.j];
                const float w1 = p.invM, w2 = q.invM, ws = w1 + w2;
                if (ws <= 0.0f) continue;
                const float dx = p.px - q.px, dy = p.py - q.py, dz = p.pz - q.pz;
                const float l2 = dx * dx + dy * dy + dz * dz;
                if (l2 < 1e-12f) continue;
                const float len = std::sqrt(l2);
                const float a = c.comp * inv2;
                const float dl = (-(len - c.rest) - a * c.lambda) / (ws + a);
                c.lambda += dl;
                const float sc = dl / len;
                const float cx = dx * sc, cy = dy * sc, cz = dz * sc;
                p.px += cx * w1; p.py += cy * w1; p.pz += cz * w1;
                q.px -= cx * w2; q.py -= cy * w2; q.pz -= cz * w2;
            }
            if (P.useCapsule) for (auto& p : A) {
                if (p.invM <= 0.0f) continue;
                const float ax = p.px - cap.ax, ay = p.py - cap.ay, az = p.pz - cap.az;
                float t = (ax * abx + ay * aby + az * abz) * invAb2;
                t = std::max(0.0f, std::min(1.0f, t));
                const float qx = cap.ax + abx * t, qy = cap.ay + aby * t, qz = cap.az + abz * t;
                const float dx = p.px - qx, dy = p.py - qy, dz = p.pz - qz;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (!(d2 < r2)) continue;
                if (d2 > 1e-12f) {
                    const float sc = cap.radius / std::sqrt(d2);
                    p.px = qx + dx * sc; p.py = qy + dy * sc; p.pz = qz + dz * sc;
                } else {
                    p.px = qx + fx * cap.radius; p.py = qy + fy * cap.radius; p.pz = qz + fz * cap.radius;
                }
            }
        }
        const float inv = 1.0f / h;
        for (auto& p : A) {
            if (p.invM <= 0.0f) { p.vx = p.vy = p.vz = 0.0f; continue; }
            p.vx = (p.px - p.qx) * inv; p.vy = (p.py - p.qy) * inv; p.vz = (p.pz - p.qz) * inv;
        }
    }
}

int MobileCloth3D::particleCount() const { return impl_->n; }
int MobileCloth3D::colorCount() const { return static_cast<int>(impl_->perf.useSoA ? impl_->colors.size() : impl_->aosColors.size()); }
void MobileCloth3D::position(int i, float& x, float& y, float& z) const {
    const Impl& I = *impl_;
    if (I.perf.useSoA) { x = I.soa.px[i]; y = I.soa.py[i]; z = I.soa.pz[i]; }
    else { x = I.aos[i].px; y = I.aos[i].py; z = I.aos[i].pz; }
}
double MobileCloth3D::maxStretch() const {
    const Impl& I = *impl_;
    double worst = 0.0;
    auto edge = [&](int a, int b, float rest) {
        float ax, ay, az, bx, by, bz;
        position(a, ax, ay, az); position(b, bx, by, bz);
        const double len = std::sqrt(double(ax - bx) * (ax - bx) + double(ay - by) * (ay - by) + double(az - bz) * (az - bz));
        worst = std::max(worst, len / rest - 1.0);
    };
    if (I.perf.useSoA) {
        for (int k = 0; k < 4; ++k) for (int c = 0; c < I.colors[k].count; ++c) edge(I.colors[k].idxI[c], I.colors[k].idxJ[c], I.colors[k].restLen[c]);
    } else {
        for (int k = 0; k < 4; ++k) for (const auto& c : I.aosColors[k]) edge(c.i, c.j, c.rest);
    }
    return worst;
}
double MobileCloth3D::maxCapsulePenetration() const {
    const Impl& I = *impl_;
    if (!I.prm.useCapsule) return 0.0;
    const Capsule3Df& c = I.prm.capsule;
    const double abx = c.bx - c.ax, aby = c.by - c.ay, abz = c.bz - c.az;
    const double l2 = abx * abx + aby * aby + abz * abz;
    double worst = 0.0;
    for (int i = I.prm.cols; i < I.n; ++i) {
        float x, y, z; position(i, x, y, z);
        double t = l2 > 1e-12 ? ((x - c.ax) * abx + (y - c.ay) * aby + (z - c.az) * abz) / l2 : 0.0;
        t = std::clamp(t, 0.0, 1.0);
        const double dx = x - (c.ax + abx * t), dy = y - (c.ay + aby * t), dz = z - (c.az + abz * t);
        worst = std::max(worst, c.radius - std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    return worst;
}
double MobileCloth3D::kineticEnergy() const {
    const Impl& I = *impl_;
    double e = 0.0;
    for (int i = 0; i < I.n; ++i) {
        const float vx = I.perf.useSoA ? I.soa.vx[i] : I.aos[i].vx;
        const float vy = I.perf.useSoA ? I.soa.vy[i] : I.aos[i].vy;
        const float vz = I.perf.useSoA ? I.soa.vz[i] : I.aos[i].vz;
        e += 0.5 * I.prm.mass * (double(vx) * vx + double(vy) * vy + double(vz) * vz);
    }
    return e;
}
bool MobileCloth3D::finite() const {
    const Impl& I = *impl_;
    if (I.perf.useSoA) return clothSoAFinite(I.soa);
    for (const auto& p : I.aos)
        if (!std::isfinite(p.px) || !std::isfinite(p.py) || !std::isfinite(p.pz) ||
            !std::isfinite(p.vx) || !std::isfinite(p.vy) || !std::isfinite(p.vz)) return false;
    return true;
}
uint64_t MobileCloth3D::checksum() const {
    uint64_t h = kHashSeed;
    for (int i = 0; i < impl_->n; ++i) {
        float x, y, z; position(i, x, y, z);
        h = hashFloat(h, x); h = hashFloat(h, y); h = hashFloat(h, z);
    }
    return h;
}

// ============================================================================
// Workloads
// ============================================================================
const char* mobileWorkloadName(MobileWorkloadKind k) {
    switch (k) {
        case MobileWorkloadKind::Rigid2DStack: return "rigid2d_stack";
        case MobileWorkloadKind::Cloth3DGrid: return "cloth3d_grid";
        case MobileWorkloadKind::MixedLODWorld: return "mixed_lod_world";
    }
    return "unknown";
}

bool parseMobileWorkload(const std::string& s, MobileWorkloadKind& out) {
    for (auto k : {MobileWorkloadKind::Rigid2DStack, MobileWorkloadKind::Cloth3DGrid, MobileWorkloadKind::MixedLODWorld})
        if (s == mobileWorkloadName(k)) { out = k; return true; }
    return false;
}

MobileParityThresholds defaultMobileThresholds(MobileWorkloadKind k) {
    MobileParityThresholds t;
    switch (k) {
        case MobileWorkloadKind::Rigid2DStack:
            t.positionRms = 0.01; t.lodPositionRms = 0.01; t.penetrationDiff = 0.005; t.energyLimit = 0.01; break;
        case MobileWorkloadKind::Cloth3DGrid:
            t.positionRms = 0.005; t.lodPositionRms = 0.005; t.penetrationDiff = 0.002; t.stretchDiff = 0.005; t.energyLimit = 0.5; break;
        case MobileWorkloadKind::MixedLODWorld:
            t.positionRms = 0.01; t.lodPositionRms = 0.03; t.penetrationDiff = 0.015; t.stretchDiff = 0.01; t.energyLimit = 0.01; break;
    }
    return t;
}

MobileParity compareMobileQuality(const MobileQuality& a, const MobileQuality& b, const MobileParityThresholds& th) {
    MobileParity r;
    if (a.positions.size() != b.positions.size() || a.positions.empty()) return r;
    const size_t n = a.positions.size() / 3;
    double s0 = 0.0, s1 = 0.0; size_t n0 = 0, n1 = 0;
    for (size_t i = 0; i < n; ++i) {
        double d2 = 0.0;
        for (int k = 0; k < 3; ++k) { const double d = double(a.positions[3 * i + k]) - b.positions[3 * i + k]; d2 += d * d; }
        const bool reduced = i < b.tiers.size() && b.tiers[i] > 0;
        if (reduced) { s1 += d2; ++n1; } else { s0 += d2; ++n0; }
    }
    r.positionRms = n0 ? std::sqrt(s0 / n0) : 0.0;
    r.lodPositionRms = n1 ? std::sqrt(s1 / n1) : 0.0;
    r.penetrationDiff = std::fabs(a.maxPenetration - b.maxPenetration);
    r.stretchDiff = std::fabs(a.clothStretch - b.clothStretch);
    r.baselineEnergy = a.restingEnergy;
    r.optimizedEnergy = b.restingEnergy;
    auto within = [](double v, double lim) { return std::isfinite(v) && v <= lim; };
    // The optimized run may not carry noticeably more kinetic energy than the baseline.
    // The absolute ceiling applies once the baseline itself has settled below it.
    const bool settled = a.restingEnergy <= th.energyLimit;
    const double allowed = settled ? th.energyLimit : a.restingEnergy * 2.0 + th.energyDiff;
    r.stable = a.finite && b.finite && std::isfinite(a.restingEnergy) && within(b.restingEnergy, allowed) &&
               within(b.restingEnergy - a.restingEnergy, settled ? th.energyDiff : a.restingEnergy + th.energyDiff);
    r.pass = r.stable && within(r.positionRms, th.positionRms) && within(r.lodPositionRms, th.lodPositionRms) &&
             within(r.penetrationDiff, th.penetrationDiff) && within(r.stretchDiff, th.stretchDiff);
    return r;
}

namespace {
void buildStacks(MobileRigidWorld2D& w, int stacks, int height, float x0, float gap) {
    const float pitch = 1.6f;
    const float span = stacks * pitch;
    w.addBox(x0 + 0.5f * span - 0.5f * pitch, -0.5f, 0.5f * span + 1.0f, 0.5f, 0.0f);
    for (int s = 0; s < stacks; ++s)
        for (int k = 0; k < height; ++k)
            w.addBox(x0 + s * pitch, 0.25f + gap + k * (0.5f + gap), 0.25f, 0.25f, 1.0f);
    w.finalize();
}

MobileClothParams clothParams(int res, float ox) {
    MobileClothParams p;
    p.rows = p.cols = res;
    p.originX = ox;
    const float len = (res - 1) * p.spacing;
    p.capsule = Capsule3Df{ox - 0.4f * len, p.originY - 0.45f, 0.35f * len, ox + 0.4f * len, p.originY - 0.45f, 0.35f * len, 0.18f};
    return p;
}
} // namespace

struct MobileWorkload::Impl {
    MobileWorkloadKind kind;
    MobilePerfConfig perf;
    std::unique_ptr<WorkerPool> pool;
    std::vector<std::unique_ptr<MobileRigidWorld2D>> rigids;
    std::vector<std::unique_ptr<MobileCloth3D>> cloths;
    PhysicsLODManager lod;
    std::vector<PhysicsLODInput> lodIn;
    std::vector<PhysicsLODDecision> lodOut;
    std::vector<float> prevState, renderState;   // LOD2 interpolation buffers
    std::vector<int> stateOffset;
    int perturbCount = 0;

    WorkerPool* wp() { return pool.get(); }

    template <class F>
    void forEachEntity(int count, F&& f) {
        if (pool) {
            ParallelForOptions o; o.grain = 1; o.minItems = 2;
            pool->parallelForEach(count, f, o);
        } else {
            for (int i = 0; i < count; ++i) f(i);
        }
    }

    void capture(int e, std::vector<float>& dst) {
        MobileRigidWorld2D& w = *rigids[e];
        int o = stateOffset[e];
        for (int i = 0; i < w.bodyCount(); ++i) {
            float x, y, a; w.position(i, x, y, a);
            dst[o++] = x; dst[o++] = y;
        }
    }
};

MobileWorkload::MobileWorkload(MobileWorkloadKind kind, const MobilePerfConfig& perf, int scale)
    : impl_(std::make_unique<Impl>()) {
    Impl& I = *impl_;
    I.kind = kind; I.perf = perf;
    scale = std::max(1, scale);
    if (perf.useParallel) {
        WorkerPoolConfig c; c.threads = perf.threads;
        I.pool = std::make_unique<WorkerPool>(c);
    }
    MobileRigidParams rp;
    if (kind == MobileWorkloadKind::Rigid2DStack) {
        auto w = std::make_unique<MobileRigidWorld2D>(perf, rp, I.wp());
        buildStacks(*w, 80 * scale, 8, 0.0f, 0.05f);
        I.rigids.push_back(std::move(w));
    } else if (kind == MobileWorkloadKind::Cloth3DGrid) {
        // Independent cloth panels are stepped in parallel; each panel uses SoA/NEON kernels.
        const int panels = 8 * scale;
        for (int k = 0; k < panels; ++k)
            I.cloths.push_back(std::make_unique<MobileCloth3D>(perf, clothParams(40, k * 3.0f), nullptr));
    } else {
        PhysicsLODConfig lc;
        lc.baseSubsteps = rp.substeps;
        lc.baseIterations = rp.iterations;
        I.lod = PhysicsLODManager(lc);
        const float dists[4] = {4.0f, 15.0f, 27.0f, 45.0f};
        const int perTier = 6 * scale;
        for (int t = 0; t < 4; ++t) for (int k = 0; k < perTier; ++k) {
            auto w = std::make_unique<MobileRigidWorld2D>(perf, rp, nullptr);
            buildStacks(*w, 3, 5, 0.0f, 0.03f);
            I.rigids.push_back(std::move(w));
            PhysicsLODInput in;
            in.distance = dists[t] + 0.2f * (k % 6);
            in.screenCoverage = 6.0f / (in.distance * in.distance);
            I.lodIn.push_back(in);
        }
        I.lod.resize(static_cast<int>(I.rigids.size()));
        I.lodOut.resize(I.rigids.size());
        int off = 0;
        for (auto& w : I.rigids) { I.stateOffset.push_back(off); off += 2 * w->bodyCount(); }
        I.prevState.assign(static_cast<size_t>(off), 0.0f);
        I.renderState.assign(static_cast<size_t>(off), 0.0f);
        for (int e = 0; e < static_cast<int>(I.rigids.size()); ++e) { I.capture(e, I.prevState); I.capture(e, I.renderState); }
        // One foreground cloth panel.
        MobileClothParams cp = clothParams(24, 0.0f);
        I.cloths.push_back(std::make_unique<MobileCloth3D>(perf, cp, nullptr));
    }
}
MobileWorkload::~MobileWorkload() = default;

void MobileWorkload::step(float dt) {
    Impl& I = *impl_;
    if (I.kind == MobileWorkloadKind::Rigid2DStack) {
        I.rigids[0]->step(dt);
        return;
    }
    if (I.kind == MobileWorkloadKind::Cloth3DGrid) {
        I.forEachEntity(static_cast<int>(I.cloths.size()), [&](int k) { I.cloths[k]->step(dt); });
        return;
    }
    const int ne = static_cast<int>(I.rigids.size());
    if (I.perf.useLOD) {
        // Deterministic budget signal so the workload stays reproducible.
        I.lod.beginFrame(0.5f * I.lod.config().frameBudgetMs);
        for (int e = 0; e < ne; ++e) {
            PhysicsLODInput in = I.lodIn[e];
            MobileRigidWorld2D& w = *I.rigids[e];
            // A group counts as at rest once all of its bodies are asleep.
            in.atRest = w.stats().sleepingBodies > 0 && w.stats().sleepingBodies == w.bodyCount() - 1;
            I.lodOut[e] = I.lod.evaluate(e, in);
        }
        I.forEachEntity(ne + 1, [&](int e) {
            if (e == ne) { I.cloths[0]->step(dt); return; }
            const PhysicsLODDecision& d = I.lodOut[e];
            MobileRigidWorld2D& w = *I.rigids[e];
            const int o = I.stateOffset[e];
            const int cnt = 2 * w.bodyCount();
            if (d.shouldUpdate) {
                for (int k = 0; k < cnt; ++k) I.prevState[o + k] = I.renderState[o + k];
                // Keep the substep length close to LOD0 when one update covers several frames.
                const int subs = d.stepCount > 1 ? d.substeps + d.substeps / 2 : d.substeps;
                w.setSolverBudget(subs, d.iterations);
                w.step(dt * static_cast<float>(d.stepCount));
            }
            for (int i = 0; i < w.bodyCount(); ++i) {
                float x, y, a; w.position(i, x, y, a);
                I.renderState[o + 2 * i] = PhysicsLODManager::interpolate(I.prevState[o + 2 * i], x, d.interpolation);
                I.renderState[o + 2 * i + 1] = PhysicsLODManager::interpolate(I.prevState[o + 2 * i + 1], y, d.interpolation);
            }
        });
    } else {
        I.forEachEntity(ne + 1, [&](int e) {
            if (e == ne) I.cloths[0]->step(dt);
            else I.rigids[e]->step(dt);
        });
    }
}

void MobileWorkload::perturb() {
    Impl& I = *impl_;
    const float dir = (I.perturbCount++ % 2) ? -1.0f : 1.0f;
    for (auto& w : I.rigids) {
        for (int i = 1; i < w->bodyCount(); i += 8) w->applyImpulse(i, 0.02f * dir, 0.0f);
    }
}

MobileQuality MobileWorkload::quality() {
    Impl& I = *impl_;
    MobileQuality q;
    uint64_t h = kHashSeed;
    double energy = 0.0;
    int elems = 0;
    for (size_t e = 0; e < I.rigids.size(); ++e) {
        MobileRigidWorld2D& w = *I.rigids[e];
        const uint8_t tier = (I.kind == MobileWorkloadKind::MixedLODWorld && I.perf.useLOD) ? static_cast<uint8_t>(I.lod.tier(static_cast<int>(e))) : 0;
        for (int i = 0; i < w.bodyCount(); ++i) {
            if (w.isStatic(i)) continue;
            float x, y, a; w.position(i, x, y, a);
            q.positions.push_back(x); q.positions.push_back(y); q.positions.push_back(0.0f);
            q.tiers.push_back(tier);
            ++elems;
        }
        q.maxPenetration = std::max(q.maxPenetration, w.maxPenetration());
        energy += w.kineticEnergy();
        q.finite = q.finite && w.finite();
        h = (h ^ w.checksum()) * 1099511628211ull;
    }
    for (auto& c : I.cloths) {
        for (int i = 0; i < c->particleCount(); ++i) {
            float x, y, z; c->position(i, x, y, z);
            q.positions.push_back(x); q.positions.push_back(y); q.positions.push_back(z);
            q.tiers.push_back(0);
            ++elems;
        }
        q.maxPenetration = std::max(q.maxPenetration, c->maxCapsulePenetration());
        q.clothStretch = std::max(q.clothStretch, c->maxStretch());
        energy += c->kineticEnergy();
        q.finite = q.finite && c->finite();
        h = (h ^ c->checksum()) * 1099511628211ull;
    }
    q.restingEnergy = elems ? energy / elems : 0.0;
    q.checksum = h;
    return q;
}

int MobileWorkload::elementCount() const {
    int n = 0;
    for (auto& w : impl_->rigids) n += w->bodyCount();
    for (auto& c : impl_->cloths) n += c->particleCount();
    return n;
}
int MobileWorkload::threads() const { return impl_->pool ? impl_->pool->threadCount() : 1; }
int MobileWorkload::lodCount(PhysicsLOD t) const {
    if (impl_->kind != MobileWorkloadKind::MixedLODWorld) return 0;
    if (!impl_->perf.useLOD) return t == PhysicsLOD::LOD0 ? static_cast<int>(impl_->rigids.size()) : 0;
    return impl_->lod.countInTier(t);
}
int MobileWorkload::sleepingCount() const {
    int s = 0;
    for (auto& w : impl_->rigids) for (int i = 0; i < w->bodyCount(); ++i) if (w->isSleeping(i)) ++s;
    return s;
}
std::string MobileWorkload::describe() const {
    const Impl& I = *impl_;
    switch (I.kind) {
        case MobileWorkloadKind::Rigid2DStack: return std::to_string(I.rigids[0]->bodyCount() - 1) + " stacked 2D boxes";
        case MobileWorkloadKind::Cloth3DGrid: return std::to_string(I.cloths.size()) + " cloth panels, " + std::to_string(elementCount()) + " particles";
        case MobileWorkloadKind::MixedLODWorld: return std::to_string(I.rigids.size()) + " rigid groups across 4 LOD bands + 1 cloth";
    }
    return "";
}

} // namespace mphys
