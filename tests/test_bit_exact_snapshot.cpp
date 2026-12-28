// S5: bit-exact solver snapshots, atomic restore and full state hashing
// (design ported from symplect3d PR #52: src/leaf.rs, src/film.rs, src/shishi_odoshi.rs).
#include "mphys/banded_xpbd.hpp"
#include "mphys/falling_leaf.hpp"
#include "mphys/shallow_water.hpp"
#include "mphys/snapshot.hpp"
#include "mphys/test_framework.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace {
std::atomic<bool> gTrack{false};
std::atomic<long long> gAllocs{0};
} // namespace

#if !defined(__SANITIZE_ADDRESS__)
namespace {
void note() { if (gTrack.load(std::memory_order_relaxed)) gAllocs.fetch_add(1, std::memory_order_relaxed); }
void* countedAlloc(std::size_t n) { note(); return std::malloc(n ? n : 1); }
} // namespace
void* operator new(std::size_t n) { void* p = countedAlloc(n); if (!p) throw std::bad_alloc(); return p; }
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return countedAlloc(n); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return countedAlloc(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    note();
    void* p = nullptr;
    const std::size_t al = std::max(static_cast<std::size_t>(a), sizeof(void*));
    if (posix_memalign(&p, al, n ? n : 1) != 0) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
#endif

using namespace mphys;

namespace {

constexpr std::size_t kHeader = kSnapshotHeaderBytes;

std::string hex(std::uint64_t h) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "0x%016llx", static_cast<unsigned long long>(h));
    return buf;
}

std::uint32_t getU32(const std::vector<std::uint8_t>& b, std::size_t off) {
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= std::uint32_t(b[off + i]) << (8 * i);
    return v;
}
void putU32(std::vector<std::uint8_t>& b, std::size_t off, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) b[off + i] = std::uint8_t(v >> (8 * i));
}
void putF32(std::vector<std::uint8_t>& b, std::size_t off, float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    putU32(b, off, bits);
}
float getF32(const std::vector<std::uint8_t>& b, std::size_t off) {
    std::uint32_t bits = getU32(b, off);
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}
void putF64(std::vector<std::uint8_t>& b, std::size_t off, double v) {
    std::uint64_t bits;
    std::memcpy(&bits, &v, 8);
    for (int i = 0; i < 8; ++i) b[off + i] = std::uint8_t(bits >> (8 * i));
}

bool sameBytes(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()) == 0;
}

template <class T>
bool sameVec(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

// Raw output buffers of each solver, for memcmp against the continuously stepped reference.
std::vector<float> leafRaw(const FallingLeaves& L) {
    const LeafSoAView v = L.view();
    std::vector<float> out;
    const float* lanes[14] = {v.px, v.py, v.pz, v.vx, v.vy, v.vz, v.wx, v.wy, v.wz, v.qx, v.qy, v.qz, v.qw, v.size};
    for (const float* a : lanes) out.insert(out.end(), a, a + v.count);
    return out;
}
std::vector<float> clothRaw(const BandedClothSim& c) {
    const ParticleSoA& p = c.particles();
    std::vector<float> out;
    for (const auto* a : {&p.px, &p.py, &p.pz, &p.vx, &p.vy, &p.vz}) out.insert(out.end(), a->begin(), a->end());
    return out;
}
std::vector<float> strandRaw(const BandedStrandSim& s) {
    std::vector<float> out;
    for (int i = 0; i < s.count(); ++i)
        for (int n = 0; n < s.nodes(); ++n) {
            float x, y, z, vx, vy, vz;
            s.position(i, n, x, y, z);
            s.velocity(i, n, vx, vy, vz);
            out.insert(out.end(), {x, y, z, vx, vy, vz});
        }
    return out;
}
std::vector<double> waterRaw(const ShallowWater2D& w) {
    std::vector<double> out = w.height();
    out.insert(out.end(), w.momentumX().begin(), w.momentumX().end());
    out.insert(out.end(), w.momentumY().begin(), w.momentumY().end());
    return out;
}

// ---------------------------------------------------------------- scenes
constexpr int kLeaves = 48;

LeafWindField leafWind() {
    LeafWindField w;
    w.base = {0.6, 0.0, 0.2};
    w.gustAmplitude = 0.4f;
    w.turbulence = 0.3f;
    return w;
}

void fillLeaves(FallingLeaves& L) {
    L.setWind(leafWind());
    LeafBounds b;
    b.groundEnabled = true;
    L.setBounds(b);
    for (int i = 0; i < kLeaves; ++i) {
        const float f = float(i);
        const Quat q = Quat::fromAxisAngle(Vec3{0.3, 1.0, 0.2}, 0.37 * f);
        L.add(Vec3{-0.5 + 0.02 * f, 1.0 + 0.01 * (i % 7), 0.03 * (i % 5)}, Vec3{0.1, 0.0, -0.05}, q,
              0.8f + 0.01f * f, Vec3{0.0, 0.5, 0.0});
    }
    LeafGesture g;
    g.center = {0, 1.0, 0};
    g.radius = 0.6f;
    g.swirl = 0.8f;
    g.duration = 0.5f;
    L.applyGesture(g);
}

BandedClothConfig clothCfg() {
    BandedClothConfig c;
    c.rows = 20;
    c.cols = 16;
    c.substeps = 3;
    return c;
}
void dressCloth(BandedClothSim& c) {
    c.setWindField(WindField3D(1.5f, 0.2f, 0.7f), 1.1f, 1.2f);
    c.pin(0, 3);
}

BandedStrandConfig strandCfg() {
    BandedStrandConfig c;
    c.count = 7;
    c.nodes = 24;
    c.substeps = 3;
    return c;
}
void dressStrand(BandedStrandSim& s) {
    s.enableFiberDrag(WindField3D(2.0f, 0.0f, 1.0f));
    s.setVelocity(3, 10, 0.2f, 0.0f, 0.1f);
}

ShallowWaterConfig waterCfg() {
    ShallowWaterConfig c;
    c.nx = 40;
    c.ny = 32;
    return c;
}
void fillWater(ShallowWater2D& w) {
    w.addDrop(12, 10, 3.0, 0.4);
    w.addDrop(28, 20, 4.0, -0.2);
    w.addMomentum(20, 16, 0.3, -0.1);
}

// ---------------------------------------------------------------- corruption helpers
enum class Corrupt { Magic, Version, Checksum, Truncated, Trailing, Schema };

std::vector<std::uint8_t> corruptContainer(std::vector<std::uint8_t> b, Corrupt c) {
    switch (c) {
        case Corrupt::Magic: b[1] ^= 0x5a; break;
        case Corrupt::Version: b[8] = 9; break;
        case Corrupt::Checksum: b[24] ^= 0x01; break;
        case Corrupt::Truncated: b.resize(b.size() - 3); break;
        case Corrupt::Trailing: b.push_back(0); break;
        case Corrupt::Schema: b[12] ^= 0xff; break;
    }
    return b;
}
const char* corruptName(Corrupt c) {
    switch (c) {
        case Corrupt::Magic: return "magic";
        case Corrupt::Version: return "version";
        case Corrupt::Checksum: return "checksum";
        case Corrupt::Truncated: return "truncated";
        case Corrupt::Trailing: return "trailing garbage";
        case Corrupt::Schema: return "schema";
    }
    return "?";
}

// Edits payload bytes and fixes the checksum so the payload validation itself is exercised.
template <class Edit>
std::vector<std::uint8_t> editPayload(std::vector<std::uint8_t> b, Edit edit) {
    edit(b);
    resealSnapshot(b);
    return b;
}

} // namespace

int main() {
    TestSuite t("bit_exact_snapshot");
    const float dt = 1.0f / 60.0f;
    const int K = 45, N = 30;
    std::printf("== test_bit_exact_snapshot (S5 symplect3d PR #52 bit-exact snapshots) ==\n");

    std::size_t leafBytes = 0, clothBytes = 0, strandBytes = 0, waterBytes = 0;
    std::uint64_t leafHash = 0, clothHash = 0, strandHash = 0, waterHash = 0;
    int rollbackCases = 0;

    // ================================================================ FallingLeaves
    {
        FallingLeaves ref(LeafSpec::maple(), 64);
        fillLeaves(ref);
        for (int i = 0; i < K; ++i) ref.step();
        std::vector<std::uint8_t> snap;
        ref.exportSnapshot(snap);
        leafBytes = snap.size();

        FallingLeaves fresh(LeafSpec::maple(), 64);
        fillLeaves(fresh);
        FallingLeaves diverged(LeafSpec::maple(), 64);
        fillLeaves(diverged);
        for (int i = 0; i < 17; ++i) diverged.step();
        diverged.add(Vec3{0, 2, 0});

        const SnapshotError e1 = fresh.restoreSnapshot(snap.data(), snap.size());
        const SnapshotError e2 = diverged.restoreSnapshot(snap.data(), snap.size());
        const bool restoredSame = fresh.stateHash() == ref.stateHash() && diverged.stateHash() == ref.stateHash();
        for (int i = 0; i < N; ++i) { ref.step(); fresh.step(); diverged.step(); }
        leafHash = ref.stateHash();
        const auto rr = leafRaw(ref);
        t.check("leaves: restore into fresh and diverged solvers succeeds", e1 == SnapshotError::Ok && e2 == SnapshotError::Ok,
                std::string(snapshotErrorName(e1)) + ", " + snapshotErrorName(e2));
        t.check("leaves: restored state hash equals saved hash", restoredSame);
        t.check("leaves: resume K+N is bit-identical (fresh)", fresh.stateHash() == ref.stateHash() && sameVec(leafRaw(fresh), rr),
                hex(ref.stateHash()) + " vs " + hex(fresh.stateHash()));
        t.check("leaves: resume K+N is bit-identical (diverged)", diverged.stateHash() == ref.stateHash() && sameVec(leafRaw(diverged), rr),
                hex(diverged.stateHash()));
        t.check("leaves: time resumes exactly", fresh.time() == ref.time() && fresh.count() == ref.count());

        // Quaternion without re-normalization.
        const std::size_t n = std::size_t(getU32(snap, kHeader));
        const std::size_t lanesOff = kHeader + 4 + 1 + 8 + 24 + 4 + std::size_t(FallingLeaves::kMaxGestures) * (72 + 24);
        const std::size_t qx = lanesOff + 9 * 4 * n, qy = lanesOff + 10 * 4 * n, qz = lanesOff + 11 * 4 * n, qw = lanesOff + 12 * 4 * n;
        auto withQuat = [&](float s) {
            return editPayload(snap, [&](std::vector<std::uint8_t>& b) {
                putF32(b, qx, 0.0f); putF32(b, qy, 0.0f); putF32(b, qz, 0.0f); putF32(b, qw, s);
            });
        };
        {
            const auto q = withQuat(1.00005f);
            FallingLeaves L(LeafSpec::maple(), 64);
            fillLeaves(L);
            const SnapshotError e = L.restoreSnapshot(q.data(), q.size());
            const Quat o = L.orientation(0);
            const float stored[4] = {float(o.x), float(o.y), float(o.z), float(o.w)};
            const float want[4] = {0.0f, 0.0f, 0.0f, 1.00005f};
            std::vector<std::uint8_t> again;
            L.exportSnapshot(again);
            const bool bits = std::memcmp(stored, want, sizeof want) == 0 && getF32(again, qw) == 1.00005f &&
                              std::memcmp(&stored[3], &want[3], 4) == 0;
            t.check("leaves: |q| = 1.00005 accepted and bits preserved (no re-normalization)", e == SnapshotError::Ok && bits,
                    "w bits " + std::to_string(getU32(again, qw)));
            // The solver itself keeps using the stored bits: hash differs from a normalized copy.
            FallingLeaves M(LeafSpec::maple(), 64);
            fillLeaves(M);
            const auto q1 = withQuat(1.0f);
            M.restoreSnapshot(q1.data(), q1.size());
            t.check("leaves: un-normalized quaternion changes state hash vs unit quaternion", M.stateHash() != L.stateHash());
        }
        for (float s : {0.9998f, 1.0002f, 0.0f, std::numeric_limits<float>::quiet_NaN()}) {
            const auto q = withQuat(s);
            FallingLeaves L(LeafSpec::maple(), 64);
            fillLeaves(L);
            for (int i = 0; i < 5; ++i) L.step();
            std::vector<std::uint8_t> before;
            L.exportSnapshot(before);
            const auto h = L.stateHash();
            const SnapshotError e = L.restoreSnapshot(q.data(), q.size());
            std::vector<std::uint8_t> after;
            L.exportSnapshot(after);
            ++rollbackCases;
            const bool expectInvalid = std::isnan(s) || s == 0.0f ? e != SnapshotError::Ok : e == SnapshotError::InvalidQuaternion;
            t.check("leaves: quaternion scale " + std::to_string(s) + " rejected, state untouched",
                    expectInvalid && L.stateHash() == h && sameBytes(before, after), snapshotErrorName(e));
        }
        // Boundary values are accepted.
        for (float s : {0.9999f, 1.0001f}) {
            const auto q = withQuat(s);
            FallingLeaves L(LeafSpec::maple(), 64);
            const SnapshotError e = L.restoreSnapshot(q.data(), q.size());
            std::vector<std::uint8_t> again;
            L.exportSnapshot(again);
            t.check("leaves: quaternion scale " + std::to_string(s) + " on the bound accepted bit-exact",
                    e == SnapshotError::Ok && getU32(again, qw) == getU32(q, qw));
        }

        // Atomic rollback on container and payload corruption.
        FallingLeaves L(LeafSpec::maple(), 64);
        fillLeaves(L);
        for (int i = 0; i < 9; ++i) L.step();
        std::vector<std::uint8_t> before;
        L.exportSnapshot(before);
        const auto h = L.stateHash();
        auto expectFail = [&](const std::string& name, const std::vector<std::uint8_t>& bad, SnapshotError want) {
            const SnapshotError e = L.restoreSnapshot(bad.data(), bad.size());
            std::vector<std::uint8_t> after;
            L.exportSnapshot(after);
            ++rollbackCases;
            t.check("leaves: reject " + name + ", state untouched",
                    e != SnapshotError::Ok && (want == SnapshotError::Ok || e == want) && L.stateHash() == h && sameBytes(before, after),
                    snapshotErrorName(e));
        };
        for (Corrupt c : {Corrupt::Magic, Corrupt::Version, Corrupt::Checksum, Corrupt::Truncated, Corrupt::Trailing, Corrupt::Schema})
            expectFail(corruptName(c), corruptContainer(snap, c), SnapshotError::Ok);
        expectFail("null buffer", {}, SnapshotError::Truncated);
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        expectFail("NaN position", editPayload(snap, [&](auto& b) { putF32(b, lanesOff + 4 * 3, nan); }), SnapshotError::NonFinite);
        expectFail("Inf velocity", editPayload(snap, [&](auto& b) { putF32(b, lanesOff + 4 * n + 4, inf); }), SnapshotError::NonFinite);
        expectFail("NaN sleep lane", editPayload(snap, [&](auto& b) { putF32(b, lanesOff + 14 * 4 * n, nan); }), SnapshotError::NonFinite);
        expectFail("negative sleep counter", editPayload(snap, [&](auto& b) { putF32(b, lanesOff + 14 * 4 * n, -1.0f); }), SnapshotError::InvalidBoundary);
        expectFail("size out of range", editPayload(snap, [&](auto& b) { putF32(b, lanesOff + 13 * 4 * n, 0.0f); }), SnapshotError::OutOfRange);
        expectFail("leaf count beyond capacity", editPayload(snap, [&](auto& b) { putU32(b, kHeader, 1000); }), SnapshotError::DimensionMismatch);
        expectFail("negative time", editPayload(snap, [&](auto& b) { putF64(b, kHeader + 5, -1.0); }), SnapshotError::InvalidBoundary);
        expectFail("sleep flag not boolean", editPayload(snap, [&](auto& b) { b[kHeader + 4] = 7; }), SnapshotError::InvalidBoundary);
        expectFail("NaN gust remaining", editPayload(snap, [&](auto& b) { putF32(b, kHeader + 4 + 1 + 8 + 24 + 4 + 72 + 20, nan); }), SnapshotError::NonFinite);
        {
            const SnapshotError e = L.restoreSnapshot(nullptr, 16);
            std::vector<std::uint8_t> after;
            L.exportSnapshot(after);
            ++rollbackCases;
            t.check("leaves: reject null pointer, state untouched", e == SnapshotError::NullBuffer && sameBytes(before, after));
        }

        // Hash coverage: every dynamic field family changes the hash.
        {
            FallingLeaves A(LeafSpec::maple(), 64);
            fillLeaves(A);
            for (int i = 0; i < 6; ++i) A.step();
            std::vector<std::uint8_t> base;
            A.exportSnapshot(base);
            const auto h0 = A.stateHash();
            int changed = 0, tried = 0;
            auto mutate = [&](const char* what, std::size_t off, bool isDouble) {
                auto m = editPayload(base, [&](auto& b) {
                    if (isDouble) b[off] ^= 0x01; else b[off] ^= 0x01;
                });
                FallingLeaves B(LeafSpec::maple(), 64);
                fillLeaves(B);
                const SnapshotError e = B.restoreSnapshot(m.data(), m.size());
                ++tried;
                if (e == SnapshotError::Ok && B.stateHash() != h0) ++changed;
                else std::printf("    hash coverage miss: %s (%s)\n", what, snapshotErrorName(e));
            };
            mutate("count-independent sleeping flag", kHeader + 4, false);
            mutate("time", kHeader + 5, true);
            mutate("last gravity", kHeader + 13, true);
            mutate("last air", kHeader + 37, false);
            mutate("gust remaining", kHeader + 41 + 92, false);
            for (int k = 0; k < 18; ++k) mutate("lane", lanesOff + std::size_t(k) * 4 * n + 4 * 2, false);
            t.check("leaves: stateHash covers every dynamic field (sleep lanes, gusts, time, environment)",
                    changed == tried, std::to_string(changed) + "/" + std::to_string(tried));
        }
    }

    // ================================================================ BandedClothSim
    {
        BandedClothSim ref(clothCfg());
        dressCloth(ref);
        for (int i = 0; i < K; ++i) ref.step(dt);
        std::vector<std::uint8_t> snap;
        ref.exportSnapshot(snap);
        clothBytes = snap.size();

        BandedClothSim fresh(clothCfg());
        dressCloth(fresh);
        BandedClothSim diverged(clothCfg());
        dressCloth(diverged);
        for (int i = 0; i < 20; ++i) diverged.step(dt);
        diverged.setPosition(5, 5, 0.3f, 0.2f, 0.1f);
        const SnapshotError e1 = fresh.restoreSnapshot(snap.data(), snap.size());
        const SnapshotError e2 = diverged.restoreSnapshot(snap.data(), snap.size());
        const bool restoredSame = fresh.stateHash() == ref.stateHash() && diverged.stateHash() == ref.stateHash();
        for (int i = 0; i < N; ++i) { ref.step(dt); fresh.step(dt); diverged.step(dt); }
        clothHash = ref.stateHash();
        const auto rr = clothRaw(ref);
        t.check("cloth: restore succeeds", e1 == SnapshotError::Ok && e2 == SnapshotError::Ok);
        t.check("cloth: restored state hash equals saved hash", restoredSame);
        t.check("cloth: resume K+N bit-identical (fresh)", fresh.stateHash() == ref.stateHash() && sameVec(clothRaw(fresh), rr), hex(ref.stateHash()));
        t.check("cloth: resume K+N bit-identical (diverged)", diverged.stateHash() == ref.stateHash() && sameVec(clothRaw(diverged), rr), hex(diverged.stateHash()));

        BandedClothSim L(clothCfg());
        dressCloth(L);
        for (int i = 0; i < 11; ++i) L.step(dt);
        std::vector<std::uint8_t> before;
        L.exportSnapshot(before);
        const auto h = L.stateHash();
        auto expectFail = [&](const std::string& name, const std::vector<std::uint8_t>& bad, SnapshotError want) {
            const SnapshotError e = L.restoreSnapshot(bad.data(), bad.size());
            std::vector<std::uint8_t> after;
            L.exportSnapshot(after);
            ++rollbackCases;
            t.check("cloth: reject " + name + ", state untouched",
                    e != SnapshotError::Ok && (want == SnapshotError::Ok || e == want) && L.stateHash() == h && sameBytes(before, after),
                    snapshotErrorName(e));
        };
        for (Corrupt c : {Corrupt::Magic, Corrupt::Version, Corrupt::Checksum, Corrupt::Truncated, Corrupt::Trailing, Corrupt::Schema})
            expectFail(corruptName(c), corruptContainer(snap, c), SnapshotError::Ok);
        const std::size_t n = std::size_t(clothCfg().rows * clothCfg().cols);
        const std::size_t body = kHeader + 12;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        expectFail("NaN position", editPayload(snap, [&](auto& b) { putF32(b, body + 4 * 4, nan); }), SnapshotError::NonFinite);
        expectFail("Inf previous position", editPayload(snap, [&](auto& b) { putF32(b, body + 4 * (3 * n + 2), std::numeric_limits<float>::infinity()); }), SnapshotError::NonFinite);
        expectFail("NaN velocity", editPayload(snap, [&](auto& b) { putF32(b, body + 4 * (7 * n + 1), nan); }), SnapshotError::NonFinite);
        expectFail("negative inverse mass", editPayload(snap, [&](auto& b) { putF32(b, body + 4 * (9 * n + 5), -0.5f); }), SnapshotError::NegativeMass);
        expectFail("grid rows mismatch", editPayload(snap, [&](auto& b) { putU32(b, kHeader, 21); }), SnapshotError::DimensionMismatch);
        expectFail("grid cols mismatch", editPayload(snap, [&](auto& b) { putU32(b, kHeader + 4, 15); }), SnapshotError::DimensionMismatch);
        expectFail("negative time", editPayload(snap, [&](auto& b) { putF32(b, kHeader + 8, -0.25f); }), SnapshotError::InvalidBoundary);
        expectFail("NaN time", editPayload(snap, [&](auto& b) { putF32(b, kHeader + 8, nan); }), SnapshotError::NonFinite);
        {
            BandedClothConfig other = clothCfg();
            other.rows = 10;
            BandedClothSim small(other);
            std::vector<std::uint8_t> sb;
            small.exportSnapshot(sb);
            const SnapshotError e = small.restoreSnapshot(snap.data(), snap.size());
            std::vector<std::uint8_t> sa;
            small.exportSnapshot(sa);
            ++rollbackCases;
            t.check("cloth: snapshot of another grid rejected, state untouched", e == SnapshotError::DimensionMismatch && sameBytes(sb, sa));
        }

        // Hash coverage.
        {
            BandedClothSim base(clothCfg());
            dressCloth(base);
            base.restoreSnapshot(snap.data(), snap.size());
            const auto hb = base.stateHash();
            int changed = 0, tried = 0;
            for (int a = 0; a < 10; ++a) {
                auto m = editPayload(snap, [&](auto& b) { b[body + 4 * (std::size_t(a) * n + 7)] ^= 0x01; });
                BandedClothSim B(clothCfg());
                dressCloth(B);
                const SnapshotError e = B.restoreSnapshot(m.data(), m.size());
                ++tried;
                if (e == SnapshotError::Ok && B.stateHash() != hb) ++changed;
            }
            {
                auto m = editPayload(snap, [&](auto& b) { b[kHeader + 8] ^= 0x01; });
                BandedClothSim B(clothCfg());
                dressCloth(B);
                const SnapshotError e = B.restoreSnapshot(m.data(), m.size());
                ++tried;
                if (e == SnapshotError::Ok && B.stateHash() != hb) ++changed;
            }
            t.check("cloth: stateHash covers positions, prev, velocities, invMass and time", changed == tried,
                    std::to_string(changed) + "/" + std::to_string(tried));
        }
    }

    // ================================================================ BandedStrandSim
    {
        BandedStrandSim ref(strandCfg());
        dressStrand(ref);
        for (int i = 0; i < K; ++i) ref.step(dt);
        std::vector<std::uint8_t> snap;
        ref.exportSnapshot(snap);
        strandBytes = snap.size();

        BandedStrandSim fresh(strandCfg());
        dressStrand(fresh);
        BandedStrandSim diverged(strandCfg());
        dressStrand(diverged);
        for (int i = 0; i < 13; ++i) diverged.step(dt);
        diverged.setPosition(2, 6, 0.1f, 0.4f, 0.2f);
        const SnapshotError e1 = fresh.restoreSnapshot(snap.data(), snap.size());
        const SnapshotError e2 = diverged.restoreSnapshot(snap.data(), snap.size());
        const bool restoredSame = fresh.stateHash() == ref.stateHash() && diverged.stateHash() == ref.stateHash();
        for (int i = 0; i < N; ++i) { ref.step(dt); fresh.step(dt); diverged.step(dt); }
        strandHash = ref.stateHash();
        const auto rr = strandRaw(ref);
        t.check("strand: restore succeeds", e1 == SnapshotError::Ok && e2 == SnapshotError::Ok,
                std::string(snapshotErrorName(e1)) + ", " + snapshotErrorName(e2));
        t.check("strand: restored state hash equals saved hash", restoredSame);
        t.check("strand: resume K+N bit-identical (fresh)", fresh.stateHash() == ref.stateHash() && sameVec(strandRaw(fresh), rr), hex(ref.stateHash()));
        t.check("strand: resume K+N bit-identical (diverged)", diverged.stateHash() == ref.stateHash() && sameVec(strandRaw(diverged), rr), hex(diverged.stateHash()));

        BandedStrandSim L(strandCfg());
        dressStrand(L);
        for (int i = 0; i < 8; ++i) L.step(dt);
        std::vector<std::uint8_t> before;
        L.exportSnapshot(before);
        const auto h = L.stateHash();
        auto expectFail = [&](const std::string& name, const std::vector<std::uint8_t>& bad, SnapshotError want) {
            const SnapshotError e = L.restoreSnapshot(bad.data(), bad.size());
            std::vector<std::uint8_t> after;
            L.exportSnapshot(after);
            ++rollbackCases;
            t.check("strand: reject " + name + ", state untouched",
                    e != SnapshotError::Ok && (want == SnapshotError::Ok || e == want) && L.stateHash() == h && sameBytes(before, after),
                    snapshotErrorName(e));
        };
        for (Corrupt c : {Corrupt::Magic, Corrupt::Version, Corrupt::Checksum, Corrupt::Truncated, Corrupt::Trailing, Corrupt::Schema})
            expectFail(corruptName(c), corruptContainer(snap, c), SnapshotError::Ok);
        const std::size_t body = kHeader + 18;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        expectFail("NaN position", editPayload(snap, [&](auto& b) { putF32(b, body + 4, nan); }), SnapshotError::NonFinite);
        expectFail("Inf previous position", editPayload(snap, [&](auto& b) { putF32(b, body + 4 * 13, std::numeric_limits<float>::infinity()); }), SnapshotError::NonFinite);
        expectFail("NaN velocity", editPayload(snap, [&](auto& b) { putF32(b, body + 4 * 26, nan); }), SnapshotError::NonFinite);
        expectFail("NaN cached air", editPayload(snap, [&](auto& b) { putF32(b, body + 4 * 41, nan); }), SnapshotError::NonFinite);
        expectFail("negative inverse mass", editPayload(snap, [&](auto& b) { putF32(b, body + 4 * 36, -1.0f); }), SnapshotError::NegativeMass);
        expectFail("strand count mismatch", editPayload(snap, [&](auto& b) { putU32(b, kHeader, 6); }), SnapshotError::DimensionMismatch);
        expectFail("node count mismatch", editPayload(snap, [&](auto& b) { putU32(b, kHeader + 4, 25); }), SnapshotError::DimensionMismatch);
        expectFail("negative time", editPayload(snap, [&](auto& b) { putF32(b, kHeader + 14, -1.0f); }), SnapshotError::InvalidBoundary);
        {
            BandedStrandSim noDrag(strandCfg());
            std::vector<std::uint8_t> nb;
            noDrag.exportSnapshot(nb);
            const SnapshotError e = noDrag.restoreSnapshot(snap.data(), snap.size());
            std::vector<std::uint8_t> na;
            noDrag.exportSnapshot(na);
            ++rollbackCases;
            t.check("strand: snapshot with cached air rejected by solver without air buffer, state untouched",
                    e == SnapshotError::DimensionMismatch && sameBytes(nb, na), snapshotErrorName(e));
        }

        // Hash coverage
        {
            BandedStrandSim base(strandCfg());
            dressStrand(base);
            base.restoreSnapshot(snap.data(), snap.size());
            const auto hb = base.stateHash();
            int changed = 0, tried = 0;
            const std::size_t perNode = 4 * 4 * 13; // bytes: 13 floats x 4 lanes
            for (int k : {0, 12, 24, 36}) {
                auto m = editPayload(snap, [&](auto& b) { b[body + perNode * 3 + std::size_t(k) * 4] ^= 0x01; });
                BandedStrandSim B(strandCfg());
                dressStrand(B);
                const SnapshotError e = B.restoreSnapshot(m.data(), m.size());
                ++tried;
                if (e == SnapshotError::Ok && B.stateHash() != hb) ++changed;
            }
            {
                auto m = editPayload(snap, [&](auto& b) { b[kHeader + 14] ^= 0x01; });
                BandedStrandSim B(strandCfg());
                dressStrand(B);
                const SnapshotError e = B.restoreSnapshot(m.data(), m.size());
                ++tried;
                if (e == SnapshotError::Ok && B.stateHash() != hb) ++changed;
            }
            t.check("strand: stateHash covers now, old, velocity, invMass and time", changed == tried,
                    std::to_string(changed) + "/" + std::to_string(tried));
        }
    }

    // ================================================================ ShallowWater2D
    {
        ShallowWater2D ref(waterCfg());
        fillWater(ref);
        for (int i = 0; i < K; ++i) ref.step(0.005);
        std::vector<std::uint8_t> snap;
        ref.exportSnapshot(snap);
        waterBytes = snap.size();

        ShallowWater2D fresh(waterCfg());
        fillWater(fresh);
        ShallowWater2D diverged(waterCfg());
        diverged.addDrop(3, 3, 5.0, 0.9);
        for (int i = 0; i < 21; ++i) diverged.step(0.004);
        const SnapshotError e1 = fresh.restoreSnapshot(snap.data(), snap.size());
        const SnapshotError e2 = diverged.restoreSnapshot(snap.data(), snap.size());
        const bool restoredSame = fresh.stateHash() == ref.stateHash() && diverged.stateHash() == ref.stateHash();
        for (int i = 0; i < N; ++i) { ref.step(0.005); fresh.step(0.005); diverged.step(0.005); }
        waterHash = ref.stateHash();
        const auto rr = waterRaw(ref);
        t.check("water: restore succeeds", e1 == SnapshotError::Ok && e2 == SnapshotError::Ok);
        t.check("water: restored state hash equals saved hash", restoredSame);
        t.check("water: resume K+N bit-identical (fresh)", fresh.stateHash() == ref.stateHash() && sameVec(waterRaw(fresh), rr), hex(ref.stateHash()));
        t.check("water: resume K+N bit-identical (diverged)", diverged.stateHash() == ref.stateHash() && sameVec(waterRaw(diverged), rr), hex(diverged.stateHash()));
        t.check("water: time and step count resume", fresh.stepCount() == ref.stepCount() && fresh.time() == ref.time() &&
                ref.stepCount() == std::uint64_t(K + N), std::to_string(ref.stepCount()));

        ShallowWater2D L(waterCfg());
        fillWater(L);
        for (int i = 0; i < 7; ++i) L.step(0.005);
        std::vector<std::uint8_t> before;
        L.exportSnapshot(before);
        const auto h = L.stateHash();
        auto expectFail = [&](const std::string& name, const std::vector<std::uint8_t>& bad, SnapshotError want) {
            const SnapshotError e = L.restoreSnapshot(bad.data(), bad.size());
            std::vector<std::uint8_t> after;
            L.exportSnapshot(after);
            ++rollbackCases;
            t.check("water: reject " + name + ", state untouched",
                    e != SnapshotError::Ok && (want == SnapshotError::Ok || e == want) && L.stateHash() == h && sameBytes(before, after),
                    snapshotErrorName(e));
        };
        for (Corrupt c : {Corrupt::Magic, Corrupt::Version, Corrupt::Checksum, Corrupt::Truncated, Corrupt::Trailing, Corrupt::Schema})
            expectFail(corruptName(c), corruptContainer(snap, c), SnapshotError::Ok);
        const std::size_t n = std::size_t(waterCfg().nx * waterCfg().ny);
        const std::size_t body = kHeader + 24;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const int nx = waterCfg().nx, ny = waterCfg().ny;
        expectFail("NaN height", editPayload(snap, [&](auto& b) { putF64(b, body + 8 * 50, nan); }), SnapshotError::NonFinite);
        expectFail("Inf momentum", editPayload(snap, [&](auto& b) { putF64(b, body + 8 * (n + 5), std::numeric_limits<double>::infinity()); }), SnapshotError::NonFinite);
        expectFail("NaN in previous buffer", editPayload(snap, [&](auto& b) { putF64(b, body + 8 * (4 * n + 9), nan); }), SnapshotError::NonFinite);
        expectFail("negative depth at boundary cell (0,0)", editPayload(snap, [&](auto& b) { putF64(b, body, -0.1); }), SnapshotError::InvalidBoundary);
        expectFail("negative depth at boundary cell corner", editPayload(snap, [&](auto& b) { putF64(b, body + 8 * (n - 1), -0.1); }), SnapshotError::InvalidBoundary);
        expectFail("negative depth at boundary row edge", editPayload(snap, [&](auto& b) { putF64(b, body + 8 * std::size_t((ny - 1) * nx + 4), -0.1); }), SnapshotError::InvalidBoundary);
        expectFail("negative depth in previous boundary cell", editPayload(snap, [&](auto& b) { putF64(b, body + 8 * (3 * n), -0.1); }), SnapshotError::InvalidBoundary);
        expectFail("nx mismatch", editPayload(snap, [&](auto& b) { putU32(b, kHeader, 41); }), SnapshotError::DimensionMismatch);
        expectFail("ny mismatch", editPayload(snap, [&](auto& b) { putU32(b, kHeader + 4, 31); }), SnapshotError::DimensionMismatch);
        expectFail("negative time", editPayload(snap, [&](auto& b) { putF64(b, kHeader + 8, -1.0); }), SnapshotError::InvalidBoundary);
        expectFail("NaN time", editPayload(snap, [&](auto& b) { putF64(b, kHeader + 8, nan); }), SnapshotError::NonFinite);

        // Hash coverage: all six buffers, time and step count.
        {
            int changed = 0, tried = 0;
            for (int a = 0; a < 6; ++a) {
                auto m = editPayload(snap, [&](auto& b) { b[body + 8 * (std::size_t(a) * n + 3)] ^= 0x01; });
                ShallowWater2D B(waterCfg());
                B.restoreSnapshot(m.data(), m.size());
                ShallowWater2D S(waterCfg());
                S.restoreSnapshot(snap.data(), snap.size());
                ++tried;
                if (B.stateHash() != S.stateHash()) ++changed;
            }
            for (std::size_t off : {kHeader + 8, kHeader + 16}) {
                auto m = editPayload(snap, [&](auto& b) { b[off] ^= 0x01; });
                ShallowWater2D B(waterCfg());
                const SnapshotError e = B.restoreSnapshot(m.data(), m.size());
                ShallowWater2D S(waterCfg());
                S.restoreSnapshot(snap.data(), snap.size());
                ++tried;
                if (e == SnapshotError::Ok && B.stateHash() != S.stateHash()) ++changed;
            }
            t.check("water: stateHash covers h, hu, hv, previous buffers, time and step count", changed == tried,
                    std::to_string(changed) + "/" + std::to_string(tried));
        }
    }

    // ================================================================ steady-state allocations
    {
        FallingLeaves L(LeafSpec::maple(), 64);
        fillLeaves(L);
        BandedClothSim C(clothCfg());
        dressCloth(C);
        BandedStrandSim S(strandCfg());
        dressStrand(S);
        ShallowWater2D W(waterCfg());
        fillWater(W);
        for (int i = 0; i < 5; ++i) { L.step(); C.step(dt); S.step(dt); W.step(0.005); }
        std::vector<std::uint8_t> buf;
        buf.reserve(1 << 16);
        L.exportSnapshot(buf); C.exportSnapshot(buf); S.exportSnapshot(buf); W.exportSnapshot(buf);
        std::vector<std::uint8_t> sl, sc, ss, sw;
        L.exportSnapshot(sl); C.exportSnapshot(sc); S.exportSnapshot(ss); W.exportSnapshot(sw);
        auto bad = corruptContainer(sl, Corrupt::Checksum);

        gAllocs.store(0);
        gTrack.store(true);
        bool ok = true;
        for (int i = 0; i < 50; ++i) {
            L.exportSnapshot(buf); ok = ok && L.restoreSnapshot(sl.data(), sl.size()) == SnapshotError::Ok;
            C.exportSnapshot(buf); ok = ok && C.restoreSnapshot(sc.data(), sc.size()) == SnapshotError::Ok;
            S.exportSnapshot(buf); ok = ok && S.restoreSnapshot(ss.data(), ss.size()) == SnapshotError::Ok;
            W.exportSnapshot(buf); ok = ok && W.restoreSnapshot(sw.data(), sw.size()) == SnapshotError::Ok;
            ok = ok && L.restoreSnapshot(bad.data(), bad.size()) == SnapshotError::ChecksumMismatch;
        }
        gTrack.store(false);
        const long long allocs = gAllocs.load();
#if defined(__SANITIZE_ADDRESS__)
        t.check("steady-state allocation count skipped under ASan (allocator interposed)", ok, "allocations=" + std::to_string(allocs));
#else
        t.check("exportSnapshot/restoreSnapshot: 0 heap allocations in steady state", ok && allocs == 0,
                "allocations=" + std::to_string(allocs));
#endif
    }

    std::printf("snapshot bytes: leaves=%zu cloth=%zu strand=%zu water=%zu\n", leafBytes, clothBytes, strandBytes, waterBytes);
    std::printf("resume hashes after K=%d+N=%d: leaves=%s cloth=%s strand=%s water=%s\n", K, N,
                hex(leafHash).c_str(), hex(clothHash).c_str(), hex(strandHash).c_str(), hex(waterHash).c_str());
    std::printf("atomic rollback cases: %d\n", rollbackCases);
    std::printf("%d/%d checks passed\n", t.passedCount(), t.totalCount());
    return t.allPassed() ? 0 : 1;
}
