#include "mphys/cloth3d.hpp"
#include "mphys_ext/gym/physics_gym.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {
int gPass = 0, gTotal = 0;
void check(const char* name, bool ok, const std::string& detail = "") {
    ++gTotal;
    if (ok) ++gPass;
    std::printf("  [%s] %s", ok ? "PASS" : "FAIL", name);
    if (!detail.empty()) std::printf(" | %s", detail.c_str());
    std::printf("\n");
}
std::string f(double v) { char b[64]; std::snprintf(b, sizeof(b), "%.5g", v); return b; }

mphys::Cloth3DConfig freeCloth(int rows, int cols, float spacing) {
    mphys::Cloth3DConfig cfg;
    cfg.rows = rows; cfg.cols = cols; cfg.spacing = spacing;
    cfg.pinTopRow = false; cfg.enableLRA = false; cfg.enableCapsule = false;
    cfg.substeps = 8; cfg.iterations = 4;
    return cfg;
}
} // namespace

int main() {
    using namespace mphys;
    std::printf("== test_cloth_scarf (Cloth3DSim B2 upgrade) ==\n");

    // 1. Runtime pins: add, move, release.
    {
        Cloth3DConfig cfg = freeCloth(12, 12, 0.08f);
        cfg.gravityY = -9.81f;
        Cloth3DSim c(cfg, Capsule3Df{});
        // Lay flat and pin two corners.
        for (int r = 0; r < 12; ++r) for (int k = 0; k < 12; ++k)
            c.setVertexPosition(r * 12 + k, k * 0.08f, 1.5f, r * 0.08f);
        c.pinVertex(0);
        c.pinVertex(11);
        bool pinned = c.isPinned(0) && c.isPinned(11) && c.pinCount() == 2;
        for (int i = 0; i < 60; ++i) c.step(1.f / 60);
        const auto& p = c.particles();
        bool held = std::fabs(p.py[0] - 1.5f) < 1e-5f && std::fabs(p.py[11] - 1.5f) < 1e-5f;
        bool sagged = p.py[6 * 12 + 6] < 1.4f;

        // Move pins apart and upward; stretch must stay bounded.
        double maxStretch = 0.0;
        for (int i = 0; i < 90; ++i) {
            const float u = static_cast<float>(i + 1) / 90.0f;
            // Translate both pins together (plus a gentle lift) so the pin separation stays constant.
            c.movePin(0, 0.35f * u, 1.5f + 0.25f * u, 0.1f * u);
            c.movePin(11, 11 * 0.08f + 0.35f * u, 1.5f + 0.25f * u, 0.1f * u);
            c.step(1.f / 60);
            maxStretch = std::max(maxStretch, c.maxEdgeStretch());
        }
        const bool moved = std::fabs(c.particles().px[0] - 0.35f) < 1e-4f && std::fabs(c.particles().py[11] - 1.75f) < 1e-4f;
        check("pins: runtime pins hold vertices", pinned && held && sagged,
              "held=" + std::to_string(held) + " sagged=" + std::to_string(sagged));
        check("pins: moving pins keeps stretch controlled", moved && maxStretch < 0.15,
              "maxStretch=" + f(maxStretch * 100.0) + "% moved=" + std::to_string(moved));

        // Release: vertices become dynamic and fall.
        const float yBefore = c.particles().py[0];
        const bool rel = c.releasePin(0) && c.releasePin(11);
        for (int i = 0; i < 30; ++i) c.step(1.f / 60);
        const bool fell = c.particles().py[0] < yBefore - 0.2f && !c.isPinned(0);
        check("pins: released pins become dynamic and fall", rel && fell,
              "yBefore=" + f(yBefore) + " yAfter=" + f(c.particles().py[0]));
        check("pins: moving a released pin fails", !c.movePin(0, 0, 0, 0));
    }

    // 2. Legacy top-row pins still counted and unchanged path is default.
    {
        Cloth3DConfig cfg;
        Cloth3DSim c(cfg, Capsule3Df{-0.55f, 0.78f, 0.08f, 0.55f, 1.05f, 0.28f, 0.22f});
        check("pins: legacy pinTopRow reports 16 pins", c.pinCount() == 16 && c.isPinned(3),
              "pinCount=" + std::to_string(c.pinCount()));
    }

    // 3. Colliders: sphere, capsule, plane, box; moving collider penetration bounded.
    {
        auto dropOn = [&](ClothCollider3D col, bool move, float vx) {
            Cloth3DConfig cfg = freeCloth(10, 10, 0.06f);
            Cloth3DSim c(cfg, Capsule3Df{});
            for (int r = 0; r < 10; ++r) for (int k = 0; k < 10; ++k)
                c.setVertexPosition(r * 10 + k, (k - 4.5f) * 0.06f, 1.2f, (r - 4.5f) * 0.06f);
            const int id = c.addCollider(col);
            double minClear = 1e9;
            for (int i = 0; i < 180; ++i) {
                if (move) {
                    ClothCollider3D pose = col;
                    const float t = static_cast<float>(i + 1) / 60.0f;
                    const float dx = vx * t;
                    pose.ax += dx; pose.bx += (col.type == ClothColliderType::Capsule) ? dx : 0.0f;
                    if (col.type == ClothColliderType::Box || col.type == ClothColliderType::Sphere || col.type == ClothColliderType::Plane)
                        pose.bx = col.bx;
                    c.updateCollider(id, pose);
                }
                c.step(1.f / 60);
                minClear = std::min(minClear, c.minColliderClearance());
            }
            return minClear;
        };
        ClothCollider3D sphere; sphere.type = ClothColliderType::Sphere; sphere.ay = 0.4f; sphere.radius = 0.25f; sphere.friction = 0.5f;
        ClothCollider3D caps; caps.type = ClothColliderType::Capsule; caps.ax = -0.5f; caps.ay = 0.5f; caps.az = 0; caps.bx = 0.5f; caps.by = 0.5f; caps.bz = 0; caps.radius = 0.12f;
        ClothCollider3D plane; plane.type = ClothColliderType::Plane; plane.ay = 0.3f; plane.bx = 0; plane.by = 1; plane.bz = 0;
        ClothCollider3D box; box.type = ClothColliderType::Box; box.ay = 0.3f; box.bx = 0.4f; box.by = 0.15f; box.bz = 0.4f;

        const double cs = dropOn(sphere, false, 0);
        const double cc = dropOn(caps, false, 0);
        const double cp = dropOn(plane, false, 0);
        const double cb = dropOn(box, false, 0);
        check("colliders: sphere/capsule/plane/box stop falling cloth without penetration",
              cs > -0.005 && cc > -0.005 && cp > -0.005 && cb > -0.005,
              "sphere=" + f(cs) + " capsule=" + f(cc) + " plane=" + f(cp) + " box=" + f(cb));

        const double ms = dropOn(sphere, true, 0.6f);
        const double mb = dropOn(box, true, 0.6f);
        check("colliders: moving colliders keep penetration within tolerance",
              ms > -0.01 && mb > -0.01, "movingSphere=" + f(ms) + " movingBox=" + f(mb));
    }

    // 4. Collider velocity drags cloth through friction.
    {
        auto slide = [&](float mu) {
            Cloth3DConfig cfg = freeCloth(8, 8, 0.05f);
            cfg.windX = 0.0f; cfg.windZ = 0.0f; // isolate collider friction from the legacy constant wind
            Cloth3DSim c(cfg, Capsule3Df{});
            for (int r = 0; r < 8; ++r) for (int k = 0; k < 8; ++k)
                c.setVertexPosition(r * 8 + k, (k - 3.5f) * 0.05f, 0.0f, (r - 3.5f) * 0.05f);
            ClothCollider3D plane; plane.type = ClothColliderType::Plane; plane.ay = -0.001f; plane.bx = 0; plane.by = 1; plane.bz = 0; plane.friction = mu;
            const int id = c.addCollider(plane);
            for (int i = 0; i < 120; ++i) {
                ClothCollider3D pose = plane;
                // Plane translates along +x at 1 m/s; the plane point moves, friction should drag cloth.
                pose.ax = 1.0f * static_cast<float>(i + 1) / 60.0f;
                c.updateCollider(id, pose);
                c.step(1.f / 60);
            }
            double vx = 0; const auto& p = c.particles();
            for (int i = 0; i < p.count; ++i) vx += p.vx[i];
            return vx / p.count;
        };
        const double v0 = slide(0.0f);
        const double v1 = slide(1.0f);
        check("colliders: moving surface drags cloth via friction", v1 > v0 + 0.2 && v1 > 0.3,
              "vx(mu=0)=" + f(v0) + " vx(mu=1)=" + f(v1));
    }

    // 5. Spatiotemporal wind: depends on position and time, pushes along normal.
    {
        Cloth3DConfig cfg = freeCloth(8, 8, 0.1f);
        cfg.gravityY = 0.0f;
        Cloth3DSim c(cfg, Capsule3Df{});
        for (int r = 0; r < 8; ++r) for (int k = 0; k < 8; ++k)
            c.setVertexPosition(r * 8 + k, (k - 3.5f) * 0.1f, 0.0f, (r - 3.5f) * 0.1f);
        int calls = 0;
        c.setWindField([&](float x, float, float, float t, float& wx, float& wy, float& wz) {
            ++calls;
            wx = 0; wy = 3.0f + 0.5f * std::sin(t) + 0.2f * x; wz = 0;
        });
        for (int i = 0; i < 60; ++i) c.step(1.f / 60);
        const auto& p = c.particles();
        double y = 0; for (int i = 0; i < p.count; ++i) y += p.py[i];
        y /= p.count;
        check("wind: spatiotemporal field lifts horizontal cloth", c.hasWindField() && calls > 0 && y > 0.2 && std::fabs(c.time() - 1.0f) < 1e-4f,
              "meanY=" + f(y) + " time=" + f(c.time()));
        c.clearWindField();
        check("wind: clearWindField restores legacy mode flag", !c.hasWindField());
    }

    // 6. cloth_scarf gym scene and control.
    {
        auto metric = [](const mphys_gym::Json& rep, const char* name) -> double {
            const auto* m = rep.find("metrics");
            const auto* v = m ? m->find(name) : nullptr;
            if (!v) return NAN;
            if (v->isBool()) return v->asBool() ? 1.0 : 0.0;
            return v->asNumber();
        };
        auto snag = mphys_gym::evaluateText("{\"scene\":\"cloth_scarf\"}");
        auto ctrl = mphys_gym::evaluateText("{\"scene\":\"cloth_scarf\",\"params\":{\"horns\":0}}");
        const bool snagOk = snag.exitCode == 0 && metric(snag.report, "snagged") == 1.0 && metric(snag.report, "crossed_bar_above") == 1.0;
        const bool ctrlOk = ctrl.exitCode == 0 && metric(ctrl.report, "snagged") == 0.0 && metric(ctrl.report, "escaped") == 1.0;
        check("cloth_scarf: scarf crosses the bar and snags on the horns", snagOk,
              "minClear=" + f(metric(snag.report, "min_clearance_m")) + " stretch%=" + f(metric(snag.report, "max_stretch_pct")) +
              " finalY=" + f(metric(snag.report, "final_com_y")) + " speed=" + f(metric(snag.report, "final_mean_speed")));
        check("cloth_scarf: control without horns does not snag", ctrlOk,
              "finalY=" + f(metric(ctrl.report, "final_com_y")) + " finalX=" + f(metric(ctrl.report, "final_com_x")));
        check("cloth_scarf: penetration within tolerance", metric(snag.report, "min_clearance_m") > -0.01,
              "minClear=" + f(metric(snag.report, "min_clearance_m")));
    }

    std::printf("== %d / %d passed ==\n", gPass, gTotal);
    return gPass == gTotal ? 0 : 1;
}
