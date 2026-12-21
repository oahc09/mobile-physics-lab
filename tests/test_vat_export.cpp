#include "mphys/cloth3d.hpp"
#include "mphys/softbody.hpp"
#include "mphys/test_framework.hpp"
#include "mphys_ext/vat/vat_baker.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

int main() {
    mphys::TestSuite suite("vat_export");
    std::cout << "\n[Suite VAT] Mobile Vertex Animation Texture (VAT) Baking & Decoding\n";

    // 1. Bake 20 frames of real Cloth3DSim (16x16 = 256 vertices)
    {
        mphys::Cloth3DConfig cfg;
        cfg.rows = 16; cfg.cols = 16;
        cfg.windX = 2.4f; cfg.windZ = 1.6f;
        mphys::Capsule3Df cap; cap.ax = 0.75f; cap.ay = -0.7f; cap.az = 0.25f; cap.bx = 0.75f; cap.by = -0.2f; cap.bz = 0.25f; cap.radius = 0.22f;
        mphys::Cloth3DSim cloth(cfg, cap);

        const int nVerts = cfg.rows * cfg.cols;
        mphys_ext::VatBaker baker;
        baker.begin(nVerts, 60.0);

        std::vector<std::vector<mphys::Vec3>> truthFrames;
        for (int f = 0; f < 20; ++f) {
            cloth.step(1.0f / 60.0f);
            const auto& p = cloth.particles();
            std::vector<mphys::Vec3> pos(static_cast<size_t>(nVerts));
            for (int i = 0; i < nVerts; ++i) {
                pos[static_cast<size_t>(i)] = mphys::Vec3{static_cast<double>(p.px[static_cast<size_t>(i)]),
                                                          static_cast<double>(p.py[static_cast<size_t>(i)]),
                                                          static_cast<double>(p.pz[static_cast<size_t>(i)])};
            }
            baker.addFrame(pos);
            truthFrames.push_back(std::move(pos));
        }

        auto baked = baker.bake();
        const double bboxDiag = (baked.bboxMax - baked.bboxMin).len();
        double maxErr16 = 0.0, maxErr8 = 0.0;
        for (int f = 0; f < 20; ++f) {
            for (int v = 0; v < nVerts; ++v) {
                const mphys::Vec3 gt = truthFrames[static_cast<size_t>(f)][static_cast<size_t>(v)];
                maxErr16 = std::max(maxErr16, (mphys_ext::VatBaker::decodeVatPosition(baked, v, f, true) - gt).len());
                maxErr8  = std::max(maxErr8,  (mphys_ext::VatBaker::decodeVatPosition(baked, v, f, false) - gt).len());
            }
        }
        const double relErr16 = maxErr16 / std::max(1e-6, bboxDiag);
        const double relErr8  = maxErr8 / std::max(1e-6, bboxDiag);

        suite.check("Cloth3D 20-frame VAT decode error < 0.5% bbox (both 16-bit HiLo & 8-bit)",
                    baked.valid() && relErr16 < 0.005 && relErr8 < 0.005,
                    "err16=" + mphys::fmtDouble(relErr16 * 100.0, 5) +
                    "%, err8=" + mphys::fmtDouble(relErr8 * 100.0, 3) + "%");

        // Export to /tmp and verify non-empty files, then clean up
        const std::string prefix = "/tmp/mphys_vat_test_cloth";
        std::string err;
        bool exported = mphys_ext::VatBaker::exportFiles(baked, prefix, &err);
        namespace fs = std::filesystem;
        bool filesOk = exported &&
                       fs::file_size(prefix + "_pos_hi.bmp") > 54 &&
                       fs::file_size(prefix + "_pos_lo.bmp") > 54 &&
                       fs::file_size(prefix + "_nrm.bmp") > 54 &&
                       fs::file_size(prefix + ".json") > 80;
        suite.check("VAT exporter writes valid non-empty BMP textures and JSON metadata",
                    filesOk, "jsonBytes=" + std::to_string(filesOk ? fs::file_size(prefix + ".json") : 0));

        std::error_code ec;
        fs::remove(prefix + "_pos_hi.bmp", ec);
        fs::remove(prefix + "_pos_lo.bmp", ec);
        fs::remove(prefix + "_nrm.bmp", ec);
        fs::remove(prefix + ".json", ec);
    }

    // 2. Bake 20 frames of real VBDTetSoftBody (27 vertices)
    {
        mphys::TetMesh3D cage = mphys::makeTetCubeMesh(2, 2, 2, 0.8, {0.0, 1.0, 0.0}, 2.0);
        mphys::VBDTetSoftBody soft(cage, 600.0, 8000.0, 0.0);
        const int nVerts = static_cast<int>(cage.restPos.size());
        mphys_ext::VatBaker baker;
        baker.begin(nVerts, 60.0);

        std::vector<std::vector<mphys::Vec3>> truthFrames;
        for (int f = 0; f < 20; ++f) {
            soft.step(1.0 / 60.0, 4, 6, -9.81);
            baker.addFrame(soft.positions());
            truthFrames.push_back(soft.positions());
        }
        auto baked = baker.bake();
        const double bboxDiag = (baked.bboxMax - baked.bboxMin).len();
        double maxErr16 = 0.0;
        for (int f = 0; f < 20; ++f) {
            for (int v = 0; v < nVerts; ++v) {
                const mphys::Vec3 gt = truthFrames[static_cast<size_t>(f)][static_cast<size_t>(v)];
                maxErr16 = std::max(maxErr16, (mphys_ext::VatBaker::decodeVatPosition(baked, v, f, true) - gt).len());
            }
        }
        const double relErr16 = maxErr16 / std::max(1e-6, bboxDiag);
        suite.check("VBDTetSoftBody 20-frame VAT decode error < 0.5% bbox",
                    baked.valid() && relErr16 < 0.005,
                    "err16=" + mphys::fmtDouble(relErr16 * 100.0, 5) + "%");
    }

    std::cout << "Summary: " << suite.passedCount() << " / " << suite.totalCount() << " passed\n";
    return suite.allPassed() ? 0 : 1;
}
