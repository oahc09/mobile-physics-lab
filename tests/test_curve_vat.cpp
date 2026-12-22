#include "mphys/cosserat.hpp"
#include "mphys/spring_chain.hpp"
#include "mphys/test_framework.hpp"
#include "mphys_ext/vat/curve_vat.hpp"

#include <cmath>
#include <limits>
#include <fstream>
#include <iostream>
#include <sstream>

int main() {
    mphys::TestSuite suite("curve_vat");
    mphys::CosseratConfig cfg;
    cfg.numSegments = 14;
    cfg.segmentLength = 0.11;
    mphys::CosseratRodSim rod(cfg, {0.0, 1.8, 0.0}, {1.0, 0.0, 0.0});

    mphys_ext::CurveVatBaker baker;
    baker.begin(static_cast<int>(rod.positions().size()), 60.0, true);
    std::vector<std::vector<mphys::Vec3>> recorded;
    const int frames = 48;
    for (int f = 0; f < frames; ++f) {
        rod.step(1.0 / 60.0, 4, 8);
        baker.addCosseratFrame(rod);
        recorded.push_back(rod.positions());
    }
    mphys_ext::CurveVatClip clip = baker.bake();

    double maxErr = 0.0;
    double maxTanErr = 0.0;
    for (int f = 0; f < frames; ++f) {
        for (int n = 0; n < clip.nodeCount; ++n) {
            auto s = mphys_ext::sampleCurveVat(clip, f / 60.0, n);
            maxErr = std::max(maxErr, (s.position - recorded[static_cast<size_t>(f)][static_cast<size_t>(n)]).len());
            maxTanErr = std::max(maxTanErr, std::abs(s.tangent.len() - 1.0));
        }
    }
    // mid-frame sample stays finite and tangent unit
    auto mid = mphys_ext::sampleCurveVat(clip, 0.5 / 60.0, 3);
    const bool midOk = std::isfinite(mid.position.x) && std::abs(mid.tangent.len() - 1.0) < 1e-6;

    const std::string prefix = "/tmp/curve_vat_test";
    std::string err;
    const bool exported = mphys_ext::CurveVatBaker::exportFiles(clip, prefix, &err);
    auto pngOk = [](const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        unsigned char h[8] = {};
        f.read(reinterpret_cast<char*>(h), 8);
        const unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
        return f.gcount() == 8 && std::equal(h, h + 8, sig);
    };
    const bool png = pngOk(prefix + "_pos_hi.png") && pngOk(prefix + "_pos_lo.png") && pngOk(prefix + "_tangent.png");
    std::ifstream js(prefix + ".json");
    const bool jsonOk = js.good();
    mphys_ext::CurveVatClip loaded;
    const bool loadedOk = mphys_ext::CurveVatBaker::loadFiles(prefix, loaded, &err);
    double reloadErr = 0.0;
    if (loadedOk) {
        for (int f = 0; f < frames; ++f) {
            for (int n = 0; n < clip.nodeCount; ++n) {
                auto a = mphys_ext::sampleCurveVat(clip, f / 60.0, n);
                auto b = mphys_ext::sampleCurveVat(loaded, f / 60.0, n);
                reloadErr = std::max(reloadErr, (a.position - b.position).len());
            }
        }
    }

    std::ostringstream oss;
    oss << "maxPosErr=" << maxErr << " maxTanLenErr=" << maxTanErr
        << " png=" << png << " json=" << jsonOk << " reload=" << loadedOk
        << " reloadErr=" << reloadErr;
    suite.check("CurveVAT: 16-bit reconstruction error < 1e-3 m, unit tangents, PNG+JSON roundtrip",
                maxErr < 1e-3 && maxTanErr < 1e-5 && midOk && exported && png && jsonOk && loadedOk && reloadErr < 1e-7,
                oss.str());


    // Regression: NaN / Inf sampling time and truncated tangent raw file
    {
        const double nanT = std::numeric_limits<double>::quiet_NaN();
        auto sn = mphys_ext::sampleCurveVat(clip, nanT, 1);
        auto si = mphys_ext::sampleCurveVat(clip, std::numeric_limits<double>::infinity(), 1);
        const bool sampleOk = std::isfinite(sn.position.x) && std::isfinite(si.position.x);
        {
            std::ofstream t(prefix + "_tangent.raw", std::ios::binary);
            t.write("xx", 2);
        }
        mphys_ext::CurveVatClip trunc;
        std::string e2;
        const bool truncLoaded = mphys_ext::CurveVatBaker::loadFiles(prefix, trunc, &e2);
        bool truncOk = truncLoaded;
        if (truncLoaded) {
            for (int n = 0; n < trunc.nodeCount; ++n) {
                auto q = mphys_ext::sampleCurveVat(trunc, 0.0, n);
                truncOk = truncOk && std::isfinite(q.tangent.x);
            }
        }
        std::ostringstream os2;
        os2 << "nanSampleFinite=" << sampleOk << " truncatedTangentLoaded=" << truncLoaded
            << " hasTangents=" << trunc.hasTangents << " safe=" << truncOk;
        suite.check("CurveVAT regression: NaN/Inf time samples finite, truncated tangent raw does not read out of bounds",
                    sampleOk && truncOk, os2.str());
    }

    std::cout << "curve_vat: " << suite.passedCount() << " / " << suite.totalCount() << " PASSED\n";
    return suite.passedCount() == suite.totalCount() ? 0 : 1;
}
