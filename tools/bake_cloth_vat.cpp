// Offline dense-cloth VAT baker (B3).
// Usage: bake_cloth_vat [outPrefix] [rows] [cols] [frames] [fps]
// Writes <outPrefix>.cvat (MPHCVAT1 binary) and <outPrefix>.json metadata, prints accuracy stats.
#include "mphys_ext/vat/cloth_vat.hpp"

#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    using namespace mphys_ext;
    const std::string prefix = argc > 1 ? argv[1] : "cloth_vat_scarf";
    DenseScarfBakeDesc d;
    if (argc > 2) d.rows = std::atoi(argv[2]);
    if (argc > 3) d.cols = std::atoi(argv[3]);
    if (argc > 4) d.frameCount = std::atoi(argv[4]);
    if (argc > 5) d.fps = std::atof(argv[5]);
    if (d.rows < 2 || d.cols < 2 || d.frameCount < 2 || !(d.fps > 0.0)) {
        std::fprintf(stderr, "invalid arguments\n");
        return 2;
    }
    DenseScarfBakeResult r = bakeDenseScarfVat(d);
    if (!r.clip.valid() || !r.finite) {
        std::fprintf(stderr, "bake failed\n");
        return 1;
    }
    std::string err;
    if (!saveClothVat(r.clip, prefix + ".cvat", &err) || !writeClothVatMetadata(r.clip, prefix + ".json")) {
        std::fprintf(stderr, "export failed: %s\n", err.c_str());
        return 1;
    }
    const auto e = measureClothVatError(r.clip, r.sourceFrames, &r.sourceNormals);
    const auto s = measureClothVatLoopSeam(r.clip);
    std::printf("baked %d verts (%dx%d), %d frames @ %.3g fps\n", r.clip.vertexCount, r.clip.rows, r.clip.cols, r.clip.frameCount, r.clip.fps);
    std::printf("payload %zu bytes (positions %zu, normals %zu), binary file %zu bytes\n", r.clip.payloadBytes(),
                r.clip.posQ.size() * 2, r.clip.normalQ.size(), r.clip.payloadBytes() + 88);
    std::printf("decode max error %.6f mm (%.6f%% of AABB diagonal), bound %.6f mm; normal max angle %.4f deg\n",
                e.maxError * 1000.0, e.maxErrorPctDiag, e.boundEuclidean * 1000.0, e.maxNormalAngleDeg);
    std::printf("loop seam max %.4f mm, mean %.4f mm, max frame step %.4f mm, ratio %.4f\n",
                s.seamMax * 1000.0, s.seamMean * 1000.0, s.typicalStepMax * 1000.0, s.seamToStepRatio);
    std::printf("wrote %s.cvat and %s.json (simulation time %.2f s on this host)\n", prefix.c_str(), prefix.c_str(), r.simSeconds);
    return 0;
}
