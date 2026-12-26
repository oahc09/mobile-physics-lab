#pragma once

// B3: offline dense-cloth 16-bit VAT baking, playback and 3-tier cloth LOD switching.
//
// Quantization follows the existing mobile VAT convention (mphys_ext::VatBaker):
// each axis is normalized into the clip AABB and stored as
//   q = llround(clamp((p - bboxMin) / (bboxMax - bboxMin), 0, 1) * 65535)
// split into hi/lo RGBA8 texels for GPU playback. The compact binary stores the
// same q values as packed little-endian uint16 (6 bytes per vertex per frame).

#include "mphys/cloth3d.hpp"
#include "mphys/math3d.hpp"
#include "mphys/spring_chain.hpp"
#include "mphys_ext/vat/vat_baker.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mphys_ext {

// ---------------------------------------------------------------------------
// Baked clip
// ---------------------------------------------------------------------------
struct ClothVatClip {
    int rows = 0;          // dense grid rows (along the scarf length)
    int cols = 0;          // dense grid cols (across the scarf width)
    int vertexCount = 0;   // rows * cols
    int frameCount = 0;
    double fps = 30.0;
    bool loop = true;      // playback wraps from the last frame back to frame 0
    mphys::Vec3 bboxMin{0, 0, 0};
    mphys::Vec3 bboxMax{0, 0, 0};

    std::vector<uint16_t> posQ;     // [frame][vertex][xyz], 16-bit normalized in the AABB
    std::vector<uint8_t> normalQ;   // [frame][vertex][xyz], (n * 0.5 + 0.5) * 255; empty = none

    bool hasNormals() const { return !normalQ.empty(); }
    bool valid() const;
    // Position payload + normal payload in bytes (excluding the file header).
    size_t payloadBytes() const { return posQ.size() * sizeof(uint16_t) + normalQ.size(); }
};

// Offline baker. Records dense-grid frames, computes one AABB over all frames and quantizes.
class ClothVatBaker {
public:
    void begin(int rows, int cols, double fps = 30.0, bool bakeNormals = true);
    // positions: rows*cols vertices in grid order (r * cols + c).
    // normals: optional; when absent (or bakeNormals with empty input) normals are recomputed from the grid.
    bool addFrame(const std::vector<mphys::Vec3>& positions, const std::vector<mphys::Vec3>& normals = {});
    // Convenience: capture current Cloth3DSim particle positions (count must equal rows*cols).
    bool addClothFrame(const mphys::Cloth3DSim& cloth);
    ClothVatClip bake(bool loop = true) const;
    int frameCount() const { return static_cast<int>(frames_.size()); }

private:
    int rows_ = 0, cols_ = 0;
    double fps_ = 30.0;
    bool bakeNormals_ = true;
    std::vector<std::vector<mphys::Vec3>> frames_;
    std::vector<std::vector<mphys::Vec3>> normals_;
};

// Grid normals (area-weighted average of adjacent triangle normals), grid order rows*cols.
void computeClothGridNormals(int rows, int cols, const mphys::Vec3* positions, mphys::Vec3* normalsOut);

// Binary container "MPHCVAT1": 88-byte little-endian header + uint16 positions + optional uint8 normals.
bool saveClothVat(const ClothVatClip& clip, const std::string& path, std::string* errorMsg = nullptr);
bool loadClothVat(const std::string& path, ClothVatClip& out, std::string* errorMsg = nullptr);
bool serializeClothVat(const ClothVatClip& clip, std::vector<uint8_t>& bytes);
bool deserializeClothVat(const uint8_t* bytes, size_t size, ClothVatClip& out, std::string* errorMsg = nullptr);
// JSON metadata (bbox, counts, fps, encoding) for tooling.
bool writeClothVatMetadata(const ClothVatClip& clip, const std::string& jsonPath);
// Convert to the existing GPU texture layout (pos hi / pos lo / normal RGBA8, width=vertexCount).
VatBakedData clothVatToTextureData(const ClothVatClip& clip);

// ---------------------------------------------------------------------------
// Decode / accuracy
// ---------------------------------------------------------------------------
mphys::Vec3 decodeClothVatPosition(const ClothVatClip& clip, int frame, int vertex);
mphys::Vec3 decodeClothVatNormal(const ClothVatClip& clip, int frame, int vertex);

struct ClothVatErrorStats {
    double maxError = 0.0;        // max Euclidean position error (m)
    double rmsError = 0.0;
    double maxAxisError = 0.0;    // max per-axis error (m)
    double boundAxis = 0.0;       // theoretical per-axis bound: 0.5 / 65535 * max AABB extent
    double boundEuclidean = 0.0;  // theoretical Euclidean bound: 0.5 / 65535 * |AABB diagonal|
    double maxErrorPctDiag = 0.0; // maxError / |AABB diagonal| * 100
    double maxNormalAngleDeg = 0.0;
    size_t samples = 0;
};

// Compares decoded frames against the recorded source frames (same order as added to the baker).
ClothVatErrorStats measureClothVatError(const ClothVatClip& clip,
                                        const std::vector<std::vector<mphys::Vec3>>& sourceFrames,
                                        const std::vector<std::vector<mphys::Vec3>>* sourceNormals = nullptr);

struct ClothVatSeamStats {
    double seamMax = 0.0;       // max vertex distance between last frame and frame 0 (loop wrap)
    double seamMean = 0.0;
    double typicalStepMax = 0.0; // max over consecutive frame pairs of the max vertex motion
    double typicalStepMean = 0.0;// mean over consecutive pairs of the mean vertex motion
    double seamToStepRatio = 0.0;// seamMax / typicalStepMax
};

ClothVatSeamStats measureClothVatLoopSeam(const ClothVatClip& clip);

// ---------------------------------------------------------------------------
// Playback (zero heap allocation after construction / setClip)
// ---------------------------------------------------------------------------
class ClothVatPlayer {
public:
    ClothVatPlayer() = default;
    explicit ClothVatPlayer(ClothVatClip clip) { setClip(std::move(clip)); }

    // Takes ownership of the clip. Allocates.
    void setClip(ClothVatClip clip);
    const ClothVatClip& clip() const { return clip_; }
    bool ready() const { return clip_.valid(); }

    void setLoop(bool loop) { loop_ = loop; }
    bool loop() const { return loop_; }
    // Loop period = frameCount / fps; clamped clip duration = (frameCount - 1) / fps.
    double duration() const;

    // Maps time to frame pair + fraction. Looping wraps, otherwise clamps. Non-finite time -> 0.
    void locate(double timeSec, int& f0, int& f1, float& alpha) const;

    // Writes vertexCount positions (and normals if non-null and available) as float xyz.
    // outCapacity is counted in vertices. Returns false if not ready or capacity too small.
    bool sample(double timeSec, float* outPosXYZ, int outCapacityVertices, float* outNrmXYZ = nullptr) const;
    bool sample(double timeSec, std::vector<mphys::Vec3>& outPos, std::vector<mphys::Vec3>* outNrm = nullptr) const;

    // Grid dimensions of the dense mesh.
    int rows() const { return clip_.rows; }
    int cols() const { return clip_.cols; }

private:
    ClothVatClip clip_;
    bool loop_ = true;
};

// ---------------------------------------------------------------------------
// Offline dense scarf bake scene
// ---------------------------------------------------------------------------
struct DenseScarfBakeDesc {
    int rows = 96;             // 96 x 78 = 7,488 vertices
    int cols = 78;
    float length = 1.6f;       // scarf length (m)
    float width = 0.36f;       // scarf width (m)
    int frameCount = 24;
    double fps = 30.0;
    int warmupFrames = 45;     // simulated before recording (settles into the wind)
    int blendFrames = 8;       // loop cross-fade length (0 = raw recording)
    int substeps = 4;
    int iterations = 3;
    float windSpeed = 7.0f;
    bool bakeNormals = true;
    bool closeLoop = true;     // record blendFrames extra frames and cross-fade the tail into the continuation
};

struct DenseScarfBakeResult {
    ClothVatClip clip;
    std::vector<std::vector<mphys::Vec3>> sourceFrames;  // frames as quantized (after loop closure)
    std::vector<std::vector<mphys::Vec3>> sourceNormals;
    double simSeconds = 0.0;
    double bakeSeconds = 0.0;
    bool finite = true;
};

DenseScarfBakeResult bakeDenseScarfVat(const DenseScarfBakeDesc& desc = {});

// ---------------------------------------------------------------------------
// 3-tier cloth LOD
// ---------------------------------------------------------------------------
// Brief B3 tiers:
//   RealTimeHigh : near view, real-time low/medium density Cloth3DSim (e.g. 24 x 20)
//   BakedVAT     : mid tier, 16-bit VAT playback of the dense offline bake
//   RealTimeLow  : far view, SpringChainSim centerline skinned to the dense grid
enum class ClothLodTier { RealTimeHigh = 0, BakedVAT = 1, RealTimeLow = 2 };
enum class ClothDeviceTier { High = 0, Mid = 1, Low = 2 };

const char* clothLodTierName(ClothLodTier t);
ClothLodTier clothLodForDevice(ClothDeviceTier d);
// Picks the best tier whose estimated cost fits the budget (ms). Costs are caller-supplied estimates.
ClothLodTier clothLodForBudget(float budgetMs, float realTimeHighMs, float bakedVatMs, float realTimeLowMs);

struct ClothLodConfig {
    int denseRows = 96;
    int denseCols = 78;
    float length = 1.6f;
    float width = 0.36f;
    int highRows = 24;        // real-time near mesh
    int highCols = 20;
    int chainNodes = 16;      // far spring chain nodes
    float transitionSeconds = 0.25f;
    float windSpeed = 7.0f;
    mphys::Vec3 anchor{0.0f, 1.6f, 0.0f}; // pinned top edge center
};

class ClothLodSwitcher {
public:
    // Allocates all buffers. vatClip may be empty; BakedVAT then falls back to RealTimeLow.
    ClothLodSwitcher(const ClothLodConfig& cfg, ClothVatClip vatClip);

    ClothLodTier tier() const { return target_; }         // requested tier
    ClothLodTier previousTier() const { return fromTier_; }
    bool inTransition() const { return transT_ < transDur_; }
    float transitionAlpha() const;

    // Starts a short transition toward t. jumpOut (optional) receives the max vertex displacement
    // of the displayed mesh caused by the switch itself (evaluated at the same instant).
    void setTier(ClothLodTier t, double* jumpOut = nullptr);
    void setTierForDevice(ClothDeviceTier d, double* jumpOut = nullptr) { setTier(clothLodForDevice(d), jumpOut); }
    void setTransitionSeconds(float s) { cfg_.transitionSeconds = std::max(0.0f, s); }

    // Advances active simulations, playback clock and transition. No heap allocation.
    void update(float dt);

    // Displayed dense mesh (denseRows * denseCols vertices, grid order), after transition blending.
    const std::vector<mphys::Vec3>& positions() const { return display_; }
    const std::vector<mphys::Vec3>& normals() const { return displayN_; }
    int vertexCount() const { return cfg_.denseRows * cfg_.denseCols; }
    double playbackTime() const { return vatTime_; }
    const ClothLodConfig& config() const { return cfg_; }

private:
    void evaluateTier(ClothLodTier t, std::vector<mphys::Vec3>& out);
    void compose();
    void skinChain();
    void upsampleHigh();

    ClothLodConfig cfg_;
    ClothVatPlayer player_;
    std::unique_ptr<mphys::Cloth3DSim> high_;
    mphys::SpringChainSim chain_;
    int highRows_ = 0, highCols_ = 0;

    ClothLodTier target_ = ClothLodTier::RealTimeHigh;
    ClothLodTier fromTier_ = ClothLodTier::RealTimeHigh;
    bool fromSnapshot_ = false;
    float transT_ = 0.0f, transDur_ = 0.0f;
    double vatTime_ = 0.0;
    double time_ = 0.0;

    std::vector<mphys::Vec3> display_, displayN_, tierOut_, fromOut_, snapshot_;
    std::vector<mphys::Vec3> vatScratch_, targetBuf_;
};

} // namespace mphys_ext
