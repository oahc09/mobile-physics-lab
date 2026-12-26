#pragma once

// mphys/metaball2d - lightweight 2D metaball (liquid fusion) field for mobile themes.
//
// Evaluates a scalar field on a fixed grid from a list of blobs (x, y, radius, weight),
// then derives an anti-aliased alpha mask, an analytic surface normal map and a
// refraction offset map that an Android AGSL RuntimeShader (API 33+) or a GLES 3.0
// fragment shader can use to distort a background wallpaper.
//
// Zero third-party dependencies. After configure()/reserve() no heap allocation
// happens in setBlobs()/update().

#include <cstdint>
#include <vector>

namespace mphys {

// One metaball. radius is the compact-support radius: the blob contributes
// nothing at distance >= radius * supportScale. weight scales the peak value
// at the blob centre (1.0 = unit blob).
struct MetaballBlob2D {
    double x = 0.0;
    double y = 0.0;
    double radius = 0.1;
    double weight = 1.0;
};

enum class MetaballFusionMode : uint8_t {
    Additive = 0,   // f = sum_i w_i * k_i                       (classic metaballs)
    SmoothUnion = 1 // polynomial smooth-max of w_i * k_i        (bounded by max peak + k/4)
};

enum class MetaballOffsetSpace : uint8_t {
    UV = 0,    // fractions of the domain width / height
    Pixels = 1 // field texels
};

struct Metaball2DConfig {
    int gridWidth = 64;            // columns
    int gridHeight = 128;          // rows
    // World-space rectangle covered by the grid (cell centres are sampled).
    double originX = 0.0;
    double originY = 0.0;
    double worldWidth = 1.0;
    double worldHeight = 2.0;
    // Row 0 of every output buffer is the TOP row (largest world y), matching
    // Android Bitmap / GL texture upload conventions with flipY on sampling.
    bool topRowFirst = true;

    MetaballFusionMode fusion = MetaballFusionMode::Additive;
    double smoothUnionK = 0.25;    // smooth-max blend width (SmoothUnion only)
    double supportScale = 1.6;     // support radius / blob radius

    double isoThreshold = 0.5;     // iso value of the droplet boundary
    double edgeSoftness = 0.08;    // alpha smoothstep half-width around iso (field units)
    double domeWidth = 0.35;       // field range above iso over which the glass dome rises to full height

    double normalStrength = 1.0;   // scales dome slope before building the normal
    double refractionStrength = 0.035; // max inward UV offset (fraction of domain width)
    MetaballOffsetSpace offsetSpace = MetaballOffsetSpace::UV;
    double maxEncodedOffset = 0.1; // RG8 encoding range: byte 128 = 0, 0/255 = -/+ this value (same units as offsetSpace)
};

struct Metaball2DStats {
    int inputBlobs = 0;
    int activeBlobs = 0;     // finite blobs with radius > 0 and weight > 0
    int rejectedBlobs = 0;   // NaN/Inf/non-positive radius/non-positive weight
    long long cellsUpdated = 0; // cell visits (sum of local bounding boxes)
    double maxField = 0.0;
    double maxOffset = 0.0;  // max |offset| length
    int coveredCells = 0;    // cells with alpha > 0.5
};

class MetaballField2D {
public:
    MetaballField2D() { configure(Metaball2DConfig{}); }
    explicit MetaballField2D(const Metaball2DConfig& cfg) { configure(cfg); }

    // (Re)allocates grids. Invalid sizes are clamped to [1, 4096]; non-finite or
    // non-positive world extents fall back to 1. Returns false if anything was sanitized.
    bool configure(const Metaball2DConfig& cfg);
    const Metaball2DConfig& config() const { return cfg_; }

    // Pre-size the internal blob list (allocation allowed here only).
    void reserve(int maxBlobs);

    // Copies and sanitizes blobs. Returns number of active blobs. Allocates only
    // if count exceeds the reserved capacity.
    int setBlobs(const MetaballBlob2D* blobs, int count);
    int blobCount() const { return static_cast<int>(blobs_.size()); }

    // Rebuilds field, alpha, normals and refraction offsets from the stored blobs.
    // Zero heap allocations.
    void update();
    // Convenience: setBlobs + update.
    void update(const MetaballBlob2D* blobs, int count) { setBlobs(blobs, count); update(); }

    int width() const { return cfg_.gridWidth; }
    int height() const { return cfg_.gridHeight; }
    size_t cellCount() const { return field_.size(); }

    // Outputs, row-major, gridWidth * gridHeight entries. Index = row * gridWidth + col.
    const std::vector<float>& field() const { return field_; }
    const std::vector<float>& alpha() const { return alpha_; }
    const std::vector<float>& normalX() const { return nx_; }
    const std::vector<float>& normalY() const { return ny_; }
    const std::vector<float>& normalZ() const { return nz_; }
    const std::vector<float>& offsetX() const { return ox_; }
    const std::vector<float>& offsetY() const { return oy_; }
    // Analytic gradient of the scalar field (world units), for verification.
    const std::vector<float>& gradientX() const { return gx_; }
    const std::vector<float>& gradientY() const { return gy_; }

    // Packed outputs into caller-owned buffers (size must be >= cellCount * channels).
    // Return false if dst is null or too small.
    bool packAlphaR8(uint8_t* dst, size_t dstSize) const;
    // RGB = n * 0.5 + 0.5, A = alpha.
    bool packNormalRGBA8(uint8_t* dst, size_t dstSize) const;
    // RG = offset encoded as o / maxEncodedOffset * 0.5 + 0.5.
    bool packOffsetRG8(uint8_t* dst, size_t dstSize) const;
    // RG = encoded offset, B = 0, A = alpha (single texture for the shader).
    bool packOffsetAlphaRGBA8(uint8_t* dst, size_t dstSize) const;

    // World position of the centre of cell (col, row).
    void cellCenter(int col, int row, double& x, double& y) const;

    // Point evaluation of the scalar field (same kernel / fusion as the grid).
    double evaluateField(double x, double y) const;
    // Point evaluation of field and analytic gradient.
    double evaluateFieldGradient(double x, double y, double& dfdx, double& dfdy) const;

    const Metaball2DStats& stats() const { return stats_; }

private:
    Metaball2DConfig cfg_;
    std::vector<MetaballBlob2D> blobs_;
    std::vector<float> field_, gx_, gy_, alpha_, nx_, ny_, nz_, ox_, oy_;
    Metaball2DStats stats_;
};

// Kernel helpers (exposed for tests). q = distance / supportRadius.
// k(q) = (1 - q^2)^3 for q < 1, 0 otherwise (C2 at the support boundary).
double metaballKernel(double q);
// dk/dq
double metaballKernelDeriv(double q);

} // namespace mphys

// ---------------------------------------------------------------------------
// Minimal C ABI (no STL across the boundary, exceptions caught internally).
// ---------------------------------------------------------------------------
extern "C" {

typedef struct MphysMetaball2D MphysMetaball2D;

// Returns NULL on allocation failure. grid_w/grid_h <= 0 use defaults (64x128).
MphysMetaball2D* mphys_metaball2d_create(int grid_w, int grid_h,
                                        double origin_x, double origin_y,
                                        double world_w, double world_h);
void mphys_metaball2d_destroy(MphysMetaball2D* m);
// fusion_mode: 0 additive, 1 smooth union. Returns 0 on success, -1 on bad handle.
int mphys_metaball2d_set_params(MphysMetaball2D* m, double iso, double edge_softness,
                                double support_scale, double refraction_strength,
                                int fusion_mode, double smooth_union_k);
void mphys_metaball2d_reserve(MphysMetaball2D* m, int max_blobs);
// blobs_xyrw: count * 4 doubles (x, y, radius, weight). Returns active blob count or -1.
int mphys_metaball2d_set_blobs(MphysMetaball2D* m, const double* blobs_xyrw, int count);
int mphys_metaball2d_update(MphysMetaball2D* m);
int mphys_metaball2d_width(const MphysMetaball2D* m);
int mphys_metaball2d_height(const MphysMetaball2D* m);
// dst_size in bytes. Return 0 on success, -1 on error.
int mphys_metaball2d_pack_alpha_r8(const MphysMetaball2D* m, uint8_t* dst, int dst_size);
int mphys_metaball2d_pack_normal_rgba8(const MphysMetaball2D* m, uint8_t* dst, int dst_size);
int mphys_metaball2d_pack_offset_rgba8(const MphysMetaball2D* m, uint8_t* dst, int dst_size);
// Direct float views (valid until destroy / reconfigure). NULL on bad handle.
const float* mphys_metaball2d_field(const MphysMetaball2D* m);
const float* mphys_metaball2d_alpha(const MphysMetaball2D* m);

} // extern "C"
