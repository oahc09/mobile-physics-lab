# metaball2d (C1): 2D liquid fusion field, normals and refraction offsets

Core module: `include/mphys/metaball2d.hpp`, `src/metaball2d.cpp` (part of zero-dependency `libmphys.a`).

## What it computes

1. Scalar field on a fixed grid (default 64x128, also tested at 96x192) from blobs `(x, y, radius, weight)`.
   Kernel: `k(q) = (1 - q^2)^3` for `q < 1`, else 0, with `q = distance / (radius * supportScale)`.
   It has compact support and is C2 at the boundary, so each blob only updates the cells inside its own bounding box.
2. Fusion modes:
   - `Additive`: `f = sum w_i k_i` (classic metaballs).
   - `SmoothUnion`: polynomial smooth-max of the contributions (bounded, blend width `smoothUnionK`).
     Sequential smooth-max is slightly order dependent.
3. Outputs (row 0 = top of the screen by default, `topRowFirst`):
   - `field()`: scalar field.
   - `alpha()`: `smoothstep(iso - edgeSoftness, iso + edgeSoftness, f)`, an anti-aliased mask.
   - `normalX/Y/Z()`: normal of a dome whose height is a smoothstep of the field, built from the analytic gradient. Unit length.
   - `offsetX/Y()`: refraction offset. Direction is inward (+grad), magnitude follows the dome slope, exactly 0 where alpha is 0, bounded by `refractionStrength`. UV or pixel units.
   - Packed: `packAlphaR8`, `packNormalRGBA8`, `packOffsetRG8`, `packOffsetAlphaRGBA8`.

Gradients are analytic (`dk/dq = -6 q (1 - q^2)^2`, chain rule through the smooth-max), not finite differences.

## Connecting ThemeRigid2D

No coupling: copy circle bodies into blobs.

```cpp
ThemeBodyTransform t;
for (int i = 0; i < world.dynamicBodyCount(); ++i)
    if (world.getBodyTransform(i, t) && t.shape == ShapeType2D::Circle)
        blobs.push_back({t.x, t.y, t.radius, 1.0});
field.update(blobs.data(), (int)blobs.size());
```

Set the field domain to the theme world size (`world.width()`, `world.height()`).

## Shaders

- `extensions/android_bridge/shaders/metaball_refract.agsl`: Android 13 (API 33) and newer only, `RuntimeShader`.
- `extensions/android_bridge/shaders/metaball_refract.frag`: OpenGL ES 3.0, for older devices.

Upload `packOffsetAlphaRGBA8` as the liquid texture and `packNormalRGBA8` as the normal texture.
The shaders were written to the AGSL / GLSL ES 3.0 specs but not compiled on a device or with a shader compiler in this environment.

## C ABI

`mphys_metaball2d_create / destroy / set_params / reserve / set_blobs / update / pack_* / field / alpha`, declared in `metaball2d.hpp` and compiled into `libmphys.a`.

## Robustness

NaN/Inf blobs, radius <= 0 and weight <= 0 are dropped. Empty lists give a zero mask. Degenerate grid sizes and world extents are sanitized in `configure()`.
After `configure()` + `reserve()`, `setBlobs`, `update` and the pack functions do not allocate.

## Performance

See `tests/test_metaball2d.cpp` benchmark output. Numbers are PC Linux x86_64, not phone measurements.
The report target (32-64 balls < 1.2 ms on arm64 NEON) is unverified on a real phone.
