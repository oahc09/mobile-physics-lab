#version 300 es
// metaball_refract.frag - OpenGL ES 3.0 fragment shader for metaball2d liquid refraction.
// Works on devices older than Android 13 (unlike AGSL RuntimeShader, which needs API 33+).
//
// uLiquid : RGBA8 from MetaballField2D::packOffsetAlphaRGBA8 (RG = encoded offset, A = mask)
// uNormal : RGBA8 from MetaballField2D::packNormalRGBA8 (RGB = n * 0.5 + 0.5, A = mask)
// uBackground : wallpaper texture
// Upload the maps with row 0 at the top; if your UV convention has v = 0 at the bottom,
// flip v when sampling the maps (uFlipMapsY = 1).

precision highp float;

in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uBackground;
uniform sampler2D uLiquid;
uniform sampler2D uNormal;
uniform vec2 uMaxOffsetUV;   // encoding range in UV
uniform float uGlassTint;    // 0..1
uniform float uRimLight;     // 0..1
uniform float uFlipMapsY;    // 0 or 1

vec2 mapUV(vec2 uv) {
    return vec2(uv.x, mix(uv.y, 1.0 - uv.y, uFlipMapsY));
}

void main() {
    vec2 uv = vUV;
    vec4 m = texture(uLiquid, mapUV(uv));
    float mask = m.a;

    vec2 offUV = (m.rg - 0.5) * 2.0 * uMaxOffsetUV;
    // offset Y is stored in image space (+down); flip if v grows upward
    offUV.y *= mix(1.0, -1.0, uFlipMapsY);

    vec4 bg = texture(uBackground, uv);
    vec4 refr = texture(uBackground, uv + offUV);

    vec4 n = texture(uNormal, mapUV(uv));
    vec3 nrm = normalize(n.rgb * 2.0 - 1.0);
    vec3 L = normalize(vec3(-0.45, -0.55, 0.70));
    float diff = clamp(dot(nrm, L), 0.0, 1.0);
    float rim = clamp(length(nrm.xy) * 1.4, 0.0, 1.0);
    float spec = pow(clamp(dot(nrm.xy, normalize(vec2(-0.6, -0.7))), 0.0, 1.0), 3.0) * rim;

    vec3 glass = refr.rgb * (1.0 - 0.08 * uGlassTint) + vec3(0.10, 0.12, 0.14) * uGlassTint;
    glass += uRimLight * 0.6 * spec + uRimLight * 0.08 * diff * rim;

    fragColor = vec4(mix(bg.rgb, glass, mask), 1.0);
}
