// F1 PoC: shared helpers for the dual-resolution 3D fire / smoke solver.
// Ported from lejrimostfa/force-field-vfx-threejs (MIT), src/gas/*.js.
// MIT License
//
// Copyright (c) 2026 lejrimostfa
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#ifndef GAS_COMMON_GLSL
#define GAS_COMMON_GLSL

// All fields are std430 buffers of vec4, index = (z * ny + y) * nx + x.
//   gas (full resolution): r temperature, g soot, b dust, a fuel
//   vel (half resolution): xyz velocity, w expansion
//   prs (half resolution): r pressure, g divergence, b solid flag
//   curl (half resolution): xyz vorticity, w |vorticity|

layout(std140, set = 0, binding = 0) uniform GasConstants {
    ivec4 gasRes;    // xyz full resolution, w jacobi iteration count (even)
    ivec4 velRes;    // xyz half resolution
    vec4 worldMin;   // xyz
    vec4 worldSize;  // xyz
    vec4 timeDt;     // x time, y dt, z warm start (0.96), w beamOn
    vec4 beam0;      // xyz nozzle, w beamSpeed
    vec4 beam1;      // xyz target, w beamR0
    vec4 shield;     // xyz centre, w radius
    vec4 combustion; // x burnRate, y heat, z sootYield, w expansion
    vec4 cooling;    // x cool, y sootFade, z dustFade, w beamR1
    vec4 forces;     // x buoyancy, y weight, z drag, w wind
    vec4 forces2;    // x push, y confine, z subgrid, w viscosity
    vec4 forces3;    // x turbulence, y wrap
} pc;

int gasIndex(ivec3 c) { return (c.z * pc.gasRes.y + c.y) * pc.gasRes.x + c.x; }
int velIndex(ivec3 c) { return (c.z * pc.velRes.y + c.y) * pc.velRes.x + c.x; }
ivec3 clampCell(ivec3 c, ivec3 res) { return clamp(c, ivec3(0), res - 1); }
vec3 cellUvw(ivec3 c, ivec3 res) { return (vec3(c) + 0.5) / vec3(res); }
vec3 uvwToWorld(vec3 uvw) { return uvw * pc.worldSize.xyz + pc.worldMin.xyz; }

float smootherstepRange(float e0, float e1, float x) {
    float t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

bool solidAt(vec3 w) { return length(w - pc.shield.xyz) < pc.shield.w; }

#endif
