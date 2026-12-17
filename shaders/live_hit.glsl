// What all hit shaders of living trees share.
#include "rt.glsl"
#include "live.glsl"
Points points;
#define TG_POINT(i) points.v[i].at
#define TG_LIGHT(s, t) 1.0
#include "leaves.glsl"

layout(set = 0, binding = 3) uniform GlobalsUBO { Globals g; };
// colour (its alpha: how open the bark lies) and normal of bark, colour and normal of leaves: a layer for every kind
layout(set = 0, binding = 42) uniform sampler2DArray livePictures[4];
layout(set = 0, binding = 43, scalar) readonly buffer LiveTrees { LiveTree live[]; };
const uint BARK = 0u, BARK_NORMAL = 1u, LEAF = 2u, LEAF_NORMAL = 3u;

// Metres that a pixel covers at the hit.
float footprintAt(float t) { return g.camFwd.w > 0.0 ? t * g.camFwd.w : -g.camFwd.w; }

// A leaf as this renderer shades all of them (tri.rchit): its picture at the brightness of foliage, the tint of its tree,
// a small shift of its own, paler below. `id`: which leaf it is. Petals keep their colour.
vec3 leafAlbedo(vec3 picture, vec3 gain, uint seed, uint id, bool petal, bool under) {
    uint lr = pcg(id * 7919u + seed * 104729u + 17u);
    float h1 = float(lr & 0xFFFFu) / 65535.0, h2 = float(lr >> 16) / 65535.0;
    vec3 hue = mix(vec3(1.06, 1.0, 0.88), vec3(0.94, 1.0, 1.08), h1) * mix(0.88, 1.12, h2);
    vec3 albedo = picture * gain * hue;
    if (!petal) albedo *= treeTint(seed, 1.0);
    if (under) albedo *= vec3(1.18, 1.15, 1.25);
    return min(albedo, vec3(0.9));
}

// A leaf is not a flat mirror. TreeGen rounds its normal towards both edges and along its length (`Foliage::blade`): a
// glint runs over a leaf as a narrow band, and never lights all of it at once. `x` from -1 to 1 across, `y` 0 to 1 along.
vec3 roundedLeaf(vec3 normal, vec3 side, vec3 dir, float x, float y, float fold, float cup, float twist) {
    return normalize(normal + side * (x * (0.41 + fold + cup * y) + twist * y) + dir * ((y - 0.5) * 0.38));
}

// The card that was met, and where on it: x from -1 to 1, y from 0 to 1.
uint cardOf(uint columns, out vec2 on, vec2 bary) {
    uint cells = columns - 1u, quad = uint(gl_PrimitiveID) >> 1, cell = quad % cells;
    // corners of both halves of a cell: (0,0) (1,0) (1,1), then (0,0) (1,1) (0,1)
    vec2 at = (gl_PrimitiveID & 1) == 0 ? vec2(bary.x + bary.y, bary.y) : vec2(bary.x, bary.x + bary.y);
    on = vec2((float(cell) + at.x) * 2.0 / float(cells) - 1.0, at.y);
    return quad / cells;
}
