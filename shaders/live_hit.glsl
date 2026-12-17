// What all hit shaders of living trees share.
#include "rt.glsl"
#define LIVE_NO_PUSH
#include "live.glsl"
Points points;
#define TG_POINT(i) points.v[i].at
#define TG_LIGHT(s, t) 1.0
#include "leaves.glsl"

layout(set = 0, binding = 3) uniform GlobalsUBO { Globals g; };
// colour and normal of bark, colour and normal of leaves: one layer for every kind of tree
layout(set = 0, binding = 42) uniform sampler2DArray livePictures[4];
layout(set = 0, binding = 43, scalar) readonly buffer LiveTrees { LiveTree live[]; };
const uint BARK = 0u, BARK_NORMAL = 1u, LEAF = 2u, LEAF_NORMAL = 3u;

// Metres that a pixel covers at the hit.
float footprintAt(float t) { return g.camFwd.w > 0.0 ? t * g.camFwd.w : -g.camFwd.w; }

// TreeGen paints for a renderer without light that bounces. Where it does, colours are as dark as they are in nature,
// where a green leaf gives back a tenth of the light.
vec3 natural(vec3 colour, float share) {
    colour *= share;
    return min(mix(vec3(dot(colour, vec3(0.2126, 0.7152, 0.0722))), colour, 0.9), vec3(0.8));
}

// The card that was met, and where on it: x from -1 to 1, y from 0 to 1.
uint cardOf(uint columns, out vec2 on, vec2 bary) {
    uint cells = columns - 1u, quad = uint(gl_PrimitiveID) >> 1, cell = quad % cells;
    // corners of both halves of a cell: (0,0) (1,0) (1,1), then (0,0) (1,1) (0,1)
    vec2 at = (gl_PrimitiveID & 1) == 0 ? vec2(bary.x + bary.y, bary.y) : vec2(bary.x, bary.x + bary.y);
    on = vec2((float(cell) + at.x) * 2.0 / float(cells) - 1.0, at.y);
    return quad / cells;
}
