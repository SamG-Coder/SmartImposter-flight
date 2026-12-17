#version 460
#extension GL_GOOGLE_include_directive : require
// A leaf, placed as TreeGen would (vendor/treegen/shaders/leaves.glsl).
#define LIVE_VERTEX
#include "live.glsl"
Points points;
#define TG_POINT(i) points.v[i].at
#include "leaves.glsl"

layout(location = 0) out vec3 colour;
layout(location = 1) out vec3 normal;
layout(location = 2) out vec2 uv;
layout(location = 3) flat out uint look;

void main() {
    LiveBake b = pc.bakes.v[pc.bake];
    LiveTree t = pc.trees.v[b.tree];
    points = t.shoots;
    float x = (gl_VertexIndex & 1) != 0 ? 1.0 : -1.0, y = (gl_VertexIndex & 2) != 0 ? 1.0 : 0.0;
    uint n = gl_InstanceIndex * b.leaf_step, plant;
    vec3 at;
    uint tile;
    if (n < t.spray_leaves) {
        uint slot = t.slots.v[n];
        TgSpray s = sprayAt(t, slot, plant);
        TgPlacedLeaf leaf = tgLeaf(t.kinds.v[plant].foliage, s, leafOf(slot));
        leaf.size *= b.leaf_scale * t.kinds.v[plant].leaf_scale;
        at = tgCorner(t.kinds.v[plant].foliage, leaf, x, y);
        normal = leaf.normal + leaf.side * (x * 0.41);
        colour = leaf.colour;
        tile = leaf.tile;
    } else {
        TgLeaf leaf = t.leaves.v[n - t.spray_leaves];
        plant = floatBitsToUint(leaf.pad0);
        float scale = b.leaf_scale * t.kinds.v[plant].leaf_scale;
        at = leaf.base + leaf.direction * (leaf.size * scale * y) + leaf.side * (leaf.half_width * scale * x);
        normal = leaf.normal + leaf.side * (x * 0.41);
        colour = leaf.colour;
        tile = leaf.tile;
    }
    look = t.kinds.v[plant].look;
    normal = normalize(normal);
    uv = tgPlaceInPicture(tile, x, y);
    place(b, at);
}
