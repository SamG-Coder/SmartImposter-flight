#version 460
#extension GL_GOOGLE_include_directive : require
// A piece of a limb as a strip that faces the viewer. The fragment shader rounds it.
#define LIVE_VERTEX
#include "live.glsl"

layout(location = 0) out vec3 colour;
layout(location = 1) out vec3 across;   // the normal at the right edge
layout(location = 2) out vec3 facing;   // and in the middle
layout(location = 3) out vec2 place_on; // from -1 to 1 across, metres along
layout(location = 4) flat out uint look;
layout(location = 5) out float depth_out;

void main() {
    LiveBake b = pc.bakes.v[pc.bake];
    LiveTree t = pc.trees.v[b.tree];
    uint first = t.pieces.v[gl_InstanceIndex], which = first + uint((gl_VertexIndex >> 1) & 1);
    TgPoint p = t.points.v[first], q = t.points.v[first + 1u], end = which == first ? p : q;
    uint spot = t.spots.v[which];
    TgLimb limb = t.limbs.v[limbOf(spot)];
    LiveKind k = t.kinds.v[plantOf(limb.level)];
    float along = alongOf(spot);
    float side = (gl_VertexIndex & 1) != 0 ? 1.0 : -1.0;
    vec3 run = q.at - p.at;
    vec3 flat_run = run - b.toward * dot(run, b.toward);
    vec3 over = dot(flat_run, flat_run) > 1e-10 ? normalize(cross(b.toward, flat_run)) : b.right;
    float radius = max(end.radius, b.thinnest * 0.5);
    vec3 at = end.at + over * (side * radius);
    // pieces overlap a little, so that no gaps open at bends
    at += normalize(run + vec3(0, 1e-9, 0)) * ((gl_VertexIndex & 2) != 0 ? 0.3 : -0.3) * radius;
    colour = barkTint(k, limb, along, end.at.y) * mix(limb.open_foot, limb.open_end, along);
    across = over;
    facing = normalize(cross(run, over) * sign(dot(cross(run, over), b.toward)) + vec3(0, 1e-9, 0));
    place_on = vec2(side, along * limb.len / limb.tile_height + limb.phase);
    look = k.look;
    place(b, at + facing * radius);
}
