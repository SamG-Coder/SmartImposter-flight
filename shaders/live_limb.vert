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
    LivePoint p = t.points.v[gl_InstanceIndex];
    if ((p.look >> 31) != 0u || gl_InstanceIndex + 1u >= t.point_count) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        for (int i = 0; i < 4; i++) gl_ClipDistance[i] = -1.0;
        return;
    }
    LivePoint q = t.points.v[gl_InstanceIndex + 1];
    LivePoint end = (gl_VertexIndex & 2) != 0 ? q : p;
    float side = (gl_VertexIndex & 1) != 0 ? 1.0 : -1.0;
    vec3 run = q.at - p.at;
    vec3 flat_run = run - b.toward * dot(run, b.toward);
    vec3 over = dot(flat_run, flat_run) > 1e-10 ? normalize(cross(b.toward, flat_run)) : b.right;
    float radius = max(unpackHalf2x16(end.look & 0xFFFFu).x, b.thinnest * 0.5);
    vec3 at = end.at + over * (side * radius);
    // pieces overlap a little, so that no gaps open at bends
    at += normalize(run + vec3(0, 1e-9, 0)) * ((gl_VertexIndex & 2) != 0 ? 0.3 : -0.3) * radius;
    float open = float((p.look >> 16) & 255u) / 255.0, young = float((p.look >> 24) & 127u) / 127.0;
    colour = mix(t.bark, t.young, young) * open;
    across = over;
    facing = normalize(cross(run, over) * sign(dot(cross(run, over), b.toward)) + vec3(0, 1e-9, 0));
    place_on = vec2(side, length(end.at) * t.bark_scale);
    look = t.look;
    place(b, at + facing * radius);
}
