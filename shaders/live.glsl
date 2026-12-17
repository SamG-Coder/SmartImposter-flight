// The living trees (src/live): what the processor hands over, and how one is baked into a small picture.
#ifndef LIVE_GLSL
#define LIVE_GLSL
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

struct TgSpray {
    uint first_point, point_count, leaf_count, first_leaf;
    uint random;
    float start, phase, needle_length;
    float cluster[3];
    float open_foot;
    float colour[3];
    float open_end;
};
struct TgLeaf {
    vec3 base;
    float size;
    vec3 direction;
    float half_width;
    vec3 side;
    uint tile;
    vec3 normal;
    float pad0;
    vec3 colour;
    float pad1;
};
struct TgFoliage {
    uint flags, group, draws, tiles;
    float forward, droop, leaf_length, half_width;
    float length_spread, variation, fold, cup, curl, twist, hang, bloom;
    float leaf[3];
    float reach;
    float tip[3];
    float height;
    uint organ_random;
    float organ_density, organ_size, youth;
    float box_min[3];
    float pad0;
    float box_max[3];
    float pad1;
};
// The middle line of a limb. `look` packs the radius (16-bit float), how open it lies (8 bits), how young its bark
// is (7 bits), and whether it is the last of its limb.
struct LivePoint {
    vec3 at;
    uint look;
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Points { LivePoint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Sprays { TgSpray v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Slots { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Leaves { TgLeaf v[]; };

struct LiveTree {
    Points points;
    Sprays sprays;
    Slots slots;  // for every leaf its spray (upper half) and its number there
    Leaves leaves;
    uint point_count, spray_leaves, leaf_count, look;
    vec3 bark;
    float bark_scale;
    vec3 young;
    float pad;
    TgFoliage foliage;
};
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer Trees { LiveTree v[]; };

// One picture of one tree, seen along parallel rays.
struct LiveBake {
    vec3 right;
    float half_width;
    vec3 up;
    float half_height;
    vec3 toward;  // the viewer
    float radius;
    vec3 centre;
    uint tree;
    vec4 rect;         // its place in the scratch picture: scale and middle, from -1 to 1
    uint leaf_step;    // only every so many leaves are drawn,
    float leaf_scale;  // and those are larger for it
    float thinnest;    // metres that a twig is wide at least
    float pad;
};
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer Bakes { LiveBake v[]; };

#ifndef LIVE_NO_PUSH
layout(push_constant, scalar) uniform Push {
    Trees trees;
    Bakes bakes;
    uint bake;
    uint pad;
} pc;
#endif

vec2 packOct(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 p = n.xz;
    if (n.y < 0.0) p = (1.0 - abs(p.yx)) * vec2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
    return p * 0.5 + 0.5;
}

// Puts a point of the tree into its picture, and cuts off what would reach into the next one.
#ifdef LIVE_VERTEX
out gl_PerVertex { vec4 gl_Position; float gl_ClipDistance[4]; };
void place(LiveBake b, vec3 at) {
    vec3 q = at - b.centre;
    vec2 uv = vec2(dot(q, b.right) / b.half_width, dot(q, b.up) / b.half_height);
    gl_Position = vec4(uv * b.rect.xy + b.rect.zw, 0.5 - 0.5 * dot(q, b.toward) / b.radius, 1.0);
    gl_ClipDistance[0] = 1.0 - uv.x;
    gl_ClipDistance[1] = 1.0 + uv.x;
    gl_ClipDistance[2] = 1.0 - uv.y;
    gl_ClipDistance[3] = 1.0 + uv.y;
}
#endif
#endif
