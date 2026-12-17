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
// A point on the middle line of a limb.
struct TgPoint {
    vec3 at;
    float radius;
};
struct TgLimb {
    uint first_point, point_count, level;
    float young, phase, loops, open_foot, open_end;
    float len, tile_height;
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Points { TgPoint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Limbs { TgLimb v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Sprays { TgSpray v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Slots { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Leaves { TgLeaf v[]; };

struct LiveTree {
    Points points;
    Slots spots;   // for every point its limb (upper half) and how far along it, 65535 at the end
    Limbs limbs;
    Slots pieces;  // for every piece of a limb the point where it begins
    Sprays sprays;
    Slots slots;  // for every leaf its spray (16 bits), its quarter of the picture (2) and its number there (14)
    Leaves leaves;
    uint point_count, piece_count, spray_leaves, leaf_count;
    vec3 young;        // the colour of young bark, as a factor
    float transition;  // from this share of the height on all bark is young
    uint look;         // its pictures
    float leaf_scale;  // leaves are larger where they stand for several
    uint columns;      // corners across a leaf
    uint pad;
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

// The factor for the picture of bark: `t` along the limb, `y` up the tree.
vec3 barkTint(LiveTree t, TgLimb limb, float along, float y) {
    float upper = t.transition < 1.0 ? smoothstep(t.transition - 0.052, t.transition + 0.074, y / t.foliage.height) : 0.0;
    float end = limb.young, foot = limb.level == 4u ? 0.0 : end * float(limb.level) / float(limb.level + 1u);
    float youth = max(upper, limb.level == 4u ? 0.0 : mix(foot, end, along));
    return 1.0 + (t.young - 1.0) * youth * (upper > 0.001 ? 1.0 : 0.38);
}
#endif
