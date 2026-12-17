#version 460
#extension GL_GOOGLE_include_directive : require
// A leaf of a living tree. Which one it is says everything about it: TreeGen's own formulas place it again.
#include "live_hit.glsl"
layout(location = 0) rayPayloadInEXT HitPayload pl;
hitAttributeEXT vec2 bary;

void main() {
    LiveTree t = live[gl_InstanceCustomIndexEXT];
    vec2 on;
    uint n = cardOf(t.columns, on, bary);
    points = t.points;
    vec3 normal, side, dir, colour;
    float size;
    uint tile;
    bool petal = false;
    if (n < t.spray_leaves) {
        uint slot = t.slots.v[n];
        TgPlacedLeaf leaf = tgLeaf(t.foliage, t.sprays.v[slot >> 16], slot & 0x3FFFu);
        leaf.size *= t.leaf_scale;
        // the surface of the folded card itself
        float e = 0.08;
        vec3 here = tgCorner(t.foliage, leaf, on.x, on.y);
        vec3 right = tgCorner(t.foliage, leaf, on.x + (on.x > 0.0 ? e : -e), on.y) - here;
        vec3 ahead = tgCorner(t.foliage, leaf, on.x, on.y + e) - here;
        normal = normalize(cross(on.x > 0.0 ? right : -right, ahead));
        side = leaf.side;
        dir = leaf.direction;
        size = leaf.size;
        colour = leaf.colour;
        tile = leaf.tile;
        petal = leaf.isOrgan || ((t.foliage.flags & (TG_BLOOM | TG_OUTER_BLOOM)) != 0u && tile > 1u);
    } else {
        TgLeaf leaf = t.leaves.v[n - t.spray_leaves];
        normal = normalize(cross(leaf.side, leaf.direction));
        side = leaf.side;
        dir = leaf.direction;
        size = leaf.size * t.leaf_scale;
        colour = leaf.colour;
        tile = leaf.tile;
    }
    vec3 uv = vec3(tgPlaceInPicture(tile, on.x, on.y), float(t.look));
    float texels = float(textureSize(livePictures[LEAF], 0).x) * 0.5;
    float lod = clamp(log2(max(footprintAt(gl_HitTEXT) * texels / size, 1e-6)), 0.0, 8.0);
    vec3 albedo = natural(textureLod(livePictures[LEAF], uv, lod).rgb * colour, petal ? 0.8 : 0.5);
    vec2 bump = textureLod(livePictures[LEAF_NORMAL], uv, lod).rg * 2.0 - 1.0;

    bool under = dot(normal, gl_ObjectRayDirectionEXT) > 0.0;
    vec3 shaded = normalize(normal + (side * bump.x + dir * bump.y) * (under ? -1.0 : 1.0));
    mat3 toWorld = mat3(gl_ObjectToWorldEXT);
    if (under && !petal) albedo *= vec3(1.18, 1.15, 1.25);  // leaves are paler below
    pl.albedo = albedo;
    pl.t = gl_HitTEXT;
    pl.n = normalize(toWorld * shaded);
    pl.ng = normalize(toWorld * normal);
    pl.flags = MAT_LEAF | (under || petal ? 0u : FLAG_GLOSSY);
    pl.ao = 1.0;
    pl.sunVis = 1.0;
    pl.shadowMask = 0xFFu;
    // Light comes through yellower than it went in. Needles are too thick for much of it.
    bool needles = (t.foliage.flags & TG_NEEDLES) != 0u;
    pl.trans = petal ? albedo * 0.7 : albedo * (needles ? vec3(0.28, 0.3, 0.18) : vec3(0.95, 1.0, 0.5));
}
