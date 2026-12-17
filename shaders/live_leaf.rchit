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
    points = t.shoots;
    vec3 normal, side, dir, colour;
    float size;
    uint tile, plant;
    bool petal = false, bumpy = true;
    float fold = 0.0, cup = 0.0, twist = 0.0;
    if (uint64_t(t.compact) != 0ul) {
        // a grove's leaf: all there is of it
        uvec2 packed = t.compact.v[n];
        normal = leafNormal(packed);
        colour = leafColour(packed);
        tile = leafTile(packed);
        plant = leafPlant(packed);
        size = t.kinds.v[plant].foliage.leaf_length * t.kinds.v[plant].leaf_scale;
        side = normalize(cross(normal, abs(normal.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
        dir = cross(side, normal);
        bumpy = false;
        petal = (t.kinds.v[plant].foliage.flags & (TG_BLOOM | TG_OUTER_BLOOM | TG_OWN_ORGANS)) != 0u && tile > 1u;
    } else if (n < t.spray_leaves) {
        uint slot = t.slots.v[n];
        TgSpray s = sprayAt(t, slot, plant);
        TgFoliage foliage = t.kinds.v[plant].foliage;
        TgPlacedLeaf leaf = tgLeaf(foliage, s, leafOf(slot));
        leaf.size *= t.kinds.v[plant].leaf_scale;
        // the surface of the folded card itself
        float e = 0.08;
        vec3 here = tgCorner(foliage, leaf, on.x, on.y);
        vec3 right = tgCorner(foliage, leaf, on.x + (on.x > 0.0 ? e : -e), on.y) - here;
        vec3 ahead = tgCorner(foliage, leaf, on.x, on.y + e) - here;
        normal = normalize(cross(on.x > 0.0 ? right : -right, ahead));
        side = leaf.side;
        dir = leaf.direction;
        size = leaf.size;
        colour = leaf.colour;
        tile = leaf.tile;
        petal = leaf.isOrgan || ((foliage.flags & (TG_BLOOM | TG_OUTER_BLOOM)) != 0u && tile > 1u);
        fold = foliage.fold, cup = foliage.cup, twist = foliage.twist;
    } else {
        TgLeaf leaf = t.leaves.v[n - t.spray_leaves];
        plant = floatBitsToUint(leaf.pad0);
        normal = normalize(cross(leaf.side, leaf.direction));
        side = leaf.side;
        dir = leaf.direction;
        size = leaf.size * t.kinds.v[plant].leaf_scale;
        colour = leaf.colour;
        tile = leaf.tile;
    }
    LiveKind k = t.kinds.v[plant];
    vec3 uv = vec3(tgPlaceInPicture(tile, on.x, on.y), float(k.look));
    float texels = float(textureSize(livePictures[LEAF], 0).x) * 0.5;
    float lod = clamp(log2(max(footprintAt(gl_HitTEXT) * texels / size, 1e-6)), 0.0, 8.0);
    vec3 picture = textureLod(livePictures[LEAF], uv, lod).rgb * colour;
    vec2 bump = bumpy ? textureLod(livePictures[LEAF_NORMAL], uv, lod).rg * 2.0 - 1.0 : vec2(0.0);

    bool under = dot(normal, gl_ObjectRayDirectionEXT) > 0.0;
    // (a leaf of a grove stands for several, which lie every way: it has no face that could mirror the sun)
    vec3 round = bumpy ? roundedLeaf(normal, side, dir, on.x, on.y, fold, cup, twist) : normal;
    vec3 shaded = normalize(round + (side * bump.x + dir * bump.y) * (under ? -1.0 : 1.0));
    mat3 toWorld = mat3(gl_ObjectToWorldEXT);
    pl.albedo = leafAlbedo(picture, k.gain, k.seed, n, petal, under);
    pl.t = gl_HitTEXT;
    pl.n = normalize(toWorld * shaded);
    pl.ng = normalize(toWorld * normal);
    pl.flags = MAT_LEAF | (under || !bumpy ? 0u : FLAG_GLOSSY);
    pl.ao = 1.0;
    pl.sunVis = 1.0;
    pl.shadowMask = 0xFFu;
    pl.trans = pl.albedo * k.trans;
}
