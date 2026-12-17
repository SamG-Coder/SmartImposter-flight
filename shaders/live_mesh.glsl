// Trees from close by: TreeGen's own meshes (live/close.rs).
#include "live_hit.glsl"

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Positions { vec3 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Attributes { uvec3 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Triangles { uvec3 v[]; };
struct LiveMesh {
    Positions positions;
    Attributes attributes;  // normal (two 16-bit numbers), picture place (two halves), colour (8 bits each, up to 4)
    Triangles triangles;
    uint first[3];          // the first triangle of wood, of cut-out leaves, of modelled leaves
    uint look;              // its pictures
    uint flags;             // 1: flowers in two quarters of the picture, 2: needles
    uint vertices;
    vec3 gain;              // as in LiveKind
    uint seed;
    vec3 trans;
    uint pad0, pad1, pad2;
};
layout(set = 0, binding = 44, scalar) readonly buffer LiveMeshes { LiveMesh meshes[]; };

vec3 unpackOctNormal(uint packed) {
    vec2 p = vec2(packed & 65535u, packed >> 16) / 65535.0 * 2.0 - 1.0;
    vec3 n = vec3(p, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return normalize(n);
}

struct Corner {
    vec3 normal, colour, tangent, bitangent, e1, e2;
    vec2 uv, d1, d2;
};

Corner corner(LiveMesh m, vec2 bary) {
    uvec3 tri = m.triangles.v[m.first[gl_GeometryIndexEXT] + gl_PrimitiveID];
    vec3 b = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);
    uvec3 a0 = m.attributes.v[tri.x], a1 = m.attributes.v[tri.y], a2 = m.attributes.v[tri.z];
    vec3 p0 = m.positions.v[tri.x], p1 = m.positions.v[tri.y], p2 = m.positions.v[tri.z];
    Corner c;
    c.normal = normalize(unpackOctNormal(a0.x) * b.x + unpackOctNormal(a1.x) * b.y + unpackOctNormal(a2.x) * b.z);
    vec2 t0 = unpackHalf2x16(a0.y), t1 = unpackHalf2x16(a1.y), t2 = unpackHalf2x16(a2.y);
    c.uv = t0 * b.x + t1 * b.y + t2 * b.z;
    c.colour = (unpackUnorm4x8(a0.z).rgb * b.x + unpackUnorm4x8(a1.z).rgb * b.y + unpackUnorm4x8(a2.z).rgb * b.z) * 4.0;
    c.e1 = p1 - p0;
    c.e2 = p2 - p0;
    c.d1 = t1 - t0;
    c.d2 = t2 - t0;
    float det = c.d1.x * c.d2.y - c.d1.y * c.d2.x;
    float r = abs(det) > 1e-14 ? 1.0 / det : 0.0;
    c.tangent = normalize((c.e1 * c.d2.y - c.e2 * c.d1.y) * r - c.normal * 0.0 + 1e-9);
    c.bitangent = normalize((c.e2 * c.d1.x - c.e1 * c.d2.x) * r + 1e-9);
    c.tangent = normalize(c.tangent - c.normal * dot(c.normal, c.tangent) + 1e-9);
    c.bitangent = normalize(c.bitangent - c.normal * dot(c.normal, c.bitangent) + 1e-9);
    return c;
}

// Which smaller copy of a picture fits the pixel at the hit.
float pictureLod(Corner c, uint picture) {
    float uvArea = abs(c.d1.x * c.d2.y - c.d1.y * c.d2.x), worldArea = length(cross(c.e1, c.e2));
    float texels = float(textureSize(livePictures[picture], 0).x);
    return clamp(log2(max(footprintAt(gl_HitTEXT), 1e-6)) + 0.5 * log2(max(uvArea, 1e-14) / max(worldArea, 1e-14)) + log2(texels), 0.0, 12.0);
}
