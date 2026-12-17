#version 460
#extension GL_GOOGLE_include_directive : require
// A tree from close by, exactly as TreeGen grows it in its close-up detail: wood (geometry 0), cards of leaves (1), and
// leaves that are modelled (2). Both kinds of leaves are cut out by their picture (live_mesh.rahit).
#include "live_mesh.glsl"
layout(location = 0) rayPayloadInEXT HitPayload pl;
hitAttributeEXT vec2 bary;

void main() {
    LiveMesh m = meshes[gl_InstanceCustomIndexEXT];
    Corner c = corner(m, bary);
    bool wood = gl_GeometryIndexEXT == 0;
    mat3 toWorld = mat3(gl_ObjectToWorldEXT);
    vec3 ng = normalize(cross(c.e1, c.e2));
    bool under = dot(ng, gl_ObjectRayDirectionEXT) > 0.0;
    // Cards lie as they lie (TreeGen bends their normals outward for renderers without shadows), rounded across and along
    // as TreeGen rounds them. Where on its card the hit lies follows from its place in the picture.
    vec3 n = c.normal;
    if (gl_GeometryIndexEXT == 1) {
        vec2 on = fract(c.uv * 2.0);
        n = roundedLeaf(ng, c.tangent, c.bitangent, (on.x - 0.5) / 0.495, (on.y - 0.005) / 0.99, 0.0, 0.0, 0.0);
    }
    if (dot(n, ng) < 0.0) n = wood ? n : -n;
    uint picture = wood ? BARK : LEAF;
    vec3 at = vec3(c.uv, float(m.look));
    float lod = pictureLod(c, picture);
    vec4 texel = textureLod(livePictures[picture], at, lod);
    vec2 bump = textureLod(livePictures[picture + 1u], at, lod).rg * 2.0 - 1.0;
    vec3 shaded = normalize(n + (c.tangent * bump.x + c.bitangent * bump.y) * (!wood && under ? -1.0 : 1.0));
    pl.t = gl_HitTEXT;
    pl.n = normalize(toWorld * shaded);
    pl.ng = normalize(toWorld * ng);
    pl.sunVis = 1.0;
    pl.shadowMask = 0xFFu;
    if (wood) {
        pl.albedo = min(texel.rgb * c.colour, vec3(0.9));
        pl.flags = MAT_BARK;
        pl.ao = pow(texel.a, 1.5);
        pl.trans = vec3(0.0);
    } else {
        uint tile = uint(c.uv.x >= 0.5) + 2u * uint(c.uv.y >= 0.5);
        bool petal = (m.flags & 1u) != 0u && tile > 1u;
        pl.albedo = leafAlbedo(texel.rgb * c.colour, m.gain, m.seed, uint(gl_PrimitiveID) >> 3, petal, under);
        pl.flags = MAT_LEAF | (under ? 0u : FLAG_GLOSSY);
        pl.ao = 1.0;
        pl.trans = pl.albedo * m.trans;
    }
}
