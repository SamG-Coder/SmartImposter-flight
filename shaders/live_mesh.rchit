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
    vec3 n = dot(c.normal, ng) < 0.0 && !wood ? -c.normal : c.normal;
    bool under = dot(ng, gl_ObjectRayDirectionEXT) > 0.0;
    uint picture = wood ? BARK : LEAF;
    vec3 at = vec3(c.uv, float(m.look));
    float lod = pictureLod(c, picture);
    vec3 albedo = textureLod(livePictures[picture], at, lod).rgb * c.colour;
    vec2 bump = textureLod(livePictures[picture + 1u], at, lod).rg * 2.0 - 1.0;
    vec3 shaded = normalize(n + c.tangent * bump.x + c.bitangent * bump.y);
    if (!wood && under) shaded = normalize(n - c.tangent * bump.x - c.bitangent * bump.y);
    uint tile = uint(c.uv.x >= 0.5) + 2u * uint(c.uv.y >= 0.5);
    bool petal = !wood && (m.flags & 1u) != 0u && tile > 1u;
    albedo = natural(albedo, wood ? 0.72 : petal ? 0.8 : 0.5);
    if (!wood && under && !petal) albedo *= vec3(1.18, 1.15, 1.25);  // leaves are paler below
    pl.albedo = albedo;
    pl.t = gl_HitTEXT;
    pl.n = normalize(toWorld * shaded);
    pl.ng = normalize(toWorld * ng);
    pl.flags = wood ? MAT_BARK : MAT_LEAF | (under || petal ? 0u : FLAG_GLOSSY);
    pl.ao = 1.0;
    pl.sunVis = 1.0;
    pl.shadowMask = 0xFFu;
    bool needles = (m.flags & 2u) != 0u;
    pl.trans = wood ? vec3(0.0) : petal ? albedo * 0.7 : albedo * (needles ? vec3(0.28, 0.3, 0.18) : vec3(0.95, 1.0, 0.5));
}
