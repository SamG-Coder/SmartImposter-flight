#version 460
#extension GL_GOOGLE_include_directive : require
// A limb of a living tree: a round, tapered piece between two points, which the card meets in hardware.
#include "live_hit.glsl"
layout(location = 0) rayPayloadInEXT HitPayload pl;

void main() {
    uint id = gl_InstanceCustomIndexEXT;
    uint first = live[id].pieces.v[gl_PrimitiveID];
    TgPoint p = live[id].points.v[first], q = live[id].points.v[first + 1u];
    uint spot = live[id].spots.v[first], next = live[id].spots.v[first + 1u];
    TgLimb limb = live[id].limbs.v[limbOf(spot)];
    LiveKind k = live[id].kinds.v[plantOf(limb.level)];
    vec3 hit = gl_ObjectRayOriginEXT + gl_ObjectRayDirectionEXT * gl_HitTEXT;

    // The ball that touches the hit: its middle lies on the line, ahead or behind by the taper.
    vec3 along = q.at - p.at;
    float len = max(length(along), 1e-6);
    vec3 d = along / len;
    float taper = clamp((p.radius - q.radius) / len, -0.98, 0.98);
    float u = clamp((dot(hit - p.at, d) - taper * p.radius) / (len * (1.0 - taper * taper)), 0.0, 1.0);
    vec3 n = normalize(hit - mix(p.at, q.at, u));
    float radius = mix(p.radius, q.radius, u);

    // Where the hit lies in the picture. It starts from a direction that the whole limb shares.
    vec3 chord = live[id].points.v[limb.first_point + limb.point_count - 1u].at - live[id].points.v[limb.first_point].at;
    vec3 from = abs(chord.x) > 0.9 * length(chord) ? vec3(0, 1, 0) : vec3(1, 0, 0);
    vec3 axis = normalize(from - d * dot(from, d)), other = cross(d, axis);
    float a = atan(dot(n, other), dot(n, axis)), t = mix(alongOf(spot), alongOf(next), u);
    vec2 uv = vec2(a / (2.0 * PI) * limb.loops, t * limb.len / limb.tile_height) + limb.phase;
    float texels = float(textureSize(livePictures[BARK], 0).x);
    float lod = log2(max(footprintAt(gl_HitTEXT) * texels * sqrt(limb.loops / (2.0 * PI * max(radius, 1e-3) * limb.tile_height)), 1e-6));
    lod = clamp(lod, 0.0, 12.0);
    vec3 at = vec3(uv, float(k.look));
    vec4 bark = textureLod(livePictures[BARK], at, lod);
    vec2 bump = textureLod(livePictures[BARK_NORMAL], at, lod).rg * 2.0 - 1.0;

    // Wood is not a pipe: the same shallow flutes that TreeGen gives its meshes.
    float flare = (limb.level & 255u) == 0u ? smoothstep(0.12, 0.0, t) : 0.0;
    float slope = 0.12 * sin(5.0 * a + 3.0 * t) + 0.1 * cos(13.0 * a + 5.0 * t + limb.phase) + flare * 0.39 * sin(9.0 * a + 2.0 * t);
    vec3 around = cross(d, n);
    vec3 shape = normalize(n + around * slope);
    vec3 shaded = normalize(shape + around * bump.x + d * bump.y);

    mat3 toWorld = mat3(gl_ObjectToWorldEXT);
    pl.albedo = min(bark.rgb * barkTint(k, limb, t, hit.y), vec3(0.9));
    pl.t = gl_HitTEXT;
    pl.n = normalize(toWorld * shaded);
    pl.ng = normalize(toWorld * n);
    pl.flags = MAT_BARK;
    pl.ao = pow(bark.a, 1.5);  // as tri.rchit has it
    pl.sunVis = 1.0;
    pl.shadowMask = 0xFFu;
    pl.trans = vec3(0.0);
}
