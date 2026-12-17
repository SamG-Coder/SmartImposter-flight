#version 460
#extension GL_GOOGLE_include_directive : require
#include "live.glsl"
layout(set = 0, binding = 1) uniform sampler2DArray leaf_pictures;
layout(location = 0) in vec3 colour;
layout(location = 1) in vec3 normal_in;
layout(location = 2) in vec2 uv;
layout(location = 3) flat in uint look;
layout(location = 0) out vec4 albedo;
layout(location = 1) out vec4 normal;

void main() {
    vec4 c = texture(leaf_pictures, vec3(uv, float(look)));
    if (c.a < 0.42) discard;
    vec3 n = normalize(normal_in);
    albedo = vec4(sqrt(min(c.rgb * colour, vec3(1.0))), 1.0);
    normal = vec4(packOct(n), 1.0, 1.0);
}
