#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "live.glsl"
layout(set = 0, binding = 0) uniform sampler2DArray bark_pictures;
layout(location = 0) in vec3 colour;
layout(location = 1) in vec3 across;
layout(location = 2) in vec3 facing;
layout(location = 3) in vec2 place_on;
layout(location = 4) flat in uint look;
layout(location = 0) out vec4 albedo;
layout(location = 1) out vec4 normal;

void main() {
    float x = clamp(place_on.x, -1.0, 1.0);
    vec3 n = normalize(across * x + facing * sqrt(1.0 - x * x));
    vec3 c = colour * texture(bark_pictures, vec3(asin(x) * 0.32, place_on.y, float(look))).rgb;
    albedo = vec4(sqrt(min(c, vec3(1.0))), 1.0);
    normal = vec4(packOct(n), 0.0, 1.0);
}
