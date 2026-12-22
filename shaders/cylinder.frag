#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"

layout(location = 0) in vec3 world_position;
layout(location = 1) in vec3 world_normal;
layout(location = 2) in vec2 uv;
layout(location = 3) in vec4 light_position;
layout(set = 0, binding = 1) uniform sampler2D albedo_texture;
layout(set = 0, binding = 2) uniform sampler2DShadow sun_depth;

layout(location = 0) out vec4 out_color;

float sunlightVisibility() {
	vec3 coord = light_position.xyz / light_position.w;
	coord.xy = coord.xy * 0.5 + 0.5;
	if (any(lessThan(coord, vec3(0.0))) || any(greaterThanEqual(coord, vec3(1.0)))) {
		return 1.0;
	}
	return texture(sun_depth, coord);
}

void main() {
	vec3 N = normalize(world_normal);
	vec3 L = -scene.light_direction.xyz;
	vec3 V = normalize(scene.eye.xyz - scene.eye.w * world_position);

	float diffuse = max(dot(N, L), 0.0);
	float specular = 0.0;
	if (diffuse > 0.0 && dot(N, V) > 0.0) {
		vec3 H = normalize(L + V);
		specular = pow(max(dot(N, H), 0.0), scene.specular.w);
	}

	vec3 albedo = mix(scene.base_color.rgb, texture(albedo_texture, uv).rgb, scene.base_color.w);
	vec3 ambient = albedo * scene.ambient.rgb * scene.ambient.w;
	vec3 direct = albedo * diffuse + scene.specular.rgb * specular;
	out_color = vec4(ambient + sunlightVisibility() * scene.light_color.rgb * scene.light_direction.w * direct, 1.0);
}
