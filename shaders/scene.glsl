layout(std140, set = 0, binding = 0) uniform Scene {
	mat4 model;
	mat4 view_projection;
	mat4 light_view_projection;
	vec4 eye;
	vec4 light_direction;
	vec4 light_color;
	vec4 ambient;
	vec4 specular;
	vec4 base_color; // rgb — цвет материала, w — доля текстуры альбедо
} scene;
