#include "application.hpp"

#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>

#include <imgui.h>

#include "mat4.hpp"
#include "model_assets.hpp"
#include "shadow_map.hpp"

namespace application {

namespace {

using graphics::internal::context;

constexpr uint32_t N = 50; // сегментов по окружности
ModelAssets assets;
ShadowMap shadow_map;

struct IndexRange { uint32_t first, count; };
enum ObjectSlot : uint32_t { Cylinder, Floor, ObjectCount };
std::array<IndexRange, ObjectCount> ranges{};

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;

// Порядок полей соответствует блоку std140 в shaders/scene.glsl.
struct alignas(16) SceneUniforms {
	m3d::Mat4 model{};
	m3d::Mat4 view_projection{};
	m3d::Mat4 light_view_projection{};
	float eye[4]{};
	float light_direction[4]{ 0.0f, 0.0f, 0.0f, 1.0f }; // xyz — направление лучей, w — интенсивность
	float light_color[4]{ 1.0f, 1.0f, 1.0f, 1.0f };
	float ambient[4]{ 1.0f, 1.0f, 1.0f, 0.22f };       // rgb и интенсивность фонового света
	float specular[4]{ 0.7f, 0.7f, 0.7f, 24.0f };      // rgb блика и показатель степени
	float base_color[4]{ 1, 1, 1, 1 };
};
static_assert(sizeof(SceneUniforms) == 288);
SceneUniforms scene;
uint32_t uniform_stride = 0;
VkBuffer uniform_buffer = VK_NULL_HANDLE;
VmaAllocation uniform_allocation = nullptr;
VkDescriptorSetLayout scene_layout = VK_NULL_HANDLE;
VkDescriptorPool scene_pool = VK_NULL_HANDLE;
VkDescriptorSet scene_set = VK_NULL_HANDLE;

int projection_type = 0;     // 0 - перспективная, 1 - ортографическая
float fov_deg = 48.0f;       // угол обзора (перспектива)
float ortho_height = 3.0f;   // половина высоты области видимости (ортографика)
constexpr std::array<float, 3> initial_camera_position{ 0.55f, 2.9f, 6.4f };
constexpr std::array<float, 3> initial_camera_rotation{ -24.0f, 0.0f, 0.0f };
auto camera_position = initial_camera_position;
auto camera_rotation = initial_camera_rotation;
float light_azimuth = 75.0f;
float light_elevation = -43.0f;
float shadow_coverage = 12.0f;
float shadow_bias = 1.5f;

struct Transform {
	float position[3]{};
	float rotation_deg[3]{ 0.0f, 12.0f, 0.0f };
	float scale_xyz[3]{ 1.0f, 1.0f, 1.0f };
};

Transform cylinder_transform;

void buildCylinder(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
	// На шве первая и последняя вершины совпадают в пространстве, но имеют разные U.
	for (uint32_t i = 0; i <= N; ++i) {
		const float a = 2.0f * m3d::pi * (float(i % N) / N - 0.25f);
		const float x = std::cos(a), z = std::sin(a);
		const float u = 1.0f - float(i) / N;
		vertices.push_back({ { x,  1.0f, z }, { x, 0, z }, { u, 0 } });
		vertices.push_back({ { x, -1.0f, z }, { x, 0, z }, { u, 1 } });
		if (i < N) {
			const uint32_t top = 2 * i;
			indices.insert(indices.end(), { top, top + 2, top + 3, top, top + 3, top + 1 });
		}
	}
	for (float y : { 1.0f, -1.0f }) {
		const uint32_t center = uint32_t(vertices.size());
		vertices.push_back({ { 0, y, 0 }, { 0, y, 0 }, { 0.5f, 0.5f } });
		for (uint32_t i = 0; i < N; ++i) {
			const float x = vertices[2 * i].pos[0], z = vertices[2 * i].pos[2];
			vertices.push_back({ { x, y, z }, { 0, y, 0 }, { (1 + x) * 0.5f, (1 + y * z) * 0.5f } });
			const uint32_t a = center + 1 + i, b = center + 1 + (i + 1) % N;
			if (y > 0) indices.insert(indices.end(), { center, b, a });
			else       indices.insert(indices.end(), { center, a, b });
		}
	}
}

bool createSceneResources() {
	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
	uniform_stride = uint32_t((sizeof(scene) + alignment - 1) / alignment * alignment);
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = ObjectCount * uniform_stride, .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo host_memory = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};
	if (vmaCreateBuffer(context.allocator, &buffer_info, &host_memory, &uniform_buffer,
	                    &uniform_allocation, nullptr) != VK_SUCCESS) return false;

	const VkDescriptorSetLayoutBinding bindings[] = {
		{ 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
		{ 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
		{ 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &shadow_map.sampler },
	};
	const VkDescriptorSetLayoutCreateInfo layout = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 3, .pBindings = bindings,
	};
	if (vkCreateDescriptorSetLayout(context.device, &layout, nullptr, &scene_layout) != VK_SUCCESS) {
		return false;
	}

	const VkDescriptorPoolSize sizes[] = {
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1 },
		{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 },
	};
	const VkDescriptorPoolCreateInfo pool = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1, .poolSizeCount = 2, .pPoolSizes = sizes,
	};
	if (vkCreateDescriptorPool(context.device, &pool, nullptr, &scene_pool) != VK_SUCCESS) {
		return false;
	}
	const VkDescriptorSetAllocateInfo alloc = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = scene_pool, .descriptorSetCount = 1, .pSetLayouts = &scene_layout,
	};
	if (vkAllocateDescriptorSets(context.device, &alloc, &scene_set) != VK_SUCCESS) {
		return false;
	}
	const VkDescriptorBufferInfo buffer = { uniform_buffer, 0, sizeof(scene) };
	const VkDescriptorImageInfo image = { assets.sampler, assets.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
	const VkDescriptorImageInfo depth_image = {
		VK_NULL_HANDLE, shadow_map.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
	};
	const VkWriteDescriptorSet writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_set, .dstBinding = 0, .descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &buffer,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_set, .dstBinding = 1, .descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &image,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_set, .dstBinding = 2, .descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &depth_image,
		},
	};
	vkUpdateDescriptorSets(context.device, 3, writes, 0, nullptr);
	return true;
}

VkShaderModule loadShader(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Failed to open shader '" << path
		          << "'. Run the app from the project root and compile shaders first\n";
		return VK_NULL_HANDLE;
	}

	const size_t size = size_t(file.tellg());
	std::vector<uint32_t> code(size / sizeof(uint32_t));
	file.seekg(0);
	file.read(reinterpret_cast<char*>(code.data()), std::streamsize(size));

	const VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = code.data(),
	};

	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(context.device, &info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module for '" << path << "'\n";
		return VK_NULL_HANDLE;
	}
	return module;
}

bool createPipelines() {
	VkShaderModule vert = loadShader("shaders/cylinder.vert.spv");
	VkShaderModule frag = loadShader("shaders/cylinder.frag.spv");
	VkShaderModule shadow_vert = loadShader("shaders/shadow.vert.spv");
	if (!vert || !frag || !shadow_vert) {
		vkDestroyShaderModule(context.device, shadow_vert, nullptr);
		if (vert != VK_NULL_HANDLE) vkDestroyShaderModule(context.device, vert, nullptr);
		if (frag != VK_NULL_HANDLE) vkDestroyShaderModule(context.device, frag, nullptr);
		return false;
	}

	VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vert,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = frag,
			.pName = "main",
		},
	};

	const VkVertexInputBindingDescription binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription attributes[] = {
		{ .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		  .offset = offsetof(Vertex, pos) },
		{ .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		  .offset = offsetof(Vertex, normal) },
		{ .location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,
		  .offset = offsetof(Vertex, uv) },
	};

	VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 3,
		.pVertexAttributeDescriptions = attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	// Viewport и scissor задаются при записи команд, чтобы работал ресайз окна
	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	// Отсечение граней выключено: из-за перевёрнутой оси Y порядок обхода меняется,
	// а скрытые грани всё равно убирает тест глубины.
	VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	const VkPipelineColorBlendAttachmentState blend_attachment = {
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &blend_attachment,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
		VK_DYNAMIC_STATE_DEPTH_BIAS,
	};

	VkPipelineDynamicStateCreateInfo dynamic = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};

	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &scene_layout,
	};

	bool ok = vkCreatePipelineLayout(context.device, &layout_info, nullptr,
	                                 &pipeline_layout) == VK_SUCCESS;

	if (ok) {
		VkGraphicsPipelineCreateInfo pipeline_info = {
			.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
			.stageCount = 2,
			.pStages = stages,
			.pVertexInputState = &vertex_input,
			.pInputAssemblyState = &input_assembly,
			.pViewportState = &viewport_state,
			.pRasterizationState = &rasterization,
			.pMultisampleState = &multisample,
			.pDepthStencilState = &depth_stencil,
			.pColorBlendState = &color_blend,
			.pDynamicState = &dynamic,
			.layout = pipeline_layout,
			.renderPass = context.render_pass,
			.subpass = 0,
		};

		ok = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
		                               nullptr, &pipeline) == VK_SUCCESS;
		if (ok) {
			const VkPipelineRenderingCreateInfo rendering_info = {
				.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
				.depthAttachmentFormat = shadow_map.format,
			};
			// В теневом проходе нужны только позиция вершины и буфер глубины.
			stages[0].module = shadow_vert;
			vertex_input.vertexAttributeDescriptionCount = 1;
			rasterization.depthBiasEnable = VK_TRUE;
			dynamic.dynamicStateCount = 3;
			pipeline_info.pNext = &rendering_info;
			pipeline_info.renderPass = VK_NULL_HANDLE;
			pipeline_info.stageCount = 1;
			pipeline_info.pColorBlendState = nullptr;
			ok = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
			                               nullptr, &shadow_pipeline) == VK_SUCCESS;
		}
	}

	vkDestroyShaderModule(context.device, shadow_vert, nullptr);
	vkDestroyShaderModule(context.device, vert, nullptr);
	vkDestroyShaderModule(context.device, frag, nullptr);

	if (!ok) {
		std::cerr << "Failed to create Vulkan graphics pipeline\n";
	}
	return ok;
}

m3d::Mat4 modelMatrix(const Transform& transform) {
	using namespace m3d;
	Mat4 model = scale(transform.scale_xyz[0], transform.scale_xyz[1], transform.scale_xyz[2]);
	model = mul(rotateX(radians(transform.rotation_deg[0])), model);
	model = mul(rotateY(radians(transform.rotation_deg[1])), model);
	model = mul(rotateZ(radians(transform.rotation_deg[2])), model);
	return mul(translate(transform.position[0], transform.position[1], transform.position[2]), model);
}

void updateSceneUniforms() {
	using namespace m3d;

	const float aspect = float(context.swapchain_extent.width) /
	                     float(context.swapchain_extent.height);

	// View — обратная к преобразованию камеры T * Rz * Ry * Rx.
	const Mat4 rotation = mul(rotateX(radians(-camera_rotation[0])),
	                      mul(rotateY(radians(-camera_rotation[1])),
	                          rotateZ(radians(-camera_rotation[2]))));
	const Mat4 view = mul(rotation, translate(-camera_position[0], -camera_position[1], -camera_position[2]));

	const Mat4 proj = (projection_type == 0)
		? perspective(radians(fov_deg), aspect, 0.1f, 100.0f)
		: ortho(ortho_height, aspect, 0.1f, 100.0f);

	scene.view_projection = mul(proj, view);
	// В перспективе eye задаёт точку (w=1), в ортопроекции — направление к камере (w=0).
	for (int i = 0; i < 3; ++i) {
		scene.eye[i] = projection_type == 0 ? camera_position[i] : rotation.m[i * 4 + 2];
	}
	scene.eye[3] = projection_type == 0 ? 1.0f : 0.0f;

	const float azimuth = radians(light_azimuth), elevation = radians(light_elevation);
	scene.light_direction[0] = std::cos(elevation) * std::sin(azimuth);
	scene.light_direction[1] = std::sin(elevation);
	scene.light_direction[2] = -std::cos(elevation) * std::cos(azimuth);
	constexpr float sun_distance = 18.0f;
	const Vec3 sun_eye{ -sun_distance * scene.light_direction[0], -sun_distance * scene.light_direction[1],
	                    -sun_distance * scene.light_direction[2] };
	scene.light_view_projection = mul(ortho(shadow_coverage * 0.5f, 1.0f, 0.1f, 42.0f),
	                                  lookAt(sun_eye, {0, 0, 0}));
}

bool uploadSceneUniforms() {
	updateSceneUniforms();
	scene.model = modelMatrix(cylinder_transform);
	if (vmaCopyMemoryToAllocation(context.allocator, &scene, uniform_allocation,
	                              Cylinder * uniform_stride, sizeof(scene)) != VK_SUCCESS) return false;

	auto floor = scene;
	floor.model = m3d::identity();
	floor.base_color[0] = 0.58f;
	floor.base_color[1] = 0.54f;
	floor.base_color[2] = 0.47f;
	floor.base_color[3] = 0.0f;
	floor.specular[0] = floor.specular[1] = floor.specular[2] = 0.0f;
	return vmaCopyMemoryToAllocation(context.allocator, &floor, uniform_allocation,
	                                 Floor * uniform_stride, sizeof(floor)) == VK_SUCCESS;
}

void drawScene(VkCommandBuffer cb, VkPipeline pass_pipeline, VkExtent2D extent) {
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pass_pipeline);
	const VkViewport viewport = { 0, 0, float(extent.width), float(extent.height), 0, 1 };
	const VkRect2D scissor = { { 0, 0 }, extent };
	vkCmdSetViewport(cb, 0, 1, &viewport);
	vkCmdSetScissor(cb, 0, 1, &scissor);

	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(cb, 0, 1, &assets.vertices.handle, &offset);
	vkCmdBindIndexBuffer(cb, assets.indices.handle, 0, VK_INDEX_TYPE_UINT32);
	for (uint32_t i = 0; i < ranges.size(); ++i) {
		const uint32_t dynamic_offset = i * uniform_stride;
		vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        0, 1, &scene_set, 1, &dynamic_offset);
		vkCmdDrawIndexed(cb, ranges[i].count, 1, ranges[i].first, 0, 0);
	}
}

} // namespace

bool initialize() {
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	buildCylinder(vertices, indices);
	ranges[Cylinder] = { 0, uint32_t(indices.size()) };
	const uint32_t floor_vertex = uint32_t(vertices.size());
	ranges[Floor] = { uint32_t(indices.size()), 6 };
	vertices.insert(vertices.end(), {
		{ { -7, -1, -7 }, { 0, 1, 0 }, { 0, 0 } },
		{ { -7, -1,  7 }, { 0, 1, 0 }, { 0, 1 } },
		{ {  7, -1,  7 }, { 0, 1, 0 }, { 1, 1 } },
		{ {  7, -1, -7 }, { 0, 1, 0 }, { 1, 0 } },
	});
	for (uint32_t i : { 0u, 1u, 2u, 0u, 2u, 3u }) indices.push_back(floor_vertex + i);

	if (!assets.upload(vertices, indices, "pic.png")) {
		std::cerr << "Failed to upload cylinder geometry or pic.png\n";
		return false;
	}

	if (!shadow_map.create()) {
		std::cerr << "Failed to create shadow map\n";
		return false;
	}
	if (!createSceneResources()) {
		std::cerr << "Failed to create scene uniform buffer or descriptors\n";
		return false;
	}
	return createPipelines();
}

void shutdown() {
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
	if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(context.device, pipeline, nullptr);
	if (pipeline_layout != VK_NULL_HANDLE)
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorPool(context.device, scene_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, scene_layout, nullptr);
	if (uniform_buffer != VK_NULL_HANDLE)
		vmaDestroyBuffer(context.allocator, uniform_buffer, uniform_allocation);
	shadow_map.destroy();
	assets.destroy();
}

void update([[maybe_unused]] double time) {
	constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
	ImGui::SetNextWindowPos(ImVec2(16, 16), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(380, 285), ImGuiCond_FirstUseEver);
	if (ImGui::Begin("Shadow mapping - Lab 4") && ImGui::BeginTabBar("Controls")) {
		if (ImGui::BeginTabItem("Shadows")) {
			ImGui::SliderFloat("Sun azimuth", &light_azimuth, -180.0f, 180.0f, "%.0f deg", clamp);
			ImGui::SliderFloat("Sun ray elevation", &light_elevation, -90.0f, 90.0f, "%.0f deg", clamp);
			ImGui::SliderFloat("Coverage width", &shadow_coverage, 2.0f, 32.0f, "%.1f units", clamp);
			ImGui::SliderFloat("Depth bias", &shadow_bias, 0.0f, 8.0f, "%.2f", clamp);
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Camera")) {
			ImGui::SliderFloat3("Position", camera_position.data(), -20.0f, 20.0f, "%.2f");
			ImGui::SliderFloat3("Rotation", camera_rotation.data(), -180.0f, 180.0f, "%.0f deg");
			ImGui::RadioButton("Perspective", &projection_type, 0);
			ImGui::SameLine();
			ImGui::RadioButton("Orthographic", &projection_type, 1);
			if (projection_type == 0) {
				ImGui::SliderFloat("FOV", &fov_deg, 20.0f, 120.0f, "%.0f deg", clamp);
			} else {
				ImGui::SliderFloat("Ortho half-height", &ortho_height, 1.0f, 10.0f, "%.2f", clamp);
			}
			if (ImGui::Button("Reset camera")) {
				camera_position = initial_camera_position;
				camera_rotation = initial_camera_rotation;
				projection_type = 0;
				fov_deg = 48.0f;
				ortho_height = 3.0f;
			}
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Light")) {
			ImGui::SeparatorText("Directional light");
			ImGui::ColorEdit3("Light color", scene.light_color);
			ImGui::SliderFloat("Intensity", &scene.light_direction[3], 0.0f, 4.0f, "%.2f", clamp);
			ImGui::SeparatorText("Ambient light");
			ImGui::ColorEdit3("Ambient color", scene.ambient);
			ImGui::SliderFloat("Ambient intensity", &scene.ambient[3], 0.0f, 1.0f, "%.2f", clamp);
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Material")) {
			ImGui::TextUnformatted("Albedo: pic.png");
			ImGui::ColorEdit3("Specular color", scene.specular);
			ImGui::SliderFloat("Shininess", &scene.specular[3], 1.0f, 128.0f, "%.0f", clamp);
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Transform")) {
			ImGui::SliderFloat3("Object position", cylinder_transform.position, -3.0f, 3.0f);
			ImGui::SliderFloat3("Object rotation", cylinder_transform.rotation_deg, -180.0f, 180.0f, "%.0f deg");
			ImGui::SliderFloat3("Scale", cylinder_transform.scale_xyz, 0.1f, 3.0f, "%.2f", clamp);
			if (ImGui::Button("Reset transform")) cylinder_transform = Transform{};
			ImGui::EndTabItem();
		}
		ImGui::EndTabBar();
	}
	ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
	VkCommandBuffer cb = fd.command_buffer;
	if (cb == VK_NULL_HANDLE) {
		return;
	}

	vkResetCommandBuffer(cb, 0);

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(cb, &begin);

	// prepare() дождался предыдущего кадра. Оба прохода используют одни и те же матрицы.
	const bool ready = uploadSceneUniforms();
	if (ready) {
		shadow_map.begin(cb);
		vkCmdSetDepthBias(cb, shadow_bias, 0.0f, shadow_bias);
		drawScene(cb, shadow_pipeline, { ShadowMap::resolution, ShadowMap::resolution });
		shadow_map.end(cb);
	} else {
		std::cerr << "Failed to update scene uniforms\n";
	}

	// Render pass имеет два вложения: цвет (0) и глубина (1), оба очищаются
	VkClearValue clear_values[2]{};
	clear_values[0].color = { { 0.08f, 0.08f, 0.10f, 1.0f } };
	clear_values[1].depthStencil = { 1.0f, 0 };

	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(cb, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

	if (ready) drawScene(cb, pipeline, context.swapchain_extent);

	vkCmdEndRenderPass(cb);
	vkEndCommandBuffer(cb);
}

} // namespace application
