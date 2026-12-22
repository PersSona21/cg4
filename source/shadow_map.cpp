#include "shadow_map.hpp"

#include <array>
#include <iostream>

namespace application {

namespace {
using graphics::internal::context;

constexpr VkImageSubresourceRange depth_range = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };

VkFormat selectShadowFormat() {
	constexpr auto required = VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
	                          VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
	                          VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
	for (auto format : std::array{ VK_FORMAT_D16_UNORM, VK_FORMAT_D32_SFLOAT }) {
		VkFormatProperties3 features{ .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3 };
		VkFormatProperties2 properties{ .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &features };
		vkGetPhysicalDeviceFormatProperties2(context.physical_device, format, &properties);
		if ((features.optimalTilingFeatures & required) == required) return format;
	}
	return VK_FORMAT_UNDEFINED;
}

constexpr VkPipelineStageFlags depth_stages =
	VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;

void transition(VkCommandBuffer cb, VkImage image, VkImageLayout from, VkImageLayout to,
                VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                VkAccessFlags src_access, VkAccessFlags dst_access) {
	const VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = src_access, .dstAccessMask = dst_access,
		.oldLayout = from, .newLayout = to,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = image, .subresourceRange = depth_range,
	};
	vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}
} // namespace

bool ShadowMap::create() {
	format = selectShadowFormat();
	if (format == VK_FORMAT_UNDEFINED) {
		std::cerr << "No depth format supports shadow comparison sampling\n";
		return false;
	}
	const VkImageCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D, .format = format, .extent = { resolution, resolution, 1 },
		.mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo memory = { .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE };
	if (vmaCreateImage(context.allocator, &info, &memory, &image, &allocation, nullptr) != VK_SUCCESS) return false;

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format,
		.subresourceRange = depth_range,
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &view) != VK_SUCCESS) return false;

	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.compareEnable = VK_TRUE, .compareOp = VK_COMPARE_OP_LESS,
	};
	return vkCreateSampler(context.device, &sampler_info, nullptr, &sampler) == VK_SUCCESS;
}

void ShadowMap::begin(VkCommandBuffer cb) const {
	// Карта очищается в начале каждого кадра, её старое содержимое можно отбросить.
	transition(cb, image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
	           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, depth_stages, VK_ACCESS_SHADER_READ_BIT,
	           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
	const VkRenderingAttachmentInfo depth = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = view, .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = { .depthStencil = { 1.0f, 0 } },
	};
	const VkRenderingInfo rendering = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = { .extent = { resolution, resolution } }, .layerCount = 1,
		.pDepthAttachment = &depth,
	};
	vkCmdBeginRendering(cb, &rendering);
}

void ShadowMap::end(VkCommandBuffer cb) const {
	vkCmdEndRendering(cb);
	transition(cb, image, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
	           depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
}

void ShadowMap::destroy() {
	vkDestroySampler(context.device, sampler, nullptr);
	vkDestroyImageView(context.device, view, nullptr);
	vmaDestroyImage(context.allocator, image, allocation);
}

} // namespace application
