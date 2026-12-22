#pragma once

#include "graphics_internal.hpp"

namespace application {

struct ShadowMap {
	static constexpr uint32_t resolution = 2048;

	VkFormat format = VK_FORMAT_UNDEFINED;
	VkImage image{};
	VmaAllocation allocation{};
	VkImageView view{};
	VkSampler sampler{};

	bool create();
	void begin(VkCommandBuffer cb) const;
	void end(VkCommandBuffer cb) const;
	void destroy();
};

} // namespace application
