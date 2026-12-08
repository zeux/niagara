#include "common.h"

#include "device.h"
#include "resources.h"
#include "textures.h"
#include "shaders.h"
#include "swapchain.h"
#include "fileutils.h"

#include "config.h"
#include "math.h"
#include "scene.h"
#include "scenert.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <vector>

#include <GLFW/glfw3.h>

#ifdef _WIN32
#include <Windows.h>
#else
#include <unistd.h>
#endif

bool meshShadingEnabled = true;
bool cullingEnabled = true;
bool lodEnabled = true;
bool occlusionEnabled = true;
bool clusterOcclusionEnabled = true;
bool taskShadingEnabled = false; // disabled to have good performance on AMD HW
bool shadowsEnabled = true;
bool shadowblurEnabled = true;
bool shadowCheckerboard = false;
int shadowQuality = 1;
bool animationEnabled = false;
int debugGuiMode = 1;
int debugLodStep = 0;
bool debugSleep = false;

bool reloadShaders = false;
uint32_t reloadShadersColor = 0xffffffff;
double reloadShadersTimer = 0;
Camera* persistedCamera = NULL;
std::string persistedCameraPath;

VkSemaphore createSemaphore(VkDevice device)
{
	VkSemaphoreCreateInfo createInfo = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };

	VkSemaphore semaphore = 0;
	VK_CHECK(vkCreateSemaphore(device, &createInfo, 0, &semaphore));

	return semaphore;
}

VkFence createFence(VkDevice device)
{
	VkFenceCreateInfo createInfo = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };

	VkFence fence = 0;
	VK_CHECK(vkCreateFence(device, &createInfo, 0, &fence));

	return fence;
}

VkCommandPool createCommandPool(VkDevice device, uint32_t familyIndex)
{
	VkCommandPoolCreateInfo createInfo = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
	createInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
	createInfo.queueFamilyIndex = familyIndex;

	VkCommandPool commandPool = 0;
	VK_CHECK(vkCreateCommandPool(device, &createInfo, 0, &commandPool));

	return commandPool;
}

VkQueryPool createQueryPool(VkDevice device, uint32_t queryCount, VkQueryType queryType)
{
	VkQueryPoolCreateInfo createInfo = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
	createInfo.queryType = queryType;
	createInfo.queryCount = queryCount;

	if (queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS)
	{
		createInfo.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT;
	}

	VkQueryPool queryPool = 0;
	VK_CHECK(vkCreateQueryPool(device, &createInfo, 0, &queryPool));

	return queryPool;
}

struct FrameDescriptors
{
	VkDevice device;
	void* descriptorHeap;
	size_t descriptorSize;

	uint32_t descriptorOffset;
	uint32_t descriptorOffsetEnd;
};

#if VK_EXT_descriptor_heap
static uint32_t pushDescriptorHeap(FrameDescriptors& framedesc, const Program& program, const DescriptorInfo* descriptors)
{
	assert(framedesc.descriptorOffset + program.pushDescriptorCount <= framedesc.descriptorOffsetEnd);

	uint32_t result = framedesc.descriptorOffset;

	for (int i = 0; i < 32; ++i)
		if (program.resourceMask & (1 << i))
		{
			const DescriptorInfo& info = descriptors[i];

			char descriptor[128];

			switch (program.resourceTypes[i])
			{
			case VK_DESCRIPTOR_TYPE_SAMPLER:
			{
				// mapped via constant offsets (statically)
				continue;
			}
			case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
			case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
			{
				const Image* image = static_cast<const Image*>(info.resource);
				assert(image);
				uint32_t mipLevel = (info.resourceMip < 0) ? 0 : uint32_t(info.resourceMip);
				uint32_t levelCount = (info.resourceMip < 0) ? VK_REMAINING_MIP_LEVELS : 1;
				getDescriptor(framedesc.device, image->image, image->format, mipLevel, levelCount, program.resourceTypes[i], descriptor, framedesc.descriptorSize);
				break;
			}

			case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
			case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
			{
				const Buffer* buffer = static_cast<const Buffer*>(info.resource);
				assert(buffer);
				getDescriptor(framedesc.device, buffer->address, buffer->size, program.resourceTypes[i], descriptor, framedesc.descriptorSize);
				break;
			}

			case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
			{
				VkAccelerationStructureDeviceAddressInfoKHR addressInfo = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR };
				addressInfo.accelerationStructure = info.accelerationStructure;
				VkDeviceAddress address = vkGetAccelerationStructureDeviceAddressKHR(framedesc.device, &addressInfo);
				getDescriptor(framedesc.device, address, 0, program.resourceTypes[i], descriptor, framedesc.descriptorSize);
				break;
			}
			default:
				assert(!"Unsupported descriptor type");
			}

			memcpy(static_cast<char*>(framedesc.descriptorHeap) + framedesc.descriptorOffset * framedesc.descriptorSize, descriptor, framedesc.descriptorSize);
			framedesc.descriptorOffset++;
		}

	return result;
}
#endif

template <typename PushConstants>
void pushConstants(VkCommandBuffer commandBuffer, FrameDescriptors& framedesc, const Program& program, const PushConstants& constants)
{
	assert(program.pushConstantSize == sizeof(constants));

	if (program.descriptorSize)
	{
#if VK_EXT_descriptor_heap
		VkPushDataInfoEXT pushDataInfo = { VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT };
		pushDataInfo.data.address = &constants;
		pushDataInfo.data.size = sizeof(constants);

		vkCmdPushDataEXT(commandBuffer, &pushDataInfo);
#endif
	}
	else
		vkCmdPushConstants(commandBuffer, program.layout, program.pushConstantStages, 0, sizeof(constants), &constants);
}

template <size_t PushDescriptors>
void pushDescriptors(VkCommandBuffer commandBuffer, FrameDescriptors& framedesc, const Program& program, const DescriptorInfo (&descriptors)[PushDescriptors])
{
	assert(program.pushDescriptorCount == PushDescriptors);

	if (program.descriptorSize)
	{
#if VK_EXT_descriptor_heap
		uint32_t descriptorOffset = pushDescriptorHeap(framedesc, program, descriptors);

		VkPushDataInfoEXT pushDataInfo = { VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT };
		pushDataInfo.offset = program.pushConstantSize;
		pushDataInfo.data.address = &descriptorOffset;
		pushDataInfo.data.size = sizeof(descriptorOffset);

		vkCmdPushDataEXT(commandBuffer, &pushDataInfo);
#endif
	}
	else
		vkCmdPushDescriptorSetWithTemplate(commandBuffer, program.updateTemplate, program.layout, 0, descriptors);
}

template <typename PushConstants, size_t PushDescriptors>
void dispatch(VkCommandBuffer commandBuffer, FrameDescriptors& framedesc, const Program& program, uint32_t threadCountX, uint32_t threadCountY, const PushConstants& constants, const DescriptorInfo (&descriptors)[PushDescriptors])
{
	assert(program.pushConstantSize == sizeof(constants));
	assert(program.pushDescriptorCount == PushDescriptors);

	pushConstants(commandBuffer, framedesc, program, constants);

	if (program.pushDescriptorCount)
		pushDescriptors(commandBuffer, framedesc, program, descriptors);

	vkCmdDispatch(commandBuffer, getGroupCount(threadCountX, program.localSizeX), getGroupCount(threadCountY, program.localSizeY), 1);
}

struct MeshDrawCommand
{
	uint32_t drawId;
	VkDrawIndexedIndirectCommand indirect; // 5 uint32_t
};

struct MeshTaskCommand
{
	uint32_t drawId;
	uint32_t taskOffset;
	uint32_t taskCount;
	uint32_t lateDrawVisibility;
	uint32_t meshletVisibilityOffset;
};

struct alignas(16) CullData
{
	mat4 view;

	float P00, P11, znear, zfar;       // symmetric projection parameters
	float frustum[4];                  // data for left/right/top/bottom frustum planes
	float lodTarget;                   // lod target error at z=1
	float pyramidWidth, pyramidHeight; // depth pyramid size in texels

	uint32_t drawCount;

	int cullingEnabled;
	int lodEnabled;
	int occlusionEnabled;
	int clusterOcclusionEnabled;
	int clusterBackfaceEnabled;

	uint32_t postPass;
};

struct alignas(16) Globals
{
	mat4 projection;
	CullData cullData;
	float screenWidth, screenHeight;
};

struct alignas(16) ShadowData
{
	vec3 sunDirection;
	float sunJitter;

	mat4 inverseViewProjection;

	vec2 imageSize;
	unsigned int checkerboard;
};

struct alignas(16) ShadeData
{
	vec3 cameraPosition;
	float pad0;
	vec3 sunDirection;
	int shadowsEnabled;

	mat4 inverseViewProjection;

	vec2 imageSize;
};

struct alignas(16) BloomData
{
	vec2 imageSize;
	int pass;
	float radius;
};

struct alignas(16) TextData
{
	int offsetX, offsetY;
	int scale;
	unsigned int color;

	char data[112];
};

DescriptorInfo::DescriptorInfo(const struct Buffer& buffer)
    : DescriptorInfo(buffer.buffer)
{
	resource = &buffer;
}

DescriptorInfo::DescriptorInfo(const struct Image& image)
    : DescriptorInfo(image.imageView)
{
	resource = &image;
}

DescriptorInfo::DescriptorInfo(const struct Image& image, VkImageView mipView, int mipIndex)
    : DescriptorInfo(mipView)
{
	resource = &image;
	resourceMip = mipIndex;
}

void errorCallback(int error_code, const char* description)
{
	fprintf(stderr, "GLFW ERROR (%d): %s\n", error_code, description);
}

void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods)
{
	if (action == GLFW_PRESS)
	{
		if (key == GLFW_KEY_M)
		{
			meshShadingEnabled = !meshShadingEnabled;
		}
		if (key == GLFW_KEY_C)
		{
			cullingEnabled = !cullingEnabled;
		}
		if (key == GLFW_KEY_O)
		{
			occlusionEnabled = !occlusionEnabled;
		}
		if (key == GLFW_KEY_K)
		{
			clusterOcclusionEnabled = !clusterOcclusionEnabled;
		}
		if (key == GLFW_KEY_L)
		{
			lodEnabled = !lodEnabled;
		}
		if (key == GLFW_KEY_T)
		{
			taskShadingEnabled = !taskShadingEnabled;
		}
		if (key == GLFW_KEY_F)
		{
			shadowsEnabled = !shadowsEnabled;
		}
		if (key == GLFW_KEY_B)
		{
			shadowblurEnabled = !shadowblurEnabled;
		}
		if (key == GLFW_KEY_X)
		{
			shadowCheckerboard = !shadowCheckerboard;
		}
		if (key == GLFW_KEY_Q)
		{
			shadowQuality = 1 - shadowQuality;
		}
		if (key >= GLFW_KEY_0 && key <= GLFW_KEY_9)
		{
			debugLodStep = key - GLFW_KEY_0;
		}
		if (key == GLFW_KEY_R)
		{
			reloadShaders = !reloadShaders;
			reloadShadersTimer = 0;
		}
		if (key == GLFW_KEY_G)
		{
			debugGuiMode++;
		}
		if (key == GLFW_KEY_P && persistedCamera && !persistedCameraPath.empty())
		{
			if (saveSceneCamera(persistedCameraPath.c_str(), *persistedCamera))
				printf("Saved camera to %s\n", persistedCameraPath.c_str());
			else
				printf("Error: camera %s failed to save\n", persistedCameraPath.c_str());
		}
		if (key == GLFW_KEY_SPACE)
		{
			animationEnabled = !animationEnabled;
		}
		if (key == GLFW_KEY_Z)
		{
			debugSleep = !debugSleep;
		}
		if (key == GLFW_KEY_ESCAPE)
		{
			glfwSetWindowShouldClose(window, true);
		}
	}
}

void mouseCallback(GLFWwindow* window, int button, int action, int mods)
{
	if (action == GLFW_PRESS && button == GLFW_MOUSE_BUTTON_RIGHT)
	{
		glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
		glfwSetCursorPos(window, 0, 0);
	}
	else if (action == GLFW_RELEASE && button == GLFW_MOUSE_BUTTON_RIGHT)
	{
		glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
	}
}

mat4 perspectiveProjection(float fovY, float aspectWbyH, float zNear)
{
	float f = 1.0f / tanf(fovY / 2.0f);
	return mat4(
	    f / aspectWbyH, 0.0f, 0.0f, 0.0f,
	    0.0f, f, 0.0f, 0.0f,
	    0.0f, 0.0f, 0.0f, 1.0f,
	    0.0f, 0.0f, zNear, 0.0f);
}

vec4 normalizePlane(vec4 p)
{
	return p / length(vec3(p));
}

uint32_t previousPow2(uint32_t v)
{
	uint32_t r = 1;

	while (r * 2 < v)
		r *= 2;

	return r;
}

struct pcg32_random_t
{
	uint64_t state;
	uint64_t inc;
};

#define PCG32_INITIALIZER \
	{ \
		0x853c49e6748fea9bULL, 0xda3e39cb94b95bdbULL \
	}

uint32_t pcg32_random_r(pcg32_random_t* rng)
{
	uint64_t oldstate = rng->state;
	// Advance internal state
	rng->state = oldstate * 6364136223846793005ULL + (rng->inc | 1);
	// Calculate output function (XSH RR), uses old state for max ILP
	uint32_t xorshifted = uint32_t(((oldstate >> 18u) ^ oldstate) >> 27u);
	uint32_t rot = oldstate >> 59u;
	return (xorshifted >> rot) | (xorshifted << ((32 - rot) & 31));
}

pcg32_random_t rngstate = PCG32_INITIALIZER;

double rand01()
{
	return pcg32_random_r(&rngstate) / double(1ull << 32);
}

uint32_t rand32()
{
	return pcg32_random_r(&rngstate);
}

int main(int argc, const char** argv)
{
	if (argc < 2)
	{
		printf("Usage: %s [mesh list]\n", argv[0]);
		return 1;
	}

	VK_CHECK(volkInitialize());

#ifdef __linux
	// If both Wayland & X11 are supported, GLFW will default to Wayland; ask it for X11 if we can't use Wayland extension (when launched via RenderDoc)
	if (!isInstanceExtensionSupported("VK_KHR_wayland_surface"))
		glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_X11);
#endif

	glfwInitVulkanLoader(vkGetInstanceProcAddr); // used for glfwCreateWindowSurface
	glfwSetErrorCallback(errorCallback);

	int rc = glfwInit();
	assert(rc);

	glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

	VkInstance instance = createInstance();
	if (!instance)
		return -1;

	volkLoadInstanceOnly(instance);

	VkDebugUtilsMessengerEXT debugCallback = registerDebugCallback(instance);

	VkPhysicalDevice physicalDevices[16];
	uint32_t physicalDeviceCount = sizeof(physicalDevices) / sizeof(physicalDevices[0]);
	VK_CHECK(vkEnumeratePhysicalDevices(instance, &physicalDeviceCount, physicalDevices));

	VkPhysicalDevice physicalDevice = pickPhysicalDevice(physicalDevices, physicalDeviceCount);
	if (!physicalDevice)
	{
		if (debugCallback)
			vkDestroyDebugUtilsMessengerEXT(instance, debugCallback, 0);
		vkDestroyInstance(instance, 0);
		return -1;
	}

	uint32_t extensionCount = 0;
	VK_CHECK(vkEnumerateDeviceExtensionProperties(physicalDevice, 0, &extensionCount, 0));

	std::vector<VkExtensionProperties> extensions(extensionCount);
	VK_CHECK(vkEnumerateDeviceExtensionProperties(physicalDevice, 0, &extensionCount, extensions.data()));

	bool meshShadingSupported = false;
	bool meshShaderQueriesSupported = false;
	bool raytracingSupported = false;
	bool clusterrtSupported = false;
	bool descheapSupported = false;
	bool ommSupported = false;
	bool unifiedlayoutsSupported = false;

	for (auto& ext : extensions)
	{
		meshShadingSupported = meshShadingSupported || strcmp(ext.extensionName, VK_EXT_MESH_SHADER_EXTENSION_NAME) == 0;
		raytracingSupported = raytracingSupported || strcmp(ext.extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME) == 0;
		unifiedlayoutsSupported = unifiedlayoutsSupported || strcmp(ext.extensionName, "VK_KHR_unified_image_layouts") == 0;

#ifdef VK_NV_cluster_acceleration_structure
		clusterrtSupported = clusterrtSupported || strcmp(ext.extensionName, VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME) == 0;
#endif

#ifdef VK_EXT_descriptor_heap
		descheapSupported = descheapSupported || strcmp(ext.extensionName, VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME) == 0;
#endif

#ifdef VK_KHR_opacity_micromap
		ommSupported = ommSupported || strcmp(ext.extensionName, VK_KHR_OPACITY_MICROMAP_EXTENSION_NAME) == 0;
#endif
	}

	if (getenv("DESCHEAP"))
		descheapSupported &= atoi(getenv("DESCHEAP")) != 0;

	if (descheapSupported && CONFIG_GPUVAL)
	{
		descheapSupported = false;
		printf("WARNING: EXT_descriptor_heap support code is disabled since it makes GPU AV less effective\n");
	}

	if (!unifiedlayoutsSupported)
		printf("WARNING: KHR_unified_image_layouts is not supported; barrier setup may be inefficient\n");

	if (descheapSupported)
		printf("WARNING: EXT_descriptor_heap support code is being used\n");

	if (meshShadingSupported)
	{
		VkPhysicalDeviceMeshShaderFeaturesEXT featuresMesh = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT };
		VkPhysicalDeviceFeatures2 features = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
		features.pNext = &featuresMesh;

		vkGetPhysicalDeviceFeatures2(physicalDevice, &features);

		meshShaderQueriesSupported = featuresMesh.meshShaderQueries;

		if (!meshShaderQueriesSupported)
			printf("WARNING: EXT_mesh_shader support is incomplete; disabling mesh shader queries\n");
	}

	VkPhysicalDeviceVulkan12Features featuresCore12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
	VkPhysicalDeviceFeatures2 featuresCore = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
	featuresCore.pNext = &featuresCore12;

	vkGetPhysicalDeviceFeatures2(physicalDevice, &featuresCore);

	bool pipelineQueriesSupported = featuresCore.features.pipelineStatisticsQuery;
	bool samplerMinmaxSupported = featuresCore12.samplerFilterMinmax;

	if (!pipelineQueriesSupported)
		printf("WARNING: pipeline queries are not supported; disabling triangle count queries\n");

	if (!samplerMinmaxSupported)
		printf("WARNING: min reduction samplers are not supported; occlusion culling will be less efficient\n");

	meshShadingEnabled = meshShadingSupported;

	VkPhysicalDeviceProperties2 props2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };

#if VK_EXT_descriptor_heap
	VkPhysicalDeviceDescriptorHeapPropertiesEXT descheapProperties = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT };
	if (descheapSupported)
		props2.pNext = &descheapProperties;
#endif

	vkGetPhysicalDeviceProperties2(physicalDevice, &props2);

#if VK_EXT_descriptor_heap
	size_t resourceDescriptorSize = std::max(descheapProperties.imageDescriptorSize, descheapProperties.bufferDescriptorSize);
	resourceDescriptorSize = std::max(resourceDescriptorSize, size_t(descheapProperties.samplerDescriptorSize)); // samplerhack
#else
	size_t resourceDescriptorSize = 0;
#endif

	VkPhysicalDeviceProperties props = props2.properties;
	assert(props.limits.timestampComputeAndGraphics);

	uint32_t familyIndex = getGraphicsFamilyIndex(physicalDevice);
	assert(familyIndex != VK_QUEUE_FAMILY_IGNORED);

	VkDevice device = createDevice(instance, physicalDevice, familyIndex, meshShadingSupported, meshShaderQueriesSupported, pipelineQueriesSupported, samplerMinmaxSupported, raytracingSupported, clusterrtSupported, descheapSupported, ommSupported);
	assert(device);

	volkLoadDevice(device);

	VkSemaphore acquireSemaphores[MAX_FRAMES] = {};
	VkFence frameFences[MAX_FRAMES] = {};

	for (int i = 0; i < MAX_FRAMES; ++i)
	{
		acquireSemaphores[i] = createSemaphore(device);
		frameFences[i] = createFence(device);
		assert(acquireSemaphores[i] && frameFences[i]);
	}

	VkQueue queue = 0;
	vkGetDeviceQueue(device, familyIndex, 0, &queue);

	VkSampler textureSampler = createSampler(device, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT);
	VkSampler filterSampler = createSampler(device, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
	VkFilter depthFilter = samplerMinmaxSupported ? VK_FILTER_LINEAR : VK_FILTER_NEAREST; // without min reduction we dilate depth pyramid instead
	VkSamplerReductionMode depthReduction = samplerMinmaxSupported ? VK_SAMPLER_REDUCTION_MODE_MIN : VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
	VkSampler depthSampler = createSampler(device, depthFilter, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, depthReduction);

	VkFormat depthFormat = VK_FORMAT_D32_SFLOAT;

	static const size_t gbufferCount = 2;
	const VkFormat gbufferFormats[gbufferCount] = {
		VK_FORMAT_R8G8B8A8_UNORM,
		VK_FORMAT_A2B10G10R10_UNORM_PACK32,
	};

	VkPipelineRenderingCreateInfo gbufferInfo = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
	gbufferInfo.colorAttachmentCount = gbufferCount;
	gbufferInfo.pColorAttachmentFormats = gbufferFormats;
	gbufferInfo.depthAttachmentFormat = depthFormat;

	ShaderSet shaders;
	bool rcs = loadShaders(shaders, argv[0], "spirv/");
	assert(rcs);

	if (ommSupported && !shaders.find("shadowomm.comp"))
	{
		printf("WARNING: OMM shaders are missing; disabling OMM support\n");
		ommSupported = false;
	}

	VkDescriptorSetLayout textureSetLayout = createDescriptorArrayLayout(device);

	VkPipelineCache pipelineCache = 0;

	Program debugtextProgram = createProgram(device, VK_PIPELINE_BIND_POINT_COMPUTE, { &shaders["debugtext.comp"] }, sizeof(TextData), resourceDescriptorSize);

	Program drawcullProgram = createProgram(device, VK_PIPELINE_BIND_POINT_COMPUTE, { &shaders["drawcull.comp"] }, sizeof(CullData), resourceDescriptorSize);
	Program tasksubmitProgram = createProgram(device, VK_PIPELINE_BIND_POINT_COMPUTE, { &shaders["tasksubmit.comp"] }, 0, resourceDescriptorSize);
	Program clustersubmitProgram = createProgram(device, VK_PIPELINE_BIND_POINT_COMPUTE, { &shaders["clustersubmit.comp"] }, 0, resourceDescriptorSize);
	Program clustercullProgram = createProgram(device, VK_PIPELINE_BIND_POINT_COMPUTE, { &shaders["clustercull.comp"] }, sizeof(CullData), resourceDescriptorSize);
	Program depthreduceProgram = createProgram(device, VK_PIPELINE_BIND_POINT_COMPUTE, { &shaders["depthreduce.comp"] }, sizeof(vec4), resourceDescriptorSize);
	Program meshProgram = createProgram(device, VK_PIPELINE_BIND_POINT_GRAPHICS, { &shaders["mesh.vert"], &shaders["mesh.frag"] }, sizeof(Globals), resourceDescriptorSize, textureSetLayout);

	Program meshtaskProgram = {};
	Program clusterProgram = {};
	if (meshShadingSupported)
	{
		meshtaskProgram = createProgram(device, VK_PIPELINE_BIND_POINT_GRAPHICS, { &shaders["meshlet.task"], &shaders["meshlet.mesh"], &shaders["mesh.frag"] }, sizeof(Globals), resourceDescriptorSize, textureSetLayout);
		clusterProgram = createProgram(device, VK_PIPELINE_BIND_POINT_GRAPHICS, { &shaders["meshlet.mesh"], &shaders["mesh.frag"] }, sizeof(Globals), resourceDescriptorSize, textureSetLayout);
	}

	Program bloomProgram = createProgram(device, VK_PIPELINE_BIND_POINT_COMPUTE, { &shaders["bloom.comp"] }, sizeof(BloomData), resourceDescriptorSize);
	Program finalProgram = createProgram(device, VK_PIPELINE_BIND_POINT_COMPUTE, { &shaders["final.comp"] }, sizeof(ShadeData), resourceDescriptorSize);

	Program shadowProgram = {};
	Program shadowfillProgram = {};
	Program shadowblurProgram = {};
	if (raytracingSupported)
	{
		shadowProgram = createProgram(device, VK_PIPELINE_BIND_POINT_COMPUTE, { &shaders[ommSupported ? "shadowomm.comp" : "shadow.comp"] }, sizeof(ShadowData), resourceDescriptorSize, textureSetLayout);
		shadowfillProgram = createProgram(device, VK_PIPELINE_BIND_POINT_COMPUTE, { &shaders["shadowfill.comp"] }, sizeof(vec4), resourceDescriptorSize);
		shadowblurProgram = createProgram(device, VK_PIPELINE_BIND_POINT_COMPUTE, { &shaders["shadowblur.comp"] }, sizeof(vec4), resourceDescriptorSize);
	}

	VkPipeline debugtextPipeline = 0;
	VkPipeline drawcullPipeline = 0;
	VkPipeline drawculllatePipeline = 0;
	VkPipeline taskcullPipeline = 0;
	VkPipeline taskculllatePipeline = 0;
	VkPipeline tasksubmitPipeline = 0;
	VkPipeline clustersubmitPipeline = 0;
	VkPipeline clustercullPipeline = 0;
	VkPipeline clusterculllatePipeline = 0;
	VkPipeline depthreducePipeline = 0;
	VkPipeline meshPipeline = 0;
	VkPipeline meshpostPipeline = 0;
	VkPipeline meshtaskPipeline = 0;
	VkPipeline meshtasklatePipeline = 0;
	VkPipeline meshtaskpostPipeline = 0;
	VkPipeline clusterPipeline = 0;
	VkPipeline clusterpostPipeline = 0;
	VkPipeline blitPipeline = 0;
	VkPipeline bloomPipeline = 0;
	VkPipeline finalPipeline = 0;
	VkPipeline shadowlqPipeline = 0;
	VkPipeline shadowhqPipeline = 0;
	VkPipeline shadowfillPipeline = 0;
	VkPipeline shadowblurPipeline = 0;

	std::vector<VkPipeline> pipelines;

	auto createPipelines = [&]()
	{
		auto replace = [&](VkPipeline& pipeline, VkPipeline newPipeline)
		{
			if (pipeline)
				vkDestroyPipeline(device, pipeline, 0);
			assert(newPipeline);
			pipeline = newPipeline;
			pipelines.push_back(newPipeline);
		};

		pipelines.clear();

		replace(debugtextPipeline, createComputePipeline(device, pipelineCache, debugtextProgram));

		replace(drawcullPipeline, createComputePipeline(device, pipelineCache, drawcullProgram, { /* LATE= */ false, /* TASK= */ false }));
		replace(drawculllatePipeline, createComputePipeline(device, pipelineCache, drawcullProgram, { /* LATE= */ true, /* TASK= */ false }));
		replace(taskcullPipeline, createComputePipeline(device, pipelineCache, drawcullProgram, { /* LATE= */ false, /* TASK= */ true }));
		replace(taskculllatePipeline, createComputePipeline(device, pipelineCache, drawcullProgram, { /* LATE= */ true, /* TASK= */ true }));

		replace(tasksubmitPipeline, createComputePipeline(device, pipelineCache, tasksubmitProgram));
		replace(clustersubmitPipeline, createComputePipeline(device, pipelineCache, clustersubmitProgram));

		replace(clustercullPipeline, createComputePipeline(device, pipelineCache, clustercullProgram, { /* LATE= */ false }));
		replace(clusterculllatePipeline, createComputePipeline(device, pipelineCache, clustercullProgram, { /* LATE= */ true }));

		replace(depthreducePipeline, createComputePipeline(device, pipelineCache, depthreduceProgram, { /* DILATE= */ !samplerMinmaxSupported }));

		replace(meshPipeline, createGraphicsPipeline(device, pipelineCache, gbufferInfo, meshProgram));
		replace(meshpostPipeline, createGraphicsPipeline(device, pipelineCache, gbufferInfo, meshProgram, { /* LATE= */ false, /* TASK= */ false, /* POST= */ 1 }));

		if (meshShadingSupported)
		{
			replace(meshtaskPipeline, createGraphicsPipeline(device, pipelineCache, gbufferInfo, meshtaskProgram, { /* LATE= */ false, /* TASK= */ true }));
			replace(meshtasklatePipeline, createGraphicsPipeline(device, pipelineCache, gbufferInfo, meshtaskProgram, { /* LATE= */ true, /* TASK= */ true }));
			replace(meshtaskpostPipeline, createGraphicsPipeline(device, pipelineCache, gbufferInfo, meshtaskProgram, { /* LATE= */ true, /* TASK= */ true, /* POST= */ 1 }));

			replace(clusterPipeline, createGraphicsPipeline(device, pipelineCache, gbufferInfo, clusterProgram, { /* LATE= */ false, /* TASK= */ false }));
			replace(clusterpostPipeline, createGraphicsPipeline(device, pipelineCache, gbufferInfo, clusterProgram, { /* LATE= */ false, /* TASK= */ false, /* POST= */ 1 }));
		}

		replace(bloomPipeline, createComputePipeline(device, pipelineCache, bloomProgram));
		replace(finalPipeline, createComputePipeline(device, pipelineCache, finalProgram));

		if (raytracingSupported)
		{
			replace(shadowlqPipeline, createComputePipeline(device, pipelineCache, shadowProgram, { /* QUALITY= */ 0 }));
			replace(shadowhqPipeline, createComputePipeline(device, pipelineCache, shadowProgram, { /* QUALITY= */ 1 }));
			replace(shadowfillPipeline, createComputePipeline(device, pipelineCache, shadowfillProgram));
			replace(shadowblurPipeline, createComputePipeline(device, pipelineCache, shadowblurProgram));
		}
	};

	createPipelines();

	VkQueryPool queryPoolsTimestamp[MAX_FRAMES] = {};
	VkQueryPool queryPoolsPipeline[MAX_FRAMES] = {};
	VkQueryPool queryPoolsMesh[MAX_FRAMES] = {};

	for (int i = 0; i < MAX_FRAMES; ++i)
	{
		queryPoolsTimestamp[i] = createQueryPool(device, 128, VK_QUERY_TYPE_TIMESTAMP);
		if (pipelineQueriesSupported)
			queryPoolsPipeline[i] = createQueryPool(device, 4, VK_QUERY_TYPE_PIPELINE_STATISTICS);
		if (meshShaderQueriesSupported)
			queryPoolsMesh[i] = createQueryPool(device, 4, VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT);
		assert(queryPoolsTimestamp[i] && (!pipelineQueriesSupported || queryPoolsPipeline[i]) && (!meshShaderQueriesSupported || queryPoolsMesh[i]));
	}

	VkCommandPool commandPools[MAX_FRAMES] = {};
	VkCommandBuffer commandBuffers[MAX_FRAMES] = {};

	for (int i = 0; i < MAX_FRAMES; ++i)
	{
		commandPools[i] = createCommandPool(device, familyIndex);
		assert(commandPools[i]);

		VkCommandBufferAllocateInfo allocateInfo = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
		allocateInfo.commandPool = commandPools[i];
		allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		allocateInfo.commandBufferCount = 1;

		VK_CHECK(vkAllocateCommandBuffers(device, &allocateInfo, &commandBuffers[i]));
	}

	VkPhysicalDeviceMemoryProperties memoryProperties;
	vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryProperties);

#if VK_EXT_descriptor_heap
	Buffer resourceHeap = {};
	Buffer samplerHeap = {};

	if (descheapSupported)
	{
		size_t resourceDescriptorCount = DESCRIPTOR_LIMIT + MAX_FRAMES * DESCRIPTOR_LIMIT_FRAME;

		createBuffer(resourceHeap, device, memoryProperties, resourceDescriptorCount * resourceDescriptorSize + descheapProperties.minResourceHeapReservedRange, VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
		createBuffer(samplerHeap, device, memoryProperties, DESCRIPTOR_LIMIT_SAMPLERS * descheapProperties.samplerDescriptorSize + descheapProperties.minSamplerHeapReservedRange, VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

		// fill sampler[0] with texture sampler and sampler[1] with depth sampler
		size_t samplerDescriptorSize = resourceDescriptorSize; // samplerhack
		getDescriptor(device, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
		    static_cast<char*>(samplerHeap.data) + 0 * samplerDescriptorSize, descheapProperties.samplerDescriptorSize);
		getDescriptor(device, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
		    static_cast<char*>(samplerHeap.data) + 1 * samplerDescriptorSize, descheapProperties.samplerDescriptorSize);
		getDescriptor(device, depthFilter, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, depthReduction,
		    static_cast<char*>(samplerHeap.data) + 2 * samplerDescriptorSize, descheapProperties.samplerDescriptorSize);
	}
#endif

	Buffer scratch = {};
	createBuffer(scratch, device, memoryProperties, 128 * 1024 * 1024, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

	Geometry geometry;
	std::vector<Material> materials;
	std::vector<MeshDraw> draws;
	std::vector<Light> lights;
	std::vector<Animation> animations;
	std::vector<Keyframe> keyframes;
	std::vector<std::string> texturePaths;

	// material index 0 is always dummy
	materials.resize(1);
	materials[0].diffuseFactor = vec4(1);

	Camera camera;
	camera.position = { 0.0f, 0.0f, 0.0f };
	camera.orientation = { 0.0f, 0.0f, 0.0f, 1.0f };
	camera.fovY = glm::radians(70.f);
	camera.znear = 0.1f;
	persistedCamera = NULL;
	persistedCameraPath.clear();

	vec3 sunDirection = normalize(vec3(1.0f, 1.0f, 1.0f));

	bool sceneMode = false;
	bool clrtMode = getenv("CLRT") && atoi(getenv("CLRT"));
	bool compressed = !getenv("COMPRESSED") || atoi(getenv("COMPRESSED")); // enabled by default
	bool verbose = getenv("VERBOSE") && atoi(getenv("VERBOSE"));
	int ommStates = getenv("OMM") ? atoi(getenv("OMM")) : 4; // enabled by default

	if (clrtMode && !clusterrtSupported)
	{
		printf("Error: CLRT mode requires VK_NV_cluster_acceleration_structure\n");
		return 1;
	}

	if (argc == 2)
	{
		const char* ext = strrchr(argv[1], '.');
		if (ext && (strcmp(ext, ".gltf") == 0 || strcmp(ext, ".glb") == 0))
		{
			std::string cachePath = std::string(argv[1]) + ".cache";
			std::string cameraPath = std::string(argv[1]) + ".camera";

			uint64_t hashMeta = hashFileMeta(argv[1]);

			double sceneTimer = glfwGetTime();

			if (!loadSceneCache(cachePath.c_str(), geometry, materials, draws, lights, texturePaths, animations, keyframes, camera, sunDirection, hashMeta, clrtMode, ommStates))
			{
				printf("Loading scene from %s\n", argv[1]);
				if (!loadScene(geometry, materials, draws, lights, texturePaths, animations, keyframes, camera, sunDirection, argv[1], clrtMode))
				{
					printf("Error: scene %s failed to load\n", argv[1]);
					return 1;
				}

				if (ommStates > 0)
				{
					int ommMip = getenv("OMMMIP") ? atoi(getenv("OMMMIP")) : 1;
					buildSceneOmm(geometry, materials, draws, texturePaths, ommStates, ommMip, clrtMode);
				}

				if (!saveSceneCache(cachePath.c_str(), geometry, materials, draws, lights, texturePaths, animations, keyframes, camera, sunDirection, hashMeta, clrtMode, compressed, verbose))
				{
					printf("Error: scene cache %s failed to save\n", cachePath.c_str());
					return 1;
				}
			}
			else
			{
				printf("Loaded scene from cache %s in %.2f sec\n", cachePath.c_str(), glfwGetTime() - sceneTimer);
			}

			if (loadSceneCamera(cameraPath.c_str(), camera))
				printf("Loaded camera from %s\n", cameraPath.c_str());

			persistedCamera = &camera;
			persistedCameraPath = cameraPath;
			sceneMode = true;
		}
	}

	VkCommandPool initCommandPool = commandPools[0];
	VkCommandBuffer initCommandBuffer = commandBuffers[0];

	std::vector<Image> images;
	size_t imageMemory = 0;
	double imageTimer = glfwGetTime();

	for (size_t i = 0; i < texturePaths.size(); ++i)
	{
		Image image;
		if (!loadImage(image, device, initCommandPool, initCommandBuffer, queue, memoryProperties, scratch, texturePaths[i].c_str()))
		{
			printf("Error: image %s failed to load\n", texturePaths[i].c_str());
			return 1;
		}

		VkMemoryRequirements memoryRequirements = {};
		vkGetImageMemoryRequirements(device, image.image, &memoryRequirements);
		imageMemory += memoryRequirements.size;

		images.push_back(image);
	}

	printf("Loaded %d textures (%.2f MB) in %.2f sec\n", int(images.size()), double(imageMemory) / 1e6, glfwGetTime() - imageTimer);

	uint32_t descriptorCount = uint32_t(texturePaths.size() + 1);
	std::pair<VkDescriptorPool, VkDescriptorSet> textureSet =
	    descheapSupported ? std::pair<VkDescriptorPool, VkDescriptorSet>() : createDescriptorArray(device, textureSetLayout, descriptorCount);

	for (size_t i = 0; i < texturePaths.size(); ++i)
	{
		VkDescriptorImageInfo imageInfo = {};
		imageInfo.imageView = images[i].imageView;
		imageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

		VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
		write.dstSet = textureSet.second;
		write.dstBinding = 0;
		write.dstArrayElement = uint32_t(i + 1);
		write.descriptorCount = 1;
		write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
		write.pImageInfo = &imageInfo;

		if (descheapSupported)
			getDescriptor(device, images[i].image, images[i].format, 0, VK_REMAINING_MIP_LEVELS, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
			    static_cast<char*>(resourceHeap.data) + (1 + i) * resourceDescriptorSize, resourceDescriptorSize);
		else
			vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
	}

	if (!sceneMode)
	{
		for (int i = 1; i < argc; ++i)
		{
			if (!loadMesh(geometry, argv[i], clrtMode))
			{
				printf("Error: mesh %s failed to load\n", argv[i]);
				return 1;
			}
		}
	}

	if (geometry.meshes.empty())
	{
		printf("Error: no meshes loaded!\n");
		return 1;
	}

	printf("Geometry: VB %.2f MB, IB %.2f MB, meshlets %.2f MB\n",
	    double(geometry.vertices.size() * sizeof(Vertex)) / 1e6,
	    double(geometry.indices.size() * sizeof(uint32_t)) / 1e6,
	    double(geometry.meshlets.size() * sizeof(Meshlet) + geometry.meshletdata.size() * sizeof(uint32_t)) / 1e6);

	if (draws.empty())
	{
		rngstate.state = 0x42;

		uint32_t drawCount = 1000000;
		draws.resize(drawCount);

		float sceneRadius = 300;

		for (uint32_t i = 0; i < drawCount; ++i)
		{
			MeshDraw& draw = draws[i];

			size_t meshIndex = rand32() % geometry.meshes.size();
			const Mesh& mesh = geometry.meshes[meshIndex];

			draw.position[0] = float(rand01()) * sceneRadius * 2 - sceneRadius;
			draw.position[1] = float(rand01()) * sceneRadius * 2 - sceneRadius;
			draw.position[2] = float(rand01()) * sceneRadius * 2 - sceneRadius;
			draw.scale = float(rand01()) + 1;
			draw.scale *= 2;

			vec3 axis = normalize(vec3(float(rand01()) * 2 - 1, float(rand01()) * 2 - 1, float(rand01()) * 2 - 1));
			float angle = glm::radians(float(rand01()) * 90.f);

			draw.orientation = quat(cosf(angle * 0.5f), axis * sinf(angle * 0.5f));

			draw.meshIndex = uint32_t(meshIndex);
		}
	}

	float drawDistance = 200;

	uint32_t meshletVisibilityCount = 0;
	uint32_t meshPostPasses = 0;

	for (size_t i = 0; i < draws.size(); ++i)
	{
		MeshDraw& draw = draws[i];
		const Mesh& mesh = geometry.meshes[draw.meshIndex];

		draw.meshletVisibilityOffset = meshletVisibilityCount;

		uint32_t meshletCount = 0;
		for (uint32_t i = 0; i < mesh.lodCount; ++i)
			meshletCount = std::max(meshletCount, mesh.lods[i].meshletCount);

		meshletVisibilityCount += meshletCount;
		meshPostPasses |= 1 << draw.postPass;
	}

	uint32_t meshletVisibilityBytes = (meshletVisibilityCount + 31) / 32 * sizeof(uint32_t);

	uint32_t raytracingBufferFlags =
	    raytracingSupported
	        ? VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
	        : 0;

	Buffer mb = {};
	createBuffer(mb, device, memoryProperties, geometry.meshes.size() * sizeof(Mesh), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

	Buffer mtb = {};
	createBuffer(mtb, device, memoryProperties, materials.size() * sizeof(Material), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

	Buffer vb = {};
	createBuffer(vb, device, memoryProperties, geometry.vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | raytracingBufferFlags, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

	Buffer ib = {};
	createBuffer(ib, device, memoryProperties, geometry.indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | raytracingBufferFlags, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

	Buffer mlb = {};
	Buffer mdb = {};
	if (meshShadingSupported)
	{
		createBuffer(mlb, device, memoryProperties, geometry.meshlets.size() * sizeof(Meshlet), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
		createBuffer(mdb, device, memoryProperties, geometry.meshletdata.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | raytracingBufferFlags, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	}

	uploadBuffer(device, initCommandPool, initCommandBuffer, queue, mb, scratch, geometry.meshes.data(), geometry.meshes.size() * sizeof(Mesh));
	uploadBuffer(device, initCommandPool, initCommandBuffer, queue, mtb, scratch, materials.data(), materials.size() * sizeof(Material));

	uploadBuffer(device, initCommandPool, initCommandBuffer, queue, vb, scratch, geometry.vertices.data(), geometry.vertices.size() * sizeof(Vertex));
	uploadBuffer(device, initCommandPool, initCommandBuffer, queue, ib, scratch, geometry.indices.data(), geometry.indices.size() * sizeof(uint32_t));

	if (meshShadingSupported)
	{
		uploadBuffer(device, initCommandPool, initCommandBuffer, queue, mlb, scratch, geometry.meshlets.data(), geometry.meshlets.size() * sizeof(Meshlet));
		uploadBuffer(device, initCommandPool, initCommandBuffer, queue, mdb, scratch, geometry.meshletdata.data(), geometry.meshletdata.size() * sizeof(uint32_t));
	}

	Buffer db = {};
	createBuffer(db, device, memoryProperties, draws.size() * sizeof(MeshDraw), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

	Buffer dvb = {};
	createBuffer(dvb, device, memoryProperties, draws.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	bool dvbCleared = false;

	Buffer dcb = {};
	createBuffer(dcb, device, memoryProperties, TASK_WGLIMIT * sizeof(MeshTaskCommand), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

	Buffer dccb = {};
	createBuffer(dccb, device, memoryProperties, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

	Buffer lb = {};
	createBuffer(lb, device, memoryProperties, std::max(size_t(1), lights.size()) * sizeof(Light), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

	// TODO: there's a way to implement cluster visibility persistence *without* using bitwise storage at all, which may be beneficial on the balance, so we should try that.
	// *if* we do that, we can drop meshletVisibilityOffset et al from everywhere
	Buffer mvb = {};
	bool mvbCleared = false;
	if (meshShadingSupported)
	{
		createBuffer(mvb, device, memoryProperties, meshletVisibilityBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	}

	Buffer cib = {};
	Buffer ccb = {};
	if (meshShadingSupported)
	{
		createBuffer(cib, device, memoryProperties, CLUSTER_LIMIT * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
		createBuffer(ccb, device, memoryProperties, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	}

	uploadBuffer(device, initCommandPool, initCommandBuffer, queue, db, scratch, draws.data(), draws.size() * sizeof(MeshDraw));
	uploadBuffer(device, initCommandPool, initCommandBuffer, queue, lb, scratch, lights.data(), lights.size() * sizeof(Light));

	VkAccelerationStructureKHR omm = nullptr;
	Buffer ommBuffer = {};
	std::vector<VkAccelerationStructureKHR> blas;
	std::vector<VkDeviceAddress> blasAddresses;
	VkAccelerationStructureKHR tlas = nullptr;
	bool tlasNeedsRebuild = true;
	Buffer blasBuffer = {};
	Buffer tlasBuffer = {};
	Buffer tlasScratchBuffer = {};
	Buffer tlasInstanceBuffer = {};
	if (raytracingSupported)
	{
		Buffer ommixb = {};

		if (geometry.ommDescs.size() && ommSupported)
		{
			omm = buildOMM(device, ommBuffer, geometry.ommStates, geometry.ommData, geometry.ommDescs, initCommandPool, initCommandBuffer, queue, memoryProperties);

			createBuffer(ommixb, device, memoryProperties, geometry.ommIndices.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | raytracingBufferFlags, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
			memcpy(ommixb.data, geometry.ommIndices.data(), geometry.ommIndices.size());
		}

		if (clrtMode)
		{
			Buffer vxb = {};
			createBuffer(vxb, device, memoryProperties, geometry.meshletvtx0.size() * sizeof(uint16_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | raytracingBufferFlags, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
			memcpy(vxb.data, geometry.meshletvtx0.data(), geometry.meshletvtx0.size() * sizeof(uint16_t));

			buildCBLAS(device, geometry.meshes, geometry.meshlets, vxb, mdb, omm, ommixb, blas, blasBuffer, initCommandPool, initCommandBuffer, queue, memoryProperties);

			destroyBuffer(vxb, device);
		}
		else
		{
			std::vector<VkDeviceSize> compactedSizes;
			buildBLAS(device, geometry.meshes, vb, ib, omm, ommixb, blas, compactedSizes, blasBuffer, initCommandPool, initCommandBuffer, queue, memoryProperties);
			compactBLAS(device, blas, compactedSizes, blasBuffer, initCommandPool, initCommandBuffer, queue, memoryProperties);
		}

		if (omm)
			destroyBuffer(ommixb, device);

		blasAddresses.resize(blas.size());

		for (size_t i = 0; i < blas.size(); ++i)
		{
			VkAccelerationStructureDeviceAddressInfoKHR info = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR };
			info.accelerationStructure = blas[i];

			blasAddresses[i] = vkGetAccelerationStructureDeviceAddressKHR(device, &info);
		}

		createBuffer(tlasInstanceBuffer, device, memoryProperties, sizeof(VkAccelerationStructureInstanceKHR) * draws.size(), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

		for (size_t i = 0; i < draws.size(); ++i)
		{
			const MeshDraw& draw = draws[i];
			assert(draw.meshIndex < blas.size());

			VkAccelerationStructureInstanceKHR instance = {};
			fillInstanceRT(instance, draw, uint32_t(i), blasAddresses[draw.meshIndex]);

			memcpy(static_cast<VkAccelerationStructureInstanceKHR*>(tlasInstanceBuffer.data) + i, &instance, sizeof(VkAccelerationStructureInstanceKHR));
		}

		tlas = createTLAS(device, tlasBuffer, tlasScratchBuffer, tlasInstanceBuffer, draws.size(), memoryProperties);
	}

	// Make sure we don't accidentally reuse the init command pool because that would require extra synchronization
	initCommandPool = VK_NULL_HANDLE;
	initCommandBuffer = VK_NULL_HANDLE;

	Image gbufferTargets[gbufferCount] = {};
	Image depthTarget = {};
	Image shadowTarget = {};
	Image shadowblurTarget = {};

	Image bloomTarget = {};
	VkImageView bloomMips[16] = {};
	uint32_t bloomWidth = 0;
	uint32_t bloomHeight = 0;
	uint32_t bloomLevels = 0;

	Image depthPyramid = {};
	VkImageView depthPyramidMips[16] = {};
	uint32_t depthPyramidWidth = 0;
	uint32_t depthPyramidHeight = 0;
	uint32_t depthPyramidLevels = 0;

	GLFWwindow* window = glfwCreateWindow(1024, 768, "niagara", 0, 0);
	assert(window);

	glfwSetKeyCallback(window, keyCallback);
	glfwSetMouseButtonCallback(window, mouseCallback);

	VkSurfaceKHR surface = createSurface(instance, window);
	assert(surface);

	VkBool32 presentSupported = 0;
	VK_CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(physicalDevice, familyIndex, surface, &presentSupported));
	assert(presentSupported);

	VkFormat swapchainFormat = getSwapchainFormat(physicalDevice, surface);

	Swapchain swapchain;
	createSwapchain(swapchain, physicalDevice, device, surface, familyIndex, window, swapchainFormat);

	std::vector<VkSemaphore> presentSemaphores(swapchain.imageCount);

	for (uint32_t i = 0; i < swapchain.imageCount; ++i)
	{
		presentSemaphores[i] = createSemaphore(device);
		assert(presentSemaphores[i]);
	}

	std::vector<VkImageView> swapchainImageViews(swapchain.imageCount);

	double frameCpuAvg = 0;
	double frameGpuAvg = 0;

	uint64_t frameIndex = 0;
	double frameTimestamp = glfwGetTime();

	double animationTime = 0;

	uint64_t timestampResults[25] = {};
	uint64_t pipelineResults[3] = {};
	bool pipelineResultsMesh[MAX_FRAMES] = {};

	while (!glfwWindowShouldClose(window))
	{
		double frameDelta = glfwGetTime() - frameTimestamp;
		frameTimestamp = glfwGetTime();

		double frameCpuBegin = glfwGetTime() * 1000;

		glfwPollEvents();

		if (glfwGetInputMode(window, GLFW_CURSOR) == GLFW_CURSOR_DISABLED)
		{
			double xpos, ypos;
			glfwGetCursorPos(window, &xpos, &ypos);

			bool cameraBoost = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS);
			vec2 cameraMotion = vec2(glfwGetKey(window, GLFW_KEY_W), glfwGetKey(window, GLFW_KEY_D)) - vec2(glfwGetKey(window, GLFW_KEY_S), glfwGetKey(window, GLFW_KEY_A));
			vec2 cameraRotation = vec2(xpos, ypos);

			float cameraMotionSpeed = cameraBoost ? 10.f : 3.0f;
			float cameraRotationSpeed = glm::radians(10.f);

			camera.position += float(cameraMotion.y * frameDelta * cameraMotionSpeed) * (camera.orientation * vec3(1, 0, 0));
			camera.position += float(cameraMotion.x * frameDelta * cameraMotionSpeed) * (camera.orientation * vec3(0, 0, -1));
			camera.orientation = glm::rotate(glm::quat(0, 0, 0, 1), float(-cameraRotation.x * frameDelta * cameraRotationSpeed), vec3(0, 1, 0)) * camera.orientation;
			camera.orientation = glm::rotate(glm::quat(0, 0, 0, 1), float(-cameraRotation.y * frameDelta * cameraRotationSpeed), camera.orientation * vec3(1, 0, 0)) * camera.orientation;

			glfwSetCursorPos(window, 0, 0);
		}

		if (reloadShaders && glfwGetTime() >= reloadShadersTimer)
		{
			bool changed = false;
			int rc = system("ninja --quiet compile_shaders");
			if (rc == 0)
			{
				for (Shader& shader : shaders.shaders)
				{
					std::vector<char> oldSpirv = std::move(shader.spirv);

					rcs = loadShader(shader, argv[0], ("spirv/" + shader.name + ".spv").c_str());
					assert(rcs);

					changed |= oldSpirv != shader.spirv;
				}

				if (changed)
				{
					VK_CHECK(vkDeviceWaitIdle(device));

					createPipelines();

					reloadShadersColor = 0x00ff00;
				}
				else
				{
					reloadShadersColor = 0xffffff;
				}
			}
			else
			{
				reloadShadersColor = 0xff0000;
			}

			reloadShadersTimer = glfwGetTime() + 1;
		}

		SwapchainStatus swapchainStatus = updateSwapchain(swapchain, physicalDevice, device, surface, familyIndex, window, swapchainFormat);

		if (swapchainStatus == Swapchain_NotReady)
			continue;

		if (swapchainStatus == Swapchain_Resized || !depthTarget.image)
		{
			printf("Swapchain: %dx%d\n", swapchain.width, swapchain.height);

			for (Image& image : gbufferTargets)
				if (image.image)
					destroyImage(image, device);
			if (depthTarget.image)
				destroyImage(depthTarget, device);

			if (depthPyramid.image)
			{
				for (uint32_t i = 0; i < depthPyramidLevels; ++i)
					vkDestroyImageView(device, depthPyramidMips[i], 0);
				destroyImage(depthPyramid, device);
			}

			if (shadowTarget.image)
				destroyImage(shadowTarget, device);
			if (shadowblurTarget.image)
				destroyImage(shadowblurTarget, device);

			if (bloomTarget.image)
			{
				for (uint32_t j = 0; j < bloomLevels; ++j)
					vkDestroyImageView(device, bloomMips[j], 0);
				destroyImage(bloomTarget, device);
			}

			for (uint32_t i = 0; i < gbufferCount; ++i)
				createImage(gbufferTargets[i], device, memoryProperties, swapchain.width, swapchain.height, 1, gbufferFormats[i], VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
			createImage(depthTarget, device, memoryProperties, swapchain.width, swapchain.height, 1, depthFormat, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

			createImage(shadowTarget, device, memoryProperties, swapchain.width, swapchain.height, 1, VK_FORMAT_R8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
			createImage(shadowblurTarget, device, memoryProperties, swapchain.width, swapchain.height, 1, VK_FORMAT_R8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

			bloomWidth = (swapchain.width + 1) / 2;
			bloomHeight = (swapchain.height + 1) / 2;
			bloomLevels = std::min(8u, getImageMipLevels(bloomWidth, bloomHeight));

			createImage(bloomTarget, device, memoryProperties, bloomWidth, bloomHeight, bloomLevels, VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
			for (uint32_t i = 0; i < bloomLevels; ++i)
				bloomMips[i] = createImageView(device, bloomTarget.image, VK_FORMAT_B10G11R11_UFLOAT_PACK32, i, 1);

			// Note: previousPow2 makes sure all reductions are at most by 2x2 which makes sure they are conservative
			depthPyramidWidth = previousPow2(swapchain.width);
			depthPyramidHeight = previousPow2(swapchain.height);
			depthPyramidLevels = getImageMipLevels(depthPyramidWidth, depthPyramidHeight);

			createImage(depthPyramid, device, memoryProperties, depthPyramidWidth, depthPyramidHeight, depthPyramidLevels, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

			for (uint32_t i = 0; i < depthPyramidLevels; ++i)
			{
				depthPyramidMips[i] = createImageView(device, depthPyramid.image, VK_FORMAT_R32_SFLOAT, i, 1);
				assert(depthPyramidMips[i]);
			}

			for (uint32_t i = 0; i < swapchain.imageCount; ++i)
			{
				if (swapchainImageViews[i])
					vkDestroyImageView(device, swapchainImageViews[i], 0);

				swapchainImageViews[i] = createImageView(device, swapchain.images[i], swapchainFormat, 0, 1);
			}
		}

		// TODO: this code races the GPU reading the transforms from both TLAS and draw buffers, which can cause rendering issues
		if (animationEnabled)
		{
			animationTime += frameDelta;

			for (Animation& animation : animations)
			{
				double index = (animationTime - animation.startTime) / animation.period;

				if (index < 0)
					continue;

				index = fmod(index, double(animation.keyframeCount));

				int index0 = int(index) % animation.keyframeCount;
				int index1 = (index0 + 1) % animation.keyframeCount;

				double t = index - floor(index);

				const Keyframe& keyframe0 = keyframes[animation.keyframeOffset + index0];
				const Keyframe& keyframe1 = keyframes[animation.keyframeOffset + index1];

				if (animation.drawIndex >= 0)
				{
					MeshDraw& draw = draws[animation.drawIndex];
					draw.position = glm::mix(keyframe0.translation, keyframe1.translation, float(t));
					draw.scale = glm::mix(keyframe0.scale, keyframe1.scale, float(t));
					draw.orientation = glm::slerp(keyframe0.rotation, keyframe1.rotation, float(t));

					MeshDraw& gpuDraw = static_cast<MeshDraw*>(db.data)[animation.drawIndex];
					memcpy(&gpuDraw, &draw, sizeof(draw));

					if (raytracingSupported)
					{
						VkAccelerationStructureInstanceKHR instance = {};
						fillInstanceRT(instance, draw, uint32_t(animation.drawIndex), blasAddresses[draw.meshIndex]);

						memcpy(static_cast<VkAccelerationStructureInstanceKHR*>(tlasInstanceBuffer.data) + animation.drawIndex, &instance, sizeof(VkAccelerationStructureInstanceKHR));
					}
				}

				if (animation.lightIndex >= 0)
				{
					Light& light = lights[animation.lightIndex];
					light.position = glm::mix(keyframe0.translation, keyframe1.translation, float(t));

					Light& gpuLight = static_cast<Light*>(lb.data)[animation.lightIndex];
					memcpy(&gpuLight, &light, sizeof(light));
				}
			}
		}

		FrameDescriptors framedesc = {};
#if VK_EXT_descriptor_heap
		framedesc.device = device;
		framedesc.descriptorHeap = resourceHeap.data;
		framedesc.descriptorSize = resourceDescriptorSize;
		framedesc.descriptorOffset = DESCRIPTOR_LIMIT + (frameIndex % MAX_FRAMES) * DESCRIPTOR_LIMIT_FRAME;
		framedesc.descriptorOffsetEnd = framedesc.descriptorOffset + DESCRIPTOR_LIMIT_FRAME;
#endif

		VkCommandPool commandPool = commandPools[frameIndex % MAX_FRAMES];
		VkCommandBuffer commandBuffer = commandBuffers[frameIndex % MAX_FRAMES];
		VkSemaphore acquireSemaphore = acquireSemaphores[frameIndex % MAX_FRAMES];
		VkFence frameFence = frameFences[frameIndex % MAX_FRAMES];

		VkQueryPool queryPoolTimestamp = queryPoolsTimestamp[frameIndex % MAX_FRAMES];
		VkQueryPool queryPoolPipeline = queryPoolsPipeline[frameIndex % MAX_FRAMES];
		VkQueryPool queryPoolMesh = queryPoolsMesh[frameIndex % MAX_FRAMES];

		uint32_t imageIndex = 0;
		VkResult acquireResult = vkAcquireNextImageKHR(device, swapchain.swapchain, ~0ull, acquireSemaphore, VK_NULL_HANDLE, &imageIndex);
		if (acquireResult == VK_ERROR_OUT_OF_DATE_KHR)
		{
			swapchain.dirty = true;
			continue; // attempting to render to an out-of-date swapchain would break semaphore synchronization
		}
		VK_CHECK_SWAPCHAIN(acquireResult);

		VK_CHECK(vkResetCommandPool(device, commandPool, 0));

		VkCommandBufferBeginInfo beginInfo = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
		beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

		VK_CHECK(vkBeginCommandBuffer(commandBuffer, &beginInfo));

		vkCmdResetQueryPool(commandBuffer, queryPoolTimestamp, 0, 128);
		if (pipelineQueriesSupported)
			vkCmdResetQueryPool(commandBuffer, queryPoolPipeline, 0, 4);
		vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, 0);

		if (!dvbCleared)
		{
			// TODO: this is stupidly redundant
			vkCmdFillBuffer(commandBuffer, dvb.buffer, 0, sizeof(uint32_t) * draws.size(), 0);

			stageBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

			dvbCleared = true;
		}

		if (!mvbCleared && meshShadingSupported)
		{
			// TODO: this is stupidly redundant
			vkCmdFillBuffer(commandBuffer, mvb.buffer, 0, meshletVisibilityBytes, 0);

			stageBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT);

			mvbCleared = true;
		}

		if (raytracingSupported)
		{
			uint32_t timestamp = 21;

			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 0);

			if (tlasNeedsRebuild)
			{
				buildTLAS(device, commandBuffer, tlas, tlasBuffer, tlasScratchBuffer, tlasInstanceBuffer, draws.size(), VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR);
				tlasNeedsRebuild = false;
			}
			else if (animationEnabled)
				buildTLAS(device, commandBuffer, tlas, tlasBuffer, tlasScratchBuffer, tlasInstanceBuffer, draws.size(), VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR);

			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 1);
		}

		mat4 view = glm::mat4_cast(camera.orientation);
		view[3] = vec4(camera.position, 1.0f);
		view = inverse(view);
		view = glm::scale(glm::identity<glm::mat4>(), vec3(1, 1, -1)) * view;

		mat4 projection = perspectiveProjection(camera.fovY, float(swapchain.width) / float(swapchain.height), camera.znear);

		mat4 projectionT = transpose(projection);

		vec4 frustumX = normalizePlane(projectionT[3] + projectionT[0]); // x + w < 0
		vec4 frustumY = normalizePlane(projectionT[3] + projectionT[1]); // y + w < 0

		CullData cullData = {};
		cullData.view = view;
		cullData.P00 = projection[0][0];
		cullData.P11 = projection[1][1];
		cullData.znear = camera.znear;
		cullData.zfar = drawDistance;
		cullData.frustum[0] = frustumX.x;
		cullData.frustum[1] = frustumX.z;
		cullData.frustum[2] = frustumY.y;
		cullData.frustum[3] = frustumY.z;
		cullData.drawCount = uint32_t(draws.size());
		cullData.cullingEnabled = cullingEnabled;
		cullData.lodEnabled = lodEnabled;
		cullData.occlusionEnabled = occlusionEnabled;
		cullData.lodTarget = (2 / cullData.P11) * (1.f / float(swapchain.height)) * (1 << debugLodStep); // 1px
		cullData.pyramidWidth = float(depthPyramidWidth);
		cullData.pyramidHeight = float(depthPyramidHeight);
		cullData.clusterOcclusionEnabled = occlusionEnabled && clusterOcclusionEnabled && meshShadingSupported && meshShadingEnabled;

		Globals globals = {};
		globals.projection = projection;
		globals.cullData = cullData;
		globals.screenWidth = float(swapchain.width);
		globals.screenHeight = float(swapchain.height);

		bool meshSubmit = meshShadingSupported && meshShadingEnabled;
		bool clusterSubmit = meshSubmit && !taskShadingEnabled;
		bool queryPrimitives = meshSubmit ? meshShaderQueriesSupported : pipelineQueriesSupported;

		VkQueryPool queryPoolPrimitives = meshSubmit ? queryPoolMesh : queryPoolPipeline;
		pipelineResultsMesh[frameIndex % MAX_FRAMES] = meshSubmit && meshShaderQueriesSupported;

		auto cull = [&](VkPipeline pipeline, uint32_t timestamp, const char* phase, bool late, unsigned int postPass = 0)
		{
			uint32_t rasterizationStage =
			    meshSubmit
			        ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT
			        : VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;

			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 0);

			stageBarrier(commandBuffer, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

			vkCmdFillBuffer(commandBuffer, dccb.buffer, 0, 4, 0);

			stageBarrier(commandBuffer,
			    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | rasterizationStage | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

			{
				CullData passData = cullData;
				passData.clusterBackfaceEnabled = postPass == 0;
				passData.postPass = postPass;

				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

				DescriptorInfo descriptors[] = { db, mb, dcb, dccb, dvb, depthPyramid, depthSampler };

				dispatch(commandBuffer, framedesc, drawcullProgram, uint32_t(draws.size()), 1, passData, descriptors);
			}

			if (meshSubmit)
			{
				stageBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, tasksubmitPipeline);

				DescriptorInfo descriptors[] = { dccb, dcb };
				pushDescriptors(commandBuffer, framedesc, tasksubmitProgram, descriptors);

				vkCmdDispatch(commandBuffer, 1, 1, 1);
			}

			stageBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | rasterizationStage);

			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 1);
		};

		auto render = [&](bool late, const VkClearColorValue& colorClear, const VkClearDepthStencilValue& depthClear, uint32_t query, uint32_t timestamp, const char* phase, unsigned int postPass = 0)
		{
			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 0);

			if (queryPrimitives)
				vkCmdBeginQuery(commandBuffer, queryPoolPrimitives, query, 0);

			if (clusterSubmit)
			{
				stageBarrier(commandBuffer, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

				vkCmdFillBuffer(commandBuffer, ccb.buffer, 0, 4, 0);

				stageBarrier(commandBuffer, VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, late ? clusterculllatePipeline : clustercullPipeline);

				DescriptorInfo descriptors[] = { dcb, db, mlb, mvb, depthPyramid, cib, ccb, depthSampler };
				pushDescriptors(commandBuffer, framedesc, clustercullProgram, descriptors);

				CullData passData = cullData;
				passData.postPass = postPass;

				pushConstants(commandBuffer, framedesc, clustercullProgram, passData);
				vkCmdDispatchIndirect(commandBuffer, dccb.buffer, 4);

				stageBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, clustersubmitPipeline);

				DescriptorInfo descriptors2[] = { ccb, cib };
				pushDescriptors(commandBuffer, framedesc, clustersubmitProgram, descriptors2);

				vkCmdDispatch(commandBuffer, 1, 1, 1);

				stageBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
			}

			VkRenderingAttachmentInfo gbufferAttachments[gbufferCount] = {};
			for (uint32_t i = 0; i < gbufferCount; ++i)
			{
				gbufferAttachments[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
				gbufferAttachments[i].imageView = gbufferTargets[i].imageView;
				gbufferAttachments[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
				gbufferAttachments[i].loadOp = late ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
				gbufferAttachments[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
				gbufferAttachments[i].clearValue.color = colorClear;
			}

			VkRenderingAttachmentInfo depthAttachment = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
			depthAttachment.imageView = depthTarget.imageView;
			depthAttachment.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
			depthAttachment.loadOp = late ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
			depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
			depthAttachment.clearValue.depthStencil = depthClear;

			VkRenderingInfo passInfo = { VK_STRUCTURE_TYPE_RENDERING_INFO };
			passInfo.renderArea.extent.width = swapchain.width;
			passInfo.renderArea.extent.height = swapchain.height;
			passInfo.layerCount = 1;
			passInfo.colorAttachmentCount = gbufferCount;
			passInfo.pColorAttachments = gbufferAttachments;
			passInfo.pDepthAttachment = &depthAttachment;

			vkCmdBeginRendering(commandBuffer, &passInfo);

			VkViewport viewport = { 0, float(swapchain.height), float(swapchain.width), -float(swapchain.height), 0, 1 };
			VkRect2D scissor = { { 0, 0 }, { uint32_t(swapchain.width), uint32_t(swapchain.height) } };

			vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
			vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

			vkCmdSetCullMode(commandBuffer, postPass == 0 ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE);
			vkCmdSetDepthBias(commandBuffer, postPass == 0 ? 0 : 16, 0, postPass == 0 ? 0 : 1);

			Globals passGlobals = globals;
			passGlobals.cullData.postPass = postPass;

			if (clusterSubmit)
			{
				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, postPass >= 1 ? clusterpostPipeline : clusterPipeline);

				DescriptorInfo descriptors[] = { dcb, db, mlb, mdb, vb, cib, DescriptorInfo(), mtb, textureSampler };
				pushDescriptors(commandBuffer, framedesc, clusterProgram, descriptors);

				if (!clusterProgram.descriptorSize)
					vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, clusterProgram.layout, 1, 1, &textureSet.second, 0, nullptr);

				pushConstants(commandBuffer, framedesc, clusterProgram, passGlobals);
				vkCmdDrawMeshTasksIndirectEXT(commandBuffer, ccb.buffer, 4, 1, 0);
			}
			else if (meshSubmit)
			{
				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, postPass >= 1 ? meshtaskpostPipeline : late ? meshtasklatePipeline
				                                                                                                              : meshtaskPipeline);

				DescriptorInfo descriptors[] = { dcb, db, mlb, mdb, vb, mvb, depthPyramid, mtb, textureSampler, depthSampler };
				pushDescriptors(commandBuffer, framedesc, meshtaskProgram, descriptors);

				if (!meshtaskProgram.descriptorSize)
					vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, meshtaskProgram.layout, 1, 1, &textureSet.second, 0, nullptr);

				pushConstants(commandBuffer, framedesc, meshtaskProgram, passGlobals);
				vkCmdDrawMeshTasksIndirectEXT(commandBuffer, dccb.buffer, 4, 1, 0);
			}
			else
			{
				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, postPass >= 1 ? meshpostPipeline : meshPipeline);

				DescriptorInfo descriptors[] = { dcb, db, vb, DescriptorInfo(), DescriptorInfo(), DescriptorInfo(), DescriptorInfo(), mtb, textureSampler };
				pushDescriptors(commandBuffer, framedesc, meshProgram, descriptors);

				if (!meshProgram.descriptorSize)
					vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, meshProgram.layout, 1, 1, &textureSet.second, 0, nullptr);

				vkCmdBindIndexBuffer(commandBuffer, ib.buffer, 0, VK_INDEX_TYPE_UINT32);

				pushConstants(commandBuffer, framedesc, meshProgram, passGlobals);
				vkCmdDrawIndexedIndirectCount(commandBuffer, dcb.buffer, offsetof(MeshDrawCommand, indirect), dccb.buffer, 0, uint32_t(draws.size()), sizeof(MeshDrawCommand));
			}

			vkCmdEndRendering(commandBuffer);

			if (queryPrimitives)
				vkCmdEndQuery(commandBuffer, queryPoolPrimitives, query);

			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 1);
		};

		auto pyramid = [&](uint32_t timestamp)
		{
			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 0);

			stageBarrier(commandBuffer, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

			vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, depthreducePipeline);

			DescriptorInfo mipSource = depthTarget;

			for (uint32_t i = 0; i < depthPyramidLevels; ++i)
			{
				DescriptorInfo mipTarget(depthPyramid, depthPyramidMips[i], int(i));
				DescriptorInfo descriptors[] = { mipTarget, mipSource, depthSampler };

				uint32_t levelWidth = std::max(1u, depthPyramidWidth >> i);
				uint32_t levelHeight = std::max(1u, depthPyramidHeight >> i);

				vec4 reduceData = vec4(levelWidth, levelHeight, 0, 0);

				// dilation uses 3x3 gathers when reducing depth buffer and 2x2 gathers when reducing previous mip
				int dilate = samplerMinmaxSupported ? 0 : (i == 0 ? 3 : 2);
				memcpy(&reduceData.z, &dilate, sizeof(dilate));

				dispatch(commandBuffer, framedesc, depthreduceProgram, levelWidth, levelHeight, reduceData, descriptors);

				stageBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

				mipSource = mipTarget;
			}

			stageBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);

			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 1);
		};

#ifdef VK_EXT_descriptor_heap
		if (descheapSupported)
		{
			VkBindHeapInfoEXT bindSamplerHeap = { VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT };
			bindSamplerHeap.heapRange.address = samplerHeap.address;
			bindSamplerHeap.heapRange.size = samplerHeap.size;
			bindSamplerHeap.reservedRangeOffset = samplerHeap.size - descheapProperties.minSamplerHeapReservedRange;
			bindSamplerHeap.reservedRangeSize = descheapProperties.minSamplerHeapReservedRange;

			VkBindHeapInfoEXT bindResourceHeap = { VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT };
			bindResourceHeap.heapRange.address = resourceHeap.address;
			bindResourceHeap.heapRange.size = resourceHeap.size;
			bindResourceHeap.reservedRangeOffset = resourceHeap.size - descheapProperties.minResourceHeapReservedRange;
			bindResourceHeap.reservedRangeSize = descheapProperties.minResourceHeapReservedRange;

			vkCmdBindSamplerHeapEXT(commandBuffer, &bindSamplerHeap);
			vkCmdBindResourceHeapEXT(commandBuffer, &bindResourceHeap);
		}
#endif

		// transition everything we write to during the frame from undefined to general
		invalidateBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
		    { swapchain.images[imageIndex], depthPyramid.image, shadowTarget.image, shadowblurTarget.image, bloomTarget.image, gbufferTargets[0].image, gbufferTargets[1].image },
		    { depthTarget.image });

		if (queryPrimitives)
			vkCmdResetQueryPool(commandBuffer, queryPoolPrimitives, 0, 4);

		VkClearColorValue colorClear = { 135.f / 255.f, 206.f / 255.f, 250.f / 255.f, 15.f / 255.f };
		VkClearDepthStencilValue depthClear = { 0.f, 0 };

		// early cull: frustum cull & fill objects that *were* visible last frame
		cull(meshSubmit ? taskcullPipeline : drawcullPipeline, 2, "early cull", /* late= */ false);

		// early render: render objects that were visible last frame
		render(/* late= */ false, colorClear, depthClear, 0, 4, "early render");

		// depth pyramid generation
		pyramid(6);

		// late cull: frustum + occlusion cull & fill objects that were *not* visible last frame
		cull(meshSubmit ? taskculllatePipeline : drawculllatePipeline, 8, "late cull", /* late= */ true);

		// late render: render objects that are visible this frame but weren't drawn in the early pass
		render(/* late= */ true, colorClear, depthClear, 1, 10, "late render");

		// we can skip post passes if no draw call needs them
		if (meshPostPasses >> 1)
		{
			// post cull: frustum + occlusion cull & fill extra objects
			cull(meshSubmit ? taskculllatePipeline : drawculllatePipeline, 12, "post cull", /* late= */ true, /* postPass= */ 1);

			// post render: render extra objects
			render(/* late= */ true, colorClear, depthClear, 2, 14, "post render", /* postPass= */ 1);
		}

		stageBarrier(commandBuffer, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

		if (raytracingSupported && shadowsEnabled)
		{
			uint32_t timestamp = 16;

			// checkerboard rendering: we dispatch half as many columns and xform them to fill the screen
			int shadowWidthCB = shadowCheckerboard ? (swapchain.width + 1) / 2 : swapchain.width;
			int shadowCheckerboardF = shadowCheckerboard ? 1 : 0;

			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 0);

			{
				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, shadowQuality == 0 ? shadowlqPipeline : shadowhqPipeline);

				if (!shadowProgram.descriptorSize)
					vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, shadowProgram.layout, 1, 1, &textureSet.second, 0, nullptr);

				DescriptorInfo descriptors[] = { shadowTarget, depthTarget, tlas, db, mb, mtb, vb, ib, textureSampler };

				ShadowData shadowData = {};
				shadowData.sunDirection = sunDirection;
				shadowData.sunJitter = shadowblurEnabled ? 1e-2f : 0;
				shadowData.inverseViewProjection = inverse(projection * view);
				shadowData.imageSize = vec2(float(swapchain.width), float(swapchain.height));
				shadowData.checkerboard = shadowCheckerboardF;

				dispatch(commandBuffer, framedesc, shadowProgram, shadowWidthCB, swapchain.height, shadowData, descriptors);
			}

			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 1);

			if (shadowCheckerboard)
			{
				stageBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, shadowfillPipeline);

				DescriptorInfo descriptors[] = { shadowTarget, depthTarget };

				vec4 fillData = vec4(float(swapchain.width), float(swapchain.height), 0, 0);
				memcpy(&fillData.z, &shadowCheckerboardF, sizeof(shadowCheckerboardF));

				dispatch(commandBuffer, framedesc, shadowfillProgram, shadowWidthCB, swapchain.height, fillData, descriptors);
			}

			for (int pass = 0; pass < (shadowblurEnabled ? 2 : 0); ++pass)
			{
				const Image& blurFrom = pass == 0 ? shadowTarget : shadowblurTarget;
				const Image& blurTo = pass == 0 ? shadowblurTarget : shadowTarget;

				stageBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, shadowblurPipeline);

				DescriptorInfo descriptors[] = { blurTo, blurFrom, depthTarget };

				vec4 blurData = vec4(float(swapchain.width), float(swapchain.height), pass == 0 ? 1 : 0, camera.znear);

				dispatch(commandBuffer, framedesc, shadowblurProgram, swapchain.width, swapchain.height, blurData, descriptors);
			}

			stageBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 2);
		}
		else
		{
			uint32_t timestamp = 16; // todo: we need an actual profiler
			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 0);
			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 1);
			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 2);
		}

		Image fakeSwapchainImage = { swapchain.images[imageIndex], swapchainFormat, swapchainImageViews[imageIndex], VK_NULL_HANDLE };

		// bloom
		{
			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, 23);

			vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, bloomPipeline);

			// pass 0 initializes mip 0 from gbuffer, pass 1 downsamples each successive mip
			for (uint32_t i = 0; i < bloomLevels; ++i)
			{
				uint32_t levelWidth = std::max(1u, bloomWidth >> i);
				uint32_t levelHeight = std::max(1u, bloomHeight >> i);
				DescriptorInfo sourceImage = (i == 0) ? gbufferTargets[0] : DescriptorInfo(bloomTarget, bloomMips[i - 1], int(i - 1));
				DescriptorInfo mipTarget(bloomTarget, bloomMips[i], int(i));
				DescriptorInfo descriptors[] = { mipTarget, sourceImage, filterSampler };

				BloomData bloomData = { vec2(float(levelWidth), float(levelHeight)), int(i == 0 ? 0 : 1), 0.f };
				dispatch(commandBuffer, framedesc, bloomProgram, levelWidth, levelHeight, bloomData, descriptors);

				stageBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
			}

			// pass 2 upsamples and accumulates from each mip into the larger one
			for (int i = bloomLevels - 2; i >= 0; --i)
			{
				uint32_t levelWidth = std::max(1u, bloomWidth >> i);
				uint32_t levelHeight = std::max(1u, bloomHeight >> i);

				DescriptorInfo mipSource(bloomTarget, bloomMips[i + 1], i + 1);
				DescriptorInfo mipTarget(bloomTarget, bloomMips[i], i);
				DescriptorInfo descriptors[] = { mipTarget, mipSource, filterSampler };

				BloomData bloomData = { vec2(float(levelWidth), float(levelHeight)), 2, 2.0f };
				dispatch(commandBuffer, framedesc, bloomProgram, levelWidth, levelHeight, bloomData, descriptors);

				stageBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
			}

			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, 24);
		}

		// final compositing pass
		{
			uint32_t timestamp = 19;

			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 0);

			{
				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, finalPipeline);

				DescriptorInfo descriptors[] = { fakeSwapchainImage, gbufferTargets[0], gbufferTargets[1], depthTarget, shadowTarget, bloomTarget, filterSampler };

				ShadeData shadeData = {};
				shadeData.cameraPosition = camera.position;
				shadeData.sunDirection = sunDirection;
				shadeData.shadowsEnabled = raytracingSupported && shadowsEnabled;
				shadeData.inverseViewProjection = inverse(projection * view);
				shadeData.imageSize = vec2(float(swapchain.width), float(swapchain.height));

				dispatch(commandBuffer, framedesc, finalProgram, swapchain.width, swapchain.height, shadeData, descriptors);
			}

			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, timestamp + 1);
		}

		if (debugGuiMode % 3)
		{
			auto debugtext = [&](int line, uint32_t color, const char* format, ...)
#ifdef __GNUC__
			                     __attribute__((format(printf, 4, 5)))
#endif
			{
				TextData textData = {};
				textData.offsetX = 1;
				textData.offsetY = line + 1;
				textData.scale = 2;
				textData.color = color;

				va_list args;
				va_start(args, format);
				vsnprintf(textData.data, sizeof(textData.data), format, args);
				va_end(args);

				pushConstants(commandBuffer, framedesc, debugtextProgram, textData);
				vkCmdDispatch(commandBuffer, strlen(textData.data), 1, 1);
			};

			stageBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

			vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, debugtextPipeline);

			DescriptorInfo descriptors[] = { fakeSwapchainImage };
			pushDescriptors(commandBuffer, framedesc, debugtextProgram, descriptors);

			// debug text goes here!
			uint64_t triangleCount = pipelineResults[0] + pipelineResults[1] + pipelineResults[2];

			double frameGpuBegin = double(timestampResults[0]) * props.limits.timestampPeriod * 1e-6;
			double frameGpuEnd = double(timestampResults[1]) * props.limits.timestampPeriod * 1e-6;

			double cullGpuTime = double(timestampResults[3] - timestampResults[2]) * props.limits.timestampPeriod * 1e-6;
			double renderGpuTime = double(timestampResults[5] - timestampResults[4]) * props.limits.timestampPeriod * 1e-6;
			double pyramidGpuTime = double(timestampResults[7] - timestampResults[6]) * props.limits.timestampPeriod * 1e-6;
			double culllateGpuTime = double(timestampResults[9] - timestampResults[8]) * props.limits.timestampPeriod * 1e-6;
			double renderlateGpuTime = double(timestampResults[11] - timestampResults[10]) * props.limits.timestampPeriod * 1e-6;
			double cullpostGpuTime = double(timestampResults[13] - timestampResults[12]) * props.limits.timestampPeriod * 1e-6;
			double renderpostGpuTime = double(timestampResults[15] - timestampResults[14]) * props.limits.timestampPeriod * 1e-6;
			double shadowsGpuTime = double(timestampResults[17] - timestampResults[16]) * props.limits.timestampPeriod * 1e-6;
			double shadowblurGpuTime = double(timestampResults[18] - timestampResults[17]) * props.limits.timestampPeriod * 1e-6;
			double shadeGpuTime = double(timestampResults[20] - timestampResults[19]) * props.limits.timestampPeriod * 1e-6;
			double tlasGpuTime = double(timestampResults[22] - timestampResults[21]) * props.limits.timestampPeriod * 1e-6;
			double bloomGpuTime = double(timestampResults[24] - timestampResults[23]) * props.limits.timestampPeriod * 1e-6;

			double trianglesPerSec = double(triangleCount) / double(frameGpuAvg * 1e-3);
			double drawsPerSec = double(draws.size()) / double(frameGpuAvg * 1e-3);

			debugtext(0, ~0u, "%scpu: %.2f ms (%+.2f); gpu: %.3f ms", reloadShaders ? "   " : "", frameCpuAvg, frameDelta * 1000 - frameCpuAvg, frameGpuAvg);

			if (reloadShaders)
				debugtext(0, reloadShadersColor, "R*");

			if (debugGuiMode % 3 == 2)
			{
				debugtext(2, ~0u, "cull: %.2f ms, pyramid: %.2f ms, render: %.2f ms, bloom: %.2f ms, final: %.2f ms",
				    cullGpuTime + culllateGpuTime + cullpostGpuTime,
				    pyramidGpuTime,
				    renderGpuTime + renderlateGpuTime + renderpostGpuTime,
				    bloomGpuTime, shadeGpuTime);
				debugtext(3, ~0u, "render breakdown: early %.2f ms, late %.2f ms, post %.2f ms",
				    renderGpuTime, renderlateGpuTime, renderpostGpuTime);
				debugtext(4, ~0u, "tlas: %.2f ms, shadows: %.2f ms, shadow blur: %.2f ms",
				    tlasGpuTime,
				    shadowsGpuTime, shadowblurGpuTime);

				if (queryPrimitives)
					debugtext(5, ~0u, "triangles %.2fM; %.1fB tri / sec, %.1fM draws / sec",
					    double(triangleCount) * 1e-6, trianglesPerSec * 1e-9, drawsPerSec * 1e-6);

				debugtext(7, ~0u, "frustum culling %s, occlusion culling %s, level-of-detail %s",
				    cullingEnabled ? "ON" : "OFF", occlusionEnabled ? "ON" : "OFF", lodEnabled ? "ON" : "OFF");
				debugtext(8, ~0u, "mesh shading %s, task shading %s, cluster occlusion culling %s",
				    meshSubmit ? "ON" : "OFF", meshSubmit && taskShadingEnabled ? "ON" : "OFF",
				    clusterOcclusionEnabled ? "ON" : "OFF");

				debugtext(10, ~0u, "RT shadows: %s, blur %s, quality %s, checkerboard %s",
				    raytracingSupported && shadowsEnabled ? "ON" : "OFF",
				    raytracingSupported && shadowblurEnabled ? "ON" : "OFF",
				    shadowQuality == 0 ? (ommSupported ? "OMM" : "LQ") : "HQ", shadowCheckerboard ? "ON" : "OFF");
			}
		}

		VkImageMemoryBarrier2 presentBarrier = imageBarrier(swapchain.images[imageIndex],
		    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		    0, 0, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);

		pipelineBarrier(commandBuffer, VK_DEPENDENCY_BY_REGION_BIT, 0, nullptr, 1, &presentBarrier);

		vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queryPoolTimestamp, 1);

		VK_CHECK(vkEndCommandBuffer(commandBuffer));

		VkSemaphore presentSemaphore = presentSemaphores[imageIndex];

		VkPipelineStageFlags submitStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

		VkSubmitInfo submitInfo = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
		submitInfo.waitSemaphoreCount = 1;
		submitInfo.pWaitSemaphores = &acquireSemaphore;
		submitInfo.pWaitDstStageMask = &submitStageMask;
		submitInfo.commandBufferCount = 1;
		submitInfo.pCommandBuffers = &commandBuffer;
		submitInfo.signalSemaphoreCount = 1;
		submitInfo.pSignalSemaphores = &presentSemaphore;

		VK_CHECK_FORCE(vkQueueSubmit(queue, 1, &submitInfo, frameFence));

		VkPresentInfoKHR presentInfo = { VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
		presentInfo.waitSemaphoreCount = 1;
		presentInfo.pWaitSemaphores = &presentSemaphore;
		presentInfo.swapchainCount = 1;
		presentInfo.pSwapchains = &swapchain.swapchain;
		presentInfo.pImageIndices = &imageIndex;

		VK_CHECK_SWAPCHAIN(vkQueuePresentKHR(queue, &presentInfo));

		if (frameIndex >= MAX_FRAMES - 1)
		{
			int waitIndex = (frameIndex + 1) % MAX_FRAMES;
			VkFence waitFence = frameFences[waitIndex];

			VK_CHECK(vkWaitForFences(device, 1, &waitFence, VK_TRUE, ~0ull));
			VK_CHECK(vkResetFences(device, 1, &waitFence));

			VK_CHECK_QUERY(vkGetQueryPoolResults(device, queryPoolsTimestamp[waitIndex], 0, COUNTOF(timestampResults), sizeof(timestampResults), timestampResults, sizeof(timestampResults[0]), VK_QUERY_RESULT_64_BIT));

			// some drivers return invalid timestamps; if frame time is negative, we can't trust any of them
			if (timestampResults[1] < timestampResults[0])
				memset(timestampResults, 0, sizeof(timestampResults));

			if (queryPrimitives)
			{
				VkQueryPool queryPoolPrimitivesResults = pipelineResultsMesh[waitIndex] ? queryPoolsMesh[waitIndex] : queryPoolsPipeline[waitIndex];
				VK_CHECK_QUERY(vkGetQueryPoolResults(device, queryPoolPrimitivesResults, 0, COUNTOF(pipelineResults), sizeof(pipelineResults), pipelineResults, sizeof(pipelineResults[0]), VK_QUERY_RESULT_64_BIT));
			}

			double frameGpuBegin = double(timestampResults[0]) * props.limits.timestampPeriod * 1e-6;
			double frameGpuEnd = double(timestampResults[1]) * props.limits.timestampPeriod * 1e-6;
			frameGpuAvg = frameGpuAvg * 0.95 + (frameGpuEnd - frameGpuBegin) * 0.05;
		}

		double frameCpuEnd = glfwGetTime() * 1000;
		frameCpuAvg = frameCpuAvg * 0.95 + (frameCpuEnd - frameCpuBegin) * 0.05;

		frameIndex++;

		if (debugSleep)
		{
#ifdef _WIN32
			Sleep(20);
#else
			usleep(20 * 1000);
#endif
		}
	}

	VK_CHECK(vkDeviceWaitIdle(device));

	if (textureSet.first)
		vkDestroyDescriptorPool(device, textureSet.first, 0);

	for (Image& image : images)
		destroyImage(image, device);

	for (Image& image : gbufferTargets)
		if (image.image)
			destroyImage(image, device);
	if (depthTarget.image)
		destroyImage(depthTarget, device);

	if (depthPyramid.image)
	{
		for (uint32_t i = 0; i < depthPyramidLevels; ++i)
			vkDestroyImageView(device, depthPyramidMips[i], 0);
		destroyImage(depthPyramid, device);
	}

	if (shadowTarget.image)
		destroyImage(shadowTarget, device);
	if (shadowblurTarget.image)
		destroyImage(shadowblurTarget, device);

	if (bloomTarget.image)
	{
		for (uint32_t i = 0; i < bloomLevels; ++i)
			vkDestroyImageView(device, bloomMips[i], 0);
		destroyImage(bloomTarget, device);
	}

	for (uint32_t i = 0; i < swapchain.imageCount; ++i)
		if (swapchainImageViews[i])
			vkDestroyImageView(device, swapchainImageViews[i], 0);

	destroyBuffer(mb, device);
	destroyBuffer(mtb, device);

	destroyBuffer(lb, device);

	destroyBuffer(db, device);
	destroyBuffer(dvb, device);
	destroyBuffer(dcb, device);
	destroyBuffer(dccb, device);

	if (meshShadingSupported)
	{
		destroyBuffer(mlb, device);
		destroyBuffer(mdb, device);
		destroyBuffer(mvb, device);
		destroyBuffer(cib, device);
		destroyBuffer(ccb, device);
	}

	if (raytracingSupported)
	{
		vkDestroyAccelerationStructureKHR(device, tlas, 0);
		for (VkAccelerationStructureKHR as : blas)
			vkDestroyAccelerationStructureKHR(device, as, 0);

		destroyBuffer(tlasBuffer, device);
		destroyBuffer(blasBuffer, device);
		destroyBuffer(tlasScratchBuffer, device);
		destroyBuffer(tlasInstanceBuffer, device);

		if (omm)
		{
			vkDestroyAccelerationStructureKHR(device, omm, 0);
			destroyBuffer(ommBuffer, device);
		}
	}

	destroyBuffer(ib, device);
	destroyBuffer(vb, device);

	destroyBuffer(scratch, device);

#if VK_EXT_descriptor_heap
	destroyBuffer(samplerHeap, device);
	destroyBuffer(resourceHeap, device);
#endif

	for (VkCommandPool pool : commandPools)
		vkDestroyCommandPool(device, pool, 0);

	for (VkQueryPool pool : queryPoolsTimestamp)
		vkDestroyQueryPool(device, pool, 0);
	for (VkQueryPool pool : queryPoolsPipeline)
		if (pool)
			vkDestroyQueryPool(device, pool, 0);
	for (VkQueryPool pool : queryPoolsMesh)
		if (pool)
			vkDestroyQueryPool(device, pool, 0);

	for (VkSemaphore semaphore : presentSemaphores)
		vkDestroySemaphore(device, semaphore, 0);

	destroySwapchain(device, swapchain);

	for (VkPipeline pipeline : pipelines)
		vkDestroyPipeline(device, pipeline, 0);

	destroyProgram(device, debugtextProgram);
	destroyProgram(device, drawcullProgram);
	destroyProgram(device, tasksubmitProgram);
	destroyProgram(device, clustersubmitProgram);
	destroyProgram(device, clustercullProgram);
	destroyProgram(device, depthreduceProgram);
	destroyProgram(device, meshProgram);

	if (meshShadingSupported)
	{
		destroyProgram(device, meshtaskProgram);
		destroyProgram(device, clusterProgram);
	}

	destroyProgram(device, bloomProgram);
	destroyProgram(device, finalProgram);

	if (raytracingSupported)
	{
		destroyProgram(device, shadowProgram);
		destroyProgram(device, shadowfillProgram);
		destroyProgram(device, shadowblurProgram);
	}

	vkDestroyDescriptorSetLayout(device, textureSetLayout, 0);

	vkDestroySampler(device, textureSampler, 0);
	vkDestroySampler(device, filterSampler, 0);
	vkDestroySampler(device, depthSampler, 0);

	for (VkFence fence : frameFences)
		vkDestroyFence(device, fence, 0);
	for (VkSemaphore semaphore : acquireSemaphores)
		vkDestroySemaphore(device, semaphore, 0);

	vkDestroySurfaceKHR(instance, surface, 0);

	glfwDestroyWindow(window);

	vkDestroyDevice(device, 0);

	if (debugCallback)
		vkDestroyDebugUtilsMessengerEXT(instance, debugCallback, 0);

	vkDestroyInstance(instance, 0);

	volkFinalize();
}
