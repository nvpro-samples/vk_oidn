// Copyright 2026 NVIDIA Corporation
// Portions Copyright 2018 Intel Corporation (Open Image Denoise), modified by NVIDIA
// SPDX-License-Identifier: Apache-2.0

// Shared by the test programs: images, comparison with a reference, and a Vulkan device created like an
// application would (using the vk_oidn device requirement helpers)

#pragma once

#include <vulkan/vulkan.h>
#include "vk_oidn/vk_oidn.h"
#include "debug_tensors.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#define VK_CHECK(x) \
  do { VkResult r = (x); if (r != VK_SUCCESS) throw std::runtime_error(std::string(#x) + " failed: " + std::to_string(r)); } while (0)

// Number of errors reported by the validation layer (--validation)
static int g_validationErrors = 0;

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                    VkDebugUtilsMessageTypeFlagsEXT,
                                                    const VkDebugUtilsMessengerCallbackDataEXT* data, void*)
{
  const bool error = severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
  if (error)
    ++g_validationErrors;
  fprintf(stderr, "[validation %s] %s\n", error ? "error" : "warning", data->pMessage);
  return VK_FALSE;
}

// -------------------------------------------------------------------------------------------------
// Images
// -------------------------------------------------------------------------------------------------

struct Image
{
  int width = 0, height = 0;
  std::vector<float> data; // RGB
};

inline Image loadPFM(const std::string& path)
{
  std::ifstream file(path, std::ios::binary);
  if (!file)
    throw std::runtime_error("cannot open " + path);
  std::string type;
  float scale;
  Image image;
  file >> type >> image.width >> image.height >> scale;
  file.get();
  const int C = (type == "PF") ? 3 : (type == "Pf" ? 1 : 0);
  if (!C)
    throw std::runtime_error("invalid PFM file " + path);
  std::vector<float> raw(size_t(image.width) * image.height * C);
  file.read(reinterpret_cast<char*>(raw.data()), raw.size() * sizeof(float));
  image.data.resize(size_t(image.width) * image.height * 3);
  for (int y = 0; y < image.height; ++y)
    for (int x = 0; x < image.width; ++x)
      for (int c = 0; c < 3; ++c)
        image.data[(size_t(image.height - 1 - y) * image.width + x) * 3 + c] =
          raw[(size_t(y) * image.width + x) * C + (C == 3 ? c : 0)];
  return image;
}

inline void savePFM(const std::string& path, const Image& image)
{
  std::ofstream file(path, std::ios::binary);
  file << "PF\n" << image.width << " " << image.height << "\n-1.0\n";
  for (int y = image.height - 1; y >= 0; --y)
    file.write(reinterpret_cast<const char*>(&image.data[size_t(y) * image.width * 3]), image.width * 3 * sizeof(float));
}

// Rounds to the nearest value, ties to even
inline uint16_t floatToHalf(float f)
{
  uint32_t x;
  memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000;
  int exp = int((x >> 23) & 0xFF) - 127 + 15;
  uint32_t mant = x & 0x7FFFFF;
  if (((x >> 23) & 0xFF) == 0xFF) // inf/nan
    return uint16_t(sign | 0x7C00 | (mant ? 0x200 : 0));
  if (exp >= 31)
    return uint16_t(sign | 0x7C00);
  if (exp <= 0)
  {
    if (exp < -10)
      return uint16_t(sign);
    mant |= 0x800000;
    const int shift = 14 - exp;
    uint32_t h = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1)))
      ++h;
    return uint16_t(sign | h);
  }
  uint32_t h = (uint32_t(exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFF;
  if (rem > 0x1000 || (rem == 0x1000 && (h & 1)))
    ++h;
  return uint16_t(sign | h);
}

inline float halfToFloat(uint16_t h)
{
  const uint32_t sign = uint32_t(h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1F, mant = h & 0x3FF, x;
  if (exp == 0)
  {
    if (mant == 0)
      x = sign;
    else
    {
      exp = 127 - 15 + 1;
      while (!(mant & 0x400)) { mant <<= 1; --exp; }
      x = sign | (exp << 23) | ((mant & 0x3FF) << 13);
    }
  }
  else if (exp == 31)
    x = sign | 0x7F800000 | (mant << 13);
  else
    x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  float f;
  memcpy(&f, &x, 4);
  return f;
}

// Writes a tensor to a NumPy file
inline void saveNPY(const std::string& path, const vkoidn::DebugTensor& tensor, const void* data)
{
  std::string header = std::string("{'descr': '") + (tensor.channelByteSize == 4 ? "<f4" : tensor.channelByteSize == 2 ? "<f2" : "|u1") +
                       "', 'fortran_order': False, 'shape': (" + std::to_string(tensor.H) + ", " +
                       std::to_string(tensor.W) + ", " + std::to_string(tensor.C) + ")}";
  header.resize((10 + header.size() + 64) / 64 * 64 - 10, ' ');
  header.back() = '\n';
  const uint16_t headerSize = uint16_t(header.size());
  std::ofstream file(path, std::ios::binary);
  file.write("\x93NUMPY\x01\x00", 8);
  file.write(reinterpret_cast<const char*>(&headerSize), 2);
  file.write(header.data(), std::streamsize(header.size()));
  file.write(static_cast<const char*>(data), std::streamsize(size_t(tensor.H) * tensor.W * tensor.C * tensor.channelByteSize));
  if (!file)
    throw std::runtime_error("cannot write " + path);
}

// Path of the alpha channel of an image
inline std::string alphaPath(const std::string& path)
{
  return path.substr(0, path.rfind('.')) + "_alpha.pfm";
}

// Average relative error (SMAPE) and number of outliers, like oidnDenoise. The error is infinite if there are values
// that are not finite, because comparisons with NaN would hide them.
inline double compareImages(const Image& a, const Image& ref, size_t& numOutliers)
{
  double sum = 0;
  numOutliers = 0;
  for (size_t i = 0; i < a.data.size(); ++i)
  {
    const double actual = a.data[i], expect = ref.data[i];
    const double absError = std::abs(expect - actual);
    const double relError = absError / (std::abs(expect) + std::abs(actual) + 0.01);
    if (!(absError <= 0.02 || relError <= 0.05))
      ++numOutliers;
    sum += std::isfinite(relError) ? relError : std::numeric_limits<double>::infinity();
  }
  return sum / double(a.data.size());
}

// -------------------------------------------------------------------------------------------------
// Vulkan helpers
// -------------------------------------------------------------------------------------------------

struct Buffer
{
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceAddress address = 0;
  void* mapped = nullptr;
  size_t byteSize = 0;
};

struct App
{
  VkInstance instance = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
  VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queueFamily = 0;
  VkCommandPool commandPool = VK_NULL_HANDLE;
  std::vector<const char*> extensions;
  VkPhysicalDeviceMemoryProperties memProps{};
  float timestampPeriod = 1.f;

  void init(int deviceIndex, bool validation)
  {
    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "vk_oidn_denoise_test";
    appInfo.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instanceInfo.pApplicationInfo = &appInfo;

    // Optional Khronos validation layer: errors make the test fail
    const char* layer = "VK_LAYER_KHRONOS_validation";
    const char* debugExtension = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    VkDebugUtilsMessengerCreateInfoEXT messengerInfo{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    messengerInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    messengerInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
    messengerInfo.pfnUserCallback = debugCallback;
    if (validation)
    {
      uint32_t numLayers = 0;
      vkEnumerateInstanceLayerProperties(&numLayers, nullptr);
      std::vector<VkLayerProperties> layers(numLayers);
      vkEnumerateInstanceLayerProperties(&numLayers, layers.data());
      bool found = false;
      for (const VkLayerProperties& l : layers)
        found |= strcmp(l.layerName, layer) == 0;
      if (!found)
        throw std::runtime_error("VK_LAYER_KHRONOS_validation not found (install the Vulkan SDK or set VK_LAYER_PATH)");
      instanceInfo.enabledLayerCount = 1;
      instanceInfo.ppEnabledLayerNames = &layer;
      instanceInfo.enabledExtensionCount = 1;
      instanceInfo.ppEnabledExtensionNames = &debugExtension;
      instanceInfo.pNext = &messengerInfo; // also reports instance creation and destruction
    }
    VK_CHECK(vkCreateInstance(&instanceInfo, nullptr, &instance));
    if (validation)
    {
      auto createMessenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
      VK_CHECK(createMessenger(instance, &messengerInfo, nullptr, &messenger));
    }

    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance, &count, devices.data());
    if (devices.empty())
      throw std::runtime_error("no Vulkan device");
    if (deviceIndex >= 0)
      physicalDevice = devices.at(deviceIndex);
    else
    {
      physicalDevice = devices[0];
      for (VkPhysicalDevice pd : devices) // prefer a discrete GPU
      {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { physicalDevice = pd; break; }
      }
    }

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(physicalDevice, &props);
    timestampPeriod = props.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);

    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, families.data());
    while (queueFamily < count && !(families[queueFamily].queueFlags & VK_QUEUE_COMPUTE_BIT))
      ++queueFamily;

    // Extensions and features required by vk_oidn
    vkoidn::getRequiredDeviceExtensions(instance, physicalDevice, vkGetInstanceProcAddr, extensions);

    bool hasCoopMat = false;
    for (const char* e : extensions)
      hasCoopMat |= strcmp(e, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0;

    // EXPERIMENTAL: NVIDIA cooperative matrices 2 (used by vk_oidn with VK_OIDN_CM2=1)
    uint32_t numExts = 0;
    vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &numExts, nullptr);
    std::vector<VkExtensionProperties> extProps(numExts);
    vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &numExts, extProps.data());
    bool hasCoopMat2 = false;
    for (const auto& e : extProps)
      hasCoopMat2 |= hasCoopMat && strcmp(e.extensionName, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME) == 0;
    if (hasCoopMat2)
      extensions.push_back(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME);
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV coopMat2Features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
    coopMat2Features.cooperativeMatrixWorkgroupScope = VK_TRUE;
    coopMat2Features.cooperativeMatrixFlexibleDimensions = VK_TRUE;
    coopMat2Features.cooperativeMatrixTensorAddressing = VK_TRUE;

    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features features11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features features13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopMatFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    features.pNext = &features11;
    features11.pNext = &features12;
    features12.pNext = &features13;
    features13.pNext = hasCoopMat ? &coopMatFeatures : nullptr;
    coopMatFeatures.pNext = hasCoopMat2 ? &coopMat2Features : nullptr;
    vkoidn::enableRequiredFeatures(features, features11, features12, features13,
                                   hasCoopMat ? &coopMatFeatures : nullptr);
    features12.hostQueryReset = VK_TRUE;

    const float priority = 1.f;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = queueFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    deviceInfo.pNext = &features;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.enabledExtensionCount = uint32_t(extensions.size());
    deviceInfo.ppEnabledExtensionNames = extensions.data();
    VK_CHECK(vkCreateDevice(physicalDevice, &deviceInfo, nullptr, &device));
    vkGetDeviceQueue(device, queueFamily, 0, &queue);

    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.queueFamilyIndex = queueFamily;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool));
  }

  void destroy()
  {
    if (device)
    {
      vkDestroyCommandPool(device, commandPool, nullptr);
      vkDestroyDevice(device, nullptr);
    }
    if (messenger)
    {
      auto destroyMessenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
      destroyMessenger(instance, messenger, nullptr);
    }
    if (instance)
      vkDestroyInstance(instance, nullptr);
    device = VK_NULL_HANDLE;
    messenger = VK_NULL_HANDLE;
    instance = VK_NULL_HANDLE;
  }

  Buffer createBuffer(size_t byteSize, bool hostVisible)
  {
    Buffer b;
    b.byteSize = byteSize;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = byteSize;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VK_CHECK(vkCreateBuffer(device, &info, nullptr, &b.buffer));
    VkMemoryRequirements reqs;
    vkGetBufferMemoryRequirements(device, b.buffer, &reqs);
    auto findMemoryType = [&](VkMemoryPropertyFlags flags)
    {
      for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
        if ((reqs.memoryTypeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & flags) == flags)
          return i;
      return UINT32_MAX;
    };
    const VkMemoryPropertyFlags hostFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type;
    if (!hostVisible)
      type = findMemoryType(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    else if ((type = findMemoryType(hostFlags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) == UINT32_MAX)
      type = findMemoryType(hostFlags); // cached memory is faster to read, but optional
    if (type == UINT32_MAX)
      throw std::runtime_error("no suitable memory type");
    VkMemoryAllocateFlagsInfo allocFlags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    allocFlags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocInfo.pNext = &allocFlags;
    allocInfo.allocationSize = reqs.size;
    allocInfo.memoryTypeIndex = type;
    VK_CHECK(vkAllocateMemory(device, &allocInfo, nullptr, &b.memory));
    VK_CHECK(vkBindBufferMemory(device, b.buffer, b.memory, 0));
    if (hostVisible)
      VK_CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped));
    VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    addressInfo.buffer = b.buffer;
    b.address = vkGetBufferDeviceAddress(device, &addressInfo);
    return b;
  }

  void destroyBuffer(Buffer& b)
  {
    vkDestroyBuffer(device, b.buffer, nullptr);
    vkFreeMemory(device, b.memory, nullptr);
    b = Buffer();
  }

  struct ImageResource
  {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
  };

  // Storage image (RGBA) usable by vk_oidn
  ImageResource createImage(uint32_t width, uint32_t height, VkFormat format)
  {
    ImageResource res;
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {width, height, 1};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(device, &info, nullptr, &res.image));
    VkMemoryRequirements reqs;
    vkGetImageMemoryRequirements(device, res.image, &reqs);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < memProps.memoryTypeCount && type == UINT32_MAX; ++i)
      if ((reqs.memoryTypeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
        type = i;
    VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocInfo.allocationSize = reqs.size;
    allocInfo.memoryTypeIndex = type;
    VK_CHECK(vkAllocateMemory(device, &allocInfo, nullptr, &res.memory));
    VK_CHECK(vkBindImageMemory(device, res.image, res.memory, 0));
    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = res.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(device, &viewInfo, nullptr, &res.view));
    return res;
  }

  void destroyImage(ImageResource& r)
  {
    vkDestroyImageView(device, r.view, nullptr);
    vkDestroyImage(device, r.image, nullptr);
    vkFreeMemory(device, r.memory, nullptr);
    r = ImageResource();
  }

  static void toGeneralLayout(VkCommandBuffer cmd, VkImage image)
  {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b);
  }

  VkCommandBuffer beginCommands()
  {
    VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocInfo.commandPool = commandPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(device, &allocInfo, &cmd));
    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));
    return cmd;
  }

  void submitAndWait(VkCommandBuffer cmd)
  {
    VK_CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    VK_CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));
    vkFreeCommandBuffers(device, commandPool, 1, &cmd);
  }

  static void barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags srcAccess,
                      VkPipelineStageFlags dst, VkAccessFlags dstAccess)
  {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, nullptr, 0, nullptr);
  }
};

// Runs the filter for some seconds, with many short submissions like a real-time application. Drivers can optimize
// the shaders in the background, and replace those in use after several seconds: the output of a denoising after this
// function checks the final shaders, not only the first ones.
inline void soak(App& app, vkoidn::Denoiser& denoiser, const vkoidn::DenoiseInputs& inputs, double seconds)
{
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  size_t numRuns = 0;
  while (std::chrono::duration<double>(Clock::now() - start).count() < seconds)
  {
    VkCommandBuffer cmd = app.beginCommands();
    for (int run = 0; run < 4; ++run, ++numRuns)
    {
      const vkoidn::Result result = denoiser.cmdDenoise(cmd, inputs);
      if (result != vkoidn::Result::eSuccess)
        throw std::runtime_error(std::string("cmdDenoise failed: ") + vkoidn::getResultString(result));
    }
    app.submitAndWait(cmd);
  }
  printf("Soak: %zu runs in %.0f s\n", numRuns, seconds);
}

// Writes all intermediate tensors of a viewport filter (see debug_tensors.h)
// Also saves the output, which has the specified number of 32-bit float channels
inline void saveTensors(App& app, const vkoidn::Denoiser& denoiser, const std::string& dir, const std::vector<float>& output,
                        int W, int H, int C)
{
  vkoidn::DebugTensor outputTensor;
  outputTensor.H = H;
  outputTensor.W = W;
  outputTensor.C = C;
  outputTensor.channelByteSize = 4;
  saveNPY(dir + "/output.npy", outputTensor, output.data());
  for (const vkoidn::DebugTensor& tensor : vkoidn::getDebugTensors(denoiser))
  {
    const size_t byteSize = size_t(tensor.H) * tensor.W * tensor.C * tensor.channelByteSize;
    Buffer readback = app.createBuffer(byteSize, true);
    VkCommandBuffer cmd = app.beginCommands();
    VkBufferCopy region{tensor.offset, 0, byteSize};
    vkCmdCopyBuffer(cmd, tensor.buffer, readback.buffer, 1, &region);
    app.submitAndWait(cmd);
    if (tensor.blocks) // [C / 32][H][W][32] -> [H][W][C]
    {
      const uint8_t* src = static_cast<const uint8_t*>(readback.mapped);
      const size_t numPixels = size_t(tensor.H) * tensor.W;
      std::vector<uint8_t> data(byteSize);
      for (size_t c = 0; c < size_t(tensor.C); ++c)
        for (size_t i = 0; i < numPixels; ++i)
          data[i * tensor.C + c] = src[(c / 32 * numPixels + i) * 32 + c % 32];
      saveNPY(dir + "/" + tensor.name + ".npy", tensor, data.data());
    }
    else
      saveNPY(dir + "/" + tensor.name + ".npy", tensor, readback.mapped);
    app.destroyBuffer(readback);
  }
}
