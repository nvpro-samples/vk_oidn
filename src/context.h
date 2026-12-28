// Copyright 2026 NVIDIA Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "vk_oidn/vk_oidn.h"
#include "vulkan_funcs.h"
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace vkoidn {

// Buffer with its own memory allocation and device address
struct GpuBuffer
{
  VkBuffer        buffer   = VK_NULL_HANDLE;
  VkDeviceMemory  memory   = VK_NULL_HANDLE;
  VkDeviceAddress address  = 0;
  void*           mapped   = nullptr;  // host pointer if host visible
  VkDeviceSize    byteSize = 0;
};

class ContextImpl final : public Context
{
public:
  ~ContextImpl() override;

  Result init(const ContextCreateInfo& createInfo);

  bool        isCooperativeMatrixEnabled() const override { return coopMat; }
  const char* getDeviceName() const override { return deviceName.c_str(); }
  bool        areImageViewsSupported() const override { return imagePipelineLayout != VK_NULL_HANDLE; }

  // Number of image views that the kernels can use: 8, or 4 if the device supports fewer storage images, which
  // is not enough for the temporal viewport filter
  uint32_t getMaxImageViews() const { return imagePipelineLayout ? numImageViews : 0; }

  const VulkanFuncs& getFuncs() const { return fn; }
  VkDevice           getDevice() const { return device; }
  bool               hasCoopMatAccF16() const { return coopMatAccF16; }
  bool               hasCoopMatInt8() const { return coopMatInt8; }  // u8 x s8 -> s32
  // Which elements of the matrices belong to an invocation is up to the implementation. The kernels of kpblock.slang
  // need the layout that has been observed on NVIDIA GPUs, which is checked on the device.
  enum class MatrixLayout
  {
    eUnknown = 0,
    eDirect  = 1,
    eOther   = 2
  };
  MatrixLayout getMatrixLayout() const;
  bool         useBlockKernelsForAllSizes() const { return blockKernelsForAllSizes; }
  Result cmdCheckMatrixLayout(VkCommandBuffer cmd);  // the result is available once the commands have been executed

  bool                         useCoopMat2() const { return coopMat2; }  // experimental
  uint32_t                     getSubgroupSize() const { return subgroupSize; }
  float                        getTimestampPeriod() const { return timestampPeriod; }
  const VkAllocationCallbacks* getAllocator() const { return allocator; }

  // Memory
  Result createBuffer(VkDeviceSize byteSize, bool hostVisible, GpuBuffer& buffer);
  void   destroyBuffer(GpuBuffer& buffer);

  // Returns a compute pipeline (cached) for the kernel with the specified name and
  // specialization constants (constant_id = index)
  // Kernels using image views (imageIO) use a pipeline layout with a push descriptor set.
  Result getPipeline(const std::string&           kernelName,
                     const std::vector<uint32_t>& specConstants,
                     bool                         requireFullSubgroups,
                     VkPipeline&                  pipeline,
                     bool                         imageIO = false);

  // Creates pipelines at the same time, such that getPipeline finds them. Compiling the shaders takes seconds if
  // they are not in the cache of the driver. Errors and exceptions are left to the following getPipeline, which tries again.
  struct PipelineRequest
  {
    std::string           kernelName;
    std::vector<uint32_t> specConstants;
    bool                  requireFullSubgroups;
    bool                  imageIO;
  };
  void createPipelines(const std::vector<PipelineRequest>& requests);

  // Records the push descriptors of the image views (color, albedo, normal, output, and for the temporal
  // viewport filter specular albedo, roughness, depth, motion) for the kernels using image views
  static constexpr uint32_t maxImageViews = 8;
  void                      cmdPushImageViews(VkCommandBuffer cmd, const VkImageView* views, uint32_t count = 4) const;

  // Records a dispatch followed by a compute -> compute memory barrier
  void cmdDispatch(VkCommandBuffer cmd,
                   VkPipeline      pipeline,
                   const void*     params,
                   uint32_t        paramsByteSize,
                   uint32_t        numGroupsX,
                   uint32_t        numGroupsY,
                   uint32_t        numGroupsZ,
                   bool            imageIO = false) const;

  template <typename Params>
  void cmdDispatch(VkCommandBuffer cmd,
                   VkPipeline      pipeline,
                   const Params&   params,
                   uint32_t        numGroupsX,
                   uint32_t        numGroupsY,
                   uint32_t        numGroupsZ,
                   bool            imageIO = false) const
  {
    cmdDispatch(cmd, pipeline, &params, uint32_t(sizeof(Params)), numGroupsX, numGroupsY, numGroupsZ, imageIO);
  }

  void cmdComputeBarrier(VkCommandBuffer cmd) const;

private:
  int findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const;

  VulkanFuncs                      fn;
  VkPhysicalDevice                 physicalDevice      = VK_NULL_HANDLE;
  VkDevice                         device              = VK_NULL_HANDLE;
  VkPipelineCache                  pipelineCache       = VK_NULL_HANDLE;
  const VkAllocationCallbacks*     allocator           = nullptr;
  VkPipelineLayout                 pipelineLayout      = VK_NULL_HANDLE;
  VkDescriptorSetLayout            imageSetLayout      = VK_NULL_HANDLE;  // push descriptors (image views)
  VkPipelineLayout                 imagePipelineLayout = VK_NULL_HANDLE;
  uint32_t                         numImageViews       = 0;
  VkPhysicalDeviceMemoryProperties memProps{};
  VkDeviceSize                     maxBufferByteSize = ~VkDeviceSize(0);
  std::string                      deviceName;

  // Capabilities
  bool      coopMat                 = false;
  bool      coopMatAccF16           = false;
  bool      coopMatInt8             = false;
  bool      coopMat2                = false;
  bool      directKernels           = false;  // kpblock.slang, if the layout of the matrices is the right one
  bool      blockKernelsForAllSizes = false;
  GpuBuffer matrixLayoutBuffer;  // host visible: MatrixLayout
  bool      floatControls16     = false;
  bool      subgroupSizeControl = false;
  uint32_t  subgroupSize        = 32;
  float     timestampPeriod     = 1.f;

  std::mutex                                  pipelineMutex;
  std::unordered_map<std::string, VkPipeline> pipelines;
};

}  // namespace vkoidn
