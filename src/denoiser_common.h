// Copyright 2026 NVIDIA Corporation
// Portions Copyright 2018 Intel Corporation (Open Image Denoise), modified by NVIDIA
// SPDX-License-Identifier: Apache-2.0

// Shared by the denoiser implementations

#pragma once

#include "context.h"
#include "kernel_params.h"
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace vkoidn {

constexpr size_t memoryAlignment = 256;

template <typename T>
T ceilDiv(T a, T b)
{
  return (a + b - 1) / b;
}
template <typename T>
T roundUp(T a, T b)
{
  return ceilDiv(a, b) * b;
}

// Transfer functions (must match the shaders)
enum class Transfer
{
  Linear = 0,
  SRGB   = 1,
  PU     = 2
};

inline float puForward(float y)
{
  const float a = 1.41283765e+03f, b = 1.64593172e+00f, c = 4.31384981e-01f, d = -2.94139609e-03f;
  const float e = 1.92653254e-01f, f = 6.26026094e-03f, g = 9.98620152e-01f;
  const float y0 = 1.57945760e-06f, y1 = 3.22087631e-02f;
  if(y <= y0)
    return a * y;
  else if(y <= y1)
    return b * std::pow(y, c) + d;
  else
    return e * std::log(y + f) + g;
}

// Images of the application
ImageParams getImageParams(const BufferImage& image, uint32_t width);
bool        isValidImage(const BufferImage& image, uint32_t minChannels = 1, uint32_t maxChannels = 3);
bool        isHalfFormat(VkFormat format);

// Tensor in a scratch buffer, alive from the step that writes it to the last step that reads it
struct ScratchTensor
{
  size_t byteSize = 0;
  size_t offset   = 0;
  int    first    = 0;
  int    last     = 0;
};

// Assigns the offsets of tensors, sharing the memory of those that are not alive at the same time.
// Returns the size of the scratch buffer.
size_t planScratchMemory(const std::vector<ScratchTensor*>& tensors);

// Exposure of HDR images, computed on the GPU
class Autoexposure
{
public:
  explicit Autoexposure(ContextImpl& context)
      : ctx(context)
  {
  }
  ~Autoexposure() { ctx.destroyBuffer(buffer); }

  Result init(int H, int W);

  // Records the computation of the exposure of a buffer image, or of the color view if views is not null.
  // With a weight less than 1, the result is averaged with the previous one.
  void cmdCompute(VkCommandBuffer cmd, const ImageParams& color, const VkImageView* views, float weight = 1.f) const;

  // Records the copy of the exposure from the first texel of an image view to the result
  void cmdCopyFrom(VkCommandBuffer cmd, VkImageView view) const;

  uint64_t getResultAddress() const { return buffer.address + buffer.byteSize - memoryAlignment; }
  size_t   getResultOffset() const { return size_t(buffer.byteSize) - memoryAlignment; }
  VkBuffer getBuffer() const { return buffer.buffer; }
  size_t   getByteSize() const { return size_t(buffer.byteSize); }

private:
  ContextImpl& ctx;
  int          H = 0, W = 0;
  int          numBinsH = 0, numBinsW = 0, numGroups = 0;
  VkPipeline   downsamplePipeline      = VK_NULL_HANDLE;
  VkPipeline   downsampleImagePipeline = VK_NULL_HANDLE;
  VkPipeline   reducePipeline          = VK_NULL_HANDLE;
  VkPipeline   reduceFinalPipeline     = VK_NULL_HANDLE;
  VkPipeline   copyPipeline            = VK_NULL_HANDLE;
  GpuBuffer    buffer;  // bins, partial sums and result
};

// GPU time of the steps of a denoiser (VK_OIDN_PROFILE=1), averaged over the executions and printed
// when it is destroyed
class Profiler
{
public:
  Profiler(ContextImpl& context, const std::string& title)
      : ctx(context)
      , title(title)
  {
  }
  ~Profiler();

  // Does nothing if profiling is not enabled
  void init(const std::vector<std::string>& names);

  // Begins an execution: collects the results of the previous one, if available
  void cmdBegin(VkCommandBuffer cmd);
  void end() { active = false; }
  void cmdStepBegin(VkCommandBuffer cmd, size_t step) { cmdTimestamp(cmd, uint32_t(step * 2)); }
  void cmdStepEnd(VkCommandBuffer cmd, size_t step) { cmdTimestamp(cmd, uint32_t(step * 2 + 1)); }

private:
  void cmdTimestamp(VkCommandBuffer cmd, uint32_t query);
  void collect();

  static constexpr int maxSamples = 200;  // only the last ones: drivers may still optimize the shaders in the first seconds

  ContextImpl&                     ctx;
  std::string                      title;
  VkQueryPool                      queryPool = VK_NULL_HANDLE;
  std::vector<std::string>         names;
  std::vector<std::vector<double>> times;              // msec per step, of the last maxSamples executions
  uint64_t                         lastTimestamp = 0;  // first timestamp of the last collected execution
  int                              count         = 0;
  bool                             pending       = false;
  bool                             active        = false;
};

// Creates the implementation of the viewport filters
Result createViewportDenoiser(ContextImpl&               context,
                              VkCommandBuffer            cmd,
                              const DenoiserCreateInfo&  createInfo,
                              std::unique_ptr<Denoiser>& denoiser);

}  // namespace vkoidn
