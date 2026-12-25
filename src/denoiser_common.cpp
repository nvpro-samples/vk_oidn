// Copyright 2026 NVIDIA Corporation
// Portions Copyright 2018 Intel Corporation (Open Image Denoise), modified by NVIDIA
// SPDX-License-Identifier: Apache-2.0

#include "denoiser_common.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace vkoidn {

  // -----------------------------------------------------------------------------------------------
  // Images
  // -----------------------------------------------------------------------------------------------

  ImageParams getImageParams(const BufferImage& image, uint32_t width)
  {
    const uint32_t elementSize = (image.format == Format::eHalf) ? 2 : 4;
    const uint32_t pixelByteStride = image.pixelByteStride ? image.pixelByteStride : image.channels * elementSize;
    const uint32_t rowByteStride = image.rowByteStride ? image.rowByteStride : width * pixelByteStride;

    ImageParams params;
    params.ptr = image.address;
    params.hByteStride = rowByteStride;
    params.fmt = pixelByteStride | (image.channels << 24) | (image.format == Format::eHalf ? (1u << 28) : 0u);
    return params;
  }

  bool isValidImage(const BufferImage& image, uint32_t minChannels, uint32_t maxChannels)
  {
    const uint32_t elementSize = (image.format == Format::eHalf) ? 2 : 4;
    return image.address != 0 && image.channels >= minChannels && image.channels <= maxChannels &&
           image.pixelByteStride < (1u << 24) &&
           (image.pixelByteStride == 0 || image.pixelByteStride >= image.channels * elementSize) &&
           (image.address % elementSize) == 0;
  }

  bool isHalfFormat(VkFormat format)
  {
    return format == VK_FORMAT_R16G16B16A16_SFLOAT || format == VK_FORMAT_R16G16B16_SFLOAT ||
           format == VK_FORMAT_R16G16_SFLOAT || format == VK_FORMAT_R16_SFLOAT;
  }

  // -----------------------------------------------------------------------------------------------
  // Memory
  // -----------------------------------------------------------------------------------------------

  size_t planScratchMemory(const std::vector<ScratchTensor*>& tensors)
  {
    // Largest tensors first, at the lowest offset not overlapping in memory with any already placed
    // tensor whose lifetime overlaps
    std::vector<ScratchTensor*> order = tensors;
    for (ScratchTensor* t : order)
      t->byteSize = roundUp(t->byteSize, memoryAlignment);
    std::stable_sort(order.begin(), order.end(),
                     [](const ScratchTensor* a, const ScratchTensor* b) { return a->byteSize > b->byteSize; });

    std::vector<const ScratchTensor*> placed;
    size_t totalByteSize = 0;
    for (ScratchTensor* tensor : order)
    {
      // Collect the memory ranges of the live placed tensors, sorted by offset
      std::vector<std::pair<size_t, size_t>> ranges;
      for (const ScratchTensor* other : placed)
      {
        if (other->first <= tensor->last && tensor->first <= other->last)
          ranges.push_back({other->offset, other->offset + other->byteSize});
      }
      std::sort(ranges.begin(), ranges.end());

      size_t offset = 0;
      for (const auto& r : ranges)
      {
        if (offset + tensor->byteSize <= r.first)
          break;
        offset = std::max(offset, r.second);
      }

      tensor->offset = offset;
      totalByteSize = std::max(totalByteSize, offset + tensor->byteSize);
      placed.push_back(tensor);
    }

    return totalByteSize;
  }

  // -----------------------------------------------------------------------------------------------
  // Autoexposure
  // -----------------------------------------------------------------------------------------------

  Result Autoexposure::init(int height, int width)
  {
    H = height;
    W = width;

    Result result;
    if ((result = ctx.getPipeline("autoexposure_downsample", {}, false, downsamplePipeline)) != Result::eSuccess ||
        (result = ctx.getPipeline("autoexposure_reduce", {}, false, reducePipeline)) != Result::eSuccess ||
        (result = ctx.getPipeline("autoexposure_reduce_final", {}, false, reduceFinalPipeline)) != Result::eSuccess ||
        (ctx.areImageViewsSupported() &&
         ((result = ctx.getPipeline("autoexposure_downsample_image", {}, false, downsampleImagePipeline, true)) != Result::eSuccess ||
          (result = ctx.getPipeline("exposure_copy_image", {}, false, copyPipeline, true)) != Result::eSuccess)))
      return result;

    numBinsH = ceilDiv(H, autoexposureMaxBinSize);
    numBinsW = ceilDiv(W, autoexposureMaxBinSize);
    const int numBins = numBinsH * numBinsW;
    numGroups = std::min(ceilDiv(numBins, autoexposureGroupSize), autoexposureGroupSize);
    const size_t byteSize = roundUp(size_t(numBins) * 4 + size_t(numGroups) * 8, memoryAlignment) + memoryAlignment;
    return ctx.createBuffer(byteSize, false, buffer);
  }

  void Autoexposure::cmdCompute(VkCommandBuffer cmd, const ImageParams& color, const VkImageView* views, float weight) const
  {
    const int numBins = numBinsH * numBinsW;
    const uint64_t bins   = buffer.address;
    const uint64_t sums   = bins + uint64_t(numBins) * 4;
    const uint64_t counts = sums + uint64_t(numGroups) * 4;

    AutoexposureDownsampleParams downsample{};
    downsample.src = color.ptr;
    downsample.bins = bins;
    downsample.srcHStride = color.hByteStride;
    downsample.srcFmt = color.fmt;
    downsample.H = H;
    downsample.W = W;
    if (views)
    {
      ctx.cmdPushImageViews(cmd, views);
      ctx.cmdDispatch(cmd, downsampleImagePipeline, downsample, uint32_t(numBinsW), uint32_t(numBinsH), 1, true);
    }
    else
      ctx.cmdDispatch(cmd, downsamplePipeline, downsample, uint32_t(numBinsW), uint32_t(numBinsH), 1);

    AutoexposureReduceParams reduce{};
    reduce.bins = bins;
    reduce.sums = sums;
    reduce.counts = counts;
    reduce.size = numBins;
    ctx.cmdDispatch(cmd, reducePipeline, reduce, uint32_t(numGroups), 1, 1);

    AutoexposureReduceFinalParams reduceFinal{};
    reduceFinal.sums = sums;
    reduceFinal.counts = counts;
    reduceFinal.result = getResultAddress();
    reduceFinal.size = numGroups;
    reduceFinal.weight = weight;
    ctx.cmdDispatch(cmd, reduceFinalPipeline, reduceFinal, 1, 1, 1);
  }

  void Autoexposure::cmdCopyFrom(VkCommandBuffer cmd, VkImageView view) const
  {
    ctx.cmdPushImageViews(cmd, &view, 1);
    ctx.cmdDispatch(cmd, copyPipeline, ExposureCopyParams{getResultAddress()}, 1, 1, 1, true);
  }

  // -----------------------------------------------------------------------------------------------
  // Profiler
  // -----------------------------------------------------------------------------------------------

  Profiler::~Profiler()
  {
    if (!queryPool)
      return;
    collect();
    if (count > 0)
    {
      double total = 0;
      printf("vk_oidn profile (%s, %d run(s)):\n", title.c_str(), count);
      for (size_t i = 0; i < names.size(); ++i)
      {
        printf("  %-14s %8.3f ms\n", names[i].c_str(), times[i] / count);
        total += times[i] / count;
      }
      printf("  %-14s %8.3f ms\n", "total", total);
    }
    ctx.getFuncs().vkDestroyQueryPool(ctx.getDevice(), queryPool, ctx.getAllocator());
  }

  void Profiler::init(const std::vector<std::string>& stepNames)
  {
    if (!getenv("VK_OIDN_PROFILE") || atoi(getenv("VK_OIDN_PROFILE")) <= 0)
      return;
    names = stepNames;
    times.assign(names.size(), 0.);

    VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queryInfo.queryCount = uint32_t(names.size()) * 2;
    if (ctx.getFuncs().vkCreateQueryPool(ctx.getDevice(), &queryInfo, ctx.getAllocator(), &queryPool) != VK_SUCCESS)
      queryPool = VK_NULL_HANDLE;
  }

  void Profiler::cmdBegin(VkCommandBuffer cmd)
  {
    if (!queryPool)
      return;
    // Profile one execution at a time
    collect();
    if (!pending)
    {
      ctx.getFuncs().vkCmdResetQueryPool(cmd, queryPool, 0, uint32_t(names.size()) * 2);
      active = true;
      pending = true;
    }
  }

  void Profiler::cmdTimestamp(VkCommandBuffer cmd, uint32_t query)
  {
    if (active)
      ctx.getFuncs().vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, query);
  }

  void Profiler::collect()
  {
    if (!pending)
      return;
    std::vector<uint64_t> timestamps(names.size() * 2);
    if (ctx.getFuncs().vkGetQueryPoolResults(ctx.getDevice(), queryPool, 0, uint32_t(timestamps.size()),
                                             timestamps.size() * sizeof(uint64_t), timestamps.data(),
                                             sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
      return; // not available yet

    // The results are still those of the previous execution until the reset recorded by cmdBegin is executed
    if (timestamps[0] == lastTimestamp)
      return;
    lastTimestamp = timestamps[0];

    for (size_t i = 0; i < times.size(); ++i)
      times[i] += double(timestamps[i * 2 + 1] - timestamps[i * 2]) * ctx.getTimestampPeriod() * 1e-6;
    ++count;
    pending = false;
  }

} // namespace vkoidn
