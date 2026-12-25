// Copyright 2026 NVIDIA Corporation
// SPDX-License-Identifier: Apache-2.0

// Access to the intermediate tensors of the viewport filters, to compare them with the reference
// implementation (tests/scripts/kpunet_reference.py). Not part of the public API.

#pragma once

#include "vk_oidn/vk_oidn.h"
#include <string>
#include <vector>

namespace vkoidn {

  struct DebugTensor
  {
    std::string name;
    VkBuffer buffer = VK_NULL_HANDLE;
    size_t offset = 0;
    int H = 0, W = 0;
    int C = 0;               // stored channels (HWC)
    int channelByteSize = 1; // 1: u8, 2: f16, 4: f32
    bool blocks = false;     // stored as [C / 32][H][W][32] instead of [H][W][C]
  };

  // The content of the tensors is preserved after the execution only if the environment variable
  // VK_OIDN_KEEP_TENSORS=1 is set when the denoiser is created (otherwise they share memory)
  std::vector<DebugTensor> getDebugTensors(const Denoiser& denoiser);

} // namespace vkoidn
