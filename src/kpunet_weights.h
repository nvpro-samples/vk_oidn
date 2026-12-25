// Copyright 2026 NVIDIA Corporation
// SPDX-License-Identifier: Apache-2.0

// Packed weights of the viewport filters (produced by tools/pack_kpunet_weights.py, which documents
// the layouts of the tensors)
//
// All values are little-endian. The file consists of:
//   - KpunetWeightsHeader
//   - KpunetWeightsTensor[numTensors]
//   - data section at dataOffset (256-byte aligned), which is uploaded to the GPU as is

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace vkoidn {

  constexpr char     kpunetWeightsMagic[8] = {'V', 'K', 'O', 'I', 'D', 'N', 'K', '1'};
  constexpr uint32_t kpunetWeightsVersion  = 1;

  struct KpunetWeightsHeader
  {
    char     magic[8];
    uint32_t version;
    uint32_t headerByteSize; // sizeof(KpunetWeightsHeader)
    uint32_t numTensors;
    uint32_t reserved[5];
    uint64_t dataOffset;     // offset of the data section in the file
    uint64_t dataByteSize;   // size of the data section
    uint64_t reserved2;
  };

  struct KpunetWeightsTensor
  {
    char     name[32];       // null-terminated
    uint32_t type;           // 0: s8, 1: f16, 2: f32
    uint32_t dims[4];        // logical dimensions, before packing
    uint32_t offset;         // in the data section
    uint32_t byteSize;
    uint32_t reserved;
  };

  static_assert(sizeof(KpunetWeightsHeader) == 64, "unexpected KpunetWeightsHeader size");
  static_assert(sizeof(KpunetWeightsTensor) == 64, "unexpected KpunetWeightsTensor size");

  // Validated view of packed weights (does not own the memory)
  struct KpunetWeights
  {
    const KpunetWeightsHeader* header = nullptr;
    const KpunetWeightsTensor* tensors = nullptr;
    const uint8_t* data = nullptr;
    size_t dataByteSize = 0;

    // Returns whether the blob is a valid file
    bool parse(const void* blob, size_t byteSize)
    {
      if (!blob || byteSize < sizeof(KpunetWeightsHeader))
        return false;
      header = static_cast<const KpunetWeightsHeader*>(blob);
      if (memcmp(header->magic, kpunetWeightsMagic, sizeof(kpunetWeightsMagic)) != 0 ||
          header->version != kpunetWeightsVersion || header->headerByteSize != sizeof(KpunetWeightsHeader) ||
          header->numTensors > (byteSize - sizeof(KpunetWeightsHeader)) / sizeof(KpunetWeightsTensor) ||
          header->dataOffset > byteSize || header->dataByteSize > byteSize - header->dataOffset ||
          header->dataOffset < sizeof(KpunetWeightsHeader) + header->numTensors * sizeof(KpunetWeightsTensor))
        return false;
      tensors = reinterpret_cast<const KpunetWeightsTensor*>(header + 1);
      data = static_cast<const uint8_t*>(blob) + header->dataOffset;
      dataByteSize = size_t(header->dataByteSize);
      for (uint32_t i = 0; i < header->numTensors; ++i)
      {
        const KpunetWeightsTensor& t = tensors[i];
        if (t.name[sizeof(t.name) - 1] != 0 || t.offset > dataByteSize || t.byteSize > dataByteSize - t.offset ||
            t.offset % 256 != 0 || !isValid(t))
          return false;
      }
      return true;
    }

    // Returns whether the type and the size of a tensor are those of its dimensions after packing, so that the
    // kernels cannot read past its end
    static bool isValid(const KpunetWeightsTensor& t)
    {
      uint64_t count = 1;
      for (uint32_t dim : t.dims)
      {
        if (dim == 0 || dim > 4096)
          return false;
        count *= dim; // cannot overflow
      }

      const std::string name = t.name;
      auto endsWith = [&](const std::string& s) { return name.size() >= s.size() && name.compare(name.size() - s.size(), s.size(), s) == 0; };
      const bool embed = name.compare(0, 6, "embed.") == 0;
      const uint64_t N = (uint64_t(t.dims[0]) + 15) / 16 * 16;
      if (endsWith(".weight"))
      {
        const uint64_t blockK = embed ? 16 : 32;
        const uint64_t K = (uint64_t(t.dims[1]) + blockK - 1) / blockK * blockK;
        return t.type == (embed ? 1u : 0u) && t.byteSize == N * K * t.dims[2] * t.dims[3] * (embed ? 2 : 1);
      }
      if (endsWith(".scale")) // scale and bias, in 16 rows
        return t.type == 2 && count == t.dims[0] && t.byteSize == N * 2 * 16 * 4;
      if (endsWith(".bias"))
        return t.type == 2 && count == t.dims[0] && t.byteSize == N * 16 * 4;
      return t.type == 2 && t.byteSize == count * 4;
    }

    // Returns the tensor with the specified name, or nullptr
    const KpunetWeightsTensor* find(const std::string& name) const
    {
      for (uint32_t i = 0; i < header->numTensors; ++i)
        if (name == tensors[i].name)
          return &tensors[i];
      return nullptr;
    }
  };

} // namespace vkoidn
