// Copyright 2026 NVIDIA Corporation
// Portions Copyright 2018 Intel Corporation (Open Image Denoise), modified by NVIDIA
// SPDX-License-Identifier: Apache-2.0

#include "denoiser_common.h"
#include "weights.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace vkoidn {

  namespace
  {
    constexpr int minTileAlignment = 16;           // spatial alignment of the tiles in pixels
    constexpr int defaultMaxTileSize = 2160 * 2160; // default maximum number of pixels per tile

    // Smallest integer >= a with remainder c when divided by b
    int roundUp(int a, int b, int c) { return (a + b - c - 1) / b * b + c; }

    float srgbForward(float y)
    {
      return (y <= 0.0031308f) ? (12.92f * y) : (1.055f * std::pow(y, 1.f / 2.4f) - 0.055f);
    }

    float halfToFloat(uint16_t h)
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

    // Converts to FP16 with round-to-nearest-even
    uint16_t floatToHalf(float f)
    {
      uint32_t x;
      memcpy(&x, &f, 4);
      const uint32_t sign = (x >> 16) & 0x8000;
      const int exp = int((x >> 23) & 0xFF) - 127 + 15;
      uint32_t mant = x & 0x7FFFFF;
      if (((x >> 23) & 0xFF) == 0xFF)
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
        const uint32_t rem = mant & ((1u << shift) - 1), halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (h & 1)))
          ++h;
        return uint16_t(sign | h);
      }
      uint32_t h = (uint32_t(exp) << 10) | (mant >> 13);
      const uint32_t rem = mant & 0x1FFF;
      if (rem > 0x1000 || (rem == 0x1000 && (h & 1)))
        ++h; // may carry into the exponent, which is correct
      return uint16_t(sign | h);
    }
  }

  // -----------------------------------------------------------------------------------------------
  // DenoiserImpl
  // -----------------------------------------------------------------------------------------------

  class DenoiserImpl final : public Denoiser
  {
  public:
    explicit DenoiserImpl(ContextImpl& context) : ctx(context) {}
    ~DenoiserImpl() override;

    Result init(VkCommandBuffer cmd, const DenoiserCreateInfo& createInfo);

    Result cmdDenoise(VkCommandBuffer cmd, const DenoiseInputs& inputs) override;
    uint64_t getMemoryUsage() const override;
    uint32_t getTileCount() const override { return uint32_t(tileCountH * tileCountW); }
    const char* getWeightsName() const override { return weightsName.c_str(); }

  private:
    // Tensor: f16 HWC with padded channels, allocated in the scratch buffer
    // The steps are the layers, input processing (-1) and output processing (numLayers).
    struct Tensor : ScratchTensor
    {
      int C = 0, H = 0, W = 0;
    };

    struct Layer
    {
      WeightsLayer desc;
      int convH = 0, convW = 0;    // convolution resolution
      int src0 = 0, src1 = -1;     // tensor indices
      int dst = 0;                 // tensor index
      int tileW = 0, tileH = 0;    // kernel workgroup tile
      int numFrags = 1;            // output blocks per workgroup (cooperative matrices)
      VkPipeline pipeline = VK_NULL_HANDLE;

      // Sub-pixel decomposition of the upsampled first source (weights in extraBuffer)
      bool subpixel = false;
      uint64_t subpixelWeightOffset = 0;

      // Experimental VK_NV_cooperative_matrix2 kernel
      bool cm2 = false;
      int cm2BN = 0;               // output channels per workgroup
      uint64_t cm2WeightOffset = 0; // [tap][K][N] f16 weights in extraBuffer
      uint64_t cm2BiasOffset = 0;   // [N] f32 bias in extraBuffer
    };

    // Computes the tensor shapes and the scratch memory plan for the current tile size
    size_t planMemory();
    Result createPipelines(bool accF16);

    ContextImpl& ctx;
    DenoiserCreateInfo info;
    std::string weightsName;
    std::vector<uint8_t> weightsBlob; // copy of the packed weights (header + layers + data)
    Weights weights;

    Transfer transfer = Transfer::Linear;
    float normScale = 1.f, rcpNormScale = 1.f;
    bool accF16 = false; // FP16 accumulation in the convolutions

    // Tiling
    int H = 0, W = 0;
    int tileH = 0, tileW = 0, tilePadH = 0, tilePadW = 0;
    int tileCountH = 1, tileCountW = 1;
    int tileOverlap = 0;

    std::vector<Tensor> tensors; // 0 = network input, i + 1 = output of layer i
    std::vector<Layer> layers;
    size_t scratchByteSize = 0;

    std::unique_ptr<Autoexposure> autoexposure; // HDR only

    // Pipelines
    VkPipeline inputPipeline = VK_NULL_HANDLE;
    VkPipeline outputPipeline = VK_NULL_HANDLE;

    // Pipelines for image view inputs/outputs (if supported)
    VkPipeline inputImagePipeline = VK_NULL_HANDLE;
    VkPipeline outputImagePipeline = VK_NULL_HANDLE;

    // GPU memory
    GpuBuffer weightBuffer;
    GpuBuffer stagingBuffer; // weights upload
    GpuBuffer scratchBuffer; // tensors
    GpuBuffer extraBuffer;   // repacked weights (sub-pixel and experimental coopmat2 kernels)
    GpuBuffer extraStaging;

    std::unique_ptr<Profiler> profiler; // GPU time of the dispatches of the first tile
  };

  Result Denoiser::create(Context& context, VkCommandBuffer cmd, const DenoiserCreateInfo& createInfo,
                          std::unique_ptr<Denoiser>& denoiser)
  {
    denoiser.reset();
    if (createInfo.filter != Filter::eRT)
      return createViewportDenoiser(static_cast<ContextImpl&>(context), cmd, createInfo, denoiser);

    auto impl = std::make_unique<DenoiserImpl>(static_cast<ContextImpl&>(context));
    const Result result = impl->init(cmd, createInfo);
    if (result == Result::eSuccess)
      denoiser = std::move(impl);
    return result;
  }

  DenoiserImpl::~DenoiserImpl()
  {
    ctx.destroyBuffer(weightBuffer);
    ctx.destroyBuffer(stagingBuffer);
    ctx.destroyBuffer(scratchBuffer);
    ctx.destroyBuffer(extraBuffer);
    ctx.destroyBuffer(extraStaging);
  }

  uint64_t DenoiserImpl::getMemoryUsage() const
  {
    return weightBuffer.byteSize + scratchBuffer.byteSize + extraBuffer.byteSize +
           (autoexposure ? autoexposure->getByteSize() : 0);
  }

  size_t DenoiserImpl::planMemory()
  {
    const int numLayers = int(weights.header->numLayers);
    tensors.assign(numLayers + 1, Tensor());
    layers.assign(numLayers, Layer());

    // Network input
    tensors[0].C = int(roundUp(weights.header->inputChannels, 16u));
    tensors[0].H = tileH;
    tensors[0].W = tileW;
    tensors[0].first = -1;
    tensors[0].last = -1;

    for (int i = 0; i < numLayers; ++i)
    {
      Layer& layer = layers[i];
      layer.desc = weights.layers[i];
      layer.src0 = layer.desc.src0 + 1; // weightsSrcInput (-1) -> tensor 0
      layer.src1 = (layer.desc.src1 == weightsSrcNone) ? -1 : layer.desc.src1 + 1;
      layer.dst = i + 1;

      const Tensor& src0 = tensors[layer.src0];
      const bool upsample = (layer.desc.flags & weightsLayerUpsampleSrc0) != 0;
      const bool pool = (layer.desc.flags & weightsLayerPoolDst) != 0;
      layer.convH = upsample ? src0.H * 2 : src0.H;
      layer.convW = upsample ? src0.W * 2 : src0.W;

      Tensor& dst = tensors[layer.dst];
      dst.C = int(layer.desc.outChannels);
      dst.H = pool ? layer.convH / 2 : layer.convH;
      dst.W = pool ? layer.convW / 2 : layer.convW;
      dst.first = i;
      dst.last = i;

      tensors[layer.src0].last = std::max(tensors[layer.src0].last, i);
      if (layer.src1 >= 0)
        tensors[layer.src1].last = std::max(tensors[layer.src1].last, i);
    }
    tensors[numLayers].last = numLayers; // read by the output processing

    std::vector<ScratchTensor*> scratchTensors;
    for (Tensor& tensor : tensors)
    {
      tensor.byteSize = size_t(tensor.C) * tensor.H * tensor.W * 2;
      scratchTensors.push_back(&tensor);
    }
    return planScratchMemory(scratchTensors);
  }

  Result DenoiserImpl::createPipelines(bool accF16)
  {
    Result result;
    if ((result = ctx.getPipeline("input_process", {}, false, inputPipeline)) != Result::eSuccess ||
        (result = ctx.getPipeline("output_process", {}, false, outputPipeline)) != Result::eSuccess)
      return result;

    if (ctx.areImageViewsSupported())
    {
      if ((result = ctx.getPipeline("input_process_image", {}, false, inputImagePipeline, true)) != Result::eSuccess ||
          (result = ctx.getPipeline("output_process_image", {}, false, outputImagePipeline, true)) != Result::eSuccess)
        return result;
    }

    for (Layer& layer : layers)
    {
      const uint32_t upsample = (layer.desc.flags & weightsLayerUpsampleSrc0) ? 1 : 0;
      const uint32_t pool     = (layer.desc.flags & weightsLayerPoolDst) ? 1 : 0;
      const uint32_t relu     = (layer.desc.flags & weightsLayerReLU) ? 1 : 0;
      const int numBlocks = int(layer.desc.outChannels / 16);

      if (ctx.useCoopMat2() && !upsample && !pool && !accF16)
      {
        // EXPERIMENTAL: one workgroup-scope matrix per BM pixels of a row
        const int N = numBlocks * 16;
        const int numSplits = ceilDiv(N, 128);
        const int BN = roundUp(ceilDiv(N, numSplits), 16);
        const int BM = getenv("VK_OIDN_CM2_BM") ? atoi(getenv("VK_OIDN_CM2_BM")) : 64;
        int BK = (layer.desc.inChannels0 % 32 == 0 && layer.desc.inChannels1 % 32 == 0) ? 32 : 16;
        if (getenv("VK_OIDN_CM2_BK"))
        {
          const int requestedBK = atoi(getenv("VK_OIDN_CM2_BK"));
          if (layer.desc.inChannels0 % requestedBK == 0 && layer.desc.inChannels1 % requestedBK == 0)
            BK = requestedBK;
        }
        layer.cm2 = true;
        layer.cm2BN = BN;
        layer.tileW = BM;
        layer.tileH = 1;
        layer.numFrags = BN / 16;
        if ((result = ctx.getPipeline("conv_cm2", {128, 0, 0, relu, uint32_t(BM), uint32_t(BN), uint32_t(BK)},
                                      false, layer.pipeline)) != Result::eSuccess)
          return result;
      }
      else if (ctx.isCooperativeMatrixEnabled() && upsample && !pool &&
               !(getenv("VK_OIDN_SUBPIXEL") && atoi(getenv("VK_OIDN_SUBPIXEL")) == 0))
      {
        // Upsampled first source: sub-pixel decomposition (8x32 pixel tiles)
        const int numTiles = ceilDiv(layer.convW, 32) * ceilDiv(layer.convH, 8) * ceilDiv(numBlocks, 2);
        const int nf = (numBlocks % 2 != 0 || numTiles < 1200) ? 1 : 2;
        layer.subpixel = true;
        layer.tileW = 32;
        layer.tileH = 8;
        layer.numFrags = nf;
        const std::string name = "conv_coopmat_up_nf" + std::to_string(nf) + (accF16 ? "_f16acc" : "");
        const uint32_t workGroupSize = 4 * ctx.getSubgroupSize();
        if ((result = ctx.getPipeline(name, {workGroupSize, upsample, pool, relu}, true, layer.pipeline)) != Result::eSuccess)
          return result;
      }
      else if (ctx.isCooperativeMatrixEnabled())
      {
        // Select the tile configuration (tuned on NVIDIA Blackwell): 32x8 pixel tiles (the largest
        // that fit in shared memory with the staged weights) and 2 output blocks per workgroup,
        // or 1 if the number of output blocks is odd (no wasted work). With the staged weights,
        // 2 blocks are faster even for the small low-resolution layers.
        const int mx = 2;
        int nf = (numBlocks % 2 != 0) ? 1 : 2;

        // Debugging/tuning: force the number of output blocks per workgroup (VK_OIDN_CONV_VARIANT=mx2_nf1)
        if (const char* variant = getenv("VK_OIDN_CONV_VARIANT"))
          sscanf(variant, "mx2_nf%d", &nf);

        layer.tileW = 16 * mx;
        layer.tileH = 8;
        layer.numFrags = nf;

        const std::string name = "conv_coopmat_mx" + std::to_string(mx) + "_nf" + std::to_string(nf) +
                                 (accF16 ? "_f16acc" : "");
        const uint32_t workGroupSize = 4 * ctx.getSubgroupSize();
        if ((result = ctx.getPipeline(name, {workGroupSize, upsample, pool, relu}, true, layer.pipeline)) != Result::eSuccess)
          return result;
      }
      else
      {
        layer.tileW = 16;
        layer.tileH = 8;
        layer.numFrags = 1;
        if ((result = ctx.getPipeline("conv_simple", {128, upsample, pool, relu}, false, layer.pipeline)) != Result::eSuccess)
          return result;
      }
    }

    return Result::eSuccess;
  }

  Result DenoiserImpl::init(VkCommandBuffer cmd, const DenoiserCreateInfo& createInfo)
  {
    info = createInfo;
    if (!cmd || info.width == 0 || info.height == 0 || info.width > 65536 || info.height > 65536 ||
        (info.normal && !info.albedo) || (info.hdr && info.srgb) || info.alpha ||
        (info.inputWidth && info.inputWidth != info.width) || (info.inputHeight && info.inputHeight != info.height))
      return Result::eErrorInvalidArgument;

    // Select the weights (same rules as Open Image Denoise)
    const void* blob = info.weights;
    size_t blobByteSize = info.weightsByteSize;
    if (blob)
      weightsName = "custom";
    else
    {
      std::string name = info.hdr ? "rt_hdr" : "rt_ldr";
      if (info.albedo && info.normal)
        name += info.cleanAux ? "_calb_cnrm" : "_alb_nrm";
      else if (info.albedo)
        name += "_alb";

      std::vector<std::string> candidates;
      if (info.quality == Quality::eHigh)
        candidates = {name + "_large", name};
      else if (info.quality == Quality::eFast)
        candidates = {name + "_small", name};
      else
        candidates = {name};

      for (const auto& candidate : candidates)
      {
        if ((blob = getEmbeddedWeights(candidate.c_str(), &blobByteSize)) != nullptr)
        {
          weightsName = candidate;
          break;
        }
      }
      if (!blob)
        return Result::eErrorInvalidArgument; // model not embedded
    }

    weightsBlob.assign(static_cast<const uint8_t*>(blob), static_cast<const uint8_t*>(blob) + blobByteSize);
    if (!parseWeights(weightsBlob.data(), weightsBlob.size(), weights))
      return Result::eErrorInvalidArgument;
    const uint32_t expectedInputChannels = 3 * (1 + (info.albedo ? 1 : 0) + (info.normal ? 1 : 0));
    if (weights.header->inputChannels != expectedInputChannels)
      return Result::eErrorInvalidArgument;

    // Transfer function (same as Open Image Denoise)
    transfer = info.srgb ? Transfer::Linear : (info.hdr ? Transfer::PU : Transfer::SRGB);
    {
      const float yMax = 65504.f;
      const float xMax = (transfer == Transfer::PU) ? puForward(yMax) :
                         (transfer == Transfer::SRGB) ? srgbForward(yMax) : yMax;
      normScale = float(1. / xMax);
      rcpNormScale = xMax;
    }

    // Tiling (same as Open Image Denoise)
    H = int(info.height);
    W = int(info.width);
    const int tileAlignment = minTileAlignment;
    tileOverlap = roundUp(int(weights.header->receptiveField) / 2, tileAlignment);
    tileH = roundUp(H, minTileAlignment);
    tileW = roundUp(W, minTileAlignment);
    tilePadH = tileH % tileAlignment;
    tilePadW = tileW % tileAlignment;
    tileCountH = 1;
    tileCountW = 1;

    const int minTileDim = std::max(4 * tileOverlap, 768);
    const int minTileH = roundUp(minTileDim, tileAlignment, tilePadH);
    const int minTileW = roundUp(minTileDim, tileAlignment, tilePadW);
    const int maxTileSize = (info.maxMemoryMB == 0) ? defaultMaxTileSize : INT_MAX;
    const size_t maxMemoryByteSize = (info.maxMemoryMB == 0) ? SIZE_MAX : size_t(info.maxMemoryMB) * 1024 * 1024;

    for (;;)
    {
      scratchByteSize = planMemory();
      const bool fits = size_t(tileH) * size_t(tileW) <= size_t(maxTileSize) &&
                        scratchByteSize + weights.dataByteSize <= maxMemoryByteSize;
      if (fits)
        break;

      if (tileH > minTileH && tileH > tileW)
      {
        const int newTileH = ceilDiv(H + (2 * tileOverlap + tilePadH) * tileCountH, tileCountH + 1);
        tileH = std::clamp(roundUp(newTileH, tileAlignment, tilePadH), minTileH, tileH - tileAlignment);
        tileCountH = std::max(ceilDiv(H - (2 * tileOverlap + tilePadH), tileH - (2 * tileOverlap + tilePadH)), 1);
      }
      else if (tileW > minTileW)
      {
        const int newTileW = ceilDiv(W + (2 * tileOverlap + tilePadW) * tileCountW, tileCountW + 1);
        tileW = std::clamp(roundUp(newTileW, tileAlignment, tilePadW), minTileW, tileW - tileAlignment);
        tileCountW = std::max(ceilDiv(W - (2 * tileOverlap + tilePadW), tileW - (2 * tileOverlap + tilePadW)), 1);
      }
      else
        break; // cannot divide further
    }

    // Pipelines
    // FP16 accumulation for the faster quality modes (like Open Image Denoise)
    accF16 = ctx.isCooperativeMatrixEnabled() && ctx.hasCoopMatAccF16() && info.quality != Quality::eHigh;
    Result result = createPipelines(accF16);
    if (result != Result::eSuccess)
      return result;

    // Autoexposure (on the whole image)
    if (info.hdr)
    {
      autoexposure = std::make_unique<Autoexposure>(ctx);
      if ((result = autoexposure->init(H, W)) != Result::eSuccess)
        return result;
    }

    // Memory
    if ((result = ctx.createBuffer(scratchByteSize, false, scratchBuffer)) != Result::eSuccess ||
        (result = ctx.createBuffer(weights.dataByteSize, false, weightBuffer)) != Result::eSuccess ||
        (result = ctx.createBuffer(weights.dataByteSize, true, stagingBuffer)) != Result::eSuccess)
      return result;

    // Repack the weights of the layers using the sub-pixel or experimental coopmat2 kernels
    {
      std::vector<uint8_t> extraData;

      // Sub-pixel decomposition: the 3x3 weights of the upsampled first source are combined into
      // 2x2 weights per output phase. Along each axis, the source offset index t (0 or 1) of
      // phase p covers the 3x3 taps: p = 0: t = 0 -> {0}, t = 1 -> {1, 2}; p = 1: t = 0 -> {0, 1},
      // t = 1 -> {2}. The second source keeps the 3x3 layout.
      static const int tapBegin[2][2] = {{0, 1}, {0, 2}};
      static const int tapEnd[2][2]   = {{1, 3}, {2, 3}};
      for (Layer& layer : layers)
      {
        if (!layer.subpixel)
          continue;
        const int NB = int(layer.desc.outChannels / 16);
        const int numChunks0 = int(layer.desc.inChannels0 / 16);
        const int numChunks1 = int(layer.desc.inChannels1 / 16);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(
          static_cast<const uint8_t*>(weights.data) + layer.desc.weightOffset);
        auto srcBlock = [&](int kc, int tap, int nb) { return src + ((size_t(kc) * 9 + tap) * NB + nb) * 256; };

        const size_t numBlocks = size_t(numChunks0) * 16 * NB + size_t(numChunks1) * 9 * NB;
        layer.subpixelWeightOffset = roundUp(extraData.size(), memoryAlignment);
        extraData.resize(layer.subpixelWeightOffset + numBlocks * 512);
        uint16_t* dst = reinterpret_cast<uint16_t*>(extraData.data() + layer.subpixelWeightOffset);

        for (int kc = 0; kc < numChunks0; ++kc)
          for (int py = 0; py < 2; ++py)
            for (int px = 0; px < 2; ++px)
              for (int t = 0; t < 4; ++t)
                for (int nb = 0; nb < NB; ++nb)
                {
                  const int ty = t >> 1, tx = t & 1;
                  uint16_t* block = dst + ((((size_t(kc) * 4 + py * 2 + px) * 4 + t) * NB) + nb) * 256;
                  for (int e = 0; e < 256; ++e)
                  {
                    float sum = 0.f;
                    for (int ky = tapBegin[py][ty]; ky < tapEnd[py][ty]; ++ky)
                      for (int kx = tapBegin[px][tx]; kx < tapEnd[px][tx]; ++kx)
                        sum += halfToFloat(srcBlock(kc, ky * 3 + kx, nb)[e]);
                    block[e] = floatToHalf(sum);
                  }
                }

        const size_t base = size_t(numChunks0) * 16 * NB;
        for (int kc1 = 0; kc1 < numChunks1; ++kc1)
          for (int tap = 0; tap < 9; ++tap)
            for (int nb = 0; nb < NB; ++nb)
              memcpy(dst + (base + (size_t(kc1) * 9 + tap) * NB + nb) * 256,
                     srcBlock(numChunks0 + kc1, tap, nb), 512);
      }

      // Experimental coopmat2: [tap][K][N] f16 weights and [N] f32 bias
      for (Layer& layer : layers)
      {
        if (!layer.cm2)
          continue;
        const uint32_t K = layer.desc.inChannels0 + layer.desc.inChannels1;
        const uint32_t N = layer.desc.outChannels;
        const uint32_t NB = N / 16;
        const uint8_t* data = static_cast<const uint8_t*>(weights.data);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(data + layer.desc.weightOffset);
        const float* bias = reinterpret_cast<const float*>(data + layer.desc.biasF32Offset);

        layer.cm2WeightOffset = roundUp(extraData.size(), memoryAlignment);
        extraData.resize(layer.cm2WeightOffset + size_t(9) * K * N * 2);
        uint16_t* dstW = reinterpret_cast<uint16_t*>(extraData.data() + layer.cm2WeightOffset);
        for (uint32_t kc = 0; kc < K / 16; ++kc)
          for (uint32_t tap = 0; tap < 9; ++tap)
            for (uint32_t nb = 0; nb < NB; ++nb)
              for (uint32_t ic = 0; ic < 16; ++ic)
                for (uint32_t oc = 0; oc < 16; ++oc)
                  dstW[(size_t(tap) * K + kc * 16 + ic) * N + nb * 16 + oc] =
                    src[((size_t(kc) * 9 + tap) * NB + nb) * 256 + ic * 16 + oc];

        layer.cm2BiasOffset = roundUp(extraData.size(), memoryAlignment);
        extraData.resize(layer.cm2BiasOffset + size_t(N) * 4);
        float* dstB = reinterpret_cast<float*>(extraData.data() + layer.cm2BiasOffset);
        for (uint32_t n = 0; n < N; ++n)
          dstB[n] = bias[(n / 16) * 256 + (n % 16)]; // first row of the replicated bias
      }

      if (!extraData.empty())
      {
        if ((result = ctx.createBuffer(extraData.size(), false, extraBuffer)) != Result::eSuccess ||
            (result = ctx.createBuffer(extraData.size(), true, extraStaging)) != Result::eSuccess)
          return result;
        memcpy(extraStaging.mapped, extraData.data(), extraData.size());
        VkBufferCopy extraRegion{0, 0, extraData.size()};
        ctx.getFuncs().vkCmdCopyBuffer(cmd, extraStaging.buffer, extraBuffer.buffer, 1, &extraRegion);
      }
    }

    // Record the upload of the weights
    memcpy(stagingBuffer.mapped, weights.data, weights.dataByteSize);
    const VulkanFuncs& fn = ctx.getFuncs();
    VkBufferCopy region{0, 0, weights.dataByteSize};
    fn.vkCmdCopyBuffer(cmd, stagingBuffer.buffer, weightBuffer.buffer, 1, &region);

    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 1, &barrier, 0, nullptr, 0, nullptr);

    // Profiling
    std::vector<std::string> stepNames = {"input"};
    for (const Layer& layer : layers)
      stepNames.push_back(layer.desc.name);
    stepNames.push_back("output");
    profiler = std::make_unique<Profiler>(ctx, weightsName + ", " + std::to_string(tileW) + "x" + std::to_string(tileH) +
                                               ", first tile");
    profiler->init(stepNames);

    // The packed weights are no longer needed on the host
    weightsBlob.clear();
    weightsBlob.shrink_to_fit();
    weights = Weights();

    return Result::eSuccess;
  }

  Result DenoiserImpl::cmdDenoise(VkCommandBuffer cmd, const DenoiseInputs& inputs)
  {
    if (!cmd)
      return Result::eErrorInvalidArgument;

    // Either image views or buffers must be used for all images
    const bool useViews = inputs.colorView.view != VK_NULL_HANDLE;
    const VkImageView* views = nullptr;
    VkImageView viewArray[4] = {};
    ImageParams color, albedo, normal, output;

    if (useViews)
    {
      if (!ctx.areImageViewsSupported())
        return Result::eErrorUnsupportedDevice;
      if (!inputs.outputView.view ||
          info.albedo != (inputs.albedoView.view != VK_NULL_HANDLE) ||
          info.normal != (inputs.normalView.view != VK_NULL_HANDLE) ||
          inputs.color.address || inputs.albedo.address || inputs.normal.address || inputs.output.address)
        return Result::eErrorInvalidArgument;

      // Tiled denoising cannot be done in place
      if (getTileCount() > 1 && inputs.outputView.view == inputs.colorView.view)
        return Result::eErrorInvalidArgument;

      // Unused bindings are set to the color view to keep all descriptors valid
      viewArray[0] = inputs.colorView.view;
      viewArray[1] = info.albedo ? inputs.albedoView.view : inputs.colorView.view;
      viewArray[2] = info.normal ? inputs.normalView.view : inputs.colorView.view;
      viewArray[3] = inputs.outputView.view;
      views = viewArray;
      output.fmt = 3u << 24; // 3 channels
    }
    else
    {
      if (!isValidImage(inputs.color) || !isValidImage(inputs.output) ||
          info.albedo != (inputs.albedo.address != 0) || info.normal != (inputs.normal.address != 0) ||
          (info.albedo && !isValidImage(inputs.albedo)) || (info.normal && !isValidImage(inputs.normal)) ||
          inputs.albedoView.view || inputs.normalView.view || inputs.outputView.view)
        return Result::eErrorInvalidArgument;

      // Tiled denoising cannot be done in place
      if (getTileCount() > 1 && inputs.output.address == inputs.color.address)
        return Result::eErrorInvalidArgument;

      color  = getImageParams(inputs.color, info.width);
      albedo = info.albedo ? getImageParams(inputs.albedo, info.width) : ImageParams();
      normal = info.normal ? getImageParams(inputs.normal, info.width) : ImageParams();
      output = getImageParams(inputs.output, info.width);
    }

    if (inputs.inputScaleAddress % 4 != 0 || (inputs.inputScaleAddress && inputs.inputScaleView.view) ||
        (inputs.inputScaleView.view && (!useViews || !autoexposure)))
      return Result::eErrorInvalidArgument;

    // Previous executions may still access the internal resources
    ctx.cmdComputeBarrier(cmd);

    profiler->cmdBegin(cmd);

    // Input scale
    uint64_t inputScalePtr = 0;
    float inputScale = 1.f;
    if (inputs.inputScaleAddress)
      inputScalePtr = inputs.inputScaleAddress;
    else if (inputs.inputScaleView.view)
    {
      autoexposure->cmdCopyFrom(cmd, inputs.inputScaleView.view);
      inputScalePtr = autoexposure->getResultAddress();
    }
    else if (std::isnan(inputs.inputScale))
    {
      if (info.hdr)
      {
        inputScalePtr = autoexposure->getResultAddress();
        autoexposure->cmdCompute(cmd, color, views);
      }
    }
    else
      inputScale = inputs.inputScale;
    const float outputScale = (inputScale != 0.f) ? 1.f / inputScale : 0.f;

    const uint32_t flags = uint32_t(transfer) | (info.hdr ? 4u : 0u);
    // Presence of the auxiliary images for the image view kernels
    const uint32_t inputFlags = flags | (useViews && info.albedo ? 16u : 0u) | (useViews && info.normal ? 32u : 0u);
    const uint64_t scratch = scratchBuffer.address;
    const Tensor& inputTensor = tensors.front();
    const Tensor& outputTensor = tensors.back();

    // Iterate over the tiles (same as Open Image Denoise)
    for (int i = 0; i < tileCountH; ++i)
    {
      const int h = i * (tileH - (2 * tileOverlap + tilePadH)); // input tile position (including overlaps)
      const int overlapBeginH = i > 0 ? tileOverlap : 0;
      const int overlapEndH = i < tileCountH - 1 ? tileOverlap + tilePadH : 0;
      const int tileH1 = std::min(H - h, tileH); // input tile size (including overlaps)
      const int tileH2 = tileH1 - overlapBeginH - overlapEndH; // output tile size
      const int alignOffsetH = tileH - roundUp(tileH1, minTileAlignment); // align to the bottom

      for (int j = 0; j < tileCountW; ++j)
      {
        const int w = j * (tileW - (2 * tileOverlap + tilePadW));
        const int overlapBeginW = j > 0 ? tileOverlap : 0;
        const int overlapEndW = j < tileCountW - 1 ? tileOverlap + tilePadW : 0;
        const int tileW1 = std::min(W - w, tileW);
        const int tileW2 = tileW1 - overlapBeginW - overlapEndW;
        const int alignOffsetW = tileW - roundUp(tileW1, minTileAlignment);

        // Input processing
        InputProcessParams in{};
        in.dst = scratch + inputTensor.offset;
        in.inputScalePtr = inputScalePtr;
        in.inputPtr = color.ptr;
        in.albedoPtr = albedo.ptr;
        in.normalPtr = normal.ptr;
        in.inputHStride = color.hByteStride;
        in.inputFmt = color.fmt;
        in.albedoHStride = albedo.hByteStride;
        in.albedoFmt = albedo.fmt;
        in.normalHStride = normal.hByteStride;
        in.normalFmt = normal.fmt;
        in.dstH = inputTensor.H;
        in.dstW = inputTensor.W;
        in.dstC = inputTensor.C;
        in.flags = inputFlags;
        in.hSrcBegin = h;
        in.wSrcBegin = w;
        in.hDstBegin = alignOffsetH;
        in.wDstBegin = alignOffsetW;
        in.tileH = tileH1;
        in.tileW = tileW1;
        in.inputScale = inputScale;
        in.normScale = normScale;
        profiler->cmdStepBegin(cmd, 0);
        if (useViews)
          ctx.cmdPushImageViews(cmd, views);
        ctx.cmdDispatch(cmd, useViews ? inputImagePipeline : inputPipeline, in,
                        ceilDiv(uint32_t(inputTensor.W), elementwiseGroupSizeX),
                        ceilDiv(uint32_t(inputTensor.H), elementwiseGroupSizeY), 1, useViews);
        profiler->cmdStepEnd(cmd, 0);

        // Convolutions
        for (size_t l = 0; l < layers.size(); ++l)
        {
          const Layer& layer = layers[l];
          profiler->cmdStepBegin(cmd, l + 1);
          const Tensor& src0 = tensors[layer.src0];
          ConvParams conv{};
          conv.src0 = scratch + src0.offset;
          conv.src1 = (layer.src1 >= 0) ? scratch + tensors[layer.src1].offset : 0;
          conv.weight = weightBuffer.address + layer.desc.weightOffset;
          conv.bias = weightBuffer.address + (accF16 ? layer.desc.biasF16Offset : layer.desc.biasF32Offset);
          if (layer.subpixel)
            conv.weight = extraBuffer.address + layer.subpixelWeightOffset;
          if (layer.cm2)
          {
            conv.weight = extraBuffer.address + layer.cm2WeightOffset;
            conv.bias = extraBuffer.address + layer.cm2BiasOffset;
          }
          conv.dst = scratch + tensors[layer.dst].offset;
          conv.H = layer.convH;
          conv.W = layer.convW;
          conv.C0 = int(layer.desc.inChannels0);
          conv.C1 = int(layer.desc.inChannels1);
          conv.NB = int(layer.desc.outChannels / 16);
          ctx.cmdDispatch(cmd, layer.pipeline, conv,
                          ceilDiv(uint32_t(layer.convW), uint32_t(layer.tileW)),
                          ceilDiv(uint32_t(layer.convH), uint32_t(layer.tileH)),
                          ceilDiv(uint32_t(conv.NB), uint32_t(layer.numFrags)));
          profiler->cmdStepEnd(cmd, l + 1);
        }

        // Output processing
        OutputProcessParams out{};
        out.src = scratch + outputTensor.offset;
        out.dst = output.ptr;
        out.inputScalePtr = inputScalePtr;
        out.dstHStride = output.hByteStride;
        out.dstFmt = output.fmt;
        out.srcW = outputTensor.W;
        out.srcC = outputTensor.C;
        out.hSrcBegin = alignOffsetH + overlapBeginH;
        out.wSrcBegin = alignOffsetW + overlapBeginW;
        out.hDstBegin = h + overlapBeginH;
        out.wDstBegin = w + overlapBeginW;
        out.tileH = tileH2;
        out.tileW = tileW2;
        out.flags = flags | (useViews && isHalfFormat(inputs.outputView.format) ? 64u : 0u);
        out.outputScale = outputScale;
        out.rcpNormScale = rcpNormScale;
        profiler->cmdStepBegin(cmd, layers.size() + 1);
        if (useViews)
          ctx.cmdPushImageViews(cmd, views);
        ctx.cmdDispatch(cmd, useViews ? outputImagePipeline : outputPipeline, out,
                        ceilDiv(uint32_t(tileW2), elementwiseGroupSizeX),
                        ceilDiv(uint32_t(tileH2), elementwiseGroupSizeY), 1, useViews);
        profiler->cmdStepEnd(cmd, layers.size() + 1);
        profiler->end(); // only the first tile is profiled
      }
    }

    return Result::eSuccess;
  }

} // namespace vkoidn
