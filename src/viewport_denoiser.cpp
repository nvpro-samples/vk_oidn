// Copyright 2026 NVIDIA Corporation
// Portions Copyright 2026 Intel Corporation (Open Image Denoise), modified by NVIDIA
// SPDX-License-Identifier: Apache-2.0

// Viewport filters: port of the kernel-predicting U-Net (KPU-Net) of Open Image Denoise 3.0. See
// shaders/kpunet.slang and shaders/kptemporal.slang for the kernels.

#include "debug_tensors.h"
#include "denoiser_common.h"
#include "kpunet_weights.h"
#include "weights.h"
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <memory>

namespace vkoidn {

namespace {
// An invocation loads the weights of kpblock.slang in advance, also at the end of the last table
constexpr size_t directWeightPadding  = 16384;
constexpr int    minBlockKernelPixels = 20000;  // measured with outputs from 640x360 to 3840x2160
constexpr int    imageAlignment       = 32;     // 2 for the embedding x 16 for the poolings
constexpr int    minPaddedWidth       = 64;
constexpr int    maxUpscale           = 3;
constexpr float  exposureWeight       = 0.05f;  // of the automatic exposure of a frame of the temporal filter
constexpr int    numLevels            = 5;      // of the color pyramid

// Workgroup sizes of the kernels in pixels (must match the shaders)
constexpr int embedGroupW = 16, embedGroupH = 8;
constexpr int convGroupW = 32, convGroupH = 8;
constexpr int mlpGroupW       = 16;
constexpr int simpleGroupSize = 8;
constexpr int colorGroupSize  = 16;

// Specialization constants of the kernels of the color pyramid (6, 7 and 9)
std::vector<uint32_t> colorConstants(bool alpha, bool blend = false, bool output = false)
{
  return {0, 0, 0, 0, 0, 0, blend, output, 0, alpha};
}
}  // namespace

class ViewportDenoiser final : public Denoiser
{
public:
  explicit ViewportDenoiser(ContextImpl& context)
      : ctx(context)
      , autoexposure(context)
  {
  }
  ~ViewportDenoiser() override;

  Result init(VkCommandBuffer cmd, const DenoiserCreateInfo& createInfo);

  Result   cmdDenoise(VkCommandBuffer cmd, const DenoiseInputs& inputs) override;
  uint64_t getMemoryUsage() const override
  {
    return weightBuffer.byteSize + directBuffer.byteSize + scratchBuffer.byteSize + historyBuffer.byteSize
           + autoexposure.getByteSize();
  }
  uint32_t    getTileCount() const override { return 1; }
  const char* getWeightsName() const override { return weightsName.c_str(); }

  std::vector<DebugTensor> getDebugTensors() const;

private:
  // Tensor in the scratch buffer. The activations are stored in blocks of 32 channels (see kpunet.slang), the
  // others as HWC.
  struct Tensor : ScratchTensor
  {
    std::string name;
    int         H = 0, W = 0, C = 0;
    int         channelByteSize = 1;
    bool        features        = false;
  };

  // Dispatches of the network, which do not depend on the inputs. The parameters are completed with the
  // addresses once the memory is allocated.
  struct Step
  {
    std::string          name;
    VkPipeline           pipeline      = VK_NULL_HANDLE;
    VkPipeline           imagePipeline = VK_NULL_HANDLE;  // if the step reads the input images, for image views
    uint32_t             groups[3]     = {1, 1, 1};
    std::vector<uint8_t> params;
    std::function<void(std::vector<uint8_t>&)> setParams;
  };

  Tensor* addTensor(const std::string& name, int H, int W, int C, int channelByteSize = 1);
  void    addStep(const std::string&                         name,
                  VkPipeline                                 pipeline,
                  int                                        groupsX,
                  int                                        groupsY,
                  int                                        groupsZ,
                  std::function<void(std::vector<uint8_t>&)> setParams);
  void    read(Tensor* tensor) { tensor->last = std::max(tensor->last, net->stepIndex); }

  Result addConv(const std::string& block, Tensor* src, Tensor* skip, const std::string& dstName, Tensor*& dst);
  Result addMlp(const std::string& block, Tensor* src, bool pool, const std::string& dstName, Tensor** dst, const std::string& featName, Tensor** feat);
  Result addBlock(const std::string& block,
                  Tensor*            src,
                  Tensor*            skip,
                  bool               pool,
                  const std::string& dstName,
                  Tensor**           dst,
                  const std::string& featName,
                  Tensor**           feat);
  size_t packDirectWeights(const std::string& conv, int blocksPerPass, bool features);
  void   packDirectEmbedding();
  size_t packDirectScale(const std::string& conv, bool features);
  Result addTemporalStep(const std::string&           name,
                         const std::string&           kernel,
                         int                          width,
                         int                          height,
                         int                          groupW,
                         int                          groupH,
                         const std::vector<uint32_t>& constants = {},
                         bool                         coopMat   = false);
  Result addEmbedding(Tensor*& embed);
  Result buildNetwork(bool direct);
  Result createFramePipelines();
  Result createNetworks();

  // Same as ctx.getPipeline, or only adds the pipeline to pipelineRequests
  Result getPipeline(const std::string&           kernel,
                     const std::vector<uint32_t>& constants,
                     bool                         requireFullSubgroups,
                     VkPipeline&                  pipeline,
                     bool                         imageIO = false)
  {
    if(!pipelineRequests)
      return ctx.getPipeline(kernel, constants, requireFullSubgroups, pipeline, imageIO);
    pipelineRequests->push_back({kernel, constants, requireFullSubgroups, imageIO});
    pipeline = VK_NULL_HANDLE;
    return Result::eSuccess;
  }
  std::vector<ContextImpl::PipelineRequest>* pipelineRequests = nullptr;

  // Records the preparation of the parameters and the history of a frame of the temporal filter
  void cmdBeginFrame(VkCommandBuffer cmd, const DenoiseInputs& inputs, const ImageParams images[7], uint64_t exposurePtr);

  uint64_t address(const Tensor* tensor) const { return tensor ? scratchBuffer.address + tensor->offset : 0; }
  // Whether a convolution has as many scales and biases as output channels
  bool hasScale(const std::string& conv) const
  {
    const KpunetWeightsTensor* weight = weights.find(conv + ".weight");
    const KpunetWeightsTensor* scale  = weights.find(conv + ".scale");
    return weight && scale && weight->dims[0] == scale->dims[0];
  }
  uint64_t weightAddress(const std::string& name) const
  {
    const KpunetWeightsTensor* tensor = weights.find(name);
    return tensor ? weightBuffer.address + tensor->offset : 0;
  }

  ContextImpl&         ctx;
  std::string          weightsName;
  std::vector<uint8_t> weightsBlob;
  KpunetWeights        weights;

  bool  temporal = false;
  bool  alpha    = false;        // the color has an alpha channel, which is denoised too
  int   H = 0, W = 0;            // output image
  int   inputH = 0, inputW = 0;  // input images
  int   paddedH = 0, paddedW = 0;
  int   featureChannels = 0;    // stored per pixel for the output filter
  float normScale       = 1.f;  // of the transfer function

  // Tensors and steps of the network
  struct Network
  {
    bool                                 direct = false;  // kernels of kpblock.slang
    std::vector<std::unique_ptr<Tensor>> tensors;
    std::vector<Step>                    steps;
    int                                  stepIndex = 0;  // step being added

    // Tensors accessed by the steps which depend on the inputs
    Tensor* input               = nullptr;
    Tensor* color[numLevels]    = {};
    Tensor* features[numLevels] = {};
    Tensor* output1             = nullptr;  // filtered level 1

    // Temporal filter
    Tensor* guide        = nullptr;
    Tensor* encoded      = nullptr;
    Tensor* embedding    = nullptr;
    Tensor* warped       = nullptr;
    Tensor* warpedHidden = nullptr;

    std::unique_ptr<Profiler> profiler;
  };

  // The kernels of kpblock.slang are faster, but need to know which elements of the cooperative matrices belong to
  // an invocation. Until this has been checked on the device (see ContextImpl::getMatrixLayout), the other
  // kernels are used. The results are the same.
  Network  networks[2];    // [direct]
  Network* net = nullptr;  // being built or executed

  // Temporal filter: history. The buffer has the parameters of the frame, the previous output, the hidden state,
  // and the dilated depth of the two last frames.
  GpuBuffer historyBuffer;
  size_t    historyOffset = 0, hiddenOffset = 0, depthOffsets[2] = {};
  KtFrame   frame{};
  float     accumScale = 0.f, disocclusionThreshold = 0.f;
  uint64_t  frameIndex    = 0;  // since the last reset
  float     prevJitter[2] = {0.f, 0.f};
  bool      prevAutomatic = false;  // the previous frame had an automatic exposure

  VkPipeline inputPipeline = VK_NULL_HANDLE, inputImagePipeline = VK_NULL_HANDLE;
  VkPipeline colorPipeline = VK_NULL_HANDLE, colorImagePipeline = VK_NULL_HANDLE;
  VkPipeline outputPipeline = VK_NULL_HANDLE, outputImagePipeline = VK_NULL_HANDLE;

  std::vector<uint8_t> directWeights;  // weights of kpBlock
  size_t               embedWeightOffset = 0, embedBiasOffset = 0;
  GpuBuffer            weightBuffer;
  GpuBuffer            directBuffer;
  GpuBuffer            stagingBuffer;
  GpuBuffer            scratchBuffer;
  Autoexposure         autoexposure;
};

Result createViewportDenoiser(ContextImpl& context, VkCommandBuffer cmd, const DenoiserCreateInfo& createInfo, std::unique_ptr<Denoiser>& denoiser)
{
  auto         impl   = std::make_unique<ViewportDenoiser>(context);
  const Result result = impl->init(cmd, createInfo);
  if(result == Result::eSuccess)
    denoiser = std::move(impl);
  return result;
}

std::vector<DebugTensor> getDebugTensors(const Denoiser& denoiser)
{
  const ViewportDenoiser* impl = dynamic_cast<const ViewportDenoiser*>(&denoiser);
  return impl ? impl->getDebugTensors() : std::vector<DebugTensor>();
}

ViewportDenoiser::~ViewportDenoiser()
{
  ctx.destroyBuffer(weightBuffer);
  ctx.destroyBuffer(directBuffer);
  ctx.destroyBuffer(stagingBuffer);
  ctx.destroyBuffer(scratchBuffer);
  ctx.destroyBuffer(historyBuffer);
}

std::vector<DebugTensor> ViewportDenoiser::getDebugTensors() const
{
  std::vector<DebugTensor> result;
  for(const auto& t : net->tensors)
    result.push_back({t->name, scratchBuffer.buffer, t->offset, t->H, t->W, t->C, t->channelByteSize,
                      t->channelByteSize == 1 && !t->features});
  if(temporal)
  {
    const VkBuffer buffer = historyBuffer.buffer;
    result.push_back({"history", buffer, historyOffset, paddedH, paddedW, 4, 2});
    result.push_back({"hidden", buffer, hiddenOffset, paddedH, paddedW, 4, 2});
    result.push_back({"depth", buffer, depthOffsets[frameIndex & 1], inputH, inputW, 1, 4});  // of the last frame
  }
  result.push_back({"exposure", autoexposure.getBuffer(), autoexposure.getResultOffset(), 1, 1, 1, 4});
  return result;
}

// -----------------------------------------------------------------------------------------------
// Network
// -----------------------------------------------------------------------------------------------

// Adds a tensor written by the current step
ViewportDenoiser::Tensor* ViewportDenoiser::addTensor(const std::string& name, int H, int W, int C, int channelByteSize)
{
  auto tensor             = std::make_unique<Tensor>();
  tensor->name            = name;
  tensor->H               = H;
  tensor->W               = W;
  tensor->C               = C;
  tensor->channelByteSize = channelByteSize;
  tensor->byteSize        = size_t(H) * W * C * channelByteSize;
  tensor->first = tensor->last = net->stepIndex;
  net->tensors.push_back(std::move(tensor));
  return net->tensors.back().get();
}

void ViewportDenoiser::addStep(const std::string&                         name,
                               VkPipeline                                 pipeline,
                               int                                        groupsX,
                               int                                        groupsY,
                               int                                        groupsZ,
                               std::function<void(std::vector<uint8_t>&)> setParams)
{
  Step step;
  step.name      = name;
  step.pipeline  = pipeline;
  step.groups[0] = uint32_t(groupsX);
  step.groups[1] = uint32_t(groupsY);
  step.groups[2] = uint32_t(groupsZ);
  step.setParams = std::move(setParams);
  net->steps.push_back(std::move(step));
  ++net->stepIndex;
}

template <typename Params>
static void setBytes(std::vector<uint8_t>& bytes, const Params& params)
{
  static_assert(sizeof(Params) <= maxParamsByteSize, "parameters too large");
  bytes.resize(sizeof(Params));
  memcpy(bytes.data(), &params, sizeof(Params));
}

// Adds a 3x3 convolution. With a skip, its input is the sum of the upsampled source and the skip.
Result ViewportDenoiser::addConv(const std::string& block, Tensor* src, Tensor* skip, const std::string& dstName, Tensor*& dst)
{
  const std::string          name   = block + ".spat_conv";
  const KpunetWeightsTensor* weight = weights.find(name + ".weight");
  if(!weight || !hasScale(name) || int(weight->dims[1]) != src->C || weight->dims[0] % 32 != 0 || weight->dims[2] != 3
     || weight->dims[3] != 3 || (skip && skip->C != src->C))
    return Result::eErrorInvalidArgument;

  const int N = int(weight->dims[0]);
  read(src);
  if(skip)
    read(skip);
  dst = addTensor(dstName, skip ? skip->H : src->H, skip ? skip->W : src->W, N);

  const bool coopMat = ctx.hasCoopMatInt8();
  // Groups of 32 output channels per workgroup: as many as possible, because they share the input. Not 3: with
  // workgroups of 384 invocations, the device is lost after about 5 seconds with NVIDIA driver 621.14, when it
  // replaces the shader with the version that it has optimized in the background.
  int groups = 4;
  while(N % (32 * groups) != 0)
    groups /= 2;
  std::string kernel = skip ? "kp_conv_upadd" : "kp_conv";
  if(coopMat && groups > 1)
    kernel += "_n" + std::to_string(32 * groups);
  VkPipeline   pipeline;
  const Result result = coopMat ? getPipeline(kernel, {4 * groups * ctx.getSubgroupSize()}, true, pipeline) :
                                  getPipeline(kernel + "_simple", {}, false, pipeline);
  if(result != Result::eSuccess)
    return result;

  Tensor* output = dst;
  addStep(block + ".conv", pipeline, ceilDiv(dst->W, coopMat ? convGroupW : simpleGroupSize),
          ceilDiv(dst->H, coopMat ? convGroupH : simpleGroupSize), coopMat ? N / (32 * groups) : N / 16,
          [=](std::vector<uint8_t>& bytes) {
            KpConvParams params{};
            params.src0   = address(src);
            params.src1   = address(skip);
            params.weight = weightAddress(name + ".weight");
            params.scale  = weightAddress(name + ".scale");
            params.dst    = address(output);
            params.H      = output->H;
            params.W      = output->W;
            params.C      = src->C;
            params.N      = N;
            setBytes(bytes, params);
          });
  return Result::eSuccess;
}

// Adds the 1x1 convolutions of a block that exist in the weights: the expansion, the projection (dst) and the
// prediction of the features (feat)
Result ViewportDenoiser::addMlp(const std::string& block,
                                Tensor*            src,
                                bool               pool,
                                const std::string& dstName,
                                Tensor**           dst,
                                const std::string& featName,
                                Tensor**           feat)
{
  const KpunetWeightsTensor* expd  = weights.find(block + ".expd_conv.weight");
  const KpunetWeightsTensor* proj  = weights.find(block + ".proj_conv.weight");
  const KpunetWeightsTensor* fe    = weights.find(block + ".fe_conv.weight");
  const KpunetWeightsTensor* res   = weights.find(block + ".proj_conv.residual_scale");
  const uint32_t             C     = uint32_t(src->C);
  const uint32_t             lastC = (expd && !proj) ? 2 * C : C;
  if(C > 128 || (expd && (expd->dims[0] != 2 * C || expd->dims[1] != C))
     || (proj && (!expd || !res || proj->dims[0] != C || proj->dims[1] != 2 * C))
     || (fe && (fe->dims[1] != lastC || fe->dims[0] > 4 * 32)) || (expd && !hasScale(block + ".expd_conv"))
     || (proj && !hasScale(block + ".proj_conv")) || (fe && !hasScale(block + ".fe_conv")) || bool(proj) != bool(dst)
     || bool(fe) != bool(feat))
    return Result::eErrorInvalidArgument;

  read(src);
  if(proj)
    *dst = addTensor(dstName, pool ? src->H / 2 : src->H, pool ? src->W / 2 : src->W, src->C);
  const uint32_t feC = fe ? roundUp(fe->dims[0], 16u) : 0;
  if(fe)
  {
    *feat             = addTensor(featName, src->H * 2, src->W * 2, roundUp(int(feC) / 4, featureChannels));
    (*feat)->features = true;
  }

  const bool   coopMat   = ctx.hasCoopMatInt8();
  const bool   both      = proj && fe;
  const int    mlpGroupH = both ? 8 : 4;  // rows, and subgroups
  VkPipeline   pipeline;
  const Result result = getPipeline(!coopMat ? "kp_mlp_simple" :
                                    both     ? "kp_mlp_both" :
                                               "kp_mlp",
                                    {uint32_t(mlpGroupH) * ctx.getSubgroupSize(), C, expd ? 1u : 0u, proj ? 1u : 0u,
                                     pool ? 1u : 0u, feC, 0, 0, temporal ? 1u : 0u},
                                    coopMat, pipeline);
  if(result != Result::eSuccess)
    return result;

  float residualScale = 0.f;
  if(res)
    memcpy(&residualScale, weights.data + res->offset, sizeof(float));
  if(!std::isfinite(residualScale))
    return Result::eErrorInvalidArgument;
  Tensor* output     = dst ? *dst : nullptr;
  Tensor* outputFeat = feat ? *feat : nullptr;
  addStep(block + ".mlp", pipeline, ceilDiv(src->W, coopMat ? mlpGroupW : simpleGroupSize),
          ceilDiv(src->H, coopMat ? mlpGroupH : simpleGroupSize), 1, [=](std::vector<uint8_t>& bytes) {
            KpMlpParams params{};
            params.src           = address(src);
            params.dst           = address(output);
            params.dstFeat       = address(outputFeat);
            params.expdWeight    = weightAddress(block + ".expd_conv.weight");
            params.expdScale     = weightAddress(block + ".expd_conv.scale");
            params.projWeight    = weightAddress(block + ".proj_conv.weight");
            params.projScale     = weightAddress(block + ".proj_conv.scale");
            params.feWeight      = weightAddress(block + ".fe_conv.weight");
            params.feScale       = weightAddress(block + ".fe_conv.scale");
            params.H             = src->H;
            params.W             = src->W;
            params.residualScale = residualScale;
            params.C             = src->C;
            setBytes(bytes, params);
          });
  return Result::eSuccess;
}

// Output channel of the element j (0 to 3) of the invocation q (0 to 3) in the matrix n of 16 output channels of kpBlock
static int getDirectChannel(int n, int q, int j, bool features)
{
  // The features of an invocation are those of one of 2x2 pixels
  return features ? 64 * (n / 4) + 4 * (4 * (n % 4) + j) + q : 16 * n + 4 * q + j;
}

// Adds the weights of a convolution in the layout of kpBlock, and returns their offset (see kpblock.slang):
// [output blocks / P][K / 32][tap][P output blocks][16 outputs][32 inputs]
size_t ViewportDenoiser::packDirectWeights(const std::string& conv, int blocksPerPass, bool features)
{
  const KpunetWeightsTensor* tensor = weights.find(conv + ".weight");
  const int8_t*              src    = reinterpret_cast<const int8_t*>(weights.data + tensor->offset);
  const int    N = int(tensor->dims[0]), srcN16 = (N + 15) / 16, N16 = roundUp(N, features ? 64 : 32) / 16;
  const int    K32 = int(tensor->dims[1]) / 32, taps = int(tensor->dims[2] * tensor->dims[3]);
  const size_t offset = roundUp(directWeights.size(), size_t(512));  // an invocation loads 16 bytes
  directWeights.resize(offset + size_t(K32) * taps * N16 * 512);
  int8_t* dst = reinterpret_cast<int8_t*>(directWeights.data() + offset);
  if(blocksPerPass == 0)
    blocksPerPass = N16;
  for(int n0 = 0; n0 < N16; n0 += blocksPerPass)
    for(int k = 0; k < K32; ++k)
      for(int tap = 0; tap < taps; ++tap)
        for(int n = n0; n < n0 + blocksPerPass; ++n)
          for(int column = 0; column < 16; ++column)
          {
            const int o = getDirectChannel(n, (column % 8) / 2, column % 2 + 2 * (column / 8), features);
            for(int i = 0; i < 32; ++i)
              *dst++ = o / 16 < srcN16 ? src[((k * taps + tap) * srcN16 + o / 16) * 512 + i * 16 + o % 16] : 0;
          }
  return offset;
}

size_t ViewportDenoiser::packDirectScale(const std::string& conv, bool features)
{
  const KpunetWeightsTensor* tensor = weights.find(conv + ".scale");
  const float*               src    = reinterpret_cast<const float*>(weights.data + tensor->offset);
  const int    N = int(tensor->dims[0]), srcN16 = (N + 15) / 16, N16 = roundUp(N, features ? 64 : 32) / 16;
  const size_t offset = roundUp(directWeights.size(), size_t(512));
  directWeights.resize(offset + size_t(N16) * 128);
  float* dst = reinterpret_cast<float*>(directWeights.data() + offset);
  for(int n = 0; n < N16; ++n)
    for(int q = 0; q < 4; ++q)
      for(int kind = 0; kind < 2; ++kind)  // scale, bias
        for(int j = 0; j < 4; ++j)
        {
          const int o = getDirectChannel(n, q, j, features);
          *dst++      = o / 16 < srcN16 ? src[(o / 16) * 512 + kind * 256 + o % 16] : 0.f;
        }
  return offset;
}

// Adds the weights and the biases of the embedding in the layout of ktEmbedDirect
void ViewportDenoiser::packDirectEmbedding()
{
  const KpunetWeightsTensor* weight[2] = {weights.find("embed.conv_a.weight"), weights.find("embed.conv_b.weight")};
  const KpunetWeightsTensor* bias[2]   = {weights.find("embed.conv_a.bias"), weights.find("embed.conv_b.bias")};
  embedWeightOffset                    = directWeights.size();
  std::vector<float> packedBias;
  for(int layer = 0; layer < 2; ++layer)
  {
    const uint16_t* src     = reinterpret_cast<const uint16_t*>(weights.data + weight[layer]->offset);
    const float*    srcBias = reinterpret_cast<const float*>(weights.data + bias[layer]->offset);
    const int       K16 = (int(weight[layer]->dims[1]) + 15) / 16, N16 = int(weight[layer]->dims[0]) / 16;
    // Output channel of a column of the block n. In the last layer, an invocation has 8 consecutive channels.
    auto getChannel = [&](int n, int column) {
      return layer == 0 ? n * 16 + column : 8 * ((column % 8) / 2) + 4 * n + column % 2 + 2 * (column / 8);
    };
    const size_t offset = directWeights.size();
    directWeights.resize(offset + size_t(K16) * N16 * 512);
    uint16_t* dst = reinterpret_cast<uint16_t*>(directWeights.data() + offset);
    // The first dimension is the hidden layer in both cases
    for(int i = 0; i < 4; ++i)
      for(int j = 0; j < 2 && j < (layer == 0 ? K16 : N16); ++j)
      {
        const int k = layer == 0 ? j : i, n = layer == 0 ? i : j;
        for(int column = 0; column < 16; ++column)
          for(int row = 0; row < 16; ++row)
          {
            const int o = getChannel(n, column);
            *dst++      = src[(k * N16 + o / 16) * 256 + row * 16 + o % 16];
          }
      }
    for(int n = 0; n < N16; ++n)
      for(int q = 0; q < 4; ++q)
        for(int j = 0; j < 4; ++j)
        {
          const int o = getChannel(n, 2 * q + j % 2 + 8 * (j / 2));
          packedBias.push_back(srcBias[(o / 16) * 256 + o % 16]);
        }
  }
  embedBiasOffset      = directWeights.size();
  const uint8_t* bytes = reinterpret_cast<const uint8_t*>(packedBias.data());
  directWeights.insert(directWeights.end(), bytes, bytes + packedBias.size() * sizeof(float));
}

// Adds all convolutions of a block as one step. See addConv and addMlp.
Result ViewportDenoiser::addBlock(const std::string& block,
                                  Tensor*            src,
                                  Tensor*            skip,
                                  bool               pool,
                                  const std::string& dstName,
                                  Tensor**           dst,
                                  const std::string& featName,
                                  Tensor**           feat)
{
  const KpunetWeightsTensor* spat = weights.find(block + ".spat_conv.weight");
  const KpunetWeightsTensor* expd = weights.find(block + ".expd_conv.weight");
  const KpunetWeightsTensor* proj = weights.find(block + ".proj_conv.weight");
  const KpunetWeightsTensor* fe   = weights.find(block + ".fe_conv.weight");
  const KpunetWeightsTensor* res  = weights.find(block + ".proj_conv.residual_scale");
  const int                  K = src->C, C = spat ? int(spat->dims[0]) : 0;
  auto isValid = [&](const KpunetWeightsTensor* weight, const char* name, int N, int numInputs, uint32_t size) {
    return !weight
           || (hasScale(block + name) && int(weight->dims[0]) == N && int(weight->dims[1]) == numInputs
               && weight->dims[2] == size && weight->dims[3] == size);
  };
  if(!spat || C % 32 != 0 || K % 32 != 0 || (skip && skip->C != K) || !isValid(spat, ".spat_conv", C, K, 3)
     || !isValid(expd, ".expd_conv", C * 2, C, 1) || !isValid(proj, ".proj_conv", C, C * 2, 1)
     || (proj && (!expd || !res)) || (feat != nullptr) != (fe != nullptr)
     || !isValid(fe, ".fe_conv", fe ? int(fe->dims[0]) : 0, expd && !proj ? C * 2 : C, 1))
    return Result::eErrorInvalidArgument;
  // The 3x3 convolution computes 4 or 3 blocks of 16 output channels per pass (see KB_CN in kpblock.slang)
  const int spatBlocksPerPass = C % 64 == 0 ? 4 : 3;
  float     residualScale     = 0.f;
  if(res)
    memcpy(&residualScale, weights.data + res->offset, sizeof(float));
  if((C / 16) % spatBlocksPerPass != 0 || !std::isfinite(residualScale))
    return Result::eErrorInvalidArgument;
  const int feC    = fe ? roundUp(int(fe->dims[0]), 64) : 0;
  const int blockH = skip ? skip->H : src->H, blockW = skip ? skip->W : src->W;

  read(src);
  if(skip)
    read(skip);
  if(dst)
    *dst = addTensor(dstName, pool ? blockH / 2 : blockH, pool ? blockW / 2 : blockW, C);
  if(fe)
  {
    *feat             = addTensor(featName, blockH * 2, blockW * 2, roundUp(feC / 4, featureChannels));
    (*feat)->features = true;
  }

  std::string kernel = "kb_" + std::to_string(K) + "_" + std::to_string(C) + (skip ? "_up" : "") + (expd ? "_expd" : "")
                       + (proj ? "_proj" : "") + (pool ? "_pool" : "") + (fe ? "_fe" + std::to_string(feC) : "")
                       + (fe && temporal ? "_planar" : "");
  const int    numSubgroups = K > 128 ? 1 : 4;  // see KB_SG in kpblock.slang
  VkPipeline   pipeline;
  const Result result = getPipeline(kernel, {uint32_t(numSubgroups) * ctx.getSubgroupSize()}, true, pipeline);
  if(result != Result::eSuccess)
    return result;

  KpBlockParams params{};
  params.spatWeight = packDirectWeights(block + ".spat_conv", spatBlocksPerPass, false);
  params.spatScale  = packDirectScale(block + ".spat_conv", false);
  if(expd)
  {
    // The weights of the expansion and those of the next layer alternate, for every chunk of 32 channels
    const std::string last       = block + (proj ? ".proj_conv" : ".fe_conv");
    const size_t      offset     = packDirectWeights(block + ".expd_conv", 2, false);
    const size_t      offsetLast = directWeights.size();
    packDirectWeights(last, 0, !proj);
    const std::vector<uint8_t> separate(directWeights.begin() + offset, directWeights.end());
    const int                  numChunks = C / 16;
    const size_t expdByteSize = (offsetLast - offset) / numChunks, lastByteSize = (directWeights.size() - offsetLast) / numChunks;
    uint8_t* ptr = directWeights.data() + offset;
    for(int e = 0; e < numChunks; ++e)
    {
      memcpy(ptr, &separate[e * expdByteSize], expdByteSize);
      memcpy(ptr + expdByteSize, &separate[offsetLast - offset + e * lastByteSize], lastByteSize);
      ptr += expdByteSize + lastByteSize;
    }
    params.expdWeight = offset;
    params.expdScale  = packDirectScale(block + ".expd_conv", false);
    params.lastScale  = packDirectScale(last, !proj);
  }
  if(fe && (proj || !expd))
  {
    params.feWeight = packDirectWeights(block + ".fe_conv", 4, true);
    params.feScale  = packDirectScale(block + ".fe_conv", true);
  }
  params.residualScale = residualScale;
  params.H             = blockH;
  params.W             = blockW;

  Tensor* output     = dst ? *dst : nullptr;
  Tensor* outputFeat = feat ? *feat : nullptr;
  addStep(block, pipeline, ceilDiv(blockW, 32), ceilDiv(blockH, 2 * numSubgroups), 1, [=](std::vector<uint8_t>& bytes) {
    KpBlockParams p = params;
    p.src0          = address(src);
    p.src1          = address(skip);
    p.dst           = address(output);
    p.dstFeat       = address(outputFeat);
    for(uint64_t* ptr = &p.spatWeight; ptr <= &p.feScale; ++ptr)
      *ptr += directBuffer.address;
    setBytes(bytes, p);
  });
  return Result::eSuccess;
}

// Adds a kernel of the temporal filter, which reads its parameters from the history buffer. The size is in pixels,
// the group size that of the kernel.
Result ViewportDenoiser::addTemporalStep(const std::string&           name,
                                         const std::string&           kernel,
                                         int                          width,
                                         int                          height,
                                         int                          groupW,
                                         int                          groupH,
                                         const std::vector<uint32_t>& constants,
                                         bool                         coopMat)
{
  VkPipeline pipeline, imagePipeline = VK_NULL_HANDLE;
  Result     result = getPipeline(kernel, constants, coopMat, pipeline);
  if(result == Result::eSuccess && ctx.getMaxImageViews() == ContextImpl::maxImageViews)
    result = getPipeline(kernel + "_image", constants, coopMat, imagePipeline, true);
  if(result != Result::eSuccess)
    return result;
  addStep(name, pipeline, ceilDiv(width, groupW), ceilDiv(height, groupH), 1,
          [=](std::vector<uint8_t>& bytes) { setBytes(bytes, KtParams{historyBuffer.address}); });
  net->steps.back().imagePipeline = imagePipeline;
  return Result::eSuccess;
}

// Adds the first steps: the preparation of the inputs, and the embedding of 2x2 pixels
Result ViewportDenoiser::addEmbedding(Tensor*& embed)
{
  Result                     result;
  const bool                 coopMat = ctx.hasCoopMatInt8();
  const KpunetWeightsTensor* weightA = weights.find("embed.conv_a.weight");
  const KpunetWeightsTensor* weightB = weights.find("embed.conv_b.weight");
  const KpunetWeightsTensor* biasA   = weights.find("embed.conv_a.bias");
  const KpunetWeightsTensor* biasB   = weights.find("embed.conv_b.bias");
  if(!weightA || !weightB || !biasA || !biasB || biasA->dims[0] != 64 || biasB->dims[0] != 32 || weightA->dims[0] != 64
     || weightA->dims[1] != (temporal ? 26u : 9u) || weightB->dims[0] != 32 || weightB->dims[1] != 64
     || weightA->dims[2] * weightA->dims[3] * weightB->dims[2] * weightB->dims[3] != 1)
    return Result::eErrorInvalidArgument;

  if(temporal)
  {
    net->guide   = addTensor("guide", inputH, inputW, 4, 2);
    net->encoded = addTensor("encoded", inputH, inputW, 16, 2);
    if((result = addTemporalStep("guide", "kt_guide", inputW, inputH, simpleGroupSize, simpleGroupSize)) != Result::eSuccess)
      return result;

    read(net->guide);
    read(net->encoded);
    net->warped       = addTensor("warped", paddedH, paddedW, 4, 2);
    net->warpedHidden = addTensor("warped_hidden", paddedH, paddedW, 4, 2);
    embed             = addTensor("embed", paddedH / 2, paddedW / 2, 128);
    if(net->direct)
    {
      packDirectEmbedding();
      return addTemporalStep("embed", "kt_embed_direct", paddedW, paddedH, 32, 8, {4 * ctx.getSubgroupSize()}, true);
    }
    return coopMat ? addTemporalStep("embed", "kt_embed", paddedW, paddedH, embedGroupW, embedGroupH,
                                     {4 * ctx.getSubgroupSize()}, true) :
                     addTemporalStep("embed", "kt_embed_simple", embed->W, embed->H, simpleGroupSize, simpleGroupSize);
  }

  // Step 0 (recorded in cmdDenoise): input, and the finest level of the color pyramid
  net->input    = addTensor("input", paddedH, paddedW, 16, 2);
  net->color[0] = addTensor("color0", paddedH, paddedW, 4, 2);
  ++net->stepIndex;

  const bool                  direct    = net->direct;
  const std::vector<uint32_t> constants = {4 * ctx.getSubgroupSize()};
  VkPipeline                  embedPipeline;
  result = direct  ? getPipeline("kt_embed_direct_spatial", constants, true, embedPipeline) :
           coopMat ? getPipeline("kp_embed", constants, true, embedPipeline) :
                     getPipeline("kp_embed_simple", {}, false, embedPipeline);
  if(result != Result::eSuccess)
    return result;
  if(direct)
    packDirectEmbedding();
  read(net->input);
  embed = addTensor("embed", paddedH / 2, paddedW / 2, 128);
  addStep("embed", embedPipeline,
          direct  ? ceilDiv(paddedW, 32) :
          coopMat ? ceilDiv(paddedW, embedGroupW) :
                    ceilDiv(embed->W, simpleGroupSize),
          direct  ? ceilDiv(paddedH, 8) :
          coopMat ? ceilDiv(paddedH, embedGroupH) :
                    ceilDiv(embed->H, simpleGroupSize),
          1, [=, dst = embed](std::vector<uint8_t>& bytes) {
            EmbedParams params{};
            params.src     = address(net->input);
            params.dst     = address(dst);
            params.weightA = direct ? directBuffer.address + embedWeightOffset : weightAddress("embed.conv_a.weight");
            params.biasA   = direct ? directBuffer.address + embedBiasOffset : weightAddress("embed.conv_a.bias");
            params.weightB = weightAddress("embed.conv_b.weight");
            params.biasB   = weightAddress("embed.conv_b.bias");
            params.H       = paddedH;
            params.W       = paddedW;
            setBytes(bytes, params);
          });
  return Result::eSuccess;
}

Result ViewportDenoiser::buildNetwork(bool direct)
{
  net         = &networks[direct];
  net->direct = direct;
  Result  result;
  Tensor* embed;
  if((result = addEmbedding(embed)) != Result::eSuccess)
    return result;
  net->embedding = embed;

  // The large workgroups of kpBlock are slower for small tensors, where there are not enough of them to fill the GPU
  auto useBlockKernel = [&](const Tensor* src) {
    return net->direct && (src->H * src->W >= minBlockKernelPixels || ctx.useBlockKernelsForAllSizes());
  };

  // Encoder
  Tensor* skips[4] = {embed};  // sources of the skip connections
  Tensor* x        = embed;
  for(int i = 0; i < 4; ++i)
  {
    const std::string block = "enc" + std::to_string(i);
    Tensor*           y;
    if(useBlockKernel(x) ? (result = addBlock(block, x, nullptr, true, block, &x, "", nullptr)) != Result::eSuccess :
                           (result = addConv(block, x, nullptr, block + ".spat", y)) != Result::eSuccess
                               || (result = addMlp(block, y, true, block, &x, "", nullptr)) != Result::eSuccess)
      return result;
    if(i < 3)
      skips[i + 1] = x;
  }

  // Bottleneck
  if(useBlockKernel(x) ?
         (result = addBlock("enc4a", x, nullptr, false, "enc4a", &x, "", nullptr)) != Result::eSuccess
             || (result = addBlock("enc4b", x, nullptr, false, "enc4b", &x, "feat4", &net->features[4])) != Result::eSuccess :
         (result = addConv("enc4a", x, nullptr, "enc4a", x)) != Result::eSuccess
             || (result = addConv("enc4b", x, nullptr, "enc4b", x)) != Result::eSuccess
             || (result = addMlp("enc4b", x, false, "", nullptr, "feat4", &net->features[4])) != Result::eSuccess)
    return result;

  // Decoder. The finest block has only features.
  for(int i = 3; i >= 0; --i)
  {
    const std::string block = "dec" + std::to_string(i);
    Tensor*           y;
    if(useBlockKernel(skips[i]) ?
           (result = addBlock(block, x, skips[i], false, block, i > 0 ? &x : nullptr, "feat" + std::to_string(i), &net->features[i]))
               != Result::eSuccess :
           (result = addConv(block, x, skips[i], block + ".spat", y)) != Result::eSuccess
               || (result = addMlp(block, y, false, block, i > 0 ? &x : nullptr, "feat" + std::to_string(i), &net->features[i]))
                      != Result::eSuccess)
      return result;
  }

  // Color pyramid
  if(temporal)
  {
    read(net->features[0]);
    read(net->warped);
    read(net->warpedHidden);
    net->color[0] = addTensor("color0", paddedH, paddedW, 4, 2);
    if((result = addTemporalStep("color0", "kt_color", paddedW, paddedH, colorGroupSize, colorGroupSize, colorConstants(alpha)))
       != Result::eSuccess)
      return result;
  }
  VkPipeline  downsamplePipeline, coarsestPipeline, filterPipeline;
  const char* filterKernel = temporal ? "kp_filter3" : "kp_filter";
  if((result = getPipeline("kp_downsample", colorConstants(alpha), false, downsamplePipeline)) != Result::eSuccess
     || (result = getPipeline(filterKernel, colorConstants(alpha, false), false, coarsestPipeline)) != Result::eSuccess
     || (result = getPipeline(filterKernel, colorConstants(alpha, true), false, filterPipeline)) != Result::eSuccess)
    return result;
  for(int i = 1; i < numLevels; ++i)
  {
    Tensor* src = net->color[i - 1];
    read(src);
    Tensor* dst = net->color[i] = addTensor("color" + std::to_string(i), src->H / 2, src->W / 2, 4, 2);
    addStep("color" + std::to_string(i), downsamplePipeline, ceilDiv(dst->W, colorGroupSize),
            ceilDiv(dst->H, colorGroupSize), 1, [=](std::vector<uint8_t>& bytes) {
              KpDownsampleParams params{};
              params.src  = address(src);
              params.dst  = address(dst);
              params.dstH = dst->H;
              params.dstW = dst->W;
              setBytes(bytes, params);
            });
  }

  // Filter the levels from the coarsest one. The finest level is filtered to the output image in cmdDenoise.
  Tensor* coarse = nullptr;
  for(int i = numLevels - 1; i > 0; --i)
  {
    read(net->color[i]);
    read(net->features[i]);
    if(coarse)
      read(coarse);
    Tensor* dst = addTensor("out" + std::to_string(i), net->color[i]->H, net->color[i]->W, 4, 2);
    addStep("filter" + std::to_string(i), coarse ? filterPipeline : coarsestPipeline, ceilDiv(dst->W, colorGroupSize),
            ceilDiv(dst->H, colorGroupSize), 1, [=](std::vector<uint8_t>& bytes) {
              KpFilterParams params{};
              params.color    = address(net->color[i]);
              params.features = address(net->features[i]);
              params.coarse   = address(coarse);
              params.dst      = address(dst);
              params.H = params.dstH = dst->H;
              params.W = params.dstW = dst->W;
              setBytes(bytes, params);
            });
    coarse = dst;
  }
  net->output1 = coarse;
  read(net->color[0]);
  read(net->features[0]);
  read(net->output1);
  return Result::eSuccess;
}

// Creates the pipelines of the steps recorded in cmdDenoise
Result ViewportDenoiser::createFramePipelines()
{
  Result            result;
  const std::string filterKernel = temporal ? "kp_filter3" : "kp_filter";
  if((result = getPipeline(filterKernel, colorConstants(alpha, true, true), false, outputPipeline)) != Result::eSuccess
     || (ctx.areImageViewsSupported()
         && (result = getPipeline(filterKernel + "_image", colorConstants(alpha, true, true), false, outputImagePipeline, true))
                != Result::eSuccess))
    return result;
  if(!temporal
     && ((result = getPipeline("input_process", {}, false, inputPipeline)) != Result::eSuccess
         || (result = getPipeline("kp_color", colorConstants(alpha), false, colorPipeline)) != Result::eSuccess
         || (ctx.areImageViewsSupported()
             && ((result = getPipeline("input_process_image", {}, false, inputImagePipeline, true)) != Result::eSuccess
                 || (result = getPipeline("kp_color_image", colorConstants(alpha), false, colorImagePipeline, true)) != Result::eSuccess))))
    return result;
  return Result::eSuccess;
}

Result ViewportDenoiser::createNetworks()
{
  // The first pass only collects the pipelines, to create them at the same time
  std::vector<ContextImpl::PipelineRequest> requests;
  for(int pass = 0; pass < 2; ++pass)
  {
    pipelineRequests = pass == 0 ? &requests : nullptr;
    networks[0]      = Network();
    networks[1]      = Network();
    directWeights.clear();

    // Both variants are needed if the layout of the matrices is not known yet
    const ContextImpl::MatrixLayout layout = ctx.getMatrixLayout();
    bool                            direct = layout != ContextImpl::MatrixLayout::eOther;
    if(direct && buildNetwork(true) != Result::eSuccess)
    {
      direct      = false;  // e.g. weights of a network with other blocks
      networks[1] = Network();
      directWeights.clear();
    }
    Result result = createFramePipelines();
    if(result == Result::eSuccess && (!direct || layout != ContextImpl::MatrixLayout::eDirect))
      result = buildNetwork(false);
    if(pass == 0)
      ctx.createPipelines(requests);
    else if(result != Result::eSuccess)
      return result;
  }
  return Result::eSuccess;
}

// -----------------------------------------------------------------------------------------------
// Initialization
// -----------------------------------------------------------------------------------------------

Result ViewportDenoiser::init(VkCommandBuffer cmd, const DenoiserCreateInfo& createInfo)
{
  temporal = createInfo.filter == Filter::eViewportTemporal;
  if(!cmd || createInfo.width == 0 || createInfo.height == 0 || createInfo.width > 65536 || createInfo.height > 65536
     || (!temporal && (createInfo.filter != Filter::eViewportSpatial || !createInfo.albedo || !createInfo.normal))
     || createInfo.cleanAux)
    return Result::eErrorInvalidArgument;
  alpha  = createInfo.alpha;
  H      = int(createInfo.height);
  W      = int(createInfo.width);
  inputH = createInfo.inputHeight ? int(createInfo.inputHeight) : H;
  inputW = createInfo.inputWidth ? int(createInfo.inputWidth) : W;
  if(!temporal && (inputH != H || inputW != W))
    return Result::eErrorInvalidArgument;
  // Inputs whose size is a third of the output rounded down are allowed
  if(inputH > H || inputW > W || H / maxUpscale > inputH || W / maxUpscale > inputW)
    return Result::eErrorInvalidArgument;
  featureChannels = temporal ? 16 : 32;

  // Weights
  const void* blob         = createInfo.weights;
  size_t      blobByteSize = createInfo.weightsByteSize;
  weightsName              = blob ? "custom" : temporal ? "rtvtdu_col_dsalb_nrm_rgh_z_mvzb" : "rtvsd_col_alb_nrm";
  if(!blob && !(blob = getEmbeddedWeights(weightsName.c_str(), &blobByteSize)))
    return Result::eErrorInvalidArgument;  // model not embedded
  weightsBlob.assign(static_cast<const uint8_t*>(blob), static_cast<const uint8_t*>(blob) + blobByteSize);
  if(!weights.parse(weightsBlob.data(), weightsBlob.size()))
    return Result::eErrorInvalidArgument;

  if(temporal)
  {
    const KpunetWeightsTensor* accum     = weights.find("accum_scale");
    const KpunetWeightsTensor* threshold = weights.find("disocclusion_threshold");
    // The shaders read 32 features per pixel of the finest level (of 2x2 pixels per position): 16 for the output
    // filter, then 16 for the color
    const KpunetWeightsTensor* finest = weights.find("dec0.fe_conv.weight");
    if(!accum || !threshold || !finest || roundUp(finest->dims[0], 16u) != 4 * 32)
      return Result::eErrorInvalidArgument;
    memcpy(&accumScale, weights.data + accum->offset, sizeof(float));
    memcpy(&disocclusionThreshold, weights.data + threshold->offset, sizeof(float));
    if(!(accumScale >= 0.f && accumScale <= 1.f) || !(disocclusionThreshold > 0.f && std::isfinite(disocclusionThreshold)))
      return Result::eErrorInvalidArgument;
  }

  paddedH   = roundUp(H, imageAlignment);
  paddedW   = std::max(roundUp(W, imageAlignment), minPaddedWidth);
  normScale = 1.f / puForward(65504.f);

  Result result;
  if((result = autoexposure.init(inputH, inputW)) != Result::eSuccess)
    return result;
  if((result = createNetworks()) != Result::eSuccess)
    return result;
  const bool direct = !networks[1].steps.empty(), portable = !networks[0].steps.empty();

  // Memory
  const char* keepTensors     = getenv("VK_OIDN_KEEP_TENSORS");  // see debug_tensors.h
  size_t      scratchByteSize = 0;
  for(Network& network : networks)
  {
    std::vector<ScratchTensor*> scratchTensors;
    for(auto& t : network.tensors)
    {
      if(keepTensors && atoi(keepTensors) > 0)
      {
        t->first = 0;
        t->last  = network.stepIndex;
      }
      scratchTensors.push_back(t.get());
    }
    if(!scratchTensors.empty())
      scratchByteSize = std::max(scratchByteSize, planScratchMemory(scratchTensors));
  }
  if((result = ctx.createBuffer(scratchByteSize, false, scratchBuffer)) != Result::eSuccess
     || (result = ctx.createBuffer(weights.dataByteSize, false, weightBuffer)) != Result::eSuccess
     || (direct && (result = ctx.createBuffer(directWeights.size() + directWeightPadding, false, directBuffer)) != Result::eSuccess)
     || (result = ctx.createBuffer(weights.dataByteSize + directWeights.size(), true, stagingBuffer)) != Result::eSuccess)
    return result;
  if(temporal)
  {
    const size_t imageByteSize = roundUp(size_t(paddedH) * paddedW * 8, memoryAlignment);
    const size_t depthByteSize = roundUp(size_t(inputH) * inputW * 4, memoryAlignment);
    historyOffset              = roundUp(sizeof(KtFrame), memoryAlignment);
    hiddenOffset               = historyOffset + imageByteSize;
    depthOffsets[0]            = hiddenOffset + imageByteSize;
    depthOffsets[1]            = depthOffsets[0] + depthByteSize;
    if((result = ctx.createBuffer(depthOffsets[1] + depthByteSize, false, historyBuffer)) != Result::eSuccess)
      return result;

    // Parameters that are the same for all frames
    frame.history       = historyBuffer.address + historyOffset;
    frame.hidden        = historyBuffer.address + hiddenOffset;
    frame.weightA       = weightAddress("embed.conv_a.weight");
    frame.biasA         = weightAddress("embed.conv_a.bias");
    frame.weightB       = weightAddress("embed.conv_b.weight");
    frame.biasB         = weightAddress("embed.conv_b.bias");
    frame.directWeights = directBuffer.address + embedWeightOffset;
    frame.directBiases  = directBuffer.address + embedBiasOffset;
    frame.inH           = inputH;
    frame.inW           = inputW;
    frame.H             = H;
    frame.W             = W;
    frame.paddedH       = paddedH;
    frame.paddedW       = paddedW;
    frame.normScale     = normScale;
    frame.invScale[0]   = float(inputW) / float(W);
    frame.invScale[1]   = float(inputH) / float(H);
    frame.upscale[0]    = 1.f / frame.invScale[0];
    frame.upscale[1]    = 1.f / frame.invScale[1];
  }

  for(Network& network : networks)
  {
    if(network.steps.empty())
      continue;
    net = &network;  // read by setParams
    std::vector<std::string> stepNames;
    if(!temporal)
      stepNames = {"input", "color0"};
    for(Step& step : network.steps)
    {
      step.setParams(step.params);
      stepNames.push_back(step.name);
    }
    stepNames.push_back("filter0");
    network.profiler = std::make_unique<Profiler>(ctx, weightsName + ", " + std::to_string(paddedW) + "x" + std::to_string(paddedH)
                                                           + (network.direct ? "" : ", portable kernels"));
    network.profiler->init(stepNames);
  }

  // Record the upload of the weights
  memcpy(stagingBuffer.mapped, weights.data, weights.dataByteSize);
  const VulkanFuncs& fn = ctx.getFuncs();
  VkBufferCopy       region{0, 0, weights.dataByteSize};
  fn.vkCmdCopyBuffer(cmd, stagingBuffer.buffer, weightBuffer.buffer, 1, &region);
  if(!directWeights.empty())
  {
    memcpy(static_cast<uint8_t*>(stagingBuffer.mapped) + weights.dataByteSize, directWeights.data(), directWeights.size());
    region = {weights.dataByteSize, 0, directWeights.size()};
    fn.vkCmdCopyBuffer(cmd, stagingBuffer.buffer, directBuffer.buffer, 1, &region);
  }
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0,
                          nullptr, 0, nullptr);

  if(direct && portable && (result = ctx.cmdCheckMatrixLayout(cmd)) != Result::eSuccess)
    return result;

  // The packed weights are no longer needed on the host
  directWeights.clear();
  directWeights.shrink_to_fit();
  weightsBlob.clear();
  weightsBlob.shrink_to_fit();
  weights = KpunetWeights();
  return Result::eSuccess;
}

// -----------------------------------------------------------------------------------------------
// Execution
// -----------------------------------------------------------------------------------------------

void ViewportDenoiser::cmdBeginFrame(VkCommandBuffer cmd, const DenoiseInputs& inputs, const ImageParams images[7], uint64_t exposurePtr)
{
  const bool first   = frameIndex == 0;
  frame.guide        = address(net->guide);
  frame.encoded      = address(net->encoded);
  frame.warped       = address(net->warped);
  frame.warpedHidden = address(net->warpedHidden);
  frame.embed        = address(net->embedding);
  frame.features = address(net->features[0]) + uint64_t(paddedH) * uint64_t(paddedW) * 16;  // the first ones are of the output filter
  frame.color0       = address(net->color[0]);
  frame.color        = images[0];
  frame.albedo       = images[1];
  frame.specular     = images[2];
  frame.normal       = images[3];
  frame.roughness    = images[4];
  frame.depth        = images[5];
  frame.motion       = images[6];
  frame.prevDepth    = historyBuffer.address + depthOffsets[frameIndex & 1];
  frame.dilatedDepth = historyBuffer.address + depthOffsets[~frameIndex & 1];
  // The exposure is always read from a valid address: some implementations (e.g. lavapipe) perform loads from null
  // pointers inside uniform branches that are not taken
  frame.exposure    = exposurePtr ? 1.f : inputs.inputScale;
  frame.exposurePtr = exposurePtr ? exposurePtr : historyBuffer.address + offsetof(KtFrame, exposure);
  for(int i = 0; i < 2; ++i)
  {
    const float jitter = std::isnan(inputs.jitterOffset[i]) ? 0.f : std::min(std::max(inputs.jitterOffset[i], -0.5f), 0.5f);
    frame.jitter[i]      = jitter;
    frame.jitterDelta[i] = (first ? 0.f : prevJitter[i]) - jitter;
    frame.motionScale[i] = first ? 0.f : inputs.motionScale[i];
    prevJitter[i]        = jitter;
  }
  frame.threshold  = first ? 0.f : disocclusionThreshold;
  frame.accumScale = first ? 0.f : accumScale;

  frame.flags = 0;
  if(inputs.normalView.view && !inputs.roughnessView.view)
    frame.flags |= ktRoughnessAlpha;
  if(inputs.hardwareDepth)
  {
    const float n = inputs.cameraNear, f = inputs.cameraFar;
    const float m22 = std::isinf(f) ? 0.f : n / (n - f);
    const float m32 = std::isinf(f) ? n : n * f / (f - n);
    frame.depthM22  = inputs.invertedDepth ? m22 : 1.f - m22;
    frame.depthM32  = inputs.invertedDepth ? m32 : -m32;
    frame.flags |= ktHardwareDepth;
  }

  // The previous frame may still be reading its parameters, and writing the history
  const VulkanFuncs& fn = ctx.getFuncs();
  VkMemoryBarrier    barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
  fn.vkCmdUpdateBuffer(cmd, historyBuffer.buffer, 0, sizeof(frame), &frame);
  if(first)
    fn.vkCmdFillBuffer(cmd, historyBuffer.buffer, historyOffset, VK_WHOLE_SIZE, 0);
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0,
                          nullptr, 0, nullptr);
}

Result ViewportDenoiser::cmdDenoise(VkCommandBuffer cmd, const DenoiseInputs& inputs)
{
  if(!cmd || (temporal && inputs.hardwareDepth && !(inputs.cameraNear > 0.f && inputs.cameraFar > inputs.cameraNear))
     || (temporal && inputs.invertedDepth && !inputs.hardwareDepth))
    return Result::eErrorInvalidArgument;

  // Either image views or buffers must be used for all images
  const bool        useViews      = inputs.colorView.view != VK_NULL_HANDLE;
  const VkImageView roughnessView = inputs.roughnessView.view ? inputs.roughnessView.view : inputs.normalView.view;
  const VkImageView views[ContextImpl::maxImageViews] = {inputs.colorView.view,          inputs.albedoView.view,
                                                         inputs.normalView.view,         inputs.outputView.view,
                                                         inputs.specularAlbedoView.view, roughnessView,
                                                         inputs.depthView.view,          inputs.motionView.view};
  const uint32_t    numViews                          = temporal ? ContextImpl::maxImageViews : 4;
  ImageParams       colorImage, albedo, normal, output;
  ImageParams       images[7];  // of the temporal filter
  if(useViews)
  {
    if(ctx.getMaxImageViews() < numViews)
      return Result::eErrorUnsupportedDevice;
    if(!inputs.albedoView.view || !inputs.normalView.view || !inputs.outputView.view || inputs.color.address
       || inputs.albedo.address || inputs.normal.address || inputs.output.address)
      return Result::eErrorInvalidArgument;
    if(temporal
       && (!inputs.specularAlbedoView.view || !inputs.depthView.view || !inputs.motionView.view
           || inputs.specularAlbedo.address || inputs.roughness.address || inputs.depth.address || inputs.motion.address))
      return Result::eErrorInvalidArgument;
    output.fmt = 3u << 24;  // 3 channels
  }
  else
  {
    const uint32_t minC = alpha ? 4 : 1, maxC = alpha ? 4 : 3;
    if(!isValidImage(inputs.color, minC, maxC) || !isValidImage(inputs.albedo) || !isValidImage(inputs.normal, 3)
       || !isValidImage(inputs.output, inputs.color.channels, inputs.color.channels) || inputs.inputScaleView.view
       || inputs.albedoView.view || inputs.normalView.view || inputs.outputView.view)
      return Result::eErrorInvalidArgument;
    const uint32_t width = uint32_t(inputW);
    colorImage           = getImageParams(inputs.color, width);
    albedo               = getImageParams(inputs.albedo, width);
    normal               = getImageParams(inputs.normal, width);
    output               = getImageParams(inputs.output, uint32_t(W));
    if(temporal)
    {
      if(!isValidImage(inputs.specularAlbedo) || !isValidImage(inputs.roughness) || !isValidImage(inputs.depth)
         || !isValidImage(inputs.motion, 3) || inputs.specularAlbedoView.view || inputs.roughnessView.view
         || inputs.depthView.view || inputs.motionView.view)
        return Result::eErrorInvalidArgument;
      const ImageParams params[7] = {colorImage,
                                     albedo,
                                     getImageParams(inputs.specularAlbedo, width),
                                     normal,
                                     getImageParams(inputs.roughness, width),
                                     getImageParams(inputs.depth, width),
                                     getImageParams(inputs.motion, width)};
      std::copy(params, params + 7, images);
    }
  }
  if(inputs.inputScaleAddress % 4 != 0 || (inputs.inputScaleAddress && inputs.inputScaleView.view))
    return Result::eErrorInvalidArgument;
  if(inputs.resetHistory)
    frameIndex = 0;

  // The check of the layout may have been completed since the last frame
  const bool useDirect = !networks[1].steps.empty()
                         && (networks[0].steps.empty() || ctx.getMatrixLayout() == ContextImpl::MatrixLayout::eDirect);
  net = &networks[useDirect];

  // Previous executions may still access the internal resources
  ctx.cmdComputeBarrier(cmd);
  net->profiler->cmdBegin(cmd);
  size_t profileStep = 0;

  // Exposure
  uint64_t   exposurePtr = inputs.inputScaleAddress;
  const bool automatic   = !exposurePtr && !inputs.inputScaleView.view && std::isnan(inputs.inputScale);
  if(automatic)
    autoexposure.cmdCompute(cmd, colorImage, useViews ? views : nullptr, (frameIndex > 0 && prevAutomatic) ? exposureWeight : 1.f);
  else if(inputs.inputScaleView.view)
    autoexposure.cmdCopyFrom(cmd, inputs.inputScaleView.view);
  if(automatic || inputs.inputScaleView.view)
    exposurePtr = autoexposure.getResultAddress();

  if(temporal)
    cmdBeginFrame(cmd, inputs, images, exposurePtr);
  else
  {
    // Network input, zero in the padding
    InputProcessParams in{};
    in.dst           = address(net->input);
    in.inputScalePtr = exposurePtr;
    in.inputPtr      = colorImage.ptr;
    in.albedoPtr     = albedo.ptr;
    in.normalPtr     = normal.ptr;
    in.inputHStride  = colorImage.hByteStride;
    in.inputFmt      = colorImage.fmt;
    in.albedoHStride = albedo.hByteStride;
    in.albedoFmt     = albedo.fmt;
    in.normalHStride = normal.hByteStride;
    in.normalFmt     = normal.fmt;
    in.dstH          = paddedH;
    in.dstW          = paddedW;
    in.dstC          = net->input->C;
    in.flags         = uint32_t(Transfer::PU) | 4u /* hdr */ | (useViews ? 16u | 32u : 0u) /* albedo, normal */;
    in.tileH         = H;
    in.tileW         = W;
    in.inputScale    = exposurePtr ? 1.f : inputs.inputScale;
    in.normScale     = normScale;
    net->profiler->cmdStepBegin(cmd, profileStep);
    if(useViews)
      ctx.cmdPushImageViews(cmd, views);
    ctx.cmdDispatch(cmd, useViews ? inputImagePipeline : inputPipeline, in, ceilDiv(uint32_t(paddedW), elementwiseGroupSizeX),
                    ceilDiv(uint32_t(paddedH), elementwiseGroupSizeY), 1, useViews);
    net->profiler->cmdStepEnd(cmd, profileStep++);

    // Finest level of the color pyramid, which repeats the edge of the image in the padding
    KpColorParams colorParams{};
    colorParams.dst        = address(net->color[0]);
    colorParams.src        = colorImage.ptr;
    colorParams.srcHStride = colorImage.hByteStride;
    colorParams.srcFmt     = colorImage.fmt;
    colorParams.dstH       = paddedH;
    colorParams.dstW       = paddedW;
    colorParams.H          = H;
    colorParams.W          = W;
    net->profiler->cmdStepBegin(cmd, profileStep);
    if(useViews)
      ctx.cmdPushImageViews(cmd, views);
    ctx.cmdDispatch(cmd, useViews ? colorImagePipeline : colorPipeline, colorParams,
                    uint32_t(ceilDiv(paddedW, colorGroupSize)), uint32_t(ceilDiv(paddedH, colorGroupSize)), 1, useViews);
    net->profiler->cmdStepEnd(cmd, profileStep++);
  }

  // Network, and filtering of the coarser levels
  for(const Step& step : net->steps)
  {
    const bool useStepViews = useViews && step.imagePipeline;
    net->profiler->cmdStepBegin(cmd, profileStep);
    if(useStepViews)
      ctx.cmdPushImageViews(cmd, views, numViews);
    ctx.cmdDispatch(cmd, useStepViews ? step.imagePipeline : step.pipeline, step.params.data(),
                    uint32_t(step.params.size()), step.groups[0], step.groups[1], step.groups[2], useStepViews);
    net->profiler->cmdStepEnd(cmd, profileStep++);
  }

  // Filter the finest level to the output image
  KpFilterParams filter{};
  filter.color      = address(net->color[0]);
  filter.features   = address(net->features[0]);
  filter.coarse     = address(net->output1);
  filter.dst        = output.ptr;
  filter.dstHStride = output.hByteStride;
  filter.dstFmt     = output.fmt;
  filter.H          = paddedH;
  filter.W          = paddedW;
  filter.dstH       = H;
  filter.dstW       = W;
  filter.flags      = 0;  // the values are already rounded to FP16
  filter.history    = temporal ? frame.history : 0;
  net->profiler->cmdStepBegin(cmd, profileStep);
  if(useViews)
    ctx.cmdPushImageViews(cmd, views);
  ctx.cmdDispatch(cmd, useViews ? outputImagePipeline : outputPipeline, filter, uint32_t(ceilDiv(W, colorGroupSize)),
                  uint32_t(ceilDiv(H, colorGroupSize)), 1, useViews);
  net->profiler->cmdStepEnd(cmd, profileStep);
  net->profiler->end();
  if(temporal)
  {
    prevAutomatic = automatic;
    ++frameIndex;
  }
  return Result::eSuccess;
}

}  // namespace vkoidn
