// Copyright 2026 NVIDIA Corporation
// SPDX-License-Identifier: Apache-2.0

// Checks that the library accepts valid parameters and returns an error for invalid ones, without recording
// commands that are invalid. Needs a Vulkan device.
//
//   vk_oidn_api_test [-d deviceIndex] [--validation]

#include "test_common.h"
#include "kpunet_weights.h"
#include "weights.h"
#include <functional>

using namespace vkoidn;

// The members of the first versions must keep their order
static bool isMemberOrderKept()
{
  const DenoiserCreateInfo info{1920, 1080, false, true, true, true, true, Quality::eFast, 100, nullptr, 1};
  return info.width == 1920 && info.height == 1080 && !info.hdr && info.srgb && info.albedo && info.normal
         && info.cleanAux && info.quality == Quality::eFast && info.maxMemoryMB == 100 && !info.weights
         && info.weightsByteSize == 1 && info.filter == Filter::eRT;
}

int main(int argc, char* argv[])
{
  int  deviceIndex = -1, numErrors = 0, numChecks = 0;
  bool validation = false;
  App  app;
  try
  {
    for(int i = 1; i < argc; ++i)
    {
      const std::string arg = argv[i];
      if(arg == "-d" && i + 1 < argc)
        deviceIndex = std::stoi(argv[++i]);
      else if(arg == "--validation")
        validation = true;
      else
      {
        printf("Usage: vk_oidn_api_test [-d deviceIndex] [--validation]\n");
        return 1;
      }
    }
    app.init(deviceIndex, validation);
    ContextCreateInfo contextInfo;
    contextInfo.instance              = app.instance;
    contextInfo.physicalDevice        = app.physicalDevice;
    contextInfo.device                = app.device;
    contextInfo.getInstanceProcAddr   = vkGetInstanceProcAddr;
    contextInfo.getDeviceProcAddr     = vkGetDeviceProcAddr;
    contextInfo.enabledExtensions     = app.extensions.data();
    contextInfo.enabledExtensionCount = uint32_t(app.extensions.size());
    std::unique_ptr<Context> context;
    if(Context::create(contextInfo, context) != Result::eSuccess)
      throw std::runtime_error("context creation failed");
    printf("Device: %s\n", context->getDeviceName());

    auto check = [&](const std::string& name, Result actual, Result expected) {
      ++numChecks;
      if(actual != expected)
      {
        printf("FAILED %s: %s instead of %s\n", name.c_str(), getResultString(actual), getResultString(expected));
        ++numErrors;
      }
    };
    const Result ok = Result::eSuccess, invalid = Result::eErrorInvalidArgument;

    check("order of the members", isMemberOrderKept() ? ok : invalid, ok);

    // Creation
    auto createInfo = [](Filter filter, uint32_t width, uint32_t height, uint32_t inputWidth = 0, uint32_t inputHeight = 0) {
      DenoiserCreateInfo info;
      info.filter      = filter;
      info.width       = width;
      info.height      = height;
      info.inputWidth  = inputWidth;
      info.inputHeight = inputHeight;
      info.albedo = info.normal = true;
      return info;
    };
    auto create = [&](const std::string& name, const DenoiserCreateInfo& info, Result expected) {
      std::unique_ptr<Denoiser> denoiser;
      VkCommandBuffer           cmd    = app.beginCommands();
      const Result              result = Denoiser::create(*context, cmd, info, denoiser);
      app.submitAndWait(cmd);
      check(name, result, expected);
      if((result == Result::eSuccess) != (denoiser != nullptr))
      {
        printf("FAILED %s: the denoiser does not match the result\n", name.c_str());
        ++numErrors;
      }
    };
    const Filter temporal = Filter::eViewportTemporal, spatial = Filter::eViewportSpatial, rt = Filter::eRT;
    for(Filter filter : {rt, spatial, temporal})
    {
      const std::string prefix = "filter " + std::to_string(int(filter)) + ", ";
      create(prefix + "1x1", createInfo(filter, 1, 1), ok);
      create(prefix + "no size", createInfo(filter, 0, 64), invalid);
      create(prefix + "same input size", createInfo(filter, 64, 48, 64, 48), ok);
      create(prefix + "larger inputs", createInfo(filter, 64, 48, 65, 48), invalid);

      std::vector<uint32_t> garbage(1024, 0x12345678u);
      DenoiserCreateInfo    info = createInfo(filter, 64, 48);
      info.weights               = garbage.data();
      info.weightsByteSize       = garbage.size() * 4;
      create(prefix + "wrong weights", info, invalid);
      info.weightsByteSize = 0;
      create(prefix + "empty weights", info, invalid);
    }
    size_t weightsByteSize = 0;
    if(const void* embedded = getEmbeddedWeights("rtvtdu_col_dsalb_nrm_rgh_z_mvzb", &weightsByteSize))
    {
      std::vector<uint64_t> weights((weightsByteSize + 7) / 8);  // aligned
      memcpy(weights.data(), embedded, weightsByteSize);
      DenoiserCreateInfo info = createInfo(temporal, 64, 48);
      info.weights            = weights.data();
      info.weightsByteSize    = weightsByteSize;
      create("temporal weights", info, ok);
      auto* header  = reinterpret_cast<KpunetWeightsHeader*>(weights.data());
      auto* tensors = reinterpret_cast<KpunetWeightsTensor*>(header + 1);
      for(uint32_t i = 0; i < header->numTensors; ++i)
        if(strncmp(tensors[i].name, "dec0.fe_conv.", 13) == 0)
        {
          tensors[i].dims[0] /= 2;
          tensors[i].byteSize /= 2;
        }
      create("temporal weights with too few features", info, invalid);

      // Large enough for the block kernels
      info                 = createInfo(temporal, 640, 360);
      info.weights         = weights.data();
      info.weightsByteSize = weightsByteSize;
      memcpy(weights.data(), embedded, weightsByteSize);
      for(uint32_t i = 0; i < header->numTensors; ++i)
        if(strcmp(tensors[i].name, "enc1.proj_conv.residual_scale") == 0)
        {
          const uint32_t nan = 0x7fc00000u;
          memcpy(reinterpret_cast<char*>(weights.data()) + header->dataOffset + tensors[i].offset, &nan, sizeof(nan));
        }
      create("temporal weights with a residual scale that is not finite", info, invalid);
      memcpy(weights.data(), embedded, weightsByteSize);
      for(uint32_t i = 0; i < header->numTensors; ++i)
      {
        KpunetWeightsTensor& t = tensors[i];
        if(strncmp(t.name, "enc0.", 5) != 0 || t.dims[0] < 32)
          continue;
        // 96 channels -> 32 channels, except the inputs of the block
        t.dims[0] /= 3;
        t.byteSize /= 3;
        if(t.dims[2] == 1 && strstr(t.name, ".weight"))
        {
          t.dims[1] /= 3;
          t.byteSize /= 3;
        }
      }
      create("temporal weights with a block of 32 channels", info, invalid);  // the next block has other inputs
    }
    create("spatial upscaling", createInfo(spatial, 64, 48, 32, 24), invalid);
    create("RT upscaling", createInfo(rt, 64, 48, 32, 24), invalid);
    create("2x", createInfo(temporal, 64, 48, 32, 24), ok);
    create("3x rounded down", createInfo(temporal, 101, 62, 33, 20), ok);
    create("more than 3x", createInfo(temporal, 101, 62, 32, 20), invalid);
    {
      DenoiserCreateInfo info = createInfo(spatial, 64, 48);
      info.normal             = false;
      create("spatial without normal", info, invalid);
      info          = createInfo(spatial, 64, 48);
      info.cleanAux = true;
      create("spatial with cleanAux", info, invalid);
      info       = createInfo(rt, 64, 48);
      info.alpha = true;
      create("RT with alpha", info, invalid);
      info        = createInfo(rt, 64, 48);
      info.albedo = false;
      create("RT with normal, without albedo", info, invalid);
    }

    // Inputs: one buffer is enough, because only the parameters are checked
    const uint32_t W = 64, H = 48;
    Buffer        inputBuffer = app.createBuffer(W * H * 16, false), outputBuffer = app.createBuffer(W * H * 16, false);
    DenoiseInputs valid;
    for(BufferImage* image : {&valid.color, &valid.albedo, &valid.normal, &valid.specularAlbedo, &valid.motion})
      image->address = inputBuffer.address;
    for(BufferImage* image : {&valid.roughness, &valid.depth})
    {
      image->address  = inputBuffer.address;
      image->channels = 1;
    }
    valid.output.address = outputBuffer.address;

    for(Filter filter : {rt, spatial, temporal})
    {
      std::unique_ptr<Denoiser> denoiser;
      VkCommandBuffer           cmd = app.beginCommands();
      vkCmdFillBuffer(cmd, inputBuffer.buffer, 0, VK_WHOLE_SIZE, 0x3F000000u);  // 0.5
      if(Denoiser::create(*context, cmd, createInfo(filter, W, H), denoiser) != Result::eSuccess)
        throw std::runtime_error("denoiser creation failed");
      app.submitAndWait(cmd);

      auto denoise = [&](const std::string& name, Result expected, const std::function<void(DenoiseInputs&)>& change) {
        DenoiseInputs inputs = valid;
        change(inputs);
        cmd                 = app.beginCommands();
        const Result result = denoiser->cmdDenoise(cmd, inputs);
        app.submitAndWait(cmd);
        check("filter " + std::to_string(int(filter)) + ", " + name, result, expected);
      };
      denoise("valid", ok, [](DenoiseInputs&) {});
      denoise("no color", invalid, [](DenoiseInputs& i) { i.color.address = 0; });
      denoise("no normal", invalid, [](DenoiseInputs& i) { i.normal.address = 0; });
      denoise("no output", invalid, [](DenoiseInputs& i) { i.output.address = 0; });
      denoise("5 channels", invalid, [](DenoiseInputs& i) { i.color.channels = 5; });
      denoise("small stride", invalid, [](DenoiseInputs& i) { i.color.pixelByteStride = 8; });
      denoise("unaligned address", invalid, [](DenoiseInputs& i) { i.color.address += 1; });
      denoise("unaligned exposure", invalid, [&](DenoiseInputs& i) { i.inputScaleAddress = inputBuffer.address + 2; });
      denoise("exposure address", ok, [&](DenoiseInputs& i) { i.inputScaleAddress = inputBuffer.address; });
      if(filter == rt)
        continue;
      denoise("output channels", invalid, [](DenoiseInputs& i) { i.output.channels = 1; });
      if(filter == spatial)
        continue;
      denoise("no motion", invalid, [](DenoiseInputs& i) { i.motion.address = 0; });
      denoise("motion with 2 channels", invalid, [](DenoiseInputs& i) { i.motion.channels = 2; });
      denoise("no roughness", invalid, [](DenoiseInputs& i) { i.roughness.address = 0; });
      denoise("hardware depth without planes", invalid, [](DenoiseInputs& i) { i.hardwareDepth = true; });
      denoise("hardware depth", ok, [](DenoiseInputs& i) {
        i.hardwareDepth = true;
        i.cameraNear    = 0.1f;
      });
      denoise("far before near", invalid, [](DenoiseInputs& i) {
        i.hardwareDepth = true;
        i.cameraNear    = 1.f;
        i.cameraFar     = 0.5f;
      });
      denoise("inverted linear depth", invalid, [](DenoiseInputs& i) { i.invertedDepth = true; });
    }
    app.destroyBuffer(inputBuffer);
    app.destroyBuffer(outputBuffer);
    printf("%d checks, %d errors\n", numChecks, numErrors);
  }
  catch(const std::exception& e)
  {
    fprintf(stderr, "Error: %s\n", e.what());
    ++numErrors;
  }
  app.destroy();
  if(validation)
    printf("Validation errors: %d -> %s\n", g_validationErrors, g_validationErrors == 0 ? "OK" : "FAILED");
  return (numErrors == 0 && g_validationErrors == 0) ? 0 : 1;
}
