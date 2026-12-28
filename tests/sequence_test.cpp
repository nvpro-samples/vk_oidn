// Copyright 2026 NVIDIA Corporation
// SPDX-License-Identifier: Apache-2.0

// Command-line test for the temporal viewport filter: denoises and upscales the frames of a directory
// written by tests/scripts/gen_sequence.py, like a real-time application would, optionally compares the
// outputs with reference images and measures the GPU time.

#include "test_common.h"

static void printUsage()
{
  printf(
      "usage: vk_oidn_sequence_test dir [--size W H] [--frames n] [-t float|half]\n"
      "                             [-o output dir] [-r reference dir] [--maxerror e] [-n benchmarkRuns]\n"
      "                             [--soak seconds] (run the filter for some seconds before the frames)\n"
      "                             [--defer] (record the first frame before the creation is executed)\n"
      "                             [--dump dir] (intermediate tensors of every frame in dir/<frame>, which must\n"
      "                                           exist, with VK_OIDN_KEEP_TENSORS=1)\n"
      "                             [--images] (use storage image views instead of buffers)\n"
      "                             [--packed] (roughness in the alpha of the normal)\n"
      "                             [--tight] (buffers without padding, instead of 4 channels per pixel)\n"
      "                             [--alpha] (denoise the alpha of the color)\n"
      "                             [--gpu_exposure] (read the exposures of the frames that have one on the GPU)\n"
      "                             [--motion_scale x y] (scale of the motion, whose values are divided by it)\n"
      "                             [-d deviceIndex] [--validation]\n");
}

static std::string framePath(const std::string& dir, int frame, const std::string& suffix)
{
  char number[16];
  snprintf(number, sizeof(number), "%04d", frame);
  return dir + "/" + number + suffix;
}

// Parameters of a frame (sequence.txt)
struct Frame
{
  float jitter[2];
  float exposure;  // NaN = automatic
  bool  reset;
};

int main(int argc, char* argv[])
{
  App app;
  try
  {
    std::string                inputDir, outputDir, refDir, dumpDir;
    vkoidn::DenoiserCreateInfo createInfo;
    createInfo.filter = vkoidn::Filter::eViewportTemporal;
    bool   half = false, useImages = false, packed = false, tight = false, gpuExposure = false, validation = false;
    float  motionScale[2] = {1.f, 1.f};
    double maxError       = 0.005;  // see denoise_test.cpp
    double soakSeconds    = 0.0;
    bool   deferCreation  = false;
    int    numFrames = 1 << 30, numRuns = 0, deviceIndex = -1;

    for(int i = 1; i < argc; ++i)
    {
      const std::string arg  = argv[i];
      auto              next = [&]() -> std::string {
        if(i + 1 >= argc)
          throw std::runtime_error("missing value for " + arg);
        return argv[++i];
      };
      if(arg == "--size")
      {
        createInfo.width  = uint32_t(std::stoul(next()));
        createInfo.height = uint32_t(std::stoul(next()));
      }
      else if(arg == "--frames")
        numFrames = std::stoi(next());
      else if(arg == "-t")
        half = next() == "half";
      else if(arg == "-o")
        outputDir = next();
      else if(arg == "-r")
        refDir = next();
      else if(arg == "--maxerror")
        maxError = std::stod(next());
      else if(arg == "-n")
        numRuns = std::stoi(next());
      else if(arg == "--soak")
        soakSeconds = std::stod(next());
      else if(arg == "--defer")
        deferCreation = true;
      else if(arg == "--dump")
        dumpDir = next();
      else if(arg == "--images")
        useImages = true;
      else if(arg == "--packed")
        packed = true;
      else if(arg == "--tight")
        tight = true;
      else if(arg == "--alpha")
        createInfo.alpha = true;
      else if(arg == "--gpu_exposure")
        gpuExposure = true;
      else if(arg == "--motion_scale")
      {
        motionScale[0] = std::stof(next());
        motionScale[1] = std::stof(next());
      }
      else if(arg == "-d")
        deviceIndex = std::stoi(next());
      else if(arg == "--validation")
        validation = true;
      else if(inputDir.empty() && arg[0] != '-')
        inputDir = arg;
      else
      {
        printUsage();
        return 1;
      }
    }
    // The soak would run before the creation
    if(inputDir.empty() || (packed && tight) || (deferCreation && soakSeconds > 0.0) || numFrames <= 0)
    {
      printUsage();
      return 1;
    }

    // Parameters: the depth, then the frames
    vkoidn::DenoiseInputs inputs;
    std::vector<Frame>    frames;
    std::ifstream         sequence(inputDir + "/sequence.txt");
    std::string           v[4];  // strings, because of inf and nan
    if(sequence >> v[0] >> v[1] >> v[2] >> v[3])
    {
      inputs.hardwareDepth = std::stoi(v[0]) != 0;
      inputs.cameraNear    = std::stof(v[1]);
      inputs.cameraFar     = std::stof(v[2]);
      inputs.invertedDepth = std::stoi(v[3]) != 0;
    }
    while(sequence >> v[0] >> v[1] >> v[2] >> v[3])
      frames.push_back({{std::stof(v[0]), std::stof(v[1])}, std::stof(v[2]), std::stoi(v[3]) != 0});
    if(frames.empty())
      throw std::runtime_error("cannot read " + inputDir + "/sequence.txt");
    numFrames = std::min(numFrames, int(frames.size()));

    const Image first  = loadPFM(framePath(inputDir, 0, "_color.pfm"));
    const int   inputW = first.width, inputH = first.height;
    if(createInfo.width == 0)
    {
      createInfo.width  = uint32_t(inputW);
      createInfo.height = uint32_t(inputH);
    }
    createInfo.inputWidth  = uint32_t(inputW);
    createInfo.inputHeight = uint32_t(inputH);
    const int W = int(createInfo.width), H = int(createInfo.height);

    // Vulkan
    app.init(deviceIndex, validation);
    vkoidn::ContextCreateInfo contextInfo;
    contextInfo.instance              = app.instance;
    contextInfo.physicalDevice        = app.physicalDevice;
    contextInfo.device                = app.device;
    contextInfo.getInstanceProcAddr   = vkGetInstanceProcAddr;
    contextInfo.getDeviceProcAddr     = vkGetDeviceProcAddr;
    contextInfo.enabledExtensions     = app.extensions.data();
    contextInfo.enabledExtensionCount = uint32_t(app.extensions.size());
    std::unique_ptr<vkoidn::Context> context;
    vkoidn::Result                   result = vkoidn::Context::create(contextInfo, context);
    if(result != vkoidn::Result::eSuccess)
      throw std::runtime_error(std::string("context creation failed: ") + vkoidn::getResultString(result));
    if(useImages && !context->areImageViewsSupported())
      throw std::runtime_error("image views are not supported (VK_KHR_push_descriptor)");

    VkCommandBuffer                   cmd = app.beginCommands();
    std::unique_ptr<vkoidn::Denoiser> denoiser;
    result = vkoidn::Denoiser::create(*context, cmd, createInfo, denoiser);
    if(result != vkoidn::Result::eSuccess)
      throw std::runtime_error(std::string("denoiser creation failed: ") + vkoidn::getResultString(result));
    VkCommandBuffer creationCmd = deferCreation ? cmd : VK_NULL_HANDLE;  // submitted after recording the first frame
    if(!deferCreation)
      app.submitAndWait(cmd);
    printf("Device: %s, cooperative matrices: %s\n", context->getDeviceName(), context->isCooperativeMatrixEnabled() ? "yes" : "no");
    printf("Weights: %s, %dx%d -> %dx%d, memory: %.1f MB\n", denoiser->getWeightsName(), inputW, inputH, W, H,
           denoiser->getMemoryUsage() / (1024. * 1024.));

    // Images: the inputs, then the output. They have 4 channels, of which the last one is only used by the alpha
    // and the packed roughness, or only the used channels (tight). The depth and motion always have 32-bit floats.
    enum
    {
      eColor,
      eAlbedo,
      eSpecular,
      eNormal,
      eRoughness,
      eDepth,
      eMotion,
      eOutput,
      eCount
    };
    const char* suffixes[eOutput] = {"_color.pfm",     "_albedo.pfm", "_specular.pfm", "_normal.pfm",
                                     "_roughness.pfm", "_depth.pfm",  "_motion.pfm"};
    auto        isHalf            = [&](int i) { return half && i != eDepth && i != eMotion; };
    const int   outputChannels    = createInfo.alpha ? 4 : 3;
    auto        usedChannels      = [&](int i) {
      return (i == eRoughness || i == eDepth) ? 1 : (i == eColor || i == eOutput) ? outputChannels : 3;
    };
    auto                numChannels = [&](int i) { return (tight && !useImages) ? usedChannels(i) : 4; };
    auto                pixelSize   = [&](int i) { return size_t(numChannels(i) * (isHalf(i) ? 2 : 4)); };
    auto                numPixels   = [&](int i) { return i == eOutput ? size_t(W) * H : size_t(inputW) * inputH; };
    std::vector<Buffer> buffers(eCount), staging(eCount);
    std::vector<App::ImageResource> images(eCount);
    cmd = app.beginCommands();
    for(int i = 0; i < eCount; ++i)
    {
      staging[i] = app.createBuffer(numPixels(i) * pixelSize(i), true);
      if(useImages)
      {
        images[i] = app.createImage(uint32_t(i == eOutput ? W : inputW), uint32_t(i == eOutput ? H : inputH),
                                    isHalf(i) ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R32G32B32A32_SFLOAT);
        App::toGeneralLayout(cmd, images[i].image);
      }
      else
        buffers[i] = app.createBuffer(numPixels(i) * pixelSize(i), false);
    }
    Buffer             exposureStaging = app.createBuffer(4, true), exposureBuffer = app.createBuffer(4, false);
    App::ImageResource exposureImage = app.createImage(1, 1, VK_FORMAT_R32_SFLOAT);
    App::toGeneralLayout(cmd, exposureImage.image);
    app.submitAndWait(cmd);

    auto copyImage = [&](VkCommandBuffer cmd, int i, bool upload) {
      if(useImages)
      {
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent      = {uint32_t(i == eOutput ? W : inputW), uint32_t(i == eOutput ? H : inputH), 1};
        if(upload)
          vkCmdCopyBufferToImage(cmd, staging[i].buffer, images[i].image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        else
          vkCmdCopyImageToBuffer(cmd, images[i].image, VK_IMAGE_LAYOUT_GENERAL, staging[i].buffer, 1, &region);
      }
      else
      {
        VkBufferCopy region{0, 0, numPixels(i) * pixelSize(i)};
        vkCmdCopyBuffer(cmd, upload ? staging[i].buffer : buffers[i].buffer,
                        upload ? buffers[i].buffer : staging[i].buffer, 1, &region);
      }
    };

    inputs.motionScale[0]                 = motionScale[0];
    inputs.motionScale[1]                 = motionScale[1];
    vkoidn::ImageViewImage* views[eCount] = {&inputs.colorView,  &inputs.albedoView,    &inputs.specularAlbedoView,
                                             &inputs.normalView, &inputs.roughnessView, &inputs.depthView,
                                             &inputs.motionView, &inputs.outputView};
    vkoidn::BufferImage*    bufferImages[eCount] = {&inputs.color,  &inputs.albedo,    &inputs.specularAlbedo,
                                                    &inputs.normal, &inputs.roughness, &inputs.depth,
                                                    &inputs.motion, &inputs.output};
    for(int i = 0; i < eCount; ++i)
    {
      if(useImages)
      {
        if(i != eRoughness || !packed)
          views[i]->view = images[i].view;
      }
      else
      {
        bufferImages[i]->address         = buffers[i].address;
        bufferImages[i]->format          = isHalf(i) ? vkoidn::Format::eHalf : vkoidn::Format::eFloat;
        bufferImages[i]->pixelByteStride = tight ? 0 : uint32_t(pixelSize(i));
        bufferImages[i]->channels        = uint32_t(usedChannels(i));
      }
    }
    if(packed && !useImages)
      inputs.roughness.address = buffers[eNormal].address + pixelSize(eNormal) / 4 * 3;

    int    exitCode      = 0;
    double worstError    = 0;
    size_t worstOutliers = 0;
    Image  output, outputAlpha;
    output.width = outputAlpha.width = W;
    output.height = outputAlpha.height = H;
    output.data.resize(size_t(W) * H * 3);
    outputAlpha.data.resize(size_t(W) * H * 3);
    std::vector<float> outputValues(size_t(W) * H * outputChannels);
    if(soakSeconds > 0.0)
      soak(app, *denoiser, inputs, soakSeconds);  // with undefined images. The first frame resets the history.

    for(int frame = 0; frame < numFrames; ++frame)
    {
      // Load the frame
      std::vector<Image> frameImages;
      for(const char* suffix : suffixes)
        frameImages.push_back(loadPFM(framePath(inputDir, frame, suffix)));
      const Image alpha = createInfo.alpha ? loadPFM(framePath(inputDir, frame, "_alpha.pfm")) : Image();
      for(int i = 0; i < eOutput; ++i)
      {
        for(size_t pixel = 0; pixel < numPixels(i); ++pixel)
        {
          float rgba[4] = {frameImages[i].data[pixel * 3], frameImages[i].data[pixel * 3 + 1],
                           frameImages[i].data[pixel * 3 + 2], 0.f};
          if(i == eNormal && packed)
            rgba[3] = frameImages[eRoughness].data[pixel * 3];
          if(i == eColor && createInfo.alpha)
            rgba[3] = alpha.data[pixel * 3];
          if(i == eMotion)
          {
            rgba[0] /= motionScale[0];
            rgba[1] /= motionScale[1];
          }
          const int C = numChannels(i);
          for(int c = 0; c < C; ++c)
          {
            if(isHalf(i))
              static_cast<uint16_t*>(staging[i].mapped)[pixel * C + c] = floatToHalf(rgba[c]);
            else
              static_cast<float*>(staging[i].mapped)[pixel * C + c] = rgba[c];
          }
        }
      }

      // Denoise
      inputs.jitterOffset[0]     = frames[frame].jitter[0];
      inputs.jitterOffset[1]     = frames[frame].jitter[1];
      inputs.resetHistory        = frames[frame].reset || (frame == 0 && soakSeconds > 0.0);
      inputs.inputScale          = frames[frame].exposure;
      inputs.inputScaleAddress   = 0;
      inputs.inputScaleView.view = VK_NULL_HANDLE;
      cmd                        = app.beginCommands();
      if(gpuExposure && !std::isnan(frames[frame].exposure))
      {
        *static_cast<float*>(exposureStaging.mapped) = frames[frame].exposure;
        inputs.inputScale                            = 100.f;  // must be ignored
        if(useImages)
        {
          VkBufferImageCopy region{};
          region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
          region.imageExtent      = {1, 1, 1};
          vkCmdCopyBufferToImage(cmd, exposureStaging.buffer, exposureImage.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
          inputs.inputScaleView.view = exposureImage.view;
        }
        else
        {
          VkBufferCopy region{0, 0, 4};
          vkCmdCopyBuffer(cmd, exposureStaging.buffer, exposureBuffer.buffer, 1, &region);
          inputs.inputScaleAddress = exposureBuffer.address;
        }
      }
      for(int i = 0; i < eOutput; ++i)
        copyImage(cmd, i, true);
      App::barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
      result = denoiser->cmdDenoise(cmd, inputs);
      if(result != vkoidn::Result::eSuccess)
        throw std::runtime_error(std::string("cmdDenoise failed: ") + vkoidn::getResultString(result));
      App::barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
      copyImage(cmd, eOutput, false);
      App::barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
      if(creationCmd)
        app.submitAndWait(creationCmd);
      creationCmd = VK_NULL_HANDLE;
      app.submitAndWait(cmd);

      for(size_t pixel = 0; pixel < numPixels(eOutput); ++pixel)
        for(int c = 0; c < outputChannels; ++c)
        {
          const size_t i     = pixel * numChannels(eOutput) + c;
          const float  value = isHalf(eOutput) ? halfToFloat(static_cast<const uint16_t*>(staging[eOutput].mapped)[i]) :
                                                 static_cast<const float*>(staging[eOutput].mapped)[i];
          outputValues[pixel * outputChannels + c] = value;
          if(c < 3)
            output.data[pixel * 3 + c] = value;
          else
            std::fill_n(&outputAlpha.data[pixel * 3], 3, value);
        }
      const std::string name = framePath("", frame, ".pfm");
      if(!outputDir.empty())
      {
        savePFM(outputDir + name, output);
        if(createInfo.alpha)
          savePFM(alphaPath(outputDir + name), outputAlpha);
      }
      if(!dumpDir.empty())
        saveTensors(app, *denoiser, framePath(dumpDir, frame, ""), outputValues, W, H, outputChannels);
      if(!refDir.empty())
      {
        auto compare = [&](const Image& image, const std::string& path) {
          const Image ref = loadPFM(path);
          if(ref.width != W || ref.height != H)
            throw std::runtime_error("reference size mismatch");
          size_t numOutliers;
          worstError    = std::max(worstError, compareImages(image, ref, numOutliers));
          worstOutliers = std::max(worstOutliers, numOutliers);
        };
        compare(output, refDir + name);
        if(createInfo.alpha)
          compare(outputAlpha, alphaPath(refDir + name));
      }
    }
    if(!refDir.empty())
    {
      // The differences of the previous frames accumulate in the history. The layers are checked separately with
      // tests/scripts/compare_tensors.py.
      const bool ok = worstError <= maxError && worstOutliers <= output.data.size() / 1000;
      printf("Compare: %d frames, worst avgerror=%g, outliers=%zu -> %s\n", numFrames, worstError, worstOutliers, ok ? "OK" : "FAILED");
      exitCode = ok ? 0 : 1;
    }

    // Benchmark: a warm-up batch of numRuns denoisings of the last frame, then a timed batch, each recorded into one
    // command buffer. Prints the GPU time between timestamps written before and after the batch, divided by numRuns.
    if(numRuns > 0)
    {
      VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      queryInfo.queryType  = VK_QUERY_TYPE_TIMESTAMP;
      queryInfo.queryCount = 2;
      VkQueryPool queryPool;
      VK_CHECK(vkCreateQueryPool(app.device, &queryInfo, nullptr, &queryPool));
      for(int batch = 0; batch < 2; ++batch)
      {
        vkResetQueryPool(app.device, queryPool, 0, 2);
        cmd = app.beginCommands();
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 0);
        for(int run = 0; run < numRuns; ++run)
          denoiser->cmdDenoise(cmd, inputs);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, 1);
        app.submitAndWait(cmd);
      }
      uint64_t timestamps[2];
      VK_CHECK(vkGetQueryPoolResults(app.device, queryPool, 0, 2, sizeof(timestamps), timestamps, sizeof(uint64_t),
                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      printf("GPU time: %.3f msec/image (%d runs)\n",
             double(timestamps[1] - timestamps[0]) * app.timestampPeriod * 1e-6 / numRuns, numRuns);
      vkDestroyQueryPool(app.device, queryPool, nullptr);
    }

    for(int i = 0; i < eCount; ++i)
    {
      app.destroyBuffer(staging[i]);
      if(useImages)
        app.destroyImage(images[i]);
      else
        app.destroyBuffer(buffers[i]);
    }
    app.destroyBuffer(exposureStaging);
    app.destroyBuffer(exposureBuffer);
    app.destroyImage(exposureImage);
    denoiser.reset();
    context.reset();
    app.destroy();
    if(validation)
    {
      printf("Validation errors: %d -> %s\n", g_validationErrors, g_validationErrors == 0 ? "OK" : "FAILED");
      if(g_validationErrors != 0)
        exitCode = 1;
    }
    return exitCode;
  }
  catch(const std::exception& e)
  {
    fprintf(stderr, "Error: %s\n", e.what());
    app.destroy();
    return 1;
  }
}
