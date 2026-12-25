// Copyright 2026 NVIDIA Corporation
// Portions Copyright 2018 Intel Corporation (Open Image Denoise), modified by NVIDIA
// SPDX-License-Identifier: Apache-2.0

// Command-line test for vk_oidn: denoises PFM images, optionally compares the output to a reference
// image and measures the GPU time.

#include "test_common.h"

// -------------------------------------------------------------------------------------------------
// Main
// -------------------------------------------------------------------------------------------------

static void printUsage()
{
  printf("usage: vk_oidn_denoise_test (--hdr|--ldr) color.pfm [--alb albedo.pfm] [--nrm normal.pfm]\n"
         "                            [--srgb] [--clean_aux] [-q high|balanced|fast] [-t float|half]\n"
         "                            [--is inputScale] [--maxmem MB] [-o output.pfm] [-r ref.pfm]\n"
         "                            [--maxerror e] [-n benchmarkRuns] [-d deviceIndex]\n"
         "                            [--soak seconds] (run the filter for some seconds before the output)\n"
         "                            [--bench] (wall-clock time per image like oidnBenchmark)\n"
         "                            [--gpu_is] (read the input scale on the GPU, from a buffer or an image)\n"
         "                            [--viewport] (spatial viewport filter of Open Image Denoise 3.0)\n"
         "                            [--alpha alpha.pfm] (its alpha channel; the reference is ref_alpha.pfm)\n"
         "                            [--dump dir] (its intermediate tensors, with VK_OIDN_KEEP_TENSORS=1)\n"
         "                            [--images] (use RGBA storage image views instead of buffers)\n"
         "                            [--validation] (Khronos validation layer, fails on errors)\n");
}

int main(int argc, char* argv[])
{
  App app;
  try
  {
    std::string colorPath, albedoPath, normalPath, inputAlphaPath, outputPath, refPath, dumpPath;
    vkoidn::DenoiserCreateInfo createInfo;
    bool half = false;
    bool useImages = false;
    bool validation = false;
    bool benchSync = false;
    bool gpuInputScale = false;
    float inputScale = std::numeric_limits<float>::quiet_NaN();
    double maxError = -1; // default: 0.003, viewport filters: 0.005
    int numRuns = 0, deviceIndex = -1;
    double soakSeconds = 0.0;

    for (int i = 1; i < argc; ++i)
    {
      const std::string arg = argv[i];
      auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg); return argv[++i]; };
      if (arg == "--hdr")            { colorPath = next(); createInfo.hdr = true; }
      else if (arg == "--ldr")       { colorPath = next(); createInfo.hdr = false; }
      else if (arg == "--alb")       albedoPath = next();
      else if (arg == "--nrm")       normalPath = next();
      else if (arg == "--viewport")  createInfo.filter = vkoidn::Filter::eViewportSpatial;
      else if (arg == "--alpha")     { inputAlphaPath = next(); createInfo.alpha = true; }
      else if (arg == "--gpu_is")    gpuInputScale = true;
      else if (arg == "--dump")      dumpPath = next();
      else if (arg == "--srgb")      createInfo.srgb = true;
      else if (arg == "--clean_aux") createInfo.cleanAux = true;
      else if (arg == "-q")
      {
        const std::string q = next();
        createInfo.quality = (q == "fast" || q == "f") ? vkoidn::Quality::eFast :
                             (q == "balanced" || q == "b") ? vkoidn::Quality::eBalanced : vkoidn::Quality::eHigh;
      }
      else if (arg == "-t")          half = next() == "half";
      else if (arg == "--is")        inputScale = std::stof(next());
      else if (arg == "--maxmem")    createInfo.maxMemoryMB = uint32_t(std::stoul(next()));
      else if (arg == "-o")          outputPath = next();
      else if (arg == "-r")          refPath = next();
      else if (arg == "--maxerror")  maxError = std::stod(next());
      else if (arg == "-n")          numRuns = std::stoi(next());
      else if (arg == "--soak")      soakSeconds = std::stod(next());
      else if (arg == "-d")          deviceIndex = std::stoi(next());
      else if (arg == "--images")    useImages = true;
      else if (arg == "--bench")     benchSync = true;
      else if (arg == "--validation") validation = true;
      else { printUsage(); return 1; }
    }
    if (colorPath.empty()) { printUsage(); return 1; }

    // Load the images
    std::vector<Image> inputs = {loadPFM(colorPath)};
    if (!albedoPath.empty()) inputs.push_back(loadPFM(albedoPath));
    if (!normalPath.empty()) inputs.push_back(loadPFM(normalPath));
    const Image alpha = createInfo.alpha ? loadPFM(inputAlphaPath) : Image();
    const int W = inputs[0].width, H = inputs[0].height;
    if (createInfo.alpha && (alpha.width != W || alpha.height != H))
      throw std::runtime_error("alpha size mismatch");
    createInfo.width = uint32_t(W);
    createInfo.height = uint32_t(H);
    createInfo.albedo = !albedoPath.empty();
    createInfo.normal = !normalPath.empty();

    // Vulkan
    app.init(deviceIndex, validation);

    vkoidn::ContextCreateInfo contextInfo;
    contextInfo.instance = app.instance;
    contextInfo.physicalDevice = app.physicalDevice;
    contextInfo.device = app.device;
    contextInfo.getInstanceProcAddr = vkGetInstanceProcAddr;
    contextInfo.getDeviceProcAddr = vkGetDeviceProcAddr;
    contextInfo.enabledExtensions = app.extensions.data();
    contextInfo.enabledExtensionCount = uint32_t(app.extensions.size());

    std::unique_ptr<vkoidn::Context> context;
    vkoidn::Result result = vkoidn::Context::create(contextInfo, context);
    if (result != vkoidn::Result::eSuccess)
      throw std::runtime_error(std::string("context creation failed: ") + vkoidn::getResultString(result));

    printf("Device: %s, cooperative matrices: %s\n", context->getDeviceName(),
           context->isCooperativeMatrixEnabled() ? "yes" : "no");

    if (useImages && !context->areImageViewsSupported())
      throw std::runtime_error("image views are not supported (VK_KHR_push_descriptor)");

    // Images are stored in device local buffers (RGB, or RGBA to denoise the alpha) or storage images (RGBA). The
    // alpha of the output image is initialized to a known value to check that it is preserved.
    const int numChannels = (useImages || createInfo.alpha) ? 4 : 3;
    const float outputAlpha = 0.25f;
    const size_t pixelSize = (half ? 2 : 4) * numChannels;
    const size_t imageByteSize = size_t(W) * H * pixelSize;
    std::vector<Buffer> imageBuffers;
    std::vector<App::ImageResource> images;
    const VkFormat imageFormat = half ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R32G32B32A32_SFLOAT;
    for (size_t i = 0; i < inputs.size() + 1; ++i)
    {
      if (useImages)
        images.push_back(app.createImage(uint32_t(W), uint32_t(H), imageFormat));
      else
        imageBuffers.push_back(app.createBuffer(imageByteSize, false));
    }
    Buffer staging = app.createBuffer(imageByteSize * (inputs.size() + 1), true);

    // Fill the staging buffer with the inputs and the initial output (zero RGB, known alpha)
    for (size_t i = 0; i < inputs.size() + 1; ++i)
    {
      char* dst = static_cast<char*>(staging.mapped) + i * imageByteSize;
      for (size_t pixel = 0; pixel < size_t(W) * H; ++pixel)
      {
        for (int c = 0; c < numChannels; ++c)
        {
          const float value = (c == 3) ? ((createInfo.alpha && i == 0) ? alpha.data[pixel * 3] : outputAlpha) : (i < inputs.size() ? inputs[i].data[pixel * 3 + c] : 0.f);
          const size_t j = pixel * numChannels + c;
          if (half)
            reinterpret_cast<uint16_t*>(dst)[j] = floatToHalf(value);
          else
            reinterpret_cast<float*>(dst)[j] = value;
        }
      }
    }

    // Create the denoiser (records the weight upload) and upload the images
    VkCommandBuffer cmd = app.beginCommands();
    std::unique_ptr<vkoidn::Denoiser> denoiser;
    result = vkoidn::Denoiser::create(*context, cmd, createInfo, denoiser);
    if (result != vkoidn::Result::eSuccess)
      throw std::runtime_error(std::string("denoiser creation failed: ") + vkoidn::getResultString(result));
    for (size_t i = 0; i < inputs.size() + 1; ++i)
    {
      if (useImages)
      {
        App::toGeneralLayout(cmd, images[i].image);
        VkBufferImageCopy region{};
        region.bufferOffset = i * imageByteSize;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {uint32_t(W), uint32_t(H), 1};
        vkCmdCopyBufferToImage(cmd, staging.buffer, images[i].image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
      }
      else if (i < inputs.size())
      {
        VkBufferCopy region{i * imageByteSize, 0, imageByteSize};
        vkCmdCopyBuffer(cmd, staging.buffer, imageBuffers[i].buffer, 1, &region);
      }
    }
    Buffer inputScaleBuffer = app.createBuffer(4, true);
    App::ImageResource inputScaleImage = app.createImage(1, 1, VK_FORMAT_R32_SFLOAT);
    *static_cast<float*>(inputScaleBuffer.mapped) = inputScale;
    {
      App::toGeneralLayout(cmd, inputScaleImage.image);
      VkBufferImageCopy region{};
      region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      region.imageExtent = {1, 1, 1};
      vkCmdCopyBufferToImage(cmd, inputScaleBuffer.buffer, inputScaleImage.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    }
    app.submitAndWait(cmd);

    printf("Weights: %s, tiles: %u, memory: %.1f MB\n", denoiser->getWeightsName(), denoiser->getTileCount(),
           denoiser->getMemoryUsage() / (1024. * 1024.));

    auto makeImage = [&](const Buffer& b)
    {
      vkoidn::BufferImage image;
      image.address = b.address;
      image.format = half ? vkoidn::Format::eHalf : vkoidn::Format::eFloat;
      image.channels = 3;
      if (createInfo.alpha)
      {
        image.channels = (b.address == imageBuffers[0].address || b.address == imageBuffers.back().address) ? 4 : 3;
        image.pixelByteStride = uint32_t(pixelSize);
      }
      return image;
    };

    vkoidn::DenoiseInputs denoiseInputs;
    if (useImages)
    {
      denoiseInputs.colorView.view = images[0].view;
      if (createInfo.albedo) denoiseInputs.albedoView.view = images[1].view;
      if (createInfo.normal) denoiseInputs.normalView.view = images[2].view;
      denoiseInputs.outputView.view = images.back().view;
      denoiseInputs.outputView.format = imageFormat;
    }
    else
    {
      denoiseInputs.color = makeImage(imageBuffers[0]);
      if (createInfo.albedo) denoiseInputs.albedo = makeImage(imageBuffers[1]);
      if (createInfo.normal) denoiseInputs.normal = makeImage(imageBuffers[2]);
      denoiseInputs.output = makeImage(imageBuffers.back());
    }
    denoiseInputs.inputScale = gpuInputScale ? 100.f : inputScale; // ignored in the first case
    if (gpuInputScale && useImages)
      denoiseInputs.inputScaleView.view = inputScaleImage.view;
    else if (gpuInputScale)
      denoiseInputs.inputScaleAddress = inputScaleBuffer.address;

    if (soakSeconds > 0.0)
      soak(app, *denoiser, denoiseInputs, soakSeconds);

    // Denoise
    cmd = app.beginCommands();
    App::barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    result = denoiser->cmdDenoise(cmd, denoiseInputs);
    if (result != vkoidn::Result::eSuccess)
      throw std::runtime_error(std::string("cmdDenoise failed: ") + vkoidn::getResultString(result));
    App::barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    if (useImages)
    {
      VkBufferImageCopy region{};
      region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      region.imageExtent = {uint32_t(W), uint32_t(H), 1};
      vkCmdCopyImageToBuffer(cmd, images.back().image, VK_IMAGE_LAYOUT_GENERAL, staging.buffer, 1, &region);
    }
    else
    {
      VkBufferCopy region{0, 0, imageByteSize};
      vkCmdCopyBuffer(cmd, imageBuffers.back().buffer, staging.buffer, 1, &region);
    }
    App::barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    app.submitAndWait(cmd);

    Image output, denoisedAlpha;
    output.width = denoisedAlpha.width = W;
    output.height = denoisedAlpha.height = H;
    output.data.resize(size_t(W) * H * 3);
    denoisedAlpha.data.resize(createInfo.alpha ? output.data.size() : 0);
    const int outputChannels = createInfo.alpha ? 4 : 3;
    std::vector<float> outputValues(size_t(W) * H * outputChannels);
    auto readValue = [&](size_t j)
    {
      return half ? halfToFloat(static_cast<const uint16_t*>(staging.mapped)[j])
                  : static_cast<const float*>(staging.mapped)[j];
    };
    size_t alphaErrors = 0;
    for (size_t pixel = 0; pixel < size_t(W) * H; ++pixel)
    {
      for (int c = 0; c < 3; ++c)
        output.data[pixel * 3 + c] = readValue(pixel * numChannels + c);
      for (int c = 0; c < outputChannels; ++c)
        outputValues[pixel * outputChannels + c] = readValue(pixel * numChannels + c);
      if (createInfo.alpha)
        std::fill_n(&denoisedAlpha.data[pixel * 3], 3, readValue(pixel * numChannels + 3));
      else if (useImages && readValue(pixel * numChannels + 3) != outputAlpha)
        ++alphaErrors;
    }
    if (useImages && !createInfo.alpha)
      printf("Output alpha preserved: %s\n", alphaErrors == 0 ? "yes" : "NO");

    // Intermediate tensors of the viewport filters (NumPy files)
    if (!dumpPath.empty())
      saveTensors(app, *denoiser, dumpPath, outputValues, W, H, outputChannels);

    // Benchmark: a warm-up batch of numRuns back-to-back denoisings, then a timed batch, recorded
    // into one command buffer and submitted once. Prints the GPU time between timestamps written
    // before and after the batch, and the batched wall-clock time (host time from the submission to
    // the end of the wait), both divided by numRuns.
    if (numRuns > 0)
    {
      VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
      queryInfo.queryCount = 2;
      VkQueryPool queryPool;
      VK_CHECK(vkCreateQueryPool(app.device, &queryInfo, nullptr, &queryPool));

      double batchedSeconds = 0.0;
      for (int batch = 0; batch < 2; ++batch) // warm-up batch, timed batch
      {
        vkResetQueryPool(app.device, queryPool, 0, 2);
        cmd = app.beginCommands();
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 0);
        for (int run = 0; run < numRuns; ++run)
          denoiser->cmdDenoise(cmd, denoiseInputs);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, 1);
        const auto t0 = std::chrono::steady_clock::now();
        app.submitAndWait(cmd);
        batchedSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      }

      uint64_t timestamps[2];
      VK_CHECK(vkGetQueryPoolResults(app.device, queryPool, 0, 2, sizeof(timestamps), timestamps,
                                     sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      const double msec = double(timestamps[1] - timestamps[0]) * app.timestampPeriod * 1e-6 / numRuns;
      printf("GPU time: %.3f msec/image (%d runs)\n", msec, numRuns);
      printf("Batched wall-clock: %.3f msec/image (%d runs)\n", batchedSeconds * 1000.0 / numRuns, numRuns);
      vkDestroyQueryPool(app.device, queryPool, nullptr);
    }

    // Benchmark with the method of oidnBenchmark (same metric as Open Image Denoise's numbers): for
    // each image, the denoiser is recorded into a command buffer (reused, like an application's per
    // frame command buffer), submitted and waited for; the wall-clock time per image includes the
    // host recording, the submission and the synchronization. Two warm-up runs, the second one
    // timed to run the benchmark for at least 0.5 s (and at least 3 runs).
    if (benchSync)
    {
      VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
      allocInfo.commandPool = app.commandPool;
      allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      allocInfo.commandBufferCount = 1;
      VkCommandBuffer benchCmd;
      VK_CHECK(vkAllocateCommandBuffers(app.device, &allocInfo, &benchCmd));
      auto runOnce = [&]()
      {
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(benchCmd, &beginInfo));
        denoiser->cmdDenoise(benchCmd, denoiseInputs);
        VK_CHECK(vkEndCommandBuffer(benchCmd));
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &benchCmd;
        VK_CHECK(vkQueueSubmit(app.queue, 1, &submit, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(app.queue));
      };
      using Clock = std::chrono::steady_clock;
      auto seconds = [](Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); };

      runOnce(); // first warm-up run
      Clock::time_point t0 = Clock::now();
      runOnce(); // second warm-up run, timed
      const int numBenchRuns = std::max(int(0.5 / seconds(t0)), 3);

      t0 = Clock::now();
      for (int run = 0; run < numBenchRuns; ++run)
        runOnce();
      const double msec = seconds(t0) * 1000.0 / numBenchRuns;
      printf("Wall-clock time: %.3f msec/image (%d runs, oidnBenchmark method)\n", msec, numBenchRuns);
      vkFreeCommandBuffers(app.device, app.commandPool, 1, &benchCmd);
    }

    for (auto& b : imageBuffers)
      app.destroyBuffer(b);
    for (auto& image : images)
      app.destroyImage(image);
    app.destroyBuffer(staging);
    app.destroyBuffer(inputScaleBuffer);
    app.destroyImage(inputScaleImage);
    denoiser.reset();
    context.reset();

    if (!outputPath.empty())
    {
      savePFM(outputPath, output);
      if (createInfo.alpha)
        savePFM(alphaPath(outputPath), denoisedAlpha);
    }

    int exitCode = 0;
    if (!refPath.empty())
    {
      const Image ref = loadPFM(refPath);
      if (ref.width != W || ref.height != H)
        throw std::runtime_error("reference size mismatch");
      size_t numOutliers;
      double avgError = compareImages(output, ref, numOutliers);
      if (createInfo.alpha)
      {
        const Image refAlpha = loadPFM(alphaPath(refPath));
        if (refAlpha.width != W || refAlpha.height != H)
          throw std::runtime_error("reference alpha size mismatch");
        size_t numAlphaOutliers;
        avgError = std::max(avgError, compareImages(denoisedAlpha, refAlpha, numAlphaOutliers));
        numOutliers = std::max(numOutliers, numAlphaOutliers);
      }
      // The viewport filters have 8-bit activations. A single code that is rounded differently, e.g. because of
      // another log2 or a fused multiply-add, changes the roundings of the following layers: flipping 1 of the
      // 131,072 codes of the embedding of a 64x64 image in the reference changes its output by 0.33% on average.
      // This is a check of the whole filter; tests/scripts/compare_tensors.py is the exact check of its layers.
      const bool rt = createInfo.filter == vkoidn::Filter::eRT;
      const size_t maxOutliers = rt ? 0 : output.data.size() / 5000;
      if (maxError < 0)
        maxError = rt ? 0.003 : 0.005;
      const bool ok = avgError <= maxError && numOutliers <= maxOutliers;
      printf("Compare: avgerror=%g, outliers=%zu -> %s\n", avgError, numOutliers, ok ? "OK" : "FAILED");
      exitCode = (ok && alphaErrors == 0) ? 0 : 1;
    }

    app.destroy();
    if (validation)
    {
      printf("Validation errors: %d -> %s\n", g_validationErrors, g_validationErrors == 0 ? "OK" : "FAILED");
      if (g_validationErrors != 0)
        exitCode = 1;
    }
    return exitCode;
  }
  catch (const std::exception& e)
  {
    fprintf(stderr, "Error: %s\n", e.what());
    app.destroy();
    return 1;
  }
}
