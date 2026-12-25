// Copyright 2026 NVIDIA Corporation
// SPDX-License-Identifier: Apache-2.0

// vk_oidn: lightweight Vulkan denoiser based on Intel(R) Open Image Denoise
//
// Usage (similar to DLSS / NGX):
//   1. Before creating the VkDevice, enable the extensions and features returned by
//      getRequiredDeviceExtensions() and enableRequiredFeatures().
//   2. Create a Context from the application's Vulkan device (creates the compute pipelines).
//   3. Create a Denoiser for a resolution and set of inputs. This records the upload of the
//      network weights into a command buffer provided by the application.
//   4. Every frame, call Denoiser::cmdDenoise() to record the denoising dispatches into the
//      application's command buffer. The library never submits work or waits on the host.
//
// Synchronization contract for cmdDenoise():
//   - Before: the inputs must have been written and made visible to compute shader reads
//     (e.g. barrier to VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT / VK_ACCESS_2_SHADER_READ_BIT).
//   - After: the output is written by compute shader writes; the application must add a barrier
//     from VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT / VK_ACCESS_2_SHADER_WRITE_BIT before using it.
//   - Internal resources are synchronized by the library, on one queue: the command buffers of a denoiser that
//     are submitted to different queues must be ordered with semaphores.
//   - The denoiser must not be used by two command buffers executing concurrently.
//
// State of the command buffer: cmdDenoise() must be recorded outside of a render pass, into a command buffer of
// a queue with compute support. It replaces the compute pipeline, the push constants and, with image views, the
// compute descriptor set 0; the application must bind its own again before its next compute dispatch.
//
// Lifetime and threads:
//   - The Context must outlive its Denoisers, and the VkDevice the Context.
//   - A Denoiser must be destroyed only after the GPU has finished all command buffers that use it, including
//     the one passed to Denoiser::create().
//   - Different denoisers of a context can be created and recorded in different threads, but the functions of
//     one denoiser must not be called at the same time.

#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

// Version of vk_oidn (must match the project version in CMakeLists.txt)
#define VK_OIDN_VERSION_MAJOR 0
#define VK_OIDN_VERSION_MINOR 3
#define VK_OIDN_VERSION_PATCH 0

// Defined when Filter::eViewportSpatial and Filter::eViewportTemporal are available (preview of Open Image
// Denoise 3.0), so that an application can also be built with the releases that do not have them
#define VK_OIDN_HAS_VIEWPORT_FILTER 1
#define VK_OIDN_HAS_TEMPORAL_FILTER 1

namespace vkoidn {

  enum class Result
  {
    eSuccess,
    eErrorUnsupportedDevice, // a required extension/feature is missing
    eErrorInvalidArgument,
    eErrorOutOfMemory,
    eErrorVulkan,            // a Vulkan call failed
  };

  const char* getResultString(Result result);

  // -----------------------------------------------------------------------------------------------
  // Device requirements
  // -----------------------------------------------------------------------------------------------

  // Appends the device extensions to enable (required ones, plus optional ones supported by the
  // physical device, e.g. VK_KHR_cooperative_matrix)
  void getRequiredDeviceExtensions(VkInstance instance, VkPhysicalDevice physicalDevice,
                                   PFN_vkGetInstanceProcAddr getInstanceProcAddr,
                                   std::vector<const char*>& extensions);

  // Sets the device features required by the library in the application's feature structures
  // (only sets features to VK_TRUE, never clears them). coopMatFeatures may be null if
  // VK_KHR_cooperative_matrix is not enabled.
  // It does not check whether the device supports them, which is the case for the drivers of all recent
  // desktop GPUs: to support other devices, compare them with vkGetPhysicalDeviceFeatures2(). If shaderInt8
  // (only needed by the viewport filters) or shaderStorageImageReadWithoutFormat/WriteWithoutFormat (only
  // needed for image views) are not supported, they can be reset to VK_FALSE when they are not needed.
  void enableRequiredFeatures(VkPhysicalDeviceFeatures2& features,
                              VkPhysicalDeviceVulkan11Features& features11,
                              VkPhysicalDeviceVulkan12Features& features12,
                              VkPhysicalDeviceVulkan13Features& features13,
                              VkPhysicalDeviceCooperativeMatrixFeaturesKHR* coopMatFeatures);

  // -----------------------------------------------------------------------------------------------
  // Context
  // -----------------------------------------------------------------------------------------------

  struct ContextCreateInfo
  {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr getInstanceProcAddr = nullptr;
    PFN_vkGetDeviceProcAddr getDeviceProcAddr = nullptr;

    // Names of all extensions enabled on the device (determines the optional features used)
    const char* const* enabledExtensions = nullptr;
    uint32_t enabledExtensionCount = 0;

    VkPipelineCache pipelineCache = VK_NULL_HANDLE;      // optional
    const VkAllocationCallbacks* allocator = nullptr;    // optional
  };

  class Context
  {
  public:
    // Creates the context and its compute pipelines
    static Result create(const ContextCreateInfo& createInfo, std::unique_ptr<Context>& context);

    virtual ~Context() = default;

    // Whether tensor cores are used (VK_KHR_cooperative_matrix)
    virtual bool isCooperativeMatrixEnabled() const = 0;

    // Name of the physical device
    virtual const char* getDeviceName() const = 0;

    // Whether image views can be used as inputs/outputs (VK_KHR_push_descriptor enabled)
    virtual bool areImageViewsSupported() const = 0;
  };

  // -----------------------------------------------------------------------------------------------
  // Denoiser
  // -----------------------------------------------------------------------------------------------

  enum class Filter
  {
    // Filter of Open Image Denoise 2.x
    eRT,

    // PREVIEW: spatial viewport filter of Open Image Denoise 3.0 (RTViewportSpatialDenoise), based on
    // the models of its alpha version, which are work in progress. It predicts the weights of small
    // filters that are applied to the noisy color.
    //   - albedo and normal are required
    //   - the color is linear, HDR or LDR
    //   - hdr, srgb, quality and maxMemoryMB are ignored: there is one model, and the image is not split into
    //     tiles. cleanAux is not supported yet, like in the alpha version.
    //   - DenoiseInputs::inputScale is the exposure of the color. It affects only the quality, not the range of
    //     the output.
    //   - the output must have as many channels as the color
    //   - the output has the precision of 16-bit floats, also in 32-bit float images
    eViewportSpatial,

    // PREVIEW: temporal viewport filter of Open Image Denoise 3.0 (RTViewportTemporalDenoiseUpscale). It
    // denoises the frames of a real-time renderer, reusing its previous outputs, and optionally upscales them
    // up to 3x per axis: DenoiserCreateInfo::width and height are the size of the output, and inputWidth and
    // inputHeight the size of all inputs. The network runs at the size of the output, so smaller inputs make
    // the rendering faster, but not the denoising.
    //   - all inputs are required: color, albedo (diffuse), specularAlbedo, normal, roughness, depth, motion
    //   - every frame should be rendered with a different sub-pixel jitter
    //   - the denoiser stores the history: use one per view, record its frames in order and submit each of
    //     them exactly once, and set DenoiseInputs::resetHistory when the view changes suddenly
    //   - otherwise like eViewportSpatial
    eViewportTemporal,
  };

  enum class Quality
  {
    eFast,     // smallest network, FP16 accumulation
    eBalanced, // base network, FP16 accumulation
    eHigh,     // largest available network, FP32 accumulation
  };

  struct DenoiserCreateInfo
  {
    uint32_t width = 0;
    uint32_t height = 0;

    bool hdr = true;       // color is HDR (otherwise LDR in [0..1])
    bool srgb = false;     // LDR color is sRGB encoded
    bool albedo = false;   // albedo auxiliary input
    bool normal = false;   // normal auxiliary input (requires albedo)
    bool cleanAux = false; // auxiliary inputs are noise-free
    Quality quality = Quality::eHigh;

    // Maximum memory for intermediate data in MB; larger images are processed in tiles.
    // 0 = default (tiles of at most 2160x2160 pixels, like Open Image Denoise).
    uint32_t maxMemoryMB = 0;

    // Optional packed weights (.vkoidnw, see tools/pack_weights.py) overriding the embedded ones.
    // The memory must remain valid until Denoiser::create() returns.
    const void* weights = nullptr;
    size_t weightsByteSize = 0;

    // New members are added at the end, so that existing initializers remain valid

    Filter filter = Filter::eRT;

    // Size of the inputs; 0 = the size of the output. Only Filter::eViewportTemporal supports another size, down
    // to a third of the output (rounded down).
    uint32_t inputWidth = 0;
    uint32_t inputHeight = 0;

    // Viewport filters: denoise the alpha of the color too (the color and the output must have 4 channels)
    bool alpha = false;
  };

  enum class Format
  {
    eFloat, // 32-bit float channels
    eHalf,  // 16-bit float channels
  };

  // Image stored in a buffer, specified by its device address
  // (the buffer must have VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
  struct BufferImage
  {
    VkDeviceAddress address = 0;
    Format format = Format::eFloat;
    uint32_t channels = 3;        // 1-3 channels are used (e.g. RGBA: channels = 3, pixel stride 16), or 4 with
                                  // DenoiserCreateInfo::alpha
    uint32_t pixelByteStride = 0; // 0 = tightly packed
    uint32_t rowByteStride = 0;   // 0 = tightly packed
  };

  // Image specified by a storage image view in VK_IMAGE_LAYOUT_GENERAL (e.g. R32G32B32A32_SFLOAT or
  // R16G16B16A16_SFLOAT; the RGB channels are used and the alpha of the output is preserved, unless
  // DenoiserCreateInfo::alpha is set). The image must have VK_IMAGE_USAGE_STORAGE_BIT, so its format must
  // support storage images: depth formats usually do not, thus a depth buffer must be copied to an image with
  // e.g. R32_SFLOAT. Inputs must be at least as large as the input size of the denoiser, and the output as its
  // output size. To preserve the alpha, the output is also read: make its previous contents visible, too.
  // Requires VK_KHR_push_descriptor.
  struct ImageViewImage
  {
    VkImageView view = VK_NULL_HANDLE;

    // Format of the image (optional). For 16-bit float output images, the values are rounded to
    // the nearest FP16 value before storing them; otherwise the rounding of the storage image
    // conversion is implementation-defined (slightly less accurate on some devices).
    VkFormat format = VK_FORMAT_UNDEFINED;
  };

  struct DenoiseInputs
  {
    // Either buffer images or image views must be used for all images
    BufferImage color, albedo, normal, output;
    ImageViewImage colorView, albedoView, normalView, outputView;

    // Input scale for HDR images (exposure); NaN = automatic exposure computed on the GPU
    float inputScale = std::numeric_limits<float>::quiet_NaN();

    // Input scale computed by the application on the GPU, which replaces inputScale if set: the device address of
    // a 32-bit float, or the first texel of an image view (only with image views, and with Filter::eRT only for
    // HDR images). The value must be positive and finite, and is read when the commands are executed, with the
    // same synchronization as the images.
    VkDeviceAddress inputScaleAddress = 0;
    ImageViewImage inputScaleView;

    // The following inputs are used only by Filter::eViewportTemporal

    // Auxiliary images:
    //   - specularAlbedo: in [0, 1]
    //   - roughness: roughness of the surface in [0, 1], first channel. Open Image Denoise does not specify whether
    //     this is the perceptual roughness of the material or its square (alpha).
    //     If there is no roughness view, the roughness is the alpha of normalView.
    //   - depth: linear depth (distance to the camera plane, > 0, infinite or 0 for the sky) or hardware depth,
    //     first channel
    //   - motion: position in the previous frame minus the position in this frame, in pixels of the input with y
    //     down and without the jitter, and (third channel) linear depth in the previous frame minus the linear
    //     depth in this frame. 3 channels.
    BufferImage specularAlbedo, roughness, depth, motion;
    ImageViewImage specularAlbedoView, roughnessView, depthView, motionView;

    // Jitter of the frame in pixels of the input, in [-0.5, 0.5] (other values are clamped): the shift of the
    // image, i.e. the center of a pixel minus the position of its sample, like InJitterOffsetX/Y of DLSS
    float jitterOffset[2] = {0.f, 0.f};

    // Scale applied to the first two channels of the motion
    float motionScale[2] = {1.f, 1.f};

    // The depth is hardware depth in [0, 1]: 0 at the near plane, or 1 if invertedDepth (reverse-Z), which is only
    // allowed with hardwareDepth
    bool hardwareDepth = false;
    bool invertedDepth = false;
    float cameraNear = 0.f; // must be set for hardware depth: distances of the clip planes, 0 < near < far
    float cameraFar = std::numeric_limits<float>::infinity();

    // Discard the history: this is the first frame of a new sequence (e.g. after a camera cut)
    bool resetHistory = false;
  };

  class Denoiser
  {
  public:
    // Creates the denoiser and records the upload of the network weights into cmd, which must be
    // executed before the first cmdDenoise() call
    static Result create(Context& context, VkCommandBuffer cmd, const DenoiserCreateInfo& createInfo,
                         std::unique_ptr<Denoiser>& denoiser);

    virtual ~Denoiser() = default;

    // Records the denoising dispatches into the command buffer (with Filter::eViewportTemporal, those of
    // the next frame)
    virtual Result cmdDenoise(VkCommandBuffer cmd, const DenoiseInputs& inputs) = 0;

    // Device memory used by the denoiser in bytes (weights + intermediate data + history), without the staging
    // buffer of the weights in host memory
    virtual uint64_t getMemoryUsage() const = 0;

    // Number of tiles the image is split into (1 if the whole image is processed at once)
    virtual uint32_t getTileCount() const = 0;

    // Name of the selected network weights (e.g. "rt_hdr_alb_nrm")
    virtual const char* getWeightsName() const = 0;
  };

} // namespace vkoidn
