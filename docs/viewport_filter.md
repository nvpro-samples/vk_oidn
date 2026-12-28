# Viewport filters of Open Image Denoise 3.0 (preview)

Ports of the two new filters of [Intel® Open Image Denoise](https://github.com/RenderKit/oidn) (OIDN) 3.0 for
interactive rendering:

| vk_oidn                      | OIDN                               | Purpose |
| ---------------------------- | ---------------------------------- | ------- |
| `Filter::eViewportSpatial`   | `RTViewportSpatialDenoise`         | denoises a single image |
| `Filter::eViewportTemporal`  | `RTViewportTemporalDenoiseUpscale` | denoises the frames of a real-time renderer, reusing the previous ones, and upscales them up to 3x per axis |

**Status: preview.** They are based on OIDN **3.0.0-alpha** (branch `oidn3`, commit `b5a6e46`, December 2026). The
models are work in progress, and both they and this API may change until OIDN 3.0 is released. The final frame
filters of OIDN 3.0 do not exist yet: use the default `Filter::eRT` for final frames. This is an independent port,
which is not affiliated with or endorsed by Intel.

## Spatial filter

Same as the RT filter, with both auxiliary images:

```cpp
vkoidn::DenoiserCreateInfo info;
info.filter = vkoidn::Filter::eViewportSpatial;
info.width  = width;
info.height = height;
info.albedo = true;  // required
info.normal = true;  // required
vkoidn::Denoiser::create(*context, cmd, info, denoiser);
```

- The color is linear, HDR or LDR. `hdr`, `srgb`, `quality` and `maxMemoryMB` are ignored; `cleanAux` is an error,
  because the alpha version of OIDN has no models for it.
- `DenoiseInputs::inputScale` is the exposure of the color for the network (NaN = automatic). It can also be computed on
  the GPU: `inputScaleAddress` (a float in a buffer) or `inputScaleView` (a 1x1 image).
- `DenoiserCreateInfo::alpha` denoises the alpha channel of the color too. Otherwise, that of an output image is
  preserved.
- The output has the precision of 16-bit floats, also in 32-bit float images (like OIDN).
- The image is not split into tiles, so the memory grows with its size.

The exposure, the alpha and the precision are the same for the temporal filter.

`vk_oidn_denoise_test --viewport --hdr color.pfm --alb albedo.pfm --nrm normal.pfm -o out.pfm` runs it from the
command line.

## Temporal filter

```cpp
vkoidn::DenoiserCreateInfo info;
info.filter      = vkoidn::Filter::eViewportTemporal;
info.width       = displayWidth;   // output
info.height      = displayHeight;
info.inputWidth  = renderWidth;    // all inputs: 1x to 3x smaller per axis
info.inputHeight = renderHeight;
vkoidn::Denoiser::create(*context, cmd, info, denoiser);

// Every frame
vkoidn::DenoiseInputs inputs;
inputs.colorView          = {colorView};
inputs.albedoView         = {diffuseAlbedoView};
inputs.specularAlbedoView = {specularAlbedoView};
inputs.normalView         = {normalRoughnessView};  // roughness in the alpha, or in roughnessView
inputs.depthView          = {depthView};
inputs.motionView         = {motionView};
inputs.outputView         = {outputView};
inputs.jitterOffset[0]    = pixelCenterX - samplePositionX;
inputs.jitterOffset[1]    = pixelCenterY - samplePositionY;
inputs.resetHistory       = cameraCut;
denoiser->cmdDenoise(cmd, inputs);
```

All inputs are required, with the size of the input image:

| Input            | Contents |
| ---------------- | -------- |
| `color`          | linear radiance, HDR or LDR |
| `albedo`         | diffuse albedo in [0, 1] |
| `specularAlbedo` | specular albedo in [0, 1] |
| `normal`         | shading normal, in world or view space |
| `roughness`      | in [0, 1]; without a roughness view, the alpha of the normal view. OIDN does not specify whether it is the perceptual roughness of the material or its square |
| `depth`          | linear depth (distance to the camera plane), infinite or 0 for the sky; or hardware depth with `hardwareDepth`, `invertedDepth`, `cameraNear` and `cameraFar` |
| `motion`         | xy: position in the previous frame minus position in this frame, in input pixels with y down and without the jitter; z: linear depth in the previous frame minus linear depth in this frame |

For an application that already uses DLSS Ray Reconstruction, the inputs are nearly the same. Check these points:

- **Motion needs a third channel**, the change of the linear depth. Without it, surfaces that move towards the
  camera or away from it lose their history.
- **`jitterOffset` is the shift of the image**, not of the sample: the opposite of the offset added to the
  position of the camera ray in the pixel. This is the value that DLSS receives as `InJitterOffsetX/Y`.
- **Hardware depth in 16-bit floats is not precise enough** far from the camera; linear depth is.
- **A depth buffer must be copied** to an image with e.g. `R32_SFLOAT`, because depth formats usually do not support
  storage images.

Every frame needs a different jitter in [-0.5, 0.5] pixels of the input (e.g. a Halton sequence). The denoiser owns the
history: use one per view, and submit its frames in order, each exactly once.

`vk_oidn_sequence_test <dir> --size <width> <height> -o <dir>` runs it from the command line on the images of a
directory; [`gen_sequence.py`](../tests/scripts/gen_sequence.py) generates an example.

## How it works

The network does not output the denoised color. For every pixel, it predicts the weights of small filters, which
are applied to the noisy color itself (KPU-Net, a kernel-predicting U-Net):

1. **Embedding**: color (after exposure and a perceptual transfer function), albedo and normal go through
   two 1x1 convolutions in FP16. The 32 channels of 2x2 pixels become 128 channels at half resolution, as
   8-bit codes.
2. **U-Net**: 10 blocks at 1/2 to 1/32 of the resolution, with **8-bit** weights and activations. Most blocks
   are a 3x3 convolution, a 1x1 expansion to twice the channels, and a 1x1 projection with a residual. Skip
   connections are added, not concatenated.
3. **Features**: 5 blocks predict 30 values per pixel, at full resolution to 1/16: the weights of a 5x5
   filter, of a 2x2 upsampling filter, and a blending factor.
4. **Filtering**: a pyramid of 5 levels of the noisy color is filtered from the coarsest to the finest level.
   Each level is blended with the upsampled result of the coarser one.

The temporal filter uses the same network at the resolution of the output, with these differences:

- **Disocclusion**: each pixel follows its motion vector to the previous depth, to find where the history does not
  show the same surface.
- **Embedding**: 26 channels per output pixel: the inputs, the position in the input pixel, the previous output, and
  4 hidden channels that the network passes to its next frame. vk_oidn assembles them in shared memory inside the
  embedding kernel, so they are never stored.
- **Filtering**: the finest level is resampled from the noisy color with a 3x3 filter per output pixel, and blended
  with the previous output. The other levels are filtered with 3x3 instead of 5x5 weights.

The convolutions multiply unsigned activations by signed weights with `VK_KHR_cooperative_matrix` (u8 x s8 -> s32,
16x16x32). As in the RT filter, the weights are staged in shared memory, which is much faster than loading
them as matrices from video memory. The expansion of a block is never stored: 32 channels at a time, it is
multiplied by the next weights and accumulated in registers. The activations are stored in blocks of 32 channels, the
number that a matrix multiplication needs at a time, so that the loads of neighboring pixels are contiguous. Devices
without these matrices use a fallback that gives the same results, but is slow.

On NVIDIA GPUs, the larger layers use faster **block kernels** with the same results. A workgroup computes a whole block for
a tile of pixels. The matrix elements that one invocation holds are vendor-specific: a small kernel measures the
arrangement on the device, in the command buffer that creates the denoiser. If it is the expected one, the weights are
packed so that the elements an invocation holds after one multiplication are already those it needs for the next one, and
values move between layers without a trip through memory. Before that is confirmed, and with any other arrangement,
the kernels above are used.

Kernels: [`shaders/kpunet.slang`](../shaders/kpunet.slang), [`shaders/kpblock.slang`](../shaders/kpblock.slang) and
[`shaders/kptemporal.slang`](../shaders/kptemporal.slang). Host code:
[`src/viewport_denoiser.cpp`](../src/viewport_denoiser.cpp).

## Validation

OIDN 3.0.0-alpha runs only on Intel GPUs with XMX, so its output has **not been compared** with vk_oidn's directly.
Instead, the validation has two steps:

1. **A reference implementation**, [`kpunet_reference.py`](../tests/scripts/kpunet_reference.py): NumPy, written
   from OIDN's SYCL kernels, reading the original weights. It was checked against Intel's own PyTorch model (the
   training code of OIDN 3.0, which is not part of this repository), into which the weights were converted. For the
   spatial filter, with the same precision in the requantization, all activations of all layers are identical. The
   outputs of the temporal filter agree to 59-62 dB, with each implementation using its own history.
2. **vk_oidn against the reference, layer by layer**
   ([`run_viewport_validation.sh`](../tests/scripts/run_viewport_validation.sh)): each layer of each image or frame is
   compared with the reference computed from the same inputs, in 41 configurations: 17x9 to 511x257 pixels, upscaling
   from 1x to 3x with different ratios per axis, buffers and images, 32-bit and 16-bit floats, all kinds of depth,
   exposures set on the host or on the GPU, history resets, alpha, NaN and infinite values, and the kernels for devices
   without cooperative matrices or float controls.

   - All layers with 8-bit integers are **identical** to the reference.
   - The embedding is computed with floats: at most 35 of a million codes differ, by 1. (Without float controls, some
     drivers round 16-bit floats differently, and 0.6% of the codes differ by 1.)
   - The colors and the other 16-bit floats differ by 0.1% at most, which is one rounding step.

All 41 configurations (more than 6300 comparisons of layers) pass on three implementations, without errors of the
validation layer: NVIDIA (RTX PRO 4500 Blackwell), AMD (integrated Radeon graphics, with the fallback kernels) and
lavapipe, the software driver of Mesa (on Linux). The CI runs them on lavapipe.

The few codes of the embedding that differ change the roundings of the following layers, so the outputs of two correct
implementations are not identical. In the reference itself, changing 1 of the 131,072 codes of a 64x64 image by 1
changes the output by 0.33% on average. The outputs of vk_oidn differ from those of the complete reference by up to the
same amount, and by nothing but the rounding of 16-bit floats if the reference starts from the embedding of the GPU.

```
tests/scripts/run_viewport_validation.sh path/to/oidn-weights
```

**Long runs:** drivers can optimize shaders in the background and replace those in use after a few seconds, which short tests
do not see. [`run_soak.sh`](../tests/scripts/run_soak.sh) runs the three filters for a minute in 10 configurations, and then
compares their outputs with those of a new process: they are identical (NVIDIA RTX PRO 4500 Blackwell).

## Performance

GPU time per image in milliseconds: median [min-max] of 5 runs. The RT and spatial filters use albedo and normal:

| Resolution | RT filter, high quality | RT filter, fast quality | Spatial filter      |
| ---------- | ----------------------- | ----------------------- | ------------------- |
| 1280x720   | 2.41 [2.40-2.45]        | 1.29 [1.29-1.31]        | 1.54 [1.53-1.54]    |
| 1920x1080  | 5.50 [5.49-5.62]        | 3.12 [3.12-3.12]        | 3.31 [3.30-3.35]    |
| 3840x2160  | 23.62 [23.59-23.98]     | 13.09 [13.09-13.36]     | 12.46 [12.45-12.62] |

Temporal filter:

| Output    | Input     | GPU time (ms)       | Memory (MB) |
| --------- | --------- | ------------------- | ----------- |
| 1280x720  | 1280x720  | 1.71 [1.71-1.75]    | 108.2       |
| 1280x720  | 640x360   | 1.50 [1.49-1.54]    | 102.9       |
| 1920x1080 | 1920x1080 | 3.57 [3.56-3.58]    | 236.8       |
| 1920x1080 | 1280x720  | 3.28 [3.28-3.31]    | 228.0       |
| 1920x1080 | 960x540   | 3.16 [3.16-3.22]    | 224.9       |
| 3840x2160 | 3840x2160 | 14.12 [14.12-14.16] | 938.0       |
| 3840x2160 | 1920x1080 | 12.48 [12.48-12.49] | 890.5       |

Memory allocated by the denoiser in MB:

| Resolution | RT filter, high quality | RT filter, fast quality | Spatial filter |
| ---------- | ----------------------- | ----------------------- | -------------- |
| 1280x720   | 171.9                   | 113.7                   | 84.4           |
| 1920x1080  | 385.6                   | 256.2                   | 183.8          |
| 3840x2160  | 800.6 (tiled)           | 532.8 (tiled)           | 725.9          |

On this GPU, the spatial filter takes 36 to 47% less time than the RT filter in high quality, and about as long as in fast
quality: 19% more at 1280x720, 5% less at 3840x2160. The network of the temporal filter runs at the resolution of the
output, so its time depends on the output much more than on the input: upscaling saves time mostly in the renderer.

With the kernels of version 0.3.0, the spatial and temporal filters took 1.3 to 1.5 times as long, measured in the same way
(the times of the RT filter are the same in both measurements).

Machine: NVIDIA RTX PRO 4500 Blackwell, driver 621.14, power limit 200 W (default). Each run is a batch of 50 images
after a warm-up batch of 50, measured with Vulkan timestamps, with 32-bit float images in video memory. The filters
were run in turn, each time after waiting for an idle GPU, and a first round was not counted, because the driver may
still compile shaders in it. The driver is newer than the one of
[`validation_and_performance.md`](validation_and_performance.md), so compare the numbers within these tables only.

Script: [`bench_viewport.py`](benchmarks/bench_viewport.py), raw output:
[`bench_viewport_raw.log`](benchmarks/results/bench_viewport_raw.log).

## Quality

PSNR in dB against a converged path-traced image (8192 samples per pixel), after tone mapping at a fixed exposure;
higher is better:

| Scene     | Noisy | RT filter, high quality | Spatial filter | Temporal filter, same size | Temporal filter, from 2/3 per axis |
| --------- | ----- | ----------------------- | -------------- | -------------------------- | ---------------------------------- |
| Classroom | 7.6   | 30.8                    | 30.8           | 30.9                       | 29.6                               |
| Kitchen   | 9.9   | 31.4                    | 31.3           | 34.8                       | 33.9                               |
| Staircase | 16.9  | 35.1                    | 34.6           | 37.4                       | 36.5                               |
| BMW M6    | 15.9  | 36.1                    | 36.4           | 38.6                       | 37.4                               |

The camera orbits by 0.25 degrees per frame, for 48 frames with 1 sample per pixel, 1920 pixels wide, and the last
frame is compared. The temporal filter has the history of the previous frames; the RT and spatial filters only use the
last one. Rendered with a development version of [vk_gltf_renderer](https://github.com/nvpro-samples/vk_gltf_renderer),
with the `extended` scenes of [glTF Research Scenes](https://github.com/ErfanMo77/gltf-research-scenes).

The spatial filter is close to the RT filter in high quality. The temporal filter is better than the RT filter by 2.2 to
3.4 dB at the same size in three of the four scenes, and still better there when it upscales from 2.25 times fewer
pixels. In the classroom it is on par at the same size, and worse when it upscales. These are four scenes and one kind of
motion: test the filters with your own content.

## Limitations

- The output has not been compared with OIDN's own on an Intel GPU (see [Validation](#validation)).
- As in OIDN 3.0.0-alpha, all auxiliary images are required, there are no models for noise-free ones (`cleanAux`), and
  no motion vectors for reflections. Its final frame and lightmap filters are not released yet.
- The temporal filter has no history in the first frame and after a reset: that frame is less clean than one of the
  spatial filter.
- The temporal filter is made for motion. When a still image accumulates samples, the filters without history get
  closer to the converged image.
- On GPUs without cooperative matrices, use small images. An integrated AMD Radeon GPU needs about 0.5 s for the spatial
  filter at 320x180 (RT filter: 0.1 s). At 1920x1080, one image takes longer than the 2 seconds that Windows allows by
  default for a GPU job, and Windows can then reset the GPU, which also affects other applications.
- With driver 621.14, some frames take much longer for up to 2 seconds, once, about 4 seconds after an application
  starts to denoise continuously: the driver seems to recompile shaders with cooperative matrices in the background. The
  RT filter is affected too. The speed is the same before and after.
- With the same driver, a variant of the 3x3 convolution with workgroups of 384 invocations made the driver lose the
  device after this recompilation. vk_oidn does not use such workgroups. If the device is lost after some seconds on
  another GPU or driver, please report it with the output of `run_soak.sh`.
