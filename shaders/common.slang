// Copyright 2026 NVIDIA Corporation
// Portions Copyright 2018 Intel Corporation (Open Image Denoise), modified by NVIDIA
// SPDX-License-Identifier: Apache-2.0

// Helpers shared by the vk_oidn kernels: built-ins, access to the application's images, transfer
// functions

static const float FLT_MAX = 3.402823466e+38;

// -------------------------------------------------------------------------------------------------
// Built-ins and helpers
// -------------------------------------------------------------------------------------------------

uint getSubgroupID()
{
  return spirv_asm { result:$$uint = OpLoad builtin(SubgroupId:uint); };
}

uint3 getNumWorkGroups()
{
  return spirv_asm { result:$$uint3 = OpLoad builtin(NumWorkgroups:uint3); };
}

// Barrier for shared memory accesses within a subgroup
void subgroupSharedBarrier()
{
  GroupMemoryBarrierWithWaveSync();
}

uint packHalf2(float2 v)  { return reinterpret<uint>(half2(v)); }

// Rounds positive values to FP16. Some drivers optimize float(half(x)) to x: the mask, which only clears the signs,
// prevents that.
float2 roundHalf2(float2 v) { return unpackHalf2(packHalf2(v) & 0x7fff7fffu); }
float2 unpackHalf2(uint v) { return float2(reinterpret<half2>(v)); }

uint4 max8(uint4 a, uint4 b)
{
  uint4 r;
  [unroll]
  for (int i = 0; i < 4; ++i)
    r[i] = reinterpret<uint>(max(reinterpret<half2>(a[i]), reinterpret<half2>(b[i])));
  return r;
}

float3 nanToZero(float3 v)
{
  return float3(isnan(v.x) ? 0. : v.x, isnan(v.y) ? 0. : v.y, isnan(v.z) ? 0. : v.z);
}

float luminance(float3 c)
{
  return 0.212671 * c.x + 0.715160 * c.y + 0.072169 * c.z;
}

float16_t toHalf(float x)
{
  return float16_t(clamp(x, -65504., 65504.)); // avoid infinities
}

// -------------------------------------------------------------------------------------------------
// Image access
// -------------------------------------------------------------------------------------------------

// Packed image format (must match the host code)
//   bits  0-23: pixel byte stride
//   bits 24-26: number of channels (1-3, or 4 with an alpha channel)
//   bit     28: half precision
uint imageWByteStride(uint fmt) { return fmt & 0xFFFFFFu; }
uint imageC(uint fmt)           { return (fmt >> 24) & 0x7u; }
bool imageIsHalf(uint fmt)      { return (fmt & (1u << 28)) != 0u; }

uint64_t imagePixelAddress(uint64_t ptr, uint hByteStride, uint fmt, int h, int w)
{
  return ptr + uint64_t(h) * uint64_t(hByteStride) + uint64_t(w) * uint64_t(imageWByteStride(fmt));
}

// Loads a 16-bit float. 16-bit loads from addresses which are not 4-byte aligned are not handled correctly
// by some drivers. Only the 4-byte aligned word with the value is read.
float loadHalf(uint64_t addr)
{
  return ((addr & 2ull) == 0ull) ? float(*(half*)addr) : unpackHalf2(*(uint*)(addr & ~3ull)).y;
}

float3 imageLoad3(uint64_t ptr, uint hByteStride, uint fmt, int h, int w)
{
  const uint64_t addr = imagePixelAddress(ptr, hByteStride, fmt, h, w);
  const uint C = imageC(fmt);
  float3 c;
  if (imageIsHalf(fmt))
  {
    // Use aligned 32-bit loads where possible (see loadHalf). Nothing is read past the end of the pixel.
    if ((addr & 2ull) == 0ull)
    {
      c = (C >= 2u) ? float3(unpackHalf2(*(uint*)addr), 0.) : float3(loadHalf(addr), 0., 0.);
      if (C >= 3u)
        c.z = loadHalf(addr + 4ull);
    }
    else
    {
      c = float3(loadHalf(addr), 0., 0.);
      if (C >= 3u)
        c.yz = unpackHalf2(*(uint*)(addr + 2ull));
      else if (C == 2u)
        c.y = loadHalf(addr + 2ull);
    }
  }
  else
  {
    float* p = (float*)addr;
    c = float3(p[0], C >= 2u ? p[1] : 0., C >= 3u ? p[2] : 0.);
  }

  if (C >= 3u)
    return c;
  else if (C == 2u)
    return c.xyy;
  else
    return c.xxx;
}

void imageStore3(uint64_t ptr, uint hByteStride, uint fmt, int h, int w, float3 v)
{
  const uint64_t addr = imagePixelAddress(ptr, hByteStride, fmt, h, w);
  const uint C = imageC(fmt);
  if (imageIsHalf(fmt))
  {
    half* p = (half*)addr;
    p[0] = half(v.x);
    if (C >= 2u) p[1] = half(v.y);
    if (C >= 3u) p[2] = half(v.z);
  }
  else
  {
    float* p = (float*)addr;
    p[0] = v.x;
    if (C >= 2u) p[1] = v.y;
    if (C >= 3u) p[2] = v.z;
  }
}

// Loads the 4th channel of an image that has one
float imageLoadAlpha(uint64_t ptr, uint hByteStride, uint fmt, int h, int w)
{
  const uint64_t addr = imagePixelAddress(ptr, hByteStride, fmt, h, w);
  return imageIsHalf(fmt) ? loadHalf(addr + 6ull) : *(float*)(addr + 12ull);
}

void imageStoreAlpha(uint64_t ptr, uint hByteStride, uint fmt, int h, int w, float v)
{
  const uint64_t addr = imagePixelAddress(ptr, hByteStride, fmt, h, w);
  if (imageIsHalf(fmt))
    *(half*)(addr + 6ull) = half(v);
  else
    *(float*)(addr + 12ull) = v;
}

// -------------------------------------------------------------------------------------------------
// Image I/O: buffers or storage images (IMAGE_IO)
// -------------------------------------------------------------------------------------------------

#if defined(IMAGE_IO)
[[vk::binding(0, 0)]] RWTexture2D<float4> colorImage;
[[vk::binding(1, 0)]] RWTexture2D<float4> albedoImage;
[[vk::binding(2, 0)]] RWTexture2D<float4> normalImage;
[[vk::binding(3, 0)]] RWTexture2D<float4> outputImage;
#endif

static const int IMAGE_COLOR  = 0;
static const int IMAGE_ALBEDO = 1;
static const int IMAGE_NORMAL = 2;

// Loads the RGB value of a pixel of an input image (the buffer parameters are ignored for images)
float3 loadInput(int image, uint64_t ptr, uint hByteStride, uint fmt, int h, int w)
{
#if defined(IMAGE_IO)
  const int2 pos = int2(w, h);
  if (image == IMAGE_ALBEDO)
    return albedoImage[pos].xyz;
  else if (image == IMAGE_NORMAL)
    return normalImage[pos].xyz;
  else
    return colorImage[pos].xyz;
#else
  return imageLoad3(ptr, hByteStride, fmt, h, w);
#endif
}

// Loads the RGBA value of a pixel of the color image
float4 loadColorInput(uint64_t ptr, uint hByteStride, uint fmt, int h, int w)
{
#if defined(IMAGE_IO)
  return colorImage[int2(w, h)];
#else
  return float4(imageLoad3(ptr, hByteStride, fmt, h, w), imageLoadAlpha(ptr, hByteStride, fmt, h, w));
#endif
}

// Stores the RGBA value of a pixel of the output image
void storeColorOutput(uint64_t ptr, uint hByteStride, uint fmt, int h, int w, float4 v)
{
#if defined(IMAGE_IO)
  outputImage[int2(w, h)] = v;
#else
  imageStore3(ptr, hByteStride, fmt, h, w, v.xyz);
  imageStoreAlpha(ptr, hByteStride, fmt, h, w, v.w);
#endif
}

// Stores the RGB value of a pixel of the output image (the alpha of output images is preserved)
void storeOutput(uint64_t ptr, uint hByteStride, uint fmt, int flags, int h, int w, float3 v)
{
#if defined(IMAGE_IO)
  // Round to FP16 with round-to-nearest-even for 16-bit float images (the rounding of the
  // storage image conversion is implementation-defined)
  if ((flags & 64) != 0)
    v = float3(half3(v));
  const int2 pos = int2(w, h);
  outputImage[pos] = float4(v, outputImage[pos].w);
#else
  imageStore3(ptr, hByteStride, fmt, h, w, v);
#endif
}

// Returns whether an auxiliary input image is present
bool hasInput(uint64_t ptr, int flags, int flag)
{
#if defined(IMAGE_IO)
  return (flags & flag) != 0;
#else
  return ptr != 0ull;
#endif
}

// -------------------------------------------------------------------------------------------------
// Transfer function (must match core/color.h of Open Image Denoise)
// -------------------------------------------------------------------------------------------------

static const int TRANSFER_LINEAR = 0;
static const int TRANSFER_SRGB   = 1;
static const int TRANSFER_PU     = 2;
static const int TRANSFER_LOG    = 3;

static const float SRGB_A  =  12.92;
static const float SRGB_B  =  1.055;
static const float SRGB_C  =  1. / 2.4;
static const float SRGB_D  = -0.055;
static const float SRGB_Y0 =  0.0031308;
static const float SRGB_X0 =  0.04045;

float srgbForward(float y) { return (y <= SRGB_Y0) ? (SRGB_A * y) : (SRGB_B * pow(y, SRGB_C) + SRGB_D); }
float srgbInverse(float x) { return (x <= SRGB_X0) ? (x / SRGB_A) : pow((x - SRGB_D) / SRGB_B, 1. / SRGB_C); }

static const float PU_A  =  1.41283765e+03;
static const float PU_B  =  1.64593172e+00;
static const float PU_C  =  4.31384981e-01;
static const float PU_D  = -2.94139609e-03;
static const float PU_E  =  1.92653254e-01;
static const float PU_F  =  6.26026094e-03;
static const float PU_G  =  9.98620152e-01;
static const float PU_Y0 =  1.57945760e-06;
static const float PU_Y1 =  3.22087631e-02;
static const float PU_X0 =  2.23151711e-03;
static const float PU_X1 =  3.70974749e-01;

float puForward(float y)
{
  if (y <= PU_Y0)
    return PU_A * y;
  else if (y <= PU_Y1)
    return PU_B * pow(y, PU_C) + PU_D;
  else
    return PU_E * log(y + PU_F) + PU_G;
}

float puInverse(float x)
{
  if (x <= PU_X0)
    return x / PU_A;
  else if (x <= PU_X1)
    return pow((x - PU_D) / PU_B, 1. / PU_C);
  else
    return exp((x - PU_G) / PU_E) - PU_F;
}

float3 transferForward(int type, float normScale, float3 y)
{
  switch (type)
  {
  case TRANSFER_SRGB: return float3(srgbForward(y.x), srgbForward(y.y), srgbForward(y.z));
  case TRANSFER_PU:   return float3(puForward(y.x), puForward(y.y), puForward(y.z)) * normScale;
  case TRANSFER_LOG:  return log(y + 1.) * normScale;
  default:            return y;
  }
}

float3 transferInverse(int type, float rcpNormScale, float3 x)
{
  switch (type)
  {
  case TRANSFER_SRGB: return float3(srgbInverse(x.x), srgbInverse(x.y), srgbInverse(x.z));
  case TRANSFER_PU:   return float3(puInverse(x.x * rcpNormScale), puInverse(x.y * rcpNormScale), puInverse(x.z * rcpNormScale));
  case TRANSFER_LOG:  return exp(x * rcpNormScale) - 1.;
  default:            return x;
  }
}
