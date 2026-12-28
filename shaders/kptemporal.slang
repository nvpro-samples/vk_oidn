// Copyright 2026 NVIDIA Corporation
// Portions Copyright 2026 Intel Corporation (Open Image Denoise), modified by NVIDIA
// SPDX-License-Identifier: Apache-2.0

// Kernels of the temporal viewport filter (Slang)
//
// Port of RTViewportTemporalDenoiseUpscale of Intel(R) Open Image Denoise 3.0. It uses the network of the
// spatial filter (kpunet.slang) at the resolution of the output, with more inputs, and keeps two images
// from frame to frame: the previous output, and a hidden state of 4 channels defined by the network.
//
// Entry points, in the order of execution (the kernels of kpunet.slang do the rest):
//   ktGuide   input resolution: dilated motion, validity of the history (disocclusions), slope of the depth
//   ktEmbed   warps the history, and computes the embedding of the 26 input channels
//   ktColor   finest level of the color pyramid: input color resampled with predicted weights, blended with
//             the warped previous output. Also updates the hidden state.
//
//   ktEmbedSimple   ktEmbed without cooperative matrices (fallback)
//
// Compile-time options (preprocessor):
//   IMAGE_IO  the images are storage images (see common.slang)

#include "kpunet.slang"

#if defined(IMAGE_IO)
[[vk::binding(4, 0)]] RWTexture2D<float4> specularImage;
[[vk::binding(5, 0)]] RWTexture2D<float4> roughnessImage;
[[vk::binding(6, 0)]] RWTexture2D<float4> depthImage;
[[vk::binding(7, 0)]] RWTexture2D<float4> motionImage;
#endif

struct KtImage
{
  uint64_t ptr;
  uint hByteStride;
  uint fmt;
};

static const uint KT_HARDWARE_DEPTH   = 1u;
static const uint KT_ROUGHNESS_ALPHA  = 2u; // the roughness is in the 4th channel of its image

// Parameters of a frame (must match kernel_params.h)
struct KtFrame
{
  KtImage color;
  KtImage albedo;
  KtImage specular;
  KtImage normal;
  KtImage roughness;
  KtImage depth;
  KtImage motion;

  uint64_t guide;         // f16 [dilated motion x, y, validity of the history, slope], input resolution
  uint64_t encoded;       // f16 16 channels, input resolution: see encodeInput
  uint64_t prevDepth;     // f32 dilated depth of the previous frame, input resolution
  uint64_t dilatedDepth;  // f32 dilated depth of this frame
  uint64_t history;       // f16 RGBA, previous output (A: alpha channel or 0)
  uint64_t hidden;        // f16 4 channels, hidden state
  uint64_t warped;        // f16 RGBA, previous output warped to this frame
  uint64_t warpedHidden;  // f16 4 channels
  uint64_t exposurePtr;   // f32, never null: address of exposure if the application sets it on the host
  uint64_t embed;         // u8 128 channels, half resolution
  uint64_t features;      // E3M4 codes of the color pyramid, 16 per pixel: 0-3 hidden state, 4 weight of the
                          // previous hidden state, 5 gate of the history, 6-14 3x3 filter, 15 weight of the
                          // previous output
  uint64_t color0;        // f16 finest level of the color pyramid
  uint64_t weightA;       // f16 [2][4][16 inputs][16 outputs]
  uint64_t biasA;         // f32 [4][16 rows][16]
  uint64_t weightB;       // f16 [4][2][16 inputs][16 outputs]
  uint64_t biasB;         // f32 [2][16 rows][16]

  int inH;                // input resolution
  int inW;
  int H;                  // output resolution
  int W;
  int paddedH;            // of the network and all tensors in the output resolution
  int paddedW;
  float exposure;
  float normScale;        // of the transfer function
  float2 invScale;        // input / output resolution
  float2 upscale;
  float2 jitter;
  float2 jitterDelta;     // previous - current
  float2 motionScale;     // 0 in the first frame
  float threshold;        // of the relative difference of the depth, 0 in the first frame
  float accumScale;       // maximum weight of the history, 0 in the first frame
  float depthM22;         // hardware depth: depth = m32 / (value - m22)
  float depthM32;
  uint flags;
  uint64_t directWeights; // of ktEmbedDirect: f16 [4 blocks of the hidden layer][2 blocks][16 columns][16 rows], for both layers
  uint64_t directBiases;  // f32 [4 + 2 blocks][q][4 channels]
};

struct KtParams
{
  KtFrame* frame;
};

float nanToZero(float v) { return isnan(v) ? 0. : v; }
float2 nanToZero(float2 v) { return float2(nanToZero(v.x), nanToZero(v.y)); }

float3 loadImage(KtImage image, int h, int w) { return imageLoad3(image.ptr, image.hByteStride, image.fmt, h, w); }

float3 loadMotion(KtFrame f, int h, int w)
{
#if defined(IMAGE_IO)
  return motionImage[int2(w, h)].xyz;
#else
  return loadImage(f.motion, h, w);
#endif
}

// 2D motion in pixels of the input
float2 getMotion(KtFrame f, float2 motion)
{
  return clamp(nanToZero(motion * f.motionScale), -65504., 65504.);
}

float4 loadHalf4(uint64_t ptr)
{
  const uint2 v = *(uint2*)ptr;
  return float4(unpackHalf2(v.x), unpackHalf2(v.y));
}

void storeHalf4(uint64_t ptr, float4 v) { *(uint2*)ptr = uint2(packHalf2(v.xy), packHalf2(v.zw)); }

// -------------------------------------------------------------------------------------------------
// Reprojection
// -------------------------------------------------------------------------------------------------

// Linear depth. Invalid values and the sky are FLT_MAX.
float loadDepth(KtFrame f, int h, int w)
{
#if defined(IMAGE_IO)
  float z = depthImage[int2(w, h)].x;
#else
  float z = loadImage(f.depth, h, w).x;
#endif
  if ((f.flags & KT_HARDWARE_DEPTH) != 0u)
    z = isnan(z) ? FLT_MAX : f.depthM32 / (saturate(z) - f.depthM22);
  return (z > 0. && z < FLT_MAX) ? z : FLT_MAX;
}

// Returns (a - b) / c, also where c is so large that its reciprocal is flushed to zero
float relativeDifference(float a, float b, float c)
{
  const float s = (c > 1e30) ? 1e-10 : 1.;
  return (a * s - b * s) / (c * s);
}

float3 encodeColor(KtFrame f, float3 color)
{
  const float exposure = *(float*)f.exposurePtr;
  return transferForward(TRANSFER_PU, f.normScale, clamp(nanToZero(color * exposure), 0., FLT_MAX));
}

// Encodes the channels of the input of the network that only depend on a pixel of the input images: color, albedo,
// specular albedo, normal, roughness, speed, speed / 64, 0. The scaled images need them several times.
void encodeInput(KtFrame f, int h, int w, float2 motion)
{
  const float3 color = loadInput(IMAGE_COLOR, f.color.ptr, f.color.hByteStride, f.color.fmt, h, w);
  float3 albedo = loadInput(IMAGE_ALBEDO, f.albedo.ptr, f.albedo.hByteStride, f.albedo.fmt, h, w);
  float3 normal = loadInput(IMAGE_NORMAL, f.normal.ptr, f.normal.hByteStride, f.normal.fmt, h, w);
#if defined(IMAGE_IO)
  float3 specular = specularImage[int2(w, h)].xyz;
  const float4 r = roughnessImage[int2(w, h)];
  float roughness = ((f.flags & KT_ROUGHNESS_ALPHA) != 0u) ? r.w : r.x;
#else
  float3 specular = loadImage(f.specular, h, w);
  float roughness = loadImage(f.roughness, h, w).x;
#endif
  albedo = saturate(nanToZero(albedo));
  specular = saturate(nanToZero(specular));
  normal = clamp(nanToZero(normal), -1., 1.) * 0.5 + 0.5;
  roughness = saturate(nanToZero(roughness));
  const float speed = length(getMotion(f, motion) * f.upscale);

  const float3 c = encodeColor(f, color);
  uint4* dst = (uint4*)(f.encoded + uint64_t(h * f.inW + w) * 32ull);
  dst[0] = uint4(packHalf2(c.xy), packHalf2(float2(c.z, albedo.x)), packHalf2(albedo.yz), packHalf2(specular.xy));
  dst[1] = uint4(packHalf2(float2(specular.z, normal.x)), packHalf2(normal.yz), packHalf2(float2(roughness, saturate(speed))),
                 packHalf2(float2(saturate(speed * (1. / 64.)), 0.)));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void ktGuide(uint3 globalID : SV_DispatchThreadID, uniform KtParams p)
{
  const KtFrame f = *p.frame; // once: the loads would not be merged
  const int h = int(globalID.y);
  const int w = int(globalID.x);
  const int H = f.inH;
  const int W = f.inW;
  if (h >= H || w >= W)
    return;

  // Motion of the closest of 3x3 pixels, the first of which is the center, and minimum of the depth in
  // the view of the previous frame
  static const int2 offsets[9] = {{0, 0}, {-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {1, 0}, {-1, 1}, {0, 1}, {1, 1}}; // x, y
  float center = 0.;
  float dilated = 0.;
  float dilatedPrev = 0.;
  float2 motion = 0.;
  float2 centerMotion = 0.;
  [unroll]
  for (int i = 0; i < 9; ++i)
  {
    const int y = clamp(h + offsets[i].y, 0, H - 1);
    const int x = clamp(w + offsets[i].x, 0, W - 1);
    const float z = loadDepth(f, y, x);
    const float3 m = loadMotion(f, y, x);
    const float zPrev = z + clamp(nanToZero(m.z), -FLT_MAX, FLT_MAX);
    if (i == 0)
    {
      center = dilated = z;
      dilatedPrev = zPrev;
      motion = centerMotion = m.xy;
    }
    else
    {
      if (z < dilated)
      {
        dilated = z;
        motion = m.xy;
      }
      dilatedPrev = min(dilatedPrev, zPrev);
    }
  }
  dilatedPrev = min(dilatedPrev, FLT_MAX);
  motion = getMotion(f, motion);
  const float slope = relativeDifference(center, dilated, center);

  // The history is valid where the depth matches that of the previous frame: bilinear interpolation of the
  // results of the comparisons
  precise float2 offset = motion + f.jitterDelta;
  precise float2 pos = float2(w, h) + offset;
  const float2 base = floor(pos);
  const float2 t = pos - base;
  const int2 pos0 = int2(base);
  float valid = 0.;
  [unroll]
  for (int i = 0; i < 4; ++i)
  {
    const int2 o = int2(i & 1, i >> 1);
    const int2 q = pos0 + o;
    if (q.x < 0 || q.y < 0 || q.x >= W || q.y >= H)
      continue;
    const float d = *(float*)(f.prevDepth + uint64_t(q.y * W + q.x) * 4ull);
    if (abs(relativeDifference(dilatedPrev, d, max(d, 1e-7))) < f.threshold)
      valid += (o.x != 0 ? t.x : 1. - t.x) * (o.y != 0 ? t.y : 1. - t.y);
  }

  storeHalf4(f.guide + uint64_t(h * W + w) * 8ull, float4(motion, valid, slope));
  *(float*)(f.dilatedDepth + uint64_t(h * W + w) * 4ull) = dilated;
  encodeInput(f, h, w, centerMotion);
}

// -------------------------------------------------------------------------------------------------
// Input of the network
// -------------------------------------------------------------------------------------------------

float4 catmullRom(float t)
{
  return float4(t * (-0.5 + t * (1. - 0.5 * t)),
                1. + t * t * (-2.5 + 1.5 * t),
                t * (0.5 + t * (2. - 1.5 * t)),
                t * t * (-0.5 + 0.5 * t));
}

// Position of an output pixel in the input image
float2 getSourcePosition(KtFrame f, int h, int w)
{
  precise float2 pos = (float2(w, h) + 0.5) * f.invScale;
  pos = pos + f.jitter;
  return pos;
}

// Returns the 26 input channels of an output pixel, padded to 32, as FP16. Also stores the warped history.
void loadTemporalInput(KtFrame f, int h, int w, out uint4 v[4])
{
  [unroll]
  for (int i = 0; i < 4; ++i)
    v[i] = uint4(0);
  if (h >= f.H || w >= f.W)
    return;

  // Nearest pixel of the input images
  const float2 pos = getSourcePosition(f, h, w);
  const float2 base = floor(pos);
  const int2 src = clamp(int2(base), int2(0), int2(f.inW, f.inH) - 1);
  const uint64_t srcPixel = uint64_t(src.y * f.inW + src.x);
  const uint2 guideCodes = *(uint2*)(f.guide + srcPixel * 8ull);
  const uint4 encoded0 = ((uint4*)(f.encoded + srcPixel * 32ull))[0];
  const uint4 encoded1 = ((uint4*)(f.encoded + srcPixel * 32ull))[1];

  // Warp the history with Catmull-Rom interpolation, clamped to the range of the 2x2 nearest pixels. The
  // pixels outside the image are zero.
  precise float2 prevPos = unpackHalf2(guideCodes.x) * f.upscale;
  prevPos = float2(w, h) + prevPos;
  const float2 prevBase = floor(prevPos);
  const float4 wx = catmullRom(prevPos.x - prevBase.x);
  const float4 wy = catmullRom(prevPos.y - prevBase.y);
  const int2 prev0 = int2(prevBase) - 1;
  // Load the parameters once: the loads in the loop would not be merged
  const uint64_t historyPtr = f.history, hiddenPtr = f.hidden;
  const int W = f.W, H = f.H, paddedW = f.paddedW;
  float4 sum[2] = {float4(0.), float4(0.)};
  float4 lo[2] = {float4(FLT_MAX), float4(FLT_MAX)};
  float4 hi[2] = {float4(-FLT_MAX), float4(-FLT_MAX)};
  [unroll]
  for (int j = 0; j < 4; ++j)
  {
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
      const int y = prev0.y + j;
      const int x = prev0.x + i;
      const bool inside = x >= 0 && y >= 0 && x < W && y < H;
      float4 tap[2] = {float4(0.), float4(0.)};
      if (inside)
      {
        const uint64_t offset = uint64_t(y * paddedW + x) * 8ull;
        tap[0] = loadHalf4(historyPtr + offset);
        tap[1] = loadHalf4(hiddenPtr + offset);
      }
      [unroll]
      for (int k = 0; k < 2; ++k)
      {
        sum[k] += tap[k] * (wx[i] * wy[j]);
        if ((i == 1 || i == 2) && (j == 1 || j == 2))
        {
          lo[k] = min(lo[k], tap[k]);
          hi[k] = max(hi[k], tap[k]);
        }
      }
    }
  }
  const float4 warped = min(max(sum[0], lo[0]), hi[0]);
  const float4 hidden = min(max(sum[1], lo[1]), hi[1]);
  const uint64_t dst = uint64_t(h * f.paddedW + w) * 8ull;
  storeHalf4(f.warped + dst, warped);
  storeHalf4(f.warpedHidden + dst, hidden);

  const float3 p = encodeColor(f, warped.xyz);
  const uint2 frac = uint2(packHalf2(float2(pos.x - base.x, 0.)), packHalf2(float2(pos.y - base.y, 0.)));
  v[0] = encoded0;
  v[1] = uint4(encoded1.xy, (encoded1.z & 0xffffu) | (guideCodes.y << 16), (guideCodes.y >> 16) | (frac.x << 16));
  v[2] = uint4(frac.y | (encoded1.z & 0xffff0000u), encoded1.w | (packHalf2(float2(p.x, 0.)) << 16),
               packHalf2(p.yz), packHalf2(hidden.xy));
  v[3] = uint4(packHalf2(hidden.zw), 0u, 0u, 0u);
}

groupshared uint4 ktIn[NUM_SG * 2 * 16 * 4]; // input of the subgroups: [row][pixel][32 channels]

[shader("compute")]
[numthreads(WG_SIZE, 1, 1)]
void ktEmbed(uint3 groupID : SV_GroupID, uniform KtParams p)
{
  // Each subgroup computes 2 rows of 16 pixels, like kpEmbed
  const KtFrame f = *p.frame; // once: the loads would not be merged
  const int sg = int(getSubgroupID());
  const uint lane = WaveGetLaneIndex();
  const uint numLanes = WaveGetLaneCount();
  const int x0 = int(groupID.x) * 16;
  const int y0 = (int(groupID.y) * NUM_SG + sg) * 2;
  if (y0 >= f.paddedH)
    return;
  const int base = sg * 128;

  for (uint i = lane; i < 32u; i += numLanes)
  {
    uint4 v[4];
    loadTemporalInput(f, y0 + int(i >> 4), x0 + int(i & 15u), v);
    [unroll]
    for (int k = 0; k < 4; ++k)
      ktIn[base + int(i) * 4 + k] = v[k];
  }
  subgroupSharedBarrier();

  HalfA x[2][2];
  [unroll]
  for (int r = 0; r < 2; ++r)
    [unroll]
    for (int k = 0; k < 2; ++k)
      x[r][k] = HalfA.Load<CoopMatMatrixLayout.RowMajor>(ktIn, uint(base + r * 64 + k * 2), 4);

  [unroll]
  for (int n = 0; n < 4; ++n)
  {
    HalfB w[2];
    [unroll]
    for (int k = 0; k < 2; ++k)
      w[k] = HalfB.Load<CoopMatMatrixLayout.RowMajor>((half*)(f.weightA + uint64_t(k * 4 + n) * 512ull), 0, 16);
    const MatF32 bias = MatF32.Load<CoopMatMatrixLayout.RowMajor>((float*)(f.biasA + uint64_t(n) * 1024ull), 0, 16);
    [unroll]
    for (int r = 0; r < 2; ++r)
    {
      const MatF32 acc = coopMatMulAdd<float, false>(x[r][0], w[0], bias);
      storeEmbedHidden(coopMatMulAdd<float, false>(x[r][1], w[1], acc), sg, r, n);
    }
  }
  embedOutput(f.weightB, f.biasB, f.embed, f.paddedH, f.paddedW, sg, x0, y0, lane, numLanes);
}

// -------------------------------------------------------------------------------------------------
// Embedding with the element layout of kpblock.slang
// -------------------------------------------------------------------------------------------------

// Each subgroup computes 2 rows of 32 pixels, as 4 matrices: the matrix 2 * i + f has the pixels (2 * c + f, i),
// 0 <= c < 16. So an invocation has the 2x2 pixels of a pixel of the output, and 8 channels of them: 32 channels of the output.
#if defined(SPATIAL)
static const int KE_K = 1;                      // blocks of 16 input channels
#else
static const int KE_K = 2;
#endif
static const int KE_IN = 4 * KE_K * 128;        // words of the input of a subgroup [pixel matrix][k][16][8]
static const int KE_W = NUM_SG * KE_IN;         // weights: [4][KE_K] of the first layer, [4][2] of the second one
static const int KE_NW = 4 * KE_K + 8;
// The size is larger than needed (KE_W + KE_NW * 128). With less than about 36 KB, the blocks of the network that are
// executed next take up to 30% longer on NVIDIA GPUs, probably because the shared memory is then fragmented.
groupshared uint ke[12288];

[shader("compute")]
[numthreads(WG_SIZE, 1, 1)]
void ktEmbedDirect(uint3 groupID : SV_GroupID, uint localIndex : SV_GroupIndex,
#if defined(SPATIAL)
                   uniform EmbedParams p)
{
  const uint64_t weightPtr = p.weightA, biasPtr = p.biasA, dst = p.dst;
  const int H = p.H, W = p.W;
#else
                   uniform KtParams p)
{
  const KtFrame f = *p.frame; // once: the loads would not be merged
  const uint64_t weightPtr = f.directWeights, biasPtr = f.directBiases, dst = f.embed;
  const int H = f.paddedH, W = f.paddedW;
#endif
  const int sg = int(getSubgroupID());
  const uint lane = WaveGetLaneIndex();
  const uint q = lane & 3u, r = lane >> 2;
  const int x0 = int(groupID.x) * 32;
  const int y0 = int(groupID.y) * NUM_SG * 2 + sg * 2;
  const int base = sg * KE_IN;

  // Weights
  static const int numLoads = KE_NW * 32 / (NUM_SG * 32);
  uint4 w[numLoads];
  [unroll] for (int j = 0; j < numLoads; ++j)
    w[j] = ((uint4*)weightPtr)[int(localIndex) + j * NUM_SG * 32];

  // Input: 2 pixels per invocation, one of each row
  [unroll] for (int i = 0; i < 2; ++i)
  {
    uint4 v[4];
#if defined(SPATIAL)
    const int y = y0 + i, x = x0 + int(lane);
    const bool inside = y < H && x < W;
    [unroll] for (int k = 0; k < 2; ++k)
    {
      v[k] = uint4(0);
      if (inside)
        v[k] = ((uint4*)(p.src + uint64_t(y * W + x) * 32ull))[k];
    }
#else
    loadTemporalInput(f, y0 + i, x0 + int(lane), v);
#endif
    [unroll] for (int k = 0; k < KE_K; ++k)
    {
      const int d = base + ((i * 2 + int(lane & 1u)) * KE_K + k) * 128 + int(lane >> 1) * 8;
      [unroll] for (int e = 0; e < 8; ++e)
        ke[d + e] = v[k * 2 + (e >> 2)][e & 3];
    }
  }
  [unroll] for (int j = 0; j < numLoads; ++j)
  {
    const int d = KE_W + (int(localIndex) + j * NUM_SG * 32) * 4;
    ke[d] = w[j].x; ke[d + 1] = w[j].y; ke[d + 2] = w[j].z; ke[d + 3] = w[j].w;
  }
  // Biases of the 4 channels of the invocation in each block of 16: [4 + 2 blocks][q]
  float4 bias[6];
  [unroll] for (int n = 0; n < 6; ++n)
    bias[n] = ((float4*)biasPtr)[n * 4 + int(q)];
  GroupMemoryBarrierWithGroupSync();

  MatF32 acc[4][2];
  [unroll] for (int m = 0; m < 4; ++m)
    [unroll] for (int n = 0; n < 2; ++n)
      [unroll] for (int e = 0; e < 8; ++e)
        acc[m][n][e] = bias[4 + n][e & 3];
  [unroll] for (int h = 0; h < 4; ++h) // blocks of the hidden layer
  {
    HalfB wa[KE_K], wb[2];
    [unroll] for (int k = 0; k < KE_K; ++k)
      wa[k] = HalfB.Load<CoopMatMatrixLayout.ColumnMajor>(ke, uint(KE_W + (h * KE_K + k) * 128), 8);
    [unroll] for (int n = 0; n < 2; ++n)
      wb[n] = HalfB.Load<CoopMatMatrixLayout.ColumnMajor>(ke, uint(KE_W + (4 * KE_K + h * 2 + n) * 128), 8);
    [unroll] for (int m = 0; m < 4; ++m)
    {
      MatF32 hidden;
      [unroll] for (int e = 0; e < 8; ++e)
        hidden[e] = bias[h][e & 3];
      [unroll] for (int k = 0; k < KE_K; ++k)
        hidden = coopMatMulAdd<float, false>(HalfA.Load<CoopMatMatrixLayout.RowMajor>(ke, uint(base + (m * KE_K + k) * 128), 8), wa[k], hidden);
      HalfA x; // the elements of an invocation are the same in both types of matrices
      [unroll] for (int e = 0; e < 8; ++e)
        x[e] = half(max(hidden[e], 0.));
      [unroll] for (int n = 0; n < 2; ++n)
        acc[m][n] = coopMatMulAdd<float, false>(x, wb[n], acc[m][n]);
    }
  }

  // Store
  const int H2 = H >> 1, W2 = W >> 1;
  [unroll] for (int i = 0; i < 2; ++i)
  {
    const int y = y0 >> 1, x = (x0 >> 1) + int(r) + i * 8;
    uint4 v[2];
    [unroll] for (int n = 0; n < 2; ++n)
      [unroll] for (int j = 0; j < 4; ++j)
      {
        // Adding 1.5 * 2^23 rounds to the nearest (even) integer, which is then in the lowest bits
        const float4 t = float4(acc[0][n][i * 4 + j], acc[1][n][i * 4 + j], acc[2][n][i * 4 + j], acc[3][n][i * 4 + j]);
        const uint4 u = asuint(clamp(t, 0., 255.) + 12582912.);
        v[n][j] = (u.x + (u.y << 8) + (u.z << 16) + (u.w << 24)) - 0x8B400000u;
      }
    if (y < H2 && x < W2)
    {
      uint4* d = (uint4*)codeAddress(dst, H2, W2, y, x, int(q) * 32);
      d[0] = v[0];
      d[1] = v[1];
    }
  }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void ktEmbedSimple(uint3 globalID : SV_DispatchThreadID, uniform KtParams p)
{
  const KtFrame f = *p.frame; // once: the loads would not be merged
  const int h = int(globalID.y); // destination pixel
  const int w = int(globalID.x);
  if (h >= (f.paddedH >> 1) || w >= (f.paddedW >> 1))
    return;

  uint4 codes[8] = {}; // [4 channels][2x2 pixels]
  for (int s = 0; s < 4; ++s)
  {
    uint4 v[4];
    loadTemporalInput(f, h * 2 + (s >> 1), w * 2 + (s & 1), v);
    float x[32];
    for (int i = 0; i < 16; ++i)
    {
      const float2 u = unpackHalf2(v[i >> 2][i & 3]);
      x[i * 2] = u.x;
      x[i * 2 + 1] = u.y;
    }
    embedPixelSimple(x, 26, f.weightA, f.biasA, f.weightB, f.biasB, s, codes);
  }

  for (int c = 0; c < 8; ++c)
    *(uint4*)codeAddress(f.embed, f.paddedH >> 1, f.paddedW >> 1, h, w, c * 16) = interleaveQuad(codes[c]);
}

// -------------------------------------------------------------------------------------------------
// Color pyramid and hidden state
// -------------------------------------------------------------------------------------------------

float sigmoid(float x) { return 1. / (1. + exp(-x)); }

[shader("compute")]
[numthreads(16, 16, 1)]
void ktColor(uint3 globalID : SV_DispatchThreadID, uniform KtParams p)
{
  const KtFrame f = *p.frame; // once: the loads would not be merged
  if (int(globalID.y) >= f.paddedH || int(globalID.x) >= f.paddedW)
    return;
  // The edge of the image is repeated in the padding
  const int h = min(int(globalID.y), f.H - 1);
  const int w = min(int(globalID.x), f.W - 1);
  const uint64_t pixel = uint64_t(h * f.paddedW + w);

  const uint4 codes = *(uint4*)(f.features + pixel * 16ull);
  float logits[16];
  [unroll]
  for (int i = 0; i < 16; ++i)
    logits[i] = decodeE3M4((codes[i >> 2] >> ((i & 3) * 8)) & 255u);
  const float historyScale = sigmoid(logits[5]) * f.accumScale;

  // Hidden state
  if (int(globalID.y) == h && int(globalID.x) == w)
  {
    const float4 current = float4(sigmoid(logits[0]), sigmoid(logits[1]), sigmoid(logits[2]), sigmoid(logits[3]));
    const float4 previous = loadHalf4(f.warpedHidden + pixel * 8ull);
    storeHalf4(f.hidden + pixel * 8ull, current + sigmoid(logits[4]) * historyScale * (previous - current));
  }

  // 3x3 filter of the input color
  float maxLogit = logits[6];
  [unroll]
  for (int i = 1; i < 9; ++i)
    maxLogit = max(maxLogit, logits[6 + i]);
  const int2 src = int2(floor(getSourcePosition(f, h, w)));
  const int2 last = int2(f.inW, f.inH) - 1;
  float4 sum = 0.;
  float weightSum = 0.;
  [unroll]
  for (int i = 0; i < 9; ++i)
  {
    const float weight = exp(logits[6 + i] - maxLogit);
    const int2 q = clamp(src + int2(i % 3, i / 3) - 1, int2(0), last);
    sum += loadNoisyColor(f.color.ptr, f.color.hByteStride, f.color.fmt, q.y, q.x) * weight;
    weightSum += weight;
  }
  float4 v = sum / weightSum;

  // Blend with the previous output
  const float4 previous = loadHalf4(f.warped + pixel * 8ull);
  v += sigmoid(logits[15]) * historyScale * (previous - v);
  storeColor(f.color0, f.paddedW, int(globalID.y), int(globalID.x), v);
}
