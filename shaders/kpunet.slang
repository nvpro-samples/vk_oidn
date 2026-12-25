// Copyright 2026 NVIDIA Corporation
// Portions Copyright 2026 Intel Corporation (Open Image Denoise), modified by NVIDIA
// SPDX-License-Identifier: Apache-2.0

// Kernels of the viewport filters (Slang)
//
// Port of the viewport filters of Intel(R) Open Image Denoise 3.0: a kernel-predicting U-Net
// (KPU-Net). The network does not output the denoised color, but the weights of small filters for every
// pixel, which are applied to a pyramid of the noisy color. The kernels that are only used by the temporal
// filter are in kptemporal.slang.
//
// Entry points:
//   kpEmbed          f16 input tensor -> 1x1 convolutions (FP16) -> u8 tensor, 2x2 pixels in the channels
//   kpConv           3x3 convolution (u8 activations x s8 weights), optionally of the sum of the
//                    2x upsampled first source and the second source
//   kpMlp            1x1 convolutions of a block: expansion, projection with a residual, optional 2x2
//                    max pooling, and the prediction of the features (filter weights)
//   kpEmbedSimple, kpConvSimple, kpMlpSimple   same, without cooperative matrices (fallback)
//   kpColor          image -> finest level of the color pyramid
//   kpDownsample     next level of the color pyramid
//   kpFilter         filters a level with the predicted weights, and blends the upsampled coarser
//                    output
//
// Tensors:
//   activations  u8 [C / 32][H][W][32]: the kernels process 32 channels at a time (see codeAddress)
//   features     HWC, 32 one-byte E3M4 codes per pixel: [0, 25) 5x5 filter, [25, 29) 2x2 upsampling,
//                29 blending. The temporal filter has 16 per pixel: [0, 9) 3x3 filter, [9, 13) 2x2
//                upsampling, 13 blending, and another 16 in the finest level (see kptemporal.slang).
//   color        f16 HWC, 4 channels. The last one is 0, or the alpha if it is denoised too (ALPHA).
//
// Quantization: the activations are unsigned codes with a zero point of 0, so clamping them is also the
// ReLU. A convolution accumulates s32, then computes code = clamp(roundEven(acc * scale + bias), 0, 255)
// in FP32 with a scale (which may be negative) and a bias per output channel.
//
// Compile-time options (preprocessor):
//   UPADD     kpConv: the input is min(upsample(src0) + src1, 255)
//   CONV_NG   kpConv: groups of 32 output channels per workgroup (1, 2 or 4)
//   MLP_BOTH  kpMlp: for the blocks with both a projection and features
//   FILTER_K  kpFilter: size of the filters (5 or 3)
//   IMAGE_IO  kpColor and kpFilter access storage images (see common.slang)
//
// Packed weights: see tools/pack_kpunet_weights.py.

#include "common.slang"

[vk::constant_id(0)] const uint WG_SIZE = 128; // workgroup size: 4 subgroups

using namespace linalg;

typealias MatAct = CoopMat<uint8_t, MemoryScope.Subgroup, 16, 32, CoopMatMatrixUse.MatrixA>;          // pixels x input channels
typealias MatWei = CoopMat<int8_t,  MemoryScope.Subgroup, 32, 16, CoopMatMatrixUse.MatrixB>;          // input x output channels
typealias MatAcc = CoopMat<int,     MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>; // pixels x output channels
typealias MatF32 = CoopMat<float,   MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
typealias MatF16 = CoopMat<half,    MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

static const int NUM_SG = 4; // subgroups per workgroup

// -------------------------------------------------------------------------------------------------
// Helpers
// -------------------------------------------------------------------------------------------------

// Address of the channel c of a pixel of an activation tensor of H x W pixels. The 32 channels of a block are
// contiguous for a pixel, and so are the pixels of a row for a block.
uint64_t codeAddress(uint64_t ptr, int H, int W, int y, int x, int c)
{
  return ptr + (uint64_t(c >> 5) * uint64_t(H * W) + uint64_t(y * W + x)) * 32ull + uint64_t(c & 31);
}

// Sum of 4 pairs of bytes, saturated
uint4 addSat(uint4 a, uint4 b)
{
  uint4 lo = (a & 0x00FF00FFu) + (b & 0x00FF00FFu);
  uint4 hi = ((a >> 8) & 0x00FF00FFu) + ((b >> 8) & 0x00FF00FFu);
  const uint4 lc = lo & 0x01000100u;
  const uint4 hc = hi & 0x01000100u;
  lo = (lo | (lc - (lc >> 8))) & 0x00FF00FFu;
  hi = (hi | (hc - (hc >> 8))) & 0x00FF00FFu;
  return lo | (hi << 8);
}

uint maxBytes(uint a, uint b)
{
  return reinterpret<uint>(max(reinterpret<uint8_t4>(a), reinterpret<uint8_t4>(b)));
}

uint4 maxBytes(uint4 a, uint4 b)
{
  return uint4(maxBytes(a.x, b.x), maxBytes(a.y, b.y), maxBytes(a.z, b.z), maxBytes(a.w, b.w));
}

// Packs 16 codes stored as FP16 (2 elements of a stored 16x16 matrix row) into bytes
uint4 packCodes(uint4 a, uint4 b)
{
  uint4 r;
  [unroll]
  for (int i = 0; i < 2; ++i)
  {
    const uint4 h0 = uint4(uint2(unpackHalf2(a[i * 2])), uint2(unpackHalf2(a[i * 2 + 1])));
    const uint4 h1 = uint4(uint2(unpackHalf2(b[i * 2])), uint2(unpackHalf2(b[i * 2 + 1])));
    r[i]     = h0.x | (h0.y << 8) | (h0.z << 16) | (h0.w << 24);
    r[i + 2] = h1.x | (h1.y << 8) | (h1.z << 16) | (h1.w << 24);
  }
  return r;
}

// The codes of 4 matrices of 16 x 16 elements are stored as the 4 bytes of one matrix of 32-bit integers, which is
// faster than storing 4 matrices of FP16 and packing them. A row of the stored matrix is 4 uint4.

// Adds the codes of a matrix, which must be integers in [0, 255], as the byte b
[ForceInline]
void combineCodes(inout MatAcc codes, MatF32 v, int b)
{
  for (int e = 0; e < v.GetLength(); ++e)
    codes[e] = codes[e] | int(uint(v[e]) << (b * 8));
}

// Returns the byte b of 16 elements: a row of the b-th matrix
uint4 extractCodes(uint4 r0, uint4 r1, uint4 r2, uint4 r3, int b)
{
  const uint s = uint(b * 8);
  r0 = (r0 >> s) & 255u;
  r1 = (r1 >> s) & 255u;
  r2 = (r2 >> s) & 255u;
  r3 = (r3 >> s) & 255u;
  return uint4(r0.x | (r0.y << 8) | (r0.z << 16) | (r0.w << 24), r1.x | (r1.y << 8) | (r1.z << 16) | (r1.w << 24),
               r2.x | (r2.y << 8) | (r2.z << 16) | (r2.w << 24), r3.x | (r3.y << 8) | (r3.z << 16) | (r3.w << 24));
}

// E3M4 codes of the features: a sign bit, 3 exponent bits (bias 2) and 4 mantissa bits, without
// infinities and NaNs. The range is [-62, 62], with a step of 1/32 below 1.

// Returns the code of a value in units of the smallest step (1/32)
float encodeE3M4(float v)
{
  const float mag = min(abs(v), 1984.);
  // Number of mantissa bits to drop: one per binade above the first one, which ends at 32
  const uint exponent = max(asuint(mag) >> 23, 131u);
  const uint shift = exponent - 131u;
  // A mantissa that is rounded up to the next binade carries into the exponent
  const float code = float(shift * 16u) + rint(mag * asfloat((127u - shift) << 23)); // mag * 2^-shift
  return (asuint(v) >> 31) != 0u ? code + 128. : code;
}

float decodeE3M4(uint code)
{
  const uint e = (code >> 4) & 7u;
  const uint m = code & 15u;
  const uint mag = (e != 0u) ? ((16u + m) << (e - 1u)) : m;
  const float v = float(mag) * (1. / 32.);
  return (code & 128u) != 0u ? -v : v;
}

float requantize(int acc, float scale, float bias)
{
  precise float v = float(acc) * scale;
  v = v + bias;
  return v;
}

// -------------------------------------------------------------------------------------------------
// Input embedding: two 1x1 convolutions with FP16 weights and FP32 accumulation (16 -> 64 -> 32
// channels). The 2x2 pixels of the quantized output go to the channels of a pixel at half resolution:
// channel 4 * c + 2 * i + j is channel c of the pixel (2 * h + i, 2 * w + j).
// -------------------------------------------------------------------------------------------------

struct EmbedParams
{
  uint64_t src;     // f16 HWC, 16 channels
  uint64_t dst;     // u8 activations at half resolution, 128 channels
  uint64_t weightA; // f16 [1][4][16 inputs][16 outputs]
  uint64_t biasA;   // f32 [4][16 rows][16]
  uint64_t weightB; // f16 [4][2][16 inputs][16 outputs]
  uint64_t biasB;   // f32 [2][16 rows][16]
  int H;            // size of the source (even)
  int W;
};

// Stores the pixels of a quad (32 codes each) to a pixel of the destination: i-th uint4 (16 channels,
// which are 4 channels of the 4 pixels)
uint4 interleaveQuad(uint4 q) // q[k] = channels c..c+3 of pixel k = 2 * i + j
{
  uint4 r;
  [unroll]
  for (int c = 0; c < 4; ++c)
    r[c] = ((q.x >> (c * 8)) & 255u) | (((q.y >> (c * 8)) & 255u) << 8) |
           (((q.z >> (c * 8)) & 255u) << 16) | (((q.w >> (c * 8)) & 255u) << 24);
  return r;
}

typealias HalfA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias HalfB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;

// Hidden layer of a row of 16 pixels (64 channels), then the output (32 channels), per subgroup
static const int EMBED_MID = 16 * 8;  // in uint4 units
groupshared uint4 embedMid[NUM_SG * 2 * EMBED_MID];

// Applies the ReLU to a block of 16 hidden channels of a row, and stores it
[ForceInline]
void storeEmbedHidden(MatF32 acc, int sg, int row, int n)
{
  for (int e = 0; e < acc.GetLength(); ++e)
    acc[e] = max(acc[e], 0.);
  MatF16(acc).Store<CoopMatMatrixLayout.RowMajor>(embedMid, uint((sg * 2 + row) * EMBED_MID + n * 2), 8);
}

// Computes the output from the hidden layer of the subgroup, and stores it. H x W is the size of the source.
[ForceInline]
void embedOutput(uint64_t weightB, uint64_t biasB, uint64_t dstPtr, int H, int W, int sg, int x0, int y0, uint lane, uint numLanes)
{
  const int base = sg * 2 * EMBED_MID;
  subgroupSharedBarrier();

  MatF32 acc[2][2];
  [unroll]
  for (int n = 0; n < 2; ++n)
  {
    const MatF32 bias = MatF32.Load<CoopMatMatrixLayout.RowMajor>((float*)(biasB + uint64_t(n) * 1024ull), 0, 16);
    acc[0][n] = bias;
    acc[1][n] = bias;
  }
  [unroll]
  for (int k = 0; k < 4; ++k)
  {
    HalfA x[2];
    [unroll]
    for (int r = 0; r < 2; ++r)
      x[r] = HalfA.Load<CoopMatMatrixLayout.RowMajor>(embedMid, uint(base + r * EMBED_MID + k * 2), 8);
    [unroll]
    for (int n = 0; n < 2; ++n)
    {
      const HalfB w = HalfB.Load<CoopMatMatrixLayout.RowMajor>((half*)(weightB + uint64_t(k * 2 + n) * 512ull), 0, 16);
      [unroll]
      for (int r = 0; r < 2; ++r)
        acc[r][n] = coopMatMulAdd<float, false>(x[r], w, acc[r][n]);
    }
  }
  subgroupSharedBarrier();

  // Quantize. The byte 2 * n + r of the element c of a pixel is its channel 16 * n + c in the row r.
  MatAcc codes = MatAcc(0);
  [unroll]
  for (int r = 0; r < 2; ++r)
  {
    [unroll]
    for (int n = 0; n < 2; ++n)
    {
      for (int e = 0; e < acc[r][n].GetLength(); ++e)
        acc[r][n][e] = clamp(rint(acc[r][n][e]), 0., 255.);
      combineCodes(codes, acc[r][n], n * 2 + r);
    }
  }
  codes.Store<CoopMatMatrixLayout.RowMajor>(embedMid, uint(base), 4);
  subgroupSharedBarrier();

  // Each invocation stores 16 channels of a destination pixel: 4 channels of 2x2 pixels
  for (uint i = lane; i < 64u; i += numLanes)
  {
    const int xd = int(i >> 3);
    const int c = int(i & 7u); // block of 4 channels of the source
    const uint n = uint(c >> 2) * 16u;
    const uint4 a = embedMid[base + xd * 8 + (c & 3)] >> n;     // bytes: rows of the left pixel
    const uint4 b = embedMid[base + xd * 8 + 4 + (c & 3)] >> n; // right pixel
    *(uint4*)codeAddress(dstPtr, H >> 1, W >> 1, y0 >> 1, (x0 >> 1) + xd, c * 16) =
      (a & 0xFFu) | ((b & 0xFFu) << 8) | ((a & 0xFF00u) << 8) | ((b & 0xFF00u) << 16);
  }
}

[shader("compute")]
[numthreads(WG_SIZE, 1, 1)]
void kpEmbed(uint3 groupID : SV_GroupID, uniform EmbedParams p)
{
  // Each subgroup computes 2 rows of 16 pixels
  const int sg = int(getSubgroupID());
  const uint lane = WaveGetLaneIndex();
  const uint numLanes = WaveGetLaneCount();
  const int x0 = int(groupID.x) * 16;
  const int y0 = (int(groupID.y) * NUM_SG + sg) * 2;
  if (y0 >= p.H)
    return;

  [unroll]
  for (int n = 0; n < 4; ++n)
  {
    const HalfB w = HalfB.Load<CoopMatMatrixLayout.RowMajor>((half*)(p.weightA + uint64_t(n) * 512ull), 0, 16);
    const MatF32 bias = MatF32.Load<CoopMatMatrixLayout.RowMajor>((float*)(p.biasA + uint64_t(n) * 1024ull), 0, 16);
    [unroll]
    for (int r = 0; r < 2; ++r)
    {
      // The width is a multiple of 32
      const HalfA x = HalfA.Load<CoopMatMatrixLayout.RowMajor>(
        (half*)(p.src + uint64_t((y0 + r) * p.W + x0) * 32ull), 0, 16);
      storeEmbedHidden(coopMatMulAdd<float, false>(x, w, bias), sg, r, n);
    }
  }
  embedOutput(p.weightB, p.biasB, p.dst, p.H, p.W, sg, x0, y0, lane, numLanes);
}

// -------------------------------------------------------------------------------------------------
// 3x3 convolution
// -------------------------------------------------------------------------------------------------

struct KpConvParams
{
  uint64_t src0;   // u8 activations (half resolution with UPADD)
  uint64_t src1;   // u8 activations (only with UPADD)
  uint64_t weight; // s8 [K / 32][9 taps][N / 16][32 inputs][16 outputs]
  uint64_t scale;  // f32 [N / 16][scale, bias][16 rows][16]
  uint64_t dst;    // u8 activations
  int H;
  int W;
  int C;           // input channels
  int N;           // output channels
};

// Loads 16 channels of an input pixel (zero outside the image)
uint4 loadKpInput(KpConvParams p, int y, int x, int c)
{
  if (y < 0 || y >= p.H || x < 0 || x >= p.W)
    return uint4(0);
#if defined(UPADD)
  const uint4 a = *(uint4*)codeAddress(p.src0, p.H >> 1, p.W >> 1, y >> 1, x >> 1, c);
  const uint4 b = *(uint4*)codeAddress(p.src1, p.H, p.W, y, x, c);
  return addSat(a, b);
#else
  return *(uint4*)codeAddress(p.src0, p.H, p.W, y, x, c);
#endif
}

// The workgroup computes 8 rows x 32 pixels x CONV_NG groups of 32 output channels. Each subgroup computes 2
// rows of a group. The input channels are processed in chunks of 32: the input tile with its halo and the weights
// of a chunk are staged in shared memory, while the invocations load those of the next one into registers.
// (convCoopMat in vk_oidn.slang does this too, but with two buffers for the input.)

#if !defined(CONV_NG)
  #define CONV_NG 1
#endif
static const int KC_SG = NUM_SG * CONV_NG;
static const int KC_TH = 2 * NUM_SG;
static const int KC_TW = 32;
static const int KC_IN_H = KC_TH + 2;
static const int KC_IN_W = KC_TW + 2;
static const int KC_ISTR = 2;                                  // uint4 per pixel
static const int KC_IN_SIZE = KC_IN_H * KC_IN_W * KC_ISTR;
static const int KC_IN_LOADS = KC_IN_H * KC_IN_W * 2;
static const int KC_IN_MAX_LOADS = (KC_IN_LOADS + KC_SG * 32 - 1) / (KC_SG * 32);
static const int KC_NB = 2 * CONV_NG;                          // blocks of 16 output channels
static const int KC_W_LOADS = 9 * KC_NB * 32;                  // [tap][output block][32 inputs]
static const int KC_W_MAX_LOADS = (KC_W_LOADS + KC_SG * 32 - 1) / (KC_SG * 32);

groupshared uint4 kcIn[KC_IN_SIZE];
groupshared uint4 kcW[KC_W_LOADS];

uint4 loadKcInput(KpConvParams p, int k, int i, int y0, int x0)
{
  if (i >= KC_IN_LOADS)
    return uint4(0);
  const int pix = i >> 1;
  const int ty = pix / KC_IN_W;
  const int tx = pix - ty * KC_IN_W;
  return loadKpInput(p, y0 + ty - 1, x0 + tx - 1, k * 32 + (i & 1) * 16);
}

uint4 loadKcWeights(KpConvParams p, int k, int n0, int i)
{
  if (i >= KC_W_LOADS)
    return uint4(0);
  const int tap = (i >> 5) / KC_NB;
  return *(uint4*)(p.weight + uint64_t((k * 9 + tap) * (p.N >> 4) + n0) * 512ull + uint64_t(i - tap * KC_NB * 32) * 16ull);
}

[shader("compute")]
[numthreads(WG_SIZE, 1, 1)]
void kpConv(uint3 groupID : SV_GroupID, uint localIndex : SV_GroupIndex, uniform KpConvParams p)
{
  const int sg = int(getSubgroupID()) & (NUM_SG - 1); // rows
  const int ng = int(getSubgroupID()) / NUM_SG;       // group of output channels
  const uint lane = WaveGetLaneIndex();
  const uint numLanes = WaveGetLaneCount();
  const int x0 = int(groupID.x) * KC_TW;
  const int y0 = int(groupID.y) * KC_TH;
  const int n0 = int(groupID.z) * KC_NB; // first block of 16 output channels
  const int numChunks = p.C >> 5;

  uint4 inPrefetch[KC_IN_MAX_LOADS];
  uint4 wPrefetch[KC_W_MAX_LOADS];
  MatAcc acc[2][2][2]; // [row][16 pixels][16 output channels]
  [unroll]
  for (int r = 0; r < 2; ++r)
    [unroll]
    for (int f = 0; f < 2; ++f)
      [unroll]
      for (int n = 0; n < 2; ++n)
        acc[r][f][n] = MatAcc(0);

  // First chunk
  [unroll]
  for (int j = 0; j < KC_IN_MAX_LOADS; ++j)
    inPrefetch[j] = loadKcInput(p, 0, int(localIndex) + j * int(WG_SIZE), y0, x0);
  [unroll]
  for (int j = 0; j < KC_W_MAX_LOADS; ++j)
    wPrefetch[j] = loadKcWeights(p, 0, n0, int(localIndex) + j * int(WG_SIZE));
  [unroll]
  for (int j = 0; j < KC_IN_MAX_LOADS; ++j)
  {
    const int i = int(localIndex) + j * int(WG_SIZE);
    if (i < KC_IN_LOADS)
      kcIn[i] = inPrefetch[j];
  }
  [unroll]
  for (int j = 0; j < KC_W_MAX_LOADS; ++j)
  {
    const int i = int(localIndex) + j * int(WG_SIZE);
    if (i < KC_W_LOADS)
      kcW[i] = wPrefetch[j];
  }
  GroupMemoryBarrierWithGroupSync();

  for (int k = 0; k < numChunks; ++k)
  {
    // Prefetch the next chunk
    if (k + 1 < numChunks)
    {
      [unroll]
      for (int j = 0; j < KC_IN_MAX_LOADS; ++j)
        inPrefetch[j] = loadKcInput(p, k + 1, int(localIndex) + j * int(WG_SIZE), y0, x0);
      [unroll]
      for (int j = 0; j < KC_W_MAX_LOADS; ++j)
        wPrefetch[j] = loadKcWeights(p, k + 1, n0, int(localIndex) + j * int(WG_SIZE));
    }

    [unroll]
    for (int tap = 0; tap < 9; ++tap)
    {
      const int ky = tap / 3;
      const int kx = tap - ky * 3;

      MatWei w[2];
      [unroll]
      for (int n = 0; n < 2; ++n)
        w[n] = MatWei.Load<CoopMatMatrixLayout.RowMajor>(kcW, uint((tap * KC_NB + ng * 2 + n) * 32), 1);

      [unroll]
      for (int r = 0; r < 2; ++r)
      {
        [unroll]
        for (int f = 0; f < 2; ++f)
        {
          const MatAct a = MatAct.Load<CoopMatMatrixLayout.RowMajor>(
            kcIn, uint(((sg * 2 + r + ky) * KC_IN_W + f * 16 + kx) * KC_ISTR), KC_ISTR);
          [unroll]
          for (int n = 0; n < 2; ++n)
            acc[r][f][n] = coopMatMulAdd<int, false>(a, w[n], acc[r][f][n]);
        }
      }
    }

    GroupMemoryBarrierWithGroupSync();

    if (k + 1 < numChunks)
    {
      [unroll]
      for (int j = 0; j < KC_IN_MAX_LOADS; ++j)
      {
        const int i = int(localIndex) + j * int(WG_SIZE);
        if (i < KC_IN_LOADS)
          kcIn[i] = inPrefetch[j];
      }
      [unroll]
      for (int j = 0; j < KC_W_MAX_LOADS; ++j)
      {
        const int i = int(localIndex) + j * int(WG_SIZE);
        if (i < KC_W_LOADS)
          kcW[i] = wPrefetch[j];
      }
      GroupMemoryBarrierWithGroupSync();
    }
  }

  // Requantize and store, through the shared memory of the weights (64 uint4 per subgroup)
  MatF32 scale[2], bias[2];
  [unroll]
  for (int n = 0; n < 2; ++n)
  {
    const uint64_t s = p.scale + uint64_t(n0 + ng * 2 + n) * 2048ull;
    scale[n] = MatF32.Load<CoopMatMatrixLayout.RowMajor>((float*)s, 0, 16);
    bias[n]  = MatF32.Load<CoopMatMatrixLayout.RowMajor>((float*)(s + 1024ull), 0, 16);
  }
  [unroll]
  for (int r = 0; r < 2; ++r)
  {
    [unroll]
    for (int f = 0; f < 2; ++f)
    {
      [unroll]
      for (int n = 0; n < 2; ++n)
      {
        MatF32 v = MatF32(acc[r][f][n]);
        for (int e = 0; e < v.GetLength(); ++e)
        {
          precise float x = v[e] * scale[n][e];
          x = x + bias[n][e];
          v[e] = clamp(rint(x), 0., 255.);
        }
        MatF16(v).Store<CoopMatMatrixLayout.RowMajor>(kcW, uint((ng * NUM_SG + sg) * 64 + n * 32), 2);
      }
      subgroupSharedBarrier();

      const int y = y0 + sg * 2 + r;
      for (uint i = lane; i < 32u; i += numLanes)
      {
        const int px = int(i >> 1);
        const int n = int(i & 1u);
        const int x = x0 + f * 16 + px;
        const int s = (ng * NUM_SG + sg) * 64 + n * 32 + px * 2;
        if (y < p.H && x < p.W)
          *(uint4*)codeAddress(p.dst, p.H, p.W, y, x, (n0 + ng * 2 + n) * 16) = packCodes(kcW[s], kcW[s + 1]);
      }
      subgroupSharedBarrier();
    }
  }
}

// -------------------------------------------------------------------------------------------------
// 1x1 convolutions
// -------------------------------------------------------------------------------------------------

[vk::constant_id(1)] const uint MLP_C = 128;        // input channels
[vk::constant_id(2)] const bool MLP_EXPAND = true;  // expansion to 2 * MLP_C channels
[vk::constant_id(3)] const bool MLP_PROJECT = true; // projection to MLP_C channels, plus the input
[vk::constant_id(4)] const bool MLP_POOL = false;   // 2x2 max pooling of the output
[vk::constant_id(5)] const uint MLP_FE = 0;         // channels of the feature convolution (0 = none)
[vk::constant_id(8)] const bool MLP_FE_PLANAR = false; // store the first and the last 16 features of all pixels separately

struct KpMlpParams
{
  uint64_t src;        // u8 activations
  uint64_t dst;        // u8 activations (half resolution if pooled)
  uint64_t dstFeat;    // features (double resolution)
  uint64_t expdWeight; // s8 [K / 32][1][N / 16][32 inputs][16 outputs]
  uint64_t expdScale;  // f32 [N / 16][scale, bias][16 rows][16]
  uint64_t projWeight;
  uint64_t projScale;
  uint64_t feWeight;
  uint64_t feScale;
  int H;
  int W;
  float residualScale;
  int C;               // = MLP_C, for the addresses (slangc generates invalid 64-bit specialization constants)
};

// Each subgroup computes all layers of 2 rows x 8 pixels on its own. The expansion is computed in chunks of 32
// channels: each is multiplied by its weights of the next layer and accumulated in registers, so the
// expanded layer is never stored. The weights of a chunk (of the expansion and of the next layer) are staged in
// shared memory for all subgroups, with coalesced loads (loading them as matrices from global memory was
// the main cost of the kernel), double-buffered: there is one barrier per chunk.
static const int ML_PIX  = 16;
static const int ML_TMP  = 0;                              // staging of matrices
static const int ML_CODE = ML_TMP + 128;                   // u8 codes of up to 4 blocks of 16 channels
#if defined(MLP_BOTH)                                      // blocks with a projection and features
static const int ML_OUT  = ML_CODE;                        // all codes of the projection [pixel][8 blocks]: ML_CODE is
                                                           // not used from the projection until the features are accumulated
static const int ML_SIZE = ML_OUT + ML_PIX * 8;
#else
static const int ML_OUT  = 0;
static const int ML_SIZE = ML_CODE + ML_PIX * 4;
#endif

#if !defined(ML_SG)
  #if defined(MLP_BOTH) // subgroups per workgroup
    #define ML_SG 8
  #else
    #define ML_SG 4
  #endif
#endif
groupshared uint4 ml[ML_SG * ML_SIZE];
static int mlBase; // of the subgroup

static const int ML_W_BLOCKS = 16; // weights of a chunk: 8 blocks of the expansion, 8 of the next layer
static const int ML_W_SIZE = ML_W_BLOCKS * 32;
groupshared uint4 mlW[2 * ML_W_SIZE];

static const int MLP_C32 = int(MLP_C) >> 5;
static const int MLP_C16 = int(MLP_C) >> 4;
static const int MLP_FE16 = int(MLP_FE) >> 4;
static const int ML_SELECT = (MLP_C16 & 1) * ML_W_SIZE; // the buffer that the last chunk does not use
static const int MAX_N16 = 8;

// Returns acc * scale + bias of a block of 16 output channels
[ForceInline]
MatF32 scaleMlp(MatAcc acc, uint64_t scale, int n)
{
  const uint64_t s = scale + uint64_t(n) * 2048ull;
  const MatF32 scaleN = MatF32.Load<CoopMatMatrixLayout.RowMajor>((float*)s, 0, 16);
  const MatF32 biasN  = MatF32.Load<CoopMatMatrixLayout.RowMajor>((float*)(s + 1024ull), 0, 16);
  MatF32 v = MatF32(acc);
  for (int e = 0; e < v.GetLength(); ++e)
  {
    precise float x = v[e] * scaleN[e];
    x = x + biasN[e];
    v[e] = x;
  }
  return v;
}

// Loads the i-th uint4 of the weights of the chunk e of the expansion
uint4 loadMlpChunkWeights(KpMlpParams p, int e, int i)
{
  const int b = i >> 5;
  if (b < 8)
  {
    if (b >= MLP_C16)
      return uint4(0);
    return *(uint4*)(p.expdWeight + uint64_t(((b >> 1) * MLP_C16 + e) * 2 + (b & 1)) * 512ull + uint64_t(i & 31) * 16ull);
  }
  const int numN = MLP_PROJECT ? MLP_C16 : MLP_FE16;
  if (b - 8 >= numN)
    return uint4(0);
  return *(uint4*)((MLP_PROJECT ? p.projWeight : p.feWeight) + uint64_t(e * numN + b - 8) * 512ull + uint64_t(i & 31) * 16ull);
}

// Loads 16 channels of a pixel of the subgroup (zero outside the image)
uint4 loadMlpInput(KpMlpParams p, int x0, int y0, int px, int block)
{
  const int y = y0 + (px >> 3);
  const int x = x0 + (px & 7);
  if (y >= p.H || x >= p.W)
    return uint4(0);
  return *(uint4*)codeAddress(p.src, p.H, p.W, y, x, block * 16);
}

// Requantizes the projection, adds the residual (the input a) and stores the output
[ForceInline]
void finishProjection(KpMlpParams p, MatAct a[4], MatAcc acc[MAX_N16], int x0, int y0, uint lane, uint numLanes)
{
  // The byte b of the element c of the matrix q is the channel 64 * q + 16 * b + c
  [unroll]
  for (int q = 0; q < 2; ++q)
  {
    if (q * 4 >= MLP_C16)
      continue;
    MatAcc codes = MatAcc(0);
    [unroll]
    for (int b = 0; b < 4; ++b)
    {
      const int n = q * 4 + b;
      if (n < MLP_C16)
      {
        // A product with ones on the diagonal returns 16 channels of the input as 32-bit integers
        const MatAcc residual = coopMatMulAdd<int, false>(a[n >> 1], MatWei.Load<CoopMatMatrixLayout.RowMajor>(mlW, uint(ML_SELECT + (n & 1) * 32), 1), MatAcc(0));
        MatF32 v = scaleMlp(acc[n], p.projScale, n);
        for (int e = 0; e < v.GetLength(); ++e)
        {
          precise float r = float(residual[e]) * p.residualScale;
          r = v[e] + r;
          v[e] = clamp(rint(r), 0., 255.);
        }
        combineCodes(codes, v, b);
      }
    }
    codes.Store<CoopMatMatrixLayout.RowMajor>(ml, uint(mlBase + ML_TMP + q * 64), 4);
  }
  subgroupSharedBarrier();

  // Each invocation stores 16 channels of a pixel
  for (uint j = lane; j < (MLP_POOL ? 32u : 128u); j += numLanes)
  {
    const int px = int(j >> 3);
    const int n = int(j & 7u);
    if (n >= MLP_C16)
      continue;
    const int s = mlBase + ML_TMP + (n >> 2) * 64 + px * (MLP_POOL ? 8 : 4);
    if (MLP_POOL)
    {
      uint4 m[4]; // maximum of 2x2 pixels
      [unroll]
      for (int k = 0; k < 4; ++k)
        m[k] = maxBytes(maxBytes(ml[s + k], ml[s + k + 4]), maxBytes(ml[s + k + 32], ml[s + k + 36]));
      const int x = (x0 >> 1) + px;
      if (y0 < p.H && x < (p.W >> 1))
        *(uint4*)codeAddress(p.dst, p.H >> 1, p.W >> 1, y0 >> 1, x, n * 16) = extractCodes(m[0], m[1], m[2], m[3], n & 3);
    }
    else
    {
      const uint4 codes = extractCodes(ml[s], ml[s + 1], ml[s + 2], ml[s + 3], n & 3);
    #if defined(MLP_BOTH)
      ml[mlBase + ML_OUT + px * 8 + n] = codes;
    #endif
      const int y = y0 + (px >> 3);
      const int x = x0 + (px & 7);
      if (y < p.H && x < p.W)
        *(uint4*)codeAddress(p.dst, p.H, p.W, y, x, n * 16) = codes;
    }
  }
  subgroupSharedBarrier();
}

// Address of 16 of the 32 features of a pixel (y, x) of the features
uint64_t featureAddress(KpMlpParams p, int y, int x, int part)
{
  const uint64_t pixel = uint64_t(y * (p.W * 2) + x);
  const uint64_t numPixels = uint64_t(p.H * 2 * (p.W * 2));
  return p.dstFeat + (MLP_FE_PLANAR ? (uint64_t(part) * numPixels + pixel) * 16ull : pixel * 32ull + uint64_t(part * 16));
}

// Encodes the features and stores them, 16 of the 32 at a time. The channels are shuffled to 2x2 pixels:
// channel c of the pixel (2 * y + i, 2 * x + j) is channel 4 * c + 2 * i + j. The unused channels are zero.
void finishFeatures(KpMlpParams p, MatAcc acc[MAX_N16], int x0, int y0, uint lane, uint numLanes)
{
  [unroll]
  for (int part = 0; part < 2; ++part)
  {
    if (MLP_FE_PLANAR && part * 4 >= MLP_FE16)
      continue;
    // Combine the codes of 4 blocks of 16 channels: the byte b of the element c is channel 16 * b + c
    MatAcc codes = MatAcc(0);
    [unroll]
    for (int b = 0; b < 4; ++b)
    {
      const int n = part * 4 + b;
      if (n < MLP_FE16)
      {
        MatF32 v = scaleMlp(acc[n], p.feScale, n);
        for (int e = 0; e < v.GetLength(); ++e)
          v[e] = encodeE3M4(v[e]);
        combineCodes(codes, v, b);
      }
    }
    codes.Store<CoopMatMatrixLayout.RowMajor>(ml, uint(mlBase + ML_TMP), 4);
    subgroupSharedBarrier();
    for (uint j = lane; j < 64u; j += numLanes)
    {
      const int px = int(j >> 2);
      const int s = int(j & 3u); // 2 * i + j
      const int y = y0 + (px >> 3);
      const int x = x0 + (px & 7);
      // The feature 4 * b + k is the byte b of the element 4 * k + s
      const int row = mlBase + ML_TMP + px * 4;
      const uint4 v = interleaveQuad(uint4(ml[row][s], ml[row + 1][s], ml[row + 2][s], ml[row + 3][s]));
      if (y < p.H && x < p.W)
        *(uint4*)featureAddress(p, y * 2 + (s >> 1), x * 2 + (s & 1), part) = v;
    }
    subgroupSharedBarrier();
  }
}

[shader("compute")]
[numthreads(WG_SIZE, 1, 1)]
void kpMlp(uint3 groupID : SV_GroupID, uint localIndex : SV_GroupIndex, uniform KpMlpParams p)
{
  const uint lane = WaveGetLaneIndex();
  const uint numLanes = WaveGetLaneCount();
  const int sg = int(getSubgroupID());
  mlBase = sg * ML_SIZE;
  const int x0 = int(groupID.x) * 16 + (sg & 1) * 8; // the workgroup is ML_SG rows x 16 pixels
  const int y0 = int(groupID.y) * ML_SG + (sg >> 1) * 2;

  // Load the input: 64 channels at a time
  MatAct a[4];
  [unroll]
  for (int k0 = 0; k0 < 4; k0 += 2)
  {
    for (uint j = lane; j < 64u; j += numLanes)
    {
      const int block = k0 * 2 + int(j & 3u);
      ml[mlBase + ML_CODE + int(j)] = (block < MLP_C16) ? loadMlpInput(p, x0, y0, int(j >> 2), block) : uint4(0);
    }
    subgroupSharedBarrier();
    a[k0]     = MatAct.Load<CoopMatMatrixLayout.RowMajor>(ml, uint(mlBase + ML_CODE), 4);
    a[k0 + 1] = MatAct.Load<CoopMatMatrixLayout.RowMajor>(ml, uint(mlBase + ML_CODE + 2), 4);
    subgroupSharedBarrier();
  }

  MatAcc acc[MAX_N16]; // of the last layer
  [unroll]
  for (int n = 0; n < MAX_N16; ++n)
    acc[n] = MatAcc(0);

  if (MLP_EXPAND)
  {
    static const int numLoads = ML_W_SIZE / (ML_SG * 32); // per invocation
    uint4 prefetch[numLoads] = {};
    [unroll]
    for (int j = 0; j < numLoads; ++j)
    {
      const int i = int(localIndex) + j * int(WG_SIZE);
      if (i < ML_W_SIZE)
        mlW[i] = loadMlpChunkWeights(p, 0, i);
    }
    GroupMemoryBarrierWithGroupSync();

    for (int e = 0; e < MLP_C16; ++e)
    {
      const int buf = (e & 1) * ML_W_SIZE;

      // Prefetch the weights of the next chunk
      if (e + 1 < MLP_C16)
      {
        [unroll]
        for (int j = 0; j < numLoads; ++j)
        {
          const int i = int(localIndex) + j * int(WG_SIZE);
          prefetch[j] = (i < ML_W_SIZE) ? loadMlpChunkWeights(p, e + 1, i) : uint4(0);
        }
      }

      MatAcc ex[2];
      ex[0] = MatAcc(0);
      ex[1] = MatAcc(0);
      [unroll]
      for (int k = 0; k < 4; ++k)
        if (k < MLP_C32)
          [unroll]
          for (int n = 0; n < 2; ++n)
            ex[n] = coopMatMulAdd<int, false>(a[k], MatWei.Load<CoopMatMatrixLayout.RowMajor>(mlW, uint(buf + (k * 2 + n) * 32), 1), ex[n]);

      [unroll]
      for (int n = 0; n < 2; ++n)
      {
        MatF32 v = scaleMlp(ex[n], p.expdScale, e * 2 + n);
        for (int i = 0; i < v.GetLength(); ++i)
          v[i] = clamp(rint(v[i]), 0., 255.);
        MatF16(v).Store<CoopMatMatrixLayout.RowMajor>(ml, uint(mlBase + ML_TMP + n * 32), 2);
      }
      subgroupSharedBarrier();
      for (uint j = lane; j < 32u; j += numLanes)
      {
        const int s = ML_TMP + int(j & 1u) * 32 + int(j >> 1) * 2;
        ml[mlBase + ML_CODE + int(j)] = packCodes(ml[mlBase + s], ml[mlBase + s + 1]);
      }
      subgroupSharedBarrier();

      const MatAct x = MatAct.Load<CoopMatMatrixLayout.RowMajor>(ml, uint(mlBase + ML_CODE), 2);
      [unroll]
      for (int n = 0; n < MAX_N16; ++n)
        if (n < (MLP_PROJECT ? MLP_C16 : MLP_FE16))
          acc[n] = coopMatMulAdd<int, false>(x, MatWei.Load<CoopMatMatrixLayout.RowMajor>(mlW, uint(buf + (8 + n) * 32), 1), acc[n]);

      // The other buffer is no longer being read
      if (e + 1 < MLP_C16)
      {
        [unroll]
        for (int j = 0; j < numLoads; ++j)
        {
          const int i = int(localIndex) + j * int(WG_SIZE);
          if (i < ML_W_SIZE)
            mlW[(buf ^ ML_W_SIZE) + i] = prefetch[j];
        }
      }
      else if (MLP_PROJECT && localIndex < 64u)
      {
        // Weights that select the input channels [0, 16) or [16, 32), for finishProjection
        const uint o = localIndex & 31u;
        uint4 row = uint4(0);
        if ((o >> 4) == (localIndex >> 5))
          row[(o & 15u) >> 2] = 1u << ((o & 3u) * 8u);
        mlW[ML_SELECT + int(localIndex)] = row;
      }
      GroupMemoryBarrierWithGroupSync();
    }
  }

  // Features that are predicted from the codes of the projection, or of the input without an expansion: load
  // their weights during the projection, then stage them in both buffers: [k][n]
  const bool stagedFeatures = MLP_FE > 0u && (MLP_PROJECT || !MLP_EXPAND);
  static const int numFeatureLoads = 2 * ML_W_SIZE / (ML_SG * 32); // per invocation
  uint4 featurePrefetch[numFeatureLoads] = {};
  if (stagedFeatures)
  {
    [unroll]
    for (int j = 0; j < numFeatureLoads; ++j)
    {
      const int i = int(localIndex) + j * int(WG_SIZE);
      const int block = i >> 5;
      if (i < 2 * ML_W_SIZE && (block >> 3) < MLP_C32 && (block & 7) < MLP_FE16)
        featurePrefetch[j] = *(uint4*)(p.feWeight + uint64_t((block >> 3) * MLP_FE16 + (block & 7)) * 512ull + uint64_t(i & 31) * 16ull);
    }
  }

  if (MLP_PROJECT)
    finishProjection(p, a, acc, x0, y0, lane, numLanes);

  if (stagedFeatures)
  {
    if (MLP_PROJECT) // the weights of finishProjection are no longer being read
      GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (int j = 0; j < numFeatureLoads; ++j)
    {
      const int i = int(localIndex) + j * int(WG_SIZE);
      if (i < 2 * ML_W_SIZE)
        mlW[i] = featurePrefetch[j];
    }
    GroupMemoryBarrierWithGroupSync();
  }

  if (MLP_FE > 0u)
  {
    if (stagedFeatures)
    {
      [unroll]
      for (int n = 0; n < MAX_N16; ++n)
        acc[n] = MatAcc(0);
      [unroll]
      for (int k = 0; k < 4; ++k)
      {
        if (k < MLP_C32)
        {
        #if defined(MLP_BOTH)
          const MatAct x = MatAct.Load<CoopMatMatrixLayout.RowMajor>(ml, uint(mlBase + ML_OUT + k * 2), 8);
        #else
          const MatAct x = a[k];
        #endif
          [unroll]
          for (int n = 0; n < MAX_N16; ++n)
            if (n < MLP_FE16)
              acc[n] = coopMatMulAdd<int, false>(x, MatWei.Load<CoopMatMatrixLayout.RowMajor>(mlW, uint((k * 8 + n) * 32), 1), acc[n]);
        }
      }
    }
    finishFeatures(p, acc, x0, y0, lane, numLanes);
  }
}

// -------------------------------------------------------------------------------------------------
// Color pyramid
// -------------------------------------------------------------------------------------------------

[vk::constant_id(9)] const bool ALPHA = false; // the images have an alpha channel, which is filtered like the color

// Loads a pixel of a level of the pyramid
float4 loadColor(uint64_t ptr, int W, int h, int w)
{
  const uint2 v = *(uint2*)(ptr + uint64_t(h * W + w) * 8ull);
  return float4(unpackHalf2(v.x), unpackHalf2(v.y));
}

void storeColor(uint64_t ptr, int W, int h, int w, float4 v)
{
  *(uint2*)(ptr + uint64_t(h * W + w) * 8ull) = uint2(packHalf2(v.xy), packHalf2(float2(v.z, ALPHA ? v.w : 0.)));
}

// Loads a pixel of the color image, without invalid values
float4 loadNoisyColor(uint64_t ptr, uint hByteStride, uint fmt, int h, int w)
{
  float4 v;
  if (ALPHA)
    v = loadColorInput(ptr, hByteStride, fmt, h, w);
  else
    v = float4(loadInput(IMAGE_COLOR, ptr, hByteStride, fmt, h, w), 0.);
  return clamp(float4(nanToZero(v.xyz), isnan(v.w) ? 0. : v.w), 0., 65504.);
}

struct KpColorParams
{
  uint64_t dst;    // f16 HWC, 4 channels
  uint64_t src;
  uint srcHStride;
  uint srcFmt;
  int dstH;
  int dstW;
  int H;           // size of the image, whose last row and column are repeated
  int W;
};

[shader("compute")]
[numthreads(16, 16, 1)]
void kpColor(uint3 globalID : SV_DispatchThreadID, uniform KpColorParams p)
{
  const int h = int(globalID.y);
  const int w = int(globalID.x);
  if (h >= p.dstH || w >= p.dstW)
    return;
  storeColor(p.dst, p.dstW, h, w, loadNoisyColor(p.src, p.srcHStride, p.srcFmt, min(h, p.H - 1), min(w, p.W - 1)));
}

struct KpDownsampleParams
{
  uint64_t src;
  uint64_t dst;
  int dstH;
  int dstW;
};

[shader("compute")]
[numthreads(16, 16, 1)]
void kpDownsample(uint3 globalID : SV_DispatchThreadID, uniform KpDownsampleParams p)
{
  const int h = int(globalID.y);
  const int w = int(globalID.x);
  if (h >= p.dstH || w >= p.dstW)
    return;
  const int srcW = p.dstW * 2;
  const float4 v = loadColor(p.src, srcW, h * 2, w * 2) + loadColor(p.src, srcW, h * 2, w * 2 + 1) +
                   loadColor(p.src, srcW, h * 2 + 1, w * 2) + loadColor(p.src, srcW, h * 2 + 1, w * 2 + 1);
  storeColor(p.dst, p.dstW, h, w, v * 0.25);
}

// -------------------------------------------------------------------------------------------------
// Filtering with the predicted weights
// -------------------------------------------------------------------------------------------------

[vk::constant_id(6)] const bool FILTER_BLEND = true;   // blend with the coarser output
[vk::constant_id(7)] const bool FILTER_OUTPUT = false; // finest level: store to the output image

#if !defined(FILTER_K)
  #define FILTER_K 5
#endif
static const int FILTER_TAPS = FILTER_K * FILTER_K;
static const int FILTER_PARTS = (FILTER_TAPS + 5 + 15) / 16; // features per pixel / 16

struct KpFilterParams
{
  uint64_t color;    // f16 level
  uint64_t features; // E3M4 codes, 32 per pixel (16 with the 3x3 filter)
  uint64_t coarse;   // f16 filtered coarser level
  uint64_t dst;      // f16 filtered level, or the output image
  uint dstHStride;
  uint dstFmt;
  int H;             // size of the level
  int W;
  int dstH;          // size of the output
  int dstW;
  int flags;         // bit 6: 16-bit float output image (see storeOutput)
  uint64_t history;  // optional f16 copy of the output for the next frame
};

uint getCode(uint4 f[FILTER_PARTS], int i)
{
  return (f[i >> 4][(i >> 2) & 3] >> ((i & 3) * 8)) & 255u;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void kpFilter(uint3 globalID : SV_DispatchThreadID, uniform KpFilterParams p)
{
  const int h = int(globalID.y);
  const int w = int(globalID.x);
  if (h >= p.dstH || w >= p.dstW)
    return;

  uint4 f[FILTER_PARTS];
  [unroll]
  for (int i = 0; i < FILTER_PARTS; ++i)
    f[i] = *(uint4*)(p.features + uint64_t(h * p.W + w) * uint64_t(FILTER_PARTS * 16) + uint64_t(i * 16));

  // Filter, clamped to the edge. The weights are the softmax of the features.
  float maxLogit = decodeE3M4(getCode(f, 0));
  [unroll]
  for (int i = 1; i < FILTER_TAPS; ++i)
    maxLogit = max(maxLogit, decodeE3M4(getCode(f, i)));

  float4 sum = 0.;
  float weightSum = 0.;
  [unroll]
  for (int i = 0; i < FILTER_TAPS; ++i)
  {
    const float weight = exp(decodeE3M4(getCode(f, i)) - maxLogit);
    const int y = clamp(h + i / FILTER_K - FILTER_K / 2, 0, p.H - 1);
    const int x = clamp(w + i % FILTER_K - FILTER_K / 2, 0, p.W - 1);
    sum += loadColor(p.color, p.W, y, x) * weight;
    weightSum += weight;
  }
  float4 v = sum / weightSum;

  if (FILTER_BLEND)
  {
    // 2x2 upsampling of the coarser output
    float4 logits;
    [unroll]
    for (int i = 0; i < 4; ++i)
      logits[i] = decodeE3M4(getCode(f, FILTER_TAPS + i));
    float4 weights = exp(logits - max(max(logits.x, logits.y), max(logits.z, logits.w)));
    weights /= dot(weights, float4(1.));

    const int H2 = p.H >> 1;
    const int W2 = p.W >> 1;
    const int y0 = (h - 1) >> 1; // rounded down
    const int x0 = (w - 1) >> 1;
    float4 up = 0.;
    [unroll]
    for (int i = 0; i < 4; ++i)
      up += loadColor(p.coarse, W2, clamp(y0 + (i >> 1), 0, H2 - 1), clamp(x0 + (i & 1), 0, W2 - 1)) * weights[i];

    const float blend = 1. / (1. + exp(-decodeE3M4(getCode(f, FILTER_TAPS + 4))));
    v += blend * (up - v);
  }

  if (p.history != 0ull)
    storeColor(p.history, p.W, h, w, v);
  if (FILTER_OUTPUT)
  {
    v = max(v, 0.);
    v = float4(roundHalf2(v.xy), roundHalf2(v.zw)); // always rounded to FP16
    if (ALPHA)
      storeColorOutput(p.dst, p.dstHStride, p.dstFmt, h, w, v);
    else
      storeOutput(p.dst, p.dstHStride, p.dstFmt, p.flags, h, w, v.xyz);
  }
  else
    storeColor(p.dst, p.W, h, w, v);
}

// -------------------------------------------------------------------------------------------------
// Fallback without cooperative matrices: one output pixel per invocation
// -------------------------------------------------------------------------------------------------

// Weight of the input channel i and the output channel o of a block
int loadWeight(uint64_t weight, int block, int i, int o)
{
  const int word = *(int*)(weight + uint64_t(block) * 512ull + uint64_t(i * 16 + (o & ~3)));
  return (word << (24 - (o & 3) * 8)) >> 24;
}

float2 loadScale(uint64_t scale, int n)
{
  const uint64_t s = scale + uint64_t(n >> 4) * 2048ull + uint64_t(n & 15) * 4ull;
  return float2(*(float*)s, *(float*)(s + 1024ull));
}

// Computes the codes of the pixel s of a quad: codes[c][s] has the output channels 4 * c to 4 * c + 3
void embedPixelSimple(float x[32], int numInputs, uint64_t weightA, uint64_t biasA, uint64_t weightB, uint64_t biasB,
                      int s, inout uint4 codes[8])
{
  float mid[64];
  for (int o = 0; o < 64; ++o)
  {
    float acc = *(float*)(biasA + uint64_t(o >> 4) * 1024ull + uint64_t(o & 15) * 4ull);
    for (int i = 0; i < numInputs; ++i)
    {
      const float2 wei = unpackHalf2(*(uint*)(weightA + uint64_t((i >> 4) * 4 + (o >> 4)) * 512ull + uint64_t((i & 15) * 32 + ((o & 14) * 2))));
      acc += x[i] * wei[o & 1];
    }
    mid[o] = roundHalf2(float2(max(acc, 0.), 0.)).x;
  }

  for (int o = 0; o < 32; ++o)
  {
    float acc = *(float*)(biasB + uint64_t(o >> 4) * 1024ull + uint64_t(o & 15) * 4ull);
    for (int i = 0; i < 64; ++i)
    {
      const float2 wei = unpackHalf2(*(uint*)(weightB + uint64_t((i >> 4) * 2 + (o >> 4)) * 512ull + uint64_t((i & 15) * 32 + ((o & 14) * 2))));
      acc += mid[i] * wei[o & 1];
    }
    const uint code = uint(clamp(rint(acc), 0., 255.));
    if ((o & 3) == 0)
      codes[o >> 2][s] = 0;
    codes[o >> 2][s] |= code << ((o & 3) * 8);
  }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void kpEmbedSimple(uint3 globalID : SV_DispatchThreadID, uniform EmbedParams p)
{
  const int h = int(globalID.y); // destination pixel
  const int w = int(globalID.x);
  if (h >= (p.H >> 1) || w >= (p.W >> 1))
    return;

  uint4 codes[8] = {}; // [4 channels][2x2 pixels]
  for (int s = 0; s < 4; ++s)
  {
    const uint64_t src = p.src + uint64_t((h * 2 + (s >> 1)) * p.W + w * 2 + (s & 1)) * 32ull;
    float x[32] = {};
    for (int i = 0; i < 8; ++i)
    {
      const float2 v = unpackHalf2(((uint*)src)[i]);
      x[i * 2] = v.x;
      x[i * 2 + 1] = v.y;
    }

    embedPixelSimple(x, 9, p.weightA, p.biasA, p.weightB, p.biasB, s, codes);
  }

  for (int c = 0; c < 8; ++c)
    *(uint4*)codeAddress(p.dst, p.H >> 1, p.W >> 1, h, w, c * 16) = interleaveQuad(codes[c]);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void kpConvSimple(uint3 globalID : SV_DispatchThreadID, uniform KpConvParams p)
{
  const int h = int(globalID.y);
  const int w = int(globalID.x);
  if (h >= p.H || w >= p.W)
    return;

  int acc[16];
  const int n0 = int(globalID.z); // block of 16 output channels
  for (int o = 0; o < 16; ++o)
    acc[o] = 0;
  for (int k = 0; k < (p.C >> 5); ++k)
  {
    for (int tap = 0; tap < 9; ++tap)
    {
      const int block = (k * 9 + tap) * (p.N >> 4) + n0;
      const uint4 x[2] = { loadKpInput(p, h + tap / 3 - 1, w + tap % 3 - 1, k * 32),
                           loadKpInput(p, h + tap / 3 - 1, w + tap % 3 - 1, k * 32 + 16) };
      for (int i = 0; i < 32; ++i)
      {
        const int a = int((x[i >> 4][(i >> 2) & 3] >> ((i & 3) * 8)) & 255u);
        const int4 row = *(int4*)(p.weight + uint64_t(block) * 512ull + uint64_t(i * 16));
        for (int o = 0; o < 16; ++o)
          acc[o] += a * ((row[o >> 2] << (24 - (o & 3) * 8)) >> 24);
      }
    }
  }

  uint4 codes = 0;
  for (int o = 0; o < 16; ++o)
  {
    const float2 s = loadScale(p.scale, n0 * 16 + o);
    codes[o >> 2] |= uint(clamp(rint(requantize(acc[o], s.x, s.y)), 0., 255.)) << ((o & 3) * 8);
  }
  *(uint4*)codeAddress(p.dst, p.H, p.W, h, w, n0 * 16) = codes;
}

// Accumulates an output channel of a 1x1 convolution. 4 inputs per iteration: Mesa's software driver ends a loop when
// the invocation has executed 65535 iterations in total, and the blocks with 128 channels need 65536 products.
int accumulate1x1(uint codes[256], int K, uint64_t weight, int N, int o)
{
  int acc = 0;
  for (int i = 0; i < K; i += 4)
  {
    [ForceUnroll]
    for (int k = 0; k < 4; ++k)
      acc += int(codes[i + k]) * loadWeight(weight, (i >> 5) * (N >> 4) + (o >> 4), (i & 31) + k, o & 15);
  }
  return acc;
}

groupshared uint poolCodes[8 * 8][32];

[shader("compute")]
[numthreads(8, 8, 1)]
void kpMlpSimple(uint3 globalID : SV_DispatchThreadID, uint3 localID : SV_GroupThreadID, uniform KpMlpParams p)
{
  const int h = int(globalID.y);
  const int w = int(globalID.x);
  const bool inside = h < p.H && w < p.W;
  const int C = int(MLP_C);

  uint x[256] = {};   // input of the current layer
  uint res[128] = {}; // input of the block
  if (inside)
  {
    for (int i = 0; i < C; i += 4)
    {
      const uint codes = *(uint*)codeAddress(p.src, p.H, p.W, h, w, i);
      for (int k = 0; k < 4; ++k)
        x[i + k] = res[i + k] = (codes >> (k * 8)) & 255u;
    }
    int K = C;

    if (MLP_EXPAND)
    {
      uint y[256];
      for (int o = 0; o < 2 * C; ++o)
      {
        const float2 s = loadScale(p.expdScale, o);
        y[o] = uint(clamp(rint(requantize(accumulate1x1(x, K, p.expdWeight, 2 * C, o), s.x, s.y)), 0., 255.));
      }
      K = 2 * C;
      for (int i = 0; i < K; ++i)
        x[i] = y[i];
    }

    if (MLP_PROJECT)
    {
      uint y[128];
      for (int o = 0; o < C; ++o)
      {
        const float2 s = loadScale(p.projScale, o);
        precise float r = float(res[o]) * p.residualScale;
        r = requantize(accumulate1x1(x, K, p.projWeight, C, o), s.x, s.y) + r;
        y[o] = uint(clamp(rint(r), 0., 255.));
      }
      K = C;
      for (int i = 0; i < K; ++i)
        x[i] = y[i];

      if (!MLP_POOL)
      {
        for (int i = 0; i < C; i += 4)
          *(uint*)codeAddress(p.dst, p.H, p.W, h, w, i) = x[i] | (x[i + 1] << 8) | (x[i + 2] << 16) | (x[i + 3] << 24);
      }
    }

    if (MLP_FE > 0u)
    {
      uint words[4][8];
      for (int s = 0; s < 4; ++s)
        for (int i = 0; i < 8; ++i)
          words[s][i] = 0;
      for (int o = 0; o < int(MLP_FE); ++o)
      {
        const float2 s = loadScale(p.feScale, o);
        const uint code = uint(encodeE3M4(requantize(accumulate1x1(x, K, p.feWeight, int(MLP_FE), o), s.x, s.y)));
        words[o & 3][o >> 4] |= code << (((o >> 2) & 3) * 8);
      }
      for (int s = 0; s < 4; ++s)
        for (int i = 0; i < 8; ++i)
          if (!MLP_FE_PLANAR || (i & ~3) < MLP_FE16)
            *(uint*)(featureAddress(p, h * 2 + (s >> 1), w * 2 + (s & 1), i >> 2) + uint64_t((i & 3) * 4)) = words[s][i];
    }
  }

  if (MLP_POOL)
  {
    const int l = int(localID.y * 8 + localID.x);
    for (int i = 0; i < C; i += 4)
      poolCodes[l][i >> 2] = inside ? (x[i] | (x[i + 1] << 8) | (x[i + 2] << 16) | (x[i + 3] << 24)) : 0u;
    GroupMemoryBarrierWithGroupSync();
    if (inside && ((h | w) & 1) == 0)
    {
      for (int i = 0; i < (C >> 2); ++i)
        *(uint*)codeAddress(p.dst, p.H >> 1, p.W >> 1, h >> 1, w >> 1, i * 4) =
          maxBytes(maxBytes(poolCodes[l][i], poolCodes[l + 1][i]), maxBytes(poolCodes[l + 8][i], poolCodes[l + 9][i]));
    }
  }
}
