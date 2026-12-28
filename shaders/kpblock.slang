// Copyright 2026 NVIDIA Corporation
// Portions Copyright 2026 Intel Corporation (Open Image Denoise), modified by NVIDIA
// SPDX-License-Identifier: Apache-2.0

// Kernel of the viewport filters that computes a whole block of the network (Slang)
//
// kpBlock does the work of kpConv and kpMlp (see kpunet.slang, which defines the tensors and the quantization), with
// the same results, but the values between the convolutions of a block stay in registers and shared memory. It is
// written for NVIDIA GPUs with subgroups of 32 invocations, where these are the fast ways to use cooperative matrices:
//
// - Loading a matrix from shared memory costs about 1 instruction if the pixels of A are the rows (row-major), and the
//   output channels of B are the rows (column-major). A load from a buffer costs about 30. So everything is written to
//   shared memory first.
//
// - Each invocation reads its own elements of the accumulator directly, instead of storing the matrix and reading it
//   back. Which elements these are is up to the implementation. The observed layout, for the invocation
//   lane = 4 * r + q and its element e = 4 * i + j (i < 2, j < 4) of 16 x 16 matrices, is
//     row    = r + 8 * i
//     column = 2 * q + j % 2 + 8 * (j / 2)
//   kpLayout checks this on the device before the kernel is used (see ContextImpl::cmdCheckMatrixLayout).
//
// - The output channels are permuted in the packed weights (getDirectChannel in viewport_denoiser.cpp) such that the 4
//   elements of a row are the channels 4 * q to 4 * q + 3 of a block of 16: one word of the next layer's input. For
//   the features, they are of the pixel q of 2x2 pixels, so an invocation stores 16 consecutive bytes.
//
// A workgroup of KB_SG subgroups computes 32 x (2 * KB_SG) pixels: a subgroup has 2 rows, as 4 matrices of 16 pixels.
// The matrix m = 2 * i + f has the pixels (2 * c + f, i), 0 <= c < 16, which allows storing and pooling 2x2 pixels
// without exchanging data. The subgroups share the weights, which are streamed (see Weights).
//
// Compile-time options (preprocessor):
//   KB_K, KB_C   input channels, and channels of the block
//   KB_EXPAND    has the 1x1 convolution from C to 2 * C channels
//   KB_PROJECT   has the 1x1 convolution back to C channels, plus the residual
//   KB_POOL      2x2 max pooling of the output
//   KB_FE        channels of the convolution of the features (0 = none)
//   KB_PLANAR    the first and the last 16 features of all pixels are stored separately
//   UPADD        the input is min(upsample(src0) + src1, 255)

#include "kpunet.slang"

struct KpBlockParams
{
  uint64_t src0;
  uint64_t src1;
  uint64_t dst;
  uint64_t dstFeat;
  uint64_t spatWeight; // s8 [N / 16 / KB_CN][K / 32][9 taps][KB_CN][16 outputs][32 inputs]
  uint64_t spatScale;  // f32 [N / 16][q][scale, bias][4 channels]
  uint64_t expdWeight; // s8, for each chunk of 32 channels of the expansion: [C / 32][2][16][32], then [last N / 16][16][32]
  uint64_t expdScale;
  uint64_t lastScale;
  uint64_t feWeight;
  uint64_t feScale;
  int H;
  int W;
  float residualScale;
};

static const int KB_K32 = KB_K / 32;
static const int KB_C32 = KB_C / 32;
static const int KB_C16 = KB_C / 16;
static const int KB_FE16 = KB_FE / 16;

// The input of a workgroup and the weights must fit in 48 KB of shared memory
#if KB_K > 128
  #define KB_SG 1 // subgroups per workgroup
#else
  #define KB_SG 4
#endif
// Blocks of 16 output channels of the 3x3 convolution at a time
#if KB_C % 64 == 0
  #define KB_CN 4
#else
  #define KB_CN 3
#endif
static const int KB_LAST16 = KB_PROJECT != 0 ? KB_C16 : KB_FE16;

static const int KB_GW = 32;                         // pixels per workgroup
static const int KB_GH = 2 * KB_SG;
static const int KB_TW2 = KB_GW / 2 + 1;             // even or odd pixels in a row of the input, which has a border of 1
static const int KB_TH = KB_GH + 2;
static const int KB_ROW = KB_TW2 * 2 * 8;            // words of a row of 32 channels: the even pixels, then the odd ones
static const int KB_TILE = KB_TH * KB_ROW;

// Shared memory (32-bit words)
static const int KB_MAT = 128;                       // matrix of 8-bit integers
// 3x3 convolution: input tile, 2 buffers of weights
static const int KB_IN = 0;
static const int KB_W1 = KB_K32 * KB_TILE;
static const int KB_SIZE1 = KB_W1 + 2 * KB_CN * KB_MAT;
// 1x1 convolutions: codes of the block [subgroup][4 pixel matrices][C32], chunk of the expansion [subgroup][2], 2 buffers of weights
static const int KB_X_SIZE = 4 * KB_C32 * KB_MAT;
static const int KB_Y = KB_SG * KB_X_SIZE;
static const int KB_W2 = KB_Y + KB_SG * 2 * KB_MAT;
static const int KB_SIZE2 = KB_EXPAND != 0 || KB_FE != 0 ? KB_W2 + 16 * KB_MAT : 0;
static const int KB_SIZE = KB_SIZE1 > KB_SIZE2 ? KB_SIZE1 : KB_SIZE2;
groupshared uint kb[KB_SIZE];

static uint lane, q, r; // q = lane & 3, r = lane >> 2
static int li;

[ForceInline] MatWei loadW(int slot) { return MatWei.Load<CoopMatMatrixLayout.ColumnMajor>(kb, uint(slot), 8); }
[ForceInline] MatAct loadA(int s) { return MatAct.Load<CoopMatMatrixLayout.RowMajor>(kb, uint(s), 8); }

// Stream of batches of weight matrices, which the invocations of the workgroup load together. While a batch is used,
// the next one is written to shared memory, and the two after that are being loaded: the latency of the loads is
// hidden, also at the small levels with few workgroups. Reads up to 2 batches past the end of the table.
struct Weights<let N : int> // N: maximum number of matrices per batch
{
  static const int L = (N + KB_SG - 1) / KB_SG; // loads per invocation
  uint4* ptr;
  uint4 next[2][L]; // the next batches, which are being loaded

  // Loads the next batch, of n matrices
  [mutating] [ForceInline] void fetch(int n, int slot = 1)
  {
    [unroll] for (int j = 0; j < L; ++j)
    {
      const int i = li + j * KB_SG * 32;
      if (i < n * 32)
        next[slot][j] = ptr[i];
    }
    ptr = ptr + n * 32;
  }
  // Writes the batch that has been loaded to shared memory
  [mutating] [ForceInline] void stage(int d, int n)
  {
    [unroll] for (int j = 0; j < L; ++j)
    {
      const int i = li + j * KB_SG * 32;
      const uint o = uint(d + i * 4);
      const uint4 v = next[0][j];
      if (i < n * 32)
      {
        kb[o] = v.x; kb[o + 1] = v.y; kb[o + 2] = v.z; kb[o + 3] = v.w;
      }
      next[0][j] = next[1][j];
    }
  }
};

struct Scale { float4 scale; float4 bias; };

Scale loadDirectScale(uint64_t ptr, int n)
{
  const uint64_t s = ptr + uint64_t(uint(n * 128) + q * 32u);
  Scale v;
  v.scale = *(float4*)s;
  v.bias = *(float4*)(s + 16ull);
  return v;
}

[ForceInline]
float4 applyScale(MatAcc acc, int pixel, Scale s)
{
  float4 v;
  [unroll] for (int j = 0; j < 4; ++j) v[j] = float(acc[pixel * 4 + j]);
  v = v * s.scale;
  v = v + s.bias;
  return v;
}

// Rounds to the nearest (even) integers in [0, 255], and packs them: adding 1.5 * 2^23 leaves them in the lowest bits
[ForceInline]
uint packRounded(float4 v)
{
  const uint4 u = asuint(clamp(v, 0., 255.) + 12582912.);
  return (u.x + (u.y << 8) + (u.z << 16) + (u.w << 24)) - 0x8B400000u;
}

uint packBytes(uint4 u) { return u.x | (u.y << 8) | (u.z << 16) | (u.w << 24); }

// Word of the invocation in a matrix of codes at s: 4 channels of the block n of 16, of the pixels r + 8 * i
[ForceInline] uint ownWord(int s, int i, int n) { return uint(s + i * 64 + n * 4) + r * 8 + q; }

[shader("compute")]
[numthreads(WG_SIZE, 1, 1)]
void kpBlock(uint3 groupID : SV_GroupID, uint localIndex : SV_GroupIndex, uniform KpBlockParams p)
{
  lane = WaveGetLaneIndex();
  q = lane & 3u;
  r = lane >> 2;
  const int sg = int(getSubgroupID());
  const int gx = int(groupID.x) * KB_GW;
  const int gy = int(groupID.y) * KB_GH;
  const int xs = sg * KB_X_SIZE;
  li = int(localIndex);

  // Input: 16 channels of all blocks of 32 of a pixel at a time, zero outside the image
  {
    const int H = p.H, W = p.W;
    const uint64_t src0 = p.src0, src1 = p.src1;
    for (int i = li; i < KB_TH * KB_TW2 * 4; i += KB_SG * 32)
    {
      const int half = i & 1;
      const int ty = i / (KB_TW2 * 4);
      const int tx = (i - ty * KB_TW2 * 4) >> 1;
      const int y = gy + ty - 1, x = gx + tx - 1;
      const bool inside = y >= 0 && y < H && x >= 0 && x < W;
      uint4 v[KB_K32];
      [unroll] for (int k = 0; k < KB_K32; ++k)
      {
        v[k] = uint4(0);
        if (inside)
  #if defined(UPADD)
          v[k] = *(uint4*)codeAddress(src0, H >> 1, W >> 1, y >> 1, x >> 1, k * 32 + half * 16);
  #else
          v[k] = *(uint4*)codeAddress(src0, H, W, y, x, k * 32 + half * 16);
  #endif
      }
  #if defined(UPADD)
      uint4 u[KB_K32];
      [unroll] for (int k = 0; k < KB_K32; ++k)
      {
        u[k] = uint4(0);
        if (inside)
          u[k] = *(uint4*)codeAddress(src1, H, W, y, x, k * 32 + half * 16);
      }
      [unroll] for (int k = 0; k < KB_K32; ++k)
        v[k] = addSat(v[k], u[k]);
  #endif
      const int d0 = KB_IN + ty * KB_ROW + ((tx & 1) * KB_TW2 + (tx >> 1)) * 8 + half * 4;
      [unroll] for (int k = 0; k < KB_K32; ++k)
      {
        const int d = d0 + k * KB_TILE;
        kb[d] = v[k].x; kb[d + 1] = v[k].y; kb[d + 2] = v[k].z; kb[d + 3] = v[k].w;
      }
    }
  }
  GroupMemoryBarrierWithGroupSync();

  // 3x3 convolution. The pixel matrix m = 2 * i + f has the pixels (2 * c + f, i), 0 <= c < 16.
  uint codes[4][2][KB_C16]; // codes of the invocation, 4 channels each
  {
    Weights<KB_CN> w;
    w.ptr = (uint4*)p.spatWeight;
    w.fetch(KB_CN, 0);
    w.stage(KB_W1, KB_CN);
    [unroll] for (int i = 0; i < 2; ++i) w.fetch(KB_CN, i);
    GroupMemoryBarrierWithGroupSync();
    int buffer = 0;
    const uint64_t spatScale = p.spatScale;
    [unroll] for (int n0 = 0; n0 < KB_C16; n0 += KB_CN)
    {
      MatAcc acc[4][KB_CN];
      [unroll] for (int m = 0; m < 4; ++m) [unroll] for (int n = 0; n < KB_CN; ++n) acc[m][n] = MatAcc(0);
      for (int k = 0; k < KB_K32; ++k)
      {
        const int base = KB_IN + k * KB_TILE + sg * 2 * KB_ROW;
        [unroll]
        for (int tap = 0; tap < 9; ++tap)
        {
          const int ky = tap / 3;
          const int kx = tap - ky * 3;
          // Meanwhile, the next weights are written to the other buffer
          w.stage(KB_W1 + (buffer ^ 1) * KB_CN * KB_MAT, KB_CN);
          w.fetch(KB_CN);
          MatAct a[4];
          [unroll] for (int m = 0; m < 4; ++m)
          {
            const int tx = (m & 1) + kx;
            a[m] = loadA(base + (ky + (m >> 1)) * KB_ROW + ((tx & 1) * KB_TW2 + (tx >> 1)) * 8);
          }
          [unroll] for (int n = 0; n < KB_CN; ++n)
          {
            const MatWei b = loadW(KB_W1 + (buffer * KB_CN + n) * KB_MAT);
            [unroll] for (int m = 0; m < 4; ++m)
              acc[m][n] = coopMatMulAdd<int, false>(a[m], b, acc[m][n]);
          }
          buffer ^= 1;
          GroupMemoryBarrierWithGroupSync();
        }
      }
      [unroll] for (int n = 0; n < KB_CN; ++n)
      {
        const Scale s = loadDirectScale(spatScale, n0 + n);
        [unroll] for (int m = 0; m < 4; ++m) [unroll] for (int i = 0; i < 2; ++i)
          codes[m][i][n0 + n] = packRounded(applyScale(acc[m][n], i, s));
      }
    }
  }

  const int x0 = gx + int(r) * 2; // of the pixel r of the matrix 0
  const int y0 = gy + sg * 2;
  const int W = p.W, H = p.H;

#if KB_EXPAND || KB_FE
  // The input is no longer being read
  [unroll] for (int m = 0; m < 4; ++m) [unroll] for (int i = 0; i < 2; ++i) [unroll] for (int n = 0; n < KB_C16; ++n)
    kb[ownWord(xs + (m * KB_C32 + (n >> 1)) * KB_MAT, i, n & 1)] = codes[m][i][n];
#endif

#if KB_EXPAND
  // The expansion is computed in chunks of 32 channels, each of which is accumulated in the last layer
  const uint64_t expdScale = p.expdScale, lastScale = p.lastScale;
  static const int NE = KB_C32 * 2;
  static const int WE = KB_W2, WL = KB_W2 + 8 * KB_MAT;
  const int ys = KB_Y + sg * 2 * KB_MAT;
  for (int m0 = 0; m0 < 4; m0 += 2)
  {
    Weights<8> w;
    w.ptr = (uint4*)p.expdWeight;
    w.fetch(NE, 0);
    w.stage(WE, NE);
    [unroll] for (int i = 0; i < 2; ++i) w.fetch(i == 0 ? KB_LAST16 : NE, i);
    MatAcc last[2][KB_LAST16];
    [unroll] for (int m = 0; m < 2; ++m) [unroll] for (int n = 0; n < KB_LAST16; ++n) last[m][n] = MatAcc(0);
    GroupMemoryBarrierWithGroupSync();
    for (int e = 0; e < KB_C16; ++e)
    {
      w.stage(WL, KB_LAST16);
      w.fetch(KB_LAST16);
      Scale es[2];
      [unroll] for (int n = 0; n < 2; ++n) es[n] = loadDirectScale(expdScale, e * 2 + n);
      MatAcc acc[2][2];
      [unroll] for (int m = 0; m < 2; ++m) [unroll] for (int n = 0; n < 2; ++n) acc[m][n] = MatAcc(0);
      [unroll] for (int k = 0; k < KB_C32; ++k)
      {
        MatAct a[2];
        [unroll] for (int m = 0; m < 2; ++m) a[m] = loadA(xs + ((m0 + m) * KB_C32 + k) * KB_MAT);
        [unroll] for (int n = 0; n < 2; ++n)
        {
          const MatWei b = loadW(WE + (k * 2 + n) * KB_MAT);
          [unroll] for (int m = 0; m < 2; ++m) acc[m][n] = coopMatMulAdd<int, false>(a[m], b, acc[m][n]);
        }
      }
      [unroll] for (int n = 0; n < 2; ++n)
      {
        const Scale s = es[n];
        [unroll] for (int m = 0; m < 2; ++m) [unroll] for (int i = 0; i < 2; ++i)
          kb[ownWord(ys + m * KB_MAT, i, n)] = packRounded(applyScale(acc[m][n], i, s));
      }
      GroupMemoryBarrierWithGroupSync();

      w.stage(WE, NE);
      w.fetch(NE);
      MatAct a[2];
      [unroll] for (int m = 0; m < 2; ++m) a[m] = loadA(ys + m * KB_MAT);
      [unroll] for (int n = 0; n < KB_LAST16; ++n)
      {
        const MatWei b = loadW(WL + n * KB_MAT);
        [unroll] for (int m = 0; m < 2; ++m) last[m][n] = coopMatMulAdd<int, false>(a[m], b, last[m][n]);
      }
      GroupMemoryBarrierWithGroupSync();
    }
  #if KB_PROJECT
    [unroll] for (int n = 0; n < KB_C16; ++n)
    {
      const Scale s = loadDirectScale(lastScale, n);
      [unroll] for (int m = 0; m < 2; ++m) [unroll] for (int i = 0; i < 2; ++i)
      {
        const uint d = ownWord(xs + ((m0 + m) * KB_C32 + (n >> 1)) * KB_MAT, i, n & 1);
        float4 res = float4(uint4(reinterpret<uint8_t4>(kb[d]))) * p.residualScale;
        res = applyScale(last[m][n], i, s) + res;
        kb[d] = packRounded(res);
      }
    }
  #else
    [unroll] for (int part = 0; part < KB_LAST16 / 4; ++part)
    {
      MatAcc l[2][4];
      [unroll] for (int m = 0; m < 2; ++m) [unroll] for (int n = 0; n < 4; ++n) l[m][n] = last[m][part * 4 + n];
      storeFeatures<2>(p, l, part, m0, x0, y0, lastScale);
    }
  #endif
    GroupMemoryBarrierWithGroupSync();
  }
#endif

#if KB_EXPAND || KB_FE
  #define KB_CODES(m, i, n) kb[ownWord(xs + ((m) * KB_C32 + ((n) >> 1)) * KB_MAT, i, (n) & 1)]
#else
  #define KB_CODES(m, i, n) codes[m][i][n]
#endif
#if KB_PROJECT || !KB_EXPAND
  [unroll] for (int n = 0; n < KB_C16; ++n)
  #if KB_POOL
    [unroll] for (int i = 0; i < 2; ++i)
    {
      uint v[4];
      [unroll] for (int m = 0; m < 4; ++m) v[m] = KB_CODES(m, i, n);
      const int x = (x0 >> 1) + i * 8;
      if (y0 < H && x < (W >> 1))
        *(uint*)codeAddress(p.dst, H >> 1, W >> 1, y0 >> 1, x, n * 16 + int(q) * 4) = maxBytes(maxBytes(v[0], v[1]), maxBytes(v[2], v[3]));
    }
  #else
    [unroll] for (int m = 0; m < 4; ++m) [unroll] for (int i = 0; i < 2; ++i)
    {
      const int y = y0 + (m >> 1), x = x0 + i * 16 + (m & 1);
      if (y < H && x < W)
        *(uint*)codeAddress(p.dst, H, W, y, x, n * 16 + int(q) * 4) = KB_CODES(m, i, n);
    }
  #endif
#endif

#if KB_FE && (KB_PROJECT || !KB_EXPAND)
  {
    Weights<4> w;
    w.ptr = (uint4*)p.feWeight;
    w.fetch(4, 0);
    w.stage(KB_W2, 4);
    [unroll] for (int i = 0; i < 2; ++i) w.fetch(4, i);
    GroupMemoryBarrierWithGroupSync();
    int buffer = 0;
    for (int part = 0; part < KB_FE16 / 4; ++part)
    {
      MatAcc acc[4][4];
      [unroll] for (int m = 0; m < 4; ++m) [unroll] for (int n = 0; n < 4; ++n) acc[m][n] = MatAcc(0);
      [unroll] for (int k = 0; k < KB_C32; ++k)
      {
        w.stage(KB_W2 + (buffer ^ 1) * 4 * KB_MAT, 4);
        w.fetch(4);
        MatAct a[4];
        [unroll] for (int m = 0; m < 4; ++m) a[m] = loadA(xs + (m * KB_C32 + k) * KB_MAT);
        [unroll] for (int n = 0; n < 4; ++n)
        {
          const MatWei b = loadW(KB_W2 + (buffer * 4 + n) * KB_MAT);
          [unroll] for (int m = 0; m < 4; ++m) acc[m][n] = coopMatMulAdd<int, false>(a[m], b, acc[m][n]);
        }
        buffer ^= 1;
        GroupMemoryBarrierWithGroupSync();
      }
      storeFeatures<4>(p, acc, part, 0, x0, y0, p.feScale);
    }
  }
#endif
}

// Encodes and stores 16 features of the invocation for the matrices [m0, m0 + M): those of the pixel q of 2x2 pixels
[ForceInline]
void storeFeatures<let M : int>(KpBlockParams p, MatAcc acc[M][4], int part, int m0, int x0, int y0, uint64_t scale)
{
  Scale s[4];
  [unroll] for (int n = 0; n < 4; ++n) s[n] = loadDirectScale(scale, part * 4 + n);
  const int W2 = p.W * 2;
  [unroll] for (int m = 0; m < M; ++m) [unroll] for (int i = 0; i < 2; ++i)
  {
    uint4 v;
    [unroll] for (int n = 0; n < 4; ++n)
    {
      const float4 t = applyScale(acc[m][n], i, s[n]);
      v[n] = packBytes(uint4(float4(encodeE3M4(t.x), encodeE3M4(t.y), encodeE3M4(t.z), encodeE3M4(t.w))));
    }
    const int y = y0 + ((m0 + m) >> 1), x = x0 + i * 16 + ((m0 + m) & 1);
    const uint64_t pixel = uint64_t((y * 2 + int(q >> 1)) * W2 + x * 2 + int(q & 1u));
#if defined(KB_PLANAR)
    const uint64_t offset = (uint64_t(part) * uint64_t(p.H * 2 * W2) + pixel) * 16ull;
#else
    const uint64_t offset = pixel * 32ull + uint64_t(part * 16);
#endif
    if (y < p.H && x < p.W)
      *(uint4*)(p.dstFeat + offset) = v;
  }
}

// -------------------------------------------------------------------------------------------------
// Check of the layout of the matrices
// -------------------------------------------------------------------------------------------------

typealias LayoutF16 = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;

struct KpLayoutParams
{
  uint* result; // ContextImpl::MatrixLayout: 1 = as expected, 2 = different
};

groupshared int layoutInt[256];
groupshared float layoutFloat[256];
groupshared half layoutHalf[256];

[shader("compute")]
[numthreads(WG_SIZE, 1, 1)]
void kpLayout(uint localIndex : SV_GroupIndex, uniform KpLayoutParams p)
{
  // The value of an element is its position
  for (uint i = localIndex; i < 256; i += WG_SIZE)
  {
    layoutInt[i] = int(i);
    layoutFloat[i] = float(i);
    layoutHalf[i] = half(i);
  }
  GroupMemoryBarrierWithGroupSync();
  const MatAcc a = MatAcc.Load<CoopMatMatrixLayout.RowMajor>(layoutInt, 0, 16);
  const MatF32 b = MatF32.Load<CoopMatMatrixLayout.RowMajor>(layoutFloat, 0, 16);
  const LayoutF16 c = LayoutF16.Load<CoopMatMatrixLayout.RowMajor>(layoutHalf, 0, 16);

  const uint lane = WaveGetLaneIndex();
  const int q = int(lane & 3u), r = int(lane >> 2);
  bool ok = WaveGetLaneCount() == 32 && a.GetLength() == 8 && b.GetLength() == 8 && c.GetLength() == 8;
  if (ok)
  {
    for (int e = 0; e < 8; ++e)
    {
      const int position = (r + 8 * (e >> 2)) * 16 + 2 * q + (e & 1) + 8 * ((e >> 1) & 1);
      ok = ok && a[e] == position && b[e] == float(position) && c[e] == half(position);
    }
  }
  ok = WaveActiveAllTrue(ok);
  if (localIndex == 0)
    *p.result = ok ? 1 : 2;
}
