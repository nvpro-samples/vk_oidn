#!/usr/bin/env python3
# Copyright 2026 NVIDIA Corporation
# Portions Copyright 2026 Intel Corporation (Open Image Denoise), modified by NVIDIA
# SPDX-License-Identifier: Apache-2.0

"""CPU reference of the viewport filters of Open Image Denoise 3.0: RTViewportSpatialDenoise and
RTViewportTemporalDenoiseUpscale.

Open Image Denoise 3.0.0-alpha runs only on Intel GPUs with XMX, so its output cannot be generated on
other machines. This script is a NumPy implementation of the same inference, written from its SYCL
kernels, which reads the original weights (.tza): the integer arithmetic (u8 activations x s8 weights
-> s32), the requantization and the FP16 rounding points are reproduced exactly. It is the reference
of the vk_oidn implementation.

usage: kpunet_reference.py weights.tza --hdr color.pfm --alb albedo.pfm --nrm normal.pfm -o out.pfm
                           [--alpha alpha.pfm] [--exposure e] [--half] [--dump dir]
       kpunet_reference.py weights.tza --sequence dir -o out_dir [--size W H] [--alpha] [--half] [--frames n]

--dump writes the intermediate tensors to dir/<name>.npy (CHW), named like the tensors of vk_oidn.
--sequence denoises the frames of a directory written by gen_sequence.py with the temporal filter,
upscaling them to --size (by default the size of the frames).
--alpha also denoises an alpha channel, to <output>_alpha.pfm.
--half rounds the images to 16-bit floats, except the depth and the motion.
Requires NumPy."""

import argparse
import os
import struct
import time
import numpy as np

f16, f32, f64 = np.float16, np.float32, np.float64
HALF_MAX = f32(65504)
FLOAT_MAX = np.finfo(f32).max

# --------------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------------

def read_tza(path):
  """Returns the tensors of a weights file as {name: array}."""
  types = {'f': f32, 'h': f16, 'b': np.int8, 'B': np.uint8}
  with open(path, 'rb') as f:
    data = f.read()
  magic, major, _, pos = struct.unpack_from('<HBBQ', data, 0)
  if magic != 0x41D7 or major != 3:
    raise ValueError('unsupported weights file: ' + path)
  count, = struct.unpack_from('<I', data, pos)
  pos += 4
  tensors = {}
  for _ in range(count):
    length, = struct.unpack_from('<H', data, pos)
    name = data[pos + 2 : pos + 2 + length].decode()
    pos += 2 + length
    ndims = data[pos]
    dims = struct.unpack_from('<%dI' % ndims, data, pos + 1)
    pos += 1 + 4 * ndims + ndims # the layout is not needed
    dtype, compression = chr(data[pos]), data[pos + 1]
    offset, _ = struct.unpack_from('<QQ', data, pos + 2)
    pos += 18
    if compression != 0:
      raise ValueError('compressed weights are not supported')
    tensors[name] = np.frombuffer(data, types[dtype], int(np.prod(dims)), offset).reshape(dims)
  return tensors

def read_pfm(path):
  """Returns an image with 1 or 3 channels as a (C, H, W) array."""
  with open(path, 'rb') as f:
    c = {b'PF': 3, b'Pf': 1}[f.readline().strip()]
    w, h = map(int, f.readline().split())
    scale = float(f.readline())
    data = np.frombuffer(f.read(), '<f4' if scale < 0 else '>f4', w * h * c)
  return data.reshape(h, w, c)[::-1].transpose(2, 0, 1).astype(f32)

def write_pfm(path, image):
  c, h, w = image.shape
  with open(path, 'wb') as f:
    f.write(b'%s\n%d %d\n-1.0\n' % (b'PF' if c == 3 else b'Pf', w, h))
    f.write(image.transpose(1, 2, 0)[::-1].astype('<f4').tobytes())

# --------------------------------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------------------------------

def nan_to_zero(x):
  return np.where(np.isnan(x), f32(0), x).astype(f32)

def pu_forward(y):
  """Transfer function (core/color.h)."""
  y = y.astype(f64)
  linear = 1.41283765e+03 * y
  power  = 1.64593172e+00 * np.power(np.maximum(y, 0), 4.31384981e-01) - 2.94139609e-03
  log    = 1.92653254e-01 * np.log(y + 6.26026094e-03) + 9.98620152e-01
  return np.where(y <= 1.57945760e-06, linear, np.where(y <= 3.22087631e-02, power, log)).astype(f32)

def encode_color(color, exposure):
  """Network input of a color."""
  return pu_forward(np.clip(nan_to_zero(color * f32(exposure)), 0, FLOAT_MAX)) * (f32(1) / pu_forward(HALF_MAX))

def encode_normal(normal):
  return np.clip(nan_to_zero(normal), -1, 1) * f32(0.5) + f32(0.5)

def get_autoexposure(color, prev=None):
  """Exposure from the geometric mean of the luminance of bins of at most 16x16 pixels, smoothed with the
  exposure of the previous frame."""
  c = np.clip(nan_to_zero(color), 0, FLOAT_MAX).astype(f64)
  lum = 0.212671 * c[0] + 0.715160 * c[1] + 0.072169 * c[2]
  H, W = lum.shape
  bins_h, bins_w = (H + 15) // 16, (W + 15) // 16
  rows = [i * H // bins_h for i in range(bins_h + 1)]
  cols = [j * W // bins_w for j in range(bins_w + 1)]
  with np.errstate(over='ignore'):
    sums = np.add.reduceat(np.add.reduceat(lum, rows[:-1], axis=0), cols[:-1], axis=1).astype(f32) # may be infinite
    bins = sums.astype(f64) / np.outer(np.diff(rows), np.diff(cols))
    bins = bins[bins > 1e-8]
    exposure = f32(0.18 / 2. ** np.mean(np.log2(bins))) if bins.size else f32(0)
  if not 0 < exposure <= FLOAT_MAX: # no valid estimate
    exposure = f32(1 if prev is None else prev)
  return exposure if prev is None else f32(1. / (0.05 / exposure + 0.95 / prev))

# --------------------------------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------------------------------

def accumulate(x, weight):
  """s32 accumulators of a 'same' convolution with zero padding. float64 products are exact."""
  C, H, W = x.shape
  O, _, K, _ = weight.shape
  P = K // 2
  padded = np.zeros((C, H + 2 * P, W + 2 * P), f32)
  padded[:, P : P + H, P : P + W] = x
  acc = np.zeros((O, H * W), f64)
  for kh in range(K):
    for kw in range(K):
      tap = padded[:, kh : kh + H, kw : kw + W].reshape(C, -1).astype(f64)
      acc += weight[:, :, kh, kw].astype(f64) @ tap
  return acc.reshape(O, H, W).astype(np.int32)

def e3m4_encode(v):
  """8-bit floating-point codes of values in units of the smallest step (1/32)."""
  mag = np.minimum(np.abs(v).astype(f64), 1984)
  shift = sum((mag >= (16 << (e - 1))).astype(np.int64) for e in range(2, 8))
  code = (shift << 4) + np.rint(mag / (1 << shift)).astype(np.int64)
  return np.where(np.signbit(v), code + 128, code).astype(np.uint8)

def e3m4_decode(code):
  c = code.astype(np.int64)
  e, m = (c >> 4) & 7, c & 15
  mag = np.where(e > 0, (16 + m) << np.maximum(e - 1, 0), m).astype(f32) / f32(32)
  return np.where(c >= 128, -mag, mag).astype(f32)

def pixel_unshuffle(x):
  C, H, W = x.shape
  return x.reshape(C, H // 2, 2, W // 2, 2).transpose(0, 2, 4, 1, 3).reshape(C * 4, H // 2, W // 2)

def pixel_shuffle(x):
  C, H, W = x.shape
  return x.reshape(C // 4, 2, 2, H, W).transpose(0, 3, 1, 4, 2).reshape(C // 4, 2 * H, 2 * W)

def max_pool(x):
  C, H, W = x.shape
  return x.reshape(C, H // 2, 2, W // 2, 2).max(axis=(2, 4))

def upsample_add(x, skip):
  up = x.repeat(2, axis=1).repeat(2, axis=2)
  return np.minimum(up.astype(np.int32) + skip, 255).astype(np.uint8)

class Network:
  def __init__(self, tensors):
    self.t = tensors
    self.out = {} # all intermediate tensors

  def scaled(self, x, name):
    t = self.t
    acc = accumulate(x, t[name + '.weight']).astype(f32)
    return acc * t[name + '.scale'][:, None, None] + t[name + '.bias'][:, None, None]

  def conv(self, x, name, residual=None):
    v = self.scaled(x, name)
    if residual is not None:
      v = v + residual.astype(f32) * self.t[name + '.residual_scale'][0]
    return np.clip(np.rint(v), 0, 255).astype(np.uint8) # round to nearest even; also the ReLU

  def features(self, x, block, level):
    codes = pixel_shuffle(e3m4_encode(self.scaled(x, block + '.fe_conv')))
    self.out['feat%d' % level] = codes
    return e3m4_decode(codes)

  def embed(self, x):
    t = self.t
    C, H, W = x.shape
    x = x.reshape(C, -1).astype(f64)
    mid = t['embed.conv_a.weight'][:, :, 0, 0].astype(f64) @ x + t['embed.conv_a.bias'][:, None]
    mid = np.maximum(mid, 0).astype(f32).astype(f16).astype(f64)
    y = (t['embed.conv_b.weight'][:, :, 0, 0].astype(f64) @ mid + t['embed.conv_b.bias'][:, None]).astype(f32)
    y = np.clip(np.rint(y), 0, 255).astype(np.uint8)
    return pixel_unshuffle(y.reshape(-1, H, W))

  def mlp(self, x, block):
    spat = self.out[block + '.spat'] = self.conv(x, block + '.spat_conv')
    expd = self.conv(spat, block + '.expd_conv')
    return self.conv(expd, block + '.proj_conv', residual=spat)

  def forward(self, x):
    o = self.out
    o['embed'] = self.embed(x)
    o['enc0'] = max_pool(self.mlp(o['embed'], 'enc0'))
    o['enc1'] = max_pool(self.mlp(o['enc0'], 'enc1'))
    o['enc2'] = max_pool(self.mlp(o['enc1'], 'enc2'))
    o['enc3'] = max_pool(self.mlp(o['enc2'], 'enc3'))
    o['enc4a'] = self.conv(o['enc3'], 'enc4a.spat_conv')
    o['enc4b'] = self.conv(o['enc4a'], 'enc4b.spat_conv')
    feat = [None] * 5
    feat[4] = self.features(o['enc4b'], 'enc4b', 4)
    up = o['enc4b']
    for level, skip in ((3, 'enc2'), (2, 'enc1'), (1, 'enc0')):
      block = 'dec%d' % level
      up = o[block] = self.mlp(upsample_add(up, o[skip]), block)
      feat[level] = self.features(up, block, level)
    # The finest block has no projection: its feature head reads the expansion
    o['dec0.spat'] = self.conv(upsample_add(up, o['embed']), 'dec0.spat_conv')
    feat[0] = self.features(self.conv(o['dec0.spat'], 'dec0.expd_conv'), 'dec0', 0)
    return feat

# --------------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------------

def softmax(x):
  e = np.exp((x - x.max(axis=0)).astype(f64))
  return (e / e.sum(axis=0)).astype(f32)

def sigmoid(x):
  return (1. / (1. + np.exp(-x.astype(f64)))).astype(f32)

def filter_level(image, logits, K):
  """Filters an image with a predicted K x K kernel per pixel, clamped to the edge."""
  C, H, W = image.shape
  taps = softmax(logits)
  P = K // 2
  padded = np.pad(image.astype(f32), ((0, 0), (P, P), (P, P)), mode='edge')
  out = np.zeros((C, H, W), f32)
  for kh in range(K):
    for kw in range(K):
      out += padded[:, kh : kh + H, kw : kw + W] * taps[kh * K + kw]
  return out

def upsample_level(coarse, logits):
  """Upsamples an image by 2x with a predicted 2 x 2 kernel per pixel, clamped to the edge."""
  C, H, W = coarse.shape
  taps = softmax(logits)
  h, w = (np.arange(2 * H) - 1) // 2, (np.arange(2 * W) - 1) // 2
  out = np.zeros((C, 2 * H, 2 * W), f32)
  for j in range(2):
    for i in range(2):
      rows, cols = np.clip(h + j, 0, H - 1), np.clip(w + i, 0, W - 1)
      out += coarse.astype(f32)[:, rows[:, None], cols[None, :]] * taps[2 * j + i]
  return out

def denoise(tensors, color, albedo, normal, exposure=None):
  """Returns the denoised image and all intermediate tensors. The color may have an alpha channel."""
  K = 5
  _, H, W = color.shape
  padded_h, padded_w = (H + 31) // 32 * 32, max((W + 31) // 32 * 32, 64)
  if exposure is None:
    exposure = get_autoexposure(color)

  # The network input is zero outside the image
  x = np.zeros((9, padded_h, padded_w), f32)
  x[0:3, :H, :W] = encode_color(color[:3], exposure)
  x[3:6, :H, :W] = np.clip(nan_to_zero(albedo), 0, 1)
  x[6:9, :H, :W] = encode_normal(normal)

  network = Network(tensors)
  feat = network.forward(x.astype(f16))
  out = network.out
  out['exposure'] = np.array([exposure], f32)
  out['input'] = x.astype(f16)

  # Pyramid of the linear color, which is repeated outside the image
  level = np.clip(nan_to_zero(color), 0, HALF_MAX)
  level = np.pad(level, ((0, 0), (0, padded_h - H), (0, padded_w - W)), mode='edge').astype(f16)
  result = filter_pyramid(level, feat, K, out)
  return np.maximum(result[:, :H, :W], 0).astype(f16).astype(f32), out

def filter_pyramid(level, feat, K, out):
  """Filters the pyramid of an image. Returns the FP32 output."""
  pyramid = [level]
  for _ in range(4):
    a = pyramid[-1].astype(f32)
    a = a[:, 0::2, 0::2] + a[:, 0::2, 1::2] + a[:, 1::2, 0::2] + a[:, 1::2, 1::2]
    pyramid.append((a * f32(0.25)).astype(f16))
  for i in range(5):
    out['color%d' % i] = pyramid[i]

  # From coarse to fine: filter the level and blend it with the upsampled coarser output
  result = out['out4'] = filter_level(pyramid[4], feat[4], K).astype(f16)
  for i in (3, 2, 1, 0):
    filtered = filter_level(pyramid[i], feat[i][: K * K], K)
    upsampled = upsample_level(result, feat[i][K * K : K * K + 4])
    result = filtered + sigmoid(feat[i][K * K + 4]) * (upsampled - filtered)
    if i > 0:
      result = out['out%d' % i] = result.astype(f16)
  return result

# --------------------------------------------------------------------------------------------------
# Temporal filter
# --------------------------------------------------------------------------------------------------

AOVS = ('color', 'albedo', 'specular', 'normal', 'roughness', 'depth', 'motion')

def linear_depth(depth, projection=None):
  """Depth (1, H, W) without invalid values. The projection of a hardware depth is (m22, m32)."""
  z = depth.astype(f32)
  with np.errstate(all='ignore'):
    if projection is not None:
      z = np.where(np.isnan(z), FLOAT_MAX, projection[1] / (np.clip(z, 0, 1) - projection[0])).astype(f32)
    return np.where((z > 0) & (z < FLOAT_MAX), z, FLOAT_MAX).astype(f32)

def get_projection(near, far, inverted):
  """Coefficients of the conversion of hardware depth: depth = m32 / (hardware depth - m22)"""
  near, far = f32(near), f32(far)
  m22, m32 = (f32(0), near) if np.isinf(far) else (near / (near - far), near * far / (far - near))
  return (m22, m32) if inverted else (f32(1) - m22, -m32)

def get_motion(motion, scale):
  """2D motion in pixels of the input, without invalid values"""
  scaled = motion[:2].astype(f32) * np.asarray(scale, f32)[:, None, None]
  return np.clip(nan_to_zero(scaled), -HALF_MAX, HALF_MAX)

def disocclusion(depth, motion, delta, prev_depth, jitter, prev_jitter, threshold):
  """Returns [dilated motion (2), validity of the history, slope of the depth] and the dilated depth."""
  _, H, W = depth.shape
  y, x = np.mgrid[0:H, 0:W]
  z = depth[0]
  with np.errstate(over='ignore'):
    z_prev = z + np.clip(nan_to_zero(delta), -FLOAT_MAX, FLOAT_MAX)[0] # depth in the previous view
  dilated, dilated_prev, m = z.copy(), z_prev.copy(), motion.copy()
  for j, i in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
    r, c = np.clip(y + j, 0, H - 1), np.clip(x + i, 0, W - 1)
    closer = z[r, c] < dilated
    dilated = np.where(closer, z[r, c], dilated)
    m = np.where(closer, motion[:, r, c], m)
    dilated_prev = np.minimum(dilated_prev, z_prev[r, c])
  dilated_prev = np.minimum(dilated_prev, FLOAT_MAX)
  slope = (z - dilated) / z

  # Compare with the previous depth: bilinear interpolation of the results of the comparisons
  offset = np.asarray(prev_jitter, f32) - np.asarray(jitter, f32)
  xp, yp = x.astype(f32) + (m[0] + offset[0]), y.astype(f32) + (m[1] + offset[1])
  x0, y0 = np.floor(xp), np.floor(yp)
  fx, fy = xp - x0, yp - y0
  valid = np.zeros((H, W), f32)
  for j in range(2):
    for i in range(2):
      r, c = y0.astype(np.int64) + j, x0.astype(np.int64) + i
      inside = (r >= 0) & (r < H) & (c >= 0) & (c < W)
      d = prev_depth[0, np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)]
      with np.errstate(over='ignore'):
        same = np.abs((dilated_prev - d) / np.maximum(d, f32(1e-7))) < f32(threshold)
      valid += (same & inside) * ((fx if i else 1 - fx) * (fy if j else 1 - fy))
  return np.stack([m[0], m[1], np.maximum(valid, 0), slope]).astype(f16), dilated[None]

def source_position(size, input_size, jitter):
  """Positions of the output pixels in the input image, in pixels: row, column"""
  return [(np.arange(o, dtype=f32) + f32(0.5)) * (f32(i) / f32(o)) + f32(j)
          for o, i, j in zip(size, input_size, (jitter[1], jitter[0]))]

def catmull_rom(t):
  return [t * (f32(-0.5) + t * (f32(1) - f32(0.5) * t)),
          f32(1) + t * t * (f32(-2.5) + f32(1.5) * t),
          t * (f32(0.5) + t * (f32(2) - f32(1.5) * t)),
          t * t * (f32(-0.5) + f32(0.5) * t)]

def warp_history(image, motion):
  """Warps an image with Catmull-Rom interpolation, clamped to the range of the 2x2 nearest pixels. The
  pixels outside the image are zero."""
  C, H, W = image.shape
  image = image.astype(f32)
  y, x = np.mgrid[0:H, 0:W].astype(f32)
  xp, yp = x + motion[0], y + motion[1]
  x0, y0 = np.floor(xp), np.floor(yp)
  wx, wy = catmull_rom(xp - x0), catmull_rom(yp - y0)
  x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
  out = np.zeros((C, H, W), f32)
  lo, hi = np.full_like(out, np.inf), np.full_like(out, -np.inf)
  for j in range(4):
    for i in range(4):
      r, c = y0 + j - 1, x0 + i - 1
      inside = (r >= 0) & (r < H) & (c >= 0) & (c < W)
      tap = image[:, np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)] * inside
      out += tap * (wx[i] * wy[j])
      if i in (1, 2) and j in (1, 2):
        lo, hi = np.minimum(lo, tap), np.maximum(hi, tap)
  return np.minimum(np.maximum(out, lo), hi)

def temporal_input(frame, exposure, motion, guide, history, hidden, jitter, size):
  """Input of the network (26, H, W), and the warped history."""
  input_size = frame['color'].shape[1:]
  rows, cols = source_position(size, input_size, jitter)
  r = np.clip(np.floor(rows).astype(np.int64), 0, input_size[0] - 1)[:, None]
  c = np.clip(np.floor(cols).astype(np.int64), 0, input_size[1] - 1)[None, :]
  upscale = np.array([f32(1) / (f32(i) / f32(o)) for o, i in zip(size[::-1], input_size[::-1])], f32)[:, None, None]

  # The history follows the dilated motion
  dilated_motion = guide[:2].astype(f32)[:, r, c] * upscale
  warped, warped_hidden = warp_history(history, dilated_motion), warp_history(hidden, dilated_motion)

  raw = motion[:, r, c] * upscale
  speed = np.sqrt(raw[0] * raw[0] + raw[1] * raw[1])
  x = np.zeros((26,) + tuple(size), f32)
  x[0:3] = encode_color(frame['color'][:3], exposure)[:, r, c]
  x[3:6] = np.clip(nan_to_zero(frame['albedo']), 0, 1)[:, r, c]
  x[6:9] = np.clip(nan_to_zero(frame['specular']), 0, 1)[:, r, c]
  x[9:12] = encode_normal(frame['normal'])[:, r, c]
  x[12] = np.clip(nan_to_zero(frame['roughness'][0]), 0, 1)[r, c]
  x[13:15] = guide[2:4][:, r, c]
  x[15] = (cols - np.floor(cols))[None, :]
  x[16] = (rows - np.floor(rows))[:, None]
  x[17] = np.clip(speed, 0, 1)
  x[18] = np.clip(speed * f32(1 / 64), 0, 1)
  x[19:22] = encode_color(warped[:3], exposure)
  x[22:26] = warped_hidden
  return x.astype(f16), warped.astype(f16), warped_hidden.astype(f16)

def temporal_color(color, feat, warped, warped_hidden, jitter, accum_scale):
  """Finest level of the pyramid without padding, and the new hidden state. The features are those of the
  finest level (30, H, W) without padding: 0-13 output filter, 14-17 hidden state, 18 weight of the previous
  hidden state, 19 gate of the history, 20-28 3x3 resampling filter, 29 weight of the previous output."""
  _, H, W = feat.shape
  gate = sigmoid(feat[19])
  new = sigmoid(feat[14:18])
  hidden = new + sigmoid(feat[18]) * gate * f32(accum_scale) * (warped_hidden.astype(f32) - new)

  input_size = color.shape[1:]
  rows, cols = source_position((H, W), input_size, jitter)
  color = np.clip(nan_to_zero(color), 0, HALF_MAX)
  taps = softmax(feat[20:29])
  v = np.zeros((len(color), H, W), f32)
  for j in range(3):
    for i in range(3):
      r = np.clip(np.floor(rows).astype(np.int64) + j - 1, 0, input_size[0] - 1)[:, None]
      c = np.clip(np.floor(cols).astype(np.int64) + i - 1, 0, input_size[1] - 1)[None, :]
      v += color[:, r, c] * taps[3 * j + i]
  v = v + sigmoid(feat[29]) * gate * f32(accum_scale) * (warped.astype(f32) - v)
  return v.astype(f16), hidden.astype(f16)

def sanitize_jitter(jitter):
  return [f32(0 if np.isnan(j) else np.clip(j, -0.5, 0.5)) for j in jitter]

class TemporalDenoiser:
  """Denoises and upscales a sequence. All images are (C, H, W) arrays, the sizes are (H, W)."""

  def __init__(self, tensors, input_size, size, channels=3):
    self.tensors = tensors
    self.channels = channels # of the color
    self.input_size, self.size = tuple(input_size), tuple(size)
    self.padded = (size[0] + 31) // 32 * 32, max((size[1] + 31) // 32 * 32, 64)
    self.reset()

  def reset(self):
    self.first = True
    self.history = np.zeros((self.channels,) + self.size, f16)
    self.hidden = np.zeros((4,) + self.size, f16)
    self.prev_depth = np.zeros((1,) + self.input_size, f32)
    self.prev_jitter = (0., 0.)
    self.prev_exposure = None

  def denoise(self, frame, jitter=(0., 0.), exposure=None, motion_scale=(1., 1.), projection=None):
    """Denoises the next frame, a dictionary with the AOVS. Returns the output and all intermediate tensors."""
    H, W = self.size
    jitter = sanitize_jitter(jitter)
    automatic = exposure is None or np.isnan(exposure)
    if automatic:
      exposure = get_autoexposure(frame['color'], self.prev_exposure)

    # The history of the first frame is zero, and not used
    motion = get_motion(frame['motion'], (0., 0.) if self.first else motion_scale)
    threshold = 0. if self.first else self.tensors['disocclusion_threshold'][0]
    accum_scale = 0. if self.first else self.tensors['accum_scale'][0]

    guide, depth = disocclusion(linear_depth(frame['depth'], projection), motion, frame['motion'][2:3],
                                self.prev_depth, jitter, self.prev_jitter, threshold)
    x, warped, warped_hidden = temporal_input(frame, exposure, motion, guide, self.history, self.hidden,
                                              jitter, self.size)
    padding = ((0, 0), (0, self.padded[0] - H), (0, self.padded[1] - W))
    network = Network(self.tensors)
    feat = network.forward(np.pad(x, padding))
    out = network.out
    out.update(exposure=np.array([exposure], f32), guide=guide, depth=depth, input=x, warped=warped,
               warped_hidden=warped_hidden)

    level, self.hidden = temporal_color(frame['color'], feat[0][:, :H, :W], warped, warped_hidden, jitter, accum_scale)
    out['hidden'] = self.hidden
    result = filter_pyramid(np.pad(level, padding, mode='edge'), feat, 3, out)[:, :H, :W]
    out['history'] = self.history = result.astype(f16)

    self.prev_depth, self.prev_jitter, self.first = depth, jitter, False
    self.prev_exposure = exposure if automatic else None
    return np.maximum(result, 0).astype(f16).astype(f32), out

def round_images(images):
  """Rounds images to FP16, except the depth and the motion."""
  with np.errstate(over='ignore'):
    return {n: v if n in ('depth', 'motion') else v.astype(f16).astype(f32) for n, v in images.items()}

def read_sequence(path, alpha=False, half=False):
  """Reads a sequence written by gen_sequence.py. Yields for every frame: the images, the jitter, the exposure (NaN:
  automatic), whether to reset the history, and the projection of the hardware depth, or None."""
  with open(os.path.join(path, 'sequence.txt')) as f:
    lines = [[float(v) for v in line.split()] for line in f]
  hardware, near, far, inverted = lines[0]
  projection = get_projection(near, far, inverted != 0) if hardware else None
  for i, (jitter_x, jitter_y, exposure, reset) in enumerate(lines[1:]):
    images = {n: read_pfm(os.path.join(path, '%04d_%s.pfm' % (i, n))) for n in AOVS}
    if alpha:
      images['color'] = np.concatenate([images['color'], read_pfm(os.path.join(path, '%04d_alpha.pfm' % i))[:1]])
    yield round_images(images) if half else images, (jitter_x, jitter_y), exposure, reset != 0, projection

def write_output(path, image):
  write_pfm(path, image[:3])
  if len(image) == 4:
    write_pfm(path.replace('.pfm', '_alpha.pfm'), image[3:])

def denoise_sequence(args):
  denoiser = None
  os.makedirs(args.output, exist_ok=True)
  for i, (frame, jitter, exposure, reset, projection) in enumerate(read_sequence(args.sequence, args.alpha, args.half)):
    if args.frames is not None and i >= args.frames:
      break
    if denoiser is None:
      input_size = frame['color'].shape[1:]
      denoiser = TemporalDenoiser(read_tza(args.weights), input_size, args.size[::-1] if args.size else input_size,
                                  len(frame['color']))
    if reset:
      denoiser.reset()
    image, tensors = denoiser.denoise(frame, jitter, exposure, projection=projection)
    write_output(os.path.join(args.output, '%04d.pfm' % i), image)
  if args.dump: # last frame
    os.makedirs(args.dump, exist_ok=True)
    for name, tensor in tensors.items():
      np.save(os.path.join(args.dump, name + '.npy'), tensor)

def read_images(args):
  """Inputs of the spatial filter"""
  images = dict(color=read_pfm(args.hdr), albedo=read_pfm(args.alb), normal=read_pfm(args.nrm))
  if args.alpha:
    images['color'] = np.concatenate([images['color'], read_pfm(args.alpha)[:1]])
  return round_images(images) if args.half else images

def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('weights')
  parser.add_argument('--hdr')
  parser.add_argument('--alb')
  parser.add_argument('--nrm')
  parser.add_argument('--sequence')
  parser.add_argument('--size', type=int, nargs=2)
  parser.add_argument('--frames', type=int)
  parser.add_argument('-o', '--output', required=True)
  parser.add_argument('--exposure', type=float)
  parser.add_argument('--alpha', nargs='?', const=True)
  parser.add_argument('--half', action='store_true')
  parser.add_argument('--dump')
  args = parser.parse_args()

  if args.sequence:
    return denoise_sequence(args)
  if not (args.hdr and args.alb and args.nrm):
    parser.error('--hdr, --alb and --nrm, or --sequence are required')

  start = time.time()
  image, tensors = denoise(read_tza(args.weights), *read_images(args).values(), args.exposure)
  write_output(args.output, image)
  if args.dump:
    os.makedirs(args.dump, exist_ok=True)
    for name, tensor in tensors.items():
      np.save(os.path.join(args.dump, name + '.npy'), tensor)
  print('%s: exposure %.6g, %.1f s' % (args.output, tensors['exposure'][0], time.time() - start))

if __name__ == '__main__':
  main()
