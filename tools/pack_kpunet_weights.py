#!/usr/bin/env python3
# Copyright 2026 NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0

"""Converts weights of the viewport filters of Open Image Denoise 3.0 (.tza) into packed vk_oidn
weights (.vkoidnw).

These models (KPU-Net) have 8-bit weights. The packed file (see src/kpunet_weights.h) contains the
tensors in the layouts read by the kernels, so loading them is a single upload:
  <block>.<conv>.weight  s8  [K / 32][tap][N / 16][32 input channels][16 output channels]
  <block>.<conv>.scale   f32 [N / 16][scale, bias][16 rows][16 output channels]
  embed.conv_<a|b>.weight f16 [K / 16][N / 16][16 input channels][16 output channels]
  embed.conv_<a|b>.bias   f32 [N / 16][16 rows][16 output channels]
where tap = ky * 3 + kx. Channels are zero-padded to the multiples; the scales and biases are repeated
in 16 rows to be loaded as matrices. Scalars are stored as they are.

The 30 features per pixel of the finest level of the temporal model are stored as 14 features of the
output filter, 2 unused ones, and 16 features of the color pyramid, because each kernel reads only its
16 features.

Usage: pack_kpunet_weights.py input.tza -o output.vkoidnw
Requires NumPy."""

import argparse
import os
import struct
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tests', 'scripts'))
from kpunet_reference import read_tza

MAGIC = b'VKOIDNK1'
VERSION = 1
ALIGNMENT = 256
TYPES = {np.dtype(np.int8): 0, np.dtype(np.float16): 1, np.dtype(np.float32): 2}

def pad(x, axis, multiple):
  width = [(0, 0)] * x.ndim
  width[axis] = (0, -x.shape[axis] % multiple)
  return np.pad(x, width)

def pack_weight(w, k_block, n_block):
  """[O, I, kh, kw] -> [K block][tap][N block][k_block][n_block]"""
  w = pad(pad(w, 0, n_block), 1, k_block)
  O, I, KH, KW = w.shape
  w = w.reshape(O // n_block, n_block, I // k_block, k_block, KH * KW)
  return np.ascontiguousarray(w.transpose(2, 4, 0, 3, 1))

def pack_rows(v):
  """[N] -> [N / 16][16 rows][16]"""
  v = pad(v, 0, 16).reshape(-1, 1, 16)
  return np.ascontiguousarray(np.repeat(v, 16, axis=1))

def split_features(tensors):
  """Inserts 2 unused features (of 2x2 pixels) after the first 14 of the finest level."""
  result = dict(tensors)
  for kind in ('weight', 'scale', 'bias'):
    name = 'dec0.fe_conv.' + kind
    t = tensors[name]
    result[name] = np.concatenate([t[:56], np.zeros((8,) + t.shape[1:], t.dtype), t[56:]])
  return result

def pack(tensors):
  if 'accum_scale' in tensors:
    tensors = split_features(tensors)
  packed = [] # (name, logical dimensions, data)
  for name, t in tensors.items():
    base, _, kind = name.rpartition('.')
    if kind == 'weight':
      embed = base.startswith('embed.')
      packed.append((name, t.shape, pack_weight(t, 16 if embed else 32, 16)))
    elif kind == 'bias':
      if base.startswith('embed.'):
        packed.append((name, t.shape, pack_rows(t)))
    elif kind == 'scale':
      scale_bias = np.stack([pack_rows(t), pack_rows(tensors[base + '.bias'])], axis=1)
      packed.append((name, t.shape, scale_bias))
    elif base.startswith('dec_add'):
      if t[0] != 1: # the upsampled input and the skip share a quantizer
        raise ValueError('unsupported model: %s is not 1' % name)
    else:
      packed.append((name, t.shape, np.array(t)))
  return packed

def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('input')
  parser.add_argument('-o', '--output', required=True)
  args = parser.parse_args()

  packed = pack(read_tza(args.input))
  entries, data = b'', b''
  for name, dims, values in packed:
    data += b'\0' * (-len(data) % ALIGNMENT)
    dims = list(dims) + [1] * (4 - len(dims))
    raw = values.astype(values.dtype.newbyteorder('<')).tobytes()
    entries += struct.pack('<32s7I4x', name.encode(), TYPES[values.dtype], *dims, len(data), len(raw))
    data += raw
  data += b'\0' * (-len(data) % ALIGNMENT)

  header_size = 64
  offset = header_size + len(entries)
  offset += -offset % ALIGNMENT
  header = struct.pack('<8s3I20xQQ8x', MAGIC, VERSION, header_size, len(packed), offset, len(data))
  assert len(header) == header_size and len(entries) == 64 * len(packed)
  with open(args.output, 'wb') as f:
    f.write((header + entries).ljust(offset, b'\0') + data)
  print('%s: %d tensors, %.2f MB' % (args.output, len(packed), (offset + len(data)) / 1e6))

if __name__ == '__main__':
  main()
