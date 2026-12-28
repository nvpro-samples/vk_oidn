#!/usr/bin/env python3
# Copyright 2026 NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0

"""Checks every layer of the viewport filters against the reference (kpunet_reference.py).

  VK_OIDN_KEEP_TENSORS=1 vk_oidn_denoise_test --viewport --hdr c.pfm --alb a.pfm --nrm n.pfm --dump dir
  compare_tensors.py weights.tza dir --hdr c.pfm --alb a.pfm --nrm n.pfm [--alpha alpha.pfm] [--half]

  VK_OIDN_KEEP_TENSORS=1 vk_oidn_sequence_test sequence_dir --size W H --dump dir
  compare_tensors.py weights.tza dir --sequence sequence_dir --size W H [--alpha] [--half]

Each layer is computed by the reference from the inputs that the layer had on the GPU, so the differences
do not accumulate and an error is found in the layer that causes it. (A single code that is rounded
differently changes the following layers slightly, so the complete networks of two correct
implementations differ more.)

The convolutions with integers must be identical to the reference. The embedding and the filters are computed
with floats, whose rounding depends on the order of the operations: a code of the embedding may differ by 1 in
1 of 10,000 values, and the relative difference |a - b| / (|a| + |b|) of a color may be 0.1%. Requires NumPy."""

import argparse
import os
import sys
import numpy as np
import kpunet_reference as ref

def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('weights')
  parser.add_argument('dir')
  parser.add_argument('--sequence')
  parser.add_argument('--size', type=int, nargs=2)
  parser.add_argument('--hdr')
  parser.add_argument('--alb')
  parser.add_argument('--nrm')
  parser.add_argument('--alpha', nargs='?', const=True)
  parser.add_argument('--half', action='store_true')
  parser.add_argument('--exposure', type=float)
  parser.add_argument('--any_rounding', action='store_true',
                      help='accept FP16 values that are rounded to zero, which is the default of some drivers')
  args = parser.parse_args()

  tensors = ref.read_tza(args.weights)
  failed = False
  if args.sequence:
    state = {}
    for i, frame in enumerate(ref.read_sequence(args.sequence, args.alpha, args.half)):
      print('Frame %d' % i)
      failed |= compare(tensors, args, i, frame, state)
  else:
    failed = compare(tensors, args)
  print('FAILED' if failed else 'All layers match the reference')
  sys.exit(1 if failed else 0)

def compare(tensors, args, index=0, frame=None, state=None):
  """Compares the layers of an image, or of a frame. The state is that of the parameters of the previous frame.
  Returns whether there are wrong ones."""
  temporal = frame is not None
  frame_dir = os.path.join(args.dir, '%04d' % index) if temporal else args.dir
  net = ref.Network(tensors)
  cache = {}
  failed = False
  C = 4 if args.alpha else 3 # channels of the images
  max_embed = 0.02 if args.any_rounding else 1e-4 # fraction of the codes of the embedding that may differ by 1
  max_copy = 0.001 if args.any_rounding else 0    # error of the values that are only converted to FP16

  def gpu(name, channels=None):
    if name not in cache:
      cache[name] = np.load(os.path.join(frame_dir, name + '.npy'))
      if temporal and name == 'feat0': # stored as two images: 14 features and 2 unused ones, then 16 features
        first, second = cache[name].reshape(2, *cache[name].shape[:2], 16)
        cache[name] = np.concatenate([first[..., :14], second, first[..., 14:]], axis=-1)
      cache[name] = cache[name].transpose(2, 0, 1)
    return cache[name][:channels]

  def check(name, expected, max_different=0, max_error=0.001, ignore=0):
    """max_different: fraction of the codes that may differ by 1, ignore: of the values that may have a larger error"""
    nonlocal failed
    actual = gpu(name)
    if actual.shape[1:] != expected.shape[1:]: # the padding of the image is not used
      actual = actual[:, : expected.shape[1], : expected.shape[2]]
    if np.any(actual[len(expected):] != 0):
      print('%-10s the padding channels are not zero' % name)
      failed = True
    actual = actual[:len(expected)]
    if expected.dtype == np.uint8:
      if name.startswith('feat'): # order of the codes by value
        actual, expected = [np.where(x >= 128, 128 - x.astype(int), x.astype(int)) for x in (actual, expected)]
      diff = np.abs(expected.astype(int) - actual.astype(int))
      wrong = diff.max() > 1 or np.mean(diff != 0) > max_different
      text = 'max code difference %d' % diff.max()
    else:
      e, a = expected.astype(np.float64), actual.astype(np.float64)
      diff = np.abs(e - a) / (np.abs(e) + np.abs(a) + 0.01)
      wrong = not np.all(np.isfinite(a)) or np.mean(diff > max_error) > ignore
      text = 'max relative difference %.2g' % diff.max()
    failed |= bool(wrong)
    print('%-10s %-16s identical %9.5f%%  %s%s' % (name, expected.shape, 100 * np.mean(diff == 0), text,
                                                 '  <-- WRONG' if wrong else ''))

  def spat_conv(block, x):
    """Output of the 3x3 convolution of a block, which is not stored if one kernel computes the whole block"""
    result = net.conv(x, block + '.spat_conv')
    if os.path.exists(os.path.join(frame_dir, block + '.spat.npy')):
      check(block + '.spat', result)
      return gpu(block + '.spat')
    return result

  def mlp(block, spat, pool):
    out = net.conv(net.conv(spat, block + '.expd_conv'), block + '.proj_conv', residual=spat)
    check(block, ref.max_pool(out) if pool else out)

  def features(block, level, x):
    check('feat%d' % level, ref.pixel_shuffle(ref.e3m4_encode(net.scaled(x, block + '.fe_conv'))))

  if temporal:
    # Inputs of the frame, and the history that the previous one left on the GPU
    images, jitter, exposure, reset, projection = frame
    jitter = ref.sanitize_jitter(jitter)
    input_size = images['color'].shape[1:]
    H, W = size = tuple(args.size[::-1]) if args.size else input_size
    first = index == 0 or reset
    prev_dir = os.path.join(args.dir, '%04d' % (index - 1))
    if first:
      state.update(jitter=(0., 0.), automatic=False)
      history, hidden = np.zeros((C, H, W), np.float16), np.zeros((4, H, W), np.float16)
      prev_depth = np.zeros((1,) + input_size, np.float32)
    else:
      history, hidden, prev_depth = [
        np.load(os.path.join(prev_dir, n + '.npy')).transpose(2, 0, 1) for n in ('history', 'hidden', 'depth')]
      history, hidden = history[:C, :H, :W], hidden[:, :H, :W]
    accum_scale, threshold = [0. if first else tensors[n][0] for n in ('accum_scale', 'disocclusion_threshold')]

    automatic = np.isnan(exposure)
    if automatic:
      prev = np.load(os.path.join(prev_dir, 'exposure.npy')).item() if state['automatic'] else None
      check('exposure', ref.get_autoexposure(images['color'], prev).reshape(1, 1, 1), max_error=1e-5)
      exposure = gpu('exposure').item()
    motion = ref.get_motion(images['motion'], (0., 0.) if first else (1., 1.))
    guide, depth = ref.disocclusion(ref.linear_depth(images['depth'], projection), motion, images['motion'][2:3],
                                    prev_depth, jitter, state['jitter'], threshold)
    state.update(jitter=jitter, automatic=automatic)
    check('depth', depth, max_error=0 if projection is None else 1e-6)
    check('guide', guide, ignore=1e-3) # a comparison with the threshold may be rounded differently
    x, warped, warped_hidden = ref.temporal_input(images, exposure, motion, gpu('guide').astype(np.float16), history,
                                                  hidden, jitter, size)
    check('warped', warped)
    check('warped_hidden', warped_hidden)
    padded = np.zeros((26, gpu('embed').shape[1] * 2, gpu('embed').shape[2] * 2), np.float16)
    padded[:, :H, :W] = x
    check('embed', net.embed(padded), max_different=max_embed)
  else:
    images = ref.read_images(args)
    exposure = args.exposure
    if exposure is None:
      check('exposure', ref.get_autoexposure(images['color']).reshape(1, 1, 1), max_error=1e-5)
      exposure = gpu('exposure').item()
    H, W = images['color'].shape[1:]
    padding = ((0, 0), (0, gpu('input').shape[1] - H), (0, gpu('input').shape[2] - W))
    x = np.concatenate([ref.encode_color(images['color'][:3], exposure), np.clip(ref.nan_to_zero(images['albedo']), 0, 1),
                        ref.encode_normal(images['normal'])]).astype(np.float16)
    check('input', np.pad(x, padding))
    color = np.clip(ref.nan_to_zero(images['color']), 0, ref.HALF_MAX).astype(np.float16)
    check('color0', np.pad(color, padding, mode='edge'), max_error=max_copy)
    check('embed', net.embed(gpu('input', 9)), max_different=max_embed)
  x = 'embed'
  for i in range(4):
    block = 'enc%d' % i
    mlp(block, spat_conv(block, gpu(x)), True)
    x = block
  check('enc4a', net.conv(gpu('enc3'), 'enc4a.spat_conv'))
  check('enc4b', net.conv(gpu('enc4a'), 'enc4b.spat_conv'))
  features('enc4b', 4, gpu('enc4b'))
  x = 'enc4b'
  for level, skip in ((3, 'enc2'), (2, 'enc1'), (1, 'enc0'), (0, 'embed')):
    block = 'dec%d' % level
    spat = spat_conv(block, ref.upsample_add(gpu(x), gpu(skip)))
    if level > 0:
      mlp(block, spat, False)
      features(block, level, gpu(block))
    else:
      features(block, level, net.conv(spat, block + '.expd_conv'))
    x = block

  if temporal:
    color, hidden = ref.temporal_color(images['color'], ref.e3m4_decode(gpu('feat0', 30))[:, :H, :W], gpu('warped', C)[:, :H, :W],
                                       gpu('warped_hidden')[:, :H, :W], jitter, accum_scale)
    check('hidden', hidden)
    check('color0', np.pad(color, ((0, 0), (0, padded.shape[1] - H), (0, padded.shape[2] - W)), mode='edge'))

  K = 3 if temporal else 5
  for i in range(1, 5):
    a = gpu('color%d' % (i - 1), C).astype(np.float32)
    a = a[:, 0::2, 0::2] + a[:, 0::2, 1::2] + a[:, 1::2, 0::2] + a[:, 1::2, 1::2]
    check('color%d' % i, (a * np.float32(0.25)).astype(np.float16))
  for i in (4, 3, 2, 1, 0):
    logits = ref.e3m4_decode(gpu('feat%d' % i))
    v = ref.filter_level(gpu('color%d' % i, C), logits[: K * K], K)
    if i < 4:
      upsampled = ref.upsample_level(gpu('out%d' % (i + 1), C), logits[K * K : K * K + 4])
      v = v + ref.sigmoid(logits[K * K + 4]) * (upsampled - v)
    if i > 0:
      check('out%d' % i, v.astype(np.float16))
    elif temporal:
      check('history', v.astype(np.float16)[:, :H, :W])
      check('output', np.maximum(gpu('history', C)[:, :H, :W], 0), max_error=0)
    else:
      check('output', np.maximum(v[:, :H, :W], 0).astype(np.float16))
  return failed

if __name__ == '__main__':
  main()
