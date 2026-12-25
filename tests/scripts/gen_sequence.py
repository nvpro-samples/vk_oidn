#!/usr/bin/env python3
# Copyright 2026 NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generates a synthetic noisy image sequence (PFM) for validating the temporal viewport filter.

The scene has a checkered floor, a wall behind it, a static sphere, a moving glossy one, and a sky. The
camera moves in the first half of the sequence, then stops. Every frame has one jittered sample per pixel, a
noisy color, and the auxiliary images of the filter.

Outputs in the directory: <frame>_{color,alpha,albedo,specular,normal,roughness,depth,motion}.pfm in the
input size (the alpha is that of the scene without the sky and the wall, with noise), <frame>_clean.pfm
(noise-free and antialiased color) in the output size, and sequence.txt. Its first line describes the depth:
whether it is hardware depth (0 or 1), the distances of the near and the far plane, and whether it is inverted
(0 or 1). The other lines are the parameters of the frames: the jitter offset x and y, the exposure (nan:
automatic), and whether to reset the history (0 or 1).

Conventions (those of the filter): the motion points from a pixel to its position in the previous frame, in
pixels of the input with y down, and its third channel is the previous minus the current depth. The jitter
offset is the shift of the image, i.e. the sample of a pixel is at its center minus the offset.

Usage:
  gen_sequence.py output_dir width height [--size W H] [--frames N] [--seed N] [--no-jitter]
                  [--hwdepth near far] [--inverted]   hardware instead of linear depth
                  [--events]                          exposures set in some frames, a reset, invalid jitter
                  [--invalid]                         some NaN, infinite, negative and very large values in all images

Requires NumPy."""

import argparse
import os
import numpy as np
from kpunet_reference import write_pfm

LIGHT = np.array([0.45, 0.75, -0.5]) / np.linalg.norm([0.45, 0.75, -0.5])

def halton(i, base):
  f, r = 1., 0.
  while i > 0:
    f /= base
    r += f * (i % base)
    i //= base
  return r

class Camera:
  def __init__(self, t, aspect):
    angle = 0.12 * t
    self.pos = np.array([0.5 * t, 1.1 + 0.1 * t, -4.])
    self.rot = np.array([[np.cos(angle), 0, -np.sin(angle)], [0, 1, 0], [np.sin(angle), 0, np.cos(angle)]])
    self.aspect = aspect

  def rays(self, u, v): # image coordinates in [0, 1], v down
    d = np.stack([(2 * u - 1) * self.aspect * 0.6, (1 - 2 * v) * 0.6, np.ones_like(u)], -1)
    return d @ self.rot # d.z = 1 in camera space, so the ray parameter is the linear depth

  def project(self, p):
    q = (p - self.pos) @ self.rot.T
    return (q[..., 0] / q[..., 2] / (self.aspect * 0.6) + 1) / 2, (1 - q[..., 1] / q[..., 2] / 0.6) / 2, q[..., 2]

def spheres(t):
  """Center, radius, diffuse albedo, specular albedo, roughness"""
  return [(np.array([-0.9, 0.6, 1.0]), 0.6, (0.8, 0.75, 0.7), (0.04, 0.04, 0.04), 0.6),
          (np.array([0.9 - 0.8 * t, 0.45, 0.2]), 0.45, (0.05, 0.05, 0.05), (0.95, 0.7, 0.35), 0.2)]

def trace(camera, t, t_prev, u, v):
  """Returns the AOVs at image positions, and the positions of the points in the previous frame."""
  d = camera.rays(u, v)
  o = camera.pos
  shape = u.shape
  depth = np.full(shape, np.inf)
  normal = np.zeros(shape + (3,))
  albedo, specular = np.zeros(shape + (3,)), np.zeros(shape + (3,))
  rough = np.ones(shape)
  offset = np.zeros(shape + (3,)) # motion of the object
  with np.errstate(all='ignore'):
    for axis, plane, n in ((1, 0., (0, 1, 0)), (2, 4., (0, 0, -1))):
      s = (plane - o[axis]) / d[..., axis]
      p = o + d * s[..., None]
      hit = (s > 1e-3) & (s < depth) & ((p[..., 1] < 2.2) & (p[..., 1] > -1e-3) & (p[..., 2] < 4.001))
      a, b = p[..., 0], p[..., 2] if axis == 1 else p[..., 1]
      checker = (np.floor(a * 3) + np.floor(b * 3)) % 2
      color = np.where(checker[..., None] > 0, (0.75, 0.45, 0.3), (0.15, 0.3, 0.45))
      depth[hit], normal[hit], albedo[hit], specular[hit], rough[hit] = s[hit], n, color[hit], 0.04, 0.8
    for (c, r, dalb, salb, rgh), (c_prev, *_) in zip(spheres(t), spheres(t_prev)):
      A = (d * d).sum(-1)
      B = (d * (o - c)).sum(-1)
      D = B * B - A * (((o - c) ** 2).sum() - r * r)
      s = (-B - np.sqrt(D)) / A
      hit = (D > 0) & (s > 1e-3) & (s < depth)
      p = o + d * s[..., None]
      depth[hit], normal[hit], albedo[hit], specular[hit], rough[hit] = s[hit], ((p - c) / r)[hit], dalb, salb, rgh
      offset[hit] = c_prev - c
  sky = np.isinf(depth)
  p = o + d * np.where(sky, 1e4, depth)[..., None]

  # Direct light with shadows of the spheres, ambient light, and a highlight
  shadow = np.zeros(shape, bool)
  for c, r, *_ in spheres(t):
    q = p + 1e-3 * normal - c
    B = (q * LIGHT).sum(-1)
    shadow |= (B < 0) & (B * B - (q * q).sum(-1) + r * r > 0)
  half = LIGHT - d / np.linalg.norm(d, axis=-1, keepdims=True)
  half /= np.linalg.norm(half, axis=-1, keepdims=True)
  exponent = 2 / np.maximum(rough, 0.05) ** 4
  highlight = (exponent + 2) / 8 * np.clip((normal * half).sum(-1), 0, 1) ** exponent
  light = 2.5 * np.clip((normal * LIGHT).sum(-1), 0, 1) * ~shadow
  color = albedo * (0.35 + light)[..., None] + specular * (0.35 + highlight * light)[..., None]
  color[sky] = (0.5, 0.7, 1.0)
  return dict(color=color, albedo=albedo, specular=specular, normal=normal, roughness=rough[..., None],
              depth=depth[..., None]), p + offset, sky

def hardware_depth(z, near, far, inverted):
  with np.errstate(divide='ignore'):
    d = near / z if np.isinf(far) else (near * far / z - near) / (far - near)
  d = np.clip(d, 0, 1)
  return d if inverted else 1 - d

INVALID = dict(color=(np.nan, -5., 1e5, 1e10), alpha=(np.nan, -1., 2.), albedo=(np.nan, np.inf, -1., 2.),
               specular=(np.nan, np.inf, -1., 2.), normal=(np.nan, np.inf, -np.inf, 3.), roughness=(np.nan, np.inf, -1., 2.),
               depth=(np.nan, np.inf, 0., -1.), motion=(np.nan, np.inf, -np.inf, 1e6, -1e6))

def invalidate(image, name, rng):
  """Replaces 0.5% of the values, so that every image has some."""
  mask = rng.random(image.shape) < 0.005
  mask.flat[rng.integers(image.size)] = True
  image[mask] = rng.choice(INVALID[name], mask.sum())

def generate(out, W, H, size, frames, seed=1, jittered=True, hwdepth=None, inverted=False, events=False, invalid=False):
  os.makedirs(out, exist_ok=True)
  rng = np.random.default_rng(seed)
  y, x = np.mgrid[0:H, 0:W] + 0.5
  Y, X = np.mgrid[0:size[1], 0:size[0]] + 0.5
  time = lambda i: min(i, frames // 2) / 16. # stops in the middle of the sequence
  lines = [(1, *hwdepth, int(inverted)) if hwdepth else (0, 0, 0, 0)]
  for i in range(frames):
    jitter = (halton(i % 32 + 1, 2) - 0.5, halton(i % 32 + 1, 3) - 0.5) if jittered else (0., 0.)
    if events: # the 2nd, 3rd, 5th, ... frames; the exposure is automatic again after the 3rd one
      lines.append((np.nan if i == 2 else jitter[0], 0.7 if i == 4 else jitter[1], {1: 0.5, 2: 3.}.get(i % 8, np.nan), int(i == 5)))
    else:
      lines.append((*jitter, np.nan, 0))
    camera, camera_prev = Camera(time(i), W / H), Camera(time(max(i - 1, 0)), W / H)
    u, v = (x - jitter[0]) / W, (y - jitter[1]) / H
    aovs, p_prev, sky = trace(camera, time(i), time(max(i - 1, 0)), u, v)

    pu, pv, pz = camera_prev.project(p_prev)
    delta = np.where(sky, 0, pz - np.where(sky, 0, aovs['depth'][..., 0]))
    aovs['motion'] = np.stack([(pu - u) * W, (pv - v) * H, delta], -1)

    # Noise of one sample, with rare fireflies
    noise = rng.exponential(1.0, (H, W, 1)) + (rng.random((H, W, 1)) < 0.002) * rng.exponential(30.0, (H, W, 1))
    aovs['color'] = aovs['color'] * np.where(sky[..., None], 1, noise)
    background = sky | (aovs['normal'][..., 2] == -1)
    aovs['alpha'] = np.where(background[..., None], 0., 1.) * (rng.random((H, W, 1)) < 0.8)
    if hwdepth:
      aovs['depth'] = hardware_depth(aovs['depth'], *hwdepth, inverted)
    if invalid:
      for name in INVALID:
        invalidate(aovs[name], name, rng)
      if i == 1: # no valid automatic exposure
        aovs['color'][H // 2, W // 2] = np.inf

    clean = 0
    for s in range(16):
      sx, sy = halton(s + 1, 2) - 0.5, halton(s + 1, 3) - 0.5
      clean = clean + trace(camera, time(i), time(i), (X + sx) / size[0], (Y + sy) / size[1])[0]['color'] / 16
    aovs['clean'] = clean
    for name, image in aovs.items():
      write_pfm(os.path.join(out, '%04d_%s.pfm' % (i, name)), image.transpose(2, 0, 1).astype(np.float32))
  with open(os.path.join(out, 'sequence.txt'), 'w', newline='\n') as f:
    f.write(''.join('%.9g %.9g %.9g %d\n' % line for line in lines))

if __name__ == '__main__':
  parser = argparse.ArgumentParser(description='Generates a synthetic noisy image sequence.')
  parser.add_argument('output_dir')
  parser.add_argument('width', type=int)
  parser.add_argument('height', type=int)
  parser.add_argument('--size', type=int, nargs=2, help='output size (default: the input size)')
  parser.add_argument('--frames', type=int, default=16)
  parser.add_argument('--seed', type=int, default=1)
  parser.add_argument('--no-jitter', action='store_true')
  parser.add_argument('--hwdepth', type=float, nargs=2)
  parser.add_argument('--inverted', action='store_true')
  parser.add_argument('--events', action='store_true')
  parser.add_argument('--invalid', action='store_true')
  args = parser.parse_args()
  generate(args.output_dir, args.width, args.height, args.size or (args.width, args.height), args.frames,
           args.seed, not args.no_jitter, args.hwdepth, args.inverted, args.events, args.invalid)
