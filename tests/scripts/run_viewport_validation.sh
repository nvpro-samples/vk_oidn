#!/bin/bash
# Copyright 2026 NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Validates the viewport filters (Open Image Denoise 3.0) against their reference implementation
# (kpunet_reference.py), in all configurations of the inputs. For every image and every frame:
#   - each layer is compared with the reference, computed from the inputs that it had on the GPU
#     (compare_tensors.py)
#   - the output is compared with that of the complete reference, except for images with invalid values: there
#     the output depends too much on the few codes of the embedding that are rounded differently, because of
#     very large values. (With the embedding of the GPU, the rest of the reference network is identical.)
#
# Usage:
#   run_viewport_validation.sh <weights dir> [work dir]
#
# The weights dir contains rtvsd_col_alb_nrm_i8.tza and rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza, from
# https://github.com/RenderKit/oidn-weights (see weights/README.md for the commit).
#
# Environment variables:
#   VK_OIDN_TEST_DIR  directory of vk_oidn_denoise_test and vk_oidn_sequence_test (default: build)
#   VK_OIDN_TEST_ARGS extra options for them (e.g. --validation)
#   JOBS              number of configurations that are checked at the same time (default: 8)

set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEST_DIR="${VK_OIDN_TEST_DIR:-$SCRIPT_DIR/../../build}"
PYTHON="$(command -v python3 || command -v python)"
SPATIAL="$1/rtvsd_col_alb_nrm_i8.tza"
TEMPORAL="$1/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza"
WORK="${2:-$(mktemp -d)}"
JOBS="${JOBS:-8}"
export VK_OIDN_KEEP_TENSORS=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2

# Prints the result of a configuration: report <name> <dir> <status>
report()
{
  printf "%-16s %s | %s\n" "$1" "$(tail -n 1 "$2/tensors.txt")" "$(grep Compare "$2/log.txt" || echo "Output not compared")"
  [ "$3" -eq 0 ] || { grep -hE "WRONG|rror|padding" "$2/tensors.txt" "$2/log.txt" "$2/reference.txt"; echo "$1" >> "$WORK/failures.txt"; }
}

# Spatial filter: run <name> <width> <height> [options of vk_oidn_denoise_test]
# GEN has extra options for gen_images.py.
run()
{
  local name="$1" dir="$WORK/$1" status=0
  local images options=() compare=(-r "$dir/ref.pfm")
  case "${GEN:-}" in *--invalid*) compare=();; esac
  mkdir -p "$dir/tensors"
  "$PYTHON" "$SCRIPT_DIR/gen_images.py" "$dir" "$2" "$3" ${GEN:-} > /dev/null || status=1
  shift 3
  images=(--hdr "$dir/color.pfm" --alb "$dir/albedo.pfm" --nrm "$dir/normal.pfm")
  case " $* " in *" --alpha "*) images+=(--alpha "$dir/alpha.pfm"); esac
  case " $* " in *" -t half "*) options+=(--half); esac
  case " $* " in *" --is "*) options+=(--exposure "$(echo "$*" | sed 's/.*--is \([^ ]*\).*/\1/')"); esac
  "$PYTHON" "$SCRIPT_DIR/kpunet_reference.py" "$SPATIAL" "${images[@]}" ${options[@]+"${options[@]}"} -o "$dir/ref.pfm" > "$dir/reference.txt" 2>&1 || status=1

  "$TEST_DIR/vk_oidn_denoise_test" --viewport "${images[@]}" ${compare[@]+"${compare[@]}"} --dump "$dir/tensors" ${*//--alpha/} \
    ${VK_OIDN_TEST_ARGS:-} > "$dir/log.txt" 2>&1 || status=1
  "$PYTHON" "$SCRIPT_DIR/compare_tensors.py" "$SPATIAL" "$dir/tensors" "${images[@]}" ${options[@]+"${options[@]}"} \
    ${ANY_ROUNDING:-} > "$dir/tensors.txt" 2>&1 || status=1
  report "$name" "$dir" $status
}

# Temporal filter, 6 frames: sequence <name> <input width> <input height> <output width> <output height>
#                            [options of vk_oidn_sequence_test]
# GEN has extra options for gen_sequence.py.
sequence()
{
  local name="$1" dir="$WORK/$1" status=0
  local size=(--size "$4" "$5") options=() compare=(-r "$dir/ref")
  case "${GEN:-}" in *--invalid*) compare=();; esac
  mkdir -p "$dir"/tensors/000{0,1,2,3,4,5}
  "$PYTHON" "$SCRIPT_DIR/gen_sequence.py" "$dir/input" "$2" "$3" "${size[@]}" --frames 6 ${GEN:-} > /dev/null || status=1
  shift 5
  case " $* " in *" --alpha "*) options+=(--alpha); esac
  case " $* " in *" -t half "*) options+=(--half); esac
  "$PYTHON" "$SCRIPT_DIR/kpunet_reference.py" "$TEMPORAL" --sequence "$dir/input" "${size[@]}" ${options[@]+"${options[@]}"} -o "$dir/ref" \
    > "$dir/reference.txt" 2>&1 || status=1

  "$TEST_DIR/vk_oidn_sequence_test" "$dir/input" "${size[@]}" ${compare[@]+"${compare[@]}"} --dump "$dir/tensors" "$@" \
    ${VK_OIDN_TEST_ARGS:-} > "$dir/log.txt" 2>&1 || status=1
  "$PYTHON" "$SCRIPT_DIR/compare_tensors.py" "$TEMPORAL" "$dir/tensors" --sequence "$dir/input" "${size[@]}" ${options[@]+"${options[@]}"} \
    ${ANY_ROUNDING:-} > "$dir/tensors.txt" 2>&1 || status=1
  report "$name" "$dir" $status
}

mkdir -p "$WORK"
rm -f "$WORK/failures.txt"
count=0
start() # in the background, when fewer than JOBS configurations are running
{
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
  "$@" &
  count=$((count+1))
}

# Sizes
start run wide       511 257
start run odd        333 197
start run tiny        17   9
start run aligned     64  64
start run tall        40 300
# Images: buffers without padding or storage images, with 32-bit or 16-bit floats
start run half       200 120 -t half
start run images     129  95 --images
start run img_half   131  70 --images -t half
# Exposure set by the application, on the host or on the GPU
start run exposure    65  33 --is 2.5
start run gpu_exp     65  33 --is 2.5 --gpu_is
start run img_gpu_exp 65  33 --is 2.5 --gpu_is --images
# Alpha, and invalid values
start run alpha       97  50 --alpha
start run img_alpha   97  50 --alpha --images -t half
GEN=--invalid start run invalid     150 90 --alpha
GEN=--invalid start run img_invalid 150 90 --images -t half
# Variants of the kernels for other devices: without cooperative matrices, and without float controls (then some
# drivers round FP16 values to zero)
VK_OIDN_COOPMAT=0       start run fallback 65 33
ANY_ROUNDING=--any_rounding VK_OIDN_FLOAT_CONTROLS=0 start run no_fc 150 90

# Upscaling, with 4 channels per pixel. 3x: also from a size that is rounded down, and different scales per axis.
start sequence t_1x       200 113 200 113
start sequence t_1.5x     100  61 150  92 --images
start sequence t_2x       160  90 320 180 --packed
start sequence t_3x        33  20  99  60 --images --packed
start sequence t_3x_floor  33  20 101  62
start sequence t_uneven    40  50 107  60
# Images
start sequence t_half      80  45 160  90 -t half --tight
start sequence t_tight     81  45 160  90 --tight
start sequence t_img_half  80  45 160  90 -t half --images
# Hardware depth: both directions, finite and infinite far plane
GEN="--hwdepth 0.1 inf --inverted" start sequence t_depth_inf_inv 80 45 160 90
GEN="--hwdepth 0.1 inf"            start sequence t_depth_inf     80 45 160 90 --images
GEN="--hwdepth 0.1 50 --inverted"  start sequence t_depth_far_inv 80 45 160 90
GEN="--hwdepth 0.1 50"             start sequence t_depth_far     80 45 160 90
# Exposures that are set in some of the frames, history reset, and jitter outside of its range
GEN=--events start sequence t_events      80 45 160 90
GEN=--events start sequence t_gpu_exp     80 45 160 90 --gpu_exposure
GEN=--events start sequence t_img_gpu_exp 80 45 160 90 --gpu_exposure --images
start sequence t_motion    80  45 160  90 --motion_scale 0.5 -4
# Alpha, and invalid values
start sequence t_alpha     80  45 160  90 --alpha --tight -t half
start sequence t_img_alpha 80  45 160  90 --alpha --images
GEN=--invalid start sequence t_invalid     80 45 160 90 --alpha
GEN="--invalid --hwdepth 0.1 inf --inverted" start sequence t_img_invalid 80 45 160 90 --images -t half
# Variants of the kernels
VK_OIDN_COOPMAT=0        start sequence t_fallback 40 24 80 48
VK_OIDN_COOPMAT=0        start sequence t_img_fallback 40 24 80 48 --images
ANY_ROUNDING=--any_rounding VK_OIDN_FLOAT_CONTROLS=0 start sequence t_no_fc 80 45 160 90

wait
failures=$(cat "$WORK/failures.txt" 2> /dev/null | wc -l)
[ "$failures" -eq 0 ] && echo "All $count configurations passed" || echo "$failures of $count configurations FAILED"
[ "$failures" -eq 0 ]
