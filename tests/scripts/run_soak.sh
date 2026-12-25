#!/bin/bash
# Copyright 2026 NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Long runs of all filters, like in a real-time application. Drivers can optimize the shaders in the background and
# replace those in use after several seconds, which short tests never see. For each configuration, the output after
# the long run is compared with that of a new process. No other program should use the GPU.
#
# Usage:
#   run_soak.sh [seconds per configuration (default: 20)] [work dir]
#
# Environment variables: VK_OIDN_TEST_DIR and VK_OIDN_TEST_ARGS, see run_viewport_validation.sh

set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEST_DIR="${VK_OIDN_TEST_DIR:-$SCRIPT_DIR/../../build}"
PYTHON="$(command -v python3 || command -v python)"
SECONDS_PER_RUN="${1:-20}"
WORK="${2:-$(mktemp -d)}"
failures=0

# check <name> <command without the soak that writes the reference> -- <options of the soak run>
check()
{
  local name="$1" status=0; shift
  local command=(); while [ "$1" != "--" ]; do command+=("$1"); shift; done; shift
  "${command[@]}" -o "$WORK/reference" ${VK_OIDN_TEST_ARGS:-} > "$WORK/log.txt" 2>&1 || status=1
  "${command[@]}" -r "$WORK/reference" --soak "$SECONDS_PER_RUN" ${VK_OIDN_TEST_ARGS:-} >> "$WORK/log.txt" 2>&1 || status=1
  if [ $status -eq 0 ]; then
    echo "$name: $(grep -h "^Soak" "$WORK/log.txt"), $(grep -h "^Compare" "$WORK/log.txt")"
  else
    echo "$name: FAILED"; grep -hE "rror|FAILED" "$WORK/log.txt"; failures=$((failures + 1))
  fi
  rm -rf "$WORK/reference"
}

"$PYTHON" "$SCRIPT_DIR/gen_images.py" "$WORK/images" 640 360 > /dev/null || exit 1
"$PYTHON" "$SCRIPT_DIR/gen_sequence.py" "$WORK/sequence" 640 360 --frames 4 > /dev/null || exit 1
images=(--hdr "$WORK/images/color.pfm" --alb "$WORK/images/albedo.pfm" --nrm "$WORK/images/normal.pfm")

for options in "-q high" "-q balanced" "-q fast" "-q high --images" "--viewport" "--viewport --images"; do
  check "denoise $options" "$TEST_DIR/vk_oidn_denoise_test" "${images[@]}" $options --
done
for options in "--size 640 360" "--size 640 360 --images" "--size 1280 720" "--size 1280 720 --images --packed --alpha"; do
  mkdir -p "$WORK/reference"
  check "sequence $options" "$TEST_DIR/vk_oidn_sequence_test" "$WORK/sequence" $options --
done
echo "Failed configurations: $failures"
[ $failures -eq 0 ]
