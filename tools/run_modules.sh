#!/usr/bin/env bash
# Usage: tools/run_modules.sh MODEL VIDEO NEW_OUTPUT_DIR [CAMERA_DEVICE]
# Optional YOLO_REF_DIR must contain the source at commit 3663a22.
set -euo pipefail
if (( $# < 3 || $# > 4 )); then echo "usage: $0 MODEL VIDEO NEW_OUTPUT_DIR [CAMERA_DEVICE]" >&2; exit 2; fi
model=$(realpath -e "$1")
video=$(realpath -e "$2")
out=$(realpath -m "$3")
device=${4:-}
if [[ -n "$device" ]]; then device=$(realpath -e "$device"); fi
if [[ -n "${YOLO_REF_DIR:-}" ]]; then YOLO_REF_DIR=$(realpath -e "$YOLO_REF_DIR"); fi
cd "$(dirname "$0")/.."
mkdir "$out"
exec > >(tee "$out/run.log") 2>&1
if [[ -z "${YOLO_REF_DIR:-}" ]]; then
    mkdir -p "$out/base/process"
    for file in postprocess_v26.cpp postprocess_v26.h; do
        git show "3663a22:process/$file" > "$out/base/process/$file"
    done
    YOLO_REF_DIR="$out/base"
fi
sha256sum "$YOLO_REF_DIR/process/postprocess_v26.cpp" | grep -q '^890b1e56f978f352bcde13904dc5994a21186b74f398472483a37ae63baed694 '
uname -rm
pkg-config --modversion opencv4 rockchip_mpp libavcodec
for variant in ref new; do
    opts=()
    if [[ "$variant" == ref ]]; then
        opts+=("-DYOLO_POST_SOURCE=$YOLO_REF_DIR/process/postprocess_v26.cpp")
    fi
    cmake -S . -B "$out/$variant" -DYOLO_RGA=ON -DYOLO_MPP=ON "${opts[@]}" > "$out/$variant.log" 2>&1
    cmake --build "$out/$variant" -j4 --target yolo26_video >> "$out/$variant.log" 2>&1
done
cmake --build "$out/new" -j4 --target v4l2_test camera_compare yolo26_camera pool_test >> "$out/new.log" 2>&1
"$out/new/v4l2_test"
common=("$out/ref/yolo26_video" "$out/new/yolo26_video" "$model" "$video")
echo 'Step 1: video ablations'
python3 -Bu tools/modules.py "${common[@]}" "$out/video" --rounds 4 | tee "$out/video.log"
echo 'Step 2: CPU stage controls'
YOLO_CPU_STAGES=1 bash tools/cpu_ab.sh "$YOLO_REF_DIR" "$out/cpu.csv"
camera=skipped
if [[ -n "$device" ]]; then
    echo 'Step 3: live camera, counters only'
    camera=failed
    if command -v fuser >/dev/null && fuser "$device" >/dev/null 2>&1; then
        echo 'Device busy. Camera benchmark not started.'
    elif python3 -Bu tools/camera_ab.py "$out/new/camera_compare" "$device" "$model" "$out/camera" 2>&1 | tee "$out/camera.log"; then
        camera=passed
    fi
fi
echo 'Step 4: independent full-path comparison'
python3 -Bu tools/modules.py "${common[@]}" "$out/full" --steps A0 A2 A10 A11 --rounds 4 | tee "$out/full.log"
echo "Finished, camera=$camera"
[[ $camera != failed ]]
