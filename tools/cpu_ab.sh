#!/usr/bin/env bash
# Pass the baseline source directory (58f1037) and a new CSV path.
set -euo pipefail
base=$(realpath "${1:?baseline source directory required}")
out=$(realpath -m "${2:?output CSV required}")
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
cxx=${CXX:-g++}
read -r -a inc <<< "${OPENCV_CFLAGS:-$(pkg-config --cflags opencv4)}"
read -r -a libs <<< "${OPENCV_LIBS:-$(pkg-config --libs opencv4)}"
opts=(-O3 -std=c++14 -pthread -I. "${inc[@]}")
"$cxx" "${opts[@]}" -Dyolo=baseline -Dget_top=baseline_get_top -c "$base/process/postprocess_v26.cpp" -o "$tmp/ref.o"
"$cxx" "${opts[@]}" tools/cpu_ab.cpp process/preprocess_v26.cpp process/postprocess_v26.cpp "$tmp/ref.o" "${libs[@]}" -o "$tmp/cpu_ab"
YOLO_CONF=0.35 YOLO_NMS=0.4 YOLO_MAX_DET=300 "$tmp/cpu_ab" "$out"
