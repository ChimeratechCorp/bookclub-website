#!/bin/sh
# Rebuild the dragon model from scratch. PY needs bpy 5.3, numpy, scipy, scikit-image, pillow.
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}; OUT=${DRAGON_OUT:-/tmp/dragon-out}; export DRAGON_OUT="$OUT"
SITE=../../../dragon
$PY sculpt.py build
$PY skin.py "$OUT/body.npz" "$OUT/tex"
$PY wings.py
./pack.sh
