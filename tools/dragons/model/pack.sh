#!/bin/sh
# Pack already built meshes and textures into ../../../dragon
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}; OUT=${DRAGON_OUT:-/tmp/dragon-out}; SITE=../../../dragon
$PY export.py "$OUT" "$SITE" "$@"
npx --yes @gltf-transform/cli@4.5.1 meshopt "$SITE/dragon.raw.glb" "$SITE/dragon.glb" --level medium
rm "$SITE/dragon.raw.glb"
