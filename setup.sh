#!/bin/sh
# Downloads the Depth Anything 3 model used by MiniT2I Control (depth / normal).
set -e

DIR="$(cd "$(dirname "$0")/../../models" && pwd)/geometry_estimation"
FILE="$DIR/depth_anything_3_small.safetensors"
URL="https://huggingface.co/Comfy-Org/Depth-Anything-3/resolve/main/geometry_estimation/depth_anything_3_small.safetensors"

if [ -f "$FILE" ]; then
    echo "Already present: $FILE"
    exit 0
fi

mkdir -p "$DIR"
curl -L --fail -o "$FILE.part" "$URL"
mv "$FILE.part" "$FILE"
echo "Saved: $FILE"
