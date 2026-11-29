#!/bin/bash
# Unpack only the image files of the downloaded game-style archives (see eval/README.md, "Game-style collections").
# Nothing from the archives is executed.
#
# Usage: eval/extract_game.sh RAW_DIR EXTRACT_DIR
#   RAW_DIR holds one directory per set with its archive(s): bistro/Bistro_v5_2.zip, sponza/main_sponza.zip,
#   oga_hp1/handpainted-style-textures.zip, ... (the directory names are the set names of the paper)
set -euo pipefail
RAW=$1
EX=$2
mkdir -p "$EX"
pats=('*.png' '*.PNG' '*.dds' '*.DDS' '*.tga' '*.TGA' '*.jpg' '*.JPG' '*.jpeg')
for d in "$RAW"/*/; do
  s=$(basename "$d")
  for z in "$d"*.zip; do
    [ -e "$z" ] || continue
    mkdir -p "$EX/$s"
    echo "== $s: $(basename "$z")"
    unzip -q -n "$z" "${pats[@]}" -d "$EX/$s" 2>&1 | grep -v 'caution: filename not matched' || true
  done
  echo "$s: $(find "$EX/$s" -type f | wc -l) files"
done
