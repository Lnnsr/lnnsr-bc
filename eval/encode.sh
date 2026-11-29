#!/bin/bash
# Encode the textures of every test set of the paper with bc7enc_rdo, with the settings of the paper's runs.
#
# Usage: eval/encode.sh BC7ENC POLY_PNG_DIR GAME_DIR OUT_DIR [JOBS]
#   BC7ENC        the bc7enc executable of bc7enc_rdo (https://github.com/richgel999/bc7enc_rdo)
#   POLY_PNG_DIR  the Poly Haven PNGs (fetch_polyhaven.py)
#   GAME_DIR      the output of prepare_game.py (png/ and orig/)
#   OUT_DIR       receives OUT_DIR/<set>/<name>.dds for the train and test textures of every set in eval/lists
#
# Encodings (bc7enc_rdo options):  BC1 -1 | BC4 -4 | BC5 -5 | BC7 bc7e -U | BC7 RDO -U -z1.0 -zc256 -zt
# BC1, BC4, BC5 and bc7e reproduce the paper's files byte for byte. RDO output depends on the number of threads the
# encoder uses, so RDO runs single-threaded here (-zt, OMP_NUM_THREADS=1), as in the paper's RDO strength sweep; the
# paper's lambda = 1 RDO files came from a multi-threaded encode and differ slightly (sizes agree within about 0.03%).
# The *_orig sets are Bistro's shipped DDS files, copied unchanged from GAME_DIR/orig.
set -uo pipefail
if [ $# -lt 4 ]; then sed -n '2,14p' "$0"; exit 2; fi
ENC=$1; POLY=$2; GAME=$3; OUT=$4; JOBS=${5:-8}
LISTS=$(cd "$(dirname "$0")" && pwd)/lists

opts() {   # set -> encoder options
  case $1 in
    bc1_*) echo "-1" ;;
    bc4_*) echo "-4" ;;
    bc5_*) echo "-5" ;;
    bc7_rdo_*) echo "-U -z1.0 -zc256 -zt" ;;
    bc7_*) echo "-U" ;;
  esac
}

jobs=$(mktemp)
for f in "$LISTS"/*.train "$LISTS"/*.test; do
  s=$(basename "$f"); s=${s%.*}
  mkdir -p "$OUT/$s"
  case $s in
    *_poly) src=$POLY ;;
    *) src=$GAME/png ;;
  esac
  while read -r n; do
    [ -n "$n" ] || continue
    case $s in
      bc1_orig) echo "copy $GAME/orig/bc1/$n.dds $OUT/$s/$n.dds" ;;
      bc5_orig) echo "copy $GAME/orig/bc5/$n.dds $OUT/$s/$n.dds" ;;
      *) echo "enc $src/$n.png $OUT/$s/$n.dds $(opts "$s")" ;;
    esac
  done < "$f"
done > "$jobs"

one() {
  kind=$1; in=$2; out=$3; shift 3
  [ -s "$out" ] && return
  if [ "$kind" = copy ]; then cp "$in" "$out"; return; fi
  OMP_NUM_THREADS=1 "$ENC" -q -g "$@" "$in" "$out.part.dds" > /dev/null 2>&1 && mv "$out.part.dds" "$out" || { rm -f "$out.part.dds"; echo "FAILED $in"; }
}
export -f one
export ENC
echo "$(wc -l < "$jobs") files"
xargs -P "$JOBS" -L 1 bash -c 'one "$@"' _ < "$jobs"
rm -f "$jobs"
for d in "$OUT"/*/; do echo "$(basename "$d"): $(ls "$d" | wc -l) files"; done
