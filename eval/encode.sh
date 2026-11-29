#!/bin/bash
# Encode the textures of every test set of the paper with bc7enc_rdo, with the settings of the paper's runs.
#
# Usage: eval/encode.sh BC7ENC POLY_PNG_DIR GAME_DIR OUT_DIR [JOBS]
#   BC7ENC        the bc7enc executable of bc7enc_rdo (https://github.com/richgel999/bc7enc_rdo)
#   POLY_PNG_DIR  the Poly Haven PNGs (fetch_polyhaven.py)
#   GAME_DIR      the output of prepare_game.py (png/ and orig/)
#   OUT_DIR       receives OUT_DIR/<set>/<name>.dds for the train and test textures of every set in eval/lists
#   BASISU        (environment, optional) the basisu executable of Basis Universal, for the xubc7_poly set; without
#                 it that set is skipped
#
# Encodings (bc7enc_rdo options):  BC1 -1 | BC4 -4 | BC5 -5 | BC7 bc7e -U | BC7 RDO -U -z1.0 -zc256 -zt
#   | BC7 bc7enc -C (bc7enc_poly) | BC7 from Basis Universal's XUBC7 encoder, quality 100 (xubc7_poly)
# BC1, BC4, BC5 and bc7e reproduce the paper's files byte for byte. RDO output depends on the number of threads the
# encoder uses (bc7enc_rdo gives each thread a fixed range of blocks), so by default RDO runs single-threaded (-zt,
# OMP_NUM_THREADS=1), as in the paper's RDO strength sweep. RDO_THREADS=paper (environment) reproduces the paper's
# lambda = 1 RDO files byte for byte instead: 32 encoder threads for bc7_rdo_poly and 24 for bc7_rdo_game, without -zt.
# The single-threaded files differ slightly from the paper's (sizes agree within about 0.03%).
# The *_orig sets are Bistro's shipped DDS files, copied unchanged from GAME_DIR/orig. bc7enc_poly and xubc7_poly are
# used only by LNNSR-max (run_eval.py --max).
set -uo pipefail
if [ $# -lt 4 ]; then sed -n '2,20p' "$0"; exit 2; fi
ENC=$1; POLY=$2; GAME=$3; OUT=$4; JOBS=${5:-8}
BASISU=${BASISU:-}
LISTS=$(cd "$(dirname "$0")" && pwd)/lists

opts() {   # set -> encoder options
  case $1 in
    bc1_*) echo "-1" ;;
    bc4_*) echo "-4" ;;
    bc5_*) echo "-5" ;;
    bc7enc_*) echo "-C" ;;
    bc7_rdo_*) if [ "${RDO_THREADS:-}" = paper ]; then echo "-U -z1.0 -zc256"; else echo "-U -z1.0 -zc256 -zt"; fi ;;
    bc7_*) echo "-U" ;;
  esac
}

threads() {   # set -> encoder threads (OMP_NUM_THREADS)
  case "${RDO_THREADS:-}/$1" in
    paper/bc7_rdo_poly) echo 32 ;;
    paper/bc7_rdo_game) echo 24 ;;
    *) echo 1 ;;
  esac
}

jobs=$(mktemp)
for f in "$LISTS"/*.train "$LISTS"/*.test; do
  s=$(basename "$f"); s=${s%.*}
  if [ "$s" = xubc7_poly ] && [ -z "$BASISU" ]; then continue; fi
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
      xubc7_poly) echo "xubc7 $src/$n.png $OUT/$s/$n.dds" ;;
      *) echo "enc$(threads "$s") $src/$n.png $OUT/$s/$n.dds $(opts "$s")" ;;
    esac
  done < "$f"
done > "$jobs"
[ -z "$BASISU" ] && echo "BASISU not set: skipping xubc7_poly"

one() {
  kind=$1; in=$2; out=$3; shift 3
  [ -s "$out" ] && return
  case $kind in
    copy) cp "$in" "$out" ;;
    xubc7)
      "$BASISU" -xubc7 -quality 100 -xubc7_bc7e_scalar -no_stats -quiet "$in" -output_file "$out.part.ktx2" > /dev/null 2>&1 &&
        "$BASISU" -export_dds BC7 "$out.part.ktx2" -output_file "$out.part.dds" > /dev/null 2>&1 &&
        mv "$out.part.dds" "$out" || echo "FAILED $in"
      rm -f "$out.part.ktx2" "$out.part.dds" ;;
    *)
      OMP_NUM_THREADS=${kind#enc} "$ENC" -q -g "$@" "$in" "$out.part.dds" > /dev/null 2>&1 && mv "$out.part.dds" "$out" ||
        { rm -f "$out.part.dds"; echo "FAILED $in"; } ;;
  esac
}
export -f one
export ENC BASISU
echo "$(wc -l < "$jobs") files"
xargs -P "$JOBS" -L 1 bash -c 'one "$@"' _ < "$jobs"
rm -f "$jobs"
for d in "$OUT"/*/; do echo "$(basename "$d"): $(ls "$d" | wc -l) files"; done
