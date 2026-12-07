#!/usr/bin/env bash
# Rebuild the evaluated submission files (IMG_0114.txt, IMG_0115.txt) from the recorded VLM answers,
# without calling the VLM and without a GPU (steps 3-5 of the README, with the recorded answers in place of
# steps 2 and 4 "run").
#
#   pip install -r records/requirements.txt
#   bash records/reproduce.sh "<TrackID3x3>/Final challenge" <court image> [python]
#
# "Final challenge" is only used for the video paths. Its court_registration.csv is NOT read: the submission used
# the version distributed on October 12, 2026, which is in calibration/ (the organizers corrected the file on
# October 21).
# <court image>: Outdoor.png of the official TrackID3x3 tutorial. It is only drawn on (minimap), but
# sync_and_render.py reads it whenever the court registration is given, also with --no-video.
set -euo pipefail
DATA=$(cd "$1" && pwd); COURT_IMG=$(cd "$(dirname "$2")" && pwd)/$(basename "$2"); PY=${3:-python}
cd "$(dirname "$0")"
CODE=../scripts; REG=../calibration/court_registration.csv; OUT=out; rm -rf "$OUT"; mkdir -p "$OUT/submission"
for V in IMG_0114 IMG_0115; do
  ARGS=(--video "$DATA/$V.MP4" --tracks tracks/${V}_tracks.json --astra-results vlm_identity/$V/results.jsonl
        --clip $V --identity viterbi --court-registration "$REG" --court-image "$COURT_IMG"
        --cut-metric jump --ambig-margin 0.3 --ambig-mode foot --no-video)
  "$PY" $CODE/sync_and_render.py "${ARGS[@]}" --out-dir "$OUT/$V/base" > "$OUT/$V.base.log"
  "$PY" $CODE/occlusion_fix.py boxes --root vlm_occlusion/$V --ident-boxes "$OUT/$V/base/ident_boxes.json" \
    --court-registration "$REG" --out "$OUT/$V/fix.json" --min-move-cm 30 > "$OUT/$V.boxes.log"
  "$PY" $CODE/sync_and_render.py "${ARGS[@]}" --override-boxes "$OUT/$V/fix.json" --out-dir "$OUT/$V/final" > "$OUT/$V.final.log"
  "$PY" $CODE/make_submission.py --pred "$OUT/$V/final/predictions.csv" --video $V --out-dir "$OUT/submission" > /dev/null
  if cmp -s "$OUT/submission/$V.txt" submitted/$V.txt; then echo "$V: identical to the evaluated submission"; else echo "$V: DIFFERS"; fi
done
(cd "$OUT/submission" && shasum -a 256 IMG_0114.txt IMG_0115.txt)
