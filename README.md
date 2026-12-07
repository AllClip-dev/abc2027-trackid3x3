# RIVAL — supplementary material for Submission 142 (revised)

Code, detector checkpoint, court calibration and recorded VLM answers for the predictions we submitted to the
[TrackID3x3 Challenge](https://sites.google.com/view/abc2027-trackid3x3-challenge/the-challenge) (ABC 2027).
The predictions give the position and identity (team, jersey number) of the six players in every frame of a 3x3
basketball video.

```
video ─ RF-DETR ─ BoT-SORT ──────────────────────────────┐
  └─ VLM every 15 frames ─ roster-constrained Viterbi ─ identity assignment ─ occlusion box re-drawing (VLM) ─ court projection
```

The VLM is GPT-6 Astra, called with `codex exec`. Every call is automatic, and no frame is annotated or corrected by hand.

## Evaluated configuration and later experiments

The challenge evaluated the configuration in the first column. It is the configuration called RIVAL in the revised
paper, and this README reproduces it. Our November 10 supplementary material described the configuration in the second
column, which we built after the submission and which was not evaluated in the challenge.

| | **Evaluated submission (RIVAL)** | Post-submission variant (not evaluated) |
|---|---|---|
| Detector | RF-DETR Medium fine-tuned on six training videos (IMG_0105–0109, IMG_0111). IMG_0110 selects the checkpoint, and IMG_0104 is excluded. `checkpoint/trackid3x3_rfdetr_medium768_6videos.pth` | Fine-tuned on all eight training videos (`trackid3x3_rfdetr_medium768_all8.pth` of the November 10 material) |
| Occlusion intervals | `occlusion_fix.py segments --trigger height` (default) | `--trigger bottom` |
| Court calibration | `calibration/court_registration.csv`: the file distributed with the Final challenge set on October 12, 2026, before the organizers' correction of October 21 | the same file |
| Everything else | identical | identical |

The submitted files are `records/submitted/IMG_0114.txt` (SHA-256 `3ed352c1…`) and `IMG_0115.txt` (`924716…`).

## Downloads

The checkpoint, the calibration and the recorded answers are not in the git tree. Release
[v1.1](https://github.com/AllClip-dev/abc2027-trackid3x3/releases/tag/v1.1) holds:

- `trackid3x3_submission142_supplementary_v2.zip`: everything below (code, `checkpoint/`, `calibration/`, `records/`).
- `trackid3x3_rfdetr_medium768_6videos.pth`: put it in `checkpoint/`.
- `court_registration.csv`: put it in `calibration/`.

The eight-video checkpoint of the post-submission variant is in Release
[v1.0](https://github.com/AllClip-dev/abc2027-trackid3x3/releases/tag/v1.0).

## Contents

| Path | What it is |
|---|---|
| `train/` | Detector training: `prepare_dataset.py`, `resize_pretrain.py`, `train_rfdetr.py` |
| `scripts/ft_detect.py`, `track_from_npz.py` | Detection and BoT-SORT tracking |
| `scripts/extract_astra_frames.py`, `run_astra_clips.py`, `resume_astra.sh` | Frame sampling and VLM calls |
| `scripts/astra_identity.py`, `sync_astra.py`, `sync_and_render.py` | Roster Viterbi, assignment to tracks, court projection |
| `scripts/occlusion_fix.py` | Box re-drawing in occlusion intervals |
| `scripts/make_submission.py`, `eval_ti_hota.py` | Submission files, TI-HOTA |
| `prompts/` | VLM prompts (`rendered_nocolor/` holds the roster of each video). No bib colour is given to the VLM. |
| `checkpoint/` | The detector checkpoint of the evaluated submission (SHA-256 `3e25d6a5…`) |
| `calibration/court_registration.csv` | The court calibration used for the submission (SHA-256 `302b67ed…`) |
| `records/` | Recorded VLM answers, tracker outputs and submitted files, and `reproduce.sh` (section A) |

## Setup

```bash
pip install -r requirements.txt   # rfdetr, trackers, supervision, opencv, scipy
```

The VLM steps need the Codex CLI, logged in to an account with GPT-6 Astra access. Download the videos from the
official [TrackID3x3](https://github.com/open-starlab/TrackID3x3) page. `Outdoor.png` below is the court image of
the official tutorial. It is only drawn on (minimap), but `sync_and_render.py` reads it whenever
`--court-registration` is given.

## A. Rebuilding the submitted files from the recorded answers (no VLM, no GPU, about 10 s)

```bash
pip install -r records/requirements.txt   # numpy, scipy, opencv, supervision
bash records/reproduce.sh "<TrackID3x3>/Final challenge" <Outdoor.png> [python]
```

Expected output:

```
IMG_0114: identical to the evaluated submission
IMG_0115: identical to the evaluated submission
3ed352c194c1295779cf81a354b74d5a6bf95c0d3df28f47c688ae5627a8adea  IMG_0114.txt
924716276cad598add662ff7adf307988a79eff22f6be38dc5cdfe4d35db067b  IMG_0115.txt
```

`reproduce.sh` runs steps 3–5 of section B on the recorded answers. It reads the calibration in `calibration/`,
not the one in the Final challenge folder.

| Path in `records/` | What it is |
|---|---|
| `vlm_identity/<video>/results.jsonl` | Identity estimation, one record per VLM call: `clip` (batch), `frames`, `prompt_file`, `prompt_sha`, `model`, `reasoning_effort`, `raw_answer` and `parsed`. Failed calls (parse or schema errors, usage limits) are kept. They were re-sent automatically with the same prompt, and only successful records are used. IMG_0114: 57 records for 52 batches. IMG_0115: 63 records for 53 batches. |
| `vlm_identity/<video>/batches/<clip>.json` | Manifest of each batch: video size, fps and the frame indices of its images (every 15th frame, 16 frames per batch, one frame shared with the next batch). |
| `vlm_occlusion/<video>/segments.json`, `<segment>/manifest.json` | Occlusion intervals (`--trigger height`; 49 for IMG_0114, 48 for IMG_0115) and, per interval, the identity, frame range, crop window and the frames shown to the VLM. |
| `vlm_occlusion/<video>/results.jsonl` | Box re-drawing answers. IMG_0114 has 50 calls for 49 intervals, and IMG_0115 has 49 calls for 48. In each video one call failed (exit code 1, no answer) and was re-sent with the same prompt. No answer was reused from another run. |
| `tracks/<video>_tracks.json` | Tracker output used, from `checkpoint/` and BoT-SORT. GPU inference is not guaranteed to be bit-identical, so the outputs used are included. |
| `submitted/` | The evaluated submission files. |

`prompt_sha` is the first 16 hex digits of SHA-256(prompt file + `json.dumps(teams, sort_keys=True)`) with
teams = `{"TEAM_A": "T1", "TEAM_A_COLOR": "unused", "TEAM_B": "T2", "TEAM_B_COLOR": "unused"}`
(`run_astra_clips.py`). It is `1246eb7e4665281a` for IMG_0114 and `71290f77db101235` for IMG_0115 in every record,
and it is reproduced from `prompts/rendered_nocolor/`.

## B. Running the whole pipeline for the evaluated configuration (per video `V`: IMG_0114, IMG_0115)

```bash
D="path/to/TrackID3x3/Final challenge"; REG=calibration/court_registration.csv; COURT=path/to/Outdoor.png; mkdir -p work/$V
# 1. detection + tracking (GPU)
python scripts/ft_detect.py --video "$D/$V.MP4" --checkpoint checkpoint/trackid3x3_rfdetr_medium768_6videos.pth \
  --resolution 768 --model medium --no-tta --out work/$V/det.npz
python scripts/track_from_npz.py --video "$D/$V.MP4" --detections work/$V/det.npz --out work/$V/tracks.json
# 2. VLM identity samples: 16 frames per call, one frame shared between calls
python scripts/extract_astra_frames.py --videos "$D/$V.MP4" --out-root work/vlm_$V \
  --every-n-frames 15 --batch-size 16 --batch-overlap 1
TEAM_A_NAME=T1 TEAM_B_NAME=T2 bash scripts/resume_astra.sh work/vlm_$V prompts/rendered_nocolor/$V.txt unused unused
# 3. identities -> tracks
ARGS=(--video "$D/$V.MP4" --tracks work/$V/tracks.json --astra-results work/vlm_$V/results.jsonl
      --clip $V --identity viterbi --court-registration "$REG" --court-image "$COURT" --cut-metric jump --ambig-margin 0.3 --ambig-mode foot --no-video)
python scripts/sync_and_render.py "${ARGS[@]}" --out-dir work/$V/base
# 4. occlusion box re-drawing (box-height trigger)
python scripts/occlusion_fix.py segments --trigger height --ident-boxes work/$V/base/ident_boxes.json \
  --video "$D/$V.MP4" --out work/occl_$V
python scripts/occlusion_fix.py run --root work/occl_$V --prompt-file "$PWD/prompts/astra_occlusion_fix.txt"
python scripts/occlusion_fix.py boxes --root work/occl_$V --ident-boxes work/$V/base/ident_boxes.json \
  --court-registration "$REG" --out work/$V/fix.json --min-move-cm 30
# 5. final output
python scripts/sync_and_render.py "${ARGS[@]}" --override-boxes work/$V/fix.json --out-dir work/$V/final
python scripts/make_submission.py --pred work/$V/final/predictions.csv --video $V --out-dir submission
```

`occlusion_fix.py run` changes into the interval folder, so give the prompt file as an absolute path. Keep `work/`
outside any directory that has an `AGENTS.md`, because Codex also reads that file. VLM answers can differ between
runs; with the recorded answers, steps 3–5 give the submitted files byte for byte (section A).

**Training the detector**: `python train/resize_pretrain.py --src rf-detr-medium.pth --resolution 768 --out rf-detr-medium-768.pth`,
then `train/prepare_dataset.py --data-root <TrackID3x3> --out <ds> --every-n 2` (without `--train-all`: six videos for
training, IMG_0110 for validation, IMG_0104 held out; 35,751 training images) and
`train/train_rfdetr.py --dataset-dir <ds> --output-dir <run> --resolution 768 --epochs 30 --lr-scheduler cosine --early-stopping-patience 100 --pretrain rf-detr-medium-768.pth`.
The checkpoint is `checkpoint_best_total.pth` of the run (best on the validation video).

## Changes from the November 10 supplementary material

- The README now reproduces the evaluated submission (six-video detector, `--trigger height`). The November 10 README
  described the post-submission variant (eight-video detector, `--trigger bottom`).
- Added: the six-video detector checkpoint, the court calibration used, and the recorded VLM answers with
  `records/reproduce.sh`.
- Step 3 now passes `--court-image`, which the November 10 README omitted (step 3 stopped with an error without it).
- `scripts/render_prompt.py` only renders the colour-free prompts used for the submission.
- For double-blind review, identifying names were removed from comments and help texts of `scripts/sync_astra.py`
  and `scripts/ft_detect.py`, and local and server paths were replaced in the records (`prompt_file` and video paths,
  which are not read by `reproduce.sh`). The checkpoint keeps only the model weights and training arguments, with the
  dataset and output paths cleared; the weights are unchanged. The only code change renames a module imported by an
  option of `sync_astra.py` (`--court-keypoints`) that this pipeline does not use.

## Citation

If you use the data, cite the TrackID3x3 dataset (Yamada et al., ACM MMSports 2025, [doi:10.1145/3728423.3759400](https://doi.org/10.1145/3728423.3759400)).
