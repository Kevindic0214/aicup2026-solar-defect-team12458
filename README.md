# AI CUP 2026 太陽能板瑕疵檢測與根因分析：TEAM_12458 程式碼

This repository holds the complete code of TEAM_12458's final submission. It covers preprocessing, training, inference, fusion rules and root-cause text. The report explains the method; this README explains how to run it.

- Final upload: v10, 2026-11-22 23:39 (Taipei). Public 0.8531768, Private 0.8571502.
- Pipeline: official PRB-FPN-CSP detector, plus two team-trained models (YOLO11s-seg module segmenters and 6-channel ConvNeXt-Tiny crop classifiers), plus an IR logistic-regression classifier. Rule-based late fusion combines them. The official Qwen2.5-0.5B SFT model writes the reasons.
- Every threshold applies to all test images alike. There is no per-image branch and no manual editing of predictions.

## 1. What is not in this repository

| Item | Why | How to get it |
|---|---|---|
| Competition data (train, test, supplement) | Organizer NDA | AIdea data tab. Extract into `data/` (layout below). |
| Official baseline `aicup_pv_baseline` (code + PRB-FPN and Qwen SFT weights) | Organizer-provided. We use it unmodified. | AIdea data tab. Place it at `external/aicup_pv_baseline/`. |
| Team weights (YOLO11s-seg, ConvNeXt-Tiny) | Too large for git | [Google Drive](https://drive.google.com/drive/folders/19DYWgVa2R7JbFeP-Xz86O8vp49Hp_2fX?usp=sharing). Download the whole folder; it is the `weights/` folder itself. |

Expected layout after setup:

```
data/9_16_train_set/train/{EO,IR}/{image,label}/
data/9_30_test_set/test/{EO,IR}/image/
data/SolarDefectDataset_supplement/train_groups.csv
external/aicup_pv_baseline/{prb,reason,weights,...}      # official baseline, unmodified
weights/yolo/v1_EO_fold1/{args.yaml,weights/best.pt}
weights/yolo/v1_IR_fold2/{args.yaml,weights/best.pt}
weights/crop_clf/{EO,IR}_convnext_tiny/{fold0,fold1,fold2}_best.pt, summary.json
```

Check the weight files against the SHA-256 values in `WEIGHTS.md`.

## 2. Environment

- Python 3.12 with [uv](https://docs.astral.sh/uv/). `uv sync` installs the exact versions in `uv.lock`.
- Tested on macOS (Apple M5, PyTorch MPS / CPU) for inference, and on Google Colab (Tesla T4, CUDA) for training. On Colab, use `pip install -r requirements-colab.txt` on top of the preinstalled torch.
- Ultralytics telemetry is off: `uv run yolo settings sync=False`.

## 3. Inference from released weights (reproduces the final upload)

```bash
uv sync
./run_inference.sh
```

The script runs eight stages and writes `submissions/20261122-v10-ib-cnn-tilted-clean/submission.json`. A full run takes about 31 minutes on an Apple M5, summed from separate measurements: 931 s for everything except stage 4, plus 375 s (IR) and 568 s (EO) for the ConvNeXt step, which is the slowest. With `SKIP_CNN=1`, which reuses saved ConvNeXt outputs, it takes about 15 minutes.

| Stage | Script | Output in `outputs/preds/` |
|---|---|---|
| 1 PRB-FPN, full frames (imgsz 1280, conf 0.05, IoU 0.45) | `predict_prb.py` | `prb_{EO,IR}_test.json` |
| 2 YOLO11s-seg with ROI crop, masks to 4-point quads | `predict_yolo.py` | `v2_EO_fold1_test_roi.json`, `v2_IR_fold2_test_gray.json` |
| 3 IR logistic-regression hotspot features (threshold 0.75) | `hotspot_clf.py apply` | `v3_IR_fold2_test_gray_hclf.json` |
| 4 ConvNeXt-Tiny 3-fold ensembles (EO crack, IR hotspot) | `train_crop_clf.py apply` | `v4_{EO,IR}_test_cnn.json` |
| 5 PRB-FPN on 90-degree rotated IR and 2x2 quadrants | `predict_prb_rot90_ir.py`, `predict_prb_t3_quads.py` | `prb_IR_rot90.json`, `prb_{EO,IR}_t3_quads.json` | (uses the outputs of stages 1-4)
| 6 EO crack calibration (p_crack >= 0.25) | `calibrate_v4_eo.py` | `v4_EO_test_cal.json` |
| 7 Candidate reason sentences from training labels | baseline `reason/build_sft_data.py` | `outputs/prb_work/sft_data/candidates.json` |
| 8 Fusion rules + Qwen reasons | `build_v10_ib_cnn_tilted_clean.py` | `submissions/.../submission.json` |

Validate the output with the official kit: `python make_submission.py --check submission.json`.

### What we verified (2026-12-16)

- Stage 8 run on the saved intermediate files gives a `submission.json` byte-identical to the uploaded file (SHA-256 `c4e4d609...b10b8c`).
- Stage 3's model refits to the identical file: `hotspot_clf.py fit --train-folds 0,1,2` gives exactly `configs/hotspot_clf_v2.json`.
- Stages 1 to 3 and 5 to 7, re-run from weights, match the saved intermediate files. The detections and labels are identical; coordinates differ by at most 1 px and confidences by less than 1e-4. The differences come from detection order and float rounding.
- Full run of `./run_inference.sh` from weights, with stage 4 replaced by the saved ConvNeXt outputs (`SKIP_CNN=1`), took 931 s on an Apple M5 (peak RSS 4.0 GB). The resulting `submission.json` has the same 64,054 objects as the upload, with identical labels and reasons and identical hotspot and crack polygons. Only `solar_panel` vertices differ, by at most 1 px, in 16 of 1,392 images. Scoring it against the uploaded file as if that were ground truth gives F1_TIoU 0.99988.
- Stage 4 (ConvNeXt) re-run from the released weights on Apple MPS in FP32 (IR 375 s, EO 568 s). The saved outputs came from a Colab T4 run with FP16 autocast, so the probabilities differ slightly: the 99th-percentile absolute difference is 0.012 for IR and 0.003 for EO, and 9 of 25,555 IR modules differ by more than 0.05.
- **Full from-weights run (all 8 stages, including the step above):** the result passes the official format check and has 64,054 objects. Compared with the uploaded file, one IR module (`test_011`) changes from hotspot to solar_panel and every other label and reason is the same. Scoring it against the uploaded file as if that were ground truth gives F1_TIoU 0.99964 (hotspot recall 0.9986, crack 1.0).

## 4. Training

All models use group-wise folds from `configs/folds.json`. Frames from one shooting group never appear in both train and validation. Rebuild the folds with `uv run python scripts/make_folds.py`.

```bash
# YOLO data (labelme polygons -> YOLO-seg labels, per-fold lists)
uv run python scripts/prepare_yolo.py

# YOLO11s-seg, from the COCO-pretrained yolo11s-seg.pt
uv run python scripts/train_yolo.py --mod EO --fold 1 --imgsz 1024 --epochs 40 --batch 4 --workers 2 --degrees 0 --scale 0.5   # Colab T4, 59 min
uv run python scripts/train_yolo.py --mod IR --fold 2 --imgsz 640  --epochs 60 --batch 8 --degrees 0 --scale 0.5               # see note below

# IR logistic-regression hotspot classifier (CPU, seconds); gives exactly configs/hotspot_clf_v2.json
uv run python scripts/hotspot_clf.py fit --train-folds 0,1,2 --out outputs/hotspot/clf_all_v2.json

# ConvNeXt-Tiny 6-channel crop classifiers (Colab T4, about 39 min IR + 43 min EO)
uv run python scripts/train_crop_clf.py prepare --mod IR
uv run python scripts/train_crop_clf.py prepare --mod EO
uv run python scripts/train_crop_clf.py train --mod IR --arch convnext_tiny --folds 0,1,2 --epochs 15 --batch 32
uv run python scripts/train_crop_clf.py train --mod EO --arch convnext_tiny --folds 0,1,2 --epochs 15 --batch 32
```

Notes:
- `--fold 1` trains on folds 0 and 2 and validates on fold 1. The final system uses these fold models directly; there is no all-data retrain.
- The released IR YOLO weights come from a run on Apple MPS that was stopped by hand after epoch 48 of 60. The kept `best.pt` is from epoch 12, picked by Ultralytics' validation fitness. A full 60-epoch run would probably pick a different epoch.
- `scripts/colab_wave2.sh` is the Colab driver we used for the ConvNeXt training. It syncs outputs to a private Drive folder (`DRIVE_DIR`).
- GPU training is not bit-deterministic, so retrained weights will give slightly different scores. The released weights are the ones behind the final upload.

## 5. Disclosure

The fusion thresholds were tuned version by version using the Public leaderboard, group-wise validation, and observation of predictions on the (unlabeled) test images, partly with the help of Claude Code. Docstrings and comments in `build_v10_ib_cnn_tilted_clean.py`, `predict_prb_rot90_ir.py` and others name the test frames we looked at. The code contains no logic that branches on a test file name; the file names in `predict_prb_rot90_ir.py` appear only in a diagnostic print. The report (section 肆.六) gives the full disclosure.

## 6. External resources

See `docs/external-resources.md` for every package, pretrained model and service used, with licenses.
