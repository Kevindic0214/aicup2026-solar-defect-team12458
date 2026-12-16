#!/usr/bin/env bash
# Test-set inference from released weights to submissions/<date>-v10/submission.json.
# Prerequisites (see README): data/ and external/aicup_pv_baseline/ in place, weights/ downloaded, `uv sync` done.
# Set SKIP_CNN=1 to reuse existing outputs/preds/v4_{EO,IR}_test_cnn.json instead of running the ConvNeXt step.
set -euo pipefail
cd "$(dirname "$0")"
W=${WEIGHTS_DIR:-weights}
P=outputs/preds
mkdir -p "$P"
t0=$(date +%s)
step() { echo; echo "=== $1  ($(( $(date +%s) - t0 ))s elapsed)"; }

step "1/8 PRB-FPN (official baseline weights), full frames"
uv run python scripts/predict_prb.py --mod EO --out "$P/prb_EO_test.json"
uv run python scripts/predict_prb.py --mod IR --out "$P/prb_IR_test.json"

step "2/8 YOLO11s-seg (team weights): EO fold1 @1024, IR fold2 @640"
uv run python scripts/predict_yolo.py --weights "$W/yolo/v1_EO_fold1/weights/best.pt" --mod EO --split test --imgsz 1024 --conf 0.1 --out "$P/v2_EO_fold1_test_roi.json"
uv run python scripts/predict_yolo.py --weights "$W/yolo/v1_IR_fold2/weights/best.pt" --mod IR --split test --imgsz 640 --conf 0.05 --out "$P/v2_IR_fold2_test_gray.json"

step "3/8 IR statistical hotspot classifier (logistic regression, threshold 0.75)"
uv run python scripts/hotspot_clf.py apply --model configs/hotspot_clf_v2.json --preds "$P/v2_IR_fold2_test_gray.json" --threshold 0.75 --out "$P/v3_IR_fold2_test_gray_hclf.json"

if [ "${SKIP_CNN:-0}" != "1" ]; then
  step "4/8 ConvNeXt-Tiny 6-channel crop classifiers (3-fold ensembles)"
  uv run python scripts/train_crop_clf.py apply --mod IR --model-dir "$W/crop_clf/IR_convnext_tiny" --preds "$P/v2_IR_fold2_test_gray.json" --min-conf 0.35 --out "$P/v4_IR_test_cnn.json"
  uv run python scripts/train_crop_clf.py apply --mod EO --model-dir "$W/crop_clf/EO_convnext_tiny" --preds "$P/v2_EO_fold1_test_roi.json" --min-conf 0.35 --out "$P/v4_EO_test_cnn.json"
else
  step "4/8 skipped (SKIP_CNN=1)"
fi

step "5/8 PRB-FPN 90-degree rotated IR pass and 2x2 quadrant pass"
uv run python scripts/predict_prb_rot90_ir.py
uv run python scripts/predict_prb_t3_quads.py

step "6/8 EO crack calibration (p_crack >= 0.25)"
uv run python scripts/calibrate_v4_eo.py --cnn "$P/v4_EO_test_cnn.json" --yolo "$P/v2_EO_fold1_test_roi.json" --out "$P/v4_EO_test_cal.json"

step "7/8 Root-cause candidate sentences from training labels (official baseline script)"
uv run python external/aicup_pv_baseline/reason/build_sft_data.py --train-root data/9_16_train_set/train --out outputs/prb_work/sft_data

step "8/8 Fusion rules + Qwen2.5-0.5B SFT root-cause text -> submission"
uv run python scripts/build_v10_ib_cnn_tilted_clean.py

echo; echo "done in $(( $(date +%s) - t0 ))s"
