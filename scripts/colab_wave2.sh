#!/bin/bash
# Wave 2 Colab T4 pipeline:
#   1) 6-channel 128x256 2D CNN crop classifiers (ConvNeXt-Tiny, 3-fold group CV + ensemble) for IR hotspot & EO crack
#   2) Optional all-data YOLO11s-seg retrain with degrees=45 + scale=0.6 (set TRAIN_YOLO=1, default 0 for fast ~25 min run)
#   3) Apply 3-fold CNN ensembles to test detections -> build_submission.py -> official kit --check
#
# Usage on Colab T4:
#   bash scripts/colab_wave2.sh
# Or with all-data YOLO retrain too:
#   TRAIN_YOLO=1 bash scripts/colab_wave2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"

ARCH=${ARCH:-convnext_tiny}
EPOCHS=${EPOCHS:-15}
BATCH=${BATCH:-32}
TRAIN_YOLO=${TRAIN_YOLO:-0}
TAG=${TAG:-v4}
DRIVE_DIR=${DRIVE_DIR:-""}
W=$(python -c "import os; print(min(4, os.cpu_count() or 2))")
mkdir -p outputs/logs outputs/preds outputs/crop_clf

# Restore any previously finished checkpoints from Google Drive and sync periodically
SYNC_PID=""
sync_to_drive() {
  if [ -n "$DRIVE_DIR" ] && [ -d "$DRIVE_DIR" ]; then
    mkdir -p "$DRIVE_DIR/outputs/crop_clf" "$DRIVE_DIR/outputs/preds" "$DRIVE_DIR/submissions"
    cp -ru outputs/crop_clf/. "$DRIVE_DIR/outputs/crop_clf/" 2>/dev/null || true
    cp -u outputs/preds/${TAG}_*.json "$DRIVE_DIR/outputs/preds/" 2>/dev/null || true
    cp -ru submissions/*-${TAG}-* "$DRIVE_DIR/submissions/" 2>/dev/null || true
  fi
}
cleanup() {
  if [ -n "$SYNC_PID" ]; then kill "$SYNC_PID" 2>/dev/null || true; fi
  sync_to_drive
}
trap cleanup EXIT

if [ -n "$DRIVE_DIR" ] && [ -d "$DRIVE_DIR/outputs/crop_clf" ]; then
  echo "=== Restoring existing checkpoints from $DRIVE_DIR/outputs/crop_clf ==="
  cp -ru "$DRIVE_DIR/outputs/crop_clf/." outputs/crop_clf/ 2>/dev/null || true
fi
if [ -n "$DRIVE_DIR" ] && [ -d "$DRIVE_DIR" ]; then
  ( while true; do sleep 120; sync_to_drive; done ) &
  SYNC_PID=$!
fi

echo "=== [1/5] Preparing 128x256 module crops (IR & EO) ==="
python scripts/train_crop_clf.py prepare --mod IR
python scripts/train_crop_clf.py prepare --mod EO

echo "=== [2/5] Training 3-fold IR hotspot CNN ($ARCH, $EPOCHS epochs/fold) ==="
python scripts/train_crop_clf.py train --mod IR --arch "$ARCH" --folds 0,1,2 --epochs "$EPOCHS" --batch "$BATCH" --workers "$W" --resume

echo "=== [3/5] Training 3-fold EO crack CNN ($ARCH, $EPOCHS epochs/fold) ==="
python scripts/train_crop_clf.py train --mod EO --arch "$ARCH" --folds 0,1,2 --epochs "$EPOCHS" --batch "$BATCH" --workers "$W" --resume

IR_RAW="outputs/preds/v2_IR_fold2_test_gray.json"
EO_RAW="outputs/preds/v2_EO_fold1_test_roi.json"

if [ "$TRAIN_YOLO" = "1" ] || [ ! -f "$IR_RAW" ] || [ ! -f "$EO_RAW" ]; then
  echo "=== [4/5] Training all-data YOLO11s-seg (degrees=45, scale=0.6) & predicting test ==="
  python scripts/prepare_yolo.py
  python scripts/train_yolo.py --mod IR --fold all --imgsz 640 --batch 8 --epochs 60 --degrees 45 --scale 0.6 --tag "$TAG" --workers "$W" --resume
  python scripts/train_yolo.py --mod EO --fold all --imgsz 1024 --batch 4 --epochs 40 --degrees 45 --scale 0.6 --tag "$TAG" --workers "$W" --resume
  IR_RAW="outputs/preds/${TAG}_IR_foldall_test_gray.json"
  EO_RAW="outputs/preds/${TAG}_EO_foldall_test_roi.json"
  python scripts/predict_yolo.py --weights "outputs/runs/${TAG}_IR_foldall/weights/last.pt" --mod IR --split test --conf 0.1 --nms agnostic --out "$IR_RAW"
  python scripts/predict_yolo.py --weights "outputs/runs/${TAG}_EO_foldall/weights/last.pt" --mod EO --split test --conf 0.1 --nms agnostic --out "$EO_RAW"
else
  echo "=== [4/5] Reusing existing gray+ROI YOLO test polygons ($IR_RAW, $EO_RAW) ==="
fi

echo "=== [5/5] Applying 3-fold CNN ensembles & building submission ==="
python scripts/train_crop_clf.py apply --mod IR --model-dir "outputs/crop_clf/IR_${ARCH}" --preds "$IR_RAW" --min-conf 0.35 --out "outputs/preds/${TAG}_IR_test_cnn.json"
python scripts/train_crop_clf.py apply --mod EO --model-dir "outputs/crop_clf/EO_${ARCH}" --preds "$EO_RAW" --min-conf 0.35 --out "outputs/preds/${TAG}_EO_test_cnn.json"

python -c "
import json
ir_s = json.load(open('outputs/crop_clf/IR_${ARCH}/summary.json'))
eo_s = json.load(open('outputs/crop_clf/EO_${ARCH}/summary.json'))
th = {
    'preds': ['${TAG}_EO_test_cnn.json', '${TAG}_IR_test_cnn.json'],
    'thresholds': {'solar_panel': 0.4, 'crack': 0.1, 'hotspot': 0.1},
    'max_anom': 'auto',
    'area_filter': True,
    'ir_oof': ir_s,
    'eo_oof': eo_s,
}
open('outputs/preds/${TAG}_thresholds.json', 'w').write(json.dumps(th, indent=2))
print('Saved thresholds with OOF summaries:', ir_s, eo_s)
"

python scripts/build_submission.py \
  --preds "outputs/preds/${TAG}_EO_test_cnn.json" "outputs/preds/${TAG}_IR_test_cnn.json" \
  --thresholds "outputs/preds/${TAG}_thresholds.json" \
  --tag "${TAG}-cnn-${ARCH}" \
  --note "6ch 128x256 3-fold ${ARCH} crop CNNs (IR+EO) + gray+ROI YOLO + area_filter + max_anom auto"

SUB=$(ls -d submissions/*-"${TAG}-cnn-${ARCH}" | tail -1)/submission.json
python data/author-kit_1012/make_submission.py --check "$SUB"
echo "=== DONE: $SUB ==="
