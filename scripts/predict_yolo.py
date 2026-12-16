"""Run a trained YOLO-seg model and save raw detections (label, conf, 4-point polygon) as JSON.

Usage:
  uv run python scripts/predict_yolo.py --weights outputs/runs/v1_IR_fold2/weights/best.pt --mod IR --fold 2
  uv run python scripts/predict_yolo.py --weights ... --mod EO --split test
Output: outputs/preds/<run>_<val fold k|test>.json  {image_key: [{label, conf, points}]}
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from solar import data
from solar.postprocess import mask_to_quad, nonblack_mask

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"EO": ["solar_panel", "crack"], "IR": ["solar_panel", "hotspot"]}
DEFAULT_IMGSZ = {"EO": 1280, "IR": 640}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--mod", required=True, choices=["EO", "IR"])
    ap.add_argument("--fold", default=None, help="predict this fold's validation frames")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--out", default=None)
    ap.add_argument("--nms", default="agnostic", choices=["agnostic", "class"],
                    help="class: per-class NMS, so an anomaly box survives under the panel box of the same module")
    ap.add_argument("--multi-label", action="store_true",
                    help="keep every class score above --conf for each box (as Ultralytics val does), not only the "
                         "top class; the anomaly score of a module is usually below its panel score")
    ap.add_argument("--no-roi-crop", action="store_true",
                    help="disable automatic connected-component non-black ROI cropping on small-ROI frames")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if args.split == "test":
        keys = [k for k in data.test_keys() if f"/{args.mod}/" in k]
        tag = "test"
    else:
        folds = json.loads((ROOT / "configs" / "folds.json").read_text())["folds"]
        keys = [data.key("train", args.mod, f) for f in data.train_frames() if str(folds[f]) == str(args.fold)]
        tag = f"val{args.fold}"
    run = Path(args.weights).parents[1].name
    out = Path(args.out) if args.out else ROOT / "outputs" / "preds" / f"{run}_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.multi_label:
        import functools
        import types

        import ultralytics.models.yolo.detect.predict as det_predict
        mod = det_predict.nms
        det_predict.nms = types.SimpleNamespace(
            **{**vars(mod), "non_max_suppression": functools.partial(mod.non_max_suppression, multi_label=True)})
    model = YOLO(args.weights)
    names = NAMES[args.mod]
    if args.imgsz is None:  # default to the training image size recorded next to the weights
        import yaml
        args.imgsz = yaml.safe_load((Path(args.weights).parents[1] / "args.yaml").read_text())["imgsz"]
    def predict_one(crop_img: np.ndarray, crop_nb: np.ndarray, ox: int = 0, oy: int = 0) -> list[dict]:
        r = model.predict(crop_img, imgsz=args.imgsz, conf=args.conf, device=device,
                          retina_masks=True, agnostic_nms=args.nms == "agnostic", max_det=500, verbose=False)[0]
        dets = []
        if r.masks is not None:
            masks = r.masks.data.cpu().numpy() > 0.5
            for m, c, p in zip(masks, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                quad = mask_to_quad((m & crop_nb.astype(bool)).astype(np.uint8))
                if quad is not None and (ox or oy):
                    quad = [[pt[0] + ox, pt[1] + oy] for pt in quad]
                dets.append({"label": names[int(c)], "conf": float(p), "points": quad})
        return dets

    preds = {}
    for k in keys:
        img = cv2.imread(str(data.image_path(k)))
        nb = nonblack_mask(img)
        if args.mod == "IR":
            # Normalize false-color (Ironbow) IR test frames to 3-channel grayscale matching training IR
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        use_roi = False
        crops = []
        if not args.no_roi_crop and nb.any():
            k_dil = max(15, int(min(h, w) * 0.035)) | 1
            dil = cv2.dilate(nb, np.ones((k_dil, k_dil), np.uint8))
            n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(dil)
            min_area = 500 if args.mod == "EO" else 150
            comps = [i for i in range(1, n_lbl) if stats[i, cv2.CC_STAT_AREA] >= min_area]
            if comps:
                max_span = max(max(stats[i, cv2.CC_STAT_WIDTH] / w, stats[i, cv2.CC_STAT_HEIGHT] / h) for i in comps)
                if max_span < 0.72:
                    use_roi = True
                    pad = 24 if args.mod == "EO" else 12
                    for i in comps:
                        x, y, bw, bh = stats[i, :4]
                        x0, y0 = max(0, int(x) - pad), max(0, int(y) - pad)
                        x1, y1 = min(w, int(x + bw) + pad), min(h, int(y + bh) + pad)
                        comp_nb = ((nb[y0:y1, x0:x1] > 0) & (labels[y0:y1, x0:x1] == i)).astype(np.uint8)
                        crop = img[y0:y1, x0:x1].copy()
                        crop[comp_nb == 0] = 0
                        crops.append((crop, comp_nb, x0, y0))
        if use_roi:
            dets = []
            for crop, comp_nb, x0, y0 in crops:
                dets.extend(predict_one(crop, comp_nb, x0, y0))
        else:
            dets = predict_one(img, nb, 0, 0)
        preds[k] = dets
    out.write_text(json.dumps(preds))
    print("wrote", out, len(preds), "images")


if __name__ == "__main__":
    main()
