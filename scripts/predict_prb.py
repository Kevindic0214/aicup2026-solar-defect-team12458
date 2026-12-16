"""Run official PRB-FPN-CSP detector (best.pt) on test EO and grayscale-normalized IR images.

Saves detections in our standard JSON format: {image_key: [{label, conf, points}]}.
Runs on CUDA / Apple MPS / CPU without requiring extra plotting packages (seaborn/einops).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PRB_DIR = ROOT / "external" / "aicup_pv_baseline" / "prb"

# Lightweight stubs for unused plotting/MobileViT imports inside PRB's legacy YOLOv7 codebase
sys.modules.setdefault("seaborn", types.ModuleType("seaborn"))
_ein = types.ModuleType("einops")
_ein.rearrange = lambda *a, **k: None
sys.modules.setdefault("einops", _ein)
sys.path.insert(0, str(PRB_DIR))

from models.experimental import attempt_load  # noqa: E402
from utils.datasets import letterbox  # noqa: E402
from utils.general import check_img_size, non_max_suppression, scale_coords  # noqa: E402

from solar import data  # noqa: E402

ALLOWED = {"EO": {"solar_panel", "crack"}, "IR": {"solar_panel", "hotspot"}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(PRB_DIR / "runs" / "train" / "pv" / "weights" / "best.pt"))
    ap.add_argument("--mod", required=True, choices=["EO", "IR"])
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = attempt_load(args.weights, map_location="cpu").to(device).eval()
    stride = int(model.stride.max())
    imgsz = check_img_size(args.imgsz, s=stride)
    names = model.module.names if hasattr(model, "module") else model.names
    allowed = ALLOWED[args.mod]
    print(f"PRB-FPN loaded on {device}, imgsz={imgsz}, names={names}, mod={args.mod}", flush=True)

    keys = [k for k in data.test_keys() if f"/{args.mod}/" in k]
    preds = {}
    for idx, k in enumerate(keys, 1):
        img0 = cv2.imread(str(data.image_path(k)))
        if args.mod == "IR":
            # Same BT.601 grayscale conversion as tools/ir_gray.py
            g = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
            img0 = cv2.merge([g, g, g])
        h0, w0 = img0.shape[:2]
        img = letterbox(img0, imgsz, stride=stride)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, HWC to CHW
        img = np.ascontiguousarray(img)
        x = torch.from_numpy(img).to(device).float() / 255.0
        if x.ndimension() == 3:
            x = x.unsqueeze(0)

        with torch.no_grad():
            raw = model(x, augment=False)[0]
        # NMS on CPU (MPS NMS can be quirky for legacy YOLOv7)
        det = non_max_suppression(raw.cpu(), args.conf, args.iou, agnostic=False)[0]
        dets = []
        if len(det):
            det[:, :4] = scale_coords(x.shape[2:], det[:, :4], img0.shape).round()
            for *xyxy, conf, cls in det.tolist():
                lbl = names[int(cls)]
                if lbl not in allowed:
                    continue
                x0, y0, x1, y1 = max(0.0, xyxy[0]), max(0.0, xyxy[1]), min(float(w0), xyxy[2]), min(float(h0), xyxy[3])
                if x1 - x0 < 1 or y1 - y0 < 1:
                    continue
                pts = [[round(x0, 1), round(y0, 1)], [round(x1, 1), round(y0, 1)],
                       [round(x1, 1), round(y1, 1)], [round(x0, 1), round(y1, 1)]]
                dets.append({"label": lbl, "conf": round(float(conf), 4), "points": pts})
        preds[k] = dets
        if idx % 100 == 0 or idx == len(keys):
            print(f"  [{args.mod}] {idx}/{len(keys)} ({time.time() - t0:.1f}s)", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(preds), encoding="utf-8")
    print(f"wrote {out} ({len(preds)} imgs) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
