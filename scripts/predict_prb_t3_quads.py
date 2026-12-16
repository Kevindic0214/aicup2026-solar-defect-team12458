"""Run PRB-FPN-CSP on 2x2 quadrants of T3 grayscale medium-density mosaic frames (20-44 panels).

Maps quadrant detections back to full-frame 4-point polygons, saves:
  - outputs/preds/prb_EO_t3_quads.json
  - outputs/preds/prb_IR_t3_quads.json
and reports newly recovered cracks/hotspots (conf >= 0.45) absent from full-frame PRB predictions.
"""

from __future__ import annotations

import json
import os
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PRB_DIR = ROOT / "external" / "aicup_pv_baseline" / "prb"

sys.modules.setdefault("seaborn", types.ModuleType("seaborn"))
_ein = types.ModuleType("einops")
_ein.rearrange = lambda *a, **k: None
sys.modules.setdefault("einops", _ein)
sys.path.insert(0, str(PRB_DIR))

from models.experimental import attempt_load  # noqa: E402
from utils.datasets import letterbox  # noqa: E402
from utils.general import check_img_size, non_max_suppression, scale_coords  # noqa: E402

from solar import data  # noqa: E402
from solar.postprocess import quad_iou  # noqa: E402

ALLOWED = {"EO": {"solar_panel", "crack"}, "IR": {"solar_panel", "hotspot"}}


def detect_crop(model, device, imgsz: int, stride: int, names, allowed: set[str], crop_bgr: np.ndarray,
                conf_thres: float = 0.15, iou_thres: float = 0.45) -> list[tuple[str, float, list[float]]]:
    h0, w0 = crop_bgr.shape[:2]
    img = letterbox(crop_bgr, imgsz, stride=stride)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)
    x = torch.from_numpy(img).to(device).float() / 255.0
    if x.ndimension() == 3:
        x = x.unsqueeze(0)
    with torch.no_grad():
        raw = model(x, augment=False)[0]
    det = non_max_suppression(raw.cpu(), conf_thres, iou_thres, agnostic=False)[0]
    out = []
    if det is not None and len(det):
        det[:, :4] = scale_coords(x.shape[2:], det[:, :4], crop_bgr.shape).round()
        for *xyxy, conf, cls in det.tolist():
            lbl = names[int(cls)]
            if lbl not in allowed:
                continue
            bx0, by0 = max(0.0, xyxy[0]), max(0.0, xyxy[1])
            bx1, by1 = min(float(w0), xyxy[2]), min(float(h0), xyxy[3])
            if bx1 - bx0 < 1 or by1 - by0 < 1:
                continue
            out.append((lbl, float(conf), [bx0, by0, bx1, by1]))
    return out


def main() -> None:
    t0 = time.time()
    prb_eo_full = json.loads((ROOT / "outputs" / "preds" / "prb_EO_test.json").read_text())
    prb_ir_full = json.loads((ROOT / "outputs" / "preds" / "prb_IR_test.json").read_text())

    # Identify T3 grayscale mosaic frames with 20 <= full-frame EO PRB panels (conf >= 0.25) <= 44
    t3_frames = []
    for k in data.test_keys():
        if "/EO/" not in k:
            continue
        ik = k.replace("/EO/", "/IR/")
        ibgr = cv2.imread(str(data.image_path(ik)))
        is_ib = np.abs(ibgr[:, :, 2].astype(float) - ibgr[:, :, 0].astype(float)).mean() > 2.0
        if is_ib:
            continue
        n_prb = sum(1 for d in prb_eo_full[k] if d["conf"] >= 0.25)
        if 20 <= n_prb <= 44:
            t3_frames.append(Path(k).name)
    print(f"Selected {len(t3_frames)} T3 frames for 2x2 quadrant inference", flush=True)

    weights = str(PRB_DIR / "runs" / "train" / "pv" / "weights" / "best.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = attempt_load(weights, map_location="cpu").to(device).eval()
    stride = int(model.stride.max())
    imgsz = check_img_size(1280, s=stride)
    names = model.module.names if hasattr(model, "module") else model.names
    print(f"PRB-FPN loaded on {device}, imgsz={imgsz}", flush=True)

    preds = {"EO": {}, "IR": {}}
    new_anoms = {"EO": [], "IR": []}

    for mod, anom_lbl, full_map in (("EO", "crack", prb_eo_full), ("IR", "hotspot", prb_ir_full)):
        t_mod = time.time()
        allowed = ALLOWED[mod]
        full_anoms_by_k = full_map
        for idx, fn in enumerate(t3_frames, 1):
            k = f"test/{mod}/image/{fn}"
            img0 = cv2.imread(str(data.image_path(k)))
            if mod == "IR":
                g = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
                img0 = cv2.merge([g, g, g])
            H, W = img0.shape[:2]
            dets = []
            for y0, y1 in ((0, H // 2), (H // 2, H)):
                for x0, x1 in ((0, W // 2), (W // 2, W)):
                    crop = img0[y0:y1, x0:x1]
                    if (crop > 15).sum() < 500:
                        continue
                    for lbl, conf, (bx0, by0, bx1, by1) in detect_crop(model, device, imgsz, stride, names, allowed, crop):
                        fx0, fy0 = round(x0 + bx0, 1), round(y0 + by0, 1)
                        fx1, fy1 = round(x0 + bx1, 1), round(y0 + by1, 1)
                        pts = [[fx0, fy0], [fx1, fy0], [fx1, fy1], [fx0, fy1]]
                        dets.append({"label": lbl, "conf": round(conf, 4), "points": pts})
                        if lbl == anom_lbl and conf >= 0.45:
                            full_same = [d for d in full_anoms_by_k[k] if d["label"] == anom_lbl]
                            best_full_conf = max(
                                [d["conf"] for d in full_same if quad_iou(pts, d["points"]) >= 0.40] or [0.0]
                            )
                            if best_full_conf < 0.25:
                                new_anoms[mod].append((k, round(conf, 4), round(best_full_conf, 4), pts))
            preds[mod][k] = dets
            if idx % 32 == 0 or idx == len(t3_frames):
                print(f"  [{mod}] {idx}/{len(t3_frames)} ({time.time() - t_mod:.1f}s)", flush=True)

        out_path = ROOT / "outputs" / "preds" / f"prb_{mod}_t3_quads.json"
        out_path.write_text(json.dumps(preds[mod]), encoding="utf-8")
        print(f"wrote {out_path} ({len(preds[mod])} imgs)", flush=True)

    for mod in ("EO", "IR"):
        print(f"\nNewly found {mod} quad anomalies (conf>=0.45, full_PRB<0.25): {len(new_anoms[mod])}")
        for k, qc, fc, pts in new_anoms[mod]:
            cx = sum(p[0] for p in pts) / 4
            cy = sum(p[1] for p in pts) / 4
            print(f"  {k} quad_conf={qc:.4f} full_conf={fc:.4f} center=({cx:.0f},{cy:.0f})")

    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
