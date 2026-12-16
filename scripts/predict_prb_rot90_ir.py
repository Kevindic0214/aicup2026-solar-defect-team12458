"""Run 90°-clockwise-rotated ROI and 2x2 ROI-quadrant PRB-FPN inference on landscape Gray IR frames.

Landscape Gray IR test frames (80 frames, notably T2_Gray_Dense_45+ 4-table rotated G03 mosaics
like test_364, 418, 427, 444, 468, 670) contain horizontal bypass-diode strips that unrotated
PRB-FPN scores 0.00 on, but rotated 90° clockwise PRB-FPN detects at conf 0.50-0.93.

Saves mapped full-frame detections to outputs/preds/prb_IR_rot90.json and verifies alignment
against existing yc/ys strip polygons.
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
from shapely.geometry import Polygon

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


def poly_area(pts) -> float:
    return float(Polygon(pts).buffer(0).area)


def nms_poly(dets: list[dict], iou_thr: float = 0.45) -> list[dict]:
    ordered = sorted(dets, key=lambda d: -d["conf"])
    kept = []
    for d in ordered:
        if any(quad_iou(d["points"], k["points"]) >= iou_thr for k in kept):
            continue
        kept.append(d)
    return kept


def detect_rot90_hotspots(
    model, device, imgsz: int, stride: int, names,
    crop_bgr: np.ndarray, offset_x: int, offset_y: int,
    conf_thres: float = 0.20, iou_thres: float = 0.45,
) -> list[dict]:
    """Rotate crop 90° clockwise, run PRB-FPN, and inverse-map hotspot boxes to full frame."""
    h_crop, w_crop = crop_bgr.shape[:2]
    if h_crop < 16 or w_crop < 16 or (crop_bgr > 15).sum() < 200:
        return []
    rot = cv2.rotate(crop_bgr, cv2.ROTATE_90_CLOCKWISE)
    img = letterbox(rot, imgsz, stride=stride)[0]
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
        det[:, :4] = scale_coords(x.shape[2:], det[:, :4], rot.shape).round()
        for *xyxy, conf, cls in det.tolist():
            lbl = names[int(cls)]
            if lbl != "hotspot" or conf < 0.35:
                continue
            rx0, ry0, rx1, ry1 = xyxy
            # Inverse of cv2.ROTATE_90_CLOCKWISE:
            # u_rot = h_crop - 1 - v, v_rot = u -> ux0=ry0, ux1=ry1, uy0=h_crop-rx1, uy1=h_crop-rx0
            ux0 = max(0.0, float(ry0))
            ux1 = min(float(w_crop), float(ry1))
            uy0 = max(0.0, float(h_crop) - float(rx1))
            uy1 = min(float(h_crop), float(h_crop) - float(rx0))
            if ux1 - ux0 < 2 or uy1 - uy0 < 2:
                continue
            fx0, fx1 = round(offset_x + ux0, 1), round(offset_x + ux1, 1)
            fy0, fy1 = round(offset_y + uy0, 1), round(offset_y + uy1, 1)
            pts = [[fx0, fy0], [fx1, fy0], [fx1, fy1], [fx0, fy1]]
            out.append({"label": "hotspot", "conf": round(float(conf), 4), "points": pts})
    return out


def main() -> None:
    t0 = time.time()
    yb = json.loads((ROOT / "outputs" / "preds" / "v2_IR_fold2_test_gray.json").read_text())
    prb_ir = json.loads((ROOT / "outputs" / "preds" / "prb_IR_test.json").read_text())
    yc = json.loads((ROOT / "outputs" / "preds" / "v4_IR_test_cnn.json").read_text())
    ys = json.loads((ROOT / "outputs" / "preds" / "v3_IR_fold2_test_gray_hclf.json").read_text())

    # Identify all Gray IR landscape frames (median w > 1.15 * median h)
    landscape_keys = []
    for k in data.test_keys():
        if "/IR/" not in k:
            continue
        bgr = cv2.imread(str(data.image_path(k)))
        is_ib = np.abs(bgr[:, :, 2].astype(float) - bgr[:, :, 0].astype(float)).mean() > 2.0
        if is_ib:
            continue
        ws, hs = [], []
        for d in yb[k]:
            pts = d.get("points")
            if not pts or d["conf"] < 0.40:
                continue
            xs = [p[0] for p in pts]
            ys_ = [p[1] for p in pts]
            ws.append(max(xs) - min(xs))
            hs.append(max(ys_) - min(ys_))
        if ws and np.median(ws) > 1.15 * np.median(hs):
            landscape_keys.append(k)
    print(f"Selected {len(landscape_keys)} landscape Gray IR frames", flush=True)

    weights = str(PRB_DIR / "runs" / "train" / "pv" / "weights" / "best.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = attempt_load(weights, map_location="cpu").to(device).eval()
    stride = int(model.stride.max())
    imgsz = check_img_size(1280, s=stride)
    names = model.module.names if hasattr(model, "module") else model.names
    print(f"PRB-FPN loaded on {device}, imgsz={imgsz}", flush=True)

    preds = {}
    for idx, k in enumerate(landscape_keys, 1):
        bgr = cv2.imread(str(data.image_path(k)))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        img0 = cv2.merge([gray, gray, gray])
        H, W = gray.shape

        ys_nz, xs_nz = np.where(gray > 15)
        if len(xs_nz) == 0:
            preds[k] = []
            continue
        x0 = max(0, int(xs_nz.min()) - 10)
        x1 = min(W, int(xs_nz.max()) + 10)
        y0 = max(0, int(ys_nz.min()) - 10)
        y1 = min(H, int(ys_nz.max()) + 10)
        roi = img0[y0:y1, x0:x1]
        rh, rw = roi.shape[:2]

        # Pass A: Full ROI rotated 90° clockwise
        raw_dets = detect_rot90_hotspots(model, device, imgsz, stride, names, roi, x0, y0)

        # Pass B: 2x2 ROI quadrants (15px overlap) rotated 90° clockwise for dense frames
        if len(prb_ir[k]) >= 35:
            q_yranges = ((0, min(rh, rh // 2 + 15)), (max(0, rh // 2 - 15), rh))
            q_xranges = ((0, min(rw, rw // 2 + 15)), (max(0, rw // 2 - 15), rw))
            for qy0, qy1 in q_yranges:
                for qx0, qx1 in q_xranges:
                    sub = roi[qy0:qy1, qx0:qx1]
                    raw_dets.extend(
                        detect_rot90_hotspots(model, device, imgsz, stride, names, sub, x0 + qx0, y0 + qy0)
                    )

        prb_areas = [poly_area(d["points"]) for d in prb_ir[k] if d["conf"] >= 0.25]
        if not prb_areas:
            prb_areas = [poly_area(d["points"]) for d in yb[k] if d.get("points") and d["conf"] >= 0.40]
        med_area = float(np.median(prb_areas)) if prb_areas else 0.0

        valid_dets = [
            d for d in raw_dets
            if d["conf"] >= 0.35 and (med_area == 0.0 or 0.35 * med_area <= poly_area(d["points"]) <= 1.65 * med_area)
        ]
        preds[k] = nms_poly(valid_dets, iou_thr=0.45)

        if idx % 20 == 0 or idx == len(landscape_keys):
            print(f"  [IR rot90] {idx}/{len(landscape_keys)} ({time.time() - t0:.1f}s)", flush=True)

    out_path = ROOT / "outputs" / "preds" / "prb_IR_rot90.json"
    out_path.write_text(json.dumps(preds), encoding="utf-8")
    total_hots = sum(len(v) for v in preds.values())
    n_imgs_hit = sum(1 for v in preds.values() if v)
    print(f"wrote {out_path}: {total_hots} hotspots across {n_imgs_hit}/{len(preds)} imgs in {time.time() - t0:.1f}s")

    # Verify inverse rotation mapping on key T2 frames against yc/ys strip polygons
    print("\n=== Alignment check on test_364, 418, 427, 444, 468, 670 ===")
    for fn in ["test_364.jpg", "test_418.jpg", "test_427.jpg", "test_444.jpg", "test_468.jpg", "test_670.jpg"]:
        k = f"test/IR/image/{fn}"
        dets = preds.get(k, [])
        strip_polys = [
            c["points"]
            for c in yc[k]
            if c.get("points") and float(c.get("p_hot", 0.0)) >= 0.30
        ] + [
            s["points"]
            for s in ys[k]
            if s.get("points") and float(s.get("p_hot", 0.0)) >= 0.80
        ]
        matched = []
        for d in dets:
            best_i = max([quad_iou(d["points"], sp) for sp in strip_polys] or [0.0])
            matched.append((round(d["conf"], 3), round(best_i, 3)))
        print(f"  {fn}: rot90_hots={len(dets)}, matches(conf, best_strip_IoU)={matched}")


if __name__ == "__main__":
    main()
