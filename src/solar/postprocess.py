"""Turn instance masks into 4-point module polygons, and raw detections into submission objects."""

from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Polygon

NONBLACK_THR = 10


def nonblack_mask(img: np.ndarray) -> np.ndarray:
    return (img.max(axis=2) > NONBLACK_THR).astype(np.uint8)


def mask_to_quad(mask: np.ndarray) -> list[list[float]] | None:
    """Largest contour of a binary mask -> 4-point polygon (approxPolyDP, fallback minAreaRect)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 4:
        return None
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(-1, 2).astype(float).tolist()
    return cv2.boxPoints(cv2.minAreaRect(c)).astype(float).tolist()


def quad_iou(a, b) -> float:
    pa, pb = Polygon(a).buffer(0), Polygon(b).buffer(0)
    inter = pa.intersection(pb).area
    return inter / (pa.area + pb.area - inter + 1e-9)


def to_submission(dets: list[dict], thresholds: dict[str, float], reasons: dict[str, str],
                  replace_iou: float = 0.5, max_anom: int | str | None = None,
                  area_filter: bool = False) -> list[dict]:
    """dets: [{'label', 'conf', 'points'}]. Keep detections above their class threshold.

    max_anom keeps at most that many anomalies of each class per image (highest confidence first).
    Pass 'auto' to scale the cap with module density: max(2, n_modules // 20).

    area_filter drops anomaly detections whose polygon area is outside [0.35, 1.65]x the frame's median module area
    (eliminating double-module boxes and tiny fragments on dense test frames).

    An anomaly that is kept replaces every kept solar_panel overlapping it at IoU >= replace_iou, because an anomalous
    module must carry only its anomaly label.
    """
    kept = [d for d in sorted(dets, key=lambda d: -d["conf"])
            if d["points"] is not None and d["conf"] >= thresholds.get(d["label"], 0.0)]
    if area_filter and len(kept) >= 4:
        areas = [Polygon(d["points"]).buffer(0).area for d in kept]
        med_area = float(np.median(areas))
        if med_area > 0:
            kept = [d for d, a in zip(kept, areas)
                    if d["label"] == "solar_panel" or (0.35 * med_area <= a <= 1.65 * med_area)]
    if max_anom is not None:
        cap = max(2, len(kept) // 20) if max_anom == "auto" else int(max_anom)
        seen: dict[str, int] = {}
        capped = []
        for d in kept:  # sorted by confidence
            if d["label"] != "solar_panel":
                seen[d["label"]] = seen.get(d["label"], 0) + 1
                if seen[d["label"]] > cap:
                    continue
            capped.append(d)
        kept = capped
    anoms = [d for d in kept if d["label"] != "solar_panel"]
    out = []
    for d in kept:
        if d["label"] == "solar_panel" and any(quad_iou(d["points"], a["points"]) >= replace_iou for a in anoms):
            continue
        o = {"label": d["label"], "points": d["points"]}
        if d["label"] != "solar_panel":
            o["reason"] = reasons[d["label"]]
        out.append(o)
    return out
