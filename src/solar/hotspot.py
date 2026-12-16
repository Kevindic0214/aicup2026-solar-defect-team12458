"""IR hotspot classification from module intensity features (second stage after the YOLO module detector).

IR frames are 8-bit grayscale (white-hot). Absolute brightness differs between shooting sessions, so the classifier
uses only features relative to the other modules in the same frame (see experiments/2026-11-17-hotspot-features.md).
The model is a standardized logistic regression stored as plain JSON (no pickle), so it ships with the code.
"""

import cv2
import numpy as np

ERODE = 1  # px removed from the polygon border (1 px avoids chopping off border hotspots on dense 65-104 module IR frames)
REL_BASE = ["mean", "p50", "p95", "p99", "max", "in_p99_med", "in_max_med", "hot_frac10"]
FEATURES = [f"rel_{f}" for f in REL_BASE]
CLIP = (-20.0, 50.0)


def module_mask(shape, pts) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(pts)).astype(np.int32)], 1)
    if ERODE:
        m = cv2.erode(m, np.ones((2 * ERODE + 1, 2 * ERODE + 1), np.uint8))
    return m.astype(bool)


def module_stats(vals: np.ndarray) -> dict:
    p = np.percentile(vals, [5, 25, 50, 75, 95, 99])
    med = p[2]
    return {
        "n_px": int(vals.size), "mean": float(vals.mean()), "std": float(vals.std()),
        "p5": p[0], "p50": med, "p95": p[4], "p99": p[5], "max": float(vals.max()),
        # inside-module contrast: how far the hottest part sits above the module's own median
        "in_p99_med": p[5] - med, "in_max_med": float(vals.max()) - med, "in_p95_med": p[4] - med,
        "in_iqr": p[3] - p[1],
        "hot_frac10": float((vals > med + 10).mean()), "hot_frac20": float((vals > med + 20).mean()),
    }


def frame_features(gray: np.ndarray, polys: list) -> list[dict | None]:
    """Features for each polygon of one IR frame; None where the polygon covers fewer than 30 pixels."""
    rows: list[dict | None] = []
    for pts in polys:
        vals = gray[module_mask(gray.shape, pts)]
        rows.append(module_stats(vals.astype(np.float32)) if vals.size >= 30 else None)
    valid = [r for r in rows if r is not None]
    # contrast against the other modules of the same frame (robust z-score, leave-one-out median and MAD)
    for f in REL_BASE:
        v = np.array([r[f] for r in valid])
        for i, r in enumerate(valid):
            others = np.delete(v, i)
            if others.size < 2:
                r[f"rel_{f}"] = 0.0
                continue
            med = np.median(others)
            mad = np.median(np.abs(others - med)) * 1.4826 + 1.0
            r[f"rel_{f}"] = float((r[f] - med) / mad)
    return rows


def feature_matrix(rows: list[dict]) -> np.ndarray:
    x = np.array([[r.get(f, 0.0) for f in FEATURES] for r in rows], dtype=np.float64)
    return np.clip(np.nan_to_num(x), *CLIP)


def predict_proba(model: dict, x: np.ndarray) -> np.ndarray:
    z = (x - np.asarray(model["mean"])) / np.asarray(model["scale"])
    return 1.0 / (1.0 + np.exp(-(z @ np.asarray(model["coef"]) + model["intercept"])))
