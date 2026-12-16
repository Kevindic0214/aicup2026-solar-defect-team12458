"""Second-stage EO crack classification from within-frame relative visual embeddings.

Warps every detected EO module quadrilateral to a canonical portrait patch (64x128), extracts
pretrained YOLOv11s backbone embeddings (avg+max pool, 1024-d, L2-normalized), and compares
each module against the other modules of the same frame:
  - emb_rel = emb_i - median_other_emb  (1024-d)
  - [cos_dist_med, top2_nn_dist]        (2-d unsupervised outlier distances)

Because every module is warped to a canonical rectangle and compared only against its same-frame
neighbors, the classifier is invariant to panel scale, camera altitude, lighting, and image position
(eliminating whole-image YOLO layout shortcut overfitting and double-module false positives).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

DST = np.array([[0, 0], [63, 0], [63, 127], [0, 127]], dtype=np.float32)
PATCH_SIZE = (64, 128)  # (width, height)
CLIP = (-10.0, 10.0)


def order_quad(pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) != 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    tr, bl = pts[np.argmin(diff)], pts[np.argmax(diff)]
    quad = np.array([tl, tr, br, bl], dtype=np.float32)
    if np.linalg.norm(tr - tl) > np.linalg.norm(bl - tl):
        quad = np.array([tr, br, bl, tl], dtype=np.float32)
    return quad


def warp_module(img: np.ndarray, pts) -> np.ndarray:
    M = cv2.getPerspectiveTransform(order_quad(pts), DST)
    return cv2.warpPerspective(img, M, PATCH_SIZE, flags=cv2.INTER_LINEAR)


class BackboneEmbedder:
    """Frozen YOLOv11s-seg backbone (layers 0..9) returning L2-normalized 1024-d embeddings."""

    def __init__(self, weights: str | Path = "yolo11s-seg.pt", device: str | None = None, batch_size: int = 256):
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.batch_size = batch_size
        yolo = YOLO(str(weights))
        self.backbone = torch.nn.Sequential(*list(yolo.model.model[:10])).to(self.device).eval()

    @torch.no_grad()
    def embed(self, patches: list[np.ndarray]) -> np.ndarray:
        if not patches:
            return np.zeros((0, 1024), dtype=np.float32)
        outs = []
        for i in range(0, len(patches), self.batch_size):
            batch = patches[i:i + self.batch_size]
            arr = np.stack([cv2.cvtColor(p, cv2.COLOR_BGR2RGB) for p in batch], axis=0)
            x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().to(self.device) / 255.0
            feat = self.backbone(x)
            emb = torch.cat([feat.mean(dim=(2, 3)), feat.amax(dim=(2, 3))], dim=1).cpu().numpy()
            outs.append(emb)
        embs = np.concatenate(outs, axis=0)
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-6
        return (embs / norms).astype(np.float32)


def frame_relative_features(embs_n: np.ndarray) -> np.ndarray:
    """Turn N x D L2-normalized embeddings from one EO frame into N x (D+2) relative features."""
    n, d = embs_n.shape
    out = np.zeros((n, d + 2), dtype=np.float32)
    if n < 3:
        return out
    # Vectorized leave-one-out similarity matrix (N x N)
    sims = embs_n @ embs_n.T
    np.fill_diagonal(sims, -2.0)
    k = min(2, n - 1)
    top_k = np.partition(sims, -k, axis=1)[:, -k:]
    top2_dist = 1.0 - top_k.mean(axis=1)

    # Frame median (fast approximation: for n >= 10, full median ~= LOO median; exact LOO for small n)
    if n >= 12:
        med = np.median(embs_n, axis=0)
        med = med / (np.linalg.norm(med) + 1e-6)
        out[:, :d] = embs_n - med
        out[:, d] = 1.0 - (embs_n @ med)
    else:
        for i in range(n):
            others = np.delete(embs_n, i, axis=0)
            med = np.median(others, axis=0)
            med = med / (np.linalg.norm(med) + 1e-6)
            out[i, :d] = embs_n[i] - med
            out[i, d] = 1.0 - float(np.dot(embs_n[i], med))
    out[:, d + 1] = top2_dist
    return np.clip(np.nan_to_num(out), *CLIP)


def predict_proba(model: dict, x: np.ndarray) -> np.ndarray:
    z = (x.astype(np.float64) - np.asarray(model["mean"])) / np.asarray(model["scale"])
    logits = z @ np.asarray(model["coef"]) + model["intercept"]
    logits = np.clip(logits, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-logits))
