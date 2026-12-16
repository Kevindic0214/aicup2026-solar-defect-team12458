"""Local reimplementation of the official scorer (evaluation kit README, sections 3.1 and 5-8).

Predictions and ground truth share one format: {image_key: [obj, ...]} with obj = {"label", "points", "reason"?}.
Ground-truth anomaly objects may also carry "category" (root-cause category) for F1_TEXT.
The order of objects inside each image list matters for tie-breaks, exactly as on the platform.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
import shapely
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry

CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALIES = ("hotspot", "crack")
MATCH_IOU = 0.5


def to_geom(points) -> BaseGeometry | None:
    """points -> polygon as the platform reads it. Returns None for an invalid (zero-area) polygon."""
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        g = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    else:
        g = Polygon(pts)
        if not g.is_valid:
            g = g.buffer(0)
    if g.is_empty or g.area <= 0:
        return None
    return g


@dataclass
class ClassStats:
    r_sum: float = 0.0
    s_sum: float = 0.0
    n_gt: int = 0
    n_pred: int = 0

    @property
    def recall(self) -> float:
        return self.r_sum / self.n_gt if self.n_gt else 0.0

    @property
    def precision(self) -> float:
        return self.s_sum / self.n_pred if self.n_pred else 0.0

    @property
    def f1(self) -> float:
        r, p = self.recall, self.precision
        return 2 * r * p / (r + p) if r + p > 0 else 0.0


def _pair_areas(preds: list, gts: list) -> np.ndarray:
    """Intersection-area matrix [n_pred, n_gt]; invalid geometries (None) never overlap."""
    inter = np.zeros((len(preds), len(gts)))
    vp = [i for i, g in enumerate(preds) if g is not None]
    vg = [j for j, g in enumerate(gts) if g is not None]
    if not vp or not vg:
        return inter
    tree = shapely.STRtree([gts[j] for j in vg])
    pi, gi = tree.query([preds[i] for i in vp], predicate="intersects")
    if len(pi):
        a = shapely.area(shapely.intersection(
            np.array([preds[vp[i]] for i in pi], dtype=object),
            np.array([gts[vg[j]] for j in gi], dtype=object)))
        for i, j, v in zip(pi, gi, a):
            inter[vp[i], vg[j]] = v
    return inter


def image_class_scores(pred_geoms: list, gt_geoms: list) -> tuple[list[float], list[float]]:
    """Section 5 steps 1-3 for one image and one class. Returns (r per GT, s per prediction)."""
    n_p, n_g = len(pred_geoms), len(gt_geoms)
    r = [0.0] * n_g
    s = [0.0] * n_p
    if n_p == 0 or n_g == 0:
        return r, s
    inter = _pair_areas(pred_geoms, gt_geoms)
    p_area = [g.area if g is not None else 0.0 for g in pred_geoms]
    g_area = [g.area if g is not None else 0.0 for g in gt_geoms]

    def iou(i, j):
        a = inter[i, j]
        return a / (p_area[i] + g_area[j] - a)

    # 1. recall: per GT, the prediction with the largest intersection (ties -> earliest prediction)
    for j in range(n_g):
        col = inter[:, j]
        if col.max() > 0:
            i = int(np.argmax(col))  # argmax returns the first maximum
            r[j] = iou(i, j) * (col[i] / g_area[j])

    # 2. precision: per prediction, the GT with the largest intersection (ties -> earliest GT)
    target = [-1] * n_p
    for i in range(n_p):
        row = inter[i]
        if row.max() <= 0:
            continue
        j = int(np.argmax(row))
        target[i] = j
        others = [gt_geoms[k] for k in range(n_g) if k != j and row[k] > 0]
        o = 0.0
        if others:
            outside = shapely.difference(shapely.union_all(others), gt_geoms[j])
            o = shapely.area(shapely.intersection(pred_geoms[i], outside)) / p_area[i]
        s[i] = iou(i, j) * (1.0 - o)

    # 3. duplicates: per GT keep the highest s (ties -> earliest prediction), others -> 0
    best: dict[int, int] = {}
    for i in range(n_p):
        j = target[i]
        if j < 0:
            continue
        if j not in best or s[i] > s[best[j]]:
            best[j] = i
    for i in range(n_p):
        if target[i] >= 0 and best[target[i]] != i:
            s[i] = 0.0
    return r, s


def match_anomalies(pred_geoms: list, gt_geoms: list) -> list[tuple[int, int]]:
    """Section 6: greedy one-to-one matching by IoU >= 0.5. Returns (gt_idx, pred_idx) pairs."""
    if not pred_geoms or not gt_geoms:
        return []
    inter = _pair_areas(pred_geoms, gt_geoms)
    cands = []
    for i, pg in enumerate(pred_geoms):
        for j, gg in enumerate(gt_geoms):
            a = inter[i, j]
            if a <= 0:
                continue
            v = a / (pg.area + gg.area - a)
            if v >= MATCH_IOU:
                cands.append((-v, j, i))
    cands.sort()
    used_g, used_p, pairs = set(), set(), []
    for _, j, i in cands:
        if j in used_g or i in used_p:
            continue
        used_g.add(j)
        used_p.add(i)
        pairs.append((j, i))
    return pairs


def is_blank(reason) -> bool:
    return reason is None or not isinstance(reason, str) or not reason.strip()


def text_score_from_s(per_category: dict[str, list[float]], categories: Iterable[str]) -> tuple[float, float]:
    """Section 7.5. per_category: s values of matched GTs. Returns (raw, F1_TEXT)."""
    cats = list(categories)
    if not cats:
        return 0.0, 0.0
    means = []
    for k in cats:
        vals = per_category.get(k, [])
        if not vals:
            return 0.0, 0.0
        m = sum(vals) / len(vals)
        if m <= 0:
            return 0.0, 0.0
        means.append(m)
    raw = len(means) / sum(1.0 / m for m in means)
    return raw, min(max((raw - 0.30) / 0.40, 0.0), 1.0)


SentenceScorer = Callable[[str, list[str]], float]


@dataclass
class Result:
    score: float
    f1_tiou: float
    f1_text: float | None
    per_class: dict[str, ClassStats] = field(default_factory=dict)
    text_raw: float | None = None
    matched: dict[str, int] = field(default_factory=dict)
    n_anomaly_gt: dict[str, int] = field(default_factory=dict)
    category_means: dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        parts = [f"score={self.score:.4f}", f"F1_TIoU={self.f1_tiou:.4f}",
                 "F1_TEXT=" + ("n/a" if self.f1_text is None else f"{self.f1_text:.4f}")]
        for c, st in self.per_class.items():
            parts.append(f"{c}: F1={st.f1:.4f} R={st.recall:.4f} P={st.precision:.4f} gt={st.n_gt} pred={st.n_pred}")
        for c in ANOMALIES:
            if c in self.n_anomaly_gt:
                parts.append(f"matched {c}: {self.matched.get(c, 0)}/{self.n_anomaly_gt[c]}")
        if self.category_means:
            parts.append("category means: " + ", ".join(f"{k}={v:.3f}" for k, v in sorted(self.category_means.items())))
        return "\n".join(parts)


def evaluate(pred: dict, gt: dict, images: Iterable[str] | None = None,
             refs: dict[str, list[str]] | None = None, sentence_scorer: SentenceScorer | None = None) -> Result:
    """Score `pred` against `gt` over `images` (default: all GT keys).

    F1_TEXT is computed only when `refs` (category -> reference sentences) and `sentence_scorer` are given;
    GT anomaly objects then need a "category" field. Otherwise f1_text is None and score uses F1_TEXT = 0.
    """
    keys = list(gt.keys()) if images is None else list(images)
    stats = {c: ClassStats() for c in CLASSES}
    do_text = refs is not None and sentence_scorer is not None
    s_by_cat: dict[str, list[float]] = {}
    cats_present: set[str] = set()
    matched = {c: 0 for c in ANOMALIES}
    n_anom = {c: 0 for c in ANOMALIES}

    for key in keys:
        g_objs = gt.get(key, [])
        p_objs = pred.get(key, [])
        for c in CLASSES:
            g_c = [o for o in g_objs if o["label"] == c]
            p_c = [o for o in p_objs if o["label"] == c]
            g_geo = [to_geom(o["points"]) for o in g_c]
            p_geo = [to_geom(o["points"]) for o in p_c]
            r, s = image_class_scores(p_geo, g_geo)
            st = stats[c]
            st.r_sum += sum(r)
            st.s_sum += sum(s)
            st.n_gt += len(g_c)
            st.n_pred += len(p_c)
            if c in ANOMALIES:
                n_anom[c] += len(g_c)
                pairs = match_anomalies(p_geo, g_geo)
                matched[c] += len(pairs)
                if do_text:
                    for o in g_c:
                        cats_present.add(o["category"])
                    for j, i in pairs:
                        reason = p_c[i].get("reason")
                        if is_blank(reason):
                            val = 0.0
                        else:
                            val = sentence_scorer(reason.strip(), refs[g_c[j]["category"]])
                            if not math.isfinite(val):
                                val = 0.0
                        s_by_cat.setdefault(g_c[j]["category"], []).append(val)

    active = [c for c in CLASSES if stats[c].n_gt > 0 or stats[c].n_pred > 0]
    f1_tiou = sum(stats[c].f1 for c in active) / len(active) if active else 0.0
    raw = f1_text = None
    cat_means = {}
    if do_text:
        raw, f1_text = text_score_from_s(s_by_cat, sorted(cats_present))
        cat_means = {k: sum(v) / len(v) for k, v in s_by_cat.items()}
    score = 0.7 * f1_tiou + 0.3 * (f1_text or 0.0)
    return Result(score, f1_tiou, f1_text, stats, raw, matched, n_anom, cat_means)
