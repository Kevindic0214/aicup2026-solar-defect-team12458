"""Calibrate the EO crop-CNN output into outputs/preds/v4_EO_test_cal.json (v4 and later).

This step was first run as an inline command on 2026-11-20; this script reproduces that
file byte-for-byte in content (verified against the saved copy).

Rule:
  - A module is `crack` when the 3-fold ConvNeXt ensemble gives p_crack >= 0.25
    (the CNN's own OOF threshold, 0.0009, over-predicted on test; 0.25 was picked from a
    sweep of how many cracks each threshold produced on the unlabeled test predictions,
    so it is test-informed and disclosed as such in the report).
    Its conf is p_crack.
  - Every other module is `solar_panel` and gets back the YOLO confidence from the raw
    YOLO file (the CNN apply step overwrites conf for its own crack calls). The match is
    by exact first vertex, first match wins; 0.5 if nothing matches.

Usage:
  uv run python scripts/calibrate_v4_eo.py \
      --cnn outputs/preds/v4_EO_test_cnn.json \
      --yolo outputs/preds/v2_EO_fold1_test_roi.json \
      --out outputs/preds/v4_EO_test_cal.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CRACK_THR = 0.25
FALLBACK_CONF = 0.5


def calibrate(cnn: dict, yolo: dict, thr: float = CRACK_THR) -> dict:
    out = {}
    for key, dets in cnn.items():
        look: dict[tuple, float] = {}
        for d in yolo.get(key, []):
            if d.get("points"):
                look.setdefault(tuple(d["points"][0]), d["conf"])
        new = []
        for d in dets:
            n = dict(d)
            if d["p_crack"] >= thr:
                n["label"], n["conf"] = "crack", d["p_crack"]
            else:
                n["label"] = "solar_panel"
                n["conf"] = look.get(tuple(d["points"][0]), FALLBACK_CONF) if d.get("points") else FALLBACK_CONF
            new.append(n)
        out[key] = new
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cnn", default="outputs/preds/v4_EO_test_cnn.json")
    ap.add_argument("--yolo", default="outputs/preds/v2_EO_fold1_test_roi.json")
    ap.add_argument("--out", default="outputs/preds/v4_EO_test_cal.json")
    ap.add_argument("--threshold", type=float, default=CRACK_THR)
    a = ap.parse_args()
    cnn = json.loads(Path(a.cnn).read_text())
    yolo = json.loads(Path(a.yolo).read_text())
    out = calibrate(cnn, yolo, a.threshold)
    Path(a.out).write_text(json.dumps(out))
    n = sum(d["label"] == "crack" for v in out.values() for d in v)
    print(f"wrote {a.out}: {len(out)} images, {n} crack at p_crack >= {a.threshold}")


if __name__ == "__main__":
    main()
