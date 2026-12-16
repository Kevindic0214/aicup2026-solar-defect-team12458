"""Second-stage IR hotspot classifier: fit on GT modules, apply to YOLO module detections.

  fit:   uv run python scripts/hotspot_clf.py fit --train-folds 0,1 --out outputs/hotspot/clf_f01.json
         (logistic regression on relative intensity features of GT polygons; threshold = F1-best on the training folds)
  apply: uv run python scripts/hotspot_clf.py apply --model outputs/hotspot/clf_f01.json \
             --preds outputs/preds/v1_IR_fold2_val2.json --out outputs/preds/v1_IR_fold2_val2_hclf.json
         Every detected module (any YOLO label) is relabelled: hotspot if p >= threshold (conf = p, always above the
         0.5 anomaly threshold used downstream, and used to rank hotspots for --max-anom), else solar_panel with its
         YOLO confidence.
Training uses GT polygons only, so it is cheap (CPU, seconds) and needs no GPU.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from solar import data, hotspot

ROOT = Path(__file__).resolve().parents[1]


def read_ir_intensity(path: Path) -> np.ndarray:
    """Read IR frame as grayscale luminance (matches training gray IR and FLIR Ironbow luminance)."""
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def gt_modules(folds_keep: set[str]) -> tuple[np.ndarray, np.ndarray]:
    folds = json.loads((ROOT / "configs" / "folds.json").read_text())["folds"]
    frames = [f for f in data.train_frames() if str(folds[f]) in folds_keep]
    gt = data.load_labels(frames, modalities=("IR",))
    rows, ys = [], []
    for k, objs in gt.items():
        gray = read_ir_intensity(data.image_path(k))
        for o, r in zip(objs, hotspot.frame_features(gray, [o["points"] for o in objs])):
            if r is not None:
                rows.append(r)
                ys.append(int(o["label"] == "hotspot"))
    return hotspot.feature_matrix(rows), np.array(ys)


def f1(y: np.ndarray, p: np.ndarray) -> float:
    tp = int((p & (y == 1)).sum())
    return 2 * tp / max(int(p.sum()) + int(y.sum()), 1)


def fit(args) -> None:
    x, y = gt_modules(set(args.train_folds.split(",")))
    sc = StandardScaler().fit(x)
    lr = LogisticRegression(C=args.C, class_weight="balanced", max_iter=5000).fit(sc.transform(x), y)
    model = {"features": hotspot.FEATURES, "clip": hotspot.CLIP, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
             "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "C": args.C,
             "train_folds": args.train_folds, "n_train": int(len(y)), "n_hot": int(y.sum())}
    p = hotspot.predict_proba(model, x)
    cands = np.quantile(p, np.linspace(0.9, 0.9995, 300))
    model["threshold"] = float(max(cands, key=lambda t: f1(y, p >= t)))
    model["train_f1"] = round(f1(y, p >= model["threshold"]), 4)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, indent=1))
    print("wrote", out, {k: model[k] for k in ("threshold", "train_f1", "n_train", "n_hot")})


def apply(args) -> None:
    model = json.loads(Path(args.model).read_text())
    thr = model["threshold"] if args.threshold is None else args.threshold
    preds = json.loads(Path(args.preds).read_text())
    out, n_hot = {}, 0
    for k, dets in preds.items():
        dets = [d for d in dets if d["points"] and d["conf"] >= args.min_conf]
        gray = read_ir_intensity(data.image_path(k))
        feats = hotspot.frame_features(gray, [d["points"] for d in dets])
        new = []
        for d, r in zip(dets, feats):
            p = float(hotspot.predict_proba(model, hotspot.feature_matrix([r]))[0]) if r is not None else 0.0
            if p >= thr:
                new.append({"label": "hotspot", "conf": p, "points": d["points"], "p_hot": p})
                n_hot += 1
            else:
                new.append({"label": "solar_panel", "conf": d["conf"], "points": d["points"], "p_hot": p})
        out[k] = new
    Path(args.out).write_text(json.dumps(out))
    print("wrote", args.out, len(out), "images,", n_hot, "hotspots at threshold", round(thr, 4))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fit")
    a.add_argument("--train-folds", required=True, help="comma list, or 0,1,2 for the final model")
    a.add_argument("--C", type=float, default=0.1)
    a.add_argument("--out", required=True)
    b = sub.add_parser("apply")
    b.add_argument("--model", required=True)
    b.add_argument("--preds", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--threshold", type=float, default=None, help="override the model's threshold")
    b.add_argument("--min-conf", type=float, default=0.1, help="drop YOLO modules below this confidence first")
    args = ap.parse_args()
    fit(args) if args.cmd == "fit" else apply(args)


if __name__ == "__main__":
    main()
