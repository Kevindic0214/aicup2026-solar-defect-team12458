"""Train and apply 6-channel 2D CNN single-module classifiers (EO crack / IR hotspot).

Usage:
  1. Prepare cached 128x256 module crops + frame medians from training GT:
     python scripts/train_crop_clf.py prepare --mod EO
     python scripts/train_crop_clf.py prepare --mod IR

  2. Train 3-fold group-wise CV (saves best.pt per fold + oof_preds.json + calibrated OOF threshold):
     python scripts/train_crop_clf.py train --mod EO --arch convnext_tiny --epochs 15 --batch 32
     python scripts/train_crop_clf.py train --mod IR --arch convnext_tiny --epochs 15 --batch 32

  3. Apply 3-fold ensemble to YOLO predictions JSON:
     python scripts/train_crop_clf.py apply --mod EO --model-dir outputs/crop_clf/EO_convnext_tiny \
         --preds outputs/preds/v2_EO_fold1_test_roi.json --out outputs/preds/v4_EO_test_cnn.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from solar import crop_clf, data

ROOT = Path(__file__).resolve().parents[1]
ANOM_LABEL = {"EO": "crack", "IR": "hotspot"}


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    if y.sum() == 0:
        return 0.5, 0.0
    cands = np.unique(np.concatenate([np.linspace(0.1, 0.99, 90), np.quantile(p, np.linspace(0.90, 0.999, 100))]))
    best_t, best_f = 0.5, -1.0
    for t in cands:
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        denom = int(pred.sum()) + int(y.sum())
        f = 2 * tp / denom if denom else 0.0
        if f > best_f:
            best_f, best_t = f, float(t)
    return best_t, best_f


def cmd_prepare(args) -> None:
    t0 = time.time()
    out_dir = ROOT / "outputs" / "crops" / args.mod
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = json.loads((ROOT / "configs" / "folds.json").read_text())["folds"]
    frames = data.train_frames()
    if args.limit:
        frames = frames[:args.limit]
    gt = data.load_labels(frames, modalities=(args.mod,))
    anom = ANOM_LABEL[args.mod]

    meta = []
    for k, objs in gt.items():
        if not objs:
            continue
        stem = Path(k).stem
        fold = str(folds[stem])
        img = crop_clf.read_frame(data.image_path(k), args.mod)
        patches = [crop_clf.warp_module(img, o["points"]) for o in objs]
        med = np.median(np.stack(patches, axis=0), axis=0).astype(np.uint8)
        med_rel = f"{stem}_med.jpg"
        cv2.imwrite(str(out_dir / med_rel), med, [cv2.IMWRITE_JPEG_QUALITY, 92])
        for i, (o, patch) in enumerate(zip(objs, patches)):
            p_rel = f"{stem}_{i:03d}.jpg"
            cv2.imwrite(str(out_dir / p_rel), patch, [cv2.IMWRITE_JPEG_QUALITY, 92])
            meta.append({
                "key": k, "stem": stem, "fold": fold, "idx": i,
                "patch": p_rel, "med": med_rel,
                "y": int(o["label"] == anom),
            })
    (out_dir / "meta.json").write_text(json.dumps(meta))
    n_pos = sum(m["y"] for m in meta)
    print(f"prepared {len(meta)} {args.mod} crops ({n_pos} {anom}) in {out_dir} ({time.time() - t0:.1f}s)")


class CropDataset(Dataset):
    def __init__(self, crop_dir: Path, records: list[dict], augment: bool = False):
        self.crop_dir = crop_dir
        self.records = records
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        patch = cv2.imread(str(self.crop_dir / r["patch"]), cv2.IMREAD_COLOR)
        med = cv2.imread(str(self.crop_dir / r["med"]), cv2.IMREAD_COLOR)
        x = crop_clf.to_6ch_tensor(patch, med, augment=self.augment)
        return x, float(r["y"])


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    model.eval()
    probs = []
    use_amp = device.startswith("cuda")
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x).squeeze(-1)
        probs.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(probs, axis=0) if probs else np.zeros(0, dtype=np.float32)


def train_one_fold(args, fold: str, crop_dir: Path, meta: list[dict], out_dir: Path, device: str) -> np.ndarray:
    tr_recs = [r for r in meta if r["fold"] != fold]
    va_recs = [r for r in meta if r["fold"] == fold]
    pos_recs = [r for r in tr_recs if r["y"] == 1]
    neg_recs = [r for r in tr_recs if r["y"] == 0]
    va_y = np.array([r["y"] for r in va_recs], dtype=np.int64)

    va_loader = DataLoader(CropDataset(crop_dir, va_recs, augment=False),
                           batch_size=args.batch * 2, shuffle=False, num_workers=args.workers, pin_memory=device.startswith("cuda"))

    model = crop_clf.build_model(args.arch, pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight], device=device))
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rng = np.random.default_rng(seed=42 + int(fold))
    best_ap = -1.0
    best_probs = np.zeros(len(va_recs), dtype=np.float32)
    ckpt_path = out_dir / f"fold{fold}_best.pt"

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        # Balanced epoch: repeat positives so every epoch has rich positive gradient + fresh random negatives
        n_pos_sample = max(len(pos_recs) * args.pos_repeat, min(len(neg_recs), 500))
        n_neg_sample = min(len(neg_recs), max(args.neg_per_epoch, n_pos_sample * 3))
        pos_idx = rng.choice(len(pos_recs), size=n_pos_sample, replace=True)
        neg_idx = rng.choice(len(neg_recs), size=n_neg_sample, replace=False)
        ep_recs = [pos_recs[i] for i in pos_idx] + [neg_recs[i] for i in neg_idx]
        tr_loader = DataLoader(CropDataset(crop_dir, ep_recs, augment=True),
                               batch_size=args.batch, shuffle=True, num_workers=args.workers,
                               pin_memory=device.startswith("cuda"), drop_last=False)

        model.train()
        loss_sum, n_seen = 0.0, 0
        for x, y in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x).squeeze(-1)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += float(loss.item()) * len(y)
            n_seen += len(y)
        sched.step()

        probs = predict_loader(model, va_loader, device)
        auc = roc_auc_score(va_y, probs) if va_y.sum() > 0 else 0.0
        ap = average_precision_score(va_y, probs) if va_y.sum() > 0 else 0.0
        t_best, f1_best = best_f1_threshold(va_y, probs)
        mark = ""
        if ap > best_ap:
            best_ap = ap
            best_probs = probs.copy()
            torch.save({"arch": args.arch, "mod": args.mod, "fold": fold, "state_dict": model.state_dict(),
                        "val_ap": ap, "val_auc": auc, "val_f1": f1_best, "val_thr": t_best}, ckpt_path)
            mark = " *"
        print(f"[fold {fold}] ep {ep:02d}/{args.epochs} loss={loss_sum/max(n_seen,1):.4f} "
              f"AUC={auc:.4f} AP={ap:.4f} F1={f1_best:.4f}@{t_best:.2f} ({time.time()-t0:.1f}s){mark}", flush=True)

    return best_probs


def cmd_train(args) -> None:
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    crop_dir = ROOT / "outputs" / "crops" / args.mod
    meta = json.loads((crop_dir / "meta.json").read_text())
    out_dir = Path(args.out) if args.out else ROOT / "outputs" / "crop_clf" / f"{args.mod}_{args.arch}"
    out_dir.mkdir(parents=True, exist_ok=True)

    folds_to_run = args.folds.split(",")
    oof_probs = np.zeros(len(meta), dtype=np.float32)
    oof_mask = np.zeros(len(meta), dtype=bool)

    for fold in folds_to_run:
        ckpt_path = out_dir / f"fold{fold}_best.pt"
        done_path = out_dir / f"fold{fold}_DONE"
        va_indices = [i for i, r in enumerate(meta) if r["fold"] == fold]
        if args.resume and done_path.exists() and ckpt_path.exists():
            print(f"[fold {fold}] already finished ({done_path.name}), evaluating val...")
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            model = crop_clf.build_model(ck["arch"], pretrained=False).to(device)
            model.load_state_dict(ck["state_dict"])
            va_recs = [meta[i] for i in va_indices]
            va_loader = DataLoader(CropDataset(crop_dir, va_recs, augment=False),
                                   batch_size=args.batch * 2, shuffle=False, num_workers=args.workers)
            probs = predict_loader(model, va_loader, device)
        else:
            probs = train_one_fold(args, fold, crop_dir, meta, out_dir, device)
            done_path.write_text("finished\n")
        oof_probs[va_indices] = probs
        oof_mask[va_indices] = True

    y_oof = np.array([meta[i]["y"] for i in range(len(meta)) if oof_mask[i]], dtype=np.int64)
    p_oof = oof_probs[oof_mask]
    oof_auc = float(roc_auc_score(y_oof, p_oof)) if y_oof.sum() > 0 else 0.0
    oof_ap = float(average_precision_score(y_oof, p_oof)) if y_oof.sum() > 0 else 0.0
    thr, oof_f1 = best_f1_threshold(y_oof, p_oof)
    summary = {
        "mod": args.mod, "arch": args.arch, "folds": folds_to_run,
        "oof_auc": round(oof_auc, 4), "oof_ap": round(oof_ap, 4),
        "oof_f1": round(oof_f1, 4), "threshold": round(thr, 4),
        "n_oof": int(len(y_oof)), "n_pos": int(y_oof.sum()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("OOF SUMMARY:", summary)


@torch.no_grad()
def cmd_apply(args) -> None:
    t0 = time.time()
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model_dir = Path(args.model_dir)
    summary = json.loads((model_dir / "summary.json").read_text())
    thr = summary["threshold"] if args.threshold is None else args.threshold
    anom = ANOM_LABEL[args.mod]

    ckpts = sorted(model_dir.glob("fold*_best.pt"))
    if not ckpts:
        raise SystemExit(f"No fold*_best.pt found in {model_dir}")
    models_list = []
    for cp in ckpts:
        ck = torch.load(cp, map_location=device, weights_only=False)
        m = crop_clf.build_model(ck["arch"], pretrained=False).to(device).eval()
        m.load_state_dict(ck["state_dict"])
        models_list.append(m)
    print(f"loaded {len(models_list)} fold models from {model_dir}, thr={thr:.4f}, device={device}")

    preds = json.loads(Path(args.preds).read_text())
    out = {}
    n_anom = 0
    use_amp = device.startswith("cuda")
    p_key = "p_crack" if args.mod == "EO" else "p_hot"

    for k, dets in preds.items():
        dets = [d for d in dets if d["points"] and d["conf"] >= args.min_conf]
        if not dets:
            out[k] = []
            continue
        img = crop_clf.read_frame(data.image_path(k), args.mod)
        patches = [crop_clf.warp_module(img, d["points"]) for d in dets]
        med = np.median(np.stack(patches, axis=0), axis=0).astype(np.uint8)
        xs = torch.stack([crop_clf.to_6ch_tensor(p, med, augment=False) for p in patches], dim=0)

        # Ensemble average over all fold models
        ens_probs = np.zeros(len(dets), dtype=np.float32)
        for m in models_list:
            fold_p = []
            for i in range(0, len(xs), args.batch):
                xb = xs[i:i + args.batch].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = m(xb).squeeze(-1)
                fold_p.append(torch.sigmoid(logits).float().cpu().numpy())
            ens_probs += np.concatenate(fold_p, axis=0) / len(models_list)

        new = []
        for d, pv in zip(dets, ens_probs):
            pv_f = float(pv)
            if pv_f >= thr:
                new.append({"label": anom, "conf": pv_f, "points": d["points"], p_key: pv_f})
                n_anom += 1
            else:
                new.append({"label": "solar_panel", "conf": d["conf"], "points": d["points"], p_key: pv_f})
        out[k] = new

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    print(f"wrote {args.out} ({len(out)} imgs, {n_anom} {anom} at thr {thr:.4f}) in {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--mod", required=True, choices=["EO", "IR"])
    p.add_argument("--limit", type=int, default=0, help="debug: limit number of frames")

    t = sub.add_parser("train")
    t.add_argument("--mod", required=True, choices=["EO", "IR"])
    t.add_argument("--arch", default="convnext_tiny", choices=["convnext_tiny", "resnet34"])
    t.add_argument("--folds", default="0,1,2")
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--pos-weight", type=float, default=2.0)
    t.add_argument("--pos-repeat", type=int, default=4)
    t.add_argument("--neg-per-epoch", type=int, default=4000)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--device", default=None)
    t.add_argument("--out", default=None)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--no-pretrained", action="store_true")

    a = sub.add_parser("apply")
    a.add_argument("--mod", required=True, choices=["EO", "IR"])
    a.add_argument("--model-dir", required=True)
    a.add_argument("--preds", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--threshold", type=float, default=None)
    a.add_argument("--min-conf", type=float, default=0.35)
    a.add_argument("--batch", type=int, default=64)
    a.add_argument("--device", default=None)

    args = ap.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "train":
        cmd_train(args)
    else:
        cmd_apply(args)


if __name__ == "__main__":
    main()
