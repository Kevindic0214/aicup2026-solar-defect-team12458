"""Train a YOLO-seg model for one modality and one fold (or all data).

Usage: uv run python scripts/train_yolo.py --mod EO --fold 0 [--model yolo11s-seg.pt --imgsz 1280 --epochs 60]
       --fold all trains on every training frame (for test inference).
       --resume continues an interrupted run (used on Colab, where sessions can disconnect).
Weights land in outputs/runs/<name>/weights/ next to args.yaml (the full config).
"""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMGSZ = {"EO": 1280, "IR": 640}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", required=True, choices=["EO", "IR"])
    ap.add_argument("--fold", required=True)
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--device", default=None, help="default: cuda if available, else mps, else cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--degrees", type=float, default=45.0, help="random rotation augmentation for tilted test panels")
    ap.add_argument("--scale", type=float, default=0.6, help="scale augmentation for high-altitude dense test frames")
    ap.add_argument("--resume", action="store_true", help="continue from <run>/weights/last.pt if it exists")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    imgsz = args.imgsz or DEFAULT_IMGSZ[args.mod]
    data_yaml = ROOT / "outputs" / "yolo" / args.mod / f"data_{'all' if args.fold == 'all' else 'fold' + args.fold}.yaml"
    name = f"{args.tag}_{args.mod}_fold{args.fold}"
    run_dir = ROOT / "outputs" / "runs" / name
    last = run_dir / "weights" / "last.pt"
    if args.resume and (run_dir / "DONE").exists():
        print("already finished:", run_dir)
        return
    if args.resume and last.exists():  # e.g. after a Colab disconnect; all settings come from the checkpoint
        print("resuming", last)
        YOLO(str(last)).train(resume=True)
        (run_dir / "DONE").write_text("finished\n")
        return
    model = YOLO(args.model)
    model.train(
        data=str(data_yaml), imgsz=imgsz, epochs=args.epochs, batch=args.batch, device=device,
        project=str(ROOT / "outputs" / "runs"), name=name, exist_ok=True, seed=0, deterministic=True,
        workers=args.workers, plots=False, val=args.fold != "all",
        fliplr=0.5, flipud=0.5, degrees=args.degrees, scale=args.scale, mosaic=1.0, close_mosaic=10,
    )
    (run_dir / "DONE").write_text("finished\n")


if __name__ == "__main__":
    main()
