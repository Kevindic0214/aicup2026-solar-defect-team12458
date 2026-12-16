"""Convert labelme training labels to a YOLO-seg dataset per modality, with fold lists.

Output: outputs/yolo/<MOD>/{images,labels}/<frame>.{jpg,txt} (images are symlinks),
        outputs/yolo/<MOD>/fold<k>_{train,val}.txt, all.txt, and data_fold<k>.yaml / data_all.yaml.
Class ids per modality: EO {0: solar_panel, 1: crack}; IR {0: solar_panel, 1: hotspot}.
Usage: uv run python scripts/prepare_yolo.py
"""

import json
import os
from pathlib import Path

from solar import data

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "yolo"
CLASSES = {"EO": ["solar_panel", "crack"], "IR": ["solar_panel", "hotspot"]}


def main() -> None:
    folds = json.loads((ROOT / "configs" / "folds.json").read_text())["folds"]
    frames = data.train_frames()
    for mod, names in CLASSES.items():
        d = OUT / mod
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "labels").mkdir(parents=True, exist_ok=True)
        for fr in frames:
            lab = json.loads((data.TRAIN_DIR / "train" / mod / "label" / f"{fr}.json").read_text(encoding="utf-8"))
            w, h = lab["imageWidth"], lab["imageHeight"]
            lines = []
            for s in lab["shapes"]:
                cls = names.index(s["label"])
                pts = " ".join(f"{min(max(x / w, 0), 1):.6f} {min(max(y / h, 0), 1):.6f}" for x, y in s["points"])
                lines.append(f"{cls} {pts}")
            (d / "labels" / f"{fr}.txt").write_text("\n".join(lines) + "\n")
            link = d / "images" / f"{fr}.jpg"
            if not link.exists():
                os.symlink(data.TRAIN_DIR / "train" / mod / "image" / f"{fr}.jpg", link)

        def write_list(name, frs):
            (d / name).write_text("\n".join(str(d / "images" / f"{f}.jpg") for f in frs) + "\n")

        names_yaml = "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
        for k in sorted(set(folds.values())):
            write_list(f"fold{k}_train.txt", [f for f in frames if folds[f] != k])
            write_list(f"fold{k}_val.txt", [f for f in frames if folds[f] == k])
            (d / f"data_fold{k}.yaml").write_text(
                f"path: {d}\ntrain: fold{k}_train.txt\nval: fold{k}_val.txt\n{names_yaml}")
        write_list("all.txt", frames)
        (d / "data_all.yaml").write_text(f"path: {d}\ntrain: all.txt\nval: all.txt\n{names_yaml}")
        print(mod, "done", len(frames), "frames")


if __name__ == "__main__":
    main()
