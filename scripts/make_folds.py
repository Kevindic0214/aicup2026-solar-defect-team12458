"""Write configs/folds.json: group-wise 3-fold split of the training frames.

Test frames come from shooting sessions not in train (experiments/2026-11-15-split-and-scorer.md),
so whole groups are held out. Anomalies sit in few groups, so groups are assigned by hand to spread
crack/hotspot across folds. Evaluate on pooled out-of-fold predictions over all 1,046 frames.
Usage: uv run python scripts/make_folds.py
"""

import json
from collections import Counter
from pathlib import Path

from solar import data

FOLD_GROUPS = {
    0: ["G04", "G06", "G08"],                 # most crack and hotspot (G04)
    1: ["G01", "G03", "G09", "G12"],          # crack 34 images, hotspot 23
    2: ["G02", "G05", "G07", "G10", "G11"],   # hotspot 190 images, crack 8
}


def main() -> None:
    grp = data.groups()
    g2f = {g: f for f, gs in FOLD_GROUPS.items() for g in gs}
    missing = set(grp.values()) - set(g2f)
    assert not missing, f"unassigned groups: {missing}"
    folds = {fr: g2f[grp[fr]] for fr in data.train_frames()}
    gt = data.load_labels()
    for f in FOLD_GROUPS:
        frs = [fr for fr, k in folds.items() if k == f]
        c = Counter()
        for fr in frs:
            for mod in data.MODALITIES:
                labs = {o["label"] for o in gt[data.key("train", mod, fr)]}
                c.update(f"{mod}:{l}" for l in labs if l != "solar_panel")
        print(f"fold {f}: {len(frs)} frames, images with anomaly {dict(c)}")
    out = Path(__file__).resolve().parents[1] / "configs" / "folds.json"
    out.write_text(json.dumps({"fold_groups": FOLD_GROUPS, "folds": folds}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
