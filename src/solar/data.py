"""Dataset access. Keys follow the submission format: '<split>/<EO|IR>/image/<id>.jpg'."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data"
TRAIN_DIR = ROOT / "9_16_train_set"
TEST_DIR = ROOT / "9_30_test_set"
GROUPS_CSV = ROOT / "SolarDefectDataset_supplement" / "train_groups.csv"
TEST_LIST = ROOT / "author-kit_1012" / "test_images.csv"
MODALITIES = ("EO", "IR")


def key(split: str, mod: str, frame: str) -> str:
    return f"{split}/{mod}/image/{frame}.jpg"


def image_path(k: str) -> Path:
    base = TRAIN_DIR if k.startswith("train/") else TEST_DIR
    return base / k


def train_frames() -> list[str]:
    return sorted(p.stem for p in (TRAIN_DIR / "train" / "EO" / "label").glob("*.json"))


def test_keys() -> list[str]:
    with open(TEST_LIST, encoding="utf-8") as f:
        return [row["filename"] for row in csv.DictReader(f)]


def groups() -> dict[str, str]:
    with open(GROUPS_CSV, encoding="utf-8") as f:
        return {row["frame_id"]: row["group"] for row in csv.DictReader(f)}


def load_labels(frames: list[str] | None = None, modalities=MODALITIES, categorize=None) -> dict:
    """GT in submission format. `categorize(label, reason) -> str` adds a root-cause 'category' to anomalies."""
    frames = train_frames() if frames is None else frames
    out = {}
    for mod in modalities:
        for fr in frames:
            d = json.loads((TRAIN_DIR / "train" / mod / "label" / f"{fr}.json").read_text(encoding="utf-8"))
            objs = []
            for s in d["shapes"]:
                o = {"label": s["label"], "points": s["points"]}
                if s["label"] != "solar_panel":
                    o["reason"] = s.get("reason")
                    if categorize is not None:
                        o["category"] = categorize(s["label"], s.get("reason"))
                objs.append(o)
            out[key("train", mod, fr)] = objs
    return out
