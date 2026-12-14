#!/usr/bin/env python3
"""Generate deterministic SHA-256 manifests for Road Anomaly (60), SMIYC OT val (30), and SMIYC AT val (10).

Format matches eval/smiyc_wrapper.py::load_manifest:
  {"split": ..., "source": ..., "items": [{"image_id", "seq_id", "image", "label", "sha256", "label_sha256"}]}
Paths are relative to 01_AI_WORKSPACE/.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
MANIFESTS = WS / "manifests"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def build_road_anomaly_60() -> Path:
    root = WS / "data/RoadAnomaly/RoadAnomaly_jpg"
    names = json.loads((root / "frame_list.json").read_text(encoding="utf-8"))
    items = []
    for name in sorted(names):
        img = root / "frames" / name
        stem = name[:-4] if name.endswith(".jpg") else Path(name).stem
        lbl = root / "frames" / f"{stem}.labels" / "labels_semantic.png"
        if not img.is_file() or not lbl.is_file():
            raise FileNotFoundError(f"Missing RA file: {img} or {lbl}")
        items.append({
            "image_id": stem,
            "seq_id": stem,  # independent single images
            "image": str(img.relative_to(WS)),
            "label": str(lbl.relative_to(WS)),
            "sha256": sha256_file(img),
            "label_sha256": sha256_file(lbl),
        })
    assert len(items) == 60, f"Expected 60 RA images, got {len(items)}"
    out = MANIFESTS / "road_anomaly_60.json"
    out.write_text(json.dumps({
        "split": "RA-classic-60",
        "source": "https://datasets-cvlab.epfl.ch/2019-road-anomaly/RoadAnomaly_jpg.zip",
        "label_remap": {"2": 1},
        "items": items,
    }, indent=2) + "\n", encoding="utf-8")
    return out


def build_smiyc_val(track_dir: str, split_name: str, out_name: str, expected_n: int, zenodo_url: str) -> Path:
    root = WS / "data/SMIYC" / track_dir
    lbl_dir = root / "labels_masks"
    img_dir = root / "images"
    lbl_files = sorted(p for p in lbl_dir.glob("*_labels_semantic.png") if not p.name.endswith("_color.png"))
    items = []
    for lbl in lbl_files:
        stem = lbl.name.replace("_labels_semantic.png", "")
        matches = [img_dir / f"{stem}{ext}" for ext in (".webp", ".jpg", ".png", ".jpeg") if (img_dir / f"{stem}{ext}").is_file()]
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected 1 image for {stem} in {img_dir}, found {matches}")
        img = matches[0]
        items.append({
            "image_id": stem,
            "seq_id": stem,
            "image": str(img.relative_to(WS)),
            "label": str(lbl.relative_to(WS)),
            "sha256": sha256_file(img),
            "label_sha256": sha256_file(lbl),
        })
    assert len(items) == expected_n, f"Expected {expected_n} val images in {track_dir}, got {len(items)}"
    out = MANIFESTS / out_name
    out.write_text(json.dumps({
        "split": split_name,
        "source": zenodo_url,
        "label_remap": {},
        "items": items,
    }, indent=2) + "\n", encoding="utf-8")
    return out


def build_laf_train_dev_real() -> tuple[Path, Path]:
    import cv2
    import numpy as np

    root = WS / "data/LostAndFound_dev_real"
    imgs = sorted((root / "leftImg8bit/train").glob("*/*.png"))
    seqs: dict[str, list[dict]] = {}
    all_items: list[dict] = []
    for img in imgs:
        stem = img.name.replace("_leftImg8bit.png", "")
        lbl = root / "gtCoarse/train" / img.parent.name / f"{stem}_gtCoarse_labelTrainIds.png"
        if not lbl.is_file():
            raise FileNotFoundError(f"Missing LaF label: {lbl}")
        arr = cv2.imread(str(lbl), cv2.IMREAD_UNCHANGED)
        if arr is None or not bool(np.any((arr == 1) | (arr == 2))):
            continue  # official LostAndFound-trainValid excludes 6 empty-ROI frames
        parts = stem.split("_")
        seq_id = "_".join(parts[:-1])  # preserves all 51 sequences
        entry = {
            "image_id": stem,
            "seq_id": seq_id,
            "image": str(img.relative_to(WS)),
            "label": str(lbl.relative_to(WS)),
            "sha256": sha256_file(img),
            "label_sha256": sha256_file(lbl),
        }
        all_items.append(entry)
        seqs.setdefault(seq_id, []).append(entry)

    assert len(all_items) == 1030, f"Expected 1030 valid LaF train frames, got {len(all_items)}"
    assert len(seqs) == 51, f"Expected 51 LaF train sequences, got {len(seqs)}"

    stride5_items: list[dict] = []
    for seq_id in sorted(seqs):
        stride5_items.extend(seqs[seq_id][::5])

    common = {
        "source": "https://huggingface.co/datasets/kumuji/lost_and_found (train/ only; test/ sealed for HOLDOUT)",
        "label_remap": {"0": 255, "1": 0, "2": 1},
    }
    out_full = MANIFESTS / "laf_train_valid_1030.json"
    out_full.write_text(json.dumps({"split": "LaF-trainValid-1030", **common, "items": all_items}, indent=2) + "\n", encoding="utf-8")

    out_s5 = MANIFESTS / "laf_train_g2_stride5_229.json"
    out_s5.write_text(json.dumps({"split": "LaF-train-G2-stride5-229", **common, "items": stride5_items}, indent=2) + "\n", encoding="utf-8")
    return out_full, out_s5


def main() -> int:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    p1 = build_road_anomaly_60()
    p2 = build_smiyc_val(
        "dataset_ObstacleTrack", "SMIYC-OT-val-30", "smiyc_ot_val_30.json", 30,
        "https://zenodo.org/api/records/5281633/files/dataset_ObstacleTrack.zip/content",
    )
    p3 = build_smiyc_val(
        "dataset_AnomalyTrack", "SMIYC-AT-val-10", "smiyc_at_val_10.json", 10,
        "https://zenodo.org/api/records/5270237/files/dataset_AnomalyTrack.zip/content",
    )
    outputs = [p1, p2, p3]
    if (WS / "data/LostAndFound_dev_real/leftImg8bit/train").is_dir():
        outputs.extend(build_laf_train_dev_real())
    for p in outputs:
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"OK: {p.name} ({len(d['items'])} items, sha256={sha256_file(p)[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
