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
    for p in (p1, p2, p3):
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"OK: {p.name} ({len(d['items'])} items, sha256={sha256_file(p)[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
