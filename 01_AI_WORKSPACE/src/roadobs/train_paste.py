"""V2-S2 P0 (Tiny RGB Obstacle Detector, PREREG_V2 §2.4) + H1/H2 training data: deterministic ONLINE paste-blend
sampler on ``TRAIN`` only (``manifests/train_splits_v1.json``, DEC-010 pin ``dfc29437…``).

* Base frames: Cityscapes **train** ``train_fit`` / ``train_val`` cities (disjoint from ``TRAIN-CAL`` cologne+tubingen
  and from ``DEV-synth`` = Cityscapes val); obstacles: COCO **train2017** OOD masks of the same split role
  (``coco_ood_train2017.<role>.ids``; ``ood_seg_train2017/<id>.png == 254``, largest 8-connected object).
* Geometry = DEV-synth v1 rules (``scripts/g2_devsynth_build.py``: ``scale_object`` area refinement into the bin,
  ``sample_position`` with a 4 px Chebyshev free-road ring, pastes never touch), but bins are drawn with P0 emphasis
  (``BIN_PROBS``: 50–256 px = 0.5) and a fraction of frames stays a clean negative.
* "Realistic blending" (DEV-synth is a hard paste): Gaussian-feathered alpha (``sigma`` 0.4–1.2 px), partial colour
  match of the object mean to the surrounding road ring (``beta`` 0–0.5), defocus blur (0–0.8 px) and sensor noise
  (0–3 DN) on the object only. The GT is the hard (pre-feather) mask; the soft halo outside it is ``IGNORE``.
* Deterministic: ``np.random.default_rng([seed, epoch, index])``; no file is written (no data on disk, AGENTS §1.3).

Zero LaF / CONFIRM / HOLDOUT / SOS access: only paths under ``data/Cityscapes/*/train`` and ``data/COCO/*train2017``
are opened (``_check_train_path``)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[2]
SPLITS_REL = "manifests/train_splits_v1.json"
TRAIN_SPLITS_SHA256 = "dfc2943760ea01e9d3b444489503fc470e70c2df252ce8522808924c38f7ff90"
COCO_MASKS = WS / "data/COCO/annotations/ood_seg_train2017"
COCO_IMAGES = WS / "data/COCO/train2017"
ROAD_ID, OOD_ID = 7, 254
IGNORE = 255
HALO_MIN_ALPHA = 0.02
BINS: tuple[tuple[int, int], ...] = ((50, 256), (256, 1024), (1024, 4096), (4096, 16384))
BIN_PROBS: tuple[float, ...] = (0.5, 0.25, 0.15, 0.10)
ROLES = ("train_fit", "train_val")


def _devsynth() -> Any:
    """The DEV-synth v1 geometry helpers (same scale/placement rules; scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("g2_devsynth_build", WS / "scripts" / "g2_devsynth_build.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_DS: Any = None


def ds() -> Any:
    global _DS
    if _DS is None:
        _DS = _devsynth()
    return _DS


def _check_train_path(p: Path) -> Path:
    import os

    # lexical (data/Cityscapes and data/COCO are symlinks to ~/datasets); normpath removes any ".." component
    rel = os.path.normpath(os.path.relpath(os.path.abspath(p), WS)).replace(os.sep, "/")
    ok = (rel.startswith(("data/Cityscapes/leftImg8bit/train/", "data/Cityscapes/gtFine/train/"))
          or rel.startswith((str(COCO_MASKS.relative_to(WS)) + "/", str(COCO_IMAGES.relative_to(WS)) + "/")))
    if not ok:
        raise PermissionError(f"train_paste opens TRAIN sources only, refused: {rel}")
    return p


def load_train_splits(path: Path | None = None) -> dict[str, Any]:
    """Parsed from the very bytes whose SHA-256 equals the DEC-010 pin (one read)."""
    data = (path or WS / SPLITS_REL).read_bytes()
    if hashlib.sha256(data).hexdigest() != TRAIN_SPLITS_SHA256:
        raise ValueError("train_splits_v1.json SHA-256 != DEC-010 pin")
    return json.loads(data.decode("utf-8"))


@dataclass(frozen=True)
class PasteConfig:
    bin_probs: tuple[float, ...] = BIN_PROBS
    n_paste: tuple[int, int] = (1, 4)          # inclusive range on positive frames
    neg_prob: float = 0.15                     # clean negatives (no paste)
    feather_sigma: tuple[float, float] = (0.4, 1.2)
    color_beta: tuple[float, float] = (0.0, 0.5)
    defocus_sigma: tuple[float, float] = (0.0, 0.8)
    noise_dn: tuple[float, float] = (0.0, 3.0)
    max_tries: int = 6
    extra: dict[str, Any] = field(default_factory=dict)


def load_coco_object(cid: str) -> tuple[np.ndarray, np.ndarray] | None:
    from PIL import Image

    m = np.array(Image.open(_check_train_path(COCO_MASKS / f"{cid}.png")).convert("L")) == OOD_ID
    obj, area = ds().largest_cc(m)
    if area < 50:
        return None
    img = np.array(Image.open(_check_train_path(COCO_IMAGES / f"{cid}.jpg")).convert("RGB"))
    if img.shape[:2] != m.shape:
        return None
    y0, x0, y1, x1 = ds().bbox(obj)
    return img[y0:y1, x0:x1].copy(), obj[y0:y1, x0:x1].copy()


def _blend(base: np.ndarray, obj: np.ndarray, mask: np.ndarray, y: int, x: int, road: np.ndarray,
           rng: np.random.Generator, cfg: PasteConfig) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Composite ``obj`` (hard ``mask``) at top-left (y, x); returns (alpha over the padded box, box slices, params)."""
    import cv2

    h, w = mask.shape
    pad = 3
    H, W = base.shape[:2]
    y0, x0, y1, x1 = max(0, y - pad), max(0, x - pad), min(H, y + h + pad), min(W, x + w + pad)
    hard = np.zeros((y1 - y0, x1 - x0), np.float32)
    hard[y - y0:y - y0 + h, x - x0:x - x0 + w] = mask
    o = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    o[y - y0:y - y0 + h, x - x0:x - x0 + w] = obj
    sig = float(rng.uniform(*cfg.feather_sigma))
    alpha = np.clip(cv2.GaussianBlur(hard, (0, 0), sig), 0.0, 1.0)
    alpha = np.where(hard > 0, np.maximum(alpha, 0.5), alpha)  # GT pixels stay >= 50 % object
    alpha = np.where(alpha < HALO_MIN_ALPHA, 0.0, alpha).astype(np.float32)  # every changed pixel is GT or halo
    bb = base[y0:y1, x0:x1].astype(np.float32)
    ring = road[y0:y1, x0:x1] & (hard == 0)
    beta = float(rng.uniform(*cfg.color_beta))
    if ring.any():
        mo = o[hard > 0].mean(axis=0)
        o = o + beta * (bb[ring].mean(axis=0) - mo)
    dsig = float(rng.uniform(*cfg.defocus_sigma))
    if dsig > 0.05:
        o = cv2.GaussianBlur(o, (0, 0), dsig)
    nz = float(rng.uniform(*cfg.noise_dn))
    o = o + rng.normal(0.0, nz, o.shape).astype(np.float32)
    out = alpha[..., None] * o + (1.0 - alpha[..., None]) * bb
    base[y0:y1, x0:x1] = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return alpha, np.array([y0, x0, y1, x1]), {"feather_sigma": sig, "color_beta": beta, "defocus_sigma": dsig,
                                               "noise_dn": nz}


class TrainPasteSampler:
    """``sample(epoch, index) -> (rgb uint8 HxWx3, target uint8 HxW {0 bg, 1 obstacle, 255 ignore}, eval_label uint8
    {0 road, 1 obstacle, 255 void} (TRAIN-CAL convention after label_remap), meta)``."""

    def __init__(self, role: str = "train_fit", seed: int = 20261225, cfg: PasteConfig | None = None,
                 splits: dict[str, Any] | None = None) -> None:
        if role not in ROLES:
            raise ValueError(f"role {role!r} not in {ROLES} (TRAIN-CAL / DEV-synth / LaF never sampled)")
        sp = splits or load_train_splits()
        self.role, self.seed, self.cfg = role, int(seed), cfg or PasteConfig()
        self.frames = list(sp["cityscapes"][role]["items"])
        self.coco_ids = list(sp["coco_ood_train2017"][role]["ids"])
        if not self.frames or not self.coco_ids:
            raise ValueError(f"empty {role} pool")
        p = np.asarray(self.cfg.bin_probs, np.float64)
        if p.shape != (len(BINS),) or abs(p.sum() - 1.0) > 1e-9:
            raise ValueError("bin_probs must have one probability per bin and sum to 1")

    def __len__(self) -> int:
        return len(self.frames)

    def sample(self, epoch: int, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        from PIL import Image

        D = ds()
        rng = np.random.default_rng([self.seed, int(epoch), int(index)])
        it = self.frames[index % len(self.frames)]
        rgb = np.array(Image.open(_check_train_path(WS / it["image"])).convert("RGB"))
        lab = np.array(Image.open(_check_train_path(WS / it["label"])))
        road = lab == ROAD_ID
        free = road.copy()
        target = np.zeros(lab.shape, np.uint8)
        halo = np.zeros(lab.shape, bool)
        pastes: list[dict[str, Any]] = []
        n = 0 if rng.random() < self.cfg.neg_prob else int(rng.integers(self.cfg.n_paste[0], self.cfg.n_paste[1] + 1))
        for _ in range(n):
            b = int(rng.choice(len(BINS), p=self.cfg.bin_probs))
            lo, hi = BINS[b]
            target_area = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
            placed = False
            for _t in range(self.cfg.max_tries):
                cid = self.coco_ids[int(rng.integers(len(self.coco_ids)))]
                src = load_coco_object(cid)
                if src is None:
                    continue
                sc = D.scale_object(src[0], src[1], int(src[1].sum()), target_area, lo, hi)
                if sc is None:
                    continue
                obj, m = sc[0], sc[1]
                pos = D.sample_position(free, m, rng)
                if pos is None:
                    continue
                y, x = pos
                alpha, box, prm = _blend(rgb, obj, m, y, x, road, rng, self.cfg)
                y0, x0, y1, x1 = (int(v) for v in box)
                hm = np.zeros(lab.shape, bool)
                hm[y:y + m.shape[0], x:x + m.shape[1]] = m
                target[hm] = 1
                halo[y0:y1, x0:x1] |= alpha > 0
                fp = D.chebyshev_dilate(m, D.MARGIN)
                fy, fx = y - D.MARGIN, x - D.MARGIN
                free[fy:fy + fp.shape[0], fx:fx + fp.shape[1]] &= ~fp
                pastes.append({"bin": b, "target_area": target_area, "area": int(m.sum()), "coco_id": cid,
                               "yx": [int(y), int(x)], **prm})
                placed = True
                break
            if not placed:
                pastes.append({"bin": b, "target_area": target_area, "dropped": True})
        target[halo & (target == 0)] = IGNORE
        eval_label = np.full(lab.shape, IGNORE, np.uint8)
        eval_label[road] = 0
        eval_label[target == 1] = 1
        eval_label[halo & (target == 0) & road] = IGNORE
        meta = {"role": self.role, "seed": self.seed, "epoch": int(epoch), "index": int(index),
                "image_id": it["image_id"], "n_requested": n, "pastes": pastes}
        return rgb, target, eval_label, meta


def _self_test() -> int:
    from scipy import ndimage

    c: dict[str, bool] = {}
    sp = load_train_splits()
    fit_c = set(sp["cityscapes"]["train_fit"]["cities"])
    val_c = set(sp["cityscapes"]["train_val"]["cities"])
    cal_c = set(sp["cityscapes"]["train_cal"]["cities"])
    c["cities_disjoint_fit_val_cal"] = not (fit_c & val_c or fit_c & cal_c or val_c & cal_c)
    c["cities_disjoint_from_cityscapes_val"] = not ((fit_c | val_c) & set(sp["disjoint_from_val_cities"]))
    ids = {r: set(sp["coco_ood_train2017"][r]["ids"]) for r in ("train_fit", "train_val", "train_cal")}
    c["coco_ids_disjoint_roles"] = not (ids["train_fit"] & ids["train_val"] or ids["train_fit"] & ids["train_cal"]
                                        or ids["train_val"] & ids["train_cal"])
    c["refuse_train_cal_role"] = False
    try:
        TrainPasteSampler("train_cal", splits=sp)
    except ValueError:
        c["refuse_train_cal_role"] = True
    c["refuse_non_train_path"] = False
    try:
        _check_train_path(WS / "data/Cityscapes/leftImg8bit/val/frankfurt/x.png")
    except PermissionError:
        c["refuse_non_train_path"] = True
    s = TrainPasteSampler("train_fit", seed=7, splits=sp)
    a = s.sample(0, 3)
    b = s.sample(0, 3)
    c["deterministic"] = all(np.array_equal(x, y) for x, y in zip(a[:3], b[:3])) and a[3] == b[3]
    c["epoch_changes_sample"] = not np.array_equal(s.sample(1, 3)[1], a[1]) or a[3]["n_requested"] == 0
    n_comp_ok = area_ok = on_road_ok = outside_ok = True
    n_placed = 0
    bins_seen: list[int] = []
    for idx in range(6):
        rgb, tgt, ev, meta = s.sample(0, idx)
        placed = [p for p in meta["pastes"] if not p.get("dropped")]
        n_placed += len(placed)
        bins_seen += [p["bin"] for p in placed]
        lab_cc, ncc = ndimage.label(tgt == 1, structure=np.ones((3, 3), bool))
        n_comp_ok &= ncc == len(placed)
        areas = sorted(int((lab_cc == k).sum()) for k in range(1, ncc + 1))
        area_ok &= areas == sorted(p["area"] for p in placed)
        area_ok &= all(BINS[p["bin"]][0] <= p["area"] < BINS[p["bin"]][1] for p in placed)
        from PIL import Image
        it = s.frames[idx]
        base = np.array(Image.open(WS / it["image"]).convert("RGB"))
        road = np.array(Image.open(WS / it["label"])) == ROAD_ID
        on_road_ok &= bool(road[tgt == 1].all())
        changed = (rgb != base).any(axis=2)
        outside_ok &= not bool((changed & (tgt == 0)).any())  # only obstacle + ignored halo pixels differ
        on_road_ok &= set(np.unique(ev)).issubset({0, 1, IGNORE}) and bool((ev[tgt == 1] == 1).all())
    c["components_equal_placed_pastes"] = n_comp_ok and n_placed > 0
    c["areas_in_bins"] = area_ok
    c["obstacles_on_road_eval_label_valid"] = on_road_ok
    c["image_unchanged_outside_obstacle_and_halo"] = outside_ok
    good = all(c.values())
    print(json.dumps({"train_paste_self_test": "PASS" if good else "FAIL", "n_checks": len(c), "n_placed": n_placed,
                      "bins_seen": bins_seen, **c}, indent=2))
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(_self_test())
