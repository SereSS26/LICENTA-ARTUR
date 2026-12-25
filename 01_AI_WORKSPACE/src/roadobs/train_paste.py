"""V2-S2 P0 (Tiny RGB Obstacle Detector, PREREG_V2 §2.4) + H1/H2 training data: deterministic ONLINE paste-blend
sampler on ``TRAIN`` only (``manifests/train_splits_v1.json``, DEC-010 pin ``dfc29437…``).

* Base frames: Cityscapes **train** ``train_fit`` / ``train_val`` cities (disjoint from ``TRAIN-CAL`` cologne+tubingen
  and from ``DEV-synth`` = Cityscapes val); obstacles: COCO **train2017** OOD masks of the same split role
  (``coco_ood_train2017.<role>.ids``; ``ood_seg_train2017/<id>.png == 254``, largest 8-connected object).
* Geometry = DEV-synth v1 rules (``scripts/g2_devsynth_build.py``: ``scale_object`` area refinement into the bin,
  ``sample_position`` with a 4 px Chebyshev free-road ring, pastes never touch), but bins are drawn with P0 emphasis
  (``BIN_PROBS``: 50–256 px = 0.5) and a fraction of frames stays a clean negative.
* Soft paste (DEV-synth is a hard paste), audit #74 corr. 1: **premultiplied alpha** -- the object colour field is
  defocus is a normalised convolution over the object's own pixels only (``blur(o*hard)/blur(hard)``) and the
  halo takes the colour of the nearest object pixel, so neither the COCO background inside the bbox nor the zero
  padding can leak into it; the halo is ``alpha*c_edge+(1-alpha)*road`` and stays between the road colour and the
  object-edge colour. Steps: partial colour match of the object mean to
  the surrounding road ring (``beta`` 0-0.5), defocus = normalised blur inside the object (0-0.8 px) with the edge
  width ``sqrt(sigma^2 + defocus^2)`` (``sigma`` 0.4-1.2 px), sensor noise (0-3 DN) weighted by alpha. The GT is
  the hard (pre-feather) mask; the soft halo outside it is ``IGNORE``. This is *a* soft-paste generator, not a claim
  of photometric realism (audit #74: results on generator-built splits are "in-generator", AMD-V2-S2-TINY-01).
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
# audit #74 corr. 6 (P3): the whole ood_seg_train2017 tree (19,485 masks = DEC-010 count), computed iter #75 with
# ``ood_seg_tree_sha256``; proposed for DEC-011 (manifests/ belongs to Gemini). Checked once per training run.
OOD_SEG_TREE_SHA256 = "053003e69728e0c0c4619a050383698d54984c8881d8c30573cf3eee37437697"
OOD_SEG_N_FILES = 19485
ROAD_ID, SKY_ID, OOD_ID = 7, 23, 254
CS_FG_IDS: tuple[int, ...] = (12, 13, 17, 19, 20, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33)
# Audit #77 corr. 3 (P2): CS_FG_IDS (pilot2 only) contains Cityscapes INLIER classes (person, rider, car, truck, bus,
# train, motorcycle, bicycle, traffic light/sign, wall, fence, pole) that RA-60 / LaF / SMIYC label as normal, plus a
# ground-texture fallback (sidewalk/parking/rail/terrain). Any run with cs_obj_prob > 0 now uses ``void_v2``: only the
# Cityscapes void object classes 4 'static' and 5 'dynamic' (not among the 19 train classes, not ground, not vehicles),
# with NO fallback. ``pilot2_fg_legacy`` only reproduces the pilot2 generator (no knob in v2_tiny_rgb_train.py).
CS_VOID_OBJ_IDS: tuple[int, ...] = (4, 5)
CS_TRAIN_INLIER_IDS: tuple[int, ...] = (7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33)
CS_OBJ_SETS: tuple[str, ...] = ("void_v2", "pilot2_fg_legacy")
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


def _check_train_path(p: Path, cities: frozenset[str] | None = None, coco_ids: frozenset[str] | None = None) -> Path:
    """Lexical TRAIN-only guard (data/Cityscapes and data/COCO are symlinks to ~/datasets; normpath removes ".."). With
    ``cities`` / ``coco_ids`` (audit #74 corr. 6) a Cityscapes path must lie in one of the role's cities and a COCO
    path must be one of the role's ids, so a ``train_fit`` sampler can never open TRAIN-CAL (cologne / tubingen, the
    ``train_cal`` COCO donors) or the other role."""
    import os

    rel = os.path.normpath(os.path.relpath(os.path.abspath(p), WS)).replace(os.sep, "/")
    cs = ("data/Cityscapes/leftImg8bit/train/", "data/Cityscapes/gtFine/train/")
    co = (str(COCO_MASKS.relative_to(WS)) + "/", str(COCO_IMAGES.relative_to(WS)) + "/")
    ok = rel.startswith(cs) or rel.startswith(co)
    if ok and cities is not None and rel.startswith(cs):
        parts = rel.split("/")
        ok = len(parts) == 6 and parts[4] in cities and parts[5].startswith(parts[4] + "_")
    if ok and coco_ids is not None and rel.startswith(co):
        ok = rel.count("/") == 4 if rel.startswith(co[0]) else rel.count("/") == 3
        stem = Path(rel).stem
        ok = ok and stem in coco_ids
    if not ok:
        raise PermissionError(f"train_paste opens TRAIN sources of the sampled role only, refused: {rel}")
    return p


def ood_seg_tree_sha256(root: Path | None = None) -> tuple[str, int]:
    """SHA-256 over the sorted lines ``"<sha256(file)>  <name>\\n"`` of every regular file of the mask tree."""
    import os

    root = root or COCO_MASKS
    h, n = hashlib.sha256(), 0
    for nm in sorted(os.listdir(root)):
        fp = root / nm
        if not fp.is_file() or fp.is_symlink():
            raise ValueError(f"ood_seg_train2017: non-regular entry {nm}")
        h.update(f"{hashlib.sha256(fp.read_bytes()).hexdigest()}  {nm}\n".encode())
        n += 1
    return h.hexdigest(), n


def verify_ood_seg_tree(root: Path | None = None) -> dict[str, Any]:
    sha, n = ood_seg_tree_sha256(root)
    if sha != OOD_SEG_TREE_SHA256 or n != OOD_SEG_N_FILES:
        raise ValueError(f"ood_seg_train2017 tree {sha[:12]} / {n} files != pin {OOD_SEG_TREE_SHA256[:12]} / "
                         f"{OOD_SEG_N_FILES}")
    return {"ood_seg_tree_sha256": sha, "ood_seg_n_files": n}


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
    cs_obj_prob: float = 0.0                   # pilot2: prob of Cityscapes non-road object crop (breaks COCO-vs-CS shortcut)
    n1_neg_prob: float = 0.0                   # pilot2: prob of adding N1 road-on-road hard negatives (target=0)
    n1_neg_range: tuple[int, int] = (1, 2)     # number of N1 hard-negative pastes when triggered
    cs_obj_set: str = "void_v2"                # audit #77 corr. 3: CS positives exclude ALL Cityscapes inlier classes
    extra: dict[str, Any] = field(default_factory=dict)


def load_coco_object(cid: str, coco_ids: frozenset[str] | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    from PIL import Image

    m = np.array(Image.open(_check_train_path(COCO_MASKS / f"{cid}.png", coco_ids=coco_ids)).convert("L")) == OOD_ID
    obj, area = ds().largest_cc(m)
    if area < 50:
        return None
    img = np.array(Image.open(_check_train_path(COCO_IMAGES / f"{cid}.jpg", coco_ids=coco_ids)).convert("RGB"))
    if img.shape[:2] != m.shape:
        return None
    y0, x0, y1, x1 = ds().bbox(obj)
    return img[y0:y1, x0:x1].copy(), obj[y0:y1, x0:x1].copy()


def _normconv(num: np.ndarray, den: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Normalised convolution: ``blur(num) / blur(den)`` (``num`` premultiplied by ``den``) + ``blur(den)``."""
    import cv2

    bd = cv2.GaussianBlur(den, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    bn = cv2.GaussianBlur(num, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    return bn / np.maximum(bd, 1e-6)[..., None], bd


def _blend(base: np.ndarray, obj: np.ndarray, mask: np.ndarray, y: int, x: int, road: np.ndarray,
           rng: np.random.Generator, cfg: PasteConfig) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Composite ``obj`` (hard ``mask``) at top-left (y, x) with premultiplied alpha; returns (alpha over the padded
    box, box, params). Only object pixels (``hard > 0``) ever contribute colour: the COCO bbox background and the
    padding have zero weight in the defocus blur, and each halo pixel takes the colour of its nearest object pixel,
    so every halo pixel is a convex mix of the road and the adjacent object-edge colour."""
    import cv2

    sig = float(rng.uniform(*cfg.feather_sigma))
    beta = float(rng.uniform(*cfg.color_beta))
    dsig = float(rng.uniform(*cfg.defocus_sigma))
    nz = float(rng.uniform(*cfg.noise_dn))
    s_edge = math.hypot(sig, dsig)
    h, w = mask.shape
    pad = int(math.ceil(3.0 * s_edge)) + 1
    H, W = base.shape[:2]
    y0, x0, y1, x1 = max(0, y - pad), max(0, x - pad), min(H, y + h + pad), min(W, x + w + pad)
    hard = np.zeros((y1 - y0, x1 - x0), np.float32)
    hard[y - y0:y - y0 + h, x - x0:x - x0 + w] = mask
    o = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    o[y - y0:y - y0 + h, x - x0:x - x0 + w] = obj
    inside = hard > 0
    o[~inside] = 0.0  # COCO bbox background never enters the colour field
    bb = base[y0:y1, x0:x1].astype(np.float32)
    ring = road[y0:y1, x0:x1] & ~inside
    if ring.any():
        o[inside] += beta * (bb[ring].mean(axis=0) - o[inside].mean(axis=0))
    if dsig > 0.05:  # defocus inside the object, renormalised by the object's own support
        o_d, _ = _normconv(o * hard[..., None], hard, dsig)
        o = np.where(inside[..., None], o_d, 0.0).astype(np.float32)
    # object colour extended into the halo from the nearest object pixel (never the bbox background / padding)
    from scipy import ndimage

    _, (iy, ix) = ndimage.distance_transform_edt(~inside, return_indices=True)
    col = o[iy, ix].astype(np.float32)
    alpha = np.clip(cv2.GaussianBlur(hard, (0, 0), s_edge, borderType=cv2.BORDER_CONSTANT), 0.0, 1.0)
    alpha = np.where(inside, np.maximum(alpha, 0.5), alpha)  # GT pixels stay >= 50 % object
    alpha = np.where(alpha < HALO_MIN_ALPHA, 0.0, alpha).astype(np.float32)  # every changed pixel is GT or halo
    col = col + rng.normal(0.0, nz, col.shape).astype(np.float32) if nz > 0 else col
    col = np.clip(col, 0.0, 255.0)
    out = alpha[..., None] * col + (1.0 - alpha[..., None]) * bb
    base[y0:y1, x0:x1] = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return alpha, np.array([y0, x0, y1, x1]), {"feather_sigma": sig, "color_beta": beta, "defocus_sigma": dsig,
                                               "noise_dn": nz, "edge_sigma": s_edge}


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
        self.cities = frozenset(sp["cityscapes"][role]["cities"])
        self.coco_set = frozenset(str(i) for i in self.coco_ids)
        if any(f.get("city") not in self.cities for f in self.frames):
            raise ValueError(f"{role}: frame outside the role's cities")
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
        rgb = np.array(Image.open(_check_train_path(WS / it["image"], self.cities)).convert("RGB"))
        orig_rgb = rgb.copy() if self.cfg.n1_neg_prob > 0 else None
        lab = np.array(Image.open(_check_train_path(WS / it["label"], self.cities)))
        road = lab == ROAD_ID
        free = road.copy()
        target = np.zeros(lab.shape, np.uint8)
        halo = np.zeros(lab.shape, bool)
        pastes: list[dict[str, Any]] = []
        donor_cache: dict[int, tuple[np.ndarray, np.ndarray, str]] = {}

        def _get_donor(j: int) -> tuple[np.ndarray, np.ndarray, str]:
            if j not in donor_cache:
                dit = self.frames[j]
                drgb = np.array(Image.open(_check_train_path(WS / dit["image"], self.cities)).convert("RGB"))
                dlab = np.array(Image.open(_check_train_path(WS / dit["label"], self.cities)))
                donor_cache[j] = (drgb, dlab, dit["image_id"])
            return donor_cache[j]

        n = 0 if rng.random() < self.cfg.neg_prob else int(rng.integers(self.cfg.n_paste[0], self.cfg.n_paste[1] + 1))
        for _ in range(n):
            b = int(rng.choice(len(BINS), p=self.cfg.bin_probs))
            lo, hi = BINS[b]
            target_area = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
            use_cs = self.cfg.cs_obj_prob > 0.0 and len(self.frames) > 1 and (rng.random() < self.cfg.cs_obj_prob)
            placed = False
            for _t in range(self.cfg.max_tries):
                cid = self.coco_ids[int(rng.integers(len(self.coco_ids)))]
                src = load_coco_object(cid, self.coco_set)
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
                src_tag = "coco"
                src_extra: dict[str, Any] = {}
                if use_cs:
                    j = (index + 1 + int(rng.integers(len(self.frames) - 1))) % len(self.frames)
                    drgb, dlab, did = _get_donor(j)
                    if self.cfg.cs_obj_set == "void_v2":
                        spos = D.sample_position(np.isin(dlab, CS_VOID_OBJ_IDS), m, rng)   # no fallback
                    elif self.cfg.cs_obj_set == "pilot2_fg_legacy":
                        fg_mask = np.isin(dlab, CS_FG_IDS)
                        spos = D.sample_position(fg_mask, m, rng)
                        if spos is None:
                            non_road = (dlab >= 4) & (dlab != ROAD_ID) & (dlab != SKY_ID) & (dlab != 255)
                            spos = D.sample_position(non_road, m, rng)
                    else:
                        raise ValueError(f"cs_obj_set must be one of {CS_OBJ_SETS}, got {self.cfg.cs_obj_set!r}")
                    if spos is None:
                        continue
                    sy, sx = spos
                    obj = drgb[sy:sy + m.shape[0], sx:sx + m.shape[1]].copy()
                    src_tag = "cityscapes_non_road"
                    src_extra = {"cs_donor_id": did, "cs_src_yx": [int(sy), int(sx)], "cs_obj_set": self.cfg.cs_obj_set}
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
                               "src": src_tag, "yx": [int(y), int(x)], **src_extra, **prm})
                placed = True
                break
            if not placed:
                pastes.append({"bin": b, "target_area": target_area, "dropped": True})

        # pilot2: optional same-frame road-on-road N1 hard negatives (label stays 0; disjoint from positives)
        n1_hard_negs: list[dict[str, Any]] = []
        if self.cfg.n1_neg_prob > 0.0 and orig_rgb is not None and (rng.random() < self.cfg.n1_neg_prob):
            k_neg = int(rng.integers(self.cfg.n1_neg_range[0], self.cfg.n1_neg_range[1] + 1))
            for _ in range(k_neg):
                b = int(rng.choice(len(BINS), p=self.cfg.bin_probs))
                lo, hi = BINS[b]
                target_area = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
                for _t in range(self.cfg.max_tries):
                    cid = self.coco_ids[int(rng.integers(len(self.coco_ids)))]
                    src = load_coco_object(cid, self.coco_set)
                    if src is None:
                        continue
                    sc = D.scale_object(src[0], src[1], int(src[1].sum()), target_area, lo, hi)
                    if sc is None:
                        continue
                    m = sc[1]
                    pos = D.sample_position(free, m, rng)
                    if pos is None:
                        continue
                    ty, tx = pos
                    fp = D.chebyshev_dilate(m, D.MARGIN)
                    fy, fx = ty - D.MARGIN, tx - D.MARGIN
                    src_free = road.copy()
                    src_free[fy:fy + fp.shape[0], fx:fx + fp.shape[1]] = False
                    spos = D.sample_position(src_free, m, rng)
                    if spos is None:
                        continue
                    sy, sx = spos
                    patch = orig_rgb[sy:sy + m.shape[0], sx:sx + m.shape[1]].copy()
                    _blend(rgb, patch, m, ty, tx, road, rng, self.cfg)
                    free[fy:fy + fp.shape[0], fx:fx + fp.shape[1]] &= ~fp
                    n1_hard_negs.append({"bin": b, "area": int(m.sum()), "yx": [int(ty), int(tx)],
                                         "src_yx": [int(sy), int(sx)]})
                    break

        target[halo & (target == 0)] = IGNORE
        eval_label = np.full(lab.shape, IGNORE, np.uint8)
        eval_label[road] = 0
        eval_label[target == 1] = 1
        eval_label[halo & (target == 0) & road] = IGNORE
        meta = {"role": self.role, "seed": self.seed, "epoch": int(epoch), "index": int(index),
                "image_id": it["image_id"], "n_requested": n, "pastes": pastes}
        if n1_hard_negs:
            meta["n1_hard_negs"] = n1_hard_negs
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
    import tempfile

    c["ood_seg_tree_pinned"] = verify_ood_seg_tree()["ood_seg_n_files"] == OOD_SEG_N_FILES
    with tempfile.TemporaryDirectory(dir="/var/tmp") as td:
        (Path(td) / "000000000009.png").write_bytes(b"x")
        try:
            verify_ood_seg_tree(Path(td))
            c["ood_seg_tree_other_refused"] = False
        except ValueError:
            c["ood_seg_tree_other_refused"] = True
    s = TrainPasteSampler("train_fit", seed=7, splits=sp)
    # audit #74 corr. 6: role-restricted guard (TRAIN-CAL cities / donors and the other role refused)
    cal_id = sp["coco_ood_train2017"]["train_cal"]["ids"][0]
    val_id = sp["coco_ood_train2017"]["train_val"]["ids"][0]
    refused = 0
    for bad in (WS / "data/Cityscapes/leftImg8bit/train/cologne/cologne_000000_000019_leftImg8bit.png",
                WS / "data/Cityscapes/gtFine/train/tubingen/tubingen_000000_000019_gtFine_labelIds.png",
                WS / f"data/Cityscapes/leftImg8bit/train/{sorted(val_c)[0]}/{sorted(val_c)[0]}_0_leftImg8bit.png",
                COCO_MASKS / f"{cal_id}.png", COCO_IMAGES / f"{cal_id}.jpg", COCO_IMAGES / f"{val_id}.jpg",
                COCO_IMAGES / "sub" / f"{s.coco_ids[0]}.jpg"):
        try:
            _check_train_path(bad, s.cities, s.coco_set)
        except PermissionError:
            refused += 1
    ok_paths = 0
    for good in (WS / s.frames[0]["image"], WS / s.frames[0]["label"]):
        ok_paths += _check_train_path(good, s.cities, s.coco_set) == good
    ok_paths += _check_train_path(COCO_IMAGES / f"{s.coco_ids[0]}.jpg", s.cities, s.coco_set) is not None
    c["role_guard_refuses_cal_and_other_role"] = refused == 7 and ok_paths == 3
    # audit #74 corr. 1: premultiplied alpha, constant case (road 128, object 200 inside a black COCO bbox background)
    const_ok, n_halo_const = True, 0
    for k, prm in enumerate(((0.4, 0.0), (1.2, 0.0), (0.8, 0.8), (1.2, 0.8))):
        cf = PasteConfig(feather_sigma=(prm[0], prm[0]), defocus_sigma=(prm[1], prm[1]), color_beta=(0.0, 0.0),
                         noise_dn=(0.0, 0.0))
        yy, xx = np.mgrid[:21, :25]
        msk = ((yy - 10) ** 2 / 81.0 + (xx - 12) ** 2 / 121.0) <= 1.0
        ob = np.zeros((21, 25, 3), np.uint8)
        ob[msk] = 200
        base = np.full((64, 64, 3), 128, np.uint8)
        al, box, _ = _blend(base, ob, msk, 20, 18, np.ones((64, 64), bool), np.random.default_rng(k), cf)
        hard = np.zeros((64, 64), bool)
        hard[20:41, 18:43] = msk
        y0, x0, y1, x1 = (int(v) for v in box)
        hal = np.zeros((64, 64), bool)
        hal[y0:y1, x0:x1] = al > 0
        hal &= ~hard
        n_halo_const += int(hal.sum())
        v = base[hal]
        const_ok &= bool(hal.any()) and int(v.min()) >= 128 and int(v.max()) <= 200
        const_ok &= bool((base[hard] >= 164).all()) and bool((base[~hard & ~hal] == 128).all())
    c["halo_between_road_and_object_constant_case"] = const_ok
    # real train_fit frames: halo pixel (IGNORE) vs [road colour, colour of the nearest GT pixel] +- 6 DN, <= 1 %
    from PIL import Image

    n_h = n_out = 0
    for idx in range(15):
        rgb, tgt, _ev, meta = s.sample(0, idx)
        if not (tgt == 1).any():
            continue
        it = s.frames[idx]
        base = np.array(Image.open(WS / it["image"]).convert("RGB")).astype(np.int16)
        hal = tgt == IGNORE
        _, (iy, ix) = ndimage.distance_transform_edt(tgt != 1, return_indices=True)
        edge = rgb[iy, ix].astype(np.int16)
        lo_c = np.minimum(base, edge) - 6
        hi_c = np.maximum(base, edge) + 6
        r = rgb.astype(np.int16)
        out = ((r < lo_c) | (r > hi_c)).any(axis=2) & hal
        n_h += int(hal.sum())
        n_out += int(out.sum())
    frac_out = n_out / max(n_h, 1)
    c["real_frames_halo_out_of_interval_le_1pct"] = n_h > 1000 and frac_out <= 0.01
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
    # pilot2 anti-domain-shortcut check: cs_obj_prob=0.5 + n1_neg_prob=1.0 stay strictly in role & keep N1 target==0
    s_p2 = TrainPasteSampler("train_fit", seed=19, cfg=PasteConfig(cs_obj_prob=0.5, n1_neg_prob=1.0), splits=sp)
    p2_cs = p2_n1 = 0
    p2_role_ok = True
    for idx in range(6):
        _rgb2, tgt2, _ev2, m2 = s_p2.sample(0, idx)
        for p in m2["pastes"]:
            if not p.get("dropped") and p.get("src") == "cityscapes_non_road":
                p2_cs += 1
                p2_role_ok &= p["cs_donor_id"] != m2["image_id"] and p["cs_donor_id"].split("_")[0] in fit_c
        for hn in m2.get("n1_hard_negs", []):
            p2_n1 += 1
            ny, nx = hn["yx"]
            p2_role_ok &= int(tgt2[ny, nx]) in (0, IGNORE)
    c["pilot2_cs_obj_and_n1_hard_neg_ok"] = p2_cs > 0 and p2_n1 > 0 and p2_role_ok
    # audit #77 corr. 3: default void_v2 CS positives never contain a Cityscapes inlier / ground pixel (no fallback)
    s_v2 = TrainPasteSampler("train_fit", seed=23, cfg=PasteConfig(cs_obj_prob=1.0, bin_probs=(0.7, 0.3, 0.0, 0.0)),
                             splits=sp)
    v2_cs = 0
    v2_ok = s_v2.cfg.cs_obj_set == "void_v2" and not set(CS_VOID_OBJ_IDS) & set(CS_TRAIN_INLIER_IDS)
    for idx in range(8):
        _rgb3, _tgt3, _ev3, m3 = s_v2.sample(0, idx)
        for p in m3["pastes"]:
            if p.get("dropped") or p.get("src") != "cityscapes_non_road":
                continue
            v2_cs += 1
            don = next(i for i, f in enumerate(s_v2.frames) if f["image_id"] == p["cs_donor_id"])
            dl = np.array(Image.open(_check_train_path(WS / s_v2.frames[don]["label"], s_v2.cities)))
            cid = p["coco_id"]
            src_m = load_coco_object(cid, s_v2.coco_set)
            sc = ds().scale_object(src_m[0], src_m[1], int(src_m[1].sum()), p["target_area"], *BINS[p["bin"]])
            mm = sc[1]
            sy, sx = p["cs_src_yx"]
            win = dl[sy:sy + mm.shape[0], sx:sx + mm.shape[1]]
            v2_ok &= p["cs_obj_set"] == "void_v2" and bool(np.isin(win[mm], CS_VOID_OBJ_IDS).all())
    c["cs_obj_void_v2_excludes_inliers"] = v2_cs > 0 and v2_ok
    try:
        TrainPasteSampler("train_fit", seed=1, cfg=PasteConfig(cs_obj_prob=1.0, cs_obj_set="bogus"),
                          splits=sp).sample(0, 0)
        c["cs_obj_set_unknown_refused"] = False
    except ValueError:
        c["cs_obj_set_unknown_refused"] = True
    good = all(c.values())
    print(json.dumps({"train_paste_self_test": "PASS" if good else "FAIL", "n_checks": len(c), "n_placed": n_placed,
                      "bins_seen": bins_seen, "halo_px_constant_case": n_halo_const, "real_halo_px": n_h,
                      "real_halo_out_of_interval": n_out, "real_halo_out_frac": round(frac_out, 5), **c}, indent=2))
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(_self_test())
