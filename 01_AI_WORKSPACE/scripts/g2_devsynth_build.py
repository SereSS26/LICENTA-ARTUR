#!/usr/bin/env python3
"""G2 / D2a: deterministic **DEV-synth v1** generator (Cityscapes val + COCO val2017 object pastes on the road).

Spec = **AMD-PREREG-D2-03** (``coord/DECISIONS.md``), committed BEFORE any UEM run on DEV-synth. CPU only, no model,
no GPU: this builds source data (images + labels), it measures nothing.

PREREG §0: ``DEV-synth = Cityscapes val + COCO pastes disjoint from TRAIN``. UEM D-D was trained on Cityscapes
train + pastes from COCO **train2017**; we paste from COCO **val2017** (image-disjoint; class overlap is NOT avoided:
UEM saw the same COCO categories as pasted obstacles, audit #14 obs. 1, a declared limitation).

Every number below is a constant of the spec (changing any of them = new spec version + new amendment):

* **Base frames:** all 484 Cityscapes ``leftImg8bit/val`` frames with ``road`` pixels (``labelId == 7`` > 0; 16 of the
  500 val frames — 14 in lindau, 2 in munster — have 0 road pixels and therefore empty ROI, which ``SMIYCEvaluator``
  and ``frame_records`` reject; they are excluded deterministically from ``gtFine_labelIds`` and recorded in the
  build JSON). 484 = 121 × 4 (frankfurt 267, lindau 45, munster 172), 1024x2048, extracted from the local archives
  (``manifests/local_archives.json``).
* **ROI / label (LaF raw convention, same ``label_remap`` as the DEV-real manifests):** raw ``1`` = Cityscapes
  ``road`` (labelId 7) not covered by a paste, raw ``2`` = pasted obstacle, raw ``0`` = everything else (void).
  ``label_remap = {0: 255, 1: 0, 2: 1}``.
* **Source pool:** the 799 ``ood_seg_val2017`` masks (Meta-OoD procedure, iter #15) minus the 16 empty ones minus
  the 29 that contain a crowd annotation -> 754 masks (audit #15 obs. 1-2). Source **object** = the largest
  8-connected component of ``mask == 254`` (ties -> lowest ``scipy.ndimage.label`` index). One object per paste,
  NOT the union of all objects as UEM ``mix_object`` pastes (audit #15 obs. 3): a union shrunk to 50-1024 px would
  split into several GT instances of uncontrolled area. Pixels are read like UEM (``PIL ... .convert('RGB')``).
* **Pastes per frame:** ``K = 3``; target bins = the official area bins ``{0,1,2,3} \\ {frame_idx mod 4}`` (363
  targets per bin over 484 road frames), pasted largest bin first. Bin bounds (px): ``[50,256) [256,1024) [1024,4096)
  [4096,16384)``. Target area ~ log-uniform inside the bin.
* **Scaling (downscale only, ``s <= 1``):** ``s = sqrt(target / A_src)``; object crop and its mask resized with
  ``cv2.INTER_AREA``; colours are mask-normalised (``resize(rgb*m) / resize(m)``) so the COCO background does not
  bleed into the border; mask ``= resize(m) >= 0.5``; keep its largest 8-connected component. Up to 3 refinements
  ``s <- min(1, s*sqrt(target/area))`` until the final area lies in the target bin, else the next source is drawn.
* **Placement ("on the road"):** top-left uniform over ALL positions where the object mask dilated by
  ``MARGIN = 4`` px (Chebyshev) lies entirely on free road (labelId 7 and not already pasted). Hence every obstacle
  is one 8-connected GT instance enclosed by a >= 4 px road ring, and pastes never touch. No perspective model.
  Hard paste (no blending), as UEM ``mix_object``.
* **Retries / drops:** up to 64 source draws per target; if none fits, the target is dropped and reported (no
  fallback, no resampling of the bin).
* **Randomness:** one ``np.random.default_rng(SeedSequence([SEED, frame_idx]))`` per frame (``frame_idx`` = rank of
  the Cityscapes id in sorted order), so the output does not depend on worker count or processing order.
* **Sequences:** ``seq_id = "<city>_<seq>"`` (Cityscapes native ids; frankfurt has 2 long drives, lindau 59 and
  munster 174 one-frame sequences). The D2a analysis declares its own folds (city-level) in AMD-PREREG-D2-04.

Sub-commands:

* ``extract-cityscapes``  extract the 500 val frames + labelIds from the local zips into ``data/Cityscapes``.
* ``build``               write ``data/DEV_synth/v1`` + ``results/g2/d2a/dev_synth_v1.manifest_candidate.json``
                          (LaF manifest schema; ``manifests/`` is Gemini's) + ``dev_synth_v1_build.json``.
* ``verify``              re-derive every invariant from the files on disk (sha256, label algebra vs. the base
                          labelIds, image == base outside obstacles, one official GT instance per paste via the
                          pinned SMIYC ``default_instancer``, area in bin, road ring, spacing).
* ``log-forge``           build record + manifest candidate as Forge artifacts, one row per frame (stage debug).
* ``self-test``           (a) rebuild a frame subset in a temp dir with 1 and 3 workers -> byte-identical to the
                          main build; (b) mutation controls: verify must FAIL on 1 changed label pixel and on 1
                          changed image pixel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import tempfile
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[1]
SPEC = "dev_synth/v1 (AMD-PREREG-D2-03)"
SEED = 20261215
K_PASTES = 3
BINS: tuple[tuple[int, int], ...] = ((50, 256), (256, 1024), (1024, 4096), (4096, 16384))
MARGIN = 4
MAX_SOURCE_DRAWS = 64
MAX_REFINE = 3
ROAD_LABEL_ID = 7
OOD_ID = 254
RAW_VOID, RAW_ROAD, RAW_OBS = 0, 1, 2
LABEL_REMAP = {"0": 255, "1": 0, "2": 1}
H, W = 1024, 2048
N_CS_VAL = 500
N_CS_VAL_ROAD = 484

CS_ZIP_IMG = Path("/home/ai/Downloads/archive(1).zip")
CS_ZIP_GT = Path("/home/ai/Downloads/archive(2).zip")
CS_ROOT = WS / "data/Cityscapes"
CS_IMG_RE = re.compile(r"^leftImg8bit/val/([a-z]+)/(\1_\d{6}_\d{6})_leftImg8bit\.png$")
CS_GT_RE = re.compile(r"^gtFine/val/([a-z]+)/(\1_\d{6}_\d{6})_gtFine_labelIds\.png$")

COCO_ROOT = WS / "data/COCO"
COCO_MASKS = COCO_ROOT / "annotations/ood_seg_val2017"
COCO_IMAGES = COCO_ROOT / "val2017"
COCO_MASKS_TREE_SHA256 = "5e0a11757ad6d8752f41f15f3bc2a7e62c94eaa2a3611d81b4f706190f648133"
COCO_IMAGES_TREE_SHA256 = "4139c13607c7470210971b49a57f8c476537ec68110819fee22553673fa7ef1b"
COCO_PROV = WS / "results/g2/d2a/coco_ood_seg_val2017_provenance.json"
COCO_PROV_SHA256 = "6a19559a849afcb8aaee9b5bff456859fcebc97eea2d4b3c8927b6b1de0fdc5a"
N_POOL_EXPECTED = 754

OUT_ROOT = WS / "data/DEV_synth/v1"
META_DIR = WS / "results/g2/d2a"
MANIFEST_OUT = META_DIR / "dev_synth_v1.manifest_candidate.json"
BUILD_OUT = META_DIR / "dev_synth_v1_build.json"


# ------------------------------------------------------------------------------------------------ hashing
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def tree_sha256(parent: Path, sub: str) -> tuple[str, int]:
    """sha256 of the sorted ``sha256sum`` lines ``"<hex>  <relpath>\\n"`` over every file under ``parent/sub``
    (== ``cd parent && find sub -type f | LC_ALL=C sort | xargs sha256sum | sha256sum``; iter #14/#15 convention,
    recursive)."""
    root = parent / sub
    rels = sorted(str(p.relative_to(parent)) for p in root.rglob("*") if p.is_file())
    h = hashlib.sha256()
    for r in rels:
        h.update(f"{sha256_file(parent / r)}  {r}\n".encode())
    return h.hexdigest(), len(rels)


def script_sha256() -> str:
    return sha256_file(Path(__file__).resolve())


def rel(p: Path) -> str:
    return str(p.relative_to(WS))


def git_state() -> tuple[str, bool]:
    sys.path.insert(0, str(WS / "src"))
    from roadobs.tracking import git_state as _gs

    return _gs(WS)


# ------------------------------------------------------------------------------------------------ cityscapes
def cs_paths(cs_id: str) -> tuple[Path, Path]:
    city = cs_id.split("_")[0]
    return (CS_ROOT / "leftImg8bit/val" / city / f"{cs_id}_leftImg8bit.png",
            CS_ROOT / "gtFine/val" / city / f"{cs_id}_gtFine_labelIds.png")


def cs_ids() -> list[str]:
    ids = sorted(p.name[: -len("_leftImg8bit.png")] for p in (CS_ROOT / "leftImg8bit/val").rglob("*_leftImg8bit.png"))
    if len(ids) != N_CS_VAL:
        raise SystemExit(f"expected {N_CS_VAL} Cityscapes val frames under {CS_ROOT}, found {len(ids)} "
                         f"(run extract-cityscapes)")
    return ids


def cs_road_ids() -> tuple[list[str], list[str]]:
    """Deterministic partition of the 500 Cityscapes val frames into (with_road, zero_road) using gtFine_labelIds."""
    from PIL import Image

    keep, excl = [], []
    for cid in cs_ids():
        _, lp = cs_paths(cid)
        ids = np.array(Image.open(lp))
        if (ids == ROAD_LABEL_ID).any():
            keep.append(cid)
        else:
            excl.append(cid)
    if len(keep) != N_CS_VAL_ROAD:
        raise SystemExit(f"expected {N_CS_VAL_ROAD} Cityscapes val frames with road pixels, found {len(keep)}")
    return keep, excl


def cmd_extract_cityscapes(args: argparse.Namespace) -> int:
    """Extract only names matching the strict val patterns (no path traversal possible); zipfile checks CRC-32."""
    t0 = time.time()
    picked: dict[str, list[str]] = {}
    for zp, rx, kind in ((CS_ZIP_IMG, CS_IMG_RE, "leftImg8bit"), (CS_ZIP_GT, CS_GT_RE, "gtFine_labelIds")):
        with zipfile.ZipFile(zp) as zf:
            names = sorted(n for n in zf.namelist() if rx.match(n))
            if len(names) != N_CS_VAL:
                raise SystemExit(f"{zp}: {len(names)} {kind} val members, expected {N_CS_VAL}")
            for n in names:
                dst = CS_ROOT / n
                if dst.exists():
                    raise SystemExit(f"refusing to overwrite {dst}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(n) as src, open(dst, "wb") as out:
                    shutil.copyfileobj(src, out)   # ZipExtFile raises BadZipFile on a CRC mismatch
            picked[kind] = names
    ids_img = [CS_IMG_RE.match(n).group(2) for n in picked["leftImg8bit"]]  # type: ignore[union-attr]
    ids_gt = [CS_GT_RE.match(n).group(2) for n in picked["gtFine_labelIds"]]  # type: ignore[union-attr]
    if ids_img != ids_gt:
        raise SystemExit("leftImg8bit and gtFine val ids differ")
    t_img, n_img = tree_sha256(CS_ROOT, "leftImg8bit")
    t_gt, n_gt = tree_sha256(CS_ROOT, "gtFine")
    out = {"what": "Cityscapes val (leftImg8bit + gtFine labelIds) extracted for DEV-synth v1",
           "zips": {"leftImg8bit": str(CS_ZIP_IMG), "gtFine": str(CS_ZIP_GT)},
           "per_city": dict(Counter(i.split("_")[0] for i in ids_img)),
           "leftImg8bit_tree_sha256": t_img, "n_leftImg8bit": n_img,
           "gtFine_labelIds_tree_sha256": t_gt, "n_gtFine_labelIds": n_gt, "seconds": round(time.time() - t0, 1)}
    print(json.dumps(out, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ sources
def largest_cc(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Largest 8-connected component (ties -> lowest label index) as a bool array, and its area."""
    from scipy import ndimage

    lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return np.zeros_like(mask, dtype=bool), 0
    counts = np.bincount(lab.ravel())[1:]
    k = int(np.argmax(counts)) + 1
    return lab == k, int(counts[k - 1])


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1


def build_pool() -> list[dict[str, Any]]:
    """754 non-empty, crowd-free masks, each with its largest object (area, bbox); sorted by file name."""
    from PIL import Image

    if sha256_file(COCO_PROV) != COCO_PROV_SHA256:
        raise SystemExit(f"{COCO_PROV} sha256 drift")
    prov = json.loads(COCO_PROV.read_text(encoding="utf-8"))
    pool = []
    for pm in sorted(prov["per_mask"], key=lambda d: d["name"]):
        if pm["ood_px"] == 0 or pm["n_crowd"] > 0:
            continue
        m = np.array(Image.open(COCO_MASKS / pm["name"]).convert("L")) == OOD_ID
        if int(m.sum()) != pm["ood_px"]:
            raise SystemExit(f"{pm['name']}: ood_px drift")
        obj, area = largest_cc(m)
        y0, x0, y1, x1 = bbox(obj)
        pool.append({"name": pm["name"], "ood_px": pm["ood_px"], "obj_area": area, "obj_bbox": [y0, x0, y1, x1]})
    if len(pool) != N_POOL_EXPECTED:
        raise SystemExit(f"pool has {len(pool)} masks, expected {N_POOL_EXPECTED}")
    return pool


def load_source(src: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Object crop (RGB uint8, read like UEM COCOPastable) and its bool mask, cropped to the object bbox."""
    from PIL import Image

    m = np.array(Image.open(COCO_MASKS / src["name"]).convert("L")) == OOD_ID
    obj, area = largest_cc(m)
    if area != src["obj_area"]:
        raise RuntimeError(f"{src['name']}: object area drift")
    img = np.array(Image.open(COCO_IMAGES / (src["name"][:-4] + ".jpg")).convert("RGB"))
    if img.shape[:2] != m.shape:
        raise RuntimeError(f"{src['name']}: image/mask shape mismatch")
    y0, x0, y1, x1 = src["obj_bbox"]
    return img[y0:y1, x0:x1].copy(), obj[y0:y1, x0:x1].copy()


# ------------------------------------------------------------------------------------------------ generator
def scale_object(rgb: np.ndarray, mask: np.ndarray, area_src: int, target: float, lo: int, hi: int
                 ) -> tuple[np.ndarray, np.ndarray, float, int] | None:
    import cv2

    s = min(1.0, math.sqrt(target / area_src))
    fm = mask.astype(np.float32)
    num_src = rgb.astype(np.float32) * fm[..., None]
    for it in range(MAX_REFINE):
        h, w = mask.shape
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        if (nh, nw) == (h, w):
            den, num = fm, num_src
        else:
            den = cv2.resize(fm, (nw, nh), interpolation=cv2.INTER_AREA)
            num = cv2.resize(num_src, (nw, nh), interpolation=cv2.INTER_AREA)
        m, area = largest_cc(den >= 0.5)
        if lo <= area < hi:
            y0, x0, y1, x1 = bbox(m)
            col = num[y0:y1, x0:x1] / np.maximum(den[y0:y1, x0:x1], 0.5)[..., None]
            out = np.clip(np.rint(col), 0, 255).astype(np.uint8)
            return out, m[y0:y1, x0:x1], s, it
        if area == 0:
            return None
        s = min(1.0, s * math.sqrt(target / area))
    return None


def chebyshev_dilate(mask: np.ndarray, r: int) -> np.ndarray:
    from scipy import ndimage

    padded = np.pad(mask, r)
    return ndimage.binary_dilation(padded, structure=np.ones((3, 3), dtype=bool), iterations=r)


def sample_position(free: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> tuple[int, int] | None:
    """Uniform top-left (of ``mask``) over all positions where ``dilate(mask, MARGIN)`` lies on ``free``."""
    from scipy import signal

    fp = chebyshev_dilate(mask, MARGIN)
    fh, fw = fp.shape
    if fh > free.shape[0] or fw > free.shape[1]:
        return None
    blocked = (~free).astype(np.float64)
    corr = signal.fftconvolve(blocked, fp[::-1, ::-1].astype(np.float64), mode="valid")
    cand = np.flatnonzero(corr < 0.5)
    if cand.size == 0:
        return None
    k = int(cand[int(rng.integers(cand.size))])
    y, x = divmod(k, corr.shape[1])
    if (fp & ~free[y:y + fh, x:x + fw]).any():
        raise RuntimeError("FFT candidate failed the exact footprint check")
    return y + MARGIN, x + MARGIN


def frame_bins(frame_idx: int) -> list[int]:
    return sorted((b for b in range(len(BINS)) if b != frame_idx % len(BINS)), reverse=True)


def out_paths(root: Path, cs_id: str) -> tuple[Path, Path]:
    city = cs_id.split("_")[0]
    return (root / "leftImg8bit" / city / f"{cs_id}_dsv1_leftImg8bit.png",
            root / "labelRaw" / city / f"{cs_id}_dsv1_labelRaw.png")


_POOL: list[dict[str, Any]] = []
_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _init_worker(pool: list[dict[str, Any]]) -> None:
    import cv2

    cv2.setNumThreads(1)
    _POOL[:] = pool
    _CACHE.clear()


def make_frame(frame_idx: int, cs_id: str, out_root: str) -> dict[str, Any]:
    from PIL import Image

    ip, lp = cs_paths(cs_id)
    base = np.array(Image.open(ip).convert("RGB"))
    ids = np.array(Image.open(lp))
    if base.shape != (H, W, 3) or ids.shape != (H, W):
        raise RuntimeError(f"{cs_id}: unexpected shape {base.shape} {ids.shape}")
    road = ids == ROAD_LABEL_ID
    free = road.copy()
    obstacle = np.zeros((H, W), dtype=bool)
    img = base.copy()
    rng = np.random.default_rng(np.random.SeedSequence([SEED, frame_idx]))
    pastes, drops = [], []
    for b in frame_bins(frame_idx):
        lo, hi = BINS[b]
        target = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        placed = None
        for draw in range(1, MAX_SOURCE_DRAWS + 1):
            src = _POOL[int(rng.integers(len(_POOL)))]
            if src["obj_area"] < target:
                continue
            if src["name"] not in _CACHE:
                _CACHE[src["name"]] = load_source(src)
            rgb, msk = _CACHE[src["name"]]
            sc = scale_object(rgb, msk, src["obj_area"], target, lo, hi)
            if sc is None:
                continue
            prgb, pm, s, n_ref = sc
            pos = sample_position(free, pm, rng)
            if pos is None:
                continue
            placed = (src, prgb, pm, s, n_ref, pos, draw)
            break
        if placed is None:
            drops.append({"bin": b, "target_area": target})
            continue
        src, prgb, pm, s, n_ref, (y, x), draw = placed
        h, w = pm.shape
        img[y:y + h, x:x + w][pm] = prgb[pm]
        obstacle[y:y + h, x:x + w] |= pm
        free[y:y + h, x:x + w] &= ~pm
        area = int(pm.sum())
        pastes.append({"bin": b, "target_area": target, "area": area, "tau_z1": area / 196.0,
                       "bbox": [y, x, y + h, x + w], "source": src["name"], "source_obj_area": src["obj_area"],
                       "scale": s, "n_refine": n_ref, "n_draws": draw})
    raw = np.where(obstacle, RAW_OBS, np.where(road, RAW_ROAD, RAW_VOID)).astype(np.uint8)
    oi, ol = out_paths(Path(out_root), cs_id)
    oi.parent.mkdir(parents=True, exist_ok=True)
    ol.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(oi, format="PNG")   # uint8 HxWx3 -> RGB
    Image.fromarray(raw).save(ol, format="PNG")   # uint8 HxW -> L
    return {"frame_idx": frame_idx, "cs_id": cs_id, "pastes": pastes, "drops": drops,
            "n_road_px": int(road.sum()), "n_obstacle_px": int(obstacle.sum())}


def run_frames(frames: list[tuple[int, str]], out_root: Path, pool: list[dict[str, Any]], workers: int
               ) -> list[dict[str, Any]]:
    if workers <= 1:
        _init_worker(pool)
        return [make_frame(i, c, str(out_root)) for i, c in frames]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(pool,)) as ex:
        futs = [ex.submit(make_frame, i, c, str(out_root)) for i, c in frames]
        return [f.result() for f in futs]


def env_versions() -> dict[str, str]:
    import cv2
    import PIL
    import scipy

    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "opencv": cv2.__version__, "pillow": PIL.__version__}


def check_inputs() -> dict[str, Any]:
    t_m, n_m = tree_sha256(COCO_MASKS.parent, COCO_MASKS.name)
    if (t_m, n_m) != (COCO_MASKS_TREE_SHA256, 799):
        raise SystemExit(f"COCO masks tree drift: {t_m} ({n_m})")
    t_i, n_i = tree_sha256(COCO_IMAGES.parent, COCO_IMAGES.name)
    if (t_i, n_i) != (COCO_IMAGES_TREE_SHA256, 5000):
        raise SystemExit(f"COCO val2017 tree drift: {t_i} ({n_i})")
    t_ci, n_ci = tree_sha256(CS_ROOT, "leftImg8bit")
    t_cg, n_cg = tree_sha256(CS_ROOT, "gtFine")
    if (n_ci, n_cg) != (N_CS_VAL, N_CS_VAL):
        raise SystemExit("Cityscapes val incomplete")
    return {"coco_masks_tree_sha256": t_m, "coco_val2017_tree_sha256": t_i, "coco_provenance_sha256": COCO_PROV_SHA256,
            "cityscapes_leftImg8bit_val_tree_sha256": t_ci, "cityscapes_gtFine_labelIds_val_tree_sha256": t_cg}


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    pastes = [p for r in results for p in r["pastes"]]
    drops = [d for r in results for d in r["drops"]]
    by_bin = {f"{lo}-{hi}": sum(1 for p in pastes if p["bin"] == b) for b, (lo, hi) in enumerate(BINS)}
    areas = np.array([p["area"] for p in pastes], dtype=np.float64)
    q = {f"q{int(k * 100):02d}": float(np.quantile(areas, k)) for k in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)}
    by_city: dict[str, dict[str, int]] = {}
    for r in results:
        c = r["cs_id"].split("_")[0]
        d = by_city.setdefault(c, {"frames": 0, "pastes": 0})
        d["frames"] += 1
        d["pastes"] += len(r["pastes"])
    return {"n_frames": len(results), "n_pastes": len(pastes), "n_drops": len(drops),
            "drops_by_bin": dict(Counter(f"{BINS[d['bin']][0]}-{BINS[d['bin']][1]}" for d in drops)),
            "pastes_by_bin": by_bin, "area_quantiles": q, "by_city": by_city,
            "frames_by_n_pastes": dict(Counter(str(len(r["pastes"])) for r in results)),
            "n_distinct_sources": len({p["source"] for p in pastes}),
            "max_source_reuse": max(Counter(p["source"] for p in pastes).values()),
            "n_refine_hist": dict(Counter(str(p["n_refine"]) for p in pastes)),
            "mean_draws": float(np.mean([p["n_draws"] for p in pastes]))}


def manifest_items(results: list[dict[str, Any]], out_root: Path) -> list[dict[str, Any]]:
    items = []
    for r in results:
        cs_id = r["cs_id"]
        city, seq = cs_id.split("_")[:2]
        oi, ol = out_paths(out_root, cs_id)
        bi, bl = cs_paths(cs_id)
        items.append({"image_id": f"{cs_id}_dsv1", "seq_id": f"{city}_{seq}", "city": city,
                      "image": rel(oi), "label": rel(ol), "sha256": sha256_file(oi), "label_sha256": sha256_file(ol),
                      "base_image": rel(bi), "base_image_sha256": sha256_file(bi),
                      "base_label": rel(bl), "base_label_sha256": sha256_file(bl), "n_pastes": len(r["pastes"])})
    return items


def cmd_build(args: argparse.Namespace) -> int:
    t0 = time.time()
    if OUT_ROOT.exists() and any(OUT_ROOT.rglob("*")):
        raise SystemExit(f"{OUT_ROOT} is not empty (a build is immutable; delete it explicitly to rebuild)")
    git_sha, dirty = git_state()
    if dirty and not args.allow_dirty:
        raise SystemExit(f"git tree is dirty at {git_sha}: commit the generator + AMD-PREREG-D2-03 first")
    inputs = check_inputs()
    pool = build_pool()
    road_ids, excluded_ids = cs_road_ids()
    frames = list(enumerate(road_ids))
    results = run_frames(frames, OUT_ROOT, pool, args.workers)
    items = manifest_items(results, OUT_ROOT)
    t_img, n_img = tree_sha256(OUT_ROOT, "leftImg8bit")
    t_lbl, n_lbl = tree_sha256(OUT_ROOT, "labelRaw")
    META_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"split": "DEV-synth-v1",
                "source": "Cityscapes val with road pixels (484/500, leftImg8bit + gtFine labelIds; 16 zero-road "
                          "empty-ROI frames excluded) + COCO val2017 objects (Meta-OoD ood_seg_val2017, 754-mask "
                          "pool) pasted on the road; scripts/g2_devsynth_build.py, AMD-PREREG-D2-03",
                "label_remap": LABEL_REMAP, "spec": SPEC, "generator_sha256": script_sha256(), "items": items}
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    build = {"what": "DEV-synth v1 build record", "spec": SPEC, "script": rel(Path(__file__).resolve()),
             "script_sha256": script_sha256(), "git_sha": git_sha, "git_dirty": dirty,
             "env": env_versions(), "workers": args.workers,
             "constants": {"SEED": SEED, "K_PASTES": K_PASTES, "BINS": BINS, "MARGIN": MARGIN,
                           "MAX_SOURCE_DRAWS": MAX_SOURCE_DRAWS, "MAX_REFINE": MAX_REFINE,
                           "ROAD_LABEL_ID": ROAD_LABEL_ID, "LABEL_REMAP": LABEL_REMAP,
                           "N_CS_VAL": N_CS_VAL, "N_CS_VAL_ROAD": N_CS_VAL_ROAD},
             "excluded_zero_road_ids": excluded_ids,
             "inputs": inputs, "pool": {"n": len(pool), "obj_area_quantiles":
                                        {f"q{int(k * 100):02d}": float(np.quantile([p["obj_area"] for p in pool], k))
                                         for k in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)}},
             "output": {"root": rel(OUT_ROOT), "leftImg8bit_tree_sha256": t_img, "n_images": n_img,
                        "labelRaw_tree_sha256": t_lbl, "n_labels": n_lbl,
                        "manifest_candidate": rel(MANIFEST_OUT), "manifest_candidate_sha256": sha256_file(MANIFEST_OUT)},
             "summary": summarize(results), "per_frame": results, "seconds": round(time.time() - t0, 1)}
    BUILD_OUT.write_text(json.dumps(build, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: build[k] for k in ("output", "summary", "seconds")}, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ verify
def verify_frame(item: dict[str, Any], frame: dict[str, Any], off: Any, img_path: Path, lbl_path: Path
                 ) -> list[str]:
    """Every invariant of AMD-PREREG-D2-03 from the files alone; returns the list of violations."""
    import cv2
    from scipy import ndimage

    from eval_uem_dd import load_label  # the loader every UEM run uses (remap applied)

    bad: list[str] = []
    iid = item["image_id"]
    if sha256_file(img_path) != item["sha256"] or sha256_file(lbl_path) != item["label_sha256"]:
        bad.append(f"{iid}: sha256 mismatch")
    bi, bl = WS / item["base_image"], WS / item["base_label"]
    if sha256_file(bi) != item["base_image_sha256"] or sha256_file(bl) != item["base_label_sha256"]:
        bad.append(f"{iid}: base sha256 mismatch")
    raw = cv2.imread(str(lbl_path), cv2.IMREAD_UNCHANGED)
    ids = cv2.imread(str(bl), cv2.IMREAD_UNCHANGED)
    img = cv2.imread(str(img_path))
    base = cv2.imread(str(bi))
    if raw is None or raw.shape != (H, W) or raw.dtype != np.uint8:
        return bad + [f"{iid}: label unreadable / wrong shape"]
    if not set(np.unique(raw).tolist()) <= {RAW_VOID, RAW_ROAD, RAW_OBS}:
        bad.append(f"{iid}: label values {np.unique(raw).tolist()}")
    road, obs = ids == ROAD_LABEL_ID, raw == RAW_OBS
    if (obs & ~road).any():
        bad.append(f"{iid}: obstacle pixels off the base road")
    if not np.array_equal(raw == RAW_ROAD, road & ~obs) or not np.array_equal(raw == RAW_VOID, ~road & ~obs):
        bad.append(f"{iid}: label != f(base labelIds, obstacles)")
    if not np.array_equal(img[~obs], base[~obs]):
        bad.append(f"{iid}: image differs from base outside obstacles")
    lab, n = ndimage.label(obs, structure=np.ones((3, 3), dtype=bool))
    pastes = frame["pastes"]
    if n != len(pastes) or item["n_pastes"] != len(pastes):
        bad.append(f"{iid}: {n} obstacle components, {len(pastes)} pastes recorded")
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    slices = ndimage.find_objects(lab)
    comp_by_key: dict[tuple[tuple[int, int, int, int], int], list[int]] = {}
    for k, sl in enumerate(slices, 1):
        if sl is None:
            continue
        cb = (int(sl[0].start), int(sl[1].start), int(sl[0].stop), int(sl[1].stop))
        comp_by_key.setdefault((cb, int(sizes[k - 1])), []).append(k)
    matched_ks: set[int] = set()
    for p in pastes:
        key = (tuple(int(x) for x in p["bbox"]), int(p["area"]))
        cands = [k for k in comp_by_key.get(key, []) if k not in matched_ks]
        if not cands:
            bad.append(f"{iid}: paste {p['source']} bbox/area {key} not matched to a unique component")
            continue
        k = cands[0]
        matched_ks.add(k)
        lo, hi = BINS[p["bin"]]
        if sizes[k - 1] != p["area"] or not lo <= p["area"] < hi:
            bad.append(f"{iid}: paste {p['source']} area {sizes[k - 1]} vs {p['area']} bin {p['bin']}")
        y0, x0, y1, x1 = p["bbox"]
        if y0 < MARGIN or x0 < MARGIN or y1 > H - MARGIN or x1 > W - MARGIN:
            bad.append(f"{iid}: paste {p['source']} violates {MARGIN}px border margin")
            continue
        ry0, rx0, ry1, rx1 = y0 - MARGIN, x0 - MARGIN, y1 + MARGIN, x1 + MARGIN
        comp = lab[ry0:ry1, rx0:rx1] == k
        ring = ndimage.binary_dilation(comp, structure=np.ones((3, 3), dtype=bool), iterations=MARGIN) & ~comp
        if not (raw[ry0:ry1, rx0:rx1][ring] == RAW_ROAD).all():
            bad.append(f"{iid}: paste {p['source']} road ring broken")
    if len(matched_ks) != n:
        bad.append(f"{iid}: matched {len(matched_ks)}/{n} obstacle components")
    # the official evaluation path: remapped label -> non-empty ROI -> pinned SMIYC default_instancer (50 / 10)
    lbl = load_label(lbl_path, item["_remap"])
    if int(np.count_nonzero(lbl < 255)) == 0:
        bad.append(f"{iid}: empty ROI (label < 255 is empty)")
    gt, _, _ = off.default_instancer(np.zeros((H, W), dtype=np.float32), lbl, 0.0, 50, 10)
    gt_sizes = sorted(np.bincount(gt)[1:][np.bincount(gt)[1:] > 0].tolist())
    if gt_sizes != sorted(int(p["area"]) for p in pastes):
        bad.append(f"{iid}: official GT instances {gt_sizes} != pastes")
    return bad


def run_verify(manifest: dict[str, Any], build: dict[str, Any], root_override: Path | None = None,
               only: set[str] | None = None) -> list[str]:
    for d in ("eval", "scripts"):
        if str(WS / d) not in sys.path:
            sys.path.insert(0, str(WS / d))
    import smiyc_wrapper as sw

    off = sw.load_official()
    per_frame = {f"{r['cs_id']}_dsv1": r for r in build["per_frame"]}
    bad: list[str] = []
    n = 0
    for it in manifest["items"]:
        if only is not None and it["image_id"] not in only:
            continue
        it = {**it, "_remap": manifest["label_remap"]}
        ip, lp = WS / it["image"], WS / it["label"]
        if root_override is not None:
            ip, lp = (root_override / Path(it["image"]).relative_to(rel(OUT_ROOT)),
                      root_override / Path(it["label"]).relative_to(rel(OUT_ROOT)))
        bad += verify_frame(it, per_frame[it["image_id"]], off, ip, lp)
        n += 1
    if only is None and n != N_CS_VAL_ROAD:
        bad.append(f"manifest has {n} items, expected {N_CS_VAL_ROAD}")
    return bad


def cmd_verify(args: argparse.Namespace) -> int:
    t0 = time.time()
    manifest = json.loads(MANIFEST_OUT.read_text(encoding="utf-8"))
    build = json.loads(BUILD_OUT.read_text(encoding="utf-8"))
    bad = []
    if manifest["label_remap"] != LABEL_REMAP or manifest["generator_sha256"] != build["script_sha256"]:
        bad.append("manifest header drift")
    if build["output"]["manifest_candidate_sha256"] != sha256_file(MANIFEST_OUT):
        bad.append("manifest candidate sha256 != build record")
    t_img, _ = tree_sha256(OUT_ROOT, "leftImg8bit")
    t_lbl, _ = tree_sha256(OUT_ROOT, "labelRaw")
    if (t_img, t_lbl) != (build["output"]["leftImg8bit_tree_sha256"], build["output"]["labelRaw_tree_sha256"]):
        bad.append("output tree sha256 drift")
    ids = [it["image_id"] for it in manifest["items"]]
    if len(set(ids)) != len(ids):
        bad.append("duplicate image ids")
    bad += run_verify(manifest, build)
    print(json.dumps({"verify": "PASS" if not bad else "FAIL", "n_violations": len(bad), "first": bad[:20],
                      "seconds": round(time.time() - t0, 1)}, indent=1))
    return 0 if not bad else 1


# ------------------------------------------------------------------------------------------------ self-test
def cmd_self_test(args: argparse.Namespace) -> int:
    """(a) order/worker independence, byte-exact vs. the main build; (b) verify FAILs on 1-pixel mutations."""
    manifest = json.loads(MANIFEST_OUT.read_text(encoding="utf-8"))
    build = json.loads(BUILD_OUT.read_text(encoding="utf-8"))
    ids, _ = cs_road_ids()
    pick = sorted({0, 1, 2, 3, 137, 267, 300, N_CS_VAL_ROAD - 1} | {int(i) for i in args.extra})
    frames = [(i, ids[i]) for i in pick]
    pool = build_pool()
    report: dict[str, Any] = {"frames": pick}
    with tempfile.TemporaryDirectory(prefix="devsynth_selftest_") as td:
        for workers, order in ((1, frames), (3, frames[::-1])):
            root = Path(td) / f"w{workers}"
            res = run_frames(order, root, pool, workers)
            same = 0
            for i, c in frames:
                a, b = out_paths(root, c), out_paths(OUT_ROOT, c)
                same += int(all(sha256_file(x) == sha256_file(y) for x, y in zip(a, b)))
            meta_ok = all(r["pastes"] == build["per_frame"][r["frame_idx"]]["pastes"] for r in res)
            report[f"workers{workers}"] = {"byte_identical": f"{same}/{len(frames)}", "meta_identical": meta_ok}
        only = {f"{c}_dsv1" for _, c in frames}
        report["verify_clean_subset"] = len(run_verify(manifest, build, only=only)) == 0
        # mutation controls on copies (the build itself is never touched)
        mroot = Path(td) / "mut"
        c = ids[pick[1]]
        for kind in ("label", "image"):
            shutil.rmtree(mroot, ignore_errors=True)
            src_i, src_l = out_paths(OUT_ROOT, c)
            dst_i, dst_l = out_paths(mroot, c)
            dst_i.parent.mkdir(parents=True, exist_ok=True)
            dst_l.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_i, dst_i)
            shutil.copy2(src_l, dst_l)
            import cv2

            if kind == "label":
                a = cv2.imread(str(dst_l), cv2.IMREAD_UNCHANGED)
                ys, xs = np.nonzero(a == RAW_ROAD)
                a[ys[0], xs[0]] = RAW_OBS
                cv2.imwrite(str(dst_l), a)
            else:
                a = cv2.imread(str(dst_i))
                ys, xs = np.nonzero(cv2.imread(str(dst_l), cv2.IMREAD_UNCHANGED) == RAW_ROAD)
                a[ys[0], xs[0], 0] ^= 1
                cv2.imwrite(str(dst_i), a)
            # sha check would catch it trivially; also blank the sha so the semantic checks must catch it
            it = next(x for x in manifest["items"] if x["image_id"] == f"{c}_dsv1")
            m2 = {**manifest, "items": [{**it, "sha256": sha256_file(dst_i), "label_sha256": sha256_file(dst_l)}]}
            v = run_verify(m2, build, root_override=mroot, only={it["image_id"]})
            report[f"mutation_{kind}"] = {"detected": len(v) > 0, "violations": v[:3]}
    ok = (all(report[f"workers{w}"]["byte_identical"] == f"{len(frames)}/{len(frames)}"
              and report[f"workers{w}"]["meta_identical"] for w in (1, 3))
          and report["verify_clean_subset"] and report["mutation_label"]["detected"]
          and report["mutation_image"]["detected"])
    report["self_test"] = "PASS" if ok else "FAIL"
    print(json.dumps(report, indent=1))
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ forge
def cmd_log_forge(args: argparse.Namespace) -> int:
    """Provenance of the build on Forge (audit #15 obs. 4): build record + manifest candidate as artifacts and one
    row per frame. Stage ``debug``: no model and no metric of any model is involved (data only)."""
    sys.path.insert(0, str(WS / "src"))
    from roadobs.tracking import ForgeRun, collect_provenance

    if args.verify_first and cmd_verify(args) != 0:
        raise SystemExit("verify FAILED: nothing logged")
    manifest = json.loads(MANIFEST_OUT.read_text(encoding="utf-8"))
    build = json.loads(BUILD_OUT.read_text(encoding="utf-8"))
    prov = collect_provenance(manifest_path=MANIFEST_OUT)
    sm = build["summary"]
    metrics = {"n_frames": sm["n_frames"], "n_pastes": sm["n_pastes"], "n_drops": sm["n_drops"],
               "n_distinct_sources": sm["n_distinct_sources"], "max_source_reuse": sm["max_source_reuse"],
               **{f"pastes_bin_{k.replace('-', '_')}": v for k, v in sm["pastes_by_bin"].items()},
               **{f"area_{k}": v for k, v in sm["area_quantiles"].items()}}
    per_frame = {f"{r['cs_id']}_dsv1": r for r in build["per_frame"]}
    rows = []
    for it in manifest["items"]:
        r = per_frame[it["image_id"]]
        areas = sorted(p["area"] for p in r["pastes"])
        rows.append({"image_id": it["image_id"], "seq_id": it["seq_id"], "city": it["city"],
                     "n_pastes": it["n_pastes"], "areas": json.dumps(areas), "n_drops": len(r["drops"]),
                     "n_road_px": r["n_road_px"], "sha256": it["sha256"], "label_sha256": it["label_sha256"]})
    cfg = {"data": "DEV-synth v1", "spec": SPEC, "generator_sha256": build["script_sha256"],
           "build_git_sha": build["git_sha"], "constants": build["constants"], "inputs": build["inputs"],
           "output": build["output"], "env": build["env"]}
    with ForgeRun(stage="debug", task_id=args.task_id, agent=args.agent, split="DEV-synth-v1", prereg_id="G2",
                  provenance=prov, config=cfg, mode=args.mode, tags=("data:dev_synth_v1", "AMD-PREREG-D2-03")) as run:
        run.log_artifact_file(BUILD_OUT, name="dev_synth_v1_build", artifact_type="dataset-provenance")
        run.log_artifact_file(MANIFEST_OUT, name="dev_synth_v1_manifest_candidate", artifact_type="manifest")
        run.finalize(n_evaluated=len(rows), n_manifest=len(manifest["items"]), metrics=metrics, per_image=rows)
        print(f"[g2_devsynth_build] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("extract-cityscapes")
    p = sub.add_parser("build")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--allow-dirty", action="store_true", help="debug only; the real build needs a clean tree")
    sub.add_parser("verify")
    p = sub.add_parser("self-test")
    p.add_argument("--extra", nargs="*", default=[])
    p = sub.add_parser("log-forge")
    p.add_argument("--task-id", default="G2-D2a-devsynth-v1-build")
    p.add_argument("--agent", default="gemini", choices=("gemini", "claude", "astra"))
    p.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    p.add_argument("--verify-first", action="store_true")
    args = ap.parse_args(argv)
    return {"extract-cityscapes": cmd_extract_cityscapes, "build": cmd_build, "verify": cmd_verify,
            "self-test": cmd_self_test, "log-forge": cmd_log_forge}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
