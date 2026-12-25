#!/usr/bin/env python3
"""V2-S2 P0 · Mandatory Anti-Shortcut Null Control (N1 / N2 / Clean / COCO) for Tiny RGB Detector.

Implements ``AMD-V2-S2-TINY-01 §(c)`` (mandatory gate before ANY real-obstacle ``RA-60`` or ``LaF-229`` evaluation):

* Uses ONLY ``train_val`` (296 frames, ``VAL_EPOCH = 0`` constant, deterministic seeds, role-restricted
  ``_check_train_path``). Zero ``LaF`` / ``CONFIRM`` / ``HOLDOUT`` / ``SOS`` / ``DEV-synth`` / ``TRAIN-CAL`` access.
* Four sets on the exact same 296 ``train_val`` frames (each set's SHA-256 logged):
  1. ``coco`` — real COCO ``train_val`` pastes identical to ``v2_tiny_rgb_train.ValSet`` (computes operating
     threshold ``t_op`` = best pixel-F1, verified against ``ckpt['val_set_sha256']``, and reference hit rate).
  2. ``clean`` — exact same 296 frames with zero pastes (clean-road ``fp_per_frame`` at ``area >= 10`` =
     SMIYC obstacle ``thresh_instsize``, plus ``area >= 50``).
  3. ``n1`` (**DECISIVE**) — road patches from the *same* frame, cut with a ``train_val`` COCO mask and pasted
     onto a disjoint free-road location via the exact training ``_blend`` (premultiplied alpha, colour match,
     defocus, noise).
  4. ``n2`` (**DESCRIPTIVE**) — Cityscapes non-road patches from a *different* ``train_val`` frame, cut with
     the same mask geometry and pasted via the exact training ``_blend``.
  5. ``n3`` (optional, ``--with-n3``; added iter #77 by Claude) — **codec-fingerprint probe**: the *identical*
     N1 placements (same seed, same masks, same positions, same ``_blend`` draws; the codec uses its own
     ``default_rng([seed, epoch, index, 3, k])``), but each same-frame road patch is first passed through a
     COCO-like pipeline: bilinear resample by a log-uniform factor in ``N3_SCALE`` -> PIL JPEG (4:2:0) at
     quality ``N3_JPEG_Q`` -> bilinear back to the mask size. Content stays road, only the compression /
     resampling fingerprint changes. Why: pilot2 trains on N1 road patches as explicit negatives
     (``n1_neg_prob``) and on Cityscapes non-road crops as positives (``cs_obj_prob``), so for pilot2 N1 and
     N2 are in-generator by construction and can no longer separate "learned obstacles" from "learned the
     COCO-JPEG fingerprint". N3 is not in any training generator. Gate (same limits as N1):
     ``n3_hit_rate <= 0.10`` and ``<= 0.25 * coco_hit_rate``; ``gate_ra60 = PASS`` only if N1 and N3 pass.
* Hit rule: a patch is hit iff ``>= 50%`` of its hard-mask pixels satisfy ``logit >= t_op``.
* Failure criterion (``shortcut``): ``n1_hit_rate > 0.10`` (absolute) OR ``n1_hit_rate > 0.25 * coco_hit_rate``.
  A failing checkpoint is marked ``negative`` + ``shortcut`` on CoreWeave Forge and MUST NOT be evaluated on
  ``RA-60`` or ``LaF-229``.

Usage:
  GPU job (via ``scripts/gpu_queue_runner.py submit``):
    .venv/bin/python -B scripts/v2_tiny_rgb_null_control.py evaluate --ckpt <path.pt> --task-id <id> --mode online
  CPU self-test:
    .venv/bin/python -B scripts/v2_tiny_rgb_null_control.py self-test
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[1]
if str(WS / "src") not in sys.path:
    sys.path.insert(0, str(WS / "src"))

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_SHA256_AT_IMPORT = hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest()

SPLIT = "TRAIN-val-null-control-v1"
VAL_EPOCH = 0
LOGIT_LO, LOGIT_HI, N_HIST = -16.0, 16.0, 4096
THRESH_INSTSIZE = 10   # official SMIYC ObstacleTrack thresh_instsize (eval/smiyc_wrapper.py:91)
THRESH_SEGSIZE = 50    # official SMIYC ObstacleTrack thresh_segsize (eval/smiyc_wrapper.py:91)
HIT_FRAC = 0.50        # AMD-V2-S2-TINY-01 §(c): >= 50% of patch pixels >= t_op
SHORTCUT_ABS_MAX = 0.10
SHORTCUT_REL_MAX = 0.25
BIN_EDGES = ((50, 256), (256, 1024), (1024, 4096), (4096, 1 << 62))
BIN_NAMES = ("50_256", "256_1024", "1024_4096", "4096_inf")
RESULT_DIR = WS / "results" / "v2" / "tiny_rgb"
CONTRACT_KEYS = {"stage", "task_id", "agent", "split", "prereg_id", "seed", "queue_job_id", "python", "wandb_version"}
N3_SCALE = (0.5, 2.0)    # log-uniform resample factor before the JPEG round trip
N3_JPEG_Q = (50, 90)     # PIL JPEG quality (inclusive), default 4:2:0 chroma subsampling as in COCO


@dataclass(frozen=True)
class NullControlCfg:
    val_seed: int = 20261226
    n1_seed: int = 20261227
    n2_seed: int = 20261228
    n_val: int = 296
    workers: int = 4
    n_panels: int = 4
    amp_bf16: bool = True
    with_n3: bool = False    # n3 reuses n1_seed on purpose (paired with N1: identical geometry)


def coco_like_codec(patch: np.ndarray, crng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Resample -> JPEG -> resample back; returns a uint8 patch of the same shape + the drawn parameters."""
    from PIL import Image

    h, w = patch.shape[:2]
    f = float(math.exp(crng.uniform(math.log(N3_SCALE[0]), math.log(N3_SCALE[1]))))
    q = int(crng.integers(N3_JPEG_Q[0], N3_JPEG_Q[1] + 1))
    hh, ww = max(8, int(round(h * f))), max(8, int(round(w * f)))
    im = Image.fromarray(np.ascontiguousarray(patch, np.uint8)).resize((ww, hh), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=q)
    dec = Image.open(io.BytesIO(buf.getvalue())).convert("RGB").resize((w, h), Image.BILINEAR)
    out = np.array(dec, np.uint8)
    assert out.shape == patch.shape
    return out, {"n3_scale": f, "n3_jpeg_q": q}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git_head_clean() -> tuple[str, bool]:
    sha = subprocess.run(["git", "-C", str(WS), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    st = subprocess.run(["git", "-C", str(WS), "status", "--porcelain", "--untracked-files=all", "--", "."],
                        capture_output=True, text=True, check=True).stdout
    return sha, not st.strip()


def frame_digest(image_id: str, rgb: np.ndarray, target: np.ndarray, lab: np.ndarray) -> str:
    """Identical per-frame digest formula to ``v2_tiny_rgb_train.ValSet``."""
    h = hashlib.sha256()
    for part in (image_id.encode(), rgb.tobytes(), target.tobytes(), lab.tobytes()):
        h.update(sha256_bytes(part).encode())
    return h.hexdigest()


def set_sha256(digests: list[str]) -> str:
    return sha256_bytes("".join(f"{i}:{d}\n" for i, d in enumerate(digests)).encode())


def _worker_init(_worker_id: int) -> None:
    """Prevent OpenCV / OpenMP thread oversubscription across DataLoader workers."""
    try:
        import cv2
        cv2.setNumThreads(0)
    except Exception:
        pass
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


# --------------------------------------------------------------------------------------
# Null-control samplers (N1 = same-frame road, N2 = other-frame Cityscapes non-road)
# --------------------------------------------------------------------------------------
class NullPasteSampler:
    """Deterministic ``train_val``-only sampler for ``clean``, ``n1`` (same-frame road), and ``n2`` (other-frame non-road)."""

    def __init__(self, kind: str, seed: int, splits: dict[str, Any] | None = None) -> None:
        from roadobs import train_paste as tp

        if kind not in ("clean", "n1", "n2", "n3"):
            raise ValueError(f"unsupported kind {kind!r}")
        sp = splits or tp.load_train_splits()
        self.kind = kind
        self.seed = int(seed)
        self.cfg = tp.PasteConfig()
        self.frames = list(sp["cityscapes"]["train_val"]["items"])
        self.coco_ids = list(sp["coco_ood_train2017"]["train_val"]["ids"])
        self.cities = frozenset(sp["cityscapes"]["train_val"]["cities"])
        self.coco_set = frozenset(str(i) for i in self.coco_ids)
        if any(f.get("city") not in self.cities for f in self.frames):
            raise ValueError("train_val frame outside role cities")
        if len(self.frames) < 2 or not self.coco_ids:
            raise ValueError("train_val pool too small")

    def __len__(self) -> int:
        return len(self.frames)

    def sample(self, epoch: int, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        from PIL import Image
        from roadobs import train_paste as tp

        D = tp.ds()
        rng = np.random.default_rng([self.seed, int(epoch), int(index)])
        it = self.frames[index % len(self.frames)]
        orig_rgb = np.array(Image.open(tp._check_train_path(WS / it["image"], self.cities)).convert("RGB"))
        lab = np.array(Image.open(tp._check_train_path(WS / it["label"], self.cities)))
        road = lab == tp.ROAD_ID
        rgb = orig_rgb.copy()
        target = np.zeros(lab.shape, np.uint8)
        halo = np.zeros(lab.shape, bool)
        pastes: list[dict[str, Any]] = []

        if self.kind == "clean":
            eval_label = np.full(lab.shape, tp.IGNORE, np.uint8)
            eval_label[road] = 0
            meta = {"kind": "clean", "role": "train_val", "seed": self.seed, "epoch": int(epoch),
                    "index": int(index), "image_id": it["image_id"], "n_requested": 0, "pastes": []}
            return rgb, target, eval_label, meta

        free = road.copy()
        n = 0 if rng.random() < self.cfg.neg_prob else int(rng.integers(self.cfg.n_paste[0], self.cfg.n_paste[1] + 1))

        donor_cache: dict[int, tuple[np.ndarray, np.ndarray, str]] = {}

        def get_donor(j: int) -> tuple[np.ndarray, np.ndarray, str]:
            if j not in donor_cache:
                dit = self.frames[j]
                drgb = np.array(Image.open(tp._check_train_path(WS / dit["image"], self.cities)).convert("RGB"))
                dlab = np.array(Image.open(tp._check_train_path(WS / dit["label"], self.cities)))
                donor_cache[j] = (drgb, dlab, dit["image_id"])
            return donor_cache[j]

        for _ in range(n):
            b = int(rng.choice(len(tp.BINS), p=self.cfg.bin_probs))
            lo, hi = tp.BINS[b]
            target_area = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
            placed = False
            for _t in range(self.cfg.max_tries):
                cid = self.coco_ids[int(rng.integers(len(self.coco_ids)))]
                src = tp.load_coco_object(cid, self.coco_set)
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
                h, w = m.shape
                fp = D.chebyshev_dilate(m, D.MARGIN)
                fy, fx = ty - D.MARGIN, tx - D.MARGIN

                if self.kind in ("n1", "n3"):
                    # Source road patch strictly inside road of the SAME frame, disjoint from target footprint
                    src_free = road.copy()
                    src_free[fy:fy + fp.shape[0], fx:fx + fp.shape[1]] = False
                    spos = D.sample_position(src_free, m, rng)
                    if spos is None:
                        continue
                    sy, sx = spos
                    patch_rgb = orig_rgb[sy:sy + h, sx:sx + w].copy()
                    src_meta: dict[str, Any] = {"src_image_id": it["image_id"], "src_yx": [int(sy), int(sx)]}
                    if self.kind == "n3":
                        # separate generator: `rng` stays in lock-step with N1 (paired geometry + _blend draws)
                        crng = np.random.default_rng([self.seed, int(epoch), int(index), 3, len(pastes)])
                        patch_rgb, cprm = coco_like_codec(patch_rgb, crng)
                        src_meta.update(cprm)
                else:
                    # N2: Cityscapes non-road pixels from a DIFFERENT train_val frame
                    j = (index + 1 + int(rng.integers(len(self.frames) - 1))) % len(self.frames)
                    drgb, dlab, did = get_donor(j)
                    non_road = (dlab != tp.ROAD_ID) & (dlab != 255) & (dlab != 0)
                    spos = D.sample_position(non_road, m, rng)
                    if spos is None:
                        continue
                    sy, sx = spos
                    patch_rgb = drgb[sy:sy + h, sx:sx + w].copy()
                    src_meta = {"src_image_id": did, "src_yx": [int(sy), int(sx)]}

                alpha, box, prm = tp._blend(rgb, patch_rgb, m, ty, tx, road, rng, self.cfg)
                y0, x0, y1, x1 = (int(v) for v in box)
                hm = np.zeros(lab.shape, bool)
                hm[ty:ty + h, tx:tx + w] = m
                target[hm] = 1
                halo[y0:y1, x0:x1] |= alpha > 0
                free[fy:fy + fp.shape[0], fx:fx + fp.shape[1]] &= ~fp
                pastes.append({"bin": b, "target_area": target_area, "area": int(m.sum()), "coco_mask_id": cid,
                               "yx": [int(ty), int(tx)], **src_meta, **prm})
                placed = True
                break
            if not placed:
                pastes.append({"bin": b, "target_area": target_area, "dropped": True})

        target[halo & (target == 0)] = tp.IGNORE
        eval_label = np.full(lab.shape, tp.IGNORE, np.uint8)
        eval_label[road] = 0
        eval_label[target == 1] = 1
        eval_label[halo & (target == 0) & road] = tp.IGNORE
        meta = {"kind": self.kind, "role": "train_val", "seed": self.seed, "epoch": int(epoch),
                "index": int(index), "image_id": it["image_id"], "n_requested": n, "pastes": pastes}
        return rgb, target, eval_label, meta


class PassDataset:
    def __init__(self, kind: str, seed: int, n_val: int) -> None:
        self.kind, self.seed, self.n_val, self._s = kind, int(seed), int(n_val), None

    def sampler(self) -> Any:
        if self._s is None:
            if self.kind == "coco":
                from roadobs.train_paste import TrainPasteSampler
                self._s = TrainPasteSampler("train_val", seed=self.seed)
            else:
                self._s = NullPasteSampler(self.kind, seed=self.seed)
        return self._s

    def __len__(self) -> int:
        return self.n_val

    def __getitem__(self, i: int) -> dict[str, Any]:
        import torch

        rgb, target, lab, meta = self.sampler().sample(VAL_EPOCH, int(i))
        dig = frame_digest(meta["image_id"], rgb, target, lab)
        n_placed = sum(1 for p in meta["pastes"] if not p.get("dropped"))
        return {
            "rgb": torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))),
            "target": torch.from_numpy(target),
            "label": torch.from_numpy(lab),
            "digest": dig,
            "image_id": meta["image_id"],
            "n_placed": n_placed,
            "i": int(i),
        }


# --------------------------------------------------------------------------------------
# Metrics (identical histogram/t_op + hit rule >= 50% + FP outside paste & halo)
# --------------------------------------------------------------------------------------
def hist_update(hp: Any, hn: Any, logits: Any, label: Any) -> None:
    import torch

    lg = logits.float().reshape(-1).clamp(LOGIT_LO, LOGIT_HI - 1e-4)
    lb = label.reshape(-1)
    idx = ((lg - LOGIT_LO) / (LOGIT_HI - LOGIT_LO) * N_HIST).long().clamp(0, N_HIST - 1)
    hp += torch.bincount(idx[lb == 1], minlength=N_HIST)
    hn += torch.bincount(idx[lb == 0], minlength=N_HIST)


def hist_metrics(hp: np.ndarray, hn: np.ndarray) -> dict[str, float]:
    hp, hn = np.asarray(hp, np.float64), np.asarray(hn, np.float64)
    P, N = hp.sum(), hn.sum()
    if P == 0 or N == 0:
        return {"AP": float("nan"), "FPR95": float("nan"), "pix_f1": float("nan"), "t_op": float("nan")}
    tp, fp = np.cumsum(hp[::-1]), np.cumsum(hn[::-1])
    rec, prec = tp / P, tp / np.maximum(tp + fp, 1e-12)
    d_rec = np.diff(np.concatenate([[0.0], rec]))
    ap = float((d_rec * prec).sum())
    fpr = fp / N
    i95 = int(np.searchsorted(rec, 0.95 - 1e-12))
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    j = int(np.argmax(f1))
    edges_desc = (LOGIT_LO + np.arange(N_HIST) * (LOGIT_HI - LOGIT_LO) / N_HIST)[::-1]
    return {"AP": ap, "FPR95": float(fpr[min(i95, len(fpr) - 1)]), "pix_f1": float(f1[j]), "t_op": float(edges_desc[j])}


def eval_frame_at_thresh(logit: np.ndarray, eval_label: np.ndarray, t_op: float) -> dict[str, Any]:
    """Evaluate one frame at fixed ``t_op``:
    * Patch hits: 8-connected components of ``eval_label == 1`` with ``>= 50%`` pixels ``>= t_op``.
    * Outside FP: 8-connected components of ``(logit >= t_op) & (eval_label == 0)`` (strictly on road,
      outside all pasted patches AND outside their ignored halos) with area ``>= THRESH_INSTSIZE`` (10 px)
      and ``>= THRESH_SEGSIZE`` (50 px).
    """
    from scipy import ndimage

    st = np.ones((3, 3), bool)
    gt = eval_label == 1
    pred_on_gt = (logit >= t_op) & (eval_label != 255)
    hits: list[tuple[int, bool, float]] = []
    g_lab, n_g = ndimage.label(gt, structure=st)
    if n_g:
        area = np.bincount(g_lab.ravel(), minlength=n_g + 1)[1:]
        on = np.bincount(g_lab.ravel(), weights=pred_on_gt.ravel(), minlength=n_g + 1)[1:]
        hits = [(int(a), bool(o >= HIT_FRAC * a), float(o / max(a, 1))) for a, o in zip(area, on, strict=True)]

    # Strictly outside pastes (label==1) and halos/non-road (label==255)
    pred_out = (logit >= t_op) & (eval_label == 0)
    p_lab, n_p = ndimage.label(pred_out, structure=st)
    n_fp_10 = n_fp_50 = 0
    if n_p:
        p_area = np.bincount(p_lab.ravel(), minlength=n_p + 1)[1:]
        n_fp_10 = int((p_area >= THRESH_INSTSIZE).sum())
        n_fp_50 = int((p_area >= THRESH_SEGSIZE).sum())

    road_scores = logit[eval_label == 0]
    p99 = float(np.percentile(road_scores, 99.0)) if road_scores.size else float("nan")
    mx = float(road_scores.max()) if road_scores.size else float("nan")
    return {"patches": hits, "n_fp_10": n_fp_10, "n_fp_50": n_fp_50, "road_p99": p99, "road_max": mx}


def aggregate_pass(per_frame: list[dict[str, Any]], n_placed: list[int], prefix: str) -> dict[str, float]:
    out: dict[str, float] = {}
    all_p = [p for f in per_frame for p in f["patches"]]
    out[f"{prefix}_n_patches"] = float(len(all_p))
    out[f"{prefix}_hit_rate"] = float(np.mean([h for _, h, _ in all_p])) if all_p else float("nan")
    out[f"{prefix}_mean_hit_frac"] = float(np.mean([fr for _, _, fr in all_p])) if all_p else float("nan")
    for (lo, hi), nm in zip(BIN_EDGES, BIN_NAMES, strict=True):
        b = [h for a, h, _ in all_p if lo <= a < hi]
        out[f"{prefix}_hit_rate_{nm}"] = float(np.mean(b)) if b else float("nan")
        out[f"{prefix}_n_patches_{nm}"] = float(len(b))
    out[f"{prefix}_fp_outside_per_frame"] = float(np.mean([f["n_fp_10"] for f in per_frame])) if per_frame else float("nan")
    out[f"{prefix}_fp50_outside_per_frame"] = float(np.mean([f["n_fp_50"] for f in per_frame])) if per_frame else float("nan")
    out[f"{prefix}_frac_frames_with_fp"] = float(np.mean([f["n_fp_10"] > 0 for f in per_frame])) if per_frame else float("nan")
    p99s = [f["road_p99"] for f in per_frame if math.isfinite(f["road_p99"])]
    mxs = [f["road_max"] for f in per_frame if math.isfinite(f["road_max"])]
    out[f"{prefix}_road_logit_p99_median"] = float(np.median(p99s)) if p99s else float("nan")
    out[f"{prefix}_road_logit_max"] = float(np.max(mxs)) if mxs else float("nan")
    # Also track zero-paste frames within pasted passes
    z = [f["n_fp_10"] for f, n in zip(per_frame, n_placed, strict=True) if n == 0]
    if z:
        out[f"{prefix}_fp_zero_paste_frames"] = float(np.mean(z))
    return out


def shortcut_verdict(n1_hit_rate: float, coco_hit_rate: float) -> dict[str, Any]:
    """AMD-V2-S2-TINY-01 §(c) failure rule: N1 > 10% absolute OR N1 > 0.25 * COCO reference hit rate."""
    abs_fail = (not math.isfinite(n1_hit_rate)) or (n1_hit_rate > SHORTCUT_ABS_MAX)
    if not math.isfinite(coco_hit_rate) or coco_hit_rate <= 0.0:
        rel_ratio = float("inf")
        rel_fail = True
    else:
        rel_ratio = n1_hit_rate / coco_hit_rate
        rel_fail = n1_hit_rate > (SHORTCUT_REL_MAX * coco_hit_rate)
    is_shortcut = bool(abs_fail or rel_fail)
    return {
        "is_shortcut": is_shortcut,
        "verdict": "SHORTCUT_FAIL" if is_shortcut else "PASS",
        "shortcut_abs_fail": bool(abs_fail),
        "shortcut_rel_fail": bool(rel_fail),
        "n1_hit_rate": float(n1_hit_rate),
        "coco_hit_rate": float(coco_hit_rate),
        "n1_over_coco": float(rel_ratio),
        "abs_limit": SHORTCUT_ABS_MAX,
        "rel_limit": SHORTCUT_REL_MAX,
    }


def make_panel(rgb: np.ndarray, eval_label: np.ndarray, logit: np.ndarray, t_op: float) -> np.ndarray:
    """RGB | RGB + patch GT (red) / pred>=t_op (cyan) | sigmoid(logit) heatmap, half-res."""
    rgb2 = rgb[::2, ::2].astype(np.float32)
    lab2 = eval_label[::2, ::2]
    lg2 = logit[::2, ::2].astype(np.float32)
    ov = rgb2.copy()
    ov[lab2 == 255] *= 0.4
    ov[lab2 == 1] = 0.35 * ov[lab2 == 1] + 0.65 * np.array([255, 0, 0], np.float32)
    pred = (lg2 >= t_op) & (lab2 != 255)
    ov[pred] = 0.4 * ov[pred] + 0.6 * np.array([0, 240, 255], np.float32)
    s = 1.0 / (1.0 + np.exp(-np.clip(lg2, -20.0, 20.0)))
    heat = np.repeat((s * 255.0)[..., None], 3, axis=2)
    return np.concatenate([rgb2, ov, heat], axis=1).clip(0, 255).astype(np.uint8)


def run_pass(model: Any, kind: str, seed: int, cfg: NullControlCfg, device: Any,
             t_op: float | None = None) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    ds = PassDataset(kind, seed, cfg.n_val)
    lkw: dict[str, Any] = {"num_workers": cfg.workers, "pin_memory": device.type == "cuda"}
    if cfg.workers:
        lkw.update(prefetch_factor=2, worker_init_fn=_worker_init)
    dl = DataLoader(ds, batch_size=1, shuffle=False, **lkw)

    compute_hist = t_op is None
    hp = torch.zeros(N_HIST, dtype=torch.long, device=device) if compute_hist else None
    hn = torch.zeros(N_HIST, dtype=torch.long, device=device) if compute_hist else None
    logits_cpu: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    rgbs_for_panels: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    digests, ids, n_placed = [], [], []
    per_frame: list[dict[str, Any]] = []

    t0 = time.time()
    model.eval()
    with torch.no_grad():
        for b in dl:
            x = b["rgb"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.amp_bf16 and device.type == "cuda"):
                lg = model(x)
            lg = lg.float()
            if not bool(torch.isfinite(lg).all()):
                raise FloatingPointError(f"non-finite logits on {kind}:{b['image_id'][0]}")
            if compute_hist:
                hist_update(hp, hn, lg, b["label"].to(device))
            lg_np = lg[0, 0].cpu().numpy().astype(np.float16)
            lab_np = b["label"][0].numpy()
            iid = b["image_id"][0]
            np_cnt = int(b["n_placed"][0])
            digests.append(b["digest"][0])
            ids.append(iid)
            n_placed.append(np_cnt)
            if compute_hist:
                logits_cpu.append(lg_np)
                labels.append(lab_np)
            else:
                per_frame.append(eval_frame_at_thresh(lg_np.astype(np.float32), lab_np, float(t_op)))
            if len(rgbs_for_panels) < cfg.n_panels and (kind == "clean" or np_cnt > 0):
                rgbs_for_panels.append((iid, b["rgb"][0].numpy().transpose(1, 2, 0), lab_np, lg_np))

    pix_m: dict[str, float] = {}
    if compute_hist:
        assert hp is not None and hn is not None
        pix_m = hist_metrics(hp.cpu().numpy(), hn.cpu().numpy())
        t_op = pix_m["t_op"] if math.isfinite(pix_m["t_op"]) else 0.0
        per_frame = [eval_frame_at_thresh(lg.astype(np.float32), lb, float(t_op))
                     for lg, lb in zip(logits_cpu, labels, strict=True)]

    assert t_op is not None
    agg = aggregate_pass(per_frame, n_placed, kind)
    panels = [(iid, make_panel(rgb, lb, lg, float(t_op))) for iid, rgb, lb, lg in rgbs_for_panels]
    per_image = [
        {"i": i, "image_id": iid, "kind": kind, "n_placed": n, "n_patches": len(f["patches"]),
         "n_hit": int(sum(h for _, h, _ in f["patches"])), "n_fp_10": f["n_fp_10"], "n_fp_50": f["n_fp_50"],
         "road_p99": f["road_p99"], "road_max": f["road_max"]}
        for i, (iid, n, f) in enumerate(zip(ids, n_placed, per_frame, strict=True))
    ]
    return {
        "kind": kind,
        "seed": seed,
        "set_sha256": set_sha256(digests),
        "n_evaluated": len(ids),
        "wall_s": time.time() - t0,
        "t_op": float(t_op),
        "pixel_metrics": pix_m,
        "metrics": agg,
        "panels": panels,
        "per_image": per_image,
    }


def evaluate_null_control(ckpt_path: Path, cfg: NullControlCfg, *, mode: str, task_id: str, agent: str,
                          allow_dirty: bool = False, run_dir: Path | None = None,
                          result_dir: Path = RESULT_DIR, device_name: str | None = None,
                          verify_tree: bool = True) -> dict[str, Any]:
    import torch
    from roadobs import train_paste as tp
    from roadobs.tiny_rgb import TinyRGBDetector, n_params
    from roadobs.tracking import ForgeRun, collect_provenance

    if sha256_file(SCRIPT_PATH) != SCRIPT_SHA256_AT_IMPORT:
        raise RuntimeError("v2_tiny_rgb_null_control.py changed on disk after import")
    head, clean = git_head_clean()
    if not clean and not allow_dirty:
        raise SystemExit("v2_tiny_rgb_null_control: git tree not clean (commit before submitting)")

    ckpt_path = Path(ckpt_path)
    ckpt_bytes = ckpt_path.read_bytes()
    ckpt_sha = sha256_bytes(ckpt_bytes)

    prov = collect_provenance(ckpt_paths={"tiny_rgb": ckpt_path}, manifest_path=WS / tp.SPLITS_REL)
    if not prov.hashes_verified:
        raise SystemExit(f"v2_tiny_rgb_null_control: verify_hashes failed: {list(prov.hash_problems)}")
    if prov.manifest_sha256 != tp.TRAIN_SPLITS_SHA256:
        raise SystemExit("v2_tiny_rgb_null_control: train_splits_v1.json SHA != DEC-010 pin")
    if prov.ckpt_sha256_by_name.get("tiny_rgb") != ckpt_sha:
        raise RuntimeError("checkpoint SHA changed between single-read load and provenance check")
    tree = tp.verify_ood_seg_tree() if verify_tree else {"ood_seg_tree_sha256": "SKIPPED(self-test)", "ood_seg_n_files": -1}

    captured_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    sd = torch.load(io.BytesIO(ckpt_bytes), map_location="cpu", weights_only=False)
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = TinyRGBDetector().to(device)
    model.load_state_dict(sd["state_dict"])
    model.eval()
    npar = n_params(model)

    job_id = os.environ.get("ROADOBS_JOB_ID", "manual")
    tag = f"{task_id}-{head[:7]}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    reserved = set(prov.as_config()) | CONTRACT_KEYS
    extra = {
        **asdict(cfg), **tree,
        "worker_git_sha": head, "worker_git_clean": clean,
        "script_sha256": SCRIPT_SHA256_AT_IMPORT,
        "captured_utc": captured_utc,
        "ckpt_path": str(ckpt_path.relative_to(WS)) if ckpt_path.is_relative_to(WS) else str(ckpt_path),
        "ckpt_sha256_verified": ckpt_sha,
        "ckpt_step": sd.get("step"),
        "ckpt_worker_git_sha": sd.get("worker_git_sha"),
        "ckpt_val_set_sha256": sd.get("val_set_sha256"),
        "n_params": npar,
        "result_label": "in-generator",
        "generator_overlap": True,
        "amd": "AMD-V2-S2-TINY-01",
        "role": "train_val",
        "val_epoch": VAL_EPOCH,
        "hit_frac": HIT_FRAC,
        "thresh_instsize": THRESH_INSTSIZE,
        "thresh_segsize": THRESH_SEGSIZE,
        "shortcut_abs_max": SHORTCUT_ABS_MAX,
        "shortcut_rel_max": SHORTCUT_REL_MAX,
        "device": str(device),
        "forge_session": "live for the whole null-control process (DEC-009, stats_pid=os.getpid(), 5 s sampling)",
    }
    user_cfg = {(f"cfg_{k}" if k in reserved else k): v for k, v in extra.items()}
    tags = ("group:V2-06-tiny-detector", "in-generator", "null-control:N1-N2", "forge:live",
            "amd:AMD-V2-S2-TINY-01", "tier:EXPLORE")

    with ForgeRun(
        stage="debug", task_id=task_id, agent=agent, split=SPLIT, prereg_id="PREREG_V2",
        provenance=prov, seed=cfg.n1_seed, config=user_cfg, tags=tags, mode=mode,  # type: ignore[arg-type]
        run_dir=run_dir, stats_pid=os.getpid(), stats_sampling_interval=5.0,
    ) as frun:
        import wandb

        # 1. COCO reference pass -> t_op + reference hit rate + val_set_sha256 parity check
        p_coco = run_pass(model, "coco", cfg.val_seed, cfg, device, t_op=None)
        t_op = p_coco["t_op"]
        ckpt_vsha = sd.get("val_set_sha256")
        val_sha_matches = (ckpt_vsha is None) or (p_coco["set_sha256"] == ckpt_vsha)
        if cfg.n_val == 296 and cfg.val_seed == 20261226 and ckpt_vsha is not None and not val_sha_matches:
            raise RuntimeError(f"coco set sha {p_coco['set_sha256'][:12]} != ckpt val_set_sha256 {ckpt_vsha[:12]}")
        print(f"[null-ctrl] coco ({p_coco['wall_s']:.1f}s): AP={p_coco['pixel_metrics']['AP']:.4f} "
              f"t_op={t_op:.4f} hit={p_coco['metrics']['coco_hit_rate']:.4f} "
              f"fp_out={p_coco['metrics']['coco_fp_outside_per_frame']:.3f}", flush=True)

        # 2. Clean pass (zero pastes)
        p_clean = run_pass(model, "clean", cfg.val_seed, cfg, device, t_op=t_op)
        print(f"[null-ctrl] clean ({p_clean['wall_s']:.1f}s): fp10/f={p_clean['metrics']['clean_fp_outside_per_frame']:.4f} "
              f"fp50/f={p_clean['metrics']['clean_fp50_outside_per_frame']:.4f} "
              f"frac_fp={p_clean['metrics']['clean_frac_frames_with_fp']:.4f}", flush=True)

        # 3. N1 pass (DECISIVE: same-frame road patches)
        p_n1 = run_pass(model, "n1", cfg.n1_seed, cfg, device, t_op=t_op)
        print(f"[null-ctrl] N1 ({p_n1['wall_s']:.1f}s): hit={p_n1['metrics']['n1_hit_rate']:.4f} "
              f"(n={int(p_n1['metrics']['n1_n_patches'])}) "
              f"fp_out={p_n1['metrics']['n1_fp_outside_per_frame']:.4f}", flush=True)

        # 4. N2 pass (DESCRIPTIVE: other-frame Cityscapes non-road patches)
        p_n2 = run_pass(model, "n2", cfg.n2_seed, cfg, device, t_op=t_op)
        print(f"[null-ctrl] N2 ({p_n2['wall_s']:.1f}s): hit={p_n2['metrics']['n2_hit_rate']:.4f} "
              f"(n={int(p_n2['metrics']['n2_n_patches'])}) "
              f"fp_out={p_n2['metrics']['n2_fp_outside_per_frame']:.4f}", flush=True)

        # 5. optional N3 pass (codec-fingerprint probe, paired with N1: same seed and geometry)
        p_n3: dict[str, Any] | None = None
        verdict_n3: dict[str, Any] | None = None
        if cfg.with_n3:
            p_n3 = run_pass(model, "n3", cfg.n1_seed, cfg, device, t_op=t_op)
            verdict_n3 = shortcut_verdict(p_n3["metrics"]["n3_hit_rate"], p_coco["metrics"]["coco_hit_rate"])
            verdict_n3 = {"control": "n3", **verdict_n3}
            print(f"[null-ctrl] N3 ({p_n3['wall_s']:.1f}s): hit={p_n3['metrics']['n3_hit_rate']:.4f} "
                  f"(n={int(p_n3['metrics']['n3_n_patches'])}) "
                  f"fp_out={p_n3['metrics']['n3_fp_outside_per_frame']:.4f} verdict={verdict_n3['verdict']}",
                  flush=True)
        passes = [("coco", p_coco), ("clean", p_clean), ("n1", p_n1), ("n2", p_n2)]
        if p_n3 is not None:
            passes.append(("n3", p_n3))

        verdict = shortcut_verdict(p_n1["metrics"]["n1_hit_rate"], p_coco["metrics"]["coco_hit_rate"])
        gate_ra60_pass = (not verdict["is_shortcut"]) and (verdict_n3 is None or not verdict_n3["is_shortcut"])
        print(f"[null-ctrl] VERDICT: {verdict['verdict']} "
              f"(N1={verdict['n1_hit_rate']*100:.2f}%, COCO={verdict['coco_hit_rate']*100:.2f}%, "
              f"ratio={verdict['n1_over_coco']:.4f}) gate_ra60={'PASS' if gate_ra60_pass else 'FAIL'}", flush=True)

        # Assemble scalar summary
        summary: dict[str, float] = {
            "t_op": float(t_op),
            "coco_AP": float(p_coco["pixel_metrics"]["AP"]),
            "coco_FPR95": float(p_coco["pixel_metrics"]["FPR95"]),
            "coco_pix_f1": float(p_coco["pixel_metrics"]["pix_f1"]),
            "n1_over_coco": float(verdict["n1_over_coco"]) if math.isfinite(verdict["n1_over_coco"]) else float("nan"),
            "is_shortcut": 1.0 if verdict["is_shortcut"] else 0.0,
            "shortcut_abs_fail": 1.0 if verdict["shortcut_abs_fail"] else 0.0,
            "shortcut_rel_fail": 1.0 if verdict["shortcut_rel_fail"] else 0.0,
            "val_set_sha_matches_ckpt": 1.0 if val_sha_matches else 0.0,
            "generator_overlap": 1.0,
            "wall_s_total": float(sum(p["wall_s"] for _, p in passes)),
            "with_n3": 1.0 if p_n3 is not None else 0.0,
            "gate_ra60_pass": 1.0 if gate_ra60_pass else 0.0,
        }
        if verdict_n3 is not None:
            r3 = verdict_n3["n1_over_coco"]   # shortcut_verdict's generic ratio key (here: N3 / COCO)
            summary["n3_over_coco"] = float(r3) if math.isfinite(r3) else float("nan")
            summary["n3_is_shortcut"] = 1.0 if verdict_n3["is_shortcut"] else 0.0
        for _, p in passes:
            for k, v in p["metrics"].items():
                summary[k] = float(v)
        nan_keys = [k for k, v in summary.items() if not math.isfinite(v)]

        # Log visual panels for all passes
        try:
            media = {}
            for name, p in passes:
                media[f"panels/{name}"] = [
                    wandb.Image(img, caption=f"{name}:{iid} | RGB | GT(red)+pred(cyan) | sigmoid")
                    for iid, img in p["panels"]
                ]
            frun.run.log(media)
        except Exception as exc:  # noqa: BLE001
            print(f"[null-ctrl] panel logging skipped: {exc}", flush=True)

        # Merge 4 passes into 1 side-by-side row per frame (len == n_val == n_manifest for ForgeRun contract)
        per_image_merged = [
            {
                "i": i,
                "image_id": r_c["image_id"],
                "coco_n_patches": r_c["n_patches"],
                "coco_n_hit": r_c["n_hit"],
                "coco_fp_out10": r_c["n_fp_10"],
                "clean_fp10": r_cl["n_fp_10"],
                "clean_fp50": r_cl["n_fp_50"],
                "clean_road_p99": r_cl["road_p99"],
                "n1_n_patches": r_n1["n_patches"],
                "n1_n_hit": r_n1["n_hit"],
                "n1_fp_out10": r_n1["n_fp_10"],
                "n2_n_patches": r_n2["n_patches"],
                "n2_n_hit": r_n2["n_hit"],
                "n2_fp_out10": r_n2["n_fp_10"],
            }
            for i, (r_c, r_cl, r_n1, r_n2) in enumerate(
                zip(p_coco["per_image"], p_clean["per_image"], p_n1["per_image"], p_n2["per_image"], strict=True)
            )
        ]
        if p_n3 is not None:
            for row, r_n3 in zip(per_image_merged, p_n3["per_image"], strict=True):
                if r_n3["image_id"] != row["image_id"]:
                    raise RuntimeError(f"n3/coco frame order mismatch at i={row['i']}")
                row.update({"n3_n_patches": r_n3["n_patches"], "n3_n_hit": r_n3["n_hit"],
                            "n3_fp_out10": r_n3["n_fp_10"]})

        result = {
            "schema": "roadobs.tiny_rgb_null_control/v1",
            "task_id": task_id,
            "job_id": job_id,
            "tag": tag,
            "amd": "AMD-V2-S2-TINY-01",
            "result_label": "in-generator",
            "generator_overlap": True,
            "captured_utc": captured_utc,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "worker_git_sha": head,
            "worker_git_clean": clean,
            "script_sha256": SCRIPT_SHA256_AT_IMPORT,
            "ckpt_path": extra["ckpt_path"],
            "ckpt_sha256": ckpt_sha,
            "val_set_sha_matches_ckpt": val_sha_matches,
            "cfg": asdict(cfg),
            "ood_seg_tree": tree,
            "set_digests": {name: p["set_sha256"] for name, p in passes},
            "verdict": verdict,
            "verdict_n3": verdict_n3,
            "gate_ra60": "PASS" if gate_ra60_pass else "FAIL",
            "n3_codec": {"scale": list(N3_SCALE), "jpeg_q": list(N3_JPEG_Q), "paired_with": "n1"}
            if p_n3 is not None else None,
            "summary": summary,
            "nan_keys": nan_keys,
            "per_image": per_image_merged,
            "forge_run_id": frun.run_id,
            "forge_mode": mode,
            "forge_marked_negative": False,
        }
        result_dir.mkdir(parents=True, exist_ok=True)
        out_json = result_dir / f"{tag}.json"
        out_json.write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
        result["out_json"] = str(out_json)
        result["out_json_sha256"] = sha256_file(out_json)

        try:
            frun.run.config.update({f"{name}_set_sha256": p["set_sha256"] for name, p in passes},
                                   allow_val_change=True)
            frun.run.summary.update({
                "verdict": verdict["verdict"],
                "verdict_n3": verdict_n3["verdict"] if verdict_n3 is not None else "not_run",
                "gate_ra60": "PASS" if gate_ra60_pass else "FAIL",
                "out_json_sha256": result["out_json_sha256"],
                "ckpt_sha256": ckpt_sha,
            })
        except Exception as exc:  # noqa: BLE001
            print(f"[null-ctrl] config/summary string update skipped: {exc}", flush=True)

        # AMD-V2-S2-TINY-01 §(c): mark failing checkpoint as negative + shortcut on Forge
        if not gate_ra60_pass:
            reasons = []
            if verdict["is_shortcut"]:
                reasons.append(f"AMD-V2-S2-TINY-01 §(c) SHORTCUT FAIL: N1 hit_rate={verdict['n1_hit_rate']*100:.2f}% "
                               f"(limit <=10%), N1/COCO={verdict['n1_over_coco']:.3f} (limit <=0.25x, "
                               f"COCO={verdict['coco_hit_rate']*100:.2f}%)")
            if verdict_n3 is not None and verdict_n3["is_shortcut"]:
                reasons.append(f"N3 codec-fingerprint FAIL: N3 hit_rate={verdict_n3['n1_hit_rate']*100:.2f}% "
                               f"(limit <=10%), N3/COCO={verdict_n3['n1_over_coco']:.3f} (limit <=0.25x)")
            frun.mark_negative("; ".join(reasons) + "; checkpoint blocked from RA-60/LaF", oom=False)
            frun.run.tags = tuple(dict.fromkeys([*(frun.run.tags or ()), "shortcut"]))
            result["forge_marked_negative"] = True
            out_json.write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
            result["out_json_sha256"] = sha256_file(out_json)

        frun.log_artifact_file(out_json, name=f"{task_id}-json", artifact_type="evaluation")
        frun.finalize(
            n_evaluated=p_n1["n_evaluated"],
            n_manifest=cfg.n_val,
            metrics=summary,
            per_image=per_image_merged,
            allow_nan_keys=nan_keys,
            log_rich_charts=False,
        )
        print(f"[null-ctrl] done: verdict={verdict['verdict']} json={out_json} Forge={frun.run_id} {frun.url}", flush=True)
    return result


# --------------------------------------------------------------------------------------
# Self-test (CPU, real train_val frames + synthetic verdict & end-to-end disabled Forge)
# --------------------------------------------------------------------------------------
def self_test() -> int:
    import torch
    from PIL import Image
    from scipy import ndimage
    from roadobs import train_paste as tp
    from roadobs.tiny_rgb import TinyRGBDetector

    c: dict[str, bool] = {}
    sp = tp.load_train_splits()
    val_cities = set(sp["cityscapes"]["train_val"]["cities"])

    # 1. N1 & N2 samplers: determinism, source validity, disjointness, halo invariant
    s_n1 = NullPasteSampler("n1", seed=20261227, splits=sp)
    s_n2 = NullPasteSampler("n2", seed=20261228, splits=sp)
    s_cl = NullPasteSampler("clean", seed=20261226, splits=sp)

    a1 = s_n1.sample(VAL_EPOCH, 0)
    b1 = s_n1.sample(VAL_EPOCH, 0)
    c["n1_deterministic"] = all(np.array_equal(x, y) for x, y in zip(a1[:3], b1[:3])) and a1[3] == b1[3]

    # Check clean has zero pastes and unchanged pixels
    cl_rgb, cl_tgt, cl_ev, cl_m = s_cl.sample(VAL_EPOCH, 0)
    orig0 = np.array(Image.open(WS / s_cl.frames[0]["image"]).convert("RGB"))
    lab0 = np.array(Image.open(WS / s_cl.frames[0]["label"]))
    c["clean_unchanged_and_zero_pastes"] = (
        np.array_equal(cl_rgb, orig0) and not (cl_tgt == 1).any()
        and np.array_equal(cl_ev == 0, lab0 == tp.ROAD_ID) and cl_m["n_requested"] == 0
    )

    # Check N1 patches come strictly from road of the SAME frame and don't overlap destination; halo <= 1% out
    n1_src_ok = True
    n1_placed = 0
    n_h = n_out = 0
    for idx in range(8):
        rgb, tgt, ev, meta = s_n1.sample(VAL_EPOCH, idx)
        it = s_n1.frames[idx]
        base = np.array(Image.open(WS / it["image"]).convert("RGB")).astype(np.int16)
        lab = np.array(Image.open(WS / it["label"]))
        road = lab == tp.ROAD_ID
        placed = [p for p in meta["pastes"] if not p.get("dropped")]
        n1_placed += len(placed)
        for p in placed:
            n1_src_ok &= p["src_image_id"] == it["image_id"]
            n1_src_ok &= p["src_yx"] != p["yx"]
        if (tgt == 1).any():
            n1_src_ok &= bool(road[tgt == 1].all())
            hal = tgt == tp.IGNORE
            _, (iy, ix) = ndimage.distance_transform_edt(tgt != 1, return_indices=True)
            edge = rgb[iy, ix].astype(np.int16)
            lo_c, hi_c = np.minimum(base, edge) - 6, np.maximum(base, edge) + 6
            r = rgb.astype(np.int16)
            n_h += int(hal.sum())
            n_out += int((((r < lo_c) | (r > hi_c)).any(axis=2) & hal).sum())
    c["n1_same_frame_road_and_halo_le_1pct"] = n1_placed > 0 and n1_src_ok and (n_out / max(n_h, 1) <= 0.01)

    # Check N2 patches come strictly from a DIFFERENT train_val frame
    n2_src_ok = True
    n2_placed = 0
    for idx in range(6):
        rgb, tgt, ev, meta = s_n2.sample(VAL_EPOCH, idx)
        it = s_n2.frames[idx]
        placed = [p for p in meta["pastes"] if not p.get("dropped")]
        n2_placed += len(placed)
        for p in placed:
            n2_src_ok &= p["src_image_id"] != it["image_id"]
            n2_src_ok &= p["src_image_id"].split("_")[0] in val_cities
    c["n2_other_train_val_frame"] = n2_placed > 0 and n2_src_ok

    # 1b. N3 (codec probe): paired with N1 -> identical labels/targets/positions; pixels differ only in pastes
    s_n3 = NullPasteSampler("n3", seed=20261227, splits=sp)
    n3_pair_ok, n3_changed, n3_placed = True, 0, 0
    for idx in range(4):
        r1, t1, e1, m1 = s_n1.sample(VAL_EPOCH, idx)
        r3, t3, e3, m3 = s_n3.sample(VAL_EPOCH, idx)
        p1 = [p for p in m1["pastes"] if not p.get("dropped")]
        p3 = [p for p in m3["pastes"] if not p.get("dropped")]
        n3_placed += len(p3)
        n3_pair_ok &= np.array_equal(t1, t3) and np.array_equal(e1, e3) and len(p1) == len(p3)
        n3_pair_ok &= all(a["yx"] == b["yx"] and a["src_yx"] == b["src_yx"] and a["src_image_id"] == b["src_image_id"]
                          and N3_JPEG_Q[0] <= b["n3_jpeg_q"] <= N3_JPEG_Q[1]
                          and N3_SCALE[0] <= b["n3_scale"] <= N3_SCALE[1] for a, b in zip(p1, p3))
        touched = (t1 == 1) | (t1 == tp.IGNORE)
        diff = (r1 != r3).any(axis=2)
        n3_pair_ok &= not bool((diff & ~touched).any())   # nothing outside paste + halo changes
        n3_changed += int((diff & (t1 == 1)).sum())
    c["n3_paired_with_n1_only_patch_pixels_differ"] = n3_placed > 0 and n3_pair_ok and n3_changed > 0
    pt = np.random.default_rng(0).integers(0, 256, (37, 53, 3), dtype=np.uint8)
    o1, q1 = coco_like_codec(pt, np.random.default_rng([1, 2]))
    o2, q2 = coco_like_codec(pt, np.random.default_rng([1, 2]))
    c["n3_codec_shape_dtype_deterministic"] = (o1.shape == pt.shape and o1.dtype == np.uint8
                                               and np.array_equal(o1, o2) and q1 == q2 and not np.array_equal(o1, pt))

    # 2. Shortcut decision boundaries (AMD-V2-S2-TINY-01 §(c))
    c["verdict_pass"] = not shortcut_verdict(0.05, 0.90)["is_shortcut"]
    c["verdict_abs_fail"] = shortcut_verdict(0.101, 0.95)["is_shortcut"] and shortcut_verdict(0.101, 0.95)["shortcut_abs_fail"]
    c["verdict_rel_fail"] = shortcut_verdict(0.08, 0.30)["is_shortcut"] and shortcut_verdict(0.08, 0.30)["shortcut_rel_fail"]
    c["verdict_boundary_pass"] = not shortcut_verdict(0.10, 0.40)["is_shortcut"]
    c["verdict_zero_coco_fails"] = shortcut_verdict(0.0, 0.0)["is_shortcut"]

    # 3. Frame evaluator: patch hit >= 50%, outside FP strictly ignores paste + halo
    ev_lab = np.full((64, 64), 255, np.uint8)
    ev_lab[10:60, 10:60] = 0       # road
    ev_lab[15:25, 15:25] = 1       # 100 px patch
    ev_lab[14:26, 14:26] = np.where(ev_lab[14:26, 14:26] == 1, 1, 255)  # 1-px halo = 255
    lg = np.full((64, 64), -5.0, np.float32)
    lg[15:25, 15:20] = 2.0         # exactly 50/100 px -> HIT
    lg[14, 14:26] = 2.0            # halo high score -> must NOT count as outside FP
    lg[40:44, 40:44] = 2.0         # 16 px outside FP (>= 10, < 50)
    lg[50:52, 50:52] = 2.0         # 4 px speckle (< 10)
    ef = eval_frame_at_thresh(lg, ev_lab, 0.0)
    c["eval_hit_and_outside_fp"] = (
        len(ef["patches"]) == 1 and ef["patches"][0][1] is True
        and ef["n_fp_10"] == 1 and ef["n_fp_50"] == 0
    )

    # 4. Full disabled-mode end-to-end run with synthetic dummy checkpoint (2 frames, CPU)
    with tempfile.TemporaryDirectory(dir="/var/tmp") as td:
        tdp = Path(td)
        m = TinyRGBDetector().eval()
        ck = tdp / "dummy.pt"
        torch.save({"state_dict": m.state_dict(), "step": 1, "worker_git_sha": "0" * 40}, ck)
        cfg = NullControlCfg(n_val=2, workers=0, n_panels=1, amp_bf16=False)
        res = evaluate_null_control(
            ck, cfg, mode="disabled", task_id="selftest-null-ctrl", agent="gemini",
            allow_dirty=True, run_dir=tdp / "wandb", result_dir=tdp / "res",
            device_name="cpu", verify_tree=False,
        )
        c["e2e_disabled_ok"] = (
            Path(res["out_json"]).is_file()
            and res["ckpt_sha256"] == sha256_file(ck)
            and set(res["set_digests"]) == {"coco", "clean", "n1", "n2"}
            and len(res["per_image"]) == cfg.n_val
            and res["verdict"]["verdict"] in ("PASS", "SHORTCUT_FAIL")
            and (res["forge_marked_negative"] == res["verdict"]["is_shortcut"])
            and res["verdict_n3"] is None and res["gate_ra60"] == ("FAIL" if res["verdict"]["is_shortcut"] else "PASS")
        )
        cfg3 = NullControlCfg(n_val=2, workers=0, n_panels=1, amp_bf16=False, with_n3=True)
        res3 = evaluate_null_control(
            ck, cfg3, mode="disabled", task_id="selftest-null-ctrl-n3", agent="claude",
            allow_dirty=True, run_dir=tdp / "wandb3", result_dir=tdp / "res3",
            device_name="cpu", verify_tree=False,
        )
        exp_gate = not (res3["verdict"]["is_shortcut"] or res3["verdict_n3"]["is_shortcut"])
        c["e2e_disabled_with_n3_ok"] = (
            set(res3["set_digests"]) == {"coco", "clean", "n1", "n2", "n3"}
            and res3["set_digests"]["n3"] != res3["set_digests"]["n1"]
            and res3["verdict_n3"]["control"] == "n3"
            and all("n3_n_hit" in r for r in res3["per_image"]) and len(res3["per_image"]) == 2
            and res3["gate_ra60"] == ("PASS" if exp_gate else "FAIL")
            and res3["forge_marked_negative"] == (not exp_gate)
            and "n3_hit_rate" in res3["summary"] and res3["summary"]["with_n3"] == 1.0
        )
        # 5. Dirty-tree refusal without --allow-dirty
        orig_git = globals()["git_head_clean"]
        globals()["git_head_clean"] = lambda: ("0" * 40, False)
        try:
            evaluate_null_control(ck, cfg, mode="disabled", task_id="selftest-dirty", agent="gemini",
                                  allow_dirty=False, device_name="cpu", verify_tree=False)
            c["dirty_tree_refused"] = False
        except SystemExit:
            c["dirty_tree_refused"] = True
        finally:
            globals()["git_head_clean"] = orig_git

    good = all(c.values())
    print(json.dumps({
        "v2_tiny_rgb_null_control_self_test": "PASS" if good else "FAIL",
        "n_checks": len(c), "n_pass": sum(c.values()),
        "n1_placed": n1_placed, "n1_halo_out_frac": round(n_out / max(n_h, 1), 5),
        "n2_placed": n2_placed, **c,
    }, indent=2))
    return 0 if good else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--ckpt", type=Path, required=True)
    ev.add_argument("--task-id", default="V2-06-tiny-detector-pilot1-null-control")
    ev.add_argument("--agent", default="gemini")
    ev.add_argument("--mode", choices=("online", "offline", "disabled"), default="online")
    ev.add_argument("--n-val", type=int, default=296)
    ev.add_argument("--workers", type=int, default=4)
    ev.add_argument("--allow-dirty", action="store_true")
    ev.add_argument("--with-n3", action="store_true", help="add the N3 codec-fingerprint pass (paired with N1)")
    sub.add_parser("self-test")
    args = ap.parse_args(argv)
    if args.cmd == "self-test":
        return self_test()
    cfg = NullControlCfg(n_val=args.n_val, workers=args.workers, with_n3=args.with_n3)
    evaluate_null_control(args.ckpt, cfg, mode=args.mode, task_id=args.task_id, agent=args.agent,
                          allow_dirty=args.allow_dirty)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
