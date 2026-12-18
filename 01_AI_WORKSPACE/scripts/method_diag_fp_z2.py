#!/usr/bin/env python3
"""METHOD / AMD-METHOD-DIAG-01: pre-declared diagnostic of the FP source at ``z = 2`` on DEV-real (informative).

Step 2a (``a8ae6e7``): the per-frame statistics core, the CPU ``analyze`` of the per-frame integer counts and the
``self-test`` (synthetic frames at a reduced geometry + code mutations).
Step 2b (this commit, before any job, 0 DEV-real frames, 0 GPU): the GPU ``shard`` / ``worker`` subcommands. Per frame
(``diag_frame``): the pinned path ``method_v01c_arms.process_frame`` (the DEV-real driver ``e71d17c4…``, imported
unchanged; every producer file must have the sha recorded in the pinned DEV-real arm shard) on an empty grid, then
``make_record(g_a, lbl, [t_eq(a)])`` per arm (``t_eq`` / ``t_index`` = ``operating_points`` of the pinned H-v1 output);
``g2_d1_oracle_resolution._score_frame`` (``z = 1`` / ``z = 2``, roi-exact, thresholds ``[t*]``) for ``s_1`` / ``s_X``.
Parity gates, all-or-nothing, before any statistic of the frame (a failure => exit 2 + Forge ``negative``):
P-a = the frame keys of the pinned arm record (selection, groups, forward counts, coarse windows, fold) + every arm
record with ``seg = [seg[t_index(a)]]``; P-1 / P-X = every key of the pinned D1 ``z1-roi`` / ``z2-roi`` record with
``seg = [seg[65]]`` (timing keys excluded, NaN == NaN). Only ``frame_counts`` (integers) + the wall time reach disk;
the Forge summary is blind (integrity, cost, latency). ``analyze`` refuses to run until the pin-only commit.
Step 4 (PIN-METHOD-DIAG-01, after the 4 jobs, 0 statistics computed): ``DIAG_SHA256`` = the 4 DEV-real count shards
(file = worker JSON = Forge ``shard_sha256``; header job = ``queue/done`` = Forge); ``load_pinned`` refuses any other
input; ``analyze`` = ``analyze_frames`` (2a, unchanged) on the pinned counts only, clean tree, Forge online / offline.

Per frame, ROI negatives = ``lbl == 0``; ``t`` = calibrated threshold of the ``final`` fold (``affine_z(z = 1)`` of
``t*``, 0.93449); ``g_X = e_2 * s_X + b_2`` (float64); the baseline map is ``s_1 > t*``:

* classes of arm ``a``: ``m_a(p)`` = min over the 4 zoomed children of ``p`` of the number of fine windows of ``a``
  covering the child (``multiplicity``); ``coarse`` (0), ``m1``, ``m2``, ``m34`` ([3, 4]), ``m5p`` (>= 5).
  Invariant per frame: ``m_a >= 1 <=> fine_a`` (the fused map's fine mask).
* edge distance on ``m_a = 1`` (``edge_distance``): Chebyshev distance, in native px (= zoomed / 2), from a child
  covered by exactly one window to the nearest side of that window that is not on the zoomed frame border (border
  sides = inf); native value = min over the children with coverage 1. Bins ``[0, 16)``, ``[16, 64)``, ``>= 64``.
* S1 / S4 / S6 on the official components (float16 cast, ``default_instancer``, segsize 50 / instsize 10): weight
  ``w_c = #{theta in THRESH_SIOU : prec_pred_c < theta}`` from the gated record's ``seg`` entry (``prec_pred`` in the
  instancer's label order, ``size_pred`` checked); identity ``sum_c w_c = sum_theta fp_theta`` checked per frame.
* S2 / S3 / S5: pixel counts in float64 (``M > t``).

Only integer counts per frame x map x class leave ``frame_counts``; ``analyze`` sums them, takes the ratios / shares,
the paired sequence block bootstrap (2000, seed 0, the draws of ``smiyc_wrapper.paired_block_bootstrap``) and the
pre-declared reading labels (amendment + addendum AMD-METHOD-DIAG-01a: S6 fragmentation, interpretation notes).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

import numpy as np  # noqa: E402

import method_v01c_arms as V01C  # noqa: E402
from roadobs.method import fusion as FU  # noqa: E402
from roadobs.method import grid_v01c as GV  # noqa: E402
from roadobs.method import windows as W  # noqa: E402

STEP: Final[str] = "DIAG-01"
ARMS: Final[tuple[str, ...]] = ("uniform_K41", "sahi", "uniform_K18", "const_K41", "band", "unc_K41", "voi_K41",
                                "const_K18", "unc_K18", "voi_K18", "oracle_K41")      # = arms.ARM_ORDER (checked)
CLASSES: Final[tuple[str, ...]] = ("coarse", "m1", "m2", "m34", "m5p")
D_BINS: Final[tuple[str, ...]] = ("d0_16", "d16_64", "d64p")
D_EDGES: Final[tuple[float, float]] = (16.0, 64.0)
N_SIOU: Final[int] = 11
N_BOOT: Final[int] = 2000
SEED: Final[int] = 0
SEGSIZE, INSTSIZE = 50, 10                                   # SMIYC obstacle track (smiyc_wrapper.SEG_CONFIGS)
# reading labels (PREREG D2b cut-offs, AMD-METHOD-DIAG-01)
STRONG_EST, STRONG_LO = 2.0, 1.0
ABSENT_LO, ABSENT_HI = 0.8, 1.25
DOMINANT_LO = 0.5
CALIB_LOW = 0.5
CI_LEVEL: Final[float] = 0.95
CI_Q: Final[tuple[float, float]] = ((1.0 - CI_LEVEL) / 2, 1 - (1.0 - CI_LEVEL) / 2)   # = paired_block_bootstrap
L_COARSE_ARMS: Final[tuple[str, ...]] = ("oracle_K41", "voi_K41")
L_MULT_ARMS: Final[tuple[str, ...]] = ("uniform_K18", "uniform_K41")
L_FRAG_ARMS: Final[tuple[str, ...]] = ("oracle_K41", "voi_K41")       # addendum DIAG-01a (audit #44 obs. 3)


# --------------------------------------------------------------------------------------------------- geometry
def multiplicity(rects: Sequence[Sequence[int]], h: int = W.H_IMG, w: int = W.W_IMG) -> np.ndarray:
    """``(h, w)`` int32: min over the 4 zoomed children (z = 2) of the number of selected windows covering the child."""
    if not rects:
        return np.zeros((h, w), dtype=np.int32)
    cov = W.zoomed_coverage([tuple(int(v) for v in r) for r in rects], 2.0, h, w)
    return cov.reshape(h, 2, w, 2).min(axis=(1, 3)).astype(np.int32)


def class_map(m: np.ndarray) -> np.ndarray:
    """uint8 class index into ``CLASSES``: 0 coarse, 1 m = 1, 2 m = 2, 3 m in [3, 4], 4 m >= 5."""
    m = np.asarray(m)
    c = np.full(m.shape, 4, dtype=np.uint8)
    c[m <= 4] = 3
    c[m == 2] = 2
    c[m == 1] = 1
    c[m <= 0] = 0
    return c


def edge_distance(rects: Sequence[Sequence[int]], h: int = W.H_IMG, w: int = W.W_IMG) -> np.ndarray:
    """``(h, w)`` float64 native edge distance on pixels with ``m = 1`` (NaN elsewhere); see the module docstring."""
    hz, wz = 2 * h, 2 * w
    rr = [tuple(int(v) for v in r) for r in rects]
    cov = W.zoomed_coverage(rr, 2.0, h, w) if rr else np.zeros((hz, wz), np.int32)
    dz = np.full((hz, wz), np.inf)
    for y0, y1, x0, x1 in rr:
        ys = np.arange(y0, y1)[:, None].astype(np.float64)
        xs = np.arange(x0, x1)[None, :].astype(np.float64)
        d = np.full((y1 - y0, x1 - x0), np.inf)
        if y0 > 0:
            d = np.minimum(d, ys - y0)
        if y1 < hz:
            d = np.minimum(d, (y1 - 1) - ys)
        if x0 > 0:
            d = np.minimum(d, xs - x0)
        if x1 < wz:
            d = np.minimum(d, (x1 - 1) - xs)
        one = cov[y0:y1, x0:x1] == 1                       # exactly one window here => it is this one
        sub = dz[y0:y1, x0:x1]
        sub[one] = d[one]
    dz[cov != 1] = np.inf
    dn = dz.reshape(h, 2, w, 2).min(axis=(1, 3)) / 2.0
    m = multiplicity(rr, h, w)
    return np.where(m == 1, dn, np.nan)


def d_bin(d: np.ndarray) -> np.ndarray:
    """int8 bin index into ``D_BINS`` (-1 where ``d`` is NaN)."""
    b = np.full(d.shape, -1, dtype=np.int8)
    ok = ~np.isnan(d)
    b[ok & (d < D_EDGES[0])] = 0
    b[ok & (d >= D_EDGES[0]) & (d < D_EDGES[1])] = 1
    b[ok & (d >= D_EDGES[1])] = 2
    return b


# --------------------------------------------------------------------------------------------------- components
def eval_roi(lbl: np.ndarray) -> np.ndarray:
    """The instancer's ROI: ``label < 255`` after GT components below ``INSTSIZE`` px are set to void."""
    from scipy.ndimage import label as cc

    inst, n = cc((lbl == 1).astype(np.float64), np.ones((3, 3), dtype=np.uint8))
    lab = lbl.copy()
    if n:
        sizes = np.bincount(inst.ravel(), minlength=n + 1)
        small = np.flatnonzero(sizes < INSTSIZE)
        small = small[small > 0]
        if small.size:
            lab[np.isin(inst, small)] = 255
    return lab < 255


def components(score: np.ndarray, lbl: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Official predicted components of ``score`` at ``t`` (float16 cast as ``make_record``):
    ``(pred, ids, roi)``: full-frame component ids (0 outside the instancer ROI), sorted ids, instancer ROI."""
    import smiyc_wrapper as sw

    off = sw.load_official()
    with np.errstate(over="ignore"):
        a16 = np.asarray(score).astype(np.float16)
    gt_f, pred_f, _ = off.default_instancer(a16, lbl.astype(np.uint8), float(t), SEGSIZE, INSTSIZE)
    roi = eval_roi(lbl.astype(np.uint8))
    if pred_f.shape[0] != int(roi.sum()):
        raise RuntimeError("instancer ROI != eval_roi")
    pred = np.zeros(lbl.shape, dtype=np.int64)
    pred[roi] = pred_f
    ids = np.unique(pred_f[pred_f > 0])
    return pred, ids, roi


def comp_weights(pred: np.ndarray, ids: np.ndarray, seg: Mapping[str, Any]) -> np.ndarray:
    """``w_c`` per component (order of ``ids``) from the gated ``seg`` entry; ``size_pred`` and Σ w = Σ fp checked."""
    import smiyc_wrapper as sw

    size = np.bincount(pred.ravel(), minlength=int(ids.max()) + 1 if ids.size else 1)[ids] if ids.size else ids
    if [int(v) for v in size] != [int(v) for v in seg["size_pred"]]:
        raise RuntimeError("component sizes != the record's size_pred")
    prec = np.asarray(seg["prec_pred"], dtype=np.float64)
    w = (prec[:, None] < np.asarray(sw.THRESH_SIOU, dtype=np.float64)[None, :]).sum(axis=1).astype(np.int64)
    if int(w.sum()) != int(sum(seg["fp"])):
        raise RuntimeError(f"sum w_c {int(w.sum())} != sum fp {int(sum(seg['fp']))}")
    return w


def comp_class(pred: np.ndarray, ids: np.ndarray, roi: np.ndarray, cls: np.ndarray) -> np.ndarray:
    """Majority class (over the component's ROI pixels) per component; ties -> the smaller class index."""
    if not ids.size:
        return np.zeros(0, dtype=np.int64)
    sel = roi & (pred > 0)
    k = np.searchsorted(ids, pred[sel])
    hist = np.bincount(k * len(CLASSES) + cls[sel].astype(np.int64),
                       minlength=len(ids) * len(CLASSES)).reshape(len(ids), len(CLASSES))
    return hist.argmax(axis=1)                              # argmax returns the first maximum = smaller class


# --------------------------------------------------------------------------------------------------- per frame
def frame_counts(*, lbl: np.ndarray, g: Mapping[str, np.ndarray], fine: Mapping[str, np.ndarray],
                 rects: Mapping[str, Sequence[Sequence[int]]], seg: Mapping[str, Mapping[str, Any]],
                 t_eq: Mapping[str, float], g_c: np.ndarray, s_1: np.ndarray, s_X: np.ndarray,
                 base_seg: Mapping[str, Any], t: float, t_star: float, e_2: float, b_2: float,
                 h: int = W.H_IMG, w: int = W.W_IMG) -> dict[str, Any]:
    """Integer counts of one frame for S1-S6 (all arms of ``g``). ``seg[a]`` = the gated record entry of arm ``a`` at
    ``t_eq[a]``; ``base_seg`` = the gated ``s_1`` entry at ``t*``."""
    lbl = np.asarray(lbl)
    neg = lbl == 0
    gX = float(e_2) * np.asarray(s_X).astype(np.float64) + float(b_2)
    fp_X = neg & (gX > t)
    fp_1 = neg & (np.asarray(s_1).astype(np.float64) > t_star)
    fp_c = neg & (np.asarray(g_c, dtype=np.float64) > t)
    out: dict[str, Any] = {"S5": {"n_neg": int(neg.sum()), "fp_gc": int(fp_c.sum()), "fp_gX": int(fp_X.sum()),
                                  "fp_s1": int(fp_1.sum())}}
    # baseline components at t* (S4 reference, S6 denominator)
    pb, ib, roi = components(s_1, lbl, t_star)
    wb = comp_weights(pb, ib, base_seg)
    base_fp_px = np.isin(pb, ib[wb > 0]) & roi
    out["base"] = {"sum_w": int(wb.sum()), "n_comp_w": int((wb > 0).sum()),
                   "fp_pix_comp": int((roi & neg & (pb > 0)).sum())}
    arms: dict[str, Any] = {}
    for a in g:
        m = multiplicity(rects[a], h, w)
        if not np.array_equal(m >= 1, np.asarray(fine[a], dtype=bool)):
            raise AssertionError(f"{a}: m >= 1 != fine mask")
        cls = class_map(m)
        ga = np.asarray(g[a], dtype=np.float64)
        fp_a = neg & (ga > t)
        s2 = {}
        for ci, cn in enumerate(CLASSES):
            k = neg & (cls == ci)
            s2[cn] = {"n": int(k.sum()), "fp_ga": int((fp_a & k).sum()), "fp_gX": int((fp_X & k).sum()),
                      "fp_s1": int((fp_1 & k).sum())}
        db = d_bin(edge_distance(rects[a], h, w))
        s3 = {}
        for bi, bn in enumerate(D_BINS):
            k = neg & (cls == 1) & (db == bi)
            s3[bn] = {"n": int(k.sum()), "fp_ga": int((fp_a & k).sum()), "fp_gX": int((fp_X & k).sum())}
        pa, ia, roi_a = components(ga, lbl, t_eq[a])
        if not np.array_equal(roi_a, roi):
            raise AssertionError("instancer ROI depends on the map")
        wa = comp_weights(pa, ia, seg[a])
        ca = comp_class(pa, ia, roi, cls)
        s1 = {cn: int(wa[ca == ci].sum()) for ci, cn in enumerate(CLASSES)}
        if sum(s1.values()) != int(wa.sum()):
            raise AssertionError("class shares do not add up")
        if ia.size:
            sel = roi & (pa > 0)
            hit = np.zeros(len(ia), dtype=bool)
            hit[np.unique(np.searchsorted(ia, pa[sel & base_fp_px]))] = True
            new_w = int(wa[~hit].sum())
        else:
            new_w = 0
        arms[a] = {"S1": s1, "S2": s2, "S3": s3, "S4": {"sum_w": int(wa.sum()), "new_w": new_w},
                   "S6": {"sum_w": int(wa.sum()), "n_comp_w": int((wa > 0).sum()),
                          "fp_pix_comp": int((roi & neg & (pa > 0)).sum())}}
    out["arms"] = arms
    return out


# --------------------------------------------------------------------------------------------------- analysis
def flatten(fr: Mapping[str, Any], prefix: str = "") -> dict[str, int]:
    out: dict[str, int] = {}
    for k, v in fr.items():
        if isinstance(v, Mapping):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = int(v)
    return out


def boot_counts(seq_ids: Sequence[str], n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """``(n_boot, n_frames)`` multiplicity of each frame per replicate; the draws of
    ``smiyc_wrapper.paired_block_bootstrap`` (blocks = sequences in first-appearance order)."""
    blocks: dict[str, list[int]] = {}
    for i, s in enumerate(seq_ids):
        blocks.setdefault(s, []).append(i)
    bl = [np.asarray(v, dtype=np.int64) for v in blocks.values()]
    rng = np.random.default_rng(seed)
    c = np.zeros((n_boot, len(seq_ids)), dtype=np.int64)
    for r in range(n_boot):
        idx = np.concatenate([bl[k] for k in rng.integers(0, len(bl), size=len(bl))])
        c[r] = np.bincount(idx, minlength=len(seq_ids))
    return c


def ratio_label(est: float, lo: float) -> str:
    if not math.isfinite(est):
        return "UNDEFINED"
    if est >= STRONG_EST and lo > STRONG_LO:
        return "PUTERNIC"
    if ABSENT_LO <= est <= ABSENT_HI:
        return "ABSENT"
    return "INTERMEDIAR"


def share_label(lo: float) -> str:
    return "DOMINANT" if math.isfinite(lo) and lo > DOMINANT_LO else "NON-DOMINANT"


class Stats:
    """Sums of the flattened per-frame counts on the full split and on every bootstrap replicate."""

    def __init__(self, frames: Sequence[Mapping[str, Any]], seq_ids: Sequence[str], n_boot: int = N_BOOT,
                 seed: int = SEED):
        flat = [flatten(f) for f in frames]
        self.keys = sorted(flat[0])
        if any(sorted(f) != self.keys for f in flat):
            raise ValueError("frames do not carry the same count keys")
        self.col = {k: i for i, k in enumerate(self.keys)}
        F = np.asarray([[f[k] for k in self.keys] for f in flat], dtype=np.float64)
        if np.abs(F).max(initial=0) >= 2 ** 40:
            raise ValueError("counts too large for exact float64 sums")
        self.full = F.sum(axis=0)
        self.boot = boot_counts(seq_ids, n_boot, seed).astype(np.float64) @ F

    def ratio(self, num: str, den: str) -> dict[str, Any]:
        n, d = self.col[num], self.col[den]
        with np.errstate(divide="ignore", invalid="ignore"):
            est = self.full[n] / self.full[d] if self.full[d] else math.nan
            rb = self.boot[:, n] / self.boot[:, d]
        v = rb[np.isfinite(rb)]
        lo, hi = (np.quantile(v, list(CI_Q)) if v.size else (math.nan, math.nan))
        return {"est": float(est), "lo": float(lo), "hi": float(hi), "n_valid": int(v.size),
                "num": float(self.full[n]), "den": float(self.full[d])}

    def ratio2(self, num_a: str, den_a: str, num_b: str, den_b: str) -> dict[str, Any]:
        """(num_a / den_a) / (num_b / den_b)."""
        c = self.col

        def f(x: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore"):
                return (x[..., c[num_a]] / x[..., c[den_a]]) / (x[..., c[num_b]] / x[..., c[den_b]])

        est = float(f(self.full))
        rb = f(self.boot)
        v = rb[np.isfinite(rb)]
        lo, hi = (np.quantile(v, list(CI_Q)) if v.size else (math.nan, math.nan))
        return {"est": est, "lo": float(lo), "hi": float(hi), "n_valid": int(v.size)}


def analyze_frames(frames: Sequence[Mapping[str, Any]], seq_ids: Sequence[str], arms: Sequence[str] = ARMS,
                   n_boot: int = N_BOOT) -> dict[str, Any]:
    """All pre-declared statistics and labels from the per-frame counts (no other input)."""
    st = Stats(frames, seq_ids, n_boot)
    nf = len(frames)
    res: dict[str, Any] = {"n_frames": nf, "n_sequences": len(dict.fromkeys(seq_ids)), "n_boot": n_boot,
                           "seed": SEED, "arms": {}}
    base_fppf = st.full[st.col["base.sum_w"]] / (N_SIOU * nf)
    res["base_fp_per_frame"] = float(base_fppf)
    for a in arms:
        p = f"arms.{a}."
        r: dict[str, Any] = {}
        tot = f"{p}S4.sum_w"
        r["S1"] = {cn: {**st.ratio(f"{p}S1.{cn}", tot),
                        "fp_per_frame": float(st.full[st.col[f"{p}S1.{cn}"]] / (N_SIOU * nf))} for cn in CLASSES}
        for cn in CLASSES:
            r["S1"][cn]["label"] = share_label(r["S1"][cn]["lo"])
        r["S2"] = {}
        for cn in CLASSES:
            q = f"{p}S2.{cn}."
            rx, r1 = st.ratio(q + "fp_ga", q + "fp_gX"), st.ratio(q + "fp_ga", q + "fp_s1")
            r["S2"][cn] = {"n": float(st.full[st.col[q + "n"]]),
                           "fpr_ga": st.ratio(q + "fp_ga", q + "n")["est"], "fpr_gX": st.ratio(q + "fp_gX", q + "n")["est"],
                           "fpr_s1": st.ratio(q + "fp_s1", q + "n")["est"],
                           "rho_X": {**rx, "label": ratio_label(rx["est"], rx["lo"])},
                           "rho_1": {**r1, "label": ratio_label(r1["est"], r1["lo"])}}
        q0, q2 = f"{p}S3.d0_16.", f"{p}S3.d64p."
        ea = st.ratio2(q0 + "fp_ga", q0 + "n", q2 + "fp_ga", q2 + "n")
        ex = st.ratio2(q0 + "fp_gX", q0 + "n", q2 + "fp_gX", q2 + "n")
        r["S3"] = {"bins": {bn: {"n": float(st.full[st.col[f"{p}S3.{bn}.n"]]),
                                 "fpr_ga": st.ratio(f"{p}S3.{bn}.fp_ga", f"{p}S3.{bn}.n")["est"],
                                 "fpr_gX": st.ratio(f"{p}S3.{bn}.fp_gX", f"{p}S3.{bn}.n")["est"]} for bn in D_BINS},
                   "edge_ratio_ga": {**ea, "label": ratio_label(ea["est"], ea["lo"])},
                   "edge_ratio_gX": {**ex, "label": ratio_label(ex["est"], ex["lo"])}}
        s4 = st.ratio(f"{p}S4.new_w", tot)
        r["S4"] = {**s4, "label": share_label(s4["lo"])}
        fr = st.ratio2(f"{p}S6.sum_w", f"{p}S6.fp_pix_comp", "base.sum_w", "base.fp_pix_comp")
        px = st.ratio(f"{p}S6.fp_pix_comp", "base.fp_pix_comp")
        sw_ = st.ratio(f"{p}S6.sum_w", "base.sum_w")      # audit #45 obs. 1: phi * psi = this ratio (~1 at t_eq)
        r["S6"] = {"frag_ratio": {**fr, "label": ratio_label(fr["est"], fr["lo"])},
                   "fp_pix_ratio": {**px, "label": ratio_label(px["est"], px["lo"])},
                   "sum_w_ratio": sw_,
                   "fp_per_frame": float(st.full[st.col[tot]] / (N_SIOU * nf))}
        res["arms"][a] = r
    s5 = {k: st.ratio(f"S5.{k}", "S5.fp_s1") for k in ("fp_gc", "fp_gX")}
    for v in s5.values():
        v["label"] = ratio_label(v["est"], v["lo"])
    res["S5"] = s5
    res["labels"] = readings(res, arms)
    return res


def _monotone(r: Mapping[str, Any]) -> bool:
    """rho_X non-increasing m1 >= m2 >= m34 >= m5p over the classes with a finite estimate (addendum DIAG-01a)."""
    v = [r["S2"][cn]["rho_X"]["est"] for cn in CLASSES[1:]]
    v = [x for x in v if math.isfinite(x)]
    return len(v) >= 2 and all(x >= y for x, y in zip(v, v[1:], strict=False))


def readings(res: Mapping[str, Any], arms: Sequence[str]) -> dict[str, Any]:
    A = res["arms"]
    have = lambda xs: all(x in A for x in xs)  # noqa: E731
    out: dict[str, Any] = {}
    out["L-coarse"] = have(L_COARSE_ARMS) and all(A[a]["S1"]["coarse"]["label"] == "DOMINANT" for a in L_COARSE_ARMS)
    out["L-mult"] = have(L_MULT_ARMS) and all(A[a]["S2"]["m1"]["rho_X"]["label"] == "PUTERNIC" and _monotone(A[a])
                                              for a in L_MULT_ARMS)
    out["L-edge"] = {a: A[a]["S3"]["edge_ratio_ga"]["label"] == "PUTERNIC"
                     and A[a]["S3"]["edge_ratio_gX"]["label"] == "ABSENT" for a in arms}
    out["L-new"] = {a: A[a]["S4"]["label"] == "DOMINANT" for a in arms}
    cal = {}
    for k, v in res["S5"].items():
        cal[k] = ("NO-TRANSFER" if v["label"] == "PUTERNIC" or (math.isfinite(v["est"]) and v["est"] < CALIB_LOW)
                  else "TRANSFER" if v["label"] == "ABSENT" else "INTERMEDIAR")
    out["L-calib"] = cal
    out["L-frag"] = have(L_FRAG_ARMS) and all(A[a]["S6"]["frag_ratio"]["label"] == "PUTERNIC" for a in L_FRAG_ARMS)
    return out


# --------------------------------------------------------------------------------------------------- 2b: pins
TAG: Final[str] = "fp-z2"
SPLIT: Final[str] = "dev-real"
FORGE_SPLIT: Final[str] = "DEV-real"
OUT_DIR: Final[Path] = Path("results/method/diag")
NUM_SHARDS: Final[int] = 4                              # = method_v01c_arms.NUM_SHARDS (same contiguous plan)
FOLD: Final[str] = "final"
HV1_PATH: Final[Path] = Path("results/method/v01c/METHOD-H-v1-dev-real.json")
HV1_SHA256: Final[str] = "4bb6f59c5b261dfb19d8d31e0565fd662f7ec24a0d0d82ff247667fe01f8ef2f"
ARMS_DIR: Final[Path] = Path("results/method/v01c/devreal-arms")
ARMS_SHA256: Final[dict[int, str]] = {                  # = method_v01c_analyze SPLITS['dev-real']['arms_shards']
    0: "2c8200e5029d1b6d20b4e0d9b55f74c7a761ffea8f3fb1dfbc0072692d721d3e",
    1: "4952b4d7d1486972c0c9eed373051c98a14e28ed0bf8bb32afdd6f9e5d927d43",
    2: "6078429ae09caed61abdb9c6528428a29944083c06ded944f3b721759fdd4906",
    3: "dc9f1a146aeaf9c9da21cbe6f3d31a3baa6d82d3298f454b7449abbaace9915d"}
DRIVER: Final[str] = "scripts/method_v01c_arms.py"
DRIVER_SHA256: Final[str] = "e71d17c489d8c1149bfbb36a3c0c9d8e6558e0d2ee53df96f3b1843e2ad653e7"   # DEV-real driver
Z2ROI_MERGED: Final[Path] = Path("results/g2/d1/z2-roi/merged.json")
Z2ROI_SHA256: Final[dict[str, str]] = {                 # = merged.json 'shards' (audited in G2)
    "results/g2/d1/z2-roi/shard-00of04.json.gz": "bb95b3ea1403710d24ce411ab0128864bf4e256433f33be74c6949b80ee1bb40",
    "results/g2/d1/z2-roi/shard-01of04.json.gz": "df2fa74477081f334d5db353915bae52c62043628b1e32c5b335c5752f4d7dec",
    "results/g2/d1/z2-roi/shard-02of04.json.gz": "39260587b62f4482eb5432d7b21e20f26c0da994c9066ab577de3e9945c9d0d2",
    "results/g2/d1/z2-roi/shard-03of04.json.gz": "c36104b0984bb4b56f5020f2277b42e7b3d3518b46bbeb726950b23bd45d6544"}
T_STAR_INDEX: Final[int] = 65
FRAME_KEYS: Final[tuple[str, ...]] = ("image_id", "seq_id", "fold", "selection", "groups", "n_forward_shared",
                                      "n_windows_union", "n_win_coarse")        # P-a frame keys (DIAG-01a)
CODE_FILES: Final[tuple[str, ...]] = ("scripts/method_diag_fp_z2.py", *V01C.CODE_FILES)
# cost per frame, from public cost fields only: DEV-real arm run 6076 s / 57 frames (incl. R1) ~ 107 s; D1 z2-roi
# n_windows mean ~204 x 0.52 s ~ 106 s; z1 45 x 0.52 s ~ 23 s; CPU (11 records at t_eq + frame_counts + 2 exact-AP
# records) ~ 35 s  =>  ~270 s. Timeout = 1.3 x (58 x 270 + 300) s ~ 346 min -> 360 min.
SEC_PER_FRAME_EST: Final[float] = 270.0
LOAD_SEC_EST: Final[float] = 300.0
TIMEOUT_MARGIN: Final[float] = 1.3


def sha256_file(p: Path) -> str:
    return V01C.sha256_file(p)


def load_ops() -> dict[str, tuple[int, float]]:
    """``(t_index, t_eq)`` per arm from the pinned H-v1 DEV-real output (only these fields + ``status`` are read)."""
    p = WS / HV1_PATH
    if sha256_file(p) != HV1_SHA256:
        raise RuntimeError(f"{p}: sha256 != pin")
    op = json.loads(p.read_text(encoding="utf-8"))["operating_points"]
    grid = GV.arm_grid()
    out: dict[str, tuple[int, float]] = {}
    for a in ARMS:
        ti, te = int(op[a]["t_index"]), float(op[a]["t_eq"])
        if op[a]["status"] != "OK" or grid[ti] != te:
            raise RuntimeError(f"{a}: operating point not OK or t_eq != arm_grid()[t_index]")
        out[a] = (ti, te)
    return out


def load_arm_shard(k: int, ids: Sequence[str]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Header + records (by image id) of the pinned DEV-real arm shard ``k``; only the P-a gate reads the records."""
    from roadobs.frame_records import read_shard

    p = WS / ARMS_DIR / f"shard-{k:02d}of{NUM_SHARDS:02d}.json.gz"
    if sha256_file(p) != ARMS_SHA256[k]:
        raise RuntimeError(f"{p}: sha256 != pin")
    sh = read_shard(p)
    hdr = {x: v for x, v in sh.items() if x != "records"}
    if not (sh["manifest_sha256"] == V01C.MANIFEST_SHA256 and sh["worker_git_dirty"] is False and sh["all_ok"] is True
            and sh["split"] == SPLIT and list(sh["arms"]) == list(ARMS) and sh["cal_thresholds"] == GV.arm_grid()
            and int(sh["shard_index"]) == k and list(sh["image_ids"]) == list(ids) and sh["fold"] == FOLD
            and sh["code_sha256"].get(DRIVER) == DRIVER_SHA256):
        raise RuntimeError(f"{p}: header differs from the pinned DEV-real arm run")
    recs = {r["image_id"]: r for r in sh["records"]}
    if list(recs) != list(ids):
        raise RuntimeError(f"{p}: records != planned ids")
    return hdr, recs


def producers_changed(arm_hdr: Mapping[str, Any]) -> list[str]:
    """Producer files whose sha differs from the one recorded by the pinned DEV-real arm run (must be empty)."""
    code = arm_hdr["code_sha256"]
    miss = sorted(set(V01C.CODE_FILES) - set(code))
    return miss + sorted(f for f, s in code.items() if sha256_file(WS / f) != s)


def load_z2roi(ids: Sequence[str], t_star: float) -> dict[str, dict[str, Any]]:
    """Pinned D1 ``z2-roi`` records of ``ids`` (4 shards; sha = pin = ``merged.json``)."""
    import g2_d1_oracle_resolution as D1
    from roadobs.frame_records import read_shard

    merged = json.loads((WS / Z2ROI_MERGED).read_text(encoding="utf-8"))
    if {s["path"]: s["sha256"] for s in merged["shards"]} != Z2ROI_SHA256:
        raise RuntimeError("z2-roi merged.json shards != pin")
    thr, ti = D1.stored_thresholds(t_star)
    want, out = set(ids), {}
    for path, sha in Z2ROI_SHA256.items():
        if sha256_file(WS / path) != sha:
            raise RuntimeError(f"{path}: sha256 != pin")
        sh = read_shard(WS / path)
        if not (sh["manifest_sha256"] == V01C.MANIFEST_SHA256 and sh["worker_git_dirty"] is False
                and float(sh["z"]) == 2.0 and sh["mode"] == "roi-exact" and int(sh["t_star_index"]) == ti == T_STAR_INDEX
                and sh["thresholds"] == thr and sh["t_star"] == t_star):
            raise RuntimeError(f"{path}: header differs from the pin (manifest / clean worker / z / mode / t* / grid)")
        out.update({r["image_id"]: r for r in sh["records"] if r["image_id"] in want})
    if set(out) != want:
        raise RuntimeError(f"z2-roi records missing for {sorted(want - set(out))}")
    return out


# --------------------------------------------------------------------------------------------------- 2b: gates
def cut_at(rec: Mapping[str, Any], i: int) -> dict[str, Any]:
    """The record with ``seg`` cut to the single entry ``i`` (``seg`` is the only per-threshold field)."""
    return {**rec, "seg": [rec["seg"][i]]}


def gate_score(new: Mapping[str, Any], pinned: Mapping[str, Any], t_index: int = T_STAR_INDEX) -> dict[str, Any]:
    """P-1 / P-X: every key of ``_score_frame(.., [t*])`` == the pinned D1 record with ``seg = [seg[t_index]]``."""
    return V01C.z1_compare(new, cut_at(pinned, t_index))


def gate_arms(frame: Mapping[str, Any], arm_recs: Mapping[str, Mapping[str, Any]], pinned: Mapping[str, Any],
              ops: Mapping[str, tuple[int, float]]) -> dict[str, Any]:
    """P-a: the frame keys + every arm record at ``t_eq`` == the pinned arm frame record (timing keys excluded)."""
    te = V01C.TIMING_KEYS_E
    miss = V01C._missing()
    bad = [k for k in FRAME_KEYS if not V01C.same_json(frame.get(k, miss), pinned.get(k, miss), te)]
    pa = pinned.get("arms", {})
    bad_arms = sorted(a for a in set(ARMS) | set(arm_recs) | set(pa)
                      if a not in arm_recs or a not in pa or a not in ops
                      or not V01C.same_json(arm_recs[a], cut_at(pa[a], ops[a][0]), te))
    return {"equal": not bad and not bad_arms, "frame_mismatch": bad, "arms_mismatch": bad_arms}


# --------------------------------------------------------------------------------------------------- 2b: per frame
ScoreFn = Callable[[Any, Mapping[str, Any], Mapping[str, int], float, list[float]], tuple[dict[str, Any], Any, Any]]


def d1_score(runner: Any, it: Mapping[str, Any], remap: Mapping[str, int], z: float, thr: list[float]
             ) -> tuple[dict[str, Any], Any, Any]:
    """The D1 producer, unchanged (roi-exact); GPU only (it calls ``torch.cuda.synchronize``)."""
    import g2_d1_oracle_resolution as D1

    return D1._score_frame(runner, dict(it), dict(remap), z, False, list(thr))


def diag_frame(runner: Any, it: Mapping[str, Any], remap: Mapping[str, int], p: Any,
               ops: Mapping[str, tuple[int, float]], pin_frame: Mapping[str, Any], pin_1: Mapping[str, Any],
               pin_X: Mapping[str, Any], t_star: float, *, score_fn: ScoreFn = d1_score,
               load_fn: Callable[..., tuple[np.ndarray, np.ndarray]] = V01C.load_frame,
               sync: Callable[[], None] = V01C._nosync, t_index_1: int = T_STAR_INDEX
               ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """One frame: maps, the three gates, then ``frame_counts`` only if every gate holds (else ``None``)."""
    from roadobs.frame_records import make_record

    iid, sid = it["image_id"], it["seq_id"]
    t0 = time.perf_counter()
    img, lbl = load_fn(it, remap)
    rec, maps, ctx, arm_rects, llr_c, x_z = V01C.process_frame(runner, img, lbl, p, [], image_id=iid, seq_id=sid,
                                                                sync=sync)
    del x_z, llr_c, img
    t_eq = {a: ops[a][1] for a in ARMS}
    recs_a = {a: make_record(maps[a].g, lbl, [t_eq[a]], image_id=iid, seq_id=sid, exact_ap=False) for a in ARMS}
    g_a = gate_arms(rec, recs_a, pin_frame, ops)
    r1, s_1, l1 = score_fn(runner, it, remap, 1.0, [t_star])
    g_1 = gate_score(r1, pin_1, t_index_1)
    rX, s_X, lX = score_fn(runner, it, remap, 2.0, [t_star])
    g_X = gate_score(rX, pin_X, t_index_1)
    same_lbl = bool(np.array_equal(l1, lbl) and np.array_equal(lX, lbl))
    gates = {"image_id": iid, "a": g_a, "1": g_1, "X": g_X, "lbl": same_lbl}
    if not (g_a["equal"] and g_1["equal"] and g_X["equal"] and same_lbl):
        return None, gates
    counts = frame_counts(lbl=lbl, g={a: maps[a].g for a in ARMS}, fine={a: maps[a].fine for a in ARMS},
                          rects=arm_rects, seg={a: recs_a[a]["seg"][0] for a in ARMS}, t_eq=t_eq, g_c=ctx.g_c,
                          s_1=s_1, s_X=s_X, base_seg=r1["seg"][0], t=p.t, t_star=t_star, e_2=p.e_2, b_2=p.b_2)
    return {"image_id": iid, "seq_id": sid, "counts": counts,
            "wall_ms": int(round((time.perf_counter() - t0) * 1e3))}, gates


def gates_ok(gates: Sequence[Mapping[str, Any]]) -> bool:
    return bool(gates) and all(g["a"]["equal"] is True and g["1"]["equal"] is True and g["X"]["equal"] is True
                               and g["lbl"] is True for g in gates)


def run_frames(runner: Any, items: Sequence[Mapping[str, Any]], remap: Mapping[str, int], p: Any,
               ops: Mapping[str, tuple[int, float]], pin_frames: Mapping[str, Any], pins_1: Mapping[str, Any],
               pins_X: Mapping[str, Any], t_star: float, *, log: Callable[[str], None] = print, **kw: Any
               ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int | None]:
    """All frames in order; stops at the first failed gate (returns its 1-based position, else ``None``)."""
    frames: list[dict[str, Any]] = []
    gates: list[dict[str, Any]] = []
    t_run = time.time()
    for n, it in enumerate(items, 1):
        iid = it["image_id"]
        fr, g = diag_frame(runner, it, remap, p, ops, pin_frames[iid], pins_1[iid], pins_X[iid], t_star, **kw)
        gates.append(g)
        if fr is None:
            log(f"GATE FAILED {n}/{len(items)} {iid}: {json.dumps(g)}")
            return frames, gates, n
        frames.append(fr)
        log(f"{n}/{len(items)} {iid} wall={fr['wall_ms'] / 1e3:.1f}s elapsed={(time.time() - t_run) / 60:.1f}min")
    return frames, gates, None


# --------------------------------------------------------------------------------------------------- 2b: worker
def out_paths(k: int) -> tuple[Path, Path]:
    d = WS / OUT_DIR / TAG
    sfx = f"{k:02d}of{NUM_SHARDS:02d}"
    return d / f"shard-{sfx}.json.gz", d / f"worker-{sfx}.json"


def make_header(plan: Mapping[str, Any], k: int, ops: Mapping[str, tuple[int, float]], p: Any, t_star: float,
                gates: Sequence[Mapping[str, Any]], frames_ok: bool, code_sha256: Mapping[str, str], git_sha: str,
                git_dirty: Any, **extra: Any) -> dict[str, Any]:
    g_ok = gates_ok(gates) and len(gates) == len(plan["shards"][k])
    return {"step": STEP, "tag": TAG, "split": SPLIT, "plan_sha256": plan["plan_sha256"],
            "manifest_sha256": V01C.MANIFEST_SHA256, "shard_index": k, "num_shards": NUM_SHARDS,
            "image_ids": list(plan["shards"][k]), "arms": list(ARMS), "classes": list(CLASSES), "d_bins": list(D_BINS),
            "fold": FOLD, "fit_json_sha256": FU.FIT_JSON_SHA256, "t_cal": float(p.t), "e_2": float(p.e_2),
            "b_2": float(p.b_2), "t_star": t_star, "ops": {a: list(v) for a, v in ops.items()},
            "gates": list(gates), "gates_ok": bool(g_ok), "all_ok": bool(frames_ok and g_ok),
            "pins": {"h_v1": HV1_SHA256, "arms_shard": ARMS_SHA256[k], "z1roi": V01C.Z1ROI_SHA256,
                     "z2roi": dict(Z2ROI_SHA256), "driver": DRIVER_SHA256},
            "code_sha256": dict(code_sha256), "worker_git_sha": git_sha, "worker_git_dirty": git_dirty, **extra}


def worker(args: argparse.Namespace) -> int:
    import g2_d1_oracle_resolution as D1

    D1._worker_env()
    import torch

    from roadobs.frame_records import write_shard
    from roadobs.tracking import git_state

    git_sha, git_dirty = git_state(WS)
    V01C.require_clean(git_dirty, "worker")
    raw, items = V01C.load_manifest()
    plan = V01C.plan_from_items(items)
    ids = plan["shards"][args.shard]
    arm_hdr, pin_frames = load_arm_shard(args.shard, ids)
    changed = producers_changed(arm_hdr)
    if changed:
        raise RuntimeError(f"producer files changed since the pinned DEV-real arm run: {changed}")
    ops = load_ops()
    t_star, t_src = D1.load_t_star()
    pins_1, _thr = V01C.load_z1roi(ids, t_star)
    pins_X = load_z2roi(ids, t_star)
    p = FU.load_params(FOLD)
    by_id = {it["image_id"]: it for it in items}
    runner = D1._load_runner()
    torch.cuda.reset_peak_memory_stats()
    t_run = time.time()
    frames, gates, failed_at = run_frames(
        runner, [by_id[i] for i in ids], raw.get("label_remap", {}), p, ops, pin_frames, pins_1, pins_X, t_star,
        log=lambda s: print(f"[diag shard {args.shard}] {s}", flush=True), score_fn=d1_score,
        sync=torch.cuda.synchronize)
    shard_path, wj = out_paths(args.shard)
    wj.parent.mkdir(parents=True, exist_ok=True)
    if failed_at is not None:
        wj.write_text(json.dumps({"kind": "diag-fp-z2-shard", "split": SPLIT, "shard_index": args.shard,
                                  "aborted_after": failed_at - 1, "aborted_in": "gate", "gates": gates[-1],
                                  "all_ok": False, "worker_git_sha": git_sha, "worker_git_dirty": git_dirty},
                                 indent=1, default=str) + "\n", encoding="utf-8")
        return 2
    header = make_header(plan, args.shard, ops, p, t_star, gates, len(frames) == len(ids),
                         {f: sha256_file(WS / f) for f in CODE_FILES}, git_sha, git_dirty, **t_src,
                         worker_queue_job=os.environ.get("ROADOBS_JOB_ID"),
                         vram_peak_alloc_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                         vram_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2 ** 30,
                         wall_s=round(time.time() - t_run, 1), provenance_runner=runner.provenance)
    sha = write_shard(shard_path, header, frames)
    out = {"kind": "diag-fp-z2-shard", "split": SPLIT, "shard_path": str(shard_path.relative_to(WS)),
           "shard_sha256": sha, "shard_index": args.shard, "n_frames": len(frames), "gates_ok": header["gates_ok"],
           "all_ok": header["all_ok"], "worker_git_sha": git_sha, "worker_git_dirty": git_dirty,
           "wall_s": header["wall_s"]}
    wj.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out), flush=True)
    return 0 if header["all_ok"] else 1


# --------------------------------------------------------------------------------------------------- 2b: Forge (blind)
FORGE_STAGE: Final[str] = "debug"
FORGE_TAGS: Final[tuple[str, ...]] = ("method:voi", f"step:{STEP}", "diagnostic", "dev-real")
FORGE_CFG_KEYS: Final[tuple[str, ...]] = ("step", "tag", "plan_sha256", "shard_index", "num_shards", "arms", "fold",
                                          "fit_json_sha256", "worker_git_sha", "worker_git_dirty", "worker_queue_job",
                                          "code_sha256", "pins", "gates_ok")


def forge_config(sh: Mapping[str, Any], shard_sha256: str) -> dict[str, Any]:
    cfg = {k: sh[k] for k in FORGE_CFG_KEYS}
    cfg.update({"worker_manifest_sha256": sh["manifest_sha256"], "shard_sha256": shard_sha256,
                "t_eq": {a: v[1] for a, v in sh["ops"].items()},
                "logged": "integrity, cost, latency only; statistics only from `analyze` after the pin commit"})
    return cfg


def shard_metrics(sh: Mapping[str, Any]) -> dict[str, float]:
    fr = sh["records"]
    wall = [f["wall_ms"] / 1e3 for f in fr] or [math.nan]
    return {"n_evaluated": float(len(fr)), "n_expected": float(len(sh["image_ids"])), "all_ok": float(sh["all_ok"]),
            "gates_ok": float(sh["gates_ok"]), "n_gates": float(len(sh["gates"])), "wall_s": float(sh["wall_s"]),
            "vram_peak_alloc_gib": float(sh["vram_peak_alloc_gib"]),
            "vram_peak_reserved_gib": float(sh["vram_peak_reserved_gib"]),
            "frame_wall_p50_s": float(np.median(wall)), "frame_wall_max_s": float(np.max(wall))}


def per_image_rows(sh: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{"image_id": f["image_id"], "seq_id": f["seq_id"], "wall_ms": f["wall_ms"]} for f in sh["records"]]


def _check_prov(prov: Any) -> None:
    V01C.require_clean(prov.git_dirty, "upload")
    if prov.manifest_sha256 != V01C.MANIFEST_SHA256:
        raise RuntimeError(f"manifest sha mismatch: provenance {prov.manifest_sha256}")


def forge_upload(sh: Mapping[str, Any], shard_file: Path, shard_sha256: str, prov: Any, *, task: str, agent: str,
                 mode: str, negative_reason: str | None = None, run_dir: Path | None = None
                 ) -> tuple[str | None, str | None]:
    from roadobs.tracking import ForgeRun

    _check_prov(prov)
    V01C.require_clean(sh["worker_git_dirty"], "worker")
    if sh["manifest_sha256"] != V01C.MANIFEST_SHA256:
        raise RuntimeError(f"manifest sha mismatch: worker {sh['manifest_sha256']}")
    metrics = shard_metrics(sh)
    if not V01C.blind_ok(list(metrics)):
        raise RuntimeError("outcome statistic in the blind summary")
    nan_keys = tuple(k for k, v in metrics.items() if isinstance(v, float) and math.isnan(v))
    with ForgeRun(stage=FORGE_STAGE, task_id=task, agent=agent, split=FORGE_SPLIT, prereg_id="METHOD",
                  provenance=prov, config=forge_config(sh, shard_sha256), mode=mode, run_dir=run_dir,  # type: ignore[arg-type]
                  tags=FORGE_TAGS) as run:
        run.log_artifact_file(shard_file, name=f"{task}-counts", artifact_type="diag-fp-counts")
        if negative_reason:
            run.mark_negative(negative_reason)
        run.finalize(n_evaluated=len(sh["records"]), n_manifest=len(sh["image_ids"]),
                     metrics={k: v for k, v in metrics.items() if k not in ("n_evaluated", "n_expected")},
                     per_image=per_image_rows(sh), allow_nan_keys=nan_keys)
        ids = (run.run_id, run.url)
    return ids


def forge_negative(reason: str, info: Mapping[str, float], prov: Any, *, task: str, agent: str, mode: str,
                   run_dir: Path | None = None) -> tuple[str | None, str | None]:
    """An attempt that ended without a checked shard (gate failure / worker crash), tagged ``negative``."""
    from roadobs.tracking import ForgeRun

    _check_prov(prov)
    metrics = {k: float(v) for k, v in info.items()}
    if not V01C.blind_ok(list(metrics)):
        raise RuntimeError("outcome statistic in the negative summary")
    cfg = {"step": STEP, "tag": TAG, "attempt": "negative", "attempt_reason": reason[:500],
           "counts": "1/1 = this attempt, no evaluation"}
    with ForgeRun(stage=FORGE_STAGE, task_id=task, agent=agent, split=FORGE_SPLIT, prereg_id="METHOD",
                  provenance=prov, config=cfg, mode=mode, run_dir=run_dir, tags=(*FORGE_TAGS, "attempt-failed")  # type: ignore[arg-type]
                  ) as run:
        run.mark_negative(reason)
        run.finalize(n_evaluated=1, n_manifest=1, metrics=metrics)
        ids = (run.run_id, run.url)
    return ids


def count_keys(arms: Sequence[str] = ARMS) -> list[str]:
    """The flattened count keys every frame must carry (structure of ``frame_counts``)."""
    k = [f"S5.{x}" for x in ("n_neg", "fp_gc", "fp_gX", "fp_s1")] + [f"base.{x}" for x in
                                                                      ("sum_w", "n_comp_w", "fp_pix_comp")]
    for a in arms:
        p = f"arms.{a}."
        k += [p + f"S1.{c}" for c in CLASSES]
        k += [p + f"S2.{c}.{x}" for c in CLASSES for x in ("n", "fp_ga", "fp_gX", "fp_s1")]
        k += [p + f"S3.{b}.{x}" for b in D_BINS for x in ("n", "fp_ga", "fp_gX")]
        k += [p + "S4.sum_w", p + "S4.new_w"] + [p + f"S6.{x}" for x in ("sum_w", "n_comp_w", "fp_pix_comp")]
    return sorted(k)


def check_shard(sh: Mapping[str, Any], ids: Sequence[str], arms: Sequence[str] = ARMS) -> dict[str, Any]:
    recs = sh["records"]
    cov = [r["image_id"] for r in recs] == list(ids) == list(sh["image_ids"]) == [g["image_id"] for g in sh["gates"]]
    hdr = (sh["manifest_sha256"] == V01C.MANIFEST_SHA256 and sh["arms"] == list(ARMS) and sh["split"] == SPLIT
           and sh["step"] == STEP and sh["tag"] == TAG and sh["fit_json_sha256"] == FU.FIT_JSON_SHA256
           and set(sh["ops"]) == set(ARMS) and sh["gates_ok"] is True)
    want = count_keys(arms)
    integ = all(sorted(flatten(r["counts"])) == want and all(isinstance(v, int) and v >= 0
                                                             for v in flatten(r["counts"]).values()) for r in recs)
    return {"coverage_ok": cov, "header_ok": hdr, "integrity_ok": integ,
            "all_ok": bool(cov and hdr and integ and sh["all_ok"])}


def abort_info(d: Mapping[str, Any], rc: int) -> dict[str, float]:
    """Integrity keys of an aborted worker JSON (the failed frame's gates) for the Forge ``negative`` run."""
    g = d["gates"]
    return {"aborted_after": float(d["aborted_after"]), "worker_rc": float(rc), "gate_a_ok": float(g["a"]["equal"]),
            "gate_1_ok": float(g["1"]["equal"]), "gate_X_ok": float(g["X"]["equal"]), "lbl_ok": float(g["lbl"])}


def shard(args: argparse.Namespace) -> int:
    import g2_d1_oracle_resolution as D1
    from roadobs.frame_records import read_shard

    shard_path, wj = out_paths(args.shard)
    task = f"METHOD-{STEP}-{TAG}-shard{args.shard:02d}of{NUM_SHARDS:02d}"
    rc = 0
    if not args.upload_only:
        wj.unlink(missing_ok=True)
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--shard", str(args.shard),
               "--worker-out", str(wj)]
        rc = subprocess.run(cmd, cwd=str(WS)).returncode
        if not wj.exists():
            try:
                rid = forge_negative(f"worker exited rc={rc} without a worker JSON", {"worker_rc": rc},
                                     D1.provenance(V01C.MANIFEST), task=task, agent=args.agent, mode=args.mode)
                print(f"[{STEP}] negative attempt logged: {rid}", flush=True)
            except Exception as e:  # noqa: BLE001  (the queue log keeps the attempt either way)
                print(f"[{STEP}] NEGATIVE UPLOAD FAILED: {type(e).__name__}: {e}", flush=True)
            raise SystemExit(rc or 1)
    d = json.loads(wj.read_text(encoding="utf-8"))
    if "aborted_after" in d:
        print(json.dumps({"aborted_after": d["aborted_after"], "gates": d["gates"]}, default=str), flush=True)
        rid = forge_negative(f"parity gate failed after {d['aborted_after']} DEV-real frames: {json.dumps(d['gates'])}",
                             abort_info(d, rc),
                             D1.provenance(V01C.MANIFEST), task=task, agent=args.agent, mode=args.mode)
        print(f"[{STEP}] negative attempt logged: {rid}", flush=True)
        return rc or 2
    if sha256_file(WS / d["shard_path"]) != d["shard_sha256"]:
        raise RuntimeError("shard file changed since the worker wrote it")
    sh = read_shard(WS / d["shard_path"])
    _raw, items = V01C.load_manifest()
    chk = check_shard(sh, V01C.plan_from_items(items)["shards"][args.shard])
    print(json.dumps({"checks": chk, "gates_ok": sh["gates_ok"]}), flush=True)
    rc = rc or (0 if chk["all_ok"] else 1)
    neg = None if chk["all_ok"] else f"shard checks failed: {chk}"
    run_id, url = forge_upload(sh, WS / d["shard_path"], d["shard_sha256"], D1.provenance(V01C.MANIFEST), task=task,
                               agent=args.agent, mode=args.mode, negative_reason=neg)
    print(f"[{STEP}] Logged to Forge: run_id={run_id} url={url}", flush=True)
    return rc


# --------------------------------------------------------------------------------------------------- 4: pins
# PIN-METHOD-DIAG-01 (iter #49, before any statistic): the count shards of the 4 step-3 jobs. sha = file = worker JSON
# = Forge `shard_sha256` (vg7oy3ld / 20b7qwgt / tsrgeywg / x51tq28n); header job = queue/done = Forge.
DIAG_SHA256: Final[dict[int, str | None]] = {
    0: "de2e3722ea36729c2ffe1b327b7d50aafb3fcb4afcad43fe2949d0579d6a8a3d",
    1: "330a3a5aee68c559dbcdfabf18c26b497acac64d564da0610b6a61f712abcca6",
    2: "9f5c485b36c5a28b0eed6eb13e8d9dc78bc30b8fff3fc1e85e9486e50d62bb5b",
    3: "3cf967890244219b36771cdf8fa8106835ba8383a8167b455a753b88f3ad77f7"}
DIAG_JOB: Final[str] = "P1-20261218T081959Z-claude-METHOD-DIAG-01-fp-z2-shard{k}of04"     # = queue/done = Forge
DIAG_WORKER_SHA256: Final[str] = "cf8bbccb52671d26e275ca27c343cc51ed6263c9361fa700cfab981f48715030"  # 2b script
N_FRAMES_REAL, N_SEQ_REAL = 229, 51
RES_PATH: Final[Path] = OUT_DIR / f"METHOD-{STEP}-{SPLIT}.json"
ANALYSIS_TASK: Final[str] = f"METHOD-{STEP}-{TAG}-analysis-{SPLIT}"


def load_pinned(pins: Mapping[int, str | None] = DIAG_SHA256, d: Path | None = None
                ) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Counts + sequence ids of the 4 pinned shards, plan order. Any other input is refused; nothing is summed here."""
    from roadobs.frame_records import read_shard

    d = WS / OUT_DIR / TAG if d is None else d
    _raw, items = V01C.load_manifest()
    plan = V01C.plan_from_items(items)
    seq_of = {it["image_id"]: it["seq_id"] for it in items}
    ops = {a: list(v) for a, v in load_ops().items()}
    counts: list[dict[str, Any]] = []
    seqs: list[str] = []
    code0: dict[str, str] | None = None
    shards: dict[str, Any] = {}
    for k in range(NUM_SHARDS):
        pin = pins.get(k)
        if pin is None:
            raise RuntimeError(f"DIAG-01 shard {k} is not pinned")
        sfx = f"{k:02d}of{NUM_SHARDS:02d}"
        sp, wj = d / f"shard-{sfx}.json.gz", d / f"worker-{sfx}.json"
        if sha256_file(sp) != pin:
            raise RuntimeError(f"{sp.name}: sha256 != pin")
        w = json.loads(wj.read_text(encoding="utf-8"))
        ids = plan["shards"][k]
        if not (w["shard_sha256"] == pin and w["shard_index"] == k and w["n_frames"] == len(ids)
                and w["gates_ok"] is True and w["all_ok"] is True and w["worker_git_dirty"] is False):
            raise RuntimeError(f"{wj.name}: worker JSON differs from the pin")
        sh = read_shard(sp)
        chk = check_shard(sh, ids)
        if not chk["all_ok"]:
            raise RuntimeError(f"{sp.name}: shard checks failed: {chk}")
        pins_ok = sh["pins"] == {"h_v1": HV1_SHA256, "arms_shard": ARMS_SHA256[k], "z1roi": V01C.Z1ROI_SHA256,
                                 "z2roi": dict(Z2ROI_SHA256), "driver": DRIVER_SHA256}
        if not (pins_ok and sh["shard_index"] == k and sh["plan_sha256"] == plan["plan_sha256"] and sh["ops"] == ops
                and sh["worker_git_dirty"] is False and sh["worker_git_sha"] == w["worker_git_sha"]
                and sh["worker_queue_job"] == DIAG_JOB.format(k=k)
                and sh["code_sha256"].get("scripts/method_diag_fp_z2.py") == DIAG_WORKER_SHA256
                and (code0 is None or sh["code_sha256"] == code0)):
            raise RuntimeError(f"{sp.name}: header differs from the pinned step-3 run")
        if any(r["seq_id"] != seq_of[r["image_id"]] for r in sh["records"]):
            raise RuntimeError(f"{sp.name}: seq_id differs from the manifest")
        code0 = sh["code_sha256"]
        counts += [r["counts"] for r in sh["records"]]
        seqs += [r["seq_id"] for r in sh["records"]]
        shards[sfx] = {"shard_sha256": pin, "worker_git_sha": sh["worker_git_sha"],
                       "queue_job": sh["worker_queue_job"]}
    return counts, seqs, {"shards": shards, "worker_code_sha256": code0, "plan_sha256": plan["plan_sha256"],
                          "manifest_sha256": V01C.MANIFEST_SHA256, "n_manifest": len(items), "t_eq_ops": ops}


# --------------------------------------------------------------------------------------------------- 4: analyze
def gate_analyze(mode: str, dirty: Any) -> None:
    """Before any input is read: committed code (clean tree) and a Forge record (online / offline, never disabled)."""
    if mode not in ("online", "offline"):
        raise SystemExit(f"refusing: analyze needs --mode online|offline (got {mode!r})")
    V01C.require_clean(dirty, "analyze")


def build_result(counts: Sequence[Mapping[str, Any]], seqs: Sequence[str], inputs: Mapping[str, Any], *,
                 git_sha: str, git_dirty: Any, arms: Sequence[str] = ARMS, n_boot: int = N_BOOT,
                 n_seq: int = N_SEQ_REAL) -> dict[str, Any]:
    """``analyze_frames`` (step 2a, unchanged) + sanity against the plan + provenance of the inputs."""
    res = analyze_frames(counts, seqs, arms, n_boot)
    sanity = {"n_frames": res["n_frames"] == inputs["n_manifest"], "n_sequences": res["n_sequences"] == n_seq,
              "arms": list(res["arms"]) == list(arms)}
    if not all(sanity.values()):
        raise RuntimeError(f"sanity failed: {sanity}")
    return {"kind": "diag-fp-z2-analysis", "step": STEP, "tag": TAG, "split": SPLIT, "git_sha": git_sha,
            "git_dirty": git_dirty, "script_sha256": sha256_file(Path(__file__).resolve()), "inputs": dict(inputs),
            "n_manifest": inputs["n_manifest"], "sanity": sanity, **res}


def analysis_metrics(out: Mapping[str, Any]) -> dict[str, float]:
    """Forge scalars: est / lo / hi of every pre-declared ratio and share + the boolean labels (raw, may be inf)."""
    m: dict[str, float] = {"base_fp_per_frame": float(out["base_fp_per_frame"]),
                           "n_sequences": float(out["n_sequences"]), "n_boot": float(out["n_boot"])}

    def put(key: str, r: Mapping[str, Any]) -> None:
        m.update({f"{key}__{f}": float(r[f]) for f in ("est", "lo", "hi")})

    for a, r in out["arms"].items():
        for cn in CLASSES:
            put(f"{a}__S1__{cn}", r["S1"][cn])
            m[f"{a}__S1__{cn}__fp_per_frame"] = float(r["S1"][cn]["fp_per_frame"])
            for q in ("rho_X", "rho_1"):
                put(f"{a}__S2__{cn}__{q}", r["S2"][cn][q])
        for q in ("edge_ratio_ga", "edge_ratio_gX"):
            put(f"{a}__S3__{q}", r["S3"][q])
        put(f"{a}__S4__new_share", r["S4"])
        for q in ("frag_ratio", "fp_pix_ratio", "sum_w_ratio"):
            put(f"{a}__S6__{q}", r["S6"][q])
        m[f"{a}__fp_per_frame"] = float(r["S6"]["fp_per_frame"])
    for q, v in out["S5"].items():
        put(f"S5__{q}", v)
    lab = out["labels"]
    m |= {"L_coarse": float(lab["L-coarse"]), "L_mult": float(lab["L-mult"]), "L_frag": float(lab["L-frag"])}
    m |= {f"{a}__L_edge": float(v) for a, v in lab["L-edge"].items()}
    m |= {f"{a}__L_new": float(v) for a, v in lab["L-new"].items()}
    return m


def forge_scalars(raw: Mapping[str, float]) -> tuple[dict[str, float], list[str], list[str]]:
    """ForgeRun refuses inf: non-finite -> NaN (allowed key); the inf keys go to the config (the JSON keeps them)."""
    m = {k: (v if math.isfinite(v) else math.nan) for k, v in raw.items()}
    return m, sorted(k for k, v in m.items() if math.isnan(v)), sorted(k for k, v in raw.items() if math.isinf(v))


def analysis_upload(out: Mapping[str, Any], out_path: Path, prov: Any, *, agent: str, mode: str,
                    run_dir: Path | None = None) -> tuple[str | None, str | None]:
    from roadobs.tracking import ForgeRun

    _check_prov(prov)
    V01C.require_clean(out["git_dirty"], "analysis")
    if out["inputs"]["manifest_sha256"] != V01C.MANIFEST_SHA256:
        raise RuntimeError("analysis inputs: manifest sha mismatch")
    metrics, nan_keys, inf_keys = forge_scalars(analysis_metrics(out))
    cfg = {"step": STEP, "tag": TAG, "kind": out["kind"], "script_sha256": out["script_sha256"],
           "inputs": out["inputs"], "n_boot": out["n_boot"], "boot_seed": out["seed"], "labels": out["labels"],
           "sanity": out["sanity"], "inf_keys": inf_keys}
    with ForgeRun(stage=FORGE_STAGE, task_id=ANALYSIS_TASK, agent=agent, split=FORGE_SPLIT, prereg_id="METHOD",
                  provenance=prov, config=cfg, mode=mode, run_dir=run_dir,  # type: ignore[arg-type]
                  tags=(*FORGE_TAGS, "analysis")) as run:
        run.log_artifact_file(out_path, name=ANALYSIS_TASK, artifact_type="diagnostic")
        run.finalize(n_evaluated=int(out["n_frames"]), n_manifest=int(out["n_manifest"]), metrics=metrics,
                     allow_nan_keys=nan_keys)
        return run.run_id, run.url


def cmd_analyze(args: argparse.Namespace) -> int:
    """Step 5 (RES-METHOD-DIAG-01): CPU only, outside the GPU queue (no forward pass), on the pinned counts."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import g2_d1_oracle_resolution as D1

    from roadobs.tracking import git_state

    t0 = time.time()
    git_sha, dirty = git_state(WS)
    gate_analyze(args.mode, dirty)                         # before any input is read
    counts, seqs, inputs = load_pinned()
    out = build_result(counts, seqs, inputs, git_sha=git_sha, git_dirty=dirty)
    out["seconds"] = round(time.time() - t0, 1)
    p = WS / RES_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(RES_PATH), "out_sha256": sha256_file(p), "labels": out["labels"]}, indent=1),
          flush=True)
    run_id, url = analysis_upload(out, p, D1.provenance(V01C.MANIFEST), agent=args.agent, mode=args.mode)
    print(f"[{STEP}] Logged to Forge: run_id={run_id} url={url}", flush=True)
    return 0


# --------------------------------------------------------------------------------------------------- self-test
def _raises(fn: Callable[[], Any], exc: type[BaseException] | tuple[type[BaseException], ...]) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def _brute_mult(rects: Sequence[Sequence[int]], h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.int32)
    for y in range(h):
        for x in range(w):
            ch = [(2 * y + dy, 2 * x + dx) for dy in (0, 1) for dx in (0, 1)]
            m[y, x] = min(sum(r[0] <= cy < r[1] and r[2] <= cx < r[3] for r in rects) for cy, cx in ch)
    return m


def _brute_edge(rects: Sequence[Sequence[int]], h: int, w: int) -> np.ndarray:
    hz, wz = 2 * h, 2 * w
    out = np.full((h, w), np.nan)
    for y in range(h):
        for x in range(w):
            best, mins = math.inf, []
            for cy, cx in [(2 * y + dy, 2 * x + dx) for dy in (0, 1) for dx in (0, 1)]:
                cov = [r for r in rects if r[0] <= cy < r[1] and r[2] <= cx < r[3]]
                mins.append(len(cov))
                if len(cov) == 1:
                    y0, y1, x0, x1 = cov[0]
                    ds = [d for d, inner in ((cy - y0, y0 > 0), (y1 - 1 - cy, y1 < hz), (cx - x0, x0 > 0),
                                             (x1 - 1 - cx, x1 < wz)) if inner]
                    best = min(best, min(ds) if ds else math.inf)
            if min(mins) == 1:
                out[y, x] = best / 2.0
    return out


def _synth(seed: int, h: int, w: int, rects: Mapping[str, Sequence[Sequence[int]]]) -> dict[str, Any]:
    """One smooth synthetic frame: label with void rows + GT boxes, arm maps with FP blobs (more where m = 1)."""
    rng = np.random.default_rng(seed)
    lbl = np.zeros((h, w), dtype=np.uint8)
    lbl[: h // 8] = 255
    for _ in range(3):
        y, x = int(rng.integers(h // 4, h - 12)), int(rng.integers(4, w - 16))
        lbl[y:y + 9, x:x + 11] = 1
    lbl[h // 4, 3] = 1                                       # a tiny GT component (< INSTSIZE): void in the eval ROI
    yy, xx = np.mgrid[0:h, 0:w]
    base = -6.0 + 3.0 * (yy / h)
    gt = lbl == 1
    s_1 = (base - 3.0 + 12.0 * gt).astype(np.float32)             # below t* = -4.5 except GT and FP blobs
    s_X = (base + 9.0 * gt).astype(np.float32)
    g_c = base * 0.6 + 4.5 * gt
    g_c[h // 2:h // 2 + 6, 2:12] = 3.0                         # a coarse-map FP (S5)
    s_X[h // 4 + 2:h - 4, :] += 7.5 * (xx[h // 4 + 2:h - 4, :] % 17 == 0)   # g_X FP stripes (S2 / S5)
    g, fine = {}, {}
    for a, rs in rects.items():
        m = multiplicity(rs, h, w)
        ga = g_c.copy()
        ga[m >= 1] = (0.8 * s_X[m >= 1] + 2.9).astype(np.float64)
        for _ in range(4):                                    # FP blobs, inside m = 1 when possible
            ys, xs = np.nonzero((m == 1) & (lbl == 0))
            if ys.size == 0:
                ys, xs = np.nonzero(lbl == 0)
            k = int(rng.integers(0, ys.size))
            y, x = int(ys[k]), int(xs[k])
            ga[max(0, y - 4):y + 4, max(0, x - 5):x + 5] = 6.0
        g[a], fine[a] = ga, m >= 1
    for _ in range(2):                                        # baseline FP blobs
        y, x = int(rng.integers(h // 4, h - 8)), int(rng.integers(4, w - 12))
        s_1[y:y + 8, x:x + 9] = 2.0
    return {"lbl": lbl, "g": g, "fine": fine, "g_c": g_c, "s_1": s_1, "s_X": s_X}


def _records(fr: Mapping[str, Any], t_eq: Mapping[str, float], t_star: float) -> tuple[dict[str, Any], dict[str, Any]]:
    from roadobs.frame_records import make_record

    seg = {a: make_record(fr["g"][a], fr["lbl"], [t_eq[a]], image_id="x", seq_id="s", exact_ap=False)["seg"][0]
           for a in fr["g"]}
    base = make_record(fr["s_1"], fr["lbl"], [t_star], image_id="x", seq_id="s", exact_ap=False)["seg"][0]
    return seg, base


def self_test() -> dict[str, Any]:
    import faulthandler

    import smiyc_wrapper as sw

    from roadobs.method import arms as AR
    from roadobs.method import fusion as FU

    faulthandler.dump_traceback_later(600, exit=False)
    t_all = time.perf_counter()
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    checks["arms_eq_arm_order"] = ARMS == tuple(AR.ARM_ORDER)
    pf = FU.load_params("final")
    checks["t_cal_is_final_fold"] = abs(pf.t - 0.93449) < 5e-6
    checks["siou_11"] = len(sw.THRESH_SIOU) == N_SIOU and sw.SEG_CONFIGS["obstacle"] == {
        "thresh_segsize": SEGSIZE, "thresh_instsize": INSTSIZE}

    # --- geometry at a reduced size (native 24 x 40, zoomed 48 x 80), odd starts, frame-border sides ---
    h, w = 24, 40
    rects = [(0, 30, 0, 50), (11, 41, 30, 80), (18, 48, 1, 51), (5, 35, 20, 70)]
    mb, m = _brute_mult(rects, h, w), multiplicity(rects, h, w)
    checks["mult_eq_brute"] = bool(np.array_equal(m, mb)) and int(m.max()) >= 3
    checks["mult_ge1_eq_native_fine"] = bool(np.array_equal(m >= 1, W.native_fine_mask(rects, 2.0, h, w)))
    checks["mult_empty"] = not multiplicity([], h, w).any()
    checks["class_map_bins"] = class_map(np.array([0, 1, 2, 3, 4, 5, 9])).tolist() == [0, 1, 2, 3, 3, 4, 4]
    eb, e = _brute_edge(rects, h, w), edge_distance(rects, h, w)
    checks["edge_eq_brute"] = bool(np.array_equal(np.isnan(e), np.isnan(eb)) and np.array_equal(e[~np.isnan(e)],
                                                                                                eb[~np.isnan(eb)]))
    checks["edge_only_on_m1"] = bool(np.array_equal(~np.isnan(e), m == 1))
    full = edge_distance([(0, 48, 0, 80)], h, w)
    checks["edge_frame_border_is_inf"] = bool(np.isinf(full).all())
    checks["d_bin_edges"] = d_bin(np.array([0.0, 15.5, 16.0, 63.5, 64.0, np.inf, np.nan])).tolist() == \
        [0, 0, 1, 1, 2, 2, -1]
    info["edge_range"] = [float(np.nanmin(e)), float(np.nanmax(e[np.isfinite(e)]))]

    # --- component machinery on a frame: sizes / identity / majority class with a tie ---
    H2, W2 = 64, 128
    lbl = np.zeros((H2, W2), np.uint8)
    lbl[:6] = 255
    lbl[30:40, 60:72] = 1
    lbl[20, 5] = 1                                          # tiny GT component -> void in the instancer ROI
    sc = np.full((H2, W2), -5.0)
    sc[30:40, 58:74] = 3.0                                  # overlaps GT (prec < 1)
    sc[10:20, 10:20] = 3.0                                  # pure FP (w = 11)
    sc[50:52, 100:102] = 3.0                                # 4 px < segsize: removed by the instancer
    from roadobs.frame_records import make_record

    rec = make_record(sc, lbl, [0.0], image_id="c", seq_id="s", exact_ap=False)["seg"][0]
    pred, ids, roi = components(sc, lbl, 0.0)
    wts = comp_weights(pred, ids, rec)
    checks["comp_sizes_and_identity"] = (len(ids) == 2 and int(wts.sum()) == sum(rec["fp"])
                                         and sorted(wts.tolist()) == sorted((np.asarray(rec["prec_pred"])[:, None]
                                                                             < sw.THRESH_SIOU).sum(1).tolist()))
    checks["eval_roi_drops_tiny_gt"] = bool(not roi[20, 5] and roi[30, 60] and not roi[0, 0])
    bad = copy.deepcopy(rec)
    bad["fp"][0] += 1
    bad2 = copy.deepcopy(rec)
    bad2["size_pred"][0] += 1
    checks["comp_checks_refuse"] = _raises(lambda: comp_weights(pred, ids, bad), RuntimeError) and \
        _raises(lambda: comp_weights(pred, ids, bad2), RuntimeError)
    cls = np.zeros((H2, W2), np.uint8)
    cls[10:15, 10:20] = 2                                   # FP blob: 50 px class 2 vs 50 px class 0 -> tie -> 0
    cls[30:40, 58:74] = 3
    cc_ = comp_class(pred, ids, roi, cls)
    k_fp = int(np.searchsorted(ids, pred[12, 12]))
    cls_tie = cls.copy()
    checks["comp_class_majority_tie_smaller"] = int(cc_[k_fp]) == 0 and int(cc_[1 - k_fp]) == 3
    cls[15, 10] = 2                                         # 51 vs 49 -> class 2
    checks["comp_class_majority"] = int(comp_class(pred, ids, roi, cls)[k_fp]) == 2

    # --- frame_counts on synthetic frames vs brute-force counts; invariants ---
    hh, ww = 48, 96
    hz, wz = 2 * hh, 2 * ww
    win = (30, 60)
    cand = [(y, y + win[0], x, x + win[1]) for y in range(0, hz - win[0] + 1, 22) for x in range(0, wz - win[1] + 1, 22)]
    arm_rects = {"uniform_K18": [(0, 30, 0, 60), (0, 30, 66, 126), (0, 30, 132, 192), (33, 63, 0, 60),
                                 (66, 96, 66, 126), (33, 63, 132, 192)],
                 "uniform_K41": [r for r in cand][::2], "voi_K41": cand[:9], "oracle_K41": cand[3:11], "band": []}
    t_star, t = -4.5, float(pf.t)
    t_eq = {"uniform_K18": 1.0, "uniform_K41": 1.25, "voi_K41": 1.0, "oracle_K41": 0.75, "band": 1.5}
    frames, seqs = [], []
    t0 = time.perf_counter()
    for k in range(6):
        fr = _synth(k, hh, ww, arm_rects)
        seg, base = _records(fr, t_eq, t_star)
        c = frame_counts(lbl=fr["lbl"], g=fr["g"], fine=fr["fine"], rects=arm_rects, seg=seg, t_eq=t_eq,
                         g_c=fr["g_c"], s_1=fr["s_1"], s_X=fr["s_X"], base_seg=base, t=t, t_star=t_star,
                         e_2=pf.e_2, b_2=pf.b_2, h=hh, w=ww)
        frames.append(c)
        seqs.append(f"seq{k // 2}")
        if k == 0:
            neg = fr["lbl"] == 0
            gX = pf.e_2 * fr["s_X"].astype(np.float64) + pf.b_2
            mm = _brute_mult(arm_rects["voi_K41"], hh, ww)
            k1 = neg & (mm == 1)
            ok = (c["arms"]["voi_K41"]["S2"]["m1"] == {"n": int(k1.sum()), "fp_ga": int((k1 & (fr["g"]["voi_K41"] > t)).sum()),
                                                       "fp_gX": int((k1 & (gX > t)).sum()),
                                                       "fp_s1": int((k1 & (fr["s_1"] > t_star)).sum())})
            ok &= c["S5"] == {"n_neg": int(neg.sum()), "fp_gc": int((neg & (fr["g_c"] > t)).sum()),
                              "fp_gX": int((neg & (gX > t)).sum()), "fp_s1": int((neg & (fr["s_1"] > t_star)).sum())}
            ok &= all(sum(v["n"] for v in c["arms"][a]["S2"].values()) == int(neg.sum()) for a in arm_rects)
            ok &= all(sum(v["n"] for v in c["arms"][a]["S3"].values()) == c["arms"][a]["S2"]["m1"]["n"]
                      for a in arm_rects)
            ok &= all(sum(c["arms"][a]["S1"].values()) == sum(seg[a]["fp"]) for a in arm_rects)
            ok &= c["arms"]["band"]["S2"]["coarse"]["n"] == int(neg.sum()) and c["S5"]["fp_gX"] > 0 \
                and c["S5"]["fp_gc"] > 0 and c["arms"]["voi_K41"]["S2"]["m1"]["fp_gX"] > 0
            ok &= c["base"]["sum_w"] == sum(base["fp"])
            ok &= 0 <= c["arms"]["voi_K41"]["S4"]["new_w"] <= c["arms"]["voi_K41"]["S4"]["sum_w"]
            checks["frame_counts_eq_brute"] = bool(ok)
            # audit #45 obs. 3: S3 bins and S1 class shares vs brute force, every arm (explicit loops, no reuse of
            # multiplicity / edge_distance / comp_class)
            ok3, n_comp = True, 0
            for a, rs in arm_rects.items():
                mm_a, ga_ = _brute_mult(rs, hh, ww), fr["g"][a]
                db_a = d_bin(_brute_edge(rs, hh, ww))
                for bi, bn in enumerate(D_BINS):
                    kk = neg & (mm_a == 1) & (db_a == bi)
                    ok3 &= c["arms"][a]["S3"][bn] == {"n": int(kk.sum()), "fp_ga": int((kk & (ga_ > t)).sum()),
                                                       "fp_gX": int((kk & (gX > t)).sum())}
                pa_, ia_, roi_ = components(ga_, fr["lbl"], t_eq[a])
                prec_ = np.asarray(seg[a]["prec_pred"], dtype=np.float64)
                cls_a = np.where(mm_a <= 0, 0, np.where(mm_a == 1, 1, np.where(mm_a == 2, 2, np.where(mm_a <= 4, 3, 4))))
                s1b = {cn: 0 for cn in CLASSES}
                for j, cid in enumerate(ia_.tolist()):
                    cnt = [int(((pa_ == cid) & roi_ & (cls_a == ci)).sum()) for ci in range(len(CLASSES))]
                    best = max(range(len(CLASSES)), key=lambda ci, cnt=cnt: (cnt[ci], -ci))
                    s1b[CLASSES[best]] += sum(1 for th in sw.THRESH_SIOU if prec_[j] < th)
                    n_comp += 1
                ok3 &= c["arms"][a]["S1"] == s1b
            checks["s3_s1_eq_brute_all_arms"] = bool(ok3) and n_comp >= 5
            info["brute_n_components"] = n_comp
            info["frame0"] = {a: c["arms"][a]["S1"] for a in arm_rects}
            # the fine-mask invariant is enforced
            bad_fine = {**fr["fine"], "voi_K41": ~fr["fine"]["voi_K41"]}
            checks["frame_counts_refuses_fine_mismatch"] = _raises(lambda: frame_counts(
                lbl=fr["lbl"], g=fr["g"], fine=bad_fine, rects=arm_rects, seg=seg, t_eq=t_eq, g_c=fr["g_c"],
                s_1=fr["s_1"], s_X=fr["s_X"], base_seg=base, t=t, t_star=t_star, e_2=pf.e_2, b_2=pf.b_2,
                h=hh, w=ww), AssertionError)
            # S4: a baseline FP placed exactly on an arm FP makes it inherited
            fr2 = copy.deepcopy(fr)
            pa, ia, _ = components(fr2["g"]["voi_K41"], fr2["lbl"], t_eq["voi_K41"])
            fr2["s_1"][pa > 0] = 5.0
            seg2, base2 = _records(fr2, t_eq, t_star)
            c2 = frame_counts(lbl=fr2["lbl"], g=fr2["g"], fine=fr2["fine"], rects=arm_rects, seg=seg2, t_eq=t_eq,
                              g_c=fr2["g_c"], s_1=fr2["s_1"], s_X=fr2["s_X"], base_seg=base2, t=t, t_star=t_star,
                              e_2=pf.e_2, b_2=pf.b_2, h=hh, w=ww)
            checks["s4_inherited_when_overlapping"] = (c["arms"]["voi_K41"]["S4"]["new_w"] > 0
                                                       and c2["arms"]["voi_K41"]["S4"]["new_w"] == 0)
    info["frame_counts_s"] = round(time.perf_counter() - t0, 1)
    info["S1_frame0"] = info.pop("frame0")
    checks["counts_json_ints"] = json.loads(json.dumps(frames)) == frames and all(
        isinstance(v, int) for f in frames for v in flatten(f).values())

    # --- bootstrap draws == smiyc_wrapper.paired_block_bootstrap (its statistic replaced by a frame sum) ---
    vals = np.arange(1, len(frames) + 1, dtype=np.float64) ** 2
    recs = [sw.FrameRecord(image_id=f"f{i}", seq_id=s, n_roi=int(vals[i]), n_pos=0, bc=None)
            for i, s in enumerate(seqs)]
    orig = sw.compute_statistic
    try:
        sw.compute_statistic = lambda name, fr_, off=None: float(sum(f.n_roi for f in fr_))  # type: ignore[assignment]

        class _R:
            def __init__(self, frs: Any) -> None:
                self.frames = frs

        zero = [sw.FrameRecord(image_id=f.image_id, seq_id=f.seq_id, n_roi=0, n_pos=0, bc=None) for f in recs]
        bb = sw.paired_block_bootstrap(_R(zero), _R(recs), "x", n_boot=200, seed=SEED)  # type: ignore[arg-type]
    finally:
        sw.compute_statistic = orig
    sums = boot_counts(seqs, 200, SEED).astype(np.float64) @ vals
    lo, hi = np.quantile(sums, list(CI_Q))
    checks["bootstrap_draws_eq_wrapper"] = bool(lo == bb.ci_low and hi == bb.ci_high and bb.n_sequences == 3)
    # audit #45 obs. 2: replicates with a zero denominator (0/0 and x/0) are excluded exactly as the wrapper does
    nums, dens = [3, 0, 5, 1, 7, 2], [0, 0, 4, 1, 0, 0]               # den > 0 only in seq1
    stz = Stats([{"x": {"num": nums[i], "den": dens[i]}} for i in range(len(seqs))], seqs, 200, SEED).ratio("x.num",
                                                                                                          "x.den")
    rb_ = [sw.FrameRecord(image_id=f"f{i}", seq_id=s, n_roi=nums[i], n_pos=dens[i], bc=None) for i, s in enumerate(seqs)]
    ra_ = [sw.FrameRecord(image_id=f"f{i}", seq_id=s, n_roi=0, n_pos=1, bc=None) for i, s in enumerate(seqs)]
    try:
        sw.compute_statistic = lambda name, fr_, off=None: (  # type: ignore[assignment]
            sum(f.n_roi for f in fr_) / sum(f.n_pos for f in fr_) if sum(f.n_pos for f in fr_) else math.nan)
        bz = sw.paired_block_bootstrap(_R(ra_), _R(rb_), "x", n_boot=200, seed=SEED)  # type: ignore[arg-type]
    finally:
        sw.compute_statistic = orig
    checks["bootstrap_zero_den_eq_wrapper"] = bool(stz["n_valid"] == bz.n_valid and 0 < bz.n_valid < 200
                                                   and stz["lo"] == bz.ci_low and stz["hi"] == bz.ci_high)
    info["zero_den_n_valid"] = int(bz.n_valid)

    # --- labels ---
    checks["ratio_labels"] = (ratio_label(2.0, 1.01) == "PUTERNIC" and ratio_label(2.5, 0.9) == "INTERMEDIAR"
                              and ratio_label(1.25, 0.5) == "ABSENT" and ratio_label(0.8, 0.1) == "ABSENT"
                              and ratio_label(1.3, 1.1) == "INTERMEDIAR" and ratio_label(math.nan, 1) == "UNDEFINED")
    checks["share_labels"] = share_label(0.51) == "DOMINANT" and share_label(0.5) == "NON-DOMINANT" and \
        share_label(math.nan) == "NON-DOMINANT"

    # --- analyze on the synthetic counts: structure, identities, planted vs null effects ---
    ar = analyze_frames(frames, seqs, tuple(arm_rects), n_boot=300)
    a1 = ar["arms"]["voi_K41"]
    checks["analyze_shares_sum_1"] = all(abs(sum(ar["arms"][a]["S1"][cn]["est"] for cn in CLASSES) - 1.0) < 1e-12
                                         for a in arm_rects if ar["arms"][a]["S4"]["den"] > 0)
    checks["analyze_fp_per_frame"] = abs(sum(a1["S1"][cn]["fp_per_frame"] for cn in CLASSES)
                                         - a1["S6"]["fp_per_frame"]) < 1e-12
    checks["analyze_band_coarse_only"] = all(ar["arms"]["band"]["S2"][cn]["n"] == 0 for cn in CLASSES[1:])
    s6 = [ar["arms"][a]["S6"] for a in arm_rects]                  # audit #45 obs. 1: phi * psi = sum_w ratio
    checks["s6_phi_psi_eq_sum_w_ratio"] = all(
        abs(x["frag_ratio"]["est"] * x["fp_pix_ratio"]["est"] - x["sum_w_ratio"]["est"]) <= 1e-12 * max(
            1.0, x["sum_w_ratio"]["est"]) for x in s6 if math.isfinite(x["frag_ratio"]["est"])) and any(
        math.isfinite(x["frag_ratio"]["est"]) for x in s6)
    # planted multiplicity effect: FP of g_a only where m = 1, none for g_X (null S2 ratio when g_a = g_X)
    def _planted(rho_fp: int, null: bool) -> list[dict[str, Any]]:
        out = []
        for i in range(len(frames)):
            f = copy.deepcopy(frames[i])
            for a in L_MULT_ARMS:
                s2 = f["arms"][a]["S2"]
                for j, cn in enumerate(CLASSES[1:]):
                    s2[cn] = {"n": 10_000, "fp_gX": 20 + i, "fp_s1": 20 + i,
                              "fp_ga": (20 + i) if null else (20 + i) * rho_fp // (j + 1)}
            out.append(f)
        return out
    pl = analyze_frames(_planted(6, False), seqs, tuple(arm_rects), n_boot=300)
    nl = analyze_frames(_planted(6, True), seqs, tuple(arm_rects), n_boot=300)
    checks["l_mult_planted_fires"] = pl["labels"]["L-mult"] is True and \
        pl["arms"]["uniform_K18"]["S2"]["m1"]["rho_X"]["label"] == "PUTERNIC"
    checks["l_mult_null_silent"] = nl["labels"]["L-mult"] is False and \
        nl["arms"]["uniform_K18"]["S2"]["m1"]["rho_X"]["label"] == "ABSENT"
    checks["labels_complete"] = set(ar["labels"]) == {"L-coarse", "L-mult", "L-edge", "L-new", "L-calib", "L-frag"} \
        and set(ar["labels"]["L-edge"]) == set(arm_rects) and set(ar["labels"]["L-calib"]) == {"fp_gc", "fp_gX"}
    checks["analyze_refuses_key_mismatch"] = _raises(
        lambda: analyze_frames([frames[0], {**frames[1], "extra": {"x": 1}}], seqs[:2], tuple(arm_rects), 10),
        ValueError)
    info["analyze_synthetic"] = {"labels": ar["labels"], "S5": {k: v["est"] for k, v in ar["S5"].items()}}

    # --- code mutations: each must flip at least one check above (re-run on the affected parts) ---
    g = globals()
    mut_ok: dict[str, bool] = {}

    def _mut(name: str, fn_name: str, repl: Callable[..., Any], probe: Callable[[], bool]) -> None:
        orig_fn = g[fn_name]
        g[fn_name] = repl
        try:
            mut_ok[name] = not probe()
        except Exception:  # noqa: BLE001  (a crash also counts as caught)
            mut_ok[name] = True
        finally:
            g[fn_name] = orig_fn

    o_mult, o_edge, o_cls, o_cc, o_boot = multiplicity, edge_distance, class_map, comp_class, boot_counts
    _mut("mult_max_not_min", "multiplicity",
         lambda rs, h_=W.H_IMG, w_=W.W_IMG: (W.zoomed_coverage([tuple(r) for r in rs], 2.0, h_, w_)
                                              .reshape(h_, 2, w_, 2).max(axis=(1, 3)).astype(np.int32)) if rs
         else np.zeros((h_, w_), np.int32),
         lambda: bool(np.array_equal(multiplicity(rects, h, w), mb)))
    _mut("edge_counts_border", "edge_distance",
         lambda rs, h_=W.H_IMG, w_=W.W_IMG: np.where(o_mult(rs, h_, w_) == 1, 0.0, np.nan),
         lambda: bool(np.isinf(edge_distance([(0, 48, 0, 80)], h, w)).all()))
    _mut("class_m34_as_m5p", "class_map",
         lambda m_: o_cls(np.where(np.asarray(m_) == 4, 5, m_)),
         lambda: class_map(np.array([0, 1, 2, 3, 4, 5, 9])).tolist() == [0, 1, 2, 3, 3, 4, 4])
    _mut("tie_to_larger_class", "comp_class",
         lambda p_, i_, r_, c_: (len(CLASSES) - 1 - o_cc(p_, i_, r_, (len(CLASSES) - 1 - c_.astype(np.int64)).astype(np.uint8))),
         lambda: int(comp_class(pred, ids, roi, cls_tie)[k_fp]) == 0)
    _mut("bootstrap_iid_frames", "boot_counts",
         lambda s_, n_=N_BOOT, seed_=SEED: np.stack([np.bincount(np.random.default_rng(seed_).integers(
             0, len(s_), len(s_)), minlength=len(s_)) for _ in range(n_)]),
         lambda: bool(np.quantile(boot_counts(seqs, 200, SEED).astype(np.float64) @ vals, CI_Q[0]) == bb.ci_low))
    del o_edge, o_boot
    checks["code_mutations_caught"] = all(mut_ok.values()) and len(mut_ok) == 5
    info["mutations"] = mut_ok
    t0 = time.perf_counter()
    _self_test_2b(checks, info)
    info["2b_s"] = round(time.perf_counter() - t0, 1)
    t0 = time.perf_counter()
    _self_test_4(checks, info, frames, seqs, tuple(arm_rects))
    info["4_s"] = round(time.perf_counter() - t0, 1)
    info["total_s"] = round(time.perf_counter() - t_all, 1)
    faulthandler.cancel_dump_traceback_later()
    checks = {k: bool(v) for k, v in checks.items()}
    return {"ok": all(checks.values()), "n_pass": int(sum(checks.values())), "n_checks": len(checks),
            "checks": checks, "info": info}


def _stub_score(runner: Any, it: Mapping[str, Any], remap: Mapping[str, int], z: float, thr: list[float]
                ) -> tuple[dict[str, Any], Any, Any]:
    """``D1._score_frame`` without the CUDA sync (CPU stand-in): same ``zoom_score`` / ``make_record`` / extra keys."""
    from roadobs.frame_records import make_record
    from roadobs.method.zoom_oracle import zoom_score

    img, lbl = it["_img"], it["_lbl"]
    zs = zoom_score(runner, img, z, roi_label=lbl)
    llr = zs.llr.detach().float().cpu().numpy()
    if zs.n_filled_in_roi != 0:
        raise RuntimeError("ROI pixels not exact")
    rec = make_record(llr, lbl, thr, image_id=it["image_id"], seq_id=it["seq_id"])
    rec.update({"z": z, "hw_zoom": list(zs.hw_zoom), "n_windows": zs.n_windows, "n_windows_full": zs.n_windows_full,
                "n_filled_native": zs.n_filled_native, "lat_ms": 0.0})
    return rec, llr, lbl


def _stub_load(it: Mapping[str, Any], remap: Mapping[str, int]) -> tuple[np.ndarray, np.ndarray]:
    return it["_img"], it["_lbl"]


def _rename(d: Any, iid: str) -> Any:
    if isinstance(d, dict):
        return {k: (iid if k == "image_id" else _rename(v, iid)) for k, v in d.items()}
    if isinstance(d, list):
        return [_rename(v, iid) for v in d]
    return d


def _self_test_2b(checks: dict[str, bool], info: dict[str, Any]) -> None:
    """Step 2b: pins, loaders, gates on real pinned records (+ mutations), the per-frame path end to end on the fusion
    stand-in at the real geometry (incl. the abort on a failed gate), shard round trip, blind Forge (disabled)."""
    import torch

    import g2_d1_oracle_resolution as D1
    import method_v01c_analyze as A
    from roadobs.frame_records import read_shard, write_shard
    from roadobs.method import arms as AR
    from roadobs.tracking import ContractError, Provenance

    torch.set_num_threads(4)
    real = A.SPLITS["dev-real"]
    merged = json.loads((WS / Z2ROI_MERGED).read_text(encoding="utf-8"))
    checks["2b_pins_eq_sources"] = (
        ARMS_SHA256 == real["arms_shards"] and str(ARMS_DIR) == real["arms_dir"] and A.DRIVER == DRIVER
        and real["producer_sha256"][DRIVER] == DRIVER_SHA256 == sha256_file(WS / DRIVER)
        and {s["path"]: s["sha256"] for s in merged["shards"]} == Z2ROI_SHA256
        and all(json.loads((WS / ARMS_DIR / f"worker-{k:02d}of04.json").read_text())["shard_sha256"] == s
                for k, s in ARMS_SHA256.items())
        and sha256_file(WS / HV1_PATH) == HV1_SHA256 and NUM_SHARDS == V01C.NUM_SHARDS and FOLD == V01C.FOLD
        and V01C.Z1ROI_T_INDEX == T_STAR_INDEX and SPLIT == V01C.SPLIT)
    ops = load_ops()
    grid = GV.arm_grid()
    checks["2b_ops_11_on_arm_grid"] = list(ops) == list(ARMS) and all(grid[ti] == te for ti, te in ops.values())
    info["t_eq"] = {a: v[1] for a, v in ops.items()}
    _raw, items = V01C.load_manifest()
    pl = V01C.plan_from_items(items)
    t_star, _ = D1.load_t_star()

    # --- the worker's loaders on the full plan; producers unchanged since the pinned DEV-real arm run ---
    t0 = time.perf_counter()
    hdr0, pins0 = load_arm_shard(0, pl["shards"][0])
    ok_rest = True
    for k in range(1, NUM_SHARDS):
        h_, r_ = load_arm_shard(k, pl["shards"][k])
        ok_rest &= producers_changed(h_) == [] and len(r_) == len(pl["shards"][k])
        del h_, r_
    info["producers_changed"] = producers_changed(hdr0)
    checks["2b_arm_shards_load_producers_unchanged"] = info["producers_changed"] == [] and ok_rest and len(pins0) == 57
    all_ids = [i for s in pl["shards"] for i in s]
    z2 = load_z2roi(all_ids, t_star)
    z1, _thr = V01C.load_z1roi(all_ids, t_star)
    checks["2b_z1_z2_cover_229"] = (len(z2) == len(z1) == 229 and all(len(z2[i]["seg"]) == 66 and z2[i]["z"] == 2.0
                                                                       and z1[i]["z"] == 1.0 for i in all_ids))
    checks["2b_loaders_refuse"] = (_raises(lambda: load_arm_shard(0, pl["shards"][1]), RuntimeError)
                                   and _raises(lambda: load_z2roi(["nope"], t_star), RuntimeError)
                                   and _raises(lambda: load_z2roi(all_ids[:1], t_star + 1e-3), RuntimeError))
    info["2b_load_s"] = round(time.perf_counter() - t0, 1)

    # --- P-a on a real pinned frame record (identity modulo timing, then single mutations) ---
    iid = pl["shards"][0][0]
    pf = pins0[iid]
    fr_new = copy.deepcopy({k: v for k, v in pf.items() if k != "arms"})
    fr_new.update({"cpu_select_ms": -1.0, "lat_coarse_ms": -1.0, "lat_fine_shared_ms": -1.0, "cpu_record_ms": -1.0,
                   "arms": {a: {**r, "seg": []} for a, r in pf["arms"].items()}})   # grid = []: never compared
    fr_new["selection"]["context"]["cpu_ms_geom"] = -1.0
    a_new = {a: {**copy.deepcopy(cut_at(pf["arms"][a], ops[a][0])), "record_cpu_ms": -1.0} for a in ARMS}
    checks["2b_gate_a_real_equal_mod_timing"] = gate_arms(fr_new, a_new, pf, ops)["equal"]
    f_sel = copy.deepcopy(fr_new)
    f_sel["selection"]["arms"]["voi_K18"]["rects"][0][0] += 8
    f_nwc = {**fr_new, "n_win_coarse": fr_new["n_win_coarse"] + 1}
    f_miss = {k: v for k, v in fr_new.items() if k != "groups"}
    a_fp = copy.deepcopy(a_new)
    a_fp["voi_K41"]["seg"][0]["fp"][0] += 1
    a_bc = copy.deepcopy(a_new)
    a_bc["band"]["bc"]["fp_rel"][0] += 1
    a_drop = {a: v for a, v in a_new.items() if a != "unc_K18"}
    a_extra = {**a_new, "sahi": {**a_new["sahi"], "extra": 1}}
    a_t0 = {a: cut_at(pf["arms"][a], 0) for a in ARMS}                   # wrong threshold index
    ga = {k: gate_arms(f, x, pf, ops) for k, (f, x) in {"sel": (f_sel, a_new), "nwc": (f_nwc, a_new),
                                                         "miss": (f_miss, a_new), "fp": (fr_new, a_fp),
                                                         "bc": (fr_new, a_bc), "drop": (fr_new, a_drop),
                                                         "extra": (fr_new, a_extra), "t0": (fr_new, a_t0)}.items()}
    checks["2b_gate_a_real_catches"] = (
        ga["sel"]["frame_mismatch"] == ["selection"] and ga["nwc"]["frame_mismatch"] == ["n_win_coarse"]
        and ga["miss"]["frame_mismatch"] == ["groups"] and ga["fp"]["arms_mismatch"] == ["voi_K41"]
        and ga["bc"]["arms_mismatch"] == ["band"] and ga["drop"]["arms_mismatch"] == ["unc_K18"]
        and ga["extra"]["arms_mismatch"] == ["sahi"] and len(ga["t0"]["arms_mismatch"]) >= 1
        and not any(g["equal"] for g in ga.values()))
    # --- P-1 / P-X on the real pinned D1 records of the same frame ---
    ok_s = True
    for src in (z1, z2):
        r = src[iid]
        nw = {**copy.deepcopy(cut_at(r, T_STAR_INDEX)), "lat_ms": 1.0, "record_cpu_ms": -1.0}
        b_seg = copy.deepcopy(nw)
        b_seg["seg"][0]["fp"][0] += 1
        ok_s &= (gate_score(nw, r)["equal"] and gate_score(b_seg, r)["mismatch"] == ["seg"]
                 and gate_score({**nw, "n_windows": nw["n_windows"] + 1}, r)["mismatch"] == ["n_windows"]
                 and gate_score({k: v for k, v in nw.items() if k != "n_filled_native"}, r)["mismatch"]
                 == ["n_filled_native"] and gate_score({**nw, "z": 3.0}, r)["mismatch"] == ["z"])
    checks["2b_gate_score_real"] = bool(ok_s) and not gate_score(cut_at(z2[iid], T_STAR_INDEX), z1[iid])["equal"]
    del pins0, z1, z2

    # --- the per-frame path end to end on the stand-in at the real geometry; frame 2 has a changed pin => abort ---
    p = FU.load_params(FOLD)
    s_c, road, gt = AR._synthetic(0)
    H, Wd = W.H_IMG, W.W_IMG
    lbl = np.full((H, Wd), 255, np.uint8)
    lbl[road | gt] = 0
    lbl[gt] = 1
    img = np.full((H, Wd, 3), 128, dtype=np.uint8)
    img[gt] = 250
    rs = FU._Stub(window=W.WINDOW, stride=W.STRIDE)
    grid_s = [0.5, 2.0]
    ops_s = {a: (i % 2, grid_s[i % 2]) for i, a in enumerate(ARMS)}
    it0 = {"image_id": "syn0", "seq_id": "s0", "_img": img, "_lbl": lbl}
    it1 = {**it0, "image_id": "syn1"}
    t0 = time.perf_counter()
    pin_fr = V01C.process_frame(rs, img, lbl, p, grid_s, image_id="syn0", seq_id="s0")[0]
    thr_s = [-1.0, t_star]
    pin_1 = _stub_score(rs, it0, {}, 1.0, thr_s)[0]
    pin_X = _stub_score(rs, it0, {}, 2.0, thr_s)[0]
    pin_fr1 = _rename(pin_fr, "syn1")
    pin_fr1["arms"]["voi_K41"]["seg"][ops_s["voi_K41"][0]]["fp"][0] += 1
    info["2b_stub_pins_s"] = round(time.perf_counter() - t0, 1)
    frames, gates, failed = run_frames(rs, [it0, it1], {}, p, ops_s, {"syn0": pin_fr, "syn1": pin_fr1},
                                       {"syn0": pin_1, "syn1": _rename(pin_1, "syn1")},
                                       {"syn0": pin_X, "syn1": _rename(pin_X, "syn1")}, t_star, log=lambda s: None,
                                       score_fn=_stub_score, load_fn=_stub_load, t_index_1=1)
    c0 = frames[0]["counts"] if frames else {}
    neg = lbl == 0
    checks["2b_stub_end_to_end"] = bool(
        failed == 2 and len(frames) == 1 and len(gates) == 2 and gates_ok(gates[:1]) and not gates_ok(gates)
        and gates[1]["a"]["arms_mismatch"] == ["voi_K41"] and gates[1]["a"]["frame_mismatch"] == []
        and gates[1]["1"]["equal"] and gates[1]["X"]["equal"] and gates[1]["lbl"]
        and sorted(flatten(c0)) == count_keys() and c0["S5"]["n_neg"] == int(neg.sum())
        and all(sum(v["n"] for v in c0["arms"][a]["S2"].values()) == int(neg.sum()) for a in ARMS)
        and c0["base"]["sum_w"] == sum(pin_1["seg"][1]["fp"])
        and all(sum(c0["arms"][a]["S1"].values()) == sum(pin_fr["arms"][a]["seg"][ops_s[a][0]]["fp"]) for a in ARMS))
    info["2b_stub_frame_wall_s"] = frames[0]["wall_ms"] / 1e3 if frames else None
    info["2b_stub_S1_sum"] = {a: sum(c0["arms"][a]["S1"].values()) for a in ARMS} if c0 else None

    # --- header / shard round trip / checks / blind Forge upload and negative attempt (ForgeRun disabled) ---
    code = {f: sha256_file(WS / f) for f in CODE_FILES}
    pl2 = {**pl, "shards": [["syn0"]] + pl["shards"][1:]}
    kw = {"worker_queue_job": "j", "vram_peak_alloc_gib": 5.0, "vram_peak_reserved_gib": 6.0, "wall_s": 1.0}
    hd = make_header(pl2, 0, ops, p, t_star, gates[:1], True, code, "0" * 40, False, **kw)
    checks["2b_header_all_ok_rules"] = (hd["all_ok"] is True
                                        and make_header(pl2, 0, ops, p, t_star, gates, True, code, "0" * 40, False)[
                                            "all_ok"] is False
                                        and make_header(pl2, 0, ops, p, t_star, [], True, code, "0" * 40, False)[
                                            "all_ok"] is False
                                        and make_header(pl2, 0, ops, p, t_star, gates[:1], False, code, "0" * 40,
                                                        False)["all_ok"] is False)
    prov = Provenance(git_sha="0" * 40, git_dirty=False, ckpt_sha256="c" * 64, manifest_sha256=V01C.MANIFEST_SHA256,
                      eval_sha="e" * 64, hashes_verified=True)
    dirty_prov = Provenance(**{**prov.as_config(), "git_dirty": True, "hash_problems": ()})
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        sp = tdp / "shard.json.gz"
        sha = write_shard(sp, hd, frames)
        back = read_shard(sp)
        bneg = copy.deepcopy(back)
        bneg["records"][0]["counts"]["S5"]["n_neg"] = -1
        bmiss = copy.deepcopy(back)
        del bmiss["records"][0]["counts"]["arms"]["band"]["S3"]
        checks["2b_shard_roundtrip_checks"] = (sha == sha256_file(sp) and check_shard(back, ["syn0"])["all_ok"]
                                               and not check_shard(back, ["x"])["coverage_ok"]
                                               and not check_shard(bneg, ["syn0"])["integrity_ok"]
                                               and not check_shard(bmiss, ["syn0"])["integrity_ok"]
                                               and not check_shard({**back, "gates_ok": False}, ["syn0"])["header_ok"])
        m = shard_metrics(back)
        info["2b_summary_keys"] = sorted(m)
        checks["2b_blind_summary"] = (V01C.blind_ok(list(m)) and not V01C.blind_ok(["fp_gX"])
                                      and not V01C.blind_ok(["S1_coarse_fp"]))

        def _run(fn: Callable[[], Any]) -> str:
            try:
                fn()
                return "ok"
            except ContractError as e:
                info.setdefault("2b_contract_errors", []).append(str(e)[:200])
                return "contract"
            except RuntimeError:
                return "guard"

        def _up(s: Mapping[str, Any], pv: Any, neg_: str | None = None) -> str:
            return _run(lambda: forge_upload(s, sp, sha, pv, task="selftest", agent="claude", mode="disabled",
                                             negative_reason=neg_, run_dir=tdp / "wb"))

        cfg = forge_config(back, sha)
        checks["2b_forge_upload_end_to_end"] = (_up(back, prov) == "ok" and _up(back, prov, "checks failed") == "ok"
                                                and "manifest_sha256" not in cfg and "seed" not in cfg
                                                and cfg["worker_manifest_sha256"] == V01C.MANIFEST_SHA256)
        checks["2b_forge_guards"] = (_up({**back, "worker_git_dirty": True}, prov) == "guard"
                                     and _up({**back, "manifest_sha256": "x" * 64}, prov) == "guard"
                                     and _up(back, dirty_prov) == "guard")
        ab = {"aborted_after": 1, "aborted_in": "gate", "gates": gates[1]}
        ai = abort_info(json.loads(json.dumps(ab)), 2)
        checks["2b_forge_negative_end_to_end"] = (
            ai == {"aborted_after": 1.0, "worker_rc": 2.0, "gate_a_ok": 0.0, "gate_1_ok": 1.0, "gate_X_ok": 1.0,
                   "lbl_ok": 1.0}
            and _run(lambda: forge_negative("parity gate failed", ai, prov, task="selftest-neg", agent="claude",
                                            mode="disabled", run_dir=tdp / "wbn")) == "ok"
            and _run(lambda: forge_negative("x", ai, dirty_prov, task="t", agent="claude", mode="disabled",
                                            run_dir=tdp / "wbn2")) == "guard"
            and _run(lambda: forge_negative("x", {"f1_mean": 0.5}, prov, task="t", agent="claude", mode="disabled",
                                            run_dir=tdp / "wbn3")) == "guard")
    est = [(len(s) * SEC_PER_FRAME_EST + LOAD_SEC_EST) * TIMEOUT_MARGIN / 60 for s in pl["shards"]]
    info["timeout_min_est"] = [round(e) for e in est]
    checks["2b_timeout_360_covers_plan"] = max(est) <= 360.0


def _self_test_4(checks: dict[str, bool], info: dict[str, Any], frames: Sequence[Mapping[str, Any]],
                 seqs: Sequence[str], arms: Sequence[str]) -> None:
    """Step 4: pins = files = worker JSONs; ``load_pinned`` on the real pins (integrity only: keys, order, provenance;
    no count is summed) + refusals (pins, worker JSON, file bytes, headers); the analyze path end to end on the
    synthetic counts of 2a (ForgeRun disabled) + guards. No statistic of a DEV-real frame is computed here."""
    import shutil

    from roadobs.frame_records import read_shard, write_shard
    from roadobs.tracking import ContractError, Provenance

    d = WS / OUT_DIR / TAG
    checks["4_pins_eq_files_workers"] = sorted(DIAG_SHA256) == list(range(NUM_SHARDS)) and all(
        s is not None and sha256_file(d / f"shard-{k:02d}of04.json.gz") == s
        and json.loads((d / f"worker-{k:02d}of04.json").read_text(encoding="utf-8"))["shard_sha256"] == s
        for k, s in DIAG_SHA256.items())
    _raw, items = V01C.load_manifest()
    seq_of = {it["image_id"]: it["seq_id"] for it in items}
    order = [i for s in V01C.plan_from_items(items)["shards"] for i in s]
    c_, s_, inp = load_pinned()
    checks["4_load_pinned_real"] = (
        len(c_) == len(s_) == N_FRAMES_REAL == len(items) == inp["n_manifest"] and len(set(s_)) == N_SEQ_REAL
        and s_ == [seq_of[i] for i in order]
        and [v["shard_sha256"] for v in inp["shards"].values()] == list(DIAG_SHA256.values())
        and [v["queue_job"] for v in inp["shards"].values()] == [DIAG_JOB.format(k=k) for k in range(NUM_SHARDS)]
        and inp["worker_code_sha256"]["scripts/method_diag_fp_z2.py"] == DIAG_WORKER_SHA256
        and all(sorted(flatten(c)) == count_keys() for c in c_))
    del c_, s_

    def refused(fn: Callable[[], Any]) -> bool:
        return _raises(fn, RuntimeError)

    rf: dict[str, bool] = {f"pin_{k}_mutated": refused(lambda k=k: load_pinned({**DIAG_SHA256, k: "f" * 64}))
                           for k in range(NUM_SHARDS)}
    rf["pin_3_none"] = refused(lambda: load_pinned({**DIAG_SHA256, 3: None}))
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for f in d.iterdir():
            shutil.copy2(f, tdp / f.name)
        rf["copy_loads"] = not refused(lambda: load_pinned(d=tdp))
        w1 = tdp / "worker-01of04.json"
        wd = json.loads(w1.read_text(encoding="utf-8"))
        for name, over in (("worker_sha", {"shard_sha256": "0" * 64}), ("worker_dirty", {"worker_git_dirty": True}),
                           ("worker_n_frames", {"n_frames": 56})):
            w1.write_text(json.dumps({**wd, **over}), encoding="utf-8")
            rf[name] = refused(lambda: load_pinned(d=tdp))
        w1.write_text(json.dumps(wd), encoding="utf-8")
        s2 = tdp / "shard-02of04.json.gz"
        orig2 = s2.read_bytes()
        s2.write_bytes(orig2 + b"\0")
        rf["file_bytes"] = refused(lambda: load_pinned(d=tdp))
        s2.write_bytes(orig2)
        sh0 = read_shard(tdp / "shard-00of04.json.gz")
        hdr0 = {k: v for k, v in sh0.items() if k not in ("format", "records")}
        w0p = tdp / "worker-00of04.json"
        w0 = json.loads(w0p.read_text(encoding="utf-8"))
        cs = {**hdr0["code_sha256"], "scripts/method_diag_fp_z2.py": "a" * 64}
        recs_bad_seq = [{**r, "seq_id": "x"} if i == 0 else r for i, r in enumerate(sh0["records"])]
        for name, hdr, recs in (("hdr_queue_job", {**hdr0, "worker_queue_job": "P1-other"}, sh0["records"]),
                                ("hdr_worker_code", {**hdr0, "code_sha256": cs}, sh0["records"]),
                                ("hdr_arm_pin", {**hdr0, "pins": {**hdr0["pins"], "arms_shard": "b" * 64}},
                                 sh0["records"]),
                                ("rec_seq_id", hdr0, recs_bad_seq)):
            sha = write_shard(tdp / "shard-00of04.json.gz", hdr, recs)
            w0p.write_text(json.dumps({**w0, "shard_sha256": sha}), encoding="utf-8")
            rf[name] = refused(lambda sha=sha: load_pinned({**DIAG_SHA256, 0: sha}, d=tdp))
        same = write_shard(tdp / "shard-00of04.json.gz", hdr0, sh0["records"])
        rf["rewrite_identical"] = same == DIAG_SHA256[0]
        del sh0
    info["4_refusals"] = rf
    checks["4_load_refusals"] = all(rf.values()) and len(rf) == 15

    # --- the analyze path end to end on the 2a synthetic counts (no DEV-real count enters) ---
    inp_syn = {"shards": {}, "worker_code_sha256": {}, "plan_sha256": "p" * 64,
               "manifest_sha256": V01C.MANIFEST_SHA256, "n_manifest": len(frames), "t_eq_ops": {}}
    nsq = len(dict.fromkeys(seqs))
    out = build_result(frames, seqs, inp_syn, git_sha="0" * 40, git_dirty=False, arms=arms, n_boot=300, n_seq=nsq)
    ref = analyze_frames(frames, seqs, arms, 300)
    checks["4_build_result_eq_analyze_frames"] = all(
        json.dumps(out[k], allow_nan=True, sort_keys=True) == json.dumps(ref[k], allow_nan=True, sort_keys=True)
        for k in ref) and out["sanity"] == {"n_frames": True, "n_sequences": True, "arms": True}
    checks["4_build_result_sanity_refuses"] = (
        refused(lambda: build_result(frames, seqs, inp_syn, git_sha="0", git_dirty=False, arms=arms, n_boot=20,
                                     n_seq=nsq + 1))
        and refused(lambda: build_result(frames, seqs, {**inp_syn, "n_manifest": len(frames) + 1}, git_sha="0",
                                         git_dirty=False, arms=arms, n_boot=20, n_seq=nsq)))
    checks["4_gate_analyze"] = (_raises(lambda: gate_analyze("disabled", False), SystemExit)
                                and refused(lambda: gate_analyze("online", True))
                                and refused(lambda: gate_analyze("offline", None))
                                and gate_analyze("online", False) is None and gate_analyze("offline", False) is None)
    raw = analysis_metrics(out)
    n_keys = 3 + len(arms) * (5 * 4 + 5 * 2 * 3 + 2 * 3 + 3 + 3 * 3 + 1 + 2) + 2 * 3 + 3
    fm, nk, ik = forge_scalars({"a": 1.0, "b": math.inf, "c": math.nan, "d": -math.inf})
    checks["4_metrics_keys_and_scalars"] = (
        len(raw) == n_keys and all(isinstance(v, float) for v in raw.values())
        and fm["a"] == 1.0 and math.isnan(fm["b"]) and math.isnan(fm["d"]) and nk == ["b", "c", "d"]
        and ik == ["b", "d"])
    info["4_metrics_n"] = len(raw)
    prov = Provenance(git_sha="0" * 40, git_dirty=False, ckpt_sha256="c" * 64, manifest_sha256=V01C.MANIFEST_SHA256,
                      eval_sha="e" * 64, hashes_verified=True)
    dirty_prov = Provenance(**{**prov.as_config(), "git_dirty": True, "hash_problems": ()})
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        op = tdp / "res.json"
        op.write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n", encoding="utf-8")
        back = json.loads(op.read_text(encoding="utf-8"))
        rt = json.dumps(back, allow_nan=True, sort_keys=True) == json.dumps(out, allow_nan=True, sort_keys=True)

        def _up(o: Mapping[str, Any], pv: Any) -> str:
            try:
                analysis_upload(o, op, pv, agent="claude", mode="disabled", run_dir=tdp / "wb")
                return "ok"
            except ContractError as e:
                info.setdefault("4_contract_errors", []).append(str(e)[:200])
                return "contract"
            except RuntimeError:
                return "guard"

        checks["4_analysis_upload_end_to_end"] = rt and _up(back, prov) == "ok"
        checks["4_analysis_upload_guards"] = (
            _up(back, dirty_prov) == "guard" and _up({**back, "git_dirty": True}, prov) == "guard"
            and _up({**back, "inputs": {**back["inputs"], "manifest_sha256": "x" * 64}}, prov) == "guard"
            and _up(back, Provenance(**{**prov.as_config(), "manifest_sha256": "y" * 64, "hash_problems": ()}))
            == "guard")


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("self-test")
    p = sub.add_parser("analyze")
    p.add_argument("--agent", default="claude")
    p.add_argument("--mode", default="online", choices=("online", "offline"))     # never an invisible 'disabled' run
    p = sub.add_parser("shard")
    p.add_argument("--shard", type=int, required=True, choices=range(NUM_SHARDS))
    p.add_argument("--agent", default="claude")
    p.add_argument("--mode", default="online", choices=("online", "offline"))     # never an invisible 'disabled' run
    p.add_argument("--upload-only", action="store_true")
    p = sub.add_parser("worker")
    p.add_argument("--shard", type=int, required=True, choices=range(NUM_SHARDS))
    p.add_argument("--worker-out", type=Path, required=True)
    sub.add_parser("plan")
    args = ap.parse_args()
    if args.cmd == "self-test":
        res = self_test()
        print(json.dumps(res, indent=1, default=float))
        return 0 if res["ok"] else 1
    if args.cmd == "plan":
        _raw, items = V01C.load_manifest()
        pl = V01C.plan_from_items(items)
        print(json.dumps({"plan_sha256": pl["plan_sha256"], "shards": [
            {"n": len(s), "est_min": round((len(s) * SEC_PER_FRAME_EST + LOAD_SEC_EST) / 60),
             "timeout_min": round((len(s) * SEC_PER_FRAME_EST + LOAD_SEC_EST) * TIMEOUT_MARGIN / 60)}
            for s in pl["shards"]]}, indent=1))
        return 0
    if args.cmd == "worker":
        return worker(args)
    if args.cmd == "shard":
        return shard(args)
    return cmd_analyze(args)


if __name__ == "__main__":
    raise SystemExit(main())
