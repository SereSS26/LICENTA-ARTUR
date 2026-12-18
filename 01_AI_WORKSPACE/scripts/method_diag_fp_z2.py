#!/usr/bin/env python3
"""METHOD / AMD-METHOD-DIAG-01: pre-declared diagnostic of the FP source at ``z = 2`` on DEV-real (informative).

Step 2a of the amendment (this commit): the per-frame statistics core, the CPU ``analyze`` of the per-frame integer
counts and the ``self-test`` (synthetic frames at a reduced geometry + code mutations). 0 DEV-real frames, 0 GPU.
Step 2b (next commit, before any job): the GPU ``shard`` / ``worker`` subcommands, i.e. the pinned per-frame path
(``method_v01c_arms.process_frame`` for the 11 arms, ``g2_d1_oracle_resolution._score_frame`` for ``s_1`` / ``s_X``),
the parity gates P-a / P-1 / P-X and the Forge upload. They only feed ``frame_counts`` below.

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
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

import numpy as np  # noqa: E402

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
        r["S6"] = {"frag_ratio": {**fr, "label": ratio_label(fr["est"], fr["lo"])},
                   "fp_pix_ratio": {**px, "label": ratio_label(px["est"], px["lo"])},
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


def cmd_analyze(args: argparse.Namespace) -> int:
    raise SystemExit("analyze needs the pinned DIAG-01 shards (step 4 of AMD-METHOD-DIAG-01); not pinned yet")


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
    info["total_s"] = round(time.perf_counter() - t_all, 1)
    faulthandler.cancel_dump_traceback_later()
    checks = {k: bool(v) for k, v in checks.items()}
    return {"ok": all(checks.values()), "n_pass": int(sum(checks.values())), "n_checks": len(checks),
            "checks": checks, "info": info}


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("self-test")
    sub.add_parser("analyze")
    args = ap.parse_args()
    if args.cmd == "self-test":
        res = self_test()
        print(json.dumps(res, indent=1, default=float))
        return 0 if res["ok"] else 1
    return cmd_analyze(args)


if __name__ == "__main__":
    raise SystemExit(main())
