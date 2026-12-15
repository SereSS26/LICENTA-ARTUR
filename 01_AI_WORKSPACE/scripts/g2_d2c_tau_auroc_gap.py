#!/usr/bin/env python3
"""G2 / D2c: residual ranking gap (pixel AUROC) between the smallest and the largest token-footprint bin at z = 2.

PREREG §D2c: "AUROC gap >= 0.05 between the bin with minimal tau and the bin with maximal tau after zoom z = 2 ->
candidate for Phase B (FiLM), blocked until G3." This script fixes the parts PREREG leaves open. They were written
down and committed BEFORE this script was run on real data (see the git history and AMD-PREREG-D2-02):

* **Data.** Stored D1 records of the exhaustive-on-ROI zoom ``z = 2`` (tag ``z2-roi``, 4 shards, clean git) on
  ``manifests/laf_train_g2_stride5_229.json``. ``z = 1`` (``z1-roi``, D0-parity checked) is a secondary comparison
  (gap before zoom), never part of the verdict.
* **Token footprint.** ``tau(v; z) = z^2 * area_px / 14^2`` (DINOv2 ViT-B/14 tokens covered by GT component ``v`` at
  zoom ``z``; at ``z = 1`` LaF frames are windowed at native resolution). tau bins = the official GT-area bins of
  ``eval/smiyc_wrapper.AREA_BINS`` mapped through ``tau`` (at fixed ``z`` binning by tau == binning by area).
  **Primary extreme bins:** tau_min = area ``[50, 256)`` px (tau in [1.02, 5.22) at z = 2), tau_max = area
  ``[4096, inf)`` (tau >= 83.6). Components < 50 px are not in the population (as in D0 / D1).
* **Positives per bin: "pure" frames.** Records keep the official per-frame percentile histogram ``bc`` (positives
  and negatives share its bin edges), not per-component score histograms (AGENTS.md §1.3: no maps on disk). A frame
  enters bin ``b`` iff it has positives, every official GT instance of the frame lies in ``b`` and the instances
  account for all positive pixels (``sum(size_gt) == n_pos``, i.e. no component < 10 px that the official
  instancer drops). Its ``tp_rel`` is then exactly the positive-pixel histogram of bin ``b`` objects.
* **Negatives.** All inlier road pixels (``label == 0`` in the ROI) of all 229 frames, pooled (common negative set
  for every bin, so the gap measures the positives only).
* **Statistic.** Per pure frame ``f``: ``AUROC_f = P(s_pos > s_neg) + 0.5 P(s_pos == s_neg)`` (Mann-Whitney with
  ties, positives of ``f`` vs pooled negatives). Bin value = **mean over its pure frames** (each frame / object
  group counts once; pixel-pooled AUROC per bin is reported as secondary). ``gap = A(tau_max) - A(tau_min)``;
  the verdict uses ``|gap|`` (PREREG speaks of a gap, either sign; the sign is reported).
* **Exactness.** Scores are float16 (``make_record`` casts like ``Evaluation.save_output``), so a half-open
  histogram bin ``[d_{k+1}, d_k)`` holds float16 values in the closed range ``[ceil16(d_{k+1}), below16(d_k)]``.
  For a pair of bins the pair score is known exactly when the ranges are disjoint (or both are the same single
  value), otherwise bounded in {0, 0.5} / {0.5, 1}. This gives exact bounds ``[lo, hi]`` on every AUROC (self-tested
  against direct counting on synthetic frames through the real ``make_record``); ``mid = (lo + hi) / 2`` (= the
  usual "ties within a bin count 1/2" estimate) is reported but never decides.
* **Sample rule.** Each extreme bin needs >= 10 pure frames from >= 5 sequences. If not, the pre-declared fallback
  is tau_min = area ``[50, 1024)``, tau_max = area ``[1024, inf)`` (the D0 "small" population vs the rest). If the
  fallback also fails: ``INSUFFICIENT`` (a z = 2 GPU re-run storing per-component histograms is then required).
* **Verdict on the bounds of |gap| (both ends must agree):** ``FILM_CANDIDATE`` if ``|gap|_lo >= 0.05``;
  ``NO_RESIDUAL_GAP`` if ``|gap|_hi < 0.05``; otherwise ``UNDETERMINED`` (exact re-run required before any decision).
* **Uncertainty (sensitivity only).** Paired sequence-block bootstrap, 2000 replicates, seed 0
  (``roadobs.d1_analysis.block_weights``, same replicates as ``eval/smiyc_wrapper.paired_block_bootstrap``),
  resampling positives and the pooled negatives together; percentile 95% CI of ``gap_lo`` / ``gap_mid`` /
  ``gap_hi`` and the fraction of replicates per verdict.
* **Secondary (no verdict):** pixel-pooled bin AUROC; within-frame negatives; every area bin (tau curve); the same
  statistic at ``z = 1`` and the paired change of the gap ``z = 1 -> z = 2``; pooled all-frame AUROC bounds next
  to the official binned ``area_ROC``.

CPU only, no model, no GPU. Forge run: stage ``g2``, tags ``diagnostic:D2c``, ``d2c_verdict:<V>``.
``self-test`` (also run at the start of ``analyze``, which aborts on failure).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

import numpy as np  # noqa: E402

TAG_Z2, TAG_Z1 = "z2-roi", "z1-roi"
PATCH = 14
GAP_CUT = 0.05
N_MIN_FRAMES, N_MIN_SEQ = 10, 5
# name -> (area_lo inclusive, area_hi exclusive), native pixels
PRIMARY = {"tau_min": (50.0, 256.0), "tau_max": (4096.0, math.inf)}
FALLBACK = {"tau_min": (50.0, 1024.0), "tau_max": (1024.0, math.inf)}
VERDICTS = ("FILM_CANDIDATE", "NO_RESIDUAL_GAP", "UNDETERMINED")


# --------------------------------------------------------------------------------------
# float16 value ranges of the official histogram bins
# --------------------------------------------------------------------------------------
def _f16(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return np.asarray(x, dtype=np.float64).astype(np.float16)


def ceil16(x: np.ndarray) -> np.ndarray:
    """Smallest float16 value >= x (as float64)."""
    x = np.asarray(x, dtype=np.float64)
    h = _f16(x)
    h = np.where(h.astype(np.float64) < x, np.nextafter(h, np.float16(np.inf)), h)
    return h.astype(np.float64)


def floor16(x: np.ndarray) -> np.ndarray:
    """Largest float16 value <= x (as float64)."""
    x = np.asarray(x, dtype=np.float64)
    h = _f16(x)
    h = np.where(h.astype(np.float64) > x, np.nextafter(h, np.float16(-np.inf)), h)
    return h.astype(np.float64)


def below16(x: np.ndarray) -> np.ndarray:
    """Largest float16 value < x (as float64)."""
    x = np.asarray(x, dtype=np.float64)
    f = floor16(x)
    h = f.astype(np.float16)
    h = np.where(f == x, np.nextafter(h, np.float16(-np.inf)), h)
    return h.astype(np.float64)


def bin_ranges(bc: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(L, U, tp, fp)``: closed float16 value range ``[L_k, U_k]`` of every stored bin and its counts.

    ``bin_edges`` / ``tp_rel`` / ``fp_rel`` are reversed (descending edges ``d_0 > ... > d_n``); bin ``k`` is
    ``[d_{k+1}, d_k)``, except ``k = 0`` which is closed above (np.histogram's last bin).
    """
    d = np.asarray(bc["bin_edges"], dtype=np.float64)
    tp = np.asarray(bc["tp_rel"], dtype=np.int64)
    fp = np.asarray(bc["fp_rel"], dtype=np.int64)
    if d.size != tp.size + 1 or tp.size != fp.size or np.any(np.diff(d) >= 0):
        raise ValueError("bin_edges must be strictly descending with len(tp_rel) + 1 == len(fp_rel) + 1 entries")
    lo = ceil16(d[1:])
    hi = below16(d[:-1])
    hi[0] = floor16(d[:1])[0]
    empty = lo > hi
    if np.any((tp[empty] != 0) | (fp[empty] != 0)):
        raise AssertionError("a bin without any float16 value holds pixels (histogram semantics changed?)")
    if int(tp.sum()) != int(bc["num_pos"]) or int(fp.sum()) != int(bc["num_neg"]):
        raise AssertionError("histogram counts do not add up to num_pos / num_neg")
    return lo, hi, tp, fp


class NegSet:
    """Weighted negative value ranges, sorted for O(log n) pair-score bounds."""

    def __init__(self, L: np.ndarray, U: np.ndarray, w: np.ndarray):
        keep = w > 0
        L, U, w = L[keep], U[keep], w[keep]
        oU, oL = np.argsort(U, kind="stable"), np.argsort(L, kind="stable")
        self.sU, self.cU = U[oU], np.concatenate([[0], np.cumsum(w[oU])]).astype(np.int64)
        self.sL, self.cL = L[oL], np.concatenate([[0], np.cumsum(w[oL])]).astype(np.int64)
        self.n = int(w.sum())

    def twice_bounds(self, pL: np.ndarray, pU: np.ndarray, pw: np.ndarray) -> tuple[int, int]:
        """``(2 lo, 2 hi)`` of ``sum over (pos, neg) pairs of [p > n] + 0.5 [p == n]`` (integers).

        lo: a pair surely scores 1 if ``U_neg < L_pos``, at least 0.5 if ``U_neg == L_pos``;
        hi: a pair can score 1 only if ``L_neg < U_pos``, at most 0.5 if ``L_neg == U_pos``.
        """
        keep = pw > 0
        pL, pU, pw = pL[keep], pU[keep], pw[keep].astype(np.int64)
        lt = self.cU[np.searchsorted(self.sU, pL, side="left")]
        le = self.cU[np.searchsorted(self.sU, pL, side="right")]
        lt2 = self.cL[np.searchsorted(self.sL, pU, side="left")]
        le2 = self.cL[np.searchsorted(self.sL, pU, side="right")]
        return int((pw * (lt + le)).sum()), int((pw * (lt2 + le2)).sum())


# --------------------------------------------------------------------------------------
# pure frames and the per-frame pair-count matrices
# --------------------------------------------------------------------------------------
def frame_bin(rec: Mapping[str, Any], scheme: Mapping[str, tuple[float, float]]) -> str | None:
    """Name of the scheme bin that holds every GT instance of the frame, or ``None`` (not pure / no positives)."""
    sizes = [int(s) for s in rec["size_gt"]]
    if int(rec["n_pos"]) == 0 or not sizes or sum(sizes) != int(rec["n_pos"]):
        return None
    for name, (lo, hi) in scheme.items():
        if all(lo <= s < hi for s in sizes):
            return name
    return None


def pair_matrix(records: Sequence[Mapping[str, Any]], pos_idx: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """``(LO2, HI2)``: ``[len(pos_idx), n_frames]`` int64, twice the pair-score bounds of the positives of frame
    ``pos_idx[i]`` against the negatives of frame ``g``."""
    rng = [bin_ranges(r["bc"]) for r in records]
    negs = [NegSet(L, U, fp) for (L, U, _, fp) in rng]
    lo2 = np.zeros((len(pos_idx), len(records)), dtype=np.int64)
    hi2 = np.zeros_like(lo2)
    for i, f in enumerate(pos_idx):
        L, U, tp, _ = rng[f]
        for g, ng in enumerate(negs):
            lo2[i, g], hi2[i, g] = ng.twice_bounds(L, U, tp)
    return lo2, hi2


def auroc_frames(lo2: np.ndarray, hi2: np.ndarray, n_pos: np.ndarray, n_neg: np.ndarray,
                 w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per positive frame AUROC bounds vs the pooled (optionally bootstrap-weighted) negatives.
    ``w``: ``[R, n_frames]`` frame weights; returns ``[R, n_pos_frames]`` (``R = 1`` without weights)."""
    w = np.ones((1, lo2.shape[1])) if w is None else w
    den = (w @ n_neg.astype(np.float64))[:, None] * 2.0 * n_pos[None, :].astype(np.float64)
    return (w @ lo2.T.astype(np.float64)) / den, (w @ hi2.T.astype(np.float64)) / den


def macro(a: np.ndarray, members: np.ndarray, w_pos: np.ndarray) -> np.ndarray:
    """Weighted mean over member positive frames; ``a``: [R, P], ``members``: bool [P], ``w_pos``: [R, P]."""
    ww = w_pos[:, members]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ww * a[:, members]).sum(axis=1) / ww.sum(axis=1)


def abs_gap_bounds(g_lo: float, g_hi: float) -> tuple[float, float]:
    if g_lo > 0:
        return g_lo, g_hi
    if g_hi < 0:
        return -g_hi, -g_lo
    return 0.0, max(-g_lo, g_hi)


def verdict(abs_lo: float, abs_hi: float) -> str:
    if not (math.isfinite(abs_lo) and math.isfinite(abs_hi)):
        return "UNDETERMINED"
    if abs_lo >= GAP_CUT:
        return "FILM_CANDIDATE"
    if abs_hi < GAP_CUT:
        return "NO_RESIDUAL_GAP"
    return "UNDETERMINED"


def choose_scheme(records: Sequence[Mapping[str, Any]]) -> tuple[str, dict[str, tuple[float, float]], dict]:
    """Pre-declared sample rule: primary bins, else fallback bins, else INSUFFICIENT (``scheme`` = {})."""
    report = {}
    for name, scheme in (("primary", PRIMARY), ("fallback", FALLBACK)):
        cnt = {}
        for b in scheme:
            fr = [r for r in records if frame_bin(r, scheme) == b]
            cnt[b] = {"n_frames": len(fr), "n_seq": len({r["seq_id"] for r in fr})}
        report[name] = cnt
        if all(c["n_frames"] >= N_MIN_FRAMES and c["n_seq"] >= N_MIN_SEQ for c in cnt.values()):
            return name, dict(scheme), report
    return "insufficient", {}, report


def gap_stats(lo2: np.ndarray, hi2: np.ndarray, pos_idx: Sequence[int], records: Sequence[Mapping[str, Any]],
              scheme: Mapping[str, tuple[float, float]], w: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Bin AUROC bounds (macro over pure frames) and gap bounds; arrays over replicates."""
    n_pos = np.asarray([records[f]["n_pos"] for f in pos_idx], dtype=np.int64)
    n_neg = np.asarray([r["bc"]["num_neg"] for r in records], dtype=np.int64)
    a_lo, a_hi = auroc_frames(lo2, hi2, n_pos, n_neg, w)
    w_pos = np.ones_like(a_lo) if w is None else w[:, list(pos_idx)]
    out = {}
    for b in ("tau_min", "tau_max"):
        m = np.asarray([frame_bin(records[f], scheme) == b for f in pos_idx])
        out[f"{b}_lo"], out[f"{b}_hi"] = macro(a_lo, m, w_pos), macro(a_hi, m, w_pos)
    out["gap_lo"] = out["tau_max_lo"] - out["tau_min_hi"]
    out["gap_hi"] = out["tau_max_hi"] - out["tau_min_lo"]
    out["gap_mid"] = 0.5 * (out["gap_lo"] + out["gap_hi"])
    return out


# --------------------------------------------------------------------------------------
# self-test (synthetic frames through the real make_record)
# --------------------------------------------------------------------------------------
def _exact_twice(pos: np.ndarray, neg: np.ndarray) -> int:
    s = np.sort(neg)
    return int((np.searchsorted(s, pos, side="left") + np.searchsorted(s, pos, side="right")).sum())


def _syn_label(h: int, w: int, comps: Sequence[tuple[int, int, int, int]]) -> np.ndarray:
    lbl = np.zeros((h, w), dtype=np.uint8)
    lbl[: h // 8] = 255
    for (y, x, hh, ww) in comps:
        lbl[y: y + hh, x: x + ww] = 1
    return lbl


def self_test(seed: int = 0) -> dict[str, Any]:
    from scipy import ndimage

    from roadobs.frame_records import make_record

    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    # (1) float16 helpers vs brute force on the float16 grid
    grid = np.arange(65536, dtype=np.uint32).astype(np.uint16).view(np.float16).astype(np.float64)
    grid = np.unique(grid[np.isfinite(grid)])
    xs = np.concatenate([rng.uniform(-30, 30, 4000), grid[rng.integers(0, grid.size, 1000)]])
    c16, f16, b16 = ceil16(xs), floor16(xs), below16(xs)
    ok16 = 0
    for x, c, f, b in zip(xs, c16, f16, b16):
        ok16 += int(c == grid[np.searchsorted(grid, x, side="left")]
                    and f == grid[np.searchsorted(grid, x, side="right") - 1]
                    and b == grid[np.searchsorted(grid, x, side="left") - 1])
    out["f16_helpers"] = {"n": int(xs.size), "ok": ok16}
    # (2) synthetic frames: components in several area bins, ties, a coarse-valued frame, a sub-10 px component
    h, w = 120, 240
    specs = [
        ("one_small", [(40, 20, 10, 10)], "normal"),                       # 100 px  -> tau_min
        ("two_small", [(40, 20, 10, 10), (70, 150, 12, 15)], "normal"),     # 100 + 180
        ("one_large", [(30, 60, 50, 100)], "normal"),                       # 5000    -> tau_max
        ("mixed", [(40, 20, 10, 10), (30, 100, 50, 100)], "normal"),        # 100 + 5000 -> not pure
        ("tiny_extra", [(40, 20, 10, 10), (90, 200, 2, 3)], "normal"),      # 100 + 6 px (< 10) -> not pure
        ("mid_1500", [(50, 50, 30, 50)], "coarse"),                         # 1500 -> fallback tau_max only
        ("mid_600", [(50, 50, 20, 30)], "coarse"),                          # 600  -> fallback tau_min only
        ("no_pos", [], "normal"),
        ("large_coarse", [(20, 20, 60, 90)], "coarse"),                     # 5400, few distinct values
        ("sep_large", [(30, 60, 50, 100)], "separable"),                    # positives above every negative
    ]
    recs, raw = [], []
    for k, (name, comps, kind) in enumerate(specs):
        lbl = _syn_label(h, w, comps)
        if kind == "separable":
            score = rng.normal(-6.0, 1.0, size=(h, w)).astype(np.float32)
            score[lbl == 1] = rng.uniform(3.0, 5.0, size=int((lbl == 1).sum())).astype(np.float32)
        elif kind == "coarse":
            score = rng.integers(-8, 1, size=(h, w)).astype(np.float32) * 0.5
            score[lbl == 1] += rng.integers(0, 6, size=int((lbl == 1).sum())).astype(np.float32) * 0.5
        else:
            score = rng.normal(-6.0, 1.5, size=(h, w)).astype(np.float32)
            score[lbl == 1] += rng.uniform(1.0, 5.0)
            score[rng.random((h, w)) < 0.02] = -4.5                          # exact ties across frames
        rec = make_record(score, lbl, [-4.5], image_id=f"syn{k}_{name}", seq_id=f"s{k % 3}", exact_ap=False)
        recs.append(rec)
        s16 = score.astype(np.float16).astype(np.float64)
        raw.append((s16[lbl == 1], s16[lbl == 0]))
        # official GT instances == 8-connected label components >= 10 px
        cc, n = ndimage.label(lbl == 1, structure=np.ones((3, 3)))
        sizes = sorted(int((cc == i).sum()) for i in range(1, n + 1) if (cc == i).sum() >= 10)
        if sorted(int(s) for s in rec["size_gt"]) != sizes:
            raise AssertionError(f"{name}: size_gt {rec['size_gt']} != components {sizes}")
    # (2a) histogram semantics: values assigned to [L_k, U_k] reproduce tp_rel / fp_rel exactly
    n_sem = 0
    for rec, (pos, neg) in zip(recs, raw):
        L, U, tp, fp = bin_ranges(rec["bc"])
        for vals, cnt in ((pos, tp), (neg, fp)):
            got = np.asarray([np.count_nonzero((vals >= a) & (vals <= b)) for a, b in zip(L, U)], dtype=np.int64)
            n_sem += int(np.array_equal(got, cnt))
    out["hist_semantics"] = {"n": 2 * len(recs), "ok": n_sem}
    # (2b) pair bounds contain the direct count, for every (positives f, negatives g) pair
    pos_idx = [i for i, r in enumerate(recs) if r["n_pos"] > 0]
    lo2, hi2 = pair_matrix(recs, pos_idx)
    # exactness where it is guaranteed: separable positives vs frames whose histogram top edge (vmax + eps) < 3
    n_pair, n_pair_ok, n_exact_sep, n_sep = 0, 0, 0, 0
    rel_w = []
    for i, f in enumerate(pos_idx):
        for g in range(len(recs)):
            ex = _exact_twice(raw[f][0], raw[g][1])
            n_pair += 1
            n_pair_ok += int(lo2[i, g] <= ex <= hi2[i, g])
            rel_w.append((hi2[i, g] - lo2[i, g]) / (2.0 * raw[f][0].size * raw[g][1].size))
            if specs[f][2] == "separable" and (specs[g][2] in ("separable", "coarse") or specs[g][0] == "no_pos"):
                n_sep += 1
                n_exact_sep += int(lo2[i, g] == ex == hi2[i, g] == 2 * raw[f][0].size * raw[g][1].size)
    out["pair_bounds"] = {"n": n_pair, "ok": n_pair_ok, "separable_pairs": n_sep, "separable_exact": n_exact_sep,
                          "max_auroc_width": float(max(rel_w)), "median_auroc_width": float(np.median(rel_w))}
    # (2c) pooled per-frame AUROC bounds contain the exact AUROC (sklearn-free Mann-Whitney with ties)
    allneg = np.concatenate([r[1] for r in raw])
    n_pos = np.asarray([recs[f]["n_pos"] for f in pos_idx])
    n_neg = np.asarray([r["bc"]["num_neg"] for r in recs])
    a_lo, a_hi = auroc_frames(lo2, hi2, n_pos, n_neg)
    n_auc_ok = 0
    for i, f in enumerate(pos_idx):
        ex = _exact_twice(raw[f][0], allneg) / (2.0 * raw[f][0].size * allneg.size)
        n_auc_ok += int(a_lo[0, i] - 1e-12 <= ex <= a_hi[0, i] + 1e-12)
    out["auroc_pooled"] = {"n": len(pos_idx), "ok": n_auc_ok,
                           "max_width": float(np.max(a_hi - a_lo))}
    # (2d) purity / bin assignment
    want_p = {"one_small": "tau_min", "two_small": "tau_min", "one_large": "tau_max", "mixed": None,
              "tiny_extra": None, "mid_1500": None, "mid_600": None, "no_pos": None, "large_coarse": "tau_max",
              "sep_large": "tau_max"}
    want_f = {"one_small": "tau_min", "two_small": "tau_min", "one_large": "tau_max", "mixed": None,
              "tiny_extra": None, "mid_1500": "tau_max", "mid_600": "tau_min", "no_pos": None,
              "large_coarse": "tau_max", "sep_large": "tau_max"}
    got_p = {s[0]: frame_bin(r, PRIMARY) for s, r in zip(specs, recs)}
    got_f = {s[0]: frame_bin(r, FALLBACK) for s, r in zip(specs, recs)}
    out["purity"] = {"primary_ok": got_p == want_p, "fallback_ok": got_f == want_f}
    # (2e) unit bootstrap weights reproduce the point estimate; gap bounds consistent with exact gap
    st1 = gap_stats(lo2, hi2, pos_idx, recs, PRIMARY)
    stw = gap_stats(lo2, hi2, pos_idx, recs, PRIMARY, np.ones((3, len(recs))))
    same = all(np.allclose(stw[k], st1[k][0], rtol=0, atol=1e-15) for k in st1)
    ex_bin = {}
    for b in ("tau_min", "tau_max"):
        fr = [f for f in pos_idx if frame_bin(recs[f], PRIMARY) == b]
        ex_bin[b] = float(np.mean([_exact_twice(raw[f][0], allneg) / (2.0 * raw[f][0].size * allneg.size)
                                   for f in fr]))
    ex_gap = ex_bin["tau_max"] - ex_bin["tau_min"]
    gap_ok = float(st1["gap_lo"][0]) - 1e-12 <= ex_gap <= float(st1["gap_hi"][0]) + 1e-12
    out["gap"] = {"unit_weights_same": bool(same), "exact_gap": ex_gap, "lo": float(st1["gap_lo"][0]),
                  "hi": float(st1["gap_hi"][0]), "ok": bool(gap_ok)}
    # (3) verdict / |gap| edges
    vt = {"0.05/0.2": verdict(*abs_gap_bounds(0.05, 0.2)), "0.049/0.2": verdict(*abs_gap_bounds(0.049, 0.2)),
          "-0.2/-0.06": verdict(*abs_gap_bounds(-0.2, -0.06)), "-0.01/0.049": verdict(*abs_gap_bounds(-0.01, 0.049)),
          "-0.06/0.01": verdict(*abs_gap_bounds(-0.06, 0.01)), "nan": verdict(math.nan, 0.0)}
    want_v = {"0.05/0.2": "FILM_CANDIDATE", "0.049/0.2": "UNDETERMINED", "-0.2/-0.06": "FILM_CANDIDATE",
              "-0.01/0.049": "NO_RESIDUAL_GAP", "-0.06/0.01": "UNDETERMINED", "nan": "UNDETERMINED"}
    out["verdicts"] = {"ok": vt == want_v, "got": vt}
    out["ok"] = bool(out["f16_helpers"]["ok"] == out["f16_helpers"]["n"]
                     and out["hist_semantics"]["ok"] == out["hist_semantics"]["n"]
                     and out["pair_bounds"]["ok"] == out["pair_bounds"]["n"]
                     and out["pair_bounds"]["separable_exact"] == out["pair_bounds"]["separable_pairs"] > 0
                     and out["auroc_pooled"]["ok"] == out["auroc_pooled"]["n"]
                     and out["purity"]["primary_ok"] and out["purity"]["fallback_ok"]
                     and out["gap"]["unit_weights_same"] and out["gap"]["ok"] and out["verdicts"]["ok"])
    return out


# --------------------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------------------
def _f(x: np.ndarray) -> float:
    return float(np.asarray(x).ravel()[0])


def cmd_analyze(args: argparse.Namespace) -> int:
    import g2_d1_oracle_resolution as d1
    import g2_d2b_fpr_drift as d2b
    import smiyc_wrapper as sw
    from roadobs import d1_analysis as da
    from roadobs.frame_records import pixel_metrics, sha256_file

    st = self_test()
    print(json.dumps({"self_test": {k: st[k] for k in ("ok", "pair_bounds", "auroc_pooled", "purity")}}), flush=True)
    if not st["ok"]:
        raise SystemExit("self-test failed")
    raw, items = d1.load_items(args.manifest)
    ids = [it["image_id"] for it in items]
    msha = sha256_file(d1.ws_path(args.manifest))
    out_dir = d1.ws_path(args.out_dir)
    shards, recs = {}, {}
    for tag in (TAG_Z2, TAG_Z1):
        shards[tag], recs[tag] = d2b.load_tag(out_dir, tag, ids, msha)
    z = {tag: float(shards[tag][0]["z"]) for tag in (TAG_Z2, TAG_Z1)}
    if z[TAG_Z2] != 2.0 or z[TAG_Z1] != 1.0:
        raise AssertionError(f"unexpected zoom factors {z}")
    for a, b in zip(recs[TAG_Z2], recs[TAG_Z1]):          # labels are scale-free (records at native resolution)
        if (a["image_id"], a["n_pos"], a["size_gt"], a["bc"]["num_neg"]) != (b["image_id"], b["n_pos"], b["size_gt"],
                                                                             b["bc"]["num_neg"]):
            raise AssertionError(f"{a['image_id']}: labels differ between {TAG_Z2} and {TAG_Z1}")
    R = recs[TAG_Z2]
    scheme_name, scheme, sample = choose_scheme(R)
    pos_idx = [i for i, r in enumerate(R) if int(r["n_pos"]) > 0]
    n_neg = np.asarray([r["bc"]["num_neg"] for r in R], dtype=np.int64)
    wts = da.block_weights([it["seq_id"] for it in items])
    mats = {tag: pair_matrix(recs[tag], pos_idx) for tag in (TAG_Z2, TAG_Z1)}

    res: dict[str, Any] = {"diagnostic": "D2c", "scheme": scheme_name, "sample_rule": sample,
                           "bins_area_px": {k: list(v) for k, v in scheme.items()},
                           "bins_tau_z2": {k: [z[TAG_Z2] ** 2 * v[0] / PATCH ** 2, z[TAG_Z2] ** 2 * v[1] / PATCH ** 2]
                                           for k, v in scheme.items()},
                           "n_frames": len(R), "n_neg_total": int(n_neg.sum()), "n_pos_frames": len(pos_idx)}
    if not scheme:
        v = "INSUFFICIENT"
    else:
        per_tag = {}
        for tag in (TAG_Z2, TAG_Z1):
            lo2, hi2 = mats[tag]
            s = gap_stats(lo2, hi2, pos_idx, R, scheme)
            sb = gap_stats(lo2, hi2, pos_idx, R, scheme, wts)
            al, ah = abs_gap_bounds(_f(s["gap_lo"]), _f(s["gap_hi"]))
            # secondary: pixel-pooled bin AUROC and within-frame negatives
            npos = np.asarray([R[f]["n_pos"] for f in pos_idx], dtype=np.float64)
            pix, within = {}, {}
            for b in ("tau_min", "tau_max"):
                m = np.asarray([frame_bin(R[f], scheme) == b for f in pos_idx])
                den = 2.0 * npos[m].sum() * float(n_neg.sum())
                pix[b] = [float(lo2[m].sum() / den), float(hi2[m].sum() / den)]
                diag = [(lo2[i, f] / (2.0 * npos[i] * n_neg[f]), hi2[i, f] / (2.0 * npos[i] * n_neg[f]))
                        for i, f in enumerate(pos_idx) if m[i]]
                within[b] = [float(np.mean([d[0] for d in diag])), float(np.mean([d[1] for d in diag]))]
            per_tag[tag] = {
                "z": z[tag], "point": {k: _f(x) for k, x in s.items()}, "abs_gap": [al, ah],
                "verdict_rule_applied": verdict(al, ah),
                "bootstrap": {k: da._ci(np.asarray(x, dtype=np.float64)) for k, x in sb.items()},
                "bootstrap_verdict_fraction": {
                    vv: float(np.mean([verdict(*abs_gap_bounds(float(a), float(b))) == vv
                                       for a, b in zip(sb["gap_lo"], sb["gap_hi"])])) for vv in VERDICTS},
                "secondary_pixel_pooled": pix, "secondary_within_frame": within,
                "pix_gap": [pix["tau_max"][0] - pix["tau_min"][1], pix["tau_max"][1] - pix["tau_min"][0]],
                "within_gap": [within["tau_max"][0] - within["tau_min"][1],
                               within["tau_max"][1] - within["tau_min"][0]],
                "_boot_mid": sb["gap_mid"]}
        v = per_tag[TAG_Z2]["verdict_rule_applied"]          # the verdict is z = 2 only (PREREG §D2c)
        d_mid = per_tag[TAG_Z2].pop("_boot_mid") - per_tag[TAG_Z1].pop("_boot_mid")
        res["z2"], res["z1_secondary"] = per_tag[TAG_Z2], per_tag[TAG_Z1]
        res["gap_change_z1_to_z2_secondary"] = {
            "point_mid": res["z2"]["point"]["gap_mid"] - res["z1_secondary"]["point"]["gap_mid"],
            "bootstrap": da._ci(np.asarray(d_mid, dtype=np.float64))}
    # secondary: tau curve over every official area bin (pure frames per bin), and pooled sanity check
    curve = []
    lo2, hi2 = mats[TAG_Z2]
    lo2_1, hi2_1 = mats[TAG_Z1]
    npos = np.asarray([R[f]["n_pos"] for f in pos_idx], dtype=np.int64)
    a2 = auroc_frames(lo2, hi2, npos, n_neg)
    a1 = auroc_frames(lo2_1, hi2_1, npos, n_neg)
    for name, lo, hi in sw.AREA_BINS:
        sch = {name: (float(lo), float(hi))}
        m = np.asarray([frame_bin(R[f], sch) == name for f in pos_idx])
        row = {"area_bin": name, "tau_z2_range": f"[{4.0 * lo / PATCH ** 2:.2f}, {4.0 * hi / PATCH ** 2:.2f})",
               "n_pure_frames": int(m.sum()), "n_seq": len({R[pos_idx[i]]["seq_id"] for i in np.flatnonzero(m)})}
        for key, (al_, ah_) in (("z2", a2), ("z1", a1)):
            row[f"{key}_auroc_lo"] = float(al_[0, m].mean()) if m.any() else math.nan
            row[f"{key}_auroc_hi"] = float(ah_[0, m].mean()) if m.any() else math.nan
        curve.append(row)
    den = 2.0 * float(npos.sum()) * float(n_neg.sum())
    res["tau_curve_secondary"] = curve
    res["pooled_all_frames_sanity"] = {
        tag: {"auroc_bounds": [float(mats[tag][0].sum() / den), float(mats[tag][1].sum() / den)],
              "official_binned_area_ROC": pixel_metrics(recs[tag])["AUROC"]} for tag in (TAG_Z2, TAG_Z1)}
    res.update({"verdict": v, "gap_cut": GAP_CUT, "n_min_frames": N_MIN_FRAMES, "n_min_seq": N_MIN_SEQ,
                "bootstrap_cfg": {"n_boot": da.N_BOOT, "seed": da.SEED}, "self_test": st,
                "script_sha256": sha256_file(Path(__file__)),
                "inputs": {tag: {"z": z[tag], "plan_sha256": shards[tag][0]["plan_sha256"],
                                 "worker_git_sha": shards[tag][0]["worker_git_sha"],
                                 "shards": [sha256_file(p) for p in sorted((out_dir / tag).glob("shard-*of*.json.gz"))]}
                           for tag in (TAG_Z2, TAG_Z1)}})
    out_path = out_dir.parent / "d2" / "analysis-d2c.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    rel = out_path.relative_to(WS) if out_path.is_relative_to(WS) else out_path
    brief = {"verdict": v, "scheme": scheme_name, "sample_rule": sample, "out": str(rel),
             "sha256": sha256_file(out_path)}
    if scheme:
        brief |= {"z2_point": res["z2"]["point"], "z2_abs_gap": res["z2"]["abs_gap"],
                  "z2_boot_gap_mid": res["z2"]["bootstrap"]["gap_mid"]["ci95"],
                  "z1_point": res["z1_secondary"]["point"], "gap_change": res["gap_change_z1_to_z2_secondary"]}
    print(json.dumps(brief, indent=1), flush=True)
    if args.mode == "disabled":
        return 0

    from roadobs.tracking import ForgeRun

    t_index = shards[TAG_Z2][0]["t_star_index"]
    metrics, _ = d1.summary_metrics(R, t_index)             # contract keys: z = 2 records at t*
    metrics.update({"vram_peak_alloc_gib": max(s["vram_peak_alloc_gib"] for g in shards for s in shards[g]),
                    "vram_peak_reserved_gib": max(s["vram_peak_reserved_gib"] for g in shards for s in shards[g]),
                    "thresh_p": float(shards[TAG_Z2][0]["t_star"]), "self_test_ok": float(st["ok"])})
    if scheme:
        for key, blk in (("d2c_z2", res["z2"]), ("d2c_z1", res["z1_secondary"])):
            for k, x in blk["point"].items():
                metrics[f"{key}_{k}"] = x
            metrics[f"{key}_abs_gap_lo"], metrics[f"{key}_abs_gap_hi"] = blk["abs_gap"]
            for k in ("gap_lo", "gap_mid", "gap_hi"):
                metrics[f"{key}_{k}_ci95_lo"], metrics[f"{key}_{k}_ci95_hi"] = blk["bootstrap"][k]["ci95"]
        metrics["d2c_gap_change_mid"] = res["gap_change_z1_to_z2_secondary"]["point_mid"]
    nan_keys = [k for k, x in metrics.items() if isinstance(x, float) and math.isnan(x)]
    col = {f: i for i, f in enumerate(pos_idx)}
    per_image = []                                          # every manifest frame (contract: rows == n_manifest)
    for f, r in enumerate(R):
        i = col.get(f)
        per_image.append({"image_id": r["image_id"], "seq_id": r["seq_id"], "n_pos": int(r["n_pos"]),
                          "n_comp": len(r["size_gt"]),
                          "bin": (frame_bin(r, scheme) or "none") if scheme else "none",
                          **{f"{key}_auroc_{e}": (float(a[j][0, i]) if i is not None else math.nan)
                             for key, a in (("z2", a2), ("z1", a1)) for j, e in ((0, "lo"), (1, "hi"))}})
    with ForgeRun(stage="g2", task_id="G2-D2c-analysis", agent=args.agent, split=raw["split"], prereg_id="G2",
                  provenance=d1.provenance(args.manifest), mode=args.mode,
                  tags=("diagnostic:D2c", f"d2c_verdict:{v}", "oracle:upper-bound"),
                  config={"diagnostic": "D2c", "kind": "analysis", "tags": [TAG_Z2, TAG_Z1], "scheme": scheme_name,
                          "bins_area_px": {k: [str(x) for x in b] for k, b in res["bins_area_px"].items()},
                          "gap_cut": GAP_CUT, "statistic": "macro pure-frame "
                          "pixel AUROC vs pooled road pixels, exact float16 bin bounds",
                          "script_sha256": res["script_sha256"], "n_boot": da.N_BOOT, "bootstrap_seed": da.SEED,
                          "verdict": v}) as run:
        run.log_table("d2c_tau_curve", curve)
        run.log_artifact_file(out_path, name="G2-D2c-analysis", artifact_type="diagnostic")
        run.finalize(n_evaluated=len(R), n_manifest=len(items), metrics=metrics, per_image=per_image,
                     allow_nan_keys=nan_keys)
        print(f"[d2c] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--manifest", type=Path, default=Path("manifests/laf_train_g2_stride5_229.json"))
    p.add_argument("--out-dir", type=Path, default=Path("results/g2/d1"))
    p.add_argument("--agent", default="claude")
    p.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    sub.add_parser("self-test")
    args = ap.parse_args()
    if args.cmd == "self-test":
        st = self_test()
        print(json.dumps(st, indent=1))
        return 0 if st["ok"] else 1
    return cmd_analyze(args)


if __name__ == "__main__":
    raise SystemExit(main())
