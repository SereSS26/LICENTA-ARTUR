#!/usr/bin/env python3
"""METHOD / D2a-synth, hypothesis **H-g1**: does conditioning the LR calibration on ``tau`` beat per-scale calibration?

Committed BEFORE any row-histogram content is read (AMD-METHOD-G-00 rule R2). Everything below is fixed here.

Data (DEV-synth v1, PREREG §0; DEV-real / SELECT / HOLDOUT are NOT read):

* per-row class-conditional llr histograms (``roadobs.method.row_hist``) of the frozen UEM D-D at two scales:
  ``z_low = 519/1024`` (ROI-exact, plan ``036ee373``) and ``z = 1`` (exhaustive, plan ``f1723fde``), 484 frames each
  (queue jobs ``P1-20261215T17370{3,5,7}Z-claude-METHOD-g-rowhist-*``, Forge ``fdxo4nvo``, ``i5ao76a4``,
  ``5nscsoqn``). Shard record files sha-pinned; every ``.npz`` must match its header's file and content sha;
  image ids / seq ids / shapes must match the manifest and the per-frame class totals the records' ``bc``.
* ``tau(v; z) = z * max(C_H (v - v_h), 1 px) / 14`` (``roadobs.method.tau``, frozen ``horizon`` estimator).
  **Primary** ``v_h`` = the H-tau1c per-frame horizon of the UEM-predicted z = 1 road (``geom_pred``; sha-pinned
  H-tau1c result, ``tau_hat = horizon`` final). Frames whose fit is not ok (21/484) use the declared H-tau1c fallback
  ``v_h = 415.76`` = median over the 463 ok frames. That fallback is label-free (it only uses predicted road masks),
  so it is not a leak across the city folds.

Models (``roadobs.method.g_calib``): reference ``affine_z`` = ``g0(s, z) = exp(a_z) s + b_z`` (no tau, 4 params);
candidate ``tau5`` = round-2 ``exp(alpha0 + alpha1 l) s + beta0 + beta1 l + beta2 l^2`` (5 params, ``l = ln tau``);
informative: ``identity`` (raw llr), ``affine_global``, ``tau5_z`` (nests ``affine_z``). Fit = logistic with
**pi == 0**: classes balanced in every ``(scale, ln-tau bin of width 0.5)`` cell, obstacle pixels weight 1, road
pixels ``N_obs/N_road`` of their cell; the balancing cells always come from the primary tau (also when a model's
features use another tau source), so every model of one analysis minimises the same loss.

Validation: **leave-one-city-out** (frankfurt 267 / lindau 45 / munster 172 frames): fit on two cities, evaluate the
held-out city; pooled out-of-fold balanced log-loss over all 484 frames and both scales (balancing on the pooled
held-out counts). Statistic::

    R = 1 - L_oof(tau5) / L_oof(affine_z)

CI95 = percentile, paired bootstrap of held-out frames with the fold fits fixed, 2000 replicates, seed 0, units
resampled within each city: (i) frames (each Cityscapes val image is a separate 30-frame snippet, as H-tau1/H-tau1c);
(ii) ``seq_id`` blocks (frankfurt has 2 blocks of 50 / 217 frames, so this one is very conservative).

**Rule D-g1** (the PREREG §D2a log-loss branch on DEV-synth: ">= 5 % relative, CI95 > 0"), fixed now:

* ``PASS`` iff ``R >= 0.05`` AND frame-bootstrap CI95 lower bound ``> 0`` AND seq-block CI95 lower bound ``> 0``
  AND every ``affine_z`` / ``tau5`` fold fit converged (else ``FIT_FAILED``, no verdict). Otherwise ``FAIL``.
* PASS -> ``g = tau5`` refitted on all 484 frames is frozen as the METHOD calibration. D2a = GO still needs the
  PREREG transfer on DEV-real (>= 50 % of the gain), and the F1 / recall branches need calibrated maps (GPU job).
* FAIL -> the METHOD calibration is ``affine_z`` (``g0``) and tau enters only through the selector / band; D2a is
  not declared STOP before its F1 / recall branch (GPU, calibrated maps) has been evaluated.
* No other model and no sensitivity analysis can change the verdict (no switching to ``tau5_z`` or to another tau).

Informative analyses (audit #19 obs. 4; same folds, frame bootstrap only, no decision):
``okonly`` (frames whose predicted-road horizon fit is ok), ``nofloor`` (drop rows where the primary tau is at its
1-px floor), ``agree50`` (frames with both predicted and GT-road horizons and ``|dv_h| <= 50 px``), ``fbrow``
(failed frames use ``v_h = 0`` instead of the median), ``row`` (``tau5`` on the ``row`` estimator, no road mask), ``gt``
(``tau5`` on the GT-road horizon, oracle). Per-city R and the per-``(scale, tau-bin)`` losses are reported.

R1 (AMD-METHOD-G-00, regression vs the earlier DEV-synth runs, reported before any fit, fit uses the new run either
way): headers equal on ``z, mode, thresholds, t_star, t_star_index, plan_sha256, manifest_sha256, num_shards,
shard_index, image_ids``; every record equal on every key except ``lat_ms``, ``record_cpu_ms``, ``pred_road_mask``
(``pred_road_mask_sha256`` included).

CPU only, no model. ``self-test`` (synthetic, through real ``.npz`` files): positive control PASS, negative control
(per-scale LR, no tau dependence) FAIL, fold isolation, determinism, tau consistent with ``tau.py``, R1 detection.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))

from roadobs.method import g_calib as G  # noqa: E402
from roadobs.method import row_hist as RH  # noqa: E402
from roadobs.method import tau as T  # noqa: E402

HYP = "H-g1"
MANIFEST = WS / "manifests/dev_synth_v1.json"
MANIFEST_SHA256 = "303122aa2b560448020a0c6acf555b24912ca65d77f8b663146765ea6d77ccba"
N_FRAMES = 484
H_IMG, W_IMG = 1024, 2048
Z_LOW = 519 / 1024
SCALES: tuple[dict[str, Any], ...] = (
    {"name": "z_low", "z": Z_LOW, "mode": "roi-exact", "plan": "036ee373",
     "new": {"results/method/rowhist/devsynth-z0p506836-roi/shard-00of01.json.gz":
             "f6b6112c9e3ead433ee18ce10b91feb68a4516c72a71eb1c4d7bcc341d1637c4"},
     "old": {"results/g2/d2a/devsynth-z0p506836-roi/shard-00of01.json.gz":
             "1807c16150b6c59f4cdca7be0cb569b3b95a8ed5820471fcc7feb030da9c178a"}},
    {"name": "z1", "z": 1.0, "mode": "exhaustive", "plan": "f1723fde",
     "new": {"results/method/rowhist/devsynth-z1-full/shard-00of02.json.gz":
             "80a5cc9923def2c3846823759ff12559e576c1b39ea2617ce01954db3e227afe",
             "results/method/rowhist/devsynth-z1-full/shard-01of02.json.gz":
             "23c0f012bb0a683ff11358a8f2c72828f265f64b6cde00162c567ec8af85790b"},
     "old": {"results/g2/d2a/devsynth-z1-full/shard-00of02.json.gz":
             "68eb2e01350256423556286b819d0b13714a172bf54b4528bea57cb152a0015f",
             "results/g2/d2a/devsynth-z1-full/shard-01of02.json.gz":
             "e0b8e7b28fe147780df683b3c41b708d3e0a5e5d65f5960096442ec8c55dbd5b"}},
)
H_TAU1C_JSON = WS / "results/method/tau/H-tau1c-validation.json"
H_TAU1C_JSON_SHA256 = "649eb5e6aa1636290846903061486c2fd7a8f42da3bafcd4ba1b10c39cbe7c42"
V_H_FALLBACK = 415.76029962546824      # H-tau1c fallback_in_sample.v_h (median of the 463 ok predicted-road fits)
N_BOOT = 2000
SEED = 0
R_MIN = 0.05
AGREE_PX = 50.0
REF, CAND = "affine_z", "tau5"
R1_HEADER_KEYS = ("z", "mode", "thresholds", "t_star", "t_star_index", "plan_sha256", "manifest_sha256",
                  "num_shards", "shard_index", "image_ids")
R1_IGNORE = ("lat_ms", "record_cpu_ms", "pred_road_mask")
SOURCES = ("pred", "row", "gt", "pred_fbrow")
OUT_DIR = WS / "results/method/g"
N_Z = 2


# ------------------------------------------------------------------------------------------------ io / hashing
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> tuple[str, bool]:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=WS, capture_output=True, text=True, check=True).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=WS, capture_output=True, text=True,
                           check=True).stdout.strip() != ""
    return sha.strip(), dirty


def read_shard(path: Path, sha256: str | None) -> dict[str, Any]:
    if sha256 is not None and sha256_file(path) != sha256:
        raise SystemExit(f"{path}: sha256 mismatch vs pin")
    return json.loads(gzip.decompress(path.read_bytes()))


# ------------------------------------------------------------------------------------------------ R1
def _max_abs_diff(a: Any, b: Any) -> float:
    """Largest numeric difference between two JSON values of equal structure (nan if the structure differs)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return 0.0 if a == b else float("nan")
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return max((_max_abs_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return max((_max_abs_diff(a[k], b[k]) for k in a), default=0.0)
    return 0.0 if a == b else float("nan")


def r1_compare(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    hdr_bad = [k for k in R1_HEADER_KEYS if old.get(k) != new.get(k)]
    ro = {r["image_id"]: r for r in old["records"]}
    rn = {r["image_id"]: r for r in new["records"]}
    bad_frames: dict[str, list[str]] = {}
    diffs: dict[str, float] = {}
    for iid in sorted(set(ro) | set(rn)):
        if iid not in ro or iid not in rn:
            bad_frames[iid] = ["<missing>"]
            continue
        a, b = ro[iid], rn[iid]
        keys = sorted((set(a) | set(b)) - set(R1_IGNORE))
        bad = [k for k in keys if a.get(k) != b.get(k)]
        if bad:
            bad_frames[iid] = bad
            for k in bad:
                d = _max_abs_diff(a.get(k), b.get(k))
                diffs[k] = d if math.isnan(d) or k not in diffs else max(diffs[k], d)
    key_counts: dict[str, int] = {}
    for ks in bad_frames.values():
        for k in ks:
            key_counts[k] = key_counts.get(k, 0) + 1
    return {"ok": not hdr_bad and not bad_frames, "header_mismatch": hdr_bad, "n_old": len(ro), "n_new": len(rn),
            "n_frames_mismatch": len(bad_frames), "mismatch_keys": key_counts, "max_abs_diff_by_key": diffs,
            "first_mismatch": sorted(bad_frames)[:5]}


# ------------------------------------------------------------------------------------------------ frames / tau
@dataclass
class Frames:
    image_ids: list[str]
    seq_ids: list[str]
    cities: list[str]
    vh_pred: np.ndarray        # nan where the predicted-road fit is not ok
    vh_gt: np.ndarray          # nan where the GT-road fit is not ok

    @property
    def n(self) -> int:
        return len(self.image_ids)

    @property
    def pred_ok(self) -> np.ndarray:
        return np.isfinite(self.vh_pred)


def vh_for(fr: Frames, source: str, fb_pred: float, fb_gt: float) -> np.ndarray:
    if source == "pred":
        return np.where(fr.pred_ok, fr.vh_pred, fb_pred)
    if source == "pred_fbrow":
        return np.where(fr.pred_ok, fr.vh_pred, 0.0)
    if source == "row":
        return np.zeros(fr.n)
    if source == "gt":
        return np.where(np.isfinite(fr.vh_gt), fr.vh_gt, fb_gt)
    raise ValueError(f"unknown tau source {source!r}")


def l_table(vh: np.ndarray, h: int, z: float) -> np.ndarray:
    """``ln tau(v; z)`` for every frame (rows of ``vh``) and native row ``v = 0..h-1`` (== ``tau.tau_rows``)."""
    v = np.arange(h, dtype=np.float64)[None, :]
    hpx = np.maximum(T.C_H * (v - np.asarray(vh, dtype=np.float64)[:, None]), T.HPX_FLOOR)
    return np.log(z * hpx / T.PATCH_PX)


def floored_table(vh: np.ndarray, h: int) -> np.ndarray:
    v = np.arange(h, dtype=np.float64)[None, :]
    return T.C_H * (v - np.asarray(vh, dtype=np.float64)[:, None]) <= T.HPX_FLOOR


# ------------------------------------------------------------------------------------------------ packed cells
_SH = {"bin": 0, "q": 10, "fl": 22, "bal": 23, "cls": 27, "zid": 28, "frame": 29}
_WD = {"bin": 10, "q": 12, "fl": 1, "bal": 4, "cls": 1, "zid": 1, "frame": 10}
Q_OFF = 2048


def pack(**cols: np.ndarray) -> np.ndarray:
    key = np.zeros(np.asarray(cols["bin"]).shape, np.int64)
    for k, sh in _SH.items():
        a = np.asarray(cols[k], dtype=np.int64) + (Q_OFF if k == "q" else 0)
        if a.size and (a.min() < 0 or a.max() >= (1 << _WD[k])):
            raise OverflowError(f"packed field {k} out of range [{a.min()}, {a.max()}]")
        key |= a << sh
    return key


def unpack(key: np.ndarray, k: str) -> np.ndarray:
    a = (key >> _SH[k]) & ((1 << _WD[k]) - 1)
    return a - Q_OFF if k == "q" else a


def shard_table(rh: RH.RowHist, gidx: np.ndarray, zid: int, z: float, l_w: np.ndarray, fl_t: np.ndarray,
                l_f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cells of one row-hist shard -> unique packed keys ``(frame, zid, cls, bal, fl, q, bin)`` + pixel counts.
    ``l_w`` (primary ln tau: balancing cell), ``fl_t`` (primary floor flag), ``l_f`` (feature ln tau) are
    ``(n_frames_total, H)`` tables at this scale; ``gidx`` maps shard frames to global frame indices."""
    keys, cnts = [], []
    for c in RH.CLASSES:
        d = rh.cells[c]
        f = gidx[d["frame"]]
        r = d["row"]
        keys.append(pack(bin=d["bin"], q=G.quantize_l(l_f[f, r]), fl=fl_t[f, r], bal=G.bal_bin(l_w[f, r]),
                         cls=np.full(f.shape, c), zid=np.full(f.shape, zid), frame=f))
        cnts.append(d["count"])
    u, inv = np.unique(np.concatenate(keys), return_inverse=True)
    return u, np.bincount(inv, weights=np.concatenate(cnts).astype(np.float64)).astype(np.int64)


def build_table(shards: list[tuple[RH.RowHist, np.ndarray, int, float]], fr: Frames, source: str, fb_pred: float,
                fb_gt: float) -> tuple[np.ndarray, np.ndarray]:
    vh_w = vh_for(fr, "pred", fb_pred, fb_gt)
    vh_f = vh_for(fr, source, fb_pred, fb_gt)
    keys, cnts = [], []
    for rh, gidx, zid, z in shards:
        h = int(rh.hw[0, 0])
        lw = l_table(vh_w, h, z)
        k, c = shard_table(rh, gidx, zid, z, lw, floored_table(vh_w, h), lw if source == "pred" else l_table(vh_f, h, z))
        keys.append(k)
        cnts.append(c)
    key = np.concatenate(keys)
    order = np.argsort(key, kind="stable")
    key, cnt = key[order], np.concatenate(cnts)[order]
    if np.any(np.diff(key) == 0):
        raise RuntimeError("duplicate (frame, scale) cells across shards")
    return key, cnt


# ------------------------------------------------------------------------------------------------ losses
def bal_loss(n: np.ndarray, ce: np.ndarray) -> np.ndarray:
    """Balanced log-loss from per-cell sums ``(..., cells..., 2)`` (last axis: road, obstacle); leading axis kept
    when ``n.ndim == 4`` (bootstrap replicates ``(B, Z, N_BAL, 2)``)."""
    n_obs, n_road = n[..., 1], n[..., 0]
    ok = (n_obs > 0) & (n_road > 0)
    wr = np.where(ok, n_obs / np.where(n_road > 0, n_road, 1.0), 0.0)
    num = np.where(ok, ce[..., 1], 0.0) + wr * ce[..., 0]
    den = np.where(ok, 2.0 * n_obs, 0.0)
    ax = tuple(range(n.ndim - 3, n.ndim - 1))
    return num.sum(axis=ax) / den.sum(axis=ax)


def boot_matrix(units: np.ndarray, strata: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """``(n_boot, F)`` multiplicities: units resampled with replacement within each stratum (sorted order)."""
    rng = np.random.default_rng(seed)
    uids = np.unique(units)
    uidx = np.searchsorted(uids, units)
    ustrat = {s: np.unique(uidx[strata == s]) for s in sorted(set(strata.tolist()))}
    K = np.zeros((n_boot, units.size))
    for b in range(n_boot):
        mult = np.zeros(uids.size)
        for s in sorted(ustrat):
            us = ustrat[s]
            np.add.at(mult, us[rng.integers(0, us.size, us.size)], 1.0)
        K[b] = mult[uidx]
    return K


def ci95(x: np.ndarray) -> list[float]:
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


# ------------------------------------------------------------------------------------------------ cross-validation
def _fit_all(models: tuple[str, ...], s: np.ndarray, l: np.ndarray, zid: np.ndarray, y: np.ndarray,
             w: np.ndarray) -> dict[str, G.FitResult]:
    out: dict[str, G.FitResult] = {}
    for m in models:
        starts: dict[str, np.ndarray] = {}
        ag = out.get("affine_global")
        if m == "affine_z" and ag:
            starts["affine_global"] = np.array([ag.theta[0]] * N_Z + [ag.theta[1]] * N_Z)
        if m == "tau5" and ag:
            starts["affine_global"] = np.array([ag.theta[0], 0.0, ag.theta[1], 0.0, 0.0])
        if m == "tau5_z":
            if "tau5" in out:
                a0, a1, b0, b1, b2 = out["tau5"].theta
                starts["tau5"] = np.array([a0] * N_Z + [a1] + [b0] * N_Z + [b1, b2])
            if "affine_z" in out:
                t = out["affine_z"].theta
                starts["affine_z"] = np.array(t[:N_Z] + [0.0] + t[N_Z:] + [0.0, 0.0])
        out[m] = G.fit(m, s, l, zid, y, w, N_Z, starts=starts)
    return out


def _train_cells(key: np.ndarray, cnt: np.ndarray) -> dict[str, np.ndarray]:
    """Aggregate over frames (and the floor flag): unique ``(zid, cls, bal, q, bin)``."""
    k2 = key & ~((np.int64((1 << _WD["frame"]) - 1) << _SH["frame"]) | (np.int64(1) << _SH["fl"]))
    u, inv = np.unique(k2, return_inverse=True)
    c = np.bincount(inv, weights=cnt.astype(np.float64))
    zid, bal, y = unpack(u, "zid"), unpack(u, "bal"), unpack(u, "cls")
    w = G.balanced_weights(y, c, zid * G.N_BAL + bal, N_Z * G.N_BAL)
    return {"s": G.bin_score(unpack(u, "bin")), "l": unpack(u, "q") / G.L_Q, "zid": zid, "y": y, "w": w,
            "n_rows": np.int64(u.size)}


def cv_eval(key: np.ndarray, cnt: np.ndarray, fr: Frames, models: tuple[str, ...], frame_keep: np.ndarray,
            nofloor: bool = False) -> dict[str, Any]:
    """Leave-one-city-out; returns per-frame cell sums ``N``, ``CE[m]`` ``(F, Z, N_BAL, 2)`` and the fold fits."""
    frame = unpack(key, "frame")
    keep = frame_keep[frame]
    if nofloor:
        keep &= unpack(key, "fl") == 0
    city = np.asarray(fr.cities)
    city_of = city[frame]
    F = fr.n
    size = F * N_Z * G.N_BAL * 2
    zid, bal, y = unpack(key, "zid"), unpack(key, "bal"), unpack(key, "cls")
    flat = ((frame * N_Z + zid) * G.N_BAL + bal) * 2 + y
    N = np.bincount(flat[keep], weights=cnt[keep].astype(np.float64), minlength=size).reshape(F, N_Z, G.N_BAL, 2)
    CE = {m: np.zeros(size) for m in models}
    fits: dict[str, dict[str, Any]] = {}
    for c in sorted(set(city.tolist())):
        tr = keep & (city_of != c)
        te = np.flatnonzero(keep & (city_of == c))
        cells = _train_cells(key[tr], cnt[tr])
        fm = _fit_all(models, cells["s"], cells["l"], cells["zid"], cells["y"], cells["w"])
        fits[c] = {m: f.as_dict() for m, f in fm.items()} | {"n_train_cells": int(cells["n_rows"])}
        kt = key[te]
        s_t, l_t, z_t, y_t = G.bin_score(unpack(kt, "bin")), unpack(kt, "q") / G.L_Q, zid[te], y[te]
        for m in models:
            g = G.g_value(m, fm[m].theta, s_t, l_t, z_t, N_Z)
            CE[m] += np.bincount(flat[te], weights=G.ce_sum(g, y_t, cnt[te]), minlength=size)
    return {"N": N, "CE": {m: v.reshape(F, N_Z, G.N_BAL, 2) for m, v in CE.items()}, "fits": fits}


def summarize(cv: dict[str, Any], fr: Frames, frame_keep: np.ndarray, n_boot: int, seq_boot: bool,
              models: tuple[str, ...]) -> dict[str, Any]:
    N, CE = cv["N"], cv["CE"]
    Ns = N.sum(0)
    loss = {m: float(bal_loss(Ns, CE[m].sum(0))) for m in models}
    R = 1.0 - loss[CAND] / loss[REF]
    idx = np.flatnonzero(frame_keep)
    city = np.asarray(fr.cities)

    def boot(units: np.ndarray) -> dict[str, Any]:
        K = boot_matrix(units[idx], city[idx], n_boot, SEED)
        flat = lambda a: a[idx].reshape(idx.size, -1)  # noqa: E731
        nb = (K @ flat(N)).reshape(n_boot, N_Z, G.N_BAL, 2)
        lr = bal_loss(nb, (K @ flat(CE[REF])).reshape(nb.shape))
        lc = bal_loss(nb, (K @ flat(CE[CAND])).reshape(nb.shape))
        rb = 1.0 - lc / lr
        return {"ci95": ci95(rb), "p_le0": float(np.mean(rb <= 0)), "n_units": int(np.unique(units[idx]).size)}

    out: dict[str, Any] = {"n_frames": int(idx.size), "loss_oof": loss, "R": R,
                           "frame_boot": boot(np.arange(fr.n))}
    if seq_boot:
        seqs = sorted(set(fr.seq_ids))
        out["seq_boot"] = boot(np.searchsorted(seqs, fr.seq_ids))
    per_city = {}
    for c in sorted(set(city[idx].tolist())):
        sel = city == c
        lr = float(bal_loss(N[sel].sum(0), CE[REF][sel].sum(0)))
        lc = float(bal_loss(N[sel].sum(0), CE[CAND][sel].sum(0)))
        per_city[c] = {"n_frames": int(sel.sum()), "loss_ref": lr, "loss_cand": lc, "R": 1.0 - lc / lr}
    out["per_city"] = per_city
    cells = []
    for zi in range(N_Z):
        for b in range(G.N_BAL):
            n = Ns[zi, b]
            if n[1] > 0 and n[0] > 0:
                one = lambda m: float(bal_loss(n[None, None], CE[m].sum(0)[zi, b][None, None]))  # noqa: E731
                cells.append({"zid": zi, "bal": b, "l_lo": G.BAL_LO + b * G.BAL_W, "n_road": float(n[0]),
                              "n_obs": float(n[1]), "loss_ref": one(REF), "loss_cand": one(CAND)})
    out["per_cell"] = cells
    out["converged_ref_cand"] = all(cv["fits"][c][m]["converged"] for c in cv["fits"] for m in (REF, CAND))
    out["converged_all"] = all(cv["fits"][c][m]["converged"] for c in cv["fits"] for m in models)
    out["fold_fits"] = cv["fits"]
    return out


def frame_contrib(cv: dict[str, Any], m: str) -> np.ndarray:
    """Per-frame numerator of the pooled balanced loss (pooled weights): ``sum_f contrib / den == L``."""
    N, CE = cv["N"], cv["CE"][m]
    Ns = N.sum(0)
    ok = (Ns[..., 1] > 0) & (Ns[..., 0] > 0)
    wr = np.where(ok, Ns[..., 1] / np.where(Ns[..., 0] > 0, Ns[..., 0], 1.0), 0.0)
    return (np.where(ok, CE[..., 1], 0.0) + wr * CE[..., 0]).sum(axis=(1, 2))


def decide(prim: dict[str, Any]) -> dict[str, Any]:
    rule = (f"PASS iff R=1-L_oof({CAND})/L_oof({REF}) >= {R_MIN} and frame-boot CI95_lo > 0 and seq-boot CI95_lo > 0 "
            f"and all {REF}/{CAND} fold fits converged; else FAIL (FIT_FAILED if not converged)")
    if not prim["converged_ref_cand"]:
        return {"verdict": "FIT_FAILED", "rule": rule, "g_method": None}
    ok = prim["R"] >= R_MIN and prim["frame_boot"]["ci95"][0] > 0 and prim["seq_boot"]["ci95"][0] > 0
    return {"verdict": "PASS" if ok else "FAIL", "rule": rule, "g_method": CAND if ok else REF}


VARIANTS: tuple[tuple[str, str, str, bool], ...] = (   # name, feature source, frame subset, nofloor
    ("okonly", "pred", "okonly", False),
    ("nofloor", "pred", "all", True),
    ("agree50", "pred", "agree50", False),
    ("fbrow", "pred_fbrow", "all", False),
    ("row", "row", "all", False),
    ("gt", "gt", "all", False),
)


def frame_subset(fr: Frames, name: str) -> np.ndarray:
    if name == "all":
        return np.ones(fr.n, bool)
    if name == "okonly":
        return fr.pred_ok.copy()
    if name == "agree50":
        return fr.pred_ok & np.isfinite(fr.vh_gt) & (np.abs(fr.vh_pred - fr.vh_gt) <= AGREE_PX)
    raise ValueError(name)


def analyse(shards: list[tuple[RH.RowHist, np.ndarray, int, float]], fr: Frames, fb_pred: float, fb_gt: float,
            n_boot: int = N_BOOT, variants: bool = True, final: bool = True) -> dict[str, Any]:
    t0 = time.time()
    key, cnt = build_table(shards, fr, "pred", fb_pred, fb_gt)
    allf = np.ones(fr.n, bool)
    cv = cv_eval(key, cnt, fr, G.MODELS, allf)
    prim = summarize(cv, fr, allf, n_boot, True, G.MODELS)
    prim["R_tau5_z_vs_affine_z"] = 1.0 - prim["loss_oof"]["tau5_z"] / prim["loss_oof"][REF]
    contrib = {m: frame_contrib(cv, m) for m in (REF, CAND)}
    out: dict[str, Any] = {"primary": prim, "decision": decide(prim),
                           "per_frame_contrib": {m: v.tolist() for m, v in contrib.items()},
                           "n_cells_table": int(key.size)}
    b = unpack(key, "bin")
    out["n_px_underflow"] = int(cnt[b == 0].sum())
    out["n_px_overflow"] = int(cnt[b == RH.N_BINS + 1].sum())
    out["n_px_floored"] = {"road": int(cnt[(unpack(key, "fl") == 1) & (unpack(key, "cls") == 0)].sum()),
                           "obstacle": int(cnt[(unpack(key, "fl") == 1) & (unpack(key, "cls") == 1)].sum())}
    if final:
        cells = _train_cells(key, cnt)
        out["final_fit"] = {m: f.as_dict() for m, f in _fit_all(G.MODELS, cells["s"], cells["l"], cells["zid"],
                                                                 cells["y"], cells["w"]).items()}
    if variants:
        sens: dict[str, Any] = {}
        for name, src, sub, nofl in VARIANTS:
            if src == "pred":
                k2, c2 = key, cnt
            else:
                k2, c2 = build_table(shards, fr, src, fb_pred, fb_gt)
            keep = frame_subset(fr, sub)
            cvv = cv_eval(k2, c2, fr, (REF, CAND), keep, nofloor=nofl)
            sv = summarize(cvv, fr, keep, n_boot, False, (REF, CAND))
            sens[name] = {k: sv[k] for k in ("n_frames", "loss_oof", "R", "frame_boot", "per_city",
                                             "converged_ref_cand")}
            sens[name]["tau_source"], sens[name]["frames"], sens[name]["nofloor"] = src, sub, nofl
            if src != "pred":
                sens[name]["loss_ratio_vs_primary_tau5"] = sv["loss_oof"][CAND] / prim["loss_oof"][CAND]
                del k2, c2
        out["informative"] = sens
    out["seconds"] = round(time.time() - t0, 1)
    return out


# ------------------------------------------------------------------------------------------------ self-test
def _synth_run(tmp: Path, kind: str, seed: int, perturb_city: str | None = None
               ) -> tuple[list[tuple[RH.RowHist, np.ndarray, int, float]], Frames]:
    """36 frames (3 cities x 4 seq x 3), 96x48 px, two scales; scores with an exact log-LR of the given kind."""
    rng = np.random.default_rng(seed)
    h, w, F = 96, 48, 36
    cities = [("c0", "c1", "c2")[f // 12] for f in range(F)]
    seqs = [f"{cities[f]}_s{(f % 12) // 3}" for f in range(F)]
    ids = [f"syn{f:03d}" for f in range(F)]
    vh_true = rng.normal(20.0, 4.0, F)
    vh_pred = vh_true.copy()
    vh_pred[[5, 17, 29]] = np.nan                                   # failed predicted-road fits
    vh_gt = vh_true + rng.normal(0, 2.0, F)
    vh_gt[[2]] = np.nan
    fr = Frames(ids, seqs, cities, vh_pred, vh_gt)
    fb = float(np.median(vh_pred[np.isfinite(vh_pred)]))
    vh_used = np.where(np.isfinite(vh_pred), vh_pred, fb)
    theta = (0.5, 0.5, 0.5, -1.0, 0.2)
    shards = []
    for zid, z in enumerate((Z_LOW, 1.0)):
        acc = RH.RowHistAccumulator()
        lt = l_table(vh_used, h, z)
        for f in range(F):
            frng = np.random.default_rng([seed, zid, f] + ([7] if perturb_city == cities[f] else []))
            v = np.arange(h)[:, None].repeat(w, 1)
            prior = np.clip(0.02 + 0.004 * (v - 30), 0.0, 0.3)
            lab = (frng.random((h, w)) < prior).astype(np.uint8)
            lab[v < 10] = 255
            l = lt[f][v]
            if kind == "tau":
                s = G.synth_scores(frng, l, lab, theta)
            else:                                                   # per-scale LR, no tau dependence
                d, c = (1.0, -2.0) if zid == 0 else (1.5, -1.0)
                s = c + np.where(lab == 1, 0.5, -0.5) * d + frng.standard_normal((h, w))
            acc.add(ids[f], seqs[f], s, lab)
        p = tmp / f"{kind}-{seed}-{perturb_city}-z{zid}.npz"
        info = acc.save(p, {"synthetic": kind})
        shards.append((RH.load(p, expect_content_sha256=info["content_sha256"]), np.arange(F), zid, z))
    return shards, fr


def cmd_self_test(_args: argparse.Namespace) -> int:
    t0 = time.time()
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    gst = G.self_test()
    checks["g_calib_self_test"] = gst["ok"]
    info["g_calib"] = {"n_pass": gst["n_pass"], "n_checks": gst["n_checks"]}

    # tau table == the frozen tau.py estimator (horizon with a geometry, its fallback, and row)
    geom = T.RoadGeometry(ok=True, reason="ok", v_h=410.25, slope=3.0, intercept=-1230.75, h=H_IMG, w=W_IMG,
                          n_rows_road=500, n_rows_truncated=0, n_rows_fit=500, v_top=411)
    lt = l_table(np.array([410.25, V_H_FALLBACK, 0.0]), H_IMG, Z_LOW)
    checks["l_table_eq_tau_horizon"] = bool(np.allclose(np.exp(lt[0]), T.tau_rows("horizon", H_IMG, Z_LOW, geom),
                                                        rtol=1e-14, atol=0))
    checks["l_table_eq_tau_fallback"] = bool(np.allclose(np.exp(lt[1]), T.tau_rows(
        "horizon", H_IMG, Z_LOW, None, v_h_fallback=V_H_FALLBACK), rtol=1e-14, atol=0))
    checks["l_table_eq_tau_row"] = bool(np.allclose(np.exp(lt[2]), T.tau_rows("row", H_IMG, Z_LOW, None),
                                                    rtol=1e-14, atol=0))
    fl = floored_table(np.array([410.25]), H_IMG)[0]
    checks["floor_flag"] = bool(np.array_equal(fl, np.exp(lt[0]) * T.PATCH_PX / Z_LOW <= T.HPX_FLOOR * (1 + 1e-12)))

    # pack / unpack round trip and range guard
    rng = np.random.default_rng(1)
    cols = {"bin": rng.integers(0, 578, 1000), "q": rng.integers(-2048, 2048, 1000), "fl": rng.integers(0, 2, 1000),
            "bal": rng.integers(0, 15, 1000), "cls": rng.integers(0, 2, 1000), "zid": rng.integers(0, 2, 1000),
            "frame": rng.integers(0, 1024, 1000)}
    kk = pack(**cols)
    checks["pack_roundtrip"] = all(np.array_equal(unpack(kk, k), v) for k, v in cols.items())
    try:
        pack(**(cols | {"q": np.array([5000] * 1000)}))
        checks["pack_range_guard"] = False
    except OverflowError:
        checks["pack_range_guard"] = True

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # positive control: exact tau5 log-LR -> PASS
        sh, fr = _synth_run(tmp, "tau", 0)
        fbp = float(np.median(fr.vh_pred[fr.pred_ok]))
        fbg = float(np.nanmedian(fr.vh_gt))
        a1 = analyse(sh, fr, fbp, fbg, n_boot=200)
        p = a1["primary"]
        info["positive"] = {"R": p["R"], "frame_ci": p["frame_boot"]["ci95"], "seq_ci": p["seq_boot"]["ci95"],
                            "verdict": a1["decision"]["verdict"], "loss": p["loss_oof"],
                            "final_tau5": a1["final_fit"]["tau5"]["theta"]}
        checks["positive_control_pass"] = a1["decision"]["verdict"] == "PASS"
        checks["positive_tau5_z_nests"] = p["loss_oof"]["tau5_z"] <= p["loss_oof"]["affine_z"] + 1e-9
        checks["final_recovers_theta"] = bool(np.max(np.abs(np.asarray(a1["final_fit"]["tau5"]["theta"]) -
                                                            np.array([0.5, 0.5, 0.5, -1.0, 0.2]))) < 0.25)
        checks["all_variants_ran"] = set(a1["informative"]) == {v[0] for v in VARIANTS}
        # the per-frame contributions add up to the pooled loss
        key, cnt = build_table(sh, fr, "pred", fbp, fbg)
        cv = cv_eval(key, cnt, fr, (REF, CAND), np.ones(fr.n, bool))
        Ns = cv["N"].sum(0)
        den = float(np.where((Ns[..., 1] > 0) & (Ns[..., 0] > 0), 2 * Ns[..., 1], 0).sum())
        checks["contrib_sums_to_loss"] = abs(frame_contrib(cv, CAND).sum() / den -
                                             float(bal_loss(Ns, cv["CE"][CAND].sum(0)))) < 1e-12
        checks["cv_matches_analyse"] = abs(float(bal_loss(Ns, cv["CE"][REF].sum(0))) - p["loss_oof"][REF]) < 1e-9
        # pooled bal_loss == direct weighted log-loss on the held-out rows (two independent paths)
        frame = unpack(key, "frame")
        te = np.asarray(fr.cities)[frame] == "c1"
        g = G.g_value(REF, cv["fits"]["c1"][REF]["theta"], G.bin_score(unpack(key[te], "bin")),
                      unpack(key[te], "q") / G.L_Q, unpack(key[te], "zid"), N_Z)
        y = unpack(key[te], "cls")
        wt = G.balanced_weights(y, cnt[te], unpack(key[te], "zid") * G.N_BAL + unpack(key[te], "bal"), N_Z * G.N_BAL)
        sel = np.asarray(fr.cities) == "c1"
        checks["bal_loss_eq_direct"] = abs(G.wlogloss(g, y, wt) - float(bal_loss(cv["N"][sel].sum(0),
                                                                               cv["CE"][REF][sel].sum(0)))) < 1e-12
        # fold isolation: perturbing city c2 changes no fit trained without c2, and changes the others
        sh2, fr2 = _synth_run(tmp, "tau", 0, perturb_city="c2")
        k2, n2 = build_table(sh2, fr2, "pred", fbp, fbg)
        cv2 = cv_eval(k2, n2, fr2, (REF, CAND), np.ones(fr2.n, bool))
        checks["fold_isolation_heldout_unchanged"] = cv2["fits"]["c2"][CAND]["theta"] == cv["fits"]["c2"][CAND]["theta"]
        checks["fold_isolation_others_change"] = cv2["fits"]["c0"][CAND]["theta"] != cv["fits"]["c0"][CAND]["theta"]
        # determinism
        a1b = analyse(sh, fr, fbp, fbg, n_boot=200, variants=False, final=False)
        checks["deterministic"] = (a1b["primary"]["R"] == p["R"] and
                                   a1b["primary"]["frame_boot"] == p["frame_boot"] and
                                   a1b["primary"]["seq_boot"] == p["seq_boot"])
        # negative control: log-LR depends on the scale only -> FAIL
        sn, frn = _synth_run(tmp, "scale", 3)
        a3 = analyse(sn, frn, float(np.median(frn.vh_pred[frn.pred_ok])), float(np.nanmedian(frn.vh_gt)),
                     n_boot=200, variants=False, final=False)
        info["negative"] = {"R": a3["primary"]["R"], "frame_ci": a3["primary"]["frame_boot"]["ci95"],
                            "verdict": a3["decision"]["verdict"]}
        checks["negative_control_fail"] = a3["decision"]["verdict"] == "FAIL" and a3["primary"]["R"] < R_MIN

    # R1 comparison logic
    rec = {"image_id": "a", "bc": {"num_pos": 3, "tp_rel": [0.5, 0.25]}, "lat_ms": 1.0, "record_cpu_ms": 2.0,
           "pred_road_mask": "x/a.png", "pred_road_mask_sha256": "s0"}
    hdr = {k: 1 for k in R1_HEADER_KEYS}
    old = hdr | {"records": [rec]}
    same = hdr | {"records": [rec | {"lat_ms": 9.0, "record_cpu_ms": 8.0, "pred_road_mask": "y/a.png"}]}
    diff = hdr | {"records": [rec | {"bc": {"num_pos": 3, "tp_rel": [0.5, 0.375]}}]}
    msk = hdr | {"records": [rec | {"pred_road_mask_sha256": "s1"}]}
    hb = hdr | {"plan_sha256": 2, "records": [rec]}
    checks["r1_ignores_timing_and_path"] = r1_compare(old, same)["ok"]
    rd = r1_compare(old, diff)
    checks["r1_detects_value"] = (not rd["ok"]) and rd["mismatch_keys"] == {"bc": 1} and \
        rd["max_abs_diff_by_key"]["bc"] == 0.125
    checks["r1_detects_mask_sha"] = r1_compare(old, msk)["mismatch_keys"] == {"pred_road_mask_sha256": 1}
    checks["r1_detects_header"] = r1_compare(old, hb)["header_mismatch"] == ["plan_sha256"]
    checks = {k: bool(v) for k, v in checks.items()}
    ok = all(checks.values())
    print(json.dumps({"ok": ok, "n_checks": len(checks), "n_pass": sum(checks.values()), "checks": checks,
                      "info": info, "seconds": round(time.time() - t0, 1)}, indent=1, default=float))
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ run
def load_frames() -> tuple[Frames, list[dict[str, Any]], dict[str, Any]]:
    if sha256_file(MANIFEST) != MANIFEST_SHA256:
        raise SystemExit("manifest sha256 mismatch")
    items = json.loads(MANIFEST.read_text())["items"]
    if len(items) != N_FRAMES:
        raise SystemExit(f"{len(items)} manifest items != {N_FRAMES}")
    if sha256_file(H_TAU1C_JSON) != H_TAU1C_JSON_SHA256:
        raise SystemExit("H-tau1c result sha256 mismatch")
    h1c = json.loads(H_TAU1C_JSON.read_text())
    pf = {r["image_id"]: r for r in h1c["per_frame"]}
    if set(pf) != {it["image_id"] for it in items}:
        raise SystemExit("H-tau1c per-frame ids != manifest ids")
    vp = np.array([pf[it["image_id"]]["geom_pred"]["v_h"] if pf[it["image_id"]]["geom_pred"]["ok"] else np.nan
                   for it in items], dtype=np.float64)
    vg = np.array([np.nan if pf[it["image_id"]]["v_h_gt"] is None else pf[it["image_id"]]["v_h_gt"]
                   for it in items], dtype=np.float64)
    fb = float(np.median(vp[np.isfinite(vp)]))
    if fb != V_H_FALLBACK or h1c["fallback_in_sample"]["v_h"] != V_H_FALLBACK:
        raise SystemExit(f"fallback v_h {fb} != pinned {V_H_FALLBACK}")
    fr = Frames([it["image_id"] for it in items], [it["seq_id"] for it in items], [it["city"] for it in items], vp, vg)
    return fr, items, {"h_tau1c_sha256": H_TAU1C_JSON_SHA256, "n_pred_ok": int(np.isfinite(vp).sum()),
                       "n_gt_ok": int(np.isfinite(vg).sum()), "v_h_fallback_pred": fb,
                       "v_h_fallback_gt": float(np.median(vg[np.isfinite(vg)]))}


def load_scales(fr: Frames) -> tuple[list[tuple[RH.RowHist, np.ndarray, int, float]], dict[str, Any], dict[str, Any]]:
    gid = {iid: i for i, iid in enumerate(fr.image_ids)}
    shards, r1, prov = [], {}, {}
    for zid, sc in enumerate(SCALES):
        new = [read_shard(WS / p, s) for p, s in sc["new"].items()]
        old = [read_shard(WS / p, s) for p, s in sc["old"].items()]
        r1[sc["name"]] = [r1_compare(o, n) for o, n in zip(old, new)]
        seen: list[str] = []
        for (p, s), hd in zip(sc["new"].items(), new):
            if hd["z"] != sc["z"] or hd["mode"] != sc["mode"] or not hd["plan_sha256"].startswith(sc["plan"]) or \
                    hd["manifest_sha256"] != MANIFEST_SHA256 or hd["worker_git_dirty"]:
                raise SystemExit(f"{p}: header does not match the pinned plan")
            rh_meta = hd["row_hist"]
            rp = WS / rh_meta["path"]
            if sha256_file(rp) != rh_meta["file_sha256"]:
                raise SystemExit(f"{rp}: file sha256 != header")
            rh = RH.load(rp, expect_content_sha256=rh_meta["content_sha256"])
            recs = {r["image_id"]: r for r in hd["records"]}
            if rh.image_ids != hd["image_ids"] or set(recs) != set(rh.image_ids):
                raise SystemExit(f"{rp}: frame order / coverage differs from its shard")
            for i, iid in enumerate(rh.image_ids):
                g = gid[iid]
                if rh.seq_ids[i] != fr.seq_ids[g] or tuple(rh.hw[i]) != (H_IMG, W_IMG):
                    raise SystemExit(f"{iid}: seq id / shape mismatch")
                bc = recs[iid]["bc"]
                if int(rh.totals[i, 0]) != int(bc["num_neg"]) or int(rh.totals[i, 1]) != int(bc["num_pos"]):
                    raise SystemExit(f"{iid}: row-hist totals != record bc")
            seen += rh.image_ids
            shards.append((rh, np.array([gid[i] for i in rh.image_ids]), zid, float(sc["z"])))
            prov[p] = {"sha256": s, "row_hist": rh_meta["path"], "row_hist_file_sha256": rh_meta["file_sha256"],
                       "row_hist_content_sha256": rh_meta["content_sha256"], "worker_git_sha": hd["worker_git_sha"],
                       "worker_queue_job": hd["worker_queue_job"]}
        if sorted(seen) != sorted(fr.image_ids):
            raise SystemExit(f"{sc['name']}: shards do not cover the 484 manifest frames exactly once")
    return shards, r1, prov


def cmd_run(args: argparse.Namespace) -> int:
    t0 = time.time()
    sha, dirty = git_state()
    if dirty and args.mode != "disabled":
        raise SystemExit("refusing a logged run from a dirty tree (commit first)")
    gst = G.self_test()
    if not gst["ok"]:
        raise SystemExit(f"g_calib self-test failed: {gst['checks']}")
    fr, items, fprov = load_frames()
    shards, r1, sprov = load_scales(fr)
    r1_ok = all(x["ok"] for v in r1.values() for x in v)
    print(json.dumps({"R1_ok": r1_ok, "R1": r1}, indent=1, default=float), flush=True)   # R1 before any fit
    res = analyse(shards, fr, fprov["v_h_fallback_pred"], fprov["v_h_fallback_gt"])
    script_sha = sha256_file(Path(__file__))
    out = {"what": f"METHOD {HYP}: tau-conditioned LR calibration g(s,tau) vs per-scale g0(s,z) on DEV-synth v1",
           "script": str(Path(__file__).relative_to(WS)), "script_sha256": script_sha,
           "g_calib_sha256": sha256_file(WS / "src/roadobs/method/g_calib.py"),
           "row_hist_sha256": sha256_file(WS / "src/roadobs/method/row_hist.py"),
           "tau_sha256": sha256_file(WS / "src/roadobs/method/tau.py"), "git_sha": sha, "git_dirty": dirty,
           "constants": {"R_MIN": R_MIN, "N_BOOT": N_BOOT, "SEED": SEED, "AGREE_PX": AGREE_PX, "L_Q": G.L_Q,
                         "BAL_LO": G.BAL_LO, "BAL_W": G.BAL_W, "N_BAL": G.N_BAL, "REF": REF, "CAND": CAND,
                         "z": [sc["z"] for sc in SCALES]},
           "inputs": {"manifest_sha256": MANIFEST_SHA256, **fprov, "shards": sprov},
           "g_calib_self_test_ok": gst["ok"], "R1_ok": r1_ok, "R1": r1, **res,
           "per_frame": [{"image_id": fr.image_ids[i], "seq_id": fr.seq_ids[i], "city": fr.cities[i],
                          "pred_ok": bool(fr.pred_ok[i]), "v_h_pred": None if not fr.pred_ok[i] else fr.vh_pred[i]}
                         for i in range(fr.n)],
           "seconds": round(time.time() - t0, 1)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"METHOD-{HYP}-fit.json"
    out_path.write_text(json.dumps(out, indent=1, default=float))
    prim = res["primary"]
    brief = {"verdict": res["decision"]["verdict"], "g_method": res["decision"]["g_method"], "R": prim["R"],
             "frame_ci95": prim["frame_boot"]["ci95"], "seq_ci95": prim["seq_boot"]["ci95"],
             "loss_oof": prim["loss_oof"], "per_city_R": {c: v["R"] for c, v in prim["per_city"].items()},
             "informative_R": {k: v["R"] for k, v in res["informative"].items()}, "R1_ok": r1_ok,
             "out": str(out_path.relative_to(WS)), "sha256": sha256_file(out_path), "seconds": out["seconds"]}
    print(json.dumps(brief, indent=1, default=float), flush=True)
    if args.mode == "disabled":
        return 0

    from roadobs.tracking import ForgeRun, collect_provenance

    prov = collect_provenance(manifest_path=MANIFEST)
    metrics: dict[str, Any] = {"R": prim["R"], "R_frame_ci95_lo": prim["frame_boot"]["ci95"][0],
                               "R_frame_ci95_hi": prim["frame_boot"]["ci95"][1],
                               "R_seq_ci95_lo": prim["seq_boot"]["ci95"][0], "R_seq_ci95_hi": prim["seq_boot"]["ci95"][1],
                               "R_frame_p_le0": prim["frame_boot"]["p_le0"], "R_seq_p_le0": prim["seq_boot"]["p_le0"],
                               "R_tau5_z_vs_affine_z": prim["R_tau5_z_vs_affine_z"], "R1_ok": float(r1_ok),
                               "pass": float(res["decision"]["verdict"] == "PASS"), "seconds": out["seconds"],
                               "converged_all": float(prim["converged_all"])}
    metrics |= {f"loss_oof_{m}": v for m, v in prim["loss_oof"].items()}
    metrics |= {f"R_city_{c}": v["R"] for c, v in prim["per_city"].items()}
    metrics |= {f"sens_{k}_R": v["R"] for k, v in res["informative"].items()}
    metrics |= {f"final_tau5_{n}": t for n, t in zip(res["final_fit"]["tau5"]["names"],
                                                     res["final_fit"]["tau5"]["theta"])}
    per_image = [{"image_id": fr.image_ids[i], "seq_id": fr.seq_ids[i], "city": fr.cities[i],
                  "pred_ok": bool(fr.pred_ok[i]), "contrib_ref": res["per_frame_contrib"][REF][i],
                  "contrib_cand": res["per_frame_contrib"][CAND][i]} for i in range(fr.n)]
    with ForgeRun(stage="debug", task_id=f"METHOD-{HYP}-fit", agent=args.agent, split="DEV-synth-v1",
                  prereg_id="METHOD", provenance=prov, mode=args.mode,
                  tags=("method:g", f"hyp:{HYP}", f"verdict:{res['decision']['verdict']}", "pi:0"),
                  config={"hypothesis": HYP, "kind": "calibration-fit", "script_sha256": script_sha,
                          "g_calib_sha256": out["g_calib_sha256"], "rule": res["decision"]["rule"],
                          "verdict": res["decision"]["verdict"], "constants": out["constants"]}) as run:
        run.log_artifact_file(out_path, name=f"METHOD-{HYP}-fit", artifact_type="diagnostic")
        run.finalize(n_evaluated=fr.n, n_manifest=len(items), metrics=metrics, per_image=per_image,
                     allow_nan_keys=[k for k, v in metrics.items() if isinstance(v, float) and math.isnan(v)])
        print(f"[{HYP}] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("self-test").set_defaults(fn=cmd_self_test)
    r = sub.add_parser("run")
    r.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    r.add_argument("--agent", default="claude")
    r.set_defaults(fn=cmd_run)
    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
