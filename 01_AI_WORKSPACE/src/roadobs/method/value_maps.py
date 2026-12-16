"""METHOD VoI / step V-01a: native value maps for the common selection engine (no data, no model).

``coord/DECISIONS.md`` AMD-METHOD-V-01a. Every data-dependent selector is ``windows.greedy_cover(value, native
candidate rects, K, gamma)``; selectors differ **only** by the native value map ``value >= 0`` built here from the
coarse ``z_low`` pass (deploy-time, label-free), plus one GT oracle kept for diagnostics. All hyperparameters of
the arms (``gamma``, ``K``, ``tau0``, weight floor, ROI rule) are fixed in this file **before** any value map is
computed on data; ``sigma(tau)`` (2 numbers) and the ``z = 2`` affine calibration are fitted in V-01b on DEV-synth
with leave-one-city-out folds, never on the frames they are evaluated on.

Inputs per frame (coarse pass only)
-----------------------------------
* ``g_c``  : the coarse llr read back to native ``1024 x 2048`` and calibrated with the frozen ``affine_z`` at
  ``z_low`` (``g_maps.calibrated_map``; ``g_METHOD = affine_z``, RES-METHOD-G-02).
* ``road_c``: the frozen segmentor's road prediction of the same coarse pass (native, bool).
* ``v_h``  : ``tau.fit_road_geometry(road_c)`` horizon (``horizon`` estimator, H-tau1c); if the fit is not ok the
  driver passes the single pinned label-free fallback ``415.76`` (median of the 463 ok H-tau1c predicted-road
  fits at ``z = 1``; the one value the V-01b capture and V-01b-fit use, AMD-METHOD-V-01b-02, audit #28 obs. 2).
* ``t``    : the decision threshold in calibrated units = ``affine_z`` at ``z = 1`` of the D0 operating point
  ``t* = -4.508`` (``~0.935``), pinned by the driver from the sha-pinned H-g1 result.

ROI (``coarse_roi``)
--------------------
Obstacles lie on the road, and SMIYC-style labels make everything off-road void, so a window spent off-road buys
nothing. ROI = per-row span ``[left, right]`` of ``tau.fill_road_mask(road_c)`` (holes filled, components with
``>= 10 %`` of the largest kept): an obstacle the segmentor marks "not road" is inside the span unless it is the
extreme pixel of its row (declared limitation: an obstacle notching the road border is outside the ROI; the
fixed comparators SAHI / uniform are ROI-free and keep it). Empty road -> ``fallback_roi`` = rows ``v >= v_h``.

Value maps (zero outside the ROI, finite, >= 0)
-----------------------------------------------
* ``const``  : ``1``. Control (audit iter #26 obs. 2): geometry + ROI with no information in the map.
* ``band``   : ``1[tau_c(v) < TAU0_BAND]`` with ``tau_c(v) = tau(v; z_low)`` (``horizon``) and ``TAU0_BAND = 1``
  token: rows where the reference obstacle (``h_ref``) is below one ViT-14 token at the coarse scale, i.e. not
  resolvable there (it spans ~4 tokens at ``z = 2``). With ``v_h`` known this is ``v < v_h + 14 / (z_low C_H)``,
  ~110 rows below the horizon. Run with ``gamma = 0``: it covers the band once and stops (efficiency arm, Plan
  A-lite "bandă fixă").
* ``unc``    : ``Phi(-|g_c - t| / sigma_bar)``: probability that the fine pass flips the coarse decision under a
  Gaussian change of the calibrated score with one pooled ``sigma_bar`` (top-K uncertainty, no ``tau``).
* ``voi``    : ``w(v) * Phi(-|g_c - t| / sigma(tau_c(v)))`` (council round 2, §VoI), ``sigma(tau) = exp(g0 + g1 ln
  tau)`` = spread of ``g_fine - g_coarse`` per ``tau`` bin, with ``ln tau`` clipped to the ``[ln_tau_min,
  ln_tau_max]`` of the fit (AMD-METHOD-V-01b; required arguments since AMD-METHOD-V-01c-2a), ``w(v) =(HPX_EVAL_MIN / max(hpx(v), HPX_EVAL_MIN))^2``
  with ``hpx(v) = C_H (v - v_h)``: an object's area grows as ``hpx^2``, so ``w`` gives every reference object the
  same total mass. Floor ``HPX_EVAL_MIN = sqrt(50)`` px: the SMIYC evaluator drops components below 50 px, so a
  smaller object cannot count and the weight stops growing there (without it ``w`` diverges at the horizon).
  ``voi`` with ``g1 = 0`` is exactly ``w * unc`` (the tau-ablation of the map).
* ``oracle`` : GT obstacle components (8-connected), value ``1 / area`` on each component (every object total mass
  1). Diagnostic only (uses labels), never a deployable arm.

Arms (``ARMS``; fixed now, every one counts as a configuration where it is evaluated)
-------------------------------------------------------------------------------------
Equal budget ``K = 41`` (cost ``4 + K <= 45 = N_DD``) and one efficiency point ``K = K_EFF = 18`` (cost 22, ``<= 50 %``
of ``N_DD``, Plan A-lite). Data-dependent arms use ``gamma = GAMMA_ENSEMBLE = 0.5`` (the 2nd coverage of a pixel is
worth half the 1st: after the ROI is covered the rest of the budget goes to overlap / ensembling where the map is
high, as the upstream stride-140 loop ensembles everywhere); ``band`` uses ``gamma = 0``.

Pure numpy / scipy, CPU only. ``self_test()``: synthetic frames only (no data, no model).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Final

import numpy as np
from scipy import ndimage
from scipy.special import ndtr

from roadobs.method import tau as T
from roadobs.method import windows as W

TAU0_BAND: Final[float] = 1.0                   # tokens at z_low
MIN_COMPONENT_PX: Final[int] = 50               # SMIYC evaluator: predicted components < 50 px are dropped
HPX_EVAL_MIN: Final[float] = math.sqrt(MIN_COMPONENT_PX)
GAMMA_ENSEMBLE: Final[float] = 0.5
K_EFF: Final[int] = 18                          # 4 + 18 = 22 <= 0.5 * 45
VALUE_KINDS: Final[tuple[str, ...]] = ("const", "band", "unc", "voi", "oracle")

ARMS: Final[dict[str, dict[str, Any]]] = {
    # fixed comparators (ROI-free)
    "uniform_K41": {"kind": "fixed", "layout": "uniform", "k_max": W.K_MAX},
    "sahi": {"kind": "fixed", "layout": "sahi"},
    "uniform_K18": {"kind": "fixed", "layout": "uniform", "k_max": K_EFF},
    # data-dependent selectors: greedy_cover on a value map
    "const_K41": {"kind": "greedy", "value": "const", "gamma": GAMMA_ENSEMBLE, "k_max": W.K_MAX},
    "band": {"kind": "greedy", "value": "band", "gamma": 0.0, "k_max": W.K_MAX},
    "unc_K41": {"kind": "greedy", "value": "unc", "gamma": GAMMA_ENSEMBLE, "k_max": W.K_MAX},
    "voi_K41": {"kind": "greedy", "value": "voi", "gamma": GAMMA_ENSEMBLE, "k_max": W.K_MAX},
    "const_K18": {"kind": "greedy", "value": "const", "gamma": GAMMA_ENSEMBLE, "k_max": K_EFF},
    "unc_K18": {"kind": "greedy", "value": "unc", "gamma": GAMMA_ENSEMBLE, "k_max": K_EFF},
    "voi_K18": {"kind": "greedy", "value": "voi", "gamma": GAMMA_ENSEMBLE, "k_max": K_EFF},
    # diagnostic (labels)
    "oracle_K41": {"kind": "greedy", "value": "oracle", "gamma": GAMMA_ENSEMBLE, "k_max": W.K_MAX,
                   "diagnostic": True},
}


# --------------------------------------------------------------------------------------
# ROI and per-row geometry
# --------------------------------------------------------------------------------------
def coarse_roi(road_c: np.ndarray) -> np.ndarray | None:
    """Per-row span of the hole-filled kept road components (bool ``(H, W)``); ``None`` if no road is predicted."""
    road = np.asarray(road_c)
    if road.ndim != 2:
        raise ValueError(f"road mask must be 2-D, got shape {road.shape}")
    m = T.fill_road_mask(road.astype(bool, copy=False))
    if not m.any():
        return None
    sp = T.row_spans(m, trunc_margin=0)
    cols = np.arange(m.shape[1])[None, :]
    return sp["has"][:, None] & (cols >= sp["left"][:, None]) & (cols <= sp["right"][:, None])


def fallback_roi(h: int, w: int, v_h: float) -> np.ndarray:
    """Rows at or below the horizon (used only when the coarse pass predicts no road)."""
    if not math.isfinite(v_h):
        raise ValueError("v_h must be finite")
    return np.broadcast_to(np.arange(h, dtype=np.float64)[:, None] >= v_h, (h, w)).copy()


def tau_coarse(v_h: float, h: int = W.H_IMG) -> np.ndarray:
    """``tau(v; z_low)`` per native row (``horizon`` estimator, 1-px floor of ``tau.py``)."""
    if not math.isfinite(v_h):
        raise ValueError("v_h must be finite")
    return T.tau_rows("horizon", h, W.Z_LOW, None, v_h_fallback=float(v_h))


def mass_weight(v_h: float, h: int = W.H_IMG) -> np.ndarray:
    """``w(v) = (HPX_EVAL_MIN / max(C_H (v - v_h), HPX_EVAL_MIN))^2`` in ``(0, 1]``, per native row."""
    if not math.isfinite(v_h):
        raise ValueError("v_h must be finite")
    hpx = np.maximum(T.C_H * (np.arange(h, dtype=np.float64) - float(v_h)), HPX_EVAL_MIN)
    return (HPX_EVAL_MIN / hpx) ** 2


def sigma_tau(tau: np.ndarray, gamma0: float, gamma1: float) -> np.ndarray:
    if not (math.isfinite(gamma0) and math.isfinite(gamma1)):
        raise ValueError("sigma(tau) parameters must be finite")
    t = np.asarray(tau, dtype=np.float64)
    if not (np.isfinite(t).all() and (t > 0).all()):
        raise ValueError("tau must be finite and positive")
    return np.exp(gamma0 + gamma1 * np.log(t))


def sigma_tau_clipped(tau: np.ndarray, gamma0: float, gamma1: float, ln_tau_min: float,
                      ln_tau_max: float) -> np.ndarray:
    """``sigma(tau)`` with ``ln tau`` clipped to the fit's ``[ln_tau_min, ln_tau_max]`` (AMD-METHOD-V-01b, at application).

    Same arithmetic as ``scripts/method_v01b_fit.sigma_apply`` (``exp`` of the clipped ``ln tau`` fed to
    ``sigma_tau``), so the sigma applied to a frame is the one the fit's held-out NLL used, bit for bit
    (AMD-METHOD-V-01c-2a). The range must be finite: there is no way to switch the clip off.
    """
    if not (math.isfinite(ln_tau_min) and math.isfinite(ln_tau_max) and ln_tau_min <= ln_tau_max):
        raise ValueError(f"ln tau clip range must be finite with min <= max, got [{ln_tau_min}, {ln_tau_max}]")
    t = np.asarray(tau, dtype=np.float64)
    if not (np.isfinite(t).all() and (t > 0).all()):
        raise ValueError("tau must be finite and positive")
    return sigma_tau(np.exp(np.clip(np.log(t), ln_tau_min, ln_tau_max)), gamma0, gamma1)


def flip_prob(g_c: np.ndarray, t: float, sigma: np.ndarray | float) -> np.ndarray:
    """``Phi(-|g_c - t| / sigma)``: probability that a Gaussian change of the calibrated score crosses ``t``."""
    s = np.asarray(sigma, dtype=np.float64)
    if not (np.isfinite(s).all() and (s > 0).all()):
        raise ValueError("sigma must be finite and positive")
    return ndtr(-np.abs(np.asarray(g_c, dtype=np.float64) - float(t)) / s)


def _check(g_c: np.ndarray | None, roi: np.ndarray, t: float | None = None) -> None:
    if roi.ndim != 2 or roi.dtype != bool:
        raise ValueError("roi must be a 2-D bool array")
    if g_c is not None:
        if g_c.shape != roi.shape:
            raise ValueError(f"g_c shape {g_c.shape} != roi shape {roi.shape}")
        if not np.isfinite(g_c).all():
            raise ValueError("g_c must be finite (no skipped / NaN pixels)")
    if t is not None and not math.isfinite(t):
        raise ValueError("t must be finite")


# --------------------------------------------------------------------------------------
# value maps
# --------------------------------------------------------------------------------------
def value_const(roi: np.ndarray) -> np.ndarray:
    _check(None, roi)
    return roi.astype(np.float64)


def value_band(roi: np.ndarray, v_h: float, tau0: float = TAU0_BAND) -> np.ndarray:
    _check(None, roi)
    if not (tau0 > 0 and math.isfinite(tau0)):
        raise ValueError("tau0 must be positive and finite")
    band = tau_coarse(v_h, roi.shape[0]) < tau0
    return (roi & band[:, None]).astype(np.float64)


def value_unc(g_c: np.ndarray, roi: np.ndarray, t: float, sigma_bar: float) -> np.ndarray:
    _check(g_c, roi, t)
    return np.where(roi, flip_prob(g_c, t, sigma_bar), 0.0)


def value_voi(g_c: np.ndarray, roi: np.ndarray, t: float, v_h: float, gamma0: float, gamma1: float, *,
              ln_tau_min: float, ln_tau_max: float) -> np.ndarray:
    """``w(v) * Phi(-|g_c - t| / sigma(tau_c(v)))`` in the ROI; ``ln tau_c`` clipped to the fit range (required)."""
    _check(g_c, roi, t)
    h = roi.shape[0]
    sig = sigma_tau_clipped(tau_coarse(v_h, h), gamma0, gamma1, ln_tau_min, ln_tau_max)[:, None]
    w = mass_weight(v_h, h)[:, None]
    return np.where(roi, w * flip_prob(g_c, t, sig), 0.0)


def value_oracle(gt_obstacle: np.ndarray) -> np.ndarray:
    """GT components (8-connected), ``1 / area`` on each: every object has total mass 1. Diagnostic only."""
    m = np.asarray(gt_obstacle)
    if m.ndim != 2:
        raise ValueError("gt mask must be 2-D")
    lab, n = ndimage.label(m.astype(bool, copy=False), structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return np.zeros(m.shape, dtype=np.float64)
    area = np.bincount(lab.ravel(), minlength=n + 1).astype(np.float64)
    inv = np.zeros(n + 1, dtype=np.float64)
    inv[1:] = 1.0 / area[1:]
    return inv[lab]


# --------------------------------------------------------------------------------------
# arms
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _candidates() -> tuple[tuple[W.Rect, ...], tuple[W.Rect, ...]]:
    cands = tuple(W.candidate_windows(W.Z_FINE))
    return cands, tuple(W.native_rect(r, W.Z_FINE) for r in cands)


def select_arm(arm: str, value: np.ndarray | None = None) -> dict[str, Any]:
    """Fine windows (zoomed coordinates at ``z = 2``) and cost of ``arm``; greedy arms need their value map."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {sorted(ARMS)}")
    spec = ARMS[arm]
    if spec["kind"] == "fixed":
        if value is not None:
            raise ValueError(f"fixed arm {arm!r} takes no value map")
        rects = W.uniform_windows(spec["k_max"]) if spec["layout"] == "uniform" else W.sahi_windows()
        return {"arm": arm, "selected": None, "rects": list(rects), "n_fine": len(rects),
                "cost": W.arm_cost(len(rects)), "objective": None}
    if value is None:
        raise ValueError(f"greedy arm {arm!r} needs a value map")
    if value.shape != (W.H_IMG, W.W_IMG):
        raise ValueError(f"value map must be native {W.H_IMG}x{W.W_IMG}, got {value.shape}")
    cands, native = _candidates()
    res = W.greedy_cover(value, native, spec["k_max"], spec["gamma"])
    rects = [cands[k] for k in res["selected"]]
    return {"arm": arm, "selected": res["selected"], "rects": rects, "n_fine": len(rects),
            "cost": W.arm_cost(len(rects)), "objective": res["objective"]}


# --------------------------------------------------------------------------------------
# self-test (synthetic; no data, no model)
# --------------------------------------------------------------------------------------
def _box(h: int, w: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def _covers(rect_native: Sequence[int], y0: int, y1: int, x0: int, x1: int) -> bool:
    a, b, c, d = rect_native
    return a <= y0 and y1 <= b and c <= x0 and x1 <= d


def self_test() -> dict[str, Any]:
    H, Wd = W.H_IMG, W.W_IMG
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    v_h, t = 415.0, 0.935
    road = T._trapezoid(H, Wd, v_h, 2.0, Wd / 2)

    # --- pins (declared before data) ---
    checks["pin_constants"] = (TAU0_BAND == 1.0 and HPX_EVAL_MIN == math.sqrt(50.0) and GAMMA_ENSEMBLE == 0.5
                               and K_EFF == 18 and W.N_COARSE + K_EFF <= 0.5 * W.N_DD and W.K_MAX == 41)
    checks["pin_arms"] = (sorted(ARMS) == sorted(["uniform_K41", "sahi", "uniform_K18", "const_K41", "band",
                                                  "unc_K41", "voi_K41", "const_K18", "unc_K18", "voi_K18",
                                                  "oracle_K41"])
                          and all(a.get("value") in (None, *VALUE_KINDS) for a in ARMS.values())
                          and [a for a, s in ARMS.items() if s.get("diagnostic")] == ["oracle_K41"])
    fixed = {a: select_arm(a) for a in ("uniform_K41", "sahi", "uniform_K18")}
    info["fixed_cost"] = {a: r["cost"] for a, r in fixed.items()}
    checks["fixed_costs"] = info["fixed_cost"] == {"uniform_K41": 44, "sahi": 29, "uniform_K18": 20}

    # --- ROI ---
    hole = _box(H, Wd, 600, 640, 1000, 1040)
    blob = _box(H, Wd, 100, 110, 100, 110)                   # spurious far blob (< 10 % of the road)
    notch = _box(H, Wd, 800, 820, 0, Wd)
    notch &= road
    lft = np.argmax(road[800:820], axis=1)
    notch_edge = np.zeros_like(road)
    for i, l0 in enumerate(lft):
        notch_edge[800 + i, l0:l0 + 15] = True
    road_obs = (road & ~hole & ~notch_edge) | blob
    roi = coarse_roi(road_obs)
    checks["roi_fills_interior_hole"] = roi is not None and bool(roi[hole].all())
    checks["roi_drops_spurious_blob"] = roi is not None and not roi[blob].any()
    checks["roi_contains_road"] = roi is not None and bool(roi[road & ~notch_edge].all())
    checks["roi_edge_notch_excluded_documented"] = roi is not None and not roi[notch_edge].any()
    checks["roi_empty_is_none"] = coarse_roi(np.zeros((H, Wd), dtype=bool)) is None
    fb = fallback_roi(H, Wd, v_h)
    checks["fallback_roi_rows"] = bool(fb[415:].all()) and not fb[:415].any() \
        and bool(fallback_roi(H, Wd, 415.5)[416:].all()) and not fallback_roi(H, Wd, 415.5)[:416].any()
    roi = coarse_roi(road)
    assert roi is not None
    checks["roi_trapezoid_exact"] = bool((roi == road).all())

    # --- per-row geometry ---
    tc = tau_coarse(v_h, H)
    ref = T.tau_rows("horizon", H, W.Z_LOW, T.fit_road_geometry(road))
    geom = T.fit_road_geometry(road)
    info["fit_v_h"] = geom.v_h
    checks["tau_coarse_matches_tau_py"] = bool(np.allclose(tc, T.tau_rows("horizon", H, W.Z_LOW, None,
                                                                          v_h_fallback=v_h), rtol=0, atol=0)) \
        and abs(geom.v_h - v_h) < 1.0 and bool(np.allclose(tc, ref, atol=0.02))
    wv = mass_weight(v_h, H)
    checks["mass_weight_range"] = bool((wv > 0).all() and (wv <= 1).all() and (wv[:444] == 1).all()
                                       and np.all(np.diff(wv[444:]) < 0))
    sums = []
    for vc in (520, 700, 900):
        side = int(round(T.C_H * (vc - v_h)))
        y0, x0 = vc - side // 2, Wd // 2 - side // 2
        sums.append(float(wv[y0:y0 + side].sum() * side))
    info["ref_object_mass"] = sums
    checks["mass_equalised"] = all(abs(s / MIN_COMPONENT_PX - 1) < 0.25 for s in sums)
    vb = value_band(roi, v_h)
    band_rows = np.flatnonzero(vb.any(axis=1))
    v_edge = v_h + T.PATCH_PX * TAU0_BAND / (W.Z_LOW * T.C_H)
    info["band_rows"] = [int(band_rows.min()), int(band_rows.max())]
    checks["band_rows_exact"] = (int(band_rows.max()) == int(math.ceil(v_edge)) - 1
                                 and tc[band_rows.max()] < 1.0 <= tc[band_rows.max() + 1]
                                 and int(band_rows.min()) == 416 and bool((vb[band_rows] == roi[band_rows]).all()))

    # --- flip probability / maps ---
    g = np.linspace(-6, 6, 13)
    fp = flip_prob(g, 0.0, 1.5)
    checks["flip_prob"] = (fp[6] == 0.5 and bool(np.all(np.diff(fp[6:]) < 0)) and bool(np.allclose(fp, fp[::-1]))
                           and abs(float(fp[0]) - 0.5 * math.erfc(6 / 1.5 / math.sqrt(2))) < 1e-15)
    rng = np.random.default_rng(0)
    g_c = t + rng.normal(0, 3, size=(H, Wd))
    # V-01b-fit ``final`` values rounded (AMD-METHOD-V-01c-1); the driver passes ``fusion.load_params`` ones
    G0F, G1F, LOF, HIF = 1.57518, 0.02372, -0.453, 2.492
    clip = {"ln_tau_min": LOF, "ln_tau_max": HIF}
    maps = {"const": value_const(roi), "band": vb, "unc": value_unc(g_c, roi, t, 1.2),
            "voi": value_voi(g_c, roi, t, v_h, 0.1, -0.3, **clip)}
    checks["maps_valid"] = all(np.isfinite(m).all() and (m >= 0).all() and not m[~roi].any()
                               and m.shape == (H, Wd) for m in maps.values())
    voi0 = value_voi(g_c, roi, t, v_h, math.log(1.2), 0.0, **clip)
    checks["voi_g1_zero_is_w_times_unc"] = bool(np.allclose(voi0, wv[:, None] * maps["unc"], rtol=1e-15, atol=0))

    # --- sigma(tau) clip at application (AMD-METHOD-V-01b, repaired in AMD-METHOD-V-01c-2a) ---
    lo_t, hi_t = math.exp(LOF), math.exp(HIF)
    grid = np.exp(np.linspace(-4.0, 4.0, 801))
    s_cl = sigma_tau_clipped(grid, G0F, G1F, LOF, HIF)
    s_raw = sigma_tau(grid, G0F, G1F)
    inside = (grid > lo_t * (1 + 1e-12)) & (grid < hi_t * (1 - 1e-12))
    below, above = grid < lo_t * (1 - 1e-12), grid > hi_t * (1 + 1e-12)
    checks["sigma_clip_inside_is_unclipped"] = bool(inside.sum() >= 250
                                                    and np.allclose(s_cl[inside], s_raw[inside], rtol=1e-14, atol=0))
    checks["sigma_clip_flat_outside"] = bool(
        below.sum() > 100 and above.sum() > 100
        and np.ptp(s_cl[below]) == 0 and np.ptp(s_cl[above]) == 0
        and abs(s_cl[below][0] / math.exp(G0F + G1F * LOF) - 1) < 1e-14
        and abs(s_cl[above][0] / math.exp(G0F + G1F * HIF) - 1) < 1e-14
        and not np.allclose(s_cl[below], s_raw[below], rtol=1e-3) and not np.allclose(s_cl[above], s_raw[above], rtol=1e-3))
    checks["sigma_clip_degenerate_range"] = bool(np.ptp(sigma_tau_clipped(grid, G0F, G1F, 0.5, 0.5)) == 0)
    # value_voi uses the clipped sigma, per row: independent float64 reference on the synthetic frame
    lt_rows = np.log(tc)
    sig_ref = np.exp(G0F + G1F * np.minimum(np.maximum(lt_rows, LOF), HIF))
    ref_voi = np.where(roi, wv[:, None] * ndtr(-np.abs(g_c - t) / sig_ref[:, None]), 0.0)
    vf = value_voi(g_c, roi, t, v_h, G0F, G1F, **clip)
    checks["voi_rows_clipped_reference"] = bool(np.allclose(vf, ref_voi, rtol=1e-12, atol=0))
    # discrimination at the real geometry: ROI rows just below the horizon have ln tau_c < LOF
    near = roi.any(axis=1) & (lt_rows < LOF)
    far_ok = roi.any(axis=1) & (lt_rows >= LOF) & (lt_rows <= HIF)
    v_raw = np.where(roi, wv[:, None] * flip_prob(g_c, t, sigma_tau(tc, G0F, G1F)[:, None]), 0.0)
    info["clip_rows_affected_in_roi"] = int(near.sum())
    info["sigma_near_horizon_raw_vs_clipped"] = [float(sigma_tau(tc, G0F, G1F)[near].min()),
                                                 float(sigma_tau_clipped(tc, G0F, G1F, LOF, HIF)[near].min())]
    checks["voi_clip_matters_near_horizon"] = bool(
        near.sum() >= 20 and not np.array_equal(vf[near], v_raw[near])
        and np.allclose(vf[far_ok], v_raw[far_ok], rtol=1e-14, atol=0))
    try:
        value_voi(g_c, roi, t, v_h, G0F, G1F)  # type: ignore[call-arg]
        checks["voi_requires_clip_range"] = False
    except TypeError:
        checks["voi_requires_clip_range"] = True
    gt = _box(H, Wd, 430, 440, 1000, 1012) | _box(H, Wd, 880, 950, 900, 1000)
    vo = value_oracle(gt)
    lab, n = ndimage.label(gt, structure=np.ones((3, 3), dtype=bool))
    checks["oracle_unit_mass"] = n == 2 and bool(np.allclose(ndimage.sum(vo, lab, [1, 2]), 1.0, atol=1e-12)) \
        and not vo[~gt].any() and not value_oracle(np.zeros((4, 4), bool)).any()

    # --- end-to-end selection on a synthetic frame: far small object vs near big object, both uncertain ---
    small, big = (430, 440, 1000, 1012), (880, 950, 900, 1000)
    g_s = np.full((H, Wd), t - 6.0)
    g_s[small[0]:small[1], small[2]:small[3]] = t
    g_s[big[0]:big[1], big[2]:big[3]] = t
    m_voi = value_voi(g_s, roi, t, v_h, 0.0, 0.0, **clip)
    m_unc = value_unc(g_s, roi, t, 1.0)
    r_voi = select_arm("voi_K41", m_voi)
    r_unc = select_arm("unc_K41", m_unc)
    _, native = _candidates()
    checks["voi_first_pick_far_small"] = _covers(native[r_voi["selected"][0]], *small)
    checks["unc_first_pick_near_big"] = _covers(native[r_unc["selected"][0]], *big)
    # negative control: inverted perspective weight prefers the near object -> the check above discriminates
    inv = np.where(roi, (1.0 / mass_weight(v_h, H))[:, None] * flip_prob(g_s, t, 1.0), 0.0)
    r_inv = W.greedy_cover(inv, list(native), 1, 0.5)
    checks["neg_control_inverted_weight"] = not _covers(native[r_inv["selected"][0]], *small)
    r4 = select_arm("voi_K41", 4.0 * m_voi)
    checks["scale_invariant"] = r4["selected"] == r_voi["selected"]
    checks["voi_budget"] = r_voi["n_fine"] == W.K_MAX and r_voi["cost"] == W.N_DD
    r_band = select_arm("band", vb)
    fine = W.native_fine_mask(r_band["rects"])
    info["band_cost"] = r_band["cost"]
    checks["band_covers_band_and_stops"] = bool(fine[vb > 0].all()) and r_band["cost"] < W.N_DD
    r_c18 = select_arm("const_K18", maps["const"])
    cov18 = W.native_fine_mask(r_c18["rects"])
    info["const_K18_roi_covered"] = float(cov18[roi].mean())
    info["const_K18_cost"] = r_c18["cost"]
    checks["const_K18_cost"] = r_c18["cost"] <= 22
    r_or = select_arm("oracle_K41", vo)
    fine_or = W.native_fine_mask(r_or["rects"])
    checks["oracle_covers_gt"] = bool(fine_or[gt].all())
    checks["deterministic"] = select_arm("voi_K41", m_voi)["selected"] == r_voi["selected"]

    # --- validation ---
    bad = 0
    for fn in (lambda: value_unc(np.full((H, Wd), np.nan), roi, t, 1.0),
               lambda: value_unc(g_c[:10], roi, t, 1.0),
               lambda: value_unc(g_c, roi, t, 0.0),
               lambda: value_voi(g_c, roi, t, v_h, float("inf"), 0.0, **clip),
               lambda: value_voi(g_c, roi, t, v_h, G0F, G1F, ln_tau_min=1.0, ln_tau_max=0.0),
               lambda: value_voi(g_c, roi, t, v_h, G0F, G1F, ln_tau_min=float("-inf"), ln_tau_max=HIF),
               lambda: sigma_tau_clipped(grid, G0F, G1F, LOF, float("nan")),
               lambda: value_band(roi, v_h, 0.0),
               lambda: value_const(roi.astype(np.uint8)),
               lambda: select_arm("nope"),
               lambda: select_arm("voi_K41"),
               lambda: select_arm("sahi", maps["const"]),
               lambda: select_arm("voi_K41", maps["voi"][:10]),
               lambda: mass_weight(float("nan"))):
        try:
            fn()
        except ValueError:
            bad += 1
    checks["validation"] = bad == 14

    checks = {k: bool(v) for k, v in checks.items()}
    return {"ok": all(checks.values()), "n_checks": len(checks), "n_pass": int(sum(checks.values())),
            "checks": checks, "info": info}


if __name__ == "__main__":  # pragma: no cover
    import json

    res = self_test()
    print(json.dumps(res, indent=1, default=float))
    raise SystemExit(0 if res["ok"] else 1)
