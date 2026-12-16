"""METHOD VoI / step V-01c-2b-1: per-frame selection core of the arm driver (CPU, label-free except diagnostics).

``coord/DECISIONS.md`` AMD-METHOD-V-01c-2b-1, fixed before any arm is selected on data and before any GPU job.
The GPU driver (V-01c-2b-2) calls, per frame and after its coarse ``z_low`` pass:

1. ``coarse_context(s_c, road_c, params)``: ``g_c = affine_z@z_low(s_c)`` (``fusion.coarse_map``), horizon
   ``v_h = tau.fit_road_geometry(road_c)`` or the pinned label-free fallback ``params.v_h_fallback`` when the fit is
   not ok, ROI = ``value_maps.coarse_roi(road_c)`` or ``fallback_roi`` when no road is predicted, ``tau_c`` per row.
   Logs the ROI rows whose ``ln tau_c`` is clipped below / above the fit range (audit #32 obs. 2).
2. ``select_arms(ctx, params, arms, gt_obstacle)``: one value map per kind (``value_maps.value_*``; ``voi`` with the
   clip range of ``params``, AMD-METHOD-V-01c-2a), then ``value_maps.select_arm`` per arm. Times every piece on the
   CPU: ``deploy_cpu_ms`` of an arm = calibration + (geometry / ROI if the arm is data-dependent) + its map + its
   greedy, i.e. the label-free CPU work the deployed arm adds to the forwards (obligation of AMD-METHOD-V-01a; the
   ABAB latency of the deployed arm runs this same code). The ``oracle`` map needs the GT and is diagnostic only.
3. ``group_arms(arm_rects, n_ch, budget)``: groups for ``fusion.arm_maps`` (shared fine forwards) so that the sum
   of the arms' accumulators (``(C_sem + C_ood + 1) x bbox x 4 B``) stays within ``ACC_BUDGET_BYTES`` per group.
   Grouping changes no number: the shared pass is bit-identical to per-arm passes (``fusion`` self-test; the GPU
   driver re-checks it, R1 b).
4. ``arm_geometry(rects, roi)``: fine fraction of the frame / ROI and the mean number of windows averaged on fine
   pixels (``overlap_mean``, audit #31 obs. 1: an arm with little overlap applies ``affine@z2`` to means of fewer
   windows than it was fitted on).
5. ``small_components(gt_obstacle, roi, fine_by_arm)``: GT obstacle components (8-connected) with area in
   ``[SMALL_LO, SMALL_HI] = [50, 1024]`` px, how many lie entirely in the ROI, and per arm how many are entirely
   fine-covered. Label-based: informative only, never used by a selector or a decision.

Nothing here is fitted; every constant is fixed below. Pure numpy / scipy. ``self_test()`` runs on CPU with
synthetic frames; it reads only the sha-pinned V-01b-fit JSON (parameter loader and the ``sigma_apply`` parity of
audit #32 obs. 1) and, for the end-to-end check, the tiny stand-in model of ``fusion``.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from scipy import ndimage

from roadobs.method import fusion as FU
from roadobs.method import tau as T
from roadobs.method import value_maps as VM
from roadobs.method import windows as W

Rect = tuple[int, int, int, int]

ARM_ORDER: Final[tuple[str, ...]] = tuple(VM.ARMS)
DEPLOYABLE: Final[tuple[str, ...]] = tuple(a for a, s in VM.ARMS.items() if not s.get("diagnostic"))
SMALL_LO: Final[int] = VM.MIN_COMPONENT_PX      # 50 px: the SMIYC evaluator drops smaller predicted components
SMALL_HI: Final[int] = 1024                     # 32 x 32 px: the small-object band where z = 2 can matter
N_CH_UEM: Final[int] = 19 + 2 + 1               # Cityscapes classes + OoD head + counter (accumulator channels)
ACC_BUDGET_BYTES: Final[int] = 6 * 2 ** 30      # per group; V-01b peak = 1.92 GiB alloc with one full accumulator
_EIGHT: Final[np.ndarray] = np.ones((3, 3), dtype=bool)


# --------------------------------------------------------------------------------------
# 1. coarse context
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CoarseContext:
    g_c: np.ndarray          # (H, W) float64 calibrated coarse map
    roi: np.ndarray          # (H, W) bool
    roi_src: str             # "coarse" | "fallback"
    v_h: float
    v_h_ok: bool
    v_h_reason: str
    tau_c: np.ndarray        # (H,) tau(v; z_low), horizon estimator
    n_rows_roi: int
    n_rows_clip_lo: int      # ROI rows with ln tau_c < ln_tau_min (sigma taken at the lower end)
    n_rows_clip_hi: int      # ROI rows with ln tau_c > ln_tau_max
    cpu_ms_calib: float      # g_c
    cpu_ms_geom: float       # horizon fit + ROI + tau_c (data-dependent arms only)


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1e3


def coarse_context(s_c: Any, road_c: np.ndarray, params: FU.MethodParams) -> CoarseContext:
    """Label-free per-frame context of the coarse pass (native ``s_c`` llr, native bool road prediction)."""
    t0 = time.perf_counter()
    g_c = FU.coarse_map(s_c, params)
    t1 = time.perf_counter()
    road = np.asarray(road_c)
    if road.dtype != bool or road.shape != g_c.shape:
        raise ValueError(f"road_c must be a bool map of shape {g_c.shape}, got {road.dtype}{road.shape}")
    geom = T.fit_road_geometry(road)
    v_h = float(geom.v_h) if geom.ok else float(params.v_h_fallback)
    if not math.isfinite(v_h):
        raise ValueError("horizon is not finite")
    roi = VM.coarse_roi(road)
    roi_src = "coarse"
    if roi is None:
        roi, roi_src = VM.fallback_roi(g_c.shape[0], g_c.shape[1], v_h), "fallback"
    tau_c = VM.tau_coarse(v_h, g_c.shape[0])
    lt = np.log(tau_c)
    rows = roi.any(axis=1)
    return CoarseContext(g_c=g_c, roi=roi, roi_src=roi_src, v_h=v_h, v_h_ok=bool(geom.ok), v_h_reason=str(geom.reason),
                         tau_c=tau_c, n_rows_roi=int(rows.sum()),
                         n_rows_clip_lo=int((rows & (lt < params.ln_tau_min)).sum()),
                         n_rows_clip_hi=int((rows & (lt > params.ln_tau_max)).sum()),
                         cpu_ms_calib=(t1 - t0) * 1e3, cpu_ms_geom=_ms(t1))


def context_record(ctx: CoarseContext) -> dict[str, Any]:
    return {"v_h": round(ctx.v_h, 3), "v_h_ok": ctx.v_h_ok, "v_h_reason": ctx.v_h_reason, "roi_src": ctx.roi_src,
            "n_roi": int(ctx.roi.sum()), "n_rows_roi": ctx.n_rows_roi, "n_rows_clip_lo": ctx.n_rows_clip_lo,
            "n_rows_clip_hi": ctx.n_rows_clip_hi, "cpu_ms_calib": round(ctx.cpu_ms_calib, 2),
            "cpu_ms_geom": round(ctx.cpu_ms_geom, 2)}


# --------------------------------------------------------------------------------------
# 2. value maps and selection
# --------------------------------------------------------------------------------------
def value_map(kind: str, ctx: CoarseContext, params: FU.MethodParams,
              gt_obstacle: np.ndarray | None = None) -> np.ndarray:
    """Native value map of ``kind`` from the coarse context; ``voi`` always clips ``ln tau`` to the fit range."""
    if kind == "const":
        return VM.value_const(ctx.roi)
    if kind == "band":
        return VM.value_band(ctx.roi, ctx.v_h)
    if kind == "unc":
        return VM.value_unc(ctx.g_c, ctx.roi, params.t, params.sigma_bar)
    if kind == "voi":
        return VM.value_voi(ctx.g_c, ctx.roi, params.t, ctx.v_h, params.gamma0, params.gamma1,
                            ln_tau_min=params.ln_tau_min, ln_tau_max=params.ln_tau_max)
    if kind == "oracle":
        if gt_obstacle is None:
            raise ValueError("the oracle map needs the GT obstacle mask (diagnostic arm)")
        gt = np.asarray(gt_obstacle)
        if gt.shape != ctx.roi.shape or gt.dtype != bool:
            raise ValueError("gt_obstacle must be a bool map of the frame size")
        return VM.value_oracle(gt)
    raise ValueError(f"unknown value kind {kind!r}")


def select_arms(ctx: CoarseContext, params: FU.MethodParams, arms: Sequence[str] = DEPLOYABLE,
                gt_obstacle: np.ndarray | None = None) -> dict[str, dict[str, Any]]:
    """``{arm: {rects, n_fine, cost, selected, objective, map_cpu_ms, select_cpu_ms, deploy_cpu_ms}}`` in ``arms`` order."""
    if len(set(arms)) != len(arms) or any(a not in VM.ARMS for a in arms):
        raise ValueError(f"arms must be distinct names of value_maps.ARMS, got {list(arms)}")
    maps: dict[str, np.ndarray] = {}
    map_ms: dict[str, float] = {}
    out: dict[str, dict[str, Any]] = {}
    for a in arms:
        spec = VM.ARMS[a]
        kind = spec.get("value")
        if kind is not None and kind not in maps:
            t0 = time.perf_counter()
            maps[kind] = value_map(kind, ctx, params, gt_obstacle)
            map_ms[kind] = _ms(t0)
        t0 = time.perf_counter()
        sel = VM.select_arm(a, None if kind is None else maps[kind])
        s_ms = _ms(t0)
        m_ms = 0.0 if kind is None else map_ms[kind]
        geom_ms = 0.0 if kind is None else ctx.cpu_ms_geom
        out[a] = {"rects": [tuple(int(v) for v in r) for r in sel["rects"]], "n_fine": int(sel["n_fine"]),
                  "cost": int(sel["cost"]), "selected": sel["selected"], "objective": sel["objective"],
                  "map_cpu_ms": round(m_ms, 2), "select_cpu_ms": round(s_ms, 2),
                  "deploy_cpu_ms": round(ctx.cpu_ms_calib + geom_ms + m_ms + s_ms, 2),
                  "diagnostic": bool(spec.get("diagnostic", False))}
    return out


# --------------------------------------------------------------------------------------
# 3. memory grouping for the shared fine pass
# --------------------------------------------------------------------------------------
def accumulator_bytes(rects: Sequence[Rect], n_ch: int = N_CH_UEM) -> int:
    """Bytes of the ``fusion.FineAccumulator`` of one arm (float32 over the bounding box of its windows)."""
    if not rects:
        return 0
    ch = max(r[1] for r in rects) - min(r[0] for r in rects)
    cw = max(r[3] for r in rects) - min(r[2] for r in rects)
    return int(n_ch) * ch * cw * 4


def group_arms(arm_rects: Mapping[str, Sequence[Rect]], n_ch: int = N_CH_UEM,
               budget: int = ACC_BUDGET_BYTES) -> list[list[str]]:
    """First-fit groups in the given arm order with summed accumulator bytes ``<= budget`` (arms without windows join
    the first group: they cost no memory and no forward). Raises if one arm alone exceeds the budget."""
    groups: list[list[str]] = []
    used: list[int] = []
    for a, rs in arm_rects.items():
        b = accumulator_bytes(rs, n_ch)
        if b > budget:
            raise ValueError(f"arm {a!r} needs {b} B > group budget {budget} B")
        for k in range(len(groups)):
            if used[k] + b <= budget:
                groups[k].append(a)
                used[k] += b
                break
        else:
            groups.append([a])
            used.append(b)
    return groups


# --------------------------------------------------------------------------------------
# 4-5. per-arm diagnostics
# --------------------------------------------------------------------------------------
def native_multiplicity(rects: Sequence[Rect], h: int = W.H_IMG, w: int = W.W_IMG) -> tuple[np.ndarray, np.ndarray]:
    """``(fine (H, W) bool, mean window count of the 4 zoomed children (H, W) float64)`` at ``z = 2``."""
    cov = W.zoomed_coverage(rects, W.Z_FINE, h, w).reshape(h, 2, w, 2)
    return cov.min(axis=(1, 3)) > 0, cov.mean(axis=(1, 3), dtype=np.float64)


def arm_geometry(rects: Sequence[Rect], roi: np.ndarray) -> dict[str, Any]:
    h, w = roi.shape
    if not rects:
        return {"fine_frac_frame": 0.0, "fine_frac_roi": 0.0, "overlap_mean": math.nan, "overlap_mean_roi": math.nan,
                "_fine": np.zeros((h, w), dtype=bool)}
    fine, mult = native_multiplicity(rects, h, w)
    fr = fine & roi
    n_roi = int(roi.sum())
    return {"fine_frac_frame": float(fine.mean()), "fine_frac_roi": float(fr.sum() / n_roi) if n_roi else math.nan,
            "overlap_mean": float(mult[fine].mean()) if fine.any() else math.nan,
            "overlap_mean_roi": float(mult[fr].mean()) if fr.any() else math.nan, "_fine": fine}


def small_components(gt_obstacle: np.ndarray, roi: np.ndarray, fine_by_arm: Mapping[str, np.ndarray]
                     ) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """GT components (8-connected): counts in the frame / small band / small band entirely in the ROI, and per arm
    the components (all, small) entirely fine-covered. Informative only."""
    gt = np.asarray(gt_obstacle, dtype=bool)
    lab, n = ndimage.label(gt, structure=_EIGHT)
    if n == 0:
        z = {"n_gt_comp": 0, "n_gt_small": 0, "n_gt_small_in_roi": 0}
        return z, {a: {"n_gt_comp_fine": 0, "n_gt_small_fine": 0} for a in fine_by_arm}
    idx = np.arange(1, n + 1)
    area = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    small = (area >= SMALL_LO) & (area <= SMALL_HI)
    in_roi = ndimage.minimum(roi.astype(np.uint8), lab, idx).astype(bool)
    frame = {"n_gt_comp": int(n), "n_gt_small": int(small.sum()), "n_gt_small_in_roi": int((small & in_roi).sum())}
    per: dict[str, dict[str, int]] = {}
    for a, fine in fine_by_arm.items():
        full = ndimage.minimum(np.asarray(fine, dtype=np.uint8), lab, idx).astype(bool)
        per[a] = {"n_gt_comp_fine": int(full.sum()), "n_gt_small_fine": int((full & small).sum())}
    return frame, per


def selection_record(sel: Mapping[str, dict[str, Any]], ctx: CoarseContext,
                     gt_obstacle: np.ndarray | None = None) -> dict[str, Any]:
    """Compact JSON-safe record of the selections of one frame (no map): per arm windows, cost, CPU times, geometry,
    and (if the GT is given) the small-component diagnostic."""
    arms: dict[str, dict[str, Any]] = {}
    fines: dict[str, np.ndarray] = {}
    for a, s in sel.items():
        geo = arm_geometry(s["rects"], ctx.roi)
        fines[a] = geo.pop("_fine")
        arms[a] = {"rects": [list(r) for r in s["rects"]], "n_fine": s["n_fine"], "cost": s["cost"],
                   "objective": s["objective"], "map_cpu_ms": s["map_cpu_ms"], "select_cpu_ms": s["select_cpu_ms"],
                   "deploy_cpu_ms": s["deploy_cpu_ms"], **{k: (round(v, 6) if math.isfinite(v) else None)
                                                           for k, v in geo.items()}}
    rec: dict[str, Any] = {"context": context_record(ctx), "arms": arms}
    if gt_obstacle is not None:
        frame, per = small_components(gt_obstacle, ctx.roi, fines)
        rec["gt_small"] = frame
        for a, d in per.items():
            arms[a].update(d)
    return rec


# --------------------------------------------------------------------------------------
# self-test (CPU, synthetic frames; pinned V-01b-fit JSON; fusion stand-in model)
# --------------------------------------------------------------------------------------
def _synthetic(seed: int, v_h: float = 415.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = W.H_IMG, W.W_IMG
    rng = np.random.default_rng(seed)
    road = T._trapezoid(h, w, v_h, 2.0, w / 2)
    gt = np.zeros((h, w), dtype=bool)
    gt[430:436, 1010:1020] = True       # 60 px, far, small, in the ROI
    gt[600:620, 900:930] = True         # 600 px, in the ROI
    gt[800:860, 700:800] = True         # 6000 px, large
    gt[700:705, 1100:1105] = True       # 25 px, below the evaluator's 50 px
    # smooth like a real coarse llr (a pixel-noise map makes the evaluator's instancer see ~1e4 components / threshold)
    s_c = np.broadcast_to((-12.0 + 2.0 * np.arange(h) / h)[:, None], (h, w)).astype(np.float32)
    s_c[gt] = (-5.0 + rng.normal(0.0, 0.5, int(gt.sum()))).astype(np.float32)
    road_pred = road & ~gt
    return s_c, road_pred, gt


def self_test() -> dict[str, Any]:
    import json
    import tempfile
    from pathlib import Path

    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    H, Wd = W.H_IMG, W.W_IMG
    params = FU.load_params("final")
    s_c, road, gt = _synthetic(0)

    # --- 1. coarse context ---
    ctx = coarse_context(s_c, road, params)
    geom = T.fit_road_geometry(road)
    checks["ctx_g_c_eq_fusion"] = bool(np.array_equal(ctx.g_c, FU.coarse_map(s_c, params)))
    checks["ctx_v_h_fit"] = ctx.v_h_ok and ctx.v_h == float(geom.v_h) and abs(ctx.v_h - 415.0) < 1.5
    checks["ctx_roi_eq_value_maps"] = ctx.roi_src == "coarse" and bool(np.array_equal(ctx.roi, VM.coarse_roi(road)))
    checks["ctx_roi_contains_gt_holes"] = bool(ctx.roi[gt & (np.arange(H)[:, None] > 420)].all())
    lt = np.log(VM.tau_coarse(ctx.v_h, H))
    rows = ctx.roi.any(axis=1)
    lo_ref = sum(1 for v in range(H) if rows[v] and lt[v] < params.ln_tau_min)
    hi_ref = sum(1 for v in range(H) if rows[v] and lt[v] > params.ln_tau_max)
    info["clip_rows_lo_hi_synthetic"] = [ctx.n_rows_clip_lo, ctx.n_rows_clip_hi]
    checks["ctx_clip_rows"] = (ctx.n_rows_clip_lo == lo_ref > 20 and ctx.n_rows_clip_hi == hi_ref == 0
                               and ctx.n_rows_roi == int(rows.sum()))
    # a fold with a higher lower clip end (frankfurt) clips more rows (audit #32 obs. 2: count per fold)
    p_fr = FU.load_params("frankfurt")
    ctx_fr = coarse_context(s_c, road, p_fr)
    info["clip_rows_lo_frankfurt"] = ctx_fr.n_rows_clip_lo
    checks["ctx_clip_rows_per_fold"] = ctx_fr.n_rows_clip_lo > ctx.n_rows_clip_lo
    # empty road prediction -> pinned label-free fallback horizon + fallback ROI
    ctx0 = coarse_context(s_c, np.zeros((H, Wd), dtype=bool), params)
    checks["ctx_fallback"] = (not ctx0.v_h_ok and ctx0.v_h == params.v_h_fallback and ctx0.roi_src == "fallback"
                              and bool(np.array_equal(ctx0.roi, VM.fallback_roi(H, Wd, params.v_h_fallback))))
    rec_c = context_record(ctx)
    checks["ctx_record_json"] = json.loads(json.dumps(rec_c)) == rec_c

    # --- 2. value maps == direct value_maps calls with the frozen params; voi uses the clip of the params ---
    direct = {"const": VM.value_const(ctx.roi), "band": VM.value_band(ctx.roi, ctx.v_h),
              "unc": VM.value_unc(ctx.g_c, ctx.roi, params.t, params.sigma_bar),
              "voi": VM.value_voi(ctx.g_c, ctx.roi, params.t, ctx.v_h, params.gamma0, params.gamma1,
                                  ln_tau_min=params.ln_tau_min, ln_tau_max=params.ln_tau_max),
              "oracle": VM.value_oracle(gt)}
    checks["maps_eq_direct"] = all(np.array_equal(value_map(k, ctx, params, gt), v) for k, v in direct.items())
    # audit #32 obs. 1: sigma_tau_clipped == method_v01b_fit.sigma_apply on the 4 pinned folds (regression)
    ws = FU.WS
    if str(ws / "scripts") not in sys.path:
        sys.path.insert(0, str(ws / "scripts"))
    import method_v01b_fit as VF

    par_ok = True
    for f in FU.FOLDS:
        p = FU.load_params(f)
        d = {"gamma0": p.gamma0, "gamma1": p.gamma1, "ln_tau_min": p.ln_tau_min, "ln_tau_max": p.ln_tau_max}
        for tau in (VM.tau_coarse(p.v_h_fallback, H), VM.tau_coarse(300.0, H), np.exp(np.linspace(-6, 6, 241))):
            par_ok &= bool(np.array_equal(VF.sigma_apply(d, tau),
                                          VM.sigma_tau_clipped(tau, p.gamma0, p.gamma1, p.ln_tau_min, p.ln_tau_max)))
    checks["sigma_parity_with_fit_4_folds"] = par_ok
    # the voi map of the driver == an independent float64 row reference with the fit's sigma_apply
    sig = VF.sigma_apply({"gamma0": params.gamma0, "gamma1": params.gamma1, "ln_tau_min": params.ln_tau_min,
                          "ln_tau_max": params.ln_tau_max}, ctx.tau_c)
    from scipy.special import ndtr
    ref = np.where(ctx.roi, VM.mass_weight(ctx.v_h, H)[:, None]
                   * ndtr(-np.abs(ctx.g_c - params.t) / sig[:, None]), 0.0)
    checks["voi_eq_fit_sigma_reference"] = bool(np.allclose(value_map("voi", ctx, params), ref, rtol=1e-12, atol=0))
    try:
        value_map("oracle", ctx, params)
        checks["oracle_needs_gt"] = False
    except ValueError:
        checks["oracle_needs_gt"] = True

    # --- 3. selection of all 11 arms ---
    t0 = time.perf_counter()
    sel = select_arms(ctx, params, ARM_ORDER, gt)
    info["select_all_s"] = round(time.perf_counter() - t0, 2)
    checks["select_order_and_set"] = list(sel) == list(ARM_ORDER) and len(sel) == 11
    same = True
    for a, s in sel.items():
        kind = VM.ARMS[a].get("value")
        d = VM.select_arm(a, None if kind is None else direct[kind])
        same &= s["rects"] == [tuple(r) for r in d["rects"]] and s["cost"] == d["cost"]
    checks["select_eq_value_maps"] = bool(same)
    costs = {a: s["cost"] for a, s in sel.items()}
    info["costs"] = costs
    checks["costs_within_budget"] = (costs["uniform_K41"] == 44 and costs["sahi"] == 29 and costs["uniform_K18"] == 20
                                     and all(c <= W.N_DD for c in costs.values())
                                     and all(costs[a] <= 22 for a in ("const_K18", "unc_K18", "voi_K18"))
                                     and costs["band"] < W.N_DD)
    checks["deploy_cpu_accounting"] = all(
        s["deploy_cpu_ms"] >= s["select_cpu_ms"] + s["map_cpu_ms"] - 0.02 and s["deploy_cpu_ms"] >= 0
        and (s["map_cpu_ms"] == 0.0) == (VM.ARMS[a]["kind"] == "fixed") for a, s in sel.items())
    info["deploy_cpu_ms"] = {a: s["deploy_cpu_ms"] for a, s in sel.items()}
    sel2 = select_arms(ctx, params, ARM_ORDER, gt)
    checks["select_deterministic"] = all(sel2[a]["rects"] == sel[a]["rects"] for a in sel)
    try:
        select_arms(ctx, params, ("voi_K41", "voi_K41"))
        checks["select_refuses_duplicates"] = False
    except ValueError:
        checks["select_refuses_duplicates"] = True
    try:
        select_arms(ctx, params, ("oracle_K41",))
        checks["select_oracle_needs_gt"] = False
    except ValueError:
        checks["select_oracle_needs_gt"] = True
    checks["deployable_excludes_oracle"] = "oracle_K41" not in DEPLOYABLE and len(DEPLOYABLE) == 10

    # --- 4. geometry diagnostics: brute force on a hand case + the real arms ---
    hand = [(0, 518, 0, 1036), (0, 518, 518, 1554)]             # overlap of 518 zoomed columns
    geo = arm_geometry(hand, np.ones((H, Wd), dtype=bool))
    cov = W.zoomed_coverage(hand)
    fine_bf = W.native_fine_mask(hand)
    mult_bf = cov.reshape(H, 2, Wd, 2).astype(np.float64).mean(axis=(1, 3))
    checks["geometry_brute_force"] = (bool(np.array_equal(geo["_fine"], fine_bf))
                                      and abs(geo["overlap_mean"] - float(mult_bf[fine_bf].mean())) < 1e-12
                                      and abs(geo["overlap_mean"] - (259 * 259 * 2 + 259 * 518 * 1) / (259 * 777)) < 1e-12)
    # odd starts with a free border (SAHI / uniform style): a native pixel with only 1-3 children covered is not fine
    odd = [(1, 519, 3, 1039), (301, 819, 1001, 2037)]
    g_odd = arm_geometry(odd, np.ones((H, Wd), dtype=bool))
    m_odd = W.native_fine_mask(odd)
    checks["geometry_odd_starts"] = (bool(np.array_equal(g_odd["_fine"], m_odd)) and not bool(m_odd[0, :].any())
                                     and not bool(m_odd[:, 1].any()) and bool(m_odd[1, 2]) and not bool(m_odd[259, 2]))
    g_u18 = arm_geometry(sel["uniform_K18"]["rects"], ctx.roi)
    checks["uniform_K18_covers_frame"] = g_u18["fine_frac_frame"] == 1.0   # declared in AMD-METHOD-V-01c-2a
    info["overlap_mean_roi"] = {a: round(arm_geometry(s["rects"], ctx.roi)["overlap_mean_roi"], 3)
                                for a, s in sel.items() if s["rects"]}
    g_empty = arm_geometry([], ctx.roi)
    checks["geometry_empty_arm"] = g_empty["fine_frac_frame"] == 0.0 and math.isnan(g_empty["overlap_mean"])

    # --- 5. small components: brute force ---
    fines = {a: native_multiplicity(s["rects"])[0] if s["rects"] else np.zeros((H, Wd), bool) for a, s in sel.items()}
    frame, per = small_components(gt, ctx.roi, fines)
    lab, n = ndimage.label(gt, structure=_EIGHT)
    bf_small = [k for k in range(1, n + 1) if SMALL_LO <= int((lab == k).sum()) <= SMALL_HI]
    bf_roi = [k for k in bf_small if bool(ctx.roi[lab == k].all())]
    info["gt_small"] = frame
    ok5 = frame == {"n_gt_comp": 4, "n_gt_small": len(bf_small), "n_gt_small_in_roi": len(bf_roi)} and len(bf_small) == 2
    for a, f in fines.items():
        full = [k for k in range(1, n + 1) if bool(f[lab == k].all())]
        ok5 &= per[a] == {"n_gt_comp_fine": len(full), "n_gt_small_fine": len([k for k in full if k in bf_small])}
    checks["small_components_brute_force"] = bool(ok5)
    checks["oracle_covers_all_gt"] = per["oracle_K41"]["n_gt_comp_fine"] == 4
    checks["small_components_empty_gt"] = small_components(np.zeros((H, Wd), bool), ctx.roi, {"x": fines["sahi"]}) == (
        {"n_gt_comp": 0, "n_gt_small": 0, "n_gt_small_in_roi": 0}, {"x": {"n_gt_comp_fine": 0, "n_gt_small_fine": 0}})

    # --- 6. selection record: JSON round trip, no map inside ---
    rec = selection_record(sel, ctx, gt)
    txt = json.dumps(rec)
    info["record_bytes"] = len(txt)
    checks["record_json_roundtrip"] = json.loads(txt) == rec and len(txt) < 60_000 and set(rec["arms"]) == set(sel)

    # --- 7. memory grouping ---
    arm_rects = {a: s["rects"] for a, s in sel.items()}
    full = N_CH_UEM * 2 * H * 2 * Wd * 4
    checks["acc_bytes_full_frame"] = (accumulator_bytes(sel["uniform_K41"]["rects"]) == full
                                      and accumulator_bytes([]) == 0 and abs(full / 2 ** 30 - 0.6875) < 1e-9)
    groups = group_arms(arm_rects)
    flat = [a for g in groups for a in g]
    info["groups"] = groups
    checks["groups_partition_and_budget"] = (sorted(flat) == sorted(arm_rects) and len(flat) == len(set(flat))
                                             and all(sum(accumulator_bytes(arm_rects[a]) for a in g) <= ACC_BUDGET_BYTES
                                                     for g in groups))
    tiny = group_arms({a: r for a, r in arm_rects.items() if r}, budget=full)
    info["groups_budget_one_full_frame"] = tiny
    checks["groups_tight_budget"] = (
        all(sum(accumulator_bytes(arm_rects[a]) for a in g) <= full for g in tiny) and len(tiny) > 3
        and all(len(g) == 1 for g in tiny if any(accumulator_bytes(arm_rects[a]) == full for a in g)))
    try:
        group_arms({"x": sel["uniform_K41"]["rects"]}, budget=full - 1)
        checks["groups_refuse_oversize"] = False
    except ValueError:
        checks["groups_refuse_oversize"] = True
    checks["groups_deterministic"] = group_arms(arm_rects) == groups

    # --- 8. end to end at the real geometry on the fusion stand-in model: grouped shared pass == per-arm passes ---
    import torch

    torch.set_num_threads(4)
    r = FU._Stub(window=W.WINDOW, stride=W.STRIDE)
    img = np.full((H, Wd, 3), 128, dtype=np.uint8)       # flat frame, bright obstacles: piecewise-smooth fine llr
    img[gt] = 250
    x_z = FU.zoomed_input(r, img)
    sub = {a: arm_rects[a] for a in ("band", "voi_K18", "sahi")}
    small_budget = max(accumulator_bytes(v, 5 + 2 + 1) for v in sub.values())
    grp = group_arms(sub, n_ch=5 + 2 + 1, budget=small_budget)
    shared: dict[str, FU.ArmMap] = {}
    n_fwd_total = 0
    for g in grp:
        out, n_fwd = FU.arm_maps(r, x_z, ctx.g_c, {a: sub[a] for a in g}, params)
        shared.update(out)
        n_fwd_total += n_fwd
    ok8 = set(shared) == set(sub)
    for a, rs in sub.items():
        alone, _ = FU.arm_maps(r, x_z, ctx.g_c, {a: rs}, params)
        ok8 &= bool(np.array_equal(alone[a].g, shared[a].g) and np.array_equal(alone[a].fine, shared[a].fine)
                    and alone[a].cost == sel[a]["cost"])
        ok8 &= bool(np.array_equal(shared[a].fine, fines[a]))
    info["e2e_groups"] = grp
    info["e2e_forwards"] = n_fwd_total
    checks["e2e_grouped_eq_alone"] = bool(ok8 and len(grp) >= 2)
    # fused map: affine@z2 replaces g_c exactly on the selected fine pixels, g_c elsewhere
    a0 = shared["voi_K18"]
    checks["e2e_fused_coarse_outside"] = bool(np.array_equal(a0.g[~a0.fine], ctx.g_c[~a0.fine]) and a0.fine.any())

    # --- 9. per-arm frame record through the frozen evaluator wrapper (what V-01c-3 consumes) ---
    if str(ws / "eval") not in sys.path:
        sys.path.insert(0, str(ws / "eval"))
    from roadobs.frame_records import make_record
    from roadobs.method import g_maps as GM

    lbl = np.full((H, Wd), 255, np.uint8)
    lbl[road | gt] = 0
    lbl[gt] = 1
    grid = GM.cal_grid()[::8]                            # 7 of the 49 thresholds (the driver uses all 49)
    t_rec = time.perf_counter()
    recs = {a: make_record(m.g, lbl, grid, image_id="synthetic", seq_id="s", exact_ap=False)
            for a, m in shared.items()}
    info["record_s_per_arm_7thr"] = round((time.perf_counter() - t_rec) / len(recs), 2)
    checks["records_share_gt"] = (len({(x["n_roi"], x["n_pos"], tuple(x["size_gt"])) for x in recs.values()}) == 1
                                  and all(len(x["seg"]) == len(grid) == 7 for x in recs.values())
                                  and len(GM.cal_grid()) == 49 and recs["band"]["n_pos"] == int(gt.sum()))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "r.json"
        p.write_text(json.dumps(recs))
        checks["records_json_exact"] = json.loads(p.read_text()) == json.loads(json.dumps(recs))

    checks = {k: bool(v) for k, v in checks.items()}
    return {"ok": all(checks.values()), "n_checks": len(checks), "n_pass": int(sum(checks.values())),
            "checks": checks, "info": info}


if __name__ == "__main__":  # pragma: no cover
    import json

    res = self_test()
    print(json.dumps(res, indent=1, default=float))
    raise SystemExit(0 if res["ok"] else 1)
