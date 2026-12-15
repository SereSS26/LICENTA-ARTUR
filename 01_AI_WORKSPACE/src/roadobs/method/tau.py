"""METHOD tau-LR / step 1: the token-footprint estimator ``tau(v; z)`` from a road mask (no extra network).

Geometry (council round 2, ``coord/COUNCIL/round-2-claude-opus-xhigh.md`` §Î1). Flat road, pinhole camera, zero
roll: a ground point at depth ``Z`` projects to image row ``v`` with ``v - v_h = f * H_cam / Z`` (``v_h`` = horizon
row), so the metric scale at row ``v`` is ``kappa(v) = f / Z = (v - v_h) / H_cam`` px per metre (the focal length
cancels). An object of height ``h_ref`` standing on the road at row ``v`` is ``h_ref * kappa(v)`` px tall, i.e. at
zoom ``z`` it covers

    tau(v; z) = z * h_ref * kappa(v) / 14          ViT-14 tokens (DINOv2 patch = 14 px).

Only ``v_h`` has to be estimated per frame; ``h_ref / H_cam`` is a constant that the calibration ``g(s, tau)``
absorbs as a log-offset (its ``alpha_1 log tau`` / ``beta_k log^k tau`` terms), so its value only fixes units.

Estimators of the predicted pixel height ``hpx(v)`` of the reference object at native row ``v`` (z = 1):

* ``horizon``        ``C_H * (v - v_h_hat)``; ``v_h_hat`` = zero of a robust line fitted to the per-row width of the
                     hole-filled road mask. Assumes a constant camera height (true within one vehicle); the road
                     width is free (it only sets the fitted slope).
* ``width``          ``C_W * W_hat(v)`` with ``W_hat(v) = a v + b`` the fitted line itself (round-2 wording
                     "kappa from the width of the predicted road mask"). Assumes a constant road width ``W_ref``.
* ``row``            ``C_H * v`` (ablation ``r = v/H``: horizon pinned at row 0, no road mask).
* ``fixed_horizon``  ``C_H * (v - v_h0)`` with one dataset constant ``v_h0`` (reference only: isolates what the
                     per-frame estimate adds; a constant fitted on one camera does not transfer to another).

Road-mask preprocessing (``fill_road_mask``), fixed constants, no morphology beyond hole filling:

1. ``scipy.ndimage.binary_fill_holes`` on the road mask: an obstacle the closed-set segmentor labels "not road" is
   a hole exactly where the target is (round 1 §, "masca taie exact obstacolul"); enclosed holes are filled.
2. 8-connected components; keep every component with ``>= KEEP_FRAC`` of the largest one's area (drops spurious
   blobs, keeps a road split in two by an object touching the frame border).
3. Per-row **span** ``right - left + 1`` of the kept pixels: holes that open towards the outside inside a row
   (obstacle on the road edge or touching the bottom border) do not shorten it unless they are the extreme pixel.
4. Rows whose span reaches within ``TRUNC_MARGIN_PX`` of the left or right image border are treated as truncated by
   the observable region and excluded from the fit (amendment H-tau1b, 2026-12-15: with margin 0, as in H-tau1, a
   label map that marks a thin border band as non-road, e.g. Cityscapes ``out of roi`` on columns 0-5 / W-6..W-1,
   hides every truncated row, so the saturated bottom rows flatten the line. 8 px >= the documented 5-6 px band.
   ``trunc_margin=0`` reproduces H-tau1 exactly).

Fit (``fit_road_geometry``): Theil-Sen line ``width = a v + b`` over the valid rows (median of all pairwise slopes,
intercept ``median(width - a v)``; exact, deterministic, breakdown 29%), ``v_h_hat = -b / a``. ``ok`` iff
``n_rows >= MIN_ROWS``, ``a > 0`` and ``-H <= v_h_hat < H``; otherwise ``ok = False`` with a reason and the caller
supplies a declared fallback.

Pure numpy/scipy, CPU only; operates on a boolean mask, so the same code runs on GT road (oracle) and on the
segmentor's predicted road (deployed). Score maps are never written to disk (AGENTS.md §1.3).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Final, Literal

import numpy as np

PATCH_PX: Final[int] = 14              # DINOv2 ViT-B/14 patch size
H_REF_M: Final[float] = 0.30           # reference obstacle height (units only; absorbed by g)
H_CAM_M: Final[float] = 1.20           # nominal camera height (units only; absorbed by g)
W_REF_M: Final[float] = 7.00           # nominal road width for the ``width`` estimator (units only)
C_H: Final[float] = H_REF_M / H_CAM_M  # hpx(v) = C_H * (v - v_h)
C_W: Final[float] = H_REF_M / W_REF_M  # hpx(v) = C_W * W_hat(v)
HPX_FLOOR: Final[float] = 1.0          # predicted reference height is floored at 1 px (rows at/above the horizon)

KEEP_FRAC: Final[float] = 0.10
MIN_ROWS: Final[int] = 20
TRUNC_MARGIN_PX: Final[int] = 8        # H-tau1b; H-tau1 used 0 (span touching the frame border only)

Estimator = Literal["horizon", "width", "row", "fixed_horizon"]
ESTIMATORS: Final[tuple[str, ...]] = ("horizon", "width", "row", "fixed_horizon")


# --------------------------------------------------------------------------------------
# road mask -> per-row spans
# --------------------------------------------------------------------------------------
def fill_road_mask(road: np.ndarray, keep_frac: float = KEEP_FRAC) -> np.ndarray:
    """Hole-filled road mask restricted to the components with ``>= keep_frac`` of the largest one's area."""
    from scipy import ndimage

    if road.ndim != 2:
        raise ValueError(f"road mask must be 2-D, got shape {road.shape}")
    m = ndimage.binary_fill_holes(road.astype(bool, copy=False))
    lab, n = ndimage.label(m, structure=np.ones((3, 3), dtype=bool))
    if n <= 1:
        return m
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sizes[0] = 0
    keep = sizes >= keep_frac * sizes.max()
    keep[0] = False
    return keep[lab]


def row_spans(mask: np.ndarray, trunc_margin: int = TRUNC_MARGIN_PX) -> dict[str, np.ndarray]:
    """Per-row ``has`` (any pixel), ``left``, ``right``, ``width`` (= right - left + 1, 0 if empty), ``truncated``
    (span reaches column ``<= trunc_margin`` or ``>= w - 1 - trunc_margin``)."""
    if trunc_margin < 0:
        raise ValueError(f"trunc_margin must be >= 0, got {trunc_margin}")
    h, w = mask.shape
    has = mask.any(axis=1)
    left = np.where(has, mask.argmax(axis=1), -1)
    right = np.where(has, w - 1 - mask[:, ::-1].argmax(axis=1), -1)
    width = np.where(has, right - left + 1, 0)
    truncated = has & ((left <= trunc_margin) | (right >= w - 1 - trunc_margin))
    return {"has": has, "left": left, "right": right, "width": width, "truncated": truncated}


def theil_sen(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Exact Theil-Sen: slope = median of all pairwise slopes (x distinct), intercept = median(y - slope x)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or x.size < 2:
        raise ValueError("theil_sen needs two 1-D arrays of equal length >= 2")
    i, j = np.triu_indices(x.size, k=1)
    dx = x[j] - x[i]
    if np.any(dx == 0):
        raise ValueError("theil_sen: x must be distinct")
    slope = float(np.median((y[j] - y[i]) / dx))
    return slope, float(np.median(y - slope * x))


# --------------------------------------------------------------------------------------
# per-frame geometry
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RoadGeometry:
    ok: bool
    reason: str                 # ok | empty | few_rows | nonpositive_slope | horizon_out_of_range
    v_h: float                  # horizon row (native px, z = 1); nan unless ok
    slope: float                # a: road-width px per row
    intercept: float            # b
    h: int
    w: int
    n_rows_road: int            # rows with any kept road pixel
    n_rows_truncated: int       # of which reach within trunc_margin of the left/right frame border
    n_rows_fit: int             # rows used by the fit
    v_top: int                  # topmost kept road row (-1 if empty)
    trunc_margin: int = TRUNC_MARGIN_PX

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def same_as(self, other: "RoadGeometry") -> bool:
        """Field-wise equality with ``nan == nan`` (dataclass ``==`` is False for any nan field, H-tau1 audit #3)."""
        if not isinstance(other, RoadGeometry):
            return False
        for k, a in asdict(self).items():
            b = getattr(other, k)
            if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
                continue
            if a != b:
                return False
        return True


def fit_road_geometry(road: np.ndarray, *, keep_frac: float = KEEP_FRAC, min_rows: int = MIN_ROWS,
                      trunc_margin: int = TRUNC_MARGIN_PX) -> RoadGeometry:
    """Robust horizon / width line from a (GT or predicted) boolean road mask at native resolution."""
    h, w = road.shape
    m = fill_road_mask(road, keep_frac)
    sp = row_spans(m, trunc_margin)
    rows = np.flatnonzero(sp["has"] & ~sp["truncated"])
    base = dict(h=h, w=w, n_rows_road=int(sp["has"].sum()), n_rows_truncated=int(sp["truncated"].sum()),
                n_rows_fit=int(rows.size), v_top=int(np.flatnonzero(sp["has"])[0]) if sp["has"].any() else -1,
                trunc_margin=int(trunc_margin))
    nan = float("nan")
    if not sp["has"].any():
        return RoadGeometry(ok=False, reason="empty", v_h=nan, slope=nan, intercept=nan, **base)
    if rows.size < min_rows:
        return RoadGeometry(ok=False, reason="few_rows", v_h=nan, slope=nan, intercept=nan, **base)
    a, b = theil_sen(rows, sp["width"][rows])
    if not a > 0:
        return RoadGeometry(ok=False, reason="nonpositive_slope", v_h=nan, slope=a, intercept=b, **base)
    v_h = -b / a
    if not (-h <= v_h < h):
        return RoadGeometry(ok=False, reason="horizon_out_of_range", v_h=nan, slope=a, intercept=b, **base)
    return RoadGeometry(ok=True, reason="ok", v_h=float(v_h), slope=a, intercept=b, **base)


# --------------------------------------------------------------------------------------
# rows -> predicted reference height -> tau
# --------------------------------------------------------------------------------------
def hpx_at(estimator: str, v: np.ndarray | float, geom: RoadGeometry | None, *,
           v_h_fallback: float | None = None, slope_fallback: float | None = None,
           v_h0: float | None = None) -> np.ndarray:
    """Unfloored predicted pixel height of the reference object (``h_ref``) standing at native row(s) ``v``, z = 1.

    ``geom`` not ok (or None) uses the caller's declared fallbacks: ``horizon`` -> ``v_h_fallback``; ``width`` ->
    ``slope_fallback * (v - v_h_fallback)``. ``fixed_horizon`` needs ``v_h0``. ``row`` needs nothing.
    """
    v = np.asarray(v, dtype=np.float64)
    good = geom is not None and geom.ok
    if estimator == "row":
        return C_H * v
    if estimator == "fixed_horizon":
        if v_h0 is None:
            raise ValueError("fixed_horizon needs v_h0")
        return C_H * (v - v_h0)
    if estimator == "horizon":
        if good:
            return C_H * (v - geom.v_h)          # type: ignore[union-attr]
        if v_h_fallback is None:
            raise ValueError("horizon: geometry not ok and no v_h_fallback")
        return C_H * (v - v_h_fallback)
    if estimator == "width":
        if good:
            return C_W * (geom.slope * v + geom.intercept)  # type: ignore[union-attr]
        if v_h_fallback is None or slope_fallback is None:
            raise ValueError("width: geometry not ok and no (v_h_fallback, slope_fallback)")
        return C_W * slope_fallback * (v - v_h_fallback)
    raise ValueError(f"unknown estimator {estimator!r}; expected one of {ESTIMATORS}")


def tau_rows(estimator: str, h: int, z: float, geom: RoadGeometry | None, **fallbacks: float | None) -> np.ndarray:
    """``tau(v; z)`` for every native row ``v = 0..h-1`` (float64, shape ``(h,)``), floored at ``HPX_FLOOR`` px."""
    if not (z > 0 and np.isfinite(z)):
        raise ValueError(f"zoom must be positive and finite, got {z}")
    hpx = np.maximum(hpx_at(estimator, np.arange(h, dtype=np.float64), geom, **fallbacks), HPX_FLOOR)
    return z * hpx / PATCH_PX


# --------------------------------------------------------------------------------------
# self-test (synthetic perspective roads; no data, no model)
# --------------------------------------------------------------------------------------
def _trapezoid(h: int, w: int, v_h: float, a: float, cx: float) -> np.ndarray:
    v = np.arange(h, dtype=np.float64)[:, None]
    x = np.arange(w, dtype=np.float64)[None, :]
    half = 0.5 * a * (v - v_h)
    return (v > v_h) & (np.abs(x + 0.5 - cx) <= half)


def self_test() -> dict[str, Any]:
    """Synthetic checks; returns ``{"ok": bool, "checks": {name: bool}, ...}``. Raises nothing."""
    H, W = 1024, 2048
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}

    clean = _trapezoid(H, W, 420.0, 3.0, 1100.0)
    g0 = fit_road_geometry(clean)
    info["clean"] = g0.as_dict()
    checks["clean_recovers_vh_1px"] = g0.ok and abs(g0.v_h - 420.0) <= 1.0
    checks["clean_slope"] = g0.ok and abs(g0.slope - 3.0) <= 0.02

    wide = _trapezoid(H, W, 380.0, 6.0, 900.0)       # bottom rows truncated by both borders
    g1 = fit_road_geometry(wide)
    info["wide"] = g1.as_dict()
    checks["truncated_rows_excluded"] = g1.ok and g1.n_rows_truncated > 0 and abs(g1.v_h - 380.0) <= 1.0

    # H-tau1 audit #2: a thin non-road band on both side borders (Cityscapes ``out of roi``: columns 0-5, W-6..W-1)
    # hides the truncation from a margin-0 test. The declared margin must recover the horizon; margin 0 must not
    # (this documents the H-tau1 bug and proves the check can fail).
    band = wide.copy()
    band[:, :6] = False
    band[:, W - 6:] = False
    g1b = fit_road_geometry(band)
    g1b0 = fit_road_geometry(band, trunc_margin=0)
    info["roi_band"] = g1b.as_dict()
    info["roi_band_margin0"] = g1b0.as_dict()
    checks["roi_band_truncation_detected"] = g1b.ok and g1b.n_rows_truncated > 0 and abs(g1b.v_h - 380.0) <= 1.0
    checks["roi_band_margin0_biased"] = g1b0.n_rows_truncated == 0 and not (g1b0.ok and abs(g1b0.v_h - 380.0) <= 5.0)
    checks["margin0_equals_border_rule"] = fit_road_geometry(wide, trunc_margin=0).n_rows_truncated == int(
        (wide[:, 0] | wide[:, W - 1]).sum())

    holed = clean.copy()
    rng = np.random.default_rng(0)
    for _ in range(12):                               # enclosed obstacles
        y = int(rng.integers(520, 950))
        hw = 0.5 * 3.0 * (y - 420.0)
        x = int(rng.integers(int(1100 - hw + 30), int(1100 + hw - 60)))
        holed[y:y + 20, x:x + 25] = False
    g2 = fit_road_geometry(holed)
    checks["enclosed_holes_invariant_exact"] = g2.same_as(g0)

    edge = holed.copy()
    edge[700:760, 1100 - 420:1100 - 380] = False      # obstacle on the left road edge (open hole)
    edge[990:H, 1000:1060] = False                    # obstacle touching the bottom border
    edge[880:H, 950:1250] = False                     # ego-vehicle hood (bottom centre)
    g3 = fit_road_geometry(edge)
    info["edge"] = g3.as_dict()
    checks["open_holes_robust_1p5px"] = g3.ok and abs(g3.v_h - 420.0) <= 1.5

    blob = edge.copy()
    blob[100:130, 200:260] = True                     # spurious far blob, < KEEP_FRAC of the road
    g4 = fit_road_geometry(blob)
    checks["spurious_blob_removed"] = g4.same_as(g3)

    checks["empty"] = fit_road_geometry(np.zeros((H, W), bool)).reason == "empty"
    strip = np.zeros((H, W), bool)
    strip[600:610, 500:900] = True
    checks["few_rows"] = fit_road_geometry(strip).reason == "few_rows"
    inv = _trapezoid(H, W, 420.0, 3.0, 1100.0)[::-1].copy()   # width shrinking downwards
    checks["nonpositive_slope"] = fit_road_geometry(inv).reason == "nonpositive_slope"
    rect = np.zeros((H, W), bool)
    rect[500:900, 800:1200] = True                    # constant width: slope 0
    checks["constant_width_rejected"] = not fit_road_geometry(rect).ok

    t1 = tau_rows("horizon", H, 1.0, g0)
    t2 = tau_rows("horizon", H, 2.0, g0)
    checks["tau_linear_in_z"] = bool(np.array_equal(t2, 2.0 * t1))
    v = np.arange(H, dtype=np.float64)
    above = v - g0.v_h > HPX_FLOOR / C_H
    checks["tau_formula"] = bool(np.allclose(t1[above], C_H * (v[above] - g0.v_h) / PATCH_PX, rtol=0, atol=1e-12))
    checks["tau_floor"] = bool(np.all(t1 >= HPX_FLOOR / PATCH_PX)) and float(t1[0]) == HPX_FLOOR / PATCH_PX
    checks["row_estimator"] = bool(np.allclose(tau_rows("row", H, 1.0, None)[10:], C_H * v[10:] / PATCH_PX))
    checks["width_estimator_zero_at_horizon"] = abs(float(hpx_at("width", g0.v_h, g0))) < 1e-9
    try:
        hpx_at("horizon", 500.0, g4 if not g4.ok else None)
        checks["missing_fallback_raises"] = False
    except ValueError:
        checks["missing_fallback_raises"] = True
    fb = hpx_at("horizon", 500.0, None, v_h_fallback=400.0)
    checks["fallback_used"] = float(fb) == C_H * 100.0
    checks["deterministic"] = fit_road_geometry(edge).same_as(g3)
    nan_a = fit_road_geometry(inv)
    nan_b = fit_road_geometry(inv.copy())
    checks["same_as_nan_aware"] = nan_a.same_as(nan_b) and not (nan_a == nan_b) and not nan_a.same_as(g0)
    ts, ti = theil_sen(np.array([0.0, 1, 2, 3, 4, 5, 6]), np.array([1.0, 3, 5, 7, 9, 11, 1000]))
    checks["theil_sen_outlier"] = ts == 2.0 and ti == 1.0
    return {"ok": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
            "checks": checks, "info": info}


if __name__ == "__main__":  # pragma: no cover
    import json

    res = self_test()
    print(json.dumps({k: v for k, v in res.items() if k != "info"}, indent=1))
    raise SystemExit(0 if res["ok"] else 1)
