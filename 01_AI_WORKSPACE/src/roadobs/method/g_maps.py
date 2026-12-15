"""METHOD H-g2: apply a frozen calibration ``g(s, tau)`` (``roadobs.method.g_calib``) to a native llr map, row-wise.

At a single zoom ``z`` the apparent scale ``tau`` depends only on the image row ``v`` (``roadobs.method.tau``,
``horizon`` estimator), so every model of ``g_calib`` is, row by row, an increasing affine map of the score::

    c(v, u) = e(v) * s(v, u) + o(v),   e(v) = exp(Phi(l_v) a) > 0,   o(v) = Psi(l_v) b,   l_v = ln tau(v; z)

``affine_z`` (``e``, ``o`` constant over rows) keeps the pixel ranking of the raw llr inside a frame; ``tau5`` /
``tau5_z`` change it across rows, i.e. they are a row-dependent threshold on the raw llr. The F1 / recall branch of
PREREG §D2a (H-g2, ``coord/DECISIONS.md`` AMD-METHOD-G-02) compares the two on components.

``l_v`` is quantised exactly like the H-g1 fit (``g_calib.quantize_l``, step ``1 / L_Q``), so the map applies the
same function the OOF log-loss of H-g1 evaluated. The calibrated map is float64; the evaluator casts it to float16
(``frame_records.make_record``), as it does with the raw llr.

``cal_grid()``: the threshold grid of the calibrated arms, ``[-2, +4]`` step ``1/8`` (49 exact dyadic floats). The
H-g1 per-scale fit at ``z = 1`` is ``c ~ 0.67 s + 3.94``, so the grid spans raw ``s in [-8.9, +0.1]`` around the
D0 operating point ``t* = -4.508`` (``c ~ 0.93``).

Pure numpy, CPU only. ``self_test()``: bit-identity with ``g_calib.g_value`` per pixel, ``l`` vs ``tau.tau_rows``,
monotonicity in ``s``, rank preservation of ``affine_z``, rank change of ``tau5`` across rows, grid exactness.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np

from roadobs.method import g_calib as G
from roadobs.method import tau as T

CAL_GRID_LO: Final[float] = -2.0
CAL_GRID_HI: Final[float] = 4.0
CAL_GRID_STEP: Final[float] = 0.125


def cal_grid() -> list[float]:
    n = int(round((CAL_GRID_HI - CAL_GRID_LO) / CAL_GRID_STEP))
    grid = [CAL_GRID_LO + CAL_GRID_STEP * k for k in range(n + 1)]
    if any(g * 8 != round(g * 8) for g in grid) or grid[-1] != CAL_GRID_HI:
        raise AssertionError("calibrated grid must be exact multiples of 1/8")
    return grid


def l_rows(v_h: float, h: int, z: float, *, quantized: bool = True) -> np.ndarray:
    """``ln tau(v; z)`` for native rows ``v = 0..h-1`` (``horizon`` estimator with horizon ``v_h``, 1-px floor);
    ``quantized``: rounded to ``1 / L_Q`` like the H-g1 fit."""
    if not (z > 0 and np.isfinite(z) and np.isfinite(v_h)):
        raise ValueError(f"bad z={z} / v_h={v_h}")
    v = np.arange(h, dtype=np.float64)
    hpx = np.maximum(T.C_H * (v - float(v_h)), T.HPX_FLOOR)
    lv = np.log(z * hpx / T.PATCH_PX)
    return G.quantize_l(lv) / G.L_Q if quantized else lv


def row_affine(model: str, theta: Sequence[float] | np.ndarray, l: np.ndarray, zid: int, n_z: int
               ) -> tuple[np.ndarray, np.ndarray]:
    """Per-row slope ``e`` (> 0) and offset ``o`` of ``g`` at scale index ``zid``; same expression as
    ``g_calib.g_value``."""
    l = np.asarray(l, dtype=np.float64)
    zv = np.full(l.shape, int(zid), dtype=np.int64)
    phi, psi = G.design(model, l, zv, n_z)
    th = np.asarray(theta, dtype=np.float64)
    pa = phi.shape[1]
    if th.shape != (pa + psi.shape[1],):
        raise ValueError(f"{model}: theta has shape {th.shape}, expected ({pa + psi.shape[1]},)")
    if model == "identity":
        return np.ones(l.shape), np.zeros(l.shape)
    return np.exp(phi @ th[:pa]), psi @ th[pa:]


def calibrated_map(llr: np.ndarray, model: str, theta: Sequence[float] | np.ndarray, l: np.ndarray, zid: int,
                   n_z: int) -> np.ndarray:
    """``g(llr, tau(v))`` for an ``(H, W)`` llr map; ``l``: ``(H,)`` per-row ``ln tau``. float64."""
    s = np.asarray(llr)
    if s.ndim != 2 or l.shape != (s.shape[0],):
        raise ValueError(f"llr {s.shape} / l {l.shape} mismatch")
    e, o = row_affine(model, theta, l, zid, n_z)
    out = e[:, None] * s.astype(np.float64) + o[:, None]
    if not np.isfinite(out).all():
        raise ValueError("non-finite calibrated score")
    return out


# --------------------------------------------------------------------------------------
# self-test (synthetic; no data, no model)
# --------------------------------------------------------------------------------------
def self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    rng = np.random.default_rng(0)
    h, w, n_z = 64, 48, 2
    llr = rng.normal(-6.0, 4.0, (h, w)).astype(np.float32)
    v_h = 17.25
    l = l_rows(v_h, h, 1.0)
    thetas = {"identity": [], "affine_global": [-0.5, 4.1], "affine_z": [-0.53, -0.41, 4.27, 3.94],
              "tau5": [-0.49, -0.004, 3.95, 0.73, -0.37],
              "tau5_z": [-0.42, -0.24, -0.095, 4.21, 3.99, 0.20, -0.12]}
    max_diff: dict[str, float] = {}
    for m, th in thetas.items():
        c = calibrated_map(llr, m, th, l, 1, n_z)
        ref = G.g_value(m, th, llr.astype(np.float64).ravel(), np.repeat(l, w), np.ones(h * w, dtype=np.int64),
                        n_z).reshape(h, w)
        max_diff[m] = float(np.max(np.abs(c - ref)))
        checks[f"equals_g_value_{m}"] = bool(np.array_equal(c, ref))
        c2 = calibrated_map(llr + np.float32(0.25), m, th, l, 1, n_z)
        checks[f"monotone_{m}"] = bool(np.all(c2 > c))
    info["max_abs_diff_vs_g_value"] = max_diff
    # l_rows == ln(tau.tau_rows('horizon')) (unquantised) and the quantisation step
    geom = T.RoadGeometry(ok=True, reason="ok", v_h=v_h, slope=3.0, intercept=-3.0 * v_h, h=h, w=w,
                          n_rows_road=40, n_rows_truncated=0, n_rows_fit=40, v_top=20)
    lt = np.log(T.tau_rows("horizon", h, 1.0, geom))
    checks["l_rows_eq_tau_rows"] = bool(np.allclose(l_rows(v_h, h, 1.0, quantized=False), lt, rtol=0, atol=1e-12))
    checks["l_rows_quantized"] = bool(np.max(np.abs(l - lt)) <= 0.5 / G.L_Q + 1e-12 and
                                      np.array_equal(l * G.L_Q, np.rint(l * G.L_Q)))
    lz = l_rows(v_h, h, 519 / 1024, quantized=False)
    checks["l_rows_zoom"] = bool(np.allclose(lz, np.log(T.tau_rows("horizon", h, 519 / 1024, geom)), atol=1e-12))
    # affine_z keeps the within-frame ranking; tau5 changes it across rows (row-dependent threshold)
    ca = calibrated_map(llr, "affine_z", thetas["affine_z"], l, 1, n_z)
    order_raw = np.argsort(llr.ravel(), kind="stable")
    checks["affine_z_rank_preserved"] = bool(np.all(np.diff(ca.ravel()[order_raw]) >= 0))
    ct = calibrated_map(llr, "tau5", thetas["tau5"], l, 1, n_z)
    checks["tau5_rank_changes"] = bool(np.any(np.diff(ct.ravel()[order_raw]) < 0))
    e, o = row_affine("tau5", thetas["tau5"], l, 1, n_z)
    checks["tau5_row_threshold_equiv"] = bool(np.array_equal(ct >= 1.0, llr.astype(np.float64) >=
                                                             ((1.0 - o) / e)[:, None]) or
                                              np.mean((ct >= 1.0) != (llr >= ((1.0 - o) / e)[:, None])) < 1e-3)
    g = cal_grid()
    checks["cal_grid"] = bool(len(g) == 49 and g[0] == -2.0 and g[-1] == 4.0 and 0.0 in g and
                              all(np.float16(t) == t for t in g))
    for bad in ((np.zeros((3, 4)), np.zeros(4)), (np.zeros(4), np.zeros(4))):
        try:
            calibrated_map(bad[0], "affine_z", thetas["affine_z"], bad[1], 1, n_z)
            checks["shape_checked"] = False
        except ValueError:
            checks.setdefault("shape_checked", True)
    try:
        row_affine("tau5", [0.0] * 4, l, 1, n_z)
        checks["theta_shape_checked"] = False
    except ValueError:
        checks["theta_shape_checked"] = True
    checks = {k: bool(v) for k, v in checks.items()}
    return {"ok": all(checks.values()), "n_checks": len(checks), "n_pass": int(sum(checks.values())),
            "checks": checks, "info": info}


if __name__ == "__main__":  # pragma: no cover
    import json

    res = self_test()
    print(json.dumps(res, indent=1, default=float))
    raise SystemExit(0 if res["ok"] else 1)
