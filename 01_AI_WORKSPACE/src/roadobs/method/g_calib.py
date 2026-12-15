"""METHOD tau-LR / step 2: the likelihood-ratio calibration ``g(s, tau)`` on top of the frozen UEM llr (pi == 0).

Family (council round 2, ``coord/COUNCIL/round-2-claude-opus-xhigh.md`` §Î1), ``l = ln tau``::

    g(s, tau) = exp(alpha0 + alpha1 l) * s + beta0 + beta1 l + beta2 l^2          (5 parameters)

monotone increasing in ``s`` by construction. Every model below has the form ``g = exp(Phi a) * s + Psi b`` with
fixed per-model feature maps ``Phi(l, z)``, ``Psi(l, z)`` (``z`` enters only through the scale index ``zid``):

* ``identity``       ``g = s``                                              0 parameters (the raw UEM llr)
* ``affine_global``  ``exp(a0) s + b0``                                     2
* ``affine_z``       ``exp(a_z) s + b_z``, one pair per scale               2 per scale; reference ``g0(s, z)``
                     ("calibration per scale, no tau")
* ``tau5``           the round-2 family above                               5; the METHOD candidate
* ``tau5_z``         ``exp(a_z + alpha1 l) s + b_z + beta1 l + beta2 l^2``  2 per scale + 3; nests ``affine_z``
                     (informative: does tau add anything beyond the scale index)

Fit = weighted logistic regression with **pi == 0**: the classes are balanced inside every balancing cell
``(zid, tau-bin)``; obstacle pixels weigh 1, road pixels ``N_obs(cell) / N_road(cell)``; a cell with no pixel of
either class weighs 0. If the family is correct, the population minimiser is ``log p(s|O, tau) / p(s|I, tau)``
whatever the obstacle prior ``pi(tau)`` of the training data (the paste prior of DEV-synth is not learned).

Sufficient statistics (``roadobs.method.row_hist``): per frame / row / score bin / class pixel counts. A cell's score
is the midpoint of its 1/8 bin (fp16 scores; the under/overflow bins get ``S_LO - 1/16`` / ``S_HI + 1/16``) and
``l`` is quantised to ``1 / L_Q`` (``L_Q = 128``, max error ``1/256`` in ``ln tau``, i.e. 0.4 % in ``tau``).
Balancing ``tau``-bins have width ``BAL_W = 0.5`` in ``ln tau`` from ``BAL_LO = -3.5`` (``N_BAL = 15`` bins up to
``+4.0``); the clips are never used on 1024-row frames at ``z in [519/1024, 1]``: the tau floor is
``ln(z / 14) >= -3.32`` and the largest tau is ``C_H * 2047 / 14`` (``ln = 3.6``).

Pure numpy / scipy, CPU only. ``self_test()`` checks gradients, parameter recovery under a strongly varying prior
(and that an unbalanced fit does NOT recover it), the balancing identity and monotonicity.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Final

import numpy as np

from roadobs.method import row_hist as RH

MODELS: Final[tuple[str, ...]] = ("identity", "affine_global", "affine_z", "tau5", "tau5_z")
L_Q: Final[int] = 128                  # ln-tau quantisation (1 / L_Q)
BAL_LO: Final[float] = -3.5            # balancing bins in ln tau: floor((l - BAL_LO) / BAL_W), clipped to [0, N_BAL)
BAL_W: Final[float] = 0.5
N_BAL: Final[int] = 15
A_BOUND: Final[float] = 10.0           # |slope-exponent params| <= A_BOUND
B_BOUND: Final[float] = 100.0          # |offset params| <= B_BOUND
GTOL_OK: Final[float] = 1e-6           # converged iff max |grad| <= GTOL_OK and no parameter at a bound


# --------------------------------------------------------------------------------------
# cells
# --------------------------------------------------------------------------------------
def bin_score(b: np.ndarray) -> np.ndarray:
    """Representative score of stored row-hist bin ``b`` (midpoint; open end bins half a step outside)."""
    b = np.asarray(b, dtype=np.int64)
    mid = RH.S_LO + (b - 1) * RH.S_STEP + 0.5 * RH.S_STEP
    mid = np.where(b == 0, RH.S_LO - 0.5 * RH.S_STEP, mid)
    return np.where(b == RH.N_BINS + 1, RH.S_HI + 0.5 * RH.S_STEP, mid)


def quantize_l(l: np.ndarray) -> np.ndarray:
    return np.rint(np.asarray(l, dtype=np.float64) * L_Q).astype(np.int64)


def bal_bin(l: np.ndarray) -> np.ndarray:
    k = np.floor((np.asarray(l, dtype=np.float64) - BAL_LO) / BAL_W).astype(np.int64)
    return np.clip(k, 0, N_BAL - 1)


def balanced_weights(y: np.ndarray, count: np.ndarray, cell: np.ndarray, n_cell: int) -> np.ndarray:
    """Total weight of each aggregated row: ``count`` x (1 for obstacles, ``N_obs/N_road`` of its cell for road)."""
    y = np.asarray(y, dtype=np.int64)
    count = np.asarray(count, dtype=np.float64)
    pos = y == 1
    n_obs = np.bincount(cell[pos], weights=count[pos], minlength=n_cell)
    n_road = np.bincount(cell[~pos], weights=count[~pos], minlength=n_cell)
    ok = (n_obs > 0) & (n_road > 0)
    pw_road = np.where(ok, n_obs / np.where(n_road > 0, n_road, 1.0), 0.0)
    pw_obs = np.where(ok, 1.0, 0.0)
    return count * np.where(pos, pw_obs[cell], pw_road[cell])


# --------------------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------------------
def param_names(model: str, n_z: int) -> list[str]:
    zs = [f"z{k}" for k in range(n_z)]
    return {"identity": [],
            "affine_global": ["a0", "b0"],
            "affine_z": [f"a_{z}" for z in zs] + [f"b_{z}" for z in zs],
            "tau5": ["alpha0", "alpha1", "beta0", "beta1", "beta2"],
            "tau5_z": [f"alpha_{z}" for z in zs] + ["alpha1"] + [f"beta_{z}" for z in zs] + ["beta1", "beta2"],
            }[_check(model)]


def _check(model: str) -> str:
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")
    return model


def design(model: str, l: np.ndarray, zid: np.ndarray, n_z: int) -> tuple[np.ndarray, np.ndarray]:
    """``(Phi, Psi)`` float64 feature matrices of ``g = exp(Phi a) s + Psi b``."""
    _check(model)
    l = np.asarray(l, dtype=np.float64)
    zid = np.asarray(zid, dtype=np.int64)
    n = l.shape[0]
    if zid.shape != (n,) or (n and (zid.min() < 0 or zid.max() >= n_z)):
        raise ValueError("zid must be (n,) in [0, n_z)")
    one = np.ones((n, 1))
    zh = np.eye(n_z)[zid] if n else np.zeros((0, n_z))
    lc = l[:, None]
    if model == "identity":
        return np.zeros((n, 0)), np.zeros((n, 0))
    if model == "affine_global":
        return one, one.copy()
    if model == "affine_z":
        return zh, zh.copy()
    if model == "tau5":
        return np.hstack([one, lc]), np.hstack([one, lc, lc * lc])
    return np.hstack([zh, lc]), np.hstack([zh, lc, lc * lc])            # tau5_z


def g_value(model: str, theta: Sequence[float] | np.ndarray, s: np.ndarray, l: np.ndarray, zid: np.ndarray,
            n_z: int) -> np.ndarray:
    phi, psi = design(model, l, zid, n_z)
    th = np.asarray(theta, dtype=np.float64)
    pa = phi.shape[1]
    if th.shape != (pa + psi.shape[1],):
        raise ValueError(f"{model}: theta has shape {th.shape}, expected ({pa + psi.shape[1]},)")
    s = np.asarray(s, dtype=np.float64)
    if model == "identity":
        return s.copy()
    return np.exp(phi @ th[:pa]) * s + psi @ th[pa:]


def wlogloss(g: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Weighted mean binary cross-entropy of logits ``g`` (nats)."""
    w = np.asarray(w, dtype=np.float64)
    return float(np.sum(w * (np.logaddexp(0.0, g) - y * g)) / np.sum(w))


def ce_sum(g: np.ndarray, y: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Per-row unweighted cross-entropy summed over the row's ``count`` pixels."""
    return np.asarray(count, dtype=np.float64) * (np.logaddexp(0.0, g) - y * g)


@dataclass
class FitResult:
    model: str
    names: list[str]
    theta: list[float]
    loss: float
    converged: bool
    grad_max: float
    at_bound: bool
    n_iter: int
    start: str
    losses_by_start: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _objective(phi: np.ndarray, psi: np.ndarray, s: np.ndarray, y: np.ndarray, w: np.ndarray):
    from scipy.special import expit

    pa = phi.shape[1]
    wsum = float(w.sum())

    def fun(th: np.ndarray) -> tuple[float, np.ndarray]:
        e = np.exp(phi @ th[:pa])
        g = e * s + psi @ th[pa:]
        loss = float(np.sum(w * (np.logaddexp(0.0, g) - y * g)) / wsum)
        r = w * (expit(g) - y) / wsum
        return loss, np.concatenate([phi.T @ (r * e * s), psi.T @ r])

    return fun


def fit(model: str, s: np.ndarray, l: np.ndarray, zid: np.ndarray, y: np.ndarray, w: np.ndarray, n_z: int,
        starts: dict[str, np.ndarray] | None = None) -> FitResult:
    """Minimise the weighted logistic loss; L-BFGS-B from ``theta = 0`` (``g = s`` up to slope 1) and any extra
    ``starts``; the lowest final loss wins (ties: the first start)."""
    from scipy.optimize import minimize

    names = param_names(model, n_z)
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if model == "identity":
        return FitResult(model, names, [], wlogloss(s, y, w), True, 0.0, False, 0, "none")
    phi, psi = design(model, l, zid, n_z)
    pa, p = phi.shape[1], phi.shape[1] + psi.shape[1]
    fun = _objective(phi, psi, s, y, w)
    bounds = [(-A_BOUND, A_BOUND)] * pa + [(-B_BOUND, B_BOUND)] * (p - pa)
    cand = {"zero": np.zeros(p)} | {k: np.asarray(v, dtype=np.float64) for k, v in (starts or {}).items()}
    best: tuple[float, str, Any] | None = None
    losses: dict[str, float] = {}
    for name, th0 in cand.items():
        if th0.shape != (p,):
            raise ValueError(f"start {name}: shape {th0.shape} != ({p},)")
        res = minimize(fun, th0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 5000, "maxcor": 20, "ftol": 1e-15, "gtol": 1e-10})
        losses[name] = float(res.fun)
        if best is None or res.fun < best[0]:
            best = (float(res.fun), name, res)
    assert best is not None
    loss, name, res = best
    th = np.asarray(res.x, dtype=np.float64)
    grad = fun(th)[1]
    lim = np.array([b[1] for b in bounds])
    at_bound = bool(np.any(np.abs(th) >= lim - 1e-6))
    gmax = float(np.max(np.abs(grad)))
    return FitResult(model, names, [float(x) for x in th], loss, bool(gmax <= GTOL_OK and not at_bound), gmax,
                     at_bound, int(res.nit), name, losses)


# --------------------------------------------------------------------------------------
# self-test (synthetic; no data, no model)
# --------------------------------------------------------------------------------------
THETA_TRUE: Final[tuple[float, ...]] = (-0.6, 0.35, 1.5, -0.8, 0.25)   # tau5: alpha0, alpha1, beta0, beta1, beta2


def synth_scores(rng: np.random.Generator, l: np.ndarray, y: np.ndarray, theta: Sequence[float]) -> np.ndarray:
    """Scores whose exact class log-likelihood ratio is ``tau5(theta)``: ``s | y, l ~ N(c(l) +- d(l)/2, 1)`` with
    ``d = exp(alpha0 + alpha1 l)``, ``c = -(beta0 + beta1 l + beta2 l^2) / d`` gives ``log LR = d s - d c``."""
    a0, a1, b0, b1, b2 = theta
    d = np.exp(a0 + a1 * l)
    c = -(b0 + b1 * l + b2 * l * l) / d
    return c + np.where(y == 1, 0.5, -0.5) * d + rng.standard_normal(l.shape)


def aggregate_cells(zid: np.ndarray, l: np.ndarray, s: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per-pixel samples -> unique ``(zid, q, bin, y)`` cells with counts (fp16 cast + row-hist bins)."""
    q = quantize_l(l)
    b = RH.bin_index(RH.fp16_scores(s))
    key = np.stack([zid, q, b, y], axis=1)
    u, cnt = np.unique(key, axis=0, return_counts=True)
    return {"zid": u[:, 0], "q": u[:, 1], "bin": u[:, 2], "y": u[:, 3], "count": cnt.astype(np.int64)}


def self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    rng = np.random.default_rng(0)

    # gradient check, every model
    n, n_z = 400, 2
    s = rng.normal(0, 3, n)
    l = rng.uniform(-3, 2.5, n)
    zid = rng.integers(0, n_z, n)
    y = (rng.random(n) < 0.3).astype(np.float64)
    w = rng.uniform(0.2, 3.0, n)
    for m in MODELS[1:]:
        phi, psi = design(m, l, zid, n_z)
        p = phi.shape[1] + psi.shape[1]
        fun = _objective(phi, psi, s, y, w)
        th = rng.normal(0, 0.3, p)
        g_an = fun(th)[1]
        eps = 1e-6
        g_num = np.array([(fun(th + eps * e)[0] - fun(th - eps * e)[0]) / (2 * eps) for e in np.eye(p)])
        err = float(np.max(np.abs(g_an - g_num)) / max(1e-12, float(np.max(np.abs(g_num)))))
        info[f"grad_rel_err_{m}"] = err
        checks[f"grad_{m}"] = err < 1e-5 and len(param_names(m, n_z)) == p
        ga = g_value(m, th, s, l, zid, n_z)
        gb = g_value(m, th, s + 0.5, l, zid, n_z)
        checks[f"monotone_{m}"] = bool(np.all(gb > ga))

    # recovery under a strongly row-varying prior (pi == 0 must hold); two scales sharing tau
    N = 3_000_000
    zid = rng.integers(0, 2, N)
    z = np.where(zid == 0, 519 / 1024, 1.0)
    l = np.log(z * rng.uniform(1.0, 180.0, N) / 14.0)
    prior = 0.002 + 0.25 / (1.0 + np.exp(-2.0 * l))          # obstacle prior rises ~100x with tau
    y = (rng.random(N) < prior).astype(np.int64)
    s = synth_scores(rng, l, y, THETA_TRUE)
    cells = aggregate_cells(zid, l, s, y)
    lq = cells["q"] / L_Q
    cell = cells["zid"] * N_BAL + bal_bin(lq)
    wb = balanced_weights(cells["y"], cells["count"], cell, 2 * N_BAL)
    tot_o = np.bincount(cell[cells["y"] == 1], wb[cells["y"] == 1], 2 * N_BAL)
    tot_r = np.bincount(cell[cells["y"] == 0], wb[cells["y"] == 0], 2 * N_BAL)
    checks["balanced_cells_equal_mass"] = bool(np.allclose(tot_o, tot_r, rtol=1e-12, atol=0))
    sc = bin_score(cells["bin"])
    f5 = fit("tau5", sc, lq, cells["zid"], cells["y"], wb, 2)
    err = np.abs(np.asarray(f5.theta) - np.asarray(THETA_TRUE))
    info["recovered_tau5"] = f5.theta
    info["recovery_abs_err"] = err.tolist()
    checks["tau5_converged"] = f5.converged
    checks["tau5_recovers_theta_balanced"] = bool(np.all(err < 0.06))
    fu = fit("tau5", sc, lq, cells["zid"], cells["y"], cells["count"].astype(np.float64), 2)
    info["unbalanced_tau5"] = fu.theta
    checks["unbalanced_fit_learns_prior"] = bool(np.max(np.abs(np.asarray(fu.theta) - THETA_TRUE)) > 0.5)
    fz = fit("affine_z", sc, lq, cells["zid"], cells["y"], wb, 2)
    fid = fit("identity", sc, lq, cells["zid"], cells["y"], wb, 2)
    f5z = fit("tau5_z", sc, lq, cells["zid"], cells["y"], wb, 2)
    info["loss"] = {"identity": fid.loss, "affine_z": fz.loss, "tau5": f5.loss, "tau5_z": f5z.loss}
    checks["tau5_beats_affine_z_when_true"] = f5.loss < fz.loss
    checks["nested_tau5_z_le_tau5"] = f5z.loss <= f5.loss + 1e-9 and f5z.converged
    st = fit("tau5", sc, lq, cells["zid"], cells["y"], wb, 2, starts={"truth": np.asarray(THETA_TRUE)})
    checks["multi_start_consistent"] = abs(st.loss - f5.loss) < 1e-8
    checks["bin_score_edges"] = bool(bin_score(np.array([0, 1, RH.N_BINS, RH.N_BINS + 1])).tolist() == [
        RH.S_LO - 0.0625, RH.S_LO + 0.0625, RH.S_HI - 0.0625, RH.S_HI + 0.0625])
    # the clips are never used: tau floor ln(z_low / 14) > BAL_LO; max tau = C_H * 2047 / 14 -> ln < BAL_LO + N_BAL * BAL_W
    checks["bal_bins_unclipped"] = bool(np.log(519 / 1024 / 14) > BAL_LO and
                                        np.log(0.25 * 2047 / 14) < BAL_LO + N_BAL * BAL_W)
    try:
        g_value("tau5", [0.0] * 4, s[:3], l[:3], zid[:3], 2)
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
